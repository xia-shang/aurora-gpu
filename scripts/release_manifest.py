#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, offline release-bundle manifest for Aurora.

This is the G8.6a hardening companion to ``scripts/release_gate.py``.  It
answers a different question from the execution gate:

* the execution gate records *what ran* and whether rows passed;
* this tool records *what is in the release bundle* -- the required
  repository artifacts, documentation and licences -- as a deterministic
  SHA-256 manifest, and checks the release hygiene around it.

Design constraints:

* **offline and portable:** standard-library Python only, git is required only
  for a repository build/verify, no network, no timestamps or host data;
* **deterministic:** files are ordered by repository-relative POSIX path, JSON
  keys are sorted and output is byte-identical across repeated runs and mtimes;
* **bounded:** files are streamed while hashing; only document images and
  explicitly requested build artifacts may be binary, and binary artifact
  content is scanned with a small fixed marker set;
* **clean-room:** vendored/legacy accelerator source assets are kept out of
  the release inventory; forbidden vendor/legacy accelerator paths and blobs
  are rejected; every SPDX header present must be Apache-2.0-only;
* **honest:** a successful manifest is a source/document/licence bundle
  statement, not evidence of a dEQP-VK CTS run, FPGA/board soak or a full SoC
  verification matrix.  Those remain the release gate's SKIP/meta rows.

Typical commands::

    python3 scripts/release_manifest.py build --out build/release-bundle/manifest.json
    python3 scripts/release_manifest.py verify --manifest build/release-bundle/manifest.json
    python3 scripts/release_manifest.py bundle --out-dir build/release-bundle

``build`` refuses a dirty git tree, a missing commit trailer, out-of-scope
changes when ``--scope-prefix`` is supplied, missing required paths and policy
violations.  ``verify`` reports missing, modified and unexpected files.
"""

from __future__ import annotations

import argparse
import codecs
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent

SCHEMA = "aurora-release-bundle/1"
LICENSE_ID = "Apache-2.0"
DEFAULT_TRAILER = (
    "Co-authored-by: dsh deepseek-v4.1-flash <dsh@deepseek.com>"
)

# Required release inventory.  A repository tree that lacks any of these is
# incomplete even if git itself is clean.
REQUIRED_PATHS = (
    "LICENSE",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "docs/06-verification.md",
    "docs/17-release-gate.md",
    "scripts/release_gate.py",
    "scripts/release_manifest.py",
    "scripts/run_release_gate.sh",
    "tests/test_release_manifest.py",
)

# New release tooling must carry an explicit Apache-2.0 SPDX header.  Older
# baseline files without an SPDX header remain valid, but any license header
# that is present must be Apache-2.0-only.
REQUIRED_SPDX_PATHS = (
    "scripts/release_manifest.py",
    "tests/test_release_manifest.py",
)

# Tracked legacy tensor/MMA/cooperative-matrix/LLM source assets remain in the
# repository for historical reference, but are outside the graphics/compute
# release bundle inventory (docs/17, docs/21).  They are neither copied into a
# bundle nor reported as unexpected when verifying the repository.
LEGACY_EXCLUDED_PATTERNS = (
    "docs/ai-kernels.md",
    "docs/mma.md",
    "hw/src/main/scala/aurora/MMA.scala",
    "hw/src/main/scala/aurora/MMAUnitGen.scala",
    "sim/mma_main.cpp",
    "sw/aurora_asm/mma.py",
    "sw/vulkan/demos/llm/*",
    "sw/vulkan/tests/shaders/coopmat_*",
    "sw/vulkan/tests/shaders/llm_features.comp",
    "sw/vulkan/tests/test_coopmat.cpp",
    "tests/programs/coopmat_*",
    "tests/programs/gemm_mma.s",
    "tests/run_g5_mma_system.sh",
    "tests/run_mma_f16_sim.py",
    "tests/test_ai_kernels.py",
    "tests/test_mma_model.py",
    "thirdparty/aurora-gem5/tests/programs/gemm_mma_f16.s",
)

FORBIDDEN_VENDOR_TOKENS = frozenset({
    "adreno", "altera", "amd", "amdgpu", "apple", "arm", "broadcom",
    "cuda", "cudnn", "fatbin", "hip", "imagination", "intel", "mali",
    "metal", "nvidia", "nvcc", "oneapi", "powervr", "ptx", "qualcomm",
    "rocm", "tensorrt", "verisilicon", "videocore", "vivante", "xilinx",
    "xclbin",
})

FORBIDDEN_LEGACY_TOKENS = frozenset({
    "coopmat", "cooperative", "cubin", "fatbin", "gemm", "gemv", "llm",
    "mma", "ptx", "sass", "tensor", "tensorcore",
})

# Binary markers only ever checked for explicitly enumerated build artifacts.
# The list is intentionally vendor/accelerator specific and small; a clean
# Aurora binary contains none of these.
FORBIDDEN_BLOB_MARKERS = (
    b"nvidia", b"cuda", b"cudnn", b"tensorrt", b"amdgpu", b"rocm",
    b"xclbin", b"xilinx", b"adreno", b"powervr", b"cubin", b"fatbin",
)

FORBIDDEN_BINARY_SUFFIXES = frozenset({
    ".a", ".bin", ".bit", ".cubin", ".dll", ".dylib", ".elf", ".fatbin",
    ".fw", ".hex", ".img", ".ko", ".o", ".ptx", ".rbf", ".rom", ".sass",
    ".so", ".uf2", ".xclbin", ".zip", ".gz", ".tar", ".tgz", ".wasm",
})

ALLOWED_BINARY_PREFIXES = ("docs/images/",)
ALLOWED_BINARY_SUFFIXES = (".png",)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

SOURCE_SUFFIXES = frozenset({
    ".c", ".cc", ".cpp", ".h", ".hh", ".hpp", ".py", ".scala", ".s",
    ".S", ".sv", ".sh", ".ld", ".comp", ".frag", ".vert", ".bazel",
    ".bzl", ".sbt", ".properties", ".cfg", ".script",
})

SKIP_DIRS = frozenset({
    ".git", ".tools", ".worktrees", "build", "target", "__pycache__",
    "obj_dir", "soc_obj", ".venv",
})

# Header regions are kept deliberately small and local; this is a release
# hygiene check, not a source-code licence auditor.
HEADER_LINES = 40
HASH_CHUNK = 1024 * 1024
SCAN_OVERLAP = max(len(m) for m in FORBIDDEN_BLOB_MARKERS) - 1


class ManifestError(RuntimeError):
    """Raised when the release manifest cannot be built or verified."""


# ---------------------------------------------------------------------------
# small utilities


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    env["GIT_PAGER"] = "cat"
    return subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=env, timeout=120,
    )


def _git_text(root: Path, *args: str) -> str | None:
    p = _git(root, *args)
    if p.returncode != 0:
        return None
    return p.stdout.decode("utf-8", "replace")


def _tokenize_path(rel: str) -> set[str]:
    # Split both path separators and camelCase so ``NvidiaBlob.py`` is caught.
    camel = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", rel)
    return {tok for tok in re.split(r"[^a-z0-9]+", camel.lower()) if tok}


def _matches_any(path: str, patterns: Iterable[str]) -> bool:
    return any(
        path == pat or fnmatch.fnmatchcase(path, pat)
        for pat in patterns
    )


def is_legacy_excluded(rel: str) -> bool:
    """True for tracked legacy accelerator assets outside the release bundle."""
    return _matches_any(rel, LEGACY_EXCLUDED_PATTERNS)


def classify(rel: str, artifact: bool = False) -> str:
    if artifact:
        return "artifact"
    if rel in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        return "license"
    if rel == "README.md" or rel.startswith("docs/") or rel.endswith(".md"):
        return "doc"
    if rel.startswith("scripts/"):
        return "script"
    if rel.startswith("tests/") or "/tests/" in rel:
        return "test"
    if (rel.startswith("hw/") or rel.startswith("sw/") or
            rel.startswith("sim/") or rel.startswith("tools/") or
            rel.startswith("thirdparty/aurora-gem5/")):
        return "source"
    return "config"


def _safe_rel_path(rel: str, *, allow_build: bool = False) -> str | None:
    """Return a normalized POSIX relative path or None when unsafe."""
    if not rel or rel.startswith("/") or "\\" in rel:
        return None
    parts = PurePosixPath(rel).parts
    if any(part in ("", ".", "..") for part in parts):
        return None
    forbidden_roots = {".git", ".tools", ".worktrees"}
    if not allow_build:
        forbidden_roots.add("build")
    if parts[0] in forbidden_roots:
        return None
    return "/".join(parts)


class PurePosixPath:
    """Tiny path helper so checks do not depend on the host path flavour."""

    def __init__(self, value: str) -> None:
        self.value = value

    @property
    def parts(self) -> tuple[str, ...]:
        return tuple(self.value.split("/"))


def _looks_binary(prefix: bytes) -> bool:
    if b"\x00" in prefix:
        return True
    try:
        codecs.getincrementaldecoder("utf-8")("strict").decode(prefix, final=False)
    except UnicodeDecodeError:
        return True
    return False


def _hash_and_inspect(path: Path, artifact: bool) -> dict:
    """Stream-hash one file and collect bounded content-policy facts."""
    h = hashlib.sha256()
    size = 0
    prefix = b""
    markers: set[bytes] = set()
    tail = b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(HASH_CHUNK)
            if not chunk:
                break
            if len(prefix) < 8192:
                prefix += chunk[:8192 - len(prefix)]
            size += len(chunk)
            h.update(chunk)
            if not artifact:
                continue
            data = tail + chunk
            lower = data.lower()
            for marker in FORBIDDEN_BLOB_MARKERS:
                if marker in lower:
                    markers.add(marker)
            tail = data[-SCAN_OVERLAP:] if SCAN_OVERLAP else b""
    return {
        "sha256": h.hexdigest(),
        "size": size,
        "prefix": prefix,
        "binary": _looks_binary(prefix),
        "markers": sorted(m.decode("ascii") for m in markers),
    }


def _header_text(prefix: bytes) -> str:
    text = prefix.decode("utf-8", "replace")
    return "\n".join(text.splitlines()[:HEADER_LINES])


def _check_policy(rel: str, info: dict, artifact: bool = False) -> list[str]:
    """Path, blob and Apache-2.0-only header policy for one inventory entry."""
    issues: list[str] = []
    safe = _safe_rel_path(rel, allow_build=artifact)
    if safe is None or safe != rel:
        return [f"unsafe manifest path: {rel}"]

    tokens = _tokenize_path(rel)
    bad_vendor = sorted(tokens & FORBIDDEN_VENDOR_TOKENS)
    bad_legacy = sorted(tokens & FORBIDDEN_LEGACY_TOKENS)
    for tok in bad_vendor:
        issues.append(f"forbidden vendor name in release path: {rel} ({tok})")
    for tok in bad_legacy:
        issues.append(f"forbidden legacy accelerator name in release path: {rel} ({tok})")

    suffix = Path(rel).suffix.lower()
    if artifact:
        for marker in info.get("markers", []):
            issues.append(
                f"forbidden vendor/accelerator marker in blob: {rel} ({marker})"
            )
    else:
        if suffix in FORBIDDEN_BINARY_SUFFIXES:
            issues.append(f"forbidden binary/blob suffix in release path: {rel}")
        if info.get("binary"):
            allowed = (
                rel.startswith(ALLOWED_BINARY_PREFIXES)
                and any(rel.endswith(s) for s in ALLOWED_BINARY_SUFFIXES)
            )
            if not allowed:
                issues.append(f"forbidden binary blob in release bundle: {rel}")
            elif not info.get("prefix", b"").startswith(PNG_MAGIC):
                issues.append(f"invalid document image signature: {rel}")
        else:
            header = _header_text(info.get("prefix", b""))
            spdx = re.findall(
                r"SPDX-License-Identifier:\s*([A-Za-z0-9.+-]+)", header
            )
            for expression in spdx:
                if expression != LICENSE_ID:
                    issues.append(
                        f"non-Apache-2.0 SPDX header in {rel}: {expression}"
                    )
            if rel in REQUIRED_SPDX_PATHS and not re.search(
                r"^\s*(?:#|//|/\*|\*|;|--)\s*"
                r"SPDX-License-Identifier:\s*Apache-2\.0(?:\s*\*/)?\s*$",
                header, re.MULTILINE,
            ):
                issues.append(
                    f"missing Apache-2.0 SPDX header in required release file: {rel}"
                )
            if Path(rel).suffix in SOURCE_SUFFIXES:
                # Reject explicit non-Apache licence headers in source files.
                for pat in (
                    r"\b(?:A?GPL|L?GPL)(?:-[\w.]+)?\b",
                    r"GNU General Public License",
                    r"Mozilla Public License",
                    r"\bBSD-[234]\b",
                    r"\bMIT License\b",
                    r"\bProprietary\b",
                ):
                    if re.search(pat, header, re.IGNORECASE):
                        issues.append(
                            f"non-Apache-2.0 licence header in release file: {rel}"
                        )
                        break
                for line in header.splitlines():
                    if ("copyright" in line.lower() or "license" in line.lower()):
                        line_tokens = _tokenize_path(line)
                        if line_tokens & FORBIDDEN_VENDOR_TOKENS:
                            issues.append(
                                f"forbidden vendor header in release file: {rel}"
                            )
                            break
    return issues


# ---------------------------------------------------------------------------
# repository checks


def git_revision(root: Path) -> dict:
    """Return deterministic HEAD metadata plus clean-tree status."""
    issues: list[str] = []
    head = _git_text(root, "rev-parse", "--verify", "HEAD")
    if head is None:
        raise ManifestError(f"not a git repository with a HEAD commit: {root}")
    head = head.strip()
    tree = (_git_text(root, "rev-parse", "HEAD^{tree}") or "").strip()
    subject = (_git_text(root, "log", "-1", "--format=%s") or "").strip()
    body = _git_text(root, "log", "-1", "--format=%B") or ""
    status = _git_text(root, "status", "--porcelain=v1", "--untracked-files=all")
    if status is None:
        raise ManifestError(f"cannot read git status: {root}")
    dirty_entries = [line for line in status.splitlines() if line.strip()]
    if dirty_entries:
        issues.append(
            "dirty git tree: " + ", ".join(dirty_entries[:8]) +
            (f" (+{len(dirty_entries) - 8} more)" if len(dirty_entries) > 8 else "")
        )
    return {
        "commit": head,
        "tree": tree,
        "subject": subject,
        "body": body,
        "dirty": bool(dirty_entries),
        "dirty_files": sorted(line[3:] for line in dirty_entries),
    }


def check_commit_trailer(body: str, trailer: str) -> list[str]:
    issues: list[str] = []
    lines = body.rstrip("\n").splitlines()
    if not lines or lines[-1].strip() != trailer:
        issues.append(f"missing required commit trailer: {trailer}")
        return issues
    if len(lines) > 1 and lines[-2].strip() != "":
        issues.append("commit trailer is not separated from the body by a blank line")
    return issues


def changed_files(root: Path, base: str | None = None) -> list[str]:
    """Files changed by HEAD relative to HEAD^ (or ``base`` when given)."""
    if base:
        p = _git(root, "diff", "--name-only", "-z", f"{base}..HEAD")
    else:
        p = _git(root, "diff-tree", "--root", "--no-commit-id", "--name-only",
                 "-r", "-z", "HEAD")
    if p.returncode != 0:
        raise ManifestError(
            "cannot list commit changes: " + p.stderr.decode("utf-8", "replace").strip()
        )
    paths = [
        item.decode("utf-8", "replace")
        for item in p.stdout.split(b"\x00") if item
    ]
    return sorted(set(paths))


def _scope_issues(root: Path, prefixes: tuple[str, ...],
                  base: str | None) -> list[str]:
    if not prefixes:
        return []
    norm = tuple(p.rstrip("/") + "/" if p and not Path(p).suffix else p
                  for p in prefixes)
    issues = []
    for rel in changed_files(root, base):
        if any(rel == p or rel.startswith(p.rstrip("/") + "/")
               or rel.startswith(p) for p in norm):
            continue
        issues.append(f"out-of-scope changed file: {rel}")
    return issues


def _tracked_entries(root: Path) -> tuple[list[tuple[str, str, str]], list[dict]]:
    """Return ([(mode, oid, path)], [submodule entries]) from the git index."""
    p = _git(root, "ls-files", "--stage", "-z")
    if p.returncode != 0:
        raise ManifestError(
            "git ls-files failed: " + p.stderr.decode("utf-8", "replace").strip()
        )
    files: list[tuple[str, str, str]] = []
    submodules: list[dict] = []
    for raw in p.stdout.split(b"\x00"):
        if not raw:
            continue
        try:
            meta, rel_b = raw.split(b"\t", 1)
            mode, oid, stage = meta.decode("ascii").split()
            rel = rel_b.decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise ManifestError(f"unparseable git ls-files entry: {raw!r}") from exc
        if mode == "160000":
            submodules.append({"path": rel, "commit": oid})
            continue
        if stage != "0":
            raise ManifestError(f"unmerged git index entry: {rel}")
        if mode not in ("100644", "100755"):
            raise ManifestError(f"unsupported tracked mode {mode}: {rel}")
        files.append((mode, oid, rel))
    files.sort(key=lambda item: item[2])
    submodules.sort(key=lambda item: item["path"])
    return files, submodules


# ---------------------------------------------------------------------------
# manifest build / verify


def _entry(rel: str, info: dict, category: str, mode: str | None,
           required: bool, artifact: bool) -> dict:
    return {
        "category": category,
        "executable": bool(mode == "100755" or (
            artifact and (info.get("executable") or False)
        )),
        "path": rel,
        "required": bool(required),
        "sha256": info["sha256"],
        "size": info["size"],
    }


def build_manifest(
    root: Path | str = ROOT,
    artifacts: Iterable[str] = (),
    *,
    trailer: str = DEFAULT_TRAILER,
    require_clean: bool = True,
    check_trailer: bool = True,
    scope_prefixes: Iterable[str] = (),
    scope_base: str | None = None,
) -> tuple[dict, list[str]]:
    """Build a deterministic release-bundle manifest and return (manifest, issues).

    ``issues`` is empty only for a clean, policy-compliant tree.  The manifest
    is returned even when issues exist so callers can inspect what would be
    packaged; CLI callers refuse to write a failed manifest.
    """
    root = Path(root).resolve()
    issues: list[str] = []

    try:
        rev = git_revision(root)
    except ManifestError as exc:
        return {"schema": SCHEMA}, [str(exc)]
    if require_clean and rev["dirty"]:
        issues.append(
            "dirty git tree: " + ", ".join(rev["dirty_files"][:8]) +
            (f" (+{len(rev['dirty_files']) - 8} more)"
             if len(rev["dirty_files"]) > 8 else "")
        )
    if check_trailer:
        issues.extend(check_commit_trailer(rev["body"], trailer))
    issues.extend(_scope_issues(root, tuple(scope_prefixes), scope_base))

    try:
        tracked, submodules = _tracked_entries(root)
    except ManifestError as exc:
        return {"schema": SCHEMA}, sorted(issues + [str(exc)])

    entries: list[dict] = []
    seen: set[str] = set()
    excluded_legacy = 0

    for mode, _oid, rel in tracked:
        if is_legacy_excluded(rel):
            excluded_legacy += 1
            continue
        if rel in seen:
            issues.append(f"duplicate manifest path: {rel}")
            continue
        seen.add(rel)
        path = root / rel
        if not path.is_file() or path.is_symlink():
            issues.append(f"missing tracked file: {rel}")
            continue
        info = _hash_and_inspect(path, artifact=False)
        info["executable"] = mode == "100755"
        issues.extend(_check_policy(rel, info, artifact=False))
        entries.append(_entry(
            rel, info, classify(rel), mode, rel in REQUIRED_PATHS, artifact=False
        ))

    for missing in sorted(set(REQUIRED_PATHS) - seen):
        if not is_legacy_excluded(missing):
            issues.append(f"missing required path: {missing}")

    for raw_art in sorted({str(Path(p).as_posix()) for p in artifacts}):
        safe = _safe_rel_path(raw_art, allow_build=True)
        if safe is None:
            issues.append(f"unsafe artifact path: {raw_art}")
            continue
        if safe in seen:
            issues.append(f"duplicate manifest path: {safe}")
            continue
        seen.add(safe)
        path = root / safe
        if not path.is_file() or path.is_symlink():
            issues.append(f"missing artifact: {safe}")
            continue
        info = _hash_and_inspect(path, artifact=True)
        info["executable"] = os.access(path, os.X_OK)
        issues.extend(_check_policy(safe, info, artifact=True))
        entries.append(_entry(
            safe, info, "artifact", None, required=True, artifact=True
        ))

    entries.sort(key=lambda item: item["path"])

    # The licence file itself must be the Apache-2.0 text.
    lic = root / "LICENSE"
    if lic.is_file():
        try:
            lic_text = lic.read_text(encoding="utf-8", errors="replace")
        except OSError:
            lic_text = ""
        if "Apache License" not in lic_text or "Version 2.0" not in lic_text:
            issues.append("LICENSE is not Apache License 2.0")

    categories: dict[str, int] = {}
    category_bytes: dict[str, int] = {}
    for entry in entries:
        cat = entry["category"]
        categories[cat] = categories.get(cat, 0) + 1
        category_bytes[cat] = category_bytes.get(cat, 0) + entry["size"]

    manifest = {
        "schema": SCHEMA,
        "license": LICENSE_ID,
        "revision": {
            "commit": rev["commit"],
            "tree": rev["tree"],
            "subject": rev["subject"],
            "trailer": trailer if check_trailer else None,
            "clean": not rev["dirty"],
        },
        "policy": {
            "binary_allowlist": list(ALLOWED_BINARY_PREFIXES),
            "legacy_excluded_count": excluded_legacy,
            "required_paths": list(REQUIRED_PATHS),
            "spdx_headers": "Apache-2.0-only",
        },
        "summary": {
            "categories": {k: categories[k] for k in sorted(categories)},
            "category_bytes": {k: category_bytes[k] for k in sorted(category_bytes)},
            "files": len(entries),
            "total_bytes": sum(e["size"] for e in entries),
        },
        "submodules": submodules,
        "files": entries,
    }
    return manifest, sorted(set(issues))


def canonical_json(data: object) -> str:
    """Serialize a manifest deterministically (sorted keys, LF, trailing LF)."""
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def write_manifest(manifest: dict, out: Path | str) -> Path | None:
    text = canonical_json(manifest)
    if str(out) == "-":
        sys.stdout.write(text)
        return None
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path


def _iter_tree_files(root: Path, skip_roots: Iterable[str] = ()) -> Iterable[str]:
    skip = {p.strip("/") for p in skip_roots if p}
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        kept_dirs = []
        for d in sorted(dirnames):
            if d in SKIP_DIRS or d.endswith(".pyc"):
                continue
            rel_d = d if rel_dir == "." else f"{rel_dir}/{d}"
            if rel_d in skip:
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            if name.endswith(".pyc") or name == ".git":
                continue
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            if is_legacy_excluded(rel):
                continue
            yield rel


def verify_manifest(
    manifest: dict,
    root: Path | str = ROOT,
    *,
    skip_unexpected: bool = False,
    manifest_path: Path | str | None = None,
) -> list[str]:
    """Verify files on disk against a manifest; return sorted issue strings."""
    root = Path(root).resolve()
    issues: list[str] = []
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        return [f"unsupported manifest schema: {manifest.get('schema')!r}"]
    if manifest.get("license") != LICENSE_ID:
        issues.append(f"unexpected manifest license: {manifest.get('license')!r}")

    files = manifest.get("files")
    if not isinstance(files, list):
        return sorted(set(issues + ["manifest has no files list"]))

    paths: list[str] = []
    expected: set[str] = set()
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            issues.append("malformed file entry in manifest")
            continue
        rel = item["path"]
        paths.append(rel)
        if rel in expected:
            issues.append(f"duplicate manifest path: {rel}")
        expected.add(rel)
        artifact = item.get("category") == "artifact"
        safe = _safe_rel_path(rel, allow_build=artifact)
        if safe is None or safe != rel:
            issues.append(f"unsafe manifest path: {rel}")
            continue
        path = root / rel
        if not path.is_file() or path.is_symlink():
            if artifact:
                issues.append(f"missing artifact: {rel}")
            else:
                issues.append(f"missing file: {rel}")
            continue
        try:
            info = _hash_and_inspect(path, artifact=artifact)
        except OSError as exc:
            issues.append(f"cannot read release file: {rel} ({exc})")
            continue
        if info["sha256"] != item.get("sha256"):
            issues.append(f"modified file (sha256 mismatch): {rel}")
        if info["size"] != item.get("size"):
            issues.append(f"modified file (size mismatch): {rel}")
        if not artifact:
            want_exec = bool(item.get("executable"))
            got_exec = os.access(path, os.X_OK)
            if want_exec != got_exec:
                issues.append(f"modified file (mode mismatch): {rel}")
        info["executable"] = os.access(path, os.X_OK)
        policy = _check_policy(rel, info, artifact=artifact)
        issues.extend(policy)

    if paths != sorted(paths):
        issues.append("manifest file ordering is not deterministic (not path-sorted)")

    if not skip_unexpected:
        skip_abs: Path | None = None
        if manifest_path is not None and str(manifest_path) != "-":
            skip_abs = Path(manifest_path).resolve()
        submodule_roots = {
            str(item.get("path", "")) for item in manifest.get("submodules", [])
            if isinstance(item, dict)
        }
        for rel in _iter_tree_files(root, submodule_roots):
            full = (root / rel).resolve()
            if skip_abs is not None and full == skip_abs:
                continue
            if rel not in expected:
                issues.append(f"unexpected file: {rel}")

    return sorted(set(issues))


def stage_bundle(
    manifest: dict,
    source_root: Path | str,
    out_dir: Path | str,
    *,
    force: bool = False,
) -> Path:
    """Materialize the manifest into ``out_dir`` plus ``manifest.json``."""
    source_root = Path(source_root).resolve()
    out = Path(out_dir).resolve()
    if out.exists():
        if not out.is_dir():
            raise ManifestError(f"bundle output is not a directory: {out}")
        existing = list(out.iterdir())
        # ``build --out <dir>/manifest.json`` followed by ``bundle --out-dir
        # <dir>`` is the documented sequence: an existing manifest alone is
        # replaceable, while staged payload files require --force.
        payload = [c for c in existing if c.name != "manifest.json"]
        if payload:
            if not force:
                raise ManifestError(
                    f"bundle output directory is not empty: {out} (use --force)"
                )
        if force:
            for child in existing:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    else:
        out.mkdir(parents=True)

    for item in sorted(manifest.get("files", []), key=lambda e: e["path"]):
        rel = item["path"]
        src = source_root / rel
        if not src.is_file() or src.is_symlink():
            raise ManifestError(f"missing source file while staging: {rel}")
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o755 if item.get("executable") else 0o644)
        # Reproducible bundle: normalize mtimes away from wall-clock time.
        os.utime(dst, (0, 0))
    manifest_path = out / "manifest.json"
    write_manifest(manifest, manifest_path)
    os.chmod(manifest_path, 0o644)
    os.utime(manifest_path, (0, 0))
    return manifest_path


# ---------------------------------------------------------------------------
# CLI


def _cmd_build(args: argparse.Namespace) -> int:
    manifest, issues = build_manifest(
        Path(args.root).resolve(),
        artifacts=args.artifact or (),
        trailer=args.trailer,
        require_clean=not args.allow_dirty,
        check_trailer=not args.no_trailer,
        scope_prefixes=tuple(args.scope_prefix or ()),
        scope_base=args.scope_base,
    )
    if issues:
        for issue in issues:
            print(f"ERROR: {issue}", file=sys.stderr)
        print(f"release manifest FAILED with {len(issues)} issue(s)",
              file=sys.stderr)
        return 1
    path = write_manifest(manifest, args.out)
    if path is not None:
        print(f"release manifest: {path}")
    print(
        "files={files} bytes={total_bytes} legacy_excluded={legacy_excluded}".format(
            **{
                "files": manifest["summary"]["files"],
                "total_bytes": manifest["summary"]["total_bytes"],
                "legacy_excluded": manifest["policy"]["legacy_excluded_count"],
            }
        ),
        file=sys.stderr if args.out == "-" else sys.stdout,
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read manifest: {exc}", file=sys.stderr)
        return 1
    issues = verify_manifest(
        manifest,
        Path(args.root).resolve(),
        skip_unexpected=args.skip_unexpected,
        manifest_path=manifest_path,
    )
    if args.check_git:
        root = Path(args.root).resolve()
        try:
            rev = git_revision(root)
            if rev["dirty"]:
                issues.append("dirty git tree: " + ", ".join(rev["dirty_files"][:8]))
            if args.trailer:
                issues.extend(check_commit_trailer(rev["body"], args.trailer))
            recorded = (manifest.get("revision") or {}).get("commit")
            if recorded and rev["commit"] != recorded:
                issues.append(
                    f"manifest commit {recorded[:12]} != HEAD {rev['commit'][:12]}"
                )
        except ManifestError as exc:
            issues.append(str(exc))
        issues = sorted(set(issues))
    if issues:
        for issue in issues:
            print(f"ERROR: {issue}", file=sys.stderr)
        print(f"release manifest verification FAILED with {len(issues)} issue(s)",
              file=sys.stderr)
        return 1
    print(
        f"release manifest verified: files={len(manifest.get('files', []))} "
        f"path={manifest_path}"
    )
    return 0


def _cmd_bundle(args: argparse.Namespace) -> int:
    source_root = Path(args.root).resolve()
    manifest, issues = build_manifest(
        source_root,
        artifacts=args.artifact or (),
        trailer=args.trailer,
        require_clean=not args.allow_dirty,
        check_trailer=not args.no_trailer,
        scope_prefixes=tuple(args.scope_prefix or ()),
        scope_base=args.scope_base,
    )
    if issues:
        for issue in issues:
            print(f"ERROR: {issue}", file=sys.stderr)
        print(f"release bundle FAILED with {len(issues)} issue(s)",
              file=sys.stderr)
        return 1
    try:
        manifest_path = stage_bundle(
            manifest, source_root, args.out_dir, force=args.force
        )
    except (ManifestError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    verify = verify_manifest(
        manifest, Path(args.out_dir).resolve(), manifest_path=manifest_path
    )
    if verify:
        for issue in verify:
            print(f"ERROR: {issue}", file=sys.stderr)
        return 1
    print(
        f"release bundle: {Path(args.out_dir).resolve()} "
        f"({manifest['summary']['files']} files, "
        f"{manifest['summary']['total_bytes']} bytes)"
    )
    return 0


def _add_build_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--root", default=str(ROOT),
                    help="repository root (default: this checkout)")
    ap.add_argument("--artifact", action="append", default=[],
                    help="optional built artifact path relative to --root to "
                         "include with its SHA-256 (repeatable)")
    ap.add_argument("--trailer", default=DEFAULT_TRAILER,
                    help="required commit trailer")
    ap.add_argument("--no-trailer", action="store_true",
                    help="do not require the commit trailer")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="diagnostic only: allow a dirty tree")
    ap.add_argument("--scope-prefix", action="append", default=[],
                    help="allowed prefix for files changed by HEAD "
                         "(repeatable; empty disables scope diff check)")
    ap.add_argument("--scope-base", default=None,
                    help="base revision for --scope-prefix (default HEAD^)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build, verify or stage a deterministic Aurora release "
                    "bundle manifest (offline, no timestamps)."
    )
    sub = ap.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build a deterministic manifest")
    _add_build_args(build)
    build.add_argument("--out", default=None,
                       help="output manifest path, or '-' for stdout "
                            "(default build/release-bundle/manifest.json)")
    build.set_defaults(func=_cmd_build)

    verify = sub.add_parser(
        "verify", help="verify files against a manifest (missing/modified/unexpected)"
    )
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--root", default=str(ROOT))
    verify.add_argument("--skip-unexpected", action="store_true",
                        help="do not scan for files absent from the manifest")
    verify.add_argument("--check-git", action="store_true",
                        help="also require a clean tree, matching HEAD and trailer")
    verify.add_argument("--trailer", default=DEFAULT_TRAILER)
    verify.set_defaults(func=_cmd_verify)

    bundle = sub.add_parser(
        "bundle", help="materialize the manifest files plus manifest.json"
    )
    _add_build_args(bundle)
    bundle.add_argument("--out-dir", default=str(ROOT / "build" / "release-bundle"))
    bundle.add_argument("--force", action="store_true",
                        help="replace the contents of a non-empty --out-dir")
    bundle.set_defaults(func=_cmd_bundle)

    args = ap.parse_args(argv)
    if getattr(args, "out", None) is None and args.command == "build":
        args.out = str(Path(args.root).resolve() / "build" / "release-bundle" /
                       "manifest.json")
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
