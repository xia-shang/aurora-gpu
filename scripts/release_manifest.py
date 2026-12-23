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
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent

SCHEMA = "aurora-release-bundle/1"
LICENSE_ID = "Apache-2.0"
ARCHIVE_FORMAT = tarfile.USTAR_FORMAT
ARCHIVE_MANIFEST_NAME = "manifest.json"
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
    ".git", ".tools", ".worktrees", ".agents", "build", "target",
    "__pycache__", "obj_dir", "soc_obj", ".venv",
})

VALID_CATEGORIES = frozenset({
    "artifact", "config", "doc", "license", "script", "source", "test",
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


def _git_z(root: Path, *args: str) -> list[str]:
    """Run a NUL-delimited git command and return decoded entries."""
    p = _git(root, *args)
    if p.returncode != 0:
        raise ManifestError(
            f"git {' '.join(args)} failed: "
            + p.stderr.decode("utf-8", "replace").strip()
        )
    return [
        item.decode("utf-8", "replace")
        for item in p.stdout.split(b"\x00") if item
    ]


def _is_git_root(root: Path) -> bool:
    """True only when *root* itself is the top level of a git worktree."""
    p = _git(root, "rev-parse", "--show-toplevel")
    if p.returncode != 0:
        return False
    top = p.stdout.decode("utf-8", "replace").strip()
    if not top:
        return False
    try:
        return Path(top).resolve() == Path(root).resolve()
    except OSError:
        return False


def _parse_porcelain_z(raw: bytes) -> list[dict]:
    """Parse ``git status --porcelain=v1 -z`` (tracked entries only)."""
    tokens = raw.split(b"\x00")
    entries: list[dict] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if not token:
            continue
        if len(token) < 4 or token[2:3] != b" ":
            raise ManifestError(
                f"unparseable git status entry: {token!r}"
            )
        try:
            status = token[:2].decode("ascii")
            path = token[3:].decode("utf-8", "replace")
        except UnicodeDecodeError as exc:
            raise ManifestError(f"unparseable git status entry: {token!r}") from exc
        entries.append({"path": path, "status": status})
        # -z rename/copy entries are followed by the source path token.
        if "R" in status or "C" in status:
            if i >= len(tokens):
                raise ManifestError("truncated rename entry in git status")
            i += 1
    return entries


def _git_tree_classification(root: Path) -> dict:
    """Separate tracked changes, untracked-unignored files and ignored paths."""
    p = _git(root, "status", "--porcelain=v1", "-z",
             "--untracked-files=no")
    if p.returncode != 0:
        raise ManifestError(
            "cannot read git status: "
            + p.stderr.decode("utf-8", "replace").strip()
        )
    status_entries = _parse_porcelain_z(p.stdout)
    tracked_status: dict[str, str] = {}
    for item in status_entries:
        tracked_status[item["path"]] = item["status"]
    tracked_modifications = sorted(tracked_status)
    untracked = sorted(set(_git_z(
        root, "ls-files", "--others", "--exclude-standard", "-z"
    )))
    ignored = sorted(set(_git_z(
        root, "ls-files", "--others", "--ignored", "--exclude-standard",
        "--directory", "-z"
    )))
    return {
        "tracked_modifications": tracked_modifications,
        "tracked_status": {k: tracked_status[k] for k in tracked_modifications},
        "untracked_files": untracked,
        "ignored_artifacts": ignored,
    }


def _resolve_release_path(
    root: Path, rel: str, *, allow_build: bool = False,
) -> tuple[Path | None, str | None]:
    """Resolve *rel* under *root* while rejecting symlink components/escapes.

    Returns ``(path, issue)``.  ``path`` may not exist yet (the caller checks
    existence); ``issue`` is non-None for unsafe paths or symlinks that would
    escape the release root.
    """
    safe = _safe_rel_path(rel, allow_build=allow_build)
    if safe is None or safe != rel:
        return None, f"unsafe manifest path: {rel}"
    root_res = root.resolve()
    cur = root_res
    parts = PurePosixPath(safe).parts
    for idx, part in enumerate(parts):
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            return cur, None
        except OSError as exc:
            return None, f"cannot inspect release path: {rel} ({exc})"
        if stat.S_ISLNK(st.st_mode):
            return None, f"unsafe symlink in release path: {rel}"
        if idx < len(parts) - 1 and not stat.S_ISDIR(st.st_mode):
            return cur, None
    try:
        cur.resolve(strict=False).relative_to(root_res)
    except (OSError, ValueError):
        return None, f"release path escapes root: {rel}"
    return cur, None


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
    forbidden_roots = {".git", ".tools", ".worktrees", ".agents"}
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
    """Return deterministic HEAD metadata plus clean-tree status.

    The clean-tree policy is git-ignore aware: tracked modifications and
    untracked *unignored* files make the tree dirty, while ignored build or
    environment artifacts do not.  The categories are returned separately so
    callers never need to parse a combined status string.
    """
    head = _git_text(root, "rev-parse", "--verify", "HEAD")
    if head is None:
        raise ManifestError(f"not a git repository with a HEAD commit: {root}")
    head = head.strip()
    tree = (_git_text(root, "rev-parse", "HEAD^{tree}") or "").strip()
    subject = (_git_text(root, "log", "-1", "--format=%s") or "").strip()
    body = _git_text(root, "log", "-1", "--format=%B") or ""
    state = _git_tree_classification(root)
    dirty_files = sorted(set(state["tracked_modifications"])
                         | set(state["untracked_files"]))
    return {
        "commit": head,
        "tree": tree,
        "subject": subject,
        "body": body,
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files,
        "tracked_modifications": state["tracked_modifications"],
        "tracked_status": state["tracked_status"],
        "untracked_files": state["untracked_files"],
        "ignored_artifacts": state["ignored_artifacts"],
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
            detail = " (symlink/special file)" if mode == "120000" else ""
            raise ManifestError(
                f"unsupported tracked mode {mode}{detail}: {rel}"
            )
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
        path, path_issue = _resolve_release_path(root, rel, allow_build=False)
        if path_issue is not None:
            issues.append(path_issue)
            continue
        if path is None or not path.is_file():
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
        path, path_issue = _resolve_release_path(root, safe, allow_build=True)
        if path_issue is not None:
            issues.append(path_issue)
            continue
        if path is None or not path.is_file():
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
    lic, lic_issue = _resolve_release_path(root, "LICENSE", allow_build=False)
    if lic_issue is not None:
        issues.append(lic_issue)
    elif lic is not None and lic.is_file():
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


def manifest_digest(manifest: dict) -> str:
    """SHA-256 of the canonical manifest JSON (deterministic, no timestamps)."""
    return hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()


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


def _iter_tree_entries(
    root: Path, skip_roots: Iterable[str] = ()
) -> Iterable[tuple[str, bool]]:
    """Yield (relative path, is_symlink) for a non-git release directory.

    Symlink directories are reported but never traversed; symlink files are
    reported as symlinks and never read through.
    """
    skip = {p.strip("/") for p in skip_roots if p}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        kept_dirs = []
        for d in sorted(dirnames):
            if d in SKIP_DIRS or d.endswith(".pyc"):
                continue
            rel_d = d if rel_dir == "." else f"{rel_dir}/{d}"
            if rel_d in skip:
                continue
            full_d = Path(dirpath) / d
            if full_d.is_symlink():
                if not is_legacy_excluded(rel_d):
                    yield rel_d, True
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
            yield rel, full.is_symlink()


def _iter_tree_files(root: Path, skip_roots: Iterable[str] = ()) -> Iterable[str]:
    for rel, _is_link in _iter_tree_entries(root, skip_roots):
        yield rel


def classify_tree(
    root: Path | str = ROOT,
    manifest: dict | None = None,
    *,
    ignore_paths: Iterable[str] = (),
) -> dict:
    """Separate tree state into deterministic, non-overlapping categories.

    For a git top-level root the categories come from git itself: tracked
    modifications, untracked-and-unignored files, and ignored build/environment
    artifacts.  Ignored artifacts are allowed and never treated as unexpected
    tree dirt.  For a non-git staged bundle, filesystem entries absent from the
    manifest are reported as untracked/unexpected and symlinks are surfaced
    explicitly.  When *manifest* is supplied, tracked files missing from the
    manifest and non-artifact manifest entries that are not tracked are also
    returned.
    """
    root = Path(root).resolve()
    ignore = set(ignore_paths)
    expected: set[str] = set()
    artifacts: set[str] = set()
    if isinstance(manifest, dict) and isinstance(manifest.get("files"), list):
        for item in manifest["files"]:
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                rel = item["path"]
                expected.add(rel)
                if item.get("category") == "artifact":
                    artifacts.add(rel)

    if _is_git_root(root):
        state = _git_tree_classification(root)
        untracked = sorted(
            rel for rel in state["untracked_files"] if rel not in ignore
        )
        missing: list[str] = []
        extra: list[str] = []
        symlinks: list[str] = []
        for rel in untracked:
            try:
                if stat.S_ISLNK(os.lstat(root / rel).st_mode):
                    symlinks.append(rel)
            except OSError:
                pass
        if manifest is not None and isinstance(manifest.get("files"), list):
            tracked, _submodules = _tracked_entries(root)
            tracked_paths = {rel for _mode, _oid, rel in tracked}
            missing = sorted(
                rel for rel in tracked_paths
                if not is_legacy_excluded(rel) and rel not in expected
            )
            for rel in sorted(expected):
                if is_legacy_excluded(rel):
                    extra.append(rel)
                elif rel in artifacts:
                    continue
                elif rel not in tracked_paths:
                    extra.append(rel)
        return {
            "root": str(root),
            "git": True,
            "tracked_modifications": list(state["tracked_modifications"]),
            "tracked_status": dict(state["tracked_status"]),
            "untracked_files": untracked,
            "ignored_artifacts": list(state["ignored_artifacts"]),
            "symlinks": sorted(symlinks),
            "missing_manifest_entries": missing,
            "extra_manifest_entries": sorted(set(extra)),
        }

    entries = list(_iter_tree_entries(root))
    symlinks = sorted(rel for rel, is_link in entries if is_link)
    scanned = sorted(rel for rel, _is_link in entries)
    untracked = sorted(
        rel for rel in scanned
        if rel not in ignore and (manifest is None or rel not in expected)
    )
    extra: list[str] = []
    if manifest is not None and isinstance(manifest.get("files"), list):
        extra = sorted(rel for rel in expected if is_legacy_excluded(rel))
    return {
        "root": str(root),
        "git": False,
        "tracked_modifications": [],
        "tracked_status": {},
        "untracked_files": untracked,
        "ignored_artifacts": [],
        "symlinks": symlinks,
        "missing_manifest_entries": [],
        "extra_manifest_entries": extra,
    }


def _manifest_structure_issues(manifest: dict) -> list[str]:
    """Validate manifest metadata/summary consistency (tamper/staleness)."""
    issues: list[str] = []
    policy = manifest.get("policy")
    if not isinstance(policy, dict):
        issues.append("manifest policy missing or malformed")
    else:
        if policy.get("required_paths") != list(REQUIRED_PATHS):
            issues.append("manifest policy required_paths mismatch")
        if policy.get("spdx_headers") != "Apache-2.0-only":
            issues.append("manifest policy spdx_headers mismatch")
    revision = manifest.get("revision")
    if (not isinstance(revision, dict)
            or not isinstance(revision.get("commit"), str)
            or not isinstance(revision.get("tree"), str)):
        issues.append("manifest revision metadata missing or malformed")

    files = manifest["files"]
    categories: dict[str, int] = {}
    category_bytes: dict[str, int] = {}
    total_bytes = 0
    for item in files:
        if not isinstance(item, dict):
            continue
        size = item.get("size")
        cat = item.get("category")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            continue
        if not isinstance(cat, str):
            continue
        categories[cat] = categories.get(cat, 0) + 1
        category_bytes[cat] = category_bytes.get(cat, 0) + size
        total_bytes += size
    summary = manifest.get("summary")
    if not isinstance(summary, dict):
        issues.append("manifest summary missing or malformed")
    else:
        want_categories = {k: categories[k] for k in sorted(categories)}
        want_bytes = {k: category_bytes[k] for k in sorted(category_bytes)}
        if summary.get("files") != len(files):
            issues.append(
                f"manifest summary file count mismatch: "
                f"{summary.get('files')!r} != {len(files)}"
            )
        if summary.get("total_bytes") != total_bytes:
            issues.append(
                f"manifest summary total_bytes mismatch: "
                f"{summary.get('total_bytes')!r} != {total_bytes}"
            )
        if summary.get("categories") != want_categories:
            issues.append("manifest summary categories mismatch")
        if summary.get("category_bytes") != want_bytes:
            issues.append("manifest summary category_bytes mismatch")
    return issues


def verify_manifest_report(
    manifest: dict,
    root: Path | str = ROOT,
    *,
    skip_unexpected: bool = False,
    manifest_path: Path | str | None = None,
) -> tuple[list[str], dict]:
    """Verify a manifest and return ``(issues, classification_report)``."""
    root = Path(root).resolve()
    issues: list[str] = []
    report: dict = {"root": str(root), "skipped_unexpected": bool(skip_unexpected)}
    if not isinstance(manifest, dict):
        return ["unsupported manifest schema: None"], report
    if manifest.get("schema") != SCHEMA:
        return [f"unsupported manifest schema: {manifest.get('schema')!r}"], report
    if manifest.get("license") != LICENSE_ID:
        issues.append(f"unexpected manifest license: {manifest.get('license')!r}")

    files = manifest.get("files")
    if not isinstance(files, list):
        return sorted(set(issues + ["manifest has no files list"])), report

    issues.extend(_manifest_structure_issues(manifest))

    paths: list[str] = []
    expected: set[str] = set()
    entries_by_path: dict[str, dict] = {}
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            issues.append("malformed file entry in manifest")
            continue
        rel = item["path"]
        paths.append(rel)
        if rel in expected:
            issues.append(f"duplicate manifest path: {rel}")
        expected.add(rel)
        entries_by_path[rel] = item
        sha = item.get("sha256")
        size = item.get("size")
        category = item.get("category")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            issues.append(f"malformed manifest digest: {rel}")
        if (not isinstance(size, int) or isinstance(size, bool) or size < 0):
            issues.append(f"malformed manifest size: {rel}")
        if category not in VALID_CATEGORIES:
            issues.append(f"malformed manifest category: {rel}")
        if not isinstance(item.get("executable"), bool):
            issues.append(f"malformed manifest executable flag: {rel}")
        if not isinstance(item.get("required"), bool):
            issues.append(f"malformed manifest required flag: {rel}")
        if is_legacy_excluded(rel):
            issues.append(f"extra manifest entry (legacy excluded): {rel}")

    if paths != sorted(paths):
        issues.append("manifest file ordering is not deterministic (not path-sorted)")

    for required in REQUIRED_PATHS:
        if required not in expected:
            issues.append(f"missing required manifest entry: {required}")
        elif entries_by_path[required].get("required") is not True:
            issues.append(f"required path not marked required: {required}")

    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            continue
        rel = item["path"]
        artifact = item.get("category") == "artifact"
        if (not artifact and item.get("category") in VALID_CATEGORIES
                and item.get("category") != classify(rel)):
            issues.append(f"manifest category mismatch: {rel}")
        path, path_issue = _resolve_release_path(root, rel, allow_build=artifact)
        if path_issue is not None:
            issues.append(path_issue)
            continue
        if path is None or not path.is_file():
            if artifact:
                issues.append(f"missing artifact: {rel}")
            else:
                issues.append(f"missing file: {rel}")
            if rel == "LICENSE":
                issues.append("missing required licence: LICENSE")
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
        issues.extend(_check_policy(rel, info, artifact=artifact))
        if rel == "LICENSE":
            try:
                lic_text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                lic_text = ""
            if "Apache License" not in lic_text or "Version 2.0" not in lic_text:
                issues.append("LICENSE is not Apache License 2.0")

    skip_rels: set[str] = set()
    if manifest_path is not None and str(manifest_path) != "-":
        try:
            mp = Path(manifest_path).resolve()
            skip_rels.add(mp.relative_to(root).as_posix())
        except (OSError, ValueError):
            pass
    classification = classify_tree(root, manifest, ignore_paths=skip_rels)
    report.update(classification)
    report["manifest_files"] = len(files)
    if not skip_unexpected:
        for rel in classification["tracked_modifications"]:
            status = classification["tracked_status"].get(rel, "")
            suffix = f" ({status})" if status else ""
            issues.append(f"modified tracked file: {rel}{suffix}")
        symlink_set = set(classification["symlinks"])
        for rel in classification["untracked_files"]:
            if rel in skip_rels:
                continue
            if rel in symlink_set:
                issues.append(f"unexpected symlink: {rel}")
            elif rel in expected:
                issues.append(f"untracked manifest entry: {rel}")
            else:
                issues.append(f"unexpected file: {rel}")
        for rel in classification["missing_manifest_entries"]:
            issues.append(
                f"missing manifest entry: {rel} (tracked file not in manifest)"
            )
        for rel in classification["extra_manifest_entries"]:
            if is_legacy_excluded(rel):
                continue
            issues.append(
                f"extra manifest entry: {rel} (not tracked in repository)"
            )
    return sorted(set(issues)), report


def verify_manifest(
    manifest: dict,
    root: Path | str = ROOT,
    *,
    skip_unexpected: bool = False,
    manifest_path: Path | str | None = None,
) -> list[str]:
    """Verify files on disk against a manifest; return sorted issue strings."""
    issues, _report = verify_manifest_report(
        manifest, root,
        skip_unexpected=skip_unexpected,
        manifest_path=manifest_path,
    )
    return issues


def stage_bundle(
    manifest: dict,
    source_root: Path | str,
    out_dir: Path | str,
    *,
    force: bool = False,
) -> Path:
    """Materialize the manifest into ``out_dir`` plus ``manifest.json``."""
    source_root = Path(source_root).resolve()
    out_raw = Path(out_dir)
    if out_raw.is_symlink():
        raise ManifestError(f"bundle output must not be a symlink: {out_raw}")
    out = out_raw.resolve()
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
        if rel == ARCHIVE_MANIFEST_NAME:
            raise ManifestError(
                f"manifest path collides with bundle metadata: {rel}"
            )
        artifact = item.get("category") == "artifact"
        src, path_issue = _resolve_release_path(
            source_root, rel, allow_build=artifact
        )
        if path_issue is not None:
            raise ManifestError(path_issue)
        if src is None or not src.is_file():
            raise ManifestError(f"missing source file while staging: {rel}")
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            raise ManifestError(f"bundle destination is a symlink: {rel}")
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o755 if item.get("executable") else 0o644)
        # Reproducible bundle: normalize mtimes away from wall-clock time.
        os.utime(dst, (0, 0))
    manifest_path = out / "manifest.json"
    write_manifest(manifest, manifest_path)
    os.chmod(manifest_path, 0o644)
    os.utime(manifest_path, (0, 0))
    return manifest_path


class _HashingSink:
    """Streaming writer that also computes SHA-256 (optionally backed by a file)."""

    def __init__(self, raw=None) -> None:
        self.raw = raw
        self.hasher = hashlib.sha256()
        self.offset = 0

    def write(self, data: bytes) -> int:
        self.hasher.update(data)
        self.offset += len(data)
        if self.raw is not None:
            self.raw.write(data)
        return len(data)

    def tell(self) -> int:
        return self.offset

    def flush(self) -> None:
        if self.raw is not None:
            self.raw.flush()

    def hexdigest(self) -> str:
        return self.hasher.hexdigest()


class _VerifyingReader:
    """File reader that hashes bytes as tarfile streams them."""

    def __init__(self, handle) -> None:
        self.handle = handle
        self.hasher = hashlib.sha256()
        self.count = 0

    def read(self, size: int = -1) -> bytes:
        data = self.handle.read(size)
        if data:
            self.hasher.update(data)
            self.count += len(data)
        return data


def _archive_tarinfo(name: str, size: int, executable: bool) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mtime = 0
    info.mode = 0o755 if executable else 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.type = tarfile.REGTYPE
    info.linkname = ""
    return info


def _write_bundle_archive(
    manifest: dict,
    source_root: Path | str,
    out_path: Path | str | None = None,
) -> tuple[str, int]:
    """Write (or digest) a deterministic USTAR archive of the manifest payload.

    Entries are path-sorted (including ``manifest.json``), timestamps are fixed
    to 0, uid/gid are 0 with empty user/group names, and modes are normalized
    from the manifest executable bit (0644/0755).  No symlinks are followed or
    archived.
    """
    source_root = Path(source_root).resolve()
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise ManifestError("cannot archive an invalid manifest")
    listed: dict[str, dict] = {}
    for item in manifest["files"]:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ManifestError("malformed file entry in manifest")
        rel = item["path"]
        if rel in listed:
            raise ManifestError(f"duplicate manifest path: {rel}")
        listed[rel] = item
    if ARCHIVE_MANIFEST_NAME in listed:
        raise ManifestError(
            f"manifest path collides with archive metadata: {ARCHIVE_MANIFEST_NAME}"
        )
    manifest_bytes = canonical_json(manifest).encode("utf-8")
    names = sorted([ARCHIVE_MANIFEST_NAME, *listed])

    raw_file = None
    tmp_path: Path | None = None
    try:
        if out_path is not None:
            out = Path(out_path)
            if out.is_symlink():
                raise ManifestError(f"archive output must not be a symlink: {out}")
            out = out.resolve()
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out.with_name(out.name + ".tmp")
            raw_file = open(tmp_path, "wb")
            sink = _HashingSink(raw_file)
        else:
            sink = _HashingSink()
        with tarfile.open(
            fileobj=sink, mode="w", format=ARCHIVE_FORMAT, encoding="utf-8"
        ) as tf:
            for name in names:
                if name == ARCHIVE_MANIFEST_NAME:
                    info = _archive_tarinfo(name, len(manifest_bytes), False)
                    tf.addfile(info, io.BytesIO(manifest_bytes))
                    continue
                item = listed[name]
                artifact = item.get("category") == "artifact"
                rel = item["path"]
                src, path_issue = _resolve_release_path(
                    source_root, rel, allow_build=artifact
                )
                if path_issue is not None:
                    raise ManifestError(path_issue)
                if src is None or not src.is_file():
                    raise ManifestError(f"missing source file while archiving: {rel}")
                expected_size = item.get("size")
                expected_sha = item.get("sha256")
                if not isinstance(expected_size, int) or expected_size < 0:
                    raise ManifestError(f"invalid manifest size: {rel}")
                if not isinstance(expected_sha, str):
                    raise ManifestError(f"invalid manifest digest: {rel}")
                st = src.stat()
                if st.st_size != expected_size:
                    raise ManifestError(f"source size mismatch while archiving: {rel}")
                executable = bool(item.get("executable"))
                info = _archive_tarinfo(name, expected_size, executable)
                with open(src, "rb") as handle:
                    reader = _VerifyingReader(handle)
                    tf.addfile(info, reader)
                    if reader.count != expected_size:
                        raise ManifestError(
                            f"short read while archiving: {rel}"
                        )
                    if reader.hasher.hexdigest() != expected_sha:
                        raise ManifestError(
                            f"source digest mismatch while archiving: {rel}"
                        )
        sink.flush()
        digest = sink.hexdigest()
        archive_size = sink.offset
        if raw_file is not None:
            raw_file.flush()
            os.fsync(raw_file.fileno())
            raw_file.close()
            raw_file = None
            assert tmp_path is not None and out_path is not None
            final = Path(out_path).resolve()
            os.replace(tmp_path, final)
            tmp_path = None
            os.chmod(final, 0o644)
            os.utime(final, (0, 0))
        return digest, archive_size
    finally:
        if raw_file is not None:
            raw_file.close()
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass


def create_bundle_archive(
    manifest: dict, source_root: Path | str, archive_path: Path | str
) -> str:
    """Create a deterministic source bundle archive and return its SHA-256."""
    digest, _size = _write_bundle_archive(
        manifest, source_root, out_path=archive_path
    )
    return digest


def archive_digest(manifest: dict, source_root: Path | str) -> str:
    """Return the deterministic archive SHA-256 without writing a file."""
    digest, _size = _write_bundle_archive(manifest, source_root, out_path=None)
    return digest


def verify_bundle_archive(
    archive_path: Path | str,
    manifest: dict,
    *,
    expected_sha256: str | None = None,
) -> list[str]:
    """Verify a deterministic archive's digest, ordering, modes and contents."""
    issues: list[str] = []
    path = Path(archive_path)
    try:
        hasher = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(HASH_CHUNK), b""):
                hasher.update(chunk)
        actual_digest = hasher.hexdigest()
    except OSError as exc:
        return [f"cannot read bundle archive: {exc}"]
    if expected_sha256 is not None and actual_digest != expected_sha256:
        issues.append(
            f"bundle archive digest mismatch: {actual_digest} != {expected_sha256}"
        )

    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, list):
        return sorted(set(issues + ["manifest has no files list"]))
    listed = {
        item["path"]: item for item in files
        if isinstance(item, dict) and isinstance(item.get("path"), str)
    }
    expected_names = sorted([ARCHIVE_MANIFEST_NAME, *listed])
    try:
        with tarfile.open(path, "r:") as tf:
            members = tf.getmembers()
            names = [member.name for member in members]
            if names != sorted(names):
                issues.append("bundle archive ordering is not deterministic")
            if len(set(names)) != len(names):
                issues.append("bundle archive contains duplicate entries")
            for name in sorted(set(names) - set(expected_names)):
                issues.append(f"unexpected archive member: {name}")
            for name in sorted(set(expected_names) - set(names)):
                issues.append(f"missing archive member: {name}")
            manifest_bytes = canonical_json(manifest).encode("utf-8")
            for member in members:
                name = member.name
                if not member.isfile():
                    issues.append(f"archive member is not a regular file: {name}")
                    continue
                if member.mtime != 0:
                    issues.append(f"archive member mtime not normalized: {name}")
                if (member.uid != 0 or member.gid != 0
                        or member.uname != "" or member.gname != ""):
                    issues.append(f"archive member owner not normalized: {name}")
                if name == ARCHIVE_MANIFEST_NAME:
                    want_mode = 0o644
                    try:
                        data = tf.extractfile(member).read()
                    except (KeyError, OSError) as exc:
                        issues.append(f"cannot read archive manifest: {exc}")
                        continue
                    if data != manifest_bytes:
                        issues.append("archive manifest differs from manifest input")
                else:
                    item = listed.get(name)
                    if item is None:
                        continue
                    executable = bool(item.get("executable"))
                    want_mode = 0o755 if executable else 0o644
                    try:
                        handle = tf.extractfile(member)
                    except (KeyError, OSError) as exc:
                        issues.append(f"cannot read archive member: {name} ({exc})")
                        continue
                    if handle is None:
                        issues.append(f"cannot read archive member: {name}")
                        continue
                    h = hashlib.sha256()
                    size = 0
                    for chunk in iter(lambda: handle.read(HASH_CHUNK), b""):
                        h.update(chunk)
                        size += len(chunk)
                    if size != item.get("size"):
                        issues.append(f"archive member size mismatch: {name}")
                    if h.hexdigest() != item.get("sha256"):
                        issues.append(f"archive member digest mismatch: {name}")
                if member.mode != want_mode:
                    issues.append(
                        f"archive member mode mismatch: {name} "
                        f"({oct(member.mode)} != {oct(want_mode)})"
                    )
    except (tarfile.TarError, OSError) as exc:
        issues.append(f"cannot read bundle archive: {exc}")
    return sorted(set(issues))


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
        "files={files} bytes={total_bytes} legacy_excluded={legacy_excluded} "
        "manifest_sha256={digest}".format(
            **{
                "files": manifest["summary"]["files"],
                "total_bytes": manifest["summary"]["total_bytes"],
                "legacy_excluded": manifest["policy"]["legacy_excluded_count"],
                "digest": manifest_digest(manifest),
            }
        ),
        file=sys.stderr if args.out == "-" else sys.stdout,
    )
    return 0


def _load_manifest(manifest_arg: str) -> tuple[dict | None, str | None]:
    manifest_path = Path(manifest_arg).resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"cannot read manifest: {exc}"
    return manifest, None


def _file_sha256(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(HASH_CHUNK), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def verify_manifest_file_digest(
    manifest_path: Path, expected_sha256: str | None = None
) -> tuple[str | None, list[str]]:
    """Verify canonical manifest bytes and return (sha256, issues).

    The manifest digest is the SHA-256 of the canonical sorted JSON written by
    ``write_manifest`` (including the trailing LF).  Recomputing it from disk
    twice must produce the same value, and optional *expected_sha256* pins
    the digest for a reproducible release bundle.
    """
    issues: list[str] = []
    try:
        raw1 = manifest_path.read_bytes()
    except OSError as exc:
        return None, [f"cannot read manifest file: {exc}"]
    try:
        manifest = json.loads(raw1.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [f"cannot parse manifest file: {exc}"]
    canonical = canonical_json(manifest).encode("utf-8")
    if raw1 != canonical:
        issues.append("manifest file is not canonical deterministic JSON")
    digest = hashlib.sha256(canonical).hexdigest()
    try:
        raw2 = manifest_path.read_bytes()
    except OSError as exc:
        issues.append(f"cannot re-read manifest file: {exc}")
        raw2 = b""
    if raw2 != raw1:
        issues.append("manifest file changed while verifying")
    manifest2 = json.loads(raw2.decode("utf-8")) if raw2 else None
    digest2 = hashlib.sha256(
        canonical_json(manifest2).encode("utf-8")
    ).hexdigest() if manifest2 is not None else None
    if digest2 != digest:
        issues.append("manifest digest is not reproducible across two reads")
    if expected_sha256 is not None and digest != expected_sha256:
        issues.append(
            f"manifest digest mismatch: {digest} != {expected_sha256}"
        )
    return digest, issues


def _cmd_verify(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).resolve()
    manifest, load_error = _load_manifest(args.manifest)
    if load_error is not None or manifest is None:
        print(f"ERROR: {load_error or 'cannot read manifest'}", file=sys.stderr)
        return 1
    issues, report = verify_manifest_report(
        manifest,
        Path(args.root).resolve(),
        skip_unexpected=args.skip_unexpected,
        manifest_path=manifest_path,
    )
    manifest_sha, digest_issues = verify_manifest_file_digest(
        manifest_path, args.manifest_sha256
    )
    issues.extend(digest_issues)
    if args.verify_twice and manifest_sha is not None:
        _sha2, issues2 = verify_manifest_file_digest(
            manifest_path, args.manifest_sha256
        )
        issues.extend(issues2)
    archive_digest_value: str | None = None
    if args.archive:
        archive_path = Path(args.archive).resolve()
        issues.extend(verify_bundle_archive(
            archive_path, manifest, expected_sha256=args.archive_sha256
        ))
        archive_digest_value = _file_sha256(archive_path)
        if args.verify_twice:
            archive_digest2 = _file_sha256(archive_path)
            if archive_digest2 != archive_digest_value:
                issues.append("bundle archive changed while verifying")
    elif args.archive_sha256:
        issues.append("--archive-sha256 requires --archive")
    if args.check_git:
        root = Path(args.root).resolve()
        try:
            rev = git_revision(root)
            if rev["dirty"]:
                issues.append(
                    "dirty git tree: " + ", ".join(rev["dirty_files"][:8])
                )
            if args.trailer:
                issues.extend(check_commit_trailer(rev["body"], args.trailer))
            revision = manifest.get("revision") if isinstance(manifest, dict) else None
            if not isinstance(revision, dict):
                revision = {}
            recorded = revision.get("commit")
            if recorded and rev["commit"] != recorded:
                issues.append(
                    f"manifest commit {recorded[:12]} != HEAD {rev['commit'][:12]}"
                )
            recorded_tree = revision.get("tree")
            if recorded_tree and rev["tree"] != recorded_tree:
                issues.append(
                    f"manifest tree {recorded_tree[:12]} != HEAD {rev['tree'][:12]}"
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
    files = len(manifest.get("files", []))
    summary = manifest.get("summary") if isinstance(manifest.get("summary"), dict) else {}
    total_bytes = summary.get("total_bytes", 0)
    tracked_mods = len(report.get("tracked_modifications", []))
    untracked = len(report.get("untracked_files", []))
    ignored = len(report.get("ignored_artifacts", []))
    line = (
        f"release manifest verified: files={files} bytes={total_bytes} "
        f"manifest_sha256={manifest_sha or manifest_digest(manifest)} "
        f"tracked_modifications={tracked_mods} untracked={untracked} "
        f"ignored_artifacts={ignored}"
    )
    if args.archive:
        line += f" archive_sha256={archive_digest_value}"
    line += f" path={manifest_path}"
    print(line)
    return 0


def _cmd_bundle(args: argparse.Namespace) -> int:
    source_root = Path(args.root).resolve()
    if args.skip_if_dirty:
        try:
            rev = git_revision(source_root)
        except ManifestError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if rev["dirty"]:
            print("RELEASE-BUNDLE: SKIP dirty worktree: "
                  + ", ".join(rev["dirty_files"][:8]))
            return 77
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
    manifest_sha, manifest_issues = verify_manifest_file_digest(manifest_path)
    if manifest_issues:
        for issue in manifest_issues:
            print(f"ERROR: {issue}", file=sys.stderr)
        return 1
    # Always verify the staged manifest digest twice from disk; --verify-twice
    # additionally repeats the independent archive digest.
    _manifest_sha2, manifest_issues2 = verify_manifest_file_digest(
        manifest_path, manifest_sha
    )
    if manifest_issues2:
        for issue in manifest_issues2:
            print(f"ERROR: {issue}", file=sys.stderr)
        return 1
    archive_path: Path | None = None
    try:
        if args.archive:
            archive_path = Path(args.archive).resolve()
            digest = create_bundle_archive(manifest, source_root, archive_path)
            archive_issues = verify_bundle_archive(
                archive_path, manifest, expected_sha256=digest
            )
            if archive_issues:
                raise ManifestError("; ".join(archive_issues))
        else:
            digest = archive_digest(manifest, source_root)
        if args.verify_twice:
            digest2 = archive_digest(manifest, source_root)
            if digest2 != digest:
                raise ManifestError(
                    f"non-reproducible bundle archive digest: {digest} != {digest2}"
                )
    except (ManifestError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        f"release bundle: {Path(args.out_dir).resolve()} "
        f"({manifest['summary']['files']} files, "
        f"{manifest['summary']['total_bytes']} bytes)"
    )
    archive_note = f" archive={archive_path}" if archive_path else ""
    print(
        f"bundle archive: sha256={digest} "
        f"entries={manifest['summary']['files'] + 1} "
        f"manifest_sha256={manifest_digest(manifest)}"
        f"{archive_note}"
    )
    return 0


def _cmd_archive(args: argparse.Namespace) -> int:
    manifest, load_error = _load_manifest(args.manifest)
    if load_error is not None or manifest is None:
        print(f"ERROR: {load_error or 'cannot read manifest'}", file=sys.stderr)
        return 1
    if not isinstance(manifest, dict):
        print("ERROR: unsupported manifest schema: None", file=sys.stderr)
        return 1
    if manifest.get("schema") != SCHEMA:
        print(
            f"ERROR: unsupported manifest schema: "
            f"{manifest.get('schema')!r}",
            file=sys.stderr,
        )
        return 1
    out = Path(args.out).resolve()
    manifest_path = Path(args.manifest).resolve()
    manifest_sha, manifest_file_issues = verify_manifest_file_digest(manifest_path)
    try:
        digest = create_bundle_archive(manifest, Path(args.root).resolve(), out)
        issues = list(manifest_file_issues)
        issues.extend(verify_bundle_archive(
            out, manifest, expected_sha256=args.expected_sha256 or digest
        ))
        if args.verify_twice:
            second = archive_digest(manifest, Path(args.root).resolve())
            if second != digest:
                issues.append(
                    f"non-reproducible bundle archive digest: {digest} != {second}"
                )
            _manifest_sha2, manifest_issues2 = verify_manifest_file_digest(
                manifest_path, manifest_sha)
            issues.extend(manifest_issues2)
        if issues:
            raise ManifestError("; ".join(issues))
    except (ManifestError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        f"bundle archive: {out} sha256={digest} "
        f"entries={len(manifest.get('files', [])) + 1} "
        f"manifest_sha256={manifest_sha or manifest_digest(manifest)}"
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
    verify.add_argument("--archive", default=None,
                        help="also verify a deterministic bundle archive against "
                             "the manifest")
    verify.add_argument("--archive-sha256", default=None,
                        help="expected SHA-256 for --archive")
    verify.add_argument("--manifest-sha256", default=None,
                        help="expected canonical manifest SHA-256")
    verify.add_argument("--verify-twice", action="store_true",
                        help="verify manifest/archive digests twice")
    verify.add_argument("--trailer", default=DEFAULT_TRAILER)
    verify.set_defaults(func=_cmd_verify)

    archive = sub.add_parser(
        "archive", help="create/verify a deterministic normalized source archive"
    )
    archive.add_argument("--manifest", required=True)
    archive.add_argument("--root", default=str(ROOT))
    archive.add_argument("--out", required=True)
    archive.add_argument("--expected-sha256", default=None)
    archive.add_argument("--verify-twice", action="store_true",
                         help="recompute the archive and manifest digests "
                              "independently and require identical results")
    archive.set_defaults(func=_cmd_archive)

    bundle = sub.add_parser(
        "bundle", help="materialize the manifest files plus manifest.json"
    )
    _add_build_args(bundle)
    bundle.add_argument("--out-dir", default=str(ROOT / "build" / "release-bundle"))
    bundle.add_argument("--force", action="store_true",
                        help="replace the contents of a non-empty --out-dir")
    bundle.add_argument("--archive", default=None,
                        help="also write a deterministic source archive")
    bundle.add_argument("--verify-twice", action="store_true",
                        help="recompute the archive digest independently and "
                             "require an identical result")
    bundle.add_argument("--skip-if-dirty", action="store_true",
                        help="exit 77 with SKIP when the git worktree is dirty")
    bundle.set_defaults(func=_cmd_bundle)

    args = ap.parse_args(argv)
    if getattr(args, "out", None) is None and args.command == "build":
        args.out = str(Path(args.root).resolve() / "build" / "release-bundle" /
                       "manifest.json")
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
