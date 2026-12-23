#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic clean-room, licence, vendor-name and security audit.

This is a repository hygiene audit over every git-tracked deliverable and
document.  It does not replace legal review and it does not turn a static scan
into a conformance claim.  It checks:

* licence: ``LICENSE`` is Apache-2.0, third-party notices exist, every present
  ``SPDX-License-Identifier`` is Apache-2.0-only and new audit tooling carries
  an Apache-2.0 header;
* clean-room/vendor names: no forbidden vendor tokens in tracked paths or
  document/source content, with generic uses such as ``bare-metal`` and the
  lowercase verb ``arm`` explicitly allowed;
* security: no tracked symlinks, no tracked binary blobs outside the allowed
  document images, and no private-key/credential-shaped secrets.

Legacy tensor/MMA/LLM source assets remain tracked history for the reasons in
``docs/21-graphics-gpu-plan.md``; this audit still checks their paths and
licence headers but does not re-classify their content as product evidence.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import release_manifest as rm  # noqa: E402

SCHEMA = "aurora-clean-room-audit/1"
HEADER_LINES = 40

# The policy definition and its negative-test fixtures intentionally contain
# literal forbidden tokens/secret markers to prove the scanner and release
# manifest reject them.  They are still path/SPDX checked, but their deliberate
# negative fixtures are not content-scanned.
POLICY_SELF_FILES = frozenset({
    "scripts/release_manifest.py",
    "tests/test_release_manifest.py",
    "scripts/clean_room_audit.py",
    "tests/test_clean_room_audit.py",
    "tests/soc/run_portable.py",
    "tests/test_soc_portable.py",
})

REQUIRED_SPDX_PATHS = tuple(sorted(
    set(rm.REQUIRED_SPDX_PATHS) | {"scripts/clean_room_audit.py"}))

SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*([A-Za-z0-9.+-]+)")

STANDARD_VENDOR_TOKENS = sorted(
    (t for t in rm.FORBIDDEN_VENDOR_TOKENS if t not in {"arm", "metal"}),
    key=lambda token: (-len(token), token),
)
STANDARD_VENDOR_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:" + "|".join(
        re.escape(token) for token in STANDARD_VENDOR_TOKENS
    ) + r")(?![A-Za-z0-9_])")
ARM_VENDOR_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:ARM|Arm)(?![A-Za-z0-9_-])")
METAL_VENDOR_RE = re.compile(
    r"(?i)(?<!bare-)(?<!bare )(?<![A-Za-z0-9_-])metal(?![A-Za-z0-9_-])")

SECRET_PATTERNS = (
    ("private-key",
     re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("openai-style-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
)

TEXT_SOURCE_SUFFIXES = frozenset({
    ".c", ".cc", ".cpp", ".h", ".hh", ".hpp", ".py", ".scala", ".s", ".S",
    ".sv", ".v", ".sh", ".ld", ".comp", ".frag", ".vert", ".bazel", ".bzl",
    ".sbt", ".properties",
})


class AuditError(RuntimeError):
    """Repository cannot be audited (for example not a git work tree)."""


def _git_entries(root: Path) -> list[dict]:
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-s", "-z"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120,
    )
    if proc.returncode != 0:
        raise AuditError(
            "git ls-files failed: "
            + proc.stderr.decode("utf-8", "replace").strip())
    entries: list[dict] = []
    for raw in proc.stdout.split(b"\x00"):
        if not raw:
            continue
        meta, sep, path_raw = raw.partition(b"\t")
        if not sep:
            raise AuditError(f"unparseable git ls-files entry: {raw!r}")
        parts = meta.decode("ascii").split()
        if len(parts) != 3:
            raise AuditError(f"unparseable git ls-files metadata: {meta!r}")
        mode, oid, stage = parts
        entries.append({
            "mode": mode,
            "oid": oid,
            "stage": int(stage),
            "path": path_raw.decode("utf-8", "replace"),
        })
    return entries


def _is_binary(data: bytes) -> bool:
    return b"\x00" in data[:4096]


def _vendor_matches(line: str) -> list[str]:
    found = {m.group(0).lower() for m in STANDARD_VENDOR_RE.finditer(line)}
    found.update(m.group(0).lower() for m in ARM_VENDOR_RE.finditer(line))
    found.update(m.group(0).lower() for m in METAL_VENDOR_RE.finditer(line))
    return sorted(found)


def audit_repo(root: Path) -> dict:
    entries = _git_entries(root)
    issues: list[dict] = []
    counts = {
        "tracked_files": len(entries),
        "gitlinks": 0,
        "text_files": 0,
        "binary_files": 0,
        "legacy_excluded": 0,
        "vendor_path_issues": 0,
        "vendor_content_issues": 0,
        "license_issues": 0,
        "security_issues": 0,
        "spdx_header_files": 0,
        "spdx_missing_source_files": 0,
    }

    def add(kind: str, path: str, detail: str, line: int | None = None) -> None:
        issue = {"kind": kind, "path": path, "detail": detail}
        if line is not None:
            issue["line"] = line
        issues.append(issue)

    # Repository-level licence checks.
    license_path = root / "LICENSE"
    if not license_path.is_file():
        counts["license_issues"] += 1
        add("license", "LICENSE", "missing LICENSE file")
    else:
        text = license_path.read_text(encoding="utf-8", errors="replace")
        if "Apache License" not in text or "Version 2.0" not in text:
            counts["license_issues"] += 1
            add("license", "LICENSE", "LICENSE is not Apache License 2.0")
    notices_path = root / "THIRD_PARTY_NOTICES.md"
    if not notices_path.is_file():
        counts["license_issues"] += 1
        add("license", "THIRD_PARTY_NOTICES.md",
            "missing third-party notices file")
    else:
        notices = notices_path.read_text(encoding="utf-8", errors="replace")
        if "Apache" not in notices:
            counts["license_issues"] += 1
            add("license", "THIRD_PARTY_NOTICES.md",
                "notices do not identify Aurora's Apache licence")

    for entry in sorted(entries, key=lambda item: item["path"]):
        rel = entry["path"]
        mode = entry["mode"]
        path = root / rel
        if rm.is_legacy_excluded(rel):
            counts["legacy_excluded"] += 1

        tokens = rm._tokenize_path(rel)
        bad_vendor = sorted(tokens & rm.FORBIDDEN_VENDOR_TOKENS)
        if bad_vendor:
            counts["vendor_path_issues"] += len(bad_vendor)
            for token in bad_vendor:
                add("vendor-path", rel,
                    f"forbidden vendor token in path: {token}")

        if mode == "120000":
            counts["security_issues"] += 1
            add("security", rel, "tracked symlink is not allowed")
            continue
        if mode == "160000":
            counts["gitlinks"] += 1
            continue
        if not path.is_file():
            counts["security_issues"] += 1
            add("security", rel, "tracked file is missing from the worktree")
            continue

        data = path.read_bytes()
        suffix = path.suffix.lower()
        if _is_binary(data) or suffix in rm.FORBIDDEN_BINARY_SUFFIXES:
            counts["binary_files"] += 1
            allowed_png = (
                rel.startswith("docs/images/") and suffix == ".png"
                and data.startswith(rm.PNG_MAGIC)
            )
            if not allowed_png:
                counts["security_issues"] += 1
                add("security", rel,
                    "tracked binary blob outside allowed docs/images/*.png")
            if _is_binary(data):
                continue
        counts["text_files"] += 1
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()

        header = "\n".join(lines[:HEADER_LINES])
        spdx_values = [m.strip() for m in SPDX_RE.findall(header)]
        if spdx_values:
            counts["spdx_header_files"] += 1
            for value in spdx_values:
                if value != "Apache-2.0":
                    counts["license_issues"] += 1
                    add("license", rel,
                        f"non-Apache SPDX header: {value}")
        if rel in REQUIRED_SPDX_PATHS and "Apache-2.0" not in spdx_values:
            counts["license_issues"] += 1
            add("license", rel,
                "required audit tooling lacks Apache-2.0 SPDX header")
        if (suffix in TEXT_SOURCE_SUFFIXES or rel.startswith("scripts/")
                or rel.startswith("tests/")) and not spdx_values:
            counts["spdx_missing_source_files"] += 1

        if rel in POLICY_SELF_FILES:
            continue

        for lineno, line in enumerate(lines, 1):
            matches = _vendor_matches(line)
            if matches:
                counts["vendor_content_issues"] += len(matches)
                for token in matches:
                    add("vendor-content", rel,
                        f"forbidden vendor name in content: {token}", lineno)
            for name, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    counts["security_issues"] += 1
                    add("security", rel,
                        f"credential-shaped secret marker: {name}", lineno)

    issues.sort(key=lambda item: (
        item["path"], item.get("line", 0), item["kind"], item["detail"]))
    status = "PASS" if not issues else "FAIL"
    return {
        "schema": SCHEMA,
        "status": status,
        "scope": "all git-tracked deliverables and documents; static audit, "
                 "not legal review or conformance evidence",
        "policy": {
            "license": "Apache-2.0-only",
            "spdx_rule": "every present SPDX identifier must be Apache-2.0; "
                         "required audit tooling must carry Apache-2.0 SPDX",
            "vendor_name_rule": "no vendor tokens in tracked paths/content; "
                                "bare-metal and lowercase arm are allowed",
            "secret_rule": "no private-key/credential-shaped strings",
            "policy_self_files": sorted(POLICY_SELF_FILES),
        },
        "counts": counts,
        "issues": issues,
        "notes": [
            "legacy out-of-product accelerator assets are counted and still "
            "path/SPDX checked; their historical content is not product scope",
            "missing SPDX headers on older baseline source files are reported "
            "as spdx_missing_source_files and are a documented coverage gap; "
            "every present header is checked",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(ROOT),
                    help="git repository/worktree root to audit")
    ap.add_argument("--out", default="",
                    help="optional JSON report path")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    try:
        record = audit_repo(root)
    except AuditError as exc:
        print(f"CLEAN-ROOM AUDIT: ERROR {exc}", file=sys.stderr)
        return 2
    if args.out:
        out = Path(args.out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
    counts = record["counts"]
    print(
        f"CLEAN-ROOM AUDIT: {record['status']} "
        f"tracked={counts['tracked_files']} issues={len(record['issues'])} "
        f"vendor_path={counts['vendor_path_issues']} "
        f"vendor_content={counts['vendor_content_issues']} "
        f"license={counts['license_issues']} "
        f"security={counts['security_issues']} "
        f"spdx_files={counts['spdx_header_files']} "
        f"spdx_missing_sources={counts['spdx_missing_source_files']}")
    for issue in record["issues"][:20]:
        where = issue["path"] + (
            f":{issue['line']}" if "line" in issue else "")
        print(f"  {issue['kind']}: {where}: {issue['detail']}")
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
