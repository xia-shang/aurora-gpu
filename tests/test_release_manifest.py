#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and negative tests for the deterministic release manifest tool.

The tests build small throw-away git repositories so they are portable and
offline: no RTL, Verilator or network is involved.  They cover clean-tree and
commit-trailer checks, missing/modified/unexpected file detection, forbidden
vendor/legacy paths and blobs, Apache-2.0-only headers, deterministic ordering
and reproducible JSON independent of file timestamps.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import release_manifest as rm  # noqa: E402


BASE_FILES = {
    ".gitignore": "build/\n",
    "LICENSE": "Apache License\nVersion 2.0, January 2004\n",
    "README.md": "# Aurora fixture\n",
    "THIRD_PARTY_NOTICES.md": "Aurora is Apache-2.0.\n",
    "docs/06-verification.md": "# Verification\n",
    "docs/17-release-gate.md": "# Release gate\n",
    "scripts/release_gate.py": "#!/usr/bin/env python3\n",
    "scripts/release_manifest.py": (
        "#!/usr/bin/env python3\n# SPDX-License-Identifier: Apache-2.0\n"
    ),
    "scripts/run_release_gate.sh": "#!/bin/sh\necho gate\n",
    "tests/test_release_manifest.py": "# SPDX-License-Identifier: Apache-2.0\n",
}


class GitFixture:
    """Small clean git repository with the required release paths."""

    def __init__(self, tmp: str | Path) -> None:
        self.root = Path(tmp)
        self.root.mkdir(parents=True, exist_ok=True)
        self._env = os.environ.copy()
        self._env.update({
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "LC_ALL": "C",
        })
        self.git("init", "-q")
        self.git("config", "user.name", "Release Manifest Test")
        self.git("config", "user.email", "release-test@example.invalid")
        self.git("config", "commit.gpgsign", "false")
        for rel, content in BASE_FILES.items():
            self.write(rel, content)

    def git(self, *args: str) -> str:
        p = subprocess.run(
            ["git", "-C", str(self.root), *args],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=self._env, text=True,
        )
        if p.returncode != 0:
            raise AssertionError(f"git {' '.join(args)} failed: {p.stderr}")
        return p.stdout

    def write(self, rel: str, content: str | bytes) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        return path

    def commit(self, subject: str = "test fixture",
               trailer: str | None = rm.DEFAULT_TRAILER,
               *, add_all: bool = True) -> str:
        if add_all:
            self.git("add", "-A")
        args = ["commit", "-q", "-m", subject]
        if trailer is not None:
            args += ["-m", trailer]
        self.git(*args)
        return self.git("rev-parse", "HEAD").strip()


class ReleaseManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.repo = GitFixture(self.tmp / "repo")
        self.repo.commit("base fixture")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def manifest(self, repo: GitFixture | None = None, **kwargs):
        repo = repo or self.repo
        return rm.build_manifest(repo.root, **kwargs)

    def test_build_is_deterministic_sorted_and_timestamp_free(self) -> None:
        self.repo.write("docs/z-last.md", "z\n")
        self.repo.write("docs/a-first.md", "a\n")
        self.repo.commit()

        manifest, issues = self.manifest()
        self.assertEqual(issues, [])
        paths = [entry["path"] for entry in manifest["files"]]
        self.assertEqual(paths, sorted(paths))
        self.assertEqual(manifest["schema"], rm.SCHEMA)
        self.assertEqual(manifest["license"], "Apache-2.0")
        self.assertTrue(manifest["revision"]["clean"])
        self.assertEqual(
            manifest["revision"]["commit"],
            self.repo.git("rev-parse", "HEAD").strip(),
        )
        required = {e["path"]: e["required"] for e in manifest["files"]}
        self.assertTrue(required["LICENSE"])
        self.assertTrue(required["docs/17-release-gate.md"])

        text1 = rm.canonical_json(manifest)
        for rel in ("README.md", "docs/a-first.md", "docs/17-release-gate.md"):
            os.utime(self.repo.root / rel, (123456789, 123456789))
        manifest2, issues2 = self.manifest()
        self.assertEqual(issues2, [])
        self.assertEqual(text1, rm.canonical_json(manifest2))
        lowered = text1.lower()
        for forbidden in ("timestamp", "mtime", "started_utc", "finished_utc"):
            self.assertNotIn(forbidden, lowered)

    def test_modified_file_detected(self) -> None:
        manifest, issues = self.manifest()
        self.assertEqual(issues, [])
        self.repo.write("README.md", "# changed after manifest\n")
        verify = rm.verify_manifest(manifest, self.repo.root)
        self.assertTrue(
            any("modified file" in issue and "README.md" in issue
                for issue in verify),
            verify,
        )

    def test_untracked_file_detected(self) -> None:
        manifest, issues = self.manifest()
        self.assertEqual(issues, [])
        self.repo.write("docs/untracked.txt", "not in the manifest\n")
        verify = rm.verify_manifest(manifest, self.repo.root)
        self.assertIn("unexpected file: docs/untracked.txt", verify)

    def test_missing_artifact_detected(self) -> None:
        artifact = self.repo.write("build/gpu-fw/gpu_fw.bin", b"\x00AURORA")
        manifest, issues = self.manifest(artifacts=["build/gpu-fw/gpu_fw.bin"])
        self.assertEqual(issues, [])
        entries = {e["path"]: e for e in manifest["files"]}
        self.assertEqual(entries["build/gpu-fw/gpu_fw.bin"]["category"], "artifact")
        self.assertEqual(rm.verify_manifest(manifest, self.repo.root), [])
        artifact.unlink()
        verify = rm.verify_manifest(manifest, self.repo.root)
        self.assertIn("missing artifact: build/gpu-fw/gpu_fw.bin", verify)

    def test_missing_required_path_fails_build(self) -> None:
        (self.repo.root / "docs/17-release-gate.md").unlink()
        self.repo.commit()
        _manifest, issues = self.manifest()
        self.assertIn("missing required path: docs/17-release-gate.md", issues)

    def test_dirty_tree_rejected(self) -> None:
        _manifest, issues = self.manifest()
        self.assertEqual(issues, [])
        self.repo.write("README.md", "# dirty\n")
        _manifest, issues = self.manifest()
        self.assertTrue(any(issue.startswith("dirty git tree:")
                            for issue in issues), issues)
        # A staged change is just as dirty.
        self.repo.git("add", "README.md")
        _manifest, issues = self.manifest()
        self.assertTrue(any(issue.startswith("dirty git tree:")
                            for issue in issues), issues)

    def test_forbidden_vendor_name_and_legacy_blob(self) -> None:
        self.repo.write("sw/nvidia_helper.py", "print('vendor')\n")
        self.repo.write("sw/tensor_blob.dat", b"\x00\x01NVIDIA\x02\x03")
        self.repo.commit()
        _manifest, issues = self.manifest()
        self.assertTrue(any("forbidden vendor name" in i and "nvidia_helper.py" in i
                            for i in issues), issues)
        self.assertTrue(any("forbidden legacy accelerator name" in i
                            and "tensor_blob.dat" in i for i in issues), issues)
        self.assertTrue(any("forbidden binary blob" in i
                            and "tensor_blob.dat" in i for i in issues), issues)

    def test_forbidden_vendor_marker_in_explicit_artifact(self) -> None:
        self.repo.write("build/neutral.dat", b"\x00firmware\x00NVIDIA CORP\x00")
        _manifest, issues = self.manifest(artifacts=["build/neutral.dat"])
        self.assertTrue(any("forbidden vendor/accelerator marker in blob" in i
                            and "neutral.dat" in i for i in issues), issues)

    def test_apache_only_headers(self) -> None:
        self.repo.write(
            "sw/bad_header.py",
            "#!/usr/bin/env python3\n# SPDX-License-Identifier: GPL-3.0-only\n",
        )
        self.repo.commit()
        _manifest, issues = self.manifest()
        self.assertTrue(any("non-Apache-2.0 SPDX header" in i
                            and "sw/bad_header.py" in i for i in issues), issues)

        second = GitFixture(self.tmp / "repo-no-header")
        headerless = second.write(
            "scripts/release_manifest.py", "#!/usr/bin/env python3\n"
        )
        self.assertTrue(headerless.is_file())
        second.commit()
        _manifest2, issues2 = self.manifest(second)
        self.assertTrue(any("missing Apache-2.0 SPDX header" in i
                            and "scripts/release_manifest.py" in i
                            for i in issues2), issues2)

    def test_commit_trailer_required_and_separated(self) -> None:
        no_trailer = GitFixture(self.tmp / "repo-no-trailer")
        no_trailer.commit(trailer=None)
        _manifest, issues = self.manifest(no_trailer)
        self.assertTrue(any("missing required commit trailer" in i for i in issues),
                        issues)

        inline = GitFixture(self.tmp / "repo-inline-trailer")
        inline.git("add", "-A")
        inline.git(
            "commit", "-q", "-m",
            "subject\n" + rm.DEFAULT_TRAILER,
        )
        _manifest2, issues2 = self.manifest(inline)
        self.assertTrue(any("blank line" in i for i in issues2), issues2)

    def test_scope_check_rejects_out_of_scope_change(self) -> None:
        base = self.repo.git("rev-parse", "HEAD").strip()
        self.repo.write("scripts/out_of_scope.py", "# extra\n")
        self.repo.commit("add out of scope file")
        _manifest, issues = self.manifest(
            scope_prefixes=("docs/",), scope_base=base
        )
        self.assertIn(
            "out-of-scope changed file: scripts/out_of_scope.py", issues
        )

        # A later docs-only commit is in scope relative to the previous HEAD.
        base2 = self.repo.git("rev-parse", "HEAD").strip()
        self.repo.write("docs/17-release-gate.md", "# Release gate\n\nrev\n")
        self.repo.commit("update docs")
        _manifest2, issues2 = self.manifest(
            scope_prefixes=("docs/",), scope_base=base2
        )
        self.assertEqual(issues2, [])

    def test_legacy_accelerator_assets_excluded(self) -> None:
        self.repo.write("docs/mma.md", "legacy\n")
        self.repo.write("sw/aurora_asm/mma.py", "# legacy\n")
        self.repo.commit()
        manifest, issues = self.manifest()
        self.assertEqual(issues, [])
        paths = {e["path"] for e in manifest["files"]}
        self.assertNotIn("docs/mma.md", paths)
        self.assertNotIn("sw/aurora_asm/mma.py", paths)
        self.assertEqual(manifest["policy"]["legacy_excluded_count"], 2)
        self.assertEqual(rm.verify_manifest(manifest, self.repo.root), [])

    def test_stage_bundle_and_cli_verify(self) -> None:
        manifest, issues = self.manifest()
        self.assertEqual(issues, [])
        bundle = self.tmp / "bundle"
        # The documented build -> bundle sequence may already have written
        # manifest.json into the target directory; staging replaces it.
        bundle.mkdir()
        rm.write_manifest(manifest, bundle / "manifest.json")
        manifest_path = rm.stage_bundle(manifest, self.repo.root, bundle)
        self.assertTrue((bundle / "README.md").is_file())
        self.assertEqual(int((bundle / "README.md").stat().st_mtime), 0)
        self.assertTrue(manifest_path.is_file())
        # A git-dir pointer file (as in a linked worktree) is not payload.
        (bundle / ".git").write_text("gitdir: /tmp/example\n", encoding="utf-8")
        self.assertEqual(
            rm.verify_manifest(manifest, bundle, manifest_path=manifest_path), []
        )

        tool = ROOT / "scripts" / "release_manifest.py"
        ok = subprocess.run(
            [sys.executable, str(tool), "verify",
             "--manifest", str(manifest_path), "--root", str(bundle)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)

        (bundle / "README.md").write_text("tampered\n", encoding="utf-8")
        bad = subprocess.run(
            [sys.executable, str(tool), "verify",
             "--manifest", str(manifest_path), "--root", str(bundle)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(bad.returncode, 1)
        self.assertIn("modified file", bad.stderr)

    def test_cli_build_and_failure_exit_codes(self) -> None:
        tool = ROOT / "scripts" / "release_manifest.py"
        out = self.tmp / "manifest.json"
        ok = subprocess.run(
            [sys.executable, str(tool), "build",
             "--root", str(self.repo.root), "--out", str(out)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        data = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], rm.SCHEMA)

        self.repo.write("README.md", "# dirty\n")
        failed = subprocess.run(
            [sys.executable, str(tool), "build",
             "--root", str(self.repo.root), "--out", str(self.tmp / "bad.json")],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(failed.returncode, 1)
        self.assertIn("dirty git tree", failed.stderr)
        self.assertFalse((self.tmp / "bad.json").exists())


if __name__ == "__main__":
    unittest.main()
