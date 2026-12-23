#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and negative tests for the deterministic release manifest tool.

The tests build small throw-away git repositories so they are portable and
offline: no RTL, Verilator or network is involved.  They cover clean-tree and
commit-trailer checks, missing/modified/unexpected file detection, ignored
build/environment artifacts, forbidden vendor/legacy paths and blobs,
Apache-2.0-only headers, deterministic ordering, reproducible JSON independent
of file timestamps and deterministic normalized source-bundle archives.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import release_manifest as rm  # noqa: E402


BASE_FILES = {
    ".gitignore": (
        "build/\nbuild_*.log\nsoc_*.out\nring_multi.out\n.agents/\n"
        "*.log\n*.out\n"
    ),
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


def _refreshed_summary(manifest: dict) -> dict:
    """Recompute summary counts for a deliberately tampered manifest fixture."""
    categories: dict[str, int] = {}
    category_bytes: dict[str, int] = {}
    for entry in manifest["files"]:
        cat = entry["category"]
        categories[cat] = categories.get(cat, 0) + 1
        category_bytes[cat] = category_bytes.get(cat, 0) + entry["size"]
    manifest["summary"] = {
        "categories": {k: categories[k] for k in sorted(categories)},
        "category_bytes": {k: category_bytes[k] for k in sorted(category_bytes)},
        "files": len(manifest["files"]),
        "total_bytes": sum(entry["size"] for entry in manifest["files"]),
    }
    return manifest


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
        verify2, report = rm.verify_manifest_report(manifest, self.repo.root)
        self.assertIn("README.md", report["tracked_modifications"])
        self.assertTrue(
            any(issue.startswith("modified tracked file: README.md")
                for issue in verify2),
            verify2,
        )
        self.assertEqual(report["untracked_files"], [])

    def test_untracked_file_detected(self) -> None:
        manifest, issues = self.manifest()
        self.assertEqual(issues, [])
        self.repo.write("docs/untracked.txt", "not in the manifest\n")
        verify, report = rm.verify_manifest_report(manifest, self.repo.root)
        self.assertIn("unexpected file: docs/untracked.txt", verify)
        self.assertIn("docs/untracked.txt", report["untracked_files"])

        # Ignored build/environment artifacts are allowed and do not make the
        # tree dirty or change the manifest bytes.
        untracked = self.repo.root / "docs/untracked.txt"
        untracked.unlink()
        clean_text = rm.canonical_json(manifest)
        ignored_paths = [
            ".agents/worktrees/session/scratch.txt",
            "build/release-bundle/old.bin",
            "build_old.log",
            "soc_old.out",
            "ring_multi.out",
            "local-driver.log",
            "old-output.out",
        ]
        for rel in ignored_paths:
            self.repo.write(rel, "ignored environment artifact\n")
        manifest2, issues2 = self.manifest()
        self.assertEqual(issues2, [])
        self.assertEqual(clean_text, rm.canonical_json(manifest2))
        verify2, report2 = rm.verify_manifest_report(manifest2, self.repo.root)
        self.assertEqual(verify2, [])
        self.assertTrue(report2["ignored_artifacts"], report2)
        self.assertTrue(
            any(path.startswith(".agents/") for path in report2["ignored_artifacts"]),
            report2["ignored_artifacts"],
        )
        self.assertTrue(
            any(path.startswith("build/") for path in report2["ignored_artifacts"]),
            report2["ignored_artifacts"],
        )
        self.assertEqual(report2["tracked_modifications"], [])
        self.assertEqual(report2["untracked_files"], [])
        manifest_file = self.tmp / "ignored-tree-manifest.json"
        rm.write_manifest(manifest2, manifest_file)
        tool = ROOT / "scripts" / "release_manifest.py"
        cli = subprocess.run(
            [sys.executable, str(tool), "verify",
             "--manifest", str(manifest_file), "--root", str(self.repo.root),
             "--check-git"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertIn("ignored_artifacts=", cli.stdout)
        # Unknown untracked files are never blessed.
        self.repo.write("docs/unknown.txt", "still unexpected\n")
        bad = subprocess.run(
            [sys.executable, str(tool), "verify",
             "--manifest", str(manifest_file), "--root", str(self.repo.root),
             "--check-git"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(bad.returncode, 1)
        self.assertIn("unexpected file: docs/unknown.txt", bad.stderr)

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

        for missing in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            with self.subTest(missing_required=missing):
                repo = GitFixture(
                    self.tmp / ("repo-missing-" + missing.replace(".", "-"))
                )
                (repo.root / missing).unlink()
                repo.commit("remove required " + missing)
                _manifest, missing_issues = self.manifest(repo)
                self.assertIn(f"missing required path: {missing}", missing_issues)

        with self.subTest("missing_licence_on_disk"):
            repo2 = GitFixture(self.tmp / "repo-licence-verify")
            repo2.commit("base licence fixture")
            manifest2, issues2 = self.manifest(repo2)
            self.assertEqual(issues2, [])
            (repo2.root / "LICENSE").unlink()
            verify = rm.verify_manifest(manifest2, repo2.root)
            self.assertIn("missing file: LICENSE", verify)
            self.assertIn("missing required licence: LICENSE", verify)

        with self.subTest("tampered_missing_licence_and_notice_entries"):
            repo3 = GitFixture(self.tmp / "repo-tampered-required")
            repo3.commit("base tampered-required fixture")
            manifest3, issues3 = self.manifest(repo3)
            self.assertEqual(issues3, [])
            for required in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
                tampered = json.loads(json.dumps(manifest3))
                tampered["files"] = [
                    entry for entry in tampered["files"]
                    if entry["path"] != required
                ]
                _refreshed_summary(tampered)
                verify = rm.verify_manifest(tampered, repo3.root)
                self.assertIn(
                    f"missing required manifest entry: {required}", verify
                )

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
        # Ignored artifacts do not satisfy or trip the clean-tree check.
        self.repo.write("build/ignored-only.bin", b"\x00ignored")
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

        # Deterministic source archive digest: normalized mtimes/modes/order,
        # verified twice and structurally re-read.
        with self.subTest("reproducible_archive"):
            archive1 = self.tmp / "bundle-1.tar"
            archive2 = self.tmp / "bundle-2.tar"
            for rel in ("README.md", "docs/06-verification.md",
                        "scripts/run_release_gate.sh"):
                os.utime(self.repo.root / rel, (123456789, 987654321))
            digest1 = rm.create_bundle_archive(
                manifest, self.repo.root, archive1
            )
            digest2 = rm.create_bundle_archive(
                manifest, self.repo.root, archive2
            )
            self.assertEqual(digest1, digest2)
            self.assertEqual(archive1.read_bytes(), archive2.read_bytes())
            self.assertEqual(
                hashlib.sha256(archive1.read_bytes()).hexdigest(), digest1
            )
            self.assertEqual(
                rm.verify_bundle_archive(
                    archive1, manifest, expected_sha256=digest1
                ),
                [],
            )
            with tarfile.open(archive1, "r:") as tf:
                members = tf.getmembers()
                names = [member.name for member in members]
                self.assertEqual(names, sorted(names))
                self.assertIn("manifest.json", names)
                self.assertEqual(len(names), len(manifest["files"]) + 1)
                for member in members:
                    self.assertEqual(member.mtime, 0)
                    self.assertEqual(member.uid, 0)
                    self.assertEqual(member.gid, 0)
                    self.assertEqual(member.uname, "")
                    self.assertEqual(member.gname, "")
                    self.assertIn(member.mode, (0o644, 0o755))
            self.assertTrue(any(
                "digest mismatch" in issue
                for issue in rm.verify_bundle_archive(
                    archive1, manifest, expected_sha256="0" * 64
                )
            ))
            archive3 = self.tmp / "bundle-3.tar"
            cli_archive = subprocess.run(
                [sys.executable, str(tool), "archive",
                 "--manifest", str(manifest_path),
                 "--root", str(self.repo.root),
                 "--out", str(archive3), "--verify-twice"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            self.assertEqual(cli_archive.returncode, 0, cli_archive.stderr)
            self.assertIn(f"sha256={digest1}", cli_archive.stdout)
            self.assertEqual(archive3.read_bytes(), archive1.read_bytes())
            # verify can re-check a supplied archive and expected digest.
            cli_verify_archive = subprocess.run(
                [sys.executable, str(tool), "verify",
                 "--manifest", str(manifest_path),
                 "--root", str(self.repo.root),
                 "--archive", str(archive3),
                 "--archive-sha256", digest1],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            self.assertEqual(
                cli_verify_archive.returncode, 0, cli_verify_archive.stderr
            )
            self.assertIn(f"archive_sha256={digest1}", cli_verify_archive.stdout)

        with self.subTest("tampered_and_stale_manifest"):
            tampered_summary = json.loads(json.dumps(manifest))
            tampered_summary["summary"]["files"] += 1
            summary_issues = rm.verify_manifest(
                tampered_summary, self.repo.root
            )
            self.assertTrue(
                any("summary file count mismatch" in issue
                    for issue in summary_issues),
                summary_issues,
            )

            tampered_digest = json.loads(json.dumps(manifest))
            tampered_digest["files"][0]["sha256"] = "f" * 64
            digest_issues = rm.verify_manifest(
                tampered_digest, self.repo.root
            )
            self.assertTrue(
                any("modified file" in issue and tampered_digest["files"][0]["path"]
                    in issue for issue in digest_issues),
                digest_issues,
            )

            manifest_missing_required = json.loads(json.dumps(manifest))
            manifest_missing_required["files"] = [
                entry for entry in manifest_missing_required["files"]
                if entry["path"] != "LICENSE"
            ]
            _refreshed_summary(manifest_missing_required)
            required_issues = rm.verify_manifest(
                manifest_missing_required, self.repo.root
            )
            self.assertIn(
                "missing required manifest entry: LICENSE", required_issues
            )

            stale_repo = GitFixture(self.tmp / "repo-stale")
            stale_repo.commit("base stale fixture")
            stale_manifest, stale_issues = self.manifest(stale_repo)
            self.assertEqual(stale_issues, [])
            stale_manifest_path = self.tmp / "stale-manifest.json"
            rm.write_manifest(stale_manifest, stale_manifest_path)
            stale_repo.write("docs/new-tracked.md", "new tracked\n")
            stale_repo.write("README.md", "# advanced after manifest\n")
            stale_repo.commit("advance past manifest")
            stale_verify, stale_report = rm.verify_manifest_report(
                stale_manifest, stale_repo.root
            )
            self.assertTrue(
                any("modified file" in issue and "README.md" in issue
                    for issue in stale_verify),
                stale_verify,
            )
            self.assertIn(
                "docs/new-tracked.md", stale_report["missing_manifest_entries"]
            )
            self.assertTrue(
                any("missing manifest entry: docs/new-tracked.md" in issue
                    for issue in stale_verify),
                stale_verify,
            )
            stale_cli = subprocess.run(
                [sys.executable, str(tool), "verify",
                 "--manifest", str(stale_manifest_path),
                 "--root", str(stale_repo.root), "--check-git"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            self.assertEqual(stale_cli.returncode, 1)
            self.assertIn("manifest commit", stale_cli.stderr)
            self.assertIn("manifest tree", stale_cli.stderr)
            # Add an untracked file absent from the manifest as an extra check.
            stale_repo.write("docs/new-untracked.md", "not tracked\n")
            extra_verify = rm.verify_manifest(stale_manifest, stale_repo.root)
            self.assertTrue(
                any(issue.startswith("unexpected file: docs/new-untracked.md")
                    for issue in extra_verify),
                extra_verify,
            )

        with self.subTest("symlink_escape"):
            outside = self.tmp / "outside-release"
            outside.mkdir()
            secret = outside / "secret.txt"
            secret.write_text("outside secret\n", encoding="utf-8")
            bundle2 = self.tmp / "bundle-symlink"
            manifest2_path = rm.stage_bundle(manifest, self.repo.root, bundle2)
            self.assertEqual(
                rm.verify_manifest(manifest, bundle2,
                                   manifest_path=manifest2_path),
                [],
            )
            link_dir = bundle2 / "escape"
            os.symlink(outside, link_dir, target_is_directory=True)
            link_issues = rm.verify_manifest(
                manifest, bundle2, manifest_path=manifest2_path
            )
            self.assertIn("unexpected symlink: escape", link_issues)

            # A manifest entry routed through a symlinked parent must never be
            # read or blessed, even if its digest is otherwise correct.
            tampered = json.loads(json.dumps(manifest))
            data = secret.read_bytes()
            tampered["files"].append({
                "category": "config",
                "executable": False,
                "path": "escape/secret.txt",
                "required": False,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            })
            tampered["files"].sort(key=lambda entry: entry["path"])
            _refreshed_summary(tampered)
            trampoline_issues = rm.verify_manifest(
                tampered, bundle2, manifest_path=manifest2_path
            )
            self.assertIn(
                "unsafe symlink in release path: escape/secret.txt",
                trampoline_issues,
            )
            self.assertFalse(
                any("missing file: escape/secret.txt" in issue
                    for issue in trampoline_issues),
                trampoline_issues,
            )
            link_dir.unlink()

            # The source root staging path must reject the same escape.
            os.symlink(outside, self.repo.root / "escape",
                       target_is_directory=True)
            with self.assertRaises(rm.ManifestError) as caught:
                rm.stage_bundle(tampered, self.repo.root,
                                self.tmp / "bundle-escape-fail")
            self.assertIn("unsafe symlink in release path", str(caught.exception))
            (self.repo.root / "escape").unlink()

            # An unknown untracked symlink in a git root is also rejected.
            os.symlink(secret, self.repo.root / "docs/escape-link")
            git_link_issues = rm.verify_manifest(manifest, self.repo.root)
            self.assertIn(
                "unexpected symlink: docs/escape-link", git_link_issues
            )
            (self.repo.root / "docs/escape-link").unlink()

    def test_manifest_and_archive_digests_verified_twice_and_negative(self) -> None:
        manifest, issues = self.manifest()
        self.assertEqual(issues, [])
        manifest_path = self.tmp / "digest-manifest.json"
        rm.write_manifest(manifest, manifest_path)
        digest = rm.manifest_digest(manifest)
        sha, digest_issues = rm.verify_manifest_file_digest(
            manifest_path, digest
        )
        self.assertEqual(sha, digest)
        self.assertEqual(digest_issues, [])

        tool = ROOT / "scripts" / "release_manifest.py"
        ok = subprocess.run(
            [sys.executable, str(tool), "verify",
             "--manifest", str(manifest_path),
             "--root", str(self.repo.root),
             "--manifest-sha256", digest, "--verify-twice"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn(f"manifest_sha256={digest}", ok.stdout)

        # Wrong pinned digest is rejected loudly.
        bad_pin = subprocess.run(
            [sys.executable, str(tool), "verify",
             "--manifest", str(manifest_path),
             "--root", str(self.repo.root),
             "--manifest-sha256", "0" * 64],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(bad_pin.returncode, 1)
        self.assertIn("manifest digest mismatch", bad_pin.stderr)

        # Non-canonical whitespace is rejected, as is a tampered entry.
        canonical = manifest_path.read_text(encoding="utf-8")
        manifest_path.write_text(canonical + "\n", encoding="utf-8")
        noncanon = rm.verify_manifest_file_digest(manifest_path)
        self.assertTrue(any("not canonical" in i for i in noncanon[1]),
                        noncanon)
        tampered = json.loads(canonical)
        tampered["summary"]["files"] += 1
        manifest_path.write_text(rm.canonical_json(tampered), encoding="utf-8")
        tampered_issues = rm.verify_manifest(
            json.loads(manifest_path.read_text(encoding="utf-8")),
            self.repo.root,
        )
        self.assertTrue(any("summary file count mismatch" in i
                            for i in tampered_issues), tampered_issues)
        manifest_path.write_text(canonical, encoding="utf-8")

        # Bundle CLI shows canonical manifest + reproducible archive digests
        # and refuses/skips a dirty tree with the documented 77 code.
        bundle_dir = self.tmp / "digest-bundle"
        archive = self.tmp / "digest-bundle.tar"
        bundled = subprocess.run(
            [sys.executable, str(tool), "bundle",
             "--root", str(self.repo.root),
             "--out-dir", str(bundle_dir),
             "--archive", str(archive), "--verify-twice"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(bundled.returncode, 0, bundled.stderr)
        self.assertIn("bundle archive: sha256=", bundled.stdout)
        self.assertIn(f"manifest_sha256={digest}", bundled.stdout)
        self.assertEqual(rm.verify_manifest_file_digest(
            bundle_dir / "manifest.json", digest)[1], [])

        self.repo.write("docs/dirty-for-bundle.md", "dirty\n")
        skipped = subprocess.run(
            [sys.executable, str(tool), "bundle",
             "--root", str(self.repo.root),
             "--out-dir", str(self.tmp / "dirty-bundle"),
             "--skip-if-dirty"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(skipped.returncode, 77, skipped.stdout)
        self.assertIn("RELEASE-BUNDLE: SKIP dirty worktree", skipped.stdout)
        (self.repo.root / "docs/dirty-for-bundle.md").unlink()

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
        self.assertIn("manifest_sha256=", ok.stdout)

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
