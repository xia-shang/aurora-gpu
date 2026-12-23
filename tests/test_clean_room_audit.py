#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-tests for the clean-room/licence/vendor-name/security audit.

The tests build throw-away git repositories so they need no RTL, Verilator,
network or real credentials.  They verify the clean baseline, deterministic
JSON/output, generic bare-metal/arm wording, and loud detection of forbidden
vendor paths/content, non-Apache SPDX headers, secret-shaped strings, symlinks
and forbidden binary blobs.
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
AUDIT = ROOT / "scripts" / "clean_room_audit.py"

BASE_FILES = {
    "LICENSE": "Apache License\nVersion 2.0, January 2004\n",
    "THIRD_PARTY_NOTICES.md": "Aurora is Apache-2.0; tools are external.\n",
    "README.md": (
        "# Aurora fixture\n"
        "The bare-metal firmware arms the queue; arm is a generic verb here.\n"
    ),
    "docs/guide.md": "# Guide\nNo vendor names or secrets.\n",
    "docs/images/logo.png": b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
    "scripts/clean_room_audit.py": "# SPDX-License-Identifier: Apache-2.0\n",
    "scripts/release_manifest.py": "# SPDX-License-Identifier: Apache-2.0\n",
    "tests/test_release_manifest.py":
        "# SPDX-License-Identifier: Apache-2.0\n",
    "sw/example.c": "int aurora_example(void) { return 0; }\n",
}


class CleanRoomAuditTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="aurora-audit-")
        self.tmp = Path(self._tmp.name)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        self._env = os.environ.copy()
        self._env.update({
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "LC_ALL": "C",
        })
        self.git("init", "-q")
        self.git("config", "user.name", "Audit Test")
        self.git("config", "user.email", "audit-test@example.invalid")
        self.git("config", "commit.gpgsign", "false")
        for rel, content in BASE_FILES.items():
            self.write(rel, content)
        self.commit()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def git(self, *args: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(self.repo), *args],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self._env,
            text=True,
        )
        if proc.returncode != 0:
            raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr}")
        return proc.stdout

    def write(self, rel: str, content: str | bytes) -> Path:
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        return path

    def commit(self, message: str = "fixture") -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)

    def audit(self) -> tuple[subprocess.CompletedProcess, dict]:
        out = self.tmp / "audit.json"
        proc = subprocess.run(
            [sys.executable, str(AUDIT), "--root", str(self.repo),
             "--out", str(out)],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=120,
        )
        data = json.loads(out.read_text()) if out.is_file() else {}
        return proc, data

    def test_clean_repository_passes_deterministically(self) -> None:
        proc, data = self.audit()
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("CLEAN-ROOM AUDIT: PASS", proc.stdout)
        self.assertEqual(data["schema"], "aurora-clean-room-audit/1")
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["issues"], [])
        counts = data["counts"]
        self.assertEqual(counts["tracked_files"], len(BASE_FILES))
        self.assertEqual(counts["binary_files"], 1)
        self.assertEqual(counts["vendor_path_issues"], 0)
        self.assertEqual(counts["vendor_content_issues"], 0)
        self.assertEqual(counts["license_issues"], 0)
        self.assertEqual(counts["security_issues"], 0)
        self.assertEqual(counts["spdx_header_files"], 3)
        self.assertEqual(counts["spdx_missing_source_files"], 1)
        self.assertIn("bare-metal", (self.repo / "README.md").read_text())
        proc2, data2 = self.audit()
        self.assertEqual(proc2.returncode, 0)
        self.assertEqual(data, data2)
        self.assertEqual(proc.stdout, proc2.stdout)

    def test_vendor_license_and_secret_findings_fail(self) -> None:
        self.write("sw/nvi" + "dia_helper.py", "print('vendor')\n")
        self.write("docs/vendor.md", "Mentions " + "NVIDIA" + " here.\n")
        self.write("scripts/bad_header.py",
                   "# SPDX-License-Identifier: GPL-3.0-only\n")
        self.write("docs/leak.txt",
                   "-----BEGIN RSA " + "PRIVATE KEY-----\nsecret\n")
        self.commit()
        proc, data = self.audit()
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertIn("CLEAN-ROOM AUDIT: FAIL", proc.stdout)
        kinds = {issue["kind"] for issue in data["issues"]}
        self.assertIn("vendor-path", kinds)
        self.assertIn("vendor-content", kinds)
        self.assertIn("license", kinds)
        self.assertIn("security", kinds)
        self.assertTrue(any(issue["path"] == "scripts/bad_header.py"
                            and "GPL-3.0-only" in issue["detail"]
                            for issue in data["issues"]))
        self.assertTrue(any(issue["path"] == "docs/vendor.md"
                            and "nvidia" in issue["detail"]
                            for issue in data["issues"]))
        self.assertTrue(any(issue["kind"] == "security"
                            and "private-key" in issue["detail"]
                            for issue in data["issues"]))
        counts = data["counts"]
        self.assertGreaterEqual(counts["vendor_path_issues"], 1)
        self.assertGreaterEqual(counts["vendor_content_issues"], 1)
        self.assertGreaterEqual(counts["license_issues"], 1)
        self.assertGreaterEqual(counts["security_issues"], 1)

    def test_required_tooling_needs_apache_spdx_header(self) -> None:
        self.write("scripts/clean_room_audit.py", "# no licence header\n")
        self.commit()
        proc, data = self.audit()
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertTrue(any(
            issue["kind"] == "license"
            and issue["path"] == "scripts/clean_room_audit.py"
            and "lacks Apache-2.0 SPDX header" in issue["detail"]
            for issue in data["issues"]))

    def test_symlink_and_forbidden_binary_blob_fail(self) -> None:
        os.symlink("README.md", self.repo / "docs" / "link.md")
        self.write("sw/blob.bin", b"\x00\x01\x02not allowed\n")
        self.commit()
        proc, data = self.audit()
        self.assertEqual(proc.returncode, 1, proc.stdout)
        security = [issue for issue in data["issues"]
                    if issue["kind"] == "security"]
        self.assertTrue(any(issue["path"] == "docs/link.md"
                            and "symlink" in issue["detail"]
                            for issue in security))
        self.assertTrue(any(issue["path"] == "sw/blob.bin"
                            and "binary blob" in issue["detail"]
                            for issue in security))


if __name__ == "__main__":
    unittest.main()
