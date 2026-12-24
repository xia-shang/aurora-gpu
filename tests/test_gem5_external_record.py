#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-tests for the explicit deferred gem5 external-integration record.

These tests need neither gem5 nor a Verilator build: they verify that the
record always SKIPs honestly, exposes the remaining integration scope, hashes
the checked-in offline model artifacts and never claims integrated evidence.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "tests" / "gem5" / "run_external_record.py"


class Gem5ExternalRecordTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="aurora-gem5-rec-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_record(self, *args: str) -> tuple[subprocess.CompletedProcess, dict]:
        out = self.tmp / "record.json"
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--out", str(out), *args],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=120,
        )
        data = json.loads(out.read_text()) if out.is_file() else {}
        return proc, data

    def test_deferred_record_is_deterministic_and_honest(self) -> None:
        proc, data = self.run_record()
        self.assertEqual(proc.returncode, 77, proc.stdout)
        self.assertIn("GEM5 EXTERNAL RECORD: SKIP deferred-external",
                      proc.stdout)
        self.assertEqual(data["schema"], "aurora-gem5-external-record/1")
        self.assertEqual(data["status"], "deferred-external")
        self.assertFalse(data["conformance_claim"])
        self.assertFalse(data["evidence_provided"])
        self.assertGreaterEqual(len(data["remaining_scope"]), 5)
        self.assertTrue(any("event queue" in item
                            for item in data["remaining_scope"]))
        self.assertTrue(any("recorded" in item
                            for item in data["remaining_scope"]))
        offline = data["offline_model"]
        for key, rel in (
            ("timing_v6", "thirdparty/aurora-gem5/tests/timing_v6.py"),
            ("test_timing_v6", "tests/test_timing_v6.py"),
            ("timing_baseline_v5_coh",
             "thirdparty/aurora-gem5/tests/timing_baseline_v5_coh.json"),
        ):
            self.assertTrue(offline[key]["present"], key)
            self.assertEqual(offline[key]["path"], rel)
            self.assertEqual(
                offline[key]["sha256"],
                hashlib.sha256((ROOT / rel).read_bytes()).hexdigest())
        again, data2 = self.run_record()
        self.assertEqual(again.returncode, 77)
        self.assertEqual(data, data2)
        self.assertEqual(proc.stdout, again.stdout)

    def test_tool_detection_never_becomes_an_integration_claim(self) -> None:
        dummy = self.tmp / "gem5.opt"
        dummy.write_bytes(b"not a gem5 binary\n")
        proc, data = self.run_record("--gem5-opt", str(dummy))
        self.assertEqual(proc.returncode, 77, proc.stdout)
        self.assertTrue(data["detection"]["gem5_opt"]["present"])
        self.assertEqual(data["status"], "deferred-external")
        self.assertFalse(data["evidence_provided"])
        self.assertFalse(data["conformance_claim"])
        self.assertIn("gem5_opt=true", proc.stdout)


if __name__ == "__main__":
    unittest.main()
