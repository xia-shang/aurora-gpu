#!/usr/bin/env python3
"""Self-tests for the FPGA/emulation feasibility trial harness.

The harness must stay honest: without a supplied synthesis toolchain and
board/emulator it records an explicit external-blocked SKIP (exit 77), never a
pass.  Synthetic command stubs exercise the optional recording path only; they
are not FPGA evidence.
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
RUNNER = ROOT / "tests" / "fpga" / "run_fpga_trial.py"


class FpgaTrialTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="aurora-fpga-")
        self.tmp = Path(self._tmp.name)
        self.env = os.environ.copy()
        self.env.pop("AURORA_FPGA_SYNTH", None)
        self.env.pop("AURORA_FPGA_BOARD", None)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_trial(self, *args: str) -> tuple[subprocess.CompletedProcess, dict]:
        out = self.tmp / "trial.json"
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--out", str(out), *args],
            cwd=ROOT, env=self.env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=120,
        )
        data = json.loads(out.read_text()) if out.is_file() else {}
        return proc, data

    def test_missing_toolchain_is_explicit_external_blocked_skip(self) -> None:
        proc, data = self.run_trial()
        self.assertEqual(proc.returncode, 77, proc.stdout)
        self.assertIn("FPGA TRIAL: SKIP external-blocked", proc.stdout)
        self.assertEqual(data["schema"], "aurora-fpga-trial/1")
        self.assertEqual(data["status"], "external-blocked")
        self.assertFalse(data["conformance_claim"])
        self.assertFalse(data["all_ok"])
        self.assertFalse(data["toolchain_supplied"])
        self.assertTrue(data["gaps"])
        self.assertTrue(any("no FPGA synthesis" in g for g in data["gaps"]))
        self.assertTrue(any("no target board" in g for g in data["gaps"]))
        requirements = data["requirements"]
        self.assertEqual(len(requirements["items"]), 5)
        self.assertFalse(requirements["supplied"]["synthesis_command"])
        self.assertFalse(requirements["supplied"]["target_identifier"])
        self.assertIn("synthesis-flow", requirements["missing"])
        self.assertIn("target-hardware", requirements["missing"])
        self.assertIn("memory-constraints", requirements["missing"])
        self.assertIn("timing-power-report", requirements["missing"])
        self.assertIn("board-validation", requirements["missing"])
        self.assertFalse(requirements["physical_evidence_claimed"])
        audit = data["constraints_audit"]
        self.assertTrue(audit["portable_source_ok"])
        self.assertGreater(audit["file_count"], 0)
        self.assertEqual(audit["forbidden_path_tokens"], [])
        self.assertFalse(audit["synthesis_run"])
        self.assertEqual(len(audit["source_tree_sha256"]), 64)

    def test_audit_deterministic(self) -> None:
        a, da = self.run_trial()
        b, db = self.run_trial()
        self.assertEqual(a.returncode, 77)
        self.assertEqual(b.returncode, 77)
        self.assertEqual(da, db)
        self.assertEqual(
            da["constraints_audit"]["source_tree_sha256"],
            db["constraints_audit"]["source_tree_sha256"])

    def test_only_command_or_only_target_still_blocked(self) -> None:
        proc, data = self.run_trial("--synth-cmd", "echo SYNTHESIS OK")
        self.assertEqual(proc.returncode, 77, proc.stdout)
        self.assertEqual(data["status"], "external-blocked")
        self.assertTrue(data["toolchain_supplied"])
        self.assertIsNone(data["target"])
        proc2, data2 = self.run_trial("--target", "synthetic-target")
        self.assertEqual(proc2.returncode, 77, proc2.stdout)
        self.assertEqual(data2["status"], "external-blocked")

    def test_synthetic_command_recording_paths(self) -> None:
        proc, data = self.run_trial(
            "--synth-cmd", "echo SYNTHESIS OK", "--target", "synthetic")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(data["status"], "feasibility-evidence-recorded")
        self.assertTrue(data["all_ok"])
        self.assertTrue(data["synthesis"]["marker_ok"])
        self.assertEqual(data["synthesis"]["exit_code"], 0)
        self.assertTrue(data["requirements"]["supplied"]["synthesis_command"])
        self.assertTrue(data["requirements"]["supplied"]["target_identifier"])
        self.assertNotIn("synthesis-flow", data["requirements"]["missing"])
        self.assertNotIn("target-hardware", data["requirements"]["missing"])
        self.assertIn("board-validation", data["requirements"]["missing"])
        self.assertFalse(any("no target board" in g for g in data["gaps"]))

        bad, bad_data = self.run_trial(
            "--synth-cmd", "echo FAIL; exit 3", "--target", "synthetic")
        self.assertEqual(bad.returncode, 1, bad.stdout)
        self.assertEqual(bad_data["status"], "synthesis-attempted")
        self.assertFalse(bad_data["all_ok"])
        self.assertEqual(bad_data["synthesis"]["exit_code"], 3)
        self.assertFalse(bad_data["synthesis"]["marker_ok"])
        self.assertTrue(any("failed or lacked SYNTHESIS OK"
                            in g for g in bad_data["gaps"]))

        slow, slow_data = self.run_trial(
            "--synth-cmd", "sleep 5", "--target", "synthetic",
            "--synth-timeout", "0.05")
        self.assertEqual(slow.returncode, 1, slow.stdout)
        self.assertTrue(slow_data["synthesis"]["timed_out"])
        self.assertEqual(slow_data["synthesis"]["exit_code"], 124)

    def test_environment_variables_supply_toolchain(self) -> None:
        env = dict(self.env)
        env["AURORA_FPGA_SYNTH"] = "echo SYNTHESIS OK"
        env["AURORA_FPGA_BOARD"] = "env-target"
        out = self.tmp / "env.json"
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--out", str(out)],
            cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout)
        data = json.loads(out.read_text())
        self.assertEqual(data["target"], "env-target")
        self.assertTrue(data["all_ok"])


if __name__ == "__main__":
    unittest.main()
