#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-tests for release-gate SoC V2 row wiring and honest SKIP policy."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import release_gate as gate  # noqa: E402


class ReleaseGateSocRowTest(unittest.TestCase):
    def test_soc_shared_rtl_spec_is_wired_with_contract_and_skip(self) -> None:
        specs, _ = gate.build_specs(argparse.Namespace(build_firmware=False))
        by_id = {s.id: s for s in specs}
        self.assertIn("soc-shared-rtl", by_id)
        for legacy in ("soc-default", "soc-ring", "soc-mmu"):
            self.assertIn(legacy, by_id)
        spec = by_id["soc-shared-rtl"]
        self.assertEqual(spec.levels, ("V2",))
        self.assertEqual(spec.kind, "core")
        self.assertIn("soc_sim", spec.requires)
        self.assertIn("soc_fw", spec.requires)
        self.assertEqual(spec.skip_return_codes, (77,))
        self.assertIn("SOC SHARED SKIP", spec.skip_markers)
        self.assertEqual(spec.expect, {"rows": 1})
        self.assertGreaterEqual(spec.expect_min.get("total_cycles", 0), 1)
        self.assertEqual(spec.expect_min.get("total_words"), 9)
        self.assertIn("verify-summary", spec.cmd)
        self.assertIn("--only legacy-shared", spec.cmd)
        self.assertIn("PASS legacy-shared", spec.expect_text)
        self.assertIn("SOC MATRIX SUMMARY PASS rows=1", spec.expect_text)
        # The new firmware is part of soc_fw freshness checks.
        self.assertIn("soc/soc_shared_reduce.bin", gate.ARTIFACT_FILES["soc_fw"])

    def test_list_is_deterministic_and_includes_new_row(self) -> None:
        cmd = [sys.executable, str(ROOT / "scripts/release_gate.py"), "--list"]
        a = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        b = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(a.stdout, b.stdout)
        self.assertIn("soc-shared-rtl", a.stdout)
        self.assertIn("V2", a.stdout)

    def test_fake_soc_artifacts_run_and_pass_with_skip_marker_in_command(self) -> None:
        import stat
        with tempfile.TemporaryDirectory(prefix="aurora-relgate-socpass-") as tmp:
            tmp_path = Path(tmp)
            build = tmp_path / "build"
            (build / "soc").mkdir(parents=True)
            (build / "soc_obj").mkdir(parents=True)
            (build / "soc" / "soc_firmware.bin").write_bytes(b"\0" * 8)
            (build / "soc" / "soc_shared_reduce.bin").write_bytes(b"\0" * 8)
            sim = build / "soc_obj" / "aurora_soc_sim"
            sim.write_text(
                f"#!{sys.executable}\nimport sys\n"
                "sys.stdout.write('SHARED REDUCE OK\\n"
                "soc_tb: PASS (mode=shared-reduce exit=0x600d0000 "
                "status=0x600d0000 sum=496 kernel_words=36 fence=0x33 "
                "errors=0 evidence=8 words=9 cycles=6775)\\n')\n",
                encoding="utf-8",
            )
            sim.chmod(sim.stat().st_mode | stat.S_IXUSR)
            out = tmp_path / "out"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts/release_gate.py"),
                 "--build-dir", str(build), "--out-dir", str(out),
                 "--only", "soc-shared-rtl", "--allow-external-artifacts"],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=120,
            )
            manifest = json.loads((out / "manifest.json").read_text())
            row = next(e for e in manifest["steps"]
                       if e["id"] == "soc-shared-rtl")
            self.assertEqual(row["status"], "PASS", proc.stdout)
            self.assertEqual(row["observed_status"], "PASS")
            self.assertIsNone(row["reason"])
            self.assertEqual(row["counts"], {
                "rows": 1, "total_cycles": 6775, "total_words": 9})
            self.assertEqual(row["count_check"]["issues"], [])

    def test_missing_soc_artifacts_record_honest_skip_not_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="aurora-relgate-soc-") as tmp:
            tmp_path = Path(tmp)
            build = tmp_path / "build"
            out = tmp_path / "out"
            build.mkdir()
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts/release_gate.py"),
                 "--build-dir", str(build), "--out-dir", str(out),
                 "--only", "soc-shared-rtl"],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=120,
            )
            manifest = json.loads((out / "manifest.json").read_text())
            row = next(e for e in manifest["steps"]
                       if e["id"] == "soc-shared-rtl")
            self.assertEqual(row["status"], "SKIP", proc.stdout)
            self.assertIn("missing artifact", row["reason"])
            self.assertNotEqual(row["observed_status"], "PASS")
            self.assertEqual(manifest["summary"]["pass"], 0)
            self.assertEqual(manifest["levels"]["V2"]["status"], "SKIP")


if __name__ == "__main__":
    unittest.main()
