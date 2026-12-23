#!/usr/bin/env python3
"""Unit/negative tests for the SoC V2 portable/board/fault/soak/FPGA runner.

No Verilator/SoC build is required: these tests cover the deterministic
host-side portable contracts, exact evidence/log digests, resource bounds and
loud rejection of malformed evidence/inputs.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "soc"))

import run_matrix  # noqa: E402
import run_portable  # noqa: E402


class SocPortableDefinitionTest(unittest.TestCase):
    def test_rows_cover_portable_dimensions(self) -> None:
        names = [row.name for row in run_portable.ROWS]
        self.assertEqual(names, [
            "portable-matrix-contract", "portable-board", "portable-fault",
            "portable-soak-24h", "portable-fpga",
        ])
        self.assertEqual(len(names), len(set(names)))
        for row in run_portable.ROWS:
            self.assertGreater(row.max_wall_seconds, 0)
            self.assertGreater(row.max_log_bytes, 0)
            self.assertGreater(len(row.coverage), 0)
            self.assertTrue(row.description)
        covered = {tag for row in run_portable.ROWS for tag in row.coverage}
        for tag in ("board_portable", "fault", "soak_24h", "fpga_portable",
                    "resource_bounds", "determinism"):
            self.assertIn(tag, covered)

    def test_matrix_rows_have_resource_bounds(self) -> None:
        for row in run_matrix.ROWS:
            self.assertGreater(row.max_wall_seconds, 0, row.name)
            self.assertGreater(row.max_log_bytes, 0, row.name)
            self.assertGreater(row.max_cycles, 0, row.name)
            self.assertGreater(row.words, 0, row.name)

    def test_portable_rows_pass_and_are_deterministic(self) -> None:
        a = run_portable.row_matrix_contract()
        b = run_portable.row_matrix_contract()
        self.assertEqual(a, b)
        self.assertEqual(a["rows"], 14)
        self.assertTrue(a["bounds_ok"])
        board = run_portable.row_board_portable()
        self.assertEqual(board["absolute_path_hits"], 0)
        self.assertEqual(board["vendor_hits"], 0)
        self.assertFalse(board["board_evidence"])
        fault = run_portable.row_fault_portable()
        self.assertEqual(fault["fault_rows_present"], 4)
        self.assertEqual(fault["negative_rejections"], 8)
        soak = run_portable.row_soak_24h_portable()
        self.assertEqual(soak["duration_hours"], 24)
        self.assertEqual(soak["planned_runs"], 1440)
        self.assertFalse(soak["executed"])
        self.assertFalse(soak["claims_24h_soak"])
        self.assertGreater(soak["cycle_bound"], 0)
        fpga = run_portable.row_fpga_portable()
        self.assertEqual(fpga["vendor_hits"], 0)
        self.assertEqual(fpga["external_blackboxes"], 0)
        self.assertGreaterEqual(fpga["internal_blackbox_stubs"], 5)
        self.assertFalse(fpga["synthesis_claim"])

    def test_vendor_scan_ignores_comments_but_detects_code(self) -> None:
        self.assertEqual(run_portable._vendor_hits("// vendor arm comment\n"),
                         [])
        hits = run_portable._vendor_hits("val vendor = \"nvidia\"\n")
        self.assertIn("nvidia", hits)


class SocPortableEvidenceTest(unittest.TestCase):
    def test_verify_evidence_accepts_valid_and_rejects_bad(self) -> None:
        row = run_portable.ROW_BY_NAME["portable-fault"]
        output = run_portable._render_row(row)
        ev = run_portable.verify_portable_row(row, output)
        self.assertEqual(ev["row"], "portable-fault")
        self.assertIn("log_sha256", ev)
        self.assertIn("evidence_sha256", ev)
        self.assertEqual(ev["log_bytes"], len(output.encode("utf-8")))
        with self.assertRaises(run_portable.PortableError):
            run_portable.verify_portable_row(row, "PASS wrong\n")
        with self.assertRaises(run_portable.PortableError):
            run_portable.verify_portable_row(row, output.replace(
                "PASS portable-fault", "PASS portable-board"))
        with self.assertRaises(run_portable.PortableError):
            run_portable.verify_portable_row(row, "PASS portable-fault x\n")
        with self.assertRaises(run_portable.PortableError):
            run_portable.verify_portable_row(
                row, output.replace("EVIDENCE ", "EVIDENCE not-json"))

    def test_log_byte_bound_is_enforced(self) -> None:
        row = run_portable.PortableRow(
            "tiny", ("x",), 1.0, 10, "tiny",
            lambda: {"digest": "x"})
        output = run_portable._render_row(row)
        with self.assertRaises(run_portable.PortableError):
            run_portable.verify_portable_row(row, output)

    def test_soak_plan_is_bounded_and_self_digested(self) -> None:
        soak = run_portable.row_soak_24h_portable()
        self.assertEqual(soak["buckets"], 24)
        self.assertEqual(soak["rows"], 14)
        self.assertEqual(soak["wall_bound_seconds"], 86400)
        self.assertEqual(soak["log_bytes_bound"],
                         1440 * run_matrix.ROWS[0].max_log_bytes)
        self.assertEqual(soak["digest"], soak["plan_digest"])
        self.assertEqual(len(soak["digest"]), 64)

    def test_matrix_verifier_rejections_remain_loud(self) -> None:
        row = run_matrix.ROW_BY_NAME["fault-dma"]
        with self.assertRaises(run_matrix.MatrixError):
            run_matrix.verify_row(row, "soc_tb: PASS (mode=fault-dma)\n")
        with self.assertRaises(run_matrix.MatrixError):
            run_matrix.verify_row(
                row, "soc_tb: FAIL (mode=fault-dma)\n")


class SocPortableCliTest(unittest.TestCase):
    def test_cli_list_and_json_deterministic(self) -> None:
        script = str(ROOT / "tests/soc/run_portable.py")
        a = subprocess.run([sys.executable, script, "--list"], cwd=ROOT,
                           capture_output=True, text=True)
        b = subprocess.run([sys.executable, script, "--list"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(a.stdout, b.stdout)
        for row in run_portable.ROWS:
            self.assertIn(row.name, a.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            out1 = os.path.join(tmp, "m1.json")
            out2 = os.path.join(tmp, "m2.json")
            log1 = os.path.join(tmp, "logs1")
            log2 = os.path.join(tmp, "logs2")
            for out, logs in ((out1, log1), (out2, log2)):
                p = subprocess.run(
                    [sys.executable, script, "--json", out,
                     "--log-dir", logs], cwd=ROOT,
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertIn("PORTABLE MATRIX PASS rows=5", p.stdout)
            with open(out1, encoding="utf-8") as handle:
                d1 = json.load(handle)
            with open(out2, encoding="utf-8") as handle:
                d2 = json.load(handle)
            self.assertEqual(d1, d2)
            self.assertEqual(d1["schema"],
                             "aurora-soc-v2-portable-matrix/1")
            self.assertEqual(d1["failures"], 0)
            self.assertEqual(len(d1["rows"]), 5)
            for row in d1["rows"]:
                self.assertIn("log_sha256", row)
                self.assertIn("evidence_sha256", row)
                self.assertIn("resource_bounds", row)
            self.assertEqual(
                set(d1["evidence"]["per_row_log_sha256"]),
                {row.name for row in run_portable.ROWS})

    def test_cli_unknown_row_rejected(self) -> None:
        script = str(ROOT / "tests/soc/run_portable.py")
        p = subprocess.run([sys.executable, script, "--only", "nope"],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("unknown portable row", p.stderr)


if __name__ == "__main__":
    unittest.main()
