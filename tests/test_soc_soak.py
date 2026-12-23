#!/usr/bin/env python3
"""Unit/negative tests for the bounded deterministic SoC soak orchestrator.

No simulator is required: these tests cover digest determinism, per-iteration
evidence equality, row-order/set validation, bounded iteration limits and the
CLI configuration checks.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "soc"))

import run_soak as soak  # noqa: E402


def summary(rows: list[str], cycles_offset: int = 0) -> dict:
    return {
        "schema": "aurora-soc-v2-matrix/1",
        "failures": 0,
        "rows": [
            {
                "row": name,
                "cycles": 1000 + i + cycles_offset,
                "words_checked": 64 + i,
                "fault": "exact",
            }
            for i, name in enumerate(rows)
        ],
    }


class SocSoakTest(unittest.TestCase):
    def test_validate_soak_deterministic_digest(self) -> None:
        rows = ["fault-iommu", "fault-dma"]
        sums = [summary(rows), summary(rows)]
        report = soak.validate_soak(sums, rows, 2)
        self.assertTrue(report["all_ok"])
        self.assertTrue(report["deterministic"])
        self.assertEqual(report["total_runs"], 4)
        self.assertEqual(report["total_cycles"], 2 * (1000 + 1001))
        self.assertEqual(report["total_words"], 2 * (64 + 65))
        self.assertEqual(len(set(report["per_iteration_sha256"])), 1)
        self.assertEqual(len(report["evidence_sha256"]), 64)

    def test_non_deterministic_evidence_rejected(self) -> None:
        rows = ["fault-iommu", "fault-dma"]
        sums = [summary(rows), summary(rows, cycles_offset=1)]
        with self.assertRaises(soak.SoakError):
            soak.validate_soak(sums, rows, 2)
        sums2 = [summary(rows), summary(rows)]
        sums2[1]["rows"][0]["fault"] = "different"
        with self.assertRaises(soak.SoakError):
            soak.validate_soak(sums2, rows, 2)

    def test_row_set_order_and_failure_rejected(self) -> None:
        rows = ["fault-iommu", "fault-dma"]
        bad = summary(["fault-dma", "fault-iommu"])
        with self.assertRaises(soak.SoakError):
            soak.validate_soak([bad], rows, 1)
        failed = summary(rows)
        failed["failures"] = 1
        with self.assertRaises(soak.SoakError):
            soak.validate_soak([failed], rows, 1)
        missing_cycles = summary(rows)
        del missing_cycles["rows"][0]["cycles"]
        with self.assertRaises(soak.SoakError):
            soak.validate_soak([missing_cycles], rows, 1)

    def test_iteration_bounds_and_count(self) -> None:
        rows = ["fault-iommu"]
        with self.assertRaises(soak.SoakError):
            soak.validate_soak([], rows, 0)
        with self.assertRaises(soak.SoakError):
            soak.validate_soak([summary(rows)], rows, 2)
        with self.assertRaises(soak.SoakError):
            soak.validate_soak([summary(rows)] * (soak.MAX_ITERATIONS + 1),
                               rows, soak.MAX_ITERATIONS + 1)

    def test_cli_rejects_bad_budget_and_unknown_rows(self) -> None:
        tool = ROOT / "tests" / "soc" / "run_soak.py"
        for args in (
            ["--iterations", "0"],
            ["--iterations", "1", "--rows", "no-such-row"],
            ["--iterations", "1", "--max-wall-seconds", "0"],
        ):
            proc = subprocess.run(
                [sys.executable, str(tool), *args],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=60,
            )
            self.assertNotEqual(proc.returncode, 0, proc.stdout)

    def test_cli_sim_only_plan_lists_all_rows(self) -> None:
        tool = ROOT / "tests" / "soc" / "run_soak.py"
        proc = subprocess.run(
            [sys.executable, str(tool), "--rows", "soak-board,fault-iommu",
             "--iterations", "3", "--sim-only-check"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("rows=2", proc.stdout)
        self.assertIn("iterations=3", proc.stdout)
        self.assertIn("runs=6", proc.stdout)
        self.assertIn("SOAK PLAN", proc.stdout)


if __name__ == "__main__":
    unittest.main()
