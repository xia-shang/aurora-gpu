#!/usr/bin/env python3
"""Unit tests for the timing-v2 fit tool and the live-RTL report override.

These are pure-Python checks on synthetic data; they do not need gem5 or the
RTL simulator.  The end-to-end run is
``thirdparty/aurora-gem5/tests/run_gem5_timing.sh --model v2``.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TESTS = os.path.join(ROOT, "thirdparty", "aurora-gem5", "tests")
sys.path.insert(0, TESTS)

import fit_timing  # noqa: E402
import timing_report  # noqa: E402


class FitMathTest(unittest.TestCase):
    def test_solve_normal_recovers_exact_solution(self) -> None:
        # 2*x + 3*y = 8 ; 4*x - y = 2  ->  x = 14/14 = 1, y = 2
        rows = [[2.0, 3.0], [4.0, -1.0]]
        sol = fit_timing.solve_normal(rows, [8.0, 2.0])
        self.assertAlmostEqual(sol[0], 1.0, places=9)
        self.assertAlmostEqual(sol[1], 2.0, places=9)

    def test_nnls_clamps_negative_columns(self) -> None:
        #  a + b = 2 ; a - 2b = 3  ->  a = 7/3, b = -1/3.  NNLS drops b.
        rows = [[1.0, 1.0], [1.0, -2.0]]
        sol = fit_timing.nnls(rows, [2.0, 3.0], ["a", "b"])
        self.assertAlmostEqual(sol["a"], 2.5, places=9)
        self.assertEqual(sol["b"], 0.0)

    def test_fetch_regression_recovers_rtl_constants(self) -> None:
        # RTL relation: fetch_stall = 2*issued + 10*icache_misses.
        points = [
            (16.0, 2.0, 52.0),
            (490.0, 4.0, 1020.0),
            (204.0, 3.0, 438.0),
            (116.0, 15.0, 382.0),
            (40.0, 5.0, 130.0),
            (131.0, 2.0, 282.0),
        ]
        fetch, miss = fit_timing.two_var_fit(points)
        self.assertAlmostEqual(fetch, 2.0, places=6)
        self.assertAlmostEqual(miss, 10.0, places=6)


class TimingReportOverrideTest(unittest.TestCase):
    def test_rtl_override_uses_live_counter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "run.log")
            base = os.path.join(tmp, "baseline.json")
            rtl = os.path.join(tmp, "rtl.json")
            with open(log, "w", encoding="utf-8") as fh:
                fh.write("TIMING vecadd cycles=250 insts=16\n"
                         "TIMING PASS all 1 kernels\n")
            with open(base, "w", encoding="utf-8") as fh:
                json.dump({
                    "model_version": "g8timing-v2-test",
                    "rtl_revision": "test",
                    "parameters": {},
                    "kernels": [{
                        "name": "vecadd",
                        "rtl_active_cycles": 221,
                        "rtl_total_cycles": 1016,
                    }],
                }, fh)
            with open(rtl, "w", encoding="utf-8") as fh:
                json.dump({"kernels": {
                    "vecadd": {"rtl_active_cycles": 253,
                               "rtl_total_cycles": 1016},
                }}, fh)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = timing_report.main([log, "--baseline", base,
                                         "--rtl", rtl])
            text = out.getvalue()
            self.assertEqual(rc, 0, text)
            self.assertIn("RTL source: live measurement", text)
            self.assertIn("| vecadd | 253 | 250 | -1.2% |", text)


if __name__ == "__main__":
    unittest.main()
