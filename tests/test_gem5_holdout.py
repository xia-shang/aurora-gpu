#!/usr/bin/env python3
"""Unit tests for the held-out calibrated-timing report (PASS/WARN/FAIL).

These use synthetic TIMING logs and RTL JSON, so they run without gem5 or a
Verilator build.  The end-to-end run is
``thirdparty/aurora-gem5/tests/run_gem5_holdout.sh``.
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
sys.path.insert(0, os.path.join(ROOT, "thirdparty", "aurora-gem5", "tests"))

import holdout_report  # noqa: E402


def _timing_log(rows: dict[str, int]) -> str:
    lines = ["Aurora gem5 timing calibration (calibrated mode)"]
    for name, cycles in rows.items():
        lines.append(f"TIMING {name} cycles={cycles} insts=1")
    lines.append(f"TIMING PASS all {len(rows)} kernels")
    return "\n".join(lines) + "\n"


def _rtl(rows: dict[str, int]) -> dict[str, dict[str, int]]:
    return {
        name: {
            "rtl_active_cycles": active,
            "rtl_grid_cycles": active + 5,
            "rtl_total_cycles": 1016,
        }
        for name, active in rows.items()
    }


class HoldoutReportTest(unittest.TestCase):
    def _run(self, modeled: dict[str, int], actual: dict[str, int],
             extra_args: list[str] | None = None) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "run.log")
            rtl = os.path.join(tmp, "rtl.json")
            with open(log, "w", encoding="utf-8") as fh:
                fh.write(_timing_log(modeled))
            with open(rtl, "w", encoding="utf-8") as fh:
                json.dump({"kernels": _rtl(actual)}, fh)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = holdout_report.main(
                    [log, "--rtl", rtl] + (extra_args or []))
            return rc, out.getvalue(), tmp

    def test_all_pass(self) -> None:
        rc, text, _ = self._run({"a": 100, "b": 200}, {"a": 100, "b": 205})
        self.assertEqual(rc, 0, text)
        self.assertIn("| a | 100 | 100 | +0.0% | PASS |", text)
        self.assertIn("PASS: every held-out kernel", text)

    def test_warn_band_returns_zero(self) -> None:
        rc, text, _ = self._run({"a": 112, "b": 200}, {"a": 100, "b": 200})
        self.assertEqual(rc, 0, text)
        self.assertIn("| a | 100 | 112 | +12.0% | WARN |", text)
        self.assertIn("WARN: 1 held-out kernel", text)

    def test_fail_band_returns_one(self) -> None:
        rc, text, _ = self._run({"a": 150, "b": 200}, {"a": 100, "b": 200})
        self.assertEqual(rc, 1, text)
        self.assertIn("| a | 100 | 150 | +50.0% | FAIL |", text)
        self.assertIn("worst: a +50.0%", text)
        self.assertIn("mean signed error: +25.0%", text)
        self.assertIn("FAIL: 1 held-out kernel", text)

    def test_missing_kernel_fails(self) -> None:
        rc, text, _ = self._run({"a": 100}, {"a": 100, "b": 200})
        self.assertEqual(rc, 1, text)
        self.assertIn("MISSING", text)

    def test_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "run.log")
            rtl = os.path.join(tmp, "rtl.json")
            out = os.path.join(tmp, "report.json")
            with open(log, "w", encoding="utf-8") as fh:
                fh.write(_timing_log({"a": 112}))
            with open(rtl, "w", encoding="utf-8") as fh:
                json.dump({"kernels": _rtl({"a": 100})}, fh)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = holdout_report.main(
                    [log, "--rtl", rtl, "--json-out", out])
            self.assertEqual(rc, 0)
            with open(out, encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertEqual(data["bands"]["pass_pct"], 10.0)
            self.assertEqual(data["bands"]["warn_pct"], 15.0)
            self.assertEqual(data["kernels"][0]["status"], "WARN")


if __name__ == "__main__":
    unittest.main()
