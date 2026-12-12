#!/usr/bin/env python3
"""Budget regression for the V3 queued timing model (`g8timing-v3`).

The model is the gem5 ``--gpu-timing queued`` path: calibrated
instruction/fetch/shared terms plus an analytical L1/L2/MSHR/queue/DRAM
pipeline.  This test reads the checked-in fit table and the held-out table and
fails if any kernel is outside its stated budget:

* fit set:      +/-10% (regression bound on the measured kernels);
* held-out set: +/-15% (V3 kernel-cycles exit target).

It is a pure-Python check, so it runs in the normal unit-test sweep.  The
end-to-end runs are ``run_gem5_timing.sh --model v3`` and
``run_gem5_holdout.sh --model v3``; both also exit non-zero on a budget miss.

See docs/10-gem5.md §5.5 for the model assumptions and the structural gaps.
"""

from __future__ import annotations

import json
import os
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TESTS = os.path.join(ROOT, "thirdparty", "aurora-gem5", "tests")

FIT_BOUND_PCT = 10.0
HOLDOUT_BOUND_PCT = 15.0

REQUIRED_PARAMS = (
    "timing_inst_cost",
    "timing_l1_hit_latency",
    "timing_l2_hit_latency",
    "timing_l2_lines",
    "timing_l2_assoc",
    "timing_l2_mshrs",
    "timing_l1_mshrs",
    "timing_queue_depth",
    "timing_dram_latency",
    "timing_dram_bandwidth",
    "timing_dram_concurrency",
)


def _load(name: str) -> dict:
    with open(os.path.join(TESTS, name), encoding="utf-8") as fh:
        return json.load(fh)


def _check_table(testcase: unittest.TestCase, data: dict, bound: float,
                 field: str) -> list[tuple[str, float]]:
    testcase.assertEqual(data.get("model_version"), "g8timing-v3")
    rows = data["kernels"]
    if isinstance(rows, dict):
        rows = [dict(kernel, name=name) for name, kernel in rows.items()]
    errors = []
    for kernel in rows:
        name = kernel["name"]
        actual = kernel["rtl_active_cycles"]
        modeled = kernel.get(field)
        testcase.assertIsNotNone(modeled, f"{name}: missing {field}")
        testcase.assertGreater(modeled, 0, f"{name}: {field} was not filled")
        error = (float(modeled) - float(actual)) / float(actual) * 100.0
        errors.append((name, error))
        testcase.assertLessEqual(
            abs(error), bound,
            f"{name}: {error:+.1f}% is outside the +/-{bound:.1f}% budget "
            f"(RTL {actual}, model {modeled})")
    return errors


class TimingV3BudgetTest(unittest.TestCase):
    def test_parameters_are_versioned_and_complete(self) -> None:
        fit = _load("timing_baseline_v3.json")
        for key in REQUIRED_PARAMS:
            self.assertIn(key, fit["parameters"])
        # The V3 path must not fall back to the fitted per-instruction memory
        # adder it is meant to replace.
        self.assertEqual(fit["parameters"]["timing_global_mem"], 0)
        self.assertEqual(fit["parameters"]["timing_global_miss"], 0)

    def test_fit_set_within_budget(self) -> None:
        fit = _load("timing_baseline_v3.json")
        errors = _check_table(self, fit, FIT_BOUND_PCT, "modeled_cycles")
        mape = sum(abs(e) for _, e in errors) / len(errors)
        self.assertLessEqual(mape, FIT_BOUND_PCT,
                             f"fit-set MAPE {mape:.1f}% exceeds budget")

    def test_held_out_set_within_v3_target(self) -> None:
        holdout = _load("holdout_baseline_v3.json")
        errors = _check_table(self, holdout, HOLDOUT_BOUND_PCT,
                              "modeled_cycles")
        mape = sum(abs(e) for _, e in errors) / len(errors)
        self.assertLessEqual(mape, HOLDOUT_BOUND_PCT,
                             f"held-out MAPE {mape:.1f}% exceeds budget")


if __name__ == "__main__":
    unittest.main()
