#!/usr/bin/env python3
"""Deterministic tests for the v7 cross-engine calibration/holdout report.

Pure Python and offline: consumes only checked-in recorded-RTL baselines.
Covers fitted/exact/structural annotations, fit/held-out error bounds, seed
stability, loud budget/annotation failures and CLI determinism.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TESTS = os.path.join(ROOT, "thirdparty", "aurora-gem5", "tests")
sys.path.insert(0, TESTS)

import calibration_v7  # noqa: E402


class CalibrationV7Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sources = calibration_v7.load_sources()
        cls.validation = calibration_v7.validate_all(cls.sources)
        cls.components = cls.validation["components"]


class CalibrationV7SchemaTest(CalibrationV7Base):
    def test_version_policy_and_explicit_annotations(self) -> None:
        self.assertEqual(self.validation["model_version"], "g8calibration-v7")
        self.assertIn("fitted", self.validation["annotation_policy"].lower())
        self.assertIn("structural", self.validation["annotation_policy"].lower())
        expected = {
            "cpu_cu": "fitted",
            "l2": "fitted",
            "dram": "exact_contract",
            "rop": "fitted",
            "tmu": "fitted",
            "cu_engine": "structural",
            "dma": "structural",
            "mcu": "structural",
        }
        self.assertEqual({k: v["annotation"]
                          for k, v in self.components.items()}, expected)
        ann = self.validation["component_annotations"]
        self.assertEqual(ann["fitted"],
                         ["cpu_cu", "l2", "rop", "tmu"])
        self.assertEqual(ann["exact_contract"], ["dram"])
        self.assertEqual(ann["structural"],
                         ["cu_engine", "dma", "mcu"])
        for name in ("cu_engine", "dma", "mcu"):
            self.assertIsNone(
                self.components[name]["error_bound_pct"], name)
            self.assertIn("structural", self.components[name]["method"])

    def test_all_components_within_bounds(self) -> None:
        self.assertTrue(self.validation["all_ok"])
        self.assertEqual(calibration_v7.check_budgets(self.validation), [])
        for name, comp in self.components.items():
            self.assertTrue(comp["ok"], name)
            self.assertTrue(all(comp["checks"].values()), name)

    def test_fitted_error_bounds_are_exact_recorded_values(self) -> None:
        cpu = self.components["cpu_cu"]
        self.assertEqual(cpu["fit"]["count"], 4)
        self.assertAlmostEqual(cpu["fit"]["mape_pct"], 4.6, places=4)
        self.assertAlmostEqual(cpu["fit"]["worst_pct"], 7.9, places=4)
        self.assertEqual(cpu["holdout"]["count"], 5)
        self.assertAlmostEqual(cpu["holdout"]["mape_pct"], 7.56, places=4)
        self.assertAlmostEqual(cpu["holdout"]["worst_pct"], -13.2, places=4)
        self.assertTrue(cpu["checks"]["legacy_rows_excluded"])
        l2 = self.components["l2"]
        self.assertAlmostEqual(l2["fit"]["mape_pct"], 0.8768, places=4)
        self.assertAlmostEqual(l2["fit"]["worst_pct"], -2.1739, places=4)
        self.assertEqual(l2["holdout"]["mape_pct"], 0.0)
        self.assertEqual(l2["holdout"]["worst_pct"], 0.0)
        self.assertTrue(l2["checks"]["peak_outstanding_exact"])
        self.assertTrue(l2["checks"]["fit_parameters_reproducible"])
        dram = self.components["dram"]
        self.assertTrue(dram["checks"]["all_exact"])
        self.assertTrue(dram["checks"]["row_count_exact"])
        self.assertEqual(dram["error_bound_pct"]["contract_error_pct"], 0.0)
        rop = self.components["rop"]
        self.assertAlmostEqual(rop["holdout"]["worst_pct"], 3.81, places=2)
        self.assertTrue(rop["checks"]["wide_direction_ok"])
        tmu = self.components["tmu"]
        self.assertAlmostEqual(tmu["fit"]["mape_pct"], 0.27, places=2)
        self.assertAlmostEqual(tmu["holdout"]["mape_pct"], 1.68, places=2)
        self.assertAlmostEqual(tmu["holdout"]["worst_pct"], -4.8, places=2)

    def test_structural_engine_fixture_annotations(self) -> None:
        cu = self.components["cu_engine"]
        self.assertEqual(cu["fit"], None)
        self.assertEqual(cu["holdout"], None)
        self.assertTrue(cu["checks"]["directed_complete"])
        dma = self.components["dma"]
        self.assertEqual(dma["fixtures"]["async_cycles"], 13231)
        self.assertEqual(dma["fixtures"]["mq_order"], "0101")
        mcu = self.components["mcu"]
        self.assertEqual(mcu["fixtures"]["mcu_fw_stages"], 202)
        self.assertEqual(mcu["fixtures"]["cq_depth"], 8)
        self.assertEqual(mcu["fixtures"]["record_bytes"], [32, 64])


class CalibrationV7SeedTest(CalibrationV7Base):
    def test_seed_stability_and_digests(self) -> None:
        ss = self.validation["seed_stability"]
        self.assertTrue(ss["all_ok"])
        self.assertEqual(ss["seeds"], 5)
        self.assertEqual(ss["unique_digests"], 5)
        for row in ss["rows"]:
            self.assertEqual(row["digest"], row["fixture_digest"])
            self.assertTrue(row["workload_stable"])
            self.assertTrue(row["deterministic"])
            self.assertTrue(row["checks_ok"])
        self.assertEqual([r["digest"] for r in ss["rows"]],
                         ["47c93b49", "df32b677", "30bb8360", "f6e07a9f",
                          "63735ca6"])
        self.assertEqual([r["cycles"] for r in ss["rows"]],
                         [895, 1015, 902, 1245, 990])

    def test_seed_digest_mismatch_fails_loudly(self) -> None:
        saved = dict(calibration_v7.EXPECTED_SEED_DIGESTS)
        try:
            calibration_v7.EXPECTED_SEED_DIGESTS[0] = "00000000"
            ss = calibration_v7.evaluate_seed_stability(self.sources["v5_coh"])
        finally:
            calibration_v7.EXPECTED_SEED_DIGESTS.clear()
            calibration_v7.EXPECTED_SEED_DIGESTS.update(saved)
        self.assertFalse(ss["all_ok"])
        self.assertFalse(ss["rows"][0]["ok"])


class CalibrationV7NegativeTest(CalibrationV7Base):
    def test_budget_violation_detected(self) -> None:
        sources = copy.deepcopy(self.sources)
        for row in sources["v3"]["kernels"]:
            if row["name"] == "vecadd":
                row["error_pct"] = 12.5
        comp = calibration_v7.evaluate_cpu_cu(sources["v3"], sources["h3"])
        self.assertFalse(comp["ok"])
        self.assertFalse(comp["checks"]["fit_within_bound"])
        self.assertTrue(comp["checks"]["holdout_within_bound"])

        sources2 = copy.deepcopy(self.sources)
        for row in sources2["h3"]["kernels"].values():
            if "rtl_active_cycles" in row:
                row["error_pct"] = 25.0
        comp2 = calibration_v7.evaluate_cpu_cu(sources2["v3"], sources2["h3"])
        self.assertFalse(comp2["ok"])
        self.assertFalse(comp2["checks"]["holdout_within_bound"])

    def test_tmu_and_l2_drift_detected(self) -> None:
        sources = copy.deepcopy(self.sources)
        sources["v4"]["observations"]["tmu_sampling"]["runs"][0]["cycles"] *= 2
        tmu = calibration_v7.evaluate_tmu(sources["v4"])
        self.assertFalse(tmu["ok"])
        sources2 = copy.deepcopy(self.sources)
        sources2["v5_coh"]["parameters"]["l2_event"]["timing"][
            "hit_response_cycles"] = 99
        l2 = calibration_v7.evaluate_l2(sources2["v5_coh"])
        self.assertFalse(l2["ok"])
        self.assertFalse(l2["checks"]["fit_parameters_reproducible"])

    def test_missing_holdout_rows_fail(self) -> None:
        v3 = copy.deepcopy(self.sources["v3"])
        h3 = copy.deepcopy(self.sources["h3"])
        h3["kernels"] = {}
        comp = calibration_v7.evaluate_cpu_cu(v3, h3)
        self.assertFalse(comp["ok"])
        self.assertFalse(comp["checks"]["holdout_coverage_complete"])
        self.assertEqual(comp["holdout"]["count"], 0)

    def test_check_budgets_reports_component_and_seed_failures(self) -> None:
        bad = copy.deepcopy(self.validation)
        bad["components"]["l2"]["ok"] = False
        bad["seed_stability"]["all_ok"] = False
        failures = calibration_v7.check_budgets(bad)
        self.assertEqual(len(failures), 2)
        self.assertTrue(any(f.startswith("l2:") for f in failures))
        self.assertTrue(any(f.startswith("seed_stability:") for f in failures))


class CalibrationV7CliTest(CalibrationV7Base):
    def test_cli_default_and_json_deterministic(self) -> None:
        script = os.path.join(TESTS, "calibration_v7.py")
        a = subprocess.run([sys.executable, script, "--strict"],
                           capture_output=True, text=True, timeout=120)
        b = subprocess.run([sys.executable, script, "--strict"],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(a.returncode, 0, a.stdout + a.stderr)
        self.assertEqual(a.stdout, b.stdout)
        self.assertIn("PASS: v7 calibration/holdout report", a.stdout)
        self.assertIn("annotation=structural", a.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "report.json")
            p = subprocess.run(
                [sys.executable, script, "--json-out", out],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            with open(out, encoding="utf-8") as handle:
                data = json.load(handle)
            self.assertEqual(data["model_version"], "g8calibration-v7")
            self.assertTrue(data["all_ok"])
            self.assertEqual(
                data["component_annotations"]["structural"],
                ["cu_engine", "dma", "mcu"])


if __name__ == "__main__":
    unittest.main()
