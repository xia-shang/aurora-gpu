#!/usr/bin/env python3
"""Unit/negative tests for the structured coverage/regression matrix report."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import coverage_matrix as cm  # noqa: E402


class CoverageMatrixSchemaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.matrix = cm.build_matrix()

    def test_schema_and_feature_rows_complete(self) -> None:
        self.assertEqual(self.matrix["schema"], cm.SCHEMA)
        features = self.matrix["features"]
        names = [row["feature"] for row in features]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(features), len(cm.FEATURES))
        for required in (
                "g1_event_queue_trace", "g2_calibration_holdout",
                "g3_soc_matrix", "g4_release_gate", "g5_coverage_matrix"):
            self.assertIn(required, names)
        for row in features:
            t = row["tests"]
            self.assertGreater(t["total"], 0, row["feature"])
            self.assertEqual(
                t["total"],
                t["positive"] + t["negative"] + t["combo"])
            self.assertGreater(len(row["gaps"]), 0, row["feature"])
            self.assertTrue(all(isinstance(g, str) and g.strip()
                                for g in row["gaps"]))
            self.assertEqual(set(t["ids"]),
                             {"positive", "negative", "combo"})
            self.assertEqual(
                row["category_gaps"],
                [cat for cat in ("positive", "negative", "combo")
                 if not t["ids"][cat]])

    def test_summary_counts_match_rows(self) -> None:
        s = self.matrix["summary"]
        rows = self.matrix["features"]
        self.assertEqual(s["features"], len(rows))
        self.assertEqual(s["missing_selectors"], 0)
        self.assertEqual(s["matched_test_entries"],
                         sum(r["tests"]["total"] for r in rows))
        for cat in ("positive", "negative", "combo"):
            self.assertEqual(s[cat], sum(r["tests"][cat] for r in rows))
            self.assertEqual(
                s[f"features_with_{cat}"],
                sum(1 for r in rows if r["tests"][cat] > 0))
        self.assertEqual(s["gaps"], sum(len(r["gaps"]) for r in rows))
        self.assertGreater(s["python_tests_discovered"], 1000)
        self.assertGreater(s["ctest_rows_discovered"], 200)

    def test_g1_g5_have_new_slice_evidence(self) -> None:
        by_name = {row["feature"]: row for row in self.matrix["features"]}
        g1 = by_name["g1_event_queue_trace"]
        self.assertIn("tests/test_timing_v7.py",
                      g1["selectors"]["python_modules"])
        self.assertIn("thirdparty/aurora-gem5/tests/timing_v7.py",
                      g1["selectors"]["scripts"])
        g2 = by_name["g2_calibration_holdout"]
        self.assertIn("tests/test_calibration_v7.py",
                      g2["selectors"]["python_modules"])
        g3 = by_name["g3_soc_matrix"]
        self.assertIn("tests/test_soc_portable.py",
                      g3["selectors"]["python_modules"])
        self.assertIn("tests/soc/run_portable.py",
                      g3["selectors"]["scripts"])
        g4 = by_name["g4_release_gate"]
        self.assertIn("tests/test_release_gate_v7.py",
                      g4["selectors"]["python_modules"])
        g5 = by_name["g5_coverage_matrix"]
        self.assertIn("tests/test_coverage_matrix.py",
                      g5["selectors"]["python_modules"])

    def test_classification_heuristic(self) -> None:
        self.assertEqual(cm.classify_test("test_wrapper_negative"), "negative")
        self.assertEqual(cm.classify_test("test_reject_bad_scope"), "negative")
        self.assertEqual(cm.classify_test("test_trace_pairing"), "combo")
        self.assertEqual(cm.classify_test("test_basic_alu"), "positive")
        self.assertEqual(
            cm.classify_test("tests/test_x.py::test_budget_drift"),
            "negative")


class CoverageMatrixNegativeTest(unittest.TestCase):
    def test_missing_selector_rejected(self) -> None:
        fresh = cm.Feature(
            "bad", "bad feature", python_modules=("tests/test_missing.py",),
            gaps=("gap",))
        with self.assertRaises(cm.MatrixError):
            cm.build_feature_row(fresh, cm._scan_python_tests(),
                                 cm._scan_ctests())

    def test_missing_ctest_and_script_rejected(self) -> None:
        fresh = cm.Feature(
            "bad", "bad feature",
            ctest_patterns=(r"^definitely_not_a_ctest$",),
            scripts=("scripts/not_a_real_script.py",),
            gaps=("gap",))
        with self.assertRaises(cm.MatrixError):
            cm.build_feature_row(fresh, cm._scan_python_tests(),
                                 cm._scan_ctests())

    def test_empty_gaps_and_empty_selector_rejected(self) -> None:
        fresh = cm.Feature(
            "bad", "bad feature",
            python_modules=("tests/test_coverage_matrix.py",), gaps=())
        with self.assertRaises(cm.MatrixError):
            cm.build_feature_row(fresh, cm._scan_python_tests(),
                                 cm._scan_ctests())
        fresh2 = cm.Feature("bad2", "empty", gaps=("gap",))
        with self.assertRaises(cm.MatrixError):
            cm.build_feature_row(fresh2, cm._scan_python_tests(),
                                 cm._scan_ctests())


class CoverageMatrixCliTest(unittest.TestCase):
    def test_cli_check_and_json_deterministic(self) -> None:
        script = str(ROOT / "scripts/coverage_matrix.py")
        with tempfile.TemporaryDirectory() as tmp:
            out1 = os.path.join(tmp, "m1.json")
            out2 = os.path.join(tmp, "m2.json")
            p1 = subprocess.run(
                [sys.executable, script, "--check", "--json-out", out1],
                cwd=ROOT, capture_output=True, text=True, timeout=60)
            p2 = subprocess.run(
                [sys.executable, script, "--check", "--json-out", out2],
                cwd=ROOT, capture_output=True, text=True, timeout=60)
            self.assertEqual(p1.returncode, 0, p1.stdout + p1.stderr)
            self.assertEqual(p1.stdout, p2.stdout)
            self.assertIn("PASS coverage matrix", p1.stdout)
            with open(out1, "rb") as a, open(out2, "rb") as b:
                self.assertEqual(a.read(), b.read())
            with open(out1, encoding="utf-8") as handle:
                data = json.load(handle)
            self.assertEqual(data["schema"], cm.SCHEMA)
            self.assertEqual(data["summary"]["missing_selectors"], 0)

    def test_cli_unknown_feature_rejected(self) -> None:
        script = str(ROOT / "scripts/coverage_matrix.py")
        p = subprocess.run(
            [sys.executable, script, "--only", "nope"], cwd=ROOT,
            capture_output=True, text=True, timeout=60)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("unknown feature", p.stderr)


if __name__ == "__main__":
    unittest.main()
