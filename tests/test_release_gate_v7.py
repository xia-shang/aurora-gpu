#!/usr/bin/env python3
"""Tests for release-gate V0-V5 orchestration additions (batch 14 G4)."""

from __future__ import annotations

import argparse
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
import release_gate as rg  # noqa: E402


def _specs() -> dict:
    args = argparse.Namespace(build_firmware=False, slow=False,
                              module_tbs=False)
    specs, _ = rg.build_specs(args)
    return {spec.id: spec for spec in specs}


class ReleaseGateV7Test(unittest.TestCase):
    def test_new_gate_rows_and_levels_present(self) -> None:
        specs = _specs()
        expected = {
            "timing-v7-trace": ("V3", "core"),
            "calibration-v7": ("V3", "core"),
            "soc-portable-matrix": ("V2", "core"),
            "coverage-matrix": ("V0", "V5", "core"),
        }
        for name, want in expected.items():
            self.assertIn(name, specs)
            spec = specs[name]
            if len(want) == 3:
                self.assertEqual(tuple(spec.levels), want[:2])
                self.assertEqual(spec.kind, want[2])
            else:
                self.assertEqual(tuple(spec.levels), (want[0],))
                self.assertEqual(spec.kind, want[1])
            self.assertIsNotNone(spec.cmd)
            self.assertTrue(spec.expect_text)

    def test_count_contracts_match_repository_inventory(self) -> None:
        specs = _specs()
        self.assertEqual(
            specs["coverage-matrix"].expect["features"],
            len(cm.FEATURES))
        self.assertEqual(specs["coverage-matrix"].expect["features"], 14)
        self.assertEqual(
            specs["soc-portable-matrix"].expect["rows"], 5)
        # The Python denominator matches the non-legacy suite inventory
        # (full discover 1258 - 29 legacy test_mma_model methods = 1229).
        specs_py = specs["python-suite"]
        self.assertEqual(specs_py.expect["tests"], 1229)
        self.assertEqual(specs_py.expect["tests"], 1258 - 29)

    def test_skip_categories_cover_meta_legacy_and_reason_forms(self) -> None:
        specs = _specs()
        cases = [
            (specs["v3-calibrated-timing"], "no evidence", "meta_open"),
            (specs["fpga-emulation"], "not started", "meta_open"),
            (specs["python-suite-legacy-mma"], "legacy", "legacy_excluded"),
            (specs["rtl-triangle"], "not selected by --only", "not_selected"),
            (specs["rtl-vecadd"], "missing artifact sim (path)",
             "artifact_missing"),
            (specs["rtl-vecadd"], "stale artifact sim (path) predates",
             "artifact_stale"),
            (specs["rtl-vecadd"], "project artifact(s) outside this worktree",
             "external_artifact"),
            (specs["rtl-vecadd"], "missing tool(s): ctest", "missing_tool"),
            (specs["module-tbs"], "opt-in heavy row; pass --module-tbs",
             "opt_in"),
            (specs["python-suite"], "count contract: tests=0", "count_contract"),
        ]
        for spec, reason, want in cases:
            entry = rg.skip_entry(spec, reason)
            self.assertEqual(entry["skip_category"], want, reason)
            self.assertEqual(entry["reason"], reason)

    def test_bundle_proof_deterministic_on_repo(self) -> None:
        a = rg.build_bundle_proof(ROOT)
        b = rg.build_bundle_proof(ROOT)
        self.assertTrue(a["available"], a)
        self.assertTrue(a["reproducible"], a)
        self.assertEqual(a, b)
        self.assertEqual(a["schema"], "aurora-release-bundle/1")
        self.assertEqual(len(a["manifest_sha256"]), 64)
        self.assertGreater(a["files"], 500)
        self.assertIn("clean_tree", a)
        self.assertIn("policy_issues", a)

    def test_cli_list_contains_new_rows_and_is_deterministic(self) -> None:
        script = str(ROOT / "scripts/release_gate.py")
        a = subprocess.run([sys.executable, script, "--list"], cwd=ROOT,
                           capture_output=True, text=True, timeout=60)
        b = subprocess.run([sys.executable, script, "--list"], cwd=ROOT,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(a.stdout, b.stdout)
        for name in ("timing-v7-trace", "calibration-v7",
                     "soc-portable-matrix", "coverage-matrix",
                     "python-suite", "v3-calibrated-timing",
                     "fpga-emulation", "deqp-vk-api"):
            self.assertIn(name, a.stdout)
        self.assertIn("legacy", a.stdout)


if __name__ == "__main__":
    unittest.main()
