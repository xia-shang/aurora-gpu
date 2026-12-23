#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and negative tests for the G8 external-evidence closure ledger.

The ledger must stay honest: missing external prerequisites are explicit
external-blocked/deferred records and every claim flag stays false.  Presence
of a prerequisite only moves an item to available-not-run; it never invents a
pass.
"""

from __future__ import annotations

import copy
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evidence_closure as ec  # noqa: E402


class EvidenceClosureTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="aurora-closure-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_external_prerequisites_are_blocked_and_claim_false(
            self) -> None:
        report = ec.build_report(root=ROOT, env={},
                                 gem5_opt=self.tmp / "absent-gem5.opt")
        self.assertEqual(report["schema"], "aurora-g8-external-closure/1")
        self.assertTrue(all(v is False for v in report["claims"].values()))
        self.assertEqual(
            [x["id"] for x in report["external_items"]],
            list(ec.EXTERNAL_IDS))
        for item in report["external_items"]:
            self.assertEqual(item["status"], "external-blocked")
            self.assertFalse(item["prerequisite_present"])
            self.assertIs(item["claim"], False)
        self.assertEqual(report["deferred_proxy_items"][0]["status"],
                         "deferred-bounded-proxy")
        self.assertIs(report["deferred_proxy_items"][0]["soak_24h_claim"],
                      False)
        self.assertEqual([x["id"] for x in report["deferred_scope"]],
                         list(ec.DEFERRED_SCOPE_IDS))
        self.assertEqual(
            report["evidence_audit"]["default_contracts"],
            ec.DEFAULT_CONTRACTS)
        self.assertEqual(ec.validate_report(report, root=ROOT), [])
        # Deterministic canonical report and digest.
        a = ec.canonical_json(report)
        b = ec.canonical_json(ec.build_report(
            root=ROOT, env={}, gem5_opt=self.tmp / "absent-gem5.opt"))
        self.assertEqual(a, b)
        self.assertEqual(len(ec.canonical_digest(report)), 64)

    def test_present_prerequisites_become_available_not_run_only(self) -> None:
        deqp = self.tmp / "deqp-vk"
        deqp.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        deqp.chmod(deqp.stat().st_mode | stat.S_IXUSR)
        gem5 = self.tmp / "gem5.opt"
        gem5.write_text("stub", encoding="utf-8")
        report = ec.build_report(
            root=ROOT,
            env={"DEQP_VK_BIN": str(deqp),
                 "AURORA_FPGA_SYNTH": "fake-synth",
                 "AURORA_FPGA_BOARD": "fake-board"},
            gem5_opt=gem5,
        )
        for item in report["external_items"]:
            self.assertTrue(item["prerequisite_present"])
            self.assertEqual(item["status"], "available-not-run")
            self.assertIs(item["claim"], False)
        self.assertIs(report["external_items"][0]["conformance_claim"], False)
        self.assertIs(report["external_items"][1]["synthesis_claim"], False)
        self.assertIs(report["external_items"][1]["board_claim"], False)
        self.assertIs(report["external_items"][2]["integration_claim"], False)
        self.assertFalse(report["claims"]["conformance_claim"])
        self.assertEqual(ec.validate_report(report, root=ROOT), [])

    def test_partial_fpga_or_non_executable_cts_stays_blocked(self) -> None:
        deqp = self.tmp / "not-exec"
        deqp.write_text("data", encoding="utf-8")
        deqp.chmod(0o644)
        report = ec.build_report(
            root=ROOT,
            env={"DEQP_VK_BIN": str(deqp),
                 "AURORA_FPGA_SYNTH": "only-synth"},
            gem5_opt=self.tmp / "absent.opt",
        )
        self.assertEqual(report["external_items"][0]["status"],
                         "external-blocked")
        self.assertEqual(report["external_items"][1]["status"],
                         "external-blocked")

    def test_tampered_claims_and_reports_rejected(self) -> None:
        report = ec.build_report(root=ROOT, env={},
                                 gem5_opt=self.tmp / "absent.opt")
        bad = copy.deepcopy(report)
        bad["claims"]["conformance_claim"] = True
        self.assertTrue(ec.validate_report(bad, root=ROOT))
        bad = copy.deepcopy(report)
        bad["external_items"][0]["status"] = "PASS"
        self.assertTrue(ec.validate_report(bad, root=ROOT))
        bad = copy.deepcopy(report)
        bad["external_items"][0]["conformance_claim"] = True
        self.assertTrue(ec.validate_report(bad, root=ROOT))
        bad = copy.deepcopy(report)
        bad["external_items"][0]["status"] = "available-not-run"
        self.assertTrue(ec.validate_report(bad, root=ROOT))
        bad = copy.deepcopy(report)
        bad["external_items"].pop()
        self.assertTrue(ec.validate_report(bad, root=ROOT))
        bad = copy.deepcopy(report)
        bad["deferred_proxy_items"][0]["status"] = "external-blocked"
        self.assertTrue(ec.validate_report(bad, root=ROOT))
        bad = copy.deepcopy(report)
        bad["evidence_audit"]["default_contracts"]["smoke_vecadd_cycles"] = 1
        self.assertTrue(ec.validate_report(bad, root=ROOT))
        bad = copy.deepcopy(report)
        bad["evidence_audit"]["harness_markers"]["cts_no_conformance_claim"] = False
        self.assertTrue(ec.validate_report(bad, root=ROOT))
        bad = copy.deepcopy(report)
        bad["external_items"][0]["docs"] = ["docs/no-such-file.md"]
        self.assertTrue(ec.validate_report(bad, root=ROOT))
        bad = copy.deepcopy(report)
        bad["deferred_scope"].append(copy.deepcopy(bad["deferred_scope"][0]))
        self.assertTrue(ec.validate_report(bad, root=ROOT))

    def test_cli_writes_canonical_report_and_verifies_negative(self) -> None:
        tool = ROOT / "scripts" / "evidence_closure.py"
        env = os.environ.copy()
        for key in ("DEQP_VK_BIN", "AURORA_FPGA_SYNTH", "AURORA_FPGA_BOARD"):
            env.pop(key, None)
        out = self.tmp / "closure.json"
        proc = subprocess.run(
            [sys.executable, str(tool), "--out", str(out)],
            cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("EVIDENCE CLOSURE PASS", proc.stdout)
        self.assertIn("claims=false", proc.stdout)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(out.read_text(encoding="utf-8"),
                         ec.canonical_json(report))
        proc = subprocess.run(
            [sys.executable, str(tool), "--verify-report", str(out)],
            cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("EVIDENCE CLOSURE VERIFY PASS", proc.stdout)
        report["external_items"][0]["status"] = "PASS"
        out.write_text(json.dumps(report), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(tool), "--verify-report", str(out)],
            cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=60,
        )
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("EVIDENCE CLOSURE FAIL", proc.stdout)


if __name__ == "__main__":
    unittest.main()
