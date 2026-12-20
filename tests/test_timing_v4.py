#!/usr/bin/env python3
"""Deterministic unit checks for the v4 analytical breadth timing model.

These tests are pure Python: they need neither gem5 nor the Verilator RTL
simulator.  They recompute every modeled value from the raw recorded-RTL
observations in ``thirdparty/aurora-gem5/tests/timing_baseline_v4.json`` and
enforce the checked-in fit/held-out budgets.  The end-to-end report is::

    python3 thirdparty/aurora-gem5/tests/timing_v4.py
    python3 thirdparty/aurora-gem5/tests/fit_timing_v4.py

See docs/10-gem5.md §5.6 for the model assumptions and remaining gaps.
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

import fit_timing_v4  # noqa: E402
import timing_v4  # noqa: E402

BASELINE = os.path.join(TESTS, "timing_baseline_v4.json")


class TimingV4Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = timing_v4.load_baseline(BASELINE)
        cls.obs = cls.data["observations"]
        cls.params = cls.data["parameters"]


class TimingV4SchemaTest(TimingV4Base):
    def test_version_slices_and_evidence_present(self) -> None:
        self.assertEqual(self.data["model_version"], "g8timing-v4-breadth")
        self.assertIn("master 0f635fb", self.data["rtl_revision"])
        for key in ("l2_fabric", "mem_controller", "sector_fill",
                    "atomic_copy_traffic", "tmu_sampling", "rop",
                    "rf_banking"):
            self.assertIn(key, self.params)
            self.assertIn(key, self.obs)
        for entry in self.obs["l2_fabric"]["burst_pipe"]:
            self.assertIn("cycles", entry)

    def test_default_contracts_recorded(self) -> None:
        d = self.data["default_contracts"]
        self.assertEqual(d["smoke_vecadd_cycles"], 1018)
        self.assertEqual(d["smoke_saxpy_cycles"], 6138)
        self.assertEqual(d["smoke_shared_reduce_cycles"], 3066)
        self.assertEqual(d["g3_dual_mem_grid_cycles"], 297)
        self.assertEqual(d["g3_dual_mem_max_pending"], 2)
        self.assertEqual(d["l1d_unit_cycles"], 410)
        self.assertEqual(d["l1i_unit_cycles"], 306)
        self.assertEqual(d["l2_unit_cycles"], 1064)

    def test_parameters_are_reproducible(self) -> None:
        fitted = timing_v4.fit_parameters(self.obs)
        self.assertEqual(
            fit_timing_v4.compare_parameters(self.params, fitted), [])


class TimingV4L2FabricTest(TimingV4Base):
    def test_peak_outstanding_and_serial_port(self) -> None:
        p = self.params["l2_fabric"]
        self.assertEqual(
            [timing_v4.l2_peak_outstanding(s, True, p["pipe_depth"], 15, 16)
             for s in (1, 2, 4, 8, 16)],
            [4, 8, 15, 15, 15])
        self.assertEqual(
            [timing_v4.l2_peak_outstanding(s, False) for s in (1, 2, 4, 16)],
            [1, 1, 1, 1])
        self.assertEqual(timing_v4.l2_burst_waves(1, True), 4)
        self.assertEqual(timing_v4.l2_burst_waves(2, True), 2)
        self.assertEqual(timing_v4.l2_burst_waves(4, True), 1)

    def test_burst_and_scale_models_within_budgets(self) -> None:
        val = timing_v4.validate_l2(
            self.obs["l2_fabric"], self.params["l2_fabric"],
            self.obs["l2_fabric"]["fit_split"])
        b = self.data["budgets"]["l2_fabric"]
        self.assertTrue(val["peak_ok"])
        self.assertLessEqual(val["fit"]["mape_pct"], b["fit_mape_pct"])
        self.assertLessEqual(val["holdout"]["mape_pct"],
                             b["holdout_mape_pct"])
        self.assertLessEqual(abs(val["fit"]["worst_pct"]), b["worst_pct"])
        self.assertLessEqual(abs(val["holdout"]["worst_pct"]), b["worst_pct"])

    def test_row_first_never_worse_than_round_robin(self) -> None:
        for r in self.obs["l2_fabric"]["row_locality"]:
            s = int(r["slices"])
            qos = timing_v4.l2_row_cycles(s, "row_first",
                                          self.params["l2_fabric"])
            rr = timing_v4.l2_row_cycles(s, "round_robin",
                                         self.params["l2_fabric"])
            self.assertLess(qos, rr)
            self.assertLessEqual(r["row_first_cycles"],
                                 r["round_robin_cycles"])

    def test_banked_and_qos_structural_fixtures(self) -> None:
        f = self.obs["l2_fabric"]["structural_fixtures"]
        self.assertTrue(f["bank_parallel_ok"])
        self.assertTrue(f["bank_conflict_ok"])
        self.assertGreater(f["banked_parallel_cycles"], 0)
        self.assertEqual(f["banked_conflict_cycles"], 0)
        self.assertEqual(
            f["qos_row_hits_16slice_integrated"]
            + f["qos_row_misses_16slice_integrated"],
            f["qos_grants_16slice_integrated"])

    def test_invalid_geometry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            timing_v4.l2_peak_outstanding(0, True)
        with self.assertRaises(ValueError):
            timing_v4.l2_random_cycles(0, "serial", self.params["l2_fabric"])
        with self.assertRaises(ValueError):
            timing_v4.l2_random_cycles(2, "unknown",
                                       self.params["l2_fabric"])
        with self.assertRaises(ValueError):
            timing_v4.l2_row_cycles(2, "unknown", self.params["l2_fabric"])


class TimingV4MemControllerTest(TimingV4Base):
    def test_exact_contract_checks(self) -> None:
        p = self.params["mem_controller"]
        self.assertEqual(p["queue_depth"], 4)
        self.assertEqual(p["banks"], 4)
        self.assertEqual(p["lines_per_row"], 4)
        self.assertEqual(p["row_hit_cycles"], 2)
        self.assertEqual(p["row_miss_extra_cycles"], 4)
        self.assertEqual(p["refresh_interval_cycles"], 64)
        self.assertEqual(p["refresh_cycles"], 4)
        self.assertEqual(p["aging_threshold_cycles"], 8)
        self.assertEqual(p["line_bytes"], 64)
        self.assertEqual(timing_v4.memctl_capability(p), 0x40424441)
        self.assertEqual(timing_v4.memctl_latency(True, p), 4)
        self.assertEqual(timing_v4.memctl_latency(False, p), 8)
        val = timing_v4.validate_mem_controller(self.obs["mem_controller"], p)
        self.assertTrue(val["all_exact"])
        for row in val["rows"]:
            self.assertTrue(row["exact"], row)

    def test_full_rtl_active_cycles_formula(self) -> None:
        p = self.params["mem_controller"]
        self.assertEqual(timing_v4.memctl_active_cycles(16, 154, p), 1126)
        self.assertEqual(timing_v4.memctl_active_cycles(3, 5, p), 44)
        self.assertEqual(timing_v4.memctl_active_cycles(52, 56, p), 548)
        self.assertEqual(timing_v4.memctl_active_cycles(1, 8, p), 59)
        self.assertEqual(timing_v4.memctl_refresh_active_cycles(10, p), 40)
        mmio = self.obs["mem_controller"]["host_mmio"]
        self.assertTrue(mmio["line_mode_1_rejected"])
        self.assertTrue(mmio["line_mode_2_3_rejected"])
        self.assertTrue(mmio["reserved_bits_rejected"])


class TimingV4SectorFillTest(TimingV4Base):
    def test_accounting_identities(self) -> None:
        p = self.params["sector_fill"]
        l1 = self.obs["sector_fill"]["l1"]
        model = timing_v4.sector_fill_model({
            "fill_reqs": l1["fill_reqs"],
            "fill_sectors": l1["fill_sectors"],
            "installs": l1["installs"],
            "replays": l1["replays"],
            "partial_fills": l1["partial_fills"],
            "sectors_per_line": p["sectors_per_line"],
            "line_bytes": p["line_bytes"],
        })
        self.assertTrue(model["bounds_ok"])
        self.assertEqual(model["installs_plus_replays"], l1["fill_sectors"])
        self.assertEqual(model["external_line_requests"], l1["fill_reqs"])
        self.assertEqual(model["external_line_bytes"], l1["fill_reqs"] * 64)
        self.assertEqual(model["useful_sector_bytes"],
                         l1["fill_sectors"] * 32)
        self.assertAlmostEqual(model["mean_sectors_per_fill"], 22 / 18)
        self.assertAlmostEqual(model["partial_fill_fraction"], 14 / 18)
        self.assertAlmostEqual(model["replay_rate"], 2 / 18)
        val = timing_v4.validate_sector_fill(self.obs["sector_fill"], p)
        self.assertTrue(val["contract_ok"])
        self.assertFalse(p["opt_in_default"])
        self.assertEqual(self.obs["sector_fill"]["l2"]["cycles"], 1615)


class TimingV4AtomicCopyTest(TimingV4Base):
    def test_shared_atomic_cycles_exact(self) -> None:
        p = self.params["atomic_copy_traffic"]
        self.assertEqual(timing_v4.smem_request_cycles(False, p), 2)
        self.assertEqual(timing_v4.smem_request_cycles(True, p), 4)
        self.assertEqual(timing_v4.smem_total_cycles(168, 43, p), 508)
        self.assertEqual(168 + 43, 211)
        val = timing_v4.validate_atomic_copy(
            self.obs["atomic_copy_traffic"], p)
        self.assertTrue(val["shared_atomics"]["exact"])
        self.assertTrue(val["shared_atomics"]["requests_ok"])

    def test_copy_traffic_model_exact_for_copy_ring(self) -> None:
        p = self.params["atomic_copy_traffic"]
        val = timing_v4.validate_atomic_copy(
            self.obs["atomic_copy_traffic"], p)
        self.assertTrue(val["copy"]["exact"], val["copy"])
        model = val["copy"]["model"]
        self.assertEqual(model["commands"], 10)
        self.assertEqual(model["copied_bytes"], 0x384)
        self.assertEqual(model["filled_bytes"], 0x18C)
        self.assertEqual(model["reads"], 20)
        self.assertEqual(model["writes"], 29)
        self.assertEqual(model["chunks"], 29)

    def test_copy_chunk_rule_and_errors(self) -> None:
        zero = timing_v4.copy_operation_traffic(0x1000, 0x2000, 0, False)
        self.assertEqual((zero["reads"], zero["writes"]), (0, 0))
        # 0x104 bytes from offset 0x3c crosses source and destination lines.
        bound = timing_v4.copy_operation_traffic(
            0x8003C, 0x85004, 0x104, False)
        self.assertEqual((bound["reads"], bound["writes"]), (9, 9))
        overlap = timing_v4.copy_operation_traffic(
            0x1000, 0x1010, 0x40, False)
        self.assertTrue(overlap["backward"])
        with self.assertRaises(ValueError):
            timing_v4.copy_operation_traffic(0, 0, -1, False)
        with self.assertRaises(ValueError):
            timing_v4.copy_operation_traffic(0, 0, 65537, False)


class TimingV4TmuTest(TimingV4Base):
    def test_fit_and_holdout_budgets(self) -> None:
        obs = self.obs["tmu_sampling"]
        val = timing_v4.validate_tmu(obs, self.params["tmu_sampling"])
        b = self.data["budgets"]["tmu_sampling"]
        self.assertLessEqual(val["fit"]["mape_pct"], b["fit_mape_pct"])
        self.assertLessEqual(val["holdout"]["mape_pct"],
                             b["holdout_mape_pct"])
        self.assertLessEqual(abs(val["fit"]["worst_pct"]), b["worst_pct"])
        self.assertLessEqual(abs(val["holdout"]["worst_pct"]),
                             b["worst_pct"])
        fit_names = set(obs["fit_split"]["fit"])
        hold_names = set(obs["fit_split"]["holdout"])
        self.assertFalse(fit_names & hold_names)
        self.assertEqual(fit_names | hold_names,
                         {r["name"] for r in obs["runs"]})

    def test_tmu_formula_and_monotonicity(self) -> None:
        p = self.params["tmu_sampling"]
        a = timing_v4.tmu_cycles(1000, 6000, p)
        b = timing_v4.tmu_cycles(1100, 6000, p)
        c = timing_v4.tmu_cycles(1000, 7000, p)
        self.assertGreater(b, a)
        self.assertGreater(c, a)
        self.assertGreater(p["line_read_cycles"], 0)
        self.assertGreater(p["texel_fetch_cycles"], 0)


class TimingV4RopRfTest(TimingV4Base):
    def test_rop_invariants_and_heldout_clear(self) -> None:
        val = timing_v4.validate_rop(self.obs["rop"], self.params["rop"])
        self.assertTrue(val["direction_ok"])
        self.assertTrue(val["fallback_ok"])
        self.assertAlmostEqual(val["speedup_min"], 201 / 190, places=6)
        self.assertAlmostEqual(val["speedup_max"], 201 / 138, places=6)
        self.assertLessEqual(
            abs(val["clear_heldout"]["error_pct"]),
            self.data["budgets"]["rop"]["heldout_worst_pct"])
        self.assertEqual(val["default_bench"]["fragment_error_pct"], 0.0)
        self.assertEqual(val["default_bench"]["clear_error_pct"], 0.0)

    def test_rf_banking_calibration(self) -> None:
        val = timing_v4.validate_rf(self.obs["rf_banking"],
                                    self.params["rf_banking"])
        self.assertTrue(val["exact"])
        self.assertTrue(val["opt_cfg_ok"])
        self.assertTrue(val["default_cfg_ok"])
        self.assertTrue(val["counters_ok"])
        self.assertEqual(val["saved_cycles"], 120)
        self.assertAlmostEqual(val["speedup"], 1714 / 1594, places=6)
        self.assertEqual(
            timing_v4.rf_decode_cfg(0x122),
            {"banks": 2, "collector_entries": 2,
             "runtime_collector_enable": True})
        self.assertEqual(
            timing_v4.rf_decode_cfg(0x1),
            {"banks": 1, "collector_entries": 0,
             "runtime_collector_enable": False})


class TimingV4CliTest(TimingV4Base):
    def test_report_cli_passes_and_is_deterministic(self) -> None:
        out1 = io.StringIO()
        out2 = io.StringIO()
        with contextlib.redirect_stdout(out1):
            rc1 = timing_v4.main(["--baseline", BASELINE])
        with contextlib.redirect_stdout(out2):
            rc2 = timing_v4.main(["--baseline", BASELINE])
        self.assertEqual(rc1, 0, out1.getvalue())
        self.assertEqual(rc2, 0, out2.getvalue())
        self.assertEqual(out1.getvalue(), out2.getvalue())
        self.assertIn("PASS: g8timing-v4-breadth validation within budgets",
                      out1.getvalue())

    def test_fit_cli_reproduces_and_writes_parameters(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = fit_timing_v4.main(["--baseline", BASELINE])
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("PASS: every checked-in parameter matches", out.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "params-v4.json")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = fit_timing_v4.main(["--baseline", BASELINE,
                                         "--out", path])
            self.assertEqual(rc, 0)
            with open(path, encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(payload["model_version"], "g8timing-v4-breadth")
            self.assertEqual(
                fit_timing_v4.compare_parameters(payload["parameters"],
                                                 self.params), [])

    def test_compare_parameters_detects_drift(self) -> None:
        fitted = timing_v4.fit_parameters(self.obs)
        fitted["l2_fabric"]["burst_wave_cycles"] += 1.0
        mismatches = fit_timing_v4.compare_parameters(self.params, fitted)
        self.assertEqual(len(mismatches), 1)
        self.assertIn("burst_wave_cycles", mismatches[0])


if __name__ == "__main__":
    unittest.main()
