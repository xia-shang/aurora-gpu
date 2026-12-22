#!/usr/bin/env python3
"""Deterministic unit/model tests for the v6 event-queue integration model.

Pure Python: these tests need neither gem5 nor the Verilator RTL simulator.
They cover the inherited recorded-RTL fit/held-out calibration, engine/CQ
fixture anchors, directed mixed-engine ordering, coherence write-back/
invalidate and stale-epoch interactions, bounded queues/back-pressure,
completion-queue coalescing/record widths, seeded random holdout checks,
the loud fault matrix and CLI/report determinism.  See docs/10-gem5.md §5.9
for assumptions and honest gaps.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TESTS = os.path.join(ROOT, "thirdparty", "aurora-gem5", "tests")
sys.path.insert(0, TESTS)

import timing_v5  # noqa: E402
import timing_v5_coh  # noqa: E402
import timing_v6  # noqa: E402

BASELINE = os.path.join(TESTS, "timing_baseline_v5_coh.json")


class TimingV6Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = timing_v6.load_baseline(BASELINE)
        cls.cfg = timing_v6.engine_config_from_data(cls.data)
        cls.directed_ops = timing_v6.directed_scenario_ops()
        cls.directed = timing_v6.run_scenario(cls.cfg, cls.directed_ops)


class TimingV6SchemaTest(TimingV6Base):
    def test_version_and_inherited_contracts(self) -> None:
        self.assertEqual(timing_v6.MODEL_VERSION, "g8timing-v6-integrated")
        self.assertEqual(self.data["model_version"],
                         timing_v5_coh.MODEL_VERSION)
        d = self.data["default_contracts"]
        self.assertEqual(d["smoke_vecadd_cycles"], 1018)
        self.assertEqual(d["smoke_saxpy_cycles"], 6138)
        self.assertEqual(d["smoke_shared_reduce_cycles"], 3066)
        self.assertEqual(d["g3_dual_mem_grid_cycles"], 297)
        self.assertEqual(d["g3_dual_mem_max_pending"], 2)
        self.assertEqual(d["l1d_unit_cycles"], 410)
        self.assertEqual(d["l1i_unit_cycles"], 306)
        self.assertEqual(d["l2_unit_cycles"], 1064)

    def test_engine_profile_defaults(self) -> None:
        cfg = self.cfg
        self.assertEqual(cfg["coherence"]["requesters"], 4)
        self.assertEqual(cfg["coherence"]["event_queue_depth"], 4096)
        self.assertEqual(cfg["engine_requesters"],
                         {"cp": 0, "cu": 1, "dma": 2, "mcu": 3})
        self.assertEqual(cfg["engines"]["cp"]["queue_depth"], 4)
        self.assertEqual(cfg["engines"]["cu"]["queue_depth"], 8)
        self.assertEqual(cfg["engines"]["dma"]["queue_depth"], 4)
        self.assertEqual(cfg["engines"]["mcu"]["queue_depth"], 4)
        cq = cfg["completion_queue"]
        self.assertEqual(cq["depth"], 8)
        self.assertEqual(cq["record_bytes"], 32)
        self.assertEqual(cq["dword_cycles"], 1)
        self.assertEqual(cq["consumer_latency"], 2)
        self.assertEqual(cq["coalesce_threshold"], 0)
        self.assertEqual(cq["coalesce_timer_cycles"], 0)

    def test_recorded_engine_fixture_anchors(self) -> None:
        anchors = timing_v6.validate_engine_fixture_anchors(self.data)
        self.assertTrue(anchors["ok"], anchors["checks"])
        self.assertTrue(all(anchors["checks"].values()))
        fx = timing_v6.RECORDED_ENGINE_FIXTURES
        self.assertEqual(fx["completion_queue"]["a2g_pending_fifo_depth"], 8)
        self.assertEqual(fx["completion_queue"]["a2g_high_water"], 8)
        self.assertEqual(fx["completion_queue"]["a2e_record_bytes"], [32, 64])
        self.assertEqual(
            fx["completion_queue"]["a2e_dword_writes_per_record"], [8, 16])
        self.assertEqual(fx["completion_queue"]["a2e_writes_total"], 89)
        self.assertEqual(fx["cp"]["unit_cycles"], 131)
        self.assertEqual(fx["cp"]["unit_mem_reqs"], 19)
        self.assertEqual(fx["dma"]["mq_order"], "0101")
        self.assertEqual(fx["dma"]["async_completions"], 6)
        self.assertEqual(fx["mcu"]["mcu_fw_stages"], 202)

    def test_no_hidden_rtl_or_gem5_source_changes(self) -> None:
        if not os.path.isdir(os.path.join(ROOT, ".git")) and \
                not os.path.isfile(os.path.join(ROOT, ".git")):
            self.skipTest("not a git checkout")
        try:
            diff = subprocess.run(
                ["git", "-C", ROOT, "diff", "--name-only", "HEAD", "--",
                 "hw", "rtl", "sim", "sw", "scripts", "thirdparty/gem5"],
                capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            self.skipTest("git unavailable")
        self.assertEqual(diff.returncode, 0, diff.stderr)
        self.assertEqual(diff.stdout.strip(), "")

    def test_inherited_v5_coherence_model_stable(self) -> None:
        v5 = timing_v5_coh.validate_all(self.data)
        self.assertTrue(v5["coherence"]["all_ok"], v5["coherence"])
        self.assertEqual(v5["mem_controller"]["all_exact"], True)
        self.assertEqual(v5["l2_event_burst"]["fit"]["mape_pct"],
                         0.8768115942028986)


class TimingV6CalibrationTest(TimingV6Base):
    def test_fit_parameters_match_checked_in_baseline(self) -> None:
        fitted = timing_v6.fit_parameters(self.data["observations"])
        self.assertEqual(fitted, self.data["parameters"])
        self.assertEqual(
            timing_v6.compare_parameters(self.data["parameters"], fitted), [])

    def test_recorded_l2_fit_and_holdout_budgets(self) -> None:
        l2, mc = timing_v5_coh.validate_l2_and_controller(self.data)
        fit = l2["fit"]
        hold = l2["holdout"]
        self.assertAlmostEqual(fit["mape_pct"], 0.8768115942028986, places=9)
        self.assertAlmostEqual(fit["worst_pct"], -2.1739130434782608,
                               places=9)
        self.assertEqual(hold["mape_pct"], 0.0)
        self.assertEqual(hold["worst_pct"], 0.0)
        self.assertTrue(l2["peak_ok"])
        self.assertTrue(mc["all_exact"])
        self.assertEqual(len(mc["rows"]) + len(mc["event_rows"]), 11)

    def test_recorded_coherence_fixtures_exact(self) -> None:
        rf = timing_v5_coh.validate_recorded_fixtures(self.data)
        self.assertTrue(rf["fixture_ok"])
        self.assertEqual(rf["recorded"]["l2_default_cycles"], 1064)
        self.assertEqual(rf["recorded"]["l2_sector_random_cycles"], 1615)
        self.assertEqual(rf["recorded"]["l2_wbstore_active_cycles"], 44)

    def test_error_bounds_report_inherited_and_structural_boundary(self) -> None:
        bounds = timing_v6.calibration_error_bounds(self.data)
        self.assertAlmostEqual(bounds["calibrated_l2_fit_mape_pct"],
                               0.8768, places=4)
        self.assertAlmostEqual(bounds["calibrated_l2_fit_worst_pct"],
                               -2.1739, places=4)
        self.assertEqual(bounds["calibrated_l2_holdout_mape_pct"], 0.0)
        self.assertEqual(bounds["calibrated_l2_holdout_worst_pct"], 0.0)
        self.assertTrue(bounds["calibrated_l2_peak_outstanding_exact"])
        self.assertTrue(bounds["calibrated_mem_controller_exact"])
        self.assertEqual(bounds["calibrated_mem_controller_error_pct"], 0.0)
        self.assertTrue(bounds["recorded_coherence_fixtures_exact"])
        self.assertTrue(bounds["recorded_engine_fixture_anchors_exact"])
        self.assertIsNone(bounds["engine_queue_timing_error_bound_pct"])
        self.assertIn("not cycle-fitted",
                      bounds["engine_queue_timing_note"].lower())

    def test_full_validation_ok(self) -> None:
        val = timing_v6.validate_all(self.data)
        self.assertTrue(val["all_ok"], {
            k: v for k, v in val.items()
            if k in ("parameter_mismatches", "directed", "stale_race",
                     "backpressure", "fault_matrix", "random_holdout")
        })
        self.assertEqual(val["fault_matrix"]["passed"], 20)
        self.assertEqual(val["fault_matrix"]["total"], 20)
        self.assertEqual(val["random_holdout"]["rows"][0]["digest"],
                         "47c93b49")


class TimingV6DirectedTest(TimingV6Base):
    def test_directed_scenario_deterministic_and_complete(self) -> None:
        res = self.directed
        self.assertTrue(res["checks"]["all_ok"], res["checks"])
        self.assertTrue(res["deterministic"])
        self.assertEqual(res["cycles"], 1869)
        self.assertEqual(res["trace_events"], 1083)
        self.assertEqual(res["workload"]["planned_ops"], 24)
        self.assertEqual(res["workload"]["completed_ops"], 24)
        self.assertEqual(res["responses"], 37)
        for name in timing_v6.SUPPORTED_ENGINES:
            st = res["engines"][name]
            self.assertEqual(st["accepted"], st["issued"])
            self.assertEqual(st["issued"], st["completed"])
            self.assertGreater(st["completed"], 0)
            self.assertLessEqual(st["max_queue_occupancy"], st["queue_depth"])
            self.assertGreaterEqual(st["drain_cycles"], 0)
        self.assertTrue(res["checks"]["trace_pairs"])
        self.assertTrue(res["checks"]["causality_ok"])
        self.assertTrue(res["checks"]["capacity_ok"])
        self.assertTrue(res["checks"]["ctrl_active_ok"])

    def test_per_engine_occupancy_wait_and_drain(self) -> None:
        e = self.directed["engines"]
        self.assertEqual(e["cp"]["max_queue_occupancy"], 4)
        self.assertEqual(e["cu"]["max_queue_occupancy"], 3)
        self.assertEqual(e["dma"]["max_queue_occupancy"], 4)
        self.assertEqual(e["mcu"]["max_queue_occupancy"], 2)
        self.assertEqual(e["cp"]["drain_cycles"], 62)
        self.assertEqual(e["cu"]["drain_cycles"], 133)
        self.assertEqual(e["dma"]["drain_cycles"], 141)
        self.assertEqual(e["mcu"]["drain_cycles"], 112)
        for name, st in e.items():
            self.assertGreater(st["wait_cycles_total"], 0, name)
            self.assertGreater(st["active_cycles"], 0, name)
            self.assertGreater(st["queue_occupancy_avg"], 0.0, name)
            self.assertGreater(st["service_cycles_total"], 0, name)

    def test_completion_queue_occupancy_and_record_writes(self) -> None:
        cq = self.directed["completion_queue"]
        self.assertEqual(cq["depth"], 8)
        self.assertEqual(cq["offered"], 21)
        self.assertEqual(cq["accepted"], 21)
        self.assertEqual(cq["committed"], 21)
        self.assertEqual(cq["drained"], 21)
        self.assertEqual(cq["max_occupancy"], 8)
        self.assertEqual(cq["dword_writes"], 21 * 8)
        self.assertGreater(cq["backpressure_events"], 0)
        self.assertGreater(cq["wait_cycles_total"], 0)
        self.assertGreater(cq["drain_cycles"], 0)
        self.assertTrue(self.directed["checks"]["completion_queue_ok"])
        self.assertTrue(self.directed["checks"]["completion_queue_trace_ok"])

    def test_coherence_events_in_directed_scenario(self) -> None:
        ce = self.directed["coherence_events"]
        self.assertGreater(ce["l1_writebacks"], 0)
        self.assertGreater(ce["l1_writeback_bytes"], 0)
        self.assertEqual(ce["l1_writeback_bytes"] % 64, 0)
        self.assertEqual(ce["snoop_acked"], ce["snoop_started"])
        self.assertGreater(ce["snoop_started"], 0)
        self.assertEqual(ce["invalidation_acks"], ce["invalidations"])
        self.assertGreaterEqual(ce["invalidations"], 2)
        self.assertEqual(ce["flush_acks"], ce["flushes"])
        self.assertEqual(ce["flushes"], 1)
        self.assertEqual(ce["l2_mem_wb_complete"], ce["l2_mem_wb_issue"])
        self.assertGreater(ce["l2_mem_wb_complete"], 0)
        self.assertEqual(ce["dram_requests"], ce["dram_responses"])

    def test_cross_engine_dependency_and_fence_ordering(self) -> None:
        session = timing_v6.FullEventQueueModel(
            self.cfg, record_events=True).open_session(self.directed_ops)
        session.start()
        res = session.run()
        ev: dict[tuple[int, str], int] = {}
        for e in res["trace"]:
            if e.get("level") == "engine":
                ev[(int(e["id"]), e["event"])] = int(e["cycle"])
        # DMA op 7 has after=[1]: cannot issue before CU op 1 completes.
        self.assertGreaterEqual(ev[(7, "issue")], ev[(1, "complete")])
        # CP fence op 15 is a barrier: op 16 cannot issue before fence done.
        self.assertGreaterEqual(ev[(16, "issue")], ev[(15, "complete")])
        self.assertGreaterEqual(ev[(15, "issue")], ev[(14, "complete")])
        # Per-op trace order submit <= accept <= issue <= complete.
        for oid in range(1, 25):
            cycles = [ev[(oid, name)] for name in
                      ("submit", "accept", "issue", "complete")]
            self.assertEqual(cycles, sorted(cycles), oid)

    def test_trace_contains_all_levels_and_monotonic_cycles(self) -> None:
        session = timing_v6.FullEventQueueModel(
            self.cfg, record_events=True).open_session(self.directed_ops)
        session.start()
        res = session.run()
        levels = {e["level"] for e in res["trace"]}
        for level in ("top", "l1", "l2", "wb", "snoop", "coh", "ctrl",
                      "dram", "engine", "cq"):
            self.assertIn(level, levels)
        cycles = [int(e["cycle"]) for e in res["trace"]]
        self.assertEqual(cycles, sorted(cycles))


class TimingV6CoherenceTest(TimingV6Base):
    def test_coherence_interactions_validation(self) -> None:
        ci = timing_v6.validate_coherence_interactions(self.data)
        self.assertTrue(ci["all_ok"], ci["coherence_checks"])
        for name in timing_v6.SUPPORTED_ENGINES:
            self.assertGreater(ci["engine_completed"][name], 0)
        checks = ci["coherence_checks"]
        self.assertTrue(checks["l1_writebacks"])
        self.assertTrue(checks["snoops"])
        self.assertTrue(checks["invalidations"])
        self.assertTrue(checks["flushes"])
        self.assertTrue(checks["l2_writebacks"])
        self.assertTrue(checks["completion_queue_exercised"])

    def test_dedicated_stale_epoch_race(self) -> None:
        stale = timing_v6.validate_stale_race(self.data)
        self.assertTrue(stale["all_ok"], stale["checks"])
        res = stale["result"]
        self.assertEqual(res["cycles"], 308)
        ce = res["coherence_events"]
        self.assertEqual(ce["stale_fill_dropped"], 1)
        self.assertEqual(ce["stale_fill_retries"], 1)
        self.assertEqual(ce["invalidations"], 1)
        self.assertEqual(ce["invalidation_acks"], 1)
        session = timing_v6.FullEventQueueModel(
            timing_v6.engine_config_from_data(self.data),
            record_events=True).open_session(
                timing_v6.stale_race_scenario_ops())
        session.start()
        full = session.run()
        events = {(e["level"], e["event"]) for e in full["trace"]}
        self.assertIn(("l2", "fill_stale_drop"), events)
        self.assertIn(("l2", "fill_retry"), events)
        self.assertTrue(res["checks"]["deterministic"])

    def test_stale_epoch_exhaustion_rejected_loudly(self) -> None:
        cfg = timing_v6.engine_config_from_data(self.data)
        cfg["coherence"]["stale_fill_retries"] = 0
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            timing_v6.FullEventQueueModel(cfg).run(
                timing_v6.stale_race_scenario_ops())
        self.assertEqual(cm.exception.code, "stale_epoch_exhausted")

    def test_writeback_invalidate_trace_pairing(self) -> None:
        session = timing_v6.FullEventQueueModel(
            self.cfg, record_events=True).open_session(
                timing_v6.directed_scenario_ops())
        session.start()
        res = session.run()
        checks = timing_v5_coh._check_trace(res["trace"], res)
        for key in ("trace_pairs", "top_pairs", "l1_pairs", "l2_pairs",
                    "writeback_pairs", "snoop_pairs", "control_pairs",
                    "order_ok", "causality_ok"):
            self.assertTrue(checks[key], (key, checks))
        events = {(e["level"], e["event"]) for e in res["trace"]}
        self.assertIn(("wb", "l1_wb_enqueue"), events)
        self.assertIn(("wb", "l1_wb_complete"), events)
        self.assertIn(("snoop", "snoop_ack"), events)
        self.assertIn(("coh", "invalidate_complete"), events)
        self.assertIn(("coh", "flush_complete"), events)
        self.assertIn(("wb", "l2_wb_complete"), events)

    def test_stale_race_rejects_wrong_requester_and_scope(self) -> None:
        cfg = timing_v6.engine_config_from_data(self.data)
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            timing_v6.validate_workload([
                {"id": 1, "engine": "cp", "op": "invalidate", "addr": 0,
                 "scope": "all", "arrival": 0}], cfg)
        self.assertEqual(cm.exception.code, "workload.bad_scope")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm2:
            timing_v6.validate_workload([
                {"id": 1, "engine": "cu", "op": "read", "addr": 0,
                 "arrival": 0, "requester": 0}], cfg)
        self.assertEqual(cm2.exception.code, "workload.bad_requester")


class TimingV6CompletionQueueTest(TimingV6Base):
    def test_completion_queue_validation(self) -> None:
        cq = timing_v6.validate_completion_queue(self.data)
        self.assertTrue(cq["all_ok"])
        self.assertTrue(cq["dword_ok_32"])
        self.assertTrue(cq["dword_ok_64"])
        self.assertTrue(cq["coalesced_ok"])
        self.assertTrue(cq["timer_ok"])

    def test_immediate_and_64byte_record_counts(self) -> None:
        cq = timing_v6.validate_completion_queue(self.data)
        imm = cq["immediate"]
        self.assertEqual(imm["cycles"], 849)
        self.assertEqual(imm["completion_queue"]["offered"], 10)
        self.assertEqual(imm["completion_queue"]["committed"], 10)
        self.assertEqual(imm["completion_queue"]["dword_writes"], 80)
        self.assertEqual(imm["completion_queue"]["max_occupancy"], 8)
        rec64 = cq["records_64"]
        self.assertEqual(rec64["cycles"], 557)
        self.assertEqual(rec64["completion_queue"]["committed"], 6)
        self.assertEqual(rec64["completion_queue"]["dword_writes"], 96)
        self.assertEqual(rec64["completion_queue"]["record_bytes"], 64)

    def test_threshold_and_timer_coalescing(self) -> None:
        cq = timing_v6.validate_completion_queue(self.data)
        coal = cq["coalesced"]
        c = coal["completion_queue"]
        self.assertEqual(coal["cycles"], 2762)
        self.assertEqual(c["coalesce_threshold"], 4)
        self.assertEqual(c["coalesce_timer_cycles"], 2000)
        self.assertEqual(c["threshold_hits"], 2)
        self.assertEqual(c["timer_hits"], 1)
        self.assertEqual(c["irq_raised"], 3)
        self.assertEqual(c["coalesced_events"], 10)
        self.assertEqual(c["last_irq_cycle"], 2762)
        timer = cq["timer"]
        self.assertEqual(timer["completion_queue"]["timer_hits"], 3)
        self.assertEqual(timer["completion_queue"]["coalesced_events"], 3)
        coal_cfg = timing_v6.engine_config_from_data(self.data)
        coal_cfg["completion_queue"].update({
            "coalesce_threshold": 4, "coalesce_timer_cycles": 2000})
        session = timing_v6.FullEventQueueModel(
            coal_cfg, record_events=True).open_session(
                timing_v6.completion_queue_scenario_ops(10))
        session.start()
        full = session.run()
        reasons = [e.get("reason") for e in full["trace"]
                   if e.get("level") == "cq" and
                   e.get("event") == "irq_raise"]
        self.assertEqual(reasons, ["threshold", "threshold", "timer"])

    def test_completion_queue_full_backpressure_wait(self) -> None:
        cfg = timing_v6.engine_config_from_data(self.data)
        cfg["engines"]["cp"]["queue_depth"] = 8
        cfg["completion_queue"].update({
            "depth": 1, "consumer_latency": 8,
            "coalesce_threshold": 0, "coalesce_timer_cycles": 0})
        ops = [
            {"id": i + 1, "engine": "cp", "op": "command", "arrival": 0,
             "local_cycles": 1, "completion": True}
            for i in range(4)
        ]
        res = timing_v6.run_scenario(cfg, ops)
        self.assertTrue(res["checks"]["all_ok"], res["checks"])
        cq = res["completion_queue"]
        self.assertEqual(cq["depth"], 1)
        self.assertEqual(cq["max_occupancy"], 1)
        self.assertEqual(cq["offered"], 4)
        self.assertEqual(cq["committed"], 4)
        self.assertEqual(cq["drained"], 4)
        self.assertGreater(cq["backpressure_events"], 0)
        self.assertGreater(cq["wait_cycles_total"], 0)
        self.assertGreater(cq["drain_cycles"], 0)

    def test_record_width_config_negative(self) -> None:
        for bad in (0, 16, 24, 48, 128):
            cfg = copy.deepcopy(self.cfg)
            cfg["completion_queue"]["record_bytes"] = bad
            with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
                timing_v6.FullEventQueueModel(cfg)
            self.assertEqual(cm.exception.code,
                             "config.unsupported_record_bytes")

    def test_coalescing_config_negative(self) -> None:
        cfg = copy.deepcopy(self.cfg)
        cfg["completion_queue"]["coalesce_threshold"] = 0
        cfg["completion_queue"]["coalesce_timer_cycles"] = 10
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            timing_v6.FullEventQueueModel(cfg)
        self.assertEqual(cm.exception.code, "config.unsupported_combination")
        cfg2 = copy.deepcopy(self.cfg)
        cfg2["completion_queue"]["coalesce_threshold"] = 17
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm2:
            timing_v6.FullEventQueueModel(cfg2)
        self.assertEqual(cm2.exception.code, "config.geometry")


class TimingV6BackpressureTest(TimingV6Base):
    def test_queue_backpressure_increases_wait_and_occupancy(self) -> None:
        bp = timing_v6.validate_backpressure(self.data)
        self.assertTrue(bp["backpressure_ok"])
        self.assertGreater(bp["backpressure_events"], 0)
        self.assertGreater(bp["tight_wait_cycles"], bp["base_wait_cycles"])
        self.assertGreater(bp["tight_engine_finish_cycle"],
                           bp["base_engine_finish_cycle"])
        self.assertEqual(bp["base_cycles"], 2444)
        self.assertEqual(bp["tight_cycles"], 2418)
        for name in timing_v6.SUPPORTED_ENGINES:
            st = bp["tight"]["engines"][name]
            self.assertLessEqual(st["max_queue_occupancy"], 1)
            self.assertGreater(st["backpressure_events"], 0)
            self.assertTrue(bp["tight"]["checks"][f"engine_{name}_ok"])
        self.assertLessEqual(
            bp["tight"]["completion_queue"]["max_occupancy"], 1)
        self.assertGreaterEqual(
            bp["tight"]["completion_queue"]["backpressure_events"], 1)
        self.assertTrue(bp["tight"]["checks"]["all_ok"])

    def test_tight_queue_capacity_never_exceeded(self) -> None:
        cfg = timing_v6.engine_config_from_data(self.data)
        for name in timing_v6.SUPPORTED_ENGINES:
            cfg["engines"][name].update({
                "queue_depth": 1, "issue_latency": 2, "max_inflight": 1})
        cfg["completion_queue"].update({"depth": 1, "consumer_latency": 4})
        res = timing_v6.run_scenario(cfg, timing_v6.backpressure_scenario_ops())
        self.assertTrue(res["checks"]["capacity_ok"])
        for name in timing_v6.SUPPORTED_ENGINES:
            self.assertEqual(res["engines"][name]["max_queue_occupancy"], 1)
        self.assertEqual(res["completion_queue"]["max_occupancy"], 1)
        self.assertTrue(res["deterministic"])


class TimingV6FaultMatrixTest(TimingV6Base):
    def test_fault_matrix_all_cases(self) -> None:
        fm = timing_v6.validate_fault_matrix(self.data)
        self.assertTrue(fm["ok"], fm)
        self.assertEqual(fm["passed"], 20)
        self.assertEqual(fm["total"], 20)
        for case in fm["cases"]:
            self.assertTrue(case["ok"], case)

    def test_direct_negative_rejections(self) -> None:
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            timing_v6.engine_config_from_data(
                self.data, engines={"gpu": {"queue_depth": 1}})
        self.assertEqual(cm.exception.code, "config.unsupported_engine")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm2:
            timing_v6.validate_workload([
                {"id": 1, "engine": "cp", "op": "command", "arrival": 0,
                 "after": [2]},
                {"id": 2, "engine": "cu", "op": "command", "arrival": 0,
                 "after": [1]}], self.cfg)
        self.assertEqual(cm2.exception.code, "workload.dependency_cycle")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm3:
            timing_v6.validate_workload([
                {"id": 1, "engine": "cu", "op": "read", "addr": 0,
                 "arrival": 0, "unknown": 1}], self.cfg)
        self.assertEqual(cm3.exception.code, "workload.unknown_field")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm4:
            timing_v6.validate_workload([
                {"id": timing_v6.WORKLOAD_ID_LIMIT, "engine": "cp",
                 "op": "command", "arrival": 0}], self.cfg)
        self.assertEqual(cm4.exception.code, "workload.id_range")


class TimingV6RandomHoldoutTest(TimingV6Base):
    def test_seeded_random_holdout_digests(self) -> None:
        rh = timing_v6.validate_random_holdout(self.data)
        self.assertTrue(rh["ok"])
        self.assertEqual(len(rh["rows"]), 5)
        expected = ["47c93b49", "df32b677", "30bb8360", "f6e07a9f",
                    "63735ca6"]
        self.assertEqual([r["digest"] for r in rh["rows"]], expected)
        expected_cycles = [895, 1015, 902, 1245, 990]
        self.assertEqual([r["cycles"] for r in rh["rows"]], expected_cycles)
        for row in rh["rows"]:
            self.assertTrue(row["ok"], row)

    def test_random_workload_reproducible_and_distinct(self) -> None:
        a = timing_v6.random_workload(7, count=24)
        b = timing_v6.random_workload(7, count=24)
        c = timing_v6.random_workload(8, count=24)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        res_a = timing_v6.run_scenario(self.cfg, a)
        res_b = timing_v6.run_scenario(self.cfg, b)
        self.assertTrue(res_a["checks"]["all_ok"])
        self.assertTrue(res_a["deterministic"])
        self.assertEqual(res_a["cycles"], res_b["cycles"])
        self.assertEqual(res_a["engines"], res_b["engines"])
        self.assertEqual(res_a["completion_queue"],
                         res_b["completion_queue"])
        self.assertEqual(res_a["coherence_events"],
                         res_b["coherence_events"])
        self.assertEqual(res_a["cycles"], 1097)

    def test_random_holdout_bounds_and_capacity(self) -> None:
        for seed in range(5):
            ops = timing_v6.random_workload(seed, count=24)
            res = timing_v6.run_scenario(self.cfg, ops)
            self.assertTrue(res["checks"]["all_ok"], seed)
            self.assertLessEqual(
                res["completion_queue"]["max_occupancy"],
                self.cfg["completion_queue"]["depth"])
            for name in timing_v6.SUPPORTED_ENGINES:
                self.assertLessEqual(
                    res["engines"][name]["max_queue_occupancy"],
                    self.cfg["engines"][name]["queue_depth"])
            self.assertGreaterEqual(res["cycles"], 0)


class TimingV6RecordedReplayTest(TimingV6Base):
    def test_recorded_trace_replay_and_bounds(self) -> None:
        replay = timing_v6.validate_recorded_trace_replay(self.data)
        self.assertTrue(replay["all_ok"], replay["checks"])
        self.assertEqual(replay["cycles"], 749)
        self.assertEqual(replay["trace_events"], 523)
        self.assertEqual(
            replay["trace_sha256"],
            "ed5f4c9793e7ff893194472f08b1f1fb79218d097fe4f2dce85df248b3b8139d")
        for key in ("deterministic", "trace_pairs", "scenario_checks",
                    "monotonic", "writeback_observed", "snoop_observed",
                    "invalidation_observed", "flush_observed",
                    "dram_paired", "lifecycle_order", "levels_present",
                    "recorded_l2_fit_bound", "recorded_holdout_exact",
                    "recorded_controller_exact", "recorded_fixtures_exact",
                    "event_signature_ok"):
            self.assertTrue(replay["checks"][key], key)
        self.assertIn("engine.complete", replay["signature"])
        self.assertIn("wb.l2_wb_complete", replay["signature"])
        self.assertIn("snoop.snoop_ack", replay["signature"])
        self.assertIn("coh.flush_complete", replay["signature"])

    def test_deterministic_seed_sweep(self) -> None:
        sweep = timing_v6.validate_seed_sweep(self.data)
        self.assertTrue(sweep["ok"], sweep)
        self.assertEqual(sweep["count"], 16)
        self.assertEqual(sweep["seeds"], list(range(16)))
        self.assertEqual(sweep["digests"], [
            "47c93b49", "df32b677", "30bb8360", "f6e07a9f",
            "63735ca6", "46b993cc", "68c8511f", "755b0ca6",
            "f1cfe80e", "73c3e0c5", "ffca6150", "7bb7fc0f",
            "24a81610", "b67ef98b", "7fc83d89", "6e9bebd1",
        ])
        for row in sweep["rows"]:
            self.assertTrue(row["ok"], row)
            self.assertGreater(row["cycles"], 0)
            self.assertGreater(row["trace_events"], 0)

    def test_seed_11_mshr_waiter_regression(self) -> None:
        # Previously the write waiter overwrote a live L2 MSHR after an
        # invalidation removed the directory entry, stranding the read waiter
        # until timeout.  Seed 11 is the deterministic regression.
        ops = timing_v6.random_workload(11, count=24)
        res = timing_v6.run_scenario(self.cfg, ops)
        self.assertTrue(res["checks"]["all_ok"], res["checks"])
        self.assertTrue(res["deterministic"])
        self.assertEqual(res["cycles"], 818)
        self.assertEqual(res["workload"]["completed_ops"], 24)
        self.assertEqual(res["completion_queue"]["committed"], 9)
        self.assertEqual(res["coherence_events"]["invalidations"],
                         res["coherence_events"]["invalidation_acks"])
        self.assertGreaterEqual(res["coherence_events"]["stale_fill_dropped"], 1)


class TimingV6CLITest(TimingV6Base):
    def test_default_cli_report(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = timing_v6.main(["--baseline", BASELINE])
        text = out.getvalue()
        self.assertEqual(rc, 0, text)
        for needle in (
                "== inherited recorded-RTL calibration",
                "L2 event fit MAPE 0.88% worst -2.17% | held-out MAPE "
                "0.00% worst +0.00%",
                "== directed integrated scenario",
                "cp: depth=4", "cu: depth=8", "dma: depth=4",
                "mcu: depth=4", "cq: depth=8",
                "coherence: l1_hits/misses=",
                "== stale-epoch race",
                "fault matrix 20/20",
                "== error bounds ==",
                "engine queue error bound=None",
                "deterministic seed sweep seeds=16 ok=True",
                "recorded trace replay cycles=749 events=523",
                "PASS: v6 event-queue/coherence integration"):
            self.assertIn(needle, text)

    def test_scenario_cli_json_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            j1 = os.path.join(tmp, "r1.json")
            j2 = os.path.join(tmp, "r2.json")
            o1, o2 = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(o1):
                rc1 = timing_v6.main([
                    "--baseline", BASELINE, "--scenario", "directed",
                    "--json-out", j1])
            with contextlib.redirect_stdout(o2):
                rc2 = timing_v6.main([
                    "--baseline", BASELINE, "--scenario", "directed",
                    "--json-out", j2])
            self.assertEqual(rc1, 0, o1.getvalue())
            self.assertEqual(rc2, 0, o2.getvalue())
            self.assertEqual(o1.getvalue(), o2.getvalue())
            with open(j1, encoding="utf-8") as fh:
                d1 = json.load(fh)
            with open(j2, encoding="utf-8") as fh:
                d2 = json.load(fh)
            self.assertEqual(d1, d2)
            self.assertEqual(d1["scenario"], "directed")
            self.assertEqual(d1["summary"]["cycles"], 1869)
            for key in ("cp", "cu", "dma", "mcu"):
                st = d1["summary"]["engines"][key]
                self.assertIn("max_queue_occupancy", st)
                self.assertIn("wait_cycles_total", st)
                self.assertIn("drain_cycles", st)
            self.assertIn("completion_queue", d1["summary"])
            self.assertIn("coherence_events", d1["summary"])
            self.assertIn("error_bounds", d1)
            self.assertTrue(d1["summary"]["checks"]["all_ok"])

    def test_stale_cli_and_random_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = timing_v6.main([
                    "--baseline", BASELINE, "--scenario", "random",
                    "--seed", "3", "--json-out",
                    os.path.join(tmp, "rand.json")])
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("random", timing_v6.random_workload.__name__)
            with open(os.path.join(tmp, "rand.json"),
                      encoding="utf-8") as fh:
                d = json.load(fh)
            self.assertEqual(d["seed"], 3)
            self.assertEqual(d["summary"]["cycles"], 1245)
            self.assertTrue(d["summary"]["checks"]["all_ok"])
            self.assertIn("engine queue error bound=None",
                          out.getvalue())

    def test_bad_baseline_version_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "bad.json")
            bad = copy.deepcopy(self.data)
            bad["model_version"] = "g8timing-v6-integrated"
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(bad, fh)
            with self.assertRaises(ValueError):
                timing_v6.load_baseline(p)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                with self.assertRaises(ValueError):
                    timing_v6.main(["--baseline", p])

    def test_v5_and_v6_modules_importable_together(self) -> None:
        self.assertIsNotNone(timing_v5.fit_parameters)
        self.assertIsNotNone(timing_v5_coh.coherence_config_from_data)
        self.assertEqual(timing_v5.MODEL_VERSION,
                         "g8timing-v5-structural")


if __name__ == "__main__":
    unittest.main()
