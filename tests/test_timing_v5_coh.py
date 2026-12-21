#!/usr/bin/env python3
"""Deterministic unit/model tests for the v5 coherence/write-back model.

Pure Python: these tests need neither gem5 nor the Verilator RTL simulator.
They cover the inherited recorded fit/held-out L2 budgets and controller
contract, recorded coherence fixtures, bounded queue ordering/back-pressure,
stale-epoch handling, the loud fault matrix, the event-queue driver API and
deterministic traces.  See docs/10-gem5.md §5.8 for assumptions and gaps.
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

BASELINE = os.path.join(TESTS, "timing_baseline_v5_coh.json")
BASELINE_V5 = os.path.join(TESTS, "timing_baseline_v5.json")


def scenario_config(data: dict, **overrides) -> dict:
    cfg = timing_v5_coh.coherence_config_from_data(data)
    for key, value in overrides.items():
        if key in ("l1", "l2", "mem_controller", "dram", "coherence"):
            cfg[key].update(value)
        else:
            cfg["coherence"][key] = value
    return cfg


class TimingV5CohBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = timing_v5_coh.load_baseline(BASELINE)
        cls.obs = cls.data["observations"]
        cls.params = cls.data["parameters"]
        cls.cfg = timing_v5_coh.coherence_config_from_data(cls.data)


class TimingV5CohSchemaTest(TimingV5CohBase):
    def test_version_evidence_and_default_contracts(self) -> None:
        self.assertEqual(self.data["model_version"],
                         "g8timing-v5-coherence")
        self.assertIn("master 0f635fb", self.data["rtl_revision"])
        self.assertIn("no fresh gem5", self.data["rtl_revision"].lower())
        self.assertIn("synthetic", self.data["method"].lower())
        self.assertIn("not wired into gem5",
                      self.data["method"].lower())
        for key in ("l2_event_burst", "mem_controller",
                    "hierarchy_contract", "coherence_contract",
                    "recorded_coherence_fixtures"):
            self.assertIn(key, self.obs)
        d = self.data["default_contracts"]
        self.assertEqual(d["smoke_vecadd_cycles"], 1018)
        self.assertEqual(d["smoke_saxpy_cycles"], 6138)
        self.assertEqual(d["smoke_shared_reduce_cycles"], 3066)
        self.assertEqual(d["g3_dual_mem_grid_cycles"], 297)
        self.assertEqual(d["g3_dual_mem_max_pending"], 2)
        self.assertEqual(d["l1d_unit_cycles"], 410)
        self.assertEqual(d["l1i_unit_cycles"], 306)
        self.assertEqual(d["l2_unit_cycles"], 1064)
        coh = self.obs["coherence_contract"]
        self.assertEqual(coh["protocol"], "write-back")
        self.assertEqual(coh["eviction"], "lru")
        self.assertEqual(coh["requesters"], 2)
        self.assertIn("not rtl measurements",
                      coh["source"].lower())

    def test_recorded_fixtures_match_checked_in_v5(self) -> None:
        with open(BASELINE_V5, encoding="utf-8") as fh:
            v5 = json.load(fh)
        self.assertEqual(self.obs["l2_event_burst"],
                         v5["observations"]["l2_event_burst"])
        self.assertEqual(self.obs["mem_controller"],
                         v5["observations"]["mem_controller"])
        self.assertEqual(self.obs["hierarchy_contract"],
                         v5["observations"]["hierarchy_contract"])
        self.assertEqual(self.params, v5["parameters"])
        rf = self.obs["recorded_coherence_fixtures"]
        self.assertEqual(rf["l2_default_cycles"], 1064)
        self.assertEqual(rf["l2_sector_random_cycles"], 1615)
        self.assertEqual(rf["l2_sector_random_rounds"], 60)
        self.assertEqual(len(rf["l2_random_serial"]), 4)
        self.assertEqual(len(rf["l2_random_pipe"]), 5)
        wb = [r for r in self.obs["mem_controller"]["full_rtl"]
              if r["name"] == "l2_wbstore"]
        self.assertEqual(len(wb), 1)
        self.assertEqual(wb[0]["write_grants"],
                         rf["l2_wbstore_write_grants"])
        self.assertEqual(wb[0]["active_cycles"],
                         rf["l2_wbstore_active_cycles"])

    def test_no_hidden_rtl_source_changes(self) -> None:
        # The model must stay offline and must not modify RTL/sim/compiler
        # sources.  Check the worktree when git metadata is available.
        if not os.path.isdir(os.path.join(ROOT, ".git")) and \
                not os.path.isfile(os.path.join(ROOT, ".git")):
            self.skipTest("not a git checkout")
        try:
            head = subprocess.run(
                ["git", "-C", ROOT, "status", "--porcelain", "--",
                 "hw", "rtl", "sim", "sw"],
                capture_output=True, text=True, timeout=20)
            diff = subprocess.run(
                ["git", "-C", ROOT, "diff", "--name-only", "HEAD", "--",
                 "hw", "rtl", "sim", "sw"],
                capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            self.skipTest("git unavailable")
        if head.returncode != 0 or diff.returncode != 0:
            self.skipTest("git metadata unavailable")
        self.assertEqual(diff.stdout.strip(), "",
                         "hidden RTL/sim/compiler source change detected")
        # Untracked changes in those directories are also forbidden.
        for line in head.stdout.splitlines():
            path = line[3:]
            self.assertFalse(
                path.startswith(("hw/", "rtl/", "sim/", "sw/")),
                f"unexpected RTL/sim/compiler worktree change: {line}")
        with open(timing_v5_coh.__file__, encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("subprocess", src)
        self.assertNotIn("verilator", src.lower().replace(
            "no fresh gem5/verilator build", ""))
        self.assertIn("not wired into gem5", src.lower())


class TimingV5CohFitTest(TimingV5CohBase):
    def test_inherited_fit_and_holdout_budgets(self) -> None:
        l2, mc = timing_v5_coh.validate_l2_and_controller(self.data)
        b = self.data["budgets"]["l2_event_burst"]
        self.assertTrue(l2["peak_ok"])
        self.assertLessEqual(l2["fit"]["mape_pct"], b["fit_mape_pct"])
        self.assertLessEqual(l2["holdout"]["mape_pct"],
                             b["holdout_mape_pct"])
        self.assertLessEqual(abs(l2["fit"]["worst_pct"]),
                             b["worst_pct"])
        self.assertLessEqual(abs(l2["holdout"]["worst_pct"]),
                             b["worst_pct"])
        self.assertEqual(l2["fit"]["count"], 4)
        self.assertEqual(l2["holdout"]["count"], 4)
        self.assertTrue(mc["all_exact"])
        self.assertEqual(
            timing_v5.memctl_active_cycles(
                self.obs["mem_controller"]["full_rtl"][0]["row_hits"],
                self.obs["mem_controller"]["full_rtl"][0]["row_misses"],
                self.obs["mem_controller"]["params"]),
            44)

    def test_fit_reproducible_and_drift_detected(self) -> None:
        fitted = timing_v5_coh.fit_parameters(self.obs)
        self.assertEqual(
            timing_v5_coh.compare_parameters(self.params, fitted), [])
        drifted = copy.deepcopy(fitted)
        drifted["l2_event"]["timing"]["fill_response_cycles"] += 1
        mismatches = timing_v5_coh.compare_parameters(self.params, drifted)
        self.assertEqual(len(mismatches), 1)
        self.assertIn("fill_response_cycles", mismatches[0])

    def test_recorded_coherence_fixtures_and_controller_exact(self) -> None:
        rf = timing_v5_coh.validate_recorded_fixtures(self.data)
        self.assertTrue(rf["fixture_ok"])
        self.assertTrue(all(rf["checks"].values()))
        mc = timing_v5.validate_mem_controller(
            self.obs["mem_controller"],
            self.obs["mem_controller"]["params"])
        self.assertTrue(mc["all_exact"])
        for row in mc["rows"] + mc["event_rows"]:
            self.assertTrue(row["exact"], row)


class BoundedQueueAndDriverTest(TimingV5CohBase):
    def test_queue_order_priority_sequence_and_determinism(self) -> None:
        q1 = timing_v5_coh.BoundedEventQueue(16)
        q2 = timing_v5_coh.BoundedEventQueue(16)
        for q in (q1, q2):
            q.push(10, 3, "low_a", 1)
            q.push(10, 1, "high_a", 2)
            q.push(5, 9, "early", 3)
            q.push(10, 1, "high_b", 4)
            q.push(10, 0, "top", 5)
        out1 = [q1.pop_full() for _ in range(5)]
        out2 = [q2.pop_full() for _ in range(5)]
        self.assertEqual(out1, out2)
        self.assertEqual([r[3] for r in out1],
                         ["early", "top", "high_a", "high_b", "low_a"])
        self.assertEqual([r[4] for r in out1], [3, 5, 2, 4, 1])
        self.assertEqual(q1.max_occupancy, 5)
        self.assertIsNone(q1.peek_key())
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            q1.pop()
        self.assertEqual(cm.exception.code, "event.empty")

    def test_queue_capacity_fault_and_no_drop(self) -> None:
        q = timing_v5_coh.BoundedEventQueue(2)
        q.push(1, 0, "a", None)
        q.push(1, 0, "b", None)
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            q.push(2, 0, "c", None)
        self.assertEqual(cm.exception.code, "event_queue_full")
        self.assertEqual(q.overflow_count, 1)
        self.assertEqual(len(q), 2)
        self.assertEqual(q.pop()[1], "a")
        self.assertEqual(q.pop()[1], "b")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm2:
            timing_v5_coh.BoundedEventQueue(0)
        self.assertEqual(cm2.exception.code, "config.queue_depth")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm3:
            q.push(-1, 0, "bad", None)
        self.assertEqual(cm3.exception.code, "event.bad_time")

    def test_generic_driver_schedule_deschedule_advance(self) -> None:
        d = timing_v5_coh.EventQueueDriver(8, record_trace=True)
        order = []
        h1 = d.schedule(10, "low", priority=3,
                        callback=lambda ev: order.append(("low", ev.cycle)))
        h2 = d.schedule(10, "high", priority=1,
                        callback=lambda ev: order.append(("high", ev.cycle)))
        d.schedule(10, "high2", priority=1,
                   callback=lambda ev: order.append(("high2", ev.cycle)))
        hc = d.schedule(5, "cancel", priority=0,
                        callback=lambda ev: order.append(("cancel", 5)))
        self.assertTrue(d.is_scheduled(h1))
        self.assertEqual(d.when(h2), 10)
        self.assertTrue(d.deschedule(hc))
        self.assertFalse(d.deschedule(hc))
        self.assertFalse(d.is_scheduled(hc))
        self.assertEqual(d.pending(), 3)
        self.assertEqual(d.advance(until_cycle=9), 0)
        self.assertEqual(d.now, 0)
        self.assertEqual(d.advance(until_cycle=10), 3)
        self.assertEqual(order, [("high", 10), ("high2", 10), ("low", 10)])
        self.assertEqual(d.now, 10)
        self.assertEqual(d.pending(), 0)
        self.assertEqual(d.dispatched, 3)
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            d.schedule(9, "past")
        self.assertEqual(cm.exception.code, "event.bad_time")

    def test_generic_driver_capacity_and_trace_pairing(self) -> None:
        d = timing_v5_coh.EventQueueDriver(1, record_trace=True)
        d.schedule(1, "a")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            d.schedule(1, "b")
        self.assertEqual(cm.exception.code, "event_queue_full")
        self.assertEqual(d.drain(), 1)
        actions = [e["action"] for e in d.trace]
        self.assertEqual(actions, ["schedule", "dispatch"])
        self.assertEqual(d.trace[0]["event"], d.trace[1]["event"])

    def test_coherence_driver_step_run_and_result_match(self) -> None:
        cfg = scenario_config(self.data)
        reqs = timing_v5_coh._coherence_scenario_requests()
        direct = timing_v5_coh.CoherenceWritebackModel(
            cfg, record_events=True).run(reqs)
        driver = timing_v5_coh.CoherenceEventDriver(
            timing_v5_coh.CoherenceWritebackModel(cfg, record_events=True),
            reqs)
        first = driver.step()
        self.assertTrue(first)
        self.assertGreaterEqual(driver.pending_events, 0)
        stepped = driver.run()
        self.assertEqual(stepped["cycles"], direct["cycles"])
        self.assertEqual(stepped["metrics"], direct["metrics"])
        self.assertEqual(stepped["finish"], direct["finish"])
        self.assertEqual(stepped["trace"], direct["trace"])
        self.assertEqual(driver.result()["responses"], len(reqs))
        self.assertEqual(driver.poll_response(1), direct["finish"][1])
        self.assertIsNone(driver.poll_response(999999))
        # A dry driver (no queued events) still completes cleanly.
        d2 = timing_v5_coh.CoherenceEventDriver(
            timing_v5_coh.CoherenceWritebackModel(cfg), [])
        self.assertEqual(d2.run()["responses"], 0)
        self.assertIsNone(d2.result()["cycles"])


class CoherenceScenarioTest(TimingV5CohBase):
    def test_scenario_validation_all_flags(self) -> None:
        sc = timing_v5_coh.validate_coherence_scenario(self.data)
        for key in ("order_ok", "causality_ok", "trace_pairs",
                    "capacity_ok", "deterministic", "ctrl_active_ok",
                    "dram_ok", "coherence_ok"):
            self.assertTrue(sc[key], key)
        m = sc["metrics"]
        self.assertEqual(m["responses"], 11)
        self.assertGreater(m["l1_writebacks"], 0)
        self.assertGreater(m["snoop_acked"], 0)
        self.assertGreater(m["l2_mem_wb_complete"], 0)
        self.assertEqual(m["invalidations"], m["invalidation_acks"])
        self.assertEqual(m["flushes"], m["flush_acks"])
        self.assertEqual(m["dram_requests"], m["dram_responses"])
        self.assertGreater(len(sc["trace_sample"]), 0)

    def test_trace_pairing_and_bounded_capacity_explicit(self) -> None:
        cfg = scenario_config(self.data)
        reqs = timing_v5_coh._coherence_scenario_requests()
        res = timing_v5_coh.CoherenceWritebackModel(
            cfg, record_events=True).run(reqs)
        checks = timing_v5_coh._check_trace(res["trace"], res)
        self.assertTrue(checks["trace_pairs"])
        self.assertTrue(checks["l1_pairs"])
        self.assertTrue(checks["l2_pairs"])
        self.assertTrue(checks["writeback_pairs"])
        self.assertTrue(checks["snoop_pairs"])
        self.assertTrue(checks["control_pairs"])
        self.assertTrue(checks["order_ok"])
        m = res["metrics"]
        coh = cfg["coherence"]
        self.assertLessEqual(m["l1_peak_outstanding"], cfg["l1"]["slots"])
        self.assertLessEqual(m["l1_wb_peak"], coh["l1_wb_queue_depth"])
        self.assertLessEqual(m["l2_wb_peak"], coh["l2_wb_queue_depth"])
        self.assertLessEqual(m["snoop_peak"], coh["snoop_queue_depth"])
        self.assertLessEqual(m["l2_peak_outstanding"],
                             cfg["l2"]["wrapper_ext_ids"])
        self.assertLessEqual(m["ctrl_max_queue"],
                             cfg["mem_controller"]["queue_depth"])
        self.assertLessEqual(m["dram_peak_inflight"],
                             cfg["dram"]["concurrency"])
        self.assertLessEqual(m["event_queue_peak"],
                             coh["event_queue_depth"])
        # Every top request has one accept and one response event.
        accepts = [e for e in res["trace"]
                   if e["level"] == "top" and e["event"] == "accept"]
        responses = [e for e in res["trace"]
                     if e["level"] == "top" and e["event"] == "response"]
        self.assertEqual(len(accepts), len(reqs))
        self.assertEqual(len(responses), len(reqs))
        self.assertEqual({e["id"] for e in responses},
                         set(res["finish"]))

    def test_deterministic_repeat_and_event_tie_breaks(self) -> None:
        cfg = scenario_config(self.data)
        reqs = timing_v5_coh._coherence_scenario_requests()
        r1 = timing_v5_coh.CoherenceWritebackModel(
            cfg, record_events=True).run(reqs)
        r2 = timing_v5_coh.CoherenceWritebackModel(
            cfg, record_events=True).run(reqs)
        self.assertEqual(r1["cycles"], r2["cycles"])
        self.assertEqual(r1["metrics"], r2["metrics"])
        self.assertEqual(r1["finish"], r2["finish"])
        self.assertEqual(r1["trace"], r2["trace"])
        self.assertEqual(r1["final_dir"], r2["final_dir"])
        # A driver with two same-cycle/same-priority events keeps FIFO order
        # by sequence, and different priorities break ties deterministically.
        qa = timing_v5_coh.BoundedEventQueue(4)
        qb = timing_v5_coh.BoundedEventQueue(4)
        for q in (qa, qb):
            q.push(7, 2, "one", 1)
            q.push(7, 2, "two", 2)
            q.push(7, 1, "prio", 3)
        self.assertEqual([qa.pop()[1] for _ in range(3)],
                         ["prio", "one", "two"])
        self.assertEqual([qb.pop()[1] for _ in range(3)],
                         ["prio", "one", "two"])

    def test_peer_invalidation_and_dirty_writeback_order(self) -> None:
        cfg = scenario_config(
            self.data,
            coherence={"requesters": 2, "l1_lines": 4, "l2_lines": 16},
            l1={"mshrs": 4, "slots": 4})
        base = 0x60000
        reqs = [
            {"id": 1, "addr": base + 4, "op": "read", "requester": 0},
            {"id": 2, "addr": base + 8, "op": "read", "requester": 1,
             "arrival": 90},
            {"id": 3, "addr": base + 12, "op": "write", "requester": 0,
             "arrival": 220},
            {"id": 4, "addr": base + 16, "op": "read", "requester": 1,
             "arrival": 420},
            {"id": 5, "addr": base + 4, "op": "invalidate",
             "arrival": 700},
        ]
        res = timing_v5_coh.CoherenceWritebackModel(
            cfg, record_events=True).run(reqs)
        self.assertEqual(res["responses"], 5)
        self.assertEqual(res["finish"][1] < res["finish"][2] <
                         res["finish"][3] < res["finish"][4] <
                         res["finish"][5], True)
        m = res["metrics"]
        self.assertGreaterEqual(m["snoop_acked"], 2)
        self.assertGreaterEqual(m["l1_writebacks"], 1)
        self.assertEqual(m["invalidations"], 1)
        self.assertEqual(m["invalidation_acks"], 1)
        self.assertGreaterEqual(m["l2_mem_wb_complete"], 1)
        trace = res["trace"]
        # write grant precedes the read-1 response after snoop writeback.
        grant3 = [e for e in trace if e["level"] == "coh" and
                  e["event"] == "grant_write" and e["parent"] == 3]
        self.assertTrue(grant3)
        snoops_after_write = [e for e in trace if e["level"] == "snoop" and
                              e["event"] == "snoop_ack" and
                              e["reason"] == "write"]
        self.assertTrue(snoops_after_write)
        self.assertGreaterEqual(snoops_after_write[0]["cycle"],
                                grant3[0]["cycle"])
        final = res["final_dir"]
        self.assertNotIn(hex(base), final)

    def test_dirty_eviction_flush_writeback_path(self) -> None:
        cfg = scenario_config(
            self.data,
            coherence={"requesters": 1, "l1_lines": 1, "l2_lines": 8},
            l2={"banked": False, "qos": False})
        reqs = [
            {"id": 1, "addr": 0x10000, "op": "write", "requester": 0},
            {"id": 2, "addr": 0x20000, "op": "read", "requester": 0,
             "arrival": 120},
            {"id": 3, "op": "flush", "arrival": 300},
        ]
        res = timing_v5_coh.CoherenceWritebackModel(
            cfg, record_events=True).run(reqs)
        self.assertEqual(res["responses"], 3)
        m = res["metrics"]
        self.assertEqual(m["l1_evictions"], 1)
        self.assertEqual(m["l1_writebacks"], 1)
        self.assertEqual(m["l1_writeback_bytes"], 64)
        self.assertEqual(m["l2_mem_wb_issue"], 1)
        self.assertEqual(m["l2_mem_wb_complete"], 1)
        self.assertEqual(m["l2_mem_wb_bytes"], 64)
        trace = res["trace"]
        evict = [e for e in trace if e["level"] == "wb" and
                 e["event"] == "l1_wb_enqueue" and e["reason"] == "evict"]
        flush = [e for e in trace if e["level"] == "wb" and
                 e["event"] == "l2_wb_enqueue" and e["reason"] == "flush"]
        self.assertEqual(len(evict), 1)
        self.assertEqual(len(flush), 1)
        self.assertLess(evict[0]["cycle"], res["finish"][3])
        self.assertLess(flush[0]["cycle"], res["finish"][3])
        self.assertFalse(res["final_dir"]["0x10000"]["dirty"])
        checks = timing_v5_coh._check_trace(trace, res)
        self.assertTrue(checks["trace_pairs"])
        self.assertTrue(checks["writeback_pairs"])

    def test_same_line_ordering_read_write_atomic(self) -> None:
        cfg = scenario_config(
            self.data,
            coherence={"requesters": 1, "l1_lines": 4, "l2_lines": 8})
        line = 0x70000
        ops = ("read", "write", "read", "atomic", "read")
        reqs = [{"id": i + 1, "addr": line + 4 + 4 * i, "op": op,
                 "requester": 0} for i, op in enumerate(ops)]
        res = timing_v5_coh.CoherenceWritebackModel(
            cfg, record_events=False).run(reqs)
        self.assertEqual(res["responses"], 5)
        finishes = [res["finish"][i] for i in range(1, 6)]
        self.assertEqual(finishes, sorted(finishes))
        self.assertEqual(res["final_dir"][hex(line)]["owner"], 0)
        self.assertTrue(res["final_dir"][hex(line)]["dirty"])

    def test_stale_epoch_drop_retry_and_no_stale_install(self) -> None:
        cfg = scenario_config(self.data)
        reqs = timing_v5_coh._stale_epoch_scenario(self.data)
        res = timing_v5_coh.CoherenceWritebackModel(
            cfg, record_events=True).run(reqs)
        m = res["metrics"]
        self.assertEqual(res["responses"], 3)
        self.assertGreaterEqual(m["stale_fill_dropped"], 1)
        self.assertGreaterEqual(m["stale_fill_retries"], 1)
        trace = res["trace"]
        drops = [e for e in trace if e["level"] == "l2" and
                 e["event"] == "fill_stale_drop"]
        retries = [e for e in trace if e["level"] == "l2" and
                   e["event"] == "fill_retry"]
        completes = [e for e in trace if e["level"] == "l2" and
                     e["event"] == "fill_complete"]
        self.assertTrue(drops)
        self.assertTrue(retries)
        self.assertEqual(drops[0]["token_epoch"], 0)
        self.assertEqual(drops[0]["current_epoch"], 1)
        self.assertEqual(retries[0]["epoch"], 1)
        self.assertTrue(completes)
        self.assertTrue(all(e["epoch"] == 1 for e in completes))
        self.assertEqual(res["final_dir"]["0x40000"]["epoch"], 1)
        self.assertEqual(res["final_dir"]["0x40000"]["version"], 0)
        checks = timing_v5_coh._check_trace(trace, res)
        self.assertTrue(checks["trace_pairs"])
        # Retry exhaustion is a loud fault, not a silent stale install.
        bad = scenario_config(self.data, stale_fill_retries=0)
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            timing_v5_coh.CoherenceWritebackModel(bad).run(reqs)
        self.assertEqual(cm.exception.code, "stale_epoch_exhausted")
        val = timing_v5_coh.validate_stale_epoch(self.data)
        self.assertTrue(val["stale_epoch_ok"])
        self.assertTrue(val["stale_retry_fault_ok"])
        self.assertEqual(val["stale_retry_fault"], "stale_epoch_exhausted")

    def test_backpressure_direction_and_bounded_queues(self) -> None:
        val = timing_v5_coh.validate_backpressure(self.data)
        self.assertTrue(val["backpressure_ok"])
        self.assertTrue(val["backpressure_cycles_direction_ok"])
        self.assertGreaterEqual(val["tight_cycles"], val["base_cycles"])
        self.assertGreater(val["backpressure_events"], 0)
        m = val["metrics"]
        self.assertGreaterEqual(m["l1_wb_peak"], 1)
        self.assertLessEqual(m["l1_wb_peak"], 1)
        self.assertLessEqual(m["l2_wb_peak"], 1)
        self.assertLessEqual(m["snoop_peak"], 1)
        self.assertLessEqual(m["l2_peak_outstanding"], 2)
        # Also verify a single tiny event queue faults loudly during a run.
        cfg = scenario_config(self.data, event_queue_depth=1)
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            timing_v5_coh.CoherenceWritebackModel(cfg).run(
                timing_v5_coh._coherence_scenario_requests())
        self.assertEqual(cm.exception.code, "event_queue_full")

    def test_fault_matrix_negative_cases(self) -> None:
        fm = timing_v5_coh.validate_fault_matrix(self.data)
        self.assertTrue(fm["ok"], fm["cases"])
        self.assertEqual(len(fm["cases"]), 20)
        for case in fm["cases"]:
            self.assertTrue(case["ok"], case)
        # Additional malformed/negative request checks.
        model = timing_v5_coh.CoherenceWritebackModel(self.cfg)
        s = model.open_session()
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            s.load_request(["not", "a", "dict"])
        self.assertEqual(cm.exception.code, "request.malformed")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm2:
            s.load_request({"addr": 0x1000, "op": "read"})
        self.assertEqual(cm2.exception.code, "request.missing_id")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm3:
            s.load_request({"id": 7, "addr": 0x1000, "op": "read",
                            "arrival": -2})
        self.assertEqual(cm3.exception.code, "request.bad_arrival")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm4:
            s.load_request({"id": 8, "op": "read"})
        self.assertEqual(cm4.exception.code, "request.missing_addr")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm5:
            s.load_request({"id": 9, "addr": 0x1000, "op": "read",
                            "requester": 99})
        self.assertEqual(cm5.exception.code, "request.bad_requester")

    def test_unsupported_configuration_rejected_loudly(self) -> None:
        variants = [
            ({"protocol": "msi"}, "config.unsupported_protocol"),
            ({"protocol": "write-through"},
             "config.unsupported_protocol"),
            ({"eviction": "fifo"}, "config.unsupported_eviction"),
            ({"requesters": 0}, "config.geometry"),
            ({"l2_lines": 0}, "config.geometry"),
            ({"snoop_queue_depth": 0}, "config.geometry"),
            ({"control_queue_depth": 0}, "config.geometry"),
            ({"event_queue_depth": 0}, "config.queue_depth"),
        ]
        for update, code in variants:
            cfg = scenario_config(self.data, **update)
            with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
                timing_v5_coh.CoherenceWritebackModel(cfg)
            self.assertEqual(cm.exception.code, code, update)

    def test_event_driver_integration_validation(self) -> None:
        val = timing_v5_coh.validate_event_driver(self.data)
        self.assertTrue(val["model_driver_ok"])
        self.assertTrue(val["queue_driver_ok"])
        self.assertTrue(val["queue_overflow_ok"])
        self.assertEqual(val["queue_order"], ["high", "later", "low"])
        self.assertGreater(val["trace_events"], 0)


class TimingV5CohCliTest(TimingV5CohBase):
    def test_report_cli_passes_and_is_deterministic(self) -> None:
        out1 = io.StringIO()
        out2 = io.StringIO()
        with contextlib.redirect_stdout(out1):
            rc1 = timing_v5_coh.main(["--baseline", BASELINE])
        with contextlib.redirect_stdout(out2):
            rc2 = timing_v5_coh.main(["--baseline", BASELINE])
        self.assertEqual(rc1, 0, out1.getvalue())
        self.assertEqual(rc2, 0, out2.getvalue())
        self.assertEqual(out1.getvalue(), out2.getvalue())
        self.assertIn("PASS: g8timing-v5-coherence validation within budgets",
                      out1.getvalue())
        self.assertIn("fit MAPE 0.88%", out1.getvalue())
        self.assertIn("held-out MAPE 0.00%", out1.getvalue())

    def test_cli_out_writes_parameters_and_fit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "params-v5-coh.json")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = timing_v5_coh.main(["--baseline", BASELINE,
                                         "--out", path])
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("PASS: every checked-in parameter matches",
                          out.getvalue())
            with open(path, encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(payload["model_version"],
                             "g8timing-v5-coherence")
            self.assertEqual(
                timing_v5_coh.compare_parameters(
                    payload["parameters"], self.params), [])

    def test_budget_check_fails_on_parameter_and_fixture_drift(self) -> None:
        data = copy.deepcopy(self.data)
        data["parameters"]["l2_event"]["timing"]["issue_cycles"] = 1
        data["parameters"]["l2_event"]["timing"]["fill_response_cycles"] = 6
        val = timing_v5_coh.validate_all(data)
        failures = timing_v5_coh.check_budgets(val, data["budgets"])
        self.assertTrue(any("l2_event_burst" in f for f in failures))
        data2 = copy.deepcopy(self.data)
        data2["observations"]["recorded_coherence_fixtures"][
            "l2_wbstore_active_cycles"] = 45
        val2 = timing_v5_coh.validate_all(data2)
        failures2 = timing_v5_coh.check_budgets(val2, data2["budgets"])
        self.assertTrue(any("recorded_coherence_fixtures" in f
                            for f in failures2))
        self.assertTrue(any("coherence: recorded_fixture_ok" in f
                            for f in failures2))


if __name__ == "__main__":
    unittest.main()
