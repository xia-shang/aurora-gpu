#!/usr/bin/env python3
"""Deterministic tests for the v7 gem5-style event-queue trace model.

Pure Python: no gem5 binary or Verilator build is required.  The tests pin
the recorded-RTL fixtures inherited from v5, deterministic queue ordering,
writeback/snoop/invalidate pairing, serialized trace replay equivalence,
gem5-adapter ordering/cancellation/overflow, CLI determinism and loud
negative rejection of malformed traces/configurations.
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

import timing_v5_coh  # noqa: E402
import timing_v6  # noqa: E402
import timing_v7  # noqa: E402

BASELINE = os.path.join(TESTS, "timing_baseline_v7.json")
V5_BASELINE = os.path.join(TESTS, "timing_baseline_v5_coh.json")


class TimingV7Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = timing_v7.load_baseline(BASELINE)
        cls.cfg = timing_v6.engine_config_from_data(cls.data)
        cls.directed_ops = timing_v6.directed_scenario_ops()
        cls.trace, cls.result = timing_v7.capture_trace(
            cls.cfg, cls.directed_ops, kind="directed")
        cls.validation = timing_v7.validate_all(cls.data)


class TimingV7SchemaTest(TimingV7Base):
    def test_version_schema_and_fixtures(self) -> None:
        self.assertEqual(timing_v7.MODEL_VERSION, "g8timing-v7-trace")
        self.assertEqual(self.data["v7_model_version"],
                         timing_v7.MODEL_VERSION)
        self.assertEqual(self.data["trace_schema"], timing_v7.TRACE_SCHEMA)
        self.assertEqual(self.data["gem5_contract"]["ticks_per_cycle"], 1000)
        fx = self.validation["recorded_rtl_fixtures"]
        self.assertTrue(fx["ok"], fx["checks"])
        self.assertEqual(fx["expected_contracts"]["smoke_vecadd_cycles"], 1018)
        self.assertEqual(fx["expected_contracts"]["g3_dual_mem_grid_cycles"],
                         297)
        self.assertEqual(fx["expected_contracts"]["l1d_unit_cycles"], 410)
        self.assertEqual(fx["expected_contracts"]["l2_unit_cycles"], 1064)

    def test_full_validation_and_replay_fixtures(self) -> None:
        self.assertTrue(self.validation["all_ok"])
        for name, expected_cycles in (
                ("directed", 1869), ("stale_race", 308),
                ("backpressure", 2444)):
            eq = self.validation["trace_equivalence"][name]
            self.assertTrue(eq["all_ok"], (name, eq))
            self.assertEqual(eq["semantic"]["last_cycle"], expected_cycles)
            self.assertTrue(eq["deterministic"])
            self.assertTrue(eq["pairs_ok"])
            self.assertTrue(eq["replay"]["replay_ok"])
            self.assertTrue(eq["replay"]["reexecuted_eq"])
            self.assertTrue(eq["gem5_adapter"]["result_equal"])
            self.assertTrue(eq["gem5_adapter"]["semantic_trace_equal"])
            self.assertTrue(eq["gem5_adapter"]["tick_order_ok"])
            self.assertEqual(eq["fixture_digest"],
                             self.data["replay_fixtures"][name]["digest"])

    def test_recorded_semantic_trace_counts(self) -> None:
        self.assertEqual(self.result["cycles"], 1869)
        self.assertEqual(len(self.result["trace"]), 1083)
        self.assertEqual(self.result["responses"], 37)
        sem = timing_v7.validate_semantic_trace(self.trace["semantic_trace"])
        coh = sem["coherence"]
        self.assertEqual(coh["wb_enqueued"], 19)
        self.assertEqual(coh["wb_completed"], 19)
        self.assertEqual(coh["snoop_started"], 6)
        self.assertEqual(coh["snoop_acked"], 6)
        self.assertEqual(coh["invalidate_started"], 2)
        self.assertEqual(coh["invalidate_completed"], 2)
        self.assertEqual(coh["flush_started"], 1)
        self.assertEqual(coh["flush_completed"], 1)
        self.assertTrue(all(coh[key] for key in (
            "writeback_pairs", "snoop_pairs", "invalidate_pairs",
            "flush_pairs", "pair_flags", "causality_flags")))

    def test_no_hidden_rtl_or_gem5_source_changes(self) -> None:
        if not os.path.isdir(os.path.join(ROOT, ".git")) and \
                not os.path.isfile(os.path.join(ROOT, ".git")):
            self.skipTest("not a git checkout")
        diff = subprocess.run(
            ["git", "-C", ROOT, "diff", "--name-only", "HEAD", "--",
             "hw", "rtl", "sim", "sw", "thirdparty/gem5"],
            capture_output=True, text=True, timeout=20)
        self.assertEqual(diff.returncode, 0, diff.stderr)
        self.assertEqual(diff.stdout.strip(), "")


class TimingV7ReplayTest(TimingV7Base):
    def test_queue_order_and_same_cycle_reschedules(self) -> None:
        queue = self.trace["queue_events"]
        check = timing_v7.validate_queue_order(queue)
        self.assertTrue(check["ordered"])
        self.assertEqual(check["queue_events"], 1035)
        self.assertGreater(check["same_cycle_reschedules"], 0)

    def test_canonical_trace_and_digest_deterministic(self) -> None:
        trace2, result2 = timing_v7.capture_trace(
            self.cfg, self.directed_ops, kind="directed")
        self.assertEqual(timing_v7.canonical_trace(self.trace),
                         timing_v7.canonical_trace(trace2))
        self.assertEqual(timing_v7.trace_digest(self.trace),
                         timing_v7.trace_digest(trace2))
        self.assertEqual(self.result["metrics"], result2["metrics"])
        self.assertEqual(self.trace["summary"], trace2["summary"])

    def test_pure_trace_replay_and_reexecution(self) -> None:
        blob = json.loads(timing_v7.canonical_trace(self.trace))
        pure = timing_v7.replay_trace(blob)
        self.assertTrue(pure["replay_ok"])
        self.assertNotIn("reexecuted", pure)
        self.assertEqual(pure["trace_digest"],
                         timing_v7.trace_digest(self.trace))
        self.assertEqual(pure["summary_digest"], self.trace["summary"])
        full = timing_v7.replay_trace(blob, self.cfg)
        self.assertTrue(full["replay_ok"])
        self.assertTrue(full["reexecuted"])
        self.assertTrue(full["reexecuted_eq"])

    def test_replay_detects_tampering(self) -> None:
        base = json.loads(timing_v7.canonical_trace(self.trace))
        bad_digest = copy.deepcopy(base)
        bad_digest["result_summary"]["cycles"] += 1
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            timing_v7.replay_trace(bad_digest)
        self.assertEqual(cm.exception.code, "trace.digest")

        bad_shape = copy.deepcopy(base)
        bad_shape.pop("queue_events")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm2:
            timing_v7.replay_trace(bad_shape)
        self.assertEqual(cm2.exception.code, "trace.malformed")

        bad_schema = copy.deepcopy(base)
        bad_schema["schema"] = "other"
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm3:
            timing_v7.replay_trace(bad_schema)
        self.assertEqual(cm3.exception.code, "trace.schema")

        bad_boundary = copy.deepcopy(base)
        bad_boundary["evidence_boundary"] = "rtl-measured"
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm4:
            timing_v7.replay_trace(bad_boundary)
        self.assertEqual(cm4.exception.code, "trace.evidence")

        bad_replay = copy.deepcopy(base)
        bad_replay["workload"][0]["arrival"] += 50
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm5:
            timing_v7.replay_trace(bad_replay, self.cfg)
        self.assertEqual(cm5.exception.code, "trace.replay_mismatch")

    def test_queue_order_rejects_overtaken_old_event(self) -> None:
        events = [
            {"action": "pop", "cycle": 5, "priority": 3, "sequence": 7,
             "event": "a"},
            {"action": "pop", "cycle": 5, "priority": 1, "sequence": 4,
             "event": "b"},
        ]
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            timing_v7.validate_queue_order(events)
        self.assertEqual(cm.exception.code, "trace.order")
        events = [
            {"action": "pop", "cycle": 6, "priority": 1, "sequence": 7,
             "event": "a"},
            {"action": "pop", "cycle": 5, "priority": 1, "sequence": 8,
             "event": "b"},
        ]
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm2:
            timing_v7.validate_queue_order(events)
        self.assertEqual(cm2.exception.code, "trace.order")
        dup = [
            {"action": "pop", "cycle": 1, "priority": 1, "sequence": 2,
             "event": "a"},
            {"action": "pop", "cycle": 2, "priority": 1, "sequence": 2,
             "event": "b"},
        ]
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm3:
            timing_v7.validate_queue_order(dup)
        self.assertEqual(cm3.exception.code, "trace.duplicate_sequence")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm4:
            timing_v7.validate_queue_order([
                {"action": "pop", "cycle": -1, "priority": 1,
                 "sequence": 1, "event": "a"}])
        self.assertEqual(cm4.exception.code, "trace.bad_event")

    def test_semantic_trace_rejects_decreasing_cycle(self) -> None:
        semantic = copy.deepcopy(self.trace["semantic_trace"])
        semantic[0]["cycle"] = 10 ** 6
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            timing_v7.validate_semantic_trace(semantic)
        self.assertEqual(cm.exception.code, "trace.order")

    def test_scenario_helpers_and_unknown_rejected(self) -> None:
        for name in ("directed", "stale_race", "backpressure",
                     "completion_queue", "random"):
            ops = timing_v7.scenario_ops(name, 2)
            self.assertGreater(len(ops), 0, name)
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            timing_v7.scenario_ops("missing")
        self.assertEqual(cm.exception.code, "scenario.unknown")


class TimingV7Gem5AdapterTest(TimingV7Base):
    def test_adapter_ordering_cancel_and_ticks(self) -> None:
        adapter = timing_v7.Gem5EventQueueAdapter(8, ticks_per_cycle=1000,
                                                  record_trace=True)
        seen = []
        h1 = adapter.schedule(4, "first", priority=1,
                              callback=lambda p: seen.append(p))
        h2 = adapter.schedule(4, "second", priority=2,
                              callback=lambda p: seen.append(p))
        h3 = adapter.schedule(4, "cancelled", priority=0,
                              callback=lambda p: seen.append(p))
        h4 = adapter.schedule(9, "later", priority=0,
                              callback=lambda p: seen.append(p))
        self.assertEqual(adapter.when(h1), 4000)
        self.assertEqual(adapter.when(h4), 9000)
        self.assertEqual(adapter.pending(), 4)
        self.assertTrue(adapter.deschedule(h3))
        self.assertFalse(adapter.deschedule(h3))
        self.assertFalse(adapter.is_scheduled(h3))
        self.assertEqual(adapter.process(until_tick=4000), 2)
        self.assertEqual(seen, [None, None])
        self.assertEqual(adapter.process(), 1)
        self.assertEqual(seen, [None, None, None])
        self.assertTrue(any(row["action"] == "discard" and
                            row["event"] == "cancelled"
                            for row in adapter.gem5_trace))
        self.assertTrue(all(row["tick"] == row["cycle"] * 1000
                            for row in adapter.gem5_trace))
        self.assertEqual(adapter.current_tick, 9000)

    def test_adapter_bad_inputs_and_overflow(self) -> None:
        adapter = timing_v7.Gem5EventQueueAdapter(1)
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm:
            adapter.schedule(-1, "bad")
        self.assertEqual(cm.exception.code, "event.bad_time")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm2:
            adapter.process(until_tick=-1)
        self.assertEqual(cm2.exception.code, "event.bad_time")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm3:
            timing_v7.Gem5EventQueueAdapter(4, ticks_per_cycle=0)
        self.assertEqual(cm3.exception.code, "config.geometry")
        adapter.schedule(1, "one")
        with self.assertRaises(timing_v5_coh.CoherenceFault) as cm4:
            adapter.schedule(2, "two")
        self.assertEqual(cm4.exception.code, "event_queue_full")
        self.assertEqual(adapter.overflow_count, 1)

    def test_adapter_end_to_end_exact_equivalence(self) -> None:
        trace, result, gem5_trace = timing_v7.run_with_gem5_adapter(
            self.cfg, self.directed_ops)
        self.assertEqual(result["cycles"], self.result["cycles"])
        self.assertEqual(result["finish"], self.result["finish"])
        self.assertEqual(result["metrics"], self.result["metrics"])
        self.assertEqual(result["engines"], self.result["engines"])
        self.assertEqual(result["completion_queue"],
                         self.result["completion_queue"])
        self.assertEqual(result["trace"], self.result["trace"])
        self.assertEqual(trace["summary"], self.trace["summary"])
        self.assertGreater(len(gem5_trace), 0)
        self.assertTrue(all(row["tick"] == row["cycle"] * 1000
                            for row in gem5_trace))
        # Replay through the adapter trace format is deterministic.
        trace_a, _, _ = timing_v7.run_with_gem5_adapter(
            self.cfg, self.directed_ops)
        trace_b, _, _ = timing_v7.run_with_gem5_adapter(
            self.cfg, self.directed_ops)
        self.assertEqual(timing_v7.canonical_trace(trace_a),
                         timing_v7.canonical_trace(trace_b))

    def test_validation_adapter_checks_all_pass(self) -> None:
        ga = self.validation["gem5_adapter"]
        self.assertTrue(ga["all_ok"], ga["checks"])
        self.assertEqual(ga["passed"], ga["total"])
        self.assertGreaterEqual(ga["total"], 16)


class TimingV7CliTest(TimingV7Base):
    def test_default_cli_is_deterministic_and_passes(self) -> None:
        script = os.path.join(TESTS, "timing_v7.py")
        a = subprocess.run([sys.executable, script, "--baseline", BASELINE],
                           capture_output=True, text=True, timeout=120)
        b = subprocess.run([sys.executable, script, "--baseline", BASELINE],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(a.returncode, 0, a.stdout + a.stderr)
        self.assertEqual(a.stdout, b.stdout)
        self.assertIn("PASS: v7 gem5-style event-queue trace/replay",
                      a.stdout)
        self.assertIn("gem5 adapter checks=", a.stdout)

    def test_scenario_trace_and_replay_cli(self) -> None:
        script = os.path.join(TESTS, "timing_v7.py")
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = os.path.join(tmp, "directed.json")
            report_path = os.path.join(tmp, "report.json")
            p = subprocess.run(
                [sys.executable, script, "--baseline", BASELINE,
                 "--scenario", "directed", "--trace-out", trace_path,
                 "--json-out", report_path],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            with open(report_path, encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertEqual(report["cycles"], 1869)
            self.assertTrue(report["replay_ok"])
            self.assertTrue(report["reexecuted_eq"])
            q = subprocess.run(
                [sys.executable, script, "--replay", trace_path],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(q.returncode, 0, q.stdout + q.stderr)
            self.assertIn("PASS replay trace=", q.stdout)

    def test_bad_baseline_version_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"model_version": "unknown"}, handle)
            with self.assertRaises(ValueError):
                timing_v7.load_baseline(path)


if __name__ == "__main__":
    unittest.main()
