#!/usr/bin/env python3
"""Deterministic unit checks for the v5 structural timing hierarchy model.

These tests are pure Python: they need neither gem5 nor the Verilator RTL
simulator.  They exercise the event queue, recorded-RTL L2 burst calibration
(fit and held-out budgets), recorded memory-controller contract, QoS ordering
policy, synthetic L1/L2/MSHR/controller/DRAM event traces, determinism and the
fit/report CLIs.

See docs/10-gem5.md §5.7 for assumptions, evidence and remaining gaps.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TESTS = os.path.join(ROOT, "thirdparty", "aurora-gem5", "tests")
sys.path.insert(0, TESTS)

import fit_timing_v5  # noqa: E402
import timing_v5  # noqa: E402

BASELINE = os.path.join(TESTS, "timing_baseline_v5.json")


def hierarchy_config(data: dict, **overrides) -> dict:
    contract = timing_v5._hierarchy_contract(data["observations"])
    cfg = {
        "l1": dict(contract["l1"]),
        "l2": dict(contract["l2"]),
        "mem_controller": dict(contract["mem_controller"]),
        "dram": dict(contract["dram"]),
    }
    timing = data["parameters"]["l2_event"]
    geom = timing["geometry"]
    cfg["l2"].update({
        "slices": 2,
        "line_bytes": int(geom["line_bytes"]),
        "mshrs": int(geom["l2_mshrs"]),
        "slots": int(geom["l2_req_slots"]),
        "pipe_depth": int(geom["pipe_depth"]),
        "wrapper_ext_ids": int(geom["wrapper_ext_ids"]),
        "lookup_cycles": int(timing["timing"]["lookup_cycles"]),
        "issue_cycles": int(timing["timing"]["issue_cycles"]),
        "fill_response_cycles": int(timing["timing"]["fill_response_cycles"]),
        "hit_response_cycles": int(timing["timing"]["hit_response_cycles"]),
        "mshr_release_cycles": int(timing["timing"]["mshr_release_cycles"]),
        "qos": True,
        "banked": True,
    })
    for section, values in overrides.items():
        cfg[section].update(values)
    return cfg


class TimingV5Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = timing_v5.load_baseline(BASELINE)
        cls.obs = cls.data["observations"]
        cls.params = cls.data["parameters"]


class TimingV5SchemaTest(TimingV5Base):
    def test_version_and_evidence_present(self) -> None:
        self.assertEqual(self.data["model_version"],
                         "g8timing-v5-structural")
        self.assertIn("master 0f635fb", self.data["rtl_revision"])
        self.assertIn("not rtl measurements",
                      self.data["observations"]["hierarchy_contract"]
                      ["source"].lower())
        for key in ("l2_event_burst", "mem_controller",
                    "hierarchy_contract"):
            self.assertIn(key, self.obs)
        self.assertIn("l2_event", self.params)
        self.assertIn("geometry", self.params["l2_event"])
        self.assertIn("timing", self.params["l2_event"])
        for key in ("lookup_cycles", "issue_cycles",
                    "fill_response_cycles", "hit_response_cycles",
                    "mshr_release_cycles"):
            self.assertIn(key, self.params["l2_event"]["timing"])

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

    def test_fit_holdout_split_disjoint_and_complete(self) -> None:
        burst = self.obs["l2_event_burst"]
        split = burst["fit_split"]
        fit_pipe = set(split["pipe_slices"])
        hold_pipe = set(split["holdout_pipe_slices"])
        fit_serial = set(split["serial_slices"])
        hold_serial = set(split["holdout_serial_slices"])
        self.assertFalse(fit_pipe & hold_pipe)
        self.assertFalse(fit_serial & hold_serial)
        row_keys = {(r["mode"], int(r["slices"])) for r in burst["rows"]}
        declared = (
            {("pipe", s) for s in fit_pipe | hold_pipe} |
            {("serial", s) for s in fit_serial | hold_serial}
        )
        self.assertEqual(row_keys, declared)

    def test_parameters_are_reproducible(self) -> None:
        fitted = timing_v5.fit_parameters(self.obs)
        self.assertEqual(
            fit_timing_v5.compare_parameters(self.params, fitted), [])


class TimingV5L2EventTest(TimingV5Base):
    def _model(self, *, nslices: int = 1, pipe: bool = True,
               record_events: bool = False) -> timing_v5.L2EventModel:
        t = self.params["l2_event"]
        g = t["geometry"]
        tm = t["timing"]
        return timing_v5.L2EventModel(
            nslices=nslices, pipe=pipe, pipe_depth=int(g["pipe_depth"]),
            wrapper_ids=int(g["wrapper_ext_ids"]),
            mshrs=int(g["l2_mshrs"]), slots=int(g["l2_req_slots"]),
            line_bytes=int(g["line_bytes"]),
            lookup_cycles=int(tm["lookup_cycles"]),
            issue_cycles=int(tm["issue_cycles"]),
            fill_response_cycles=int(tm["fill_response_cycles"]),
            hit_response_cycles=int(tm["hit_response_cycles"]),
            mshr_release_cycles=int(tm["mshr_release_cycles"]),
            mem_latency=int(g["mem_latency"]), record_events=record_events)

    def test_fit_and_holdout_budgets(self) -> None:
        val = timing_v5.validate_l2_event(
            self.obs["l2_event_burst"], self.params,
            self.obs["l2_event_burst"]["fit_split"])
        b = self.data["budgets"]["l2_event_burst"]
        self.assertTrue(val["peak_ok"])
        self.assertLessEqual(val["fit"]["mape_pct"], b["fit_mape_pct"])
        self.assertLessEqual(val["holdout"]["mape_pct"],
                             b["holdout_mape_pct"])
        self.assertLessEqual(abs(val["fit"]["worst_pct"]), b["worst_pct"])
        self.assertLessEqual(abs(val["holdout"]["worst_pct"]),
                             b["worst_pct"])
        self.assertEqual(val["fit"]["count"], 4)
        self.assertEqual(val["holdout"]["count"], 4)

    def test_peak_outstanding_and_serial_port_exact(self) -> None:
        reqs = timing_v5.burst_requests(15)
        peaks = {}
        cycles = {}
        for ns in (1, 2, 4, 16):
            res = self._model(nslices=ns, pipe=True).run(reqs)
            peaks[ns] = res["metrics"]["peak_outstanding"]
            cycles[ns] = res["cycles"]
            self.assertEqual(res["responses"], 15)
            self.assertGreater(res["cycles"], 0)
        self.assertEqual(peaks, {1: 4, 2: 8, 4: 15, 16: 15})
        self.assertEqual(cycles, {1: 135, 2: 76, 4: 46, 16: 46})
        serial = self._model(nslices=4, pipe=False).run(reqs)
        self.assertEqual(serial["metrics"]["peak_outstanding"], 1)
        self.assertEqual(serial["cycles"], 382)
        self.assertEqual(serial["responses"], 15)

    def test_event_trace_pairing_and_determinism(self) -> None:
        reqs = timing_v5.burst_requests(15)
        r1 = self._model(nslices=2, pipe=True,
                         record_events=True).run(reqs)
        r2 = self._model(nslices=2, pipe=True,
                         record_events=True).run(reqs)
        self.assertEqual(r1["cycles"], r2["cycles"])
        self.assertEqual(r1["metrics"], r2["metrics"])
        self.assertEqual(r1["trace"], r2["trace"])
        kinds = {e["event"] for e in r1["trace"]}
        for required in ("accept", "mshr_alloc", "fill_enqueue",
                         "mem_issue", "mem_response", "response"):
            self.assertIn(required, kinds)
        accepted = sorted(e["id"] for e in r1["trace"]
                          if e["event"] == "accept")
        responded = sorted(e["id"] for e in r1["trace"]
                           if e["event"] == "response")
        self.assertEqual(accepted, list(range(1, 16)))
        self.assertEqual(responded, list(range(1, 16)))
        # Each request has one response event at the recorded finish cycle.
        resp_cycles = {e["id"]: e["cycle"] for e in r1["trace"]
                       if e["event"] == "response"}
        self.assertEqual(resp_cycles, r1["finish"])
        for e in r1["trace"]:
            self.assertGreater(e["cycle"], 0)
        # Memory issue precedes its response per request id.
        issue_by_id = {}
        for e in r1["trace"]:
            if e["event"] == "mem_issue":
                issue_by_id.setdefault(e["id"], e["cycle"])
        memresp_by_id = {e["id"]: e["cycle"] for e in r1["trace"]
                         if e["event"] == "mem_response"}
        for rid, t_issue in issue_by_id.items():
            self.assertLess(t_issue, memresp_by_id[rid])

    def test_geometry_validation_rejects_bad_parameters(self) -> None:
        with self.assertRaises(ValueError):
            timing_v5.L2EventModel(nslices=0)
        with self.assertRaises(ValueError):
            timing_v5.L2EventModel(nslices=3)
        with self.assertRaises(ValueError):
            timing_v5.L2EventModel(pipe_depth=0)
        with self.assertRaises(ValueError):
            timing_v5.L2EventModel(mshrs=0)
        with self.assertRaises(ValueError):
            timing_v5.L2EventModel(line_bytes=12)


class TimingV5QosRowTest(TimingV5Base):
    def test_row_fixture_and_synthetic_qos(self) -> None:
        rf = timing_v5.validate_row_fixture(
            self.obs["l2_event_burst"], self.params)
        self.assertTrue(rf["fixture_ok"])
        self.assertTrue(rf["policy_ok"])
        self.assertTrue(rf["synthetic_qos_no_worse"])
        self.assertEqual(len(rf["rows"]), 4)
        for row in rf["rows"]:
            self.assertLessEqual(row["row_first_cycles"],
                                 row["round_robin_cycles"])
            self.assertEqual(row["row_penalty_cycles"], 16)
            self.assertEqual(row["mem_latency_cycles"], 8)
        self.assertGreaterEqual(rf["synthetic_qos_row_hits"], 1)

    def test_qos_select_policy_order(self) -> None:
        self.assertIsNone(timing_v5.qos_select([], None, 0, 2))
        # Row hit beats class priority and age.
        row_hit = {"addr": 0x4000, "op": "read", "age": 1, "slice": 0}
        atomic = {"addr": 0x4400, "op": "atomic", "age": 9, "slice": 1}
        self.assertIs(
            timing_v5.qos_select([row_hit, atomic], open_row=0x10,
                                 rr_slice=1, nslices=2), row_hit)
        # Same row status: atomic > read > write.
        cands = [
            {"addr": 0x4000, "op": "write", "age": 9, "slice": 0},
            {"addr": 0x4004, "op": "read", "age": 5, "slice": 1},
            {"addr": 0x4008, "op": "atomic", "age": 0, "slice": 0},
        ]
        self.assertEqual(
            timing_v5.qos_select(cands, open_row=0x10, rr_slice=0,
                                 nslices=2)["op"], "atomic")
        # Same class/row: oldest age wins.
        c1 = {"addr": 0x4000, "op": "read", "age": 3, "slice": 0}
        c2 = {"addr": 0x4004, "op": "read", "age": 8, "slice": 1}
        self.assertIs(
            timing_v5.qos_select([c1, c2], open_row=0x10,
                                 rr_slice=0, nslices=2), c2)
        # Exact tie breaks by round-robin slice distance.
        t1 = {"addr": 0x4000, "op": "read", "age": 2, "slice": 0}
        t2 = {"addr": 0x4004, "op": "read", "age": 2, "slice": 1}
        self.assertIs(
            timing_v5.qos_select([t1, t2], open_row=0x10,
                                 rr_slice=1, nslices=2), t2)


class TimingV5MemControllerTest(TimingV5Base):
    def test_exact_contract_rows(self) -> None:
        p = self.obs["mem_controller"]["params"]
        self.assertEqual(timing_v5.memctl_capability(p), 0x40424441)
        self.assertEqual(timing_v5.memctl_latency(True, p), 4)
        self.assertEqual(timing_v5.memctl_latency(False, p), 8)
        self.assertEqual(timing_v5.memctl_active_cycles(16, 154, p), 1126)
        self.assertEqual(timing_v5.memctl_active_cycles(3, 5, p), 44)
        self.assertEqual(timing_v5.memctl_active_cycles(52, 56, p), 548)
        self.assertEqual(timing_v5.memctl_active_cycles(1, 8, p), 59)
        self.assertEqual(timing_v5.memctl_refresh_active_cycles(10, p), 40)
        val = timing_v5.validate_mem_controller(self.obs["mem_controller"], p)
        self.assertTrue(val["all_exact"])
        for row in val["rows"] + val["event_rows"]:
            self.assertTrue(row["exact"], row)

    def test_event_controller_queue_refresh_and_trace(self) -> None:
        p = self.obs["mem_controller"]["params"]
        reqs = [
            {"id": i + 1, "addr": 0x1000 + (i // 4) * 0x400 +
             (i % 4) * 0x80, "arrival": 1 + i * 6}
            for i in range(20)
        ]
        r1 = timing_v5.MemControllerEventModel(
            p, enable_refresh=True, record_events=True).run(reqs)
        r2 = timing_v5.MemControllerEventModel(
            p, enable_refresh=True, record_events=True).run(reqs)
        m = r1["metrics"]
        self.assertEqual(m["requests"], 20)
        self.assertEqual(m["responses"], 20)
        self.assertEqual(len(r1["finish"]), 20)
        self.assertLessEqual(m["max_queue"], int(p["queue_depth"]))
        self.assertEqual(m["active_cycles"],
                         timing_v5.memctl_active_cycles(
                             m["row_hits"], m["row_misses"], p))
        self.assertEqual(m["refresh_active_cycles"],
                         timing_v5.memctl_refresh_active_cycles(
                             m["refreshes"], p))
        self.assertGreaterEqual(m["refreshes"], 1)
        self.assertGreaterEqual(m["refresh_deferred"], 1)
        self.assertEqual(r1["trace"], r2["trace"])
        kinds = {e["event"] for e in r1["trace"]}
        for required in ("request", "grant", "response", "refresh_start"):
            self.assertIn(required, kinds)
        # Per-request grant precedes response.
        grant = {e["id"]: e["cycle"] for e in r1["trace"]
                 if e["event"] == "grant"}
        resp = {e["id"]: e["cycle"] for e in r1["trace"]
                if e["event"] == "response"}
        self.assertEqual(set(grant), set(range(1, 21)))
        self.assertEqual(set(resp), set(range(1, 21)))
        for rid in grant:
            self.assertLess(grant[rid], resp[rid])

    def test_single_request_hit_miss_event_latency(self) -> None:
        p = self.obs["mem_controller"]["params"]
        res_miss = timing_v5.MemControllerEventModel(p).run(
            [{"id": 1, "addr": 0x1000, "arrival": 1}])
        self.assertEqual(res_miss["finish"][1] - 1, 8)
        # Same line/bank/row second request is an open-row hit.
        res_hit = timing_v5.MemControllerEventModel(p).run([
            {"id": 1, "addr": 0x1000, "arrival": 1},
            {"id": 2, "addr": 0x1010, "arrival": 20},
        ])
        self.assertEqual(res_hit["finish"][2] - 20, 4)
        self.assertEqual(res_hit["metrics"]["row_misses"], 1)
        self.assertEqual(res_hit["metrics"]["row_hits"], 1)


class TimingV5HierarchyTest(TimingV5Base):
    def test_structural_hierarchy_validation(self) -> None:
        h = timing_v5.validate_hierarchy(self.obs, self.params)
        for key in ("order_ok", "causality_ok", "capacity_ok",
                    "deterministic", "ctrl_active_ok", "dram_ok",
                    "direction_ok", "same_line_order_ok",
                    "response_pairs_ok"):
            self.assertTrue(h[key], key)
        m = h["metrics"]
        self.assertEqual(m["responses"], 24)
        self.assertGreater(m["l1_mshr_alloc"], 0)
        self.assertGreater(m["l2_mshr_alloc"], 0)
        self.assertGreater(m["qos_grants"], 0)
        self.assertEqual(m["qos_row_hits"] + m["qos_row_misses"],
                         m["qos_grants"])
        self.assertEqual(m["dram_requests"], m["dram_responses"])
        self.assertLessEqual(m["ctrl_max_queue"], 4)
        self.assertGreater(m["ctrl_refreshes"], 0)
        self.assertGreater(h["tight_cycles"], h["cycles"])
        self.assertGreater(h["tight_metrics"]["l2_mshr_full"], 0)
        self.assertIn("trace_sample", h)
        self.assertGreater(len(h["trace_sample"]), 0)

    def test_hierarchy_trace_contains_all_stages(self) -> None:
        cfg = hierarchy_config(self.data)
        reqs = [
            {"id": 1, "addr": 0x10004, "op": "read"},
            {"id": 2, "addr": 0x10008, "op": "read"},
            {"id": 3, "addr": 0x1000C, "op": "write"},
        ]
        res = timing_v5.HierarchyEventModel(
            cfg, record_events=True, max_time=50000).run(reqs)
        levels = {e["level"] for e in res["trace"]}
        self.assertTrue({"l1", "l2", "ctrl", "dram"} <= levels)
        kinds = {(e["level"], e["event"]) for e in res["trace"]}
        self.assertIn(("l1", "accept"), kinds)
        self.assertIn(("l1", "mshr_alloc"), kinds)
        self.assertIn(("l2", "accept"), kinds)
        self.assertIn(("l2", "mem_issue"), kinds)
        self.assertIn(("ctrl", "grant"), kinds)
        self.assertIn(("dram", "request"), kinds)
        self.assertIn(("dram", "response"), kinds)
        self.assertIn(("l1", "response"), kinds)
        self.assertEqual(res["responses"], 3)
        # Response cycles are strictly after their issue cycles.
        issue = {}
        for e in res["trace"]:
            if e["level"] == "dram" and e["event"] == "request":
                issue[e["id"]] = e["cycle"]
        for e in res["trace"]:
            if e["level"] == "dram" and e["event"] == "response":
                self.assertLess(issue[e["id"]], e["cycle"])

    def test_l1_mshr_merge_and_same_line_ordering(self) -> None:
        cfg = hierarchy_config(self.data)
        reqs = [
            {"id": 1, "addr": 0x20004, "op": "read"},
            {"id": 2, "addr": 0x20008, "op": "read"},
            {"id": 3, "addr": 0x2000C, "op": "read"},
        ]
        res = timing_v5.HierarchyEventModel(
            cfg, record_events=True, max_time=50000).run(reqs)
        self.assertGreaterEqual(res["metrics"]["l1_mshr_merge"], 2)
        self.assertEqual(res["metrics"]["l1_mshr_alloc"], 1)
        self.assertEqual(res["responses"], 3)
        cycles = [res["finish"][i] for i in (1, 2, 3)]
        self.assertEqual(cycles, sorted(cycles))
        # Same-line read/write/atomic sequence completes in request order.
        cfg2 = hierarchy_config(self.data)
        reqs2 = [
            {"id": i + 1, "addr": 0x30004, "op": op}
            for i, op in enumerate(("read", "write", "read", "atomic",
                                    "read"))
        ]
        res2 = timing_v5.HierarchyEventModel(
            cfg2, record_events=False, max_time=50000).run(reqs2)
        f2 = [res2["finish"][i] for i in range(1, 6)]
        self.assertEqual(f2, sorted(f2))
        self.assertEqual(res2["responses"], 5)

    def test_banked_slice_port_parallel_and_conflict_tracking(self) -> None:
        cfg = hierarchy_config(self.data)
        cfg["l2"]["qos"] = False
        reqs = [
            {"id": i + 1, "addr": 0x10000 + i * 64 + 4, "op": "read"}
            for i in range(30)
        ]
        res = timing_v5.HierarchyEventModel(
            cfg, record_events=False, max_time=50000).run(reqs)
        m = res["metrics"]
        self.assertEqual(res["responses"], 30)
        self.assertGreater(m["bank_parallel_cycles"], 0)
        self.assertGreaterEqual(m["bank_conflict_cycles"], 0)
        # Deterministic repeat.
        res2 = timing_v5.HierarchyEventModel(
            cfg, record_events=False, max_time=50000).run(reqs)
        self.assertEqual(res["metrics"], res2["metrics"])
        self.assertEqual(res["finish"], res2["finish"])

    def test_reducing_mshrs_exposes_backpressure(self) -> None:
        cfg4 = hierarchy_config(self.data)
        cfg2 = hierarchy_config(self.data, l2={"mshrs": 2})
        reqs = [
            {"id": i + 1, "addr": 0x40000 + i * 64 + 4, "op": "read"}
            for i in range(24)
        ]
        r4 = timing_v5.HierarchyEventModel(
            cfg4, record_events=False, max_time=50000).run(reqs)
        r2 = timing_v5.HierarchyEventModel(
            cfg2, record_events=False, max_time=50000).run(reqs)
        self.assertGreaterEqual(r2["cycles"], r4["cycles"])
        self.assertGreater(r2["metrics"]["l2_mshr_full"], 0)
        self.assertLessEqual(r2["metrics"]["l2_peak_outstanding"], 16)


class TimingV5CliTest(TimingV5Base):
    def test_report_cli_passes_and_is_deterministic(self) -> None:
        out1 = io.StringIO()
        out2 = io.StringIO()
        with contextlib.redirect_stdout(out1):
            rc1 = timing_v5.main(["--baseline", BASELINE])
        with contextlib.redirect_stdout(out2):
            rc2 = timing_v5.main(["--baseline", BASELINE])
        self.assertEqual(rc1, 0, out1.getvalue())
        self.assertEqual(rc2, 0, out2.getvalue())
        self.assertEqual(out1.getvalue(), out2.getvalue())
        self.assertIn("PASS: g8timing-v5-structural validation within budgets",
                      out1.getvalue())

    def test_fit_cli_reproduces_and_writes_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "params-v5.json")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = fit_timing_v5.main(["--baseline", BASELINE,
                                         "--out", path])
            self.assertEqual(rc, 0, out.getvalue())
            self.assertIn("PASS: every checked-in parameter matches",
                          out.getvalue())
            self.assertIn("PASS: validation budgets met", out.getvalue())
            with open(path, encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(payload["model_version"],
                             "g8timing-v5-structural")
            self.assertEqual(
                fit_timing_v5.compare_parameters(payload["parameters"],
                                                 self.params), [])

    def test_compare_parameters_detects_drift(self) -> None:
        fitted = timing_v5.fit_parameters(self.obs)
        fitted["l2_event"]["timing"]["issue_cycles"] += 1
        mismatches = fit_timing_v5.compare_parameters(self.params, fitted)
        self.assertEqual(len(mismatches), 1)
        self.assertIn("issue_cycles", mismatches[0])

    def test_budget_check_fails_on_parameter_drift(self) -> None:
        data = copy.deepcopy(self.data)
        data["parameters"]["l2_event"]["timing"]["issue_cycles"] = 1
        data["parameters"]["l2_event"]["timing"]["fill_response_cycles"] = 6
        val = timing_v5.validate_all(data)
        failures = timing_v5.check_budgets(val, data["budgets"])
        self.assertTrue(any("l2_event_burst" in f for f in failures))


if __name__ == "__main__":
    unittest.main()
