#!/usr/bin/env python3
"""Unit tests for the Aurora performance analyzer (tools/perf/aurora_perf.py).

These tests use synthetic traces so they do not need a Verilator build.  The
end-to-end simulator test lives in tests/perf/run_perf_sim.py.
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
sys.path.insert(0, os.path.join(ROOT, "tools", "perf"))

import aurora_perf  # noqa: E402


def _cu_metrics(active, issued, slots, warps, mem, sched, bar, fetch):
    return {
        "sm__cycles_active": active,
        "smsp__inst_executed": issued,
        "smsp__issue_slots_available": slots,
        "smsp__warps_active": warps,
        "smsp__warp_issue_stalled_no_ready": sched,
        "smsp__warp_issue_stalled_long_scoreboard": mem,
        "smsp__warp_issue_stalled_barrier": bar,
        "smsp__warp_issue_stalled_icache": fetch,
        "smsp__inst_executed_op_alu": issued // 2,
        "smsp__inst_executed_op_fp32": issued // 10,
        "smsp__inst_executed_op_lsu": issued // 3,
        "smsp__inst_executed_op_branch": issued // 20,
        "smsp__inst_executed_op_misc": issued // 20,
        "smsp__inst_executed_op_mma": 0,
        "smsp__inst_executed_op_tex": 0,
        "smsp__inst_executed_op_sys": 0,
    }


def synthetic_trace() -> dict:
    # Consistent counters: each CU is active only inside its own workgroup
    # intervals (683 and 572 cycles), so active <= elapsed * num_cus.
    cu0 = _cu_metrics(683, 600, 600, 1200, 500, 20, 40, 30)
    cu1 = _cu_metrics(572, 400, 500, 900, 400, 10, 20, 20)
    metrics = {
        "sm__cycles_active": 1255,
        "sm__cycles_elapsed": 801,
        "sm__cycles_idle": 801 * 2 - 1255,
        "smsp__inst_executed": 1000,
        "smsp__inst_executed_op_alu": 500,
        "smsp__inst_executed_op_fp32": 90,
        "smsp__inst_executed_op_lsu": 300,
        "smsp__inst_executed_op_branch": 50,
        "smsp__inst_executed_op_misc": 60,
        "smsp__inst_executed_op_mma": 0,
        "smsp__inst_executed_op_tex": 0,
        "smsp__inst_executed_op_sys": 0,
        "smsp__issue_active": 1000,
        "smsp__issue_slots_available": 1100,
        "smsp__warps_active": 2100,
        "smsp__warps_launched": 20,
        "smsp__warp_issue_stalled_no_ready": 30,
        "smsp__warp_issue_stalled_long_scoreboard": 900,
        "smsp__warp_issue_stalled_barrier": 60,
        "smsp__warp_issue_stalled_icache": 50,
        "smsp__warp_issue_stalled_branch_resolving": 0,
        "l1tex__t_requests_pipe_lsu_mem_global_op_ld": 100,
        "l1tex__t_requests_pipe_lsu_mem_global_op_st": 40,
        "l1tex__t_requests_pipe_lsu_mem_global_op_atom": 2,
        "l1tex__t_hit_count_pipe_lsu": 75,
        "l1tex__t_hit_rate_pipe_lsu": 0.75,
        "l1tex__t_mem_requests_pipe_lsu": 60,
        "l1tex__t_bytes_pipe_lsu": 3840,
        "l1tex__t_sectors_pipe_lsu": 120,
        "smsp__inst_fetch_requests": 200,
        "smsp__inst_fetch_hits": 190,
        "smsp__inst_fetch_hit_rate": 0.95,
        "smsp__inst_fetch_mem_requests": 10,
        "smsp__inst_fetch_bytes": 640,
        "lts__t_requests": 70,
        "lts__t_sectors": 170,
        "dram__bytes_read": 3840,
        "dram__bytes_write": 1600,
    }
    wgs = [
        {"wg": 0, "cu": 0, "kernel": 1, "start": 100, "end": 400, "fault": False},
        {"wg": 1, "cu": 0, "kernel": 1, "start": 420, "end": 700, "fault": False},
        {"wg": 2, "cu": 0, "kernel": 2, "start": 800, "end": 900, "fault": False},
        {"wg": 3, "cu": 1, "kernel": 1, "start": 110, "end": 390, "fault": False},
        {"wg": 4, "cu": 1, "kernel": 1, "start": 430, "end": 720, "fault": False},
    ]
    return {
        "schema": "aurora.perf.v1",
        "meta": {
            "tool": "synthetic",
            "image": "synthetic.img",
            "script": "",
            "kernel": "synthetic.img",
            "grid": 5,
            "block": 32,
            "cycles": 1600,
            "kernels": 2,
            "last_kernel_cycles": 100,
            "fence_cycles": 100,
            "kernel_id": 2,
            "sim_cycles": 2000,
            "gpu_span_start": 100,
            "gpu_span_end": 900,
            "trace_capacity": 512,
            "trace_overflow": False,
        },
        "config": {"num_cus": 2, "warps_per_cu": 4, "lanes": 32,
                   "trace_capacity": 512},
        "metrics": metrics,
        "cus": [
            {"cu": 0, "metrics": cu0, "workgroups": 3, "warp_issued": [100, 200, 150, 150],
             "pc_hist": [[0x100, 300], [0x120, 200]],
             "l1": {"read_reqs": 60, "read_hits": 50, "write_reqs": 20,
                    "atomic_reqs": 1, "mem_reqs": 30, "mem_bytes": 1920},
             "icache": {"reqs": 100, "hits": 95, "mem_reqs": 5, "mem_bytes": 320},
             "trace": {"count": 3, "capacity": 512, "overflow": False}},
            {"cu": 1, "metrics": cu1, "workgroups": 2, "warp_issued": [100, 100, 100, 100],
             "pc_hist": [[0x100, 200], [0x140, 100]],
             "l1": {"read_reqs": 40, "read_hits": 25, "write_reqs": 20,
                    "atomic_reqs": 1, "mem_reqs": 30, "mem_bytes": 1920},
             "icache": {"reqs": 100, "hits": 95, "mem_reqs": 5, "mem_bytes": 320},
             "trace": {"count": 2, "capacity": 512, "overflow": False}},
        ],
        "workgroups": wgs,
        "pc_hist": [[0x100, 500], [0x120, 200], [0x140, 100]],
        "api_spans": [{"name": "vkQueueSubmit", "start": 20, "end": 60, "row": "API"}],
    }


class PerfAnalyzerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.trace = os.path.join(self.tmp.name, "trace.json")
        with open(self.trace, "w", encoding="utf-8") as f:
            json.dump(synthetic_trace(), f)

    def _run(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = aurora_perf.run(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_derive_utilization(self) -> None:
        data = aurora_perf.load_trace(self.trace)
        d = aurora_perf.derive(data)
        # active = 683 + 572; issued = 600 + 400; 4 warps/SM.
        self.assertAlmostEqual(d["issue"]["issue_rate"], 1000 / 1255)
        self.assertAlmostEqual(d["issue"]["issue_slot_utilization"], 1000 / (1255 * 4))
        self.assertAlmostEqual(
            d["occupancy"]["achieved_occupancy"], 2100 / (1255 * 4))
        self.assertAlmostEqual(d["window"]["elapsed"], 801)
        # No-ready + long-scoreboard + barrier + icache + productive == active.
        total = sum(s["cycles"] for s in d["stalls"])
        self.assertAlmostEqual(total, 1255)
        # L1 hit rate flows through unchanged.
        self.assertAlmostEqual(d["memory"]["l1_hit_rate"], 0.75)
        self.assertAlmostEqual(d["memory"]["bytes_per_cycle"], (3840 + 1600) / 801)

    def test_per_cu_intervals_and_gaps(self) -> None:
        d = aurora_perf.derive(aurora_perf.load_trace(self.trace))
        cu0 = d["cus"][0]
        self.assertAlmostEqual(cu0["busy"], 301 + 281 + 101)
        self.assertAlmostEqual(cu0["idle"], 801 - 683)
        # Cycle stamps are inclusive, so the gaps are (401,420) and (701,800).
        self.assertEqual(cu0["gaps"], [(401.0, 420.0), (701.0, 800.0)])
        self.assertEqual(len(d["kernels"]), 2)

    def test_summary_json(self) -> None:
        code, out, _ = self._run("summary", self.trace, "--json")
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["schema"], aurora_perf.SCHEMA)
        self.assertIn("smsp__inst_executed", payload["metric_definitions"])
        self.assertAlmostEqual(payload["issue"]["issue_rate"], 1000 / 1255)

    def test_summary_text(self) -> None:
        code, out, _ = self._run("summary", self.trace)
        self.assertEqual(code, 0)
        self.assertIn("GPU Speed Of Light", out)
        self.assertIn("Achieved occupancy", out)
        self.assertIn("long_scoreboard", out)

    def test_kernel_report(self) -> None:
        code, out, _ = self._run("kernel", self.trace)
        self.assertEqual(code, 0)
        self.assertIn("Occupancy", out)
        self.assertIn("Top Hot PCs", out)
        self.assertIn("0x00000100", out)

    def test_html_and_chrome_trace(self) -> None:
        html = os.path.join(self.tmp.name, "report.html")
        chrome = os.path.join(self.tmp.name, "trace.chrome.json")
        code, out, err = self._run("timeline", self.trace, "--html", html,
                                   "--chrome-trace", chrome)
        self.assertEqual(code, 0, err)
        with open(html, encoding="utf-8") as fh:
            html_text = fh.read()
        self.assertIn("Aurora GPU profile", html_text)
        self.assertIn("const DATA =", html_text)
        self.assertIn("GPU idle gap", out)
        with open(chrome, encoding="utf-8") as fh:
            chrome_data = json.load(fh)
        cats = {e.get("cat") for e in chrome_data["traceEvents"]}
        self.assertIn("workgroup", cats)
        self.assertIn("kernel", cats)
        self.assertTrue(any(e.get("ph") == "C" for e in chrome_data["traceEvents"]))

    def test_missing_field_fails(self) -> None:
        data = synthetic_trace()
        del data["metrics"]["smsp__inst_executed"]
        with open(self.trace, "w", encoding="utf-8") as f:
            json.dump(data, f)
        code, out, err = self._run("summary", self.trace)
        self.assertEqual(code, 2)
        self.assertIn("missing field", err)
        self.assertEqual(out, "")

    def test_missing_top_level_fails(self) -> None:
        data = synthetic_trace()
        del data["workgroups"]
        with open(self.trace, "w", encoding="utf-8") as f:
            json.dump(data, f)
        code, _, err = self._run("summary", self.trace)
        self.assertEqual(code, 2)
        self.assertIn("workgroups", err)

    def test_inconsistent_workgroup_fails(self) -> None:
        data = synthetic_trace()
        data["workgroups"][0]["end"] = 10
        with open(self.trace, "w", encoding="utf-8") as f:
            json.dump(data, f)
        code, _, err = self._run("summary", self.trace)
        self.assertEqual(code, 2)
        self.assertIn("end", err)

    def test_workgroup_outside_window_fails(self) -> None:
        data = synthetic_trace()
        data["workgroups"][0]["end"] = 5000
        with open(self.trace, "w", encoding="utf-8") as f:
            json.dump(data, f)
        code, _, err = self._run("summary", self.trace)
        self.assertEqual(code, 2)
        self.assertIn("sim_cycles", err)

    def test_missing_file_fails(self) -> None:
        code, _, err = self._run("summary", os.path.join(self.tmp.name, "nope.json"))
        self.assertEqual(code, 2)
        self.assertIn("cannot read", err)

    def test_overflow_warning(self) -> None:
        data = synthetic_trace()
        data["meta"]["trace_overflow"] = True
        with open(self.trace, "w", encoding="utf-8") as f:
            json.dump(data, f)
        code, out, _ = self._run("summary", self.trace)
        self.assertEqual(code, 0)
        self.assertIn("trace overflowed", out)


if __name__ == "__main__":
    unittest.main()
