#!/usr/bin/env python3
"""Aurora GPU performance analyzer (``aurora-prof``).

Reads the JSON written by ``aurora_sim --perf-trace`` (schema
``aurora.perf.v1``) and renders Nsight-style reports:

* ``summary``  -- one-screen GPU dashboard (Nsight Compute "GPU Speed Of Light"
  style plus occupancy, scheduler and memory counters);
* ``timeline`` -- per-CU workgroup timeline with busy/idle gaps and a
  self-contained SVG/HTML timeline similar to Nsight Systems;
* ``kernel``   -- detailed kernel report with occupancy, issue utilization,
  stall breakdown, memory throughput, instruction mix and top hot PCs;
* ``all``      -- summary + kernel, optionally writing HTML and Chrome trace.

All numbers come from the RTL counters in ``docs/perf.md``.  Nothing is
sampled unless it is explicitly documented (the PC hotspot table uses exact
counts with an approximate replacement policy; see the docs).

Exit status is non-zero (2) when the input is missing required fields or is
internally inconsistent, so the tool can gate CI.

Usage::

    python3 tools/perf/aurora_perf.py summary build/perf/vecadd_perf.json
    tools/perf/aurora-prof timeline build/perf/triangle.json --html report.html
    tools/perf/aurora-prof kernel build/perf/triangle.json

The executable ``tools/perf/aurora-prof`` is a thin wrapper around this module.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Iterable, Sequence

SCHEMA = "aurora.perf.v1"

# Metric names follow NVIDIA Nsight Compute conventions.  The RTL definition of
# every counter is in docs/perf.md §2; keep this table in sync with the docs.
METRIC_DEFS: dict[str, str] = {
    "sm__cycles_active": "SM-cycles with a live workgroup (sum over CUs).",
    "sm__cycles_elapsed": "SM-cycles between the first workgroup start and the last end.",
    "sm__cycles_idle": "elapsed*num_cus - active (SM-cycles with no workgroup).",
    "smsp__inst_executed": "Warp instructions issued (one issue per CU per cycle max).",
    "smsp__issue_active": "Cycles in which an instruction was issued (single issue).",
    "smsp__issue_slots_available": "Cycles with a ready warp available to the scheduler.",
    "smsp__warps_active": "Warp-cycles with a non-exited warp (occupancy numerator).",
    "smsp__warps_launched": "warps_per_cu * dispatched workgroups.",
    "smsp__warp_issue_stalled_no_ready": "Cycles with no ready warp and no barrier wait.",
    "smsp__warp_issue_stalled_long_scoreboard": "Cycles in the memory state (LSU wait).",
    "smsp__warp_issue_stalled_barrier": "Cycles with no ready warp because of BAR.SYNC.",
    "smsp__warp_issue_stalled_icache": "Cycles waiting for an instruction-cache response.",
    "smsp__warp_issue_stalled_branch_resolving": "Structurally zero: branches resolve in one cycle.",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld": "L1D read requests accepted.",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st": "L1D write requests accepted.",
    "l1tex__t_requests_pipe_lsu_mem_global_op_atom": "L1D atomic requests accepted.",
    "l1tex__t_hit_rate_pipe_lsu": "L1D read hit rate (read hits / read requests).",
    "l1tex__t_mem_requests_pipe_lsu": "L1D -> memory requests (fills, write-through, atomics).",
    "l1tex__t_bytes_pipe_lsu": "Bytes moved between L1D and memory.",
    "l1tex__t_miss_count_pipe_lsu": "L1D read misses.",
    "l1tex__t_write_hit_count_pipe_lsu": "L1D write requests that hit a cached line.",
    "l1tex__t_sector_reads_pipe_lsu": "32-byte sectors touched by L1D reads.",
    "l1tex__t_sector_hits_pipe_lsu": "L1D read sectors that hit.",
    "l1tex__t_sector_misses_pipe_lsu": "L1D read sectors that missed.",
    "l1tex__t_evictions_pipe_lsu": "Valid L1D lines evicted by a fill.",
    "l1tex__t_mshr_allocs_pipe_lsu": "L1D MSHR fill allocations.",
    "l1tex__t_mshr_merges_pipe_lsu": "L1D misses merged into an in-flight fill.",
    "l1tex__t_mshr_full_cycles_pipe_lsu": "Cycles a L1D miss waited for an MSHR entry.",
    "l1tex__t_hit_under_miss_pipe_lsu": "L1D hits serviced while a fill was outstanding.",
    "l1tex__data_sets_pipe_lsu": "L1D set count.",
    "l1tex__data_ways_pipe_lsu": "L1D ways per set.",
    "l1tex__data_mshr_entries_pipe_lsu": "L1D MSHR fill entries.",
    "l1tex__data_sector_bytes_pipe_lsu": "L1D sector size in bytes.",
    "l1tex__data_line_bytes_pipe_lsu": "L1D line size in bytes.",
    "smsp__scoreboard_pending_cycles": "Sum of outstanding memory instructions per warp-cycle (per-warp scoreboard occupancy).",
    "smsp__scheduler_eligible_warp_cycles": "Sum of ready warps per scheduler cycle (eligible warp-cycles).",
    "l1tex__data_bank_conflicts_pipe_lsu": "Extra shared-memory bank cycles caused by warp-level bank conflicts.",
    "smsp__inst_fetch_requests": "L1I fetch requests.",
    "smsp__inst_fetch_hit_rate": "L1I fetch hit rate.",
    "smsp__inst_fetch_mem_requests": "L1I -> memory line fills.",
    "lts__t_requests": "Requests accepted by the shared L2 (external port when the L2 is disabled).",
    "lts__t_hit_count": "L2 read hits.",
    "lts__t_miss_count": "L2 read misses.",
    "lts__t_writebacks": "Dirty L2 lines written back.",
    "lts__t_sectors": "L2-external 32-byte sectors moved (bytes/32).",
    "dram__bytes_read": "Bytes read from external memory (full 64-byte fills; 4 for atomics).",
    "dram__bytes_write": "Strobed write-through bytes and full-line dirty writebacks.",
}

REQUIRED_TOP = ("meta", "config", "metrics", "cus", "workgroups")
REQUIRED_META = ("kernel", "grid", "block", "cycles", "sim_cycles")
REQUIRED_CONFIG = ("num_cus", "warps_per_cu")
REQUIRED_METRICS = (
    "sm__cycles_active",
    "sm__cycles_elapsed",
    "smsp__inst_executed",
    "smsp__issue_active",
    "smsp__issue_slots_available",
    "smsp__warps_active",
    "smsp__warp_issue_stalled_no_ready",
    "smsp__warp_issue_stalled_long_scoreboard",
    "smsp__warp_issue_stalled_barrier",
    "smsp__warp_issue_stalled_icache",
    "smsp__inst_executed_op_alu",
    "smsp__inst_executed_op_fp32",
    "smsp__inst_executed_op_lsu",
    "smsp__inst_executed_op_branch",
    "smsp__inst_executed_op_misc",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st",
    "l1tex__t_hit_rate_pipe_lsu",
    "l1tex__t_mem_requests_pipe_lsu",
    "l1tex__t_bytes_pipe_lsu",
    "lts__t_requests",
    "lts__t_sectors",
    "dram__bytes_read",
    "dram__bytes_write",
)

STALLS = (
    ("no_ready_warp", "smsp__warp_issue_stalled_no_ready"),
    ("long_scoreboard", "smsp__warp_issue_stalled_long_scoreboard"),
    ("barrier", "smsp__warp_issue_stalled_barrier"),
    ("icache", "smsp__warp_issue_stalled_icache"),
    ("branch_resolving", "smsp__warp_issue_stalled_branch_resolving"),
)

INSTRUCTION_MIX = (
    ("alu", "smsp__inst_executed_op_alu"),
    ("fp32", "smsp__inst_executed_op_fp32"),
    ("lsu", "smsp__inst_executed_op_lsu"),
    ("branch", "smsp__inst_executed_op_branch"),
    ("misc", "smsp__inst_executed_op_misc"),
    ("mma", "smsp__inst_executed_op_mma"),
    ("tex", "smsp__inst_executed_op_tex"),
    ("sys", "smsp__inst_executed_op_sys"),
)


class PerfDataError(Exception):
    """Raised when a trace cannot be analyzed."""


# ----------------------------------------------------------------- validation
def _num(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PerfDataError(f"{where}: expected a number, got {type(value).__name__}")
    return value


def _require(mapping: dict[str, Any], keys: Iterable[str], where: str) -> None:
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise PerfDataError(f"{where}: missing field(s): {', '.join(missing)}")


def load_trace(path: str) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except OSError as exc:
        raise PerfDataError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PerfDataError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PerfDataError("top level must be a JSON object")
    validate(data)
    return data


def validate(data: dict[str, Any]) -> None:
    _require(data, REQUIRED_TOP, "trace")
    if data.get("schema") not in (None, SCHEMA):
        raise PerfDataError(f"unsupported schema {data.get('schema')!r} (want {SCHEMA})")
    meta = data["meta"]
    config = data["config"]
    metrics = data["metrics"]
    if not isinstance(meta, dict) or not isinstance(config, dict) or not isinstance(metrics, dict):
        raise PerfDataError("meta/config/metrics must be objects")
    _require(meta, REQUIRED_META, "meta")
    _require(config, REQUIRED_CONFIG, "config")
    _require(metrics, REQUIRED_METRICS, "metrics")
    for key in REQUIRED_METRICS:
        _num(metrics[key], f"metrics.{key}")
    for key in ("grid", "block", "cycles", "sim_cycles"):
        _num(meta[key], f"meta.{key}")
    num_cus = int(_num(config["num_cus"], "config.num_cus"))
    warps = int(_num(config["warps_per_cu"], "config.warps_per_cu"))
    if num_cus <= 0 or warps <= 0:
        raise PerfDataError("config.num_cus and config.warps_per_cu must be positive")
    if not isinstance(data["cus"], list) or not data["cus"]:
        raise PerfDataError("cus must be a non-empty list")
    if not isinstance(data["workgroups"], list):
        raise PerfDataError("workgroups must be a list")
    sim_cycles = int(_num(meta["sim_cycles"], "meta.sim_cycles"))
    for i, wg in enumerate(data["workgroups"]):
        where = f"workgroups[{i}]"
        if not isinstance(wg, dict):
            raise PerfDataError(f"{where}: expected an object")
        _require(wg, ("wg", "cu", "start", "end"), where)
        cu = int(_num(wg["cu"], f"{where}.cu"))
        start = _num(wg["start"], f"{where}.start")
        end = _num(wg["end"], f"{where}.end")
        if cu < 0 or cu >= num_cus:
            raise PerfDataError(f"{where}.cu={cu} outside 0..{num_cus - 1}")
        if start < 0:
            raise PerfDataError(f"{where}.start must be >= 0")
        if end < start:
            raise PerfDataError(f"{where}: end {end} < start {start}")
        if sim_cycles > 0 and end > sim_cycles:
            raise PerfDataError(
                f"{where}: end {end} exceeds meta.sim_cycles {sim_cycles}")
    spans = data.get("api_spans")
    if spans is not None:
        if not isinstance(spans, list):
            raise PerfDataError("api_spans must be a list")
        for i, span in enumerate(spans):
            where = f"api_spans[{i}]"
            if not isinstance(span, dict):
                raise PerfDataError(f"{where}: expected an object")
            _require(span, ("name", "start", "end"), where)
            if _num(span["end"], f"{where}.end") < _num(span["start"], f"{where}.start"):
                raise PerfDataError(f"{where}: end < start")


# ------------------------------------------------------------------- deriving
def _merge(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def _gaps(merged: Sequence[tuple[float, float]], lo: float, hi: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    cur = lo
    for start, end in merged:
        if start > cur:
            out.append((cur, start))
        cur = max(cur, end)
    if hi > cur:
        out.append((cur, hi))
    return out


def _span(intervals: Sequence[tuple[float, float]]) -> float:
    return sum(end - start for start, end in intervals)


def derive(data: dict[str, Any]) -> dict[str, Any]:
    """Compute the derived Nsight-style report from raw counters."""
    meta = data["meta"]
    config = data["config"]
    metrics = data["metrics"]
    num_cus = int(config["num_cus"])
    warps = int(config["warps_per_cu"])

    span_start = float(meta.get("gpu_span_start", 0))
    span_end = float(meta.get("gpu_span_end", 0))
    if span_end <= span_start and data["workgroups"]:
        span_start = min(float(w["start"]) for w in data["workgroups"])
        span_end = max(float(w["end"]) for w in data["workgroups"])
    # Cycle stamps are inclusive on both ends (a workgroup launched at cycle
    # `start` and completed at cycle `end` occupies end-start+1 cycles), so the
    # GPU window is [start, end] inclusive as well. This keeps
    # sm__cycles_active <= elapsed*num_cus.
    has_wgs = bool(data["workgroups"])
    elapsed = (span_end - span_start + 1.0) if has_wgs and span_end >= span_start else 0.0
    if elapsed <= 0:
        # Fall back to the recorded grid lifetime so synthetic/empty traces
        # still report a meaningful denominator.
        elapsed = float(meta["cycles"])

    def m(key: str, default: float = 0.0) -> float:
        return float(metrics.get(key, default))

    active = m("sm__cycles_active")
    issued = m("smsp__inst_executed")
    issue_slots = m("smsp__issue_slots_available")
    warps_active = m("smsp__warps_active")
    issue_rate = issued / active if active > 0 else 0.0
    slot_util = issued / (active * warps) if active > 0 and warps > 0 else 0.0
    occupancy = warps_active / (active * warps) if active > 0 and warps > 0 else 0.0
    warps_active_avg = warps_active / active if active > 0 else 0.0

    stalls = []
    stall_total = 0.0
    for name, key in STALLS:
        cycles = m(key)
        stall_total += cycles
        stalls.append({
            "name": name,
            "metric": key,
            "cycles": cycles,
            "pct_active": (cycles / active * 100.0) if active > 0 else 0.0,
        })
    other = max(0.0, active - stall_total)
    stalls.append({
        "name": "issue_or_execute",
        "metric": "(active - stall cycles)",
        "cycles": other,
        "pct_active": (other / active * 100.0) if active > 0 else 0.0,
    })

    read_reqs = m("l1tex__t_requests_pipe_lsu_mem_global_op_ld")
    write_reqs = m("l1tex__t_requests_pipe_lsu_mem_global_op_st")
    hit_rate = m("l1tex__t_hit_rate_pipe_lsu")
    l1_bytes = m("l1tex__t_bytes_pipe_lsu")
    l1_mem_reqs = m("l1tex__t_mem_requests_pipe_lsu")
    dram_read = m("dram__bytes_read")
    dram_write = m("dram__bytes_write")
    mem_total = m("lts__t_requests")
    # Integrated shared L2 (absent from pre-G4 traces and synthetic fixtures).
    l2 = data.get("l2") or {}
    l2_enabled = bool(l2.get("enabled", False))
    l2_requests = l2.get("requests", mem_total)
    l2_reads = l2.get("reads", 0)
    l2_read_hits = l2.get("read_hits", m("lts__t_hit_count"))
    l2_read_misses = l2.get("read_misses", m("lts__t_miss_count"))
    l2_hit_rate = l2.get("read_hit_rate",
                        (l2_read_hits / l2_reads) if l2_reads else 0.0)
    l2_writebacks = l2.get("writebacks", m("lts__t_writebacks"))
    l2_atomics = l2.get("atomics", m("lts__t_atomics"))
    l2_sets = l2.get("sets", 0)
    l2_ways = l2.get("ways", 0)
    l2_mshr_entries = l2.get("mshr_entries", 0)
    l2_evictions = l2.get("evictions", 0)
    l2_mshr_allocs = l2.get("mshr_allocs", 0)
    l2_mshr_merges = l2.get("mshr_merges", 0)
    l2_mshr_full = l2.get("mshr_full", 0)
    l2_hit_under_miss = l2.get("hit_under_miss", 0)

    mix = []
    for name, key in INSTRUCTION_MIX:
        count = m(key)
        mix.append({
            "name": name, "metric": key, "count": count,
            "pct": (count / issued * 100.0) if issued > 0 else 0.0,
        })

    # Workgroups, kernels, per-CU busy/idle and gaps.
    wgs = data["workgroups"]
    kernels: dict[int, list[dict[str, Any]]] = {}
    for wg in wgs:
        kernels.setdefault(int(wg.get("kernel", 0)), []).append(wg)
    kernel_rows = []
    for kid in sorted(kernels):
        items = kernels[kid]
        kstart = min(float(w["start"]) for w in items)
        kend = max(float(w["end"]) for w in items)
        kernel_rows.append({
            "kernel": kid,
            "workgroups": len(items),
            "start": kstart,
            "end": kend,
            "duration": kend - kstart + 1.0,
        })
    kernel_rows.sort(key=lambda k: (k["start"], k["kernel"]))

    api_spans = []
    for span in data.get("api_spans") or []:
        api_spans.append({
            "name": str(span.get("name", "api")),
            "start": float(span["start"]),
            "end": float(span["end"]),
            "row": str(span.get("row", "API")),
        })

    cus = []
    for index in range(num_cus):
        cu_wgs = [w for w in wgs if int(w["cu"]) == index]
        # Half-open intervals: cycle stamps are inclusive.
        intervals = _merge([(float(w["start"]), float(w["end"]) + 1.0) for w in cu_wgs])
        busy = _span(intervals)
        idle = max(0.0, elapsed - busy)
        cu_raw = next((c for c in data["cus"] if int(c.get("cu", -1)) == index), {})
        cu_metrics = cu_raw.get("metrics", {}) if isinstance(cu_raw, dict) else {}
        cu_active = float(cu_metrics.get("sm__cycles_active", 0))
        cu_issued = float(cu_metrics.get("smsp__inst_executed", 0))
        cu_warps = float(cu_metrics.get("smsp__warps_active", 0))
        cus.append({
            "cu": index,
            "workgroups": len(cu_wgs),
            "busy": busy,
            "idle": idle,
            "busy_pct": (busy / elapsed * 100.0) if elapsed > 0 else 0.0,
            "cycles_active": cu_active,
            "issued": cu_issued,
            "issue_rate": (cu_issued / cu_active) if cu_active > 0 else 0.0,
            "occupancy": (cu_warps / (cu_active * warps)) if cu_active > 0 and warps > 0 else 0.0,
            "intervals": intervals,
            "gaps": _gaps(intervals, span_start, span_end + 1.0) if elapsed > 0 else [],
            "warp_issued": cu_raw.get("warp_issued", []) if isinstance(cu_raw, dict) else [],
            "pc_hist": cu_raw.get("pc_hist", []) if isinstance(cu_raw, dict) else [],
            "l1": cu_raw.get("l1", {}) if isinstance(cu_raw, dict) else {},
            "icache": cu_raw.get("icache", {}) if isinstance(cu_raw, dict) else {},
        })

    # Global GPU occupancy: union of all CU intervals (gaps are raster/ROP/API
    # time, or launch overhead between kernels).
    gpu_intervals = _merge([(float(w["start"]), float(w["end"]) + 1.0) for w in wgs])
    gpu_busy = _span(gpu_intervals)
    gpu_gaps = _gaps(gpu_intervals, span_start, span_end + 1.0) if elapsed > 0 else []

    # Top PCs, merged across CUs when the global table is absent.
    pc: dict[int, int] = {}
    for entry in data.get("pc_hist") or []:
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            pc[int(entry[0])] = pc.get(int(entry[0]), 0) + int(entry[1])
    if not pc:
        for cu in cus:
            for entry in cu.get("pc_hist", []):
                pc[int(entry[0])] = pc.get(int(entry[0]), 0) + int(entry[1])
    top_pcs = sorted(pc.items(), key=lambda kv: (-kv[1], kv[0]))[:20]

    return {
        "meta": dict(meta),
        "config": {"num_cus": num_cus, "warps_per_cu": warps,
                   "lanes": int(config.get("lanes", 32))},
        "window": {"start": span_start, "end": span_end, "elapsed": elapsed},
        "cycles": {
            "sm_active": active,
            "elapsed": elapsed,
            "idle": max(0.0, elapsed * num_cus - active),
            "active_pct": (active / (elapsed * num_cus) * 100.0)
            if elapsed > 0 and num_cus > 0 else 0.0,
        },
        "issue": {
            "inst_executed": issued,
            "issue_slots_available": issue_slots,
            "issue_rate": issue_rate,
            "issue_slot_utilization": slot_util,
            "issue_slot_utilization_pct": slot_util * 100.0,
            "warps_per_sm": warps,
        },
        "occupancy": {
            "warps_launched": m("smsp__warps_launched"),
            "warps_active": warps_active,
            "warps_active_avg": warps_active_avg,
            "achieved_occupancy": occupancy,
            "achieved_occupancy_pct": occupancy * 100.0,
        },
        "stalls": stalls,
        "memory": {
            "l1_read_reqs": read_reqs,
            "l1_write_reqs": write_reqs,
            "l1_hit_rate": hit_rate,
            "l1_mem_reqs": l1_mem_reqs,
            "l1_bytes": l1_bytes,
            "l1_sectors": l1_bytes / 32.0,
            "l1_read_misses": m("l1tex__t_miss_count_pipe_lsu"),
            "l1_sector_reads": m("l1tex__t_sector_reads_pipe_lsu"),
            "l1_sector_hits": m("l1tex__t_sector_hits_pipe_lsu"),
            "l1_sector_misses": m("l1tex__t_sector_misses_pipe_lsu"),
            "l1_evictions": m("l1tex__t_evictions_pipe_lsu"),
            "l1_mshr_allocs": m("l1tex__t_mshr_allocs_pipe_lsu"),
            "l1_mshr_merges": m("l1tex__t_mshr_merges_pipe_lsu"),
            "l1_mshr_full": m("l1tex__t_mshr_full_cycles_pipe_lsu"),
            "l1_hit_under_miss": m("l1tex__t_hit_under_miss_pipe_lsu"),
            "l1_sets": m("l1tex__data_sets_pipe_lsu"),
            "l1_ways": m("l1tex__data_ways_pipe_lsu"),
            "l1_mshr_entries": m("l1tex__data_mshr_entries_pipe_lsu"),
            "l2_requests": l2_requests,
            "l2_sectors": m("lts__t_sectors"),
            "l2_enabled": l2_enabled,
            "l2_lines": l2.get("lines", 0),
            "l2_line_bytes": l2.get("line_bytes", 0),
            "l2_read_hits": l2_read_hits,
            "l2_read_misses": l2_read_misses,
            "l2_hit_rate": l2_hit_rate,
            "l2_hit_rate_pct": l2_hit_rate * 100.0,
            "l2_writebacks": l2_writebacks,
            "l2_atomics": l2_atomics,
            "l2_mem_requests": l2.get("mem_requests", mem_total),
            "l2_flush_cycles": l2.get("flush_cycles", 0),
            "l2_sets": l2_sets,
            "l2_ways": l2_ways,
            "l2_mshr_entries": l2_mshr_entries,
            "l2_evictions": l2_evictions,
            "l2_mshr_allocs": l2_mshr_allocs,
            "l2_mshr_merges": l2_mshr_merges,
            "l2_mshr_full": l2_mshr_full,
            "l2_hit_under_miss": l2_hit_under_miss,
            "dram_bytes_read": dram_read,
            "dram_bytes_write": dram_write,
            "bytes_per_cycle": (dram_read + dram_write) / elapsed if elapsed > 0 else 0.0,
            "l1_hit_rate_pct": hit_rate * 100.0,
        },
        "scoreboard": {
            "pending_cycles": m("smsp__scoreboard_pending_cycles"),
            "pending_warps_avg": (m("smsp__scoreboard_pending_cycles") / active)
            if active > 0 else 0.0,
            "scheduler_eligible_warp_cycles": m("smsp__scheduler_eligible_warp_cycles"),
            "eligible_warps_avg": (m("smsp__scheduler_eligible_warp_cycles") / active)
            if active > 0 else 0.0,
        },
        "shared_memory": {
            "bank_conflicts": m("l1tex__data_bank_conflicts_pipe_lsu"),
        },
        "icache": {
            "requests": m("smsp__inst_fetch_requests"),
            "hits": m("smsp__inst_fetch_hits"),
            "hit_rate": m("smsp__inst_fetch_hit_rate"),
            "mem_requests": m("smsp__inst_fetch_mem_requests"),
            "bytes": m("smsp__inst_fetch_bytes"),
        },
        "instruction_mix": mix,
        "kernels": kernel_rows,
        "cus": cus,
        "gpu": {
            "busy": gpu_busy,
            "idle": max(0.0, elapsed - gpu_busy),
            "busy_pct": (gpu_busy / elapsed * 100.0) if elapsed > 0 else 0.0,
            "intervals": gpu_intervals,
            "gaps": gpu_gaps,
        },
        "top_pcs": [{"pc": pc, "count": cnt} for pc, cnt in top_pcs],
        "api_spans": api_spans,
        "workgroups": wgs,
        "trace_overflow": bool(meta.get("trace_overflow", False)),
    }


# --------------------------------------------------------------------- text
def _fmt(value: float, digits: int = 1) -> str:
    if value >= 1e9:
        return f"{value / 1e9:.2f}G"
    if value >= 1e6:
        return f"{value / 1e6:.2f}M"
    if value >= 1e3:
        return f"{value / 1e3:.2f}k"
    return f"{value:.{digits}f}"


def _bar(pct: float, width: int = 28) -> str:
    n = int(round(max(0.0, min(100.0, pct)) / 100.0 * width))
    return "#" * n + "." * (width - n)


def text_summary(d: dict[str, Any]) -> str:
    meta = d["meta"]
    lines = []
    lines.append(f"=== Aurora GPU summary: {meta['kernel']} ===")
    lines.append(
        f"grid {meta['grid']} block {meta['block']} | {d['config']['num_cus']} CU x "
        f"{d['config']['warps_per_cu']} warps x {d['config']['lanes']} lanes | "
        f"{len(d['workgroups'])} workgroups | {len(d['kernels'])} kernel(s)")
    lines.append(f"GPU window {d['window']['start']:.0f}..{d['window']['end']:.0f} "
                 f"cycles ({d['window']['elapsed']:.0f} cycles)")
    lines.append("")
    lines.append("GPU Speed Of Light")
    lines.append(f"  SM active            {_fmt(d['cycles']['sm_active'], 0):>10} SM-cycles "
                 f"({d['cycles']['active_pct']:5.1f}% of {_fmt(d['cycles']['elapsed'] * d['config']['num_cus'], 0)} available)")
    lines.append(f"  Issue rate           {d['issue']['issue_rate']:10.3f} warp-inst/cycle "
                 f"({d['issue']['issue_rate'] * 100:5.1f}% of 1/cycle)")
    lines.append(f"  Issue slot util      {d['issue']['issue_slot_utilization_pct']:9.1f}% "
                 f"(issued / (active x {d['issue']['warps_per_sm']} warps))")
    lines.append(f"  Achieved occupancy   {d['occupancy']['achieved_occupancy_pct']:9.1f}% "
                 f"({d['occupancy']['warps_active_avg']:.2f} active warps/SM of "
                 f"{d['issue']['warps_per_sm']})")
    lines.append(f"  Memory throughput    {d['memory']['bytes_per_cycle']:9.2f} bytes/cycle "
                 f"({_fmt(d['memory']['dram_bytes_read'], 0)} read + {_fmt(d['memory']['dram_bytes_write'], 0)} write)")
    lines.append("")
    lines.append("Warp state (share of SM-active cycles)")
    for stall in d["stalls"]:
        lines.append(f"  {stall['name']:<20} {_fmt(stall['cycles'], 0):>10}  "
                     f"{stall['pct_active']:5.1f}%  {_bar(stall['pct_active'])}")
    lines.append("")
    lines.append("Memory")
    lines.append(f"  L1D read requests    {_fmt(d['memory']['l1_read_reqs'], 0):>10}  "
                 f"hit rate {d['memory']['l1_hit_rate_pct']:.1f}%")
    lines.append(f"  L1D write requests   {_fmt(d['memory']['l1_write_reqs'], 0):>10}")
    lines.append(f"  L1D -> memory        {_fmt(d['memory']['l1_mem_reqs'], 0):>10} requests, "
                 f"{_fmt(d['memory']['l1_bytes'], 0)} bytes")
    lines.append(f"  L1D sectors          {_fmt(d['memory']['l1_sector_reads'], 0):>10} reads, "
                 f"{_fmt(d['memory']['l1_sector_hits'], 0)} hits, "
                 f"{_fmt(d['memory']['l1_sector_misses'], 0)} misses")
    lines.append(f"  L1D MSHR             {_fmt(d['memory']['l1_mshr_allocs'], 0):>10} allocs, "
                 f"{_fmt(d['memory']['l1_mshr_merges'], 0)} merges, "
                 f"{_fmt(d['memory']['l1_mshr_full'], 0)} full-stall cycles, "
                 f"{_fmt(d['memory']['l1_hit_under_miss'], 0)} hit-under-miss")
    if d["memory"]["l2_enabled"]:
        lines.append(f"  L2                   {_fmt(d['memory']['l2_requests'], 0):>10} requests, "
                     f"hit rate {d['memory']['l2_hit_rate_pct']:.1f}%, "
                     f"{_fmt(d['memory']['l2_writebacks'], 0)} writebacks, "
                     f"{d['memory']['l2_ways']}-way x {d['memory']['l2_sets']} sets")
        if d["memory"]["l2_mshr_allocs"]:
            lines.append(f"  L2 MSHR              {_fmt(d['memory']['l2_mshr_allocs'], 0):>10} allocs, "
                         f"{_fmt(d['memory']['l2_mshr_merges'], 0)} merges, "
                         f"{_fmt(d['memory']['l2_mshr_full'], 0)} full-stall cycles, "
                         f"{_fmt(d['memory']['l2_hit_under_miss'], 0)} hit-under-miss")
        lines.append(f"  External memory      {_fmt(d['memory']['dram_bytes_read'] + d['memory']['dram_bytes_write'], 0):>10} bytes, "
                     f"{_fmt(d['memory']['l2_sectors'], 0)} sectors")
    else:
        lines.append(f"  Top-level port       {_fmt(d['memory']['l2_requests'], 0):>10} requests, "
                     f"{_fmt(d['memory']['l2_sectors'], 0)} sectors")
    lines.append(f"  L1I                  {_fmt(d['icache']['requests'], 0):>10} requests, "
                 f"hit rate {d['icache']['hit_rate'] * 100:.1f}%")
    lines.append(f"  Scoreboard pending   {_fmt(d['scoreboard']['pending_cycles'], 0):>10} warp-cycles "
                 f"({d['scoreboard']['pending_warps_avg']:.2f} avg)")
    lines.append(f"  Scheduler eligible   {_fmt(d['scoreboard']['scheduler_eligible_warp_cycles'], 0):>10} warp-cycles "
                 f"({d['scoreboard']['eligible_warps_avg']:.2f} avg)")
    lines.append(f"  Shared bank conflicts{_fmt(d['shared_memory']['bank_conflicts'], 0):>10} extra cycles")
    lines.append("")
    lines.append("Instruction mix")
    for item in d["instruction_mix"]:
        if item["count"] or item["name"] in ("alu", "lsu", "branch"):
            lines.append(f"  {item['name']:<8} {_fmt(item['count'], 0):>10}  {item['pct']:5.1f}%")
    lines.append("")
    lines.append("Per-CU timeline")
    for cu in d["cus"]:
        lines.append(f"  CU{cu['cu']}  busy {_fmt(cu['busy'], 0):>9} / idle {_fmt(cu['idle'], 0):>9} "
                     f"({cu['busy_pct']:5.1f}% busy)  {cu['workgroups']} workgroups  "
                     f"occupancy {cu['occupancy'] * 100:5.1f}%  issue {cu['issue_rate']:.3f}/cycle")
        for gap in cu["gaps"][:8]:
            lines.append(f"       gap {gap[0]:.0f}..{gap[1]:.0f} "
                         f"({gap[1] - gap[0]:.0f} cycles)")
    lines.append("")
    lines.append("Kernels")
    for k in d["kernels"]:
        lines.append(f"  kernel {k['kernel']}: {k['duration']:.0f} cycles, "
                     f"{k['workgroups']} workgroups, {k['start']:.0f}..{k['end']:.0f}")
    if d["trace_overflow"]:
        lines.append("WARNING: on-chip workgroup trace overflowed; intervals are incomplete")
    return "\n".join(lines)


def text_kernel(d: dict[str, Any]) -> str:
    meta = d["meta"]
    lines = []
    lines.append("=" * 74)
    lines.append(f"Kernel: {meta['kernel']}   grid {meta['grid']} x block {meta['block']}")
    lines.append("=" * 74)
    lines.append("")
    lines.append("Section: GPU Speed Of Light")
    lines.append("-" * 74)
    lines.append(f"Duration (GPU window)  {d['window']['elapsed']:.0f} cycles")
    lines.append(f"SM active              {_fmt(d['cycles']['sm_active'], 0)} SM-cycles "
                 f"({d['cycles']['active_pct']:.1f}%)")
    lines.append(f"Compute (issue)        {d['issue']['issue_rate']:.3f} warp-inst/cycle "
                 f"({d['issue']['issue_rate'] * 100:.1f}% of peak)")
    lines.append(f"Memory throughput      {d['memory']['bytes_per_cycle']:.3f} bytes/cycle")
    lines.append(f"Grid lifetime          {meta['cycles']} cycles "
                 f"({meta.get('kernels', 0)} kernel(s), last {meta.get('last_kernel_cycles', 0)})")
    lines.append("")
    lines.append("Section: Occupancy")
    lines.append("-" * 74)
    lines.append(f"Warps launched         {_fmt(d['occupancy']['warps_launched'], 0)}")
    lines.append(f"Warps per SM (max)     {d['issue']['warps_per_sm']}")
    lines.append(f"Average active warps   {d['occupancy']['warps_active_avg']:.2f}")
    lines.append(f"Achieved occupancy     {d['occupancy']['achieved_occupancy_pct']:.1f}%")
    lines.append("")
    lines.append("Section: Scheduler")
    lines.append("-" * 74)
    lines.append(f"Issued instructions    {_fmt(d['issue']['inst_executed'], 0)}")
    lines.append(f"Issue slots available  {_fmt(d['issue']['issue_slots_available'], 0)} cycles with a ready warp")
    lines.append(f"Issue slot utilization {d['issue']['issue_slot_utilization_pct']:.1f}%")
    lines.append(f"Eligible warp-cycles   {_fmt(d['scoreboard']['scheduler_eligible_warp_cycles'], 0)} "
                 f"({d['scoreboard']['eligible_warps_avg']:.2f} ready warps/cycle)")
    lines.append(f"Scoreboard pending     {_fmt(d['scoreboard']['pending_cycles'], 0)} warp-cycles "
                 f"({d['scoreboard']['pending_warps_avg']:.2f} outstanding/cycle)")
    lines.append("")
    lines.append("Section: Warp State Statistics")
    lines.append("-" * 74)
    for stall in d["stalls"]:
        lines.append(f"{stall['name']:<24} {_fmt(stall['cycles'], 0):>10}  "
                     f"{stall['pct_active']:5.1f}%  {_bar(stall['pct_active'], 24)}")
    lines.append("")
    lines.append("Section: Memory Workload Analysis")
    lines.append("-" * 74)
    lines.append(f"L1D reads / writes     {_fmt(d['memory']['l1_read_reqs'], 0)} / "
                 f"{_fmt(d['memory']['l1_write_reqs'], 0)}")
    lines.append(f"L1D hit rate           {d['memory']['l1_hit_rate_pct']:.1f}%")
    lines.append(f"L1D memory traffic     {_fmt(d['memory']['l1_mem_reqs'], 0)} requests, "
                 f"{_fmt(d['memory']['l1_bytes'], 0)} bytes")
    if d["memory"]["l2_enabled"]:
        lines.append(f"L2 requests / hits     {_fmt(d['memory']['l2_requests'], 0)} / "
                     f"{_fmt(d['memory']['l2_read_hits'], 0)} "
                     f"({d['memory']['l2_hit_rate_pct']:.1f}% read hit)")
        lines.append(f"L2 writebacks          {_fmt(d['memory']['l2_writebacks'], 0)}")
    lines.append(f"Top-level traffic      {_fmt(d['memory']['l2_requests'], 0)} requests, "
                 f"{_fmt(d['memory']['l2_sectors'], 0)} sectors")
    lines.append(f"Bytes read / written   {_fmt(d['memory']['dram_bytes_read'], 0)} / "
                 f"{_fmt(d['memory']['dram_bytes_write'], 0)}")
    lines.append(f"L1I hit rate           {d['icache']['hit_rate'] * 100:.1f}% "
                 f"({_fmt(d['icache']['requests'], 0)} requests)")
    lines.append("")
    lines.append("Section: Instruction Mix")
    lines.append("-" * 74)
    for item in d["instruction_mix"]:
        lines.append(f"{item['name']:<8} {_fmt(item['count'], 0):>10}  {item['pct']:5.1f}%")
    lines.append("")
    lines.append("Section: Top Hot PCs (64-entry tagged table)")
    lines.append("-" * 74)
    if not d["top_pcs"]:
        lines.append("(no PC samples recorded)")
    for item in d["top_pcs"][:12]:
        pct = item["count"] / d["issue"]["inst_executed"] * 100 if d["issue"]["inst_executed"] else 0
        lines.append(f"PC 0x{item['pc']:08x}  {_fmt(item['count'], 0):>10} instructions  {pct:5.1f}%")
    lines.append("")
    lines.append("Section: Per-CU")
    lines.append("-" * 74)
    for cu in d["cus"]:
        lines.append(f"CU{cu['cu']}: {cu['workgroups']} WGs, busy {cu['busy_pct']:.1f}%, "
                     f"occupancy {cu['occupancy'] * 100:.1f}%, issue {cu['issue_rate']:.3f}/cycle")
    if d["trace_overflow"]:
        lines.append("")
        lines.append("WARNING: workgroup trace overflowed; durations incomplete")
    return "\n".join(lines)


def text_timeline(d: dict[str, Any], max_rows: int = 200) -> str:
    lines = []
    lo, hi = d["window"]["start"], d["window"]["end"]
    width = 64
    span = max(1.0, hi - lo)
    lines.append(f"=== GPU timeline: {d['meta']['kernel']} ({lo:.0f}..{hi:.0f} cycles) ===")
    if d["api_spans"]:
        lines.append("API row: " + ", ".join(
            f"{s['name']} {s['start']:.0f}..{s['end']:.0f}" for s in d["api_spans"]))
    else:
        lines.append("API row: (not captured; the Vulkan ICD can add api_spans)")
    lines.append("GPU row: " + "".join(
        "#" if any(a <= lo + (i + 0.5) * span / width < b for a, b in d["gpu"]["intervals"]) else "."
        for i in range(width)))
    for cu in d["cus"]:
        row = []
        for i in range(width):
            t = lo + (i + 0.5) * span / width
            ch = "."
            for a, b in cu["intervals"]:
                if a <= t < b:
                    ch = "#"
                    break
            row.append(ch)
        lines.append(f"CU{cu['cu']:<2}    " + "".join(row) +
                     f"  busy {cu['busy_pct']:.1f}% ({cu['workgroups']} WGs)")
    lines.append("")
    lines.append(f"Workgroups ({len(d['workgroups'])}):")
    for wg in d["workgroups"][:max_rows]:
        lines.append(f"  wg {wg['wg']:>4}  kernel {wg.get('kernel', 0):>2}  CU{wg['cu']}  "
                     f"[{wg['start']:>9} .. {wg['end']:>9}]  {wg['end'] - wg['start'] + 1:>7} cycles"
                     + ("  FAULT" if wg.get("fault") else ""))
    if len(d["workgroups"]) > max_rows:
        lines.append(f"  ... {len(d['workgroups']) - max_rows} more (see HTML/Chrome trace)")
    gaps = d["gpu"]["gaps"]
    if gaps:
        lines.append("")
        lines.append("GPU idle gaps (no workgroup resident):")
        for a, b in gaps[:20]:
            lines.append(f"  {a:.0f}..{b:.0f} ({b - a:.0f} cycles)")
    return "\n".join(lines)


def summary_json(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "meta": d["meta"],
        "window": d["window"],
        "cycles": d["cycles"],
        "issue": d["issue"],
        "occupancy": d["occupancy"],
        "stalls": d["stalls"],
        "memory": d["memory"],
        "icache": d["icache"],
        "instruction_mix": d["instruction_mix"],
        "kernels": d["kernels"],
        "cus": [{k: v for k, v in cu.items() if k not in ("pc_hist",)} for cu in d["cus"]],
        "top_pcs": d["top_pcs"],
        "gpu": {k: v for k, v in d["gpu"].items()},
        "api_spans": d["api_spans"],
        "trace_overflow": d["trace_overflow"],
        "metric_definitions": METRIC_DEFS,
    }


# --------------------------------------------------------------------- html
_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Aurora GPU profile -- __TITLE__</title>
<style>
  :root { color-scheme: dark; --bg:#12151c; --panel:#1a1f2b; --fg:#dce3f0;
          --muted:#8b95a8; --grid:#2a3140; --accent:#4cc9f0; --gap:#40232b; }
  * { box-sizing: border-box; }
  body { margin:0; padding:24px; background:var(--bg); color:var(--fg);
         font:13px/1.45 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; }
  h1 { font-size:18px; margin:0 0 4px; }
  h2 { font-size:14px; margin:22px 0 8px; color:var(--accent); }
  .muted { color:var(--muted); }
  .panel { background:var(--panel); border:1px solid var(--grid); border-radius:6px;
           padding:12px 14px; margin:10px 0; }
  table { border-collapse:collapse; min-width:360px; }
  td, th { padding:3px 10px 3px 0; text-align:left; font-weight:normal; }
  th { color:var(--muted); }
  td.num { text-align:right; font-variant-numeric:tabular-nums; }
  #timeline { width:100%; overflow-x:auto; }
  svg { display:block; }
  .axis { stroke:var(--grid); }
  .rowlabel { fill:var(--fg); }
  .wgre{ fill:#4cc9f0; stroke:#0b0e13; }
  .ker{ fill:#7b61ff; opacity:.9; }
  .api{ fill:#f9c74f; }
  .gap{ fill:var(--gap); }
  .legend span { display:inline-block; margin-right:14px; color:var(--muted); }
  .swatch { display:inline-block; width:10px; height:10px; border-radius:2px;
            margin-right:5px; vertical-align:middle; }
</style>
</head>
<body>
<h1>Aurora GPU profile &mdash; __TITLE__</h1>
<div class="muted">__SUBTITLE__</div>
<div class="panel">
  <h2>GPU Speed Of Light</h2>
  <table>
    <tr><th>Duration (GPU window)</th><td class="num">__ELAPSED__ cycles</td></tr>
    <tr><th>SM active</th><td class="num">__ACTIVE__ SM-cycles (__ACTIVE_PCT__%)</td></tr>
    <tr><th>Issue rate</th><td class="num">__ISSUE_RATE__ warp-inst/cycle (__ISSUE_PCT__%)</td></tr>
    <tr><th>Issue slot utilization</th><td class="num">__SLOT_UTIL__%</td></tr>
    <tr><th>Achieved occupancy</th><td class="num">__OCCUPANCY__% (__WARPS_AVG__ warps/SM)</td></tr>
    <tr><th>Memory throughput</th><td class="num">__BYTES_CYCLE__ bytes/cycle</td></tr>
    <tr><th>L1D hit rate</th><td class="num">__L1_HIT__%</td></tr>
  </table>
</div>
<div class="panel">
  <h2>Warp State Statistics</h2>
  <table>__STALLS__</table>
</div>
<div class="panel">
  <h2>Instruction Mix</h2>
  <table>__MIX__</table>
</div>
<div class="panel">
  <h2>Timeline (Nsight Systems style)</h2>
  <div class="legend">
    <span><i class="swatch" style="background:#f9c74f"></i>API</span>
    <span><i class="swatch" style="background:#7b61ff"></i>kernel</span>
    <span><i class="swatch" style="background:#4cc9f0"></i>workgroup</span>
    <span><i class="swatch" style="background:#40232b"></i>GPU gap</span>
  </div>
  <div id="timeline"></div>
  <div class="muted" id="hint"></div>
</div>
<script>
const DATA = __DATA__;
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
(function draw() {
  const d = DATA, lo = d.window.start, hi = d.window.end + 1;
  const span = Math.max(1, hi - lo);
  const W = 1180, L = 150, R = 20, top = 10, rh = 26;
  const rows = [];
  rows.push({label: d.api_spans.length ? "API" : "API (not captured)", kind: "api",
             spans: d.api_spans.map(s => ({
      start: s.start, end: s.end, label: s.name, cls: "api"}))});
  rows.push({label: "GPU kernels", kind: "kernel", spans: d.kernels.map(k => ({
      start: k.start, end: k.end, label: "kernel " + k.kernel +
      " (" + k.workgroups + " WGs)", cls: "ker"}))});
  for (const cu of d.cus) {
    rows.push({label: "CU" + cu.cu + " workgroups", kind: "wg",
      spans: d.workgroups.filter(w => w.cu === cu.cu).map(w => ({
        start: w.start, end: w.end,
        label: "wg " + w.wg + " kernel " + w.kernel + "\\n" +
               (w.end - w.start + 1) + " cycles", cls: "wgre"})),
      gaps: cu.gaps});
  }
  const H = top + rows.length * rh + 42;
  const svg = el("svg", {width: W, height: H, viewBox: "0 0 " + W + " " + H});
  document.getElementById("timeline").appendChild(svg);
  const x = t => L + (t - lo) / span * (W - L - R);
  // gaps row background
  for (const [a, b] of d.gpu.gaps) {
    el("rect", {x: x(a), y: top, width: Math.max(1, x(b) - x(a)),
                height: rows.length * rh, class: "gap", opacity: .35}, svg);
  }
  rows.forEach((row, i) => {
    const y = top + i * rh;
    el("text", {x: 0, y: y + 16, class: "rowlabel", "font-size": 12}, svg)
        .textContent = row.label;
    el("line", {x1: L, y1: y + rh - 3, x2: W - R, y2: y + rh - 3, class: "axis"}, svg);
    for (const s of row.spans) {
      if (s.end < s.start) continue;
      const r = el("rect", {x: x(s.start), y: y + 3, width: Math.max(1, x(s.end + 1) - x(s.start)),
                            height: rh - 9, rx: 2, class: s.cls}, svg);
      const t = el("title", {}, r);
      t.textContent = s.label + "\\n" + s.start.toFixed(0) + ".." + s.end.toFixed(0);
    }
    if (row.gaps) for (const [a, b] of row.gaps) {
      const r = el("rect", {x: x(a), y: y + 3, width: Math.max(1, x(b) - x(a)),
                            height: rh - 9, class: "gap"}, svg);
      el("title", {}, r).textContent = "idle " + (b - a).toFixed(0) + " cycles";
    }
  });
  const ay = top + rows.length * rh + 18;
  for (let i = 0; i <= 10; i++) {
    const t = lo + span * i / 10, xx = x(t);
    el("line", {x1: xx, y1: ay - 10, x2: xx, y2: ay - 4, class: "axis"}, svg);
    el("text", {x: xx, y: ay + 6, "font-size": 10, fill: "#8b95a8",
                "text-anchor": "middle"}, svg).textContent = Math.round(t);
  }
  el("text", {x: L, y: ay + 6, "font-size": 10, fill: "#8b95a8",
              "text-anchor": "end"}, svg).textContent = "cycle ";
  document.getElementById("hint").textContent =
    d.gpu.gaps.length + " GPU idle gap(s); hover blocks for workgroup details. " +
    "PC hotspots are a 64-entry tagged table, not PMU sampling.";
})();
</script>
</body>
</html>
"""


def render_html(d: dict[str, Any], data: dict[str, Any]) -> str:
    def pct(value: float) -> str:
        return f"{value:.1f}"

    payload = {
        "window": d["window"],
        "gpu": {"gaps": d["gpu"]["gaps"]},
        "kernels": d["kernels"],
        "cus": [{"cu": cu["cu"], "gaps": cu["gaps"]} for cu in d["cus"]],
        "workgroups": [
            {"wg": w["wg"], "cu": w["cu"], "kernel": w.get("kernel", 0),
             "start": w["start"], "end": w["end"], "fault": bool(w.get("fault"))}
            for w in d["workgroups"]],
        "api_spans": d["api_spans"],
    }
    encoded = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    meta = d["meta"]
    stall_rows = "\n".join(
        f"<tr><th>{s['name']}</th><td class='num'>{s['cycles']:.0f}</td>"
        f"<td class='num'>{s['pct_active']:.1f}%</td></tr>" for s in d["stalls"])
    mix_rows = "\n".join(
        f"<tr><th>{i['name']}</th><td class='num'>{i['count']:.0f}</td>"
        f"<td class='num'>{i['pct']:.1f}%</td></tr>" for i in d["instruction_mix"])
    subtitle = (f"grid {meta['grid']} block {meta['block']} | "
                f"{d['config']['num_cus']} CU x {d['config']['warps_per_cu']} warps | "
                f"{len(d['workgroups'])} workgroups | trace "
                f"{'OVERFLOWED' if d['trace_overflow'] else 'complete'}")
    return (_HTML
            .replace("__TITLE__", str(meta["kernel"]))
            .replace("__SUBTITLE__", subtitle)
            .replace("__ELAPSED__", f"{d['window']['elapsed']:.0f}")
            .replace("__ACTIVE__", f"{d['cycles']['sm_active']:.0f}")
            .replace("__ACTIVE_PCT__", pct(d["cycles"]["active_pct"]))
            .replace("__ISSUE_RATE__", f"{d['issue']['issue_rate']:.3f}")
            .replace("__ISSUE_PCT__", pct(d["issue"]["issue_rate"] * 100))
            .replace("__SLOT_UTIL__", pct(d["issue"]["issue_slot_utilization_pct"]))
            .replace("__OCCUPANCY__", pct(d["occupancy"]["achieved_occupancy_pct"]))
            .replace("__WARPS_AVG__", f"{d['occupancy']['warps_active_avg']:.2f}")
            .replace("__BYTES_CYCLE__", f"{d['memory']['bytes_per_cycle']:.2f}")
            .replace("__L1_HIT__", pct(d["memory"]["l1_hit_rate_pct"]))
            .replace("__STALLS__", stall_rows)
            .replace("__MIX__", mix_rows)
            .replace("__DATA__", encoded))


def chrome_trace(d: dict[str, Any]) -> dict[str, Any]:
    events: list[dict[str, Any]] = []

    def span_event(name: str, cat: str, start: float, end: float,
                   pid: int, tid: int, args: dict[str, Any] | None = None) -> None:
        ev = {"name": name, "cat": cat, "ph": "X", "ts": start,
              "dur": max(1.0, end - start + 1.0), "pid": pid, "tid": tid}
        if args:
            ev["args"] = args
        events.append(ev)

    for s in d["api_spans"]:
        span_event(s["name"], "api", s["start"], s["end"], 1, 0, {"row": s["row"]})
    if not d["api_spans"]:
        events.append({"name": "API trace not captured", "cat": "api", "ph": "i",
                       "ts": d["window"]["start"], "pid": 1, "tid": 0,
                       "s": "t"})
    for k in d["kernels"]:
        span_event(f"kernel {k['kernel']}", "kernel", k["start"], k["end"],
                   2, 0, {"workgroups": k["workgroups"]})
    for w in d["workgroups"]:
        span_event(f"wg {w['wg']}", "workgroup", w["start"], w["end"],
                   2, 1 + int(w["cu"]),
                   {"kernel": w.get("kernel", 0), "cu": w["cu"],
                    "fault": bool(w.get("fault"))})
    for gap in d["gpu"]["gaps"]:
        span_event("GPU idle", "gap", gap[0], gap[1], 2, 0)
    # Instantaneous counter snapshot. A real Nsight trace has a time series; the
    # RTL currently exposes a single end-of-run snapshot, so these are emitted
    # at ts 0 as counter events (clearly labelled in docs/perf.md).
    for name in ("smsp__inst_executed", "smsp__warp_issue_stalled_long_scoreboard",
                 "smsp__warp_issue_stalled_barrier", "dram__bytes_read",
                 "dram__bytes_write"):
        value = d["memory"] if name.startswith("dram") else None
        if name == "smsp__inst_executed":
            value = d["issue"]["inst_executed"]
        elif name == "smsp__warp_issue_stalled_long_scoreboard":
            value = next(s["cycles"] for s in d["stalls"] if s["name"] == "long_scoreboard")
        elif name == "smsp__warp_issue_stalled_barrier":
            value = next(s["cycles"] for s in d["stalls"] if s["name"] == "barrier")
        elif name == "dram__bytes_read":
            value = d["memory"]["dram_bytes_read"]
        elif name == "dram__bytes_write":
            value = d["memory"]["dram_bytes_write"]
        events.append({"name": name, "ph": "C", "ts": 0, "pid": 3, "tid": 0,
                       "args": {"value": value}})
    return {
        "traceEvents": events,
        "displayTimeUnit": "ns",
        "metadata": {
            "schema": SCHEMA,
            "kernel": d["meta"]["kernel"],
            "unit": "simulation cycle (ts/dur are cycles, not nanoseconds)",
        },
    }


# ---------------------------------------------------------------------- CLI
def _write(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("trace", help="aurora_sim --perf-trace JSON")
    parser.add_argument("--json", action="store_true",
                        help="emit machine-readable JSON on stdout")
    parser.add_argument("--html", metavar="PATH",
                        help="write a self-contained HTML/SVG timeline")
    parser.add_argument("--chrome-trace", metavar="PATH",
                        help="write a Chrome/Perfetto trace JSON")
    parser.add_argument("--top", type=int, default=12,
                        help="number of hot PCs to show (default 12)")
    parser.add_argument("--out", metavar="PATH",
                        help="write the text report to PATH as well as stdout")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aurora-prof",
        description="Aurora GPU performance analyzer (Nsight-style summary, "
                    "timeline and kernel reports).")
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_text in (
            ("summary", "GPU dashboard: utilization, occupancy, stalls, memory, per-CU"),
            ("timeline", "per-workgroup/per-CU timeline, gaps, HTML and Chrome trace"),
            ("kernel", "Nsight Compute-style kernel report (SOL, occupancy, hot PCs)"),
            ("all", "summary + kernel report, optionally HTML and Chrome trace")):
        sp = sub.add_parser(name, help=help_text)
        _common(sp)
    return p


def run(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        data = load_trace(args.trace)
        d = derive(data)
    except PerfDataError as exc:
        print(f"aurora-prof: {exc}", file=sys.stderr)
        return 2

    if args.html:
        _write(args.html, render_html(d, data))
        print(f"wrote HTML timeline {args.html}", file=sys.stderr)
    if args.chrome_trace:
        _write(args.chrome_trace, json.dumps(chrome_trace(d), indent=1) + "\n")
        print(f"wrote Chrome trace {args.chrome_trace}", file=sys.stderr)

    if args.command == "summary":
        if args.json:
            text = json.dumps(summary_json(d), indent=2)
        else:
            text = text_summary(d)
    elif args.command == "timeline":
        text = json.dumps(summary_json(d), indent=2) if args.json else text_timeline(d)
    elif args.command == "kernel":
        text = json.dumps(summary_json(d), indent=2) if args.json else text_kernel(d)
    else:  # all
        if args.json:
            text = json.dumps(summary_json(d), indent=2)
        else:
            text = text_summary(d) + "\n\n" + text_kernel(d)
    print(text)
    if args.out:
        _write(args.out, text + "\n")
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    sys.exit(main())
