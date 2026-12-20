#!/usr/bin/env python3
"""Analytical breadth timing model v4 (`g8timing-v4-breadth`).

This module is a deterministic, pure-Python analytical/queued breadth model
for the architecture slices that landed after the v3 queued hierarchy
(docs/10-gem5.md §5.5):

* sliced/pipelined/banked L2 with the row-locality scheduler;
* the bounded external memory controller;
* opt-in sector-fill MSHR accounting;
* 64-bit shared-atomic and COPY/FILL traffic;
* TMU sampling throughput;
* ROP throughput / opt-in dual-lane cycle deltas;
* banked register-file/operand-collector cycle delta.

Every equation is driven by parameters fitted or derived from the checked-in
RTL evidence in ``timing_baseline_v4.json`` (docs/06-verification.md and
docs/perf.md).  The model is deliberately offline: the gem5 ``queued`` mode
and the functional L0 gate remain unchanged.  It does not claim cycle-accurate
DRAM, cache-coherence, graphics-pipeline or gem5 event-queue behaviour.

Run the validation report::

    python3 thirdparty/aurora-gem5/tests/timing_v4.py \
        [--baseline thirdparty/aurora-gem5/tests/timing_baseline_v4.json]

The script prints per-slice measured/model/error tables and exits non-zero
when a checked-in budget is exceeded.  ``fit_timing_v4.py`` recomputes the
least-squares parameters from the raw observations in the same JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

MODEL_VERSION = "g8timing-v4-breadth"
DEFAULT_BASELINE = Path(__file__).with_name("timing_baseline_v4.json")

# ------------------------------------------------------------------ helpers


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _pct(predicted: float, measured: float) -> float:
    if measured == 0:
        return 0.0 if predicted == 0 else 100.0
    return (predicted - measured) / measured * 100.0


def solve_normal(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve the normal equations by Gaussian elimination (partial pivot)."""
    if not a:
        return []
    rows = len(a)
    n = len(a[0])
    m = [[sum(a[k][i] * a[k][j] for k in range(rows)) for j in range(n)]
         + [sum(a[k][i] * b[k] for k in range(rows))]
         for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise ValueError("fit is rank-deficient")
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) \
            / m[r][r]
    return x


def linear_fit(rows: list[list[float]], targets: list[float]) -> list[float]:
    """Least-squares coefficients for y = sum(c_i * x_i), no intercept."""
    return solve_normal(rows, targets)


def intercept_fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Fit y = a + b*x; returns (a, b)."""
    a, b = solve_normal([[1.0, x] for x in xs], ys)
    return a, b


def linear_predict(coef: list[float], row: list[float]) -> float:
    return sum(c * v for c, v in zip(coef, row))


# --------------------------------------------------------------- L2 fabric


def l2_peak_outstanding(slices: int, pipe: bool, pipe_depth: int = 4,
                        requests: int = 15, wrapper_ids: int = 16) -> int:
    """Peak external transactions in flight for the slice/fabric profile.

    The wrapper has ``wrapper_ids`` request-id slots; each slice has at most
    ``pipe_depth`` pending external transactions.  The serial profile has a
    single-outstanding external port.
    """
    if slices < 1:
        raise ValueError("slices must be >= 1")
    if not pipe:
        return 1
    return min(requests, wrapper_ids, slices * pipe_depth)


def l2_burst_waves(slices: int, pipe: bool, pipe_depth: int = 4,
                   requests: int = 15, wrapper_ids: int = 16) -> int:
    peak = l2_peak_outstanding(slices, pipe, pipe_depth, requests,
                               wrapper_ids)
    return int(math.ceil(requests / max(1, peak)))


def l2_burst_cycles(slices: int, pipe: bool, params: dict,
                    pipe_depth: int = 4, requests: int = 15,
                    wrapper_ids: int = 16) -> float:
    if not pipe:
        return requests * float(params["serial_burst_per_request_cycles"])
    waves = l2_burst_waves(slices, pipe, pipe_depth, requests, wrapper_ids)
    return (float(params["burst_issue_cycles"])
            + waves * float(params["burst_wave_cycles"]))


def l2_random_cycles(slices: int, mode: str, params: dict) -> float:
    if slices < 1:
        raise ValueError("slices must be >= 1")
    if mode == "serial":
        return (float(params["serial_random_base_cycles"])
                + float(params["serial_random_marginal_cycles"]) / slices)
    if mode == "pipe_banked_qos":
        return (float(params["pipe_random_base_cycles"])
                + float(params["pipe_random_marginal_cycles"]) / slices)
    raise ValueError(f"unknown L2 random mode {mode!r}")


def l2_row_cycles(slices: int, scheduler: str, params: dict) -> float:
    if slices < 1:
        raise ValueError("slices must be >= 1")
    if scheduler not in ("round_robin", "row_first"):
        raise ValueError(f"unknown scheduler {scheduler!r}")
    qos = (float(params["qos_row_base_cycles"])
           + float(params["qos_row_marginal_cycles"]) / slices)
    if scheduler == "row_first":
        return qos
    waves = l2_burst_waves(slices, True, int(params["pipe_depth"]), 15,
                           int(params["wrapper_ext_ids"]))
    extra = (float(params["row_switch_base_cycles"])
             + float(params["row_switch_wave_cycles"]) * waves)
    return qos + extra


# --------------------------------------------------------- memory controller


def memctl_capability(p: dict) -> int:
    """Reconstruct the MEMCTL_CAP readonly word from RTL geometry."""
    return (
        (1 << 0)
        | (int(p["queue_depth"]) << 4)
        | (int(p["banks"]) << 8)
        | (int(p["lines_per_row"]) << 12)
        | (int(p["row_hit_cycles"]) << 16)
        | (int(p["row_miss_extra_cycles"]) << 20)
        | (int(p["line_bytes"]) // 16 << 28)
    )


def memctl_service_cycles(row_hits: int, row_misses: int,
                          p: dict) -> int:
    return (row_hits * int(p["row_hit_cycles"])
            + row_misses * (int(p["row_hit_cycles"])
                            + int(p["row_miss_extra_cycles"])))


def memctl_active_cycles(row_hits: int, row_misses: int,
                         p: dict) -> int:
    """Busy cycles = one grant cycle plus per-row service cycles."""
    overhead = int(p["active_overhead_cycles"])
    return (row_hits * (int(p["row_hit_cycles"]) + overhead)
            + row_misses * (int(p["row_hit_cycles"])
                            + int(p["row_miss_extra_cycles"]) + overhead))


def memctl_latency(row_hit: bool, p: dict) -> int:
    service = int(p["row_hit_cycles"])
    if not row_hit:
        service += int(p["row_miss_extra_cycles"])
    return service + int(p["latency_overhead_cycles"])


def memctl_refresh_active_cycles(refreshes: int, p: dict) -> int:
    return refreshes * int(p["refresh_cycles"])


# ----------------------------------------------------------- sector fill


def sector_fill_model(obs: dict) -> dict:
    """MSHR/sector accounting model for the opt-in 2-sector line contract."""
    fill_reqs = int(obs["fill_reqs"])
    fill_sectors = int(obs["fill_sectors"])
    installs = int(obs["installs"])
    replays = int(obs["replays"])
    partial = int(obs["partial_fills"])
    sectors = int(obs["sectors_per_line"])
    sector_bytes = int(obs["line_bytes"]) // sectors
    return {
        "installs_plus_replays": installs + replays,
        "fill_sectors": fill_sectors,
        "external_line_requests": fill_reqs,
        "external_line_bytes": fill_reqs * int(obs["line_bytes"]),
        "useful_sector_bytes": fill_sectors * sector_bytes,
        "mean_sectors_per_fill": fill_sectors / fill_reqs if fill_reqs else 0.0,
        "partial_fill_fraction": partial / fill_reqs if fill_reqs else 0.0,
        "replay_rate": replays / fill_reqs if fill_reqs else 0.0,
        "bounds_ok": (
            fill_reqs <= fill_sectors <= sectors * fill_reqs
            and partial <= fill_reqs
            and installs + replays == fill_sectors
        ),
    }


# --------------------------------------------------- atomics / COPY traffic


def smem_request_cycles(is_wide: bool, p: dict) -> int:
    return int(p["wide_request_cycles"] if is_wide
               else p["plain_request_cycles"])


def smem_total_cycles(plain_requests: int, wide_requests: int,
                      p: dict) -> int:
    return (plain_requests * smem_request_cycles(False, p)
            + wide_requests * smem_request_cycles(True, p))


def copy_operation_traffic(src: int, dst: int, size: int, is_fill: bool,
                           mode: int = 0, line_bytes: int = 64) -> dict:
    """Predict bytes, chunks, line reads and writes for one CopyEngine op."""
    if size < 0:
        raise ValueError("negative copy size")
    if size > 64 * 1024:
        raise ValueError("copy size exceeds the bounded 64 KiB contract")
    backward = bool(not is_fill and dst > src and dst < src + size
                    and mode & 0x4 == 0)
    pos = size if backward else 0
    reads = writes = chunks = 0
    while (pos < size) if not backward else (pos > 0):
        if backward:
            bwd_rem = min(line_bytes, pos)
            end_src = src + pos
            end_dst = dst + pos
            lim_src = ((end_src - 1) % line_bytes) + 1
            lim_dst = ((end_dst - 1) % line_bytes) + 1
            lim = lim_dst if is_fill else min(lim_src, lim_dst)
            chunk = min(lim, bwd_rem)
        else:
            fwd_rem = min(line_bytes, size - pos)
            src_addr = src + pos
            dst_addr = dst + pos
            lim_src = line_bytes - (src_addr % line_bytes)
            lim_dst = line_bytes - (dst_addr % line_bytes)
            lim = lim_dst if is_fill else min(lim_src, lim_dst)
            chunk = min(lim, fwd_rem)
        if chunk <= 0:
            raise ValueError("copy chunk calculation stalled")
        if not is_fill:
            reads += 1
        writes += 1
        chunks += 1
        pos = pos - chunk if backward else pos + chunk
    return {
        "reads": reads,
        "writes": writes,
        "copied_bytes": 0 if is_fill else size,
        "filled_bytes": size if is_fill else 0,
        "commands": 1,
        "chunks": chunks,
        "backward": backward,
    }


def copy_traffic(ops: list[dict], line_bytes: int = 64) -> dict:
    totals = {"reads": 0, "writes": 0, "copied_bytes": 0, "filled_bytes": 0,
              "commands": 0, "chunks": 0}
    for op in ops:
        r = copy_operation_traffic(
            int(op["src"]), int(op["dst"]), int(op["size"]),
            bool(op["is_fill"]), int(op.get("mode", 0)), line_bytes)
        for key in totals:
            totals[key] += r[key]
    return totals


# --------------------------------------------------------------- TMU model


def tmu_cycles(line_reads: int, texel_fetches: int, p: dict) -> float:
    return (float(p["line_read_cycles"]) * line_reads
            + float(p["texel_fetch_cycles"]) * texel_fetches
            + float(p["fixed_overhead_cycles"]))


# --------------------------------------------------------------- ROP model


def rop_fragment_path_cycles(fragments: int, p: dict) -> float:
    return float(p["fixed_job_overhead_cycles"]) + fragments * float(
        p["fragment_cycles"])


def rop_clear_cycles(clear_pixels: int, p: dict) -> float:
    return float(p["fixed_job_overhead_cycles"]) + clear_pixels * float(
        p["clear_pixel_cycles"])


# ------------------------------------------------------------- RF model


def rf_decode_cfg(cfg: int) -> dict:
    return {
        "banks": cfg & 0xF,
        "collector_entries": (cfg >> 4) & 0xF,
        "runtime_collector_enable": bool((cfg >> 8) & 1),
    }


def rf_cycles(default_cycles: int, p: dict) -> float:
    return float(default_cycles) - float(p["saved_cycles"])


# ------------------------------------------------------- fitting functions


def fit_parameters(obs: dict) -> dict:
    """Recompute every fitted parameter from the checked-in raw observations."""
    l2 = obs["l2_fabric"]
    fit_slices = l2["fit_split"]
    burst_pipe = [r for r in l2["burst_pipe"]
                  if int(r["slices"]) in fit_slices["burst"]]
    rows = []
    targets = []
    for r in burst_pipe:
        waves = l2_burst_waves(int(r["slices"]), True,
                               int(l2["pipe_depth"]),
                               int(l2["burst_requests"]),
                               int(l2["wrapper_ext_ids"]))
        rows.append([1.0, float(waves)])
        targets.append(float(r["cycles"]))
    issue, wave = linear_fit(rows, targets)
    serial_burst = [r for r in l2["burst_serial"]
                    if int(r["slices"]) in fit_slices["burst"]]
    serial_per_req = _mean([
        float(r["cycles"]) / float(l2["burst_requests"])
        for r in serial_burst
    ])

    def fit_inv_slice(entries: list[dict]) -> tuple[float, float]:
        xs = [1.0 / int(r["slices"]) for r in entries]
        ys = [float(r["cycles"]) for r in entries]
        return intercept_fit(xs, ys)

    ser_entries = [r for r in l2["serial_random"]
                   if int(r["slices"]) in fit_slices["serial_random"]]
    pipe_entries = [r for r in l2["pipe_random"]
                    if int(r["slices"]) in fit_slices["pipe_random"]]
    qos_entries = [r for r in l2["row_locality"]
                   if int(r["slices"]) in fit_slices["row"]]
    ser_base, ser_marg = fit_inv_slice(ser_entries)
    pipe_base, pipe_marg = fit_inv_slice(pipe_entries)
    qos_base, qos_marg = fit_inv_slice(
        [{"slices": r["slices"], "cycles": r["row_first_cycles"]}
         for r in qos_entries])
    # Row penalty model: rr - row_first = base + wave * waves, fitted on the
    # row-locality fit slices.
    row_rows = []
    row_targets = []
    for r in qos_entries:
        waves = l2_burst_waves(int(r["slices"]), True,
                               int(l2["pipe_depth"]),
                               int(l2["burst_requests"]),
                               int(l2["wrapper_ext_ids"]))
        extra = float(r["round_robin_cycles"]) - float(r["row_first_cycles"])
        row_rows.append([1.0, float(waves)])
        row_targets.append(extra)
    row_switch_base, row_switch_wave = linear_fit(row_rows, row_targets)

    tmu = obs["tmu_sampling"]
    fit_names = set(tmu["fit_split"]["fit"])
    fit_rows = [r for r in tmu["runs"] if r["name"] in fit_names]
    tmu_coef = linear_fit(
        [[float(r["line_reads"]), float(r["texel_fetches"]), 1.0]
         for r in fit_rows],
        [float(r["cycles"]) for r in fit_rows])

    rop = obs["rop"]
    default = rop["default_bench"]
    rop_params = {
        "fixed_job_overhead_cycles": 0.0,
        "fragment_cycles": (
            float(default["fragment_path_cycles"])
            / float(default["fragment_path_fragments"])),
        "clear_pixel_cycles": (
            float(default["clear_cycles"])
            / float(default["clear_pixels"])),
    }
    rf = obs["rf_banking"]
    return {
        "l2_fabric": {
            "burst_issue_cycles": issue,
            "burst_wave_cycles": wave,
            "serial_burst_per_request_cycles": serial_per_req,
            "serial_random_base_cycles": ser_base,
            "serial_random_marginal_cycles": ser_marg,
            "pipe_random_base_cycles": pipe_base,
            "pipe_random_marginal_cycles": pipe_marg,
            "qos_row_base_cycles": qos_base,
            "qos_row_marginal_cycles": qos_marg,
            "row_switch_base_cycles": row_switch_base,
            "row_switch_wave_cycles": row_switch_wave,
            "pipe_depth": int(l2["pipe_depth"]),
            "wrapper_ext_ids": int(l2["wrapper_ext_ids"]),
            "burst_requests": int(l2["burst_requests"]),
            "line_bytes": int(l2["line_bytes"]),
        },
        "mem_controller": {
            "queue_depth": 4,
            "banks": 4,
            "lines_per_row": 4,
            "row_hit_cycles": 2,
            "row_miss_extra_cycles": 4,
            "refresh_interval_cycles": 64,
            "refresh_cycles": 4,
            "aging_threshold_cycles": 8,
            "line_bytes": 64,
            "active_overhead_cycles": 1,
            "latency_overhead_cycles": 2,
        },
        "sector_fill": obs["sector_fill"]["params"],
        "atomic_copy_traffic": {
            "plain_request_cycles": 2,
            "wide_request_cycles": 4,
            "copy_line_bytes": 64,
        },
        "tmu_sampling": {
            "line_read_cycles": tmu_coef[0],
            "texel_fetch_cycles": tmu_coef[1],
            "fixed_overhead_cycles": tmu_coef[2],
        },
        "rop": rop_params,
        "rf_banking": {
            "saved_cycles": (
                int(rf["default_cycles"]) - int(rf["opt_in_cycles"])),
        },
    }


# ------------------------------------------------------------- validation


def _row_metrics(rows: list[dict], metric: str = "error_pct") -> dict:
    errors = [float(r[metric]) for r in rows]
    if not errors:
        return {"count": 0, "mape_pct": 0.0, "worst_pct": 0.0,
                "worst": ""}
    worst_row = max(rows, key=lambda r: abs(float(r[metric])))
    return {
        "count": len(rows),
        "mape_pct": _mean([abs(e) for e in errors]),
        "worst_pct": float(worst_row[metric]),
        "worst": worst_row.get("name", ""),
    }


def validate_l2(obs: dict, p: dict, fit: dict) -> dict:
    rows = []
    for r in obs["burst_pipe"]:
        slices = int(r["slices"])
        peak = l2_peak_outstanding(slices, True, int(obs["pipe_depth"]),
                                   int(obs["burst_requests"]),
                                   int(obs["wrapper_ext_ids"]))
        pred = l2_burst_cycles(slices, True, p, int(obs["pipe_depth"]),
                               int(obs["burst_requests"]),
                               int(obs["wrapper_ext_ids"]))
        rows.append({
            "group": "burst_pipe",
            "name": f"burst_pipe_s{slices}",
            "slices": slices,
            "fit": slices in fit["burst"],
            "measured": int(r["cycles"]),
            "predicted": pred,
            "error_pct": _pct(pred, int(r["cycles"])),
            "measured_peak": int(r["peak_outstanding"]),
            "predicted_peak": peak,
            "peak_ok": peak == int(r["peak_outstanding"]),
        })
    for r in obs["burst_serial"]:
        slices = int(r["slices"])
        pred = l2_burst_cycles(slices, False, p)
        rows.append({
            "group": "burst_serial",
            "name": f"burst_serial_s{slices}",
            "slices": slices,
            "fit": True,
            "measured": int(r["cycles"]),
            "predicted": pred,
            "error_pct": _pct(pred, int(r["cycles"])),
            "measured_peak": int(r["peak_outstanding"]),
            "predicted_peak": l2_peak_outstanding(slices, False),
            "peak_ok": l2_peak_outstanding(slices, False)
            == int(r["peak_outstanding"]),
        })
    for mode, key, split_key in (
        ("serial", "serial_random", "serial_random"),
        ("pipe_banked_qos", "pipe_random", "pipe_random"),
    ):
        for r in obs[key]:
            slices = int(r["slices"])
            pred = l2_random_cycles(slices, mode, p)
            rows.append({
                "group": key,
                "name": f"{key}_s{slices}",
                "slices": slices,
                "fit": slices in fit[split_key],
                "measured": int(r["cycles"]),
                "predicted": pred,
                "error_pct": _pct(pred, int(r["cycles"])),
            })
    for r in obs["row_locality"]:
        slices = int(r["slices"])
        for scheduler, key, group in (
            ("row_first", "row_first_cycles", "row_first"),
            ("round_robin", "round_robin_cycles", "round_robin"),
        ):
            pred = l2_row_cycles(slices, scheduler, p)
            rows.append({
                "group": group,
                "name": f"{group}_s{slices}",
                "slices": slices,
                "fit": slices in fit["row"],
                "measured": int(r[key]),
                "predicted": pred,
                "error_pct": _pct(pred, int(r[key])),
            })
    fit_rows = [r for r in rows if r["fit"]]
    hold_rows = [r for r in rows if not r["fit"]]
    peak_ok = all(r["peak_ok"] for r in rows if "peak_ok" in r)
    return {
        "rows": rows,
        "fit": _row_metrics(fit_rows),
        "holdout": _row_metrics(hold_rows),
        "all": _row_metrics(rows),
        "peak_ok": peak_ok,
    }


def validate_mem_controller(obs: dict, p: dict) -> dict:
    rows = []
    cap_pred = memctl_capability(p)
    rows.append({
        "name": "memctl_cap",
        "measured": int(obs["host_mmio"]["opt_in_cap"], 0)
        if isinstance(obs["host_mmio"]["opt_in_cap"], str)
        else int(obs["host_mmio"]["opt_in_cap"]),
        "predicted": cap_pred,
        "exact": cap_pred == int(obs["host_mmio"]["opt_in_cap"], 0)
        if isinstance(obs["host_mmio"]["opt_in_cap"], str)
        else cap_pred == int(obs["host_mmio"]["opt_in_cap"]),
    })
    for name, hit, miss in (
        ("row_hit", True, False), ("row_miss", False, True)
    ):
        pred = memctl_latency(hit, p)
        meas = int(obs["standalone"]["single_row_hit_latency"]
                   if hit else obs["standalone"]["single_row_miss_latency"])
        rows.append({"name": f"single_{name}_latency", "measured": meas,
                     "predicted": pred, "exact": pred == meas})
    st = obs["standalone"]
    active_pred = memctl_active_cycles(int(st["row_hits"]),
                                       int(st["row_misses"]), p)
    rows.append({"name": "standalone_active_cycles",
                 "measured": int(st["active_cycles"]),
                 "predicted": active_pred,
                 "exact": active_pred == int(st["active_cycles"])})
    ref_pred = memctl_refresh_active_cycles(int(st["refreshes"]), p)
    rows.append({"name": "standalone_refresh_active",
                 "measured": int(st["refresh_active_cycles"]),
                 "predicted": ref_pred,
                 "exact": ref_pred == int(st["refresh_active_cycles"])})
    rows.append({"name": "standalone_max_queue",
                 "measured": int(st["max_queue"]),
                 "predicted": int(p["queue_depth"]),
                 "exact": int(st["max_queue"]) == int(p["queue_depth"])})
    for r in obs["full_rtl"]:
        active = memctl_active_cycles(int(r["row_hits"]),
                                      int(r["row_misses"]), p)
        rows.append({"name": f"{r['name']}_active_cycles",
                     "measured": int(r["active_cycles"]),
                     "predicted": active,
                     "exact": active == int(r["active_cycles"])})
    return {
        "rows": rows,
        "all_exact": all(r["exact"] for r in rows),
    }


def validate_sector_fill(obs: dict, p: dict) -> dict:
    l1 = obs["l1"]
    model = sector_fill_model({
        "fill_reqs": l1["fill_reqs"],
        "fill_sectors": l1["fill_sectors"],
        "installs": l1["installs"],
        "replays": l1["replays"],
        "partial_fills": l1["partial_fills"],
        "sectors_per_line": p["sectors_per_line"],
        "line_bytes": p["line_bytes"],
    })
    return {
        "model": model,
        "l1_cycles": int(l1["cycles"]),
        "l1_checks": int(l1["checks"]),
        "l2_cycles": int(obs["l2"]["cycles"]),
        "l2_checks": int(obs["l2"]["checks"]),
        "contract_ok": (
            model["bounds_ok"]
            and int(p["sectors_per_line"]) == 2
            and int(p["line_bytes"]) == 64
            and int(obs["default_contracts"]["l1_cycles"]) == 410
            and int(obs["default_contracts"]["l1i_cycles"]) == 306
        ),
    }


def validate_atomic_copy(obs: dict, p: dict) -> dict:
    smem = obs["shared_atomics"]
    pred = smem_total_cycles(int(smem["plain_requests"]),
                             int(smem["wide_requests"]), p)
    expected_total = int(smem["plain_requests"]) + int(
        smem["wide_requests"])
    copy_model = copy_traffic(obs["copy"]["copy_ring_ops"],
                              int(p["copy_line_bytes"]))
    cobs = obs["copy"]["copy_ring"]
    copy_checks = {
        "commands": copy_model["commands"] == int(cobs["commands"]),
        "copied_bytes": copy_model["copied_bytes"] == int(
            cobs["copied_bytes"]),
        "filled_bytes": copy_model["filled_bytes"] == int(
            cobs["filled_bytes"]),
        "line_reads": copy_model["reads"] == int(cobs["line_reads"]),
        "line_writes": copy_model["writes"] == int(cobs["line_writes"]),
    }
    return {
        "shared_atomics": {
            "measured_cycles": int(smem["total_cycles"]),
            "predicted_cycles": pred,
            "error_cycles": pred - int(smem["total_cycles"]),
            "requests_ok": expected_total == int(smem["total_requests"]),
            "exact": pred == int(smem["total_cycles"]),
        },
        "copy": {
            "model": copy_model,
            "checks": copy_checks,
            "exact": all(copy_checks.values()),
        },
        "global_atomic_fixtures": obs["copy"].get("atomic_fixtures", []),
    }


def validate_tmu(obs: dict, p: dict) -> dict:
    fit_names = set(obs["fit_split"]["fit"])
    rows = []
    for r in obs["runs"]:
        pred = tmu_cycles(int(r["line_reads"]), int(r["texel_fetches"]), p)
        rows.append({
            "name": r["name"],
            "fit": r["name"] in fit_names,
            "measured": int(r["cycles"]),
            "predicted": pred,
            "error_pct": _pct(pred, int(r["cycles"])),
        })
    fit_rows = [r for r in rows if r["fit"]]
    hold_rows = [r for r in rows if not r["fit"]]
    return {
        "rows": rows,
        "fit": _row_metrics(fit_rows),
        "holdout": _row_metrics(hold_rows),
        "all": _row_metrics(rows),
    }


def validate_rop(obs: dict, p: dict) -> dict:
    default = obs["default_bench"]
    frag_pred = rop_fragment_path_cycles(
        int(default["fragment_path_fragments"]), p)
    clear_pred = rop_clear_cycles(int(default["clear_pixels"]), p)
    wide_rows = []
    for case in obs["wide_pairs"]:
        serial = int(case["serial_cycles"])
        wide = int(case["wide_cycles"])
        wide_rows.append({
            "name": case["name"],
            "serial_cycles": serial,
            "wide_cycles": wide,
            "saved_cycles": serial - wide,
            "speedup": serial / wide if wide else 0.0,
            "direction_ok": wide < serial,
        })
    fallback_rows = []
    for case in obs["wide_fallback"]:
        fallback_rows.append({
            "name": case["name"],
            "serial_cycles": int(case["serial_cycles"]),
            "wide_cycles": int(case["wide_cycles"]),
            "equal": int(case["serial_cycles"]) == int(case["wide_cycles"]),
        })
    clear_heldout = obs.get("clear_heldout", {})
    heldout = None
    if clear_heldout:
        pred = rop_clear_cycles(int(clear_heldout["clear_pixels"]), p)
        heldout = {
            "name": clear_heldout.get("name", "clear_heldout"),
            "measured": int(clear_heldout["cycles"]),
            "predicted": pred,
            "error_pct": _pct(pred, int(clear_heldout["cycles"])),
        }
    return {
        "default_bench": {
            "fragment_measured": int(default["fragment_path_cycles"]),
            "fragment_predicted": frag_pred,
            "fragment_error_pct": _pct(
                frag_pred, int(default["fragment_path_cycles"])),
            "clear_measured": int(default["clear_cycles"]),
            "clear_predicted": clear_pred,
            "clear_error_pct": _pct(clear_pred, int(default["clear_cycles"])),
        },
        "wide_pairs": wide_rows,
        "wide_fallback": fallback_rows,
        "clear_heldout": heldout,
        "direction_ok": all(r["direction_ok"] for r in wide_rows),
        "fallback_ok": all(r["equal"] for r in fallback_rows),
        "speedup_min": min(r["speedup"] for r in wide_rows),
        "speedup_max": max(r["speedup"] for r in wide_rows),
    }


def validate_rf(obs: dict, p: dict) -> dict:
    default = int(obs["default_cycles"])
    opt = int(obs["opt_in_cycles"])
    pred = rf_cycles(default, p)
    cfg = rf_decode_cfg(int(obs["opt_in_cfg"], 0)
                        if isinstance(obs["opt_in_cfg"], str)
                        else int(obs["opt_in_cfg"]))
    default_cfg = rf_decode_cfg(int(obs["default_cfg"], 0)
                                if isinstance(obs["default_cfg"], str)
                                else int(obs["default_cfg"]))
    return {
        "default_cycles": default,
        "opt_in_cycles": opt,
        "predicted_opt_in_cycles": pred,
        "saved_cycles": default - opt,
        "speedup": default / opt,
        "exact": pred == opt,
        "opt_cfg": cfg,
        "opt_cfg_ok": cfg == {"banks": 2, "collector_entries": 2,
                              "runtime_collector_enable": True},
        "default_cfg": default_cfg,
        "default_cfg_ok": default_cfg == {
            "banks": 1, "collector_entries": 0,
            "runtime_collector_enable": False},
        "counters_ok": (
            int(obs["counters"]["bank_conflicts"]) > 0
            and int(obs["counters"]["collector_issued"]) > 0
            and int(obs["counters"]["banked_writes"]) > 0
        ),
    }


def validate_all(data: dict) -> dict:
    obs = data["observations"]
    p = data["parameters"]
    return {
        "model_version": data["model_version"],
        "l2_fabric": validate_l2(obs["l2_fabric"], p["l2_fabric"],
                                 obs["l2_fabric"]["fit_split"]),
        "mem_controller": validate_mem_controller(obs["mem_controller"],
                                                  p["mem_controller"]),
        "sector_fill": validate_sector_fill(obs["sector_fill"],
                                            p["sector_fill"]),
        "atomic_copy_traffic": validate_atomic_copy(
            obs["atomic_copy_traffic"], p["atomic_copy_traffic"]),
        "tmu_sampling": validate_tmu(obs["tmu_sampling"],
                                     p["tmu_sampling"]),
        "rop": validate_rop(obs["rop"], p["rop"]),
        "rf_banking": validate_rf(obs["rf_banking"], p["rf_banking"]),
    }


def check_budgets(validation: dict, budgets: dict) -> list[str]:
    failures = []
    l2 = validation["l2_fabric"]
    b = budgets["l2_fabric"]
    if not l2["peak_ok"]:
        failures.append("l2_fabric: peak outstanding mismatch")
    for key, label in (("fit", "fit"), ("holdout", "holdout")):
        if l2[key]["mape_pct"] > float(b[f"{label}_mape_pct"]):
            failures.append(
                f"l2_fabric {label} MAPE {l2[key]['mape_pct']:.2f}% > "
                f"{b[f'{label}_mape_pct']}%")
        if abs(l2[key]["worst_pct"]) > float(b["worst_pct"]):
            failures.append(
                f"l2_fabric {label} worst {l2[key]['worst_pct']:+.2f}% > "
                f"+/-{b['worst_pct']}%")
    mem = validation["mem_controller"]
    if budgets["mem_controller"]["exact"] and not mem["all_exact"]:
        failures.append("mem_controller: an exact check failed")
    sec = validation["sector_fill"]
    if budgets["sector_fill"]["accounting_exact"] \
            and not sec["contract_ok"]:
        failures.append("sector_fill: accounting/contract check failed")
    at = validation["atomic_copy_traffic"]
    if budgets["atomic_copy_traffic"]["exact"]:
        if not at["shared_atomics"]["exact"]:
            failures.append("atomic_copy_traffic: shared atomic cycles mismatch")
        if not at["copy"]["exact"]:
            failures.append("atomic_copy_traffic: copy traffic mismatch")
    tmu = validation["tmu_sampling"]
    b = budgets["tmu_sampling"]
    for key, label in (("fit", "fit"), ("holdout", "holdout")):
        if tmu[key]["mape_pct"] > float(b[f"{label}_mape_pct"]):
            failures.append(
                f"tmu_sampling {label} MAPE {tmu[key]['mape_pct']:.2f}% > "
                f"{b[f'{label}_mape_pct']}%")
        if abs(tmu[key]["worst_pct"]) > float(b["worst_pct"]):
            failures.append(
                f"tmu_sampling {label} worst {tmu[key]['worst_pct']:+.2f}% > "
                f"+/-{b['worst_pct']}%")
    rop = validation["rop"]
    if not rop["direction_ok"]:
        failures.append("rop: wide pair direction check failed")
    if not rop["fallback_ok"]:
        failures.append("rop: wide fallback cycle equality failed")
    if rop["clear_heldout"] and abs(rop["clear_heldout"]["error_pct"]) > \
            float(budgets["rop"]["heldout_worst_pct"]):
        failures.append(
            f"rop clear held-out {rop['clear_heldout']['error_pct']:+.2f}% > "
            f"+/-{budgets['rop']['heldout_worst_pct']}%")
    rf = validation["rf_banking"]
    if not (rf["exact"] and rf["opt_cfg_ok"] and rf["default_cfg_ok"]
            and rf["counters_ok"]):
        failures.append("rf_banking: calibration/invariant check failed")
    return failures


def print_report(validation: dict) -> None:
    print(f"model: {validation['model_version']}")
    l2 = validation["l2_fabric"]
    print("\n== L2 slice/fabric/banked/QoS (cycles) ==")
    print("| case | fit | measured | predicted | error |")
    print("|---|---|---:|---:|---:|")
    for r in l2["rows"]:
        tag = "fit" if r["fit"] else "held-out"
        print(f"| {r['name']} | {tag} | {r['measured']} | "
              f"{r['predicted']:.1f} | {r['error_pct']:+.1f}% |")
    print(f"fit MAPE {l2['fit']['mape_pct']:.2f}% worst "
          f"{l2['fit']['worst_pct']:+.1f}% | held-out MAPE "
          f"{l2['holdout']['mape_pct']:.2f}% worst "
          f"{l2['holdout']['worst_pct']:+.1f}% | peak_ok={l2['peak_ok']}")

    mem = validation["mem_controller"]
    print("\n== Memory controller (exact contract) ==")
    print("| check | measured | predicted | exact |")
    print("|---|---:|---:|---|")
    for r in mem["rows"]:
        print(f"| {r['name']} | {r['measured']} | {r['predicted']} | "
              f"{r['exact']} |")
    print(f"all_exact={mem['all_exact']}")

    sec = validation["sector_fill"]
    print("\n== Sector-fill MSHR accounting ==")
    m = sec["model"]
    print(f"L1: {sec['l1_checks']} checks / {sec['l1_cycles']} cycles; "
          f"L2: {sec['l2_checks']} checks / {sec['l2_cycles']} cycles")
    print(f"installs+replays={m['installs_plus_replays']} "
          f"fill_sectors={m['fill_sectors']} "
          f"mean_sectors/fill={m['mean_sectors_per_fill']:.3f} "
          f"partial_fraction={m['partial_fill_fraction']:.3f} "
          f"replay_rate={m['replay_rate']:.3f} "
          f"bounds_ok={m['bounds_ok']} contract_ok={sec['contract_ok']}")
    print("note: external ABI stays one 64-byte line; recorded bench cycles "
          "are fixtures, not per-phase predictions")

    at = validation["atomic_copy_traffic"]
    print("\n== 64-bit shared atomics / COPY-FILL traffic ==")
    sa = at["shared_atomics"]
    print(f"shared atomics: measured {sa['measured_cycles']} cycles, "
          f"predicted {sa['predicted_cycles']} cycles, "
          f"exact={sa['exact']} requests_ok={sa['requests_ok']}")
    cm = at["copy"]
    print(f"copy traffic: model={cm['model']} checks={cm['checks']} "
          f"exact={cm['exact']}")
    for f in at["global_atomic_fixtures"]:
        if "cycles" in f:
            detail = f"{f['cycles']} cycles"
        else:
            detail = (f"sum={f.get('cycles_sum')} "
                      f"max={f.get('cycles_max')} cycles")
        print(f"fixture {f['name']}: {detail} ({f.get('note', '')})")

    tmu = validation["tmu_sampling"]
    print("\n== TMU sampling throughput ==")
    print("| run | fit | measured | predicted | error |")
    print("|---|---|---:|---:|---:|")
    for r in tmu["rows"]:
        tag = "fit" if r["fit"] else "held-out"
        print(f"| {r['name']} | {tag} | {r['measured']} | "
              f"{r['predicted']:.1f} | {r['error_pct']:+.2f}% |")
    print(f"fit MAPE {tmu['fit']['mape_pct']:.2f}% worst "
          f"{tmu['fit']['worst_pct']:+.2f}% | held-out MAPE "
          f"{tmu['holdout']['mape_pct']:.2f}% worst "
          f"{tmu['holdout']['worst_pct']:+.2f}%")

    rop = validation["rop"]
    db = rop["default_bench"]
    print("\n== ROP throughput / wide pair deltas ==")
    print(f"default fragment path: measured {db['fragment_measured']} "
          f"predicted {db['fragment_predicted']:.1f} "
          f"({db['fragment_error_pct']:+.2f}%)")
    print(f"default clear: measured {db['clear_measured']} predicted "
          f"{db['clear_predicted']:.1f} ({db['clear_error_pct']:+.2f}%)")
    if rop["clear_heldout"]:
        h = rop["clear_heldout"]
        print(f"{h['name']}: measured {h['measured']} predicted "
              f"{h['predicted']:.1f} ({h['error_pct']:+.2f}%)")
    for r in rop["wide_pairs"]:
        print(f"pair {r['name']}: serial={r['serial_cycles']} "
              f"wide={r['wide_cycles']} saved={r['saved_cycles']} "
              f"speedup={r['speedup']:.2f}x")
    for r in rop["wide_fallback"]:
        print(f"fallback {r['name']}: serial={r['serial_cycles']} "
              f"wide={r['wide_cycles']} equal={r['equal']}")
    print(f"direction_ok={rop['direction_ok']} "
          f"fallback_ok={rop['fallback_ok']} "
          f"speedup_range={rop['speedup_min']:.2f}x.."
          f"{rop['speedup_max']:.2f}x")

    rf = validation["rf_banking"]
    print("\n== Banked RF/collector cycle delta (single-kernel calibration) ==")
    print(f"default={rf['default_cycles']} opt-in={rf['opt_in_cycles']} "
          f"predicted={rf['predicted_opt_in_cycles']:.1f} "
          f"saved={rf['saved_cycles']} speedup={rf['speedup']:.3f}x "
          f"exact={rf['exact']} cfg_ok={rf['opt_cfg_ok']} "
          f"default_cfg_ok={rf['default_cfg_ok']} "
          f"counters_ok={rf['counters_ok']}")


def load_baseline(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("model_version") != MODEL_VERSION:
        raise ValueError(f"unexpected model_version {data.get('model_version')}")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--strict", action="store_true",
                    help="always exit non-zero on any budget failure")
    args = ap.parse_args(argv)
    data = load_baseline(args.baseline)
    validation = validate_all(data)
    print_report(validation)
    failures = check_budgets(validation, data["budgets"])
    print()
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print("PASS: g8timing-v4-breadth validation within budgets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
