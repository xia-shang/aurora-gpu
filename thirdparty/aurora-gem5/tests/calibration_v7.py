#!/usr/bin/env python3
"""Cross-engine calibration/holdout summary with explicit annotations (v7).

G2 of batch 14 asks for a single auditable calibration/holdout report across
CPU/CU, DMA, MCU, L2, DRAM, ROP and TMU, with fit/held-out error bounds, seed
stability and explicit fitted-vs-structural annotations.

This module is offline and stdlib-only.  It consumes only the checked-in
recorded-RTL tables already under ``thirdparty/aurora-gem5/tests/``:

* CPU/CU kernel hierarchy: ``timing_baseline_v3.json`` fit rows (non-legacy
  graphics/compute kernels only) and ``holdout_baseline_v3.json`` held-out
  rows;
* L2 event hierarchy and DRAM/controller contract: ``timing_baseline_v5.json``
  / ``timing_baseline_v5_coh.json``;
* ROP and TMU breadth: ``timing_baseline_v4.json``;
* CU/DMA/MCU engine and completion-queue anchors: the recorded fixture block
  inherited by ``timing_v6`` (structural, not cycle-fitted);
* seeded random integration stability: ``timing_v6`` seeded workloads with
  the recorded digest set (0..4), re-run deterministically.

The report never invents an error bound for structural parameters: those
components carry ``error_bound_pct: null`` and an explicit structural note.

Run::

    python3 thirdparty/aurora-gem5/tests/calibration_v7.py
    python3 thirdparty/aurora-gem5/tests/calibration_v7.py --json-out out.json
    python3 thirdparty/aurora-gem5/tests/calibration_v7.py --strict
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timing_v4  # noqa: E402
import timing_v5  # noqa: E402
import timing_v5_coh  # noqa: E402
import timing_v6  # noqa: E402

MODEL_VERSION = "g8calibration-v7"
HERE = Path(__file__).resolve().parent
BASELINE_V3 = HERE / "timing_baseline_v3.json"
BASELINE_H3 = HERE / "holdout_baseline_v3.json"
BASELINE_V4 = HERE / "timing_baseline_v4.json"
BASELINE_V5_COH = HERE / "timing_baseline_v5_coh.json"

# Non-legacy graphics/general-compute fit kernels only; legacy accelerator
# rows remain in the historical v3 table and are excluded from this report.
FIT_KERNELS = ("vecadd", "saxpy", "shared_reduce", "atomic_sum")
HOLDOUT_KERNELS = ("holdout_relu", "holdout_strided", "holdout_loop",
                   "holdout_two_wg", "holdout_smem")
EXPECTED_SEED_DIGESTS = {
    0: "47c93b49",
    1: "df32b677",
    2: "30bb8360",
    3: "f6e07a9f",
    4: "63735ca6",
}
ANNOTATION_POLICY = (
    "fitted = coefficients/parameters fitted on declared recorded-RTL fit "
    "rows with held-out rows excluded; exact_contract = deterministic "
    "accounting/contract checked exactly; structural = bounded simulator "
    "constant or fixture anchor with no claimed RTL cycle error bound."
)


# --------------------------------------------------------------- helpers


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_sources() -> dict:
    return {
        "v3": _load(BASELINE_V3),
        "h3": _load(BASELINE_H3),
        "v4": _load(BASELINE_V4),
        "v5_coh": _load(BASELINE_V5_COH),
    }


def _metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"count": 0, "mape_pct": 0.0, "worst_pct": 0.0,
                "worst": "", "mean_signed_pct": 0.0}
    errors = [float(r["error_pct"]) for r in rows]
    worst = max(rows, key=lambda r: abs(float(r["error_pct"])))
    return {
        "count": len(rows),
        "mape_pct": round(sum(abs(e) for e in errors) / len(errors), 4),
        "worst_pct": round(float(worst["error_pct"]), 4),
        "worst": str(worst.get("name", "")),
        "mean_signed_pct": round(sum(errors) / len(errors), 4),
    }


def _within(metrics: dict, bound_pct: float) -> bool:
    return abs(float(metrics["worst_pct"])) <= float(bound_pct)


# ------------------------------------------------------------- components


def evaluate_cpu_cu(v3: dict, h3: dict) -> dict:
    fit_rows = []
    seen_fit = set()
    for row in v3.get("kernels", []):
        if row.get("name") in FIT_KERNELS:
            fit_rows.append({
                "name": row["name"],
                "measured": int(row["rtl_active_cycles"]),
                "modeled": float(row["modeled_cycles"]),
                "error_pct": float(row["error_pct"]),
            })
            seen_fit.add(row["name"])
    hold_rows = []
    seen_hold = set()
    for name, row in sorted(h3.get("kernels", {}).items()):
        if name in HOLDOUT_KERNELS:
            hold_rows.append({
                "name": name,
                "measured": int(row["rtl_active_cycles"]),
                "modeled": float(row["modeled_cycles"]),
                "error_pct": float(row["error_pct"]),
                "status": row.get("status"),
            })
            seen_hold.add(name)
    fit = _metrics(fit_rows)
    hold = _metrics(hold_rows)
    budgets = v3.get("calibration", {}).get("budget_pct", {})
    fit_bound = float(budgets.get("fit", 10.0))
    hold_bound = float(budgets.get("held_out", 15.0))
    checks = {
        "fit_coverage_complete": seen_fit == set(FIT_KERNELS),
        "holdout_coverage_complete": seen_hold == set(HOLDOUT_KERNELS),
        "fit_within_bound": _within(fit, fit_bound),
        "holdout_within_bound": _within(hold, hold_bound),
        "legacy_rows_excluded": not (set(
            row.get("name", "") for row in v3.get("kernels", [])) &
            {"gemm_mma_f16", "gemm_mma", "coopmat_gemm_f16",
             "coopmat_gemm_int8"} & seen_fit),
    }
    return {
        "annotation": "fitted",
        "method": "recorded-table v3 queued kernel hierarchy; fit rows are "
                  "the non-legacy graphics/compute kernels, held-out rows "
                  "never used to choose the parameters",
        "source": "timing_baseline_v3.json + holdout_baseline_v3.json",
        "fit": fit,
        "holdout": hold,
        "fit_rows": fit_rows,
        "holdout_rows": hold_rows,
        "error_bound_pct": {
            "fit_worst_abs_pct": fit_bound,
            "holdout_worst_abs_pct": hold_bound,
        },
        "checks": checks,
        "ok": all(checks.values()),
    }


def evaluate_l2(data: dict) -> dict:
    l2, _mc = timing_v5_coh.validate_l2_and_controller(data)
    fitted = timing_v5_coh.fit_parameters(data["observations"])
    repro = timing_v5_coh.compare_parameters(data["parameters"], fitted)
    budgets = data.get("budgets", {}).get("l2_event_burst", {})
    fit = {
        "count": int(l2["fit"]["count"]),
        "mape_pct": round(float(l2["fit"]["mape_pct"]), 4),
        "worst_pct": round(float(l2["fit"]["worst_pct"]), 4),
        "worst": str(l2["fit"].get("worst", "")),
    }
    hold = {
        "count": int(l2["holdout"]["count"]),
        "mape_pct": round(float(l2["holdout"]["mape_pct"]), 4),
        "worst_pct": round(float(l2["holdout"]["worst_pct"]), 4),
        "worst": str(l2["holdout"].get("worst", "")),
    }
    fit_bound = float(budgets.get("fit_mape_pct", 3.0))
    hold_bound = float(budgets.get("holdout_mape_pct", 3.0))
    worst_bound = float(budgets.get("worst_pct", 4.0))
    checks = {
        "fit_mape_within_bound": fit["mape_pct"] <= fit_bound,
        "holdout_mape_within_bound": hold["mape_pct"] <= hold_bound,
        "fit_worst_within_bound": abs(fit["worst_pct"]) <= worst_bound,
        "holdout_worst_within_bound": abs(hold["worst_pct"]) <= worst_bound,
        "peak_outstanding_exact": bool(l2["peak_ok"]),
        "fit_parameters_reproducible": not repro,
    }
    return {
        "annotation": "fitted",
        "method": "recorded-RTL event-burst fit/held-out split "
                  "(L2 slices/ports/MSHRs, no held-out leak)",
        "source": "timing_baseline_v5_coh.json observations.l2_event_burst",
        "fit": fit,
        "holdout": hold,
        "error_bound_pct": {
            "fit_mape_pct": fit_bound,
            "holdout_mape_pct": hold_bound,
            "worst_abs_pct": worst_bound,
        },
        "fit_parameters_reproducible": not repro,
        "parameter_mismatches": repro,
        "checks": checks,
        "ok": all(checks.values()),
    }


def evaluate_dram(data: dict) -> dict:
    _l2, mc = timing_v5_coh.validate_l2_and_controller(data)
    rows = mc.get("rows", []) + mc.get("event_rows", [])
    params = timing_v5_coh.fit_parameters(data["observations"])
    repro = timing_v5_coh.compare_parameters(data["parameters"], params)
    checks = {
        "all_exact": bool(mc["all_exact"]),
        "row_count_exact": len(rows) == 11,
        "fit_parameters_reproducible": not repro,
    }
    return {
        "annotation": "exact_contract",
        "method": "recorded memory-controller contract; exact accounting "
                  "formula and latencies (also used as DRAM stage model)",
        "source": "timing_baseline_v5_coh.json observations.mem_controller",
        "fit": None,
        "holdout": None,
        "error_bound_pct": {
            "contract_error_pct": 0.0 if mc["all_exact"] else None,
            "row_count": len(rows),
        },
        "checks": checks,
        "ok": all(checks.values()),
        "structural_note": (
            "DRAM timing is bounded by the recorded controller/DRAM stage "
            "parameters; no PHY/protocol/refresh-bank parallelism is claimed."
        ),
    }


def evaluate_rop(v4: dict) -> dict:
    validation = timing_v4.validate_rop(
        v4["observations"]["rop"], v4["parameters"]["rop"])
    db = validation["default_bench"]
    fit_rows = [
        {"name": "fragment_path", "error_pct": float(db["fragment_error_pct"])},
        {"name": "clear", "error_pct": float(db["clear_error_pct"])},
    ]
    fit = _metrics(fit_rows)
    held = validation.get("clear_heldout") or {}
    hold_rows = []
    if held:
        hold_rows.append({
            "name": held.get("name", "clear_heldout"),
            "error_pct": float(held["error_pct"]),
        })
    hold = _metrics(hold_rows)
    budget = v4.get("budgets", {}).get("rop", {})
    worst_bound = float(budget.get("heldout_worst_pct", 10.0))
    checks = {
        "fit_rows_present": len(fit_rows) == 2,
        "heldout_present": bool(hold_rows),
        "heldout_within_bound": (
            bool(hold_rows) and _within(hold, worst_bound)),
        "wide_direction_ok": bool(validation["direction_ok"]),
        "wide_fallback_ok": bool(validation["fallback_ok"]),
    }
    return {
        "annotation": "fitted",
        "method": "recorded ROP fragment/clear throughput fit; held-out "
                  "multi-attachment clear row; wide/fallback direction checks",
        "source": "timing_baseline_v4.json observations.rop",
        "fit": fit,
        "holdout": hold,
        "error_bound_pct": {"heldout_worst_abs_pct": worst_bound},
        "checks": checks,
        "ok": all(checks.values()),
    }


def evaluate_tmu(v4: dict) -> dict:
    validation = timing_v4.validate_tmu(
        v4["observations"]["tmu_sampling"],
        v4["parameters"]["tmu_sampling"])
    fit = {
        "count": int(validation["fit"]["count"]),
        "mape_pct": round(float(validation["fit"]["mape_pct"]), 4),
        "worst_pct": round(float(validation["fit"]["worst_pct"]), 4),
        "worst": str(validation["fit"].get("worst", "")),
    }
    hold = {
        "count": int(validation["holdout"]["count"]),
        "mape_pct": round(float(validation["holdout"]["mape_pct"]), 4),
        "worst_pct": round(float(validation["holdout"]["worst_pct"]), 4),
        "worst": str(validation["holdout"].get("worst", "")),
    }
    budget = v4.get("budgets", {}).get("tmu_sampling", {})
    fit_bound = float(budget.get("fit_mape_pct", 2.0))
    hold_bound = float(budget.get("holdout_mape_pct", 10.0))
    worst_bound = float(budget.get("worst_pct", 10.0))
    checks = {
        "fit_rows_present": fit["count"] > 0,
        "holdout_rows_present": hold["count"] > 0,
        "fit_mape_within_bound": fit["mape_pct"] <= fit_bound,
        "holdout_mape_within_bound": hold["mape_pct"] <= hold_bound,
        "fit_worst_within_bound": abs(fit["worst_pct"]) <= worst_bound,
        "holdout_worst_within_bound": abs(hold["worst_pct"]) <= worst_bound,
    }
    return {
        "annotation": "fitted",
        "method": "recorded TMU line-read/fetch least-squares fit; held-out "
                  "anisotropy/final rows excluded from fit",
        "source": "timing_baseline_v4.json observations.tmu_sampling",
        "fit": fit,
        "holdout": hold,
        "error_bound_pct": {
            "fit_mape_pct": fit_bound,
            "holdout_mape_pct": hold_bound,
            "worst_abs_pct": worst_bound,
        },
        "checks": checks,
        "ok": all(checks.values()),
    }


def evaluate_engines(data: dict) -> dict:
    """CU/DMA/MCU engine profile annotations (structural, fixture-anchored)."""
    anchors = timing_v6.validate_engine_fixture_anchors(data)
    fx = timing_v6.RECORDED_ENGINE_FIXTURES
    cfg = timing_v6.engine_config_from_data(data)
    directed = timing_v6.run_scenario(cfg, timing_v6.directed_scenario_ops())
    cu = {
        "annotation": "structural",
        "method": "structural bounded engine FIFO/issue/in-flight/local "
                  "semantics; synthetic directed scenario invariants",
        "source": "timing_v6 directed scenario + recorded CU/default contracts",
        "fit": None,
        "holdout": None,
        "error_bound_pct": None,
        "structural_note": (
            "CU queue/wait/drain constants are structural, not cycle-fitted "
            "against CU microbench RTL rows; no RTL cycle error bound is "
            "claimed. The fitted kernel-level CPU/CU timing is reported in "
            "component 'cpu_cu'."
        ),
        "checks": {
            "directed_complete": bool(directed["checks"]["all_ok"]),
            "directed_deterministic": bool(directed["deterministic"]),
            "cu_peak_within_capacity": (
                directed["engines"]["cu"]["max_queue_occupancy"] <=
                cfg["engines"]["cu"]["queue_depth"]),
        },
    }
    cu["ok"] = all(cu["checks"].values())

    dma_fx = fx["dma"]
    dma = {
        "annotation": "structural",
        "method": "structural recorded DMA fixture anchors and bounded "
                  "two-queue ordering; not a fitted DMA transfer-cycle "
                  "equation",
        "source": "timing_v6 RECORDED_ENGINE_FIXTURES / docs/06-verification",
        "fit": None,
        "holdout": None,
        "error_bound_pct": None,
        "structural_note": (
            "DMA fixture counts (async cycles/bytes, two-queue order 0101, "
            "fault codes) are recorded anchors; no fitted DMA-stage error "
            "bound is claimed."
        ),
        "fixtures": {
            "async_cycles": dma_fx["async_cycles"],
            "async_completions": dma_fx["async_completions"],
            "async_copied_bytes": dma_fx["async_copied_bytes"],
            "mq_cycles": dma_fx["mq_cycles"],
            "mq_order": dma_fx["mq_order"],
            "mq_q1_fault": hex(dma_fx["mq_q1_fault"]),
            "mq_q0_fault": hex(dma_fx["mq_q0_fault"]),
        },
        "checks": {
            "fixture_anchor_ok": bool(anchors["ok"]),
            "dma_order_recorded": dma_fx["mq_order"] == "0101",
            "dma_directed_complete": bool(directed["checks"]["engine_dma_ok"]),
        },
    }
    dma["ok"] = all(dma["checks"].values())

    mcu_fx = fx["mcu"]
    cq_fx = fx["completion_queue"]
    mcu = {
        "annotation": "structural",
        "method": "structural recorded MCU/A2e completion-queue fixture "
                  "anchors and bounded completion/CQ event model; not "
                  "cycle-fitted",
        "source": "timing_v6 RECORDED_ENGINE_FIXTURES / docs/06-verification",
        "fit": None,
        "holdout": None,
        "error_bound_pct": None,
        "structural_note": (
            "MCU firmware stages/record widths are recorded anchors; the "
            "completion-queue writer is a bounded structural path, not a "
            "fitted MCU/CQ RTL error bound."
        ),
        "fixtures": {
            "mcu_fw_stages": mcu_fx["mcu_fw_stages"],
            "mcu_fw_cycles": mcu_fx["mcu_fw_cycles"],
            "a2d_cycles": mcu_fx["a2d_cycles"],
            "a2e_cycles": mcu_fx["a2e_cycles"],
            "a2g_cycles": mcu_fx["a2g_cycles"],
            "cq_depth": cq_fx["a2g_pending_fifo_depth"],
            "record_bytes": cq_fx["a2e_record_bytes"],
            "dword_writes_per_record": cq_fx["a2e_dword_writes_per_record"],
        },
        "checks": {
            "fixture_anchor_ok": bool(anchors["ok"]),
            "mcu_directed_complete": bool(
                directed["checks"]["engine_mcu_ok"]),
            "cq_directed_complete": bool(
                directed["checks"]["completion_queue_ok"]),
        },
    }
    mcu["ok"] = all(mcu["checks"].values())
    return {"cu_engine": cu, "dma": dma, "mcu": mcu}


# ---------------------------------------------------------- seed stability


def evaluate_seed_stability(data: dict,
                            seeds: tuple[int, ...] = (0, 1, 2, 3, 4)) -> dict:
    cfg = timing_v6.engine_config_from_data(data)
    rows = []
    all_ok = True
    for seed in seeds:
        ops = timing_v6.random_workload(seed, count=24)
        ops_repeat = timing_v6.random_workload(seed, count=24)
        workload_stable = ops == ops_repeat
        res = timing_v6.run_scenario(cfg, ops)
        # Reuse the v6 stable 32-bit FNV digest encoding for fixture parity.
        digest_input = json.dumps({
            "cycles": res["cycles"],
            "engines": res["engines"],
            "completion_queue": res["completion_queue"],
            "coherence_events": res["coherence_events"],
            "workload": res["workload"],
        }, sort_keys=True, separators=(",", ":"))
        h = 2166136261
        for b in digest_input.encode("utf-8"):
            h = ((h ^ b) * 16777619) & 0xFFFFFFFF
        digest = f"{h:08x}"
        expected = EXPECTED_SEED_DIGESTS.get(seed)
        ok = bool(
            workload_stable and res["checks"]["all_ok"] and
            res["deterministic"] and
            (expected is None or digest == expected))
        all_ok = all_ok and ok
        rows.append({
            "seed": int(seed),
            "ops": len(ops),
            "cycles": res["cycles"],
            "trace_events": res["trace_events"],
            "digest": digest,
            "fixture_digest": expected,
            "workload_stable": bool(workload_stable),
            "deterministic": bool(res["deterministic"]),
            "checks_ok": bool(res["checks"]["all_ok"]),
            "ok": ok,
        })
    return {
        "annotation": "structural_seeded_holdout",
        "method": "recorded v6 seeded random integration workloads (seeds "
                  "0..4); each seed is regenerated and rerun deterministically",
        "rows": rows,
        "seeds": len(rows),
        "unique_digests": len({row["digest"] for row in rows}),
        "all_ok": bool(all_ok and rows and
                       len({row["digest"] for row in rows}) == len(rows)),
    }


# ------------------------------------------------------------- validation


def validate_all(sources: dict | None = None,
                 seeds: tuple[int, ...] = (0, 1, 2, 3, 4)) -> dict:
    src = sources or load_sources()
    v5 = src["v5_coh"]
    components = {
        "cpu_cu": evaluate_cpu_cu(src["v3"], src["h3"]),
        "l2": evaluate_l2(v5),
        "dram": evaluate_dram(v5),
        "rop": evaluate_rop(src["v4"]),
        "tmu": evaluate_tmu(src["v4"]),
    }
    components.update(evaluate_engines(v5))
    seed_stability = evaluate_seed_stability(v5, seeds=seeds)
    fitted = sorted(name for name, c in components.items()
                    if c["annotation"] == "fitted")
    exact = sorted(name for name, c in components.items()
                   if c["annotation"] == "exact_contract")
    structural = sorted(name for name, c in components.items()
                        if c["annotation"] == "structural")
    all_ok = bool(
        all(c["ok"] for c in components.values()) and
        seed_stability["all_ok"])
    return {
        "model_version": MODEL_VERSION,
        "annotation_policy": ANNOTATION_POLICY,
        "evidence_policy": (
            "All observations come from checked-in recorded-RTL baselines "
            "(master 0f635fb and earlier recorded v3 tables); no new gem5 or "
            "RTL run is claimed. Structural components explicitly carry "
            "error_bound_pct=null."
        ),
        "components": components,
        "component_annotations": {
            "fitted": fitted,
            "exact_contract": exact,
            "structural": structural,
        },
        "seed_stability": seed_stability,
        "all_ok": all_ok,
    }


def check_budgets(validation: dict) -> list[str]:
    failures = []
    for name, comp in validation["components"].items():
        if not comp.get("ok"):
            failures.append(f"{name}: component validation failed")
    if not validation["seed_stability"].get("all_ok"):
        failures.append("seed_stability: seeded holdout failed")
    return failures


def format_report(validation: dict) -> None:
    for name, comp in validation["components"].items():
        fit = comp.get("fit")
        hold = comp.get("holdout")
        def fmt(m):
            if not m:
                return "-"
            return f"MAPE {m['mape_pct']:.2f}% worst {m['worst_pct']:+.2f}%"
        print(f"{name:10s} annotation={comp['annotation']:15s} "
              f"fit[{fmt(fit)}] hold[{fmt(hold)}] "
              f"bound={comp.get('error_bound_pct')} ok={comp['ok']}")
    ss = validation["seed_stability"]
    print(f"seed_stability seeds={ss['seeds']} "
          f"unique={ss['unique_digests']} ok={ss['all_ok']}")
    for row in ss["rows"]:
        print(f"  seed={row['seed']} cycles={row['cycles']} "
              f"digest={row['digest']} fixture={row['fixture_digest']} "
              f"ok={row['ok']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args(argv)
    validation = validate_all()
    failures = check_budgets(validation)
    if args.strict and failures:
        pass
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(validation, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    format_report(validation)
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print("PASS: v7 calibration/holdout report "
          "(fitted, exact-contract and structural annotations explicit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
