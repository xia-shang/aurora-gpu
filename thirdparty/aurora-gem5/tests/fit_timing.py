#!/usr/bin/env python3
"""Refit the calibrated timing coefficients from recorded RTL + gem5 runs.

Development tool for ``g8timing-v2``; committed so the ``timing_v2`` numbers
in ``timing_baseline_v2.json`` can be reproduced.  It does not run gem5 or the
RTL simulator: pass ``measure_rtl.py`` output (RTL stall-reason counters) and a
gem5 ``TIMING`` log (model instruction/line/word counters).

Two-stage fit:

1. The instruction-fetch term is measured directly from the RTL counters:
   ``smsp__warp_issue_stalled_icache`` is regressed on issued instructions and
   instruction-cache line misses.  That fixes ``timing_fetch_cost`` (RTL fetch
   latency per warp instruction) and ``timing_ic_miss_cost`` (extra cycles per
   L1I line miss) without touching the kernel-cycle target.
2. The remaining global/shared terms are least-squares fit to
   ``sm__cycles_active`` on the *fit* kernels only, with the verified
   structural terms held fixed: base 2 cycles/instruction (idle + execute on
   top of the measured 2-cycle fetch), 1 cycle per BAR.SYNC, 0 for
   control-flow and bank conflicts (the RTL exposes no branch-resolving stall
   and its bank probe never feeds the data path), and the v1 16-cycle MMA
   adder.  Relative-error weighting keeps the small kernels from being
   dominated by the large MMA kernels.

``--bound`` reports the linear-model residual; the checked-in parameters are
then verified with a real gem5 run (``run_gem5_timing.sh --model v2``).

Usage::

    python3 thirdparty/aurora-gem5/tests/fit_timing.py \
        --rtl build/gem5/timing-set/rtl-v2.json \
        --log build/gem5/timing-set/run-v2.log \
        --out build/gem5/timing-set/parameters-v2-fit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from timing_report import parse_log  # noqa: E402

#: Verified structural terms (see docs/10-gem5.md §5.4).  The constants are
#: measured from the RTL counters, not tuned on the kernel-cycle target.
INST_COST = 2        # idle + execute; the 2-cycle fetch is added separately
BARRIER_COST = 1     # RTL barrier-stall counter
MMA_COST = 16        # v1 MMA adder, kept: the fit set has only two MMAs each
CTRL_COST = 0        # no RTL branch-resolving stall counter
SHARED_BANK_MILLI = 0  # the RTL bank probe is observational only


def load_rtl(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("kernels", data)


def solve_normal(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting on the normal equations."""
    rows = len(a)
    n = len(a[0])
    m = [[sum(a[k][i] * a[k][j] for k in range(rows))
          for j in range(n)] + [sum(a[k][i] * b[k] for k in range(rows))]
         for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise SystemExit("error: fit is rank-deficient")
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


def nnls(a: list[list[float]], b: list[float],
         names: list[str]) -> dict[str, float]:
    """Small non-negative least squares by active-set projection."""
    n = len(names)
    x = [0.0] * n
    free = list(range(n))
    while free:
        fixed = [j for j in range(n) if j not in free]
        resid = [b[k] - sum(a[k][j] * x[j] for j in fixed)
                 for k in range(len(b))]
        sub_a = [[row[j] for j in free] for row in a]
        sol = solve_normal(sub_a, resid)
        bad = [j for j, v in zip(free, sol) if v < 0.0]
        if not bad:
            for j, v in zip(free, sol):
                x[j] = v
            break
        for j in bad:
            x[j] = 0.0
        free = [j for j in free if j not in bad]
    return dict(zip(names, x))


def two_var_fit(points: list[tuple[float, float, float]]) -> tuple[float, float]:
    """Fit y = a*x1 + b*x2 with a,b >= 0."""
    a = [[p[0], p[1]] for p in points]
    b = [p[2] for p in points]
    sol = nnls(a, b, ["a", "b"])
    return sol["a"], sol["b"]


FEATURES = ("gmem", "gatomic", "gmiss", "gwide", "gword", "swords")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rtl", required=True, help="measure_rtl.py output JSON")
    ap.add_argument("--log", required=True, help="gem5 TIMING run log")
    ap.add_argument("--out", default="", help="write the parameters JSON")
    ap.add_argument("--bound", type=float, default=10.0,
                    help="residual bound to report (default 10%%, informational)")
    args = ap.parse_args(argv)

    rtl = load_rtl(Path(args.rtl))
    model = parse_log(Path(args.log).read_text(encoding="utf-8",
                                               errors="replace"))
    names = [name for name in rtl if name in model]
    if len(names) < 6:
        raise SystemExit(f"error: only {len(names)} kernels in both inputs")

    # Stage 1: instruction-fetch / icache term from the RTL stall counter.
    fetch_points = []
    for name in names:
        metrics = rtl[name].get("metrics", {})
        issued = metrics.get("smsp__inst_executed")
        imisses = metrics.get("smsp__inst_fetch_mem_requests")
        fetch_stall = metrics.get("smsp__warp_issue_stalled_icache")
        if None in (issued, imisses, fetch_stall):
            raise SystemExit(f"error: {name}: RTL fetch counters missing")
        fetch_points.append((float(issued), float(imisses),
                             float(fetch_stall)))
    fetch_cost, ic_miss_cost = two_var_fit(fetch_points)

    # Stage 2: fit the global/shared terms, with the measured structural
    # terms held fixed and relative-error weighting.
    rows = []
    targets = []
    actuals = []
    for name in names:
        m = model[name]
        actual = float(rtl[name]["rtl_active_cycles"])
        rows.append([
            float(m.get("gmem", 0)),
            float(m.get("gatomic", 0)),
            float(m.get("gmisses", 0)),
            float(m.get("gwide", 0)) / 1000.0,
            float(m.get("gwords", 0)) / 1000.0,
            float(m.get("swords", 0)) / 1000.0,
        ])
        fixed = (INST_COST + fetch_cost) * float(m.get("insts", 0)) \
            + ic_miss_cost * float(m.get("imisses", 0)) \
            + BARRIER_COST * float(m.get("barriers", 0)) \
            + CTRL_COST * float(m.get("ctrl", 0)) \
            + MMA_COST * float(m.get("mma", 0)) \
            + SHARED_BANK_MILLI / 1000.0 * float(m.get("sconf", 0))
        targets.append(actual - fixed)
        actuals.append(actual)
    scaled = [[value / target for value in row]
              for row, target in zip(rows, targets)]
    one = [1.0] * len(rows)
    coef = nnls(scaled, one, list(FEATURES))

    params = {
        "timing_inst_cost": INST_COST,
        "timing_fetch_cost": max(0, round(fetch_cost)),
        "timing_ic_miss_cost": max(0, round(ic_miss_cost)),
        "timing_ctrl_cost": CTRL_COST,
        "timing_global_atomic": max(0, round(coef["gatomic"])),
        "timing_global_request_model": False,
        "timing_global_mem": max(0, round(coef["gmem"])),
        "timing_global_miss": max(0, round(coef["gmiss"])),
        "timing_global_hit": 0,
        "timing_global_word": 0,
        "timing_global_word_milli": max(0, round(coef["gword"])),
        "timing_global_store": 0,
        "timing_wide_store_word": 0,
        "timing_wide_store_word_milli": max(0, round(coef["gwide"])),
        "timing_shared_line": 0,
        "timing_shared_word": 0,
        "timing_shared_word_milli": max(0, round(coef["swords"])),
        "timing_shared_bank_milli": SHARED_BANK_MILLI,
        "timing_shared_banks": 32,
        "timing_mma_cost": MMA_COST,
        "timing_barrier_cost": BARRIER_COST,
        "timing_launch_overhead": 0,
        "timing_issue_slot_cost": 1,
        "timing_l1_lines": 256,
        "timing_l1_line_bytes": 64,
        "timing_l1_write_allocate": False,
        "timing_i_lines": 128,
        "timing_i_line_bytes": 64,
    }

    print("== stage 1: RTL instruction-fetch regression ==")
    print(f"  fetch cost/instruction = {fetch_cost:.3f} cycles")
    print(f"  icache miss cost       = {ic_miss_cost:.3f} cycles/line")
    print()
    print("== stage 2: relative least-squares coefficients ==")
    for key in FEATURES:
        print(f"  {key:8s} = {coef[key]:10.3f}")
    print()

    print("| kernel | RTL sm_active | linear model | error |")
    print("|---|---:|---:|---:|")
    worst = 0.0
    for name, row, target, actual in zip(names, rows, targets, actuals):
        pred = actual - target + sum(c * v for c, v in
                                     zip([coef[k] for k in FEATURES], row))
        err = (pred - actual) / actual * 100.0
        worst = max(worst, abs(err))
        print(f"| {name} | {actual:.0f} | {pred:.1f} | {err:+.1f}% |")
    print()
    print(f"worst linear residual: {worst:.1f}% (bound {args.bound:.1f}%)")

    if args.out:
        payload = {"model_version": "g8timing-v2-model-fit",
                   "parameters": params,
                   "fixed": {"inst_cost": INST_COST,
                             "barrier_cost": BARRIER_COST,
                             "mma_cost": MMA_COST,
                             "ctrl_cost": CTRL_COST,
                             "shared_bank_milli": SHARED_BANK_MILLI},
                   "source": {"rtl": str(args.rtl), "log": str(args.log)}}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n",
                                  encoding="utf-8")
        print(f"wrote {args.out}")

    print()
    print("parameters:")
    print(json.dumps(params, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
