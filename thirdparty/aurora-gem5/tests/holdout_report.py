#!/usr/bin/env python3
"""Compare the calibrated gem5 model with the RTL on the held-out kernels.

The gem5 side is the ``TIMING <name> cycles=N`` lines printed by the
holdout timing firmware.  The RTL side is measured live by
``run_gem5_holdout.sh`` with ``aurora_sim --perf`` and passed in as JSON
(``sm__cycles_active`` is the ``sm_active`` field, never the host-visible
``cycles=`` line).

Status bands (per-kernel absolute relative error):

* PASS: ``error <= --pass`` (default 10%)
* WARN: ``--pass < error <= --warn`` (default 10..15%)
* FAIL: ``error > --warn`` (default >15%)

A WARN is returned with exit code 0 and is printed in the summary; a FAIL is
exit code 1.  The V3 exit criterion is +/-15% kernel cycles, so the default
bound is that target and the 10% figure is the tighter regression band used
by the fit-set check.

Usage::

    python3 thirdparty/aurora-gem5/tests/holdout_report.py \\
        build/gem5/holdout-run/run.log \\
        --rtl build/gem5/holdout-run/rtl.json \\
        [--pass 10] [--warn 15] [--json-out build/gem5/holdout-run/report.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from timing_report import parse_log


def load_rtl(path: Path) -> dict[str, dict[str, int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    kernels = data.get("kernels", data)
    if not isinstance(kernels, dict):
        raise SystemExit(f"error: {path}: expected a 'kernels' object")
    return kernels


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", help="gem5 run log with TIMING lines")
    ap.add_argument("--rtl", required=True,
                    help="JSON with per-kernel RTL sm__cycles_active")
    ap.add_argument("--pass", dest="pass_bound", type=float, default=10.0,
                    help="PASS band, absolute relative error in percent")
    ap.add_argument("--warn", dest="warn_bound", type=float, default=15.0,
                    help="WARN band upper edge; above it is FAIL")
    ap.add_argument("--json-out", default="",
                    help="optional machine-readable report")
    args = ap.parse_args(argv)

    if args.warn_bound < args.pass_bound:
        print("error: --warn must be >= --pass", file=sys.stderr)
        return 2

    model = parse_log(Path(args.log).read_text(encoding="utf-8",
                                               errors="replace"))
    rtl = load_rtl(Path(args.rtl))

    rows = []
    for name, entry in rtl.items():
        actual = int(entry["rtl_active_cycles"])
        if name not in model:
            rows.append({
                "name": name,
                "rtl_active_cycles": actual,
                "modeled_cycles": None,
                "error_pct": None,
                "status": "MISSING",
            })
            continue
        modeled = int(model[name]["cycles"])
        error = (modeled - actual) / actual * 100.0
        if abs(error) <= args.pass_bound:
            status = "PASS"
        elif abs(error) <= args.warn_bound:
            status = "WARN"
        else:
            status = "FAIL"
        rows.append({
            "name": name,
            "rtl_active_cycles": actual,
            "rtl_total_cycles": entry.get("rtl_total_cycles"),
            "modeled_cycles": modeled,
            "error_pct": error,
            "status": status,
        })

    print("| kernel | RTL sm__cycles_active | gem5 calibrated | error | status |")
    print("|---|---:|---:|---:|---|")
    for row in rows:
        if row["modeled_cycles"] is None:
            print(f"| {row['name']} | {row['rtl_active_cycles']} | "
                  f"MISSING | - | {row['status']} |")
        else:
            print(f"| {row['name']} | {row['rtl_active_cycles']} | "
                  f"{row['modeled_cycles']} | {row['error_pct']:+.1f}% | "
                  f"{row['status']} |")

    measured = [r for r in rows if r["error_pct"] is not None]
    missing = [r for r in rows if r["error_pct"] is None]
    if measured:
        errors = [r["error_pct"] for r in measured]
        abs_errors = [abs(e) for e in errors]
        worst = max(abs_errors)
        worst_row = measured[abs_errors.index(worst)]
        mean = sum(errors) / len(errors)
        mape = sum(abs_errors) / len(abs_errors)
        passes = sum(1 for r in measured if r["status"] == "PASS")
        warns = sum(1 for r in measured if r["status"] == "WARN")
        fails = sum(1 for r in measured if r["status"] == "FAIL")
    else:
        worst = worst_row = None
        mean = mape = 0.0
        passes = warns = fails = 0

    print()
    print(f"bands: PASS <= {args.pass_bound:.1f}%  "
          f"WARN <= {args.warn_bound:.1f}%  FAIL > {args.warn_bound:.1f}%")
    if measured and worst_row is not None:
        print(f"worst: {worst_row['name']} {worst_row['error_pct']:+.1f}%")
        print(f"mean signed error: {mean:+.1f}%   "
              f"mean absolute error: {mape:.1f}%")
    print(f"kernels: {passes} PASS, {warns} WARN, {fails} FAIL, "
          f"{len(missing)} MISSING")

    if args.json_out:
        out = {
            "set": "holdout",
            "bands": {"pass_pct": args.pass_bound,
                      "warn_pct": args.warn_bound},
            "worst_error_pct": worst,
            "worst_kernel": worst_row["name"] if worst_row else None,
            "mean_error_pct": mean,
            "mean_absolute_error_pct": mape,
            "kernels": rows,
        }
        Path(args.json_out).write_text(
            json.dumps(out, indent=2) + "\n", encoding="utf-8")

    if missing:
        print(f"FAIL: {len(missing)} kernel(s) missing from the gem5 log")
        return 1
    if fails:
        print(f"FAIL: {fails} held-out kernel(s) outside the "
              f"+/-{args.warn_bound:.1f}% V3 target")
        return 1
    if warns:
        print(f"WARN: {warns} held-out kernel(s) outside the "
              f"+/-{args.pass_bound:.1f}% regression band but inside the "
              f"+/-{args.warn_bound:.1f}% V3 target")
        return 0
    print(f"PASS: every held-out kernel is inside +/-{args.pass_bound:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
