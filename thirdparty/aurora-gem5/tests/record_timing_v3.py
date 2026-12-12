#!/usr/bin/env python3
"""Record a gem5 ``--gpu-timing queued`` run into a V3 timing table.

The v3 workflow is: run the fit/held-out firmware through gem5, then record the
``TIMING <name> cycles=N`` lines next to the measured RTL counters.  This
helper does that bookkeeping and prints the per-kernel error table.  It is the
reproduction command for the numbers in ``timing_baseline_v3.json`` and
``holdout_baseline_v3.json``; the budget regression itself lives in
``tests/test_timing_v3.py`` and in the two run scripts.

Usage::

    python3 thirdparty/aurora-gem5/tests/record_timing_v3.py \
        build/gem5/timing/run.log \
        --baseline thirdparty/aurora-gem5/tests/timing_baseline_v3.json

    python3 thirdparty/aurora-gem5/tests/record_timing_v3.py \
        build/gem5/holdout-run/run.log \
        --baseline thirdparty/aurora-gem5/tests/holdout_baseline_v3.json \
        --holdout
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from timing_report import parse_log  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", help="gem5 timing log with TIMING lines")
    ap.add_argument("--baseline", required=True,
                    help="v3 fit or held-out JSON table to update")
    ap.add_argument("--holdout", action="store_true",
                    help="write PASS/WARN/FAIL status as in the held-out table")
    ap.add_argument("--bound", type=float, default=10.0,
                    help="fit-set regression bound in percent")
    ap.add_argument("--warn", type=float, default=15.0,
                    help="held-out FAIL boundary in percent")
    ap.add_argument("--out", default="",
                    help="output JSON (default: update --baseline in place)")
    args = ap.parse_args(argv)

    model = parse_log(Path(args.log).read_text(encoding="utf-8",
                                               errors="replace"))
    baseline_path = Path(args.baseline)
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    kernels = data.get("kernels", {})
    rows = (kernels.items() if isinstance(kernels, dict)
            else ((k["name"], k) for k in kernels))

    errors = []
    for name, kernel in rows:
        if name not in model:
            print(f"FAIL: {name} missing from {args.log}", file=sys.stderr)
            return 1
        modeled = int(model[name]["cycles"])
        actual = int(kernel["rtl_active_cycles"])
        error = (modeled - actual) / actual * 100.0
        kernel["modeled_cycles"] = modeled
        kernel["error_pct"] = round(error, 1)
        errors.append((name, actual, modeled, error))
        if args.holdout:
            if abs(error) <= args.bound:
                kernel["status"] = "PASS"
            elif abs(error) <= args.warn:
                kernel["status"] = "WARN"
            else:
                kernel["status"] = "FAIL"

    print("| kernel | RTL active | gem5 v3 | error |")
    print("|---|---:|---:|---:|")
    for name, actual, modeled, error in errors:
        print(f"| {name} | {actual} | {modeled} | {error:+.1f}% |")

    abs_errors = [abs(e) for _, _, _, e in errors]
    worst = max(abs_errors)
    worst_name = errors[abs_errors.index(worst)][0]
    mape = sum(abs_errors) / len(abs_errors)
    print()
    print(f"worst: {worst_name} {worst:.1f}%   MAPE: {mape:.1f}%")
    if args.holdout:
        passes = sum(1 for _, _, _, e in errors if abs(e) <= args.bound)
        warns = sum(1 for _, _, _, e in errors
                    if args.bound < abs(e) <= args.warn)
        fails = len(errors) - passes - warns
        print(f"kernels: {passes} PASS, {warns} WARN, {fails} FAIL")
        data["summary"] = {
            "pass": passes, "warn": warns, "fail": fails,
            "mean_absolute_error_pct": round(mape, 1),
            "worst_error_pct": round(errors[abs_errors.index(worst)][3], 1),
            "worst_kernel": worst_name,
        }
    else:
        data["summary"] = {
            "mean_absolute_error_pct": round(mape, 1),
            "worst_error_pct": round(errors[abs_errors.index(worst)][3], 1),
            "worst_kernel": worst_name,
        }

    out = Path(args.out) if args.out else baseline_path
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"recorded {out}")
    limit = args.warn if args.holdout else args.bound
    return 1 if worst > limit else 0


if __name__ == "__main__":
    raise SystemExit(main())
