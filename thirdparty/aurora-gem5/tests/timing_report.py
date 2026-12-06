#!/usr/bin/env python3
"""Check a calibrated-mode gem5 timing log against the RTL baseline.

Reads the ``TIMING <name> key=value ...`` lines printed by the timing
firmware and the measured RTL kernel-active cycles in ``timing_baseline.json``,
prints the calibration table and fails when any kernel is outside the stated
bound (default +/-10%, a regression bound on the measured set only).

Usage::

    python3 thirdparty/aurora-gem5/tests/timing_report.py \
        build/gem5/timing/run.log \
        [--baseline thirdparty/aurora-gem5/tests/timing_baseline.json] \
        [--rtl build/gem5/timing/rtl.json] \
        [--bound 10]

``--rtl`` overlays a live RTL measurement (the ``measure_rtl.py`` output)
onto the baseline's kernel table, so the same report checks model v2 against
the current RTL build instead of the recorded snapshot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_BASELINE = Path(__file__).with_name("timing_baseline.json")


def parse_log(text: str) -> dict[str, dict[str, int]]:
    rows: dict[str, dict[str, int]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("TIMING ") or line.startswith("TIMING PASS"):
            continue
        if line.startswith("TIMING FAIL"):
            continue
        parts = line.split()
        name = parts[1]
        values: dict[str, int] = {}
        for part in parts[2:]:
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            values[key] = int(value)
        rows[name] = values
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", help="gem5 run log with TIMING lines")
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--rtl", default="",
                    help="JSON with live rtl_active_cycles per kernel "
                         "(overrides the baseline's recorded values)")
    ap.add_argument("--bound", type=float, default=10.0,
                    help="maximum absolute relative error in percent")
    args = ap.parse_args(argv)

    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    model = parse_log(text)
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    kernels = list(baseline["kernels"])
    if args.rtl:
        live = json.loads(Path(args.rtl).read_text(encoding="utf-8"))
        live_kernels = live.get("kernels", live)
        for kernel in kernels:
            entry = live_kernels.get(kernel["name"])
            if entry is None:
                continue
            kernel["rtl_active_cycles"] = int(entry["rtl_active_cycles"])
            if "rtl_total_cycles" in entry and entry["rtl_total_cycles"]:
                kernel["rtl_total_cycles"] = int(entry["rtl_total_cycles"])

    print(f"model: {baseline['model_version']}  "
          f"RTL: {baseline['rtl_revision']}")
    if args.rtl:
        print(f"RTL source: live measurement {args.rtl}")
    print("parameters: "
          + ", ".join(f"{k}={v}" for k, v in
                      sorted(baseline["parameters"].items())))
    print()
    print("| kernel | RTL active | gem5 calibrated | error | RTL total |")
    print("|---|---:|---:|---:|---:|")

    failures = 0
    missing = 0
    for kernel in kernels:
        name = kernel["name"]
        rtl = kernel["rtl_active_cycles"]
        if name not in model:
            print(f"| {name} | {rtl} | MISSING | - | "
                  f"{kernel['rtl_total_cycles']} |")
            missing += 1
            continue
        got = model[name]["cycles"]
        error = (got - rtl) / rtl * 100.0
        print(f"| {name} | {rtl} | {got} | {error:+.1f}% | "
              f"{kernel['rtl_total_cycles']} |")
        if abs(error) > args.bound:
            failures += 1

    print()
    print(f"bound: +/-{args.bound:.1f}% on the measured kernel set")
    if missing:
        print(f"FAIL: {missing} kernel(s) missing from the gem5 log")
        return 1
    if failures:
        print(f"FAIL: {failures} kernel(s) outside the calibration bound")
        return 1
    print("PASS: every measured kernel is inside the calibrated bound")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
