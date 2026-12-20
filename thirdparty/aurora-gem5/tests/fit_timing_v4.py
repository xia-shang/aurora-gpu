#!/usr/bin/env python3
"""Recompute and verify the ``g8timing-v4-breadth`` parameter fit.

Reads the raw recorded-RTL observations in ``timing_baseline_v4.json`` and
recomputes every fitted parameter with the deterministic least-squares code
in ``timing_v4.py``.  No gem5, Verilator or RTL simulator is invoked and no
random numbers are used.

Usage::

    python3 thirdparty/aurora-gem5/tests/fit_timing_v4.py \
        [--baseline thirdparty/aurora-gem5/tests/timing_baseline_v4.json]
    python3 thirdparty/aurora-gem5/tests/fit_timing_v4.py --out /tmp/params-v4.json

Exit status is 0 when the checked-in parameters match the recomputed fit
within 1e-6 and the validation budgets pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timing_v4  # noqa: E402


def compare_parameters(stored: dict, fitted: dict,
                       keys: list[str] | None = None,
                       path: str = "") -> list[str]:
    """Return human-readable mismatches between stored and fitted params."""
    mismatches = []
    keys = list(stored) if keys is None else keys
    for key in keys:
        full = f"{path}.{key}" if path else key
        if key not in fitted:
            mismatches.append(f"{full}: missing from recomputed fit")
            continue
        a, b = stored[key], fitted[key]
        if isinstance(a, dict):
            mismatches.extend(compare_parameters(a, b, None, full))
        elif isinstance(a, bool) or isinstance(a, str):
            if a != b:
                mismatches.append(f"{full}: stored={a!r} fitted={b!r}")
        elif isinstance(a, (int, float)):
            if abs(float(a) - float(b)) > 1e-6:
                mismatches.append(
                    f"{full}: stored={a!r} fitted={b!r}")
        else:
            if a != b:
                mismatches.append(f"{full}: stored={a!r} fitted={b!r}")
    return mismatches


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default=str(timing_v4.DEFAULT_BASELINE))
    ap.add_argument("--out", default="",
                    help="write the recomputed parameters as JSON")
    ap.add_argument("--ignore-mismatch", action="store_true",
                    help="only report parameter mismatches (for refits)")
    args = ap.parse_args(argv)

    data = timing_v4.load_baseline(args.baseline)
    fitted = timing_v4.fit_parameters(data["observations"])
    mismatches = compare_parameters(data["parameters"], fitted)

    print("== recomputed parameters ==")
    print(json.dumps(fitted, indent=2))
    print()
    print("== checked-in parameter verification ==")
    if mismatches:
        for msg in mismatches:
            print(f"MISMATCH: {msg}")
    else:
        print("PASS: every checked-in parameter matches the recomputed fit")

    validation = timing_v4.validate_all(data)
    failures = timing_v4.check_budgets(validation, data["budgets"])
    print()
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
    else:
        print("PASS: validation budgets met")

    if args.out:
        payload = {
            "model_version": timing_v4.MODEL_VERSION,
            "parameters": fitted,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n",
                                  encoding="utf-8")
        print(f"wrote {args.out}")

    if failures:
        return 1
    if mismatches and not args.ignore_mismatch:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
