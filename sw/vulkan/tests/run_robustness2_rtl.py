#!/usr/bin/env python3
"""Batch 14 P3 robustness2 compute+graphics RTL differential runner."""
from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 7200


def skip(msg: str):
    print(f"skip: {msg}")
    sys.exit(77)


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not executable")
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": "sim",
        "AURORA_SIM_TIMEOUT_MS": "900000",
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    log_path = os.path.join(outdir, "robustness2_rtl.log")
    with open(log_path, "w") as f:
        p = subprocess.run([test], env=env, stdout=f,
                           stderr=subprocess.STDOUT, timeout=TIMEOUT)
    log = open(log_path).read()
    failures = []
    if p.returncode != 0:
        failures.append(f"RTL run exit {p.returncode}")
    if "test_robustness2: PASS" not in log:
        failures.append("RTL run missing PASS")
    if "Aurora GPU (AISA SimBackend)" not in log:
        failures.append("RTL run did not use SimBackend")
    if "aurora-rtl: draw" not in log and "aurora-gfx-rtl: draw" not in log:
        failures.append("RTL run did not execute a graphics draw")
    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print("robustness2_rtl: PASS (compute+graphics robust2/robustImageAccess)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
