#!/usr/bin/env python3
"""Batch 14 X4 bounded dynamic viewport/scissor + state matrix RTL differential.

Runs ``test_dynamic_state`` on the host RefBackend and RTL SimBackend.  The
executable itself requires the 16x16 two-draw dynamic sequence to be
byte-identical to the static reference on each backend (and invalid setters
ignored); this driver requires all positive/negative matrix markers in both
logs and allows at most a bounded 1-LSB cross-backend rasterizer/interpolation
rounding difference in the drained image (reporting the exact count).

Usage: run_dynamic_state_rtl.py <test_dynamic_state> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""
from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 3600
SIZE = 16
BYTES = SIZE * SIZE * 4
MARKERS = (
    "dynamic viewport/scissor sequence matches static reference",
    "dynamic invalid setter values ignored",
    "dynamic missing state rejected loudly",
    "unsupported dynamic state",
    "duplicate dynamic viewport rejected loudly",
    "duplicate dynamic scissor rejected loudly",
    "null dynamic state array rejected loudly",
    "vertex format/state matrix",
    "supported vertex format accepted",
    "unsupported vertex format rejected",
    "zero vertex stride rejected loudly",
    "attribute stride overrun rejected loudly",
    "instance-rate divisor 0 rejected loudly",
    "primitive restart on list rejected loudly",
)


def skip(message: str) -> None:
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"dynstate_{backend}.bin")
    log_path = os.path.join(outdir, f"dynstate_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_DYNSTATE_OUT": image,
        "VK_ICD_FILENAMES": icd,
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read(), image


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)
    failures = []
    ref_rc, ref_log, ref_img = run(test, icd, "ref", outdir)
    rtl_rc, rtl_log, rtl_img = run(test, icd, "sim", outdir)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0 or rtl_rc != 0:
        failures.append("a backend failed the dynamic state test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_dynamic_state: PASS" not in log:
            failures.append(f"{backend} run did not report PASS")
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} run missing marker '{marker}'")
    if "Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the GPU")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")
    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    if len(ref) != BYTES or len(rtl) != len(ref):
        failures.append(f"bad image size {len(ref)}/{len(rtl)} want {BYTES}")
    else:
        diffs = [(i, a, b) for i, (a, b) in enumerate(zip(ref, rtl))
                 if a != b]
        max_diff = max((abs(a - b) for _, a, b in diffs), default=0)
        print(f"info: dynamic state draw: {len(ref)} bytes, {len(diffs)} diffs, "
              f"max channel delta {max_diff}")
        # The internal static-vs-dynamic comparison is byte-exact on each
        # backend; RefBackend and RTL rasterizers may round an interpolation
        # coordinate by one UNORM8 LSB.  Bound and report that difference.
        if max_diff > 1 or len(diffs) > 64:
            first = diffs[0][0]
            failures.append(
                f"{len(diffs)} byte differences (max delta {max_diff}), "
                f"first at {first}")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("dynamic_state_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
