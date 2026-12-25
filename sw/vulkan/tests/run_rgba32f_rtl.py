#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for bounded 128-bit RGBA32F targets.

Runs ``test_graphics`` in ``AURORA_VK_RGBA32F`` mode once on the host reference
backend and once on the RTL SimBackend. The test exercises render-pass and
dynamic-rendering clears/draws/readback, per-component write masks, explicit
``vkCmdClearColorImage``, raw IEEE-754 bit preservation and the loud negative
format/op matrix. Every dumped attachment must be byte-identical between the
two backends and the RTL run must really execute the RTL rasterizer/ROP.

Usage: run_rgba32f_rtl.py <test_graphics> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys

TIMEOUT = 7200


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, log_path: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_RGBA32F": "1",
        "AURORA_VK_RGBA32F_OUT": outdir,
        "AURORA_VK_GRAPHICS_SIZE": "8",
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read()


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)

    ref_dir = os.path.join(outdir, "rgba32f_ref")
    rtl_dir = os.path.join(outdir, "rgba32f_rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir,
                          os.path.join(outdir, "rgba32f_ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir,
                          os.path.join(outdir, "rgba32f_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_graphics rgba32f: PASS" not in ref_log:
        failures.append("host run did not report rgba32f PASS")
    if "test_graphics rgba32f: PASS" not in rtl_log:
        failures.append("RTL run did not report rgba32f PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-rtl: rop" not in rtl_log:
        failures.append("RTL run did not execute the ROP")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the RTL pipeline")

    ref_files = sorted(os.path.basename(p) for p in glob.glob(ref_dir + "/*.bin"))
    rtl_files = sorted(os.path.basename(p) for p in glob.glob(rtl_dir + "/*.bin"))
    if not ref_files:
        failures.append("ref run wrote no attachments")
    if ref_files != rtl_files:
        failures.append(f"attachment sets differ: {ref_files} vs {rtl_files}")
    total = 0
    for name in ref_files:
        ref = open(os.path.join(ref_dir, name), "rb").read()
        rtl_path = os.path.join(rtl_dir, name)
        if not os.path.exists(rtl_path):
            continue
        rtl = open(rtl_path, "rb").read()
        if len(ref) != len(rtl):
            failures.append(f"{name}: size {len(ref)} vs {len(rtl)}")
            continue
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        total += diff
        print(f"info: {name}: {len(ref)} bytes, {diff} byte differences")
        if diff:
            failures.append(f"{name}: {diff} ref/RTL byte differences")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"rgba32f_rtl: PASS ({len(ref_files)} attachments, {total} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
