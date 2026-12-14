#!/usr/bin/env python3
"""Vulkan/ICD pixel differential for G6.12 MRT + MSAA (2 and 4 targets, 4x/8x).

Runs ``test_mrt_msaa`` once on the RefBackend and once on the RTL SimBackend.
The test renders far/near depth-tested rectangles into 2 and 4 RGBA8 colour
attachments at 4x and 8x with a shared D32 depth attachment, per-attachment
resolves and per-target clear/blend/mask state. Every per-sample colour
attachment, the per-sample depth attachment and each 1x resolve must be
byte-identical between the two backends.

Usage: run_mrt_msaa_rtl.py <test_mrt_msaa> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys

TIMEOUT = 7200
EXPECTED_FILES = 28


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, log_path: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_MRT_MSAA_OUT": outdir,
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

    ref_dir = os.path.join(outdir, "mrt_msaa_ref")
    rtl_dir = os.path.join(outdir, "mrt_msaa_rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir,
                          os.path.join(outdir, "mrt_msaa_ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir,
                          os.path.join(outdir, "mrt_msaa_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_mrt_msaa: PASS" not in rtl_log:
        failures.append("RTL run did not report MRT+MSAA PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-rtl: rop" not in rtl_log:
        failures.append("RTL run did not execute the ROP")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the RTL pipeline")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")

    ref_files = sorted(os.path.basename(p)
                       for p in glob.glob(ref_dir + "/*.bin"))
    rtl_files = sorted(os.path.basename(p)
                       for p in glob.glob(rtl_dir + "/*.bin"))
    if len(ref_files) != EXPECTED_FILES:
        failures.append(
            f"ref run wrote {len(ref_files)} attachments, expected "
            f"{EXPECTED_FILES}")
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
        if diff:
            failures.append(f"{name}: {diff} ref/RTL byte differences")
    print(f"info: {len(ref_files)} attachments, {total} total byte "
          f"differences")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"mrt_msaa_rtl: PASS ({len(ref_files)} attachments, {total} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
