#!/usr/bin/env python3
"""Vulkan/ICD pixel differential for the G6.8 ROP v2 surface.

Runs ``test_graphics`` in ``AURORA_VK_ROP_V2`` mode once on the host reference
backend and once on the RTL SimBackend.  The test clears RGBA8, RGB10A2,
sRGB8_ALPHA8 and RGBA16 colour attachments with D24S8 / D32_S8 depth+stencil,
then draws a styled triangle through src-alpha blending, a stencil INCR pass
and an R-only write mask.  It dumps every attachment; this driver requires
the two backends to produce byte-identical files and that the RTL run really
executed the ROP on the simulator.

Usage: run_rop_v2_rtl.py <test_graphics> <icd.json> <outdir>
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
        "AURORA_VK_ROP_V2": "1",
        "AURORA_VK_ROP_V2_OUT": outdir,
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

    ref_dir = os.path.join(outdir, "rop_v2_ref")
    rtl_dir = os.path.join(outdir, "rop_v2_rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir,
                          os.path.join(outdir, "rop_v2_ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir,
                          os.path.join(outdir, "rop_v2_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_graphics rop_v2: PASS" not in rtl_log:
        failures.append("RTL run did not report rop_v2 PASS")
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
        print(f"info: {name}: {diff} byte differences")
        if diff:
            failures.append(f"{name}: {diff} ref/RTL byte differences")

    # Bounded 128-bit RGBA32F colour attachment differential (render-pass and
    # dynamic-rendering clears/draws/readback, write masks, explicit clear and
    # the loud negative matrix). Reuse this existing CTest row so the frozen
    # CTest inventory count stays unchanged.
    rgba_out = os.path.join(outdir, "rgba32f")
    rgba_script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "run_rgba32f_rtl.py")
    rgba = subprocess.run([sys.executable, rgba_script, test, icd, rgba_out],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=TIMEOUT)
    if rgba.stdout:
        sys.stdout.write(rgba.stdout)
    if rgba.returncode != 0:
        failures.append(f"RGBA32F differential failed (exit {rgba.returncode})")

    # Extended Vulkan 1.1 mandatory colour formats (packed UNORM, UINT/SINT,
    # SFLOAT/raw replace/logic/masks) on both backends.
    fmt_out = os.path.join(outdir, "rop_formats")
    fmt_script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "run_rop_formats_rtl.py")
    fmt = subprocess.run([sys.executable, fmt_script, test, icd, fmt_out],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, timeout=TIMEOUT)
    if fmt.stdout:
        sys.stdout.write(fmt.stdout)
    if fmt.returncode != 0:
        failures.append(f"extended format differential failed (exit {fmt.returncode})")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"rop_v2_rtl: PASS ({len(ref_files)} attachments, {total} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
