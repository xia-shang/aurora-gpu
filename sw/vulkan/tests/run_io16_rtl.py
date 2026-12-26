#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for Vulkan 1.1 StorageInputOutput16.

Runs ``test_io16`` on the host RefBackend and the RTL SimBackend, verifies the
16-bit graph, binary16 tie-to-even rounding, pipeline/feature negatives and
real RTL raster/draw/ROP execution, and compares every RGBA8 attachment dump
byte for byte.

Usage: run_io16_rtl.py <test_io16> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys

TIMEOUT = 3600
MIN_FILES = 10


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, log_path: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_IO16_OUT": outdir,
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
        for candidate in (
                os.path.join(os.getcwd(), "build", "obj_dir", "aurora_sim"),
                "/home/aq/ws/gpu/build/obj_dir/aurora_sim"):
            if os.access(candidate, os.X_OK):
                sim = candidate
                break
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.environ["AURORA_SIM"] = os.path.abspath(sim)
    os.makedirs(outdir, exist_ok=True)
    ref_dir = os.path.join(outdir, "io16_ref")
    rtl_dir = os.path.join(outdir, "io16_rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir,
                          os.path.join(outdir, "io16_ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir,
                          os.path.join(outdir, "io16_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")
    failures = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    for log, name in ((ref_log, "ref"), (rtl_log, "rtl")):
        if "test_io16: PASS" not in log:
            failures.append(f"{name} run did not report PASS")
        if "io16: pipeline negatives PASS" not in log:
            failures.append(f"{name} run missed pipeline negatives")
        if "io16: feature gating negatives PASS" not in log:
            failures.append(f"{name} run missed feature negatives")
        if "io16: smooth_tie PASS" not in log:
            failures.append(f"{name} run missed binary16 tie rounding")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the RTL pipeline")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")
    ref_files = sorted(os.path.basename(p)
                       for p in glob.glob(ref_dir + "/*.bin"))
    rtl_files = sorted(os.path.basename(p)
                       for p in glob.glob(rtl_dir + "/*.bin"))
    if len(ref_files) < MIN_FILES:
        failures.append(
            f"ref run wrote {len(ref_files)} attachments, expected at least "
            f"{MIN_FILES}")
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
    print(f"io16_rtl: PASS ({len(ref_files)} attachments, {total} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
