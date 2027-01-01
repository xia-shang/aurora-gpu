#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for VK_EXT_depth_clip_control.

Runs ``test_graphics`` in ``AURORA_VK_DEPTH_CLIP_CONTROL`` mode at 16x16 on the
host RefBackend and the RTL SimBackend.  The test covers feature/extension and
pipeline pNext gating plus negativeOneToOne true/false clip-space z planes,
NDC->window depth mapping, depth test/write/clear and 4x MSAA D32 depth
resolve.  Every scenario writes colour/depth dumps to
``AURORA_VK_DEPTH_CLIP_CONTROL_OUT``; colour dumps must be byte-identical and
depth dumps match within one 24-bit rasterizer depth step, except the four
clipped-crossing depth dumps where the RTL fixed-point Q16.16 clip arithmetic
may differ from the host double clipper by one Q16.16 depth LSB (plus the
24-bit step).  The RTL run must execute the real
PrimitiveAssembler/rasterizer/fragment/ROP path.

This driver is intentionally standalone (no new CTest row); run it manually
with ::

    AURORA_SIM=$PWD/build/obj_dir/aurora_sim \
        python3 sw/vulkan/tests/run_depth_clip_control_rtl.py \
        build/vulkan/test_graphics build/vulkan/aurora_icd.x86_64.json \
        /tmp/opencode/dcc_rtl

Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""
from __future__ import annotations

import glob
import os
import struct
import subprocess
import sys

TIMEOUT = 7200
SIZE = int(os.environ.get("AURORA_VK_DEPTH_CLIP_SIZE", "16"))
DEPTH_TOLERANCE = 1.5 / 16777215.0
# Clipped-crossing triangles are re-parameterized by the RTL Q16.16
# PrimitiveAssembler clipper; allow one Q16.16 depth LSB on those four dumps.
CLIP_DEPTH_TOLERANCE = 1.0 / 65536.0 + 1.5 / 16777215.0
CLIP_CROSS_DUMPS = {
    "false_near_cross_depth.bin",
    "false_far_cross_depth.bin",
    "true_near_cross_depth.bin",
    "true_far_cross_depth.bin",
}


def skip(message: str) -> None:
    print(f"skip: {message}")
    sys.exit(77)


def run(exe: str, icd: str, backend: str, outdir: str, log_path: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_DEPTH_CLIP_CONTROL": "1",
        "AURORA_VK_DEPTH_CLIP_CONTROL_OUT": outdir,
        "AURORA_VK_GRAPHICS_SIZE": str(SIZE),
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([exe], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read()


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    exe, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.environ["AURORA_SIM"] = os.path.abspath(sim)
    os.makedirs(outdir, exist_ok=True)
    ref_dir = os.path.join(outdir, "ref")
    rtl_dir = os.path.join(outdir, "rtl")
    ref_rc, ref_log = run(exe, icd, "ref", ref_dir,
                          os.path.join(outdir, "ref.log"))
    rtl_rc, rtl_log = run(exe, icd, "sim", rtl_dir,
                          os.path.join(outdir, "rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures: list[str] = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    for log, label in ((ref_log, "host"), (rtl_log, "RTL")):
        if "test_graphics depth_clip_control: PASS" not in log:
            failures.append(f"{label} run did not report PASS")
    if ("using the Verilator RTL simulator backend" not in rtl_log or
            "aurora-gfx-rtl: draw" not in rtl_log or
            "aurora-rtl: raster" not in rtl_log or
            "aurora-rtl: shade" not in rtl_log or
            "aurora-rtl: rop" not in rtl_log):
        failures.append("RTL run did not use the real SimBackend draw path")
    for marker, label, minimum in (
            ("aurora-gfx-rtl: draw", "draw", 20),
            ("aurora-rtl: raster", "raster", 20),
            ("aurora-rtl: shade", "shade", 15),
            ("aurora-rtl: rop", "rop", 15)):
        count = rtl_log.count(marker)
        print(f"info: RTL {label} events: {count}")
        if count < minimum:
            failures.append(
                f"RTL run executed only {count} {label} event(s), "
                f"expected >= {minimum}")

    ref_files = sorted(os.path.basename(p)
                       for p in glob.glob(os.path.join(ref_dir, "*.bin")))
    rtl_files = sorted(os.path.basename(p)
                       for p in glob.glob(os.path.join(rtl_dir, "*.bin")))
    # 19 attachment snapshots (38 colour/depth files) + 2 MSAA depth
    # resolve dumps.
    if len(ref_files) < 40:
        failures.append(f"expected >= 40 dumps, got {len(ref_files)}")
    if ref_files != rtl_files:
        failures.append(f"dump sets differ: {ref_files} vs {rtl_files}")
    total_bytes = 0
    total_depth_bytes = 0
    worst_depth = 0.0
    for name in ref_files:
        ref_path = os.path.join(ref_dir, name)
        rtl_path = os.path.join(rtl_dir, name)
        if not os.path.exists(rtl_path):
            continue
        ref = open(ref_path, "rb").read()
        rtl = open(rtl_path, "rb").read()
        if len(ref) != len(rtl):
            failures.append(f"{name}: size {len(ref)} vs {len(rtl)}")
            continue
        total_bytes += len(ref)
        if "color" in name:
            diff = sum(1 for a, b in zip(ref, rtl) if a != b)
            if diff:
                failures.append(f"{name}: {diff} colour byte differences")
            continue
        total_depth_bytes += len(ref)
        tol = (CLIP_DEPTH_TOLERANCE if name in CLIP_CROSS_DUMPS
               else DEPTH_TOLERANCE)
        worst = 0.0
        bad = 0
        for i in range(0, len(ref), 4):
            a = struct.unpack_from("<f", ref, i)[0]
            b = struct.unpack_from("<f", rtl, i)[0]
            d = abs(a - b)
            if d > worst:
                worst = d
            if d > tol:
                bad += 1
        if worst > worst_depth:
            worst_depth = worst
        if bad:
            failures.append(
                f"{name}: {bad} depth words differ (max {worst:.3e} > "
                f"{tol:.3e})")
    print(f"info: {len(ref_files)} dumps, {total_bytes} bytes "
          f"({total_depth_bytes} depth), worst depth delta "
          f"{worst_depth:.3e}")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("depth_clip_control_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
