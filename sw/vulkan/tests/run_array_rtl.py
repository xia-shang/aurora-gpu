#!/usr/bin/env python3
"""Vulkan/ICD targeted test for G6.6j bounded 2D array textures.

Runs ``test_textures`` in array-only mode once on the host RefBackend and once
on the RTL SimBackend.  The executable itself checks image/view/descriptor
validation, tightly packed layer-major transfer/readback, mip staging, a
baseArrayLayer=1/layerCount=2 subset view, integer usampler2DArray and
isampler2DArray texelFetch, and 16x16 graphics draws for nearest/linear and
trilinear mip selection against a CPU reference.  This driver requires
byte-identical concatenated case images from the two backends and that the RTL
run really executed both a compute dispatch and a graphics draw.

Usage: run_array_rtl.py <test_textures> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

CASES = 3
SIZE = 16
BYTES = CASES * SIZE * SIZE * 4 + 2 * 32 * 16
TIMEOUT = 3600
MARKERS = (
    "array image layout",
    "array transfer readback",
    "array multi-layer copy",
    "2D_ARRAY subset view",
    "array RGBA8_UINT 2D_ARRAY subset view texelFetch",
    "array RGBA8_SINT 2D_ARRAY subset view texelFetch",
    "array nearest level0",
    "array linear level0",
    "array trilinear mip blend",
    "array layer bands distinct",
    "cube flag with 5 layers rejected loudly",
    "3D image type compressed rejected loudly",
    "arrayLayers 257 rejected loudly",
    "2D_ARRAY view layerCount overrun rejected loudly",
    "sampler2DArray with 2D view rejected",
    "sampler2D with 2D_ARRAY view rejected",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"array_{backend}.bin")
    log_path = os.path.join(outdir, f"array_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_ARRAY_ONLY": "1",
        "AURORA_VK_ARRAY_OUT": image,
        "VK_ICD_FILENAMES": icd,
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "1800000")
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
        failures.append("a backend failed the array texture test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_textures array: PASS" not in log:
            failures.append(f"{backend} run did not report the array PASS")
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} run did not execute '{marker}'")
    if "Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-sim: kernel" not in rtl_log:
        failures.append("RTL run did not dispatch the array fetch kernel")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the GPU")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    if len(ref) != BYTES or len(rtl) != len(ref):
        failures.append(f"bad image size {len(ref)}/{len(rtl)} "
                        f"(want {BYTES})")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {diff} byte differences vs the host model")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(
                f"{diff} ref/RTL byte differences, first at byte {first}")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("array_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
