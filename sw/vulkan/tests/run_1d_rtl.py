#!/usr/bin/env python3
"""Vulkan/ICD targeted test for bounded core 1D images/views.

Runs ``test_textures`` in 1D-only mode on the host RefBackend and on the RTL
SimBackend.  The executable checks limits/format queries, 1D and 1D_ARRAY
image/view creation, tightly packed layer-major mip layout, multi-layer /
padded / partial transfer and readback, 1D shadow format transfers, a 1D
colour attachment framebuffer and clear/readback, sampler1D /
sampler1DArray / shadow / integer lowering and exact CPU-matched pixels, plus
the loud negative create/view/copy/descriptor mismatch matrix.  This driver
requires byte-identical concatenated case dumps from the two backends and
that the RTL run really executed compute dispatches and graphics draws.

Usage: run_1d_rtl.py <test_textures> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

DRAWS = 7
SIZE = 16
COLOR_BYTES = 16 * 4
CLEAR_BYTES = 16 * 4
INT_BYTES = 2 * 64 * 16
BYTES = DRAWS * SIZE * SIZE * 4 + COLOR_BYTES + CLEAR_BYTES + INT_BYTES
TIMEOUT = 5400
MARKERS = (
    "1D format properties/limits queried",
    "1D image layout:",
    "1D array transfer readback:",
    "1D image copy:",
    "1D layer view:",
    "1D_ARRAY subset view:",
    "1D shadow format 9 layout/transfer",
    "1D shadow format 70 layout/transfer",
    "1D shadow format 124 layout/transfer",
    "1D shadow format 126 layout/transfer",
    "1D colour attachment framebuffer 16x1",
    "1D colour attachment draw:",
    "1D colour clear/readback",
    "1d nearest border",
    "1d linear repeat",
    "1d trilinear grad mips",
    "1d array nearest",
    "1d array linear repeat",
    "1d shadow compare",
    "1d array shadow compare",
    "1D RGBA8_UINT texelFetch",
    "1D array RGBA8_SINT texelFetch",
    "1D height 2 rejected loudly",
    "1D compressed format rejected loudly",
    "1D storage+transient usage rejected loudly",
    "1D 4x MSAA rejected loudly",
    "1D cube-compatible flag rejected loudly",
    "1D colour-attachment array rejected loudly",
    "1D integer mipLevels 2 rejected loudly",
    "1D view on 2D image rejected loudly",
    "2D view on 1D image rejected loudly",
    "1D_ARRAY partial mip range rejected loudly",
    "1D view format mismatch rejected loudly",
    "1D bad copy matrix",
    "sampler1D with 2D view rejected loudly",
    "sampler2D with 1D view rejected loudly",
    "sampler1DArray with 1D view rejected loudly",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"image1d_{backend}.bin")
    log_path = os.path.join(outdir, f"image1d_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_IMAGE1D_ONLY": "1",
        "AURORA_VK_IMAGE1D_OUT": image,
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
        failures.append("a backend failed the 1D texture test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_textures 1d: PASS" not in log:
            failures.append(f"{backend} run did not report the 1D PASS")
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} run did not execute '{marker}'")
    if "Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-sim: kernel" not in rtl_log:
        failures.append("RTL run did not dispatch the 1D integer kernels")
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
    print("image1d_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
