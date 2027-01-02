#!/usr/bin/env python3
"""Vulkan/ICD targeted test for G6.6k bounded cube / cube-array textures.

Runs ``test_textures`` in cube-only mode once on the host RefBackend and once
on the RTL SimBackend.  The executable checks limits, cube-compatible
create/view validation, tightly packed face-major layout, transfer/readback,
six-face direction mapping (all six faces hit), nearest sampling and
seamless cross-face linear sampling, cube-array 2-cube sampling,
explicit-Lod and implicit-LOD cube shadow sampling, VK_EXT_non_seamless_cube_map
face-local sampling cases, and the negative matrix.  This driver requires byte-identical concatenated case images
from the two backends and that the RTL run really executed a graphics draw.

Usage: run_cube_rtl.py <test_textures> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

CASES = 30  # 9 baseline cube images + 21 VK_EXT_non_seamless_cube_map cases
SIZE = 16
BYTES = CASES * SIZE * SIZE * 4
TIMEOUT = 7200
MARKERS = (
    "cube image layout",
    "cube transfer readback",
    "cube array transfer/readback",
    "cube views: 2D face, 2D_ARRAY, subset CUBE_ARRAY and CUBE accepted",
    "cube nearest six faces",
    "cube linear seamless edges",
    "cube explicit Lod0",
    "cube array nearest two cubes",
    "cube array linear two cubes",
    "cube shadow compare nearest",
    "cube implicit-LOD shadow compare nearest",
    "cube implicit-LOD shadow compare linear",
    "cube implicit-LOD shadow compare aniso linear",
    "cube six face coverage",
    "cube flag with 5 layers rejected loudly",
    "cube flag with 8 layers rejected loudly",
    "cube flag with 64 layers rejected loudly",
    "cube flag with 4x MSAA rejected loudly",
    "cube colour attachment usage rejected loudly",
    "cube storage usage rejected loudly",
    "cube combined create flags rejected loudly",
    "CUBE view base layer not multiple of 6 rejected loudly",
    "CUBE view layerCount 12 rejected loudly",
    "CUBE view partial mip range rejected loudly",
    "CUBE_ARRAY view layerCount 8 rejected loudly",
    "CUBE_ARRAY view base layer not multiple of 6 rejected loudly",
    "CUBE_ARRAY view partial mip range rejected loudly",
    "CUBE view without cube-compatible flag rejected loudly",
    "CUBE_ARRAY view without cube-compatible flag rejected loudly",
    "samplerCube with CUBE_ARRAY view rejected",
    "samplerCubeArray with CUBE view rejected",
    "sampler2D with CUBE view rejected",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"cube_{backend}.bin")
    log_path = os.path.join(outdir, f"cube_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_CUBE_ONLY": "1",
        "AURORA_VK_CUBE_OUT": image,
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
        failures.append("a backend failed the cube texture test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_textures cube: PASS" not in log:
            failures.append(f"{backend} run did not report the cube PASS")
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} run did not execute '{marker}'")
    if "Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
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
    print("cube_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
