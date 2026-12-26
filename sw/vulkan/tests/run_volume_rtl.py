#!/usr/bin/env python3
"""Vulkan/ICD targeted test for G6.6l bounded 3D (volume) textures.

Runs ``test_textures`` in volume-only mode on the host RefBackend and on the
RTL SimBackend.  The executable checks limits, volume create/view validation,
tightly packed z-slice mip layout, dense/padded transfer/readback, per-slice
nearest/linear/trilinear sampling, explicit Lod0, 3D shadow compare, integer
3D texelFetch/nearest compute, G6.6r.4 bounded 2D-slice ASTC volume
layout/transfer/padded-edge/nearest/linear/trilinear-mip sampling and its loud
negative matrix.  This driver requires
byte-identical concatenated case images and compute records from the two
backends and that the RTL run really executed both a compute dispatch and a
graphics draw.

Usage: run_volume_rtl.py <test_textures> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

CASES = 17
SIZE = 16
INT_BYTES = 4 * 32 * 16
BYTES = CASES * SIZE * SIZE * 4 + INT_BYTES
TIMEOUT = 3600
MARKERS = (
    "volume image layout",
    "volume transfer readback",
    "volume z-slice copy",
    "volume padded slice copy",
    "volume shadow format 9 layout/transfer",
    "volume shadow format 70 layout/transfer",
    "volume shadow format 124 layout/transfer",
    "volume shadow format 126 layout/transfer",
    "volume nearest slices",
    "volume trilinear linear",
    "volume trilinear mip blend",
    "volume explicit Lod0",
    "volume explicit Grad",
    "volume explicit Lod1 repeatW",
    "volume shadow compare implicit nearest",
    "volume shadow compare explicit Lod0 nearest",
    "volume aniso 4x U-major nearest",
    "volume aniso 4x U-major linear",
    "volume aniso 8x V/W-major linear",
    "volume slice bands distinct",
    "volume RGBA8_UINT texelFetch",
    "volume RGBA8_SINT texelFetch",
    "volume RGBA8_UINT nearest Lod-0 sample",
    "volume RGBA8_SINT nearest Lod-0 sample",
    "BC1 3D layout",
    "BC1 volume transfer/readback",
    "BC1 volume nearest z slices",
    "BC1 volume linear U/V/W blend",
    "BC1 volume mip level1 selection",
    "ASTC 3D layout",
    "ASTC volume transfer/readback",
    "ASTC 4x4 volume nearest z slices",
    "ASTC 4x4 volume linear padded edge/W blend",
    "ASTC 4x4 volume mip level1 selection",
    "ASTC volume dual-plane block faults at submit loudly",
    "3D arrayLayers 2 rejected loudly",
    "3D 4x MSAA rejected loudly",
    "3D colour attachment usage rejected loudly",
    "3D storage usage rejected loudly",
    "3D BC6H unsupported compressed rejected loudly",
    "3D ASTC HDR SFLOAT format rejected loudly",
    "3D D24S8 depth format rejected loudly",
    "3D non-sampled colour format rejected loudly",
    "3D cube-compatible flag rejected loudly",
    "3D 2D_ARRAY compatible flag rejected loudly",
    "3D extent depth 0 rejected loudly",
    "3D extent depth 257 rejected loudly",
    "3D integer mipLevels 2 rejected loudly",
    "3D view on 2D image rejected loudly",
    "2D view on 3D image rejected loudly",
    "2D_ARRAY view on 3D image rejected loudly",
    "CUBE view on 3D image rejected loudly",
    "3D view layerCount 2 rejected loudly",
    "3D view over mip count rejected loudly",
    "sampler3D with 2D view rejected loudly",
    "sampler2D with 3D view rejected loudly",
    "volume bad copy matrix",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"volume_{backend}.bin")
    log_path = os.path.join(outdir, f"volume_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_VOLUME_ONLY": "1",
        "AURORA_VK_VOLUME_OUT": image,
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
        failures.append("a backend failed the volume texture test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_textures volume: PASS" not in log:
            failures.append(f"{backend} run did not report the volume PASS")
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} run did not execute '{marker}'")
    if "Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-sim: kernel" not in rtl_log:
        failures.append("RTL run did not dispatch the volume fetch kernel")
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
    print("volume_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
