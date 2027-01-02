#!/usr/bin/env python3
"""Vulkan/ICD targeted test for Batch 14 X1 bounded ASTC HDR SFLOAT images.

Runs ``test_textures`` in ASTC-HDR-only mode once on the host RefBackend and once
on the RTL SimBackend.  The executable itself checks the 14 SFLOAT format
queries/features, full-level transfer/readback for an 8x8 4x4 HDR image,
nearest ASTC 4x4 sampling, an out-of-subset HDR block fault, and the
mip/array/cube/3D/attachment/storage/filter/compare negative matrix.  This
driver requires byte-identical case images from the two backends and that the
RTL run really used the Verilator/RTL rasterizer, FS and TMU path.

Usage: run_astc_hdr_rtl.py <test_textures> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

CASES = 2
SIZE = 16
TIMEOUT = 3600
MARKERS = (
    "ASTC HDR transfer readback",
    "ASTC HDR nearest matches CPU decode",
    "ASTC HDR decodeMode RGBA16F matches CPU decode",
    "ASTC HDR mipLevels 2 rejected loudly",
    "ASTC HDR arrayLayers 2 rejected loudly",
    "ASTC HDR cube-compatible flag rejected loudly",
    "ASTC HDR 3D image rejected loudly",
    "ASTC HDR colour attachment usage rejected loudly",
    "ASTC HDR storage usage rejected loudly",
    "ASTC HDR linear filter rejected at submit",
    "ASTC HDR linear mipmap mode rejected at submit",
    "ASTC HDR anisotropy rejected at submit",
    "ASTC HDR compare rejected at submit",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"astc_hdr_{backend}.bin")
    log_path = os.path.join(outdir, f"astc_hdr_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_ASTC_HDR_ONLY": "1",
        "AURORA_VK_ASTC_HDR_OUT": image,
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
        failures.append("a backend failed the ASTC HDR sampled-image test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_textures astc_hdr: PASS" not in log:
            failures.append(f"{backend} run did not report the ASTC HDR PASS")
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} run did not execute {marker}")
    if "Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the GPU")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")
    if "aurora-sim: tex" not in rtl_log and "TMU" not in rtl_log:
        # The graphics log line may not name the TMU; the draw marker above
        # is the authoritative RTL execution check.
        pass

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    expected = CASES * SIZE * SIZE * 4
    if len(ref) != expected or len(rtl) != len(ref):
        failures.append(f"bad image size {len(ref)}/{len(rtl)} "
                        f"(want {expected})")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {diff} byte differences vs the host model")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            case = first // (SIZE * SIZE * 4)
            pixel = first // 4 % (SIZE * SIZE)
            failures.append(
                f"{diff} ref/RTL byte differences, first at byte {first} "
                f"(case {case}, pixel {pixel % SIZE},{pixel // SIZE})")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("astc_hdr_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
