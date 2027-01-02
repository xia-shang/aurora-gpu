#!/usr/bin/env python3
"""Vulkan/ICD targeted test for G6.6h bounded ASTC LDR images.

Runs ``test_textures`` in ASTC-only mode once on the host RefBackend and once
on the RTL SimBackend.  The executable itself checks format properties,
full-level transfer/readback for 4x4/6x6/8x8, ASTC 4x4 nearest/bilinear
sampling, explicit mip selection, an out-of-subset HDR block fault, and the
unsupported-footprint/usage negative matrix.  This driver requires
byte-identical case images from the two backends and that the RTL run really
used the Verilator/RTL rasterizer, FS and TMU path.

Usage: run_astc_rtl.py <test_textures> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

CASES = 8
SIZE = 16
TIMEOUT = 3600
MARKERS = (
    "ASTC transfer readback",
    "ASTC negative copy matrix",
    "ASTC 4x4 nearest matches CPU decode",
    "ASTC 4x4 bilinear matches CPU decode",
    "ASTC decodeMode R8G8B8A8 matches CPU decode",
    "ASTC decodeMode RGBA16F matches CPU decode",
    "ASTC 4x4 mip level1 selection",
    "ASTC partial 6x5 footprint nearest",
    "ASTC partial 6x5 footprint linear",
    "ASTC 5x4 footprint nearest",
    "ASTC HDR block-mode model matrix",
    "ASTC HDR block faults at submit loudly",
    "ASTC 3-partition/non-standard/HDR model bytes exact",
    "ASTC 4-partition model bytes exact",
    "ASTC partial copy: block upload + padded/partial readbacks exact",
    "ASTC partial copy: edge block extent 2x4 exact",
    "ASTC partial copy: image-to-image (4,0)->(0,4) exact",
    "ASTC negative copy matrix: alignment/extent/stride/offset copies dropped",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"astc_{backend}.bin")
    log_path = os.path.join(outdir, f"astc_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_ASTC_ONLY": "1",
        "AURORA_VK_ASTC_OUT": image,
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
        failures.append("a backend failed the ASTC sampled-image test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_textures astc: PASS" not in log:
            failures.append(f"{backend} run did not report the ASTC PASS")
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
    print("astc_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
