#!/usr/bin/env python3
"""Vulkan/ICD pixel test for G6.2 multi-varying interpolation and depth.

Runs ``test_graphics`` in perspective2 mode once on the host RefBackend and
once on the RTL SimBackend.  The triangle carries a smooth vec4 (perspective-
correct), a noperspective vec4 (screen-linear) and a sloped clip-space depth.
The executable itself checks every strictly interior pixel against an
independent double-precision reference and checks the interpolated depth. This
driver additionally requires byte-identical colour images from the two
backends and that the RTL run really executed the RTL rasterizer/FS/ROP path.

Usage: run_perspective2_rtl.py <test_graphics> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

SIZE = 64
TIMEOUT = 1800


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"perspective2_{backend}.bin")
    log_path = os.path.join(outdir, f"perspective2_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_PERSPECTIVE2": "1",
        "AURORA_VK_PERSPECTIVE2_OUT": image,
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
        failures.append("a backend failed the perspective2 pixel test")
    if "test_graphics perspective2: PASS" not in rtl_log:
        failures.append("RTL run did not report perspective2 PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the GPU")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    if len(ref) != SIZE * SIZE * 4 or len(rtl) != len(ref):
        failures.append(f"bad image size {len(ref)}/{len(rtl)}")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {diff} byte differences vs the host model")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(
                f"{diff} ref/RTL byte differences, first at byte {first} "
                f"(pixel {first // 4 % SIZE},{first // 4 // SIZE})")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("perspective2_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
