#!/usr/bin/env python3
"""Vulkan/ICD pixel test for G6.6o bounded rotated elliptical anisotropy.

Runs ``test_textures`` in anisotropy mode once on the host RefBackend and once
on the RTL SimBackend.  A stretched full-screen quad drives the fragment UV
derivatives so the TMU forms the derivative covariance, selects the major
eigenvector and minor-axis LOD, and picks a 1/2/4/8-tap tier; the executable
checks every pixel against the exact fixed-point model.
This driver additionally requires byte-identical case images from the two
backends and that the RTL run really executed the RTL rasterizer/FS/ROP path.

Usage: run_aniso_rtl.py <test_textures> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

CASES = 8
SIZE = 16
TIMEOUT = 1800


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"aniso_{backend}.bin")
    log_path = os.path.join(outdir, f"aniso_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_ANISO_OUT": image,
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
        failures.append("a backend failed the anisotropy pixel test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_textures aniso: PASS" not in log:
            failures.append(f"{backend} run did not report the aniso PASS")
        for needle in ("aniso 8x nearest U-major",
                       "aniso 8x nearest V-major",
                       "aniso 4x ratio3 U -> 2 taps",
                       "aniso 8x cap U -> 2 taps"):
            if needle not in log:
                failures.append(f"{backend} run did not execute '{needle}'")
        if "maxAnisotropy above 8 rejected loudly" not in log:
            failures.append(f"{backend} run did not reject maxAnisotropy > 8")
        if "compare + anisotropy rejected loudly" not in log:
            failures.append(f"{backend} run did not reject compare+aniso")
    if "Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the GPU")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    expected = CASES * SIZE * SIZE * 4
    if len(ref) != expected or len(rtl) != len(ref):
        failures.append(f"bad image size {len(ref)}/{len(rtl)} (want {expected})")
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
    print("aniso_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
