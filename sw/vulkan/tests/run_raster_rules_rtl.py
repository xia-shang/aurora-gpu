#!/usr/bin/env python3
"""Vulkan/ICD pixel test for the G6.2 top-left fill rule and scissor.

Runs the ``test_graphics`` raster-rule mode (a quad split along its diagonal
plus scissor cases) once on the host reference backend and once on the RTL
SimBackend, for both triangle windings. The executable itself asserts the
exact expected pixels and depth values; this driver additionally requires the
two backends to produce byte-identical colour images and that the RTL run
really used the SimBackend and the RTL rasterizer.

Usage: run_raster_rules_rtl.py <test_graphics> <icd.json> <outdir>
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


def run(test: str, icd: str, backend: str, outdir: str, winding: str,
        log_name: str, image_name: str):
    image = os.path.join(outdir, image_name)
    log_path = os.path.join(outdir, log_name)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_RASTER_RULES": "1",
        "AURORA_VK_RASTER_RULES_OUT": image,
        "AURORA_VK_TEST_WINDING": winding,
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
    for winding in ("normal", "reverse"):
        ref_rc, ref_log, ref_img = run(
            test, icd, "ref", outdir, winding,
            f"raster_rules_{winding}_ref.log",
            f"raster_rules_{winding}_ref.bin")
        rtl_rc, rtl_log, rtl_img = run(
            test, icd, "sim", outdir, winding,
            f"raster_rules_{winding}_rtl.log",
            f"raster_rules_{winding}_rtl.bin")
        print(f"info: {winding}: ref exit {ref_rc}, rtl exit {rtl_rc}")
        if ref_rc != 0 or rtl_rc != 0:
            failures.append(f"{winding}: a backend rejected the raster rules")
            continue
        if "test_graphics raster_rules: PASS" not in rtl_log:
            failures.append(f"{winding}: RTL run did not report PASS")
        if "Aurora GPU (AISA SimBackend)" not in rtl_log:
            failures.append(f"{winding}: RTL run did not use the SimBackend")
        if "aurora-gfx-rtl: draw" not in rtl_log:
            failures.append(f"{winding}: RTL run did not draw through the GPU")
        ref = open(ref_img, "rb").read()
        rtl = open(rtl_img, "rb").read()
        if len(ref) != SIZE * SIZE * 4 or len(rtl) != len(ref):
            failures.append(f"{winding}: bad image size {len(ref)}/{len(rtl)}")
            continue
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {winding}: {diff} byte differences vs the host model")
        if diff:
            failures.append(f"{winding}: {diff} ref/RTL byte differences")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("raster_rules_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
