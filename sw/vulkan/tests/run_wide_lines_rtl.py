#!/usr/bin/env python3
"""Vulkan/ICD wide-line test, RefBackend vs RTL.

Runs ``test_graphics`` in ``AURORA_VK_WIDE_LINES`` mode once on the host
reference backend and once on the RTL SimBackend, then requires byte-identical
colour dumps.  The executable asserts the advertised limits, the loud
rejection matrix and the exact fixed-point rectangle coverage of widths
1/2/3.5/8 lines, strips, strip restart, adjacency acceptance and gradient
interpolation.

Usage: run_wide_lines_rtl.py <test_graphics> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

SIZE = 32
TIMEOUT = 1800


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, log_name: str,
        image_name: str):
    image = os.path.join(outdir, image_name)
    log_path = os.path.join(outdir, log_name)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_WIDE_LINES": "1",
        "AURORA_VK_WIDE_LINES_OUT": image,
        "AURORA_VK_GRAPHICS_SIZE": str(SIZE),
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

    ref_rc, ref_log, ref_img = run(
        test, icd, "ref", outdir, "wide_lines_ref.log", "wide_lines_ref.bin")
    rtl_rc, rtl_log, rtl_img = run(
        test, icd, "sim", outdir, "wide_lines_rtl.log", "wide_lines_rtl.bin")
    failures = []
    print(f"info: wide_lines ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0:
        failures.append("the RefBackend failed the wide-line test")
    if rtl_rc != 0:
        failures.append("the RTL backend failed the wide-line test")
    if "test_graphics wide_lines: PASS" not in ref_log:
        failures.append("the RefBackend run did not report PASS")
    if "test_graphics wide_lines: PASS" not in rtl_log:
        failures.append("the RTL run did not report PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("the RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("the RTL run did not draw through the GPU")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("the RTL run did not execute the RTL rasterizer")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    if len(ref) != SIZE * SIZE * 4 or len(rtl) != len(ref):
        failures.append(f"bad image size {len(ref)}/{len(rtl)}")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {diff} byte differences vs the host model")
        if diff:
            failures.append(f"{diff} ref/RTL byte differences")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("wide_lines_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
