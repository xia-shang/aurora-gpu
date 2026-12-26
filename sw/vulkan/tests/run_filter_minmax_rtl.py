#!/usr/bin/env python3
"""Vulkan/ICD RefBackend-vs-RTL differential for VK_EXT_sampler_filter_minmax.

Runs ``test_textures`` in filter-minmax mode once on the host RefBackend and
once on the RTL SimBackend.  The executable checks extension/feature/format
contracts, sampler create validation (including the spec compareEnable +
MIN/MAX rejection and feature-disabled negatives), and 18 64-lane compute
cases (2D nearest/linear, mip/trilinear, 8x anisotropy, 2D array, cube, 3D
volume and RGBA8_UINT, each MIN and MAX) against an independent fixed-point
CPU reference.  The twenty concatenated 1024-byte output buffers must be
byte-identical between the two backends and the RTL run must dispatch the
sampling kernels on the SimBackend.

Usage: run_filter_minmax_rtl.py <test_textures> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

CASES = 18
CASE_BYTES = 64 * 16
BYTES = CASES * CASE_BYTES
TIMEOUT = 3600
MARKERS = (
    "filter_minmax extension/feature/properties",
    "filter_minmax sampler create validation",
    "filter_minmax 2d nearest MIN",
    "filter_minmax 2d linear MIN",
    "filter_minmax 2d nearest MAX",
    "filter_minmax 2d linear MAX",
    "filter_minmax mip trilinear MIN",
    "filter_minmax mip trilinear MAX",
    "filter_minmax mip nearestfilter linear-mip MIN",
    "filter_minmax mip nearest-mip MAX",
    "filter_minmax aniso 8x MIN",
    "filter_minmax aniso 8x MAX",
    "filter_minmax array linear MIN",
    "filter_minmax array linear MAX",
    "filter_minmax cube linear MIN",
    "filter_minmax cube linear MAX",
    "filter_minmax volume linear MIN",
    "filter_minmax volume linear MAX",
    "filter_minmax RGBA8_UINT MIN",
    "filter_minmax RGBA8_UINT MAX",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"filter_minmax_{backend}.bin")
    log_path = os.path.join(outdir, f"filter_minmax_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_FILTER_MINMAX_OUT": image,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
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

    failures: list[str] = []
    ref_rc, ref_log, ref_img = run(test, icd, "ref", outdir)
    rtl_rc, rtl_log, rtl_img = run(test, icd, "sim", outdir)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0 or rtl_rc != 0:
        failures.append("a backend failed the filter-minmax test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_textures filter_minmax: PASS" not in log:
            failures.append(f"{backend} run did not report the minmax PASS")
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} run did not execute '{marker}'")
    if "Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    kernel_events = rtl_log.count("aurora-sim: kernel")
    print(f"info: RTL kernel events: {kernel_events}")
    if kernel_events < CASES:
        failures.append(
            f"RTL run executed only {kernel_events} kernels, expected >={CASES}")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    if len(ref) != BYTES or len(rtl) != len(ref):
        failures.append(f"bad dump size {len(ref)}/{len(rtl)} (want {BYTES})")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {diff} byte differences vs the host model")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(
                f"{diff} ref/RTL byte differences, first at byte {first} "
                f"(case {first // CASE_BYTES})")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"filter_minmax_rtl: PASS ({CASES} cases, {BYTES} bytes, 0 diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
