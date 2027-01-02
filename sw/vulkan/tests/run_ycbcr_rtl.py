#!/usr/bin/env python3
"""Vulkan/ICD RefBackend-vs-RTL differential for sampler YCbCr conversion.

Runs ``test_ycbcr`` once on the host RefBackend and once on the RTL
SimBackend.  The executable checks extension/feature/format/conversion
gating, image/view/sampler/memory/layout/copy validation and thirty-four
64-lane compute cases (8-bit 2-plane 4:2:0/4:2:2/4:4:4 and 3-plane
4:2:0/4:2:2/4:4:4 plus 10/12/16-bit 2/3-plane high-bit formats including
the VK_EXT_ycbcr_2plane_444_formats 2-plane 4:4:4 tokens and all eight
single-plane packed 4:2:2 formats,
RGB/YCbCr-identity/601/709/2020 models, full/narrow range, cosited/midpoint
chroma, nearest/linear filtering, R/B chroma and alpha swizzles, R8
plane-view sampling, and VK_EXT_ycbcr_image_arrays 2D_ARRAY/subset/2D-base
layer sampling) against a fixed-point CPU reference.
The concatenated 40960-byte output dump must be byte-identical between the
two backends and the RTL run must dispatch the sampling kernels on the
SimBackend.

Usage: run_ycbcr_rtl.py <test_ycbcr> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

CASES = 40
CASE_BYTES = 64 * 16
BYTES = CASES * CASE_BYTES
TIMEOUT = 3600
MARKERS = (
    "ycbcr extension/feature/format/conversion",
    "ycbcr image/view/sampler/copy validation",
    "ycbcr image arrays validation",
    "ycbcr sample 0 rgb_identity_nearest",
    "ycbcr sample 1 bt601_full_cosited_nearest",
    "ycbcr sample 2 bt709_full_midpoint_nearest",
    "ycbcr sample 3 bt2020_narrow_midpoint_linear",
    "ycbcr sample 4 bt601_narrow_cosited_linear",
    "ycbcr sample 5 bt709_full_mixed_offsets_linear",
    "ycbcr sample 6 422_bt601_full_cosited_nearest",
    "ycbcr sample 7 422_bt709_narrow_midpoint_linear",
    "ycbcr sample 8 rgb_identity_alpha_zero_nearest",
    "ycbcr sample 9 ycbcr_identity_full_cosited_nearest",
    "ycbcr sample 10 ycbcr_identity_narrow_midpoint_linear",
    "ycbcr sample 11 601_full_swap_chroma_nearest",
    "ycbcr sample 12 709_alpha_one_midpoint_nearest",
    "ycbcr sample 13 3plane_420_601_full_cosited_linear",
    "ycbcr sample 14 3plane_422_709_narrow_midpoint_nearest",
    "ycbcr sample 15 3plane_444_2020_full_cosited_nearest",
    "ycbcr sample 16 2plane_444_601_full_cosited_linear",
    "ycbcr sample 17 10bit_2plane_420_601_full_cosited_nearest",
    "ycbcr sample 18 10bit_3plane_444_709_narrow_midpoint_linear",
    "ycbcr sample 19 12bit_2plane_422_2020_full_midpoint_linear",
    "ycbcr sample 20 12bit_3plane_420_601_narrow_cosited_nearest",
    "ycbcr sample 21 16bit_2plane_420_rgb_identity_alpha_zero_nearest",
    "ycbcr sample 22 16bit_3plane_422_709_full_cosited_linear",
    "ycbcr sample 23 10bit_2plane_444_709_narrow_midpoint_linear",
    "ycbcr sample 24 12bit_2plane_444_2020_full_cosited_nearest",
    "ycbcr sample 25 16bit_2plane_444_601_full_cosited_linear",
    "ycbcr sample 26 packed_8bit_g422_601_full_cosited_nearest",
    "ycbcr sample 27 packed_8bit_b422_709_narrow_midpoint_linear",
    "ycbcr sample 28 packed_10bit_g422_2020_full_midpoint_linear",
    "ycbcr sample 29 packed_10bit_b422_601_narrow_cosited_nearest",
    "ycbcr sample 30 packed_12bit_g422_709_narrow_linear",
    "ycbcr sample 31 packed_12bit_b422_2020_full_nearest_swap",
    "ycbcr sample 32 packed_16bit_g422_rgb_identity_alpha_zero",
    "ycbcr sample 33 packed_16bit_b422_601_alpha_one_linear",
    "ycbcr plane_view 0 R8_plane_0",
    "ycbcr plane_view 1 R8_plane_1",
    "ycbcr plane_view 2 R8_plane_2",
    "ycbcr array 0 two_layer_2d_array_layer1",
    "ycbcr array 1 subset_2d_array_layer2",
    "ycbcr array 2 2d_view_base_layer1",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"ycbcr_{backend}.bin")
    log_path = os.path.join(outdir, f"ycbcr_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_YCBCR_OUT": image,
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
        failures.append("a backend failed the ycbcr test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_ycbcr: PASS" not in log:
            failures.append(f"{backend} run did not report test_ycbcr PASS")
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
    print(f"ycbcr_rtl: PASS ({CASES} cases, {BYTES} bytes, 0 diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
