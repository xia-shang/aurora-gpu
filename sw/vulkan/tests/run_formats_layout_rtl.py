#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for Vulkan 1.1 format/layout extensions.

Runs ``test_formats_layout`` on the host RefBackend and the Verilator RTL
SimBackend.  The executable checks VK_KHR_image_format_list /
VK_KHR_relaxed_block_layout / VK_KHR_maintenance1/2 extension contracts,
image-format-list and extended-usage validation, mutable-format sampling and
storage compute, relaxed block layout compute, and mutable/extended-usage
draws.  Every dumped output must be byte-identical between the two backends
and the RTL run must execute real compute dispatches and RTL draws.

Usage: run_formats_layout_rtl.py <test_exe> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
CASES = {
    "sample_srgb_mutable.bin": 64 * 16,
    "sample_srgb_native.bin": 64 * 16,
    "sample_unorm_mutable.bin": 64 * 16,
    "storage_r32_view.bin": 64 * 4,
    "storage_ext_usage.bin": 64 * 4,
    "relaxed_layout.bin": 64 * 16,
    "draw_srgb_native.bin": 8 * 8 * 4,
    "draw_unorm_native.bin": 8 * 8 * 4,
    "draw_srgb_mutable.bin": 8 * 8 * 4,
    "draw_ext_usage.bin": 8 * 8 * 4,
    "draw_bgra_alias.bin": 8 * 8 * 4,
    "sample_bgra_rgba_mutable.bin": 64 * 16,
    "storage_bgra_rgba_alias.bin": 64 * 4,
    "resolve_bgra_alias.bin": 4 * 4 * 4,
}
MARKERS = (
    "formats_layout extension/feature contract PASS",
    "formats_layout image compression control contract PASS",
    "formats_layout image format list/query validation PASS",
    "formats_layout mutable view/extended usage validation PASS",
    "formats_layout clear format matrix PASS",
    "formats_layout mutable sampling compute PASS",
    "formats_layout mutable BGRA/RGBA alias PASS",
    "formats_layout mutable storage compute PASS",
    "formats_layout extended usage compute PASS",
    "formats_layout relaxed layout compute PASS",
    "formats_layout mutable-format draw PASS",
    "formats_layout mutable resolve alias PASS",
    "test_formats_layout: PASS",
)


def skip(message: str) -> None:
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, dump_dir: str,
        log_path: str) -> tuple[int, str]:
    os.makedirs(dump_dir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_FORMATS_OUT": dump_dir,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read()


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)
    ref_dir = os.path.join(outdir, "ref")
    rtl_dir = os.path.join(outdir, "rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir,
                          os.path.join(outdir, "ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir,
                          os.path.join(outdir, "rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")
    failures: list[str] = []
    if ref_rc != 0:
        failures.append("host RefBackend run failed")
    if rtl_rc != 0:
        failures.append("RTL SimBackend run failed")
    for marker in MARKERS:
        if marker not in ref_log:
            failures.append(f"host run missing marker: {marker}")
        if marker not in rtl_log:
            failures.append(f"RTL run missing marker: {marker}")
    if ("using the Verilator RTL simulator backend" not in rtl_log and
            "Aurora GPU (AISA SimBackend)" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    kernels = re.findall(
        r"aurora-sim: kernel '[^']*': \d+ workgroup\(s\) x \d+ thread\(s\), "
        r"cycles=(\d+)", rtl_log)
    draws = rtl_log.count("aurora-gfx-rtl: draw")
    print(f"info: RTL compute dispatches={len(kernels)}, draws={draws}")
    if len(kernels) < 9:
        failures.append(f"RTL executed only {len(kernels)} compute dispatches, "
                        "expected >= 9")
    if draws < 5:
        failures.append(f"RTL executed only {draws} draws, expected >= 5")
    if "aurora-rtl: raster" not in rtl_log or "aurora-rtl: rop" not in rtl_log:
        failures.append("RTL draws did not execute rasterizer/ROP")

    dumps: dict[str, bytes] = {}
    total_bytes = 0
    total_diff = 0
    for name, want in CASES.items():
        rp = os.path.join(ref_dir, name)
        tp = os.path.join(rtl_dir, name)
        ref = open(rp, "rb").read() if os.path.exists(rp) else b""
        rtl = open(tp, "rb").read() if os.path.exists(tp) else b""
        if len(ref) != want or len(rtl) != want:
            failures.append(f"{name}: bad dump sizes {len(ref)}/{len(rtl)} "
                            f"(expected {want})")
            continue
        dumps[name] = ref
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        total_bytes += len(ref)
        total_diff += diff
        print(f"info: {name}: {len(ref)} bytes, {diff} diffs")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(f"{name}: {diff} RefBackend-vs-RTL diffs, first "
                            f"byte {first}")
    if dumps.get("sample_srgb_mutable.bin") != dumps.get(
            "sample_srgb_native.bin"):
        failures.append("mutable sRGB sampling differs from native sRGB")
    if dumps.get("sample_srgb_mutable.bin") == dumps.get(
            "sample_unorm_mutable.bin"):
        failures.append("sRGB and UNORM mutable sampling dumps are identical")
    if dumps.get("draw_srgb_mutable.bin") != dumps.get(
            "draw_srgb_native.bin"):
        failures.append("mutable sRGB draw differs from native sRGB draw")
    if dumps.get("draw_srgb_mutable.bin") == dumps.get(
            "draw_unorm_native.bin"):
        failures.append("sRGB and UNORM draw dumps are identical")
    if dumps.get("draw_ext_usage.bin") != dumps.get(
            "draw_unorm_native.bin"):
        failures.append("extended-usage draw differs from native UNORM draw")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"formats_layout_rtl: PASS ({len(CASES)} dumps, {total_bytes} bytes, "
          f"{total_diff} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
