#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for Vulkan 1.1 maintenance1/2/3 features.

Runs ``test_maintenance123`` on both the host RefBackend and the Verilator RTL
SimBackend.  The executable covers maintenance1 3D <-> 2D-array copies and
TrimCommandPool, maintenance2 2D/2D_ARRAY views of 3D images (sampling and
render-pass clears/draws), VK_EXT_image_2d_view_of_3d flagged 3D images sampled
and stored through 2D views, block-texel views of BC1 images (storage compute and
compressed attachments), input-attachment aspect validation, and maintenance3
descriptor layout support/limits.  Every dump must be byte-identical between
RefBackend and RTL, and the RTL run must execute real compute dispatches and
draw/ROP work.

Usage: run_maintenance123_rtl.py <test_exe> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 7200
CASES = {
    "maint_copy_3d_to_2d.bin": 8 * 4 * 3 * 4,
    "maint_copy_2d_to_3d.bin": 8 * 4 * 3 * 4,
    "maint3d_2d_sample.bin": 64 * 16,
    "maint3d_2dview_sample.bin": 64 * 16,
    "maint3d_2dview_storage.bin": 64 * 4,
    "maint3d_array_fetch.bin": 32 * 16,
    "maint3d_render_2d_array.bin": 8 * 8 * 3 * 4,
    "maint3d_storage_slice.bin": 8 * 8 * 4,
    "maint3d_dynamic_slice.bin": 8 * 8 * 3 * 4,
    "maint3d_depth_dynamic_slice.bin": 8 * 8 * 3 * 4,
    "maint_block_storage_out.bin": 128,
    "maint_block_storage_img.bin": 32,
    "maint_block_attach_clear.bin": 32,
    "maint_block_attach_draw.bin": 32,
    "maint_block_fetch.bin": 64 * 16,
    "maint_block_sample.bin": 64 * 16,
    "maint_block_r32g32_fetch.bin": 64 * 16,
    "maint_block_r32g32_sample.bin": 64 * 16,
    "maint_block_rgba32_sample.bin": 64 * 16,
    "ls_none_color_preserve.bin": 8 * 8 * 4,
    "ls_none_color_load_preserve.bin": 8 * 8 * 4,
    "ls_none_color_store_preserve.bin": 8 * 8 * 4,
    "ls_none_draw.bin": 8 * 8 * 4,
    "ls_none_store_draw.bin": 8 * 8 * 4,
    "ls_none_ds_preserve.bin": 8 * 8 * 4,
    "ls_none_ds_stencil_clear.bin": 8 * 8 * 4,
    "ls_none_subpass_preserve.bin": 8 * 8 * 4,
}
MARKERS = (
    "maintenance1 copy/trim contract PASS",
    "maintenance2 3d-view contract PASS",
    "image2dview3d contract PASS",
    "maintenance2 block-texel contract PASS",
    "maintenance2 input-aspect contract PASS",
    "maintenance3 contract PASS",
    "load_store_op_none contract PASS",
    "test_maintenance123: PASS",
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
        "AURORA_VK_MAINT123_OUT": dump_dir,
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
    if len(kernels) < 3:
        failures.append(f"RTL executed only {len(kernels)} compute dispatches, "
                        "expected >= 3")
    if draws < 2:
        failures.append(f"RTL executed only {draws} draws, expected >= 2")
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
    if dumps.get("maint_block_attach_clear.bin") == dumps.get(
            "maint_block_attach_draw.bin"):
        failures.append("block attachment clear and draw dumps are identical")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"maintenance123_rtl: PASS ({len(CASES)} dumps, {total_bytes} bytes, "
          f"{total_diff} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
