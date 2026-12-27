#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for the Vulkan 1.1 core API slice.

Runs ``test_core11_api`` on both the host RefBackend and the RTL SimBackend.
The executable covers the single-device-group API contract/negative matrix,
bind/get-memory-requirements2, maintenance2 point clipping/input-attachment
aspects/image-view usage, maintenance1 negative viewport height and the
legacy gating, plus byte-compared dumps for negative/zero viewport height,
front-facing winding flip, all-clip-plane point clipping, device-group device
render area, vkCmdDispatchBase base-group offsets and gl_DeviceIndex.  Every
dump must be byte-identical between
RefBackend and RTL, and the RTL run must execute real draw/raster/shade/ROP
work.

Usage: run_core11_api_rtl.py <test_core11_api> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 7200
CASES = (
    "neg_pos.bin",
    "neg_neg.bin",
    "neg_zero.bin",
    "facing_pos.bin",
    "facing_neg.bin",
    "point_clip.bin",
    "group_area.bin",
    "group_area_ignore_outer.bin",
    "dispatch_base.bin",
    "dispatch_base_offset.bin",
    "dispatch_base_builtins.bin",
    "device_index.bin",
)
MARKERS = (
    "core11 api contract PASS",
    "core11 device group contract/negative PASS",
    "core11 bind/memory/submit contract PASS",
    "core11 descriptor support contract PASS",
    "core11 viewport/render PASS",
    "core11 maintenance2 contract PASS",
    "core11 maintenance1 legacy gating PASS",
    "test_core11_api: PASS",
)


def skip(message: str) -> None:
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, dump_dir: str,
        log_path: str):
    os.makedirs(dump_dir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_CORE11_OUT": dump_dir,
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
    failures: list[str] = []
    ref_dir = os.path.join(outdir, "ref")
    rtl_dir = os.path.join(outdir, "rtl")
    ref_rc, ref_log = run(test, icd, "ref", outdir, ref_dir,
                          os.path.join(outdir, "ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", outdir, rtl_dir,
                          os.path.join(outdir, "rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    for marker in MARKERS:
        if marker not in ref_log:
            failures.append(f"host run missing marker: {marker}")
        if marker not in rtl_log:
            failures.append(f"RTL run missing marker: {marker}")
    if ("using the Verilator RTL simulator backend" not in rtl_log or
            "aurora-gfx-rtl: draw" not in rtl_log or
            "aurora-rtl: raster" not in rtl_log):
        failures.append("RTL run did not use the real SimBackend draw path")
    if "aurora-sim: kernel" not in rtl_log:
        failures.append("RTL run did not execute any simulator kernel")
    for marker, label, minimum in (
            ("aurora-gfx-rtl: draw", "draw", 6),
            ("aurora-rtl: raster", "raster", 6),
            ("aurora-rtl: shade", "shade", 6),
            ("aurora-rtl: rop", "rop", 6)):
        count = rtl_log.count(marker)
        print(f"info: RTL {label} events: {count}")
        if count < minimum:
            failures.append(
                f"RTL run executed only {count} {label} event(s), expected "
                f">= {minimum}")

    total_bytes = 0
    total_diff = 0
    expected_sizes = {name: 256 for name in CASES}
    expected_sizes["dispatch_base_builtins.bin"] = 25600
    for name in CASES:
        ref_path = os.path.join(ref_dir, name)
        rtl_path = os.path.join(rtl_dir, name)
        ref = open(ref_path, "rb").read() if os.path.exists(ref_path) else b""
        rtl = open(rtl_path, "rb").read() if os.path.exists(rtl_path) else b""
        want = expected_sizes[name]
        if len(ref) != want or len(rtl) != len(ref):
            failures.append(
                f"{name}: bad dump sizes {len(ref)}/{len(rtl)} "
                f"(expected {want})")
            continue
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        total_bytes += len(ref)
        total_diff += diff
        print(f"info: {name}: {len(ref)} bytes, {diff} byte differences")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(f"{name}: {diff} ref/RTL byte differences, first "
                            f"at byte {first}")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"core11_api_rtl: PASS ({len(CASES)} dumps, {total_bytes} bytes, "
          f"{total_diff} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
