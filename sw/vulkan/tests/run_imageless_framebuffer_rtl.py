#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for VK_KHR_imageless_framebuffer.

Runs ``test_imageless_framebuffer`` once on the host RefBackend and once on
the RTL SimBackend.  The executable covers extension/feature/device-create
gating, imageless framebuffer/create and begin attachment validation plus
positive rendering through the same attachment/view/ROP path.  The same
imageless framebuffer is rendered with two view sets, and secondary, MRT,
depth, 4x/8x MSAA resolve, partial render area and dynamic-rendering outputs
are dumped.  Every RefBackend dump must match the RTL dump byte-for-byte and
the RTL run must execute real draw, raster, shade and ROP work.

Usage: run_imageless_framebuffer_rtl.py <test_exe> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 7200
CASES = (
    "reuse_clear_a.bin",
    "reuse_clear_b.bin",
    "reuse_draw_c.bin",
    "reuse_draw_d.bin",
    "clear_attach.bin",
    "secondary_draw.bin",
    "mrt_att0.bin",
    "mrt_att1.bin",
    "mrt_att2.bin",
    "mrt_att3.bin",
    "depth_color.bin",
    "msaa4_resolve.bin",
    "msaa8_resolve.bin",
    "render_area.bin",
    "dynamic.bin",
)
MARKERS = (
    "imageless framebuffer extension/feature contract PASS",
    "imageless framebuffer device gating PASS",
    "imageless framebuffer create/begin negative matrix PASS",
    "imageless framebuffer positive matrix PASS",
    "test_imageless_framebuffer: PASS",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, dump_dir: str, log_path: str):
    os.makedirs(dump_dir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_IMAGELESS_OUT": dump_dir,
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
    ref_rc, ref_log = run(test, icd, "ref", ref_dir,
                          os.path.join(outdir, "ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir,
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
    for marker, label, minimum in (
            ("aurora-gfx-rtl: draw", "draw", 8),
            ("aurora-rtl: raster", "raster", 8),
            ("aurora-rtl: shade", "shade", 8),
            ("aurora-rtl: rop", "rop", 8)):
        count = rtl_log.count(marker)
        print(f"info: RTL {label} events: {count}")
        if count < minimum:
            failures.append(
                f"RTL run executed only {count} {label} event(s), expected "
                f">= {minimum}")

    ref_dumps: dict[str, bytes] = {}
    rtl_dumps: dict[str, bytes] = {}
    total_bytes = 0
    total_diff = 0
    for name in CASES:
        ref_path = os.path.join(ref_dir, name)
        rtl_path = os.path.join(rtl_dir, name)
        ref = open(ref_path, "rb").read() if os.path.exists(ref_path) else b""
        rtl = open(rtl_path, "rb").read() if os.path.exists(rtl_path) else b""
        if len(ref) != 8 * 8 * 4 or len(rtl) != len(ref):
            failures.append(f"{name}: bad dump sizes {len(ref)}/{len(rtl)}")
            continue
        ref_dumps[name] = ref
        rtl_dumps[name] = rtl
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        total_bytes += len(ref)
        total_diff += diff
        print(f"info: {name}: {len(ref)} bytes, {diff} byte differences")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(f"{name}: {diff} ref/RTL byte differences, first "
                            f"at byte {first}")

    if ref_dumps.get("reuse_clear_a.bin") == ref_dumps.get("reuse_clear_b.bin"):
        failures.append("same-framebuffer two-view-set clear dumps are "
                        "identical")
    if ref_dumps.get("reuse_draw_c.bin") != ref_dumps.get("reuse_draw_d.bin"):
        failures.append("same-framebuffer two-view-set draw dumps differ")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"imageless_framebuffer_rtl: PASS ({len(CASES)} dumps, "
          f"{total_bytes} bytes, {total_diff} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
