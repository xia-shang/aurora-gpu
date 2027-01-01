#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for VK_EXT_extended_dynamic_state3 and
VK_EXT_color_write_enable.

Runs ``test_dynamic_state_eds3`` once on the host RefBackend and once on the
RTL SimBackend with the compact EDS3 subset enabled.  The compact subset covers
RenderPass static-vs-dynamic equivalence, dynamic depth clamp, polygon mode,
sample mask, 4x MSAA alpha-to-coverage/alpha-to-one with resolve,
colorWriteEnable, colorWriteMask, colorBlendEnable/colorBlendEquation, and
logicOpEnable; the host-only matrix covers the full negative/static-pNext/
secondary/reset/per-attachment/generic-equation breadth.  Every dumped colour/resolve target must be byte-identical
between both backends and the RTL log must show real draw/raster/shade/ROP work.

Usage: run_dynamic_state_eds3_rtl.py <test_dynamic_state_eds3> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""
from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 7200
CASES = (
    "equiv_rp_static.bin",
    "equiv_rp_dynamic.bin",
    "depth_clamp_off.bin",
    "depth_clamp_on.bin",
    "depth_clip_enabled.bin",
    "depth_clip_disabled.bin",
    "neg_one_to_one_off.bin",
    "neg_one_to_one_on.bin",
    "polygon_point.bin",
    "cw_disabled.bin",
    "cw_enabled.bin",
    "cwm_g.bin",
    "blend_add.bin",
    "logic_enabled.bin",
    "sample_mask_off.bin",
    "alpha2c_on.bin",
    "alpha2o_on.bin",
)
EQUAL_PAIRS = (
    ("equiv_rp", "equiv_rp_static.bin", "equiv_rp_dynamic.bin"),
)
DIFFER_PAIRS = (
    ("depth_clamp", "depth_clamp_off.bin", "depth_clamp_on.bin"),
    ("depth_clip", "depth_clip_enabled.bin", "depth_clip_disabled.bin"),
    ("neg_one_to_one", "neg_one_to_one_off.bin", "neg_one_to_one_on.bin"),
    ("cw", "cw_disabled.bin", "cw_enabled.bin"),
)

def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, dump_dir: str,
        log_path: str):
    os.makedirs(dump_dir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_EDS3_OUT": dump_dir,
        "AURORA_VK_EDS3_RTL": "1",
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read(), dump_dir


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)
    failures: list[str] = []
    ref_rc, ref_log, ref_dir = run(
        test, icd, "ref", outdir, os.path.join(outdir, "ref"),
        os.path.join(outdir, "ref.log"))
    rtl_rc, rtl_log, rtl_dir = run(
        test, icd, "sim", outdir, os.path.join(outdir, "rtl"),
        os.path.join(outdir, "rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    for log, label in ((ref_log, "host"), (rtl_log, "RTL")):
        if "test_dynamic_state_eds3: PASS" not in log:
            failures.append(f"{label} run did not report PASS")
    if ("using the Verilator RTL simulator backend" not in rtl_log or
            "aurora-gfx-rtl: draw" not in rtl_log or
            "aurora-rtl: raster" not in rtl_log):
        failures.append("RTL run did not use the real SimBackend draw path")
    for marker, label, minimum in (
            ("aurora-gfx-rtl: draw", "draw", 12),
            ("aurora-rtl: raster", "raster", 10),
            ("aurora-rtl: shade", "shade", 8),
            ("aurora-rtl: rop", "rop", 8)):
        count = rtl_log.count(marker)
        print(f"info: RTL {label} events: {count}")
        if count < minimum:
            failures.append(
                f"RTL run executed only {count} {label} event(s), "
                f"expected >= {minimum}")

    ref_dumps: dict[str, bytes] = {}
    rtl_dumps: dict[str, bytes] = {}
    total_bytes = 0
    total_diff = 0
    for name in CASES:
        ref_path = os.path.join(ref_dir, name)
        rtl_path = os.path.join(rtl_dir, name)
        ref = open(ref_path, "rb").read() if os.path.exists(ref_path) else b""
        rtl = open(rtl_path, "rb").read() if os.path.exists(rtl_path) else b""
        if len(ref) != 8 * 4 * 4 or len(rtl) != len(ref):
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
    for label, first_name, second_name in EQUAL_PAIRS:
        first = ref_dumps.get(first_name)
        second = ref_dumps.get(second_name)
        if first is None or second is None:
            continue
        if first != second:
            failures.append(f"{label}: static and dynamic dumps differ")
    for label, off_name, on_name in DIFFER_PAIRS:
        off = ref_dumps.get(off_name)
        on = ref_dumps.get(on_name)
        if off is None or on is None:
            continue
        differing = sum(1 for a, b in zip(off, on) if a != b)
        print(f"info: {label}: state change differs in {differing} bytes")
        if differing == 0:
            failures.append(f"{label}: state dumps are identical")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"dynamic_state_eds3_rtl: PASS ({len(CASES)} dumps, {total_bytes} "
          f"bytes, {total_diff} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
