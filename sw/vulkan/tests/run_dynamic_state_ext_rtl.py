#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for VK_EXT_extended_dynamic_state(2).

Runs ``test_dynamic_state_ext`` with the compact RTL subset on the host
RefBackend and the RTL SimBackend.  The subset covers all-state snapshot
equivalence (RenderPass + static fallback + invalid setters ignored), dynamic
cull/front-face output changes, dynamic depth test/write/compare/bounds, the
EDS2 logic-op state, and dynamic indexed triangle-strip primitive restart.
Every dumped colour target must be byte-identical between the two backends and
the RTL log must show the real draw/raster/shade/ROP path.

Usage: run_dynamic_state_ext_rtl.py <test_dynamic_state_ext> <icd.json> <outdir>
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
    "cull_front_ccw.bin",
    "cull_front_cw.bin",
    "depth_dynamic.bin",
    "logic_op_xor.bin",
    "restart.bin",
    "vertex_input_dynamic.bin",
    "discard_inclusive.bin",
    "discard_exclusive.bin",
    "discard_zero_area_inclusive.bin",
    "discard_dynamic_update.bin",
    "discard_dynamic_mode.bin",
    "discard_dynamic_disabled.bin",
    "discard_dynamic_enabled_inclusive.bin",
    "discard_dynamic_enabled_exclusive.bin",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, log_path: str):
    dump_dir = os.path.join(outdir, backend)
    os.makedirs(dump_dir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_DYNSTATE_EXT_OUT": dump_dir,
        "AURORA_VK_DYNSTATE_EXT_RTL": "1",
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
        test, icd, "ref", outdir, os.path.join(outdir, "ref.log"))
    rtl_rc, rtl_log, rtl_dir = run(
        test, icd, "sim", outdir, os.path.join(outdir, "rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_dynamic_state_ext: PASS" not in ref_log:
        failures.append("host run did not report PASS")
    if "test_dynamic_state_ext: PASS" not in rtl_log:
        failures.append("RTL run did not report PASS")
    if "using the Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    # Eight draws execute the subset; the cull-front/CCW and culled draw cases
    # produce no fragment shade events, so require at least six shade events.
    for marker, label, minimum in (
            ("aurora-gfx-rtl: draw", "draw", 8),
            ("aurora-rtl: raster", "raster", 8),
            ("aurora-rtl: shade", "shade", 6),
            ("aurora-rtl: rop", "rop", 6)):
        count = rtl_log.count(marker)
        print(f"info: RTL {label} events: {count}")
        if count < minimum:
            failures.append(
                f"RTL run executed only {count} {label} event(s), "
                f"expected >={minimum}")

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
    print(f"dynamic_state_ext_rtl: PASS ({len(CASES)} dumps, {total_bytes} "
          f"bytes, {total_diff} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
