#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for primitive restart / index semantics.

Runs ``test_primitive_restart`` in its compact RTL-subset mode on the host
RefBackend and on the RTL SimBackend. The subset covers UINT8/UINT16 reset
values used as ordinary indices with restart disabled, UINT32 restart-enabled
segment boundaries, indexed-indirect restart-disabled/restart-enabled draws,
and VK_EXT_primitive_topology_list_restart triangle/line/point list and
adjacency-list restart draws.  Every positive colour target must be byte-identical between the two
backends and the RTL run must really execute the draw/raster/shade/ROP path.
The same process also runs the loud negative matrix on both backends.

Usage: run_primitive_restart_rtl.py <test_primitive_restart> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 7200
CASES = (
    "disabled_strip_u8.bin",
    "disabled_strip_u16.bin",
    "enabled_strip_u32.bin",
    "indirect_disabled_u8.bin",
    "indirect_enabled_u16.bin",
    # VK_EXT_primitive_topology_list_restart: list and adjacency-list
    # restarts on the RTL PrimitiveAssembler.
    "list_triangle_u16.bin",
    "list_line_u16.bin",
    "list_line_adj_u16.bin",
    "list_triangle_adj_u16.bin",
    "list_point_u16.bin",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, dump_dir: str,
        log_path: str):
    os.makedirs(dump_dir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_PRIMITIVE_RESTART_RTL": "1",
        "AURORA_VK_PRIMITIVE_RESTART_OUT": dump_dir,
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
    if "test_primitive_restart: PASS" not in ref_log:
        failures.append("host run did not report PASS")
    if "test_primitive_restart: PASS" not in rtl_log:
        failures.append("RTL run did not report PASS")
    if ("using the Verilator RTL simulator backend" not in rtl_log or
            "aurora-rtl: raster" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    for marker, label in (
            ("aurora-gfx-rtl: draw", "draw"),
            ("aurora-rtl: raster", "raster"),
            ("aurora-rtl: shade", "shade"),
            ("aurora-rtl: rop", "rop")):
        count = rtl_log.count(marker)
        print(f"info: RTL {label} events: {count}")
        if count < 5:
            failures.append(
                f"RTL run executed only {count} {label} event(s), expected >=5")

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
    print(f"primitive_restart_rtl: PASS ({len(CASES)} dumps, "
          f"{total_bytes} bytes, {total_diff} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
