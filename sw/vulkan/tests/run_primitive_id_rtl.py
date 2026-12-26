#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for the bounded fragment gl_PrimitiveID slice.

Runs ``test_primitive_id`` once on the host RefBackend and once on the RTL
SimBackend.  The executable covers the core fragment contract, the loud
negative pipeline/compiler matrix (vertex/compute/geometry stages, fragment
output, duplicate/alias/type/store declarations), and positive draws for
triangle list/strip/fan/adjacency-strip, points, lines, line strip, polygon
LINE/POINT modes, draw reset, instancing reset (firstInstance != 0) and
primitive restart.  Every positive target dump must be byte-identical between
both backends, and the RTL run must execute real draw, raster, shade and ROP
work for every case.

Usage: run_primitive_id_rtl.py <test_primitive_id> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 7200
CASES = (
    "tri_list.bin",
    "tri_strip.bin",
    "tri_fan.bin",
    "tri_adj_strip.bin",
    "point_list.bin",
    "line_list.bin",
    "line_strip.bin",
    "poly_line.bin",
    "poly_point.bin",
    "draw_reset.bin",
    "instance_reset.bin",
    "restart_strip.bin",
)
CASE_BYTES = 16 * 16 * 4
MARKERS = (
    "primitive id core fragment contract PASS",
    "primitive id negative matrix PASS",
    "primitive id positive matrix PASS",
    "test_primitive_id: PASS",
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
        "AURORA_VK_PRIMITIVE_ID_OUT": dump_dir,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    with open(log_path) as log:
        return proc.returncode, log.read()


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
    # 12 rendered dumps across 13 draws (draw_reset records two draws).
    for marker, label, minimum in (
            ("aurora-gfx-rtl: draw", "draw", len(CASES)),
            ("aurora-rtl: raster", "raster", len(CASES)),
            ("aurora-rtl: shade", "shade", len(CASES)),
            ("aurora-rtl: rop", "rop", len(CASES))):
        count = rtl_log.count(marker)
        print(f"info: RTL {label} events: {count}")
        if count < minimum:
            failures.append(
                f"RTL run executed only {count} {label} event(s), expected "
                f">= {minimum}")
    if rtl_log.count("aurora-gfx-rtl: draw") < len(CASES) + 1:
        failures.append("RTL draw count did not include both draw_reset draws")

    total_bytes = 0
    total_diff = 0
    for name in CASES:
        ref_path = os.path.join(ref_dir, name)
        rtl_path = os.path.join(rtl_dir, name)
        ref = open(ref_path, "rb").read() if os.path.exists(ref_path) else b""
        rtl = open(rtl_path, "rb").read() if os.path.exists(rtl_path) else b""
        if len(ref) != CASE_BYTES or len(rtl) != CASE_BYTES:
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
    print(f"primitive_id_rtl: PASS ({len(CASES)} dumps, {total_bytes} "
          f"bytes, {total_diff} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
