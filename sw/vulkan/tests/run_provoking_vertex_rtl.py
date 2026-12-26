#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for VK_EXT_provoking_vertex.

Runs ``test_provoking_vertex`` once on the host RefBackend and once on the RTL
SimBackend.  The executable covers extension/feature/property queries, feature
and pipeline-create gating, invalid enum/duplicate negatives, and FIRST/LAST
flat-varying draws across triangle list/strip/fan/adjacency-strip, line list,
polygon LINE/POINT, dynamic mode, and per-pipeline mode switches in one render
pass.  Every positive target dump must be byte-identical between both backends,
each FIRST/LAST dump pair must differ, and the RTL run must execute real draw,
raster, shade and ROP work.

Usage: run_provoking_vertex_rtl.py <test_provoking_vertex> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 7200
CASES = (
    "list_first.bin",
    "list_last.bin",
    "strip_first.bin",
    "strip_last.bin",
    "fan_first.bin",
    "fan_last.bin",
    "adj_strip_first.bin",
    "adj_strip_last.bin",
    "line_first.bin",
    "line_last.bin",
    "poly_line_first.bin",
    "poly_line_last.bin",
    "poly_point_first.bin",
    "poly_point_last.bin",
    "dynamic_first.bin",
    "dynamic_last.bin",
    "per_pipeline.bin",
)
PAIRS = (
    ("list", "list_first.bin", "list_last.bin"),
    ("strip", "strip_first.bin", "strip_last.bin"),
    ("fan", "fan_first.bin", "fan_last.bin"),
    ("adj_strip", "adj_strip_first.bin", "adj_strip_last.bin"),
    ("line", "line_first.bin", "line_last.bin"),
    ("poly_line", "poly_line_first.bin", "poly_line_last.bin"),
    ("poly_point", "poly_point_first.bin", "poly_point_last.bin"),
    ("dynamic", "dynamic_first.bin", "dynamic_last.bin"),
)
MARKERS = (
    "provoking vertex extension/properties contract PASS",
    "provoking vertex negative matrix PASS",
    "provoking vertex positive matrix PASS",
    "test_provoking_vertex: PASS",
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
        "AURORA_VK_PROVOKING_OUT": dump_dir,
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
    for marker, label, minimum in (
            ("aurora-gfx-rtl: draw", "draw", 16),
            ("aurora-rtl: raster", "raster", 16),
            ("aurora-rtl: shade", "shade", 16),
            ("aurora-rtl: rop", "rop", 16)):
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

    for label, first_name, last_name in PAIRS:
        first = ref_dumps.get(first_name)
        last = ref_dumps.get(last_name)
        if first is None or last is None:
            continue
        differing = sum(1 for a, b in zip(first, last) if a != b)
        print(f"info: {label}: FIRST vs LAST differs in {differing} bytes")
        if differing == 0:
            failures.append(f"{label}: FIRST and LAST flat-colour dumps are "
                            "identical")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"provoking_vertex_rtl: PASS ({len(CASES)} dumps, {total_bytes} "
          f"bytes, {total_diff} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
