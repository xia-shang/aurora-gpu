#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for VK_EXT_index_type_uint8.

Runs ``test_index_type_uint8`` once on the host RefBackend and once on the RTL
SimBackend.  The test covers extension/alias enumeration, feature query and
device enablement, positive 8-bit indexed triangle list/strip/fan draws with
odd byte offsets, firstIndex, vertexOffset, 0xFF primitive restart, instancing
and indirect draws (each checked against independent expected pixel counts),
and the loud negative matrix (feature disabled, missing/invalid index buffers,
misaligned types, range/overflow submit failure).  Every positive colour target
must be byte-identical between the two backends and the RTL run must really
execute the draw/raster/shade/ROP path.

Usage: run_index_type_uint8_rtl.py <test_index_type_uint8> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 7200
CASES = (
    "list_offset.bin",
    "strip_restart.bin",
    "fan_restart.bin",
    "instanced.bin",
    "indirect.bin",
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
        "AURORA_VK_INDEX_UINT8_OUT": dump_dir,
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
    if "test_index_type_uint8: PASS" not in ref_log:
        failures.append("host run did not report PASS")
    if "test_index_type_uint8: PASS" not in rtl_log:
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
    print(f"index_type_uint8_rtl: PASS ({len(CASES)} dumps, {total_bytes} bytes, "
          f"{total_diff} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
