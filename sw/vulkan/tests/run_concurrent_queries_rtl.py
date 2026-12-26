#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for bounded concurrent queries.

Runs ``test_concurrent_queries`` on the host RefBackend (full positive and
negative matrix) and on the RTL SimBackend (positive suite) and compares the
deterministic concurrent-query result dump byte-for-byte.  The RTL log must
show the real SimBackend graphics draw, CP QUERY_BEGIN/QUERY_END occlusion
paths and PipelineStats hardware zero/add paths.

Usage: run_concurrent_queries_rtl.py <test_concurrent_queries> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys

TIMEOUT = 7200


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def parse_dump(path: str) -> list[tuple[str, list[int]]]:
    data = open(path, "rb").read()
    off = 0
    records = []
    while off < len(data):
        (label_len,) = struct.unpack_from("<I", data, off)
        off += 4
        label = data[off:off + label_len].decode("ascii")
        off += label_len
        (count,) = struct.unpack_from("<I", data, off)
        off += 4
        values = list(struct.unpack_from(f"<{count}Q", data, off))
        off += 8 * count
        records.append((label, values))
    return records


def run_test(test: str, icd: str, backend: str, outdir: str,
             extra_args: list[str], log_path: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_CONCURRENT_OUT": outdir,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test] + extra_args, env=env, stdout=log,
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
    ref_rc, ref_log = run_test(
        test, icd, "ref", ref_dir, [],
        os.path.join(outdir, "ref.log"))
    rtl_rc, rtl_log = run_test(
        test, icd, "sim", rtl_dir, ["smoke"],
        os.path.join(outdir, "rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures: list[str] = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_concurrent_queries: PASS" not in ref_log:
        failures.append("host run missing PASS marker")
    if "test_concurrent_queries: PASS" not in rtl_log:
        failures.append("RTL run missing PASS marker")
    if ("using the Verilator RTL simulator backend" not in rtl_log or
            "aurora-gfx-rtl: draw" not in rtl_log):
        failures.append("RTL run did not use the real SimBackend draw path")
    for marker, label, minimum in (
            ("aurora-gfx-rtl: draw", "draw", 4),
            ("aurora-rtl: query begin", "CP query begin", 5),
            ("aurora-rtl: query end", "CP query end", 5),
            ("aurora-rtl: pipeline-statistics begin",
             "PipelineStats begin", 5)):
        count = rtl_log.count(marker)
        print(f"info: RTL {label} events: {count}")
        if count < minimum:
            failures.append(
                f"RTL run executed only {count} {label} event(s), expected "
                f">= {minimum}")

    ref_dump = os.path.join(ref_dir, "concurrent_results.bin")
    rtl_dump = os.path.join(rtl_dir, "concurrent_results.bin")
    ref_bytes = open(ref_dump, "rb").read() if os.path.exists(ref_dump) else b""
    rtl_bytes = open(rtl_dump, "rb").read() if os.path.exists(rtl_dump) else b""
    if not ref_bytes:
        failures.append("host concurrent result dump is empty")
    if not rtl_bytes:
        failures.append("RTL concurrent result dump is empty")
    if ref_bytes and rtl_bytes:
        if ref_bytes != rtl_bytes:
            diff = sum(1 for a, b in zip(ref_bytes, rtl_bytes) if a != b)
            failures.append(
                f"concurrent result dump differs: {len(ref_bytes)}/"
                f"{len(rtl_bytes)} bytes, {diff} differences")
        else:
            records = parse_dump(ref_dump)
            print(f"info: {len(ref_bytes)}-byte result dump identical, "
                  f"{len(records)} records")
            for label, values in records:
                print(f"info: {label}: {values}")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("concurrent_queries_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
