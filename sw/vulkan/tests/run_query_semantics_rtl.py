#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for Vulkan query core/normalization rules.

Runs test_query_semantics on the host RefBackend (full positive/negative
matrix) and on the RTL SimBackend (multiview query-ring smoke subset) and
compares the normalized query availability/value dump byte-for-byte.  The RTL
log must show the real SimBackend CP TIMESTAMP, CP QUERY_BEGIN/QUERY_END and
PipelineStats hardware commands.

Usage: run_query_semantics_rtl.py <test_query_semantics> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""
from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 7200


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, outdir: str,
             extra_args: list[str], log_path: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_QUERY_OUT": outdir,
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
    if "test_query_semantics: PASS" not in ref_log:
        failures.append("host run missing PASS marker")
    if "test_query_semantics: PASS" not in rtl_log:
        failures.append("RTL run missing PASS marker")
    if ("using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the real SimBackend")
    for marker, label, minimum in (
            ("aurora-rtl: query begin", "CP query begin", 2),
            ("aurora-rtl: query end", "CP query end", 2),
            ("aurora-rtl: pipeline-statistics begin",
             "PipelineStats begin", 1),
            ("aurora-rtl: timestamp query", "CP timestamp", 2)):
        count = rtl_log.count(marker)
        print(f"info: RTL {label} events: {count}")
        if count < minimum:
            failures.append(
                f"RTL run executed only {count} {label} event(s), expected "
                f">= {minimum}")

    ref_dump = os.path.join(ref_dir, "query_results.bin")
    rtl_dump = os.path.join(rtl_dir, "query_results.bin")
    ref_bytes = open(ref_dump, "rb").read() if os.path.exists(ref_dump) else b""
    rtl_bytes = open(rtl_dump, "rb").read() if os.path.exists(rtl_dump) else b""
    if not ref_bytes:
        failures.append("host query result dump is empty")
    if not rtl_bytes:
        failures.append("RTL query result dump is empty")
    if ref_bytes and rtl_bytes and ref_bytes != rtl_bytes:
        diff = sum(1 for a, b in zip(ref_bytes, rtl_bytes) if a != b)
        failures.append(
            f"query result dump differs: {len(ref_bytes)}/{len(rtl_bytes)} "
            f"bytes, {diff} differences")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print(f"query_semantics_rtl: PASS ({len(ref_bytes)}-byte dump identical)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
