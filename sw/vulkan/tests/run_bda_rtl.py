#!/usr/bin/env python3
"""RefBackend vs RTL differential for the G5.xb bounded BDA slice.

Runs ``test_bda`` through the ICD on the host RefBackend and the Verilator RTL
SimBackend with ``AURORA_BDA_DUMP`` set.  The executable validates extension/
feature gating, capture-replay/multi-device rejection, pipeline gating without
the bufferDeviceAddress feature, a 32-lane buffer_reference breadth kernel
(scalar/vector/64-bit/pointer loads and stores, dynamic indexing, divergent
lane-0 block) and loud rejection of null/misaligned device addresses.  Both
backends must pass and the address-free output/node/arrays dump must be
byte-identical.

Usage: run_bda_rtl.py <test_bda> <icd.json> <outdir> [repo_root]
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
# breadth out/arrays/node (288+256+24) + master graph/atomics/ptr ops
# (4+4+36) + K3 graph/select/atomic-barrier outputs (384+384+148) -- all
# address-free.
DUMP_BYTES = 288 + 256 + 24 + 4 + 4 + 36 + 384 + 384 + 148


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_BDA_DUMP": out,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    try:
        os.unlink(out)
    except FileNotFoundError:
        pass
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read()


def main() -> int:
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    repo = sys.argv[4] if len(sys.argv) == 5 else os.getcwd()
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        for candidate in (
                os.path.join(repo, "build", "obj_dir", "aurora_sim"),
                os.path.join(os.getcwd(), "build", "obj_dir", "aurora_sim")):
            if os.access(candidate, os.X_OK):
                sim = candidate
                break
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.environ["AURORA_SIM"] = os.path.abspath(sim)
    os.makedirs(outdir, exist_ok=True)

    ref_out = os.path.join(outdir, "bda_ref.bin")
    rtl_out = os.path.join(outdir, "bda_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out,
                               os.path.join(outdir, "bda_ref.log"))
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out,
                               os.path.join(outdir, "bda_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("the RefBackend run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_bda: PASS" not in ref_log:
        failures.append("RefBackend run did not report PASS")
    if "test_bda: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on the SimBackend")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        for marker in (
            "BDA API: extension/feature gating ok",
            "BDA breadth: 32 lanes",
            "BDA graph loop/pointer phi exact",
            "BDA atomic/barrier exact",
            "BDA pointer ops (compare/diff/PtrAccessChain) exact",
            "BDA graph/atomics: pointer phi/select/atomics/barrier exact",
            "BDA negative: null address rejected",
            "BDA negative: misaligned address rejected",
            "BDA atomic negative: null address rejected",
            "BDA atomic negative: misaligned address rejected",
        ):
            if marker not in log:
                failures.append(f"{backend} run did not execute {marker}")
    cycles = re.findall(
        r"aurora-sim: kernel '[^']*': (\d+) workgroup\(s\) x (\d+) thread\(s\), "
        r"cycles=(\d+)", rtl_log)
    if len(cycles) < 4:
        failures.append(
            f"RTL run dispatched only {len(cycles)} of 4 positive BDA kernels")
    else:
        print("info: RTL BDA dispatches: " + ", ".join(
            f"{wg}x{th} wg/thread cycles={cyc}" for wg, th, cyc in cycles))

    ref = open(ref_out, "rb").read() if os.path.exists(ref_out) else b""
    rtl = open(rtl_out, "rb").read() if os.path.exists(rtl_out) else b""
    if len(ref) != DUMP_BYTES or len(rtl) != DUMP_BYTES:
        failures.append(f"dump size {len(ref)}/{len(rtl)} != {DUMP_BYTES}")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: dump {len(ref)} bytes, {diff} RefBackend-vs-RTL byte "
              "differences")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(
                f"{diff} RefBackend-vs-RTL byte differences, first at {first}")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("bda_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
