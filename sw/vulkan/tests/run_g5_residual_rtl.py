#!/usr/bin/env python3
"""RefBackend vs RTL differential for Batch-15 G5 residual slices R1-R5.

Runs ``test_g5_residual`` on both backends, requires all positive and negative
markers, eight 32-thread RTL dispatches and a byte-exact deterministic dump.

Usage: run_g5_residual_rtl.py <test_g5_residual> <icd.json> <outdir> [repo]
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600

MARKERS = (
    "uniform residual: static/dynamic/type-negative exact",
    "uniform residual: robust1 all-or-nothing and robust2 component guards exact",
    "storage residual: 8 new formats + guards/query/format negatives exact",
    "storage shader/bound format mismatch rejected",
    "push residual: 8/16-bit/f16-bits push constants exact",
    "push negative: storageInputOutput16 rejected",
    "subgroup residual: 8/16-bit extended types exact",
    "subgroup negative: 64-bit forms rejected",
    "subgroup negative: clustered forms rejected",
    "spec residual: OpSpecConstantOp defaults exact",
    "spec negative: unsupported float OpSpecConstantOp rejected",
    "uniform negative: read-only store rejected",
    "uniform negative: missing Block decoration rejected",
    "uniform block descriptor-type mismatch rejected",
    "misaligned uniform dynamic offset rejected",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_G5_RESIDUAL_DUMP": out,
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

    ref_out = os.path.join(outdir, "g5_residual_ref.bin")
    rtl_out = os.path.join(outdir, "g5_residual_rtl.bin")
    ref_log_path = os.path.join(outdir, "g5_residual_ref.log")
    rtl_log_path = os.path.join(outdir, "g5_residual_rtl.log")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out, ref_log_path)
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out, rtl_log_path)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("RefBackend run failed")
    if rtl_rc != 0:
        failures.append("RTL run failed")
    if "test_g5_residual: PASS" not in ref_log:
        failures.append("RefBackend did not report PASS")
    if "test_g5_residual: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on SimBackend")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use SimBackend")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} missing marker: {marker}")
    cycles = re.findall(
        r"aurora-sim: kernel '[^']*': 1 workgroup\(s\) x 32 thread\(s\), "
        r"cycles=(\d+)", rtl_log)
    if len(cycles) < 8:
        failures.append(f"RTL executed only {len(cycles)} of 8 residual kernels")
    else:
        print("info: RTL residual kernel cycles: " + ", ".join(cycles[:8]))

    ref = open(ref_out, "rb").read() if os.path.exists(ref_out) else b""
    rtl = open(rtl_out, "rb").read() if os.path.exists(rtl_out) else b""
    if len(ref) == 0 or len(rtl) == 0:
        failures.append("residual dump is empty")
    elif len(ref) != len(rtl):
        failures.append(f"dump length mismatch {len(ref)} != {len(rtl)}")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: dump {len(ref)} bytes, {diff} RefBackend-vs-RTL "
              "byte differences")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(
                f"{diff} RefBackend-vs-RTL byte differences, first at {first}")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("g5_residual_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
