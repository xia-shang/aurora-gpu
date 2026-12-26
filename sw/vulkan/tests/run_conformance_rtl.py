#!/usr/bin/env python3
"""Host RefBackend vs RTL SimBackend conformance/query differential (K5).

Runs ``test_conformance`` on both backends and requires identical query/format/
feature matrices, descriptor update-after-bind/lifetime results and a real RTL
dispatch, plus all negative validation markers.

Usage: run_conformance_rtl.py <test_conformance> <icd.json> <outdir> [repo]
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
DUMP_BYTES = 0


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_CONFORMANCE_DUMP": out,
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

    ref_out = os.path.join(outdir, "conformance_ref.bin")
    rtl_out = os.path.join(outdir, "conformance_rtl.bin")
    ref_log_path = os.path.join(outdir, "conformance_ref.log")
    rtl_log_path = os.path.join(outdir, "conformance_rtl.log")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out, ref_log_path)
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out, rtl_log_path)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("RefBackend run failed")
    if rtl_rc != 0:
        failures.append("RTL run failed")
    if "test_conformance: PASS" not in ref_log:
        failures.append("RefBackend did not report PASS")
    if "test_conformance: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on SimBackend")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use SimBackend")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        for marker in (
            "update-after-bind observed at submission (201)",
            "pool reset/reallocate/recreated pipeline dispatch",
            "freed/reallocated descriptor set dispatch",
            "unsupported core feature refused",
            "unsupported extension refused",
            "shaderFloat64 feature refused",
            "pipeline with mismatched descriptor layout rejected",
            "33-element buffer array rejected",
            "separate-sampler array accepted",
            "zero descriptor count reserved accepted",
        ):
            if marker not in log:
                failures.append(f"{backend} missing marker: {marker}")
    cycles = re.findall(
        r"aurora-sim: kernel '[^']*': 1 workgroup\(s\) x 1 thread\(s\), "
        r"cycles=(\d+)", rtl_log)
    if len(cycles) < 3:
        failures.append(
            f"RTL executed only {len(cycles)} of 3 conformance kernels")
    else:
        print("info: RTL conformance kernel cycles: " + ", ".join(cycles))

    ref = open(ref_out, "rb").read() if os.path.exists(ref_out) else b""
    rtl = open(rtl_out, "rb").read() if os.path.exists(rtl_out) else b""
    if len(ref) == 0 or len(rtl) == 0:
        failures.append("query/format matrix dump is empty")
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
    print("conformance_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
