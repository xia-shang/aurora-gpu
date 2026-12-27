#!/usr/bin/env python3
"""RefBackend vs RTL differential for bounded VK_KHR_variable_pointers.

Runs ``test_variable_pointers`` through the ICD on the host RefBackend and the
Verilator RTL SimBackend with ``AURORA_VP_DUMP`` set.  The executable validates
extension/feature gating, StorageBuffer/Workgroup pointer variables, pointer
select/copy/phi/function-parameter lowering, robust guarded LDG/STG windows,
Workgroup LDS/STS/ATOMS paths and loud negative-matrix rejection.  Both
backends must pass and the address-free 320-byte output/data dump must be
byte-identical.

Usage: run_variable_pointers_rtl.py <test_variable_pointers> <icd.json> <outdir> [repo_root]
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
DUMP_BYTES = 96 + 96 + 96 + 32 + 192 + 192 + 4 + 128 + 64 + 320 + 192 + 80 + 32 + 40 + 68


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VP_DUMP": out,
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

    ref_out = os.path.join(outdir, "varptr_ref.bin")
    rtl_out = os.path.join(outdir, "varptr_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out,
                               os.path.join(outdir, "varptr_ref.log"))
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out,
                               os.path.join(outdir, "varptr_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("the RefBackend run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_variable_pointers: PASS\n" not in ref_log:
        failures.append("RefBackend run did not report PASS")
    if "test_variable_pointers: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on the SimBackend")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        for marker in (
            "VariablePointers API: extension/feature gating ok",
            "VariablePointers storage: pointer variables/select/copy/private/"
            "function param/atomic exact",
            "VariablePointers storage phi: pointer loop phi exact",
            "VariablePointers guarded: robust LDG/STG window exact",
            "VariablePointers workgroup: pointer variables/select/copy/phi/"
            "barrier/atomics exact",
            "VariablePointers spec returns: pointer return/null/select exact",
            "VariablePointers spec array returns: pointer-to-array return/"
            "private init exact",
            "VariablePointers spec private param: Private pointer "
            "parameter/shared global exact",
            "VariablePointers spec workgroup returns: workgroup pointer "
            "return/init/phi/ptrchain exact",
            "VariablePointers spec descriptor array: per-element pointer "
            "robust window exact",
            "VariablePointers spec compare: OpPtrEqual/NotEqual/Diff "
            "storage+workgroup exact",
            "VariablePointers spec aggregate pointers: array/struct pointer "
            "variables exact",
            "VariablePointers spec struct copy: struct constant/load/store/"
            "OpCopyMemory exact",
            "VariablePointers spec descriptor array select: selected "
            "descriptor-array pointer exact",
            "VariablePointers spec workgroup null: null comparison/select "
            "exact",
            "VariablePointers spec loop compare: ptr phi/preheader/negative "
            "ptrchain exact",
            "VariablePointers negatives: compiler/class/capability gating "
            "rejected",
        ):
            if marker not in log:
                failures.append(f"{backend} run did not execute {marker}")
    cycles = re.findall(
        r"aurora-sim: kernel '[^']*': (\d+) workgroup\(s\) x (\d+) thread\(s\), "
        r"cycles=(\d+)", rtl_log)
    if len(cycles) < 15:
        failures.append(
            f"RTL run dispatched only {len(cycles)} of 15 positive "
            "variable-pointer kernels")
    else:
        print("info: RTL variable-pointer dispatches: " + ", ".join(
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
    print("variable_pointers_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
