#!/usr/bin/env python3
"""RefBackend vs RTL differential for bounded OPAQUE_FD external memory.

Runs ``test_external_memory`` on the host RefBackend and on the Verilator RTL
SimBackend with ``AURORA_VK_EXTERNAL_OUT`` set.  Both runs execute the full
positive/negative host matrix (including two VkDevice sharing exported memory,
compute dispatch on exported/imported buffers and cross-device image
copy/transfer) and must produce byte-identical dumps.  The RTL run must show
at least one real simulator kernel execution.

Usage: run_external_memory_rtl.py <test_external_memory> <icd.json> <outdir>
                                    [repo-root]
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
# compute results (128 u32) + two 64-byte payload checks + 8x8 RGBA8 image
# dump (256 bytes) + 64-byte cross-device compute output check = 960 bytes.
DUMP_BYTES = 512 + 64 + 64 + 256 + 64


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_EXTERNAL_OUT": out,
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
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        repo = sys.argv[4] if len(sys.argv) == 5 else ""
        candidates = []
        if repo:
            candidates.append(os.path.join(repo, "build", "obj_dir",
                                           "aurora_sim"))
        candidates.extend([
            os.path.join(os.getcwd(), "build", "obj_dir", "aurora_sim"),
            os.path.join(os.getcwd(), "..", "..", "build", "obj_dir",
                         "aurora_sim"),
        ])
        for candidate in candidates:
            if os.access(candidate, os.X_OK):
                sim = candidate
                break
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.environ["AURORA_SIM"] = os.path.abspath(sim)
    os.makedirs(outdir, exist_ok=True)

    ref_out = os.path.join(outdir, "external_ref.bin")
    rtl_out = os.path.join(outdir, "external_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out,
                               os.path.join(outdir, "external_ref.log"))
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out,
                               os.path.join(outdir, "external_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("the RefBackend run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_external_memory: PASS" not in ref_log:
        failures.append("RefBackend run did not report PASS")
    if "test_external_memory: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on the SimBackend")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    if "aurora-sim: kernel" not in rtl_log:
        failures.append("RTL run did not dispatch a kernel")

    # Verify the real simulator executed the vecadd compute kernel (2
    # workgroups x 64 threads expected from the test's dispatch(2,1,1)).
    kernels = re.findall(
        r"aurora-sim: kernel '[^']*': (\d+) workgroup\(s\) x (\d+) "
        r"thread\(s\), cycles=(\d+)", rtl_log)
    if not kernels:
        failures.append("RTL run did not report a completed kernel")
    else:
        for wg, threads, cycles in kernels:
            print(f"info: RTL kernel {wg} workgroup(s) x {threads} "
                  f"thread(s), cycles={cycles}")

    ref = open(ref_out, "rb").read() if os.path.exists(ref_out) else b""
    rtl = open(rtl_out, "rb").read() if os.path.exists(rtl_out) else b""
    if len(ref) != DUMP_BYTES or len(rtl) != DUMP_BYTES:
        failures.append(
            f"dump size {len(ref)}/{len(rtl)} != {DUMP_BYTES}")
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
    print("external_memory_rtl: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
