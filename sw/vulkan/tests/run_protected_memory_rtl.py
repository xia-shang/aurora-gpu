#!/usr/bin/env python3
"""RefBackend vs RTL differential for the Vulkan 1.1 protectedMemory slice.

Runs ``test_protected_memory`` on the host RefBackend and the Verilator RTL
SimBackend.  The executable validates and enforces the bounded protected
queue/memory/command/pipeline/submit/copy matrix and executes real protected
compute (vecadd over protected buffers) and a real RTL protected graphics draw
into a protected colour image, copying the protected image to a protected
buffer.  Protected output bytes are read with the guarded non-Vulkan test hook
(``AURORA_VK_TEST_PROTECTED_READBACK=1``) because protected memory must never
be host-mapped through Vulkan.  Both backends must pass all checks and the
1280-byte compute+draw dump must be byte-identical.

Usage: run_protected_memory_rtl.py <test> <icd.json> <outdir> [repo_root]
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
COMPUTE_BYTES = 64 * 4
DRAW_BYTES = 16 * 16 * 4
DUMP_BYTES = COMPUTE_BYTES + DRAW_BYTES
MARKERS = (
    "protected feature/query: OK",
    "protected feature gating: OK",
    "protected queue selection: OK",
    "protected memory allocation/lifecycle: OK",
    "protected buffer/image binding: OK",
    "protected command pool/queue submission matrix: OK",
    "protected compute: 64 lanes exact",
    "protected draw: 16x16 RGBA8 readback OK",
    "protected descriptor mutation negative: OK",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str,
             tmpdir: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_PROTECTED_DUMP": out,
        "AURORA_VK_TEST_PROTECTED_READBACK": "1",
        "TMPDIR": tmpdir,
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
    tmpdir = os.path.join(outdir, "tmp")
    os.makedirs(tmpdir, exist_ok=True)

    ref_out = os.path.join(outdir, "protected_ref.bin")
    rtl_out = os.path.join(outdir, "protected_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out,
                               os.path.join(outdir, "protected_ref.log"),
                               tmpdir)
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out,
                               os.path.join(outdir, "protected_rtl.log"),
                               tmpdir)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("the RefBackend run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_protected_memory: PASS" not in ref_log:
        failures.append("RefBackend run did not report PASS")
    if "test_protected_memory: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on the SimBackend")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} run did not execute {marker}")
    cycles = re.findall(
        r"aurora-sim: kernel '[^']*': (\d+) workgroup\(s\) x (\d+) thread\(s\), "
        r"cycles=(\d+)", rtl_log)
    print(f"info: RTL kernel events: {len(cycles)}")
    if len(cycles) < 2:
        failures.append(
            f"RTL run dispatched only {len(cycles)} kernels, expected >=2 "
            "(protected compute + protected draw)")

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
    print("protected_memory_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
