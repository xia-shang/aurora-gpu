#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for Vulkan 1.3 synchronization2 commands.

Runs ``test_synchronization2 positive`` on the host RefBackend and on the
Verilator RTL SimBackend.  The positive test records vkCmdWriteTimestamp2/KHR
(the real CP TIMESTAMP path on SimBackend), vkCmdSetEvent2/WaitEvents2/
ResetEvent2, legacy event waits, and sync2 memory/buffer/image barriers around
a vecadd compute dispatch and a buffer<->image copy roundtrip.  The normalized
336-byte dump contains exact compute/copy outputs and ordering/availability
metadata (not raw clock values), so both backends must be byte-identical.

The RTL run additionally has to show real device evidence: the vecadd kernel
launch (``aurora-sim: kernel '``) and at least four CP TIMESTAMP completions
(``aurora-rtl: timestamp query``).

Usage: run_synchronization2_rtl.py <test_synchronization2> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 3600
DUMP_BYTES = 336


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_SYNC2_OUT": out,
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
        proc = subprocess.run([test, "positive"], env=env, stdout=log,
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
    ref_out = os.path.join(outdir, "sync2_ref.bin")
    rtl_out = os.path.join(outdir, "sync2_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out,
                               os.path.join(outdir, "sync2_ref.log"))
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out,
                               os.path.join(outdir, "sync2_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures: list[str] = []
    if ref_rc != 0:
        failures.append("the RefBackend positive run failed")
    if rtl_rc != 0:
        failures.append("the RTL positive run failed")
    if "test_synchronization2: PASS" not in ref_log:
        failures.append("RefBackend run did not report PASS")
    if "test_synchronization2: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on SimBackend")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    ts_count = rtl_log.count("aurora-rtl: timestamp query")
    print(f"info: RTL CP TIMESTAMP completions: {ts_count}")
    if ts_count < 4:
        failures.append(
            f"RTL run executed only {ts_count} CP TIMESTAMP completions, "
            "expected >=4")
    kernel_count = rtl_log.count("aurora-sim: kernel '")
    print(f"info: RTL kernel launches: {kernel_count}")
    if kernel_count < 1:
        failures.append(
            f"RTL run executed only {kernel_count} kernel launch(es), "
            "expected >=1")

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
    print("synchronization2_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
