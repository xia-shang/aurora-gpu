#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for bounded VK_KHR_push_descriptor.

Runs ``test_push_descriptors`` on the host RefBackend and the Verilator RTL
SimBackend with ``AURORA_VK_PUSH_OUT`` set.  The executable validates the
extension/property/layout contract, all supported pushed descriptor types
(uniform/storage buffers, combined image sampler, storage images, uniform and
storage texel buffers), incremental pushes, record-time snapshots, re-record,
write/layout/poison validation and a graphics push-descriptor draw.  Every
dumped output buffer, storage image and rendered attachment must be
byte-identical across the two backends, and the RTL run must execute the
compute kernels and the graphics rasterizer/ROP.

Usage: run_push_descriptors_rtl.py <test_push_descriptors> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
# compute outA (1536) + outB (1536) + re-record out (1536) + storage image
# dst (4x8x4 = 128) + graphics attachment (4x4x4 = 64) = 4800 bytes.
DUMP_BYTES = 1536 * 3 + 128 + 64

MARKERS = (
    "push descriptors: extension specVersion",
    "push descriptors: compute kernel x 32 lanes exact",
    "push descriptors: record-time snapshot and re-record exact",
    "push descriptors: graphics fragment texture sampling exact",
    "negative: push descriptor extension disabled layout flag rejected loudly",
    "negative: push descriptor layout maxPushDescriptors overflow rejected loudly",
    "negative: push descriptor layout dynamic buffer rejected loudly",
    "negative: push descriptor layout inline uniform block rejected loudly",
    "negative: pipeline layout with multiple push layouts rejected loudly",
    "negative: push descriptor layout allocation rejected loudly",
    "negative: push descriptor WithTemplate rejected loudly",
    "negative: push descriptor pipeline layout mismatch rejected loudly",
    "negative: push descriptor poison on unpushed binding rejected loudly",
    "negative: push descriptor write validation rejected loudly",
    "negative: push descriptor destruction/lifetime leaves no live objects",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_PUSH_OUT": out,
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
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        for candidate in (
                os.path.join(os.getcwd(), "build", "obj_dir", "aurora_sim"),
                os.path.join(os.getcwd(), "..", "..", "build", "obj_dir",
                             "aurora_sim")):
            if os.access(candidate, os.X_OK):
                sim = candidate
                break
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.environ["AURORA_SIM"] = os.path.abspath(sim)
    os.makedirs(outdir, exist_ok=True)

    ref_out = os.path.join(outdir, "push_ref.bin")
    rtl_out = os.path.join(outdir, "push_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out,
                               os.path.join(outdir, "push_ref.log"))
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out,
                               os.path.join(outdir, "push_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("the RefBackend run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_push_descriptors: PASS" not in ref_log:
        failures.append("RefBackend run did not report PASS")
    if "test_push_descriptors: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on the SimBackend")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} run did not execute {marker}")
    if "aurora-sim: kernel" not in rtl_log:
        failures.append("RTL run did not dispatch a compute kernel")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the RTL pipeline")
    if "aurora-rtl: rop" not in rtl_log:
        failures.append("RTL run did not execute the RTL ROP")
    kernels = re.findall(
        r"aurora-sim: kernel '[^']*': 1 workgroup\(s\) x (\d+) "
        r"thread\(s\), cycles=(\d+)", rtl_log)
    cycles32 = [cyc for threads, cyc in kernels if threads == "32"]
    if len(cycles32) < 3:
        failures.append(
            f"RTL run executed only {len(cycles32)} of 3+ 32-lane kernels")
    else:
        print("info: RTL 32x1 push-descriptor kernel cycles: " +
              ", ".join(cycles32))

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
    print("push_descriptors_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
