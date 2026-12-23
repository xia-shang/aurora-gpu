#!/usr/bin/env python3
"""RefBackend vs RTL differential for the copy_commands2 ICD slice.

Runs ``test_copy_commands2 positive`` on the host RefBackend and on the
Verilator RTL SimBackend.  The test executable itself validates every copy,
blit and resolve result against independent CPU models; this driver requires
byte-identical concatenated dumps from both backends and requires the RTL run
to execute the real RTL paths:

* the storage-image compute dispatch between CopyBufferToImage2 and
  CopyImageToBuffer2 (``aurora-sim: kernel 'storage_image_rtl'``), and
* the explicit 4x/8x vkCmdResolveImage2 ROP resolve jobs
  (``aurora-rtl: rop``).

The 7,744-byte dump includes the G6.9g.4 partial multi-rect resolve matrix
(RGBA8/sRGB/RGB10A2/RGBA16), plus the G6.6r.5 BC1..BC5 block-aligned partial-copy
matrix (padded uploads/readbacks, edge blocks and image-to-image subrects).

Usage: run_copy_commands2_rtl.py <test_copy_commands2> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
DUMP_BYTES = 7744


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_COPY2_OUT": out,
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
    ref_out = os.path.join(outdir, "copy2_ref.bin")
    rtl_out = os.path.join(outdir, "copy2_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out,
                               os.path.join(outdir, "copy2_ref.log"))
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out,
                               os.path.join(outdir, "copy2_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures = []
    if ref_rc != 0:
        failures.append("the RefBackend positive run failed")
    if rtl_rc != 0:
        failures.append("the RTL positive run failed")
    if "test_copy_commands2: PASS" not in ref_log:
        failures.append("RefBackend run did not report PASS")
    if "test_copy_commands2: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on SimBackend")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if rtl_log.count("aurora-sim: kernel '") != 1:
        failures.append("RTL run did not execute the storage-image compute "
                        "dispatch")
    if rtl_log.count("aurora-rtl: rop") < 2:
        failures.append("RTL run did not execute both explicit resolve ROP "
                        "jobs")
    for log, backend in ((ref_log, "RefBackend"), (rtl_log, "RTL")):
        if "BC partial copy matrix: BC1/BC2/BC3 UNORM+sRGB and BC4/BC5" not in log:
            failures.append(f"{backend} run did not execute the BC partial "
                            "copy matrix")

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

    cycles = re.findall(r"aurora-sim: kernel '[^']*': (\d+) workgroup\(s\) x "
                        r"(\d+) thread\(s\), cycles=(\d+)", rtl_log)
    if cycles:
        print("info: RTL compute: " + ", ".join(
            f"{wg}x{th} wg/thread cycles={cyc}" for wg, th, cyc in cycles))
    rops = re.findall(r"aurora-rtl: rop (\d+) fragment\(s\), passed=(\d+), "
                      r"(\d+) cycles", rtl_log)
    if rops:
        print("info: RTL ROP resolve jobs: " + ", ".join(
            f"fragments={f} passed={p} cycles={c}" for f, p, c in rops))

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("copy_commands2_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
