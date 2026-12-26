#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for bounded Vulkan texel buffers.

Runs ``test_texel_buffers`` on the host RefBackend and on the Verilator RTL
SimBackend with ``AURORA_VK_TEXEL_OUT`` set.  The executable validates the
independent CPU model for uniform R32 fetch, storage R32_UINT/R32_SINT
load/store + all image atomics, storage RGBA8_UNORM/RGBA16F/R32_SFLOAT
conversions, descriptor writes/copies/updates, nullDescriptor guards and the
format/usage/layout negative matrix.  Every dumped output/buffer must be
byte-identical across the two backends, and the RTL run must execute the
1-D 32-lane kernels through the RTL SimBackend.

Usage: run_texel_buffers_rtl.py <test_texel_buffers> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
# uniform positive + uniform null = 2 * 3072 bytes;
# storage R32_UINT positive = 3072 bytes;
# storage R32_SINT positive + null = 2 * 3072 bytes;
# storage formats RGBA8/RGBA16F/R32F = 3072 + 256 + 512 + 256 = 4096 bytes.
DUMP_BYTES = 3072 * 5 + 4096


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_TEXEL_OUT": out,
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

    ref_out = os.path.join(outdir, "texel_buffers_ref.bin")
    rtl_out = os.path.join(outdir, "texel_buffers_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out,
                               os.path.join(outdir, "texel_buffers_ref.log"))
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out,
                               os.path.join(outdir, "texel_buffers_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("the RefBackend run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_texel_buffers: PASS" not in ref_log:
        failures.append("RefBackend run did not report PASS")
    if "test_texel_buffers: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on the SimBackend")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    markers = (
        "uniform texel buffers: R32 float/uint/sint fetch + bounds + "
        "copy/update x 32 lanes exact",
        "uniform texel buffers: nullDescriptor fetch zero expansion x 32 "
        "lanes exact",
        "storage texel buffers: R32_UINT load/store + atomics + bounds x 32 "
        "lanes exact",
        "storage texel buffers: R32_SINT load/store + atomics + bounds x 32 "
        "lanes exact",
        "storage texel buffers: R32_SINT nullDescriptor read/write/atomic "
        "guards exact",
        "storage texel buffers: RGBA8_UNORM/RGBA16F/R32_SFLOAT load/store + "
        "conversions + bounds exact",
        "negative: uniform/storage texel descriptor layout mismatch rejected "
        "loudly",
        "negative: null texel buffer descriptor without nullDescriptor "
        "rejected loudly",
        "negative: uniform texel buffer descriptor format mismatch rejected "
        "loudly",
        "negative: storage texel buffer usage validation rejected loudly",
        "negative: storage texel buffer descriptor format mismatch rejected "
        "loudly",
    )
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        for marker in markers:
            if marker not in log:
                failures.append(f"{backend} run did not execute {marker}")
    if "aurora-sim: kernel" not in rtl_log:
        failures.append("RTL run did not dispatch a kernel")
    kernels = re.findall(
        r"aurora-sim: kernel '[^']*': 1 workgroup\(s\) x (\d+) "
        r"thread\(s\), cycles=(\d+)", rtl_log)
    cycles32 = [cyc for threads, cyc in kernels if threads == "32"]
    if len(cycles32) < 8:
        failures.append(
            f"RTL run executed only {len(cycles32)} of 8 32-lane kernels")
    else:
        print("info: RTL 32x1 texel-buffer kernel cycles: " +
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
    print("texel_buffers_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
