#!/usr/bin/env python3
"""RefBackend vs RTL differential for bounded 1D storage images and 1D blits.

Runs ``test_1d_breadth`` on the host RefBackend and on the Verilator RTL
SimBackend with ``AURORA_VK_1D_BREADTH_OUT`` set.  The executable validates
the independent CPU models for 1D/1D_ARRAY storage kernels (RGBA8_UNORM,
R32_UINT load/store + 8 atomics, R32_SINT 1D_ARRAY base-layer view + signed
atomics, and the RGBA16F/R32F/RGBA8/16-bit narrow format matrix), the 1D
nearest/linear/array/alias blits, the 1D blit -> storage compute chain and
the loud negative matrices.  This driver requires both runs to pass, requires
real RTL compute dispatches for every kernel plus the blitted-image compute
chain, and requires the byte-exact concatenated dump from both backends.

Usage: run_1d_breadth_rtl.py <test_1d_breadth> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
DUMP_BYTES = 10400

MARKERS = (
    "1D storage query/create/layout:",
    "1D array storage layout:",
    "1D storage+SAMPLED usage rejected loudly",
    "1D storage-only narrow non-multiple-of-4 rejected loudly",
    "1D RGBA8_UNORM storage:",
    "1D R32_UINT storage:",
    "1D_ARRAY R32_SINT storage:",
    "1D storage formats:",
    "1D blit nearest:",
    "1D blit linear:",
    "1D blit sRGB nearest:",
    "1D array blit:",
    "1D blit format alias:",
    "1D blit -> storage compute:",
    "1D blit positive matrix:",
    "1D blit negative matrix:",
    "1D blit without TRANSFER_SRC usage rejected loudly",
    "1D storage descriptor format mismatch rejected loudly",
    "1D storage descriptor live layout not GENERAL rejected loudly",
    "1D storage descriptor declared layout not GENERAL rejected loudly",
    "1D storage image1D shader with 1D_ARRAY view rejected loudly",
    "1D storage image1DArray shader with 1D view rejected loudly",
    "1D storage-only image as sampled/compare image rejected loudly",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_1D_BREADTH_OUT": out,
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
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)

    ref_out = os.path.join(outdir, "breadth_ref.bin")
    rtl_out = os.path.join(outdir, "breadth_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out,
                               os.path.join(outdir, "breadth_ref.log"))
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out,
                               os.path.join(outdir, "breadth_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("the RefBackend run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_1d_breadth: PASS" not in log:
            failures.append(f"{backend} run did not report PASS")
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} run did not execute '{marker}'")
    kernels = re.findall(
        r"aurora-sim: kernel '[^']*': 1 workgroup\(s\) x 32 thread\(s\), "
        r"cycles=(\d+)", rtl_log)
    if len(kernels) < 5:
        failures.append(
            f"RTL run executed {len(kernels)} storage compute kernel(s), "
            "expected at least 5 (unorm, u32, array, formats and the "
            "blit->storage chain)")
    else:
        print("info: RTL storage kernels cycles: " + ", ".join(kernels))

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
    print("1d_breadth_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
