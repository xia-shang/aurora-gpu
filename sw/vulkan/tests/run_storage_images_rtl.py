#!/usr/bin/env python3
"""RefBackend vs RTL differential for the bounded storage-image slices.

Runs ``test_storage_images`` on the host RefBackend and on the Verilator RTL
SimBackend with ``AURORA_VK_STORAGE_OUT`` set.  The executable validates the
independent CPU model for R32_UINT load/store + all eight image atomics,
R32_SINT load/store/imageSize, RGBA16F exact f16<->f32 load/store
conversions, and R32_SFLOAT scalar float32 buffer/shared/image
add/exchange/min/max atomics, plus the format/usage/atomic negative matrices and
descriptor-format mismatches.  This driver requires both runs to pass,
exercises real one-warp kernels on the RTL model, and requires the byte-exact
concatenated image/buffer dumps (R32_UINT dst+atom+output, R32_SINT dst+output,
RGBA16F dst+output) to be identical across the two backends.

Usage: run_storage_images_rtl.py <test_storage_images> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
# R32_UINT (8x5 dst image + 8x5 atom image + 640-word output) = 2880 bytes;
# R32_SINT load/store (8x4 dst image + 320-word output) = 1408 bytes;
# R32_SINT atomics (two 8x4 images + 608-word output) = 2688 bytes;
# RGBA8_UINT/SINT (8x4 dst image + 320-word output each) = 1408 bytes each;
# RGBA16F (8x4 dst image + 320-word output) = 1536 bytes;
# R32_SFLOAT float atomics (32x4 image 512 + 128-float data 512 + 293-float
# output 1172) = 2196 bytes.
DUMP_BYTES = 2880 + 1408 + 2688 + 1408 + 1408 + 1536 + 2196


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_STORAGE_OUT": out,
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

    ref_out = os.path.join(outdir, "storage_r32_ref.bin")
    rtl_out = os.path.join(outdir, "storage_r32_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out,
                               os.path.join(outdir, "storage_r32_ref.log"))
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out,
                               os.path.join(outdir, "storage_r32_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("the RefBackend run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_storage_images: PASS" not in ref_log:
        failures.append("RefBackend run did not report PASS")
    if "test_storage_images: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on the SimBackend")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        for marker in (
            "R32 storage images: load/store + 8 atomics x 32 lanes exact",
            "R32_SINT storage images: load/store + imageSize x 32 lanes exact",
            "R32_SINT storage images: signed atomics x 32 lanes exact",
            "RGBA8_UINT storage images: packed component load/store x 32 "
            "lanes exact",
            "RGBA8_SINT storage images: packed component load/store x 32 "
            "lanes exact",
            "RGBA16F storage images: load/store conversions + imageSize "
            "x 32 lanes exact",
            "R32_SFLOAT float atomics: buffer/shared/image "
            "add/exchange/min/max x 32 lanes exact",
            "compute pipeline for 'main' rejected",
            "storage image descriptor format mismatch",
        ):
            if marker not in log:
                failures.append(f"{backend} run did not execute {marker}")
    if "aurora-sim: kernel" not in rtl_log:
        failures.append("RTL run did not dispatch a kernel")

    # One 64x1 RGBA8 baseline plus seven 32x1 bounded-format kernels
    # (R32_UINT, R32_SINT load/store, R32_SINT atomics, RGBA8_UINT,
    # RGBA8_SINT, RGBA16F, R32_SFLOAT float atomics).
    kernels = re.findall(
        r"aurora-sim: kernel '[^']*': 1 workgroup\(s\) x (\d+) "
        r"thread\(s\), cycles=(\d+)", rtl_log)
    cycles32 = [cyc for threads, cyc in kernels if threads == "32"]
    cycles64 = [cyc for threads, cyc in kernels if threads == "64"]
    if len(cycles32) < 7 or not cycles64:
        failures.append(
            "RTL run did not execute every storage-image kernel")
    else:
        print("info: RTL 64x1 RGBA8 baseline cycles: " +
              ", ".join(cycles64))
        print("info: RTL 32x1 storage-format kernel cycles: " +
              ", ".join(cycles32))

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
    print("storage_images_r32_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
