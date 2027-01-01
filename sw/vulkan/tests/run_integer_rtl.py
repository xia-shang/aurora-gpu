#!/usr/bin/env python3
"""Vulkan/ICD compute test for G6.6g integer sampled images (RGBA8 UINT/SINT).

Runs ``test_textures`` in integer mode (texelFetch + nearest Lod-0 sampling
through usampler2D/isampler2D, plus the negative matrix) once on the host
RefBackend and once on the RTL SimBackend.  The executable itself checks every
32-bit output word against the CPU reference; this driver additionally
requires byte-identical case records from both backends and that the RTL run
really executed on the Verilator/RTL model.

Usage: run_integer_rtl.py <test_textures> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

CASES = 4
SIZE = 8
BYTES = CASES * SIZE * SIZE * 16
TIMEOUT = 1800


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"integer_{backend}.bin")
    log_path = os.path.join(outdir, f"integer_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_INTEGER_ONLY": "1",
        "AURORA_VK_INTEGER_OUT": image,
        "VK_ICD_FILENAMES": icd,
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read(), image


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)

    failures = []
    ref_rc, ref_log, ref_img = run(test, icd, "ref", outdir)
    rtl_rc, rtl_log, rtl_img = run(test, icd, "sim", outdir)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0 or rtl_rc != 0:
        failures.append("a backend failed the integer sampled-image test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_textures integer: PASS" not in log:
            failures.append(f"{backend} run did not report the integer PASS")
        for marker in ("RGBA8_UINT texelFetch", "RGBA8_SINT texelFetch",
                       "RGBA8_UINT nearest Lod-0 sample",
                       "RGBA8_SINT nearest Lod-0 sample",
                       "3D sliced views: offset/count",
                       "3D sliced view sampled fields ignored",
                       "sliced 2D view with 3D image rejected loudly",
                       "sliced 2D_ARRAY view with 3D image rejected loudly",
                       "sliced view duplicate pNext struct rejected loudly",
                       "sliced view sliceOffset out of range rejected loudly",
                       "sliced view zero sliceCount rejected loudly",
                       "sliced view slice range overrun rejected loudly",
                       "sliced view overflow sliceOffset+sliceCount rejected "
                       "loudly",
                       "sliced view multi-mip levelCount=2 rejected loudly",
                       "sliced 3D view without imageSlicedViewOf3D feature "
                       "rejected loudly",
                       "3D storage R32_UINT unsliced probe",
                       "3D storage R32_UINT query/read/OOB exact",
                       "3D storage R32_UINT write exact, OOB discarded",
                       "3D storage RGBA8_UINT unsliced probe",
                       "3D storage RGBA8_UINT query/read exact",
                       "3D storage RGBA8_UINT write exact, OOB discarded",
                       "3D sliced storage W=0 maps slice1",
                       "3D sliced storage W=1 maps slice2",
                       "3D sliced storage W=2 OOB guarded",
                       "3D sliced storage write slices 1/2 exact",
                       "3D sliced storage offset=1 remaining W=2 maps "
                       "slice3"):
            if marker not in log:
                failures.append(f"{backend} run did not execute {marker}")
        if "integer implicit-LOD shader accepted" not in log:
            failures.append(f"{backend} run did not execute the implicit-LOD "
                            "pipeline case")
    if "Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-sim: kernel" not in rtl_log:
        failures.append("RTL run did not dispatch a kernel on the simulator")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    if len(ref) != BYTES or len(rtl) != len(ref):
        failures.append(f"bad output size {len(ref)}/{len(rtl)} "
                        f"(want {BYTES})")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {diff} byte differences vs the host model")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            case = first // (SIZE * SIZE * 16)
            failures.append(
                f"{diff} ref/RTL byte differences, first at byte {first} "
                f"(case {case})")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("integer_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
