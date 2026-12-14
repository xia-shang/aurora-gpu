#!/usr/bin/env python3
"""Vulkan/ICD adjacency-topology pixel and validation test, RefBackend vs RTL.

Runs ``test_graphics`` in ``AURORA_VK_ADJACENCY`` mode once on the host
reference backend and once on the RTL SimBackend. The executable compares each
adjacency topology image byte-for-byte with its base topology (direct and
indexed) and checks the validation matrix (culling/MSAA/restart/out-of-range
adjacency). This driver additionally requires byte-identical adjacency dumps
from the two backends and that the RTL run really used the SimBackend and the
RTL assembler/rasterizer.

Usage: run_adjacency_rtl.py <test_graphics> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

CASES = 8  # four adjacency topologies, direct and indexed
TIMEOUT = 2400


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, image_name: str,
        size: str):
    image = os.path.join(outdir, image_name)
    log_path = os.path.join(outdir, f"adjacency_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_ADJACENCY": "1",
        "AURORA_VK_ADJACENCY_OUT": image,
        "AURORA_VK_GRAPHICS_SIZE": size,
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
    size_s = os.environ.get("AURORA_VK_GRAPHICS_SIZE", "16")
    size = int(size_s)

    ref_rc, ref_log, ref_img = run(test, icd, "ref", outdir,
                                   "adjacency_ref.bin", size_s)
    rtl_rc, rtl_log, rtl_img = run(test, icd, "sim", outdir,
                                   "adjacency_rtl.bin", size_s)
    failures = []
    print(f"info: adjacency ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0:
        failures.append("the RefBackend failed the adjacency test")
    if rtl_rc != 0:
        failures.append("the RTL backend failed the adjacency test")
    if "test_graphics adjacency: PASS" not in ref_log:
        failures.append("the RefBackend run did not report PASS")
    if "test_graphics adjacency: PASS" not in rtl_log:
        failures.append("the RTL run did not report PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("the RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("the RTL run did not draw through the GPU")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    expected = CASES * size * size * 4
    if len(ref) != expected or len(rtl) != len(ref):
        failures.append(f"bad image size {len(ref)}/{len(rtl)} "
                        f"(expected {expected})")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {diff} byte differences vs the host model")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(
                f"{diff} ref/RTL byte differences, first at byte {first}")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("adjacency_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
