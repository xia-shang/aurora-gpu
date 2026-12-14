#!/usr/bin/env python3
"""Vulkan/ICD pixel test for G6.1b indexed/strip/fan and G6.1c restart.

Runs ``test_graphics`` in indexed mode (shared-vertex quads drawn through
UINT16/UINT32 triangle lists, triangle strips and fans with
firstIndex/vertexOffset, plus primitive-restart strip/fan draws) once on the
host RefBackend and once on the RTL SimBackend. The executable writes the
concatenated colour images; this driver requires byte-identical output from
the two backends and that the RTL run really used the SimBackend and the RTL
assembler/rasterizer. A second process per backend runs the negative matrix
(list-restart rejection, adjacency accepted without a geometry stage,
missing/invalid index buffer, out-of-range index).

Usage: run_indexed_rtl.py <test_graphics> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

SIZE = 64
CASES = 6
TIMEOUT = 3600


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, name: str,
        mode: str, image: str | None):
    log_path = os.path.join(outdir, f"indexed_{name}_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        mode: "1",
        "VK_ICD_FILENAMES": icd,
    })
    if image:
        env["AURORA_VK_INDEXED_OUT"] = image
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

    failures = []
    ref_img = os.path.join(outdir, "indexed_ref.bin")
    rtl_img = os.path.join(outdir, "indexed_rtl.bin")
    ref_rc, ref_log = run(test, icd, "ref", outdir, "positive",
                          "AURORA_VK_INDEXED", ref_img)
    rtl_rc, rtl_log = run(test, icd, "sim", outdir, "positive",
                          "AURORA_VK_INDEXED", rtl_img)
    print(f"info: indexed ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0 or rtl_rc != 0:
        failures.append("a backend failed the indexed pixel test")
    if "test_graphics indexed: PASS" not in rtl_log:
        failures.append("RTL run did not report indexed PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the GPU")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    expected = CASES * SIZE * SIZE * 4
    if len(ref) != expected or len(rtl) != len(ref):
        failures.append(f"bad image size {len(ref)}/{len(rtl)}")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {diff} byte differences vs the host model")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(
                f"{diff} ref/RTL byte differences, first at byte {first}")

    for backend in ("ref", "sim"):
        rc, log = run(test, icd, backend, outdir, "negative",
                      "AURORA_VK_INDEXED_NEGATIVE", None)
        print(f"info: indexed negative {backend} exit {rc}")
        if rc != 0:
            failures.append(f"{backend}: negative matrix failed")
        if "test_graphics indexed_negative: PASS" not in log:
            failures.append(f"{backend}: negative matrix did not report PASS")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("indexed_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
