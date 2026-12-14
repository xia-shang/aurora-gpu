#!/usr/bin/env python3
"""Vulkan/ICD instancing differential (RefBackend vs RTL SimBackend).

Runs ``test_graphics`` in instancing mode on both backends. The executable
draws 1/3/4 instances with divisor 1 and divisor 2, a non-zero firstInstance,
a direct and an indexed draw, direct-vs-indirect equality for the same
arguments, the zero-instance no-op and the over-limit rejection. It writes the
concatenated colour images; this driver requires them to be byte-identical and
that the RTL run used the SimBackend assembler/rasterizer.

Usage: run_instancing_rtl.py <test_graphics> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 3600


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, image: str):
    log_path = os.path.join(outdir, f"instancing_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_INSTANCING": "1",
        "AURORA_VK_INSTANCING_OUT": image,
        "VK_ICD_FILENAMES": icd,
    })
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

    failures: list[str] = []
    ref_img = os.path.join(outdir, "instancing_ref.bin")
    rtl_img = os.path.join(outdir, "instancing_rtl.bin")
    for path in (ref_img, rtl_img):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    ref_rc, ref_log = run(test, icd, "ref", outdir, ref_img)
    rtl_rc, rtl_log = run(test, icd, "sim", outdir, rtl_img)
    print(f"info: instancing ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0 or rtl_rc != 0:
        failures.append("a backend failed the instancing test")
    if "test_graphics instancing: PASS" not in rtl_log:
        failures.append("RTL run did not report instancing PASS")
    if "test_graphics instancing: PASS" not in ref_log:
        failures.append("RefBackend run did not report instancing PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the GPU")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    if not ref or len(ref) != len(rtl):
        failures.append(f"image sizes {len(ref)}/{len(rtl)}")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: instancing: {len(ref)} bytes, {diff} differences")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(f"{diff} byte differences, first at {first}")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("instancing_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
