#!/usr/bin/env python3
"""Vulkan/ICD point and line primitive test, RefBackend vs RTL.

Runs ``test_graphics`` in ``AURORA_VK_PRIMITIVES`` mode once on the host
reference backend and once on the RTL SimBackend.  The executable asserts the
exact point/line pixels and the loud rejection matrix; this driver additionally
requires byte-identical colour dumps and that the RTL run really used the
SimBackend and the RTL rasterizer.

Usage: run_primitives_rtl.py <test_graphics> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

SIZE = 64
TIMEOUT = 1800


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, log_name: str,
        image_name: str):
    image = os.path.join(outdir, image_name)
    log_path = os.path.join(outdir, log_name)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_PRIMITIVES": "1",
        "AURORA_VK_PRIMITIVES_OUT": image,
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

    ref_rc, ref_log, ref_img = run(
        test, icd, "ref", outdir, "primitives_ref.log", "primitives_ref.bin")
    rtl_rc, rtl_log, rtl_img = run(
        test, icd, "sim", outdir, "primitives_rtl.log", "primitives_rtl.bin")
    failures = []
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0:
        failures.append("the RefBackend rejected point/line primitives")
    if rtl_rc != 0:
        failures.append("the RTL backend rejected point/line primitives")
    if "test_graphics primitives: PASS" not in ref_log:
        failures.append("the RefBackend run did not report PASS")
    if "test_graphics primitives: PASS" not in rtl_log:
        failures.append("the RTL run did not report PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("the RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("the RTL run did not draw through the GPU")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    if len(ref) != SIZE * SIZE * 4 or len(rtl) != len(ref):
        failures.append(f"bad image size {len(ref)}/{len(rtl)}")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {diff} byte differences vs the host model")
        if diff:
            failures.append(f"{diff} ref/RTL byte differences")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("primitives_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
