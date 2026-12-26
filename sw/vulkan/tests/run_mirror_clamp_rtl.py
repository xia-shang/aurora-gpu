#!/usr/bin/env python3
"""Vulkan/ICD RefBackend-vs-RTL differential for sampler mirror clamp.

Runs ``test_textures`` in mirror-clamp mode once on the host RefBackend and
once on the RTL SimBackend.  The executable checks extension/feature gating,
sampler create validation (including feature/extension-disabled negatives and
the promoted-VUID check) and 11 64-lane compute cases (2D nearest/linear,
mip/trilinear, 8x anisotropy, array, cube, 3D volume, shadow compare
nearest/linear and RGBA8 UINT/SINT) against an independent fixed-point CPU
reference.  The concatenated 1024-byte outputs must be byte-identical between
the two backends and the RTL run must dispatch the sampling kernels on the
SimBackend.

Usage: run_mirror_clamp_rtl.py <test_textures> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

CASES = 11
CASE_BYTES = 64 * 16
BYTES = CASES * CASE_BYTES
TIMEOUT = 3600
MARKERS = (
    "mirror_clamp extension/feature",
    "mirror_clamp sampler create validation",
    "mirror_clamp 2d nearest",
    "mirror_clamp 2d linear",
    "mirror_clamp mip trilinear",
    "mirror_clamp aniso 8x",
    "mirror_clamp array linear",
    "mirror_clamp cube linear",
    "mirror_clamp volume linear",
    "mirror_clamp shadow nearest",
    "mirror_clamp shadow linear",
    "mirror_clamp uint nearest",
    "mirror_clamp sint nearest",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"mirror_clamp_{backend}.bin")
    log_path = os.path.join(outdir, f"mirror_clamp_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_MIRROR_CLAMP_OUT": image,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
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

    failures: list[str] = []
    ref_rc, ref_log, ref_img = run(test, icd, "ref", outdir)
    rtl_rc, rtl_log, rtl_img = run(test, icd, "sim", outdir)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0 or rtl_rc != 0:
        failures.append("a backend failed the mirror-clamp test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_textures mirror_clamp: PASS" not in log:
            failures.append(f"{backend} run did not report the mirror_clamp PASS")
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{backend} run did not execute '{marker}'")
    if "Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    kernel_events = rtl_log.count("aurora-sim: kernel")
    print(f"info: RTL kernel events: {kernel_events}")
    if kernel_events < CASES:
        failures.append(
            f"RTL run executed only {kernel_events} kernels, expected >={CASES}")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    if len(ref) != BYTES or len(rtl) != len(ref):
        failures.append(f"bad dump size {len(ref)}/{len(rtl)} (want {BYTES})")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {diff} byte differences vs the host model")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(
                f"{diff} ref/RTL byte differences, first at byte {first} "
                f"(case {first // CASE_BYTES})")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"mirror_clamp_rtl: PASS ({CASES} cases, {BYTES} bytes, 0 diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
