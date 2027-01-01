#!/usr/bin/env python3
"""Vulkan/ICD multiview differential for the host RefBackend and RTL SimBackend.

Runs ``test_multiview`` once on each backend.  The test renders render-pass
(legacy and RP2, single and multi-subpass), dynamic-rendering viewMask and
loadOp-CLEAR broadcasts into four-layer 2D-array colour/depth attachments with
gl_ViewIndex in the vertex and fragment stages and gl_Layer in the fragment
stage, a multiview input-attachment pass, 4x RGBA32F multiview MSAA with
render-pass and explicit array resolves, non-multiview layered render-pass/
dynamic rendering with vertex BuiltIn Layer routing and fragment gl_Layer
input, and inline==secondary layered dynamic/render-pass command buffers,
dumping every layer of each scenario.  Each dump must be byte-identical
between the two backends, and the RTL run must execute through the RTL
rasterizer/ROP (never a host fallback).

Usage: run_multiview_rtl.py <test_multiview> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys

TIMEOUT = 7200


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, log_path: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_MULTIVIEW_OUT": outdir,
        "AURORA_VK_MULTIVIEW_QUICK": "1",
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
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

    ref_dir = os.path.join(outdir, "multiview_ref")
    rtl_dir = os.path.join(outdir, "multiview_rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir,
                          os.path.join(outdir, "multiview_ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir,
                          os.path.join(outdir, "multiview_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_multiview: PASS" not in ref_log:
        failures.append("host run did not report PASS")
    if "test_multiview: PASS" not in rtl_log:
        failures.append("RTL run did not report PASS")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the RTL pipeline")
    if "aurora-rtl: rop" not in rtl_log:
        failures.append("RTL run did not execute the RTL ROP")

    ref_files = sorted(os.path.basename(p) for p in glob.glob(ref_dir + "/*.bin"))
    rtl_files = sorted(os.path.basename(p) for p in glob.glob(rtl_dir + "/*.bin"))
    if len(ref_files) != 16:
        failures.append(f"ref run wrote {len(ref_files)} dumps, expected 16")
    if ref_files != rtl_files:
        failures.append(f"dump sets differ: {ref_files} vs {rtl_files}")
    total = 0
    for name in ref_files:
        ref = open(os.path.join(ref_dir, name), "rb").read()
        rtl_path = os.path.join(rtl_dir, name)
        if not os.path.exists(rtl_path):
            continue
        rtl = open(rtl_path, "rb").read()
        if len(ref) != len(rtl):
            failures.append(f"{name}: size {len(ref)} vs {len(rtl)}")
            continue
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        total += diff
        print(f"info: {name}: {diff} byte differences")
        if diff:
            failures.append(f"{name}: {diff} ref/RTL byte differences")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"multiview_rtl: PASS ({len(ref_files)} dumps, {total} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
