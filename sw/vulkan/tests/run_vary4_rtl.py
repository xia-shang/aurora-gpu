#!/usr/bin/env python3
"""Vulkan/ICD pixel differential for G6.2e four varying locations.

Runs ``test_vary4`` once on the host RefBackend and once on the RTL
SimBackend with AURORA_VK_VARY4_OUT set (bounded 4x4 target: 3 and 4
non-flat locations at 1x/4x/8x with smooth, noperspective, centroid and flat
provisioning) and compares every colour dump byte for byte.  Also checks the
loud negative matrix on both backends: 5 non-flat locations and 64-bit
varying precision fail pipeline creation inside the test, and a separate
process verifies a derivative of the fourth non-flat location is rejected
loudly at draw validation.

Usage: run_vary4_rtl.py <test> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys

TIMEOUT = 2400
MIN_FILES = 7


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, log_path: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_VARY4_OUT": outdir,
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
    ref_dir = os.path.join(outdir, "vary4_ref")
    rtl_dir = os.path.join(outdir, "vary4_rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir,
                          os.path.join(outdir, "vary4_ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir,
                          os.path.join(outdir, "vary4_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    failures = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_vary4: PASS" not in rtl_log:
        failures.append("RTL run did not report vary4 PASS")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the RTL pipeline")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")
    if "early-Z deferred for G6.2e block2/3 varying extension" not in rtl_log:
        failures.append("G6.2e extension-record early-Z deferral was not logged")
    if "test_vary4: PASS" not in ref_log:
        failures.append("reference run did not report vary4 PASS")
    if "validation matrix PASS" not in ref_log:
        failures.append("the reference run did not run the validation matrix")
    if "validation matrix PASS" not in rtl_log:
        failures.append("the RTL run did not run the validation matrix")
    # Out-of-contract derivative of the fourth non-flat location rejects at
    # draw validation (both backends).
    for backend in ("ref", "sim"):
        env = dict(os.environ)
        env.update({
            "AURORA_VK_BACKEND": backend,
            "AURORA_VK_VARY4_NEG_DRAW": "1",
            "VK_ICD_FILENAMES": icd,
            "VK_LOADER_DEBUG": "error",
        })
        neg = subprocess.run([test], env=env, capture_output=True,
                             text=True, timeout=300)
        neg_log = neg.stdout + neg.stderr
        if (neg.returncode != 0 or
                "only the first two smooth/noperspective inputs" not in neg_log or
                "fourth-location derivative rejected" not in neg_log):
            failures.append(
                f"{backend} fourth-location derivative negative was not "
                f"rejected loudly (rc {neg.returncode})")
    ref_files = sorted(os.path.basename(p)
                       for p in glob.glob(ref_dir + "/*.bin"))
    rtl_files = sorted(os.path.basename(p)
                       for p in glob.glob(rtl_dir + "/*.bin"))
    if len(ref_files) < MIN_FILES:
        failures.append(
            f"ref run wrote {len(ref_files)} attachments, expected at least "
            f"{MIN_FILES}")
    if ref_files != rtl_files:
        failures.append(f"attachment sets differ: {ref_files} vs {rtl_files}")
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
        if diff:
            failures.append(f"{name}: {diff} ref/RTL byte differences")
    print(f"info: {len(ref_files)} attachments, {total} total byte "
          f"differences")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"vary4_rtl: PASS ({len(ref_files)} attachments, {total} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
