#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for extended Vulkan 1.1 ROP formats.

Runs ``test_graphics`` in ``AURORA_VK_ROP_FORMATS`` mode once on the host
reference backend and once on the RTL SimBackend. Every dumped colour
attachment (packed UNORM blend/logic, integer replace/logic/mask and
SFLOAT/RGBA32 raw replace paths) must be byte-identical.

Usage: run_rop_formats_rtl.py <test_graphics> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys

TIMEOUT = 3600


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, log_path: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_ROP_FORMATS": outdir,
        "AURORA_VK_GRAPHICS_SIZE": "8",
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
    ref_dir = os.path.join(outdir, "rop_formats_ref")
    rtl_dir = os.path.join(outdir, "rop_formats_rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir,
                          os.path.join(outdir, "rop_formats_ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir,
                          os.path.join(outdir, "rop_formats_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    failures = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_graphics rop_formats: PASS" not in ref_log:
        failures.append("host run did not report rop_formats PASS")
    if "test_graphics rop_formats: PASS" not in rtl_log:
        failures.append("RTL run did not report rop_formats PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-rtl: rop" not in rtl_log:
        failures.append("RTL run did not execute the ROP")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the RTL pipeline")
    ref_files = sorted(os.path.basename(p)
                       for p in glob.glob(ref_dir + "/*.bin"))
    rtl_files = sorted(os.path.basename(p)
                       for p in glob.glob(rtl_dir + "/*.bin"))
    if len(ref_files) < 12:
        failures.append(f"ref run wrote only {len(ref_files)} dumps")
    if ref_files != rtl_files:
        failures.append(f"attachment sets differ: {ref_files} vs {rtl_files}")
    total = 0
    for name in ref_files:
        ref = open(os.path.join(ref_dir, name), "rb").read()
        rp = os.path.join(rtl_dir, name)
        if not os.path.exists(rp):
            continue
        rtl = open(rp, "rb").read()
        if len(ref) != len(rtl):
            failures.append(f"{name}: size {len(ref)} vs {len(rtl)}")
            continue
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        total += diff
        print(f"info: {name}: {len(ref)} bytes, {diff} differences")
        if diff:
            failures.append(f"{name}: {diff} ref/RTL byte differences")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"rop_formats_rtl: PASS ({len(ref_files)} attachments, {total} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
