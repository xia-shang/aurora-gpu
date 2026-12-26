#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for Vulkan 1.1 16-bit storage (all four bits).

Runs ``test_storage16`` on the host RefBackend and the RTL SimBackend, checks
the feature/capability/negative markers, compares the rounding and compute
16-bit storage output dumps byte for byte, and then runs the existing
StorageInputOutput16 differential so all four Vulkan 1.1 16-bit storage
feature bits are executed on the RTL path.

Usage: run_storage16_rtl.py <test_storage16> <test_io16> <icd.json> <outdir> [repo]
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
from pathlib import Path

TIMEOUT = 3600

MARKERS = (
    "storage16: features/capabilities/negatives PASS",
    "storage16: feature gating PASS",
    "storage16: FPRoundingMode RTE/RTZ exact",
    "storage16: compute SSBO/UBO/push exact",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, log_path: str,
        cwd: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_STORAGE16_OUT": outdir,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT,
                              cwd=cwd)
    return proc.returncode, open(log_path).read()


def main() -> int:
    if len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    test, test_io16, icd, outdir = sys.argv[1:5]
    test = os.path.abspath(test)
    test_io16 = os.path.abspath(test_io16)
    icd = os.path.abspath(icd)
    outdir = os.path.abspath(outdir) if os.path.isabs(outdir) else outdir
    repo = sys.argv[5] if len(sys.argv) == 6 else os.getcwd()
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        for candidate in (
                os.path.join(repo, "build", "obj_dir", "aurora_sim"),
                os.path.join(os.getcwd(), "build", "obj_dir", "aurora_sim"),
                "/home/aq/ws/gpu/build/obj_dir/aurora_sim"):
            if os.access(candidate, os.X_OK):
                sim = candidate
                break
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.environ["AURORA_SIM"] = os.path.abspath(sim)
    os.makedirs(outdir, exist_ok=True)

    ref_dir = os.path.join(outdir, "storage16_ref")
    rtl_dir = os.path.join(outdir, "storage16_rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir,
                          os.path.join(outdir, "storage16_ref.log"), repo)
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir,
                          os.path.join(outdir, "storage16_rtl.log"), repo)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("host RefBackend run failed")
    if rtl_rc != 0:
        failures.append("RTL SimBackend run failed")
    for log, name in ((ref_log, "ref"), (rtl_log, "rtl")):
        if "test_storage16: PASS" not in log:
            failures.append(f"{name} run did not report PASS")
        for marker in MARKERS:
            if marker not in log:
                failures.append(f"{name} missing marker: {marker}")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    cycles = [line for line in rtl_log.splitlines()
              if "aurora-sim: kernel" in line and "cycles=" in line]
    if len(cycles) < 2:
        failures.append(
            f"RTL executed only {len(cycles)} kernel dispatches (expected 2)")

    ref_files = sorted(os.path.basename(p)
                       for p in glob.glob(ref_dir + "/*.bin"))
    rtl_files = sorted(os.path.basename(p)
                       for p in glob.glob(rtl_dir + "/*.bin"))
    expected = ["storage16_compute_out16.bin",
                "storage16_compute_out32.bin",
                "storage16_round.bin"]
    if ref_files != expected:
        failures.append(f"ref dump set mismatch: {ref_files} != {expected}")
    if rtl_files != ref_files:
        failures.append(f"RTL dump set mismatch: {rtl_files} vs {ref_files}")
    total = 0
    for name in ref_files:
        ref_path = os.path.join(ref_dir, name)
        rtl_path = os.path.join(rtl_dir, name)
        if not os.path.exists(rtl_path):
            continue
        ref = open(ref_path, "rb").read()
        rtl = open(rtl_path, "rb").read()
        if len(ref) != len(rtl):
            failures.append(f"{name}: size {len(ref)} vs {len(rtl)}")
            continue
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        total += diff
        print(f"info: {name}: {len(ref)} bytes, {diff} byte differences")
        if diff:
            failures.append(f"{name}: {diff} ref/RTL byte differences")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"storage16_rtl: storage classes PASS ({len(ref_files)} dumps, "
          f"{total} diffs)")

    # StorageInputOutput16 (fourth Vulkan 1.1 16-bit storage feature bit):
    # reuse the existing graphics differential on the same simulator.
    io_script = Path(__file__).with_name("run_io16_rtl.py")
    io_out = os.path.join(outdir, "io16")
    proc = subprocess.run([sys.executable, str(io_script), test_io16, icd,
                           io_out], cwd=repo, timeout=TIMEOUT)
    if proc.returncode != 0:
        print("FAIL: StorageInputOutput16 RTL differential failed",
              file=sys.stderr)
        return 1
    print("storage16_rtl: PASS (SSBO/UBO/push + StorageInputOutput16)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
