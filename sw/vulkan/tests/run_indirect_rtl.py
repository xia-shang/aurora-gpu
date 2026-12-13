#!/usr/bin/env python3
"""Vulkan/ICD indirect command differential (RefBackend vs RTL SimBackend).

Runs ``test_indirect`` in four modes on both backends:

* ``graphics``: direct vs indirect (plain, indexed, multi-draw with offset and
  padded stride, zero count, bounded draw-indirect-count) at 32x32;
* ``compute``: vkCmdDispatch vs vkCmdDispatchIndirect over the vecadd kernel;
* ``negative``: graphics validation matrix, ending with an execution-time
  instanceCount>1 submit rejection;
* ``compute-negative``: dispatch offset/usage/range/zero-count and a
  groupCount-above-limit submit rejection.

The executable compares direct vs indirect internally on each backend; this
driver additionally requires the two backends to produce identical bytes and
that the RTL run really used the SimBackend and the RTL graphics jobs.

Usage: run_indirect_rtl.py <test_indirect> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 7200


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, mode: str,
        image: str | None = None) -> tuple[int, str]:
    log_path = os.path.join(outdir, f"indirect_{mode}_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "VK_ICD_FILENAMES": icd,
    })
    if image:
        env["AURORA_VK_INDIRECT_OUT"] = image
        try:
            os.unlink(image)
        except FileNotFoundError:
            pass
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test, mode], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read()


def compare_images(ref_path: str, rtl_path: str, failures: list[str],
                   label: str) -> None:
    ref = open(ref_path, "rb").read() if os.path.exists(ref_path) else b""
    rtl = open(rtl_path, "rb").read() if os.path.exists(rtl_path) else b""
    if not ref or len(ref) != len(rtl):
        failures.append(f"{label}: image sizes {len(ref)}/{len(rtl)}")
        return
    diff = sum(1 for a, b in zip(ref, rtl) if a != b)
    print(f"info: {label}: {len(ref)} bytes, {diff} differences")
    if diff:
        first = next(i for i, (a, b) in enumerate(zip(ref, rtl)) if a != b)
        failures.append(f"{label}: {diff} byte differences, first at {first}")


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)

    failures: list[str] = []
    for mode, label in (("graphics", "indirect-pixels"),
                        ("compute", "indirect-dispatch")):
        ref_out = os.path.join(outdir, f"{label}_ref.bin")
        rtl_out = os.path.join(outdir, f"{label}_rtl.bin")
        ref_rc, ref_log = run(test, icd, "ref", outdir, mode, ref_out)
        rtl_rc, rtl_log = run(test, icd, "sim", outdir, mode, rtl_out)
        print(f"info: {mode} ref exit {ref_rc}, rtl exit {rtl_rc}")
        if ref_rc != 0 or rtl_rc != 0:
            failures.append(f"{mode}: a backend failed")
        if f"test_indirect {mode}: PASS" not in ref_log:
            failures.append(f"{mode}: RefBackend did not report PASS")
        if f"test_indirect {mode}: PASS" not in rtl_log:
            failures.append(f"{mode}: RTL did not report PASS")
        if "Aurora GPU (AISA SimBackend)" not in rtl_log:
            failures.append(f"{mode}: RTL run did not use the SimBackend")
        if mode == "graphics" and "aurora-gfx-rtl: draw" not in rtl_log:
            failures.append("graphics: RTL run did not draw through the GPU")
        if mode == "compute" and "AISA SimBackend (Verilator RTL)" not in rtl_log:
            # A successful sim dispatch must have invoked the RTL backend.
            failures.append("compute: RTL run did not dispatch through the GPU")
        compare_images(ref_out, rtl_out, failures, label)

    for mode in ("negative", "compute-negative"):
        for backend in ("ref", "sim"):
            rc, log = run(test, icd, backend, outdir, mode)
            print(f"info: {mode} {backend} exit {rc}")
            if rc != 0:
                failures.append(f"{mode} {backend}: failed")
            if f"test_indirect {mode}: PASS" not in log:
                failures.append(f"{mode} {backend}: did not report PASS")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("indirect_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
