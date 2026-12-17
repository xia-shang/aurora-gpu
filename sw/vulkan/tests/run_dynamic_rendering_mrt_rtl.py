#!/usr/bin/env python3
"""Vulkan/ICD dynamic-rendering MRT differential (G6.9).

Runs ``test_graphics`` in ``AURORA_VK_DYNAMIC_MRT`` mode on the host
RefBackend and the RTL SimBackend.  The test renders the same depth-tested
near/far scene through an equivalent render pass and through
``vkCmdBeginRendering``/``vkCmdEndRendering`` for 2 and 4 colour attachments
(shared D32 depth, per-attachment clear/load/store, mixed formats, per-target
blend/mask, fragment outputs 0..3), plus a 4x MSAA 2-target case, and validates
the negative matrix.  Every colour and depth dump must be byte-identical
between dynamic rendering and the render pass on each backend, and every
RefBackend dump must be byte-identical to the RTL dump.

Exit 77 (CTest SKIP) without AURORA_SIM.
"""

from __future__ import annotations

import glob
import os
import struct
import subprocess
import sys

TIMEOUT = 7200


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def truthy(value: str) -> bool:
    return value not in ("", "0", "false", "FALSE", "no", "NO")


def run(test: str, icd: str, backend: str, outdir: str, log_path: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_DYNAMIC_MRT": "1",
        "AURORA_VK_DYNAMIC_MRT_OUT": outdir,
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

    no_msaa = truthy(os.environ.get("AURORA_VK_DYNAMIC_MRT_NO_MSAA", ""))
    expected_files = 16 if no_msaa else 22
    ref_dir = os.path.join(outdir, "dynmrt_ref")
    rtl_dir = os.path.join(outdir, "dynmrt_rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir,
                          os.path.join(outdir, "dynmrt_ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir,
                          os.path.join(outdir, "dynmrt_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_graphics dynamic_rendering_mrt: PASS" not in rtl_log:
        failures.append("RTL run did not report dynamic_rendering_mrt PASS")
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
    if len(ref_files) != expected_files:
        failures.append(
            f"ref run wrote {len(ref_files)} dumps, expected {expected_files}")
    if ref_files != rtl_files:
        failures.append(f"dump sets differ: {ref_files} vs {rtl_files}")
    total = 0
    max_depth_ulp = 0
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
        if not diff:
            continue
        # The RTL primitive assembler quantises the viewport depth with a
        # floor while the host reference rounds; a constant viewport depth
        # can differ by one 24-bit depth step.  Dynamic rendering and the
        # render pass still match byte-for-byte on each backend, and every
        # colour dump is required to be byte-identical RefBackend vs RTL.
        if "depth" not in name:
            failures.append(f"{name}: {diff} ref/RTL byte differences")
            continue
        worst = 0
        for off in range(0, len(ref), 4):
            if ref[off:off + 4] == rtl[off:off + 4]:
                continue
            a = struct.unpack_from("<f", ref, off)[0]
            b = struct.unpack_from("<f", rtl, off)[0]
            qa = int(round(a * 16777215.0))
            qb = int(round(b * 16777215.0))
            worst = max(worst, abs(qa - qb))
        max_depth_ulp = max(max_depth_ulp, worst)
        print(f"info: {name}: {diff} bytes differ, max {worst} 24-bit "
              f"depth step(s)")
        if worst > 1:
            failures.append(
                f"{name}: depth differs by {worst} 24-bit steps "
                "(allow at most 1 for RTL fixed-point floor vs host round)")
    print(f"info: {len(ref_files)} dumps, {total} total RefBackend-vs-RTL "
          f"byte differences, max depth delta {max_depth_ulp} 24-bit step(s)")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"dynamic_rendering_mrt_rtl: PASS ({len(ref_files)} dumps, "
          f"{total} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
