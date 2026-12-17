#!/usr/bin/env python3
"""2-D/3-D compute dispatch and invocation-builtin differential.

Runs ``test_dispatch3d`` through the ICD on:

* ``AURORA_VK_BACKEND=ref`` -- host AISA reference backend;
* ``AURORA_VK_BACKEND=sim`` -- the Verilator RTL model.

Both backends verify every result against the CPU model; this driver requires
the RefBackend and RTL output buffers (1-D, 2-D direct/indirect, 3-D 4x2x1 and
2x2x2 direct/indirect) to be byte-identical and requires the RTL run to really
use the SimBackend.

Usage: run_dispatch3d_rtl.py <test_exe> <icd.json> <outdir> [repo_root]
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_DISPATCH3D_OUT": out,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    try:
        os.unlink(out)
    except FileNotFoundError:
        pass
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read()


def main() -> int:
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    repo = sys.argv[4] if len(sys.argv) == 5 else os.getcwd()
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        for candidate in (
                os.path.join(repo, "build", "obj_dir", "aurora_sim"),
                os.path.join(os.getcwd(), "build", "obj_dir", "aurora_sim")):
            if os.access(candidate, os.X_OK):
                sim = candidate
                break
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)
    os.environ["AURORA_SIM"] = os.path.abspath(sim)

    ref_out = os.path.join(outdir, "dispatch3d_ref.bin")
    rtl_out = os.path.join(outdir, "dispatch3d_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_out,
                               os.path.join(outdir, "dispatch3d_ref.log"))
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_out,
                               os.path.join(outdir, "dispatch3d_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("the RefBackend run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_dispatch3d: PASS" not in ref_log:
        failures.append("RefBackend run did not report PASS")
    if "test_dispatch3d: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on the SimBackend")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")

    ref_bytes = open(ref_out, "rb").read() if os.path.exists(ref_out) else b""
    rtl_bytes = open(rtl_out, "rb").read() if os.path.exists(rtl_out) else b""
    if not ref_bytes or len(ref_bytes) != len(rtl_bytes):
        failures.append(
            f"output sizes ref={len(ref_bytes)} rtl={len(rtl_bytes)}")
    else:
        diff = sum(1 for a, b in zip(ref_bytes, rtl_bytes) if a != b)
        print(f"info: output {len(ref_bytes)} bytes, {diff} "
              "RefBackend-vs-RTL byte differences")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref_bytes, rtl_bytes))
                         if a != b)
            failures.append(
                f"{diff} RefBackend-vs-RTL byte differences, first at {first}")

    cycles = re.findall(r"aurora-sim: kernel '[^']*': (\d+) workgroup\(s\) x "
                        r"(\d+) thread\(s\), cycles=(\d+)", rtl_log)
    if cycles:
        print("info: RTL dispatches: " + ", ".join(
            f"{wg}x{th} wg/thread cycles={cyc}" for wg, th, cyc in cycles))

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("dispatch3d_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
