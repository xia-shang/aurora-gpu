#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for the Vulkan 1.1 descriptor slice.

Runs ``test_descriptors11`` on the host RefBackend and the Verilator RTL
SimBackend.  The binary covers descriptor-indexing feature/property query
consistency, layout flags/limits and support query behavior, pool/set
accounting and stale handles, immutable sampler validation/updates/copies,
descriptor-set and push descriptor update templates, and real dispatches
consuming immutable combined image samplers through both template paths.

Usage: run_descriptors11_rtl.py <test> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 7200

MARKERS = (
    "descriptors11 query/feature consistency PASS",
    "descriptors11 layout feature gating PASS",
    "descriptors11 layout/support validation PASS",
    "descriptors11 pool/set accounting PASS",
    "descriptors11 mutable layout/pool validation PASS",
    "descriptors11 mutable execution/copies PASS",
    "descriptors11 immutable samplers host PASS",
    "descriptors11 immutable/push execution PASS",
    "test_descriptors11: PASS",
)


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, dump: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_DUT_DUMP": dump,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    try:
        os.unlink(dump)
    except FileNotFoundError:
        pass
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
        for candidate in (
                "build/obj_dir/aurora_sim",
                os.path.join(os.getcwd(), "build", "obj_dir", "aurora_sim")):
            if os.access(candidate, os.X_OK):
                sim = candidate
                break
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.environ["AURORA_SIM"] = os.path.abspath(sim)
    os.makedirs(outdir, exist_ok=True)

    ref_dump = os.path.join(outdir, "ref.bin")
    rtl_dump = os.path.join(outdir, "rtl.bin")
    ref_rc, ref_log = run(test, icd, "ref", ref_dump,
                          os.path.join(outdir, "ref.log"))
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dump,
                          os.path.join(outdir, "rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("RefBackend run failed")
    if rtl_rc != 0:
        failures.append("RTL run failed")
    for marker in MARKERS:
        if marker not in ref_log:
            failures.append(f"host run missing marker: {marker}")
        if marker not in rtl_log:
            failures.append(f"RTL run missing marker: {marker}")
    if "test_descriptors11: PASS (RTL backend)" not in rtl_log:
        failures.append("RTL run did not report PASS on SimBackend")
    if ("Aurora GPU (AISA SimBackend)" not in rtl_log and
            "using the Verilator RTL simulator backend" not in rtl_log):
        failures.append("RTL run did not use SimBackend")
    cycles = re.findall(
        r"aurora-sim: kernel '[^']*': 1 workgroup\(s\) x \d+ thread\(s\), "
        r"cycles=(\d+)", rtl_log)
    print(f"info: RTL kernels: {len(cycles)}")
    if len(cycles) < 2:
        failures.append(
            f"RTL executed only {len(cycles)} kernel dispatch(es), expected >= 2")
    elif cycles:
        print("info: RTL kernel cycles: " + ", ".join(cycles[:8]))

    ref = open(ref_dump, "rb").read() if os.path.exists(ref_dump) else b""
    rtl = open(rtl_dump, "rb").read() if os.path.exists(rtl_dump) else b""
    if len(ref) == 0 or len(rtl) == 0:
        failures.append("descriptor11 result dump is empty")
    elif len(ref) != len(rtl):
        failures.append(f"dump length mismatch {len(ref)} != {len(rtl)}")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: dump {len(ref)} bytes, {diff} RefBackend-vs-RTL "
              "byte differences")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref, rtl))
                         if a != b)
            failures.append(
                f"{diff} RefBackend-vs-RTL byte differences, first at {first}")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("descriptors11_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
