#!/usr/bin/env python3
"""G6.9g.2 multi-subpass render-pass host/RTL differential.

Runs ``test_multi_subpass`` once on the RefBackend and once on the RTL
SimBackend.  The test builds (a) the G6.9g.2 two-subpass render pass with
colour attachments 0/1/2, shared depth, a subpass-0 MRT draw, a subpass-1
input-attachment draw sampling attachment 0 (swapping red/blue into attachment
1) and attachment 2 preserved across subpass 1 and (b) the G6.9g.4
three-subpass dependency/attachment-breadth pass over four 1x RGBA8 colour
attachments exercising external/internal dependency edges, LOAD/CLEAR/
DONT_CARE load and STORE combinations, multiple preserve lists and chained
input attachments and (c) a per-subpass 4x MSAA resolve into a 1x attachment
consumed by a later input-attachment subpass, with attachment 0..3 in arbitrary
declaration order and an unused declared attachment retaining its seeded bytes.
Both use bounded subpass dependencies and per-subpass secondary command
buffers where applicable.  Inline/secondary dumps must match byte-for-byte on
each backend and every RefBackend dump must match the RTL dump byte-for-byte
(the original depth dump allows at most one 24-bit step for the fixed-point
RTL vs host path; all colour dumps are bit-exact; the six bounded
depth/stencil input-attachment colour dumps allow at most two 8-bit channel
steps for the fixed-point depth clear/readback path).

Usage: run_multi_subpass_rtl.py <test_multi_subpass> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import glob
import os
import struct
import subprocess
import sys

TIMEOUT = 3600
EXPECTED_FILES = 25
PAIRS = (
    ("msp_att0_inline.bin", "msp_att0_secondary.bin"),
    ("msp_att1_inline.bin", "msp_att1_secondary.bin"),
    ("msp_att2_inline.bin", "msp_att2_secondary.bin"),
    ("msp_depth_inline.bin", "msp_depth_secondary.bin"),
    ("msp_chain_att0_inline.bin", "msp_chain_att0_secondary.bin"),
    ("msp_chain_att1_inline.bin", "msp_chain_att1_secondary.bin"),
    ("msp_chain_att2_inline.bin", "msp_chain_att2_secondary.bin"),
    ("msp_chain_att3_inline.bin", "msp_chain_att3_secondary.bin"),
)


def skip(message: str) -> None:
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_MULTI_SUBPASS_OUT": outdir,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "600000")
    log_path = os.path.join(outdir, f"multi_subpass_{backend}.log")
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

    ref_dir = os.path.join(outdir, "multi_subpass_ref")
    rtl_dir = os.path.join(outdir, "multi_subpass_rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir)
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_multi_subpass: PASS" not in ref_log:
        failures.append("host run did not report multi_subpass PASS")
    if "test_multi_subpass: PASS" not in rtl_log:
        failures.append("RTL run did not report multi_subpass PASS")
    if ("using the Verilator RTL simulator backend" not in rtl_log and
            "Aurora GPU (AISA SimBackend)" not in rtl_log):
        failures.append("RTL run did not use the SimBackend")
    for token, label in (
        ("aurora-gfx-rtl: draw", "RTL graphics draw"),
        ("aurora-rtl: raster", "RTL rasterizer"),
        ("aurora-rtl: rop", "RTL ROP"),
    ):
        if token not in rtl_log:
            failures.append(f"RTL run has no {label} evidence")

    ref_files = sorted(os.path.basename(p)
                       for p in glob.glob(ref_dir + "/*.bin"))
    rtl_files = sorted(os.path.basename(p)
                       for p in glob.glob(rtl_dir + "/*.bin"))
    if len(ref_files) != EXPECTED_FILES:
        failures.append(
            f"ref run wrote {len(ref_files)} dumps, expected {EXPECTED_FILES}")
    if ref_files != rtl_files:
        failures.append(f"dump sets differ: {ref_files} vs {rtl_files}")
    for directory in (ref_dir, rtl_dir):
        for a_name, b_name in PAIRS:
            a = open(os.path.join(directory, a_name), "rb").read()
            b = open(os.path.join(directory, b_name), "rb").read()
            if a != b:
                failures.append(
                    f"{os.path.basename(directory)}: {a_name} != {b_name}")

    total = 0
    max_depth_ulp = 0
    max_ds_channel = 0
    for name in ref_files:
        ref = open(os.path.join(ref_dir, name), "rb").read()
        rtl = open(os.path.join(rtl_dir, name), "rb").read()
        if len(ref) != len(rtl):
            failures.append(f"{name}: size {len(ref)} vs {len(rtl)}")
            continue
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        total += diff
        if not diff:
            continue
        if name.startswith("msp_ds_"):
            worst = max(abs(a - b) for a, b in zip(ref, rtl))
            max_ds_channel = max(max_ds_channel, worst)
            if worst > 2:
                failures.append(
                    f"{name}: depth/stencil input colour differs by "
                    f"{worst} 8-bit channel step(s)")
            continue
        if "depth" not in name:
            failures.append(f"{name}: {diff} RefBackend/RTL byte differences")
            continue
        worst = 0
        for off in range(0, len(ref), 4):
            if ref[off:off + 4] == rtl[off:off + 4]:
                continue
            af = struct.unpack_from("<f", ref, off)[0]
            bf = struct.unpack_from("<f", rtl, off)[0]
            qa = int(round(af * 16777215.0))
            qb = int(round(bf * 16777215.0))
            worst = max(worst, abs(qa - qb))
        max_depth_ulp = max(max_depth_ulp, worst)
        if worst > 1:
            failures.append(
                f"{name}: depth differs by {worst} 24-bit steps")
    print(f"info: {len(ref_files)} dumps, {total} RefBackend/RTL byte "
          f"differences, max depth delta {max_depth_ulp} 24-bit step(s), "
          f"max depth/stencil input channel delta {max_ds_channel}")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"multi_subpass_rtl: PASS ({len(ref_files)} dumps, "
          f"{total} byte differences)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
