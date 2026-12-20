#!/usr/bin/env python3
"""G6.9g render-pass secondary command-buffer host/RTL differential.

Runs ``test_secondary_commands`` once on the RefBackend and once on the RTL
SimBackend.  The test renders the same depth-tested scene through inline and
secondary command-buffer render passes at 1x and 4x MSAA (with a 1x resolve
attachment), checks the validation matrix, and dumps every image.  Every
inline/secondary pair must match byte-for-byte on each backend, and every
RefBackend dump must match the RTL dump byte-for-byte (depth allows at most
one 24-bit step for the fixed-point RTL vs host conversion).

Usage: run_secondary_rtl.py <test_secondary_commands> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import glob
import os
import struct
import subprocess
import sys

TIMEOUT = 3600
EXPECTED_FILES = 10
PAIRS = (
    ("sec_1x_color_inline.bin", "sec_1x_color_secondary.bin"),
    ("sec_1x_depth_inline.bin", "sec_1x_depth_secondary.bin"),
    ("sec_msaa_color_inline.bin", "sec_msaa_color_secondary.bin"),
    ("sec_msaa_depth_inline.bin", "sec_msaa_depth_secondary.bin"),
    ("sec_msaa_resolve_inline.bin", "sec_msaa_resolve_secondary.bin"),
)


def skip(message: str) -> None:
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_SECONDARY_OUT": outdir,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "600000")
    log_path = os.path.join(outdir, f"secondary_{backend}.log")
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

    ref_dir = os.path.join(outdir, "secondary_ref")
    rtl_dir = os.path.join(outdir, "secondary_rtl")
    ref_rc, ref_log = run(test, icd, "ref", ref_dir)
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_secondary_commands: PASS" not in ref_log:
        failures.append("host run did not report secondary PASS")
    if "test_secondary_commands: PASS" not in rtl_log:
        failures.append("RTL run did not report secondary PASS")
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
    # Inline vs secondary on each backend must be byte-exact.
    for directory in (ref_dir, rtl_dir):
        for a_name, b_name in PAIRS:
            a = open(os.path.join(directory, a_name), "rb").read()
            b = open(os.path.join(directory, b_name), "rb").read()
            if a != b:
                failures.append(
                    f"{os.path.basename(directory)}: {a_name} != {b_name}")

    total = 0
    max_depth_ulp = 0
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
          f"differences, max depth delta {max_depth_ulp} 24-bit step(s)")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"secondary_commands_rtl: PASS ({len(ref_files)} dumps, "
          f"{total} byte differences)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
