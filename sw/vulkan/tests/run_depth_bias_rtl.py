#!/usr/bin/env python3
"""RefBackend-vs-RTL differential for non-zero depthBiasSlopeFactor.

Runs ``test_depth_bias`` on the host RefBackend and the RTL SimBackend.  The
executable checks static/dynamic slope bias, clamp, depth bounds, rotated
triangles, all supported 1x depth formats, early-Z/Hi-Z and the negative
matrix on each backend and dumps every scenario's colour/depth attachments.
This driver compares the dumps (colour byte-exact, depth within one attachment
storage step or one 24-bit rasterizer depth step) and requires real RTL
rasterizer/ROP work plus early-Z/Hi-Z rejection counters in the RTL log.

Usage: run_depth_bias_rtl.py <test_depth_bias> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""
from __future__ import annotations

import glob
import os
import re
import struct
import subprocess
import sys

TIMEOUT = 3600
SIZE = 8
PIXELS = SIZE * SIZE
DRAW_RE = re.compile(
    r"aurora-gfx-rtl: draw .*?fs_invocations=(\d+) .*?"
    r"early_z=(\w+) tested=(\d+) rejected=(\d+) shaded=(\d+) "
    r"ez_cycles=(\d+) hiz_tiles=(\d+) hiz_rejected=(\d+) "
    r"hiz_skipped=(\d+) hiz_cycles=(\d+)")


def skip(message: str) -> None:
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str):
    log_path = os.path.join(outdir, f"depth_bias_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_DEPTH_BIAS_OUT": outdir,
        "VK_ICD_FILENAMES": icd,
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read()


def depth_format(name: str):
    """Return (bytes_per_pixel, kind, raw_max) for a dump file name."""
    if "d32s8" in name:
        return 8, "f32", 0xFFFFFFFF
    if "d32_sfloat" in name or "_d32" in name:
        return 4, "f32", 0xFFFFFF
    if "d16" in name:
        return 2, "u16", 0xFFFF
    if any(tag in name for tag in ("d24s8", "x8d24")):
        return 4, "u24", 0xFFFFFF
    return 4, "f32", 0xFFFFFF


def normalize_depth(raw: bytes, name: str) -> list[float]:
    bpp, kind, _ = depth_format(name)
    out = []
    for i in range(PIXELS):
        off = i * bpp
        if kind == "f32":
            out.append(struct.unpack_from("<f", raw, off)[0])
        elif kind == "u16":
            out.append(struct.unpack_from("<H", raw, off)[0] / 65535.0)
        else:
            out.append((struct.unpack_from("<I", raw, off)[0] & 0xFFFFFF) /
                       16777215.0)
    return out


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)
    ref_dir = os.path.join(outdir, "ref")
    rtl_dir = os.path.join(outdir, "rtl")
    os.makedirs(ref_dir, exist_ok=True)
    os.makedirs(rtl_dir, exist_ok=True)

    failures = []
    ref_rc, ref_log = run(test, icd, "ref", ref_dir)
    rtl_rc, rtl_log = run(test, icd, "sim", rtl_dir)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0 or rtl_rc != 0:
        failures.append("a backend failed the depth-bias test")
    for log, backend in ((ref_log, "ref"), (rtl_log, "sim")):
        if "test_depth_bias: PASS" not in log:
            failures.append(f"{backend} run did not report PASS")
    if "Verilator RTL simulator backend" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the GPU")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")
    if "aurora-rtl: rop" not in rtl_log:
        failures.append("RTL run did not execute the RTL ROP")
    draws = [m.groups() for m in DRAW_RE.finditer(rtl_log)]
    ez_draws = [d for d in draws
                if d[1] == "on" and int(d[3]) > 0 and int(d[6]) > 0 and
                int(d[7]) > 0 and int(d[8]) > 0]
    if not ez_draws:
        failures.append("no RTL draw reported early-Z/Hi-Z slope-bias "
                        "rejection counters")
    else:
        d = ez_draws[-1]
        print(f"info: RTL early-Z/Hi-Z draw: tested={d[2]} rejected={d[3]} "
              f"shaded={d[4]} tiles={d[6]} tile_rejects={d[7]} "
              f"skipped={d[8]} ez_cycles={d[5]} hiz_cycles={d[9]}")

    ref_files = sorted(os.path.basename(p) for p in
                       glob.glob(os.path.join(ref_dir, "*.bin")))
    rtl_files = sorted(os.path.basename(p) for p in
                       glob.glob(os.path.join(rtl_dir, "*.bin")))
    if not ref_files:
        failures.append("ref run wrote no dumps")
    if ref_files != rtl_files:
        failures.append(f"dump sets differ: {ref_files} vs {rtl_files}")
    total_depth_diffs = 0
    for name in ref_files:
        ref = open(os.path.join(ref_dir, name), "rb").read()
        rtl_path = os.path.join(rtl_dir, name)
        if not os.path.exists(rtl_path):
            continue
        rtl = open(rtl_path, "rb").read()
        if len(ref) != len(rtl):
            failures.append(f"{name}: size {len(ref)} vs {len(rtl)}")
            continue
        if name.startswith("color_"):
            diff = sum(1 for a, b in zip(ref, rtl) if a != b)
            print(f"info: {name}: {diff} byte differences")
            if diff:
                failures.append(f"{name}: {diff} ref/RTL colour bytes differ")
            continue
        a = normalize_depth(ref, name)
        b = normalize_depth(rtl, name)
        _, _, raw_max = depth_format(name)
        # One attachment storage step (D16) or one 24-bit rasterizer depth
        # step (D24/D24S8/X8/D32/D32S8).
        allowed = max(1.5 / raw_max, 1.5 / 16777215.0)
        worst = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
        diffs = sum(1 for x, y in zip(a, b) if abs(x - y) > allowed)
        total_depth_diffs += diffs
        print(f"info: {name}: max depth delta {worst:.3e} "
              f"(allowed {allowed:.3e}), {diffs} out-of-tolerance pixels")
        if diffs:
            failures.append(f"{name}: {diffs} depth pixels differ "
                            f"(max delta {worst:.3e} > {allowed:.3e})")
    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"depth_bias_rtl: PASS ({len(ref_files)} dumps, "
          f"{total_depth_diffs} depth tolerance failures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
