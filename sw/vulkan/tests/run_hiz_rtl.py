#!/usr/bin/env python3
"""Vulkan/ICD G6.3b Hi-Z + depth-state RTL differential test.

Runs ``test_graphics`` in three directed modes on the host RefBackend and on
the RTL SimBackend at 32x32, then compares the colour and depth dumps byte for
byte:

* ``hiz_full``   -- near draw then an exactly co-located far draw. Every far
                    fragment is occluded; the images must be identical and the
                    RTL log must report Hi-Z tile rejections.
* ``hiz_partial``-- near draw then a larger far draw. Fragments outside the
                    near triangle must survive exactly.
* ``depthstate`` -- inclusive depth bounds, then depth clamp + constant bias.
                    The host model and RTL must agree pixel for pixel.

Usage: run_hiz_rtl.py <test_graphics> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
import time

SIZE = 32
MAX_CYCLES = 800000
TIMEOUT = 1200

DRAW_RE = re.compile(
    r"aurora-gfx-rtl: draw .*?fs_invocations=(\d+) .*?"
    r"early_z=(\w+) tested=(\d+) rejected=(\d+) shaded=(\d+) "
    r"ez_cycles=(\d+) hiz_tiles=(\d+) hiz_rejected=(\d+) "
    r"hiz_skipped=(\d+) hiz_cycles=(\d+)")

MODES = ("hiz_full", "hiz_partial", "depthstate")


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, mode: str,
        outdir: str) -> tuple[int, str, str, str, float]:
    color = os.path.join(outdir, f"{mode}_{backend}.bin")
    depth = os.path.join(outdir, f"{mode}_{backend}_depth.bin")
    clamp_color = os.path.join(outdir, f"{mode}_{backend}_clamp.bin")
    clamp_depth = os.path.join(outdir, f"{mode}_{backend}_clamp_depth.bin")
    log_path = os.path.join(outdir, f"{mode}_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_HIZ": "1",
        "AURORA_VK_GRAPHICS_SIZE": str(SIZE),
        "VK_ICD_FILENAMES": icd,
    })
    if mode == "depthstate":
        env["AURORA_VK_DEPTHSTATE"] = "1"
        env["AURORA_VK_DEPTHSTATE_OUT"] = color
        env["AURORA_VK_DEPTHSTATE_DEPTH_OUT"] = depth
        env["AURORA_VK_DEPTHSTATE_CLAMP_OUT"] = clamp_color
        env["AURORA_VK_DEPTHSTATE_CLAMP_DEPTH_OUT"] = clamp_depth
    else:
        env["AURORA_VK_HIZ_MODE"] = "full" if mode == "hiz_full" else "partial"
        env["AURORA_VK_HIZ_OUT"] = color
        env["AURORA_VK_HIZ_DEPTH_OUT"] = depth
    if backend == "sim":
        env["AURORA_SIM_MAX_CYCLES"] = str(MAX_CYCLES)
        env["AURORA_SIM_TIMEOUT_MS"] = "900000"
    start = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read(), color, depth, time.time() - start


def compare(name: str, ref: str, rtl: str, failures: list[str]) -> None:
    a = open(ref, "rb").read() if os.path.exists(ref) else b""
    b = open(rtl, "rb").read() if os.path.exists(rtl) else b""
    if len(a) != SIZE * SIZE * 4 or len(b) != len(a):
        failures.append(f"{name}: bad size {len(a)}/{len(b)}")
        return
    if "depth" in name:
        # The RTL assembler's fixed-point viewport transform and the host
        # rasterizer can differ by one 24-bit depth ULP; Hi-Z itself must not
        # change the value. Allow exactly that quantisation step and report it.
        worst = 0.0
        diff = 0
        for i in range(0, len(a), 4):
            va = struct.unpack_from("<f", a, i)[0]
            vb = struct.unpack_from("<f", b, i)[0]
            d = abs(va - vb)
            if d > worst:
                worst = d
            if d > 1.5 / 16777215.0:
                diff += 1
        if diff:
            failures.append(f"{name}: {diff} depth words differ vs RefBackend")
        else:
            print(f"info: {name} matches within {worst:.3e}")
        return
    diff = sum(1 for x, y in zip(a, b) if x != y)
    if diff:
        failures.append(f"{name}: {diff} byte differences vs RefBackend")


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)

    failures: list[str] = []
    for mode in MODES:
        ref_rc, ref_log, ref_img, ref_depth, ref_s = run(
            test, icd, "ref", mode, outdir)
        rtl_rc, rtl_log, rtl_img, rtl_depth, rtl_s = run(
            test, icd, "sim", mode, outdir)
        print(f"info: {mode} {SIZE}x{SIZE} ref exit {ref_rc} "
              f"({ref_s:.1f}s), rtl exit {rtl_rc} ({rtl_s:.1f}s)")
        if ref_rc != 0 or rtl_rc != 0:
            failures.append(f"{mode}: a backend failed the pixel test")
        expected = "test_graphics hiz: PASS" if mode.startswith("hiz") else \
            "test_graphics depthstate: PASS"
        if expected not in rtl_log:
            failures.append(f"{mode}: RTL run did not report PASS")
        if "Aurora GPU (AISA SimBackend)" not in rtl_log:
            failures.append(f"{mode}: RTL run did not use the SimBackend")
        compare(f"{mode} colour", ref_img, rtl_img, failures)
        compare(f"{mode} depth", ref_depth, rtl_depth, failures)
        if mode == "depthstate":
            compare(f"{mode} clamp colour",
                    os.path.join(outdir, f"{mode}_ref_clamp.bin"),
                    os.path.join(outdir, f"{mode}_sim_clamp.bin"), failures)
            compare(f"{mode} clamp depth",
                    os.path.join(outdir, f"{mode}_ref_clamp_depth.bin"),
                    os.path.join(outdir, f"{mode}_sim_clamp_depth.bin"),
                    failures)

        draws = [m.groups() for m in DRAW_RE.finditer(rtl_log)]
        rejected = [d for d in draws if d[1] == "on" and int(d[7]) > 0]
        if mode == "hiz_full":
            if not rejected:
                failures.append("hiz_full: no RTL draw reported Hi-Z tile "
                                "rejections")
            else:
                d = rejected[-1]
                print(f"info: hiz_full tested={d[2]} rejected={d[3]} "
                      f"shaded={d[4]} tiles={d[6]} tile_rejects={d[7]} "
                      f"skipped={d[8]} cycles={d[9]}")
                if int(d[8]) <= 0:
                    failures.append("hiz_full: Hi-Z skipped no fragments")
                if int(d[7]) <= 0:
                    failures.append("hiz_full: Hi-Z rejected no tiles")
        elif mode == "hiz_partial":
            if not draws:
                failures.append("hiz_partial: no RTL draw line")
            else:
                d = draws[-1]
                print(f"info: hiz_partial tested={d[2]} rejected={d[3]} "
                      f"shaded={d[4]} tiles={d[6]} tile_rejects={d[7]} "
                      f"skipped={d[8]}")
                if int(d[4]) == 0:
                    failures.append("hiz_partial: no fragment survived")
                if int(d[2]) != int(d[3]) + int(d[4]):
                    failures.append("hiz_partial: tested != rejected + shaded")

    if failures:
        for f in failures:
            print(f"fail: {f}")
        return 1
    print("hiz_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
