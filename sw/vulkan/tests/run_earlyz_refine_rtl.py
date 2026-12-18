#!/usr/bin/env python3
"""Vulkan/ICD G6.3c stencil-aware early-Z and multi-level Hi-Z RTL test.

Runs ``test_graphics`` in directed modes on the host RefBackend and the RTL
SimBackend at 16x16, then compares the dumped attachments byte for byte:

* ``stencil`` -- D24S8 and D32S8 with a seeded stencil/depth pattern followed
  by mixed, all-reject and all-pass stencil-aware early-Z draws (all stencil
  ops KEEP, so the attachment is invariant across the pass).
* ``hiz`` -- multi-level conservative Hi-Z (8x8 base plus 16x16 and 32x32
  reduction levels): a fully occluded full-screen far quad must be rejected
  by the 32x32 L2 tile with L2 rejection counters > 0, and a partially visible
  near/far triangle pair must keep exactly the late-Z survivors.

Usage: run_earlyz_refine_rtl.py <test_graphics> <icd.json> <outdir> <stencil|hiz>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
import time

SIZE = 16
MAX_CYCLES = 800000
TIMEOUT = 1200

DRAW_RE = re.compile(
    r"aurora-gfx-rtl: draw .*?fs_invocations=(\d+) .*?"
    r"early_z=(\w+) tested=(\d+) rejected=(\d+) shaded=(\d+) "
    r"ez_cycles=(\d+) hiz_tiles=(\d+) hiz_rejected=(\d+) "
    r"hiz_skipped=(\d+) hiz_cycles=(\d+) "
    r"hiz_l1_tiles=(\d+) hiz_l1_rejected=(\d+) "
    r"hiz_l2_tiles=(\d+) hiz_l2_rejected=(\d+) hiz_levels=(\d+)")


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str,
        extra_env: dict[str, str], tag: str) -> tuple[int, str, float]:
    log_path = os.path.join(outdir, f"{tag}_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_GRAPHICS_SIZE": str(SIZE),
        "AURORA_VK_EARLY_Z": "1",
        "AURORA_VK_HIZ": "1",
        "VK_ICD_FILENAMES": icd,
    })
    env.update({k: v.replace("{backend}", backend).replace("{outdir}", outdir)
                for k, v in extra_env.items()})
    if backend == "sim":
        env["AURORA_SIM_MAX_CYCLES"] = str(MAX_CYCLES)
        env["AURORA_SIM_TIMEOUT_MS"] = "600000"
    start = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read(), time.time() - start


def compare_exact(name: str, a: bytes, b: bytes,
                  failures: list[str]) -> None:
    if len(a) != len(b) or len(a) == 0:
        failures.append(f"{name}: bad dump sizes {len(a)}/{len(b)}")
        return
    diff = sum(1 for x, y in zip(a, b) if x != y)
    if diff:
        failures.append(f"{name}: {diff} byte differences vs RefBackend")
    else:
        print(f"info: {name} byte-identical ({len(a)} bytes)")


def compare_depth(name: str, a: bytes, b: bytes,
                  failures: list[str]) -> None:
    if len(a) != len(b) or len(a) == 0:
        failures.append(f"{name}: bad depth sizes {len(a)}/{len(b)}")
        return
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


def compare_stencil_dump(name: str, a: bytes, b: bytes, d32: bool,
                         failures: list[str]) -> None:
    """Colour and stencil bytes must match exactly; depth allows the RTL
    fixed-point viewport quantisation (one 24-bit step)."""
    if len(a) != len(b) or len(a) == 0:
        failures.append(f"{name}: bad dump sizes {len(a)}/{len(b)}")
        return
    color_bytes = SIZE * SIZE * 4
    if a[:color_bytes] != b[:color_bytes]:
        diff = sum(1 for x, y in zip(a[:color_bytes], b[:color_bytes])
                   if x != y)
        failures.append(f"{name}: {diff} colour byte differences")
    da, db = a[color_bytes:], b[color_bytes:]
    depth_diff = 0
    stencil_diff = 0
    worst = 0.0
    if d32:
        if len(da) != SIZE * SIZE * 8:
            failures.append(f"{name}: bad D32 depth size {len(da)}")
            return
        for p in range(SIZE * SIZE):
            fa = struct.unpack_from("<f", da, p * 8)[0]
            fb = struct.unpack_from("<f", db, p * 8)[0]
            d = abs(fa - fb)
            if d > worst:
                worst = d
            if d > 1.5 / 16777215.0:
                depth_diff += 1
            if da[p * 8 + 4] != db[p * 8 + 4]:
                stencil_diff += 1
    else:
        if len(da) != SIZE * SIZE * 4:
            failures.append(f"{name}: bad D24S8 depth size {len(da)}")
            return
        for p in range(SIZE * SIZE):
            wa = struct.unpack_from("<I", da, p * 4)[0]
            wb = struct.unpack_from("<I", db, p * 4)[0]
            d24 = abs((wa & 0xFFFFFF) - (wb & 0xFFFFFF))
            if d24 > 1:
                depth_diff += 1
            worst = max(worst, d24 / 16777215.0)
            if (wa >> 24) != (wb >> 24):
                stencil_diff += 1
    if depth_diff:
        failures.append(f"{name}: {depth_diff} depth texels differ "
                        f"(worst {worst:.6g})")
    if stencil_diff:
        failures.append(f"{name}: {stencil_diff} stencil bytes differ")
    if not depth_diff and not stencil_diff and \
            a[:color_bytes] == b[:color_bytes]:
        print(f"info: {name} colour/stencil exact, depth within {worst:.3e}"
              f" ({len(a)} bytes)")


def run_stencil(test: str, icd: str, outdir: str) -> list[str]:
    failures: list[str] = []
    env = {
        "AURORA_VK_EARLYZ_STENCIL": "1",
        "AURORA_VK_EARLYZ_STENCIL_OUT": "{outdir}/earlyz_stencil_{backend}.bin",
    }
    ref_rc, ref_log, ref_s = run(test, icd, "ref", outdir, env, "stencil")
    rtl_rc, rtl_log, rtl_s = run(test, icd, "sim", outdir, env, "stencil")
    print(f"info: stencil {SIZE}x{SIZE} ref exit {ref_rc} ({ref_s:.1f}s), "
          f"rtl exit {rtl_rc} ({rtl_s:.1f}s)")
    if ref_rc != 0 or rtl_rc != 0:
        failures.append("a backend failed the stencil early-Z pixel test")
    if "test_graphics earlyz_stencil: PASS" not in rtl_log:
        failures.append("RTL run did not report earlyz_stencil PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    for suffix in (".d24s8.bin", ".d32s8.bin"):
        a = open(f"{outdir}/earlyz_stencil_ref.bin{suffix}", "rb").read() \
            if os.path.exists(f"{outdir}/earlyz_stencil_ref.bin{suffix}") else b""
        b = open(f"{outdir}/earlyz_stencil_sim.bin{suffix}", "rb").read() \
            if os.path.exists(f"{outdir}/earlyz_stencil_sim.bin{suffix}") else b""
        compare_stencil_dump(f"earlyz_stencil{suffix}", a, b,
                             suffix == ".d32s8.bin", failures)
    draws = [m.groups() for m in DRAW_RE.finditer(rtl_log)]
    ez_draws = [d for d in draws if d[1] == "on"]
    rejecters = [d for d in ez_draws if int(d[3]) > 0]
    if len(ez_draws) < 4:
        failures.append(f"expected stencil-aware early-Z draw lines, got "
                        f"{len(ez_draws)}")
    if len(rejecters) < 2:
        failures.append("stencil-aware early-Z rejected no fragments")
    for d in ez_draws:
        tested, rejected, shaded = int(d[2]), int(d[3]), int(d[4])
        if rejected + shaded != tested:
            failures.append("stencil early-Z tested != rejected + shaded")
            break
    if ez_draws:
        d = rejecters[-1] if rejecters else ez_draws[0]
        print(f"info: stencil early-Z tested={d[2]} rejected={d[3]} "
              f"shaded={d[4]} fs_invocations={d[0]} ez_cycles={d[5]}")
    return failures


def run_hiz(test: str, icd: str, outdir: str) -> list[str]:
    failures: list[str] = []
    for sub in ("full", "partial"):
        env = {
            "AURORA_VK_HIZ_MULTI": sub,
            "AURORA_VK_HIZ_MULTI_OUT": "{outdir}/hiz_multi_" + sub + "_{backend}.bin",
            "AURORA_VK_HIZ_MULTI_DEPTH_OUT":
                "{outdir}/hiz_multi_" + sub + "_{backend}_depth.bin",
        }
        tag = f"hiz_multi_{sub}"
        ref_rc, ref_log, ref_s = run(test, icd, "ref", outdir, env, tag)
        rtl_rc, rtl_log, rtl_s = run(test, icd, "sim", outdir, env, tag)
        print(f"info: {tag} {SIZE}x{SIZE} ref exit {ref_rc} ({ref_s:.1f}s), "
              f"rtl exit {rtl_rc} ({rtl_s:.1f}s)")
        if ref_rc != 0 or rtl_rc != 0:
            failures.append(f"{tag}: a backend failed the pixel test")
        if "test_graphics hiz_multi: PASS" not in rtl_log:
            failures.append(f"{tag}: RTL run did not report hiz_multi PASS")
        if "Aurora GPU (AISA SimBackend)" not in rtl_log:
            failures.append(f"{tag}: RTL run did not use the SimBackend")
        a = open(f"{outdir}/{tag}_ref.bin", "rb").read() \
            if os.path.exists(f"{outdir}/{tag}_ref.bin") else b""
        b = open(f"{outdir}/{tag}_sim.bin", "rb").read() \
            if os.path.exists(f"{outdir}/{tag}_sim.bin") else b""
        compare_exact(f"{tag} colour", a, b, failures)
        da = open(f"{outdir}/{tag}_ref_depth.bin", "rb").read() \
            if os.path.exists(f"{outdir}/{tag}_ref_depth.bin") else b""
        db = open(f"{outdir}/{tag}_sim_depth.bin", "rb").read() \
            if os.path.exists(f"{outdir}/{tag}_sim_depth.bin") else b""
        compare_depth(f"{tag} depth", da, db, failures)
        draws = [m.groups() for m in DRAW_RE.finditer(rtl_log)]
        if not draws:
            failures.append(f"{tag}: no RTL draw lines")
            continue
        if sub == "full":
            hl = [d for d in draws if d[1] == "on" and int(d[13]) > 0]
            if not hl:
                failures.append("hiz full: no draw reported L2 tile rejections")
            else:
                d = hl[-1]
                print(f"info: hiz_full L2 tiles={d[12]} L2 rejected={d[13]} "
                      f"L1 tiles={d[10]} L1 rejected={d[11]} "
                      f"base tiles={d[6]} base rejected={d[7]} "
                      f"skipped={d[8]} levels={d[14]} tested={d[2]} "
                      f"rejected={d[3]} shaded={d[4]}")
                if int(d[8]) <= 0:
                    failures.append("hiz full: L2 reject skipped no fragments")
                if int(d[14]) != 3:
                    failures.append("hiz full: multi-level pyramid not built")
        else:
            d = draws[-1]
            tested, rejected, shaded = int(d[2]), int(d[3]), int(d[4])
            print(f"info: hiz_partial tested={tested} rejected={rejected} "
                  f"shaded={shaded} base tiles={d[6]} base rejected={d[7]} "
                  f"L1 rejected={d[11]} L2 rejected={d[13]} levels={d[14]}")
            if d[1] != "on" or shaded <= 0:
                failures.append("hiz partial: early-Z did not keep survivors")
            if tested != rejected + shaded:
                failures.append("hiz partial: tested != rejected + shaded")
            if int(d[14]) != 3:
                failures.append("hiz partial: multi-level pyramid not built")
    return failures


def main() -> int:
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    test, icd, outdir, mode = sys.argv[1:5]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)
    if mode == "stencil":
        failures = run_stencil(test, icd, outdir)
    elif mode == "hiz":
        failures = run_hiz(test, icd, outdir)
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    if failures:
        for f in failures:
            print(f"fail: {f}")
        return 1
    print(f"earlyz_refine_rtl({mode}): PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
