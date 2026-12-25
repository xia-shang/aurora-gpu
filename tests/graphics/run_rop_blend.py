#!/usr/bin/env python3
"""Default-profile RTL ROP generic blend/logic/dual-source differential.

Runs the host ROP MMIO window (ROP_BLEND_* 0x2900..0x291c) on the default
aurora_sim build, drives the new per-target extended blend/logic words,
RGBA16 constant words and dual-source fragment record words 12/13, and
compares every byte of the 128 KiB memory image against the independent
model in ``tests/test_rop_model.py``. Legacy jobs keep the 4-bit blend mode
path unchanged.

Usage:
  PYTHONPATH=sw:tests python3 tests/graphics/run_rop_blend.py \
      --sim build/obj_dir/aurora_sim
Exit codes: 0 pass, 1 failure, 77 skip (simulator absent).
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_rop_model import (  # noqa: E402
    COLOR_RGB10A2,
    COLOR_RGBA8,
    COLOR_RGBA16,
    COLOR_SRGB8A8,
    FAULT_UNSUPPORTED,
    Fragment,
    RopConfig,
    pack_blend_const16,
    pack_blend_ext,
    rgba,
    rgba16,
    rgb10a2,
    run_rop,
    write_fragments,
)

MEM_BYTES = 2048 * 64
FRAG_BASE = 0x0000
COLOR_BASE = 0x4000
COLOR_BASE1 = 0x6000
DEPTH_BASE = 0x10000
STENCIL_BASE = 0x14000
COUNT_ADDR = 0x1E800
EXIT_CODE = 0x1F800
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


def o_line(case: dict) -> str:
    vals = [0] * 89
    vals[0] = case.get("frag_base", FRAG_BASE)
    vals[1] = case.get("color_base", COLOR_BASE)
    vals[2] = DEPTH_BASE
    vals[3] = COUNT_ADDR
    vals[4] = case.get("width", 4)
    vals[5] = case.get("height", 2)
    vals[10] = case.get("write_mask", 0xF)
    vals[11] = case.get("color_format", COLOR_RGBA8)
    vals[23] = case.get("clear_color0", 0)
    vals[24] = case.get("clear_color1", 0)
    vals[27] = case.get("samples", 1)
    vals[28] = case.get("sample_mask", 0xFF)
    vals[38] = case.get("color_count", 1)
    vals[39] = case.get("color_base1", COLOR_BASE1)
    vals[40] = case.get("color_format1", COLOR_RGBA8)
    vals[42] = case.get("write_mask1", 0xF)
    words = case.get("blend_ext", (0, 0, 0, 0))
    c0, c1 = case.get("blend_const", (0, 0))
    vals[82] = c0
    vals[83] = c1
    vals[84] = words[0]
    vals[85] = words[1]
    vals[86] = words[2]
    vals[87] = words[3]
    vals[88] = case.get("ctl_raw",
                        1 if any(words) or case.get("force_ctl") else 0)
    return "O " + " ".join(str(int(v)) for v in vals)


def cfg_from_case(case: dict) -> RopConfig:
    words = case.get("blend_ext", (0, 0, 0, 0))
    c0, c1 = case.get("blend_const", (0, 0))
    return RopConfig(
        frag_base=case.get("frag_base", FRAG_BASE),
        color_base=case.get("color_base", COLOR_BASE),
        depth_base=DEPTH_BASE,
        frag_count=len(case["fragments"]),
        width=case.get("width", 4), height=case.get("height", 2),
        color_format=case.get("color_format", COLOR_RGBA8),
        color_count=case.get("color_count", 1),
        color_base1=case.get("color_base1", COLOR_BASE1),
        color_format1=case.get("color_format1", COLOR_RGBA8),
        write_mask=case.get("write_mask", 0xF),
        write_mask1=case.get("write_mask1", 0xF),
        blend_ext=tuple(words),
        blend_const0=c0, blend_const1=c1,
    )


def place_case(mem: bytearray, case: dict) -> None:
    fmt = case.get("color_format", COLOR_RGBA8)
    dst = case.get("dst", 0)
    cbase = case.get("color_base", COLOR_BASE)
    if fmt == COLOR_RGBA16:
        struct.pack_into("<Q", mem, cbase, dst & ((1 << 64) - 1))
    else:
        struct.pack_into("<I", mem, cbase, dst & 0xFFFFFFFF)
    if case.get("color_count", 1) > 1:
        dst1 = case.get("dst1", 0)
        struct.pack_into("<I", mem, case.get("color_base1", COLOR_BASE1),
                         dst1 & 0xFFFFFFFF)
    write_fragments(mem, case.get("frag_base", FRAG_BASE),
                    case["fragments"])


def base_image(case: dict) -> bytearray:
    mem = bytearray(MEM_BYTES)
    struct.pack_into("<I", mem, COUNT_ADDR, len(case["fragments"]))
    struct.pack_into("<II", mem, EXIT_CODE, 0, 0x30C00000)
    place_case(mem, case)
    return mem


def make_cases() -> list[dict]:
    cases = []
    c0, c1 = pack_blend_const16(0x8000, 0x4000, 0x2000, 0xC000)

    # RGBA8 generic factors/ops with constants and saturate.
    for label, word, frag, dst in (
        ("rgba8_const_add",
         pack_blend_ext(sf=10, df=1, saf=12, daf=1, cop=0, aop=0),
         rgba(200, 100, 50, 128), rgba(20, 60, 180, 200)),
        ("rgba8_sub_sat",
         pack_blend_ext(sf=14, df=14, saf=14, daf=14, cop=1, aop=2),
         rgba(90, 190, 250, 64), rgba(170, 40, 100, 128)),
        ("rgba8_minmax_const",
         pack_blend_ext(sf=11, df=13, saf=10, daf=12, cop=3, aop=4),
         rgba(50, 100, 150, 64), rgba(200, 30, 90, 180)),
    ):
        cases.append(dict(label=label, fragments=[Fragment(0, 0, color=frag)],
                          dst=dst, blend_ext=(word, 0, 0, 0),
                          blend_const=(c0, c1), color_format=COLOR_RGBA8))

    # RGB10A2 generic ops and constant color/alpha.
    cases.append(dict(
        label="rgb10a2_generic",
        fragments=[Fragment(0, 0, color=rgb10a2(900, 400, 100, 2))],
        dst=rgb10a2(100, 700, 900, 1),
        color_format=COLOR_RGB10A2,
        blend_ext=(pack_blend_ext(sf=10, df=5, saf=12, daf=3, cop=1,
                                  aop=3), 0, 0, 0),
        blend_const=(c0, c1)))

    # sRGB generic blend and constant alpha factors.
    cases.append(dict(
        label="srgb_generic",
        fragments=[Fragment(0, 0, color=rgba(200, 100, 50, 128))],
        dst=rgba(20, 60, 180, 200),
        color_format=COLOR_SRGB8A8,
        blend_ext=(pack_blend_ext(sf=10, df=7, saf=12, daf=9, cop=0,
                                  aop=2), 0, 0, 0),
        blend_const=(c0, c1)))

    # RGBA16 generic with 16-bit constant and dual-source factors.
    cases.append(dict(
        label="rgba16_generic_dual",
        fragments=[Fragment(
            0, 0, color64=rgba16(0xC000, 0x8000, 0x4000, 0xA000),
            src1=rgba16(0x2000, 0x6000, 0xE000, 0x4000))],
        dst=rgba16(0x1000, 0x7000, 0xF000, 0x6000),
        color_format=COLOR_RGBA16,
        blend_ext=(pack_blend_ext(sf=16, df=13, saf=18, daf=12, cop=2,
                                  aop=1), 0, 0, 0),
        blend_const=(c0, c1)))

    # Representative raw-bit logic operations (the 16-op truth table is
    # covered exhaustively by test_rop_model and test_core_raster_rop).
    for op in (0, 6, 12, 15):
        cases.append(dict(
            label=f"logic_{op}",
            fragments=[Fragment(0, 0, color=rgba(0x20, 0x40, 0x60, 0x80))],
            dst=rgba(0xE0, 0xC0, 0xA0, 0x70), color_format=COLOR_RGBA8,
            blend_ext=(pack_blend_ext(logic=op, logic_en=True), 0, 0, 0)))

    # Dual-source SRC1_COLOR/ALPHA and inverses on RGBA8.
    cases.append(dict(
        label="rgba8_dual_src1",
        fragments=[Fragment(0, 0, color=rgba(255, 255, 255, 200),
                            src1=rgba(0, 255, 0, 128))],
        dst=rgba(255, 0, 0, 100), color_format=COLOR_RGBA8,
        blend_ext=(pack_blend_ext(sf=15, df=16, saf=17, daf=18, cop=0,
                                  aop=1), 0, 0, 0)))

    # MRT: target 0 dual-source, target 1 independent constant MIN blend.
    cases.append(dict(
        label="mrt_independent",
        fragments=[Fragment(0, 0, color=rgba(200, 100, 50, 128),
                            src1=rgba(100, 200, 50, 64),
                            color1=rgba(10, 200, 30, 250))],
        dst=rgba(10, 20, 30, 40), dst1=rgba(150, 120, 90, 80),
        color_count=2, color_format=COLOR_RGBA8,
        blend_ext=(pack_blend_ext(sf=15, df=1, saf=17, daf=0, cop=0, aop=0),
                   pack_blend_ext(sf=10, df=5, saf=12, daf=13, cop=3, aop=4),
                   0, 0),
        blend_const=(c0, c1), force_ctl=True))

    # Legacy-compatible 4-bit mode still works with the new window disabled.
    cases.append(dict(
        label="legacy_mode_without_ctl",
        fragments=[Fragment(0, 0, color=rgba(200, 100, 50, 128))],
        dst=rgba(20, 60, 180, 200), color_format=COLOR_RGBA8,
        blend_ext=(0, 0, 0, 0), legacy_blend=1, force_ctl=False))
    return cases


def run_sim(sim: str, image_path: str, script_path: str):
    return subprocess.run(
        [sim, "--image", image_path, "--script", script_path, "--quiet"],
        cwd=ROOT, capture_output=True, text=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM",
        os.path.join(ROOT, "build", "obj_dir", "aurora_sim")))
    ap.add_argument("--out", default=os.path.join(
        ROOT, "build", "rop-blend-raw"))
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        print(f"skip: simulator {args.sim} absent")
        return 77
    os.makedirs(args.out, exist_ok=True)
    failures = 0
    cases = make_cases()
    # Pack every positive case into one simulator invocation with disjoint
    # fragment/colour regions so a -O0 simulator start is paid only once.
    for idx, case in enumerate(cases):
        case["frag_base"] = idx * 0x80
        case["color_base"] = 0x4000 + idx * 0x80
        case["color_base1"] = 0x4000 + idx * 0x80 + 0x40
    image = bytearray(MEM_BYTES)
    struct.pack_into("<I", image, COUNT_ADDR, 1)
    struct.pack_into("<II", image, EXIT_CODE, 0, 0x30C00000)
    script_lines = []
    for case in cases:
        place_case(image, case)
        if "legacy_blend" in case:
            toks = o_line(case).split()
            toks[10] = str(case["legacy_blend"])
            script_lines.append(" ".join(toks))
        else:
            script_lines.append(o_line(case))
    expected = bytearray(image)
    for case in cases:
        cfg = cfg_from_case(case)
        if "legacy_blend" in case:
            cfg.blend_mode = case["legacy_blend"]
        r = run_rop(expected, cfg)
        if r.fault != 0:
            print(f"[rop-blend-raw] {case['label']}: model fault {r.fault}")
            failures += 1
    ipath = os.path.join(args.out, "positive.img")
    spath = os.path.join(args.out, "positive.sim")
    dpath = os.path.join(args.out, "positive.bin")
    open(ipath, "wb").write(image)
    script = "\n".join(script_lines + [
        f"D 0x0 0x{MEM_BYTES:x} {dpath}",
        f"L 0x{EXIT_CODE:x} 1 1 0x1000 0",
    ]) + "\n"
    open(spath, "w").write(script)
    proc = run_sim(args.sim, ipath, spath)
    got = open(dpath, "rb").read() if os.path.exists(dpath) else b""
    if proc.returncode != 0 or got != bytes(expected):
        print(f"[rop-blend-raw] shared positive script: FAIL "
              f"rc={proc.returncode}")
        if proc.returncode != 0:
            print((proc.stdout + proc.stderr)[-1000:])
        elif got:
            diff = next((i for i, (a, b) in enumerate(
                zip(got, expected)) if a != b), -1)
            label = "out-of-range"
            for case in cases:
                if 0x4000 <= diff < 0x4000 + len(cases) * 0x80:
                    idx = (diff - 0x4000) // 0x80
                    label = cases[idx]["label"]
                    break
            print(f"  first byte diff at 0x{diff:x} ({label}): "
                  f"rtl={got[diff]:02x} model={expected[diff]:02x}")
        failures += 1
    else:
        print(f"[rop-blend-raw] {len(cases)} positive jobs: PASS")
    # Negative matrices: malformed words/faults must reject with fault 3.
    neg = (
        ("neg_factor", (pack_blend_ext(sf=19), 0, 0, 0)),
        ("neg_op", (pack_blend_ext(cop=5), 0, 0, 0)),
        ("neg_legacy_high", (0x10, 0, 0, 0)),
        ("neg_logic_mismatch",
         (pack_blend_ext(logic=6, logic_en=True),
          pack_blend_ext(logic=7, logic_en=True), 0, 0)),
    )
    for label, words in neg:
        case = dict(
            label=label,
            fragments=[Fragment(0, 0, color=rgba(1, 2, 3, 4))],
            dst=rgba(9, 8, 7, 6), color_format=COLOR_RGBA8,
            blend_ext=words, color_count=2 if "mismatch" in label else 1)
        if "mismatch" in label:
            case["color_base1"] = COLOR_BASE1
        exp = base_image(case)
        model_cfg = cfg_from_case(case)
        before = bytes(exp)
        mr = run_rop(exp, model_cfg)
        ipath = os.path.join(args.out, f"{label}.img")
        spath = os.path.join(args.out, f"{label}.sim")
        open(ipath, "wb").write(before)
        open(spath, "w").write(o_line(case) + "\n")
        proc = run_sim(args.sim, ipath, spath)
        text = proc.stdout + proc.stderr
        m = re.search(r"rop fault=(\d+)", text)
        ok = (mr.fault == FAULT_UNSUPPORTED and proc.returncode != 0 and
              m is not None and int(m.group(1)) == FAULT_UNSUPPORTED)
        print(f"[rop-blend-raw] {label}: "
              f"{'PASS' if ok else 'FAIL'} rc={proc.returncode} "
              f"fault={m.group(1) if m else 'none'} "
              f"model={mr.fault}")
        if not ok:
            failures += 1
    # Reserved ROP_BLEND_CTL bits must fault loudly (the top injects an
    # invalid factor word so the ROP reports fault 3 before touching memory).
    case = dict(
        label="neg_ctl_reserved",
        fragments=[Fragment(0, 0, color=rgba(1, 2, 3, 4))],
        dst=rgba(9, 8, 7, 6), color_format=COLOR_RGBA8,
        blend_ext=(0, 0, 0, 0), ctl_raw=0x2)
    img = base_image(case)
    ipath = os.path.join(args.out, "neg_ctl_reserved.img")
    spath = os.path.join(args.out, "neg_ctl_reserved.sim")
    open(ipath, "wb").write(img)
    open(spath, "w").write(o_line(case) + "\n")
    proc = run_sim(args.sim, ipath, spath)
    text = proc.stdout + proc.stderr
    m = re.search(r"rop fault=(\d+)", text)
    ok = (proc.returncode != 0 and m is not None and
          int(m.group(1)) == FAULT_UNSUPPORTED)
    print(f"[rop-blend-raw] neg_ctl_reserved: "
          f"{'PASS' if ok else 'FAIL'} rc={proc.returncode} "
          f"fault={m.group(1) if m else 'none'}")
    if not ok:
        failures += 1
    if failures:
        print(f"[rop-blend-raw] {failures} failure(s)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
