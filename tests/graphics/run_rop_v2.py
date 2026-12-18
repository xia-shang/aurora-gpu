#!/usr/bin/env python3
"""Pixel-exact ROP v2 regression through the AuroraTop host register path.

The standalone Verilator ROP bench (``tests/rop/run_rop.py``) drives the ROP
module directly. This script drives the same ROP through the *system* model
(``aurora_sim``): the host MMIO window 0x0400 selects colour/depth formats,
stencil state and fast clear, then the ROP runs over a fragment buffer staged
with ``S`` word writes. Every colour/depth/stencil byte is compared against
``tests/test_rop_model.py``.

Usage::

    python3 tests/graphics/run_rop_v2.py [--sim PATH]

The simulator is taken from ``--sim``, ``$AURORA_SIM`` or
``build/obj_dir/aurora_sim``.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
from dataclasses import dataclass

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_rop_model import (  # noqa: E402
    BLEND_MIN,
    BLEND_NONE,
    BLEND_SRC_ALPHA,
    COLOR_RGB10A2,
    COLOR_RGBA8,
    COLOR_RGBA16,
    COLOR_SRGB8A8,
    DEPTH_ALWAYS,
    DEPTH_D24,
    DEPTH_D24S8,
    DEPTH_D32,
    DEPTH_GREATER,
    DEPTH_LESS,
    RESOLVE_AVERAGE,
    RESOLVE_MAX,
    RESOLVE_MIN,
    RESOLVE_NONE,
    RESOLVE_SAMPLE_ZERO,
    STENCIL_ALWAYS,
    STENCIL_EQUAL,
    STENCIL_INCR_SAT,
    STENCIL_KEEP,
    STENCIL_REPLACE,
    Fragment,
    RopConfig,
    color_stride,
    rgba,
    rgba16,
    rgb10a2,
    run_rop,
    write_fragments,
)

FRAG_BASE = 0x100000
COLOR_BASE = 0x200000
DEPTH_BASE = 0x300000
STENCIL_BASE = 0x3F0000
MEM_BYTES = 0x400000


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


@dataclass
class Case:
    label: str
    width: int
    height: int
    fragments: list[Fragment]
    color_format: int = COLOR_RGBA8
    depth_format: int = DEPTH_D24
    depth_enable: bool = False
    depth_write: bool = False
    depth_func: int = DEPTH_ALWAYS
    blend_mode: int = BLEND_NONE
    write_mask: int = 0xF
    stencil_enable: bool = False
    stencil_func: int = STENCIL_ALWAYS
    stencil_ref: int = 0
    stencil_read_mask: int = 0xFF
    stencil_write_mask: int = 0xFF
    stencil_sfail: int = STENCIL_KEEP
    stencil_zfail: int = STENCIL_KEEP
    stencil_zpass: int = STENCIL_KEEP
    clear_mask: int = 0
    clear_color0: int = 0
    clear_color1: int = 0
    clear_depth: int = 0
    clear_stencil: int = 0
    samples: int = 1
    sample_mask: int = 0xFF
    resolve_base: int = 0
    resolve_enable: bool = False
    resolve_depth_mode: int = RESOLVE_NONE
    resolve_stencil_mode: int = RESOLVE_NONE
    resolve_depth_base: int = 0x3C0000
    resolve_stencil_base: int = 0x3D0000

    def config(self) -> RopConfig:
        return RopConfig(
            frag_base=FRAG_BASE, color_base=COLOR_BASE, depth_base=DEPTH_BASE,
            frag_count=len(self.fragments), width=self.width, height=self.height,
            depth_enable=self.depth_enable, depth_write=self.depth_write,
            depth_func=self.depth_func, blend_mode=self.blend_mode,
            write_mask=self.write_mask, color_format=self.color_format,
            depth_format=self.depth_format, stencil_enable=self.stencil_enable,
            stencil_func=self.stencil_func, stencil_ref=self.stencil_ref,
            stencil_read_mask=self.stencil_read_mask,
            stencil_write_mask=self.stencil_write_mask,
            stencil_sfail=self.stencil_sfail, stencil_zfail=self.stencil_zfail,
            stencil_zpass=self.stencil_zpass, stencil_base=STENCIL_BASE,
            clear_mask=self.clear_mask, clear_color0=self.clear_color0,
            clear_color1=self.clear_color1, clear_depth=self.clear_depth,
            clear_stencil=self.clear_stencil,
            samples=self.samples, sample_mask=self.sample_mask,
            resolve_base=self.resolve_base,
            resolve_enable=self.resolve_enable,
            resolve_depth_mode=self.resolve_depth_mode,
            resolve_stencil_mode=self.resolve_stencil_mode,
            resolve_depth_base=self.resolve_depth_base,
            resolve_stencil_base=self.resolve_stencil_base,
        )


def build_cases() -> list[Case]:
    cases: list[Case] = []

    # 1. RGBA8 min blend with a write mask, depth always/write.
    cases.append(Case(
        label="rgba8 min + mask 0x5 + D24",
        width=16, height=8,
        fragments=[
            Fragment(0, 0, depth=0x000001, color=rgba(0x11, 0x99, 0x22, 0xF0)),
            Fragment(1, 0, depth=0x00ABCD, color=rgba(0xEE, 0x10, 0xDD, 0x0F)),
            Fragment(7, 3, depth=0xFFFFFF, color=rgba(0x80, 0x70, 0x60, 0x50)),
        ],
        depth_enable=True, depth_write=True, blend_mode=BLEND_MIN,
        write_mask=0x5,
    ))

    # 2. RGB10A2 source-alpha with all fields enabled.
    cases.append(Case(
        label="rgb10a2 src-alpha",
        width=8, height=4,
        fragments=[
            Fragment(0, 0, color=rgb10a2(1000, 500, 21, 2)),
            Fragment(1, 0, color=rgb10a2(7, 1023, 512, 1)),
        ],
        color_format=COLOR_RGB10A2, blend_mode=BLEND_SRC_ALPHA,
    ))

    # 3. sRGB min blend with a write mask (decode + linear min + encode).
    cases.append(Case(
        label="srgb min + mask 0x6",
        width=16, height=8,
        fragments=[
            Fragment(0, 0, color=rgba(20, 200, 130, 0xFF)),
            Fragment(1, 0, color=rgba(240, 10, 90, 0xFF)),
        ],
        color_format=COLOR_SRGB8A8, blend_mode=BLEND_MIN, write_mask=0x6,
    ))

    # 4. RGBA16 64-bit colour, source-alpha with byte-pair masking.
    cases.append(Case(
        label="rgba16 src-alpha",
        width=8, height=4,
        fragments=[
            Fragment(0, 0, color64=rgba16(0x8000, 0x4000, 0x2000, 0xFFFF)),
            Fragment(1, 0, color64=rgba16(0x1234, 0x5678, 0x9ABC, 0x8000)),
        ],
        color_format=COLOR_RGBA16, blend_mode=BLEND_SRC_ALPHA,
    ))

    # 5. Packed D24S8 stencil equal/incr with depth always and writes.
    cases.append(Case(
        label="D24S8 stencil equal/incr",
        width=8, height=4,
        fragments=[
            Fragment(0, 0, depth=0x111111, color=rgba(1, 2, 3, 4)),
            Fragment(1, 0, depth=0x222222, color=rgba(5, 6, 7, 8)),
        ],
        depth_format=DEPTH_D24S8, depth_enable=True, depth_write=True,
        stencil_enable=True, stencil_func=STENCIL_EQUAL, stencil_ref=0x20,
        stencil_zpass=STENCIL_REPLACE, stencil_write_mask=0x7F,
    ))

    # 6. D32 depth (GREATER) with the separate u8 stencil buffer.
    cases.append(Case(
        label="D32 GREATER + separate stencil",
        width=8, height=4,
        fragments=[
            Fragment(0, 0, depth=0x90000000, color=rgba(9, 9, 9, 9)),
            Fragment(1, 0, depth=0x10000000, color=rgba(1, 1, 1, 1)),
        ],
        depth_format=DEPTH_D32, depth_enable=True, depth_write=True,
        depth_func=DEPTH_GREATER, stencil_enable=True,
        stencil_func=STENCIL_ALWAYS, stencil_ref=0x77,
        stencil_zpass=STENCIL_REPLACE,
    ))

    # 7. Fast clear of colour + depth + stencil over a non-line-aligned size.
    cases.append(Case(
        label="fast clear colour+depth+stencil",
        width=40, height=30, fragments=[],
        depth_format=DEPTH_D32, stencil_enable=True, clear_mask=0x7,
        clear_color0=0x44332211, clear_depth=0xDEADBEEF,
        clear_stencil=0x5A,
    ))

    # 8. G6.5b 4x MSAA D24S8 per-sample stencil + depth + colour resolve.
    cases.append(Case(
        label="4x MSAA D24S8 stencil replace + resolve",
        width=4, height=2, samples=4, sample_mask=0xF,
        fragments=[
            Fragment(1, 0, depth=0x100,
                     color=rgba(0x10, 0x20, 0x30, 0xFF), coverage=0xF,
                     sample_depths=(0x100, 0x200, 0x300, 0x400)),
        ],
        depth_format=DEPTH_D24S8, depth_enable=True, depth_write=True,
        depth_func=DEPTH_LESS, stencil_enable=True,
        stencil_func=STENCIL_ALWAYS, stencil_ref=0x5A,
        stencil_zpass=STENCIL_REPLACE, write_mask=0xF,
        resolve_base=0x3E0000, resolve_enable=True,
    ))

    # 9. G6.5b 8x MSAA D32S8 fast clear (colour + depth + separate stencil).
    cases.append(Case(
        label="8x MSAA fast clear colour+depth+D32S8 stencil",
        width=4, height=2, fragments=[], samples=8,
        sample_mask=0xFF, depth_format=DEPTH_D32, clear_mask=0x7,
        clear_color0=0x33221100, clear_depth=0xDEADBEEF,
        clear_stencil=0x6B,
    ))

    # 10. G6.5b 4x MSAA D32S8 separate per-sample stencil, depth disabled.
    cases.append(Case(
        label="4x MSAA D32S8 separate stencil + mask",
        width=4, height=2, samples=4, sample_mask=0xF,
        fragments=[
            Fragment(2, 1, depth=0x100, color=rgba(1, 2, 3, 4),
                     coverage=0xF,
                     sample_depths=(0x100, 0x200, 0x300, 0x400)),
        ],
        depth_format=DEPTH_D32, depth_enable=False, depth_write=False,
        depth_func=DEPTH_ALWAYS, stencil_enable=True,
        stencil_func=STENCIL_ALWAYS, stencil_ref=0xA5,
        stencil_zpass=STENCIL_REPLACE, stencil_write_mask=0xF0,
        write_mask=0x7,
    ))

    # 11. G6.5c 4x MSAA RGB10A2 additive blend, mask 0xB and exact resolve.
    cases.append(Case(
        label="4x MSAA RGB10A2 additive mask + resolve",
        width=4, height=2, samples=4, sample_mask=0xF,
        fragments=[
            Fragment(1, 0, depth=0x100,
                     color=rgb10a2(700, 200, 900, 2), coverage=0xF,
                     sample_depths=(0x100, 0x200, 0x300, 0x400)),
            Fragment(2, 1, depth=0x080,
                     color=rgb10a2(100, 1023, 5, 1), coverage=0x5,
                     sample_depths=(0x080, 0x180, 0x280, 0x380)),
        ],
        color_format=COLOR_RGB10A2, depth_format=DEPTH_D24,
        depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        blend_mode=2, write_mask=0xB,
        resolve_base=0x3E0000, resolve_enable=True,
    ))

    # 12. G6.5c 8x MSAA sRGB8_ALPHA8 additive blend, mask 0x7 and resolve.
    cases.append(Case(
        label="8x MSAA sRGB8 additive mask + resolve",
        width=4, height=2, samples=8, sample_mask=0xFF,
        fragments=[
            Fragment(0, 0, depth=0x100,
                     color=rgba(10, 200, 90, 255), coverage=0xFF,
                     sample_depths=(0x100, 0x110, 0x120, 0x130,
                                    0x140, 0x150, 0x160, 0x170)),
        ],
        color_format=COLOR_SRGB8A8, depth_format=DEPTH_D24,
        depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        blend_mode=2, write_mask=0x7,
        resolve_base=0x3E0000, resolve_enable=True,
    ))

    # 13. G6.5c 4x MSAA RGBA16 src-alpha blend, mask 0x9 and 64-bit resolve.
    cases.append(Case(
        label="4x MSAA RGBA16 src-alpha mask + resolve",
        width=4, height=2, samples=4, sample_mask=0xF,
        fragments=[
            Fragment(3, 1, depth=0x100,
                     color64=rgba16(0x8000, 0x4000, 0x2000, 0xC000),
                     coverage=0xF,
                     sample_depths=(0x100, 0x200, 0x300, 0x400)),
        ],
        color_format=COLOR_RGBA16, depth_format=DEPTH_D24,
        depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        blend_mode=BLEND_SRC_ALPHA, write_mask=0x9,
        resolve_base=0x3E0000, resolve_enable=True,
    ))

    # 14. G6.5c 4x MSAA D24S8 depth average + stencil max resolve.
    cases.append(Case(
        label="4x MSAA D24S8 depth average + stencil max resolve",
        width=4, height=2, samples=4, sample_mask=0xF,
        fragments=[],
        depth_format=DEPTH_D24S8,
        resolve_depth_mode=RESOLVE_AVERAGE,
        resolve_stencil_mode=RESOLVE_MAX,
    ))

    # 15. G6.5c 8x MSAA D32S8 depth sample-zero + stencil min resolve.
    cases.append(Case(
        label="8x MSAA D32S8 depth sample-zero + stencil min resolve",
        width=4, height=2, samples=8, sample_mask=0xFF,
        fragments=[],
        depth_format=DEPTH_D32,
        resolve_depth_mode=RESOLVE_SAMPLE_ZERO,
        resolve_stencil_mode=RESOLVE_MIN,
    ))

    return cases


def prefill(mem: bytearray, case: Case) -> None:
    cfg = case.config()
    stride = color_stride(case.color_format)
    samples = case.samples if case.samples >= 4 else 1
    for i in range(case.width * case.height):
        x, y = i % case.width, i // case.width
        for s in range(samples):
            j = i * samples + s
            if case.color_format == COLOR_RGBA16:
                value = rgba16((x * 1111) & 0xFFFF, (y * 2222) & 0xFFFF,
                               (j * 37) & 0xFFFF, (0x4000 + j) & 0xFFFF)
                struct.pack_into("<Q", mem, COLOR_BASE + j * 8, value)
            elif case.color_format == COLOR_RGB10A2:
                struct.pack_into("<I", mem, COLOR_BASE + j * 4,
                                 rgb10a2((j * 37) & 0x3FF, (j * 91) & 0x3FF,
                                         (j * 13) & 0x3FF, (j + 1) & 0x3))
            elif case.color_format == COLOR_SRGB8A8:
                struct.pack_into("<I", mem, COLOR_BASE + j * 4,
                                 rgba((j * 3) & 0xFF, (255 - j) & 0xFF,
                                      (j * 5) & 0xFF, (j * 7) & 0xFF))
            else:
                struct.pack_into("<I", mem, COLOR_BASE + j * 4,
                                 rgba((j * 3) & 0xFF, (255 - j) & 0xFF,
                                      (j * 5) & 0xFF, (j * 7) & 0xFF))
            if case.depth_format == DEPTH_D24S8:
                struct.pack_into("<I", mem, DEPTH_BASE + j * 4,
                                 (0x20 + (j & 0x3F)) << 24 |
                                 ((j * 7919) & 0xFFFFFF))
            else:
                struct.pack_into("<I", mem, DEPTH_BASE + j * 4,
                                 (j * 2654435761) & 0xFFFFFFFF)
            if case.depth_format == DEPTH_D32:
                mem[STENCIL_BASE + j] = (0x40 + j) & 0xFF
    if case.samples >= 4:
        for i, frag in enumerate(case.fragments):
            base = FRAG_BASE + i * 128
            mem[base:base + 128] = frag.msaa_record(case.samples)
    else:
        write_fragments(mem, FRAG_BASE, case.fragments)


def emit_words(mem: bytearray, addr: int, size: int) -> list[str]:
    lines = []
    for off in range(0, size, 4):
        word = struct.unpack_from("<I", mem, addr + off)[0]
        if word:
            lines.append(f"S {addr + off:#x} {word:#x}")
    return lines


def run_case(sim: str, case: Case, out_dir: str) -> bool:
    cfg = case.config()
    stride = color_stride(case.color_format)
    pixels = case.width * case.height
    mem = bytearray(MEM_BYTES)
    prefill(mem, case)

    samples = case.samples if case.samples >= 4 else 1
    color_bytes = pixels * stride * samples
    depth_bytes = pixels * 4 * samples
    stencil_bytes = (pixels * samples
                     if case.depth_format == DEPTH_D32 else 0)
    frag_stride = 128 if samples >= 4 else 64
    count_addr = FRAG_BASE + (len(case.fragments) + 1) * frag_stride
    color_path = os.path.join(out_dir, "color.bin")
    depth_path = os.path.join(out_dir, "depth.bin")
    stencil_path = os.path.join(out_dir, "stencil.bin")

    lines = emit_words(mem, FRAG_BASE, len(case.fragments) * frag_stride)
    lines += emit_words(mem, COLOR_BASE, color_bytes)
    lines += emit_words(mem, DEPTH_BASE, depth_bytes)
    if stencil_bytes:
        lines += emit_words(mem, STENCIL_BASE, stencil_bytes)
    lines.append(f"S {count_addr:#x} {len(case.fragments)}")
    lines.append(
        "O {frag:#x} {color:#x} {depth:#x} {count:#x} {w} {h} {de} {dw} {df} "
        "{bm} {wm} {cf} {zf} {se} {sf} {sr} {srm} {swm} {sfa} {szf} {szp} "
        "{sb} {cm} {c0} {c1} {cd} {cs} {samples} {mask} {rb} {re} "
        "0 0 0 0 4294967295 0 0 1 "
        "0 0 0 15 0 0 0 15 0 0 0 15 "
        "0 0 0 0 0 0 0 "
        "{dm} {sm} {db} {dbs}".format(
            frag=FRAG_BASE, color=COLOR_BASE, depth=DEPTH_BASE,
            count=count_addr, w=case.width, h=case.height,
            de=int(case.depth_enable), dw=int(case.depth_write),
            df=case.depth_func, bm=case.blend_mode, wm=case.write_mask,
            cf=case.color_format, zf=case.depth_format,
            se=int(case.stencil_enable), sf=case.stencil_func,
            sr=case.stencil_ref, srm=case.stencil_read_mask,
            swm=case.stencil_write_mask, sfa=case.stencil_sfail,
            szf=case.stencil_zfail, szp=case.stencil_zpass,
            sb=STENCIL_BASE, cm=case.clear_mask, c0=case.clear_color0,
            c1=case.clear_color1, cd=case.clear_depth, cs=case.clear_stencil,
            samples=case.samples, mask=case.sample_mask,
            rb=case.resolve_base, re=int(case.resolve_enable),
            dm=case.resolve_depth_mode, sm=case.resolve_stencil_mode,
            db=case.resolve_depth_base, dbs=case.resolve_stencil_base))
    lines.append(f"D {COLOR_BASE:#x} {color_bytes} {color_path}")
    lines.append(f"D {DEPTH_BASE:#x} {depth_bytes} {depth_path}")
    if stencil_bytes:
        lines.append(f"D {STENCIL_BASE:#x} {stencil_bytes} {stencil_path}")
    resolve_bytes = pixels * 4 if case.resolve_enable else 0
    if case.resolve_enable and case.color_format == COLOR_RGBA16:
        resolve_bytes = pixels * 8
    resolve_path = os.path.join(out_dir, "resolve.bin")
    if resolve_bytes:
        lines.append(f"D {case.resolve_base:#x} {resolve_bytes} {resolve_path}")
    depth_res_bytes = pixels * 4 if case.resolve_depth_mode else 0
    depth_res_path = os.path.join(out_dir, "depth_resolve.bin")
    if depth_res_bytes:
        lines.append(f"D {case.resolve_depth_base:#x} {depth_res_bytes} "
                     f"{depth_res_path}")
    stencil_res_bytes = pixels if case.resolve_stencil_mode else 0
    stencil_res_path = os.path.join(out_dir, "stencil_resolve.bin")
    if stencil_res_bytes:
        lines.append(f"D {case.resolve_stencil_base:#x} {stencil_res_bytes} "
                     f"{stencil_res_path}")
    # The harness exits non-zero unless STATUS.done is set, so finish with a
    # one-instruction EXIT kernel (the ROP has no completion status of its own).
    exit_word = 0x30C0000000000000  # AISA EXIT (see test_aisa.cpp)
    code_addr = 0x8000
    lines.append(f"S {code_addr:#x} {exit_word & 0xFFFFFFFF:#x}")
    lines.append(f"S {code_addr + 4:#x} {(exit_word >> 32) & 0xFFFFFFFF:#x}")
    lines.append(f"L {code_addr:#x} 1 1 0x1000 0")

    script = os.path.join(out_dir, "ropv2.sim")
    open(script, "w").write("\n".join(lines) + "\n")
    image = os.path.join(out_dir, "zero.img")
    if not os.path.exists(image):
        open(image, "wb").write(bytes(MEM_BYTES))
    proc = subprocess.run([sim, "--image", image, "--script", script],
                          cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-4000:])
        sys.stderr.write(proc.stderr[-4000:])
        print(f"[ropv2] {case.label}: simulator failed ({proc.returncode})")
        return False

    expected = bytearray(mem)
    result = run_rop(expected, cfg)
    ok = True
    actual = open(color_path, "rb").read()
    if actual != bytes(expected[COLOR_BASE:COLOR_BASE + color_bytes]):
        ok = False
        for off, (a, e) in enumerate(zip(actual, expected[COLOR_BASE:])):
            if a != e:
                print(f"[ropv2] {case.label}: colour diff @0x{off:04x} "
                      f"got 0x{a:02x} want 0x{e:02x}")
                break
    actual = open(depth_path, "rb").read()
    if actual != bytes(expected[DEPTH_BASE:DEPTH_BASE + depth_bytes]):
        ok = False
        for off, (a, e) in enumerate(zip(actual, expected[DEPTH_BASE:])):
            if a != e:
                print(f"[ropv2] {case.label}: depth diff @0x{off:04x} "
                      f"got 0x{a:02x} want 0x{e:02x}")
                break
    if stencil_bytes:
        actual = open(stencil_path, "rb").read()
        if actual != bytes(expected[STENCIL_BASE:STENCIL_BASE + stencil_bytes]):
            ok = False
            print(f"[ropv2] {case.label}: stencil diff")
    if resolve_bytes:
        actual = open(resolve_path, "rb").read()
        if actual != bytes(expected[case.resolve_base:
                                    case.resolve_base + resolve_bytes]):
            ok = False
            print(f"[ropv2] {case.label}: resolve diff")
    if depth_res_bytes:
        actual = open(depth_res_path, "rb").read()
        if actual != bytes(expected[case.resolve_depth_base:
                                    case.resolve_depth_base + depth_res_bytes]):
            ok = False
            print(f"[ropv2] {case.label}: depth resolve diff")
    if stencil_res_bytes:
        actual = open(stencil_res_path, "rb").read()
        if actual != bytes(expected[case.resolve_stencil_base:
                                    case.resolve_stencil_base + stencil_res_bytes]):
            ok = False
            print(f"[ropv2] {case.label}: stencil resolve diff")
    status = "PASS" if ok else "FAIL"
    print(f"[ropv2] {case.label}: {status} "
          f"(passed={result.passed} fault={result.fault} "
          f"cleared={result.cleared} lines={result.clear_lines})")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build", "obj_dir", "aurora_sim")))
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "rop_v2"))
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        print(f"[ropv2] simulator not found: {args.sim}")
        return 1
    os.makedirs(args.out, exist_ok=True)
    failures = 0
    cases = build_cases()
    for case in cases:
        os.makedirs(args.out, exist_ok=True)
        if not run_case(args.sim, case, args.out):
            failures += 1
    print(f"[ropv2] {len(cases) - failures}/{len(cases)} cases matched the model")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
