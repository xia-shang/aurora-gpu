#!/usr/bin/env python3
"""Build and run the standalone Verilator ROP testbench (G6.4 ROP v2).

The script:
  1. elaborates ``hw/src/main/scala/aurora/ROP.scala`` through
     ``aurora.ROPGen`` into ``hw/build/rop/rtl/ROP.sv``,
  2. compiles ``tests/rop/tb_rop.cpp`` against it with Verilator,
  3. generates a 128 KiB (2048-line) memory image plus the job list, drives
     the ROP, and
  4. compares every per-job memory dump, ``passed``, ``fault``, ``cleared``,
     ``clear_lines`` and the early-Z/Hi-Z counters against the independent
     model in ``tests/test_rop_model.py``.

Run from the repository root::

    python3 tests/rop/run_rop.py [--skip-rtl] [--skip-build] [--random N]
"""

from __future__ import annotations

import argparse
import os
import random
import re
import struct
import subprocess
import sys
from dataclasses import dataclass

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_rop_model import (  # noqa: E402
    BLEND_ADDITIVE,
    BLEND_DST_ALPHA,
    BLEND_MAX,
    BLEND_MIN,
    BLEND_NONE,
    BLEND_ONE_MINUS_SRC_ALPHA,
    BLEND_REVERSE_SUBTRACT,
    BLEND_SRC_ALPHA,
    BLEND_SUBTRACT,
    COLOR_RGB10A2,
    COLOR_RGBA8,
    COLOR_RGBA16,
    COLOR_RGBA32F,
    COLOR_SRGB8A8,
    COLOR_R8_UNORM,
    COLOR_R8G8_UNORM,
    COLOR_R5G6B5_UNORM,
    COLOR_A1R5G5B5_UNORM,
    COLOR_R8G8_UINT,
    COLOR_RGBA8_UINT,
    COLOR_A2B10G10R10_UINT,
    COLOR_R16_SFLOAT,
    COLOR_R16G16_SINT,
    COLOR_R16G16_SFLOAT,
    COLOR_R32_SFLOAT,
    COLOR_RGBA16_SFLOAT,
    COLOR_RGBA16_UINT,
    COLOR_R32G32_UINT,
    COLOR_RGBA32_UINT,
    pack_blend_ext,
    ext_src_mode,
    DEPTH_ALWAYS,
    DEPTH_D16,
    DEPTH_D24,
    DEPTH_D24S8,
    DEPTH_D32,
    DEPTH_S8,
    DEPTH_X8D24,
    DEPTH_EQUAL,
    DEPTH_GEQUAL,
    DEPTH_GREATER,
    DEPTH_LEQUAL,
    DEPTH_LESS,
    DEPTH_NEVER,
    DEPTH_NOTEQUAL,
    FAULT_OUT_OF_RANGE,
    RESOLVE_AVERAGE,
    RESOLVE_MAX,
    RESOLVE_MIN,
    RESOLVE_SAMPLE_ZERO,
    STENCIL_ALWAYS,
    STENCIL_DECR_WRAP,
    STENCIL_EQUAL,
    STENCIL_INCR_SAT,
    STENCIL_INCR_WRAP,
    STENCIL_INVERT,
    STENCIL_KEEP,
    STENCIL_LESS,
    STENCIL_REPLACE,
    STENCIL_ZERO,
    Fragment,
    RopConfig,
    rgba,
    rgba16,
    rgb10a2,
    run_rop,
    write_fragments,
)

MEM_BYTES = 2048 * 64  # 2048 cache lines
FRAG_BASE = 0x0000
COLOR_BASE = 0x4000
DEPTH_BASE = 0x10000
STENCIL_BASE = 0x14000
BUILD = os.path.join(ROOT, "hw", "build", "rop")
RTL_DIR = os.path.join(BUILD, "rtl")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "rop_sim")
IMAGE = os.path.join(BUILD, "rop_image.bin")
SCENARIO = os.path.join(BUILD, "rop_scenario.txt")
DUMP = os.path.join(BUILD, "rop_dump_{}.bin")


def depth_at(mem: bytearray, x: int, y: int, width: int = 16) -> int:
    word = struct.unpack_from("<I", mem, DEPTH_BASE + 4 * (y * width + x))[0]
    return word & 0xFFFFFF


@dataclass
class Job:
    label: str
    frag_base: int
    fragments: list[Fragment]
    width: int = 16
    height: int = 8
    depth_enable: bool = False
    depth_write: bool = False
    depth_func: int = DEPTH_LESS
    blend_mode: int = BLEND_NONE
    write_mask: int = 0xF
    color_base: int = COLOR_BASE
    depth_base: int = DEPTH_BASE
    frag_count: int = -1  # default: len(fragments)
    color_format: int = COLOR_RGBA8
    depth_format: int = DEPTH_D24
    stencil_enable: bool = False
    stencil_func: int = STENCIL_ALWAYS
    stencil_ref: int = 0
    stencil_read_mask: int = 0xFF
    stencil_write_mask: int = 0xFF
    stencil_sfail: int = STENCIL_KEEP
    stencil_zfail: int = STENCIL_KEEP
    stencil_zpass: int = STENCIL_KEEP
    stencil_base: int = STENCIL_BASE
    clear_mask: int = 0
    clear_color0: int = 0
    clear_color1: int = 0
    clear_color0_hi: int = 0
    clear_color1_hi: int = 0
    clear_depth: int = 0
    clear_stencil: int = 0
    early_z: bool = False
    count_out: int = 0
    depth_bounds_enable: bool = False
    depth_bounds_min: int = 0
    depth_bounds_max: int = 0xFFFFFFFF
    depth_bias: int = 0
    hiz_enable: bool = False
    query_addr: int = 0
    samples: int = 1
    sample_mask: int = 0xFF
    resolve_base: int = 0
    resolve_enable: bool = False
    resolve_depth_mode: int = 0
    resolve_stencil_mode: int = 0
    resolve_depth_base: int = 0
    resolve_stencil_base: int = 0
    alpha_to_coverage: bool = False
    alpha_to_one: bool = False
    wide_mode: int = 0
    blend_ext: tuple = (0, 0, 0, 0)
    blend_const0: int = 0
    blend_const1: int = 0
    color_count: int = 1
    color_base1: int = 0
    color_base2: int = 0
    color_base3: int = 0
    color_format1: int = 0
    color_format2: int = 0
    color_format3: int = 0
    blend_mode1: int = 0
    blend_mode2: int = 0
    blend_mode3: int = 0
    write_mask1: int = 0xF
    write_mask2: int = 0xF
    write_mask3: int = 0xF
    resolve_base1: int = 0
    resolve_base2: int = 0
    resolve_base3: int = 0

    def config(self) -> RopConfig:
        count = len(self.fragments) if self.frag_count < 0 else self.frag_count
        return RopConfig(
            frag_base=self.frag_base,
            color_base=self.color_base,
            depth_base=self.depth_base,
            frag_count=count,
            width=self.width,
            height=self.height,
            depth_enable=self.depth_enable,
            depth_write=self.depth_write,
            depth_func=self.depth_func,
            blend_mode=self.blend_mode,
            write_mask=self.write_mask,
            color_format=self.color_format,
            depth_format=self.depth_format,
            stencil_enable=self.stencil_enable,
            stencil_func=self.stencil_func,
            stencil_ref=self.stencil_ref,
            stencil_read_mask=self.stencil_read_mask,
            stencil_write_mask=self.stencil_write_mask,
            stencil_sfail=self.stencil_sfail,
            stencil_zfail=self.stencil_zfail,
            stencil_zpass=self.stencil_zpass,
            stencil_base=self.stencil_base,
            clear_mask=self.clear_mask,
            clear_color0=self.clear_color0,
            clear_color1=self.clear_color1,
            clear_color0_hi=getattr(self, "clear_color0_hi", 0),
            clear_color1_hi=getattr(self, "clear_color1_hi", 0),
            clear_depth=self.clear_depth,
            clear_stencil=self.clear_stencil,
            early_z=self.early_z,
            count_out=self.count_out,
            depth_bounds_enable=self.depth_bounds_enable,
            depth_bounds_min=self.depth_bounds_min,
            depth_bounds_max=self.depth_bounds_max,
            depth_bias=self.depth_bias,
            hiz_enable=self.hiz_enable,
            query_addr=self.query_addr,
            samples=self.samples,
            sample_mask=self.sample_mask,
            resolve_base=self.resolve_base,
            resolve_enable=self.resolve_enable,
            resolve_depth_mode=self.resolve_depth_mode,
            resolve_stencil_mode=self.resolve_stencil_mode,
            resolve_depth_base=self.resolve_depth_base,
            resolve_stencil_base=self.resolve_stencil_base,
            alpha_to_coverage=self.alpha_to_coverage,
            alpha_to_one=self.alpha_to_one,
            wide_mode=self.wide_mode,
            blend_ext=self.blend_ext,
            blend_const0=self.blend_const0,
            blend_const1=self.blend_const1,
            color_count=self.color_count,
            color_base1=self.color_base1,
            color_base2=self.color_base2,
            color_base3=self.color_base3,
            color_format1=self.color_format1,
            color_format2=self.color_format2,
            color_format3=self.color_format3,
            blend_mode1=self.blend_mode1,
            blend_mode2=self.blend_mode2,
            blend_mode3=self.blend_mode3,
            write_mask1=self.write_mask1,
            write_mask2=self.write_mask2,
            write_mask3=self.write_mask3,
            resolve_base1=self.resolve_base1,
            resolve_base2=self.resolve_base2,
            resolve_base3=self.resolve_base3,
        )


def initial_memory() -> bytearray:
    """128 KiB of deterministic pattern data (all 2048 lines are live)."""
    rng = random.Random(0xA0B0C0)
    words = [rng.getrandbits(32) for _ in range(MEM_BYTES // 4)]
    mem = bytearray(struct.pack("<{}I".format(len(words)), *words))
    # Make the depth buffer a recognisable pattern with varying unused top
    # bytes, which D24 must preserve on depth writes.
    for i in range((0x4000) // 4):
        word = ((0xA0 + (i & 0x0F)) << 24) | ((i * 7919 + 12345) & 0xFFFFFF)
        struct.pack_into("<I", mem, DEPTH_BASE + 4 * i, word)
    return mem


def build_jobs(mem: bytearray) -> list[Job]:
    jobs: list[Job] = []
    base = FRAG_BASE

    # 0: depth disabled, no blend, all four edge pixels of a 16x8 viewport.
    jobs.append(Job(
        label="no-depth edge pixels",
        frag_base=base,
        fragments=[
            Fragment(0, 0, color=rgba(0x10, 0x11, 0x12), vertex_color=rgba(1, 1, 1)),
            Fragment(15, 0, color=rgba(0x20, 0x21, 0x22, 0x80)),
            Fragment(0, 7, color=rgba(0x30, 0x31, 0x32, 0x40)),
            Fragment(15, 7, color=rgba(0x40, 0x41, 0x42, 0xFF)),
        ],
        blend_mode=BLEND_NONE,
        write_mask=0xF,
    ))
    base += 0x100

    # 1: LESS + src-alpha, depth write, three pixels on the same 64-byte line.
    less_frags = []
    for x, y in ((1, 0), (3, 0), (7, 0), (15, 0)):
        dst = depth_at(mem, x, y)
        src_depth = (dst + 1) & 0xFFFFFF if x % 2 == 0 else (dst - 1) & 0xFFFFFF
        less_frags.append(Fragment(x, y, depth=src_depth,
                                   color=rgba(0x80 + x, 0x40, 0x20, 0xC0)))
    jobs.append(Job(
        label="LESS + src-alpha + depth write",
        frag_base=base,
        fragments=less_frags,
        depth_enable=True,
        depth_write=True,
        depth_func=DEPTH_LESS,
        blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF,
    ))
    base += 0x100

    # 2: LEQUAL + additive, no depth write, mask drops alpha. Row 1 is still
    # untouched by job 1, so equal/greater/less can be chosen from the image.
    lequal_frags = []
    for x, delta in ((2, 0), (6, 1), (14, -1)):
        dst = depth_at(mem, x, 1)
        src_depth = (dst + delta) & 0xFFFFFF
        lequal_frags.append(Fragment(x, 1, depth=src_depth,
                                     color=rgba(0x01, 0x02, 0x03, 0x04)))
    jobs.append(Job(
        label="LEQUAL + additive + mask 0x7",
        frag_base=base,
        fragments=lequal_frags,
        depth_enable=True,
        depth_write=False,
        depth_func=DEPTH_LEQUAL,
        blend_mode=BLEND_ADDITIVE,
        write_mask=0x7,
    ))
    base += 0x100

    # 3: ALWAYS + src-alpha on a non-square, non-power-of-two viewport.
    jobs.append(Job(
        label="ALWAYS non-square viewport",
        frag_base=base,
        fragments=[
            Fragment(0, 0, depth=0x010203, color=rgba(0xF0, 0xE0, 0xD0, 0x90)),
            Fragment(9, 6, depth=0x040506, color=rgba(0x0F, 0x1E, 0x2D, 0x30)),
            Fragment(3, 4, depth=0x070809, color=rgba(0xAA, 0xBB, 0xCC, 0x70)),
        ],
        width=10,
        height=7,
        depth_enable=True,
        depth_write=True,
        depth_func=DEPTH_ALWAYS,
        blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF,
    ))
    base += 0x100

    # 4: NEVER: nothing may change.
    jobs.append(Job(
        label="NEVER discards",
        frag_base=base,
        fragments=[
            Fragment(4, 2, depth=0, color=rgba(1, 2, 3, 4)),
            Fragment(5, 2, depth=0xFFFFFF, color=rgba(5, 6, 7, 8)),
        ],
        depth_enable=True,
        depth_write=True,
        depth_func=DEPTH_NEVER,
        blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF,
    ))
    base += 0x100

    # 5: out-of-range fragment aborts after the earlier fragment is applied.
    jobs.append(Job(
        label="out-of-range fragment",
        frag_base=base,
        fragments=[
            Fragment(1, 2, color=rgba(0xDE, 0xAD, 0xBE, 0xEF)),
            Fragment(16, 2, color=rgba(0x11, 0x22, 0x33, 0x44)),
            Fragment(3, 2, color=rgba(0x55, 0x66, 0x77, 0x88)),
        ],
        blend_mode=BLEND_NONE,
        write_mask=0xF,
    ))
    base += 0x100

    # 6: zero fragments completes cleanly.
    jobs.append(Job(
        label="zero fragments",
        frag_base=base,
        fragments=[],
        frag_count=0,
        depth_enable=True,
        depth_write=True,
    ))
    base += 0x100

    # 7: bad config (zero width) faults without touching memory.
    jobs.append(Job(
        label="bad config",
        frag_base=base,
        fragments=[Fragment(0, 0, color=rgba(1, 2, 3, 4))],
        width=0,
        height=8,
        depth_enable=True,
        depth_write=True,
    ))
    base += 0x100

    # 8: a fragment buffer that is not 64-byte aligned is bad config.
    jobs.append(Job(
        label="misaligned fragBase",
        frag_base=base + 1,
        fragments=[Fragment(0, 0, color=rgba(0xCA, 0xFE, 0xBA, 0xBE))],
        depth_enable=True,
        depth_write=True,
    ))
    base += 0x100

    # 9: pixel buffers that are 4-byte but not 64-byte aligned, to exercise the
    # line-offset/word-index path while preserving neighbouring pixels.
    jobs.append(Job(
        label="line-offset color/depth bases",
        frag_base=base,
        fragments=[
            Fragment(2, 3, depth=0x222222, color=rgba(0x77, 0x66, 0x55, 0x44)),
            Fragment(5, 6, depth=0x333333, color=rgba(0x11, 0x22, 0x33, 0x88)),
        ],
        depth_enable=True,
        depth_write=True,
        depth_func=DEPTH_ALWAYS,
        blend_mode=BLEND_NONE,
        write_mask=0xF,
        color_base=COLOR_BASE + 4,
        depth_base=DEPTH_BASE + 8,
    ))
    base += 0x100

    # 10..15: the six G6.4 blend modes on RGBA8, two fragments each so the
    # result depends on both source and destination.
    blend_cases = [
        ("min", BLEND_MIN, 0x7),
        ("max", BLEND_MAX, 0x7),
        ("subtract", BLEND_SUBTRACT, 0xF),
        ("reverse-subtract", BLEND_REVERSE_SUBTRACT, 0xF),
        ("dst-alpha", BLEND_DST_ALPHA, 0xF),
        ("one-minus-src-alpha", BLEND_ONE_MINUS_SRC_ALPHA, 0xF),
    ]
    for label, mode, mask in blend_cases:
        jobs.append(Job(
            label=f"blend {label}",
            frag_base=base,
            fragments=[
                Fragment(0, 0, color=rgba(200, 30, 90, 0xC0)),
                Fragment(1, 0, color=rgba(17, 240, 130, 0x40)),
                Fragment(5, 3, color=rgba(1, 2, 3, 4)),
            ],
            blend_mode=mode,
            write_mask=mask,
        ))
        base += 0x100

    # 16: RGB10A2 source-alpha and a per-field write mask.
    jobs.append(Job(
        label="RGB10A2 src-alpha",
        frag_base=base,
        fragments=[
            Fragment(0, 0, color=rgb10a2(1000, 500, 20, 2)),
            Fragment(1, 0, color=rgb10a2(1, 1023, 513, 1)),
        ],
        color_format=COLOR_RGB10A2,
        blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF,
    ))
    base += 0x100
    jobs.append(Job(
        label="RGB10A2 additive mask 0xa",
        frag_base=base,
        fragments=[
            Fragment(2, 1, color=rgb10a2(600, 400, 300, 3)),
            Fragment(3, 1, color=rgb10a2(500, 900, 10, 1)),
        ],
        color_format=COLOR_RGB10A2,
        blend_mode=BLEND_ADDITIVE,
        write_mask=0xA,
    ))
    base += 0x100

    # 17: sRGB copy of every 8-bit code (16x16 = 256 pixels).
    srgb_frags = []
    for y in range(16):
        for x in range(16):
            v = y * 16 + x
            srgb_frags.append(Fragment(x, y, color=rgba(v, 255 - v, v ^ 0x5A, 0xFF)))
    # 256 records fill 0x0000..0x4000 exactly, just below COLOR_BASE, so the
    # colour writes cannot clobber fragment records that are still to come.
    jobs.append(Job(
        label="sRGB encode all codes",
        frag_base=0x0000,
        fragments=srgb_frags,
        width=16,
        height=16,
        color_format=COLOR_SRGB8A8,
        blend_mode=BLEND_NONE,
        write_mask=0xF,
    ))
    base += 0x200

    # 18: sRGB source-alpha over patterned destinations.
    jobs.append(Job(
        label="sRGB src-alpha",
        frag_base=base,
        fragments=[
            Fragment(0, 0, color=rgba(0x10, 0x20, 0x30, 0x80)),
            Fragment(1, 0, color=rgba(0xF0, 0xE0, 0xD0, 0x01)),
            Fragment(2, 0, color=rgba(0x40, 0x80, 0xC0, 0xFF)),
        ],
        color_format=COLOR_SRGB8A8,
        blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF,
    ))
    base += 0x100

    # 19/20: RGBA16 64-bit source/destination, src-alpha and reverse-subtract
    # with a byte-pair write mask.
    jobs.append(Job(
        label="RGBA16 src-alpha",
        frag_base=base,
        fragments=[
            Fragment(0, 0, color64=rgba16(0x8000, 0x4000, 0x2000, 0xFFFF)),
            Fragment(1, 0, color64=rgba16(0x1234, 0x5678, 0x9ABC, 0x8000)),
        ],
        color_format=COLOR_RGBA16,
        blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF,
        color_base=COLOR_BASE,
    ))
    base += 0x100
    jobs.append(Job(
        label="RGBA16 reverse-subtract mask 0x5",
        frag_base=base,
        fragments=[
            Fragment(2, 1, color64=rgba16(0x9000, 0x1000, 0x7000, 0x3000)),
            Fragment(3, 1, color64=rgba16(0x0500, 0xAA00, 0x0100, 0xFF00)),
        ],
        color_format=COLOR_RGBA16,
        blend_mode=BLEND_REVERSE_SUBTRACT,
        write_mask=0x5,
        color_base=COLOR_BASE,
    ))
    base += 0x100

    # 21: D24S8 stencil test/ops with depth always pass: stencil equal 0x3,
    # increment on pass, and a second fragment that fails (stays KEEP).
    jobs.append(Job(
        label="D24S8 stencil equal/incr",
        frag_base=base,
        fragments=[
            Fragment(0, 0, depth=0x111111, color=rgba(0x10, 0x20, 0x30, 0xFF)),
            Fragment(1, 0, depth=0x222222, color=rgba(0x40, 0x50, 0x60, 0xFF)),
            Fragment(2, 0, depth=0x333333, color=rgba(0x70, 0x80, 0x90, 0xFF)),
        ],
        depth_format=DEPTH_D24S8,
        depth_enable=True,
        depth_write=True,
        depth_func=DEPTH_ALWAYS,
        stencil_enable=True,
        stencil_func=STENCIL_EQUAL,
        stencil_ref=0x3,
        stencil_zpass=STENCIL_INCR_SAT,
        stencil_zfail=STENCIL_DECR_WRAP,
        stencil_sfail=STENCIL_REPLACE,
        write_mask=0xF,
    ))
    base += 0x100

    # 22: D24S8 depth-less stencil replace with a write mask.
    jobs.append(Job(
        label="D24S8 stencil replace write mask",
        frag_base=base,
        fragments=[
            Fragment(4, 2, color=rgba(0xAA, 0xBB, 0xCC, 0xDD)),
            Fragment(5, 2, color=rgba(0x11, 0x22, 0x33, 0x44)),
        ],
        depth_format=DEPTH_D24S8,
        stencil_enable=True,
        stencil_func=STENCIL_ALWAYS,
        stencil_ref=0x5A,
        stencil_zpass=STENCIL_REPLACE,
        stencil_write_mask=0x0F,
        blend_mode=BLEND_NONE,
    ))
    base += 0x100

    # 23: D32 with the separate u8 stencil buffer and a GREATER depth test.
    jobs.append(Job(
        label="D32 separate stencil + GREATER",
        frag_base=base,
        fragments=[
            Fragment(0, 0, depth=0x90000000, color=rgba(1, 2, 3, 4)),
            Fragment(1, 0, depth=0x10000000, color=rgba(5, 6, 7, 8)),
            Fragment(2, 1, depth=0xFFFFFFFF, color=rgba(9, 10, 11, 12)),
        ],
        depth_format=DEPTH_D32,
        depth_enable=True,
        depth_write=True,
        depth_func=DEPTH_GREATER,
        stencil_enable=True,
        stencil_func=STENCIL_ALWAYS,
        stencil_ref=0x77,
        stencil_zpass=STENCIL_REPLACE,
        stencil_zfail=STENCIL_INCR_SAT,
        stencil_base=STENCIL_BASE,
    ))
    base += 0x100

    # 24: fast clear of colour + depth + stencil (D32) over a rectangle that
    # is not a multiple of a 64-byte line.
    jobs.append(Job(
        label="fast clear RGBA8+D32+stencil",
        frag_base=base,
        fragments=[],
        width=40,
        height=30,
        depth_format=DEPTH_D32,
        stencil_enable=True,
        stencil_base=STENCIL_BASE,
        clear_mask=0x7,
        clear_color0=0x44332211,
        clear_depth=0xDEADBEEF,
        clear_stencil=0x5A,
    ))
    base += 0x100

    # 25: D24S8 depth-only clear must preserve the stencil byte.
    jobs.append(Job(
        label="fast clear D24S8 depth only",
        frag_base=base,
        fragments=[],
        width=19,
        height=11,
        depth_format=DEPTH_D24S8,
        clear_mask=0x2,
        clear_depth=0x00ABCDEF,
    ))
    base += 0x100

    # 26: RGBA16 colour clear (two words per pixel).
    jobs.append(Job(
        label="fast clear RGBA16 colour",
        frag_base=base,
        fragments=[],
        width=23,
        height=13,
        color_format=COLOR_RGBA16,
        clear_mask=0x1,
        clear_color0=0x00010002,
        clear_color1=0x00030004,
    ))
    base += 0x100

    # 27: RGB10A2 clear.
    jobs.append(Job(
        label="fast clear RGB10A2 colour",
        frag_base=base,
        fragments=[],
        width=17,
        height=9,
        color_format=COLOR_RGB10A2,
        clear_mask=0x1,
        clear_color0=rgb10a2(0x3FF, 0x155, 0x2AA, 2),
    ))
    base += 0x100

    # 28: stencil with the D24 format is an unsupported configuration.
    jobs.append(Job(
        label="stencil requires D24S8/D32",
        frag_base=base,
        fragments=[Fragment(0, 0, color=rgba(1, 2, 3, 4))],
        depth_format=DEPTH_D24,
        stencil_enable=True,
    ))
    base += 0x100

    # 29: fast clear with 4-byte (colour) and 8-byte (depth) line offsets, so
    # the first line write is partially strobed.
    jobs.append(Job(
        label="fast clear line-offset bases",
        frag_base=base,
        fragments=[],
        width=13,
        height=9,
        depth_format=DEPTH_D24S8,
        clear_mask=0x3,
        clear_color0=0x99AABBCC,
        clear_depth=0x00123456,
        color_base=COLOR_BASE + 4,
        depth_base=DEPTH_BASE + 8,
    ))
    base += 0x100

    # 30: RGBA16 requires an 8-byte colour base.
    jobs.append(Job(
        label="RGBA16 misaligned colour base",
        frag_base=base,
        fragments=[Fragment(0, 0, color64=rgba16(1, 2, 3, 4))],
        color_format=COLOR_RGBA16,
        color_base=COLOR_BASE + 4,
    ))
    base += 0x100

    # 31: D32 stencil read/write masks with INVERT, depth disabled.
    jobs.append(Job(
        label="D32 stencil masks + invert",
        frag_base=base,
        fragments=[
            Fragment(0, 0, color=rgba(0x21, 0x22, 0x23, 0x24)),
            Fragment(1, 0, color=rgba(0x31, 0x32, 0x33, 0x34)),
        ],
        depth_format=DEPTH_D32,
        stencil_enable=True,
        stencil_func=STENCIL_EQUAL,
        stencil_ref=0xA5,
        stencil_read_mask=0xF0,
        stencil_write_mask=0x3C,
        stencil_zpass=STENCIL_INVERT,
        stencil_sfail=STENCIL_REPLACE,
        stencil_base=STENCIL_BASE,
    ))
    base += 0x100

    # 32: RGB10A2 min blend with a per-field mask.
    jobs.append(Job(
        label="RGB10A2 min mask 0x6",
        frag_base=base,
        fragments=[
            Fragment(0, 0, color=rgb10a2(0x001, 0x3FE, 0x200, 1)),
            Fragment(1, 0, color=rgb10a2(0x3FF, 0x010, 0x100, 2)),
        ],
        color_format=COLOR_RGB10A2,
        blend_mode=BLEND_MIN,
        write_mask=0x6,
    ))
    base += 0x100

    # 33..35: G6.3 early-Z. A normal ALWAYS job seeds depth=100 on row 1,
    # then a depth-test-only pass (LESS) rejects two of four fragments and
    # compacts the survivors into the same stream. The final normal ROP job
    # consumes the compacted stream, so the colour/depth dump must match the
    # direct pass byte for byte.
    jobs.append(Job(
        label="early-Z seed depth",
        frag_base=base,
        fragments=[Fragment(x, 1, depth=100, color=rgba(x, 0, 0, 0xFF))
                   for x in range(4)],
        depth_enable=True, depth_write=True, depth_func=DEPTH_ALWAYS,
        write_mask=0,
    ))
    base += 0x100
    ez_frags = [
        Fragment(0, 1, depth=10, color=rgba(0x11, 0, 0, 0xFF)),
        Fragment(1, 1, depth=200, color=rgba(0x22, 0, 0, 0x80)),
        Fragment(2, 1, depth=40, color=rgba(0x33, 0, 0, 0xFF)),
        Fragment(3, 1, depth=101, color=rgba(0x44, 0, 0, 0x80)),
    ]
    jobs.append(Job(
        label="early-Z rejects + compacts",
        frag_base=base,
        fragments=ez_frags,
        depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
        early_z=True, count_out=base + 0x800,
    ))
    jobs.append(Job(
        label="late-Z over early-Z survivors",
        frag_base=base,
        fragments=[],
        frag_count=2,
        depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        blend_mode=BLEND_SRC_ALPHA, write_mask=0xF,
    ))
    base += 0x100

    # 37..41: G6.3b Hi-Z, depth bounds and constant bias. Each job clears a
    # small 8x8 depth tile so its bounds are deterministic, then exercises one
    # feature. The four fragments share the single 8x8 tile.
    hiz_depth = 50
    jobs.append(Job(
        label="Hi-Z seed fully-occluded tile",
        frag_base=base, fragments=[], frag_count=0, width=8, height=8,
        clear_mask=2, clear_depth=hiz_depth,
    ))
    base += 0x100
    jobs.append(Job(
        label="Hi-Z rejects a fully occluded tile",
        frag_base=base,
        fragments=[Fragment(x, 0, depth=80, color=rgba(x, 0, 0, 0xFF))
                   for x in range(4)],
        width=8, height=8, depth_enable=True, depth_write=False,
        depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
        count_out=base + 0x800,
    ))
    base += 0x100
    jobs.append(Job(
        label="Hi-Z seed partially-visible tile",
        frag_base=base, fragments=[], frag_count=0, width=8, height=8,
        clear_mask=2, clear_depth=100,
    ))
    base += 0x100
    jobs.append(Job(
        label="Hi-Z keeps visible fragments in an uncertain tile",
        frag_base=base,
        fragments=[Fragment(0, 0, depth=50, color=rgba(1, 0, 0, 0xFF)),
                   Fragment(1, 0, depth=50, color=rgba(2, 0, 0, 0xFF)),
                   Fragment(2, 0, depth=150, color=rgba(3, 0, 0, 0xFF)),
                   Fragment(3, 0, depth=150, color=rgba(4, 0, 0, 0xFF))],
        width=8, height=8, depth_enable=True, depth_write=False,
        depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
        count_out=base + 0x800,
    ))
    base += 0x100

    # Depth bounds are inclusive and apply in the late ROP and early-Z. ALWAYS
    # isolates the bounds test: only the endpoint value survives.
    jobs.append(Job(
        label="depth bounds inclusive late-Z",
        frag_base=base,
        fragments=[Fragment(0, 0, depth=100, color=rgba(1, 1, 1, 0xFF)),
                   Fragment(1, 0, depth=101, color=rgba(2, 2, 2, 0xFF))],
        width=8, height=8, depth_enable=True, depth_write=False,
        depth_func=DEPTH_ALWAYS, depth_bounds_enable=True,
        depth_bounds_min=100, depth_bounds_max=100,
    ))
    base += 0x100
    jobs.append(Job(
        label="depth bounds early-Z two-sided",
        frag_base=base,
        fragments=[Fragment(x, 1, depth=d, color=rgba(x, 0, 0, 0xFF))
                   for x, d in enumerate((50, 100, 150, 151))],
        width=8, height=8, depth_enable=True, depth_write=False,
        depth_func=DEPTH_LESS, early_z=True,
        depth_bounds_enable=True, depth_bounds_min=100,
        depth_bounds_max=150, count_out=base + 0x800,
    ))
    base += 0x100

    # Constant bias is an integer depth offset applied once before the test and
    # the late write: 105 - 5 = 100 must be stored (and pass LESS vs 100? no,
    # ALWAYS is used so the stored value is the evidence).
    jobs.append(Job(
        label="constant bias applied once before depth write",
        frag_base=base,
        fragments=[Fragment(0, 0, depth=105, color=rgba(9, 9, 9, 0xFF))],
        width=8, height=8, depth_enable=True, depth_write=True,
        depth_func=DEPTH_ALWAYS, depth_bias=-5,
    ))
    base += 0x100
    jobs.append(Job(
        label="negative bias saturates at zero",
        frag_base=base,
        fragments=[Fragment(0, 0, depth=0, color=rgba(7, 7, 7, 0xFF))],
        width=8, height=8, depth_enable=True, depth_write=True,
        depth_func=DEPTH_ALWAYS, depth_bias=-10,
    ))
    base += 0x100

    # G6.9b occlusion-query accumulation: the ROP adds passed-fragment counts
    # to a u64 counter in device memory, including across the 32-bit carry.
    # Offset +8 within the line exercises the 8-byte strobe at a non-zero byte
    # lane while still crossing the 32-bit carry boundary.
    query_addr = 0x1F008
    struct.pack_into("<Q", mem, query_addr, 0x00000001FFFFFFFE)
    jobs.append(Job(
        label="occlusion query all-pass carry",
        frag_base=base,
        fragments=[Fragment(x, 0, color=rgba(x, 0, 0, 0xFF))
                   for x in range(4)],
        width=8, height=8, query_addr=query_addr,
    ))
    base += 0x100
    jobs.append(Job(
        label="occlusion query depth-fail adds zero",
        frag_base=base,
        fragments=[Fragment(0, 0, depth=50, color=rgba(1, 0, 0, 0xFF))],
        width=8, height=8, depth_enable=True, depth_func=DEPTH_ALWAYS,
        depth_bounds_enable=True, depth_bounds_min=100,
        depth_bounds_max=100, query_addr=query_addr,
    ))
    base += 0x100

    # G6.5b MSAA stencil + fast clear jobs. All are single-target (the model
    # mirrors the ROP's bounded per-sample contract) and fit their 0x100
    # fragment slots (one 128-byte record).
    jobs.append(Job(
        label="4x D24S8 stencil clear (colour+depth+stencil)",
        frag_base=base, fragments=[], width=5, height=3, samples=4,
        sample_mask=0xF, depth_format=DEPTH_D24S8, clear_mask=0x7,
        clear_color0=0x44332211, clear_depth=0x123456,
        clear_stencil=0x5A,
    ))
    base += 0x100
    jobs.append(Job(
        label="4x D24S8 seed depth+stencil",
        frag_base=base, fragments=[], width=4, height=2, samples=4,
        sample_mask=0xF, depth_format=DEPTH_D24S8, clear_mask=0x6,
        clear_depth=0xFFFFFF, clear_stencil=0x01,
    ))
    base += 0x100
    jobs.append(Job(
        label="4x D24S8 per-sample stencil ops and depth interaction",
        frag_base=base,
        fragments=[Fragment(1, 0, color=rgba(0x11, 0x22, 0x33, 0xFF),
                            coverage=0xF,
                            sample_depths=(0x100000, 0x200000, 0x300000,
                                           0xFFFFFF))],
        width=4, height=2, samples=4, sample_mask=0xF,
        depth_format=DEPTH_D24S8, depth_enable=True, depth_write=True,
        depth_func=DEPTH_LESS, stencil_enable=True,
        stencil_func=STENCIL_EQUAL, stencil_ref=1,
        stencil_read_mask=0x0F, stencil_write_mask=0x0F,
        stencil_zpass=STENCIL_INCR_SAT, stencil_sfail=STENCIL_ZERO,
        stencil_zfail=STENCIL_INCR_WRAP, write_mask=0xF,
    ))
    base += 0x100
    jobs.append(Job(
        label="8x D24S8 fast clear colour+depth+stencil",
        frag_base=base, fragments=[], width=5, height=3, samples=8,
        sample_mask=0xFF, depth_format=DEPTH_D24S8, clear_mask=0x7,
        clear_color0=0x01020304, clear_depth=0x0000ABCD,
        clear_stencil=0xC3,
    ))
    base += 0x100
    jobs.append(Job(
        label="8x D32S8 separate stencil fast clear",
        frag_base=base, fragments=[], width=5, height=3, samples=8,
        sample_mask=0xFF, depth_format=DEPTH_D32, clear_mask=0x7,
        clear_color0=0x11223344, clear_depth=0xDEADBEEF,
        clear_stencil=0x77,
    ))
    base += 0x100
    jobs.append(Job(
        label="4x D32S8 separate per-sample stencil",
        frag_base=base,
        fragments=[Fragment(2, 1, color=rgba(1, 2, 3, 4), coverage=0xF,
                            sample_depths=(0x100, 0x200, 0x300, 0x400))],
        width=4, height=2, samples=4, sample_mask=0xF,
        depth_format=DEPTH_D32, depth_enable=False, depth_write=False,
        depth_func=DEPTH_ALWAYS, stencil_enable=True,
        stencil_func=STENCIL_ALWAYS, stencil_ref=0xA5,
        stencil_zpass=STENCIL_REPLACE, stencil_write_mask=0xF0,
        write_mask=0x7,
    ))
    base += 0x100
    jobs.append(Job(
        label="4x RGBA8 partial coverage colour + resolve",
        frag_base=base,
        fragments=[Fragment(1, 0, color=rgba(0x80, 0x40, 0x20, 0xC0),
                            coverage=0x5,
                            sample_depths=(0x10, 0x20, 0x30, 0x40))],
        width=4, height=2, samples=4, sample_mask=0xF,
        depth_format=DEPTH_D24, depth_enable=False, depth_write=False,
        depth_func=DEPTH_ALWAYS, blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF, resolve_base=0x13000, resolve_enable=True,
    ))
    base += 0x100
    jobs.append(Job(
        label="4x RGB10A2 additive mask + exact resolve",
        frag_base=base,
        fragments=[Fragment(1, 0, color=rgb10a2(700, 200, 900, 2),
                            coverage=0xF,
                            sample_depths=(0x100, 0x200, 0x300, 0x400))],
        width=4, height=2, samples=4, sample_mask=0xF,
        color_format=COLOR_RGB10A2, depth_format=DEPTH_D24,
        depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        blend_mode=BLEND_ADDITIVE, write_mask=0xB,
        resolve_base=0x18000, resolve_enable=True,
    ))
    base += 0x100
    jobs.append(Job(
        label="8x sRGB8 additive mask + exact resolve",
        frag_base=base,
        fragments=[Fragment(0, 0, color=rgba(10, 200, 90, 255),
                            coverage=0xFF,
                            sample_depths=(0x100, 0x110, 0x120, 0x130,
                                           0x140, 0x150, 0x160, 0x170))],
        width=4, height=2, samples=8, sample_mask=0xFF,
        color_format=COLOR_SRGB8A8, depth_format=DEPTH_D24,
        depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        blend_mode=BLEND_ADDITIVE, write_mask=0x7,
        resolve_base=0x18000, resolve_enable=True,
    ))
    base += 0x100
    jobs.append(Job(
        label="4x RGBA16 src-alpha mask + exact resolve",
        frag_base=base,
        fragments=[Fragment(3, 1, color64=rgba16(0x8000, 0x4000, 0x2000,
                                                 0xC000),
                            coverage=0xF,
                            sample_depths=(0x100, 0x200, 0x300, 0x400))],
        width=4, height=2, samples=4, sample_mask=0xF,
        color_format=COLOR_RGBA16, depth_format=DEPTH_D24,
        depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        blend_mode=BLEND_SRC_ALPHA, write_mask=0x9,
        resolve_base=0x18000, resolve_enable=True,
    ))
    base += 0x100
    jobs.append(Job(
        label="4x D24S8 depth seed per sample",
        frag_base=base,
        fragments=[
            Fragment(0, 0, color=rgba(1, 0, 0, 0xFF), coverage=1,
                     sample_depths=(0x100000, 0, 0, 0)),
            Fragment(0, 0, color=rgba(2, 0, 0, 0xFF), coverage=2,
                     sample_depths=(0, 0x200000, 0, 0)),
            Fragment(0, 0, color=rgba(3, 0, 0, 0xFF), coverage=4,
                     sample_depths=(0, 0, 0x300000, 0)),
            Fragment(0, 0, color=rgba(4, 0, 0, 0xFF), coverage=8,
                     sample_depths=(0, 0, 0, 0x4FFFFF)),
        ],
        width=4, height=2, samples=4, sample_mask=0xF,
        depth_format=DEPTH_D24S8, depth_enable=True, depth_write=True,
        depth_func=DEPTH_ALWAYS, write_mask=0xF,
    ))
    base += 0x100
    jobs.append(Job(
        label="4x D24S8 depth average + stencil max resolve",
        frag_base=base, fragments=[], width=4, height=2, samples=4,
        sample_mask=0xF, depth_format=DEPTH_D24S8,
        resolve_depth_mode=RESOLVE_AVERAGE,
        resolve_stencil_mode=RESOLVE_MAX,
        resolve_depth_base=0x19000, resolve_stencil_base=0x1A000,
    ))
    base += 0x100
    jobs.append(Job(
        label="8x D32S8 depth sample-zero + stencil min resolve",
        frag_base=base, fragments=[], width=4, height=2, samples=8,
        sample_mask=0xFF, depth_format=DEPTH_D32,
        resolve_depth_mode=RESOLVE_SAMPLE_ZERO,
        resolve_stencil_mode=RESOLVE_MIN,
        resolve_depth_base=0x19000, resolve_stencil_base=0x1A000,
    ))
    base += 0x100

    # Place the new directed jobs in the free tail of the image so their
    # fragment records cannot collide with the legacy 0x4000 colour window.
    base = 0x1C000

    # G6.3c stencil-aware early-Z (D24S8 and D32S8). The stencil attachment
    # must be invariant across the early-Z pass: all three ops are KEEP, so the
    # late ROP's stencil write is a guaranteed no-op. The seed jobs clear depth
    # and stencil, then a normal job patches two pixels to stencil 0x02 so the
    # early-Z EQUAL-0x01 pass rejects a mixed subset without touching memory.
    for label, dfmt in (("D24S8", DEPTH_D24S8), ("D32S8", DEPTH_D32)):
        jobs.append(Job(
            label=f"{label} stencil early-Z seed depth+stencil",
            frag_base=base, fragments=[], frag_count=0, width=8, height=8,
            depth_format=dfmt, stencil_base=STENCIL_BASE,
            clear_mask=0x6, clear_depth=100, clear_stencil=0x01,
        ))
        base += 0x100
        jobs.append(Job(
            label=f"{label} stencil early-Z patch two pixels to 0x02",
            frag_base=base,
            fragments=[
                Fragment(2, 2, depth=100, color=rgba(0, 0, 0, 0)),
                Fragment(3, 2, depth=100, color=rgba(0, 0, 0, 0)),
            ],
            width=8, height=8, depth_format=dfmt, stencil_base=STENCIL_BASE,
            depth_enable=False, depth_func=DEPTH_ALWAYS,
            stencil_enable=True, stencil_func=STENCIL_ALWAYS,
            stencil_ref=0x02, stencil_write_mask=0xFF,
            stencil_zpass=STENCIL_REPLACE, write_mask=0x0,
        ))
        base += 0x100
        ez_stencil_frags = [
            Fragment(x, 2, depth=50, color=rgba(x, 0, 0, 0xFF))
            for x in range(6)
        ]
        jobs.append(Job(
            label=f"{label} stencil-aware early-Z mixed pass/reject",
            frag_base=base, fragments=ez_stencil_frags,
            width=8, height=8, depth_format=dfmt, stencil_base=STENCIL_BASE,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            stencil_enable=True, stencil_func=STENCIL_EQUAL,
            stencil_ref=0x01, stencil_read_mask=0xFF,
            stencil_write_mask=0xFF, early_z=True, count_out=0x1F800,
        ))
        base += 0x100
        # All-fail stencil compare (reference 0x09 never equals 0x01/0x02).
        jobs.append(Job(
            label=f"{label} stencil-aware early-Z all reject",
            frag_base=base,
            fragments=[Fragment(x, 3, depth=50,
                                color=rgba(x, 0, 0, 0xFF))
                       for x in range(4)],
            width=8, height=8, depth_format=dfmt, stencil_base=STENCIL_BASE,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            stencil_enable=True, stencil_func=STENCIL_EQUAL,
            stencil_ref=0x09, stencil_write_mask=0xFF,
            early_z=True, count_out=0x1F800,
        ))
        base += 0x100
        # All pass: reference matches the cleared 0x01 on four pixels.
        jobs.append(Job(
            label=f"{label} stencil-aware early-Z all pass",
            frag_base=base,
            fragments=[Fragment(x, 4, depth=50, color=rgba(x, 0, 0, 0xFF))
                       for x in range(4)],
            width=8, height=8, depth_format=dfmt, stencil_base=STENCIL_BASE,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            stencil_enable=True, stencil_func=STENCIL_ALWAYS,
            stencil_ref=0x01, stencil_write_mask=0xFF,
            early_z=True, count_out=0x1F800,
        ))
        base += 0x100

    # G6.3c multi-level Hi-Z: a fully occluded 32x32 rectangle rejects in the
    # 32x32 L2 tile, a fully occluded 64x64 rectangle rejects across four L2
    # tiles, and a mixed-depth 32x32 job keeps the surviving fragments exactly.
    # The L1-only case clears depth=100, lowers the left 16x16 region to 50 via
    # a 256-fragment ROP job (placed in the free 0x8000 region), then tests a
    # src=75 fragment: the 32x32 L2 tile stays uncertain (min 50, max 100) but
    # the left 16x16 L1 tile rejects (75 >= max 50).
    jobs.append(Job(
        label="Hi-Z L1 seed 32x32 clear depth 100",
        frag_base=base, fragments=[], frag_count=0, width=32, height=32,
        clear_mask=2, clear_depth=100,
    ))
    base += 0x100
    jobs.append(Job(
        label="Hi-Z L1 seed left 16x16 depth 50",
        frag_base=0x8000,
        fragments=[Fragment(x, y, depth=50)
                   for y in range(16) for x in range(16)],
        width=32, height=32, depth_enable=True, depth_write=True,
        depth_func=DEPTH_ALWAYS, write_mask=0,
    ))
    jobs.append(Job(
        label="Hi-Z multi-level L1 tile reject",
        frag_base=base, fragments=[Fragment(5, 5, depth=75)],
        width=32, height=32, depth_enable=True, depth_write=False,
        depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
        count_out=0x1F800,
    ))
    base += 0x100

    jobs.append(Job(
        label="Hi-Z multi-level seed 32x32 fully occluded",
        frag_base=base, fragments=[], frag_count=0, width=32, height=32,
        clear_mask=2, clear_depth=50,
    ))
    base += 0x100
    jobs.append(Job(
        label="Hi-Z multi-level 32x32 L2 tile reject",
        frag_base=base,
        fragments=[Fragment(0, 0, depth=80), Fragment(31, 0, depth=80),
                   Fragment(0, 31, depth=80), Fragment(31, 31, depth=80)],
        width=32, height=32, depth_enable=True, depth_write=False,
        depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
        count_out=0x1F800,
    ))
    base += 0x100
    jobs.append(Job(
        label="Hi-Z multi-level seed 64x64 four L2 tiles",
        frag_base=base, fragments=[], frag_count=0, width=64, height=64,
        clear_mask=2, clear_depth=60,
    ))
    base += 0x100
    jobs.append(Job(
        label="Hi-Z multi-level 64x64 rejects four L2 tiles",
        frag_base=base,
        fragments=[Fragment(1, 1, depth=90), Fragment(62, 1, depth=90),
                   Fragment(1, 62, depth=90), Fragment(62, 62, depth=90)],
        width=64, height=64, depth_enable=True, depth_write=False,
        depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
        count_out=0x1F800,
    ))
    base += 0x100
    jobs.append(Job(
        label="Hi-Z multi-level seed 32x32 partially visible",
        frag_base=base, fragments=[], frag_count=0, width=32, height=32,
        clear_mask=2, clear_depth=100,
    ))
    base += 0x100
    jobs.append(Job(
        label="Hi-Z multi-level 32x32 mixed pass/L2 reject",
        frag_base=base,
        fragments=[Fragment(0, 0, depth=50), Fragment(1, 0, depth=50),
                   Fragment(30, 30, depth=150), Fragment(31, 31, depth=150)],
        width=32, height=32, depth_enable=True, depth_write=False,
        depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
        count_out=0x1F800,
    ))
    base += 0x100

    # Negative loud matrix: mutating stencil ops with early-Z and any stencil
    # with Hi-Z must fault 3 (no memory change).
    jobs.append(Job(
        label="stencil early-Z mutating op rejected",
        frag_base=base, fragments=[Fragment(0, 0, depth=10)],
        width=8, height=8, depth_format=DEPTH_D24S8,
        stencil_base=STENCIL_BASE, depth_enable=True, depth_write=False,
        depth_func=DEPTH_LESS, early_z=True,
        stencil_enable=True, stencil_func=STENCIL_ALWAYS,
        stencil_ref=0x01, stencil_write_mask=0xFF,
        stencil_zpass=STENCIL_INCR_SAT,
    ))
    base += 0x100
    jobs.append(Job(
        label="stencil early-Z write mask mutating op rejected",
        frag_base=base, fragments=[Fragment(0, 0, depth=10)],
        width=8, height=8, depth_format=DEPTH_D32,
        stencil_base=STENCIL_BASE, depth_enable=True, depth_write=False,
        depth_func=DEPTH_LESS, early_z=True,
        stencil_enable=True, stencil_func=STENCIL_ALWAYS,
        stencil_ref=0x01, stencil_write_mask=0x0F,
        stencil_sfail=STENCIL_REPLACE,
    ))
    base += 0x100
    jobs.append(Job(
        label="Hi-Z with mutating stencil-aware early-Z rejected",
        frag_base=base, fragments=[Fragment(0, 0, depth=10)],
        width=8, height=8, depth_format=DEPTH_D24S8,
        stencil_base=STENCIL_BASE, depth_enable=True, depth_write=False,
        depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
        stencil_enable=True, stencil_func=STENCIL_ALWAYS,
        stencil_write_mask=0xFF, stencil_sfail=STENCIL_REPLACE,
    ))
    base += 0x100

    # G6.3e per-sample 4x/8x MSAA early-Z and multi-level Hi-Z. Every early-Z
    # job is followed by the normal late-Z job over the compacted 128-byte
    # records, so the combined output must match the direct late-Z model.
    for samples in (4, 8):
        seed4 = [100 * (s + 1) for s in range(samples)]
        jobs.append(Job(
            label=f"{samples}x MSAA early-Z seed per-sample depth",
            frag_base=base,
            fragments=[
                Fragment(0, 0, depth=999, coverage=(1 << samples) - 1,
                         sample_depths=tuple(seed4)),
                Fragment(1, 0, depth=999, coverage=(1 << samples) - 1,
                         sample_depths=tuple([500] * samples)),
            ],
            width=8, height=4, samples=samples,
            sample_mask=(1 << samples) - 1,
            depth_enable=True, depth_write=True, depth_func=DEPTH_ALWAYS,
            write_mask=0,
        ))
        base += 0x100
        ez_base = base
        jobs.append(Job(
            label=f"{samples}x MSAA early-Z per-sample mixed pass/reject",
            frag_base=ez_base,
            fragments=[
                Fragment(0, 0, depth=999, color=rgba(1, 2, 3, 4),
                         coverage=(1 << samples) - 1,
                         sample_depths=tuple([50] + seed4[1:])),
                Fragment(0, 0, depth=999, color=rgba(5, 6, 7, 8),
                         coverage=0x2,
                         sample_depths=tuple([50] + seed4[1:])),
                Fragment(0, 0, depth=999, color=rgba(9, 10, 11, 12),
                         coverage=(1 << samples) - 1,
                         sample_depths=tuple(seed4)),
                Fragment(1, 0, depth=999, color=rgba(13, 14, 15, 16),
                         coverage=(1 << samples) - 1,
                         sample_depths=tuple([10] * samples)),
            ],
            width=8, height=4, samples=samples,
            sample_mask=(1 << samples) - 1,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            early_z=True, count_out=0x1F800,
        ))
        jobs.append(Job(
            label=f"{samples}x MSAA late-Z over early-Z survivors",
            frag_base=ez_base, fragments=[], frag_count=2,
            width=8, height=4, samples=samples,
            sample_mask=(1 << samples) - 1,
            depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        ))
        base += 0x200

    # Per-sample stencil-aware early-Z on D24S8 and D32S8 for both counts.
    for fmt, label in ((DEPTH_D24S8, "D24S8"), (DEPTH_D32, "D32S8")):
        for samples in (4, 8):
            jobs.append(Job(
                label=f"{samples}x {label} stencil early-Z seed clear",
                frag_base=base, fragments=[], frag_count=0,
                width=8, height=4, samples=samples,
                sample_mask=(1 << samples) - 1,
                depth_format=fmt, stencil_base=STENCIL_BASE,
                clear_mask=0x6, clear_depth=200, clear_stencil=0x01,
            ))
            base += 0x100
            jobs.append(Job(
                label=f"{samples}x {label} stencil early-Z patch sample 1",
                frag_base=base,
                fragments=[
                    Fragment(0, 0, depth=10, coverage=0x2,
                             sample_depths=tuple([10] * samples)),
                ],
                width=8, height=4, samples=samples,
                sample_mask=(1 << samples) - 1,
                depth_format=fmt, stencil_base=STENCIL_BASE,
                depth_enable=False, depth_write=False,
                depth_func=DEPTH_ALWAYS,
                stencil_enable=True, stencil_func=STENCIL_ALWAYS,
                stencil_ref=0x02, stencil_write_mask=0xFF,
                stencil_zpass=STENCIL_REPLACE, write_mask=0x0,
            ))
            base += 0x100
            jobs.append(Job(
                label=f"{samples}x {label} stencil-aware early-Z mixed",
                frag_base=base,
                fragments=[
                    # pixel 0 sample 1 has stencil 0x02; survives.
                    Fragment(0, 0, depth=50, coverage=0xF,
                             sample_depths=tuple([50] * samples)),
                    # pixel 1 all stencil 0x01; rejects.
                    Fragment(1, 0, depth=50, coverage=0xF,
                             sample_depths=tuple([50] * samples)),
                ],
                width=8, height=4, samples=samples,
                sample_mask=(1 << samples) - 1,
                depth_format=fmt, stencil_base=STENCIL_BASE,
                depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                stencil_enable=True, stencil_func=STENCIL_EQUAL,
                stencil_ref=0x02, stencil_read_mask=0xFF,
                stencil_write_mask=0x00,
                stencil_sfail=STENCIL_REPLACE,
                stencil_zfail=STENCIL_INVERT,
                stencil_zpass=STENCIL_ZERO,
                early_z=True, count_out=0x1F800,
            ))
            base += 0x100

    # MSAA per-sample depth bounds and constant bias in early-Z.
    for samples in (4, 8):
        jobs.append(Job(
            label=f"{samples}x MSAA early-Z depth bounds+bias seed",
            frag_base=base, fragments=[], frag_count=0,
            width=8, height=4, samples=samples,
            sample_mask=(1 << samples) - 1,
            clear_mask=0x2, clear_depth=1000,
        ))
        base += 0x100
        src = [150, 200, 250, 300, 350, 400, 450, 500][:samples]
        jobs.append(Job(
            label=f"{samples}x MSAA early-Z inclusive bounds+bias",
            frag_base=base,
            fragments=[
                Fragment(0, 0, depth=999, coverage=0xF,
                         sample_depths=tuple(src)),
                Fragment(1, 0, depth=999, coverage=0xF,
                         sample_depths=tuple([150] * samples)),
            ],
            width=8, height=4, samples=samples,
            sample_mask=(1 << samples) - 1,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            depth_bounds_enable=True, depth_bounds_min=100,
            depth_bounds_max=150, depth_bias=-50,
            early_z=True, count_out=0x1F800,
        ))
        base += 0x100

    # Multi-level Hi-Z at 32x32 with per-sample 4x/8x depth.
    for samples in (4, 8):
        jobs.append(Job(
            label=f"{samples}x MSAA Hi-Z seed 32x32 depth 50",
            frag_base=base, fragments=[], frag_count=0,
            width=32, height=32, samples=samples,
            sample_mask=(1 << samples) - 1,
            clear_mask=0x2, clear_depth=50,
        ))
        base += 0x100
        jobs.append(Job(
            label=f"{samples}x MSAA Hi-Z L2 reject all samples",
            frag_base=base,
            fragments=[
                Fragment(0, 0, depth=80, coverage=0xF,
                         sample_depths=tuple([80] * samples)),
                Fragment(31, 0, depth=80, coverage=0xF,
                         sample_depths=tuple([80] * samples)),
                Fragment(0, 31, depth=80, coverage=0xF,
                         sample_depths=tuple([80] * samples)),
                Fragment(31, 31, depth=80, coverage=0xF,
                         sample_depths=tuple([80] * samples)),
            ],
            width=32, height=32, samples=samples,
            sample_mask=(1 << samples) - 1,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            early_z=True, hiz_enable=True, count_out=0x1F800,
        ))
        base += 0x200
        jobs.append(Job(
            label=f"{samples}x MSAA Hi-Z one visible sample keeps fragment",
            frag_base=base,
            fragments=[
                Fragment(0, 0, depth=999, coverage=0xF,
                         sample_depths=tuple([10] + [150] * (samples - 1))),
                Fragment(0, 0, depth=999, coverage=0xE,
                         sample_depths=tuple([10] + [150] * (samples - 1))),
            ],
            width=32, height=32, samples=samples,
            sample_mask=(1 << samples) - 1,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            early_z=True, hiz_enable=True, count_out=0x1F800,
        ))
        base += 0x100

    # G6.3f directed coverage: non-monotone exact early-Z compares and
    # stencil-aware conservative multi-level Hi-Z (all-pass/all-fail/partial
    # tiles, 1x and per-sample 4x/8x, D24S8 and D32S8). Fragment staging uses
    # the disjoint 0xC000..0x10000 window so later jobs cannot overwrite the
    # earlier jobs' records before the sequential run executes.
    new_frag = 0xC000

    def alloc_frags(n: int, samples: int = 1) -> int:
        nonlocal new_frag
        stride = 128 if samples >= 4 else 64
        b = new_frag
        new_frag += ((n * stride + 63) // 64) * 64
        return b

    # Exact non-monotone early-Z point tests at 1x plus a late-Z replay.
    jobs.append(Job(
        label="G6.3f 1x seed depth 100", frag_base=0,
        fragments=[], frag_count=0, width=8, height=4, clear_mask=2,
        clear_depth=100))
    nonmono = [
        ("EQUAL", DEPTH_EQUAL, (100, 99, 101, 100), 2),
        ("NOTEQUAL", DEPTH_NOTEQUAL, (100, 99, 101, 100), 2),
        ("NEVER", DEPTH_NEVER, (100, 99, 101, 100), 0),
    ]
    for label, func, depths, survivors in nonmono:
        frags = [Fragment(i, 0, depth=d, color=rgba(i, 1, 2, 0xFF))
                 for i, d in enumerate(depths)]
        fb = alloc_frags(len(frags))
        jobs.append(Job(
            label=f"G6.3f 1x early-Z {label} exact point",
            frag_base=fb, fragments=frags, width=8, height=4,
            depth_enable=True, depth_write=False, depth_func=func,
            early_z=True, count_out=0x1F800))
        if func != DEPTH_NEVER:
            jobs.append(Job(
                label=f"G6.3f 1x late-Z replay over {label} survivors",
                frag_base=fb, fragments=[], frag_count=survivors,
                width=8, height=4, depth_enable=True, depth_write=True,
                depth_func=func))
    frags = [Fragment(i, 0, depth=d, color=rgba(i, 3, 4, 0xFF))
             for i, d in enumerate((100, 89, 111, 90))]
    jobs.append(Job(
        label="G6.3f 1x early-Z ALWAYS bounds+bias",
        frag_base=alloc_frags(len(frags)), fragments=frags,
        width=8, height=4, depth_enable=True, depth_write=False,
        depth_func=DEPTH_ALWAYS, early_z=True, depth_bounds_enable=True,
        depth_bounds_min=90, depth_bounds_max=110, count_out=0x1F800))

    # Stencil-aware Hi-Z at 1x on both stencil formats: an all-fail stencil
    # tile rejects despite passing depth; an all-pass tile rejects on depth.
    for fmt, flabel in ((DEPTH_D24S8, "D24S8"), (DEPTH_D32, "D32S8")):
        jobs.append(Job(
            label=f"G6.3f 1x {flabel} seed depth+stencil",
            frag_base=0, fragments=[], frag_count=0, width=8, height=8,
            depth_format=fmt, stencil_base=STENCIL_BASE, clear_mask=0x6,
            clear_depth=100, clear_stencil=0x40))
        frags = [Fragment(x, 1, depth=50, color=rgba(x, 5, 6, 0xFF))
                 for x in range(4)]
        jobs.append(Job(
            label=f"G6.3f 1x {flabel} Hi-Z stencil all-fail tile",
            frag_base=alloc_frags(len(frags)), fragments=frags,
            width=8, height=8, depth_format=fmt, stencil_base=STENCIL_BASE,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            stencil_enable=True, stencil_func=STENCIL_LESS,
            stencil_ref=0x50, stencil_read_mask=0xFF,
            stencil_write_mask=0x00, early_z=True, hiz_enable=True,
            count_out=0x1F800))
        frags = [Fragment(x, 2, depth=150, color=rgba(x, 7, 8, 0xFF))
                 for x in range(4)]
        jobs.append(Job(
            label=f"G6.3f 1x {flabel} Hi-Z stencil all-pass depth-fail",
            frag_base=alloc_frags(len(frags)), fragments=frags,
            width=8, height=8, depth_format=fmt, stencil_base=STENCIL_BASE,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            stencil_enable=True, stencil_func=STENCIL_EQUAL,
            stencil_ref=0x40, stencil_read_mask=0xFF,
            stencil_write_mask=0x00, early_z=True, hiz_enable=True,
            count_out=0x1F800))
        jobs.append(Job(
            label=f"G6.3f 1x {flabel} patch stencil pixel 1 to 0x50",
            frag_base=alloc_frags(1), fragments=[Fragment(1, 3, depth=0)],
            width=8, height=8, depth_format=fmt, stencil_base=STENCIL_BASE,
            depth_enable=False, depth_write=False, depth_func=DEPTH_ALWAYS,
            stencil_enable=True, stencil_func=STENCIL_ALWAYS,
            stencil_ref=0x50, stencil_write_mask=0xFF,
            stencil_zpass=STENCIL_REPLACE, write_mask=0x0))
        frags = [
            Fragment(0, 3, depth=50, color=rgba(1, 0, 0, 0xFF)),
            Fragment(1, 3, depth=50, color=rgba(0, 1, 0, 0xFF)),
            Fragment(0, 3, depth=150, color=rgba(0, 0, 1, 0xFF)),
        ]
        jobs.append(Job(
            label=f"G6.3f 1x {flabel} Hi-Z partial stencil fallback+exact",
            frag_base=alloc_frags(len(frags)), fragments=frags,
            width=8, height=8, depth_format=fmt, stencil_base=STENCIL_BASE,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            stencil_enable=True, stencil_func=STENCIL_EQUAL,
            stencil_ref=0x50, stencil_read_mask=0xFF,
            stencil_write_mask=0x00, early_z=True, hiz_enable=True,
            count_out=0x1F800))

    # Per-sample 4x/8x non-monotone early-Z exact tests and stencil-aware Hi-Z.
    for samples in (4, 8):
        mask = (1 << samples) - 1
        jobs.append(Job(
            label=f"G6.3f {samples}x seed depth 100", frag_base=0,
            fragments=[], frag_count=0, width=8, height=4,
            samples=samples, sample_mask=mask, clear_mask=2,
            clear_depth=100))
        frags = [
            Fragment(0, 0, depth=999, color=rgba(1, 2, 3, 4),
                     coverage=mask,
                     sample_depths=tuple([100] * samples)),
            Fragment(1, 0, depth=999, color=rgba(5, 6, 7, 8),
                     coverage=mask,
                     sample_depths=tuple([99] * samples)),
        ]
        for label, func in (("EQUAL", DEPTH_EQUAL),
                            ("NOTEQUAL", DEPTH_NOTEQUAL)):
            fb = alloc_frags(len(frags), samples)
            jobs.append(Job(
                label=f"G6.3f {samples}x early-Z {label} exact",
                frag_base=fb, fragments=frags, width=8, height=4,
                samples=samples, sample_mask=mask, depth_enable=True,
                depth_write=False, depth_func=func, early_z=True,
                count_out=0x1F800))
        for fmt, flabel in ((DEPTH_D24S8, "D24S8"), (DEPTH_D32, "D32S8")):
            jobs.append(Job(
                label=f"G6.3f {samples}x {flabel} seed depth+stencil",
                frag_base=0, fragments=[], frag_count=0, width=8, height=4,
                samples=samples, sample_mask=mask, depth_format=fmt,
                stencil_base=STENCIL_BASE, clear_mask=0x6,
                clear_depth=100, clear_stencil=0x40))
            frags = [
                Fragment(p, 0, depth=999, coverage=mask,
                         sample_depths=tuple([50] * samples))
                for p in range(2)
            ]
            jobs.append(Job(
                label=f"G6.3f {samples}x {flabel} Hi-Z stencil all-fail",
                frag_base=alloc_frags(len(frags), samples), fragments=frags,
                width=8, height=4, samples=samples, sample_mask=mask,
                depth_format=fmt, stencil_base=STENCIL_BASE,
                depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                stencil_enable=True, stencil_func=STENCIL_LESS,
                stencil_ref=0x50, stencil_read_mask=0xFF,
                stencil_write_mask=0x00, early_z=True, hiz_enable=True,
                count_out=0x1F800))
            frags = [
                Fragment(p, 1, depth=999, coverage=mask,
                         sample_depths=tuple([150] * samples))
                for p in range(2)
            ]
            jobs.append(Job(
                label=f"G6.3f {samples}x {flabel} Hi-Z stencil all-pass dfail",
                frag_base=alloc_frags(len(frags), samples), fragments=frags,
                width=8, height=4, samples=samples, sample_mask=mask,
                depth_format=fmt, stencil_base=STENCIL_BASE,
                depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                stencil_enable=True, stencil_func=STENCIL_EQUAL,
                stencil_ref=0x40, stencil_read_mask=0xFF,
                stencil_write_mask=0x00, early_z=True, hiz_enable=True,
                count_out=0x1F800))
            jobs.append(Job(
                label=f"G6.3f {samples}x {flabel} patch stencil sample 1",
                frag_base=alloc_frags(1, samples),
                fragments=[Fragment(0, 2, depth=0, coverage=0x2,
                                    sample_depths=tuple([0] * samples))],
                width=8, height=4, samples=samples, sample_mask=mask,
                depth_format=fmt, stencil_base=STENCIL_BASE,
                depth_enable=False, depth_write=False, depth_func=DEPTH_ALWAYS,
                stencil_enable=True, stencil_func=STENCIL_ALWAYS,
                stencil_ref=0x50, stencil_write_mask=0xFF,
                stencil_zpass=STENCIL_REPLACE, write_mask=0x0))
            frags = [
                Fragment(0, 2, depth=999, color=rgba(1, 0, 0, 0xFF),
                         coverage=0x2, sample_depths=tuple([50] * samples)),
                Fragment(0, 2, depth=999, color=rgba(0, 1, 0, 0xFF),
                         coverage=0x1, sample_depths=tuple([50] * samples)),
            ]
            jobs.append(Job(
                label=f"G6.3f {samples}x {flabel} Hi-Z partial stencil exact",
                frag_base=alloc_frags(len(frags), samples), fragments=frags,
                width=8, height=4, samples=samples, sample_mask=mask,
                depth_format=fmt, stencil_base=STENCIL_BASE,
                depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                stencil_enable=True, stencil_func=STENCIL_EQUAL,
                stencil_ref=0x50, stencil_read_mask=0xFF,
                stencil_write_mask=0x00, early_z=True, hiz_enable=True,
                count_out=0x1F800))

    # Negative loud matrix for the MSAA extension: every configuration faults
    # 3 before touching memory.
    neg = base
    neg_cases = [
        ("MSAA early-Z clear rejected",
         dict(samples=4, early_z=True, clear_mask=0x2)),
        ("MSAA early-Z resolve rejected",
         dict(samples=4, early_z=True, resolve_enable=True,
              resolve_base=COLOR_BASE)),
        ("MSAA early-Z query rejected",
         dict(samples=4, early_z=True, query_addr=0x1F900)),
        ("MSAA early-Z alpha-to-coverage rejected",
         dict(samples=4, early_z=True, alpha_to_coverage=True)),
        ("MSAA early-Z mutating stencil rejected",
         dict(samples=4, early_z=True, depth_format=DEPTH_D24S8,
              stencil_base=STENCIL_BASE, stencil_enable=True,
              stencil_write_mask=0xFF, stencil_zpass=STENCIL_INCR_SAT)),
        ("MSAA Hi-Z mutating stencil rejected",
         dict(samples=4, early_z=True, hiz_enable=True,
              depth_format=DEPTH_D24S8, stencil_base=STENCIL_BASE,
              stencil_enable=True, stencil_write_mask=0xFF,
              stencil_zpass=STENCIL_INCR_SAT)),
        ("MSAA Hi-Z depth write rejected",
         dict(samples=4, early_z=True, hiz_enable=True, depth_write=True)),
        ("MSAA Hi-Z EQUAL rejected",
         dict(samples=4, early_z=True, hiz_enable=True,
              depth_func=DEPTH_EQUAL)),
        ("MSAA Hi-Z NEVER rejected",
         dict(samples=4, early_z=True, hiz_enable=True,
              depth_func=DEPTH_NEVER)),
        ("MSAA Hi-Z NOTEQUAL rejected",
         dict(samples=4, early_z=True, hiz_enable=True,
              depth_func=DEPTH_NOTEQUAL)),
        ("invalid depth format rejected",
         dict(samples=4, early_z=False, depth_format=3)),
    ]
    for label, kw in neg_cases:
        args = dict(width=8, height=4, frag_base=neg, frag_count=1,
                    color_base=COLOR_BASE, depth_base=DEPTH_BASE,
                    depth_enable=True, depth_write=False,
                    depth_func=DEPTH_LESS, sample_mask=0xF,
                    stencil_sfail=STENCIL_KEEP, stencil_zfail=STENCIL_KEEP,
                    stencil_zpass=STENCIL_KEEP)
        args.update(kw)
        jobs.append(Job(label=label, fragments=[], **args))

    # ---- D16_UNORM / X8_D24_UNORM_PACK32 / S8_UINT (1x serial ROP) ----
    # D16 clear (2 bytes/pixel outside 64-byte line alignment; preserves the
    # surrounding bytes), depth test/write, and Hi-Z early-Z with bias.
    d16_depth = 0x10000
    jobs.append(Job(
        label="D16_UNORM fast clear 2-byte layout",
        frag_base=0, fragments=[], frag_count=0, width=13, height=7,
        depth_format=DEPTH_D16, depth_base=d16_depth, clear_mask=0x2,
        clear_depth=0x1234,
    ))
    d16_frags = [
        Fragment(0, 0, depth=0x1233),  # < cleared 0x1234: pass/write
        Fragment(1, 0, depth=0x1234),  # equal: fails LESS
        Fragment(2, 0, depth=0x1235),  # greater: fails LESS
        Fragment(3, 0, depth=0x0800),  # < cleared 0x1234: pass/write
    ]
    jobs.append(Job(
        label="D16_UNORM depth test/write preserves neighbor halfwords",
        frag_base=alloc_frags(len(d16_frags)), fragments=d16_frags,
        width=8, height=4, depth_format=DEPTH_D16, depth_base=d16_depth,
        depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        write_mask=0,
    ))
    jobs.append(Job(
        label="D16_UNORM seed depth 100 for Hi-Z",
        frag_base=0, fragments=[], frag_count=0, width=8, height=8,
        depth_format=DEPTH_D16, depth_base=d16_depth, clear_mask=0x2,
        clear_depth=100,
    ))
    d16_ez = [Fragment(0, 0, depth=150), Fragment(1, 0, depth=50),
              Fragment(2, 0, depth=100)]
    jobs.append(Job(
        label="D16_UNORM Hi-Z early-Z + bias",
        frag_base=alloc_frags(len(d16_ez)), fragments=d16_ez,
        width=8, height=8, depth_format=DEPTH_D16, depth_base=d16_depth,
        depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
        depth_bias=-1, early_z=True, hiz_enable=True,
        count_out=0x1F900,
    ))

    # X8_D24: clear and draw keep the ignored top byte while the low 24 bits
    # hold depth and drive the comparison/write.
    x8_depth = 0x10000
    jobs.append(Job(
        label="X8_D24 fast clear preserves top byte",
        frag_base=0, fragments=[], frag_count=0, width=19, height=5,
        depth_format=DEPTH_X8D24, depth_base=x8_depth, clear_mask=0x2,
        clear_depth=0xABCDEF,
    ))
    jobs.append(Job(
        label="X8_D24 seed depth 0x000100",
        frag_base=0, fragments=[], frag_count=0, width=8, height=4,
        depth_format=DEPTH_X8D24, depth_base=x8_depth, clear_mask=0x2,
        clear_depth=0x000100,
    ))
    x8_frags = [
        Fragment(0, 0, depth=0x000080),
        Fragment(1, 0, depth=0x000100),
        Fragment(2, 0, depth=0x0001FF),
    ]
    jobs.append(Job(
        label="X8_D24 depth test/write preserves top byte",
        frag_base=alloc_frags(len(x8_frags)), fragments=x8_frags,
        width=8, height=4, depth_format=DEPTH_X8D24, depth_base=x8_depth,
        depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        write_mask=0,
    ))

    # S8_UINT stencil-only attachment: clear, REPLACE, and EQUAL/INCR_SAT
    # with a write mask, all at the separate stencil base with no depth aspect.
    s8_stencil = 0x14000
    jobs.append(Job(
        label="S8_UINT stencil fast clear",
        frag_base=0, fragments=[], frag_count=0, width=9, height=4,
        depth_format=DEPTH_S8, stencil_base=s8_stencil, clear_mask=0x4,
        clear_stencil=0x11,
    ))
    s8_replace = [Fragment(0, 0), Fragment(2, 1)]
    jobs.append(Job(
        label="S8_UINT stencil ALWAYS/REPLACE",
        frag_base=alloc_frags(len(s8_replace)), fragments=s8_replace,
        width=9, height=4, depth_format=DEPTH_S8,
        stencil_base=s8_stencil, depth_enable=False, depth_write=False,
        stencil_enable=True, stencil_func=STENCIL_ALWAYS, stencil_ref=0x22,
        stencil_zpass=STENCIL_REPLACE, stencil_write_mask=0xFF,
        write_mask=0,
    ))
    s8_eq = [Fragment(0, 0), Fragment(1, 0)]
    jobs.append(Job(
        label="S8_UINT stencil EQUAL/INCR_SAT masked",
        frag_base=alloc_frags(len(s8_eq)), fragments=s8_eq,
        width=9, height=4, depth_format=DEPTH_S8,
        stencil_base=s8_stencil, depth_enable=False, depth_write=False,
        stencil_enable=True, stencil_func=STENCIL_EQUAL, stencil_ref=0x22,
        stencil_read_mask=0xFF, stencil_write_mask=0x0F,
        stencil_sfail=STENCIL_INCR_SAT, stencil_zfail=STENCIL_KEEP,
        stencil_zpass=STENCIL_KEEP, write_mask=0,
    ))

    # ---- Extended Vulkan 1.1 mandatory colour formats (codes 5/6/8..33) ----
    def pack_unorm_src(code, r8, g8, b8, a8):
        from test_rop_model import _ext_field_from8
        if code == COLOR_R8_UNORM:
            packed = r8 & 0xFF
        elif code == COLOR_R8G8_UNORM:
            packed = (r8 & 0xFF) | ((g8 & 0xFF) << 8)
        elif code == COLOR_R5G6B5_UNORM:
            packed = (_ext_field_from8(r8, 5) << 11) | \
                     (_ext_field_from8(g8, 6) << 5) | \
                     _ext_field_from8(b8, 5)
        else:
            packed = (_ext_field_from8(r8, 5) << 10) | \
                     (_ext_field_from8(g8, 5) << 5) | \
                     _ext_field_from8(b8, 5) | \
                     (_ext_field_from8(a8, 1) << 15)
        return packed | ((a8 & 0xFF) << 24)

    ext_base = 0x4000
    jobs.append(Job(
        label="R8_UNORM src-alpha blend",
        frag_base=alloc_frags(3),
        fragments=[Fragment(0, 0, color=rgba(128, 0, 0, 128)),
                   Fragment(1, 0, color=rgba(255, 200, 0, 64)),
                   Fragment(2, 1, color=rgba(17, 34, 0, 200))],
        width=4, height=2, color_base=ext_base,
        color_format=COLOR_R8_UNORM, blend_mode=BLEND_SRC_ALPHA,
        write_mask=0x1,
    ))
    jobs.append(Job(
        label="R8G8_UNORM extended blend + mask",
        frag_base=alloc_frags(3),
        fragments=[Fragment(0, 0, color=rgba(128, 64, 0, 128)),
                   Fragment(1, 0, color=rgba(40, 220, 0, 200)),
                   Fragment(3, 1, color=rgba(255, 255, 0, 255))],
        width=4, height=2, color_base=ext_base,
        color_format=COLOR_R8G8_UNORM,
        blend_ext=(pack_blend_ext(sf=6, df=7, saf=6, daf=7), 0, 0, 0),
        write_mask=0x3,
    ))
    jobs.append(Job(
        label="R8_UNORM extended constant factors",
        frag_base=alloc_frags(2),
        fragments=[Fragment(0, 0, color=rgba(200, 0, 0, 255)),
                   Fragment(1, 1, color=rgba(20, 0, 0, 128))],
        width=4, height=2, color_base=ext_base,
        color_format=COLOR_R8_UNORM, write_mask=0x1,
        blend_ext=(pack_blend_ext(sf=10, df=11, saf=12, daf=13),
                   0, 0, 0),
        blend_const0=0x80004000, blend_const1=0xC0002000,
    ))
    jobs.append(Job(
        label="R5G6B5_UNORM blend + packed mask",
        frag_base=alloc_frags(3),
        fragments=[Fragment(0, 0,
                            color=pack_unorm_src(COLOR_R5G6B5_UNORM,
                                                 255, 0, 0, 128)),
                   Fragment(1, 0,
                            color=pack_unorm_src(COLOR_R5G6B5_UNORM,
                                                 0, 255, 0, 192)),
                   Fragment(2, 1,
                            color=pack_unorm_src(COLOR_R5G6B5_UNORM,
                                                 64, 128, 255, 64))],
        width=4, height=2, color_base=ext_base,
        color_format=COLOR_R5G6B5_UNORM, blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF,
    ))
    jobs.append(Job(
        label="A1R5G5B5_UNORM logic XOR",
        frag_base=alloc_frags(2),
        fragments=[Fragment(0, 0,
                            color=pack_unorm_src(COLOR_A1R5G5B5_UNORM,
                                                 255, 0, 0, 255)),
                   Fragment(2, 1,
                            color=pack_unorm_src(COLOR_A1R5G5B5_UNORM,
                                                 31, 31, 31, 0))],
        width=4, height=2, color_base=ext_base,
        color_format=COLOR_A1R5G5B5_UNORM, write_mask=0xF,
        blend_ext=(pack_blend_ext(logic=6, logic_en=True), 0, 0, 0),
    ))
    jobs.append(Job(
        label="RGBA8_UINT logic XOR + mask",
        frag_base=alloc_frags(2),
        fragments=[Fragment(0, 0, color=0xF000FFFF),
                   Fragment(1, 0, color=0x12345678)],
        width=4, height=2, color_base=ext_base,
        color_format=COLOR_RGBA8_UINT, write_mask=0x5,
        blend_ext=(pack_blend_ext(logic=6, logic_en=True), 0, 0, 0),
    ))
    jobs.append(Job(
        label="A2B10G10R10_UINT logic AND",
        frag_base=alloc_frags(2),
        fragments=[Fragment(0, 0, color=0x55555555),
                   Fragment(1, 0, color=0xAA00FF0F)],
        width=4, height=2, color_base=ext_base,
        color_format=COLOR_A2B10G10R10_UINT, write_mask=0xF,
        blend_ext=(pack_blend_ext(logic=1, logic_en=True), 0, 0, 0),
    ))
    jobs.append(Job(
        label="R16G16_SINT replace mask",
        frag_base=alloc_frags(2),
        fragments=[Fragment(0, 0, color=0xABCD1234),
                   Fragment(1, 1, color=0x8000FFFF)],
        width=4, height=2, color_base=ext_base,
        color_format=COLOR_R16G16_SINT, write_mask=0x1,
    ))
    jobs.append(Job(
        label="RGBA16_SFLOAT raw replace",
        frag_base=alloc_frags(2),
        fragments=[Fragment(0, 0, color_ext=0x3C00BC00C0004000),
                   Fragment(1, 0, color_ext=0x7BFF80000000FC00)],
        width=4, height=2, color_base=ext_base,
        color_format=COLOR_RGBA16_SFLOAT, write_mask=0xF,
    ))
    jobs.append(Job(
        label="R32G32_UINT raw replace mask",
        frag_base=alloc_frags(2),
        fragments=[Fragment(0, 0, color_ext=0x000000AA000000BB),
                   Fragment(1, 0, color_ext=0x123456789ABCDEF0)],
        width=4, height=2, color_base=ext_base,
        color_format=COLOR_R32G32_UINT, write_mask=0x2,
    ))
    jobs.append(Job(
        label="RGBA32_UINT raw replace mask",
        frag_base=alloc_frags(2),
        fragments=[Fragment(0, 0, color_ext=0xEEEE4444BBBB2222AAAAAAAA99991111),
                   Fragment(1, 0, color_ext=0x0102030405060708090A0B0C0D0E0F10)],
        width=4, height=2, color_base=ext_base,
        color_format=COLOR_RGBA32_UINT, write_mask=0x5,
    ))
    jobs.append(Job(
        label="R16_SFLOAT MSAA blend rejected",
        frag_base=alloc_frags(1), fragments=[], frag_count=0,
        width=2, height=1, color_base=ext_base,
        color_format=COLOR_R16_SFLOAT, blend_mode=BLEND_SRC_ALPHA,
        samples=4,
    ))
    jobs.append(Job(
        label="RGBA16_SFLOAT 8-byte fast clear",
        frag_base=0, fragments=[], frag_count=0, width=4, height=2,
        color_base=ext_base, color_format=COLOR_RGBA16_SFLOAT,
        clear_mask=0x1, clear_color0=0x11111111,
        clear_color1=0x22222222,
    ))
    jobs.append(Job(
        label="RGBA32_UINT 16-byte fast clear",
        frag_base=0, fragments=[], frag_count=0, width=4, height=2,
        color_base=ext_base, color_format=COLOR_RGBA32_UINT,
        clear_mask=0x1, clear_color0=0xAAAA0001,
        clear_color1=0xCCCC0003, clear_color0_hi=0xBBBB0002,
        clear_color1_hi=0xDDDD0004,
    ))
    # Generic UNORM MSAA alpha-to-coverage / alpha-to-one.
    jobs.append(Job(
        label="R5G6B5_UNORM 4x alpha-to-coverage",
        frag_base=alloc_frags(1, samples=4),
        fragments=[Fragment(0, 0,
                            color=pack_unorm_src(COLOR_R5G6B5_UNORM,
                                                 255, 0, 0, 128),
                            coverage=0xF)],
        width=2, height=1, color_base=ext_base,
        color_format=COLOR_R5G6B5_UNORM, samples=4, sample_mask=0xF,
        alpha_to_coverage=True, write_mask=0x7,
    ))
    jobs.append(Job(
        label="A1R5G5B5_UNORM 4x alpha-to-one",
        frag_base=alloc_frags(1, samples=4),
        fragments=[Fragment(0, 0,
                            color=pack_unorm_src(COLOR_A1R5G5B5_UNORM,
                                                 31, 0, 0, 0),
                            coverage=0x1)],
        width=2, height=1, color_base=ext_base,
        color_format=COLOR_A1R5G5B5_UNORM, samples=4, sample_mask=0xF,
        alpha_to_one=True, write_mask=0xF,
    ))
    # 8x RGBA32F: pixel spans two 64-byte lines; 4 covered samples written,
    # then exact 8x resolve average (1.0 x4 + 3.0 x4)/8 = 2.0.
    f32_one = 0x3F800000 | (0x3F800000 << 32) | \
              (0x3F800000 << 64) | (0x3F800000 << 96)
    jobs.append(Job(
        label="RGBA32F 8x MSAA replace + resolve",
        frag_base=alloc_frags(1),
        fragments=[Fragment(0, 0, color_ext=f32_one, coverage=0x0F)],
        width=2, height=1, color_base=ext_base,
        color_format=COLOR_RGBA32F, samples=8, sample_mask=0xFF,
        write_mask=0xF, resolve_base=0x8000, resolve_enable=True,
    ))


    # Negative matrix for the new formats: aspect violations, MSAA, resolve,
    # reserved encodings and D16 base misalignment all fault loudly without
    # touching memory.
    newfmt_neg = [
        ("D16 stencil enable rejected", 3,
         dict(depth_format=DEPTH_D16, stencil_enable=True)),
        ("D16 stencil clear rejected", 3,
         dict(depth_format=DEPTH_D16, stencil_base=s8_stencil,
              clear_mask=0x4)),
        ("X8_D24 stencil enable rejected", 3,
         dict(depth_format=DEPTH_X8D24, stencil_enable=True)),
        ("X8_D24 stencil clear rejected", 3,
         dict(depth_format=DEPTH_X8D24, stencil_base=s8_stencil,
              clear_mask=0x4)),
        ("S8 depth enable rejected", 3,
         dict(depth_format=DEPTH_S8, stencil_base=s8_stencil,
              depth_enable=True)),
        ("S8 depth clear rejected", 3,
         dict(depth_format=DEPTH_S8, stencil_base=s8_stencil,
              clear_mask=0x2)),
        ("D16 MSAA rejected", 3,
         dict(depth_format=DEPTH_D16, samples=4, clear_mask=0x2,
              depth_base=d16_depth)),
        ("D16 misaligned depth base rejected", 1,
         dict(depth_format=DEPTH_D16, clear_mask=0x2,
              depth_base=d16_depth + 1)),
        ("D16 resolve rejected", 3,
         dict(depth_format=DEPTH_D16, resolve_depth_mode=RESOLVE_MIN)),
        ("reserved depth format 6 rejected", 3,
         dict(depth_format=6, clear_mask=0x2)),
        ("reserved depth format 7 rejected", 3,
         dict(depth_format=7, clear_mask=0x2)),
    ]
    for label, fault, kw in newfmt_neg:
        args = dict(width=8, height=4, frag_base=0, fragments=[],
                    frag_count=0, depth_base=d16_depth,
                    stencil_base=s8_stencil)
        args.update(kw)
        jobs.append(Job(label=label, **args))

    # ---- Bounded float blend + 8/16-byte secondary MRT (two-line record) ----
    # Line 1 carries one 16-byte source slot per target. Fragment records use
    # the disjoint 0xE800..0x10000 window and colour destinations the free
    # 0x1B000..0x1C000 window so every job operates on pre-seeded finite data.
    import struct as _struct

    def _f32b(x):
        return _struct.unpack("<I", _struct.pack("<f", x))[0]

    def _f32slot(r, g, b, a):
        return (_f32b(r) | (_f32b(g) << 32) | (_f32b(b) << 64) |
                (_f32b(a) << 96))

    float_frag = 0xE800

    def alloc_float_frags(n):
        nonlocal float_frag
        b = float_frag
        float_frag += ((n * 128 + 63) // 64) * 64
        return b

    float_color = 0x1B000

    def next_float_color():
        nonlocal float_color
        b = float_color
        float_color += 0x200
        return b

    def seed_rgba16f(base, pixels):
        off = base
        for r, g, b_, a in pixels:
            mem[off:off + 8] = _struct.pack("<4e", r, g, b_, a)
            off += 8

    def seed_r32f(base, pixels):
        off = base
        for (r,) in pixels:
            mem[off:off + 4] = _struct.pack("<f", r)
            off += 4

    def seed_r16g16f(base, pixels):
        off = base
        for r, g in pixels:
            mem[off:off + 4] = _struct.pack("<2e", r, g)
            off += 4

    def seed_rgba32f(base, pixels):
        off = base
        for r, g, b_, a in pixels:
            mem[off:off + 16] = _struct.pack("<4f", r, g, b_, a)
            off += 16

    # 1. RGBA16F legacy src-alpha blend (binary32 blend, RNE half encode).
    fb = next_float_color()
    seed_rgba16f(fb, [(0.25, 0.5, 0.5, 1.0)] * 8)
    jobs.append(Job(
        label="RGBA16F legacy src-alpha blend",
        frag_base=alloc_float_frags(2),
        fragments=[
            Fragment(0, 0,
                     ext_slots=(_f32slot(0.5, 0.25, 0.75, 0.5), 0, 0, 0)),
            Fragment(2, 1,
                     ext_slots=(_f32slot(0.25, 0.5, 0.125, 0.75), 0, 0, 0)),
        ],
        width=4, height=2, color_base=fb,
        color_format=COLOR_RGBA16_SFLOAT, blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF,
    ))

    # 2. RGBA32F extended generic factors (SRC_COLOR / ONE_MINUS_SRC_COLOR,
    # alpha ONE / ONE) with unbounded float results.
    fb = next_float_color()
    seed_rgba32f(fb, [(-0.25, 0.5, 1.5, 0.5)] * 8)
    jobs.append(Job(
        label="RGBA32F generic extended blend",
        frag_base=alloc_float_frags(2),
        fragments=[
            Fragment(1, 0,
                     ext_slots=(_f32slot(0.5, 0.25, 0.5, 0.5), 0, 0, 0)),
            Fragment(3, 1,
                     ext_slots=(_f32slot(0.125, 0.75, 0.25, 0.25),
                                0, 0, 0)),
        ],
        width=4, height=2, color_base=fb,
        color_format=COLOR_RGBA32F, write_mask=0xF,
        blend_ext=(pack_blend_ext(sf=2, df=3, saf=1, daf=1), 0, 0, 0),
    ))

    # 3. R32F no-alpha target uses shader alpha (slot A) for SRC_ALPHA.
    fb = next_float_color()
    seed_r32f(fb, [(0.25,), (0.5,), (0.75,), (-0.5,),
                   (0.125,), (1.0,), (0.0,), (2.0,)])
    jobs.append(Job(
        label="R32F SRC_ALPHA blend with shader alpha",
        frag_base=alloc_float_frags(2),
        fragments=[
            Fragment(0, 0, ext_slots=(_f32slot(0.5, 0, 0, 0.5), 0, 0, 0)),
            Fragment(3, 1, ext_slots=(_f32slot(0.25, 0, 0, 0.25), 0, 0, 0)),
        ],
        width=4, height=2, color_base=fb,
        color_format=COLOR_R32_SFLOAT, write_mask=0x1,
        blend_ext=(pack_blend_ext(sf=6, df=7, saf=6, daf=7), 0, 0, 0),
    ))

    # 4. R16G16F legacy src-dst subtract produces negative unbounded values.
    fb = next_float_color()
    seed_r16g16f(fb, [(0.5, 0.75), (0.25, 0.5), (1.0, 0.0), (0.0, 1.0),
                      (0.5, 0.5), (0.75, 0.25), (0.0, 0.0), (0.5, 0.0)])
    jobs.append(Job(
        label="R16G16F legacy subtract blend",
        frag_base=alloc_float_frags(2),
        fragments=[
            Fragment(0, 0, ext_slots=(_f32slot(0.75, 0.25, 0, 1.0),
                                      0, 0, 0)),
            Fragment(2, 1, ext_slots=(_f32slot(0.25, 0.5, 0, 1.0),
                                      0, 0, 0)),
        ],
        width=4, height=2, color_base=fb,
        color_format=COLOR_R16G16_SFLOAT, write_mask=0x3,
        blend_mode=BLEND_REVERSE_SUBTRACT,
    ))

    # 5. RGBA8 + RGBA32F secondary MRT replace (16-byte secondary slot).
    fb = next_float_color()
    for i in range(8):
        mem[fb + 4 * i:fb + 4 * i + 4] = rgba(0x20, 0x30, 0x40, 0xFF).to_bytes(4, "little")
    seed_rgba32f(fb + 0x100, [(1.0, -2.0, 0.5, 4.0)] * 8)
    jobs.append(Job(
        label="MRT RGBA8 + RGBA32F secondary replace",
        frag_base=alloc_float_frags(2),
        fragments=[
            Fragment(0, 0, color=rgba(0x80, 0x90, 0xA0, 0x80),
                     ext_slots=(0, _f32slot(2.5, -1.25, 3.0, 0.5), 0, 0)),
            Fragment(1, 1, color=rgba(0x10, 0x20, 0x30, 0x40),
                     ext_slots=(0, _f32slot(-4.0, 8.0, 0.25, 1.5), 0, 0)),
        ],
        width=4, height=2, color_base=fb, color_count=2,
        color_base1=fb + 0x100, color_format=COLOR_RGBA8,
        color_format1=COLOR_RGBA32F, write_mask=0xF, write_mask1=0xF,
    ))

    # 6. RGBA8 + RGBA16F secondary MRT with per-target blend.
    fb = next_float_color()
    for i in range(8):
        mem[fb + 4 * i:fb + 4 * i + 4] = rgba(0x40, 0x50, 0x60, 0xFF).to_bytes(4, "little")
    seed_rgba16f(fb + 0x100, [(0.25, 0.5, 0.5, 1.0)] * 8)
    jobs.append(Job(
        label="MRT RGBA8 + RGBA16F secondary blend",
        frag_base=alloc_float_frags(2),
        fragments=[
            Fragment(0, 0, color=rgba(0xC0, 0x80, 0x20, 0x80),
                     ext_slots=(0, _f32slot(0.5, 0.25, 0.75, 0.5), 0, 0)),
            Fragment(3, 1, color=rgba(0x30, 0x60, 0x90, 0x40),
                     ext_slots=(0, _f32slot(0.25, 0.5, 0.125, 0.75), 0, 0)),
        ],
        width=4, height=2, color_base=fb, color_count=2,
        color_base1=fb + 0x100, color_format=COLOR_RGBA8,
        color_format1=COLOR_RGBA16_SFLOAT, write_mask=0xF, write_mask1=0xF,
        blend_mode=BLEND_NONE, blend_mode1=BLEND_SRC_ALPHA,
    ))

    # 7. RGBA8 primary + RGBA16_UNORM secondary (legacy code 3 wide source).
    fb = next_float_color()
    for i in range(8):
        mem[fb + 4 * i:fb + 4 * i + 4] = rgba(0x11, 0x22, 0x33, 0xFF).to_bytes(4, "little")
    for i in range(8):
        mem[fb + 0x100 + 8 * i:fb + 0x100 + 8 * i + 8] = _struct.pack(
            "<4H", 0x1111, 0x2222, 0x3333, 0x4444)
    jobs.append(Job(
        label="MRT RGBA8 + RGBA16_UNORM secondary replace",
        frag_base=alloc_float_frags(2),
        fragments=[
            Fragment(0, 0, color=rgba(0x77, 0x88, 0x99, 0xAA),
                     ext_slots=(0, 0x200040003000A000, 0, 0)),
            Fragment(2, 1, color=rgba(0x10, 0x20, 0x30, 0x40),
                     ext_slots=(0, 0x4000300020001000, 0, 0)),
        ],
        width=4, height=2, color_base=fb, color_count=2,
        color_base1=fb + 0x100, color_format=COLOR_RGBA8,
        color_format1=COLOR_RGBA16, write_mask=0xF, write_mask1=0xF,
    ))

    # 8. Two RGBA32F targets (1x line-1 slots for both targets).
    fb = next_float_color()
    seed_rgba32f(fb, [(0.0, 0.0, 0.0, 0.0)] * 8)
    seed_rgba32f(fb + 0x100, [(0.0, 0.0, 0.0, 0.0)] * 8)
    jobs.append(Job(
        label="MRT two RGBA32F targets replace",
        frag_base=alloc_float_frags(2),
        fragments=[
            Fragment(0, 0,
                     ext_slots=(_f32slot(1.0, 2.0, 3.0, 4.0),
                                _f32slot(-1.0, 0.5, 0.25, 8.0), 0, 0)),
            Fragment(1, 1,
                     ext_slots=(_f32slot(5.0, -6.0, 7.0, 8.0),
                                _f32slot(0.125, 0.25, 0.5, 1.0), 0, 0)),
        ],
        width=4, height=2, color_base=fb, color_count=2,
        color_base1=fb + 0x100, color_format=COLOR_RGBA32F,
        color_format1=COLOR_RGBA32F, write_mask=0xF, write_mask1=0xF,
    ))

    # 9. Float-blend / secondary-wide negative matrix (fault 3, no writes).
    fb = next_float_color()
    jobs.append(Job(
        label="RGBA16F MSAA blend rejected",
        frag_base=0, fragments=[], frag_count=0, width=2, height=1,
        color_base=fb, color_format=COLOR_RGBA16_SFLOAT,
        blend_mode=BLEND_SRC_ALPHA, samples=4,
    ))
    fb = next_float_color()
    jobs.append(Job(
        label="RGBA32F dual-source blend factor rejected",
        frag_base=alloc_float_frags(1), width=1, height=1,
        fragments=[Fragment(0, 0, ext_slots=(_f32slot(1, 1, 1, 1),
                                             0, 0, 0))],
        color_base=fb, color_format=COLOR_RGBA32F, write_mask=0xF,
        blend_ext=(pack_blend_ext(sf=15, df=7, saf=17, daf=7), 0, 0, 0),
    ))
    fb = next_float_color()
    jobs.append(Job(
        label="secondary 8-byte target with MSAA rejected",
        frag_base=0, fragments=[], frag_count=0, width=2, height=1,
        color_base=fb, color_count=2, color_base1=fb + 0x100,
        color_format=COLOR_RGBA8, color_format1=COLOR_RGBA16_SFLOAT,
        samples=4, write_mask1=0xF,
    ))
    fb = next_float_color()
    jobs.append(Job(
        label="batched clear with secondary 8-byte target rejected",
        frag_base=0, fragments=[], frag_count=0, width=2, height=1,
        color_base=fb, color_count=2, color_base1=fb + 0x100,
        color_format=COLOR_RGBA8, color_format1=COLOR_RGBA16_SFLOAT,
        clear_mask=0x1, clear_color0=0x12345678, write_mask1=0xF,
    ))

    return jobs


def elaborate() -> None:
    print("[rop] elaborating ROP.sv")
    subprocess.check_call(
        [os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
         "runMain aurora.ROPGen build/rop/rtl"],
        cwd=ROOT,
    )


def build_sim() -> None:
    print("[rop] building Verilator model")
    jobs = os.environ.get("JOBS", "2")
    cmd = (
        f"source scripts/env.sh && exec verilator --cc --exe --build -O1 -j {jobs} "
        "--top-module ROP -Mdir hw/build/rop/obj_dir -o rop_sim "
        "-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE "
        "-Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN "
        "hw/build/rop/rtl/ROP.sv tests/rop/tb_rop.cpp"
    )
    subprocess.check_call(["bash", "-c", cmd], cwd=ROOT)


def scenario_line(cfg: RopConfig) -> str:
    words = tuple(getattr(cfg, "blend_ext", (0, 0, 0, 0)))
    word0 = (words[0] if len(words) > 0 and words[0] else cfg.blend_mode)
    word1 = (words[1] if len(words) > 1 and words[1]
             else getattr(cfg, "blend_mode1", 0))
    word2 = (words[2] if len(words) > 2 and words[2]
             else getattr(cfg, "blend_mode2", 0))
    word3 = (words[3] if len(words) > 3 and words[3]
             else getattr(cfg, "blend_mode3", 0))
    bm0 = (int(word0) & 0xFFFFFFFF) | ((int(cfg.blend_const0) & 0xFFFFFFFF) << 32)
    bm1 = (int(word1) & 0xFFFFFFFF) | ((int(cfg.blend_const1) & 0xFFFFFFFF) << 32)
    fields = [
        cfg.frag_base, cfg.color_base, cfg.depth_base, cfg.frag_count,
        cfg.width, cfg.height, int(cfg.depth_enable), int(cfg.depth_write),
        cfg.depth_func, bm0, cfg.write_mask,
        cfg.color_format, cfg.depth_format, int(cfg.stencil_enable),
        cfg.stencil_func, cfg.stencil_ref, cfg.stencil_read_mask,
        cfg.stencil_write_mask, cfg.stencil_sfail, cfg.stencil_zfail,
        cfg.stencil_zpass, cfg.stencil_base, cfg.clear_mask,
        cfg.clear_color0, cfg.clear_color1, cfg.clear_depth,
        cfg.clear_stencil,
        # MSAA contract: samples, sample mask, resolve base and enable.
        # Keep the token positions in sync with tb_rop.cpp and sim/main.cpp.
        cfg.samples, cfg.sample_mask, cfg.resolve_base,
        int(cfg.resolve_enable),
        int(cfg.early_z), cfg.count_out,
        int(cfg.depth_bounds_enable), cfg.depth_bounds_min,
        cfg.depth_bounds_max, cfg.depth_bias, int(cfg.hiz_enable),
        0, 0, 0, 0, 0, 0, int(cfg.query_addr),
        cfg.resolve_depth_mode, cfg.resolve_stencil_mode,
        cfg.resolve_depth_base, cfg.resolve_stencil_base,
        int(getattr(cfg, "alpha_to_coverage", False)),
        int(getattr(cfg, "alpha_to_one", False)),
        int(getattr(cfg, "wide_mode", 0)),
        int(getattr(cfg, "wide_group", 0)),
        int(getattr(cfg, "wide3_mode", 0)),
        int(getattr(cfg, "wide4_mode", 0)),
        int(getattr(cfg, "color_count", 1)),
        0, 0, 0, 0,
        int(getattr(cfg, "color_base1", 0)),
        int(getattr(cfg, "write_mask1", 0xF)),
        int(getattr(cfg, "wide4_normal_mode", 0)),
        int(getattr(cfg, "wide4_reserved_bits", 0)),
        int(getattr(cfg, "color_base2", 0)),
        int(getattr(cfg, "color_base3", 0)),
        int(getattr(cfg, "color_format1", 0)),
        int(getattr(cfg, "color_format2", 0)),
        int(getattr(cfg, "color_format3", 0)),
        bm1, word2, word3,
        int(getattr(cfg, "write_mask2", 0xF)),
        int(getattr(cfg, "write_mask3", 0xF)),
        0, 0, 0, 0, 0, 0, 0, 0,
        int(getattr(cfg, "clear_color0_hi", 0)),
        int(getattr(cfg, "clear_color1_hi", 0)),
    ]
    return "job " + " ".join(str(int(v)) for v in fields)


def run() -> int:
    if not (os.path.exists(SIM) and os.path.exists(os.path.join(RTL_DIR, "ROP.sv"))):
        print("[rop] simulator missing, building")
        elaborate()
        build_sim()

    mem = initial_memory()
    jobs = build_jobs(mem)
    for job in jobs:
        if job.samples >= 4:
            for i, frag in enumerate(job.fragments):
                base = job.frag_base + i * 128
                mem[base:base + 128] = frag.msaa_record(job.samples)
        else:
            write_fragments(mem, job.frag_base, job.fragments,
                            ext_src=ext_src_mode(job.config()))
    open(IMAGE, "wb").write(mem)

    lines = [f"image {IMAGE}"]
    for i, job in enumerate(jobs):
        lines.append(scenario_line(job.config()))
        lines.append(f"dump {DUMP.format(i)}")
    open(SCENARIO, "w").write("\n".join(lines) + "\n")

    print("[rop] running", SIM)
    proc = subprocess.run([SIM, "--scenario", SCENARIO], cwd=ROOT,
                          capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        print(f"[rop] simulator exited {proc.returncode}")
        return 1

    reported = {}
    for line in proc.stdout.splitlines():
        m = re.match(
            r"job (\d+) passed=(\d+) fault=(\d+) cleared=(\d+) lines=(\d+) "
            r"cycles=(\d+) ez=(\d+)/(\d+)/(\d+) ezcycles=(\d+) "
            r"hz=(\d+)/(\d+)/(\d+)/(\d+) "
            r"hz1=(\d+)/(\d+) hz2=(\d+)/(\d+) hzl=(\d+)", line)
        if m:
            reported[int(m.group(1))] = tuple(int(m.group(k)) for k in range(2, 20))

    expected = bytearray(mem)
    failures = 0
    total_cycles = 0
    for i, job in enumerate(jobs):
        cfg = job.config()
        result = run_rop(expected, cfg)
        if i not in reported:
            print(f"[rop] job {i} ({job.label}): no result from simulator")
            failures += 1
            continue
        passed, fault, cleared, lines_out, cycles = reported[i][:5]
        z_tested, z_rejected, z_shaded = reported[i][5:8]
        hz_tiles, hz_rej, hz_skip, hz_cycles = reported[i][9:13]
        hz_l1_tiles, hz_l1_rej = reported[i][13:15]
        hz_l2_tiles, hz_l2_rej = reported[i][15:17]
        hz_levels = reported[i][17]
        want = (result.passed, result.fault, result.cleared, result.clear_lines)
        ok = (passed, fault, cleared, lines_out) == want
        if cfg.early_z:
            ok = ok and (z_tested, z_rejected, z_shaded) == (
                result.z_tested, result.z_rejected, result.z_shaded)
            if not ok:
                print(f"[rop] job {i} ({job.label}): early-Z counters "
                      f"{z_tested}/{z_rejected}/{z_shaded} want "
                      f"{result.z_tested}/{result.z_rejected}/{result.z_shaded}")
        if cfg.hiz_enable:
            ok = ok and (hz_tiles, hz_rej, hz_skip) == (
                result.hz_tiles, result.hz_tiles_rejected,
                result.hz_frags_skipped)
            if not ok:
                print(f"[rop] job {i} ({job.label}): Hi-Z counters "
                      f"{hz_tiles}/{hz_rej}/{hz_skip} want "
                      f"{result.hz_tiles}/{result.hz_tiles_rejected}/"
                      f"{result.hz_frags_skipped}")
            lv_ok = (hz_l1_tiles, hz_l1_rej, hz_l2_tiles, hz_l2_rej,
                     hz_levels) == (
                result.hz_l1_tiles, result.hz_l1_tiles_rejected,
                result.hz_l2_tiles, result.hz_l2_tiles_rejected,
                result.hz_levels)
            if not lv_ok:
                print(f"[rop] job {i} ({job.label}): Hi-Z level counters "
                      f"{hz_l1_tiles}/{hz_l1_rej}/{hz_l2_tiles}/{hz_l2_rej}/"
                      f"{hz_levels} want {result.hz_l1_tiles}/"
                      f"{result.hz_l1_tiles_rejected}/{result.hz_l2_tiles}/"
                      f"{result.hz_l2_tiles_rejected}/{result.hz_levels}")
            ok = ok and lv_ok
        actual_mem = open(DUMP.format(i), "rb").read() if os.path.exists(DUMP.format(i)) else b""
        mem_ok = actual_mem == bytes(expected)
        detail = ""
        if not ok:
            detail += (f" got passed/fault/cleared/lines"
                       f" {passed}/{fault}/{cleared}/{lines_out}"
                       f" want {want[0]}/{want[1]}/{want[2]}/{want[3]}")
        if not mem_ok:
            if len(actual_mem) != len(expected):
                detail += f" dump size {len(actual_mem)} != {len(expected)}"
            else:
                for off, (a, e) in enumerate(zip(actual_mem, expected)):
                    if a != e:
                        detail += (f" first diff @0x{off:04x}: got 0x{a:02x}"
                                   f" want 0x{e:02x}")
                        break
        status = "PASS" if ok and mem_ok else "FAIL"
        print(f"[rop] job {i} ({job.label}): {status}{detail}")
        if not (ok and mem_ok):
            failures += 1

    frag_cycles = 0
    clear_cycles = 0
    frags = 0
    clear_pixels = 0
    for i, job in enumerate(jobs):
        if i not in reported:
            continue
        cycles = reported[i][4]
        if job.clear_mask:
            clear_cycles += cycles
            clear_pixels += job.width * job.height
        else:
            frag_cycles += cycles
            frags += 0 if job.frag_count == 0 else len(job.fragments)
    total_cycles = frag_cycles + clear_cycles
    print(f"[rop] {len(jobs) - failures}/{len(jobs)} jobs matched the reference model"
          f" ({total_cycles} ROP cycles: {frags} fragment-path fragments in"
          f" {frag_cycles} cycles, {clear_pixels} clear target-pixels in"
          f" {clear_cycles} cycles)")
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Randomised differential check: one fresh image + job per simulator run.
# ---------------------------------------------------------------------------
def random_differential(trials: int, seed: int = 0x5EED) -> int:
    rng = random.Random(seed)
    image = os.path.join(BUILD, "rop_rand_image.bin")
    dump = os.path.join(BUILD, "rop_rand_dump.bin")
    scenario = os.path.join(BUILD, "rop_rand_scenario.txt")
    failures = 0
    for trial in range(trials):
        mem = bytearray(rng.getrandbits(8) for _ in range(MEM_BYTES))
        width = rng.randint(1, 32)
        height = rng.randint(1, 16)
        if width * height > 400:
            height = max(1, 400 // width)
        color_format = rng.randrange(4)
        depth_format = rng.choice([DEPTH_D24, DEPTH_D24S8, DEPTH_D32])
        samples = rng.choice([1, 4, 8])
        sample_mask = ((1 << samples) - 1) & rng.randrange(1 << samples)
        if sample_mask == 0:
            sample_mask = 1 << rng.randrange(samples)
        stencil_enable = depth_format != DEPTH_D24 and rng.random() < 0.5
        clear_mask = 0
        if rng.random() < 0.12:
            clear_mask = rng.randint(1, 7 if depth_format != DEPTH_D24 else 5)
        early_z = (not clear_mask) and rng.random() < 0.5
        depth_enable = rng.random() < 0.7 or (early_z and rng.random() < 0.8)
        depth_write = (not early_z) and rng.random() < 0.5
        if early_z:
            depth_func = rng.choice([DEPTH_LESS, DEPTH_LEQUAL, DEPTH_ALWAYS,
                                     DEPTH_GREATER, DEPTH_GEQUAL, DEPTH_EQUAL,
                                     DEPTH_NOTEQUAL, DEPTH_NEVER])
        else:
            depth_func = rng.randrange(8)
        stencil_func = rng.randrange(8)
        stencil_ref = rng.randrange(256)
        stencil_read_mask = rng.randrange(256)
        stencil_write_mask = rng.randrange(256)
        stencil_sfail = rng.randrange(8)
        stencil_zfail = rng.randrange(8)
        stencil_zpass = rng.randrange(8)
        # Bias early-Z trials toward the invariant stencil encodings so both
        # stencil-aware exact early-Z and stencil-aware Hi-Z are exercised;
        # mutating stencil states still occur and must fault loudly.
        if early_z and stencil_enable and rng.random() < 0.65:
            if rng.random() < 0.5:
                stencil_write_mask = 0
            else:
                stencil_sfail = STENCIL_KEEP
                stencil_zfail = STENCIL_KEEP
                stencil_zpass = STENCIL_KEEP
        stencil_ok = (not stencil_enable or stencil_write_mask == 0 or
                      (stencil_sfail == STENCIL_KEEP and
                       stencil_zfail == STENCIL_KEEP and
                       stencil_zpass == STENCIL_KEEP))
        hiz_enable = (early_z and depth_enable and not depth_write and
                      stencil_ok and
                      depth_func in (DEPTH_LESS, DEPTH_LEQUAL,
                                     DEPTH_GREATER, DEPTH_GEQUAL) and
                      rng.random() < 0.45)
        bounds_enable = early_z and rng.random() < 0.2
        bounds_min = rng.randrange(0x100000) if bounds_enable else 0
        bounds_max = (bounds_min + rng.randrange(0x100000)
                      if bounds_enable else 0xFFFFFFFF)
        depth_bias = (rng.randint(-256, 256) if early_z and
                      rng.random() < 0.3 else 0)
        frags = []
        if not clear_mask:
            for _ in range(rng.randint(0, 6)):
                if rng.random() < 0.1:
                    x = width + rng.randint(0, 4)
                    y = height + rng.randint(0, 4)
                else:
                    x = rng.randrange(width)
                    y = rng.randrange(height)
                if samples >= 4:
                    depths = tuple(rng.getrandbits(32)
                                   for _ in range(samples))
                    frags.append(Fragment(
                        x, y, rng.getrandbits(32), rng.getrandbits(32),
                        rng.getrandbits(32), rng.getrandbits(32),
                        rng.getrandbits(32), rng.getrandbits(64),
                        coverage=rng.randrange(1 << samples),
                        sample_depths=depths))
                else:
                    frags.append(Fragment(
                        x, y, rng.getrandbits(32), rng.getrandbits(32),
                        rng.getrandbits(32), rng.getrandbits(32),
                        rng.getrandbits(32), rng.getrandbits(64)))
        if samples >= 4:
            for i, frag in enumerate(frags):
                base = FRAG_BASE + i * 128
                mem[base:base + 128] = frag.msaa_record(samples)
        else:
            write_fragments(mem, FRAG_BASE, frags)
        cfg = RopConfig(
            frag_base=FRAG_BASE, color_base=COLOR_BASE, depth_base=DEPTH_BASE,
            frag_count=len(frags), width=width, height=height,
            depth_enable=depth_enable, depth_write=depth_write,
            depth_func=depth_func, blend_mode=rng.randrange(9),
            write_mask=rng.randrange(16),
            color_format=color_format, depth_format=depth_format,
            stencil_enable=stencil_enable,
            stencil_func=stencil_func, stencil_ref=stencil_ref,
            stencil_read_mask=stencil_read_mask,
            stencil_write_mask=stencil_write_mask,
            stencil_sfail=stencil_sfail, stencil_zfail=stencil_zfail,
            stencil_zpass=stencil_zpass, stencil_base=STENCIL_BASE,
            clear_mask=clear_mask,
            clear_color0=rng.getrandbits(32),
            clear_color1=rng.getrandbits(32),
            clear_depth=rng.getrandbits(32),
            clear_stencil=rng.randrange(256),
            samples=samples, sample_mask=sample_mask,
            early_z=early_z,
            depth_bounds_enable=bounds_enable,
            depth_bounds_min=bounds_min, depth_bounds_max=bounds_max,
            depth_bias=depth_bias, hiz_enable=hiz_enable,
        )
        open(image, "wb").write(mem)
        open(scenario, "w").write(
            f"image {image}\n"
            f"{scenario_line(cfg)}\n"
            f"dump {dump}\n"
        )
        proc = subprocess.run([SIM, "--scenario", scenario], cwd=ROOT,
                              capture_output=True, text=True)
        m = re.search(
            r"job 0 passed=(\d+) fault=(\d+) cleared=(\d+) lines=(\d+) "
            r"cycles=(\d+) ez=(\d+)/(\d+)/(\d+) ezcycles=(\d+) "
            r"hz=(\d+)/(\d+)/(\d+)/(\d+) "
            r"hz1=(\d+)/(\d+) hz2=(\d+)/(\d+) hzl=(\d+)",
            proc.stdout)
        if proc.returncode != 0 or m is None:
            print(f"[rop] random trial {trial}: simulator failed ({proc.returncode})")
            failures += 1
            continue
        got = tuple(int(m.group(k)) for k in range(1, 19))
        expected = run_rop(mem, cfg)
        ok = got[:4] == (expected.passed, expected.fault, expected.cleared,
                         expected.clear_lines)
        if cfg.early_z:
            ok = ok and got[5:8] == (expected.z_tested,
                                     expected.z_rejected,
                                     expected.z_shaded)
        if cfg.hiz_enable:
            ok = ok and (
                (got[9], got[10], got[11]) ==
                (expected.hz_tiles, expected.hz_tiles_rejected,
                 expected.hz_frags_skipped) and
                got[13:18] ==
                (expected.hz_l1_tiles, expected.hz_l1_tiles_rejected,
                 expected.hz_l2_tiles, expected.hz_l2_tiles_rejected,
                 expected.hz_levels))
        detail = f" got={got[:4]} ez={got[5:8]} hz={got[9:13]}/{got[13:18]}" \
            if not ok else ""
        actual = open(dump, "rb").read()
        if actual != bytes(mem):
            for off, (a, e) in enumerate(zip(actual, mem)):
                if a != e:
                    detail += f" first diff @0x{off:04x}: got 0x{a:02x} want 0x{e:02x}"
                    break
        if detail:
            print(f"[rop] random trial {trial} (w={width} h={height} "
                  f"s={samples} mask=0x{sample_mask:x} "
                  f"fmt={cfg.color_format}/{cfg.depth_format} "
                  f"de={cfg.depth_enable} dw={cfg.depth_write} "
                  f"df={cfg.depth_func} bm={cfg.blend_mode} wm={cfg.write_mask} "
                  f"st={cfg.stencil_enable} clr={cfg.clear_mask} "
                  f"ez={cfg.early_z} hz={cfg.hiz_enable} n={cfg.frag_count}): "
                  f"FAIL{detail}")
            failures += 1
    print(f"[rop] random differential: {trials - failures}/{trials} jobs matched")
    return 0 if failures == 0 else 1

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-rtl", action="store_true", help="reuse hw/build/rop/rtl/ROP.sv")
    ap.add_argument("--skip-build", action="store_true", help="reuse the Verilator binary")
    ap.add_argument("--random", type=int, default=0,
                    help="extra randomised differential jobs (seeded)")
    ap.add_argument("--seed", type=int, default=0x5EED)
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)
    if not args.skip_rtl:
        elaborate()
    if not args.skip_build:
        build_sim()
    rc = run()
    if rc == 0 and args.random:
        rc = random_differential(args.random, args.seed)
    return rc


if __name__ == "__main__":
    sys.exit(main())
