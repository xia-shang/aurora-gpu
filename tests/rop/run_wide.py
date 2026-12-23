#!/usr/bin/env python3
"""G6.5j opt-in wide ROP profile standalone RTL differential.

Builds the ROP with ``AURORA_ROP_WIDE=1`` into ``hw/build/rop-wide`` (a
separate directory so the default bench is untouched), drives ``ROP.sv``
through ``tests/rop/tb_rop.cpp`` and compares every job against the
independent model in ``tests/test_rop_model.py``. Each job runs from a fresh
image, so mode-0 (serial), mode-1/group-0 (pair) and mode-1/group-1 (quad)
versions of the same job are byte-exact and the reported cycles give the
deterministic throughput delta. Wide pair counters (jobs, fast jobs, pairs,
dual-lane fragments, fallback, hazards, collisions and colour-mask skips) and
quad counters (fast jobs, quads, quad fragments, fallback, hazard quads and
collisions) are checked on the RTL ports. G6.5j.4c extends ROP_WIDE4_CTL
bits[3:2] with bounded 2/4-lane 8x MSAA single-target normal-fragment
grouping sharing the same ten wide4 counters, plus reserved/conflict faults.

Usage: python3 tests/rop/run_wide.py [--skip-build] [--skip-rtl]
"""

from __future__ import annotations

import argparse
import os
import random
import re
import struct
import subprocess
import sys
from dataclasses import dataclass, replace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_rop_model import (  # noqa: E402
    BLEND_ADDITIVE,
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
    DEPTH_LESS,
    DEPTH_LEQUAL,
    DEPTH_GREATER,
    DEPTH_GEQUAL,
    FAULT_OUT_OF_RANGE,
    FAULT_UNSUPPORTED,
    STENCIL_ALWAYS,
    STENCIL_EQUAL,
    STENCIL_GEQUAL,
    STENCIL_INCR_SAT,
    STENCIL_KEEP,
    STENCIL_REPLACE,
    Fragment,
    RopConfig,
    rgba,
    rgba16,
    rgb10a2,
    run_rop,
    write_fragments,
)

MEM_BYTES = 2048 * 64
BUILD = os.path.join(ROOT, "hw", "build", "rop-wide")
RTL_DIR = os.path.join(BUILD, "rtl")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "rop_sim")
SCENARIO = os.path.join(BUILD, "wide_scenario.txt")

FRAG_BASE = 0x0000
COLOR_BASE = 0x4000
DEPTH_BASE = 0x10000
STENCIL_BASE = 0x14000
QUERY_ADDR = 0x1F008
W3_COUNT = 0x1F180
W4_COUNT = 0x1F200


@dataclass
class Case:
    label: str
    fragments: list[Fragment]
    wide_mode: int = 0
    wide_group: int = 0
    wide3_mode: int = 0
    wide4_mode: int = 0
    wide4_normal_mode: int = 0
    wide4_reserved_bits: int = 0
    compare_wide: bool = False   # compare against matching mode-0 job
    expect_wide: tuple | None = None  # jobs,fast,pairs,fastfrags,fallback,hazards,coll,skips
    expect_wide2: tuple | None = None  # fastjobs,quads,fastfrags,fallback,hazards,coll
    expect_wide3: tuple | None = None  # jobs,fastjobs,groups,fastfrags,passed,fallback,hazards,coll
    expect_wide4: tuple | None = None  # jobs,fastjobs,groups,fastfrags,passed,rejected,fallback,hazards,coll,hzskips
    auto_wide3: bool = False  # compute expected wide3 counters from model result
    auto_wide4: bool = False  # compute expected wide4 counters from model prefix results
    width: int = 16
    height: int = 8
    depth_enable: bool = False
    depth_write: bool = False
    depth_func: int = DEPTH_LESS
    blend_mode: int = BLEND_NONE
    write_mask: int = 0xF
    color_format: int = COLOR_RGBA8
    depth_format: int = DEPTH_D24
    stencil_enable: bool = False
    stencil_func: int = STENCIL_EQUAL
    stencil_ref: int = 0x40
    stencil_read_mask: int = 0xFF
    stencil_write_mask: int = 0xFF
    stencil_sfail: int = STENCIL_KEEP
    stencil_zfail: int = STENCIL_KEEP
    stencil_zpass: int = STENCIL_KEEP
    clear_mask: int = 0
    clear_color0: int = 0x11223344
    clear_depth: int = 0x123456
    clear_stencil: int = 0x5A
    samples: int = 1
    sample_mask: int = 0xFF
    color_count: int = 1
    init_depth_word: int | None = None
    init_stencil_byte: int | None = None
    resolve_base: int = 0x18000
    resolve_enable: bool = False
    resolve_depth_mode: int = 0
    resolve_stencil_mode: int = 0
    resolve_depth_base: int = 0x19000
    resolve_stencil_base: int = 0x1A000
    early_z: bool = False
    count_out: int = 0
    hiz_enable: bool = False
    query_addr: int = 0
    depth_bounds_enable: bool = False
    depth_bounds_min: int = 0
    depth_bounds_max: int = 0xFFFFFFFF
    depth_bias: int = 0
    alpha_to_coverage: bool = False
    alpha_to_one: bool = False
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
    clear_color0_1: int = 0
    clear_color0_2: int = 0
    clear_color0_3: int = 0
    resolve_base1: int = 0
    resolve_base2: int = 0
    resolve_base3: int = 0
    ext_blend_enable: bool = False
    ext_blend: tuple = ((0, 0, 0, 0, False),) * 4
    ext_const_color: int = 0xFFFFFFFF
    full_group_lanes: int = 0
    full_reserved: bool = False
    stencil_shadow: bool = False
    partial_enable: bool = False
    alias_check: bool = False
    partial_rect: int = 0
    resolve_sample_mask: int = 0
    skip_zero_resolve_base: bool = False
    expect_full: tuple | None = None

    def config(self) -> RopConfig:
        return RopConfig(
            frag_base=FRAG_BASE, color_base=COLOR_BASE,
            depth_base=DEPTH_BASE, frag_count=len(self.fragments),
            width=self.width, height=self.height,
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
            clear_depth=self.clear_depth, clear_stencil=self.clear_stencil,
            samples=self.samples, sample_mask=self.sample_mask,
            color_count=self.color_count,
            resolve_base=self.resolve_base, resolve_enable=self.resolve_enable,
            resolve_depth_mode=self.resolve_depth_mode,
            resolve_stencil_mode=self.resolve_stencil_mode,
            resolve_depth_base=self.resolve_depth_base,
            resolve_stencil_base=self.resolve_stencil_base,
            early_z=self.early_z, count_out=self.count_out,
            hiz_enable=self.hiz_enable, query_addr=self.query_addr,
            depth_bounds_enable=self.depth_bounds_enable,
            depth_bounds_min=self.depth_bounds_min,
            depth_bounds_max=self.depth_bounds_max,
            depth_bias=self.depth_bias,
            alpha_to_coverage=self.alpha_to_coverage,
            alpha_to_one=self.alpha_to_one,
            wide_mode=self.wide_mode,
            wide_group=self.wide_group, wide3_mode=self.wide3_mode,
            wide4_mode=self.wide4_mode,
            wide4_normal_mode=self.wide4_normal_mode,
            wide4_reserved_bits=self.wide4_reserved_bits,
            color_base1=self.color_base1, color_base2=self.color_base2,
            color_base3=self.color_base3,
            color_format1=self.color_format1,
            color_format2=self.color_format2,
            color_format3=self.color_format3,
            blend_mode1=self.blend_mode1, blend_mode2=self.blend_mode2,
            blend_mode3=self.blend_mode3,
            write_mask1=self.write_mask1, write_mask2=self.write_mask2,
            write_mask3=self.write_mask3,
            clear_color0_1=self.clear_color0_1,
            clear_color0_2=self.clear_color0_2,
            clear_color0_3=self.clear_color0_3,
            resolve_base1=self.resolve_base1,
            resolve_base2=self.resolve_base2,
            resolve_base3=self.resolve_base3,
            ext_blend_enable=self.ext_blend_enable,
            ext_blend=(tuple(self.ext_blend) +
                       ((0, 0, 0, 0, False),) * 4)[:4],
            ext_const_color=self.ext_const_color,
            full_group_lanes=self.full_group_lanes,
            full_reserved=self.full_reserved,
            stencil_shadow=self.stencil_shadow,
            partial_enable=self.partial_enable,
            alias_check=self.alias_check, partial_rect=self.partial_rect,
            resolve_sample_mask=self.resolve_sample_mask,
            skip_zero_resolve_base=self.skip_zero_resolve_base,
        )


def initial_memory() -> bytearray:
    mem = bytearray(MEM_BYTES)
    for i in range(MEM_BYTES // 4):
        struct.pack_into("<I", mem, i * 4,
                         ((i * 2654435761) ^ (i << 13)) & 0xFFFFFFFF)
    # Depth attachment: recognisable 24-bit values with varying top byte.
    for i in range(0x4000 // 4):
        struct.pack_into("<I", mem, DEPTH_BASE + i * 4,
                         ((0x80 + (i & 0x1F)) << 24) |
                         ((0x200000 + i * 104729) & 0xFFFFFF))
    for i in range(0x4000):
        mem[STENCIL_BASE + i] = (0x30 + i * 11) & 0xFF
    struct.pack_into("<Q", mem, QUERY_ADDR, 0x00000001FFFFFFFE)
    return mem


def make_cases() -> list[Case]:
    cases: list[Case] = []

    # Independent fragments on distinct depth/colour lines (no per-pair line
    # sharing): demonstrates dual-lane stage compression alone.
    indep_frags = [
        Fragment(0, 0, depth=0x100, color=rgba(10, 20, 30, 0x80)),
        Fragment(15, 7, depth=0x200, color=rgba(40, 50, 60, 0xC0)),
        Fragment(1, 1, depth=0x180, color=rgba(70, 80, 90, 0x40)),
        Fragment(14, 6, depth=0x280, color=rgba(100, 110, 120, 0xFF)),
        Fragment(2, 2, depth=0x1C0, color=rgba(130, 140, 150, 0x20)),
        Fragment(13, 5, depth=0x2C0, color=rgba(160, 170, 180, 0x60)),
        Fragment(3, 3, depth=0x240, color=rgba(190, 200, 210, 0xE0)),
        Fragment(12, 4, depth=0x340, color=rgba(220, 230, 240, 0x10)),
    ]
    kw = dict(depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
              blend_mode=BLEND_SRC_ALPHA, write_mask=0xF)
    cases.append(Case("indep_serial", indep_frags, wide_mode=0, **kw))
    cases.append(Case("indep_wide", indep_frags, wide_mode=1,
                      compare_wide=True,
                      expect_wide=(1, 1, 4, 8, 0, 0, 0, 0), **kw))

    # Same-line different-pixel pairs: the pair writes depth once and colour
    # once per pair instead of once per fragment.
    same_line_frags = [
        Fragment(x, 0, depth=0x180 + x * 3,
                 color=rgba(10 + x, 20 + x, 30 + x, 0x80))
        for x in range(8)
    ]
    cases.append(Case("same_line_serial", same_line_frags, wide_mode=0, **kw))
    cases.append(Case("same_line_wide", same_line_frags, wide_mode=1,
                      compare_wide=True,
                      expect_wide=(1, 1, 4, 8, 0, 4, 0, 0), **kw))

    # Same-pixel collisions with read-modify-write blends and depth writes.
    collide_frags = [
        Fragment(2, 1, depth=0x200, color=rgba(200, 10, 90, 0xC0)),
        Fragment(2, 1, depth=0x180, color=rgba(20, 240, 130, 0x40)),
        Fragment(2, 1, depth=0x1C0, color=rgba(50, 60, 70, 0x80)),
        Fragment(2, 1, depth=0x100, color=rgba(90, 100, 110, 0x20)),
        Fragment(2, 1, depth=0x280, color=rgba(15, 25, 35, 0xFF)),
        Fragment(2, 1, depth=0x080, color=rgba(45, 55, 65, 0x60)),
    ]
    ckw = dict(depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
               blend_mode=BLEND_ADDITIVE, write_mask=0xF)
    cases.append(Case("collision_serial", collide_frags, wide_mode=0, **ckw))
    cases.append(Case("collision_wide", collide_frags, wide_mode=1,
                      compare_wide=True,
                      expect_wide=(1, 1, 3, 6, 0, 3, 3, 0), **ckw))

    # D24S8 packed stencil + depth collisions and D32 separate stencil.
    st_frags = [
        Fragment(1, 1, depth=0x200, color=rgba(1, 2, 3, 4)),
        Fragment(1, 1, depth=0x180, color=rgba(5, 6, 7, 8)),
        Fragment(2, 1, depth=0x140, color=rgba(9, 10, 11, 12)),
        Fragment(2, 1, depth=0x100, color=rgba(13, 14, 15, 16)),
    ]
    skw = dict(depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
               stencil_enable=True, stencil_func=STENCIL_ALWAYS,
               stencil_ref=0x40, stencil_write_mask=0x7F,
               stencil_zpass=STENCIL_REPLACE, stencil_zfail=STENCIL_INCR_SAT,
               stencil_sfail=STENCIL_REPLACE, blend_mode=BLEND_SRC_ALPHA)
    for tag, dfmt in (("d24s8", DEPTH_D24S8), ("d32", DEPTH_D32)):
        cases.append(Case(f"stencil_{tag}_serial", st_frags, wide_mode=0,
                          depth_format=dfmt, **skw))
        cases.append(Case(f"stencil_{tag}_wide", st_frags, wide_mode=1,
                          depth_format=dfmt, compare_wide=True,
                          expect_wide=(1, 1, 2, 4, 0, 2, 2, 0), **skw))

    # Colour-format breadth on same-line/same-pixel pairs.
    for tag, cfmt, mode, extra, frags in (
        ("rgba8", COLOR_RGBA8, BLEND_MIN, {},
         [Fragment(x, 1, color=rgba(20 + x * 20, 30 + x, 40, 0xC0))
          for x in range(4)]),
        ("rgb10a2", COLOR_RGB10A2, BLEND_ADDITIVE, {},
         [Fragment(x, 1, color=rgb10a2(600 - x * 100, 200 + x * 100,
                                        900 - x * 50, 2))
          for x in range(4)]),
        ("srgb", COLOR_SRGB8A8, BLEND_SRC_ALPHA, {},
         [Fragment(x, 1, color=rgba(30 + x * 40, 200 - x * 20, 90, 0x80))
          for x in range(4)]),
        ("rgba16", COLOR_RGBA16, BLEND_SRC_ALPHA, {},
         [Fragment(1, 1, color64=rgba16(0x8000, 0x4000, 0x2000, 0xC000)),
          Fragment(1, 1, color64=rgba16(0x1234, 0x5678, 0x9ABC, 0x8000)),
          Fragment(2, 1, color64=rgba16(0xAAAA, 0x5555, 0x1111, 0xFFFF)),
          Fragment(2, 1, color64=rgba16(0x0102, 0x0304, 0x0506, 0x0708))]),
    ):
        kw = dict(color_format=cfmt, blend_mode=mode, write_mask=0xF)
        cases.append(Case(f"{tag}_serial", frags, wide_mode=0, **kw))
        cases.append(Case(f"{tag}_wide", frags, wide_mode=1, compare_wide=True,
                          **kw))

    # Odd tail: two dual-lane pairs plus one serialized fragment.
    odd_frags = [Fragment(x, 3, depth=0x150 + x, color=rgba(x * 9, 8, 7, 0x80))
                 for x in range(5)]
    okw = dict(depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
               blend_mode=BLEND_ADDITIVE)
    cases.append(Case("odd_tail_serial", odd_frags, wide_mode=0, **okw))
    cases.append(Case("odd_tail_wide", odd_frags, wide_mode=1,
                      compare_wide=True,
                      expect_wide=(1, 1, 2, 4, 1, 2, 0, 0), **okw))

    # Out-of-range second lane falls back to the serial path at the same
    # index, preserving the earlier fragment's effect and fault code 2.
    oor_frags = [Fragment(0, 0, color=rgba(9, 8, 7, 6)),
                 Fragment(16, 0, color=rgba(1, 1, 1, 1)),
                 Fragment(2, 0, color=rgba(2, 2, 2, 2))]
    cases.append(Case("oor_serial", oor_frags, wide_mode=0))
    cases.append(Case("oor_wide", oor_frags, wide_mode=1,
                      expect_wide=(1, 0, 0, 0, 1, 0, 0, 0)))

    # Query accumulation over wide pairs.
    q_frags = [Fragment(x, 2, color=rgba(x, 0, 0, 0xFF)) for x in range(4)]
    qkw = dict(query_addr=QUERY_ADDR)
    cases.append(Case("query_serial", q_frags, wide_mode=0, **qkw))
    cases.append(Case("query_wide", q_frags, wide_mode=1, compare_wide=True,
                      expect_wide=(1, 1, 2, 4, 0, 2, 0, 0),
                      **qkw))

    # Bounds/bias pair path.
    bb_frags = [Fragment(0, 1, depth=105, color=rgba(1, 2, 3, 4)),
                Fragment(1, 1, depth=105, color=rgba(5, 6, 7, 8)),
                Fragment(2, 1, depth=50, color=rgba(9, 10, 11, 12)),
                Fragment(3, 1, depth=50, color=rgba(13, 14, 15, 16))]
    bbkw = dict(depth_enable=True, depth_write=True, depth_func=DEPTH_ALWAYS,
                depth_bounds_enable=True, depth_bounds_min=100,
                depth_bounds_max=110, depth_bias=-5)
    cases.append(Case("bounds_bias_serial", bb_frags, wide_mode=0, **bbkw))
    cases.append(Case("bounds_bias_wide", bb_frags, wide_mode=1,
                      compare_wide=True,
                      expect_wide=(1, 1, 2, 4, 0, 2, 0, 0), **bbkw))

    # Lane 0 fails / lane 1 passes and both fail: colour lines are loaded only
    # for passing lanes and no unnecessary RMW is issued.
    lf_frags = [Fragment(0, 0, depth=0xFFFFFF, color=rgba(1, 2, 3, 4)),
                Fragment(15, 7, depth=0x000000, color=rgba(5, 6, 7, 8)),
                Fragment(1, 0, depth=0xFFFFFF, color=rgba(9, 10, 11, 12)),
                Fragment(14, 7, depth=0xFFFFFF, color=rgba(13, 14, 15, 16))]
    lfkw = dict(depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
                blend_mode=BLEND_ADDITIVE)
    cases.append(Case("lane_pass_mix_serial", lf_frags, wide_mode=0, **lfkw))
    cases.append(Case("lane_pass_mix_wide", lf_frags, wide_mode=1,
                      expect_wide=(1, 1, 2, 4, 0, 0, 0, 0), **lfkw))

    # Write mask zero skips colour RMW in the wide profile (MSAA falls back
    # to the serialized path but still uses the mask skip).
    zkw = dict(samples=4, sample_mask=0xF, depth_format=DEPTH_D24,
               depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
               write_mask=0)
    zfrags = [Fragment(1, 0, depth=0x40, color=rgba(5, 6, 7, 8),
                       coverage=0xF, sample_depths=(0x10, 0x20, 0x30, 0x40)),
              Fragment(2, 0, depth=0x40, color=rgba(9, 10, 11, 12),
                       coverage=0xF, sample_depths=(0x10, 0x20, 0x30, 0x40))]
    cases.append(Case("msaa_mask_serial", zfrags, wide_mode=0, **zkw))
    cases.append(Case("msaa_mask_wide", zfrags, wide_mode=1,
                      compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 2), **zkw))

    # Clear, early-Z and MSAA resolve jobs are ineligible for pairing and take
    # the exact serialized path with wide mode selected.
    clrkw = dict(clear_mask=0x6, depth_format=DEPTH_D24S8)
    cases.append(Case("clear_serial", [], wide_mode=0, **clrkw))
    cases.append(Case("clear_wide", [], wide_mode=1,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0), **clrkw))
    ekw = dict(depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
               early_z=True, count_out=0x1F100)
    efrags = [Fragment(x, 0, depth=0x100 + x * 10,
                       color=rgba(x, 0, 0, 0xFF)) for x in range(4)]
    cases.append(Case("earlyz_serial", efrags, wide_mode=0, **ekw))
    cases.append(Case("earlyz_wide", efrags, wide_mode=1,
                      expect_wide=(1, 0, 0, 0, 4, 0, 0, 0), **ekw))
    rkw = dict(samples=4, sample_mask=0xF, depth_format=DEPTH_D24,
               resolve_base=0x18000, resolve_enable=True)
    cases.append(Case("resolve_serial", [], wide_mode=0, **rkw))
    cases.append(Case("resolve_wide", [], wide_mode=1,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0), **rkw))

    # 4x MSAA coverage/stencil/resolve fallback in wide mode: the dual-lane
    # path is ineligible (samples=4) and the serialized path must produce the
    # exact per-sample colour/depth/stencil plus colour and depth/stencil
    # resolves byte-for-byte.
    mr_frags = [
        Fragment(1, 0, depth=0x100, color=rgba(0x10, 0x20, 0x30, 0xFF),
                 coverage=0x5,
                 sample_depths=(0x100, 0x180, 0x200, 0x280)),
        Fragment(1, 0, depth=0x080, color=rgba(0x80, 0x40, 0x20, 0x80),
                 coverage=0xA,
                 sample_depths=(0x100, 0x180, 0x200, 0x280)),
    ]
    mrkw = dict(samples=4, sample_mask=0xF, width=4, height=2,
                depth_format=DEPTH_D24S8, depth_enable=True, depth_write=True,
                depth_func=DEPTH_LESS, stencil_enable=True,
                stencil_func=STENCIL_ALWAYS, stencil_ref=0x5A,
                stencil_write_mask=0x7F, stencil_zpass=STENCIL_REPLACE,
                blend_mode=BLEND_SRC_ALPHA, resolve_base=0x18000,
                resolve_enable=True, resolve_depth_mode=2,
                resolve_stencil_mode=4, resolve_depth_base=0x19000,
                resolve_stencil_base=0x1A000)
    cases.append(Case("msaa_resolve_serial", mr_frags, wide_mode=0, **mrkw))
    cases.append(Case("msaa_resolve_wide", mr_frags, wide_mode=1,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 0), **mrkw))

    # Negative selector modes: fault 3 without memory changes.
    nfrags = [Fragment(0, 0, color=rgba(1, 2, 3, 4))]
    cases.append(Case("neg_mode2", nfrags, wide_mode=2))
    cases.append(Case("neg_mode3", nfrags, wide_mode=3))

    # ---- G6.5j continuation: opt-in 4-lane quad normal-fragment path ----
    # Independent 8 fragments (2 quads, no shared lines/pixels).
    qind = [Fragment(0, 0, depth=0x100, color=rgba(10, 20, 30, 0x80)),
            Fragment(1, 1, depth=0x200, color=rgba(40, 50, 60, 0xC0)),
            Fragment(2, 2, depth=0x180, color=rgba(70, 80, 90, 0x40)),
            Fragment(3, 3, depth=0x280, color=rgba(100, 110, 120, 0xFF)),
            Fragment(4, 4, depth=0x1C0, color=rgba(130, 140, 150, 0x20)),
            Fragment(5, 5, depth=0x2C0, color=rgba(160, 170, 180, 0x60)),
            Fragment(6, 6, depth=0x240, color=rgba(190, 200, 210, 0xE0)),
            Fragment(7, 7, depth=0x340, color=rgba(220, 230, 240, 0x10))]
    qkw = dict(depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
               blend_mode=BLEND_SRC_ALPHA, write_mask=0xF)
    cases.append(Case("quad_indep_serial", qind, wide_mode=0, **qkw))
    cases.append(Case("quad_indep_wide", qind, wide_mode=1, wide_group=1,
                      compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide2=(1, 2, 8, 0, 0, 0), **qkw))

    # Same-line pairs/quads: each unique depth/colour line is written once.
    qline = [Fragment(x, 0, depth=0x180 + x * 3,
                      color=rgba(10 + x, 20 + x, 30 + x, 0x80))
             for x in range(8)]
    cases.append(Case("quad_line_serial", qline, wide_mode=0, **qkw))
    cases.append(Case("quad_line_wide", qline, wide_mode=1, wide_group=1,
                      compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide2=(1, 2, 8, 0, 2, 0), **qkw))

    # Same-pixel collisions across all four lanes and between quads.
    qcoll = [
        Fragment(2, 1, depth=0x200, color=rgba(200, 10, 90, 0xC0)),
        Fragment(2, 1, depth=0x180, color=rgba(20, 240, 130, 0x40)),
        Fragment(2, 1, depth=0x1C0, color=rgba(50, 60, 70, 0x80)),
        Fragment(2, 1, depth=0x100, color=rgba(90, 100, 110, 0x20)),
        Fragment(2, 1, depth=0x280, color=rgba(15, 25, 35, 0xFF)),
        Fragment(2, 1, depth=0x080, color=rgba(45, 55, 65, 0x60)),
        Fragment(2, 1, depth=0x240, color=rgba(75, 85, 95, 0xA0)),
        Fragment(2, 1, depth=0x040, color=rgba(105, 115, 125, 0xE0)),
    ]
    qckw = dict(depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
                blend_mode=BLEND_ADDITIVE, write_mask=0xF)
    cases.append(Case("quad_collision_serial", qcoll, wide_mode=0, **qckw))
    cases.append(Case("quad_collision_wide", qcoll, wide_mode=1,
                      wide_group=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide2=(1, 2,8, 0, 2, 2), **qckw))

    # Mixed hazard: lane0/lane2 same pixel, lanes share one line; lane3 is on
    # another row but the same colour/depth line as its row 0 peers.
    qmix = [Fragment(0, 0, depth=0x100, color=rgba(10, 20, 30, 0x80)),
            Fragment(1, 0, depth=0x180, color=rgba(40, 50, 60, 0xC0)),
            Fragment(0, 0, depth=0x080, color=rgba(70, 80, 90, 0x40)),
            Fragment(2, 0, depth=0x200, color=rgba(100, 110, 120, 0xFF))]
    cases.append(Case("quad_mixed_serial", qmix, wide_mode=0, **qkw))
    cases.append(Case("quad_mixed_wide", qmix, wide_mode=1, wide_group=1,
                      compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide2=(1, 1, 4, 0, 1, 1), **qkw))

    # Stencil-aware depth/colour chain on D24S8 and D32.
    qst = [Fragment(1, 1, depth=0x200, color=rgba(1, 2, 3, 4)),
           Fragment(1, 1, depth=0x180, color=rgba(5, 6, 7, 8)),
           Fragment(2, 1, depth=0x140, color=rgba(9, 10, 11, 12)),
           Fragment(2, 1, depth=0x100, color=rgba(13, 14, 15, 16))]
    qskw = dict(depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
                stencil_enable=True, stencil_func=STENCIL_ALWAYS,
                stencil_ref=0x40, stencil_write_mask=0x7F,
                stencil_zpass=STENCIL_REPLACE, stencil_zfail=STENCIL_INCR_SAT,
                stencil_sfail=STENCIL_REPLACE,
                blend_mode=BLEND_SRC_ALPHA, write_mask=0xF)
    for tag, dfmt in (("d24s8", DEPTH_D24S8), ("d32", DEPTH_D32)):
        cases.append(Case(f"quad_stencil_{tag}_serial", qst, wide_mode=0,
                          depth_format=dfmt, **qskw))
        cases.append(Case(f"quad_stencil_{tag}_wide", qst, wide_mode=1,
                          wide_group=1, depth_format=dfmt,
                          compare_wide=True,
                          expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                          expect_wide2=(1, 1, 4, 0, 1, 1), **qskw))

    # Colour-format breadth on same-pixel/same-line quad collisions.
    qfmt_specs = [
        ("rgba8", COLOR_RGBA8, BLEND_ADDITIVE, {}, [
            Fragment(1, 1, depth=d, color=rgba(30 + d * 7, 200 - d,
                                              90 + d, 0x80))
            for d in (0x200, 0x180, 0x1C0, 0x100)]),
        ("rgb10a2", COLOR_RGB10A2, BLEND_ADDITIVE, {}, [
            Fragment(1, 1, depth=d,
                     color=rgb10a2(600 - d, 200 + d, 900 - d // 2, 2))
            for d in (0x200, 0x180, 0x1C0, 0x100)]),
        ("srgb", COLOR_SRGB8A8, BLEND_SRC_ALPHA, {}, [
            Fragment(1, 1, depth=d, color=rgba(30 + d // 2, 200 - d // 4,
                                              90, 0x80))
            for d in (0x200, 0x180, 0x1C0, 0x100)]),
        ("rgba16", COLOR_RGBA16, BLEND_SRC_ALPHA, {}, [
            Fragment(1, 1, depth=d,
                     color64=rgba16(0x8000 + d, 0x4000 - d,
                                    0x2000 + d * 2, 0xC000))
            for d in (0x200, 0x180, 0x1C0, 0x100)]),
    ]
    for tag, cfmt, mode, _extra, frags in qfmt_specs:
        fkw = dict(depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
                   color_format=cfmt, blend_mode=mode, write_mask=0xF)
        cases.append(Case(f"quad_fmt_{tag}_serial", frags, wide_mode=0, **fkw))
        cases.append(Case(f"quad_fmt_{tag}_wide", frags, wide_mode=1,
                          wide_group=1, compare_wide=True,
                          expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                          expect_wide2=(1, 1, 4, 0, 1, 1), **fkw))

    # Odd tails 5 and 7: quad(s) plus 1..3 serial fragments.
    q5 = [Fragment(x, 3, depth=0x150 + x, color=rgba(x * 9, 8, 7, 0x80))
          for x in range(5)]
    cases.append(Case("quad_tail5_serial", q5, wide_mode=0, **qckw))
    cases.append(Case("quad_tail5_wide", q5, wide_mode=1, wide_group=1,
                      compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 1, 0, 0, 0),
                      expect_wide2=(1, 1, 4, 1, 1, 0), **qckw))
    q7 = [Fragment(x, 4, depth=0x160 + x, color=rgba(x * 11, 9, 8, 0x80))
          for x in range(7)]
    cases.append(Case("quad_tail7_serial", q7, wide_mode=0, **qckw))
    cases.append(Case("quad_tail7_wide", q7, wide_mode=1, wide_group=1,
                      compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 3, 0, 0, 0),
                      expect_wide2=(1, 1, 4, 3, 1, 0), **qckw))

    # Zero write mask skips every colour RMW but still counts passing lanes.
    qz = [Fragment(x, 0, color=rgba(5 + x, 6, 7, 8)) for x in range(4)]
    qzkw = dict(blend_mode=BLEND_ADDITIVE, write_mask=0)
    cases.append(Case("quad_mask_serial", qz, wide_mode=0, **qzkw))
    cases.append(Case("quad_mask_wide", qz, wide_mode=1, wide_group=1,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 4),
                      expect_wide2=(1, 1, 4, 0, 0, 0), **qzkw))

    # Query accumulation over a quad plus bounds/bias on quad lanes.
    qq = [Fragment(x, 2, color=rgba(x, 0, 0, 0xFF)) for x in range(4)]
    qqkw = dict(query_addr=QUERY_ADDR)
    cases.append(Case("quad_query_serial", qq, wide_mode=0, **qqkw))
    cases.append(Case("quad_query_wide", qq, wide_mode=1, wide_group=1,
                      compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide2=(1, 1, 4, 0, 1, 0), **qqkw))

    qb = [Fragment(0, 1, depth=105, color=rgba(1, 2, 3, 4)),
          Fragment(1, 1, depth=105, color=rgba(5, 6, 7, 8)),
          Fragment(2, 1, depth=50, color=rgba(9, 10, 11, 12)),
          Fragment(3, 1, depth=50, color=rgba(13, 14, 15, 16))]
    qbb = dict(depth_enable=True, depth_write=True, depth_func=DEPTH_ALWAYS,
               blend_mode=BLEND_ADDITIVE, depth_bounds_enable=True,
               depth_bounds_min=100, depth_bounds_max=110, depth_bias=-5)
    cases.append(Case("quad_bounds_serial", qb, wide_mode=0, **qbb))
    cases.append(Case("quad_bounds_wide", qb, wide_mode=1, wide_group=1,
                      compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide2=(1, 1, 4, 0, 1, 0), **qbb))

    # Out-of-range lane 2: quad precheck falls back and the serial path
    # preserves earlier lane effects and fault 2 at the same index.
    qoor = [Fragment(0, 0, color=rgba(9, 8, 7, 6)),
            Fragment(1, 0, color=rgba(1, 1, 1, 1)),
            Fragment(16, 0, color=rgba(2, 2, 2, 2)),
            Fragment(2, 0, color=rgba(3, 3, 3, 3))]
    cases.append(Case("quad_oor_serial", qoor, wide_mode=0))
    cases.append(Case("quad_oor_wide", qoor, wide_mode=1, wide_group=1,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 0),
                      expect_wide2=(0, 0, 0, 2, 0, 0)))

    # Ineligible jobs stay on the serial path in group mode (clear/early-Z/
    # MSAA resolve preserve exact memory and counters).
    cases.append(Case("quad_clear_wide", [], wide_mode=1, wide_group=1,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0), **clrkw))
    cases.append(Case("quad_earlyz_wide", efrags, wide_mode=1, wide_group=1,
                      expect_wide=(1, 0, 0, 0, 4, 0, 0, 0),
                      expect_wide2=(0, 0, 0, 4, 0, 0), **ekw))
    cases.append(Case("quad_msaa_resolve_wide", mr_frags, wide_mode=1,
                      wide_group=1, expect_wide=(1, 0, 0, 0, 2, 0, 0, 0),
                      expect_wide2=(0, 0, 0, 2, 0, 0), **mrkw))

    # Negative group selector modes 2/3 fault 3 without touching memory.
    cases.append(Case("quad_neg_group2", nfrags, wide_mode=1, wide_group=2,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0)))
    cases.append(Case("quad_neg_group3", nfrags, wide_mode=1, wide_group=3,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0)))
    # Mode 0 ignores the group selector and stays the serial default.
    qdef = [Fragment(x, 0, color=rgba(x, 1, 2, 3)) for x in range(4)]
    cases.append(Case("quad_mode0_ignores_group", qdef, wide_mode=0,
                      wide_group=1))

    # Mixed pass/fail lanes sharing a line/pixel: an inactive earlier lane
    # must not hijack a later active lane's colour load/forward chain.
    qpmix = [Fragment(0, 0, depth=0xFFFFFF, color=rgba(9, 9, 9, 9)),
             Fragment(1, 0, depth=0x000000, color=rgba(10, 20, 30, 0x80)),
             Fragment(2, 0, depth=0xFFFFFF, color=rgba(8, 8, 8, 8)),
             Fragment(3, 0, depth=0x000000, color=rgba(40, 50, 60, 0xC0))]
    cases.append(Case("quad_passmix_line_serial", qpmix, wide_mode=0, **qkw))
    cases.append(Case("quad_passmix_line_wide", qpmix, wide_mode=1,
                      wide_group=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide2=(1, 1, 4, 0, 1, 0), **qkw))
    qppix = [Fragment(1, 0, depth=0xFFFFFF, color=rgba(9, 9, 9, 9)),
             Fragment(1, 0, depth=0x000100, color=rgba(10, 20, 30, 0x80)),
             Fragment(1, 0, depth=0xFFFFFF, color=rgba(8, 8, 8, 8)),
             Fragment(1, 0, depth=0x000080, color=rgba(40, 50, 60, 0xC0))]
    cases.append(Case("quad_passmix_pix_serial", qppix, wide_mode=0, **qkw))
    cases.append(Case("quad_passmix_pix_wide", qppix, wide_mode=1,
                      wide_group=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide2=(1, 1, 4, 0, 1, 1), **qkw))

    # ---- G6.5j.3 opt-in bounded wide early-Z pairing ----
    # Independent rows: pair/quad test compression with distinct lines.
    w3ind = [Fragment(i, i, depth=0x100 + i * 0x20,
                      color=rgba(10 + i, 20 + i, 30 + i, 0x80))
             for i in range(4)]
    w3kw = dict(early_z=True, depth_enable=True, depth_write=False,
                depth_func=DEPTH_ALWAYS, count_out=W3_COUNT,
                width=16, height=8)
    cases.append(Case("w3_indep_pair_serial", w3ind, wide_mode=0, **w3kw))
    cases.append(Case("w3_indep_pair_wide", w3ind, wide_mode=1,
                      wide3_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide3=(1, 1, 2, 4, 4, 0, 0, 0), **w3kw))
    cases.append(Case("w3_indep_quad_serial", w3ind, wide_mode=0, **w3kw))
    cases.append(Case("w3_indep_quad_wide", w3ind, wide_mode=1,
                      wide3_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide3=(1, 1, 1, 4, 4, 0, 0, 0), **w3kw))

    # Same depth line: unique line read once per group, hazard groups count.
    w3line = [Fragment(x, 0, depth=0x180 + x * 3,
                       color=rgba(10 + x, 20 + x, 30 + x, 0x80))
              for x in range(8)]
    cases.append(Case("w3_line_pair_serial", w3line, wide_mode=0, **w3kw))
    cases.append(Case("w3_line_pair_wide", w3line, wide_mode=1,
                      wide3_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide3=(1, 1, 4, 8, 8, 0, 4, 0), **w3kw))
    cases.append(Case("w3_line_quad_serial", w3line, wide_mode=0, **w3kw))
    cases.append(Case("w3_line_quad_wide", w3line, wide_mode=1,
                      wide3_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide3=(1, 1, 2, 8, 8, 0, 2, 0), **w3kw))

    # Same-pixel collisions with mixed pass/fail (LESS against depth p0).
    w3coll = [Fragment(0, 0, depth=d, color=rgba(1, 2, 3, 4))
              for d in (0x100000, 0x300000, 0x100000, 0x300000)]
    w3ckw = dict(early_z=True, depth_enable=True, depth_write=False,
                 depth_func=DEPTH_LESS, count_out=W3_COUNT,
                 width=8, height=4)
    cases.append(Case("w3_coll_pair_serial", w3coll, wide_mode=0, **w3ckw))
    cases.append(Case("w3_coll_pair_wide", w3coll, wide_mode=1,
                      wide3_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide3=(1, 1, 2, 4, 2, 0, 2, 2), **w3ckw))
    cases.append(Case("w3_coll_quad_serial", w3coll, wide_mode=0, **w3ckw))
    cases.append(Case("w3_coll_quad_wide", w3coll, wide_mode=1,
                      wide3_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide3=(1, 1, 1, 4, 2, 0, 1, 1), **w3ckw))

    # D24S8 packed and D32 separate stencil early-Z pairing.
    w3st = [Fragment(x, 0, depth=0x200 + x * 0x10,
                     color=rgba(1, 2, 3, 4)) for x in range(4)]
    for tag, dfmt in (("d24s8", DEPTH_D24S8), ("d32", DEPTH_D32)):
        stkw = dict(early_z=True, depth_enable=True, depth_write=False,
                    depth_func=DEPTH_ALWAYS, count_out=W3_COUNT,
                    depth_format=dfmt, stencil_enable=True,
                    stencil_func=STENCIL_ALWAYS, stencil_ref=0x40,
                    stencil_read_mask=0xFF, stencil_write_mask=0,
                    width=8, height=4)
        cases.append(Case(f"w3_stencil_{tag}_serial", w3st,
                          wide_mode=0, **stkw))
        cases.append(Case(f"w3_stencil_{tag}_wide", w3st, wide_mode=1,
                          wide3_mode=2, compare_wide=True,
                          expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                          expect_wide3=(1, 1, 1, 4, 4, 0, 1, 0), **stkw))

    # Bounds + constant bias early-Z pairing.
    w3bb = [Fragment(x, 0, depth=d, color=rgba(5, 6, 7, 8))
            for x, d in enumerate((0x0FFFFF, 0x100000,
                                   0x0FFFFF, 0x100000))]
    bbkw3 = dict(early_z=True, depth_enable=True, depth_write=False,
                 depth_func=DEPTH_ALWAYS, count_out=W3_COUNT,
                 depth_bounds_enable=True, depth_bounds_min=0x100000,
                 depth_bounds_max=0x100000, depth_bias=1,
                 width=8, height=4)
    cases.append(Case("w3_bounds_serial", w3bb, wide_mode=0, **bbkw3))
    cases.append(Case("w3_bounds_pair_wide", w3bb, wide_mode=1,
                      wide3_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide3=(1, 1, 2, 4, 2, 0, 2, 0), **bbkw3))
    cases.append(Case("w3_bounds_quad_wide", w3bb, wide_mode=1,
                      wide3_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide3=(1, 1, 1, 4, 2, 0, 1, 0), **bbkw3))
    # Runner compares *_wide to *_serial; provide direct serial alias.
    cases.append(Case("w3_bounds_pair_serial", w3bb, wide_mode=0, **bbkw3))
    cases.append(Case("w3_bounds_quad_serial", w3bb, wide_mode=0, **bbkw3))

    # Hi-Z early-Z stays serial fallback (exact table/counters/memory).
    wz = [Fragment(x, 0, depth=0x400 + x * 0x11,
                   color=rgba(x, 1, 2, 3)) for x in range(4)]
    hzkw = dict(early_z=True, depth_enable=True, depth_write=False,
                depth_func=DEPTH_LESS, hiz_enable=True,
                count_out=W3_COUNT, width=8, height=4)
    cases.append(Case("w3_hiz_fallback_wide", wz, wide_mode=1,
                      wide3_mode=1,
                      expect_wide=(1, 0, 0, 0, 4, 0, 0, 0),
                      expect_wide3=(1, 0, 0, 0, 0, 4, 0, 0), **hzkw))

    # 4x MSAA early-Z stays serial fallback.
    mzfrags = [
        Fragment(1, 0, depth=0x40, color=rgba(1, 2, 3, 4), coverage=0xF,
                 sample_depths=(0x10, 0x20, 0x30, 0x40)),
        Fragment(1, 0, depth=0x80, color=rgba(5, 6, 7, 8), coverage=0x5,
                 sample_depths=(0x10, 0x20, 0x30, 0x80)),
    ]
    mzkw = dict(samples=4, sample_mask=0xF, depth_format=DEPTH_D24,
                early_z=True, depth_enable=True, depth_write=False,
                depth_func=DEPTH_LESS, count_out=W3_COUNT,
                width=4, height=2)
    cases.append(Case("w3_msaa_earlyz_fallback", mzfrags, wide_mode=1,
                      wide3_mode=1,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 0),
                      expect_wide3=(1, 0, 0, 0, 0, 2, 0, 0), **mzkw))

    # Clear with wide3 selected stays serial clear (no fragment fallback).
    cases.append(Case("w3_clear_fallback", [], wide_mode=1,
                      wide3_mode=1, early_z=False,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide3=(1, 0, 0, 0, 0, 0, 0, 0), **clrkw))

    # Out-of-range first lane falls back to serial fault 2, no wide groups.
    w3oor = [Fragment(8, 0, color=rgba(9, 8, 7, 6)),
             Fragment(0, 0, color=rgba(1, 2, 3, 4)),
             Fragment(1, 0, color=rgba(5, 6, 7, 8)),
             Fragment(2, 0, color=rgba(9, 10, 11, 12))]
    for w3 in (1, 2):
        cases.append(Case(f"w3_oor_m{w3}_wide", w3oor, wide_mode=1,
                          wide3_mode=w3,
                          expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                          expect_wide3=(1, 0, 0, 0, 0, 0, 0, 0),
                          **w3ckw))

    # Reserved wide3 selector faults under wide mode 1; ignored in mode 0.
    cases.append(Case("w3_neg_mode3", nfrags, wide_mode=1, wide3_mode=3,
                      early_z=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide3=(1, 0, 0, 0, 0, 0, 0, 0)))
    cases.append(Case("w3_mode0_ignores_mode3", efrags, wide_mode=0,
                      wide3_mode=3, **ekw))

    # 5/7-fragment early-Z tails: full groups wide, trailing 1..3 records serial.
    w3tail = [Fragment(i, i, depth=0x100 + i * 5,
                       color=rgba(10 + i, 20 + i, 30 + i, 0x80))
              for i in range(5)]
    tkw = dict(early_z=True, depth_enable=True, depth_write=False,
               depth_func=DEPTH_ALWAYS, count_out=W3_COUNT,
               width=16, height=8)
    cases.append(Case("w3_tail_pair_serial", w3tail, wide_mode=0, **tkw))
    cases.append(Case("w3_tail_pair_wide", w3tail, wide_mode=1,
                      wide3_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 1, 0, 0, 0),
                      expect_wide3=(1, 1, 2, 4, 4, 1, 0, 0), **tkw))
    cases.append(Case("w3_tail_quad_serial", w3tail, wide_mode=0, **tkw))
    cases.append(Case("w3_tail_quad_wide", w3tail, wide_mode=1,
                      wide3_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 1, 0, 0, 0),
                      expect_wide3=(1, 1, 1, 4, 4, 1, 0, 0), **tkw))

    # 7-fragment early-Z quad tail: one quad wide, trailing 3 records serial.
    w3tail7 = [Fragment(i, i, depth=0x100 + i * 7,
                        color=rgba(20 + i, 30 + i, 40 + i, 0x80))
               for i in range(7)]
    cases.append(Case("w3_tail7_quad_serial", w3tail7, wide_mode=0, **tkw))
    cases.append(Case("w3_tail7_quad_wide", w3tail7, wide_mode=1,
                      wide3_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 3, 0, 0, 0),
                      expect_wide3=(1, 1, 1, 4, 4, 3, 0, 0), **tkw))

    # Mode 0 remains the untouched default path.
    cases.append(Case("default_serial", collide_frags, wide_mode=0, **ckw))

    # ---- G6.5j.4a opt-in bounded wide 4x MSAA early-Z/Hi-Z grouping ----
    w4kw = dict(samples=4, sample_mask=0xF, early_z=True,
                depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                count_out=W4_COUNT, width=16, height=8,
                init_depth_word=0x00000200)
    w4mix = [
        Fragment(0, 0, depth=0x100, color=rgba(10, 20, 30, 0x80),
                 coverage=0xF, sample_depths=(0x100, 0x180, 0x300, 0x080)),
        Fragment(15, 7, depth=0x300, color=rgba(40, 50, 60, 0xC0),
                 coverage=0x5, sample_depths=(0x300, 0x200, 0x250, 0x400)),
        Fragment(1, 1, depth=0x180, color=rgba(70, 80, 90, 0x40),
                 coverage=0xF, sample_depths=(0x180, 0x1F0, 0x1FF, 0x201)),
        Fragment(14, 6, depth=0x400, color=rgba(100, 110, 120, 0xFF),
                 coverage=0xA, sample_depths=(0x100, 0x200, 0x300, 0x400)),
    ]
    cases.append(Case("w4_indep_pair_serial", w4mix, wide_mode=0, **w4kw))
    cases.append(Case("w4_indep_pair_wide", w4mix, wide_mode=1,
                      wide4_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 2, 4, 2, 2, 0, 0, 0, 0), **w4kw))
    cases.append(Case("w4_indep_quad_serial", w4mix, wide_mode=0, **w4kw))
    cases.append(Case("w4_indep_quad_wide", w4mix, wide_mode=1,
                      wide4_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 1, 4, 2, 2, 0, 0, 0, 0), **w4kw))

    w4same_line = [
        Fragment(0, 0, sample_depths=(0x100, 0x120, 0x140, 0x160),
                 coverage=0xF, color=rgba(1, 2, 3, 4)),
        Fragment(1, 0, sample_depths=(0x100, 0x120, 0x140, 0x160),
                 coverage=0xF, color=rgba(5, 6, 7, 8)),
        Fragment(2, 0, sample_depths=(0x180, 0x190, 0x1A0, 0x1B0),
                 coverage=0xF, color=rgba(9, 10, 11, 12)),
        Fragment(3, 0, sample_depths=(0x100, 0x120, 0x140, 0x160),
                 coverage=0xF, color=rgba(13, 14, 15, 16)),
    ]
    cases.append(Case("w4_line_pair_serial", w4same_line, wide_mode=0,
                      **w4kw))
    cases.append(Case("w4_line_pair_wide", w4same_line, wide_mode=1,
                      wide4_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 2, 4, 4, 0, 0, 2, 0, 0), **w4kw))
    cases.append(Case("w4_line_quad_serial", w4same_line, wide_mode=0,
                      **w4kw))
    cases.append(Case("w4_line_quad_wide", w4same_line, wide_mode=1,
                      wide4_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 1, 4, 4, 0, 0, 1, 0, 0), **w4kw))

    w4pix = [
        Fragment(2, 1, sample_depths=(0x100 + k, 0x110 + k,
                                      0x120 + k, 0x130 + k),
                 coverage=0xF, color=rgba(10 + k, 20, 30, 0x80))
        for k in range(4)
    ]
    cases.append(Case("w4_pixel_pair_serial", w4pix, wide_mode=0, **w4kw))
    cases.append(Case("w4_pixel_pair_wide", w4pix, wide_mode=1,
                      wide4_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 2, 4, 4, 0, 0, 2, 2, 0), **w4kw))
    cases.append(Case("w4_pixel_quad_serial", w4pix, wide_mode=0, **w4kw))
    cases.append(Case("w4_pixel_quad_wide", w4pix, wide_mode=1,
                      wide4_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 1, 4, 4, 0, 0, 1, 1, 0), **w4kw))

    # Tails (5/7 records) stay serial beyond full aligned groups.
    w4tail5 = [
        Fragment(x, y, sample_depths=(0x100 + i, 0x110 + i,
                                      0x120 + i, 0x130 + i),
                 coverage=0xF, color=rgba(20 + i, 30, 40, 0x80))
        for i, (x, y) in enumerate([(0, 0), (1, 1), (2, 2), (3, 3),
                                    (4, 4)])
    ]
    cases.append(Case("w4_tail5_pair_serial", w4tail5, wide_mode=0, **w4kw))
    cases.append(Case("w4_tail5_pair_wide", w4tail5, wide_mode=1,
                      wide4_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 1, 0, 0, 0),
                      expect_wide4=(1, 1, 2, 4, 4, 0, 1, 0, 0, 0), **w4kw))
    cases.append(Case("w4_tail5_quad_serial", w4tail5, wide_mode=0, **w4kw))
    cases.append(Case("w4_tail5_quad_wide", w4tail5, wide_mode=1,
                      wide4_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 1, 0, 0, 0),
                      expect_wide4=(1, 1, 1, 4, 4, 0, 1, 0, 0, 0), **w4kw))
    w4tail7 = [
        Fragment(x, y, sample_depths=(0x100 + i, 0x110 + i,
                                      0x120 + i, 0x130 + i),
                 coverage=0xF, color=rgba(30 + i, 40, 50, 0x80))
        for i, (x, y) in enumerate([(0, 0), (1, 1), (2, 2), (3, 3),
                                    (4, 4), (5, 5), (6, 6)])
    ]
    cases.append(Case("w4_tail7_quad_serial", w4tail7, wide_mode=0, **w4kw))
    cases.append(Case("w4_tail7_quad_wide", w4tail7, wide_mode=1,
                      wide4_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 3, 0, 0, 0),
                      expect_wide4=(1, 1, 1, 4, 4, 0, 3, 0, 0, 0), **w4kw))

    # Out-of-range lane in a candidate group falls back to serial at the same
    # stream index: lane 0 completes, lane 1 faults code 2 without compaction.
    w4oor = [
        Fragment(0, 0, sample_depths=(0x100, 0x110, 0x120, 0x130),
                 coverage=0xF, color=rgba(1, 2, 3, 4)),
        Fragment(16, 0, sample_depths=(0x100, 0x110, 0x120, 0x130),
                 coverage=0xF, color=rgba(5, 6, 7, 8)),
        Fragment(1, 0, sample_depths=(0x100, 0x110, 0x120, 0x130),
                 coverage=0xF, color=rgba(9, 10, 11, 12)),
        Fragment(2, 0, sample_depths=(0x100, 0x110, 0x120, 0x130),
                 coverage=0xF, color=rgba(13, 14, 15, 16)),
    ]
    for w4 in (1, 2):
        cases.append(Case(f"w4_oor_m{w4}_wide", w4oor, wide_mode=1,
                          wide4_mode=w4,
                          expect_wide=(1, 0, 0, 0, 1, 0, 0, 0),
                          expect_wide4=(1, 0, 0, 0, 0, 0, 1, 0, 0, 0),
                          **w4kw))

    # Hi-Z: all rejected group and mixed reject/pass group with exact tiles,
    # skips, survivors and compaction order.
    hzw4 = dict(w4kw, hiz_enable=True, init_depth_word=0x00000200,
                width=16, height=8)
    w4hz_mix = [
        Fragment(0, 0, sample_depths=(0x300, 0x300, 0x300, 0x300),
                 coverage=0xF, color=rgba(1, 2, 3, 4)),
        Fragment(1, 0, sample_depths=(0x100, 0x100, 0x100, 0x100),
                 coverage=0xF, color=rgba(5, 6, 7, 8)),
        Fragment(2, 0, sample_depths=(0x200, 0x200, 0x200, 0x200),
                 coverage=0xF, color=rgba(9, 10, 11, 12)),
        Fragment(3, 0, sample_depths=(0x100, 0x100, 0x100, 0x100),
                 coverage=0xF, color=rgba(13, 14, 15, 16)),
    ]
    cases.append(Case("w4_hiz_mix_pair_serial", w4hz_mix, wide_mode=0,
                      **hzw4))
    cases.append(Case("w4_hiz_mix_pair_wide", w4hz_mix, wide_mode=1,
                      wide4_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 2, 4, 2, 2, 0, 0, 0, 2), **hzw4))
    cases.append(Case("w4_hiz_mix_quad_serial", w4hz_mix, wide_mode=0,
                      **hzw4))
    cases.append(Case("w4_hiz_mix_quad_wide", w4hz_mix, wide_mode=1,
                      wide4_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 1, 4, 2, 2, 0, 1, 0, 2), **hzw4))

    w4hz_all = [
        Fragment(x, y, sample_depths=(0xFFFFFF,) * 4,
                 coverage=0xF, color=rgba(20 + x, 30, 40, 0x80))
        for x, y in [(0, 0), (4, 1), (8, 2), (12, 3)]
    ]
    hzall = dict(hzw4, init_depth_word=0x00FFFFFF)
    cases.append(Case("w4_hiz_all_quad_serial", w4hz_all, wide_mode=0,
                      **hzall))
    cases.append(Case("w4_hiz_all_quad_wide", w4hz_all, wide_mode=1,
                      wide4_mode=2,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 1, 4, 0, 4, 0, 0, 0, 4), **hzall))

    # Stencil-aware 4x early-Z (packed D24S8 and separate D32) with Hi-Z and
    # bounds/bias + sample-mask zero coverage exercises exact per-sample model.
    d24s8kw = dict(
        samples=4, sample_mask=0xF, early_z=True, depth_enable=True,
        depth_write=False, depth_func=DEPTH_LESS, count_out=W4_COUNT,
        width=16, height=8, depth_format=DEPTH_D24S8,
        stencil_enable=True, stencil_func=STENCIL_EQUAL, stencil_ref=0x55,
        stencil_read_mask=0xFF, stencil_write_mask=0,
        stencil_sfail=STENCIL_KEEP, stencil_zfail=STENCIL_KEEP,
        stencil_zpass=STENCIL_KEEP, init_depth_word=0x55000200,
        hiz_enable=True)
    w4st_frags = [
        Fragment(0, 0, sample_depths=(0x100, 0x150, 0x1F0, 0x200),
                 coverage=0xF, color=rgba(1, 2, 3, 4)),
        Fragment(1, 0, sample_depths=(0x210, 0x220, 0x230, 0x240),
                 coverage=0xF, color=rgba(5, 6, 7, 8)),
        Fragment(2, 0, sample_depths=(0x100, 0x100, 0x300, 0x300),
                 coverage=0x5, color=rgba(9, 10, 11, 12)),
        Fragment(3, 0, sample_depths=(0x100, 0x100, 0x100, 0x100),
                 coverage=0xA, color=rgba(13, 14, 15, 16)),
    ]
    cases.append(Case("w4_stencil_d24s8_serial", w4st_frags, wide_mode=0,
                      **d24s8kw))
    cases.append(Case("w4_stencil_d24s8_wide", w4st_frags, wide_mode=1,
                      wide4_mode=2, auto_wide4=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0), **d24s8kw))
    d32kw = dict(
        samples=4, sample_mask=0xF, early_z=True, depth_enable=True,
        depth_write=False, depth_func=DEPTH_GEQUAL, count_out=W4_COUNT,
        width=16, height=8, depth_format=DEPTH_D32,
        stencil_enable=True, stencil_func=STENCIL_GEQUAL, stencil_ref=0x80,
        stencil_read_mask=0xFF, stencil_write_mask=0,
        stencil_sfail=STENCIL_KEEP, stencil_zfail=STENCIL_KEEP,
        stencil_zpass=STENCIL_KEEP, init_depth_word=0x00000100,
        init_stencil_byte=0x90, depth_bounds_enable=True,
        depth_bounds_min=0x80, depth_bounds_max=0x180, depth_bias=-2,
        hiz_enable=True)
    w4st32 = [
        Fragment(0, 0, sample_depths=(0x100, 0x120, 0x140, 0x160),
                 coverage=0xF, color=rgba(1, 2, 3, 4)),
        Fragment(15, 0, sample_depths=(0x180, 0x1A0, 0x100, 0x140),
                 coverage=0x3, color=rgba(5, 6, 7, 8)),
        Fragment(0, 1, sample_depths=(0x90, 0x200, 0x110, 0x130),
                 coverage=0xC, color=rgba(9, 10, 11, 12)),
        Fragment(15, 1, sample_depths=(0x0, 0x120, 0x400, 0x140),
                 coverage=0x9, color=rgba(13, 14, 15, 16)),
    ]
    cases.append(Case("w4_stencil_d32_serial", w4st32, wide_mode=0,
                      **d32kw))
    cases.append(Case("w4_stencil_d32_wide", w4st32, wide_mode=1,
                      wide4_mode=2, auto_wide4=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0), **d32kw))

    # Bounds/bias and zero-coverage masks with pair grouping (model-derived
    # expected counters, manual wide4 test above).
    w4bbkw = dict(
        samples=4, sample_mask=0x5, early_z=True, depth_enable=True,
        depth_write=False, depth_func=DEPTH_ALWAYS, count_out=W4_COUNT,
        width=16, height=8, init_depth_word=0x00000200,
        depth_bounds_enable=True, depth_bounds_min=0x100,
        depth_bounds_max=0x180, depth_bias=-4)
    w4bb = [
        Fragment(0, 0, sample_depths=(0x104, 0x184, 0x104, 0x184),
                 coverage=0xF, color=rgba(1, 2, 3, 4)),
        Fragment(1, 0, sample_depths=(0x104, 0x184, 0x104, 0x184),
                 coverage=0x2, color=rgba(5, 6, 7, 8)),
        Fragment(2, 0, sample_depths=(0x104, 0x104, 0x104, 0x104),
                 coverage=0x1, color=rgba(9, 10, 11, 12)),
        Fragment(3, 0, sample_depths=(0x184, 0x184, 0x184, 0x184),
                 coverage=0xF, color=rgba(13, 14, 15, 16)),
        Fragment(4, 0, sample_depths=(0x104, 0x104, 0x104, 0x104),
                 coverage=0x0, color=rgba(17, 18, 19, 20)),
    ]
    cases.append(Case("w4_bounds_mask_pair_serial", w4bb, wide_mode=0,
                      **w4bbkw))
    cases.append(Case("w4_bounds_mask_pair_wide", w4bb, wide_mode=1,
                      wide4_mode=1, auto_wide4=True,
                      expect_wide=(1, 0, 0, 0, 1, 0, 0, 0), **w4bbkw))

    # Strict serial fallback for clear/resolve/MRT/8x and unsupported control.
    w4clrkw = dict(clear_mask=0x6, depth_format=DEPTH_D24S8, samples=4,
                   sample_mask=0xF)
    cases.append(Case("w4_clear_fallback", [], wide_mode=1, wide4_mode=2,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                      **w4clrkw))
    cases.append(Case("w4_resolve_fallback", mr_frags, wide_mode=1,
                      wide4_mode=2,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 2, 0, 0, 0), **mrkw))
    mrtkw = dict(w4kw, color_count=2)
    cases.append(Case("w4_mrt_fallback", w4mix, wide_mode=1, wide4_mode=2,
                      expect_wide=(1, 0, 0, 0, 4, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 4, 0, 0, 0), **mrtkw))
    w48x = [
        Fragment(x, y, coverage=0xFF,
                 sample_depths=tuple(0x100 + s for s in range(8)),
                 color=rgba(10 + x, 20, 30, 0x80))
        for x, y in [(0, 0), (1, 1), (2, 2), (3, 3)]
    ]
    w48xkw = dict(samples=8, sample_mask=0xFF, early_z=True,
                  depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                  count_out=W4_COUNT, width=8, height=4,
                  init_depth_word=0x00000200)
    cases.append(Case("w4_msaa8_quad_wide", w48x, wide_mode=1,
                      wide4_mode=2, auto_wide4=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0), **w48xkw))
    # Batch-15: 8x MSAA early-Z/Hi-Z pair/quad grouping (generalized W4).
    w48mix = [
        Fragment(0, 0, sample_depths=tuple(0x100 + s * 4 for s in range(8)),
                 coverage=0xFF, color=rgba(1, 2, 3, 4)),
        Fragment(1, 0, sample_depths=tuple(0x300 + s for s in range(8)),
                 coverage=0xFF, color=rgba(5, 6, 7, 8)),
        Fragment(2, 0, sample_depths=tuple(0x80 + s for s in range(8)),
                 coverage=0xFF, color=rgba(9, 10, 11, 12)),
        Fragment(3, 0, sample_depths=tuple(0x200 + s for s in range(8)),
                 coverage=0xFF, color=rgba(13, 14, 15, 16)),
    ]
    w48zkw = dict(w4kw, samples=8, sample_mask=0xFF)
    cases.append(Case("w4_msaa8_pair_serial", w48mix, wide_mode=0, **w48zkw))
    cases.append(Case("w4_msaa8_pair_wide", w48mix, wide_mode=1,
                      wide4_mode=1, auto_wide4=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0), **w48zkw))
    cases.append(Case("w4_msaa8_quad_serial", w48mix, wide_mode=0, **w48zkw))
    cases.append(Case("w4_msaa8_quad_earlyz_wide", w48mix, wide_mode=1,
                      wide4_mode=2, auto_wide4=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0), **w48zkw))
    # 8x stencil-aware Hi-Z early-Z compacting pair/quad.
    w48stkw = dict(
        w48zkw, depth_format=DEPTH_D24S8, hiz_enable=True,
        stencil_enable=True, stencil_func=STENCIL_ALWAYS, stencil_ref=0x55,
        stencil_write_mask=0, stencil_sfail=STENCIL_KEEP,
        stencil_zfail=STENCIL_KEEP, stencil_zpass=STENCIL_KEEP,
        init_depth_word=0x55000200)
    w48st = [
        Fragment(0, 0, sample_depths=tuple(0x100 + s for s in range(8)),
                 coverage=0xFF, color=rgba(1, 2, 3, 4)),
        Fragment(1, 0, sample_depths=tuple(0x300 + s for s in range(8)),
                 coverage=0xFF, color=rgba(5, 6, 7, 8)),
        Fragment(2, 0, sample_depths=tuple(0x100 + s for s in range(8)),
                 coverage=0x0F, color=rgba(9, 10, 11, 12)),
        Fragment(3, 0, sample_depths=tuple(0x200 + s for s in range(8)),
                 coverage=0xF0, color=rgba(13, 14, 15, 16)),
    ]
    cases.append(Case("w4_msaa8_stencil_hiz_serial", w48st, wide_mode=0,
                      **w48stkw))
    cases.append(Case("w4_msaa8_stencil_hiz_wide", w48st, wide_mode=1,
                      wide4_mode=2, auto_wide4=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0), **w48stkw))
    # Unsupported early-Z query address faults 3 without writes.
    w4qkw = dict(w4kw, query_addr=QUERY_ADDR)
    cases.append(Case("w4_query_unsupported", w4mix, wide_mode=1,
                      wide4_mode=2,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 0, 0, 0, 0), **w4qkw))
    # Reserved wide4 mode 3 faults loudly under wide mode 1; mode 0 ignores it.
    cases.append(Case("w4_neg_mode3", w4mix, wide_mode=1, wide4_mode=3,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 0, 0, 0, 0), **w4kw))
    cases.append(Case("w4_mode0_ignores_wide4", w4mix, wide_mode=0,
                      wide4_mode=3,
                      expect_wide=(0, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0), **w4kw))
    cases.append(Case("w4_mode0_ignores_wide4_quad", w4mix, wide_mode=0,
                      wide4_mode=2,
                      expect_wide=(0, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0), **w4kw))

    # ---- G6.5j.4c opt-in bounded wide 8x MSAA normal-fragment grouping ----
    def m8_depths(start: int, step: int = 2) -> tuple:
        return tuple(start - s * step for s in range(8))

    m8kw = dict(samples=8, sample_mask=0xFF, depth_enable=True,
                depth_write=True, depth_func=DEPTH_LESS,
                blend_mode=BLEND_SRC_ALPHA, write_mask=0xF,
                width=16, height=8, init_depth_word=0x00000800)
    m8_indep = [
        Fragment(x, 0, depth=0x700 - k * 0x20,
                 color=rgba(20 + 30 * k, 40 + k, 60 + 7 * k, 0x80 + k * 8),
                 color64=rgba16(0x1000 + k, 0x2000 + k, 0x3000 + k,
                                0x8000 + k),
                 coverage=0xFF, sample_depths=m8_depths(0x700 - k * 0x20))
        for k, x in enumerate((0, 2, 4, 6))
    ]
    cases.append(Case("w8_indep_pair_serial", m8_indep, wide_mode=0,
                      **m8kw))
    cases.append(Case("w8_indep_pair_wide", m8_indep, wide_mode=1,
                      wide4_normal_mode=1,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8kw))
    cases.append(Case("w8_indep_quad_serial", m8_indep, wide_mode=0,
                      **m8kw))
    cases.append(Case("w8_indep_quad_wide", m8_indep, wide_mode=1,
                      wide4_normal_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8kw))

    # Distinct pixels 0/1 share one 64-byte colour/depth line at 8x.
    m8_line_pair = [
        Fragment(x, 0, depth=0x600 - k * 0x20,
                 color=rgba(10 + 50 * k, 30 + k, 70, 0xA0),
                 coverage=0xFF, sample_depths=m8_depths(0x600 - k * 0x20))
        for k, x in enumerate((0, 1))
    ]
    cases.append(Case("w8_line_pair_serial", m8_line_pair, wide_mode=0,
                      **m8kw))
    cases.append(Case("w8_line_pair_wide", m8_line_pair, wide_mode=1,
                      wide4_normal_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8kw))
    m8_line_quad = [
        Fragment(x, 0, depth=0x600 - k * 0x20,
                 color=rgba(10 + 40 * k, 30 + k, 70, 0xA0),
                 coverage=0xFF, sample_depths=m8_depths(0x600 - k * 0x20))
        for k, x in enumerate((0, 1, 2, 3))
    ]
    cases.append(Case("w8_line_quad_serial", m8_line_quad, wide_mode=0,
                      **m8kw))
    cases.append(Case("w8_line_quad_wide", m8_line_quad, wide_mode=1,
                      wide4_normal_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8kw))

    # Same-pixel collisions: every lane passes with strictly decreasing
    # per-sample depths so all eight sample colour/depth RMWs forward in
    # exact lane order through the shared line buffer.
    m8_collide = [
        Fragment(2, 1, depth=0x700 - k * 0x40,
                 color=rgba(30 + 45 * k, 10 + 20 * k, 90 - k * 5,
                            0x40 + 40 * k),
                 color64=rgba16(0x1000 * (k + 1), 0x800 + k,
                                0x2000 + k, 0x4000 + k * 16),
                 coverage=0xFF,
                 sample_depths=m8_depths(0x700 - k * 0x40))
        for k in range(4)
    ]
    cases.append(Case("w8_collision_pair_serial", m8_collide, wide_mode=0,
                      **m8kw))
    cases.append(Case("w8_collision_pair_wide", m8_collide, wide_mode=1,
                      wide4_normal_mode=1, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8kw))
    cases.append(Case("w8_collision_quad_serial", m8_collide, wide_mode=0,
                      **m8kw))
    cases.append(Case("w8_collision_quad_wide", m8_collide, wide_mode=1,
                      wide4_normal_mode=2, compare_wide=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8kw))

    # Packed D24S8 and separate D32 stencil + depth writes with per-sample
    # stencil mutation and same-line/same-pixel forwarding.
    m8_st_frags = [
        Fragment(x, y, depth=0x700 - k * 0x30,
                 color=rgba(15 + 20 * k, 25 + k, 35 + 2 * k, 0xC0),
                 coverage=0xFF,
                 sample_depths=m8_depths(0x700 - k * 0x30))
        for k, (x, y) in enumerate(((0, 0), (1, 0), (0, 0), (1, 0)))
    ]
    m8_st_kw = dict(
        samples=8, sample_mask=0xFF, depth_enable=True, depth_write=True,
        depth_func=DEPTH_LESS, blend_mode=BLEND_ADDITIVE, write_mask=0xF,
        width=16, height=8, stencil_enable=True,
        stencil_func=STENCIL_ALWAYS, stencil_ref=0x40,
        stencil_read_mask=0xFF, stencil_write_mask=0xFF,
        stencil_sfail=STENCIL_KEEP, stencil_zfail=STENCIL_KEEP,
        stencil_zpass=STENCIL_INCR_SAT, init_depth_word=0x40000800)
    cases.append(Case("w8_stencil_d24s8_serial", m8_st_frags,
                      wide_mode=0, depth_format=DEPTH_D24S8, **m8_st_kw))
    cases.append(Case("w8_stencil_d24s8_pair_wide", m8_st_frags,
                      wide_mode=1, wide4_normal_mode=1,
                      depth_format=DEPTH_D24S8,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8_st_kw))
    cases.append(Case("w8_stencil_d24s8_quad_wide", m8_st_frags,
                      wide_mode=1, wide4_normal_mode=2,
                      depth_format=DEPTH_D24S8,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8_st_kw))
    m8_st_d32_kw = dict(m8_st_kw)
    m8_st_d32_kw.pop("init_depth_word")
    m8_st_d32_kw["init_depth_word"] = 0x00000800
    m8_st_d32_kw["init_stencil_byte"] = 0x20
    cases.append(Case("w8_stencil_d32_serial", m8_st_frags,
                      wide_mode=0, depth_format=DEPTH_D32, **m8_st_d32_kw))
    cases.append(Case("w8_stencil_d32_pair_wide", m8_st_frags,
                      wide_mode=1, wide4_normal_mode=1,
                      depth_format=DEPTH_D32,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8_st_d32_kw))
    cases.append(Case("w8_stencil_d32_quad_wide", m8_st_frags,
                      wide_mode=1, wide4_normal_mode=2,
                      depth_format=DEPTH_D32,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8_st_d32_kw))

    # Colour format breadth on same-pixel 8x collisions (all pass).
    for tag, cfmt, mode, frags in (
        ("rgba8", COLOR_RGBA8, BLEND_SRC_ALPHA,
         [Fragment(1, 1, depth=0x700 - k * 0x40,
                   color=rgba(20 + 30 * k, 40 + 8 * k, 60 + 3 * k,
                              0x80 + 10 * k),
                   color64=rgba16(0x1000 + k, 0x2000 + k,
                                  0x3000 + k, 0x8000 + k),
                   coverage=0xFF,
                   sample_depths=m8_depths(0x700 - k * 0x40))
          for k in range(4)]),
        ("rgb10a2", COLOR_RGB10A2, BLEND_ADDITIVE,
         [Fragment(1, 1, depth=0x700 - k * 0x40,
                   color=rgb10a2(100 + 200 * k, 500 - 50 * k, 10 + 7 * k,
                                 k % 4),
                   coverage=0xFF,
                   sample_depths=m8_depths(0x700 - k * 0x40))
          for k in range(4)]),
        ("srgb", COLOR_SRGB8A8, BLEND_SRC_ALPHA,
         [Fragment(1, 1, depth=0x700 - k * 0x40,
                   color=rgba(10 + 60 * k, 200 - 30 * k, 50 + 40 * k,
                              0xD0),
                   coverage=0xFF,
                   sample_depths=m8_depths(0x700 - k * 0x40))
          for k in range(4)]),
        ("rgba16", COLOR_RGBA16, BLEND_SRC_ALPHA,
         [Fragment(1, 1, depth=0x700 - k * 0x40,
                   color64=rgba16(0x1000 + 0x200 * k, 0x8000 - 0x100 * k,
                                  0x3000 + 0x50 * k, 0xC000 + 0x100 * k),
                   coverage=0xFF,
                   sample_depths=m8_depths(0x700 - k * 0x40))
          for k in range(4)]),
    ):
        fkw = dict(m8kw, color_format=cfmt, blend_mode=mode)
        cases.append(Case(f"w8_color_{tag}_serial", frags, wide_mode=0,
                          **fkw))
        cases.append(Case(f"w8_color_{tag}_pair_wide", frags, wide_mode=1,
                          wide4_normal_mode=1,
                          expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                          auto_wide4=True, **fkw))
        cases.append(Case(f"w8_color_{tag}_quad_wide", frags, wide_mode=1,
                          wide4_normal_mode=2,
                          expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                          auto_wide4=True, **fkw))

    # Tails (3/5 pair, 7 quad) stay on the serial tail path.
    m8_tail = [
        Fragment(x, y, depth=0x700 - i * 0x18,
                 color=rgba(20 + 25 * i, 40, 60, 0x90),
                 coverage=0xFF,
                 sample_depths=m8_depths(0x700 - i * 0x18))
        for i, (x, y) in enumerate([(0, 0), (2, 0), (4, 0), (6, 0),
                                    (8, 0), (10, 0), (12, 0)])
    ]
    for n in (3, 5, 7):
        for w8, lanes in ((1, 2), (2, 4)):
            if n < lanes:
                continue
            groups = n // lanes
            tail = n - groups * lanes
            cases.append(Case(f"w8_tail{n}_m{w8}_serial", m8_tail[:n],
                              wide_mode=0, **m8kw))
            cases.append(Case(
                f"w8_tail{n}_m{w8}_wide", m8_tail[:n], wide_mode=1,
                wide4_normal_mode=w8,
                expect_wide=(1, 0, 0, 0, tail, 0, 0, 0),
                auto_wide4=True, **m8kw))

    # Bounds/bias and zero write mask with exact per-sample counters.
    m8_bounds = [
        Fragment(x, 0, depth=0x600 + k * 0x20,
                 color=rgba(20 + 20 * k, 40, 60, 0x80),
                 coverage=0xFF,
                 sample_depths=m8_depths(0x600 + k * 0x20))
        for k, x in enumerate((0, 2, 4, 6))
    ]
    m8_bbkw = dict(m8kw, depth_func=DEPTH_ALWAYS,
                   depth_bounds_enable=True, depth_bounds_min=0x500,
                   depth_bounds_max=0x700, depth_bias=-8)
    cases.append(Case("w8_bounds_pair_wide", m8_bounds, wide_mode=1,
                      wide4_normal_mode=1,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8_bbkw))
    m8_zmask = [
        Fragment(x, 0, depth=0x600, color=rgba(5, 6, 7, 8),
                 coverage=0xFF, sample_depths=m8_depths(0x600))
        for x in (0, 2, 4, 6)
    ]
    m8_zkw = dict(m8kw, depth_func=DEPTH_ALWAYS, write_mask=0x0)
    cases.append(Case("w8_zeromask_serial", m8_zmask, wide_mode=0,
                      **m8_zkw))
    cases.append(Case("w8_zeromask_pair_wide", m8_zmask, wide_mode=1,
                      wide4_normal_mode=1,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 4),
                      auto_wide4=True, **m8_zkw))
    cases.append(Case("w8_zeromask_quad_wide", m8_zmask, wide_mode=1,
                      wide4_normal_mode=2,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 4),
                      auto_wide4=True, **m8_zkw))

    # Occlusion query accumulation (passed samples, not fragments).
    m8_qkw = dict(m8kw, query_addr=QUERY_ADDR)
    cases.append(Case("w8_query_serial", m8_indep, wide_mode=0, **m8_qkw))
    cases.append(Case("w8_query_pair_wide", m8_indep, wide_mode=1,
                      wide4_normal_mode=1,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8_qkw))
    cases.append(Case("w8_query_quad_wide", m8_indep, wide_mode=1,
                      wide4_normal_mode=2,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      auto_wide4=True, **m8_qkw))

    # Whole-group out-of-range fallback preserves serial fault/partial order.
    m8_oor = [
        Fragment(0, 0, depth=0x600, color=rgba(1, 2, 3, 4),
                 coverage=0xFF, sample_depths=m8_depths(0x600)),
        Fragment(16, 0, depth=0x500, color=rgba(5, 6, 7, 8),
                 coverage=0xFF, sample_depths=m8_depths(0x500)),
        Fragment(2, 0, depth=0x400, color=rgba(9, 10, 11, 12),
                 coverage=0xFF, sample_depths=m8_depths(0x400)),
        Fragment(4, 0, depth=0x300, color=rgba(13, 14, 15, 16),
                 coverage=0xFF, sample_depths=m8_depths(0x300)),
    ]
    for w8 in (1, 2):
        cases.append(Case(f"w8_oor_m{w8}_wide", m8_oor, wide_mode=1,
                          wide4_normal_mode=w8,
                          expect_wide=(1, 0, 0, 0, 1, 0, 0, 0),
                          auto_wide4=True, **m8kw))

    # Strict serial fallback for clear, resolve, MRT, alpha, early-Z/Hi-Z,
    # 1x/4x sample counts and unsupported/reserved control encodings.
    m8_clear_kw = dict(clear_mask=0x1, samples=8, sample_mask=0xFF,
                       width=4, height=2, clear_color0=0xAABBCCDD)
    cases.append(Case("w8_clear_fallback", [], wide_mode=1,
                      wide4_normal_mode=2,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                      **m8_clear_kw))
    m8_resolve_kw = dict(m8kw, resolve_enable=True,
                         resolve_base=0x18000, width=8, height=4)
    cases.append(Case("w8_resolve_fallback", m8_indep[:2], wide_mode=1,
                      wide4_normal_mode=2,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 2, 0, 0, 0),
                      **m8_resolve_kw))
    m8_alpha_kw = dict(m8kw, alpha_to_coverage=True, alpha_to_one=True,
                       width=8, height=4, depth_enable=False,
                       depth_write=False)
    cases.append(Case("w8_alpha_fallback", m8_indep[:2], wide_mode=1,
                      wide4_normal_mode=2,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 2, 0, 0, 0),
                      **m8_alpha_kw))
    m8_mrt_kw = dict(m8kw, color_count=2, write_mask=0x0,
                     write_mask1=0x0,
                     depth_enable=False, depth_write=False, width=8,
                     height=4)
    cases.append(Case("w8_mrt_fallback", m8_indep[:2], wide_mode=1,
                      wide4_normal_mode=2,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 4),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 2, 0, 0, 0),
                      **m8_mrt_kw))
    m8_4x_kw = dict(m8kw, samples=4, sample_mask=0xF, width=8, height=4)
    m8_4x = [
        Fragment(x, 0, depth=0x600, color=rgba(1 + x, 2, 3, 4),
                 coverage=0xF, sample_depths=m8_depths(0x600)[:4])
        for x in (0, 2)
    ]
    cases.append(Case("w8_samples4_fallback", m8_4x, wide_mode=1,
                      wide4_normal_mode=2,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 2, 0, 0, 0),
                      **m8_4x_kw))
    m8_ez_kw = dict(m8kw, early_z=True, depth_write=False,
                    count_out=W4_COUNT, width=8, height=4)
    cases.append(Case("w8_earlyz_fallback", m8_indep[:2], wide_mode=1,
                      wide4_normal_mode=2,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 2, 0, 0, 0),
                      **m8_ez_kw))
    m8_hiz_kw = dict(m8kw, early_z=True, hiz_enable=True, depth_write=False,
                     count_out=W4_COUNT, width=8, height=4)
    cases.append(Case("w8_earlyz_hiz_fallback", m8_indep[:2], wide_mode=1,
                      wide4_normal_mode=2,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 2, 0, 0, 0),
                      **m8_hiz_kw))
    cases.append(Case("w8_neg_normal3", m8_indep[:2], wide_mode=1,
                      wide4_normal_mode=3,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                      **m8kw))
    cases.append(Case("w8_neg_reserved_bits", m8_indep[:2], wide_mode=1,
                      wide4_normal_mode=1, wide4_reserved_bits=0x10,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                      **m8kw))
    cases.append(Case("w8_neg_conflict", m8_indep[:2], wide_mode=1,
                      wide4_mode=1, wide4_normal_mode=1,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                      **m8kw))
    cases.append(Case("w8_mode0_ignores_normal", m8_indep[:2], wide_mode=0,
                      wide4_normal_mode=2,
                      expect_wide=(0, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                      **m8kw))
    cases.append(Case("w8_mode0_ignores_reserved", m8_indep[:2],
                      wide_mode=0, wide4_normal_mode=2,
                      wide4_reserved_bits=0x10,
                      expect_wide=(0, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                      **m8kw))

    # Seeded random 8x MSAA normal-fragment differential (pair/quad).
    rng8 = random.Random(0x6A5D8)
    for t in range(16):
        w8 = 1 if (t % 2 == 0) else 2
        lanes = 2 if w8 == 1 else 4
        width = rng8.choice([4, 8, 16])
        height = rng8.choice([2, 4, 8])
        n = lanes * rng8.randint(1, 2)
        cfmt = rng8.randrange(4)
        dfmt = rng8.choice([DEPTH_D24, DEPTH_D24S8, DEPTH_D32])
        st = dfmt != DEPTH_D24 and rng8.random() < 0.5
        frags = []
        for _ in range(n):
            depths = tuple(rng8.randrange(0x800) for _ in range(8))
            frags.append(Fragment(
                rng8.randrange(width), rng8.randrange(height),
                depth=depths[0], color=rng8.getrandbits(32),
                color64=rng8.getrandbits(64),
                coverage=rng8.randrange(1, 256), sample_depths=depths))
        kw = dict(
            width=width, height=height, samples=8, sample_mask=0xFF,
            color_format=cfmt, depth_format=dfmt,
            depth_enable=rng8.random() < 0.75,
            depth_write=rng8.random() < 0.6,
            depth_func=rng8.randrange(8),
            blend_mode=rng8.randrange(9),
            write_mask=rng8.randrange(1, 16),
            stencil_enable=st, stencil_func=rng8.randrange(8),
            stencil_ref=rng8.randrange(256),
            stencil_read_mask=rng8.randrange(256),
            stencil_write_mask=rng8.randrange(256),
            stencil_sfail=rng8.randrange(8), stencil_zfail=rng8.randrange(8),
            stencil_zpass=rng8.randrange(8),
            init_depth_word=0x400,
            init_stencil_byte=(rng8.randrange(256)
                               if dfmt == DEPTH_D32 else None),
            depth_bounds_enable=rng8.random() < 0.25,
            depth_bounds_min=rng8.randrange(0x600),
            depth_bounds_max=rng8.randrange(0x600, 0xC00),
            depth_bias=rng8.randint(-64, 64),
            query_addr=(QUERY_ADDR if rng8.random() < 0.25 else 0),
        )
        if st and dfmt == DEPTH_D24S8:
            kw["init_depth_word"] = (
                (rng8.randrange(256) << 24) | 0x400)
            # Scenario initial_for_case overwrites all depth words with the
            # same packed value, matching the mixed depth/stencil test.
        cases.append(Case(f"w8rand{t:02d}_m{w8}_serial", frags,
                          wide_mode=0, **kw))
        cases.append(Case(
            f"w8rand{t:02d}_m{w8}_wide", frags, wide_mode=1,
            wide4_normal_mode=w8,
            expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
            auto_wide4=True, **kw))

    # Seeded random 4x MSAA early-Z/Hi-Z differential (40 fresh jobs).
    rng4 = random.Random(0x6A5D4)
    for t in range(40):
        w4 = 1 if (t % 2 == 0) else 2
        lanes = 2 if w4 == 1 else 4
        width = rng4.choice([8, 16, 32])
        height = rng4.choice([4, 8])
        n = lanes * rng4.randint(1, 3)
        dfmt = rng4.choice([DEPTH_D24, DEPTH_D24S8, DEPTH_D32])
        st = (dfmt != DEPTH_D24) and (rng4.random() < 0.5)
        hz = rng4.random() < 0.45
        base_depth = rng4.choice([0x100, 0x200, 0x400])
        st_val = rng4.randrange(256)
        if dfmt == DEPTH_D24S8:
            init_depth = (st_val << 24) | base_depth
        else:
            init_depth = base_depth
        if hz:
            d_f = rng4.choice([DEPTH_LESS, DEPTH_LEQUAL, DEPTH_ALWAYS,
                               DEPTH_GREATER, DEPTH_GEQUAL])
            depth_w = False
        else:
            d_f = rng4.randrange(8)
            depth_w = False
        frags = []
        for _ in range(n):
            x = rng4.randrange(width)
            y = rng4.randrange(height)
            cov = rng4.randrange(16)
            depths = tuple(rng4.randrange(base_depth * 2 + 1)
                           for _ in range(4))
            frags.append(Fragment(x, y, depth=depths[0],
                                  color=rng4.getrandbits(32),
                                  coverage=cov, sample_depths=depths))
        kw = dict(
            width=width, height=height, samples=4, sample_mask=0xF,
            early_z=True, depth_enable=True, depth_write=depth_w,
            depth_func=d_f, depth_format=dfmt, count_out=W4_COUNT,
            init_depth_word=init_depth, init_stencil_byte=(st_val
                                                           if dfmt == DEPTH_D32
                                                           else None),
            stencil_enable=st, stencil_func=rng4.randrange(8),
            stencil_ref=rng4.randrange(256),
            stencil_read_mask=rng4.randrange(256),
            stencil_write_mask=0,
            stencil_sfail=STENCIL_KEEP, stencil_zfail=STENCIL_KEEP,
            stencil_zpass=STENCIL_KEEP,
            depth_bounds_enable=rng4.random() < 0.25,
            depth_bounds_min=rng4.randrange(0x800),
            depth_bounds_max=rng4.randrange(0x800, 0x1000),
            depth_bias=rng4.randint(-64, 64),
            hiz_enable=hz,
        )
        cases.append(Case(f"w4rand{t:02d}_m{w4}_serial", frags, wide_mode=0,
                          **kw))
        cases.append(Case(f"w4rand{t:02d}_m{w4}_wide", frags, wide_mode=1,
                          wide4_mode=w4, auto_wide4=True,
                          expect_wide=(1, 0, 0, 0, 0, 0, 0, 0), **kw))

    # Seeded random early-Z differential for wide pair/quad (80 fresh jobs).
    rng = random.Random(0x6A5D3)
    for t in range(80):
        w3 = 1 if (t % 2 == 0) else 2
        lanes = 2 if w3 == 1 else 4
        width = rng.randint(1, 8)
        height = rng.randint(1, 4)
        n = lanes * rng.randint(1, 3)
        dfmt = rng.choice([DEPTH_D24, DEPTH_D24S8, DEPTH_D32])
        st = (dfmt != DEPTH_D24) and (rng.random() < 0.5)
        st_noop_ops = rng.random() < 0.5
        frags = [Fragment(rng.randrange(width), rng.randrange(height),
                          depth=rng.getrandbits(24),
                          color=rng.getrandbits(32))
                 for _ in range(n)]
        kw = dict(
            width=width, height=height, early_z=True,
            depth_enable=rng.random() < 0.8, depth_write=False,
            depth_func=rng.randrange(8), depth_format=dfmt,
            stencil_enable=st, stencil_func=rng.randrange(8),
            stencil_ref=rng.randrange(256),
            stencil_read_mask=rng.randrange(256),
            stencil_write_mask=(0 if not st_noop_ops
                                else rng.randrange(256)),
            stencil_sfail=(STENCIL_KEEP if st_noop_ops else 0),
            stencil_zfail=(STENCIL_KEEP if st_noop_ops else 0),
            stencil_zpass=(STENCIL_KEEP if st_noop_ops else 0),
            depth_bounds_enable=rng.random() < 0.25,
            depth_bounds_min=rng.randrange(1 << 24),
            depth_bounds_max=rng.randrange(1 << 24),
            depth_bias=rng.randint(-256, 256),
            count_out=W3_COUNT,
        )
        cases.append(Case(
            f"w3rand{t:02d}_m{w3}_serial", frags, wide_mode=0, **kw))
        cases.append(Case(
            f"w3rand{t:02d}_m{w3}_wide", frags, wide_mode=1,
            wide3_mode=w3, auto_wide3=True,
            expect_wide=(1, 0, 0, 0, 0, 0, 0, 0), **kw))

    # ---- Batch 13: wide 8x MSAA MRT pairing (2/4 lanes, 1..3 targets) ----
    def m8_frags(n, seed=0):
        out = []
        for k in range(n):
            depths = tuple(0x700 - ((k + seed) % 5) * 0x20 - s * 2
                           for s in range(8))
            out.append(Fragment(
                (k * 2 + seed) % 8, (k // 3 + seed) % 4,
                depth=depths[0],
                color=rgba(10 + 20 * k, 30 + 5 * k, 50 + 7 * k, 0x80 + k),
                color1=rgb10a2(100 + 50 * k, 200 + 20 * k, 300 + 10 * k, 2),
                color2=rgba(70 + k * 9, 80 + k * 7, 90 + k * 5, 0xA0),
                color64=rgba16(0x1000 + 0x111 * k, 0x2000 + k,
                               0x3000 + 3 * k, 0x8000 + 0x101 * k),
                coverage=0xFF, sample_depths=depths))
        return out

    mrt2 = m8_frags(4)
    mrtkw = dict(samples=8, sample_mask=0xFF, depth_enable=True,
                 depth_write=True, depth_func=DEPTH_LESS,
                 blend_mode=BLEND_SRC_ALPHA, blend_mode1=BLEND_ADDITIVE,
                 blend_mode2=BLEND_ADDITIVE, write_mask=0xF,
                 write_mask1=0xF, write_mask2=0xF, width=8, height=4,
                 color_count=2, color_base1=0x6000, color_format1=1,
                 wide4_normal_mode=2)
    cases.append(Case("w8_mrt2_pair_serial", mrt2, wide_mode=0, **mrtkw))
    cases.append(Case("w8_mrt2_quad_wide", mrt2, wide_mode=1,
                                            expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 1, 4, 4, 0, 0, 0, 0, 0),
                      expect_full=(0,) * 7, **mrtkw))
    mrt3 = m8_frags(4, seed=1)
    mrt3kw = dict(mrtkw, color_count=3, color_base2=0x8000,
                  color_format2=0, wide4_normal_mode=1)
    cases.append(Case("w8_mrt3_pair_serial", mrt3, wide_mode=0, **mrt3kw))
    cases.append(Case("w8_mrt3_pair_wide", mrt3, wide_mode=1,
                                            expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 2, 4, 4, 0, 0, 0, 0, 0),
                      expect_full=(0,) * 7, **mrt3kw))
    # Same-pixel collision chain on two MRT targets.
    coll2 = [Fragment(1, 1, depth=0x700 - k * 0x40,
                      color=rgba(20 + 30 * k, 40 + k, 60, 0x80),
                      color1=rgb10a2(100 + 100 * k, 200 + 20 * k,
                                     300 + 10 * k, 2),
                      coverage=0xFF,
                      sample_depths=tuple(0x700 - k * 0x40 - s * 2
                                          for s in range(8)))
             for k in range(4)]
    ckw = dict(mrtkw, depth_func=DEPTH_LESS, blend_mode=BLEND_ADDITIVE,
               blend_mode1=BLEND_SRC_ALPHA)
    cases.append(Case("w8_mrt_collision_serial", coll2, wide_mode=0, **ckw))
    cases.append(Case("w8_mrt_collision_wide", coll2, wide_mode=1,
                                            expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 1, 4, 4, 0, 0, 1, 1, 0),
                      expect_full=(0,) * 7, **ckw))
    # RGBA16 target-0 plus 32-bit target-1.
    rg16 = m8_frags(4, seed=2)
    rg16kw = dict(mrtkw, color_format=COLOR_RGBA16,
                  color_format1=COLOR_RGBA8, blend_mode=BLEND_ADDITIVE,
                  blend_mode1=BLEND_SRC_ALPHA, color_base1=0x8000)
    cases.append(Case("w8_mrt_rgba16_serial", rg16, wide_mode=0, **rg16kw))
    cases.append(Case("w8_mrt_rgba16_wide", rg16, wide_mode=1,
                                            expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_wide4=(1, 1, 1, 4, 4, 0, 0, 0, 0, 0),
                      expect_full=(0,) * 7, **rg16kw))
    # MRT tail: 6 fragments = one quad + two serial fallback fragments.
    tail6 = m8_frags(6, seed=3)
    cases.append(Case("w8_mrt_tail_serial", tail6, wide_mode=0, **mrtkw))
    cases.append(Case("w8_mrt_tail_wide", tail6, wide_mode=1,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 0),
                      expect_wide4=(1, 1, 1, 4, 4, 0, 2, 0, 0, 0),
                      expect_full=(0,) * 7, **mrtkw))

    # ---- Batch 13: oct-lane 1x normal / early-Z / Hi-Z ----
    octfrags = [Fragment(i % 4, i // 4, depth=0x100 + i * 3,
                         color=rgba(10 + i, 20 + i, 30 + i, 0x80))
                for i in range(10)]
    octkw = dict(depth_enable=True, depth_write=True,
                 depth_func=DEPTH_LESS, blend_mode=BLEND_SRC_ALPHA,
                 write_mask=0xF, width=4, height=4)
    cases.append(Case("oct_normal_serial", octfrags, wide_mode=0, **octkw))
    cases.append(Case("oct_normal_wide", octfrags, wide_mode=1,
                      full_group_lanes=1,
                      expect_wide=(1, 0, 0, 0, 2, 0, 0, 0),
                      expect_full=(1, 1, 8, 2, 1, 0, 0), **octkw))
    # Oct group ineligible (4x MSAA) falls back to serial with evidence.
    oct4 = [Fragment(0, 0, depth=0x100, color=rgba(1, 2, 3, 4),
                     coverage=0xF, sample_depths=(1, 2, 3, 4)),
            Fragment(1, 0, depth=0x100, color=rgba(5, 6, 7, 8),
                     coverage=0xF, sample_depths=(1, 2, 3, 4))]
    cases.append(Case("oct_fallback_msaa", oct4, wide_mode=1,
                      full_group_lanes=1, samples=4, sample_mask=0xF,
                      width=4, height=2, depth_enable=True,
                      depth_write=True, depth_func=DEPTH_LESS,
                      expect_full=(1, 0, 0, 2, 0, 0, 0)))
    # Oct early-Z and Hi-Z.
    ez8 = [Fragment(i % 4, i // 4, depth=0x100 + ((i * 37) % 0x200))
           for i in range(8)]
    ezkw = dict(depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                early_z=True, count_out=0x1F300, width=4, height=2,
                init_depth_word=0x180)
    cases.append(Case("oct_earlyz_serial", ez8, wide_mode=0, **ezkw))
    cases.append(Case("oct_earlyz_wide", ez8, wide_mode=1,
                      full_group_lanes=2,
                      expect_full=(1, 1, 8, 0, 1, 0, 0), **ezkw))
    hiz8 = [Fragment(i % 4, i // 4, depth=0x400 + i)
            for i in range(8)]
    hizkw = dict(ezkw, hiz_enable=True, width=8, height=8,
                 init_depth_word=0x100)
    cases.append(Case("oct_hiz_serial", hiz8, wide_mode=0, **hizkw))
    cases.append(Case("oct_hiz_wide", hiz8, wide_mode=1,
                      full_group_lanes=2,
                      expect_full=(1, 1, 8, 0, 1, 0, 0), **hizkw))

    # ---- Batch 13: extended blend/logic matrix ----
    ebf = [Fragment(0, 0, color=rgba(50, 100, 150, 64)),
           Fragment(1, 0, color=rgba(200, 30, 90, 180)),
           Fragment(0, 0, color=rgba(15, 25, 35, 45))]
    for tag, fmt, entries, const, extra in (
        ("rgba8_factors", COLOR_RGBA8,
         ((6, 1, 0, 0, False), (1, 7, 1, 0, False)), 0xFFFFFFFF, {}),
        ("rgba8_logic", COLOR_RGBA8,
         ((0, 0, 0, 6, True), (0, 0, 0, 7, True)), 0xFFFFFFFF, {}),
        ("srgb_ops", COLOR_SRGB8A8,
         ((2, 5, 0, 0, False), (10, 11, 2, 0, False)), 0x336699CC, {}),
        ("rgb10a2_ops", COLOR_RGB10A2,
         ((4, 9, 0, 0, False), (14, 1, 3, 0, False)), 0x11223344, {}),
        ("rgba16_const", COLOR_RGBA16,
         ((10, 13, 0, 0, False), (2, 4, 4, 0, False)), 0x80FF4020,
         dict(blend_mode=BLEND_SRC_ALPHA)),
    ):
        kw = dict(color_format=fmt, width=4, height=2,
                  ext_blend_enable=True, ext_blend=entries,
                  ext_const_color=const, write_mask=0xF, **extra)
        if fmt == COLOR_RGBA16:
            f = [Fragment(x.x, x.y, color64=rgba16(
                0x8000 + x.x * 0x100, 0x4000, 0x2000, 0xC000))
                 for x in ebf]
        else:
            f = ebf
        cases.append(Case(f"eb_{tag}_serial", f, wide_mode=0,
                          expect_full=(1, 0, 0, len(f), 0, 0, 0), **kw))
        cases.append(Case(f"eb_{tag}_wide", f, wide_mode=1,
                          expect_full=(1, 0, 0, 1, 0, 0, 0), **kw))
    # MRT extended blend on two targets.
    ebmrt = [Fragment(0, 0, color=rgba(50, 100, 150, 64),
                      color1=rgba(200, 30, 90, 180))]
    ebkw = dict(color_count=2, color_base1=0x6000, width=4, height=2,
                ext_blend_enable=True,
                ext_blend=((6, 1, 0, 0, False), (2, 5, 2, 0, False)),
                ext_const_color=0xFFFFFFFF, write_mask=0xF,
                write_mask1=0xF)
    cases.append(Case("eb_mrt_serial", ebmrt, wide_mode=0,
                      expect_full=(1, 0, 0, 1, 0, 0, 0), **ebkw))
    cases.append(Case("eb_mrt_wide", ebmrt, wide_mode=1,
                      expect_full=(1, 0, 0, 1, 0, 0, 0), **ebkw))
    # Negative ext blend encodings reject loudly.
    for tag, bad in (("factor", ((15, 0, 0, 0, False),) * 4),
                     ("op", ((0, 0, 5, 0, False),) * 4)):
        cases.append(Case(f"eb_neg_{tag}", ebmrt[:1], wide_mode=1,
                          ext_blend_enable=True, ext_blend=bad,
                          width=4, height=2,
                          expect_full=(0, 0, 0, 0, 0, 0, 1)))

    # ---- Batch 15: extended blend/logic on wide pair/quad/oct/8x MRT ----
    ebp = [
        Fragment(0, 0, color=rgba(50, 100, 150, 64)),
        Fragment(0, 1, color=rgba(200, 30, 90, 180)),
        Fragment(0, 2, color=rgba(15, 25, 35, 45)),
        Fragment(0, 3, color=rgba(90, 110, 130, 200)),
    ]
    ebwide = dict(width=32, height=4, blend_mode=BLEND_SRC_ALPHA,
                  ext_blend_enable=True,
                  ext_blend=((6, 1, 0, 0, False), (2, 5, 2, 0, False),
                             (4, 9, 0, 0, False), (14, 1, 3, 0, False)),
                  ext_const_color=0x11223344, write_mask=0xF)
    cases.append(Case("eb_pair_serial", ebp, wide_mode=0,
                      expect_full=(1, 0, 0, 4, 0, 0, 0), **ebwide))
    cases.append(Case("eb_pair_wide", ebp, wide_mode=1,
                      expect_wide=(1, 1, 2, 4, 0, 0, 0, 0),
                      expect_full=(1, 0, 0, 0, 0, 0, 0), **ebwide))
    cases.append(Case("eb_quad_serial", ebp, wide_mode=0,
                      expect_full=(1, 0, 0, 4, 0, 0, 0), **ebwide))
    cases.append(Case("eb_quad_wide", ebp, wide_mode=1, wide_group=1,
                      expect_wide2=(1, 1, 4, 0, 0, 0),
                      expect_full=(1, 0, 0, 0, 0, 0, 0), **ebwide))
    # 8x MRT ext blend in pair/quad mode.
    eb8 = [
        Fragment(k % 4, k // 4, depth=0x700 - k * 0x10,
                 color=rgba(20 + 10 * k, 40 + k, 60, 0x80),
                 color1=rgb10a2(100 + 30 * k, 200, 300, 2),
                 coverage=0xFF,
                 sample_depths=tuple(0x700 - k * 0x10 - s * 2
                                     for s in range(8)))
        for k in range(4)
    ]
    eb8kw = dict(samples=8, sample_mask=0xFF, depth_enable=True,
                 depth_write=True, depth_func=DEPTH_LESS,
                 color_count=2, color_base1=0x8000,
                 color_format1=COLOR_RGB10A2, write_mask=0xF,
                 write_mask1=0xF, width=8, height=4,
                 init_depth_word=0x00000800, ext_blend_enable=True,
                 ext_blend=((6, 1, 0, 0, False), (2, 5, 2, 0, False),
                            (4, 9, 0, 0, False), (14, 1, 3, 0, False)),
                 ext_const_color=0x11223344)
    cases.append(Case("eb8_mrt_serial", eb8, wide_mode=0,
                      expect_full=(1, 0, 0, 4, 0, 0, 0), **eb8kw))
    cases.append(Case("eb8_mrt_quad_wide", eb8, wide_mode=1,
                      wide4_normal_mode=2, auto_wide4=True,
                      expect_wide=(1, 0, 0, 0, 0, 0, 0, 0),
                      expect_full=(1, 0, 0, 0, 0, 0, 0), **eb8kw))
    # Oct-lane 1x normal extended blend (distinct colour lines).
    ebOct = [
        Fragment(0, y, color=rgba(20 + 10 * y, 40 + y, 60, 0x80))
        for y in range(8)
    ]
    ebOctKw = dict(width=32, height=8, depth_enable=True, depth_write=True,
                   depth_func=DEPTH_LESS, blend_mode=BLEND_SRC_ALPHA,
                   ext_blend_enable=True,
                   ext_blend=((6, 1, 0, 0, False), (2, 5, 2, 0, False),
                              (4, 9, 0, 0, False), (14, 1, 3, 0, False)),
                   ext_const_color=0x11223344, write_mask=0xF)
    cases.append(Case("eb_oct_serial", ebOct, wide_mode=0,
                      expect_full=(1, 0, 0, 8, 0, 0, 0), **ebOctKw))
    cases.append(Case("eb_oct_wide", ebOct, wide_mode=1,
                      full_group_lanes=1,
                      expect_full=(1, 1, 8, 0, 0, 0, 0), **ebOctKw))

    # ---- Batch 15: arbitrary 2D partial clear/resolve ----
    rect2d = (1 | (1 << 8) | (2 << 16) | (2 << 24))
    pclr2 = dict(width=4, height=4, clear_mask=0x7,
                 clear_color0=0x11223344, clear_depth=0x123456,
                 clear_stencil=0x5A, depth_format=DEPTH_D32,
                 partial_enable=True, partial_rect=rect2d)
    cases.append(Case("partial2d_clear_serial", [], wide_mode=0,
                      expect_full=(1, 0, 0, 0, 0, 0, 0), **pclr2))
    cases.append(Case("partial2d_clear_wide", [], wide_mode=1,
                      expect_full=(1, 0, 0, 0, 0, 0, 0), **pclr2))
    pres2 = dict(width=4, height=4, samples=4, sample_mask=0xF,
                 resolve_enable=True, resolve_base=0x18000,
                 resolve_depth_mode=2, resolve_stencil_mode=4,
                 resolve_depth_base=0x19000, resolve_stencil_base=0x1A000,
                 depth_format=DEPTH_D32, partial_enable=True,
                 partial_rect=rect2d, resolve_sample_mask=0x5)
    cases.append(Case("partial2d_resolve_serial", [], wide_mode=0,
                      expect_full=(1, 0, 0, 0, 0, 0, 0), **pres2))
    cases.append(Case("partial2d_resolve_wide", [], wide_mode=1,
                      expect_full=(1, 0, 0, 0, 0, 0, 0), **pres2))

    # ---- Batch 13: stencil-shadow early-Z/Hi-Z ----
    # ---- Batch 13: stencil-shadow early-Z/Hi-Z ----
    shf = [Fragment(0, 0, depth=0x200), Fragment(0, 0, depth=0x100),
           Fragment(1, 0, depth=0x300)]
    for tag, dfmt, sbase in (("d24s8", DEPTH_D24S8, 0x14000),
                             ("d32", DEPTH_D32, 0x14000)):
        shkw = dict(depth_enable=True, depth_write=True,
                    depth_func=DEPTH_LESS, depth_format=dfmt,
                    stencil_enable=True, stencil_func=STENCIL_ALWAYS,
                    stencil_ref=0x5A, stencil_write_mask=0xFF,
                    stencil_sfail=STENCIL_INCR_SAT,
                    stencil_zfail=STENCIL_INCR_SAT,
                    stencil_zpass=STENCIL_REPLACE,
                    width=4, height=2)
        cases.append(Case(f"shadow_{tag}_serial", shf, wide_mode=0, **shkw))
        cases.append(Case(f"shadow_{tag}_wide", shf, wide_mode=1,
                          early_z=True, stencil_shadow=True,
                          expect_full=(1, 0, 0, 3, 0, 0, 0), **shkw))
    # Shadow Hi-Z with zpass mutating only.
    shhz = dict(depth_enable=True, depth_write=False,
                depth_func=DEPTH_LESS, depth_format=DEPTH_D24S8,
                stencil_enable=True, stencil_func=STENCIL_ALWAYS,
                stencil_ref=0x5A, stencil_write_mask=0xFF,
                stencil_sfail=STENCIL_KEEP, stencil_zfail=STENCIL_KEEP,
                stencil_zpass=STENCIL_REPLACE,
                early_z=True, hiz_enable=True, stencil_shadow=True,
                width=8, height=8)
    cases.append(Case("shadow_hiz_wide", [Fragment(0, 0, depth=1)],
                      wide_mode=1, init_depth_word=0x100,
                      expect_full=(1, 0, 0, 1, 0, 0, 0), **shhz))
    # MSAA stencil-shadow early-Z uses the exact serial fallback path (4x/8x
    # grouped shadow mutation is not claimed) with full/wide4 fallback
    # counters; verify byte-exact stencil mutation and compaction vs model.
    for mtag, samples, smask in (("4x", 4, 0xF), ("8x", 8, 0xFF)):
        for stag, dfmt in (("d24s8", DEPTH_D24S8), ("d32", DEPTH_D32)):
            sdepths = tuple(0x200 - i * 8 - s * 2 for i in range(4)
                            for s in [0])
            frags_sh = [
                Fragment(0, 0, depth=0x100, coverage=smask,
                         sample_depths=tuple(0x100 + s * 2
                                             for s in range(samples))),
                Fragment(0, 0, depth=0x200, coverage=smask,
                         sample_depths=tuple(0x220 + s * 2
                                             for s in range(samples))),
                Fragment(1, 0, depth=0x180, coverage=smask,
                         sample_depths=tuple(0x180 + s * 2
                                             for s in range(samples))),
                Fragment(2, 0, depth=0x300, coverage=smask,
                         sample_depths=tuple(0x300 + s * 2
                                             for s in range(samples))),
            ]
            mskw = dict(
                samples=samples, sample_mask=smask, width=4, height=2,
                depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                depth_format=dfmt, stencil_enable=True,
                stencil_func=STENCIL_ALWAYS, stencil_ref=0x5A,
                stencil_write_mask=0xFF, stencil_sfail=STENCIL_INCR_SAT,
                stencil_zfail=STENCIL_INCR_SAT,
                stencil_zpass=STENCIL_REPLACE, early_z=True,
                stencil_shadow=True, init_depth_word=0x5A000200,
                init_stencil_byte=0x10)
            cases.append(Case(f"shadow_msaa_{mtag}_{stag}_wide_serial",
                              frags_sh, wide_mode=0,
                              expect_full=(1, 0, 0, 4, 0, 0, 0), **mskw))
            cases.append(Case(f"shadow_msaa_{mtag}_{stag}_wide",
                              frags_sh, wide_mode=1, wide4_mode=2,
                              expect_wide=(1, 0, 0, 0, len(frags_sh), 0, 0, 0),
                              expect_wide4=(1, 0, 0, 0, 0, 0, len(frags_sh),
                                            0, 0, 0),
                              expect_full=(1, 0, 0, len(frags_sh), 0, 0, 0),
                              **mskw))
    # Mutating zfail with Hi-Z shadow rejects loudly.
    cases.append(Case("shadow_hiz_neg", [Fragment(0, 0, depth=1)],
                      wide_mode=1, init_depth_word=0x100,
                      **{**shhz, "stencil_zfail": STENCIL_INCR_SAT}))

    # ---- Batch 13: partial resolve/clear + alias rejection ----
    pclr = dict(width=4, height=4, clear_mask=0x1,
                clear_color0=0x11223344, partial_enable=True,
                partial_rect=(0 | (1 << 8) | (4 << 16) | (2 << 24)))
    cases.append(Case("partial_clear_serial", [], wide_mode=0,
                      expect_full=(1, 0, 0, 0, 0, 0, 0), **pclr))
    cases.append(Case("partial_clear_wide", [], wide_mode=1,
                      expect_full=(1, 0, 0, 0, 0, 0, 0), **pclr))
    pres = dict(width=4, height=4, samples=4, sample_mask=0xF,
                resolve_enable=True, resolve_base=0x18000,
                partial_enable=True,
                partial_rect=(0 | (1 << 8) | (4 << 16) | (2 << 24)),
                resolve_sample_mask=0x5)
    cases.append(Case("partial_resolve_serial", [], wide_mode=0,
                      expect_full=(1, 0, 0, 0, 0, 0, 0), **pres))
    cases.append(Case("partial_resolve_wide", [], wide_mode=1,
                      expect_full=(1, 0, 0, 0, 0, 0, 0), **pres))
    alias = dict(width=4, height=4, samples=4, sample_mask=0xF,
                 resolve_enable=True, resolve_base=0x4000,
                 alias_check=True)
    cases.append(Case("alias_resolve_neg", [], wide_mode=1,
                      expect_full=(0, 0, 0, 0, 0, 0, 1), **alias))
    # Selector-3 oct MSAA conflict; group selector without wide mode.
    cases.append(Case("oct_neg_group3_conflict", octfrags[:1], wide_mode=1,
                      full_group_lanes=3, wide4_normal_mode=1,
                      width=4, height=4,
                      expect_wide4=(1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                      expect_full=(0, 0, 0, 0, 0, 0, 1)))
    cases.append(Case("oct_neg_mode0", octfrags[:1], wide_mode=0,
                      full_group_lanes=1, width=4, height=4,
                      expect_full=(0, 0, 0, 0, 0, 0, 1)))

    # ---- Batch 15: oct-lane 4x/8x MSAA normal/MRT grouping (selector 3) ----
    for mtag, samples, smask in (("4x", 4, 0xF), ("8x", 8, 0xFF)):
        depths = tuple(0x700 - s * 2 for s in range(samples))
        octm = [
            Fragment(k % 4, k // 4,
                     depth=depths[0],
                     color=rgba(20 + 10 * k, 40 + k, 60, 0x80),
                     color1=rgb10a2(100 + 30 * k, 200, 300, 2),
                     coverage=smask, sample_depths=depths)
            for k in range(8)
        ]
        # Same-pixel chain across lanes 0/4 and shared lines.
        octmc = [
            Fragment(1, 1, depth=depths[0],
                     color=rgba(10 + 20 * k, 30, 50, 0x80 + k),
                     color1=rgb10a2(100 + 10 * k, 200 + k, 300, 2),
                     coverage=smask, sample_depths=depths)
            for k in range(8)
        ]
        fkw = dict(samples=samples, sample_mask=smask, width=4, height=4,
                   depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
                   blend_mode=BLEND_SRC_ALPHA, blend_mode1=BLEND_ADDITIVE,
                   write_mask=0xF, write_mask1=0xF, color_count=2,
                   color_base1=0x8000, color_format1=COLOR_RGB10A2,
                   init_depth_word=0x00000700)
        cases.append(Case(f"octmsaa_{mtag}_mrt_serial", octm, wide_mode=0,
                          **fkw))
        cases.append(Case(f"octmsaa_{mtag}_mrt_wide", octm, wide_mode=1,
                          full_group_lanes=3,
                          expect_full=(1, 1, 8, 0, 1, 0, 0), **fkw))
        cases.append(Case(f"octmsaa_{mtag}_collision_serial", octmc,
                          wide_mode=0, **fkw))
        cases.append(Case(f"octmsaa_{mtag}_collision_wide", octmc,
                          wide_mode=1, full_group_lanes=3,
                          expect_full=(1, 1, 8, 0, 1, 1, 0), **fkw))
        # Single-target 10-fragment oct group + 2 serial tail fragments.
        tail = octm[:2]
        cases.append(Case(f"octmsaa_{mtag}_tail_serial", octm + tail,
                          wide_mode=0, **{**fkw, "color_count": 1}))
        cases.append(Case(f"octmsaa_{mtag}_tail_wide", octm + tail,
                          wide_mode=1, full_group_lanes=3,
                          expect_full=(1, 1, 8, 2, 1, 0, 0),
                          **{**fkw, "color_count": 1}))

    return cases


def elaborate() -> None:
    env = dict(os.environ)
    env["AURORA_ROP_WIDE"] = "1"
    rel = os.path.relpath(RTL_DIR, os.path.join(ROOT, "hw"))
    subprocess.check_call(
        [os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
         f"runMain aurora.ROPGen {rel}"],
        cwd=ROOT, env=env)


def build_sim() -> None:
    jobs = os.environ.get("JOBS", "2")
    os.makedirs(OBJ_DIR, exist_ok=True)
    cmd = (
        f"source scripts/env.sh && exec verilator --cc --exe --build -O1 "
        f"-j {jobs} --top-module ROP -Mdir '{OBJ_DIR}' -o rop_sim "
        f"-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE "
        f"-Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN "
        f"-CFLAGS -DAURORA_ROP_WIDE_TB "
        f"'{os.path.join(RTL_DIR, 'ROP.sv')}' "
        f"'{os.path.join(ROOT, 'tests/rop/tb_rop.cpp')}'"
    )
    subprocess.check_call(["bash", "-c", cmd], cwd=ROOT)


def scenario_line(cfg: RopConfig) -> str:
    fields = [
        cfg.frag_base, cfg.color_base, cfg.depth_base, cfg.frag_count,
        cfg.width, cfg.height, int(cfg.depth_enable), int(cfg.depth_write),
        cfg.depth_func, cfg.blend_mode, cfg.write_mask,
        cfg.color_format, cfg.depth_format, int(cfg.stencil_enable),
        cfg.stencil_func, cfg.stencil_ref, cfg.stencil_read_mask,
        cfg.stencil_write_mask, cfg.stencil_sfail, cfg.stencil_zfail,
        cfg.stencil_zpass, cfg.stencil_base, cfg.clear_mask,
        cfg.clear_color0, cfg.clear_color1, cfg.clear_depth,
        cfg.clear_stencil, cfg.samples, cfg.sample_mask, cfg.resolve_base,
        int(cfg.resolve_enable), int(cfg.early_z), cfg.count_out,
        int(cfg.depth_bounds_enable), cfg.depth_bounds_min,
        cfg.depth_bounds_max, cfg.depth_bias, int(cfg.hiz_enable),
        cfg.resolve_base1, cfg.resolve_base2, cfg.resolve_base3,
        cfg.clear_color0_1, cfg.clear_color0_2, cfg.clear_color0_3,
        int(cfg.query_addr),
        cfg.resolve_depth_mode, cfg.resolve_stencil_mode,
        cfg.resolve_depth_base, cfg.resolve_stencil_base,
        int(cfg.alpha_to_coverage), int(cfg.alpha_to_one),
        int(cfg.wide_mode), int(cfg.wide_group), int(cfg.wide3_mode),
        int(cfg.wide4_mode), cfg.color_count,
        int(getattr(cfg, "atom_mode", 0)),
        int(getattr(cfg, "atom_format", 0)),
        int(getattr(cfg, "atom_op", 0)),
        int(getattr(cfg, "atom_reserved", False)),
        cfg.color_base1, cfg.write_mask1,
        int(getattr(cfg, "wide4_normal_mode", 0)),
        int(getattr(cfg, "wide4_reserved_bits", 0)),
        cfg.color_base2, cfg.color_base3,
        cfg.color_format1, cfg.color_format2, cfg.color_format3,
        cfg.blend_mode1, cfg.blend_mode2, cfg.blend_mode3,
        cfg.write_mask2, cfg.write_mask3,
        full_ctl_value(cfg),
        *[full_blend_raw(e) for e in cfg.ext_blend],
        cfg.ext_const_color, cfg.partial_rect,
        ((cfg.resolve_sample_mask & 0xFF) |
         (0x100 if cfg.skip_zero_resolve_base else 0)),
    ]
    return "job " + " ".join(str(int(v)) for v in fields)


def full_ctl_value(cfg: RopConfig) -> int:
    v = ((1 if cfg.ext_blend_enable else 0) |
         (2 if cfg.stencil_shadow else 0) |
         (4 if cfg.partial_enable else 0) |
         (8 if cfg.alias_check else 0) |
         ((cfg.full_group_lanes & 3) << 4) |
         (0x40 if cfg.full_reserved else 0))
    return v


def full_blend_raw(entry) -> int:
    sf, df, op, logic, logic_en = entry
    return ((sf & 0xF) | ((df & 0xF) << 4) | ((op & 7) << 8) |
            ((logic & 0xF) << 11) | ((1 if logic_en else 0) << 15))


JOB_RE = re.compile(
    r"job (\d+) passed=(\d+) fault=(\d+) cleared=(\d+) lines=(\d+) "
    r"cycles=(\d+) ez=(\d+)/(\d+)/(\d+) ezcycles=(\d+) "
    r"hz=(\d+)/(\d+)/(\d+)/(\d+) hz1=(\d+)/(\d+) hz2=(\d+)/(\d+) hzl=(\d+) "
    r"wide=(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+) "
    r"wide2=(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+) "
    r"wide3=(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+) "
    r"wide4=(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+) "
    r"full=(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)")


def initial_for_case(case: "Case") -> bytearray:
    base = initial_memory()
    if case.init_depth_word is not None:
        npix = case.width * case.height
        nwords = npix * max(case.samples, 1)
        for i in range(nwords):
            struct.pack_into("<I", base, DEPTH_BASE + 4 * i,
                             case.init_depth_word & 0xFFFFFFFF)
    if case.init_stencil_byte is not None:
        npix = case.width * case.height
        nbytes = npix * max(case.samples, 1)
        for i in range(nbytes):
            base[STENCIL_BASE + i] = case.init_stencil_byte & 0xFF
    if case.samples >= 4:
        for i, frag in enumerate(case.fragments):
            off = FRAG_BASE + i * 128
            base[off:off + 128] = frag.msaa_record(case.samples)
    else:
        write_fragments(base, FRAG_BASE, case.fragments)
    return base


def expected_wide4(case: "Case", base: bytearray, res) -> tuple:
    """Independent expected ROP_WIDE4_* counters from the Python model.

    For eligible 4x early-Z jobs, per-fragment pass/Hi-Z decisions come from
    prefix runs of the reference model on fresh copies of the initial image.
    For eligible 8x normal jobs the same prefix runs give exact per-fragment
    pass flags in serial order; group/line/hazard/collision accounting mirrors
    the documented owner-line grouping contract. Reserved/conflicting control
    encodings fault before work and report a single jobs-counter increment.
    """
    cfg = case.config()
    normal_mode = getattr(cfg, "wide4_normal_mode", 0)
    reserved_bits = getattr(cfg, "wide4_reserved_bits", 0)
    full_group = getattr(cfg, "full_group_lanes", 0)
    if full_group == 3:
        return (0,) * 10
    if not (case.wide_mode == 1 and
            (case.wide4_mode != 0 or normal_mode != 0 or reserved_bits)):
        return (0,) * 10
    if (case.wide4_mode > 2 or normal_mode > 2 or reserved_bits != 0 or
            (case.wide4_mode != 0 and normal_mode != 0)):
        return (1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    if case.wide4_mode == 0:
        # Bounded 4x/8x MSAA normal-fragment pair/quad/oct grouping.
        lanes = 2 if normal_mode == 1 else 4
        eligible = (
            not cfg.early_z and not cfg.hiz_enable and not cfg.clear_mask and
            cfg.samples in (4, 8) and not cfg.resolve_enable and
            cfg.resolve_depth_mode == 0 and cfg.resolve_stencil_mode == 0 and
            not cfg.alpha_to_coverage and not cfg.alpha_to_one and
            full_group == 0)
        n = cfg.frag_count

        def fallback_count(start: int) -> int:
            if cfg.clear_mask:
                return 0
            cnt = 0
            for j in range(start, n):
                off = cfg.frag_base + j * 128
                x, y = struct.unpack_from("<II", base, off)
                if x >= cfg.width or y >= cfg.height:
                    break
                cnt += 1
            return cnt

        if not eligible:
            fb = (0 if cfg.clear_mask or
                  res.fault not in (0, FAULT_OUT_OF_RANGE)
                  else fallback_count(0))
            return (1, 0, 0, 0, 0, 0, fb, 0, 0, 0)
        if n < lanes:
            fb = (0 if res.fault not in (0, FAULT_OUT_OF_RANGE)
                  else fallback_count(0))
            return (1, 0, 0, 0, 0, 0, fb, 0, 0, 0)
        pass_cum = [0]
        for k in range(1, n + 1):
            copy = bytearray(base)
            pcfg = replace(
                cfg, frag_count=k, wide_mode=0, wide_group=0,
                wide3_mode=0, wide4_mode=0, wide4_normal_mode=0,
                wide4_reserved_bits=0, count_out=0, clear_mask=0,
                query_addr=0)
            pr = run_rop(copy, pcfg)
            pass_cum.append(pr.passed)
        pass_flag = [pass_cum[i + 1] > pass_cum[i] for i in range(n)]
        groups = fast = passed = rejected = hazards = collisions = 0
        need_depth = cfg.depth_enable or (
            cfg.stencil_enable and cfg.depth_format == DEPTH_D24S8)
        need_sep = cfg.stencil_enable and cfg.depth_format == DEPTH_D32
        mask_nz = cfg.write_mask != 0
        cstride = (8 if cfg.color_format == COLOR_RGBA16 else 4) * cfg.samples
        depth_stride = 4 * cfg.samples
        stencil_stride = cfg.samples
        smask = (1 << cfg.samples) - 1
        i = 0
        while i + lanes <= n:
            offs = [cfg.frag_base + (i + k) * 128 for k in range(lanes)]
            xy = [struct.unpack_from("<II", base, off) for off in offs]
            if any(x >= cfg.width or y >= cfg.height for x, y in xy):
                break
            groups += 1
            fast += lanes
            g_pass = sum(1 for k in range(lanes)
                         if pass_flag[i + k])
            passed += g_pass
            rejected += lanes - g_pass
            pixels = [y * cfg.width + x for x, y in xy]
            covs = [struct.unpack_from("<I", base, off + 64)[0] &
                    cfg.sample_mask & smask for off in offs]
            active = [c != 0 for c in covs]
            same_pixel = any(
                xy[a][0] == xy[b][0] and xy[a][1] == xy[b][1]
                for a in range(lanes) for b in range(a + 1, lanes))
            depth_lines = [
                ((cfg.depth_base + depth_stride * p) & ~63) for p in pixels]
            same_depth = need_depth and any(
                active[a] and active[b] and
                depth_lines[a] == depth_lines[b]
                for a in range(lanes) for b in range(a + 1, lanes))
            stencil_lines = [
                ((cfg.stencil_base + stencil_stride * p) & ~63)
                for p in pixels]
            same_stencil = need_sep and any(
                active[a] and active[b] and
                stencil_lines[a] == stencil_lines[b]
                for a in range(lanes) for b in range(a + 1, lanes))
            color_lines = [
                ((cfg.color_base + cstride * p) & ~63) for p in pixels]
            passing = [pass_flag[i + k] for k in range(lanes)]
            same_color = mask_nz and any(
                passing[a] and passing[b] and
                color_lines[a] == color_lines[b]
                for a in range(lanes) for b in range(a + 1, lanes))
            if same_pixel or same_depth or same_stencil or same_color:
                hazards += 1
            if same_pixel:
                collisions += 1
            i += lanes
        return (1, 1 if groups else 0, groups, fast, passed, rejected,
                fallback_count(i), hazards, collisions, 0)

    if case.wide4_mode == 3:
        return (1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    lanes = 2 if case.wide4_mode == 1 else 4
    n = cfg.frag_count
    eligible = (cfg.early_z and not cfg.clear_mask and
                cfg.samples in (4, 8) and
                not cfg.resolve_enable and
                cfg.resolve_depth_mode == 0 and
                cfg.resolve_stencil_mode == 0 and
                cfg.color_count == 1 and
                not cfg.alpha_to_coverage and not cfg.alpha_to_one and
                not getattr(cfg, "stencil_shadow", False) and
                full_group == 0)
    smask = (1 << cfg.samples) - 1
    depth_stride = 4 * cfg.samples
    stencil_stride = cfg.samples
    if not eligible:
        if cfg.clear_mask:
            fallback = 0
        elif res.fault == 0:
            fallback = n
        else:
            # Count fragments that complete sNext before an out-of-range lane.
            fallback = 0
            stride = 128 if cfg.samples >= 4 else 64
            for i in range(n):
                off = cfg.frag_base + i * stride
                x, y = struct.unpack_from("<II", base, off)
                if x >= cfg.width or y >= cfg.height:
                    break
                if cfg.samples in (4, 8):
                    cov = (struct.unpack_from("<I", base, off + 64)[0]
                           & cfg.sample_mask & smask)
                    if cov == 0:
                        continue
                # early-Z with mutating stencil etc rejects before sNext; for
                # unsupported faults the serial path stops at sNext/finish only
                # after successful fragments, which is an explicit test case.
                fallback += 1
        return (1, 0, 0, 0, 0, 0, fallback, 0, 0, 0)
    # Prefix model results give exact per-fragment pass and Hi-Z skip flags.
    pass_cum = [0]
    hz_cum = [0]
    for k in range(1, n + 1):
        copy = bytearray(base)
        pcfg = replace(cfg, frag_count=k, wide_mode=0, wide_group=0,
                       wide3_mode=0, wide4_mode=0,
                       wide4_normal_mode=0, wide4_reserved_bits=0,
                       count_out=0, clear_mask=0, query_addr=0)
        pr = run_rop(copy, pcfg)
        pass_cum.append(pr.passed)
        hz_cum.append(pr.hz_frags_skipped)
    pass_flag = [pass_cum[i + 1] > pass_cum[i] for i in range(n)]
    hz_flag = [hz_cum[i + 1] > hz_cum[i] for i in range(n)]
    need_depth = cfg.depth_enable or (cfg.stencil_enable and
                                      cfg.depth_format == DEPTH_D24S8)
    need_sep_stencil = (cfg.stencil_enable and
                        cfg.depth_format == DEPTH_D32)
    groups = 0
    fast_frags = 0
    passed = 0
    rejected = 0
    hz_skips = 0
    hazards = 0
    collisions = 0
    start = 0
    while start + lanes <= n:
        offs = [cfg.frag_base + (start + k) * 128 for k in range(lanes)]
        xy = [struct.unpack_from("<II", base, off) for off in offs]
        if any(x >= cfg.width or y >= cfg.height for x, y in xy):
            break
        idxs = list(range(start, start + lanes))
        g_pass = sum(1 for i in idxs if pass_flag[i])
        g_hz = sum(1 for i in idxs if hz_flag[i])
        groups += 1
        fast_frags += lanes
        passed += g_pass
        rejected += lanes - g_pass
        hz_skips += g_hz
        pixels = [y * cfg.width + x for x, y in xy]
        covs = [struct.unpack_from("<I", base, off + 64)[0] &
                cfg.sample_mask & smask for off in offs]
        same_pixel = any(xy[i][0] == xy[j][0] and xy[i][1] == xy[j][1]
                         for i in range(lanes)
                         for j in range(i + 1, lanes))
        depth_active = [covs[k] != 0 and not hz_flag[start + k] and need_depth
                        for k in range(lanes)]
        depth_lines = [((cfg.depth_base + depth_stride * pixels[k]) & ~63)
                       for k in range(lanes)]
        same_depth = any(depth_active[i] and depth_active[j] and
                         depth_lines[i] == depth_lines[j]
                         for i in range(lanes)
                         for j in range(i + 1, lanes))
        stencil_active = [covs[k] != 0 and not hz_flag[start + k] and
                          need_sep_stencil for k in range(lanes)]
        stencil_lines = [((cfg.stencil_base + stencil_stride * pixels[k]) & ~63)
                         for k in range(lanes)]
        same_stencil = any(stencil_active[i] and stencil_active[j] and
                           stencil_lines[i] == stencil_lines[j]
                           for i in range(lanes)
                           for j in range(i + 1, lanes))
        if same_pixel or same_depth or same_stencil:
            hazards += 1
        if same_pixel:
            collisions += 1
        start += lanes
    fallback = n - fast_frags
    return (1, 1 if groups else 0, groups, fast_frags, passed, rejected,
            fallback, hazards, collisions, hz_skips)

def expected_full(case: "Case", base: bytearray, res) -> tuple:
    """Independent expected ROP_FULL_* counters for selector-3 oct MSAA."""
    cfg = case.config()
    if not (case.wide_mode == 1 and getattr(cfg, "full_group_lanes", 0) == 3):
        return (0,) * 7
    n = cfg.frag_count
    if cfg.clear_mask:
        return (1, 0, 0, 0, 0, 0, 0)
    eligible = (
        not cfg.early_z and not cfg.hiz_enable and not cfg.clear_mask and
        cfg.samples in (4, 8) and not cfg.resolve_enable and
        cfg.resolve_depth_mode == 0 and cfg.resolve_stencil_mode == 0 and
        not cfg.alpha_to_coverage and not cfg.alpha_to_one and
        getattr(cfg, "wide4_mode", 0) == 0 and
        getattr(cfg, "wide4_normal_mode", 0) == 0)
    lanes = 8

    def fallback_count(start: int) -> int:
        cnt = 0
        for j in range(start, n):
            off = cfg.frag_base + j * 128
            x, y = struct.unpack_from("<II", base, off)
            if x >= cfg.width or y >= cfg.height:
                break
            cnt += 1
        return cnt

    if not eligible:
        return (1, 0, 0, fallback_count(0), 0, 0, 0)
    if n < lanes:
        return (1, 0, 0, fallback_count(0), 0, 0, 0)
    pass_cum = [0]
    for k in range(1, n + 1):
        copy = bytearray(base)
        pcfg = replace(cfg, frag_count=k, wide_mode=0, wide_group=0,
                       wide3_mode=0, wide4_mode=0, wide4_normal_mode=0,
                       wide4_reserved_bits=0, full_group_lanes=0,
                       count_out=0, clear_mask=0, query_addr=0)
        pr = run_rop(copy, pcfg)
        pass_cum.append(pr.passed)
    pass_flag = [pass_cum[i + 1] > pass_cum[i] for i in range(n)]
    groups = fast = fallback = hazards = collisions = 0
    need_depth = cfg.depth_enable or (
        cfg.stencil_enable and cfg.depth_format == DEPTH_D24S8)
    need_sep = cfg.stencil_enable and cfg.depth_format == DEPTH_D32
    cstride = (8 if cfg.color_format == COLOR_RGBA16 else 4) * cfg.samples
    depth_stride = 4 * cfg.samples
    stencil_stride = cfg.samples
    smask = (1 << cfg.samples) - 1
    i = 0
    while i + lanes <= n:
        offs = [cfg.frag_base + (i + k) * 128 for k in range(lanes)]
        xy = [struct.unpack_from("<II", base, off) for off in offs]
        if any(x >= cfg.width or y >= cfg.height for x, y in xy):
            break
        groups += 1
        fast += lanes
        pixels = [y * cfg.width + x for x, y in xy]
        covs = [struct.unpack_from("<I", base, off + 64)[0] &
                cfg.sample_mask & smask for off in offs]
        active = [c != 0 for c in covs]
        same_pixel = any(
            xy[a][0] == xy[b][0] and xy[a][1] == xy[b][1]
            for a in range(lanes) for b in range(a + 1, lanes))
        depth_lines = [
            ((cfg.depth_base + depth_stride * p) & ~63) for p in pixels]
        same_depth = need_depth and any(
            active[a] and active[b] and depth_lines[a] == depth_lines[b]
            for a in range(lanes) for b in range(a + 1, lanes))
        stencil_lines = [
            ((cfg.stencil_base + stencil_stride * p) & ~63)
            for p in pixels]
        same_stencil = need_sep and any(
            active[a] and active[b] and
            stencil_lines[a] == stencil_lines[b]
            for a in range(lanes) for b in range(a + 1, lanes))
        passing = [pass_flag[i + k] for k in range(lanes)]
        same_color = any(
            (t < cfg.color_count) and
            ((cfg.write_mask if t == 0 else
              (cfg.write_mask1 if t == 1 else
               (cfg.write_mask2 if t == 2 else cfg.write_mask3))) != 0) and
            passing[a] and passing[b] and
            ((cfg.color_base if t == 0 else
              (cfg.color_base1 if t == 1 else
               (cfg.color_base2 if t == 2 else cfg.color_base3))) +
             cstride * pixels[a]) // 64 ==
            ((cfg.color_base if t == 0 else
              (cfg.color_base1 if t == 1 else
               (cfg.color_base2 if t == 2 else cfg.color_base3))) +
             cstride * pixels[b]) // 64
            for t in range(4) for a in range(lanes)
            for b in range(a + 1, lanes))
        if same_pixel or same_depth or same_stencil or same_color:
            hazards += 1
        if same_pixel:
            collisions += 1
        i += lanes
    fallback = fallback_count(i)
    return (1, groups, fast, fallback, hazards, collisions, 0)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-rtl", action="store_true")
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)
    if not args.skip_rtl:
        elaborate()
    if not args.skip_build:
        build_sim()

    cases = make_cases()
    image_paths = []
    bases = []
    expected = []
    scenario = []
    for idx, case in enumerate(cases):
        cfg = case.config()
        base = initial_for_case(case)
        img = os.path.join(BUILD, f"w{idx:02d}.img")
        open(img, "wb").write(base)
        image_paths.append(img)
        bases.append(bytes(base))
        exp = bytearray(base)
        res = run_rop(exp, cfg)
        expected.append((res, bytes(exp)))
        scenario.append(f"image {img}")
        scenario.append(scenario_line(cfg))
        scenario.append(f"dump {os.path.join(BUILD, f'w{idx:02d}.bin')}")
    open(SCENARIO, "w").write("\n".join(scenario) + "\n")
    proc = subprocess.run([SIM, "--scenario", SCENARIO], cwd=ROOT,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-4000:])
        print(f"[rop-wide] simulator exited {proc.returncode}")
        return 1

    reported = {}
    for line in proc.stdout.splitlines():
        m = JOB_RE.match(line)
        if m:
            vals = [int(x) for x in m.groups()]
            reported[vals[0]] = vals[1:]
    failures = 0
    cycles = {}
    wcounters = {}
    for idx, case in enumerate(cases):
        if idx not in reported:
            print(f"[rop-wide] {case.label}: no result")
            failures += 1
            continue
        vals = reported[idx]
        passed, fault, cleared, lines, cyc = vals[:5]
        ez = tuple(vals[5:9])
        hz = tuple(vals[9:18])
        wide = tuple(vals[18:26])
        wide2 = tuple(vals[26:32])
        wide3 = tuple(vals[32:40])
        wide4 = tuple(vals[40:50])
        full = tuple(vals[50:57])
        res, exp_mem = expected[idx]
        cycles[case.label] = cyc
        wcounters[case.label] = (wide, wide2, wide3, wide4)
        ok = (passed, fault, cleared, lines) == (
            res.passed, res.fault, res.cleared, res.clear_lines)
        if cfg := case.config():
            if cfg.early_z:
                ok = ok and ez[:3] == (res.z_tested, res.z_rejected,
                                       res.z_shaded)
            if cfg.hiz_enable:
                ok = ok and hz[:3] == (res.hz_tiles, res.hz_tiles_rejected,
                                       res.hz_frags_skipped)
                ok = ok and (hz[4], hz[5], hz[6], hz[7], hz[8]) == (
                    res.hz_l1_tiles, res.hz_l1_tiles_rejected,
                    res.hz_l2_tiles, res.hz_l2_tiles_rejected,
                    res.hz_levels)
        got_mem = open(os.path.join(BUILD, f"w{idx:02d}.bin"), "rb").read()
        mem_ok = got_mem == exp_mem
        if case.wide_mode == 0:
            exp_wide_ok = wide == (0,) * 8
        else:
            exp_wide_ok = True
            if case.expect_wide is not None and wide != case.expect_wide:
                exp_wide_ok = False
        want2 = case.expect_wide2 if case.expect_wide2 is not None else (0,) * 6
        exp_wide2_ok = wide2 == want2
        if case.expect_wide3 is not None:
            want3 = case.expect_wide3
        elif case.auto_wide3:
            # Random in-bounds early-Z jobs are sized to full groups.
            cfg = case.config()
            lanes = 2 if case.wide3_mode == 1 else 4
            n = len(case.fragments)
            groups = n // lanes
            need_depth = cfg.depth_enable or (
                cfg.stencil_enable and cfg.depth_format == DEPTH_D24S8)
            need_sec_stencil = (cfg.stencil_enable and
                                cfg.depth_format == DEPTH_D32)
            hazard_groups = 0
            collisions = 0
            for gi in range(groups):
                chunk = case.fragments[gi * lanes:(gi + 1) * lanes]
                pix = [f.y * cfg.width + f.x for f in chunk]
                same_pix = any(chunk[i].x == chunk[j].x and
                               chunk[i].y == chunk[j].y
                               for i in range(lanes)
                               for j in range(i + 1, lanes))
                same_depth = need_depth and any(
                    (cfg.depth_base + 4 * pix[i]) // 64 ==
                    (cfg.depth_base + 4 * pix[j]) // 64
                    for i in range(lanes)
                    for j in range(i + 1, lanes))
                same_stencil = need_sec_stencil and any(
                    (cfg.stencil_base + pix[i]) // 64 ==
                    (cfg.stencil_base + pix[j]) // 64
                    for i in range(lanes)
                    for j in range(i + 1, lanes))
                if same_pix or same_depth or same_stencil:
                    hazard_groups += 1
                if same_pix:
                    collisions += 1
            want3 = (1, 1 if groups else 0, groups, groups * lanes,
                     res.passed, n - groups * lanes, hazard_groups,
                     collisions)
        else:
            want3 = (0,) * 8
        exp_wide3_ok = wide3 == want3
        want4 = (case.expect_wide4 if case.expect_wide4 is not None
                 else expected_wide4(case, bases[idx], res))
        exp_wide4_ok = wide4 == want4
        want_full = (case.expect_full if case.expect_full is not None
                     else expected_full(case, bases[idx], res))
        exp_full_ok = full == want_full
        if not (ok and mem_ok and exp_wide_ok and exp_wide2_ok and
                exp_wide3_ok and exp_wide4_ok and exp_full_ok):
            detail = ""
            if not ok:
                detail += f" result got={(passed, fault, cleared, lines)} want={(res.passed, res.fault, res.cleared, res.clear_lines)}"
            if not exp_wide_ok:
                detail += f" wide={wide} want={case.expect_wide}"
            if not exp_wide2_ok:
                detail += f" wide2={wide2} want={want2}"
            if not exp_wide3_ok:
                detail += f" wide3={wide3} want={want3}"
            if not exp_wide4_ok:
                detail += f" wide4={wide4} want={want4}"
            if not exp_full_ok:
                detail += f" full={full} want={want_full}"
            if not mem_ok:
                for off, (a, e) in enumerate(zip(got_mem, exp_mem)):
                    if a != e:
                        detail += f" first diff @0x{off:04x}: got 0x{a:02x} want 0x{e:02x}"
                        break
            print(f"[rop-wide] {case.label}: FAIL{detail}")
            failures += 1
        else:
            print(f"[rop-wide] {case.label}: PASS cycles={cyc} "
                  f"wide={wide} wide2={wide2} wide3={wide3} wide4={wide4} "
                  f"full={full}")

    # Deterministic cycle comparisons: matching mode-0/mode-1 jobs differ only
    # in the profile selector; the wide plan must beat serial cycles and be
    # byte-exact (already checked).
    for case in cases:
        if not case.compare_wide:
            continue
        serial_label = case.label.replace("_wide", "_serial")
        if serial_label not in cycles or case.label not in cycles:
            continue
        c0, c1 = cycles[serial_label], cycles[case.label]
        if not (c1 < c0):
            print(f"[rop-wide] cycle improvement FAIL {case.label}: "
                  f"wide {c1} >= serial {c0}")
            failures += 1
        else:
            print(f"[rop-wide] cycles {case.label}: serial={c0} wide={c1} "
                  f"saved={c0 - c1} speedup={c0 / max(c1, 1):.2f}x")

    print(f"[rop-wide] {len(cases) - failures}/{len(cases)} jobs passed "
          f"({failures} failures)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
