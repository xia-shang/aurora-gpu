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
collisions) are checked on the RTL ports.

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
from dataclasses import dataclass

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
    FAULT_OUT_OF_RANGE,
    FAULT_UNSUPPORTED,
    STENCIL_ALWAYS,
    STENCIL_EQUAL,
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


@dataclass
class Case:
    label: str
    fragments: list[Fragment]
    wide_mode: int = 0
    wide_group: int = 0
    wide3_mode: int = 0
    compare_wide: bool = False   # compare against matching mode-0 job
    expect_wide: tuple | None = None  # jobs,fast,pairs,fastfrags,fallback,hazards,coll,skips
    expect_wide2: tuple | None = None  # fastjobs,quads,fastfrags,fallback,hazards,coll
    expect_wide3: tuple | None = None  # jobs,fastjobs,groups,fastfrags,passed,fallback,hazards,coll
    auto_wide3: bool = False  # compute expected wide3 counters from model result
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
            depth_bias=self.depth_bias, wide_mode=self.wide_mode,
            wide_group=self.wide_group, wide3_mode=self.wide3_mode,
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
        0, 0, 0, 0, 0, 0, int(cfg.query_addr),
        cfg.resolve_depth_mode, cfg.resolve_stencil_mode,
        cfg.resolve_depth_base, cfg.resolve_stencil_base,
        int(cfg.alpha_to_coverage), int(cfg.alpha_to_one),
        int(cfg.wide_mode), int(cfg.wide_group), int(cfg.wide3_mode),
    ]
    return "job " + " ".join(str(int(v)) for v in fields)


JOB_RE = re.compile(
    r"job (\d+) passed=(\d+) fault=(\d+) cleared=(\d+) lines=(\d+) "
    r"cycles=(\d+) ez=(\d+)/(\d+)/(\d+) ezcycles=(\d+) "
    r"hz=(\d+)/(\d+)/(\d+)/(\d+) hz1=(\d+)/(\d+) hz2=(\d+)/(\d+) hzl=(\d+) "
    r"wide=(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+) "
    r"wide2=(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+) "
    r"wide3=(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)")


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
    expected = []
    scenario = []
    for idx, case in enumerate(cases):
        cfg = case.config()
        base = initial_memory()
        if case.samples >= 4:
            for i, frag in enumerate(case.fragments):
                off = FRAG_BASE + i * 128
                base[off:off + 128] = frag.msaa_record(case.samples)
        else:
            write_fragments(base, FRAG_BASE, case.fragments)
        img = os.path.join(BUILD, f"w{idx:02d}.img")
        open(img, "wb").write(base)
        image_paths.append(img)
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
        res, exp_mem = expected[idx]
        cycles[case.label] = cyc
        wcounters[case.label] = (wide, wide2, wide3)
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
        if not (ok and mem_ok and exp_wide_ok and exp_wide2_ok and
                exp_wide3_ok):
            detail = ""
            if not ok:
                detail += f" result got={(passed, fault, cleared, lines)} want={(res.passed, res.fault, res.cleared, res.clear_lines)}"
            if not exp_wide_ok:
                detail += f" wide={wide} want={case.expect_wide}"
            if not exp_wide2_ok:
                detail += f" wide2={wide2} want={want2}"
            if not exp_wide3_ok:
                detail += f" wide3={wide3} want={want3}"
            if not mem_ok:
                for off, (a, e) in enumerate(zip(got_mem, exp_mem)):
                    if a != e:
                        detail += f" first diff @0x{off:04x}: got 0x{a:02x} want 0x{e:02x}"
                        break
            print(f"[rop-wide] {case.label}: FAIL{detail}")
            failures += 1
        else:
            print(f"[rop-wide] {case.label}: PASS cycles={cyc} "
                  f"wide={wide} wide2={wide2} wide3={wide3}")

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
