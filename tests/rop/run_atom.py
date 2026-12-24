#!/usr/bin/env python3
"""G6.5j.4b opt-in bounded per-fragment atomic colour RMW standalone bench.

Builds ``ROP.sv`` with ``AURORA_ROP_ATOM=1`` into ``hw/build/rop-atom`` (a
separate directory so the default ROP bench is untouched), drives
``tests/rop/tb_rop.cpp`` and compares every job's full 128 KiB memory image,
passed/fault and all ``ROP_ATOM_*`` counters against the independent model in
``tests/test_rop_model.py``. Covers RGBA8_UINT/R32_UINT, all eight atomic
operations, byte masks, CAS success/failure, same-line/same-pixel group
ordering and line buffering, strict serial atomic tails/depth-stencil jobs and
out-of-range group fallback, strict existing serial fallback for unsupported
formats/MSAA/clear/resolve/MRT/alpha, reserved/invalid mode/format/op/reserved
bit rejects with no memory writes, mode-0 selector ignores, query accumulation
and seeded-random group vs serial differentials.

Usage: python3 tests/rop/run_atom.py [--skip-build]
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
    ATOM_ADD,
    ATOM_AND,
    ATOM_CAS,
    ATOM_EXCH,
    ATOM_FORMAT_R32_UINT,
    ATOM_FORMAT_R16_UINT,
    ATOM_FORMAT_R32_SINT,
    ATOM_FORMAT_R16_SINT,
    ATOM_FORMAT_RGBA16F,
    ATOM_FORMAT_RGBA8_UINT,
    ATOM_MAX,
    ATOM_MIN,
    ATOM_MODE_OFF,
    ATOM_MODE_ON,
    ATOM_OR,
    ATOM_XOR,
    BLEND_ADDITIVE,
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
    FAULT_NONE,
    FAULT_OUT_OF_RANGE,
    FAULT_UNSUPPORTED,
    Fragment,
    RopConfig,
    run_rop,
    write_fragments,
    write_msaa_fragments,
)

MEM_BYTES = 2048 * 64
FRAG_BASE = 0x0000
COLOR_BASE = 0x4000
DEPTH_BASE = 0x10000
STENCIL_BASE = 0x14000
QUERY_ADDR = 0x1F008
RESOLVE_BASE = 0x18000
BUILD = os.path.join(ROOT, "hw", "build", "rop-atom")
RTL_DIR = os.path.join(BUILD, "rtl")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "rop_sim")
SCENARIO = os.path.join(BUILD, "atom_scenario.txt")

COUNTER_NAMES = [
    "atom_jobs", "atom_fast_jobs", "atom_groups", "atom_fast_frags",
    "atom_serial_frags", "atom_fallback_jobs", "atom_fallback_frags",
    "atom_line_loads", "atom_line_hits", "atom_line_writes",
    "atom_hazard_groups", "atom_collisions", "atom_updates",
    "atom_mask_skips", "atom_cas_ok", "atom_cas_fail", "atom_rejects",
]


@dataclass
class Case:
    label: str
    fragments: list[Fragment]
    atom_mode: int = ATOM_MODE_ON
    atom_format: int = ATOM_FORMAT_RGBA8_UINT
    atom_op: int = ATOM_ADD
    atom_reserved: bool = False
    write_mask: int = 0xF
    color_base1: int = 0
    write_mask1: int = 0xF
    warp: int = 0
    width: int = 16
    height: int = 8
    depth_enable: bool = False
    depth_write: bool = False
    depth_func: int = DEPTH_LESS
    blend_mode: int = BLEND_ADDITIVE
    color_format: int = COLOR_RGBA8
    depth_format: int = DEPTH_D24
    stencil_enable: bool = False
    stencil_func: int = 7
    stencil_ref: int = 0x40
    stencil_read_mask: int = 0xFF
    stencil_write_mask: int = 0xFF
    stencil_sfail: int = 0
    stencil_zfail: int = 0
    stencil_zpass: int = 0
    clear_mask: int = 0
    samples: int = 1
    sample_mask: int = 0xF
    resolve_enable: bool = False
    resolve_depth_mode: int = 0
    resolve_stencil_mode: int = 0
    early_z: bool = False
    hiz_enable: bool = False
    color_count: int = 1
    query_addr: int = 0
    alpha_to_coverage: bool = False
    alpha_to_one: bool = False
    wide_mode: int = 0
    wide_group: int = 0
    wide3_mode: int = 0
    wide4_mode: int = 0

    def config(self) -> RopConfig:
        return RopConfig(
            frag_base=FRAG_BASE, color_base=COLOR_BASE,
            depth_base=DEPTH_BASE, frag_count=len(self.fragments),
            width=self.width, height=self.height,
            depth_enable=self.depth_enable, depth_write=self.depth_write,
            depth_func=self.depth_func, blend_mode=self.blend_mode,
            write_mask=self.write_mask, color_format=self.color_format,
            depth_format=self.depth_format,
            stencil_enable=self.stencil_enable,
            stencil_func=self.stencil_func, stencil_ref=self.stencil_ref,
            stencil_read_mask=self.stencil_read_mask,
            stencil_write_mask=self.stencil_write_mask,
            stencil_sfail=self.stencil_sfail,
            stencil_zfail=self.stencil_zfail,
            stencil_zpass=self.stencil_zpass,
            stencil_base=STENCIL_BASE, clear_mask=self.clear_mask,
            clear_color0=0x11223344, clear_depth=0x123456,
            clear_stencil=0x5A, samples=self.samples,
            sample_mask=self.sample_mask, resolve_base=RESOLVE_BASE,
            resolve_enable=self.resolve_enable,
            resolve_depth_mode=self.resolve_depth_mode,
            resolve_stencil_mode=self.resolve_stencil_mode,
            resolve_depth_base=0x19000, resolve_stencil_base=0x1A000,
            early_z=self.early_z, hiz_enable=self.hiz_enable,
            color_count=self.color_count, query_addr=self.query_addr,
            alpha_to_coverage=self.alpha_to_coverage,
            alpha_to_one=self.alpha_to_one, wide_mode=self.wide_mode,
            wide_group=self.wide_group, wide3_mode=self.wide3_mode,
            wide4_mode=self.wide4_mode, atom_mode=self.atom_mode,
            atom_format=self.atom_format, atom_op=self.atom_op,
            atom_reserved=self.atom_reserved,
        )


def initial_memory() -> bytearray:
    rng = random.Random(0xA70B0C0)
    words = [rng.getrandbits(32) for _ in range(MEM_BYTES // 4)]
    mem = bytearray(struct.pack(f"<{len(words)}I", *words))
    for i in range(0x4000 // 4):
        struct.pack_into("<I", mem, DEPTH_BASE + 4 * i,
                         (0x400 + (i & 0xFF) * 3) & 0xFFFFFF)
    for i in range(0x1000):
        mem[STENCIL_BASE + i] = (0x20 + i * 5) & 0xFF
    struct.pack_into("<Q", mem, QUERY_ADDR, 0x00000001FFFFFFFE)
    return mem


def grouped_frags(n: int, *, seed: int = 1) -> list[Fragment]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        x = rng.randrange(8)
        y = rng.randrange(4)
        out.append(Fragment(x, y, depth=rng.randrange(0x200, 0x900),
                            color=rng.getrandbits(32),
                            color64=rng.getrandbits(64),
                            vertex_color=rng.getrandbits(32),
                            invw=rng.getrandbits(32)))
    return out


def make_cases() -> list[Case]:
    cases: list[Case] = []
    # All eight ops x both formats x several byte masks, serial 2-fragment and
    # group 4-fragment same-pixel chains.
    for fmt in (ATOM_FORMAT_RGBA8_UINT, ATOM_FORMAT_R32_UINT):
        for op in range(8):
            frags = [
                Fragment(2, 1, color=0x13579BDF, vertex_color=0x2468ACE0),
                Fragment(2, 1, color=0x01020304, vertex_color=0x12345678),
                Fragment(2, 1, color=0xFEDCBA98, vertex_color=0x0F1E2D3C),
                Fragment(2, 1, color=0x55AA33CC, vertex_color=0x80000001),
            ]
            for mask in (0xF, 0x5, 0xA, 0x3):
                cases.append(Case(
                    f"fmt{fmt}_op{op}_mask{mask:02x}", frags,
                    atom_format=fmt, atom_op=op, write_mask=mask))
    # Same line distinct pixels and alternating row lines: line buffer/hazard.
    line_frags = [
        Fragment(0, 0, color=0x11111111, vertex_color=0),
        Fragment(1, 0, color=0x22222222, vertex_color=0),
        Fragment(2, 0, color=0x33333333, vertex_color=0),
        Fragment(3, 0, color=0x44444444, vertex_color=0),
        Fragment(0, 1, color=0x55555555, vertex_color=0),
        Fragment(4, 2, color=0x66666666, vertex_color=0),
        Fragment(1, 3, color=0x77777777, vertex_color=0),
        Fragment(5, 4, color=0x88888888, vertex_color=0),
    ]
    cases.append(Case("line_buffer_8", line_frags, atom_op=ATOM_ADD))
    # CAS success/failure across group shorthand.
    cases.append(Case("cas_group", line_frags, atom_op=ATOM_CAS))
    # Zero mask skips updates but counts passes/query; query accumulation.
    cases.append(Case("mask_zero_query", line_frags, atom_op=ATOM_OR,
                      write_mask=0, query_addr=QUERY_ADDR))
    # Tails 5 and 7 (1 group + serial atomic tail).
    for n in (1, 2, 3, 5, 7, 9):
        cases.append(Case(f"tail{n}", grouped_frags(n, seed=n),
                          atom_op=ATOM_XOR))
    # Out-of-range group fallback at lane 2 (first group) and later group.
    oor = grouped_frags(4, seed=7)
    oor[2] = Fragment(16, 0, color=0xDEADBEEF, vertex_color=0)
    cases.append(Case("oor_group_fallback", oor, atom_op=ATOM_ADD))
    oor8 = grouped_frags(8, seed=8)
    oor8[5] = Fragment(0, 8, color=0xDEADBEEF, vertex_color=0)
    cases.append(Case("oor_second_group", oor8, atom_op=ATOM_MAX))
    # Depth/stencil serial atomic path (no group; exact depth/stencil tests).
    for tag, dfmt in (("d24", DEPTH_D24), ("d24s8", DEPTH_D24S8),
                      ("d32", DEPTH_D32)):
        frags = [
            Fragment(0, 0, depth=0x400, color=0x01020304),
            Fragment(0, 0, depth=0x300, color=0x05060708),
            Fragment(1, 0, depth=0x500, color=0x090A0B0C),
            Fragment(2, 0, depth=0x100, color=0x0D0E0F10),
        ]
        cases.append(Case(
            f"depth_{tag}", frags, depth_enable=True, depth_write=True,
            depth_func=DEPTH_LESS, depth_format=dfmt, atom_op=ATOM_ADD,
            atom_format=ATOM_FORMAT_R32_UINT))
    st_frags = [
        Fragment(0, 0, depth=0x400, color=0x11223344),
        Fragment(1, 0, depth=0x100, color=0x55667788),
        Fragment(1, 0, depth=0x600, color=0x99AABBCC),
    ]
    cases.append(Case(
        "stencil_d24s8_serial", st_frags, depth_enable=True, depth_write=True,
        depth_format=DEPTH_D24S8, stencil_enable=True, stencil_func=2,
        stencil_ref=0x20, stencil_write_mask=0x7F, stencil_zpass=2,
        stencil_zfail=3, stencil_sfail=2, atom_op=ATOM_ADD))
    # Batch 13 non-integer atomic formats: R16_UINT/SINT, R32_SINT and
    # bounded RGBA16F (EXCH/CAS only), including same-pixel chains, masks,
    # tails and line-buffer hazards.
    for fmt, tag in ((ATOM_FORMAT_R16_UINT, "r16u"),
                     (ATOM_FORMAT_R16_SINT, "r16s"),
                     (ATOM_FORMAT_R32_SINT, "r32s")):
        for op in range(8):
            frags = [
                Fragment(2, 1, color=0x13579BDF, vertex_color=0x2468ACE0),
                Fragment(2, 1, color=0x01020304, vertex_color=0x12345678),
                Fragment(2, 1, color=0xFEDCBA98, vertex_color=0x0F1E2D3C),
                Fragment(2, 1, color=0x55AA33CC, vertex_color=0x80000001),
            ]
            masks = (0x3, 0x1, 0x2) if fmt in (
                ATOM_FORMAT_R16_UINT, ATOM_FORMAT_R16_SINT) else (
                0xF, 0x5, 0xA)
            for mask in masks:
                cases.append(Case(
                    f"{tag}_op{op}_mask{mask:02x}", frags,
                    atom_format=fmt, atom_op=op, write_mask=mask))
    f16frags = [
        Fragment(2, 1, color64=0x3C003C003C003C00, invw=0x4000,
                 vertex_color=0x3C003C00),
        Fragment(2, 1, color64=0xBC00BC00BC00BC00, invw=0x4000,
                 vertex_color=0x3C003C00),
        Fragment(2, 1, color64=0x3C00BC003C00BC00, invw=0x8000,
                 vertex_color=0x3C00BC00),
        Fragment(3, 1, color64=0x0000FFFF0000FFFF, invw=0x0000,
                 vertex_color=0x0000FFFF),
    ]
    for op in (ATOM_EXCH, ATOM_CAS):
        for mask in (0xF, 0x5, 0x3, 0xA):
            cases.append(Case(
                f"rgba16f_op{op}_mask{mask:02x}", f16frags,
                atom_format=ATOM_FORMAT_RGBA16F, atom_op=op,
                write_mask=mask))
    # Batch-15 residual: bounded IEEE-754 binary16 ADD/MIN/MAX per lane with
    # masks, NaNs, infinities, subnormals, signed zeros and RN-even rounding.
    f16arith = [
        Fragment(2, 1, color64=0x3C003C00BC00B400, invw=0x4000,
                 vertex_color=0x3C003C00),
        Fragment(2, 1, color64=0x7E007C00FC000001, invw=0x8000,
                 vertex_color=0x3C008000),
        Fragment(2, 1, color64=0x0000FFFF80003C00, invw=0x3C00,
                 vertex_color=0x7C00FC00),
        Fragment(3, 1, color64=0x7BFF4000C0003800, invw=0x1400,
                 vertex_color=0x3C00BC00),
    ]
    for op in (ATOM_ADD, ATOM_MIN, ATOM_MAX):
        for mask in (0xF, 0x5, 0x3, 0xA):
            cases.append(Case(
                f"rgba16f_op{op}_mask{mask:02x}", f16arith,
                atom_format=ATOM_FORMAT_RGBA16F, atom_op=op,
                write_mask=mask))
    f16line = [Fragment(x, 0, color64=(0x3C00 * (x + 1)) |
                        (0x4000 * (x + 1) << 32),
                        invw=0x4000, vertex_color=0x3C003C00)
               for x in range(8)]
    cases.append(Case("rgba16f_line_buffer_exch", f16line,
                      atom_format=ATOM_FORMAT_RGBA16F, atom_op=ATOM_EXCH))
    cases.append(Case("rgba16f_line_buffer_add", f16line,
                      atom_format=ATOM_FORMAT_RGBA16F, atom_op=ATOM_ADD))
    # Batch 13: unsupported attachment/job combinations are rejected loudly
    # (fault 3, no memory writes) instead of silently falling back.
    rej_frags = grouped_frags(4, seed=11)
    for tag, extra in (
        ("fmt_rgb10a2", dict(color_format=COLOR_RGB10A2)),
        ("fmt_srgb", dict(color_format=COLOR_SRGB8A8)),
        ("fmt_rgba16", dict(color_format=COLOR_RGBA16)),
        ("msaa4", dict(samples=4, sample_mask=0xF)),
        ("clear", dict(clear_mask=0x1)),
        ("early_z", dict(early_z=True, depth_enable=True)),
        ("hiz", dict(early_z=True, depth_enable=True, hiz_enable=True)),
        ("resolve", dict(samples=4, sample_mask=0xF, resolve_enable=True)),
        ("mrt", dict(color_count=2, color_base1=COLOR_BASE, write_mask1=0)),
        ("a2c", dict(samples=4, sample_mask=0xF, alpha_to_coverage=True)),
        ("a2one", dict(samples=4, sample_mask=0xF, alpha_to_one=True)),
    ):
        kw = dict(atom_op=ATOM_ADD)
        kw.update(extra)
        fset = rej_frags
        if kw.get("samples", 1) >= 4:
            fset = [Fragment(
                f.x, f.y, depth=f.depth, color=f.color,
                vertex_color=f.vertex_color, coverage=0xF,
                sample_depths=(f.depth, f.depth + 1, f.depth + 2,
                               f.depth + 3)) for f in rej_frags]
        cases.append(Case(f"reject_{tag}", fset, **kw))
    # Reserved/invalid atom encodings: fault 3 and no memory writes.
    one = [Fragment(0, 0, color=0x12345678)]
    for tag, kw in (
        ("mode2", dict(atom_mode=2)),
        ("mode3", dict(atom_mode=3)),
        ("format6", dict(atom_format=6)),
        ("format7", dict(atom_format=7)),
        ("op8", dict(atom_op=8)),
        ("op15", dict(atom_op=15)),
        ("reserved", dict(atom_reserved=True)),
        ("rgba16f_and", dict(atom_format=ATOM_FORMAT_RGBA16F,
                             atom_op=ATOM_AND)),
        ("rgba16f_or", dict(atom_format=ATOM_FORMAT_RGBA16F,
                            atom_op=ATOM_OR)),
        ("rgba16f_xor", dict(atom_format=ATOM_FORMAT_RGBA16F,
                             atom_op=ATOM_XOR)),
    ):
        cases.append(Case(f"neg_{tag}", one, **kw))
    cases.append(Case("mode0_ignores_selectors", one, atom_mode=0,
                      atom_format=5, atom_op=15, atom_reserved=True))
    # Seeded random 1..13 fragment group/serial ordering differentials.
    for seed in range(24):
        rng = random.Random(0xBEEF + seed)
        n = rng.randrange(1, 14)
        rfmt = rng.choice((ATOM_FORMAT_RGBA8_UINT,
                           ATOM_FORMAT_R32_UINT,
                           ATOM_FORMAT_R16_UINT,
                           ATOM_FORMAT_R32_SINT,
                           ATOM_FORMAT_R16_SINT,
                           ATOM_FORMAT_RGBA16F))
        rop = (rng.choice((ATOM_ADD, ATOM_MIN, ATOM_MAX, ATOM_EXCH, ATOM_CAS))
               if rfmt == ATOM_FORMAT_RGBA16F else rng.randrange(8))
        cases.append(Case(
            f"rand{seed:02d}_n{n}", grouped_frags(n, seed=seed + 100),
            atom_format=rfmt, atom_op=rop,
            write_mask=rng.randrange(16),
            query_addr=QUERY_ADDR if seed % 3 == 0 else 0))
    return cases


def scenario_line(cfg: RopConfig, color_base1: int = 0,
                  write_mask1: int = 0xF) -> str:
    fields = [
        cfg.frag_base, cfg.color_base, cfg.depth_base, cfg.frag_count,
        cfg.width, cfg.height, int(cfg.depth_enable), int(cfg.depth_write),
        cfg.depth_func, cfg.blend_mode, cfg.write_mask,
        cfg.color_format, cfg.depth_format, int(cfg.stencil_enable),
        cfg.stencil_func, cfg.stencil_ref, cfg.stencil_read_mask,
        cfg.stencil_write_mask, cfg.stencil_sfail, cfg.stencil_zfail,
        cfg.stencil_zpass, STENCIL_BASE, cfg.clear_mask,
        0x11223344, 0, cfg.clear_depth if hasattr(cfg, "clear_depth") else 0,
        0x5A, cfg.samples, cfg.sample_mask, cfg.resolve_base,
        int(cfg.resolve_enable), int(cfg.early_z), cfg.count_out,
        0, 0, 0xFFFFFFFF, 0, int(cfg.hiz_enable),
        0, 0, 0, 0, 0, 0, cfg.query_addr,
        cfg.resolve_depth_mode, cfg.resolve_stencil_mode,
        0x19000, 0x1A000,
        int(cfg.alpha_to_coverage), int(cfg.alpha_to_one),
        cfg.wide_mode, cfg.wide_group, cfg.wide3_mode, cfg.wide4_mode,
        cfg.color_count, cfg.atom_mode, cfg.atom_format, cfg.atom_op,
        int(cfg.atom_reserved), color_base1, write_mask1,
        int(getattr(cfg, "wide4_normal_mode", 0)),
        int(getattr(cfg, "wide4_reserved_bits", 0)),
    ]
    return "job " + " ".join(str(int(v)) for v in fields)


def elaborate() -> None:
    env = dict(os.environ)
    env["AURORA_ROP_ATOM"] = "1"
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
        f"-CFLAGS -DAURORA_ROP_ATOM_TB "
        f"'{os.path.join(RTL_DIR, 'ROP.sv')}' "
        f"'{os.path.join(ROOT, 'tests/rop/tb_rop.cpp')}'"
    )
    subprocess.check_call(["bash", "-c", cmd], cwd=ROOT)


JOB_RE = re.compile(
    r"job (\d+) passed=(\d+) fault=(\d+) cleared=(\d+) lines=(\d+) "
    r"cycles=(\d+)")
ATOM_RE = re.compile(
    r" atom=((?:\d+/){16}\d+)")


def run_case(case: Case, index: int) -> tuple[bool, str]:
    cfg = case.config()
    mem = initial_memory()
    if case.samples >= 4:
        write_msaa_fragments(mem, FRAG_BASE, case.fragments, case.samples)
    else:
        write_fragments(mem, FRAG_BASE, case.fragments)
    exp = bytearray(mem)
    res = run_rop(exp, cfg)
    img = os.path.join(BUILD, f"in_{index}.bin")
    dump = os.path.join(BUILD, f"dump_{index}.bin")
    scr = os.path.join(BUILD, f"job_{index}.sim")
    open(img, "wb").write(mem)
    open(scr, "w").write(
        f"image {img}\n" + scenario_line(
            cfg, case.color_base1, case.write_mask1) + f"\ndump {dump}\n")
    proc = subprocess.run([SIM, "--scenario", scr],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        return False, f"sim rc={proc.returncode} {proc.stderr[-300:]}"
    text = proc.stdout + proc.stderr
    jm = JOB_RE.search(text)
    am = ATOM_RE.search(text)
    if not jm or not am:
        return False, f"parse failed: {text[-300:]}"
    got_passed, got_fault = int(jm.group(2)), int(jm.group(3))
    got_vals = [int(v) for v in am.group(1).split("/")]
    exp_vals = [getattr(res, name) for name in COUNTER_NAMES]
    if not os.path.exists(dump):
        return False, "missing dump"
    got = open(dump, "rb").read()
    errs = []
    if got != bytes(exp):
        # locate first difference
        for off in range(len(exp)):
            if got[off] != exp[off]:
                errs.append(f"mem diff at 0x{off:x}: got {got[off]:02x} "
                            f"want {exp[off]:02x}")
                break
    if (got_passed, got_fault) != (res.passed, res.fault):
        errs.append(f"passed/fault got ({got_passed},{got_fault}) "
                    f"want ({res.passed},{res.fault})")
    if got_vals != exp_vals:
        errs.append("counters got " + str(dict(zip(COUNTER_NAMES, got_vals))) +
                    " want " + str(dict(zip(COUNTER_NAMES, exp_vals))))
    if errs:
        return False, "; ".join(errs)
    return True, f"passed={got_passed} fault={got_fault} cycles={jm.group(6)}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()
    if not args.skip_build:
        elaborate()
        build_sim()
    if not os.path.exists(SIM):
        print(f"skip: {SIM} missing (build first)")
        return 77
    os.makedirs(BUILD, exist_ok=True)
    cases = make_cases()
    failures = 0
    for idx, case in enumerate(cases):
        ok, detail = run_case(case, idx)
        if not ok:
            print(f"[rop-atom] {idx:03d} {case.label}: FAIL {detail}")
            failures += 1
        elif idx < 40 or "line_buffer" in case.label or "cas" in case.label:
            print(f"[rop-atom] {idx:03d} {case.label}: PASS {detail}")
    print(f"[rop-atom] {len(cases) - failures}/{len(cases)} jobs PASS "
          f"({failures} failures)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
