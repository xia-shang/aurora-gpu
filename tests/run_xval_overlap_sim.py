#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Batch 14 X2 full-RTL graphics+compute overlap/preemption stress test.

Default ``aurora_sim`` differential covering:

* A5d.2 overlap control validation and a same-line hazard negative that faults
  both contexts (0x5F) preserving their heads, followed by clear/reset;
* a clean stress stage where a real triangle DRAW (VS -> raster -> FS -> ROP)
  parks on the graphics engine while an independent compute context starts a
  real 8-workgroup ``preempt_grid`` DISPATCH;
* mid-grid compute preemption (G7.7 saved workgroup cursor/resume), an
  independent DMAQ queue-1 COPY completing while both are busy, their ordered
  fences/completion records, and a resumed compute grid;
* byte-exact triangle pixels against the independent model mask, byte-exact
  compute output against the AISA emulator, byte-exact DMAQ destination and
  independent per-queue status/IRQ/fault evidence.

Exit code 77 when the simulator is unavailable.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "tests"))

from aurora_asm import assembler, emu  # noqa: E402
import dma_async as da  # noqa: E402
from xval.overlap_model import (  # noqa: E402
    FILL_COLOR,
    VIEW,
    triangle_pixels as xval_triangle_pixels,
)

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLE_RE = re.compile(r"cycles=(\d+)")

# Host windows.
CP_CTX_SEL = 0x1350
CP_CTX_ENABLE = 0x1354
CP_CTX_BASE_LO = 0x1358
CP_CTX_BASE_HI = 0x135C
CP_CTX_SIZE = 0x1360
CP_CTX_TAIL = 0x1364
CP_CTX_HEAD = 0x1368
CP_CTX_FENCE_SEQ_LO = 0x136C
CP_CTX_FENCE_ACK_LO = 0x1374
CP_CTX_IRQ_MASK = 0x1380
CP_CTX_FAULT = 0x1384
CP_CTX_CLEAR_FAULT = 0x138C
CP_CTX_RESET = 0x1394
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_PT_ENABLE = 0x13B0
CP_CTX_RING_MODE = 0x1648
CP_CTX_ENGINE = 0x1740
CP_CTX_WG_PROGRESS = 0x14F8
CP_CTX_SAVED_WG = 0x14FC
CP_CTX_PREEMPT_STATUS = 0x1500
CP_CTX_PREEMPT_CYCLES = 0x1504
CP_CTX_RESUME = 0x1508
CP_CTX_FAULT_OPCODE = 0x141C
CP_CTX_FAULT_INFO = 0x1420
CP_CTX_FAULT_ADDR_LO = 0x1414

A5D2_CAP = 0x2360
A5D2_CTL = 0x2364
A5D2_STATUS = 0x2368
A5D2_REJECTS = 0x236C
A5D2_FAULT = 0x2370
A5D2_LAST_REJECT = 0x2374
A5D2_PARKS = 0x2378
A5D2_PARKED_CYCLES = 0x237C
A5D2_GFX_FIXED_CYCLES = 0x2380
A5D2_OVERLAP_CYCLES = 0x2384
A5D2_BOTH_BUSY_CYCLES = 0x2388
A5D2_BRAID_RETIRED = 0x238C
A5D2_HAZARD_COUNT = 0x2390
A5D2_HAZARD_LINE_LO = 0x2394
A5D2_HAZARD_LINE_HI = 0x2398
A5D2_LAST_PARK_CTX = 0x239C
A5D2_LAST_PARK_OPCODE = 0x23A0
SCRATCH0 = 0x0040

DMAQ_CTL = 0x27E4
DMAQ_CMD = 0x27E8
DMAQ_STATUS = 0x27EC
DMAQ_IRQ_STATUS = 0x27F0
DMAQ_IRQ_MASK = 0x27F4
DMAQ_RING_BASE_LO = 0x27FC
DMAQ_RING_BASE_HI = 0x2800
DMAQ_RING_SIZE = 0x2804
DMAQ_RING_HEAD = 0x280C
DMAQ_DOORBELL = 0x2810
DMAQ_FENCE_SEQ_LO = 0x281C
DMAQ_FENCE_ACK_LO = 0x2824
DMAQ_CQ_BASE_LO = 0x282C
DMAQ_CQ_BASE_HI = 0x2830
DMAQ_CQ_SIZE = 0x2834
DMAQ_CQ_TAIL = 0x2838
DMAQ_LAST_FAULT = 0x283C
L2_CTL = 0x1300
L2_STATUS = 0x1304

# Image layout.
VS_CODE = 0x0000
FS_CODE = 0x0800
VERTEX_IN = 0x1000
VS_CONST = 0x1400
FS_CONST = 0x1480
VERTEX_OUT = 0x1800
FRAG_BASE = 0x10000
COMP_CODE = 0x30000
HAZ_CODE = 0x20000
COMP_OUT = 0x2000
COUNT_ADDR = 0x3000
COLOR_BASE = 0x80000
COLOR_HAZ = 0x90000
DMA_SRC = 0x4000
DMA_DST = 0x4800
DMAQ_RING = 0x5000
DMAQ_CQ = 0x5400
DESC_DRAW = 0x51000
DESC_DRAW_HAZ = 0x51080
DESC_COMP = 0x51100
DESC_HAZ = 0x51200
RING_GFX = 0x60000
RING_CMP = 0x60100
RING_GFX_HAZ = 0x60200
RING_CMP_HAZ = 0x60300
VIEW_SIZE = VIEW
DMA_LEN = 0x40


class Script:
    def __init__(self):
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []

    def w(self, addr, value):
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s(self, addr, value):
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s64(self, addr, value):
        self.s(addr, value & 0xFFFFFFFF)
        self.s(addr + 4, (value >> 32) & 0xFFFFFFFF)

    def put_cmd(self, base, off, opcode, size, payload):
        self.s(base + off + 0x0, opcode)
        self.s(base + off + 0x4, (size & 0xFFFF) << 16)
        self.s64(base + off + 0x8, payload)

    def put_draw_desc(self, base, fb):
        self.s64(base + 0x00, VS_CODE)
        self.s64(base + 0x08, VS_CONST)
        self.s(base + 0x10, 1)
        self.s(base + 0x14, 1)
        self.s(base + 0x18, 1)
        self.s(base + 0x1C, 3)
        self.s(base + 0x20, 1)
        self.s(base + 0x24, 1)
        self.s(base + 0x28, 3)
        self.s(base + 0x2C, 1)
        self.s64(base + 0x30, VERTEX_OUT)
        self.s64(base + 0x38, FRAG_BASE)
        self.s64(base + 0x40, fb)
        self.s64(base + 0x48, 0)
        self.s64(base + 0x50, COUNT_ADDR)
        self.s64(base + 0x58, FS_CODE)
        self.s64(base + 0x60, FS_CONST)
        self.s(base + 0x68, 0)
        self.s(base + 0x6C, 0xF << 6)
        self.s(base + 0x70, VIEW)
        self.s(base + 0x74, VIEW)
        self.s64(base + 0x78, 0)

    def put_dispatch_desc(self, base, code, entry, grid, block):
        self.s64(base + 0x00, code)
        self.s(base + 0x08, 0)
        self.s(base + 0x0C, entry)
        self.s64(base + 0x10, 0)
        self.s(base + 0x18, 0)
        self.s(base + 0x1C, 0)
        self.s(base + 0x20, grid)
        self.s(base + 0x24, 1)
        self.s(base + 0x28, 1)
        self.s(base + 0x2C, block)
        self.s(base + 0x30, 1)
        self.s(base + 0x34, 1)
        self.s(base + 0x38, 0)
        self.s(base + 0x3C, 0)

    def wait_eq(self, addr, mask, value, max_cycles=3000000):
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr, mask, value, max_cycles=3000000):
        self.lines.append(f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, name, addr):
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr, size, path):
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def flush_l2(self):
        self.w(L2_CTL, 3)
        self.lines.append("C 8")
        self.wait_eq(L2_STATUS, 0x2, 0, 2000000)

    def text(self):
        return "\n".join(self.lines) + "\n"


def put32(buf, addr, value):
    struct.pack_into("<I", buf, addr, value & 0xFFFFFFFF)


def put64(buf, addr, value):
    struct.pack_into("<Q", buf, addr, value & 0xFFFFFFFFFFFFFFFF)


def put_ring_cmd(buf, ring, off, opcode, size, payload):
    put32(buf, ring + off + 0x0, opcode)
    put32(buf, ring + off + 0x4, (size & 0xFFFF) << 16)
    put64(buf, ring + off + 0x8, payload)


def build_image(path):
    vs = assembler.assemble_file(str(ROOT / "tests/programs/gfx_triangle_vs.s"))
    fs = assembler.assemble_file(str(ROOT / "tests/programs/gfx_triangle_fs.s"))
    comp = assembler.assemble_file(str(ROOT / "tests/programs/preempt_grid.s"))
    img = bytearray(0xA0000)

    def write_words(addr, words):
        for i, w in enumerate(words):
            put64(img, addr + 8 * i, int(w))

    write_words(VS_CODE, vs.text_words)
    write_words(FS_CODE, fs.text_words)
    write_words(COMP_CODE, comp.text_words)
    # Triangle constants/vertices (same as checked-in demos).
    struct.pack_into("<6fII", img, VS_CONST, 0.5, -0.5, float(VIEW),
                     65536.0, 16777215.0, 1.0, VERTEX_IN, VERTEX_OUT)
    put32(img, FS_CONST, 1)
    for i, (x, y, z) in enumerate(((-0.8, -0.8, 0.0),
                                   (0.8, -0.8, 0.0),
                                   (0.0, 0.8, 0.0))):
        struct.pack_into("<ffIf", img, VERTEX_IN + 16 * i, x, y,
                         FILL_COLOR, z)
    # Hazard kernel: one warp writes the center pixel line of COLOR_HAZ.
    haz_src = f"""
    .text
    .kernel xval_hazard
    S2R R1, %tid.x
    MOV R2, {COLOR_HAZ >> 16}
    SHL R2, R2, 16
    IADD R4, R2, 0x220
    MOV R5, 0
    MOV R6, 0x1234
    STG [R4], R6
    EXIT
"""
    haz = assembler.assemble(haz_src, filename="<xval_hazard>")
    write_words(HAZ_CODE, haz.text_words)
    # DMAQ source/destination sentinels and descriptor ring.
    src = bytes((i * 17 + 0x23) & 0xFF for i in range(DMA_LEN))
    img[DMA_SRC:DMA_SRC + DMA_LEN] = src
    img[DMA_DST:DMA_DST + DMA_LEN] = bytes([0x44]) * DMA_LEN
    desc = da.encode_dma_descriptor(DMA_SRC, DMA_DST, DMA_LEN)
    img[DMAQ_RING:DMAQ_RING + len(desc)] = desc
    with open(path, "wb") as f:
        f.write(img)


def config_ctx(sc, ctx, ring, tail, engine):
    sc.w(CP_CTX_SEL, ctx)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_BASE_LO, ring)
    sc.w(CP_CTX_BASE_HI, 0)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, 3)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_PT_ENABLE, 0)
    sc.w(CP_CTX_RING_MODE, 0)
    sc.w(CP_CTX_ENGINE, engine)
    sc.w(CP_CTX_TAIL, tail)


def reset_ctx(sc, ctx, engine=2):
    sc.w(CP_CTX_SEL, ctx)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_RESUME, 0)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.w(CP_CTX_RESET, 1)


def build_script(out_dir):
    sc = Script()
    paths = {}

    def dump(name, addr, size):
        p = os.path.join(out_dir, name + ".bin")
        paths[name] = p
        sc.dump(addr, size, p)

    sc.put_draw_desc(DESC_DRAW, COLOR_BASE)
    sc.put_draw_desc(DESC_DRAW_HAZ, COLOR_HAZ)
    sc.put_dispatch_desc(DESC_COMP, COMP_CODE, 0, 8, 32)
    sc.put_dispatch_desc(DESC_HAZ, HAZ_CODE, 0, 32, 32)

    # Stage 0: control validation + clear.
    sc.read("cap", A5D2_CAP)
    sc.w(A5D2_CTL, 0x4)  # reserved bit
    sc.w(SCRATCH0, 0)
    sc.read("s0_rejects", A5D2_REJECTS)
    sc.read("s0_last_reject", A5D2_LAST_REJECT)
    sc.read("s0_fault", A5D2_FAULT)
    sc.w(A5D2_CTL, 0x3)  # enable + clear evidence
    sc.w(SCRATCH0, 0)
    sc.read("s0_clear_rejects", A5D2_REJECTS)
    sc.read("s0_clear_fault", A5D2_FAULT)

    # Stage 1: same-line hazard negative, then clear/reset recovery.
    sc.put_cmd(RING_GFX_HAZ, 0x00, 2, 128, DESC_DRAW_HAZ)
    sc.put_cmd(RING_CMP_HAZ, 0x00, 1, 64, DESC_HAZ)
    reset_ctx(sc, 1, 1)
    reset_ctx(sc, 3, 2)
    config_ctx(sc, 1, RING_GFX_HAZ, 0x10, 1)
    config_ctx(sc, 3, RING_CMP_HAZ, 0x10, 2)
    sc.w(CP_CTX_SEL, 1)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(A5D2_STATUS, 0x2, 0x2, 2000000)
    sc.w(CP_CTX_SEL, 3)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(A5D2_HAZARD_COUNT, 0xFFFFFFFF, 1, 4000000)
    sc.w(CP_CTX_SEL, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x5F, 2000000)
    sc.read("haz_gfx_fault", CP_CTX_FAULT)
    sc.read("haz_gfx_head", CP_CTX_HEAD)
    sc.read("haz_gfx_opcode", CP_CTX_FAULT_OPCODE)
    sc.read("haz_gfx_info", CP_CTX_FAULT_INFO)
    sc.w(CP_CTX_SEL, 3)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x5F, 2000000)
    sc.read("haz_cmp_fault", CP_CTX_FAULT)
    sc.read("haz_cmp_head", CP_CTX_HEAD)
    sc.read("haz_cmp_opcode", CP_CTX_FAULT_OPCODE)
    sc.read("haz_cmp_info", CP_CTX_FAULT_INFO)
    sc.read("haz_count", A5D2_HAZARD_COUNT)
    sc.read("haz_line_lo", A5D2_HAZARD_LINE_LO)
    sc.read("haz_line_hi", A5D2_HAZARD_LINE_HI)
    sc.read("haz_status", A5D2_STATUS)
    sc.read("haz_fault", A5D2_FAULT)
    # Clear/reset both contexts and overlap evidence.
    reset_ctx(sc, 1, 1)
    reset_ctx(sc, 3, 2)
    sc.w(A5D2_CTL, 0x3)
    sc.w(SCRATCH0, 0)
    sc.read("s1_gfx_fault_after_clear", CP_CTX_FAULT)
    sc.read("s1_cmp_fault_after_clear", CP_CTX_FAULT)
    sc.read("s1_hazard_after_clear", A5D2_HAZARD_COUNT)
    sc.read("s1_rejects_after_clear", A5D2_REJECTS)

    # Stage 2: clean stress: graphics DRAW parked + preempted compute grid +
    # independent DMAQ queue-1 COPY, all fences ordered.
    sc.put_cmd(RING_GFX, 0x00, 2, 128, DESC_DRAW)
    sc.put_cmd(RING_GFX, 0x10, 5, 0, 0x101)
    sc.put_cmd(RING_CMP, 0x00, 1, 64, DESC_COMP)
    sc.put_cmd(RING_CMP, 0x10, 5, 0, 0x201)
    reset_ctx(sc, 1, 1)
    reset_ctx(sc, 3, 2)
    config_ctx(sc, 1, RING_GFX, 0x20, 1)
    config_ctx(sc, 3, RING_CMP, 0x20, 2)
    sc.w(CP_CTX_SEL, 1)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(A5D2_STATUS, 0x2, 0x2, 2000000)
    sc.w(CP_CTX_SEL, 3)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 2, 2000000)
    sc.w(CP_CTX_PREEMPT, 1)
    sc.wait_eq(CP_CTX_PREEMPT_STATUS, 0x1, 0x1, 2000000)
    sc.read("preempt_progress", CP_CTX_WG_PROGRESS)
    sc.read("preempt_saved_wg", CP_CTX_SAVED_WG)
    sc.read("preempt_status", CP_CTX_PREEMPT_STATUS)
    sc.read("preempt_cycles", CP_CTX_PREEMPT_CYCLES)
    # Independent DMAQ queue-1 COPY while compute is paused and graphics is
    # parked; wait its fence and verify completion record.
    sc.w(DMAQ_RING_BASE_LO, DMAQ_RING)
    sc.w(DMAQ_RING_BASE_HI, 0)
    sc.w(DMAQ_RING_SIZE, 0x100)
    sc.w(DMAQ_CQ_BASE_LO, DMAQ_CQ)
    sc.w(DMAQ_CQ_BASE_HI, 0)
    sc.w(DMAQ_CQ_SIZE, 0x100)
    sc.w(DMAQ_FENCE_SEQ_LO, 1)
    sc.w(DMAQ_IRQ_MASK, 0xF)
    sc.w(DMAQ_CTL, 1)
    sc.w(DMAQ_DOORBELL, 64)
    sc.wait_ge(DMAQ_FENCE_ACK_LO, 0xFFFFFFFF, 1, 2000000)
    sc.read("dmaq_status", DMAQ_STATUS)
    sc.read("dmaq_irq", DMAQ_IRQ_STATUS)
    sc.read("dmaq_head", DMAQ_RING_HEAD)
    sc.read("dmaq_cq_tail", DMAQ_CQ_TAIL)
    sc.read("dmaq_fence", DMAQ_FENCE_ACK_LO)
    sc.read("dmaq_last_fault", DMAQ_LAST_FAULT)
    # Graphics completes while compute paused, then resume compute.
    sc.w(CP_CTX_SEL, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 4000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x101, 4000000)
    sc.read("s2_gfx_fault", CP_CTX_FAULT)
    sc.read("s2_gfx_head", CP_CTX_HEAD)
    sc.read("s2_gfx_fence", CP_CTX_FENCE_ACK_LO)
    sc.w(CP_CTX_SEL, 3)
    sc.w(CP_CTX_RESUME, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 6000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x201, 6000000)
    sc.read("s2_cmp_fault", CP_CTX_FAULT)
    sc.read("s2_cmp_head", CP_CTX_HEAD)
    sc.read("s2_cmp_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("s2_cmp_preempt_status", CP_CTX_PREEMPT_STATUS)
    sc.read("s2_parks", A5D2_PARKS)
    sc.read("s2_parked_cycles", A5D2_PARKED_CYCLES)
    sc.read("s2_overlap_cycles", A5D2_OVERLAP_CYCLES)
    sc.read("s2_both_busy", A5D2_BOTH_BUSY_CYCLES)
    sc.read("s2_braid_retired", A5D2_BRAID_RETIRED)
    sc.read("s2_last_park_ctx", A5D2_LAST_PARK_CTX)
    sc.read("s2_status", A5D2_STATUS)
    sc.read("s2_fault", A5D2_FAULT)
    sc.flush_l2()
    dump("color", COLOR_BASE, VIEW * VIEW * 4)
    dump("comp", COMP_OUT, 8 * 32 * 4)
    dump("dma", DMA_DST, DMA_LEN)
    dump("dmaq_cq", DMAQ_CQ, 32)
    sc.lines.append("E")
    return sc, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", ""))
    ap.add_argument("--max-cycles", type=int, default=12000000)
    args = ap.parse_args()
    sim = args.sim or str(ROOT / "build/obj_dir/aurora_sim")
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        print(f"SKIP: simulator not available at {sim}")
        return 77
    out_dir = ROOT / "build/xval_overlap"
    out_dir.mkdir(parents=True, exist_ok=True)
    image = out_dir / "xval_overlap.img"
    build_image(image)
    sc, paths = build_script(out_dir)
    script = out_dir / "xval_overlap.script"
    script.write_text(sc.text(), encoding="utf-8")
    cmd = [sim, "--image", str(image), "--script", str(script),
           "--max-cycles", str(args.max_cycles)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        print(f"FAIL simulator exited {proc.returncode}", file=sys.stderr)
        return 1
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(sc.reads):
        sys.stderr.write(out)
        print(f"FAIL expected {len(sc.reads)} reads got {len(vals)}",
              file=sys.stderr)
        return 1
    regs = dict(zip([n for n, _a in sc.reads], vals))

    def need(cond, msg):
        if not cond:
            sys.stderr.write(out)
            print(f"FAIL {msg}", file=sys.stderr)
            raise SystemExit(1)

    # Stage 0 control validation.
    need(regs["cap"] == 0x01020201, f"cap=0x{regs['cap']:x}")
    need(regs["s0_rejects"] == 1 and regs["s0_last_reject"] == 1 and
         regs["s0_fault"] == 0x5F, "reserved overlap control reject")
    need(regs["s0_clear_rejects"] == 0 and regs["s0_clear_fault"] == 0,
         "overlap control clear")

    # Stage 1 hazard and clear.
    need(regs["haz_gfx_fault"] == 0x5F and
         regs["haz_cmp_fault"] == 0x5F, "hazard fault codes")
    need(regs["haz_gfx_head"] == 0 and regs["haz_cmp_head"] == 0,
         "hazard heads not preserved")
    need(regs["haz_gfx_opcode"] == 2 and regs["haz_cmp_opcode"] == 1,
         "hazard opcode evidence")
    need(((regs["haz_gfx_info"] >> 15) & 3) == 2 and
         ((regs["haz_cmp_info"] >> 15) & 3) == 2, "hazard access info")
    need(regs["haz_count"] == 1 and
         regs["haz_line_lo"] == COLOR_HAZ + 0x200 and
         regs["haz_line_hi"] == 0, "hazard line evidence")
    need((regs["haz_status"] & 0x20) == 0x20 and
         regs["haz_fault"] == 0x5F, "hazard sticky status")
    need(regs["s1_gfx_fault_after_clear"] == 0 and
         regs["s1_cmp_fault_after_clear"] == 0 and
         regs["s1_hazard_after_clear"] == 0 and
         regs["s1_rejects_after_clear"] == 0, "hazard reset recovery")

    # Stage 2 preemption / overlap / DMAQ.
    saved_wg = regs["preempt_saved_wg"]
    need(2 <= saved_wg < 8, f"saved_wg={saved_wg}")
    need(regs["preempt_status"] & 0x1,
         f"preempt status=0x{regs['preempt_status']:x}")
    need(0 < regs["preempt_cycles"] <= 2000,
         f"preempt drain={regs['preempt_cycles']}")
    need(regs["dmaq_status"] & 0x1, "DMAQ queue status")
    need(regs["dmaq_fence"] == 1 and regs["dmaq_head"] == 64,
         "DMAQ fence/head")
    need(regs["dmaq_cq_tail"] == 32, "DMAQ CQ tail")
    need(regs["dmaq_irq"] & 0x5 == 0x5, "DMAQ completion/fence IRQ")
    need(regs["dmaq_last_fault"] == 0, "DMAQ fault")
    need(regs["s2_gfx_fault"] == 0 and regs["s2_cmp_fault"] == 0,
         "stress stage faults")
    need(regs["s2_gfx_head"] == 0x20 and regs["s2_gfx_fence"] == 0x101,
         "graphics head/fence")
    need(regs["s2_cmp_head"] == 0x20 and regs["s2_cmp_fence"] == 0x201,
         "compute head/fence")
    need(regs["s2_cmp_preempt_status"] & 0x2, "resume status evidence")
    need(regs["s2_parks"] >= 1 and regs["s2_overlap_cycles"] > 0 and
         regs["s2_parked_cycles"] > 0, "overlap counters")
    need(regs["s2_last_park_ctx"] == 1, "park ctx")
    need((regs["s2_status"] & 0x40) == 0x40, "overlap status bit")
    need(regs["s2_fault"] == 0, "sticky overlap fault")
    # Byte-exact triangle pixels against independent model mask.
    color = open(paths["color"], "rb").read()
    need(len(color) == VIEW * VIEW * 4, "color size")
    expected_pix = xval_triangle_pixels()
    observed = {}
    for idx in range(VIEW * VIEW):
        w = struct.unpack_from("<I", color, 4 * idx)[0]
        if w:
            observed[idx] = w
    need(observed == expected_pix,
         f"triangle pixels mismatch: got {len(observed)} pixels "
         f"expected {len(expected_pix)}")
    # Compute output exact vs independent emulator.
    ref_mem = bytearray(0x4000)
    ref = emu.run(assembler.assemble_file(
        str(ROOT / "tests/programs/preempt_grid.s")),
        grid=(8, 1, 1), block=(32, 1, 1), memory=ref_mem, entry=0)
    need(ref.ok, f"emulator compute reference faulted {ref.fault}")
    comp = open(paths["comp"], "rb").read()
    need(len(comp) == 1024, "compute output size")
    need(comp == bytes(ref_mem[0x2000:0x2000 + 1024]),
         "compute output != emulator golden")
    # DMAQ copy byte-exact.
    dma = open(paths["dma"], "rb").read()
    want_dma = bytes((i * 17 + 0x23) & 0xFF for i in range(DMA_LEN))
    need(dma == want_dma, "DMAQ destination bytes")
    cq = open(paths["dmaq_cq"], "rb").read()
    rec = da.decode_completion_record(cq)
    need(rec["magic"] == da.COMPLETION_MAGIC and rec["fault"] == 0 and
         rec["seq"] == 1 and rec["bytes"] == DMA_LEN and
         rec["desc_addr"] == DMAQ_RING,
         f"DMAQ completion record {rec}")
    cycles = int(CYCLE_RE.search(out).group(1)) if CYCLE_RE.search(out) else 0
    print(f"PASS xval_overlap: cycles={cycles} "
          f"pixels={len(observed)}/256 compute=8x32 words exact "
          f"preempt_saved_wg={saved_wg} preempt_cycles={regs['preempt_cycles']} "
          f"parks={regs['s2_parks']} overlap={regs['s2_overlap_cycles']} "
          f"parked={regs['s2_parked_cycles']} "
          f"dmaq_seq={rec['seq']} dma_bytes={DMA_LEN} "
          f"hazards={regs['haz_count']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
