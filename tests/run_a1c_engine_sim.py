#!/usr/bin/env python3
"""A1c dedicated graphics/compute queue-engine RTL system test.

Drives the full Verilator AuroraTop through a script that programs the
per-context engine-class registers and submits real workloads:

* stage 1 (graphics first, compute second): a dedicated graphics engine
  context executes a real triangle DRAW (VS -> raster -> FS -> ROP into a
  colour buffer) while a dedicated compute engine context executes a real
  vecadd DISPATCH; both rings are pending with independent head/fence acks;
* stage 2 (compute first, graphics second): the reverse submission order with
  both engines pending and independent fences, checking the second colour
  buffer and recomputed vecadd output;
* stage 3: cross-engine WAIT_OTHER in both directions. Compute yields on the
  graphics fence and then runs vecadd; graphics yields on the compute fence
  and then retires its fence. Both rings complete with independent fences;
* stage 4: mid-grid compute preemption while a graphics ring is pending. The
  compute DISPATCH pauses at a workgroup boundary, graphics runs to its own
  fence, resetting the graphics context leaves the paused compute state
  intact, and resuming compute completes its grid with the golden output;
* stage 5: wrong-engine opcode faults (graphics DISPATCH, compute DRAW ->
  0x55) and reserved engine class 3 -> 0x56, all with head preservation;
* stage 6: legacy shared/legacy engine class (0) four-context ring regression
  with two independent rings/heads/fences/TIMESTAMP destinations.

Exit code 77 (SKIP) when the simulator is not available.
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from aurora_asm import assembler  # noqa: E402

# Host-visible CP registers (Host.scala).
CP_CTX_SEL = 0x1350
CP_CTX_ENABLE = 0x1354
CP_CTX_BASE_LO = 0x1358
CP_CTX_BASE_HI = 0x135C
CP_CTX_SIZE = 0x1360
CP_CTX_TAIL = 0x1364
CP_CTX_HEAD = 0x1368
CP_CTX_FENCE_SEQ_LO = 0x136C
CP_CTX_FENCE_SEQ_HI = 0x1370
CP_CTX_FENCE_ACK_LO = 0x1374
CP_CTX_FENCE_ACK_HI = 0x1378
CP_CTX_IRQ_MASK = 0x1380
CP_CTX_FAULT = 0x1384
CP_CTX_STATUS = 0x1388
CP_CTX_CLEAR_FAULT = 0x138C
CP_CTX_IRQ_CLEAR = 0x1390
CP_CTX_RESET = 0x1394
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_PT_ENABLE = 0x13B0
CP_CTX_PT_SATP_LO = 0x13B4
CP_CTX_PT_SATP_HI = 0x13B8
CP_CTX_PT_VMID = 0x13BC
CP_CTX_WATCHDOG = 0x13EC
CP_CTX_WG_PROGRESS = 0x14F8
CP_CTX_SAVED_WG = 0x14FC
CP_CTX_PREEMPT_STATUS = 0x1500
CP_CTX_PREEMPT_CYCLES = 0x1504
CP_CTX_RESUME = 0x1508
CP_CTX_RING_MODE = 0x1648
CP_CTX_ENGINE = 0x1668
CP_ENG_STATE = 0x16E0
CP_ENG_GFX_RETIRED = 0x16E4
CP_ENG_CMP_RETIRED = 0x16E8
CP_ENG_GFX_PENDING_CYCLES = 0x16EC
CP_ENG_CMP_PENDING_CYCLES = 0x16F0
CP_ENG_BOTH_PENDING_CYCLES = 0x16F4
CP_ENG_SWITCHES = 0x16F8
CP_ENG_SERIAL_CYCLES = 0x16FC
CP_ENG_GFX_FAULTS = 0x1700
CP_ENG_CMP_FAULTS = 0x1704
CP_ROP_PASSED = 0x01BC
SCRATCH0 = 0x0040

# Composite image addresses.
VS_CODE = 0x0000
FS_CODE = 0x0800
VS_CONST = 0x1400
FS_CONST = 0x1480
VERTEX_IN = 0x1000
VERTEX_OUT = 0x2000
FRAG_BASE = 0x10000
COUNT_ADDR = 0x3000
VEC_CODE = 0x30000
PREEMPT_CODE = 0x20000
VEC_A = 0x5000
VEC_B = 0x5080
VEC_C = 0x5100
VIEW = 16
COLOR_1 = 0x80000
COLOR_2 = 0x80400
FILL_COLOR = 0xFF00FF00  # RGBA8 green, opaque

# Rings and descriptors live above the staged code/image region.
DESC_DRAW_1 = 0x51000
DESC_DRAW_2 = 0x51080
DESC_VEC = 0x51100
DESC_PREEMPT = 0x51200
RING_GFX_1 = 0x60000
RING_CMP_1 = 0x60100
RING_GFX_2 = 0x60200
RING_CMP_2 = 0x60300
RING_CMP_WAIT = 0x60400
RING_GFX_WAIT = 0x60500
RING_GFX_WAIT2 = 0x60600
RING_CMP_WAIT2 = 0x60700
RING_CMP_PRE = 0x60800
RING_GFX_PRE = 0x60900
RING_NEG = 0x60A00
RING_LEG0 = 0x60B00
RING_LEG2 = 0x60C00
TS_BASE = 0x62000
TS_G1 = TS_BASE + 0x10
TS_C1 = TS_BASE + 0x18
TS_G2 = TS_BASE + 0x20
TS_C2 = TS_BASE + 0x28
TS_LEG0 = TS_BASE + 0x30
TS_LEG2 = TS_BASE + 0x38

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xffffffff:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xffffffff:x}")

    def s64(self, addr: int, value: int) -> None:
        self.s(addr, value & 0xFFFFFFFF)
        self.s(addr + 4, (value >> 32) & 0xFFFFFFFF)

    def wait_eq(self, addr: int, mask: int, value: int,
                max_cycles: int = 500000) -> None:
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr: int, mask: int, value: int,
                max_cycles: int = 500000) -> None:
        self.lines.append(f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, name: str, addr: int) -> None:
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr: int, size: int, path: str) -> None:
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def u32(data: bytes, off: int) -> int:
    return int.from_bytes(data[off:off + 4], "little")


def put_cmd(sc: Script, base: int, off: int, opcode: int, size: int,
            payload: int) -> None:
    sc.s(base + off + 0x0, opcode)
    sc.s(base + off + 0x4, (size & 0xFFFF) << 16)
    sc.s(base + off + 0x8, payload & 0xFFFFFFFF)
    sc.s(base + off + 0xC, (payload >> 32) & 0xFFFFFFFF)


def put_ring_dispatch_fence(sc: Script, ring: int, desc: int, fence: int) -> None:
    put_cmd(sc, ring, 0x00, 1, 64, desc)
    put_cmd(sc, ring, 0x10, 5, 0, fence)


def put_ring_nop_fence(sc: Script, ring: int, fence: int, ts: int = 0) -> int:
    """NOP + FENCE (+ optional TIMESTAMP), returning ring byte length."""
    put_cmd(sc, ring, 0x00, 0, 0, 0)
    put_cmd(sc, ring, 0x10, 5, 0, fence)
    if ts:
        put_cmd(sc, ring, 0x20, 7, 0, ts)
        return 0x30
    return 0x20


def put_draw_desc(sc: Script, base: int, fb: int) -> None:
    # 128-byte aurora_draw_desc (docs/cp-abi.md §5).
    sc.s64(base + 0x00, VS_CODE)     # vs_code_addr
    sc.s64(base + 0x08, VS_CONST)    # vs_const_addr
    sc.s(base + 0x10, 1)             # vs_grid x
    sc.s(base + 0x14, 1)
    sc.s(base + 0x18, 1)
    sc.s(base + 0x1C, 3)             # vs_block x (3 vertices)
    sc.s(base + 0x20, 1)
    sc.s(base + 0x24, 1)
    sc.s(base + 0x28, 3)             # vertex_count
    sc.s(base + 0x2C, 1)             # tri_count
    sc.s64(base + 0x30, VERTEX_OUT)  # vertex_base (64B aligned)
    sc.s64(base + 0x38, FRAG_BASE)   # frag_base
    sc.s64(base + 0x40, fb)          # fb_base / color
    sc.s64(base + 0x48, 0)           # depth_base (depth off)
    sc.s64(base + 0x50, COUNT_ADDR)  # count_addr
    sc.s64(base + 0x58, FS_CODE)     # fs_code_addr
    sc.s64(base + 0x60, FS_CONST)    # fs_const_addr
    sc.s(base + 0x68, 0)             # fs_entry_pc
    sc.s(base + 0x6C, 0xF << 6)      # write mask RGBA, depth off
    sc.s(base + 0x70, VIEW)          # viewport width
    sc.s(base + 0x74, VIEW)          # viewport height
    sc.s64(base + 0x78, 0)


def put_dispatch_desc(sc: Script, base: int, code: int, entry: int,
                      grid: int, block: int) -> None:
    sc.s64(base + 0x00, code)
    sc.s(base + 0x08, 0)
    sc.s(base + 0x0C, entry)
    sc.s64(base + 0x10, 0)
    sc.s(base + 0x18, 0)
    sc.s(base + 0x1C, 0)
    sc.s(base + 0x20, grid)
    sc.s(base + 0x24, 1)
    sc.s(base + 0x28, 1)
    sc.s(base + 0x2C, block)
    sc.s(base + 0x30, 1)
    sc.s(base + 0x34, 1)
    sc.s(base + 0x38, 0)
    sc.s(base + 0x3C, 0)


def select(sc: Script, ctx: int) -> None:
    sc.w(CP_CTX_SEL, ctx)


def reset_ctx(sc: Script, ctx: int) -> None:
    select(sc, ctx)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.w(CP_CTX_RESET, 1)


def config_ctx(sc: Script, ctx: int, engine: int, ring: int, fence_seq: int,
               priority: int = 3) -> None:
    select(sc, ctx)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_BASE_LO, ring)
    sc.w(CP_CTX_BASE_HI, 0)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_FENCE_SEQ_LO, fence_seq)
    sc.w(CP_CTX_FENCE_SEQ_HI, 0)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, priority)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_WATCHDOG, 0)
    sc.w(CP_CTX_PT_ENABLE, 0)
    sc.w(CP_CTX_PT_SATP_LO, 0)
    sc.w(CP_CTX_PT_SATP_HI, 0)
    sc.w(CP_CTX_PT_VMID, 0)
    sc.w(CP_CTX_RING_MODE, 0)
    sc.w(CP_CTX_ENGINE, engine)


def delay_host(sc: Script, count: int = 40) -> None:
    for _ in range(count):
        sc.w(SCRATCH0, 0)


def build_image(path: str) -> None:
    vs = assembler.assemble_file(os.path.join(ROOT, "tests/programs/gfx_triangle_vs.s"))
    fs = assembler.assemble_file(os.path.join(ROOT, "tests/programs/gfx_triangle_fs.s"))
    pre = assembler.assemble_file(os.path.join(ROOT, "tests/programs/preempt_grid.s"))
    vec_src = """
    .text
    .kernel a1c_engine_vecadd
    S2R R1, %tid.x
    SHL R2, R1, 2
    MOV R4, 0x5000
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]
    MOV R8, 0x5080
    MOV R9, 0
    IADD R8, R8, R2
    LDG R7, [R8]
    IADD R6, R6, R7
    MOV R10, 0x5100
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R6
    EXIT
    .data
    .org 0x5000
A:
    .word 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    .word 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
B:
    .word 100, 101, 102, 103, 104, 105, 106, 107
    .word 108, 109, 110, 111, 112, 113, 114, 115
    .word 116, 117, 118, 119, 120, 121, 122, 123
    .word 124, 125, 126, 127, 128, 129, 130, 131
"""
    vec = assembler.assemble(vec_src, filename="<a1c_vecadd>")
    img = bytearray(0x30200)

    def put_text(addr: int, words: list[int]) -> None:
        for i, w in enumerate(words):
            img[addr + 8 * i:addr + 8 * i + 8] = int(w).to_bytes(8, "little")

    put_text(VS_CODE, vs.text_words)
    put_text(FS_CODE, fs.text_words)
    put_text(VEC_CODE, vec.text_words)
    put_text(PREEMPT_CODE, pre.text_words)
    img[VEC_A:VEC_A + len(vec.data)] = vec.data
    # VS constants: 0.5, -0.5, viewport, 65536, 16777215, 1.0, in, out.
    struct.pack_into("<6fII", img, VS_CONST, 0.5, -0.5, float(VIEW),
                     65536.0, 16777215.0, 1.0, VERTEX_IN, VERTEX_OUT)
    struct.pack_into("<I", img, FS_CONST, 1)  # flat colour shading
    for i, (x, y, z) in enumerate(((-0.8, -0.8, 0.0),
                                   (0.8, -0.8, 0.0),
                                   (0.0, 0.8, 0.0))):
        struct.pack_into("<ffIf", img, VERTEX_IN + 16 * i, x, y,
                         FILL_COLOR, z)
    with open(path, "wb") as f:
        f.write(img)


def build_script(out_dir: str) -> Script:
    sc = Script()
    # Static descriptors.
    put_draw_desc(sc, DESC_DRAW_1, COLOR_1)
    put_draw_desc(sc, DESC_DRAW_2, COLOR_2)
    put_dispatch_desc(sc, DESC_VEC, VEC_CODE, 0, 1, 32)
    put_dispatch_desc(sc, DESC_PREEMPT, PREEMPT_CODE, 0, 8, 32)

    # ---------------- stage 1: graphics first, compute second ----------------
    put_cmd(sc, RING_GFX_1, 0x00, 2, 128, DESC_DRAW_1)
    put_cmd(sc, RING_GFX_1, 0x10, 5, 0, 0x101)
    put_cmd(sc, RING_GFX_1, 0x20, 7, 0, TS_G1)
    put_ring_dispatch_fence(sc, RING_CMP_1, DESC_VEC, 0x201)
    put_cmd(sc, RING_CMP_1, 0x20, 7, 0, TS_C1)
    reset_ctx(sc, 1)
    reset_ctx(sc, 3)
    config_ctx(sc, 1, 1, RING_GFX_1, 0x100)
    config_ctx(sc, 3, 2, RING_CMP_1, 0x200)
    select(sc, 1)
    sc.w(CP_CTX_TAIL, 0x30)
    select(sc, 3)
    sc.w(CP_CTX_TAIL, 0x30)
    # Graphics enabled first; compute enabled one script step later while the
    # graphics DRAW is still in flight, so both engines are pending together.
    select(sc, 1)
    sc.w(CP_CTX_ENABLE, 1)
    select(sc, 3)
    sc.w(CP_CTX_ENABLE, 1)
    select(sc, 3)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x201, 2000000)
    select(sc, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x101, 2000000)
    select(sc, 1)
    sc.read("s1_gfx_fault", CP_CTX_FAULT)
    select(sc, 3)
    sc.read("s1_cmp_fault", CP_CTX_FAULT)
    sc.read("s1_both_pending", CP_ENG_BOTH_PENDING_CYCLES)
    sc.read("s1_switches", CP_ENG_SWITCHES)
    sc.read("s1_gfx_retired", CP_ENG_GFX_RETIRED)
    sc.read("s1_cmp_retired", CP_ENG_CMP_RETIRED)
    sc.dump(VEC_C, 128, os.path.join(out_dir, "s1_vec.bin"))
    sc.dump(COLOR_1, VIEW * VIEW * 4, os.path.join(out_dir, "s1_color.bin"))
    sc.dump(TS_G1, 8, os.path.join(out_dir, "s1_ts_g.bin"))
    sc.dump(TS_C1, 8, os.path.join(out_dir, "s1_ts_c.bin"))

    # ---------------- stage 2: compute first, graphics second ----------------
    for off in range(0, 128, 4):
        sc.s(VEC_C + off, 0)
    put_cmd(sc, RING_GFX_2, 0x00, 2, 128, DESC_DRAW_2)
    put_cmd(sc, RING_GFX_2, 0x10, 5, 0, 0x102)
    put_cmd(sc, RING_GFX_2, 0x20, 7, 0, TS_G2)
    put_ring_dispatch_fence(sc, RING_CMP_2, DESC_VEC, 0x202)
    put_cmd(sc, RING_CMP_2, 0x20, 7, 0, TS_C2)
    reset_ctx(sc, 1)
    reset_ctx(sc, 3)
    config_ctx(sc, 1, 1, RING_GFX_2, 0x100)
    config_ctx(sc, 3, 2, RING_CMP_2, 0x200)
    select(sc, 1)
    sc.w(CP_CTX_TAIL, 0x30)
    select(sc, 3)
    sc.w(CP_CTX_TAIL, 0x30)
    # Compute enabled first, graphics second.
    select(sc, 3)
    sc.w(CP_CTX_ENABLE, 1)
    select(sc, 1)
    sc.w(CP_CTX_ENABLE, 1)
    select(sc, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x102, 2000000)
    select(sc, 3)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x202, 2000000)
    select(sc, 1)
    sc.read("s2_gfx_fault", CP_CTX_FAULT)
    select(sc, 3)
    sc.read("s2_cmp_fault", CP_CTX_FAULT)
    sc.read("s2_both_pending", CP_ENG_BOTH_PENDING_CYCLES)
    sc.read("s2_switches", CP_ENG_SWITCHES)
    sc.read("s2_gfx_retired", CP_ENG_GFX_RETIRED)
    sc.read("s2_cmp_retired", CP_ENG_CMP_RETIRED)
    sc.dump(VEC_C, 128, os.path.join(out_dir, "s2_vec.bin"))
    sc.dump(COLOR_2, VIEW * VIEW * 4, os.path.join(out_dir, "s2_color.bin"))
    sc.dump(TS_G2, 8, os.path.join(out_dir, "s2_ts_g.bin"))
    sc.dump(TS_C2, 8, os.path.join(out_dir, "s2_ts_c.bin"))

    # -------- stage 3: cross-engine WAIT_OTHER in both directions ------------
    # 3a: compute waits on graphics fence 0x111, then runs vecadd.
    for off in range(0, 128, 4):
        sc.s(VEC_C + off, 0)
    put_cmd(sc, RING_GFX_WAIT, 0x00, 5, 0, 0x111)
    put_cmd(sc, RING_GFX_WAIT, 0x10, 7, 0, TS_G1 + 0x40)
    put_cmd(sc, RING_CMP_WAIT, 0x00, 13, 0, 0x111)  # WAIT_OTHER
    put_cmd(sc, RING_CMP_WAIT, 0x10, 1, 64, DESC_VEC)
    put_cmd(sc, RING_CMP_WAIT, 0x20, 5, 0, 0x211)
    put_cmd(sc, RING_CMP_WAIT, 0x30, 7, 0, TS_C1 + 0x40)
    reset_ctx(sc, 1)
    reset_ctx(sc, 3)
    config_ctx(sc, 1, 1, RING_GFX_WAIT, 0x110)
    config_ctx(sc, 3, 2, RING_CMP_WAIT, 0x210)
    select(sc, 1)
    sc.w(CP_CTX_TAIL, 0x20)
    select(sc, 3)
    sc.w(CP_CTX_TAIL, 0x40)
    select(sc, 3)
    sc.w(CP_CTX_ENABLE, 1)
    delay_host(sc, 40)  # compute reaches WAIT_OTHER and yields
    select(sc, 1)
    sc.w(CP_CTX_ENABLE, 1)
    select(sc, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x111, 2000000)
    select(sc, 3)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x40, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x211, 2000000)
    select(sc, 1)
    sc.read("s3a_gfx_fault", CP_CTX_FAULT)
    select(sc, 3)
    sc.read("s3a_cmp_fault", CP_CTX_FAULT)
    sc.dump(VEC_C, 128, os.path.join(out_dir, "s3a_vec.bin"))
    sc.dump(TS_G1 + 0x40, 8, os.path.join(out_dir, "s3a_ts_g.bin"))
    sc.dump(TS_C1 + 0x40, 8, os.path.join(out_dir, "s3a_ts_c.bin"))

    # 3b: graphics waits on compute fence 0x212, then retires its own fence.
    put_cmd(sc, RING_GFX_WAIT2, 0x00, 13, 0, 0x212)
    put_cmd(sc, RING_GFX_WAIT2, 0x10, 5, 0, 0x112)
    put_cmd(sc, RING_GFX_WAIT2, 0x20, 7, 0, TS_G1 + 0x48)
    put_cmd(sc, RING_CMP_WAIT2, 0x00, 5, 0, 0x212)
    put_cmd(sc, RING_CMP_WAIT2, 0x10, 7, 0, TS_C1 + 0x48)
    reset_ctx(sc, 1)
    reset_ctx(sc, 3)
    config_ctx(sc, 1, 1, RING_GFX_WAIT2, 0x110)
    config_ctx(sc, 3, 2, RING_CMP_WAIT2, 0x210)
    select(sc, 1)
    sc.w(CP_CTX_TAIL, 0x30)
    select(sc, 3)
    sc.w(CP_CTX_TAIL, 0x20)
    select(sc, 1)
    sc.w(CP_CTX_ENABLE, 1)
    delay_host(sc, 40)  # graphics reaches WAIT_OTHER and yields
    select(sc, 3)
    sc.w(CP_CTX_ENABLE, 1)
    select(sc, 3)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x212, 2000000)
    select(sc, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x112, 2000000)
    select(sc, 1)
    sc.read("s3b_gfx_fault", CP_CTX_FAULT)
    select(sc, 3)
    sc.read("s3b_cmp_fault", CP_CTX_FAULT)
    sc.dump(TS_G1 + 0x48, 8, os.path.join(out_dir, "s3b_ts_g.bin"))
    sc.dump(TS_C1 + 0x48, 8, os.path.join(out_dir, "s3b_ts_c.bin"))

    # -------- stage 4: compute preemption + graphics reset isolation ---------
    put_ring_dispatch_fence(sc, RING_CMP_PRE, DESC_PREEMPT, 0x231)
    put_ring_nop_fence(sc, RING_GFX_PRE, 0x131, TS_G1 + 0x50)
    reset_ctx(sc, 1)
    reset_ctx(sc, 3)
    config_ctx(sc, 1, 1, RING_GFX_PRE, 0x130)
    config_ctx(sc, 3, 2, RING_CMP_PRE, 0x230)
    select(sc, 1)
    sc.w(CP_CTX_TAIL, 0x30)
    select(sc, 3)
    sc.w(CP_CTX_TAIL, 0x20)
    select(sc, 3)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 3, 2000000)
    sc.w(CP_CTX_PREEMPT, 1)
    sc.wait_eq(CP_CTX_PREEMPT_STATUS, 0x1, 0x1, 2000000)
    sc.read("s4_saved_wg", CP_CTX_SAVED_WG)
    sc.read("s4_preempt_status", CP_CTX_PREEMPT_STATUS)
    # Graphics engine runs while compute is paused at a workgroup boundary.
    select(sc, 1)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x131, 2000000)
    # Reset only the graphics context; paused compute state must survive.
    select(sc, 1)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_RESET, 1)
    select(sc, 1)
    sc.read("s4_gfx_head_after_reset", CP_CTX_HEAD)
    sc.read("s4_gfx_fence_after_reset", CP_CTX_FENCE_ACK_LO)
    select(sc, 3)
    sc.read("s4_cmp_status_after_reset", CP_CTX_PREEMPT_STATUS)
    sc.read("s4_cmp_saved_after_reset", CP_CTX_SAVED_WG)
    sc.w(CP_CTX_RESUME, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x231, 2000000)
    select(sc, 3)
    sc.read("s4_cmp_fault", CP_CTX_FAULT)
    select(sc, 1)
    sc.read("s4_gfx_fault", CP_CTX_FAULT)
    sc.dump(VERTEX_OUT, 8 * 32 * 4, os.path.join(out_dir, "s4_preempt.bin"))
    sc.dump(TS_G1 + 0x50, 8, os.path.join(out_dir, "s4_ts_g.bin"))

    # -------- stage 5: engine-class fault matrix ------------------------------
    reset_ctx(sc, 1)
    # Graphics engine rejects DISPATCH with 0x55.
    config_ctx(sc, 1, 1, RING_NEG, 0)
    put_cmd(sc, RING_NEG, 0x00, 1, 64, DESC_VEC)
    select(sc, 1)
    sc.w(CP_CTX_TAIL, 0x10)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x55, 1000000)
    sc.read("s5_gfx_wrong_code", CP_CTX_FAULT)
    sc.read("s5_gfx_wrong_head", CP_CTX_HEAD)
    reset_ctx(sc, 1)
    # Compute engine rejects DRAW with 0x55.
    config_ctx(sc, 1, 2, RING_NEG, 0)
    put_cmd(sc, RING_NEG, 0x00, 2, 128, DESC_DRAW_1)
    select(sc, 1)
    sc.w(CP_CTX_TAIL, 0x10)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x55, 1000000)
    sc.read("s5_cmp_wrong_code", CP_CTX_FAULT)
    sc.read("s5_cmp_wrong_head", CP_CTX_HEAD)
    reset_ctx(sc, 1)
    # Reserved engine class 3 faults 0x56 at schedule time.
    config_ctx(sc, 1, 3, RING_NEG, 0)
    put_cmd(sc, RING_NEG, 0x00, 0, 0, 0)
    select(sc, 1)
    sc.w(CP_CTX_TAIL, 0x10)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x56, 1000000)
    sc.read("s5_bad_engine_code", CP_CTX_FAULT)
    sc.read("s5_bad_engine_head", CP_CTX_HEAD)
    reset_ctx(sc, 1)

    # -------- stage 6: legacy shared/4-context ring regression ---------------
    put_cmd(sc, RING_LEG0, 0x00, 0, 0, 0)
    put_cmd(sc, RING_LEG0, 0x10, 5, 0, 0x141)
    put_cmd(sc, RING_LEG0, 0x20, 7, 0, TS_LEG0)
    put_cmd(sc, RING_LEG2, 0x00, 0, 0, 0)
    put_cmd(sc, RING_LEG2, 0x10, 5, 0, 0x241)
    put_cmd(sc, RING_LEG2, 0x20, 7, 0, TS_LEG2)
    reset_ctx(sc, 0)
    reset_ctx(sc, 2)
    config_ctx(sc, 0, 0, RING_LEG0, 0x140)
    config_ctx(sc, 2, 0, RING_LEG2, 0x240)
    select(sc, 0)
    sc.w(CP_CTX_TAIL, 0x30)
    select(sc, 2)
    sc.w(CP_CTX_TAIL, 0x30)
    sc.w(CP_CTX_ENABLE, 1)
    select(sc, 0)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x141, 1000000)
    select(sc, 2)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x241, 1000000)
    select(sc, 0)
    sc.read("s6_leg0_fault", CP_CTX_FAULT)
    select(sc, 2)
    sc.read("s6_leg2_fault", CP_CTX_FAULT)
    sc.read("s6_engine", CP_CTX_ENGINE)
    select(sc, 0)
    sc.read("s6_engine0", CP_CTX_ENGINE)
    sc.dump(TS_LEG0, 8, os.path.join(out_dir, "s6_ts0.bin"))
    sc.dump(TS_LEG2, 8, os.path.join(out_dir, "s6_ts2.bin"))
    sc.lines.append("E")
    return sc


def run_sim(sim: str, image: str, script_path: str, read_names: list[str],
            max_cycles: int) -> tuple[str, dict[str, int]]:
    cmd = [sim, "--image", image, "--script", script_path,
           "--max-cycles", str(max_cycles)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")
    values = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(values) != len(read_names):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL expected {len(read_names)} RG reads, "
                         f"parsed {len(values)}")
    return out, dict(zip(read_names, values))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", ""))
    ap.add_argument("--max-cycles", type=int, default=8000000)
    args = ap.parse_args()
    sim = args.sim or os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        print(f"SKIP: simulator not available at {sim} "
              "(set AURORA_SIM or run scripts/build_sim.sh)")
        return 77

    build = os.path.join(ROOT, "build", "a1c")
    os.makedirs(build, exist_ok=True)
    image = os.path.join(build, "a1c_engine.img")
    build_image(image)
    sc = build_script(build)
    script_path = os.path.join(build, "a1c_engine.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    out, regs = run_sim(sim, image, script_path,
                        [n for n, _a in sc.reads], args.max_cycles)

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    def check_vec(path: str) -> None:
        data = open(path, "rb").read()
        need(len(data) == 128, f"{path} size")
        for i in range(32):
            want = 100 + 2 * i
            need(u32(data, 4 * i) == want,
                 f"{os.path.basename(path)} C[{i}]={u32(data, 4 * i)} "
                 f"expected {want}")

    def check_color(path: str) -> int:
        data = open(path, "rb").read()
        need(len(data) == VIEW * VIEW * 4, f"{path} size")
        nonzero = 0
        for i in range(VIEW * VIEW):
            word = u32(data, 4 * i)
            if word:
                need(word == FILL_COLOR,
                     f"{os.path.basename(path)} pixel {i} = 0x{word:08x}, "
                     f"expected 0x{FILL_COLOR:08x}")
                nonzero += 1
        need(nonzero > 50, f"{os.path.basename(path)} only {nonzero} pixels")
        cx = VIEW // 2
        center = u32(data, 4 * (cx + cx * VIEW))
        need(center == FILL_COLOR,
             f"{os.path.basename(path)} center pixel=0x{center:08x}")
        need(u32(data, 0) == 0, f"{os.path.basename(path)} corner 0 not clear")
        return nonzero

    # Stage 1: graphics-first triangle DRAW + compute vecadd.
    check_vec(os.path.join(build, "s1_vec.bin"))
    n1 = check_color(os.path.join(build, "s1_color.bin"))
    need(regs["s1_gfx_fault"] == 0, f"stage1 gfx fault=0x{regs['s1_gfx_fault']:x}")
    need(regs["s1_cmp_fault"] == 0, f"stage1 cmp fault=0x{regs['s1_cmp_fault']:x}")
    need(regs["s1_both_pending"] > 0,
         f"stage1 both-pending cycles={regs['s1_both_pending']}")
    need(regs["s1_switches"] > 0, f"stage1 switches={regs['s1_switches']}")
    need(regs["s1_gfx_retired"] > 0 and regs["s1_cmp_retired"] > 0,
         "stage1 retired counters")
    need(int.from_bytes(open(os.path.join(build, "s1_ts_g.bin"), "rb").read(),
                         "little") != 0, "stage1 graphics timestamp")
    need(int.from_bytes(open(os.path.join(build, "s1_ts_c.bin"), "rb").read(),
                         "little") != 0, "stage1 compute timestamp")

    # Stage 2: compute-first order.
    check_vec(os.path.join(build, "s2_vec.bin"))
    n2 = check_color(os.path.join(build, "s2_color.bin"))
    need(regs["s2_gfx_fault"] == 0 and regs["s2_cmp_fault"] == 0,
         "stage2 faults")
    need(regs["s2_both_pending"] > regs["s1_both_pending"],
         "stage2 both-pending counter did not advance")
    need(regs["s2_gfx_retired"] > 1 and regs["s2_cmp_retired"] > 1,
         "stage2 retired counters did not advance")
    need(int.from_bytes(open(os.path.join(build, "s2_ts_g.bin"), "rb").read(),
                         "little") != 0, "stage2 graphics timestamp")
    need(int.from_bytes(open(os.path.join(build, "s2_ts_c.bin"), "rb").read(),
                         "little") != 0, "stage2 compute timestamp")

    # Stage 3: cross-engine wait in both directions.
    check_vec(os.path.join(build, "s3a_vec.bin"))
    need(regs["s3a_gfx_fault"] == 0 and regs["s3a_cmp_fault"] == 0,
         "stage3a faults")
    need(int.from_bytes(open(os.path.join(build, "s3a_ts_g.bin"), "rb").read(),
                         "little") != 0, "stage3a graphics timestamp")
    need(int.from_bytes(open(os.path.join(build, "s3a_ts_c.bin"), "rb").read(),
                         "little") != 0, "stage3a compute timestamp")
    need(regs["s3b_gfx_fault"] == 0 and regs["s3b_cmp_fault"] == 0,
         "stage3b faults")
    need(int.from_bytes(open(os.path.join(build, "s3b_ts_g.bin"), "rb").read(),
                         "little") != 0, "stage3b graphics timestamp")
    need(int.from_bytes(open(os.path.join(build, "s3b_ts_c.bin"), "rb").read(),
                         "little") != 0, "stage3b compute timestamp")

    # Stage 4: compute preemption + graphics reset isolation.
    need(3 <= regs["s4_saved_wg"] < 8,
         f"stage4 saved WG cursor={regs['s4_saved_wg']}")
    need((regs["s4_preempt_status"] & 1) == 1,
         f"stage4 preempt status=0x{regs['s4_preempt_status']:x}")
    need(regs["s4_gfx_head_after_reset"] == 0 and
         regs["s4_gfx_fence_after_reset"] == 0,
         "stage4 graphics reset did not clear graphics context")
    need((regs["s4_cmp_status_after_reset"] & 1) == 1,
         f"stage4 compute preempt state lost: "
         f"0x{regs['s4_cmp_status_after_reset']:x}")
    need(regs["s4_cmp_saved_after_reset"] == regs["s4_saved_wg"],
         "stage4 compute saved cursor changed after graphics reset")
    need(regs["s4_cmp_fault"] == 0 and regs["s4_gfx_fault"] == 0,
         "stage4 faults")
    need(int.from_bytes(open(os.path.join(build, "s4_ts_g.bin"), "rb").read(),
                         "little") != 0, "stage4 graphics timestamp")
    pre = open(os.path.join(build, "s4_preempt.bin"), "rb").read()
    need(len(pre) == 8 * 32 * 4, "stage4 preempt dump size")
    for wg in range(8):
        for lane in range(32):
            idx = wg * 32 + lane
            want = wg * 69 + lane
            got = u32(pre, 4 * idx)
            need(got == want,
                 f"stage4 preempt A[{wg},{lane}]={got} expected {want}")

    # Stage 5: engine-class faults.
    need(regs["s5_gfx_wrong_code"] == 0x55, "stage5 graphics WrongEngine code")
    need(regs["s5_gfx_wrong_head"] == 0, "stage5 graphics WrongEngine head")
    need(regs["s5_cmp_wrong_code"] == 0x55, "stage5 compute WrongEngine code")
    need(regs["s5_cmp_wrong_head"] == 0, "stage5 compute WrongEngine head")
    need(regs["s5_bad_engine_code"] == 0x56, "stage5 BadEngine code")
    need(regs["s5_bad_engine_head"] == 0, "stage5 BadEngine head")

    # Stage 6: legacy shared ring regression.
    need(regs["s6_leg0_fault"] == 0 and regs["s6_leg2_fault"] == 0,
         "stage6 legacy faults")
    need(regs["s6_engine"] == 0 and regs["s6_engine0"] == 0,
         "stage6 legacy engine class readback")
    need(int.from_bytes(open(os.path.join(build, "s6_ts0.bin"), "rb").read(),
                         "little") != 0, "stage6 legacy ctx0 timestamp")
    need(int.from_bytes(open(os.path.join(build, "s6_ts2.bin"), "rb").read(),
                         "little") != 0, "stage6 legacy ctx2 timestamp")

    cm = re.search(r"cycles=(\d+) status=", out)
    total_cycles = int(cm.group(1)) if cm else -1
    print(f"PASS a1c_engine: cycles={total_cycles}, "
          f"triangle pixels={n1}/{n2} (both orders), "
          f"vecadd 32/32, both_pending={regs['s2_both_pending']}, "
          f"switches={regs['s2_switches']}, "
          f"gfx_retired={regs['s2_gfx_retired']}, "
          f"cmp_retired={regs['s2_cmp_retired']}, "
          f"savedWg={regs['s4_saved_wg']}, "
          f"wrongEngine=0x{regs['s5_gfx_wrong_code']:x}, "
          f"badEngine=0x{regs['s5_bad_engine_code']:x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
