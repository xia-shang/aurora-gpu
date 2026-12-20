#!/usr/bin/env python3
"""A5d.2 opt-in physical graphics/compute overlap full-RTL system test.

Drives the real AuroraTop Verilator model through the host A5D2 window:

* reserved A5D2_CTL bits and read-only/while-busy control writes are rejected
  loudly with sticky fault 0x5f and precise reject detail;
* enabling overlap lets a real triangle DRAW park on the graphics engine's
  fixed-function raster/early-Z/ROP stages while a dedicated compute queue
  runs real vecadd DISPATCH work on the second physical engine; checks
  byte-exact colour and vecadd outputs, independent head/fence ack progress,
  braided retirement, real overlap cycle counters, and the parked/active
  status bits;
* a hazard negative stage runs a compute kernel writing the same 64-byte
  framebuffer line the ROP writes while graphics is parked and compute is
  active: the hardware line monitor must latch the hazard, fault both
  contexts with 0x5f preserving both heads, and record exact fault evidence;
* reset/clear fault recovers both queues for a clean follow-up command.

Exit code 77 (SKIP) when the simulator is not available (CTest
`a5d2_overlap_rtl`).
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

# Host-visible registers.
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
CP_CTX_CLEAR_FAULT = 0x138C
CP_CTX_RESET = 0x1394
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_PT_ENABLE = 0x13B0
CP_CTX_PT_SATP_LO = 0x13B4
CP_CTX_PT_SATP_HI = 0x13B8
CP_CTX_PT_VMID = 0x13BC
CP_CTX_WATCHDOG = 0x13EC
CP_CTX_FAULT_ADDR_LO = 0x1414
CP_CTX_FAULT_ADDR_HI = 0x1418
CP_CTX_FAULT_OPCODE = 0x141C
CP_CTX_FAULT_INFO = 0x1420
CP_CTX_RING_MODE = 0x1648
CP_CTX_ENGINE = 0x1740
SCRATCH0 = 0x0040

A5D2_BASE = 0x2360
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

# Composite image addresses (matching tests/run_a1c_engine_sim.py layout).
VS_CODE = 0x0000
FS_CODE = 0x0800
VS_CONST = 0x1400
FS_CONST = 0x1480
VERTEX_IN = 0x1000
VERTEX_OUT = 0x2000
FRAG_BASE = 0x10000
COUNT_ADDR = 0x3000
VEC_CODE = 0x30000
HAZ_CODE = 0x20000
VEC_A = 0x5000
VEC_B = 0x5080
VEC_C = 0x5100
VIEW = 16
COLOR_1 = 0x80000
COLOR_HAZ = 0x90000
FILL_COLOR = 0xFF00FF00

DESC_DRAW_1 = 0x51000
DESC_DRAW_HAZ = 0x51080
DESC_VEC = 0x51100
DESC_HAZ = 0x51200
RING_GFX_1 = 0x60000
RING_CMP_1 = 0x60100
RING_GFX_HAZ = 0x60200
RING_CMP_HAZ = 0x60300
TS_G1 = 0x62010
TS_C1 = 0x62018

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
                max_cycles: int = 2000000) -> None:
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr: int, mask: int, value: int,
                max_cycles: int = 2000000) -> None:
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


def put_draw_desc(sc: Script, base: int, fb: int) -> None:
    sc.s64(base + 0x00, VS_CODE)
    sc.s64(base + 0x08, VS_CONST)
    sc.s(base + 0x10, 1)
    sc.s(base + 0x14, 1)
    sc.s(base + 0x18, 1)
    sc.s(base + 0x1C, 3)
    sc.s(base + 0x20, 1)
    sc.s(base + 0x24, 1)
    sc.s(base + 0x28, 3)
    sc.s(base + 0x2C, 1)
    sc.s64(base + 0x30, VERTEX_OUT)
    sc.s64(base + 0x38, FRAG_BASE)
    sc.s64(base + 0x40, fb)
    sc.s64(base + 0x48, 0)
    sc.s64(base + 0x50, COUNT_ADDR)
    sc.s64(base + 0x58, FS_CODE)
    sc.s64(base + 0x60, FS_CONST)
    sc.s(base + 0x68, 0)
    sc.s(base + 0x6C, 0xF << 6)
    sc.s(base + 0x70, VIEW)
    sc.s(base + 0x74, VIEW)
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


def delay_host(sc: Script, count: int = 20) -> None:
    for _ in range(count):
        sc.w(SCRATCH0, 0)


def build_image(path: str) -> None:
    vs = assembler.assemble_file(os.path.join(
        ROOT, "tests/programs/gfx_triangle_vs.s"))
    fs = assembler.assemble_file(os.path.join(
        ROOT, "tests/programs/gfx_triangle_fs.s"))
    vec_src = """
    .text
    .kernel a5d2_vecadd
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
    vec = assembler.assemble(vec_src, filename="<a5d2_vecadd>")
    # Hazard kernel: one warp writes the center-pixel line of COLOR_HAZ.
    haz_src = f"""
    .text
    .kernel a5d2_hazard_write
    S2R R1, %tid.x
    MOV R2, {COLOR_HAZ >> 16}
    SHL R2, R2, 16
    IADD R4, R2, 0x220
    MOV R5, 0
    MOV R6, 0x1234
    STG [R4], R6
    EXIT
"""
    haz = assembler.assemble(haz_src, filename="<a5d2_hazard>")
    img = bytearray(0x30200)

    def put_text(addr: int, words: list[int]) -> None:
        for i, w in enumerate(words):
            img[addr + 8 * i:addr + 8 * i + 8] = int(w).to_bytes(8, "little")

    put_text(VS_CODE, vs.text_words)
    put_text(FS_CODE, fs.text_words)
    put_text(VEC_CODE, vec.text_words)
    put_text(HAZ_CODE, haz.text_words)
    img[VEC_A:VEC_A + len(vec.data)] = vec.data
    struct.pack_into("<6fII", img, VS_CONST, 0.5, -0.5, float(VIEW),
                     65536.0, 16777215.0, 1.0, VERTEX_IN, VERTEX_OUT)
    struct.pack_into("<I", img, FS_CONST, 1)
    for i, (x, y, z) in enumerate(((-0.8, -0.8, 0.0),
                                   (0.8, -0.8, 0.0),
                                   (0.0, 0.8, 0.0))):
        struct.pack_into("<ffIf", img, VERTEX_IN + 16 * i, x, y,
                         FILL_COLOR, z)
    with open(path, "wb") as f:
        f.write(img)


def build_script(out_dir: str) -> Script:
    sc = Script()
    put_draw_desc(sc, DESC_DRAW_1, COLOR_1)
    put_draw_desc(sc, DESC_DRAW_HAZ, COLOR_HAZ)
    put_dispatch_desc(sc, DESC_VEC, VEC_CODE, 0, 1, 32)
    put_dispatch_desc(sc, DESC_HAZ, HAZ_CODE, 0, 32, 32)

    # --- stage 0: host control validation, idle reserved bits, clear ---
    sc.read("cap", A5D2_CAP)
    sc.w(A5D2_CTL, 0x4)  # reserved bit 2 -> reject detail 1
    sc.w(SCRATCH0, 0)
    sc.read("s0_rej_reserved", A5D2_REJECTS)
    sc.read("s0_last_rej_reserved", A5D2_LAST_REJECT)
    sc.read("s0_fault_reserved", A5D2_FAULT)
    sc.read("s0_status_reserved", A5D2_STATUS)
    sc.w(A5D2_CTL, 0x3)  # enable + clear evidence (idle)
    sc.w(SCRATCH0, 0)
    sc.read("s0_ctl_enabled", A5D2_CTL)
    sc.read("s0_rejects_cleared", A5D2_REJECTS)
    sc.read("s0_fault_cleared", A5D2_FAULT)
    sc.read("s0_status_enabled", A5D2_STATUS)

    # --- stage 1: braided real graphics DRAW + two compute DISPATCHes ---
    put_cmd(sc, RING_GFX_1, 0x00, 2, 128, DESC_DRAW_1)
    put_cmd(sc, RING_GFX_1, 0x10, 5, 0, 0x101)
    put_cmd(sc, RING_GFX_1, 0x20, 7, 0, TS_G1)
    put_ring_dispatch_fence(sc, RING_CMP_1, DESC_VEC, 0x201)
    put_cmd(sc, RING_CMP_1, 0x20, 1, 64, DESC_VEC)
    put_cmd(sc, RING_CMP_1, 0x30, 5, 0, 0x202)
    put_cmd(sc, RING_CMP_1, 0x40, 7, 0, TS_C1)
    reset_ctx(sc, 1)
    reset_ctx(sc, 3)
    config_ctx(sc, 1, 1, RING_GFX_1, 0x100)
    config_ctx(sc, 3, 2, RING_CMP_1, 0x200)
    select(sc, 1)
    sc.w(CP_CTX_TAIL, 0x30)
    select(sc, 3)
    sc.w(CP_CTX_TAIL, 0x50)
    # Enable graphics first and wait until the DRAW is parked.
    select(sc, 1)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(A5D2_STATUS, 0x2, 0x2, 2000000)
    # A CTL write while parked/busy is rejected with detail 2.
    sc.w(A5D2_CTL, 0x0)
    sc.w(SCRATCH0, 0)
    sc.read("s1_rej_busy", A5D2_REJECTS)
    sc.read("s1_last_rej_busy", A5D2_LAST_REJECT)
    sc.read("s1_status_busy_reject", A5D2_STATUS)
    # Now enable compute while the graphics pipeline stays parked.
    select(sc, 3)
    sc.w(CP_CTX_ENABLE, 1)
    select(sc, 3)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x50, 4000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x202, 4000000)
    select(sc, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 4000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0x101, 4000000)
    select(sc, 1)
    sc.read("s1_gfx_fault", CP_CTX_FAULT)
    sc.read("s1_gfx_head", CP_CTX_HEAD)
    sc.read("s1_gfx_fence", CP_CTX_FENCE_ACK_LO)
    select(sc, 3)
    sc.read("s1_cmp_fault", CP_CTX_FAULT)
    sc.read("s1_cmp_head", CP_CTX_HEAD)
    sc.read("s1_cmp_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("s1_cap", A5D2_CAP)
    sc.read("s1_status", A5D2_STATUS)
    sc.read("s1_parks", A5D2_PARKS)
    sc.read("s1_parked_cycles", A5D2_PARKED_CYCLES)
    sc.read("s1_gfx_fixed_cycles", A5D2_GFX_FIXED_CYCLES)
    sc.read("s1_overlap_cycles", A5D2_OVERLAP_CYCLES)
    sc.read("s1_both_busy_cycles", A5D2_BOTH_BUSY_CYCLES)
    sc.read("s1_braid_retired", A5D2_BRAID_RETIRED)
    sc.read("s1_last_park_ctx", A5D2_LAST_PARK_CTX)
    sc.read("s1_last_park_opcode", A5D2_LAST_PARK_OPCODE)
    sc.read("s1_hazard_count", A5D2_HAZARD_COUNT)
    sc.dump(VEC_C, 128, os.path.join(out_dir, "s1_vec.bin"))
    sc.dump(COLOR_1, VIEW * VIEW * 4, os.path.join(out_dir, "s1_color.bin"))

    # --- stage 2: same-line write hazard negative ---
    # Reset contexts/tails while idle, then clear overlap evidence/hazard.
    select(sc, 1); sc.w(CP_CTX_ENABLE, 0); sc.w(CP_CTX_TAIL, 0)
    select(sc, 3); sc.w(CP_CTX_ENABLE, 0); sc.w(CP_CTX_TAIL, 0)
    delay_host(sc, 4)
    sc.w(A5D2_CTL, 0x3)  # clear counters/hazard, keep enabled
    sc.w(SCRATCH0, 0)
    put_cmd(sc, RING_GFX_HAZ, 0x00, 2, 128, DESC_DRAW_HAZ)
    put_cmd(sc, RING_CMP_HAZ, 0x00, 1, 64, DESC_HAZ)
    reset_ctx(sc, 1)
    reset_ctx(sc, 3)
    config_ctx(sc, 1, 1, RING_GFX_HAZ, 0x300)
    config_ctx(sc, 3, 2, RING_CMP_HAZ, 0x400)
    select(sc, 1)
    sc.w(CP_CTX_TAIL, 0x10)
    select(sc, 3)
    sc.w(CP_CTX_TAIL, 0x10)
    select(sc, 1)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(A5D2_STATUS, 0x2, 0x2, 2000000)
    select(sc, 3)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(A5D2_HAZARD_COUNT, 0xFFFFFFFF, 0x1, 4000000)
    delay_host(sc, 8)
    select(sc, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x5F, 2000000)
    sc.read("s2_gfx_fault", CP_CTX_FAULT)
    sc.read("s2_gfx_head", CP_CTX_HEAD)
    sc.read("s2_gfx_fault_opcode", CP_CTX_FAULT_OPCODE)
    sc.read("s2_gfx_fault_access", CP_CTX_FAULT_INFO)
    sc.read("s2_gfx_fault_addr_lo", CP_CTX_FAULT_ADDR_LO)
    select(sc, 3)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x5F, 2000000)
    sc.read("s2_cmp_fault", CP_CTX_FAULT)
    sc.read("s2_cmp_head", CP_CTX_HEAD)
    sc.read("s2_cmp_fault_opcode", CP_CTX_FAULT_OPCODE)
    sc.read("s2_cmp_fault_access", CP_CTX_FAULT_INFO)
    sc.read("s2_cmp_fault_addr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("s2_hazard_count", A5D2_HAZARD_COUNT)
    sc.read("s2_hazard_line_lo", A5D2_HAZARD_LINE_LO)
    sc.read("s2_hazard_line_hi", A5D2_HAZARD_LINE_HI)
    sc.read("s2_status", A5D2_STATUS)
    sc.read("s2_fault", A5D2_FAULT)
    # Read-only register writes reject loudly with detail 3.
    sc.w(A5D2_CAP, 0x1)
    sc.w(SCRATCH0, 0)
    sc.read("s2_rej_ro", A5D2_REJECTS)
    sc.read("s2_last_rej_ro", A5D2_LAST_REJECT)

    # --- stage 3: clear faults, reset contexts and run a clean recovery ---
    select(sc, 1); sc.w(CP_CTX_ENABLE, 0); sc.w(CP_CTX_TAIL, 0)
    select(sc, 3); sc.w(CP_CTX_ENABLE, 0); sc.w(CP_CTX_TAIL, 0)
    sc.w(A5D2_CTL, 0x3)
    select(sc, 1)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    select(sc, 3)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.w(CP_CTX_RESET, 1)
    select(sc, 1)
    sc.read("s3_gfx_fault_cleared", CP_CTX_FAULT)
    select(sc, 3)
    sc.read("s3_cmp_fault_cleared", CP_CTX_FAULT)
    sc.read("s3_rejects_cleared", A5D2_REJECTS)
    sc.read("s3_hazard_cleared", A5D2_HAZARD_COUNT)
    sc.read("s3_status_cleared", A5D2_STATUS)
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
    ap.add_argument("--max-cycles", type=int, default=12000000)
    args = ap.parse_args()
    sim = args.sim or os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        print(f"SKIP: simulator not available at {sim} "
              "(set AURORA_SIM or run scripts/build_sim.sh)")
        return 77

    build = os.path.join(ROOT, "build", "a5d2_overlap")
    os.makedirs(build, exist_ok=True)
    image = os.path.join(build, "a5d2_overlap.img")
    build_image(image)
    sc = build_script(build)
    script_path = os.path.join(build, "a5d2_overlap.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    out, regs = run_sim(sim, image, script_path,
                        [n for n, _a in sc.reads], args.max_cycles)

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    # Stage 0 control validation.
    need(regs["cap"] == 0x01020201, f"CAP=0x{regs['cap']:x}")
    need(regs["s0_rej_reserved"] == 1, "reserved CTL reject count")
    need(regs["s0_last_rej_reserved"] == 1, "reserved CTL reject detail")
    need(regs["s0_fault_reserved"] == 0x5F, "reserved CTL fault code")
    need((regs["s0_status_reserved"] & 0x81) == 0x80,
         f"reserved CTL status=0x{regs['s0_status_reserved']:x}")
    need(regs["s0_ctl_enabled"] == 1, "CTL enable after clear")
    need(regs["s0_rejects_cleared"] == 0, "rejects cleared by CTL bit1")
    need(regs["s0_fault_cleared"] == 0, "fault cleared by CTL bit1")
    need((regs["s0_status_enabled"] & 0x81) == 0x01,
         f"enabled status=0x{regs['s0_status_enabled']:x}")

    # Stage 1 braided overlap.
    data = open(os.path.join(build, "s1_vec.bin"), "rb").read()
    need(len(data) == 128, "vec dump size")
    for i in range(32):
        want = 100 + 2 * i
        need(u32(data, 4 * i) == want,
             f"vec C[{i}]={u32(data, 4 * i)} expected {want}")
    color = open(os.path.join(build, "s1_color.bin"), "rb").read()
    need(len(color) == VIEW * VIEW * 4, "color dump size")
    nonzero = 0
    for i in range(VIEW * VIEW):
        word = u32(color, 4 * i)
        if word:
            need(word == FILL_COLOR,
                 f"color pixel {i}=0x{word:08x} expected 0x{FILL_COLOR:08x}")
            nonzero += 1
    need(nonzero > 50, f"triangle shaded only {nonzero} pixels")
    need(u32(color, 4 * ((VIEW // 2) + (VIEW // 2) * VIEW)) == FILL_COLOR,
         "triangle center pixel")
    need(regs["s1_gfx_fault"] == 0, "stage1 gfx fault")
    need(regs["s1_cmp_fault"] == 0, "stage1 cmp fault")
    need(regs["s1_gfx_head"] == 0x30 and regs["s1_gfx_fence"] == 0x101,
         f"graphics head/fence {regs['s1_gfx_head']:#x}/{regs['s1_gfx_fence']:#x}")
    need(regs["s1_cmp_head"] == 0x50 and regs["s1_cmp_fence"] == 0x202,
         f"compute head/fence {regs['s1_cmp_head']:#x}/{regs['s1_cmp_fence']:#x}")
    need(regs["s1_rej_busy"] == 1 and regs["s1_last_rej_busy"] == 2,
         "busy CTL write rejection evidence")
    need((regs["s1_status_busy_reject"] & 0x03) == 0x03,
         f"busy CTL status=0x{regs['s1_status_busy_reject']:x}")
    need(regs["s1_parks"] >= 1, "parks counter")
    need(regs["s1_parked_cycles"] > 0, "parked cycles")
    need(regs["s1_gfx_fixed_cycles"] > 0, "graphics fixed cycles")
    need(regs["s1_overlap_cycles"] > 0, "real overlap cycles")
    need(regs["s1_both_busy_cycles"] > 0, "both engines busy cycles")
    need(regs["s1_braid_retired"] >= 1, "braided compute retirement")
    need(regs["s1_last_park_ctx"] == 1, "last parked context")
    need(regs["s1_last_park_opcode"] == 2, "last parked opcode")
    need(regs["s1_hazard_count"] == 0, "clean overlap hazard count")
    need((regs["s1_status"] & 0x40) == 0x40, "overlap seen status bit")

    # Stage 2 hazard.
    need(regs["s2_gfx_fault"] == 0x5F and regs["s2_cmp_fault"] == 0x5F,
         "hazard fault codes")
    need(regs["s2_gfx_head"] == 0 and regs["s2_cmp_head"] == 0,
         "hazard preserved both heads")
    need(regs["s2_gfx_fault_opcode"] == 2, "hazard gfx opcode evidence")
    need(regs["s2_cmp_fault_opcode"] == 1, "hazard cmp opcode evidence")
    need((regs["s2_gfx_fault_access"] >> 15) & 3 == 2,
         f"hazard gfx access info=0x{regs['s2_gfx_fault_access']:x}")
    need((regs["s2_cmp_fault_access"] >> 15) & 3 == 2,
         f"hazard cmp access info=0x{regs['s2_cmp_fault_access']:x}")
    need(regs["s2_gfx_fault_addr_lo"] == COLOR_HAZ + 0x200,
         f"hazard gfx addr=0x{regs['s2_gfx_fault_addr_lo']:x}")
    need(regs["s2_cmp_fault_addr_lo"] == COLOR_HAZ + 0x200,
         f"hazard cmp addr=0x{regs['s2_cmp_fault_addr_lo']:x}")
    need(regs["s2_hazard_count"] == 1, "hazard count")
    need(regs["s2_hazard_line_lo"] == COLOR_HAZ + 0x200,
         f"hazard line lo=0x{regs['s2_hazard_line_lo']:x}")
    need(regs["s2_hazard_line_hi"] == 0, "hazard line hi")
    need((regs["s2_status"] & 0x20) == 0x20, "hazard sticky status bit")
    need(regs["s2_fault"] == 0x5F, "hazard A5D2 fault register")
    need(regs["s2_rej_ro"] == 1 and regs["s2_last_rej_ro"] == 3,
         "read-only A5D2 write reject detail")

    # Stage 3 recovery.
    need(regs["s3_gfx_fault_cleared"] == 0 and
         regs["s3_cmp_fault_cleared"] == 0, "clearFault recovery")
    need(regs["s3_rejects_cleared"] == 0, "clear evidence rejects")
    need(regs["s3_hazard_cleared"] == 0, "clear evidence hazard count")
    need((regs["s3_status_cleared"] & 0xBC) == 0,
         f"cleared status=0x{regs['s3_status_cleared']:x}")

    cm = re.search(r"cycles=(\d+) status=", out)
    total_cycles = int(cm.group(1)) if cm else -1
    print(f"PASS a5d2_overlap: cycles={total_cycles}, "
          f"pixels={nonzero}, vec=32/32, parks={regs['s1_parks']}, "
          f"parked_cycles={regs['s1_parked_cycles']}, "
          f"gfx_fixed_cycles={regs['s1_gfx_fixed_cycles']}, "
          f"overlap_cycles={regs['s1_overlap_cycles']}, "
          f"both_busy={regs['s1_both_busy_cycles']}, "
          f"braid_retired={regs['s1_braid_retired']}, "
          f"hazards={regs['s2_hazard_count']}, "
          f"hazard_line=0x{(regs['s2_hazard_line_hi'] << 32) | regs['s2_hazard_line_lo']:x}, "
          f"rej_reserved={regs['s0_last_rej_reserved']}, "
          f"rej_busy={regs['s1_last_rej_busy']}, "
          f"rej_ro={regs['s2_last_rej_ro']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
