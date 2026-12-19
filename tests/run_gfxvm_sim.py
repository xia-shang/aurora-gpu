#!/usr/bin/env python3
"""A4a/A1e full-RTL graphics virtual-memory translation test.

Runs the default Verilator ``aurora_sim`` (no shared-MMU/L2-special build
needed) and exercises the real CP -> DrawEngine -> Rasterizer/ROP and
PrimitiveAssembler/ROP memory paths through the top-level
``GfxMemTranslator``:

* legacy physical context 0 regression (``ptEnable=0``): a real triangle DRAW
  with depth and query writes leaves ``CP_VM_REQUESTS``/``GFX_VM_REQUESTS``
  untouched and produces the reference colour/depth/count/query words;
* translated contexts using the existing per-context ``CP_CTX_PT_*`` record:
  same virtual addresses (ring, descriptor, vertex, fragment, colour, depth,
  count and query pages) mapped to private physical pages for three translated
  contexts (plus the physical baseline context 0), including same-VA/
  different-root isolation with automatic ASID shootdown;
* explicit leaf remap + ``CP_VM_FLUSH_ASID``: the new colour page is observed
  and the old physical page is untouched;
* precise graphics page faults: an invalidated vertex leaf faults the
  rasterizer (read, code 2) and a read-only colour leaf faults the ROP's
  colour write after its colour-line read (write permission, code 3); the CP
  latches fault code ``0x5c``, the head does not
  advance, the ``GFX_VM_*`` window records VA/access/context/ASID/VMID/engine/
  detailed code, no physical output is written, and ``GFX_VM_FAULT_CLEAR`` +
  leaf repair + flush + CP ``clearFault`` recovers;
* raw legacy-host graphics translation with the global ``MMU_*`` window:
  indexed PrimitiveAssembler input (index/vertex fetch), triangle/TV/count
  writes, rasterizer vertex fetch/fragment writes, and ROP colour/depth/
  stencil framebuffer traffic all match the physical baseline byte-for-byte.

Exit code 77 (SKIP) when the simulator is absent.

    python3 tests/run_gfxvm_sim.py --sim build/obj_dir/aurora_sim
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

from aurora_asm import assembler  # noqa: E402

# Host-visible registers (Host.scala).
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

CP_VM_REQUESTS = 0x1600
CP_VM_TLB_HITS = 0x1604
CP_VM_TLB_MISSES = 0x1608
CP_VM_WALKS = 0x160C
CP_VM_WALK_LINES = 0x1610
CP_VM_FAULTS = 0x1614
CP_VM_FLUSH_ASID_COUNT = 0x1618
CP_VM_FLUSH_ALL_COUNT = 0x161C
CP_VM_FLUSH = 0x162C
CP_VM_FLUSH_ASID = 0x1630

GFX_VM_REQUESTS = 0x1F00
GFX_VM_TLB_HITS = 0x1F04
GFX_VM_TLB_MISSES = 0x1F08
GFX_VM_WALKS = 0x1F0C
GFX_VM_WALK_LINES = 0x1F10
GFX_VM_FAULTS = 0x1F14
GFX_VM_FLUSH_ASID_COUNT = 0x1F18
GFX_VM_FLUSH_ALL_COUNT = 0x1F1C
GFX_VM_LAST_FAULT_CODE = 0x1F20
GFX_VM_LAST_FAULT_ADDR_LO = 0x1F24
GFX_VM_LAST_FAULT_ADDR_HI = 0x1F28
GFX_VM_LAST_FAULT_TAGS = 0x1F2C
GFX_VM_FAULT_CLEAR = 0x1F30
GFX_VM_SHARED_FAULT_COUNT = 0x1F34

MMU_ENABLE = 0x01E0
MMU_SATP_LO = 0x01E4
MMU_SATP_HI = 0x01E8
MMU_FLUSH = 0x01EC
MMU_FLUSH_ASID = 0x01FC
SH_MMU_VMID = 0x18E4

# Low physical memory shared by all roots (identity 1 GiB leaf).
VS_CODE = 0x0000
FS_CODE = 0x0800
ATTR_IN = 0x1000
VS_CONST = [0x1200, 0x1300, 0x1400, 0x1500]
FS_CONST = [0x1600, 0x1700, 0x1800, 0x1900]
VIEW = 4
VIEW_FIXED = VIEW << 16

# Page-table roots (4 KiB tables).
ROOT_A, L1_A, L0_A = 0x30000, 0x31000, 0x32000
ROOT_B, L1_B, L0_B = 0x33000, 0x34000, 0x35000
ROOT_C, L1_C, L0_C = 0x36000, 0x37000, 0x38000
ROOT_D, L1_D, L0_D = 0x39000, 0x3A000, 0x3B000

# Physical buffer sets (ring, desc, vert, frag, color, depth, count, query).
# ctx0 is the legacy physical baseline; ctx1..3 are translated.
PA_SETS = [
    0x20000, 0x40000, 0x50000, 0x60000,
]
OFF_RING, OFF_DESC, OFF_VERT, OFF_FRAG, OFF_COLOR = 0, 0x1000, 0x2000, 0x3000, 0x4000
OFF_DEPTH, OFF_COUNT, OFF_QUERY, OFF_RING2, OFF_COLOR_NEW = (
    0x5000, 0x6000, 0x7000, 0x8000, 0x9000)

VA_RING = 0x40000000
VA_DESC = 0x40001000
VA_VERT = 0x40002000
VA_FRAG = 0x40003000
VA_COLOR = 0x40004000
VA_DEPTH = 0x40005000
VA_COUNT = 0x40006000
VA_QUERY = 0x40007000
VA_RING2 = 0x40008000
VA_COLOR_NEW = 0x40009000

# Raw legacy-host stage physical pages (input shared; baseline vs translated).
RAW_IN = 0x70000
RAW_IDX = 0x71000
RAW_TRI = 0x72000
RAW_TV = 0x73000
RAW_PRIMCOUNT = 0x74000
RAW_FRAG = 0x75000
RAW_COUNT = 0x76000
RAW_COLOR = 0x77000
RAW_DEPTH = 0x78000
RAW_STENCIL = 0x79000
RAW_B_TRI = 0x7A000
RAW_B_TV = 0x7B000
RAW_B_PRIMCOUNT = 0x7C000
RAW_B_FRAG = 0x7D000
RAW_B_COUNT = 0x7E000
RAW_B_COLOR = 0x7F000
RAW_B_DEPTH = 0x80000
RAW_B_STENCIL = 0x81000

VA_RAW_IN = 0x40000000
VA_RAW_IDX = 0x40001000
VA_RAW_TRI = 0x40002000
VA_RAW_TV = 0x40003000
VA_RAW_PRIMCOUNT = 0x40004000
VA_RAW_FRAG = 0x40005000
VA_RAW_COUNT = 0x40006000
VA_RAW_COLOR = 0x40007000
VA_RAW_DEPTH = 0x40008000
VA_RAW_STENCIL = 0x40009000

IMAGE_SIZE = 0x90000

PTE_V = 0x001
PTE_R = 0x002
PTE_W = 0x004
PTE_X = 0x008
PTE_A = 0x040
PTE_D = 0x080
PTE_ID_1G = PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D
PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D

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

    def dump(self, addr: int, size: int, name: str, paths: dict) -> None:
        path = os.path.join(paths["out_dir"], name)
        paths[name] = path
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def put32(img: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<I", img, addr, value & 0xFFFFFFFF)


def put64(img: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<Q", img, addr, value & 0xFFFFFFFFFFFFFFFF)


def put_leaf(img: bytearray, table: int, idx: int, pa: int, flags: int) -> None:
    put64(img, table + 8 * idx, ((pa >> 12) << 10) | flags)


def make_satp(root: int, asid: int) -> int:
    return (8 << 60) | ((asid & 0x1FF) << 44) | ((root >> 12) & 0xFFFFFFFFFF)


def put_cmd(img: bytearray, base: int, off: int, opcode: int, size: int,
            payload: int) -> None:
    put32(img, base + off + 0x0, opcode)
    put32(img, base + off + 0x4, (size & 0xFFFF) << 16)
    put64(img, base + off + 0x8, payload)


def put_draw_desc(img: bytearray, base: int, ctx: int, pa_base: int,
                  translated: bool) -> None:
    vb = (VA_VERT if translated else pa_base + OFF_VERT)
    fb = (VA_FRAG if translated else pa_base + OFF_FRAG)
    cb = (VA_COLOR if translated else pa_base + OFF_COLOR)
    db = (VA_DEPTH if translated else pa_base + OFF_DEPTH)
    ca = (VA_COUNT if translated else pa_base + OFF_COUNT)
    put64(img, base + 0x00, VS_CODE)
    put64(img, base + 0x08, VS_CONST[ctx])
    put32(img, base + 0x10, 1)
    put32(img, base + 0x14, 1)
    put32(img, base + 0x18, 1)
    put32(img, base + 0x1C, 3)
    put32(img, base + 0x20, 1)
    put32(img, base + 0x24, 1)
    put32(img, base + 0x28, 3)
    put32(img, base + 0x2C, 1)
    put64(img, base + 0x30, vb)
    put64(img, base + 0x38, fb)
    put64(img, base + 0x40, cb)
    put64(img, base + 0x48, db)
    put64(img, base + 0x50, ca)
    put64(img, base + 0x58, FS_CODE)
    put64(img, base + 0x60, FS_CONST[ctx])
    put32(img, base + 0x68, 0)
    # depth enable + write, depth_func ALWAYS (2), write mask 0xF.
    put32(img, base + 0x6C, 0x3CB)
    put32(img, base + 0x70, VIEW)
    put32(img, base + 0x74, VIEW)
    put64(img, base + 0x78, 0)


def build_image(path: str) -> None:
    img = bytearray(IMAGE_SIZE)
    vs = assembler.assemble_file(os.path.join(ROOT, "tests/programs/gfx_triangle_vs.s"))
    fs_src = """
    .text
    S2R R1, %ctaid.x
    S2R R2, %tid.x
    SHL R3, R1, 5
    IADD R3, R3, R2
    LDC R4, [0]
    MOV R5, 0
    LDG R6, [R4+0]
    SETP.LT P0, R3, R6
    SHL R7, R3, 6
    LDC R8, [8]
    MOV R9, 0
    IADD R8, R8, R7
    LDC R10, [16]
    @P0 STG [R8+24], R10
    EXIT
"""
    fs = assembler.assemble(fs_src, filename="<gfxvm_fs>")

    def put_text(addr: int, words: list[int]) -> None:
        for i, w in enumerate(words):
            put64(img, addr + 8 * i, w)

    put_text(VS_CODE, vs.text_words)
    put_text(FS_CODE, fs.text_words)
    # Attribute input records for the vertex shader (x, y, color, z floats).
    for i, (x, y, z) in enumerate(((-0.8, -0.8, 0.0),
                                   (0.8, -0.8, 0.0),
                                   (0.0, 0.8, 0.0))):
        struct.pack_into("<ffIf", img, ATTR_IN + 16 * i, x, y, 0xFF00FF00, z)

    # Per-context shader constants. The CU constant bank stays physical low
    # memory; graphics buffers are addressed by virtual VAs in translated
    # contexts and by physical addresses in the legacy context.
    for ctx in range(4):
        pa_base = PA_SETS[ctx]
        struct.pack_into("<6fII", img, VS_CONST[ctx], 0.5, -0.5, float(VIEW),
                         65536.0, 16777215.0, 1.0, ATTR_IN,
                         pa_base + OFF_VERT)
        count_pa = pa_base + OFF_COUNT
        frag_pa = pa_base + OFF_FRAG
        struct.pack_into("<5I", img, FS_CONST[ctx], count_pa, 0, frag_pa, 0,
                         0xFF00FF00)

    # Page tables for translated roots A/B/C and the raw legacy root D.
    table_roots = [
        (ROOT_A, L1_A, L0_A, PA_SETS[1]),
        (ROOT_B, L1_B, L0_B, PA_SETS[2]),
        (ROOT_C, L1_C, L0_C, PA_SETS[3]),
    ]
    for root, l1, l0, pa_base in table_roots:
        put64(img, root + 0, PTE_ID_1G)
        put64(img, root + 8, ((l1 >> 12) << 10) | PTE_V)
        put64(img, l1 + 0, ((l0 >> 12) << 10) | PTE_V)
        offsets = [OFF_RING, OFF_DESC, OFF_VERT, OFF_FRAG, OFF_COLOR,
                   OFF_DEPTH, OFF_COUNT, OFF_QUERY, OFF_RING2, OFF_COLOR_NEW]
        for idx, off in enumerate(offsets):
            put_leaf(img, l0, idx, pa_base + off, PTE_RWAD)
    # Raw legacy stage root D maps the same virtual offsets to raw pages.
    put64(img, ROOT_D + 0, PTE_ID_1G)
    put64(img, ROOT_D + 8, ((L1_D >> 12) << 10) | PTE_V)
    put64(img, L1_D + 0, ((L0_D >> 12) << 10) | PTE_V)
    raw_map = [RAW_IN, RAW_IDX, RAW_TRI, RAW_TV, RAW_PRIMCOUNT, RAW_FRAG,
               RAW_COUNT, RAW_COLOR, RAW_DEPTH, RAW_STENCIL]
    for idx, pa in enumerate(raw_map):
        put_leaf(img, L0_D, idx, pa, PTE_RWAD)

    # Descriptors, rings and output sentinels for contexts 0..3.
    for ctx in range(4):
        pa_base = PA_SETS[ctx]
        translated = ctx != 0
        put_draw_desc(img, pa_base + OFF_DESC, ctx, pa_base, translated)
        ring = pa_base + OFF_RING
        if ctx == 0:
            put_cmd(img, ring, 0x00, 9, 0, pa_base + OFF_QUERY)  # QUERY_BEGIN
            put_cmd(img, ring, 0x10, 2, 128, pa_base + OFF_DESC)
            put_cmd(img, ring, 0x20, 5, 0, 0x100)
        else:
            put_cmd(img, ring, 0x00, 9, 0, VA_QUERY)
            put_cmd(img, ring, 0x10, 2, 128, VA_DESC)
            put_cmd(img, ring, 0x20, 5, 0, 0x100 + ctx)
        ring2 = pa_base + OFF_RING2
        put_cmd(img, ring2, 0x00, 2, 128,
                VA_DESC if translated else pa_base + OFF_DESC)
        put_cmd(img, ring2, 0x10, 5, 0, 0x200 + ctx)
        # Sentinel colour/depth pages (including the remap target page);
        # zero query/count.
        for off in range(0, 64, 4):
            put32(img, pa_base + OFF_COLOR + off, 0xDEADBEEF)
            put32(img, pa_base + OFF_COLOR_NEW + off, 0xDEADBEEF)
            put32(img, pa_base + OFF_DEPTH + off, 0xA5FFFFFF)
        for off in range(0, 64, 4):
            put32(img, pa_base + OFF_QUERY + off, 0)
            put32(img, pa_base + OFF_COUNT + off, 0)

    # Raw legacy stage inputs and baseline/translated output sentinels.
    clips = [(-0.8, -0.8, 0.5, 1.0), (0.8, -0.8, 0.5, 1.0),
             (0.0, 0.8, 0.5, 1.0)]
    for i, (x, y, z, w) in enumerate(clips):
        struct.pack_into("<4fI", img, RAW_IN + 64 * i, x, y, z, w,
                         0x11223344 + i)
    for i, idx in enumerate((0, 1, 2)):
        put32(img, RAW_IDX + 4 * i, idx)
    for base, color, depth, stencil in (
            (RAW_B_FRAG, RAW_B_COLOR, RAW_B_DEPTH, RAW_B_STENCIL),
            (RAW_FRAG, RAW_COLOR, RAW_DEPTH, RAW_STENCIL)):
        for off in range(0, 64, 4):
            put32(img, color + off, 0xDEADBEEF)
            put32(img, depth + off, 0xA5FFFFFF)
        for off in range(16):
            img[stencil + off] = 0xEE
    with open(path, "wb") as f:
        f.write(img)


class CtxCfg:
    def __init__(self, ctx: int) -> None:
        self.ctx = ctx
        self.ring = 0
        self.tail = 0
        self.fence = 0
        self.root = 0
        self.asid = 0
        self.vmid = 0
        self.enable_pt = False


def config_ctx(sc: Script, c: CtxCfg) -> None:
    sc.w(CP_CTX_SEL, c.ctx)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_RESET, 1)
    sc.w(CP_CTX_BASE_LO, c.ring & 0xFFFFFFFF)
    sc.w(CP_CTX_BASE_HI, (c.ring >> 32) & 0xFF)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_FENCE_SEQ_LO, c.fence & 0xFFFFFFFF)
    sc.w(CP_CTX_FENCE_SEQ_HI, (c.fence >> 32) & 0xFFFFFFFF)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, 3)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_WATCHDOG, 0)
    sc.w(CP_CTX_PT_SATP_LO, (c.root >> 12) & 0xFFFFFFFF if c.enable_pt else 0)
    sc.w(CP_CTX_PT_SATP_HI,
         (make_satp(c.root, c.asid) >> 32) if c.enable_pt else 0)
    sc.w(CP_CTX_PT_VMID, c.vmid if c.enable_pt else 0)
    sc.w(CP_CTX_PT_ENABLE, 1 if c.enable_pt else 0)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.w(CP_CTX_TAIL, c.tail)


def select_disable_all(sc: Script) -> None:
    for ctx in range(4):
        sc.w(CP_CTX_SEL, ctx)
        sc.w(CP_CTX_ENABLE, 0)


def wait_ctx(sc: Script, ctx: int, head: int, fence: int,
             max_cycles: int = 4000000) -> None:
    sc.w(CP_CTX_SEL, ctx)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, head, max_cycles)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, fence, max_cycles)


def raw_a_line(in_base: int, tri_base: int, primcount: int, tv_base: int,
               frag_base: int, count_addr: int, idx_base: int) -> str:
    return (f"A 0x{in_base:x} 3 64 0x{tri_base:x} 0x{primcount:x} "
            f"0x{tv_base:x} 0 0 {VIEW_FIXED} {VIEW_FIXED} 0 65536 "
            f"0 0 1 2 0 0x{frag_base:x} 0x{count_addr:x} {VIEW} {VIEW} "
            f"0 0 {VIEW} {VIEW} 0 0 0 1 "
            f"P 0 1 1 0x{idx_base:x} 1 0 0 0\n")


def raw_o_line(frag_base: int, color_base: int, depth_base: int,
               count_addr: int, stencil_base: int) -> str:
    tok = [0] * 64
    tok[0] = frag_base
    tok[1] = color_base
    tok[2] = depth_base
    tok[3] = count_addr
    tok[4] = VIEW
    tok[5] = VIEW
    tok[6] = 1   # depth enable
    tok[7] = 1   # depth write
    tok[8] = 2   # depth LESS/LEQUAL/ALWAYS (2 = ALWAYS)
    tok[9] = 0   # blend none
    tok[10] = 0xF
    tok[11] = 0  # RGBA8
    tok[12] = 2  # D32 + separate stencil
    tok[13] = 1  # stencil enable
    tok[14] = 7  # stencil ALWAYS
    tok[15] = 0x5A
    tok[16] = 0xFF
    tok[17] = 0xFF
    tok[18] = 0  # sfail KEEP
    tok[19] = 0  # zfail KEEP
    tok[20] = 2  # zpass REPLACE
    tok[21] = stencil_base
    tok[22] = 0  # clear none
    tok[27] = 1  # samples
    tok[28] = 0xF
    tok[38] = 1  # colorCount
    return "O " + " ".join(f"0x{v:x}" if v >= 10 else str(v) for v in tok) + "\n"


def build_script(out_dir: str, paths: dict) -> Script:
    sc = Script()

    # ---------------- Stage 0: legacy physical context 0 ----------------
    c0 = CtxCfg(0)
    c0.ring = PA_SETS[0] + OFF_RING
    c0.tail = 0x30
    c0.fence = 0x100
    c0.enable_pt = False
    config_ctx(sc, c0)
    sc.w(CP_CTX_ENABLE, 1)
    wait_ctx(sc, 0, 0x30, 0x100)
    sc.read("c0_fault", CP_CTX_FAULT)
    sc.read("c0_cp_vm_req", CP_VM_REQUESTS)
    sc.read("c0_gfx_vm_req", GFX_VM_REQUESTS)
    pa0 = PA_SETS[0]
    sc.dump(pa0 + OFF_COLOR, 64, "phys_color.bin", paths)
    sc.dump(pa0 + OFF_DEPTH, 64, "phys_depth.bin", paths)
    sc.dump(pa0 + OFF_COUNT, 4, "phys_count.bin", paths)
    sc.dump(pa0 + OFF_QUERY, 8, "phys_query.bin", paths)
    sc.w(CP_CTX_ENABLE, 0)
    sc.read("c0_gfx_vm_req_after", GFX_VM_REQUESTS)
    sc.read("c0_cp_vm_req_after", CP_VM_REQUESTS)

    # ---------------- Stage 1: translated context 1 (root A) ----------------
    c1 = CtxCfg(1)
    c1.ring = VA_RING
    c1.tail = 0x30
    c1.fence = 0x101
    c1.root = ROOT_A
    c1.asid = 3
    c1.vmid = 0x11
    c1.enable_pt = True
    config_ctx(sc, c1)
    sc.w(CP_CTX_ENABLE, 1)
    wait_ctx(sc, 1, 0x30, 0x101)
    sc.read("c1_fault", CP_CTX_FAULT)
    sc.read("c1_cp_req", CP_VM_REQUESTS)
    sc.read("c1_cp_walk", CP_VM_WALKS)
    sc.read("c1_gfx_req", GFX_VM_REQUESTS)
    sc.read("c1_gfx_hit", GFX_VM_TLB_HITS)
    sc.read("c1_gfx_miss", GFX_VM_TLB_MISSES)
    sc.read("c1_gfx_walk", GFX_VM_WALKS)
    sc.read("c1_gfx_lines", GFX_VM_WALK_LINES)
    sc.read("c1_gfx_faults", GFX_VM_FAULTS)
    sc.dump(PA_SETS[1] + OFF_COLOR, 64, "c1_color.bin", paths)
    sc.dump(PA_SETS[1] + OFF_DEPTH, 64, "c1_depth.bin", paths)
    sc.dump(PA_SETS[1] + OFF_COUNT, 4, "c1_count.bin", paths)
    sc.dump(PA_SETS[1] + OFF_QUERY, 8, "c1_query.bin", paths)
    sc.dump(PA_SETS[1] + OFF_VERT, 128, "c1_vert.bin", paths)
    sc.dump(PA_SETS[1] + OFF_FRAG, 256, "c1_frag.bin", paths)
    sc.w(CP_CTX_ENABLE, 0)

    # ---------------- Stage 2: context 2 same ASID/root B --------------------
    c2 = CtxCfg(2)
    c2.ring = VA_RING
    c2.tail = 0x30
    c2.fence = 0x102
    c2.root = ROOT_B
    c2.asid = 3
    c2.vmid = 0x22
    c2.enable_pt = True
    config_ctx(sc, c2)
    sc.w(CP_CTX_ENABLE, 1)
    wait_ctx(sc, 2, 0x30, 0x102)
    sc.read("c2_fault", CP_CTX_FAULT)
    sc.read("c2_gfx_faults", GFX_VM_FAULTS)
    sc.read("c2_flush_asid", GFX_VM_FLUSH_ASID_COUNT)
    sc.read("c2_cp_flush_asid", CP_VM_FLUSH_ASID_COUNT)
    sc.dump(PA_SETS[2] + OFF_COLOR, 64, "c2_color.bin", paths)
    sc.dump(PA_SETS[2] + OFF_DEPTH, 64, "c2_depth.bin", paths)
    sc.dump(PA_SETS[2] + OFF_COUNT, 4, "c2_count.bin", paths)
    sc.dump(PA_SETS[2] + OFF_QUERY, 8, "c2_query.bin", paths)
    sc.w(CP_CTX_ENABLE, 0)

    # ---------------- Stage 3: context 3 root C, ASID 4 ----------------------
    c3 = CtxCfg(3)
    c3.ring = VA_RING
    c3.tail = 0x30
    c3.fence = 0x103
    c3.root = ROOT_C
    c3.asid = 4
    c3.vmid = 0x33
    c3.enable_pt = True
    config_ctx(sc, c3)
    sc.w(CP_CTX_ENABLE, 1)
    wait_ctx(sc, 3, 0x30, 0x103)
    sc.read("c3_fault", CP_CTX_FAULT)
    sc.dump(PA_SETS[3] + OFF_COLOR, 64, "c3_color.bin", paths)
    sc.dump(PA_SETS[3] + OFF_DEPTH, 64, "c3_depth.bin", paths)
    sc.dump(PA_SETS[3] + OFF_COUNT, 4, "c3_count.bin", paths)
    sc.dump(PA_SETS[3] + OFF_QUERY, 8, "c3_query.bin", paths)
    sc.w(CP_CTX_ENABLE, 0)
    # Re-dump context 1 output to prove context 2/3 did not alias it.
    sc.dump(PA_SETS[1] + OFF_COLOR, 64, "c1_color_after_iso.bin", paths)

    # ---------------- Stage 4: remap colour leaf + flush-by-ASID -------------
    # Reset the old colour page to a sentinel so a stale write through the old
    # mapping is visible.
    for off in range(0, 64, 4):
        sc.s(PA_SETS[1] + OFF_COLOR + off, 0xDEADBEEF)
    new_leaf = (((PA_SETS[1] + OFF_COLOR_NEW) >> 12) << 10) | PTE_RWAD
    sc.s(L0_A + 8 * 4, new_leaf)  # high 32 bits are already zero
    sc.w(CP_VM_FLUSH_ASID, 3)
    sc.read("remap_gfx_flush_asid", GFX_VM_FLUSH_ASID_COUNT)
    sc.read("remap_cp_flush_asid", CP_VM_FLUSH_ASID_COUNT)
    sc.read("remap_gfx_walks", GFX_VM_WALKS)
    c1.ring = VA_RING2
    c1.tail = 0x20
    c1.fence = 0x102
    config_ctx(sc, c1)
    sc.w(CP_CTX_ENABLE, 1)
    wait_ctx(sc, 1, 0x20, 0x102)
    sc.read("remap_fault", CP_CTX_FAULT)
    sc.read("remap_gfx_walks_after", GFX_VM_WALKS)
    sc.dump(PA_SETS[1] + OFF_COLOR, 64, "c1_color_old.bin", paths)
    sc.dump(PA_SETS[1] + OFF_COLOR_NEW, 64, "c1_color_new.bin", paths)
    sc.w(CP_CTX_ENABLE, 0)

    # ---------------- Stage 5: rasterizer read fault + clear/recovery --------
    # Clear context 2's colour physical page to a sentinel so any erroneous
    # write during the faulted draw is observable.
    for off in range(0, 64, 4):
        sc.s(PA_SETS[2] + OFF_COLOR + off, 0xDEADBEEF)
    # Invalidate context 2's vertex leaf (root B L0 index 2).
    sc.s(L0_B + 8 * 2, 0)
    sc.w(CP_VM_FLUSH_ASID, 3)
    sc.w(CP_CTX_SEL, 2)
    sc.w(GFX_VM_FAULT_CLEAR, 1)
    c2.ring = VA_RING2
    c2.tail = 0x20
    c2.fence = 0x202
    config_ctx(sc, c2)
    sc.read("vfault_before", GFX_VM_FAULTS)
    sc.w(CP_CTX_ENABLE, 1)
    sc.w(CP_CTX_SEL, 2)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x5C, 4000000)
    sc.read("vfault_code", CP_CTX_FAULT)
    sc.read("vfault_head", CP_CTX_HEAD)
    sc.read("vfault_gfx_info", GFX_VM_LAST_FAULT_CODE)
    sc.read("vfault_gfx_addr_lo", GFX_VM_LAST_FAULT_ADDR_LO)
    sc.read("vfault_gfx_addr_hi", GFX_VM_LAST_FAULT_ADDR_HI)
    sc.read("vfault_gfx_tags", GFX_VM_LAST_FAULT_TAGS)
    sc.read("vfault_gfx_count", GFX_VM_FAULTS)
    sc.dump(PA_SETS[2] + OFF_COLOR, 64, "c2_color_fault.bin", paths)
    # Clear the graphics sticky fault: valid clears, post-mortem retained.
    sc.w(GFX_VM_FAULT_CLEAR, 1)
    sc.read("vfault_cleared_info", GFX_VM_LAST_FAULT_CODE)
    sc.read("vfault_cleared_addr_lo", GFX_VM_LAST_FAULT_ADDR_LO)
    # Repair the vertex leaf, flush, clear CP fault and retry.
    old_vleaf = (((PA_SETS[2] + OFF_VERT) >> 12) << 10) | PTE_RWAD
    sc.s(L0_B + 8 * 2, old_vleaf)
    sc.w(CP_VM_FLUSH_ASID, 3)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    c2.fence = 0x203
    config_ctx(sc, c2)
    sc.w(CP_CTX_ENABLE, 1)
    wait_ctx(sc, 2, 0x20, 0x203)
    sc.read("vrec_fault", CP_CTX_FAULT)
    sc.read("vrec_gfx_info", GFX_VM_LAST_FAULT_CODE)
    sc.dump(PA_SETS[2] + OFF_COLOR, 64, "c2_color_recovered.bin", paths)
    sc.w(CP_CTX_ENABLE, 0)

    # ---------------- Stage 6: ROP write fault + recovery --------------------
    # Clear the colour physical page to a sentinel before the faulted ROP job.
    for off in range(0, 64, 4):
        sc.s(PA_SETS[2] + OFF_COLOR + off, 0xDEADBEEF)
    # Make context 2's colour leaf (root B L0 index 4) read-only. The ROP
    # colour read succeeds and fills the TLB; the following colour write then
    # faults with permission code 3 and write=1.
    sc.s(L0_B + 8 * 4, PTE_V | PTE_R | PTE_A)
    sc.w(CP_VM_FLUSH_ASID, 3)
    sc.w(CP_CTX_SEL, 2)
    sc.w(GFX_VM_FAULT_CLEAR, 1)
    c2.ring = VA_RING2
    c2.tail = 0x20
    c2.fence = 0x204
    config_ctx(sc, c2)
    sc.w(CP_CTX_ENABLE, 1)
    sc.w(CP_CTX_SEL, 2)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x5C, 4000000)
    sc.read("wfault_code", CP_CTX_FAULT)
    sc.read("wfault_head", CP_CTX_HEAD)
    sc.read("wfault_gfx_info", GFX_VM_LAST_FAULT_CODE)
    sc.read("wfault_gfx_addr_lo", GFX_VM_LAST_FAULT_ADDR_LO)
    sc.read("wfault_gfx_addr_hi", GFX_VM_LAST_FAULT_ADDR_HI)
    sc.read("wfault_gfx_tags", GFX_VM_LAST_FAULT_TAGS)
    sc.dump(PA_SETS[2] + OFF_COLOR, 64, "c2_color_wfault.bin", paths)
    sc.w(GFX_VM_FAULT_CLEAR, 1)
    old_cleaf = (((PA_SETS[2] + OFF_COLOR) >> 12) << 10) | PTE_RWAD
    sc.s(L0_B + 8 * 4, old_cleaf)
    sc.w(CP_VM_FLUSH_ASID, 3)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    c2.fence = 0x205
    config_ctx(sc, c2)
    sc.w(CP_CTX_ENABLE, 1)
    wait_ctx(sc, 2, 0x20, 0x205)
    sc.read("wrec_fault", CP_CTX_FAULT)
    sc.read("wrec_gfx_info", GFX_VM_LAST_FAULT_CODE)
    sc.dump(PA_SETS[2] + OFF_COLOR, 64, "c2_color_wrec.bin", paths)
    sc.w(CP_CTX_ENABLE, 0)

    # ---------------- Stage 7: raw legacy-host graphics translation ----------
    select_disable_all(sc)
    # Physical baseline for the raw indexed A + stencil/depth/colour O job.
    sc.read("raw_gfx_req_before", GFX_VM_REQUESTS)
    sc.read("raw_gfx_walks_before", GFX_VM_WALKS)
    sc.read("raw_gfx_lines_before", GFX_VM_WALK_LINES)
    sc.read("raw_gfx_faults_before", GFX_VM_FAULTS)
    sc.lines.append(raw_a_line(RAW_IN, RAW_B_TRI, RAW_B_PRIMCOUNT, RAW_B_TV,
                               RAW_B_FRAG, RAW_B_COUNT, RAW_IDX))
    sc.lines.append(raw_o_line(RAW_B_FRAG, RAW_B_COLOR, RAW_B_DEPTH,
                               RAW_B_COUNT, RAW_B_STENCIL))
    sc.read("raw_gfx_req_baseline", GFX_VM_REQUESTS)
    sc.read("raw_gfx_lines_baseline", GFX_VM_WALK_LINES)
    sc.read("raw_gfx_faults_baseline", GFX_VM_FAULTS)
    sc.dump(RAW_B_TRI, 128, "raw_b_tri.bin", paths)
    sc.dump(RAW_B_TV, 96, "raw_b_tv.bin", paths)
    sc.dump(RAW_B_PRIMCOUNT, 4, "raw_b_primcount.bin", paths)
    sc.dump(RAW_B_FRAG, 256, "raw_b_frag.bin", paths)
    sc.dump(RAW_B_COUNT, 4, "raw_b_count.bin", paths)
    sc.dump(RAW_B_COLOR, 64, "raw_b_color.bin", paths)
    sc.dump(RAW_B_DEPTH, 64, "raw_b_depth.bin", paths)
    sc.dump(RAW_B_STENCIL, 16, "raw_b_stencil.bin", paths)

    # Enable the global legacy graphics translation (root D, ASID 5, VMID 0x44).
    sc.w(SH_MMU_VMID, 0x44)
    sc.w(MMU_SATP_LO, (ROOT_D >> 12) & 0xFFFFFFFF)
    sc.w(MMU_SATP_HI, make_satp(ROOT_D, 5) >> 32)
    sc.w(MMU_ENABLE, 1)
    sc.w(MMU_FLUSH, 1)
    sc.lines.append(raw_a_line(VA_RAW_IN, VA_RAW_TRI, VA_RAW_PRIMCOUNT,
                               VA_RAW_TV, VA_RAW_FRAG, VA_RAW_COUNT, VA_RAW_IDX))
    sc.lines.append(raw_o_line(VA_RAW_FRAG, VA_RAW_COLOR, VA_RAW_DEPTH,
                               RAW_COUNT, VA_RAW_STENCIL))
    sc.read("raw_gfx_req_after", GFX_VM_REQUESTS)
    sc.read("raw_gfx_walk_lines", GFX_VM_WALK_LINES)
    sc.read("raw_gfx_faults", GFX_VM_FAULTS)
    sc.dump(RAW_TRI, 128, "raw_tri.bin", paths)
    sc.dump(RAW_TV, 96, "raw_tv.bin", paths)
    sc.dump(RAW_PRIMCOUNT, 4, "raw_primcount.bin", paths)
    sc.dump(RAW_FRAG, 256, "raw_frag.bin", paths)
    sc.dump(RAW_COUNT, 4, "raw_count.bin", paths)
    sc.dump(RAW_COLOR, 64, "raw_color.bin", paths)
    sc.dump(RAW_DEPTH, 64, "raw_depth.bin", paths)
    sc.dump(RAW_STENCIL, 16, "raw_stencil.bin", paths)
    sc.read("raw_gfx_walks_after", GFX_VM_WALKS)
    sc.w(MMU_ENABLE, 0)
    sc.lines.append("E")
    return sc


def u32(data: bytes, off: int) -> int:
    return int.from_bytes(data[off:off + 4], "little")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build", "obj_dir", "aurora_sim")))
    ap.add_argument("--max-cycles", type=int, default=6000000)
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        print(f"SKIP: simulator not available at {args.sim}")
        return 77
    out_dir = os.path.join(ROOT, "build", "gfxvm_sim")
    os.makedirs(out_dir, exist_ok=True)
    image = os.path.join(out_dir, "gfxvm.img")
    build_image(image)
    paths: dict = {"out_dir": out_dir}
    sc = build_script(out_dir, paths)
    script_path = os.path.join(out_dir, "gfxvm.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    cmd = [args.sim, "--image", image, "--script", script_path,
           "--max-cycles", str(args.max_cycles), "--quiet"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    names = [name for name, _addr in sc.reads]
    if len(vals) != len(names):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL expected {len(names)} RG reads, got {len(vals)}")
    regs = dict(zip(names, vals))

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    def readf(name: str) -> bytes:
        return open(paths[name], "rb").read()

    # Physical baseline regression.
    need(regs["c0_fault"] == 0, f"physical context 0 fault {regs['c0_fault']}")
    need(regs["c0_cp_vm_req"] == 0 and regs["c0_cp_vm_req_after"] == 0,
         "physical context 0 issued no CP-VM requests")
    need(regs["c0_gfx_vm_req"] == 0 and regs["c0_gfx_vm_req_after"] == 0,
         "physical context 0 issued no graphics translation requests")
    phys_color = readf("phys_color.bin")
    phys_depth = readf("phys_depth.bin")
    phys_count = u32(readf("phys_count.bin"), 0)
    phys_query = int.from_bytes(readf("phys_query.bin"), "little")
    sentinel_color = struct.pack("<I", 0xDEADBEEF)
    need(phys_count > 0 and
         any(phys_color[i:i + 4] != sentinel_color
             for i in range(0, len(phys_color), 4)),
         "physical triangle produced fragments and colour")
    need(phys_query == phys_count,
         f"physical query {phys_query} != fragment count {phys_count}")

    # Translated contexts 1/2/3 match physical outputs; isolation preserved.
    for ctx in (1, 2, 3):
        need(regs[f"c{ctx}_fault"] == 0, f"context {ctx} fault {regs[f'c{ctx}_fault']}")
        need(readf(f"c{ctx}_color.bin") == phys_color,
             f"context {ctx} translated colour differs from physical baseline")
        need(readf(f"c{ctx}_depth.bin") == phys_depth,
             f"context {ctx} translated depth differs from physical baseline")
        need(u32(readf(f"c{ctx}_count.bin"), 0) == phys_count,
             f"context {ctx} translated fragment count differs")
        need(int.from_bytes(readf(f"c{ctx}_query.bin"), "little") == phys_query,
             f"context {ctx} translated query differs")
    need(regs["c1_gfx_req"] > 0 and regs["c1_gfx_miss"] > 0 and
         regs["c1_gfx_walk"] > 0 and regs["c1_gfx_lines"] > 0,
         f"context 1 graphics translation counters {regs}")
    need(regs["c1_gfx_faults"] == 0 and regs["c2_gfx_faults"] == 0,
         "translated draws produced no faults")
    need(regs["c1_cp_req"] > 0 and regs["c1_cp_walk"] > 0,
         "translated context used CP-VM for ring/descriptor")
    need(readf("c1_color_after_iso.bin") == phys_color,
         "context 2/3 did not corrupt context 1 private colour page")
    need(regs["c2_flush_asid"] > 0 and regs["c2_cp_flush_asid"] > 0,
         f"same-ASID root switch issued flush-by-ASID "
         f"gfx={regs['c2_flush_asid']} cp={regs['c2_cp_flush_asid']}")

    # Remap + explicit flush-by-ASID.
    need(regs["remap_fault"] == 0, "remapped draw faulted")
    need(regs["remap_gfx_walks_after"] > regs["remap_gfx_walks"],
         "remap did not trigger a new graphics page walk after flush")
    need(readf("c1_color_new.bin") == phys_color,
         "remapped colour page did not receive the rendered output")
    need(readf("c1_color_old.bin") == struct.pack("<I", 0xDEADBEEF) * 16,
         "old colour physical page was disturbed after remap")

    # Rasterizer read fault evidence and clear/recovery.
    vinfo = regs["vfault_gfx_info"]
    need(regs["vfault_code"] == 0x5C and regs["vfault_head"] == 0,
         f"rasterizer fault code/head {regs['vfault_code']:#x}/{regs['vfault_head']:#x}")
    need((vinfo & 0xFF) == 2 and ((vinfo >> 8) & 1) == 1 and
         ((vinfo >> 9) & 1) == 0 and ((vinfo >> 10) & 3) == 0 and
         ((vinfo >> 12) & 0xFF) == 2,
         f"rasterizer fault info {vinfo:#x}")
    need(regs["vfault_gfx_addr_lo"] == VA_VERT and regs["vfault_gfx_addr_hi"] == 0,
         f"rasterizer fault addr {regs['vfault_gfx_addr_lo']:#x}")
    vtags = regs["vfault_gfx_tags"]
    need((vtags & 0x1FF) == 3 and ((vtags >> 9) & 0xFF) == 0x22 and
         ((vtags >> 17) & 0x1F) == 2 and ((vtags >> 22) & 3) == 0,
         f"rasterizer fault tags {vtags:#x}")
    need(regs["vfault_gfx_count"] > 0, "fault counter did not advance")
    need(readf("c2_color_fault.bin") == struct.pack("<I", 0xDEADBEEF) * 16,
         "rasterizer fault must not write colour")
    need((regs["vfault_cleared_info"] & 0x100) == 0 and
         (regs["vfault_cleared_info"] & 0xFF) == 2 and
         regs["vfault_cleared_addr_lo"] == VA_VERT,
         f"fault clear retained post-mortem fields {regs['vfault_cleared_info']:#x}")
    need(regs["vrec_fault"] == 0 and (regs["vrec_gfx_info"] & 0x100) == 0,
         f"vertex fault recovery fault/info {regs['vrec_fault']}/{regs['vrec_gfx_info']:#x}")
    need(readf("c2_color_recovered.bin") == phys_color,
         "recovered draw colour differs from baseline")

    # ROP write fault evidence and recovery.
    winfo = regs["wfault_gfx_info"]
    need(regs["wfault_code"] == 0x5C and regs["wfault_head"] == 0,
         f"ROP fault code/head {regs['wfault_code']:#x}/{regs['wfault_head']:#x}")
    need((winfo & 0xFF) == 3 and ((winfo >> 8) & 1) == 1 and
         ((winfo >> 9) & 1) == 1 and ((winfo >> 10) & 3) == 1 and
         ((winfo >> 12) & 0xFF) == 2,
         f"ROP fault info {winfo:#x}")
    need(regs["wfault_gfx_addr_lo"] == VA_COLOR and
         regs["wfault_gfx_addr_hi"] == 0,
         f"ROP fault addr {regs['wfault_gfx_addr_lo']:#x}")
    wtags = regs["wfault_gfx_tags"]
    need((wtags & 0x1FF) == 3 and ((wtags >> 9) & 0xFF) == 0x22 and
         ((wtags >> 17) & 0x1F) == 2 and ((wtags >> 22) & 3) == 1,
         f"ROP fault tags {wtags:#x}")
    need(readf("c2_color_wfault.bin") == struct.pack("<I", 0xDEADBEEF) * 16,
         "ROP write fault must not modify physical colour page")
    need(regs["wrec_fault"] == 0 and (regs["wrec_gfx_info"] & 0x100) == 0,
         "ROP fault recovery failed")
    need(readf("c2_color_wrec.bin") == phys_color,
         "ROP recovered colour differs from baseline")

    # Raw legacy graphics translation matches physical baseline byte-for-byte.
    need(regs["raw_gfx_req_baseline"] == regs["raw_gfx_req_before"] and
         regs["raw_gfx_lines_baseline"] == regs["raw_gfx_lines_before"] and
         regs["raw_gfx_faults_baseline"] == regs["raw_gfx_faults_before"],
         "physical raw graphics path counted translation requests")
    need(regs["raw_gfx_req_after"] > regs["raw_gfx_req_baseline"] and
         regs["raw_gfx_walk_lines"] > regs["raw_gfx_lines_before"] and
         regs["raw_gfx_walks_after"] > regs["raw_gfx_walks_before"] and
         regs["raw_gfx_faults"] == regs["raw_gfx_faults_before"],
         f"raw translated graphics counters {regs}")
    for b, t in (("raw_b_tri.bin", "raw_tri.bin"),
                 ("raw_b_tv.bin", "raw_tv.bin"),
                 ("raw_b_primcount.bin", "raw_primcount.bin"),
                 ("raw_b_frag.bin", "raw_frag.bin"),
                 ("raw_b_count.bin", "raw_count.bin"),
                 ("raw_b_color.bin", "raw_color.bin"),
                 ("raw_b_depth.bin", "raw_depth.bin"),
                 ("raw_b_stencil.bin", "raw_stencil.bin")):
        need(readf(b) == readf(t),
             f"raw translated {t} differs from physical baseline {b}")
    stencil = readf("raw_stencil.bin")
    need(any(b == 0x5A for b in stencil),
         "raw translated stencil writes did not reach translated stencil page")

    print("PASS gfxvm_sim: physical baseline, 3-context translated DRAWs, "
          "same-VA isolation, remap+flush, vertex/ROP faults+clear/recovery, "
          "raw indexed assembler/raster/ROP color+depth+stencil translation")
    print(f"  phys_frags={phys_count} query={phys_query} "
          f"c1_gfx_req={regs['c1_gfx_req']} c1_gfx_walk={regs['c1_gfx_walk']} "
          f"c1_gfx_lines={regs['c1_gfx_lines']} "
          f"vfault_info={vinfo:#x} wfault_info={winfo:#x} "
          f"raw_gfx_req={regs['raw_gfx_req_after']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
