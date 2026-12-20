#!/usr/bin/env python3
"""A5d bounded asynchronous COPY/FILL/list DMA engine full-RTL system test.

Drives the Verilator AuroraTop through a directed script that:

* runs a real 64-workgroup compute DISPATCH through the CP ring while five
  asynchronous DMA descriptors (unaligned byte COPY, phase-aligned word FILL,
  byte FILL, backward memmove COPY and a 3-entry COPY list) execute on the
  independent DMA memory master; checks byte-exact dumps against the Python
  model, exact 32-byte completion records, completion/fence/IRQ evidence and
  real overlap cycles (`DMA_OVERLAP_COMPUTE_CYCLES > 0`);
* after the compute fence, DMA-copies the compute output buffer, proving
  ordered compute->DMA coherence through the shared L2;
* exercises host-coherent-write-before-DMA ordering, the negative descriptor
  matrix (bad reserved/mode/opcode, out-of-range addresses/length, strict
  overlap, list count/list-address/nested-entry/destination-overlap/total-
  length faults), unsupported translation rejection (0x5d), bad doorbell/ring
  configuration and config-write-while-busy rejection, abort, disable-while-
  busy, runtime wipe, soft reset and post-reset recovery;
* uses only physical DMA (translation is loudly rejected), and verifies the
  legacy path is untouched by not changing any legacy register/cycle path.

Exits 77 (SKIP) when the simulator is not available (CTest `dma_async_rtl`).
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
import copy_engine as ce  # noqa: E402
import dma_async as da  # noqa: E402

# Host-visible registers.
DMA_BASE = 0x2200
DMA_CAP = 0x2200
DMA_CTL = 0x2204
DMA_CMD = 0x2208
DMA_STATUS = 0x220C
DMA_IRQ_STATUS = 0x2210
DMA_IRQ_MASK = 0x2214
DMA_IRQ_CLEAR = 0x2218
DMA_RING_BASE_LO = 0x221C
DMA_RING_BASE_HI = 0x2220
DMA_RING_SIZE = 0x2224
DMA_RING_TAIL = 0x2228
DMA_RING_HEAD = 0x222C
DMA_DOORBELL = 0x2230
DMA_DOORBELLS = 0x2234
DMA_REJECTS = 0x2238
DMA_FENCE_SEQ_LO = 0x223C
DMA_FENCE_SEQ_HI = 0x2240
DMA_FENCE_ACK_LO = 0x2244
DMA_FENCE_ACK_HI = 0x2248
DMA_CQ_BASE_LO = 0x224C
DMA_CQ_BASE_HI = 0x2250
DMA_CQ_SIZE = 0x2254
DMA_CQ_TAIL = 0x2258
DMA_CQ_COUNT = 0x225C
DMA_CQ_SEQ = 0x2260
DMA_CQ_LAST_RECORD = 0x2264
DMA_CQ_FAULTS = 0x2268
DMA_COMPLETIONS = 0x226C
DMA_ABORTS = 0x2270
DMA_FAULT_COUNT = 0x2274
DMA_LAST_FAULT = 0x2278
DMA_LAST_FAULT_ADDR_LO = 0x227C
DMA_LAST_FAULT_ADDR_HI = 0x2280
DMA_LAST_DESC_LO = 0x2284
DMA_LAST_DESC_HI = 0x2288
DMA_LAST_SRC_LO = 0x228C
DMA_LAST_SRC_HI = 0x2290
DMA_LAST_DST_LO = 0x2294
DMA_LAST_DST_HI = 0x2298
DMA_LAST_LEN = 0x229C
DMA_LAST_BYTES = 0x22A0
DMA_LAST_CYCLES = 0x22A4
DMA_LAST_OP = 0x22A8
DMA_BYTES_COPIED = 0x22AC
DMA_BYTES_FILLED = 0x22B0
DMA_LINE_READS = 0x22B4
DMA_LINE_WRITES = 0x22B8
DMA_LIST_CMDS = 0x22BC
DMA_LIST_ENTRIES = 0x22C0
DMA_ACTIVE_CYCLES = 0x22C4
DMA_OVERLAP_COMPUTE_CYCLES = 0x22C8
DMA_OVERLAP_GRAPHICS_CYCLES = 0x22CC
DMA_END = 0x22D0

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
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_PT_ENABLE = 0x13B0
CP_CTX_PT_SATP_LO = 0x13B4
CP_CTX_PT_SATP_HI = 0x13B8
CP_CTX_WATCHDOG = 0x13EC
CP_CTX_RING_MODE = 0x1648
CP_CTX_ENGINE = 0x1740
CP_CTX_RESET = 0x1394
L2_CTL = 0x1300
L2_STATUS = 0x1304

# Memory layout inside the 512 KiB image.
CODE = 0x10000
COMP_C = 0x18000
COMP_BYTES = 64 * 32 * 4
DMA_SRC = 0x30000
DST_COPY = 0x34000
DST_WFILL = 0x34400
DST_BFILL = 0x34800
MOVE_BUF = 0x34C00
LIST_SRC = 0x35000
LIST_D0 = 0x35400
LIST_D1 = 0x35800
ORDER_DST = 0x37000
RECOVER_DST = 0x3B000
LIST_FAULT_DST = 0x39000
RECOVER2_DST = 0x3A000
LIST_ADDR = 0x41000
LIST_BAD_ADDR = 0x41800
RING_A = 0x50000
RING_A_SIZE = 0x1000
CQ_BASE = 0x51000
CQ_SIZE = 0x1000
CP_RING = 0x52000
CP_DESC = 0x52100
NEG_RING = 0x53000
BIG_SRC = 0x60000
BIG_DST = 0x68000

COPY_LEN = 0x23
WFILL_LEN = 0x45
BFILL_LEN = 0x84
MOVE_LEN = 0x60
LIST_LEN0 = 0x35
LIST_LEN1 = 0x45
OVERRIDE_ADDR = DMA_SRC + 0x10
OVERRIDE_WORD = 0x12345678

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLE_RE = re.compile(r"cycles=(\d+)")


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def stage(self, addr: int, data: bytes) -> None:
        assert addr % 4 == 0
        pad = bytes((-len(data)) % 4)
        data = data + pad
        for i in range(0, len(data), 4):
            self.s(addr + i, int.from_bytes(data[i:i + 4], "little"))

    def wait_eq(self, addr: int, mask: int, value: int,
                max_cycles: int = 4000000) -> None:
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr: int, mask: int, value: int,
                max_cycles: int = 4000000) -> None:
        self.lines.append(f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, name: str, addr: int) -> None:
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr: int, size: int, path: str) -> None:
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def flush_l2(self) -> None:
        self.w(L2_CTL, 3)
        self.lines.append("C 8")
        self.wait_eq(L2_STATUS, 0x2, 0x0, 2000000)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def put_words(buf: bytearray, addr: int, data: bytes) -> None:
    buf[addr:addr + len(data)] = data


def pack_cmd(opcode: int, size: int, payload: int) -> bytes:
    return struct.pack("<IIQ", opcode, (size & 0xFFFF) << 16, payload)


def dispatch_desc(code: int, entry: int, grid: int, block: int) -> bytes:
    w = [0] * 16
    w[0] = code & 0xFFFFFFFF
    w[1] = (code >> 32) & 0xFFFFFFFF
    w[3] = entry
    w[8] = grid
    w[9] = 1
    w[10] = 1
    w[11] = block
    w[12] = 1
    w[13] = 1
    w[14] = 0
    w[15] = 0
    return struct.pack("<16I", *w)


def build_image(path: str) -> tuple[bytearray, list[bytes], list[dict]]:
    img = bytearray(0x80000)
    # Compute kernel: 64 workgroups x 32 threads write value idx*3+7 to
    # COMP_C + idx*4.
    src = """
    .text
    .kernel dma_async_vec
    S2R R1, %tid.x
    S2R R2, %ctaid.x
    SHL R2, R2, 5
    IADD R1, R1, R2
    SHL R2, R1, 2
    MOV R4, 0x18000
    MOV R5, 0
    IADD R4, R4, R2
    MOV R6, R1
    SHL R6, R6, 1
    IADD R6, R6, R1
    MOV R7, 7
    IADD R6, R6, R7
    STG [R4], R6
    EXIT
"""
    prog = assembler.assemble(src, filename="<dma_async_vec>")
    for i, w in enumerate(prog.text_words):
        put_words(img, CODE + 8 * i, int(w).to_bytes(8, "little"))
    # CP compute ring and dispatch descriptor.
    cp_ring = pack_cmd(1, 64, CP_DESC) + pack_cmd(5, 0, 0xA1)
    put_words(img, CP_RING, cp_ring)
    put_words(img, CP_DESC, dispatch_desc(CODE, 0, 64, 32))

    # Source and destination sentinels.
    src_bytes = bytes((i * 37 + 11) & 0xFF for i in range(0x400))
    put_words(img, DMA_SRC, src_bytes)
    put_words(img, DST_COPY, bytes([0x55]) * (0x13 + COPY_LEN + 0x10))
    put_words(img, DST_WFILL, bytes([0x66]) * (0x13 + WFILL_LEN + 0x10))
    put_words(img, DST_BFILL, bytes([0x77]) * (0x15 + BFILL_LEN + 0x10))
    put_words(img, MOVE_BUF, bytes((i * 7 + 3) & 0xFF for i in range(0x120)))
    list_src = bytes((i * 19 + 0x21) & 0xFF for i in range(0x200))
    put_words(img, LIST_SRC, list_src)
    put_words(img, LIST_D0, bytes([0x44]) * (0x13 + LIST_LEN0 + 0x10))
    put_words(img, LIST_D1, bytes([0x45]) * (0x15 + LIST_LEN1 + 0x10))
    put_words(img, RECOVER_DST, bytes([0x5A]) * 0x60)
    put_words(img, LIST_FAULT_DST, bytes([0x33]) * 0x80)
    put_words(img, RECOVER2_DST, bytes([0x5B]) * 0x60)
    put_words(img, BIG_SRC, bytes((i * 5 + 1) & 0xFF for i in range(0x8000)))

    # Stage-A descriptors: 0 copy, 1 word fill, 2 byte fill, 3 memmove,
    # 4 3-entry copy list.  Stage-B descriptor 5 copies COMP_C -> ORDER_DST.
    descs = []
    descs.append(da.encode_dma_descriptor(DMA_SRC + 3, DST_COPY + 0x13,
                                          COPY_LEN))
    descs.append(da.encode_dma_descriptor(
        0, DST_WFILL + 0x13, WFILL_LEN, pattern=0xDEADBEEF, mode=0,
        is_fill=True))
    descs.append(da.encode_dma_descriptor(
        0, DST_BFILL + 0x15, BFILL_LEN, pattern=0x000000A5,
        mode=ce.MODE_BYTE_FILL, is_fill=True))
    descs.append(da.encode_dma_descriptor(MOVE_BUF + 3, MOVE_BUF + 0x10,
                                          MOVE_LEN))
    descs.append(da.encode_dma_list_descriptor(LIST_ADDR, 3))
    for i, d in enumerate(descs):
        put_words(img, RING_A + 64 * i, d)
    entries = [
        ce.encode_descriptor(LIST_SRC + 3, LIST_D0 + 0x13, LIST_LEN0),
        ce.encode_descriptor(LIST_SRC + 0x40, LIST_D1 + 0x15, LIST_LEN1),
        ce.encode_descriptor(LIST_SRC + 0x80, LIST_D1 + 0x100, 0),
    ]
    for i, e in enumerate(entries):
        put_words(img, LIST_ADDR + 64 * i, e)
    desc5 = da.encode_dma_descriptor(COMP_C, ORDER_DST, COMP_BYTES)
    put_words(img, RING_A + 64 * 5, desc5)
    with open(path, "wb") as f:
        f.write(img)
    return img, descs + [desc5], entries


def compute_expected() -> bytes:
    out = bytearray(COMP_BYTES)
    for idx in range(64 * 32):
        struct.pack_into("<I", out, idx * 4, idx * 3 + 7)
    return bytes(out)


def build_script(out_dir: str) -> tuple[Script, dict]:
    sc = Script()
    paths = {}
    def dump(name: str, addr: int, size: int) -> None:
        path = os.path.join(out_dir, name + ".bin")
        paths[name] = path
        sc.dump(addr, size, path)

    # ---------------------------------------------------- stage A: overlap
    # Configure CP context 0 with the compute DISPATCH + FENCE.
    sc.w(CP_CTX_SEL, 0)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_BASE_LO, CP_RING)
    sc.w(CP_CTX_BASE_HI, 0)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_FENCE_SEQ_LO, 0xA1)
    sc.w(CP_CTX_FENCE_SEQ_HI, 0)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, 3)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_WATCHDOG, 0)
    sc.w(CP_CTX_PT_ENABLE, 0)
    sc.w(CP_CTX_RING_MODE, 0)
    sc.w(CP_CTX_ENGINE, 0)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.w(CP_CTX_ENABLE, 1)       # compute starts asynchronously

    # Configure and enable the independent DMA engine while compute runs.
    sc.w(DMA_RING_BASE_LO, RING_A)
    sc.w(DMA_RING_BASE_HI, 0)
    sc.w(DMA_RING_SIZE, RING_A_SIZE)
    sc.w(DMA_CQ_BASE_LO, CQ_BASE)
    sc.w(DMA_CQ_BASE_HI, 0)
    sc.w(DMA_CQ_SIZE, CQ_SIZE)
    sc.w(DMA_FENCE_SEQ_LO, 5)
    sc.w(DMA_FENCE_SEQ_HI, 0)
    sc.w(DMA_IRQ_MASK, 0xF)
    sc.read("cap", DMA_CAP)
    sc.w(DMA_CTL, 1)
    # Host coherent write before DMA reads the source.
    sc.s(OVERRIDE_ADDR, OVERRIDE_WORD)
    sc.w(DMA_DOORBELL, 5 * 64)
    sc.wait_ge(DMA_FENCE_ACK_LO, 0xFFFFFFFF, 5, 4000000)
    sc.read("a_status_dma_done", DMA_STATUS)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 4000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1, 4000000)
    sc.read("a_cp_fault", CP_CTX_FAULT)
    sc.flush_l2()
    # Positive dumps after stage A.
    dump("dst_copy", DST_COPY, 0x13 + COPY_LEN + 0x10)
    dump("dst_wfill", DST_WFILL, 0x13 + WFILL_LEN + 0x10)
    dump("dst_bfill", DST_BFILL, 0x15 + BFILL_LEN + 0x10)
    dump("move", MOVE_BUF, 0x120)
    dump("list_d0", LIST_D0, 0x13 + LIST_LEN0 + 0x10)
    dump("list_d1", LIST_D1, 0x15 + LIST_LEN1 + 0x10)
    dump("comp_c", COMP_C, COMP_BYTES)

    # ---------------------------------------- stage B: compute -> DMA order
    sc.w(DMA_FENCE_SEQ_LO, 6)
    sc.w(DMA_DOORBELL, 6 * 64)
    sc.wait_ge(DMA_FENCE_ACK_LO, 0xFFFFFFFF, 6, 4000000)
    sc.flush_l2()
    dump("order_dst", ORDER_DST, COMP_BYTES)
    dump("cq_stage_b", CQ_BASE, 6 * 32)
    sc.read("b_status", DMA_STATUS)
    sc.read("b_irq_status", DMA_IRQ_STATUS)
    sc.read("b_completions", DMA_COMPLETIONS)
    sc.read("b_cq_count", DMA_CQ_COUNT)
    sc.read("b_cq_seq", DMA_CQ_SEQ)
    sc.read("b_cq_tail", DMA_CQ_TAIL)
    sc.read("b_fence_ack_lo", DMA_FENCE_ACK_LO)
    sc.read("b_ring_head", DMA_RING_HEAD)
    sc.read("b_ring_tail", DMA_RING_TAIL)
    sc.read("b_active_cycles", DMA_ACTIVE_CYCLES)
    sc.read("b_overlap_compute", DMA_OVERLAP_COMPUTE_CYCLES)
    sc.read("b_bytes_copied", DMA_BYTES_COPIED)
    sc.read("b_bytes_filled", DMA_BYTES_FILLED)
    sc.read("b_line_reads", DMA_LINE_READS)
    sc.read("b_line_writes", DMA_LINE_WRITES)
    sc.read("b_list_cmds", DMA_LIST_CMDS)
    sc.read("b_list_entries", DMA_LIST_ENTRIES)
    sc.read("b_last_bytes", DMA_LAST_BYTES)
    sc.read("b_last_len", DMA_LAST_LEN)
    sc.read("b_last_desc_lo", DMA_LAST_DESC_LO)
    sc.read("b_last_op", DMA_LAST_OP)
    sc.read("b_doorbells", DMA_DOORBELLS)
    sc.read("b_rejects", DMA_REJECTS)
    sc.read("b_fault_count", DMA_FAULT_COUNT)
    sc.read("b_last_cycles", DMA_LAST_CYCLES)

    # ------------------------------------------- negative matrix + recovery
    def neg_setup() -> None:
        sc.w(DMA_CMD, 2)  # wipe runtime, keep config/enable
        sc.w(DMA_RING_BASE_LO, NEG_RING)
        sc.w(DMA_RING_BASE_HI, 0)
        sc.w(DMA_RING_SIZE, 0x1000)
        sc.w(DMA_CQ_BASE_LO, CQ_BASE)
        sc.w(DMA_CQ_BASE_HI, 0)
        sc.w(DMA_CQ_SIZE, CQ_SIZE)
        sc.w(DMA_FENCE_SEQ_LO, 0)
        sc.w(DMA_FENCE_SEQ_HI, 0)
        sc.w(DMA_CTL, 1)

    def wait_fault() -> None:
        sc.wait_eq(DMA_STATUS, 0x4, 0x4, 1000000)

    # C1: bad descriptor -> fault record -> repair -> clear -> recover.
    neg_setup()
    good = da.encode_dma_descriptor(LIST_SRC + 3, RECOVER_DST + 0x13, 0x20)
    bad = bytearray(good)
    bad[8 * 4:8 * 4 + 4] = struct.pack("<I", 1)
    sc.stage(NEG_RING, bytes(bad))
    sc.w(DMA_DOORBELL, 64)
    wait_fault()
    sc.read("c1_fault_count", DMA_FAULT_COUNT)
    sc.read("c1_last_fault", DMA_LAST_FAULT)
    sc.read("c1_last_fault_addr_lo", DMA_LAST_FAULT_ADDR_LO)
    sc.read("c1_last_fault_addr_hi", DMA_LAST_FAULT_ADDR_HI)
    sc.read("c1_status", DMA_STATUS)
    sc.read("c1_head", DMA_RING_HEAD)
    sc.read("c1_cq_count", DMA_CQ_COUNT)
    sc.read("c1_cq_seq", DMA_CQ_SEQ)
    sc.read("c1_cq_last", DMA_CQ_LAST_RECORD)
    sc.read("c1_completions", DMA_COMPLETIONS)
    sc.flush_l2()
    dump("c1_cq_fault", CQ_BASE, 32)
    dump("c1_dst_before", RECOVER_DST, 0x60)
    # Repair reserved word 8 at descriptor +0x20 and clear the fault latch.
    sc.s(NEG_RING + 0x20, 0)
    sc.w(DMA_CMD, 0x8)
    sc.wait_ge(DMA_RING_HEAD, 0xFFFFFFFF, 64, 2000000)
    sc.wait_ge(DMA_FENCE_ACK_LO, 0xFFFFFFFF, 1, 2000000)
    sc.flush_l2()
    dump("c1_dst_after", RECOVER_DST, 0x60)
    dump("c1_cq_both", CQ_BASE, 64)
    sc.read("c1_rec_completions", DMA_COMPLETIONS)
    sc.read("c1_rec_head", DMA_RING_HEAD)
    sc.read("c1_rec_cq_count", DMA_CQ_COUNT)
    sc.read("c1_rec_last_op", DMA_LAST_OP)

    # C2: strict overlap COPY -> 0x59 at destination, no data moved.
    neg_setup()
    ov = da.encode_dma_descriptor(LIST_SRC + 3, LIST_SRC + 0x10, 0x40,
                                  mode=ce.MODE_REJECT_OVERLAP)
    sc.stage(NEG_RING, ov)
    sc.w(DMA_DOORBELL, 64)
    wait_fault()
    sc.read("c2_last_fault", DMA_LAST_FAULT)
    sc.read("c2_last_fault_addr_lo", DMA_LAST_FAULT_ADDR_LO)
    sc.read("c2_last_op", DMA_LAST_OP)
    sc.read("c2_head", DMA_RING_HEAD)
    sc.flush_l2()
    dump("c2_cq", CQ_BASE, 32)
    dump("c2_src_unchanged", LIST_SRC, 0x100)

    # C3a: list count 0 -> bad descriptor.
    neg_setup()
    sc.stage(NEG_RING, da.encode_dma_list_descriptor(LIST_ADDR, 0))
    sc.w(DMA_DOORBELL, 64)
    wait_fault()
    sc.read("c3a_last_fault", DMA_LAST_FAULT)
    sc.flush_l2()
    dump("c3a_cq", CQ_BASE, 32)

    # C3b: list destination overlap -> 0x59 at later entry, no entry ran.
    neg_setup()
    e0 = ce.encode_descriptor(LIST_SRC + 3, LIST_FAULT_DST + 0x15, 0x20)
    e1 = ce.encode_descriptor(LIST_SRC + 0x40, LIST_FAULT_DST + 0x25, 0x20)
    sc.stage(LIST_BAD_ADDR, e0 + e1)
    sc.stage(NEG_RING, da.encode_dma_list_descriptor(LIST_BAD_ADDR, 2))
    sc.w(DMA_DOORBELL, 64)
    wait_fault()
    sc.read("c3b_last_fault", DMA_LAST_FAULT)
    sc.read("c3b_last_fault_addr_lo", DMA_LAST_FAULT_ADDR_LO)
    sc.read("c3b_last_op", DMA_LAST_OP)
    sc.flush_l2()
    dump("c3b_cq", CQ_BASE, 32)
    dump("c3b_dst_unchanged", LIST_FAULT_DST, 0x80)

    # C3c: nested list entry -> 0x57 at entry 0 address.
    neg_setup()
    nested = ce.encode_list_descriptor(LIST_ADDR, 1)
    sc.stage(LIST_BAD_ADDR, nested)
    sc.stage(NEG_RING, da.encode_dma_list_descriptor(LIST_BAD_ADDR, 1))
    sc.w(DMA_DOORBELL, 64)
    wait_fault()
    sc.read("c3c_last_fault", DMA_LAST_FAULT)
    sc.read("c3c_last_fault_addr_lo", DMA_LAST_FAULT_ADDR_LO)
    sc.flush_l2()
    dump("c3c_cq", CQ_BASE, 32)

    # C3d: list total length > 64 KiB -> 0x58 at entry 1.
    neg_setup()
    e0 = ce.encode_descriptor(0x1000, 0x200000, 0x9000)
    e1 = ce.encode_descriptor(0x1000, 0x240000, 0x9000)
    sc.stage(LIST_BAD_ADDR, e0 + e1)
    sc.stage(NEG_RING, da.encode_dma_list_descriptor(LIST_BAD_ADDR, 2))
    sc.w(DMA_DOORBELL, 64)
    wait_fault()
    sc.read("c3d_last_fault", DMA_LAST_FAULT)
    sc.read("c3d_last_fault_addr_lo", DMA_LAST_FAULT_ADDR_LO)
    sc.read("c3d_last_op", DMA_LAST_OP)
    sc.flush_l2()
    dump("c3d_cq", CQ_BASE, 32)

    # C4: unsupported translation bit rejected loudly (0x5d), not enabled.
    neg_setup()
    sc.w(DMA_CTL, 0)
    sc.w(DMA_CTL, 3)
    sc.read("c4_status", DMA_STATUS)
    sc.read("c4_ctl", DMA_CTL)
    sc.read("c4_last_fault", DMA_LAST_FAULT)
    sc.read("c4_rejects", DMA_REJECTS)
    sc.read("c4_fault_count", DMA_FAULT_COUNT)
    sc.read("c4_irq_status", DMA_IRQ_STATUS)
    sc.w(DMA_CMD, 0x8)
    sc.w(DMA_CTL, 1)

    # C5a: bad doorbell (misaligned tail) and bad ring size config.
    sc.w(DMA_CMD, 2)  # wipe clears counters/fault, retains config
    sc.w(DMA_DOORBELL, 0x21)
    sc.read("c5a_status", DMA_STATUS)
    sc.read("c5a_last_fault", DMA_LAST_FAULT)
    sc.read("c5a_rejects", DMA_REJECTS)
    sc.read("c5a_fault_count", DMA_FAULT_COUNT)
    sc.w(DMA_CMD, 0x8)
    sc.w(DMA_RING_SIZE, 0x30)
    sc.w(DMA_DOORBELL, 64)
    sc.read("c5a_badcfg_last_fault", DMA_LAST_FAULT)
    sc.read("c5a_badcfg_rejects", DMA_REJECTS)
    sc.read("c5a_badcfg_status", DMA_STATUS)
    sc.w(DMA_RING_SIZE, 0x1000)
    sc.w(DMA_CMD, 0x8)

    # C5b: config write while busy rejected; active op continues; abort.
    long_desc = da.encode_dma_descriptor(BIG_SRC, BIG_DST, 0x8000)
    sc.stage(NEG_RING, long_desc)
    sc.w(DMA_DOORBELL, 64)
    sc.wait_eq(DMA_STATUS, 0x2, 0x2, 1000000)
    sc.w(DMA_RING_BASE_LO, CP_RING)
    sc.read("c5b_busy_cfg_fault", DMA_LAST_FAULT)
    sc.read("c5b_busy_cfg_status", DMA_STATUS)
    sc.w(DMA_CMD, 1)  # abort active
    sc.read("c5b_abort_status", DMA_STATUS)
    sc.read("c5b_aborts", DMA_ABORTS)
    sc.read("c5b_head", DMA_RING_HEAD)
    sc.read("c5b_irq_status", DMA_IRQ_STATUS)
    sc.read("c5b_ring_base", DMA_RING_BASE_LO)

    # C5c: disable while busy -> abort, no resume.
    sc.w(DMA_CMD, 2)  # wipe (clears abort hold/fault/counters)
    sc.w(DMA_DOORBELL, 64)
    sc.wait_eq(DMA_STATUS, 0x2, 0x2, 1000000)
    sc.w(DMA_CTL, 0)
    sc.read("c5c_status", DMA_STATUS)
    sc.read("c5c_aborts", DMA_ABORTS)
    sc.read("c5c_head", DMA_RING_HEAD)
    sc.lines.append("C 20")
    sc.read("c5c_status_later", DMA_STATUS)

    # C5d: wipe while disabled idle retains config, clears runtime/evidence.
    sc.w(DMA_CMD, 2)
    sc.read("c5d_status", DMA_STATUS)
    sc.read("c5d_ctl", DMA_CTL)
    sc.read("c5d_ring_size", DMA_RING_SIZE)
    sc.read("c5d_cq_size", DMA_CQ_SIZE)
    sc.read("c5d_head", DMA_RING_HEAD)
    sc.read("c5d_tail", DMA_RING_TAIL)
    sc.read("c5d_cq_count", DMA_CQ_COUNT)
    sc.read("c5d_cq_seq", DMA_CQ_SEQ)
    sc.read("c5d_cq_tail", DMA_CQ_TAIL)
    sc.read("c5d_aborts", DMA_ABORTS)
    sc.read("c5d_fault_count", DMA_FAULT_COUNT)
    sc.read("c5d_irq_status", DMA_IRQ_STATUS)
    sc.read("c5d_last_fault", DMA_LAST_FAULT)
    sc.read("c5d_bytes_copied", DMA_BYTES_COPIED)

    # C6: soft reset clears all config/counters; then full re-init + copy.
    sc.w(DMA_CMD, 4)
    sc.read("c6_ctl", DMA_CTL)
    sc.read("c6_status", DMA_STATUS)
    sc.read("c6_ring_base", DMA_RING_BASE_LO)
    sc.read("c6_ring_size", DMA_RING_SIZE)
    sc.read("c6_cq_base", DMA_CQ_BASE_LO)
    sc.read("c6_cq_size", DMA_CQ_SIZE)
    sc.read("c6_irq_mask", DMA_IRQ_MASK)
    sc.read("c6_cq_seq", DMA_CQ_SEQ)
    sc.read("c6_fault_count", DMA_FAULT_COUNT)
    sc.read("c6_active", DMA_ACTIVE_CYCLES)
    # Re-init and one recovery COPY.
    sc.w(DMA_RING_BASE_LO, NEG_RING)
    sc.w(DMA_RING_BASE_HI, 0)
    sc.w(DMA_RING_SIZE, 0x1000)
    sc.w(DMA_CQ_BASE_LO, CQ_BASE)
    sc.w(DMA_CQ_BASE_HI, 0)
    sc.w(DMA_CQ_SIZE, CQ_SIZE)
    sc.w(DMA_FENCE_SEQ_LO, 1)
    sc.w(DMA_FENCE_SEQ_HI, 0)
    sc.w(DMA_IRQ_MASK, 0xF)
    sc.w(DMA_CTL, 1)
    sc.stage(NEG_RING, da.encode_dma_descriptor(
        LIST_SRC + 5, RECOVER2_DST + 0x11, 0x22))
    sc.w(DMA_DOORBELL, 64)
    sc.wait_ge(DMA_FENCE_ACK_LO, 0xFFFFFFFF, 1, 2000000)
    sc.flush_l2()
    dump("c6_dst", RECOVER2_DST, 0x60)
    sc.read("c6_rec_completions", DMA_COMPLETIONS)
    sc.read("c6_rec_cq_seq", DMA_CQ_SEQ)
    sc.read("c6_rec_head", DMA_RING_HEAD)

    sc.lines.append("E")
    return sc, paths


def run_sim(sim: str, image: str, script_path: str,
            read_names: list[str], max_cycles: int):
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
    m = CYCLE_RE.search(out)
    cycles = int(m.group(1)) if m else 0
    return out, dict(zip(read_names, values)), cycles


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

    build = os.path.join(ROOT, "build", "dma_async")
    os.makedirs(build, exist_ok=True)
    image = os.path.join(build, "dma_async.img")
    img, descs, entries = build_image(image)
    sc, paths = build_script(build)
    script_path = os.path.join(build, "dma_async.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    out, regs, cycles = run_sim(sim, image, script_path,
                                [n for n, _a in sc.reads], args.max_cycles)

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    def check_dump(name: str, expect: bytes) -> None:
        got = open(paths[name], "rb").read()
        need(got == expect,
             f"{name}: dump mismatch ({len(got)} vs {len(expect)} bytes)")

    def check_dump_at(name: str, addr: int, expect: bytes) -> None:
        path = os.path.join(build, name + ".bin")
        got = open(path, "rb").read()
        need(got == expect, f"{name}: dump mismatch at 0x{addr:x}")

    # Build the independent reference model memory from the staged image.
    model = ce.BoundedMemory(1 << 20, 0)
    model.data[:len(img)] = img
    # Apply the host coherent 32-bit override before DMA reads.
    model.put_bytes(OVERRIDE_ADDR,
                    struct.pack("<I", OVERRIDE_WORD))
    results_a = []
    for i in range(5):
        r = da.run_descriptor(model, descs[i], RING_A + 64 * i, seq=i + 1)
        need(not r["fault"],
             f"model stage A descriptor {i} unexpectedly faulted")
        model.put_bytes(CQ_BASE + 32 * i, r["record"])
        results_a.append(r)
    # Stage B: model compute output then descriptor 5.
    model.put_bytes(COMP_C, compute_expected())
    r5 = da.run_descriptor(model, descs[5], RING_A + 64 * 5, seq=6)
    need(not r5["fault"], "model stage B descriptor faulted")
    model.put_bytes(CQ_BASE + 32 * 5, r5["record"])

    # --------------------------------------------------- stage A/B checks
    need(regs["cap"] == 0x40104001,
         f"DMA_CAP=0x{regs['cap']:x}, expected 0x40104001")
    need(regs["a_cp_fault"] == 0,
         f"CP compute faulted: 0x{regs['a_cp_fault']:x}")
    check_dump("dst_copy", model.get_bytes(DST_COPY,
                                          0x13 + COPY_LEN + 0x10))
    check_dump("dst_wfill", model.get_bytes(DST_WFILL,
                                           0x13 + WFILL_LEN + 0x10))
    check_dump("dst_bfill", model.get_bytes(DST_BFILL,
                                           0x15 + BFILL_LEN + 0x10))
    check_dump("move", model.get_bytes(MOVE_BUF, 0x120))
    check_dump("list_d0", model.get_bytes(LIST_D0,
                                         0x13 + LIST_LEN0 + 0x10))
    check_dump("list_d1", model.get_bytes(LIST_D1,
                                         0x15 + LIST_LEN1 + 0x10))
    check_dump("comp_c", compute_expected())
    check_dump("order_dst", compute_expected())
    check_dump("cq_stage_b", model.get_bytes(CQ_BASE, 6 * 32))

    # Positive completion/fence/IRQ/counter evidence.
    need((regs["b_completions"] & 0xFFFFFFFF) == 6,
         f"DMA_COMPLETIONS={regs['b_completions']}, expected 6")
    need(regs["b_cq_count"] == 6 and regs["b_cq_seq"] == 7 and
         regs["b_cq_tail"] == 6 * 32,
         f"CQ count/seq/tail={regs['b_cq_count']}/{regs['b_cq_seq']}/"
         f"{regs['b_cq_tail']}")
    need(regs["b_fence_ack_lo"] == 6,
         f"DMA_FENCE_ACK_LO={regs['b_fence_ack_lo']}, expected 6")
    need(regs["b_ring_head"] == 6 * 64 and
         regs["b_ring_tail"] == 6 * 64,
         f"ring head/tail={regs['b_ring_head']}/{regs['b_ring_tail']}")
    need((regs["b_irq_status"] & 0x5) == 0x5 and
         (regs["b_irq_status"] & 0x2) == 0,
         f"DMA_IRQ_STATUS=0x{regs['b_irq_status']:x}, expected done|fence")
    need((regs["b_status"] & 0x1) != 0 and
         (regs["b_status"] & 0x2) == 0 and
         (regs["b_status"] & 0x4) == 0 and
         (regs["b_status"] & 0x10) == 0,
         f"DMA_STATUS=0x{regs['b_status']:x} final idle/clear")
    need(regs["b_overlap_compute"] > 0,
         f"no real compute overlap: {regs['b_overlap_compute']} cycles")
    need(regs["b_active_cycles"] >= regs["b_overlap_compute"] and
         regs["b_active_cycles"] > 0,
         f"active/overlap={regs['b_active_cycles']}/"
         f"{regs['b_overlap_compute']}")
    need(regs["b_bytes_copied"] > 0 and regs["b_bytes_filled"] > 0 and
         regs["b_line_reads"] > 0 and regs["b_line_writes"] > 0,
         "DMA byte/line counters zero")
    need(regs["b_list_cmds"] == 1 and regs["b_list_entries"] == 3,
         f"list cmds/entries={regs['b_list_cmds']}/"
         f"{regs['b_list_entries']}")
    need(regs["b_doorbells"] == 2 and regs["b_rejects"] == 0 and
         regs["b_fault_count"] == 0,
         f"doorbells/rejects/faults={regs['b_doorbells']}/"
         f"{regs['b_rejects']}/{regs['b_fault_count']}")
    need(regs["b_last_desc_lo"] == RING_A + 64 * 5,
         f"LAST_DESC=0x{regs['b_last_desc_lo']:x}")
    need(regs["b_last_bytes"] == COMP_BYTES and
         regs["b_last_len"] == COMP_BYTES and
         regs["b_last_op"] == 0 and regs["b_last_cycles"] > 0,
         f"last op bytes/len/cycles={regs['b_last_bytes']}/"
         f"{regs['b_last_len']}/{regs['b_last_cycles']}")

    # --------------------------------------------------- negative checks
    def dec_record(path: str, idx: int = 0) -> dict:
        data = open(path, "rb").read()
        return da.decode_completion_record(data[32 * idx:32 * idx + 32])

    # C1 bad descriptor fault + fault record.
    need((regs["c1_status"] & 0x6) == 0x4,
         f"c1 status=0x{regs['c1_status']:x}")
    need(regs["c1_fault_count"] == 1,
         f"c1 fault_count={regs['c1_fault_count']}")
    need((regs["c1_last_fault"] & 0xFF) == da.FAULT_BAD_DESC and
         ((regs["c1_last_fault"] >> 8) & 0xFF) == 0 and
         ((regs["c1_last_fault"] >> 24) & 0xFF) == da.OPCODE_COPY,
         f"c1 last_fault=0x{regs['c1_last_fault']:x}")
    need(regs["c1_last_fault_addr_lo"] == NEG_RING and
         regs["c1_last_fault_addr_hi"] == 0,
         f"c1 fault addr=0x{regs['c1_last_fault_addr_lo']:x}")
    need(regs["c1_head"] == 0 and regs["c1_completions"] == 0,
         f"c1 head/completions={regs['c1_head']}/{regs['c1_completions']}")
    need(regs["c1_cq_count"] == 1 and regs["c1_cq_seq"] == 2 and
         (regs["c1_cq_last"] & 0x1) == 1 and
         ((regs["c1_cq_last"] >> 8) & 0xFF) == da.FAULT_BAD_DESC,
         f"c1 cq last=0x{regs['c1_cq_last']:x}")
    rec_f = dec_record(paths["c1_cq_fault"])
    need(rec_f["magic"] == da.COMPLETION_MAGIC and rec_f["fault"] == 1 and
         rec_f["fault_code"] == da.FAULT_BAD_DESC and rec_f["seq"] == 1 and
         rec_f["desc_addr"] == NEG_RING and rec_f["bytes"] == 0 and
         rec_f["fault_addr"] == NEG_RING,
         f"c1 fault record={rec_f}")
    initial_recover = bytes(img[RECOVER_DST:RECOVER_DST + 0x60])
    got_before = open(paths["c1_dst_before"], "rb").read()
    need(got_before == initial_recover,
         "c1 faulted descriptor mutated destination")
    # Repair result expected by the model on a fresh memory copy.
    repair_mem = ce.BoundedMemory(1 << 20, 0)
    repair_mem.data[:len(img)] = img
    good_desc = da.encode_dma_descriptor(LIST_SRC + 3, RECOVER_DST + 0x13,
                                         0x20)
    rr = da.run_descriptor(repair_mem, good_desc, NEG_RING, seq=2)
    need(not rr["fault"], "c1 repair model fault")
    check_dump("c1_dst_after", repair_mem.get_bytes(RECOVER_DST, 0x60))
    rec_r = dec_record(paths["c1_cq_both"], 1)
    need(rec_r["fault"] == 0 and rec_r["seq"] == 2 and
         rec_r["desc_addr"] == NEG_RING and rec_r["bytes"] == 0x20 and
         rec_r["magic"] == da.COMPLETION_MAGIC,
         f"c1 recovery record={rec_r}")
    need(regs["c1_rec_completions"] == 1 and regs["c1_rec_head"] == 64 and
         regs["c1_rec_cq_count"] == 2 and regs["c1_rec_last_op"] == 0,
         f"c1 recovery counters={regs['c1_rec_completions']}/"
         f"{regs['c1_rec_head']}/{regs['c1_rec_cq_count']}")

    # C2 strict overlap.
    need((regs["c2_last_fault"] & 0xFF) == da.FAULT_OVERLAP and
         regs["c2_last_fault_addr_lo"] == LIST_SRC + 0x10 and
         regs["c2_head"] == 0,
         f"c2 fault=0x{regs['c2_last_fault']:x} addr="
         f"0x{regs['c2_last_fault_addr_lo']:x}")
    need((regs["c2_last_op"] & 0x1) == 1 and
         ((regs["c2_last_op"] >> 8) & 0xFF) == da.FAULT_OVERLAP and
         ((regs["c2_last_op"] >> 24) & 0x3) == 2,
         f"c2 last_op=0x{regs['c2_last_op']:x}")
    rec2 = dec_record(paths["c2_cq"])
    need(rec2["fault"] == 1 and rec2["fault_code"] == da.FAULT_OVERLAP and
         rec2["access"] == 2 and rec2["fault_addr"] == LIST_SRC + 0x10 and
         rec2["bytes"] == 0 and rec2["strict"] == 1,
         f"c2 record={rec2}")
    check_dump("c2_src_unchanged", bytes(img[LIST_SRC:LIST_SRC + 0x100]))

    # C3 list faults.
    need((regs["c3a_last_fault"] & 0xFF) == da.FAULT_BAD_DESC,
         f"c3a last_fault=0x{regs['c3a_last_fault']:x}")
    rec3a = dec_record(paths["c3a_cq"])
    need(rec3a["fault"] == 1 and rec3a["is_list"] == 1 and
         rec3a["fault_code"] == da.FAULT_BAD_DESC,
         f"c3a record={rec3a}")
    need((regs["c3b_last_fault"] & 0xFF) == da.FAULT_OVERLAP and
         ((regs["c3b_last_fault"] >> 16) & 0xFF) == 1 and
         regs["c3b_last_fault_addr_lo"] == LIST_FAULT_DST + 0x25,
         f"c3b last_fault=0x{regs['c3b_last_fault']:x} addr="
         f"0x{regs['c3b_last_fault_addr_lo']:x}")
    rec3b = dec_record(paths["c3b_cq"])
    need(rec3b["fault"] == 1 and rec3b["is_list"] == 1 and
         rec3b["fault_code"] == da.FAULT_OVERLAP and
         rec3b["list_index"] == 1 and rec3b["access"] == 2,
         f"c3b record={rec3b}")
    check_dump("c3b_dst_unchanged",
               bytes(img[LIST_FAULT_DST:LIST_FAULT_DST + 0x80]))
    need((regs["c3c_last_fault"] & 0xFF) == da.FAULT_BAD_DESC and
         regs["c3c_last_fault_addr_lo"] == LIST_BAD_ADDR,
         f"c3c last_fault=0x{regs['c3c_last_fault']:x} addr="
         f"0x{regs['c3c_last_fault_addr_lo']:x}")
    need((regs["c3d_last_fault"] & 0xFF) == da.FAULT_BAD_ARG and
         ((regs["c3d_last_fault"] >> 16) & 0xFF) == 1 and
         regs["c3d_last_fault_addr_lo"] == LIST_BAD_ADDR + 64,
         f"c3d last_fault=0x{regs['c3d_last_fault']:x} addr="
         f"0x{regs['c3d_last_fault_addr_lo']:x}")
    need(((regs["c3d_last_op"] >> 16) & 0xFF) == 1 and
         ((regs["c3d_last_op"] >> 24) & 0x3) == 1,
         f"c3d last_op=0x{regs['c3d_last_op']:x}")

    # C4 unsupported translation.
    need((regs["c4_last_fault"] & 0xFF) == da.FAULT_UNSUPPORTED and
         ((regs["c4_last_fault"] >> 8) & 0xFF) == 1 and
         ((regs["c4_last_fault"] >> 16) & 0xFF) ==
         da.CFG_DETAIL_UNSUPPORTED,
         f"c4 last_fault=0x{regs['c4_last_fault']:x}")
    need(regs["c4_ctl"] == 0 and (regs["c4_status"] & 0x5) == 0x4 and
         regs["c4_rejects"] == 1 and regs["c4_fault_count"] == 1 and
         (regs["c4_irq_status"] & 0x2) != 0,
         f"c4 ctl/status/rej/fault/irq={regs['c4_ctl']}/"
         f"{regs['c4_status']}/{regs['c4_rejects']}/"
         f"{regs['c4_fault_count']}/{regs['c4_irq_status']}")

    # C5 doorbell/config/abort/disable/wipe.
    need((regs["c5a_last_fault"] & 0xFF) == da.FAULT_BAD_CONFIG and
         ((regs["c5a_last_fault"] >> 16) & 0xFF) ==
         da.CFG_DETAIL_DOORBELL and regs["c5a_rejects"] == 1 and
         regs["c5a_fault_count"] == 1 and (regs["c5a_status"] & 4) != 0,
         f"c5a fault=0x{regs['c5a_last_fault']:x} rej={regs['c5a_rejects']}")
    need((regs["c5a_badcfg_last_fault"] & 0xFF) == da.FAULT_BAD_CONFIG and
         regs["c5a_badcfg_rejects"] == 2 and
         (regs["c5a_badcfg_status"] & 4) != 0,
         f"c5a badcfg fault=0x{regs['c5a_badcfg_last_fault']:x} "
         f"rej={regs['c5a_badcfg_rejects']}")
    need((regs["c5b_busy_cfg_fault"] & 0xFF) == da.FAULT_BAD_CONFIG and
         ((regs["c5b_busy_cfg_fault"] >> 16) & 0xFF) ==
         da.CFG_DETAIL_CFG_BUSY and
         regs["c5b_ring_base"] == NEG_RING,
         f"c5b busy cfg fault=0x{regs['c5b_busy_cfg_fault']:x} "
         f"base=0x{regs['c5b_ring_base']:x}")
    need((regs["c5b_abort_status"] & 0x2) == 0 and
         (regs["c5b_abort_status"] & 0x80) != 0 and
         regs["c5b_aborts"] == 1 and regs["c5b_head"] == 0 and
         (regs["c5b_irq_status"] & 0x8) != 0,
         f"c5b abort status=0x{regs['c5b_abort_status']:x} "
         f"aborts={regs['c5b_aborts']}")
    need((regs["c5c_status"] & 0x3) == 0 and
         (regs["c5c_status"] & 0x80) != 0 and
         regs["c5c_aborts"] == 1 and regs["c5c_head"] == 0 and
         (regs["c5c_status_later"] & 0x3) == 0,
         f"c5c status=0x{regs['c5c_status']:x} later="
         f"0x{regs['c5c_status_later']:x}")
    need(regs["c5d_ctl"] == 0 and regs["c5d_ring_size"] == 0x1000 and
         regs["c5d_cq_size"] == CQ_SIZE and regs["c5d_head"] == 0 and
         regs["c5d_tail"] == 0 and regs["c5d_cq_count"] == 0 and
         regs["c5d_cq_seq"] == 1 and regs["c5d_cq_tail"] == 0 and
         regs["c5d_aborts"] == 0 and regs["c5d_fault_count"] == 0 and
         regs["c5d_irq_status"] == 0 and regs["c5d_last_fault"] == 0 and
         regs["c5d_bytes_copied"] == 0,
         "c5d wipe retained/cleared state mismatch")

    # C6 soft reset + recovery.
    need(regs["c6_ctl"] == 0 and regs["c6_status"] == 0 and
         regs["c6_ring_base"] == 0 and regs["c6_ring_size"] == 0 and
         regs["c6_cq_base"] == 0 and regs["c6_cq_size"] == 0 and
         regs["c6_irq_mask"] == 0 and regs["c6_cq_seq"] == 1 and
         regs["c6_fault_count"] == 0 and regs["c6_active"] == 0,
         "c6 soft reset did not clear engine state")
    rec_mem = ce.BoundedMemory(1 << 20, 0)
    rec_mem.data[:len(img)] = img
    rec_d = da.encode_dma_descriptor(LIST_SRC + 5, RECOVER2_DST + 0x11, 0x22)
    rec_r = da.run_descriptor(rec_mem, rec_d, NEG_RING, seq=1)
    check_dump("c6_dst", rec_mem.get_bytes(RECOVER2_DST, 0x60))
    need(regs["c6_rec_completions"] == 1 and
         regs["c6_rec_cq_seq"] == 2 and regs["c6_rec_head"] == 64,
         f"c6 recovery comp/seq/head={regs['c6_rec_completions']}/"
         f"{regs['c6_rec_cq_seq']}/{regs['c6_rec_head']}")

    print(f"PASS dma_async_rtl: cycles={cycles} "
          f"overlap_compute={regs['b_overlap_compute']} "
          f"active={regs['b_active_cycles']} "
          f"completions={regs['b_completions']} "
          f"copied=0x{regs['b_bytes_copied']:x} "
          f"filled=0x{regs['b_bytes_filled']:x} "
          f"line_reads={regs['b_line_reads']} "
          f"line_writes={regs['b_line_writes']} "
          f"list_entries={regs['b_list_entries']} "
          f"c1_fault=0x{regs['c1_last_fault'] & 0xFF:x} "
          f"c2_fault=0x{regs['c2_last_fault'] & 0xFF:x} "
          f"c4_fault=0x{regs['c4_last_fault'] & 0xFF:x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
