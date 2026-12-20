#!/usr/bin/env python3
"""A5d.3 two-queue bounded asynchronous COPY/FILL/list DMA full-RTL test.

Drives the real Verilator AuroraTop through two independent DMA queue
windows:

* queue 0 keeps the legacy ``DMA_*`` window (0x2200..0x22cf) unchanged;
* queue 1 uses the compact ``DMAQ_*`` window (0x27e0..0x283f) with
  independent ring/CQ geometry, fences, IRQ status/mask/clear, fault latch
  and completion records.

The directed script proves:

* real 64-workgroup compute overlap while both queues are enabled, with
  fair round-robin descriptor ordering proven by data-dependent copies
  q0 -> q1 -> q0 -> q1, byte-exact data, exact completion records in
  independent CQ rings, independent fences/IRQs, and isolated evidence;
* queue-1 fault isolation (reserved-word bad descriptor): queue 0 keeps
  running and completes, queue 1 latches fault/error record without
  advancing its head, then repair + clear-fault recovery works;
* queue-0 fault isolation (strict overlap): queue 1 continues and completes
  with its own untouched fault/IRQ/counter state;
* queue-1 loud negative/control matrix (unsupported translation, reserved
  CTL/CMD bits, bad doorbell/ring size, config write while busy, abort,
  wipe, soft reset and post-reset recovery);
* queue-1 FILL/list/memmove semantics (unaligned COPY, overlapping
  backward memmove, phase-aligned word FILL, byte FILL and a 3-entry
  scatter-gather COPY list) byte-exact against the independent Python model.

Exits 77 (SKIP) when the simulator is not available (CTest `dma_mq_rtl`).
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
import dma_queues as dq  # noqa: E402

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

DMAQ_BASE = 0x27E0
DMAQ_CAP = 0x27E0
DMAQ_CTL = 0x27E4
DMAQ_CMD = 0x27E8
DMAQ_STATUS = 0x27EC
DMAQ_IRQ_STATUS = 0x27F0
DMAQ_IRQ_MASK = 0x27F4
DMAQ_IRQ_CLEAR = 0x27F8
DMAQ_RING_BASE_LO = 0x27FC
DMAQ_RING_BASE_HI = 0x2800
DMAQ_RING_SIZE = 0x2804
DMAQ_RING_TAIL = 0x2808
DMAQ_RING_HEAD = 0x280C
DMAQ_DOORBELL = 0x2810
DMAQ_DOORBELLS = 0x2814
DMAQ_REJECTS = 0x2818
DMAQ_FENCE_SEQ_LO = 0x281C
DMAQ_FENCE_SEQ_HI = 0x2820
DMAQ_FENCE_ACK_LO = 0x2824
DMAQ_FENCE_ACK_HI = 0x2828
DMAQ_CQ_BASE_LO = 0x282C
DMAQ_CQ_BASE_HI = 0x2830
DMAQ_CQ_SIZE = 0x2834
DMAQ_CQ_TAIL = 0x2838
DMAQ_LAST_FAULT = 0x283C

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
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_PT_ENABLE = 0x13B0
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
SRC = 0x20000
CHAIN_SRC = 0x20400
Q0_RING = 0x21000
Q1_RING = 0x22000
Q0_CQ = 0x23000
Q1_CQ = 0x24000
A_BUF = 0x25000
B_BUF = 0x25100
C_BUF = 0x25200
D_BUF = 0x25300
MOVE_BUF = 0x25400
WFILL_DST = 0x25700
BFILL_DST = 0x25800
LIST_ADDR = 0x25900
LIST_DST0 = 0x25C00
LIST_DST1 = 0x25D00
CP_RING = 0x27000
CP_DESC = 0x27100
NEG_Q0_RING = 0x28000
NEG_Q1_RING = 0x29000
NEG_Q0_CQ = 0x2A000
NEG_Q1_CQ = 0x2B000
RECOV_DST0 = 0x2C000
FAULT_DST = 0x2C200
BIG_SRC = 0x30000
BIG_DST0 = 0x38000
BIG_DST1 = 0x40000
RING_SIZE = 0x1000
CQ_SIZE = 0x1000
CHAIN_LEN = 0x100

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
        assert addr % 4 == 0 and len(data) % 4 == 0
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
    return struct.pack("<16I", *w)


def build_image(path: str) -> bytearray:
    img = bytearray(0x80000)
    src = """
    .text
    .kernel dma_mq_vec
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
    prog = assembler.assemble(src, filename="<dma_mq_vec>")
    for i, w in enumerate(prog.text_words):
        put_words(img, CODE + 8 * i, int(w).to_bytes(8, "little"))
    cp_ring = pack_cmd(1, 64, CP_DESC) + pack_cmd(5, 0, 0xA1)
    put_words(img, CP_RING, cp_ring)
    put_words(img, CP_DESC, dispatch_desc(CODE, 0, 64, 32))

    # Stable source data and distinct sentinels for every destination.
    put_words(img, SRC, bytes((i * 29 + 13) & 0xFF for i in range(0x400)))
    put_words(img, CHAIN_SRC,
              bytes((i * 17 + 0x40) & 0xFF for i in range(CHAIN_LEN)))
    for base, val in ((A_BUF, 0xA1), (B_BUF, 0xB2), (C_BUF, 0xC3),
                      (D_BUF, 0xD4), (RECOV_DST0, 0x6E),
                      (FAULT_DST, 0x5F)):
        put_words(img, base, bytes([val]) * 0x100)
    put_words(img, MOVE_BUF, bytes([0x2C]) * 0x200)
    put_words(img, WFILL_DST, bytes([0x3D]) * 0x100)
    put_words(img, BFILL_DST, bytes([0x4E]) * 0x100)
    put_words(img, LIST_DST0, bytes([0x5F]) * 0x100)
    put_words(img, LIST_DST1, bytes([0x6A]) * 0x100)
    put_words(img, BIG_SRC, bytes((i * 5 + 1) & 0xFF for i in range(0x8000)))
    put_words(img, BIG_DST0, bytes([0x7B]) * 0x100)
    put_words(img, BIG_DST1, bytes([0x8C]) * 0x100)

    # Stage 1: data-dependent round-robin chain q0 -> q1 -> q0 -> q1.
    put_words(img, Q0_RING,
              da.encode_dma_descriptor(CHAIN_SRC, B_BUF, CHAIN_LEN) +
              da.encode_dma_descriptor(C_BUF, A_BUF, CHAIN_LEN))
    put_words(img, Q1_RING,
              da.encode_dma_descriptor(B_BUF, C_BUF, CHAIN_LEN) +
              da.encode_dma_descriptor(A_BUF, D_BUF, CHAIN_LEN))

    # Stage 2: q0 good x2, q1 reserved-word bad descriptor.
    put_words(img, NEG_Q0_RING,
              da.encode_dma_descriptor(SRC + 0x100, RECOV_DST0, 0x20) +
              da.encode_dma_descriptor(SRC + 0x140, RECOV_DST0 + 0x20, 0x20))
    bad = bytearray(da.encode_dma_descriptor(SRC + 0x180, FAULT_DST + 7,
                                             0x18))
    bad[8 * 4:8 * 4 + 4] = struct.pack("<I", 1)
    put_words(img, NEG_Q1_RING, bytes(bad))

    # Stage 3 initial descriptors are written by stage 5/3 script overlays.
    # Stage 5 list entries.
    entries = [
        ce.encode_descriptor(SRC + 0x10, LIST_DST0 + 0x13, 0x25),
        ce.encode_descriptor(SRC + 0x80, LIST_DST1 + 0x15, 0x31),
        ce.encode_descriptor(SRC + 0x100, LIST_DST1 + 0x100, 0),
    ]
    for i, e in enumerate(entries):
        put_words(img, LIST_ADDR + 64 * i, e)
    with open(path, "wb") as f:
        f.write(img)
    return img


def compute_expected() -> bytes:
    out = bytearray(COMP_BYTES)
    for idx in range(64 * 32):
        struct.pack_into("<I", out, idx * 4, idx * 3 + 7)
    return bytes(out)


def build_script(out_dir: str, img: bytearray):
    sc = Script()
    paths: dict[str, str] = {}
    exp = {"regs": {}, "dumps": {}}
    model_mem = ce.BoundedMemory(1 << 20, 0)
    model_mem.data[:len(img)] = img
    q0, q1 = dq.QueueState(0), dq.QueueState(1)
    model = dq.DualDmaModel(model_mem)
    model.queues = [q0, q1]

    def dump(name: str, addr: int, size: int) -> None:
        path = os.path.join(out_dir, name + ".bin")
        paths[name] = path
        sc.dump(addr, size, path)
        exp["dumps"][name] = model_mem.get_bytes(addr, size)

    def stage_mem(addr: int, data: bytes) -> None:
        sc.stage(addr, data)
        model_mem.put_bytes(addr, data)

    def prog_q0(ring: int, cq: int, fence: int, irq_mask: int = 0xF,
                enable: bool = True) -> None:
        sc.w(DMA_RING_BASE_LO, ring)
        sc.w(DMA_RING_BASE_HI, 0)
        sc.w(DMA_RING_SIZE, RING_SIZE)
        sc.w(DMA_CQ_BASE_LO, cq)
        sc.w(DMA_CQ_BASE_HI, 0)
        sc.w(DMA_CQ_SIZE, CQ_SIZE)
        sc.w(DMA_FENCE_SEQ_LO, fence)
        sc.w(DMA_FENCE_SEQ_HI, 0)
        sc.w(DMA_IRQ_MASK, irq_mask)
        sc.w(DMA_CTL, 1 if enable else 0)
        q0.ring_base = ring
        q0.ring_size = RING_SIZE
        q0.cq_base = cq
        q0.cq_size = CQ_SIZE
        q0.fence_seq = fence
        q0.irq_mask = irq_mask
        q0.enable = enable

    def prog_q1(ring: int, cq: int, fence: int, irq_mask: int = 0xF,
                enable: bool = True) -> None:
        sc.w(DMAQ_RING_BASE_LO, ring)
        sc.w(DMAQ_RING_BASE_HI, 0)
        sc.w(DMAQ_RING_SIZE, RING_SIZE)
        sc.w(DMAQ_CQ_BASE_LO, cq)
        sc.w(DMAQ_CQ_BASE_HI, 0)
        sc.w(DMAQ_CQ_SIZE, CQ_SIZE)
        sc.w(DMAQ_FENCE_SEQ_LO, fence)
        sc.w(DMAQ_FENCE_SEQ_HI, 0)
        sc.w(DMAQ_IRQ_MASK, irq_mask)
        sc.w(DMAQ_CTL, 1 if enable else 0)
        q1.ring_base = ring
        q1.ring_size = RING_SIZE
        q1.cq_base = cq
        q1.cq_size = CQ_SIZE
        q1.fence_seq = fence
        q1.irq_mask = irq_mask
        q1.enable = enable

    def doorbell_q0(tail: int) -> None:
        sc.w(DMA_DOORBELL, tail)
        assert q0.doorbell(tail)

    def doorbell_q1(tail: int) -> None:
        sc.w(DMAQ_DOORBELL, tail)
        assert q1.doorbell(tail)

    def snap_q0(prefix: str) -> None:
        fields = [
            ("status", DMA_STATUS, q0.status_word()),
            ("irq_status", DMA_IRQ_STATUS, q0.irq_status),
            ("irq_mask", DMA_IRQ_MASK, q0.irq_mask),
            ("completions", DMA_COMPLETIONS, q0.completions),
            ("aborts", DMA_ABORTS, q0.aborts),
            ("fault_count", DMA_FAULT_COUNT, q0.fault_count),
            ("rejects", DMA_REJECTS, q0.rejects),
            ("doorbells", DMA_DOORBELLS, q0.doorbells),
            ("last_fault", DMA_LAST_FAULT, q0.last_fault),
            ("last_fault_addr_lo", DMA_LAST_FAULT_ADDR_LO,
             q0.last_fault_addr & 0xFFFFFFFF),
            ("last_fault_addr_hi", DMA_LAST_FAULT_ADDR_HI,
             (q0.last_fault_addr >> 32) & 0xFFFFFFFF),
            ("head", DMA_RING_HEAD, q0.ring_head),
            ("tail", DMA_RING_TAIL, q0.ring_tail),
            ("fence_seq_lo", DMA_FENCE_SEQ_LO, q0.fence_seq & 0xFFFFFFFF),
            ("fence_ack_lo", DMA_FENCE_ACK_LO, q0.completed_seq),
            ("cq_tail", DMA_CQ_TAIL, q0.cq_tail),
            ("cq_count", DMA_CQ_COUNT, q0.cq_count),
            ("cq_seq", DMA_CQ_SEQ, q0.cq_next_seq),
            ("cq_last", DMA_CQ_LAST_RECORD, q0.cq_last_record),
            ("bytes_copied", DMA_BYTES_COPIED, q0.bytes_copied),
            ("bytes_filled", DMA_BYTES_FILLED, q0.bytes_filled),
            ("line_reads", DMA_LINE_READS, q0.line_reads),
            ("line_writes", DMA_LINE_WRITES, q0.line_writes),
            ("list_cmds", DMA_LIST_CMDS, q0.list_cmds),
            ("list_entries", DMA_LIST_ENTRIES, q0.list_entries),
            ("last_desc_lo", DMA_LAST_DESC_LO, q0.last_desc & 0xFFFFFFFF),
            ("last_src_lo", DMA_LAST_SRC_LO, q0.last_src & 0xFFFFFFFF),
            ("last_dst_lo", DMA_LAST_DST_LO, q0.last_dst & 0xFFFFFFFF),
            ("last_len", DMA_LAST_LEN, q0.last_len),
            ("last_bytes", DMA_LAST_BYTES, q0.last_bytes),
            ("last_op", DMA_LAST_OP, q0.last_op),
        ]
        for suffix, addr, val in fields:
            name = f"{prefix}_{suffix}"
            sc.read(name, addr)
            exp["regs"][name] = val & 0xFFFFFFFF

    def snap_q1(prefix: str) -> None:
        fields = [
            ("status", DMAQ_STATUS, q1.status_word()),
            ("irq_status", DMAQ_IRQ_STATUS, q1.irq_status),
            ("irq_mask", DMAQ_IRQ_MASK, q1.irq_mask),
            ("tail", DMAQ_RING_TAIL, q1.ring_tail),
            ("head", DMAQ_RING_HEAD, q1.ring_head),
            ("doorbells", DMAQ_DOORBELLS, q1.doorbells),
            ("rejects", DMAQ_REJECTS, q1.rejects),
            ("fence_seq_lo", DMAQ_FENCE_SEQ_LO, q1.fence_seq & 0xFFFFFFFF),
            ("fence_ack_lo", DMAQ_FENCE_ACK_LO, q1.completed_seq),
            ("cq_tail", DMAQ_CQ_TAIL, q1.cq_tail),
            ("last_fault", DMAQ_LAST_FAULT, q1.last_fault),
        ]
        for suffix, addr, val in fields:
            name = f"{prefix}_{suffix}"
            sc.read(name, addr)
            exp["regs"][name] = val & 0xFFFFFFFF

    # Configure CP context 0 but leave it disabled until DMA is ready.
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

    # ---------------------------------------------------- stage 1: two-queue
    prog_q0(Q0_RING, Q0_CQ, fence=2)
    prog_q1(Q1_RING, Q1_CQ, fence=2)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.w(CP_CTX_ENABLE, 1)
    doorbell_q0(2 * 64)
    doorbell_q1(2 * 64)
    sc.wait_ge(DMA_FENCE_ACK_LO, 0xFFFFFFFF, 2, 4000000)
    sc.wait_ge(DMAQ_FENCE_ACK_LO, 0xFFFFFFFF, 2, 4000000)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 4000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1, 4000000)
    sc.read("cp_fault", CP_CTX_FAULT)
    exp["regs"]["cp_fault"] = 0
    sc.flush_l2()
    assert [e["qid"] for e in model.run()] == [0, 1, 0, 1]
    dump("s1_a", A_BUF, CHAIN_LEN)
    dump("s1_b", B_BUF, CHAIN_LEN)
    dump("s1_c", C_BUF, CHAIN_LEN)
    dump("s1_d", D_BUF, CHAIN_LEN)
    dump("s1_cq0", Q0_CQ, 2 * 32)
    dump("s1_cq1", Q1_CQ, 2 * 32)
    dump("s1_comp", COMP_C, COMP_BYTES)
    exp["dumps"]["s1_comp"] = compute_expected()
    snap_q0("s1_q0")
    snap_q1("s1_q1")
    sc.read("s1_active", DMA_ACTIVE_CYCLES)
    sc.read("s1_overlap_compute", DMA_OVERLAP_COMPUTE_CYCLES)
    sc.read("s1_overlap_graphics", DMA_OVERLAP_GRAPHICS_CYCLES)
    # Independent IRQ clear/mask on queue 1 leaves queue 0 untouched.
    sc.w(DMAQ_IRQ_CLEAR, 1)
    q1.irq_clear(1)
    sc.read("s1_q1_irq_after_clear", DMAQ_IRQ_STATUS)
    exp["regs"]["s1_q1_irq_after_clear"] = q1.irq_status
    sc.read("s1_q0_irq_after_q1_clear", DMA_IRQ_STATUS)
    exp["regs"]["s1_q0_irq_after_q1_clear"] = q0.irq_status
    sc.w(DMAQ_IRQ_MASK, 0)
    q1.irq_mask = 0
    sc.read("s1_q1_status_masked", DMAQ_STATUS)
    exp["regs"]["s1_q1_status_masked"] = q1.status_word()
    sc.w(DMAQ_IRQ_MASK, 0xF)
    q1.irq_mask = 0xF
    sc.read("s1_q1_status_unmasked", DMAQ_STATUS)
    exp["regs"]["s1_q1_status_unmasked"] = q1.status_word()

    # ------------------------------------------- stage 2: q1 fault isolation
    sc.w(DMA_CMD, 2)
    q0.wipe()
    sc.w(DMAQ_CMD, 2)
    q1.wipe()
    prog_q0(NEG_Q0_RING, NEG_Q0_CQ, fence=2)
    prog_q1(NEG_Q1_RING, NEG_Q1_CQ, fence=1)
    doorbell_q0(2 * 64)
    doorbell_q1(64)
    sc.wait_ge(DMA_FENCE_ACK_LO, 0xFFFFFFFF, 2, 4000000)
    sc.flush_l2()
    trace = model.run()
    assert [(e["qid"], e["fault"]) for e in trace] == [
        (0, False), (1, True), (0, False)]
    dump("s2_recover", RECOV_DST0, 0x60)
    dump("s2_fault_dst", FAULT_DST, 0x80)
    dump("s2_cq0", NEG_Q0_CQ, 2 * 32)
    dump("s2_cq1", NEG_Q1_CQ, 32)
    snap_q0("s2a_q0")
    snap_q1("s2a_q1")
    # Repair q1 descriptor, clear q1 fault/IRQ, and recover.
    sc.s(NEG_Q1_RING + 8 * 4, 0)
    model_mem.put_bytes(NEG_Q1_RING + 0x20, bytes(4))
    sc.w(DMAQ_IRQ_CLEAR, 0xF)
    q1.irq_clear(0xF)
    sc.w(DMAQ_CMD, 0x8)
    q1.clear_fault()
    sc.wait_ge(DMAQ_FENCE_ACK_LO, 0xFFFFFFFF, 1, 4000000)
    sc.flush_l2()
    trace = model.run()
    assert [(e["qid"], e["fault"]) for e in trace] == [(1, False)]
    dump("s2b_fault_dst", FAULT_DST, 0x80)
    dump("s2b_cq1", NEG_Q1_CQ, 2 * 32)
    snap_q0("s2b_q0")
    snap_q1("s2b_q1")

    # ------------------------------------------- stage 3: q0 fault isolation
    sc.w(DMA_CMD, 2)
    q0.wipe()
    sc.w(DMAQ_CMD, 2)
    q1.wipe()
    bad_ov = da.encode_dma_descriptor(SRC + 0x180, SRC + 0x190, 0x40,
                                      mode=ce.MODE_REJECT_OVERLAP)
    good_q1 = da.encode_dma_descriptor(SRC + 0x200, FAULT_DST + 0x40, 0x20)
    stage_mem(NEG_Q0_RING, bad_ov)
    stage_mem(NEG_Q1_RING, good_q1)
    stage_mem(NEG_Q0_RING + 64, bytes(64))
    stage_mem(NEG_Q1_RING + 64, bytes(64))
    prog_q0(NEG_Q0_RING, NEG_Q0_CQ, fence=1)
    prog_q1(NEG_Q1_RING, NEG_Q1_CQ, fence=1)
    doorbell_q0(64)
    doorbell_q1(64)
    sc.wait_ge(DMAQ_FENCE_ACK_LO, 0xFFFFFFFF, 1, 4000000)
    sc.flush_l2()
    trace = model.run()
    assert [(e["qid"], e["fault"]) for e in trace] == [
        (0, True), (1, False)]
    dump("s3_q1_dst", FAULT_DST, 0x80)
    dump("s3_cq0", NEG_Q0_CQ, 32)
    dump("s3_cq1", NEG_Q1_CQ, 32)
    snap_q0("s3_q0")
    snap_q1("s3_q1")

    # --------------------------------------- stage 4: q1 negative controls
    sc.w(DMA_CMD, 2)
    q0.wipe()
    sc.w(DMA_CTL, 0)
    q0.enable = False
    sc.w(DMAQ_CMD, 2)
    q1.wipe()
    sc.w(DMAQ_CTL, 0)
    q1.enable = False
    sc.read("s4_q1_ctl0", DMAQ_CTL)
    exp["regs"]["s4_q1_ctl0"] = 0

    def q1_bad_ctl(val: int) -> None:
        sc.w(DMAQ_CTL, val)
        q1.write_ctl(val)
        sc.read("s4_ctl_fault", DMAQ_LAST_FAULT)
        exp["regs"]["s4_ctl_fault"] = q1.last_fault
        sc.read("s4_ctl_status", DMAQ_STATUS)
        exp["regs"]["s4_ctl_status"] = q1.status_word()
        sc.read("s4_ctl_rejects", DMAQ_REJECTS)
        exp["regs"]["s4_ctl_rejects"] = q1.rejects
        sc.read("s4_ctl_irq", DMAQ_IRQ_STATUS)
        exp["regs"]["s4_ctl_irq"] = q1.irq_status
        sc.w(DMAQ_IRQ_CLEAR, 0xF)
        q1.irq_clear(0xF)
        sc.w(DMAQ_CMD, 0x8)
        q1.clear_fault()

    q1_bad_ctl(3)  # translation request -> 0x5d detail 1
    q1_bad_ctl(4)  # reserved CTL bit -> 0x5e detail 2
    sc.w(DMAQ_CTL, 1)
    q1.enable = True
    sc.w(DMAQ_DOORBELL, 0x21)
    assert not q1.doorbell(0x21)
    sc.read("s4_db_fault", DMAQ_LAST_FAULT)
    exp["regs"]["s4_db_fault"] = q1.last_fault
    sc.read("s4_db_status", DMAQ_STATUS)
    exp["regs"]["s4_db_status"] = q1.status_word()
    sc.read("s4_db_rejects", DMAQ_REJECTS)
    exp["regs"]["s4_db_rejects"] = q1.rejects
    sc.w(DMAQ_IRQ_CLEAR, 0xF)
    q1.irq_clear(0xF)
    sc.w(DMAQ_CMD, 0x8)
    q1.clear_fault()
    # Bad ring size then bad doorbell.
    sc.w(DMAQ_RING_SIZE, 0x30)
    q1.ring_size = 0x30
    sc.w(DMAQ_DOORBELL, 64)
    assert not q1.doorbell(64)
    sc.read("s4_size_fault", DMAQ_LAST_FAULT)
    exp["regs"]["s4_size_fault"] = q1.last_fault
    sc.w(DMAQ_RING_SIZE, RING_SIZE)
    q1.ring_size = RING_SIZE
    sc.w(DMAQ_IRQ_CLEAR, 0xF)
    q1.irq_clear(0xF)
    sc.w(DMAQ_CMD, 0x8)
    q1.clear_fault()
    # Reserved CMD bits.
    sc.w(DMAQ_CMD, 0x10)
    q1.config_fault(da.FAULT_BAD_CONFIG, da.CFG_DETAIL_RESERVED_CMD)
    sc.read("s4_cmd_fault", DMAQ_LAST_FAULT)
    exp["regs"]["s4_cmd_fault"] = q1.last_fault
    sc.read("s4_cmd_rejects", DMAQ_REJECTS)
    exp["regs"]["s4_cmd_rejects"] = q1.rejects
    sc.w(DMAQ_IRQ_CLEAR, 0xF)
    q1.irq_clear(0xF)
    sc.w(DMAQ_CMD, 0x8)
    q1.clear_fault()

    # Busy configuration write rejected (detail 3), active op continues,
    # then explicit abort leaves head/CQ unadvanced and latches abort hold.
    long_desc = da.encode_dma_descriptor(BIG_SRC, BIG_DST1, 0x8000)
    stage_mem(NEG_Q1_RING, long_desc)
    sc.w(DMAQ_CMD, 2)
    q1.wipe()
    sc.w(DMAQ_FENCE_SEQ_LO, 0)
    q1.fence_seq = 0
    doorbell_q1(64)
    sc.wait_eq(DMAQ_STATUS, 0x2, 0x2, 1000000)
    sc.w(DMAQ_RING_BASE_LO, 0x12345000)
    q1.config_fault(da.FAULT_BAD_CONFIG, da.CFG_DETAIL_CFG_BUSY)
    sc.read("s4_busy_fault", DMAQ_LAST_FAULT)
    exp["regs"]["s4_busy_fault"] = q1.last_fault
    sc.read("s4_busy_base", DMAQ_RING_BASE_LO)
    exp["regs"]["s4_busy_base"] = q1.ring_base
    sc.w(DMAQ_CMD, 1)
    q1.aborts += 1
    q1.aborted_last = True
    q1.irq_status |= 8
    sc.read("s4_abort_status", DMAQ_STATUS)
    exp["regs"]["s4_abort_status"] = q1.status_word()
    sc.read("s4_abort_irq", DMAQ_IRQ_STATUS)
    exp["regs"]["s4_abort_irq"] = q1.irq_status
    sc.read("s4_abort_head", DMAQ_RING_HEAD)
    exp["regs"]["s4_abort_head"] = q1.ring_head
    sc.read("s4_abort_cq_tail", DMAQ_CQ_TAIL)
    exp["regs"]["s4_abort_cq_tail"] = q1.cq_tail
    sc.w(DMAQ_CMD, 2)
    q1.wipe()
    sc.read("s4_wiped_status", DMAQ_STATUS)
    exp["regs"]["s4_wiped_status"] = q1.status_word()
    sc.read("s4_wiped_head", DMAQ_RING_HEAD)
    exp["regs"]["s4_wiped_head"] = q1.ring_head
    sc.read("s4_wiped_cq_tail", DMAQ_CQ_TAIL)
    exp["regs"]["s4_wiped_cq_tail"] = q1.cq_tail
    sc.read("s4_wiped_fault", DMAQ_LAST_FAULT)
    exp["regs"]["s4_wiped_fault"] = q1.last_fault
    sc.read("s4_q0_completions", DMA_COMPLETIONS)
    exp["regs"]["s4_q0_completions"] = q0.completions
    sc.read("s4_q0_faults", DMA_FAULT_COUNT)
    exp["regs"]["s4_q0_faults"] = q0.fault_count

    # Soft reset clears queue 1 config/state; q0 remains disabled/clean.
    sc.w(DMAQ_CMD, 4)
    q1.soft_reset()
    for name, addr, val in (
        ("s4_rst_ctl", DMAQ_CTL, 0),
        ("s4_rst_status", DMAQ_STATUS, 0),
        ("s4_rst_base", DMAQ_RING_BASE_LO, 0),
        ("s4_rst_size", DMAQ_RING_SIZE, 0),
        ("s4_rst_cq_base", DMAQ_CQ_BASE_LO, 0),
        ("s4_rst_cq_size", DMAQ_CQ_SIZE, 0),
        ("s4_rst_irq_mask", DMAQ_IRQ_MASK, 0),
        ("s4_rst_irq", DMAQ_IRQ_STATUS, 0),
        ("s4_rst_cq_tail", DMAQ_CQ_TAIL, 0),
        ("s4_rst_last_fault", DMAQ_LAST_FAULT, 0),
    ):
        sc.read(name, addr)
        exp["regs"][name] = val
    sc.read("s4_rst_q0_completions", DMA_COMPLETIONS)
    exp["regs"]["s4_rst_q0_completions"] = 0
    sc.read("s4_rst_q0_faults", DMA_FAULT_COUNT)
    exp["regs"]["s4_rst_q0_faults"] = 0

    # Post-reset queue 1 recovery copy.
    recov_desc = da.encode_dma_descriptor(SRC + 0x300, FAULT_DST + 0x60, 0x22)
    stage_mem(NEG_Q1_RING, recov_desc)
    stage_mem(NEG_Q1_RING + 64, bytes(64))
    prog_q1(NEG_Q1_RING, NEG_Q1_CQ, fence=1)
    doorbell_q1(64)
    sc.wait_ge(DMAQ_FENCE_ACK_LO, 0xFFFFFFFF, 1, 4000000)
    sc.flush_l2()
    trace = model.run()
    assert [(e["qid"], e["fault"]) for e in trace] == [(1, False)]
    dump("s4_recover", FAULT_DST, 0x100)
    dump("s4_cq1", NEG_Q1_CQ, 32)
    snap_q1("s4_q1")

    # ---------------------------------- stage 5: q1 FILL/list/memmove breadth
    sc.w(DMAQ_CMD, 2)
    q1.wipe()
    descs = [
        da.encode_dma_descriptor(SRC + 0x41, MOVE_BUF + 0x13, 0x55),
        da.encode_dma_descriptor(MOVE_BUF + 0x10, MOVE_BUF + 0x18, 0x60),
        da.encode_dma_descriptor(0, WFILL_DST + 0x13, 0x45,
                                 pattern=0xDEADBEEF, mode=0, is_fill=True),
        da.encode_dma_descriptor(0, BFILL_DST + 0x15, 0x64,
                                 pattern=0x000000A5,
                                 mode=ce.MODE_BYTE_FILL, is_fill=True),
        da.encode_dma_list_descriptor(LIST_ADDR, 3),
    ]
    stage_mem(NEG_Q1_RING, b"".join(descs))
    stage_mem(NEG_Q1_RING + 64 * len(descs), bytes(64))
    prog_q1(NEG_Q1_RING, NEG_Q1_CQ, fence=len(descs))
    doorbell_q1(len(descs) * 64)
    sc.wait_ge(DMAQ_FENCE_ACK_LO, 0xFFFFFFFF, len(descs), 4000000)
    sc.flush_l2()
    trace = model.run()
    assert all(e["qid"] == 1 and not e["fault"] for e in trace)
    assert len(trace) == len(descs)
    dump("s5_move", MOVE_BUF, 0x100)
    dump("s5_wfill", WFILL_DST, 0x100)
    dump("s5_bfill", BFILL_DST, 0x100)
    dump("s5_list0", LIST_DST0, 0x100)
    dump("s5_list1", LIST_DST1, 0x100)
    dump("s5_cq1", NEG_Q1_CQ, len(descs) * 32)
    dump("s5_src", SRC, 0x100)
    snap_q1("s5_q1")
    sc.read("s5_q0_completions", DMA_COMPLETIONS)
    exp["regs"]["s5_q0_completions"] = q0.completions

    # Capability/reset defaults are sampled at the very end too.
    sc.read("cap0", DMA_CAP)
    exp["regs"]["cap0"] = 0x40104001
    sc.read("cap1", DMAQ_CAP)
    exp["regs"]["cap1"] = dq.MULTI_QUEUE_CAP
    sc.lines.append("E")

    return sc, paths, exp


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

    build = os.path.join(ROOT, "build", "dma_mq")
    os.makedirs(build, exist_ok=True)
    image = os.path.join(build, "dma_mq.img")
    img = build_image(image)
    sc, paths, exp = build_script(build, img)
    script_path = os.path.join(build, "dma_mq.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    out, regs, cycles = run_sim(sim, image, script_path,
                                [n for n, _a in sc.reads], args.max_cycles)

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    # Exact register contract checks from the independent model.
    for name, want in exp["regs"].items():
        got = regs[name]
        need(got == (want & 0xFFFFFFFF),
             f"{name}: got 0x{got:x}, expected 0x{want & 0xFFFFFFFF:x}")

    # Byte-exact memory / completion-record dumps.
    for name, want in exp["dumps"].items():
        got = open(paths[name], "rb").read()
        need(got == want,
             f"{name}: dump mismatch ({len(got)} vs {len(want)} bytes)")

    # Completion-record structure and independent sequence numbers.
    cq0 = open(paths["s1_cq0"], "rb").read()
    cq1 = open(paths["s1_cq1"], "rb").read()
    for idx in range(2):
        r0 = da.decode_completion_record(cq0[32 * idx:32 * idx + 32])
        r1 = da.decode_completion_record(cq1[32 * idx:32 * idx + 32])
        need(r0["magic"] == da.COMPLETION_MAGIC and r1["magic"] ==
             da.COMPLETION_MAGIC, "stage1 CQ magic")
        need(r0["seq"] == idx + 1 and r1["seq"] == idx + 1,
             f"stage1 independent CQ seq {r0['seq']}/{r1['seq']}")
        need(r0["bytes"] == CHAIN_LEN and r1["bytes"] == CHAIN_LEN,
             "stage1 CQ bytes")
        need(r0["desc_addr"] == Q0_RING + 64 * idx and
             r1["desc_addr"] == Q1_RING + 64 * idx,
             "stage1 CQ descriptor address")
    bad1 = da.decode_completion_record(open(paths["s2_cq1"], "rb").read())
    need(bad1["fault"] == 1 and bad1["fault_code"] == da.FAULT_BAD_DESC and
         bad1["fault_addr"] == NEG_Q1_RING and bad1["seq"] == 1,
         f"stage2 q1 fault record {bad1}")
    bad0 = da.decode_completion_record(open(paths["s3_cq0"], "rb").read())
    need(bad0["fault"] == 1 and bad0["fault_code"] == da.FAULT_OVERLAP and
         bad0["fault_addr"] == SRC + 0x190 and bad0["strict"] == 1,
         f"stage3 q0 fault record {bad0}")
    good1 = da.decode_completion_record(open(paths["s4_cq1"], "rb").read())
    need(good1["fault"] == 0 and good1["seq"] == 1 and
         good1["bytes"] == 0x22 and good1["desc_addr"] == NEG_Q1_RING,
         f"stage4 post-reset record {good1}")
    s5_cq = open(paths["s5_cq1"], "rb").read()
    for idx in range(5):
        rec = da.decode_completion_record(s5_cq[32 * idx:32 * idx + 32])
        need(rec["magic"] == da.COMPLETION_MAGIC and rec["seq"] == idx + 1 and
             rec["fault"] == 0, f"stage5 CQ record {idx}: {rec}")
    need(da.decode_completion_record(s5_cq[4 * 32:5 * 32])["is_list"] == 1 and
         da.decode_completion_record(s5_cq[4 * 32:5 * 32])["bytes"] == 0x56,
         "stage5 list record")
    need(da.decode_completion_record(s5_cq[1 * 32:2 * 32])["bytes"] == 0x60,
         "stage5 memmove record")

    # Overlap evidence on the shared engine while queue 1/0 run with compute.
    need(regs["s1_overlap_compute"] > 0,
         f"no real compute overlap: {regs['s1_overlap_compute']} cycles")
    need(regs["s1_active"] >= regs["s1_overlap_compute"],
         f"active/overlap={regs['s1_active']}/{regs['s1_overlap_compute']}")
    need(regs["s1_overlap_graphics"] == 0,
         f"unexpected graphics overlap {regs['s1_overlap_graphics']}")

    print(f"PASS dma_mq_rtl: cycles={cycles} "
          f"s1_order=0101 q0_bytes=0x{regs['s1_q0_bytes_copied']:x} "
          f"q1_tail={regs['s1_q1_cq_tail']} "
          f"overlap_compute={regs['s1_overlap_compute']} "
          f"active={regs['s1_active']} "
          f"q1_fault=0x{regs['s2a_q1_last_fault']:x} "
          f"q0_fault=0x{regs['s3_q0_last_fault']:x} "
          f"q1_clr_fault=0x{regs['s2b_q1_last_fault']:x} "
          f"s5_ack={regs['s5_q1_fence_ack_lo']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
