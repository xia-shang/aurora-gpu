#!/usr/bin/env python3
"""A5b/A5c bounded hardware COPY/FILL engine full-RTL system test.

Runs the Verilator AuroraTop through a script that stages descriptors, rings,
memory regions and Sv39 page tables and checks word-exact results against the
host Python reference model:

* context 0 legacy physical ring: COPY, word FILL, byte FILL, zero-length
  COPY and a source/destination line-crossing COPY, with fence-after and
  irq-on-complete semantics and the ``COPY_*`` MMIO counter/evidence window;
* context 1 packet-mode ring: COPY/FILL type-3 packets, packet counters and
  capability opcode bitmap (bits 0..13 = 0x3fff);
* context 2 CP-VM translated legacy ring (VA != PA, Sv39): cross-page COPY
  and FILL through CP-VM translation, shared memory path walks and physical
  output checks;
* context 3 physical negative stages: source-range fault (0x58), strict
  no-overlap policy fault (0x59) with head/evidence preservation, descriptor
  repair at the saved head, clearFault resume and word-exact output, plus exact
  ``COPY_*`` counters/last-fault evidence.

Exits 77 (SKIP) when the simulator is not available (CTest ``copy_ring_rtl``).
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

import copy_engine as ce  # noqa: E402
import packet_builder as pb  # noqa: E402

# Host-visible CP context bank (Host.scala 0x1350..0x1424).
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
CP_CTX_RING_MODE = 0x1648
CP_CTX_FAULT_ADDR_LO = 0x1414
CP_CTX_FAULT_ADDR_HI = 0x1418
CP_CTX_FAULT_OPCODE = 0x141C
CP_CTX_FAULT_INFO = 0x1420

CP_VM_REQUESTS = 0x1600
CP_VM_TLB_HITS = 0x1604
CP_VM_TLB_MISSES = 0x1608
CP_VM_WALKS = 0x160C
CP_VM_WALK_LINES = 0x1610
CP_VM_FAULTS = 0x1614

CP_PKT_OPCODES = 0x1644
CP_PKT_PACKETS = 0x164C
CP_PKT_PAYLOAD_DWORDS = 0x1650
CP_PKT_FAULTS = 0x1654

COPY_STATUS = 0x1E00
COPY_CMDS = 0x1E04
COPY_BYTES_COPIED = 0x1E08
COPY_BYTES_FILLED = 0x1E0C
COPY_LINE_READS = 0x1E10
COPY_LINE_WRITES = 0x1E14
COPY_FAULTS = 0x1E18
COPY_LAST_OP_CTX = 0x1E1C
COPY_LAST_SIZE = 0x1E20
COPY_LAST_SRC_LO = 0x1E24
COPY_LAST_SRC_HI = 0x1E28
COPY_LAST_DST_LO = 0x1E2C
COPY_LAST_DST_HI = 0x1E30
COPY_LAST_PATTERN = 0x1E34
COPY_LAST_MODE = 0x1E38
COPY_LAST_FAULT = 0x1E3C
COPY_LAST_FAULT_ADDR_LO = 0x1E40
COPY_LAST_FAULT_ADDR_HI = 0x1E44
COPY_LAST_CYCLES = 0x1E48
COPY_LAST_BYTES = 0x1E4C
COPY_LAST_LINES_READ = 0x1E50
COPY_LAST_LINES_WRITTEN = 0x1E54

PTE_V = 0x001
PTE_R = 0x002
PTE_W = 0x004
PTE_X = 0x008
PTE_A = 0x040
PTE_D = 0x080
PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D

SRC = 0x80000
DST1 = 0x82000
DST2 = 0x83000
DST3 = 0x84000
DST4 = 0x85000
DST6 = 0x86000
DST5 = 0x87000

RING0 = 0x70000
RING1 = 0x70100
RING3A = 0x70200
RING3B = 0x70300
DESC_COPY = 0x90000
DESC_WFILL = 0x90040
DESC_BFILL = 0x90080
DESC_ZERO = 0x900C0
DESC_BOUND = 0x90100
DESC_PKT_COPY = 0x90140
DESC_PKT_FILL = 0x90180
DESC_BAD_ALIGN = 0x90200
DESC_OVERLAP = 0x90240

ROOT_T, L1_T, L0_T = 0x30000, 0x31000, 0x32000
VA_BASE = 0x40000000
PA_RING = 0x40000
PA_DESC = 0x41000
PA_SRC = 0x42FC0
PA_DST = 0x44FC0
PA_FILL = 0x46FC0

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

    def stage_bytes(self, addr: int, data: bytes) -> None:
        assert addr % 4 == 0 and len(data) % 4 == 0
        for i in range(0, len(data), 4):
            word = int.from_bytes(data[i:i + 4], "little")
            self.s(addr + i, word)

    def wait_eq(self, addr: int, mask: int, value: int,
                max_cycles: int = 1000000) -> None:
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr: int, mask: int, value: int,
                max_cycles: int = 1000000) -> None:
        self.lines.append(f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, name: str, addr: int) -> None:
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr: int, size: int, path: str) -> None:
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def make_satp(root: int, asid: int) -> int:
    return (8 << 60) | ((asid & 0x1FF) << 44) | ((root >> 12) & 0xFFFFFFFFFF)


def put_copy_desc(sc: Script, addr: int, src: int, dst: int, length: int,
                  pattern: int = 0, mode: int = 0) -> None:
    sc.stage_bytes(addr, ce.encode_descriptor(src, dst, length, pattern, mode))


def put_cmd(sc: Script, base: int, off: int, opcode: int, flags: int,
            size: int, payload: int) -> int:
    sc.s(base + off + 0x0, opcode)
    sc.s(base + off + 0x4, (flags & 0xFFFF) | ((size & 0xFFFF) << 16))
    sc.s(base + off + 0x8, payload & 0xFFFFFFFF)
    sc.s(base + off + 0xC, (payload >> 32) & 0xFFFFFFFF)
    return off + 16


def put_pkt(sc: Script, base: int, off: int, opcode: int, desc: int,
            flags: int = 0) -> int:
    sc.s(base + off + 0, pb.header(opcode, 3))
    sc.s(base + off + 4, desc & 0xFFFFFFFF)
    sc.s(base + off + 8, (desc >> 32) & 0xFFFFFFFF)
    sc.s(base + off + 12, flags & 0xFFFFFFFF)
    return off + 16


def config_ctx(sc: Script, ctx: int, base: int, tail: int, root: int,
               asid: int, vmid: int, enable_pt: bool, packet: bool,
               fence_seq: int = 0) -> None:
    sc.w(CP_CTX_SEL, ctx)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_BASE_LO, base & 0xFFFFFFFF)
    sc.w(CP_CTX_BASE_HI, (base >> 32) & 0xFF)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, 3)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_WATCHDOG, 0)
    sc.w(CP_CTX_PT_SATP_LO, (root >> 12) & 0xFFFFFFFF)
    sc.w(CP_CTX_PT_SATP_HI, make_satp(root, asid) >> 32)
    sc.w(CP_CTX_PT_VMID, vmid)
    sc.w(CP_CTX_PT_ENABLE, 1 if enable_pt else 0)
    sc.w(CP_CTX_RING_MODE, 1 if packet else 0)
    sc.w(CP_CTX_FENCE_SEQ_LO, fence_seq & 0xFFFFFFFF)
    sc.w(CP_CTX_FENCE_SEQ_HI, (fence_seq >> 32) & 0xFFFFFFFF)
    sc.w(CP_CTX_TAIL, tail)


def put_leaf(sc: Script, table: int, idx: int, pa: int, flags: int) -> None:
    sc.s64(table + 8 * idx, ((pa >> 12) << 10) | flags)


def put_word_fill(length: int, pattern: int) -> bytes:
    word = struct.pack("<I", pattern & 0xFFFFFFFF)
    return word * (length // 4)


def build_script(out_dir: str) -> tuple[Script, dict]:
    sc = Script()
    exp: dict = {}

    # ---------------------------------------------------------- test data
    src = bytes((i * 37 + 11) & 0xFF for i in range(0x200))
    sc.stage_bytes(SRC, src)
    exp["src"] = src

    # Destination sentinel regions (16-byte sentinels around each transfer).
    sent1 = bytes([0x55]) * (0x10 + 0x100 + 0x10)
    sent2 = bytes([0x66]) * (0x10 + 0x44 + 0x10)
    sent3 = bytes([0x77]) * (0x10 + 0x84 + 0x10)
    sent4 = bytes([0x88]) * (0x108 + 0x10)
    sent6 = bytes([0x99]) * (0x40 + 0x44 + 0x10)
    sent5 = bytes([0xAA]) * (0x10 + 0x40 + 0x10)
    for addr, data in ((DST1 - 0x10, sent1), (DST2 - 0x10, sent2),
                       (DST3 - 0x10, sent3), (DST4, sent4),
                       (DST6, sent6), (DST5 - 0x10, sent5)):
        sc.stage_bytes(addr, data)

    exp_dst1 = bytearray(sent1)
    exp_dst1[0x10:0x10 + 0x100] = src[:0x100]
    exp["dst1"] = bytes(exp_dst1)
    exp_dst2 = bytearray(sent2)
    exp_dst2[0x10:0x10 + 0x44] = put_word_fill(0x44, 0xDEADBEEF)
    exp["dst2"] = bytes(exp_dst2)
    exp_dst3 = bytearray(sent3)
    exp_dst3[0x10:0x10 + 0x84] = bytes([0xA5]) * 0x84
    exp["dst3"] = bytes(exp_dst3)
    exp_dst4 = bytearray(sent4)
    exp_dst4[0x4:0x4 + 0x104] = src[0x3c:0x3c + 0x104]
    exp["dst4"] = bytes(exp_dst4)
    exp_dst6 = bytearray(sent6)
    exp_dst6[0:0x40] = src[0x20:0x60]
    exp_dst6[0x40:0x84] = put_word_fill(0x44, 0xCAFEBABE)
    exp["dst6"] = bytes(exp_dst6)
    exp_dst5 = bytearray(sent5)
    exp_dst5[0x10:0x10 + 0x40] = src[:0x40]
    exp["dst5"] = bytes(exp_dst5)

    # ------------------------------------------- stage 1: legacy physical
    put_copy_desc(sc, DESC_COPY, SRC, DST1, 0x100)
    put_copy_desc(sc, DESC_WFILL, 0, DST2, 0x44, 0xDEADBEEF, 0)
    put_copy_desc(sc, DESC_BFILL, 0, DST3, 0x84, 0x112233A5, 1)
    put_copy_desc(sc, DESC_ZERO, SRC, SRC, 0)
    put_copy_desc(sc, DESC_BOUND, SRC + 0x3C, DST4 + 4, 0x104)
    off = 0
    off = put_cmd(sc, RING0, off, ce.OPCODE_COPY, 0, 64, DESC_COPY)
    off = put_cmd(sc, RING0, off, ce.OPCODE_FILL, 2, 64, DESC_WFILL)
    off = put_cmd(sc, RING0, off, ce.OPCODE_FILL, 0, 64, DESC_BFILL)
    off = put_cmd(sc, RING0, off, ce.OPCODE_COPY, 0, 64, DESC_ZERO)
    off = put_cmd(sc, RING0, off, ce.OPCODE_COPY, 1, 64, DESC_BOUND)
    assert off == 0x50
    config_ctx(sc, 0, RING0, off, 0, 1, 0x10, False, False, 0xB0)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, off, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xB0, 1000000)
    sc.read("c0_head", CP_CTX_HEAD)
    sc.read("c0_fault", CP_CTX_FAULT)
    sc.read("c0_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("c0_status", CP_CTX_STATUS)
    sc.w(CP_CTX_ENABLE, 0)
    sc.dump(DST1 - 0x10, len(exp["dst1"]),
            os.path.join(out_dir, "copy_phys_dst1.bin"))
    sc.dump(DST2 - 0x10, len(exp["dst2"]),
            os.path.join(out_dir, "copy_phys_dst2.bin"))
    sc.dump(DST3 - 0x10, len(exp["dst3"]),
            os.path.join(out_dir, "copy_phys_dst3.bin"))
    sc.dump(DST4, len(exp["dst4"]),
            os.path.join(out_dir, "copy_phys_dst4.bin"))

    # --------------------------------------- stage 2: packet COPY/FILL
    put_copy_desc(sc, DESC_PKT_COPY, SRC + 0x20, DST6, 0x40)
    put_copy_desc(sc, DESC_PKT_FILL, 0, DST6 + 0x40, 0x44, 0xCAFEBABE, 0)
    off = 0
    off = put_pkt(sc, RING1, off, pb.PKT_COPY, DESC_PKT_COPY, 0)
    off = put_pkt(sc, RING1, off, pb.PKT_FILL, DESC_PKT_FILL, 1)
    assert off == 0x20
    config_ctx(sc, 1, RING1, off, 0, 2, 0x20, False, True, 0xB1)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, off, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xB1, 1000000)
    sc.read("c1_head", CP_CTX_HEAD)
    sc.read("c1_fault", CP_CTX_FAULT)
    sc.read("c1_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("c1_mode", CP_CTX_RING_MODE)
    sc.read("c1_pkt_packets", CP_PKT_PACKETS)
    sc.read("c1_pkt_payloads", CP_PKT_PAYLOAD_DWORDS)
    sc.read("pkt_opcodes", CP_PKT_OPCODES)
    sc.w(CP_CTX_ENABLE, 0)
    sc.dump(DST6, len(exp["dst6"]),
            os.path.join(out_dir, "copy_phys_dst6.bin"))

    # ------------------------------------ stage 3: CP-VM translated ring
    # Sv39 face: root VPN2=1 -> L1 -> L0; L0 idx 0..7 map to PA 0x40000 +
    # idx*0x1000. VA pages: 0 ring, 1 descriptors, 2/3 source cross-page,
    # 4/5 copy destination cross-page, 6/7 fill destination cross-page.
    sc.s64(ROOT_T + 8, ((L1_T >> 12) << 10) | PTE_V)
    sc.s64(L1_T + 0, ((L0_T >> 12) << 10) | PTE_V)
    for idx in range(8):
        put_leaf(sc, L0_T, idx, PA_PAGE(idx), PTE_RWAD)
    vm_src = bytes((i * 19 + 0x21) & 0xFF for i in range(0x100))
    sc.stage_bytes(PA_SRC, vm_src)
    vm_sent = bytes([0x5A]) * (0x10 + 0x100 + 0x10)
    sc.stage_bytes(PA_DST - 0x10, vm_sent)
    vm_fill_sent = bytes([0x5C]) * (0x10 + 0x80 + 0x10)
    sc.stage_bytes(PA_FILL - 0x10, vm_fill_sent)
    exp_vm_dst = bytearray(vm_sent)
    exp_vm_dst[0x10:0x10 + 0x100] = vm_src
    exp["vm_dst"] = bytes(exp_vm_dst)
    exp_vm_fill = bytearray(vm_fill_sent)
    exp_vm_fill[0x10:0x10 + 0x80] = put_word_fill(0x80, 0xDEADBEEF)
    exp["vm_fill"] = bytes(exp_vm_fill)

    va_ring = VA_BASE
    va_desc = VA_BASE + 0x1000
    va_src = VA_BASE + 0x2000 + 0xFC0
    va_dst = VA_BASE + 0x4000 + 0xFC0
    va_fill = VA_BASE + 0x6000 + 0xFC0
    put_copy_desc(sc, PA_DESC + 0x00, va_src, va_dst, 0x100)
    put_copy_desc(sc, PA_DESC + 0x40, 0, va_fill, 0x80, 0xDEADBEEF, 0)
    off = 0
    off = put_cmd(sc, PA_RING, off, ce.OPCODE_COPY, 0, 64, va_desc)
    off = put_cmd(sc, PA_RING, off, ce.OPCODE_FILL, 1, 64, va_desc + 0x40)
    assert off == 0x20
    config_ctx(sc, 2, va_ring, off, ROOT_T, 7, 0x42, True, False, 0xCC)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, off, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xCC, 2000000)
    sc.read("c2_head", CP_CTX_HEAD)
    sc.read("c2_fault", CP_CTX_FAULT)
    sc.read("c2_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("c2_vm_req", CP_VM_REQUESTS)
    sc.read("c2_vm_hits", CP_VM_TLB_HITS)
    sc.read("c2_vm_misses", CP_VM_TLB_MISSES)
    sc.read("c2_vm_walks", CP_VM_WALKS)
    sc.read("c2_vm_walk_lines", CP_VM_WALK_LINES)
    sc.read("c2_vm_faults", CP_VM_FAULTS)
    sc.w(CP_CTX_ENABLE, 0)
    sc.dump(PA_DST - 0x10, len(exp["vm_dst"]),
            os.path.join(out_dir, "copy_vm_dst.bin"))
    sc.dump(PA_FILL - 0x10, len(exp["vm_fill"]),
            os.path.join(out_dir, "copy_vm_fill.bin"))
    sc.dump(PA_SRC, len(vm_src), os.path.join(out_dir, "copy_vm_src.bin"))

    # ------------------------------ stage 4: misaligned + overlap/recovery
    put_copy_desc(sc, DESC_BAD_ALIGN, (1 << 40) - 4, DST5, 0x10)
    put_cmd(sc, RING3A, 0, ce.OPCODE_COPY, 0, 64, DESC_BAD_ALIGN)
    config_ctx(sc, 3, RING3A, 0x10, 0, 3, 0x30, False, False, 0)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, ce.FAULT_COPY_BAD_ARG, 1000000)
    sc.read("c3a_fault", CP_CTX_FAULT)
    sc.read("c3a_head", CP_CTX_HEAD)
    sc.read("c3a_opcode", CP_CTX_FAULT_OPCODE)
    sc.read("c3a_addr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("c3a_addr_hi", CP_CTX_FAULT_ADDR_HI)
    sc.read("c3a_info", CP_CTX_FAULT_INFO)
    sc.read("copy_faults_a", COPY_FAULTS)
    sc.read("copy_last_fault_a", COPY_LAST_FAULT)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_RESET, 1)

    put_copy_desc(sc, DESC_OVERLAP, SRC, SRC + 0x10, 0x40, 0, 4)
    put_cmd(sc, RING3B, 0, ce.OPCODE_COPY, 1, 64, DESC_OVERLAP)
    config_ctx(sc, 3, RING3B, 0x10, 0, 3, 0x30, False, False, 0xDD)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, ce.FAULT_COPY_OVERLAP, 1000000)
    sc.read("c3b_fault", CP_CTX_FAULT)
    sc.read("c3b_head", CP_CTX_HEAD)
    sc.read("c3b_opcode", CP_CTX_FAULT_OPCODE)
    sc.read("c3b_addr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("c3b_addr_hi", CP_CTX_FAULT_ADDR_HI)
    sc.read("c3b_info", CP_CTX_FAULT_INFO)
    sc.read("c3b_status", CP_CTX_STATUS)
    sc.read("copy_faults_b", COPY_FAULTS)
    sc.read("copy_last_fault_b", COPY_LAST_FAULT)
    sc.read("copy_last_fault_addr_lo_b", COPY_LAST_FAULT_ADDR_LO)
    sc.read("copy_last_fault_addr_hi_b", COPY_LAST_FAULT_ADDR_HI)
    # Repair the descriptor at the saved head and clear the fault.
    put_copy_desc(sc, DESC_OVERLAP, SRC, DST5, 0x40)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x10, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xDD, 1000000)
    sc.read("c3b_rec_fault", CP_CTX_FAULT)
    sc.read("c3b_rec_head", CP_CTX_HEAD)
    sc.read("c3b_rec_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("c3b_rec_info", CP_CTX_FAULT_INFO)
    sc.w(CP_CTX_ENABLE, 0)
    sc.dump(DST5 - 0x10, len(exp["dst5"]),
            os.path.join(out_dir, "copy_phys_dst5.bin"))

    # --------------------------------------- global COPY evidence (final)
    sc.read("copy_cmds", COPY_CMDS)
    sc.read("copy_bytes_copied", COPY_BYTES_COPIED)
    sc.read("copy_bytes_filled", COPY_BYTES_FILLED)
    sc.read("copy_line_reads", COPY_LINE_READS)
    sc.read("copy_line_writes", COPY_LINE_WRITES)
    sc.read("copy_faults", COPY_FAULTS)
    sc.read("copy_status", COPY_STATUS)
    sc.read("copy_last_op_ctx", COPY_LAST_OP_CTX)
    sc.read("copy_last_size", COPY_LAST_SIZE)
    sc.read("copy_last_src_lo", COPY_LAST_SRC_LO)
    sc.read("copy_last_src_hi", COPY_LAST_SRC_HI)
    sc.read("copy_last_dst_lo", COPY_LAST_DST_LO)
    sc.read("copy_last_dst_hi", COPY_LAST_DST_HI)
    sc.read("copy_last_pattern", COPY_LAST_PATTERN)
    sc.read("copy_last_mode", COPY_LAST_MODE)
    sc.read("copy_last_fault", COPY_LAST_FAULT)
    sc.read("copy_last_fault_addr_lo", COPY_LAST_FAULT_ADDR_LO)
    sc.read("copy_last_fault_addr_hi", COPY_LAST_FAULT_ADDR_HI)
    sc.read("copy_last_cycles", COPY_LAST_CYCLES)
    sc.read("copy_last_bytes", COPY_LAST_BYTES)
    sc.read("copy_last_lines_read", COPY_LAST_LINES_READ)
    sc.read("copy_last_lines_written", COPY_LAST_LINES_WRITTEN)
    sc.read("copy_reserved0", 0x1E58)
    sc.read("copy_reserved1", 0x1E5C)
    sc.dump(SRC, len(src), os.path.join(out_dir, "copy_phys_src.bin"))
    sc.lines.append("E")
    return sc, exp


def PA_PAGE(idx: int) -> int:
    return PA_RING + idx * 0x1000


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
        raise SystemExit(
            f"FAIL expected {len(read_names)} RG reads, parsed {len(values)}")
    return out, dict(zip(read_names, values))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", ""))
    ap.add_argument("--max-cycles", type=int, default=5000000)
    args = ap.parse_args()
    sim = args.sim or os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        print(f"SKIP: simulator not available at {sim} "
              "(set AURORA_SIM or run scripts/build_sim.sh)")
        return 77

    build = os.path.join(ROOT, "build", "copy")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(ROOT, "tests/programs/vecadd.s")
    image = os.path.join(build, "vecadd_copy.img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", os.path.join(build, "vecadd_copy.hex"), "--image", image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))

    sc, exp = build_script(build)
    script_path = os.path.join(build, "copy.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    out, regs = run_sim(sim, image, script_path,
                        [name for name, _addr in sc.reads],
                        args.max_cycles)

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    def check_dump(path: str, expect: bytes, what: str) -> None:
        got = open(path, "rb").read()
        need(got == expect, f"{what}: dump mismatch ({len(got)} vs "
                            f"{len(expect)} bytes)")

    # ------------------------------------------------------- word-exact dumps
    check_dump(os.path.join(build, "copy_phys_src.bin"), exp["src"],
               "physical source unchanged")
    check_dump(os.path.join(build, "copy_phys_dst1.bin"), exp["dst1"],
               "physical COPY")
    check_dump(os.path.join(build, "copy_phys_dst2.bin"), exp["dst2"],
               "physical word FILL")
    check_dump(os.path.join(build, "copy_phys_dst3.bin"), exp["dst3"],
               "physical byte FILL")
    check_dump(os.path.join(build, "copy_phys_dst4.bin"), exp["dst4"],
               "physical line-crossing COPY")
    check_dump(os.path.join(build, "copy_phys_dst6.bin"), exp["dst6"],
               "packet COPY/FILL")
    check_dump(os.path.join(build, "copy_phys_dst5.bin"), exp["dst5"],
               "repaired overlap COPY")
    vm_src = bytes((i * 19 + 0x21) & 0xFF for i in range(0x100))
    check_dump(os.path.join(build, "copy_vm_src.bin"), vm_src,
               "CP-VM translated source unchanged")
    check_dump(os.path.join(build, "copy_vm_dst.bin"), exp["vm_dst"],
               "CP-VM translated cross-page COPY")
    check_dump(os.path.join(build, "copy_vm_fill.bin"), exp["vm_fill"],
               "CP-VM translated cross-page FILL")

    # ---------------------------------------------------- status/evidence
    need(regs["c0_head"] == 0x50 and regs["c0_fault"] == 0 and
         regs["c0_fence"] == 0xB0,
         f"ctx0 legacy status head=0x{regs['c0_head']:x} "
         f"fault=0x{regs['c0_fault']:x} fence=0x{regs['c0_fence']:x}")
    need((regs["c0_status"] & 0x7) == 0x4,
         f"ctx0 status busy/fault clear + enable=0x{regs['c0_status']:x}")
    need(regs["c1_head"] == 0x20 and regs["c1_fault"] == 0 and
         regs["c1_fence"] == 0xB1 and regs["c1_mode"] == 1,
         "ctx1 packet status/head/fence/mode")
    need(regs["pkt_opcodes"] == 0x3FFF,
         f"CP_PKT_OPCODES=0x{regs['pkt_opcodes']:x}, expected 0x3fff")
    need(regs["c1_pkt_packets"] >= 2 and regs["c1_pkt_payloads"] >= 6,
         "packet counters did not count COPY/FILL packets")
    need(regs["c2_head"] == 0x20 and regs["c2_fault"] == 0 and
         regs["c2_fence"] == 0xCC,
         "ctx2 translated status/head/fence")
    need(regs["c2_vm_req"] > 0 and regs["c2_vm_walks"] >= 2 and
         regs["c2_vm_walk_lines"] > 0 and regs["c2_vm_faults"] == 0,
         "ctx2 CP-VM counters (translated COPY/FILL)")

    # source-range fault: code 0x58, opcode COPY, out-of-space src, load
    need(regs["c3a_fault"] == ce.FAULT_COPY_BAD_ARG,
         f"ctx3a fault=0x{regs['c3a_fault']:x}, expected 0x58")
    need(regs["c3a_head"] == 0, "ctx3a fault moved head")
    need(regs["c3a_opcode"] == ce.OPCODE_COPY, "ctx3a evidence opcode")
    need(regs["c3a_addr_lo"] == 0xFFFFFFFC and regs["c3a_addr_hi"] == 0xFF,
         f"ctx3a evidence addr=0x{regs['c3a_addr_hi']:x}{regs['c3a_addr_lo']:08x}")
    need(((regs["c3a_info"] >> 15) & 0x3) == 1,
         f"ctx3a evidence access={((regs['c3a_info'] >> 15) & 0x3)}")
    need(regs["copy_faults_a"] == 1 and
         (regs["copy_last_fault_a"] & 0xFF) == ce.FAULT_COPY_BAD_ARG,
         "copy stats for source-range fault")

    # strict no-overlap policy fault: code 0x59, opcode COPY, dst, store side
    need(regs["c3b_fault"] == ce.FAULT_COPY_OVERLAP,
         f"ctx3b fault=0x{regs['c3b_fault']:x}, expected 0x59")
    need(regs["c3b_head"] == 0, "ctx3b overlap fault moved head")
    need(regs["c3b_opcode"] == ce.OPCODE_COPY, "ctx3b evidence opcode")
    need(regs["c3b_addr_lo"] == SRC + 0x10 and regs["c3b_addr_hi"] == 0,
         f"ctx3b evidence addr=0x{regs['c3b_addr_hi']:x}{regs['c3b_addr_lo']:08x}")
    need(((regs["c3b_info"] >> 15) & 0x3) == 2,
         f"ctx3b evidence access={((regs['c3b_info'] >> 15) & 0x3)}")
    need((regs["c3b_status"] & 0x1) == 0 and
         (regs["c3b_status"] & 0x2) != 0 and
         (regs["c3b_status"] & 0x8) != 0,
         f"ctx3b status busy/fault/pending=0x{regs['c3b_status']:x}")
    need(regs["copy_faults_b"] == 2, "copy faults count after overlap")
    need((regs["copy_last_fault_b"] & 0xFF) == ce.FAULT_COPY_OVERLAP and
         ((regs["copy_last_fault_b"] >> 8) & 0xFF) == ce.OPCODE_COPY and
         ((regs["copy_last_fault_b"] >> 16) & 0xF) == 3 and
         ((regs["copy_last_fault_b"] >> 20) & 0x3) == 2,
         f"copy lastFault packed=0x{regs['copy_last_fault_b']:x}")
    need(regs["copy_last_fault_addr_lo_b"] == SRC + 0x10 and
         regs["copy_last_fault_addr_hi_b"] == 0,
         "copy last fault address (overlap dst)")

    # clearFault resume at the repaired descriptor
    need(regs["c3b_rec_fault"] == 0 and regs["c3b_rec_head"] == 0x10 and
         regs["c3b_rec_fence"] == 0xDD and regs["c3b_rec_info"] == 0,
         "ctx3b clearFault recovery state")

    # final global COPY evidence
    need(regs["copy_cmds"] == 10,
         f"COPY_CMDS={regs['copy_cmds']}, expected 10")
    need(regs["copy_bytes_copied"] == 0x384,
         f"COPY_BYTES_COPIED=0x{regs['copy_bytes_copied']:x}, expected 0x384")
    need(regs["copy_bytes_filled"] == 0x18C,
         f"COPY_BYTES_FILLED=0x{regs['copy_bytes_filled']:x}, expected 0x18c")
    need(regs["copy_line_reads"] > 0 and regs["copy_line_writes"] > 0,
         "COPY line counters zero")
    need(regs["copy_faults"] == 2,
         f"COPY_FAULTS={regs['copy_faults']}, expected 2")
    need((regs["copy_status"] & 0x7) == 0x2,
         f"COPY_STATUS=0x{regs['copy_status']:x}: expected idle+last done")
    need(regs["copy_last_op_ctx"] == ((3 << 8) | ce.OPCODE_COPY),
         f"COPY_LAST_OP_CTX=0x{regs['copy_last_op_ctx']:x}")
    need(regs["copy_last_size"] == 0x40 and regs["copy_last_bytes"] == 0x40,
         "COPY last size/bytes")
    need(regs["copy_last_src_lo"] == SRC and regs["copy_last_src_hi"] == 0 and
         regs["copy_last_dst_lo"] == DST5 and regs["copy_last_dst_hi"] == 0,
         "COPY last src/dst addresses")
    need(regs["copy_last_pattern"] == 0 and regs["copy_last_mode"] == 0,
         "COPY last pattern/mode")
    need(regs["copy_last_fault"] ==
         (ce.FAULT_COPY_OVERLAP | (ce.OPCODE_COPY << 8) |
          (3 << 16) | (2 << 20)),
         f"COPY_LAST_FAULT=0x{regs['copy_last_fault']:x}")
    need(regs["copy_last_fault_addr_lo"] == SRC + 0x10 and
         regs["copy_last_fault_addr_hi"] == 0,
         "COPY last fault address")
    need(regs["copy_last_cycles"] > 0 and
         regs["copy_last_lines_read"] > 0 and
         regs["copy_last_lines_written"] > 0,
         "COPY last cycles/line counters")
    need(regs["copy_reserved0"] == 0 and regs["copy_reserved1"] == 0,
         "COPY reserved rows nonzero")

    print(f"PASS copy: cmds={regs['copy_cmds']} "
          f"copied=0x{regs['copy_bytes_copied']:x} "
          f"filled=0x{regs['copy_bytes_filled']:x} "
          f"line_reads={regs['copy_line_reads']} "
          f"line_writes={regs['copy_line_writes']} "
          f"faults={regs['copy_faults']} "
          f"pkt_opcodes=0x{regs['pkt_opcodes']:x} "
          f"vm_req={regs['c2_vm_req']} vm_walks={regs['c2_vm_walks']} "
          f"fault=0x{regs['c3b_fault']:x} recovered_head="
          f"0x{regs['c3b_rec_head']:x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
