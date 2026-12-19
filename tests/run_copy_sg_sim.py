#!/usr/bin/env python3
"""A5c COPY/FILL full-RTL system test: byte granularity, memmove, lists, CP-VM.

Runs the Verilator AuroraTop through a directed script and checks word-exact
dumps against the host ``copy_engine`` model:

* context 0 physical legacy ring: unaligned byte-granular COPY/FILL, word
  pattern phase on unaligned odd-length FILL, overlapping memmove COPY in both
  directions, 4-entry COPY/FILL scatter-gather lists, a 16-entry maximum list,
  ``COPY_LIST_*`` head/tail/count/status/bytes evidence and fence-after;
* context 1 packet-mode ring: type-3 COPY/FILL list packets and fence;
* context 2 CP-VM translated ring: per-entry translated list COPY, list entry
  source-translation fault (stop-at-fault with head=1/index=1) and CP-VM
  counters;
* context 3 physical negative matrix: list count/alignment/fields/range,
  entry total/range/overlap and strict intra-entry overlap faults with
  per-context and ``COPY_LIST_LAST_STATUS`` evidence.

Exits 77 (SKIP) when the simulator is absent (CTest ``copy_sg_rtl``).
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
CP_VM_WALKS = 0x160C
CP_VM_FAULTS = 0x1614
CP_PKT_OPCODES = 0x1644
CP_PKT_PACKETS = 0x164C
CP_PKT_FAULTS = 0x1654

COPY_STATUS = 0x1E00
COPY_CMDS = 0x1E04
COPY_BYTES_COPIED = 0x1E08
COPY_BYTES_FILLED = 0x1E0C
COPY_FAULTS = 0x1E18
COPY_LAST_SIZE = 0x1E20
COPY_LAST_MODE = 0x1E38
COPY_LIST_CMDS = 0x1E58
COPY_LIST_ENTRIES = 0x1E5C
COPY_LIST_LAST_COUNT = 0x1E60
COPY_LIST_LAST_HEAD = 0x1E64
COPY_LIST_LAST_TAIL = 0x1E68
COPY_LIST_LAST_STATUS = 0x1E6C
COPY_LIST_LAST_BYTES = 0x1E70

PTE_RWAD = 0x001 | 0x002 | 0x004 | 0x040 | 0x080

RING0 = 0x70000
RING1 = 0x70100
RING3 = 0x70200
DESC = 0x91000
SLIST = 0x92000
L16 = 0x92400
PLIST_C = 0x92800
PLIST_F = 0x92A00
NLIST = 0x92C00

SRCB = 0x80000
DSTB = 0x81000
FILL1 = 0x82000
FILL2 = 0x82400
MOVEU = 0x83000
MOVED = 0x84000
LSRC = 0x85000
LD0, LD1, LD2, LD3 = 0x86000, 0x86400, 0x86800, 0x86C00
LF0, LF1, LF2, LF3 = 0x87000, 0x87400, 0x87800, 0x87C00
L16SRC = 0x88000
L16DST = 0x8C000
LPDST0, LPDST1 = 0x8D000, 0x8D400

ROOT_T, L1_T, L0_T = 0x30000, 0x31000, 0x32000
VA_BASE = 0x40000000
PA_RING = 0x40000
PA_DESC = 0x41000
PA_SRC = 0x42000
PA_SRC2 = 0x43000
PA_DST = 0x44000
PA_DST2 = 0x45000
PA_DST3 = 0x46000

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLE_RE = re.compile(r"cycles=(\d+)")


class Script:
    def __init__(self):
        self.lines = []
        self.reads = []

    def w(self, addr, value):
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xffffffff:x}")

    def s(self, addr, value):
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xffffffff:x}")

    def s64(self, addr, value):
        self.s(addr, value & 0xFFFFFFFF)
        self.s(addr + 4, (value >> 32) & 0xFFFFFFFF)

    def stage(self, addr, data):
        assert addr % 4 == 0
        pad = (-len(data)) % 4
        padded = bytes(data) + bytes(pad)
        for i in range(0, len(padded), 4):
            self.s(addr + i, int.from_bytes(padded[i:i + 4], "little"))

    def wait_eq(self, addr, mask, value, max_cycles=1000000):
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr, mask, value, max_cycles=1000000):
        self.lines.append(f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, name, addr):
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr, size, path):
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def text(self):
        return "\n".join(self.lines) + "\n"


def make_satp(root, asid):
    return (8 << 60) | ((asid & 0x1FF) << 44) | ((root >> 12) & 0xFFFFFFFFFF)


def put_leaf(sc, table, idx, pa, flags=PTE_RWAD):
    sc.s64(table + 8 * idx, ((pa >> 12) << 10) | flags)


def put_desc(sc, addr, src, dst, length, pattern=0, mode=0):
    sc.stage(addr, ce.encode_descriptor(src, dst, length, pattern, mode))


def put_list_desc(sc, addr, list_addr, count):
    sc.stage(addr, ce.encode_list_descriptor(list_addr, count))


def put_entry(sc, base, idx, src, dst, length, pattern=0, mode=0):
    put_desc(sc, base + 64 * idx, src, dst, length, pattern, mode)


def put_cmd(sc, base, off, opcode, flags, size, payload):
    sc.s(base + off, opcode)
    sc.s(base + off + 4, (flags & 0xFFFF) | ((size & 0xFFFF) << 16))
    sc.s(base + off + 8, payload & 0xFFFFFFFF)
    sc.s(base + off + 12, (payload >> 32) & 0xFFFFFFFF)
    return off + 16


def put_pkt(sc, base, off, opcode, desc, flags=0):
    words = pb.copy(desc, flags) if opcode == pb.PKT_COPY else \
        pb.fill(desc, flags)
    for i, w in enumerate(words):
        sc.s(base + off + 4 * i, w)
    return off + 4 * len(words)


def config_ctx(sc, ctx, base, tail, root, asid, vmid, pt, packet, fence):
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
    sc.w(CP_CTX_PT_ENABLE, 1 if pt else 0)
    sc.w(CP_CTX_RING_MODE, 1 if packet else 0)
    sc.w(CP_CTX_FENCE_SEQ_LO, fence & 0xFFFFFFFF)
    sc.w(CP_CTX_FENCE_SEQ_HI, (fence >> 32) & 0xFFFFFFFF)
    sc.w(CP_CTX_TAIL, tail)


def build_script(out_dir):
    sc = Script()
    paths = {}
    exp = {}

    def stage_sentinel(addr, length, byte):
        data = bytes([byte]) * length
        sc.stage(addr, data)

    def dump(name, addr, size):
        p = os.path.join(out_dir, f"copy_sg_{name}.bin")
        paths[name] = p
        sc.dump(addr, size, p)

    # ------------------------------------------------------- staged data
    srcb = bytes((i * 37 + 11) & 0xFF for i in range(0x200))
    sc.stage(SRCB, srcb)
    stage_sentinel(DSTB - 0x10, 0x10 + 0x85 + 0x10, 0x55)
    stage_sentinel(FILL1 - 0x10, 0x10 + 0x45 + 0x10, 0x66)
    stage_sentinel(FILL2 - 0x10, 0x10 + 0x33 + 0x10, 0x77)
    moveu = bytes((i * 29 + 3) & 0xFF for i in range(0x400))
    moved = bytes((i * 31 + 7) & 0xFF for i in range(0x400))
    sc.stage(MOVEU, moveu)
    sc.stage(MOVED, moved)
    lsrc = bytes((i * 23 + 0x21) & 0xFF for i in range(0x400))
    sc.stage(LSRC, lsrc)
    for dst, sent in ((LD0, 0x33), (LD1, 0x44), (LD2, 0x55), (LD3, 0x66),
                      (LF0, 0x77), (LF1, 0x88), (LF2, 0x99), (LF3, 0xAA)):
        stage_sentinel(dst - 0x10, 0x10 + 0x80 + 0x10, sent)
    l16src = bytes((i * 13 + 5) & 0xFF for i in range(0x400))
    sc.stage(L16SRC, l16src)
    for i in range(16):
        sc.stage(L16DST + i * 0x40, bytes([0xBB]) * 0x40)
    for dst in (LPDST0, LPDST1):
        stage_sentinel(dst - 0x10, 0x10 + 0x80 + 0x10, 0xCC)
    # make LD2 a patterned region for the memmove list entry
    lsrc_move = bytes((i * 11 + 0x5A) & 0xFF for i in range(0x80))
    sc.stage(LD2, lsrc_move)

    # ------------------------------------------------- context 0 physical
    put_desc(sc, DESC + 0x000, SRCB + 3, DSTB + 5, 0x85)
    put_desc(sc, DESC + 0x040, 0, FILL1 + 3, 0x45, 0xDEADBEEF, 0)
    put_desc(sc, DESC + 0x080, 0, FILL2 + 2, 0x33, 0x000000A5, 1)
    put_desc(sc, DESC + 0x0C0, MOVEU + 0x40, MOVEU + 0x83, 0x155)
    put_desc(sc, DESC + 0x100, MOVED + 0x200, MOVED + 0x120, 0x180)
    # 4-entry COPY list
    put_entry(sc, SLIST, 0, LSRC + 3, LD0 + 3, 0x35)
    put_entry(sc, SLIST, 1, LSRC + 0x80, LD1 + 1, 0x45)
    put_entry(sc, SLIST, 2, LD2 + 0x20, LD2 + 0x31, 0x41)
    put_entry(sc, SLIST, 3, LSRC + 0x180, LD3 + 2, 0x25)
    put_list_desc(sc, DESC + 0x140, SLIST, 4)
    # 4-entry FILL list
    put_entry(sc, SLIST + 0x100, 0, 0, LF0 + 1, 0x35, 0xDEADBEEF, 0)
    put_entry(sc, SLIST + 0x100, 1, 0, LF1 + 2, 0x45, 0xA5, 1)
    put_entry(sc, SLIST + 0x100, 2, 0, LF2 + 3, 0x55, 0x11223344, 0)
    put_entry(sc, SLIST + 0x100, 3, 0, LF3, 4, 0xCAFEBABE, 0)
    put_list_desc(sc, DESC + 0x180, SLIST + 0x100, 4)
    # 16-entry maximum COPY list
    for i in range(16):
        put_entry(sc, L16, i, L16SRC + i * 0x40 + (i & 3),
                  L16DST + i * 0x40 + ((i * 2) & 3), 17)
    put_list_desc(sc, DESC + 0x1C0, L16, 16)

    off = 0
    for op, desca in ((ce.OPCODE_COPY, DESC + 0x000),
                      (ce.OPCODE_FILL, DESC + 0x040),
                      (ce.OPCODE_FILL, DESC + 0x080),
                      (ce.OPCODE_COPY, DESC + 0x0C0),
                      (ce.OPCODE_COPY, DESC + 0x100),
                      (ce.OPCODE_COPY, DESC + 0x140),
                      (ce.OPCODE_FILL, DESC + 0x180)):
        off = put_cmd(sc, RING0, off, op, 0, 64, desca)
    off = put_cmd(sc, RING0, off, ce.OPCODE_COPY, 1, 64, DESC + 0x1C0)
    assert off == 0x80
    config_ctx(sc, 0, RING0, off, 0, 1, 0x10, False, False, 0xE1)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, off, 4000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xE1, 4000000)
    sc.read("c0_head", CP_CTX_HEAD)
    sc.read("c0_fault", CP_CTX_FAULT)
    sc.read("c0_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("c0_list_cmds", COPY_LIST_CMDS)
    sc.read("c0_list_entries", COPY_LIST_ENTRIES)
    sc.read("c0_list_count", COPY_LIST_LAST_COUNT)
    sc.read("c0_list_head", COPY_LIST_LAST_HEAD)
    sc.read("c0_list_tail", COPY_LIST_LAST_TAIL)
    sc.read("c0_list_status", COPY_LIST_LAST_STATUS)
    sc.read("c0_list_bytes", COPY_LIST_LAST_BYTES)
    sc.read("c0_last_size", COPY_LAST_SIZE)
    sc.read("c0_last_mode", COPY_LAST_MODE)
    sc.w(CP_CTX_ENABLE, 0)
    dump("dstb", DSTB - 0x10, 0x10 + 0x85 + 0x10)
    dump("fill1", FILL1 - 0x10, 0x10 + 0x45 + 0x10)
    dump("fill2", FILL2 - 0x10, 0x10 + 0x33 + 0x10)
    dump("moveu", MOVEU, 0x400)
    dump("moved", MOVED, 0x400)
    dump("ld0", LD0 - 0x10, 0x10 + 0x80 + 0x10)
    dump("ld1", LD1 - 0x10, 0x10 + 0x80 + 0x10)
    dump("ld2", LD2 - 0x10, 0x10 + 0x80 + 0x10)
    dump("ld3", LD3 - 0x10, 0x10 + 0x80 + 0x10)
    dump("lf0", LF0 - 0x10, 0x10 + 0x80 + 0x10)
    dump("lf1", LF1 - 0x10, 0x10 + 0x80 + 0x10)
    dump("lf2", LF2 - 0x10, 0x10 + 0x80 + 0x10)
    dump("lf3", LF3 - 0x10, 0x10 + 0x80 + 0x10)
    dump("l16src", L16SRC, 0x400)
    dump("l16dst", L16DST, 0x400)

    exp["srcb"] = srcb
    exp["moveu"] = moveu
    exp["moved"] = moved
    exp["lsrc"] = lsrc
    exp["lsrc_move"] = lsrc_move
    exp["l16src"] = l16src

    # ------------------------------------------- context 1 packet list
    put_entry(sc, PLIST_C, 0, LSRC + 0x40, LPDST0 + 3, 0x31)
    put_entry(sc, PLIST_C, 1, LSRC + 0xC0, LPDST0 + 0x43, 0x25)
    put_list_desc(sc, DESC + 0x200, PLIST_C, 2)
    put_entry(sc, PLIST_F, 0, 0, LPDST1 + 1, 0x35, 0xBEEFCAFE, 0)
    put_entry(sc, PLIST_F, 1, 0, LPDST1 + 0x43, 0x25, 0x5A, 1)
    put_list_desc(sc, DESC + 0x240, PLIST_F, 2)
    poff = 0
    poff = put_pkt(sc, RING1, poff, pb.PKT_COPY, DESC + 0x200, 0)
    poff = put_pkt(sc, RING1, poff, pb.PKT_FILL, DESC + 0x240, 1)
    assert poff == 0x20
    config_ctx(sc, 1, RING1, poff, 0, 2, 0x20, False, True, 0xE2)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, poff, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xE2, 2000000)
    sc.read("c1_head", CP_CTX_HEAD)
    sc.read("c1_fault", CP_CTX_FAULT)
    sc.read("c1_packets", CP_PKT_PACKETS)
    sc.read("c1_pkt_faults", CP_PKT_FAULTS)
    sc.read("c1_list_count", COPY_LIST_LAST_COUNT)
    sc.read("c1_list_head", COPY_LIST_LAST_HEAD)
    sc.read("c1_list_bytes", COPY_LIST_LAST_BYTES)
    sc.w(CP_CTX_ENABLE, 0)
    dump("lpdst0", LPDST0 - 0x10, 0x10 + 0x80 + 0x10)
    dump("lpdst1", LPDST1 - 0x10, 0x10 + 0x80 + 0x10)

    # ----------------------------------------- context 2 CP-VM translated list
    sc.s64(ROOT_T + 8, ((L1_T >> 12) << 10) | 0x1)
    sc.s64(L1_T, ((L0_T >> 12) << 10) | 0x1)
    for idx in range(8):
        put_leaf(sc, L0_T, idx, PA_RING + idx * 0x1000)
    vm_src0 = bytes((i * 41 + 0x11) & 0xFF for i in range(0x160))
    vm_src1 = bytes((i * 47 + 0x31) & 0xFF for i in range(0x160))
    sc.stage(PA_SRC + 0xFC0, vm_src0[:0x140])
    sc.stage(PA_SRC2 + 0x80, vm_src1[:0x100])
    stage_sentinel(PA_DST + 0xFB0, 0x10 + 0x45 + 0x10, 0x5A)
    stage_sentinel(PA_DST2 + 0x7F0, 0x10 + 0x55 + 0x10, 0x5B)
    va_ring = VA_BASE
    va_desc = VA_BASE + 0x1000
    va_list = VA_BASE + 0x1200
    put_entry(sc, PA_DESC + 0x200, 0, VA_BASE + 0x2FC0,
              VA_BASE + 0x4FC0, 0x45)
    put_entry(sc, PA_DESC + 0x200, 1, VA_BASE + 0x3080,
              VA_BASE + 0x5800, 0x55)
    put_list_desc(sc, PA_DESC + 0x100, va_list, 2)
    put_cmd(sc, PA_RING, 0, ce.OPCODE_COPY, 1, 64, va_desc + 0x100)
    config_ctx(sc, 2, va_ring, 0x10, ROOT_T, 7, 0x42, True, False, 0xE3)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x10, 3000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xE3, 3000000)
    sc.read("c2_head", CP_CTX_HEAD)
    sc.read("c2_fault", CP_CTX_FAULT)
    sc.read("c2_list_count", COPY_LIST_LAST_COUNT)
    sc.read("c2_list_head", COPY_LIST_LAST_HEAD)
    sc.read("c2_list_tail", COPY_LIST_LAST_TAIL)
    sc.read("c2_list_bytes", COPY_LIST_LAST_BYTES)
    sc.read("c2_list_status", COPY_LIST_LAST_STATUS)
    sc.read("c2_vm_req", CP_VM_REQUESTS)
    sc.read("c2_vm_walks", CP_VM_WALKS)
    sc.read("c2_vm_faults", CP_VM_FAULTS)
    sc.w(CP_CTX_ENABLE, 0)
    dump("vm_dst0", PA_DST + 0xFB0, 0x10 + 0x45 + 0x10)
    dump("vm_dst1", PA_DST2 + 0x7F0, 0x10 + 0x55 + 0x10)
    exp["vm_src0"] = vm_src0
    exp["vm_src1"] = vm_src1

    # CP-VM list stop-at-fault: entry 0 completes; entry 1 source unmapped.
    put_entry(sc, PA_DESC + 0x400, 0, VA_BASE + 0x3080,
              VA_BASE + 0x6200, 0x21)
    put_entry(sc, PA_DESC + 0x400, 1, VA_BASE + 0x8000,
              VA_BASE + 0x6400, 0x11)
    put_list_desc(sc, PA_DESC + 0x300, VA_BASE + 0x1400, 2)
    put_cmd(sc, PA_RING, 0, ce.OPCODE_COPY, 0, 64, va_desc + 0x300)
    sc.w(CP_CTX_SEL, 2)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.w(CP_CTX_RESET, 1)
    stage_sentinel(PA_DST3 + 0x400, 0x100, 0x5C)
    sc.w(CP_CTX_TAIL, 0x10)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, ce.FAULT_COPY_VM_SRC, 3000000)
    sc.read("c2f_fault", CP_CTX_FAULT)
    sc.read("c2f_head", CP_CTX_HEAD)
    sc.read("c2f_opcode", CP_CTX_FAULT_OPCODE)
    sc.read("c2f_addr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("c2f_addr_hi", CP_CTX_FAULT_ADDR_HI)
    sc.read("c2f_info", CP_CTX_FAULT_INFO)
    sc.read("c2f_list_count", COPY_LIST_LAST_COUNT)
    sc.read("c2f_list_head", COPY_LIST_LAST_HEAD)
    sc.read("c2f_list_tail", COPY_LIST_LAST_TAIL)
    sc.read("c2f_list_status", COPY_LIST_LAST_STATUS)
    sc.read("c2f_list_bytes", COPY_LIST_LAST_BYTES)
    sc.w(CP_CTX_ENABLE, 0)
    dump("vmf_dst0", PA_DST3 + 0x200, 0x21)
    dump("vmf_dst1", PA_DST3 + 0x400, 0x100)

    # --------------------------------------- context 3 physical negative matrix
    def stage_neg(addr, list_addr, count):
        put_list_desc(sc, DESC + 0x300, list_addr, count)
        put_cmd(sc, RING3, 0, ce.OPCODE_COPY, 0, 64, addr)

    # case A: count 17 -> 0x57 at descriptor
    stage_neg(DESC + 0x300, NLIST, 17)
    config_ctx(sc, 3, RING3, 0x10, 0, 3, 0x30, False, False, 0)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, ce.FAULT_COPY_BAD_DESC, 1000000)
    sc.read("na_fault", CP_CTX_FAULT)
    sc.read("na_head", CP_CTX_HEAD)
    sc.read("na_addr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("na_addr_hi", CP_CTX_FAULT_ADDR_HI)
    sc.read("na_count", COPY_LIST_LAST_COUNT)
    sc.read("na_status", COPY_LIST_LAST_STATUS)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_RESET, 1)

    # case B: second entry dest overlaps first -> 0x59 at second entry dst
    put_entry(sc, NLIST, 0, SRCB, 0x8E000, 0x40)
    put_entry(sc, NLIST, 1, SRCB + 0x100, 0x8E020, 0x40)
    stage_neg(DESC + 0x300, NLIST, 2)
    config_ctx(sc, 3, RING3, 0x10, 0, 3, 0x30, False, False, 0)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, ce.FAULT_COPY_OVERLAP, 1000000)
    sc.read("nb_fault", CP_CTX_FAULT)
    sc.read("nb_head", CP_CTX_HEAD)
    sc.read("nb_opcode", CP_CTX_FAULT_OPCODE)
    sc.read("nb_addr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("nb_addr_hi", CP_CTX_FAULT_ADDR_HI)
    sc.read("nb_info", CP_CTX_FAULT_INFO)
    sc.read("nb_count", COPY_LIST_LAST_COUNT)
    sc.read("nb_list_head", COPY_LIST_LAST_HEAD)
    sc.read("nb_list_tail", COPY_LIST_LAST_TAIL)
    sc.read("nb_status", COPY_LIST_LAST_STATUS)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_RESET, 1)

    # case C: total length > 64 KiB in second entry -> 0x58
    put_entry(sc, NLIST, 0, SRCB, 0x8E000, 0x10000)
    put_entry(sc, NLIST, 1, SRCB, 0x8F000, 1)
    stage_neg(DESC + 0x300, NLIST, 2)
    config_ctx(sc, 3, RING3, 0x10, 0, 3, 0x30, False, False, 0)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, ce.FAULT_COPY_BAD_ARG, 1000000)
    sc.read("nc_fault", CP_CTX_FAULT)
    sc.read("nc_head", CP_CTX_HEAD)
    sc.read("nc_addr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("nc_addr_hi", CP_CTX_FAULT_ADDR_HI)
    sc.read("nc_status", COPY_LIST_LAST_STATUS)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_RESET, 1)

    sc.read("copy_cmds", COPY_CMDS)
    sc.read("copy_copied", COPY_BYTES_COPIED)
    sc.read("copy_filled", COPY_BYTES_FILLED)
    sc.read("copy_faults", COPY_FAULTS)
    sc.read("copy_status", COPY_STATUS)
    sc.lines += ["E"]
    sp = os.path.join(out_dir, "copy_sg.script")
    with open(sp, "w", encoding="utf-8") as f:
        f.write(sc.text())
    return sp, sc.reads, paths, exp


def run_sim(sim, image, script, reads, max_cycles):
    proc = subprocess.run([sim, "--image", image, "--script", script,
                           "--max-cycles", str(max_cycles)],
                          capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(reads):
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL expected {len(reads)} RG reads, parsed {len(vals)}")
    return out, dict(zip([n for n, _a in reads], vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", ""))
    ap.add_argument("--max-cycles", type=int, default=12000000)
    args = ap.parse_args()
    sim = args.sim or os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        print(f"SKIP: simulator not available at {sim}")
        return 77
    build = os.path.join(ROOT, "build", "copy_sg")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(ROOT, "tests/programs/vecadd.s")
    image = os.path.join(build, "vecadd_copy_sg.img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", os.path.join(build, "vecadd_copy_sg.hex"), "--image", image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))
    script, reads, paths, exp = build_script(build)
    out, regs = run_sim(sim, image, script, reads, args.max_cycles)

    def need(cond, msg):
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    def dump(name):
        return open(paths[name], "rb").read()

    def check(name, expect):
        got = dump(name)
        need(got == expect,
             f"{name} dump mismatch: first diff at "
             f"{next((i for i,(a,b) in enumerate(zip(got,expect)) if a!=b), -1)}")

    # --------- physical outputs
    expd = bytearray([0x55]) * (0x10 + 0x85 + 0x10)
    expd[0x10 + 5:0x10 + 5 + 0x85] = exp["srcb"][3:3 + 0x85]
    check("dstb", bytes(expd))
    expf1 = bytearray([0x66]) * (0x10 + 0x45 + 0x10)
    wp = (0xDEADBEEF).to_bytes(4, "little")
    for i in range(0x45):
        expf1[0x10 + 3 + i] = wp[i & 3]
    check("fill1", bytes(expf1))
    expf2 = bytearray([0x77]) * (0x10 + 0x33 + 0x10)
    for i in range(0x33):
        expf2[0x10 + 2 + i] = 0xA5
    check("fill2", bytes(expf2))
    mu = bytearray(exp["moveu"])
    mu[0x83:0x83 + 0x155] = mu[0x40:0x40 + 0x155]
    check("moveu", bytes(mu))
    md = bytearray(exp["moved"])
    md[0x120:0x120 + 0x180] = md[0x200:0x200 + 0x180]
    check("moved", bytes(md))
    # list COPY entries
    for name, dst, src_off, ln, doff, sent in (
            ("ld0", LD0, 3, 0x35, 3, 0x33),
            ("ld1", LD1, 0x80, 0x45, 1, 0x44),
            ("ld3", LD3, 0x180, 0x25, 2, 0x66)):
        e = bytearray([sent]) * (0x10 + 0x80 + 0x10)
        e[0x10 + doff:0x10 + doff + ln] = exp["lsrc"][src_off:src_off + ln]
        check(name, bytes(e))
    e = bytearray([0x55]) * (0x10 + 0x80 + 0x10)
    lm = bytearray(0x80)
    lsrc_move = exp["lsrc_move"]
    lm[:] = lsrc_move
    lm[0x31:0x31 + 0x41] = lm[0x20:0x20 + 0x41]
    e[0x10:0x10 + 0x80] = lm
    check("ld2", bytes(e))
    # list FILL entries
    for name, dst, ln, pat, byte_fill, doff, sent in (
            ("lf0", LF0, 0x35, 0xDEADBEEF, False, 1, 0x77),
            ("lf1", LF1, 0x45, 0xA5, True, 2, 0x88),
            ("lf2", LF2, 0x55, 0x11223344, False, 3, 0x99),
            ("lf3", LF3, 4, 0xCAFEBABE, False, 0, 0xAA)):
        e = bytearray([sent]) * (0x10 + 0x80 + 0x10)
        base = bytes([pat & 0xFF]) * ln if byte_fill else \
            ((pat & 0xFFFFFFFF).to_bytes(4, "little") * ((ln + 3) // 4))[:ln]
        e[0x10 + doff:0x10 + doff + ln] = base[:ln]
        check(name, bytes(e))
    # 16-entry list
    l16 = bytearray([0xBB]) * 0x400
    for i in range(16):
        off = i * 0x40 + ((i * 2) & 3)
        so = i * 0x40 + (i & 3)
        l16[off:off + 17] = exp["l16src"][so:so + 17]
    check("l16dst", bytes(l16))
    check("l16src", exp["l16src"])
    need(regs["c0_head"] == 0x80 and regs["c0_fault"] == 0 and
         regs["c0_fence"] == 0xE1, "ctx0 head/fault/fence")
    need(regs["c0_list_cmds"] == 3 and regs["c0_list_entries"] == 24,
         "ctx0 list counters")
    need(regs["c0_list_count"] == 16 and regs["c0_list_head"] == 16 and
         regs["c0_list_tail"] == 16 and
         (regs["c0_list_status"] & 0xFF) == 3 and
         ((regs["c0_list_status"] >> 8) & 0xFF) == 15 and
         regs["c0_list_bytes"] == 16 * 17,
         "ctx0 last list evidence")
    need(regs["c0_last_size"] == 16 * 17 and
         (regs["c0_last_mode"] & ce.MODE_LIST) != 0,
         "ctx0 last list size/mode")

    # --------- packet list outputs
    e0 = bytearray([0xCC]) * (0x10 + 0x80 + 0x10)
    e0[0x10 + 3:0x10 + 3 + 0x31] = exp["lsrc"][0x40:0x40 + 0x31]
    e0[0x10 + 0x43:0x10 + 0x43 + 0x25] = exp["lsrc"][0xC0:0xC0 + 0x25]
    check("lpdst0", bytes(e0))
    e1 = bytearray([0xCC]) * (0x10 + 0x80 + 0x10)
    wpf = (0xBEEFCAFE).to_bytes(4, "little")
    for i in range(0x35):
        e1[0x10 + 1 + i] = wpf[i & 3]
    for i in range(0x25):
        e1[0x10 + 0x43 + i] = 0x5A
    check("lpdst1", bytes(e1))
    need(regs["c1_head"] == 0x20 and regs["c1_fault"] == 0 and
         regs["c1_packets"] >= 2 and regs["c1_pkt_faults"] == 0,
         "ctx1 packet list status")
    need(regs["c1_list_count"] == 2 and regs["c1_list_head"] == 2 and
         regs["c1_list_bytes"] == 0x35 + 0x25, "ctx1 list evidence")

    # --------- CP-VM translated list
    v0 = bytearray([0x5A]) * (0x10 + 0x45 + 0x10)
    v0[0x10:0x10 + 0x45] = exp["vm_src0"][:0x45]
    check("vm_dst0", bytes(v0))
    v1 = bytearray([0x5B]) * (0x10 + 0x55 + 0x10)
    v1[0x10:0x10 + 0x55] = exp["vm_src1"][:0x55]
    check("vm_dst1", bytes(v1))
    need(regs["c2_head"] == 0x10 and regs["c2_fault"] == 0 and
         regs["c2_list_count"] == 2 and regs["c2_list_head"] == 2 and
         regs["c2_list_tail"] == 2 and
         (regs["c2_list_status"] & 0xFF) == 3 and
         regs["c2_list_bytes"] == 0x45 + 0x55,
         "ctx2 translated list evidence")
    need(regs["c2_vm_req"] > 0 and regs["c2_vm_walks"] >= 2 and
         regs["c2_vm_faults"] == 0, "ctx2 VM request/walk counters")
    need(regs["c2f_fault"] == ce.FAULT_COPY_VM_SRC and
         regs["c2f_head"] == 0 and regs["c2f_opcode"] == ce.OPCODE_COPY and
         regs["c2f_addr_lo"] == (VA_BASE + 0x8000) & 0xFFFFFFFF and
         regs["c2f_addr_hi"] == 0 and
         ((regs["c2f_info"] >> 15) & 0x3) == 1,
         "ctx2 stop-at-fault entry 1 evidence")
    need(regs["c2f_list_count"] == 2 and regs["c2f_list_head"] == 1 and
         regs["c2f_list_tail"] == 2 and
         (regs["c2f_list_status"] & 0xFF) == 5 and
         ((regs["c2f_list_status"] >> 8) & 0xFF) == 1 and
         ((regs["c2f_list_status"] >> 16) & 0xFF) == ce.FAULT_COPY_VM_SRC and
         regs["c2f_list_bytes"] == 0x21,
         "ctx2 stop-at-fault list status")
    e_vmf0 = exp["vm_src1"][:0x21]
    check("vmf_dst0", e_vmf0)
    check("vmf_dst1", bytes([0x5C]) * 0x100)

    # --------- negative list matrix
    need(regs["na_fault"] == ce.FAULT_COPY_BAD_DESC and
         regs["na_head"] == 0 and
         regs["na_addr_lo"] == (DESC + 0x300) and
         regs["na_addr_hi"] == 0 and regs["na_count"] == 17 and
         (regs["na_status"] & 0xFF) == 4 and
         ((regs["na_status"] >> 16) & 0xFF) == ce.FAULT_COPY_BAD_DESC,
         "list count fault evidence")
    need(regs["nb_fault"] == ce.FAULT_COPY_OVERLAP and
         regs["nb_head"] == 0 and regs["nb_opcode"] == ce.OPCODE_COPY and
         regs["nb_addr_lo"] == 0x8E020 and regs["nb_addr_hi"] == 0 and
         ((regs["nb_info"] >> 15) & 0x3) == 2,
         "list entry overlap fault evidence")
    need(regs["nb_count"] == 2 and regs["nb_list_head"] == 0 and
         regs["nb_list_tail"] == 1 and
         (regs["nb_status"] & 0xFF) == 4 and
         ((regs["nb_status"] >> 8) & 0xFF) == 1 and
         ((regs["nb_status"] >> 16) & 0xFF) == ce.FAULT_COPY_OVERLAP,
         "list entry overlap status evidence")
    need(regs["nc_fault"] == ce.FAULT_COPY_BAD_ARG and
         regs["nc_head"] == 0 and
         regs["nc_addr_lo"] == (NLIST + 64) and
         regs["nc_addr_hi"] == 0 and
         (regs["nc_status"] & 0xFF) == 4 and
         ((regs["nc_status"] >> 8) & 0xFF) == 1 and
         ((regs["nc_status"] >> 16) & 0xFF) == ce.FAULT_COPY_BAD_ARG,
         "list total-length fault evidence")

    # global counters: ctx0 5 single +3 lists, ctx1 2 lists, ctx2 1+1 list,
    # ctx3 3 validation faults.
    copied = 0x85 + 0x155 + 0x180 + (0x35 + 0x45 + 0x41 + 0x25) + 16 * 17 \
        + (0x31 + 0x25) + (0x45 + 0x55) + 0x21
    filled = 0x45 + 0x33 + (0x35 + 0x45 + 0x55 + 4) + (0x35 + 0x25)
    need(regs["copy_cmds"] == 12,
         f"COPY_CMDS={regs['copy_cmds']} expected 12")
    need(regs["copy_copied"] == copied,
         f"COPY_BYTES_COPIED={regs['copy_copied']:#x} expected {copied:#x}")
    need(regs["copy_filled"] == filled,
         f"COPY_BYTES_FILLED={regs['copy_filled']:#x} expected {filled:#x}")
    need(regs["copy_faults"] == 4,
         f"COPY_FAULTS={regs['copy_faults']} expected 4")
    need((regs["copy_status"] & 0x7) == 0x4,
         f"COPY_STATUS={regs['copy_status']:#x}")
    cyc = CYCLE_RE.search(out)
    cycles = int(cyc.group(1)) if cyc else -1
    print(f"PASS copy_sg: cycles={cycles} cmds={regs['copy_cmds']} "
          f"copied=0x{regs['copy_copied']:x} "
          f"filled=0x{regs['copy_filled']:x} "
          f"faults={regs['copy_faults']} "
          f"list_cmds={regs['c0_list_cmds']} "
          f"list_entries={regs['c0_list_entries']} "
          f"vm_req={regs['c2_vm_req']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
