#!/usr/bin/env python3
"""A2e directed simulator script: hardware completion-queue writer/DMA.

Boots the real MCU firmware in ``aurora_sim`` and drives it through the
simulator script (``MB`` mailbox, ``DB`` host doorbell MMIO, ``FW`` firmware
reload, ``RG`` host register reads, ``W`` host writes and ``D`` device-memory
dumps):

* exercises the new host HWCQ window (0x1a00..0x1a7f) validation: bad base
  alignment/high word/range, bad size and bad entry report precise
  code/source/field/address/data fault evidence and latch the fault/IRQ bits;
* applies a valid host-configured ring and enables the hardware engine; the
  firmware queue scheduler's completion, reset, fault, preemption and graphics
  events are then written by the RTL DMA path through the MCU aperture (not by
  firmware aperture stores), producing exact 32-byte little-endian records,
  tail/count/sequence/last-record updates and completion/fault IRQ status;
* verifies the host interrupt status bit (HWCQ_IRQ_STATUS, STATUS.IRQ_LINE,
  MCU_IRQ_STATUS bit 5) and W1C clear behavior;
* wipes the ring tail/count/sequence via the hardware command and restarts
  cleanly; reconfigures to a 64-byte entry stride with zero padding; aborts an
  in-flight record via wipe during busy and restarts cleanly;
* verifies a warm MCU reset clears the hardware engine state/config/evidence,
  and that the legacy mailbox/firmware path remains responsive.

Exits with code 77 (CTest SKIP) when the simulator is not built.
"""
import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from aurora_asm import assembler  # noqa: E402

DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
FW_BIN = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLE_RE = re.compile(r"cycles=(\d+)")

# Memory layout (same test programs as the A2d directed script).
CODE = 0x40000
VS_CODE = 0x50000
FS_CODE = 0x50800
VS_CONST = 0x51400
FS_CONST = 0x51480
VERTEX_IN = 0x51000
VERTEX_OUT = 0x52000
FRAG_BASE = 0x10000
DRAW_COLOR = 0x70000
COUNT_ADDR = 0x3000
VIEW = 16
FILL_COLOR = 0xFF00FF00

CQ_RING = 0x80000
CQ_RING2 = 0x80400
COMP_SPEC = 0xA0300
DRAW_SPEC = 0xA0380
Q4_SPEC = 0xA0400
QDESC_PRE = 0xA0100
QDESC_FAULT = 0xA0140

BAD_RING = 0xB0000
PRE_RING = 0xB0100
PRE_DESC = 0xB0200
COMP_RING = 0xB1000
COMP_DESC = 0xB1100
DRAW_RING = 0xB1200
DRAW_DESC = 0xB1400
Q4_RING = 0xB1600
Q4_DESC = 0xB1700

# Host window registers.
HWCQ_BASE = 0x1A00
HWCQ_CTL = 0x1A00
HWCQ_CMD = 0x1A04
HWCQ_CFG_BASE_LO = 0x1A08
HWCQ_CFG_BASE_HI = 0x1A0C
HWCQ_CFG_SIZE = 0x1A10
HWCQ_CFG_ENTRY_SIZE = 0x1A14
HWCQ_BASE_LO = 0x1A18
HWCQ_BASE_HI = 0x1A1C
HWCQ_SIZE = 0x1A20
HWCQ_ENTRY_SIZE = 0x1A24
HWCQ_STATUS = 0x1A28
HWCQ_TAIL = 0x1A2C
HWCQ_COUNT = 0x1A30
HWCQ_SEQ = 0x1A34
HWCQ_LAST_RECORD = 0x1A38
HWCQ_FAULTS = 0x1A3C
HWCQ_LAST_FAULT = 0x1A40
HWCQ_FAULT_ADDR_LO = 0x1A44
HWCQ_FAULT_ADDR_HI = 0x1A48
HWCQ_FAULT_DATA = 0x1A4C
HWCQ_IRQ_STATUS = 0x1A50
HWCQ_IRQ_MASK = 0x1A54
HWCQ_IRQ_CLEAR = 0x1A58
HWCQ_WRITES = 0x1A5C
HWCQ_LAST_CYCLES = 0x1A60
HWCQ_COMMITS = 0x1A64
HWCQ_CFG_COUNT = 0x1A68
HWCQ_ABORTS = 0x1A6C
MCU_IRQ_STATUS = 0x02DC
SCHED_QSTATE = 0x1698

MCU_CQ_MAGIC = 0xA2D0C001
MCU_QUEUE_ENGINE_GRAPHICS = 1
MCU_QUEUE_ENGINE_COMPUTE = 2


class Script:
    def __init__(self):
        self.lines = []
        self.reads = []

    def w(self, addr, val):
        self.lines.append(f"W 0x{addr:x} 0x{val & 0xffffffff:x}")

    def mb(self, op, arg=0, cycles=20000000):
        self.lines.append(f"MB 0x{op:x} 0x{arg:x} {cycles}")

    def db(self, mask, engine, owner):
        self.lines.append(f"DB 0x{mask:x} 0x{engine:x} 0x{owner:x}")

    def fw(self):
        self.lines.append(f"FW {FW_BIN}")

    def wait(self, addr, mask, val, cycles=2000000):
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{val:x} {cycles}")

    def wait_ge(self, addr, mask, val, cycles=2000000):
        self.lines.append(f"Y 0x{addr:x} 0x{mask:x} 0x{val:x} {cycles}")

    def reset_warm(self):
        self.w(0x02C0, 0x2)
        self.w(0x02C0, 0x1)
        self.wait(0x02C4, 0x2, 0x2, 300000)

    def read(self, name, addr):
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr, size, path):
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def text(self):
        return "\n".join(self.lines) + "\n"


def put32(img, off, val):
    struct.pack_into("<I", img, off, val & 0xFFFFFFFF)


def put64(img, off, val):
    struct.pack_into("<Q", img, off, val & 0xFFFFFFFFFFFFFFFF)


def put_text(img, base, words):
    for i, word in enumerate(words):
        put64(img, base + 8 * i, int(word))


def put_queue_desc(img, addr, qid, ring, size, tail, fence, prio, flags,
                   owner, satp_lo=0, satp_hi=0, vmid=0, engine=0):
    vals = [ring, 0, size, tail, fence, 0, qid, prio, flags, owner,
            satp_lo, satp_hi, vmid, engine]
    for i, v in enumerate(vals):
        put32(img, addr + 4 * i, v)


def put_cmd(img, ring, off, opcode, size, payload):
    put32(img, ring + off + 0x0, opcode)
    put32(img, ring + off + 0x4, (size & 0xFFFF) << 16)
    put32(img, ring + off + 0x8, payload)
    put32(img, ring + off + 0xC, 0)


def put_dispatch_fence_ring(img, ring, desc, fence):
    put_cmd(img, ring, 0x00, 1, 64, desc)
    put_cmd(img, ring, 0x10, 5, 0, fence)


def put_dispatch_desc(img, addr, code, entry, grid, block):
    put64(img, addr + 0x00, code)
    put32(img, addr + 0x0C, entry)
    put32(img, addr + 0x20, grid)
    put32(img, addr + 0x24, 1)
    put32(img, addr + 0x28, 1)
    put32(img, addr + 0x2C, block)
    put32(img, addr + 0x30, 1)
    put32(img, addr + 0x34, 1)


def put_pkt_spec(img, addr, vals):
    for i in range(31):
        put32(img, addr + 4 * i, vals.get(i, 0))


def build_image(path):
    grid = assembler.assemble_file(
        os.path.join(ROOT, "tests", "programs", "sched_grid.s"))
    vs = assembler.assemble_file(
        os.path.join(ROOT, "tests", "programs", "gfx_triangle_vs.s"))
    fs = assembler.assemble_file(
        os.path.join(ROOT, "tests", "programs", "gfx_triangle_fs.s"))
    img = bytearray(0x100000)
    put_text(img, CODE, grid.text_words)
    put_text(img, VS_CODE, vs.text_words)
    put_text(img, FS_CODE, fs.text_words)
    struct.pack_into("<6fII", img, VS_CONST, 0.5, -0.5, float(VIEW),
                     65536.0, 16777215.0, 1.0, VERTEX_IN, VERTEX_OUT)
    struct.pack_into("<I", img, FS_CONST, 1)
    for i, (x, y, z) in enumerate(((-0.8, -0.8, 0.0),
                                   (0.8, -0.8, 0.0),
                                   (0.0, 0.8, 0.0))):
        struct.pack_into("<ffIf", img, VERTEX_IN + 16 * i, x, y,
                         FILL_COLOR, z)

    put_pkt_spec(img, COMP_SPEC, {
        0: 1, 1: 0, 2: COMP_RING, 3: 0x100, 4: 0x701, 6: 2, 7: 0xA1,
        8: MCU_QUEUE_ENGINE_COMPUTE, 9: COMP_DESC, 11: CODE, 12: 0, 13: 0,
        14: 4, 15: 1, 16: 1, 17: 32, 18: 1, 19: 1,
    })
    put_pkt_spec(img, DRAW_SPEC, {
        0: 2, 1: 1, 2: DRAW_RING, 3: 0x100, 4: 0x702, 6: 2, 7: 0xA2,
        8: MCU_QUEUE_ENGINE_GRAPHICS, 9: DRAW_DESC, 11: VS_CODE,
        12: VS_CONST, 13: 1, 14: 1, 15: 1, 16: 3, 17: 1, 18: 1,
        19: 1, 20: VERTEX_OUT, 21: FRAG_BASE, 22: DRAW_COLOR,
        23: COUNT_ADDR, 24: FS_CODE, 25: FS_CONST, 26: 0xF << 6,
        27: VIEW, 28: VIEW, 29: 0, 30: 3,
    })
    put_pkt_spec(img, Q4_SPEC, {
        0: 1, 1: 4, 2: Q4_RING, 3: 0x100, 4: 0x705, 6: 2, 7: 0xB4,
        8: MCU_QUEUE_ENGINE_COMPUTE, 9: Q4_DESC, 11: CODE, 12: 0, 13: 0,
        14: 1, 15: 1, 16: 1, 17: 32, 18: 1, 19: 1,
    })

    put32(img, BAD_RING + 0, 3)  # reserved COPY opcode faults 0x40
    put_dispatch_desc(img, PRE_DESC, CODE, 0, 128, 32)
    put_dispatch_fence_ring(img, PRE_RING, PRE_DESC, 0x704)
    put_queue_desc(img, QDESC_PRE, 2, PRE_RING, 0x100, 0x20, 0x704, 2, 0,
                   0xA4, engine=MCU_QUEUE_ENGINE_COMPUTE)
    put_queue_desc(img, QDESC_FAULT, 3, BAD_RING, 0x100, 0x10, 0x703, 2, 0,
                   0xA3, engine=0)
    with open(path, "wb") as f:
        f.write(img)


def build_script(out_dir):
    sc = Script()
    out_comp = os.path.join(out_dir, "a2e_out_comp.bin")
    out_pre = os.path.join(out_dir, "a2e_out_pre.bin")
    out_q4 = os.path.join(out_dir, "a2e_out_q4.bin")
    color = os.path.join(out_dir, "a2e_color.bin")
    cq1 = os.path.join(out_dir, "a2e_cq_phase1.bin")
    cq2 = os.path.join(out_dir, "a2e_cq_phase2.bin")
    cq3 = os.path.join(out_dir, "a2e_cq_phase3.bin")
    cq4 = os.path.join(out_dir, "a2e_cq_phase4.bin")

    sc.lines += [
        "# A2e directed script: hardware completion-queue writer/DMA.",
        "X 0x02c4 0x2 0x2 2000000",
        "W 0x02c0 0x9",
    ]
    sc.mb(0x01, 0x1234ABCD)  # legacy mailbox ping
    sc.mb(0x45, 0x2)         # scheduler disable + clear stats
    sc.w(HWCQ_IRQ_MASK, 0x3)
    sc.read("irq_mask0", HWCQ_IRQ_MASK)

    # --- invalid host-window config validation and precise fault evidence ---
    # base misaligned (code 1, field 1)
    sc.w(HWCQ_CFG_BASE_LO, CQ_RING + 8)
    sc.w(HWCQ_CFG_BASE_HI, 0)
    sc.w(HWCQ_CFG_SIZE, 0x400)
    sc.w(HWCQ_CFG_ENTRY_SIZE, 32)
    sc.w(HWCQ_CMD, 0x1)
    sc.read("bad_base_status", HWCQ_STATUS)
    sc.read("bad_base_faults", HWCQ_FAULTS)
    sc.read("bad_base_last", HWCQ_LAST_FAULT)
    sc.read("bad_base_addr", HWCQ_FAULT_ADDR_LO)
    sc.read("bad_base_addr_hi", HWCQ_FAULT_ADDR_HI)
    sc.read("bad_base_data", HWCQ_FAULT_DATA)
    sc.read("bad_base_irq", HWCQ_IRQ_STATUS)
    sc.read("bad_base_mcu_irq", MCU_IRQ_STATUS)
    sc.w(HWCQ_IRQ_CLEAR, 0x2)
    sc.read("bad_base_irq_clr", HWCQ_IRQ_STATUS)
    sc.read("bad_base_status_clr", HWCQ_STATUS)

    # base high word nonzero (code 1, field 1)
    sc.w(HWCQ_CFG_BASE_LO, CQ_RING)
    sc.w(HWCQ_CFG_BASE_HI, 1)
    sc.w(HWCQ_CMD, 0x1)
    sc.read("bad_hi_status", HWCQ_STATUS)
    sc.read("bad_hi_faults", HWCQ_FAULTS)
    sc.read("bad_hi_last", HWCQ_LAST_FAULT)
    sc.read("bad_hi_addr", HWCQ_FAULT_ADDR_LO)
    sc.read("bad_hi_addr_hi", HWCQ_FAULT_ADDR_HI)
    sc.read("bad_hi_data", HWCQ_FAULT_DATA)
    sc.w(HWCQ_IRQ_CLEAR, 0x2)

    # bad size not a power of two in range (code 2, field 2)
    sc.w(HWCQ_CFG_BASE_HI, 0)
    sc.w(HWCQ_CFG_SIZE, 0x30)
    sc.w(HWCQ_CMD, 0x1)
    sc.read("bad_size_status", HWCQ_STATUS)
    sc.read("bad_size_faults", HWCQ_FAULTS)
    sc.read("bad_size_last", HWCQ_LAST_FAULT)
    sc.read("bad_size_data", HWCQ_FAULT_DATA)
    sc.w(HWCQ_IRQ_CLEAR, 0x2)

    # bad entry stride (code 3, field 3)
    sc.w(HWCQ_CFG_SIZE, 0x400)
    sc.w(HWCQ_CFG_ENTRY_SIZE, 48)
    sc.w(HWCQ_CMD, 0x1)
    sc.read("bad_entry_status", HWCQ_STATUS)
    sc.read("bad_entry_faults", HWCQ_FAULTS)
    sc.read("bad_entry_last", HWCQ_LAST_FAULT)
    sc.read("bad_entry_data", HWCQ_FAULT_DATA)
    sc.w(HWCQ_IRQ_CLEAR, 0x2)

    # base+size beyond the 256 MiB aperture (code 1, field 1)
    sc.w(HWCQ_CFG_BASE_LO, 0x0FFFFFC0)
    sc.w(HWCQ_CFG_BASE_HI, 0)
    sc.w(HWCQ_CFG_SIZE, 0x100)
    sc.w(HWCQ_CFG_ENTRY_SIZE, 32)
    sc.w(HWCQ_CMD, 0x1)
    sc.read("bad_range_status", HWCQ_STATUS)
    sc.read("bad_range_faults", HWCQ_FAULTS)
    sc.read("bad_range_last", HWCQ_LAST_FAULT)
    sc.read("bad_range_addr", HWCQ_FAULT_ADDR_LO)
    sc.read("bad_range_data", HWCQ_FAULT_DATA)
    sc.w(HWCQ_IRQ_CLEAR, 0x2)
    sc.read("bad_range_irq_clr", HWCQ_IRQ_STATUS)

    # valid apply: configured, fault cleared, counters reset, faults kept.
    sc.w(HWCQ_CFG_BASE_LO, CQ_RING)
    sc.w(HWCQ_CFG_BASE_HI, 0)
    sc.w(HWCQ_CFG_SIZE, 0x400)
    sc.w(HWCQ_CFG_ENTRY_SIZE, 32)
    sc.w(HWCQ_CMD, 0x1)
    sc.read("cfg_base", HWCQ_BASE_LO)
    sc.read("cfg_base_hi", HWCQ_BASE_HI)
    sc.read("cfg_size", HWCQ_SIZE)
    sc.read("cfg_entry", HWCQ_ENTRY_SIZE)
    sc.read("cfg_status", HWCQ_STATUS)
    sc.read("cfg_faults", HWCQ_FAULTS)
    sc.read("cfg_fault_latch", HWCQ_LAST_FAULT)
    sc.read("cfg_tail", HWCQ_TAIL)
    sc.read("cfg_count", HWCQ_COUNT)
    sc.read("cfg_seq", HWCQ_SEQ)
    sc.read("cfg_last_rec", HWCQ_LAST_RECORD)
    sc.read("cfg_irq", HWCQ_IRQ_STATUS)
    sc.read("cfg_cfg_count", HWCQ_CFG_COUNT)
    sc.w(HWCQ_CTL, 0x1)
    sc.read("enable_status", HWCQ_STATUS)

    # --- phase 1: 32-byte records through the hardware DMA path ---
    sc.mb(0x49, COMP_SPEC)   # q0 compute packet job -> READY
    sc.mb(0x45, 0x1)         # enable scheduler
    sc.wait(SCHED_QSTATE, 0xF, 0x5, 3000000)
    sc.dump(FRAG_BASE, 4 * 32 * 4, out_comp)
    sc.read("comp_tail", HWCQ_TAIL)
    sc.read("comp_count", HWCQ_COUNT)
    sc.read("comp_seq", HWCQ_SEQ)
    sc.read("comp_last_rec", HWCQ_LAST_RECORD)
    sc.read("comp_writes", HWCQ_WRITES)
    sc.read("comp_cycles", HWCQ_LAST_CYCLES)
    sc.read("comp_commits", HWCQ_COMMITS)
    sc.read("comp_status", HWCQ_STATUS)
    sc.read("comp_irq", HWCQ_IRQ_STATUS)
    sc.read("comp_mcu_irq", MCU_IRQ_STATUS)
    sc.w(HWCQ_IRQ_CLEAR, 0x3)
    sc.read("comp_irq_clr", HWCQ_IRQ_STATUS)
    sc.read("comp_status_clr", HWCQ_STATUS)

    # DONE queue reset -> reset record 1
    sc.mb(0x44, 0x0)
    sc.read("reset_tail", HWCQ_TAIL)
    sc.read("reset_count", HWCQ_COUNT)
    sc.read("reset_seq", HWCQ_SEQ)
    sc.read("reset_last_rec", HWCQ_LAST_RECORD)
    sc.read("reset_writes", HWCQ_WRITES)
    sc.w(HWCQ_IRQ_CLEAR, 0x3)

    # bad legacy ring q3 -> fault record 2
    sc.mb(0x40, QDESC_FAULT)
    sc.mb(0x41, 0x3)
    sc.wait(SCHED_QSTATE, 0xF000, 0x6000, 2000000)
    sc.read("fault_tail", HWCQ_TAIL)
    sc.read("fault_count", HWCQ_COUNT)
    sc.read("fault_seq", HWCQ_SEQ)
    sc.read("fault_last_rec", HWCQ_LAST_RECORD)
    sc.w(HWCQ_IRQ_CLEAR, 0x3)

    # 128-WG compute grid via doorbell -> preempt record 3, resume -> record 4
    sc.mb(0x40, QDESC_PRE)
    sc.w(0x1350, 0x0)
    sc.db(0x4, MCU_QUEUE_ENGINE_COMPUTE, 0xA4)
    sc.wait(SCHED_QSTATE, 0xF00, 0x300, 1000000)
    sc.wait_ge(0x14F8, 0xFFFFFFFF, 0x2, 2000000)
    sc.mb(0x42, 0x2)
    sc.wait(SCHED_QSTATE, 0xF00, 0x400, 2000000)
    sc.read("pre_tail", HWCQ_TAIL)
    sc.read("pre_count", HWCQ_COUNT)
    sc.read("pre_seq", HWCQ_SEQ)
    sc.read("pre_last_rec", HWCQ_LAST_RECORD)
    sc.w(HWCQ_IRQ_CLEAR, 0x3)
    sc.mb(0x47, 0x2)
    sc.wait(SCHED_QSTATE, 0xF00, 0x500, 4000000)
    sc.dump(FRAG_BASE, 128 * 32 * 4, out_pre)
    sc.read("resume_tail", HWCQ_TAIL)
    sc.read("resume_count", HWCQ_COUNT)
    sc.read("resume_seq", HWCQ_SEQ)
    sc.read("resume_last_rec", HWCQ_LAST_RECORD)
    sc.w(HWCQ_IRQ_CLEAR, 0x3)

    # graphics DRAW packet job q1 -> completion record 5
    sc.mb(0x49, DRAW_SPEC)
    sc.wait(SCHED_QSTATE, 0xF0, 0x50, 4000000)
    sc.dump(DRAW_COLOR, VIEW * VIEW * 4, color)
    sc.read("draw_tail", HWCQ_TAIL)
    sc.read("draw_count", HWCQ_COUNT)
    sc.read("draw_seq", HWCQ_SEQ)
    sc.read("draw_last_rec", HWCQ_LAST_RECORD)
    sc.read("draw_writes", HWCQ_WRITES)
    sc.read("draw_commits", HWCQ_COMMITS)
    sc.read("draw_irq", HWCQ_IRQ_STATUS)
    sc.read("draw_status", HWCQ_STATUS)
    sc.read("draw_mcu_irq", MCU_IRQ_STATUS)
    sc.dump(CQ_RING, 0x100, cq1)

    # --- phase 2: wipe ring state cleanly, restart, dump overwritten slot ---
    sc.w(HWCQ_IRQ_CLEAR, 0x3)
    sc.w(HWCQ_CMD, 0x2)  # wipe tail/count/seq/last-record/irq, keep config
    sc.read("wipe_status", HWCQ_STATUS)
    sc.read("wipe_tail", HWCQ_TAIL)
    sc.read("wipe_count", HWCQ_COUNT)
    sc.read("wipe_seq", HWCQ_SEQ)
    sc.read("wipe_last_rec", HWCQ_LAST_RECORD)
    sc.read("wipe_cfg_base", HWCQ_BASE_LO)
    sc.read("wipe_cfg_size", HWCQ_SIZE)
    sc.read("wipe_cfg_entry", HWCQ_ENTRY_SIZE)
    sc.read("wipe_faults", HWCQ_FAULTS)
    sc.mb(0x49, Q4_SPEC)
    sc.wait(SCHED_QSTATE, 0x000F0000, 0x00050000, 3000000)
    sc.dump(FRAG_BASE, 32 * 4, out_q4)
    sc.read("restart_tail", HWCQ_TAIL)
    sc.read("restart_count", HWCQ_COUNT)
    sc.read("restart_seq", HWCQ_SEQ)
    sc.read("restart_last_rec", HWCQ_LAST_RECORD)
    sc.read("restart_writes", HWCQ_WRITES)
    sc.read("restart_commits", HWCQ_COMMITS)
    sc.dump(CQ_RING, 0x20, cq2)

    # --- phase 3: reconfigure to 64-byte entries, zero padding ---
    sc.w(HWCQ_IRQ_CLEAR, 0x3)
    sc.w(HWCQ_CFG_BASE_LO, CQ_RING2)
    sc.w(HWCQ_CFG_BASE_HI, 0)
    sc.w(HWCQ_CFG_SIZE, 0x400)
    sc.w(HWCQ_CFG_ENTRY_SIZE, 64)
    sc.w(HWCQ_CMD, 0x1)
    sc.read("cfg2_base", HWCQ_BASE_LO)
    sc.read("cfg2_size", HWCQ_SIZE)
    sc.read("cfg2_entry", HWCQ_ENTRY_SIZE)
    sc.read("cfg2_status", HWCQ_STATUS)
    sc.read("cfg2_tail", HWCQ_TAIL)
    sc.read("cfg2_count", HWCQ_COUNT)
    sc.read("cfg2_seq", HWCQ_SEQ)
    sc.read("cfg2_cfg_count", HWCQ_CFG_COUNT)
    sc.read("cfg2_faults", HWCQ_FAULTS)
    sc.mb(0x49, Q4_SPEC)
    sc.wait(SCHED_QSTATE, 0x000F0000, 0x00050000, 3000000)
    sc.read("cq2_tail", HWCQ_TAIL)
    sc.read("cq2_count", HWCQ_COUNT)
    sc.read("cq2_seq", HWCQ_SEQ)
    sc.read("cq2_last_rec", HWCQ_LAST_RECORD)
    sc.read("cq2_writes", HWCQ_WRITES)
    sc.read("cq2_commits", HWCQ_COMMITS)
    sc.read("cq2_irq", HWCQ_IRQ_STATUS)
    sc.dump(CQ_RING2, 0x80, cq3)

    # --- phase 4: abort an in-flight record via wipe during busy ---
    sc.w(HWCQ_IRQ_CLEAR, 0x3)
    sc.mb(0x49, COMP_SPEC)
    sc.wait(HWCQ_STATUS, 0x4, 0x4, 8000000)
    sc.w(HWCQ_CMD, 0x2)  # wipe while busy -> abort cleanly
    sc.wait(HWCQ_STATUS, 0x4, 0x0, 200000)
    sc.read("abort_status", HWCQ_STATUS)
    sc.read("abort_tail", HWCQ_TAIL)
    sc.read("abort_count", HWCQ_COUNT)
    sc.read("abort_seq", HWCQ_SEQ)
    sc.read("abort_aborts", HWCQ_ABORTS)
    sc.read("abort_commits", HWCQ_COMMITS)
    sc.wait(SCHED_QSTATE, 0xF, 0x5, 4000000)
    sc.read("abort_irq", HWCQ_IRQ_STATUS)
    # Restart after the wipe/abort: tail restarts at 0 and commits.
    sc.mb(0x49, COMP_SPEC)
    sc.wait(SCHED_QSTATE, 0xF, 0x5, 4000000)
    sc.read("post_abort_tail", HWCQ_TAIL)
    sc.read("post_abort_count", HWCQ_COUNT)
    sc.read("post_abort_seq", HWCQ_SEQ)
    sc.read("post_abort_last_rec", HWCQ_LAST_RECORD)
    sc.read("post_abort_commits", HWCQ_COMMITS)
    sc.read("post_abort_writes", HWCQ_WRITES)
    sc.read("post_abort_aborts", HWCQ_ABORTS)
    sc.dump(CQ_RING2, 0x40, cq4)

    # --- phase 5: warm MCU reset clears hardware CQ state/evidence ---
    sc.reset_warm()
    sc.read("post_reset_ctl", HWCQ_CTL)
    sc.read("post_reset_status", HWCQ_STATUS)
    sc.read("post_reset_cfg_base", HWCQ_CFG_BASE_LO)
    sc.read("post_reset_cfg_size", HWCQ_CFG_SIZE)
    sc.read("post_reset_cfg_entry", HWCQ_CFG_ENTRY_SIZE)
    sc.read("post_reset_base", HWCQ_BASE_LO)
    sc.read("post_reset_size", HWCQ_SIZE)
    sc.read("post_reset_entry", HWCQ_ENTRY_SIZE)
    sc.read("post_reset_tail", HWCQ_TAIL)
    sc.read("post_reset_count", HWCQ_COUNT)
    sc.read("post_reset_seq", HWCQ_SEQ)
    sc.read("post_reset_last_rec", HWCQ_LAST_RECORD)
    sc.read("post_reset_faults", HWCQ_FAULTS)
    sc.read("post_reset_last_fault", HWCQ_LAST_FAULT)
    sc.read("post_reset_irq", HWCQ_IRQ_STATUS)
    sc.read("post_reset_irq_mask", HWCQ_IRQ_MASK)
    sc.read("post_reset_writes", HWCQ_WRITES)
    sc.read("post_reset_commits", HWCQ_COMMITS)
    sc.read("post_reset_cfg_count", HWCQ_CFG_COUNT)
    sc.read("post_reset_aborts", HWCQ_ABORTS)
    sc.read("post_reset_mcu_irq", MCU_IRQ_STATUS)
    sc.w(0x02C0, 0x9)  # re-enable MCU/CP ownership after warm reset
    sc.mb(0x01, 0xA2E0A2E0)
    sc.lines += ["E"]
    path = os.path.join(out_dir, "a2e_hwcq.script")
    with open(path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    return (path, sc.reads, out_comp, out_pre, out_q4, color, cq1, cq2,
            cq3, cq4)


def rec(data, idx, base=0, entry=32):
    off = base + idx * entry
    return [struct.unpack_from("<I", data, off + 4 * i)[0] for i in range(8)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", DEFAULT_SIM))
    ap.add_argument("--max-cycles", default="80000000")
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        print(f"SKIP: simulator not available at {args.sim}")
        return 77
    fw_src = os.path.join(ROOT, "sw", "gpu-fw")
    stale = not os.path.isfile(FW_BIN)
    if not stale:
        mt = os.path.getmtime(FW_BIN)
        for dirpath, _dn, files in os.walk(fw_src):
            for name in files:
                if os.path.getmtime(os.path.join(dirpath, name)) > mt:
                    stale = True
    if stale:
        subprocess.run(["bash", os.path.join(ROOT, "scripts", "build_gpu_fw.sh")],
                       check=True, cwd=ROOT)
    out_dir = os.path.join(ROOT, "build", "a2e")
    os.makedirs(out_dir, exist_ok=True)
    image_path = os.path.join(out_dir, "a2e_hwcq.img")
    build_image(image_path)
    (script, reads, out_comp, out_pre, out_q4, color, cq1, cq2,
     cq3, cq4) = build_script(out_dir)
    cmd = [args.sim, "--image", image_path, "--gpu-fw", FW_BIN,
           "--script", script, "--max-cycles", args.max_cycles]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        print(f"FAIL simulator exited {proc.returncode}", file=sys.stderr)
        return 1
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(reads):
        sys.stderr.write(out)
        print(f"FAIL expected {len(reads)} RG reads, got {len(vals)}",
              file=sys.stderr)
        return 1
    regs = dict(zip([n for n, _a in reads], vals))

    def need(cond, msg):
        if not cond:
            sys.stderr.write(out)
            print(f"FAIL {msg}", file=sys.stderr)
            raise SystemExit(1)

    # Mailbox legacy/final pings.
    need(re.search(r"mcu op=0x1 arg=0x1234abcd reply=0x1234abcd status=0x0",
                   out), "initial legacy mailbox ping")
    need(re.search(r"mcu op=0x1 arg=0xa2e0a2e0 reply=0xa2e0a2e0 status=0x0",
                   out), "final legacy mailbox ping")

    # --- host-window config fault evidence ---
    need(regs["irq_mask0"] == 3, "IRQ mask readback")
    need(regs["bad_base_status"] == 0xA8 and
         regs["bad_base_faults"] == 1 and
         regs["bad_base_last"] == 0x00010001 and
         regs["bad_base_addr"] == CQ_RING + 8 and
         regs["bad_base_addr_hi"] == 0 and
         regs["bad_base_data"] == CQ_RING + 8 and
         regs["bad_base_irq"] == 0x2 and
         (regs["bad_base_mcu_irq"] & 0x20) != 0,
         f"bad base evidence {regs['bad_base_status']:#x}/"
         f"{regs['bad_base_last']:#x}")
    need(regs["bad_base_irq_clr"] == 0 and
         regs["bad_base_status_clr"] == 0x8,
         "IRQ W1C clear keeps fault latch")
    need(regs["bad_hi_status"] == 0xA8 and
         regs["bad_hi_faults"] == 2 and
         regs["bad_hi_last"] == 0x00010001 and
         regs["bad_hi_addr"] == CQ_RING and
         regs["bad_hi_addr_hi"] == 1 and
         regs["bad_hi_data"] == CQ_RING,
         f"bad base-hi evidence {regs['bad_hi_last']:#x}")
    need(regs["bad_size_status"] == 0xA8 and
         regs["bad_size_faults"] == 3 and
         regs["bad_size_last"] == 0x00020002 and
         regs["bad_size_data"] == 0x30,
         "bad size evidence")
    need(regs["bad_entry_status"] == 0xA8 and
         regs["bad_entry_faults"] == 4 and
         regs["bad_entry_last"] == 0x00030003 and
         regs["bad_entry_data"] == 48,
         "bad entry evidence")
    need(regs["bad_range_status"] == 0xA8 and
         regs["bad_range_faults"] == 5 and
         regs["bad_range_last"] == 0x00010001 and
         regs["bad_range_addr"] == 0x0FFFFFC0 and
         regs["bad_range_data"] == 0x0FFFFFC0 and
         regs["bad_range_irq_clr"] == 0,
         "bad base+size range evidence")
    need(regs["cfg_base"] == CQ_RING and regs["cfg_base_hi"] == 0 and
         regs["cfg_size"] == 0x400 and regs["cfg_entry"] == 32 and
         regs["cfg_status"] == 0x01 and regs["cfg_faults"] == 5 and
         regs["cfg_fault_latch"] == 0x00010001 and
         regs["cfg_tail"] == 0 and regs["cfg_count"] == 0 and
         regs["cfg_seq"] == 0 and regs["cfg_last_rec"] == 0 and
         regs["cfg_irq"] == 0 and regs["cfg_cfg_count"] == 1,
         f"valid config evidence status={regs['cfg_status']:#x}")
    need(regs["enable_status"] == 0x03, "enabled status")

    # --- phase 1: real compute + graphics work, six 32-byte DMA records ---
    comp = open(out_comp, "rb").read()
    need(len(comp) == 4 * 32 * 4, f"compute output size {len(comp)}")
    for wg in range(4):
        for lane in range(32):
            idx = wg * 32 + lane
            got = struct.unpack_from("<I", comp, 4 * idx)[0]
            need(got == wg * 69 + lane, f"comp out[{idx}]={got}")
    need(regs["comp_tail"] == 0x20 and regs["comp_count"] == 1 and
         regs["comp_seq"] == 1 and regs["comp_last_rec"] == 0x00000200 and
         regs["comp_writes"] == 8 and regs["comp_commits"] == 1 and
         regs["comp_cycles"] > 0,
         f"compute DMA counters {regs['comp_writes']}/"
         f"{regs['comp_cycles']}")
    need(regs["comp_status"] == 0xB3 and regs["comp_irq"] == 0x1 and
         (regs["comp_mcu_irq"] & 0x20) != 0,
         f"completion IRQ status {regs['comp_status']:#x}/"
         f"{regs['comp_irq']:#x}/{regs['comp_mcu_irq']:#x}")
    need(regs["comp_irq_clr"] == 0 and regs["comp_status_clr"] == 0x13,
         "completion IRQ clear")
    need(regs["reset_tail"] == 0x40 and regs["reset_count"] == 2 and
         regs["reset_seq"] == 2 and regs["reset_last_rec"] == 0x04030200 and
         regs["reset_writes"] == 16, "reset record counters")
    need(regs["fault_tail"] == 0x60 and regs["fault_count"] == 3 and
         regs["fault_seq"] == 3 and regs["fault_last_rec"] == 0x01020003,
         "fault record counters")
    need(regs["pre_tail"] == 0x80 and regs["pre_count"] == 4 and
         regs["pre_seq"] == 4 and regs["pre_last_rec"] == 0x02010202,
         "preempt record counters")
    need(regs["resume_tail"] == 0xA0 and regs["resume_count"] == 5 and
         regs["resume_seq"] == 5 and regs["resume_last_rec"] == 0x00000202,
         "resumed completion counters")
    need(regs["draw_tail"] == 0xC0 and regs["draw_count"] == 6 and
         regs["draw_seq"] == 6 and regs["draw_last_rec"] == 0x00000101 and
         regs["draw_writes"] == 48 and regs["draw_commits"] == 6,
         "graphics DMA counters")
    need(regs["draw_irq"] == 0x1 and regs["draw_status"] == 0xB3 and
         (regs["draw_mcu_irq"] & 0x20) != 0,
         "graphics completion IRQ evidence")

    pre = open(out_pre, "rb").read()
    need(len(pre) == 128 * 32 * 4, f"preempt output size {len(pre)}")
    for wg in range(128):
        for lane in range(32):
            idx = wg * 32 + lane
            got = struct.unpack_from("<I", pre, 4 * idx)[0]
            need(got == wg * 69 + lane, f"pre out[{idx}]={got}")

    color_data = open(color, "rb").read()
    nonzero = 0
    for i in range(VIEW * VIEW):
        w = struct.unpack_from("<I", color_data, 4 * i)[0]
        if w:
            need(w == FILL_COLOR, f"bad draw colour {w:#x}")
            nonzero += 1
    center = struct.unpack_from(
        "<I", color_data, 4 * (VIEW // 2 + VIEW // 2 * VIEW))[0]
    need(nonzero > 50 and center == FILL_COLOR and
         struct.unpack_from("<I", color_data, 0)[0] == 0,
         f"frozen triangle pixels={nonzero}")

    cq1_data = open(cq1, "rb").read()
    need(rec(cq1_data, 0) == [MCU_CQ_MAGIC, 0x00000200, 0, 0x701, 0, 0x20,
                              0, 0], "record0 compute completion")
    need(rec(cq1_data, 1) == [MCU_CQ_MAGIC, 0x04030200, 1, 0x701, 0, 0x20,
                              5, 0], "record1 reset")
    need(rec(cq1_data, 2) == [MCU_CQ_MAGIC, 0x01020003, 2, 0x703, 0, 0,
                              0x40, 0], "record2 fault")
    r3 = rec(cq1_data, 3)
    need(r3[0] == MCU_CQ_MAGIC and r3[1] == 0x02010202 and r3[2] == 3 and
         r3[3] == 0x704 and r3[4] == 0 and
         (r3[6] & 0xFF) != 0 and (r3[6] & 0xFF) < 128 and
         ((r3[6] >> 8) & 1) == 1 and r3[7] == 0,
         f"record3 preempt {r3}")
    need(rec(cq1_data, 4) == [MCU_CQ_MAGIC, 0x00000202, 4, 0x704, 0, 0x20,
                              0, 0], "record4 resumed completion")
    need(rec(cq1_data, 5) == [MCU_CQ_MAGIC, 0x00000101, 5, 0x702, 0, 0x20,
                              0, 0], "record5 graphics completion")

    # --- phase 2: wipe and clean restart ---
    need(regs["wipe_status"] == 0x13 and regs["wipe_tail"] == 0 and
         regs["wipe_count"] == 0 and regs["wipe_seq"] == 0 and
         regs["wipe_last_rec"] == 0 and
         regs["wipe_cfg_base"] == CQ_RING and
         regs["wipe_cfg_size"] == 0x400 and
         regs["wipe_cfg_entry"] == 32 and regs["wipe_faults"] == 5,
         "wipe keeps config and clears ring state")
    q4_data = open(out_q4, "rb").read()
    need(len(q4_data) == 32 * 4, f"q4 output size {len(q4_data)}")
    for lane in range(32):
        got = struct.unpack_from("<I", q4_data, 4 * lane)[0]
        need(got == lane, f"q4 out[{lane}]={got}")
    need(regs["restart_tail"] == 0x20 and regs["restart_count"] == 1 and
         regs["restart_seq"] == 1 and regs["restart_last_rec"] == 0x00000204 and
         regs["restart_writes"] == 56 and regs["restart_commits"] == 7,
         "post-wipe restart counters")
    cq2_data = open(cq2, "rb").read()
    need(rec(cq2_data, 0) == [MCU_CQ_MAGIC, 0x00000204, 0, 0x705, 0, 0x20,
                              0, 0], "post-wipe record0 overwrite")

    # --- phase 3: 64-byte stride reconfiguration and padding ---
    need(regs["cfg2_base"] == CQ_RING2 and regs["cfg2_size"] == 0x400 and
         regs["cfg2_entry"] == 64 and regs["cfg2_status"] == 0x03 and
         regs["cfg2_tail"] == 0 and regs["cfg2_count"] == 0 and
         regs["cfg2_seq"] == 0 and regs["cfg2_cfg_count"] == 2 and
         regs["cfg2_faults"] == 5, "64-byte reconfig evidence")
    need(regs["cq2_tail"] == 0x40 and regs["cq2_count"] == 1 and
         regs["cq2_seq"] == 1 and regs["cq2_last_rec"] == 0x00000204 and
         regs["cq2_writes"] == 72 and regs["cq2_commits"] == 8 and
         regs["cq2_irq"] == 1, "64-byte record counters")
    cq3_data = open(cq3, "rb").read()
    need(rec(cq3_data, 0, entry=64) ==
         [MCU_CQ_MAGIC, 0x00000204, 0, 0x705, 0, 0x20, 0, 0],
         "64-byte record")
    need(all(w == 0 for w in struct.unpack_from("<8I", cq3_data, 32)),
         "64-byte record zero padding")

    # --- phase 4: abort during busy, wipe, restart ---
    need(regs["abort_status"] == 0x13 and regs["abort_tail"] == 0 and
         regs["abort_count"] == 0 and regs["abort_seq"] == 0 and
         regs["abort_aborts"] == 1 and regs["abort_commits"] == 8,
         f"busy wipe abort evidence status={regs['abort_status']:#x} "
         f"aborts={regs['abort_aborts']}")
    need(regs["post_abort_tail"] == 0x40 and
         regs["post_abort_count"] == 1 and
         regs["post_abort_seq"] == 1 and
         regs["post_abort_last_rec"] == 0x00000200 and
         regs["post_abort_commits"] == 9 and
         regs["post_abort_aborts"] == 1,
         f"post-abort restart {regs['post_abort_last_rec']:#x}")
    cq4_data = open(cq4, "rb").read()
    need(rec(cq4_data, 0, entry=64)[0:8] ==
         [MCU_CQ_MAGIC, 0x00000200, 0, 0x701, 0, 0x20, 0, 0],
         "post-abort record")

    # --- phase 5: warm MCU reset clears HWCQ state/evidence ---
    for name in ("post_reset_ctl", "post_reset_status",
                 "post_reset_cfg_base", "post_reset_cfg_size",
                 "post_reset_cfg_entry", "post_reset_base",
                 "post_reset_size", "post_reset_entry",
                 "post_reset_tail", "post_reset_count", "post_reset_seq",
                 "post_reset_last_rec", "post_reset_faults",
                 "post_reset_last_fault", "post_reset_irq",
                 "post_reset_irq_mask", "post_reset_writes",
                 "post_reset_commits", "post_reset_cfg_count",
                 "post_reset_aborts"):
        need(regs[name] == 0, f"{name} not cleared by MCU reset: "
             f"{regs[name]:#x}")
    need((regs["post_reset_mcu_irq"] & 0x20) == 0,
         "hardware CQ IRQ status not cleared")

    cyc = CYCLE_RE.search(out)
    cycles = int(cyc.group(1)) if cyc else -1
    print(f"PASS a2e_hwcq: cycles={cycles} "
          f"records={regs['draw_count']}+{regs['restart_count']}+"
          f"{regs['cq2_count']}+{regs['post_abort_count']} "
          f"writes={regs['post_abort_writes']} "
          f"faults={regs['cfg_faults']} aborts={regs['post_abort_aborts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
