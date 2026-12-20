#!/usr/bin/env python3
"""A2g directed simulator script: multi-entry event queue + IRQ coalescing.

Boots the real MCU firmware in ``aurora_sim`` and drives it through the
simulator script (``MB`` mailbox, ``RG`` host register reads, ``W`` host
writes, ``D`` device-memory dumps and warm MCU resets):

* configures the A2e HWCQ ring writer and exercises the A2g bounded 8-entry
  pending event FIFO through the disjoint EVQ host window (0x1a80..0x1aff):
  FIFO fill/drain order, per-record atomic tail/count/sequence/last-record
  commits, 32-byte and 64-byte records, and high-water evidence;
* drives a burst of eight firmware scheduler reset events through the kernel
  command-interface ring so firmware submits multiple events before one drain
  wait, proving FIFO ordering with firmware-produced records;
* fills the queue and then issues a firmware reset event while full, proving
  firmware backpressure waits for space and no event is lost or reordered;
* overfills the queue from the host and verifies the precise full rejection
  fault (code 7/source 1/field 4/event w1), full-reject counter, result code,
  accepted-event drain and valid re-apply recovery;
* verifies completion-IRQ coalescing by threshold and by deterministic
  timer cycles, sticky pending/event/raise/threshold/timer/latency counters,
  W1C through both HWCQ_IRQ_CLEAR and EVQ_IRQ_CLEAR, mask/line/MCU IRQ view,
  default immediate completion IRQ semantics, and immediate fault IRQ;
* aborts active+queued events via wipe, CTL disable and reset with exact
  abort/discard/tail/count/sequence metadata and clean restart;
* verifies default warm-reset clearing plus opt-in EVQ_PERSIST_CTL
  persistence of HWCQ/EVQ configuration (runtime state/counters cleared),
  then clears all state after disabling the opt-in;
* confirms the legacy A2d firmware-written completion-record path remains the
  default while HWCQ is disabled.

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

DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
FW_BIN = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLE_RE = re.compile(r"cycles=(\d+)")
MCU_RE = re.compile(
    r"mcu op=0x([0-9a-fA-F]+) arg=0x([0-9a-fA-F]+) "
    r"reply=0x([0-9a-fA-F]+) status=0x([0-9a-fA-F]+)")

# Memory layout.
RING1 = 0x80000
RING2 = 0x80400
RING3 = 0x80800
KCTL = 0xB3000
KCFG = 0xA0800
BATCH_DESC = 0xA1000
CQ_CFG_LEGACY = 0xA0200
QDESC_LEGACY = 0xA0240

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

EVQ_BASE = 0x1A80
EVQ_CTL = 0x1A80
EVQ_THRESHOLD = 0x1A84
EVQ_TIMER = 0x1A88
EVQ_PERSIST_CTL = 0x1A8C
EVQ_STATUS = 0x1A90
EVQ_QUEUE_COUNT = 0x1A94
EVQ_QUEUE_DEPTH = 0x1A98
EVQ_ENQUEUED = 0x1A9C
EVQ_DISCARDED = 0x1AA0
EVQ_FULL_REJECTS = 0x1AA4
EVQ_HIGH_WATER = 0x1AA8
EVQ_IRQ_PENDING = 0x1AAC
EVQ_IRQ_EVENTS = 0x1AB0
EVQ_IRQ_RAISED = 0x1AB4
EVQ_IRQ_THRESHOLD_HITS = 0x1AB8
EVQ_IRQ_TIMER_HITS = 0x1ABC
EVQ_IRQ_LAST_CYCLES = 0x1AC0
EVQ_IRQ_CLEAR = 0x1AC4
EVQ_EV_W1 = 0x1AC8
EVQ_EV_HEAD = 0x1ACC
EVQ_EV_PAYLOAD = 0x1AD0
EVQ_EV_FENCE_LO = 0x1AD4
EVQ_EV_FENCE_HI = 0x1AD8
EVQ_EV_SUBMIT = 0x1ADC
EVQ_EV_RESULT = 0x1AE0

MCU_IRQ_STATUS = 0x02DC
KCMD_HEAD = 0x1714
KCMD_CMDS = 0x1720
KCMD_FAULTS = 0x1724
A2D_CQ_BASE_LO = 0x1950
A2D_CQ_SIZE = 0x1958
A2D_CQ_ENTRY_SIZE = 0x195C
A2D_CQ_TAIL = 0x1960
A2D_CQ_COUNT = 0x1964
A2D_CQ_SEQ = 0x1968
A2D_CQ_STATUS = 0x1970
A2D_CQ_LAST_RECORD = 0x1978

MCU_CQ_MAGIC = 0xA2D0C001
MCU_QUEUE_ENGINE_COMPUTE = 2
MCU_QUEUE_STATE_CONFIGURED = 1
MCU_CQ_STATUS_RESET = 3
MCU_CQ_FLAG_RESET = 0x04
KCMD_OP_QUEUE_RESET = 6


def ev_w1(qid, engine, status, flags):
    return ((qid & 0xFF) | ((engine & 3) << 8) |
            ((status & 0xFF) << 16) | ((flags & 0xFF) << 24))

p1_events = [(ev_w1(i, i % 3, 0, 0), 0x100 + i * 0x10,
              0xA000 + i, 0x1000 + i) for i in range(6)]
p3_events = [(ev_w1(i % 8, i % 3, 0, i), 0x200 + i * 0x10,
              0xB000 + i, 0x2000 + i) for i in range(9)]
p4_events = [(ev_w1(i % 8, i % 3, 0, i), 0x300 + i * 0x10,
              0xC000 + i, 0x3000 + i) for i in range(10)]
p5_events = [(ev_w1(i % 8, i % 3, 0, i), 0x400 + i * 0x10,
              0xD000 + i, 0x4000 + i) for i in range(7)]


class Script:
    def __init__(self):
        self.lines = []
        self.reads = []

    def w(self, addr, val):
        self.lines.append(f"W 0x{addr:x} 0x{val & 0xffffffff:x}")

    def mb(self, op, arg=0, cycles=20000000):
        self.lines.append(f"MB 0x{op:x} 0x{arg:x} {cycles}")

    def fw(self):
        self.lines.append(f"FW {FW_BIN}")

    def wait(self, addr, mask, val, cycles=2000000):
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{val:x} {cycles}")

    def reset_warm(self):
        self.w(0x02C0, 0x2)
        self.w(0x02C0, 0x1)
        self.wait(0x02C4, 0x2, 0x2, 300000)

    def read(self, name, addr):
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr, size, path):
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def ev_submit(self, w1, head, payload, fence_lo, fence_hi=0):
        self.w(EVQ_EV_W1, w1)
        self.w(EVQ_EV_HEAD, head)
        self.w(EVQ_EV_PAYLOAD, payload)
        self.w(EVQ_EV_FENCE_LO, fence_lo)
        self.w(EVQ_EV_FENCE_HI, fence_hi)
        self.w(EVQ_EV_SUBMIT, 1)

    def apply_ring(self, base, size, entry):
        self.w(HWCQ_CFG_BASE_LO, base)
        self.w(HWCQ_CFG_BASE_HI, 0)
        self.w(HWCQ_CFG_SIZE, size)
        self.w(HWCQ_CFG_ENTRY_SIZE, entry)
        self.w(HWCQ_CMD, 1)
        self.w(HWCQ_CTL, 1)

    def clear_irq(self, mask=3):
        self.w(HWCQ_IRQ_CLEAR, mask)

    def wait_idle(self, cycles=2000000):
        self.wait(HWCQ_STATUS, 0x4, 0x0, cycles)

    def text(self):
        return "\n".join(self.lines) + "\n"


def put32(img, off, val):
    struct.pack_into("<I", img, off, val & 0xFFFFFFFF)


def put_queue_desc(img, addr, qid, ring, size, tail, fence, prio, flags,
                   owner, satp_lo=0, satp_hi=0, vmid=0, engine=0):
    vals = [ring, 0, size, tail, fence, 0, qid, prio, flags, owner,
            satp_lo, satp_hi, vmid, engine]
    for i, v in enumerate(vals):
        put32(img, addr + 4 * i, v)


def put_cq_cfg(img, addr, base, size, entry, base_hi=0):
    put32(img, addr + 0, base)
    put32(img, addr + 4, base_hi)
    put32(img, addr + 8, size)
    put32(img, addr + 12, entry)


def put_kcmd_record(img, ring, off, opcode, owner, arg0, payload):
    put32(img, ring + off + 0x0, (opcode & 0xFFFF) | ((owner & 0xFF) << 16))
    put32(img, ring + off + 0x4, arg0)
    put32(img, ring + off + 0x8, payload & 0xFFFFFFFF)
    put32(img, ring + off + 0xC, (payload >> 32) & 0xFFFFFFFF)


def build_image(path):
    img = bytearray(0x100000)
    # Eight configured queues for the firmware kernel-ring reset burst.
    for i in range(8):
        put_queue_desc(img, BATCH_DESC + i * 0x40, i, 0xC0000 + i * 0x100,
                       0x100, 0, 0x3000 + i, 0, 0, 0x5A,
                       engine=(i % 3))
    put_cq_cfg(img, KCFG, KCTL, 0x100, 0)
    for i in range(8):
        put_kcmd_record(img, KCTL, i * 16, KCMD_OP_QUEUE_RESET, 0x5A, i, 0)
    # Legacy A2d fallback descriptors.
    put_cq_cfg(img, CQ_CFG_LEGACY, RING3, 0x400, 32)
    put_queue_desc(img, QDESC_LEGACY, 0, 0xC0800, 0x100, 0, 0x4000, 0, 0,
                   0x66, engine=0)
    with open(path, "wb") as f:
        f.write(img)


def build_script(out_dir):
    sc = Script()
    dump_p1 = os.path.join(out_dir, "a2g_p1.bin")
    dump_p2 = os.path.join(out_dir, "a2g_p2.bin")
    dump_p3 = os.path.join(out_dir, "a2g_p3.bin")
    dump_p4 = os.path.join(out_dir, "a2g_p4.bin")
    dump_p5 = os.path.join(out_dir, "a2g_p5.bin")
    dump_p6 = os.path.join(out_dir, "a2g_p6.bin")
    dump_p7 = os.path.join(out_dir, "a2g_p7.bin")
    dump_p8 = os.path.join(out_dir, "a2g_p8.bin")

    sc.lines += [
        "# A2g directed script: bounded multi-entry event queue + coalescing.",
        "X 0x02c4 0x2 0x2 2000000",
        "W 0x02c0 0x9",
    ]
    sc.mb(0x01, 0x1234ABCD)
    sc.mb(0x45, 0x2)

    # --- phase 0: defaults after boot ---
    sc.read("d_evq_ctl", EVQ_CTL)
    sc.read("d_evq_thr", EVQ_THRESHOLD)
    sc.read("d_evq_timer", EVQ_TIMER)
    sc.read("d_evq_persist", EVQ_PERSIST_CTL)
    sc.read("d_evq_status", EVQ_STATUS)
    sc.read("d_evq_depth", EVQ_QUEUE_DEPTH)
    sc.read("d_evq_count", EVQ_QUEUE_COUNT)
    sc.read("d_hwcq_status", HWCQ_STATUS)

    # --- phase 1: host multi-entry fill/drain order (32-byte records) ---
    sc.apply_ring(RING1, 0x400, 32)
    sc.read("p1_status", HWCQ_STATUS)
    for ev in p1_events:
        sc.ev_submit(*ev)
    sc.wait_idle()
    sc.read("p1_tail", HWCQ_TAIL)
    sc.read("p1_count", HWCQ_COUNT)
    sc.read("p1_seq", HWCQ_SEQ)
    sc.read("p1_last", HWCQ_LAST_RECORD)
    sc.read("p1_writes", HWCQ_WRITES)
    sc.read("p1_commits", HWCQ_COMMITS)
    sc.read("p1_cfg_count", HWCQ_CFG_COUNT)
    sc.read("p1_status_done", HWCQ_STATUS)
    sc.read("p1_enq", EVQ_ENQUEUED)
    sc.read("p1_disc", EVQ_DISCARDED)
    sc.read("p1_full_rej", EVQ_FULL_REJECTS)
    sc.read("p1_high", EVQ_HIGH_WATER)
    sc.read("p1_qcount", EVQ_QUEUE_COUNT)
    sc.read("p1_result", EVQ_EV_RESULT)
    sc.read("p1_irq_status", HWCQ_IRQ_STATUS)
    sc.read("p1_irq_pending", EVQ_IRQ_PENDING)
    sc.read("p1_irq_events", EVQ_IRQ_EVENTS)
    sc.read("p1_irq_raised", EVQ_IRQ_RAISED)
    sc.read("p1_irq_thr_hits", EVQ_IRQ_THRESHOLD_HITS)
    sc.read("p1_irq_timer_hits", EVQ_IRQ_TIMER_HITS)
    sc.read("p1_irq_last_cycles", EVQ_IRQ_LAST_CYCLES)
    sc.dump(RING1, 0x100, dump_p1)
    sc.clear_irq(3)
    sc.read("p1_irq_clr", HWCQ_IRQ_STATUS)
    sc.read("p1_pending_clr", EVQ_IRQ_PENDING)

    # --- phase 2: firmware kernel-ring reset burst of eight events ---
    for i in range(8):
        sc.mb(0x40, BATCH_DESC + i * 0x40)
    sc.mb(0x70, KCFG)
    sc.read("p2_kcmd_ready", KCMD_CMDS)
    sc.mb(0x71, 0x80)
    sc.wait(KCMD_HEAD, 0xFFFFFFFF, 0x80, 1000000)
    sc.wait_idle()
    sc.read("p2_kcmd_head", KCMD_HEAD)
    sc.read("p2_kcmd_cmds", KCMD_CMDS)
    sc.read("p2_kcmd_faults", KCMD_FAULTS)
    sc.read("p2_tail", HWCQ_TAIL)
    sc.read("p2_count", HWCQ_COUNT)
    sc.read("p2_seq", HWCQ_SEQ)
    sc.read("p2_last", HWCQ_LAST_RECORD)
    sc.read("p2_writes", HWCQ_WRITES)
    sc.read("p2_commits", HWCQ_COMMITS)
    sc.read("p2_enq", EVQ_ENQUEUED)
    sc.read("p2_disc", EVQ_DISCARDED)
    sc.read("p2_full_rej", EVQ_FULL_REJECTS)
    sc.read("p2_high", EVQ_HIGH_WATER)
    sc.read("p2_irq_status", HWCQ_IRQ_STATUS)
    sc.read("p2_irq_events", EVQ_IRQ_EVENTS)
    sc.read("p2_irq_raised", EVQ_IRQ_RAISED)
    sc.dump(RING1, 0x1C0, dump_p2)
    sc.clear_irq(3)

    # --- phase 3: full-queue firmware backpressure (64-byte records) ---
    sc.apply_ring(RING2, 0x400, 64)
    sc.read("p3_base_lo", HWCQ_BASE_LO)
    sc.read("p3_entry", HWCQ_ENTRY_SIZE)
    sc.read("p3_tail0", HWCQ_TAIL)
    sc.read("p3_count0", HWCQ_COUNT)
    sc.read("p3_seq0", HWCQ_SEQ)
    sc.read("p3_enq0", EVQ_ENQUEUED)
    sc.read("p3_high0", EVQ_HIGH_WATER)
    # Configure q0 before the burst so the firmware reset command goes straight
    # into hw_cq_write_record while the FIFO is still full, exercising its
    # full-status backpressure wait.
    sc.mb(0x40, BATCH_DESC)
    for ev in p3_events:
        sc.ev_submit(*ev)
    sc.mb(0x44, 0x0)
    sc.wait_idle()
    sc.read("p3_tail", HWCQ_TAIL)
    sc.read("p3_count", HWCQ_COUNT)
    sc.read("p3_seq", HWCQ_SEQ)
    sc.read("p3_last", HWCQ_LAST_RECORD)
    sc.read("p3_commits", HWCQ_COMMITS)
    sc.read("p3_faults", HWCQ_FAULTS)
    sc.read("p3_enq", EVQ_ENQUEUED)
    sc.read("p3_disc", EVQ_DISCARDED)
    sc.read("p3_full_rej", EVQ_FULL_REJECTS)
    sc.read("p3_high", EVQ_HIGH_WATER)
    sc.read("p3_qcount", EVQ_QUEUE_COUNT)
    sc.dump(RING2, 0x280, dump_p3)
    sc.clear_irq(3)

    # --- phase 4: host overfill -> precise full rejection and recovery ---
    sc.apply_ring(RING2, 0x400, 64)
    sc.read("p4_enq0", EVQ_ENQUEUED)
    sc.read("p4_disc0", EVQ_DISCARDED)
    sc.read("p4_full0", EVQ_FULL_REJECTS)
    sc.read("p4_faults0", HWCQ_FAULTS)
    sc.read("p4_commits0", HWCQ_COMMITS)
    sc.read("p4_events0", EVQ_IRQ_EVENTS)
    sc.read("p4_raised0", EVQ_IRQ_RAISED)
    for ev in p4_events:
        sc.ev_submit(*ev)
    sc.wait_idle()
    sc.read("p4_tail", HWCQ_TAIL)
    sc.read("p4_count", HWCQ_COUNT)
    sc.read("p4_seq", HWCQ_SEQ)
    sc.read("p4_last", HWCQ_LAST_RECORD)
    sc.read("p4_status", HWCQ_STATUS)
    sc.read("p4_faults", HWCQ_FAULTS)
    sc.read("p4_last_fault", HWCQ_LAST_FAULT)
    sc.read("p4_fault_addr", HWCQ_FAULT_ADDR_LO)
    sc.read("p4_fault_addr_hi", HWCQ_FAULT_ADDR_HI)
    sc.read("p4_fault_data", HWCQ_FAULT_DATA)
    sc.read("p4_irq_status", HWCQ_IRQ_STATUS)
    sc.read("p4_enq", EVQ_ENQUEUED)
    sc.read("p4_disc", EVQ_DISCARDED)
    sc.read("p4_full", EVQ_FULL_REJECTS)
    sc.read("p4_result", EVQ_EV_RESULT)
    sc.read("p4_high", EVQ_HIGH_WATER)
    sc.read("p4_qcount", EVQ_QUEUE_COUNT)
    sc.read("p4_commits", HWCQ_COMMITS)
    sc.read("p4_events", EVQ_IRQ_EVENTS)
    sc.read("p4_raised", EVQ_IRQ_RAISED)
    sc.dump(RING2, 0x240, dump_p4)
    sc.clear_irq(3)
    # invalid apply preserves fault evidence; valid apply clears latch/IRQ.
    sc.w(HWCQ_CFG_BASE_LO, RING2 + 8)
    sc.w(HWCQ_CMD, 1)
    sc.read("p4_bad_apply_status", HWCQ_STATUS)
    sc.read("p4_bad_apply_faults", HWCQ_FAULTS)
    sc.read("p4_bad_apply_last", HWCQ_LAST_FAULT)
    sc.apply_ring(RING1, 0x400, 32)
    sc.read("p4_recover_status", HWCQ_STATUS)
    sc.read("p4_recover_faults", HWCQ_FAULTS)
    sc.read("p4_recover_tail", HWCQ_TAIL)
    sc.read("p4_recover_count", HWCQ_COUNT)
    sc.read("p4_recover_seq", HWCQ_SEQ)
    sc.read("p4_recover_irq", HWCQ_IRQ_STATUS)

    # --- phase 5: coalescing threshold/timer, W1C, mask, default immediate ---
    sc.reset_warm()
    sc.w(0x02C0, 0x9)
    sc.read("r5_ctl", HWCQ_CTL)
    sc.read("r5_base", HWCQ_BASE_LO)
    sc.read("r5_size", HWCQ_SIZE)
    sc.read("r5_entry", HWCQ_ENTRY_SIZE)
    sc.read("r5_irq_mask", HWCQ_IRQ_MASK)
    sc.read("r5_evq_ctl", EVQ_CTL)
    sc.read("r5_evq_thr", EVQ_THRESHOLD)
    sc.read("r5_evq_timer", EVQ_TIMER)
    sc.read("r5_evq_persist", EVQ_PERSIST_CTL)
    sc.read("r5_evq_status", EVQ_STATUS)
    sc.read("r5_evq_enq", EVQ_ENQUEUED)
    sc.read("r5_evq_disc", EVQ_DISCARDED)
    sc.read("r5_evq_full", EVQ_FULL_REJECTS)
    sc.read("r5_evq_high", EVQ_HIGH_WATER)
    sc.read("r5_evq_pending", EVQ_IRQ_PENDING)
    sc.read("r5_evq_events", EVQ_IRQ_EVENTS)
    sc.read("r5_evq_raised", EVQ_IRQ_RAISED)
    sc.read("r5_evq_thr_hits", EVQ_IRQ_THRESHOLD_HITS)
    sc.read("r5_evq_timer_hits", EVQ_IRQ_TIMER_HITS)
    sc.read("r5_evq_last_cycles", EVQ_IRQ_LAST_CYCLES)
    sc.read("r5_hwcq_status", HWCQ_STATUS)
    sc.apply_ring(RING1, 0x400, 32)
    sc.w(HWCQ_IRQ_MASK, 1)
    sc.clear_irq(3)
    sc.w(EVQ_THRESHOLD, 4)
    sc.w(EVQ_TIMER, 0)
    sc.w(EVQ_CTL, 1)
    sc.read("p5_thr", EVQ_THRESHOLD)
    sc.read("p5_ctl", EVQ_CTL)
    for i in range(3):
        sc.ev_submit(*p5_events[i])
    sc.wait_idle()
    sc.read("p5_3_irq_status", HWCQ_IRQ_STATUS)
    sc.read("p5_3_pending", EVQ_IRQ_PENDING)
    sc.read("p5_3_events", EVQ_IRQ_EVENTS)
    sc.read("p5_3_raised", EVQ_IRQ_RAISED)
    sc.read("p5_3_thr_hits", EVQ_IRQ_THRESHOLD_HITS)
    sc.read("p5_3_timer_hits", EVQ_IRQ_TIMER_HITS)
    sc.read("p5_3_evq_status", EVQ_STATUS)
    sc.read("p5_3_hwcq_status", HWCQ_STATUS)
    sc.read("p5_3_mcu_irq", MCU_IRQ_STATUS)
    sc.ev_submit(*p5_events[3])
    sc.wait_idle()
    sc.read("p5_4_irq_status", HWCQ_IRQ_STATUS)
    sc.read("p5_4_pending", EVQ_IRQ_PENDING)
    sc.read("p5_4_events", EVQ_IRQ_EVENTS)
    sc.read("p5_4_raised", EVQ_IRQ_RAISED)
    sc.read("p5_4_thr_hits", EVQ_IRQ_THRESHOLD_HITS)
    sc.read("p5_4_timer_hits", EVQ_IRQ_TIMER_HITS)
    sc.read("p5_4_last_cycles", EVQ_IRQ_LAST_CYCLES)
    sc.read("p5_4_evq_status", EVQ_STATUS)
    sc.read("p5_4_hwcq_status", HWCQ_STATUS)
    sc.read("p5_4_mcu_irq", MCU_IRQ_STATUS)
    # Mask/line: line follows mask, raw pending/MCU bit5 stay sticky.
    sc.w(HWCQ_IRQ_MASK, 0)
    sc.read("p5_mask0_status", HWCQ_STATUS)
    sc.w(HWCQ_IRQ_MASK, 1)
    sc.read("p5_mask1_status", HWCQ_STATUS)
    # W1C through EVQ alias clears completion status, pending and timer.
    sc.w(EVQ_IRQ_CLEAR, 1)
    sc.read("p5_evqclr_irq", HWCQ_IRQ_STATUS)
    sc.read("p5_evqclr_pending", EVQ_IRQ_PENDING)
    sc.read("p5_evqclr_status", EVQ_STATUS)
    sc.read("p5_evqclr_hwcq_status", HWCQ_STATUS)
    sc.read("p5_evqclr_mcu_irq", MCU_IRQ_STATUS)
    # Timer coalescing: one event waits for deterministic timer expiry.
    sc.w(EVQ_THRESHOLD, 16)
    sc.w(EVQ_TIMER, 2000)
    sc.ev_submit(*p5_events[4])
    sc.wait_idle()
    sc.read("p5_timer_pre_irq", HWCQ_IRQ_STATUS)
    sc.read("p5_timer_pre_pending", EVQ_IRQ_PENDING)
    sc.read("p5_timer_pre_status", EVQ_STATUS)
    sc.wait(HWCQ_IRQ_STATUS, 0x1, 0x1, 5000)
    sc.read("p5_timer_irq", HWCQ_IRQ_STATUS)
    sc.read("p5_timer_events", EVQ_IRQ_EVENTS)
    sc.read("p5_timer_raised", EVQ_IRQ_RAISED)
    sc.read("p5_timer_timer_hits", EVQ_IRQ_TIMER_HITS)
    sc.read("p5_timer_thr_hits", EVQ_IRQ_THRESHOLD_HITS)
    sc.read("p5_timer_last_cycles", EVQ_IRQ_LAST_CYCLES)
    sc.read("p5_timer_status", EVQ_STATUS)
    sc.clear_irq(1)
    sc.read("p5_timer_clr_irq", HWCQ_IRQ_STATUS)
    sc.read("p5_timer_clr_pending", EVQ_IRQ_PENDING)
    sc.read("p5_timer_clr_status", EVQ_STATUS)
    # Default immediate completion IRQ (coalescing disabled) + mask line.
    sc.w(EVQ_CTL, 0)
    sc.w(HWCQ_IRQ_MASK, 0)
    sc.ev_submit(*p5_events[5])
    sc.wait_idle()
    sc.read("p5_imm_irq", HWCQ_IRQ_STATUS)
    sc.read("p5_imm_events", EVQ_IRQ_EVENTS)
    sc.read("p5_imm_raised", EVQ_IRQ_RAISED)
    sc.read("p5_imm_pending", EVQ_IRQ_PENDING)
    sc.read("p5_imm_hwcq_status", HWCQ_STATUS)
    sc.read("p5_imm_mcu_irq", MCU_IRQ_STATUS)
    sc.w(HWCQ_IRQ_MASK, 1)
    sc.read("p5_imm_mask1_status", HWCQ_STATUS)
    sc.clear_irq(1)
    sc.read("p5_imm_clr_irq", HWCQ_IRQ_STATUS)
    # Fault IRQ stays immediate while a completion batch is coalesced.
    sc.w(EVQ_THRESHOLD, 4)
    sc.w(EVQ_TIMER, 0)
    sc.w(EVQ_CTL, 1)
    sc.ev_submit(*p5_events[6])
    sc.wait_idle()
    sc.read("p5_fault_pre_pending", EVQ_IRQ_PENDING)
    sc.read("p5_fault_pre_irq", HWCQ_IRQ_STATUS)
    sc.ev_submit(0x00000008, 0, 0, 0)  # invalid qid=8 -> code 6
    sc.read("p5_fault_irq", HWCQ_IRQ_STATUS)
    sc.read("p5_fault_pending", EVQ_IRQ_PENDING)
    sc.read("p5_fault_result", EVQ_EV_RESULT)
    sc.read("p5_fault_status", HWCQ_STATUS)
    sc.read("p5_fault_last", HWCQ_LAST_FAULT)
    sc.read("p5_fault_data", HWCQ_FAULT_DATA)
    sc.clear_irq(2)
    sc.read("p5_fault_clr_irq", HWCQ_IRQ_STATUS)
    sc.read("p5_fault_clr_pending", EVQ_IRQ_PENDING)
    sc.read("p5_fault_clr_status", HWCQ_STATUS)
    sc.apply_ring(RING1, 0x400, 32)
    sc.dump(RING1, 0xE0, dump_p5)

    # --- phase 6: abort/wipe/disable/reset with queued events ---
    sc.reset_warm()
    sc.w(0x02C0, 0x9)
    sc.apply_ring(RING2, 0x400, 64)
    sc.clear_irq(3)
    for i in range(6):
        sc.ev_submit(ev_w1(i % 8, i % 3, 0, 0), 0x500 + i * 0x10,
                     0xE000 + i, 0x5000 + i)
    sc.w(HWCQ_CMD, 2)  # wipe active+queued state
    sc.wait_idle()
    sc.read("p6_wipe_status", HWCQ_STATUS)
    sc.read("p6_wipe_tail", HWCQ_TAIL)
    sc.read("p6_wipe_count", HWCQ_COUNT)
    sc.read("p6_wipe_seq", HWCQ_SEQ)
    sc.read("p6_wipe_last", HWCQ_LAST_RECORD)
    sc.read("p6_wipe_aborts", HWCQ_ABORTS)
    sc.read("p6_wipe_commits", HWCQ_COMMITS)
    sc.read("p6_wipe_irq", HWCQ_IRQ_STATUS)
    sc.read("p6_wipe_enq", EVQ_ENQUEUED)
    sc.read("p6_wipe_disc", EVQ_DISCARDED)
    sc.read("p6_wipe_high", EVQ_HIGH_WATER)
    sc.read("p6_wipe_qcount", EVQ_QUEUE_COUNT)
    sc.read("p6_wipe_status_evq", EVQ_STATUS)
    # Clean restart from tail 0.
    sc.ev_submit(ev_w1(2, 1, 0, 0), 0x600, 0xE100, 0x5100)
    sc.wait_idle()
    sc.read("p6_restart_tail", HWCQ_TAIL)
    sc.read("p6_restart_count", HWCQ_COUNT)
    sc.read("p6_restart_seq", HWCQ_SEQ)
    sc.read("p6_restart_last", HWCQ_LAST_RECORD)
    sc.read("p6_restart_commits", HWCQ_COMMITS)
    sc.read("p6_restart_writes", HWCQ_WRITES)
    sc.dump(RING2, 0x40, dump_p6)
    sc.clear_irq(3)
    # CTL disable while active+queued.
    for i in range(4):
        sc.ev_submit(ev_w1(3 + (i % 4), 2, 0, 0), 0x700 + i * 0x10,
                     0xE200 + i, 0x5200 + i)
    sc.w(HWCQ_CTL, 0)
    sc.wait_idle()
    sc.read("p6_dis_status", HWCQ_STATUS)
    sc.read("p6_dis_tail", HWCQ_TAIL)
    sc.read("p6_dis_count", HWCQ_COUNT)
    sc.read("p6_dis_seq", HWCQ_SEQ)
    sc.read("p6_dis_aborts", HWCQ_ABORTS)
    sc.read("p6_dis_commits", HWCQ_COMMITS)
    sc.read("p6_dis_irq", HWCQ_IRQ_STATUS)
    sc.read("p6_dis_enq", EVQ_ENQUEUED)
    sc.read("p6_dis_disc", EVQ_DISCARDED)
    sc.read("p6_dis_qcount", EVQ_QUEUE_COUNT)
    # Re-enable and reset command while active+queued.
    sc.w(HWCQ_CTL, 1)
    sc.read("p6_reenable_status", HWCQ_STATUS)
    for i in range(5):
        sc.ev_submit(ev_w1(i, i % 3, 0, 0), 0x800 + i * 0x10,
                     0xE300 + i, 0x5300 + i)
    sc.w(HWCQ_CMD, 4)
    sc.wait_idle()
    sc.read("p6_rst_ctl", HWCQ_CTL)
    sc.read("p6_rst_status", HWCQ_STATUS)
    sc.read("p6_rst_base", HWCQ_BASE_LO)
    sc.read("p6_rst_size", HWCQ_SIZE)
    sc.read("p6_rst_entry", HWCQ_ENTRY_SIZE)
    sc.read("p6_rst_cfg_base", HWCQ_CFG_BASE_LO)
    sc.read("p6_rst_tail", HWCQ_TAIL)
    sc.read("p6_rst_count", HWCQ_COUNT)
    sc.read("p6_rst_seq", HWCQ_SEQ)
    sc.read("p6_rst_last", HWCQ_LAST_RECORD)
    sc.read("p6_rst_irq", HWCQ_IRQ_STATUS)
    sc.read("p6_rst_irq_mask", HWCQ_IRQ_MASK)
    sc.read("p6_rst_cfg_count", HWCQ_CFG_COUNT)
    sc.read("p6_rst_aborts", HWCQ_ABORTS)
    sc.read("p6_rst_commits", HWCQ_COMMITS)
    sc.read("p6_rst_enq", EVQ_ENQUEUED)
    sc.read("p6_rst_disc", EVQ_DISCARDED)
    sc.read("p6_rst_high", EVQ_HIGH_WATER)
    sc.read("p6_rst_qcount", EVQ_QUEUE_COUNT)
    sc.read("p6_rst_evq_ctl", EVQ_CTL)
    sc.read("p6_rst_evq_thr", EVQ_THRESHOLD)
    sc.read("p6_rst_evq_timer", EVQ_TIMER)
    sc.read("p6_rst_evq_status", EVQ_STATUS)

    # --- phase 7: opt-in warm-reset persistence of HWCQ/EVQ config ---
    sc.apply_ring(RING1, 0x400, 32)
    sc.w(HWCQ_IRQ_MASK, 3)
    sc.w(EVQ_THRESHOLD, 7)
    sc.w(EVQ_TIMER, 1234)
    sc.w(EVQ_CTL, 1)
    sc.w(EVQ_PERSIST_CTL, 1)
    sc.ev_submit(ev_w1(1, 1, 0, 0), 0x900, 0xE400, 0x5400)
    sc.wait_idle()
    sc.read("p7_pre_tail", HWCQ_TAIL)
    sc.read("p7_pre_count", HWCQ_COUNT)
    sc.read("p7_pre_commits", HWCQ_COMMITS)
    sc.reset_warm()
    sc.read("p7_ctl", HWCQ_CTL)
    sc.read("p7_status", HWCQ_STATUS)
    sc.read("p7_base", HWCQ_BASE_LO)
    sc.read("p7_base_hi", HWCQ_BASE_HI)
    sc.read("p7_size", HWCQ_SIZE)
    sc.read("p7_entry", HWCQ_ENTRY_SIZE)
    sc.read("p7_cfg_base", HWCQ_CFG_BASE_LO)
    sc.read("p7_cfg_size", HWCQ_CFG_SIZE)
    sc.read("p7_cfg_entry", HWCQ_CFG_ENTRY_SIZE)
    sc.read("p7_irq_mask", HWCQ_IRQ_MASK)
    sc.read("p7_tail", HWCQ_TAIL)
    sc.read("p7_count", HWCQ_COUNT)
    sc.read("p7_seq", HWCQ_SEQ)
    sc.read("p7_last", HWCQ_LAST_RECORD)
    sc.read("p7_faults", HWCQ_FAULTS)
    sc.read("p7_last_fault", HWCQ_LAST_FAULT)
    sc.read("p7_fault_addr", HWCQ_FAULT_ADDR_LO)
    sc.read("p7_fault_data", HWCQ_FAULT_DATA)
    sc.read("p7_irq", HWCQ_IRQ_STATUS)
    sc.read("p7_writes", HWCQ_WRITES)
    sc.read("p7_last_cycles", HWCQ_LAST_CYCLES)
    sc.read("p7_commits", HWCQ_COMMITS)
    sc.read("p7_cfg_count", HWCQ_CFG_COUNT)
    sc.read("p7_aborts", HWCQ_ABORTS)
    sc.read("p7_evq_ctl", EVQ_CTL)
    sc.read("p7_evq_thr", EVQ_THRESHOLD)
    sc.read("p7_evq_timer", EVQ_TIMER)
    sc.read("p7_evq_persist", EVQ_PERSIST_CTL)
    sc.read("p7_evq_status", EVQ_STATUS)
    sc.read("p7_evq_qcount", EVQ_QUEUE_COUNT)
    sc.read("p7_evq_enq", EVQ_ENQUEUED)
    sc.read("p7_evq_disc", EVQ_DISCARDED)
    sc.read("p7_evq_full", EVQ_FULL_REJECTS)
    sc.read("p7_evq_high", EVQ_HIGH_WATER)
    sc.read("p7_evq_pending", EVQ_IRQ_PENDING)
    sc.read("p7_evq_events", EVQ_IRQ_EVENTS)
    sc.read("p7_evq_raised", EVQ_IRQ_RAISED)
    sc.read("p7_evq_thr_hits", EVQ_IRQ_THRESHOLD_HITS)
    sc.read("p7_evq_timer_hits", EVQ_IRQ_TIMER_HITS)
    sc.read("p7_evq_last_cycles", EVQ_IRQ_LAST_CYCLES)
    sc.read("p7_evq_result", EVQ_EV_RESULT)
    # Submit one event with the preserved configuration (no new apply).
    sc.ev_submit(ev_w1(4, 2, 0, 0), 0xA00, 0xE500, 0x5500)
    sc.wait_idle()
    sc.read("p7_post_tail", HWCQ_TAIL)
    sc.read("p7_post_count", HWCQ_COUNT)
    sc.read("p7_post_seq", HWCQ_SEQ)
    sc.read("p7_post_last", HWCQ_LAST_RECORD)
    sc.read("p7_post_writes", HWCQ_WRITES)
    sc.read("p7_post_commits", HWCQ_COMMITS)
    sc.read("p7_post_irq", HWCQ_IRQ_STATUS)
    sc.read("p7_post_pending", EVQ_IRQ_PENDING)
    sc.read("p7_post_events", EVQ_IRQ_EVENTS)
    sc.read("p7_post_raised", EVQ_IRQ_RAISED)
    sc.read("p7_post_status", EVQ_STATUS)
    sc.dump(RING1, 0x20, dump_p7)
    # Disable opt-in and confirm default reset-clears.
    sc.w(EVQ_PERSIST_CTL, 0)
    sc.reset_warm()
    sc.read("p7_off_ctl", HWCQ_CTL)
    sc.read("p7_off_status", HWCQ_STATUS)
    sc.read("p7_off_base", HWCQ_BASE_LO)
    sc.read("p7_off_size", HWCQ_SIZE)
    sc.read("p7_off_entry", HWCQ_ENTRY_SIZE)
    sc.read("p7_off_cfg_base", HWCQ_CFG_BASE_LO)
    sc.read("p7_off_irq_mask", HWCQ_IRQ_MASK)
    sc.read("p7_off_evq_ctl", EVQ_CTL)
    sc.read("p7_off_evq_thr", EVQ_THRESHOLD)
    sc.read("p7_off_evq_timer", EVQ_TIMER)
    sc.read("p7_off_evq_persist", EVQ_PERSIST_CTL)
    sc.read("p7_off_evq_status", EVQ_STATUS)
    sc.read("p7_off_evq_enq", EVQ_ENQUEUED)
    sc.read("p7_off_evq_pending", EVQ_IRQ_PENDING)

    # --- phase 8: legacy A2d firmware-written record fallback ---
    sc.w(0x02C0, 0x9)
    sc.mb(0x4b, CQ_CFG_LEGACY)
    sc.read("p8_cq_status", A2D_CQ_STATUS)
    sc.read("p8_cq_base", A2D_CQ_BASE_LO)
    sc.read("p8_cq_count0", A2D_CQ_COUNT)
    sc.mb(0x40, QDESC_LEGACY)
    sc.mb(0x44, 0x0)
    sc.read("p8_cq_tail", A2D_CQ_TAIL)
    sc.read("p8_cq_count", A2D_CQ_COUNT)
    sc.read("p8_cq_seq", A2D_CQ_SEQ)
    sc.read("p8_cq_last", A2D_CQ_LAST_RECORD)
    sc.read("p8_hwcq_commits", HWCQ_COMMITS)
    sc.read("p8_hwcq_status", HWCQ_STATUS)
    sc.dump(RING3, 0x20, dump_p8)
    sc.mb(0x01, 0xA260A260)
    sc.lines += ["E"]

    path = os.path.join(out_dir, "a2g_evq.script")
    with open(path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    return (path, sc.reads, dump_p1, dump_p2, dump_p3, dump_p4, dump_p5,
            dump_p6, dump_p7, dump_p8)


def rec(data, idx, entry=32, base=0):
    off = base + idx * entry
    return [struct.unpack_from("<I", data, off + 4 * i)[0] for i in range(8)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", DEFAULT_SIM))
    ap.add_argument("--max-cycles", default="40000000")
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
    out_dir = os.path.join(ROOT, "build", "a2g")
    os.makedirs(out_dir, exist_ok=True)
    image_path = os.path.join(out_dir, "a2g_evq.img")
    build_image(image_path)
    (script, reads, dump_p1, dump_p2, dump_p3, dump_p4, dump_p5,
     dump_p6, dump_p7, dump_p8) = build_script(out_dir)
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

    mcus = [(int(op, 16), int(arg, 16), int(rep, 16), int(st, 16))
            for op, arg, rep, st in MCU_RE.findall(out)]

    def mcu_ok(op, arg=None, reply=None):
        return any(o == op and (arg is None or a == arg) and
                   (reply is None or r == reply) and st == 0
                   for o, a, r, st in mcus)

    need(mcu_ok(0x01, 0x1234ABCD, 0x1234ABCD), "initial legacy mailbox ping")
    need(mcu_ok(0x01, 0xA260A260, 0xA260A260), "final legacy mailbox ping")
    need(mcu_ok(0x71), "kernel ring doorbell reply")
    need(mcu_ok(0x44), "scheduler reset reply")

    # --- phase 0 defaults ---
    need(regs["d_evq_ctl"] == 0 and regs["d_evq_thr"] == 1 and
         regs["d_evq_timer"] == 0 and regs["d_evq_persist"] == 0 and
         regs["d_evq_status"] == 1 and regs["d_evq_depth"] == 8 and
         regs["d_evq_count"] == 0 and regs["d_hwcq_status"] == 0,
         "event-queue boot defaults")

    # --- phase 1: host multi-entry FIFO order/drain ---
    need(regs["p1_status"] == 0x03, "phase1 enabled status")
    for i, (w1, head, payload, flo) in enumerate(p1_events):
        need(rec(open(dump_p1, "rb").read(), i) ==
             [MCU_CQ_MAGIC, w1, i, flo, 0, head, payload, 0],
             f"phase1 record {i}")
    need(regs["p1_tail"] == 6 * 32 and regs["p1_count"] == 6 and
         regs["p1_seq"] == 6 and
         regs["p1_last"] == p1_events[-1][0] and
         regs["p1_writes"] == 6 * 8 and regs["p1_commits"] == 6 and
         regs["p1_cfg_count"] == 1,
         f"phase1 counters tail={regs['p1_tail']:#x} "
         f"count={regs['p1_count']} writes={regs['p1_writes']}")
    need(regs["p1_status_done"] == 0x33,
         f"phase1 completion status {regs['p1_status_done']:#x}")
    need(regs["p1_enq"] == 6 and regs["p1_disc"] == 0 and
         regs["p1_full_rej"] == 0 and regs["p1_qcount"] == 0 and
         regs["p1_result"] == 0 and regs["p1_high"] >= 2 and
         regs["p1_high"] <= 8,
         f"phase1 queue evidence high={regs['p1_high']}")
    need(regs["p1_irq_status"] == 1 and regs["p1_irq_pending"] == 6 and
         regs["p1_irq_events"] == 6 and regs["p1_irq_raised"] == 1 and
         regs["p1_irq_thr_hits"] == 0 and regs["p1_irq_timer_hits"] == 0 and
         regs["p1_irq_last_cycles"] == 0,
         "phase1 default immediate completion IRQ")
    need(regs["p1_irq_clr"] == 0 and regs["p1_pending_clr"] == 0,
         "phase1 W1C clear")

    # --- phase 2: firmware kernel-ring reset burst ordering ---
    need(regs["p2_kcmd_head"] == 0x80 and regs["p2_kcmd_cmds"] == 8 and
         regs["p2_kcmd_faults"] == 0,
         f"phase2 kernel ring evidence {regs['p2_kcmd_cmds']}/"
         f"{regs['p2_kcmd_faults']}")
    p2_data = open(dump_p2, "rb").read()
    for i in range(8):
        w1 = ev_w1(i, i % 3, MCU_CQ_STATUS_RESET, MCU_CQ_FLAG_RESET)
        need(rec(p2_data, 6 + i) ==
             [MCU_CQ_MAGIC, w1, 6 + i, 0x3000 + i, 0, 0,
              MCU_QUEUE_STATE_CONFIGURED, 0],
             f"phase2 firmware reset record {i}")
    need(regs["p2_tail"] == 14 * 32 and regs["p2_count"] == 14 and
         regs["p2_seq"] == 14 and
         regs["p2_last"] == ev_w1(7, 1, MCU_CQ_STATUS_RESET,
                                  MCU_CQ_FLAG_RESET) and
         regs["p2_writes"] == 14 * 8 and regs["p2_commits"] == 14 and
         regs["p2_enq"] == 14 and regs["p2_disc"] == 0 and
         regs["p2_full_rej"] == 0 and regs["p2_high"] >= 2 and
         regs["p2_irq_status"] == 1 and regs["p2_irq_events"] == 14 and
         regs["p2_irq_raised"] == 2,
         f"phase2 firmware batch counters enq={regs['p2_enq']} "
         f"high={regs['p2_high']} raised={regs['p2_irq_raised']}")

    # --- phase 3: firmware backpressure while queue is full ---
    need(regs["p3_base_lo"] == RING2 and regs["p3_entry"] == 64 and
         regs["p3_tail0"] == 0 and regs["p3_count0"] == 0 and
         regs["p3_seq0"] == 0, "phase3 64-byte apply state")
    p3_data = open(dump_p3, "rb").read()
    for i, (w1, head, payload, flo) in enumerate(p3_events):
        need(rec(p3_data, i, entry=64) ==
             [MCU_CQ_MAGIC, w1, i, flo, 0, head, payload, 0],
             f"phase3 host record {i}")
    r9 = rec(p3_data, 9, entry=64)
    need(r9 == [MCU_CQ_MAGIC, ev_w1(0, 0, MCU_CQ_STATUS_RESET,
                                     MCU_CQ_FLAG_RESET),
                9, 0x3000, 0, 0, MCU_QUEUE_STATE_CONFIGURED, 0],
         f"phase3 firmware reset record {r9}")
    need(regs["p3_tail"] == 10 * 64 and regs["p3_count"] == 10 and
         regs["p3_seq"] == 10 and
         regs["p3_last"] == ev_w1(0, 0, MCU_CQ_STATUS_RESET,
                                  MCU_CQ_FLAG_RESET) and
         regs["p3_faults"] == 0 and
         regs["p3_enq"] - regs["p3_enq0"] == 10 and
         regs["p3_disc"] == 0 and regs["p3_full_rej"] == 0 and
         regs["p3_qcount"] == 0 and regs["p3_high"] >= 4,
         f"phase3 backpressure counters enq_delta="
         f"{regs['p3_enq'] - regs['p3_enq0']} high={regs['p3_high']} "
         f"faults={regs['p3_faults']}")
    need(regs["p3_commits"] == 24,
         f"phase3 cumulative commits {regs['p3_commits']}")

    # --- phase 4: full rejection + recovery ---
    p4_data = open(dump_p4, "rb").read()
    for i in range(9):
        w1, head, payload, flo = p4_events[i]
        need(rec(p4_data, i, entry=64) ==
             [MCU_CQ_MAGIC, w1, i, flo, 0, head, payload, 0],
             f"phase4 accepted record {i}")
    rej_w1 = p4_events[9][0]
    need(regs["p4_tail"] == 9 * 64 and regs["p4_count"] == 9 and
         regs["p4_seq"] == 9 and regs["p4_last"] == p4_events[8][0],
         "phase4 accepted-event counters")
    need((regs["p4_status"] & 0x0F) == 0x09 and
         (regs["p4_status"] & 0x10) != 0,
         f"phase4 fault-latched status {regs['p4_status']:#x}")
    need(regs["p4_faults"] - regs["p4_faults0"] == 1 and
         regs["p4_last_fault"] == 0x00040107 and
         regs["p4_fault_addr"] == rej_w1 and
         regs["p4_fault_addr_hi"] == 0 and
         regs["p4_fault_data"] == rej_w1,
         f"phase4 full fault evidence {regs['p4_last_fault']:#x}")
    need(regs["p4_enq"] - regs["p4_enq0"] == 9 and
         regs["p4_disc"] == regs["p4_disc0"] and
         regs["p4_full"] - regs["p4_full0"] == 1 and
         regs["p4_result"] == 7 and regs["p4_qcount"] == 0 and
         regs["p4_commits"] - regs["p4_commits0"] == 9 and
         regs["p4_events"] - regs["p4_events0"] == 9 and
         regs["p4_raised"] == regs["p4_raised0"] + 1,
         f"phase4 full counters enq_delta="
         f"{regs['p4_enq'] - regs['p4_enq0']} "
         f"full_delta={regs['p4_full'] - regs['p4_full0']}")
    need((regs["p4_irq_status"] & 0x3) == 0x3,
         f"phase4 fault+completion IRQ {regs['p4_irq_status']:#x}")
    need((regs["p4_bad_apply_status"] & 0xAB) == 0x29 and
         regs["p4_bad_apply_faults"] == 2 and
         regs["p4_bad_apply_last"] == 0x00010001,
         f"phase4 invalid apply preserves latch "
         f"status={regs['p4_bad_apply_status']:#x}")
    need(regs["p4_recover_status"] == 0x03 and
         regs["p4_recover_faults"] == 2 and
         regs["p4_recover_tail"] == 0 and regs["p4_recover_count"] == 0 and
         regs["p4_recover_seq"] == 0 and regs["p4_recover_irq"] == 0,
         "phase4 valid apply recovery")

    # --- phase 5: warm reset default clear + coalescing ---
    for name in ("r5_ctl", "r5_base", "r5_size", "r5_entry", "r5_irq_mask",
                 "r5_evq_ctl", "r5_evq_timer", "r5_evq_persist",
                 "r5_evq_enq", "r5_evq_disc", "r5_evq_full",
                 "r5_evq_high", "r5_evq_pending", "r5_evq_events",
                 "r5_evq_raised", "r5_evq_thr_hits",
                 "r5_evq_timer_hits", "r5_evq_last_cycles"):
        need(regs[name] == 0, f"{name} not cleared by warm reset: "
             f"{regs[name]:#x}")
    need(regs["r5_evq_thr"] == 1 and regs["r5_evq_status"] == 1 and
         regs["r5_hwcq_status"] == 0, "warm reset defaults")
    need(regs["p5_thr"] == 4 and regs["p5_ctl"] == 1,
         "coalesce config readback")
    for i in range(4):
        w1, head, payload, flo = p5_events[i]
        need(rec(open(dump_p5, "rb").read(), i) ==
             [MCU_CQ_MAGIC, w1, i, flo, 0, head, payload, 0],
             f"phase5 record {i}")
    need(regs["p5_3_irq_status"] == 0 and regs["p5_3_pending"] == 3 and
         regs["p5_3_events"] == 3 and regs["p5_3_raised"] == 0 and
         regs["p5_3_thr_hits"] == 0 and regs["p5_3_timer_hits"] == 0 and
         regs["p5_3_evq_status"] == 0x51 and
         regs["p5_3_hwcq_status"] == 0x13 and
         (regs["p5_3_mcu_irq"] & 0x20) == 0,
         f"coalesce below threshold status={regs['p5_3_evq_status']:#x} "
         f"hw={regs['p5_3_hwcq_status']:#x}")
    need(regs["p5_4_irq_status"] == 1 and regs["p5_4_pending"] == 4 and
         regs["p5_4_events"] == 4 and regs["p5_4_raised"] == 1 and
         regs["p5_4_thr_hits"] == 1 and regs["p5_4_timer_hits"] == 0 and
         regs["p5_4_last_cycles"] > 0 and
         regs["p5_4_evq_status"] == 0xD1 and
         regs["p5_4_hwcq_status"] == 0xB3 and
         (regs["p5_4_mcu_irq"] & 0x20) != 0,
         f"coalesce threshold status={regs['p5_4_evq_status']:#x} "
         f"cyc={regs['p5_4_last_cycles']}")
    need(regs["p5_mask0_status"] & 0x80 == 0 and
         regs["p5_mask1_status"] & 0x80 != 0,
         "coalesced IRQ mask line control")
    need(regs["p5_evqclr_irq"] == 0 and regs["p5_evqclr_pending"] == 0 and
         regs["p5_evqclr_status"] == 0x41 and
         regs["p5_evqclr_hwcq_status"] == 0x13 and
         (regs["p5_evqclr_mcu_irq"] & 0x20) == 0,
         f"EVQ W1C clear status={regs['p5_evqclr_status']:#x}")
    need(regs["p5_timer_pre_irq"] == 0 and
         regs["p5_timer_pre_pending"] == 1 and
         regs["p5_timer_pre_status"] == 0x71,
         "timer coalesce pending waiting")
    need(regs["p5_timer_irq"] == 1 and regs["p5_timer_events"] == 5 and
         regs["p5_timer_raised"] == 2 and
         regs["p5_timer_timer_hits"] == 1 and
         regs["p5_timer_thr_hits"] == 1 and
         2000 <= regs["p5_timer_last_cycles"] <= 2016 and
         regs["p5_timer_status"] == 0xD1,
         f"timer coalesce hit cycles={regs['p5_timer_last_cycles']}")
    need(regs["p5_timer_clr_irq"] == 0 and
         regs["p5_timer_clr_pending"] == 0 and
         regs["p5_timer_clr_status"] == 0x41,
         "timer W1C clears pending/timer")
    need(regs["p5_imm_irq"] == 1 and regs["p5_imm_events"] == 6 and
         regs["p5_imm_raised"] == 3 and regs["p5_imm_pending"] == 1 and
         regs["p5_imm_hwcq_status"] == 0x33 and
         (regs["p5_imm_mcu_irq"] & 0x20) != 0,
         f"default immediate IRQ status={regs['p5_imm_hwcq_status']:#x}")
    need(regs["p5_imm_mask1_status"] & 0x80 != 0 and
         regs["p5_imm_clr_irq"] == 0,
         "immediate IRQ mask/clear")
    need(regs["p5_fault_pre_pending"] == 1 and
         regs["p5_fault_pre_irq"] == 0,
         "fault-phase coalesced pending")
    need(regs["p5_fault_irq"] == 2 and regs["p5_fault_pending"] == 1 and
         regs["p5_fault_result"] == 6 and
         (regs["p5_fault_status"] & 0x0F) == 0x09 and
         regs["p5_fault_last"] == 0x00040106 and
         regs["p5_fault_data"] == 8,
         f"fault IRQ immediate under coalescing "
         f"irq={regs['p5_fault_irq']:#x}")
    need(regs["p5_fault_clr_irq"] == 0 and
         regs["p5_fault_clr_pending"] == 1 and
         (regs["p5_fault_clr_status"] & 0x0F) == 0x09,
         "fault W1C keeps latch and completion pending")
    need(regs["p4_recover_status"] == 0x03 and
         regs["p4_recover_count"] == 0 and
         regs["p4_recover_seq"] == 0,
         "phase4 valid apply clean")

    # --- phase 6: abort/wipe/disable/reset exact metadata ---
    need(regs["p6_wipe_status"] == 0x13 and regs["p6_wipe_tail"] == 0 and
         regs["p6_wipe_count"] == 0 and regs["p6_wipe_seq"] == 0 and
         regs["p6_wipe_last"] == 0 and regs["p6_wipe_aborts"] == 1 and
         regs["p6_wipe_commits"] == 0 and regs["p6_wipe_irq"] == 0 and
         regs["p6_wipe_enq"] == 6 and regs["p6_wipe_disc"] == 5 and
         regs["p6_wipe_high"] == 0 and regs["p6_wipe_qcount"] == 0 and
         regs["p6_wipe_status_evq"] == 1,
         f"wipe abort metadata aborts={regs['p6_wipe_aborts']} "
         f"disc={regs['p6_wipe_disc']} evq={regs['p6_wipe_status_evq']:#x}")
    need(rec(open(dump_p6, "rb").read(), 0, entry=64) ==
         [MCU_CQ_MAGIC, ev_w1(2, 1, 0, 0), 0, 0x5100, 0, 0x600, 0xE100, 0],
         "wipe restart record")
    need(regs["p6_restart_tail"] == 64 and regs["p6_restart_count"] == 1 and
         regs["p6_restart_seq"] == 1 and
         regs["p6_restart_last"] == ev_w1(2, 1, 0, 0) and
         regs["p6_restart_commits"] == 1 and
         16 <= regs["p6_restart_writes"] <= 32,
         f"wipe restart counters writes={regs['p6_restart_writes']}")
    need(regs["p6_dis_status"] == 0x11 and
         regs["p6_dis_tail"] == 64 and regs["p6_dis_count"] == 1 and
         regs["p6_dis_seq"] == 1 and regs["p6_dis_aborts"] == 2 and
         regs["p6_dis_commits"] == 1 and regs["p6_dis_irq"] == 0 and
         regs["p6_dis_enq"] == 11 and regs["p6_dis_disc"] == 8 and
         regs["p6_dis_qcount"] == 0,
         f"disable abort metadata status={regs['p6_dis_status']:#x} "
         f"disc={regs['p6_dis_disc']}")
    need(regs["p6_reenable_status"] == 0x13,
         f"re-enable status {regs['p6_reenable_status']:#x}")
    need(regs["p6_rst_ctl"] == 0 and
         (regs["p6_rst_status"] & ~0x10) == 0 and
         regs["p6_rst_base"] == 0 and regs["p6_rst_size"] == 0 and
         regs["p6_rst_entry"] == 0 and regs["p6_rst_cfg_base"] == 0 and
         regs["p6_rst_tail"] == 0 and regs["p6_rst_count"] == 0 and
         regs["p6_rst_seq"] == 0 and regs["p6_rst_last"] == 0 and
         regs["p6_rst_irq"] == 0 and regs["p6_rst_irq_mask"] == 0,
         "reset command clears config/state/irq")
    need(regs["p6_rst_cfg_count"] == 1 and regs["p6_rst_aborts"] == 3 and
         regs["p6_rst_commits"] == 1 and regs["p6_rst_enq"] == 16 and
         regs["p6_rst_disc"] == 12 and regs["p6_rst_high"] == 0 and
         regs["p6_rst_qcount"] == 0 and regs["p6_rst_evq_ctl"] == 0 and
         regs["p6_rst_evq_thr"] == 1 and regs["p6_rst_evq_timer"] == 0 and
         (regs["p6_rst_evq_status"] & 0xFF) == 1,
         f"reset command diagnostic evidence aborts={regs['p6_rst_aborts']} "
         f"disc={regs['p6_rst_disc']} enq={regs['p6_rst_enq']}")

    # --- phase 7: opt-in persistence ---
    need(regs["p7_pre_count"] == 1 and regs["p7_pre_commits"] == 2,
         "phase7 pre-reset event")
    need(regs["p7_ctl"] == 1 and
         (regs["p7_status"] & 0x0F) == 0x03 and
         regs["p7_base"] == RING1 and regs["p7_base_hi"] == 0 and
         regs["p7_size"] == 0x400 and regs["p7_entry"] == 32 and
         regs["p7_cfg_base"] == RING1 and regs["p7_cfg_size"] == 0x400 and
         regs["p7_cfg_entry"] == 32 and regs["p7_irq_mask"] == 3 and
         regs["p7_evq_ctl"] == 1 and regs["p7_evq_thr"] == 7 and
         regs["p7_evq_timer"] == 1234 and regs["p7_evq_persist"] == 1,
         f"opt-in persisted config status={regs['p7_status']:#x} "
         f"thr={regs['p7_evq_thr']} timer={regs['p7_evq_timer']}")
    for name in ("p7_tail", "p7_count", "p7_seq", "p7_last", "p7_faults",
                 "p7_last_fault", "p7_fault_addr", "p7_fault_data", "p7_irq",
                 "p7_writes", "p7_last_cycles", "p7_commits",
                 "p7_cfg_count", "p7_aborts", "p7_evq_qcount", "p7_evq_enq",
                 "p7_evq_disc", "p7_evq_full", "p7_evq_high",
                 "p7_evq_pending", "p7_evq_events", "p7_evq_raised",
                 "p7_evq_thr_hits", "p7_evq_timer_hits",
                 "p7_evq_last_cycles", "p7_evq_result"):
        need(regs[name] == 0, f"{name} not runtime-cleared across persist reset: "
             f"{regs[name]:#x}")
    need(regs["p7_evq_status"] == 0x141,
         f"phase7 persisted status {regs['p7_evq_status']:#x}")
    need(regs["p7_post_tail"] == 32 and regs["p7_post_count"] == 1 and
         regs["p7_post_seq"] == 1 and
         regs["p7_post_last"] == ev_w1(4, 2, 0, 0) and
         regs["p7_post_writes"] == 8 and regs["p7_post_commits"] == 1 and
         regs["p7_post_irq"] == 0 and regs["p7_post_pending"] == 1 and
         regs["p7_post_events"] == 1 and regs["p7_post_raised"] == 0 and
         (regs["p7_post_status"] & 0x10) != 0,
         f"phase7 post-reset event status={regs['p7_post_status']:#x}")
    need(rec(open(dump_p7, "rb").read(), 0) ==
         [MCU_CQ_MAGIC, ev_w1(4, 2, 0, 0), 0, 0x5500, 0, 0xA00, 0xE500, 0],
         "phase7 post-reset record")
    need(regs["p7_off_ctl"] == 0 and regs["p7_off_status"] == 0 and
         regs["p7_off_base"] == 0 and regs["p7_off_size"] == 0 and
         regs["p7_off_entry"] == 0 and regs["p7_off_cfg_base"] == 0 and
         regs["p7_off_irq_mask"] == 0 and regs["p7_off_evq_ctl"] == 0 and
         regs["p7_off_evq_thr"] == 1 and regs["p7_off_evq_timer"] == 0 and
         regs["p7_off_evq_persist"] == 0 and
         regs["p7_off_evq_status"] == 1 and regs["p7_off_evq_enq"] == 0 and
         regs["p7_off_evq_pending"] == 0,
         "persist opt-in disabled restores default reset-clears")

    # --- phase 8: legacy A2d firmware fallback ---
    need(regs["p8_cq_status"] == 1 and regs["p8_cq_base"] == RING3 and
         regs["p8_cq_count0"] == 0 and regs["p8_cq_tail"] == 0x20 and
         regs["p8_cq_count"] == 1 and regs["p8_cq_seq"] == 1 and
         regs["p8_cq_last"] == ev_w1(0, 0, MCU_CQ_STATUS_RESET,
                                     MCU_CQ_FLAG_RESET),
         "legacy A2d fallback record counters")
    need(regs["p8_hwcq_commits"] == 0 and regs["p8_hwcq_status"] == 0,
         "legacy path leaves HWCQ unconfigured/disabled")
    need(rec(open(dump_p8, "rb").read(), 0) ==
         [MCU_CQ_MAGIC, ev_w1(0, 0, MCU_CQ_STATUS_RESET, MCU_CQ_FLAG_RESET),
          0, 0x4000, 0, 0, MCU_QUEUE_STATE_CONFIGURED, 0],
         "legacy A2d record contents")

    cyc = CYCLE_RE.search(out)
    cycles = int(cyc.group(1)) if cyc else -1
    print(f"PASS a2g_evq: cycles={cycles} "
          f"records={regs['p2_count']}+{regs['p3_count']}+"
          f"{regs['p4_count']} enq={regs['p6_rst_enq']} "
          f"disc={regs['p6_rst_disc']} aborts={regs['p6_rst_aborts']} "
          f"high={regs['p3_high']} "
          f"thr_hits={regs['p5_4_thr_hits']} "
          f"timer_cycles={regs['p5_timer_last_cycles']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
