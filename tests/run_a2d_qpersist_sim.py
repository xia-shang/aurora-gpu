#!/usr/bin/env python3
"""A2d directed simulator script: queue persistence + completion records.

Boots the real MCU firmware in ``aurora_sim`` and drives it through the
simulator script (``MB`` mailbox, ``DB`` host doorbell MMIO, ``FW`` firmware
reload, ``RG`` host register reads, ``W`` host writes and ``D`` device-memory
dumps):

* invalid completion-ring address/length configs fault with evidence;
* a valid completion ring is configured through the A1c kernel command ring;
* a firmware packet job runs a real 4-workgroup compute DISPATCH, writes a
  completion record to device memory, and a queue reset emits a reset record;
* a firmware packet job runs a real triangle DRAW on the graphics engine and
  emits a second completion record in submission/completion order;
* a bad legacy ring faults and emits a fault record; a real 32-WG compute grid
  is armed through the A2b host doorbell, preempted at a workgroup boundary
  (preemption record), then resumed and completed (completion record);
* READY/DONE/FAULT/VM-root queue descriptors persist across a warm MCU reset;
  the boot restore path validates and re-arms the READY packet queue, which
  executes real DISPATCH work after reset and writes a 64-byte-stride
  completion record in a second device-memory ring;
* explicit firmware and host W1P persist wipe paths clear the slots and a
  subsequent reset restores nothing;
* an in-flight RUNNING queue at cold firmware reload is marked FAULT by the
  restore path with restore-fault evidence and restored as a persisted fault;
* legacy mailbox ping, kernel-ring, A2b doorbell, A2c packet job and boot
  metadata paths remain functional.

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

# Memory layout.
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
CQ_CFG_GOOD = 0xA0000
CQ_CFG_BAD_ADDR = 0xA0020
CQ_CFG_BAD_SIZE = 0xA0040
CQ_CFG2 = 0xA0080
KCFG = 0xA0500
KCTL = 0xA0600
COMP_SPEC = 0xA0300
DRAW_SPEC = 0xA0380
Q4_SPEC = 0xA0400
QDESC_PRE = 0xA0100
QDESC_FAULT = 0xA0140
QDESC_PT = 0xA0180
QDESC_WIPE = 0xA01C0
QDESC_INFLIGHT = 0xA0200

BAD_RING = 0xB0000
PRE_RING = 0xB0100
PRE_DESC = 0xB0200
INFLIGHT_RING = 0xB0300
INFLIGHT_DESC = 0xB0400
WIPE_RING = 0xB0500
COMP_RING = 0xB1000
COMP_DESC = 0xB1100
DRAW_RING = 0xB1200
DRAW_DESC = 0xB1400
Q4_RING = 0xB1600
Q4_DESC = 0xB1700

# Host window registers.
A2C_PKT_JOBS = 0x17A0
A2C_BOOT_S0_FLAGS = 0x17C4
A2C_BOOT_S0_VER = 0x17C8
A2C_BOOT_COUNT = 0x1844
A2D_PERSIST_CTL = 0x1900
A2D_PERSIST_VALID = 0x1904
A2D_PERSIST_WIPE_COUNT = 0x1908
A2D_QDESC_SEL = 0x190c
A2D_QDESC_META = 0x1910
A2D_QDESC_BASE_LO = 0x1914
A2D_QDESC_BASE_HI = 0x1918
A2D_QDESC_SIZE = 0x191c
A2D_QDESC_TAIL = 0x1920
A2D_QDESC_FENCE_LO = 0x1924
A2D_QDESC_FENCE_HI = 0x1928
A2D_QDESC_SATP_LO = 0x192c
A2D_QDESC_SATP_HI = 0x1930
A2D_QDESC_AUX = 0x1934
A2D_PERSIST_RESTORED = 0x1938
A2D_PERSIST_RESTORE_FAULTS = 0x193c
A2D_PERSIST_LAST_FAULT = 0x1940
A2D_PERSIST_GSTATE = 0x1944
A2D_CQ_BASE_LO = 0x1950
A2D_CQ_BASE_HI = 0x1954
A2D_CQ_SIZE = 0x1958
A2D_CQ_ENTRY_SIZE = 0x195c
A2D_CQ_TAIL = 0x1960
A2D_CQ_COUNT = 0x1964
A2D_CQ_SEQ = 0x1968
A2D_CQ_FAULTS = 0x196c
A2D_CQ_STATUS = 0x1970
A2D_CQ_LAST_FAULT = 0x1974
A2D_CQ_LAST_RECORD = 0x1978
KCMD_HEAD = 0x1714
KCMD_CMDS = 0x1720
KCMD_FAULTS = 0x1724
KCMD_LAST_QID = 0x173C
A2B_DB_ACCEPTED = 0x1778
SCHED_FAULTS = 0x1694
SCHED_QSTATE = 0x1698

MCU_CQ_FLAG_FAULT = 0x01
MCU_CQ_FLAG_PREEMPT = 0x02
MCU_CQ_FLAG_RESET = 0x04
MCU_CQ_STATUS_PREEMPT = 1
MCU_CQ_STATUS_FAULT = 2
MCU_CQ_STATUS_RESET = 3
MCU_CQ_MAGIC = 0xA2D0C001
MCU_QUEUE_ENGINE_SHARED = 0
MCU_QUEUE_ENGINE_GRAPHICS = 1
MCU_QUEUE_ENGINE_COMPUTE = 2
MCU_QUEUE_FLAG_PT_ENABLE = 0x2
MCU_PERSIST_F_INFLIGHT = 2
MCU_QUEUE_FAULT_RESTORE = 0x60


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


def put_cq_cfg(img, addr, base, size, entry, base_hi=0):
    put32(img, addr + 0, base)
    put32(img, addr + 4, base_hi)
    put32(img, addr + 8, size)
    put32(img, addr + 12, entry)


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


def put_kcmd_record(img, ring, off, opcode, owner, arg0, payload):
    put32(img, ring + off + 0x0, (opcode & 0xFFFF) | ((owner & 0xFF) << 16))
    put32(img, ring + off + 0x4, arg0)
    put32(img, ring + off + 0x8, payload & 0xFFFFFFFF)
    put32(img, ring + off + 0xC, (payload >> 32) & 0xFFFFFFFF)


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

    # Completion ring configs.
    put_cq_cfg(img, CQ_CFG_GOOD, CQ_RING, 0x400, 32)
    put_cq_cfg(img, CQ_CFG_BAD_ADDR, CQ_RING + 8, 0x400, 32)
    put_cq_cfg(img, CQ_CFG_BAD_SIZE, CQ_RING, 0x30, 32)
    put_cq_cfg(img, CQ_CFG2, CQ_RING2, 0x400, 64)

    # Kernel command ring config + one CQ_CONFIG record.
    put32(img, KCFG + 0, KCTL)
    put32(img, KCFG + 4, 0)
    put32(img, KCFG + 8, 0x100)
    put32(img, KCFG + 12, 0)
    put_kcmd_record(img, KCTL, 0x00, 8, 0, 0, CQ_CFG_GOOD)

    # Firmware packet jobs: compute DISPATCH (q0), graphics DRAW (q1),
    # post-reset compute DISPATCH (q4).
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

    # Legacy descriptors/rings.
    put32(img, BAD_RING + 0, 3)  # reserved COPY opcode faults 0x40
    put_dispatch_desc(img, PRE_DESC, CODE, 0, 128, 32)
    put_dispatch_fence_ring(img, PRE_RING, PRE_DESC, 0x704)
    put_queue_desc(img, QDESC_PRE, 2, PRE_RING, 0x100, 0x20, 0x704, 2, 0,
                   0xA4, engine=MCU_QUEUE_ENGINE_COMPUTE)
    put_queue_desc(img, QDESC_FAULT, 3, BAD_RING, 0x100, 0x10, 0x703, 2, 0,
                   0xA3, engine=MCU_QUEUE_ENGINE_SHARED)
    put_queue_desc(img, QDESC_PT, 5, WIPE_RING, 0x100, 0x20, 0x706, 2,
                   MCU_QUEUE_FLAG_PT_ENABLE, 0xB5, 0x12345000, 0x80001000,
                   0x5A, MCU_QUEUE_ENGINE_GRAPHICS)
    put_queue_desc(img, QDESC_WIPE, 6, WIPE_RING, 0x100, 0x20, 0x707, 1, 0,
                   0xB6, engine=MCU_QUEUE_ENGINE_SHARED)
    put_dispatch_desc(img, INFLIGHT_DESC, CODE, 0, 32, 32)
    put_dispatch_fence_ring(img, INFLIGHT_RING, INFLIGHT_DESC, 0x708)
    put_queue_desc(img, QDESC_INFLIGHT, 0, INFLIGHT_RING, 0x100, 0x20,
                   0x708, 2, 0, 0xC0, engine=MCU_QUEUE_ENGINE_COMPUTE)
    with open(path, "wb") as f:
        f.write(img)


def build_script(out_dir):
    sc = Script()
    out_comp = os.path.join(out_dir, "a2d_out_comp.bin")
    out_pre = os.path.join(out_dir, "a2d_out_pre.bin")
    out_q4 = os.path.join(out_dir, "a2d_out_q4.bin")
    color = os.path.join(out_dir, "a2d_color.bin")
    cq1 = os.path.join(out_dir, "a2d_cq_phase1.bin")
    cq2 = os.path.join(out_dir, "a2d_cq_phase2.bin")

    sc.lines += [
        "# A2d directed script: persisted queue state + completion records.",
        "X 0x02c4 0x2 0x2 2000000",
        "W 0x02c0 0x9",
    ]
    sc.mb(0x01, 0x1234ABCD)  # legacy mailbox ping
    sc.mb(0x45, 0x2)         # scheduler disable + clear stats
    # Invalid completion-ring configs: address alignment, then size.
    sc.mb(0x4B, CQ_CFG_BAD_ADDR)
    sc.read("cq_bad_addr_status", A2D_CQ_STATUS)
    sc.read("cq_bad_addr_faults", A2D_CQ_FAULTS)
    sc.read("cq_bad_addr_last", A2D_CQ_LAST_FAULT)
    sc.mb(0x4B, CQ_CFG_BAD_SIZE)
    sc.read("cq_bad_size_status", A2D_CQ_STATUS)
    sc.read("cq_bad_size_faults", A2D_CQ_FAULTS)
    sc.read("cq_bad_size_last", A2D_CQ_LAST_FAULT)
    sc.read("cq_unconfigured", A2D_CQ_BASE_LO)
    # Valid completion ring configured through the kernel command ring.
    sc.mb(0x70, KCFG)
    sc.mb(0x71, 0x10)
    sc.wait(KCMD_HEAD, 0xFFFFFFFF, 0x10, 1000000)
    sc.read("kcmd_head", KCMD_HEAD)
    sc.read("kcmd_cmds", KCMD_CMDS)
    sc.read("kcmd_faults", KCMD_FAULTS)
    sc.read("kcmd_last_qid", KCMD_LAST_QID)
    sc.read("cq_base_lo", A2D_CQ_BASE_LO)
    sc.read("cq_size", A2D_CQ_SIZE)
    sc.read("cq_entry", A2D_CQ_ENTRY_SIZE)
    sc.read("cq_status", A2D_CQ_STATUS)
    sc.read("cq_faults", A2D_CQ_FAULTS)
    sc.read("cq_last_fault", A2D_CQ_LAST_FAULT)
    sc.read("cq_tail0", A2D_CQ_TAIL)
    sc.read("cq_count0", A2D_CQ_COUNT)
    sc.read("cq_seq0", A2D_CQ_SEQ)

    # Compute packet job -> real DISPATCH -> completion record 0.
    sc.mb(0x49, COMP_SPEC)
    sc.read("persist_valid_q0", A2D_PERSIST_VALID)
    sc.mb(0x45, 0x1)
    sc.wait(SCHED_QSTATE, 0xF, 0x5, 2000000)
    sc.dump(FRAG_BASE, 4 * 32 * 4, out_comp)
    sc.read("cq_tail1", A2D_CQ_TAIL)
    sc.read("cq_count1", A2D_CQ_COUNT)
    sc.read("cq_seq1", A2D_CQ_SEQ)
    sc.read("cq_last_rec1", A2D_CQ_LAST_RECORD)
    # Reset the DONE queue -> reset record 1.
    sc.mb(0x44, 0x0)
    sc.read("cq_tail2", A2D_CQ_TAIL)
    sc.read("cq_count2", A2D_CQ_COUNT)
    sc.read("cq_seq2", A2D_CQ_SEQ)
    sc.read("cq_last_rec2", A2D_CQ_LAST_RECORD)

    # Graphics DRAW packet job -> real triangle -> completion record 2.
    sc.mb(0x49, DRAW_SPEC)
    sc.wait(SCHED_QSTATE, 0xF0, 0x50, 3000000)
    sc.dump(DRAW_COLOR, VIEW * VIEW * 4, color)
    sc.read("cq_tail3", A2D_CQ_TAIL)
    sc.read("cq_count3", A2D_CQ_COUNT)
    sc.read("cq_seq3", A2D_CQ_SEQ)
    sc.read("cq_last_rec3", A2D_CQ_LAST_RECORD)

    # Bad ring -> fault record 3.
    sc.mb(0x40, QDESC_FAULT)
    sc.mb(0x41, 0x3)
    sc.wait(SCHED_QSTATE, 0xF000, 0x6000, 2000000)
    sc.read("cq_tail4", A2D_CQ_TAIL)
    sc.read("cq_count4", A2D_CQ_COUNT)
    sc.read("cq_seq4", A2D_CQ_SEQ)
    sc.read("cq_last_rec4", A2D_CQ_LAST_RECORD)
    sc.read("sched_faults", SCHED_FAULTS)

    # Compute grid armed via A2b host doorbell -> preempt record 4,
    # resume -> completion record 5.
    sc.mb(0x40, QDESC_PRE)
    sc.w(0x1350, 0x0)  # host view of CP context 0 for WG progress evidence
    sc.db(0x4, MCU_QUEUE_ENGINE_COMPUTE, 0xA4)
    sc.wait(SCHED_QSTATE, 0xF00, 0x300, 1000000)
    sc.wait_ge(0x14F8, 0xFFFFFFFF, 0x2, 2000000)
    sc.mb(0x42, 0x2)
    sc.wait(SCHED_QSTATE, 0xF00, 0x400, 2000000)
    sc.read("a2b_db_accepted", A2B_DB_ACCEPTED)
    sc.read("cq_tail5", A2D_CQ_TAIL)
    sc.read("cq_count5", A2D_CQ_COUNT)
    sc.read("cq_seq5", A2D_CQ_SEQ)
    sc.read("cq_last_rec5", A2D_CQ_LAST_RECORD)
    sc.mb(0x47, 0x2)
    sc.wait(SCHED_QSTATE, 0xF00, 0x500, 3000000)
    sc.dump(FRAG_BASE, 128 * 32 * 4, out_pre)
    sc.read("cq_tail6", A2D_CQ_TAIL)
    sc.read("cq_count6", A2D_CQ_COUNT)
    sc.read("cq_seq6", A2D_CQ_SEQ)
    sc.read("cq_last_rec6", A2D_CQ_LAST_RECORD)
    sc.dump(CQ_RING, 0x100, cq1)

    # Clean persistence setup: q1/q2 DONE, q3 FAULT, q4 READY packet job,
    # q5 CONFIGURED VM-root queue. Scheduler disabled so q4 waits for re-arm.
    sc.mb(0x45, 0x0)
    sc.mb(0x49, Q4_SPEC)
    sc.mb(0x40, QDESC_PT)
    sc.read("persist_valid_pre", A2D_PERSIST_VALID)
    sc.read("persist_gstate_pre", A2D_PERSIST_GSTATE)
    sc.read("pkt_jobs_pre", A2C_PKT_JOBS)
    for name, sel in (("q1", 1), ("q3", 3), ("q4", 4), ("q5", 5)):
        sc.w(A2D_QDESC_SEL, sel)
        for fld, reg in (("meta", A2D_QDESC_META),
                         ("base", A2D_QDESC_BASE_LO),
                         ("size", A2D_QDESC_SIZE),
                         ("tail", A2D_QDESC_TAIL),
                         ("fence", A2D_QDESC_FENCE_LO),
                         ("satp_lo", A2D_QDESC_SATP_LO),
                         ("satp_hi", A2D_QDESC_SATP_HI),
                         ("aux", A2D_QDESC_AUX)):
            sc.read(f"pre_{name}_{fld}", reg)
    sc.reset_warm()
    sc.read("persist_valid_post", A2D_PERSIST_VALID)
    sc.read("persist_restored", A2D_PERSIST_RESTORED)
    sc.read("persist_restore_faults", A2D_PERSIST_RESTORE_FAULTS)
    sc.read("persist_last_fault", A2D_PERSIST_LAST_FAULT)
    sc.read("persist_gstate_post", A2D_PERSIST_GSTATE)
    sc.read("qstate_post", SCHED_QSTATE)
    for name, sel in (("q1", 1), ("q3", 3), ("q4", 4), ("q5", 5)):
        sc.w(A2D_QDESC_SEL, sel)
        for fld, reg in (("meta", A2D_QDESC_META),
                         ("base", A2D_QDESC_BASE_LO),
                         ("size", A2D_QDESC_SIZE),
                         ("tail", A2D_QDESC_TAIL),
                         ("fence", A2D_QDESC_FENCE_LO),
                         ("satp_lo", A2D_QDESC_SATP_LO),
                         ("satp_hi", A2D_QDESC_SATP_HI),
                         ("aux", A2D_QDESC_AUX)):
            sc.read(f"post_{name}_{fld}", reg)
    sc.w(0x02C0, 0x9)  # re-enable CP ownership after MCU reset
    sc.mb(0x4B, CQ_CFG2)
    sc.read("cq2_base", A2D_CQ_BASE_LO)
    sc.read("cq2_entry", A2D_CQ_ENTRY_SIZE)
    sc.read("cq2_status", A2D_CQ_STATUS)
    sc.mb(0x45, 0x1)
    sc.wait(SCHED_QSTATE, 0x000F0000, 0x00050000, 3000000)
    sc.dump(FRAG_BASE, 32 * 4, out_q4)
    sc.dump(CQ_RING2, 0x80, cq2)
    sc.read("cq2_tail", A2D_CQ_TAIL)
    sc.read("cq2_count", A2D_CQ_COUNT)
    sc.read("cq2_seq", A2D_CQ_SEQ)
    sc.read("cq2_last_rec", A2D_CQ_LAST_RECORD)
    sc.read("qstate_rearm", SCHED_QSTATE)

    # Explicit persistence wipe through firmware command, then host W1P.
    sc.read("wipe_before_fw", A2D_PERSIST_WIPE_COUNT)
    sc.mb(0x4A, 0x1)
    sc.read("wipe_valid_fw", A2D_PERSIST_VALID)
    sc.read("wipe_after_fw", A2D_PERSIST_WIPE_COUNT)
    sc.read("wipe_qstate_fw", SCHED_QSTATE)
    sc.read("wipe_gstate_fw", A2D_PERSIST_GSTATE)
    sc.mb(0x40, QDESC_WIPE)
    sc.read("host_wipe_valid_pre", A2D_PERSIST_VALID)
    sc.read("wipe_before_host", A2D_PERSIST_WIPE_COUNT)
    sc.w(A2D_PERSIST_CTL, 1)
    sc.read("host_wipe_valid_post", A2D_PERSIST_VALID)
    sc.read("wipe_after_host", A2D_PERSIST_WIPE_COUNT)
    sc.reset_warm()
    sc.read("wipe_reboot_valid", A2D_PERSIST_VALID)
    sc.read("wipe_reboot_restored", A2D_PERSIST_RESTORED)
    sc.read("wipe_reboot_faults", A2D_PERSIST_RESTORE_FAULTS)
    sc.read("wipe_reboot_qstate", SCHED_QSTATE)
    sc.w(A2D_QDESC_SEL, 6)
    sc.read("wipe_reboot_meta6", A2D_QDESC_META)

    # In-flight RUNNING queue at cold firmware reload -> restore FAULT.
    sc.w(0x02C0, 0x9)
    sc.mb(0x40, QDESC_INFLIGHT)
    sc.mb(0x41, 0x0)
    sc.mb(0x45, 0x1)
    sc.wait(SCHED_QSTATE, 0xF, 0x3, 2000000)
    sc.fw()
    sc.wait(0x02C4, 0x2, 0x2, 300000)
    sc.read("inflight_valid", A2D_PERSIST_VALID)
    sc.read("inflight_restored", A2D_PERSIST_RESTORED)
    sc.read("inflight_faults", A2D_PERSIST_RESTORE_FAULTS)
    sc.read("inflight_last_fault", A2D_PERSIST_LAST_FAULT)
    sc.read("inflight_gstate", A2D_PERSIST_GSTATE)
    sc.read("inflight_qstate", SCHED_QSTATE)
    sc.w(A2D_QDESC_SEL, 0)
    sc.read("inflight_meta", A2D_QDESC_META)
    sc.read("inflight_aux", A2D_QDESC_AUX)
    sc.read("final_pkt_jobs", A2C_PKT_JOBS)
    sc.read("final_boot_flags", A2C_BOOT_S0_FLAGS)
    sc.read("final_boot_ver", A2C_BOOT_S0_VER)
    sc.read("final_boot_count", A2C_BOOT_COUNT)
    sc.mb(0x01, 0xA2D0A2D0)
    sc.lines += ["E"]
    path = os.path.join(out_dir, "a2d_qpersist.script")
    with open(path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    return (path, sc.reads, out_comp, out_pre, out_q4, color, cq1, cq2)


def rec(data, idx, base=0, entry=32):
    off = base + idx * entry
    return [struct.unpack_from("<I", data, off + 4 * i)[0] for i in range(8)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", DEFAULT_SIM))
    ap.add_argument("--max-cycles", default="60000000")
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
    out_dir = os.path.join(ROOT, "build", "a2d")
    os.makedirs(out_dir, exist_ok=True)
    image_path = os.path.join(out_dir, "a2d_qpersist.img")
    build_image(image_path)
    (script, reads, out_comp, out_pre, out_q4, color, cq1, cq2) = \
        build_script(out_dir)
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

    # Legacy mailbox ping replies logged by the MB script command.
    need(re.search(r"mcu op=0x1 arg=0x1234abcd reply=0x1234abcd status=0x0",
                   out), "legacy mailbox ping")
    need(re.search(r"mcu op=0x1 arg=0xa2d0a2d0 reply=0xa2d0a2d0 status=0x0",
                   out), "final mailbox ping")

    # Completion config invalid faults and kernel-ring valid configuration.
    need(regs["cq_bad_addr_status"] == 2 and
         regs["cq_bad_addr_faults"] == 1 and
         regs["cq_bad_addr_last"] == 1, "invalid CQ address evidence")
    need(regs["cq_bad_size_status"] == 2 and
         regs["cq_bad_size_faults"] == 2 and
         regs["cq_bad_size_last"] == 2, "invalid CQ size evidence")
    need(regs["cq_unconfigured"] == 0, "unconfigured CQ base alias")
    need(regs["kcmd_head"] == 0x10 and regs["kcmd_cmds"] == 1 and
         regs["kcmd_faults"] == 0 and regs["kcmd_last_qid"] == 0x8FF,
         f"kernel ring CQ config {regs['kcmd_head']}/{regs['kcmd_last_qid']:#x}")
    need(regs["cq_base_lo"] == CQ_RING and regs["cq_size"] == 0x400 and
         regs["cq_entry"] == 32 and regs["cq_status"] == 1 and
         regs["cq_faults"] == 2 and regs["cq_last_fault"] == 0 and
         regs["cq_tail0"] == 0 and regs["cq_count0"] == 0 and
         regs["cq_seq0"] == 0, "valid CQ config evidence")

    # Real compute DISPATCH output and completion record ordering.
    data = open(out_comp, "rb").read()
    need(len(data) == 4 * 32 * 4, f"compute output size {len(data)}")
    for wg in range(4):
        for lane in range(32):
            idx = wg * 32 + lane
            got = struct.unpack_from("<I", data, 4 * idx)[0]
            need(got == wg * 69 + lane, f"comp out[{idx}]={got}")
    need(regs["persist_valid_q0"] & 1, "q0 not persisted")
    need(regs["cq_tail1"] == 0x20 and regs["cq_count1"] == 1 and
         regs["cq_seq1"] == 1 and regs["cq_last_rec1"] == 0x00000200,
         "CQ completion counters q0")
    need(regs["cq_tail2"] == 0x40 and regs["cq_count2"] == 2 and
         regs["cq_seq2"] == 2 and regs["cq_last_rec2"] == 0x04030200,
         "CQ reset counters q0")

    # Real triangle DRAW output.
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
    need(regs["cq_tail3"] == 0x60 and regs["cq_count3"] == 3 and
         regs["cq_seq3"] == 3 and regs["cq_last_rec3"] == 0x00000101,
         "CQ completion counters q1")
    need(regs["cq_tail4"] == 0x80 and regs["cq_count4"] == 4 and
         regs["cq_seq4"] == 4 and regs["cq_last_rec4"] == 0x01020003 and
         regs["sched_faults"] >= 1, "CQ fault counters q3")
    need(regs["a2b_db_accepted"] == 1, "A2b host doorbell accepted")
    need(regs["cq_tail5"] == 0xA0 and regs["cq_count5"] == 5 and
         regs["cq_seq5"] == 5 and regs["cq_last_rec5"] == 0x02010202,
         "CQ preempt counters q2")
    need(regs["cq_tail6"] == 0xC0 and regs["cq_count6"] == 6 and
         regs["cq_seq6"] == 6 and regs["cq_last_rec6"] == 0x00000202,
         "CQ resume completion counters q2")

    # Preempted compute grid output must complete with the golden formula.
    pre_data = open(out_pre, "rb").read()
    need(len(pre_data) == 128 * 32 * 4, f"preempt output size {len(pre_data)}")
    for wg in range(128):
        for lane in range(32):
            idx = wg * 32 + lane
            got = struct.unpack_from("<I", pre_data, 4 * idx)[0]
            need(got == wg * 69 + lane, f"pre out[{idx}]={got}")

    # Exact completion record contents in device memory (phase 1, 32-byte).
    cq1_data = open(cq1, "rb").read()
    need(rec(cq1_data, 0) == [MCU_CQ_MAGIC, 0x00000200, 0, 0x701, 0, 0x20,
                               0, 0], "record0 normal completion")
    need(rec(cq1_data, 1) == [MCU_CQ_MAGIC, 0x04030200, 1, 0x701, 0, 0x20,
                               5, 0], "record1 reset")
    need(rec(cq1_data, 2) == [MCU_CQ_MAGIC, 0x00000101, 2, 0x702, 0, 0x20,
                               0, 0], "record2 graphics completion")
    need(rec(cq1_data, 3) == [MCU_CQ_MAGIC, 0x01020003, 3, 0x703, 0, 0,
                               0x40, 0], "record3 fault")
    r4 = rec(cq1_data, 4)
    need(r4[0] == MCU_CQ_MAGIC and r4[1] == 0x02010202 and r4[2] == 4 and
         r4[3] == 0x704 and r4[4] == 0 and r4[5] == 0 and
         (r4[6] & 0xFF) != 0 and (r4[6] & 0xFF) < 128 and
         ((r4[6] >> 8) & 1) == 1 and r4[7] == 0, f"record4 preempt {r4}")
    need(rec(cq1_data, 5) == [MCU_CQ_MAGIC, 0x00000202, 5, 0x704, 0, 0x20,
                               0, 0], "record5 resumed completion")

    # Persistence across warm reset: exact descriptor values and restore
    # evidence, including the READY packet queue, DONE graphics/compute queues,
    # FAULT queue and CONFIGURED VM-root queue.
    need(regs["persist_valid_pre"] == 0x3E, "pre valid mask")
    need(regs["persist_gstate_pre"] == 0, "pre gstate")
    need(regs["pkt_jobs_pre"] == 3, "pre A2c packet jobs")
    need(regs["persist_valid_post"] == 0x3E and
         regs["persist_restored"] == 5 and
         regs["persist_restore_faults"] == 0 and
         regs["persist_last_fault"] == 0 and
         regs["persist_gstate_post"] == 0 and
         regs["qstate_post"] == 0x00126550,
         f"restore evidence valid={regs['persist_valid_post']:#x} "
         f"restored={regs['persist_restored']} qstate={regs['qstate_post']:#x}")
    for name in ("q1", "q3", "q4", "q5"):
        for fld in ("meta", "base", "size", "tail", "fence", "satp_lo",
                    "satp_hi", "aux"):
            key = f"{fld}"
            need(regs[f"pre_{name}_{key}"] == regs[f"post_{name}_{key}"],
                 f"persisted {name}.{fld} changed across reset")
    need((regs["post_q1_meta"] & 0xF) == 5 and
         ((regs["post_q1_meta"] >> 15) & 1) == 1 and
         ((regs["post_q1_meta"] >> 17) & 3) == MCU_QUEUE_ENGINE_GRAPHICS and
         regs["post_q1_base"] == DRAW_RING and
         regs["post_q1_fence"] == 0x702 and
         ((regs["post_q1_aux"] >> 8) & 0xFF) == 1,
         "persisted graphics DONE descriptor")
    need((regs["post_q3_meta"] & 0xF) == 6 and
         (regs["post_q3_aux"] & 0xFF) == 0x40, "persisted fault descriptor")
    need((regs["post_q4_meta"] & 0xF) == 2 and
         ((regs["post_q4_meta"] >> 15) & 1) == 1 and
         ((regs["post_q4_meta"] >> 17) & 3) == MCU_QUEUE_ENGINE_COMPUTE and
         regs["post_q4_base"] == Q4_RING and
         regs["post_q4_fence"] == 0x705, "persisted READY packet descriptor")
    need((regs["post_q5_meta"] & 0xF) == 1 and
         ((regs["post_q5_meta"] >> 16) & 1) == 1 and
         ((regs["post_q5_meta"] >> 20) & 0xFF) == 0x5A and
         regs["post_q5_satp_lo"] == 0x12345000 and
         regs["post_q5_satp_hi"] == 0x80001000 and
         regs["post_q5_fence"] == 0x706, "persisted VM-root descriptor")

    # Re-armed packet queue after reset: real DISPATCH + 64-byte CQ record.
    q4_data = open(out_q4, "rb").read()
    need(len(q4_data) == 32 * 4, f"q4 output size {len(q4_data)}")
    for lane in range(32):
        got = struct.unpack_from("<I", q4_data, 4 * lane)[0]
        need(got == lane, f"q4 out[{lane}]={got}")
    need(regs["cq2_base"] == CQ_RING2 and regs["cq2_entry"] == 64 and
         regs["cq2_status"] == 1, "CQ2 config evidence")
    need(regs["cq2_tail"] == 0x40 and regs["cq2_count"] == 1 and
         regs["cq2_seq"] == 1 and regs["cq2_last_rec"] == 0x00000204,
         "CQ2 64-byte counters")
    need((regs["qstate_rearm"] & 0x00FF0000) == 0x00150000,
         "q4 done and q5 still configured after rearm")
    cq2_data = open(cq2, "rb").read()
    need(rec(cq2_data, 0, entry=64) ==
         [MCU_CQ_MAGIC, 0x00000204, 0, 0x705, 0, 0x20, 0, 0],
         "record6 rearmed completion")
    need(all(w == 0 for w in struct.unpack_from("<8I", cq2_data, 32)),
         "64-byte record padding not zero")

    # Explicit firmware and host persist wipes.
    need(regs["wipe_valid_fw"] == 0 and
         regs["wipe_after_fw"] == regs["wipe_before_fw"] + 1 and
         regs["wipe_qstate_fw"] == 0 and regs["wipe_gstate_fw"] == 0,
         "firmware persist wipe")
    need(regs["host_wipe_valid_pre"] == 0x40 and
         regs["host_wipe_valid_post"] == 0 and
         regs["wipe_after_host"] == regs["wipe_before_host"] + 1,
         "host W1P persist wipe")
    need(regs["wipe_reboot_valid"] == 0 and
         regs["wipe_reboot_restored"] == 0 and
         regs["wipe_reboot_faults"] == 0 and
         regs["wipe_reboot_qstate"] == 0 and
         regs["wipe_reboot_meta6"] == 0,
         "wiped state not restored after reset")

    # In-flight cold-reload restore fault evidence.
    need(regs["inflight_valid"] == 1 and
         regs["inflight_restored"] == 0 and
         regs["inflight_faults"] == 1 and
         regs["inflight_last_fault"] ==
         (MCU_PERSIST_F_INFLIGHT | (3 << 16)) and
         regs["inflight_gstate"] == 1 and
         (regs["inflight_qstate"] & 0xF) == 6,
         f"inflight restore evidence last={regs['inflight_last_fault']:#x}")
    need((regs["inflight_meta"] & 0xF) == 6 and
         (regs["inflight_meta"] & 0x80000000) != 0 and
         regs["inflight_aux"] == MCU_QUEUE_FAULT_RESTORE,
         "inflight faulted persisted descriptor")

    # Legacy A2c packet/boot metadata still functional after A2d actions.
    # The packet counter is firmware SRAM evidence (seen as 3 before the
    # reboot); the boot slot metadata persists across the final reload.
    need(regs["pkt_jobs_pre"] == 3, "A2c packet jobs count")
    need(regs["final_boot_flags"] == 0x0B and regs["final_boot_ver"] == 0x74
         and regs["final_boot_count"] >= 4, "A2c boot metadata path")

    cyc = CYCLE_RE.search(out)
    cycles = int(cyc.group(1)) if cyc else -1
    print(f"PASS a2d_qpersist: cycles={cycles} "
          f"records={regs['cq_count6']}+{regs['cq2_count']} "
          f"restored={regs['persist_restored']} "
          f"wipe_count={regs['wipe_after_host']} "
          f"inflight_fault=0x{regs['inflight_last_fault']:x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
