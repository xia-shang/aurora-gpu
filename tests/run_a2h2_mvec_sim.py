#!/usr/bin/env python3
"""A2h.2 full-RTL differential: bounded multi-vector message interrupts.

Drives the Verilator ``AuroraTop`` with a directed script and compares every
host register read and final device-memory dump against the independent
``tests/multi_vector_irq.py`` model (which extends the A2h single-vector
model with the disjoint ``A2H_MV_*`` window at ``0x26c0..0x271f``):

* reset defaults for both the legacy ``A2H_*`` and new ``A2H_MV_*`` windows
  (disabled, all vectors/sources masked, zero pending/delivered);
* legacy A2h queue arm/generation and preserved single-vector semantics;
* complete multi-vector control/fault matrix: invalid vector selector,
  reserved bits in every control, bad target address/high word, enable
  without valid target, and busy-write rejection;
* per-queue accepted doorbell, fault and external device-IRQ source routing
  to different vectors with real 4-byte-strobed device-memory writes,
  per-vector sticky pending/W1C ack/sent/delivered counters, source/vector
  mask and enable gating, and deterministic lowest-vector arbitration;
* legacy A2h + multi-vector shared-master arbitration (legacy wins) and a
  byte-exact target-region dump showing untouched neighbors/sentinels;
* real firmware boot: an A2g event-queue completion IRQ (HWCQ/EVQ window)
  and firmware mailbox reply IRQ edges both route through the external IRQ
  source into a vector write, with data change after acknowledge.

Exits with code 77 (CTest SKIP) when the simulator is not built.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import multi_vector_irq as mvm  # noqa: E402
import protected_doorbell as pdm  # noqa: E402

DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
FW_BIN = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")
FW_SRC = os.path.join(ROOT, "sw", "gpu-fw")
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLE_RE = re.compile(r"cycles=(\d+)")

L2_CTL = 0x1300
L2_STATUS = 0x1304
MCU_CTL = 0x02C0
MCU_STATUS = 0x02C4
MCU_IRQ_MASK = 0x02E0
A2B_DOORBELL_ACCEPTED = 0x1778
A2B_DOORBELL_PENDING = 0x1788

# A2g HWCQ/EVQ host window used to raise a real completion IRQ.
HWCQ_CFG_BASE_LO = 0x1A08
HWCQ_CFG_BASE_HI = 0x1A0C
HWCQ_CFG_SIZE = 0x1A10
HWCQ_CFG_ENTRY_SIZE = 0x1A14
HWCQ_CMD = 0x1A04
HWCQ_CTL = 0x1A00
HWCQ_IRQ_STATUS = 0x1A50
HWCQ_IRQ_MASK = 0x1A54
HWCQ_IRQ_CLEAR = 0x1A58
EVQ_EV_W1 = 0x1AC8
EVQ_EV_HEAD = 0x1ACC
EVQ_EV_PAYLOAD = 0x1AD0
EVQ_EV_FENCE_LO = 0x1AD4
EVQ_EV_FENCE_HI = 0x1AD8
EVQ_EV_SUBMIT = 0x1ADC

TGT_BASE = 0x30000
TGT_SIZE = 0x200
LEG_TGT_BASE = 0x30400
LEG_TGT_SIZE = 0x80
LEG_TGT = LEG_TGT_BASE + 0x04
HWCQ_RING = 0x50000


def tgt(v: int) -> int:
    return TGT_BASE + v * 0x40 + 0x04


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def mb(self, op: int, arg: int = 0, cycles: int = 2000000) -> None:
        self.lines.append(f"MB 0x{op:x} 0x{arg:x} {cycles}")

    def fw(self) -> None:
        self.lines.append(f"FW {FW_BIN}")

    def wait(self, addr: int, mask: int, value: int,
             cycles: int = 400000) -> None:
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {cycles}")

    def delay(self, cycles: int) -> None:
        self.lines.append(f"C {cycles}")

    def read(self, addr: int) -> None:
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr: int, size: int, path: str) -> None:
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def flush_l2(self) -> None:
        self.w(L2_CTL, 3)
        self.delay(8)
        self.wait(L2_STATUS, 0x2, 0x0, 2000000)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


class Rig:
    def __init__(self, initial: bytes) -> None:
        self.initial = initial
        self.model = mvm.MultiVectorDoorbellModel(bytearray(initial))
        self.sc = Script()
        self.reads: list[tuple[str, int]] = []
        self.dumps: list[tuple[str, str, bytes]] = []

    def sync(self) -> None:
        if self.model.busy or self.model.mv_busy:
            self.model.settle()
            self.sc.wait(pdm.MSI_DELIVERED, 0xFFFFFFFF,
                         self.model.msi_delivered, 400000)
            self.sc.wait(mvm.MV_DELIVERED_TOTAL, 0xFFFFFFFF,
                         self.model.mv_delivered_total, 400000)
            self.sc.delay(4)

    def write(self, addr: int, value: int, settle: bool = True) -> None:
        self.sc.w(addr, value)
        self.model.write(addr, value)
        if settle:
            self.sync()

    def raw_write(self, addr: int, value: int) -> None:
        self.sc.w(addr, value)

    def read(self, name: str, addr: int, settle: bool = True) -> None:
        if settle:
            self.sync()
        self.sc.read(addr)
        self.reads.append((name, self.model.read(addr)))

    def static_read(self, name: str, addr: int, expected: int,
                    settle: bool = True) -> None:
        if settle:
            self.sync()
        self.sc.read(addr)
        self.reads.append((name, expected & 0xFFFFFFFF))

    def flush_dump(self, name: str, addr: int, size: int, path: str) -> None:
        self.sync()
        self.sc.flush_l2()
        self.sc.dump(addr, size, path)
        self.dumps.append((name, path, bytes(self.model.mem[addr:addr + size])))


def build_image() -> bytearray:
    img = bytearray(0x80000)
    for off in range(0, TGT_SIZE, 4):
        struct.pack_into("<I", img, TGT_BASE + off,
                         0x5A5A0000 | (off & 0xFFFF))
    for off in range(0, LEG_TGT_SIZE, 4):
        struct.pack_into("<I", img, LEG_TGT_BASE + off,
                         0xA5A50000 | (off & 0xFFFF))
    return img


def route_word(mapping: dict[int, int]) -> int:
    route = 0
    for source, vec in mapping.items():
        route |= (vec & 7) << (3 * source)
    return route


def build_rig(out_dir: str) -> Rig:
    rig = Rig(bytes(build_image()))
    sc = rig.sc
    m = rig.model

    # --- defaults: both windows, legacy A2b isolation ---
    for name, reg in (
        ("d_a2h_cap", pdm.CAP), ("d_a2h_ctl", pdm.CTL),
        ("d_a2h_status", pdm.STATUS), ("d_a2h_faults", pdm.FAULTS),
        ("d_a2h_q_sel", pdm.Q_SEL),
        ("d_a2h_msi_addr_lo", pdm.MSI_ADDR_LO),
        ("d_a2h_msi_addr_hi", pdm.MSI_ADDR_HI),
        ("d_a2h_msi_mask", pdm.MSI_MASK),
        ("d_a2h_msi_pending", pdm.MSI_PENDING),
        ("d_a2h_msi_delivered", pdm.MSI_DELIVERED),
        ("d_mv_cap", mvm.MV_CAP), ("d_mv_ctl", mvm.MV_CTL),
        ("d_mv_status", mvm.MV_STATUS), ("d_mv_faults", mvm.MV_FAULTS),
        ("d_mv_vec_sel", mvm.MV_VEC_SEL),
        ("d_mv_vec_enable", mvm.MV_VEC_ENABLE),
        ("d_mv_vec_mask", mvm.MV_VEC_MASK),
        ("d_mv_vec_pending", mvm.MV_VEC_PENDING),
        ("d_mv_vec_state", mvm.MV_VEC_STATE),
        ("d_mv_src_route", mvm.MV_SRC_ROUTE),
        ("d_mv_src_mask", mvm.MV_SRC_MASK),
        ("d_mv_delivered_total", mvm.MV_DELIVERED_TOTAL),
        ("d_mv_last_vec", mvm.MV_LAST_VEC),
        ("d_mv_last_source", mvm.MV_LAST_SOURCE),
        ("d_mv_reserved", mvm.MV_RESERVED),
    ):
        rig.read(name, reg)
    rig.static_read("d_legacy_a2b_pending", A2B_DOORBELL_PENDING, 0)
    rig.static_read("d_legacy_a2b_accepted", A2B_DOORBELL_ACCEPTED, 0)

    # --- legacy queue configuration/arm + generation readback ---
    def configure_queue(q, base, size, owner, engine):
        rig.write(pdm.Q_SEL, q)
        rig.write(pdm.Q_BASE_LO, base)
        rig.write(pdm.Q_SIZE, size)
        rig.write(pdm.Q_OWNER, owner)
        rig.write(pdm.Q_ATTR, engine)
        rig.write(pdm.Q_ARM, 1)
        rig.write(pdm.Q_SEL, q)
        rig.read(f"q{q}_state", pdm.Q_STATE)
        return (m.read(pdm.Q_STATE) >> 4) & 0xF

    gen0 = configure_queue(0, 0x40000, 0x100, 0xA1, 2)
    gen1 = configure_queue(1, 0x41000, 0x200, 0xB2, 1)
    gen2 = configure_queue(2, 0x42000, 0x100, 0xC3, 0)
    rig.write(pdm.Q_SEL, 0)

    def db(qid, gen, owner, tail):
        return ((qid & 0xF) | ((gen & 0xF) << 4) |
                ((owner & 0xFF) << 8) | ((tail & 0xFFFF) << 16))

    # --- multi-vector control/fault matrix (source fault still masked) ---
    rig.write(mvm.MV_CTL, 4)
    rig.read("mv_fault_ctl_reserved", mvm.MV_LAST_FAULT)
    rig.read("mv_fault_ctl_data", mvm.MV_FAULT_DATA)
    rig.write(mvm.MV_CTL, 2)
    for tag, bad in (("8", 8), ("16", 0x10), ("all", 0xFFFFFFFF)):
        rig.write(mvm.MV_VEC_SEL, bad)
        rig.read(f"mv_bad_sel_{tag}", mvm.MV_LAST_FAULT)
        rig.write(mvm.MV_CTL, 2)
    rig.read("mv_sel_kept", mvm.MV_VEC_SEL)
    rig.write(mvm.MV_VEC_SEL, 7)
    for tag, bad in (("zero", 0), ("align", tgt(7) + 2),
                     ("limit", 0x10000000), ("over", 0x10000004)):
        rig.write(mvm.MV_VEC_ADDR_LO, bad)
        rig.read(f"mv_bad_addr_{tag}", mvm.MV_LAST_FAULT)
        rig.read(f"mv_bad_addr_{tag}_ev", mvm.MV_FAULT_ADDR_LO)
        rig.write(mvm.MV_CTL, 2)
    rig.write(mvm.MV_VEC_ADDR_LO, tgt(7))
    rig.write(mvm.MV_VEC_ADDR_HI, 1)
    rig.read("mv_bad_addr_hi", mvm.MV_LAST_FAULT)
    rig.read("mv_bad_addr_hi_ev", mvm.MV_FAULT_ADDR_HI)
    rig.read("mv_addr_hi_read", mvm.MV_VEC_ADDR_HI)
    rig.write(mvm.MV_CTL, 2)
    # Vector 6 has no valid target: enabling both 6 and 7 rejects whole mask.
    rig.write(mvm.MV_VEC_SEL, 6)
    rig.write(mvm.MV_VEC_ENABLE, 0xC0)
    rig.read("mv_enable_no_addr", mvm.MV_LAST_FAULT)
    rig.read("mv_enable_no_addr_ev", mvm.MV_FAULT_ADDR_LO)
    rig.read("mv_enable_kept", mvm.MV_VEC_ENABLE)
    rig.write(mvm.MV_CTL, 2)
    for tag, addr, word in (
        ("mask", mvm.MV_VEC_MASK, 0x100),
        ("ack", mvm.MV_VEC_ACK, 0x100),
        ("enable", mvm.MV_VEC_ENABLE, 0x100),
        ("route", mvm.MV_SRC_ROUTE, 0x40000000),
        ("srcmask", mvm.MV_SRC_MASK, 0x400),
    ):
        rig.write(addr, word)
        rig.read(f"mv_reserved_{tag}", mvm.MV_LAST_FAULT)
        rig.write(mvm.MV_CTL, 2)
    rig.read("mv_faults_after_matrix", mvm.MV_FAULTS)
    rig.read("mv_fault_latch_clear", mvm.MV_STATUS)

    # --- configure actual vectors/routes ---
    for v in range(8):
        rig.write(mvm.MV_VEC_SEL, v)
        rig.write(mvm.MV_VEC_ADDR_LO, tgt(v))
        rig.write(mvm.MV_VEC_ADDR_HI, 0)
        rig.write(mvm.MV_VEC_DATA, 0xA0000000 | v)
    rig.write(mvm.MV_VEC_SEL, 0)
    rig.read("mv_vec0_addr", mvm.MV_VEC_ADDR_LO)
    rig.read("mv_vec0_data", mvm.MV_VEC_DATA)
    route = route_word({0: 0, 1: 1, 2: 3, 3: 3,
                        mvm.SOURCE_FAULT: 2,
                        mvm.SOURCE_EXTERNAL_IRQ: 4})
    rig.write(mvm.MV_SRC_ROUTE, route)
    rig.read("mv_route_read", mvm.MV_SRC_ROUTE)
    source_mask = 0x3FF & ~((1 << 0) | (1 << 1) | (1 << 2) |
                            (1 << mvm.SOURCE_FAULT) |
                            (1 << mvm.SOURCE_EXTERNAL_IRQ))
    rig.write(mvm.MV_SRC_MASK, source_mask)
    rig.write(mvm.MV_VEC_ENABLE, 0xFF)
    rig.write(mvm.MV_VEC_MASK, 0xE0)  # vectors 0..4 unmasked
    rig.write(mvm.MV_CTL, 1)
    rig.write(pdm.CTL, 1)  # legacy doorbell enabled, legacy MSI disabled

    # --- per-queue source routing ---
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x40))
    rig.read("q0_db_pending", mvm.MV_VEC_PENDING)
    rig.read("q0_vec0_delivered", mvm.MV_VEC_DELIVERED)
    rig.read("q0_last_vec", mvm.MV_LAST_VEC)
    rig.read("q0_last_source", mvm.MV_LAST_SOURCE)
    rig.read("q0_total", mvm.MV_DELIVERED_TOTAL)
    rig.write(mvm.MV_VEC_ACK, 0x01)
    rig.read("q0_ack_pending", mvm.MV_VEC_PENDING)

    rig.write(mvm.MV_VEC_SEL, 1)
    rig.write(pdm.DB_RING, db(1, gen1, 0xB2, 0x80))
    rig.read("q1_vec1_delivered", mvm.MV_VEC_DELIVERED)
    rig.read("q1_last_vec", mvm.MV_LAST_VEC)
    rig.read("q1_last_source", mvm.MV_LAST_SOURCE)
    rig.write(mvm.MV_VEC_ACK, 0x02)
    rig.write(mvm.MV_VEC_SEL, 3)
    rig.write(pdm.DB_RING, db(2, gen2, 0xC3, 0x20))
    rig.read("q2_vec3_delivered", mvm.MV_VEC_DELIVERED)
    rig.read("q2_last_vec", mvm.MV_LAST_VEC)
    rig.write(mvm.MV_VEC_ACK, 0x08)

    # --- fault source from legacy doorbell and multi-vector config faults ---
    rig.write(mvm.MV_VEC_SEL, 2)
    rig.read("q2_pending_before_fault", mvm.MV_VEC_PENDING)
    rig.write(pdm.DB_RING, db(1, gen1, 0x00, 0x80))
    rig.read("legacy_fault_evidence", pdm.LAST_FAULT)
    rig.read("mv_fault_vec2_delivered", mvm.MV_VEC_DELIVERED)
    rig.read("mv_fault_last_vec", mvm.MV_LAST_VEC)
    rig.read("mv_fault_last_source", mvm.MV_LAST_SOURCE)
    rig.write(mvm.MV_VEC_ACK, 0x04)
    rig.write(pdm.CTL, 5)  # clear legacy fault latch, keep doorbell enabled
    rig.write(mvm.MV_VEC_SEL, 8)
    rig.read("mv_cfg_fault", mvm.MV_LAST_FAULT)
    rig.read("mv_faults_count", mvm.MV_FAULTS)
    rig.read("mv_cfg_fault_delivered", mvm.MV_VEC_DELIVERED)
    rig.write(mvm.MV_VEC_ACK, 0x04)
    rig.write(mvm.MV_CTL, 3)  # clear MV fault latch, keep enabled

    # --- source mask / vector mask / vector enable gating ---
    rig.write(mvm.MV_VEC_SEL, 0)
    rig.write(mvm.MV_SRC_MASK, source_mask | 0x001)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x60))
    rig.read("src_masked_pending", mvm.MV_VEC_PENDING)
    rig.read("src_masked_total", mvm.MV_DELIVERED_TOTAL)
    rig.write(mvm.MV_SRC_MASK, source_mask)
    rig.read("src_unmask_no_replay", mvm.MV_VEC_PENDING)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x80))
    rig.read("src_unmask_delivered", mvm.MV_VEC_DELIVERED)
    rig.read("src_unmask_total", mvm.MV_DELIVERED_TOTAL)
    rig.write(mvm.MV_VEC_ACK, 0x01)
    rig.write(mvm.MV_VEC_MASK, 0xE1)  # mask vector 0
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0xA0))
    rig.read("vec_masked_pending", mvm.MV_VEC_PENDING)
    rig.read("vec_masked_total", mvm.MV_DELIVERED_TOTAL)
    rig.read("vec_masked_status", mvm.MV_STATUS)
    rig.write(mvm.MV_VEC_MASK, 0xE0)
    rig.read("vec_unmask_delivered", mvm.MV_VEC_DELIVERED)
    rig.read("vec_unmask_total", mvm.MV_DELIVERED_TOTAL)
    rig.write(mvm.MV_VEC_ACK, 0x01)
    rig.write(mvm.MV_VEC_ENABLE, 0xFE)  # disable vector 0
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0xC0))
    rig.read("vec_disabled_pending", mvm.MV_VEC_PENDING)
    rig.read("vec_disabled_total", mvm.MV_DELIVERED_TOTAL)
    rig.write(mvm.MV_VEC_ENABLE, 0xFF)
    rig.read("vec_reenable_delivered", mvm.MV_VEC_DELIVERED)
    rig.read("vec_reenable_total", mvm.MV_DELIVERED_TOTAL)
    rig.write(mvm.MV_VEC_ACK, 0x01)
    rig.read("gating_pending_clear", mvm.MV_VEC_PENDING)

    # --- deterministic lowest-vector arbitration + coalescing ---
    rig.write(mvm.MV_CTL, 0)  # disable MV while accumulating pending
    rig.write(mvm.MV_VEC_ACK, 0xFF)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x40))  # q0 -> v0
    rig.write(pdm.DB_RING, db(1, gen1, 0xB2, 0x40))  # q1 -> v1
    rig.write(pdm.DB_RING, db(2, gen2, 0xC3, 0x40))  # q2 -> v3
    rig.write(pdm.DB_RING, db(1, gen1, 0x00, 0x80))  # fault -> v2
    rig.read("arb_pending", mvm.MV_VEC_PENDING)
    rig.read("arb_total_before", mvm.MV_DELIVERED_TOTAL)
    rig.write(mvm.MV_CTL, 1)  # releases v0, v1, v2, v3 in order
    rig.read("arb_total_after", mvm.MV_DELIVERED_TOTAL)
    rig.read("arb_last_vec", mvm.MV_LAST_VEC)
    rig.read("arb_pending_sticky", mvm.MV_VEC_PENDING)
    for v in range(4):
        rig.write(mvm.MV_VEC_SEL, v)
        rig.read(f"arb_vec{v}_delivered", mvm.MV_VEC_DELIVERED)
    # Coalesces before acknowledge.
    rig.write(mvm.MV_VEC_SEL, 0)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x60))
    rig.read("arb_coalesced_total", mvm.MV_DELIVERED_TOTAL)
    rig.write(mvm.MV_VEC_ACK, 0x0F)
    rig.read("arb_ack_pending", mvm.MV_VEC_PENDING)
    rig.write(mvm.MV_VEC_SEL, 0)
    rig.write(mvm.MV_VEC_DATA, 0xB0000000)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x80))
    rig.read("arb_redeliver_total", mvm.MV_DELIVERED_TOTAL)
    rig.read("arb_redeliver_vec0", mvm.MV_VEC_DELIVERED)
    rig.write(mvm.MV_VEC_ACK, 0x01)
    rig.write(pdm.CTL, 5)  # clear legacy fault latch

    # --- busy-write matrix while a real write is in flight ---
    rig.write(mvm.MV_CTL, 0)
    rig.write(mvm.MV_VEC_ACK, 0xFF)
    rig.write(mvm.MV_SRC_MASK, source_mask | (1 << mvm.SOURCE_FAULT))
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x20))
    rig.write(mvm.MV_CTL, 1)  # starts vector 0 write (mv_busy)
    rig.write(mvm.MV_VEC_DATA, 0xDEADBEEF, settle=False)
    rig.read("mv_busy_data_fault", mvm.MV_LAST_FAULT, settle=False)
    rig.read("mv_busy_data_ev", mvm.MV_FAULT_ADDR_LO, settle=False)
    rig.read("mv_busy_data_kept", mvm.MV_VEC_DATA, settle=False)
    rig.write(mvm.MV_CTL, 3, settle=False)  # clear fault while busy allowed
    rig.sync()
    rig.read("mv_busy_total", mvm.MV_DELIVERED_TOTAL)
    rig.write(mvm.MV_VEC_ACK, 0x01)
    rig.write(mvm.MV_SRC_MASK, source_mask)
    rig.write(mvm.MV_CTL, 1)

    # --- legacy A2h + multi-vector shared-master arbitration ---
    rig.write(mvm.MV_CTL, 0)
    rig.write(pdm.MSI_ACK, 3)
    rig.write(mvm.MV_VEC_ACK, 0xFF)
    rig.write(pdm.MSI_ADDR_LO, LEG_TGT)
    rig.write(pdm.MSI_ADDR_HI, 0)
    rig.write(pdm.MSI_DATA, 0xE1E2E3E4)
    rig.write(pdm.MSI_MASK, 2)  # legacy doorbell source unmasked
    rig.write(mvm.MV_VEC_SEL, 0)
    rig.write(mvm.MV_VEC_DATA, 0xA0000000)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x40))
    rig.read("mix_legacy_pending", pdm.MSI_PENDING)
    rig.read("mix_mv_pending", mvm.MV_VEC_PENDING)
    rig.write(pdm.CTL, 3, settle=False)  # legacy MSI enable -> legacy starts
    rig.write(mvm.MV_CTL, 1, settle=False)  # MV enabled, waits for legacy
    rig.sync()
    rig.read("mix_legacy_delivered", pdm.MSI_DELIVERED)
    rig.read("mix_mv_total", mvm.MV_DELIVERED_TOTAL)
    rig.read("mix_mv_vec0_delivered", mvm.MV_VEC_DELIVERED)
    rig.read("mix_mv_last_vec", mvm.MV_LAST_VEC)
    rig.write(pdm.MSI_ACK, 3)
    rig.write(mvm.MV_VEC_ACK, 0xFF)
    rig.read("mix_pending_clear", pdm.MSI_PENDING)
    rig.read("mix_mv_pending_clear", mvm.MV_VEC_PENDING)

    # Dump both target regions byte-exact before the firmware IRQ phase.
    rig.flush_dump("dump_targets_a", TGT_BASE, TGT_SIZE,
                   os.path.join(out_dir, "a2h2_targets_a.bin"))
    rig.flush_dump("dump_legacy_a", LEG_TGT_BASE, LEG_TGT_SIZE,
                   os.path.join(out_dir, "a2h2_legacy_a.bin"))

    # --- firmware boot + A2g EVQ IRQ + mailbox IRQ external source ---
    rig.write(mvm.MV_CTL, 0)
    rig.write(mvm.MV_VEC_ACK, 0xFF)
    rig.write(pdm.MSI_ACK, 3)
    rig.write(pdm.CTL, 5)
    rig.write(mvm.MV_SRC_MASK, source_mask | (1 << mvm.SOURCE_EXTERNAL_IRQ))
    sc.fw()
    sc.wait(MCU_STATUS, 0x2, 0x2, 2000000)
    rig.raw_write(MCU_IRQ_MASK, 0)
    rig.write(mvm.MV_VEC_SEL, 4)
    rig.write(mvm.MV_VEC_DATA, 0xE0E1E2E3)
    rig.write(mvm.MV_SRC_MASK, source_mask)
    rig.write(mvm.MV_CTL, 1)
    rig.read("fw_mv_pending_clean", mvm.MV_VEC_PENDING)

    # A2g HWCQ/EVQ completion IRQ path.
    rig.raw_write(HWCQ_CFG_BASE_LO, HWCQ_RING)
    rig.raw_write(HWCQ_CFG_BASE_HI, 0)
    rig.raw_write(HWCQ_CFG_SIZE, 0x400)
    rig.raw_write(HWCQ_CFG_ENTRY_SIZE, 32)
    rig.raw_write(HWCQ_CMD, 1)
    rig.raw_write(HWCQ_CTL, 1)
    rig.raw_write(HWCQ_IRQ_MASK, 1)
    rig.raw_write(EVQ_EV_W1, 0)
    rig.raw_write(EVQ_EV_HEAD, 0x100)
    rig.raw_write(EVQ_EV_PAYLOAD, 0xA000)
    rig.raw_write(EVQ_EV_FENCE_LO, 0x1000)
    rig.raw_write(EVQ_EV_FENCE_HI, 0)
    rig.raw_write(EVQ_EV_SUBMIT, 1)
    sc.wait(HWCQ_IRQ_STATUS, 0x1, 0x1, 400000)
    m.ext_irq_rise()
    rig.sync()
    rig.static_read("evq_hwcq_irq_status", HWCQ_IRQ_STATUS, 1)
    rig.read("evq_vec4_delivered", mvm.MV_VEC_DELIVERED)
    rig.read("evq_last_vec", mvm.MV_LAST_VEC)
    rig.read("evq_last_source", mvm.MV_LAST_SOURCE)
    rig.read("evq_total", mvm.MV_DELIVERED_TOTAL)
    rig.write(mvm.MV_VEC_ACK, 0x10)
    rig.raw_write(HWCQ_IRQ_CLEAR, 1)
    sc.delay(8)
    rig.static_read("evq_irq_cleared", HWCQ_IRQ_STATUS, 0)

    # Firmware mailbox reply IRQ edge -> same external source, new data.
    rig.raw_write(MCU_IRQ_MASK, 2)
    rig.write(mvm.MV_VEC_SEL, 4)
    rig.write(mvm.MV_VEC_DATA, 0xCAFEBABE)
    sc.mb(0x01, 0x1234ABCD)
    m.ext_irq_rise()
    rig.sync()
    rig.read("fw_irq_vec4_delivered", mvm.MV_VEC_DELIVERED)
    rig.read("fw_irq_last_source", mvm.MV_LAST_SOURCE)
    rig.read("fw_irq_total", mvm.MV_DELIVERED_TOTAL)
    rig.write(mvm.MV_VEC_ACK, 0x10)
    rig.write(mvm.MV_VEC_SEL, 4)
    rig.write(mvm.MV_VEC_DATA, 0x0BADF00D)
    sc.mb(0x01, 0x5555AAAA)
    m.ext_irq_rise()
    rig.sync()
    rig.read("fw_irq2_vec4_delivered", mvm.MV_VEC_DELIVERED)
    rig.read("fw_irq2_total", mvm.MV_DELIVERED_TOTAL)
    rig.read("fw_irq2_status", mvm.MV_STATUS)
    rig.write(mvm.MV_VEC_ACK, 0x10)

    # Final per-vector counters and byte-exact dumps.
    for v in range(8):
        rig.write(mvm.MV_VEC_SEL, v)
        rig.read(f"final_vec{v}_delivered", mvm.MV_VEC_DELIVERED)
        rig.read(f"final_vec{v}_state", mvm.MV_VEC_STATE)
    rig.read("final_legacy_delivered", pdm.MSI_DELIVERED)
    rig.read("final_mv_total", mvm.MV_DELIVERED_TOTAL)
    rig.static_read("fw_legacy_a2b_pending", A2B_DOORBELL_PENDING, 0)
    rig.static_read("fw_legacy_a2b_accepted", A2B_DOORBELL_ACCEPTED, 0)
    rig.flush_dump("dump_targets_b", TGT_BASE, TGT_SIZE,
                   os.path.join(out_dir, "a2h2_targets_b.bin"))
    rig.flush_dump("dump_legacy_b", LEG_TGT_BASE, LEG_TGT_SIZE,
                   os.path.join(out_dir, "a2h2_legacy_b.bin"))
    sc.lines.append("E")
    return rig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=DEFAULT_SIM)
    ap.add_argument("--max-cycles", type=int, default=4000000)
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        print(f"SKIP: simulator not found: {args.sim}", file=sys.stderr)
        return 77
    stale = not os.path.isfile(FW_BIN)
    if not stale:
        bin_mtime = os.path.getmtime(FW_BIN)
        for dirpath, _dirnames, filenames in os.walk(FW_SRC):
            for name in filenames:
                if os.path.getmtime(os.path.join(dirpath, name)) > bin_mtime:
                    stale = True
                    break
            if stale:
                break
    if stale:
        subprocess.run(["bash", os.path.join(ROOT, "scripts", "build_gpu_fw.sh")],
                       check=True, cwd=ROOT)
    out_dir = os.path.join(ROOT, "build", "a2h2")
    os.makedirs(out_dir, exist_ok=True)
    rig = build_rig(out_dir)
    image = os.path.join(out_dir, "a2h2_mvec.img")
    with open(image, "wb") as f:
        f.write(rig.initial)
    script = os.path.join(out_dir, "a2h2_mvec.script")
    with open(script, "w") as f:
        f.write(rig.sc.text())
    cmd = [args.sim, "--image", image, "--script", script,
           "--max-cycles", str(args.max_cycles)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        print(f"FAIL simulator exited {proc.returncode}", file=sys.stderr)
        return 1
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(rig.reads):
        sys.stderr.write(out)
        print(f"FAIL expected {len(rig.reads)} RG reads, got {len(vals)}",
              file=sys.stderr)
        return 1
    for (name, expected), got in zip(rig.reads, vals):
        if got != expected:
            sys.stderr.write(out)
            print(f"FAIL {name}: got 0x{got:x} expected 0x{expected:x}",
                  file=sys.stderr)
            return 1
    for name, path, expected in rig.dumps:
        with open(path, "rb") as f:
            got = f.read()
        if got != expected:
            for i, (a, b) in enumerate(zip(got, expected)):
                if a != b:
                    sys.stderr.write(out)
                    print(f"FAIL {name}: byte {i} got 0x{a:02x} "
                          f"expected 0x{b:02x}", file=sys.stderr)
                    return 1
            sys.stderr.write(out)
            print(f"FAIL {name}: size {len(got)} != {len(expected)}",
                  file=sys.stderr)
            return 1
    cy = CYCLE_RE.search(out)
    cycles = int(cy.group(1)) if cy else 0
    print(f"PASS a2h2_mvec_rtl: cycles={cycles} checks={len(rig.reads)} "
          f"dumps={len(rig.dumps)} mv_total={rig.model.mv_delivered_total} "
          f"mv_faults={rig.model.mv_faults} "
          f"legacy_delivered={rig.model.msi_delivered}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
