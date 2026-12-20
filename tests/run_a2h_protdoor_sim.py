#!/usr/bin/env python3
"""A2h full-RTL differential: protected queue doorbell + message interrupt.

Drives the Verilator AuroraTop with a directed script and compares every host
register read and final device-memory dump against the independent
``tests/protected_doorbell.py`` model:

* reset defaults (CAP, disabled controls, masked MSI, zero queue state);
* queue arm/lock/disarm/generation validation and the complete malformed
  config matrix (selector, reserved bits, engine, base, size, owner, arm
  bits, double arm, config-while-armed);
* owner/queue/generation/tail doorbell validation and isolation: rejected
  doorbells touch only the addressed queue's last-reason byte and global
  fault evidence, while valid doorbells on other queues continue;
* message target validation (zero/unaligned/high/out-of-range address and
  reserved CTL/MASK/ACK bits), busy target write rejection, real 4-byte MSI
  memory writes through the line master with neighboring sentinels intact,
  mask/pending/coalescing/ack semantics and fault-event pending bit1;
* boots the real MCU firmware and turns a mailbox reply IRQ edge into an MSI
  memory write, proving the firmware IRQ path and legacy A2b doorbell state
  stay independent.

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

import protected_doorbell as pdm  # noqa: E402

DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
FW_BIN = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")
FW_SRC = os.path.join(ROOT, "sw", "gpu-fw")
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")

L2_CTL = 0x1300
L2_STATUS = 0x1304
MCU_CTL = 0x02C0
MCU_STATUS = 0x02C4
MCU_IRQ_MASK = 0x02E0
A2B_DOORBELL_ACCEPTED = 0x1778
A2B_DOORBELL_PENDING = 0x1788
CYCLE_RE = re.compile(r"cycles=(\d+)")

TGT = 0x30000
TGT1 = TGT + 0x14
TGT2 = TGT + 0x44


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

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
        self.model = pdm.ProtectedDoorbellModel(bytearray(initial))
        self.sc = Script()
        self.reads: list[tuple[str, int]] = []
        self.dumps: list[tuple[str, str, bytes]] = []

    def sync(self) -> None:
        if self.model.busy:
            self.model.settle()
            exp = self.model.msi_delivered
            self.sc.wait(pdm.MSI_DELIVERED, 0xFFFFFFFF, exp, 400000)
            self.sc.delay(4)

    def write(self, addr: int, value: int, settle: bool = True) -> None:
        self.sc.w(addr, value)
        self.model.write(addr, value)
        if settle:
            self.sync()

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
    # Sentinels around non-line-aligned message targets.
    for off in range(0x30000, 0x30080, 4):
        struct.pack_into("<I", img, off, 0x5A5A0000 | (off & 0xFF))
    return img


def build_rig(out_dir: str) -> Rig:
    image = build_image()
    rig = Rig(bytes(image))
    sc = rig.sc
    m = rig.model

    # --- defaults ---
    for name, reg in (
        ("cap", pdm.CAP), ("ctl", pdm.CTL), ("status", pdm.STATUS),
        ("faults", pdm.FAULTS), ("q_sel", pdm.Q_SEL),
        ("msi_addr_lo", pdm.MSI_ADDR_LO), ("msi_addr_hi", pdm.MSI_ADDR_HI),
        ("msi_mask", pdm.MSI_MASK), ("msi_pending", pdm.MSI_PENDING),
        ("msi_delivered", pdm.MSI_DELIVERED),
    ):
        rig.read(f"d_{name}", reg)
    rig.static_read("d_legacy_a2b_pending", A2B_DOORBELL_PENDING, 0)
    rig.static_read("d_legacy_a2b_accepted", A2B_DOORBELL_ACCEPTED, 0)

    # --- queue configuration + arm validation matrix ---
    rig.write(pdm.Q_SEL, 8)
    rig.read("cfg_bad_sel", pdm.LAST_FAULT)
    rig.read("cfg_bad_sel_addr", pdm.FAULT_ADDR_LO)
    rig.read("cfg_bad_sel_data", pdm.FAULT_DATA)
    rig.write(pdm.CTL, 4)

    rig.write(pdm.Q_SEL, 0)
    rig.write(pdm.Q_BASE_LO, 0x40000)
    rig.write(pdm.Q_SIZE, 0x100)
    rig.write(pdm.Q_OWNER, 0x1234)
    rig.write(pdm.Q_ATTR, 3)
    rig.read("cfg_bad_engine", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.Q_ATTR, 0xA4)  # engine 0, reserved bits set
    rig.read("cfg_reserved_attr", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.Q_ARM, 3)
    rig.read("cfg_bad_arm_bits", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.Q_ARM, 4)
    rig.read("cfg_reserved_arm", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.Q_OWNER, 0x1234)
    rig.write(pdm.Q_ATTR, 0x80000002)  # base[39:32]=0x80 plus engine 2
    rig.read("cfg_attr_readback", pdm.Q_ATTR)
    rig.write(pdm.Q_ATTR, 0x00000002)
    rig.write(pdm.Q_BASE_LO, 0)
    rig.write(pdm.Q_ARM, 1)
    rig.read("cfg_bad_base0", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.Q_BASE_LO, 0x40020)
    rig.write(pdm.Q_ARM, 1)
    rig.read("cfg_bad_base_align", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.Q_BASE_LO, 0x40000)
    rig.write(pdm.Q_SIZE, 0x84)
    rig.write(pdm.Q_ARM, 1)
    rig.read("cfg_bad_size_pow2", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.Q_SIZE, 0x20000)
    rig.write(pdm.Q_ARM, 1)
    rig.read("cfg_bad_size_max", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.Q_SIZE, 0x100)
    rig.write(pdm.Q_OWNER, 0)
    rig.write(pdm.Q_ARM, 1)
    rig.read("cfg_bad_owner", pdm.LAST_FAULT)
    rig.read("cfg_bad_owner_state", pdm.Q_STATE)
    rig.write(pdm.CTL, 4)

    # Valid q0: base 0x40000, size 0x100, owner 0xA1, compute engine 2.
    rig.write(pdm.Q_OWNER, 0xA1)
    rig.write(pdm.Q_ATTR, 0x00000002)
    rig.write(pdm.Q_ARM, 1)
    for name, reg in (("q0_base", pdm.Q_BASE_LO), ("q0_size", pdm.Q_SIZE),
                      ("q0_owner", pdm.Q_OWNER), ("q0_attr", pdm.Q_ATTR),
                      ("q0_state", pdm.Q_STATE)):
        rig.read(name, reg)
    rig.write(pdm.Q_BASE_LO, 0x50000)
    rig.read("q0_locked_base", pdm.Q_BASE_LO)
    rig.read("q0_locked_fault", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.Q_ARM, 1)
    rig.read("q0_double_arm", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)

    # q1: graphics engine 1, owner 0xB2, generation 1.
    rig.write(pdm.Q_SEL, 1)
    rig.write(pdm.Q_BASE_LO, 0x41000)
    rig.write(pdm.Q_SIZE, 0x200)
    rig.write(pdm.Q_OWNER, 0xB2)
    rig.write(pdm.Q_ATTR, 0x00000001)
    rig.write(pdm.Q_ARM, 1)
    rig.write(pdm.Q_SEL, 0)
    gen0 = (m.read(pdm.Q_STATE) >> 4) & 0xF
    rig.write(pdm.Q_SEL, 1)
    gen1 = (m.read(pdm.Q_STATE) >> 4) & 0xF
    rig.write(pdm.Q_SEL, 0)

    # --- doorbell validation / isolation matrix ---
    def db(qid: int, gen: int, owner: int, tail: int) -> int:
        return ((qid & 0xF) | ((gen & 0xF) << 4) |
                ((owner & 0xFF) << 8) | ((tail & 0xFFFF) << 16))

    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x40))
    rig.read("db_disabled_fault", pdm.LAST_FAULT)
    rig.read("db_disabled_data", pdm.FAULT_DATA)
    rig.read("db_disabled_accepted", pdm.DB_ACCEPTED)
    rig.write(pdm.CTL, 5)  # doorbell enable + clear fault

    rig.write(pdm.DB_RING, db(8, 0, 0xA1, 0x40))
    rig.read("db_bad_qid_fault", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 5)
    rig.write(pdm.DB_RING, db(2, 0, 0xA1, 0x40))
    rig.read("db_unarmed_fault", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 5)
    rig.write(pdm.DB_RING, db(0, 0, 0xA1, 0x40))
    rig.read("db_stale_gen_fault", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 5)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA2, 0x40))
    rig.read("db_wrong_owner_fault", pdm.LAST_FAULT)
    rig.read("db_wrong_owner_addr", pdm.FAULT_ADDR_LO)
    rig.write(pdm.CTL, 5)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x41))
    rig.read("db_tail_align_fault", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 5)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x100))
    rig.read("db_tail_range_fault", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 5)

    # Valid q0 accepted; q1 remains untouched.
    rig.write(pdm.Q_SEL, 1)
    rig.read("q1_before", pdm.Q_STATE)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x40))
    rig.read("db_accept0", pdm.DB_ACCEPTED)
    rig.write(pdm.Q_SEL, 0)
    rig.read("q0_after_db0", pdm.Q_STATE)
    rig.write(pdm.Q_SEL, 1)
    rig.read("q1_after_db0", pdm.Q_STATE)
    # Wrong owner on q1 while fault latched; valid q0 still works.
    rig.write(pdm.DB_RING, db(1, gen1, 0x00, 0x80))
    rig.read("q1_owner_fault", pdm.LAST_FAULT)
    rig.read("q1_owner_fault_data", pdm.FAULT_DATA)
    rig.write(pdm.Q_SEL, 1)
    rig.read("q1_after_fault", pdm.Q_STATE)
    rig.write(pdm.Q_SEL, 0)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x80))
    rig.read("db_accept1", pdm.DB_ACCEPTED)
    rig.write(pdm.Q_SEL, 0)
    rig.read("q0_after_db1", pdm.Q_STATE)
    rig.write(pdm.Q_SEL, 1)
    rig.read("q1_still_after_db1", pdm.Q_STATE)
    rig.read("fault_still_latched", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)

    # Disarm q1 then re-arm => generation rotates 1 -> 2; old gen rejected.
    rig.write(pdm.Q_ARM, 2)
    rig.read("q1_disarmed", pdm.Q_STATE)
    rig.write(pdm.Q_ARM, 1)
    rig.write(pdm.Q_SEL, 1)
    gen1b = (m.read(pdm.Q_STATE) >> 4) & 0xF
    rig.read("q1_gen2_state", pdm.Q_STATE)
    rig.write(pdm.DB_RING, db(1, gen1, 0xB2, 0x20))
    rig.read("q1_stale_after_rearm", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 5)
    rig.write(pdm.DB_RING, db(1, gen1b, 0xB2, 0x20))
    rig.read("q1_rearm_accept", pdm.DB_ACCEPTED)
    rig.read("q1_rearm_state", pdm.Q_STATE)

    # --- MSI configuration validation matrix ---
    rig.write(pdm.MSI_ADDR_LO, 0)
    rig.read("msi_bad_zero", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    for tag, bad in (("align", TGT1 + 2), ("limit", 0x10000000),
                     ("over", 0x10000004)):
        rig.write(pdm.MSI_ADDR_LO, bad)
        rig.read(f"msi_bad_{tag}", pdm.LAST_FAULT)
        rig.read(f"msi_bad_{tag}_addr", pdm.FAULT_ADDR_LO)
        rig.write(pdm.CTL, 4)
    rig.write(pdm.MSI_ADDR_HI, 1)
    rig.read("msi_bad_hi", pdm.LAST_FAULT)
    rig.read("msi_bad_hi_addr_lo", pdm.FAULT_ADDR_LO)
    rig.read("msi_bad_hi_addr_hi", pdm.FAULT_ADDR_HI)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.CTL, 2)
    rig.read("msi_enable_no_addr", pdm.LAST_FAULT)
    rig.read("msi_enable_no_addr_ctl", pdm.CTL)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.MSI_ADDR_LO, TGT1)
    rig.write(pdm.MSI_ADDR_HI, 0)
    rig.write(pdm.MSI_DATA, 0xA1B2C3D4)
    rig.write(pdm.CTL, 2 | 8)
    rig.read("msi_bad_ctl_reserved", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.MSI_MASK, 4)
    rig.read("msi_bad_mask_reserved", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.MSI_ACK, 4)
    rig.read("msi_bad_ack_reserved", pdm.LAST_FAULT)
    rig.write(pdm.CTL, 4)
    rig.write(pdm.MSI_ACK, 3)
    rig.write(pdm.CTL, 1)  # doorbell enabled, MSI disabled, mask 0x3

    # --- MSI pending / mask / busy / ack / delivery ---
    rig.write(pdm.MSI_ADDR_LO, TGT1)
    rig.write(pdm.MSI_DATA, 0xA1B2C3D4)
    rig.write(pdm.MSI_MASK, 2)  # bit0 unmasked, bit1 masked
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x20))
    rig.read("msi_pending_after_db", pdm.MSI_PENDING)
    rig.read("msi_no_delivery_disabled", pdm.MSI_DELIVERED)
    rig.read("msi_status_wait", pdm.STATUS)
    rig.write(pdm.MSI_MASK, 3)  # mask bit0 again
    rig.write(pdm.MSI_MASK, 2)
    rig.read("msi_pending_masked", pdm.MSI_PENDING)
    # Enable MSI: delivery starts immediately; a config write while busy
    # faults loudly without changing the data.
    rig.write(pdm.CTL, 3)
    rig.write(pdm.MSI_DATA, 0x11111111, settle=False)
    rig.read("msi_busy_fault", pdm.LAST_FAULT, settle=False)
    rig.read("msi_busy_data", pdm.MSI_DATA, settle=False)
    rig.write(pdm.CTL, 7)  # clear fault while busy is allowed
    rig.sync()
    rig.read("msi_delivered1", pdm.MSI_DELIVERED)
    rig.read("msi_pending1", pdm.MSI_PENDING)
    rig.flush_dump("dump_tgt1_a", TGT, 0x80,
                   os.path.join(out_dir, "a2h_tgt1_a.bin"))
    # Pending remains set; new doorbell coalesces until ack clears it.
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x40))
    rig.read("msi_delivered_coalesced", pdm.MSI_DELIVERED)
    rig.write(pdm.MSI_ACK, 3)
    rig.read("msi_pending_acked", pdm.MSI_PENDING)
    rig.write(pdm.MSI_DATA, 0x55667788)
    rig.write(pdm.DB_RING, db(0, gen0, 0xA1, 0x60))
    rig.read("msi_delivered2", pdm.MSI_DELIVERED)
    rig.write(pdm.MSI_ACK, 1)
    rig.flush_dump("dump_tgt1_b", TGT, 0x80,
                   os.path.join(out_dir, "a2h_tgt1_b.bin"))
    # Fault-event bit1 gating and status line mask.
    rig.write(pdm.MSI_MASK, 1)  # bit0 masked, bit1 unmasked
    rig.write(pdm.DB_RING, db(0, gen0, 0x00, 0x20))
    rig.read("msi_fault_pending", pdm.MSI_PENDING)
    rig.read("msi_fault_delivered", pdm.MSI_DELIVERED)
    rig.write(pdm.MSI_ACK, 2)
    rig.write(pdm.MSI_MASK, 2)  # bit1 masked
    rig.write(pdm.DB_RING, db(0, gen0, 0x00, 0x20))
    rig.read("msi_fault_masked_pending", pdm.MSI_PENDING)
    rig.read("msi_fault_masked_delivered", pdm.MSI_DELIVERED)
    rig.write(pdm.MSI_MASK, 0)
    rig.read("msi_fault_unmasked_delivered", pdm.MSI_DELIVERED)
    rig.read("msi_status_line", pdm.STATUS)
    rig.write(pdm.MSI_ACK, 2)
    rig.read("msi_pending_clear", pdm.MSI_PENDING)
    rig.write(pdm.CTL, 4)
    rig.flush_dump("dump_tgt1_c", TGT, 0x80,
                   os.path.join(out_dir, "a2h_tgt1_c.bin"))

    # --- firmware IRQ -> MSI and legacy doorbell isolation ---
    sc.fw()
    sc.wait(MCU_STATUS, 0x2, 0x2, 2000000)
    sc.w(MCU_IRQ_MASK, 0x2)
    rig.write(pdm.MSI_ADDR_LO, TGT2)
    rig.write(pdm.MSI_DATA, 0xCAFEBABE)
    rig.write(pdm.MSI_MASK, 0)
    rig.write(pdm.MSI_ACK, 3)
    rig.write(pdm.CTL, 3)
    sc.mb(0x01, 0x1234ABCD)
    m.ext_irq_rise()
    rig.sync()
    rig.read("fw_irq_pending", pdm.MSI_PENDING)
    rig.read("fw_irq_delivered", pdm.MSI_DELIVERED)
    rig.write(pdm.MSI_ACK, 2)
    rig.write(pdm.MSI_DATA, 0x0BADF00D)
    sc.mb(0x01, 0x5555AAAA)
    m.ext_irq_rise()
    rig.sync()
    rig.read("fw_irq2_delivered", pdm.MSI_DELIVERED)
    rig.write(pdm.MSI_ACK, 2)
    rig.static_read("fw_legacy_a2b_pending", A2B_DOORBELL_PENDING, 0)
    rig.static_read("fw_legacy_a2b_accepted", A2B_DOORBELL_ACCEPTED, 0)
    rig.flush_dump("dump_tgt2", TGT, 0x80,
                   os.path.join(out_dir, "a2h_tgt2.bin"))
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
    out_dir = os.path.join(ROOT, "build", "a2h")
    os.makedirs(out_dir, exist_ok=True)
    rig = build_rig(out_dir)
    image = os.path.join(out_dir, "a2h_protdoor.img")
    with open(image, "wb") as f:
        f.write(rig.initial)
    script = os.path.join(out_dir, "a2h_protdoor.script")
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
    m = CYCLE_RE.search(out)
    cycles = int(m.group(1)) if m else 0
    print(f"PASS a2h_protdoor_rtl: cycles={cycles} checks={len(rig.reads)} "
          f"dumps={len(rig.dumps)} accepted={rig.model.read(pdm.DB_ACCEPTED)} "
          f"faults={rig.model.faults} "
          f"msi_delivered={rig.model.msi_delivered}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
