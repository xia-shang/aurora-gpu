#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Batch 14 X3 full-RTL combined MMU/IOMMU/ATS/driver fault-matrix test.

Default ``aurora_sim`` differential covering cross-subsystem translation
faults and recovery:

* CP-VM Sv39 translated DISPATCH success with exact output/TIMESTAMP;
* driver-style unmap of the ring page in the CP page tables + ``CP_VM_FLUSH``:
  precise CP fault ``0x49`` (detail code 2 invalid PTE) with sticky VM fault
  evidence, while an unrelated DMA translation request is rejected loudly
  (``0x5D``) without touching memory;
* repair of the PTE + flush + ``clearFault`` recovers the same ring and
  finishes with the exact fence/TIMESTAMP; the pre-existing DMA fault is
  isolated and cleared independently;
* default-profile negative checks for absent opt-in ATS/PRI and device-TLB
  invalidation windows (read zero, ignore writes), plus the graphics
  two-stage ``TS_MMU`` capability/config matrix (valid enable, nested-without-
  stage-2 rejection, invalid stage-2 config status) on the same simulator.

Full nested raw graphics translation + stage-2 leaf fault/recovery are covered
by the dedicated ``two_stage_rtl`` CTest row on this default build; driver
BO/VM bind over real CP-VM is covered by ``driver_ioctl_rtl``. Standalone
DeviceIommu/TLB/AtsPri RTL benches are run separately for the opt-in modules
that are deliberately absent from the default profile.

Exit code 77 when the simulator is unavailable.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "tests"))

from aurora_asm import assembler, emu  # noqa: E402
import dma_async as da  # noqa: E402

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLE_RE = re.compile(r"cycles=(\d+)")

CP_CTX_SEL = 0x1350
CP_CTX_ENABLE = 0x1354
CP_CTX_BASE_LO = 0x1358
CP_CTX_BASE_HI = 0x135C
CP_CTX_SIZE = 0x1360
CP_CTX_TAIL = 0x1364
CP_CTX_HEAD = 0x1368
CP_CTX_FENCE_ACK_LO = 0x1374
CP_CTX_IRQ_MASK = 0x1380
CP_CTX_FAULT = 0x1384
CP_CTX_CLEAR_FAULT = 0x138C
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_PT_ENABLE = 0x13B0
CP_CTX_PT_SATP_LO = 0x13B4
CP_CTX_PT_SATP_HI = 0x13B8
CP_CTX_PT_VMID = 0x13BC
CP_CTX_WATCHDOG = 0x13EC
CP_CTX_FAULT_ADDR_LO = 0x1414
CP_CTX_FAULT_INFO = 0x1420
CP_VM_REQUESTS = 0x1600
CP_VM_TLB_HITS = 0x1604
CP_VM_TLB_MISSES = 0x1608
CP_VM_WALKS = 0x160C
CP_VM_WALK_LINES = 0x1610
CP_VM_FAULTS = 0x1614
CP_VM_FLUSH_ASID_COUNT = 0x1618
CP_VM_FLUSH_ALL_COUNT = 0x161C
CP_VM_LAST_FAULT_CODE = 0x1620
CP_VM_FLUSH = 0x162C

DMA_CTL = 0x2204
DMA_CMD = 0x2208
DMA_STATUS = 0x220C
DMA_IRQ_MASK = 0x2214
DMA_RING_BASE_LO = 0x221C
DMA_RING_BASE_HI = 0x2220
DMA_RING_SIZE = 0x2224
DMA_DOORBELL = 0x2230
DMA_REJECTS = 0x2238
DMA_CQ_BASE_LO = 0x224C
DMA_CQ_BASE_HI = 0x2250
DMA_CQ_SIZE = 0x2254
DMA_LAST_FAULT = 0x2278
DMA_FAULT_COUNT = 0x2274

# Opt-in windows absent from the default profile.
ATSPRI_CAP = 0x28C4
ATSPRI_CTL = 0x28C8
DTLB_CAP = 0x2100
DTLB_CTL = 0x2104
COH_IO_CAP = 0x25A0

# Graphics two-stage window (present on default profile).
TS_MMU_CAP = 0x1D80
TS_MMU_CTL = 0x1D84
TS_MMU_S2_SATP_LO = 0x1D88
TS_MMU_S2_SATP_HI = 0x1D8C
TS_MMU_FLUSH = 0x1D90
TS_MMU_STATUS = 0x1D98
TS_MMU_FAULT_CLEAR = 0x1DE4

VA_RING = 0x40000000
VA_DESC = 0x40001000
VA_TS = 0x40002000
TS_OFF = 0x8
PA_RING = 0x40000
PA_DESC = 0x41000
PA_TS = 0x42000
ROOT_A, L1_A, L0_A = 0x30000, 0x31000, 0x32000
DMA_SRC = 0x38000
DMA_DST = 0x39000
DMA_RING = 0x50000
DMA_CQ = 0x51000
DMA_LEN = 0x20
COMP_C = 0x2000
PTE_V, PTE_R, PTE_W, PTE_X = 0x001, 0x002, 0x004, 0x008
PTE_A, PTE_D = 0x040, 0x080
PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
PTE_ID_1G = PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D


class Script:
    def __init__(self):
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []

    def w(self, addr, value):
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s(self, addr, value):
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s64(self, addr, value):
        self.s(addr, value & 0xFFFFFFFF)
        self.s(addr + 4, (value >> 32) & 0xFFFFFFFF)

    def wait_eq(self, addr, mask, value, max_cycles=2000000):
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr, mask, value, max_cycles=2000000):
        self.lines.append(f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, name, addr):
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr, size, path):
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def text(self):
        return "\n".join(self.lines) + "\n"


def put32(buf, addr, value):
    struct.pack_into("<I", buf, addr, value & 0xFFFFFFFF)


def put64(buf, addr, value):
    struct.pack_into("<Q", buf, addr, value & 0xFFFFFFFFFFFFFFFF)


def put_leaf(buf, table, idx, pa, flags):
    put64(buf, table + 8 * idx, ((pa >> 12) << 10) | flags)


def put_cmd(buf, ring, off, opcode, size, payload):
    put32(buf, ring + off + 0x0, opcode)
    put32(buf, ring + off + 0x4, (size & 0xFFFF) << 16)
    put64(buf, ring + off + 0x8, payload)


def make_satp(root, asid):
    return (8 << 60) | ((asid & 0x1FF) << 44) | ((root >> 12) & 0xFFFFFFFFFF)


def build_image(path):
    img = bytearray(0x60000)
    prog = assembler.assemble_file(str(ROOT / "tests/programs/vecadd.s"))
    prog.write_image(img)
    put64(img, ROOT_A + 0, PTE_ID_1G)
    put64(img, ROOT_A + 8, ((L1_A >> 12) << 10) | PTE_V)
    put64(img, L1_A + 0, ((L0_A >> 12) << 10) | PTE_V)
    put_leaf(img, L0_A, 0, PA_RING, PTE_RWAD)
    put_leaf(img, L0_A, 1, PA_DESC, PTE_RWAD)
    put_leaf(img, L0_A, 2, PA_TS, PTE_RWAD)
    put_cmd(img, PA_RING, 0x00, 1, 64, VA_DESC)
    put_cmd(img, PA_RING, 0x10, 5, 0, 0xA5)
    put_cmd(img, PA_RING, 0x20, 7, 0, VA_TS + TS_OFF)
    put32(img, PA_DESC + 0x20, 1)
    put32(img, PA_DESC + 0x24, 1)
    put32(img, PA_DESC + 0x28, 1)
    put32(img, PA_DESC + 0x2C, 32)
    put32(img, PA_DESC + 0x30, 1)
    put32(img, PA_DESC + 0x34, 1)
    src = bytes((i * 7 + 5) & 0xFF for i in range(DMA_LEN))
    img[DMA_SRC:DMA_SRC + DMA_LEN] = src
    img[DMA_DST:DMA_DST + DMA_LEN] = bytes([0x77]) * DMA_LEN
    desc = da.encode_dma_descriptor(DMA_SRC, DMA_DST, DMA_LEN)
    img[DMA_RING:DMA_RING + len(desc)] = desc
    with open(path, "wb") as f:
        f.write(img)


def build_script(out_dir):
    sc = Script()
    paths = {}

    def dump(name, addr, size):
        p = os.path.join(out_dir, name + ".bin")
        paths[name] = p
        sc.dump(addr, size, p)

    def config_ctx(ctx, root, asid, vmid):
        sc.w(CP_CTX_SEL, ctx)
        sc.w(CP_CTX_ENABLE, 0)
        sc.w(CP_CTX_BASE_LO, VA_RING & 0xFFFFFFFF)
        sc.w(CP_CTX_BASE_HI, (VA_RING >> 32) & 0xFF)
        sc.w(CP_CTX_SIZE, 0x100)
        sc.w(CP_CTX_TAIL, 0)
        sc.w(CP_CTX_IRQ_MASK, 0xF)
        sc.w(CP_CTX_PRIORITY, 3)
        sc.w(CP_CTX_PREEMPT, 0)
        sc.w(CP_CTX_WATCHDOG, 0)
        sc.w(CP_CTX_PT_SATP_LO, (root >> 12) & 0xFFFFFFFF)
        sc.w(CP_CTX_PT_SATP_HI, make_satp(root, asid) >> 32)
        sc.w(CP_CTX_PT_VMID, vmid)
        sc.w(CP_CTX_PT_ENABLE, 1)
        sc.w(CP_CTX_TAIL, 0x30)
        sc.w(CP_CTX_ENABLE, 1)

    # Stage 1: translated CP-VM compute succeeds.
    config_ctx(0, ROOT_A, 3, 0x11)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 4000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA5, 4000000)
    sc.read("s1_fault", CP_CTX_FAULT)
    sc.read("s1_head", CP_CTX_HEAD)
    sc.read("s1_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("s1_vm_req", CP_VM_REQUESTS)
    sc.read("s1_vm_walks", CP_VM_WALKS)
    sc.read("s1_vm_flush_asid", CP_VM_FLUSH_ASID_COUNT)
    dump("s1_vec", COMP_C, 128)
    dump("s1_ts", PA_TS + TS_OFF, 8)

    # Stage 2: driver-style unmap ring leaf -> CP fault 0x49; DMA translation
    # is rejected loudly at the same time and its destination stays intact.
    sc.s64(L0_A + 8 * 0, 0)  # clear ring leaf PTE (driver VM unbind)
    sc.w(CP_VM_FLUSH, 1)
    config_ctx(1, ROOT_A, 3, 0x11)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x49, 2000000)
    sc.read("s2_cp_fault", CP_CTX_FAULT)
    sc.read("s2_cp_head", CP_CTX_HEAD)
    sc.read("s2_cp_faddr", CP_CTX_FAULT_ADDR_LO)
    sc.read("s2_cp_finfo", CP_CTX_FAULT_INFO)
    sc.read("s2_vm_last", CP_VM_LAST_FAULT_CODE)
    sc.read("s2_vm_faults", CP_VM_FAULTS)
    # DMA unsupported translation control (bit1) rejected loudly.
    sc.w(DMA_RING_BASE_LO, DMA_RING)
    sc.w(DMA_RING_BASE_HI, 0)
    sc.w(DMA_RING_SIZE, 0x1000)
    sc.w(DMA_CQ_BASE_LO, DMA_CQ)
    sc.w(DMA_CQ_BASE_HI, 0)
    sc.w(DMA_CQ_SIZE, 0x1000)
    sc.w(DMA_IRQ_MASK, 0xF)
    sc.w(DMA_CTL, 3)
    sc.read("s2_dma_ctl", DMA_CTL)
    sc.read("s2_dma_status", DMA_STATUS)
    sc.read("s2_dma_rejects", DMA_REJECTS)
    sc.read("s2_dma_last_fault", DMA_LAST_FAULT)
    sc.read("s2_dma_fault_count", DMA_FAULT_COUNT)
    dump("s2_dma_dst", DMA_DST, DMA_LEN)

    # Stage 3: repair ring PTE + flush + clear fault; same ring finishes
    # byte-exactly, and the independent DMA fault clears without affecting CP.
    leaf = ((PA_RING >> 12) << 10) | PTE_RWAD
    sc.s64(L0_A + 8 * 0, leaf)
    sc.w(CP_VM_FLUSH, 1)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 4000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA5, 4000000)
    sc.read("s3_fault", CP_CTX_FAULT)
    sc.read("s3_head", CP_CTX_HEAD)
    sc.read("s3_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("s3_vm_flush", CP_VM_FLUSH_ALL_COUNT)
    dump("s3_vec", COMP_C, 128)
    sc.w(DMA_CMD, 0x8)
    sc.read("s3_dma_clear_status", DMA_STATUS)
    sc.read("s3_dma_ctl", DMA_CTL)

    # Stage 4: default profile has no ATS/PRI, DTLB-invalidation or Coherent-I/O
    # window: reads zero and ignores writes. Two-stage graphics MMU is present
    # and its status/config negative matrix is checked.
    for name, addr in (("ats_cap", ATSPRI_CAP), ("dtlb_cap", DTLB_CAP),
                       ("coh_cap", COH_IO_CAP)):
        sc.read(name, addr)
    sc.w(ATSPRI_CTL, 0xFFFFFFFF)
    sc.w(DTLB_CTL, 0xFFFFFFFF)
    sc.read("ats_ctl_after_wr", ATSPRI_CTL)
    sc.read("dtlb_ctl_after_wr", DTLB_CTL)
    sc.read("ts_cap", TS_MMU_CAP)
    sc.read("ts_ctl_reset", TS_MMU_CTL)
    sc.read("ts_status_reset", TS_MMU_STATUS)
    sc.w(TS_MMU_S2_SATP_LO, 0x38000 >> 12)
    sc.w(TS_MMU_S2_SATP_HI, make_satp(0x38000, 2) >> 32)
    sc.w(TS_MMU_CTL, 1)
    sc.w(TS_MMU_FLUSH, 1)
    sc.read("ts_status_on", TS_MMU_STATUS)
    # Invalid stage-2 mode visible as status[3:0]=9; restore valid -> 0xB.
    bad_hi = (9 << 28) | ((make_satp(0x38000, 2) >> 32) & 0x0FFFFFFF)
    sc.w(TS_MMU_S2_SATP_HI, bad_hi)
    sc.read("ts_status_bad", TS_MMU_STATUS)
    sc.w(TS_MMU_S2_SATP_HI, make_satp(0x38000, 2) >> 32)
    sc.read("ts_status_restored", TS_MMU_STATUS)
    # Nested-without-stage2 negative: status low5=0x0A, then clear.
    sc.w(TS_MMU_CTL, 2)
    sc.read("ts_status_nested_nos2", TS_MMU_STATUS)
    sc.w(TS_MMU_FAULT_CLEAR, 1)
    sc.w(TS_MMU_CTL, 0)
    sc.read("ts_status_off", TS_MMU_STATUS)
    sc.lines.append("E")
    return sc, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", ""))
    ap.add_argument("--max-cycles", type=int, default=3000000)
    args = ap.parse_args()
    sim = args.sim or str(ROOT / "build/obj_dir/aurora_sim")
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        print(f"SKIP: simulator not available at {sim}")
        return 77
    out_dir = ROOT / "build/xval_mmu"
    out_dir.mkdir(parents=True, exist_ok=True)
    image = out_dir / "xval_mmu.img"
    build_image(image)
    sc, paths = build_script(out_dir)
    script = out_dir / "xval_mmu.script"
    script.write_text(sc.text(), encoding="utf-8")
    cmd = [sim, "--image", str(image), "--script", str(script),
           "--max-cycles", str(args.max_cycles)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        print(f"FAIL simulator exited {proc.returncode}", file=sys.stderr)
        return 1
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(sc.reads):
        sys.stderr.write(out)
        print(f"FAIL expected {len(sc.reads)} reads got {len(vals)}",
              file=sys.stderr)
        return 1
    regs = dict(zip([n for n, _a in sc.reads], vals))

    def need(cond, msg):
        if not cond:
            sys.stderr.write(out)
            print(f"FAIL {msg}", file=sys.stderr)
            raise SystemExit(1)

    ref = emu.run(assembler.assemble_file(
        str(ROOT / "tests/programs/vecadd.s")),
        grid=(1, 1, 1), block=(32, 1, 1), memory=bytearray(0x4000))
    need(ref.ok, "emulator reference faulted")
    want = bytes(ref.memory[COMP_C:COMP_C + 128])
    # Stage 1 success.
    need(regs["s1_fault"] == 0 and regs["s1_head"] == 0x30 and
         regs["s1_fence"] == 0xA5, "translated CP stage 1 fault")
    need(regs["s1_vm_req"] > 0 and regs["s1_vm_walks"] >= 2 and
         regs["s1_vm_flush_asid"] >= 1, "CP-VM counters")
    need(open(paths["s1_vec"], "rb").read() == want, "CP-VM vecadd output")
    ts1 = struct.unpack("<Q", open(paths["s1_ts"], "rb").read())[0]
    need(ts1 != 0, "translated TIMESTAMP missing")
    # Stage 2 fault + DMA rejection.
    need(regs["s2_cp_fault"] == 0x49 and regs["s2_cp_head"] == 0,
         f"cp fault={regs['s2_cp_fault']:#x} head={regs['s2_cp_head']}")
    need(regs["s2_cp_faddr"] == VA_RING, "cp fault VA")
    info = regs["s2_cp_finfo"]
    need(((info >> 1) & 0xF) == 1 and ((info >> 17) & 0xFF) == 2,
         f"cp fault detailed info {info:#x}")
    need(regs["s2_vm_last"] == 0x102 and regs["s2_vm_faults"] >= 1,
         "CP_VM last fault evidence")
    need(regs["s2_dma_ctl"] == 0 and regs["s2_dma_status"] & 0x4,
         f"DMA reject status={regs['s2_dma_status']:#x}")
    need(regs["s2_dma_rejects"] >= 1 and
         regs["s2_dma_last_fault"] == 0x0001015D and
         regs["s2_dma_fault_count"] >= 1,
         f"DMA translation fault evidence {regs['s2_dma_last_fault']:#x}")
    need(open(paths["s2_dma_dst"], "rb").read() ==
         bytes([0x77]) * DMA_LEN, "DMA translation reject wrote memory")
    # Stage 3 recovery.
    need(regs["s3_fault"] == 0 and regs["s3_head"] == 0x30 and
         regs["s3_fence"] == 0xA5, "CP recovery")
    need(regs["s3_vm_flush"] >= 1, f"CP_VM flush {regs['s3_vm_flush']}")
    need(open(paths["s3_vec"], "rb").read() == want,
         "recovered vecadd output mismatch")
    need(regs["s3_dma_clear_status"] & 0x4 == 0 and
         regs["s3_dma_ctl"] == 0, "DMA fault clear")
    # Stage 4 negative/opt-in windows + graphics two-stage config.
    need(regs["ats_cap"] == 0 and regs["dtlb_cap"] == 0 and
         regs["coh_cap"] == 0, "opt-in windows not zero on default build")
    need(regs["ats_ctl_after_wr"] == 0 and
         regs["dtlb_ctl_after_wr"] == 0,
         "opt-in windows did not ignore writes")
    need(regs["ts_cap"] == 0x27193F, f"TS cap {regs['ts_cap']:#x}")
    need(regs["ts_ctl_reset"] == 0 and regs["ts_status_reset"] & 0xF == 8,
         "TS reset defaults")
    need(regs["ts_status_on"] & 0xF == 0xB and
         regs["ts_status_bad"] & 0xF == 0x9 and
         regs["ts_status_restored"] & 0xF == 0xB,
         "TS status config matrix")
    need(regs["ts_status_nested_nos2"] & 0x1F == 0x0A,
         f"TS nested-nos2 status {regs['ts_status_nested_nos2']:#x}")
    need(regs["ts_status_off"] & 0xF == 0xA, "TS status off config")
    cycles = int(CYCLE_RE.search(out).group(1)) if CYCLE_RE.search(out) else 0
    print(f"PASS xval_mmu: cycles={cycles} vec=32/32 "
          f"cp_fault=0x{regs['s2_cp_fault']:x} "
          f"vm_faults={regs['s2_vm_faults']} "
          f"dma_reject=0x{regs['s2_dma_last_fault']:x} "
          f"ts_cap=0x{regs['ts_cap']:x} "
          f"ts_on=0x{regs['ts_status_on'] & 0xF:x} "
          f"ts_nos2=0x{regs['ts_status_nested_nos2'] & 0x1F:x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
