#!/usr/bin/env python3
"""A1d full-system shared GPU MMU/TLB hierarchy RTL test.

Runs the opt-in shared-MMU AuroraTop simulator (`AURORA_SHARED_MMU=1
scripts/build_sim.sh`) and covers:

* two CP hardware contexts executing the same `vecadd_mmu` kernel through the
  same VAs (A/C/ring/descriptor/TIMESTAMP) mapped to private physical pages;
  both CP metadata and CU loads/stores/fetches go through one shared
  ASID/VMID-tagged TLB/PWC/walker service;
* a page-table leaf remap under the same root/ASID followed by an explicit
  flush-by-ASID: both the CP ring/TIMESTAMP and the CU data/fetch translations
  observe the new physical page and stale entries cannot survive;
* a CU fault in one context (unmapped kernel A leaf) isolated to that
  context, with precise shared-window attribution (engine/context/ASID/VMID/
  VA/access/detailed code), then a repaired leaf + flush-by-ASID + clearFault
  recovery that completes the kernel;
* legacy `ptEnable=0` physical CP context regression: no translation requests
  are added to the shared hierarchy and FENCE/TIMESTAMP still work;
* the shared-MMU host window `0x1880..0x18e7` counters, shootdown/invalidation
  evidence and composition with the existing `CP_VM_*` window.

Exit code 77 when the shared-MMU simulator is not available.

Usage (from the repository root, after AURORA_SHARED_MMU=1 scripts/build_sim.sh)::

    python3 tests/run_shared_mmu_sim.py
    python3 tests/run_shared_mmu_sim.py --sim build/obj_dir_shared/aurora_sim
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

# Host-visible registers (Host.scala).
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
CP_CTX_RESET = 0x1394
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_PT_ENABLE = 0x13B0
CP_CTX_PT_SATP_LO = 0x13B4
CP_CTX_PT_SATP_HI = 0x13B8
CP_CTX_PT_VMID = 0x13BC
CP_CTX_WATCHDOG = 0x13EC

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
CP_VM_FLUSH_ASID_COUNT = 0x1618
CP_VM_FLUSH_ALL_COUNT = 0x161C

SH_MMU_REQUESTS = 0x1880
SH_MMU_TLB_HITS = 0x1884
SH_MMU_TLB_MISSES = 0x1888
SH_MMU_WALKS = 0x188C
SH_MMU_PWC_HITS = 0x1890
SH_MMU_WALK_LINES = 0x1894
SH_MMU_FAULTS = 0x1898
SH_MMU_SHOOTDOWNS = 0x189C
SH_MMU_FLUSH_ALL_COUNT = 0x18A0
SH_MMU_FLUSH_ASID_COUNT = 0x18A4
SH_MMU_FLUSH_VMID_COUNT = 0x18A8
SH_MMU_INVALIDATED = 0x18AC
SH_MMU_DRAIN_CYCLES = 0x18B0
SH_MMU_MAX_DRAIN = 0x18B4
SH_MMU_LAST_FAULT_INFO = 0x18B8
SH_MMU_LAST_FAULT_TAGS = 0x18BC
SH_MMU_LAST_FAULT_ADDR_LO = 0x18C0
SH_MMU_LAST_FAULT_ADDR_HI = 0x18C4
SH_MMU_FAULT_CP = 0x18C8
SH_MMU_FAULT_CU_DATA = 0x18CC
SH_MMU_FAULT_CU_FETCH = 0x18D0
SH_MMU_STATUS = 0x18D4
SH_MMU_FLUSH_ALL = 0x18D8
SH_MMU_FLUSH_ASID = 0x18DC
SH_MMU_FLUSH_VMID = 0x18E0
SH_MMU_VMID = 0x18E4

VA_A = 0x40000000
VA_C = 0x40001000
VA_RING = 0x40002000
VA_DESC = 0x40003000
VA_TS = 0x40004000
TS_OFF = 0x008

# Identity low memory: code at 0, B input at 0x10080.
PA_B_IN = 0x10080

# Context A pages/tables.
ROOT_A, L1_A, L0_A = 0x30000, 0x31000, 0x32000
PA_A0, PA_C0, PA_RING_A, PA_DESC_A, PA_TS_A = 0x40000, 0x41000, 0x42000, 0x43000, 0x44000
PA_C0_NEW = 0x45000
PA_C1_NEW = 0x51000
# Context B pages/tables.
ROOT_B, L1_B, L0_B = 0x33000, 0x34000, 0x35000
PA_A1, PA_C1, PA_RING_B, PA_DESC_B, PA_TS_B = 0x46000, 0x47000, 0x48000, 0x49000, 0x4A000
# Fault/recovery context C pages/tables.
ROOT_C, L1_C, L0_C = 0x36000, 0x37000, 0x38000
PA_A2, PA_C2, PA_RING_C, PA_DESC_C, PA_TS_C = 0x4B000, 0x4C000, 0x4D000, 0x4E000, 0x4F000
# Legacy physical ring.
PA_PHYS_RING = 0x50000
PA_PHYS_TS = 0x50008  # TS payload uses 0x60008 below

PTE_V = 0x001
PTE_R = 0x002
PTE_W = 0x004
PTE_X = 0x008
PTE_A = 0x040
PTE_D = 0x080
PTE_ID_1G = PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D
PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D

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

    def wait_eq(self, addr: int, mask: int, value: int,
                max_cycles: int = 2000000) -> None:
        self.lines.append(
            f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr: int, mask: int, value: int,
                max_cycles: int = 2000000) -> None:
        self.lines.append(
            f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, name: str, addr: int) -> None:
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr: int, size: int, path: str) -> None:
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def make_satp(root: int, asid: int) -> int:
    return (8 << 60) | ((asid & 0x1FF) << 44) | ((root >> 12) & 0xFFFFFFFFFF)


def put_cmd(sc: Script, base: int, off: int, opcode: int, size: int,
            payload: int) -> None:
    sc.s(base + off + 0x0, opcode)
    sc.s(base + off + 0x4, (size & 0xFFFF) << 16)
    sc.s(base + off + 0x8, payload & 0xFFFFFFFF)
    hi = (payload >> 32) & 0xFFFFFFFF
    if hi:
        sc.s(base + off + 0xC, hi)


def put_dispatch_desc(sc: Script, base: int, grid: int, block: int) -> None:
    sc.s(base + 0x20, grid)
    sc.s(base + 0x24, 1)
    sc.s(base + 0x28, 1)
    sc.s(base + 0x2C, block)
    sc.s(base + 0x30, 1)
    sc.s(base + 0x34, 1)


def put_leaf(sc: Script, table: int, idx: int, pa: int, flags: int) -> None:
    sc.s64(table + 8 * idx, ((pa >> 12) << 10) | flags)


def build_tree(sc: Script, root: int, l1: int, l0: int,
               pa_a: int, pa_c: int, pa_ring: int, pa_desc: int,
               pa_ts: int, a_valid: bool = True) -> None:
    sc.s64(root + 0, PTE_ID_1G)
    sc.s64(root + 8, ((l1 >> 12) << 10) | PTE_V)
    sc.s64(l1 + 0, ((l0 >> 12) << 10) | PTE_V)
    sc.s64(l0 + 0, (((pa_a >> 12) << 10) | PTE_RWAD) if a_valid else 0)
    put_leaf(sc, l0, 1, pa_c, PTE_RWAD)
    put_leaf(sc, l0, 2, pa_ring, PTE_RWAD)
    put_leaf(sc, l0, 3, pa_desc, PTE_RWAD)
    put_leaf(sc, l0, 4, pa_ts, PTE_RWAD)


def fill_words(sc: Script, addr: int, words: list[int]) -> None:
    for i, w in enumerate(words):
        sc.s(addr + 4 * i, w)


def config_ctx(sc: Script, ctx: int, base: int, tail: int, root: int,
               asid: int, vmid: int, enable_pt: bool = True) -> None:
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
    sc.w(CP_CTX_TAIL, tail)


def build_ring(sc: Script, ring_pa: int, desc_pa: int, fence: int) -> None:
    put_cmd(sc, ring_pa, 0x00, 1, 64, VA_DESC)
    put_cmd(sc, ring_pa, 0x10, 5, 0, fence)
    put_cmd(sc, ring_pa, 0x20, 7, 0, VA_TS + TS_OFF)
    put_dispatch_desc(sc, desc_pa, 1, 32)


def build_script(out_dir: str) -> Script:
    sc = Script()

    # Sv39 trees: identity 1 GiB leaf for code/B, private 4 KiB pages for
    # A/C and CP ring/descriptor/TIMESTAMP.
    build_tree(sc, ROOT_A, L1_A, L0_A, PA_A0, PA_C0,
               PA_RING_A, PA_DESC_A, PA_TS_A)
    build_tree(sc, ROOT_B, L1_B, L0_B, PA_A1, PA_C1,
               PA_RING_B, PA_DESC_B, PA_TS_B)
    build_tree(sc, ROOT_C, L1_C, L0_C, PA_A2, PA_C2,
               PA_RING_C, PA_DESC_C, PA_TS_C, a_valid=False)

    # Inputs and sentinel outputs.
    fill_words(sc, PA_B_IN, [7] * 32)
    fill_words(sc, PA_A0, list(range(32)))
    fill_words(sc, PA_A1, [1000 + i for i in range(32)])
    fill_words(sc, PA_A2, [2000 + i for i in range(32)])
    fill_words(sc, PA_C0, [0xDEADBEEF] * 32)
    fill_words(sc, PA_C0_NEW, [0xDEADBEEF] * 32)
    fill_words(sc, PA_C1, [0xDEADBEEF] * 32)
    fill_words(sc, PA_C1_NEW, [0xDEADBEEF] * 32)
    fill_words(sc, PA_C2, [0xDEADBEEF] * 32)
    sc.s64(PA_TS_A + TS_OFF, 0)
    sc.s64(PA_TS_B + TS_OFF, 0)
    sc.s64(PA_TS_C + TS_OFF, 0)

    build_ring(sc, PA_RING_A, PA_DESC_A, 0xA0)
    build_ring(sc, PA_RING_B, PA_DESC_B, 0xB0)
    build_ring(sc, PA_RING_C, PA_DESC_C, 0xC0)

    # Legacy physical ring (context 3): NOP + FENCE + TIMESTAMP.
    put_cmd(sc, PA_PHYS_RING, 0x00, 0, 0, 0)
    put_cmd(sc, PA_PHYS_RING, 0x10, 5, 0, 0xD0)
    put_cmd(sc, PA_PHYS_RING, 0x20, 7, 0, 0x60008)
    sc.s64(0x60008, 0)

    # --- Stage 1: context 0, ASID 3 / VMID 0x10, root A.
    config_ctx(sc, 0, VA_RING, 0x30, ROOT_A, 3, 0x10)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA0)
    sc.read("s1_fault", CP_CTX_FAULT)
    sc.read("s1_head", CP_CTX_HEAD)
    sc.read("s1_cpvm_req", CP_VM_REQUESTS)
    sc.read("s1_cpvm_hit", CP_VM_TLB_HITS)
    sc.read("s1_sh_req", SH_MMU_REQUESTS)
    sc.read("s1_sh_hit", SH_MMU_TLB_HITS)
    sc.read("s1_sh_miss", SH_MMU_TLB_MISSES)
    sc.read("s1_sh_walk", SH_MMU_WALKS)
    sc.read("s1_sh_pwc", SH_MMU_PWC_HITS)
    sc.read("s1_sh_lines", SH_MMU_WALK_LINES)
    sc.read("s1_sh_flush_asid", SH_MMU_FLUSH_ASID_COUNT)
    c0_path = os.path.join(out_dir, "sh_c0.bin")
    ts_a_path = os.path.join(out_dir, "sh_ts_a.bin")
    sc.dump(PA_C0, 128, c0_path)
    sc.dump(PA_TS_A + TS_OFF, 8, ts_a_path)

    # --- Stage 2: context 1, same ASID, private VMID/root B, same VAs.
    sc.w(CP_CTX_ENABLE, 0)
    config_ctx(sc, 1, VA_RING, 0x30, ROOT_B, 3, 0x20)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xB0)
    sc.read("s2_fault", CP_CTX_FAULT)
    sc.read("s2_head", CP_CTX_HEAD)
    sc.read("s2_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("s2_sh_flush_asid", SH_MMU_FLUSH_ASID_COUNT)
    sc.read("s2_sh_invalidated", SH_MMU_INVALIDATED)
    sc.read("s2_sh_shootdowns", SH_MMU_SHOOTDOWNS)
    c1_path = os.path.join(out_dir, "sh_c1.bin")
    ts_b_path = os.path.join(out_dir, "sh_ts_b.bin")
    sc.dump(PA_C1, 128, c1_path)
    sc.dump(PA_TS_B + TS_OFF, 8, ts_b_path)
    # Context 0 output/TS untouched by context 1.
    sc.dump(PA_C0, 128, os.path.join(out_dir, "sh_c0_after_b.bin"))
    sc.dump(PA_TS_A + TS_OFF, 8, os.path.join(out_dir, "sh_ts_a_after_b.bin"))

    # --- Stage 3: same context/root/ASID, remap the C leaf, explicit
    # flush-by-ASID. Context 1 is the most recently scheduled context, so
    # its ASID->satp shadow is warm and the only shootdown is the explicit one.
    sc.w(CP_CTX_ENABLE, 0)
    fill_words(sc, PA_C1, [0xDEADBEEF] * 32)
    fill_words(sc, PA_C1_NEW, [0xDEADBEEF] * 32)
    put_leaf(sc, L0_B, 1, PA_C1_NEW, PTE_RWAD)
    sc.w(CP_CTX_SEL, 1)
    sc.read("s3_flush_before", SH_MMU_FLUSH_ASID_COUNT)
    sc.w(SH_MMU_FLUSH_ASID, 3)
    sc.wait_ge(SH_MMU_FLUSH_ASID_COUNT, 0xFFFFFFFF, 1)
    sc.read("s3_sh_flush_asid", SH_MMU_FLUSH_ASID_COUNT)
    sc.read("s3_sh_invalidated", SH_MMU_INVALIDATED)
    sc.read("s3_sh_shootdowns", SH_MMU_SHOOTDOWNS)
    sc.w(CP_CTX_RESET, 1)
    config_ctx(sc, 1, VA_RING, 0x30, ROOT_B, 3, 0x20)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xB0)
    sc.read("s3_fault", CP_CTX_FAULT)
    sc.read("s3_flush_after", SH_MMU_FLUSH_ASID_COUNT)
    sc.dump(PA_C1, 128, os.path.join(out_dir, "sh_c1_remap_old.bin"))
    sc.dump(PA_C1_NEW, 128, os.path.join(out_dir, "sh_c1_new.bin"))
    sc.dump(PA_TS_B + TS_OFF, 8, os.path.join(out_dir, "sh_ts_b_remap.bin"))

    # --- Stage 4: fault isolation in context 2 (unmapped A leaf) and recovery.
    sc.w(CP_CTX_ENABLE, 0)
    config_ctx(sc, 2, VA_RING, 0x30, ROOT_C, 5, 0x30)
    sc.read("s4_fault_cp_before", SH_MMU_FAULT_CP)
    sc.read("s4_fault_cudata_before", SH_MMU_FAULT_CU_DATA)
    sc.read("s4_fault_cufetch_before", SH_MMU_FAULT_CU_FETCH)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_FAULT, 0xFF, 1)
    sc.read("s4_fault", CP_CTX_FAULT)
    sc.read("s4_head", CP_CTX_HEAD)
    sc.read("s4_faddr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("s4_faddr_hi", CP_CTX_FAULT_ADDR_HI)
    sc.read("s4_finfo", CP_CTX_FAULT_INFO)
    sc.read("s4_cudata_after", SH_MMU_FAULT_CU_DATA)
    sc.read("s4_cufetch_after", SH_MMU_FAULT_CU_FETCH)
    sc.read("s4_sh_last_info", SH_MMU_LAST_FAULT_INFO)
    sc.read("s4_sh_last_tags", SH_MMU_LAST_FAULT_TAGS)
    sc.read("s4_sh_last_lo", SH_MMU_LAST_FAULT_ADDR_LO)
    sc.read("s4_sh_last_hi", SH_MMU_LAST_FAULT_ADDR_HI)
    sc.dump(PA_C2, 128, os.path.join(out_dir, "sh_c2_fault.bin"))

    # Repair the A leaf, flush ASID 5 across the hierarchy, clear the fault.
    sc.w(CP_CTX_ENABLE, 0)
    put_leaf(sc, L0_C, 0, PA_A2, PTE_RWAD)
    sc.w(SH_MMU_FLUSH_ASID, 5)
    sc.wait_ge(SH_MMU_FLUSH_ASID_COUNT, 0xFFFFFFFF, 1)
    sc.w(CP_CTX_SEL, 2)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xC0)
    sc.read("s4_rec_fault", CP_CTX_FAULT)
    sc.read("s4_rec_head", CP_CTX_HEAD)
    sc.read("s4_rec_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("s4_sh_faults", SH_MMU_FAULTS)
    sc.read("s4_sh_shootdowns", SH_MMU_SHOOTDOWNS)
    sc.read("s4_sh_invalidated", SH_MMU_INVALIDATED)
    sc.read("s4_sh_drain", SH_MMU_DRAIN_CYCLES)
    sc.read("s4_sh_maxdrain", SH_MMU_MAX_DRAIN)
    sc.read("s4_sh_status", SH_MMU_STATUS)
    sc.read("s4_sh_walk_lines", SH_MMU_WALK_LINES)
    sc.dump(PA_C2, 128, os.path.join(out_dir, "sh_c2_recovered.bin"))

    # --- Stage 5: legacy physical context bypasses the shared hierarchy.
    sc.w(CP_CTX_ENABLE, 0)
    sc.read("s5_sh_req_before", SH_MMU_REQUESTS)
    config_ctx(sc, 3, PA_PHYS_RING, 0x30, 0, 0, 0, enable_pt=False)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xD0)
    sc.read("s5_fault", CP_CTX_FAULT)
    sc.read("s5_sh_req_after", SH_MMU_REQUESTS)
    sc.read("s5_sh_walk_lines", SH_MMU_WALK_LINES)
    sc.read("s5_sh_since_reset", SH_MMU_SHOOTDOWNS)
    sc.dump(0x60008, 8, os.path.join(out_dir, "sh_phys_ts.bin"))

    sc.lines.append("E")
    return sc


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


def u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little")


def u64(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 8], "little")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SHARED_SIM", ""))
    ap.add_argument("--max-cycles", type=int, default=4000000)
    args = ap.parse_args()
    sim = args.sim or os.path.join(
        ROOT, "build", "obj_dir_shared", "aurora_sim")
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        print(f"SKIP: shared-MMU simulator not available at {sim} "
              "(run AURORA_SHARED_MMU=1 scripts/build_sim.sh)")
        return 77

    build = os.path.join(ROOT, "build", "shared_mmu_sim")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(ROOT, "sw", "soc", "kernels", "vecadd_mmu.s")
    image = os.path.join(build, "vecadd_mmu.img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", os.path.join(build, "vecadd_mmu.hex"), "--image", image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))
    sc = build_script(build)
    script_path = os.path.join(build, "shared_mmu.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    out, regs = run_sim(sim, image, script_path,
                        [name for name, _addr in sc.reads], args.max_cycles)

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    def read_bin(name: str) -> bytes:
        path = os.path.join(build, name)
        try:
            return open(path, "rb").read()
        except OSError:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL missing dump {name}")

    def words(data: bytes) -> list[int]:
        return [u32(data, 4 * i) for i in range(len(data) // 4)]

    # Outputs per context.
    c0 = words(read_bin("sh_c0.bin"))
    c1 = words(read_bin("sh_c1.bin"))
    c0_after_b = words(read_bin("sh_c0_after_b.bin"))
    want_c0 = [i + 7 for i in range(32)]
    want_c1 = [1000 + i + 7 for i in range(32)]
    want_c2 = [2000 + i + 7 for i in range(32)]
    need(c0 == want_c0, f"ctx0 C mismatch: {c0[:4]}")
    need(c1 == want_c1, f"ctx1 C mismatch: {c1[:4]}")
    need(c0_after_b == want_c0, "ctx1 overwrote ctx0 private C page")
    ts_a = u64(read_bin("sh_ts_a.bin"), 0)
    ts_b = u64(read_bin("sh_ts_b.bin"), 0)
    ts_a_after_b = u64(read_bin("sh_ts_a_after_b.bin"), 0)
    need(ts_a != 0 and ts_a == ts_a_after_b,
         f"ctx0 TIMESTAMP isolated: {ts_a:#x} vs {ts_a_after_b:#x}")
    need(ts_b != 0 and ts_b != ts_a,
         f"ctx1 TIMESTAMP private: {ts_b:#x} vs {ts_a:#x}")

    # Stage 1/2 evidence and shared counters.
    need(regs["s1_fault"] == 0, f"stage1 fault={regs['s1_fault']:#x}")
    need(regs["s1_head"] & 0xFFFFFFFF == 0x30, "stage1 head")
    need(regs["s1_cpvm_req"] > 0 and regs["s1_cpvm_hit"] > 0,
         "CP_VM counters did not advance in shared mode")
    need(regs["s1_sh_req"] > regs["s1_cpvm_req"] // 2,
         "shared requests lower than CP requests")
    need(regs["s1_sh_hit"] > 0 and regs["s1_sh_miss"] >= 2 and
         regs["s1_sh_walk"] >= 2 and regs["s1_sh_lines"] > 0,
         f"stage1 shared counters {regs}")
    need(regs["s1_sh_pwc"] > 0, "shared PWC saw no hits")
    need(regs["s2_fault"] == 0, f"stage2 fault={regs['s2_fault']:#x}")
    need(regs["s2_head"] & 0xFFFFFFFF == 0x30, "stage2 head")
    need(regs["s2_fence"] & 0xFFFFFFFF == 0xB0, "stage2 fence")
    need(regs["s2_sh_flush_asid"] >= regs["s1_sh_flush_asid"] + 1,
         "same-ASID root change did not broadcast flush-by-ASID")
    need(regs["s2_sh_shootdowns"] > 0 and regs["s2_sh_invalidated"] > 0,
         "shared shootdown/invalidation counters did not advance")
    need(regs["s2_sh_invalidated"] >= 1, "root change invalidated nothing")

    # Stage 3: remap + explicit flush-by-ASID across CP and CU engines.
    need(regs["s3_sh_flush_asid"] >= regs["s3_flush_before"] + 1,
         "explicit shared flush-by-ASID not counted")
    need(regs["s3_sh_shootdowns"] >= 2, "expected >=2 shared shootdowns")
    need(regs["s3_sh_invalidated"] > regs["s2_sh_invalidated"],
         "explicit flush-by-ASID invalidated nothing")
    need(regs["s3_flush_after"] == regs["s3_sh_flush_asid"],
         "unchanged root/asid should not add an automatic shootdown")
    need(regs["s3_fault"] == 0, f"stage3 fault={regs['s3_fault']:#x}")
    c1_old = words(read_bin("sh_c1_remap_old.bin"))
    c1_new = words(read_bin("sh_c1_new.bin"))
    need(c1_old == [0xDEADBEEF] * 32,
         "old C page changed after remap flush")
    need(c1_new == want_c1,
         f"remapped C page mismatch: {c1_new[:4]}")
    ts_b_remap = u64(read_bin("sh_ts_b_remap.bin"), 0)
    need(ts_b_remap != 0 and ts_b_remap != ts_b,
         "remapped CP TIMESTAMP did not write")

    # Stage 4: CU fault attribution, isolation and recovery.
    c2_fault = regs["s4_fault"]
    need(c2_fault != 0, "stage4 unmapped kernel did not fault the CP")
    need(regs["s4_head"] & 0xFFFFFFFF == 0x00,
         f"fault moved head to {regs['s4_head']:#x}")
    need(regs["s4_faddr_lo"] == 0x40000000 and regs["s4_faddr_hi"] == 0,
         f"fault VA mismatch: {regs['s4_faddr_hi']:#x}{regs['s4_faddr_lo']:08x}")
    finfo = regs["s4_finfo"]
    need(finfo & 1, "stage4 CP fault evidence invalid")
    need(((finfo >> 1) & 0xF) == 2, "stage4 fault evidence context != 2")
    need(((finfo >> 15) & 3) == 1, "stage4 fault evidence access != load")
    need(regs["s4_cudata_after"] == regs["s4_fault_cudata_before"] + 1 or
         regs["s4_cufetch_after"] == regs["s4_fault_cufetch_before"] + 1,
         "shared fault counters did not attribute CU fault")
    lf_info = regs["s4_sh_last_info"]
    lf_tags = regs["s4_sh_last_tags"]
    need(((lf_info >> 8) & 1) == 1 and (lf_info & 0xFF) == 2,
         f"shared last-fault info {lf_info:#x}")
    need((lf_tags & 0x1FF) == 5, f"shared last-fault ASID {lf_tags:#x}")
    need(((lf_tags >> 9) & 0xFF) == 0x30,
         f"shared last-fault VMID {lf_tags:#x}")
    need(((lf_tags >> 22) & 3) == 1, f"shared last-fault engine {lf_tags:#x}")
    need(regs["s4_sh_last_lo"] == 0x40000000 and regs["s4_sh_last_hi"] == 0,
         "shared last-fault VA mismatch")
    c2_fault_words = words(read_bin("sh_c2_fault.bin"))
    need(c2_fault_words == [0xDEADBEEF] * 32,
         "faulting kernel modified C before fault")

    need(regs["s4_rec_fault"] == 0, "stage4 recovery fault not cleared")
    need(regs["s4_rec_head"] & 0xFFFFFFFF == 0x30, "stage4 recovery head")
    need(regs["s4_rec_fence"] & 0xFFFFFFFF == 0xC0, "stage4 recovery fence")
    c2_rec = words(read_bin("sh_c2_recovered.bin"))
    need(c2_rec == want_c2, f"recovered C mismatch: {c2_rec[:4]}")
    need(regs["s4_sh_faults"] >= 1, "shared fault counter did not advance")
    need(regs["s4_sh_shootdowns"] >= 3, "shared shootdown count too low")
    need(regs["s4_sh_drain"] > 0 and regs["s4_sh_maxdrain"] > 0,
         f"shared drain counters {regs['s4_sh_drain']}/{regs['s4_sh_maxdrain']}")
    need(regs["s4_sh_status"] & 2, "shared hierarchy not reported enabled")

    # Stage 5: legacy physical context adds no translation requests.
    need(regs["s5_fault"] == 0, f"legacy physical fault={regs['s5_fault']:#x}")
    need(regs["s5_sh_req_after"] == regs["s5_sh_req_before"],
         "legacy physical context added shared translation requests")
    need(regs["s5_sh_walk_lines"] == regs["s4_sh_walk_lines"],
         "legacy physical context added walk lines")
    need(u64(read_bin("sh_phys_ts.bin"), 0) != 0,
         "legacy physical TIMESTAMP did not write")

    print("PASS shared_mmu_rtl: two-context same-VA isolation, CP+CU shared "
          "hierarchy, remap+flush-by-ASID, fault/recovery, legacy physical")
    print(f"  shared: req={regs['s1_sh_req']}+ hit={regs['s1_sh_hit']} "
          f"miss={regs['s1_sh_miss']} walks={regs['s1_sh_walk']} "
          f"pwc={regs['s1_sh_pwc']} lines={regs['s1_sh_lines']} "
          f"shootdowns={regs['s4_sh_shootdowns']} "
          f"invalidated={regs['s4_sh_invalidated']} "
          f"drain={regs['s4_sh_drain']}/{regs['s4_sh_maxdrain']} "
          f"faults={regs['s4_sh_faults']} "
          f"cuData={regs['s4_cudata_after']} cuFetch={regs['s4_cufetch_after']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
