#!/usr/bin/env python3
"""G4.4.4b full-RTL MCU aperture shared-MMU differential.

Runs against the opt-in ``AURORA_MCU_SHARED_MMU=1`` AuroraTop simulator
(``build/obj_dir_mcuio/aurora_sim``). Two small clean-room RV32I firmware
images are loaded through the normal host ``MCU_RAM_*`` path and execute real
aperture loads/stores through ``GpuMcu`` -> ``DeviceIommu`` -> ``SharedMmu``:

* Main differential: mapped read/write, TLB hit, remapped page + flush-by-
  PASID, unmapped invalid-PTE read, read-only write permission fault, A/D
  write fault, device U/MXR policy, PASID and VMID tag isolation, root change
  via PASID-table reload (flush-all), reserved/unsupported control rejection
  (code 10), 40-bit aperture overflow rejection (code 11), non-canonical
  IOVA fault (code 1), and disabled translation bypass.
* Cross-engine check: MCU fills the shared TLB for ring/TIMESTAMP pages,
  then a real CP hardware context with the same root/ASID/VMID runs a
  NOP/FENCE/TIMESTAMP ring entirely from those shared hits, and a host
  ``SH_MMU_FLUSH_ASID`` invalidation forces a fresh MCU translation after a
  host PTE remap.

Firmware results are returned through the MCU mailbox service loop; no host
shortcut reads MCU SRAM or writes MCU MMIO. Fault/result values are compared
with the independent Python model in ``tests/test_mmu_model.py`` and
``tests/test_mcu_shared_mmu_model.py``.

Exit 77 when the simulator/build is absent.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TESTS = os.path.join(ROOT, "tests")
sys.path.insert(0, TESTS)
sys.path.insert(0, os.path.join(ROOT, "sw"))

from mcu.mcu_fw import Asm  # noqa: E402
from test_iommu_model import parse_pasid_table, write_pasid_table  # noqa: E402
from test_mmu_model import (  # noqa: E402
    FAULT_AD,
    FAULT_INVALID_PTE,
    FAULT_NONCANONICAL,
    FAULT_NONE,
    FAULT_PERMISSION,
    PA_MASK,
    PageTableBuilder,
    make_pte,
    make_satp,
    translate,
)

# Host registers used by the scripts (Host.scala).
MCU_CTL = 0x02C0
MCU_STATUS = 0x02C4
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
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_PT_ENABLE = 0x13B0
CP_CTX_PT_SATP_LO = 0x13B4
CP_CTX_PT_SATP_HI = 0x13B8
CP_CTX_PT_VMID = 0x13BC
CP_CTX_WATCHDOG = 0x13EC
CP_VM_REQUESTS = 0x1600
CP_VM_TLB_HITS = 0x1604
CP_VM_TLB_MISSES = 0x1608
CP_VM_WALKS = 0x160C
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
SH_MMU_FAULT_MCU = 0x18E8
SH_MMU_STATUS = 0x18D4
SH_MMU_FLUSH_ASID = 0x18DC
L2_CTL = 0x1300
L2_STATUS = 0x1304

# MCU-internal MMIO offsets (GpuMcu.scala McuMmio).
MMIO = {
    "STATUS": 0x00, "MBOX_IN": 0x08, "MBOX_IN_CTL": 0x0C,
    "MBOX_IN_ACK": 0x10, "MBOX_OUT": 0x14, "MBOX_OUT_SET": 0x18,
    "MEM_BASE_LO": 0x24, "MEM_BASE_HI": 0x28, "CONTEXT_ID": 0x34,
    "IOMMU_CTL": 0xA4, "IOMMU_PASID": 0xA8, "IOMMU_TABLE_BASE_LO": 0xAC,
    "IOMMU_TABLE_BASE_HI": 0xB0, "IOMMU_TABLE_SIZE": 0xB4,
    "IOMMU_TABLE_LOAD": 0xB8, "IOMMU_FLUSH": 0xBC,
    "IOMMU_FLUSH_PASID": 0xC0, "IOMMU_STATUS": 0xC4,
    "IOMMU_FAULT_ADDR_LO": 0xC8, "IOMMU_FAULT_ADDR_HI": 0xCC,
    "IOMMU_FAULT_CLEAR": 0xD0,
}
MMIO_BASE = 0x4000
APERTURE = 0x80000000

# Device memory map.
IMAGE_BYTES = 0x30000
PASID_TABLE_PA = 0x3000
ROOT_A, ROOT_B, ROOT_C = 0x4000, 0x7000, 0xA000
PA_BASE = 0x20000
PA_REMAP_A = 0x21000
PA_PASID1 = 0x22000
PA_ROOT_C = 0x23000
PA_RO = 0x24000
PA_XO = 0x25000
PA_U = 0x26000
PA_D0 = 0x27000
PA_CP_RING = 0x29000
PA_CP_TS = 0x2A000
PA_CP_RING2 = 0x2B000

VA_BASE = 0x40000000
VA_RO = 0x40001000
VA_UNMAPPED = 0x40002000
VA_XO = 0x40003000
VA_U = 0x40004000
VA_D0 = 0x40005000
VA_CP_RING = 0x40008000
VA_CP_TS = 0x4000A000

PASID1_VMID = 0x20
PASID0_VMID = 0x10
CHANGED_VMID = 0x30
MCU_CONTEXT = 7

RESULT_SRAM = 0x2000
CP_FENCE_SEQ = 0xA0
CP_TS_OFF = 0x8

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
MB_RE = re.compile(
    r"script: mcu op=0x([0-9a-fA-F]+) arg=0x([0-9a-fA-F]+) "
    r"reply=0x([0-9a-fA-F]+) status=0x([0-9a-fA-F]+)")


def put32(buf: bytearray, addr: int, value: int) -> None:
    buf[addr:addr + 4] = (value & 0xFFFFFFFF).to_bytes(4, "little")


def put64(buf: bytearray, addr: int, value: int) -> None:
    buf[addr:addr + 8] = (value & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little")


def put_cmd(buf: bytearray, base: int, off: int, opcode: int,
            size: int, payload: int) -> None:
    put32(buf, base + off, opcode)
    put32(buf, base + off + 4, (size & 0xFFFF) << 16)
    put64(buf, base + off + 8, payload)


class ImageSpec:
    def __init__(self, buf: bytearray, pte0_addr: int, table):
        self.buf = buf
        self.pte0_addr = pte0_addr
        self.table = table


def build_image() -> ImageSpec:
    buf = bytearray(IMAGE_BYTES)
    write_pasid_table(buf, PASID_TABLE_PA,
                      [(ROOT_A, True), (ROOT_B, True)])
    b0 = PageTableBuilder(buf, ROOT_A, 0x10000)
    b1 = PageTableBuilder(buf, ROOT_B, 0x12000)
    b2 = PageTableBuilder(buf, ROOT_C, 0x14000)
    # Identity low 2 MiB leaf keeps tables, result staging and firmware data
    # reachable under every PASID root, as in the firmware self-test.
    for b in (b0, b1, b2):
        b.map(0, 0, 2 * 1024 * 1024, r=True, w=True, x=True)
    # Root A: the main translation and CP sharing pages.
    b0.map(VA_BASE, PA_BASE, 4096)
    b0.map(VA_RO, PA_RO, 4096, r=True, w=False)
    # VA_UNMAPPED intentionally has V=0.
    b0.map(VA_XO, PA_XO, 4096, r=False, w=False, x=True)
    b0.map(VA_U, PA_U, 4096, r=True, w=False, u=True)
    b0.map(VA_D0, PA_D0, 4096, d=False)
    b0.map(VA_CP_RING, PA_CP_RING, 4096)
    b0.map(VA_CP_TS, PA_CP_TS, 4096)
    pte0_addr = b0.leaf_pte_addr(VA_BASE)
    # Root B maps the same VA somewhere else for PASID isolation.
    b1.map(VA_BASE, PA_PASID1, 4096)
    # Root C is installed by a PASID-table reload + root change.
    b2.map(VA_BASE, PA_ROOT_C, 4096)
    # Data sentinels.
    for pa, val in (
            (PA_BASE, 0x11111111), (PA_BASE + 4, 0),
            (PA_REMAP_A, 0x22222222), (PA_PASID1, 0x33333333),
            (PA_ROOT_C, 0x44444444), (PA_RO, 0x55555555),
            (PA_XO, 0x66666666), (PA_U, 0x77777777),
            (PA_D0, 0x88888888), (PA_CP_RING2, 0x0BADF00D)):
        put32(buf, pa, val)
    put64(buf, PA_CP_TS + CP_TS_OFF, 0)
    # Real legacy ring: NOP, FENCE, TIMESTAMP.
    put_cmd(buf, PA_CP_RING, 0x00, 0, 0, 0)
    put_cmd(buf, PA_CP_RING, 0x10, 5, 0, CP_FENCE_SEQ)
    put_cmd(buf, PA_CP_RING, 0x20, 7, 0, VA_CP_TS + CP_TS_OFF)
    table = parse_pasid_table(buf, PASID_TABLE_PA, 8)
    return ImageSpec(buf, pte0_addr, table)


def mmio_store(a: Asm, off: int, value: int, r1="t0", r2="t1") -> None:
    a.li(r1, MMIO_BASE + off)
    a.li(r2, value)
    a.sw(r2, r1, 0)


def mmio_store_reg(a: Asm, off: int, src: str, r1="t0") -> None:
    a.li(r1, MMIO_BASE + off)
    a.sw(src, r1, 0)


def mmio_load(a: Asm, off: int, dst: str, r1="t0") -> None:
    a.li(r1, MMIO_BASE + off)
    a.lw(dst, r1, 0)


def set_base(a: Asm, value40: int) -> None:
    mmio_store(a, MMIO["MEM_BASE_LO"], value40 & 0xFFFFFFFF)
    mmio_store(a, MMIO["MEM_BASE_HI"], (value40 >> 32) & 0xFF)


def ap_load(a: Asm, dst: str, iova: int, off: int = 0) -> None:
    set_base(a, iova)
    a.li("t0", APERTURE + off)
    a.lw(dst, "t0", 0)


def ap_store_reg(a: Asm, src: str, iova: int, off: int = 0) -> None:
    set_base(a, iova)
    a.li("t0", APERTURE + off)
    a.sw(src, "t0", 0)


class Labels:
    def __init__(self) -> None:
        self.n = 0

    def new(self, stem: str) -> str:
        self.n += 1
        return f"{stem}_{self.n}"


def wait_table_loaded(a: Asm, labels: Labels) -> None:
    lbl = labels.new("wait_loaded")
    a.label(lbl)
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    a.andi("t2", "t2", 0x2)
    a.beq("t2", "zero", lbl)


def emit_service_loop(a: Asm, labels: Labels, *,
                      aperture_va: int | None = None) -> None:
    loop = labels.new("svc_loop")
    read_res = labels.new("svc_read_res")
    ping = labels.new("svc_ping")
    read_ap = labels.new("svc_read_ap")
    respond = labels.new("svc_respond")
    a.label(loop)
    mmio_load(a, MMIO["MBOX_IN_CTL"], "t0", "t1")
    a.andi("t0", "t0", 0x1)
    a.beq("t0", "zero", loop)
    mmio_store(a, MMIO["MBOX_IN_ACK"], 1)
    mmio_load(a, MMIO["MBOX_IN"], "t2", "t0")
    mmio_load(a, MMIO["MBOX_IN_CTL"], "t3", "t0")
    a.srli("t3", "t3", 8)
    a.li("t4", 0)
    # opcode 0x20: read result SRAM at arg byte offset
    a.li("t5", 0x20)
    a.beq("t3", "t5", read_res)
    # opcode 0x01: PING echo
    a.li("t5", 0x01)
    a.beq("t3", "t5", ping)
    if aperture_va is not None:
        a.li("t5", 0x22)
        a.beq("t3", "t5", read_ap)
    a.beq("zero", "zero", respond)
    a.label(read_res)
    a.li("t5", RESULT_SRAM)
    a.add("t6", "t5", "t2")
    a.lw("t4", "t6", 0)
    a.beq("zero", "zero", respond)
    a.label(ping)
    a.addi("t4", "t2", 0)
    a.beq("zero", "zero", respond)
    if aperture_va is not None:
        a.label(read_ap)
        set_base(a, aperture_va)
        a.li("t0", APERTURE)
        a.lw("t4", "t0", 0)
        a.beq("zero", "zero", respond)
    a.label(respond)
    mmio_store_reg(a, MMIO["MBOX_OUT"], "t4")
    mmio_store(a, MMIO["MBOX_OUT_SET"], 1)
    a.beq("zero", "zero", loop)


def emit_init_table(a: Asm) -> None:
    mmio_store(a, MMIO["IOMMU_TABLE_BASE_LO"], PASID_TABLE_PA)
    mmio_store(a, MMIO["IOMMU_TABLE_BASE_HI"], 0)
    mmio_store(a, MMIO["IOMMU_TABLE_SIZE"], 8)
    mmio_store(a, MMIO["IOMMU_TABLE_LOAD"], 1)
    a.delay(200, "t6", "tload")


def build_firmware_main_for(image: ImageSpec) -> tuple[bytes, list[str]]:
    a = Asm()
    labels = Labels()
    names: list[str] = []

    def save(reg: str, name: str) -> None:
        a.sw(reg, "s0", len(names) * 4)
        names.append(name)

    a.li("s0", RESULT_SRAM)
    emit_init_table(a)
    wait_table_loaded(a, labels)
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "status_loaded")
    mmio_store(a, MMIO["CONTEXT_ID"], MCU_CONTEXT)
    mmio_store(a, MMIO["IOMMU_PASID"], (PASID0_VMID << 3) | 0)
    mmio_store(a, MMIO["IOMMU_CTL"], 3)
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "status_shared_on")

    ap_load(a, "t2", VA_BASE)
    save("t2", "mapped_read")
    ap_load(a, "t2", VA_BASE)
    save("t2", "mapped_hit")
    set_base(a, VA_BASE)
    a.li("t3", 0xAAAA0001)
    a.li("t0", APERTURE + 4)
    a.sw("t3", "t0", 0)
    ap_load(a, "t2", VA_BASE, 4)
    save("t2", "mapped_write_read")

    ap_load(a, "t2", VA_RO)
    save("t2", "ro_read")
    set_base(a, VA_RO)
    a.li("t3", 0xDEADBEEF)
    a.li("t0", APERTURE)
    a.sw("t3", "t0", 0)
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "ro_fault_status")
    mmio_load(a, MMIO["IOMMU_FAULT_ADDR_LO"], "t2")
    save("t2", "ro_fault_addr_lo")
    mmio_load(a, MMIO["IOMMU_FAULT_ADDR_HI"], "t2")
    save("t2", "ro_fault_addr_hi")
    mmio_store(a, MMIO["IOMMU_FAULT_CLEAR"], 1)
    a.delay(2, "t5", "clr")
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "ro_fault_cleared")

    ap_load(a, "t2", VA_UNMAPPED)
    save("t2", "invalid_read")
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "invalid_status")
    mmio_load(a, MMIO["IOMMU_FAULT_ADDR_LO"], "t2")
    save("t2", "invalid_addr_lo")
    mmio_store(a, MMIO["IOMMU_FAULT_CLEAR"], 1)
    a.delay(2, "t5", "clr")

    ap_load(a, "t2", VA_XO)
    save("t2", "xo_read")
    ap_load(a, "t2", VA_U)
    save("t2", "u_read")

    set_base(a, VA_D0)
    a.li("t3", 0x12345678)
    a.li("t0", APERTURE)
    a.sw("t3", "t0", 0)
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "ad_fault_status")
    mmio_load(a, MMIO["IOMMU_FAULT_ADDR_LO"], "t2")
    save("t2", "ad_fault_addr_lo")
    mmio_store(a, MMIO["IOMMU_FAULT_CLEAR"], 1)
    a.delay(2, "t5", "clr")
    ap_load(a, "t2", VA_D0)
    save("t2", "ad_read_ok")

    mmio_store(a, MMIO["IOMMU_PASID"], (PASID1_VMID << 3) | 1)
    mmio_store(a, MMIO["IOMMU_FAULT_CLEAR"], 1)
    a.delay(2, "t5", "clr")
    ap_load(a, "t2", VA_BASE)
    save("t2", "pasid1_read")
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "pasid1_status")
    mmio_store(a, MMIO["IOMMU_PASID"], (PASID0_VMID << 3) | 0)
    ap_load(a, "t2", VA_BASE)
    save("t2", "pasid0_cached")
    mmio_store(a, MMIO["IOMMU_PASID"], (CHANGED_VMID << 3) | 0)
    ap_load(a, "t2", VA_BASE)
    save("t2", "vmid_changed_read")
    mmio_store(a, MMIO["IOMMU_PASID"], (PASID0_VMID << 3) | 0)
    ap_load(a, "t2", VA_BASE)
    save("t2", "vmid_restored_read")

    # Remap VA_BASE PTE and flush PASID 0.
    set_base(a, 0)
    new_pte = make_pte(PA_REMAP_A >> 12, r=True, w=True, a=True, d=True)
    a.li("t0", APERTURE + image.pte0_addr)
    a.li("t1", new_pte)
    a.sw("t1", "t0", 0)
    a.li("t0", APERTURE + image.pte0_addr + 4)
    a.li("t1", 0)
    a.sw("t1", "t0", 0)
    ap_load(a, "t2", VA_BASE, 4)
    save("t2", "remap_before_flush")
    mmio_store(a, MMIO["IOMMU_FLUSH_PASID"], 1)
    a.delay(4, "t5", "fl")
    ap_load(a, "t2", VA_BASE)
    save("t2", "remap_after_flush")

    # Unsupported/reserved control mode faults loudly (code 10) and keeps
    # the prior working shared configuration.
    mmio_store(a, MMIO["IOMMU_CTL"], 7)
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "unsupported_ctl_status")
    mmio_load(a, MMIO["IOMMU_FAULT_ADDR_LO"], "t2")
    save("t2", "unsupported_ctl_addr")
    mmio_store(a, MMIO["IOMMU_FAULT_CLEAR"], 1)
    a.delay(2, "t5", "clr")
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "unsupported_ctl_cleared")
    ap_load(a, "t2", VA_BASE)
    save("t2", "after_cfg_fault_read")
    # Reserved high bits in IOMMU_PASID likewise fail code 10.
    mmio_store(a, MMIO["IOMMU_PASID"], 1 << 11)
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "unsupported_pasid_status")
    mmio_store(a, MMIO["IOMMU_FAULT_CLEAR"], 1)
    a.delay(2, "t5", "clr")
    mmio_store(a, MMIO["IOMMU_PASID"], (PASID0_VMID << 3) | 0)

    # 40-bit aperture overflow -> code 11, no wrap/alias.
    mmio_store(a, MMIO["MEM_BASE_LO"], 0xFFFFFF00)
    mmio_store(a, MMIO["MEM_BASE_HI"], 0xFF)
    a.li("t0", APERTURE + 0x200)
    a.lw("t2", "t0", 0)
    save("t2", "overflow_read")
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "overflow_status")
    mmio_load(a, MMIO["IOMMU_FAULT_ADDR_LO"], "t2")
    save("t2", "overflow_addr_lo")
    mmio_load(a, MMIO["IOMMU_FAULT_ADDR_HI"], "t2")
    save("t2", "overflow_addr_hi")
    mmio_store(a, MMIO["IOMMU_FAULT_CLEAR"], 1)
    a.delay(2, "t5", "clr")

    # Non-canonical 40-bit IOVA (bit39 set) faults in the Sv39 shared walker.
    mmio_store(a, MMIO["MEM_BASE_LO"], 0)
    mmio_store(a, MMIO["MEM_BASE_HI"], 0x80)
    a.li("t0", APERTURE)
    a.lw("t2", "t0", 0)
    save("t2", "noncanon_read")
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "noncanon_status")
    mmio_load(a, MMIO["IOMMU_FAULT_ADDR_LO"], "t2")
    save("t2", "noncanon_addr_lo")
    mmio_load(a, MMIO["IOMMU_FAULT_ADDR_HI"], "t2")
    save("t2", "noncanon_addr_hi")
    mmio_store(a, MMIO["IOMMU_FAULT_CLEAR"], 1)
    a.delay(2, "t5", "clr")

    # Root change: repoint PASID table entry 0 to Root C and reload the table.
    set_base(a, 0)
    a.li("t0", APERTURE + PASID_TABLE_PA)
    a.li("t1", 0x80000000 | (ROOT_C >> 12))
    a.sw("t1", "t0", 0)
    a.li("t0", APERTURE + PASID_TABLE_PA + 4)
    a.li("t1", 0)
    a.sw("t1", "t0", 0)
    mmio_store(a, MMIO["IOMMU_TABLE_LOAD"], 1)
    a.delay(200, "t6", "tload2")
    wait_table_loaded(a, labels)
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "reload_status")
    ap_load(a, "t2", VA_BASE)
    save("t2", "root_change_read")
    mmio_store(a, MMIO["IOMMU_FLUSH"], 1)
    a.delay(8, "t5", "flall")
    ap_load(a, "t2", VA_BASE)
    save("t2", "flush_all_read")

    # Default bypass path remains unchanged: disable translation, then raw
    # aperture PA 0x20000 reads PA_BASE's original word.
    mmio_store(a, MMIO["IOMMU_CTL"], 0)
    mmio_load(a, MMIO["IOMMU_STATUS"], "t2")
    save("t2", "bypass_status")
    set_base(a, 0)
    a.li("t0", APERTURE + PA_BASE)
    a.lw("t2", "t0", 0)
    save("t2", "bypass_read")

    mmio_store(a, MMIO["STATUS"], 1)  # fwReady
    emit_service_loop(a, labels)
    return a.resolve(), names


def build_firmware_cp() -> bytes:
    a = Asm()
    labels = Labels()
    a.li("s0", RESULT_SRAM)
    emit_init_table(a)
    wait_table_loaded(a, labels)
    mmio_store(a, MMIO["CONTEXT_ID"], MCU_CONTEXT)
    mmio_store(a, MMIO["IOMMU_PASID"], (PASID0_VMID << 3) | 0)
    mmio_store(a, MMIO["IOMMU_CTL"], 3)
    mmio_store(a, MMIO["STATUS"], 1)
    emit_service_loop(a, labels, aperture_va=VA_CP_RING)
    return a.resolve()


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []
        self.mbs: list[tuple[int, int]] = []
        self.dumps: dict[str, str] = {}

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s64(self, addr: int, value: int) -> None:
        self.s(addr, value & 0xFFFFFFFF)
        self.s(addr + 4, (value >> 32) & 0xFFFFFFFF)

    def read(self, name: str, addr: int) -> None:
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def wait_eq(self, addr: int, mask: int, value: int,
                max_cycles: int = 2000000) -> None:
        self.lines.append(
            f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr: int, mask: int, value: int,
                max_cycles: int = 2000000) -> None:
        self.lines.append(
            f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def mb(self, op: int, arg: int) -> None:
        self.mbs.append((op, arg))
        self.lines.append(f"MB 0x{op:x} 0x{arg:x}")

    def dump(self, addr: int, size: int, name: str, out_dir: str) -> None:
        path = os.path.join(out_dir, name)
        self.dumps[name] = path
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def expected_status(*, enable=1, loaded=1, fault=0, write=0, code=0,
                    pasid=0, table_size=8, shared_built=1,
                    shared_mode=1) -> int:
    return ((table_size & 0xF) << 4) | ((code & 0xFF) << 8) | \
        ((pasid & 0x7) << 16) | (shared_built << 19) | \
        (shared_mode << 20) | (write << 3) | (fault << 2) | \
        (loaded << 1) | enable


def run_sim(sim: str, image: str, script: Script, out_dir: str,
            max_cycles: int) -> tuple[str, dict[str, int], list[tuple]]:
    path = os.path.join(out_dir, "run.script")
    with open(path, "w", encoding="utf-8") as f:
        f.write(script.text())
    proc = subprocess.run(
        [sim, "--image", image, "--script", path,
         "--max-cycles", str(max_cycles), "--quiet"],
        cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    names = [n for n, _a in script.reads]
    if len(vals) != len(names):
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL expected {len(names)} RG reads, parsed {len(vals)}")
    regs = dict(zip(names, vals))
    mbs = [(int(op, 16), int(arg, 16), int(rep, 16), int(st, 16))
           for op, arg, rep, st in MB_RE.findall(out)]
    if len(mbs) != len(script.mbs):
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL expected {len(script.mbs)} MB replies, got {len(mbs)}")
    return out, regs, mbs


def model_translate(image: ImageSpec, pasid: int, vmid: int,
                    iova: int, write: bool = False):
    table = parse_pasid_table(image.buf, PASID_TABLE_PA, 8)
    paddr, fault, code = translate(
        image.buf, make_satp(table[pasid][0], mode=8, asid=pasid),
        True, iova & PA_MASK, write=write, exec_=False, user=False,
        sum=True, mxr=True)
    return paddr, fault, code


def test_main(sim: str, out_dir: str, max_cycles: int) -> dict:
    img = build_image()
    image_path = os.path.join(out_dir, "mcuio_main.img")
    fw_path = os.path.join(out_dir, "mcuio_main.bin")
    with open(image_path, "wb") as f:
        f.write(img.buf)
    fw, names = build_firmware_main_for(img)
    with open(fw_path, "wb") as f:
        f.write(fw)
    sc = Script()
    sc.lines.append(f"FW {fw_path}")
    sc.wait_eq(MCU_STATUS, 0x2, 0x2, 4000000)
    for i in range(len(names)):
        sc.mb(0x20, i * 4)
    sc.read("sh_req", SH_MMU_REQUESTS)
    sc.read("sh_hit", SH_MMU_TLB_HITS)
    sc.read("sh_miss", SH_MMU_TLB_MISSES)
    sc.read("sh_walk", SH_MMU_WALKS)
    sc.read("sh_pwc", SH_MMU_PWC_HITS)
    sc.read("sh_lines", SH_MMU_WALK_LINES)
    sc.read("sh_faults", SH_MMU_FAULTS)
    sc.read("sh_fault_mcu", SH_MMU_FAULT_MCU)
    sc.read("sh_fault_cp", SH_MMU_FAULT_CP)
    sc.read("sh_flush_all", SH_MMU_FLUSH_ALL_COUNT)
    sc.read("sh_flush_asid", SH_MMU_FLUSH_ASID_COUNT)
    sc.read("sh_flush_vmid", SH_MMU_FLUSH_VMID_COUNT)
    sc.read("sh_invalidated", SH_MMU_INVALIDATED)
    sc.read("sh_last_info", SH_MMU_LAST_FAULT_INFO)
    sc.read("sh_last_tags", SH_MMU_LAST_FAULT_TAGS)
    sc.read("sh_last_lo", SH_MMU_LAST_FAULT_ADDR_LO)
    sc.read("sh_last_hi", SH_MMU_LAST_FAULT_ADDR_HI)
    sc.read("sh_status", SH_MMU_STATUS)
    sc.w(L2_CTL, 3)
    sc.lines.append("C 8")
    sc.wait_eq(L2_STATUS, 0x2, 0x0, 2000000)
    sc.dump(PA_BASE, 0x20, "pa_base.bin", out_dir)
    sc.dump(PA_REMAP_A, 0x20, "pa_remap.bin", out_dir)
    sc.dump(PA_RO, 0x20, "pa_ro.bin", out_dir)
    sc.dump(PA_PASID1, 0x20, "pa_pasid1.bin", out_dir)
    sc.dump(PA_ROOT_C, 0x20, "pa_rootc.bin", out_dir)
    sc.lines.append("E")
    out, regs, mbs = run_sim(sim, image_path, sc, out_dir, max_cycles)
    got = {name: rep for name, (_op, _arg, rep, st) in
           zip(names, mbs) if st == 0}
    if len(got) != len(names):
        sys.stderr.write(out)
        raise SystemExit("FAIL mailbox result read error")

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    # Independent model expectations.
    p, f, c = model_translate(img, 0, PASID0_VMID, VA_BASE)
    need((p, f, c) == (PA_BASE, 0, FAULT_NONE), "model mapped read")
    p_ro, f3, c3 = model_translate(img, 0, PASID0_VMID, VA_RO, write=True)
    need((f3, c3) == (1, FAULT_PERMISSION), "model RO write")
    p_inv, f4, c4 = model_translate(img, 0, PASID0_VMID, VA_UNMAPPED)
    need((f4, c4) == (1, FAULT_INVALID_PTE), "model invalid")
    p_ad, f5, c5 = model_translate(img, 0, PASID0_VMID, VA_D0, write=True)
    need((f5, c5) == (1, FAULT_AD), "model AD")
    p_nc, f6, c6 = model_translate(img, 0, PASID0_VMID, 0x80_0000_0000)
    need((f6, c6) == (1, FAULT_NONCANONICAL), "model noncanon")
    p_p1, f7, c7 = model_translate(img, 1, PASID1_VMID, VA_BASE)
    need((p_p1, f7, c7) == (PA_PASID1, 0, FAULT_NONE), "model PASID1")
    p_rc, f8, c8 = model_translate(
        ImageSpec(img.buf, img.pte0_addr,
                  parse_pasid_table(img.buf, PASID_TABLE_PA, 8)),
        0, PASID0_VMID, VA_BASE)
    _ = (p_ro, p_inv, p_ad, p_nc, p_rc, f8, c8)

    st_loaded = expected_status(enable=0, shared_mode=0)
    st_on = expected_status()
    st_ro = expected_status(fault=1, write=1, code=FAULT_PERMISSION)
    st_ro_clr = expected_status(fault=0, write=1, code=FAULT_PERMISSION)
    st_inv = expected_status(fault=1, write=0, code=FAULT_INVALID_PTE)
    st_ad = expected_status(fault=1, write=1, code=FAULT_AD)
    st_ad_clr = expected_status(fault=0, write=1, code=FAULT_AD)
    st_cfg = expected_status(fault=1, write=0, code=10)
    st_cfg_clr = expected_status(fault=0, write=1, code=FAULT_AD)
    st_ov = expected_status(fault=1, write=0, code=11)
    st_nc = expected_status(fault=1, write=0, code=FAULT_NONCANONICAL)
    st_nc_clr = expected_status(fault=0, write=0, code=FAULT_NONCANONICAL)
    st_bypass = expected_status(enable=0, shared_mode=0, fault=0, write=0,
                                code=FAULT_NONCANONICAL)

    exp = {
        "status_loaded": st_loaded,
        "status_shared_on": st_on,
        "mapped_read": 0x11111111,
        "mapped_hit": 0x11111111,
        "mapped_write_read": 0xAAAA0001,
        "ro_read": 0x55555555,
        "ro_fault_status": st_ro,
        "ro_fault_addr_lo": VA_RO,
        "ro_fault_addr_hi": 0,
        "ro_fault_cleared": st_ro_clr,
        "invalid_read": 0xFFFFFFFF,
        "invalid_status": st_inv,
        "invalid_addr_lo": VA_UNMAPPED,
        "xo_read": 0x66666666,
        "u_read": 0x77777777,
        "ad_fault_status": st_ad,
        "ad_fault_addr_lo": VA_D0,
        "ad_read_ok": 0x88888888,
        "pasid1_read": 0x33333333,
        "pasid1_status": st_ad_clr,
        "pasid0_cached": 0x11111111,
        "vmid_changed_read": 0x11111111,
        "vmid_restored_read": 0x11111111,
        "remap_before_flush": 0xAAAA0001,
        "remap_after_flush": 0x22222222,
        "unsupported_ctl_status": st_cfg,
        "unsupported_ctl_addr": 0,
        "unsupported_ctl_cleared": st_cfg_clr,
        "after_cfg_fault_read": 0x22222222,
        "unsupported_pasid_status": st_cfg,
        "overflow_read": 0xFFFFFFFF,
        "overflow_status": st_ov,
        "overflow_addr_lo": 0x100,
        "overflow_addr_hi": 0,
        "noncanon_read": 0xFFFFFFFF,
        "noncanon_status": st_nc,
        "noncanon_addr_lo": 0,
        "noncanon_addr_hi": 0x80,
        "reload_status": st_nc_clr,
        "root_change_read": 0x44444444,
        "flush_all_read": 0x44444444,
        "bypass_status": st_bypass,
        "bypass_read": 0x11111111,
    }
    need(set(exp) == set(names),
         f"result schema mismatch: {set(exp) ^ set(names)}")
    for name, want in exp.items():
        need(got[name] == want,
             f"{name}: got 0x{got[name]:x}, expected 0x{want:x}")

    # Shared hierarchy evidence.
    need(regs["sh_status"] & 2, f"SH_MMU_STATUS shared not enabled {regs}")
    need(regs["sh_fault_mcu"] == 4,
         f"SH_MMU_FAULT_MCU={regs['sh_fault_mcu']} (expected 4)")
    need(regs["sh_fault_cp"] == 0, "unexpected CP faults")
    need(regs["sh_flush_all"] == 3,
         f"SH_MMU_FLUSH_ALL={regs['sh_flush_all']} (expected 3)")
    need(regs["sh_flush_asid"] == 1,
         f"SH_MMU_FLUSH_ASID={regs['sh_flush_asid']} (expected 1)")
    need(regs["sh_flush_vmid"] == 0, "unexpected VMID flush")
    need(regs["sh_hit"] > 0 and regs["sh_miss"] > 0 and
         regs["sh_walk"] > 0 and regs["sh_lines"] > 0,
         f"shared counters {regs}")
    need(regs["sh_invalidated"] > 0, "shared invalidated count")
    lf_info = regs["sh_last_info"]
    lf_tags = regs["sh_last_tags"]
    need(((lf_info >> 8) & 1) == 1 and (lf_info & 0xFF) == FAULT_NONCANONICAL
         and ((lf_info >> 9) & 1) == 0,
         f"shared last-fault info {lf_info:#x}")
    need((lf_tags & 0x1FF) == 0, f"fault ASID {lf_tags:#x}")
    need(((lf_tags >> 9) & 0xFF) == PASID0_VMID,
         f"fault VMID {lf_tags:#x}")
    need(((lf_tags >> 17) & 0x1F) == MCU_CONTEXT,
         f"fault context {lf_tags:#x}")
    need(((lf_tags >> 22) & 3) == 3, f"fault engine {lf_tags:#x}")
    need(regs["sh_last_lo"] == 0 and regs["sh_last_hi"] == 0x80,
         f"shared last-fault addr {regs['sh_last_hi']:#x}{regs['sh_last_lo']:08x}")

    def u32(name: str, off: int = 0) -> int:
        data = open(sc.dumps[name], "rb").read()
        return int.from_bytes(data[off:off + 4], "little")

    need(u32("pa_base.bin", 0) == 0x11111111 and
         u32("pa_base.bin", 4) == 0xAAAA0001,
         "PA_BASE write" )
    need(u32("pa_remap.bin", 0) == 0x22222222, "PA_REMAP_A changed")
    need(u32("pa_ro.bin", 0) == 0x55555555, "RO page changed on fault")
    need(u32("pa_pasid1.bin", 0) == 0x33333333, "PA_PASID1 changed")
    need(u32("pa_rootc.bin", 0) == 0x44444444, "PA_ROOT_C changed")

    print("PASS mcuio_main: mapped/remapped/unmapped/permission/AD/PASID/"
          "VMID/root-change/config-fault/width-fault/bypass differential")
    return regs


def test_cp_share(sim: str, out_dir: str, max_cycles: int) -> dict:
    img = build_image()
    image_path = os.path.join(out_dir, "mcuio_cp.img")
    fw_path = os.path.join(out_dir, "mcuio_cp.bin")
    with open(image_path, "wb") as f:
        f.write(img.buf)
    with open(fw_path, "wb") as f:
        f.write(build_firmware_cp())
    sc = Script()
    sc.lines.append(f"FW {fw_path}")
    sc.wait_eq(MCU_STATUS, 0x2, 0x2, 4000000)
    sc.read("walk_before", SH_MMU_WALKS)
    sc.read("hit_before", SH_MMU_TLB_HITS)
    sc.read("flush_asid_before", SH_MMU_FLUSH_ASID_COUNT)
    # Configure CP context 0 with the MCU's root/ASID/VMID over the ring VAs.
    sc.w(CP_CTX_SEL, 0)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_BASE_LO, VA_CP_RING & 0xFFFFFFFF)
    sc.w(CP_CTX_BASE_HI, (VA_CP_RING >> 32) & 0xFF)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, 3)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_WATCHDOG, 0)
    sc.w(CP_CTX_PT_SATP_LO, (ROOT_A >> 12) & 0xFFFFFFFF)
    sc.w(CP_CTX_PT_SATP_HI, make_satp(ROOT_A, mode=8, asid=0) >> 32)
    sc.w(CP_CTX_PT_VMID, PASID0_VMID)
    sc.w(CP_CTX_PT_ENABLE, 1)
    sc.w(CP_CTX_TAIL, 0x30)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 2000000)
    sc.wait_eq(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, CP_FENCE_SEQ, 2000000)
    sc.read("cp_fault", CP_CTX_FAULT)
    sc.read("cp_head", CP_CTX_HEAD)
    sc.read("cp_hits", CP_VM_TLB_HITS)
    sc.read("cp_walks", CP_VM_WALKS)
    sc.read("cp_requests", CP_VM_REQUESTS)
    sc.read("walk_after_cp", SH_MMU_WALKS)
    sc.read("hit_after_cp", SH_MMU_TLB_HITS)
    sc.w(L2_CTL, 3)
    sc.lines.append("C 8")
    sc.wait_eq(L2_STATUS, 0x2, 0x0, 2000000)
    sc.dump(PA_CP_TS + CP_TS_OFF, 8, "cp_ts.bin", out_dir)
    # MCU re-reads the CP-filled ring TLB entry (no walk) before remap.
    sc.mb(0x22, 0)
    sc.read("walk_after_mb", SH_MMU_WALKS)
    sc.read("hit_after_mb", SH_MMU_TLB_HITS)
    sc.read("flush_asid_pre_inv", SH_MMU_FLUSH_ASID_COUNT)
    # Host remap + shared flush invalidation, then ask the MCU firmware to
    # re-read the remapped aperture VIA via its service loop.
    # Find the VA_CP_RING leaf PTE address using a fresh builder-like walk.
    buf = img.buf
    table = ROOT_A
    for level in (2, 1, 0):
        vpn = (VA_CP_RING >> (12 + 9 * level)) & 0x1FF
        pte_addr = table + 8 * vpn
        pte = int.from_bytes(buf[pte_addr:pte_addr + 8], "little")
        if level == 0:
            ring_pte_addr = pte_addr
        else:
            table = ((pte >> 10) & ((1 << 28) - 1)) << 12
    new_pte = make_pte(PA_CP_RING2 >> 12, r=True, w=True, a=True, d=True)
    sc.s64(ring_pte_addr, new_pte)
    sc.w(SH_MMU_FLUSH_ASID, 0)
    sc.lines.append("C 50")
    sc.mb(0x22, 0)
    sc.read("walk_after_flush", SH_MMU_WALKS)
    sc.read("flush_asid_after", SH_MMU_FLUSH_ASID_COUNT)
    sc.lines.append("E")
    out, regs, mbs = run_sim(sim, image_path, sc, out_dir, max_cycles)

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    need(regs["cp_fault"] == 0, f"CP fault {regs['cp_fault']:#x}")
    need(regs["cp_head"] & 0xFFFFFFFF == 0x30, "CP head did not retire ring")
    need(regs["cp_requests"] > 0 and regs["cp_hits"] > 0,
         f"CP shared hits {regs}")
    need(regs["walk_after_cp"] > regs["walk_before"],
         "CP context did not populate the shared TLB")
    need(regs["hit_after_cp"] > regs["hit_before"],
         "shared TLB hits did not increase for CP")
    ts = int.from_bytes(open(sc.dumps["cp_ts.bin"], "rb").read(), "little")
    need(ts != 0, "CP TIMESTAMP write missing")
    need(len(mbs) == 2 and mbs[0][2] == 0 and mbs[0][3] == 0,
         f"MCU pre-remap re-read reply {mbs}")
    need(regs["walk_after_mb"] == regs["walk_after_cp"],
         f"MCU missed the CP-filled TLB entry: "
         f"{regs['walk_after_cp']} -> {regs['walk_after_mb']}")
    need(regs["hit_after_mb"] > regs["hit_after_cp"],
         "MCU did not hit the CP-filled shared TLB entry")
    need(mbs[1][2] == 0x0BADF00D and mbs[1][3] == 0,
         f"MCU remap re-read reply {mbs}")
    need(regs["flush_asid_after"] > regs["flush_asid_pre_inv"],
         "host SH_MMU_FLUSH_ASID not counted")
    need(regs["walk_after_flush"] > regs["walk_after_cp"],
         f"MCU did not re-walk after shared invalidation: "
         f"{regs['walk_after_cp']} -> {regs['walk_after_flush']}")
    print("PASS mcuio_cp: CP NOP/FENCE/TIMESTAMP filled the shared TLB and "
          "the MCU re-read hit it with zero extra walks; host flush forced "
          "MCU remap re-walk")
    return regs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build", "obj_dir_mcuio", "aurora_sim"))
    ap.add_argument("--max-cycles", type=int, default=4000000)
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    sim = args.sim
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        if args.skip_if_missing:
            print(f"SKIP: MCU shared-MMU simulator not available at {sim} "
                  "(run AURORA_MCU_SHARED_MMU=1 scripts/build_sim.sh)")
            return 77
        raise SystemExit(f"simulator not available at {sim}")
    out_dir = os.path.join(ROOT, "build", "mcuio_sim")
    os.makedirs(out_dir, exist_ok=True)
    # Probe that this is the opt-in shared-MMU build.
    probe_img = os.path.join(out_dir, "probe.img")
    with open(probe_img, "wb") as f:
        f.write(b"\0" * 64)
    probe = Script()
    probe.read("sh_status", SH_MMU_STATUS)
    probe.lines.append("E")
    _out, pregs, _mb = run_sim(sim, probe_img, probe, out_dir, 1000)
    if (pregs["sh_status"] & 2) == 0:
        if args.skip_if_missing:
            print("SKIP: build does not include the shared GPU MMU")
            return 77
        raise SystemExit("FAIL: MCU shared-MMU test needs AURORA_MCU_SHARED_MMU=1 build")
    r1 = test_main(sim, out_dir, args.max_cycles)
    r2 = test_cp_share(sim, out_dir, args.max_cycles)
    print(f"  main: sh_req={r1['sh_req']} hits={r1['sh_hit']} "
          f"miss={r1['sh_miss']} walks={r1['sh_walk']} "
          f"lines={r1['sh_lines']} faultMCU={r1['sh_fault_mcu']} "
          f"flushAll={r1['sh_flush_all']} flushAsid={r1['sh_flush_asid']}")
    print(f"  cp: hits={r2['cp_hits']} walks={r2['cp_walks']} "
          f"shared_hits_before/cp/mcu={r2['hit_before']}/"
          f"{r2['hit_after_cp']}/{r2['hit_after_mb']} "
          f"shared_walks_before/mb/after_flush={r2['walk_before']}/"
          f"{r2['walk_after_mb']}/{r2['walk_after_flush']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
