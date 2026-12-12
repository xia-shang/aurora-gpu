"""Page-table layout built by the SoC ``SOC_MMU`` firmware.

The RV32I firmware in ``sw/soc/main.c`` builds three 4 KiB Sv39 tables at fixed
physical addresses and points ``satp`` at them:

* ``root[0]``: a 1 GiB leaf mapping VA ``[0, 1 GiB)`` identity to PA
  ``[0, 1 GiB)`` (covers firmware, GPU code, buffers and the tables themselves);
* ``root[1]``: pointer to a level-1 table for VA ``[1 GiB, 2 GiB)``;
* ``l1[0]``: pointer to a level-0 table for VA ``[1 GiB, 1 GiB + 2 MiB)``;
* ``l0[0]``: 4 KiB leaf ``VA 0x4000_0000 -> PA 0x0001_0000`` (vecadd A, read);
* ``l0[1]``: 4 KiB leaf ``VA 0x4000_1000 -> PA 0x0001_1000`` (vecadd C, write);
* ``l0[3]``: 4 KiB leaf ``VA 0x4000_3000 -> PA 0x0004_0000`` (remapped
  instruction-fetch window for the G4.4b I-fetch tests);
* ``l0[4]``: 4 KiB leaf ``VA 0x4000_4000 -> PA 0x0001_5000`` (G4.4c two-warp A);
* ``l0[5]``: 4 KiB leaf ``VA 0x4000_5000 -> PA 0x0001_6000`` (G4.4c two-warp C).

This test parses the firmware's address ``#define``s (so it fails if the
firmware and the testbench constants drift), rebuilds the exact table image,
and checks every interesting translation against the independent reference
model in ``tests/test_mmu_model.py``. It does not run the RTL; the Verilator
SoC testbench (``tests/soc/run_soc.sh --mmu``) checks the same PTE words in
simulated SRAM.
"""

from __future__ import annotations

import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from test_mmu_model import (  # noqa: E402
    FAULT_INVALID_PTE,
    FAULT_NONE,
    PAGE_SHIFT,
    PA_MASK,
    make_satp,
    read_pte,
    translate,
    write_pte,
)

MAIN_C = os.path.join(ROOT, "sw", "soc", "main.c")

PTE_V = 0x001
PTE_R = 0x002
PTE_W = 0x004
PTE_X = 0x008
PTE_A = 0x040
PTE_D = 0x080
PTE_RW = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
PTE_RX = PTE_V | PTE_R | PTE_X | PTE_A | PTE_D


def firmware_defines(path: str) -> dict[str, int]:
    """Extract the integer ``#define``s used to place the firmware page tables."""
    wanted = {"MMU_ROOT", "MMU_L1", "MMU_L0", "GPU_A", "GPU_C",
              "GPU_CODE_VA", "GPU_KERNEL_CODE",
              "MMU_ROOT_B", "MMU_L1_B", "MMU_L0_B", "GPU_A2", "GPU_C2",
              "GPU_A2W", "GPU_C2W", "GPU_VA_A2W", "GPU_VA_C2W"}
    found: dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"#define\s+(\w+)\s+(0x[0-9a-fA-F]+|\d+)u?\s*$", line)
            if m and m.group(1) in wanted:
                found[m.group(1)] = int(m.group(2), 0)
    missing = wanted - set(found)
    if missing:
        raise AssertionError(f"{path}: missing #defines {sorted(missing)}")
    return found


class SocMmuPageTableLayoutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.defs = firmware_defines(MAIN_C)
        self.root = self.defs["MMU_ROOT"]
        self.l1 = self.defs["MMU_L1"]
        self.l0 = self.defs["MMU_L0"]
        self.gpu_a = self.defs["GPU_A"]
        self.gpu_c = self.defs["GPU_C"]
        self.gpu_code_va = self.defs["GPU_CODE_VA"]
        self.gpu_kernel_code = self.defs["GPU_KERNEL_CODE"]
        self.root_b = self.defs["MMU_ROOT_B"]
        self.l1_b = self.defs["MMU_L1_B"]
        self.l0_b = self.defs["MMU_L0_B"]
        self.gpu_a2 = self.defs["GPU_A2"]
        self.gpu_c2 = self.defs["GPU_C2"]
        self.gpu_a2w = self.defs["GPU_A2W"]
        self.gpu_c2w = self.defs["GPU_C2W"]
        self.gpu_va_a2w = self.defs["GPU_VA_A2W"]
        self.gpu_va_c2w = self.defs["GPU_VA_C2W"]
        # 4 MiB SoC SRAM (SoCParams.memBytes); enough for the tables and the
        # GPU code/data windows used by the firmware.
        self.mem = bytearray(4 * 1024 * 1024)
        self.build_tables()
        self.satp = make_satp(self.root)

    # -- the same layout sw/soc/main.c writes ------------------------------
    def build_tables(self) -> None:
        for pa in (self.root, self.l1, self.l0):
            self.mem[pa:pa + 4096] = b"\x00" * 4096
        write_pte(self.mem, self.root + 0 * 8, (0 << 10) | (PTE_RW | PTE_X))
        write_pte(self.mem, self.root + 1 * 8,
                  ((self.l1 >> PAGE_SHIFT) << 10) | PTE_V)
        write_pte(self.mem, self.l1 + 0 * 8,
                  ((self.l0 >> PAGE_SHIFT) << 10) | PTE_V)
        write_pte(self.mem, self.l0 + 0 * 8,
                  ((self.gpu_a >> PAGE_SHIFT) << 10) | PTE_RW)
        write_pte(self.mem, self.l0 + 1 * 8,
                  ((self.gpu_c >> PAGE_SHIFT) << 10) | PTE_RW)
        # l0[3]: remapped instruction-fetch window VA 0x4000_3000 -> code PA.
        write_pte(self.mem, self.l0 + 3 * 8,
                  ((self.gpu_kernel_code >> PAGE_SHIFT) << 10) | PTE_RX)
        # l0[4]/l0[5]: G4.4c two-warp A/C pages.
        write_pte(self.mem, self.l0 + 4 * 8,
                  ((self.gpu_a2w >> PAGE_SHIFT) << 10) | PTE_RW)
        write_pte(self.mem, self.l0 + 5 * 8,
                  ((self.gpu_c2w >> PAGE_SHIFT) << 10) | PTE_RW)
        # Context B (MMU v2 ASID test): same identity leaf, different A/C pages.
        for pa in (self.root_b, self.l1_b, self.l0_b):
            self.mem[pa:pa + 4096] = b"\x00" * 4096
        write_pte(self.mem, self.root_b + 0 * 8, (0 << 10) | (PTE_RW | PTE_X))
        write_pte(self.mem, self.root_b + 1 * 8,
                  ((self.l1_b >> PAGE_SHIFT) << 10) | PTE_V)
        write_pte(self.mem, self.l1_b + 0 * 8,
                  ((self.l0_b >> PAGE_SHIFT) << 10) | PTE_V)
        write_pte(self.mem, self.l0_b + 0 * 8,
                  ((self.gpu_a2 >> PAGE_SHIFT) << 10) | PTE_RW)
        write_pte(self.mem, self.l0_b + 1 * 8,
                  ((self.gpu_c2 >> PAGE_SHIFT) << 10) | PTE_RW)

    def check(self, vaddr: int, paddr=None, fault=0, code=FAULT_NONE,
              write: bool = False) -> None:
        got = translate(self.mem, self.satp, True, vaddr, write=write)
        if fault:
            self.assertEqual(got[1], 1, f"VA 0x{vaddr:x}: expected a fault, got {got}")
            self.assertEqual(got[2], code, f"VA 0x{vaddr:x}: fault code {got}")
        else:
            self.assertEqual(got, (paddr, 0, FAULT_NONE),
                             f"VA 0x{vaddr:x} -> {paddr:#x}")

    # -- PTE words (also checked by tests/soc/soc_tb.cpp in simulation) ----
    def test_pte_words(self) -> None:
        self.assertEqual(read_pte(self.mem, self.root + 0), 0x000000CF)
        self.assertEqual(read_pte(self.mem, self.root + 8),
                         ((self.l1 >> PAGE_SHIFT) << 10) | PTE_V)
        self.assertEqual(read_pte(self.mem, self.l1),
                         ((self.l0 >> PAGE_SHIFT) << 10) | PTE_V)
        self.assertEqual(read_pte(self.mem, self.l0 + 0),
                         ((self.gpu_a >> PAGE_SHIFT) << 10) | PTE_RW)
        self.assertEqual(read_pte(self.mem, self.l0 + 8),
                         ((self.gpu_c >> PAGE_SHIFT) << 10) | PTE_RW)
        self.assertEqual(read_pte(self.mem, self.l0 + 3 * 8),
                         ((self.gpu_kernel_code >> PAGE_SHIFT) << 10) | PTE_RX)
        self.assertEqual(read_pte(self.mem, self.l0 + 4 * 8),
                         ((self.gpu_a2w >> PAGE_SHIFT) << 10) | PTE_RW)
        self.assertEqual(read_pte(self.mem, self.l0 + 5 * 8),
                         ((self.gpu_c2w >> PAGE_SHIFT) << 10) | PTE_RW)

    def test_reserved_pte_bits_zero(self) -> None:
        # The RTL faults when PTE[53:38] != 0 (PA outside the 40-bit space).
        for addr in (self.root, self.root + 8, self.l1, self.l0, self.l0 + 8,
                     self.l0 + 3 * 8, self.l0 + 4 * 8, self.l0 + 5 * 8):
            self.assertEqual((read_pte(self.mem, addr) >> 38) & 0xFFFF, 0)

    # -- identity 1 GiB leaf ----------------------------------------------
    def test_identity_region(self) -> None:
        # Firmware image, status word, GPU buffers/code, and the tables.
        for va in (0x0, 0x3000, 0x400, 0x10000, 0x10080, 0x11000, 0x1107C,
                   0x40000, 0x50000, 0x51000, 0x52000, 0x3FFFFF):
            self.check(va, va)

    # -- the two remapped 4 KiB vecadd pages -------------------------------
    def test_remapped_a_page(self) -> None:
        self.check(0x40000000, 0x10000)
        self.check(0x40000004, 0x10004)
        self.check(0x4000007C, 0x1007C)
        self.check(0x40000FFC, 0x10FFC)

    def test_remapped_c_page(self) -> None:
        self.check(0x40001000, 0x11000, write=True)
        self.check(0x40001004, 0x11004, write=True)
        self.check(0x40001FFC, 0x11FFC, write=True)

    def test_remapped_code_page(self) -> None:
        # G4.4b fetch window: the same physical code page is reachable through
        # a second VA, and the leaf is executable (X=1).
        self.check(self.gpu_code_va, self.gpu_kernel_code)
        self.check(self.gpu_code_va + 0x7C, self.gpu_kernel_code + 0x7C)
        got = translate(self.mem, self.satp, True, self.gpu_code_va,
                        exec_=True)
        self.assertEqual(got, (self.gpu_kernel_code, 0, FAULT_NONE))

    def test_remapped_pages_readable(self) -> None:
        # A is read by the kernel; C is only written, but both pages are R/W.
        self.check(0x40000000, 0x10000, write=False)
        self.check(0x40001000, 0x11000, write=False)

    def test_two_warp_pages(self) -> None:
        # G4.4c: the block=64 stage reaches A/C through their own leaves while
        # tid.x 0..63 spans two warps.
        self.check(self.gpu_va_a2w, self.gpu_a2w)
        self.check(self.gpu_va_a2w + 0xFC, self.gpu_a2w + 0xFC, write=False)
        self.check(self.gpu_va_c2w, self.gpu_c2w, write=True)
        self.check(self.gpu_va_c2w + 0xFC, self.gpu_c2w + 0xFC, write=True)

    # -- faults -------------------------------------------------------------
    def test_unmapped_page_in_remap_region_faults(self) -> None:
        # root[1] -> l1[0] -> l0[2] is empty, so the walk hits an invalid PTE.
        self.check(0x40002000, fault=True, code=FAULT_INVALID_PTE)
        self.check(0x40002000, fault=True, code=FAULT_INVALID_PTE, write=True)
        self.check(0x40100000, fault=True, code=FAULT_INVALID_PTE)

    def test_physical_address_within_40_bits(self) -> None:
        for va in (0x0, 0x10000, 0x11000, 0x3FFFFF):
            paddr, _, _ = translate(self.mem, self.satp, True, va)
            self.assertEqual(paddr, va & PA_MASK)
            self.assertLess(paddr, 1 << 40)

    # -- MMU v2 context B (ASID 1) ------------------------------------------
    def test_context_b_pte_words(self) -> None:
        self.assertEqual(read_pte(self.mem, self.root_b + 0), 0x000000CF)
        self.assertEqual(read_pte(self.mem, self.root_b + 8),
                         ((self.l1_b >> PAGE_SHIFT) << 10) | PTE_V)
        self.assertEqual(read_pte(self.mem, self.l1_b),
                         ((self.l0_b >> PAGE_SHIFT) << 10) | PTE_V)
        self.assertEqual(read_pte(self.mem, self.l0_b + 0),
                         ((self.gpu_a2 >> PAGE_SHIFT) << 10) | PTE_RW)
        self.assertEqual(read_pte(self.mem, self.l0_b + 8),
                         ((self.gpu_c2 >> PAGE_SHIFT) << 10) | PTE_RW)

    def test_context_b_mappings(self) -> None:
        satp_b = make_satp(self.root_b, asid=1)
        self.assertEqual(translate(self.mem, satp_b, True, 0x40000000),
                         (self.gpu_a2, 0, FAULT_NONE))
        self.assertEqual(translate(self.mem, satp_b, True, 0x40001000,
                                   write=True),
                         (self.gpu_c2, 0, FAULT_NONE))
        # The identity 1 GiB leaf is shared by both contexts.
        self.assertEqual(translate(self.mem, satp_b, True, 0x10080),
                         (0x10080, 0, FAULT_NONE))

    def test_contexts_alias_the_same_va(self) -> None:
        # Same VA, two roots/ASIDs -> different PAs. The ASID is a cache tag,
        # not a translation input: the root PPN selects the address space.
        satp_b = make_satp(self.root_b, asid=1)
        self.assertNotEqual(
            translate(self.mem, self.satp, True, 0x40000000),
            translate(self.mem, satp_b, True, 0x40000000))


if __name__ == "__main__":
    unittest.main()
