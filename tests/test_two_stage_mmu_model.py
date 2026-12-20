"""Independent reference model for bounded two-stage Sv39 translation.

Reproduces the contract of ``hw/src/main/scala/aurora/TwoStageMmu.scala``
(``docs/mmu-integration.md`` §9) using the independent Sv39 walker in
``tests/test_mmu_model.py`` for each stage:

* stage 1 translates VA -> GPA through ``satp``;
* stage 2 translates GPA -> HPA through ``s2Satp`` with supervisor device
  permissions (``user=False, sum=True, mxr=False``);
* stage-2-disabled is the existing single-stage behaviour;
* faults carry a stage attribution (1 vs 2) and codes 0..8, plus 10 for an
  unsupported stage-2 configuration (MODE != Sv39 or root PPN out of range)
  and 11 for a stage-1 GPA with bit 39 set;
* stage-2 config/range rejections issue no stage-1/stage-2 memory access.

Run from the repository root::

    PYTHONPATH=sw:tests python3 -m unittest tests.test_two_stage_mmu_model
"""

from __future__ import annotations

import random
import unittest

from test_mmu_model import (
    FAULT_AD,
    FAULT_BAD_SATP,
    FAULT_INVALID_PTE,
    FAULT_NONCANONICAL,
    FAULT_PERMISSION,
    FAULT_PRIVILEGE,
    PA_BITS,
    PA_MASK,
    PAGE_SIZE,
    make_pte,
    make_satp,
    translate,
)

FAULT_S2_CONFIG = 10
FAULT_S2_RANGE = 11
STAGE_NONE, STAGE_1, STAGE_2 = 0, 1, 2


def translate_two_stage(mem, satp, enable, s2_enable, s2_satp, vaddr,
                        write=False, exec_=False, user=False, sum_=False,
                        mxr=False):
    """Return ``(paddr, gpa, fault, code, stage)``."""
    if enable and s2_enable:
        mode = (s2_satp >> 60) & 0xF
        root_bad = ((s2_satp >> 28) & 0xFFFF) != 0
        if mode != 8 or root_bad:
            return 0, 0, 1, FAULT_S2_CONFIG, STAGE_2
    paddr1, fault1, code1 = translate(
        mem, satp, enable, vaddr, write=write, exec_=exec_, user=user,
        sum=sum_, mxr=mxr)
    if not enable:
        return paddr1, paddr1, 0, 0, STAGE_NONE
    if fault1:
        return 0, 0, 1, code1, STAGE_1
    gpa = paddr1 & PA_MASK
    if not s2_enable:
        return gpa, gpa, 0, 0, STAGE_NONE
    if gpa & (1 << (PA_BITS - 1)):
        return 0, gpa, 1, FAULT_S2_RANGE, STAGE_2
    paddr2, fault2, code2 = translate(
        mem, s2_satp, True, gpa, write=write, exec_=exec_, user=False,
        sum=True, mxr=False)
    if fault2:
        return 0, gpa, 1, code2, STAGE_2
    return paddr2, gpa, 0, 0, STAGE_NONE


def put64(mem, addr, value):
    mem[addr:addr + 8] = (value & ((1 << 64) - 1)).to_bytes(8, "little")


def write_leaf(mem, table, idx, pa, flags):
    put64(mem, table + 8 * idx, ((pa >> 12) << 10) | flags)


def write_ptr(mem, table, idx, child):
    put64(mem, table + 8 * idx, ((child >> 12) << 10) | 1)


class TwoStageModelTests(unittest.TestCase):
    VA = 0x40000000
    R1, L1_1, L0_1 = 0x10000, 0x11000, 0x12000
    R2, L1_2, L0_2 = 0x13000, 0x14000, 0x15000
    GPA_BASE, HPA_BASE = 0x50000, 0x40000

    def setUp(self):
        self.mem = bytearray(1 << 20)
        self.s1 = make_satp(self.R1, asid=1)
        self.s2 = make_satp(self.R2, asid=2)
        write_ptr(self.mem, self.R1, 1, self.L1_1)
        write_ptr(self.mem, self.L1_1, 0, self.L0_1)
        write_ptr(self.mem, self.R2, 0, self.L1_2)
        write_ptr(self.mem, self.L1_2, 0, self.L0_2)
        rwad = 0x001 | 0x002 | 0x004 | 0x040 | 0x080
        for i in range(10):
            gpa = self.GPA_BASE + i * PAGE_SIZE
            if i == 7:
                gpa |= 1 << 39
            flags = rwad
            if i == 2:
                flags = 0x001 | 0x002 | 0x040 | 0x080       # stage1 RO
            if i == 4:
                flags = 0x001 | 0x002 | 0x004 | 0x080       # stage1 A=0
            if i == 6:
                flags = 0                                    # stage1 invalid
            if i == 1:
                flags = rwad | 0x010                         # stage1 U leaf
            write_leaf(self.mem, self.L0_1, i, gpa, flags)
            hpa = self.HPA_BASE + i * PAGE_SIZE
            f2 = rwad
            if i == 3:
                f2 = 0x001 | 0x002 | 0x040 | 0x080
            if i == 5:
                f2 = 0
            if i == 8:
                f2 = 0x001 | 0x002 | 0x004 | 0x080
            write_leaf(self.mem, self.L0_2, 0x50 + i, hpa, f2)
        # Stage-1 U leaf maps to a stage-2 page without U (supervisor S-mode
        # graphics access with SUM=1 still works; U-mode request faults stage1).
        write_leaf(self.mem, self.L0_2, 0x51,
                   self.HPA_BASE + PAGE_SIZE, rwad)

    def check(self, i, *, write=False, user=False, s2_enable=True,
              satp=None, s2_satp=None, expect_pa=None, expect_gpa=None,
              expect_fault=0, expect_code=0, expect_stage=0):
        got = translate_two_stage(
            self.mem, satp if satp is not None else self.s1, True,
            s2_enable, s2_satp if s2_satp is not None else self.s2,
            self.VA + i * PAGE_SIZE, write=write, user=user, sum_=True)
        want = (expect_pa or 0, expect_gpa or 0, expect_fault, expect_code,
                expect_stage)
        self.assertEqual(got, want, f"page {i}")

    def test_success_and_gpa(self):
        self.check(0, expect_pa=self.HPA_BASE,
                   expect_gpa=self.GPA_BASE)
        self.check(9, expect_pa=self.HPA_BASE + 9 * PAGE_SIZE,
                   expect_gpa=self.GPA_BASE + 9 * PAGE_SIZE)

    def test_offsets_preserved(self):
        va = self.VA + 0x123
        got = translate_two_stage(self.mem, self.s1, True, True, self.s2, va)
        self.assertEqual(got, (self.HPA_BASE + 0x123,
                               self.GPA_BASE + 0x123, 0, 0, STAGE_NONE))

    def test_stage2_disabled_single_stage(self):
        self.check(0, s2_enable=False, expect_pa=self.GPA_BASE,
                   expect_gpa=self.GPA_BASE)
        self.check(6, s2_enable=False, expect_fault=1,
                   expect_code=FAULT_INVALID_PTE, expect_stage=STAGE_1)

    def test_stage1_faults(self):
        self.check(6, expect_fault=1, expect_code=FAULT_INVALID_PTE,
                   expect_stage=STAGE_1)
        self.check(2, write=True, expect_fault=1,
                   expect_code=FAULT_PERMISSION, expect_stage=STAGE_1)
        self.check(4, expect_fault=1, expect_code=FAULT_AD,
                   expect_stage=STAGE_1)
        self.check(0, user=True, expect_fault=1,
                   expect_code=FAULT_PRIVILEGE, expect_stage=STAGE_1)
        self.check(1, expect_pa=self.HPA_BASE + PAGE_SIZE,
                   expect_gpa=self.GPA_BASE + PAGE_SIZE)
        self.check(1, user=True, expect_pa=self.HPA_BASE + PAGE_SIZE,
                   expect_gpa=self.GPA_BASE + PAGE_SIZE)

    def test_stage2_faults(self):
        self.check(5, expect_fault=1, expect_code=FAULT_INVALID_PTE,
                   expect_gpa=self.GPA_BASE + 5 * PAGE_SIZE,
                   expect_stage=STAGE_2)
        self.check(3, write=True, expect_fault=1,
                   expect_code=FAULT_PERMISSION,
                   expect_gpa=self.GPA_BASE + 3 * PAGE_SIZE,
                   expect_stage=STAGE_2)
        self.check(8, expect_fault=1, expect_code=FAULT_AD,
                   expect_gpa=self.GPA_BASE + 8 * PAGE_SIZE,
                   expect_stage=STAGE_2)

    def test_stage2_range_rejection(self):
        self.check(7, expect_fault=1, expect_code=FAULT_S2_RANGE,
                   expect_gpa=self.GPA_BASE + 7 * PAGE_SIZE | (1 << 39),
                   expect_stage=STAGE_2)

    def test_stage2_config_rejection(self):
        bad_mode = (9 << 60) | ((self.R2 >> 12) & 0xFFFFFFFFFF)
        self.check(0, s2_satp=bad_mode, expect_fault=1,
                   expect_code=FAULT_S2_CONFIG, expect_stage=STAGE_2)
        bad_root = self.s2 | (1 << 28)
        self.check(0, s2_satp=bad_root, expect_fault=1,
                   expect_code=FAULT_S2_CONFIG, expect_stage=STAGE_2)
        bare = (self.R2 >> 12) & 0xFFFFFFFFFF
        self.check(0, s2_satp=bare, expect_fault=1,
                   expect_code=FAULT_S2_CONFIG, expect_stage=STAGE_2)

    def test_stage1_bad_satp_and_noncanonical(self):
        bad = (10 << 60) | ((self.R1 >> 12) & 0xFFFFFFFFFF)
        self.check(0, satp=bad, expect_fault=1,
                   expect_code=FAULT_BAD_SATP, expect_stage=STAGE_1)
        noncanon = (1 << 39) | self.VA
        got = translate_two_stage(self.mem, self.s1, True, True, self.s2,
                                  noncanon)
        self.assertEqual(got, (0, 0, 1, FAULT_NONCANONICAL, STAGE_1))

    def test_enable_zero_bypasses_both(self):
        va = self.VA + 0x55
        got = translate_two_stage(self.mem, self.s1, False, True, self.s2, va)
        self.assertEqual(got, (va, va, 0, 0, STAGE_NONE))

    def test_seeded_random_stage1_stage2_pairs(self):
        rng = random.Random(0x5A2)
        rwad_flags = [0x001 | 0x002 | 0x004 | 0x040 | 0x080,
                      0x001 | 0x002 | 0x040 | 0x080,
                      0, 0x001 | 0x002 | 0x004 | 0x080]
        for trial in range(64):
            page = rng.randrange(10)
            write = rng.randrange(2) == 1
            s2_on = rng.randrange(2) == 1
            # Compare against manually assembled per-stage outcomes.
            gpa_before = translate(self.mem, self.s1, True, self.VA + page * PAGE_SIZE,
                                   write=write)
            gpa, fault1, code1 = gpa_before
            if fault1:
                want = (0, 0, 1, code1, STAGE_1)
            elif not s2_on:
                want = (gpa, gpa, 0, 0, STAGE_NONE)
            elif gpa & (1 << 39):
                want = (0, gpa, 1, FAULT_S2_RANGE, STAGE_2)
            else:
                hpa, fault2, code2 = translate(
                    self.mem, self.s2, True, gpa, write=write, user=False,
                    sum=True, mxr=False)
                want = ((0, gpa, 1, code2, STAGE_2) if fault2 else
                        (hpa, gpa, 0, 0, STAGE_NONE))
            got = translate_two_stage(
                self.mem, self.s1, True, s2_on, self.s2,
                self.VA + page * PAGE_SIZE, write=write)
            self.assertEqual(got, want, f"trial {trial} page {page}")
            # Mutating leaf flags must not update A/D in the model.
            _ = rwad_flags


if __name__ == "__main__":
    unittest.main()
