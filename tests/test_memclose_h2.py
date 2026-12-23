"""Batch-14 H2: nested two-stage + 48-bit VA fault/recovery matrix.

Uses the independent Sv39 walker/model in ``tests/test_two_stage_mmu_model.py``
to exercise stage-1/stage-2 attribution, permission/canonical/privilege/A-D/
range/config faults, nested PTE GPA->HPA fetch faults, 48-bit container
rejection, invalidation-by-reload and clean reruns, plus a bounded scanout
alias contract model.
"""

from __future__ import annotations

import random
import unittest

from test_two_stage_mmu_model import (
    FAULT_NESTED_CONFIG, FAULT_S2_CONFIG, FAULT_S2_RANGE, STAGE_1, STAGE_2,
    STAGE_NONE, put64, translate_two_stage, write_leaf, write_ptr,
)
from test_mmu_model import (
    FAULT_AD, FAULT_BAD_SATP, FAULT_INVALID_PTE, FAULT_NONCANONICAL,
    FAULT_NONE, FAULT_PERMISSION, FAULT_PRIVILEGE, FAULT_RESERVED,
    PAGE_SIZE, make_satp, translate,
)

RWAD = 0x001 | 0x002 | 0x004 | 0x040 | 0x080
RO = 0x001 | 0x002 | 0x040 | 0x080
RA = 0x001 | 0x002 | 0x040

def leaf_pte(pa, flags):
    return ((pa >> 12) << 10) | flags


class ScanoutAliasModel:
    """Bounded scanout/engine URL-style two-stage alias contract.

    The RTL Sv39 container accepts only low-39-bit canonical VAs (bits 63:39
    equal bit 38); 48-bit VAs with any bit >= 39 set fault non-canonical at
    stage 1 before any walk.  This wrapper records the scanout engine tag and
    verifies no state leaks across repeated faults/recoveries.
    """

    def __init__(self, mem, satp, s2_satp, nested=False):
        self.mem = mem
        self.satp = satp
        self.s2_satp = s2_satp
        self.nested = nested
        self.faults = 0

    def req(self, va, write=False, exec_=False, user=False):
        out = translate_two_stage(
            self.mem, self.satp, True, True, self.s2_satp, va,
            write=write, exec_=exec_, user=user, sum_=True,
            nested=self.nested)
        if out[2]:
            self.faults += 1
        return out


class TwoStageRaceMatrix(unittest.TestCase):
    VA = 0x40000000
    R1, L1_1, L0_1 = 0x10000, 0x11000, 0x12000
    R2, L1_2, L0_2 = 0x13000, 0x14000, 0x15000
    GPA, HPA, HPA_NEW = 0x50000, 0x40000, 0x4A000
    NR1G, NL1G, NL0G, NALTG = 0x60000, 0x61000, 0x62000, 0x63000
    NR1H, NL1H, NL0H, NALTH = 0x20000, 0x21000, 0x22000, 0x23000

    def setUp(self):
        self.mem = bytearray(1 << 20)
        self.s1 = make_satp(self.R1, asid=1)
        self.s2 = make_satp(self.R2, asid=2)
        write_ptr(self.mem, self.R1, 1, self.L1_1)
        write_ptr(self.mem, self.L1_1, 0, self.L0_1)
        write_ptr(self.mem, self.R2, 0, self.L1_2)
        write_ptr(self.mem, self.L1_2, 0, self.L0_2)
        # Stage-1 leaves: 0 ok, 1 U, 2 RO, 3 A=0, 4 invalid, 5..10 data.
        RWADX = RWAD | 0x008
        s1flags = {0: RWAD, 1: RWAD | 0x010, 2: RO,
                   3: 0x001 | 0x002 | 0x004 | 0x080, 4: 0,
                   8: RWADX, 11: RWADX}
        for i in range(12):
            gpa = self.GPA + i * PAGE_SIZE
            if i == 9:
                gpa |= 1 << 39
            write_leaf(self.mem, self.L0_1, i, gpa, s1flags.get(i, RWAD))
        # Stage-2 leaves for GPAs 0x50000..0x5b000 (VPN index 0x50+i).
        for i in range(12):
            hpa = self.HPA_NEW if i == 10 else self.HPA + i * PAGE_SIZE
            flags = RWAD
            if i == 5:
                flags = 0
            elif i == 6:
                flags = RO
            elif i == 7:
                flags = 0x001 | 0x002 | 0x004 | 0x080
            elif i == 8:
                flags = 0x001 | 0x002 | 0x004 | 0x008 | 0x010 | 0x040 | 0x080
            write_leaf(self.mem, self.L0_2, 0x50 + i, hpa, flags)
        # Nested stage-1 table mappings and GPAs.
        for gpa, hpa in ((self.NR1G, self.NR1H), (self.NL1G, self.NL1H),
                         (self.NL0G, self.NL0H), (self.NALTG, self.NALTH)):
            write_leaf(self.mem, self.L0_2, gpa >> 12, hpa, RA)
        write_ptr(self.mem, self.NR1H, 1, self.NL1G)
        write_ptr(self.mem, self.NL1H, 0, self.NL0G)
        bad_ptr = ((1 << 27) | (self.NL0G >> 12)) << 10
        put64(self.mem, self.NL1H + 8 * 1, bad_ptr | 1)
        for i in range(12):
            gpa = self.GPA + i * PAGE_SIZE
            if i == 9:
                gpa |= 1 << 39
            flags = RWAD
            if i == 1:
                flags = RO
            elif i == 2:
                flags = 0x001 | 0x002 | 0x004 | 0x080
            elif i == 3:
                flags = 0
            elif i == 4:
                flags = RWAD | 0x010
            elif i in (8, 11):
                flags = RWAD | 0x008
            write_leaf(self.mem, self.NL0H, i, gpa, flags)
        write_leaf(self.mem, self.NALTH, 0,
                   self.GPA + 4 * PAGE_SIZE, RWAD)

    def tr(self, page=0, *, write=False, exec_=False, user=False,
           nested=False, satp=None, s2_satp=None, s2_enable=True,
           sum_=True, va=None):
        if satp is None:
            satp = make_satp(self.NR1G, asid=3) if nested else self.s1
        return translate_two_stage(
            self.mem, satp, True,
            s2_enable, s2_satp if s2_satp is not None else self.s2,
            self.VA + page * PAGE_SIZE if va is None else va,
            write=write, exec_=exec_, user=user, sum_=sum_,
            nested=nested)

    def test_48bit_va_fault_recovery_matrix(self):
        scan = ScanoutAliasModel(self.mem, self.s1, self.s2)
        high48 = [((1 << 47) | self.VA), ((1 << 40) | self.VA),
                  ((1 << 39) | self.VA), 0x0000FFFF80000000 | self.VA,
                  0xFFFF800000000000 | self.VA]
        for va in high48:
            self.assertEqual(scan.req(va)[2:],
                             (1, FAULT_NONCANONICAL, STAGE_1), hex(va))
        self.assertEqual(scan.faults, len(high48))
        # Clean rerun after every fault returns the exact two-stage mapping.
        self.assertEqual(scan.req(self.VA),
                         (self.HPA, self.GPA, 0, FAULT_NONE, STAGE_NONE))
        # Both non-nested and nested paths reject 48-bit containers at s1.
        for va in high48[:2]:
            self.assertEqual(self.tr(va=va, nested=True)[2:],
                             (1, FAULT_NONCANONICAL, STAGE_1))
        self.assertEqual(self.tr(page=0, nested=True),
                         (self.HPA, self.GPA, 0, FAULT_NONE, STAGE_NONE))

    def test_stage1_fault_recovery_matrix(self):
        cases = [
            (self.tr(2, write=True), FAULT_PERMISSION, STAGE_1),
            (self.tr(3), FAULT_AD, STAGE_1),
            (self.tr(4), FAULT_INVALID_PTE, STAGE_1),
            (self.tr(0, user=True), FAULT_PRIVILEGE, STAGE_1),
            (self.tr(0, exec_=True), FAULT_PERMISSION, STAGE_1),
            (self.tr(1, write=True, sum_=False), FAULT_PRIVILEGE, STAGE_1),
            (self.tr(0, satp=(9 << 60) | (self.R1 >> 12)),
             FAULT_BAD_SATP, STAGE_1),
        ]
        for got, code, stage in cases:
            self.assertEqual(got[2:], (1, code, stage), got)
        # U leaf with SUM=1 load/store succeeds; with SUM=0 load faults.
        self.assertEqual(self.tr(1, sum_=True)[2:], (0, 0, 0))
        self.assertEqual(self.tr(1, write=True, sum_=True)[2:], (0, 0, 0))
        self.assertEqual(self.tr(1, sum_=False)[2:],
                         (1, FAULT_PRIVILEGE, STAGE_1))
        # Clean rerun after all faults.
        self.assertEqual(self.tr(0),
                         (self.HPA, self.GPA, 0, FAULT_NONE, STAGE_NONE))

    def test_stage2_fault_recovery_matrix(self):
        cases = [
            (self.tr(5), FAULT_INVALID_PTE, STAGE_2),
            (self.tr(6, write=True), FAULT_PERMISSION, STAGE_2),
            (self.tr(7), FAULT_AD, STAGE_2),
            (self.tr(8, exec_=True), FAULT_PRIVILEGE, STAGE_2),
            (self.tr(11, exec_=True), FAULT_PERMISSION, STAGE_2),
            (self.tr(9), FAULT_S2_RANGE, STAGE_2),
            (self.tr(0, s2_satp=(9 << 60) | (self.R2 >> 12)),
             FAULT_S2_CONFIG, STAGE_2),
            (self.tr(0, s2_satp=self.s2 | (1 << 28)),
             FAULT_S2_CONFIG, STAGE_2),
            (self.tr(0, s2_satp=(self.R2 >> 12)), FAULT_S2_CONFIG,
             STAGE_2),
        ]
        for got, code, stage in cases:
            self.assertEqual(got[2:], (1, code, stage), got)
        self.assertEqual(self.tr(9)[1] & (1 << 39), 1 << 39)
        self.assertEqual(self.tr(8)[2:], (0, 0, 0))  # SUM=1 load allowed
        # Clean rerun after every fault.
        self.assertEqual(self.tr(10),
                         (self.HPA_NEW, self.GPA + 10 * PAGE_SIZE,
                          0, FAULT_NONE, STAGE_NONE))

    def test_nested_pte_fetch_faults_and_remap_recovery(self):
        sl0 = self.L0_2 + 8 * 0x62
        for pte, code in ((0, FAULT_INVALID_PTE),
                          (0x001 | 0x002, FAULT_AD),
                          (0x001 | 0x008 | 0x040 | 0x080,
                           FAULT_PERMISSION),
                          (leaf_pte(self.NL0H, 0x001 | 0x004 | 0x040),
                           FAULT_RESERVED)):
            put64(self.mem, sl0, pte)
            got = self.tr(0, nested=True)
            self.assertEqual(got[2:], (1, code, STAGE_2))
            self.assertEqual(got[1], self.NL0G)
        # Restore and prove clean rerun.
        write_leaf(self.mem, self.L0_2, 0x62, self.NL0H, RA)
        self.assertEqual(self.tr(0, nested=True),
                         (self.HPA, self.GPA, 0, FAULT_NONE, STAGE_NONE))
        # Nested PTE fetch range rejection from the stage-1 L1 pointer bit39.
        got = self.tr(0, nested=True, va=self.VA + (1 << 21))
        self.assertEqual(got[2:], (1, FAULT_S2_RANGE, STAGE_2))
        # Nested-without-stage2 and bad stage2 config rejections.
        self.assertEqual(
            self.tr(0, nested=True, s2_enable=False)[2:],
            (1, FAULT_NESTED_CONFIG, STAGE_2))
        self.assertEqual(
            self.tr(0, nested=True,
                    s2_satp=(9 << 60) | (self.R2 >> 12))[2:],
            (1, FAULT_S2_CONFIG, STAGE_2))
        # Alternate stage-1 L0 table reload -> clean rerun maps page4 GPA.
        write_leaf(self.mem, self.L0_2, 0x62, self.NALTH, RA)
        got = self.tr(0, nested=True)
        self.assertEqual(got, (self.HPA + 4 * PAGE_SIZE,
                               self.GPA + 4 * PAGE_SIZE,
                               0, FAULT_NONE, STAGE_NONE))

    def test_nested_fault_matrix_and_seeded_random_recovery(self):
        cases = [
            (self.tr(1, nested=True, write=True),
             FAULT_PERMISSION, STAGE_1),
            (self.tr(2, nested=True), FAULT_AD, STAGE_1),
            (self.tr(3, nested=True), FAULT_INVALID_PTE, STAGE_1),
            (self.tr(5, nested=True), FAULT_INVALID_PTE, STAGE_2),
            (self.tr(6, nested=True, write=True),
             FAULT_PERMISSION, STAGE_2),
            (self.tr(7, nested=True), FAULT_AD, STAGE_2),
            (self.tr(8, nested=True, exec_=True),
             FAULT_PRIVILEGE, STAGE_2),
            (self.tr(9, nested=True), FAULT_S2_RANGE, STAGE_2),
            (self.tr(11, nested=True, exec_=True),
             FAULT_PERMISSION, STAGE_2),
        ]
        for got, code, stage in cases:
            self.assertEqual(got[2:], (1, code, stage), got)
        # U leaf page load/store succeeds with SUM=1; clean rerun after faults.
        self.assertEqual(self.tr(4, nested=True)[2:], (0, 0, 0))
        self.assertEqual(self.tr(8, nested=True)[2:], (0, 0, 0))
        self.assertEqual(self.tr(0, nested=True),
                         (self.HPA, self.GPA, 0, FAULT_NONE, STAGE_NONE))
        # Seeded random fault/recovery matrix derived from independent
        # per-stage helpers (never by calling translate_two_stage).
        from test_two_stage_mmu_model import _nested_stage1
        from test_mmu_model import VA_MASK, canonical_va
        ns1 = make_satp(self.NR1G, asid=3)
        rng = random.Random(0x2A48)
        for trial in range(160):
            page = rng.randrange(12)
            write = bool(rng.randrange(2))
            nested = bool(rng.randrange(2))
            exec_ = bool(rng.randrange(5) == 0)
            va = self.VA + page * PAGE_SIZE
            if not nested:
                gpa, f1, c1 = translate(
                    self.mem, self.s1, True, va, write=write, exec_=exec_,
                    user=False, sum=True, mxr=False)
                if f1:
                    want = (0, 0, 1, c1, STAGE_1)
                elif gpa & (1 << 39):
                    want = (0, gpa, 1, FAULT_S2_RANGE, STAGE_2)
                else:
                    hpa, f2, c2 = translate(
                        self.mem, self.s2, True,
                        canonical_va(gpa & VA_MASK), write=write,
                        exec_=exec_, user=False, sum=True, mxr=False)
                    want = ((0, gpa, 1, c2, STAGE_2) if f2 else
                            (hpa, gpa, 0, 0, STAGE_NONE))
            else:
                gpa, f1, c1, st, fgpa = _nested_stage1(
                    self.mem, ns1, self.s2, va, write, exec_, False,
                    True, False)
                if f1:
                    want = (0, fgpa if st == STAGE_2 else 0, 1, c1, st)
                elif gpa & (1 << 39):
                    want = (0, gpa, 1, FAULT_S2_RANGE, STAGE_2)
                else:
                    hpa, f2, c2 = translate(
                        self.mem, self.s2, True,
                        canonical_va(gpa & VA_MASK), write=write,
                        exec_=exec_, user=False, sum=True, mxr=False)
                    want = ((0, gpa, 1, c2, STAGE_2) if f2 else
                            (hpa, gpa, 0, 0, STAGE_NONE))
            got = self.tr(page, write=write, exec_=exec_, nested=nested)
            self.assertEqual(got, want, f"trial {trial} page {page} "
                             f"write={write} exec={exec_} nested={nested}")
            # Clean rerun after every trial/fault.
            self.assertEqual(self.tr(0, nested=nested),
                             (self.HPA, self.GPA, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
