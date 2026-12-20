"""Independent reference model for bounded two-stage Sv39 translation.

Reproduces the contract of ``hw/src/main/scala/aurora/TwoStageMmu.scala``
(``docs/mmu-integration.md`` §9) using the independent Sv39 walker in
``tests/test_mmu_model.py`` for each stage:

* stage 1 translates VA -> GPA through ``satp``;
* stage 2 translates GPA -> HPA through ``s2Satp`` with supervisor device
  permissions (``user=False, sum=True, mxr=False``);
* stage-2-disabled is the existing single-stage behaviour;
* faults carry a stage attribution (1 vs 2) and codes 0..8, plus 10 for an
  unsupported stage-2 configuration (MODE != Sv39 or root PPN out of range),
  11 for a stage-1 GPA with bit 39 set, and 12 for nested without stage 2;
* nested mode walks stage-1 Sv39 with every PTE line fetch translated
  GPA->HPA through the stage-2 walker (supervisor read), attributes PTE-fetch
  faults to stage 2 with the PTE GPA, and supports alternate table-page
  mappings and the nested negative-configuration matrix;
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
    FAULT_MISALIGNED,
    FAULT_NONE,
    FAULT_NONCANONICAL,
    FAULT_PERMISSION,
    FAULT_PRIVILEGE,
    FAULT_RESERVED,
    PA_BITS,
    PA_MASK,
    PAGE_SIZE,
    PPN_MASK,
    SIZE_BYTES,
    VA_MASK,
    canonical_va,
    is_canonical,
    make_pte,
    make_satp,
    pte_fields,
    read_pte,
    translate,
    vpn,
)

FAULT_S2_CONFIG = 10
FAULT_S2_RANGE = 11
FAULT_NESTED_CONFIG = 12
STAGE_NONE, STAGE_1, STAGE_2 = 0, 1, 2


def _nested_stage1(mem, satp, s2_satp, vaddr, write, exec_, user, sum_,
                   mxr):
    """Stage-1 Sv39 walk whose PTE line fetches are stage-2 translated.

    Returns ``(gpa, fault, code, stage, fault_gpa)``. On a stage-2 PTE-fetch
    fault ``fault_gpa`` is the guest-physical PTE byte address.
    """
    vaddr &= (1 << 64) - 1
    mode = (satp >> 60) & 0xF
    if mode == 0:
        return vaddr & PA_MASK, 0, FAULT_NONE, STAGE_NONE, 0
    if mode != 8 or ((satp >> 28) & 0xFFFF):
        return 0, 1, FAULT_BAD_SATP, STAGE_1, 0
    if not is_canonical(vaddr):
        return 0, 1, FAULT_NONCANONICAL, STAGE_1, 0

    table = ((satp & PPN_MASK) << 12) & PA_MASK
    for level in (2, 1, 0):
        pte_addr_gpa = (table + vpn(vaddr, level) * 8) & PA_MASK
        if pte_addr_gpa & (1 << (PA_BITS - 1)):
            return 0, 1, FAULT_S2_RANGE, STAGE_2, pte_addr_gpa
        line_gpa = pte_addr_gpa & ~0x3F
        line_pa, fault2, code2 = translate(
            mem, s2_satp, True, canonical_va(line_gpa & VA_MASK),
            write=False, exec_=False, user=False, sum=True, mxr=False)
        if fault2:
            return 0, 1, code2, STAGE_2, pte_addr_gpa
        pte_addr_pa = line_pa | (pte_addr_gpa & 0x3F)
        pte = read_pte(mem, pte_addr_pa)
        f = pte_fields(pte)
        if not f["v"]:
            return 0, 1, FAULT_INVALID_PTE, STAGE_1, 0
        if f["w"] and not f["r"]:
            return 0, 1, FAULT_RESERVED, STAGE_1, 0
        if (pte >> 38) & 0xFFFF:
            return 0, 1, FAULT_RESERVED, STAGE_1, 0
        leaf = f["r"] or f["x"]
        if leaf:
            if level == 1 and ((pte >> 10) & 0x1FF):
                return 0, 1, FAULT_MISALIGNED, STAGE_1, 0
            if level == 2 and ((pte >> 10) & 0x3FFFF):
                return 0, 1, FAULT_MISALIGNED, STAGE_1, 0
            if user:
                if not f["u"]:
                    return 0, 1, FAULT_PRIVILEGE, STAGE_1, 0
            elif f["u"] and (exec_ or not sum_):
                return 0, 1, FAULT_PRIVILEGE, STAGE_1, 0
            load_ok = f["r"] or (mxr and f["x"])
            if exec_ and not f["x"]:
                return 0, 1, FAULT_PERMISSION, STAGE_1, 0
            if write and not f["w"]:
                return 0, 1, FAULT_PERMISSION, STAGE_1, 0
            if not write and not exec_ and not load_ok:
                return 0, 1, FAULT_PERMISSION, STAGE_1, 0
            if not f["a"]:
                return 0, 1, FAULT_AD, STAGE_1, 0
            if write and not f["d"]:
                return 0, 1, FAULT_AD, STAGE_1, 0
            page = SIZE_BYTES[level]
            gpa = (((pte >> 10) & PPN_MASK) << 12) | (vaddr & (page - 1))
            return gpa & PA_MASK, 0, FAULT_NONE, STAGE_NONE, 0
        if level == 0:
            return 0, 1, FAULT_RESERVED, STAGE_1, 0
        table = ((pte >> 10) & PPN_MASK) << 12
    return 0, 1, FAULT_RESERVED, STAGE_1, 0


def translate_two_stage(mem, satp, enable, s2_enable, s2_satp, vaddr,
                        write=False, exec_=False, user=False, sum_=False,
                        mxr=False, nested=False):
    """Return ``(paddr, gpa, fault, code, stage)``.

    With ``nested=True`` the stage-1 walker fetches each PTE line through the
    stage-2 translator (a supervisor read of the canonicalized PTE line GPA);
    stage-1 table pointers/leaves are GPAs and stage-2 page tables stay
    physical. Nested without an enabled stage 2 is rejected with code 12.
    """
    if enable and nested and not s2_enable:
        return 0, 0, 1, FAULT_NESTED_CONFIG, STAGE_2
    if enable and s2_enable:
        mode = (s2_satp >> 60) & 0xF
        root_bad = ((s2_satp >> 28) & 0xFFFF) != 0
        if mode != 8 or root_bad:
            return 0, 0, 1, FAULT_S2_CONFIG, STAGE_2
    if not enable:
        paddr = vaddr & PA_MASK
        return paddr, paddr, 0, 0, STAGE_NONE
    if nested:
        gpa, fault1, code1, stage1, fault_gpa = _nested_stage1(
            mem, satp, s2_satp, vaddr, write, exec_, user, sum_, mxr)
        if fault1:
            return 0, fault_gpa if stage1 == STAGE_2 else 0, 1, code1, stage1
        if gpa & (1 << (PA_BITS - 1)):
            return 0, gpa, 1, FAULT_S2_RANGE, STAGE_2
        paddr2, fault2, code2 = translate(
            mem, s2_satp, True, canonical_va(gpa & VA_MASK),
            write=write, exec_=exec_, user=False, sum=True, mxr=False)
        if fault2:
            return 0, gpa, 1, code2, STAGE_2
        return paddr2, gpa, 0, 0, STAGE_NONE
    paddr1, fault1, code1 = translate(
        mem, satp, enable, vaddr, write=write, exec_=exec_, user=user,
        sum=sum_, mxr=mxr)
    if fault1:
        return 0, 0, 1, code1, STAGE_1
    gpa = paddr1 & PA_MASK
    if not s2_enable:
        return gpa, gpa, 0, 0, STAGE_NONE
    if gpa & (1 << (PA_BITS - 1)):
        return 0, gpa, 1, FAULT_S2_RANGE, STAGE_2
    paddr2, fault2, code2 = translate(
        mem, s2_satp, True, canonical_va(gpa & VA_MASK),
        write=write, exec_=exec_, user=False, sum=True, mxr=False)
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

    def test_stage2_high_gpa_bit38_canonical(self):
        # A 39-bit stage-2 input with bit 38 set is canonicalized by sign
        # extension; bit 39 remains the bounded rejection boundary.
        high = 1 << 38
        write_leaf(self.mem, self.L0_1, 9, high,
                   0x001 | 0x002 | 0x004 | 0x040 | 0x080)
        put64(self.mem, self.R2 + 8 * 0x100,
              ((0 >> 12) << 10) | 0x001 | 0x002 | 0x004 | 0x008 |
              0x040 | 0x080)  # 1 GiB leaf PPN=0
        got = translate_two_stage(
            self.mem, self.s1, True, True, self.s2,
            self.VA + 9 * PAGE_SIZE + 0x44)
        self.assertEqual(got, (0x44, high + 0x44, 0, 0, STAGE_NONE))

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



class NestedTwoStageModelTests(unittest.TestCase):
    """G4.4.3 nested stage-1 PTE GPA->HPA translation contract."""

    VA = 0x40000000
    R1_GPA, L1_1_GPA, L0_1_GPA, ALT_L0_GPA = (
        0x60000, 0x61000, 0x62000, 0x63000)
    R1_HPA, L1_1_HPA, L0_1_HPA, ALT_L0_HPA = (
        0x20000, 0x21000, 0x22000, 0x23000)
    R2, L1_2, L0_2 = 0x13000, 0x14000, 0x15000
    GPA_BASE, HPA_BASE = 0x50000, 0x40000
    RWAD = 0x001 | 0x002 | 0x004 | 0x040 | 0x080

    def setUp(self):
        self.mem = bytearray(1 << 20)
        self.s1 = make_satp(self.R1_GPA, asid=1)
        self.s2 = make_satp(self.R2, asid=2)
        # Stage 2: GPA 0x50000.. -> HPA 0x40000..; stage-1 table GPAs
        # 0x60000.. map to different HPAs 0x20000.. (proving GPA->HPA).
        write_ptr(self.mem, self.R2, 0, self.L1_2)
        write_ptr(self.mem, self.L1_2, 0, self.L0_2)
        for i in range(10):
            gpa = self.GPA_BASE + i * PAGE_SIZE
            write_leaf(self.mem, self.L0_2, 0x50 + i,
                       self.HPA_BASE + i * PAGE_SIZE, self.RWAD)
        for gpa, hpa in ((self.R1_GPA, self.R1_HPA),
                         (self.L1_1_GPA, self.L1_1_HPA),
                         (self.L0_1_GPA, self.L0_1_HPA),
                         (self.ALT_L0_GPA, self.ALT_L0_HPA)):
            write_leaf(self.mem, self.L0_2, gpa >> 12, hpa, self.RWAD)
        # Stage-1 tables live at the translated HPAs, with GPA pointers.
        write_ptr(self.mem, self.R1_HPA, 1, self.L1_1_GPA)
        write_ptr(self.mem, self.L1_1_HPA, 0, self.L0_1_GPA)
        for i in range(10):
            gpa = self.GPA_BASE + i * PAGE_SIZE
            flags = self.RWAD
            if i == 1:
                flags = self.RWAD | 0x010           # stage-1 U leaf
            if i == 2:
                flags = 0x001 | 0x002 | 0x040 | 0x080  # stage-1 RO
            if i == 3:
                flags = 0x001 | 0x002 | 0x004 | 0x080  # stage-1 A=0
            if i == 4:
                flags = 0                           # stage-1 invalid
            if i == 6:
                gpa |= 1 << 39                      # leaf GPA bit 39
            write_leaf(self.mem, self.L0_1_HPA, i, gpa, flags)
        # Stage-1 L1 slot 1 points at a GPA with bit 39 set for a PTE fetch.
        bad_ptr = ((1 << 27) | ((self.L0_1_GPA >> 12))) << 10
        put64(self.mem, self.L1_1_HPA + 8 * 1, bad_ptr | 1)
        # Data stage-2 leaves with specific faults for pages 5, 7, 8, 9.
        write_leaf(self.mem, self.L0_2, 0x55, 0, 0)                # invalid
        write_leaf(self.mem, self.L0_2, 0x57,
                   self.HPA_BASE + 7 * PAGE_SIZE, 0x001 | 0x002 | 0x004 | 0x080)
        write_leaf(self.mem, self.L0_2, 0x58,
                   self.HPA_BASE + 8 * PAGE_SIZE, 0x001 | 0x002 | 0x040 | 0x080)
        write_leaf(self.mem, self.L0_2, 0x59,
                   self.HPA_BASE + 9 * PAGE_SIZE, 0x001 | 0x008 | 0x040 | 0x080)
        # Alternate stage-1 L0 page with page 0 remapped to GPA 0x54000.
        write_leaf(self.mem, self.ALT_L0_HPA, 0,
                   self.GPA_BASE + 4 * PAGE_SIZE, self.RWAD)

    def _add_high_gpa_mapping(self):
        # Stage-1 slot 2 maps page 2 to GPA 0x40_0000_0000 (bit 38 set); the
        # stage-2 root maps VPN[2]=0x100 to HPA 0 with a 1 GiB leaf.
        high_gpa = 1 << 38
        write_leaf(self.mem, self.L0_1_HPA, 2, high_gpa, self.RWAD)
        put64(self.mem, self.R2 + 8 * 0x100,
              ((0 >> 12) << 10) | 0x001 | 0x002 | 0x004 | 0x008 |
              0x040 | 0x080)

    def tr(self, page=0, *, write=False, exec_=False, user=False,
           nested=True, s2_enable=True, satp=None, s2_satp=None):
        return translate_two_stage(
            self.mem, satp if satp is not None else self.s1, True,
            s2_enable, s2_satp if s2_satp is not None else self.s2,
            self.VA + page * PAGE_SIZE, write=write, exec_=exec_, user=user,
            sum_=True, nested=nested)

    def test_nested_success_and_offset(self):
        self.assertEqual(self.tr(0), (self.HPA_BASE, self.GPA_BASE, 0, 0, 0))
        got = translate_two_stage(
            self.mem, self.s1, True, True, self.s2,
            self.VA + 0x123, nested=True)
        self.assertEqual(got, (self.HPA_BASE + 0x123,
                               self.GPA_BASE + 0x123, 0, 0, 0))

    def test_nested_write_uses_read_pte_fetch(self):
        # Stage-1 table leaves map table pages with D=0 on stage 2; a nested
        # write must still fetch PTEs as reads and succeed via the data leaf.
        for idx in (self.R1_GPA >> 12, self.L1_1_GPA >> 12,
                    self.L0_1_GPA >> 12):
            write_leaf(self.mem, self.L0_2, idx,
                       self.HPA_BASE, 0x001 | 0x002 | 0x040)  # A=1, D=0
        # Restore distinct HPA targets for the three table pages.
        for gpa, hpa in ((self.R1_GPA, self.R1_HPA),
                         (self.L1_1_GPA, self.L1_1_HPA),
                         (self.L0_1_GPA, self.L0_1_HPA)):
            write_leaf(self.mem, self.L0_2, gpa >> 12, hpa,
                       0x001 | 0x002 | 0x040)
        got = self.tr(0, write=True)
        self.assertEqual(got, (self.HPA_BASE, self.GPA_BASE, 0, 0, 0))

    def test_nested_stage1_faults(self):
        self.assertEqual(self.tr(4)[2:], (1, FAULT_INVALID_PTE, STAGE_1))
        self.assertEqual(self.tr(2, write=True)[2:],
                         (1, FAULT_PERMISSION, STAGE_1))
        self.assertEqual(self.tr(3)[2:], (1, FAULT_AD, STAGE_1))
        self.assertEqual(self.tr(0, user=True)[2:],
                         (1, FAULT_PRIVILEGE, STAGE_1))
        # Stage-1 U leaf with SUM=1 succeeds in supervisor mode.
        self.assertEqual(self.tr(1)[0], self.HPA_BASE + PAGE_SIZE)

    def test_nested_stage2_data_faults(self):
        self.assertEqual(self.tr(5),
                         (0, self.GPA_BASE + 5 * PAGE_SIZE, 1,
                          FAULT_INVALID_PTE, STAGE_2))
        self.assertEqual(self.tr(7, write=True),
                         (0, self.GPA_BASE + 7 * PAGE_SIZE, 1,
                          FAULT_AD, STAGE_2))
        self.assertEqual(self.tr(8, write=True),
                         (0, self.GPA_BASE + 8 * PAGE_SIZE, 1,
                          FAULT_PERMISSION, STAGE_2))
        self.assertEqual(self.tr(9),
                         (0, self.GPA_BASE + 9 * PAGE_SIZE, 1,
                          FAULT_PERMISSION, STAGE_2))

    def test_nested_stage2_pte_fetch_faults(self):
        # Break the stage-2 mapping of the stage-1 L0 table GPA.
        pte_gpa = self.L0_1_GPA + 8 * 0  # page 0 L0 PTE GPA
        write_leaf(self.mem, self.L0_2, self.L0_1_GPA >> 12, 0, 0)
        self.assertEqual(self.tr(0),
                         (0, pte_gpa, 1, FAULT_INVALID_PTE, STAGE_2))
        write_leaf(self.mem, self.L0_2, self.L0_1_GPA >> 12,
                   self.HPA_BASE, 0x001 | 0x002 | 0x040)  # D irrelevant
        write_leaf(self.mem, self.L0_2, self.L0_1_GPA >> 12,
                   self.HPA_BASE, 0x001 | 0x002 | 0x004 | 0x080)  # A=0
        self.assertEqual(self.tr(0),
                         (0, pte_gpa, 1, FAULT_AD, STAGE_2))
        write_leaf(self.mem, self.L0_2, self.L0_1_GPA >> 12,
                   self.HPA_BASE, 0x001 | 0x008 | 0x040 | 0x080)  # X-only
        self.assertEqual(self.tr(0),
                         (0, pte_gpa, 1, FAULT_PERMISSION, STAGE_2))
        # Stage-1 L1 pointer GPA bit 39 -> range rejection on PTE fetch.
        va = self.VA + (1 << 21)  # VPN[1] = 1
        got = translate_two_stage(self.mem, self.s1, True, True, self.s2,
                                  va, nested=True)
        self.assertEqual(got[2:], (1, FAULT_S2_RANGE, STAGE_2))
        self.assertEqual(got[1] & (1 << 39), 1 << 39)

    def test_nested_config_rejections(self):
        self.assertEqual(self.tr(0, s2_enable=False),
                         (0, 0, 1, FAULT_NESTED_CONFIG, STAGE_2))
        bad_mode = (9 << 60) | ((self.R2 >> 12) & 0xFFFFFFFFFF)
        self.assertEqual(self.tr(0, s2_satp=bad_mode),
                         (0, 0, 1, FAULT_S2_CONFIG, STAGE_2))
        self.assertEqual(self.tr(0, s2_satp=self.s2 | (1 << 28)),
                         (0, 0, 1, FAULT_S2_CONFIG, STAGE_2))
        # enable=0 bypasses nested and stage 2 entirely.
        got = translate_two_stage(self.mem, self.s1, False, True, self.s2,
                                  self.VA + 0x55, nested=True)
        self.assertEqual(got, (self.VA + 0x55, self.VA + 0x55, 0, 0, 0))

    def test_nested_remap_reload(self):
        self.assertEqual(self.tr(0)[0], self.HPA_BASE)
        # Remap the stage-1 L0 table GPA to the alternate HPA page.
        write_leaf(self.mem, self.L0_2, self.L0_1_GPA >> 12,
                   self.ALT_L0_HPA, self.RWAD)
        got = self.tr(0)
        self.assertEqual(got, (self.HPA_BASE + 4 * PAGE_SIZE,
                               self.GPA_BASE + 4 * PAGE_SIZE, 0, 0, 0))

    def test_nested_high_gpa_canonical_stage2(self):
        self._add_high_gpa_mapping()
        # Page 2's stage-1 leaf now maps to GPA 2^38; stage-2 1 GiB leaf maps
        # that canonical 39-bit VA to HPA 0.
        got = translate_two_stage(
            self.mem, self.s1, True, True, self.s2,
            self.VA + 2 * PAGE_SIZE + 0x77, write=True, nested=True)
        self.assertEqual(got, (0x77, (1 << 38) + 0x77, 0, 0, 0))

if __name__ == "__main__":
    unittest.main()
