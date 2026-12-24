"""Unit tests for the independent G4.4.4d Vaiommu reference model."""
from __future__ import annotations

import sys
import unittest

sys.path.insert(0, "tests/vaiommu")
import model as vm  # noqa: E402


def build_sv48(mem: vm.Memory, base: int, pa: int, flags: int):
    l3, l2, l1, l0 = base, base + 0x1000, base + 0x2000, base + 0x3000
    va = (1 << 39) | (2 << 30) | (3 << 21) | (4 << 12) | 0x234
    mem.write64(l3 + 8 * 1, vm.make_pte(l2, vm.PTE_V))
    mem.write64(l2 + 8 * 2, vm.make_pte(l1, vm.PTE_V))
    mem.write64(l1 + 8 * 3, vm.make_pte(l0, vm.PTE_V))
    mem.write64(l0 + 8 * 4, vm.make_pte(pa, flags))
    return va


class TestVaiommuConfig(unittest.TestCase):
    def test_default_config_keeps_vaiommu_off(self):
        # Guard the source-level scalar contract without requiring a JVM.
        import pathlib
        cfg = pathlib.Path(
            "hw/src/main/scala/aurora/Config.scala").read_text()
        self.assertIn("vaiommu: Boolean = false", cfg)
        self.assertIn("vaiommu requires useMmu=true", cfg)
        self.assertIn("vaiommu requires sharedMmu=true", cfg)
        self.assertIn("vaiommu requires atsPri=true", cfg)
        self.assertIn("vaiommu requires tlbInvalidation=true", cfg)


class TestVaiommuModel(unittest.TestCase):
    def test_sv48_four_level_and_canonical(self):
        mem = vm.Memory()
        va = build_sv48(mem, 0x10000, 0x20000,
                        vm.PTE_V | vm.PTE_R | vm.PTE_W | vm.PTE_A | vm.PTE_D)
        m = vm.VaiommuModel(mem)
        m.ctl = 1
        m.satp1_lo = vm.make_satp(9, 0x10000) & 0xFFFFFFFF
        m.satp1_hi = vm.make_satp(9, 0x10000) >> 32
        m.desc = vm.make_desc(engine=vm.ENGINE_RASTER, access=vm.ACCESS_READ,
                              asid=3, vmid=4)
        m.va_lo = va & 0xFFFFFFFF
        m.va_hi = va >> 32
        m.write(vm.CMD, 1)
        self.assertTrue(m.done)
        self.assertEqual(m.paddr, 0x20234)
        # noncanonical low/high split
        m.va_hi = (va >> 32) ^ 0x10000
        m.write(vm.CMD, 1 << 8)
        m.write(vm.CMD, 1)
        self.assertTrue(m.fault)
        self.assertEqual(m.fault_code, vm.FAULT_NONCANONICAL)

    def test_hat_ad_writeback_and_atomic(self):
        for atomic in (False, True):
            mem = vm.Memory()
            va = build_sv48(mem, 0x10000, 0x22000,
                            vm.PTE_V | vm.PTE_R | vm.PTE_W | vm.PTE_X)
            m = vm.VaiommuModel(mem)
            m.ctl = 1 | 8 | (16 if atomic else 0)
            m.satp1_lo = vm.make_satp(9, 0x10000) & 0xFFFFFFFF
            m.satp1_hi = vm.make_satp(9, 0x10000) >> 32
            m.desc = vm.make_desc(access=vm.ACCESS_WRITE)
            m.va_lo = va & 0xFFFFFFFF
            m.va_hi = va >> 32
            m.write(vm.CMD, 1)
            self.assertTrue(m.done)
            pte = mem.read64(0x13000 + 8 * 4)
            self.assertTrue(pte & vm.PTE_A and pte & vm.PTE_D)
            self.assertEqual(m.ad_updates, 1)
            # A/D disabled faults and leaves PTE unchanged
            mem2 = vm.Memory()
            va2 = build_sv48(mem2, 0x10000, 0x22000,
                             vm.PTE_V | vm.PTE_R | vm.PTE_W)
            m2 = vm.VaiommuModel(mem2)
            m2.ctl = 1
            s = vm.make_satp(9, 0x10000)
            m2.satp1_lo, m2.satp1_hi = s & 0xFFFFFFFF, s >> 32
            m2.va_lo, m2.va_hi = va2 & 0xFFFFFFFF, va2 >> 32
            m2.write(vm.CMD, 1)
            self.assertTrue(m2.fault)
            self.assertEqual(m2.fault_code, vm.FAULT_AD)
            self.assertFalse(mem2.read64(0x13000 + 8 * 4) &
                             (vm.PTE_A | vm.PTE_D))

    def test_nested_two_stage_fault_attribution(self):
        mem = vm.Memory()
        # Stage-2 root maps GPA 0x60000.. -> HPA 0x70000.. and 0x40000 ->
        # 0x90000.
        s2 = 0x50000
        mem.write64(s2 + 0, vm.make_pte(0x51000, vm.PTE_V))
        mem.write64(0x51000 + 0, vm.make_pte(0x52000, vm.PTE_V))
        mem.write64(0x52000 + 0, vm.make_pte(0x53000, vm.PTE_V))
        for i in range(4):
            mem.write64(0x53000 + 8 * (0x60 + i),
                        vm.make_pte(0x70000 + i * 0x1000,
                                    vm.PTE_V | vm.PTE_R | vm.PTE_A))
        mem.write64(0x53000 + 8 * 0x40,
                    vm.make_pte(0x90000, vm.PTE_V | vm.PTE_R | vm.PTE_W |
                                vm.PTE_A | vm.PTE_D))
        va = build_sv48(mem, 0x70000, 0x40000,
                        vm.PTE_V | vm.PTE_R | vm.PTE_W | vm.PTE_A |
                        vm.PTE_D)
        # Rewrite stage-1 pointers to GPAs (not HPAs).
        mem.write64(0x70000 + 8 * 1, vm.make_pte(0x61000, vm.PTE_V))
        mem.write64(0x71000 + 8 * 2, vm.make_pte(0x62000, vm.PTE_V))
        mem.write64(0x72000 + 8 * 3, vm.make_pte(0x63000, vm.PTE_V))
        mem.write64(0x73000 + 8 * 4, vm.make_pte(0x40000,
                                                vm.PTE_V | vm.PTE_R |
                                                vm.PTE_W | vm.PTE_A |
                                                vm.PTE_D))
        m = vm.VaiommuModel(mem)
        m.ctl = 1 | 8 | 32 | 64
        s1 = vm.make_satp(9, 0x60000)
        s2s = vm.make_satp(9, s2)
        m.satp1_lo, m.satp1_hi = s1 & 0xFFFFFFFF, s1 >> 32
        m.satp2_lo, m.satp2_hi = s2s & 0xFFFFFFFF, s2s >> 32
        m.desc = vm.make_desc(engine=vm.ENGINE_MCU, access=vm.ACCESS_READ)
        m.va_lo, m.va_hi = va & 0xFFFFFFFF, va >> 32
        m.write(vm.CMD, 1)
        self.assertTrue(m.done)
        self.assertEqual(m.gpa, 0x40234)
        self.assertEqual(m.paddr, 0x90234)
        # Break stage-2 leaf for stage-1 table GPA 0x63000 -> stage-2 fault.
        mem.write64(0x53000 + 8 * 0x63, 0)
        m.write(vm.CMD, 1 << 2)  # flush all
        m.write(vm.CMD, 1)
        self.assertTrue(m.fault)
        self.assertEqual(m.fault_stage, 2)
        self.assertEqual(m.fault_code, vm.FAULT_INVALID_PTE)
        self.assertEqual(m.gpa, 0x63000 + 8 * 4)

    def test_scanout_formats_and_rejects(self):
        mem = vm.Memory()
        va = build_sv48(mem, 0x30000, 0x28000,
                        vm.PTE_V | vm.PTE_R | vm.PTE_A) & ~0xFFF
        m = vm.VaiommuModel(mem)
        m.ctl = 1 | 8
        s = vm.make_satp(9, 0x30000)
        m.satp1_lo, m.satp1_hi = s & 0xFFFFFFFF, s >> 32
        m.va_lo, m.va_hi = va & 0xFFFFFFFF, va >> 32
        for fmt in range(4):
            m.cfg = fmt
            m.range = 1
            m.write(vm.CMD, 2)
            self.assertTrue(m.scanout_done, f"format {fmt}")
            self.assertEqual(m.paddr, 0x28000)
            self.assertEqual(len(m.scan_beats), 1)
            self.assertEqual(m.scan_beats[0]["hpa"], 0x28000)
            self.assertEqual(m.scan_beats[0]["gpa"], 0x28000)
            self.assertEqual(m.scan_beats[0]["page"], 0)
            self.assertTrue(m.scan_beats[0]["last"])
            self.assertEqual(m.scan_beats[0]["data"],
                             mem.read_line(0x28000))
        for cfg, rng, want in (
            (4, 1, vm.FAULT_SCANOUT_FORMAT),
            (1 << 4, 1, vm.FAULT_SCANOUT_FEATURE),
            (1 << 8, 1, vm.FAULT_BAD_DESC),
            (0, 0, vm.FAULT_BAD_RANGE),
        ):
            m.cfg = cfg
            m.range = rng
            m.write(vm.CMD, 2)
            self.assertTrue(m.fault)
            self.assertEqual(m.fault_code, want)

    def test_scanout_fault_page_two(self):
        mem = vm.Memory()
        l3, l2, l1, l0 = 0x30000, 0x31000, 0x32000, 0x33000
        va = (5 << 39) | (2 << 30) | (3 << 21) | (4 << 12)
        for table, idx, nxt in ((l3, 5, l2), (l2, 2, l1), (l1, 3, l0)):
            mem.write64(table + 8 * idx, vm.make_pte(nxt, vm.PTE_V))
        mem.write64(l0 + 8 * 4, vm.make_pte(0x28000, vm.PTE_V | vm.PTE_R |
                                            vm.PTE_A))
        mem.write64(l0 + 8 * 5, 0)
        m = vm.VaiommuModel(mem)
        m.ctl = 1 | 8
        s = vm.make_satp(9, l3)
        m.satp1_lo, m.satp1_hi = s & 0xFFFFFFFF, s >> 32
        m.va_lo, m.va_hi = va & 0xFFFFFFFF, va >> 32
        m.cfg = 0
        m.range = 2
        m.write(vm.CMD, 2)
        self.assertTrue(m.fault)
        self.assertEqual(m.fault_code, vm.FAULT_INVALID_PTE)
        self.assertEqual(len(m.scan_beats), 1)
        self.assertEqual(m.scan_beats[0]["hpa"], 0x28000)
        self.assertEqual(m.scan_beats[0]["page"], 0)
        self.assertFalse(m.scan_beats[0]["last"])
        self.assertEqual(m.fault_code, vm.FAULT_INVALID_PTE)
        self.assertEqual(m.fault_stage, 1)
        self.assertEqual(m.translations, 1)


if __name__ == "__main__":
    unittest.main()
