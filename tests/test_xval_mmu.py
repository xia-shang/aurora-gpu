# SPDX-License-Identifier: Apache-2.0
"""Batch 14 X3: combined MMU/IOMMU/ATS/driver-VM fault matrix tests."""

from __future__ import annotations

import random
import unittest

from tests.xval.mmu_model import (
    CombinedMmuModel,
    DMA_MMU_UNSUPPORTED,
    SCANOUT_UNSUPPORTED,
    UnsupportedCombination,
    VA48_UNSUPPORTED,
)
from atspr.model import SCOPE_ASID, SCOPE_GLOBAL, SCOPE_VA, SCOPE_VMID
from test_iommu_model import translate_iommu, parse_pasid_table
from test_mmu_model import make_satp
from test_two_stage_mmu_model import translate_two_stage


class CombinedMmuModelTests(unittest.TestCase):
    def test_combined_fault_recovery_matrix(self):
        m = CombinedMmuModel()
        r = m.run_combined_matrix()
        # Nested two-stage graphics read + driver VM binding to HPA.
        self.assertEqual(r["nested_read"],
                         dict(pa=0x80000, hit=False, fault=False, code=0,
                              stage=0))
        self.assertEqual(r["nested_data"], 0xB0000000)
        # Readonly stage-1 leaf write permission fault.
        self.assertTrue(r["nested_ro_write"]["fault"])
        self.assertEqual(r["nested_ro_write"]["code"], 3)
        self.assertEqual(r["nested_ro_write"]["stage"], 1)
        # Unbind invalid PTE fault -> repair + new read succeeds.
        self.assertTrue(r["unbound_read"]["fault"])
        self.assertEqual(r["unbound_read"]["code"], 2)
        self.assertEqual(r["unbound_read"]["stage"], 1)
        self.assertEqual(r["repaired_read"]["pa"], 0x80000)
        # Stage-2 leaf remap changes the HPA; PRGI invalidation flushes TLB.
        self.assertEqual(r["remapped_read"]["pa"], 0x81000)
        self.assertEqual(r["remapped_data"], 0xB00000FF)
        # Nested without stage 2 and bad stage-2 config reject loudly.
        self.assertEqual(r["nested_without_s2"]["code"], 12)
        self.assertEqual(r["nested_without_s2"]["stage"], 2)
        self.assertEqual(r["bad_s2_config"]["code"], 10)
        self.assertEqual(r["bad_s2_config"]["stage"], 2)
        # Device IOMMU: PASID 0 and PASID 1 have distinct roots/data.
        self.assertFalse(r["device_pasid0"]["fault"])
        self.assertEqual(r["device_pasid0"]["pa"], 0x41000)
        self.assertEqual(r["device_pasid0_data"], 0xA0000001)
        self.assertFalse(r["device_pasid1"]["fault"])
        self.assertEqual(r["device_pasid1"]["pa"], 0x70000)
        self.assertEqual(r["device_pasid1_data"], 0xC0000000)
        # Device fault matrix: unloaded table (code 9), non-canonical (1),
        # unmapped (2).
        self.assertEqual(r["device_unloaded"]["code"], 9)
        self.assertEqual(r["device_noncanonical"]["code"], 1)
        self.assertEqual(r["device_unmapped"]["code"], 2)
        # ATS/PRI PRG and PRGI completion + TLB invalidation.
        self.assertEqual(r["ats_prg"]["last"]["response"], 0)
        self.assertFalse(r["tlb_after_prgi"]["hit"])
        self.assertEqual(r["tlb_hits_before_prgi"], 1)
        self.assertEqual(r["ats_stale"]["stale_delta"], 1)
        self.assertEqual(r["ats_stale"]["pulses"], 0)
        self.assertEqual(r["ats_stale"]["last_comp"]["scope"], SCOPE_ASID)
        self.assertTrue(r["ats_stale"]["last_comp"]["stale"])
        # DTLB busy deferral and global invalidation complete cleanly.
        self.assertFalse(r["dtlb_asid"]["last"]["faulted"])
        self.assertEqual(r["dtlb_asid"]["last"]["scope"], SCOPE_ASID)
        self.assertEqual(r["dtlb_asid"]["epoch"], 1)
        self.assertFalse(r["dtlb_global"]["last"]["faulted"])
        self.assertEqual(r["dtlb_global"]["epoch"], 2)
        # Unsupported combinations reject loudly.
        self.assertTrue(r["scanout"]["rejected"])
        self.assertEqual(r["scanout"]["code"], SCANOUT_UNSUPPORTED)
        self.assertEqual(r["va48"]["code"], VA48_UNSUPPORTED)
        self.assertEqual(r["dma_translate"]["code"], DMA_MMU_UNSUPPORTED)
        # Final recovery read after repair + DTLB flush.
        self.assertFalse(r["recovered_read"]["fault"])
        self.assertEqual(r["recovered_read"]["pa"], 0x81000)
        self.assertEqual(r["driver"]["binds"], 3)
        self.assertEqual(r["driver"]["unbinds"], 1)
        self.assertEqual(r["counters"]["tlb_hits"], 1)
        self.assertGreaterEqual(r["counters"]["tlb_invalidations"], 4)

    def test_dtlb_timeout_retry_exhausted_fault(self):
        m = CombinedMmuModel()
        r = m.dtlb_invalidate(scope=SCOPE_ASID, asid=9, timeout=3,
                              retries=1, ack=False)
        self.assertTrue(r["last"]["faulted"])
        self.assertEqual(r["last_fault_code"], 5)  # FAULT_RETRY_EXHAUSTED
        self.assertEqual(r["timeouts"], 2)
        self.assertTrue(r["irq"])

    def test_ats_prgi_all_scopes_and_negative_descriptor(self):
        m = CombinedMmuModel()
        for scope, kwargs in (
                (SCOPE_GLOBAL, {}),
                (SCOPE_VMID, {"vmid": 0x22}),
                (SCOPE_ASID, {"asid": 0x15}),
                (SCOPE_VA, {"asid": 7, "vmid": 0x33, "va": 0x40000000,
                            "pages": 2})):
            r = m.ats_prgi(scope=scope, **kwargs)
            self.assertFalse(r["last"]["stale"])
            self.assertFalse(r["last"]["faulted"])
            self.assertEqual(r["last"]["scope"], scope)
        # Malformed PRG descriptor: bad access permission rejected with
        # precise fault, no completion queued.
        before = m.ats.completed
        bad = m.ats_prg(access=2, perm=0b1001)  # exec without X
        self.assertEqual(bad["completed"], before)
        self.assertEqual(m.ats.last_fault["code"], 9)

    def test_driver_vm_bind_unbind_and_readonly(self):
        m = CombinedMmuModel()
        m.driver_vm_bind(m.VA, m.GPA, 1, readonly=False)
        r = m.graphic_translate(m.VA, write=True, nested=True)
        self.assertFalse(r["fault"])
        self.assertEqual(r["pa"], 0x80000)
        m.driver_vm_bind(m.VA, m.GPA, 1, readonly=True)
        r = m.graphic_translate(m.VA, write=True, nested=True)
        self.assertTrue(r["fault"])
        self.assertEqual(r["code"], 3)
        self.assertTrue(m.driver_vm_unbind(m.VA))
        self.assertFalse(m.driver_vm_unbind(m.VA))
        r = m.graphic_translate(m.VA, nested=True)
        self.assertEqual(r["code"], 2)

    def test_negative_unbind_and_scanout(self):
        m = CombinedMmuModel()
        with self.assertRaises(UnsupportedCombination) as ctx:
            m.scanout_translate(m.VA)
        self.assertEqual(ctx.exception.code, SCANOUT_UNSUPPORTED)
        with self.assertRaises(UnsupportedCombination) as ctx:
            m.va48_translate(1 << 40)
        self.assertEqual(ctx.exception.code, VA48_UNSUPPORTED)
        with self.assertRaises(UnsupportedCombination) as ctx:
            m.dma_translate(0x4000)
        self.assertEqual(ctx.exception.code, DMA_MMU_UNSUPPORTED)
        # Invalid driver bind geometry is a loud driver fault.
        with self.assertRaises(ValueError):
            m.driver_vm_bind(0x40000001, m.GPA, 1)
        self.assertEqual(m.driver.faults, 1)
        self.assertEqual(m.last_fault["code"], 5)

    def test_seeded_random_against_component_models(self):
        rng = random.Random(0x4D4D55)
        m = CombinedMmuModel()
        s1 = make_satp(m.S1_ROOT, asid=1)
        s2 = make_satp(m.S2_ROOT, asid=2)
        table = parse_pasid_table(m.mem, m.PASID_TABLE, 8)
        for _ in range(120):
            mode = rng.randrange(3)
            if mode == 0:
                readonly = rng.random() < 0.5
                m.driver_vm_bind(m.VA, m.GPA, 1, readonly=readonly)
                write = rng.random() < 0.5
                nested = rng.random() < 0.85
                got = m.graphic_translate(m.VA, write=write, nested=nested)
                pa, gpa, fault, code, stage = translate_two_stage(
                    m.mem, s1, True, True, s2, m.VA, write=write,
                    user=False, sum_=True, nested=nested)
                self.assertEqual(got["fault"], bool(fault))
                if not fault:
                    self.assertEqual(got["pa"], pa)
                else:
                    self.assertEqual(got["code"], code)
                    self.assertEqual(got["stage"], stage)
            elif mode == 1:
                pasid = rng.randrange(2)
                iova = rng.choice((m.VA, m.VA + 0x1000, 0x1200,
                                   0x40005000, (1 << 39) + 0x1000))
                write = rng.random() < 0.5
                got = m.device_translate(pasid=pasid, iova=iova,
                                         write=write)
                pa, fault, code = translate_iommu(
                    m.mem, table, True, True, pasid, iova, write=write)
                self.assertEqual(got["fault"], bool(fault))
                if not fault:
                    self.assertEqual(got["pa"], pa)
                else:
                    self.assertEqual(got["code"], code)
            else:
                scope = rng.choice((SCOPE_GLOBAL, SCOPE_VMID, SCOPE_ASID))
                if scope == SCOPE_GLOBAL:
                    r = m.ats_prgi(scope=SCOPE_GLOBAL)
                elif scope == SCOPE_VMID:
                    r = m.ats_prgi(scope=SCOPE_VMID, vmid=rng.randrange(32))
                else:
                    r = m.ats_prgi(scope=SCOPE_ASID,
                                   asid=rng.randrange(32))
                self.assertFalse(r["last"]["faulted"])


if __name__ == "__main__":
    unittest.main()
