"""Independent reference checks for the Batch-15 memory/MMU residual slice."""
from __future__ import annotations

import sys
import unittest

sys.path.insert(0, "tests")
from memres import run_shared_mmu_vai as res  # noqa: E402


class TestMemresReference(unittest.TestCase):
    def test_sv39_sv48_reference_walk_and_modes(self):
        img = bytes(res.build_image())
        s39 = res.make_satp(8, 0x10000, 1)
        s48 = res.make_satp(9, 0x20000, 1)
        self.assertEqual(res.ref_walk(img, s39, 0x40, False),
                         (False, 0x20040, 0))
        self.assertEqual(res.ref_walk(img, s48, 0x40, False),
                         (False, 0x40040, 0))
        # High-half canonical Sv48 mapping.
        hi = res.make_satp(9, 0x30000, 2)
        self.assertEqual(res.ref_walk(img, hi, 0xFFFFFFFFFFFFF040, False),
                         (False, 0x50040, 0))
        # Non-canonical high-bit pattern and unsupported MODE.
        self.assertEqual(res.ref_walk(img, hi, 0x0000800000000040, False),
                         (True, None, 1))
        self.assertEqual(res.ref_walk(img, res.make_satp(7, 0x10000, 1),
                                      0x40, False), (True, None, 6))
        # Misaligned 2 MiB leaf and read-only permission reject.
        self.assertEqual(res.ref_walk(img, res.make_satp(9, 0xF0000, 5),
                                      0x40, False), (True, None, 5))
        self.assertEqual(res.ref_walk(img, res.make_satp(8, 0x80000, 10),
                                      (11 << 30) | (12 << 21) |
                                      (13 << 12) | 0x10, True),
                         (True, None, 3))
        # A/D missing faults loudly in the reference model.
        self.assertEqual(res.ref_walk(img, res.make_satp(8, 0x60000, 7),
                                      (5 << 30) | (6 << 21) | (7 << 12) |
                                      0x88, False), (True, None, 7))

    def test_atspri_model_translate_control_and_default_off(self):
        sys.path.insert(0, "tests/vaiommu")
        import atspri_model as am
        m = am.AtsPriModel()
        m.host_write(am.CTL, 1 | (1 << 7) | (1 << 4))
        self.assertEqual(m.read(am.CTL), 1 | (1 << 7) | (1 << 4))
        m.host_write(am.CTL, 1 | (1 << 7) | (7 << 4))
        m.host_write(am.DESC, am.make_desc())
        m.host_write(am.RANGE_TIMEOUT, am.make_range_timeout())
        m.host_write(am.DOORBELL, 1)
        self.assertEqual(m.last_fault["code"], am.FAULT_BAD_DESC)
        # Default control (bit7 clear) keeps legacy descriptor acceptance.
        m2 = am.AtsPriModel()
        m2.host_write(am.CTL, 1)
        m2.host_write(am.DESC, am.make_desc())
        m2.host_write(am.RANGE_TIMEOUT, am.make_range_timeout())
        m2.host_write(am.DOORBELL, 1)
        for _ in range(4):
            m2.tick(None, 0)
        self.assertEqual(len(m2.resp_log), 1)
        self.assertEqual(m2.resp_log[0]["responseCode"], am.RESP_SUCCESS)
        self.assertEqual(m2.resp_log[0]["paddr"], 0)
        self.assertEqual(m2.resp_log[0]["faultCode"], 0)


if __name__ == "__main__":
    unittest.main()
