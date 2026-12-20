"""Model/unit tests for the opt-in A5d.2 graphics/compute overlap contract."""

from __future__ import annotations

import unittest

import overlap as ov


class TestOverlapModel(unittest.TestCase):
    def test_default_serial_is_non_overlapping(self):
        m = ov.make_scenario(enabled=False)
        steps = m.run_overlap()
        self.assertGreater(steps, 0)
        self.assertEqual(m.parks, 0)
        self.assertEqual(m.overlap_cycles, 0)
        self.assertEqual(m.braid_retired, 0)
        gfx, cmp = m.queues
        self.assertEqual(gfx.fence_ack, 0x101)
        self.assertEqual(cmp.fence_ack, 0x202)
        self.assertEqual(gfx.head, 0x10)
        self.assertEqual(cmp.head, 0x20)
        self.assertEqual(gfx.fault, 0)
        self.assertEqual(cmp.fault, 0)

    def test_overlap_braids_compute_before_graphics_fence(self):
        m = ov.make_scenario(enabled=True)
        m.run_overlap()
        gfx, cmp = m.queues
        self.assertEqual(m.parks, 1)
        self.assertGreater(m.overlap_cycles, 0)
        self.assertEqual(m.braid_retired, 2)
        self.assertEqual(m.last_park_ctx, 1)
        self.assertEqual(m.last_park_opcode, 2)
        # Independent fences and heads both progress.
        self.assertEqual(gfx.head, 0x10)
        self.assertEqual(gfx.fence_ack, 0x101)
        self.assertEqual(cmp.head, 0x20)
        self.assertEqual(cmp.fence_ack, 0x202)
        self.assertEqual(gfx.fault, 0)
        self.assertEqual(cmp.fault, 0)

    def test_same_line_write_hazard_faults_both_heads_preserved(self):
        m = ov.make_scenario(enabled=True, hazard=True)
        m.run_overlap()
        gfx, cmp = m.queues
        self.assertEqual(m.hazards, 1)
        self.assertEqual(m.fault, ov.FAULT_OVERLAP)
        self.assertEqual(gfx.fault, ov.FAULT_OVERLAP)
        self.assertEqual(cmp.fault, ov.FAULT_OVERLAP)
        # Both fault at their current commands: heads do not advance.
        self.assertEqual(gfx.head, 0)
        self.assertEqual(cmp.head, 0)
        self.assertEqual(gfx.fence_ack, 0)
        self.assertEqual(cmp.fence_ack, 0)
        self.assertIsNone(m.parked)

    def test_disjoint_ranges_complete_without_hazard(self):
        m = ov.make_scenario(enabled=True, hazard=False)
        m.run_overlap()
        self.assertEqual(m.hazards, 0)
        self.assertEqual(m.fault, 0)

    def test_control_rejects_reserved_and_busy_writes(self):
        m = ov.OverlapModel()
        self.assertFalse(m.validate_ctl(0x4, busy=False))
        self.assertEqual(m.rejects, 1)
        self.assertEqual(m.last_reject, ov.REJECT_RESERVED_CTL)
        self.assertEqual(m.fault, ov.FAULT_OVERLAP)
        self.assertFalse(m.enabled)
        self.assertFalse(m.validate_ctl(0x1, busy=True))
        self.assertEqual(m.rejects, 2)
        self.assertEqual(m.last_reject, ov.REJECT_BUSY)
        self.assertFalse(m.enabled)
        self.assertTrue(m.validate_ctl(0x1, busy=False))
        self.assertTrue(m.enabled)
        m.write_ro()
        self.assertEqual(m.last_reject, ov.REJECT_READONLY)

    def test_shared_context_engine_classes_are_distinct(self):
        m = ov.make_scenario(enabled=True)
        gfx, cmp = m.queues
        self.assertTrue(m.graphics_like(gfx))
        self.assertFalse(m.graphics_like(cmp))
        self.assertTrue(m.compute_like(cmp))
        self.assertFalse(m.compute_like(gfx))


if __name__ == "__main__":
    unittest.main()
