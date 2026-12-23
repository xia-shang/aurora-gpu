#!/usr/bin/env python3
"""Unit tests for the independent multi-ring CQ DMA model."""
import struct
import unittest
from multi_ring_cq import (MultiRingCqModel, CAP, CAP_VALUE, CTL, STATUS,
                           FAULTS, LAST_FAULT, FAULT_ADDR_LO, FAULT_DATA,
                           RING_SEL, RING_BASE_LO, RING_BASE_HI, RING_CFG,
                           RING_STATE, SG_ADDR_LO, SG_CTL)


def put_entry(m, addr, ring, words, src, irq=False, abort=False):
    w0 = ring | (words << 8) | ((1 if irq else 0) << 16) | \
         ((1 if abort else 0) << 17)
    m.wr32(addr, w0)
    m.wr32(addr + 4, 0)
    m.wr32(addr + 8, src)
    m.wr32(addr + 12, 0)
    for i in range(4, 8):
        m.wr32(addr + 4 * i, 0)


class TestMultiRingCq(unittest.TestCase):
    def setUp(self):
        self.m = MultiRingCqModel()
        for i in range(64):
            self.m.wr32(0x60000 + 4 * i, 0xA5000000 + i)

    def cfg_ring(self, ring, base, size):
        self.m.write(RING_SEL, ring)
        self.m.write(RING_BASE_LO, base)
        self.m.write(RING_BASE_HI, 0)
        self.m.write(RING_CFG, size)

    def test_defaults_and_control_matrix(self):
        m = self.m
        self.assertEqual(m.read(CAP), CAP_VALUE)
        self.assertEqual(m.read(CTL), 0)
        self.assertEqual(m.read(STATUS), 0)
        self.assertEqual(m.read(RING_STATE), 0)
        m.write(CTL, 0x100)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, 1)
        self.assertEqual(m.read(FAULTS), 1)
        m.write(CTL, 0x5)
        self.assertEqual(m.read(FAULTS), 1)
        self.assertEqual(m.read(LAST_FAULT), 0)
        m.write(RING_SEL, 4)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, 1)
        self.assertEqual(m.read(RING_SEL), 0)
        # disabled submit loud fault
        m.write(SG_ADDR_LO, 0x70000)
        m.write(SG_CTL, 0)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, 3)
        m.write(CTL, 0x4)
        m.write(SG_CTL, 1)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, 8)

    def test_independent_rings_order_irq_abort_and_isolation(self):
        m = self.m
        self.cfg_ring(0, 0x80000, 0x100)
        self.cfg_ring(1, 0x81000, 0x100)
        self.cfg_ring(2, 0x82000, 0x100)
        m.write(CTL, 3)
        put_entry(m, 0x70000, 0, 2, 0x60000, irq=True)
        put_entry(m, 0x70020, 1, 4, 0x60010, irq=True)
        put_entry(m, 0x70040, 0, 1, 0x60020, abort=True)
        put_entry(m, 0x70060, 2, 1, 0x60030, irq=True)
        m.write(SG_ADDR_LO, 0x70000)
        m.write(SG_CTL, 4)
        self.assertTrue(m.aborted)
        self.assertFalse(m.done)
        self.assertEqual(m.tail[0], 12)
        self.assertEqual(m.count[0], 2)
        self.assertEqual(m.tail[1], 16)
        self.assertEqual(m.tail[2], 0)  # entry after abort not executed
        self.assertTrue(m.irq[0] and m.irq[1] and not m.irq[2])
        self.assertEqual(m.status_word() & (1 << 8), 1 << 8)
        self.assertEqual(m.status_word() & (1 << 9), 1 << 9)
        self.assertEqual(m.rd32(0x80000), 0xA5000000)
        self.assertEqual(m.rd32(0x80004), 0xA5000001)
        self.assertEqual(m.rd32(0x80008), 0xA5000008)
        self.assertEqual(m.rd32(0x8100C), 0xA5000007)
        # Wipe ring 0 isolation; ring 1 state/data preserved.
        m.write(RING_SEL, 0)
        m.write(CTL, 0x23)
        self.assertEqual(m.tail[0], 0)
        self.assertEqual(m.tail[1], 16)
        self.assertEqual(m.count[1], 1)
        self.assertEqual(m.rd32(0x81000), 0xA5000004)
        # Malformed SG address faults loudly, then fault latch rejects the
        # next submit even with a valid address until cleared.
        m.write(SG_ADDR_LO, 0x70041)
        m.write(SG_CTL, 1)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, 3)
        m.write(SG_ADDR_LO, 0x70040)
        m.write(SG_CTL, 1)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, 11)
        m.write(CTL, 0x5)
        m.write(CTL, 0x8)

    def test_overflow_and_bad_entries(self):
        m = self.m
        self.cfg_ring(0, 0x80000, 64)
        m.write(CTL, 3)
        for e in range(3):
            put_entry(m, 0x70000 + e * 32, 0, 8, 0x60000)
        m.write(SG_ADDR_LO, 0x70000)
        m.write(SG_CTL, 3)
        self.assertEqual(m.count[0], 2)
        self.assertEqual(m.tail[0], 64)
        self.assertTrue(m.full[0])
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, 6)
        self.assertEqual(m.read(STATUS) & (1 << 12), 1 << 12)
        # bad ring config / entry / source faults.
        m.write(CTL, 0x5)
        m.write(RING_SEL, 1)
        m.write(RING_BASE_LO, 0x81001)
        m.write(RING_CFG, 0x100)
        put_entry(m, 0x71000, 1, 1, 0x60000)
        m.write(SG_ADDR_LO, 0x71000)
        m.write(SG_CTL, 1)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, 2)
        m.write(CTL, 0x5)
        m.write(RING_SEL, 2)
        m.write(RING_BASE_LO, 0x82000)
        m.write(RING_CFG, 0x100)
        put_entry(m, 0x72000, 2, 9, 0x60000)
        m.write(SG_ADDR_LO, 0x72000)
        m.write(SG_CTL, 1)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, 4)
        m.write(CTL, 0x5)
        put_entry(m, 0x72000, 2, 1, 0x60002)
        m.write(SG_CTL, 1)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, 5)
        self.assertEqual(m.read(RING_STATE), 0)
        # reset engine clears all config/evidence.
        m.write(CTL, 0x80)
        self.assertEqual(m.read(STATUS), 0)
        self.assertEqual(m.read(FAULTS), 0)
        self.assertEqual(m.read(RING_SEL), 0)
        self.assertEqual(m.tail, [0] * 4)


if __name__ == "__main__":
    unittest.main()
