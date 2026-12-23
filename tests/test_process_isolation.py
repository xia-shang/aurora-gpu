#!/usr/bin/env python3
"""Unit tests for bounded per-process domain/doorbell/MSI-X isolation."""
import struct
import unittest
import multi_vector_irq as mvm
import protected_doorbell as pdm
from process_isolation_model import ProcessDomainModel, ProcessDomainError

class TestProcessIsolationModel(unittest.TestCase):
    def setUp(self):
        self.m = ProcessDomainModel(bytearray(0x80000))

    def test_domain_windows_and_owner_generation(self):
        p = self.m.create_process(0xA1, 0x03, 0x0F, 0x24E0, 0x60,
                                  0x30000, 0x1000)
        self.assertEqual(self.m.mmio_access(p['pid'], 0x24E4, True, 0x55), 0)
        self.assertEqual(self.m.mmio_access(p['pid'], 0x24E4), 0x55)
        with self.assertRaises(ProcessDomainError):
            self.m.mmio_access(p['pid'], 0x2540)
        gen = self.m.arm_queue(p['pid'], 0, 0x40000, 0x100, 0xA1)
        self.assertEqual(gen, 1)
        with self.assertRaises(ProcessDomainError):
            self.m.arm_queue(p['pid'], 2, 0x41000, 0x100, 0xA1)
        with self.assertRaises(ProcessDomainError):
            self.m.arm_queue(p['pid'], 1, 0x41000, 0x100, 0xB2)
        r = self.m.doorbell(p['pid'], 0, gen, 0xA1, 0)
        self.assertEqual(r['reason'], 0)
        self.assertEqual(r['faults'], 0)
        r = self.m.doorbell(p['pid'], 0, (gen + 1) & 0xF, 0xA1, 0)
        self.assertEqual(r['reason'], pdm.REASON_STALE_GENERATION)
        with self.assertRaises(ProcessDomainError):
            self.m.doorbell(p['pid'], 0, gen, 0xB2, 0)
        # Fault isolation: a valid queue still accepts while fault latched.
        self.assertEqual(self.m.doorbell(p['pid'], 0, gen, 0xA1, 0)['reason'], 0)
        with self.assertRaises(ProcessDomainError):
            self.m.destroy_process(p['pid'], live_queues=1)
        self.m.destroy_process(p['pid'], live_queues=0)
        self.assertNotIn(p['pid'], self.m.procs)

    def test_multivector_routing_masking_coalescing_and_recovery(self):
        p = self.m.create_process(0xB2, 0x0F, 0x3F, 0, 0, 0x30000, 0x400)
        for q in (0, 1):
            self.m.arm_queue(p['pid'], q, 0x40000 + q * 0x100, 0x100, 0xB2)
        route = (0 << 0) | (2 << 3) | (4 << (3 * 8))
        info = self.m.msix_config(p['pid'], 0, 0x30004, 0x11111111,
                                  1, 1, 1, 1, route, 0)
        self.m.msix_config(p['pid'], 2, 0x30044, 0x22222222, 1, 0, 1, 0)
        self.m.msix_config(p['pid'], 4, 0x30084, 0x44444444, 1, 1, 1, 0)
        # q0 masked: two accepted doorbells coalesce into one pending bit.
        for tail in (0, 0x10):
            self.m.doorbell(p['pid'], 0, 1, 0xB2, tail)
        q = self.m.msix_query(p['pid'], 0)
        self.assertEqual(q['pending'], 1)
        self.assertEqual(q['delivered'], 0)
        # unmask vector 0 -> one delivery; ack then next event redelivers
        self.m.msix_config(p['pid'], 0, 0x30004, 0x11111111, 1, 0, 1)
        self.assertEqual(self.m.msix_query(p['pid'], 0)['delivered'], 1)
        self.m.msix_ack(p['pid'], 0, 1)
        self.m.doorbell(p['pid'], 0, 1, 0xB2, 0x20)
        self.assertEqual(self.m.msix_query(p['pid'], 0)['delivered'], 2)
        self.assertEqual(struct.unpack_from('<I', self.m.hw.mem, 0x30004)[0],
                         0x11111111)
        # q1 routes to vector 2 and delivers independently.
        self.m.doorbell(p['pid'], 1, 1, 0xB2, 0)
        self.assertEqual(self.m.msix_query(p['pid'], 2)['delivered'], 1)
        self.assertEqual(struct.unpack_from('<I', self.m.hw.mem, 0x30044)[0],
                         0x22222222)
        # Fault source routes to vector 4; masked fault coalesces, loud reject,
        # clear/recover and unmask delivers one fault event.
        self.m.doorbell(p['pid'], 1, 2, 0xB2, 0)  # stale generation fault
        self.assertEqual(self.m.msix_query(p['pid'], 4)['pending'] & (1 << 4), 1 << 4)
        self.assertEqual(self.m.msix_query(p['pid'], 4)['delivered'], 0)
        self.m.msix_config(p['pid'], 4, 0x30084, 0x44444444, 1, 0, 1)
        self.assertEqual(self.m.msix_query(p['pid'], 4)['delivered'], 1)
        self.assertEqual(struct.unpack_from('<I', self.m.hw.mem, 0x30084)[0],
                         0x44444444)
        self.m.msix_config(p['pid'], 0, 0x30004, 0x11111111, 1, 0, 1,
                           clear_fault=1)
        self.assertEqual(self.m.hw.faults > 0, True)
        r = self.m.doorbell(p['pid'], 1, 1, 0xB2, 0x10)
        self.assertEqual(r['reason'], 0)

    def test_negative_vector_and_aperture_matrix(self):
        p = self.m.create_process(0xC3, 0x03, 0x05, 0x24E0, 0x60,
                                  0x30000, 0x200)
        with self.assertRaises(ProcessDomainError):
            self.m.msix_config(p['pid'], 3, 0x30000, 0, 1, 0, 1)
        with self.assertRaises(ProcessDomainError):
            self.m.msix_config(p['pid'], 0, 0x40000, 0, 1, 0, 1)
        with self.assertRaises(ProcessDomainError):
            self.m.msix_config(p['pid'], 0, 0x30002, 0, 1, 0, 1)
        with self.assertRaises(ProcessDomainError):
            self.m.msix_config(p['pid'], 8, 0x30000, 0, 1, 0, 1)
        with self.assertRaises(ProcessDomainError):
            self.m.msix_config(p['pid'], 0, 0x30000, 0, 1, 0, 1,
                               src_route=1 << 30)
        with self.assertRaises(ProcessDomainError):
            self.m.msix_config(p['pid'], 0, 0x30000, 0, 1, 0, 1,
                               src_mask=1 << 10)
        with self.assertRaises(ProcessDomainError):
            self.m.create_process(0, 1, 1)
        with self.assertRaises(ProcessDomainError):
            self.m.create_process(1, 0, 1)
        with self.assertRaises(ProcessDomainError):
            self.m.create_process(1, 1, 1, mmio_size=8, mmio_base=0x10000 - 4)
        # Invalid target address is rejected loudly by the process window.
        with self.assertRaises(ProcessDomainError):
            self.m.msix_config(None, 0, 0, 0, 1, 0, 1)

if __name__ == "__main__":
    unittest.main()
