"""Model tests for the A2h.2 bounded multi-vector message interrupt table.

Covers reset defaults, vector/source configuration validation and loud
faults, per-queue doorbell/fault/external source routing, per-vector sticky
pending/W1C ack/delivered counters, mask/enable gating, deterministic
lowest-index delivery arbitration, busy-write rejection and shared-master
arbitration with the legacy A2h single-vector window.
"""
from __future__ import annotations

import struct
import unittest

import multi_vector_irq as mv
import protected_doorbell as pdm


class TestMultiVectorIrqModel(unittest.TestCase):
    def setUp(self):
        self.mem = bytearray(0x80000)
        # Sentinel words around the message targets.
        for v in range(8):
            base = 0x30000 + v * 0x40
            for off in range(0, 0x40, 4):
                struct.pack_into("<I", self.mem, base + off,
                                 0x5A5A0000 | (v << 8) | off)
        self.m = mv.MultiVectorDoorbellModel(self.mem)

    def configure_vector(self, v, addr, data):
        self.m.write(mv.MV_VEC_SEL, v)
        self.m.write(mv.MV_VEC_ADDR_LO, addr)
        self.m.write(mv.MV_VEC_ADDR_HI, 0)
        self.m.write(mv.MV_VEC_DATA, data)

    def enable_vectors(self, bits):
        self.m.write(mv.MV_VEC_ENABLE, bits)

    def configure_queue(self, q, base, size, owner, engine):
        self.m.write(pdm.Q_SEL, q)
        self.m.write(pdm.Q_BASE_LO, base)
        self.m.write(pdm.Q_SIZE, size)
        self.m.write(pdm.Q_OWNER, owner)
        self.m.write(pdm.Q_ATTR, engine)
        self.m.write(pdm.Q_ARM, 1)
        self.m.write(pdm.Q_SEL, q)
        return (self.m.read(pdm.Q_STATE) >> 4) & 0xF

    def doorbell(self, qid, gen, owner, tail):
        word = ((qid & 0xF) | ((gen & 0xF) << 4) |
                ((owner & 0xFF) << 8) | ((tail & 0xFFFF) << 16))
        self.m.write(pdm.DB_RING, word)
        return word

    def route_word(self, mapping):
        route = 0
        for source, vec in mapping.items():
            route |= (vec & 7) << (3 * source)
        return route

    def decode_mv_fault(self, word):
        return (word & 0xFF, (word >> 8) & 0xFF,
                (word >> 16) & 0xFF, (word >> 24) & 0xFF)

    def test_defaults_and_legacy_preserved(self):
        self.assertEqual(self.m.read(mv.MV_CAP), mv.MV_CAP_VALUE)
        self.assertEqual(self.m.read(mv.MV_CTL), 0)
        self.assertEqual(self.m.read(mv.MV_STATUS), 0)
        self.assertEqual(self.m.read(mv.MV_VEC_SEL), 0)
        self.assertEqual(self.m.read(mv.MV_VEC_ENABLE), 0)
        self.assertEqual(self.m.read(mv.MV_VEC_MASK), 0xFF)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0)
        self.assertEqual(self.m.read(mv.MV_VEC_STATE), 2)  # masked only
        self.assertEqual(self.m.read(mv.MV_SRC_ROUTE), 0)
        self.assertEqual(self.m.read(mv.MV_SRC_MASK), 0x3FF)
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 0)
        self.assertEqual(self.m.read(mv.MV_LAST_VEC), 0)
        self.assertEqual(self.m.read(mv.MV_LAST_SOURCE), 0)
        self.assertEqual(self.m.read(mv.MV_RESERVED), 0)
        # Legacy A2h defaults are still exact.
        self.assertEqual(self.m.read(pdm.CAP), pdm.CAP_VALUE)
        self.assertEqual(self.m.read(pdm.CTL), 0)
        self.assertEqual(self.m.read(pdm.MSI_MASK), 3)
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 0)
        self.assertFalse(self.m.busy)
        self.assertFalse(self.m.mv_busy)
        # Writes to reserved/read-only rows do not mutate state or fault.
        self.m.write(mv.MV_RESERVED, 0xFFFFFFFF)
        self.assertEqual(self.m.read(mv.MV_RESERVED), 0)
        self.assertEqual(self.m.read(mv.MV_FAULTS), 0)

    def test_config_validation_and_loud_faults(self):
        # Reserved CTL bits and W1P clear preserving cumulative faults.
        self.m.write(mv.MV_CTL, 4)
        self.assertEqual(self.decode_mv_fault(self.m.read(mv.MV_LAST_FAULT)),
                         (mv.MV_FAULT_CONFIG, mv.MV_SOURCE, 0xFF,
                          mv.MV_RESERVED_BITS))
        self.assertEqual(self.m.read(mv.MV_FAULT_DATA), 4)
        self.m.write(mv.MV_CTL, 2)
        self.assertEqual(self.m.read(mv.MV_STATUS) & (1 << 5), 0)
        self.assertEqual(self.m.read(mv.MV_LAST_FAULT), 0)
        self.assertEqual(self.m.read(mv.MV_FAULTS), 1)
        # Invalid vector selector keeps the old selection.
        for bad in (8, 0x10, 0xFFFFFFFF):
            self.m.write(mv.MV_VEC_SEL, bad)
            self.assertEqual(
                self.decode_mv_fault(self.m.read(mv.MV_LAST_FAULT)),
                (mv.MV_FAULT_CONFIG, mv.MV_SOURCE, bad & 0xFF,
                 mv.MV_BAD_VECTOR))
            self.m.write(mv.MV_CTL, 2)
        self.assertEqual(self.m.read(mv.MV_VEC_SEL), 0)
        # Vector target validation (zero/unaligned/range/high word).
        self.m.write(mv.MV_VEC_SEL, 2)
        for bad in (0, 0x30002, 0x10000000, 0x10000004):
            self.m.write(mv.MV_VEC_ADDR_LO, bad)
            self.assertEqual(
                self.decode_mv_fault(self.m.read(mv.MV_LAST_FAULT)),
                (mv.MV_FAULT_CONFIG, mv.MV_SOURCE, 2,
                 mv.MV_BAD_ADDRESS))
            self.assertEqual(self.m.read(mv.MV_FAULT_ADDR_LO), bad)
            self.m.write(mv.MV_CTL, 2)
        self.assertEqual(self.m.read(mv.MV_VEC_ADDR_LO), 0)
        self.m.write(mv.MV_VEC_ADDR_LO, 0x30004)
        self.m.write(mv.MV_VEC_ADDR_HI, 1)
        self.assertEqual(
            self.decode_mv_fault(self.m.read(mv.MV_LAST_FAULT))[3],
            mv.MV_BAD_ADDRESS)
        self.assertEqual(self.m.read(mv.MV_FAULT_ADDR_HI), 1)
        self.assertEqual(self.m.read(mv.MV_VEC_ADDR_HI), 0)
        self.m.write(mv.MV_CTL, 2)
        # Enabling a vector without a valid target rejects the whole mask.
        self.m.write(mv.MV_VEC_SEL, 0)
        self.m.write(mv.MV_VEC_ADDR_LO, 0x30040)
        self.m.write(mv.MV_VEC_ENABLE, 0x3)
        self.assertEqual(
            self.decode_mv_fault(self.m.read(mv.MV_LAST_FAULT)),
            (mv.MV_FAULT_CONFIG, mv.MV_SOURCE, 1,
             mv.MV_ENABLE_WITHOUT_ADDRESS))
        self.assertEqual(self.m.read(mv.MV_VEC_ENABLE), 0)
        self.m.write(mv.MV_CTL, 2)
        self.m.write(mv.MV_VEC_SEL, 1)
        self.m.write(mv.MV_VEC_ADDR_LO, 0x30044)
        self.enable_vectors(0x3)
        self.assertEqual(self.m.read(mv.MV_VEC_ENABLE), 0x3)
        # Reserved-bit controls reject and preserve prior configuration.
        for addr, word in (
            (mv.MV_VEC_MASK, 0x100),
            (mv.MV_VEC_ACK, 0x100),
            (mv.MV_VEC_ENABLE, 0x100),
            (mv.MV_SRC_ROUTE, 0x40000000),
            (mv.MV_SRC_MASK, 0x400),
        ):
            self.m.write(addr, word)
            self.assertEqual(
                self.decode_mv_fault(self.m.read(mv.MV_LAST_FAULT)),
                (mv.MV_FAULT_CONFIG, mv.MV_SOURCE, 0xFF,
                 mv.MV_RESERVED_BITS))
            self.m.write(mv.MV_CTL, 2)
        self.assertEqual(self.m.read(mv.MV_VEC_MASK), 0xFF)
        self.assertEqual(self.m.read(mv.MV_SRC_MASK), 0x3FF)

    def test_per_queue_fault_and_external_source_routing(self):
        targets = {0: 0x30004, 1: 0x30044, 2: 0x30084,
                   3: 0x300C4, 4: 0x30104}
        for v, addr in targets.items():
            self.configure_vector(v, addr, 0xA0000000 | v)
        # Route q0->v0, q1->v1, q2->v3, fault->v2, external->v4.
        self.m.write(mv.MV_SRC_ROUTE, self.route_word(
            {0: 0, 1: 1, 2: 3, mv.SOURCE_FAULT: 2,
             mv.SOURCE_EXTERNAL_IRQ: 4}))
        self.m.write(mv.MV_SRC_MASK, 0)
        self.enable_vectors(0x1F)
        self.m.write(mv.MV_VEC_MASK, 0)
        self.m.write(mv.MV_CTL, 1)
        self.m.write(mv.MV_VEC_SEL, 0)
        self.m.write(pdm.MSI_MASK, 3)
        self.m.write(pdm.CTL, 1)  # legacy doorbell only
        gen0 = self.configure_queue(0, 0x40000, 0x100, 0xA1, 2)
        gen1 = self.configure_queue(1, 0x41000, 0x200, 0xB2, 1)
        gen2 = self.configure_queue(2, 0x42000, 0x100, 0xC3, 0)

        # q0 -> vector 0, exact word update, neighbors untouched.
        self.doorbell(0, gen0, 0xA1, 0x40)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_VEC_DELIVERED), 1)
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 1)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0x01)
        self.assertEqual(self.m.read(mv.MV_VEC_STATE) & 0xF, 0xD)
        self.assertEqual(self.m.read(mv.MV_LAST_VEC), 0x08)
        self.assertEqual(self.m.read(mv.MV_LAST_SOURCE),
                         (1 << 16) | (0 << 8) | 0)
        self.assertEqual(self.m.read_word(targets[0]), 0xA0000000)
        self.assertEqual(self.m.read_word(targets[0] - 4),
                         0x5A5A0000 | (0 << 8) | 0x00)
        self.assertEqual(self.m.read_word(targets[0] + 4),
                         0x5A5A0000 | (0 << 8) | 0x08)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING) & 1, 1)
        # Coalesces before ack; ack clears pending/sent.
        self.doorbell(0, gen0, 0xA1, 0x60)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 1)
        self.m.write(mv.MV_VEC_ACK, 0x01)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0)
        self.assertEqual(self.m.read(mv.MV_VEC_STATE) & 0xF, 0x1)
        self.m.write(mv.MV_VEC_SEL, 0)
        self.assertEqual(self.m.read(mv.MV_VEC_DELIVERED), 1)

        # q1 -> vector 1.
        self.doorbell(1, gen1, 0xB2, 0x80)
        self.m.settle()
        self.assertEqual(self.m.read_word(targets[1]), 0xA0000001)
        self.assertEqual(self.m.read(mv.MV_LAST_VEC), 0x09)
        self.m.write(mv.MV_VEC_ACK, 0x02)
        # q2 -> vector 3.
        self.doorbell(2, gen2, 0xC3, 0x20)
        self.m.settle()
        self.assertEqual(self.m.read_word(targets[3]), 0xA0000003)
        self.assertEqual(self.m.read(mv.MV_LAST_VEC), 0x0B)
        self.m.write(mv.MV_VEC_ACK, 0x08)

        # Legacy doorbell fault -> multi-vector fault source -> vector 2.
        faults_before = self.m.read(pdm.FAULTS)
        self.doorbell(1, gen1, 0x00, 0x80)
        self.m.settle()
        self.assertEqual(self.m.read(pdm.FAULTS), faults_before + 1)
        self.assertEqual(self.m.read_word(targets[2]), 0xA0000002)
        self.assertEqual(self.m.read(mv.MV_LAST_VEC), 0x0A)
        self.assertEqual(self.m.read(mv.MV_LAST_SOURCE),
                         (1 << 16) | (2 << 8) | mv.SOURCE_FAULT)
        self.m.write(mv.MV_VEC_ACK, 0x04)
        self.m.write(pdm.CTL, 5)

        # Multi-vector config fault also feeds the fault source.
        self.m.write(mv.MV_VEC_SEL, 8)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_FAULTS), 1)
        self.assertEqual(self.m.read_word(targets[2]), 0xA0000002)
        self.m.write(mv.MV_CTL, 3)  # clear fault, keep enabled
        self.m.write(mv.MV_VEC_ACK, 0x04)

        # Rising external IRQ edge -> vector 4.
        self.m.ext_irq_rise()
        self.m.settle()
        self.assertEqual(self.m.read_word(targets[4]), 0xA0000004)
        self.assertEqual(self.m.read(mv.MV_LAST_VEC), 0x0C)
        self.assertEqual(self.m.read(mv.MV_LAST_SOURCE),
                         (1 << 16) | (4 << 8) |
                         mv.SOURCE_EXTERNAL_IRQ)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0x10)
        self.m.write(mv.MV_VEC_ACK, 0x10)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0)

    def test_source_mask_vector_mask_and_vector_enable_gating(self):
        self.configure_vector(0, 0x30004, 0x11112222)
        self.m.write(mv.MV_SRC_ROUTE, self.route_word({0: 0}))
        self.m.write(mv.MV_SRC_MASK, 0x3FF)  # source 0 masked
        self.enable_vectors(0x01)
        self.m.write(mv.MV_VEC_MASK, 0xFE)   # vector 0 unmasked
        self.m.write(mv.MV_CTL, 1)
        self.m.write(pdm.CTL, 1)
        gen = self.configure_queue(0, 0x40000, 0x100, 0x77, 2)
        self.doorbell(0, gen, 0x77, 0x20)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0)
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 0)
        # Unmasking source 0 does not replay the dropped pulse; a new doorbell
        # latches the pending bit and starts delivery.
        self.m.write(mv.MV_SRC_MASK, 0x3FE)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0)
        self.doorbell(0, gen, 0x77, 0x30)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0x01)
        self.assertTrue(self.m.mv_busy)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 1)
        self.assertEqual(self.m.read_word(0x30004), 0x11112222)
        self.assertEqual(self.m.read(mv.MV_STATUS) & 0x40, 0x40)
        self.m.write(mv.MV_VEC_ACK, 0x01)
        # Vector mask suppresses delivery while pending remains sticky.
        self.m.write(mv.MV_VEC_MASK, 0xFF)
        self.doorbell(0, gen, 0x77, 0x40)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0x01)
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 1)
        self.assertEqual(self.m.read(mv.MV_STATUS) & 0x40, 0)
        self.m.write(mv.MV_VEC_MASK, 0xFE)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 2)
        self.m.write(mv.MV_VEC_ACK, 0x01)
        # Disabled vector never becomes eligible even when unmasked.
        self.enable_vectors(0)
        self.doorbell(0, gen, 0x77, 0x60)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0x01)
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 2)
        self.m.write(mv.MV_CTL, 3)  # clear MV fault latch, keep enabled

    def test_deterministic_arbitration_counters_and_coalescing(self):
        targets = {0: 0x30004, 1: 0x30044, 2: 0x30084, 3: 0x300C4}
        for v, addr in targets.items():
            self.configure_vector(v, addr, 0xB0000000 | v)
        self.m.write(mv.MV_SRC_ROUTE, self.route_word({0: 2, 1: 0, 2: 3}))
        self.m.write(mv.MV_SRC_MASK, 0x3FE)  # only queue sources 0..1 etc
        self.m.write(mv.MV_SRC_MASK, 0x3F8)  # allow sources 0,1,2
        self.enable_vectors(0x0F)
        self.m.write(mv.MV_VEC_MASK, 0xF0)
        self.m.write(pdm.CTL, 1)
        gen0 = self.configure_queue(0, 0x40000, 0x100, 0x11, 2)
        gen1 = self.configure_queue(1, 0x41000, 0x100, 0x22, 2)
        gen2 = self.configure_queue(2, 0x42000, 0x100, 0x33, 2)
        # Accumulate pending on vectors 2, 0, 3 while MV disabled.
        self.doorbell(0, gen0, 0x11, 0x20)
        self.doorbell(1, gen1, 0x22, 0x20)
        self.doorbell(2, gen2, 0x33, 0x20)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0x0D)
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 0)
        self.m.write(mv.MV_VEC_ACK, 0x0F)
        # Re-arm pending with fresh doorbells (sent still clear).
        self.doorbell(0, gen0, 0x11, 0x40)
        self.doorbell(1, gen1, 0x22, 0x40)
        self.doorbell(2, gen2, 0x33, 0x40)
        self.m.write(mv.MV_CTL, 1)
        self.m.settle()
        # Shared writes list appended legacy? None here. Check order.
        self.assertEqual([a for a, _ in self.m.writes[-3:]],
                         [targets[0], targets[2], targets[3]])
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 3)
        for v in range(4):
            self.m.write(mv.MV_VEC_SEL, v)
            self.assertEqual(self.m.read(mv.MV_VEC_DELIVERED),
                             1 if v in (0, 2, 3) else 0)
        self.assertEqual(self.m.read(mv.MV_LAST_VEC), 0x8 | 3)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0x0D)
        # New event before ack coalesces (no additional write).
        self.doorbell(1, gen1, 0x22, 0x60)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 3)
        # Ack clears pending/sent; next event redelivers with new data.
        self.m.write(mv.MV_VEC_ACK, 0x0D)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0)
        self.m.write(mv.MV_VEC_SEL, 0)
        self.m.write(mv.MV_VEC_DATA, 0xC0000000)
        self.doorbell(1, gen1, 0x22, 0x80)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 4)
        self.assertEqual(self.m.read_word(targets[0]), 0xC0000000)
        self.m.write(mv.MV_VEC_ACK, 0x01)

    def test_busy_faults_and_control_changes_while_busy(self):
        self.configure_vector(0, 0x30004, 0xD0000001)
        self.m.write(mv.MV_SRC_ROUTE, self.route_word({0: 0}))
        self.m.write(mv.MV_SRC_MASK, 0x3FE)  # only source0 unmasked
        self.enable_vectors(0x01)
        self.m.write(mv.MV_VEC_MASK, 0xFE)
        self.m.write(pdm.CTL, 1)
        gen = self.configure_queue(0, 0x40000, 0x100, 0x55, 2)
        self.doorbell(0, gen, 0x55, 0x20)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 0)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0x01)
        self.m.write(mv.MV_CTL, 1)  # starts write
        self.assertTrue(self.m.mv_busy)
        # Busy vector configuration writes reject loudly.
        self.m.write(mv.MV_VEC_DATA, 0xDEADBEEF)
        self.assertEqual(
            self.decode_mv_fault(self.m.read(mv.MV_LAST_FAULT)),
            (mv.MV_FAULT_CONFIG, mv.MV_SOURCE, 0, mv.MV_BUSY))
        self.assertEqual(self.m.read(mv.MV_FAULT_ADDR_LO), 0x30004)
        self.assertEqual(self.m.read(mv.MV_VEC_DATA), 0xD0000001)
        self.m.write(mv.MV_VEC_ADDR_LO, 0x30044)
        self.assertEqual(self.m.read(mv.MV_VEC_ADDR_LO), 0x30004)
        self.m.write(mv.MV_VEC_ADDR_HI, 1)
        self.assertEqual(self.m.read(mv.MV_FAULT_ADDR_HI), 0)
        self.m.write(mv.MV_VEC_ACK, 0x01)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0x01)
        self.assertEqual(self.m.read(mv.MV_FAULTS), 4)
        # Control/mask changes are allowed while busy; clear fault works.
        self.m.write(mv.MV_CTL, 3)
        self.assertEqual(self.m.read(mv.MV_STATUS) & (1 << 5), 0)
        self.m.write(mv.MV_VEC_MASK, 0xFF)
        self.m.write(mv.MV_VEC_ENABLE, 0)
        self.m.settle()
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 1)
        self.assertEqual(self.m.read_word(0x30004), 0xD0000001)
        self.m.write(mv.MV_VEC_ACK, 0x01)

    def test_legacy_and_multi_vector_shared_master_arbitration(self):
        self.m.write(pdm.MSI_ADDR_LO, 0x31004)
        self.m.write(pdm.MSI_DATA, 0xE1E2E3E4)
        self.configure_vector(0, 0x30004, 0xF1F2F3F4)
        self.m.write(mv.MV_SRC_ROUTE, self.route_word({0: 0}))
        self.m.write(mv.MV_SRC_MASK, 0x3FE)
        self.enable_vectors(0x01)
        self.m.write(mv.MV_VEC_MASK, 0xFE)
        self.m.write(pdm.MSI_MASK, 2)  # legacy source bit0 unmasked
        self.m.write(pdm.CTL, 1)       # legacy doorbell only
        gen = self.configure_queue(0, 0x40000, 0x100, 0x99, 2)
        self.doorbell(0, gen, 0x99, 0x20)
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 1)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0x01)
        # Enabling legacy MSI starts the legacy vector first.
        self.m.write(pdm.CTL, 3)
        self.assertTrue(self.m.busy)
        self.assertFalse(self.m.mv_busy)
        self.m.write(mv.MV_CTL, 1)  # enabled but waits for legacy master
        self.assertTrue(self.m.busy)
        self.assertFalse(self.m.mv_busy)
        self.m.settle()
        self.assertEqual(self.m.writes[-2:],
                         [(0x31004, 0xE1E2E3E4), (0x30004, 0xF1F2F3F4)])
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 1)
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 1)
        self.assertEqual(self.m.read(mv.MV_VEC_DELIVERED), 1)
        self.assertEqual(self.m.read_word(0x31004), 0xE1E2E3E4)
        self.assertEqual(self.m.read_word(0x30004), 0xF1F2F3F4)
        self.m.write(pdm.MSI_ACK, 1)
        self.m.write(mv.MV_VEC_ACK, 0x01)
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 0)
        self.assertEqual(self.m.read(mv.MV_VEC_PENDING), 0)

    def test_legacy_ack_pending_semantics_unchanged_with_mv_active(self):
        # Multi-vector active traffic must not disturb legacy single-vector
        # address/data/mask/ack/delivered semantics.
        self.m.write(pdm.MSI_ADDR_LO, 0x31008)
        self.m.write(pdm.MSI_DATA, 0x12345678)
        self.m.write(pdm.MSI_MASK, 1)  # source bit0 masked, bit1 unmasked
        self.m.write(pdm.CTL, 3)
        self.m.ext_irq_rise()
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 2)
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 1)
        self.assertEqual(self.m.read_word(0x31008), 0x12345678)
        self.m.write(pdm.MSI_ACK, 2)
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 0)
        self.assertEqual(self.m.read(mv.MV_DELIVERED_TOTAL), 0)


if __name__ == "__main__":
    unittest.main()
