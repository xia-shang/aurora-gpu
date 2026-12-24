"""Host-side model tests for the A2h protected doorbell and message interrupt.

Covers owner/queue validation, arm-lock and generation rotation, isolated
doorbell fault behavior, message target validation, sticky pending/mask/ack
delivery semantics, busy rejection, and fault evidence packing.
"""
from __future__ import annotations

import struct
import unittest

import protected_doorbell as pdm


class TestProtectedDoorbellModel(unittest.TestCase):
    def setUp(self):
        self.mem = bytearray(0x80000)
        self.m = pdm.ProtectedDoorbellModel(self.mem)

    def configure(self, q, base, size, owner, engine):
        self.m.write(pdm.Q_SEL, q)
        self.m.write(pdm.Q_BASE_LO, base)
        self.m.write(pdm.Q_SIZE, size)
        self.m.write(pdm.Q_OWNER, owner)
        self.m.write(pdm.Q_ATTR, engine)
        self.m.write(pdm.Q_ARM, 1)

    def doorbell(self, qid, gen, owner, tail):
        word = ((qid & 0xF) | ((gen & 0xF) << 4) |
                ((owner & 0xFF) << 8) | ((tail & 0xFFFF) << 16))
        self.m.write(pdm.DB_RING, word)
        return word

    def fault_tuple(self, code, source, qid, detail):
        return (code, source, qid & 0xFF, detail)

    def decode_fault(self, word):
        return (word & 0xFF, (word >> 8) & 0xFF,
                (word >> 16) & 0xFF, (word >> 24) & 0xFF)

    def test_defaults_and_capability(self):
        self.assertEqual(self.m.read(pdm.CAP), 0x00070801)
        self.assertEqual(self.m.read(pdm.CTL), 0)
        self.assertEqual(self.m.read(pdm.STATUS), 0)
        self.assertEqual(self.m.read(pdm.MSI_MASK), 3)
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 0)
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 0)
        self.assertEqual(self.m.read(pdm.Q_SEL), 0)
        self.assertEqual(self.m.read(pdm.Q_STATE), 0)

    def test_configure_arm_lock_disarm_and_generation(self):
        # Owner key is write-only.
        self.configure(0, 0x40000, 0x100, 0xA1, 2)
        self.assertEqual(self.m.read(pdm.Q_OWNER), 0)
        self.assertEqual(self.m.read(pdm.Q_ATTR), 2)
        state = self.m.read(pdm.Q_STATE)
        self.assertEqual(state & 1, 1)                # armed
        self.assertEqual((state >> 2) & 3, 2)         # engine compute
        self.assertEqual((state >> 4) & 0xF, 1)       # generation 1
        self.assertEqual((state >> 1) & 1, 0)         # no tail yet
        self.assertEqual((state >> 16) & 0xFFFF, 0)
        # Config writes are locked while armed; the failed write preserves
        # the geometry and only records a fault.
        self.m.write(pdm.Q_BASE_LO, 0x50000)
        self.assertEqual(self.m.read(pdm.Q_BASE_LO), 0x40000)
        self.assertEqual(self.m.read(pdm.FAULTS), 1)
        self.assertEqual(
            self.decode_fault(self.m.read(pdm.LAST_FAULT)),
            self.fault_tuple(pdm.FAULT_QUEUE_CONFIG, pdm.SOURCE_QUEUE, 0,
                             pdm.CFG_LOCKED_ARMED))
        # Double arm faults.
        self.m.write(pdm.Q_ARM, 1)
        self.assertEqual(self.m.read(pdm.FAULTS), 2)
        self.assertEqual(
            self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
            pdm.CFG_ALREADY_ARMED)
        # Disarm then re-arm rotates the 4-bit generation 1 -> 2.
        self.m.write(pdm.Q_ARM, 2)
        self.assertEqual(self.m.read(pdm.Q_STATE) & 1, 0)
        self.m.write(pdm.Q_ARM, 1)
        self.assertEqual((self.m.read(pdm.Q_STATE) >> 4) & 0xF, 2)
        # Clear fault evidence preserves cumulative faults.
        self.m.write(pdm.CTL, 4)
        self.assertEqual(self.m.read(pdm.STATUS) & (1 << 6), 0)
        self.assertEqual(self.m.read(pdm.LAST_FAULT), 0)
        self.assertEqual(self.m.read(pdm.FAULTS), 2)

    def test_config_validation_matrix(self):
        # Invalid selector (reserved bits and out-of-range id).
        for bad in (8, 0x10, 0xFFFFFFFF):
            self.m.write(pdm.Q_SEL, bad)
            self.assertIn(self.decode_fault(self.m.read(pdm.LAST_FAULT)),
                          (self.fault_tuple(pdm.FAULT_QUEUE_CONFIG,
                                            pdm.SOURCE_QUEUE, bad & 0xF,
                                            pdm.CFG_BAD_SELECTOR),))
        self.m.write(pdm.CTL, 4)
        # Owner reserved bits and attr engine/reserved bits.
        self.m.write(pdm.Q_SEL, 1)
        self.m.write(pdm.Q_OWNER, 0x100)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.CFG_RESERVED_BITS)
        self.m.write(pdm.CTL, 4)
        self.m.write(pdm.Q_ATTR, 3)
        self.assertIn(self.decode_fault(self.m.read(pdm.LAST_FAULT)),
                      (self.fault_tuple(pdm.FAULT_QUEUE_CONFIG,
                                        pdm.SOURCE_QUEUE, 1,
                                        pdm.CFG_BAD_ENGINE),))
        self.m.write(pdm.CTL, 4)
        self.m.write(pdm.Q_ATTR, 0x00000004)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.CFG_RESERVED_BITS)
        self.m.write(pdm.CTL, 4)
        # Arming command malformed bits.
        self.m.write(pdm.Q_ARM, 3)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.CFG_BAD_ARM_BITS)
        self.m.write(pdm.CTL, 4)
        self.m.write(pdm.Q_ARM, 4)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.CFG_RESERVED_BITS)
        self.m.write(pdm.CTL, 4)
        # Valid staged fields but each arm prerequisite fails in order.
        self.m.write(pdm.Q_BASE_LO, 0)
        self.m.write(pdm.Q_SIZE, 0x100)
        self.m.write(pdm.Q_OWNER, 0x55)
        self.m.write(pdm.Q_ATTR, 2)
        self.m.write(pdm.Q_ARM, 1)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.CFG_BAD_BASE)
        self.m.write(pdm.CTL, 4)
        self.m.write(pdm.Q_BASE_LO, 0x40020)
        self.m.write(pdm.Q_ARM, 1)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.CFG_BAD_BASE)
        self.m.write(pdm.CTL, 4)
        self.m.write(pdm.Q_BASE_LO, 0x40000)
        self.m.write(pdm.Q_SIZE, 0x80 + 4)
        self.m.write(pdm.Q_ARM, 1)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.CFG_BAD_SIZE)
        self.m.write(pdm.CTL, 4)
        self.m.write(pdm.Q_SIZE, 0x20000)
        self.m.write(pdm.Q_ARM, 1)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.CFG_BAD_SIZE)
        self.m.write(pdm.CTL, 4)
        self.m.write(pdm.Q_SIZE, 0x100)
        self.m.write(pdm.Q_OWNER, 0)
        self.m.write(pdm.Q_ARM, 1)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.CFG_BAD_OWNER)
        self.assertEqual(self.m.read(pdm.Q_STATE) & 1, 0)

    def test_doorbell_owner_queue_validation_and_isolation(self):
        self.configure(0, 0x40000, 0x100, 0xA1, 2)
        self.configure(1, 0x41000, 0x200, 0xB2, 1)
        self.m.write(pdm.Q_SEL, 0)
        gen0 = (self.m.read(pdm.Q_STATE) >> 4) & 0xF
        self.m.write(pdm.Q_SEL, 1)
        gen1 = (self.m.read(pdm.Q_STATE) >> 4) & 0xF
        # Disabled engine rejects even a perfectly formed doorbell.
        w = self.doorbell(0, gen0, 0xA1, 0x40)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT)),
                         self.fault_tuple(pdm.FAULT_DOORBELL_DISABLED,
                                          pdm.SOURCE_DOORBELL, 0,
                                          pdm.REASON_DISABLED))
        self.assertEqual(self.m.read(pdm.DB_ACCEPTED), 0)
        self.assertEqual(self.m.read(pdm.FAULT_DATA), w)
        self.m.write(pdm.CTL, 5)  # enable + clear fault
        # Bad queue index.
        self.doorbell(8, gen0, 0xA1, 0x40)
        self.assertIn(self.decode_fault(self.m.read(pdm.LAST_FAULT)),
                      (self.fault_tuple(pdm.FAULT_BAD_QUEUE,
                                        pdm.SOURCE_DOORBELL, 8,
                                        pdm.REASON_BAD_QUEUE),))
        self.m.write(pdm.CTL, 5)
        # Wrong owner on q1: only q1's last reason changes; q0 is untouched.
        self.m.write(pdm.Q_SEL, 0)
        self.doorbell(0, gen0, 0xA1, 0x40)
        self.assertEqual(self.m.read(pdm.DB_ACCEPTED), 1)
        self.m.write(pdm.Q_SEL, 0)
        q0_before = self.m.read(pdm.Q_STATE)
        self.m.write(pdm.Q_SEL, 1)
        q1_before = self.m.read(pdm.Q_STATE)
        self.doorbell(1, gen1, 0x00, 0x80)
        self.m.write(pdm.Q_SEL, 1)
        q1_after = self.m.read(pdm.Q_STATE)
        self.assertEqual((q1_after >> 8) & 0xFF, pdm.REASON_OWNER_MISMATCH)
        self.assertEqual(q1_after & ~0xFF00, q1_before & ~0xFF00)
        self.assertEqual((q1_after >> 16) & 0xFFFF, 0)
        self.m.write(pdm.Q_SEL, 0)
        self.assertEqual(self.m.read(pdm.Q_STATE), q0_before)
        self.assertEqual(self.m.read(pdm.DB_ACCEPTED), 1)
        self.m.write(pdm.CTL, 5)
        # Stale generation on q0.
        self.doorbell(0, (gen0 + 1) & 0xF, 0xA1, 0x44)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT)),
                         self.fault_tuple(pdm.FAULT_STALE_GENERATION,
                                          pdm.SOURCE_DOORBELL, 0,
                                          pdm.REASON_STALE_GENERATION))
        self.m.write(pdm.CTL, 5)
        # Misaligned and out-of-range tails.
        self.doorbell(0, gen0, 0xA1, 0x42)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT)),
                         self.fault_tuple(pdm.FAULT_BAD_TAIL,
                                          pdm.SOURCE_DOORBELL, 0,
                                          pdm.REASON_BAD_TAIL))
        self.m.write(pdm.CTL, 5)
        self.doorbell(0, gen0, 0xA1, 0x100)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT)),
                         self.fault_tuple(pdm.FAULT_BAD_TAIL,
                                          pdm.SOURCE_DOORBELL, 0,
                                          pdm.REASON_BAD_TAIL))
        # A valid doorbell on q0 still works while a fault stays latched and
        # does not modify q1 or clear the fault record.
        self.m.write(pdm.Q_SEL, 1)
        q1_ref = self.m.read(pdm.Q_STATE)
        bad_word = self.doorbell(1, gen1, 0x33, 0x20)
        self.assertEqual(self.m.read(pdm.LAST_FAULT),
                         self.fault_tuple(pdm.FAULT_OWNER_MISMATCH,
                                          pdm.SOURCE_DOORBELL, 1,
                                          pdm.REASON_OWNER_MISMATCH)[0] |
                         (pdm.SOURCE_DOORBELL << 8) |
                         (1 << 16) |
                         (pdm.REASON_OWNER_MISMATCH << 24))
        self.assertEqual(self.m.read(pdm.FAULT_DATA), bad_word)
        self.m.write(pdm.Q_SEL, 0)
        self.doorbell(0, gen0, 0xA1, 0x80)
        self.assertEqual((self.m.read(pdm.Q_STATE) >> 16) & 0xFFFF, 0x80)
        self.assertEqual(self.m.read(pdm.Q_STATE) & 2, 2)  # tail valid
        self.m.write(pdm.Q_SEL, 1)
        self.assertEqual(self.m.read(pdm.Q_STATE), q1_ref)
        self.assertEqual(self.m.read(pdm.DB_ACCEPTED), 2)
        self.assertEqual(self.m.read(pdm.FAULT_DATA), bad_word)

    def test_msi_address_validation_and_reserved_controls(self):
        self.m.write(pdm.MSI_ADDR_LO, 0)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT)),
                         self.fault_tuple(pdm.FAULT_MSI_CONFIG, pdm.SOURCE_MSI,
                                          0xF, pdm.MSI_BAD_ADDRESS))
        self.m.write(pdm.CTL, 4)
        for bad in (0x30002, 0x30001, 0x10000000, 0x10000004):
            self.m.write(pdm.MSI_ADDR_LO, bad)
            self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                             pdm.MSI_BAD_ADDRESS)
            self.m.write(pdm.CTL, 4)
        self.m.write(pdm.MSI_ADDR_HI, 1)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.MSI_BAD_ADDRESS)
        self.m.write(pdm.CTL, 4)
        self.assertEqual(self.m.read(pdm.MSI_ADDR_LO), 0)
        # Enabling MSI without a valid address rejects the whole CTL write.
        self.m.write(pdm.CTL, 2)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.MSI_ENABLE_WITHOUT_ADDRESS)
        self.assertEqual(self.m.read(pdm.CTL), 0)
        self.m.write(pdm.CTL, 4)
        self.m.write(pdm.MSI_ADDR_LO, 0x30014)
        self.m.write(pdm.MSI_ADDR_HI, 0)
        self.m.write(pdm.MSI_DATA, 0xDEADBEEF)
        self.m.write(pdm.CTL, 2 | 8)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.MSI_RESERVED_BITS)
        self.assertEqual(self.m.read(pdm.CTL), 0)
        self.m.write(pdm.CTL, 4)
        self.m.write(pdm.MSI_MASK, 4)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.MSI_RESERVED_BITS)
        self.m.write(pdm.CTL, 4)
        self.m.write(pdm.MSI_ACK, 4)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.MSI_RESERVED_BITS)

    def test_msi_pending_mask_ack_and_delivery(self):
        self.mem[0x30010:0x30020] = bytes(range(16))
        self.m.write(pdm.MSI_ADDR_LO, 0x30014)
        self.m.write(pdm.MSI_DATA, 0xA1B2C3D4)
        self.m.write(pdm.CTL, 1)  # doorbell on, MSI disabled
        self.configure(0, 0x40000, 0x100, 0x77, 2)
        self.m.write(pdm.Q_SEL, 0)
        gen = (self.m.read(pdm.Q_STATE) >> 4) & 0xF
        self.doorbell(0, gen, 0x77, 0x20)
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 1)
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 0)
        self.assertFalse(self.m.busy)
        # Unmasking alone does not deliver while MSI is disabled.
        self.m.write(pdm.MSI_MASK, 2)
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 0)
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 0)
        # Enabling MSI delivers exactly one 4-byte write to the target word.
        self.m.write(pdm.CTL, 3)
        self.assertTrue(self.m.busy)
        self.assertEqual(self.m.read(pdm.STATUS) & (1 << 5), 1 << 5)
        self.m.write(pdm.MSI_DATA, 0x11111111)
        self.assertEqual(self.decode_fault(self.m.read(pdm.LAST_FAULT))[3],
                         pdm.MSI_BUSY)
        self.assertEqual(self.m.read(pdm.MSI_DATA), 0xA1B2C3D4)
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 3)  # fault event bit1
        self.m.write(pdm.CTL, 7)  # clear fault while busy is allowed
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 1)
        self.assertEqual(self.m.read_word(0x30014), 0xA1B2C3D4)
        self.assertEqual(bytes(self.mem[0x30010:0x30014]), bytes(range(4)))
        self.assertEqual(bytes(self.mem[0x30018:0x30020]), bytes(range(8, 16)))
        # Pending stays set until acknowledged; a new doorbell coalesces.
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 3)
        self.doorbell(0, gen, 0x77, 0x40)
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 1)
        # Unmasking the masked fault bit1 delivers it and then ack clears.
        self.m.write(pdm.MSI_MASK, 0)
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 2)
        self.m.write(pdm.MSI_ACK, 3)
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 0)
        self.assertEqual(self.m.read(pdm.STATUS) & (1 << 7), 0)
        # New event after ack re-delivers with the new data word.
        self.m.write(pdm.MSI_DATA, 0x55667788)
        self.doorbell(0, gen, 0x77, 0x60)
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 3)
        self.assertEqual(self.m.read_word(0x30014), 0x55667788)
        self.m.write(pdm.MSI_ACK, 1)
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 0)
        # Fault events use pending bit1 and are gated by its mask.
        self.m.write(pdm.MSI_MASK, 1)  # bit0 masked, bit1 unmasked
        self.doorbell(0, gen, 0x00, 0x20)
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 2)
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 4)
        self.m.write(pdm.MSI_ACK, 2)
        self.m.write(pdm.MSI_MASK, 2)  # bit1 masked
        self.doorbell(0, gen, 0x00, 0x20)
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 2)
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 4)
        self.m.write(pdm.MSI_MASK, 0)
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 5)
        self.assertEqual(self.m.read(pdm.STATUS) & (1 << 7), 1 << 7)
        self.m.write(pdm.MSI_ACK, 2)
        self.assertEqual(self.m.read(pdm.STATUS) & (1 << 7), 0)

    def test_ext_irq_rise_event_and_ack(self):
        self.m.write(pdm.MSI_ADDR_LO, 0x30020)
        self.m.write(pdm.MSI_DATA, 0xCAFEBABE)
        self.m.write(pdm.MSI_MASK, 0)
        self.m.write(pdm.CTL, 2)
        self.m.ext_irq_rise()
        self.assertEqual(self.m.read(pdm.MSI_PENDING), 2)
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 1)
        self.assertEqual(self.m.read_word(0x30020), 0xCAFEBABE)
        self.m.write(pdm.MSI_ACK, 2)
        self.m.write(pdm.MSI_DATA, 0x12345678)
        self.m.ext_irq_rise()
        self.m.settle()
        self.assertEqual(self.m.read(pdm.MSI_DELIVERED), 2)
        self.assertEqual(self.m.read_word(0x30020), 0x12345678)


if __name__ == "__main__":
    unittest.main()
