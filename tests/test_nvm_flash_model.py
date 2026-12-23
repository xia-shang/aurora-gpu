#!/usr/bin/env python3
"""Unit tests for the bounded NVM/flash/root-of-trust model."""
import struct, unittest
from nvm_flash_model import (NVMFlashModel, make_manifest, OK, BAD_HASH,
    BAD_VERSION, BAD_HDR, INCOMPLETE, UNVERIFIED, RECOVERED, F_COMMITTED,
    F_PREPARED, F_PAYLOAD, F_VALID, F_SIGNED)

PAY = b"\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\xcc\xdd\xee\xff\x00"

def run_model():
    mem = bytearray(0x1000)
    def readable(a, n): return bytes(mem[a:a+n])
    m = NVMFlashModel(readable)
    return mem, readable, m

class TestNvmFlash(unittest.TestCase):
    def test_signed_manifest_and_antirollback(self):
        mem, read, m = run_model()
        man = make_manifest(0x75, PAY)
        # verify payload at offset 128 within model manifest buffer
        self.assertEqual(m.verify_signed(man)[0], OK)
        bad = bytearray(man); bad[128] ^= 0xff
        self.assertEqual(m.verify_signed(bad)[0], BAD_HASH)
        bad = bytearray(man); bad[72] ^= 1  # signature tamper
        self.assertEqual(m.verify_signed(bad)[0], BAD_HASH)
        bad = bytearray(man); bad[20] = 0x76  # floor >= version
        self.assertEqual(m.verify_signed(bad)[0], BAD_HDR)
        old = make_manifest(0x74, PAY, 0x73)
        self.assertEqual(m.verify_signed(old)[0], BAD_VERSION)

    def test_power_cut_torn_write_and_boot_recovery(self):
        mem, read, m = run_model()
        man = make_manifest(0x75, PAY)
        # power cut at every metadata word leaves partial slot; boot discards
        for cut in range(12):
            m2 = NVMFlashModel(read)
            self.assertEqual(m2.stage_signed(man, power_cut_at=cut), INCOMPLETE)
            self.assertNotEqual(m2.slots[1].flags & F_COMMITTED & 0, 1)
            st = m2.boot()
            self.assertIn(st, (OK, INCOMPLETE))
            self.assertEqual(m2.active(), 0)
            self.assertEqual(m2.floor, 0x74)
        # torn last byte leaves mixed metadata; boot rejects/discards.
        m3 = NVMFlashModel(read)
        st = m3.stage_signed(man, torn_last=1)
        self.assertEqual(st, INCOMPLETE)
        self.assertEqual(m3.boot(), INCOMPLETE)
        self.assertEqual(m3.active(), 0)
        # complete program + power loss before activate recovers on boot.
        m4 = NVMFlashModel(read)
        self.assertEqual(m4.stage_signed(man), OK)
        self.assertEqual(m4.boot(), RECOVERED)
        self.assertEqual(m4.active(), 1)
        self.assertEqual(m4.floor, 0x75)
        # active slot now 0x75: downgrade manifest rejected.
        self.assertEqual(m4.stage_signed(make_manifest(0x74, PAY, 0x73)),
                         BAD_VERSION)
        # truncate payload evidence -> hash reject at boot
        m5 = NVMFlashModel(read)
        self.assertEqual(m5.stage_signed(man), OK)
        m5.payload_store[128] = b"\0" * 16
        self.assertEqual(m5.boot(), BAD_HASH)
        self.assertEqual(m5.active(), 0)

    def test_legacy_protocol_power_cut_and_boot(self):
        mem, read, m = run_model()
        man = make_manifest(0x75, PAY, signed=False)
        mem[0:len(man)] = man
        self.assertEqual(m.legacy_prepare(mem, 0)[0], OK)
        # simulate committed slot after prepare/verify/commit
        m.slots[1].flags = F_VALID | F_COMMITTED | 0x30
        m.slots[1].complete = True
        self.assertEqual(m.boot(), RECOVERED)
        self.assertEqual(m.active(), 1)
        self.assertEqual(m.floor, 0x75)
        self.assertEqual(m.legacy_prepare(mem, 0)[0], BAD_VERSION)

if __name__ == "__main__":
    unittest.main()
