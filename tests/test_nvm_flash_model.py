#!/usr/bin/env python3
"""Unit tests for the independent NVM/live-flash/root-of-trust model."""
import unittest

from nvm_flash_model import (
    NvmUpdateModel, FlashStorage, Slot, pack_header, sha_words,
    S0_BASE, S1_BASE, SLOT_WORDS, HEAP_BASE, F_COMMITTED, F_ACTIVE,
    F_VALID, F_BOOT_OK, F_PENDING, F_PREPARED, F_PAYLOAD, F_VERIFIED,
    OK, BAD_MAGIC, BAD_LENGTH, BAD_CHECKSUM, BAD_HASH, BAD_VERSION,
    RECOVERED, NO_ROLLBACK_SLOT,
)

HDR = 0x2000
PAYLOAD = HDR + 64


def stage_image(m, version, payload=b"\0\0\0\0", hdr=HDR):
    digest = sha_words(payload)
    words = pack_header(version, len(payload), digest)
    for i, w in enumerate(words):
        m.flash.write_word(hdr + 4 * i, w)
    for i, w in enumerate([int.from_bytes(payload[j:j + 4], "little")
                           for j in range(0, len(payload), 4)]):
        m.flash.write_word(hdr + 64 + 4 * i, w)
    return words, digest


def stage_good(m, version, hdr=HDR):
    stage_image(m, version, hdr=hdr)
    st, _w = m.prepare(hdr)
    assert st == OK
    assert m.payload()[0] == OK
    assert m.verify()[0] == OK
    assert m.commit()[0] == OK


class TestNvmFlashModel(unittest.TestCase):
    def test_initial_state(self):
        m = NvmUpdateModel()
        s0, s1 = m.slots()
        self.assertEqual((s0.flags, s0.ver), (F_VALID | F_ACTIVE | F_BOOT_OK, 0x74))
        self.assertEqual(s1.flags, 0)
        self.assertEqual(m.floor(), 0x74)
        self.assertEqual(m.active_slot(), 0)

    def test_protocol_and_power_cut_matrix(self):
        # Apply a prefix of each protocol step's writes to a saved flash
        # snapshot, then run boot recovery from persistent state only.
        def run_step(step, cut):
            m = NvmUpdateModel()
            stage_image(m, 0x75)
            m.prepare(HDR)
            if step == "prepare":
                m = NvmUpdateModel()
                stage_image(m, 0x75)
            elif step == "payload":
                m.payload()
            elif step == "verify":
                m.payload()
                m.verify()
            elif step == "commit":
                m.payload()
                m.verify()
                m.commit()
            elif step == "activate":
                m.payload()
                m.verify()
                m.commit()
            # Capture snapshot before the step under test by reconstructing
            # from the same sequence up to that point.
            base = NvmUpdateModel()
            stage_image(base, 0x75)
            if step != "prepare":
                base.prepare(HDR)
            if step in ("verify", "commit", "activate"):
                base.payload()
            if step in ("commit", "activate"):
                base.verify()
            before = bytes(base.flash.mem)
            if step == "prepare":
                _st, writes = base.prepare(HDR)
            elif step == "payload":
                _st, writes = base.payload()
            elif step == "verify":
                _st, writes = base.verify()
            elif step == "commit":
                _st, writes = base.commit()
            else:
                _st, writes = base.activate()
            base.flash.mem[:] = before
            base.flash.write_words(writes, cut_at=cut)
            status = base.boot()
            committed = (step == "commit" and cut >= 1) or                         (step == "activate" and cut >= 1)
            if committed and step == "commit":
                self.assertEqual(status, RECOVERED)
                self.assertEqual(base.active_slot(), 1)
                self.assertEqual(base.floor(), 0x75)
            elif step == "activate" and cut >= len(writes):
                # Full activate applied, boot sees a clean active slot 0x75.
                self.assertEqual(base.active_slot(), 1)
                self.assertEqual(base.floor(), 0x75)
                self.assertEqual(base._hash_slot(base.slots()[1]), OK)
            else:
                self.assertNotEqual(status, RECOVERED)
                self.assertEqual(base.active_slot(), 0)
                self.assertEqual(base.floor(), 0x74)
        for step in ("prepare", "payload", "verify", "commit"):
            for cut in range(0, 18):
                run_step(step, cut)
        # Full explicit commit+activate path.
        m = NvmUpdateModel()
        stage_good(m, 0x76)
        self.assertEqual(m.activate()[0], OK)
        self.assertEqual(m.active_slot(), 1)
        self.assertEqual(m.floor(), 0x76)

    def test_torn_writes_never_activate_corrupt_candidate(self):
        # Tear every byte boundary (1..3) of a candidate metadata word during
        # PREPARE; after power loss the next boot must never activate the
        # half-written candidate and the active slot/floor stay intact.
        for word_index in range(1, SLOT_WORDS):
            for torn in (1, 2, 3):
                m = NvmUpdateModel()
                stage_image(m, 0x75)
                m.prepare(HDR)
                base = S1_BASE
                m.flash.write_word(base + 4 * word_index, 0xDEADBEEF,
                                   torn_bytes=torn)
                status = m.boot()
                self.assertNotEqual(status, RECOVERED)
                self.assertEqual(m.active_slot(), 0)
                self.assertEqual(m.floor(), 0x74)
                s0, s1 = m.slots()
                active = s1 if (s1.flags & F_ACTIVE) else s0
                self.assertTrue(active.flags & F_VALID)
                self.assertTrue(active.flags & F_BOOT_OK)
                self.assertEqual(active.ver, 0x74)
                self.assertEqual(m._hash_slot(active), OK)
        # Tear the single-word COMMIT journal marker: 0..2 low bytes leaves
        # the slot uncommitted (discarded at boot); a full low byte commits
        # only if the candidate metadata/hash is intact.
        for torn in (0, 1, 2, 3):
            m = NvmUpdateModel()
            stage_image(m, 0x75)
            m.prepare(HDR)
            m.payload()
            m.verify()
            base = S1_BASE
            # Force the old committed word away and apply a torn program.
            if torn == 0:
                status = m.boot()
                self.assertNotEqual(status, RECOVERED)
                self.assertEqual(m.active_slot(), 0)
            else:
                m.flash.write_word(base, F_VALID | F_PENDING | F_VERIFIED |
                                   F_COMMITTED, torn_bytes=torn)
                status = m.boot()
                self.assertIn(status, (OK, RECOVERED, 8, 9, 10, 11))
                active = m.slots()[m.active_slot()]
                self.assertTrue(active.flags & F_VALID)
                self.assertTrue(active.flags & F_BOOT_OK)
                self.assertEqual(m._hash_slot(active), OK)
                self.assertIn(active.ver, (0x74, 0x75))
                if active.ver == 0x75:
                    self.assertEqual(status, RECOVERED)
                    self.assertEqual(m.floor(), 0x75)
                else:
                    self.assertEqual(m.floor(), 0x74)

    def test_tamper_downgrade_and_rollback_floor(self):
        m = NvmUpdateModel()
        stage_good(m, 0x75)
        self.assertEqual(m.activate()[0], OK)
        self.assertEqual(m.floor(), 0x75)
        # Tamper committed payload before boot (staged in a distinct buffer so
        # the previous slot's payload remains intact): previous slot restored.
        alt = HDR + 0x400
        stage_good(m, 0x76, hdr=alt)
        m.flash.write_word(alt + 64, 0xFFFFFFFF)
        st = m.boot()
        self.assertEqual(st, BAD_HASH)
        self.assertEqual(m.active_slot(), 1)
        self.assertEqual(m.floor(), 0x75)
        self.assertEqual(m._hash_slot(m.slots()[1]), OK)
        self.assertGreaterEqual(m.flash.read_word(0x304), 1)
        # Downgrade to floor or below is rejected with no writes.
        stage_image(m, 0x75)
        st, writes = m.prepare(HDR)
        self.assertEqual(st, BAD_VERSION)
        self.assertEqual(writes, [])
        stage_image(m, 0x74)
        self.assertEqual(m.prepare(HDR)[0], BAD_VERSION)
        # Header loud failures.
        stage_image(m, 0x77)
        m.flash.write_word(HDR, 0x12345678)
        self.assertEqual(m.prepare(HDR)[0], BAD_MAGIC)
        stage_image(m, 0x77)
        m.flash.write_word(HDR + 4 * 2, 3)
        self.assertEqual(m.prepare(HDR)[0], BAD_LENGTH)
        stage_image(m, 0x77)
        m.flash.write_word(HDR + 4 * 4, 0)
        self.assertEqual(m.prepare(HDR)[0], BAD_CHECKSUM)
        # Explicit rollback moves to the prior boot_ok slot and never lowers
        # the floor; repeating cannot ping-pong indefinitely.
        m = NvmUpdateModel()
        stage_good(m, 0x75)
        m.activate()
        self.assertEqual(m.active_slot(), 1)
        self.assertEqual(m.rollback(), RECOVERED)
        self.assertEqual(m.active_slot(), 0)
        self.assertEqual(m.floor(), 0x75)
        # Slot 1 had boot_ok cleared by rollback; a second rollback is rejected.
        self.assertEqual(m.rollback(), NO_ROLLBACK_SLOT)
        self.assertEqual(m.active_slot(), 0)
        self.assertEqual(m.floor(), 0x75)


if __name__ == "__main__":
    unittest.main()
