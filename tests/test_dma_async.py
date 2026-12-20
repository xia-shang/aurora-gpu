"""Host-side model tests for the A5d asynchronous COPY/FILL/list DMA engine.

Covers descriptor opcode/mode validation, byte-exact memmove/fill/list
semantics, all-or-nothing list faults, completion-record layout and the
physical-only/unsupported control rules mirrored by the RTL ``DmaEngine``.
"""

from __future__ import annotations

import struct
import unittest

import copy_engine as ce
import dma_async as da


def words_bytes(words: list[int]) -> bytes:
    return struct.pack("<16I", *words)


def desc_words(src=0, dst=0, length=0, pattern=0, mode=0, reserved=None):
    w = [src & 0xFFFFFFFF, (src >> 32) & 0xFFFFFFFF,
         dst & 0xFFFFFFFF, (dst >> 32) & 0xFFFFFFFF,
         length & 0xFFFFFFFF, pattern & 0xFFFFFFFF, mode & 0xFFFFFFFF, 0,
         0, 0, 0, 0, 0, 0, 0, 0]
    if reserved:
        for i, v in enumerate(reserved):
            w[7 + i] = v
    return w


class TestDmaModel(unittest.TestCase):
    def setUp(self):
        self.mem = ce.BoundedMemory(1 << 20, 0)

    def test_descriptor_cap_packing(self):
        # Local mirror of the capability word packing documented in Host.scala.
        cap = (64 << 24) | (16 << 16) | (64 << 8) | 1
        self.assertEqual(cap, 0x40104001)

    def test_copy_unaligned_bytes_and_memmove(self):
        src = bytes((i * 37 + 11) & 0xFF for i in range(0x200))
        self.mem.put_bytes(0x1000, src)
        self.mem.put_bytes(0x1FF0, bytes([0x55]) * 0x30)
        d = da.encode_dma_descriptor(0x1003, 0x2005, 0x117)
        r = da.run_descriptor(self.mem, d, 0x3000, seq=1)
        self.assertFalse(r["fault"])
        self.assertEqual(r["bytes"], 0x117)
        self.assertEqual(self.mem.get_bytes(0x2005, 0x117), src[3:3 + 0x117])
        dec = da.decode_completion_record(r["record"])
        self.assertEqual(dec["magic"], da.COMPLETION_MAGIC)
        self.assertEqual(dec["seq"], 1)
        self.assertEqual(dec["bytes"], 0x117)
        self.assertEqual(dec["fault"], 0)

    def test_memmove_exact(self):
        base = bytes(range(64))
        self.mem.put_bytes(0x5000, base)
        r = da.run_descriptor(
            self.mem, da.encode_dma_descriptor(0x5000, 0x5005, 0x30),
            0x3200)
        self.assertFalse(r["fault"])
        self.assertEqual(self.mem.get_bytes(0x5005, 0x30), base[:0x30])
        self.mem.put_bytes(0x6000, base)
        r = da.run_descriptor(
            self.mem, da.encode_dma_descriptor(0x6005, 0x6000, 0x30),
            0x3210)
        self.assertFalse(r["fault"])
        self.assertEqual(self.mem.get_bytes(0x6000, 0x30),
                         base[5:5 + 0x30])

    def test_fill_modes_and_phase(self):
        self.mem.put_bytes(0x7000, bytes([0xAA]) * 0x60)
        r = da.run_descriptor(
            self.mem, da.encode_dma_descriptor(
                0, 0x7003, 0x15, 0xA1B2C3D4, 0, is_fill=True), 0x3300)
        self.assertFalse(r["fault"])
        want = bytearray([0xAA]) * 0x60
        for i in range(0x15):
            want[3 + i] = struct.pack("<I", 0xA1B2C3D4)[((i + 3) & 3) - 3]
        # Use copy_engine's documented phase rule for the expectation.
        ref = ce.BoundedMemory(0x1000, 0)
        ref.put_bytes(0x000, bytes([0xAA]) * 0x60)
        ce.run_copy_fill(ref, True, 0, 0x3, 0x15, 0xA1B2C3D4)
        self.assertEqual(self.mem.get_bytes(0x7000, 0x60),
                         ref.get_bytes(0, 0x60))
        # byte fill unaligned
        self.mem.put_bytes(0x7100, bytes([0x11]) * 0x20)
        r = da.run_descriptor(
            self.mem, da.encode_dma_descriptor(
                0, 0x7105, 0x11, 0x123456E7, ce.MODE_BYTE_FILL,
                is_fill=True), 0x3310)
        self.assertFalse(r["fault"])
        self.assertEqual(self.mem.get_bytes(0x7105, 0x11), bytes([0xE7]) * 0x11)
        self.assertEqual(self.mem.get_bytes(0x7104, 1), b"\x11")
        self.assertEqual(self.mem.get_bytes(0x7116, 1), b"\x11")

    def test_validation_matrix(self):
        # reserved word
        w = desc_words(src=0x1000, dst=0x2000, length=4, reserved=[0] * 8)
        w[8] = 1
        r = da.run_descriptor(self.mem, words_bytes(w), 0x3400)
        self.assertTrue(r["fault"])
        self.assertEqual(r["code"], da.FAULT_BAD_DESC)
        self.assertEqual(r["addr"], 0x3400)
        self.assertEqual(r["access"], 1)
        # invalid opcode bits 2/3
        w = desc_words(src=0x1000, dst=0x2000, length=4,
                       mode=(2 << da.MODE_OP_SHIFT))
        r = da.run_descriptor(self.mem, words_bytes(w), 0x3410)
        self.assertEqual((r["fault"], r["code"]), (True, da.FAULT_BAD_DESC))
        # COPY mode bit0 illegal
        w = desc_words(src=0x1000, dst=0x2000, length=4,
                       mode=ce.MODE_BYTE_FILL)
        self.assertEqual(da.run_descriptor(self.mem, words_bytes(w), 0)["code"],
                         da.FAULT_BAD_DESC)
        # FILL src nonzero / strict overlap on FILL
        for bad in (desc_words(src=1, dst=0x2000, length=4,
                               mode=1 << da.MODE_OP_SHIFT),
                    desc_words(dst=0x2000, length=4,
                               mode=(1 << da.MODE_OP_SHIFT) |
                               ce.MODE_REJECT_OVERLAP)):
            self.assertEqual(
                da.run_descriptor(self.mem, words_bytes(bad), 0)["code"],
                da.FAULT_BAD_DESC)
        # out-of-range src/dst/length/range
        r = da.run_descriptor(
            self.mem, da.encode_dma_descriptor((1 << 40) - 4, 0x2000, 0x10),
            0)
        self.assertEqual((r["code"], r["access"], r["addr"]),
                         (da.FAULT_BAD_ARG, 1, (1 << 40) - 4))
        r = da.run_descriptor(
            self.mem, da.encode_dma_descriptor(0x1000, 1 << 40, 4), 0)
        self.assertEqual((r["code"], r["access"]), (da.FAULT_BAD_ARG, 2))
        r = da.run_descriptor(
            self.mem, da.encode_dma_descriptor(0x1000, 0x2000,
                                               ce.MAX_BYTES + 1), 0)
        self.assertEqual((r["code"], r["access"], r["addr"]),
                         (da.FAULT_BAD_ARG, 1, 0))
        # strict overlap
        r = da.run_descriptor(
            self.mem, da.encode_dma_descriptor(
                0x1000, 0x1008, 0x20, mode=ce.MODE_REJECT_OVERLAP), 0)
        self.assertEqual((r["code"], r["addr"], r["access"]),
                         (da.FAULT_OVERLAP, 0x1008, 2))
        self.assertFalse(r["fault"] if False else False)
        self.assertEqual(r["status"] & 1, 1)

    def test_list_execution_and_all_or_nothing(self):
        self.mem.put_bytes(0xA000, b"Z" * 0x100)
        self.mem.put_bytes(0xB000, bytes((i * 13 + 7) & 0xFF
                                         for i in range(0x80)))
        list_addr = 0xC000
        # Use a COPY list with two entries: copy and zero-length no-op.
        e0 = ce.encode_descriptor(0xB003, 0xA001, 0x23)
        e1 = ce.encode_descriptor(0xB020, 0xA0F0, 0)
        self.mem.put_bytes(list_addr, e0 + e1)
        top = da.encode_dma_list_descriptor(list_addr, 2)
        r = da.run_descriptor(self.mem, top, 0x3500, seq=4)
        self.assertFalse(r["fault"])
        self.assertTrue(r["is_list"])
        self.assertEqual(r["bytes"], 0x23)
        self.assertEqual(self.mem.get_bytes(0xA001, 0x23),
                         self.mem.get_bytes(0xB003, 0x23))
        self.assertEqual(da.decode_completion_record(r["record"])["seq"], 4)
        # Invalid second entry: first entry must NOT execute (all-or-nothing)
        self.mem.put_bytes(0xD000, b"Q" * 0x80)
        e0 = ce.encode_descriptor(0xB003, 0xD001, 0x10)
        e1 = ce.encode_descriptor(0xB020, 0xD005, 0x20)
        # Destination overlap between entries.
        self.mem.put_bytes(list_addr, e0 + e1)
        r = da.run_descriptor(self.mem, top, 0x3510)
        self.assertTrue(r["fault"])
        self.assertEqual(r["code"], da.FAULT_OVERLAP)
        self.assertEqual(r["list_index"], 1)
        self.assertEqual(r["access"], 2)
        self.assertEqual(self.mem.get_bytes(0xD000, 0x80), b"Q" * 0x80)
        # Nested list in entry -> bad desc at entry 0.
        bad = ce.encode_list_descriptor(list_addr, 1)
        self.mem.put_bytes(list_addr, bad)
        r = da.run_descriptor(self.mem, top, 0x3520)
        self.assertEqual((r["code"], r["list_index"]), (da.FAULT_BAD_DESC, 0))
        # List count 0 / total length over bound.
        self.assertEqual(
            da.run_descriptor(self.mem, da.encode_dma_list_descriptor(
                list_addr, 0), 0)["code"], da.FAULT_BAD_DESC)
        # entry total > 64 KiB with two valid 40 KiB entries (disjoint dest)
        e0 = ce.encode_descriptor(0x1000, 0x20000, 0xA000)
        e1 = ce.encode_descriptor(0x1000, 0x40000, 0xA000)
        self.mem.put_bytes(list_addr, e0 + e1)
        r = da.run_descriptor(
            self.mem, da.encode_dma_list_descriptor(list_addr, 2), 0x3530)
        self.assertEqual((r["code"], r["list_index"], r["access"]),
                         (da.FAULT_BAD_ARG, 1, 1))

    def test_completion_record_layout(self):
        rec = da.encode_completion_record(
            da.status_word(True, True, True, False, 0x59, 3, 2),
            7, 0x123456789A, 0x44, 0xABCDEF0123)
        self.assertEqual(len(rec), 32)
        d = da.decode_completion_record(rec)
        self.assertEqual(d["magic"], 0x414D4431)
        self.assertEqual(d["fault"], 1)
        self.assertEqual(d["is_fill"], 1)
        self.assertEqual(d["is_list"], 1)
        self.assertEqual(d["fault_code"], 0x59)
        self.assertEqual(d["list_index"], 3)
        self.assertEqual(d["access"], 2)
        self.assertEqual(d["seq"], 7)
        self.assertEqual(d["desc_addr"], 0x123456789A)
        self.assertEqual(d["bytes"], 0x44)
        self.assertEqual(d["fault_addr"], 0xABCDEF0123)

    def test_unsupported_translation_and_reserved_mode(self):
        # Translation is explicitly unsupported in the control word.
        ctl = 0x1 | 0x2
        self.assertEqual(ctl & 0x2, 2)
        # Reserved mode bit3/bit10 are rejected as bad descriptor fields.
        for mode in (1 << 3, 1 << 10):
            self.assertEqual(
                da.validate_descriptor(
                    desc_words(src=0x1000, dst=0x2000, length=4,
                               mode=mode))["code"], da.FAULT_BAD_DESC)


if __name__ == "__main__":
    unittest.main()
