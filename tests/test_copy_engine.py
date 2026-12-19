"""Host/Python model tests for the A5b bounded COPY/FILL command engine."""

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import copy_engine as ce  # noqa: E402
import packet_builder as pb  # noqa: E402


class TestCopyFillModel(unittest.TestCase):
    def test_descriptor_layout_round_trip(self):
        raw = ce.encode_descriptor(
            src=0x123456789A, dst=0xABCDEF0123, length=0x1234,
            pattern=0xDEADBEEF, mode=1)
        self.assertEqual(len(raw), ce.DESCRIPTOR_BYTES)
        dec = ce.decode_descriptor(raw)
        self.assertEqual(dec["src"], 0x123456789A)
        self.assertEqual(dec["dst"], 0xABCDEF0123)
        self.assertEqual(dec["length"], 0x1234)
        self.assertEqual(dec["pattern"], 0xDEADBEEF)
        self.assertEqual(dec["mode"], 1)
        self.assertEqual(dec["reserved"], [0] * 9)
        # Word offsets documented in docs/cp-abi.md §5.1.
        self.assertEqual(int.from_bytes(raw[0:8], "little"), 0x123456789A)
        self.assertEqual(int.from_bytes(raw[8:16], "little"), 0xABCDEF0123)
        self.assertEqual(int.from_bytes(raw[16:20], "little"), 0x1234)
        self.assertEqual(int.from_bytes(raw[20:24], "little"), 0xDEADBEEF)
        self.assertEqual(int.from_bytes(raw[24:28], "little"), 1)

    def test_zero_length_noop(self):
        mem = ce.BoundedMemory(0x4000)
        mem.put_bytes(0x100, bytes(range(128)))
        before = bytes(mem.data)
        stats = {}
        ce.run_copy_fill(mem, False, 0x100, 0x240, 0, stats=stats)
        ce.run_copy_fill(mem, True, 0, 0x240, 0, 0xA5A5A5A5, True,
                         stats=stats)
        self.assertEqual(bytes(mem.data), before)
        self.assertEqual(stats["bytes"], 0)
        self.assertEqual(stats["lines_read"], 0)
        self.assertEqual(stats["lines_written"], 0)
        # Zero length still validates alignment/range but overlap is empty.
        code, _addr, _acc = ce.validate_command(
            False, 0x100, 0x100, 0, 0, 0, [0] * 9)
        self.assertIsNone(code)
        code, addr, acc = ce.validate_command(
            True, 0, 0x101, 0, 1, 0, [0] * 9)
        self.assertEqual((code, addr, acc),
                         (ce.FAULT_COPY_BAD_ARG, 0x101, 2))

    def test_copy_word_exact_boundaries(self):
        mem = ce.BoundedMemory(0x10000)
        pattern = bytes((i * 37 + 11) & 0xFF for i in range(0x2000))
        mem.put_bytes(0, pattern)
        cases = [
            (0x0040, 0x40, 0x40),
            (0x0044, 0x44, 0x40),
            (0x003C, 0x03C, 0x40),
            (0x0100, 0x0104, 0x44),
            (0x0004, 0x0004, 0x100),
            (0x03F8, 0x03FC, 0x84),
        ]
        for idx, (src, length, _) in enumerate(cases):
            dst = 0x4000 + idx * 0x400
            mem.put_bytes(dst - 8, b"\x55" * (length + 16))
            stats = {}
            ce.run_copy_fill(mem, False, src, dst, length, stats=stats)
            self.assertEqual(mem.get_bytes(dst, length),
                             pattern[src:src + length],
                             f"copy case {idx} mismatch")
            # Sentinel immediately before/after destination preserved.
            self.assertEqual(mem.get_bytes(dst - 4, 4), b"\x55" * 4)
            self.assertEqual(mem.get_bytes(dst + length, 4), b"\x55" * 4)
            self.assertEqual(stats["bytes"], length)
            self.assertGreater(stats["lines_read"], 0)
            self.assertEqual(stats["lines_read"], stats["lines_written"])
        # Source region itself must be unmodified by non-overlapping copies
        # when destination lies outside the source range.
        self.assertEqual(mem.get_bytes(0, 0x2000), pattern)

    def test_fill_word_and_byte_patterns(self):
        mem = ce.BoundedMemory(0x8000)
        for (dst, length, pattern, byte_mode, expect) in [
            (0x1000, 0x40, 0xDEADBEEF, False,
             b"\xEF\xBE\xAD\xDE" * 16),
            (0x1004, 0x44, 0xDEADBEEF, False,
             b"\xEF\xBE\xAD\xDE" * 17),
            (0x103C, 0x80, 0x11223344, False,
             b"\x44\x33\x22\x11" * 32),
            (0x1100, 0x44, 0xFFFFFFA5, False,
             b"\xA5\xFF\xFF\xFF" * 17),
            (0x1204, 0x84, 0x123456A5, True, b"\xA5" * 0x84),
            (0x12FC, 0x88, 0x0000005A, True, b"\x5A" * 0x88),
        ]:
            mem.put_bytes(dst - 8, b"\x77" * (length + 16))
            stats = {}
            ce.run_copy_fill(mem, True, 0, dst, length, pattern,
                             byte_mode, stats=stats)
            self.assertEqual(mem.get_bytes(dst, length), expect[:length],
                             f"fill {dst:#x}/{length:#x} mismatch")
            self.assertEqual(mem.get_bytes(dst - 4, 4), b"\x77" * 4)
            self.assertEqual(mem.get_bytes(dst + length, 4), b"\x77" * 4)
            self.assertEqual(stats["lines_read"], 0)
            self.assertGreater(stats["lines_written"], 0)

    def test_chunk_plan_line_crossing(self):
        plan = ce.chunk_plan(0x0FFC, 0x2004, 0x40, False)
        self.assertEqual([c["chunk"] for c in plan], [4, 56, 4])
        self.assertEqual([c["src_off"] for c in plan], [0x3C, 0, 0x38])
        self.assertEqual([c["dst_off"] for c in plan], [0x04, 0x08, 0])
        self.assertEqual(len(plan), 3)
        fill_plan = ce.chunk_plan(0, 0x203C, 0x44, True)
        self.assertEqual([c["chunk"] for c in fill_plan], [4, 0x40])
        # Max legal transfer is 64 KiB.
        big = ce.chunk_plan(0, 0x10000, ce.MAX_BYTES, True)
        self.assertEqual(sum(c["chunk"] for c in big), ce.MAX_BYTES)

    def test_validation_fault_matrix(self):
        res0 = [0] * 9
        # Descriptor framing/mode/reserved fields -> 0x57.
        self.assertEqual(
            ce.validate_command(False, 0x100, 0x200, 0x40, 1, 0, res0)[0],
            ce.FAULT_COPY_BAD_DESC)
        self.assertEqual(
            ce.validate_command(False, 0x100, 0x200, 0x40, 0, 1, res0)[0],
            ce.FAULT_COPY_BAD_DESC)
        self.assertEqual(
            ce.validate_command(False, 0x100, 0x200, 0x40, 0, 0,
                                [0] * 8 + [1])[0],
            ce.FAULT_COPY_BAD_DESC)
        self.assertEqual(
            ce.validate_command(True, 4, 0x200, 0x40, 0, 0, res0)[0],
            ce.FAULT_COPY_BAD_DESC)
        self.assertEqual(
            ce.validate_command(True, 0, 0x200, 0x40, 0, 2, res0)[0],
            ce.FAULT_COPY_BAD_DESC)
        # Alignment/range/length -> 0x58 with side/address evidence.
        self.assertEqual(
            ce.validate_command(False, 0x102, 0x200, 0x40, 0, 0, res0),
            (ce.FAULT_COPY_BAD_ARG, 0x102, 1))
        self.assertEqual(
            ce.validate_command(True, 0, 0x200 + 2, 0x40, 0, 0, res0),
            (ce.FAULT_COPY_BAD_ARG, 0x202, 2))
        self.assertEqual(
            ce.validate_command(False, 0x100, 0x200, 0x42, 0, 0, res0),
            (ce.FAULT_COPY_BAD_ARG, 0, 1))
        self.assertEqual(
            ce.validate_command(True, 0, 0x200, ce.MAX_BYTES + 4, 0, 0,
                                res0)[0],
            ce.FAULT_COPY_BAD_ARG)
        self.assertEqual(
            ce.validate_command(False, 1 << 40, 0x200, 0x40, 0, 0, res0),
            (ce.FAULT_COPY_BAD_ARG, 1 << 40, 1))
        self.assertEqual(
            ce.validate_command(False, (1 << 40) - 4, 0x200, 0x10, 0, 0,
                                res0),
            (ce.FAULT_COPY_BAD_ARG, (1 << 40) - 4, 1))
        self.assertEqual(
            ce.validate_command(True, 0, (1 << 40) - 4, 0x10, 0, 0, res0),
            (ce.FAULT_COPY_BAD_ARG, (1 << 40) - 4, 2))
        # Overlap rejected loudly -> 0x59, dst-side evidence.
        self.assertEqual(
            ce.validate_command(False, 0x100, 0x100, 4, 0, 0, res0),
            (ce.FAULT_COPY_OVERLAP, 0x100, 2))
        self.assertEqual(
            ce.validate_command(False, 0x100, 0x104, 0x40, 0, 0, res0),
            (ce.FAULT_COPY_OVERLAP, 0x104, 2))
        self.assertEqual(
            ce.validate_command(False, 0x104, 0x100, 0x40, 0, 0, res0),
            (ce.FAULT_COPY_OVERLAP, 0x100, 2))
        # Adjacent non-overlapping ranges are legal.
        self.assertIsNone(
            ce.validate_command(False, 0x100, 0x140, 0x40, 0, 0, res0)[0])
        self.assertIsNone(
            ce.validate_command(False, 0x140, 0x100, 0x40, 0, 0, res0)[0])
        # Max length and top-of-address-space exact fit are legal.
        self.assertIsNone(
            ce.validate_command(True, 0, ce.MAX_BYTES, ce.MAX_BYTES, 0, 0,
                                res0)[0])
        self.assertIsNone(
            ce.validate_command(False, 0, (1 << 40) - 0x40, 0x40, 0, 0,
                                res0)[0])

    def test_packet_framing_has_copy_fill(self):
        self.assertEqual(pb.PKT_COPY, ce.OPCODE_COPY)
        self.assertEqual(pb.PKT_FILL, ce.OPCODE_FILL)
        self.assertEqual(pb.PKT_OPCODE_BITMAP, 0x3FFF)
        for builder, op in ((pb.copy, pb.PKT_COPY),
                            (pb.fill, pb.PKT_FILL)):
            words = builder(0x40001000, pb.FLAG_FENCE_AFTER)
            self.assertEqual(len(words), 4)
            self.assertEqual(words[0], pb.header(op, 3))
            self.assertEqual(words[1:], [0x40001000, 0, 1])


if __name__ == "__main__":
    unittest.main()
