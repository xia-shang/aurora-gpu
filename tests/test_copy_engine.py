"""Host/Python model tests for the A5b/A5c bounded COPY/FILL engine."""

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
            src=0x123456789A, dst=0xABCDEF0123, length=0x1235,
            pattern=0xDEADBEEF, mode=1)
        self.assertEqual(len(raw), ce.DESCRIPTOR_BYTES)
        dec = ce.decode_descriptor(raw)
        self.assertEqual(dec["src"], 0x123456789A)
        self.assertEqual(dec["dst"], 0xABCDEF0123)
        self.assertEqual(dec["length"], 0x1235)
        self.assertEqual(dec["pattern"], 0xDEADBEEF)
        self.assertEqual(dec["mode"], 1)
        self.assertEqual(dec["reserved"], [0] * 6)
        self.assertEqual(dec["reserved_nonlist"], [0] * 9)
        self.assertEqual(int.from_bytes(raw[0:8], "little"), 0x123456789A)
        self.assertEqual(int.from_bytes(raw[8:16], "little"), 0xABCDEF0123)
        self.assertEqual(int.from_bytes(raw[16:20], "little"), 0x1235)
        self.assertEqual(int.from_bytes(raw[20:24], "little"), 0xDEADBEEF)
        self.assertEqual(int.from_bytes(raw[24:28], "little"), 1)
        lraw = ce.encode_list_descriptor(0x40001000, 16)
        ldec = ce.decode_descriptor(lraw)
        self.assertEqual(ldec["mode"], ce.MODE_LIST)
        self.assertEqual(ldec["list_count"], 16)
        self.assertEqual(ldec["list_addr"], 0x40001000)
        self.assertEqual(ldec["reserved"], [0] * 6)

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
        # Zero length still validates addresses/range but overlap is empty and
        # byte-granular unaligned addresses are legal.
        code, _addr, _acc = ce.validate_command(
            False, 0x100, 0x100, 0, 0, 0, [0] * 9)
        self.assertIsNone(code)
        code, addr, acc = ce.validate_command(
            True, 0, 0x101, 0, 0, 1, [0] * 9)
        self.assertIsNone(code)
        self.assertEqual(acc, 0)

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

    def test_copy_byte_granular_unaligned(self):
        mem = ce.BoundedMemory(0x20000)
        data = bytes((i * 53 + 7) & 0xFF for i in range(0x300))
        mem.put_bytes(0x100, data)
        cases = [
            (0x100, 0x4000, 1), (0x101, 0x4003, 2),
            (0x103, 0x4102, 3), (0x13F, 0x4201, 5),
            (0x101, 0x4303, 63), (0x17E, 0x4401, 65),
            (0x1FF, 0x4502, 130), (0x100, 0x4600, 0x123),
        ]
        for idx, (src, dst, length) in enumerate(cases):
            ref = bytearray(bytes(mem.data))
            ref[dst:dst + length] = ref[src:src + length]
            stats = {}
            ce.run_copy_fill(mem, False, src, dst, length, stats=stats)
            self.assertEqual(bytes(mem.data), bytes(ref),
                             f"byte/unaligned copy case {idx} mismatch")
            self.assertEqual(stats["bytes"], length)
            self.assertEqual(stats["lines_read"], stats["lines_written"])
            # Restore snapshot for the next independent case.
            mem.data[:] = bytearray(ref)
        self.assertEqual(mem.get_bytes(0x100, len(data)), data)

    def test_copy_memmove_overlap_both_directions(self):
        # dst > src (backwards pass) and dst < src (forwards pass), including
        # unaligned offsets, line/page crossings, and near-64KiB overlap.
        cases = [
            (0x100, 0x104, 0x40),
            (0x100, 0x101, 0x41),
            (0x13F, 0x141, 0x83),
            (0x200, 0x140, 0x77),
            (0x2003, 0x1FFE, 0x51),
            (0x200, 0x200, 0x33),
            (0x1000, 0x1123, 0x400),
        ]
        for idx, (src, dst, length) in enumerate(cases):
            mem = ce.BoundedMemory(0x20000)
            data = bytes((i * 29 + 3) & 0xFF for i in range(0x6000))
            mem.put_bytes(0x800, data)
            # Mark outside sentinels around the union region.
            lo = min(src, dst) - 8
            hi = max(src, dst) + length + 8
            mem.put_bytes(lo, b"\xA5" * (hi - lo))
            src_addr = 0x800 + src
            dst_addr = 0x800 + dst
            before = bytes(mem.data)
            ref = bytearray(before)
            # Python slice assignment uses a temporary copy = memmove.
            ref[dst_addr:dst_addr + length] = before[src_addr:src_addr + length]
            stats = {}
            ce.run_copy_fill(mem, False, src_addr, dst_addr, length,
                             stats=stats)
            self.assertEqual(bytes(mem.data), bytes(ref),
                             f"memmove case {idx} mismatch")
            self.assertEqual(stats["bytes"], length)
        # Maximum 64 KiB bound with overlap.
        mem = ce.BoundedMemory(0x40000)
        payload = bytes((i * 31 + 5) & 0xFF for i in range(ce.MAX_BYTES + 0x200))
        mem.put_bytes(0x1000, payload)
        before = bytes(mem.data)
        src, dst, length = 0x1000, 0x1123, ce.MAX_BYTES
        ref = bytearray(before)
        ref[dst:dst + length] = before[src:src + length]
        stats = {}
        ce.run_copy_fill(mem, False, src, dst, length, stats=stats)
        self.assertEqual(bytes(mem.data), bytes(ref), "64 KiB memmove mismatch")
        self.assertEqual(stats["bytes"], ce.MAX_BYTES)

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
            # Byte-granular lengths and unaligned destinations; word pattern
            # phase starts at the destination's first byte.
            (0x1301, 0x35, 0xDEADBEEF, False,
             (b"\xEF\xBE\xAD\xDE" * 20)[:0x35]),
            (0x1403, 0x85, 0x11223344, False,
             (b"\x44\x33\x22\x11" * 40)[:0x85]),
            (0x1502, 0x45, 0x000000A5, True, b"\xA5" * 0x45),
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
        # Byte-granular chunking and backwards plan.
        bplan = ce.chunk_plan(0x100, 0x104, 0x50, False, backward=True)
        self.assertEqual(sum(c["chunk"] for c in bplan), 0x50)
        self.assertEqual([c["pos"] + c["chunk"] for c in bplan],
                         [0x50, 0x40, 0x3C])
        covered = sorted((c["src_addr"], c["chunk"]) for c in bplan)
        self.assertEqual(covered, [
            (0x100, 0x3C), (0x13C, 0x4), (0x140, 0x10)])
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
        # Byte-granular unaligned addresses and lengths are legal.
        self.assertIsNone(ce.validate_command(
            False, 0x102, 0x203, 0x41, 0, 0, res0)[0])
        self.assertIsNone(ce.validate_command(
            True, 0, 0x203, 0x41, 0x55, 1, res0)[0])
        self.assertIsNone(ce.validate_command(
            False, 0x102, 0x203, 0x41, 0, ce.MODE_REJECT_OVERLAP,
            res0)[0])  # non-overlap is fine with strict policy
        # Range/len faults -> 0x58 with side/address evidence.
        self.assertEqual(
            ce.validate_command(False, 1 << 40, 0x200, 0x40, 0, 0, res0),
            (ce.FAULT_COPY_BAD_ARG, 1 << 40, 1))
        self.assertEqual(
            ce.validate_command(False, 0x100, 1 << 40, 0x40, 0, 0, res0),
            (ce.FAULT_COPY_BAD_ARG, 1 << 40, 2))
        self.assertEqual(
            ce.validate_command(False, 0x100, 0x200, ce.MAX_BYTES + 1, 0, 0,
                                res0)[0],
            ce.FAULT_COPY_BAD_ARG)
        self.assertEqual(
            ce.validate_command(True, 0, 0x200, ce.MAX_BYTES + 4, 0, 0,
                                res0)[0],
            ce.FAULT_COPY_BAD_ARG)
        self.assertEqual(
            ce.validate_command(False, (1 << 40) - 4, 0x200, 0x10, 0, 0,
                                res0),
            (ce.FAULT_COPY_BAD_ARG, (1 << 40) - 4, 1))
        self.assertEqual(
            ce.validate_command(True, 0, (1 << 40) - 4, 0x10, 0, 0, res0),
            (ce.FAULT_COPY_BAD_ARG, (1 << 40) - 4, 2))
        # Default overlap is memmove-valid; strict mode bit2 rejects -> 0x59.
        self.assertIsNone(
            ce.validate_command(False, 0x100, 0x100, 4, 0, 0, res0)[0])
        self.assertIsNone(
            ce.validate_command(False, 0x100, 0x104, 0x40, 0, 0, res0)[0])
        self.assertEqual(
            ce.validate_command(False, 0x100, 0x104, 0x41, 0,
                                ce.MODE_REJECT_OVERLAP, res0),
            (ce.FAULT_COPY_OVERLAP, 0x104, 2))
        self.assertEqual(
            ce.validate_command(False, 0x104, 0x100, 0x41, 0,
                                ce.MODE_REJECT_OVERLAP, res0),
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

    def test_list_validation_and_semantics(self):
        # Top-level list descriptor validation.
        self.assertEqual(
            ce.validate_list_descriptor(False, 0, 0, 0, 0, ce.MODE_LIST,
                                        16, 0x10000, [0] * 6)[0], None)
        self.assertEqual(
            ce.validate_list_descriptor(False, 0, 0, 0, 0, 0, 1, 0x10000,
                                        [0] * 6)[0],
            ce.FAULT_COPY_BAD_DESC)
        self.assertEqual(
            ce.validate_list_descriptor(False, 0, 0, 0, 0, ce.MODE_LIST,
                                        0, 0x10000, [0] * 6)[0],
            ce.FAULT_COPY_BAD_DESC)
        self.assertEqual(
            ce.validate_list_descriptor(False, 0, 0, 0, 0, ce.MODE_LIST,
                                        17, 0x10000, [0] * 6)[0],
            ce.FAULT_COPY_BAD_DESC)
        self.assertEqual(
            ce.validate_list_descriptor(False, 0, 0, 0, 0, ce.MODE_LIST,
                                        1, 0x10002, [0] * 6)[0],
            ce.FAULT_COPY_BAD_DESC)
        self.assertEqual(
            ce.validate_list_descriptor(False, 0, 0, 0, 0, ce.MODE_LIST,
                                        1, 0x10000, [1] + [0] * 5)[0],
            ce.FAULT_COPY_BAD_DESC)
        self.assertEqual(
            ce.validate_list_descriptor(False, 0, 0, 0, 0, ce.MODE_LIST,
                                        1, (1 << 40) - 32, [0] * 6)[0],
            ce.FAULT_COPY_BAD_DESC)
        # Entry list validation: total bound, dest pairwise disjoint, nested
        # list mode rejected.
        entries = [
            {"src": 0x100, "dst": 0x1000, "length": 0x41},
            {"src": 0x200, "dst": 0x2003, "length": 0x55},
        ]
        code, _a, _ac, idx = ce.validate_list_entries(False, entries)
        self.assertIsNone(code)
        self.assertEqual(idx, 0)
        bad_overlap = [
            {"src": 0x100, "dst": 0x1000, "length": 0x41},
            {"src": 0x200, "dst": 0x1040, "length": 4},
        ]
        self.assertEqual(
            ce.validate_list_entries(False, bad_overlap),
            (ce.FAULT_COPY_OVERLAP, 0x1040, 2, 1))
        too_big = [
            {"src": 0x100, "dst": 0x1000, "length": ce.MAX_BYTES},
            {"src": 0x100, "dst": 0x20000, "length": 1},
        ]
        self.assertEqual(
            ce.validate_list_entries(False, too_big),
            (ce.FAULT_COPY_BAD_ARG, 0x20000, 1, 1))
        nested = [
            {"src": 0, "dst": 0, "length": 0, "mode": ce.MODE_LIST},
        ]
        self.assertEqual(
            ce.validate_list_entries(False, nested)[0],
            ce.FAULT_COPY_BAD_DESC)
        # Execute a list sequentially (including an overlapping memmove entry)
        # and verify byte-exact effects.
        mem = ce.BoundedMemory(0x20000)
        payload = bytes((i * 17 + 9) & 0xFF for i in range(0x300))
        mem.put_bytes(0x500, payload)
        mem.put_bytes(0x1000, b"\xCC" * 0x400)
        mem.put_bytes(0x2000, b"\xDD" * 0x400)
        entries = [
            {"src": 0x500, "dst": 0x1000, "length": 0x51},
            {"src": 0x1000, "dst": 0x1004, "length": 0x44},  # memmove entry
            {"src": 0x520, "dst": 0x2003, "length": 0x45},
        ]
        ref = bytearray(bytes(mem.data))
        for e in entries:
            s, d, n = e["src"], e["dst"], e["length"]
            ref[d:d + n] = bytes(ref[s:s + n])
        stats = {}
        agg = ce.run_copy_list(mem, False, entries, stats=stats)
        self.assertEqual(bytes(mem.data), bytes(ref))
        self.assertEqual(agg["entries"], 3)
        self.assertEqual(agg["bytes"], 0x51 + 0x44 + 0x45)
        self.assertEqual(stats["lines_read"], agg["lines_read"])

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
