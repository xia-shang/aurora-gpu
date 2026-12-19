"""Unit checks for the A1b host-side packet-stream builder."""

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import packet_builder as pb  # noqa: E402


class TestPacketBuilder(unittest.TestCase):
    def test_header_bit_layout(self):
        h = pb.header(pb.PKT_DRAW, 3)
        self.assertEqual(h >> 30, 3)
        self.assertEqual((h >> 16) & 0x3FFF, 3)
        self.assertEqual(h & 0xFFFF, pb.PKT_DRAW)
        with self.assertRaises(ValueError):
            pb.header(0, 0x4000)
        with self.assertRaises(ValueError):
            pb.header(0x10000, 1)

    def test_payload_layouts(self):
        nop = pb.nop(pb.FLAG_FENCE_AFTER)
        self.assertEqual(len(nop), 2)
        self.assertEqual(nop[0], pb.header(pb.PKT_NOP, 1))
        self.assertEqual(nop[1], 1)

        ts = pb.timestamp(0x1122334455667788, pb.FLAG_IRQ_ON_COMPLETE)
        self.assertEqual(len(ts), 4)
        self.assertEqual(ts[0], pb.header(pb.PKT_TIMESTAMP, 3))
        self.assertEqual(ts[1:], [0x55667788, 0x11223344, 2])

        wr = pb.write_reg(2, 0xCAFE)
        self.assertEqual(wr[1:], [0xCAFE, 2, 0])

        wo = pb.wait_other(0x1234, pb.FLAG_FENCE_AFTER)
        self.assertEqual(wo[0], pb.header(pb.PKT_WAIT_OTHER, 3))
        self.assertEqual(wo[1:], [0x1234, 0, 1])

        qb = pb.query_begin(0x2000)
        self.assertEqual(qb[0], pb.header(pb.PKT_QUERY_BEGIN, 3))
        self.assertEqual(qb[1:], [0x2000, 0, 0])
        qe = pb.query_end(0x2000, pb.FLAG_FENCE_AFTER)
        self.assertEqual(qe[0], pb.header(pb.PKT_QUERY_END, 3))
        self.assertEqual(qe[1:], [0x2000, 0, 1])

        cb = pb.cond_begin(0x4000, pb.FLAG_COND_INVERTED)
        self.assertEqual(cb[0], pb.header(pb.PKT_COND_BEGIN, 3))
        self.assertEqual(cb[1:], [0x4000, 0, 4])
        ce = pb.cond_end()
        self.assertEqual(ce[0], pb.header(pb.PKT_COND_END, 3))
        self.assertEqual(ce[1:], [0, 0, 0])

        for fn, op in ((pb.dispatch, pb.PKT_DISPATCH),
                       (pb.draw, pb.PKT_DRAW),
                       (pb.copy, pb.PKT_COPY),
                       (pb.fill, pb.PKT_FILL)):
            words = fn(0x40001000)
            self.assertEqual(len(words), 4)
            self.assertEqual(words[0], pb.header(op, 3))
            self.assertEqual(words[1:], [0x40001000, 0, 0])

    def test_capability_constants(self):
        self.assertEqual(pb.PKT_CAP, 0x00010301)
        self.assertEqual(pb.PKT_OPCODE_BITMAP, 0x3FFF)
        self.assertEqual(pb.PKT_VERSION, 1)
        self.assertEqual(pb.PKT_HEADER_TYPE, 3)
        self.assertEqual(pb.PKT_MAX_PAYLOAD_DWORDS, 16)

    def test_bytes_le(self):
        self.assertEqual(pb.bytes_le([0x11223344, 0xAABBCCDD]),
                         bytes.fromhex("44332211ddccbbaa"))


if __name__ == "__main__":
    unittest.main()
