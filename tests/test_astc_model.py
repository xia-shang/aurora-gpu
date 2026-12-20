"""Focused model tests for the bounded ASTC breadth slice (G6.6r.2)."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from aurora_asm import astc

ROOT = Path(__file__).resolve().parents[1]

THREE_PART = "53b0aa2c051a1e36be9329d0f0b0f1dd"
THREE_PART_ALT = "53700050555555555515000000000000"
CEM8_MIXED = "5300cd2950f479900100a86e5433ca19"
HDR_BLOCKS = {
    "hdr_cem2_4x4": ("5340c0341ed3cf4d847d601a8fe9e726", (2, 2, 2, 255)),
    "hdr_cem3_4x4": ("536048fd9e179b7d3c31a47ecf8bcd3e", (102, 102, 102, 255)),
    "hdr_cem7_4x4": ("53e03e9af9ad02fb5e381fcdfc56817d", (255, 7, 0, 255)),
    "hdr_cem11_4x4": ("5360ffaee77ecdb6da457fd773bf665b", (24, 17, 10, 255)),
    "hdr_cem14_4x4": ("53c03f9af9ad02fb5e381fcdfc56817d", (227, 122, 156, 103)),
    "hdr_cem15_4x4": ("53e03f9af9ad02fb5e381fcdfc56817d", (227, 122, 156, 255)),
    "hdr_cem15_alpha_4x4": ("53e03f9af9ed02fb56281fcdfc56817d", (227, 120, 156, 11)),
    "hdr_void_4x4": ("fcffffffffffffff003c003800340000", (255, 128, 64, 0)),
}


class TestAstcBreadth(unittest.TestCase):
    def test_three_partition_ldr(self) -> None:
        blk = bytes.fromhex(THREE_PART)
        self.assertEqual(astc.decode(16, blk, 0, 0), (153, 0, 97, 255))
        self.assertEqual(astc.decode(17, blk, 0, 0), (153, 0, 97, 255))
        self.assertEqual(astc.decode(16, bytes.fromhex(THREE_PART_ALT), 0, 0),
                         (51, 153, 51, 255))

    def test_four_partition_still_rejected(self) -> None:
        blk = bytes.fromhex("53780050555555555515000000000000")
        with self.assertRaises(astc.AstcError):
            astc.decode(16, blk, 0, 0)

    def test_nonstandard_footprints(self) -> None:
        expected = {
            44: (6, 4), 46: (4, 6), 48: (7, 5), 50: (8, 7),
            52: (9, 8), 54: (9, 9), 56: (11, 9), 58: (11, 11),
        }
        blk = bytes.fromhex(CEM8_MIXED)
        for fmt, dims in expected.items():
            with self.subTest(fmt=fmt):
                self.assertEqual(astc.block_dims(fmt), dims)
                self.assertEqual(astc.block_dims(fmt + 1), dims)
                bw, bh = dims
                for y in range(bh):
                    for x in range(bw):
                        astc.decode(fmt, blk, x, y)
        self.assertEqual(astc.decode(44, blk, 1, 1), (174, 96, 97, 255))
        self.assertEqual(astc.decode(48, blk, 5, 4), (155, 115, 110, 255))

    def test_hdr_blocks_need_opt_in_and_decode_exact_bytes(self) -> None:
        for name, (hx, want) in HDR_BLOCKS.items():
            blk = bytes.fromhex(hx)
            with self.subTest(name=name):
                with self.assertRaises(astc.AstcError):
                    astc.decode(16, blk, 0, 0)
                self.assertEqual(astc.decode(16, blk, 0, 0, hdr=True), want)

    def test_reserved_footprint_ids_rejected(self) -> None:
        for fmt in (60, 61, 62, 63):
            with self.subTest(fmt=fmt):
                with self.assertRaises(ValueError):
                    astc.decode(fmt, bytes(16), 0, 0)

    def test_directed_header_matrix(self) -> None:
        text = (ROOT / "tests/astc_test_blocks.h").read_text(encoding="utf-8")
        pat = re.compile(
            r'\{"([^"]+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*"([0-9a-f]+)",'
            r'\s*(true|false)\}')
        seen = 0
        for m in pat.finditer(text):
            name, fmt, bw, bh, hx, neg = m.groups()
            fmt, bw, bh = int(fmt), int(bw), int(bh)
            blk = bytes.fromhex(hx)
            hdr = name.startswith("hdr_")
            if neg == "true":
                with self.subTest(name=name):
                    with self.assertRaises(astc.AstcError):
                        astc.decode(fmt, blk, 0, 0)
            else:
                for y in range(bh):
                    for x in range(bw):
                        astc.decode(fmt, blk, x, y, hdr=hdr)
            seen += 1
        self.assertGreaterEqual(seen, 70)


if __name__ == "__main__":
    unittest.main()
