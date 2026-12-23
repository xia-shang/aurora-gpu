"""Exact BC1..BC5 shared decode model checks (Batch 14 X1)."""
from __future__ import annotations

import struct
import unittest

from aurora_asm import bc


class TestBcModel(unittest.TestCase):
    def test_block_sizes(self) -> None:
        for fmt in range(4, 12):
            want = 16 if fmt in (6, 7, 8, 9, 11) else 8
            self.assertEqual(bc.block_bytes(fmt), want)
        self.assertTrue(bc.is_compressed(4))
        self.assertTrue(bc.is_compressed(11))
        self.assertFalse(bc.is_compressed(12))

    def test_bc1_four_colour_and_three_colour(self) -> None:
        # Four-colour mode: c0 > c1; indices 0,1,2,3 across texels.
        c0, c1 = 0xF800, 0x001F
        indices = sum((idx & 3) << (2 * t) for t, idx in enumerate((0, 1, 2, 3)))
        blk = struct.pack("<HHI", c0, c1, indices)
        self.assertEqual(bc.decode(4, blk, 0), (255, 0, 0, 255))
        self.assertEqual(bc.decode(4, blk, 1), (0, 0, 255, 255))
        self.assertEqual(bc.decode(4, blk, 2), (170, 0, 85, 255))
        self.assertEqual(bc.decode(4, blk, 3), (85, 0, 170, 255))
        # Three-colour mode: c0 <= c1; index 3 is transparent black.
        ind3 = sum((idx & 3) << (2 * t) for t, idx in enumerate((0, 1, 2, 3)))
        blk3 = struct.pack("<HHI", 0x001F, 0xF800, ind3)
        self.assertEqual(bc.decode(4, blk3, 2)[:3], (127, 0, 127))
        self.assertEqual(bc.decode(4, blk3, 3), (0, 0, 0, 0))

    def test_bc2_bc3_alpha_and_colour(self) -> None:
        # BC2 explicit nibble alpha (a*17) with four-colour block.
        # BC2 = 8-byte explicit alpha + 8-byte colour block.
        alpha64 = 0x76543210
        colour = struct.pack("<HHI", 0xF800, 0x001F, 0)
        blk2 = struct.pack("<Q", alpha64) + colour
        for t in range(8):
            self.assertEqual(bc.decode(6, blk2, t)[3],
                             ((alpha64 >> (4 * t)) & 0xF) * 17)
        # BC3 alpha 8-value mode (a0 > a1) and colour block.
        alpha = bytes([200, 50]) + b"\0" * 6  # index 0 on every texel
        blk3 = alpha + colour
        self.assertEqual(bc.decode(8, blk3, 5), (255, 0, 0, 200))
        # BC3 6-value + 0/255 mode (a0 <= a1): index 6 -> 0, index 7 -> 255.
        bits = (6 << (3 * 0)) | (7 << (3 * 1))
        alpha6 = bytes([10, 200]) + bits.to_bytes(6, "little")
        blk3b = alpha6 + colour
        self.assertEqual(bc.decode(8, blk3b, 0)[3], 0)
        self.assertEqual(bc.decode(8, blk3b, 1)[3], 255)

    def test_bc4_bc5_single_and_dual_alpha(self) -> None:
        a = bytes([255, 0]) + b"\0" * 6  # 8-value mode, index 0 -> 255
        self.assertEqual(bc.decode(10, a, 0), (255, 0, 0, 255))
        b = bytes([0, 255]) + b"\0" * 6  # 8-value mode, index 0 -> 0
        blk5 = a + b
        self.assertEqual(bc.decode(11, blk5, 0), (255, 0, 0, 255))
        blk5b = b + a
        self.assertEqual(bc.decode(11, blk5b, 0), (0, 255, 0, 255))
        with self.assertRaises(ValueError):
            bc.decode(12, bytes(16), 0)


if __name__ == "__main__":
    unittest.main()
