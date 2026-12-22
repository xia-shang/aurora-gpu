"""Focused model tests for bounded ASTC breadth (G6.6r.2/G6.6r.3/G6.6r.4)."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from aurora_asm import astc

ROOT = Path(__file__).resolve().parents[1]

THREE_PART = "53b0aa2c051a1e36be9329d0f0b0f1dd"
FOUR_PART_SHARED = "435800404191f1c86efc1f0000000000"
FOUR_PART_CLASS = "435880385ea65297db1f110000000000"
HDR_FOUR_PART = "43580084e291f1a05af71f0000000000"
NEG_FOUR_PART_DUAL = "435c00404191f1c86efc1f0000000000"
NEG_FOUR_PART_ENDPOINTS = "435800504191f1c86efc1f0000000000"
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

    def test_four_partition_shared_and_class_cem(self) -> None:
        shared = bytes.fromhex(FOUR_PART_SHARED)
        # Four partitions in one 4x4 block: shared CEM0, all-zero weights.
        self.assertEqual(astc.decode(16, shared, 0, 0), (20, 20, 20, 255))
        self.assertEqual(astc.decode(17, shared, 0, 0), (20, 20, 20, 255))
        self.assertEqual(astc.decode(16, shared, 2, 1), (100, 100, 100, 255))
        self.assertEqual(astc.decode(16, shared, 0, 1), (201, 201, 201, 255))
        self.assertEqual(astc.decode(16, shared, 1, 1), (241, 241, 241, 255))
        self.assertEqual(astc.decode(16, shared, 3, 3), (241, 241, 241, 255))
        # Non-standard 6x4 footprint uses its own footprint/clamping.
        self.assertEqual(astc.decode(44, shared, 5, 3)[3], 255)

        # Selector 1 per-partition class/M layout: CEM0/1/4/5.
        cls = bytes.fromhex(FOUR_PART_CLASS)
        self.assertEqual(astc.decode(16, cls, 0, 0), (17, 17, 17, 255))
        self.assertEqual(astc.decode(16, cls, 2, 1), (8, 8, 8, 255))
        self.assertEqual(astc.decode(16, cls, 0, 1), (85, 85, 85, 170))
        self.assertEqual(astc.decode(16, cls, 1, 1), (230, 230, 230, 247))

    def test_four_partition_hdr_profile(self) -> None:
        blk = bytes.fromhex(HDR_FOUR_PART)
        with self.assertRaises(astc.AstcError):
            astc.decode(16, blk, 0, 0)
        self.assertEqual(astc.decode(16, blk, 0, 0, hdr=True),
                         (0, 0, 0, 255))
        self.assertEqual(astc.decode(16, blk, 2, 1, hdr=True),
                         (46, 46, 46, 255))
        self.assertEqual(astc.decode(16, blk, 0, 1, hdr=True),
                         (255, 255, 255, 255))
        self.assertEqual(astc.decode(16, blk, 1, 1, hdr=True),
                         (255, 255, 255, 255))

    def test_four_partition_illegal_forms_rejected(self) -> None:
        with self.assertRaises(astc.AstcError):
            astc.decode(16, bytes.fromhex(NEG_FOUR_PART_DUAL), 0, 0)
        with self.assertRaises(astc.AstcError):
            astc.decode(16, bytes.fromhex(NEG_FOUR_PART_ENDPOINTS), 0, 0)
        # Legacy neg_4part exercises four partitions exceeding 18 endpoints.
        with self.assertRaises(astc.AstcError):
            astc.decode(16, bytes.fromhex("53780050555555555515000000000000"),
                        0, 0)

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

    def test_hdr_rgba16f_f16_readback_and_float_conversion(self) -> None:
        # Exact FP16 readback values for the bounded HDR RGBA16F slice.
        expected = {
            "hdr_cem2_4x4": (0x20F2, 0x20F2, 0x20F2, 0x3C00),
            "hdr_cem7_4x4": (0x4DB4, 0x2751, 0x0FF1, 0x3C00),
            "hdr_cem14_4x4": (0x3B20, 0x37AF, 0x38E5, 0x3677),
            "hdr_void_4x4": (0x3C00, 0x3800, 0x3400, 0x0000),
            "cem8_mixed_4x4": (0x3B37, 0x3105, 0x3388, 0x3C00),
            "hdr_four_part_4x4": (0x1400, 0x1400, 0x1400, 0x3C00),
        }
        for i, footprint in enumerate((16, 18, 20, 22, 24, 26, 28, 30,
                                       32, 34, 36, 38, 40, 42)):
            self.assertEqual(astc.block_dims(64 + i),
                             astc.block_dims(footprint))
        for name, want in expected.items():
            blk = (bytes.fromhex(CEM8_MIXED) if name == "cem8_mixed_4x4"
                   else bytes.fromhex(HDR_FOUR_PART)
                   if name == "hdr_four_part_4x4"
                   else bytes.fromhex(HDR_BLOCKS[name][0]))
            add_fmt = 64 + ((16 - 16) // 2)
            with self.subTest(name=name):
                self.assertEqual(astc.decode_hdr_f16(add_fmt, blk, 0, 0),
                                 want)
                self.assertEqual(astc.decode_hdr_f16(16, blk, 0, 0), want)
        self.assertEqual(
            tuple(astc.half_to_f32_bits(v) for v in expected["hdr_void_4x4"]),
            (0x3F800000, 0x3F000000, 0x3E800000, 0x00000000))
        self.assertEqual(astc.half_to_f32_bits(0x3C00), 0x3F800000)
        self.assertEqual(astc.half_to_f32_bits(0x0000), 0x00000000)
        self.assertEqual(astc.half_to_f32_bits(0x8000), 0x80000000)
        self.assertEqual(astc.half_to_f32_bits(0x0001), 0x33800000)
        self.assertEqual(astc.half_to_f32_bits(0x7C00), 0x7F800000)
        self.assertEqual(astc.half_to_f32_bits(0x7E01), 0x7FC02000)
        # Exact unorm16 C/65536 -> half round-to-nearest-even contract.
        for c, half in ((0, 0x0000), (1, 0x0100), (2, 0x0200),
                        (3, 0x0300), (4, 0x0400), (32, 0x1000),
                        (1024, 0x2400), (32768, 0x3800), (65535, 0x3C00)):
            with self.subTest(c=c):
                self.assertEqual(astc.unorm16_to_half(c), half)
        # All finite/non-NaN half words convert to the IEEE binary32 encoding.
        import struct
        for h in range(0x10000):
            if (h >> 10) & 0x1F == 0x1F and (h & 0x3FF):
                continue
            f = struct.unpack("<e", struct.pack("<H", h))[0]
            want = struct.unpack("<I", struct.pack("<f", f))[0]
            if astc.half_to_f32_bits(h) != want:
                self.fail(f"half_to_f32 mismatch for {h:#06x}")

    def test_hdr_rgba16f_loud_rejections(self) -> None:
        # Dual-plane blocks and non-standard footprints reject loudly.
        text = (ROOT / "tests/astc_test_blocks.h").read_text(encoding="utf-8")
        pat = re.compile(
            r'\{"([^"]+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*"([0-9a-f]+)",'
            r'\s*(true|false)\}')
        by_name = {m.group(1): bytes.fromhex(m.group(5))
                   for m in pat.finditer(text)}
        for name in ("cem12_dualplane_4x4", "two_part_dualplane_4x4",
                     "cem12_8x8_dual"):
            with self.subTest(name=name):
                with self.assertRaises(astc.AstcError):
                    astc.decode_hdr_f16(64, by_name[name], 0, 0)
        for fmt in list(range(44, 64)) + list(range(78, 80)):
            with self.subTest(fmt=fmt):
                with self.assertRaises(ValueError):
                    astc.decode_hdr_f16(fmt, bytes(16), 0, 0)
        with self.assertRaises(astc.AstcError):
            astc.decode_hdr_f16(64, bytes(15), 0, 0)
        with self.assertRaises(ValueError):
            astc.decode_hdr_f16(64, bytes(16), 4, 0)
        # All standard footprints' positive directed blocks decode both via
        # additive IDs and direct standard footprint IDs.
        for m in pat.finditer(text):
            name, fmt, bw, bh, hx, neg = m.groups()
            fmt = int(fmt)
            if not (16 <= fmt <= 43):
                continue
            blk = bytes.fromhex(hx)
            if neg == "true":
                # HDR profile mode may accept blocks the default LDR path
                # rejects; the shared f16 differential pins exact semantics.
                continue
            add_fmt = 64 + (fmt - 16) // 2
            try:
                a = astc.decode_hdr_f16(add_fmt, blk, 0, 0)
                b = astc.decode_hdr_f16(fmt, blk, 0, 0)
            except astc.AstcError:
                continue  # dual-plane blocks are loud rejects
            self.assertEqual(a, b, name)

    def test_reserved_footprint_ids_rejected(self) -> None:
        for fmt in (60, 61, 62, 63):
            with self.subTest(fmt=fmt):
                with self.assertRaises(ValueError):
                    astc.decode(fmt, bytes(16), 0, 0)


    def test_volume_contract_standard_footprints_and_slice_parity(self) -> None:
        blk = bytes.fromhex(CEM8_MIXED)
        # Every standard 2D footprint (UNORM/sRGB) decodes identically in the
        # bounded 2D-slice volume contract.
        for fmt in range(16, 44):
            with self.subTest(fmt=fmt):
                self.assertEqual(astc.decode(fmt, blk, 0, 0),
                                 astc.decode(fmt, blk, 0, 0, volume=True))
        # 4x4/6x6/8x8 UNORM/sRGB at edge texels of the footprint.
        for fmt in (16, 17, 18, 19, 20, 21):
            bw, bh = astc.block_dims(fmt)
            with self.subTest(fmt=fmt):
                for x, y in ((0, 0), (bw - 1, 0), (0, bh - 1),
                             (bw - 1, bh - 1)):
                    self.assertEqual(
                        astc.decode(fmt, blk, x, y),
                        astc.decode(fmt, blk, x, y, volume=True))

    def test_volume_contract_loud_rejections(self) -> None:
        blk = bytes.fromhex(CEM8_MIXED)
        # Non-standard 2D footprints (44..59) are outside the volume subset.
        for fmt in range(44, 60):
            with self.subTest(fmt=fmt):
                with self.assertRaises(astc.AstcError):
                    astc.decode(fmt, blk, 0, 0, volume=True)
        # Reserved/3D footprint IDs 60..63 are already outside ASTC.
        for fmt in (60, 61, 62, 63):
            with self.subTest(fmt=fmt):
                with self.assertRaises(ValueError):
                    astc.decode(fmt, blk, 0, 0, volume=True)
        # HDR profile and HDR endpoint blocks are unsupported for volumes.
        hdr = bytes.fromhex(HDR_BLOCKS["hdr_cem7_4x4"][0])
        for hdr_flag in (False, True):
            with self.subTest(hdr_flag=hdr_flag):
                with self.assertRaises(astc.AstcError):
                    astc.decode(16, hdr, 0, 0, hdr=hdr_flag, volume=True)
        # Dual-plane blocks are rejected in the volume contract while still
        # decoding on the 2D path.
        for dual_hex in ("418491293ca451b865cc01c0cc33cc33",
                         "1f2d2b100b57562cf8f3633497116902"):
            dual = bytes.fromhex(dual_hex)
            astc.decode(16, dual, 0, 0)
            with self.assertRaises(astc.AstcError):
                astc.decode(16, dual, 0, 0, volume=True)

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
