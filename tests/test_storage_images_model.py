"""Independent clean-room model and unit tests for R32_UINT storage images.

This module intentionally does not import the C++ compiler/backend or the
Vulkan ICD.  It is an independent executable specification for the bounded
G5.xa storage-image slice:

* R32_UINT texels are little-endian 32-bit words at
  ``base + y * row_pitch + x * 4`` with row_pitch = width * 4.
* imageLoad returns ``(r, 0, 0, 1)`` (missing components substitute 0,0,0,1)
  and out-of-range/null coordinates return raw zero, which substitutes to
  ``(0, 0, 0, 1)``.
* imageStore writes only the red component; missing components are discarded;
  out-of-range writes are discarded.
* All eight integer atomics are unsigned 32-bit RMW operations returning the
  pre-update value; out-of-range atomics discard and return zero.
* Unsupported formats, signed/float image atomics, and non-zero sample
  coordinates are rejected loudly.
"""

from __future__ import annotations

import unittest

MASK32 = 0xFFFFFFFF
SUPPORTED_FORMATS = frozenset({"R32_UINT"})
SUPPORTED_ATOMIC_OPS = frozenset({
    "ADD", "MIN", "MAX", "AND", "OR", "XOR", "EXCH", "CAS",
})
UNSUPPORTED_FORMATS = (
    "RGBA8_UNORM", "RGBA32F", "RGBA8_UINT", "RGBA8_SINT",
    "R32_SINT", "RGBA32UI", "R8_UINT",
)
UNSUPPORTED_ATOMIC_OPS = (
    "SUB", "SMIN", "SMAX", "FADD", "EXCH64", "LOAD", "STORE",
)


def validate_storage_format(fmt: str) -> None:
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(
            f"storage image format {fmt} is not supported "
            "(only R32_UINT in this bounded integer slice)")


def validate_atomic_op(op: str) -> None:
    if op not in SUPPORTED_ATOMIC_OPS:
        raise ValueError(
            f"storage image atomic {op} is not supported "
            "(ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS only)")


def validate_texel_pointer(fmt: str, sample: int = 0) -> None:
    validate_storage_format(fmt)
    if sample != 0:
        raise ValueError(
            "OpImageTexelPointer sample must be constant 0 for "
            "single-sampled storage images")


class R32Image:
    """Independent R32_UINT storage image model."""

    def __init__(self, width: int, height: int, words=None):
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")
        self.width = width
        self.height = height
        self.row_pitch = width * 4
        if words is None:
            self.words = [0] * (width * height)
        else:
            self.words = [int(w) & MASK32 for w in words]
            if len(self.words) != width * height:
                raise ValueError("initial word count mismatch")

    def in_range(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def load(self, x: int, y: int) -> tuple[int, int, int, int]:
        if not self.in_range(x, y):
            raw = 0
        else:
            raw = self.words[y * self.width + x]
        return (raw, 0, 0, 1)

    def store(self, x: int, y: int, texel) -> None:
        if isinstance(texel, (tuple, list)):
            if len(texel) != 4:
                raise ValueError("R32_UINT store texel must have 4 components")
            value = texel[0]
        else:
            value = texel
        if self.in_range(x, y):
            self.words[y * self.width + x] = int(value) & MASK32

    def atomic(self, x: int, y: int, op: str, value: int,
               compare: int = 0) -> int:
        validate_atomic_op(op)
        if not self.in_range(x, y):
            return 0
        value &= MASK32
        compare &= MASK32
        idx = y * self.width + x
        old = self.words[idx]
        if op == "ADD":
            new = (old + value) & MASK32
        elif op == "MIN":
            new = min(old, value)
        elif op == "MAX":
            new = max(old, value)
        elif op == "AND":
            new = old & value
        elif op == "OR":
            new = old | value
        elif op == "XOR":
            new = old ^ value
        elif op == "EXCH":
            new = value
        else:  # CAS
            new = value if old == compare else old
        self.words[idx] = new
        return old

    def bytes(self) -> bytes:
        return b"".join(w.to_bytes(4, "little") for w in self.words)


class TestR32StorageImageModel(unittest.TestCase):
    def test_layout_and_load_store_components(self) -> None:
        words = [0x10000000 + i * 0x01020304 for i in range(8 * 5)]
        img = R32Image(8, 5, words)
        self.assertEqual(img.row_pitch, 32)
        self.assertEqual(img.load(7, 4), (words[39], 0, 0, 1))
        self.assertEqual(img.load(0, 0), (words[0], 0, 0, 1))
        # Only the red component is stored; G/B/A are discarded.
        img.store(3, 2, (0xA1B2C3D4, 0x11111111, 0x22222222, 0x33333333))
        self.assertEqual(img.load(3, 2), (0xA1B2C3D4, 0, 0, 1))
        self.assertEqual(img.words[2 * 8 + 3], 0xA1B2C3D4)
        # Little-endian byte layout at base + y*row_pitch + x*4.
        raw = img.bytes()
        off = (2 * img.row_pitch) + 3 * 4
        self.assertEqual(raw[off:off + 4],
                         (0xA1B2C3D4).to_bytes(4, "little"))

    def test_out_of_range_null_guard(self) -> None:
        img = R32Image(4, 3, [0x55AA55AA] * 12)
        before = list(img.words)
        self.assertEqual(img.load(-1, 0), (0, 0, 0, 1))
        self.assertEqual(img.load(4, 0), (0, 0, 0, 1))
        self.assertEqual(img.load(0, 3), (0, 0, 0, 1))
        img.store(100, 100, (0xFFFFFFFF, 1, 2, 3))
        self.assertEqual(img.words, before)
        for op in sorted(SUPPORTED_ATOMIC_OPS):
            self.assertEqual(img.atomic(100, 100, op, 7, 0), 0)
        self.assertEqual(img.words, before)
        # Null descriptor: width == 0 / height == 0 (no valid texels).
        null_img = R32Image(1, 1)
        null_img.width = 0
        null_img.height = 0
        self.assertEqual(null_img.load(0, 0), (0, 0, 0, 1))
        self.assertEqual(null_img.atomic(0, 0, "ADD", 1), 0)

    def test_all_atomic_ops_and_return_contract(self) -> None:
        img = R32Image(3, 1, [10, 20, 0x80000000])
        # ADD wraps modulo 2^32 and returns old.
        self.assertEqual(img.atomic(0, 0, "ADD", 0xFFFFFFFF), 10)
        self.assertEqual(img.words[0], 9)
        # Unsigned MIN/MAX must differ from signed comparisons.
        self.assertEqual(img.atomic(2, 0, "MIN", 0x7FFFFFFF), 0x80000000)
        self.assertEqual(img.words[2], 0x7FFFFFFF)
        self.assertEqual(img.atomic(2, 0, "MAX", 0x80000000), 0x7FFFFFFF)
        self.assertEqual(img.words[2], 0x80000000)
        # Bitwise selectors.
        img.store(1, 0, 0xF0F0F0F0)
        self.assertEqual(img.atomic(1, 0, "AND", 0x0FF00FF0), 0xF0F0F0F0)
        self.assertEqual(img.words[1], 0x00F000F0)
        self.assertEqual(img.atomic(1, 0, "OR", 0x000F0005), 0x00F000F0)
        self.assertEqual(img.words[1], 0x00FF00F5)
        self.assertEqual(img.atomic(1, 0, "XOR", 0xA5A5A5A5), 0x00FF00F5)
        self.assertEqual(img.words[1], 0xA55AA550)
        # Exchange and compare-exchange success/failure.
        self.assertEqual(img.atomic(1, 0, "EXCH", 0x12345678), 0xA55AA550)
        self.assertEqual(img.words[1], 0x12345678)
        self.assertEqual(img.atomic(1, 0, "CAS", 0xCAFEBABE, 0x12345678),
                         0x12345678)
        self.assertEqual(img.words[1], 0xCAFEBABE)
        self.assertEqual(img.atomic(1, 0, "CAS", 0xDEADBEEF, 0x12345678),
                         0xCAFEBABE)
        self.assertEqual(img.words[1], 0xCAFEBABE)

    def test_shader_sequence_reference(self) -> None:
        """Recompute the 32-lane shader sequence from tests/shaders."""
        lanes = 32
        src_words = [(0x10203040 + i * 0x01030507) & MASK32
                     for i in range(40)]
        atom_words = []
        for i in range(40):
            if i < lanes:
                atom_words.append((0x80000000 + i) & MASK32)
            elif i == lanes:
                atom_words.append(0)
            else:
                atom_words.append((0xDEAD0000 + i) & MASK32)
        src = R32Image(8, 5, src_words)
        dst = R32Image(8, 5, [(0xCCCC0000 + i) & MASK32 for i in range(40)])
        atom = R32Image(8, 5, atom_words)
        old = [[0] * 9 for _ in range(lanes)]
        final = [0] * lanes
        for i in range(lanes):
            x, y = i & 7, i >> 3
            v = src.load(x, y)
            self.assertEqual(v, (src_words[i], 0, 0, 1))
            dst.store(x, y, (v[0] ^ 0x11223344, 0x11111111, 0x22222222,
                             0x33333333))
            o = old[i]
            o[0] = atom.atomic(x, y, "ADD", 0x01020304)
            o[1] = atom.atomic(x, y, "MIN", 0x7FFFFFF0)
            o[2] = atom.atomic(x, y, "MAX", 0x80000010)
            o[3] = atom.atomic(x, y, "AND", 0xF0F0F0F0)
            o[4] = atom.atomic(x, y, "OR", 0x0F0F0005)
            o[5] = atom.atomic(x, y, "XOR", 0xA5A5000F)
            o[6] = atom.atomic(x, y, "EXCH", 0xDEADBEEF ^ i)
            o[7] = atom.atomic(x, y, "CAS", 0x12345678 + i,
                               0xDEADBEEF ^ i)
            o[8] = atom.atomic(x, y, "CAS", 0xFFFFFFFF, 0xDEADBEEF ^ i)
            final[i] = atom.load(x, y)[0]
        # Unsigned MIN after ADD must select 0x7FFFFFF0 for every lane.
        self.assertTrue(all(row[1] == (0x81020304 + row_index) & MASK32
                            for row_index, row in enumerate(old)))
        self.assertTrue(all(row[2] == 0x7FFFFFF0 for row in old))
        self.assertTrue(all(row[7] == ((0xDEADBEEF ^ index) & MASK32)
                            for index, row in enumerate(old)))
        self.assertTrue(all(row[8] == ((0x12345678 + index) & MASK32)
                            for index, row in enumerate(old)))
        self.assertTrue(all(final[i] == ((0x12345678 + i) & MASK32)
                            for i in range(lanes)))
        # Out-of-range and contention row semantics.
        self.assertEqual(atom.load(100, 100), (0, 0, 0, 1))
        self.assertEqual(atom.atomic(100, 100, "ADD", 1), 0)
        cont_old = []
        for _ in range(lanes):
            cont_old.append(atom.atomic(0, 4, "ADD", 1))
        self.assertEqual(sorted(cont_old), list(range(lanes)))
        self.assertEqual(atom.load(0, 4), (lanes, 0, 0, 1))
        # OOB store was discarded; row-4 sentinel texels stay unchanged.
        dst.store(100, 100, (0xAAAAAAAA, 1, 2, 3))
        self.assertEqual(dst.load(0, 4),
                         ((0xCCCC0000 + 32) & MASK32, 0, 0, 1))
        self.assertTrue(all(dst.words[32 + j] ==
                            ((0xCCCC0000 + 32 + j) & MASK32)
                            for j in range(8)))

    def test_loud_unsupported_matrix(self) -> None:
        for fmt in UNSUPPORTED_FORMATS:
            with self.subTest(format=fmt):
                with self.assertRaises(ValueError):
                    validate_storage_format(fmt)
        for op in UNSUPPORTED_ATOMIC_OPS:
            with self.subTest(op=op):
                with self.assertRaises(ValueError):
                    validate_atomic_op(op)
        with self.assertRaises(ValueError):
            validate_texel_pointer("R32_UINT", sample=1)
        with self.assertRaises(ValueError):
            validate_texel_pointer("RGBA8_UNORM", sample=0)
        validate_texel_pointer("R32_UINT", sample=0)
        for fmt in SUPPORTED_FORMATS:
            validate_storage_format(fmt)
        for op in SUPPORTED_ATOMIC_OPS:
            validate_atomic_op(op)


if __name__ == "__main__":
    unittest.main()
