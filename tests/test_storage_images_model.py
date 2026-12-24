"""Independent clean-room model and unit tests for bounded storage images.

This module intentionally does not import the C++ compiler/backend or the
Vulkan ICD.  It is an independent executable specification for the G5.xc
bounded storage-image breadth:

* R32_UINT (8x5 model): little-endian 32-bit words at
  ``base + y * row_pitch + x * 4``, unsigned RMW atomics.
* R32_SINT: the same 4-byte layout with signed component interpretation,
  raw-bit stores and signed R32_SINT image atomics (ADD/SUB/SMIN/SMAX/AND/OR/
  XOR/EXCH/CAS; signed MIN/MAX semantics).
* RGBA16F: little-endian packed binary16 texels at
  ``base + y * row_pitch + x * 8`` (row_pitch = width * 8); imageLoad widens
  each half exactly to binary32 (preserving NaN payloads/subnormals/signed
  zeros) and imageStore rounds binary32 to binary16 with round-to-nearest-even,
  overflow to infinity and canonical quiet NaN (sign preserved, payload 0x200).
  Out-of-range loads return ``+0.0`` bits and out-of-range stores are dropped.
* RGBA8_UINT/RGBA8_SINT: one 4-byte little-endian packed texel, component 0
  in the low byte; imageLoad unpacks each byte (uint 0..255 or signed -128..127)
  and imageStore saturates each component then packs the low 8 bits.
* All supported formats accept only STORAGE/TRANSFER usage with STORAGE
  required; image atomics are limited to scalar R32_UINT/R32_SINT.
"""

from __future__ import annotations

import random
import struct
import unittest

MASK16 = 0xFFFF
MASK32 = 0xFFFFFFFF
SUPPORTED_FORMATS = frozenset({
    "RGBA8_UNORM", "RGBA8_UINT", "RGBA8_SINT", "R32F",
    "R32_UINT", "R32_SINT", "RGBA16F", "RGBA16_UINT", "RGBA16_SINT",
    "R8_UINT", "R8_SINT", "R16_UINT", "R16_SINT", "R16F",
    "RG16_UINT", "RG16_SINT", "RG16F",
})
ATOMIC_FORMATS = frozenset({"R32_UINT", "R32_SINT"})
UNSIGNED_ATOMIC_OPS = frozenset({
    "ADD", "MIN", "MAX", "AND", "OR", "XOR", "EXCH", "CAS",
})
SIGNED_ATOMIC_OPS = frozenset({
    "ADD", "SUB", "SMIN", "SMAX", "AND", "OR", "XOR", "EXCH", "CAS",
})
SUPPORTED_ATOMIC_OPS = UNSIGNED_ATOMIC_OPS | SIGNED_ATOMIC_OPS
UNSUPPORTED_FORMATS = (
    "RGBA32F", "RGBA8_SNORM", "RGBA32UI", "R16_UNORM",
    "R16G16_UNORM", "R8G8_UINT", "R16G16B16A16_UNORM", "R32F64",
)
UNSUPPORTED_ATOMIC_OPS = (
    "UMIN_ON_SIGNED", "SMAX_ON_UNSIGNED", "FADD", "EXCH64", "LOAD", "STORE",
    "MIN64",
)
STORAGE_USAGE_ALLOWED = frozenset({
    "STORAGE", "TRANSFER_SRC", "TRANSFER_DST",
})


def validate_storage_format(fmt: str) -> None:
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(
            f"storage image format {fmt} is not supported "
            "(supported: RGBA8_UNORM/UINT/SINT, R32_UINT/SINT/F, "
            "RGBA16F/UINT/SINT, R8/R16/RG16 UINT/SINT/SFLOAT)")


def validate_atomic_op(op: str, fmt: str = "R32_UINT",
                       signed: bool | None = None) -> None:
    if signed is None:
        signed = fmt == "R32_SINT"
    allowed = SIGNED_ATOMIC_OPS if signed else UNSIGNED_ATOMIC_OPS
    if op not in allowed:
        raise ValueError(
            f"storage image atomic {op} is not supported for "
            f"{'R32_SINT' if signed else 'R32_UINT'} "
            "(signed: ADD/SUB/SMIN/SMAX/AND/OR/XOR/EXCH/CAS; "
            "unsigned: ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS)")


def validate_texel_pointer(fmt: str, sample: int = 0) -> None:
    validate_storage_format(fmt)
    if fmt not in ATOMIC_FORMATS:
        raise ValueError(
            "storage image atomics require R32_UINT or R32_SINT; "
            "floating-point RGBA8_UNORM/RGBA16F, packed RGBA8/R8/R16/RG16 "
            "integer and 64-bit image atomics are not supported")
    if sample != 0:
        raise ValueError(
            "OpImageTexelPointer sample must be constant 0 for "
            "single-sampled storage images")


def validate_image_usage(fmt: str, usage) -> None:
    validate_storage_format(fmt)
    u = set(usage)
    if not u or "STORAGE" not in u or not u <= STORAGE_USAGE_ALLOWED:
        raise ValueError(
            f"storage image format {fmt} usage {sorted(u)} is outside the "
            "bounded STORAGE|TRANSFER_SRC|TRANSFER_DST subset with STORAGE "
            "required")


def signed32(word: int) -> int:
    word &= MASK32
    return word - (1 << 32) if word & 0x80000000 else word


def f16_to_f32_bits(h: int) -> int:
    """Independent IEEE binary16 -> binary32 bit conversion."""
    h &= MASK16
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        if mant == 0:
            return sign
        e = -14
        while not (mant & 0x400):
            mant <<= 1
            e -= 1
        mant &= 0x3FF
        return sign | ((e + 127) << 23) | (mant << 13)
    if exp == 31:
        return sign | 0x7F800000 | (mant << 13)
    return sign | ((exp - 15 + 127) << 23) | (mant << 13)


def f32_to_f16_bits(x: int) -> int:
    """Independent binary32 -> binary16 conversion (RNE, canonical NaN)."""
    x &= MASK32
    sign = (x >> 16) & 0x8000
    exp = (x >> 23) & 0xFF
    mant = x & 0x7FFFFF
    if exp == 0xFF:
        return sign | 0x7C00 | (0x200 if mant else 0)
    e = int(exp) - 112
    if e >= 31:
        return sign | 0x7C00
    if e <= 0:
        if e < -10:
            return sign
        mant |= 0x800000
        sh = 14 - e
        half = mant >> sh
        rem = mant & ((1 << sh) - 1)
        halfway = 1 << (sh - 1)
        if rem > halfway or (rem == halfway and (half & 1)):
            half += 1
        return sign | half
    half = (e << 10) | (mant >> 13)
    rem = mant & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (half & 1)):
        half += 1
    return sign | half


def f32_bits_to_float(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & MASK32))[0]


def float_to_f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


class R32Image:
    """Independent R32_UINT / R32_SINT storage image model."""

    def __init__(self, width: int, height: int, words=None,
                 signed: bool = False):
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")
        self.width = width
        self.height = height
        self.row_pitch = width * 4
        self.signed = bool(signed)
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
        if self.signed:
            return (signed32(raw), 0, 0, 1)
        return (raw, 0, 0, 1)

    def store(self, x: int, y: int, texel) -> None:
        if isinstance(texel, (tuple, list)):
            if len(texel) != 4:
                raise ValueError("R32 store texel must have 4 components")
            value = texel[0]
        else:
            value = texel
        if self.in_range(x, y):
            self.words[y * self.width + x] = int(value) & MASK32

    def atomic(self, x: int, y: int, op: str, value: int,
               compare: int = 0) -> int:
        validate_atomic_op(op, signed=self.signed)
        if not self.in_range(x, y):
            return 0
        value &= MASK32
        compare &= MASK32
        idx = y * self.width + x
        old = self.words[idx]
        if op == "ADD":
            new = (old + value) & MASK32
        elif op == "SUB":
            new = (old - value) & MASK32
        elif op == "MIN":
            new = min(old, value)
        elif op == "MAX":
            new = max(old, value)
        elif op == "SMIN":
            new = (min(signed32(old), signed32(value)) & MASK32)
        elif op == "SMAX":
            new = (max(signed32(old), signed32(value)) & MASK32)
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
        return signed32(old) if self.signed else old

    def bytes(self) -> bytes:
        return b"".join(w.to_bytes(4, "little") for w in self.words)


class RGBA16FImage:
    """Independent packed binary16 RGBA storage image model."""

    def __init__(self, width: int, height: int, halfs=None):
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")
        self.width = width
        self.height = height
        self.row_pitch = width * 8
        if halfs is None:
            self.halfs = [0] * (width * height * 4)
        else:
            self.halfs = [int(h) & MASK16 for h in halfs]
            if len(self.halfs) != width * height * 4:
                raise ValueError("initial half component count mismatch")

    def in_range(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def _base(self, x: int, y: int) -> int:
        return (y * self.width + x) * 4

    def texel_halfs(self, x: int, y: int) -> tuple[int, int, int, int]:
        base = self._base(x, y)
        return tuple(self.halfs[base + c] for c in range(4))

    def load_bits(self, x: int, y: int) -> tuple[int, int, int, int]:
        if not self.in_range(x, y):
            return (0, 0, 0, 0)
        base = self._base(x, y)
        return tuple(f16_to_f32_bits(self.halfs[base + c])
                     for c in range(4))

    def store_bits(self, x: int, y: int, bits) -> None:
        if len(bits) != 4:
            raise ValueError("RGBA16F store requires 4 floats")
        if self.in_range(x, y):
            base = self._base(x, y)
            for c in range(4):
                self.halfs[base + c] = f32_to_f16_bits(int(bits[c]))

    def load(self, x: int, y: int) -> tuple[float, float, float, float]:
        return tuple(f32_bits_to_float(b) for b in self.load_bits(x, y))

    def store(self, x: int, y: int, floats) -> None:
        if len(floats) != 4:
            raise ValueError("RGBA16F store requires 4 floats")
        self.store_bits(x, y, [float_to_f32_bits(v) for v in floats])

    def bytes(self) -> bytes:
        return b"".join(h.to_bytes(2, "little") for h in self.halfs)


class RGBA8IntImage:
    """Independent RGBA8_UINT / RGBA8_SINT packed byte storage image model."""

    def __init__(self, width: int, height: int, words=None,
                 signed: bool = False):
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")
        self.width = width
        self.height = height
        self.row_pitch = width * 4
        self.signed = bool(signed)
        if words is None:
            self.words = [0] * (width * height)
        else:
            self.words = [int(w) & MASK32 for w in words]
            if len(self.words) != width * height:
                raise ValueError("initial word count mismatch")

    def in_range(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    @staticmethod
    def _unpack_byte(byte: int, signed: bool) -> int:
        byte &= 0xFF
        if signed and byte & 0x80:
            return byte - 256
        return byte

    @staticmethod
    def _clamp_component(value: int, signed: bool) -> int:
        value = int(value)
        if signed:
            return max(-128, min(127, value))
        return max(0, min(255, value))

    def load(self, x: int, y: int) -> tuple[int, int, int, int]:
        raw = self.words[y * self.width + x] if self.in_range(x, y) else 0
        return tuple(self._unpack_byte((raw >> (8 * c)) & 0xFF, self.signed)
                     for c in range(4))

    def store(self, x: int, y: int, texel) -> None:
        if not isinstance(texel, (tuple, list)) or len(texel) != 4:
            raise ValueError("RGBA8 integer store requires 4 components")
        if not self.in_range(x, y):
            return
        word = 0
        for c in range(4):
            v = self._clamp_component(texel[c], self.signed) & 0xFF
            word |= v << (8 * c)
        self.words[y * self.width + x] = word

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
        for op in sorted(UNSIGNED_ATOMIC_OPS):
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
        """Recompute the 32-lane R32_UINT shader sequence from tests/shaders."""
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


class TestR32SintStorageImageModel(unittest.TestCase):
    def test_signed_components_layout_and_oob(self) -> None:
        words = [0x80000000, 0xFFFFFFFF, 0x7FFFFFFF, 0x00000001] * 2
        img = R32Image(4, 2, words, signed=True)
        self.assertEqual(img.row_pitch, 16)
        self.assertEqual(img.load(0, 0), (-2147483648, 0, 0, 1))
        self.assertEqual(img.load(1, 0), (-1, 0, 0, 1))
        self.assertEqual(img.load(2, 0), (2147483647, 0, 0, 1))
        self.assertEqual(img.load(3, 0), (1, 0, 0, 1))
        img.store(2, 1, (-123456789, 7, -9, 11))
        self.assertEqual(img.words[1 * 4 + 2], int(-123456789) & MASK32)
        self.assertEqual(img.load(2, 1), (-123456789, 0, 0, 1))
        raw = img.bytes()
        off = img.row_pitch + 2 * 4
        self.assertEqual(raw[off:off + 4],
                         (int(-123456789) & MASK32).to_bytes(4, "little"))
        # Out-of-range load and store guards.
        before = list(img.words)
        self.assertEqual(img.load(100, 100), (0, 0, 0, 1))
        self.assertEqual(img.load(-1, 0), (0, 0, 0, 1))
        img.store(100, 100, (1, 2, 3, 4))
        self.assertEqual(img.words, before)
        # S6.1 signed R32_SINT atomics: signed MIN/MAX, wrap ADD/SUB.
        self.assertEqual(img.atomic(0, 0, "ADD", -1), -2147483648)
        self.assertEqual(img.load(0, 0)[0], 2147483647)
        self.assertEqual(img.atomic(0, 0, "SUB", -1), 2147483647)
        self.assertEqual(img.load(0, 0)[0], -2147483648)
        # Signed MIN/MAX differ from unsigned on 0x80000000.
        self.assertEqual(img.atomic(1, 0, "SMIN", -1), -1)
        self.assertEqual(img.load(1, 0)[0], -1)
        self.assertEqual(img.atomic(1, 0, "SMAX", 7), -1)
        self.assertEqual(img.load(1, 0)[0], 7)
        self.assertEqual(img.atomic(1, 0, "AND", 0xFF), 7)
        self.assertEqual(img.atomic(1, 0, "OR", 0x100), 7)
        self.assertEqual(img.atomic(1, 0, "XOR", 3), 0x107)
        self.assertEqual(img.atomic(1, 0, "EXCH", 0xCAFEBABE), 0x104)
        self.assertEqual(img.load(1, 0)[0], signed32(0xCAFEBABE))
        self.assertEqual(img.atomic(1, 0, "CAS", 0x1234, 0xCAFEBABE),
                         signed32(0xCAFEBABE))
        self.assertEqual(img.atomic(1, 0, "CAS", 0x1234, 0xCAFEBABE),
                         0x1234)
        self.assertEqual(img.atomic(100, 100, "SMIN", 1), 0)
        with self.assertRaises(ValueError):
            img.atomic(0, 0, "MIN", 1)  # unsigned selector on signed format
        validate_texel_pointer("R32_SINT", 0)
        with self.assertRaises(ValueError):
            validate_texel_pointer("R32_SINT", 1)
        with self.assertRaises(ValueError):
            img.atomic(0, 0, "UMIN", 1)


    def test_shader_sequence_reference(self) -> None:
        lanes = 32
        width, height = 8, 4
        src_words = []
        for i in range(width * height):
            if i & 1:
                src_words.append((0xFF000000 + i * 0x01020304) & MASK32)
            else:
                src_words.append((0x80000000 + i * 0x0F0F0F0F) & MASK32)
        src = R32Image(width, height, src_words, signed=True)
        dst = R32Image(width, height, [(0xCCCC0000 + i) & MASK32
                                       for i in range(width * height)],
                       signed=True)
        out_words = [0] * 320
        for i in range(lanes):
            x, y = i & 7, i >> 3
            v = src.load(x, y)
            out_words[i * 4 + 0] = v[0] & MASK32
            out_words[i * 4 + 1] = v[1] & MASK32
            out_words[i * 4 + 2] = v[2] & MASK32
            out_words[i * 4 + 3] = v[3] & MASK32
            ov = src.load(100, 100)
            for c in range(4):
                out_words[128 + i * 4 + c] = ov[c] & MASK32
            out_words[256 + i * 2 + 0] = width
            out_words[256 + i * 2 + 1] = height
            dst.store(x, y, (signed32(src_words[i] + i), 7, -9, 11))
        # OOB store is dropped; imageStore keeps only the red component.
        dst.store(100, 100, (1234567, 0, 0, 0))
        for i in range(lanes):
            self.assertEqual(out_words[i * 4 + 1: i * 4 + 4], [0, 0, 1])
            self.assertEqual(out_words[128 + i * 4: 128 + i * 4 + 4],
                             [0, 0, 0, 1])
            self.assertEqual(out_words[256 + i * 2: 256 + i * 2 + 2],
                             [8, 4])
            self.assertEqual(dst.words[i], (src_words[i] + i) & MASK32)


    def test_signed_atomic_shader_sequence_reference(self) -> None:
        lanes = 32
        width, height = 8, 4
        atom_words = [(0x80000000 + i) & MASK32 for i in range(width * height)]
        atom = R32Image(width, height, atom_words, signed=True)
        old = [[0] * 9 for _ in range(lanes)]
        final = [0] * lanes
        for i in range(lanes):
            x, y = i & 7, i >> 3
            o = old[i]
            o[0] = atom.atomic(x, y, "ADD", 0x01020304)
            o[1] = atom.atomic(x, y, "SMIN", 0x7FFFFFF0)
            o[2] = atom.atomic(x, y, "SMAX", -2147483648)
            o[3] = atom.atomic(x, y, "AND", 0x70F0F0F0)
            o[4] = atom.atomic(x, y, "OR", 0x0F0F0005)
            o[5] = atom.atomic(x, y, "XOR", 0x05A5000F)
            o[6] = atom.atomic(x, y, "EXCH", 0x5EADBEEF ^ i)
            o[7] = atom.atomic(x, y, "CAS", 0x12345678 + i, 0x5EADBEEF ^ i)
            o[8] = atom.atomic(x, y, "CAS", 0x7FFFFFFF, 0x5EADBEEF ^ i)
            final[i] = atom.load(x, y)[0]
        for i in range(lanes):
            signed_min = min(signed32((0x80000000 + i + 0x01020304) & MASK32),
                             0x7FFFFFF0)
            self.assertEqual(old[i][1], signed_min)
            self.assertEqual(old[i][2], signed_min)
            self.assertEqual(final[i],
                             signed32((0x12345678 + i) & MASK32))
        self.assertEqual(atom.atomic(100, 100, "ADD", 1), 0)


class TestRGBA8IntStorageImageModel(unittest.TestCase):
    def test_unsigned_layout_load_store_and_oob(self) -> None:
        img = RGBA8IntImage(2, 2, [0x04030201, 0xE1D2C3B4,
                                   0x7F80FF00, 0x12345678])
        self.assertEqual(img.row_pitch, 8)
        self.assertEqual(img.load(0, 0), (1, 2, 3, 4))
        self.assertEqual(img.load(1, 0), (0xB4, 0xC3, 0xD2, 0xE1))
        self.assertEqual(img.load(100, 100), (0, 0, 0, 0))
        img.store(0, 0, (300, 255, 256, -1))
        self.assertEqual(img.load(0, 0), (255, 255, 255, 0))
        self.assertEqual(img.words[0], (0 << 24) | (255 << 16) |
                         (255 << 8) | 255)
        before = list(img.words)
        img.store(-1, 0, (1, 2, 3, 4))
        self.assertEqual(img.words, before)
        with self.assertRaises(ValueError):
            validate_texel_pointer("RGBA8_UINT", 0)

    def test_signed_layout_load_store_and_oob(self) -> None:
        img = RGBA8IntImage(2, 1, [0x04030201, 0x81FF7F80], signed=True)
        self.assertEqual(img.row_pitch, 8)
        self.assertEqual(img.load(0, 0), (1, 2, 3, 4))
        self.assertEqual(img.load(1, 0), (-128, 127, -1, -127))
        self.assertEqual(img.load(2, 0), (0, 0, 0, 0))
        # Signed saturation to [-128, 127].
        img.store(0, 0, (300, -300, 127, -128))
        self.assertEqual(img.load(0, 0), (127, -128, 127, -128))
        self.assertEqual(img.words[0], 0x807F807F)
        before = list(img.words)
        img.store(100, 100, (1, 2, 3, 4))
        self.assertEqual(img.words, before)
        with self.assertRaises(ValueError):
            validate_texel_pointer("RGBA8_SINT", 0)

    def test_shader_sequence_reference(self) -> None:
        width, height = 8, 4
        src_words = [(0x10203040 + i * 0x01030507) & MASK32
                     for i in range(width * height)]
        src_u = RGBA8IntImage(width, height, src_words)
        dst_u = RGBA8IntImage(width, height, [0xCCCCCCCC] * width * height)
        src_s = RGBA8IntImage(width, height, src_words, signed=True)
        dst_s = RGBA8IntImage(width, height, [0xCCCCCCCC] * width * height,
                              signed=True)
        for i in range(32):
            x, y = i & 7, i >> 3
            v = src_u.load(x, y)
            dst_u.store(x, y, (v[0] + i, v[1] ^ 0xFF, 300 + i, 0xFFFFFFF0))
            self.assertEqual(src_u.load(100, 100), (0, 0, 0, 0))
            sv = src_s.load(x, y)
            dst_s.store(x, y, (sv[0] - i, -sv[1], 300 - i, -300 - i))
        dst_u.store(100, 100, (1, 2, 3, 4))
        dst_s.store(100, 100, (1, 2, 3, 4))
        for i in range(32):
            x, y = i & 7, i >> 3
            v = src_u.load(x, y)
            self.assertEqual(dst_u.load(x, y),
                             (min(255, v[0] + i), v[1] ^ 0xFF,
                              min(255, 300 + i), 255))
            sv = src_s.load(x, y)
            self.assertEqual(dst_s.load(x, y),
                             (max(-128, min(127, sv[0] - i)),
                              max(-128, min(127, -sv[1])),
                              max(-128, min(127, 300 - i)),
                              max(-128, min(127, -300 - i))))


class TestRGBA16FStorageImageModel(unittest.TestCase):
    def test_half_to_float_exact_all_patterns(self) -> None:
        for h in range(0x10000):
            got = f16_to_f32_bits(h)
            f = struct.unpack("<e", struct.pack("<H", h))[0]
            want = struct.unpack("<I", struct.pack("<f", f))[0]
            self.assertEqual(got, want, f"half {h:#06x}")

    def test_float_to_half_rne_edges_and_random(self) -> None:
        directed = [
            0x00000000, 0x80000000, 0x00000001, 0x007FFFFF,
            0x00800000, 0x33000000, 0x33000001, 0x33800000,
            0x387FC000, 0x387FE000, 0x38800000, 0x3F800000,
            0xBF800000, 0x3F801000, 0x3F803000, 0x477FE000,
            0x477FF000, 0x47800000, 0x7F7FFFFF, 0xFF800000,
            0x7FC00000, 0x7F800001, 0xFFC12345, 0x00000002,
            0x00400000, 0x3EAAAAAB, 0x3EAAAAAA, 0x40490FDB,
            0x7F000000, 0xFF000000,
        ]
        rng = random.Random(0x16F5C)
        for _ in range(5000):
            directed.append(rng.getrandbits(32))
        for bits in directed:
            got = f32_to_f16_bits(bits)
            exp = (bits >> 23) & 0xFF
            mant = bits & 0x7FFFFF
            if exp == 0xFF and mant:
                want = ((bits >> 16) & 0x8000) | 0x7E00
            else:
                f = struct.unpack("<f", struct.pack("<I", bits))[0]
                try:
                    want = struct.unpack("<H", struct.pack("<e", f))[0]
                except OverflowError:
                    want = ((bits >> 16) & 0x8000) | 0x7C00
            self.assertEqual(got, want, f"f32 {bits:#010x}")

    def test_layout_load_store_and_oob(self) -> None:
        halfs = []
        for t in range(4):
            for c in range(4):
                halfs.append((t * 0x1111 + c * 0x101) & MASK16)
        img = RGBA16FImage(2, 2, halfs)
        self.assertEqual(img.row_pitch, 16)
        self.assertEqual(img.load_bits(1, 1),
                         tuple(f16_to_f32_bits(halfs[12 + c])
                               for c in range(4)))
        # Store rounds to binary16 and keeps little-endian component order.
        img.store_bits(0, 0, (0x3F801000, 0x3F803000, 0x7FC12345,
                              0x7F800000))
        self.assertEqual(img.texel_halfs(0, 0),
                         (0x3C00, 0x3C02, 0x7E00, 0x7C00))
        img.store(1, 0, (1.0, -2.0, 0.0, -0.0))
        self.assertEqual(img.texel_halfs(1, 0),
                         (0x3C00, 0xC000, 0x0000, 0x8000))
        raw = img.bytes()
        off = 0 * img.row_pitch + 1 * 8 + 2 * 2
        self.assertEqual(raw[off:off + 2], (0x0000).to_bytes(2, "little"))
        # Out-of-range loads return +0.0 bits; stores are discarded.
        before = list(img.halfs)
        self.assertEqual(img.load_bits(100, 100), (0, 0, 0, 0))
        self.assertEqual(img.load_bits(-1, 0), (0, 0, 0, 0))
        img.store_bits(100, 100, (0x3F800000,) * 4)
        self.assertEqual(img.halfs, before)

    def test_shader_sequence_reference(self) -> None:
        k_half_patterns = [
            0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00,
            0x3C01, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0xFE00,
            0x3555, 0x3E00, 0x0401,
        ]
        k_f32_patterns = [
            0x00000000, 0x80000000, 0x00000001, 0x007FFFFF,
            0x00800000, 0x33000000, 0x33000001, 0x33800000,
            0x387FC000, 0x387FE000, 0x38800000, 0x3F800000,
            0xBF800000, 0x3F801000, 0x3F803000, 0x477FE000,
            0x477FF000, 0x47800000, 0x7F7FFFFF, 0xFF800000,
            0x7FC00000, 0x7F800001, 0xFFC12345, 0x00000002,
            0x00400000, 0x3EAAAAAB, 0x3EAAAAAA, 0x40490FDB,
            0x7F000000, 0xFF000000,
        ]
        width, height, lanes = 8, 4, 32
        src_halfs = [
            k_half_patterns[(k * 7 + 3) % len(k_half_patterns)]
            for k in range(width * height * 4)
        ]
        in_bits = [
            k_f32_patterns[(k * 11 + 5) % len(k_f32_patterns)]
            for k in range(width * height * 4)
        ]
        src = RGBA16FImage(width, height, src_halfs)
        dst = RGBA16FImage(width, height, [0xAAAA] * (width * height * 4))
        out_words = [0] * 320
        for i in range(lanes):
            x, y = i & 7, i >> 3
            loaded = src.load_bits(x, y)
            for c in range(4):
                out_words[i * 4 + c] = loaded[c]
                out_words[128 + i * 4 + c] = src.load_bits(100, 100)[c]
            out_words[256 + i * 2 + 0] = width
            out_words[256 + i * 2 + 1] = height
            dst.store_bits(x, y, in_bits[i * 4:i * 4 + 4])
        dst.store(100, 100, (1.0, 2.0, 3.0, 4.0))
        for k in range(width * height * 4):
            self.assertEqual(out_words[k],
                             f16_to_f32_bits(src_halfs[k]))
            self.assertEqual(out_words[128 + k], 0)
            self.assertEqual(dst.halfs[k], f32_to_f16_bits(in_bits[k]))
        for i in range(lanes):
            self.assertEqual(out_words[256 + i * 2: 256 + i * 2 + 2],
                             [8, 4])


class R32FloatImage:
    """Independent R32_SFLOAT raw-word storage-image model."""

    def __init__(self, width: int, height: int, words=None):
        self.width = width
        self.height = height
        self.row_pitch = width * 4
        self.words = ([0] * (width * height) if words is None
                      else [int(w) & MASK32 for w in words])
        if len(self.words) != width * height:
            raise ValueError("initial word count mismatch")

    def load_bits(self, x: int, y: int):
        if not (0 <= x < self.width and 0 <= y < self.height):
            return (0, 0, 0, 0x3F800000)
        return (self.words[y * self.width + x], 0, 0, 0x3F800000)

    def store_bits(self, x: int, y: int, bits) -> None:
        if len(bits) != 4:
            raise ValueError("R32F store requires four components")
        if 0 <= x < self.width and 0 <= y < self.height:
            self.words[y * self.width + x] = int(bits[0]) & MASK32

    def bytes(self) -> bytes:
        return b"".join(w.to_bytes(4, "little") for w in self.words)


class PackedIntImage:
    """Independent RGBA8/RGBA16 UINT/SINT storage-image model."""

    def __init__(self, width: int, height: int, bits: int, signed: bool,
                 data=None):
        if bits not in (8, 16):
            raise ValueError("packed integer storage image is 8 or 16 bits")
        self.width = width
        self.height = height
        self.bits = bits
        self.signed = bool(signed)
        self.bpp = bits // 2
        self.row_pitch = width * self.bpp
        count = width * height * 4
        self.data = ([0] * count if data is None
                     else [int(v) for v in data])
        if len(self.data) != count:
            raise ValueError("initial component count mismatch")

    def _base(self, x: int, y: int) -> int:
        return (y * self.width + x) * 4

    def _norm(self, v: int) -> int:
        if self.bits == 8:
            lo, hi = (-128, 127) if self.signed else (0, 255)
        else:
            lo, hi = (-32768, 32767) if self.signed else (0, 65535)
        # Wrap modulo 2^bits then interpret according to signedness.
        mask = (1 << self.bits) - 1
        raw = v & mask
        return (raw - (1 << self.bits)) if self.signed and (raw & (1 << (self.bits - 1))) else raw

    def load(self, x: int, y: int):
        if not (0 <= x < self.width and 0 <= y < self.height):
            return (0, 0, 0, 0)
        base = self._base(x, y)
        return tuple(self.data[base + c] for c in range(4))

    def store(self, x: int, y: int, texel) -> None:
        if len(texel) != 4:
            raise ValueError("packed store requires four components")
        if 0 <= x < self.width and 0 <= y < self.height:
            base = self._base(x, y)
            for c in range(4):
                self.data[base + c] = self._norm(int(texel[c]))

    def bytes(self) -> bytes:
        out = bytearray()
        mask = (1 << self.bits) - 1
        for v in self.data:
            raw = int(v) & mask
            out.extend(raw.to_bytes(self.bits // 8, "little"))
        return bytes(out)


class R32SintFloatAtomicModelTest(unittest.TestCase):
    def test_registry_and_validation(self) -> None:
        self.assertEqual(len(SUPPORTED_FORMATS), 17)
        self.assertIn("R32_SINT", ATOMIC_FORMATS)
        self.assertNotIn("RGBA16F", ATOMIC_FORMATS)
        with self.assertRaises(ValueError):
            validate_storage_format("RGBA32F")
        with self.assertRaises(ValueError):
            validate_atomic_op("FADD")
        # R32_SINT supports signed SMAX/SMIN/SUB; R32_UINT unsigned MIN/MAX.
        simg = R32Image(2, 1, [0x80000000, 0x7FFFFFFF], signed=True)
        self.assertEqual(simg.atomic(0, 0, "SMAX", 0), -2147483648)
        self.assertEqual(simg.words[0], 0)
        self.assertEqual(simg.atomic(1, 0, "SMIN", 0), 2147483647)
        self.assertEqual(simg.words[1], 0)
        uimg = R32Image(2, 1, [0x80000000, 0x7FFFFFFF])
        self.assertEqual(uimg.atomic(0, 0, "MAX", 0xFFFFFFFF), 0x80000000)
        self.assertEqual(uimg.words[0], 0xFFFFFFFF)
        self.assertEqual(uimg.atomic(1, 0, "MIN", 0x80000000), 0x7FFFFFFF)
        self.assertEqual(uimg.words[1], 0x7FFFFFFF)
        self.assertEqual(uimg.atomic(1, 0, "MIN", 0x10), 0x7FFFFFFF)
        self.assertEqual(uimg.words[1], 0x10)

    def test_rgba8_packed_models(self) -> None:
        u = PackedIntImage(2, 2, 8, False)
        s = PackedIntImage(2, 2, 8, True)
        u.store(0, 0, (255, 1, 127, 0))
        self.assertEqual(u.load(0, 0), (255, 1, 127, 0))
        self.assertEqual(list(u.bytes()[:4]), [255, 1, 127, 0])
        s.store(1, 1, (255, 128, 127, -1))
        self.assertEqual(s.load(1, 1), (-1, -128, 127, -1))
        self.assertEqual(list(s.bytes()[-4:]), [255, 128, 127, 255])
        self.assertEqual(u.load(100, 100), (0, 0, 0, 0))
        before = list(u.data)
        u.store(100, 100, (1, 2, 3, 4))
        self.assertEqual(u.data, before)

    def test_rgba16_packed_models(self) -> None:
        u = PackedIntImage(2, 1, 16, False)
        s = PackedIntImage(2, 1, 16, True)
        u.store(0, 0, (0xFFFF, 0x1234, 0xABCD, 7))
        self.assertEqual(u.load(0, 0), (0xFFFF, 0x1234, 0xABCD, 7))
        self.assertEqual(u.bytes()[:8],
                         bytes([0xFF, 0xFF, 0x34, 0x12,
                                0xCD, 0xAB, 0x07, 0x00]))
        s.store(1, 0, (-32768, -1, 32767, 15))
        self.assertEqual(s.load(1, 0), (-32768, -1, 32767, 15))
        self.assertEqual(s.bytes()[8:16],
                         bytes([0x00, 0x80, 0xFF, 0xFF,
                                0xFF, 0x7F, 0x0F, 0x00]))

    def test_r32f_model(self) -> None:
        img = R32FloatImage(2, 2, [0x3F800000, 0x80000000, 0x7FC00001, 0])
        self.assertEqual(img.load_bits(0, 0), (0x3F800000, 0, 0, 0x3F800000))
        self.assertEqual(img.load_bits(1, 0),
                         (0x80000000, 0, 0, 0x3F800000))
        self.assertEqual(img.load_bits(100, 100),
                         (0, 0, 0, 0x3F800000))
        img.store_bits(0, 0, (0x12345678, 1, 2, 3))
        self.assertEqual(img.words[0], 0x12345678)
        before = list(img.words)
        img.store_bits(100, 100, (0xFFFFFFFF,) * 4)
        self.assertEqual(img.words, before)
        self.assertEqual(img.load_bits(1, 1),
                         (0, 0, 0, 0x3F800000))


class NarrowStorageImage:
    """Independent scalar/2-component 8/16-bit storage image model."""

    def __init__(self, fmt: str, width: int, height: int, raw=None):
        if fmt not in ("R8_UINT", "R8_SINT", "R16_UINT", "R16_SINT",
                       "R16F", "RG16_UINT", "RG16_SINT", "RG16F"):
            raise ValueError(f"unsupported narrow storage format {fmt}")
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")
        self.fmt = fmt
        self.width = width
        self.height = height
        self.bpp = (1 if fmt in ("R8_UINT", "R8_SINT") else
                    2 if fmt in ("R16_UINT", "R16_SINT", "R16F") else 4)
        self.row_pitch = width * self.bpp
        if raw is None:
            self.raw = bytearray(width * height * self.bpp)
        else:
            raw = bytes(raw)
            if len(raw) != width * height * self.bpp:
                raise ValueError("raw byte count mismatch")
            self.raw = bytearray(raw)

    def _off(self, x: int, y: int) -> int:
        return (y * self.width + x) * self.bpp

    def load(self, x: int, y: int):
        if not (0 <= x < self.width and 0 <= y < self.height):
            if self.fmt in ("R16F", "RG16F"):
                return (0.0, 0.0 if self.fmt == "RG16F" else 0.0, 0.0, 1.0)
            return (0, 0, 0, 1)
        o = self._off(x, y)
        b = self.raw
        if self.fmt == "R8_UINT":
            return (b[o], 0, 0, 1)
        if self.fmt == "R8_SINT":
            v = b[o] - 256 if b[o] & 0x80 else b[o]
            return (v, 0, 0, 1)
        if self.fmt in ("R16_UINT",):
            return (int.from_bytes(b[o:o + 2], "little"), 0, 0, 1)
        if self.fmt == "R16_SINT":
            v = int.from_bytes(b[o:o + 2], "little")
            if v & 0x8000:
                v -= 0x10000
            return (v, 0, 0, 1)
        if self.fmt == "R16F":
            h = int.from_bytes(b[o:o + 2], "little")
            return (f32_bits_to_float(f16_to_f32_bits(h)), 0.0, 0.0, 1.0)
        if self.fmt == "RG16_UINT":
            return (int.from_bytes(b[o:o + 2], "little"),
                    int.from_bytes(b[o + 2:o + 4], "little"), 0, 1)
        if self.fmt == "RG16_SINT":
            a = int.from_bytes(b[o:o + 2], "little")
            c = int.from_bytes(b[o + 2:o + 4], "little")
            if a & 0x8000:
                a -= 0x10000
            if c & 0x8000:
                c -= 0x10000
            return (a, c, 0, 1)
        a = int.from_bytes(b[o:o + 2], "little")
        c = int.from_bytes(b[o + 2:o + 4], "little")
        return (f32_bits_to_float(f16_to_f32_bits(a)),
                f32_bits_to_float(f16_to_f32_bits(c)), 0.0, 1.0)

    def store(self, x: int, y: int, texel) -> None:
        if len(texel) != 4:
            raise ValueError("store texel must have 4 components")
        if not (0 <= x < self.width and 0 <= y < self.height):
            return
        o = self._off(x, y)
        b = self.raw
        if self.fmt == "R8_UINT":
            b[o] = max(0, min(255, int(texel[0])))
        elif self.fmt == "R8_SINT":
            b[o] = max(-128, min(127, int(texel[0]))) & 0xFF
        elif self.fmt == "R16_UINT":
            v = max(0, min(0xFFFF, int(texel[0])))
            b[o:o + 2] = v.to_bytes(2, "little")
        elif self.fmt == "R16_SINT":
            v = max(-0x8000, min(0x7FFF, int(texel[0]))) & 0xFFFF
            b[o:o + 2] = v.to_bytes(2, "little")
        elif self.fmt == "R16F":
            b[o:o + 2] = f32_to_f16_bits(
                float_to_f32_bits(float(texel[0]))).to_bytes(2, "little")
        elif self.fmt == "RG16_UINT":
            for i in range(2):
                v = max(0, min(0xFFFF, int(texel[i])))
                b[o + 2 * i:o + 2 * i + 2] = v.to_bytes(2, "little")
        elif self.fmt == "RG16_SINT":
            for i in range(2):
                v = max(-0x8000, min(0x7FFF, int(texel[i]))) & 0xFFFF
                b[o + 2 * i:o + 2 * i + 2] = v.to_bytes(2, "little")
        else:
            for i in range(2):
                h = f32_to_f16_bits(float_to_f32_bits(float(texel[i])))
                b[o + 2 * i:o + 2 * i + 2] = h.to_bytes(2, "little")

    def bytes(self) -> bytes:
        return bytes(self.raw)


class TestNarrowStorageImageModel(unittest.TestCase):
    def test_layout_guards_and_saturation(self) -> None:
        for fmt, bpp in (("R8_UINT", 1), ("R8_SINT", 1),
                         ("R16_UINT", 2), ("R16_SINT", 2),
                         ("R16F", 2), ("RG16_UINT", 4),
                         ("RG16_SINT", 4), ("RG16F", 4)):
            img = NarrowStorageImage(fmt, 3, 2)
            self.assertEqual(img.bpp, bpp)
            self.assertEqual(img.row_pitch, 3 * bpp)
            before = img.bytes()
            img.store(99, 99, (1, 2, 3, 4))
            self.assertEqual(img.bytes(), before)
            self.assertEqual(img.load(99, 99)[-1], 1 if "F" not in fmt else 1.0)
        u = NarrowStorageImage("R8_UINT", 2, 1)
        s = NarrowStorageImage("R8_SINT", 2, 1)
        u.store(0, 0, (300, 0, 0, 1))
        s.store(0, 0, (-200, 0, 0, 1))
        self.assertEqual(u.load(0, 0), (255, 0, 0, 1))
        self.assertEqual(s.load(0, 0), (-128, 0, 0, 1))
        u16 = NarrowStorageImage("R16_UINT", 2, 1)
        s16 = NarrowStorageImage("R16_SINT", 2, 1)
        u16.store(1, 0, (70000, 0, 0, 1))
        s16.store(1, 0, (-40000, 0, 0, 1))
        self.assertEqual(u16.load(1, 0), (65535, 0, 0, 1))
        self.assertEqual(s16.load(1, 0), (-32768, 0, 0, 1))
        rg = NarrowStorageImage("RG16_UINT", 1, 1)
        rg.store(0, 0, (0x1234, 0xFFFF, 0, 1))
        self.assertEqual(rg.load(0, 0), (0x1234, 0xFFFF, 0, 1))
        self.assertEqual(rg.bytes(), bytes([0x34, 0x12, 0xFF, 0xFF]))
        rgs = NarrowStorageImage("RG16_SINT", 1, 1)
        rgs.store(0, 0, (-1, -32768, 0, 1))
        self.assertEqual(rgs.load(0, 0), (-1, -32768, 0, 1))
        rgs.store(0, 0, (40000, -40000, 0, 1))
        self.assertEqual(rgs.load(0, 0), (32767, -32768, 0, 1))

    def test_half_conversions(self) -> None:
        for fmt in ("R16F", "RG16F"):
            img = NarrowStorageImage(fmt, 1, 1)
            img.store(0, 0, (1.5, -2.25, 2.0, 1.0))
            a, b, c, d = img.load(0, 0)
            self.assertEqual(a, 1.5)
            self.assertEqual(b, -2.25 if fmt == "RG16F" else 0.0)
            self.assertEqual(c, 0.0)
            self.assertEqual(d, 1.0)
            self.assertEqual(img.bytes()[:2],
                             (0x3E00).to_bytes(2, "little"))


class TestStorageImagePolicy(unittest.TestCase):
    def test_loud_unsupported_matrix(self) -> None:
        for fmt in UNSUPPORTED_FORMATS:
            with self.subTest(format=fmt):
                with self.assertRaises(ValueError):
                    validate_storage_format(fmt)
                with self.assertRaises(ValueError):
                    validate_image_usage(fmt, {"STORAGE"})
        for op in ("FADD", "EXCH64", "LOAD", "STORE"):
            with self.subTest(op=op):
                with self.assertRaises(ValueError):
                    validate_atomic_op(op, fmt="R32_UINT")
        with self.assertRaises(ValueError):
            validate_atomic_op("SMIN", fmt="R32_UINT")
        with self.assertRaises(ValueError):
            validate_atomic_op("UMIN", fmt="R32_SINT")
        with self.assertRaises(ValueError):
            validate_atomic_op("MIN", fmt="R32_SINT")
        with self.assertRaises(ValueError):
            validate_texel_pointer("R32_UINT", sample=1)
        for fmt in ("RGBA8_UNORM", "RGBA8_UINT", "RGBA8_SINT",
                    "RGBA16F", "RGBA16_UINT", "RGBA16_SINT", "R32F",
                    "R8_UINT", "R8_SINT", "R16_UINT", "R16_SINT",
                    "R16F", "RG16_UINT", "RG16_SINT", "RG16F"):
            with self.subTest(texel_pointer_format=fmt):
                with self.assertRaises(ValueError):
                    validate_texel_pointer(fmt, sample=0)
        validate_texel_pointer("R32_UINT", sample=0)
        validate_texel_pointer("R32_SINT", sample=0)
        for fmt in SUPPORTED_FORMATS:
            validate_storage_format(fmt)
            validate_image_usage(fmt, {"STORAGE"})
            validate_image_usage(fmt, {"STORAGE", "TRANSFER_SRC",
                                       "TRANSFER_DST"})
            for bad_usage in ([],
                              {"TRANSFER_SRC", "TRANSFER_DST"},
                              {"STORAGE", "SAMPLED"},
                              {"STORAGE", "COLOR_ATTACHMENT"}):
                with self.subTest(format=fmt, usage=bad_usage):
                    with self.assertRaises(ValueError):
                        validate_image_usage(fmt, bad_usage)
        for op in UNSIGNED_ATOMIC_OPS:
            validate_atomic_op(op, fmt="R32_UINT")
        for op in SIGNED_ATOMIC_OPS:
            validate_atomic_op(op, fmt="R32_SINT")


if __name__ == "__main__":
    unittest.main()
