"""Unit tests for the AISA v2 reference slices (docs/16-aisa-v2.md).

Covers the dual-decoded class-7 (SYS) instructions implemented by the
reference emulator and the assembler: FP8 E4M3/E5M2 conversions, canonical
NaN/overflow rules for the narrow formats, and 64-bit flat address arithmetic
with ``LEA.64``; and the class-3 divergence reference slice (``BSSY``,
``BSYNC``, ``PBREAK``, mask stack depth 8, structured-CFG validation).  The
same vectors drive the gem5 arch gate.

Run from the repository root::

    PYTHONPATH=sw python3 -m unittest discover -s tests
"""

from __future__ import annotations

import math
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from aurora_asm import assembler, emu, golden, isa  # noqa: E402

M32 = (1 << 32) - 1


def _f32bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & M32))[0]


def _u32(memory: bytearray, addr: int) -> int:
    return int.from_bytes(memory[addr:addr + 4], "little")


def _u64(memory: bytearray, addr: int) -> int:
    return int.from_bytes(memory[addr:addr + 8], "little")


def _run_source(source: str, *, block=(1, 1, 1),
                memory: bytearray | None = None) -> emu.Result:
    program = assembler.assemble(source)
    if memory is None:
        memory = bytearray(0x4000)
    return emu.run(program, grid=(1, 1, 1), block=block, memory=memory)


def _e4m3(value: float) -> int:
    return emu._f32_to_narrow_bits(_f32bits(value), emu._FMT_E4M3)


def _e5m2(value: float) -> int:
    return emu._f32_to_narrow_bits(_f32bits(value), emu._FMT_E5M2)


def _f16(value: float) -> int:
    return emu._f32_to_narrow_bits(_f32bits(value), emu._FMT_F16)


def _bf16(value: float) -> int:
    return emu._f32_to_narrow_bits(_f32bits(value), emu._FMT_BF16)


def _mov32(reg: str, value: int) -> str:
    """Materialise a full 32-bit constant (MOV immediates are 18-bit)."""
    return (f"            MOV {reg}, {value >> 16}\n"
            f"            SHL {reg}, {reg}, 16\n"
            f"            IADD {reg}, {reg}, {value & 0xFFFF}\n")


class TestEncoding(unittest.TestCase):
    """The class-7 encodings are dual-decoded v2 additions."""

    CASES = {
        "F2F.E4M3 R1, R2": (isa.CLS_SYS, 0),
        "F2F.E5M2 R1, R2": (isa.CLS_SYS, 1),
        "FP82F.E4M3 R1, R2": (isa.CLS_SYS, 2),
        "FP82F.E5M2 R1, R2": (isa.CLS_SYS, 3),
        "LEA.64 R4, R6, R7": (isa.CLS_SYS, 4),
        "F2F.TF32 R1, R2": (isa.CLS_SYS, 5),
        "TF322F R1, R2": (isa.CLS_SYS, 6),
        "BF162F R1, R2": (isa.CLS_SYS, 7),
        "I2I.S8 R1, R2": (isa.CLS_SYS, 8),
        "I2I.U8 R1, R2": (isa.CLS_SYS, 9),
        "I2I.S4 R1, R2": (isa.CLS_SYS, 10),
        "I2I.U4 R1, R2": (isa.CLS_SYS, 11),
        "PACK.S4 R1, R2": (isa.CLS_SYS, 12),
        "PACK.U4 R1, R2": (isa.CLS_SYS, 13),
        "UNPACK.S4 R4, R1": (isa.CLS_SYS, 14),
        "UNPACK.U4 R4, R1": (isa.CLS_SYS, 15),
    }

    def test_round_trip(self) -> None:
        for text, (cls, op) in self.CASES.items():
            word = assembler.assemble(text).text_words[0]
            inst = isa.decode(word)
            self.assertEqual(inst.cls, cls, text)
            self.assertEqual(inst.op_base, op, text)
            self.assertEqual(isa.disasm(word, 0), text)
            self.assertEqual(assembler.assemble(isa.disasm(word, 0))
                             .text_words[0], word, text)

    def test_class7_long_prefix_is_reserved(self) -> None:
        # op 0x3f of class 7 is the 128-bit long-instruction prefix; it is not
        # a valid 64-bit instruction in the current slice.
        word = isa.encode(isa.Instruction(cls=isa.CLS_SYS, op=0x3F))
        self.assertIsNone(isa.opinfo_for_instruction(isa.decode(word)))
        self.assertTrue(isa.disasm(word).startswith(".dword 0x"))

    def test_unknown_sys_opcode_faults(self) -> None:
        # 16 is above the 16 defined G1.3 numeric opcodes (0..15).
        word = isa.encode(isa.Instruction(cls=isa.CLS_SYS, op=16))
        result = emu.run([word], block=(1, 1, 1),
                         memory=bytearray(0x1000), max_steps=4)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")

    def test_reserved_fields_fault(self) -> None:
        # v2-C leaves typ/sat/abs/neg and rd_uni reserved and requires zero.
        for op in range(16):
            for inst in (
                isa.Instruction(cls=isa.CLS_SYS, op=op, typ=1),
                isa.Instruction(cls=isa.CLS_SYS, op=op, sat=True),
                isa.Instruction(cls=isa.CLS_SYS, op=op, abs_a=True),
                isa.Instruction(cls=isa.CLS_SYS, op=op, neg_b=True),
                isa.Instruction(cls=isa.CLS_SYS, op=op, rd_uni=True),
            ):
                result = emu.run([isa.encode(inst)], block=(1, 1, 1),
                                 memory=bytearray(0x1000), max_steps=4)
                self.assertFalse(result.ok, inst)
                self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION", inst)
                self.assertIn("reserved SYS", result.fault.message, inst)

    def test_suffixes_rejected(self) -> None:
        for text in ("F2F.E4M3.SAT R1, R2", "F2F.E4M3.T1 R1, R2",
                     "F2F.TF32.SAT R1, R2", "I2I.S8.SAT R1, R2",
                     "PACK.S4.T1 R1, R2"):
            with self.assertRaises(assembler.AssemblyError):
                assembler.assemble(text)

    def test_numeric_pairs_fault_on_unaligned_registers(self) -> None:
        # The assembler rejects these; a raw encoded word must fault too.
        for inst in (
            isa.Instruction(cls=isa.CLS_SYS, op=12, rd=1, ra=3),   # PACK
            isa.Instruction(cls=isa.CLS_SYS, op=14, rd=5, ra=1),   # UNPACK
        ):
            result = emu.run([isa.encode(inst)], block=(1, 1, 1),
                             memory=bytearray(0x1000), max_steps=4)
            self.assertFalse(result.ok, inst)
            self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION", inst)

    def test_lea64_requires_aligned_pairs(self) -> None:
        with self.assertRaises(assembler.AssemblyError):
            assembler.assemble("LEA.64 R5, R6, R7")
        with self.assertRaises(assembler.AssemblyError):
            assembler.assemble("LEA.64 R4, R7, R8")
        # The INT4 pack/unpack ops use the same aligned pair rule.
        with self.assertRaises(assembler.AssemblyError):
            assembler.assemble("PACK.S4 R1, R3")
        with self.assertRaises(assembler.AssemblyError):
            assembler.assemble("UNPACK.S4 R5, R1")


class TestFP8(unittest.TestCase):
    """E4M3/E5M2 contracts from docs/16-aisa-v2.md §5.2."""

    # Hand-derived codes from the format definition: bias 7/15, RNE,
    # saturating E4M3 (no infinity), E5M2 with infinities.
    E4M3_TABLE = [
        (0.0, 0x00),
        (-0.0, 0x80),
        (1.0, 0x38),
        (1.5, 0x3C),
        (2.0, 0x40),
        (0.5, 0x30),
        (0.1, 0x1D),
        (100.0, 0x6C),        # tie between 96 and 104 -> even mantissa
        (448.0, 0x7E),        # maximum finite
        (464.0, 0x7E),        # tie at the top -> even mantissa
        (480.0, 0x7E),        # would round into the NaN pattern -> saturate
        (1e9, 0x7E),
        (2.0 ** -9, 0x01),    # minimum subnormal
        (2.0 ** -10, 0x00),   # tie between 0 and min subnormal -> even
        (3 * 2.0 ** -10, 0x02),
        (2.0 ** -6, 0x08),    # minimum normal
        (float("inf"), 0x7E),
        (float("-inf"), 0xFE),
        (float("nan"), 0x7F),
    ]
    E5M2_TABLE = [
        (0.0, 0x00),
        (-0.0, 0x80),
        (1.0, 0x3C),
        (1.5, 0x3E),
        (0.5, 0x38),
        (0.1, 0x2E),
        (100.0, 0x56),
        (57344.0, 0x7B),      # maximum finite
        (60000.0, 0x7B),
        (65520.0, 0x7C),      # rounds to the next power of two -> +inf
        (2.0 ** -16, 0x01),   # minimum subnormal
        (2.0 ** -17, 0x00),   # tie -> even
        (float("inf"), 0x7C),
        (float("-inf"), 0xFC),
        (float("nan"), 0x7E),
    ]

    def test_e4m3_encode(self) -> None:
        for value, code in self.E4M3_TABLE:
            self.assertEqual(_e4m3(value), code, value)

    def test_e5m2_encode(self) -> None:
        for value, code in self.E5M2_TABLE:
            self.assertEqual(_e5m2(value), code, value)

    def test_decode_is_exact(self) -> None:
        # Every FP8 value is exactly representable in binary32.  All non-NaN
        # codes must survive decode -> encode unchanged.
        for fmt in (emu._FMT_E4M3, emu._FMT_E5M2):
            for code in range(256):
                bits = emu._narrow_to_f32_bits(code, fmt)
                if math.isnan(_f32(bits)):
                    continue
                self.assertEqual(emu._f32_to_narrow_bits(bits, fmt), code,
                                 f"code 0x{code:02x}")
        # Directed spot checks.
        self.assertEqual(emu._narrow_to_f32_bits(0x38, emu._FMT_E4M3),
                         0x3F800000)
        self.assertEqual(emu._narrow_to_f32_bits(0x7E, emu._FMT_E4M3),
                         0x43E00000)  # 448.0
        self.assertEqual(emu._narrow_to_f32_bits(0x01, emu._FMT_E4M3),
                         _f32bits(2.0 ** -9))
        self.assertEqual(emu._narrow_to_f32_bits(0x7C, emu._FMT_E5M2),
                         0x7F800000)
        self.assertEqual(emu._narrow_to_f32_bits(0x01, emu._FMT_E5M2),
                         _f32bits(2.0 ** -16))

    def test_nan_canonicalisation(self) -> None:
        self.assertEqual(emu._narrow_to_f32_bits(0x7F, emu._FMT_E4M3),
                         0x7FC00000)
        self.assertEqual(emu._narrow_to_f32_bits(0xFE, emu._FMT_E5M2),
                         0xFFC00000)
        # Any signalling-NaN payload becomes the canonical quiet NaN.
        self.assertEqual(_e4m3(float("nan")), 0x7F)
        self.assertEqual(_e5m2(float("nan")), 0x7E)


class TestNarrowFormats(unittest.TestCase):
    """FP16/BF16 conversions share the byte-exact narrow-format contract."""

    def test_fp16_rounding(self) -> None:
        self.assertEqual(_f16(1.0), 0x3C00)
        self.assertEqual(_f16(2.5), 0x4100)
        self.assertEqual(_f16(65504.0), 0x7BFF)
        self.assertEqual(_f16(65519.0), 0x7BFF)
        self.assertEqual(_f16(65520.0), 0x7C00)  # tie -> even -> overflow
        self.assertEqual(_f16(2.0 ** -24), 0x0001)
        self.assertEqual(_f16(2.0 ** -25), 0x0000)  # tie -> even
        self.assertEqual(_f16(float("inf")), 0x7C00)
        self.assertEqual(_f16(float("nan")), 0x7E00)
        self.assertEqual(emu._narrow_to_f32_bits(0x3C00, emu._FMT_F16),
                         0x3F800000)

    def test_bf16_rounding(self) -> None:
        self.assertEqual(_bf16(1.0), 0x3F80)
        self.assertEqual(_bf16(math.pi), 0x4049)
        self.assertEqual(_bf16(1.1), 0x3F8D)
        self.assertEqual(_bf16(float("inf")), 0x7F80)
        self.assertEqual(_bf16(float("nan")), 0x7FC0)
        # The largest binary32 subnormal rounds to the smallest normal bf16.
        self.assertEqual(_bf16(struct.unpack("<f", struct.pack("<I", 0x007FFFFF))[0]),
                         0x0080)

    def test_bf16_subnormal_decode(self) -> None:
        # bfloat16 subnormals reach below binary32's minimum normal (2^-126),
        # so they widen to binary32 subnormals.
        self.assertEqual(emu._narrow_to_f32_bits(0x0001, emu._FMT_BF16),
                         0x00010000)          # 2^-133
        self.assertEqual(emu._narrow_to_f32_bits(0x007F, emu._FMT_BF16),
                         0x007F0000)          # 127 * 2^-133
        self.assertEqual(emu._narrow_to_f32_bits(0x0080, emu._FMT_BF16),
                         0x00800000)          # 2^-126, minimum normal

    def test_fp16_subnormal_decode(self) -> None:
        self.assertEqual(emu._narrow_to_f32_bits(0x0001, emu._FMT_F16),
                         0x33800000)          # 2^-24

    def test_fp16_arithmetic_is_exact(self) -> None:
        # add/mul of two binary16 values is exact in binary32, so the narrow
        # result equals the correctly rounded exact value.
        source = """
            MOV R1, 0x3c01
            MOV R2, 0x3c00
            FADD.F16 R3, R1, R2
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R3
            MOV R4, 0x3555
            FMUL.F16 R5, R4, R4
            STG [R10+4], R5
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x100), 0x4000)  # tie at 2.0 -> even
        self.assertEqual(_u32(memory, 0x104),
                         _f16(0.333251953125 ** 2))


class TestTF32(unittest.TestCase):
    """TF32 rounding/reinterpretation contract (docs/16-aisa-v2.md §6.4)."""

    # (binary32 input, expected TF32 container).  The container is 8/10 with
    # the same bias as binary32, so the exponent range is unchanged.
    ENCODE = [
        (0x00000000, 0x00000000),        # +0
        (0x80000000, 0x80000000),        # -0
        (0x3F800000, 0x3F800000),        # 1.0
        (0x3FC00000, 0x3FC00000),        # 1.5
        (0x3F800FFF, 0x3F800000),        # just below the tie
        (0x3F801000, 0x3F800000),        # tie -> even (1.0)
        (0x3F801001, 0x3F802000),        # just above the tie
        (0x3F803000, 0x3F804000),        # tie -> even (mantissa 2)
        (0x3FFFF000, 0x40000000),        # carry: tie -> 2.0
        (0x3FFFF800, 0x40000000),        # carry: round up
        (0x3FFFFC00, 0x40000000),        # carry: round up (not a tie)
        (0x7F7FE000, 0x7F7FE000),        # maximum finite TF32
        (0x7F7FFFFF, 0x7F800000),        # max finite f32 overflows -> +inf
        (0xFF7FFFFF, 0xFF800000),        # -max finite f32 -> -inf
        (0x7F800000, 0x7F800000),        # +inf
        (0xFF800000, 0xFF800000),        # -inf
        (0x00000001, 0x00000000),        # smallest subnormal -> 0
        (0x00001000, 0x00000000),        # subnormal tie -> even -> 0
        (0x00001001, 0x00002000),        # subnormal round up
        (0x007FFFFF, 0x00800000),        # max subnormal -> min normal
        (0x00800000, 0x00800000),        # min normal
        (0x3EAAAAAB, 0x3EAAA000),        # 1/3
        (0x7FC00000, 0x7FC00000),        # canonical qNaN
        (0x7FA00001, 0x7FC00000),        # signalling NaN payload
        (0xFFC00001, 0xFFC00000),        # negative NaN, sign preserved
    ]

    def test_encode_rne(self) -> None:
        for bits, expected in self.ENCODE:
            self.assertEqual(emu._f32_to_tf32_bits(bits), expected,
                             f"0x{bits:08x}")

    def test_widen_ignores_low_13_bits(self) -> None:
        self.assertEqual(emu._tf32_to_f32_bits(0x3F801FFF), 0x3F800000)
        self.assertEqual(emu._tf32_to_f32_bits(0x00001FFF), 0x00000000)
        self.assertEqual(emu._tf32_to_f32_bits(0x00002000), 0x00002000)
        self.assertEqual(emu._tf32_to_f32_bits(0x7F7FE000), 0x7F7FE000)
        # An infinity container ignores the trailing payload bits.
        self.assertEqual(emu._tf32_to_f32_bits(0x7F800FFF), 0x7F800000)
        self.assertEqual(emu._tf32_to_f32_bits(0xFF800FFF), 0xFF800000)

    def test_widen_nan_canonicalises(self) -> None:
        self.assertEqual(emu._tf32_to_f32_bits(0x7FC00001), 0x7FC00000)
        self.assertEqual(emu._tf32_to_f32_bits(0x7FA00001), 0x7FC00000)
        self.assertEqual(emu._tf32_to_f32_bits(0xFFC00001), 0xFFC00000)
        # The low 13 bits alone do not make a NaN in a TF32 container.
        self.assertEqual(emu._tf32_to_f32_bits(0x7F800001), 0x7F800000)

    def test_round_trip_of_representable_values(self) -> None:
        # Every already-representable TF32 container survives a round trip.
        for code in (0x00000000, 0x80000000, 0x3F800000, 0x3EAAA000,
                     0x7F7FE000, 0x7F800000, 0xFF800000, 0x00800000,
                     0x00002000):
            self.assertEqual(emu._f32_to_tf32_bits(code), code)


class TestBF16Widen(unittest.TestCase):
    """BF162F is the exact widening companion of the v1 F2F.BF16 narrow op."""

    TABLE = [
        (0x0000, 0x00000000),
        (0x8000, 0x80000000),
        (0x3F80, 0x3F800000),
        (0xBF80, 0xBF800000),
        (0x3EAB, 0x3EAB0000),
        (0x7F7F, 0x7F7F0000),
        (0x7F80, 0x7F800000),
        (0xFF80, 0xFF800000),
        (0x7FC0, 0x7FC00000),
        (0xFFC0, 0xFFC00000),        # sign preserved
        (0x0001, 0x00010000),        # 2^-133, a binary32 subnormal
        (0x007F, 0x007F0000),
        (0x0080, 0x00800000),        # minimum normal
    ]

    def test_widen_exact(self) -> None:
        for code, expected in self.TABLE:
            self.assertEqual(emu._bf16_to_f32_bits(code), expected,
                             f"0x{code:04x}")

    def test_narrow_then_widen_is_identity(self) -> None:
        # All non-NaN bfloat16 values survive narrow -> widen unchanged.
        for code in (0x0000, 0x8000, 0x3F80, 0x7F7F, 0x0080, 0x007F):
            self.assertEqual(_bf16(_f32(emu._bf16_to_f32_bits(code))), code)


class TestIntegerFormats(unittest.TestCase):
    """I2I.S8/U8/S4/U4: sign-extension, saturation and signedness."""

    # (signed int32 input, S8, U8, S4, U4); results are zero-extended into
    # the 32-bit destination, so a negative narrow value is its low bits.
    TABLE = [
        (0, 0x00, 0x00, 0x0, 0x0),
        (1, 0x01, 0x01, 0x1, 0x1),
        (-1, 0xFF, 0x00, 0xF, 0x0),
        (127, 0x7F, 0x7F, 0x7, 0xF),
        (128, 0x7F, 0x80, 0x7, 0xF),
        (-128, 0x80, 0x00, 0x8, 0x0),
        (-129, 0x80, 0x00, 0x8, 0x0),
        (255, 0x7F, 0xFF, 0x7, 0xF),
        (256, 0x7F, 0xFF, 0x7, 0xF),
        (-256, 0x80, 0x00, 0x8, 0x0),
        (7, 0x07, 0x07, 0x7, 0x7),
        (8, 0x08, 0x08, 0x7, 0x8),
        (-8, 0xF8, 0x00, 0x8, 0x0),
        (-9, 0xF7, 0x00, 0x8, 0x0),
        (15, 0x0F, 0x0F, 0x7, 0xF),
        (16, 0x10, 0x10, 0x7, 0xF),
        (-16, 0xF0, 0x00, 0x8, 0x0),
        (0x7FFFFFFF, 0x7F, 0xFF, 0x7, 0xF),
        (-0x80000000, 0x80, 0x00, 0x8, 0x0),
        (0xFFFF, 0x7F, 0xFF, 0x7, 0xF),
    ]

    def test_saturation_table(self) -> None:
        for value, s8, u8, s4, u4 in self.TABLE:
            self.assertEqual(emu._sat_int_bits(value, 8, True), s8, value)
            self.assertEqual(emu._sat_int_bits(value, 8, False), u8, value)
            self.assertEqual(emu._sat_int_bits(value, 4, True), s4, value)
            self.assertEqual(emu._sat_int_bits(value, 4, False), u4, value)

    def test_high_bits_zeroed(self) -> None:
        # The instruction writes only the narrow field and zeros the rest.
        source = f"""
{_mov32("R1", 0x12345678)}
            I2I.U8 R2, R1
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R2
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x100), 0xFF)


class TestInt4Packing(unittest.TestCase):
    """INT4 pack/unpack order and saturation (docs/16-aisa-v2.md §6.5)."""

    # 4 x 8 signed int8 byte lanes.  Each expected pair is
    # (PACK.S4, PACK.U4, UNPACK.S4 low/high, UNPACK.U4 low/high).
    TABLE = [
        ((0, 1, -1, 7, -8, 127, -128, 8),
         0x78787F10, 0x80F07010,
         0x07FF0100, 0x07F807F8, 0x07000100, 0x08000F00),
        ((-9, 15, 16, -16, 100, -100, 2, -2),
         0xE2878778, 0x020F0FF0,
         0xF80707F8, 0xFE02F807, 0x000F0F00, 0x0002000F),
        ((-128, 127, -1, 1, 0, -8, 8, -9),
         0x87801F78, 0x080010F0,
         0x01FF07F8, 0xF807F800, 0x01000F00, 0x00080000),
        ((3, -3, 5, -5, 11, -11, 6, -6),
         0xA687B5D3, 0x060B0503,
         0xFB05FD03, 0xFA06F807, 0x00050003, 0x0006000B),
    ]

    @staticmethod
    def _pair(bytes_) -> int:
        value = 0
        for n, byte in enumerate(bytes_):
            value |= (byte & 0xFF) << (8 * n)
        return value

    def test_pack_order_and_saturation(self) -> None:
        for bytes_, s4, u4, *_ in self.TABLE:
            packed = emu._pack_int4(self._pair(bytes_), True)
            unsigned = emu._pack_int4(self._pair(bytes_), False)
            self.assertEqual(packed, s4, bytes_)
            self.assertEqual(unsigned, u4, bytes_)
            # Element 0 sits in bits [3:0] and element 7 in [31:28].
            self.assertEqual(packed & 0xF, max(-8, min(7, bytes_[0])) & 0xF)
            self.assertEqual((packed >> 28) & 0xF,
                             max(-8, min(7, bytes_[7])) & 0xF)

    def test_unpack_order_and_extension(self) -> None:
        for bytes_, s4, u4, s_lo, s_hi, u_lo, u_hi in self.TABLE:
            signed = emu._unpack_int4(s4, True)
            unsigned = emu._unpack_int4(u4, False)
            self.assertEqual(signed & 0xFFFFFFFF, s_lo, bytes_)
            self.assertEqual(signed >> 32, s_hi, bytes_)
            self.assertEqual(unsigned & 0xFFFFFFFF, u_lo, bytes_)
            self.assertEqual(unsigned >> 32, u_hi, bytes_)

    def test_unpack_signed_byte_lanes(self) -> None:
        # Nibble 0xF sign-extends to the byte 0xFF, not 0x0F.
        value = emu._unpack_int4(0x0000000F, True)
        self.assertEqual(value & 0xFF, 0xFF)
        self.assertEqual(emu._unpack_int4(0x0000000F, False) & 0xFF, 0x0F)


class TestNumeric2Emu(unittest.TestCase):
    """The new numeric ops execute in the reference emulator end to end."""

    def test_numeric2_golden_windows(self) -> None:
        vector = next(v for v in golden.VECTORS
                      if v.name == "isa_v2_numeric2")
        result = golden.generate(vector)
        gold = result.gold

        def u32(off: int) -> int:
            return int.from_bytes(gold[off:off + 4], "little")

        # TF32: input 7 is the RNE carry 0x3FFFF800 -> 2.0; input 8 is the
        # maximum finite binary32, which overflows to +inf.
        self.assertEqual(u32(7 * 16 + 0), 0x40000000)
        self.assertEqual(u32(7 * 16 + 4), 0x40000000)
        self.assertEqual(u32(8 * 16 + 0), 0x7F800000)
        self.assertEqual(u32(9 * 16 + 0), 0xFF800000)
        # BF16 widening of 1/3 (input 18) is exact.
        self.assertEqual(u32(18 * 16 + 8), 0x00003EAB)
        self.assertEqual(u32(18 * 16 + 12), 0x3EAB0000)
        # Signed/unsigned saturation: input 4 is 128, input 5 is -128.
        self.assertEqual(u32(0x140 + 4 * 16 + 0), 0x0000007F)
        self.assertEqual(u32(0x140 + 4 * 16 + 4), 0x00000080)
        self.assertEqual(u32(0x140 + 5 * 16 + 0), 0x00000080)
        self.assertEqual(u32(0x140 + 5 * 16 + 4), 0x00000000)
        # INT4 packing order: element 0 is the low nibble.
        self.assertEqual(u32(0x280), 0x78787F10)
        self.assertEqual(u32(0x284), 0x80F07010)
        self.assertEqual(u32(0x288), 0x07FF0100)
        self.assertEqual(u32(0x28C), 0x07F807F8)
        self.assertEqual(u32(0x290), 0x07000100)
        self.assertEqual(u32(0x294), 0x08000F00)


class TestAddressing(unittest.TestCase):
    """LEA.64 and 64-bit load/store semantics."""

    def _run_lea(self, base_lo: int, base_hi: int, index: int) -> int:
        source = f"""
{_mov32("R6", base_lo)}{_mov32("R7", base_hi)}{_mov32("R8", index)}
            LEA.64 R10, R6, R8
            MOV R20, 0x100
            MOV R21, 0
            STG [R20], R10
            STG [R20+4], R11
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        return _u64(memory, 0x100)

    def test_lea64_arithmetic(self) -> None:
        self.assertEqual(self._run_lea(0x1000, 0, 8), 0x1008)
        self.assertEqual(self._run_lea(0xFFFFFFF0, 0xFFFFFFFF, 0x20), 0x10)
        self.assertEqual(self._run_lea(0xFFFFFFFF, 0, 2), 0x100000001)
        # The 32-bit index is zero-extended (an index of 0xffffffff adds
        # 4 GiB - 1, it does not subtract one).
        self.assertEqual(self._run_lea(0x1000, 0, 0xFFFFFFFF), 0x100000FFF)
        self.assertEqual(self._run_lea(0x1000, 0, 0x80000000), 0x80001000)

    def test_lea64_addressing_and_ldg64(self) -> None:
        source = """
            MOV R4, 0x1000
            MOV R5, 0
            MOV R6, 8
            LEA.64 R8, R4, R6
            LDG.64 R10, [R8]
            STG.64 [R4+0x40], R10
            MOV R6, 0
            LEA.64 R8, R4, R6
            LDG.64 R12, [R8]
            MOV R20, 0x2000
            MOV R21, 0
            STG [R20], R12
            STG [R20+4], R13
            EXIT
        """
        memory = bytearray(0x4000)
        memory[0x1000:0x1008] = (0x0123456789ABCDEF).to_bytes(8, "little")
        memory[0x1008:0x1010] = (0xFEDCBA9876543210).to_bytes(8, "little")
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u64(memory, 0x1040), 0xFEDCBA9876543210)
        self.assertEqual(_u64(memory, 0x2000), 0x0123456789ABCDEF)

    def test_predicated_sys_instruction(self) -> None:
        source = f"""
            MOV R1, 0x3f80
            SHL R1, R1, 16
{_mov32("R2", 0xDEADBEEF)}
            SETP.EQ P0, R0, R1
            @P0 F2F.E4M3 R2, R1
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R2
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x100), 0xDEADBEEF)

    def test_isa_v2_golden_vectors(self) -> None:
        names = {v.name for v in golden.VECTORS}
        self.assertIn("isa_v2_numerics", names)
        self.assertIn("isa_v2_numeric2", names)
        self.assertIn("isa_v2_mem64", names)
        for vector in golden.VECTORS:
            if not vector.name.startswith("isa_v2"):
                continue
            result = golden.generate(vector)
            self.assertGreater(len(result.code), 0)
            self.assertGreater(len(result.gold), 0)


class TestDivergenceEncoding(unittest.TestCase):
    """Class-3 BSSY/BSYNC/PBREAK are the implemented v2 divergence slice."""

    def test_opcodes(self) -> None:
        expected = {"BSSY": 10, "BSYNC": 11, "PBREAK": 16}
        for mnemonic, op in expected.items():
            info = isa.lookup_mnemonic(mnemonic)
            self.assertIsNotNone(info, mnemonic)
            self.assertEqual(info.cls, isa.CLS_CTRL, mnemonic)
            self.assertEqual(info.op, op, mnemonic)

    def test_round_trip(self) -> None:
        source = """
            BSSY done
            @P0 PBREAK
        done:
            BSYNC
            EXIT
        """
        program = assembler.assemble(source)
        rendered = [isa.disasm(rec.word, rec.addr) for rec in program.records]
        self.assertEqual(rendered[0], "BSSY 0x10")
        self.assertEqual(rendered[1], "@P0 PBREAK")
        self.assertEqual(rendered[2], "BSYNC")
        for rec, text in zip(program.records, rendered):
            word = assembler.assemble(text, check_divergence=False).text_words[0]
            self.assertEqual(word, rec.word, text)

    def test_reconvergence_target_is_pc_relative(self) -> None:
        # At address 0 the BSSY target 0x20 is the signed half-word delta 3
        # from PC+8, the same convention as BRA.
        program = assembler.assemble("""
            BSSY 0x20
            NOP
            .org 0x20
            BSYNC
            EXIT
        """)
        inst = isa.decode(program.text_words[0])
        self.assertEqual(inst.simm18, 3)

    def test_bssy_and_bsync_reject_predication(self) -> None:
        for text in ("@P0 BSSY 0x20", "@P0 BSYNC"):
            with self.assertRaises(assembler.AssemblyError, msg=text):
                assembler.assemble(text)
        # PBREAK is the one predicated divergence instruction.
        assembler.assemble("""
            BSSY done
            @P0 PBREAK
        done:
            BSYNC
            EXIT
        """)


class TestDivergenceCFG(unittest.TestCase):
    """Static structured-CFG validation in the assembler."""

    def _error(self, source: str) -> str:
        with self.assertRaises(assembler.AssemblyError) as ctx:
            assembler.assemble(source)
        return str(ctx.exception)

    def test_valid_nested_regions(self) -> None:
        assembler.assemble("""
            BSSY outer_end
            BSSY inner_end
            IADD R1, R0, 1
        inner_end:
            BSYNC
        outer_end:
            BSYNC
            EXIT
        """)

    def test_bsync_without_bssy(self) -> None:
        self.assertIn("no matching BSSY", self._error("""
            BSYNC
            EXIT
        """))

    def test_unterminated_region(self) -> None:
        message = self._error("""
            BSSY done
            BSSY done
            NOP
        done:
            BSYNC
            EXIT
        """)
        self.assertIn("no matching BSYNC", message)

    def test_pbreak_outside_region(self) -> None:
        self.assertIn("outside a BSSY/BSYNC region", self._error("""
            @P0 PBREAK
            EXIT
        """))

    def test_bssy_target_must_be_bsync(self) -> None:
        self.assertIn("is not a BSYNC", self._error("""
            BSSY not_a_bsync
            NOP
        not_a_bsync:
            EXIT
        """))

    def test_misnested_bsync(self) -> None:
        self.assertIn("does not close the innermost region", self._error("""
            BSSY outer_end
            BSSY outer_end
            NOP
            BSYNC
        outer_end:
            BSYNC
            EXIT
        """))

    def test_static_depth_limit(self) -> None:
        lines: list[str] = []
        for i in range(9):
            lines.append(f"    BSSY region_{i}")
        for i in range(8, -1, -1):
            lines.append(f"region_{i}:")
            lines.append("    BSYNC")
        lines.append("    EXIT")
        self.assertIn("depth 8 exceeded",
                      self._error("\n".join(lines)))

    def test_validation_can_be_disabled(self) -> None:
        program = assembler.assemble("BSYNC", check_divergence=False)
        self.assertEqual(len(program.text_words), 1)


def _run_lanes(source: str, *, block: int = 32, memory_size: int = 0x4000,
               check_divergence: bool = True
               ) -> tuple[emu.Result, bytearray]:
    program = assembler.assemble(source, check_divergence=check_divergence)
    memory = bytearray(memory_size)
    result = emu.run(program, block=(block, 1, 1), memory=memory)
    return result, memory


class TestDivergenceEmu(unittest.TestCase):
    """Dynamic mask-stack semantics in the reference emulator."""

    NESTED_IF = """
        S2R R1, %laneid
        AND R2, R1, 1
        SETP.EQ P0, R2, 0          ; even lanes
        AND R3, R1, 2
        SETP.EQ P1, R3, 0          ; bit 1 clear
        MOV R4, 0
        BSSY outer_join
        @P0 BRA even_path
        ; ---- odd path ----
        BSSY odd_join
        @P1 BRA odd_b1
        IADD R4, R4, 0x10
        BRA odd_join
    odd_b1:
        IADD R4, R4, 0x20
    odd_join:
        BSYNC
        IADD R4, R4, 1
        BRA outer_join
        ; ---- even path ----
    even_path:
        BSSY even_join
        @P1 BRA even_b1
        IADD R4, R4, 0x40
        BRA even_join
    even_b1:
        IADD R4, R4, 0x80
    even_join:
        BSYNC
        IADD R4, R4, 2
    outer_join:
        BSYNC
        SHL R5, R1, 2
        MOV R10, 0x2000
        MOV R11, 0
        LEA.64 R12, R10, R5
        STG [R12], R4
        S2R R6, %lanemask
        STG [R12+0x100], R6
        EXIT
    """

    def test_nested_if_else_and_reconvergence(self) -> None:
        result, memory = _run_lanes(self.NESTED_IF)
        self.assertTrue(result.ok, result.fault)
        full_mask = (1 << 32) - 1
        for lane in range(32):
            value = _u32(memory, 0x2000 + 4 * lane)
            mask = _u32(memory, 0x2100 + 4 * lane)
            if lane & 1:
                expected = 1 + (0x20 if not (lane & 2) else 0x10)
            else:
                expected = 2 + (0x80 if not (lane & 2) else 0x40)
            self.assertEqual(value, expected, f"lane {lane}")
            # BSYNC restored the full mask for every lane.
            self.assertEqual(mask, full_mask, f"lane {lane}")

    def test_uniform_branch_in_region(self) -> None:
        result, memory = _run_lanes("""
            MOV R8, 0
            SETP.EQ P3, R0, 0          ; true for all lanes
            BSSY u_taken_join
            @P3 BRA u_taken
            IADD R8, R8, 1             ; must be skipped by every lane
            BRA u_taken_join
        u_taken:
            IADD R8, R8, 8
        u_taken_join:
            BSYNC
            SETP.EQ P4, R8, -1         ; false for all lanes
            BSSY u_fall_join
            @P4 BRA never
            IADD R8, R8, 0x10          ; uniform fall-through
            BRA u_fall_join
        never:
            IADD R8, R8, 0x100         ; must be skipped
        u_fall_join:
            BSYNC
            MOV R10, 0x2000
            MOV R11, 0
            STG [R10], R8
            S2R R3, %lanemask
            STG [R10+4], R3
            EXIT
        """)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x2000), 0x18)
        self.assertEqual(_u32(memory, 0x2004), (1 << 32) - 1)

    def test_predicated_lanes_after_reconvergence(self) -> None:
        result, memory = _run_lanes("""
            S2R R1, %laneid
            AND R2, R1, 1
            SETP.EQ P0, R2, 0          ; even lanes
            BSSY join
            @P0 BRA even
            BRA join
        even:
            NOP
        join:
            BSYNC
            MOV R9, 0
            @P0 IADD R9, R9, 0x100
            @!P0 IADD R9, R9, 0x200
            SHL R5, R1, 2
            MOV R10, 0x2000
            MOV R11, 0
            LEA.64 R12, R10, R5
            STG [R12], R9
            EXIT
        """)
        self.assertTrue(result.ok, result.fault)
        for lane in range(32):
            self.assertEqual(_u32(memory, 0x2000 + 4 * lane),
                             0x100 if lane % 2 == 0 else 0x200,
                             f"lane {lane}")

    def test_loop_break_per_lane(self) -> None:
        result, memory = _run_lanes("""
            S2R R1, %laneid
            AND R2, R1, 3
            IADD R6, R2, 2             ; limit = 2..5 per lane
            MOV R5, 0                  ; i
            MOV R7, 0                  ; sum
            BSSY loop_done
        loop:
            SETP.GE P2, R5, R6
            @P2 PBREAK
            IADD R7, R7, R5
            IADD R5, R5, 1
            BRA loop
        loop_done:
            BSYNC
            SHL R3, R1, 2
            MOV R10, 0x2000
            MOV R11, 0
            LEA.64 R12, R10, R3
            STG [R12], R5
            STG [R12+0x100], R7
            S2R R8, %lanemask
            STG [R12+0x200], R8
            EXIT
        """)
        self.assertTrue(result.ok, result.fault)
        for lane in range(32):
            limit = 2 + (lane & 3)
            self.assertEqual(_u32(memory, 0x2000 + 4 * lane), limit,
                             f"lane {lane} counter")
            self.assertEqual(_u32(memory, 0x2100 + 4 * lane),
                             limit * (limit - 1) // 2,
                             f"lane {lane} sum")
            self.assertEqual(_u32(memory, 0x2200 + 4 * lane),
                             (1 << 32) - 1, f"lane {lane} reconverged mask")

    def test_max_depth_eight(self) -> None:
        lines = ["    MOV R4, 0x77"]
        for i in range(8):
            lines.append(f"    BSSY d{i}")
        for i in range(7, -1, -1):
            lines.append(f"d{i}:")
            lines.append("    BSYNC")
        lines.append("    EXIT")
        program = assembler.assemble("\n".join(lines))
        result = emu.run(program, block=(1, 1, 1), memory=bytearray(0x400))
        self.assertTrue(result.ok, result.fault)

    def test_runtime_overflow_and_underflow(self) -> None:
        # Raw words bypass the assembler so the runtime check is exercised.
        words = []
        for i in range(9):
            pc = i * 8
            delta = (72 - (pc + 8)) // 8
            words.append(isa.encode(isa.Instruction(
                cls=isa.CLS_CTRL, op=10, imm18=delta)))
        words.append(isa.encode(isa.Instruction(cls=isa.CLS_CTRL, op=11)))
        result = emu.run(words, block=(1, 1, 1), memory=bytearray(0x400))
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")
        self.assertIn("overflow", result.fault.message)

        result = emu.run([isa.encode(isa.Instruction(cls=isa.CLS_CTRL, op=11))],
                         block=(1, 1, 1), memory=bytearray(0x400))
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")
        self.assertIn("underflow", result.fault.message)

    def test_divergent_branch_without_region(self) -> None:
        result, _ = _run_lanes("""
            S2R R1, %laneid
            AND R2, R1, 1
            SETP.EQ P0, R2, 0
            @P0 BRA target
            MOV R3, 1
        target:
            EXIT
        """)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")
        self.assertIn("without an enclosing BSSY", result.fault.message)

    def test_pbreak_without_region(self) -> None:
        result, _ = _run_lanes("""
            @P0 PBREAK
            EXIT
        """, check_divergence=False)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")
        self.assertIn("PBREAK outside", result.fault.message)

    def test_bsync_mismatch_faults(self) -> None:
        result, _ = _run_lanes("""
            BSSY outer_end
            BSSY inner_end
            BRA outer_end
        inner_end:
            BSYNC
        outer_end:
            BSYNC
            EXIT
        """)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")
        self.assertIn("does not match the innermost region", result.fault.message)

    def test_barrier_in_divergent_path_faults(self) -> None:
        result, _ = _run_lanes("""
            S2R R1, %laneid
            AND R2, R1, 1
            SETP.EQ P0, R2, 0
            BSSY join
            @P0 BRA even
            BRA join
        even:
            BAR.SYNC
        join:
            BSYNC
            EXIT
        """)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "BARRIER_DEADLOCK")

    def test_divergent_spin_wait_times_out(self) -> None:
        # The even path spins on a value only the odd path could write; the
        # defined outcome is the watchdog, not a hang (docs/16 §4.4).
        program = assembler.assemble("""
            S2R R1, %laneid
            AND R2, R1, 1
            SETP.EQ P0, R2, 0          ; even lanes
            BSSY done
            @P0 BRA even_spin
            MOV R2, 1
            BRA done
        even_spin:
            SETP.EQ P1, R2, 0
            @P1 BRA even_spin
        done:
            BSYNC
            EXIT
        """)
        result = emu.run(program, block=(32, 1, 1),
                         memory=bytearray(0x400), max_steps=500)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "WATCHDOG_TIMEOUT")

    def test_divergence_golden_vectors(self) -> None:
        names = {v.name for v in golden.VECTORS}
        self.assertIn("isa_v2_divergence", names)
        self.assertIn("isa_v2_loop_break", names)
        for vector in golden.VECTORS:
            if vector.name not in ("isa_v2_divergence", "isa_v2_loop_break"):
                continue
            result = golden.generate(vector)
            self.assertGreater(len(result.code), 0, vector.name)
            self.assertGreater(len(result.gold), 0, vector.name)


class TestScopedMemoryEncoding(unittest.TestCase):
    """The G1.4 scoped-memory class-7 and MEMBAR encodings."""

    CASES = {
        "LDG.RELAXED.CTA R1, [R4]": (16, isa.SCOPE_CTA, isa.ORDER_RELAXED),
        "LDG.ACQ.GPU R1, [R4+8]": (16, isa.SCOPE_GPU, isa.ORDER_ACQ),
        "LDG.ACQ.SYS.64 R2, [R4]": (16, isa.SCOPE_SYS, isa.ORDER_ACQ),
        "STG.RELAXED.GPU [R4], R1": (17, isa.SCOPE_GPU,
                                     isa.ORDER_RELAXED),
        "STG.REL.SYS [R4], R1": (17, isa.SCOPE_SYS, isa.ORDER_REL),
        "STG.REL.CTA.64 [R4], R2": (17, isa.SCOPE_CTA, isa.ORDER_REL),
        "ATOM.ADD.ACQ_REL.GPU R1, [R4], R6": (18, isa.SCOPE_GPU,
                                              isa.ORDER_ACQ_REL),
        "ATOM.CAS.REL.SYS.64 R6, [R4], R8, R10": (18, isa.SCOPE_SYS,
                                                  isa.ORDER_REL),
        "RED.ADD.ACQ.CTA [R4], R6": (19, isa.SCOPE_CTA, isa.ORDER_ACQ),
        "ATOMS.ADD.RELAXED.GPU R1, [R2], R6": (20, isa.SCOPE_GPU,
                                               isa.ORDER_RELAXED),
    }

    def test_round_trip(self) -> None:
        for text, (op, scope, order) in self.CASES.items():
            word = assembler.assemble(".text\n" + text + "\n").text_words[0]
            inst = isa.decode(word)
            self.assertEqual(inst.cls, isa.CLS_SYS, text)
            self.assertEqual(inst.op_base, op, text)
            self.assertEqual(isa.scoped_scope(inst), scope, text)
            self.assertEqual(isa.scoped_order(inst), order, text)
            canonical = isa.disasm(word)
            self.assertEqual(
                assembler.assemble(".text\n" + canonical + "\n").text_words[0],
                word, text)

    def test_membar_legacy_words_are_unchanged(self) -> None:
        legacy = {
            "MEMBAR": 0,
            "MEMBAR.CTA": 0,
            "MEMBAR.GPU": 1,
            "MEMBAR.SYS": 2,
            "MEMBAR.SYSTEM": 2,
        }
        for text, imm18 in legacy.items():
            word = assembler.assemble(".text\n" + text + "\n").text_words[0]
            inst = isa.decode(word)
            self.assertEqual(inst.cls, isa.CLS_CTRL)
            self.assertEqual(inst.op_base, 6)
            self.assertEqual(inst.imm18, imm18, text)

    def test_membar_order_scope_encoding(self) -> None:
        expected = {
            "MEMBAR.RELAXED.CTA": isa.membar_imm18(1, 0),
            "MEMBAR.ACQ.GPU": isa.membar_imm18(2, 1),
            "MEMBAR.REL.SYS": isa.membar_imm18(3, 2),
            "MEMBAR.ACQ_REL.GPU": isa.membar_imm18(0, 1),
            "FENCE.ACQ.CTA": isa.membar_imm18(2, 0),
            "FENCE": isa.membar_imm18(0, 0),
        }
        for text, imm18 in expected.items():
            word = assembler.assemble(".text\n" + text + "\n").text_words[0]
            self.assertEqual(isa.decode(word).imm18, imm18, text)

    def test_unsupported_order_combinations_are_rejected(self) -> None:
        for text in ("LDG.REL.GPU R1, [R4]",
                     "LDG.ACQ_REL.GPU R1, [R4]",
                     "STG.ACQ.GPU [R4], R1",
                     "STG.ACQ_REL.GPU [R4], R1",
                     "LDG.ACQ.BOGUS R1, [R4]",
                     "ATOM.ADD.BOGUS.GPU R1, [R4], R6",
                     "MEMBAR.BOGUS.GPU"):
            with self.assertRaises(assembler.AssemblyError, msg=text):
                assembler.assemble(".text\n" + text + "\n")

    def test_gate_vector_present(self) -> None:
        names = {v.name for v in golden.VECTORS}
        self.assertIn("isa_v2_scoped_mem", names)


class TestScopedMemorySemantics(unittest.TestCase):
    def _word(self, text: str) -> int:
        return assembler.assemble(".text\n" + text + "\n").text_words[0]

    def _run_word(self, word: int) -> emu.Result:
        return emu.run([word, self._word("EXIT")], block=(1, 1, 1),
                       memory=bytearray(0x4000))

    def _assert_illegal(self, word: int, what: str) -> None:
        result = self._run_word(word)
        self.assertFalse(result.ok, what)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION", what)

    def test_scoped_load_store_and_fences(self) -> None:
        source = """
            .text
            .kernel scoped
            MOV R4, 0x1000
            MOV R5, 0
            MOV R6, 0x1122
            SHL R6, R6, 16
            IADD R6, R6, 0x3344
            STG.REL.GPU [R4], R6
            MEMBAR.ACQ_REL.GPU
            LDG.ACQ.CTA R7, [R4]
            MEMBAR.ACQ.SYS
            STG.REL.CTA.64 [R4+8], R6
            LDG.ACQ.SYS.64 R8, [R4+8]
            STG [R4+0x100], R7
            STG [R4+0x104], R8
            STG [R4+0x108], R9
            EXIT
        """
        result = _run_source(source, memory=bytearray(0x4000))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x1000), 0x11223344)
        self.assertEqual(_u32(result.memory, 0x1100), 0x11223344)
        self.assertEqual(_u32(result.memory, 0x1104), 0x11223344)
        self.assertEqual(_u32(result.memory, 0x1108), 0x11223344)

    def test_scoped_32_and_64_bit_atomics(self) -> None:
        source = """
            .text
            .kernel atomics
            MOV R4, 0x1000
            MOV R5, 0
            MOV R8, 0x100
            STG [R4], R8
            MOV R8, 5
            ATOM.ADD.RELAXED.CTA R6, [R4], R8
            STG [R4+0x100], R6
            LDG R7, [R4]
            STG [R4+0x104], R7
            MOV R8, 0x200
            MOV R9, 0x105
            ATOM.CAS.ACQ_REL.SYS R6, [R4], R8, R9
            STG [R4+0x108], R6
            MOV R14, 0x1008
            MOV R15, 0
            MOV R10, 0
            MOV R11, 0
            STG.64 [R14], R10
            MOV R8, 2
            MOV R9, 1
            ATOM.ADD.ACQ_REL.GPU.64 R6, [R14], R8
            STG [R4+0x10c], R6
            STG [R4+0x110], R7
            LDG.64 R12, [R14]
            STG [R4+0x114], R12
            STG [R4+0x118], R13
            EXIT
        """
        result = _run_source(source, memory=bytearray(0x4000))
        self.assertTrue(result.ok, result.fault)
        # 32-bit add: old 0x100, new 0x105.
        self.assertEqual(_u32(result.memory, 0x1100), 0x100)
        self.assertEqual(_u32(result.memory, 0x1104), 0x105)
        # CAS succeeds: old 0x105.
        self.assertEqual(_u32(result.memory, 0x1108), 0x105)
        # 64-bit add: old 0, new 0x0000000100000002.
        self.assertEqual(_u32(result.memory, 0x110c), 0)
        self.assertEqual(_u32(result.memory, 0x1110), 0)
        self.assertEqual(_u32(result.memory, 0x1114), 2)
        self.assertEqual(_u32(result.memory, 0x1118), 1)

    def test_atomic_width_and_scope_faults(self) -> None:
        load = self._word("LDG.ACQ.GPU R1, [R4]")
        self._assert_illegal((load & ~0xF) | (3 << 2),
                             "scope 3 is illegal")
        self._assert_illegal(load | (1 << 4), "sat is reserved")
        self._assert_illegal(load | (1 << 26), "rc is reserved on a load")
        store = self._word("STG.REL.GPU [R4], R1")
        self._assert_illegal(store | (1 << 43), "rd is reserved on a store")
        atom = self._word("ATOM.ADD.RELAXED.GPU R1, [R4], R6")
        self._assert_illegal((atom & ~(7 << 5)) | (7 << 5),
                             "128-bit atomics are not modeled")
        self._assert_illegal(atom | (1 << 11), "atomic offset must be zero")
        red = self._word("RED.ADD.ACQ.GPU [R4], R6")
        self._assert_illegal(red | (1 << 43), "RED has no destination")

    def test_membar_reserved_fields_fault(self) -> None:
        words = {
            "reserved imm18 bit": self._word("MEMBAR.GPU") | (1 << 13),
            "scope 3": (self._word("MEMBAR.GPU") & ~(7 << 8)) | (3 << 8),
            "typ": self._word("MEMBAR.GPU") | (1 << 5),
        }
        for what, word in words.items():
            self._assert_illegal(word, what)

    def test_class7_immediate_form_bit_is_reserved(self) -> None:
        word = self._word("ATOM.ADD.ACQ_REL.GPU R1, [R4], R6")
        self._assert_illegal(word | (0x20 << 54),
                             "class-7 imm-form bit is reserved")


if __name__ == "__main__":
    unittest.main()
