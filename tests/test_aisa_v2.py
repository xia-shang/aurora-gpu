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
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from aurora_asm import assembler, capability, emu, golden, isa  # noqa: E402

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


class TestAlu64Encoding(unittest.TestCase):
    """AISA v2 class-7 64-bit integer ALU extension (docs/16 §9.9)."""

    CASES = {
        "AND64 R4, R6, R8": (isa.CLS_SYS, 21),
        "OR64 R4, R6, R8": (isa.CLS_SYS, 22),
        "XOR64 R4, R6, R8": (isa.CLS_SYS, 23),
        "SHL64 R4, R6, R8": (isa.CLS_SYS, 24),
        "SHR64 R4, R6, R8": (isa.CLS_SYS, 25),
        "SAR64 R4, R6, R8": (isa.CLS_SYS, 26),
        "SETP.NE64 P0, R4, R6": (isa.CLS_SYS, 27),
        "SETP.LT64 P0, R4, R6": (isa.CLS_SYS, 27),
        "SETP.LE64.U64 P0, R4, R6": (isa.CLS_SYS, 27),
        "SETP.GT64 P0, R4, R6": (isa.CLS_SYS, 27),
        "SETP.GE64.U64 P0, R4, R6": (isa.CLS_SYS, 27),
        "SEL64 R4, R6, R8, P2": (isa.CLS_SYS, 28),
        "SEXT64 R4, R6": (isa.CLS_SYS, 29),
        "ZEXT64 R4, R6": (isa.CLS_SYS, 29),
        "NEG64 R4, R6": (isa.CLS_SYS, 29),
        "NOT64 R4, R6": (isa.CLS_SYS, 29),
        "MOV64 R4, R6": (isa.CLS_SYS, 30),
        "MUL64 R4, R6, R8": (isa.CLS_SYS, 31),
        "MUL64.U64 R4, R6, R8": (isa.CLS_SYS, 31),
        "DIV64 R4, R6, R8": (isa.CLS_SYS, 31),
        "DIV64.U64 R4, R6, R8": (isa.CLS_SYS, 31),
        "REM64 R4, R6, R8": (isa.CLS_SYS, 31),
        "REM64.U64 R4, R6, R8": (isa.CLS_SYS, 31),
        "MIN64 R4, R6, R8": (isa.CLS_SYS, 31),
        "MIN64.U64 R4, R6, R8": (isa.CLS_SYS, 31),
        "MAX64 R4, R6, R8": (isa.CLS_SYS, 31),
        "MAX64.U64 R4, R6, R8": (isa.CLS_SYS, 31),
    }

    def test_round_trip(self) -> None:
        for text, (cls, op) in self.CASES.items():
            with self.subTest(text=text):
                word = assembler.assemble(text, isa="v2").text_words[0]
                inst = isa.decode(word)
                self.assertEqual(inst.cls, cls, text)
                self.assertEqual(inst.op_base, op, text)
                self.assertFalse(inst.imm_form, text)
                self.assertEqual(
                    assembler.assemble(isa.disasm(word, 0), isa="v2")
                    .text_words[0], word, text)

    def test_compare_selectors_and_signedness(self) -> None:
        expected = {
            "SETP.NE64": (0, 0),
            "SETP.LT64": (1, 0),
            "SETP.LE64": (2, 0),
            "SETP.GT64": (3, 0),
            "SETP.GE64": (4, 0),
        }
        for name, (sel, typ) in expected.items():
            signed = isa.decode(assembler.assemble(
                f"{name} P1, R2, R4").text_words[0])
            unsigned = isa.decode(assembler.assemble(
                f"{name}.U64 P1, R2, R4").text_words[0])
            self.assertEqual(signed.imm18, sel, name)
            self.assertEqual(signed.typ, typ, name)
            self.assertEqual(unsigned.typ, 1, name)
            self.assertEqual(unsigned.imm18, sel, name)

    def test_pairs_and_predication_rules(self) -> None:
        for text in (
            "AND64 R5, R4, R6", "AND64 R4, R5, R6",
            "SHL64 R4, R5, R6", "SHR64 R4, R7, R6",
            "SETP.LT64 P0, R5, R6", "SEL64 R4, R6, R9, P0",
            "SEXT64 R5, R6", "ZEXT64 R5, R7", "MOV64 R4, R7",
            "NEG64 R5, R6", "NOT64 R4, R7",
            "MUL64 R5, R4, R6", "DIV64 R4, R5, R6",
            "REM64 R4, R4, R7", "MIN64 R5, R4, R6",
            "MAX64 R4, R5, R6",
        ):
            with self.subTest(text=text):
                with self.assertRaises(assembler.AssemblyError):
                    assembler.assemble(text, isa="v2")
        # Comparisons and SEL64 cannot take an @P guard; the other 64-bit
        # ALU ops can be predicated.
        for text in ("@P0 SETP.LT64 P1, R2, R4", "@P0 SEL64 R4, R6, R8, P1"):
            with self.subTest(text=text):
                with self.assertRaises(assembler.AssemblyError):
                    assembler.assemble(text, isa="v2")
        assembler.assemble("@P0 AND64 R4, R6, R8", isa="v2")
        assembler.assemble("@!P3 MOV64 R4, R6", isa="v2")
        for text in ("@P0 MUL64 R4, R6, R8", "@P1 DIV64.U64 R4, R6, 7",
                     "@!P2 REM64 R4, R6, R8", "@P3 NEG64 R4, R6",
                     "@P4 NOT64 R4, R6", "@P5 MUL64 R4, R6, -9"):
            with self.subTest(text=text):
                assembler.assemble(text, isa="v2")

    def test_v1_rejects_new_64bit_alu(self) -> None:
        for text in self.CASES:
            with self.subTest(text=text):
                with self.assertRaises(assembler.AssemblyError):
                    assembler.assemble(text, isa="v1")

    def test_suffixes_rejected(self) -> None:
        for text in ("AND64.U64 R4, R6, R8", "SHL64.SAT R4, R6, R8",
                     "SETP.LT64.SAT P0, R4, R6", "MOV64.T1 R4, R6",
                     "NEG64.U64 R4, R6", "NOT64.T1 R4, R6",
                     "MUL64.SAT R4, R6, R8", "AND64.SAT R4, R6, R8"):
            with self.subTest(text=text):
                with self.assertRaises(assembler.AssemblyError):
                    assembler.assemble(text, isa="v2")


class TestAlu64Semantics(unittest.TestCase):
    """Emulator golden semantics for the 64-bit integer ALU slice."""

    @staticmethod
    def _store_pair(addr: int, base: str) -> str:
        return (f"            STG [R{addr}], {base}\n"
                f"            STG [R{addr}+4], R{int(base[1:]) + 1}\n")

    def _run_pair(self, source: str, memory: bytearray) -> emu.Result:
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        return result

    def test_add_sub_wrap_carry_borrow(self) -> None:
        source = "            MOV R20, 0x100\n            MOV R21, 0\n"
        source += _mov32("R4", 0xFFFFFFFF) + "            MOV R5, 0\n"
        source += "            MOV R6, 1\n            MOV R7, 0\n"
        source += "            IADD64 R8, R4, R6\n"
        source += "            STG.U64 [R20], R8\n"
        source += "            ISUB64 R10, R8, R6\n"
        source += "            STG.U64 [R20+8], R10\n"
        source += "            ISUB64 R12, R6, R8\n"
        source += "            STG.U64 [R20+16], R12\n"
        # 64-bit wraparound at 2^64: (-1) + 1 = 0.
        source += _mov32("R14", 0xFFFFFFFF) + _mov32("R15", 0xFFFFFFFF)
        source += "            IADD64 R16, R14, R6\n"
        source += "            STG.U64 [R20+24], R16\n"
        source += "            ISUB64 R18, R0, R6\n"
        source += "            STG.U64 [R20+32], R18\n"
        source += "            EXIT\n"
        memory = bytearray(0x400)
        self._run_pair(source, memory)
        self.assertEqual(_u64(memory, 0x100), 0x0000000100000000)
        self.assertEqual(_u64(memory, 0x108), 0x00000000FFFFFFFF)
        self.assertEqual(_u64(memory, 0x110), 0xFFFFFFFF00000001)
        self.assertEqual(_u64(memory, 0x118), 0)
        self.assertEqual(_u64(memory, 0x120), 0xFFFFFFFFFFFFFFFF)

    def test_bitwise_shifts_and_extend(self) -> None:
        source = "            MOV R20, 0x100\n            MOV R21, 0\n"
        source += _mov32("R4", 0x80000001) + _mov32("R6", 0xF0F0FF00)
        source += _mov32("R5", 0x12345678) + "            MOV R7, 0\n"
        source += _mov32("R8", 0x80000001) + _mov32("R9", 0x00112233)
        source += "            AND64 R10, R4, R6\n"
        source += "            OR64 R12, R4, R6\n"
        source += "            XOR64 R14, R4, R6\n"
        source += "            STG.U64 [R20], R10\n"
        source += "            STG.U64 [R20+8], R12\n"
        source += "            STG.U64 [R20+16], R14\n"
        # Shifts 0, 31, 32, 63 and modulo-64 >=64 semantics.
        for i, (op, count) in enumerate((
                ("SHL64", 0), ("SHL64", 31), ("SHL64", 32),
                ("SHL64", 63), ("SHL64", 64), ("SHL64", 65),
                ("SHR64", 1), ("SHR64", 32), ("SHR64", 63),
                ("SAR64", 1), ("SAR64", 32), ("SAR64", 63),
                ("SAR64", 64), ("SAR64", 127))):
            source += f"            MOV R24, {count}\n"
            source += f"            {op} R26, R8, R24\n"
            source += f"            STG.U64 [R20+{24 + 8 * i}], R26\n"
        base = 0x100 + 24 + 8 * 14
        # Include the negative high bit for SAR64.
        source += _mov32("R10", 0x80000000) + _mov32("R11", 0xFEDCBA98)
        source += "            MOV R24, 4\n"
        source += "            SAR64 R26, R10, R24\n"
        source += f"            STG.U64 [R20+{base - 0x100}], R26\n"
        source += "            SEXT64 R26, R8\n"
        source += f"            STG.U64 [R20+{base - 0x100 + 8}], R26\n"
        source += "            ZEXT64 R26, R10\n"
        source += f"            STG.U64 [R20+{base - 0x100 + 16}], R26\n"
        source += "            MOV64 R26, R10\n"
        source += f"            STG.U64 [R20+{base - 0x100 + 24}], R26\n"
        source += "            EXIT\n"
        memory = bytearray(0x1000)
        self._run_pair(source, memory)
        a = (0x12345678 << 32) | 0x80000001
        b = 0x00000000F0F0FF00
        self.assertEqual(_u64(memory, 0x100), a & b)
        self.assertEqual(_u64(memory, 0x108), a | b)
        self.assertEqual(_u64(memory, 0x110), a ^ b)
        v = (0x00112233 << 32) | 0x80000001
        shifts = (0, 31, 32, 63, 64, 65)
        for i, cnt in enumerate(shifts):
            self.assertEqual(_u64(memory, 0x118 + 8 * i),
                             (v << (cnt & 63)) & ((1 << 64) - 1))
        for i, cnt in enumerate((1, 32, 63)):
            self.assertEqual(_u64(memory, 0x118 + 8 * (6 + i)),
                             v >> (cnt & 63))
        sv = (v - (1 << 64)) if v >> 63 else v
        for i, cnt in enumerate((1, 32, 63, 64, 127)):
            self.assertEqual(_u64(memory, 0x118 + 8 * (9 + i)),
                             (sv >> (cnt & 63)) & ((1 << 64) - 1))
        neg = (0xFEDCBA98 << 32) | 0x80000000
        self.assertEqual(_u64(memory, base),
                         (0xFEDCBA9880000000 >> 4) if False else
                         (((neg - (1 << 64)) >> 4) & ((1 << 64) - 1)))
        self.assertEqual(_u64(memory, base + 8), 0xFFFFFFFF80000001)
        self.assertEqual(_u64(memory, base + 16), 0x0000000080000000)
        self.assertEqual(_u64(memory, base + 24), neg)

    def test_compare_select_and_imad_wide(self) -> None:
        source = "            MOV R20, 0x100\n            MOV R21, 0\n"
        # a = 0x8000000000000000, b = 0x7FFFFFFFFFFFFFFF
        source += "            MOV R4, 0\n" + _mov32("R5", 0x80000000)
        source += _mov32("R6", 0xFFFFFFFF) + _mov32("R7", 0x7FFFFFFF)
        checks = (
            ("SETP.LT64.S64", True), ("SETP.LT64.U64", False),
            ("SETP.GT64.S64", False), ("SETP.GT64.U64", True),
            ("SETP.LE64.S64", True), ("SETP.GE64.U64", True),
            ("SETP.NE64", True),
        )
        for i, (op, want) in enumerate(checks):
            source += f"            {op} P0, R4, R6\n"
            source += "            MOV R8, 0\n            @P0 MOV R8, 1\n"
            source += f"            STG [R20+{4 * i}], R8\n"
        source += "            SETP.EQ64 P1, R4, R6\n"
        source += "            MOV R8, 0\n            @!P1 MOV R8, 1\n"
        source += "            STG [R20+28], R8\n"
        source += "            SETP.LT64.S64 P2, R4, R6\n"
        source += "            SEL64 R10, R4, R6, P2\n"
        source += "            STG.U64 [R20+32], R10\n"
        source += "            SEL64 R12, R4, R6, P1\n"
        source += "            STG.U64 [R20+40], R12\n"
        # IMAD.WIDE signed 32x32 + 64-bit accumulator with wraparound.
        source += _mov32("R14", 0xFFFFFFFE) + "            MOV R15, 0\n"
        source += _mov32("R16", 0xFFFFFFFD) + "            MOV R17, 0\n"
        source += "            MOV R18, 0\n            MOV R19, 1\n"
        source += "            IMAD.WIDE R22, R14, R16, R18\n"
        source += "            STG.U64 [R20+48], R22\n"
        # Predicated 64-bit op leaves inactive lane untouched.
        source += "            MOV R4, 1\n            MOV R5, 0\n"
        source += "            SETP.EQ P3, R0, R0\n"
        source += "            @!P3 MOV64 R4, R6\n"
        source += "            STG.U64 [R20+56], R4\n"
        source += "            @P3 MOV64 R4, R6\n"
        source += "            STG.U64 [R20+64], R4\n"
        source += "            EXIT\n"
        memory = bytearray(0x400)
        self._run_pair(source, memory)
        for i, (_, want) in enumerate(checks):
            self.assertEqual(_u32(memory, 0x100 + 4 * i), int(want), i)
        self.assertEqual(_u32(memory, 0x11C), 1)
        self.assertEqual(_u64(memory, 0x120), 0x8000000000000000)
        self.assertEqual(_u64(memory, 0x128), 0x7FFFFFFFFFFFFFFF)
        self.assertEqual(_u64(memory, 0x130),
                         ((-2 * -3) + 0x0000000100000000) & ((1 << 64) - 1))
        self.assertEqual(_u64(memory, 0x138), 1)
        self.assertEqual(_u64(memory, 0x140), 0x7FFFFFFFFFFFFFFF)

    def test_imad_wide_carry_wrap(self) -> None:
        source = "            MOV R20, 0x100\n            MOV R21, 0\n"
        # (-2^31) * (-2^31) = 2^62; add 0xFFFFFFFFFFFFFFFF wraps to 0x3fff...ffff
        source += _mov32("R4", 0x80000000) + _mov32("R6", 0x80000000)
        source += _mov32("R8", 0xFFFFFFFF) + _mov32("R9", 0xFFFFFFFF)
        source += "            IMAD.WIDE R10, R4, R6, R8\n"
        source += "            STG.U64 [R20], R10\n"
        source += "            EXIT\n"
        memory = bytearray(0x400)
        self._run_pair(source, memory)
        self.assertEqual(_u64(memory, 0x100),
                         (((-(1 << 31)) * (-(1 << 31))) - 1) & ((1 << 64) - 1))

    def test_wide_binary_minmax_neg_not_and_immediates(self) -> None:
        import random
        M = (1 << 64) - 1
        def u64(x: int) -> int:
            return x & M
        def s64(x: int) -> int:
            x &= M
            return x - (1 << 64) if x >> 63 else x

        def set_pair(lo_reg: int, value: int) -> str:
            value &= M
            return (_mov32(f"R{lo_reg}", value & 0xFFFFFFFF) +
                    _mov32(f"R{lo_reg + 1}", value >> 32))

        src = ["            MOV R20, 0x4000\n",
               "            MOV R21, 0\n"]
        expected: list[int] = []
        off = 0

        def st() -> None:
            nonlocal off
            src.append("            STG.U64 [R20+%d], R8\n" % off)
            off += 8

        def pair_ops(text: str, a: int, b: int, want: int) -> None:
            src.append(set_pair(4, a))
            src.append(set_pair(6, b))
            src.append("            " + text + "\n")
            st()
            expected.append(want & M)

        imin = 1 << 63
        imax = (1 << 63) - 1
        # Multiply extremes (signed/unsigned low 64 bits).
        for op in ("MUL64", "MUL64.U64"):
            pair_ops(f"{op} R8, R4, R6", imin, imin, (imin * imin) & M)
            pair_ops(f"{op} R8, R4, R6", imin, M, (imin * M) & M)
            pair_ops(f"{op} R8, R4, R6", imax, imax, (imax * imax) & M)
            pair_ops(f"{op} R8, R4, R6", M, M, 1)
            pair_ops(f"{op} R8, R4, R6", 0x0000000100000002,
                     0x0000000100000003,
                     (0x0000000100000002 * 0x0000000100000003) & M)
            pair_ops(f"{op} R8, R4, R6", 0xFFFFFFFF00000000,
                     0x0000000100000000, 0)
        # Signed/unsigned divide and remainder signs and truncation.
        div_cases = [(7, 3), (u64(-7), 3), (7, u64(-3)),
                     (u64(-7), u64(-3)), (imin, u64(-1)),
                     (imin, 1), (0, u64(-5)), (imin, 0),
                     (u64(-7), 0), (0x7FFFFFFFFFFFFFFF, 3)]
        for a, b in div_cases:
            if b == 0:
                q, r = M, a
            elif s64(a) == -(1 << 63) and s64(b) == -1:
                q, r = imin, 0
            else:
                q = int(abs(s64(a)) // abs(s64(b)))
                if (s64(a) < 0) != (s64(b) < 0):
                    q = -q
                r = s64(a) - q * s64(b)
                q &= M
                r &= M
            pair_ops("DIV64 R8, R4, R6", a, b, q)
            pair_ops("REM64 R8, R4, R6", a, b, r)
        for a, b in ((M, 2), (0x8000000000000000, 3), (12345, 100),
                     (M, 0), (0, 0)):
            if b == 0:
                q, r = M, a
            else:
                q, r = a // b, a % b
            pair_ops("DIV64.U64 R8, R4, R6", a, b, q)
            pair_ops("REM64.U64 R8, R4, R6", a, b, r)
        # Signed/unsigned min/max.
        for op, want in (("MIN64", imin), ("MIN64.U64", imax),
                         ("MAX64", imax), ("MAX64.U64", imin)):
            pair_ops(f"{op} R8, R4, R6", imin, imax, want)
        # Negate / bitwise not.
        for a, op, want in ((1, "NEG64", u64(-1)),
                            (imin, "NEG64", imin),
                            (0, "NEG64", 0),
                            (0, "NOT64", M),
                            (0x0123456789ABCDEF, "NOT64",
                             u64(~0x0123456789ABCDEF))):
            src.append(set_pair(4, a))
            src.append(f"            {op} R8, R4\n")
            st()
            expected.append(want & M)
        # Immediate forms: signed-18-bit payload sign-extended to 64.
        a = 0x8521FEDCBA987654
        pair_ops("AND64 R8, R4, -1", a, 0, a)
        pair_ops("OR64 R8, R4, 0x1234", a, 0, a | 0x1234)
        pair_ops("XOR64 R8, R4, -1", a, 0, u64(~a))
        pair_ops("SHL64 R8, R4, 33", a, 0, u64(a << 33))
        pair_ops("SHR64 R8, R4, 4", a, 0, a >> 4)
        pair_ops("SAR64 R8, R4, 7", a, 0, u64(s64(a) >> 7))
        pair_ops("MUL64 R8, R4, -7", a, 0, u64(a * u64(-7)))
        pair_ops("MUL64.U64 R8, R4, 131071", a, 0, u64(a * 131071))
        pair_ops("DIV64 R8, R4, -3", u64(-1000), 0, u64(333))
        pair_ops("DIV64.U64 R8, R4, 5", 1000, 0, 200)
        pair_ops("REM64 R8, R4, -3", u64(-1000), 0, u64(-1))
        pair_ops("REM64.U64 R8, R4, 5", 1000, 0, 0)
        pair_ops("MIN64 R8, R4, -100", 5, 0, u64(-100))
        pair_ops("MAX64.U64 R8, R4, -1", 5, 0, M)
        # Predication leaves inactive lanes untouched, including for the
        # multi-cycle divide ops.
        src.append(_mov32("R8", 42) + _mov32("R9", 0))
        src.append(set_pair(6, u64(-1234)))
        src.append("            SETP.EQ P0, R0, R0\n")
        src.append("            @!P0 DIV64 R8, R6, R0\n")
        st(); expected.append(42)
        src.append("            @P0 MUL64 R8, R6, R0\n")
        st(); expected.append(0)
        # Uniform pair source.
        src.append(set_pair(4, u64(-9)))
        src.append("            MOV.U UR4, 3\n")
        src.append("            MOV.U UR5, 0\n")
        src.append("            MUL64 R8, R4, UR4\n")
        st(); expected.append(u64(-27))
        src.append("            EXIT\n")
        memory = bytearray(0x10000)
        result = _run_source("".join(src), memory=memory)
        self.assertTrue(result.ok, result.fault)
        for i, want in enumerate(expected):
            self.assertEqual(_u64(memory, 0x4000 + 8 * i), want, i)

    def test_uniform_operands_and_r0_pair(self) -> None:
        source = "            MOV R20, 0x100\n            MOV R21, 0\n"
        source += _mov32("R6", 0x89ABCDEF) + _mov32("R7", 0x01234567)
        source += """
            MOV.U UR4, 0x1111
            MOV.U UR5, 0x2222
            AND64 R8, UR4, R6
            SHL64 R10, R6, UR4
            SEXT64 R12, UR4
            LEA.64 R14, R6, UR4
            MOV R1, 0
            MOV64 R0, R6
            STG.U64 [R20], R8
            STG.U64 [R20+8], R10
            STG.U64 [R20+16], R12
            STG.U64 [R20+24], R14
            STG [R20+32], R1
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u64(memory, 0x100),
                         0x0000222200001111 & 0x0123456789ABCDEF)
        self.assertEqual(_u64(memory, 0x108),
                         (0x0123456789ABCDEF << 17) & ((1 << 64) - 1))
        self.assertEqual(_u64(memory, 0x110), 0x1111)
        self.assertEqual(_u64(memory, 0x118),
                         (0x0123456789ABCDEF + 0x1111) & ((1 << 64) - 1))
        # Pair destination R0:R1: R0 stays zero and R1 gets the high word.
        self.assertEqual(_u32(memory, 0x120), 0x01234567)

    def test_illegal_encodings_fault_code_1(self) -> None:
        def run_raw(inst: isa.Instruction) -> emu.Result:
            return emu.run([isa.encode(inst)], block=(1, 1, 1),
                           memory=bytearray(0x1000), max_steps=4)

        bad = [
            # Existing v1 64-bit ALU encodings.
            isa.Instruction(cls=isa.CLS_ALU, op=26, rd=5, ra=4, rb=6),
            isa.Instruction(cls=isa.CLS_ALU, op=27, rd=4, ra=5, rb=6),
            isa.Instruction(cls=isa.CLS_ALU, op=28, ra=4, rb=7),
            isa.Instruction(cls=isa.CLS_ALU, op=25, rd=4, ra=1, rb=2, rc=5),
            isa.Instruction(cls=isa.CLS_ALU, op=26, rd_uni=True, rd=4,
                            ra=4, rb=6),
            isa.Instruction(cls=isa.CLS_ALU, op=26 | isa.OP_IMM_FORM,
                            rd=4, ra=4, rb=6),
            # New v2-C 64-bit ALU encodings.
            isa.Instruction(cls=isa.CLS_SYS, op=21, rd=5, ra=4, rb=6),
            isa.Instruction(cls=isa.CLS_SYS, op=22, rd=4, ra=4, rb=7),
            isa.Instruction(cls=isa.CLS_SYS, op=24, rd=4, ra=5, rb=6),
            isa.Instruction(cls=isa.CLS_SYS, op=27, rd=0, ra=4, rb=5),
            isa.Instruction(cls=isa.CLS_SYS, op=27, rd=0, ra=4, rb=6,
                            typ=2),
            isa.Instruction(cls=isa.CLS_SYS, op=27, rd=0, ra=4, rb=6,
                            imm18=5),
            isa.Instruction(cls=isa.CLS_SYS, op=28, rd=4, ra=4, rb=6,
                            pe=True, pred=0),
            isa.Instruction(cls=isa.CLS_SYS, op=28, rd=5, ra=4, rb=6),
            isa.Instruction(cls=isa.CLS_SYS, op=29, rd=4, ra=1, rb=2),
            isa.Instruction(cls=isa.CLS_SYS, op=29, rd=4, ra=1, imm18=2),
            isa.Instruction(cls=isa.CLS_SYS, op=30, rd=4, ra=5),
            isa.Instruction(cls=isa.CLS_SYS, op=21, rd=4, ra=4, rb=6,
                            sat=True),
            isa.Instruction(cls=isa.CLS_SYS, op=21, rd=4, ra=4, rb=6,
                            rd_uni=True),
            isa.Instruction(cls=isa.CLS_SYS, op=21, rd=4, ra=4, rb=6,
                            rc=1),
            isa.Instruction(cls=isa.CLS_SYS, op=21, rd=4, ra=4, rb=6,
                            imm18=1),
            # Uniform pair out of range (UR14:UR15 is the last legal pair).
            isa.Instruction(cls=isa.CLS_SYS, op=30, rd=4, ra=16, ra_uni=True),
            isa.Instruction(cls=isa.CLS_SYS, op=29, rd=4, ra=1, rb_uni=True),
            isa.Instruction(cls=isa.CLS_SYS, op=27, rd=8, ra=4, rb=6),
            isa.Instruction(cls=isa.CLS_ALU, op=28, rd=8, ra=4, rb=6),
            # LEA.64 odd pair.
            isa.Instruction(cls=isa.CLS_SYS, op=4, rd=4, ra=5, rb=1),
            # Bounded wide-binary/minmax/negate/not and class-7 immediates.
            isa.Instruction(cls=isa.CLS_SYS, op=29, rd=4, ra=5, imm18=2),
            isa.Instruction(cls=isa.CLS_SYS, op=29, rd=5, ra=4, imm18=3),
            isa.Instruction(cls=isa.CLS_SYS, op=29, rd=4, ra=5, imm18=0),
            isa.Instruction(cls=isa.CLS_SYS, op=29, rd=4, ra=1, imm18=4),
            isa.Instruction(cls=isa.CLS_SYS, op=29, rd=4, ra=4, rb=1,
                            imm18=2),
            isa.Instruction(cls=isa.CLS_SYS, op=21 | isa.OP_IMM_FORM,
                            rd=4, ra=4, rb=6, imm18=1),
            isa.Instruction(cls=isa.CLS_SYS, op=21 | isa.OP_IMM_FORM,
                            rd=4, ra=4, imm18=1, typ=1),
            isa.Instruction(cls=isa.CLS_SYS, op=24 | isa.OP_IMM_FORM,
                            rd=4, ra=5, imm18=1),
            isa.Instruction(cls=isa.CLS_SYS, op=31, rd=4, ra=4, rb=6,
                            rc=5),
            isa.Instruction(cls=isa.CLS_SYS, op=31, rd=4, ra=4, rb=6,
                            rc=0x15),
            isa.Instruction(cls=isa.CLS_SYS, op=31, rd=4, ra=4, rb=6,
                            typ=2),
            isa.Instruction(cls=isa.CLS_SYS, op=31, rd=5, ra=4, rb=6),
            isa.Instruction(cls=isa.CLS_SYS, op=31, rd=4, ra=5, rb=6),
            isa.Instruction(cls=isa.CLS_SYS, op=31, rd=4, ra=4, rb=5),
            isa.Instruction(cls=isa.CLS_SYS, op=31, rd=4, ra=4, rb=6,
                            imm18=1),
            isa.Instruction(cls=isa.CLS_SYS, op=31, rd=4, ra=4, rb=6,
                            rc=0x10),
            isa.Instruction(cls=isa.CLS_SYS, op=31, rd=4, ra=4, rb=6,
                            rc=0x11, imm18=1),
            isa.Instruction(cls=isa.CLS_SYS, op=31, rd_uni=True, rd=4, ra=4,
                            rb=6, rc=0),
            isa.Instruction(cls=isa.CLS_SYS, op=31, rd=4, ra=4, rb=6,
                            rc=0, sat=True),
        ]
        for inst in bad:
            with self.subTest(inst=inst):
                result = run_raw(inst)
                self.assertFalse(result.ok, inst)
                self.assertEqual(result.fault.code, 1, inst)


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

    def test_inverted_predicate_branch(self) -> None:
        # PI=1 (@!P0) must select the complement for a divergent branch; the
        # RTL G3.3 slice matches this rule.
        result, memory = _run_lanes("""
            S2R R1, %laneid
            AND R2, R1, 1
            SETP.EQ P0, R2, 0          ; even lanes
            MOV R4, 0
            BSSY join
            @!P0 BRA odd
            IADD R4, R4, 0x10
            BRA join
        odd:
            IADD R4, R4, 0x20
        join:
            BSYNC
            SHL R5, R1, 2
            MOV R10, 0x2000
            IADD R10, R10, R5
            STG [R10], R4
            S2R R6, %lanemask
            STG [R10+0x100], R6
            EXIT
        """)
        self.assertTrue(result.ok, result.fault)
        for lane in range(32):
            self.assertEqual(_u32(memory, 0x2000 + 4 * lane),
                             0x20 if lane & 1 else 0x10, f"lane {lane}")
            self.assertEqual(_u32(memory, 0x2100 + 4 * lane),
                             (1 << 32) - 1, f"lane {lane}")

    def test_predicated_kill_removes_only_selected_lanes(self) -> None:
        result, memory = _run_lanes("""
            S2R R1, %laneid
            AND R2, R1, 1
            SETP.EQ P0, R2, 0          ; even lanes
            MOV R4, 0
            BSSY join
            @P0 KILL
            IADD R4, R4, 0x20          ; only surviving odd lanes
        join:
            BSYNC
            SHL R5, R1, 2
            MOV R10, 0x2000
            IADD R10, R10, R5
            STG [R10], R4
            S2R R6, %lanemask
            STG [R10+0x100], R6
            EXIT
        """)
        self.assertTrue(result.ok, result.fault)
        for lane in range(32):
            value = _u32(memory, 0x2000 + 4 * lane)
            mask = _u32(memory, 0x2100 + 4 * lane)
            if lane & 1:
                self.assertEqual(value, 0x20, f"lane {lane}")
                self.assertEqual(mask, 0xAAAA_AAAA, f"lane {lane} mask")
            else:
                # Killed lanes never reach the post-BSYNC stores.
                self.assertEqual(value, 0, f"lane {lane}")
                self.assertEqual(mask, 0, f"lane {lane} mask")

    def test_unguarded_pbreak_breaks_the_whole_path(self) -> None:
        result, memory = _run_lanes("""
            MOV R4, 0
            BSSY join
            PBREAK                     ; PE=0 selects the whole active mask
            IADD R4, R4, 1             ; must be skipped
        join:
            BSYNC
            IADD R4, R4, 2
            MOV R10, 0x2000
            STG [R10], R4
            EXIT
        """)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x2000), 2)

    def test_jmp_ind_requires_a_convergent_predicate(self) -> None:
        result, _ = _run_lanes("""
            S2R R1, %laneid
            AND R2, R1, 1
            SETP.EQ P0, R2, 0
            MOV R6, 0x30
            @P0 JMP.IND R6
            EXIT
        """)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "DIVERGENT_BRANCH")

        result, memory = _run_lanes("""
            SETP.NE P0, R0, 0          ; false for every lane
            MOV R6, 0x20
            @P0 JMP.IND R6
            MOV R4, 0x77
            MOV R10, 0x2000
            STG [R10], R4
            EXIT
        """)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x2000), 0x77)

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


def _long_words(text: str, *, isa_mode: str = "v2") -> tuple[int, int]:
    """Assemble one v2-L mnemonic and return its ``(lo, hi)`` words."""
    program = assembler.assemble(text, isa=isa_mode)
    records = [rec for rec in program.records if rec.word_hi is not None]
    if len(records) != 1:
        raise AssertionError(f"{text!r} did not encode exactly one v2-L word")
    return records[0].word, records[0].word_hi  # type: ignore[return-value]


def _run_long_source(source: str, *, block=(1, 1, 1),
                     memory: bytearray | None = None,
                     max_steps: int = 4096) -> emu.Result:
    program = assembler.assemble(source, isa="v2")
    if memory is None:
        memory = bytearray(0x4000)
    return emu.run(program, grid=(1, 1, 1), block=block, memory=memory,
                   max_steps=max_steps)


class TestV2LEncoding(unittest.TestCase):
    """The frozen v2-L 128-bit layout (docs/16-aisa-v2.md §7.4)."""

    CASES = {
        "IADD.S32 R40, R32, R33": (isa.V2L_CLASS_ALU, 0),
        "ISUB.S32 R41, R40, R33": (isa.V2L_CLASS_ALU, 1),
        "IMUL.S32 R42, R40, R41": (isa.V2L_CLASS_ALU, 2),
        "MOV.S32 R63, 0x12345678": (isa.V2L_CLASS_ALU, 3),
        "VMOV.128 V15, V0": (isa.V2L_CLASS_VECTOR, 0),
        "VADD.S32x4 V0, V4, V8": (isa.V2L_CLASS_VECTOR, 1),
        "VSUB.S32x4 V4, V8, V12": (isa.V2L_CLASS_VECTOR, 2),
        "VAND.128 V1, V2, V3": (isa.V2L_CLASS_VECTOR, 3),
        "VOR.128 V5, V6, V7": (isa.V2L_CLASS_VECTOR, 4),
        "VXOR.128 V12, V13, V14": (isa.V2L_CLASS_VECTOR, 5),
        "VLD.128 V4, [R40+0x10]": (isa.V2L_CLASS_MEM, 0),
        "VST.128 [R40-8], V12": (isa.V2L_CLASS_MEM, 1),
        "VLD.128.ACQ.GPU V8, [R32]": (isa.V2L_CLASS_MEM, 0),
        "VST.128.REL.SYS [R60+16], V15": (isa.V2L_CLASS_MEM, 1),
    }

    def test_marker_and_field_positions(self) -> None:
        lo, hi = _long_words("VLD.128 V4, [R40+0x10]")
        self.assertTrue(isa.is_long_word(lo))
        self.assertEqual((lo >> isa.SHIFT_CLASS) & 0xF, 7)
        self.assertEqual((lo >> isa.SHIFT_OP) & 0x3F, 0x3F)
        self.assertEqual((lo >> isa.SHIFT_L_CLASS) & 0xF, isa.V2L_CLASS_MEM)
        self.assertEqual((lo >> isa.SHIFT_L_OP) & 0x3F, 0)
        self.assertEqual((lo >> isa.SHIFT_L_RD) & 0xFF, 16)   # V4 -> R16
        self.assertEqual((lo >> isa.SHIFT_L_RA) & 0xFF, 40)   # R40 pair
        self.assertEqual((lo >> isa.SHIFT_L_TYP) & 0xFF, isa.TYP_128)
        self.assertEqual(lo & 0xF, 0)
        self.assertEqual(hi & 0xFF, 0)
        self.assertEqual((hi >> isa.SHIFT_L_IMM32) & M32, 0x10)

    def test_scalar_register_and_immediate_fields(self) -> None:
        lo, hi = _long_words("MOV.S32 R63, 0x12345678")
        self.assertEqual((lo >> isa.SHIFT_L_RD) & 0xFF, 63)
        self.assertEqual((lo >> isa.SHIFT_L_TYP) & 0xFF, 0)
        self.assertEqual((hi >> isa.SHIFT_L_IMM32) & M32, 0x12345678)
        lo, hi = _long_words("IADD.S32 R40, R32, R33")
        self.assertEqual((lo >> isa.SHIFT_L_RD) & 0xFF, 40)
        self.assertEqual((lo >> isa.SHIFT_L_RA) & 0xFF, 32)
        self.assertEqual((lo >> isa.SHIFT_L_RB) & 0xFF, 33)
        # A raw 32-bit pattern is accepted, matching the imm18 convention.
        lo, hi = _long_words("MOV.S32 R40, 0xdeadbeef")
        self.assertEqual((hi >> isa.SHIFT_L_IMM32) & M32, 0xDEADBEEF)

    def test_round_trip(self) -> None:
        for text, (cls, op) in self.CASES.items():
            with self.subTest(text=text):
                lo, hi = _long_words(text)
                inst = isa.decode_long(lo, hi)
                self.assertEqual(inst.vcls, cls, text)
                self.assertEqual(inst.vop, op, text)
                rendered = isa.disasm_long(lo, hi, 0)
                rebuilt = assembler.assemble(rendered, isa="v2")
                self.assertEqual(rebuilt.text_words, [lo, hi], rendered)

    def test_scoped_memory_suffixes(self) -> None:
        cases = (
            ("VLD.128 V4, [R40]", isa.ORDER_RELAXED, isa.SCOPE_CTA),
            ("VLD.128.RELAXED.GPU V4, [R40]",
             isa.ORDER_RELAXED, isa.SCOPE_GPU),
            ("VLD.128.ACQ.SYS V4, [R40]",
             isa.ORDER_ACQ, isa.SCOPE_SYS),
            ("VST.128 [R40], V4", isa.ORDER_RELAXED, isa.SCOPE_CTA),
            ("VST.128.RELAXED.GPU [R40], V4",
             isa.ORDER_RELAXED, isa.SCOPE_GPU),
            ("VST.128.REL.SYS [R40], V4",
             isa.ORDER_REL, isa.SCOPE_SYS),
        )
        for text, flags, scope in cases:
            lo, hi = _long_words(text)
            inst = isa.decode_long(lo, hi)
            self.assertEqual(inst.flags, flags, text)
            self.assertEqual(inst.scope, scope, text)

    def test_non_marker_is_not_long(self) -> None:
        self.assertFalse(isa.is_long_word(0))
        self.assertFalse(isa.is_long_word(0x7 << 60))
        with self.assertRaises(ValueError):
            isa.decode_long(0x7 << 60, 0)
        word = isa.encode(isa.Instruction(cls=isa.CLS_SYS, op=0x3F))
        self.assertTrue(isa.is_long_word(word))
        # The 64-bit disassembler still reports the bare prefix as data.
        self.assertTrue(isa.disasm(word).startswith(".dword 0x"))

    def test_unknown_long_word_round_trips_as_qword(self) -> None:
        lo, hi = isa.encode_long(isa.LongInstruction(vcls=15))
        text = isa.disasm_long(lo, hi)
        self.assertTrue(text.startswith(".qword 0x"), text)
        program = assembler.assemble(text)
        self.assertEqual(program.text_words, [lo, hi])

    def test_requires_sixteen_byte_alignment(self) -> None:
        with self.assertRaises(assembler.AssemblyError) as ctx:
            assembler.assemble("MOV R1, 0\nVADD.S32x4 V0, V4, V8", isa="v2")
        self.assertIn("16-byte aligned", ctx.exception.message)

    def test_golden_vectors_present(self) -> None:
        names = {v.name for v in golden.VECTORS}
        self.assertIn("isa_v2_vecreg", names)
        self.assertIn("isa_v2_r64", names)
        for vector in golden.VECTORS:
            if vector.name not in ("isa_v2_vecreg", "isa_v2_r64"):
                continue
            result = golden.generate(vector)
            self.assertGreater(len(result.code), 2)
            self.assertGreater(len(result.gold), 0)


class TestV2LVectorEmu(unittest.TestCase):
    """V0..V15 alias R4n..R4n+3; no separate vector state."""

    def test_lanewise_integer_ops_and_alias(self) -> None:
        source = """
            MOV.S32 R4, 0x00000011
            MOV.S32 R5, 0x00000022
            MOV.S32 R6, 0x00000033
            MOV.S32 R7, 0x00000044
            MOV.S32 R8,  0x00000100
            MOV.S32 R9,  0x00000200
            MOV.S32 R10, 0x00000300
            MOV.S32 R11, 0x00000400
            .align 16
            VADD.S32x4 V3, V1, V2
            VSUB.S32x4 V4, V3, V1
            VAND.128 V5, V3, V2
            VOR.128  V6, V3, V2
            VXOR.128 V7, V3, V2
            VMOV.128 V8, V4
            MOV.S32 R40, 0x100
            MOV.S32 R41, 0
            VST.128 [R40], V3
            VST.128 [R40+0x10], V4
            VST.128 [R40+0x20], V5
            VST.128 [R40+0x30], V6
            VST.128 [R40+0x40], V7
            VST.128 [R40+0x50], V8
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_long_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual([_u32(memory, 0x100 + 4 * i) for i in range(4)],
                         [0x111, 0x222, 0x333, 0x444])
        self.assertEqual([_u32(memory, 0x110 + 4 * i) for i in range(4)],
                         [0x100, 0x200, 0x300, 0x400])
        self.assertEqual([_u32(memory, 0x120 + 4 * i) for i in range(4)],
                         [0x100, 0x200, 0x300, 0x400])
        self.assertEqual([_u32(memory, 0x130 + 4 * i) for i in range(4)],
                         [0x111, 0x222, 0x333, 0x444])
        self.assertEqual([_u32(memory, 0x140 + 4 * i) for i in range(4)],
                         [0x11, 0x22, 0x33, 0x44])
        # VMOV V8, V4 writes R32..R35 through the same word.
        self.assertEqual([_u32(memory, 0x150 + 4 * i) for i in range(4)],
                         [0x100, 0x200, 0x300, 0x400])

    def test_v0_alias_keeps_r0_zero(self) -> None:
        source = """
            MOV.S32 R1, 0x1111
            MOV.S32 R2, 0x2222
            MOV.S32 R3, 0x3333
            .align 16
            VMOV.128 V0, V0
            MOV.S32 R40, 0x100
            MOV.S32 R41, 0
            VST.128 [R40], V0
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_long_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual([_u32(memory, 0x100 + 4 * i) for i in range(4)],
                         [0, 0x1111, 0x2222, 0x3333])

    def test_scoped_load_store(self) -> None:
        source = """
            MOV.S32 R4, 0x0A0B0C0D
            MOV.S32 R5, 0x01020304
            MOV.S32 R40, 0x180
            MOV.S32 R41, 0
            .align 16
            VST.128.REL.GPU [R40], V1
            VLD.128.ACQ.GPU V8, [R40]
            VST.128 [R40+0x10], V8
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_long_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u64(memory, 0x180), 0x010203040A0B0C0D)
        self.assertEqual(_u64(memory, 0x188), 0)
        self.assertEqual(_u64(memory, 0x190), 0x010203040A0B0C0D)

    def test_predication(self) -> None:
        source = """
            MOV.S32 R4, 7
            MOV.S32 R8, 9
            SETP.EQ P0, R0, R0
            .align 16
            @P0  VADD.S32x4 V3, V1, V2
            @!P0 VADD.S32x4 V4, V1, V2
            MOV.S32 R40, 0x100
            MOV.S32 R41, 0
            VST.128 [R40], V3
            VST.128 [R40+0x10], V4
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_long_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x100), 16)
        self.assertEqual(_u32(memory, 0x110), 0)

    def test_raw_word_faults(self) -> None:
        def run_long(inst: isa.LongInstruction, *, entry: int = 0,
                     memory_size: int = 0x400):
            words = isa.long_words(inst)
            if entry:
                words = [0] * (entry // 8) + words
            return emu.run(words, block=(1, 1, 1),
                           memory=bytearray(memory_size), entry=entry,
                           max_steps=64)

        def assert_illegal(inst, needle, **kwargs):
            result = run_long(inst, **kwargs)
            self.assertFalse(result.ok, inst)
            self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION", inst)
            self.assertIn(needle, result.fault.message)

        alu = isa.LongInstruction(vcls=isa.V2L_CLASS_ALU, vop=0,
                                  rd=1, ra=2, rb=3)
        assert_illegal(alu.replace(rd=64), "outside R0..R63")
        assert_illegal(alu.replace(typ=1), "type 1")
        assert_illegal(alu.replace(round=1), "reserved v2-L")
        assert_illegal(alu.replace(scope=1), "scope/flags")
        assert_illegal(alu.replace(vcls=15), "class 15")
        vector = isa.LongInstruction(vcls=isa.V2L_CLASS_VECTOR, vop=1,
                                     rd=0, ra=2, rb=8, typ=0)
        assert_illegal(vector, "aligned 4-register group")
        mem = isa.LongInstruction(vcls=isa.V2L_CLASS_MEM, vop=0,
                                  rd=4, ra=40, typ=isa.TYP_128)
        assert_illegal(mem.replace(typ=0), "type 0")
        assert_illegal(mem.replace(flags=isa.ORDER_REL), "RELAXED or ACQ")
        assert_illegal(mem.replace(scope=3), "scope 3")
        # A 128-bit prefix at an 8-byte (not 16-byte) address is illegal.
        lo, hi = _long_words("VMOV.128 V4, V0")
        result = emu.run([0, lo, hi], block=(1, 1, 1),
                         memory=bytearray(0x400), entry=8, max_steps=8)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")
        self.assertIn("16-byte aligned", result.fault.message)
        # Reserved halves are rejected by decode.
        result = emu.run([lo | 1, hi], block=(1, 1, 1),
                         memory=bytearray(0x400), max_steps=8)
        self.assertFalse(result.ok)
        self.assertIn("reserved lo[3:0]", result.fault.message)
        result = emu.run([lo, hi | 1], block=(1, 1, 1),
                         memory=bytearray(0x400), max_steps=8)
        self.assertFalse(result.ok)
        self.assertIn("reserved hi[7:0]", result.fault.message)

    def test_misaligned_and_out_of_bounds_128_access(self) -> None:
        source = """
            MOV.S32 R40, 0x1008
            MOV.S32 R41, 0
            .align 16
            VLD.128 V4, [R40]
            EXIT
        """
        memory = bytearray(0x4000)
        result = _run_long_source(source, memory=memory)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "MISALIGNED_ACCESS")
        source = """
            MOV.S32 R40, 0x1000
            MOV.S32 R41, 0
            .align 16
            VLD.128 V4, [R40]
            EXIT
        """
        result = _run_long_source(source, memory=bytearray(0x1000))
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "PAGE_FAULT")


class TestV2LR64Emu(unittest.TestCase):
    """R32..R63 are reachable only through the 8-bit v2-L fields."""

    def test_scalar_high_registers(self) -> None:
        source = """
            MOV.S32 R40, 0x12345678
            IADD.S32 R41, R40, R40
            IMUL.S32 R42, R41, R40
            ISUB.S32 R43, R40, R41
            MOV.S32 R0, 0xdead
            MOV.S32 R50, 0x100
            MOV.S32 R51, 0
            VST.128 [R50], V10
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_long_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x100), 0x12345678)
        self.assertEqual(_u32(memory, 0x104), 0x2468acf0)
        self.assertEqual(_u32(memory, 0x108), 0x3BE9B080)
        self.assertEqual(_u32(memory, 0x10C), 0xEDCBA988)

    def test_immediate_wrap_and_vector_write(self) -> None:
        source = """
            MOV.S32 R48, 0x7fffffff
            MOV.S32 R49, 1
            IADD.S32 R49, R48, R49
            MOV.S32 R60, 0xdeadbeef
            IADD.S32 R61, R60, R60
            MOV.S32 R44, -1
            MOV.S32 R45, 0x7fffffff
            MOV.S32 R34, 0x100
            MOV.S32 R35, 0
            .align 16
            VST.128 [R34], V12
            VST.128 [R34+0x10], V15
            VST.128 [R34+0x20], V11
            VLD.128 V11, [R34]
            VADD.S32x4 V11, V11, V12
            VST.128 [R34+0x30], V11
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_long_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual([_u32(memory, 0x100 + 4 * i) for i in range(4)],
                         [0x7FFFFFFF, 0x80000000, 0, 0])
        self.assertEqual([_u32(memory, 0x110 + 4 * i) for i in range(4)],
                         [0xDEADBEEF, 0xBD5B7DDE, 0, 0])
        self.assertEqual([_u32(memory, 0x120 + 4 * i) for i in range(4)],
                         [0xFFFFFFFF, 0x7FFFFFFF, 0, 0])
        self.assertEqual([_u32(memory, 0x130 + 4 * i) for i in range(4)],
                         [0xFFFFFFFE, 0, 0, 0])

    def test_golden_r64_windows(self) -> None:
        vector = next(v for v in golden.VECTORS if v.name == "isa_v2_r64")
        result = golden.generate(vector)
        self.assertEqual(result.code[0] & isa.MASK64, result.code[0])
        self.assertGreater(len(result.gold), 0)


class TestIsaMode(unittest.TestCase):
    """``--isa v1|v2`` (docs/16-aisa-v2.md §8.3 item 3)."""

    V2_SOURCE = "VADD.S32x4 V0, V4, V8"
    V2C_SOURCE = "F2F.E4M3 R1, R2"

    def test_v1_rejects_v2_only_constructs(self) -> None:
        for source in (self.V2_SOURCE, self.V2C_SOURCE,
                       "LEA.64 R40, R42, R1"):
            with self.subTest(source=source):
                with self.assertRaises(assembler.AssemblyError):
                    assembler.assemble(source, isa="v1")

    def test_v2_accepts_v1_programs(self) -> None:
        source = "IADD R1, R2, R3\nEXIT\n"
        v1 = assembler.assemble(source, isa="v1")
        v2 = assembler.assemble(source, isa="v2")
        self.assertEqual(v1.text_words, v2.text_words)
        self.assertEqual(v1.isa_mode, "v1")
        self.assertEqual(v2.isa_mode, "v2")

    def test_auto_is_permissive(self) -> None:
        program = assembler.assemble(self.V2_SOURCE)
        self.assertEqual(program.isa_mode, "v2")
        self.assertEqual(len(program.text_words), 2)

    def test_isa_directive(self) -> None:
        program = assembler.assemble(".isa v2\n" + self.V2_SOURCE, isa="v1")
        self.assertEqual(program.isa_mode, "v2")
        with self.assertRaises(assembler.AssemblyError):
            assembler.assemble(".isa v9\nEXIT", isa="v1")

    def test_cli_default_is_v1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "program.s"
            src.write_text(self.V2_SOURCE + "\nEXIT\n")
            out = Path(tmp) / "program.hex"
            self.assertEqual(
                assembler.main([str(src), "-o", str(out), "--quiet"]), 2)
            self.assertFalse(out.exists())
            self.assertEqual(
                assembler.main([str(src), "-o", str(out), "--isa", "v2",
                                "--quiet"]), 0)
            self.assertTrue(out.exists())
            words = [int(line, 16) for line in out.read_text().split()]
            self.assertEqual(len(words), 3)  # VADD.128 = two words + EXIT
            self.assertTrue(isa.is_long_word(words[0]))


# ---------------------------------------------------------------------------
# AISA v2 subgroup/warp ops (docs/16-aisa-v2.md §4.5)
# ---------------------------------------------------------------------------


class TestSubgroupEncoding(unittest.TestCase):
    """Reserved AISA v1 MISC opcodes become v2 subgroup/warp ops."""

    CASES = {
        "BALLOT.SYNC R4, P0": (isa.CLS_MISC, 18, 0),
        "MATCH.ANY R5, R2": (isa.CLS_MISC, 19, 0),
        "REDUX.ADD UR2, R1": (isa.CLS_MISC, 22, isa.REDUX_ADD),
        "REDUX.MIN UR3, R2": (isa.CLS_MISC, 22, isa.REDUX_MIN),
        "REDUX.MAX UR4, R3": (isa.CLS_MISC, 22, isa.REDUX_MAX),
        "REDUX.AND UR5, R4": (isa.CLS_MISC, 22, isa.REDUX_AND),
        "REDUX.OR UR6, R5": (isa.CLS_MISC, 22, isa.REDUX_OR),
        "REDUX.XOR UR7, R6": (isa.CLS_MISC, 22, isa.REDUX_XOR),
    }

    def test_round_trip_and_fields(self) -> None:
        for text, (cls, op, selector) in self.CASES.items():
            with self.subTest(text=text):
                word = assembler.assemble(text, isa="v2").text_words[0]
                inst = isa.decode(word)
                self.assertEqual(inst.cls, cls, text)
                self.assertEqual(inst.op_base, op, text)
                self.assertEqual(inst.imm18, selector, text)
                self.assertFalse(inst.typ, text)
                self.assertTrue(isa.disasm(word, 0).startswith(text.split()[0]))
                self.assertEqual(
                    assembler.assemble(isa.disasm(word, 0), isa="v2")
                    .text_words[0], word, text)

    def test_v1_rejects_subgroup_ops(self) -> None:
        for text in self.CASES:
            with self.subTest(text=text):
                with self.assertRaises(assembler.AssemblyError):
                    assembler.assemble(text, isa="v1")

    def test_auto_marks_image_v2(self) -> None:
        program = assembler.assemble("BALLOT.SYNC R1, P0")
        self.assertEqual(program.isa_mode, "v2")
        self.assertEqual(program.isa_version, isa.ISA_VERSION)

    def test_no_type_or_sat_suffix(self) -> None:
        for text in ("REDUX.ADD.T1 UR2, R1", "REDUX.ADD.SAT UR2, R1",
                     "BALLOT.SYNC.T0 R1, P0", "MATCH.ANY.U32 R1, R2"):
            with self.subTest(text=text):
                with self.assertRaises(assembler.AssemblyError):
                    assembler.assemble(text, isa="v2")

    def test_not_predicable(self) -> None:
        for text in ("@P0 BALLOT.SYNC R1, P0", "@P0 MATCH.ANY R1, R2",
                     "@P0 REDUX.ADD UR1, R2"):
            with self.subTest(text=text):
                with self.assertRaises(assembler.AssemblyError):
                    assembler.assemble(text, isa="v2")

    def test_wrong_destination_register_class(self) -> None:
        # The assembler enforces the operand kinds; a raw word faults instead.
        for text in ("REDUX.ADD R1, R2", "MATCH.ANY UR1, R2",
                     "BALLOT.SYNC UR1, P0"):
            with self.subTest(text=text):
                with self.assertRaises(assembler.AssemblyError):
                    assembler.assemble(text, isa="v2")


class TestSubgroupSemantics(unittest.TestCase):
    """Active-mask semantics in the reference emulator."""

    PROGRAM = """
        .text
        .kernel subgroup
        S2R R1, %laneid
        SETP.LT P0, R1, 16
        BALLOT.SYNC R2, P0
        SHR R3, R1, 4
        MATCH.ANY R4, R3
        REDUX.ADD UR2, R1
        MOV R5, UR2
        REDUX.MIN UR2, R1
        MOV R6, UR2
        REDUX.MAX UR2, R1
        MOV R7, UR2
        REDUX.AND UR2, R3
        MOV R8, UR2
        REDUX.OR UR2, R1
        MOV R9, UR2
        REDUX.XOR UR2, R1
        MOV R10, UR2
        SHFL.IDX R11, R1, 0
        SHL R12, R1, 2
        MOV R20, 0x2000
        MOV R21, 0
        LEA.64 R22, R20, R12
        STG [R22], R2
        STG [R22+0x80], R4
        STG [R22+0x100], R5
        STG [R22+0x180], R6
        STG [R22+0x200], R7
        STG [R22+0x280], R8
        STG [R22+0x300], R9
        STG [R22+0x380], R10
        STG [R22+0x400], R11
        EXIT
    """

    def test_full_warp_ops(self) -> None:
        memory = bytearray(0x4000)
        result = _run_source(self.PROGRAM, block=(32, 1, 1), memory=memory)
        self.assertTrue(result.ok, result.fault)
        for lane in range(32):
            base = 0x2000 + 4 * lane
            self.assertEqual(_u32(memory, base), 0x0000FFFF, f"lane {lane}")
            expected_match = 0x0000FFFF if lane < 16 else 0xFFFF0000
            self.assertEqual(_u32(memory, base + 0x80), expected_match,
                             f"lane {lane}")
            self.assertEqual(_u32(memory, base + 0x100), 496, f"lane {lane}")
            self.assertEqual(_u32(memory, base + 0x180), 0, f"lane {lane}")
            self.assertEqual(_u32(memory, base + 0x200), 31, f"lane {lane}")
            self.assertEqual(_u32(memory, base + 0x280), 0, f"lane {lane}")
            self.assertEqual(_u32(memory, base + 0x300), 31, f"lane {lane}")
            self.assertEqual(_u32(memory, base + 0x380), 0, f"lane {lane}")
            self.assertEqual(_u32(memory, base + 0x400), 0, f"lane {lane}")

    def test_redux_signed_min_max_and_wrap(self) -> None:
        source = """
            .text
            S2R R1, %laneid
            IADD R2, R1, -20         ; lanes 0..19 negative, 20..31 positive
            REDUX.MIN UR2, R2
            REDUX.MAX UR3, R2
            REDUX.ADD UR4, R1
            MOV R5, UR2
            MOV R6, UR3
            MOV R7, UR4
            SHL R8, R1, 2
            MOV R20, 0x2000
            MOV R21, 0
            LEA.64 R22, R20, R8
            STG [R22], R5
            STG [R22+0x80], R6
            STG [R22+0x100], R7
            EXIT
        """
        memory = bytearray(0x4000)
        result = _run_source(source, block=(32, 1, 1), memory=memory)
        self.assertTrue(result.ok, result.fault)
        # Signed -20 is the minimum and +11 the maximum.
        self.assertEqual(_u32(memory, 0x2000), (-20) & M32)
        self.assertEqual(_u32(memory, 0x2080), 11)
        self.assertEqual(_u32(memory, 0x2100), 496)

    def test_divergent_match_any_and_redux_use_path_mask(self) -> None:
        source = """
            .text
            S2R R1, %laneid
            AND R2, R1, 1
            SETP.EQ P0, R2, 0
            SHR R3, R1, 4
            BSSY join
            @P0 BRA even
            MATCH.ANY R4, R3
            REDUX.ADD UR2, R1
            MOV R5, UR2
            BRA join
        even:
            MATCH.ANY R4, R3
            REDUX.ADD UR2, R1
            MOV R5, UR2
        join:
            BSYNC
            SHL R6, R1, 2
            MOV R20, 0x2000
            MOV R21, 0
            LEA.64 R22, R20, R6
            STG [R22], R4
            STG [R22+0x80], R5
            EXIT
        """
        memory = bytearray(0x4000)
        result = _run_source(source, block=(32, 1, 1), memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x2000), 0x00005555)       # even, group 0
        self.assertEqual(_u32(memory, 0x2080), 240)              # even sum
        self.assertEqual(_u32(memory, 0x2004), 0x0000AAAA)       # odd, group 0
        self.assertEqual(_u32(memory, 0x2084), 256)              # odd sum
        self.assertEqual(_u32(memory, 0x2040), 0x55550000)       # lane 16
        self.assertEqual(_u32(memory, 0x20C0), 240)              # lane 16
        self.assertEqual(_u32(memory, 0x2044), 0xAAAA0000)       # lane 17
        self.assertEqual(_u32(memory, 0x20C4), 256)              # lane 17

    def test_ballot_sync_faults_when_diverged(self) -> None:
        source = """
            .text
            S2R R1, %laneid
            AND R2, R1, 1
            SETP.EQ P0, R2, 0
            BSSY join
            @P0 BRA even
            BALLOT.SYNC R3, P0
            BRA join
        even:
            NOP
        join:
            BSYNC
            EXIT
        """
        result = _run_source(source, block=(32, 1, 1))
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")
        self.assertIn("convergent", result.fault.message)


class TestSubgroupFaults(unittest.TestCase):
    """Raw words must not be able to bypass the operand/field contract."""

    @staticmethod
    def _run_word(word: int) -> emu.Result:
        exit_word = assembler.assemble("EXIT", isa="v1").text_words[0]
        return emu.run([word, exit_word], block=(1, 1, 1),
                       memory=bytearray(0x1000), max_steps=4)

    def _assert_illegal(self, word: int, what: str) -> None:
        result = self._run_word(word)
        self.assertFalse(result.ok, what)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION", what)

    def test_redux_reserved_fields(self) -> None:
        word = assembler.assemble("REDUX.ADD UR2, R1", isa="v2").text_words[0]
        cases = {
            "GPR destination": word & ~(1 << isa.SHIFT_RD_UNI),
            "typ": word | (1 << isa.SHIFT_TYP),
            "sat": word | (1 << isa.SHIFT_SAT),
            "abs_a": word | (1 << isa.SHIFT_ABS_A),
            "selector 6": word | (6 << isa.SHIFT_IMM18),
            "selector 7": word | (7 << isa.SHIFT_IMM18),
            "imm18 above selector": word | (1 << (isa.SHIFT_IMM18 + 3)),
            "immediate form": word | (isa.OP_IMM_FORM << isa.SHIFT_OP),
            "predicated": word | (1 << isa.SHIFT_PE),
        }
        for what, raw in cases.items():
            with self.subTest(what=what):
                self._assert_illegal(raw, what)

    def test_ballot_and_match_any_reserved_fields(self) -> None:
        ballot = assembler.assemble("BALLOT.SYNC R2, P0",
                                    isa="v2").text_words[0]
        match = assembler.assemble("MATCH.ANY R2, R1",
                                   isa="v2").text_words[0]
        for name, word in (("ballot", ballot), ("match", match)):
            for what, mask in (
                ("rd_uni", 1 << isa.SHIFT_RD_UNI),
                ("typ", 1 << isa.SHIFT_TYP),
                ("sat", 1 << isa.SHIFT_SAT),
                ("imm18", 1 << isa.SHIFT_IMM18),
                ("immediate form", isa.OP_IMM_FORM << isa.SHIFT_OP),
                ("predicated", 1 << isa.SHIFT_PE),
            ):
                with self.subTest(op=name, field=what):
                    self._assert_illegal(word | mask, f"{name} {what}")


# ---------------------------------------------------------------------------
# Capability/ABI descriptor (docs/16-aisa-v2.md §3.4, §8.3)
# ---------------------------------------------------------------------------


class TestCapabilityABI(unittest.TestCase):
    def test_s2r_constants(self) -> None:
        source = """
            .text
            S2R R2, %isa_version
            S2R R3, %isa_features
            S2R R4, %warps_per_cta
            MOV R10, 0x2000
            MOV R11, 0
            STG [R10], R2
            STG [R10+4], R3
            STG [R10+8], R4
            EXIT
        """
        memory = bytearray(0x4000)
        result = _run_source(source, block=(64, 1, 1), memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x2000), isa.ISA_VERSION)
        self.assertEqual(_u32(memory, 0x2004), isa.ISA_FEATURES)
        self.assertEqual(_u32(memory, 0x2008), 2)  # 64 threads = 2 warps

    def test_feature_bitmask_contract(self) -> None:
        self.assertEqual(isa.ISA_VERSION, 0x00020000)
        self.assertEqual(isa.ISA_FEATURES, 0x1FF)
        bits = {
            isa.ISA_FEATURE_V2C_NUMERICS: 0,
            isa.ISA_FEATURE_V2C_ADDRESSING: 1,
            isa.ISA_FEATURE_V2L: 2,
            isa.ISA_FEATURE_DIVERGENCE: 3,
            isa.ISA_FEATURE_SCOPED_MEMORY: 4,
            isa.ISA_FEATURE_FP8: 5,
            isa.ISA_FEATURE_TF32: 6,
            isa.ISA_FEATURE_INT4: 7,
            isa.ISA_FEATURE_SUBGROUP: 8,
        }
        for bit, index in bits.items():
            self.assertEqual(bit, 1 << index)
            self.assertTrue(isa.ISA_FEATURE_NAMES[index])
        self.assertTrue(isa.ISA_FEATURES & isa.ISA_FEATURE_SUBGROUP)
        self.assertEqual(len(isa.ISA_FEATURE_NAMES), 9)

    def test_special_register_names(self) -> None:
        for name, sr in (("%isa_version", 26), ("%isa_features", 27),
                         ("%warps_per_cta", 28)):
            self.assertEqual(isa.parse_special_register(name), sr)
            self.assertEqual(isa.format_special_register(sr), name)
        self.assertEqual(isa.parse_special_register("isa_features"), 27)

    def test_image_capability_fields(self) -> None:
        v1 = assembler.assemble("EXIT", isa="v1")
        v2 = assembler.assemble("F2F.E4M3 R1, R2", isa="v2")
        self.assertEqual((v1.isa_version, v1.isa_features, v1.e_flags),
                         (isa.ISA_VERSION_V1, 0, 0))
        self.assertEqual((v2.isa_version, v2.isa_features, v2.e_flags),
                         (isa.ISA_VERSION, isa.ISA_FEATURES,
                          capability.ELF_EF_AURORA_V2))
        data = v2.to_dict()
        self.assertEqual(data["isa_version"], "0x00020000")
        self.assertEqual(data["isa_features"], "0x000001ff")
        self.assertEqual(data["e_flags"], 1)

    def test_note_round_trip(self) -> None:
        image = assembler.assemble("EXIT", isa="v2")
        note = image.elf_note()
        parsed = capability.parse_note(note)
        self.assertEqual(parsed.isa_version, isa.ISA_VERSION)
        self.assertEqual(parsed.isa_features, isa.ISA_FEATURES)
        self.assertEqual(parsed.e_flags, capability.ELF_EF_AURORA_V2)
        self.assertTrue(parsed.is_v2)
        self.assertIn("subgroup", parsed.feature_names)
        self.assertEqual(capability.NOTE_SECTION, ".note.aurora.isa")
        # The name is NUL-terminated and padded to 4 bytes.
        self.assertEqual(note[:12],
                         (7).to_bytes(4, "little") +
                         (16).to_bytes(4, "little") +
                         (1).to_bytes(4, "little"))
        self.assertEqual(note[12:20], b"Aurora\0\0")

    def test_note_parse_rejects_malformed_descriptors(self) -> None:
        note = assembler.assemble("EXIT", isa="v2").elf_note()
        bad = {
            "truncated header": note[:8],
            "wrong type": note[:8] + (2).to_bytes(4, "little") + note[12:],
            "wrong name": note[:12] + b"Other\0\0\0" + note[20:],
            "reserved word": note[:-4] + (1).to_bytes(4, "little"),
        }
        for what, data in bad.items():
            with self.subTest(what=what):
                with self.assertRaises(ValueError):
                    capability.parse_note(data)

    def test_cli_emits_capability_and_note(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "program.s"
            src.write_text("F2F.E4M3 R1, R2\nEXIT\n", encoding="utf-8")
            hex_out = Path(tmp) / "program.hex"
            note_out = Path(tmp) / "program.note"
            cap_out = Path(tmp) / "aurora-isa.json"
            self.assertEqual(assembler.main([
                str(src), "-o", str(hex_out), "--isa", "v2",
                "--elf-note", str(note_out), "--capability", str(cap_out),
                "--quiet",
            ]), 0)
            parsed = capability.parse_note(note_out.read_bytes())
            self.assertEqual(parsed.isa_version, isa.ISA_VERSION)
            metadata = json.loads(cap_out.read_text(encoding="utf-8"))
            self.assertEqual(metadata["format"], "aurora-isa")
            self.assertEqual(metadata["isa"], "v2")
            self.assertEqual(metadata["e_flags"], 1)
            self.assertEqual(metadata["isa_features"], "0x000001ff")

    def test_golden_vectors_present(self) -> None:
        names = {v.name for v in golden.VECTORS}
        self.assertIn("isa_v2_subgroup", names)
        self.assertIn("isa_v2_capability", names)
        for name in ("isa_v2_subgroup", "isa_v2_capability"):
            vector = next(v for v in golden.VECTORS if v.name == name)
            result = golden.generate(vector)
            self.assertGreater(len(result.code), 2)
            self.assertGreater(len(result.gold), 0)
        capability_vector = next(v for v in golden.VECTORS
                                 if v.name == "isa_v2_capability")
        gold = golden.generate(capability_vector).gold
        words = [int.from_bytes(gold[4 * i:4 * i + 4], "little")
                 for i in range(3)]
        self.assertEqual(words, [isa.ISA_VERSION, isa.ISA_FEATURES, 1])


if __name__ == "__main__":
    unittest.main()
