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
        word = isa.encode(isa.Instruction(cls=isa.CLS_SYS, op=5))
        result = emu.run([word], block=(1, 1, 1),
                         memory=bytearray(0x1000), max_steps=4)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")

    def test_reserved_fields_fault(self) -> None:
        # v2-C leaves typ/sat/abs/neg and rd_uni reserved and requires zero.
        for inst in (
            isa.Instruction(cls=isa.CLS_SYS, op=0, typ=1),
            isa.Instruction(cls=isa.CLS_SYS, op=0, sat=True),
            isa.Instruction(cls=isa.CLS_SYS, op=0, abs_a=True),
            isa.Instruction(cls=isa.CLS_SYS, op=0, rd_uni=True),
        ):
            result = emu.run([isa.encode(inst)], block=(1, 1, 1),
                             memory=bytearray(0x1000), max_steps=4)
            self.assertFalse(result.ok, inst)
            self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION", inst)
            self.assertIn("reserved SYS", result.fault.message, inst)

    def test_suffixes_rejected(self) -> None:
        for text in ("F2F.E4M3.SAT R1, R2", "F2F.E4M3.T1 R1, R2"):
            with self.assertRaises(assembler.AssemblyError):
                assembler.assemble(text)

    def test_lea64_requires_aligned_pairs(self) -> None:
        with self.assertRaises(assembler.AssemblyError):
            assembler.assemble("LEA.64 R5, R6, R7")
        with self.assertRaises(assembler.AssemblyError):
            assembler.assemble("LEA.64 R4, R7, R8")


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


if __name__ == "__main__":
    unittest.main()
