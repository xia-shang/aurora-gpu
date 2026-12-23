"""Unit tests for the AISA v1 assembler and reference simulator.

Run from the repository root::

    PYTHONPATH=sw python3 -m unittest discover -s tests

Only the standard library is used.
"""

from __future__ import annotations

import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SW = ROOT / "sw"
PROGRAMS = Path(__file__).resolve().parent / "programs"
sys.path.insert(0, str(SW))

from aurora_asm import assembler, emu, isa  # noqa: E402

M32 = (1 << 32) - 1
M64 = (1 << 64) - 1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _f32bits(value: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        return 0x7F800000 if value > 0 else 0xFF800000


def _f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & M32))[0]


def _u32(memory: bytearray, addr: int) -> int:
    return int.from_bytes(memory[addr:addr + 4], "little")


def _s32(x: int) -> int:
    return x - (1 << 32) if x & 0x80000000 else x


def _run_source(source: str, *, block=(1, 1, 1), grid=(1, 1, 1),
                memory: bytearray | None = None, **kwargs) -> emu.Result:
    program = assembler.assemble(source)
    if memory is None:
        memory = bytearray(0x4000)
    return emu.run(program, grid=grid, block=block, memory=memory, **kwargs)


def _example(name: str) -> assembler.AssembledProgram:
    return assembler.assemble_file(PROGRAMS / name)


def _sample_instruction(info: isa.OpInfo) -> isa.Instruction:
    """Build a representative encoding for an OpInfo (for round-trip tests)."""
    inst = isa.Instruction(cls=info.cls, op=info.op, typ=info.default_typ)
    if info.fixed_rd is not None:
        inst = inst.replace(rd=info.fixed_rd)
    if info.fixed_imm18 is not None:
        inst = inst.replace(imm18=info.fixed_imm18)
    if info.fixed_rc is not None:
        inst = inst.replace(rc=info.fixed_rc)
    for opnd in info.operands:
        kind, role = opnd.kind, opnd.role
        if kind == "gpr":
            inst = inst.replace(**{role: 1 if role == "rd" else 3})
            if role in ("rd", "ra", "rb"):
                inst = inst.replace(**{role + "_uni": False})
        elif kind in ("gpr_pair", "pair_or_imm", "pair_or_imm_rc",
                      "scalar_or_imm"):
            inst = inst.replace(**{role: 4})
            if role in ("rd", "ra", "rb"):
                inst = inst.replace(**{role + "_uni": False})
        elif kind == "ur":
            inst = inst.replace(**{role: 2})
            if role in ("rd", "ra", "rb"):
                inst = inst.replace(**{role + "_uni": True})
        elif kind == "ur_pair":
            inst = inst.replace(**{role: 2})
            if role in ("rd", "ra", "rb"):
                inst = inst.replace(**{role + "_uni": True})
        elif kind == "pred":
            inst = inst.replace(rd=2)
        elif kind in ("pred_src", "pred_sel"):
            inst = inst.replace(pred=2)
        elif kind == "pred_branch":
            inst = inst.replace(pred=2, pe=True, pi=False)
        elif kind == "gpr_or_imm":
            inst = inst.replace(**{role: 5})
        elif kind == "ur_or_imm":
            inst = inst.replace(**{role: 5})
            inst = inst.replace(**{role + "_uni": True})
        elif kind == "imm_raw":
            inst = inst.replace(imm18=0x96 if info.op == 24 else 0)
        elif kind == "sr":
            inst = inst.replace(imm18=0)
        elif kind in ("mem_g", "mem_s"):
            inst = inst.replace(ra=2, imm18=8, ra_uni=False)
        elif kind in ("mem_g_atom", "mem_s_atom"):
            inst = inst.replace(ra=2, ra_uni=False)
        elif kind == "mem_c":
            inst = inst.replace(imm18=8)
        elif kind == "cs2r":
            inst = inst.replace(imm18=1)
        elif kind == "label_rel":
            inst = inst.replace(imm18=3)
        elif kind == "label_abs":
            inst = inst.replace(imm18=4)
        elif kind == "exit_reg":
            inst = inst.replace(rd=1)
        else:  # pragma: no cover - catches new operand kinds
            raise AssertionError(f"unknown operand kind {kind}")
    return inst


# ---------------------------------------------------------------------------
# Encoding / disassembly
# ---------------------------------------------------------------------------


class TestEncoding(unittest.TestCase):
    def test_field_layout(self) -> None:
        inst = isa.Instruction(
            cls=isa.CLS_CTRL, op=0x2B, pe=True, pi=True, pred=5,
            rd_uni=True, rd=17, ra_uni=True, ra=9, rb_uni=True, rb=23,
            rc=7, imm18=(-12345) & isa.MASK18, typ=7, sat=True,
            abs_a=True, neg_a=False, abs_b=False, neg_b=True,
        )
        word = isa.encode(inst)
        self.assertEqual((word >> isa.SHIFT_CLASS) & 0xF, isa.CLS_CTRL)
        self.assertEqual((word >> isa.SHIFT_OP) & 0x3F, 0x2B)
        self.assertEqual((word >> isa.SHIFT_PE) & 1, 1)
        self.assertEqual((word >> isa.SHIFT_PI) & 1, 1)
        self.assertEqual((word >> isa.SHIFT_PRED) & 0x7, 5)
        self.assertEqual((word >> isa.SHIFT_RD_UNI) & 1, 1)
        self.assertEqual((word >> isa.SHIFT_RD) & 0x1F, 17)
        self.assertEqual((word >> isa.SHIFT_RA) & 0x1F, 9)
        self.assertEqual((word >> isa.SHIFT_RB) & 0x1F, 23)
        self.assertEqual((word >> isa.SHIFT_RC) & 0x1F, 7)
        self.assertEqual((word >> isa.SHIFT_IMM18) & isa.MASK18,
                         (-12345) & isa.MASK18)
        self.assertEqual((word >> isa.SHIFT_TYP) & 0x7, 7)
        self.assertEqual((word >> isa.SHIFT_SAT) & 1, 1)
        self.assertEqual((word >> isa.SHIFT_ABS_A) & 1, 1)
        self.assertEqual((word >> isa.SHIFT_NEG_A) & 1, 0)
        self.assertEqual((word >> isa.SHIFT_ABS_B) & 1, 0)
        self.assertEqual((word >> isa.SHIFT_NEG_B) & 1, 1)
        decoded = isa.decode(word)
        self.assertEqual(decoded, inst)
        self.assertEqual(decoded.simm18, -12345 & 0x3FFFF if False else isa.sign_extend((-12345) & isa.MASK18, 18))
        self.assertTrue(decoded.imm_form)

    def test_random_field_roundtrip(self) -> None:
        rng = random.Random(42)
        for _ in range(500):
            inst = isa.Instruction(
                cls=rng.randrange(8), op=rng.randrange(64),
                pe=bool(rng.getrandbits(1)), pi=bool(rng.getrandbits(1)),
                pred=rng.randrange(8), rd_uni=bool(rng.getrandbits(1)),
                rd=rng.randrange(32), ra_uni=bool(rng.getrandbits(1)),
                ra=rng.randrange(32), rb_uni=bool(rng.getrandbits(1)),
                rb=rng.randrange(32), rc=rng.randrange(32),
                imm18=rng.randrange(1 << 18),
                typ=rng.randrange(8), sat=bool(rng.getrandbits(1)),
                abs_a=bool(rng.getrandbits(1)), neg_a=bool(rng.getrandbits(1)),
                abs_b=bool(rng.getrandbits(1)), neg_b=bool(rng.getrandbits(1)),
            )
            self.assertEqual(isa.decode(isa.encode(inst)), inst)

    def test_encode_range_checks(self) -> None:
        with self.assertRaises(ValueError):
            isa.encode(cls=16)
        with self.assertRaises(ValueError):
            isa.encode(op=64)
        with self.assertRaises(ValueError):
            isa.encode(rd=32)
        with self.assertRaises(ValueError):
            isa.encode(imm18=1 << 18)
        with self.assertRaises(ValueError):
            isa.decode(1 << 64)

    def test_all_opcodes_roundtrip(self) -> None:
        """Every opcode table entry decodes and disassembles to the same word."""
        self.assertGreater(len(isa.ALL_OP_INFOS), 100)
        for info in isa.ALL_OP_INFOS:
            with self.subTest(mnemonic=info.mnemonic):
                inst = _sample_instruction(info)
                word = isa.encode(inst)
                self.assertEqual(isa.decode(word), inst)
                text = isa.disasm(word, 0)
                # Encoding round-trip only: the sample words for the v2
                # divergence ops are not a structured BSSY/BSYNC program, so
                # skip the static CFG pass.
                rebuilt = assembler.assemble(text, check_divergence=False)
                self.assertEqual(len(rebuilt.text_words), 1, text)
                self.assertEqual(rebuilt.text_words[0], word,
                                 f"{info.mnemonic}: {text}")

    def test_class_coverage(self) -> None:
        by_class: dict[int, int] = {}
        for info in isa.ALL_OP_INFOS:
            by_class[info.cls] = by_class.get(info.cls, 0) + 1
        self.assertEqual(by_class[isa.CLS_ALU], 32)
        self.assertEqual(by_class[isa.CLS_FP], 32)
        self.assertEqual(by_class[isa.CLS_MEM], 39)
        # 19 v1/v2-C control ops + 12 scoped MEMBAR/FENCE order/scope forms.
        self.assertEqual(by_class[isa.CLS_CTRL], 31)
        # 22 v1/v2-C misc ops + the 6 REDUX selector forms added by v2
        # (BALLOT.SYNC/MATCH.ANY reuse the existing reserved entries) + the
        # 9 bounded A3.2 scalar/uniform ops (8 ALU + UEXP).
        self.assertEqual(by_class[isa.CLS_MISC], 37)
        # 16 numeric v2-C ops + 300 scoped-memory forms + 22 64-bit ALU
        # forms (AND/OR/XOR/SHL/SHR/SAR64, 5 SETP64 selectors, SEL64,
        # SEXT/ZEXT/NEG/NOT64, MOV64, and the 5 wide-binary ops MUL/DIV/
        # REM/MIN/MAX64).  The wide-binary immediate variants reuse op 31
        # through rc[4] and are not separate OpInfo rows.
        self.assertEqual(by_class[isa.CLS_SYS], 338)

    def test_immediate_forms(self) -> None:
        cases: list[tuple[isa.OpInfo, str]] = []
        for info in isa.ALL_OP_INFOS:
            if not info.allows_imm_form:
                continue
            operands = []
            for opnd in info.operands:
                if opnd.kind in ("gpr_or_imm", "ur_or_imm", "pair_or_imm",
                                 "scalar_or_imm"):
                    operands.append("-5")
                elif opnd.kind == "pred":
                    operands.append("P2")
                elif opnd.kind == "gpr_pair":
                    operands.append("R4")
                elif opnd.kind in ("gpr",):
                    operands.append("R3" if opnd.role != "rd" else "R1")
                elif opnd.kind == "ur":
                    operands.append("UR1")
                else:  # pragma: no cover
                    operands.append("R6")
            cases.append((info, f"{info.mnemonic} " + ", ".join(operands)))
        self.assertGreaterEqual(len(cases), 25)
        for info, text in cases:
            with self.subTest(text=text):
                word = assembler.assemble(text).text_words[0]
                decoded = isa.decode(word)
                self.assertTrue(decoded.imm_form, text)
                self.assertEqual(decoded.op_base, info.op)
                self.assertEqual(decoded.simm18, -5)
                self.assertEqual(assembler.assemble(isa.disasm(word, 0))
                                 .text_words[0], word)

    def test_wide64_immediate_forms(self) -> None:
        cases = ("MUL64 R4, R6, -5", "DIV64.U64 R4, R6, 7",
                 "REM64 R4, R6, 10000", "MIN64 R4, R6, -131072",
                 "MAX64.U64 R4, R6, 131071")
        for text in cases:
            with self.subTest(text=text):
                word = assembler.assemble(text, isa="v2").text_words[0]
                inst = isa.decode(word)
                self.assertEqual(inst.op_base, 31)
                self.assertTrue(inst.rc & 0x10)
                self.assertFalse(inst.imm_form)
                self.assertEqual(inst.rb, 0)
                self.assertEqual(inst.rb_uni, False)
                rebuilt = assembler.assemble(isa.disasm(word, 0), isa="v2")
                self.assertEqual(rebuilt.text_words[0], word)

    def test_register_helpers(self) -> None:
        self.assertEqual(isa.parse_gpr("r31"), 31)
        self.assertEqual(isa.parse_gpr("R63"), 63)
        self.assertEqual(isa.parse_ur("UR15"), 15)
        self.assertEqual(isa.parse_pred("P7"), 7)
        self.assertEqual(isa.parse_vreg("V15"), 60)
        self.assertEqual(isa.format_gpr(4), "R4")
        self.assertEqual(isa.format_vreg(16), "V4")
        self.assertEqual(isa.format_ur(4), "UR4")
        self.assertEqual(isa.format_pred(4), "P4")
        self.assertEqual(isa.parse_register("UR3"), ("ur", 3))
        self.assertEqual(isa.parse_register("P2"), ("pred", 2))
        self.assertEqual(isa.parse_register("V4"), ("vreg", 16))
        for bad in ("R64", "V32", "UR16", "P8", "foo", "R-1"):
            with self.assertRaises(ValueError):
                isa.parse_register(bad)
        self.assertEqual(isa.parse_special_register("%laneid"), 0)
        self.assertEqual(isa.parse_special_register("LANEID"), 0)
        self.assertEqual(isa.parse_special_register("%tid.z"), 4)
        self.assertEqual(isa.parse_special_register("%clock_hi"), 15)
        self.assertEqual(isa.parse_special_register("25"), 25)
        self.assertEqual(isa.format_special_register(17), "%vertexid")
        with self.assertRaises(ValueError):
            isa.parse_special_register("%bogus")

    def test_disasm_unknown_word(self) -> None:
        # TEX/TLD/TEX.GRAD/TEX.CUBE have assembler opcodes; the rest of
        # class 5 (TXG opcode 8 here) is still decode-only and must render as
        # a .dword.
        word = ((isa.CLS_TEX << isa.SHIFT_CLASS) |
                (8 << isa.SHIFT_OP) | (1 << isa.SHIFT_PE))
        text = isa.disasm(word, 0)
        self.assertTrue(text.startswith(".dword 0x"))
        self.assertEqual(assembler.assemble(text).text_words[0], word)

    def test_tex_encoding(self) -> None:
        # G6.6b: TEX/TLD have real assembler opcodes now (the rest of class 5
        # remains decode-only).  ra/ra+1 is the implicit coordinate pair.
        for text, op in (("TEX R4, R6, R3", 0), ("TLD R4, R6, R3", 3)):
            word = assembler.assemble(text).text_words[0]
            inst = isa.decode(word)
            self.assertEqual(inst.cls, isa.CLS_TEX)
            self.assertEqual(inst.op_base, op)
            self.assertEqual(inst.rd, 4)
            self.assertEqual(inst.ra, 6)
            self.assertEqual(inst.rb, 3)
            self.assertIn(text.split()[0], isa.disasm(word, 0))
        # G6.6p: TEX.GRAD's optional rc names the volume W-gradient pair
        # (rc=0 disassembles with the original three operands).
        w3 = assembler.assemble("TEX.GRAD R12, R6, R3").text_words[0]
        self.assertEqual(isa.decode(w3).rc, 0)
        self.assertEqual(isa.disasm(w3, 0), "TEX.GRAD R12, R6, R3")
        w4 = assembler.assemble("TEX.GRAD R12, R6, R3, R8").text_words[0]
        self.assertEqual(isa.decode(w4).rc, 8)
        self.assertEqual(isa.disasm(w4, 0),
                         "TEX.GRAD R12, R6, R3, R8")

    def test_disasm_readable_forms(self) -> None:
        cases = {
            "IADD R1, R2, -7": isa.disasm(
                assembler.assemble("IADD R1, R2, -7").text_words[0]),
            "@!P3 LDG R1, [R2+16]": isa.disasm(
                assembler.assemble("@!P3 LDG R1, [R2+16]").text_words[0]),
            "MOV R1, -5": isa.disasm(
                assembler.assemble("MOV R1, -5").text_words[0]),
            "FSEL R1, R2, R3, P2": isa.disasm(
                assembler.assemble("FSEL R1, R2, R3, P2").text_words[0]),
        }
        for expected, actual in cases.items():
            self.assertEqual(expected, actual)


# ---------------------------------------------------------------------------
# Assembler
# ---------------------------------------------------------------------------


class TestAssembler(unittest.TestCase):
    def test_label_resolution(self) -> None:
        source = """
        .text
        .kernel k
        start:
            MOV R1, 1
            BRA forward
        back:
            EXIT
        forward:
            BRA back
        """
        program = assembler.assemble(source)
        self.assertEqual(program.labels["start"], 0)
        self.assertEqual(program.labels["back"], 16)
        self.assertEqual(program.labels["forward"], 24)
        self.assertEqual(program.entry, 0)
        self.assertEqual(program.kernel, "k")
        # BRA forward at 8: target 24 -> (24 - 16)/8 = 1
        self.assertEqual(isa.decode(program.text_words[1]).simm18, 1)
        # BRA back at 24: target 16 -> (16 - 32)/8 = -2
        self.assertEqual(isa.decode(program.text_words[3]).simm18, -2)

    def test_equ_org_align_and_data(self) -> None:
        source = r"""
        .equ N, 3
        .equ BASE, 0x1000
        .text
        .kernel k
            MOV R1, N
            MOV R2, BASE
            EXIT
        .align 8
        .byte 0xFF, 0x00, 1
        .align 4
        .dword 0x1122334455667788
        .data
        .org BASE
        msg:
            .asciz "hi\nthere\x21"
        .align 8
table:
            .word 0xDEADBEEF, -1
        """
        program = assembler.assemble(source)
        self.assertEqual(program.labels["msg"], 0x1000)
        self.assertEqual(program.labels["table"], 0x1010)
        self.assertEqual(program.data_base, 0x1000)
        self.assertEqual(program.data[:12], b"hi\nthere!\x00\x00\x00")
        self.assertEqual(program.data[0x10:0x18],
                         (0xDEADBEEF).to_bytes(4, "little") + b"\xff" * 4)
        self.assertEqual(isa.decode(program.text_words[0]).simm18, 3)
        self.assertEqual(isa.decode(program.text_words[1]).simm18, 0x1000)

    def test_comment_styles_and_strings(self) -> None:
        source = (
            '; leading comment\n'
            '    MOV R1, 1   // trailing\n'
            '    MOV R2, 2   # hash\n'
            '    .data\n'
            '    .org 0x1000\n'
            's:  .asciz "#not a comment; // still string"\n'
        )
        program = assembler.assemble(source)
        self.assertEqual(program.data,
                         b"#not a comment; // still string\x00")
        self.assertEqual(len(program.text_words), 2)

    def test_predicate_encoding(self) -> None:
        w1 = assembler.assemble("@P1 IADD R1, R2, R3").text_words[0]
        inst = isa.decode(w1)
        self.assertTrue(inst.pe)
        self.assertFalse(inst.pi)
        self.assertEqual(inst.pred, 1)
        w2 = assembler.assemble("@!P6 IADD R1, R2, R3").text_words[0]
        inst = isa.decode(w2)
        self.assertTrue(inst.pe)
        self.assertTrue(inst.pi)
        self.assertEqual(inst.pred, 6)

    def test_suffixes(self) -> None:
        checks = {
            "LDG.S32 R1, [R2]": (isa.CLS_MEM, 0, 5, False),
            "LDG.U8 R1, [R2]": (isa.CLS_MEM, 0, 0, False),
            "LDG.128 R2, [R4]": (isa.CLS_MEM, 0, 7, False),
            "LDS.64 R2, [R4]": (isa.CLS_MEM, 18, 6, False),
            "LDS.U64 R2, [R4]": (isa.CLS_MEM, 4, 6, False),
            "SETP.LT.U P1, R2, R3": (isa.CLS_ALU, 11, 1, False),
            "MIN.U R1, R2, R3": (isa.CLS_ALU, 16, 1, False),
            "SEXT.S8 R1, R2": (isa.CLS_ALU, 22, 1, False),
            "IADD.T4 R1, R2, R3": (isa.CLS_ALU, 0, 4, False),
            "FADD.SAT R1, R2, R3": (isa.CLS_FP, 0, 0, True),
            "FSETP.LT.UN P1, R2, R3": (isa.CLS_FP, 14, 1, False),
            "FADD.T2.SAT R1, R2, R3": (isa.CLS_FP, 0, 2, True),
        }
        for text, (cls, op, typ, sat) in checks.items():
            with self.subTest(text=text):
                inst = isa.decode(assembler.assemble(text).text_words[0])
                self.assertEqual((inst.cls, inst.op_base, inst.typ, inst.sat),
                                 (cls, op, typ, sat))
                self.assertEqual(assembler.assemble(isa.disasm(
                    isa.encode(inst), 0)).text_words[0], isa.encode(inst))

    def test_fp_abs_neg(self) -> None:
        inst = isa.decode(assembler.assemble(
            "FADD R1, |R2|, -R3").text_words[0])
        self.assertTrue(inst.abs_a)
        self.assertFalse(inst.neg_a)
        self.assertFalse(inst.abs_b)
        self.assertTrue(inst.neg_b)
        inst = isa.decode(assembler.assemble(
            "FFMA R1, -|R2|, R3, R4").text_words[0])
        self.assertTrue(inst.abs_a)
        self.assertTrue(inst.neg_a)

    def test_mov_immediate_uses_bit5(self) -> None:
        mov = isa.decode(assembler.assemble("MOV R1, -5").text_words[0])
        self.assertTrue(mov.imm_form)
        self.assertEqual(mov.op_base, 0)
        self.assertEqual(mov.simm18, -5)
        movu = isa.decode(assembler.assemble("MOV.U UR1, -5").text_words[0])
        self.assertTrue(movu.imm_form)
        self.assertEqual(movu.op_base, 14)
        self.assertEqual(movu.simm18, -5)

    def test_store_operand_fields(self) -> None:
        inst = isa.decode(assembler.assemble("STG [R2+16], R5").text_words[0])
        self.assertEqual(inst.rd, 0)
        self.assertEqual(inst.ra, 2)
        self.assertEqual(inst.rb, 5)
        self.assertEqual(inst.simm18, 16)
        lds = isa.decode(assembler.assemble("STS [R4+8], R7").text_words[0])
        self.assertEqual((lds.rd, lds.ra, lds.rb, lds.simm18), (0, 4, 7, 8))

    def test_atomic_selector(self) -> None:
        for selector, name in enumerate(isa.ATOM_SELECTOR_NAMES):
            text = f"ATOM.{name} R1, [R2], R3"
            if name == "CAS":
                text += ", R4"
            with self.subTest(name=name):
                inst = isa.decode(assembler.assemble(text).text_words[0])
                self.assertEqual(inst.op_base, 11)
                self.assertEqual(inst.imm18, selector)
                self.assertEqual(inst.ra, 2)
                self.assertEqual(inst.rb, 3)
                self.assertEqual(inst.rd, 1)

    def test_error_cases(self) -> None:
        cases = [
            ("BADOP R1, R2, R3", "unknown instruction"),
            ("IADD R32, R1, R2", "r32..r63"),
            ("IADD R1, R2, 131072", "signed 18-bit"),
            ("IADD R1, R2, -131073", "signed 18-bit"),
            ("@P1 SETP.EQ P0, R1, R2", "cannot be predicated"),
            ("@P8 MOV R1, R2", "malformed predicate"),
            ("FADD R1, 1, R2", "FP immediate"),
            ("LDG R1, [R3]", "even"),
            ("LDG R1, [R2+262144]", "signed 18-bit"),
            ("BRA missing_label", "undefined symbol"),
            ("IADD R1, R2", "expects at least"),
            ("IADD R1, R2, R3, R4", "expects at most"),
            ("S2R R1, %bogus", "unknown special register"),
            ("MOV.U R1, UR2", "uniform register"),
            ("LDG.U64 R3, [R2]", "even destination"),
            ("ATOM.ADD R1, [R2+4], R3", "offset"),
            (".bogus 1", "unknown directive"),
            (".equ X, 1\n.equ X, 2", "duplicate symbol"),
            ("foo:\nfoo:\nEXIT", "duplicate symbol"),
            ("MOV R1, 1/0", "division by zero"),
            ("JMP 0x100000", "1 MiB"),
            ("BRA -8", "negative"),
            (".org 0x10\n.org 0x8", "backwards"),
            ("BMSK R1, R2, R3", "expects at most"),
            ("I2F64 R1, R2, R3", "expects"),
        ]
        for source, needle in cases:
            with self.subTest(source=source):
                with self.assertRaises(assembler.AssemblyError) as ctx:
                    assembler.assemble(source, filename="case.s")
                message = str(ctx.exception)
                self.assertIn(needle.lower(), message.lower())
                self.assertTrue(message.startswith("case.s:1:")
                                or ":2: error:" in message)

    def test_outputs_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(SW)
            hex_path = tmp_path / "vecadd.hex"
            json_path = tmp_path / "vecadd.json"
            bin_path = tmp_path / "vecadd.bin"
            img_path = tmp_path / "vecadd.img"
            lst_path = tmp_path / "vecadd.lst"
            proc = subprocess.run(
                [sys.executable, "-m", "aurora_asm.assembler",
                 str(PROGRAMS / "vecadd.s"),
                 "-o", str(hex_path), "--emit-json", str(json_path),
                 "--bin", str(bin_path), "--image", str(img_path),
                 "--listing", str(lst_path), "--quiet"],
                cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

            program = _example("vecadd.s")
            hex_lines = hex_path.read_text().splitlines()
            self.assertEqual(len(hex_lines), len(program.text_words))
            for line, word in zip(hex_lines, program.text_words):
                self.assertRegex(line, r"^[0-9a-f]{16}$")
                self.assertEqual(int(line, 16), word)
            self.assertEqual(bin_path.read_bytes(), program.to_bin())

            image = img_path.read_bytes()
            self.assertEqual(image[:len(program.to_bin())], program.to_bin())
            self.assertEqual(image[0x1000:0x1004], (0).to_bytes(4, "little"))
            self.assertEqual(image[0x1004:0x1008], (1).to_bytes(4, "little"))

            payload = json.loads(json_path.read_text())
            self.assertEqual(payload["format"], "aurora-asm")
            self.assertEqual(payload["kernel"], "vecadd")
            self.assertEqual(len(payload["text_words"]), len(program.text_words))
            self.assertEqual(len(payload["instructions"]),
                             len(program.text_words))
            first = payload["instructions"][0]
            self.assertEqual(first["addr"], 0)
            self.assertRegex(first["hex"], r"^[0-9a-f]{16}$")
            self.assertGreater(first["line"], 0)
            self.assertIn("S2R", first["source"])
            self.assertEqual(payload["segments"][0]["kind"], "text")
            self.assertEqual(payload["segments"][1]["kind"], "data")
            self.assertIn("S2R", lst_path.read_text())

            emu_proc = subprocess.run(
                [sys.executable, "-m", "aurora_asm.emu", str(bin_path),
                 "--block", "32,1,1", "--load", str(img_path),
                 "--dump", "0x2000:0x20", "--json"],
                cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(emu_proc.returncode, 0, emu_proc.stderr)
            self.assertIn("0x00002000: 00 00 00 00 01 00 00 00", emu_proc.stdout)
            self.assertIn('"ok": true', emu_proc.stdout)

            alias_proc = subprocess.run(
                [sys.executable, "-m", "aurora_asm.asm",
                 str(PROGRAMS / "branch_loop.s"), "-o",
                 str(tmp_path / "loop.hex"), "--quiet"],
                cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(alias_proc.returncode, 0, alias_proc.stderr)
            self.assertEqual(len((tmp_path / "loop.hex").read_text().splitlines()),
                             len(_example("branch_loop.s").text_words))

            bad_proc = subprocess.run(
                [sys.executable, "-m", "aurora_asm.assembler",
                 str(tmp_path / "missing.s")],
                cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(bad_proc.returncode, 2)
            self.assertIn("error:", bad_proc.stderr)

    def test_image_data_offset(self) -> None:
        program = _example("vecadd.s")
        image = program.image(data_offset=0x20000)
        self.assertEqual(image[0x20000:0x20004], (0).to_bytes(4, "little"))
        self.assertEqual(len(image), 0x20000 + len(program.data))


# ---------------------------------------------------------------------------
# Emulator: core semantics
# ---------------------------------------------------------------------------


class TestEmulatorCore(unittest.TestCase):
    def test_initial_state_and_zero_registers(self) -> None:
        result = _run_source("""
            MOV R1, R0
            MOV R0, 123
            MOV R2, R0
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R1
            STG [R10+4], R2
            MOV.U UR1, 5
            MOV R3, UR0
            STG [R10+8], R3
            @P7 MOV R4, 1
            STG [R10+12], R4
            EXIT
        """)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x100), 0)
        self.assertEqual(_u32(result.memory, 0x104), 0)
        self.assertEqual(_u32(result.memory, 0x108), 0)
        self.assertEqual(_u32(result.memory, 0x10C), 1)
        self.assertGreater(result.cycles, 0)
        self.assertGreater(result.instructions, 0)
        self.assertGreater(result.lane_instructions, 0)

    def test_predication_semantics(self) -> None:
        source = """
            S2R R1, %laneid
            SHL R2, R1, 2
            MOV R10, 0x200
            MOV R11, 0
            IADD R10, R10, R2
            SETP.LT P0, R1, 16
            MOV R5, 7
            @P0 STG [R10], R5
            MOV R6, 1
            @!P0 STG [R10], R6
            EXIT
        """
        result = _run_source(source, block=(32, 1, 1))
        self.assertTrue(result.ok, result.fault)
        values = [_u32(result.memory, 0x200 + 4 * i) for i in range(32)]
        self.assertEqual(values, [7] * 16 + [1] * 16)

    def test_predicated_instruction_with_no_active_lane(self) -> None:
        result = _run_source("""
            SETP.NE P0, R1, R2
            MOV R5, 1
            @P0 IADD R5, R5, 1
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R5
            EXIT
        """)
        self.assertTrue(result.ok)
        self.assertEqual(_u32(result.memory, 0x100), 1)
        self.assertTrue(isa.decode(assembler.assemble(
            "@P0 IADD R5, R5, 1").text_words[0]).pe)

    def test_branch_and_loop(self) -> None:
        result = _run_source("""
            MOV R1, 10
            MOV R2, 0
        loop:
            IADD R2, R2, R1
            IADD R1, R1, -1
            SETP.GT P0, R1, R0
            @P0 BRA loop
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R2
            EXIT
        """)
        self.assertTrue(result.ok)
        self.assertEqual(_u32(result.memory, 0x100), 55)

    def test_bra_p(self) -> None:
        source = """
            MOV R5, 7
            SETP.EQ P0, R0, R0
            BRA.P P0, target
            MOV R5, 9
        target:
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R5
            EXIT
        """
        result = _run_source(source, block=(32, 1, 1))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x100), 7)

        source = """
            MOV R5, 7
            SETP.EQ P0, R0, R0
            BRA.P !P0, target
            MOV R5, 9
        target:
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R5
            EXIT
        """
        result = _run_source(source, block=(32, 1, 1))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x100), 9)

    def test_jmp_and_jmp_ind(self) -> None:
        source = """
            MOV R1, target
            JMP.IND R1
            MOV R5, 0
        target:
            MOV R5, 1
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R5
            EXIT
        """
        result = _run_source(source)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x100), 1)

        source = """
            JMP target
            MOV R5, 0
        target:
            MOV R10, 0x100
            MOV R11, 0
            MOV R5, 2
            STG [R10], R5
            EXIT
        """
        result = _run_source(source)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x100), 2)

    def test_exit_codes(self) -> None:
        result = _run_source("""
            S2R R1, %laneid
            EXIT R1
        """, block=(32, 1, 1))
        self.assertTrue(result.ok)
        self.assertEqual(result.exit_code, 1)  # first non-zero, lane 0 is zero
        self.assertEqual(len(result.exit_codes), 31)
        self.assertEqual(result.exit_codes[(0, 0, 31)], 31)

    def test_uniform_registers(self) -> None:
        result = _run_source("""
            S2UR UR1, %laneid
            MOV.U UR2, 7
            MOV R3, UR1
            MOV R4, UR2
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R3
            STG [R10+4], R4
            EXIT
        """, block=(32, 1, 1))
        self.assertTrue(result.ok)
        # S2UR samples lane 0; MOV.U copies the uniform value to every lane.
        self.assertEqual(_u32(result.memory, 0x100), 0)
        self.assertEqual(_u32(result.memory, 0x104), 7)

    def test_vote_and_shfl(self) -> None:
        source = """
            S2R R1, %laneid
            SETP.LT P0, R1, 16
            VOTE.ALL P1, P0
            VOTE.ANY P2, P0
            VOTE.BALLOT R2, P0
            SHFL.UP R3, R1, 1
            SHFL.DOWN R4, R1, 1
            SHFL.IDX R5, R1, 3
            SHFL.XOR R6, R1, 1
            MOV R10, 0x200
            MOV R11, 0
            STG [R10], R2
            STG [R10+4], R3
            STG [R10+8], R4
            STG [R10+12], R5
            STG [R10+16], R6
            EXIT
        """
        result = _run_source(source, block=(32, 1, 1))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x200), 0xFFFF)
        # Last lane stores the per-lane values for lane 31.
        self.assertEqual(_u32(result.memory, 0x204), 30)   # shfl.up
        self.assertEqual(_u32(result.memory, 0x208), 31)   # shfl.down (clamped)
        self.assertEqual(_u32(result.memory, 0x20C), 3)    # shfl.idx
        self.assertEqual(_u32(result.memory, 0x210), 30)   # shfl.xor
        # Lane 0 results
        self.assertEqual(_u32(result.memory, 0x200 + 0x100 * 0), 0xFFFF)

    def test_vote_all_any_predicates(self) -> None:
        source = """
            S2R R1, %laneid
            SETP.LT P0, R1, 16
            VOTE.ALL P1, P0
            VOTE.ANY P2, P0
            MOV R10, 0x100
            MOV R11, 0
            MOV R5, 0
            @P1 MOV R5, 1
            STG [R10], R5
            MOV R6, 0
            @P2 MOV R6, 1
            STG [R10+4], R6
            EXIT
        """
        result = _run_source(source, block=(32, 1, 1))
        self.assertTrue(result.ok)
        self.assertEqual(_u32(result.memory, 0x100), 0)  # not all lanes < 16
        self.assertEqual(_u32(result.memory, 0x104), 1)  # some lane < 16

    def test_prmt_r2p_p2r_cs2r(self) -> None:
        source = """
            MOV R10, 0x300
            MOV R11, 0
            LDG R1, [R10]
            LDG R2, [R10+4]
            LDG R3, [R10+8]
            PRMT R4, R1, R2, R3
            R2P P0, R1
            P2R R5, P0
            CS2R R6, %zero
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R4
            STG [R10+4], R5
            STG [R10+8], R6
            EXIT
        """
        memory = bytearray(0x400)
        memory[0x300:0x304] = (0x11223344).to_bytes(4, "little")
        memory[0x304:0x308] = (0x55667788).to_bytes(4, "little")
        memory[0x308:0x30C] = (0x76543210).to_bytes(4, "little")
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        # PRMT selects bytes with nibbles 0,1,2,3 of 0x76543210 -> indices
        # 0,1,2,3 -> bytes 44,33,22,11 of R1 -> 0x11223344.
        self.assertEqual(_u32(memory, 0x100), 0x11223344)
        self.assertEqual(_u32(memory, 0x104), 0)  # R1 bit0 = 0
        self.assertEqual(_u32(memory, 0x108), 0)

    def test_memory_widths_and_endianness(self) -> None:
        source = """
            MOV R10, 0x100
            MOV R11, 0
            LDG.U8 R1, [R10]
            LDG.S8 R2, [R10]
            LDG.U16 R3, [R10+2]
            LDG.S16 R4, [R10+2]
            LDG R5, [R10+4]
            LDG.U64 R6, [R10+8]
            MOV R12, 0x200
            MOV R13, 0
            STG [R12], R1
            STG [R12+4], R2
            STG [R12+8], R3
            STG [R12+12], R4
            STG [R12+16], R5
            STG.U64 [R12+24], R6
            EXIT
        """
        memory = bytearray(0x400)
        memory[0x100] = 0xFF
        memory[0x102:0x104] = (0x8001).to_bytes(2, "little")
        memory[0x104:0x108] = (0x89ABCDEF).to_bytes(4, "little")
        memory[0x108:0x110] = (0x0123456789ABCDEF).to_bytes(8, "little")
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x200), 0xFF)
        self.assertEqual(_u32(memory, 0x204), 0xFFFFFFFF)
        self.assertEqual(_u32(memory, 0x208), 0x8001)
        self.assertEqual(_u32(memory, 0x20C), 0xFFFF8001)
        self.assertEqual(_u32(memory, 0x210), 0x89ABCDEF)
        self.assertEqual(int.from_bytes(memory[0x218:0x220], "little"),
                         0x0123456789ABCDEF)

    def test_misaligned_and_page_faults(self) -> None:
        result = _run_source("""
            MOV R10, 0x101
            MOV R11, 0
            LDG R1, [R10]
            EXIT
        """)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "MISALIGNED_ACCESS")
        self.assertEqual(result.fault.lane, 0)

        result = _run_source("""
            MOV R10, 0x2000
            MOV R11, 0
            LDG R1, [R10]
            EXIT
        """, memory=bytearray(0x1000))
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.code, int(emu.FaultCode.PAGE_FAULT))

    def test_divergent_branch_fault(self) -> None:
        # v2: a divergent BRA.P is legal inside a BSSY/BSYNC region; outside
        # one it is an illegal instruction (docs/16-aisa-v2.md §4.2).
        result = _run_source("""
            S2R R1, %laneid
            SETP.LT P0, R1, 16
            @P0 BRA target
            MOV R2, 1
        target:
            EXIT
        """, block=(32, 1, 1))
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")
        self.assertIn("without an enclosing BSSY", result.fault.message)

    def test_trap_and_watchdog(self) -> None:
        result = _run_source("TRAP")
        self.assertEqual(result.fault.name, "TRAP")
        result = _run_source("spin:\n BRA spin", max_steps=25)
        self.assertEqual(result.fault.name, "WATCHDOG_TIMEOUT")
        self.assertEqual(result.cycles, 25)

    def test_illegal_instruction(self) -> None:
        # Class 5 (TEX) is not executed by the reference emulator.
        result = _run_source(".dword 0x5000000000000000\n EXIT")
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")

    def test_barrier_across_two_warps(self) -> None:
        source = """
            S2R R1, %tid.x
            SHL R2, R1, 2
            STS [R2], R1
            BAR.SYNC
            XOR R3, R1, 32
            SHL R4, R3, 2
            LDS R5, [R4]
            MOV R10, 0x200
            MOV R11, 0
            SHL R8, R1, 2
            IADD R10, R10, R8
            STG [R10], R5
            EXIT
        """
        result = _run_source(source, block=(64, 1, 1))
        self.assertTrue(result.ok, result.fault)
        for tid in range(64):
            self.assertEqual(_u32(result.memory, 0x200 + 4 * tid), tid ^ 32)

    def test_shared_memory_bounds(self) -> None:
        result = _run_source("""
            MOV R1, 0x8000
            LDS R2, [R1]
            EXIT
        """, block=(1, 1, 1))
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "PAGE_FAULT")

    def test_atomics(self) -> None:
        source = """
            MOV R10, 0x300
            MOV R11, 0
            MOV R6, 1
            ATOM.ADD R7, [R10], R6
            EXIT
        """
        result = _run_source(source, block=(64, 1, 1))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x300), 64)

        # CAS: succeeds when equal, leaves the value when not.
        source = """
            MOV R10, 0x300
            MOV R11, 0
            MOV R1, 5
            STG [R10], R1
            MOV R6, 7
            MOV R7, 5
            ATOM.CAS R8, [R10], R6, R7
            MOV R6, 9
            MOV R7, 5
            ATOM.CAS R9, [R10], R6, R7
            EXIT
        """
        result = _run_source(source)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x300), 7)

    def test_ldc_and_constant_bank_header(self) -> None:
        source = """
            LDC R1, [0]
            LDC R2, [0x0c]
            LDC.U64 R4, [0x18]
            LDG R6, [R4]
            MOV R10, 0x200
            MOV R11, 0
            STG [R10], R1
            STG [R10+4], R2
            STG [R10+8], R6
            EXIT
        """
        program = assembler.assemble(source)
        memory = bytearray(0x20000)
        result = emu.run(program, grid=(3, 1, 1), block=(1, 1, 1),
                         memory=memory, args=(0xCAFEBABE,))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x200), 3)     # grid.x
        self.assertEqual(_u32(memory, 0x204), 1)     # block.x
        self.assertEqual(_u32(memory, 0x208), 0xCAFEBABE)  # *args
        self.assertEqual(int.from_bytes(memory[0x10000:0x10004], "little"),
                         0xCAFEBABE)

    def test_multiple_workgroups(self) -> None:
        source = """
            S2R R1, %gridid
            S2R R2, %ctaid.x
            S2R R3, %ctaid.y
            SHL R4, R1, 4
            MOV R10, 0x3000
            MOV R11, 0
            IADD R10, R10, R4
            STG [R10], R1
            STG [R10+4], R2
            STG [R10+8], R3
            EXIT
        """
        result = _run_source(source, grid=(2, 2, 1), block=(32, 1, 1),
                             memory=bytearray(0x4000))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(result.workgroups, 4)
        self.assertEqual(result.threads, 128)
        for wg in range(4):
            base = 0x3000 + wg * 16
            self.assertEqual(_u32(result.memory, base), wg)
            self.assertEqual(_u32(result.memory, base + 4), wg % 2)
            self.assertEqual(_u32(result.memory, base + 8), wg // 2)

    def test_64bit_ops(self) -> None:
        source = """
            MOV R10, 0x100
            MOV R11, 0
            MOV R4, 5
            MOV R5, 7
            MOV R6, 3
            MOV R7, 2
            IADD64 R8, R4, R6
            STG.U64 [R10], R8
            ISUB64 R8, R4, R6
            STG.U64 [R10+8], R8
            IMAD.WIDE R12, R4, R6, R4
            STG.U64 [R10+16], R12
            SETP.EQ64 P0, R4, R4
            MOV R14, 0
            @P0 MOV R14, 1
            STG [R10+24], R14
            EXIT
        """
        memory = bytearray(0x200)
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(int.from_bytes(memory[0x100:0x108], "little"),
                         ((7 + 2) << 32) | (5 + 3))
        self.assertEqual(int.from_bytes(memory[0x108:0x110], "little"),
                         ((7 - 2) << 32) | (5 - 3))
        self.assertEqual(int.from_bytes(memory[0x110:0x118], "little"),
                         ((7 << 32) + 5 + 15) & M64)
        self.assertEqual(_u32(memory, 0x118), 1)

    def test_s2r_s2ur_and_s2r64(self) -> None:
        source = """
            S2R R1, %tid.x
            S2R R2, %warpid
            S2R R3, %ntid.x
            S2R R4, %nctaid.x
            S2R R5, %ctaid.x
            S2R R6, %gridid
            S2R R7, %lanemask
            S2R R8, %vmcnt
            S2R.64 R10, %clock_lo
            MOV R20, 0x3000
            MOV R21, 0
            STG [R20], R1
            STG [R20+4], R2
            STG [R20+8], R3
            STG [R20+12], R4
            STG [R20+16], R5
            STG [R20+20], R6
            STG [R20+24], R7
            STG [R20+28], R8
            STG.U64 [R20+32], R10
            EXIT
        """
        memory = bytearray(0x4000)
        result = emu.run(assembler.assemble(source), grid=(1, 1, 1),
                         block=(64, 1, 1), memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x3000), 63)   # tid of last lane
        self.assertEqual(_u32(memory, 0x3004), 1)    # warp 1
        self.assertEqual(_u32(memory, 0x3008), 64)   # ntid.x
        self.assertEqual(_u32(memory, 0x300c), 1)    # nctaid.x
        self.assertEqual(_u32(memory, 0x3010), 0)    # ctaid.x (wg 0 first)
        self.assertEqual(_u32(memory, 0x3018), 0xFFFFFFFF)  # lanemask
        self.assertGreaterEqual(int.from_bytes(memory[0x3020:0x3028], "little"),
                                0)

    def test_fp_semantics(self) -> None:
        source = """
            MOV R10, 0x300
            MOV R11, 0
            LDG R4, [R10]           ; 2.5
            LDG R5, [R10+4]         ; 1.0
            MOV R10, 0x100
            MOV R11, 0
            FADD R6, R4, R5
            STG [R10], R6
            FSUB R6, R4, R5
            STG [R10+4], R6
            FMUL R6, R4, R5
            STG [R10+8], R6
            FDIV R6, R4, R5
            STG [R10+12], R6
            FSQRT R6, R4
            STG [R10+16], R6
            FMIN R6, R4, R5
            STG [R10+20], R6
            FMAX R6, R4, R5
            STG [R10+24], R6
            FADD.SAT R6, R4, R5
            STG [R10+28], R6
            FADD.SAT R6, R5, R5
            STG [R10+32], R6
            F2I.S32 R6, R4
            STG [R10+36], R6
            MOV R14, 1
            I2F.S32 R6, R14
            STG [R10+40], R6
            F2F.F16 R6, R4
            STG [R10+44], R6
            F2F.F32 R6, R6
            STG [R10+48], R6
            EXIT
        """
        memory = bytearray(0x400)
        memory[0x300:0x304] = _f32bits(2.5).to_bytes(4, "little")
        memory[0x304:0x308] = _f32bits(1.0).to_bytes(4, "little")
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x100), _f32bits(3.5))
        self.assertEqual(_u32(memory, 0x104), _f32bits(1.5))
        self.assertEqual(_u32(memory, 0x108), _f32bits(2.5))
        self.assertEqual(_u32(memory, 0x10C), _f32bits(2.5))
        self.assertEqual(_u32(memory, 0x110), _f32bits(math.sqrt(2.5)))
        self.assertEqual(_u32(memory, 0x114), _f32bits(1.0))
        self.assertEqual(_u32(memory, 0x118), _f32bits(2.5))
        self.assertEqual(_u32(memory, 0x11C), _f32bits(1.0))
        self.assertEqual(_u32(memory, 0x120), _f32bits(1.0))
        self.assertEqual(_u32(memory, 0x124), 2)
        self.assertEqual(_u32(memory, 0x128), _f32bits(1.0))
        half = struct.unpack("<H", struct.pack("<e", 2.5))[0]
        self.assertEqual(_u32(memory, 0x12C), half)
        self.assertEqual(_u32(memory, 0x130), _f32bits(2.5))

    def test_fp_special_values(self) -> None:
        source = """
            MOV R10, 0x300
            MOV R11, 0
            LDG R4, [R10]           ; NaN
            LDG R5, [R10+4]         ; 1.0
            LDG R12, [R10+8]        ; -2.0
            MOV R10, 0x100
            MOV R11, 0
            FMIN R6, R4, R5
            STG [R10], R6
            FMAX R6, R4, R5
            STG [R10+4], R6
            MOV R6, 0
            FSETP.LT P0, R4, R5
            @P0 MOV R6, 1
            STG [R10+8], R6
            FSETP.NE P0, R4, R5
            MOV R7, 0
            @P0 MOV R7, 1
            STG [R10+12], R7
            FDIV R8, R5, R0
            STG [R10+16], R8
            FSQRT R9, R4
            STG [R10+20], R9
            FSQRT R13, R12
            STG [R10+24], R13
            EXIT
        """
        memory = bytearray(0x400)
        memory[0x300:0x304] = (0x7FC00000).to_bytes(4, "little")
        memory[0x304:0x308] = _f32bits(1.0).to_bytes(4, "little")
        memory[0x308:0x30C] = _f32bits(-2.0).to_bytes(4, "little")
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x100), _f32bits(1.0))
        self.assertEqual(_u32(memory, 0x104), _f32bits(1.0))
        self.assertEqual(_u32(memory, 0x108), 0)
        self.assertEqual(_u32(memory, 0x10C), 1)
        self.assertEqual(_u32(memory, 0x110), 0x7F800000)
        self.assertTrue(math.isnan(_f32(_u32(memory, 0x114))))
        self.assertTrue(math.isnan(_f32(_u32(memory, 0x118))))

    def test_ffma_and_f16(self) -> None:
        source = """
            MOV R10, 0x300
            MOV R11, 0
            LDG R4, [R10]           ; 1.1
            LDG R5, [R10+4]         ; 2.2
            LDG R6, [R10+8]         ; 0.3
            MOV R10, 0x100
            MOV R11, 0
            FFMA R7, R4, R5, R6
            STG [R10], R7
            MOV R8, 0x3C00          ; 1.0h
            MOV R9, 0x4000          ; 2.0h
            FADD.F16 R12, R8, R9
            STG [R10+4], R12
            FMUL.F16 R13, R8, R9
            STG [R10+8], R13
            EXIT
        """
        memory = bytearray(0x400)
        memory[0x300:0x304] = _f32bits(1.1).to_bytes(4, "little")
        memory[0x304:0x308] = _f32bits(2.2).to_bytes(4, "little")
        memory[0x308:0x30C] = _f32bits(0.3).to_bytes(4, "little")
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        a, b, c = 1.1, 2.2, 0.3
        try:
            fused = math.fma(a, b, c)
        except AttributeError:  # pragma: no cover - Python 3.12
            fused = a * b + c
        self.assertEqual(_u32(memory, 0x100), _f32bits(fused))
        self.assertEqual(_u32(memory, 0x104), 0x4200)  # 3.0h
        self.assertEqual(_u32(memory, 0x108), 0x4000)  # 2.0h

    def test_128bit_memory(self) -> None:
        source = """
            MOV R10, 0x100
            MOV R11, 0
            LDG.128 R4, [R10]
            MOV R12, 0x200
            MOV R13, 0
            STG.128 [R12], R4
            EXIT
        """
        memory = bytearray(0x400)
        payload = bytes(range(16))
        memory[0x100:0x110] = payload
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(bytes(memory[0x200:0x210]), payload)

    def test_shared_64bit_load_store(self) -> None:
        source = """
            MOV R4, 0
            MOV R2, 0x1234
            MOV R3, 0x5678
            STS.64 [R4], R2
            LDS.64 R6, [R4]
            STS.64 [R4+8], R6
            LDS.64 R8, [R4+8]
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R8
            STG [R10+4], R9
            LDS.64 R12, [R4]
            STG [R10+8], R12
            EXIT
        """
        memory = bytearray(0x400)
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x100), 0x1234)
        self.assertEqual(_u32(memory, 0x104), 0x5678)
        self.assertEqual(_u32(memory, 0x108), 0x1234)

    def test_shared_128bit_load_store_rejected(self) -> None:
        # G2.10 bounds 128-bit memory to global LDG/STG/LD/ST.  Shared 128-bit
        # LDS/STS are unsupported and must fault loudly (ILLEGAL_INSTRUCTION).
        source = """
            MOV R2, 0
            MOV R10, 0x100
            MOV R11, 0
            LDG.128 R4, [R10]
            STS.128 [R2+0], R4
            LDS.128 R4, [R2+0]
            MOV R10, 0x200
            MOV R11, 0
            STG.128 [R10], R4
            EXIT
        """
        memory = bytearray(0x400)
        payload = bytes(range(16))
        memory[0x100:0x110] = payload
        result = _run_source(source, memory=memory)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.code, 1)
        self.assertEqual(memory[0x200:0x210], bytes(16))

    def test_wide_access_alignment_and_window_faults(self) -> None:
        # Misaligned 128-bit global load.
        result = _run_source("""
            MOV R10, 0x108
            MOV R11, 0
            LDG.128 R4, [R10]
            EXIT
        """, memory=bytearray(0x400))
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "MISALIGNED_ACCESS")

        # Misaligned 64-bit shared load (4 is not 8-aligned).
        result = _run_source("""
            MOV R4, 4
            LDS.64 R6, [R4]
            EXIT
        """)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "MISALIGNED_ACCESS")

        # 128-bit load destination window overflows the register file.
        result = _run_source("""
            MOV R10, 0x100
            MOV R11, 0
            LDG.128 R30, [R10]
            EXIT
        """, memory=bytearray(0x400))
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.name, "ILLEGAL_INSTRUCTION")

    def test_sext_u32_is_identity(self) -> None:
        source = """
            MOV R10, 0x300
            MOV R11, 0
            LDG R4, [R10]
            SEXT.U32 R5, R4
            SEXT.S32 R6, R4
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R5
            STG [R10+4], R6
            EXIT
        """
        memory = bytearray(0x400)
        memory[0x300:0x304] = (0x89ABCDEF).to_bytes(4, "little")
        result = _run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, 0x100), 0x89ABCDEF)
        self.assertEqual(_u32(memory, 0x104), 0x89ABCDEF)

    def test_program_loading_formats(self) -> None:
        program = assembler.assemble("""
            MOV R10, 0x100
            MOV R11, 0
            MOV R1, 9
            STG [R10], R1
            EXIT
        """)
        for candidate in (program, program.text_words, program.to_bin()):
            with self.subTest(kind=type(candidate).__name__):
                result = emu.run(candidate, block=(1, 1, 1),
                                 memory=bytearray(0x200))
                self.assertTrue(result.ok, result.fault)
                self.assertEqual(_u32(result.memory, 0x100), 9)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "p.bin").write_bytes(program.to_bin())
            (tmp_path / "p.hex").write_text(program.to_hex())
            (tmp_path / "p.json").write_text(json.dumps(program.to_dict()))
            for name in ("p.bin", "p.hex", "p.json"):
                with self.subTest(file=name):
                    result = emu.run(tmp_path / name, block=(1, 1, 1),
                                     memory=bytearray(0x200))
                    self.assertTrue(result.ok, result.fault)
                    self.assertEqual(_u32(result.memory, 0x100), 9)


# ---------------------------------------------------------------------------
# Example programs
# ---------------------------------------------------------------------------


class TestExamples(unittest.TestCase):
    def test_vecadd(self) -> None:
        program = _example("vecadd.s")
        self.assertEqual(program.labels["A"], 0x1000)
        self.assertEqual(program.labels["B"], 0x1080)
        self.assertEqual(len(program.data), 256)
        result = emu.run(program, grid=(1, 1, 1), block=(32, 1, 1),
                         memory=bytearray(0x4000))
        self.assertTrue(result.ok, result.fault)
        values = [_u32(result.memory, 0x2000 + 4 * i) for i in range(32)]
        self.assertEqual(values, list(range(32)))

    def test_saxpy(self) -> None:
        program = _example("saxpy.s")
        result = emu.run(program, grid=(1, 1, 1), block=(1, 1, 1),
                         memory=bytearray(0x4000))
        self.assertTrue(result.ok, result.fault)
        values = [_f32(_u32(result.memory, 0x1080 + 4 * i)) for i in range(32)]
        expected = [2.5 * (i + 1) + 0.5 for i in range(32)]
        self.assertEqual(values, expected)

    def test_shared_reduce(self) -> None:
        program = _example("shared_reduce.s")
        result = emu.run(program, grid=(1, 1, 1), block=(32, 1, 1),
                         memory=bytearray(0x4000))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x2000), 496)

    def test_branch_loop(self) -> None:
        program = _example("branch_loop.s")
        result = emu.run(program, grid=(1, 1, 1), block=(1, 1, 1),
                         memory=bytearray(0x4000))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x1000), 5050)

    def test_triangle_vs(self) -> None:
        program = _example("triangle_vs.s")
        self.assertEqual(program.labels["V"], 0x1000)
        self.assertEqual(program.labels["C"], 0x1100)
        self.assertEqual(program.labels["K"], 0x1200)
        result = emu.run(program, grid=(1, 1, 1), block=(3, 1, 1),
                         memory=bytearray(0x4000))
        self.assertTrue(result.ok, result.fault)
        expected = [
            [1.0, 2.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            [3.0, 4.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            [5.0, 6.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        ]
        for vertex in range(3):
            got = [_f32(_u32(result.memory, 0x2000 + vertex * 32 + 4 * i))
                   for i in range(8)]
            self.assertEqual(got, expected[vertex])


# ---------------------------------------------------------------------------
# Randomized ALU differential test
# ---------------------------------------------------------------------------


class TestRandomALU(unittest.TestCase):
    BINARY = {
        "IADD": lambda a, b, c: (a + b) & M32,
        "ISUB": lambda a, b, c: (a - b) & M32,
        "IMUL": lambda a, b, c: (a * b) & M32,
        "IMAD": lambda a, b, c: (a * b + c) & M32,
        "AND": lambda a, b, c: a & b,
        "OR": lambda a, b, c: a | b,
        "XOR": lambda a, b, c: a ^ b,
        "SHL": lambda a, b, c: (a << (b & 31)) & M32,
        "SHR": lambda a, b, c: a >> (b & 31),
        "SAR": lambda a, b, c: (_s32(a) >> (b & 31)) & M32,
        "MIN": lambda a, b, c: min(_s32(a), _s32(b)) & M32,
        "MAX": lambda a, b, c: max(_s32(a), _s32(b)) & M32,
        "MIN.U": lambda a, b, c: min(a, b),
        "MAX.U": lambda a, b, c: max(a, b),
    }

    @staticmethod
    def _clz(a: int) -> int:
        return 32 if a == 0 else 32 - a.bit_length()

    @staticmethod
    def _brev(a: int) -> int:
        return int(f"{a:032b}"[::-1], 2)

    @staticmethod
    def _lop3(a: int, b: int, c: int, lut: int) -> int:
        out = 0
        for i in range(32):
            index = (((a >> i) & 1) << 2) | (((b >> i) & 1) << 1) | ((c >> i) & 1)
            out |= ((lut >> index) & 1) << i
        return out

    def test_random_differential(self) -> None:
        rng = random.Random(0xA150A)
        cases = 0
        for _ in range(260):
            a = rng.getrandbits(32)
            b = rng.getrandbits(32)
            c = rng.getrandbits(32)
            choice = rng.randrange(10)
            if choice < 6:
                name = rng.choice(list(self.BINARY))
                if name == "IMAD":
                    source = f"{name} R10, R6, R7, R8"
                else:
                    source = f"{name} R10, R6, R7"
                expected = self.BINARY[name](a, b, c)
            elif choice == 6:
                lut = rng.getrandbits(8)
                source = f"LOP3 R10, R6, R7, R8, {lut}"
                expected = self._lop3(a, b, c, lut)
            elif choice == 7:
                source = "SHF R10, R6, R7, R8"
                expected = (((a << 32) | b) >> (c & 31)) & M32
            elif choice == 8:
                name = rng.choice(["NOT", "POPC", "CLZ", "BREV", "BMSK", "IABS"])
                source = f"{name} R10, R6"
                expected = {
                    "NOT": lambda: (~a) & M32,
                    "POPC": lambda: bin(a).count("1"),
                    "CLZ": lambda: self._clz(a),
                    "BREV": lambda: self._brev(a),
                    "BMSK": lambda: (1 << (a & 31)) - 1,
                    "IABS": lambda: (0x7FFFFFFF if a == 0x80000000
                                     else ((-a) & M32 if a & 0x80000000 else a)),
                }[name]()
            else:
                typ = rng.choice(["U8", "S8", "U16", "S16"])
                source = f"SEXT.{typ} R10, R6"
                bits = int(typ[1:])
                mask = (1 << bits) - 1
                if typ.startswith("U"):
                    expected = a & mask
                else:
                    value = a & mask
                    expected = (value - (1 << bits)
                                if value & (1 << (bits - 1)) else value) & M32

            program = f"""
                MOV R4, 0x400
                MOV R5, 0
                LDG R6, [R4+0]
                LDG R7, [R4+4]
                LDG R8, [R4+8]
                {source}
                STG [R4+12], R10
                EXIT
            """
            memory = bytearray(0x800)
            memory[0x400:0x404] = a.to_bytes(4, "little")
            memory[0x404:0x408] = b.to_bytes(4, "little")
            memory[0x408:0x40C] = c.to_bytes(4, "little")
            result = _run_source(program, memory=memory)
            self.assertTrue(result.ok, result.fault)
            got = _u32(memory, 0x40C)
            self.assertEqual(got, expected & M32,
                             f"{source} a={a:#x} b={b:#x} c={c:#x}")
            cases += 1
        self.assertGreaterEqual(cases, 200)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
