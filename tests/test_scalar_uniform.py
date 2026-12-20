"""Unit/model tests for the A3.2 opt-in scalar/uniform datapath and export bus.

Covers the assembler/emulator contract for the bounded class-4 MISC scalar
extension (UADD/USUB/UAND/UOR/UXOR/USHL/USHR/USAR/UEXP), UR0 hardwired zero,
immediate/register forms, export record ordering, malformed-field faults and
the v1-target rejection matrix. RTL configuration/host-window checks live in
ScalarSpec.scala, tests/test_host_regs.py and tests/run_scalar_export_sim.py.
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from aurora_asm import assembler, emu, isa  # noqa: E402

M32 = (1 << 32) - 1


def _u32(mem: bytearray, addr: int) -> int:
    return int.from_bytes(mem[addr:addr + 4], "little")


def _s32(v: int) -> int:
    v &= M32
    return v - (1 << 32) if v & (1 << 31) else v


def _model(op: str, a: int, b: int) -> int:
    a &= M32
    b &= M32
    if op == "UADD":
        return (a + b) & M32
    if op == "USUB":
        return (a - b) & M32
    if op == "UAND":
        return a & b
    if op == "UOR":
        return a | b
    if op == "UXOR":
        return a ^ b
    if op == "USHL":
        return (a << (b & 31)) & M32
    if op == "USHR":
        return a >> (b & 31)
    if op == "USAR":
        return (_s32(a) >> (b & 31)) & M32
    raise AssertionError(op)


def _run_inst(inst: isa.Instruction, *, block: int = 1) -> emu.Result:
    prog = assembler.assemble("") if False else None
    # Assemble a one-word raw program through the emulator loader.
    return emu.run([isa.encode(inst)], grid=(1, 1, 1), block=(block, 1, 1),
                   memory=bytearray(0x400), max_steps=8)


class TestScalarUniformModel(unittest.TestCase):
    def test_encoding_round_trip_and_flags(self) -> None:
        cases = {
            "UADD UR3, UR1, UR2": ("UADD", 23, False),
            "USUB UR4, UR3, 5": ("USUB", 24, True),
            "UAND UR5, UR4, UR1": ("UAND", 25, False),
            "UOR UR6, UR5, 0x100": ("UOR", 26, True),
            "UXOR UR7, UR6, 0x0f": ("UXOR", 27, True),
            "USHL UR8, UR7, UR2": ("USHL", 28, False),
            "USHR UR9, UR8, 3": ("USHR", 29, True),
            "USAR UR10, UR9, UR2": ("USAR", 30, False),
            "UEXP UR10, 0x1234": ("UEXP", 31, False),
        }
        for text, (name, op, imm) in cases.items():
            prog = assembler.assemble("    .isa v2\n    .text\n    .kernel t\n"
                                      "    " + text + "\n    EXIT\n")
            inst = isa.decode(prog.text_words[0])
            self.assertEqual(inst.cls, isa.CLS_MISC, text)
            self.assertEqual(inst.op_base, op, text)
            self.assertEqual(inst.imm_form, imm, text)
            self.assertEqual(inst.mnemonic(), name, text)
            if name != "UEXP":
                self.assertTrue(inst.rd_uni, text)
                self.assertTrue(inst.ra_uni, text)
            else:
                self.assertTrue(inst.ra_uni, text)
                self.assertEqual(inst.rd, 0, text)
            self.assertIn(name, isa.disasm(prog.text_words[0]))

    def test_emulator_corpus_outputs_and_exports(self) -> None:
        src = (ROOT / "tests/programs/scalar_uniform_export.s").read_text()
        prog = assembler.assemble_file(src) if False else assembler.assemble(src)
        mem = bytearray(0x4000)
        res = emu.run(prog, grid=(1, 1, 1), block=(32, 1, 1), memory=mem)
        self.assertTrue(res.ok, res.fault)
        self.assertEqual([_u32(mem, 0x2000 + 4 * i) for i in range(4)],
                         [0x1F80, 0x03F0, 0x00FC, 0x0055])
        self.assertEqual(res.exports, [
            (0, 0x1001, 0x1F80),
            (0, 0x1002, 0x03F0),
            (0, 0x1003, 0x00FC),
            (0, 0x1004, 0x0055),
        ])

    def test_uniform_alu_random_differential(self) -> None:
        rng = random.Random(0xA32)
        ops = ("UADD", "USUB", "UAND", "UOR", "UXOR",
               "USHL", "USHR", "USAR")
        for i in range(120):
            op = ops[i % len(ops)]
            # MOV.U currently carries an unsigned 18-bit raw pattern in the
            # reference emulator; keep the random corpus in the non-negative
            # range so the register-form comparison is independent of that.
            a = rng.randint(0, (1 << 17) - 1)
            b = rng.randint(0, (1 << 17) - 1)
            use_imm = (i % 3 == 0)
            lines = [
                "    .isa v2", "    .text", "    .kernel scalar_rand",
                f"    MOV.U UR1, {a}",
            ]
            if use_imm:
                lines.append(f"    {op} UR2, UR1, {b}")
            else:
                lines.append(f"    MOV.U UR2, {b}")
                lines.append(f"    {op} UR2, UR1, UR2")
            lines += [
                "    MOV R4, UR2",
                "    MOV R20, 0x100",
                "    MOV R21, 0",
                "    STG [R20], R4",
                "    EXIT",
            ]
            prog = assembler.assemble("\n".join(lines) + "\n")
            mem = bytearray(0x400)
            res = emu.run(prog, grid=(1, 1, 1), block=(1, 1, 1), memory=mem)
            self.assertTrue(res.ok, (i, res.fault))
            want = _model(op, a & M32, b & M32)
            self.assertEqual(_u32(mem, 0x100), want, (i, op, a, b))
            self.assertEqual(res.exports, [])

    def test_ur0_hardwired_and_rd0_ignored(self) -> None:
        src = """
            .isa v2
            .text
            .kernel ur0
            MOV.U UR1, 0x11
            UADD UR0, UR1, 1
            UADD UR2, UR0, 2
            MOV.U UR3, 5
            USUB UR0, UR3, 1
            UEXP UR0, 0x77
            MOV R4, UR2
            MOV R20, 0x100
            MOV R21, 0
            STG [R20], R4
            EXIT
        """
        prog = assembler.assemble(src)
        mem = bytearray(0x400)
        res = emu.run(prog, grid=(1, 1, 1), block=(1, 1, 1), memory=mem)
        self.assertTrue(res.ok, res.fault)
        self.assertEqual(_u32(mem, 0x100), 2)
        self.assertEqual(res.exports, [(0, 0x77, 0)])

    def test_exports_preserve_warp_and_order(self) -> None:
        src = """
            .isa v2
            .text
            .kernel exp2
            S2R R1, %warpgid
            MOV.U UR1, 0x20
            UADD UR2, UR1, 1
            SETP.EQ P0, R1, 0
            @P0 BRA exp_w0
            UEXP UR2, 0x22
            BRA exp_done
        exp_w0:
            UEXP UR1, 0x11
        exp_done:
            EXIT
        """
        prog = assembler.assemble(src)
        res = emu.run(prog, grid=(1, 1, 1), block=(64, 1, 1),
                      memory=bytearray(0x400))
        self.assertTrue(res.ok, res.fault)
        self.assertEqual(res.exports, [(0, 0x11, 0x20), (1, 0x22, 0x21)])

    def test_v1_target_rejects_scalar_opcodes(self) -> None:
        for text in ("UADD UR3, UR1, UR2", "USHL UR3, UR1, 4",
                     "UEXP UR1, 0x12"):
            src = "    .text\n    .kernel t\n    " + text + "\n    EXIT\n"
            with self.assertRaises(assembler.AssemblyError):
                assembler.assemble(src, isa="v1")
            prog = assembler.assemble(src)
            self.assertEqual(prog.isa_mode, "v2")

    def test_malformed_scalar_and_export_fault_code_1(self) -> None:
        U = lambda op=23, **kw: isa.Instruction(cls=isa.CLS_MISC, op=op, **kw)
        base = dict(rd=3, rd_uni=True, ra=1, ra_uni=True, rb=2, rb_uni=True)
        bad = [
            U(**{**base, "rd": 3, "rd_uni": False}),
            U(**{**base, "ra_uni": False}),
            U(**{**base, "rb_uni": False}),
            U(op=23 | isa.OP_IMM_FORM, rd=3, rd_uni=True, ra=1, ra_uni=True,
              rb=2, rb_uni=False, imm18=7),
            U(**{**base, "pe": True}),
            U(**{**base, "typ": 1}),
            U(**{**base, "sat": True}),
            U(**{**base, "abs_a": True}),
            U(**{**base, "rc": 1}),
            U(**{**base, "rd": 16}),
            U(op=29, rd=3, rd_uni=True, ra=1, ra_uni=True, rb=16,
              rb_uni=True),
            isa.Instruction(cls=isa.CLS_MISC, op=31, ra=1, ra_uni=True,
                            imm18=0x10),
            isa.Instruction(cls=isa.CLS_MISC, op=31 | isa.OP_IMM_FORM, ra=1,
                            ra_uni=True, imm18=0x10),
            isa.Instruction(cls=isa.CLS_MISC, op=31, rd=1, ra=1, ra_uni=True,
                            imm18=0x10),
            isa.Instruction(cls=isa.CLS_MISC, op=31, ra=1, ra_uni=False,
                            imm18=0x10),
            isa.Instruction(cls=isa.CLS_MISC, op=31, ra=1, ra_uni=True,
                            rb=2, rb_uni=True, imm18=0x10),
            isa.Instruction(cls=isa.CLS_MISC, op=31, ra=1, ra_uni=True,
                            imm18=0x10000),
        ]
        for inst in bad:
            res = _run_inst(inst)
            self.assertFalse(res.ok, hex(isa.encode(inst)))
            self.assertEqual(int(res.fault.code),
                             int(emu.FaultCode.ILLEGAL_INSTRUCTION),
                             hex(isa.encode(inst)))

    def test_export_tag_assembler_range(self) -> None:
        assembler.assemble("    .isa v2\n    .text\n    .kernel t\n"
                           "    UEXP UR1, 0xffff\n    EXIT\n")
        with self.assertRaises(assembler.AssemblyError):
            assembler.assemble("    .isa v2\n    .text\n    .kernel t\n"
                               "    UEXP UR1, 0x10000\n    EXIT\n")

    def test_export_fault_code_exists(self) -> None:
        self.assertEqual(int(emu.FaultCode.EXPORT_FAULT), 8)
        self.assertEqual(emu.FAULT_NAMES[emu.FaultCode.EXPORT_FAULT],
                         "EXPORT_FAULT")


if __name__ == "__main__":
    unittest.main()
