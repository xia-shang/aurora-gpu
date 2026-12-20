"""Unit tests for the bounded 128-bit global vector-memory slice (G2.10)."""

from __future__ import annotations

import unittest

from aurora_asm import assembler, emu, isa

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1


def run_source(source: str, *, block: int = 1, memory: bytearray | None = None):
    program = assembler.assemble(source)
    if memory is None:
        memory = bytearray(0x4000)
    result = emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                     memory=memory, max_steps=100_000)
    return program, memory, result


def words16(memory: bytearray, addr: int) -> list[int]:
    return [int.from_bytes(memory[addr + 4 * i:addr + 4 * i + 4], "little")
            for i in range(4)]


def put_words16(memory: bytearray, addr: int, words: list[int]) -> None:
    for i, word in enumerate(words):
        memory[addr + 4 * i:addr + 4 * i + 4] = (word & MASK32).to_bytes(
            4, "little")


class TestMemory128(unittest.TestCase):
    def test_assembler_aliases_use_typ128(self) -> None:
        for text, op in (("LDG.128 R4, [R10]", 0),
                         ("STG.128 [R10], R4", 1),
                         ("LD.128 R4, [R10]", 2),
                         ("ST.128 [R10], R4", 3)):
            with self.subTest(text=text):
                program = assembler.assemble(text + "\nEXIT")
                inst = isa.decode(program.text_words[0])
                self.assertEqual(inst.cls, isa.CLS_MEM)
                self.assertEqual(inst.op_base, op)
                self.assertEqual(inst.typ, isa.TYP_128)

    def test_little_endian_split_merge_offsets_and_generic_ops(self) -> None:
        source = """
            MOV R10, 0x100
            MOV R11, 0
            LDG.128 R4, [R10]
            LD.128 R8, [R10+16]
            MOV R12, 0x200
            MOV R13, 0
            STG.128 [R12], R4
            ST.128 [R12+16], R8
            EXIT
        """
        memory = bytearray(0x400)
        payload0 = [0x89ABCDEF, 0x01234567, 0xFEDCBA98, 0x76543210]
        payload1 = [0x11111111, 0x22222222, 0x33333333, 0x44444444]
        put_words16(memory, 0x100, payload0)
        put_words16(memory, 0x110, payload1)
        _, memory, result = run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(words16(memory, 0x200), payload0)
        self.assertEqual(words16(memory, 0x210), payload1)
        # Low address carries the first register/low word of the little-endian
        # split; bytes 0..3 come from R4 and bytes 12..15 from R7.
        self.assertEqual(memory[0x200:0x204],
                         payload0[0].to_bytes(4, "little"))

    def test_dynamic_index_predication_and_divergence(self) -> None:
        source = """
            .isa v2
            .text
            S2R R1, %tid.x
            SHL R2, R1, 4
            MOV R20, 0x100
            MOV R21, 0
            LEA.64 R22, R20, R2
            LDG.128 R4, [R22]
            MOV R24, 0x400
            MOV R25, 0
            LEA.64 R26, R24, R2
            AND R3, R1, 1
            SETP.EQ.U32 P0, R3, 0
            BSSY join
            @P0 BRA even_path
            NOT R4, R4
            NOT R5, R5
            NOT R6, R6
            NOT R7, R7
            STG.128 [R26], R4
            BRA join
        even_path:
            MOV R8, R4
            MOV R9, R5
            MOV R10, R6
            MOV R11, R7
            STG.128 [R26], R8
        join:
            BSYNC
            @P0 LDG.128 R12, [R22+16]
            @P0 STG.128 [R26+0x80], R12
            EXIT
        """
        memory = bytearray(0x800)
        values = [
            [0x1000 + 4 * lane + k for k in range(4)]
            for lane in range(16)
        ]
        for lane, words in enumerate(values):
            put_words16(memory, 0x100 + 16 * lane, words)
        _, memory, result = run_source(source, block=8, memory=memory)
        self.assertTrue(result.ok, result.fault)
        for lane in range(8):
            words = values[lane]
            if lane % 2 == 0:
                self.assertEqual(words16(memory, 0x400 + 16 * lane), words)
                self.assertEqual(words16(memory, 0x480 + 16 * lane),
                                 values[lane + 1])
            else:
                want = [(~w) & MASK32 for w in words]
                self.assertEqual(words16(memory, 0x400 + 16 * lane), want)
                self.assertEqual(words16(memory, 0x480 + 16 * lane),
                                 [0] * 4)

    def test_uniform_ur_source_window_and_r0_window(self) -> None:
        source = """
            MOV.U UR4, 0x1111
            MOV.U UR5, 0x2222
            MOV.U UR6, 0x3333
            MOV.U UR7, 0x4444
            MOV R10, 0x100
            MOV R11, 0
            STG.128 [R10], UR4
            ; Load into R0..R3: R0 must stay hardwired zero.
            LDG.128 R0, [R10]
            MOV R12, 0x200
            MOV R13, 0
            STG.128 [R12], R0
            EXIT
        """
        memory = bytearray(0x400)
        _, memory, result = run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(words16(memory, 0x100),
                         [0x1111, 0x2222, 0x3333, 0x4444])
        self.assertEqual(words16(memory, 0x200),
                         [0, 0x2222, 0x3333, 0x4444])

    def test_line_boundaries_and_byte_sentinels(self) -> None:
        source = """
            MOV R10, 0x1000
            MOV R11, 0
            MOV R20, 0x1000
            MOV R21, 0
            LDG.128 R4, [R20+0]
            LDG.128 R8, [R20+16]
            LDG.128 R12, [R20+48]
            LDG.128 R16, [R20+64]
            MOV R24, 0x2000
            MOV R25, 0
            STG.128 [R24+0], R4
            STG.128 [R24+16], R8
            STG.128 [R24+48], R12
            STG.128 [R24+64], R16
            EXIT
        """
        memory = bytearray(0x3000)
        for off in range(0, 0x100, 16):
            put_words16(memory, 0x1000 + off,
                        [0xA000 + off + k for k in range(4)])
        # Sentinels around every destination line; only the four 16-byte
        # stores may change their addressed words (offsets 0/16/48 touch two
        # lines, 64 the next line).  Compare the whole destination region
        # byte-for-byte against the sentinel image with just those stores.
        for off in range(0, 0x100, 4):
            memory[0x2000 + off:0x2004 + off] = (0xBBBB0000 + off).to_bytes(
                4, "little")
        expected = bytearray(memory[0x2000:0x2100])
        for off in (0, 16, 48, 64):
            put_words16(expected, off,
                        [0xA000 + off + k for k in range(4)])
        _, memory, result = run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(memory[0x2000:0x2100], bytes(expected))
        for off in (32, 80, 96):
            self.assertEqual(words16(memory, 0x2000 + off),
                             [0xBBBB0000 + off + 4 * k for k in range(4)])

    def test_predicated_off_misaligned_lane_does_not_fault(self) -> None:
        source = """
            .isa v2
            .text
            S2R R1, %tid.x
            AND R3, R1, 1
            SETP.EQ.U32 P0, R3, 0
            SHL R2, R1, 4
            SHL R4, R3, 2
            IADD R2, R2, R4
            MOV R10, 0x100
            MOV R11, 0
            LEA.64 R12, R10, R2
            MOV R14, 0x200
            MOV R15, 0
            LEA.64 R16, R14, R2
            @P0 LDG.128 R4, [R12]
            @P0 STG.128 [R16], R4
            EXIT
        """
        memory = bytearray(0x400)
        for lane in range(4):
            put_words16(memory, 0x100 + 16 * lane,
                        [0x40 + lane + k for k in range(4)])
        _, memory, result = run_source(source, block=4, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(words16(memory, 0x200), [0x40, 0x41, 0x42, 0x43])
        self.assertEqual(words16(memory, 0x220), [0x42, 0x43, 0x44, 0x45])
        self.assertEqual(memory[0x210:0x220], bytes(16))
        self.assertEqual(memory[0x230:0x240], bytes(16))

    def test_misaligned_load_store_and_prevalidation(self) -> None:
        for text in ("LDG.128 R4, [R10]", "STG.128 [R10], R4",
                     "LD.128 R4, [R10+8]", "ST.128 [R10+4], R4"):
            with self.subTest(text=text):
                source = f"""
                    MOV R10, 0x104
                    MOV R11, 0
                    MOV R4, 1
                    MOV R5, 2
                    MOV R6, 3
                    MOV R7, 4
                    {text}
                    EXIT
                """
                memory = bytearray(0x400)
                _, memory, result = run_source(source, memory=memory)
                self.assertFalse(result.ok)
                self.assertEqual(result.fault.code, 2)

        # Active lane 0 is aligned, lane 1 is misaligned: the whole store
        # faults before lane 0 writes anything.
        source = """
            .isa v2
            .text
            S2R R1, %tid.x
            SHL R2, R1, 4
            AND R3, R1, 1
            SHL R4, R3, 2
            IADD R2, R2, R4
            MOV R10, 0x100
            MOV R11, 0
            LEA.64 R12, R10, R2
            MOV R8, 0xAB
            MOV R9, 0xCD
            STG.128 [R12], R8
            EXIT
        """
        memory = bytearray(0x400)
        _, memory, result = run_source(source, block=2, memory=memory)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.code, 2)
        self.assertEqual(memory[0x100:0x120], bytes(0x20))

    def test_out_of_range_aligned_access_is_page_fault(self) -> None:
        source = """
            MOV R10, 0x3FF0
            MOV R11, 0
            LDG.128 R4, [R10+16]
            EXIT
        """
        memory = bytearray(0x4000)
        _, _, result = run_source(source, memory=memory)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.code, 3)

    def test_bad_windows_shared_const_and_atomics_fault_code1(self) -> None:
        I = isa.Instruction
        M = isa.CLS_MEM
        cases = [
            ("odd load dest", I(cls=M, op=0, rd=5, ra=10, typ=isa.TYP_128)),
            ("partial load dest", I(cls=M, op=0, rd=30, ra=10,
                                    typ=isa.TYP_128)),
            ("uniform load dest", I(cls=M, op=0, rd_uni=True, rd=4, ra=10,
                                    typ=isa.TYP_128)),
            ("odd base", I(cls=M, op=0, rd=4, ra=11, typ=isa.TYP_128)),
            ("uniform base range", I(cls=M, op=0, rd=4, ra_uni=True, ra=16,
                                     typ=isa.TYP_128)),
            ("odd store source", I(cls=M, op=1, ra=10, rb=5,
                                   typ=isa.TYP_128)),
            ("partial store source", I(cls=M, op=1, ra=10, rb=30,
                                       typ=isa.TYP_128)),
            ("uniform source odd", I(cls=M, op=1, ra=10, rb_uni=True, rb=3,
                                     typ=isa.TYP_128)),
            ("uniform source range", I(cls=M, op=1, ra=10, rb_uni=True, rb=14,
                                       typ=isa.TYP_128)),
            ("generic load odd dest", I(cls=M, op=2, rd=5, ra=10,
                                        typ=isa.TYP_128)),
            ("shared LDS.128", I(cls=M, op=4, rd=4, ra=0, typ=isa.TYP_128)),
            ("shared STS.128", I(cls=M, op=5, ra=0, rb=4, typ=isa.TYP_128)),
            ("constant LDC.128", I(cls=M, op=6, rd=4, typ=isa.TYP_128)),
            ("16-byte ATOM", I(cls=M, op=11, rd=4, ra=10, rb=6, rc=8,
                               typ=isa.TYP_128, imm18=0)),
            ("16-byte ATOMS", I(cls=M, op=12, rd=4, ra=2, rb=6, rc=8,
                                typ=isa.TYP_128, imm18=0)),
        ]
        exit_word = isa.encode(I(cls=isa.CLS_CTRL, op=3))
        for label, inst in cases:
            with self.subTest(label=label):
                result = emu.run([isa.encode(inst), exit_word],
                                 block=(1, 1, 1),
                                 memory=bytearray(0x2000), max_steps=4)
                self.assertFalse(result.ok, label)
                self.assertEqual(result.fault.code, 1, label)

    def test_assembled_shared_and_const_128_fault(self) -> None:
        for source in (
            "MOV R4, 0\nLDS.128 R8, [R4]\nEXIT\n",
            "MOV R4, 0\nMOV R8, 1\nSTS.128 [R4], R8\nEXIT\n",
            "LDC.128 R4, [0x100]\nEXIT\n",
        ):
            with self.subTest(source=source):
                _, _, result = run_source(source)
                self.assertFalse(result.ok)
                self.assertEqual(result.fault.code, 1)

    def test_relu_example_and_wide_fault_programs(self) -> None:
        program = assembler.assemble_file("tests/programs/relu.s")
        memory = bytearray(0x4000)
        result = emu.run(program, grid=(1, 1, 1), block=(16, 1, 1),
                         memory=memory, max_steps=100_000)
        self.assertTrue(result.ok, result.fault)
        values = [int.from_bytes(memory[0x2000 + 4 * i:0x2004 + 4 * i],
                                 "little", signed=True) for i in range(64)]
        self.assertEqual(values[0], 0)
        self.assertEqual(values[34], 2)
        self.assertEqual(values[63], 89)

        for name, code in (("wide_misaligned_ldg128", 2),
                           ("wide_window_stg128", 1)):
            prog = assembler.assemble_file(
                f"tests/programs/{name}.s")
            ref = emu.run(prog, grid=(1, 1, 1), block=(32, 1, 1),
                          memory=bytearray(0x4000), max_steps=100)
            self.assertFalse(ref.ok, name)
            self.assertEqual(ref.fault.code, code, name)


if __name__ == "__main__":
    unittest.main()
