"""Unit tests for the bounded scalar 64-bit global/shared memory slice."""

from __future__ import annotations

import unittest

from aurora_asm import assembler, emu, isa


MASK64 = (1 << 64) - 1


def run_source(source: str, *, block: int = 1, memory: bytearray | None = None):
    program = assembler.assemble(source)
    if memory is None:
        memory = bytearray(0x4000)
    result = emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                     memory=memory, max_steps=100_000)
    return program, memory, result


def u64(memory: bytearray, addr: int) -> int:
    return int.from_bytes(memory[addr:addr + 8], "little")


class TestMemory64(unittest.TestCase):
    def test_little_endian_split_merge_and_offsets(self) -> None:
        source = """
            .isa v2
            MOV R10, 0x100
            MOV R11, 0
            LDG.U64 R4, [R10]
            LDG.U64 R6, [R10+8]
            IADD64 R8, R4, R6
            ISUB64 R12, R4, R6
            MOV R20, 0x200
            MOV R21, 0
            STG.U64 [R20], R4
            STG.U64 [R20+8], R8
            STG.U64 [R20+16], R12
            EXIT
        """
        memory = bytearray(0x400)
        memory[0x100:0x108] = (0x0123456789ABCDEF).to_bytes(8, "little")
        memory[0x108:0x110] = (0xFEDCBA9876543210).to_bytes(8, "little")
        _, memory, result = run_source(source, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(u64(memory, 0x200), 0x0123456789ABCDEF)
        self.assertEqual(u64(memory, 0x208),
                         (0x0123456789ABCDEF + 0xFEDCBA9876543210) & MASK64)
        self.assertEqual(u64(memory, 0x210),
                         (0x0123456789ABCDEF - 0xFEDCBA9876543210) & MASK64)
        # Low word at the lower byte address.
        self.assertEqual(u64(memory, 0x200) & 0xFFFFFFFF, 0x89ABCDEF)
        self.assertEqual(u64(memory, 0x200) >> 32, 0x01234567)

    def test_dynamic_index_predication_and_divergence(self) -> None:
        source = """
            .isa v2
            .text
            S2R R1, %tid.x
            SHL R2, R1, 3
            MOV R20, 0x100
            MOV R21, 0
            LEA.64 R22, R20, R2
            LDG.U64 R4, [R22]
            IADD R4, R4, R1
            AND R3, R1, 1
            SETP.EQ.U32 P0, R3, 0
            MOV R24, 0x200
            MOV R25, 0
            LEA.64 R26, R24, R2
            BSSY join
            @P0 BRA even
            NOT64 R6, R4
            STG.U64 [R26], R6
            BRA join
        even:
            MOV64 R6, R4
            STG.U64 [R26], R6
        join:
            BSYNC
            EXIT
        """
        memory = bytearray(0x600)
        values = [(0x1111111111111111 * (i + 1)) & MASK64 for i in range(4)]
        for i, value in enumerate(values):
            memory[0x100 + 8 * i:0x108 + 8 * i] = value.to_bytes(8, "little")
        _, memory, result = run_source(source, block=4, memory=memory)
        self.assertTrue(result.ok, result.fault)
        for lane in range(4):
            value = (values[lane] + lane) & MASK64
            want = value if lane % 2 == 0 else (~value & MASK64)
            self.assertEqual(u64(memory, 0x200 + 8 * lane), want, lane)

    def test_predicated_off_misaligned_lane_does_not_fault(self) -> None:
        source = """
            S2R R1, %tid.x
            SHL R2, R1, 3
            AND R3, R1, 1
            SHL R4, R3, 2
            IADD R2, R2, R4
            MOV R10, 0x100
            MOV R11, 0
            IADD R10, R10, R2
            SETP.EQ.U32 P0, R3, 0
            MOV R20, 0x200
            MOV R21, 0
            SHL R5, R1, 3
            IADD R20, R20, R5
            @P0 LDG.U64 R6, [R10]
            @P0 STG.U64 [R20], R6
            EXIT
        """
        memory = bytearray(0x400)
        for i in range(4):
            memory[0x100 + 8 * i:0x108 + 8 * i] = (i + 0x40).to_bytes(8, "little")
        _, memory, result = run_source(source, block=4, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(u64(memory, 0x200), 0x40)
        self.assertEqual(u64(memory, 0x210), 0x42)
        self.assertEqual(u64(memory, 0x208), 0)
        self.assertEqual(u64(memory, 0x218), 0)

    def test_misaligned_load_and_store_fault_code2(self) -> None:
        for op in ("LDG.U64 R4, [R10]", "STG.U64 [R10], R4"):
            with self.subTest(op=op):
                memory = bytearray(0x400)
                _, memory, result = run_source(f"""
                    MOV R10, 0x104
                    MOV R11, 0
                    MOV R4, 0x55
                    MOV R5, 0x66
                    {op}
                    EXIT
                """, memory=memory)
                self.assertFalse(result.ok)
                self.assertEqual(result.fault.code, 2)

    def test_misaligned_store_prevalidates_all_lanes(self) -> None:
        # Lane 0's store is aligned; lane 1's store is misaligned.  The
        # instruction must fault before lane 0 writes anything.
        source = """
            S2R R1, %tid.x
            SHL R2, R1, 3
            AND R3, R1, 1
            SHL R4, R3, 2
            IADD R2, R2, R4
            MOV R10, 0x100
            MOV R11, 0
            IADD R10, R10, R2
            MOV R6, 0xAB
            MOV R7, 0xCD
            STG.U64 [R10], R6
            EXIT
        """
        memory = bytearray(0x400)
        _, memory, result = run_source(source, block=2, memory=memory)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.code, 2)
        self.assertEqual(memory[0x100:0x120], bytes(0x20))

    def test_bad_pair_encodings_fault_code1(self) -> None:
        I = isa.Instruction
        cases = [
            ("odd base", I(cls=isa.CLS_MEM, op=0, rd=4, ra=11,
                           typ=isa.TYP_U64)),
            ("odd dest", I(cls=isa.CLS_MEM, op=0, rd=5, ra=10,
                           typ=isa.TYP_U64)),
            ("uniform dest", I(cls=isa.CLS_MEM, op=0, rd_uni=True, rd=4,
                               ra=10, typ=isa.TYP_U64)),
            ("odd source", I(cls=isa.CLS_MEM, op=1, ra=10, rb=5,
                             typ=isa.TYP_U64)),
            ("uniform source range", I(cls=isa.CLS_MEM, op=1, ra=10,
                                       rb_uni=True, rb=16, typ=isa.TYP_U64)),
            ("uniform base range", I(cls=isa.CLS_MEM, op=0, rd=4, ra_uni=True,
                                     ra=16, typ=isa.TYP_U64)),
            ("odd shared dest", I(cls=isa.CLS_MEM, op=4, rd=5, ra=0,
                                  typ=isa.TYP_U64)),
        ]
        exit_word = isa.encode(I(cls=isa.CLS_CTRL, op=3))
        for label, inst in cases:
            with self.subTest(label=label):
                result = emu.run([isa.encode(inst), exit_word],
                                 block=(1, 1, 1),
                                 memory=bytearray(0x1000), max_steps=4)
                self.assertFalse(result.ok, label)
                self.assertEqual(result.fault.code, 1, label)

    def test_16_byte_atomic_faults_loudly(self) -> None:
        info = isa.lookup_mnemonic("ATOM.ADD")
        inst = isa.Instruction(cls=isa.CLS_MEM, op=info.op, rd=4, ra=10,
                               rb=6, rc=8, typ=isa.TYP_128, imm18=0)
        exit_word = isa.encode(isa.Instruction(cls=isa.CLS_CTRL, op=3))
        result = emu.run([isa.encode(inst), exit_word], block=(1, 1, 1),
                         memory=bytearray(0x1000), max_steps=4)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.code, 1)

    def test_shared_64bit_alignment_and_pair(self) -> None:
        source = """
            MOV R4, 0
            MOV R6, 0x11
            MOV R7, 0x22
            STS.64 [R4], R6
            LDS.64 R8, [R4]
            MOV R10, 0x100
            MOV R11, 0
            STG.U64 [R10], R8
            EXIT
        """
        _, memory, result = run_source(source)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(u64(memory, 0x100), 0x0000002200000011)
        _, _, bad = run_source("""
            MOV R4, 4
            LDS.64 R8, [R4]
            EXIT
        """)
        self.assertFalse(bad.ok)
        self.assertEqual(bad.fault.code, 2)

    def test_shared_64bit_dynamic_index_and_divergence(self) -> None:
        source = """
            .isa v2
            S2R R1, %tid.x
            SHL R2, R1, 3
            MOV R4, 0
            MOV R6, 0x1234
            MOV R7, 0xFEDC
            AND R3, R1, 1
            SETP.EQ.U32 P0, R3, 0
            BSSY join
            @P0 BRA even
            NOT64 R8, R6
            MOV R10, R2
            STS.64 [R10], R8
            BRA join
        even:
            MOV R10, R2
            STS.64 [R10], R6
        join:
            BSYNC
            BAR.SYNC
            SHL R11, R1, 3
            MOV R12, 16
            IADD R11, R11, R12
            STS.64 [R11], R6
            XOR R11, R11, 16
            LDS.64 R8, [R11]
            MOV R20, 0x200
            MOV R21, 0
            IADD R22, R20, R2
            STG.U64 [R22], R8
            EXIT
        """
        # Two lanes keep the shared offsets small; lane 0 reads sh[0] (+v) and
        # lane 1 XORs 8 with 16 back to sh[1] (-v).
        memory = bytearray(0x400)
        _, memory, result = run_source(source, block=2, memory=memory)
        self.assertTrue(result.ok, result.fault)
        expected0 = 0x0000FEDC00001234
        expected1 = (~expected0) & MASK64
        self.assertEqual(u64(memory, 0x200), expected0)
        self.assertEqual(u64(memory, 0x208), expected1)


class TestAtomic64(unittest.TestCase):
    def test_global_add_little_endian_contention(self) -> None:
        source = """
            .isa v2
            S2R R1, %tid.x
            SHL R2, R1, 3
            MOV R10, 0x1000
            MOV R11, 0
            MOV R6, 1
            MOV R7, 0
            ATOM.ADD.U64 R4, [R10], R6
            MOV R20, 0x2000
            MOV R21, 0
            LEA.64 R22, R20, R2
            STG.U64 [R22], R4
            EXIT
        """
        memory = bytearray(0x4000)
        init = 0x0000000100000002
        memory[0x1000:0x1008] = init.to_bytes(8, "little")
        _, memory, result = run_source(source, block=32, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(u64(memory, 0x1000), init + 32)
        old = sorted(u64(memory, 0x2000 + 8 * lane) for lane in range(32))
        self.assertEqual(old, [init + lane for lane in range(32)])

    def test_cas_exch_red_and_pair_roundtrip(self) -> None:
        source = """
            .isa v2
            MOV R10, 0x1000
            MOV R11, 0
            MOV R12, 0x2000
            MOV R13, 0
            MOV R6, 0x3333
            MOV R7, 0x4444
            MOV R8, 0x2222
            MOV R9, 0x1111
            ATOM.CAS.U64 R4, [R10], R6, R8
            STG.U64 [R12], R4
            ATOM.EXCH.U64 R4, [R10], R6
            STG.U64 [R12+8], R4
            MOV R6, 1
            MOV R7, 0
            RED.ADD.U64 [R10], R6
            LDG.U64 R4, [R10]
            STG.U64 [R12+16], R4
            RED.EXCH.U64 [R10], R8
            LDG.U64 R4, [R10]
            STG.U64 [R12+24], R4
            EXIT
        """
        memory = bytearray(0x3000)
        init = 0x0000111100002222
        memory[0x1000:0x1008] = init.to_bytes(8, "little")
        _, memory, result = run_source(source, block=1, memory=memory)
        self.assertTrue(result.ok, result.fault)
        opnd = 0x0000444400003333
        self.assertEqual(u64(memory, 0x2000), init)
        self.assertEqual(u64(memory, 0x2008), opnd)
        self.assertEqual(u64(memory, 0x2010), opnd + 1)
        self.assertEqual(u64(memory, 0x2018), 0x0000111100002222)
        self.assertEqual(u64(memory, 0x1000), 0x0000111100002222)

    def test_all_global_selectors_signed_and_unsigned(self) -> None:
        # Atomics encode their selector in imm18 (no byte offset), so walk the
        # base pair with IADD between operations and load operands from a
        # second memory region into aligned pairs.
        source = """
            .isa v2
            MOV R20, 0x3000
            MOV R21, 0
            MOV R12, 0x2000
            MOV R13, 0
            MOV R10, 0x1000
            MOV R11, 0
            LDG.U64 R6, [R20+0]
            ATOM.AND.U64 R4, [R10], R6
            IADD R10, R10, 8
            LDG.U64 R6, [R20+8]
            ATOM.OR.U64 R4, [R10], R6
            IADD R10, R10, 8
            LDG.U64 R6, [R20+16]
            ATOM.XOR.U64 R4, [R10], R6
            IADD R10, R10, 8
            LDG.U64 R6, [R20+24]
            ATOM.MIN.U64 R4, [R10], R6
            IADD R10, R10, 8
            LDG.U64 R6, [R20+32]
            ATOM.MAX.U64 R4, [R10], R6
            IADD R10, R10, 8
            LDG.U64 R6, [R20+40]
            ATOM.MIN.S64 R4, [R10], R6
            STG.U64 [R12+0], R4
            IADD R10, R10, 8
            LDG.U64 R6, [R20+48]
            ATOM.MAX.S64 R4, [R10], R6
            STG.U64 [R12+8], R4
            IADD R10, R10, 8
            LDG.U64 R6, [R20+56]
            RED.MIN.U64 [R10], R6
            IADD R10, R10, 8
            LDG.U64 R6, [R20+64]
            RED.MAX.U64 [R10], R6
            IADD R10, R10, 8
            LDG.U64 R6, [R20+72]
            RED.AND.U64 [R10], R6
            IADD R10, R10, 8
            LDG.U64 R6, [R20+80]
            RED.OR.U64 [R10], R6
            IADD R10, R10, 8
            LDG.U64 R6, [R20+88]
            RED.XOR.U64 [R10], R6
            IADD R10, R10, 8
            LDG.U64 R6, [R20+96]
            LDG.U64 R8, [R20+104]
            RED.CAS.U64 [R10], R6, R8
            IADD R10, R10, 8
            LDG.U64 R6, [R20+112]
            LDG.U64 R8, [R20+120]
            RED.CAS.U64 [R10], R6, R8
            EXIT
        """
        memory = bytearray(0x4000)
        words = [
            0x00000000FFFF00FF,  # AND init
            0x0011000000002200,  # OR init
            0xAAAABBBBCCCCDDDD,  # XOR init
            5,                   # MIN.U64 init
            (1 << 64) - 2,       # MAX.U64 init (-2 unsigned)
            (1 << 64) - 2,       # MIN.S64 init
            (1 << 64) - 2,       # MAX.S64 init
            0x1122334455667788,  # RED.MIN init
            0x0000000100000002,  # RED.MAX init
            0xF0F0F0F00F0F0F0F,  # RED.AND init
            0x0000000000000010,  # RED.OR init
            0x00FF00FF00FF00FF,  # RED.XOR init
            0x0000000200000001,  # RED.CAS success init (compare matches)
            0x0000000200000001,  # RED.CAS failure init (compare mismatches)
        ]
        operands = [
            0x000000000F0F0F0F,  # AND op
            0x0000330044000000,  # OR op
            0xFFFF00000F0FF0F0,  # XOR op
            3,                   # MIN.U64 op
            5,                   # MAX.U64 op
            5,                   # MIN.S64 op
            5,                   # MAX.S64 op
            0x0000000100000000,  # RED.MIN op
            0x0000FFFF00000003,  # RED.MAX op
            0x0F0F0F0F0F0F0F0F,  # RED.AND op
            0x0000000000000001,  # RED.OR op
            0x0000000000000001,  # RED.XOR op
            0x00000000ABCDEF00,  # RED.CAS success op
            0x0000000200000001,  # success compare (matches init)
            0x0000000000000000,  # RED.CAS failure op
            5,                   # failure compare (mismatch)
        ]
        for i, v in enumerate(words):
            memory[0x1000 + 8 * i:0x1008 + 8 * i] = v.to_bytes(8, "little")
        for i, v in enumerate(operands):
            memory[0x3000 + 8 * i:0x3008 + 8 * i] = v.to_bytes(8, "little")
        _, memory, result = run_source(source, block=1, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(u64(memory, 0x1000), 0x000000000F0F000F)
        self.assertEqual(u64(memory, 0x1008), 0x0011330044002200)
        self.assertEqual(u64(memory, 0x1010), 0x5555BBBBC3C32D2D)
        self.assertEqual(u64(memory, 0x1018), 3)
        self.assertEqual(u64(memory, 0x1020), (1 << 64) - 2)
        self.assertEqual(u64(memory, 0x1028), (1 << 64) - 2)
        self.assertEqual(u64(memory, 0x1030), 5)
        self.assertEqual(u64(memory, 0x2000), (1 << 64) - 2)
        self.assertEqual(u64(memory, 0x2008), (1 << 64) - 2)
        self.assertEqual(u64(memory, 0x1038), 0x0000000100000000)
        self.assertEqual(u64(memory, 0x1040), 0x0000FFFF00000003)
        self.assertEqual(u64(memory, 0x1048), 0x000000000F0F0F0F)
        self.assertEqual(u64(memory, 0x1050), 0x0000000000000011)
        self.assertEqual(u64(memory, 0x1058), 0x00FF00FF00FF00FE)
        self.assertEqual(u64(memory, 0x1060), 0x00000000ABCDEF00)
        self.assertEqual(u64(memory, 0x1068), 0x0000000200000001)

    def test_shared_64bit_atomics_all_selectors_and_contention(self) -> None:
        source = """
            .isa v2
            .text
            .kernel shared64_atomics
            S2R R1, %tid.x
            SETP.EQ.U32 P0, R1, 0
            MOV R2, 0x0
            MOV R20, 0x3000
            MOV R21, 0
            ; Initial shared words at +0x08..+0x40 (lane 0 only).
            LDG.U64 R6, [R20+0]
            @P0 STS.64 [R2+0x08], R6
            LDG.U64 R6, [R20+8]
            @P0 STS.64 [R2+0x10], R6
            LDG.U64 R6, [R20+16]
            @P0 STS.64 [R2+0x18], R6
            LDG.U64 R6, [R20+24]
            @P0 STS.64 [R2+0x20], R6
            LDG.U64 R6, [R20+32]
            @P0 STS.64 [R2+0x28], R6
            LDG.U64 R6, [R20+40]
            @P0 STS.64 [R2+0x30], R6
            LDG.U64 R6, [R20+48]
            @P0 STS.64 [R2+0x38], R6
            LDG.U64 R6, [R20+56]
            @P0 STS.64 [R2+0x40], R6
            BAR.SYNC
            MOV R3, 0x08
            LDG.U64 R6, [R20+64]
            @P0 ATOMS.ADD.U64 R4, [R3], R6
            MOV R8, 0x10
            LDG.U64 R6, [R20+72]
            @P0 ATOMS.MIN.S64 R4, [R8], R6
            MOV R9, 0x18
            LDG.U64 R6, [R20+80]
            @P0 ATOMS.MAX.S64 R4, [R9], R6
            MOV R10, 0x20
            LDG.U64 R6, [R20+88]
            @P0 ATOMS.AND.U64 R4, [R10], R6
            MOV R11, 0x28
            LDG.U64 R6, [R20+96]
            @P0 ATOMS.OR.U64 R4, [R11], R6
            MOV R12, 0x30
            LDG.U64 R6, [R20+104]
            @P0 ATOMS.XOR.U64 R4, [R12], R6
            MOV R13, 0x38
            LDG.U64 R6, [R20+112]
            LDG.U64 R8, [R20+120]
            @P0 ATOMS.CAS.U64 R4, [R13], R6, R8
            MOV R14, 0x40
            LDG.U64 R6, [R20+128]
            LDG.U64 R8, [R20+136]
            @P0 ATOMS.CAS.U64 R4, [R14], R6, R8
            ; 32-lane contention on shared word +0x80.
            SHL R15, R1, 3
            MOV R16, 0x80
            MOV R6, 1
            MOV R7, 0
            ATOMS.ADD.U64 R4, [R16], R6
            MOV R22, 0x2000
            MOV R23, 0
            LEA.64 R24, R22, R15
            STG.U64 [R24], R4
            BAR.SYNC
            ; Read back the modified shared words via LDS.64.
            MOV R2, 0x0
            MOV R22, 0x2100
            MOV R23, 0
            LDS.64 R4, [R2+0x08]
            STG.U64 [R22+0], R4
            LDS.64 R4, [R2+0x10]
            STG.U64 [R22+8], R4
            LDS.64 R4, [R2+0x18]
            STG.U64 [R22+16], R4
            LDS.64 R4, [R2+0x20]
            STG.U64 [R22+24], R4
            LDS.64 R4, [R2+0x28]
            STG.U64 [R22+32], R4
            LDS.64 R4, [R2+0x30]
            STG.U64 [R22+40], R4
            LDS.64 R4, [R2+0x38]
            STG.U64 [R22+48], R4
            LDS.64 R4, [R2+0x40]
            STG.U64 [R22+56], R4
            LDS.64 R4, [R2+0x80]
            STG.U64 [R22+64], R4
            EXIT
        """
        memory = bytearray(0x4000)
        init = [
            10,                                  # +0x08 ADD init
            (1 << 64) - 2,                       # +0x10 MIN.S64 init
            (1 << 64) - 2,                       # +0x18 MAX.S64 init
            0x00000000FFFF00FF,                  # +0x20 AND init
            0x0000000000001000,                  # +0x28 OR init
            0x00000000000000FF,                  # +0x30 XOR init
            0x0000000200000001,                  # +0x38 CAS success init
            0x0000000200000001,                  # +0x40 CAS fail init
        ]
        operands = [
            1,                                   # ADD op
            5,                                   # MIN.S64 op
            5,                                   # MAX.S64 op
            0x000000000F0F0F0F,                  # AND op
            0x0000000000000001,                  # OR op
            0x0000000000000001,                  # XOR op
            0x00000000ABCDEF00,                  # CAS success op
            0x0000000200000001,                  # success compare (matches init)
            0x0000000000000000,                  # CAS fail op
            0x0000000000000005,                  # failure compare (mismatch)
        ]
        for i, v in enumerate(init):
            memory[0x3000 + 8 * i:0x3008 + 8 * i] = v.to_bytes(8, "little")
        for i, v in enumerate(operands):
            memory[0x3040 + 8 * i:0x3048 + 8 * i] = v.to_bytes(8, "little")
        _, memory, result = run_source(source, block=32, memory=memory)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(u64(memory, 0x2100), 11)
        self.assertEqual(u64(memory, 0x2108), (1 << 64) - 2)
        self.assertEqual(u64(memory, 0x2110), 5)
        self.assertEqual(u64(memory, 0x2118), 0x000000000F0F000F)
        self.assertEqual(u64(memory, 0x2120), 0x0000000000001001)
        self.assertEqual(u64(memory, 0x2128), 0x00000000000000FE)
        self.assertEqual(u64(memory, 0x2130), 0x00000000ABCDEF00)
        self.assertEqual(u64(memory, 0x2138), 0x0000000200000001)
        self.assertEqual(u64(memory, 0x2140), 32)
        old = sorted(u64(memory, 0x2000 + 8 * lane) for lane in range(32))
        self.assertEqual(old, list(range(32)))

    def test_unsupported_types_pairs_and_alignment_fault(self) -> None:
        I = isa.Instruction
        # alignment fault code 2: atomic at +4, and no partial write
        mem = bytearray(0x2000)
        mem[0x1000:0x1008] = (0x55).to_bytes(8, "little")
        source = """
            .isa v2
            MOV R10, 0x1004
            MOV R11, 0
            MOV R6, 1
            MOV R7, 0
            ATOM.ADD.U64 R4, [R10], R6
            EXIT
        """
        _, mem, result = run_source(source, block=1, memory=mem)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.code, 2)
        self.assertEqual(u64(mem, 0x1000), 0x55)
        # misaligned shared 64-bit atomic faults code 2
        _, _, shared_bad = run_source("""
            .isa v2
            MOV R2, 4
            MOV R6, 1
            MOV R7, 0
            ATOMS.ADD.U64 R4, [R2], R6
            EXIT
        """)
        self.assertFalse(shared_bad.ok)
        self.assertEqual(shared_bad.fault.code, 2)
        # malformed pairs, 16-byte width, and reserved sat modifier => code 1
        cases = [
            ("odd dest",
             I(cls=isa.CLS_MEM, op=11, rd=5, ra=10, rb=6, rc=8,
               imm18=0, typ=isa.TYP_U64)),
            ("odd shared dest",
             I(cls=isa.CLS_MEM, op=12, rd=5, ra=2, rb=6, rc=8,
               imm18=0, typ=isa.TYP_U64)),
            ("odd operand",
             I(cls=isa.CLS_MEM, op=11, rd=4, ra=10, rb=7, rc=8,
               imm18=0, typ=isa.TYP_U64)),
            ("bad compare",
             I(cls=isa.CLS_MEM, op=11, rd=4, ra=10, rb=6, rc=9,
               imm18=7, typ=isa.TYP_U64)),
            ("bad width",
             I(cls=isa.CLS_MEM, op=11, rd=4, ra=10, rb=6, rc=8,
               imm18=0, typ=isa.TYP_128)),
            ("shared bad width",
             I(cls=isa.CLS_MEM, op=12, rd=4, ra=2, rb=6, rc=8,
               imm18=0, typ=isa.TYP_128)),
            ("signed add modifier",
             I(cls=isa.CLS_MEM, op=11, rd=4, ra=10, rb=6, rc=8,
               imm18=0, typ=isa.TYP_U64, sat=True)),
        ]
        exit_word = isa.encode(I(cls=isa.CLS_CTRL, op=3))
        for label, inst in cases:
            with self.subTest(label=label):
                result = emu.run([isa.encode(inst), exit_word],
                                 block=(1, 1, 1),
                                 memory=bytearray(0x2000), max_steps=4)
                self.assertFalse(result.ok, label)
                self.assertEqual(result.fault.code, 1, label)

    def test_s64_suffix_encodes_signed_minmax_roundtrip(self) -> None:
        for text in ("ATOM.MIN.S64 R4, [R10], R6",
                     "ATOM.MAX.S64 R4, [R10], R6",
                     "RED.MIN.S64 [R10], R6",
                     "ATOMS.MAX.S64 R4, [R2], R6"):
            with self.subTest(text=text):
                program = assembler.assemble("    .isa v2\n    " + text +
                                             "\n    EXIT\n")
                word = program.text_words[0]
                inst = isa.decode(word)
                self.assertEqual(inst.typ, isa.TYP_U64)
                self.assertTrue(inst.sat)
                self.assertEqual(isa.disasm(word), text)
        # .S64 is defined only for atomic MIN/MAX.
        for text in ("ATOM.ADD.S64 R4, [R10], R6",
                     "RED.XOR.S64 [R10], R6"):
            with self.subTest(text=text):
                with self.assertRaises(Exception):
                    assembler.assemble("    .isa v2\n    " + text +
                                       "\n    EXIT\n")

    def test_misaligned_lane_prevalidated_before_rmw(self) -> None:
        source = """
            .isa v2
            S2R R1, %tid.x
            SHL R2, R1, 2
            MOV R10, 0x1000
            MOV R11, 0
            IADD R10, R10, R2
            MOV R6, 1
            MOV R7, 0
            ATOM.ADD.U64 R4, [R10], R6
            EXIT
        """
        memory = bytearray(0x2000)
        memory[0x1000:0x1008] = (0x77).to_bytes(8, "little")
        _, memory, result = run_source(source, block=2, memory=memory)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.code, 2)
        self.assertEqual(u64(memory, 0x1000), 0x77)


if __name__ == "__main__":
    unittest.main()
