"""Tests for the Aurora warp-level MMA path (AISA class 6).

Three layers are checked:

* the fragment layout and arithmetic model in ``aurora_asm.mma`` (directed and
  random cases against matrix-level Python references);
* the assembler + reference emulator end to end, both through the tiled
  ``tests/programs/gemm_mma.s`` kernel and through small single-MMA programs;
* the standalone RTL ``MMAUnit`` through the Verilator bench in
  ``sim/mma_main.cpp`` when ``build/mma_sim`` has been built (see docs/mma.md
  section 8; the test skips cleanly when the binary is absent).

Run from the repository root::

    PYTHONPATH=sw python3 -m unittest tests.test_mma_model
"""

from __future__ import annotations

import math
import os
import random
import struct
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SW = ROOT / "sw"
PROGRAMS = Path(__file__).resolve().parent / "programs"
sys.path.insert(0, str(SW))

from aurora_asm import assembler, emu, isa, mma  # noqa: E402

M32 = (1 << 32) - 1
MEM_SIZE = 0x8000
GUARDS = {
    "GUARD0": 0xDEADBEEF,
    "GUARD1": 0xCAFEBABE,
    "GUARD2": 0x5EED1234,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _u32(memory: bytearray, addr: int) -> int:
    return int.from_bytes(memory[addr:addr + 4], "little")


def _s32(value: int) -> int:
    value &= M32
    return value - (1 << 32) if value & 0x80000000 else value


def _i8(memory: bytearray, addr: int) -> int:
    value = memory[addr]
    return value - 256 if value & 0x80 else value


def _mat_i8(memory: bytearray, addr: int, rows: int, cols: int):
    return [[_i8(memory, addr + r * cols + c) for c in range(cols)]
            for r in range(rows)]


def _mat_i32(memory: bytearray, addr: int, rows: int, cols: int):
    return [[_s32(_u32(memory, addr + 4 * (r * cols + c)))
             for c in range(cols)] for r in range(rows)]


def _mat_f16_bits(memory: bytearray, addr: int, rows: int, cols: int):
    return [[int.from_bytes(memory[addr + 2 * (r * cols + c):
                                   addr + 2 * (r * cols + c) + 2], "little")
             for c in range(cols)] for r in range(rows)]


#: BF16 elements are the same 16-bit little-endian stream as FP16 elements.
_mat_bf16_bits = _mat_f16_bits


def _patch_i8(memory: bytearray, addr: int, matrix) -> None:
    flat = [int(v) for row in matrix for v in row]
    for i, value in enumerate(flat):
        memory[addr + i] = value & 0xFF


def _patch_words(memory: bytearray, addr: int, words) -> None:
    for i, value in enumerate(words):
        memory[addr + 4 * i:addr + 4 * i + 4] = (int(value) & M32).to_bytes(4, "little")


def _frag_words(fragment) -> list[int]:
    return [int(word) & M32 for lane in fragment for word in lane]


def _f16_bits(value: float) -> int:
    return struct.unpack("<H", struct.pack("<e", value))[0]


def _bf16_bits(value: float) -> int:
    """Truncate a binary32 value to its bfloat16 high half (a valid pattern)."""
    return struct.unpack("<I", struct.pack("<f", value))[0] >> 16


def _random_i8_matrix(rng: random.Random, rows: int, cols: int,
                      low: int = -128, high: int = 128):
    return [[rng.randrange(low, high) for _ in range(cols)] for _ in range(rows)]


def _random_f16_matrix(rng: random.Random, rows: int, cols: int):
    return [[_f16_bits(rng.uniform(-8.0, 8.0)) for _ in range(cols)]
            for _ in range(rows)]


def _random_bf16_matrix(rng: random.Random, rows: int, cols: int):
    return [[_bf16_bits(rng.uniform(-8.0, 8.0)) for _ in range(cols)]
            for _ in range(rows)]


def _random_f32_matrix(rng: random.Random, rows: int, cols: int):
    return [[struct.unpack("<I", struct.pack("<f", rng.uniform(-16.0, 16.0)))[0]
             for _ in range(cols)] for _ in range(rows)]


def _load_gemm():
    return assembler.assemble_file(PROGRAMS / "gemm_mma.s")


def _run(program, *, block=(32, 1, 1), memory=None, **kwargs):
    if memory is None:
        memory = bytearray(MEM_SIZE)
    return emu.run(program, block=block, memory=memory, **kwargs)


def _assert_guards(test: unittest.TestCase, memory: bytearray, program) -> None:
    for label, expected in GUARDS.items():
        if label in program.labels:
            test.assertEqual(_u32(memory, program.labels[label]), expected,
                             f"{label} was clobbered")


# ---------------------------------------------------------------------------
# Inline single-MMA programs (emulator-level fragment tests)
# ---------------------------------------------------------------------------

_INT8_SOURCE = """
    .text
    .kernel mma_one_int8
    S2R R1, %laneid
    SHL R2, R1, 3           ; A byte offset = 8*lane
    SHL R3, R1, 2           ; B byte offset = 4*lane
    SHL R10, R1, 4          ; C/D byte offset = 16*lane
    MOV R6, A
    MOV R7, 0
    IADD R6, R6, R2
    LDG R4, [R6+0]
    LDG R5, [R6+4]
    MOV R6, B
    MOV R7, 0
    IADD R6, R6, R3
    LDG R12, [R6+0]
    MOV R6, C
    MOV R7, 0
    IADD R6, R6, R10
    LDG R20, [R6+0]
    LDG R21, [R6+4]
    LDG R22, [R6+8]
    LDG R23, [R6+12]
    MMA.M16N8K16 R20, R4, R12, R20
    MOV R6, D
    MOV R7, 0
    IADD R6, R6, R10
    STG [R6+0], R20
    STG [R6+4], R21
    STG [R6+8], R22
    STG [R6+12], R23
    EXIT
    .data
    .org 0x1000
A:
    .word 0
    .org 0x1100
B:
    .word 0
    .org 0x1200
C:
    .word 0
    .org 0x1400
D:
    .word 0
"""

_F16_SOURCE = """
    .text
    .kernel mma_one_f16
    S2R R1, %laneid
    SHL R2, R1, 4           ; A byte offset = 16*lane (4 words)
    SHL R3, R1, 3           ; B byte offset = 8*lane (2 words)
    SHL R10, R1, 4          ; C/D byte offset = 16*lane
    MOV R8, A
    MOV R9, 0
    IADD R8, R8, R2
    LDG R4, [R8+0]
    LDG R5, [R8+4]
    LDG R6, [R8+8]
    LDG R7, [R8+12]
    MOV R8, B
    MOV R9, 0
    IADD R8, R8, R3
    LDG R12, [R8+0]
    LDG R13, [R8+4]
    MOV R8, C
    MOV R9, 0
    IADD R8, R8, R10
    LDG R20, [R8+0]
    LDG R21, [R8+4]
    LDG R22, [R8+8]
    LDG R23, [R8+12]
    MMA.M16N8K16.F16 R20, R4, R12, R20
    MOV R8, D
    MOV R9, 0
    IADD R8, R8, R10
    STG [R8+0], R20
    STG [R8+4], R21
    STG [R8+8], R22
    STG [R8+12], R23
    EXIT
    .data
    .org 0x1000
A:
    .word 0
    .org 0x1200
B:
    .word 0
    .org 0x1300
C:
    .word 0
    .org 0x1500
D:
    .word 0
"""


def _run_single_int8(a_matrix, b_matrix, c_matrix):
    program = assembler.assemble(_INT8_SOURCE)
    memory = bytearray(MEM_SIZE)
    program.write_image(memory)
    _patch_words(memory, program.labels["A"],
                 _frag_words(mma.pack_int8_a(a_matrix)))
    _patch_words(memory, program.labels["B"],
                 _frag_words(mma.pack_int8_b(b_matrix)))
    _patch_words(memory, program.labels["C"],
                 _frag_words(mma.pack_int32_d(c_matrix)))
    result = _run(program, memory=memory, load_image=False)
    return result, program, memory


def _run_single_f16(a_matrix, b_matrix, c_bits):
    program = assembler.assemble(_F16_SOURCE)
    memory = bytearray(MEM_SIZE)
    program.write_image(memory)
    _patch_words(memory, program.labels["A"],
                 _frag_words(mma.pack_f16_a(a_matrix)))
    _patch_words(memory, program.labels["B"],
                 _frag_words(mma.pack_f16_b(b_matrix)))
    _patch_words(memory, program.labels["C"],
                 _frag_words(mma.pack_int32_d(c_bits)))
    result = _run(program, memory=memory, load_image=False)
    return result, program, memory


_BF16_SOURCE = _F16_SOURCE.replace(
    "MMA.M16N8K16.F16 R20, R4, R12, R20",
    "MMA.M16N8K16.BF16 R20, R4, R12, R20").replace(
    ".kernel mma_one_f16", ".kernel mma_one_bf16")


def _run_single_bf16(a_matrix, b_matrix, c_bits):
    program = assembler.assemble(_BF16_SOURCE)
    memory = bytearray(MEM_SIZE)
    program.write_image(memory)
    _patch_words(memory, program.labels["A"],
                 _frag_words(mma.pack_bf16_a(a_matrix)))
    _patch_words(memory, program.labels["B"],
                 _frag_words(mma.pack_bf16_b(b_matrix)))
    _patch_words(memory, program.labels["C"],
                 _frag_words(mma.pack_int32_d(c_bits)))
    result = _run(program, memory=memory, load_image=False)
    return result, program, memory


# ---------------------------------------------------------------------------
# Fragment layout
# ---------------------------------------------------------------------------


class TestFragmentLayout(unittest.TestCase):
    def test_constants_are_shared(self) -> None:
        self.assertEqual((mma.M, mma.N, mma.K), (16, 8, 16))
        self.assertEqual((mma.M, mma.N, mma.K),
                         (isa.MMA_M, isa.MMA_N, isa.MMA_K))
        self.assertEqual((mma.A_BLOCK, mma.B_BLOCK, mma.D_BLOCK),
                         (isa.MMA_A_BLOCK, isa.MMA_B_BLOCK, isa.MMA_D_BLOCK))
        self.assertEqual((mma.INT8_A_REGS, mma.INT8_B_REGS),
                         (isa.MMA_INT8_A_REGS, isa.MMA_INT8_B_REGS))
        self.assertEqual((mma.F16_A_REGS, mma.F16_B_REGS),
                         (isa.MMA_F16_A_REGS, isa.MMA_F16_B_REGS))
        self.assertEqual((mma.BF16_A_REGS, mma.BF16_B_REGS),
                         (isa.MMA_BF16_A_REGS, isa.MMA_BF16_B_REGS))
        self.assertEqual(mma.BF16_A_REGS, mma.F16_A_REGS)
        self.assertEqual(mma.BF16_B_REGS, mma.F16_B_REGS)

    def test_int8_roundtrip(self) -> None:
        rng = random.Random(7)
        A = _random_i8_matrix(rng, 16, 16)
        B = _random_i8_matrix(rng, 16, 8)
        D = _random_i8_matrix(rng, 16, 8, low=-(1 << 31), high=1 << 31)
        self.assertEqual(mma.unpack_int8_a(mma.pack_int8_a(A)), A)
        self.assertEqual(mma.unpack_int8_b(mma.pack_int8_b(B)), B)
        self.assertEqual(mma.unpack_int32_d(mma.pack_int32_d(D)), D)

    def test_f16_roundtrip(self) -> None:
        rng = random.Random(8)
        A = _random_f16_matrix(rng, 16, 16)
        B = _random_f16_matrix(rng, 16, 8)
        self.assertEqual(mma.unpack_f16_a(mma.pack_f16_a(A)), A)
        self.assertEqual(mma.unpack_f16_b(mma.pack_f16_b(B)), B)

    def test_bf16_roundtrip(self) -> None:
        rng = random.Random(9)
        A = _random_bf16_matrix(rng, 16, 16)
        B = _random_bf16_matrix(rng, 16, 8)
        self.assertEqual(mma.unpack_bf16_a(mma.pack_bf16_a(A)), A)
        self.assertEqual(mma.unpack_bf16_b(mma.pack_bf16_b(B)), B)

    def test_bf16_shares_the_f16_lane_abi(self) -> None:
        # BF16 and FP16 pack the same 16-bit lane stream; only the numeric
        # interpretation of the patterns differs (docs/mma.md section 6).
        rng = random.Random(10)
        A = _random_bf16_matrix(rng, 16, 16)
        B = _random_bf16_matrix(rng, 16, 8)
        self.assertEqual(mma.pack_bf16_a(A), mma.pack_f16_a(A))
        self.assertEqual(mma.pack_bf16_b(B), mma.pack_f16_b(B))
        self.assertEqual(mma.unpack_bf16_a(mma.pack_bf16_a(A)),
                         mma.unpack_f16_a(mma.pack_f16_a(A)))

    def test_int8_directed_words(self) -> None:
        """Lock the ABI with a hand-checkable 0..255 byte stream."""
        A = [[(r * 16 + k) & 0xFF for k in range(16)] for r in range(16)]
        frag = mma.pack_int8_a(A)
        # Lane l covers row l//2 and the 8 bytes at 8*(l%2) inside that row.
        for lane in range(32):
            row = lane // 2
            base = 8 * (lane % 2)
            expect0 = 0
            expect1 = 0
            for i in range(4):
                expect0 |= ((row * 16 + base + i) & 0xFF) << (8 * i)
                expect1 |= ((row * 16 + base + 4 + i) & 0xFF) << (8 * i)
            self.assertEqual(frag[lane], [expect0, expect1])
        # Byte 3 of lane 5's first word is A[2][11].
        self.assertEqual((frag[5][0] >> 24) & 0xFF, A[2][11])

    def test_d_lane_ownership(self) -> None:
        D = [[r * 8 + j for j in range(8)] for r in range(16)]
        fragment = mma.pack_int32_d(D)
        for lane in range(32):
            row, col = lane // 2, 4 * (lane % 2)
            self.assertEqual(fragment[lane], D[row][col:col + 4])


# ---------------------------------------------------------------------------
# Arithmetic model
# ---------------------------------------------------------------------------


class TestArithmeticModel(unittest.TestCase):
    def _case_int8(self, A, B, C):
        got = mma.unpack_int32_d(
            mma.int8_mma(mma.pack_int8_a(A), mma.pack_int8_b(B),
                         mma.pack_int32_d(C)))
        self.assertEqual(got, mma.reference_int8(A, B, C))

    def test_directed_int8(self) -> None:
        zeros = [[0] * 16 for _ in range(16)]
        zeros_b = [[0] * 8 for _ in range(16)]
        zeros_c = [[0] * 8 for _ in range(16)]
        self._case_int8(zeros, zeros_b, zeros_c)

        identity = [[1 if i == j else 0 for j in range(16)] for i in range(16)]
        B = [[(k * 8 + j) % 251 - 125 for j in range(8)] for k in range(16)]
        self._case_int8(identity, B, zeros_c)

        # Only k = 7 contributes.
        A = [[0] * 16 for _ in range(16)]
        B = [[0] * 8 for _ in range(16)]
        for r in range(16):
            A[r][7] = r - 8
        B[7] = [10, -20, 30, -40, 50, -60, 70, -80]
        self._case_int8(A, B, zeros_c)

        # Non-zero accumulator and sign extremes.
        A = [[-128 if (r + k) & 1 else 127 for k in range(16)]
             for r in range(16)]
        B = [[127 if (k * 3 + j) & 1 else -128 for j in range(8)]
             for k in range(16)]
        C = [[(r - 8) * 1000 + j for j in range(8)] for r in range(16)]
        self._case_int8(A, B, C)

    def test_random_int8(self) -> None:
        rng = random.Random(1234)
        for _ in range(50):
            A = _random_i8_matrix(rng, 16, 16)
            B = _random_i8_matrix(rng, 16, 8)
            # Including a mix of accumulator values, some near INT32 limits.
            C = [[rng.choice([0, 1, -1, rng.randrange(-(1 << 31), 1 << 31)])
                  for _ in range(8)] for _ in range(16)]
            self._case_int8(A, B, C)

    def test_random_f16(self) -> None:
        rng = random.Random(99)
        for _ in range(25):
            A = _random_f16_matrix(rng, 16, 16)
            B = _random_f16_matrix(rng, 16, 8)
            C = _random_f32_matrix(rng, 16, 8)
            got = mma.f16_mma(mma.pack_f16_a(A), mma.pack_f16_b(B),
                              mma.pack_int32_d(C))
            self.assertEqual(mma.unpack_int32_d(got),
                             [list(map(lambda v: _s32(v), row))
                              for row in mma.reference_f16(A, B, C)])

    def test_random_bf16(self) -> None:
        rng = random.Random(100)
        for _ in range(25):
            A = _random_bf16_matrix(rng, 16, 16)
            B = _random_bf16_matrix(rng, 16, 8)
            C = _random_f32_matrix(rng, 16, 8)
            got = mma.bf16_mma(mma.pack_bf16_a(A), mma.pack_bf16_b(B),
                               mma.pack_int32_d(C))
            self.assertEqual(mma.unpack_int32_d(got),
                             [list(map(lambda v: _s32(v), row))
                              for row in mma.reference_bf16(A, B, C)])

    def test_directed_bf16(self) -> None:
        # Identity A selects B; bf16 values widen exactly, so D = B.
        identity = [[_bf16_bits(1.0 if i == j else 0.0) for j in range(16)]
                    for i in range(16)]
        B = [[_bf16_bits((k - 8) * 0.5) for _ in range(8)] for k in range(16)]
        zeros = [[0] * 8 for _ in range(16)]
        got = mma.unpack_int32_d(
            mma.bf16_mma(mma.pack_bf16_a(identity), mma.pack_bf16_b(B),
                         mma.pack_int32_d(zeros)))
        for r in range(16):
            for j in range(8):
                expect = struct.unpack("<I", struct.pack("<f",
                                          (r - 8) * 0.5))[0]
                self.assertEqual(got[r][j], _s32(expect))
        # 16 products of 1.0 * 0.25 accumulate to exactly 4.0.
        ones = [[_bf16_bits(1.0)] * 16 for _ in range(16)]
        quarters = [[_bf16_bits(0.25)] * 8 for _ in range(16)]
        got = mma.unpack_int32_d(
            mma.bf16_mma(mma.pack_bf16_a(ones), mma.pack_bf16_b(quarters),
                         mma.pack_int32_d(zeros)))
        expected = struct.unpack("<I", struct.pack("<f", 4.0))[0]
        self.assertEqual(got, [[_s32(expected)] * 8 for _ in range(16)])

    def test_directed_f16(self) -> None:
        # Identity A selects B; the stored result is exactly B.
        identity = [[_f16_bits(1.0 if i == j else 0.0) for j in range(16)]
                    for i in range(16)]
        B = [[_f16_bits((k - 8) * 0.5) for _ in range(8)] for k in range(16)]
        zeros = [[0] * 8 for _ in range(16)]
        got = mma.unpack_int32_d(
            mma.f16_mma(mma.pack_f16_a(identity), mma.pack_f16_b(B),
                        mma.pack_int32_d(zeros)))
        for r in range(16):
            for j in range(8):
                expect = struct.unpack("<I", struct.pack("<f",
                                          (r - 8) * 0.5))[0]
                self.assertEqual(got[r][j], _s32(expect))
        # K=16 products of 1.0 * 0.25 accumulate to exactly 4.0.
        ones = [[_f16_bits(1.0)] * 16 for _ in range(16)]
        quarters = [[_f16_bits(0.25)] * 8 for _ in range(16)]
        got = mma.unpack_int32_d(
            mma.f16_mma(mma.pack_f16_a(ones), mma.pack_f16_b(quarters),
                        mma.pack_int32_d(zeros)))
        expected = struct.unpack("<I", struct.pack("<f", 4.0))[0]
        self.assertEqual(got, [[_s32(expected)] * 8 for _ in range(16)])


# ---------------------------------------------------------------------------
# Assembler encoding/disassembly
# ---------------------------------------------------------------------------


class TestMmaEncoding(unittest.TestCase):
    def test_encode_decode_disasm(self) -> None:
        for text in ("MMA.M16N8K16 R20, R4, R12, R20",
                     "MMA.M16N8K16.F16 R24, R4, R12, R24",
                     "MMA.M16N8K16.BF16 R24, R4, R12, R24"):
            with self.subTest(text=text):
                word = assembler.assemble(text).text_words[0]
                inst = isa.decode(word)
                self.assertEqual(inst.cls, isa.CLS_MMA)
                self.assertEqual(isa.disasm(word), text)
                rebuilt = assembler.assemble(isa.disasm(word))
                self.assertEqual(rebuilt.text_words[0], word)

    def test_opcodes(self) -> None:
        int8 = isa.decode(assembler.assemble(
            "MMA.M16N8K16 R20, R4, R12, R20").text_words[0])
        f16 = isa.decode(assembler.assemble(
            "MMA.M16N8K16.F16 R20, R4, R12, R20").text_words[0])
        bf16 = isa.decode(assembler.assemble(
            "MMA.M16N8K16.BF16 R20, R4, R12, R20").text_words[0])
        self.assertEqual(int8.op_base, isa.MMA_OPS_INT8)
        self.assertEqual(f16.op_base, isa.MMA_OPS_F16)
        self.assertEqual(bf16.op_base, isa.MMA_OPS_BF16)
        self.assertEqual(f16.typ, isa.TYP_F16)
        self.assertEqual(bf16.typ, isa.TYP_BF16)
        self.assertEqual((int8.ra, int8.rb, int8.rc, int8.rd), (4, 12, 20, 20))

    def test_opinfo_metadata(self) -> None:
        info = isa.lookup_mnemonic("MMA.M16N8K16")
        self.assertIsNotNone(info)
        self.assertEqual(info.cls, isa.CLS_MMA)
        self.assertEqual([o.role for o in info.operands],
                         ["rd", "ra", "rb", "rc"])
        self.assertIsNotNone(isa.lookup_mnemonic("mma.m16n8k16.f16"))
        bf16 = isa.lookup_mnemonic("mma.m16n8k16.bf16")
        self.assertIsNotNone(bf16)
        self.assertEqual((bf16.cls, bf16.op), (isa.CLS_MMA, 2))
        self.assertEqual(bf16.default_typ, isa.TYP_BF16)

    def test_opinfo_for_decoded_word(self) -> None:
        word = assembler.assemble(
            "MMA.M16N8K16 R20, R4, R12, R20").text_words[0]
        info = isa.opinfo_for_instruction(isa.decode(word))
        self.assertEqual(info.mnemonic, "MMA.M16N8K16")


# ---------------------------------------------------------------------------
# Emulator: single MMA programs
# ---------------------------------------------------------------------------


class TestEmulatorSingleMma(unittest.TestCase):
    def test_int8_directed_and_random(self) -> None:
        rng = random.Random(4321)
        cases = []
        identity = [[1 if i == j else 0 for j in range(16)] for i in range(16)]
        zeros_b = [[0] * 8 for _ in range(16)]
        zeros_c = [[0] * 8 for _ in range(16)]
        cases.append((identity, zeros_b, zeros_c))
        for _ in range(6):
            cases.append((_random_i8_matrix(rng, 16, 16),
                          _random_i8_matrix(rng, 16, 8),
                          [[rng.randrange(-10000, 10000) for _ in range(8)]
                           for _ in range(16)]))
        for A, B, C in cases:
            result, program, memory = _run_single_int8(A, B, C)
            self.assertTrue(result.ok, result.fault)
            expected = mma.pack_int32_d(mma.reference_int8(A, B, C))
            got = [_u32(memory, program.labels["D"] + 4 * i)
                   for i in range(128)]
            self.assertEqual(got, _frag_words(expected))

    def test_f16_directed_and_random(self) -> None:
        rng = random.Random(555)
        identity = [[_f16_bits(1.0 if i == j else 0.0) for j in range(16)]
                    for i in range(16)]
        zeros_b = [[0] * 8 for _ in range(16)]
        zeros_c = [[0] * 8 for _ in range(16)]
        B = [[_f16_bits((k - 8) * 0.5) for _ in range(8)] for k in range(16)]
        cases = [(identity, B, zeros_c)]
        for _ in range(4):
            cases.append((_random_f16_matrix(rng, 16, 16),
                          _random_f16_matrix(rng, 16, 8),
                          _random_f32_matrix(rng, 16, 8)))
        for A, B, C in cases:
            result, program, memory = _run_single_f16(A, B, C)
            self.assertTrue(result.ok, result.fault)
            expected = mma.pack_int32_d(mma.reference_f16(A, B, C))
            got = [_u32(memory, program.labels["D"] + 4 * i)
                   for i in range(128)]
            self.assertEqual(got, _frag_words(expected))

    def test_bf16_directed_and_random(self) -> None:
        rng = random.Random(556)
        identity = [[_bf16_bits(1.0 if i == j else 0.0) for j in range(16)]
                    for i in range(16)]
        zeros_b = [[0] * 8 for _ in range(16)]
        zeros_c = [[0] * 8 for _ in range(16)]
        B = [[_bf16_bits((k - 8) * 0.5) for _ in range(8)] for k in range(16)]
        cases = [(identity, B, zeros_c)]
        for _ in range(4):
            cases.append((_random_bf16_matrix(rng, 16, 16),
                          _random_bf16_matrix(rng, 16, 8),
                          _random_f32_matrix(rng, 16, 8)))
        for A, B, C in cases:
            result, program, memory = _run_single_bf16(A, B, C)
            self.assertTrue(result.ok, result.fault)
            expected = mma.pack_int32_d(mma.reference_bf16(A, B, C))
            got = [_u32(memory, program.labels["D"] + 4 * i)
                   for i in range(128)]
            self.assertEqual(got, _frag_words(expected))

    def test_predicated_mma_writes_only_active_lanes(self) -> None:
        # R0 is the hardwired zero register, so SETP.NE P0, R0, R0 is false
        # for every lane: a predicated MMA must leave all D words untouched.
        source = _INT8_SOURCE.replace(
            "    MMA.M16N8K16 R20, R4, R12, R20",
            "    SETP.NE P0, R0, R0\n"
            "    @P0 MMA.M16N8K16 R20, R4, R12, R20")
        program = assembler.assemble(source)
        memory = bytearray(MEM_SIZE)
        program.write_image(memory)
        _patch_words(memory, program.labels["C"], [0] * 128)
        result = _run(program, memory=memory, load_image=False)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(memory, program.labels["D"]), 0)
        self.assertEqual([_u32(memory, program.labels["D"] + 4 * i)
                          for i in range(128)], [0] * 128)

    def test_unsupported_mma_op_faults(self) -> None:
        # Op 3 is MMA.SYNC: decoded by the class-6 table, not implemented.
        raw = isa.encode(isa.Instruction(cls=isa.CLS_MMA, op=3,
                                         rd=20, ra=4, rb=12, rc=20))
        source = f"""
            .text
            .kernel bad_mma
            .dword 0x{raw:016x}
            EXIT
        """
        program = assembler.assemble(source)
        result = _run(program)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.code, emu.FaultCode.ILLEGAL_INSTRUCTION)

    def test_register_block_out_of_range_faults(self) -> None:
        # ra=30 would need R30..R37 for the A window.
        word = assembler.assemble(
            "MMA.M16N8K16 R20, R30, R12, R20").text_words[0]
        source = f"""
            .text
            .kernel bad_regs
            .dword 0x{word:016x}
            EXIT
        """
        result = _run(assembler.assemble(source))
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.code, emu.FaultCode.ILLEGAL_INSTRUCTION)
        self.assertIn("block out of range", result.fault.message)

    def test_partial_warp_faults(self) -> None:
        program = assembler.assemble(_INT8_SOURCE)
        memory = bytearray(MEM_SIZE)
        program.write_image(memory)
        result = _run(program, block=(16, 1, 1), memory=memory,
                      load_image=False)
        self.assertFalse(result.ok)
        self.assertEqual(result.fault.code, emu.FaultCode.ILLEGAL_INSTRUCTION)
        self.assertIn("32-lane warp", result.fault.message)


# ---------------------------------------------------------------------------
# Emulator: tiled GEMM kernel
# ---------------------------------------------------------------------------


class TestGemmMmaKernel(unittest.TestCase):
    BLOCK = (32, 1, 1)

    def _check(self, memory, program, A, B) -> None:
        C = _mat_i32(memory, program.labels["C"], 16, 16)
        expected = [[sum(A[r][k] * B[k][j] for k in range(16))
                     for j in range(16)] for r in range(16)]
        self.assertEqual(C, expected)
        _assert_guards(self, memory, program)

    def test_default_image(self) -> None:
        program = _load_gemm()
        self.assertEqual(program.labels["A"], 0x1000)
        self.assertEqual(program.labels["B"], 0x1100)
        self.assertEqual(program.labels["C"], 0x2000)
        self.assertEqual(program.labels["GUARD0"], 0x1200)
        memory = bytearray(MEM_SIZE)
        result = _run(program, block=self.BLOCK, memory=memory)
        self.assertTrue(result.ok, result.fault)
        A = _mat_i8(memory, program.labels["A"], 16, 16)
        B = _mat_i8(memory, program.labels["B"], 16, 16)
        self._check(memory, program, A, B)
        C = _mat_i32(memory, program.labels["C"], 16, 16)
        # Same data as matmul_i8.s, so the documented scalar values must match.
        self.assertEqual(C[0][0], -43)
        self.assertEqual(C[0][1], 91)
        self.assertEqual(C[15][15], -16)
        self.assertEqual(sum(map(sum, C)), 452)
        # The whole kernel is far below the scalar 1236-instruction GEMM.
        self.assertLess(result.instructions, 100)

    def test_random_inputs(self) -> None:
        program = _load_gemm()
        rng = random.Random(2024)
        for case in range(8):
            A = _random_i8_matrix(rng, 16, 16)
            B = _random_i8_matrix(rng, 16, 16)
            memory = bytearray(MEM_SIZE)
            program.write_image(memory)
            _patch_i8(memory, program.labels["A"], A)
            _patch_i8(memory, program.labels["B"], B)
            result = _run(program, block=self.BLOCK, memory=memory,
                          load_image=False)
            self.assertTrue(result.ok, result.fault)
            self._check(memory, program, A, B)

    def test_sign_extremes(self) -> None:
        program = _load_gemm()
        A = [[-128 if (r + k) & 1 else 127 for k in range(16)]
             for r in range(16)]
        B = [[127 if (k * 3 + j) & 1 else -128 for j in range(16)]
             for k in range(16)]
        memory = bytearray(MEM_SIZE)
        program.write_image(memory)
        _patch_i8(memory, program.labels["A"], A)
        _patch_i8(memory, program.labels["B"], B)
        result = _run(program, block=self.BLOCK, memory=memory,
                      load_image=False)
        self.assertTrue(result.ok, result.fault)
        self._check(memory, program, A, B)


# ---------------------------------------------------------------------------
# Emulator: the BF16 gem5-gate kernel (shared with the RTL system run)
# ---------------------------------------------------------------------------


class TestGemmMmaBf16Kernel(unittest.TestCase):
    """``thirdparty/aurora-gem5/tests/programs/gemm_mma_bf16.s``."""

    BLOCK = (32, 1, 1)
    PROGRAM = ROOT / "thirdparty/aurora-gem5/tests/programs/gemm_mma_bf16.s"

    def test_default_image(self) -> None:
        program = assembler.assemble_file(self.PROGRAM)
        self.assertEqual(program.labels["A"], 0x1000)
        self.assertEqual(program.labels["B"], 0x1200)
        self.assertEqual(program.labels["C"], 0x2000)
        self.assertEqual(program.labels["GUARD0"], 0x1400)
        memory = bytearray(MEM_SIZE)
        result = _run(program, block=self.BLOCK, memory=memory)
        self.assertTrue(result.ok, result.fault)
        A = _mat_bf16_bits(memory, program.labels["A"], 16, 16)
        B = _mat_bf16_bits(memory, program.labels["B"], 16, 16)
        zero = [[0] * 8 for _ in range(16)]
        lo = mma.reference_bf16(A, [row[:8] for row in B], zero)
        hi = mma.reference_bf16(A, [row[8:] for row in B], zero)
        expected = [[lo[r][j] if j < 8 else hi[r][j - 8]
                     for j in range(16)] for r in range(16)]
        got = [[_u32(memory, program.labels["C"] + 4 * (16 * r + j))
                for j in range(16)] for r in range(16)]
        self.assertEqual(got, expected)
        # Same rational grid as gemm_mma_f16.s: identical documented values.
        f = lambda bits: struct.unpack("<f", struct.pack("<I", bits))[0]
        self.assertEqual(f(got[0][0]), -0.75)
        self.assertEqual(f(got[0][1]), -0.375)
        self.assertEqual(f(got[15][15]), -3.5)
        self.assertEqual(sum(f(v) for row in got for v in row), 5.125)
        _assert_guards(self, memory, program)
        self.assertLess(result.instructions, 100)


# ---------------------------------------------------------------------------
# Emulator: cooperative-matrix staging shape (Vulkan RefBackend layout)
# ---------------------------------------------------------------------------


class TestCoopmatStagingKernels(unittest.TestCase):
    """The 1 KiB row-major slot tiles of the VK_KHR_cooperative_matrix path."""

    BLOCK = (32, 1, 1)

    def test_int8(self) -> None:
        program = assembler.assemble_file(
            PROGRAMS / "coopmat_gemm_int8.s")
        memory = bytearray(MEM_SIZE)
        result = _run(program, block=self.BLOCK, memory=memory)
        self.assertTrue(result.ok, result.fault)
        A = _mat_i8(memory, program.labels["A"], 16, 16)
        B = _mat_i8(memory, program.labels["B"], 16, 16)
        expected = [[sum(A[r][k] * B[k][j] for k in range(16))
                     for j in range(16)] for r in range(16)]
        got = _mat_i32(memory, program.labels["C"], 16, 16)
        self.assertEqual(got, expected)
        self.assertEqual(got[0][0], -43)
        _assert_guards(self, memory, program)
        self.assertLess(result.instructions, 200)

    def test_f16(self) -> None:
        program = assembler.assemble_file(
            PROGRAMS / "coopmat_gemm_f16.s")
        memory = bytearray(MEM_SIZE)
        result = _run(program, block=self.BLOCK, memory=memory)
        self.assertTrue(result.ok, result.fault)
        A = _mat_f16_bits(memory, program.labels["A"], 16, 16)
        B = _mat_f16_bits(memory, program.labels["B"], 16, 16)
        zero = [[0] * 8 for _ in range(16)]
        lo = mma.reference_f16(A, [row[:8] for row in B], zero)
        hi = mma.reference_f16(A, [row[8:] for row in B], zero)
        expected = [[lo[r][j] if j < 8 else hi[r][j - 8]
                     for j in range(16)] for r in range(16)]
        got = [[_u32(memory, program.labels["C"] + 4 * (16 * r + j))
                for j in range(16)] for r in range(16)]
        self.assertEqual(got, expected)
        _assert_guards(self, memory, program)
        self.assertLess(result.instructions, 200)


# ---------------------------------------------------------------------------
# Standalone RTL bench (Verilator)
# ---------------------------------------------------------------------------

def _find_mma_sim() -> Path | None:
    override = os.environ.get("AURORA_MMA_SIM")
    # `AURORA_MMA_SIM=1` is the system-build opt-in consumed by
    # scripts/build_sim.sh, not a path override for the standalone bench.
    if override and override not in ("1", "true", "TRUE", "yes", "YES"):
        return Path(override)
    for rel in ("build/mma_sim", "build/mma_obj/mma_sim"):
        candidate = ROOT / rel
        if candidate.exists():
            return candidate
    return None


MMA_SIM = _find_mma_sim()


def _rtl_run(vectors) -> list[tuple[int, int, list[int]]]:
    """Run vectors through build/mma_sim; return (supported, done, d_words)."""
    lines = [str(len(vectors))]
    for op, a_frag, b_frag, c_frag in vectors:
        words = _frag_words(a_frag) + _frag_words(b_frag) + _frag_words(c_frag)
        lines.append(f"{op} " + " ".join(f"{w:08x}" for w in words))
    proc = subprocess.run([str(MMA_SIM)], input="\n".join(lines) + "\n",
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"mma_sim failed ({proc.returncode}): {proc.stderr}")
    tokens = proc.stdout.split()
    out = []
    pos = 0
    for _ in vectors:
        supported = int(tokens[pos]); done = int(tokens[pos + 1]); pos += 2
        d = [int(tokens[pos + i], 16) for i in range(128)]
        pos += 128
        out.append((supported, done, d))
    return out


@unittest.skipUnless(MMA_SIM is not None,
                     "standalone RTL MMA bench not built "
                     "(build/mma_obj/mma_sim); see docs/mma.md section 8")
class TestRtlStandalone(unittest.TestCase):
    def _pads(self, fragment, width):
        return [[int(w) for w in lane] + [0] * (width - len(lane))
                for lane in fragment]

    def test_int8_directed(self) -> None:
        identity = [[1 if i == j else 0 for j in range(16)] for i in range(16)]
        B = [[(k * 8 + j) % 251 - 125 for j in range(8)] for k in range(16)]
        C = [[0] * 8 for _ in range(16)]
        vectors = [(0,
                    self._pads(mma.pack_int8_a(identity), mma.A_BLOCK),
                    self._pads(mma.pack_int8_b(B), mma.B_BLOCK),
                    self._pads(mma.pack_int32_d(C), mma.D_BLOCK))]
        result = _rtl_run(vectors)
        self.assertEqual(result[0][:2], (1, 1))
        self.assertEqual(result[0][2], _frag_words(mma.pack_int32_d(B)))
        self.assertEqual(result[0][2],
                         _frag_words(mma.pack_int32_d(
                             mma.reference_int8(identity, B, C))))

    def test_int8_random(self) -> None:
        rng = random.Random(8080)
        vectors = []
        expected = []
        for _ in range(16):
            A = _random_i8_matrix(rng, 16, 16)
            B = _random_i8_matrix(rng, 16, 8)
            C = [[rng.randrange(-5000, 5000) for _ in range(8)]
                 for _ in range(16)]
            vectors.append((0,
                            self._pads(mma.pack_int8_a(A), mma.A_BLOCK),
                            self._pads(mma.pack_int8_b(B), mma.B_BLOCK),
                            self._pads(mma.pack_int32_d(C), mma.D_BLOCK)))
            expected.append(_frag_words(mma.pack_int32_d(
                mma.reference_int8(A, B, C))))
        result = _rtl_run(vectors)
        for i, (supported, done, d) in enumerate(result):
            self.assertEqual((supported, done), (1, 1), f"vector {i}")
            self.assertEqual(d, expected[i], f"vector {i}")

    def test_f16_directed(self) -> None:
        # A = I makes D = B exactly; every value is a half so the binary32
        # result is exact.
        identity = [[_f16_bits(1.0) if i == j else 0 for j in range(16)]
                    for i in range(16)]
        B = [[_f16_bits(((k * 8 + j) % 13 - 6) * 0.5) for j in range(8)]
             for k in range(16)]
        C = [[0] * 8 for _ in range(16)]
        vectors = [(1,
                    self._pads(mma.pack_f16_a(identity), mma.A_BLOCK),
                    self._pads(mma.pack_f16_b(B), mma.B_BLOCK),
                    self._pads(mma.pack_int32_d(C), mma.D_BLOCK))]
        result = _rtl_run(vectors)
        self.assertEqual(result[0][:2], (1, 1))
        self.assertEqual(result[0][2], _frag_words(mma.pack_int32_d(
            mma.reference_f16(identity, B, C))))

    def test_f16_random(self) -> None:
        # FP16 inputs, binary32 accumulator with a non-zero C block.  The
        # reference rounds every k-step add to binary32 (docs/mma.md §6).
        rng = random.Random(4242)
        vectors = []
        expected = []
        for _ in range(12):
            A = _random_f16_matrix(rng, 16, 16)
            B = _random_f16_matrix(rng, 16, 8)
            C = _random_f32_matrix(rng, 16, 8)
            vectors.append((1,
                            self._pads(mma.pack_f16_a(A), mma.A_BLOCK),
                            self._pads(mma.pack_f16_b(B), mma.B_BLOCK),
                            self._pads(mma.pack_int32_d(C), mma.D_BLOCK)))
            expected.append(_frag_words(mma.pack_int32_d(
                mma.reference_f16(A, B, C))))
        result = _rtl_run(vectors)
        for i, (supported, done, d) in enumerate(result):
            self.assertEqual((supported, done), (1, 1), f"vector {i}")
            self.assertEqual(d, expected[i], f"vector {i}")

    def test_f16_subnormal_and_special_inputs(self) -> None:
        # Exercise the exact half->float32 conversion: FP16 subnormals
        # (0x0001..0x03ff) and Inf propagation.  B is a constant finite
        # matrix so no dot product mixes +Inf and -Inf (which would make the
        # NaN sign host-defined; NaN results are not part of the bit-exact
        # differential contract, see docs/mma.md section 6).
        subn = [0x0001, 0x0002, 0x03FF, 0x0200, 0x0003, 0x0100, 0x0004,
                0x0005, 0x0006, 0x0007, 0x0008, 0x0009, 0x000A, 0x000B,
                0x000C, 0x000D]
        A = [[subn[(r * 16 + k) % 16] for k in range(16)] for r in range(16)]
        A[0][0] = 0x7C00        # +Inf
        A[1][0] = 0xFC00        # -Inf
        A[2][0] = 0x7C00        # +Inf
        B = [[_f16_bits(0.5) for _ in range(8)] for _ in range(16)]
        C = [[0] * 8 for _ in range(16)]
        vectors = [(1,
                    self._pads(mma.pack_f16_a(A), mma.A_BLOCK),
                    self._pads(mma.pack_f16_b(B), mma.B_BLOCK),
                    self._pads(mma.pack_int32_d(C), mma.D_BLOCK))]
        result = _rtl_run(vectors)
        self.assertEqual(result[0][:2], (1, 1))
        self.assertEqual(result[0][2], _frag_words(mma.pack_int32_d(
            mma.reference_f16(A, B, C))))

    def test_bf16_directed(self) -> None:
        # A = I makes D = B exactly; every value is a bf16 so the binary32
        # result is exact.
        identity = [[_bf16_bits(1.0) if i == j else 0 for j in range(16)]
                    for i in range(16)]
        B = [[_bf16_bits(((k * 8 + j) % 13 - 6) * 0.5) for j in range(8)]
             for k in range(16)]
        C = [[0] * 8 for _ in range(16)]
        vectors = [(2,
                    self._pads(mma.pack_bf16_a(identity), mma.A_BLOCK),
                    self._pads(mma.pack_bf16_b(B), mma.B_BLOCK),
                    self._pads(mma.pack_int32_d(C), mma.D_BLOCK))]
        result = _rtl_run(vectors)
        self.assertEqual(result[0][:2], (1, 1))
        self.assertEqual(result[0][2], _frag_words(mma.pack_int32_d(
            mma.reference_bf16(identity, B, C))))

    def test_bf16_random(self) -> None:
        # BF16 inputs, binary32 accumulator with a non-zero C block.  The
        # reference rounds every k-step add to binary32 (docs/mma.md §6).
        rng = random.Random(4243)
        vectors = []
        expected = []
        for _ in range(12):
            A = _random_bf16_matrix(rng, 16, 16)
            B = _random_bf16_matrix(rng, 16, 8)
            C = _random_f32_matrix(rng, 16, 8)
            vectors.append((2,
                            self._pads(mma.pack_bf16_a(A), mma.A_BLOCK),
                            self._pads(mma.pack_bf16_b(B), mma.B_BLOCK),
                            self._pads(mma.pack_int32_d(C), mma.D_BLOCK)))
            expected.append(_frag_words(mma.pack_int32_d(
                mma.reference_bf16(A, B, C))))
        result = _rtl_run(vectors)
        for i, (supported, done, d) in enumerate(result):
            self.assertEqual((supported, done), (1, 1), f"vector {i}")
            self.assertEqual(d, expected[i], f"vector {i}")

    def test_bf16_subnormal_inf_nan_inputs(self) -> None:
        # The bf16 -> binary32 widening is exact for subnormals (0x0001..0x007f)
        # and infinities; NaN results are canonicalised to 0x7fc00000 by the
        # RTL, which is the documented contract (docs/mma.md section 6).
        subn = [0x0001, 0x0002, 0x007F, 0x0040, 0x0003, 0x0020, 0x0004,
                0x0005, 0x0006, 0x0007, 0x0008, 0x0009, 0x000A, 0x000B,
                0x000C, 0x000D]
        A = [[subn[(r * 16 + k) % 16] for k in range(16)] for r in range(16)]
        A[0][0] = 0x7FC0        # qNaN
        A[1][0] = 0xFFC0        # negative qNaN
        A[2][0] = 0x7F80        # +Inf
        A[3][0] = 0xFF80        # -Inf
        B = [[_bf16_bits(0.5) for _ in range(8)] for _ in range(16)]
        C = [[0] * 8 for _ in range(16)]
        vectors = [(2,
                    self._pads(mma.pack_bf16_a(A), mma.A_BLOCK),
                    self._pads(mma.pack_bf16_b(B), mma.B_BLOCK),
                    self._pads(mma.pack_int32_d(C), mma.D_BLOCK))]
        # A second vector puts the specials in B: subnormal B products and an
        # infinite column (A = 1.0 so no NaN can arise).
        B2 = [[subn[(k * 8 + j) % 16] for j in range(8)] for k in range(16)]
        B2[15][0] = 0x7F80
        A2 = [[_bf16_bits(1.0) for _ in range(16)] for _ in range(16)]
        vectors.append((2,
                        self._pads(mma.pack_bf16_a(A2), mma.A_BLOCK),
                        self._pads(mma.pack_bf16_b(B2), mma.B_BLOCK),
                        self._pads(mma.pack_int32_d(C), mma.D_BLOCK)))
        result = _rtl_run(vectors)
        self.assertEqual(result[0][:2], (1, 1))
        self.assertEqual(result[1][:2], (1, 1))

        # Rows 0 and 1 contain a NaN product: canonical quiet NaN for every
        # column, whatever the source NaN payload or sign was.
        for row in (0, 1):
            for j in range(8):
                lane = 2 * row + j // 4
                self.assertEqual(result[0][2][4 * lane + j % 4], 0x7FC00000,
                                 f"NaN row {row} column {j}")
        # Rows 2..15 are finite/Inf and must match the reference bit for bit.
        full = result[0][2]
        expected = _frag_words(mma.pack_int32_d(mma.reference_bf16(A, B, C)))
        for r in range(2, 16):
            for j in range(8):
                lane = 2 * r + j // 4
                idx = 4 * lane + j % 4
                self.assertEqual(full[idx], expected[idx],
                                 f"row {r} column {j}")
        # The B-side vector (subnormals and +Inf) is fully bit-exact.
        self.assertEqual(result[1][2],
                         _frag_words(mma.pack_int32_d(
                             mma.reference_bf16(A2, B2, C))))

    def test_bf16_random_subnormal_operands_and_products(self) -> None:
        # Tiny normal and subnormal bfloat16 operands: products and partial
        # sums land in the binary32 subnormal range, exercising FP32Mul's
        # normalization and FP32Add's subnormal path.
        rng = random.Random(4244)

        def small():
            if rng.random() < 0.3:
                return rng.randrange(0x0001, 0x0080)          # bf16 subnormal
            sign = rng.randrange(0, 2) << 15
            return sign | (rng.randrange(1, 13) << 7) | rng.randrange(0, 128)

        vectors = []
        expected = []
        for _ in range(12):
            A = [[small() for _ in range(16)] for _ in range(16)]
            B = [[small() for _ in range(8)] for _ in range(16)]
            C = [[0] * 8 for _ in range(16)]
            vectors.append((2,
                            self._pads(mma.pack_bf16_a(A), mma.A_BLOCK),
                            self._pads(mma.pack_bf16_b(B), mma.B_BLOCK),
                            self._pads(mma.pack_int32_d(C), mma.D_BLOCK)))
            expected.append(_frag_words(mma.pack_int32_d(
                mma.reference_bf16(A, B, C))))
        result = _rtl_run(vectors)
        for i, (supported, done, d) in enumerate(result):
            self.assertEqual((supported, done), (1, 1), f"vector {i}")
            self.assertEqual(d, expected[i], f"vector {i}")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
