"""Reference fragment layout and arithmetic model for AISA class-6 MMA.

The layout is the single source of truth shared by the assembler, the
reference emulator, the RTL bench and ``tests/test_mma_model.py``.  It is a
lane-linear layout: each per-lane fragment register block is the row-major
operand (or accumulator) streamed into the 32 lanes four bytes (or two FP16
values) at a time.  See ``docs/mma.md`` for the diagrams and the ABI.

INT8 (``MMA.M16N8K16``): A is 16x16 int8, B is 16x8 int8, C/D are 16x8 int32::

    A: lane l word w = A.flat[8*l + 4*w .. +3],  w in 0..1   (16x16 = 64 words)
    B: lane l word 0 = B.flat[4*l .. +3]                     (16x8  = 32 words)
    D: lane l word w = D.flat[4*l + w],          w in 0..3   (16x8  = 128 words)

where ``A.flat[r*16 + k]``, ``B.flat[k*8 + j]`` and ``D.flat[r*8 + j]``.
Equivalently, lane ``l`` holds row ``l//2`` of A, B and D; its byte column
within that row is ``8*(l%2)`` for A and ``4*(l%2)`` for B and D.

FP16 (``MMA.M16N8K16.F16``): A/B are packed two FP16 values per 32-bit word
(low half first); A uses 4 words/lane (128 words), B uses 2 (64 words).  C/D
stay 16x8 binary32, 4 words/lane.

The per-lane *blocks* reserved by the ABI are 8 registers for A, 4 for B and
4 for C/D.  For K=16 the INT8 forms consume only A[0..1] and B[0]; the FP16
form consumes A[0..3] and B[0..1].  The remaining reserved registers are
ignored by the current shapes and left for larger-K encodings.
"""

from __future__ import annotations

import math
import struct

from . import isa

__all__ = [
    "M", "N", "K", "A_BLOCK", "B_BLOCK", "D_BLOCK",
    "INT8_A_REGS", "INT8_B_REGS", "F16_A_REGS", "F16_B_REGS",
    "pack_int8_a", "unpack_int8_a", "pack_int8_b", "unpack_int8_b",
    "pack_int32_d", "unpack_int32_d",
    "pack_f16_a", "unpack_f16_a", "pack_f16_b", "unpack_f16_b",
    "int8_mma", "f16_mma", "reference_int8", "reference_f16",
]

M = 16
N = 8
K = 16

#: Per-lane register blocks reserved by the fragment ABI.
A_BLOCK = 8
B_BLOCK = 4
D_BLOCK = 4

#: Registers consumed by the K=16 shapes.
INT8_A_REGS = 2
INT8_B_REGS = 1
F16_A_REGS = 4
F16_B_REGS = 2

MASK32 = (1 << 32) - 1
MASK16 = (1 << 16) - 1


# ---------------------------------------------------------------------------
# Small arithmetic helpers
# ---------------------------------------------------------------------------


def _s8(word: int, byte: int) -> int:
    return isa.sign_extend((word >> (8 * byte)) & 0xFF, 8)


def _s32(bits: int) -> int:
    return isa.sign_extend(bits & MASK32, 32)


def _pack_bytes(values) -> int:
    word = 0
    for i, value in enumerate(values):
        word |= (int(value) & 0xFF) << (8 * i)
    return word


def _f16(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & MASK16))[0]


def _f16_bits(value: float) -> int:
    try:
        return struct.unpack("<H", struct.pack("<e", value))[0]
    except OverflowError:
        return 0x7C00 if value > 0 else 0xFC00


def _f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & MASK32))[0]


def _f32_bits(value: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        return 0x7F800000 if value > 0 else 0xFF800000


def _flatten(matrix, rows: int, cols: int, name: str) -> list[int]:
    out: list[int] = []
    if len(matrix) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(matrix)}")
    for row in matrix:
        if len(row) != cols:
            raise ValueError(f"{name} rows must have {cols} columns")
        out.extend(int(value) for value in row)
    return out


# ---------------------------------------------------------------------------
# INT8 fragments
# ---------------------------------------------------------------------------


def pack_int8_a(matrix) -> list[list[int]]:
    """Pack a 16x16 INT8 matrix into 32 lanes x 2 words."""
    flat = _flatten(matrix, M, K, "A")
    lanes: list[list[int]] = []
    for lane in range(32):
        lanes.append([
            _pack_bytes(flat[8 * lane + 4 * w:8 * lane + 4 * w + 4])
            for w in range(INT8_A_REGS)
        ])
    return lanes


def unpack_int8_a(fragment) -> list[list[int]]:
    flat = [0] * (M * K)
    for lane in range(32):
        for w in range(INT8_A_REGS):
            word = int(fragment[lane][w]) & MASK32
            for b in range(4):
                flat[8 * lane + 4 * w + b] = _s8(word, b)
    return [flat[r * K:(r + 1) * K] for r in range(M)]


def pack_int8_b(matrix) -> list[list[int]]:
    """Pack a 16x8 INT8 matrix into 32 lanes x 1 word."""
    flat = _flatten(matrix, K, N, "B")
    return [[_pack_bytes(flat[4 * lane:4 * lane + 4])]
            for lane in range(32)]


def unpack_int8_b(fragment) -> list[list[int]]:
    flat = [0] * (K * N)
    for lane in range(32):
        word = int(fragment[lane][0]) & MASK32
        for b in range(4):
            flat[4 * lane + b] = _s8(word, b)
    return [flat[k * N:(k + 1) * N] for k in range(K)]


def pack_int32_d(matrix) -> list[list[int]]:
    """Pack a 16x8 INT32 accumulator matrix into 32 lanes x 4 words."""
    flat = _flatten(matrix, M, N, "D")
    return [[int(flat[4 * lane + w]) & MASK32 for w in range(D_BLOCK)]
            for lane in range(32)]


def unpack_int32_d(fragment) -> list[list[int]]:
    flat = [0] * (M * N)
    for lane in range(32):
        for w in range(D_BLOCK):
            flat[4 * lane + w] = _s32(int(fragment[lane][w]))
    return [flat[r * N:(r + 1) * N] for r in range(M)]


# ---------------------------------------------------------------------------
# FP16 fragments
# ---------------------------------------------------------------------------


def _half_bits(matrix, rows: int, cols: int, name: str) -> list[int]:
    flat: list[int] = []
    if len(matrix) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(matrix)}")
    for row in matrix:
        if len(row) != cols:
            raise ValueError(f"{name} rows must have {cols} columns")
        for value in row:
            bits = int(value)
            if not 0 <= bits <= MASK16:
                raise ValueError(f"{name} values must be FP16 bit patterns")
            flat.append(bits)
    return flat


def pack_f16_a(matrix) -> list[list[int]]:
    """Pack a 16x16 FP16 matrix (half bit patterns) into 32 x 4 words."""
    flat = _half_bits(matrix, M, K, "A")
    lanes: list[list[int]] = []
    for lane in range(32):
        words = []
        for w in range(F16_A_REGS):
            lo = flat[8 * lane + 2 * w]
            hi = flat[8 * lane + 2 * w + 1]
            words.append((lo & 0xFFFF) | ((hi & 0xFFFF) << 16))
        lanes.append(words)
    return lanes


def unpack_f16_a(fragment) -> list[list[int]]:
    flat = [0] * (M * K)
    for lane in range(32):
        for w in range(F16_A_REGS):
            word = int(fragment[lane][w]) & MASK32
            flat[8 * lane + 2 * w] = word & 0xFFFF
            flat[8 * lane + 2 * w + 1] = (word >> 16) & 0xFFFF
    return [flat[r * K:(r + 1) * K] for r in range(M)]


def pack_f16_b(matrix) -> list[list[int]]:
    """Pack a 16x8 FP16 matrix (half bit patterns) into 32 x 2 words."""
    flat = _half_bits(matrix, K, N, "B")
    lanes: list[list[int]] = []
    for lane in range(32):
        raw = flat[4 * lane:4 * lane + 4]
        lanes.append([
            (raw[0] & 0xFFFF) | ((raw[1] & 0xFFFF) << 16),
            (raw[2] & 0xFFFF) | ((raw[3] & 0xFFFF) << 16),
        ])
    return lanes


def unpack_f16_b(fragment) -> list[list[int]]:
    flat = [0] * (K * N)
    for lane in range(32):
        for w in range(F16_B_REGS):
            word = int(fragment[lane][w]) & MASK32
            flat[4 * lane + 2 * w] = word & 0xFFFF
            flat[4 * lane + 2 * w + 1] = (word >> 16) & 0xFFFF
    return [flat[k * N:(k + 1) * N] for k in range(K)]


# ---------------------------------------------------------------------------
# Warp-level arithmetic
# ---------------------------------------------------------------------------


def int8_mma(a_fragment, b_fragment, c_fragment) -> list[list[int]]:
    """Execute one INT8 MMA.  Inputs/outputs are 32-lane register blocks."""
    d = [[0] * D_BLOCK for _ in range(32)]
    for r in range(M):
        for j in range(N):
            lane = 2 * r + j // 4
            w = j % 4
            acc = _s32(int(c_fragment[lane][w]))
            for k in range(K):
                av = _s8(int(a_fragment[2 * r + k // 8][(k % 8) // 4]), k % 4)
                bv = _s8(int(b_fragment[2 * k + j // 4][0]), j % 4)
                acc += av * bv
            # K=16 INT8 products cannot overflow INT32 for |A|,|B| <= 128;
            # two's-complement wrap keeps repeated accumulation well defined.
            d[lane][w] = acc & MASK32
    return d


def f16_mma(a_fragment, b_fragment, c_fragment) -> list[list[int]]:
    """Execute one FP16 MMA with binary32 accumulation.

    Each product is exact in binary64 (FP16 x FP16 has a 22-bit significand);
    the running sum is rounded to binary32 after every addition, matching the
    emulator's scalar FFMA convention.  This is the documented Aurora
    reference semantics, not a claim about a specific tensor-core rounding
    mode.
    """
    d = [[0] * D_BLOCK for _ in range(32)]
    for r in range(M):
        for j in range(N):
            lane = 2 * r + j // 4
            w = j % 4
            acc = _f32(int(c_fragment[lane][w]))
            for k in range(K):
                aw = int(a_fragment[2 * r + k // 8][(k % 8) // 2])
                a_bits = (aw >> (16 * (k % 2))) & 0xFFFF
                bw = int(b_fragment[2 * k + j // 4][(j % 4) // 2])
                b_bits = (bw >> (16 * (j % 2))) & 0xFFFF
                acc = _f32(_f32_bits(acc + _f16(a_bits) * _f16(b_bits)))
            d[lane][w] = _f32_bits(acc)
    return d


def reference_int8(a_matrix, b_matrix, c_matrix=None) -> list[list[int]]:
    """Matrix-level golden model: ``C + A @ B`` with 32-bit wrap."""
    A = _flatten(a_matrix, M, K, "A")
    B = _flatten(b_matrix, K, N, "B")
    if c_matrix is None:
        C = [0] * (M * N)
    else:
        C = [int(value) for value in _flatten(c_matrix, M, N, "C")]
    out = [0] * (M * N)
    for r in range(M):
        for j in range(N):
            acc = C[r * N + j]
            for k in range(K):
                acc += A[r * K + k] * B[k * N + j]
            out[r * N + j] = _s32(acc & MASK32)
    return [out[r * N:(r + 1) * N] for r in range(M)]


def reference_f16(a_matrix, b_matrix, c_matrix=None) -> list[list[int]]:
    """Matrix-level FP16 golden model (binary32 accumulator, K order)."""
    A = _half_bits(a_matrix, M, K, "A")
    B = _half_bits(b_matrix, K, N, "B")
    if c_matrix is None:
        C = [0] * (M * N)
    else:
        C = [int(value) for value in _flatten(c_matrix, M, N, "C")]
    out = [0] * (M * N)
    for r in range(M):
        for j in range(N):
            acc = _f32(C[r * N + j])
            for k in range(K):
                acc = _f32(_f32_bits(
                    acc + _f16(A[r * K + k]) * _f16(B[k * N + j])))
            out[r * N + j] = _f32_bits(acc)
    return [out[r * N:(r + 1) * N] for r in range(M)]
