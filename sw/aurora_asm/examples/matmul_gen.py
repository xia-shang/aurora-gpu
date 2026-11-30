"""Emit ``.s`` data sections or flat device images for the matmul kernels.

The AI/compute kernels in ``tests/programs`` are deliberately *self-contained*:
the input matrices live in the flat image that the assembler emits.  This
helper lets tests (and humans) replace those matrices without editing the
hand-written assembly.

API (all dependency-free, standard library only)::

    from aurora_asm.examples import matmul_gen

    A = [[... 16 int8 ...], ...]          # row-major
    B = [[... 16 int8 ...], ...]
    mem = matmul_gen.build_memory(program, A=A, B=B, dtype="i8")

    program = assembler.assemble_file("tests/programs/matmul_i8.s")
    memory = bytearray(0x10000)
    program.write_image(memory)
    matmul_gen.patch_memory(memory, program, A=A, B=B, dtype="i8")
    result = emu.run(program, block=(128, 1, 1), memory=memory,
                     load_image=False)

It can also be used from the command line::

    PYTHONPATH=sw python3 -m aurora_asm.examples.matmul_gen \
        --dtype i8 --shape 16,16,16 --seed 1 --emit-s

    PYTHONPATH=sw python3 -m aurora_asm.examples.matmul_gen \
        --dtype f32 --shape 8,8,8 --seed 2 \
        --patch-program tests/programs/matmul_f32.s --out build/matmul_f32.img

The label names ``A`` and ``B`` are what the kernels expose in their ``.data``
section; ``patch_memory`` looks them up through ``AssembledProgram.labels`` so
the helper keeps working if the data base address changes.
"""

from __future__ import annotations

import argparse
import random
import struct
import sys
from pathlib import Path
from typing import Any, Sequence

from aurora_asm import assembler

__all__ = [
    "DTYPES",
    "make_matrix",
    "pack_i8",
    "pack_f32",
    "emit_data_section",
    "patch_memory",
    "build_memory",
    "main",
]

DTYPES = ("i8", "f32")
MASK32 = (1 << 32) - 1

Matrix = Sequence[Sequence[Any]]


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


def _f32_bits(value: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:  # pragma: no cover - matrices are small
        return 0x7F800000 if value > 0 else 0xFF800000


def _check_rectangular(matrix: Matrix, name: str) -> tuple[int, int]:
    if not matrix:
        raise ValueError(f"{name} must have at least one row")
    cols = len(matrix[0])
    if cols == 0:
        raise ValueError(f"{name} must have at least one column")
    for r, row in enumerate(matrix):
        if len(row) != cols:
            raise ValueError(
                f"{name} must be rectangular: row {r} has {len(row)} "
                f"values, expected {cols}")
    return len(matrix), cols


def pack_i8(matrix: Matrix) -> bytes:
    """Pack a row-major INT8 matrix into bytes (two's complement)."""
    _check_rectangular(matrix, "INT8 matrix")
    out = bytearray()
    for row in matrix:
        for value in row:
            value = int(value)
            if not -128 <= value <= 127:
                raise ValueError(f"INT8 value {value} is out of range [-128, 127]")
            out.append(value & 0xFF)
    return bytes(out)


def pack_f32(matrix: Matrix) -> bytes:
    """Pack a row-major FP32 matrix into little-endian binary32 bytes."""
    _check_rectangular(matrix, "FP32 matrix")
    out = bytearray()
    for row in matrix:
        for value in row:
            bits = _f32_bits(float(value))
            out += bits.to_bytes(4, "little")
    return bytes(out)


_PACKERS = {"i8": pack_i8, "f32": pack_f32}


# ---------------------------------------------------------------------------
# Data-section emission
# ---------------------------------------------------------------------------


def emit_data_section(label: str, matrix: Matrix, dtype: str,
                      per_line: int = 16) -> str:
    """Return an assembler ``.data`` fragment for ``matrix``.

    INT8 matrices use ``.byte`` with signed decimal values; FP32 matrices use
    ``.word`` with the exact binary32 bit pattern, as the AISA v1 assembler has
    no floating-point directive.
    """
    if dtype not in _PACKERS:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
    rows, cols = _check_rectangular(matrix, f"{label} matrix")
    lines = [f"{label}:"]
    if dtype == "i8":
        flat = [int(v) for row in matrix for v in row]
        for start in range(0, len(flat), per_line):
            chunk = ", ".join(str(v) for v in flat[start:start + per_line])
            lines.append(f"    .byte {chunk}")
    else:
        flat = [_f32_bits(float(v)) for row in matrix for v in row]
        for start in range(0, len(flat), 8):
            chunk = ", ".join(f"0x{bits:08x}" for bits in flat[start:start + 8])
            lines.append(f"    .word {chunk}")
    lines.append(f"    ; {rows}x{cols} {dtype.upper()}, row-major, "
                 f"{len(matrix) * cols} element(s)")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Matrix generation
# ---------------------------------------------------------------------------


def make_matrix(dtype: str, rows: int, cols: int, seed: int | None = None,
                low: float = -8.0, high: float = 8.0) -> list[list[Any]]:
    """Generate a deterministic pseudo-random matrix.

    ``i8`` uses integer values in ``[ceil(low), floor(high)]``; ``f32`` uses
    values rounded to 1/8 so the generated data is human-readable.
    """
    if dtype not in _PACKERS:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
    if rows <= 0 or cols <= 0:
        raise ValueError("matrix dimensions must be positive")
    rng = random.Random(seed)
    if dtype == "i8":
        lo = max(-128, int(low))
        hi = min(127, int(high))
        if lo > hi:
            raise ValueError("empty INT8 range")
        return [[rng.randint(lo, hi) for _ in range(cols)] for _ in range(rows)]
    return [[round(rng.uniform(low, high) * 8.0) / 8.0 for _ in range(cols)]
            for _ in range(rows)]


# ---------------------------------------------------------------------------
# Image patching
# ---------------------------------------------------------------------------


def _packer(dtype: str):
    try:
        return _PACKERS[dtype]
    except KeyError:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}") from None


def patch_memory(memory: bytearray, program: assembler.AssembledProgram,
                 *, A: Matrix | None = None, B: Matrix | None = None,
                 dtype: str = "i8", a_label: str = "A",
                 b_label: str = "B") -> None:
    """Overwrite the ``A``/``B`` matrices in an already-loaded flat image."""
    packer = _packer(dtype)
    for label, matrix in ((a_label, A), (b_label, B)):
        if matrix is None:
            continue
        if label not in program.labels:
            raise KeyError(f"assembled program has no '{label}' label")
        payload = packer(matrix)
        addr = program.labels[label]
        end = addr + len(payload)
        if end > len(memory):
            raise ValueError(
                f"{label} at 0x{addr:x} ({len(payload)} bytes) does not fit in "
                f"the {len(memory)}-byte memory image")
        memory[addr:end] = payload


def build_memory(program: assembler.AssembledProgram, *,
                  A: Matrix | None = None, B: Matrix | None = None,
                  dtype: str = "i8", size: int = 0x10000,
                  a_label: str = "A", b_label: str = "B") -> bytearray:
    """Return a fresh flat image with code, default data and optional matrices."""
    memory = bytearray(size)
    program.write_image(memory)
    patch_memory(memory, program, A=A, B=B, dtype=dtype,
                 a_label=a_label, b_label=b_label)
    return memory


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_shape(text: str) -> tuple[int, int, int]:
    parts = [int(p, 0) for p in text.split(",") if p.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--shape must be M,K,N")
    if any(p <= 0 for p in parts):
        raise argparse.ArgumentTypeError("--shape dimensions must be positive")
    return parts[0], parts[1], parts[2]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="matmul_gen",
        description="Emit .s data sections or flat images for Aurora matmul "
                    "kernels.")
    parser.add_argument("--dtype", choices=DTYPES, default="i8")
    parser.add_argument("--shape", type=_parse_shape, default=(16, 16, 16),
                        help="M,K,N (default 16,16,16)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--low", type=float, default=-8.0)
    parser.add_argument("--high", type=float, default=8.0)
    parser.add_argument("--emit-s", action="store_true",
                        help="print the A/B .data fragment")
    parser.add_argument("--patch-program", metavar="FILE.s",
                        help="assemble FILE.s, overwrite A/B, write --out")
    parser.add_argument("--out", help="flat image output path")
    args = parser.parse_args(argv)

    M, K, N = args.shape
    A = make_matrix(args.dtype, M, K, seed=args.seed,
                    low=args.low, high=args.high)
    B = make_matrix(args.dtype, K, N, seed=args.seed + 1,
                    low=args.low, high=args.high)

    if args.emit_s or not args.patch_program:
        sys.stdout.write(emit_data_section("A", A, args.dtype))
        sys.stdout.write(emit_data_section("B", B, args.dtype))
        if not args.patch_program:
            return 0

    if not args.out:
        parser.error("--patch-program requires --out")

    program = assembler.assemble_file(args.patch_program)
    memory = build_memory(program, A=A, B=B, dtype=args.dtype)
    Path(args.out).write_bytes(bytes(memory))
    print(f"wrote {args.out}: {M}x{K}x{N} {args.dtype.upper()} "
          f"({len(memory)} bytes)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
