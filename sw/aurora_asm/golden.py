"""Golden workload vectors shared by the gem5 architecture gate.

This module is the single source of truth for the "gem5 first, then RTL"
gate.  Each vector is a small AISA program plus the memory windows that the
firmware must preload and check.  Expected results are produced by the
reference simulator in :mod:`aurora_asm.emu`, not by hand, so adding a new
instruction only requires adding the vector source and its window here.

The gem5 arch-gate harness
(``thirdparty/aurora-gem5/tests/gen_gate_vectors.py``) imports this
module and emits a C header consumed by the bare-metal gate firmware.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from . import assembler, emu

ROOT = Path(__file__).resolve().parents[2]

# The gate firmware lives above the AISA scratch region and below the AISA
# code buffer, so every vector can use the conventional test addresses:
#   0x1000.. data, 0x2000.. results, 0x40000 AISA code.
DEFAULT_MEMORY_BYTES = 0x80000
DEFAULT_MAX_STEPS = 4_000_000


@dataclass(frozen=True)
class GoldenVector:
    """One AISA workload with its preload and result windows."""

    name: str
    source: str
    grid: tuple[int, int, int] = (1, 1, 1)
    block: tuple[int, int, int] = (32, 1, 1)
    data_base: int = 0x1000
    data_words: int = 0
    gold_base: int = 0x2000
    gold_words: int = 0
    max_steps: int = DEFAULT_MAX_STEPS
    reference_note: str = ""


@dataclass
class GoldenResult:
    name: str
    code: list[int]
    data: bytes
    gold: bytes
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    data_base: int
    gold_base: int
    reference_cycles: int
    reference_instructions: int
    reference_lane_instructions: int
    reference_exit_code: int
    reference_fault: str | None


# The suite deliberately mixes workload kernels (vecadd/saxpy/relu/atomic/
# shared) with targeted instruction-level vectors.  All programs use the
# standard test addresses (data at 0x1000, results at 0x2000) so the firmware
# needs no per-vector relocation.
VECTORS: list[GoldenVector] = [
    GoldenVector(
        "vecadd",
        "tests/programs/vecadd.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0x1500 // 4,   # full image window 0x1000..0x2500
        gold_base=0x2000,
        gold_words=32,
    ),
    GoldenVector(
        "saxpy_f32",
        "tests/programs/saxpy_f32.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0x1500 // 4,   # full image window 0x1000..0x2500
        gold_base=0x1100,
        gold_words=0x110 // 4,   # updated Y, a, guards
    ),
    GoldenVector(
        "relu",
        "tests/programs/relu.s",
        block=(16, 1, 1),
        data_base=0x1000,
        data_words=0x1500 // 4,   # full image window 0x1000..0x2500
        gold_base=0x2000,
        gold_words=0x108 // 4,   # Y + guard
    ),
    GoldenVector(
        "shared_reduce",
        "tests/programs/shared_reduce.s",
        block=(32, 1, 1),
        data_words=0x1500 // 4,   # image window 0x1000..0x2500
        gold_base=0x2000,
        gold_words=1,
    ),
    GoldenVector(
        "atomic_sum",
        "tests/programs/atomic_sum.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0x1500 // 4,   # full image window 0x1000..0x2500
        gold_base=0x2000,
        gold_words=0x500 // 4,
    ),
    GoldenVector(
        "isa_alu",
        "thirdparty/aurora-gem5/tests/programs/isa_alu.s",
        block=(1, 1, 1),
        data_words=0x1500 // 4,   # image window 0x1000..0x2500
        gold_base=0x2000,
        gold_words=64,
    ),
    GoldenVector(
        "isa_fp",
        "thirdparty/aurora-gem5/tests/programs/isa_fp.s",
        block=(1, 1, 1),
        data_base=0x1000,
        data_words=0x1500 // 4,   # image window 0x1000..0x2500
        gold_base=0x2000,
        gold_words=64,
    ),
    GoldenVector(
        "isa_misc",
        "thirdparty/aurora-gem5/tests/programs/isa_misc.s",
        block=(32, 1, 1),
        data_words=0x1500 // 4,   # image window 0x1000..0x2500
        gold_base=0x2000,
        gold_words=0x400 // 4,
    ),
    # 64-bit global memory (typ=6): LDG.64/LDG.U64, STG.64, LD.64, ST.64.
    # Exercises register-pair data in both directions, the high word, a
    # non-zero imm18 byte offset and the LD/ST generic aliases.
    GoldenVector(
        "isa_mem64",
        "thirdparty/aurora-gem5/tests/programs/isa_mem64.s",
        block=(32, 1, 1),
        data_words=0x1500 // 4,   # image window 0x1000..0x2500
        gold_base=0x2000,
        gold_words=0x300 // 4,    # copy, +1 round trip, offset read
    ),
]


def generate(vector: GoldenVector) -> GoldenResult:
    """Assemble and run one vector in the reference emulator."""
    source_path = ROOT / vector.source
    if not source_path.exists():
        raise FileNotFoundError(f"missing vector source: {source_path}")
    program = assembler.assemble_file(source_path)

    memory = bytearray(DEFAULT_MEMORY_BYTES)
    program.write_image(memory)
    initial = bytes(memory)

    result = emu.run(
        program,
        grid=vector.grid,
        block=vector.block,
        memory=memory,
        max_steps=vector.max_steps,
        load_image=False,
    )
    if not result.ok:
        raise RuntimeError(f"{vector.name}: reference emulator fault: "
                           f"{result.fault}")

    data = initial[vector.data_base:
                   vector.data_base + 4 * vector.data_words]
    gold = bytes(result.memory[vector.gold_base:
                               vector.gold_base + 4 * vector.gold_words])
    return GoldenResult(
        name=vector.name,
        code=list(program.text_words),
        data=data,
        gold=gold,
        grid=vector.grid,
        block=vector.block,
        data_base=vector.data_base,
        gold_base=vector.gold_base,
        reference_cycles=result.cycles,
        reference_instructions=result.instructions,
        reference_lane_instructions=result.lane_instructions,
        reference_exit_code=result.exit_code,
        reference_fault=None,
    )


def generate_all() -> list[GoldenResult]:
    return [generate(v) for v in VECTORS]


def expected_region(vector: GoldenVector) -> tuple[bytes, bytes]:
    """Return ``(preload, expected)`` for tests that patch the inputs."""
    result = generate(vector)
    return result.data, result.gold
