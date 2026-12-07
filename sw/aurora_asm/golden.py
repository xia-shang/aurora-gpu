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
    GoldenVector(
        "mma_f16",
        "thirdparty/aurora-gem5/tests/programs/gemm_mma_f16.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0x408 // 4,    # A, B and the guards
        gold_base=0x2000,
        gold_words=0x400 // 4,    # C (0x2000..0x23ff)
    ),
    GoldenVector(
        "mma_bf16",
        "thirdparty/aurora-gem5/tests/programs/gemm_mma_bf16.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0x408 // 4,    # A, B and the guards
        gold_base=0x2000,
        gold_words=0x400 // 4,    # C (0x2000..0x23ff)
    ),
    GoldenVector(
        "isa_v2_numerics",
        "thirdparty/aurora-gem5/tests/programs/isa_v2_numerics.s",
        block=(1, 1, 1),
        data_base=0x1000,
        data_words=32,            # 32 binary32 inputs
        gold_base=0x2000,
        gold_words=32 * 8 + 6,    # 8 results/input + 6 FP16 arithmetic results
    ),
    GoldenVector(
        "isa_v2_numeric2",
        "thirdparty/aurora-gem5/tests/programs/isa_v2_numeric2.s",
        block=(1, 1, 1),
        data_base=0x1000,
        data_words=48,            # 20 f32 + 20 int32 + 4 int8x8 pack inputs
        gold_base=0x2000,
        gold_words=0x2e0 // 4,    # TF32/BF16 + integer + INT4 pack windows
    ),
    GoldenVector(
        "isa_v2_mem64",
        "thirdparty/aurora-gem5/tests/programs/isa_v2_mem64.s",
        block=(1, 1, 1),
        data_base=0x1000,
        data_words=8,             # two u64 inputs
        gold_base=0x1000,
        gold_words=0x58 // 4,     # inputs, round-trip and LEA.64 results
    ),
    GoldenVector(
        "isa_v2_divergence",
        "thirdparty/aurora-gem5/tests/programs/isa_v2_divergence.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=0x280 // 4,    # nested if/else, masks, depth 8, predication
    ),
    GoldenVector(
        "isa_v2_loop_break",
        "thirdparty/aurora-gem5/tests/programs/isa_v2_loop_break.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=0x180 // 4,    # counter, sum and reconverged mask
    ),
    # G1.4 scoped-memory reference slice: explicit-scope acquire/release
    # loads and stores, 32/64-bit global atomics, shared atomics and every
    # MEMBAR/FENCE order/scope form.
    GoldenVector(
        "isa_v2_scoped_mem",
        "thirdparty/aurora-gem5/tests/programs/isa_v2_scoped_mem.s",
        block=(1, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=0x50 // 4,     # round-trips, atomic old/new values
    ),
    # G1.1/G1.6 v2-L 128-bit reference slice: vector-register aliasing and
    # 64-register addressing through the 128-bit word's 8-bit fields.
    GoldenVector(
        "isa_v2_vecreg",
        "thirdparty/aurora-gem5/tests/programs/isa_v2_vecreg.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x1000,
        gold_words=0x2000 // 4,   # 32 lanes * 0x100-byte result blocks
    ),
    GoldenVector(
        "isa_v2_r64",
        "thirdparty/aurora-gem5/tests/programs/isa_v2_r64.s",
        block=(1, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x100,
        gold_words=0x60 // 4,     # scalar R32..R63, V10/V12/V15, V0
    ),
    # G1.2/G1.5 subgroup/warp reference slice: BALLOT.SYNC, MATCH.ANY, all six
    # REDUX selectors, SHFL broadcast/butterfly and the divergent-path masks.
    GoldenVector(
        "isa_v2_subgroup",
        "thirdparty/aurora-gem5/tests/programs/isa_v2_subgroup.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=0x600 // 4,    # 12 per-lane result blocks (0x80 stride)
    ),
    # G1.1/G1.5 capability ABI: S2R %isa_version/%isa_features/%warps_per_cta.
    GoldenVector(
        "isa_v2_capability",
        "thirdparty/aurora-gem5/tests/programs/isa_v2_capability.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=3,
    ),
    # Litmus corpus (tests/litmus).  The four warps of one workgroup are the
    # concurrent threads; the checked-in programs are generated from
    # tests/litmus/corpus.py and are the acq/rel GPU variants unless the name
    # says otherwise.
    GoldenVector(
        "litmus_mp",
        "tests/litmus/programs/litmus_mp_acqrel.s",
        block=(128, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=2,             # r1 = flag, r2 = x
    ),
    GoldenVector(
        "litmus_sb",
        "tests/litmus/programs/litmus_sb_acqrel.s",
        block=(128, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=2,             # r1 = y, r2 = x
    ),
    GoldenVector(
        "litmus_lb",
        "tests/litmus/programs/litmus_lb_acqrel.s",
        block=(128, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=2,             # r1 = x, r2 = y
    ),
    GoldenVector(
        "litmus_iriw",
        "tests/litmus/programs/litmus_iriw_acqrel.s",
        block=(128, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=4,             # R: r1/r2, S: r3/r4
    ),
    GoldenVector(
        "litmus_wrc",
        "tests/litmus/programs/litmus_wrc_acqrel.s",
        block=(128, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=3,             # r1 = x, r2 = y, r3 = x
    ),
    GoldenVector(
        "litmus_rwc",
        "tests/litmus/programs/litmus_rwc_acqrel.s",
        block=(128, 1, 1),
        data_base=0x1000,
        data_words=0,
        # The RWC outcome includes the final value of x at 0x1000, so the
        # checked window spans the variables and both result words.
        gold_base=0x1000,
        gold_words=0x1008 // 4,
    ),
    GoldenVector(
        "litmus_mp_relaxed",
        "tests/litmus/programs/litmus_mp_relaxed.s",
        block=(128, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=2,
    ),
    GoldenVector(
        "litmus_mp_fence",
        "tests/litmus/programs/litmus_mp_fence.s",
        block=(128, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=2,
    ),
    # Held-out timing kernels.  These are deliberately *not* part of the
    # g8timing-v1 calibration fit set: they are the independent check of the
    # calibrated gem5 model in docs/10-gem5.md §5.3.  The gate still runs
    # them through the emulator-vs-gem5 differential like every other vector.
    GoldenVector(
        "holdout_relu",
        "thirdparty/aurora-gem5/tests/programs/holdout_relu.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0x200 // 4,    # X, 128 x INT32
        gold_base=0x2000,
        gold_words=0x200 // 4,    # Y
    ),
    GoldenVector(
        "holdout_strided",
        "thirdparty/aurora-gem5/tests/programs/holdout_strided.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0x800 // 4,    # scattered X rows, 64-byte stride
        gold_base=0x2000,
        gold_words=0x800 // 4,    # scattered Y rows plus their zero gaps
    ),
    GoldenVector(
        "holdout_loop",
        "thirdparty/aurora-gem5/tests/programs/holdout_loop.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=0x80 // 4,
    ),
    GoldenVector(
        "holdout_two_wg",
        "thirdparty/aurora-gem5/tests/programs/holdout_two_wg.s",
        grid=(2, 1, 1),
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0x100 // 4,    # X, 64 x INT32
        gold_base=0x2000,
        gold_words=0x100 // 4,    # Y, both workgroups
    ),
    GoldenVector(
        "holdout_smem",
        "thirdparty/aurora-gem5/tests/programs/holdout_smem.s",
        block=(32, 1, 1),
        data_base=0x1000,
        data_words=0,
        gold_base=0x2000,
        gold_words=0x80 // 4,     # Y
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
