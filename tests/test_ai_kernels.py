"""Unit tests and micro-benchmarks for the Aurora AI/compute kernels.

The kernels in ``tests/programs`` are hand-written AISA v1 assembly; this module
assembles them, runs them on the reference simulator (``aurora_asm.emu``) and
compares the resulting device memory against independent Python references.

Run from the repository root::

    PYTHONPATH=sw python3 -m unittest tests.test_ai_kernels

Only the standard library is used.  The benchmark at the bottom reports
*emulator* instruction counts; it deliberately does not claim any hardware
FLOPS (the reference simulator models neither clocks nor pipelines).
"""

from __future__ import annotations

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
from aurora_asm.examples import matmul_gen  # noqa: E402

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


def _f32bits(value: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:  # pragma: no cover - not exercised by these kernels
        return 0x7F800000 if value > 0 else 0xFF800000


def _f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & M32))[0]


def _f32_round(value: float) -> float:
    return _f32(_f32bits(value))


def _u32(memory: bytearray, addr: int) -> int:
    return int.from_bytes(memory[addr:addr + 4], "little")


def _s32(value: int) -> int:
    value &= M32
    return value - (1 << 32) if value & 0x80000000 else value


def _f32_at(memory: bytearray, addr: int) -> float:
    return _f32(_u32(memory, addr))


def _i8_at(memory: bytearray, addr: int) -> int:
    value = memory[addr]
    return value - 256 if value & 0x80 else value


def _mat_i8(memory: bytearray, addr: int, rows: int, cols: int) -> list[list[int]]:
    return [[_i8_at(memory, addr + r * cols + c) for c in range(cols)]
            for r in range(rows)]


def _mat_i32(memory: bytearray, addr: int, rows: int, cols: int) -> list[list[int]]:
    return [[_s32(_u32(memory, addr + 4 * (r * cols + c))) for c in range(cols)]
            for r in range(rows)]


def _mat_f32(memory: bytearray, addr: int, rows: int, cols: int) -> list[list[float]]:
    return [[_f32_at(memory, addr + 4 * (r * cols + c)) for c in range(cols)]
            for r in range(rows)]


def _patch_words(memory: bytearray, addr: int, values: list[int]) -> None:
    for i, value in enumerate(values):
        memory[addr + 4 * i:addr + 4 * i + 4] = (value & M32).to_bytes(4, "little")


def _patch_f32s(memory: bytearray, addr: int, values: list[float]) -> None:
    for i, value in enumerate(values):
        memory[addr + 4 * i:addr + 4 * i + 4] = struct.pack("<f", value)


def _load(name: str) -> assembler.AssembledProgram:
    return assembler.assemble_file(PROGRAMS / name)


def _run(program: assembler.AssembledProgram, *, block=(1, 1, 1),
         grid=(1, 1, 1), memory: bytearray | None = None,
         **kwargs) -> emu.Result:
    if memory is None:
        memory = bytearray(MEM_SIZE)
    return emu.run(program, grid=grid, block=block, memory=memory, **kwargs)


def _assert_guards(test: unittest.TestCase,
                   memory: bytearray,
                   program: assembler.AssembledProgram) -> None:
    for label, expected in GUARDS.items():
        if label in program.labels:
            test.assertEqual(_u32(memory, program.labels[label]), expected,
                             f"{label} was clobbered")


def _assert_close(test: unittest.TestCase, got: float, expected: float,
                  *, rel: float = 1e-5, abs_tol: float = 1e-6,
                  msg: str = "") -> None:
    limit = max(abs_tol, rel * max(1.0, abs(expected)))
    test.assertLessEqual(
        abs(got - expected), limit,
        f"{msg} got {got!r}, expected {expected!r} (limit {limit:g})")


# ---------------------------------------------------------------------------
# Independent references
# ---------------------------------------------------------------------------


def _ref_matmul_i8(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    rows, inner, cols = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(inner))
             for j in range(cols)] for i in range(rows)]


def _ffma_f32(a: float, b: float, c: float) -> float:
    """Model one AISA FFMA (the emulator uses binary64 math.fma, then F32)."""
    try:
        return _f32_round(math.fma(a, b, c))
    except AttributeError:  # pragma: no cover - Python < 3.13
        return _f32_round(a * b + c)


def _ref_matmul_f32(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    rows, inner, cols = len(A), len(B), len(B[0])
    out: list[list[float]] = []
    for i in range(rows):
        row = []
        for j in range(cols):
            acc = 0.0
            for k in range(inner):
                acc = _ffma_f32(A[i][k], B[k][j], acc)
            row.append(acc)
        out.append(row)
    return out


def _ref_softmax(xs: list[float]) -> list[float]:
    top = max(xs)
    exps = [math.exp(x - top) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]


def _pad(matrix: list[list[int | float]], rows: int, cols: int,
         fill: int | float = 0) -> list[list[int | float]]:
    out = [[fill for _ in range(cols)] for _ in range(rows)]
    for r, row in enumerate(matrix):
        for c, value in enumerate(row):
            out[r][c] = value
    return out


# ---------------------------------------------------------------------------
# matmul_i8
# ---------------------------------------------------------------------------


class TestMatmulI8(unittest.TestCase):
    KERNEL = "matmul_i8.s"
    BLOCK = (128, 1, 1)

    def _check(self, memory: bytearray, program: assembler.AssembledProgram,
               A: list[list[int]], B: list[list[int]]) -> None:
        rows, inner, cols = len(A), len(B), len(B[0])
        self.assertEqual((rows, inner, cols), (16, 16, 16))
        C = _mat_i32(memory, program.labels["C"], 16, 16)
        expected = _ref_matmul_i8(A, B)
        self.assertEqual(C, expected)
        self.assertEqual(_u32(memory, program.labels["CHECKSUM"]),
                         sum(map(sum, expected)) & M32)
        _assert_guards(self, memory, program)

    def test_default_image(self) -> None:
        program = _load(self.KERNEL)
        self.assertEqual(program.labels["A"], 0x1000)
        self.assertEqual(program.labels["B"], 0x1100)
        self.assertEqual(program.labels["C"], 0x2000)
        self.assertEqual(program.labels["CHECKSUM"], 0x1200)
        memory = bytearray(MEM_SIZE)
        result = _run(program, block=self.BLOCK, memory=memory)
        self.assertTrue(result.ok, result.fault)
        A = _mat_i8(memory, program.labels["A"], 16, 16)
        B = _mat_i8(memory, program.labels["B"], 16, 16)
        self._check(memory, program, A, B)
        # Values documented in the kernel header.
        C = _mat_i32(memory, program.labels["C"], 16, 16)
        self.assertEqual(C[0][0], -43)
        self.assertEqual(C[0][1], 91)
        self.assertEqual(C[15][15], -16)
        self.assertEqual(_u32(memory, program.labels["CHECKSUM"]), 452)

    def test_two_shapes_and_random_inputs(self) -> None:
        program = _load(self.KERNEL)
        for seed, (m, k, n) in enumerate([(16, 16, 16), (8, 8, 8)], start=10):
            with self.subTest(shape=(m, k, n)):
                A_small = matmul_gen.make_matrix("i8", m, k, seed=seed,
                                                 low=-8, high=8)
                B_small = matmul_gen.make_matrix("i8", k, n, seed=seed + 1,
                                                 low=-8, high=8)
                A = _pad(A_small, 16, 16)
                B = _pad(B_small, 16, 16)
                self.assertEqual(A[0][0], A_small[0][0])
                memory = matmul_gen.build_memory(
                    program, A=A, B=B, dtype="i8", size=MEM_SIZE)
                result = _run(program, block=self.BLOCK, memory=memory,
                              load_image=False)
                self.assertTrue(result.ok, result.fault)
                self._check(memory, program, A, B)

    def test_sign_extremes(self) -> None:
        """All-four-corner INT8 values exercise signed LDG.S8/LDS.S8."""
        program = _load(self.KERNEL)
        A = [[-128 if (i + j) & 1 else 127 for j in range(16)]
             for i in range(16)]
        B = [[127 if (i * 3 + j) & 1 else -128 for j in range(16)]
             for i in range(16)]
        memory = matmul_gen.build_memory(program, A=A, B=B, dtype="i8",
                                         size=MEM_SIZE)
        result = _run(program, block=self.BLOCK, memory=memory,
                      load_image=False)
        self.assertTrue(result.ok, result.fault)
        self._check(memory, program, A, B)

    def test_checksum_matches_output_sum(self) -> None:
        """The ATOM.ADD checksum equals sum(C) modulo 2**32."""
        program = _load(self.KERNEL)
        A = [[127] * 16 for _ in range(16)]
        B = [[127] * 16 for _ in range(16)]
        memory = matmul_gen.build_memory(program, A=A, B=B, dtype="i8",
                                         size=MEM_SIZE)
        result = _run(program, block=self.BLOCK, memory=memory,
                      load_image=False)
        self.assertTrue(result.ok, result.fault)
        C = _mat_i32(memory, program.labels["C"], 16, 16)
        self.assertEqual(C[0][0], 16 * 127 * 127)
        self.assertEqual(_u32(memory, program.labels["CHECKSUM"]),
                         sum(map(sum, C)) & M32)
        _assert_guards(self, memory, program)


# ---------------------------------------------------------------------------
# matmul_f32
# ---------------------------------------------------------------------------


class TestMatmulF32(unittest.TestCase):
    KERNEL = "matmul_f32.s"
    BLOCK = (128, 1, 1)

    def _check(self, memory: bytearray, program: assembler.AssembledProgram,
               A: list[list[float]], B: list[list[float]]) -> None:
        self.assertEqual((len(A), len(B), len(B[0])), (16, 16, 16))
        C = _mat_f32(memory, program.labels["C"], 16, 16)
        expected = _ref_matmul_f32(A, B)
        for i in range(16):
            for j in range(16):
                _assert_close(self, C[i][j], expected[i][j],
                              rel=1e-6, abs_tol=1e-6,
                              msg=f"C[{i}][{j}]")
        _assert_guards(self, memory, program)

    def test_default_image(self) -> None:
        program = _load(self.KERNEL)
        self.assertEqual(program.labels["A"], 0x1000)
        self.assertEqual(program.labels["B"], 0x1400)
        self.assertEqual(program.labels["C"], 0x2000)
        memory = bytearray(MEM_SIZE)
        result = _run(program, block=self.BLOCK, memory=memory)
        self.assertTrue(result.ok, result.fault)
        A = _mat_f32(memory, program.labels["A"], 16, 16)
        B = _mat_f32(memory, program.labels["B"], 16, 16)
        self._check(memory, program, A, B)
        C = _mat_f32(memory, program.labels["C"], 16, 16)
        self.assertEqual(C[0][0], 13.421875)
        self.assertEqual(C[0][1], 6.453125)
        self.assertEqual(C[15][15], 3.109375)
        self.assertEqual(sum(map(sum, C)), -26.484375)

    def test_two_shapes_and_random_inputs(self) -> None:
        program = _load(self.KERNEL)
        for seed, (m, k, n) in enumerate([(16, 16, 16), (8, 8, 8)], start=20):
            with self.subTest(shape=(m, k, n)):
                A_small = matmul_gen.make_matrix("f32", m, k, seed=seed,
                                                 low=-2, high=2)
                B_small = matmul_gen.make_matrix("f32", k, n, seed=seed + 1,
                                                 low=-2, high=2)
                A = _pad(A_small, 16, 16, fill=0.0)
                B = _pad(B_small, 16, 16, fill=0.0)
                memory = matmul_gen.build_memory(
                    program, A=A, B=B, dtype="f32", size=MEM_SIZE)
                result = _run(program, block=self.BLOCK, memory=memory,
                              load_image=False)
                self.assertTrue(result.ok, result.fault)
                self._check(memory, program, A, B)


# ---------------------------------------------------------------------------
# relu
# ---------------------------------------------------------------------------


class TestRelu(unittest.TestCase):
    KERNEL = "relu.s"
    BLOCK = (16, 1, 1)
    N = 64

    def _run_values(self, values: list[int]):
        program = _load(self.KERNEL)
        memory = bytearray(MEM_SIZE)
        program.write_image(memory)
        _patch_words(memory, program.labels["X"], values)
        result = _run(program, block=self.BLOCK, memory=memory,
                      load_image=False)
        self.assertTrue(result.ok, result.fault)
        got = [_s32(_u32(memory, program.labels["Y"] + 4 * i))
               for i in range(self.N)]
        _assert_guards(self, memory, program)
        return got

    def test_default_image(self) -> None:
        program = _load(self.KERNEL)
        memory = bytearray(MEM_SIZE)
        result = _run(program, block=self.BLOCK, memory=memory)
        self.assertTrue(result.ok, result.fault)
        values = [_s32(_u32(memory, program.labels["X"] + 4 * i))
                  for i in range(self.N)]
        self.assertEqual(values, [3 * i - 100 for i in range(self.N)])
        got = [_s32(_u32(memory, program.labels["Y"] + 4 * i))
               for i in range(self.N)]
        self.assertEqual(got, [max(v, 0) for v in values])
        self.assertEqual(got[32], 0)
        self.assertEqual(got[33], 0)
        self.assertEqual(got[34], 2)
        self.assertEqual(got[63], 89)
        _assert_guards(self, memory, program)

    def test_randomized(self) -> None:
        rng = random.Random(0x5E1F)
        for trial in range(4):
            values = [rng.randint(-(1 << 31), (1 << 31) - 1)
                      for _ in range(self.N)]
            with self.subTest(trial=trial):
                self.assertEqual(self._run_values(values),
                                 [max(v, 0) for v in values])

    def test_signed_extremes(self) -> None:
        values = [-(1 << 31), (1 << 31) - 1, -1, 0] * 16
        self.assertEqual(self._run_values(values), [max(v, 0) for v in values])


# ---------------------------------------------------------------------------
# saxpy_f32
# ---------------------------------------------------------------------------


class TestSaxpy(unittest.TestCase):
    KERNEL = "saxpy_f32.s"
    BLOCK = (32, 1, 1)
    N = 64

    def _run_values(self, xs: list[float], ys: list[float], a: float):
        program = _load(self.KERNEL)
        memory = bytearray(MEM_SIZE)
        program.write_image(memory)
        _patch_f32s(memory, program.labels["X"], xs)
        _patch_f32s(memory, program.labels["Y"], ys)
        _patch_f32s(memory, program.labels["A"], [a])
        result = _run(program, block=self.BLOCK, memory=memory,
                      load_image=False)
        self.assertTrue(result.ok, result.fault)
        got = [_f32_at(memory, program.labels["Y"] + 4 * i)
               for i in range(self.N)]
        _assert_guards(self, memory, program)
        return got

    def test_default_image(self) -> None:
        program = _load(self.KERNEL)
        memory = bytearray(MEM_SIZE)
        result = _run(program, block=self.BLOCK, memory=memory)
        self.assertTrue(result.ok, result.fault)
        xs = [_f32_at(memory, program.labels["X"] + 4 * i)
              for i in range(self.N)]
        a = _f32_at(memory, program.labels["A"])
        self.assertEqual(a, 1.5)
        got = [_f32_at(memory, program.labels["Y"] + 4 * i)
               for i in range(self.N)]
        self.assertEqual(got, [1.5 * x + 1.0 for x in xs])
        self.assertEqual(got[0], -11.0)
        self.assertEqual(got[63], 36.25)
        _assert_guards(self, memory, program)

    def test_randomized(self) -> None:
        rng = random.Random(0x5A8F)
        for trial in range(4):
            xs = [_f32_round(rng.uniform(-4.0, 4.0)) for _ in range(self.N)]
            ys = [_f32_round(rng.uniform(-4.0, 4.0)) for _ in range(self.N)]
            a = _f32_round(rng.uniform(-2.0, 2.0))
            with self.subTest(trial=trial):
                got = self._run_values(xs, ys, a)
                for i, (x, y) in enumerate(zip(xs, ys)):
                    _assert_close(self, got[i], _ffma_f32(a, x, y),
                                  rel=1e-6, abs_tol=1e-6, msg=f"Y[{i}]")


# ---------------------------------------------------------------------------
# softmax_approx
# ---------------------------------------------------------------------------


class TestSoftmax(unittest.TestCase):
    KERNEL = "softmax_approx.s"
    BLOCK = (64, 1, 1)
    N = 64

    def _run_values(self, xs: list[float]) -> list[float]:
        program = _load(self.KERNEL)
        memory = bytearray(MEM_SIZE)
        program.write_image(memory)
        _patch_f32s(memory, program.labels["X"], xs)
        result = _run(program, block=self.BLOCK, memory=memory,
                      load_image=False)
        self.assertTrue(result.ok, result.fault)
        got = [_f32_at(memory, program.labels["Y"] + 4 * i)
               for i in range(self.N)]
        _assert_guards(self, memory, program)
        return got

    def test_default_image(self) -> None:
        program = _load(self.KERNEL)
        memory = bytearray(MEM_SIZE)
        result = _run(program, block=self.BLOCK, memory=memory)
        self.assertTrue(result.ok, result.fault)
        xs = [_f32_at(memory, program.labels["X"] + 4 * i)
              for i in range(self.N)]
        self.assertEqual(xs, [0.5 * (i - 32) for i in range(self.N)])
        expected = _ref_softmax(xs)
        got = [_f32_at(memory, program.labels["Y"] + 4 * i)
               for i in range(self.N)]
        for i in range(self.N):
            _assert_close(self, got[i], expected[i], rel=1e-3, abs_tol=1e-3,
                          msg=f"out[{i}]")
        self.assertAlmostEqual(sum(got), 1.0, delta=1e-3)
        # Documented spot checks (out[63] is the dominant term).
        self.assertAlmostEqual(got[63], 0.39346934, delta=1e-3)
        self.assertLess(got[0], 1e-6)
        _assert_guards(self, memory, program)

    def test_randomized(self) -> None:
        rng = random.Random(0x50F7)
        distributions = [
            lambda: [rng.uniform(-5.0, 5.0) for _ in range(self.N)],
            lambda: [rng.uniform(-20.0, 20.0) for _ in range(self.N)],
            lambda: [rng.gauss(0.0, 2.0) for _ in range(self.N)],
        ]
        for trial in range(6):
            make = distributions[trial % len(distributions)]
            xs = [_f32_round(v) for v in make()]
            with self.subTest(trial=trial):
                got = self._run_values(xs)
                expected = _ref_softmax(xs)
                self.assertAlmostEqual(sum(got), 1.0, delta=1e-3)
                for i in range(self.N):
                    _assert_close(self, got[i], expected[i],
                                  rel=1e-3, abs_tol=1e-3, msg=f"out[{i}]")

    def test_uniform_and_peaked(self) -> None:
        # All equal: every output is exactly 1/64.
        got = self._run_values([3.0] * self.N)
        for i in range(self.N):
            self.assertAlmostEqual(got[i], 1.0 / self.N, delta=1e-6)
        # One dominant element: output should be ~1 for it, ~0 elsewhere.
        xs = [0.0] * self.N
        xs[17] = 12.0
        got = self._run_values(xs)
        self.assertAlmostEqual(sum(got), 1.0, delta=1e-3)
        self.assertAlmostEqual(got[17], 1.0, delta=1e-3)
        for i in range(self.N):
            if i != 17:
                self.assertLess(got[i], 1e-3)


# ---------------------------------------------------------------------------
# ISA validity
# ---------------------------------------------------------------------------


class TestAisaV1Only(unittest.TestCase):
    KERNELS = (
        "matmul_i8.s", "matmul_f32.s", "relu.s", "softmax_approx.s",
        "saxpy_f32.s",
    )

    def test_no_tex_or_mma(self) -> None:
        for name in self.KERNELS:
            program = _load(name)
            with self.subTest(kernel=name):
                self.assertGreater(len(program.text_words), 0)
                for word in program.text_words:
                    inst = isa.decode(word)
                    self.assertIn(inst.cls,
                                  (isa.CLS_ALU, isa.CLS_FP, isa.CLS_MEM,
                                   isa.CLS_CTRL, isa.CLS_MISC),
                                  f"{name}: class {inst.cls} is not AISA v1")
                    self.assertNotIn(inst.cls, (isa.CLS_TEX, isa.CLS_MMA,
                                                isa.CLS_SYS))

    def test_entry_and_labels(self) -> None:
        for name in self.KERNELS:
            program = _load(name)
            with self.subTest(kernel=name):
                self.assertIsNotNone(program.kernel)
                self.assertEqual(program.entry, 0)
                self.assertIn("GUARD0", program.labels)
                self.assertIn("GUARD1", program.labels)
                self.assertIn("GUARD2", program.labels)


# ---------------------------------------------------------------------------
# matmul_gen helper
# ---------------------------------------------------------------------------


class TestMatmulGen(unittest.TestCase):
    def test_pack_roundtrip(self) -> None:
        A = [[-128, -1, 0, 127], [1, 2, 3, 4]]
        data = matmul_gen.pack_i8(A)
        self.assertEqual(len(data), 8)
        self.assertEqual(list(data), [0x80, 0xFF, 0, 127, 1, 2, 3, 4])
        F = [[1.0, -2.5], [0.125, 3.0]]
        fdata = matmul_gen.pack_f32(F)
        self.assertEqual(len(fdata), 16)
        self.assertEqual(struct.unpack("<f", fdata[:4])[0], 1.0)
        self.assertEqual(struct.unpack("<f", fdata[4:8])[0], -2.5)

    def test_emit_data_section(self) -> None:
        text = matmul_gen.emit_data_section("A", [[-1, 2], [3, -4]], "i8")
        self.assertIn("A:", text)
        self.assertIn(".byte -1, 2, 3, -4", text)
        text = matmul_gen.emit_data_section("B", [[1.5]], "f32")
        self.assertIn(".word 0x3fc00000", text)

    def test_build_memory_patches_matrices(self) -> None:
        program = _load("matmul_i8.s")
        A = matmul_gen.make_matrix("i8", 16, 16, seed=7)
        B = matmul_gen.make_matrix("i8", 16, 16, seed=8)
        memory = matmul_gen.build_memory(program, A=A, B=B, dtype="i8",
                                         size=MEM_SIZE)
        # Code and the rest of the data image are still present.
        self.assertEqual(bytes(memory[:len(program.to_bin())]),
                         program.to_bin())
        self.assertEqual(_u32(memory, program.labels["GUARD0"]), 0xDEADBEEF)
        self.assertEqual(_mat_i8(memory, program.labels["A"], 16, 16),
                         [[int(v) for v in row] for row in A])
        self.assertEqual(_mat_i8(memory, program.labels["B"], 16, 16),
                         [[int(v) for v in row] for row in B])

    def test_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "matmul.img"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(SW)
            proc = subprocess.run(
                [sys.executable, "-m", "aurora_asm.examples.matmul_gen",
                 "--dtype", "i8", "--shape", "8,8,8", "--seed", "5",
                 "--patch-program", str(PROGRAMS / "matmul_i8.s"),
                 "--out", str(out)],
                cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.exists())
            self.assertEqual(len(out.read_bytes()), 0x10000)  # helper default
            # The patched image must still execute and produce a correct C.
            program = _load("matmul_i8.s")
            memory = bytearray(out.read_bytes())
            result = emu.run(program, block=(128, 1, 1), memory=memory,
                             load_image=False)
            self.assertTrue(result.ok, result.fault)
            # A/B come from the generator; recompute the reference from the
            # patched image itself.
            A = _mat_i8(memory, program.labels["A"], 16, 16)
            B = _mat_i8(memory, program.labels["B"], 16, 16)
            self.assertEqual(_mat_i32(memory, program.labels["C"], 16, 16),
                             _ref_matmul_i8(A, B))


# ---------------------------------------------------------------------------
# Micro-benchmarks: emulator instruction counts only
# ---------------------------------------------------------------------------


# (name, source file, block, work definition, work count)
BENCHMARKS = (
    ("matmul_i8", "matmul_i8.s", (128, 1, 1),
     "2*M*N*K FLOPs", 2 * 16 * 16 * 16),
    ("matmul_f32", "matmul_f32.s", (128, 1, 1),
     "2*M*N*K FLOPs", 2 * 16 * 16 * 16),
    ("relu", "relu.s", (16, 1, 1),
     "element ops", 64),
    ("saxpy_f32", "saxpy_f32.s", (32, 1, 1),
     "2*N FLOPs", 2 * 64),
    ("softmax_approx", "softmax_approx.s", (64, 1, 1),
     "normalised outputs", 64),
)


def benchmark_rows() -> list[dict[str, object]]:
    """Run every kernel once and report emulator instruction counts."""
    rows: list[dict[str, object]] = []
    for name, filename, block, unit, work in BENCHMARKS:
        program = _load(filename)
        result = _run(program, block=block)
        if not result.ok:
            raise AssertionError(f"{name}: {result.fault}")
        rows.append({
            "kernel": name,
            "threads": result.threads,
            "warp_instructions": result.instructions,
            "lane_instructions": result.lane_instructions,
            "cycles": result.cycles,
            "unit": unit,
            "work": work,
            "work_per_warp_inst": work / result.instructions,
        })
    return rows


class TestBenchmark(unittest.TestCase):
    def test_report(self) -> None:
        rows = benchmark_rows()
        print("\nAurora reference-emulator kernel benchmark "
              "(instruction counts, not hardware FLOPS)")
        print(f"{'kernel':<16}{'threads':>8}{'warp_inst':>12}"
              f"{'lane_inst':>12}{'work':>22}{'work/warp_inst':>16}")
        for row in rows:
            work = f"{row['work']} {row['unit']}"
            print(f"{row['kernel']:<16}{row['threads']:>8}"
                  f"{row['warp_instructions']:>12}"
                  f"{row['lane_instructions']:>12}{work:>22}"
                  f"{row['work_per_warp_inst']:>16.3f}")
        for row in rows:
            self.assertGreater(int(row["warp_instructions"]), 0)
            self.assertGreaterEqual(int(row["lane_instructions"]),
                                    int(row["warp_instructions"]))
            self.assertGreater(float(row["work_per_warp_inst"]), 0.0)
            self.assertEqual(int(row["cycles"]),
                             int(row["warp_instructions"]))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
