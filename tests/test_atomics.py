"""Atomic RMW tests for the AISA reference emulator.

These tests pin down the semantics that the RTL implements:

* ``ATOM`` (global) and ``ATOMS`` (shared) return the pre-update value in
  ``rd``; ``RED`` (global) returns nothing.
* The eight selectors ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS, with signed MIN/MAX for
  ``.S32``.
* Predication and per-lane addresses: only active/predicated lanes update.
* CAS success and failure.

The companion RTL system test is ``tests/run_atomics_sim.py``; it replays
``tests/programs/atomic_sum.s`` on the Verilator model and compares the whole
result region against this emulator.

Run from the repository root::

    PYTHONPATH=sw python3 -m unittest discover -s tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from aurora_asm import assembler, emu  # noqa: E402

PROGRAMS = Path(__file__).resolve().parent / "programs"
M32 = (1 << 32) - 1


def _u32(memory: bytearray, addr: int) -> int:
    return int.from_bytes(memory[addr:addr + 4], "little")


def _run(source: str, *, block=(32, 1, 1), memory=None) -> emu.Result:
    program = assembler.assemble(source)
    if memory is None:
        memory = bytearray(0x4000)
    return emu.run(program, grid=(1, 1, 1), block=block, memory=memory)


class TestGlobalAtomics(unittest.TestCase):
    def test_add_all_lanes_returns_each_old_value(self) -> None:
        source = """
            .text
            .kernel atom_add
            S2R R1, %tid.x
            SHL R2, R1, 2
            MOV R6, 0x1000
            MOV R7, 0
            MOV R8, 1
            ATOM.ADD R9, [R6], R8
            MOV R6, 0x1100
            IADD R6, R6, R2
            MOV R7, 0
            STG [R6], R9
            MOV R6, 0x1000
            MOV R7, 0
            LDG R10, [R6]
            SETP.EQ P1, R1, R0
            MOV R6, 0x1200
            MOV R7, 0
            @P1 STG [R6], R10
            EXIT
            .data
            .org 0x1000
            .word 0
        """
        result = _run(source)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x1000), 32)
        self.assertEqual([_u32(result.memory, 0x1100 + 4 * i)
                          for i in range(32)], list(range(32)))
        self.assertEqual(_u32(result.memory, 0x1200), 32)

    def test_each_selector_and_old_value(self) -> None:
        # One lane per counter; each instruction returns the old value.
        source = """
            .text
            .kernel atom_ops
            MOV R6, A
            MOV R7, 0
            MOV R8, 3
            ATOM.MIN R1, [R6], R8
            MOV R6, B
            MOV R7, 0
            MOV R8, 9
            ATOM.MAX R2, [R6], R8
            MOV R6, C
            MOV R7, 0
            MOV R8, 12
            ATOM.AND R3, [R6], R8
            MOV R6, D
            MOV R7, 0
            MOV R8, 5
            ATOM.OR R4, [R6], R8
            MOV R6, E
            MOV R7, 0
            MOV R8, 7
            ATOM.XOR R5, [R6], R8
            MOV R6, F
            MOV R7, 0
            MOV R8, 0x1234
            ATOM.EXCH R10, [R6], R8
            MOV R6, 0x1100
            MOV R7, 0
            STG [R6], R1
            MOV R6, 0x1104
            MOV R7, 0
            STG [R6], R2
            MOV R6, 0x1108
            MOV R7, 0
            STG [R6], R3
            MOV R6, 0x110c
            MOV R7, 0
            STG [R6], R4
            MOV R6, 0x1110
            MOV R7, 0
            STG [R6], R5
            MOV R6, 0x1114
            MOV R7, 0
            STG [R6], R10
            EXIT
            .data
            .org 0x1000
        A:  .word 10
        B:  .word 10
        C:  .word 10
        D:  .word 10
        E:  .word 10
        F:  .word 10
        """
        result = _run(source, block=(1, 1, 1))
        self.assertTrue(result.ok, result.fault)
        # A..F after the RMWs.
        self.assertEqual(_u32(result.memory, 0x1000), 3)      # MIN 10,3
        self.assertEqual(_u32(result.memory, 0x1004), 10)     # MAX 10,9
        self.assertEqual(_u32(result.memory, 0x1008), 8)      # AND 10,12
        self.assertEqual(_u32(result.memory, 0x100c), 15)     # OR 10,5
        self.assertEqual(_u32(result.memory, 0x1010), 13)     # XOR 10,7
        self.assertEqual(_u32(result.memory, 0x1014), 0x1234)  # EXCH
        self.assertEqual([_u32(result.memory, 0x1100 + 4 * i)
                          for i in range(6)], [10] * 6)

    def test_signed_min_max(self) -> None:
        source = """
            .text
            .kernel atom_signed
            MOV R6, A
            MOV R7, 0
            NOT R8, R0
            ATOM.MIN.S32 R1, [R6], R8
            MOV R6, B
            MOV R7, 0
            NOT R8, R0
            ATOM.MAX.S32 R2, [R6], R8
            MOV R6, 0x1100
            MOV R7, 0
            STG [R6], R1
            MOV R6, 0x1104
            MOV R7, 0
            STG [R6], R2
            EXIT
            .data
            .org 0x1000
        A:  .word 5
        B:  .word -5
        """
        result = _run(source, block=(1, 1, 1))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x1000), M32)       # min(5,-1)
        self.assertEqual(_u32(result.memory, 0x1004), M32)       # max(-5,-1)
        self.assertEqual(_u32(result.memory, 0x1100), 5)         # old A
        self.assertEqual(_u32(result.memory, 0x1104), M32 - 4)   # old B

    def test_cas_success_and_failure(self) -> None:
        source = """
            .text
            .kernel atom_cas
            MOV R6, CNT
            MOV R7, 0
            MOV R8, 100
            MOV R12, 50
            ATOM.CAS R1, [R6], R8, R12   ; success: 50 -> 100
            MOV R8, 200
            MOV R12, 50
            ATOM.CAS R2, [R6], R8, R12   ; failure: CNT is 100
            MOV R6, 0x1100
            MOV R7, 0
            STG [R6], R1
            MOV R6, 0x1104
            MOV R7, 0
            STG [R6], R2
            EXIT
            .data
            .org 0x1000
        CNT:
            .word 50
        """
        result = _run(source, block=(1, 1, 1))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x1000), 100)
        self.assertEqual(_u32(result.memory, 0x1100), 50)
        self.assertEqual(_u32(result.memory, 0x1104), 100)

    def test_red_has_no_return_value(self) -> None:
        source = """
            .text
            .kernel atom_red
            S2R R1, %tid.x
            MOV R6, CNT
            MOV R7, 0
            MOV R8, 2
            RED.ADD [R6], R8
            SETP.EQ P1, R1, R0
            MOV R6, CNT
            MOV R7, 0
            LDG R10, [R6]
            MOV R6, 0x1200
            MOV R7, 0
            @P1 STG [R6], R10
            EXIT
            .data
            .org 0x1000
        CNT:
            .word 5
        """
        result = _run(source)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x1000), 5 + 32 * 2)
        self.assertEqual(_u32(result.memory, 0x1200), 5 + 32 * 2)


class TestSharedAtomics(unittest.TestCase):
    def test_shared_add_all_lanes_and_old_values(self) -> None:
        source = """
            .text
            .kernel atoms_add
            S2R R1, %tid.x
            SHL R2, R1, 2
            MOV R4, 0
            MOV R8, 1
            ATOMS.ADD R9, [R4], R8
            MOV R5, 0x100
            IADD R5, R5, R2
            STS [R5], R9
            BAR.SYNC
            LDS R10, [R0]
            MOV R6, 0x1200
            MOV R7, 0
            SETP.EQ P1, R1, R0
            @P1 STG [R6], R10
            LDS R10, [R5]
            MOV R6, 0x2200
            IADD R6, R6, R2
            MOV R7, 0
            STG [R6], R10
            EXIT
        """
        result = _run(source)
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x1200), 32)
        self.assertEqual([_u32(result.memory, 0x2200 + 4 * i)
                          for i in range(32)], list(range(32)))

    def test_shared_cas(self) -> None:
        source = """
            .text
            .kernel atoms_cas
            MOV R4, 0
            MOV R5, 7
            STS [R4], R5
            MOV R8, 7
            MOV R12, 7
            ATOMS.CAS R1, [R4], R8, R12   ; success 7 -> 7 (still 7)
            MOV R4, 0
            MOV R8, 9
            MOV R12, 8
            ATOMS.CAS R2, [R4], R8, R12   ; failure, stays 7
            MOV R6, 0x1200
            MOV R7, 0
            STG [R6], R1
            MOV R6, 0x1204
            MOV R7, 0
            STG [R6], R2
            LDS R3, [R0]
            MOV R6, 0x1208
            MOV R7, 0
            STG [R6], R3
            EXIT
        """
        result = _run(source, block=(1, 1, 1))
        self.assertTrue(result.ok, result.fault)
        self.assertEqual(_u32(result.memory, 0x1200), 7)
        self.assertEqual(_u32(result.memory, 0x1204), 7)
        self.assertEqual(_u32(result.memory, 0x1208), 7)


class TestAtomicProgram(unittest.TestCase):
    """The end-to-end kernel replayed by ``tests/run_atomics_sim.py``."""

    def test_atomic_sum_golden(self) -> None:
        program = assembler.assemble_file(PROGRAMS / "atomic_sum.s")
        result = emu.run(program, grid=(1, 1, 1), block=(32, 1, 1),
                         memory=bytearray(0x4000))
        self.assertTrue(result.ok, result.fault)

        # Summary words.
        self.assertEqual(_u32(result.memory, 0x2000), 32)     # ATOM.ADD
        self.assertEqual(_u32(result.memory, 0x2004), 32)     # ATOMS.ADD
        self.assertEqual(_u32(result.memory, 0x2008), 100)    # after CAS
        self.assertEqual(_u32(result.memory, 0x200c), 37)     # RED.ADD
        self.assertEqual(_u32(result.memory, 0x2010), 0x1234)  # EXCH

        # ATOM.ADD and ATOMS.ADD old-value arrays.
        self.assertEqual([_u32(result.memory, 0x2100 + 4 * i)
                          for i in range(32)], list(range(32)))
        self.assertEqual([_u32(result.memory, 0x2200 + 4 * i)
                          for i in range(32)], list(range(32)))

        # CAS success/failure old values and the lane-0 misc op old values.
        self.assertEqual(_u32(result.memory, 0x2300), 32)
        self.assertEqual(_u32(result.memory, 0x2304), 100)
        self.assertEqual([_u32(result.memory, 0x2400 + 4 * i)
                          for i in range(6)], [10, 3, 9, 8, 13, 10])

        # The source/data image itself is unchanged below the output area.
        self.assertEqual(_u32(result.memory, 0x1000), 100)
        self.assertEqual(_u32(result.memory, 0x1004), 0x1234)
        self.assertEqual(_u32(result.memory, 0x1008), 37)


if __name__ == "__main__":
    unittest.main()
