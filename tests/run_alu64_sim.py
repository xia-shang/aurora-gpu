#!/usr/bin/env python3
"""Directed AISA v2 64-bit integer ALU differential: reference emulator vs RTL.

Covers the implemented 64-bit integer slice (docs/16-aisa-v2.md §9.9 and
docs/01-isa.md §4):

* v1 class-0 IMAD.WIDE / IADD64 / ISUB64 / SETP.EQ64;
* class-7 AND64/OR64/XOR64, SHL64/SHR64/SAR64, SETP.*64, SEL64,
  SEXT64/ZEXT64/NEG64/NOT64, MOV64, LEA.64 and the op-31 wide-binary group
  MUL64/DIV64/REM64/MIN64/MAX64 (register pairs, aligned even bases, low word
  first) plus class-7 immediate forms;
* wraparound/carry/borrow, bitwise results, shift counts 0/31/32/63/64/65/
  127, signed and unsigned compares, selects, widen/extend/negate/not,
  multiply extremes, divide/remainder signs/truncation and deterministic
  divide-by-zero/INT64_MIN/-1 cases, min/max, immediates, R0 pair behaviour,
  uniform-pair/scalar operands, predicated and divergent execution;
* raw illegal encodings (odd/misaligned pairs, predicate and reserved fields)
  fault with ILLEGAL_INSTRUCTION (code 1) in both models.

Every successful kernel dumps the whole result region and requires the RTL
words to match the emulator word for word.  Faulting kernels compare the ISA
fault code.

Usage (after ``scripts/build_sim.sh``)::

    python3 tests/run_alu64_sim.py
    python3 tests/run_alu64_sim.py --sim build/obj_dir/aurora_sim
    python3 tests/run_alu64_sim.py --skip-if-missing    # CTest skip (77)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler, emu, isa  # noqa: E402

REGION_BASE = 0x2000
REGION_SIZE = 0x1000
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
FAULT_RE = re.compile(r"fault: code=(\d+)")


def mov32(reg: str, value: int) -> str:
    value &= 0xFFFFFFFF
    if value <= 0x1FFFF:
        return f"    MOV {reg}, 0x{value:x}\n"
    return (f"    MOV {reg}, 0x{(value >> 16) & 0xFFFF:x}\n"
            f"    SHL {reg}, {reg}, 16\n"
            f"    IADD {reg}, {reg}, 0x{value & 0xFFFF:x}\n")


def mov64(lo_reg: int, value: int) -> str:
    value &= (1 << 64) - 1
    return (mov32(f"R{lo_reg}", value & 0xFFFFFFFF) +
            mov32(f"R{lo_reg + 1}", value >> 32))


def store_pair(offset: int, lo_reg: int) -> str:
    return (f"    STG [R20+0x{offset:x}], R{lo_reg}\n"
            f"    STG [R20+0x{offset + 4:x}], R{lo_reg + 1}\n")


def store_word(offset: int, reg: str = "R28") -> str:
    return f"    STG [R20+0x{offset:x}], {reg}\n"


def arithmetic_source() -> str:
    lines = [
        "; alu64 directed arithmetic / bitwise / shifts / compare / select",
        "    .isa v2",
        "    .text",
        "    .kernel alu64_arith",
        "    MOV R20, 0x2000",
        "    MOV R21, 0",
    ]
    off = 0

    def emit_pair(*insts: str, lo_reg: int = 18) -> None:
        nonlocal off
        lines.extend("    " + s for s in insts)
        lines.append(store_pair(off, lo_reg))
        off += 8

    def emit_word(*insts: str, reg: str = "R28") -> None:
        nonlocal off
        lines.extend("    " + s for s in insts)
        lines.append(store_word(off, reg))
        off += 4

    lines += [
        "    ; initial operands",
        mov64(4, 0xFFFFFFFFFFFFFFFF).rstrip("\n"),
        mov64(6, 0x0000000000000001).rstrip("\n"),
        mov64(8, 0x8000000000000000).rstrip("\n"),
        mov64(10, 0x7FFFFFFFFFFFFFFF).rstrip("\n"),
        mov64(12, 0x0123456789ABCDEF).rstrip("\n"),
        mov64(14, 0xFEDCBA9876543210).rstrip("\n"),
    ]
    # Wrap/carry/borrow.
    emit_pair("IADD64 R18, R4, R6", lo_reg=18)
    emit_pair("ISUB64 R22, R4, R6", lo_reg=22)
    emit_pair("ISUB64 R24, R6, R4", lo_reg=24)
    emit_pair("IADD64 R26, R8, R8", lo_reg=26)
    emit_pair("ISUB64 R16, R6, R8", lo_reg=16)

    # IMAD.WIDE signed 32x32 + 64-bit accumulator, positive/negative/wrap.
    lines += [
        mov32("R1", 0xFFFFFFFE).rstrip("\n"),
        mov32("R2", 3).rstrip("\n"),
        mov64(6, 1).rstrip("\n"),
    ]
    emit_pair("IMAD.WIDE R18, R1, R2, R6", lo_reg=18)
    lines += [
        mov32("R1", 0x80000000).rstrip("\n"),
        mov32("R2", 0x80000000).rstrip("\n"),
        mov64(6, 0xFFFFFFFFFFFFFFFF).rstrip("\n"),
    ]
    emit_pair("IMAD.WIDE R18, R1, R2, R6", lo_reg=18)

    # Bitwise.
    emit_pair("AND64 R18, R12, R14", lo_reg=18)
    emit_pair("OR64 R18, R12, R14", lo_reg=18)
    emit_pair("XOR64 R18, R12, R14", lo_reg=18)

    # Shifts: 0, 31, 32, 63, 64, 65, 127 (modulo-64 semantics).
    for cnt in (0, 31, 32, 63, 64, 65, 127):
        lines.append(mov32("R1", cnt).rstrip("\n"))
        emit_pair("SHL64 R18, R12, R1", lo_reg=18)
    for cnt in (0, 31, 32, 63, 64, 65):
        lines.append(mov32("R1", cnt).rstrip("\n"))
        emit_pair("SHR64 R18, R8, R1", lo_reg=18)
    for cnt in (0, 1, 31, 32, 63, 64):
        lines.append(mov32("R1", cnt).rstrip("\n"))
        emit_pair("SAR64 R18, R8, R1", lo_reg=18)

    # Widen / narrow / copy / LEA.64.
    lines += [
        mov32("R1", 0x80000000).rstrip("\n"),
        mov32("R2", 0x7FFFFFFF).rstrip("\n"),
    ]
    emit_pair("SEXT64 R18, R1", lo_reg=18)
    emit_pair("SEXT64 R18, R2", lo_reg=18)
    emit_pair("ZEXT64 R18, R1", lo_reg=18)
    emit_pair("MOV64 R18, R14", lo_reg=18)
    lines += [
        mov32("R1", 0xFFFFFFFF).rstrip("\n"),
    ]
    emit_pair("LEA.64 R18, R12, R1", lo_reg=18)
    lines += [mov32("R1", 0x80000000).rstrip("\n")]
    emit_pair("LEA.64 R18, R14, R1", lo_reg=18)

    # Signed and unsigned compares (0x8000... vs 0x7fff...).
    compare_ops = (
        "SETP.NE64", "SETP.LT64", "SETP.LE64", "SETP.GT64", "SETP.GE64",
        "SETP.LT64.U64", "SETP.LE64.U64", "SETP.GT64.U64", "SETP.GE64.U64",
    )
    for op in compare_ops:
        lines += [
            f"    {op} P0, R8, R10",
            "    MOV R28, 0",
            "    @P0 MOV R28, 1",
        ]
        lines.append(store_word(off, "R28"))
        off += 4
    lines += [
        "    SETP.EQ64 P1, R12, R12",
        "    MOV R28, 0",
        "    @P1 MOV R28, 1",
    ]
    lines.append(store_word(off, "R28")); off += 4
    lines += [
        "    SETP.EQ64 P1, R12, R14",
        "    MOV R28, 0",
        "    @P1 MOV R28, 1",
    ]
    lines.append(store_word(off, "R28")); off += 4

    # SEL64 both ways.
    lines.append("    SETP.LT64.S64 P2, R8, R10")
    emit_pair("SEL64 R18, R8, R10, P2", lo_reg=18)
    emit_pair("SEL64 R18, R10, R8, P0", lo_reg=18)

    # Uniform pair / scalar operands.
    lines += [
        "    MOV.U UR4, 0x1111",
        "    MOV.U UR5, 0x2222",
    ]
    lines.append(mov64(6, 0x00000000000000FF).rstrip("\n"))
    emit_pair("AND64 R18, UR4, R6", lo_reg=18)
    lines.append(mov32("R1", 0x1234).rstrip("\n"))
    emit_pair("SHL64 R18, R12, UR4", lo_reg=18)
    emit_pair("SEXT64 R18, UR4", lo_reg=18)

    # R0 is hardwired zero: reading pair R0:R1 low word is 0 and writing a
    # pair based at R0 updates only R1 with the high word.
    lines += [
        mov32("R1", 0x89ABCDEF).rstrip("\n"),
        "    MOV64 R18, R0",
    ]
    lines.append(store_pair(off, 18)); off += 8
    lines.append("    MOV R1, 0")
    lines.append("    MOV64 R0, R12")
    lines.append(store_word(off, "R1")); off += 4

    lines.append("    EXIT")
    return "\n".join(lines) + "\n"


def wide_source() -> str:
    """Directed 64-bit multiply/divide/remainder/min/max/negate/not and
    class-7 immediate forms (docs/16-aisa-v2.md §9.9)."""
    M = (1 << 64) - 1
    MIN = 1 << 63
    MAX = (1 << 63) - 1
    lines = [
        "; alu64 wide binary / minmax / negate / not / immediates / uniform",
        "    .isa v2",
        "    .text",
        "    .kernel alu64_wide",
        "    MOV R20, 0x2000",
        "    MOV R21, 0",
    ]
    off = 0

    def set_pair(lo_reg: int, value: int) -> None:
        lines.extend(mov64(lo_reg, value).rstrip("\n").split("\n"))

    def emit_pair(*insts: str, lo_reg: int = 18) -> None:
        nonlocal off
        lines.extend("    " + x for x in insts)
        lines.append(store_pair(off, lo_reg))
        off += 8

    def pair_op(text: str, a: int, b: int) -> None:
        set_pair(4, a)
        set_pair(6, b)
        emit_pair(text)

    for op in ("MUL64", "MUL64.U64"):
        for a, b in ((MIN, MIN), (MIN, M), (MAX, MAX), (M, M),
                     (0, M), (0x0000000100000002, 0x0000000100000003),
                     (0xFFFFFFFF00000000, 0x0000000100000000)):
            pair_op(f"{op} R18, R4, R6", a, b)

    div_cases = [(7, 3), (M, 3), (7, M), (M, M),
                 (MIN, M), (MIN, 1), (0, M), (MIN, 0), (M, 0),
                 (MAX, 3)]
    for a, b in div_cases:
        pair_op("DIV64 R18, R4, R6", a, b)
        pair_op("REM64 R18, R4, R6", a, b)
    for a, b in ((M, 2), (MIN, 3), (12345, 100), (M, 0), (0, 0)):
        pair_op("DIV64.U64 R18, R4, R6", a, b)
        pair_op("REM64.U64 R18, R4, R6", a, b)

    for op in ("MIN64", "MIN64.U64", "MAX64", "MAX64.U64"):
        pair_op(f"{op} R18, R4, R6", MIN, MAX)
        pair_op(f"{op} R18, R4, R6", M, 5)

    for op, a in (("NEG64", 1), ("NEG64", MIN), ("NEG64", 0),
                  ("NOT64", 0), ("NOT64", 0x0123456789ABCDEF),
                  ("NOT64", M)):
        set_pair(4, a)
        emit_pair(f"{op} R18, R4")

    a = 0x8521FEDCBA987654
    imm_cases = (
        "AND64 R18, R4, -1", "OR64 R18, R4, 0x1234",
        "XOR64 R18, R4, -12345", "SHL64 R18, R4, 33",
        "SHR64 R18, R4, 4", "SAR64 R18, R4, 7",
        "MUL64 R18, R4, -7", "MUL64.U64 R18, R4, 131071",
        "DIV64 R18, R4, -3", "DIV64.U64 R18, R4, 5",
        "REM64 R18, R4, -3", "REM64.U64 R18, R4, 5",
        "MIN64 R18, R4, -100", "MAX64.U64 R18, R4, -1",
    )
    set_pair(4, a)
    for inst in imm_cases:
        emit_pair(inst)
    # Negative immediate payloads in shifts / divisions.
    set_pair(4, M)
    for inst in ("SHL64 R18, R4, 1", "SAR64 R18, R4, 1",
                 "SHR64 R18, R4, 63", "DIV64 R18, R4, -3",
                 "REM64 R18, R4, -3"):
        emit_pair(inst)

    # Uniform pair source (UR4:UR5) and scalar shift count (UR4).
    lines += [
        "    MOV.U UR4, 0x1111",
        "    MOV.U UR5, 0x2222",
        "    MOV.U UR6, 37",
    ]
    set_pair(4, 0x0000000100000002)
    emit_pair("MUL64 R18, R4, UR4")
    emit_pair("DIV64.U64 R18, R4, UR4")
    emit_pair("MIN64.U64 R18, R4, UR4")
    emit_pair("MAX64 R18, R4, UR4")
    emit_pair("SHL64 R18, R4, UR6")
    emit_pair("NEG64 R18, UR4")
    emit_pair("NOT64 R18, UR4")

    # Predication: inactive lanes (block=1 here) leave the destination pair
    # untouched, even for the multi-cycle divide/remainder ops.
    lines += [
        "    SETP.EQ P0, R0, R0",
        "    MOV R18, 0x1234",
        "    MOV R19, 0x5678",
    ]
    set_pair(6, M)
    emit_pair("@!P0 DIV64 R18, R4, R6")
    emit_pair("@P0 MUL64 R18, R4, R6")
    emit_pair("@P0 DIV64.U64 R18, R4, R6")
    emit_pair("@!P0 REM64 R18, R4, R6")
    emit_pair("@P0 NEG64 R18, R4")
    emit_pair("@!P0 NOT64 R18, R4")
    lines.append("    EXIT")
    return "\n".join(lines) + "\n"


def divergence_source() -> str:
    return f"""; alu64 predication / divergence / reconvergence (block 32)
    .isa v2
    .text
    .kernel alu64_div
    S2R R1, %laneid
    SHL R29, R1, 6
    MOV R20, 0x2000
    IADD R20, R20, R29
    MOV R21, 0

    IADD R4, R1, 1
    MOV R5, 0x100
    IADD R5, R5, R1
    MOV R6, 0x10
    MOV R7, 0
{mov32("R8", 0xAAAA5555)}{mov32("R9", 0xBBBBCCCC)}
    AND R2, R1, 1
    SETP.EQ P0, R2, 0
    BSSY join
    @P0 BRA even_path
    MOV R6, 0x20
    MOV R7, 0
    IADD64 R12, R4, R6
    BRA join
even_path:
    MOV R6, 0x30
    MOV R7, 0
    ISUB64 R12, R4, R6
join:
    BSYNC

    @P0 AND64 R8, R4, R6
    @!P0 OR64 R8, R4, R6
    XOR64 R14, R12, R8
    SETP.LT64.S64 P1, R12, R8
    SEL64 R16, R12, R8, P1
    SHR64 R18, R16, R1
    SETP.GT64.U64 P2, R12, R8
    SEXT64 R22, R1
    ZEXT64 R24, R1

    ; Predicated/divergent 64-bit multiply/divide/remainder/min/max/neg/not.
    SETP.GT64.U64 P3, R12, R8
    @P3 MUL64 R14, R12, R6
    @!P3 REM64 R14, R12, R6
    @P0 NEG64 R16, R16
    @!P0 NOT64 R16, R16
    @P1 DIV64 R18, R16, R6
    @!P1 MIN64 R18, R16, R12
    MAX64 R22, R12, R8
    MUL64 R24, R4, R6

    STG [R20+0x00], R12
    STG [R20+0x04], R13
    STG [R20+0x08], R8
    STG [R20+0x0c], R9
    STG [R20+0x10], R14
    STG [R20+0x14], R15
    STG [R20+0x18], R16
    STG [R20+0x1c], R17
    STG [R20+0x20], R18
    STG [R20+0x24], R19
    STG [R20+0x28], R22
    STG [R20+0x2c], R23
    STG [R20+0x30], R24
    STG [R20+0x34], R25
    P2R R28, P0
    STG [R20+0x38], R28
    P2R R28, P1
    STG [R20+0x3c], R28
    P2R R28, P2
    STG [R20+0x40], R28
    S2R R28, %lanemask
    STG [R20+0x44], R28
    EXIT
"""


def assemble_file(src: str, build: str, name: str) -> tuple[assembler.AssembledProgram, str]:
    path = os.path.join(build, name + ".s")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src)
    program = assembler.assemble_file(path)
    image = os.path.join(build, name + ".img")
    with open(image, "wb") as fh:
        fh.write(program.image())
    return program, image


def run_sim(sim: str, image: str, block: int, dump: str, trace: str,
            max_cycles: int) -> dict:
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--max-cycles", str(max_cycles), "--dump", dump,
           "--dump-addr", hex(REGION_BASE), "--dump-size", hex(REGION_SIZE),
           "--perf-trace", trace]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {image}: simulator exited {proc.returncode}")
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit("FAIL could not parse simulator cycle/status line")
    status = int(m.group(2), 16)
    if status & 0x2 == 0 or status & 0x4:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL kernel status=0x{status:x}")
    data = open(dump, "rb").read()
    if len(data) != REGION_SIZE:
        raise SystemExit(f"FAIL dump size {len(data)} != {REGION_SIZE}")
    metrics = {}
    if os.path.exists(trace):
        with open(trace, encoding="utf-8") as fh:
            metrics = json.load(fh).get("metrics", {})
    return {"cycles": int(m.group(1)), "dump": data, "metrics": metrics,
            "log": out}


def run_fault(sim: str, image: str, max_cycles: int) -> int:
    cmd = [sim, "--image", image, "--grid", "1", "--block", "1",
           "--max-cycles", str(max_cycles)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit("FAIL fault vector produced no status line")
    status = int(m.group(2), 16)
    if not (status & 0x4):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL expected fault status, got 0x{status:x}")
    fm = FAULT_RE.search(out)
    if not fm:
        sys.stderr.write(out)
        raise SystemExit("FAIL fault line missing ISA code")
    return int(fm.group(1))


def check_emulator(name: str, program, block: int, dump: bytes) -> None:
    reference = emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                        memory=bytearray(0x10000))
    if not reference.ok:
        raise SystemExit(f"FAIL {name}: emulator faulted: {reference.fault}")
    for off in range(0, REGION_SIZE, 4):
        got = int.from_bytes(dump[off:off + 4], "little")
        want = int.from_bytes(reference.memory[REGION_BASE + off:
                                             REGION_BASE + off + 4], "little")
        if got != want:
            raise SystemExit(
                f"FAIL {name}: RTL/emulator mismatch at "
                f"0x{REGION_BASE + off:04x}: RTL 0x{got:08x} != "
                f"emulator 0x{want:08x}")


def bad_encodings() -> list[tuple[str, isa.Instruction]]:
    I = isa.Instruction
    S = isa.CLS_SYS
    A = isa.CLS_ALU
    return [
        ("iadd64 rd odd", I(cls=A, op=26, rd=5, ra=4, rb=6)),
        ("iadd64 ra odd", I(cls=A, op=26, rd=4, ra=5, rb=6)),
        ("isub64 rb odd", I(cls=A, op=27, rd=4, ra=4, rb=7)),
        ("setp.eq64 ra odd", I(cls=A, op=28, ra=4, rb=7)),
        ("setp.eq64 rd out of range", I(cls=A, op=28, rd=8, ra=4, rb=6)),
        ("imad.wide rc odd", I(cls=A, op=25, rd=4, ra=1, rb=2, rc=5)),
        ("imad.wide rd_uni", I(cls=A, op=25, rd_uni=True, rd=4, ra=1, rb=2,
                              rc=6)),
        ("iadd64 imm form", I(cls=A, op=26 | isa.OP_IMM_FORM, rd=4, ra=4,
                             rb=6)),
        ("and64 rd odd", I(cls=S, op=21, rd=5, ra=4, rb=6)),
        ("or64 rb odd", I(cls=S, op=22, rd=4, ra=4, rb=7)),
        ("xor64 ra odd", I(cls=S, op=23, rd=4, ra=5, rb=6)),
        ("shl64 ra odd", I(cls=S, op=24, rd=4, ra=5, rb=6)),
        ("shr64 rd_uni", I(cls=S, op=25, rd_uni=True, rd=4, ra=4, rb=6)),
        ("sar64 rc nonzero", I(cls=S, op=26, rd=4, ra=4, rb=6, rc=1)),
        ("setp64 ra odd", I(cls=S, op=27, rd=0, ra=4, rb=5)),
        ("setp64 typ reserved", I(cls=S, op=27, rd=0, ra=4, rb=6, typ=2)),
        ("setp64 selector reserved", I(cls=S, op=27, rd=0, ra=4, rb=6,
                                       imm18=5)),
        ("setp64 selector upper", I(cls=S, op=27, rd=0, ra=4, rb=6, imm18=8)),
        ("setp64 rd out of range", I(cls=S, op=27, rd=8, ra=4, rb=6)),
        ("sel64 pe", I(cls=S, op=28, rd=4, ra=4, rb=6, pe=True, pred=0)),
        ("sel64 pi", I(cls=S, op=28, rd=4, ra=4, rb=6, pi=True, pred=0)),
        ("sel64 rd odd", I(cls=S, op=28, rd=5, ra=4, rb=6)),
        ("sext64 rb nonzero", I(cls=S, op=29, rd=4, ra=1, rb=2)),
        ("sext64 rb_uni", I(cls=S, op=29, rd=4, ra=1, rb_uni=True)),
        ("zext64 selector reserved", I(cls=S, op=29, rd=4, ra=1, imm18=2)),
        ("ext64 ra uniform out of range", I(cls=S, op=29, rd=4, ra=16,
                                            ra_uni=True)),
        ("mov64 ra odd", I(cls=S, op=30, rd=4, ra=5)),
        ("lea64 rd odd", I(cls=S, op=4, rd=4, ra=5, rb=1)),
        ("lea64 rb uniform out of range", I(cls=S, op=4, rd=4, ra=6, rb=16,
                                            rb_uni=True)),
        ("and64 sat", I(cls=S, op=21, rd=4, ra=4, rb=6, sat=True)),
        ("and64 abs_a", I(cls=S, op=21, rd=4, ra=4, rb=6, abs_a=True)),
        ("and64 rc nonzero", I(cls=S, op=21, rd=4, ra=4, rb=6, rc=1)),
        ("and64 imm18 nonzero", I(cls=S, op=21, rd=4, ra=4, rb=6, imm18=1)),
        ("mov64 ra uniform out of range", I(cls=S, op=30, rd=4, ra=16,
                                            ra_uni=True)),
        ("sys op31 reserved selector 5", I(cls=S, op=31, rd=4, ra=4, rb=6,
                                            rc=5)),
        ("sys op31 reserved selector 0x15", I(cls=S, op=31, rd=4, ra=4,
                                              rb=6, rc=0x15)),
        ("mul64 rd odd", I(cls=S, op=31, rd=5, ra=4, rb=6, rc=0)),
        ("div64 ra odd", I(cls=S, op=31, rd=4, ra=5, rb=6, rc=1)),
        ("rem64 rb odd", I(cls=S, op=31, rd=4, ra=4, rb=7, rc=2)),
        ("min64 typ reserved", I(cls=S, op=31, rd=4, ra=4, rb=6, rc=3,
                                 typ=2)),
        ("max64 reg imm18 nonzero", I(cls=S, op=31, rd=4, ra=4, rb=6,
                                      rc=4, imm18=1)),
        ("mul64 imm rb nonzero", I(cls=S, op=31, rd=4, ra=4, rb=6,
                                   rc=0x10)),
        ("div64 imm rb_uni", I(cls=S, op=31, rd=4, ra=4, rb_uni=True,
                               rc=0x11)),
        ("rem64 imm typ reserved", I(cls=S, op=31, rd=4, ra=4, rc=0x12,
                                     typ=4)),
        ("wide64 rd_uni", I(cls=S, op=31, rd_uni=True, rd=4, ra=4, rb=6,
                            rc=0)),
        ("wide64 sat", I(cls=S, op=31, rd=4, ra=4, rb=6, rc=0, sat=True)),
        ("neg64 ra odd", I(cls=S, op=29, rd=4, ra=5, imm18=2)),
        ("not64 rd odd", I(cls=S, op=29, rd=5, ra=4, imm18=3)),
        ("ext64 selector reserved", I(cls=S, op=29, rd=4, ra=4, imm18=4)),
        ("neg64 rb nonzero", I(cls=S, op=29, rd=4, ra=4, rb=1, imm18=2)),
        ("and64 imm rb nonzero", I(cls=S, op=21 | isa.OP_IMM_FORM, rd=4,
                                   ra=4, rb=6, imm18=1)),
        ("xor64 imm rb_uni", I(cls=S, op=23 | isa.OP_IMM_FORM, rd=4, ra=4,
                               rb_uni=True, imm18=1)),
        ("sar64 imm typ nonzero", I(cls=S, op=26 | isa.OP_IMM_FORM, rd=4,
                                    ra=4, typ=1, imm18=1)),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--max-cycles", default="400000")
    ap.add_argument("--skip-if-missing", action="store_true",
                    help="return 77 when the simulator is absent (CTest)")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP alu64 RTL differential: simulator not found at {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build", "alu64-regression")
    os.makedirs(build, exist_ok=True)

    total_cycles = 0
    for name, source, block in (
            ("alu64_arith", arithmetic_source(), 1),
            ("alu64_wide", wide_source(), 1),
            ("alu64_div", divergence_source(), 32)):
        program, image = assemble_file(source, build, name)
        results = run_sim(args.sim, image, block,
                          os.path.join(build, name + ".out"),
                          os.path.join(build, name + "_perf.json"),
                          int(args.max_cycles))
        check_emulator(name, program, block, results["dump"])
        sys_insts = int(results["metrics"].get("smsp__inst_executed_op_sys", 0))
        total_cycles += results["cycles"]
        print(f"ok   {name}: {len(program.text_words)} instructions, "
              f"{REGION_SIZE // 4} words match, RTL cycles={results['cycles']} "
              f"(SYS insts={sys_insts})")

    # Raw illegal encodings: both models must report ILLEGAL_INSTRUCTION (1).
    exit_info = isa.lookup_mnemonic("EXIT")
    exit_word = isa.encode(isa.Instruction(cls=isa.CLS_CTRL, op=exit_info.op))
    faults = 0
    for label, inst in bad_encodings():
        word = isa.encode(inst)
        ref = emu.run([word, exit_word], block=(1, 1, 1),
                      memory=bytearray(0x1000), max_steps=4)
        if ref.ok or ref.fault.code != 1:
            raise SystemExit(f"FAIL {label}: emulator did not fault code 1 "
                             f"({ref.fault})")
        image = os.path.join(build, "fault.img")
        with open(image, "wb") as fh:
            fh.write(word.to_bytes(8, "little") +
                     exit_word.to_bytes(8, "little"))
        rtl_code = run_fault(args.sim, image, int(args.max_cycles))
        if rtl_code != 1:
            raise SystemExit(f"FAIL {label}: RTL fault code {rtl_code} != 1")
        faults += 1
    print(f"ok   illegal-encodings: {faults}/{faults} fault code 1 in emulator "
          f"and RTL")
    print(f"\nPASS alu64 RTL differential: 3 programs, {faults} illegal "
          f"encodings, {REGION_SIZE // 4} words match, {total_cycles} RTL "
          f"cycles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
