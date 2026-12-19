#!/usr/bin/env python3
"""Directed differential for bounded 64-bit global atomics: emulator vs RTL.

Covers docs/01-isa.md §6 and docs/03-memory-model.md §5/§6:

* all eight global 64-bit atomic selectors (ATOM/RED ADD/MIN/MAX/AND/OR/XOR/
  EXCH/CAS, with signed `.S64` and unsigned `.U64` MIN/MAX) on naturally
  aligned storage, little-endian word-pair operands and old-value pairs;
* shared-memory 64-bit ATOMS with all selectors, signed/unsigned MIN/MAX,
  dynamic shared index, 32-lane contention and LDS.64/STS.64 round-trips;
* 32-lane global contention (RTL serialises active lanes in order, matching
  the reference emulator), predication (inactive misaligned lanes do not
  fault), divergent BSSY/BSYNC paths touching separate atomics, and 64-bit
  memory reads back through LDG.U64;
* misaligned global/shared address faults (code 2), 16-byte atomics, invalid
  pairs/selectors and malformed register pairs (code 1) in both models.

Usage (after ``scripts/build_sim.sh``)::

    python3 tests/run_atomic64_sim.py
    python3 tests/run_atomic64_sim.py --sim build/obj_dir/aurora_sim
    python3 tests/run_atomic64_sim.py --skip-if-missing    # CTest skip (77)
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

CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
FAULT_RE = re.compile(r"fault: code=(\d+)")
M64 = (1 << 64) - 1


def emit_qwords(lines: list[str], values: list[int]) -> None:
    for i in range(0, len(values), 2):
        words = []
        for value in values[i:i + 2]:
            value &= M64
            words.append(f"0x{value & 0xFFFFFFFF:08x}")
            words.append(f"0x{(value >> 32) & 0xFFFFFFFF:08x}")
        lines.append("    .word " + ", ".join(words))


def direct_source() -> str:
    lines = [
        "; atomic64 directed G2.9 contract",
        "    .isa v2",
        "    .text",
        "    .kernel atomic64_direct",
        "    S2R R1, %tid.x",
        "    SHL R2, R1, 3",
        "    MOV R10, 0x1000",
        "    MOV R11, 0",
        "    MOV R20, 0x2000",
        "    MOV R21, 0",
        "    LEA.64 R22, R20, R2       ; out + lane*8",
        "    ; --- ADD: all lanes add 1 to 0x0000000100000000 ---",
        "    MOV R6, 1",
        "    MOV R7, 0",
        "    ATOM.ADD.U64 R4, [R10], R6",
        "    STG.U64 [R22], R4",
        "    ; --- CAS: first lane succeeds, rest fail ---",
        "    MOV R6, 3",
        "    MOV R7, 4",
        "    MOV R8, 1",
        "    MOV R9, 2",
        "    MOV R12, 0x1008",
        "    MOV R13, 0",
        "    ATOM.CAS.U64 R4, [R12], R6, R8",
        "    STG.U64 [R22+0x100], R4",
        "    ; --- EXCH: per-lane distinct pair ---",
        "    IADD R6, R1, 0x1000",
        "    IADD R7, R1, 1",
        "    MOV R12, 0x1010",
        "    MOV R13, 0",
        "    ATOM.EXCH.U64 R4, [R12], R6",
        "    STG.U64 [R22+0x200], R4",
        "    ; --- RED.ADD: 32 * 0x0000000100000001 ---",
        "    MOV R6, 1",
        "    MOV R7, 1",
        "    MOV R12, 0x1018",
        "    MOV R13, 0",
        "    RED.ADD.U64 [R12], R6",
        "    ; --- predicated even lanes only; odd address would be misaligned ---",
        "    AND R3, R1, 1",
        "    SETP.EQ.U32 P0, R3, 0",
        "    SHL R14, R3, 2",
        "    MOV R12, 0x1020",
        "    MOV R13, 0",
        "    LEA.64 R16, R12, R14",
        "    MOV R6, 1",
        "    MOV R7, 0",
        "    @P0 ATOM.ADD.U64 R4, [R16], R6",
        "    @P0 STG.U64 [R22+0x300], R4",
        "    ; --- divergent branch touching separate atomics ---",
        "    MOV R12, 0x1028",
        "    MOV R13, 0",
        "    MOV R14, 0x1030",
        "    MOV R15, 0",
        "    MOV R6, 1",
        "    MOV R7, 0",
        "    BSSY join",
        "    @P0 BRA even_path",
        "    ATOM.ADD.U64 R4, [R14], R6",
        "    STG.U64 [R22+0x400], R4",
        "    BRA join",
        "even_path:",
        "    ATOM.ADD.U64 R4, [R12], R6",
        "    STG.U64 [R22+0x400], R4",
        "join:",
        "    BSYNC",
        "    ; --- RED.EXCH (no return) on 0x1038 ---",
        "    MOV R6, 0x55",
        "    MOV R7, 0x66",
        "    MOV R12, 0x1038",
        "    MOV R13, 0",
        "    RED.EXCH.U64 [R12], R6",
        "    ; read finals back into the dump window",
        "    MOV R24, 0x2500",
        "    MOV R25, 0",
        "    LDG.U64 R4, [R10]",
        "    STG.U64 [R24+0x00], R4",
        "    LDG.U64 R4, [R10+8]",
        "    STG.U64 [R24+0x08], R4",
        "    LDG.U64 R4, [R10+16]",
        "    STG.U64 [R24+0x10], R4",
        "    LDG.U64 R4, [R10+24]",
        "    STG.U64 [R24+0x18], R4",
        "    LDG.U64 R4, [R10+32]",
        "    STG.U64 [R24+0x20], R4",
        "    LDG.U64 R4, [R10+40]",
        "    STG.U64 [R24+0x28], R4",
        "    LDG.U64 R4, [R10+48]",
        "    STG.U64 [R24+0x30], R4",
        "    LDG.U64 R4, [R10+56]",
        "    STG.U64 [R24+0x38], R4",
        "    EXIT",
        "    .data",
        "    .org 0x1000",
        "    ; ADD init, CAS init, EXCH init, RED init, pred init, even/odd/redx init",
    ]
    emit_qwords(lines, [
        0x0000000100000000,
        0x0000000200000001,
        0x00000000AAAA5555,
        0,
        0,
        0,
        0,
        0,
    ])
    lines.append("    .org 0x2000")
    emit_qwords(lines, [0xDEADBEEFCAFEBABE] * 128)
    lines.append("    .org 0x2400")
    emit_qwords(lines, [0] * 8)
    return "\n".join(lines) + "\n"


def selectors_source() -> str:
    init = [
        0x00000000FFFF00FF, 0x0011000000002200, 0xAAAABBBBCCCCDDDD, 5,
        (1 << 64) - 2, (1 << 64) - 2, (1 << 64) - 2,
        0x1122334455667788, 0x0000000100000002, 0xF0F0F0F00F0F0F0F,
        0x0000000000000010, 0x00FF00FF00FF00FF, 0x0000000200000001,
        0x0000000200000001,
    ]
    operands = [
        0x000000000F0F0F0F, 0x0000330044000000, 0xFFFF00000F0FF0F0,
        3, 5, 5, 5,
        0x0000000100000000, 0x0000FFFF00000003, 0x0F0F0F0F0F0F0F0F,
        0x0000000000000001, 0x0000000000000001,
        0x00000000ABCDEF00, 0x0000000200000001, 0x0000000000000000, 5,
    ]
    lines = [
        "; all-selector global 64-bit atomics (ATOM/RED, signed/unsigned)",
        "    .isa v2",
        "    .text",
        "    .kernel atomic64_selectors",
        "    MOV R30, 0x1100",
        "    MOV R31, 0",
        "    MOV R20, 0x2000",
        "    MOV R21, 0",
        "    MOV R10, 0x1000",
        "    MOV R11, 0",
    ]
    ops = [
        ("ATOM.AND.U64", 0, True), ("ATOM.OR.U64", 1, True),
        ("ATOM.XOR.U64", 2, True), ("ATOM.MIN.U64", 3, True),
        ("ATOM.MAX.U64", 4, True), ("ATOM.MIN.S64", 5, True),
        ("ATOM.MAX.S64", 6, True),
        ("RED.MIN.U64", 7, False), ("RED.MAX.U64", 8, False),
        ("RED.AND.U64", 9, False), ("RED.OR.U64", 10, False),
        ("RED.XOR.U64", 11, False),
    ]
    for i, (op, operand_idx, has_rd) in enumerate(ops):
        lines.append(f"    LDG.U64 R6, [R30+{8 * operand_idx}]")
        if has_rd:
            lines.append(f"    {op} R4, [R10], R6")
            lines.append(f"    STG.U64 [R20+{8 * i}], R4")
        else:
            lines.append(f"    {op} [R10], R6")
        if i + 1 < len(ops) + 2:
            lines.append("    IADD R10, R10, 8")
    # RED.CAS success at word12 (compare matches) and failure at word13.
    lines += [
        "    LDG.U64 R6, [R30+96]",
        "    LDG.U64 R8, [R30+104]",
        "    RED.CAS.U64 [R10], R6, R8",
        "    IADD R10, R10, 8",
        "    LDG.U64 R6, [R30+112]",
        "    LDG.U64 R8, [R30+120]",
        "    RED.CAS.U64 [R10], R6, R8",
        "    EXIT",
        "    .data",
        "    .org 0x1000",
    ]
    emit_qwords(lines, init)
    lines.append("    .org 0x1100")
    emit_qwords(lines, operands)
    return "\n".join(lines) + "\n"


def shared_source() -> str:
    init = [
        10, (1 << 64) - 2, (1 << 64) - 2, 0x00000000FFFF00FF,
        0x0000000000001000, 0x00000000000000FF, 0x0000000200000001,
        0x0000000200000001,
    ]
    operands = [
        1, 5, 5, 0x000000000F0F0F0F, 0x0000000000000001,
        0x0000000000000001, 0x00000000ABCDEF00, 0x0000000200000001,
        0x0000000000000000, 5,
    ]
    lines = [
        "; shared 64-bit ATOMS (all selectors, signed MIN/MAX, contention)",
        "    .isa v2",
        "    .text",
        "    .kernel shared64_atomics",
        "    S2R R1, %tid.x",
        "    SETP.EQ.U32 P0, R1, 0",
        "    MOV R2, 0x0",
        "    MOV R20, 0x3000",
        "    MOV R21, 0",
    ]
    for i in range(8):
        lines.append(f"    LDG.U64 R6, [R20+{8 * i}]")
        lines.append(f"    @P0 STS.64 [R2+0x{8 * (i + 1):02x}], R6")
    lines += [
        "    BAR.SYNC",
        "    MOV R3, 0x08",
        "    LDG.U64 R6, [R20+64]",
        "    @P0 ATOMS.ADD.U64 R4, [R3], R6",
        "    MOV R8, 0x10",
        "    LDG.U64 R6, [R20+72]",
        "    @P0 ATOMS.MIN.S64 R4, [R8], R6",
        "    MOV R9, 0x18",
        "    LDG.U64 R6, [R20+80]",
        "    @P0 ATOMS.MAX.S64 R4, [R9], R6",
        "    MOV R10, 0x20",
        "    LDG.U64 R6, [R20+88]",
        "    @P0 ATOMS.AND.U64 R4, [R10], R6",
        "    MOV R11, 0x28",
        "    LDG.U64 R6, [R20+96]",
        "    @P0 ATOMS.OR.U64 R4, [R11], R6",
        "    MOV R12, 0x30",
        "    LDG.U64 R6, [R20+104]",
        "    @P0 ATOMS.XOR.U64 R4, [R12], R6",
        "    MOV R13, 0x38",
        "    LDG.U64 R6, [R20+112]",
        "    LDG.U64 R8, [R20+120]",
        "    @P0 ATOMS.CAS.U64 R4, [R13], R6, R8",
        "    MOV R14, 0x40",
        "    LDG.U64 R6, [R20+128]",
        "    LDG.U64 R8, [R20+136]",
        "    @P0 ATOMS.CAS.U64 R4, [R14], R6, R8",
        "    SHL R15, R1, 3",
        "    MOV R16, 0x80",
        "    MOV R6, 1",
        "    MOV R7, 0",
        "    ATOMS.ADD.U64 R4, [R16], R6",
        "    MOV R22, 0x2000",
        "    MOV R23, 0",
        "    LEA.64 R24, R22, R15",
        "    STG.U64 [R24], R4",
        "    BAR.SYNC",
        "    MOV R2, 0x0",
        "    MOV R22, 0x2100",
        "    MOV R23, 0",
    ]
    for i in range(9):
        off = 8 if i < 8 else 0x80
        lines += [
            f"    LDS.64 R4, [R2+0x{off:02x}]",
            f"    STG.U64 [R22+{8 * i}], R4",
        ]
        if i < 7:
            # Move the shared base for the next readback word via a fresh reg.
            pass
    # Fix the readback addresses: rewrite lines using explicit base regs.
    # (Build source sequentially instead of using one moving base.)
    lines = lines[:-2 * 9]
    # Avoid clobbering R4:R5 (result pair) and R20:R22 (output base).
    addr_regs = [2, 3, 6, 7, 8, 9, 10, 11, 12]
    offs = [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x38, 0x40, 0x80]
    for i, (ar, off) in enumerate(zip(addr_regs, offs)):
        if i == 0:
            lines.append(f"    LDS.64 R4, [R2+0x{off:02x}]")
        else:
            lines.append(f"    MOV R{ar}, 0x{off:x}")
            lines.append(f"    LDS.64 R4, [R{ar}]")
        lines.append(f"    STG.U64 [R22+{8 * i}], R4")
    lines += [
        "    EXIT",
        "    .data",
        "    .org 0x3000",
    ]
    emit_qwords(lines, init)
    lines.append("    .org 0x3040")
    emit_qwords(lines, operands)
    return "\n".join(lines) + "\n"


def run_sim(sim: str, image: str, block: int, dump: str, trace: str,
            region_base: int, region_size: int, max_cycles: int) -> dict:
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--max-cycles", str(max_cycles), "--dump", dump,
           "--dump-addr", hex(region_base), "--dump-size", hex(region_size),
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
    if len(data) != region_size:
        raise SystemExit(f"FAIL dump size {len(data)} != {region_size}")
    metrics = {}
    if os.path.exists(trace):
        with open(trace, encoding="utf-8") as fh:
            metrics = json.load(fh).get("metrics", {})
    return {"cycles": int(m.group(1)), "dump": data, "metrics": metrics}


def assemble_source(src: str, build: str, name: str):
    path = os.path.join(build, name + ".s")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src)
    program = assembler.assemble_file(path)
    image = os.path.join(build, name + ".img")
    with open(image, "wb") as fh:
        fh.write(program.image())
    return program, image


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--max-cycles", default="400000")
    ap.add_argument("--skip-if-missing", action="store_true",
                    help="return 77 when the simulator is absent (CTest)")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP atomic64 RTL differential: simulator not found at {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build", "atomic64-regression")
    os.makedirs(build, exist_ok=True)

    program, image = assemble_source(direct_source(), build, "atomic64_direct")
    ref = emu.run(program, grid=(1, 1, 1), block=(32, 1, 1),
                  memory=bytearray(0x10000), max_steps=200000)
    if not ref.ok:
        raise SystemExit(f"FAIL atomic64_direct emulator: {ref.fault}")
    result = run_sim(args.sim, image, 32,
                     os.path.join(build, "atomic64_direct.out"),
                     os.path.join(build, "atomic64_direct_perf.json"),
                     0x1000, 0x1600, int(args.max_cycles))
    dump = result["dump"]
    for off in range(0, 0x1600, 4):
        got = int.from_bytes(dump[off:off + 4], "little")
        want = int.from_bytes(ref.memory[0x1000 + off:0x1000 + off + 4],
                              "little")
        if got != want:
            raise SystemExit(
                f"FAIL atomic64_direct mismatch at 0x{0x1000 + off:04x}: "
                f"RTL 0x{got:08x} != emulator 0x{want:08x}")
    # Independent spot checks on the documented results.
    def u64(addr: int) -> int:
        off = addr - 0x1000
        return int.from_bytes(dump[off:off + 8], "little")
    assert u64(0x1000) == 0x0000000100000020
    assert u64(0x1008) == 0x0000000400000003
    assert u64(0x1010) == 0x000000200000101F
    assert u64(0x1018) == (32 * 0x0000000100000001) & M64
    assert u64(0x1020) == 16
    assert u64(0x1028) == 16
    assert u64(0x1030) == 16
    assert u64(0x1038) == 0x0000006600000055
    assert u64(0x2500) == 0x0000000100000020
    print(f"ok   atomic64_direct: {len(program.text_words)} instructions, "
          f"0x1600 bytes word-exact, RTL cycles={result['cycles']}")

    def fault_case(label: str, word: int, code: int) -> None:
        src = os.path.join(build, label + ".s")
        if word < 0:
            program = assembler.assemble_file(src)
        exit_info = isa.lookup_mnemonic("EXIT")
        exit_word = isa.encode(isa.Instruction(cls=isa.CLS_CTRL, op=exit_info.op))
        if word >= 0:
            words = [word, exit_word]
            program = assembler.assemble("\n".join(
                f"    .dword 0x{w:016x}" for w in words))
        ref = emu.run(program, grid=(1, 1, 1), block=(1, 1, 1),
                      memory=bytearray(0x2000), max_steps=100)
        if ref.ok or ref.fault.code != code:
            raise SystemExit(f"FAIL {label}: emulator fault {ref.fault} != {code}")
        image = os.path.join(build, label + ".img")
        with open(image, "wb") as fh:
            fh.write(program.image())
        got = run_fault(args.sim, image, 200000)
        if got != code:
            raise SystemExit(f"FAIL {label}: RTL code {got} != {code}")

    # Misaligned supported atomic (code 2).
    mis = os.path.join(build, "misaligned64_atom.s")
    with open(mis, "w", encoding="utf-8") as fh:
        fh.write("""
            .isa v2
            MOV R10, 0x1004
            MOV R11, 0
            MOV R6, 1
            MOV R7, 0
            ATOM.ADD.U64 R4, [R10], R6
            EXIT
        """)
    fault_case("misaligned64_atom", -1, 2)
    mis_sh = os.path.join(build, "misaligned64_shared_atom.s")
    with open(mis_sh, "w", encoding="utf-8") as fh:
        fh.write("""
            .isa v2
            MOV R2, 0x4
            MOV R6, 1
            MOV R7, 0
            ATOMS.ADD.U64 R4, [R2], R6
            EXIT
        """)
    fault_case("misaligned64_shared_atom", -1, 2)

    I = isa.Instruction
    M = isa.CLS_MEM
    raw_faults = [
        ("atom64_shared_odd_dest",
         I(cls=M, op=12, rd=5, ra=2, rb=6, rc=8, imm18=0, typ=isa.TYP_U64)),
        ("red64_cas_odd_compare",
         I(cls=M, op=10, rd=0, ra=10, rb=6, rc=9, imm18=7, typ=isa.TYP_U64)),
        ("atom64_odd_operand",
         I(cls=M, op=11, rd=4, ra=10, rb=7, rc=8, imm18=0, typ=isa.TYP_U64)),
        ("atom64_odd_dest",
         I(cls=M, op=11, rd=5, ra=10, rb=6, rc=8, imm18=0, typ=isa.TYP_U64)),
        ("atom64_odd_compare",
         I(cls=M, op=11, rd=4, ra=10, rb=6, rc=9, imm18=7, typ=isa.TYP_U64)),
        ("atom64_width128",
         I(cls=M, op=11, rd=4, ra=10, rb=6, rc=8, imm18=0, typ=isa.TYP_128)),
        ("atom64_signed_add",
         I(cls=M, op=11, rd=4, ra=10, rb=6, rc=8, imm18=0,
           typ=isa.TYP_U64, sat=True)),
    ]
    for label, inst in raw_faults:
        fault_case(label, isa.encode(inst), 1)
    print(f"ok   faults: 2 misaligned (global/shared) code 2 and "
          f"{len(raw_faults)} illegal selector/type/pair encodings code 1 "
          f"in emulator and RTL")

    extra = [
        ("atomic64_selectors", selectors_source(), 1, 0x1000, 0x1200),
        ("shared64_atomics", shared_source(), 32, 0x2000, 0x1200),
    ]
    cycles = [result["cycles"]]
    for name, src, block, base, size in extra:
        prog, aimg = assemble_source(src, build, name)
        refx = emu.run(prog, grid=(1, 1, 1), block=(block, 1, 1),
                       memory=bytearray(0x10000), max_steps=200000)
        if not refx.ok:
            raise SystemExit(f"FAIL {name} emulator: {refx.fault}")
        resx = run_sim(args.sim, aimg, block,
                       os.path.join(build, name + ".out"),
                       os.path.join(build, name + "_perf.json"),
                       base, size, int(args.max_cycles))
        dx = resx["dump"]
        for off in range(0, size, 4):
            got = int.from_bytes(dx[off:off + 4], "little")
            want = int.from_bytes(refx.memory[base + off:base + off + 4],
                                  "little")
            if got != want:
                raise SystemExit(
                    f"FAIL {name} mismatch at 0x{base + off:05x}: "
                    f"RTL 0x{got:08x} != emulator 0x{want:08x}")
        print(f"ok   {name}: {len(prog.text_words)} instructions, "
              f"0x{size:x} bytes word-exact, RTL cycles={resx['cycles']}")
        cycles.append(resx["cycles"])

    print(f"\nPASS atomic64 RTL differential: {1 + len(extra)} directed "
          f"programs, {2 + len(raw_faults)} fault vectors, "
          f"RTL cycles={cycles}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
