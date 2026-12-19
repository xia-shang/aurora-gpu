#!/usr/bin/env python3
"""Directed differential for bounded 64-bit global atomics: emulator vs RTL.

Covers docs/01-isa.md §6 and docs/03-memory-model.md §5/§6:

* ATOM.ADD.U64 / ATOM.EXCH.U64 / ATOM.CAS.U64 / RED.ADD.U64 / RED.EXCH.U64
  on naturally aligned global storage, little-endian word-pair operands and
  old-value pairs;
* 32-lane contention (RTL serialises active lanes in order, matching the
  reference emulator), predication (inactive misaligned lanes do not fault),
  divergent BSSY/BSYNC paths touching separate atomics, and 64-bit memory
  reads back through LDG.U64;
* misaligned address faults (code 2), unsupported selectors/widths/shared
  atomics and malformed register pairs (code 1) in both models.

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

    I = isa.Instruction
    M = isa.CLS_MEM
    raw_faults = [
        ("atom64_min_unsupported",
         I(cls=M, op=11, rd=4, ra=10, rb=6, rc=8, imm18=1, typ=isa.TYP_U64)),
        ("atom64_and_unsupported",
         I(cls=M, op=11, rd=4, ra=10, rb=6, rc=8, imm18=3, typ=isa.TYP_U64)),
        ("atom64_shared_unsupported",
         I(cls=M, op=12, rd=4, ra=2, rb=6, rc=8, imm18=0, typ=isa.TYP_U64)),
        ("red64_cas_unsupported",
         I(cls=M, op=10, rd=0, ra=10, rb=6, rc=8, imm18=7, typ=isa.TYP_U64)),
        ("atom64_odd_operand",
         I(cls=M, op=11, rd=4, ra=10, rb=7, rc=8, imm18=0, typ=isa.TYP_U64)),
        ("atom64_odd_dest",
         I(cls=M, op=11, rd=5, ra=10, rb=6, rc=8, imm18=0, typ=isa.TYP_U64)),
        ("atom64_odd_compare",
         I(cls=M, op=11, rd=4, ra=10, rb=6, rc=9, imm18=7, typ=isa.TYP_U64)),
    ]
    for label, inst in raw_faults:
        fault_case(label, isa.encode(inst), 1)
    print(f"ok   faults: misaligned code 2 and {len(raw_faults)} illegal "
          f"selector/type/pair encodings code 1 in emulator and RTL")

    print(f"\nPASS atomic64 RTL differential: 1 directed program, "
          f"{1 + len(raw_faults)} fault vectors, RTL cycles={result['cycles']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
