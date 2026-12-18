#!/usr/bin/env python3
"""Directed narrow-address 64-bit global memory differential: emulator vs RTL.

Covers the bounded G2.8 contract (docs/03-memory-model.md §5/§6):

* aligned little-endian ``LDG.U64``/``STG.U64`` and generic ``LD.U64``/``ST.U64``
  word split/merge into an even/odd register pair (low word at the lower
  address), with immediate offsets, dynamic per-lane addressing, predication
  and per-lane divergence inside a BSSY/BSYNC region;
* boundary offsets 0/24/32/56 and the next 64-byte line, so both 32-byte
  sectors and the full 64-byte line participate in the fill/write-through;
* inactive/predicated lanes neither fault nor write (including a predicated-off
  misaligned lane whose active neighbours stay aligned);
* 8-byte alignment faults (load/store/offset) with MISALIGNED_ACCESS (code 2)
  in both models, and raw illegal encodings (odd base/destination/source pairs,
  uniform pair range, uniform wide destination) with ILLEGAL_INSTRUCTION
  (code 1);
* unsupported 64-bit atomics fault loudly in RTL (code 1) while the reference
  emulator keeps its broader scoped reference semantics.

Usage (after ``scripts/build_sim.sh``)::

    python3 tests/run_mem64_sim.py
    python3 tests/run_mem64_sim.py --sim build/obj_dir/aurora_sim
    python3 tests/run_mem64_sim.py --skip-if-missing    # CTest skip (77)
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
        words: list[str] = []
        for value in values[i:i + 2]:
            value &= M64
            words.append(f"0x{value & 0xFFFFFFFF:08x}")
            words.append(f"0x{(value >> 32) & 0xFFFFFFFF:08x}")
        lines.append("    .word " + ", ".join(words))


def input_values(count: int) -> list[int]:
    corners = [
        0x0000000000000000,
        0x0000000000000001,
        0xFFFFFFFFFFFFFFFF,
        0x8000000000000000,
        0x7FFFFFFFFFFFFFFF,
        0x0123456789ABCDEF,
        0xFEDCBA9876543210,
        0x0000000100000002,
    ]
    values = list(corners)
    while len(values) < count:
        i = len(values)
        values.append(((0x9E3779B97F4A7C15 * (i + 1)) ^ (i << 33)) & M64)
    return values[:count]


def direct_source() -> str:
    lines = [
        "; mem64 directed dynamic index / predication / divergence / endian",
        "    .isa v2",
        "    .text",
        "    .kernel mem64_direct",
        "    S2R R1, %tid.x",
        "    SHL R3, R1, 3                ; lane*8",
        "    MOV R20, 0x1000",
        "    MOV R21, 0",
        "    LEA.64 R22, R20, R3          ; A + lane*8",
        "    LDG.U64 R4, [R22]            ; x = A[lane]",
        "    LDG.U64 R6, [R22+8]          ; y = A[lane+1]",
        "    IADD64 R8, R4, R6            ; pair add",
        "    MOV R24, 0x2000",
        "    MOV R25, 0",
        "    LEA.64 R26, R24, R3          ; B + lane*8",
        "    STG.U64 [R26], R8            ; B[lane] = x + y",
        "    ; Predicated load/store: lanes < 16 only.",
        "    SETP.LT.U32 P1, R1, 16",
        "    @P1 LDG.U64 R10, [R22+16]    ; C source = A[lane+2]",
        "    @P1 STG.U64 [R26+0x100], R10 ; C[lane]",
        "    ; Even lanes only store D; odd lanes keep the data sentinel.",
        "    AND R2, R1, 1",
        "    SETP.EQ.U32 P0, R2, 0",
        "    ISUB64 R14, R6, R4",
        "    @P0 IADD64 R14, R4, R8",
        "    @!P0 NOT64 R14, R14",
        "    @P0 STG.U64 [R26+0x200], R14",
        "    ; Divergent branch inside a BSSY/BSYNC region writes E.",
        "    BSSY join",
        "    @P0 BRA even_path",
        "    NOT64 R16, R4                ; odd lanes store ~x",
        "    STG.U64 [R26+0x300], R16",
        "    BRA join",
        "even_path:",
        "    MOV64 R16, R6                ; even lanes store y",
        "    STG.U64 [R26+0x300], R16",
        "join:",
        "    BSYNC",
        "    ; Predicated-off misaligned lane: odd lanes get +4 but never load.",
        "    SHL R18, R1, 3",
        "    AND R2, R1, 1",
        "    SHL R19, R2, 2",
        "    IADD R18, R18, R19",
        "    LEA.64 R22, R20, R18         ; even aligned, odd +4 (inactive)",
        "    MOV R24, 0x2400",
        "    MOV R25, 0",
        "    LEA.64 R26, R24, R3",
        "    @P0 LDG.U64 R4, [R22]",
        "    @P0 STG.U64 [R26], R4",
        "    EXIT",
        "    .data",
        "    .org 0x1000",
        "A:",
    ]
    emit_qwords(lines, input_values(64))
    lines.append("    .org 0x2000")
    emit_qwords(lines, [0xDEADBEEFCAFEBABE] * 160)
    return "\n".join(lines) + "\n"


def bounds_source() -> str:
    lines = [
        "; mem64 sector/line boundary offsets 0/24/32/56 and next line",
        "    .isa v2",
        "    .text",
        "    .kernel mem64_bounds",
        "    MOV R20, 0x3000",
        "    MOV R21, 0",
        "    LDG.U64 R4, [R20+0]",
        "    LDG.U64 R6, [R20+24]",
        "    LDG.U64 R8, [R20+32]",
        "    LDG.U64 R10, [R20+56]",
        "    LDG.U64 R12, [R20+64]",
        "    LDG.U64 R14, [R20+120]",
        "    MOV R24, 0x3800",
        "    MOV R25, 0",
        "    STG.U64 [R24+0], R4",
        "    STG.U64 [R24+8], R6",
        "    STG.U64 [R24+16], R8",
        "    STG.U64 [R24+24], R10",
        "    STG.U64 [R24+32], R12",
        "    STG.U64 [R24+40], R14",
        "    LD.U64 R16, [R20+32]",
        "    ST.U64 [R24+48], R16",
        "    EXIT",
        "    .data",
        "    .org 0x3000",
        "A:",
    ]
    emit_qwords(lines, input_values(16))
    lines.append("    .org 0x3800")
    emit_qwords(lines, [0x1122334455667788] * 8)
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
    return {"cycles": int(m.group(1)), "dump": data, "metrics": metrics,
            "log": out}


def assemble_file(src: str, build: str, name: str):
    path = os.path.join(build, name + ".s")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src)
    program = assembler.assemble_file(path)
    image = os.path.join(build, name + ".img")
    with open(image, "wb") as fh:
        fh.write(program.image())
    return program, image


def check_emulator(name: str, program, block: int, dump: bytes,
                   region_base: int, region_size: int) -> None:
    reference = emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                        memory=bytearray(0x10000))
    if not reference.ok:
        raise SystemExit(f"FAIL {name}: emulator faulted: {reference.fault}")
    for off in range(region_size):
        got = dump[off]
        want = reference.memory[region_base + off]
        if got != want:
            addr = region_base + off
            word = addr & ~3
            raise SystemExit(
                f"FAIL {name}: RTL/emulator byte mismatch at 0x{addr:04x}: "
                f"RTL 0x{got:02x} != emulator 0x{want:02x} "
                f"(word 0x{word:04x} RTL "
                f"0x{int.from_bytes(dump[word - region_base:word - region_base + 4], 'little'):08x} "
                f"!= emu "
                f"0x{int.from_bytes(reference.memory[word:word + 4], 'little'):08x})")


def run_fault(sim: str, image: str, block: int, max_cycles: int) -> int:
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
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


def assemble_source(src: str, build: str, name: str):
    path = os.path.join(build, name + ".s")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src)
    return assembler.assemble_file(path)


def fault_vectors() -> list[tuple[str, str, int]]:
    return [
        ("misaligned64_ldg", """
            .text
            .kernel misaligned64_ldg
            MOV R10, 0x1004
            MOV R11, 0
            LDG.U64 R4, [R10]
            EXIT
        """, 2),
        ("misaligned64_ldg_offset", """
            .text
            .kernel misaligned64_ldg_offset
            MOV R10, 0x1000
            MOV R11, 0
            LDG.U64 R4, [R10+4]
            EXIT
        """, 2),
        ("misaligned64_stg", """
            .text
            .kernel misaligned64_stg
            MOV R10, 0x100c
            MOV R11, 0
            MOV R4, 1
            MOV R5, 2
            STG.U64 [R10], R4
            EXIT
        """, 2),
        ("misaligned64_line_tail", """
            .text
            .kernel misaligned64_line_tail
            MOV R10, 0x103c
            MOV R11, 0
            LDG.U64 R4, [R10]
            EXIT
        """, 2),
    ]


def bad_encodings() -> list[tuple[str, isa.Instruction]]:
    I = isa.Instruction
    M = isa.CLS_MEM
    return [
        ("ldg64 odd base", I(cls=M, op=0, rd=4, ra=11, typ=isa.TYP_U64)),
        ("ldg64 odd dest", I(cls=M, op=0, rd=5, ra=10, typ=isa.TYP_U64)),
        ("ldg64 uniform dest", I(cls=M, op=0, rd_uni=True, rd=4, ra=10,
                                 typ=isa.TYP_U64)),
        ("ldg64 uniform base range", I(cls=M, op=0, rd=4, ra_uni=True, ra=16,
                                       typ=isa.TYP_U64)),
        ("stg64 odd base", I(cls=M, op=1, ra=11, rb=4, typ=isa.TYP_U64)),
        ("stg64 odd source", I(cls=M, op=1, ra=10, rb=5, typ=isa.TYP_U64)),
        ("stg64 uniform source range", I(cls=M, op=1, ra=10, rb_uni=True,
                                         rb=16, typ=isa.TYP_U64)),
        ("lds64 odd dest", I(cls=M, op=4, rd=5, ra=0, typ=isa.TYP_U64)),
        ("sts64 odd source", I(cls=M, op=5, ra=0, rb=7, typ=isa.TYP_U64)),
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
            print(f"SKIP mem64 RTL differential: simulator not found at {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build", "mem64-regression")
    os.makedirs(build, exist_ok=True)

    total_cycles = 0
    for name, source, block, base, size in (
            ("mem64_direct", direct_source(), 32, 0x1000, 0x1500),
            ("mem64_bounds", bounds_source(), 1, 0x3000, 0x900)):
        program, image = assemble_file(source, build, name)
        result = run_sim(args.sim, image, block,
                         os.path.join(build, name + ".out"),
                         os.path.join(build, name + "_perf.json"),
                         base, size, int(args.max_cycles))
        check_emulator(name, program, block, result["dump"], base, size)
        total_cycles += result["cycles"]
        print(f"ok   {name}: {len(program.text_words)} instructions, "
              f"{size // 4} words / {size} bytes match, "
              f"RTL cycles={result['cycles']}")

    # Misaligned fault vectors: both models report MISALIGNED_ACCESS (2).
    faults = 0
    for label, source, code in fault_vectors():
        program = assemble_source(source, build, label)
        ref = emu.run(program, grid=(1, 1, 1), block=(1, 1, 1),
                      memory=bytearray(0x4000), max_steps=100)
        if ref.ok or ref.fault.code != code:
            raise SystemExit(f"FAIL {label}: emulator fault {ref.fault} != {code}")
        image = os.path.join(build, label + ".img")
        with open(image, "wb") as fh:
            fh.write(program.image())
        rtl_code = run_fault(args.sim, image, 1, int(args.max_cycles))
        if rtl_code != code:
            raise SystemExit(f"FAIL {label}: RTL fault code {rtl_code} != {code}")
        faults += 1
    print(f"ok   misaligned-faults: {faults}/{faults} fault code 2 in emulator and RTL")

    # Raw illegal encodings: both models report ILLEGAL_INSTRUCTION (1).
    exit_info = isa.lookup_mnemonic("EXIT")
    exit_word = isa.encode(isa.Instruction(cls=isa.CLS_CTRL, op=exit_info.op))
    illegal = 0
    for label, inst in bad_encodings():
        word = isa.encode(inst)
        ref = emu.run([word, exit_word], block=(1, 1, 1),
                      memory=bytearray(0x1000), max_steps=4)
        if ref.ok or ref.fault.code != 1:
            raise SystemExit(f"FAIL {label}: emulator did not fault code 1 "
                             f"({ref.fault})")
        image = os.path.join(build, "illegal.img")
        with open(image, "wb") as fh:
            fh.write(word.to_bytes(8, "little") + exit_word.to_bytes(8, "little"))
        rtl_code = run_fault(args.sim, image, 1, int(args.max_cycles))
        if rtl_code != 1:
            raise SystemExit(f"FAIL {label}: RTL fault code {rtl_code} != 1")
        illegal += 1
    print(f"ok   illegal-encodings: {illegal}/{illegal} fault code 1 in emulator and RTL")

    # 64-bit atomics remain outside the RTL subset; RTL must fault loudly.
    atom_info = isa.lookup_mnemonic("ATOM.ADD")
    atom_inst = isa.Instruction(
        cls=isa.CLS_MEM, op=atom_info.op, rd=4, ra=10, rb=6, rc=8,
        typ=isa.TYP_U64, imm18=0)
    assert atom_info.cls == isa.CLS_MEM
    # A raw word with rb=6/rc=8 pairs and no offset.
    atom_word = isa.encode(atom_inst)
    image = os.path.join(build, "atom64_unsupported.img")
    with open(image, "wb") as fh:
        fh.write(atom_word.to_bytes(8, "little") + exit_word.to_bytes(8, "little"))
    rtl_code = run_fault(args.sim, image, 1, int(args.max_cycles))
    if rtl_code != 1:
        raise SystemExit(f"FAIL 64-bit atomic RTL fault code {rtl_code} != 1")
    print("ok   unsupported-64bit-atomic: RTL faults code 1 (loud)")

    print(f"\nPASS mem64 RTL differential: 2 directed programs, {faults} "
          f"misaligned vectors, {illegal} illegal encodings, "
          f"{total_cycles} RTL cycles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
