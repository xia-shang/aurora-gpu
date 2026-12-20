#!/usr/bin/env python3
"""Seeded random AISA differential: reference emulator vs Verilator RTL.

Generates straight-line integer-ALU kernels from a fixed seed list, runs the
same image on the reference emulator and the RTL system model, and requires the
entire register/predicate dump to match word-for-word. This is the G8.2
random-ISA differential for the ALU/SETP/MISC subset the RTL implements; it is
not a performance test and makes no claim about unsupported opcodes.

The generated kernel reserves R29/R30/R31 for the harness (lane offset, scratch
and the store base); random instructions write only R2..R28.

Usage, after ``scripts/build_sim.sh``::

    python3 tests/random_isa/run_random_isa.py
    python3 tests/random_isa/run_random_isa.py --seeds 64 --instructions 200
    python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim
"""

from __future__ import annotations

import argparse
import os
import json
import random
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler, emu  # noqa: E402

REGION_BASE = 0x2000
REGION_SIZE = 0x2000
# Global-memory corpus (--kind mem): an initialized 8 KiB window, 256 B per
# lane, dumped immediately after the register/predicate window so the runner
# compares the memory contents as well as the registers.
MEM_BASE = 0x4000
MEM_SIZE = 0x2000
MEM_LANE_STRIDE = 0x100
MEM_WORDS_PER_LANE = MEM_LANE_STRIDE // 4
MEM_DUMP_SIZE = REGION_SIZE + MEM_SIZE
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")

# Registers the harness owns.
TEMP = 28
OFFSET = 29
BASE = 30          # global address pair R30:R31; the dump base is rebuilt later
BASE_HI = 31
DEST_LO, DEST_HI = 2, 27

BINARY = ("IADD", "ISUB", "IMUL", "AND", "OR", "XOR", "SHL", "SHR", "SAR")
MINMAX = ("MIN.U32", "MIN.S32", "MAX.U32", "MAX.S32")
UNARY = ("IABS", "POPC", "CLZ", "BREV", "NOT", "BMSK")
SETP = ("SETP.EQ.U32", "SETP.NE.U32", "SETP.LT.U32", "SETP.LE.U32",
        "SETP.GT.U32", "SETP.GE.U32", "SETP.LT.S32", "SETP.GE.S32")
FP_BINARY = ("FADD", "FSUB", "FMUL", "FMIN", "FMAX")
FP_SETP = ("FSETP.LT", "FSETP.LE", "FSETP.GT", "FSETP.EQ", "FSETP.NE",
           "FSETP.GE")


def reg(rng: random.Random, lo: int = 1, hi: int = 31) -> int:
    return rng.randint(lo, hi)


def pred(rng: random.Random) -> str:
    name = f"P{rng.randrange(8)}"
    return f"@!{name}" if rng.random() < 0.5 else f"@{name}"


def immediate(rng: random.Random) -> int:
    return rng.randint(-100_000, 100_000)


def fp_bits(rng: random.Random) -> int:
    """A finite normal binary32 value (no NaN/Inf/subnormal/zero)."""
    sign = rng.getrandbits(1) << 31
    exponent = rng.randint(100, 150) << 23
    mantissa = rng.getrandbits(23)
    if mantissa == 0:
        mantissa = 1
    return sign | exponent | mantissa


def seed_register(rng: random.Random, rd: int, kind: str = "int") -> list[str]:
    """Synthesise an arbitrary 32-bit value without a wide immediate."""
    value = fp_bits(rng) if kind == "fp" else rng.getrandbits(32)
    hi, lo = (value >> 16) & 0xFFFF, value & 0xFFFF
    return [
        f"    MOV R{rd}, 0x{hi:x}",
        f"    SHL R{rd}, R{rd}, 16",
        f"    MOV R{TEMP}, 0x{lo:x}",
        f"    OR R{rd}, R{rd}, R{TEMP}",
    ]


def alu_instruction(rng: random.Random) -> str:
    rd = rng.randint(DEST_LO, DEST_HI)
    kind = rng.random()
    prefix = pred(rng) if rng.random() < 0.35 else ""
    sep = " " if prefix else ""
    if kind < 0.50:
        op = rng.choice(BINARY)
        if rng.random() < 0.30:
            return f"    {prefix}{sep}{op} R{rd}, R{reg(rng)}, {immediate(rng)}"
        return f"    {prefix}{sep}{op} R{rd}, R{reg(rng)}, R{reg(rng)}"
    if kind < 0.62:
        op = rng.choice(MINMAX)
        return f"    {prefix}{sep}{op} R{rd}, R{reg(rng)}, R{reg(rng)}"
    if kind < 0.72:
        op = rng.choice(UNARY)
        if op == "BMSK":
            return f"    {prefix}{sep}{op} R{rd}, R{reg(rng)}"
        return f"    {prefix}{sep}{op} R{rd}, R{reg(rng)}"
    if kind < 0.80:
        return (f"    {prefix}{sep}IMAD R{rd}, R{reg(rng)}, "
                f"R{reg(rng)}, R{reg(rng)}")
    if kind < 0.87:
        return (f"    {prefix}{sep}SHF R{rd}, R{reg(rng)}, "
                f"R{reg(rng)}, R{reg(rng)}")
    if kind < 0.94:
        return (f"    {prefix}{sep}LOP3 R{rd}, R{reg(rng)}, R{reg(rng)}, "
                f"R{reg(rng)}, 0x{rng.randrange(256):02x}")
    return f"    {prefix}{sep}MOV R{rd}, R{reg(rng)}"


def fp_instruction(rng: random.Random) -> str:
    rd = rng.randint(DEST_LO, DEST_HI)
    prefix = pred(rng) if rng.random() < 0.35 else ""
    sep = " " if prefix else ""
    op = rng.choice(FP_BINARY)
    return (f"    {prefix}{sep}{op} R{rd}, "
            f"R{reg(rng, 1, DEST_HI)}, R{reg(rng, 1, DEST_HI)}")


def fp_setp_instruction(rng: random.Random) -> str:
    op = rng.choice(FP_SETP)
    return (f"    {op} P{rng.randrange(8)}, "
            f"R{reg(rng, 1, DEST_HI)}, R{reg(rng, 1, DEST_HI)}")


def setp_instruction(rng: random.Random) -> str:
    op = rng.choice(SETP)
    return (f"    {op} P{rng.randrange(8)}, R{reg(rng)}, "
            f"R{alu64_reg(rng)}")


# -- global-memory corpus (--kind mem) ---------------------------------------

MEM_TYPES = ("U32", "S32")
# Directed corner words sprinkled through the random initial contents.
MEM_INIT_VALUES = (0x00000000, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF,
                   0x00000001, 0xDEADBEEF, 0x12345678, 0xFFFFFFFE)


def mem_initial_words(rng: random.Random) -> list[int]:
    """Deterministic per-seed contents of the initialized data window."""
    words = []
    for index in range(MEM_SIZE // 4):
        if index % 16 == 0:
            words.append(MEM_INIT_VALUES[(index // 16) % len(MEM_INIT_VALUES)])
        else:
            words.append(rng.getrandbits(32))
    return words


def mem_alu_instruction(rng: random.Random,
                        force_src: int | None = None) -> str:
    """An integer ALU instruction written to non-reserved registers only.

    ``force_src`` makes one operand the destination of a preceding load so the
    loaded value feeds a later ALU op (load-use / scoreboard coverage).
    """
    rd = rng.randint(DEST_LO, DEST_HI)
    a = force_src if force_src is not None else rng.randint(DEST_LO, DEST_HI)
    b = rng.randint(DEST_LO, DEST_HI)
    c = rng.randint(DEST_LO, DEST_HI)
    prefix = pred(rng) if rng.random() < 0.35 else ""
    sep = " " if prefix else ""
    roll = rng.random()
    if roll < 0.55:
        op = rng.choice(BINARY)
        if rng.random() < 0.30:
            return f"    {prefix}{sep}{op} R{rd}, R{a}, {immediate(rng)}"
        return f"    {prefix}{sep}{op} R{rd}, R{a}, R{b}"
    if roll < 0.70:
        return f"    {prefix}{sep}{rng.choice(MINMAX)} R{rd}, R{a}, R{b}"
    if roll < 0.82:
        return f"    {prefix}{sep}{rng.choice(UNARY)} R{rd}, R{a}"
    if roll < 0.90:
        return f"    {prefix}{sep}IMAD R{rd}, R{a}, R{b}, R{c}"
    if roll < 0.96:
        return f"    {prefix}{sep}SHF R{rd}, R{a}, R{b}, R{c}"
    return f"    {prefix}{sep}MOV R{rd}, R{a}"


def mem_setp_instruction(rng: random.Random) -> str:
    op = rng.choice(SETP)
    return (f"    {op} P{rng.randrange(8)}, "
            f"R{rng.randint(DEST_LO, DEST_HI)}, "
            f"R{rng.randint(DEST_LO, DEST_HI)}")


def mem_access(rng: random.Random) -> tuple[str, str, str, int]:
    prefix = pred(rng) if rng.random() < 0.30 else ""
    sep = " " if prefix else ""
    return (prefix, sep, rng.choice(MEM_TYPES),
            rng.randrange(MEM_WORDS_PER_LANE) * 4)


def build_mem_source(seed: int,
                     count: int) -> tuple[str, list[str]]:
    """Seeded straight-line LDG/STG corpus over an initialized data window.

    R30:R31 is the per-lane 64-bit global address pair; R29 is the lane offset
    and R28 the seeding scratch. Random body instructions write only R2..R27,
    so the base pair is stable for the whole body and is rebuilt as the dump
    base in the epilogue.
    """
    rng = random.Random(seed)
    lines = [
        "    .text",
        f"    .kernel random_isa_{seed}",
        "    S2R R1, %laneid",
        f"    SHL R{OFFSET}, R1, 8",
        f"    MOV R{BASE}, 0x{MEM_BASE:x}",
        f"    IADD R{BASE}, R{BASE}, R{OFFSET}",
        f"    MOV R{BASE_HI}, 0",
    ]
    for r in range(DEST_LO, DEST_HI + 1):
        lines.extend(seed_register(rng, r))
    for p in range(8):
        lines.append(f"    SETP.EQ.U32 P{p}, R{2 + p}, R{10 + p}")

    schedule: list[str] = []
    last_load: int | None = None
    for _ in range(count):
        roll = rng.random()
        if last_load is not None and roll < 0.30:
            inst = mem_alu_instruction(rng, last_load)
            last_load = None
        elif roll < 0.42:
            inst = mem_setp_instruction(rng)
            last_load = None
        elif roll < 0.72:
            rd = rng.randint(DEST_LO, DEST_HI)
            prefix, sep, typ, off = mem_access(rng)
            inst = (f"    {prefix}{sep}LDG.{typ} R{rd}, "
                    f"[R{BASE}+0x{off:x}]")
            last_load = rd
        elif roll < 0.97:
            rs = (last_load if last_load is not None and rng.random() < 0.5
                  else rng.randint(DEST_LO, DEST_HI))
            prefix, sep, typ, off = mem_access(rng)
            inst = (f"    {prefix}{sep}STG.{typ} [R{BASE}+0x{off:x}], "
                    f"R{rs}")
            last_load = None
        else:
            inst = mem_alu_instruction(rng)
            last_load = None
        schedule.append(inst.strip())
        lines.append(inst)

    # Rebuild R30 as the register/predicate dump base, then dump R1..R27 and
    # P0..P7 exactly as the integer/FP corpora do.
    lines.append(f"    MOV R{BASE}, 0x{REGION_BASE:x}")
    lines.append(f"    IADD R{BASE}, R{BASE}, R{OFFSET}")
    for r in range(1, DEST_HI + 1):
        lines.append(f"    STG [R{BASE}+0x{4 * (r - 1):x}], R{r}")
    for p in range(8):
        lines.append(f"    P2R R{TEMP}, P{p}")
        lines.append(f"    STG [R{BASE}+0x{0x80 + 4 * p:x}], R{TEMP}")
    lines.append("    EXIT")

    # The same initialized bytes go to the emulator and the RTL flat image, so
    # untouched words (and the surviving stores) are both compared.
    words = mem_initial_words(rng)
    lines.append("    .data")
    lines.append(f"    .org 0x{MEM_BASE:x}")
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{word:08x}" for word in words[i:i + 8])
        lines.append(f"    .word {chunk}")
    return "\n".join(lines) + "\n", schedule


MEM64_OFFSETS = tuple(range(0, MEM_LANE_STRIDE, 8))


def mem64_access(rng: random.Random) -> tuple[str, str, int]:
    prefix = pred(rng) if rng.random() < 0.30 else ""
    sep = " " if prefix else ""
    return prefix, sep, rng.choice(MEM64_OFFSETS)


def mem64_instruction(rng: random.Random,
                      last_pair: int | None) -> tuple[str, int | None]:
    """One 64-bit global-memory instruction plus the pair it last loaded."""
    pairs = list(range(DEST_LO, DEST_HI, 2))
    roll = rng.random()
    if roll < 0.38:
        rd = rng.choice(pairs)
        prefix, sep, off = mem64_access(rng)
        return (f"    {prefix}{sep}LDG.U64 R{rd}, [R{BASE}+0x{off:x}]",
                rd)
    if roll < 0.74:
        rs = (last_pair
              if last_pair is not None and rng.random() < 0.5
              else rng.choice(pairs))
        prefix, sep, off = mem64_access(rng)
        return (f"    {prefix}{sep}STG.U64 [R{BASE}+0x{off:x}], R{rs}",
                None)
    if roll < 0.86:
        rd = rng.choice(pairs)
        ra = (last_pair
              if last_pair is not None and rng.random() < 0.6
              else rng.choice(pairs))
        rb = rng.choice(pairs)
        op = rng.choice(("IADD64", "ISUB64"))
        prefix = pred(rng) if rng.random() < 0.30 else ""
        sep = " " if prefix else ""
        return (f"    {prefix}{sep}{op} R{rd}, R{ra}, R{rb}",
                None)
    if roll < 0.93:
        rd = rng.choice(pairs)
        ra = (last_pair
              if last_pair is not None and rng.random() < 0.6
              else rng.choice(pairs))
        op = rng.choice(("NOT64", "MOV64"))
        prefix = pred(rng) if rng.random() < 0.30 else ""
        sep = " " if prefix else ""
        return (f"    {prefix}{sep}{op} R{rd}, R{ra}",
                None)
    comp = rng.choice(("SETP.EQ64", "SETP.NE64", "SETP.LT64", "SETP.GE64",
                       "SETP.LT64.U64", "SETP.GE64.U64"))
    return (f"    {comp} P{rng.randrange(8)}, R{rng.choice(pairs)}, "
            f"R{rng.choice(pairs)}", None)


def build_mem64_source(seed: int,
                       count: int) -> tuple[str, list[str]]:
    """Seeded straight-line 64-bit global LDG/STG corpus.

    R30:R31 is the per-lane 64-bit base into an initialized 8 KiB window,
    R29 is the lane offset and R28 the seeding scratch.  Random instructions
    use aligned pairs R2:R3..R26:R27 and offsets 0..248 in steps of 8 (each
    lane owns a 256-byte region), with random predication and load-use.
    """
    rng = random.Random(seed)
    lines = [
        "    .isa v2",
        "    .text",
        f"    .kernel random_isa_mem64_{seed}",
        "    S2R R1, %laneid",
        f"    SHL R{OFFSET}, R1, 8",
        f"    MOV R{BASE}, 0x{MEM_BASE:x}",
        f"    IADD R{BASE}, R{BASE}, R{OFFSET}",
        f"    MOV R{BASE_HI}, 0",
    ]
    for r in range(DEST_LO, DEST_HI + 1):
        lines.extend(seed_register(rng, r))
    for p in range(8):
        lines.append(f"    SETP.EQ.U32 P{p}, R{2 + p}, R{10 + p}")

    schedule: list[str] = []
    last_pair: int | None = None
    for _ in range(count):
        inst, last_pair = mem64_instruction(rng, last_pair)
        schedule.append(inst.strip())
        lines.append(inst)

    lines.append(f"    MOV R{BASE}, 0x{REGION_BASE:x}")
    lines.append(f"    IADD R{BASE}, R{BASE}, R{OFFSET}")
    for r in range(1, DEST_HI + 1):
        lines.append(f"    STG [R{BASE}+0x{4 * (r - 1):x}], R{r}")
    for p in range(8):
        lines.append(f"    P2R R{TEMP}, P{p}")
        lines.append(f"    STG [R{BASE}+0x{0x80 + 4 * p:x}], R{TEMP}")
    lines.append("    EXIT")

    words = mem_initial_words(rng)
    lines.append("    .data")
    lines.append(f"    .org 0x{MEM_BASE:x}")
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{word:08x}" for word in words[i:i + 8])
        lines.append(f"    .word {chunk}")
    return "\n".join(lines) + "\n", schedule


# -- 128-bit global vector-memory corpus (--kind mem128) ---------------------
#
# R30:R31 is the per-lane 64-bit base into the initialized data window and
# R29 the lane offset; random body instructions use aligned even four-register
# windows (R2..R5 .. R24..R27) and naturally 16-byte-aligned offsets in a
# 256-byte per-lane region.

MEM128_WINDOWS = tuple(range(2, 26, 2))   # base 2..24 (window ends <= R27)
MEM128_OFFSETS = tuple(range(0, MEM_LANE_STRIDE, 16))


def mem128_instruction(rng: random.Random) -> str:
    prefix = pred(rng) if rng.random() < 0.30 else ""
    sep = " " if prefix else ""
    roll = rng.random()
    if roll < 0.50:
        rd = rng.choice(MEM128_WINDOWS)
        off = rng.choice(MEM128_OFFSETS)
        op = rng.choice(("LDG.128", "LD.128"))
        return f"    {prefix}{sep}{op} R{rd}, [R{BASE}+0x{off:x}]"
    if roll < 0.82:
        rs = rng.choice(MEM128_WINDOWS)
        off = rng.choice(MEM128_OFFSETS)
        op = rng.choice(("STG.128", "ST.128"))
        return f"    {prefix}{sep}{op} [R{BASE}+0x{off:x}], R{rs}"
    base = rng.choice(MEM128_WINDOWS)
    k = rng.randrange(4)
    op = rng.choice(("IADD", "ISUB", "XOR", "MOV"))
    if op == "MOV":
        return f"    {prefix}{sep}MOV R{base + k}, R{rng.randrange(1, 28)}"
    return (f"    {prefix}{sep}{op} R{base + k}, R{base + k}, "
            f"{rng.randrange(-32768, 32768)}")


def build_mem128_source(seed: int,
                        count: int) -> tuple[str, list[str]]:
    rng = random.Random(seed)
    lines = [
        "    .isa v2",
        "    .text",
        f"    .kernel random_isa_mem128_{seed}",
        "    S2R R1, %laneid",
        f"    SHL R{OFFSET}, R1, 8",
        f"    MOV R{BASE}, 0x{MEM_BASE:x}",
        f"    IADD R{BASE}, R{BASE}, R{OFFSET}",
        f"    MOV R{BASE_HI}, 0",
    ]
    for r in range(DEST_LO, DEST_HI + 1):
        lines.extend(seed_register(rng, r))
    for p in range(8):
        lines.append(f"    SETP.EQ.U32 P{p}, R{2 + p}, R{10 + p}")
    schedule: list[str] = []
    for _ in range(count):
        inst = mem128_instruction(rng)
        schedule.append(inst.strip())
        lines.append(inst)
    lines.append(f"    MOV R{BASE}, 0x{REGION_BASE:x}")
    lines.append(f"    IADD R{BASE}, R{BASE}, R{OFFSET}")
    for r in range(1, DEST_HI + 1):
        lines.append(f"    STG [R{BASE}+0x{4 * (r - 1):x}], R{r}")
    for p in range(8):
        lines.append(f"    P2R R{TEMP}, P{p}")
        lines.append(f"    STG [R{BASE}+0x{0x80 + 4 * p:x}], R{TEMP}")
    lines.append("    EXIT")
    words = mem_initial_words(rng)
    lines.append("    .data")
    lines.append(f"    .org 0x{MEM_BASE:x}")
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{word:08x}" for word in words[i:i + 8])
        lines.append(f"    .word {chunk}")
    return "\n".join(lines) + "\n", schedule


# -- 64-bit global-atomic corpus (--kind atom64) ----------------------------

ATOM64_PAIRS = tuple(range(DEST_LO, 24, 2))  # R2:R3 .. R22:R23
ATOM64_ADDR = 24                             # reserved R24:R25 address pair
ATOM64_OFFSETS = tuple(range(0, MEM_LANE_STRIDE, 8))


def atom64_instruction(rng: random.Random) -> tuple[list[str], str]:
    """One aligned 64-bit global atomic/readback instruction."""
    rd = rng.choice(ATOM64_PAIRS)
    rop = rng.choice(ATOM64_PAIRS)
    rcmp = rng.choice(ATOM64_PAIRS)
    off = rng.choice(ATOM64_OFFSETS)
    prefix = pred(rng) if rng.random() < 0.30 else ""
    sep = " " if prefix else ""
    roll = rng.random()
    pre: list[str] = []
    addr = BASE
    if roll < 0.84 and off != 0:
        # Atomics encode the selector in imm18, so fold the byte offset into
        # the reserved aligned temporary address pair R24:R25.
        pre = [
            f"    MOV R{ATOM64_ADDR}, 0x{off:x}",
            f"    MOV R{ATOM64_ADDR + 1}, 0",
            f"    IADD64 R{ATOM64_ADDR}, R{BASE}, R{ATOM64_ADDR}",
        ]
        addr = ATOM64_ADDR
    if roll < 0.22:
        sel = rng.choice(("ADD", "MIN", "MAX", "AND", "OR", "XOR"))
        typ = rng.choice(("U64", "S64")) if sel in ("MIN", "MAX") else "U64"
        inst = (f"    {prefix}{sep}ATOM.{sel}.{typ} R{rd}, [R{addr}], R{rop}")
    elif roll < 0.36:
        inst = (f"    {prefix}{sep}ATOM.EXCH.U64 R{rd}, [R{addr}], R{rop}")
    elif roll < 0.50:
        inst = (f"    {prefix}{sep}ATOM.CAS.U64 R{rd}, [R{addr}], "
                f"R{rop}, R{rcmp}")
    elif roll < 0.70:
        sel = rng.choice(("ADD", "MIN", "MAX", "AND", "OR", "XOR"))
        typ = rng.choice(("U64", "S64")) if sel in ("MIN", "MAX") else "U64"
        inst = f"    {prefix}{sep}RED.{sel}.{typ} [R{addr}], R{rop}"
    elif roll < 0.78:
        inst = (f"    {prefix}{sep}RED.EXCH.U64 [R{addr}], R{rop}")
    elif roll < 0.84:
        inst = (f"    {prefix}{sep}RED.CAS.U64 [R{addr}], R{rop}, R{rcmp}")
    elif roll < 0.92:
        inst = f"    {prefix}{sep}LDG.U64 R{rd}, [R{BASE}+0x{off:x}]"
    else:
        inst = f"    {prefix}{sep}STG.U64 [R{BASE}+0x{off:x}], R{rop}"
    return pre, inst


def build_atom64_source(seed: int,
                        count: int) -> tuple[str, list[str]]:
    """Seeded straight-line 64-bit global atomic corpus.

    R30:R31 is the per-lane 64-bit base into an initialized 8 KiB window,
    R29 the lane offset and R28 the seeding scratch.  Each lane owns a
    256-byte region (offsets 0..248 in steps of 8); random instructions use
    aligned pairs R2:R3..R26:R27 and may be predicated.  Both models compare
    every GPR/predicate word and the whole memory window.
    """
    rng = random.Random(seed)
    lines = [
        "    .isa v2",
        "    .text",
        f"    .kernel random_isa_atom64_{seed}",
        "    S2R R1, %laneid",
        f"    SHL R{OFFSET}, R1, 8",
        f"    MOV R{BASE}, 0x{MEM_BASE:x}",
        f"    IADD R{BASE}, R{BASE}, R{OFFSET}",
        f"    MOV R{BASE_HI}, 0",
    ]
    for r in range(DEST_LO, DEST_HI + 1):
        lines.extend(seed_register(rng, r))
    lines += [
        "    S2R R28, %laneid",
        "    AND R28, R28, 1",
        "    SETP.EQ.U32 P0, R28, 0",
        "    S2R R28, %laneid",
        "    AND R28, R28, 2",
        "    SETP.EQ.U32 P1, R28, 0",
        "    S2R R28, %laneid",
        "    AND R28, R28, 4",
        "    SETP.NE.U32 P2, R28, 0",
        "    S2R R28, %laneid",
        "    AND R28, R28, 8",
        "    SETP.NE.U32 P3, R28, 0",
        "    S2R R28, %laneid",
        "    SETP.LT.U32 P4, R28, 16",
        "    S2R R28, %laneid",
        "    SETP.GE.U32 P5, R28, 8",
        "    S2R R28, %laneid",
        "    SETP.LT.U32 P6, R28, 24",
        "    S2R R28, %laneid",
        "    SETP.GT.U32 P7, R28, 3",
    ]
    schedule: list[str] = []
    for _ in range(count):
        pre, inst = atom64_instruction(rng)
        lines.extend(pre)
        lines.append(inst)
        schedule.append(inst.strip())
    lines.append(f"    MOV R{BASE}, 0x{REGION_BASE:x}")
    lines.append(f"    IADD R{BASE}, R{BASE}, R{OFFSET}")
    for r in range(1, DEST_HI + 1):
        lines.append(f"    STG [R{BASE}+0x{4 * (r - 1):x}], R{r}")
    for p in range(8):
        lines.append(f"    P2R R{TEMP}, P{p}")
        lines.append(f"    STG [R{BASE}+0x{0x80 + 4 * p:x}], R{TEMP}")
    lines.append("    EXIT")
    words = mem_initial_words(rng)
    lines.append("    .data")
    lines.append(f"    .org 0x{MEM_BASE:x}")
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{word:08x}" for word in words[i:i + 8])
        lines.append(f"    .word {chunk}")
    return "\n".join(lines) + "\n", schedule


I64_CORNERS = (
    0x00000000, 0x00000001, 0x00000002, 0x0000001F, 0x00000020,
    0x0000003F, 0x00000040, 0x00000041, 0x0000007F, 0x000000FF,
    0x0000FFFF, 0x00010000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE,
    0xFFFFFFFF,
)
I64_PAIRS = tuple(range(DEST_LO, DEST_HI, 2))  # R2:R3 .. R26:R27
I64_FULL_CORNERS = (
    0, 1, 2, 7, 63, 64, (1 << 31), (1 << 32) - 1, (1 << 32),
    (1 << 63) - 1, (1 << 63), (1 << 64) - 1,
    0xFFFFFFFF00000000, 0x00000000FFFFFFFF,
    0x0123456789ABCDEF, 0xFEDCBA9876543210,
)


def seed_register_i64(rng: random.Random, rd: int) -> list[str]:
    if rng.random() < 0.35:
        value = rng.choice(I64_CORNERS)
    else:
        value = rng.getrandbits(32)
    hi, lo = (value >> 16) & 0xFFFF, value & 0xFFFF
    return [
        f"    MOV R{rd}, 0x{hi:x}",
        f"    SHL R{rd}, R{rd}, 16",
        f"    MOV R{TEMP}, 0x{lo:x}",
        f"    OR R{rd}, R{rd}, R{TEMP}",
    ]


def alu64_pred_prefix(rng: random.Random) -> tuple[str, str]:
    if rng.random() < 0.35:
        pred = f"P{rng.randrange(8)}"
        name = f"@!{pred}" if rng.random() < 0.5 else f"@{pred}"
        return name, " "
    return "", ""


def alu64_pair(rng: random.Random) -> str:
    return f"R{rng.choice(I64_PAIRS)}"


def alu64_reg(rng: random.Random) -> int:
    return rng.randint(1, DEST_HI)


def alu64_instruction(rng: random.Random) -> str:
    roll = rng.random()
    dest = rng.choice(I64_PAIRS)
    pre, sep = alu64_pred_prefix(rng)
    if roll < 0.10:
        op = rng.choice(("IADD64", "ISUB64"))
        return (f"    {pre}{sep}{op} R{dest}, {alu64_pair(rng)}, "
                f"{alu64_pair(rng)}")
    if roll < 0.18:
        # IMAD.WIDE: scalar 32-bit sources, aligned 64-bit destination and
        # accumulator pairs.
        return (f"    {pre}{sep}IMAD.WIDE R{dest}, R{alu64_reg(rng)}, "
                f"R{alu64_reg(rng)}, {alu64_pair(rng)}")
    if roll < 0.28:
        op = rng.choice(("AND64", "OR64", "XOR64"))
        if rng.random() < 0.35:
            imm = rng.randint(-131072, 131071)
            return f"    {pre}{sep}{op} R{dest}, {alu64_pair(rng)}, {imm}"
        return (f"    {pre}{sep}{op} R{dest}, {alu64_pair(rng)}, "
                f"{alu64_pair(rng)}")
    if roll < 0.38:
        op = rng.choice(("SHL64", "SHR64", "SAR64"))
        if rng.random() < 0.35:
            cnt = rng.choice((0, 1, 31, 32, 63, 64, 65, 127))
            return f"    {pre}{sep}{op} R{dest}, {alu64_pair(rng)}, {cnt}"
        return (f"    {pre}{sep}{op} R{dest}, {alu64_pair(rng)}, "
                f"R{alu64_reg(rng)}")
    if roll < 0.45:
        op = rng.choice(("SEXT64", "ZEXT64"))
        return f"    {pre}{sep}{op} R{dest}, R{alu64_reg(rng)}"
    if roll < 0.50:
        return f"    {pre}{sep}MOV64 R{dest}, {alu64_pair(rng)}"
    if roll < 0.55:
        return f"    {pre}{sep}LEA.64 R{dest}, {alu64_pair(rng)}, " \
               f"R{alu64_reg(rng)}"
    if roll < 0.65:
        base = rng.choice(("SETP.NE64", "SETP.LT64", "SETP.LE64",
                           "SETP.GT64", "SETP.GE64"))
        if base != "SETP.NE64" and rng.random() < 0.5:
            base += ".U64"
        return (f"    {base} P{rng.randrange(8)}, {alu64_pair(rng)}, "
                f"{alu64_pair(rng)}")
    if roll < 0.68:
        return (f"    SETP.EQ64 P{rng.randrange(8)}, {alu64_pair(rng)}, "
                f"{alu64_pair(rng)}")
    if roll < 0.72:
        return (f"    SEL64 R{dest}, {alu64_pair(rng)}, {alu64_pair(rng)}, "
                f"P{rng.randrange(8)}")
    if roll < 0.90:
        base = rng.choice(("MUL64", "DIV64", "REM64", "MIN64", "MAX64"))
        if rng.random() < 0.5:
            base += ".U64"
        if rng.random() < 0.30:
            imm = rng.choice((
                -131072, -3, -1, 0, 1, 2, 3, 7, 31, 63, 100, 131071,
                rng.randint(-131072, 131071)))
            return f"    {pre}{sep}{base} R{dest}, {alu64_pair(rng)}, {imm}"
        return (f"    {pre}{sep}{base} R{dest}, {alu64_pair(rng)}, "
                f"{alu64_pair(rng)}")
    if roll < 0.98:
        base = rng.choice(("MUL64", "DIV64", "REM64", "MIN64", "MAX64",
                           "AND64", "OR64", "XOR64", "SHL64", "SHR64",
                           "SAR64"))
        if base in ("MUL64", "DIV64", "REM64", "MIN64", "MAX64") and \
                rng.random() < 0.5:
            base += ".U64"
        if base.startswith(("SHL", "SHR", "SAR")):
            imm = rng.choice((0, 1, 7, 31, 32, 63, 64, 65, 127))
        elif base.startswith(("AND64", "OR64", "XOR64")):
            imm = rng.randint(-131072, 131071)
        else:
            imm = rng.choice((-131072, -7, -1, 0, 1, 3, 17, 999,
                              131071))
        return f"    {pre}{sep}{base} R{dest}, {alu64_pair(rng)}, {imm}"
    op = rng.choice(("NEG64", "NOT64"))
    return f"    {pre}{sep}{op} R{dest}, {alu64_pair(rng)}"


def build_alu64_source(seed: int,
                       count: int) -> tuple[str, list[str]]:
    """Seeded straight-line 64-bit integer ALU corpus (docs/16 §9.9).

    R1 is the lane id, R28 the seeding/dump scratch, R29 the lane offset and
    R30:R31 the per-lane dump base pair.  Random instructions write only
    aligned pairs R2:R3..R26:R27 and leave the harness registers intact.
    """
    rng = random.Random(seed)
    lines = [
        "    .isa v2",
        "    .text",
        f"    .kernel random_isa_i64_{seed}",
        "    S2R R1, %laneid",
        f"    SHL R{OFFSET}, R1, 8",
        f"    MOV R{BASE}, 0x2000",
        f"    IADD R{BASE}, R{BASE}, R{OFFSET}",
        f"    MOV R{BASE_HI}, 0",
    ]
    for r in range(DEST_LO, DEST_HI, 2):
        if rng.random() < 0.35:
            value = rng.choice(I64_FULL_CORNERS)
            hi, lo = (value >> 32) & 0xFFFFFFFF, value & 0xFFFFFFFF
            lines.extend([
                f"    MOV R{r}, 0x{(lo >> 16) & 0xFFFF:x}",
                f"    SHL R{r}, R{r}, 16",
                f"    MOV R{TEMP}, 0x{lo & 0xFFFF:x}",
                f"    OR R{r}, R{r}, R{TEMP}",
                f"    MOV R{r + 1}, 0x{(hi >> 16) & 0xFFFF:x}",
                f"    SHL R{r + 1}, R{r + 1}, 16",
                f"    MOV R{TEMP}, 0x{hi & 0xFFFF:x}",
                f"    OR R{r + 1}, R{r + 1}, R{TEMP}",
            ])
        else:
            lines.extend(seed_register_i64(rng, r))
            lines.extend(seed_register_i64(rng, r + 1))
    # Predicate patterns include lane-bit tests and threshold compares.
    lines += [
        "    S2R R28, %laneid",
        "    AND R28, R28, 1",
        "    SETP.EQ P0, R28, 0",
        "    S2R R28, %laneid",
        "    AND R28, R28, 2",
        "    SETP.EQ P1, R28, 0",
        "    S2R R28, %laneid",
        "    AND R28, R28, 4",
        "    SETP.NE P2, R28, 0",
        "    S2R R28, %laneid",
        "    AND R28, R28, 8",
        "    SETP.NE P3, R28, 0",
        "    S2R R28, %laneid",
        "    SETP.LT.U32 P4, R28, 16",
        "    S2R R28, %laneid",
        "    SETP.GE.U32 P5, R28, 8",
        "    S2R R28, %laneid",
        "    SETP.LT.U32 P6, R28, 24",
        "    S2R R28, %laneid",
        "    SETP.GT.U32 P7, R28, 3",
    ]
    schedule: list[str] = []
    for _ in range(count):
        inst = alu64_instruction(rng)
        schedule.append(inst.strip())
        lines.append(inst)
    for r in range(1, DEST_HI + 1):
        lines.append(f"    STG [R{BASE}+0x{4 * (r - 1):x}], R{r}")
    for p in range(8):
        lines.append(f"    P2R R{TEMP}, P{p}")
        lines.append(f"    STG [R{BASE}+0x{0x80 + 4 * p:x}], R{TEMP}")
    lines.append("    EXIT")
    return "\n".join(lines) + "\n", schedule


def build_source(seed: int, count: int, kind: str = "int") -> tuple[str, list[str]]:
    if kind == "mem":
        return build_mem_source(seed, count)
    if kind == "mem64":
        return build_mem64_source(seed, count)
    if kind == "mem128":
        return build_mem128_source(seed, count)
    if kind == "atom64":
        return build_atom64_source(seed, count)
    if kind == "i64":
        return build_alu64_source(seed, count)
    rng = random.Random(seed)
    lines = [
        "    .text",
        f"    .kernel random_isa_{seed}",
        "    S2R R1, %laneid",
        f"    SHL R{OFFSET}, R1, 8",
        "    I2F.S32 R1, R1" if kind == "fp" else "    NOP",
        f"    MOV R{BASE}, 0x2000",
        f"    IADD R{BASE}, R{BASE}, R{OFFSET}",
        "    MOV R31, 0",
    ]
    for r in range(DEST_LO, DEST_HI + 1):
        lines.extend(seed_register(rng, r, kind))
    for p in range(8):
        if kind == "fp":
            lines.append(f"    FSETP.LT P{p}, R{2 + p}, R{10 + p}")
        else:
            lines.append(f"    SETP.EQ.U32 P{p}, R{2 + p}, R{10 + p}")

    schedule: list[str] = []
    for _ in range(count):
        if kind == "fp":
            inst = (fp_setp_instruction(rng) if rng.random() < 0.18
                    else fp_instruction(rng))
        else:
            inst = (setp_instruction(rng) if rng.random() < 0.18
                    else alu_instruction(rng))
        schedule.append(inst.strip())
        lines.append(inst)

    # Dump R1..R27 and the eight predicate registers.
    for r in range(1, DEST_HI + 1):
        lines.append(f"    STG [R{BASE}+0x{4 * (r - 1):x}], R{r}")
    for p in range(8):
        lines.append(f"    P2R R{TEMP}, P{p}")
        lines.append(f"    STG [R{BASE}+0x{0x80 + 4 * p:x}], R{TEMP}")
    lines.append("    EXIT")
    return "\n".join(lines) + "\n", schedule


def run_sim(sim: str, image: str, dump: str, trace: str,
            max_cycles: int, dump_size: int = REGION_SIZE) -> tuple[bytes, int, int]:
    cmd = [sim, "--image", image, "--grid", "1", "--block", "32",
           "--max-cycles", str(max_cycles), "--dump", dump,
           "--dump-addr", hex(REGION_BASE), "--dump-size", hex(dump_size),
           "--perf-trace", trace]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit("FAIL no simulator cycle/status line")
    status = int(m.group(2), 16)
    if not (status & 0x2) or (status & 0x4):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL kernel status=0x{status:x}")
    with open(trace, encoding="utf-8") as fh:
        metrics = json.load(fh)["metrics"]
    with open(dump, "rb") as fh:
        return (fh.read(), int(metrics["sm__cycles_grid"]),
                int(metrics["smsp__inst_executed"]))


def report_mismatch(message: str, schedule: list[str]) -> None:
    print(message)
    print("  schedule:")
    for i, inst in enumerate(schedule):
        print(f"    {i:3d}  {inst}")
    raise SystemExit(1)


def check_seed(sim: str, build: str, seed: int, count: int,
               max_cycles: int, kind: str = "int") -> int:
    source, schedule = build_source(seed, count, kind)
    src = os.path.join(build, f"random_isa_{kind}_{seed}.s")
    with open(src, "w", encoding="utf-8") as fh:
        fh.write(source)
    prog = assembler.assemble(source)
    ref = bytearray(0x10000)
    result = emu.run(prog, grid=(1, 1, 1), block=(32, 1, 1), memory=ref)
    if not result.ok:
        raise SystemExit(f"FAIL seed {seed}: emulator faulted: {result.fault}")

    img = os.path.join(build, f"random_isa_{kind}_{seed}.img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src, "-o",
         os.path.join(build, f"random_isa_{kind}_{seed}.hex"), "--image", img],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))
    dump = os.path.join(build, f"random_isa_{kind}_{seed}.out")
    trace = os.path.join(build, f"random_isa_{kind}_{seed}_perf.json")
    dump_size = (MEM_DUMP_SIZE if kind in ("mem", "mem64", "mem128",
                                           "atom64")
                 else REGION_SIZE)
    got, cycles, executed = run_sim(sim, img, dump, trace, max_cycles,
                                    dump_size)
    expected = len(prog.text_words)
    if executed != expected:
        raise SystemExit(f"FAIL seed {seed}: RTL executed {executed} "
                         f"instructions, expected {expected}")

    for off in range(0, REGION_SIZE, 4):
        want = int.from_bytes(ref[REGION_BASE + off:REGION_BASE + off + 4],
                              "little")
        have = int.from_bytes(got[off:off + 4], "little")
        if want != have:
            slot = off // 4
            lane, item = slot // 64, slot % 64
            if item < DEST_HI:
                label = f"R{item + 1}"
            elif 32 <= item < 40:
                label = f"P{item - 32}"
            else:
                label = f"pad[{item}]"
            report_mismatch(
                f"FAIL seed {seed} lane {lane} {label}: "
                f"RTL 0x{have:08x} != emulator 0x{want:08x}",
                schedule)

    if kind in ("mem", "mem64", "mem128", "atom64"):
        for off in range(0, MEM_SIZE, 4):
            want = int.from_bytes(
                ref[MEM_BASE + off:MEM_BASE + off + 4], "little")
            have = int.from_bytes(
                got[REGION_SIZE + off:REGION_SIZE + off + 4], "little")
            if want != have:
                lane = off // MEM_LANE_STRIDE
                word = (off % MEM_LANE_STRIDE) // 4
                report_mismatch(
                    f"FAIL seed {seed} mem[0x{MEM_BASE + off:x}] "
                    f"(lane {lane} word {word}): "
                    f"RTL 0x{have:08x} != emulator 0x{want:08x}",
                    schedule)
        print(f"ok   seed {seed}: {count} body instructions, {cycles} RTL "
              f"cycles, {REGION_SIZE // 4} register/predicate words and "
              f"{MEM_SIZE // 4} memory words match")
    else:
        print(f"ok   seed {seed}: {count} body instructions, {cycles} RTL "
              f"cycles, {REGION_SIZE // 4} words match")
    return cycles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--kind",
                    choices=("int", "fp", "mem", "mem64", "mem128",
                             "atom64", "i64"),
                    default="int")
    ap.add_argument("--instructions", type=int, default=120)
    ap.add_argument("--max-cycles", type=int, default=20000)
    ap.add_argument("--skip-if-missing", action="store_true",
                    help="return 77 when the simulator is absent (CTest)")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP random {args.kind} ISA differential: simulator not "
                  f"found at {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    if args.kind in ("mem", "mem64", "mem128", "atom64") and \
            args.max_cycles == 20000:
        # Every lane has its own line, so 32-lane LDG/STG bodies are slow in the
        # lane-serialised path; the watchdog is generous only for this corpus.
        args.max_cycles = 2_000_000
    if args.kind == "i64" and args.max_cycles == 20000:
        args.max_cycles = 200_000
    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)
    cycles = [check_seed(args.sim, build, seed, args.instructions,
                         args.max_cycles, args.kind)
              for seed in range(args.seeds)]
    compared = ("register/predicate and memory words"
                if args.kind in ("mem", "mem64", "mem128", "atom64")
                else "register/predicate words")
    print(f"\nPASS random {args.kind} ISA differential: {args.seeds} seeds x "
          f"{args.instructions} instructions, all {compared} match "
          f"(max {max(cycles)} RTL cycles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
