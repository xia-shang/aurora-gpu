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
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")

# Registers the harness owns.
TEMP = 28
OFFSET = 29
BASE = 30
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
            f"R{reg(rng)}")


def build_source(seed: int, count: int, kind: str = "int") -> tuple[str, list[str]]:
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

    # Dump R1..R28 and the eight predicate registers.
    for r in range(1, DEST_HI + 1):
        lines.append(f"    STG [R{BASE}+0x{4 * (r - 1):x}], R{r}")
    for p in range(8):
        lines.append(f"    P2R R{TEMP}, P{p}")
        lines.append(f"    STG [R{BASE}+0x{0x80 + 4 * p:x}], R{TEMP}")
    lines.append("    EXIT")
    return "\n".join(lines) + "\n", schedule


def run_sim(sim: str, image: str, dump: str, trace: str,
            max_cycles: int) -> tuple[bytes, int, int]:
    cmd = [sim, "--image", image, "--grid", "1", "--block", "32",
           "--max-cycles", str(max_cycles), "--dump", dump,
           "--dump-addr", hex(REGION_BASE), "--dump-size", hex(REGION_SIZE),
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
    got, cycles, executed = run_sim(sim, img, dump, trace, max_cycles)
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
            print(f"FAIL seed {seed} lane {lane} {label}: "
                  f"RTL 0x{have:08x} != emulator 0x{want:08x}")
            print("  schedule:")
            for i, inst in enumerate(schedule):
                print(f"    {i:3d}  {inst}")
            raise SystemExit(1)
    print(f"ok   seed {seed}: {count} body instructions, {cycles} RTL cycles, "
          f"{REGION_SIZE // 4} words match")
    return cycles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--kind", choices=("int", "fp"), default="int")
    ap.add_argument("--instructions", type=int, default=120)
    ap.add_argument("--max-cycles", type=int, default=20000)
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)
    cycles = [check_seed(args.sim, build, seed, args.instructions,
                         args.max_cycles, args.kind)
              for seed in range(args.seeds)]
    print(f"\nPASS random {args.kind} ISA differential: {args.seeds} seeds x "
          f"{args.instructions} instructions, all register/predicate words match "
          f"(max {max(cycles)} RTL cycles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
