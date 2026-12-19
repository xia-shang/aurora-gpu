#!/usr/bin/env python3
"""Build and run the standalone Verilator shared-memory atomic testbench.

Steps:
  1. elaborate ``SharedMem`` through ``aurora.SmemGen``,
  2. compile ``tests/atomics/tb_smem.cpp`` with Verilator,
  3. generate a scenario that covers every atomic selector, 32 serialised
     lanes adding to one word, CAS success/failure, and read-back checks,
  4. compare every returned old/read value against an independent Python
     32-bit shared-memory model.

Run from the repository root::

    python3 tests/atomics/run_smem.py
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = os.path.join(ROOT, "build")
RTL_DIR = os.path.join(ROOT, "hw", "build", "rtl-smem")
OBJ_DIR = os.path.join(BUILD, "smem_obj")
SIM = os.path.join(OBJ_DIR, "smem_sim")
SCENARIO = os.path.join(BUILD, "smem.scn")

M32 = (1 << 32) - 1
M64 = (1 << 64) - 1


def _s32(value: int) -> int:
    return value - (1 << 32) if value & 0x80000000 else value


def _s64(value: int) -> int:
    return value - (1 << 64) if value & (1 << 63) else value


class SmemModel:
    """Independent 32-bit shared-memory model, word-addressed."""

    def __init__(self, words: int = 32 * 1024 // 4) -> None:
        self.words = [0] * words
        self.scenario: list[str] = []
        self.expected: list[tuple[str, int | None, bool]] = []

    def store(self, addr: int, value: int) -> None:
        self.scenario.append(f"req 1 0 0 0x{addr:x} 0x{value:x} 0 0")
        self.words[addr // 4] = value & M32
        # A store's response data is not architecturally visible; skip it.
        self.expected.append((f"store 0x{addr:x}", None, False))

    def load(self, addr: int, label: str = "") -> None:
        self.scenario.append(f"req 0 0 0 0x{addr:x} 0 0 0")
        self.expected.append((f"load {label}", self.words[addr // 4], False))

    def atomic(self, op: int, addr: int, operand: int, cmp: int = 0,
               signed: bool = False, label: str = "") -> None:
        old = self.words[addr // 4]
        o = operand & M32
        if op == 0:
            new = (old + o) & M32
        elif op == 1:
            a, b = (_s32(old), _s32(o)) if signed else (old, o)
            new = (min(a, b)) & M32
        elif op == 2:
            a, b = (_s32(old), _s32(o)) if signed else (old, o)
            new = (max(a, b)) & M32
        elif op == 3:
            new = old & o
        elif op == 4:
            new = old | o
        elif op == 5:
            new = old ^ o
        elif op == 6:
            new = o
        elif op == 7:
            new = o if old == (cmp & M32) else old
        else:
            raise ValueError(op)
        self.scenario.append(
            f"req 0 1 {op} 0x{addr:x} 0x{o:x} 0x{cmp & M32:x} "
            f"{1 if signed else 0}")
        self.words[addr // 4] = new & M32
        self.expected.append((f"atomic {op} {label}", old, False))

    def atomic64(self, op: int, addr: int, operand: int, cmp: int = 0,
                 signed: bool = False, label: str = "") -> None:
        assert addr % 8 == 0
        old = self.words[addr // 4] | (self.words[addr // 4 + 1] << 32)
        o = operand & M64
        c = cmp & M64
        if op == 0:
            new = (old + o) & M64
        elif op in (1, 2):
            a, b = (_s64(old), _s64(o)) if signed else (old, o)
            chosen = min(a, b) if op == 1 else max(a, b)
            new = chosen & M64
        elif op == 3:
            new = old & o
        elif op == 4:
            new = old | o
        elif op == 5:
            new = old ^ o
        elif op == 6:
            new = o
        elif op == 7:
            new = o if old == c else old
        else:
            raise ValueError(op)
        self.scenario.append(
            f"req64 0 1 {op} 0x{addr:x} 0x{o:x} 0x{c:x} "
            f"{1 if signed else 0}")
        self.words[addr // 4] = new & M32
        self.words[addr // 4 + 1] = (new >> 32) & M32
        self.expected.append((f"atomic64 {op} {label}", old, True))


def elaborate() -> None:
    print("[smem] elaborating SharedMem.sv")
    subprocess.check_call(
        [os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
         "runMain aurora.SmemGen build/rtl-smem"],
        cwd=ROOT,
    )


def build_sim() -> None:
    print("[smem] building Verilator model")
    cmd = (
        "source scripts/env.sh && exec verilator --cc --exe --build -O1 -j 8 "
        "--top-module SharedMem -Mdir build/smem_obj -o smem_sim "
        "-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE "
        "-Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN "
        "hw/build/rtl-smem/SharedMem.sv tests/atomics/tb_smem.cpp"
    )
    subprocess.check_call(["bash", "-c", cmd], cwd=ROOT)


RESULT_RE = re.compile(
    r"resp(64)? (\d+) data=0x([0-9a-fA-F]+) cycles=(\d+)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)

    m = SmemModel()

    # Initialise 16 words with a recognizable pattern.
    for i in range(16):
        m.store(4 * i, 0x100 + i)
    for i in range(16):
        m.load(4 * i, f"init {i}")

    # Each selector on its own word, starting at 10.
    ops = [
        (1, 3),        # MIN 10,3 -> 3
        (2, 9),        # MAX 10,9 -> 10
        (3, 12),       # AND 10,12 -> 8
        (4, 5),        # OR 10,5 -> 15
        (5, 7),        # XOR 10,7 -> 13
        (6, 0x1234),   # EXCH -> 0x1234
    ]
    for i, (op, operand) in enumerate(ops):
        addr = 0x100 + 4 * i
        m.store(addr, 10)
        m.atomic(op, addr, operand, label=f"op {op}")
        m.load(addr, f"op {op} result")

    # Signed MIN/MAX: 5 with -1 -> -1; -5 with -1 -> -1.
    m.store(0x180, 5)
    m.atomic(1, 0x180, M32, signed=True, label="signed min")
    m.load(0x180, "signed min result")
    m.store(0x184, M32 - 4)  # -5
    m.atomic(2, 0x184, M32, signed=True, label="signed max")
    m.load(0x184, "signed max result")

    # 32 serialised lanes adding to one word.
    m.store(0x190, 0)
    for lane in range(32):
        m.atomic(0, 0x190, 1, label=f"lane {lane}")
    m.load(0x190, "32-lane add")

    # CAS success then failure.
    m.store(0x194, 50)
    m.atomic(7, 0x194, 100, cmp=50, label="cas success")
    m.atomic(7, 0x194, 200, cmp=50, label="cas failure")
    m.load(0x194, "cas result")

    # Read every touched word back.
    for i in range(16):
        m.load(4 * i, f"readback {i}")
    for i in range(len(ops)):
        m.load(0x100 + 4 * i, f"readback op {i}")
    m.load(0x180, "readback signed min")
    m.load(0x184, "readback signed max")
    m.load(0x190, "readback 32-lane add")
    m.load(0x194, "readback cas")

    # 64-bit shared atomics: all selectors, signed/unsigned MIN/MAX, CAS.
    def store64(addr: int, value: int) -> None:
        m.store(addr, value & M32)
        m.store(addr + 4, (value >> 32) & M32)

    def load64(addr: int, label: str) -> None:
        m.load(addr, label + " lo")
        m.load(addr + 4, label + " hi")

    base64 = 0x400
    ops64 = [
        (0, 0x0000000100000002, 0x0000000100000001, False),  # ADD
        (1, (1 << 64) - 1, 5, False),                        # MIN.U64
        (2, 5, 0x0000000100000000, False),                   # MAX.U64
        (3, 0xF0F0F0F00F0F0F0F, 0x0FF0FF0FF0FF0FF0, False),  # AND
        (4, 0x0000000100000002, 0x0000001000000001, False),  # OR
        (5, 0x00FF00FF00FF00FF, 0x0F0F0F0F0F0F0F0F, False),  # XOR
        (6, 0x1122334455667788, 0xAABBCCDDEEFF0011, False),  # EXCH
        (7, 0x123456789ABCDEF0, 0x0FEDCBA987654321, False),  # CAS success
    ]
    for i, (op, old, operand, signed) in enumerate(ops64):
        addr = base64 + 8 * i
        store64(addr, old)
        cmp = old if op == 7 else 0
        m.atomic64(op, addr, operand, cmp, signed, label=f"op64 {op}")
        load64(addr, f"readback op64 {op}")
    # CAS failure leaves the word unchanged.
    addr = base64 + 8 * len(ops64)
    store64(addr, 0x0000000200000001)
    m.atomic64(7, addr, 0x00000000DEADBEEF, 0x0000000000000005,
               label="cas64 failure")
    load64(addr, "readback cas64 failure")
    # Signed 64-bit MIN/MAX.
    addr = base64 + 8 * (len(ops64) + 1)
    store64(addr, M64 - 1)  # -2
    m.atomic64(1, addr, 5, signed=True, label="signed min64")
    load64(addr, "readback signed min64")
    # Unsigned MIN on the same -2 value (large unsigned) vs 5.
    store64(addr, M64 - 1)
    m.atomic64(1, addr, 5, signed=False, label="unsigned min64")
    load64(addr, "readback unsigned min64")
    # 32 serialised lanes adding 1 to one 64-bit shared word.
    addr = base64 + 0x100
    store64(addr, 0)
    for lane in range(32):
        m.atomic64(0, addr, 1, label=f"lane64 {lane}")
    load64(addr, "32-lane add64")

    with open(SCENARIO, "w") as f:
        f.write("\n".join(m.scenario) + "\n")

    if not args.skip_build:
        elaborate()
        build_sim()

    print("[smem] running", SIM)
    proc = subprocess.run([SIM, "--scenario", SCENARIO], cwd=ROOT,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"[smem] simulator exited {proc.returncode}")
    sys.stdout.write(proc.stdout)

    results = []
    for line in proc.stdout.splitlines():
        match = RESULT_RE.match(line)
        if match:
            results.append((match.group(1) == "64", int(match.group(2)),
                            int(match.group(3), 16),
                            int(match.group(4))))
    if len(results) != len(m.expected):
        raise SystemExit(
            f"[smem] got {len(results)} responses, expected {len(m.expected)}")

    for (_wide, index, got, _cycles), (label, want, expected_wide) in \
            zip(results, m.expected):
        if want is None:
            continue
        if got != want:
            fmt = "0x{:016x}" if expected_wide else "0x{:08x}"
            raise SystemExit(
                f"[smem] response {index} ({label}): got " +
                fmt.format(got) + ", expected " + fmt.format(want))

    total_cycles = sum(r[3] for r in results)
    print(f"PASS SharedMem atomics: {len(results)} requests, "
          f"{total_cycles} measured request cycles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
