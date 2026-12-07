#!/usr/bin/env python3
"""Small end-to-end RTL smoke tests: vecadd, saxpy and shared reduction.

For each kernel this script assembles the checked-in program, runs the
reference emulator, runs the same flat image on ``aurora_sim`` and requires
the dumped region (inputs and outputs) to match the emulator word for word.
The three kernels cover the basic AISA v1 data path: straight-line SIMT
loads/add/store, a scaled scalar loop, and shared memory with a workgroup
barrier.

Usage (from the repository root, after ``scripts/build_sim.sh``)::

    python3 tests/run_smoke_sim.py
    python3 tests/run_smoke_sim.py --sim build/obj_dir/aurora_sim
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler, emu  # noqa: E402

REGION_BASE = 0x1000
REGION_SIZE = 0x1800  # 0x1000..0x27ff: inputs and outputs of all three cases
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")


CASES = [
    ("vecadd", 32),
    ("saxpy", 1),
    ("shared_reduce", 32),
]


def assemble(name: str, build: str) -> tuple[str, str]:
    src = os.path.join(ROOT, "tests", "programs", name + ".s")
    out_hex = os.path.join(build, name + ".hex")
    out_image = os.path.join(build, name + ".img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", out_hex, "--image", out_image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))
    return src, out_image


def u32(memory, addr: int) -> int:
    return int.from_bytes(memory[addr:addr + 4], "little")


def run_case(sim: str, name: str, block: int, build: str,
             max_cycles: int) -> tuple[int, int]:
    src, image = assemble(name, build)
    dump = os.path.join(build, name + ".out")

    program = assembler.assemble_file(src)
    reference = emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                        memory=bytearray(0x4000))
    if not reference.ok:
        raise SystemExit(f"FAIL {name}: emulator faulted: {reference.fault}")

    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--max-cycles", str(max_cycles),
           "--dump", dump, "--dump-addr", hex(REGION_BASE),
           "--dump-size", hex(REGION_SIZE)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: simulator exited {proc.returncode}")
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: no cycle/status line")
    cycle_count, status = int(m.group(1)), int(m.group(2), 16)
    if not status & 0x2 or status & 0x4:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: did not complete cleanly "
                         f"(status=0x{status:x})")
    data = open(dump, "rb").read()
    if len(data) != REGION_SIZE:
        raise SystemExit(f"FAIL {name}: dump size {len(data)}")
    for off in range(0, REGION_SIZE, 4):
        got = u32(data, off)
        want = u32(reference.memory, REGION_BASE + off)
        if got != want:
            raise SystemExit(
                f"FAIL {name}: RTL/emulator mismatch at "
                f"0x{REGION_BASE + off:04x}: RTL {got} != emulator {want}")
    return cycle_count, reference.cycles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--max-cycles", default="200000")
    ap.add_argument("--only", choices=[name for name, _ in CASES],
                    help="run a single kernel (default: all three)")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build", "sim-regression")
    os.makedirs(build, exist_ok=True)
    cases = [(n, b) for n, b in CASES if args.only is None or n == args.only]
    for name, block in cases:
        cycles, emu_cycles = run_case(args.sim, name, block, build,
                                      args.max_cycles)
        print(f"PASS {name}: RTL cycles={cycles}, emulator cycles={emu_cycles}, "
              f"{REGION_SIZE // 4} words match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
