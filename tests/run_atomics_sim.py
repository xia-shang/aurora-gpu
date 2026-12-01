#!/usr/bin/env python3
"""RTL system test for AISA atomics.

Assembles ``tests/programs/atomic_sum.s``, runs the same flat image on the
reference emulator and on the Verilator RTL model, and requires the whole
image-visible result region (0x1000..0x24ff) to match word for word.

The kernel covers:

* global ``ATOM.ADD`` from all 32 lanes to one counter (old values 0..31),
* shared ``ATOMS.ADD`` from all 32 lanes (old values 0..31),
* ``ATOM.CAS`` success and failure,
* ``RED.ADD`` with no return value,
* lane-0 ``ATOM.MIN/MAX/AND/OR/XOR/EXCH``.

Usage (from the repository root, after ``scripts/build_sim.sh``)::

    python3 tests/run_atomics_sim.py
    python3 tests/run_atomics_sim.py --sim build/obj_dir/aurora_sim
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
REGION_SIZE = 0x1500


def _u32(memory, addr: int) -> int:
    return int.from_bytes(memory[addr:addr + 4], "little")


def assemble(src: str, out_hex: str, out_image: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", out_hex, "--image", out_image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def check_golden(memory) -> None:
    """Check the documented atomic_sum.s results in either memory image."""
    expected = {
        0x2000: 32,      # ATOM.ADD counter
        0x2004: 32,      # ATOMS.ADD counter
        0x2008: 100,     # after CAS success (failure must not change it)
        0x200c: 37,      # RED.ADD counter (5 + 32)
        0x2010: 0x1234,  # EXCH result
        0x2300: 32,      # CAS success old value
        0x2304: 100,     # CAS failure old value
    }
    for addr, value in expected.items():
        got = _u32(memory, addr)
        if got != value:
            raise SystemExit(
                f"FAIL golden 0x{addr:04x}: got {got} (0x{got:x}), "
                f"expected {value} (0x{value:x})")

    global_old = [_u32(memory, 0x2100 + 4 * i) for i in range(32)]
    shared_old = [_u32(memory, 0x2200 + 4 * i) for i in range(32)]
    if global_old != list(range(32)):
        raise SystemExit(f"FAIL ATOM.ADD old values: {global_old}")
    if shared_old != list(range(32)):
        raise SystemExit(f"FAIL ATOMS.ADD old values: {shared_old}")
    misc_old = [_u32(memory, 0x2400 + 4 * i) for i in range(6)]
    if misc_old != [10, 3, 9, 8, 13, 10]:
        raise SystemExit(f"FAIL misc op old values: {misc_old}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--max-cycles", default="200000")
    args = ap.parse_args()

    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(ROOT, "tests/programs/atomic_sum.s")
    hex_path = os.path.join(build, "atomic_sum.hex")
    img_path = os.path.join(build, "atomic_sum.img")
    out_path = os.path.join(build, "atomic_sum.out")
    assemble(src, hex_path, img_path)

    program = assembler.assemble_file(src)
    reference = emu.run(program, grid=(1, 1, 1), block=(32, 1, 1),
                        memory=bytearray(0x4000))
    if not reference.ok:
        raise SystemExit(f"FAIL emulator: {reference.fault}")
    check_golden(reference.memory)

    cmd = [args.sim, "--image", img_path, "--grid", "1", "--block", "32",
           "--max-cycles", args.max_cycles,
           "--dump", out_path,
           "--dump-addr", hex(REGION_BASE), "--dump-size", hex(REGION_SIZE)]
    print("running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")
    m = re.search(r"cycles=(\d+) status=0x([0-9a-fA-F]+)", proc.stderr)
    if not m:
        raise SystemExit("FAIL could not parse simulator cycle/status line")
    cycles, status = int(m.group(1)), int(m.group(2), 16)
    if status & 0x2 == 0:
        raise SystemExit(f"FAIL kernel did not complete (status=0x{status:x})")

    rtl = open(out_path, "rb").read()
    if len(rtl) != REGION_SIZE:
        raise SystemExit(f"FAIL dump size {len(rtl)} != {REGION_SIZE}")

    ref = reference.memory
    for off in range(0, REGION_SIZE, 4):
        a = REGION_BASE + off
        got = _u32(rtl, off)
        want = _u32(ref, a)
        if got != want:
            raise SystemExit(
                f"FAIL RTL/emulator mismatch at 0x{a:04x}: "
                f"RTL {got} (0x{got:x}) != emulator {want} (0x{want:x})")

    # The RTL dump only has the result region; check the golden values on it.
    region = bytearray(REGION_BASE + REGION_SIZE)
    region[REGION_BASE:] = rtl
    check_golden(region)

    print(f"PASS atomic_sum: {REGION_SIZE // 4} words match the emulator; "
          f"RTL cycles={cycles}, emulator cycles={reference.cycles}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
