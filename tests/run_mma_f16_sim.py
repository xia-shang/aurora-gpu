#!/usr/bin/env python3
"""RTL system differential for the 128-bit shared-memory path (and, opt-in,
FP16 MMA).

Runs AISA kernels on the Verilator RTL model and on the reference emulator
from the same flat image, and requires the image-visible result region to
match word for word:

* ``tests/programs/smem_wide.s`` -- pure 128/64-bit shared-memory staging:
  per-lane ``STS.128``/``STS.64`` followed by cross-lane
  ``LDS.128``/``LDS.64`` reads (lane rotations) stored with
  ``STG.128``/``STG.64``.
* the ``tests/programs/wide_*.s`` negative cases -- one misaligned 128-bit
  global load, one misaligned 64-bit shared load, and one 128-bit
  load/store register-window overflow.  Both the emulator and the RTL must
  raise the same ISA fault code (2 = misaligned, 1 = illegal/window).
* ``thirdparty/aurora-gem5/tests/programs/gemm_mma_f16.s`` (``--mma`` only)
  -- 16x16x16 FP16 GEMM with two ``MMA.M16N8K16.F16`` instructions.  Staging
  uses ``LDG.128``/``STS.128`` for A and B, one ``LDS.128`` for the A
  fragment, one ``LDS.64`` per B N-tile fragment and ``STG.128`` for the two
  FP32 result blocks.

The read/write staging case runs on the default ``scripts/build_sim.sh``
model.  The FP16 MMA case needs an AuroraTop built with
``AuroraConfig.useMMA = true``; the default Verilator config keeps the MMA
unit out to bound the C++ build (one g++ translation unit for the MMA tree
exceeds this host's memory budget with the full top), so pass ``--mma`` only
after an explicit opt-in MMA build.  Without ``--mma`` the GEMM case is
reported as SKIP.

The golden image comes from the reference emulator, so this is a true
RTL/emulator differential; docs/mma.md section 8 has the build commands.

Usage (from the repository root, after ``scripts/build_sim.sh``)::

    python3 tests/run_mma_f16_sim.py
    python3 tests/run_mma_f16_sim.py --sim build/obj_dir/aurora_sim
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler, emu  # noqa: E402

REGION_BASE = 0x1000
REGION_SIZE = 0x1600   # 0x1000..0x25ff: inputs, guards, C (0x2000) and D (0x2400)


def _u32(memory, addr: int) -> int:
    return int.from_bytes(memory[addr:addr + 4], "little")


def _f32(memory, addr: int) -> float:
    return struct.unpack("<f", struct.pack("<I", _u32(memory, addr)))[0]


def check_gemm_golden(memory) -> None:
    """Documented results of gemm_mma_f16.s (docs/mma.md section 6)."""
    expected = {
        0x2000: -0.75,    # C[0][0]
        0x2004: -0.375,   # C[0][1]
        0x23FC: -3.5,     # C[15][15]
    }
    for addr, value in expected.items():
        got = _f32(memory, addr)
        if got != value:
            raise SystemExit(
                f"FAIL gemm_mma_f16 golden 0x{addr:04x}: got {got!r}, "
                f"expected {value!r}")
    if _u32(memory, 0x1400) != 0xDEADBEEF or _u32(memory, 0x1404) != 0xCAFEBABE:
        raise SystemExit("FAIL gemm_mma_f16 input guards were overwritten")


def check_smem_golden(memory) -> None:
    """Documented lane-rotation results of smem_wide.s."""
    for t in range(32):
        src = (t + 7) % 32
        base = 0x40000000 + 16 * src
        for w in range(4):
            got = _u32(memory, 0x2000 + 16 * t + 4 * w)
            if got != base + w:
                raise SystemExit(
                    f"FAIL smem_wide A lane {t} word {w}: got 0x{got:08x}, "
                    f"expected 0x{base + w:08x}")
        src = (t + 3) % 32
        base = 0x80000000 + 8 * src
        for w in range(2):
            got = _u32(memory, 0x2400 + 8 * t + 4 * w)
            if got != base + w:
                raise SystemExit(
                    f"FAIL smem_wide B lane {t} word {w}: got 0x{got:08x}, "
                    f"expected 0x{base + w:08x}")


def assemble(src: str, out_hex: str, out_image: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", out_hex, "--image", out_image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def run_fault_case(sim: str, src: str, name: str, max_cycles: str) -> None:
    """Require the RTL and the emulator to raise the same ISA fault code."""
    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)
    img_path = os.path.join(build, f"{name}.img")
    assemble(src, os.path.join(build, f"{name}.hex"), img_path)

    program = assembler.assemble_file(src)
    reference = emu.run(program, grid=(1, 1, 1), block=(32, 1, 1),
                        memory=bytearray(0x80000))
    if reference.ok:
        raise SystemExit(f"FAIL emulator ({name}): expected a fault, got ok")
    wanted = int(reference.fault.code)

    cmd = [sim, "--image", img_path, "--grid", "1", "--block", "32",
           "--max-cycles", max_cycles]
    print("running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stdout.write(proc.stderr)
        raise SystemExit(f"FAIL simulator exited {proc.returncode} ({name})")
    m = re.search(r"cycles=(\d+) status=0x([0-9a-fA-F]+)", proc.stderr)
    if not m:
        sys.stdout.write(proc.stderr)
        raise SystemExit(f"FAIL could not parse simulator status ({name})")
    cycles, status = int(m.group(1)), int(m.group(2), 16)
    if status & 0x4 == 0:
        raise SystemExit(
            f"FAIL expected a fault ({name}, status=0x{status:x})")
    fm = re.search(r"fault: code=(\d+)", proc.stderr)
    if not fm:
        sys.stdout.write(proc.stderr)
        raise SystemExit(f"FAIL simulator did not report the fault code ({name})")
    got = int(fm.group(1))
    if got != wanted:
        raise SystemExit(
            f"FAIL fault code mismatch ({name}): RTL {got} != "
            f"emulator {wanted} ({reference.fault.name})")
    print(f"PASS {name}: RTL fault code {got} ({reference.fault.name}) "
          f"matches the emulator; RTL cycles={cycles}")


def run_case(sim: str, src: str, name: str, check, max_cycles: str) -> int:
    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)
    hex_path = os.path.join(build, f"{name}.hex")
    img_path = os.path.join(build, f"{name}.img")
    out_path = os.path.join(build, f"{name}.out")
    assemble(src, hex_path, img_path)

    program = assembler.assemble_file(src)
    reference = emu.run(program, grid=(1, 1, 1), block=(32, 1, 1),
                        memory=bytearray(0x80000))
    if not reference.ok:
        raise SystemExit(f"FAIL emulator ({name}): {reference.fault}")
    check(reference.memory)

    cmd = [sim, "--image", img_path, "--grid", "1", "--block", "32",
           "--max-cycles", max_cycles,
           "--dump", out_path,
           "--dump-addr", hex(REGION_BASE), "--dump-size", hex(REGION_SIZE)]
    print("running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stdout.write(proc.stderr)
        raise SystemExit(f"FAIL simulator exited {proc.returncode} ({name})")
    m = re.search(r"cycles=(\d+) status=0x([0-9a-fA-F]+)", proc.stderr)
    if not m:
        sys.stdout.write(proc.stderr)
        raise SystemExit(f"FAIL could not parse simulator status ({name})")
    cycles, status = int(m.group(1)), int(m.group(2), 16)
    if status & 0x2 == 0:
        raise SystemExit(f"FAIL kernel did not complete ({name}, "
                         f"status=0x{status:x})")

    rtl = open(out_path, "rb").read()
    if len(rtl) != REGION_SIZE:
        raise SystemExit(f"FAIL dump size {len(rtl)} != {REGION_SIZE} ({name})")
    for off in range(0, REGION_SIZE, 4):
        got = _u32(rtl, off)
        want = _u32(reference.memory, REGION_BASE + off)
        if got != want:
            raise SystemExit(
                f"FAIL RTL/emulator mismatch ({name}) at "
                f"0x{REGION_BASE + off:04x}: RTL 0x{got:08x} != "
                f"emulator 0x{want:08x}")

    region = bytearray(REGION_BASE + REGION_SIZE)
    region[REGION_BASE:] = rtl
    check(region)
    print(f"PASS {name}: {REGION_SIZE // 4} words match the emulator; "
          f"RTL cycles={cycles}, emulator cycles={reference.cycles}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--mma", action="store_true",
                    help="also run the FP16 GEMM case; requires an AuroraTop "
                         "built with useMMA=true (not the default sim build)")
    ap.add_argument("--max-cycles", default="200000")
    args = ap.parse_args()

    run_case(args.sim, os.path.join(ROOT, "tests/programs/smem_wide.s"),
             "smem_wide", check_smem_golden, args.max_cycles)
    for name in ("wide_misaligned_ldg128", "wide_misaligned_lds64",
                 "wide_window_lds128", "wide_window_stg128"):
        run_fault_case(args.sim, os.path.join(ROOT, "tests/programs",
                                              f"{name}.s"),
                       name, args.max_cycles)
    if args.mma:
        run_case(args.sim, os.path.join(
                     ROOT, "thirdparty/aurora-gem5/tests/programs/gemm_mma_f16.s"),
                 "gemm_mma_f16", check_gemm_golden, args.max_cycles)
    else:
        print("SKIP gemm_mma_f16: the default aurora_sim keeps useMMA=false; "
              "rebuild with an MMA-enabled Generator and pass --mma")
    return 0


if __name__ == "__main__":
    sys.exit(main())
