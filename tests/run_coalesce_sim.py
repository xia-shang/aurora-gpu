#!/usr/bin/env python3
"""RTL system test for the conservative SIMT lane coalescer.

For every kernel in :data:`CASES` this script

1. assembles ``tests/programs/<name>.s`` (hex + flat device image);
2. runs the reference emulator to get the golden data (except for kernels
   that use accesses the RTL does not model, see ``emulator=False``);
3. runs the Verilator model twice on the same image, once with the coalescer
   enabled (``--coalesce 1``) and once with the original serialised
   one-lane-per-L1-request LSU (``--coalesce 0``);
4. requires the dumped region ``0x1000..0x27ff`` (inputs and outputs) to be
   byte-identical between the two RTL runs, and identical to the emulator
   where the RTL implements the access;
5. checks the transaction counters: coalescable kernels must show fewer L1
   data requests, fewer full-line requests than total, and fewer external
   memory requests; fallback-only kernels (strided access, non-32-bit
   accesses) must show *exactly* the same counts as the serialised path.

The counters come from the ``COALESCE_*`` MMIO window (``Host.scala``) and
from the testbench's external memory-port counter, both printed on the
``coalesce:`` summary line.

Usage (from the repository root, after ``scripts/build_sim.sh``)::

    python3 tests/run_coalesce_sim.py
    python3 tests/run_coalesce_sim.py --sim build/obj_dir/aurora_sim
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
REGION_SIZE = 0x1800  # 0x1000..0x27ff covers every input and output region


class Case:
    """One coalescer kernel and its expectations."""

    def __init__(self, name: str, block: int, *, emulator: bool = True,
                 fewer: bool = True, max_l1: int | None = None) -> None:
        self.name = name
        self.block = block
        self.emulator = emulator
        self.fewer = fewer
        self.max_l1 = max_l1


CASES = [
    # 32 contiguous 4-byte lanes: 2 line loads + 2 line stores replace 64
    # word requests.
    Case("coalesce_contig", 32, fewer=True, max_l1=4),
    # Four 8-lane load groups and two 16-lane store groups.
    Case("coalesce_mixed", 32, fewer=True, max_l1=6),
    # Lanes 24..31 inactive; only even lanes store (sparse byte strobes).
    Case("coalesce_mask", 24, fewer=True, max_l1=4),
    # Broadcast load coalesces (1 line); same-word stores serialise (32 word
    # requests) and keep lane ordering; the contiguous store needs 3 requests.
    Case("coalesce_sameword", 32, fewer=True, max_l1=36),
    # One lane per line: the coalescer must not change anything.
    Case("coalesce_strided", 32, fewer=False),
    # Line 0 (aligned) coalesces, line 1 (unaligned) falls back. The emulator
    # rejects the misaligned 4-byte load, so only the two RTL runs are compared.
    Case("coalesce_halfmixed", 32, emulator=False, fewer=True, max_l1=21),
    # 1/2-byte accesses: always the per-lane path.
    Case("coalesce_wordsize", 32, fewer=False),
    # 32 lanes x 64-bit contiguous: four line loads + four line stores = 8
    # L1 requests (vs 128 word requests serialised).
    Case("coalesce_64_contig", 32, fewer=True, max_l1=8),
    # 64-bit broadcast load (1 line), same-address 64-bit store fallback
    # (64 word stores) and contiguous 64-bit store (4 line stores): 69 L1
    # requests vs 192 serialised.
    Case("coalesce_64_sameword", 32, fewer=True, max_l1=69),
    # G2.10: 32 lanes x 128-bit contiguous: four lanes per 64-byte line,
    # eight line loads + eight line stores = 16 L1 requests vs 256 serialised.
    Case("coalesce_128_contig", 32, fewer=True, max_l1=16),
]

CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
COUNTERS_RE = re.compile(
    r"coalesce: enable=(\d+) l1_req=(\d+) l1_line=(\d+) l1_mem=(\d+) "
    r"mem_req=(\d+) mem_write=(\d+)")


def assemble(src: str, out_hex: str, out_image: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", out_hex, "--image", out_image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def run_sim(sim: str, image: str, block: int, coalesce: bool, dump: str,
            max_cycles: int) -> dict:
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--max-cycles", str(max_cycles),
           "--coalesce", "1" if coalesce else "0",
           "--dump", dump, "--dump-addr", hex(REGION_BASE),
           "--dump-size", hex(REGION_SIZE)]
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
    if status & 0x2 == 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL kernel did not complete (status=0x{status:x})")
    c = COUNTERS_RE.search(out)
    if not c:
        sys.stderr.write(out)
        raise SystemExit("FAIL could not parse coalescer counter line")
    if not os.path.exists(dump):
        raise SystemExit(f"FAIL simulator did not write dump {dump}")
    data = open(dump, "rb").read()
    if len(data) != REGION_SIZE:
        raise SystemExit(f"FAIL dump size {len(data)} != {REGION_SIZE}")
    return {
        "cycles": int(m.group(1)),
        "enable": int(c.group(1)),
        "l1_req": int(c.group(2)),
        "l1_line": int(c.group(3)),
        "l1_mem": int(c.group(4)),
        "mem_req": int(c.group(5)),
        "mem_write": int(c.group(6)),
        "dump": data,
    }


def u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little")


def check_against_emulator(name: str, program, block: int, dump: bytes) -> None:
    reference = emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                        memory=bytearray(0x4000))
    if not reference.ok:
        raise SystemExit(f"FAIL {name}: emulator faulted: {reference.fault}")
    for off in range(0, REGION_SIZE, 4):
        got = u32(dump, off)
        want = u32(reference.memory, REGION_BASE + off)
        if got != want:
            raise SystemExit(
                f"FAIL {name}: RTL/emulator mismatch at "
                f"0x{REGION_BASE + off:04x}: RTL {got} != emulator {want}")


def check_halfmixed_golden(name: str, dump: bytes) -> None:
    """The store of the lane id at 0x2000+4*lane is the emulator-independent
    golden check for the mixed-alignment kernel (its unaligned loads fault in
    the reference emulator)."""
    for lane in range(32):
        off = 0x2000 - REGION_BASE + 4 * lane
        if u32(dump, off) != lane:
            raise SystemExit(
                f"FAIL {name}: 0x{0x2000 + 4 * lane:04x} = {u32(dump, off)}, "
                f"expected lane id {lane}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--max-cycles", default="200000")
    args = ap.parse_args()

    if not os.path.exists(args.sim):
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)

    header = (f"{'kernel':22s} {'blk':>3s} {'L1 req on/off':>15s} "
              f"{'line':>5s} {'mem req on/off':>15s} {'mem wr on/off':>14s}")
    print(header)
    print("-" * len(header))

    for case in CASES:
        src = os.path.join(ROOT, "tests/programs", case.name + ".s")
        hex_path = os.path.join(build, case.name + ".hex")
        img_path = os.path.join(build, case.name + ".img")
        assemble(src, hex_path, img_path)

        on = run_sim(args.sim, img_path, case.block, True,
                     os.path.join(build, case.name + ".on.out"),
                     int(args.max_cycles))
        off = run_sim(args.sim, img_path, case.block, False,
                      os.path.join(build, case.name + ".off.out"),
                      int(args.max_cycles))
        if on["enable"] != 1 or off["enable"] != 0:
            raise SystemExit(f"FAIL {case.name}: COALESCE_CTL did not take effect")
        if on["dump"] != off["dump"]:
            raise SystemExit(f"FAIL {case.name}: coalesced and serialised dumps differ")

        if case.emulator:
            program = assembler.assemble_file(src)
            check_against_emulator(case.name, program, case.block, on["dump"])
        if case.name == "coalesce_halfmixed":
            check_halfmixed_golden(case.name, on["dump"])

        if case.fewer:
            if not (on["l1_req"] < off["l1_req"]):
                raise SystemExit(
                    f"FAIL {case.name}: coalescing did not reduce L1 requests "
                    f"({on['l1_req']} vs {off['l1_req']})")
            if on["l1_line"] <= 0:
                raise SystemExit(f"FAIL {case.name}: no line-mode L1 requests")
            if not (on["mem_req"] < off["mem_req"]):
                raise SystemExit(
                    f"FAIL {case.name}: coalescing did not reduce memory "
                    f"transactions ({on['mem_req']} vs {off['mem_req']})")
            if case.max_l1 is not None and on["l1_req"] > case.max_l1:
                raise SystemExit(
                    f"FAIL {case.name}: expected <= {case.max_l1} coalesced L1 "
                    f"requests, got {on['l1_req']}")
        else:
            if on["l1_req"] != off["l1_req"] or on["l1_line"] != 0:
                raise SystemExit(
                    f"FAIL {case.name}: fallback changed the transaction count "
                    f"({on['l1_req']}/{on['l1_line']} vs {off['l1_req']})")
            if on["mem_req"] != off["mem_req"]:
                raise SystemExit(
                    f"FAIL {case.name}: fallback changed memory transactions "
                    f"({on['mem_req']} vs {off['mem_req']})")

        print(f"{case.name:22s} {case.block:3d} "
              f"{on['l1_req']:5d} / {off['l1_req']:<5d} {on['l1_line']:5d} "
              f"{on['mem_req']:5d} / {off['mem_req']:<5d} "
              f"{on['mem_write']:5d} / {off['mem_write']:<5d}"
              f"  PASS (cycles {on['cycles']} / {off['cycles']})")

    print(f"PASS coalescer: {len(CASES)} kernels, coalesced vs serialised data "
          f"byte-identical, transaction counters as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
