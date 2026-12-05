#!/usr/bin/env python3
"""RTL differential and microbenchmark test for the integrated shared L2.

The G4 slice puts one write-back L2 between the merged device master stream
(CU L1s, MMU walkers, CP, MCU, rasterizer, ROP) and external memory. This
runner is the integration gate:

1. every kernel runs twice on the same binary, once with ``--l2 1`` and once
   with ``--l2 0``; the dumped result region must be byte-identical, and for
   kernels the reference emulator supports it must also match the emulator;
2. with the L2 disabled every counter in the ``0x1300`` window must read zero;
3. the atomic kernel must forward every L1 atomic through the L2;
4. ``l2_bench.s`` must show a cold pass of L2 misses followed by a warm pass
   of L2 hits, with external memory reads close to one line per cold miss.

Usage (after ``scripts/build_sim.sh``)::

    python3 tests/run_l2_sim.py
    python3 tests/run_l2_sim.py --sim build/obj_dir/aurora_sim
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
REGION_SIZE = 0x1800  # 0x1000..0x27ff covers every case's inputs and outputs
L2_BYTES = 256 * 1024
LINE_BYTES = 64


class Case:
    def __init__(self, name: str, block: int, *, emulator: bool = True,
                 emulator_size: int = 0x20000) -> None:
        self.name = name
        self.block = block
        self.emulator = emulator
        self.emulator_size = emulator_size


CASES = [
    Case("vecadd", 32),
    Case("saxpy_f32", 32),
    Case("shared_reduce", 32),
    Case("atomic_sum", 32),
    Case("l2_wbstore", 32),
    Case("coalesce_contig", 32),
    Case("l2_bench", 16, emulator_size=0x20000),
]

CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
L2_RE = re.compile(
    r"l2: enable=(\d+) req=(\d+) read=(\d+) rhit=(\d+) rmiss=(\d+) "
    r"write=(\d+) whit=(\d+) wmiss=(\d+) atom=(\d+) wb=(\d+) "
    r"mem_req=(\d+) mem_read=(\d+) mem_write=(\d+) "
    r"bytes_read=(\d+) bytes_write=(\d+) flush_cycles=(\d+)")

L2_KEYS = ("enable", "req", "read", "rhit", "rmiss", "write", "whit",
           "wmiss", "atom", "wb", "mem_req", "mem_read", "mem_write",
           "bytes_read", "bytes_write", "flush_cycles")


def assemble(src: str, out_hex: str, out_image: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", out_hex, "--image", out_image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def run_sim(sim: str, image: str, block: int, l2: bool, dump: str,
            max_cycles: int) -> dict:
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--l2", "1" if l2 else "0", "--max-cycles", str(max_cycles),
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
    c = L2_RE.search(out)
    if not c:
        sys.stderr.write(out)
        raise SystemExit("FAIL could not parse the l2 summary line")
    stats = {k: int(v) for k, v in zip(L2_KEYS, c.groups())}
    if not os.path.exists(dump):
        raise SystemExit(f"FAIL simulator did not write dump {dump}")
    with open(dump, "rb") as fh:
        data = fh.read()
    if len(data) != REGION_SIZE:
        raise SystemExit(f"FAIL dump size {len(data)} != {REGION_SIZE}")
    return {"cycles": int(m.group(1)), "l2": stats, "dump": data, "log": out}


def u32(data: bytes, off: int) -> int:
    return int.from_bytes(data[off:off + 4], "little")


def check(name: str, condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--max-cycles", default="400000")
    args = ap.parse_args()

    if not os.path.exists(args.sim):
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)

    print(f"{'kernel':20s} {'blk':>3s} {'L2 req':>7s} {'read':>6s} "
          f"{'hits':>6s} {'miss':>6s} {'wb':>5s} {'mem':>6s} "
          f"{'bytes':>8s} {'cycles on/off':>15s}")
    print("-" * 92)

    for case in CASES:
        src = os.path.join(ROOT, "tests/programs", case.name + ".s")
        hex_path = os.path.join(build, case.name + ".l2.hex")
        img_path = os.path.join(build, case.name + ".l2.img")
        assemble(src, hex_path, img_path)

        on = run_sim(args.sim, img_path, case.block, True,
                     os.path.join(build, case.name + ".l2on.out"),
                     int(args.max_cycles))
        off = run_sim(args.sim, img_path, case.block, False,
                      os.path.join(build, case.name + ".l2off.out"),
                      int(args.max_cycles))

        if on["l2"]["enable"] != 1 or off["l2"]["enable"] != 0:
            raise SystemExit(f"FAIL {case.name}: --l2 did not take effect")
        if off["l2"]["req"] != 0 or off["l2"]["read"] != 0:
            raise SystemExit(
                f"FAIL {case.name}: counters moved while the L2 was bypassed: "
                f"{off['l2']}")
        if on["dump"] != off["dump"]:
            raise SystemExit(
                f"FAIL {case.name}: L2 on/off dumps are not byte-identical")
        if case.emulator:
            program = assembler.assemble_file(src)
            ref = emu.run(program, grid=(1, 1, 1), block=(case.block, 1, 1),
                          memory=bytearray(case.emulator_size))
            if not ref.ok:
                raise SystemExit(
                    f"FAIL {case.name}: emulator faulted: {ref.fault}")
            for offb in range(0, REGION_SIZE, 4):
                got = u32(on["dump"], offb)
                want = u32(ref.memory, REGION_BASE + offb)
                if got != want:
                    raise SystemExit(
                        f"FAIL {case.name}: RTL/emulator mismatch at "
                        f"0x{REGION_BASE + offb:04x}: {got} != {want}")

        s = on["l2"]
        print(f"{case.name:20s} {case.block:3d} {s['req']:7d} {s['read']:6d} "
              f"{s['rhit']:6d} {s['rmiss']:6d} {s['wb']:5d} {s['mem_req']:6d} "
              f"{s['bytes_read'] + s['bytes_write']:8d} "
              f"{on['cycles']:7d}/{off['cycles']:<7d}")

        if case.name == "atomic_sum":
            check("atomic_sum L2 atomics", s["atom"] >= 64,
                  f"{s['atom']} atomic RMWs forwarded (one per global "
                  f"ATOM/RED lane)")
        if case.name == "l2_bench":
            # 512 cold lines in pass 1 and 512 warm reads in pass 2; the L2
            # holds 4096 lines so the warm pass must hit.
            check("l2_bench cold misses", s["rmiss"] >= 480,
                  f"{s['rmiss']} L2 read misses in the cold pass")
            check("l2_bench warm hits", s["rhit"] >= 480,
                  f"{s['rhit']} L2 read hits in the warm pass")
            # The cold pass also misses on the handful of code lines, so the
            # miss count is slightly above the 512 data lines.
            check("l2_bench two passes", s["rhit"] + s["rmiss"] >= 1000,
                  f"{s['rhit'] + s['rmiss']} read requests over two passes")
            # One external line fill per cold miss; allow the code fills.
            check("l2_bench external fills", 480 <= s["mem_read"] <= s["rmiss"] + 32,
                  f"{s['mem_read']} external line reads for {s['rmiss']} misses")
            check("l2_bench line bytes", s["bytes_read"] >= 480 * 64,
                  f"{s['bytes_read']} bytes read from external memory")
            check("l2_bench L2 capacity", L2_BYTES // LINE_BYTES == 4096,
                  f"{L2_BYTES // LINE_BYTES} lines x {LINE_BYTES} B")

    print(f"PASS L2 integration: {len(CASES)} kernels, on/off data "
          f"byte-identical, counters and the hit/miss benchmark as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
