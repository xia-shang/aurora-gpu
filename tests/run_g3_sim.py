#!/usr/bin/env python3
"""RTL system test for the G3.1/G3.6 first microarchitecture increments.

Two directed kernels exercise the new pipeline on the Verilator model:

* ``g3_warp_dual.s`` -- block 64 (two resident warps). Checks the emulator
  golden result and that the per-warp scoreboard tracks exactly the expected
  number of outstanding memory instructions;
* ``g3_smem_bank.s`` -- block 32: a conflict-free, a 2-way and a 32-way
  shared-memory pattern. Checks the data against the emulator and the exact
  bank-probe counters (6 warp accesses, 192 lane-word accesses, 70 bank
  cycles and 64 conflict cycles).

The counters are read from the ``aurora_sim --perf-trace`` JSON
(``docs/perf.md``), so this is the same PMU window a profiler sees.

Usage, after ``scripts/build_sim.sh``::

    python3 tests/run_g3_sim.py
    python3 tests/run_g3_sim.py --sim build/obj_dir/aurora_sim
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

from aurora_asm import assembler, emu  # noqa: E402

REGION_BASE = 0x1000
REGION_SIZE = 0x1500  # 0x1000..0x24ff
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")


def assemble(src: str, out_hex: str, out_image: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", out_hex, "--image", out_image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def run_sim(sim: str, image: str, block: int, dump: str, trace: str,
            max_cycles: int) -> dict:
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--max-cycles", str(max_cycles),
           "--dump", dump, "--dump-addr", hex(REGION_BASE),
           "--dump-size", hex(REGION_SIZE),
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
    if status & 0x2 == 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL kernel did not complete (status=0x{status:x})")
    if not os.path.exists(dump):
        raise SystemExit(f"FAIL simulator did not write dump {dump}")
    with open(trace, encoding="utf-8") as fh:
        perf = json.load(fh)
    return {"cycles": int(m.group(1)), "dump": open(dump, "rb").read(),
            "perf": perf, "log": out}


def u32(data: bytes, addr: int) -> int:
    off = addr - REGION_BASE
    return int.from_bytes(data[off:off + 4], "little")


def check_emulator(name: str, program, block: int, dump: bytes) -> None:
    reference = emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                        memory=bytearray(0x10000))
    if not reference.ok:
        raise SystemExit(f"FAIL {name}: emulator faulted: {reference.fault}")
    for off in range(0, REGION_SIZE, 4):
        # `dump` is region-relative; the emulator memory is absolute.
        got = int.from_bytes(dump[off:off + 4], "little")
        want = int.from_bytes(
            reference.memory[REGION_BASE + off:REGION_BASE + off + 4], "little")
        if got != want:
            raise SystemExit(
                f"FAIL {name}: RTL/emulator mismatch at "
                f"0x{REGION_BASE + off:04x}: RTL {got} != emulator {want}")


def cu_counters(perf: dict) -> tuple[dict, dict]:
    cus = perf["cus"]
    sb = {"dispatches": 0, "completes": 0, "pending_cycles": 0,
          "max_pending": 0, "sched_eligible": 0, "sched_grants": 0}
    smem = {"bank_conflicts": 0, "bank_accesses": 0, "bank_cycles": 0,
            "warp_accesses": 0}
    for cu in cus:
        for k in sb:
            sb[k] += int(cu["scoreboard"][k])
        for k in smem:
            smem[k] += int(cu["shared_memory"][k])
    return sb, smem


def check(name: str, condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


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

    # -- two-warp scoreboard / background LSU ------------------------------
    src = os.path.join(ROOT, "tests/programs/g3_warp_dual.s")
    img = os.path.join(build, "g3_warp_dual.img")
    assemble(src, os.path.join(build, "g3_warp_dual.hex"), img)
    dual = run_sim(args.sim, img, 64, os.path.join(build, "g3_warp_dual.out"),
                   os.path.join(build, "g3_warp_dual_perf.json"),
                   int(args.max_cycles))
    program = assembler.assemble_file(src)
    check_emulator("g3_warp_dual", program, 64, dual["dump"])
    c = [u32(dual["dump"], 0x2000 + 4 * i) for i in range(64)]
    check("g3_warp_dual values", c == [2 * i + 3 for i in range(64)],
          f"C[0..3]={c[:4]} C[63]={c[63]}")
    sb, _ = cu_counters(dual["perf"])
    check("scoreboard dispatches retire", sb["dispatches"] == sb["completes"],
          f"{sb['dispatches']} dispatch / {sb['completes']} complete")
    check("scoreboard single-outstanding", sb["max_pending"] == 1,
          f"max_pending={sb['max_pending']}")
    check("scoreboard tracked latency", sb["pending_cycles"] > 0,
          f"pending_cycles={sb['pending_cycles']}")
    check("scheduler counted eligible warps", sb["sched_eligible"] > 0,
          f"eligible_warp_cycles={sb['sched_eligible']}, "
          f"grants={sb['sched_grants']}")

    # -- shared-memory bank conflicts --------------------------------------
    src = os.path.join(ROOT, "tests/programs/g3_smem_bank.s")
    img = os.path.join(build, "g3_smem_bank.img")
    assemble(src, os.path.join(build, "g3_smem_bank.hex"), img)
    bank = run_sim(args.sim, img, 32, os.path.join(build, "g3_smem_bank.out"),
                   os.path.join(build, "g3_smem_bank_perf.json"),
                   int(args.max_cycles))
    program = assembler.assemble_file(src)
    check_emulator("g3_smem_bank", program, 32, bank["dump"])
    for base, tag in ((0x2000, "conflict-free"), (0x2100, "2-way"),
                      (0x2200, "32-way")):
        base_value = 100 if base == 0x2000 else 200 if base == 0x2100 else 300
        got = [u32(bank["dump"], base + 4 * i) for i in range(32)]
        want = [base_value + i for i in range(32)]
        check(f"g3_smem_bank {tag} values", got == want,
              f"{got[0]}..{got[-1]}")
    _, smem = cu_counters(bank["perf"])
    check("bank probe warp accesses", smem["warp_accesses"] == 6,
          f"{smem['warp_accesses']} == 6")
    check("bank probe lane-word accesses", smem["bank_accesses"] == 192,
          f"{smem['bank_accesses']} == 192")
    check("bank probe bank cycles", smem["bank_cycles"] == 70,
          f"{smem['bank_cycles']} == 70")
    check("bank probe conflict cycles", smem["bank_conflicts"] == 64,
          f"{smem['bank_conflicts']} == 64 (0 + 0 + 1 + 1 + 31 + 31)")

    print(f"\nPASS G3 RTL slice: g3_warp_dual ({dual['cycles']} cycles), "
          f"g3_smem_bank ({bank['cycles']} cycles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
