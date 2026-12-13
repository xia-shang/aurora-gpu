#!/usr/bin/env python3
"""RTL system test for the G3.1/G3.6 first microarchitecture increments.

Two directed kernels exercise the new pipeline on the Verilator model:

* ``g3_warp_dual.s`` -- block 64 (two resident warps). Checks the emulator
  golden result and that the per-warp scoreboard tracks the expected
  outstanding memory instructions;
* ``g3_dual_mem.s`` -- block 64: every thread issues two global loads. Checks
  the emulator result and that the multi-slot LSU reaches ``max_pending >= 2``
  (two warps with a live memory instruction). With ``--baseline-sim`` the same
  image is run on a single-slot A/B build and the runner requires the multi-slot
  build to use fewer cycles and no more long-scoreboard stall cycles;
* ``g3_smem_bank.s`` -- block 32: a conflict-free, a 2-way and a 32-way
  shared-memory pattern. Checks the data against the emulator and the exact
  bank-probe counters (6 warp accesses, 192 lane-word accesses, 70 bank
  cycles and 64 conflict cycles);
* ``g3_divergence.s`` -- block 32: a nested data-dependent if/else and a
  per-lane ``PBREAK`` loop inside a BSSY/BSYNC region. Checks the whole output
  region against the emulator, the reconverged ``%lanemask`` and every lane's
  expected value;
* ``g3_divergence_peel.s`` -- ten divergent branches peel one lane each into
  the same region, accumulating ten pending continuations; checks deep LIFO
  draining and reconvergence;
* ``g3_divergence_fault.s`` -- a divergent branch with no open region must
  fault with ``ILLEGAL_INSTRUCTION`` (code 1).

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
REGION_SIZE = 0x1800  # 0x1000..0x27ff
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


def run_sim_expect_fault(sim: str, image: str, block: int,
                         max_cycles: int) -> tuple[int, int, str]:
    """Run a negative vector and return (status, fault_code, log)."""
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--max-cycles", str(max_cycles)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit("FAIL could not parse simulator cycle/status line")
    status = int(m.group(2), 16)
    fm = re.search(r"fault: code=(\d+)", out)
    code = int(fm.group(1)) if fm else -1
    return status, code, out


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
    ap.add_argument("--baseline-sim",
                    help="optional single-slot (AURORA_LSU_SLOTS=1) A/B binary")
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
    check("scoreboard tracked latency", sb["pending_cycles"] > 0,
          f"pending_cycles={sb['pending_cycles']}")
    check("scheduler counted eligible warps", sb["sched_eligible"] > 0,
          f"eligible_warp_cycles={sb['sched_eligible']}, "
          f"grants={sb['sched_grants']}")

    # -- multi-slot LSU: two warps, two global loads ------------------------
    src = os.path.join(ROOT, "tests/programs/g3_dual_mem.s")
    img = os.path.join(build, "g3_dual_mem.img")
    assemble(src, os.path.join(build, "g3_dual_mem.hex"), img)
    dualmem = run_sim(args.sim, img, 64,
                      os.path.join(build, "g3_dual_mem.out"),
                      os.path.join(build, "g3_dual_mem_perf.json"),
                      int(args.max_cycles))
    program = assembler.assemble_file(src)
    check_emulator("g3_dual_mem", program, 64, dualmem["dump"])
    dm = [u32(dualmem["dump"], 0x2000 + 4 * i) for i in range(64)]
    check("g3_dual_mem values", dm == [1000 + 2 * i for i in range(64)],
          f"C[0..3]={dm[:4]} C[63]={dm[63]}")
    sbd, _ = cu_counters(dualmem["perf"])
    check("g3_dual_mem dispatches retire", sbd["dispatches"] == sbd["completes"],
          f"{sbd['dispatches']} dispatch / {sbd['completes']} complete")
    check("multi-slot outstanding warps", sbd["max_pending"] >= 2,
          f"max_pending={sbd['max_pending']} (need >= 2)")
    check("multi-slot tracked latency", sbd["pending_cycles"] > 0,
          f"pending_cycles={sbd['pending_cycles']}")
    dm_cycles = int(dualmem["perf"]["metrics"]["sm__cycles_grid"])
    if args.baseline_sim:
        baseline = run_sim(args.baseline_sim, img, 64,
                           os.path.join(build, "g3_dual_mem_base.out"),
                           os.path.join(build, "g3_dual_mem_base_perf.json"),
                           int(args.max_cycles))
        check_emulator("g3_dual_mem baseline", program, 64, baseline["dump"])
        # Compare kernel grid cycles, not the simulator's fixed setup overhead.
        main_cycles = int(dualmem["perf"]["metrics"]["sm__cycles_grid"])
        base_cycles = int(baseline["perf"]["metrics"]["sm__cycles_grid"])
        check("multi-slot cycles", main_cycles < base_cycles,
              f"{main_cycles} < {base_cycles} kernel grid cycles (single-slot)")
        key = "smsp__warp_issue_stalled_long_scoreboard"
        main_stall = int(dualmem["perf"]["metrics"][key])
        base_stall = int(baseline["perf"]["metrics"][key])
        check("multi-slot long-scoreboard stalls", main_stall < base_stall,
              f"{main_stall} < {base_stall} (single-slot)")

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

    # -- mask stack divergence and reconvergence ---------------------------
    src = os.path.join(ROOT, "tests/programs/g3_divergence.s")
    img = os.path.join(build, "g3_divergence.img")
    assemble(src, os.path.join(build, "g3_divergence.hex"), img)
    div = run_sim(args.sim, img, 32, os.path.join(build, "g3_divergence.out"),
                  os.path.join(build, "g3_divergence_perf.json"),
                  int(args.max_cycles))
    program = assembler.assemble_file(src)
    check_emulator("g3_divergence", program, 32, div["dump"])
    full_mask = (1 << 32) - 1
    for lane in range(32):
        if lane & 1:
            want = 1 + (0x20 if not (lane & 2) else 0x10)
        else:
            want = 2 + (0x80 if not (lane & 2) else 0x40)
        got = u32(div["dump"], 0x2000 + 4 * lane)
        check(f"g3_divergence nested-if lane {lane}", got == want,
              f"{got:#x} == {want:#x}")
        limit = 2 + (lane & 3)
        got_count = u32(div["dump"], 0x2200 + 4 * lane)
        got_sum = u32(div["dump"], 0x2300 + 4 * lane)
        check(f"g3_divergence pbreak lane {lane}",
              (got_count, got_sum) == (limit, limit * (limit - 1) // 2),
              f"count={got_count} sum={got_sum} limit={limit}")
        for base in (0x2100, 0x2400):
            got_mask = u32(div["dump"], base + 4 * lane)
            check(f"g3_divergence mask {base:#x} lane {lane}",
                  got_mask == full_mask, f"{got_mask:#x} == {full_mask:#x}")
        want_inv = 0x20 if (lane & 1) else 0x10
        got_inv = u32(div["dump"], 0x2500 + 4 * lane)
        check(f"g3_divergence inverted-pred lane {lane}", got_inv == want_inv,
              f"{got_inv:#x} == {want_inv:#x}")
        got_inv_mask = u32(div["dump"], 0x2600 + 4 * lane)
        check(f"g3_divergence inverted-pred mask lane {lane}",
              got_inv_mask == full_mask, f"{got_inv_mask:#x} == {full_mask:#x}")

    # -- deep continuation LIFO: 10 pendings in one region -----------------
    src = os.path.join(ROOT, "tests/programs/g3_divergence_peel.s")
    img = os.path.join(build, "g3_divergence_peel.img")
    assemble(src, os.path.join(build, "g3_divergence_peel.hex"), img)
    peel = run_sim(args.sim, img, 32, os.path.join(build, "g3_divergence_peel.out"),
                   os.path.join(build, "g3_divergence_peel_perf.json"),
                   int(args.max_cycles))
    program = assembler.assemble_file(src)
    check_emulator("g3_divergence_peel", program, 32, peel["dump"])
    for lane in range(32):
        want = 0 if lane < 10 else 0x100
        got = u32(peel["dump"], 0x2000 + 4 * lane)
        check(f"g3_divergence_peel lane {lane}", got == want,
              f"{got:#x} == {want:#x}")
        got_mask = u32(peel["dump"], 0x2100 + 4 * lane)
        check(f"g3_divergence_peel mask lane {lane}", got_mask == full_mask,
              f"{got_mask:#x} == {full_mask:#x}")

    # -- negative vector: divergent branch without a region ----------------
    src = os.path.join(ROOT, "tests/programs/g3_divergence_fault.s")
    img = os.path.join(build, "g3_divergence_fault.img")
    assemble(src, os.path.join(build, "g3_divergence_fault.hex"), img)
    status, code, log = run_sim_expect_fault(args.sim, img, 32,
                                             int(args.max_cycles))
    check("g3_divergence_fault reports fault", (status & 0x4) != 0,
          f"status={status:#x}")
    check("g3_divergence_fault fault code", code == 1,
          f"code={code} (ILLEGAL_INSTRUCTION)")

    print(f"\nPASS G3 RTL slice: g3_warp_dual ({dual['cycles']} cycles), "
          f"g3_dual_mem ({dm_cycles} grid cycles, "
          f"max_pending={sbd['max_pending']}), "
          f"g3_smem_bank ({bank['cycles']} cycles), "
          f"g3_divergence ({div['cycles']} cycles), "
          f"g3_divergence_peel ({peel['cycles']} cycles), "
          f"g3_divergence_fault (code {code})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
