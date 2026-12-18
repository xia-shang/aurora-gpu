#!/usr/bin/env python3
"""RTL system test for the G3.3b v2 subgroup/warp ops and per-lane EXIT codes.

Kernels (all launched grid (1,1,1), block (32,1,1)):

* ``g3_subgroup.s`` -- ``BALLOT.SYNC``, ``MATCH.ANY`` and all six ``REDUX``
  selectors over the full active mask, then over a 16-lane active mask created
  by a predicted ``KILL``.  Every per-lane store is compared word-for-word with
  ``sw/aurora_asm/emu.py`` and the exact expected values are asserted.
* ``g3_exitcode.s`` -- lanes 0..15 ``EXIT`` with distinct codes; lanes 16..31
  read their own ``S2R %exitcode`` (0 for a running lane, per the reference)
  and store it.  The whole window is compared with the emulator and the
  emulator's 16-entry ``exit_codes`` map is checked.
* ``g3_subgroup_fault.s`` -- a raw ``REDUX`` word with selector 6 must fault
  with ``ILLEGAL_INSTRUCTION`` (code 1).
* ``g3_ballot_divergent_fault.s`` -- ``BALLOT.SYNC`` executed by a split warp
  must fault with ``ILLEGAL_INSTRUCTION`` (code 1).

The RTL does not expose a top-level per-lane exit-code port.  As in the frozen
reference, ``S2R %exitcode`` reads 0 for every lane that can still execute, so
the 16 recorded codes are only observable in the emulator's ``exit_codes``.
The RTL records the same per-lane codes internally (see ``SIMTCore``).

Usage, after ``scripts/build_sim.sh``::

    python3 tests/run_g3_subgroup_sim.py
    python3 tests/run_g3_subgroup_sim.py --sim build/obj_dir/aurora_sim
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

from aurora_asm import assembler, emu, isa  # noqa: E402

REGION_BASE = 0x1000
REGION_SIZE = 0x1800  # 0x1000..0x27ff
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
M32 = (1 << 32) - 1


def assemble(src: str, out_hex: str, out_image: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src, "--isa", "v2",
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


def check(name: str, condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def reference(name: str, program, block: int, dump: bytes) -> emu.Result:
    ref = emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                  memory=bytearray(0x10000))
    if not ref.ok:
        raise SystemExit(f"FAIL {name}: emulator faulted: {ref.fault}")
    for off in range(0, REGION_SIZE, 4):
        got = int.from_bytes(dump[off:off + 4], "little")
        want = int.from_bytes(
            ref.memory[REGION_BASE + off:REGION_BASE + off + 4], "little")
        if got != want:
            raise SystemExit(
                f"FAIL {name}: RTL/emulator mismatch at "
                f"0x{REGION_BASE + off:04x}: RTL {got} != emulator {want}")
    return ref


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--max-cycles", default="200000")
    ap.add_argument("--skip-if-missing", action="store_true",
                    help="exit 77 when the simulator binary is absent")
    args = ap.parse_args()

    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP: simulator not found: {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)
    max_cycles = int(args.max_cycles)

    # -- full-mask and 16-lane-subset subgroup ops --------------------------
    src = os.path.join(ROOT, "tests/programs/g3_subgroup.s")
    img = os.path.join(build, "g3_subgroup.img")
    assemble(src, os.path.join(build, "g3_subgroup.hex"), img)
    sub = run_sim(args.sim, img, 32, os.path.join(build, "g3_subgroup.out"),
                  os.path.join(build, "g3_subgroup_perf.json"), max_cycles)
    program = assembler.assemble_file(src)
    reference("g3_subgroup", program, 32, sub["dump"])

    full = 0x1F0
    for lane in range(32):
        base = 0x1000 + 4 * lane
        check(f"subgroup ballot lane {lane}", u32(sub["dump"], base) == 0xFFFF,
              f"{u32(sub['dump'], base):#x} == 0xffff")
        want_match = 0x0000FFFF if lane < 16 else 0xFFFF0000
        check(f"subgroup match lane {lane}",
              u32(sub["dump"], base + 0x80) == want_match,
              f"{u32(sub['dump'], base + 0x80):#x} == {want_match:#x}")
        check(f"subgroup add lane {lane}", u32(sub["dump"], base + 0x100) == full,
              f"{u32(sub['dump'], base + 0x100)} == {full}")
        check(f"subgroup min lane {lane}",
              u32(sub["dump"], base + 0x180) == (-20) & M32,
              f"{u32(sub['dump'], base + 0x180):#x} == 0x{(-20) & M32:x}")
        check(f"subgroup max lane {lane}", u32(sub["dump"], base + 0x200) == 11,
              f"{u32(sub['dump'], base + 0x200)} == 11")
        check(f"subgroup and lane {lane}", u32(sub["dump"], base + 0x280) == 0,
              f"{u32(sub['dump'], base + 0x280)} == 0")
        check(f"subgroup or lane {lane}", u32(sub["dump"], base + 0x300) == 31,
              f"{u32(sub['dump'], base + 0x300)} == 31")
        check(f"subgroup xor lane {lane}", u32(sub["dump"], base + 0x380) == 0,
              f"{u32(sub['dump'], base + 0x380)} == 0")

        # Phase 1b: MATCH.ANY / REDUX see the divergent path mask, not the warp.
        want_div_match = 0x0000FFFF if lane < 16 else 0xFFFF0000
        want_div_add = 120 if lane < 16 else 376
        check(f"subgroup divergent match lane {lane}",
              u32(sub["dump"], 0x1800 + 4 * lane) == want_div_match,
              f"{u32(sub['dump'], 0x1800 + 4 * lane):#x} == {want_div_match:#x}")
        check(f"subgroup divergent add lane {lane}",
              u32(sub["dump"], 0x1880 + 4 * lane) == want_div_add,
              f"{u32(sub['dump'], 0x1880 + 4 * lane)} == {want_div_add}")

        # Phase 2: lanes >= 16 were killed and must leave the window untouched.
        base2 = 0x1400 + 4 * lane
        if lane < 16:
            check(f"subgroup subset ballot lane {lane}",
                  u32(sub["dump"], base2) == 0x00FF,
                  f"{u32(sub['dump'], base2):#x} == 0xff")
            want_match2 = 0x000F << (4 * (lane >> 2))
            check(f"subgroup subset match lane {lane}",
                  u32(sub["dump"], base2 + 0x80) == want_match2,
                  f"{u32(sub['dump'], base2 + 0x80):#x} == {want_match2:#x}")
            check(f"subgroup subset add lane {lane}",
                  u32(sub["dump"], base2 + 0x100) == 120,
                  f"{u32(sub['dump'], base2 + 0x100)} == 120")
            check(f"subgroup subset min lane {lane}",
                  u32(sub["dump"], base2 + 0x180) == (-8) & M32,
                  f"{u32(sub['dump'], base2 + 0x180):#x} == 0x{(-8) & M32:x}")
            check(f"subgroup subset max lane {lane}",
                  u32(sub["dump"], base2 + 0x200) == 7,
                  f"{u32(sub['dump'], base2 + 0x200)} == 7")
            check(f"subgroup subset and lane {lane}",
                  u32(sub["dump"], base2 + 0x280) == 0,
                  f"{u32(sub['dump'], base2 + 0x280)} == 0")
            check(f"subgroup subset or lane {lane}",
                  u32(sub["dump"], base2 + 0x300) == 15,
                  f"{u32(sub['dump'], base2 + 0x300)} == 15")
            check(f"subgroup subset xor lane {lane}",
                  u32(sub["dump"], base2 + 0x380) == 0,
                  f"{u32(sub['dump'], base2 + 0x380)} == 0")
        else:
            for off in (0, 0x80, 0x100, 0x180, 0x200, 0x280, 0x300, 0x380):
                check(f"subgroup subset untouched lane {lane} off {off:#x}",
                      u32(sub["dump"], base2 + off) == 0,
                      f"{u32(sub['dump'], base2 + off)} == 0")

    # -- per-lane EXIT codes and S2R %exitcode ------------------------------
    src = os.path.join(ROOT, "tests/programs/g3_exitcode.s")
    img = os.path.join(build, "g3_exitcode.img")
    assemble(src, os.path.join(build, "g3_exitcode.hex"), img)
    ex = run_sim(args.sim, img, 32, os.path.join(build, "g3_exitcode.out"),
                 os.path.join(build, "g3_exitcode_perf.json"), max_cycles)
    program = assembler.assemble_file(src)
    ref = reference("g3_exitcode", program, 32, ex["dump"])
    check("exitcode reference records 16 lanes", len(ref.exit_codes) == 16,
          f"{len(ref.exit_codes)} entries")
    check("exitcode reference first non-zero code", ref.exit_code == 1,
          f"{ref.exit_code} == 1")
    for lane in range(16):
        check(f"exitcode reference lane {lane}",
              ref.exit_codes.get((0, 0, lane)) == lane + 1,
              f"{ref.exit_codes.get((0, 0, lane))} == {lane + 1}")
    for lane in range(32):
        base = 0x2000 + 4 * lane
        check(f"exitcode S2R lane {lane}", u32(ex["dump"], base) == 0,
              f"{u32(ex['dump'], base)} == 0")
    for lane in range(16, 32):
        check(f"exitcode running lane {lane}",
              u32(ex["dump"], 0x2080 + 4 * lane) == lane,
              f"{u32(ex['dump'], 0x2080 + 4 * lane)} == {lane}")

    # -- negative: undefined REDUX selector --------------------------------
    src = os.path.join(ROOT, "tests/programs/g3_subgroup_fault.s")
    img = os.path.join(build, "g3_subgroup_fault.img")
    assemble(src, os.path.join(build, "g3_subgroup_fault.hex"), img)
    ref_fault = emu.run(assembler.assemble_file(src), grid=(1, 1, 1),
                        block=(32, 1, 1), memory=bytearray(0x10000))
    check("subgroup_fault reference faults", not ref_fault.ok,
          ref_fault.fault.name if ref_fault.fault else "no fault")
    status, code, _ = run_sim_expect_fault(args.sim, img, 32, max_cycles)
    check("subgroup_fault reports fault", (status & 0x4) != 0,
          f"status={status:#x}")
    check("subgroup_fault fault code", code == 1,
          f"code={code} (ILLEGAL_INSTRUCTION)")

    # -- negative: BALLOT.SYNC on a split warp -----------------------------
    src = os.path.join(ROOT, "tests/programs/g3_ballot_divergent_fault.s")
    img = os.path.join(build, "g3_ballot_divergent_fault.img")
    assemble(src, os.path.join(build, "g3_ballot_divergent_fault.hex"), img)
    ref_fault = emu.run(assembler.assemble_file(src), grid=(1, 1, 1),
                        block=(32, 1, 1), memory=bytearray(0x10000))
    check("ballot_divergent_fault reference faults", not ref_fault.ok,
          ref_fault.fault.name if ref_fault.fault else "no fault")
    status, bcode, _ = run_sim_expect_fault(args.sim, img, 32, max_cycles)
    check("ballot_divergent_fault reports fault", (status & 0x4) != 0,
          f"status={status:#x}")
    check("ballot_divergent_fault fault code", bcode == 1,
          f"code={bcode} (ILLEGAL_INSTRUCTION)")

    # -- negative: reserved fields/operands rejected by both models ---------
    ballot = assembler.assemble("BALLOT.SYNC R2, P0", isa="v2").text_words[0]
    match = assembler.assemble("MATCH.ANY R2, R1", isa="v2").text_words[0]
    redux = assembler.assemble("REDUX.ADD UR2, R1", isa="v2").text_words[0]
    raw_cases = {
        "g3f_ballot_pe": ballot | (1 << isa.SHIFT_PE),
        "g3f_ballot_immform": ballot | (isa.OP_IMM_FORM << isa.SHIFT_OP),
        "g3f_ballot_rduni": ballot | (1 << isa.SHIFT_RD_UNI),
        "g3f_match_imm18": match | (1 << isa.SHIFT_IMM18),
        "g3f_match_ur16": match | (1 << isa.SHIFT_RA_UNI) |
            (16 << isa.SHIFT_RA),
        "g3f_redux_gpr": redux & ~(1 << isa.SHIFT_RD_UNI),
        "g3f_redux_ur16": (redux & ~(31 << isa.SHIFT_RD)) |
            (16 << isa.SHIFT_RD),
        "g3f_redux_reserved_bit": redux | (1 << (isa.SHIFT_IMM18 + 3)),
        "g3f_redux_typ": redux | (1 << isa.SHIFT_TYP),
        "g3f_redux_immform": redux | (isa.OP_IMM_FORM << isa.SHIFT_OP),
    }
    for name, word in raw_cases.items():
        src = os.path.join(build, f"{name}.s")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(f"    .text\n    .kernel {name}\n"
                     f"    .dword 0x{word:016x}\n    EXIT\n")
        img = os.path.join(build, f"{name}.img")
        assemble(src, os.path.join(build, f"{name}.hex"), img)
        ref_raw = emu.run(assembler.assemble_file(src), grid=(1, 1, 1),
                          block=(32, 1, 1), memory=bytearray(0x10000))
        check(f"{name} reference faults", not ref_raw.ok,
              ref_raw.fault.name if ref_raw.fault else "no fault")
        status, rcode, _ = run_sim_expect_fault(args.sim, img, 32, max_cycles)
        check(f"{name} reports fault", (status & 0x4) != 0,
              f"status={status:#x}")
        check(f"{name} fault code",
              rcode == ref_raw.fault.code == 1,
              f"code={rcode}, reference={ref_raw.fault.code}")

    print(f"\nPASS G3.3b RTL slice: g3_subgroup ({sub['cycles']} cycles), "
          f"g3_exitcode ({ex['cycles']} cycles), "
          f"g3_subgroup_fault (code {code}), "
          f"g3_ballot_divergent_fault (code {bcode})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
