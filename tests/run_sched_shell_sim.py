#!/usr/bin/env python3
"""A3.4a opt-in multi-scheduler warp shell full-RTL differential.

Runs the bounded multi-scheduler profile simulator (built with
``AURORA_SCHEDULERS=2|4`` and enough resident warps, optionally combined with
``AURORA_RF_BANKS``/``AURORA_OP_COLLECTOR_ENTRIES``) on an existing AISA
kernel corpus. Every dumped output region must match the fixed-point emulator
word-for-word, and the opt-in top-level ``scheduler_shell`` perf-trace object
must report the configured geometry plus exact per-scheduler eligible / grant
/ issue / stall counters:

* per-scheduler eligible sum equals the aggregate CU scheduler eligible count;
* per-scheduler issue sum equals aggregate issue/grants counts and the single
  shared issue slot's executed-instruction count;
* grants = issues + stalls for each scheduler, and multi-scheduler workloads
  show real arbitration stalls while the single-warp workload attributes all
  issues to scheduler 0;
* optional banked RF / operand-collector counters are exercised when the
  simulator was built with that combined profile.

The default simulator (when supplied) must report the scheduler shell disabled
with zero per-scheduler counters. Negative/unsupported profile combinations are
rejected at configuration/build time (covered by SchedulerShellSpec and the
build-script checks) rather than silently degrading this corpus.

Usage:
    python3 tests/run_sched_shell_sim.py
    python3 tests/run_sched_shell_sim.py --sim build/obj_dir_sched2/aurora_sim_sched2
    python3 tests/run_sched_shell_sim.py --skip-if-missing  # CTest skip (77)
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

CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")


def assemble(src: str, out_img: str) -> None:
    build = os.path.dirname(out_img)
    os.makedirs(build, exist_ok=True)
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", out_img + ".hex", "--image", out_img],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def run_sim(sim: str, image: str, *, grid: int, block: int,
            dump: str, trace: str, dump_addr: int, dump_size: int,
            max_cycles: int) -> dict:
    cmd = [sim, "--image", image, "--max-cycles", str(max_cycles),
           "--dump", dump, "--dump-addr", hex(dump_addr),
           "--dump-size", hex(dump_size), "--perf-trace", trace]
    if grid == 1:
        cmd += ["--grid", str(grid), "--block", str(block)]
    else:
        # Multi-workgroup launches use the 3-D launch register path.
        cmd += ["--grid", str(grid), "--block", str(block)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {os.path.basename(sim)}: exit {proc.returncode}")
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {os.path.basename(sim)}: no cycle/status line")
    status = int(m.group(2), 16)
    if status & 0x2 == 0 or status & 0x4:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {os.path.basename(sim)}: status=0x{status:x}")
    with open(trace, encoding="utf-8") as fh:
        perf = json.load(fh)
    with open(dump, "rb") as fh:
        data = fh.read()
    return {"cycles": int(m.group(1)), "perf": perf, "dump": data, "log": out}


def check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}" + (f": {detail}" if detail else ""))


def compare_words(name: str, got: bytes, want: bytes, base: int) -> None:
    if len(got) != len(want):
        raise SystemExit(f"FAIL {name}: dump size {len(got)} != {len(want)}")
    for off in range(0, len(want), 4):
        a = int.from_bytes(got[off:off + 4], "little")
        b = int.from_bytes(want[off:off + 4], "little")
        if a != b:
            raise SystemExit(
                f"FAIL {name}: mismatch at 0x{base + off:04x}: "
                f"got 0x{a:08x} want 0x{b:08x}")


def emulate(src: str, grid: int, block: int, mem_bytes: int = 0x40000):
    program = assembler.assemble_file(src)
    ref = emu.run(program, grid=(grid, 1, 1), block=(block, 1, 1),
                  memory=bytearray(mem_bytes))
    if not ref.ok:
        raise SystemExit(f"FAIL emulator {src}: {ref.fault}")
    return ref


def shell_summary(perf: dict, enabled: bool) -> dict:
    sh = perf.get("scheduler_shell")
    if not isinstance(sh, dict):
        raise SystemExit("FAIL perf trace missing scheduler_shell object")
    check("scheduler_shell enabled state",
          bool(sh.get("enabled")) == enabled,
          f"enabled={sh.get('enabled')} expected={enabled}")
    for k in ("eligible", "grants", "issues", "stalls"):
        vals = sh.get(k)
        if not isinstance(vals, list) or len(vals) != 4:
            raise SystemExit(f"FAIL scheduler_shell.{k} must be 4 ints: {vals}")
        # Unused slots are tied to zero.
        s = int(sh["schedulers"])
        for i in range(s, 4):
            check(f"scheduler_shell unused slot {k}[{i}] zero",
                  int(vals[i]) == 0, str(vals[i]))
    return sh


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build/obj_dir_sched2/aurora_sim_sched2"))
    ap.add_argument("--default-sim", default=os.path.join(
        ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--schedulers", type=int, default=0,
                    help="expected scheduler count (default: infer from trace)")
    ap.add_argument("--warps", type=int, default=0,
                    help="expected resident warps/CU (default: infer)")
    ap.add_argument("--skip-if-missing", action="store_true")
    ap.add_argument("--max-cycles", type=int, default=400000)
    args = ap.parse_args()

    if not (os.path.isfile(args.sim) and os.access(args.sim, os.X_OK)):
        msg = f"multi-scheduler simulator missing: {args.sim}"
        if args.skip_if_missing:
            print(f"SKIP scheduler_shell_sim_rtl: {msg}")
            return 77
        raise SystemExit(f"FAIL: {msg}")

    build = os.path.join(ROOT, "build")
    work = os.path.join(build, "sched-shell-sim")
    os.makedirs(work, exist_ok=True)

    # (name, source basename, grid, block, dump addr, dump size)
    corpus = [
        ("vecadd", "vecadd.s", 1, 32, 0x1000, 0x1800),
        ("shared_reduce", "shared_reduce.s", 1, 32, 0x1000, 0x1800),
        ("g3_warp_dual", "g3_warp_dual.s", 1, 64, 0x1000, 0x1800),
        ("g3_dual_mem", "g3_dual_mem.s", 1, 64, 0x1000, 0x1800),
        ("g3_divergence", "g3_divergence.s", 1, 32, 0x1000, 0x1800),
        ("coalesce_128_contig", "coalesce_128_contig.s", 1, 32,
         0x1000, 0x2000),
        ("rf_bank_collector", "rf_bank_collector.s", 1, 64,
         0x1000, 0x2000),
    ]

    results: dict[str, dict] = {}
    for name, src_name, grid, block, base, size in corpus:
        src = os.path.join(ROOT, "tests/programs", src_name)
        img = os.path.join(work, name + ".img")
        assemble(src, img)
        ref = emulate(src, grid, block)
        res = run_sim(args.sim, img, grid=grid, block=block,
                      dump=os.path.join(work, name + ".out"),
                      trace=os.path.join(work, name + ".json"),
                      dump_addr=base, dump_size=size,
                      max_cycles=args.max_cycles)
        compare_words(f"{name} opt-in vs emulator", res["dump"],
                      bytes(ref.memory[base:base + size]), base)
        perf = res["perf"]
        cfg = perf["config"]
        sh = shell_summary(perf, True)
        s = int(sh["schedulers"])
        warps = int(cfg["warps_per_cu"])
        check(f"{name} geometry",
              s in (2, 4) and warps >= s and warps % s == 0,
              f"schedulers={s} warps={warps}")
        if args.schedulers:
            check(f"{name} expected schedulers", s == args.schedulers,
                  f"{s} == {args.schedulers}")
        if args.warps:
            check(f"{name} expected warps/CU", warps == args.warps,
                  f"{warps} == {args.warps}")
        check(f"{name} warps_per_scheduler",
              int(sh["warps_per_scheduler"]) == warps // s,
              f"{sh['warps_per_scheduler']} == {warps}/{s}")
        check(f"{name} cus field", int(sh["cus"]) == len(perf["cus"]),
              f"{sh['cus']} == {len(perf['cus'])}")
        check(f"{name} config num_cus", int(cfg["num_cus"]) == 1,
              f"{cfg['num_cus']} == 1")

        elig = [int(x) for x in sh["eligible"][:s]]
        grants = [int(x) for x in sh["grants"][:s]]
        issues = [int(x) for x in sh["issues"][:s]]
        stalls = [int(x) for x in sh["stalls"][:s]]
        cu_sched_elig = sum(int(cu["scoreboard"]["sched_eligible"])
                            for cu in perf["cus"])
        cu_sched_grants = sum(int(cu["scoreboard"]["sched_grants"])
                              for cu in perf["cus"])
        abstract_issued = int(perf["metrics"]["smsp__inst_executed"])
        abstract_elig = int(
            perf["metrics"]["smsp__scheduler_eligible_warp_cycles"])
        check(f"{name} per-scheduler eligible sum == CU aggregate",
              sum(elig) == cu_sched_elig == abstract_elig,
              f"{sum(elig)} == {cu_sched_elig} == {abstract_elig}")
        check(f"{name} per-scheduler issues sum == CU grants == executed",
              sum(issues) == cu_sched_grants == abstract_issued,
              f"{sum(issues)} == {cu_sched_grants} == {abstract_issued}")
        for i in range(s):
            check(f"{name} scheduler {i} grants = issues + stalls",
                  grants[i] == issues[i] + stalls[i],
                  f"{grants[i]} == {issues[i]} + {stalls[i]}")
            check(f"{name} scheduler {i} eligible >= issues",
                  elig[i] >= issues[i], f"{elig[i]} >= {issues[i]}")

        active_warps = min(warps, max(1, block // 32))
        active_sched = sorted({w % s for w in range(active_warps)})
        for i in range(s):
            if i in active_sched:
                check(f"{name} scheduler {i} active issues", issues[i] > 0,
                      f"issues={issues[i]}")
            else:
                check(f"{name} scheduler {i} idle", issues[i] == 0,
                      f"issues={issues[i]}")
        if len(active_sched) > 1:
            check(f"{name} shared-slot arbitration stalls",
                  sum(stalls) > 0, f"stalls={stalls} grants={grants}")
        results[name] = res

    # Wider 4-warp workgroup corpus when the opt-in build has >= 4 warps.
    opt_cfg = results["g3_dual_mem"]["perf"]
    warps = int(opt_cfg["config"]["warps_per_cu"])
    if warps >= 4:
        src = os.path.join(ROOT, "tests/programs/cluster_warps.s")
        img = os.path.join(work, "cluster_warps.img")
        assemble(src, img)
        ref = emulate(src, 2, 128)
        res = run_sim(args.sim, img, grid=2, block=128,
                      dump=os.path.join(work, "cluster_warps.out"),
                      trace=os.path.join(work, "cluster_warps.json"),
                      dump_addr=0x2000, dump_size=0x400,
                      max_cycles=args.max_cycles)
        compare_words("cluster_warps opt-in vs emulator", res["dump"],
                      bytes(ref.memory[0x2000:0x2400]), 0x2000)
        sh = shell_summary(res["perf"], True)
        s = int(sh["schedulers"])
        issues = [int(x) for x in sh["issues"][:s]]
        stalls = [int(x) for x in sh["stalls"][:s]]
        check("cluster_warps all schedulers issue",
              all(v > 0 for v in issues), f"issues={issues}")
        check("cluster_warps shared-slot stalls",
              sum(stalls) > 0, f"stalls={stalls}")
        results["cluster_warps"] = res

    # Optional combined banked-RF / operand-collector interaction evidence.
    rf = results["rf_bank_collector"]["perf"]["register_file"]
    banks = int(rf["cfg"]) & 0xF
    entries = (int(rf["cfg"]) >> 4) & 0xF
    check("combined profile RF geometry valid",
          banks in (1, 2, 4, 8) and entries in (0, 1, 2, 4),
          f"banks={banks} entries={entries} cfg=0x{int(rf['cfg']):x}")
    if banks > 1 or entries > 0:
        check("combined RF+shell collector issued",
              int(rf["collector_issued"]) > 0 and int(rf["reads"]) > 0,
              f"issued={rf['collector_issued']} reads={rf['reads']} "
              f"stalls={rf['collector_stalls']}")
        if banks > 1:
            check("combined RF+shell bank conflicts",
                  int(rf["bank_conflicts"]) > 0,
                  f"conflicts={rf['bank_conflicts']}")
        if entries > 0:
            check("combined RF+shell banked pair writes",
                  int(rf["banked_writes"]) > 0,
                  f"writes={rf['banked_writes']}")

    # Default model (when present) must keep the legacy scheduler report.
    if os.path.isfile(args.default_sim) and os.access(args.default_sim, os.X_OK):
        src = os.path.join(ROOT, "tests/programs/g3_dual_mem.s")
        img = os.path.join(work, "g3_dual_mem.img")
        ref = emulate(src, 1, 64)
        res = run_sim(args.default_sim, img, grid=1, block=64,
                      dump=os.path.join(work, "default_dual.out"),
                      trace=os.path.join(work, "default_dual.json"),
                      dump_addr=0x1000, dump_size=0x1800,
                      max_cycles=args.max_cycles)
        compare_words("default g3_dual_mem vs emulator", res["dump"],
                      bytes(ref.memory[0x1000:0x2800]), 0x1000)
        dsh = shell_summary(res["perf"], False)
        check("default scheduler_shell geometry legacy",
              int(dsh["schedulers"]) == 1 and
              int(dsh["warps_per_scheduler"]) == int(
                  res["perf"]["config"]["warps_per_cu"]) and
              int(dsh["warps_per_scheduler"]) == 2,
              f"schedulers={dsh['schedulers']} "
              f"wps={dsh['warps_per_scheduler']}")
        for k in ("eligible", "grants", "issues", "stalls"):
            check(f"default scheduler_shell {k} zero",
                  all(int(x) == 0 for x in dsh[k]), str(dsh[k]))
        check("default g3_dual_mem scoreboard contract",
              int(res["perf"]["cus"][0]["scoreboard"]["max_pending"]) >= 2,
              f"max_pending="
              f"{res['perf']['cus'][0]['scoreboard']['max_pending']}")
    else:
        print(f"info default simulator absent: {args.default_sim}")

    cycles = {k: int(v["perf"]["metrics"]["sm__cycles_grid"])
              for k, v in results.items()}
    print("\ncycle summary (grid cycles):")
    for k, v in cycles.items():
        print(f"  {k:20s} {v:6d}")
    print("\nPASS scheduler_shell_sim_rtl: corpus word-exact vs emulator, "
          "per-scheduler counters/geometry exact, single shared issue slot, "
          "default legacy report unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
