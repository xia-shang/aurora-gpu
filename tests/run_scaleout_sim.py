#!/usr/bin/env python3
"""A3.4c opt-in scale-out full-RTL differential.

Exercises the opt-in physical multi-scheduler SIMD / dedicated scalar-uniform
simulator built with e.g.::

    AURORA_SCHED_SIMD=1 AURORA_SCHEDULERS=4 AURORA_WARPS=4 \
    AURORA_RF_BANKS=2 AURORA_OP_COLLECTOR_ENTRIES=2 \
    AURORA_UNIFORM_SCHED=1 AURORA_UNIFORM_REGS=64 \
    JOBS=2 scripts/build_sim.sh

It adapts to the profile reported by the simulator's perf trace:
  * runs the existing AISA corpus word-exact against the reference emulator;
  * for 4 physical slices checks the per-scheduler counters, aggregate sums,
    shared-port/scoreboard evidence and barrier/memory corpus;
  * runs the 64+ uniform-register dedicated-scheduler corpus and checks the
    export ring/evidence read through the existing SCALAR_* host window;
  * when built with wave64/gprs>=64 runs the v2-L/wave64 corpus
    (scaleout_wave64.s and rfwave64.s) byte-exact against the emulator;
  * the default simulator (when supplied) must loudly reject the v2-L/wave64
    and uniform profile kernels.

Usage:
    python3 tests/run_scaleout_sim.py --sim build/obj_dir_simd4_u64_rf2e2/aurora_sim_simd4_u64_rf2e2
    python3 tests/run_scaleout_sim.py --skip-if-missing  # CTest skip (77)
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
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "tests", "rf"))

from aurora_asm import assembler, emu  # noqa: E402

CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
REGION_BASE = 0x1000
REGION_SIZE = 0x1800


def assemble(src: str, image: str) -> None:
    build = os.path.dirname(image)
    os.makedirs(build, exist_ok=True)
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", image + ".hex", "--image", image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def run_sim(sim: str, image: str, *, grid: int, block: int,
            dump: str, trace: str, dump_addr: int, dump_size: int,
            max_cycles: int, expect_fault: bool = False) -> dict:
    cmd = [sim, "--image", image, "--max-cycles", str(max_cycles),
           "--dump", dump, "--dump-addr", hex(dump_addr),
           "--dump-size", hex(dump_size), "--perf-trace", trace,
           "--grid", str(grid), "--block", str(block)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0 and not (expect_fault and proc.returncode == 2):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {os.path.basename(sim)}: exit {proc.returncode}")
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {os.path.basename(sim)}: no cycle/status line")
    status = int(m.group(2), 16)
    if expect_fault:
        if (status & 0x4) == 0:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {os.path.basename(sim)}: expected fault "
                             f"status=0x{status:x}")
    elif (status & 0x2) == 0 or (status & 0x4):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {os.path.basename(sim)}: status=0x{status:x}")
    with open(trace, encoding="utf-8") as fh:
        perf = json.load(fh)
    with open(dump, "rb") as fh:
        data = fh.read()
    return {"cycles": int(m.group(1)), "status": status, "perf": perf,
            "dump": data, "log": out}


def check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise SystemExit(f"FAIL {name}" + (f": {detail}" if detail else ""))
    print(f"ok   {name}" + (f": {detail}" if detail else ""))


def compare_words(name: str, got: bytes, want: bytes, base: int) -> None:
    if len(got) != len(want):
        raise SystemExit(f"FAIL {name}: size {len(got)} != {len(want)}")
    for off in range(0, len(want), 4):
        a = int.from_bytes(got[off:off + 4], "little")
        b = int.from_bytes(want[off:off + 4], "little")
        if a != b:
            raise SystemExit(f"FAIL {name}: mismatch at 0x{base + off:04x}: "
                             f"got 0x{a:08x} want 0x{b:08x}")


def emulate(src: str, grid: int, block: int, lanes: int, gprs: int,
            uniform_regs: int, mem_bytes: int = 0x10000):
    program = assembler.assemble_file(src)
    ref = emu.run(program, grid=(grid, 1, 1), block=(block, 1, 1),
                  memory=bytearray(mem_bytes), lanes=lanes, gprs=gprs,
                  uniform_regs=uniform_regs)
    if not ref.ok:
        raise SystemExit(f"FAIL emulator {src}: {ref.fault}")
    return ref


def profile_from_perf(perf: dict) -> dict:
    cfg = perf["config"]
    rf = perf.get("register_file", {})
    rf_cfg = int(rf.get("cfg", 1))
    gprs = int(rf.get("gprs", 0)) or (64 if (rf_cfg & 0x600) else 32)
    lanes = int(rf.get("lanes", 0)) or int(cfg.get("lanes", 32))
    if lanes == 64 and gprs < 64:
        gprs = 64
    so = perf.get("scale_out", {}) if isinstance(perf.get("scale_out"), dict) else {}
    uniform = bool(so.get("uniform_scheduler", False))
    scalar_cfg = int(so.get("scalar_cfg", 0))
    uregs = ((scalar_cfg >> 8) & 0xFF) if uniform else 16
    if uregs not in (16, 64, 128):
        uregs = 16
    sh = perf.get("scheduler_shell", {})
    sched = int(sh.get("schedulers", 1)) if sh.get("enabled") else 1
    return {"lanes": lanes, "gprs": gprs, "uniform": uniform,
            "uregs": uregs, "schedulers": sched,
            "warps": int(cfg.get("warps_per_cu", 2)),
            "rf_cfg": rf_cfg, "banks": rf_cfg & 0xF,
            "entries": (rf_cfg >> 4) & 0xF,
            "scale_out": so, "scheduler_shell": sh}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build/obj_dir_simd4_u64_rf2e2/aurora_sim_simd4_u64_rf2e2"))
    ap.add_argument("--default-sim", default=os.path.join(
        ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--skip-if-missing", action="store_true")
    ap.add_argument("--max-cycles", type=int, default=600000)
    ap.add_argument("--gprs", type=int, default=0)
    ap.add_argument("--uniform-regs", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=0)
    args = ap.parse_args()
    if not (os.path.isfile(args.sim) and os.access(args.sim, os.X_OK)):
        msg = f"scale-out simulator missing: {args.sim}"
        if args.skip_if_missing:
            print(f"SKIP scaleout_sim_rtl: {msg}")
            return 77
        raise SystemExit(f"FAIL: {msg}")

    work = os.path.join(ROOT, "build", "scaleout-sim")
    os.makedirs(work, exist_ok=True)

    def img(src_name: str) -> str:
        src = os.path.join(ROOT, "tests/programs", src_name)
        out = os.path.join(work, src_name.replace(".s", ".img"))
        assemble(src, out)
        return out

    # Probe vecadd to read the actual profile from the perf trace.
    vec_img = img("vecadd.s")
    probe = run_sim(args.sim, vec_img, grid=1, block=32,
                    dump=os.path.join(work, "probe.out"),
                    trace=os.path.join(work, "probe.json"),
                    dump_addr=REGION_BASE, dump_size=REGION_SIZE,
                    max_cycles=args.max_cycles)
    prof = profile_from_perf(probe["perf"])
    if args.lanes:
        prof["lanes"] = args.lanes
    if args.gprs:
        prof["gprs"] = args.gprs
    if args.uniform_regs:
        prof["uregs"] = args.uniform_regs
    lanes, gprs, uregs = prof["lanes"], prof["gprs"], prof["uregs"]
    print(f"profile: lanes={lanes} gprs={gprs} warps={prof['warps']} "
          f"schedulers={prof['schedulers']} uniform={prof['uniform']} "
          f"uregs={uregs} banks={prof['banks']} entries={prof['entries']}")
    so_probe = probe["perf"].get("scale_out")
    if isinstance(so_probe, dict):
        for k in ("schema", "schedulers", "warps_per_scheduler",
                  "scheduler_simd", "lanes", "gprs", "wave64",
                  "uniform_regs"):
            check(f"scale_out perf schema field {k}", k in so_probe,
                  str(so_probe.get(k)))
        check("scale_out perf schema version",
              so_probe.get("schema") == "aurora.scale_out.v1",
              str(so_probe.get("schema")))
        check("scale_out perf geometry",
              int(so_probe.get("schedulers", 0)) == prof["schedulers"] and
              int(so_probe.get("warps_per_scheduler", 0)) ==
              max(1, prof["warps"] // max(1, prof["schedulers"])) and
              int(so_probe.get("lanes", 0)) == lanes and
              int(so_probe.get("gprs", 0)) == gprs and
              bool(so_probe.get("wave64")) == (lanes == 64) and
              int(so_probe.get("uniform_regs", 0)) == uregs,
              str({k: so_probe.get(k) for k in (
                  "schedulers", "warps_per_scheduler", "lanes", "gprs",
                  "wave64", "uniform_regs")}))
        check("scale_out perf scheduler_simd flag",
              bool(so_probe.get("scheduler_simd")) ==
              (prof["schedulers"] > 1),
              f"schedulers={prof['schedulers']} "
              f"scheduler_simd={so_probe.get('scheduler_simd')}")

    # 1) Existing corpus on the scale-out profile, exact vs emulator.
    corpus = [
        ("vecadd", "vecadd.s", 1, 32, REGION_BASE, REGION_SIZE),
        ("shared_reduce", "shared_reduce.s", 1, 32,
         REGION_BASE, REGION_SIZE),
        ("g3_warp_dual", "g3_warp_dual.s", 1, 64,
         REGION_BASE, REGION_SIZE),
        ("g3_dual_mem", "g3_dual_mem.s", 1, 64,
         REGION_BASE, REGION_SIZE),
        ("g3_divergence", "g3_divergence.s", 1, 32,
         REGION_BASE, REGION_SIZE),
        ("coalesce_128_contig", "coalesce_128_contig.s", 1, 32,
         REGION_BASE, REGION_SIZE),
        ("rf_bank_collector", "rf_bank_collector.s", 1, 64,
         REGION_BASE, REGION_SIZE),
    ]
    if prof["warps"] >= 4:
        corpus.append(("cluster_warps", "cluster_warps.s", 2, 128,
                       0x2000, 0x400))
        corpus.append(("scaleout_simd_warps", "scaleout_simd_warps.s", 1,
                       128, 0x1000, 0x200))
    results = {}
    for name, src_name, grid, block, base, size in corpus:
        src = os.path.join(ROOT, "tests/programs", src_name)
        im = img(src_name)
        ref = emulate(src, grid, block, lanes, gprs, uregs)
        res = run_sim(args.sim, im, grid=grid, block=block,
                      dump=os.path.join(work, name + ".out"),
                      trace=os.path.join(work, name + ".json"),
                      dump_addr=base, dump_size=size,
                      max_cycles=args.max_cycles)
        compare_words(f"{name} scale-out vs emulator", res["dump"],
                      bytes(ref.memory[base:base + size]), base)
        results[name] = res
        print(f"     {name}: cycles={res['cycles']}")

    # 2) Per-scheduler counters and physical-slice evidence.
    if prof["schedulers"] > 1:
        s = prof["schedulers"]
        check("scheduler_shell enabled", prof["scheduler_shell"].get("enabled")
              is True, str(prof["scheduler_shell"].get("enabled")))
        for name in ("g3_warp_dual", "g3_dual_mem", "rf_bank_collector",
                     "scaleout_simd_warps"):
            perf = results[name]["perf"]
            sh = perf["scheduler_shell"]
            ss = int(sh["schedulers"])
            wps = int(sh["warps_per_scheduler"])
            check(f"{name} four-slice geometry", ss == s and wps ==
                  prof["warps"] // s and int(sh["cus"]) ==
                  len(perf["cus"]), f"sched={ss} wps={wps}")
            elig = [int(x) for x in sh["eligible"][:ss]]
            grants = [int(x) for x in sh["grants"][:ss]]
            issues = [int(x) for x in sh["issues"][:ss]]
            stalls = [int(x) for x in sh["stalls"][:ss]]
            for i in range(ss):
                check(f"{name} scheduler {i} grants=issues+stalls",
                      grants[i] == issues[i] + stalls[i],
                      f"{grants[i]}={issues[i]}+{stalls[i]}")
            cu_elig = sum(int(c["scoreboard"]["sched_eligible"])
                          for c in perf["cus"])
            cu_grant = sum(int(c["scoreboard"]["sched_grants"])
                           for c in perf["cus"])
            executed = int(perf["metrics"]["smsp__inst_executed"])
            check(f"{name} eligible sum", sum(elig) == cu_elig,
                  f"{sum(elig)} == {cu_elig}")
            check(f"{name} issue sum == executed",
                  sum(issues) == cu_grant == executed,
                  f"{sum(issues)} == {cu_grant} == {executed}")
            # Determine the active warp count from the corpus block.
            block_by_name = {
                "vecadd": 32, "shared_reduce": 32, "g3_warp_dual": 64,
                "g3_dual_mem": 64, "g3_divergence": 32,
                "coalesce_128_contig": 32, "rf_bank_collector": 64,
                "cluster_warps": 128, "scaleout_simd_warps": 128,
            }
            active = min(prof["warps"], max(
                1, (block_by_name.get(name, 32) + lanes - 1) // lanes))
            active_sched = sorted({w % s for w in range(active)})
            for i in range(ss):
                if i in active_sched:
                    check(f"{name} scheduler {i} active", issues[i] > 0,
                          f"issues={issues[i]}")
                else:
                    check(f"{name} scheduler {i} idle", issues[i] == 0,
                          f"issues={issues[i]}")
        # block128 on the multi-warp corpus exercises every active slice;
        # with N=2 and 4 warps each slice owns two interleaved warps.
        if prof["warps"] >= 4:
            res = results.get("scaleout_simd_warps")
            if res:
                sh = res["perf"]["scheduler_shell"]
                issues = [int(x) for x in sh["issues"][:s]]
                check("scaleout_simd_warps all slices issue",
                      all(x > 0 for x in issues), str(issues))
            res = results.get("cluster_warps")
            if res:
                sh = res["perf"]["scheduler_shell"]
                issues = [int(x) for x in sh["issues"][:s]]
                check("cluster_warps all slices issue",
                      all(x > 0 for x in issues), str(issues))
    else:
        check("single-slice scheduler_shell disabled or legacy",
              not prof["scheduler_shell"].get("enabled", False) or
              int(prof["scheduler_shell"].get("schedulers", 1)) == 1)

    # 2b) Banked RF and operand-collector evidence on the multi-instruction
    # corpus.  One resident warp per SIMD slice cannot prefetch a second warp,
    # so the collector is exercised through its bypass path there; profiles
    # with >=2 resident warps per slice must show real collection cycles.
    rf = results["rf_bank_collector"]["perf"]["register_file"]
    if prof["banks"] > 1:
        rf_cfg_val = int(rf["cfg"])
        check("RF profile cfg reports banks/entries",
              (rf_cfg_val & 0xF) == prof["banks"] and
              ((rf_cfg_val >> 4) & 0xF) == prof["entries"],
              f"cfg=0x{rf_cfg_val:x} banks={prof['banks']} "
              f"entries={prof['entries']}")
        check("banked pair/vector write evidence",
              int(rf["banked_writes"]) > 0,
              f"banked_writes={rf['banked_writes']}")
        if prof["entries"] > 0:
            per_slice = max(1, prof["warps"] // max(1, prof["schedulers"]))
            # The block128 multi-warp corpus has two active warps per slice
            # for N=2/warps=4 (and one per slice for N=4/warps=4); block64
            # has only two active warps total, so use the dedicated corpus
            # when it ran.
            multi = results.get("scaleout_simd_warps")
            rf_multi = multi["perf"]["register_file"] if multi else rf
            active_two = (per_slice > 1 and lanes == 32 and
                          prof["warps"] >= 4 and multi is not None)
            if active_two:
                check("operand collector evidence exercised",
                      int(rf_multi["collector_entered"]) > 0 and
                      int(rf_multi["collector_issued"]) > 0,
                      f"entered={rf_multi['collector_entered']} "
                      f"issued={rf_multi['collector_issued']}")
            else:
                check("single-warp-slice collector bypass evidence",
                      int(rf["collector_bypass"]) > 0,
                      f"bypass={rf['collector_bypass']}")

    # 3) Dedicated scalar/uniform scheduler + 64+ uniform register file.
    if prof["uniform"]:
        src = os.path.join(ROOT, "tests/programs/scaleout_uniform.s")
        im = img("scaleout_uniform.s")
        ref = emulate(src, 1, 32, lanes, gprs, uregs)
        res = run_sim(args.sim, im, grid=1, block=32,
                      dump=os.path.join(work, "scaleout_uniform.out"),
                      trace=os.path.join(work, "scaleout_uniform.json"),
                      dump_addr=0x2000, dump_size=4,
                      max_cycles=args.max_cycles)
        compare_words("scaleout_uniform vs emulator", res["dump"],
                      bytes(ref.memory[0x2000:0x2004]), 0x2000)
        so = res["perf"].get("scale_out", {})
        check("uniform profile scale_out enabled",
              so.get("uniform_scheduler") is True, str(so))
        cfg = int(so.get("scalar_cfg", 0))
        check("uniform profile geometry", ((cfg >> 8) & 0xFF) == uregs and
              (cfg & 1) == 1, f"cfg=0x{cfg:x}")
        check("uniform instruction/read/export evidence",
              int(so.get("insts", 0)) == 4 and
              int(so.get("reads", 0)) == 4 and
              int(so.get("exports", 0)) == 1,
              f"insts={so.get('insts')} reads={so.get('reads')} "
              f"exports={so.get('exports')}")
        check("uniform export ring record",
              int(so.get("accepted", 0)) == 1 and
              int(so.get("occupancy", 0)) == 1 and
              int(so.get("rejects", 0)) == 0,
              f"accepted={so.get('accepted')} occ={so.get('occupancy')} "
              f"rejects={so.get('rejects')}")
        check("uniform emulator export record",
              ref.exports and ref.exports[0] == (0, 0x1234, 0x1234569D),
              str(ref.exports))
        if uregs == 128:
            src128 = os.path.join(ROOT, "tests/programs/scaleout_uniform128.s")
            im128 = img("scaleout_uniform128.s")
            ref128 = emulate(src128, 1, 32, lanes, gprs, uregs)
            res128 = run_sim(
                args.sim, im128, grid=1, block=32,
                dump=os.path.join(work, "scaleout_uniform128.out"),
                trace=os.path.join(work, "scaleout_uniform128.json"),
                dump_addr=0x2000, dump_size=4,
                max_cycles=args.max_cycles)
            compare_words("scaleout_uniform128 vs emulator", res128["dump"],
                          bytes(ref128.memory[0x2000:0x2004]), 0x2000)
            so128 = res128["perf"].get("scale_out", {})
            check("uniform128 profile cfg reports 128",
                  ((int(so128.get("scalar_cfg", 0)) >> 8) & 0xFF) == 128,
                  f"cfg=0x{int(so128.get('scalar_cfg', 0)):x}")
            check("uniform128 instruction/read/export evidence",
                  int(so128.get("insts", 0)) == 4 and
                  int(so128.get("reads", 0)) == 4 and
                  int(so128.get("exports", 0)) == 1,
                  f"insts={so128.get('insts')} reads={so128.get('reads')} "
                  f"exports={so128.get('exports')}")
            check("uniform128 export ring record",
                  int(so128.get("accepted", 0)) == 1 and
                  int(so128.get("occupancy", 0)) == 1 and
                  int(so128.get("rejects", 0)) == 0,
                  f"accepted={so128.get('accepted')} "
                  f"occ={so128.get('occupancy')} "
                  f"rejects={so128.get('rejects')}")

    # 4) Wave64/v2-L and 64/128-GPR corpus when the profile supports it.
    if gprs >= 64:
        src = os.path.join(ROOT, "tests/programs/scaleout_wave64.s")
        im = img("scaleout_wave64.s")
        blocks = [64]
        if lanes == 64 and prof["warps"] >= 2:
            blocks.append(128)
        for block in blocks:
            ref = emulate(src, 1, block, lanes, gprs, uregs)
            base, size = 0x2000, 0x1800
            res = run_sim(args.sim, im, grid=1, block=block,
                          dump=os.path.join(work,
                                            f"scaleout_wave64_b{block}.out"),
                          trace=os.path.join(work,
                                             f"scaleout_wave64_b{block}.json"),
                          dump_addr=base, dump_size=size,
                          max_cycles=args.max_cycles)
            compare_words(f"scaleout_wave64 block{block} vs emulator",
                          res["dump"],
                          bytes(ref.memory[base:base + size]), base)
            print(f"     scaleout_wave64 block{block}: "
                  f"cycles={res['cycles']}")
            if lanes == 64:
                check(f"wave64 block{block} config lanes=64",
                      int(res["perf"]["config"]["lanes"]) == 64)
        if lanes == 64:
            # A3.4b corpus also on the wave64 opt-in build.
            src = os.path.join(ROOT, "tests/programs/../../tests/rf/rfwave64.s")
            src = os.path.join(ROOT, "tests/rf/rfwave64.s")
            im = os.path.join(work, "rfwave64.img")
            assemble(src, im)
            for block in (64, 128):
                if block == 128 and prof["warps"] < 2:
                    continue
                ref = emulate(src, 1, block, 64, gprs, uregs)
                res = run_sim(args.sim, im, grid=1, block=block,
                              dump=os.path.join(work, f"rfwave_b{block}.out"),
                              trace=os.path.join(work, f"rfwave_b{block}.json"),
                              dump_addr=0x2000, dump_size=0x2000,
                              max_cycles=args.max_cycles)
                compare_words(f"rfwave64 block{block} vs emulator",
                              res["dump"],
                              bytes(ref.memory[0x2000:0x4000]), 0x2000)
                check(f"rfwave64 block{block} extended RF cfg",
                      (int(res["perf"]["register_file"]["cfg"]) & 0x400) != 0)

    # 5) Default simulator loud rejection of opt-in-only kernels.
    if os.path.isfile(args.default_sim) and os.access(args.default_sim, os.X_OK):
        def neg(name: str, sname: str, block: int) -> None:
            im = img(sname)
            r = run_sim(args.default_sim, im, grid=1, block=block,
                        dump=os.path.join(work, name + "_def.out"),
                        trace=os.path.join(work, name + "_def.json"),
                        dump_addr=0x2000, dump_size=0x40,
                        max_cycles=30000, expect_fault=True)
            check(f"default simulator rejects {sname} loudly",
                  (r["status"] & 0x4) != 0, f"status=0x{r['status']:x}")
        neg("uniform", "scaleout_uniform.s", 32)
        neg("wave64", "scaleout_wave64.s", 64)
    else:
        print(f"info default simulator absent: {args.default_sim}")

    print("\nPASS scaleout_sim_rtl: physical multi-scheduler corpus exact, "
          "per-scheduler/RF counters exact, uniform 64+ scheduler/export exact, "
          "wave64/v2-L corpus exact when enabled, default rejects opt-in ops")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
