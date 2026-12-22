#!/usr/bin/env python3
"""A3.4b opt-in 64-GPR physical RF / wave64 execution full-RTL differential.

Build the opt-in simulator with
``AURORA_RF_GPRS=64 AURORA_RF_WAVE64=1 AURORA_RF_BANKS=2
AURORA_OP_COLLECTOR_ENTRIES=2 JOBS=2 scripts/build_sim.sh``.  The test runs a
directed v2-L / high-register / 64-lane kernel at block 64 and block 128 and
compares every dumped word against the independent model in
``tests/rf/rfwave_model.py``.  It also checks:

* the opt-in ``RF_CFG`` extension bits and ``register_file`` perf-trace
  evidence (64 GPRs, 64 lanes, wave64, long/v2-L instructions, high-register
  reads/writes, vector groups/writeback cycles, bank conflicts and collector
  issue/bypass), with no new MMIO window;
* runtime ``RF_CTL`` collector-disable still produces exact outputs and keeps
  long-instruction/high-register behavior;
* lane-local existing AISA corpus output matches the reference emulator on the
  wave64 opt-in model (proving 64-lane memory/ALU execution);
* the default simulator rejects the v2-L kernel loudly (fault status) and
  reports no extended RF/wave64 profile.

Usage:
    python3 tests/run_rfwave_sim.py
    python3 tests/run_rfwave_sim.py --sim build/obj_dir_rf_g64w64b2e2/aurora_sim_rf_g64w64b2e2
    python3 tests/run_rfwave_sim.py --skip-if-missing   # CTest skip (77)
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
sys.path.insert(0, os.path.join(ROOT, "tests", "rf"))

from aurora_asm import assembler, emu  # noqa: E402
from rfwave_model import run_wave64  # noqa: E402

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
            max_cycles: int, expect_fault: bool = False,
            script: str | None = None) -> dict:
    cmd = [sim, "--image", image, "--max-cycles", str(max_cycles),
           "--dump", dump, "--dump-addr", hex(dump_addr),
           "--dump-size", hex(dump_size), "--perf-trace", trace]
    if script:
        cmd += ["--script", script]
    else:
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
    cycles = int(m.group(1))
    status = int(m.group(2), 16)
    if expect_fault:
        if (status & 0x4) == 0:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {os.path.basename(sim)}: expected fault, "
                             f"status=0x{status:x}")
    elif (status & 0x2) == 0 or (status & 0x4):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {os.path.basename(sim)}: status=0x{status:x}")
    with open(trace, encoding="utf-8") as fh:
        perf = json.load(fh)
    with open(dump, "rb") as fh:
        data = fh.read()
    return {"cycles": cycles, "status": status, "perf": perf,
            "dump": data, "log": out}


def check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise SystemExit(f"FAIL {name}" + (f": {detail}" if detail else ""))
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


def emulate(src: str, grid: int, block: int, mem_bytes: int = 0x10000):
    program = assembler.assemble_file(src)
    ref = emu.run(program, grid=(grid, 1, 1), block=(block, 1, 1),
                  memory=bytearray(mem_bytes))
    if not ref.ok:
        raise SystemExit(f"FAIL emulator {src}: {ref.fault}")
    return ref


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build/obj_dir_rf_g64w64b2e2/aurora_sim_rf_g64w64b2e2"))
    ap.add_argument("--default-sim", default=os.path.join(
        ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--banks", type=int, default=2)
    ap.add_argument("--entries", type=int, default=2)
    ap.add_argument("--skip-if-missing", action="store_true")
    ap.add_argument("--max-cycles", type=int, default=300000)
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        msg = f"wave64 RF simulator missing: {args.sim}"
        if args.skip_if_missing:
            print(f"SKIP rfwave_sim_rtl: {msg}")
            return 77
        raise SystemExit(f"FAIL: {msg}")

    build = os.path.join(ROOT, "build")
    work = os.path.join(build, "rfwave-sim")
    os.makedirs(work, exist_ok=True)
    src = os.path.join(ROOT, "tests/rf/rfwave64.s")
    img = os.path.join(work, "rfwave64.img")
    assemble(src, img)

    # 1) Independent model vs full RTL at block 64 (one wave64 warp) and
    #    block 128 (two wave64 warps, barrier across both).
    base, size = 0x2000, 0x2000
    for block in (64, 128):
        ref = run_wave64(src, block=block, memory_size=0x4000)
        check(f"model block{block} no fault", ref.fault is None,
              str(ref.fault))
        want = bytes(ref.memory[base:base + size])
        res = run_sim(args.sim, img, grid=1, block=block,
                      dump=os.path.join(work, f"rfwave_b{block}.out"),
                      trace=os.path.join(work, f"rfwave_b{block}.json"),
                      dump_addr=base, dump_size=size,
                      max_cycles=args.max_cycles)
        compare_words(f"wave64 block{block} RTL vs independent model",
                      res["dump"], want, base)
        perf = res["perf"]
        cfg = perf["config"]
        check(f"block{block} sim config wave64", int(cfg["lanes"]) == 64,
              f"lanes={cfg['lanes']}")
        rf = perf["register_file"]
        rf_cfg = int(rf["cfg"])
        check(f"block{block} RF_CFG extended bits",
              (rf_cfg & 0xf) == args.banks and
              ((rf_cfg >> 4) & 0xf) == args.entries and
              (rf_cfg & 0x100) != 0 and (rf_cfg & 0x200) != 0 and
              (rf_cfg & 0x400) != 0,
              f"cfg=0x{rf_cfg:x}")
        check(f"block{block} RF_CTL enabled", int(rf["ctl"]) == 1,
              f"ctl={rf['ctl']}")
        for k in ("gprs", "lanes", "wave64", "banks", "collector_entries",
                  "long_insts", "long_alu", "long_vec", "high_reads",
                  "high_writes", "vec_groups", "vec_wb_cycles", "rejects"):
            check(f"block{block} perf register_file.{k} present",
                  k in rf, str(rf.get(k)))
        check(f"block{block} extended geometry",
              int(rf["gprs"]) == 64 and int(rf["lanes"]) == 64 and
              rf["wave64"] is True and int(rf["banks"]) == args.banks and
              int(rf["collector_entries"]) == args.entries,
              f"gprs={rf['gprs']} lanes={rf['lanes']} wave64={rf['wave64']}")
        for k in ("long_insts", "long_alu", "long_vec", "high_reads",
                  "high_writes", "vec_groups", "vec_wb_cycles"):
            check(f"block{block} RF wave {k} nonzero", int(rf[k]) > 0,
                  f"{k}={rf[k]}")
        check(f"block{block} no rejected long instructions",
              int(rf["rejects"]) == 0, f"rejects={rf['rejects']}")
        check(f"block{block} RF banked writes nonzero",
              int(rf["banked_writes"]) > 0,
              f"banked_writes={rf['banked_writes']}")
        if block >= 128:
            # Two active wave64 warps allow the collector to prefetch the
            # non-executing warp's long/vector instructions.
            for k in ("reads", "uniform_reads", "conflict_cycles",
                      "collect_cycles", "collector_entered",
                      "collector_issued"):
                check(f"block{block} RF {k} nonzero", int(rf[k]) > 0,
                      f"{k}={rf[k]}")
            if args.banks == 2:
                check(f"block{block} RF bank conflicts nonzero",
                      int(rf["bank_conflicts"]) > 0,
                      f"conflicts={rf['bank_conflicts']}")
            check(f"block{block} RF last evidence valid",
                  (int(rf["last_info"]) >> 25) & 1 == 1,
                  f"last_info=0x{rf['last_info']:x}")
        else:
            # One active warp has no non-executing ready warp to prefetch.
            check(f"block{block} collector bypass path",
                  int(rf["collector_entered"]) == 0 and
                  int(rf["collector_bypass"]) > 0,
                  f"entered={rf['collector_entered']} "
                  f"bypass={rf['collector_bypass']}")
        print(f"     block{block}: RTL grid cycles={res['cycles']} "
              f"model insts={ref.instructions}")

        # Runtime collector disable: exact outputs and long/high evidence
        # remain while collector counters are zero.
        if block == 128:
            script = os.path.join(work, "rfwave_disable.script")
            with open(script, "w", encoding="utf-8") as fh:
                fh.write("W 0x20a4 0\nL 0 1 128 0 0\n")
            dis = run_sim(args.sim, img, grid=1, block=128,
                          dump=os.path.join(work, "rfwave_disable.out"),
                          trace=os.path.join(work, "rfwave_disable.json"),
                          dump_addr=base, dump_size=size,
                          max_cycles=args.max_cycles, script=script)
            compare_words("RF_CTL disable wave64 vs independent model",
                          dis["dump"], want, base)
            drf = dis["perf"]["register_file"]
            check("RF_CTL disable ctl bit clear", int(drf["ctl"]) == 0,
                  f"ctl={drf['ctl']}")
            check("RF_CTL disable legacy fetch path",
                  int(drf["collector_issued"]) == 0 and
                  int(drf["collector_entered"]) == 0 and
                  int(drf["reads"]) == 0 and
                  int(drf["collector_bypass"]) > 0,
                  f"issued={drf['collector_issued']} "
                  f"entered={drf['collector_entered']} reads={drf['reads']} "
                  f"bypass={drf['collector_bypass']}")
            check("RF_CTL disable keeps long/high-register behavior",
                  int(drf["long_insts"]) > 0 and
                  int(drf["high_reads"]) > 0 and
                  int(drf["high_writes"]) > 0 and
                  int(drf["vec_groups"]) > 0,
                  f"long={drf['long_insts']} hr={drf['high_reads']} "
                  f"hw={drf['high_writes']} vec={drf['vec_groups']}")
            check("RF_CTL disable keeps banked writes",
                  int(drf["banked_writes"]) > 0,
                  f"banked_writes={drf['banked_writes']}")

    # 2) Existing lane-local AISA corpus on the wave64-opt-in RTL vs emulator.
    corpus = [
        ("vecadd", "vecadd.s", 1, 32, 0x1000, 0x1800),
        ("g3_warp_dual", "g3_warp_dual.s", 1, 64, 0x1000, 0x1800),
        ("g3_dual_mem", "g3_dual_mem.s", 1, 64, 0x1000, 0x1800),
        ("rf_bank_collector", "rf_bank_collector.s", 1, 64, 0x1000, 0x2000),
    ]
    for name, fname, grid, block, b, sz in corpus:
        csrc = os.path.join(ROOT, "tests/programs", fname)
        cimg = os.path.join(work, name + ".img")
        assemble(csrc, cimg)
        ref = emulate(csrc, grid, block)
        res = run_sim(args.sim, cimg, grid=grid, block=block,
                      dump=os.path.join(work, name + ".out"),
                      trace=os.path.join(work, name + ".json"),
                      dump_addr=b, dump_size=sz,
                      max_cycles=args.max_cycles)
        compare_words(f"{name} wave64 opt-in vs emulator", res["dump"],
                      bytes(ref.memory[b:b + sz]), b)
        print(f"     {name}: grid cycles={res['cycles']}")

    # 3) Default simulator must reject the v2-L/high-register kernel loudly
    #    and must not claim the extended RF/wave64 profile.
    if os.path.isfile(args.default_sim) and os.access(args.default_sim, os.X_OK):
        res = run_sim(args.default_sim, img, grid=1, block=64,
                      dump=os.path.join(work, "rfwave_default.out"),
                      trace=os.path.join(work, "rfwave_default.json"),
                      dump_addr=base, dump_size=size,
                      max_cycles=20000, expect_fault=True)
        drf = res["perf"]["register_file"]
        check("default simulator faults v2-L prefix",
              (res["status"] & 0x4) != 0, f"status=0x{res['status']:x}")
        check("default simulator legacy RF_CFG",
              int(drf["cfg"]) == 1 and int(drf["ctl"]) == 0 and
              "gprs" not in drf,
              f"cfg=0x{int(drf['cfg']):x} ctl={drf['ctl']}")
    else:
        print(f"SKIP default negative simulator missing: {args.default_sim}")

    print("\nPASS rfwave_sim_rtl: 64 GPRs/lane and wave64 outputs exact "
          "vs independent model; extended RF evidence and default rejection "
          "verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
