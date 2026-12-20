#!/usr/bin/env python3
"""G3.2/G3.1b opt-in banked register-file / operand-collector differential.

Runs a kernel corpus on the default unbanked RTL model and on an opt-in
banked-RF/operand-collector RTL model, checking every output word against both
the reference emulator and the default RTL model. The corpus covers vector
operand bank conflicts, predication/divergence, two-warp scoreboard ordering,
64-bit ALU register-pair windows, 64-bit and 128-bit global-memory windows,
and uniform-file reads. The opt-in build's RF evidence counters and cycle delta
are read from the ``aurora.perf.v1`` JSON (``register_file`` object).

The default model must keep the configured default (banks=1, entries=0) with
all RF counters zero; the opt-in build must report bank conflicts, collection
cycles, collector-issued instructions and single-cycle banked pair writes, and
must execute the pair-heavy kernel in fewer grid cycles than the default.

Usage (after building both models):
    python3 tests/run_rf_sim.py
    python3 tests/run_rf_sim.py --sim build/obj_dir/aurora_sim \
        --rf-sim build/obj_dir_rf/aurora_sim_rf
    python3 tests/run_rf_sim.py --skip-if-missing   # CTest skip (77)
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


def run_sim(sim: str, image: str, block: int, dump: str, trace: str,
            dump_addr: int, dump_size: int, max_cycles: int) -> dict:
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--max-cycles", str(max_cycles), "--dump", dump,
           "--dump-addr", hex(dump_addr), "--dump-size", hex(dump_size),
           "--perf-trace", trace]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {os.path.basename(sim)} {image}: exit {proc.returncode}")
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
    return {"cycles": int(m.group(1)), "perf": perf, "dump": data}


def check(name: str, cond: bool, detail: str) -> None:
    if not cond:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def compare(name: str, got: bytes, want: bytes, base: int) -> None:
    if len(got) != len(want):
        raise SystemExit(f"FAIL {name}: dump size {len(got)} != {len(want)}")
    for off in range(0, len(want), 4):
        a = int.from_bytes(got[off:off + 4], "little")
        b = int.from_bytes(want[off:off + 4], "little")
        if a != b:
            raise SystemExit(
                f"FAIL {name}: mismatch at 0x{base + off:04x}: "
                f"got 0x{a:08x} want 0x{b:08x}")


def emulate(src: str, block: int, mem_bytes: int = 0x10000):
    program = assembler.assemble_file(src)
    ref = emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                  memory=bytearray(mem_bytes))
    if not ref.ok:
        raise SystemExit(f"FAIL emulator {src}: {ref.fault}")
    return ref.memory


def rel_dump(mem: bytearray, base: int, size: int) -> bytes:
    return bytes(mem[base:base + size])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--rf-sim",
                    default=os.path.join(ROOT, "build/obj_dir_rf/aurora_sim_rf"))
    ap.add_argument("--rf-banks", type=int, default=2)
    ap.add_argument("--rf-entries", type=int, default=2)
    ap.add_argument("--skip-if-missing", action="store_true")
    ap.add_argument("--max-cycles", type=int, default=200000)
    args = ap.parse_args()
    if not os.path.exists(args.sim) or not os.path.exists(args.rf_sim):
        msg = f"simulators missing (default={os.path.exists(args.sim)}, " \
              f"rf={os.path.exists(args.rf_sim)})"
        if args.skip_if_missing:
            print(f"SKIP rf_bank_collector: {msg}")
            return 77
        raise SystemExit(f"FAIL: {msg}")

    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)

    # 1) Main custom corpus: bank conflicts, predication/divergence, pair
    #    chains/writeback, 64/128-bit windows, uniform reads, two warps.
    src = os.path.join(ROOT, "tests/programs/rf_bank_collector.s")
    img = os.path.join(build, "rf_bank_collector.img")
    assemble(src, img)
    mem = emulate(src, 64)
    base, size = 0x2000, 0x1000
    want = rel_dump(mem, base, size)
    dflt = run_sim(args.sim, img, 64, os.path.join(build, "rf_default.out"),
                   os.path.join(build, "rf_default_perf.json"), base, size,
                   args.max_cycles)
    rf = run_sim(args.rf_sim, img, 64, os.path.join(build, "rf_opt.out"),
                 os.path.join(build, "rf_opt_perf.json"), base, size,
                 args.max_cycles)
    compare("rf corpus default vs emulator", dflt["dump"], want, base)
    compare("rf corpus opt-in vs emulator", rf["dump"], want, base)
    compare("rf corpus opt-in vs default", rf["dump"], dflt["dump"], base)

    d_rf = dflt["perf"]["register_file"]
    o_rf = rf["perf"]["register_file"]
    check("default RF config legacy", d_rf["cfg"] == 1 and d_rf["ctl"] == 0,
          f"cfg=0x{d_rf['cfg']:x} ctl={d_rf['ctl']}")
    for k in ("reads", "uniform_reads", "bank_conflicts", "conflict_cycles",
              "collect_cycles", "collector_entered", "collector_issued",
              "collector_bypass", "collector_stalls", "collector_discards",
              "banked_writes", "last_info"):
        check(f"default RF {k} zero", d_rf[k] == 0, f"{d_rf[k]}")
    expect_cfg = args.rf_banks | (args.rf_entries << 4) | (1 << 8)
    check("opt-in RF config", o_rf["cfg"] == expect_cfg,
          f"cfg=0x{o_rf['cfg']:x} expected 0x{expect_cfg:x}")
    check("opt-in RF control", o_rf["ctl"] == 1, f"ctl={o_rf['ctl']}")
    for k in ("reads", "uniform_reads", "conflict_cycles", "collect_cycles",
              "collector_entered", "collector_issued", "banked_writes"):
        check(f"opt-in RF {k} nonzero", o_rf[k] > 0, f"{o_rf[k]}")
    if args.rf_banks == 2:
        check("opt-in RF bank conflicts nonzero", o_rf["bank_conflicts"] > 0,
              f"{o_rf['bank_conflicts']}")
    check("opt-in RF last evidence valid", (o_rf["last_info"] >> 25) & 1 == 1,
          f"last_info=0x{o_rf['last_info']:x}")
    check("opt-in RF issued instructions", o_rf["collector_issued"] > 0,
          f"issued={o_rf['collector_issued']} "
          f"bypass={o_rf['collector_bypass']} "
          f"stalls={o_rf['collector_stalls']}")

    # Runtime control: RF_CTL.bit0=0 returns to the legacy fetch path while
    # keeping banked pair writes; outputs stay exact and collector counters 0.
    ctl_script = os.path.join(build, "rf_disable.script")
    with open(ctl_script, "w", encoding="utf-8") as fh:
        fh.write("W 0x1da4 0\nL 0 1 64 0 0\n")
    ctl_dump = os.path.join(build, "rf_disable.out")
    ctl_trace = os.path.join(build, "rf_disable_perf.json")
    cmd = [args.rf_sim, "--image", img, "--script", ctl_script,
           "--max-cycles", str(args.max_cycles), "--dump", ctl_dump,
           "--dump-addr", hex(base), "--dump-size", hex(size),
           "--perf-trace", ctl_trace]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit("FAIL RF_CTL disable script run")
    with open(ctl_dump, "rb") as fh:
        ctl_data = fh.read()
    compare("RF_CTL disable corpus vs emulator", ctl_data, want, base)
    with open(ctl_trace, encoding="utf-8") as fh:
        ctl_perf = json.load(fh)
    c_rf = ctl_perf["register_file"]
    check("RF_CTL disable ctl bit clear", c_rf["ctl"] == 0,
          f"ctl={c_rf['ctl']}")
    check("RF_CTL disable legacy fetch path",
          c_rf["collector_issued"] == 0 and c_rf["collector_entered"] == 0
          and c_rf["reads"] == 0 and c_rf["collector_bypass"] > 0,
          f"issued={c_rf['collector_issued']} "
          f"entered={c_rf['collector_entered']} reads={c_rf['reads']} "
          f"bypass={c_rf['collector_bypass']}")
    check("RF_CTL disable keeps banked pair writes",
          c_rf["banked_writes"] > 0, f"banked_writes={c_rf['banked_writes']}")

    cycles_def = int(dflt["perf"]["metrics"]["sm__cycles_grid"])
    cycles_rf = int(rf["perf"]["metrics"]["sm__cycles_grid"])
    check("opt-in cycle improvement", cycles_rf < cycles_def,
          f"{cycles_rf} < {cycles_def} grid cycles "
          f"({cycles_def - cycles_rf} saved, "
          f"{100.0 * (cycles_def - cycles_rf) / cycles_def:.2f}%)")

    # 2) Existing programs that stress scoreboard/divergence/vector windows.
    corpus = [
        ("g3_divergence", 0x1000, 0x1800, 32, 64),
        ("g3_dual_mem", 0x1000, 0x1800, 64, 64),
        ("g3_warp_dual", 0x1000, 0x1800, 64, 64),
        ("coalesce_128_contig", 0x1000, 0x2000, 32, 32),
        ("coalesce_64_contig", 0x1000, 0x2000, 32, 32),
    ]
    cycles_report = [("rf_bank_collector", cycles_def, cycles_rf)]
    for name, b, sz, block, mb in corpus:
        psrc = os.path.join(ROOT, "tests/programs", name + ".s")
        pimg = os.path.join(build, name + ".img")
        assemble(psrc, pimg)
        pmem = emulate(psrc, block)
        pwant = rel_dump(pmem, b, sz)
        pd = run_sim(args.sim, pimg, block,
                     os.path.join(build, f"rf_{name}_default.out"),
                     os.path.join(build, f"rf_{name}_default_perf.json"),
                     b, sz, args.max_cycles)
        pr = run_sim(args.rf_sim, pimg, block,
                     os.path.join(build, f"rf_{name}_opt.out"),
                     os.path.join(build, f"rf_{name}_opt_perf.json"),
                     b, sz, args.max_cycles)
        compare(f"{name} default vs emulator", pd["dump"], pwant, b)
        compare(f"{name} opt-in vs emulator", pr["dump"], pwant, b)
        nd = int(pd["perf"]["metrics"]["sm__cycles_grid"])
        nr = int(pr["perf"]["metrics"]["sm__cycles_grid"])
        cycles_report.append((name, nd, nr))
        o = pr["perf"]["register_file"]
        # Single-warp block-32 kernels have no non-executing warp to prefetch,
        # so the collector stays on the legacy bypass path there; two-warp
        # block-64 kernels must actually issue from collector entries.
        if block >= 64:
            check(f"{name} opt-in collector exercised",
                  o["collector_issued"] > 0 and o["reads"] > 0,
                  f"issued={o['collector_issued']} bypass={o['collector_bypass']} "
                  f"reads={o['reads']} conflicts={o['bank_conflicts']} "
                  f"cycles {nr} vs {nd}")
        else:
            check(f"{name} opt-in output/evidence",
                  o["collector_bypass"] > 0,
                  f"issued={o['collector_issued']} bypass={o['collector_bypass']} "
                  f"reads={o['reads']} conflicts={o['bank_conflicts']} "
                  f"cycles {nr} vs {nd}")

    print("\ncycle A/B (grid cycles default -> opt-in):")
    for name, c0, c1 in cycles_report:
        print(f"  {name:20s} {c0:6d} -> {c1:6d}  "
              f"delta={c0 - c1:+d} ({100.0*(c0-c1)/c0:+.2f}%)")
    print("\nPASS rf_bank_collector: outputs word-exact, default legacy "
          "config/counters zero, opt-in banked RF/collector evidence and "
          "cycle improvement measured")
    return 0


if __name__ == "__main__":
    sys.exit(main())
