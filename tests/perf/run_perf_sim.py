#!/usr/bin/env python3
"""End-to-end perf-trace test on the Verilator model.

Runs two real workloads with ``aurora_sim --perf-trace`` and checks that the
JSON is self-consistent before feeding it to the ``aurora-prof`` analyzer:

1. ``vecadd`` (one workgroup, 32 lanes) -- exact counter relations, one
   workgroup interval, instruction-mix sum == issued, PC hotspots present;
2. the 128x128 triangle demo (VS -> raster -> FS -> ROP) -- multiple kernels,
   workgroup intervals inside the simulated cycle horizon, analyzer reports.

The triangle pixels are still validated by ``tests/graphics/run_triangle.py``;
this script only adds the performance assertions on top.

Usage (from the repository root, after ``scripts/build_sim.sh``)::

    python3 tests/perf/run_perf_sim.py
    python3 tests/perf/run_perf_sim.py --sim build/obj_dir/aurora_sim --out build/perf

Exits 0 on success (also when the simulator is absent, printed as SKIP) and 1
on a real failure.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tools", "perf"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import aurora_perf  # noqa: E402


class CheckError(SystemExit):
    pass


def check(name: str, condition: bool, detail: str) -> None:
    if not condition:
        raise CheckError(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print("running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if proc.stderr:
        sys.stdout.write(proc.stderr)
    return proc


def assemble(src: str, out_dir: str, name: str) -> str:
    hex_path = os.path.join(out_dir, name + ".hex")
    img_path = os.path.join(out_dir, name + ".img")
    proc = run([sys.executable, "-m", "aurora_asm.assembler", src,
                "-o", hex_path, "--image", img_path],
               cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))
    if proc.returncode != 0:
        raise CheckError(f"FAIL assemble {src}: exit {proc.returncode}")
    return img_path


def load_and_validate(path: str) -> dict:
    data = aurora_perf.load_trace(path)
    d = aurora_perf.derive(data)
    m = data["metrics"]
    active = m["sm__cycles_active"]
    issued = m["smsp__inst_executed"]
    check("trace config", data["config"]["num_cus"] >= 1
          and data["config"]["warps_per_cu"] >= 1,
          f'{data["config"]["num_cus"]} CU x {data["config"]["warps_per_cu"]} warps')
    check("counter active/issued", active > 0 and issued > 0,
          f"{active} active cycles, {issued} issued")
    check("issue rate bounded", 0.0 <= d["issue"]["issue_rate"] <= 1.0,
          f'{d["issue"]["issue_rate"]:.3f} warp-inst/cycle')
    check("issue-slot utilization bounded",
          0.0 <= d["issue"]["issue_slot_utilization"] <= 1.0,
          f'{d["issue"]["issue_slot_utilization"] * 100:.1f}%')
    check("occupancy bounded", 0.0 <= d["occupancy"]["achieved_occupancy"] <= 1.0,
          f'{d["occupancy"]["achieved_occupancy"] * 100:.1f}%')
    stall_sum = sum(s["cycles"] for s in d["stalls"])
    check("stall categories partition active cycles",
          abs(stall_sum - active) < 1e-6,
          f"{stall_sum:.0f} == {active:.0f} SM-active cycles")
    for s in d["stalls"]:
        check(f'stall {s["name"]} percentage', 0.0 <= s["pct_active"] <= 100.0,
              f'{s["pct_active"]:.1f}%')
    mix_sum = sum(i["count"] for i in d["instruction_mix"])
    check("instruction mix sums to issued", mix_sum == issued,
          f"{mix_sum:.0f} == {issued:.0f}")
    check("L1 hit rate bounded", 0.0 <= d["memory"]["l1_hit_rate"] <= 1.0,
          f'{d["memory"]["l1_hit_rate"] * 100:.1f}%')
    check("memory bytes measured",
          d["memory"]["dram_bytes_read"] + d["memory"]["dram_bytes_write"] > 0,
          f'{d["memory"]["dram_bytes_read"]:.0f} read + '
          f'{d["memory"]["dram_bytes_write"]:.0f} write bytes')
    check("PC hotspots captured", len(d["top_pcs"]) > 0,
          f'{len(d["top_pcs"])} retained PCs, hottest '
          f'0x{d["top_pcs"][0]["pc"]:08x}' if d["top_pcs"] else "none")
    sim_cycles = data["meta"]["sim_cycles"]
    for wg in data["workgroups"]:
        check(f'wg {wg["wg"]} interval',
              0 <= wg["start"] < wg["end"] <= sim_cycles,
              f'{wg["start"]}..{wg["end"]} inside 0..{sim_cycles}')
    trace_total = sum(int(c.get("trace", {}).get("count", 0))
                      for c in data["cus"])
    check("trace entries == workgroups", trace_total == len(data["workgroups"]),
          f"{trace_total} == {len(data['workgroups'])}")
    if d["trace_overflow"]:
        print("warn: on-chip trace overflowed (more workgroups than capacity)")
    return d


def analyze(path: str, out_dir: str, tag: str) -> None:
    for command, extra in (
            ("summary", []),
            ("kernel", []),
            ("all", ["--html", os.path.join(out_dir, tag + "_report.html"),
                     "--chrome-trace", os.path.join(out_dir, tag + "_trace.json")])):
        proc = run([sys.executable, os.path.join(ROOT, "tools", "perf", "aurora-prof"),
                    command, path] + extra)
        if proc.returncode != 0:
            raise CheckError(f"FAIL aurora-prof {command}: exit {proc.returncode}")
        check(f"analyzer {command}", bool(proc.stdout.strip()),
              f"{len(proc.stdout.splitlines())} lines of report")
    for suffix in ("_report.html", "_trace.json"):
        f = os.path.join(out_dir, tag + suffix)
        check(f"report artifact {suffix}", os.path.exists(f) and os.path.getsize(f) > 0,
              f"{os.path.getsize(f)} bytes")
    with open(os.path.join(out_dir, tag + "_trace.json"), encoding="utf-8") as fh:
        chrome = json.load(fh)
    check("chrome trace has workgroup events",
          any(e.get("cat") == "workgroup" for e in chrome["traceEvents"]),
          f'{len(chrome["traceEvents"])} events')


def run_vecadd(sim: str, out_dir: str, max_cycles: int) -> None:
    print("\n=== vecadd (1 workgroup, 32 lanes) ===")
    img = assemble(os.path.join(ROOT, "tests", "programs", "vecadd.s"),
                   out_dir, "vecadd")
    trace = os.path.join(out_dir, "vecadd_perf.json")
    proc = run([sim, "--image", img, "--grid", "1", "--block", "32",
                "--max-cycles", str(max_cycles), "--quiet",
                "--perf", "--perf-trace", trace])
    if proc.returncode != 0:
        raise CheckError(f"FAIL vecadd sim exit {proc.returncode}")
    d = load_and_validate(trace)
    check("vecadd workgroup count", len(d["workgroups"]) == 1,
          f'{len(d["workgroups"])} workgroup interval')
    check("vecadd single kernel", len(d["kernels"]) == 1,
          f'kernel ids {[k["kernel"] for k in d["kernels"]]}')
    wg = d["workgroups"][0]
    check("vecadd interval inside grid lifetime",
          wg["end"] - wg["start"] <= d["meta"]["cycles"] + 8,
          f'wg duration {wg["end"] - wg["start"]} <= grid {d["meta"]["cycles"]}')
    analyze(trace, out_dir, "vecadd")


def run_triangle(sim: str, out_dir: str, max_cycles: int) -> None:
    print("\n=== triangle demo (VS -> raster -> FS -> ROP) ===")
    trace = os.path.join(out_dir, "triangle_perf.json")
    cmd = [sys.executable, os.path.join(ROOT, "tests", "graphics", "run_triangle.py"),
           "--sim", sim, "--max-cycles", str(max_cycles),
           "--out", os.path.join(out_dir, "triangle.ppm"),
           "--out-depth", os.path.join(out_dir, "triangle_depth.ppm"),
           "--perf-trace", trace]
    proc = run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise CheckError(f"FAIL triangle demo exit {proc.returncode}")
    d = load_and_validate(trace)
    check("triangle workgroups", len(d["workgroups"]) > 1,
          f'{len(d["workgroups"])} workgroup intervals')
    check("triangle kernels", len(d["kernels"]) >= 2,
          f'{len(d["kernels"])} kernel ids (VS + FS)')
    check("triangle FS uses many workgroups",
          max(k["workgroups"] for k in d["kernels"]) > 100,
          f'max {max(k["workgroups"] for k in d["kernels"])} workgroups/kernel')
    analyze(trace, out_dir, "triangle")
    depth_trace = os.path.splitext(trace)[0] + "_depth.json"
    if os.path.exists(depth_trace):
        d_depth = load_and_validate(depth_trace)
        check("depth demo workgroups", len(d_depth["workgroups"]) > 1,
              f'{len(d_depth["workgroups"])} workgroup intervals')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build", "obj_dir", "aurora_sim"))
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "perf"))
    ap.add_argument("--max-cycles", type=int, default=2_000_000)
    ap.add_argument("--skip-triangle", action="store_true")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        print(f"SKIP: simulator not found at {args.sim} (run scripts/build_sim.sh)")
        return 0
    os.makedirs(args.out, exist_ok=True)
    try:
        run_vecadd(args.sim, args.out, args.max_cycles)
        if not args.skip_triangle:
            run_triangle(args.sim, args.out, args.max_cycles)
    except CheckError as exc:
        print(exc, file=sys.stderr)
        return 1
    print("\nPASS: perf traces and analyzer reports are consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
