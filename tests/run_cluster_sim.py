#!/usr/bin/env python3
"""A3 shader-cluster functional/throughput test for the fast and wide models.

Runs the checked-in AISA kernel corpus on both the default fast model
(1 CU x 2 warps, ``build/obj_dir/aurora_sim``) and the wide shader-cluster
model (2 CUs in one 2-CU cluster x 4 wave32 streams, 4 LSU slots,
``build/obj_dir_wide/aurora_sim``), and requires every dumped data word to
match the reference emulator byte-exactly.

The corpus covers:

* vecadd, saxpy and shared_reduce (basic SIMT, scalar loop, LDS + barrier);
* the G3 directed slice (g3_warp_dual and g3_dual_mem at block 64, plus
  g3_smem_bank);
* cluster_grid (grid 8, block 32): multiple workgroups distributed over the
  two CUs of the wide cluster, with the grid-cycle comparison fast vs wide;
* cluster_warps (grid 2, block 128): 4 resident wave32 streams per CU and one
  workgroup on each CU; wide-only because the fast model has 2 warps/CU;
* a mixed two-grid script (preempt_grid kernel A then kernel B) on both
  models, checking the output of both grids and the aggregate/per-CU counters.

It also checks the wide model's perf-trace configuration (num_cus=2,
cluster_cus=2, warps_per_cu=4), that every aggregate counter is the exact sum
over both per-CU windows, that workgroups are distributed across both CUs, and
that all four per-warp issue counters are used on each CU.

Usage (from the repository root, after building both models)::

    scripts/build_sim.sh
    AURORA_WIDE_SIM=1 scripts/build_sim.sh
    python3 tests/run_cluster_sim.py

or use ``tests/cluster/run.sh`` to build missing models first.  The CTest row
passes ``--skip-if-missing`` and skips (return code 77) when either simulator
is absent, so a default fast-only CI configure does not pay for the wide build.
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
MEM_SIZE = 0x40000

# name, source, grid, block, dump address, dump size, models
CORPUS = [
    ("vecadd", "vecadd.s", 1, 32, 0x1000, 0x1800, ("fast", "wide")),
    ("saxpy", "saxpy.s", 1, 1, 0x1000, 0x1800, ("fast", "wide")),
    ("shared_reduce", "shared_reduce.s", 1, 32, 0x1000, 0x1800,
     ("fast", "wide")),
    ("g3_warp_dual", "g3_warp_dual.s", 1, 64, 0x1000, 0x1800,
     ("fast", "wide")),
    ("g3_dual_mem", "g3_dual_mem.s", 1, 64, 0x1000, 0x1800,
     ("fast", "wide")),
    ("g3_smem_bank", "g3_smem_bank.s", 1, 32, 0x1000, 0x1800,
     ("fast", "wide")),
    ("cluster_grid", "cluster_grid.s", 8, 32, 0x4000, 0x400,
     ("fast", "wide")),
    ("cluster_warps", "cluster_warps.s", 2, 128, 0x2000, 0x400, ("wide",)),
]

# Aggregates that the top-level perf window defines as the sum over all CUs.
# Each entry is (aggregate metric name, extractor from a per-CU JSON object).
CU_AGGREGATES = [
    ("sm__cycles_active", lambda c: c["metrics"]["sm__cycles_active"]),
    ("smsp__inst_executed", lambda c: c["metrics"]["smsp__inst_executed"]),
    ("smsp__issue_slots_available",
     lambda c: c["metrics"]["smsp__issue_slots_available"]),
    ("smsp__warps_active", lambda c: c["metrics"]["smsp__warps_active"]),
    ("smsp__warp_issue_stalled_no_ready",
     lambda c: c["metrics"]["smsp__warp_issue_stalled_no_ready"]),
    ("smsp__warp_issue_stalled_long_scoreboard",
     lambda c: c["metrics"]["smsp__warp_issue_stalled_long_scoreboard"]),
    ("smsp__warp_issue_stalled_barrier",
     lambda c: c["metrics"]["smsp__warp_issue_stalled_barrier"]),
    ("smsp__warp_issue_stalled_icache",
     lambda c: c["metrics"]["smsp__warp_issue_stalled_icache"]),
    ("sm__cycles_exec", lambda c: c["metrics"]["sm__cycles_exec"]),
    ("smsp__inst_executed_op_alu",
     lambda c: c["metrics"]["smsp__inst_executed_op_alu"]),
    ("smsp__inst_executed_op_fp32",
     lambda c: c["metrics"]["smsp__inst_executed_op_fp32"]),
    ("smsp__inst_executed_op_lsu",
     lambda c: c["metrics"]["smsp__inst_executed_op_lsu"]),
    ("smsp__inst_executed_op_branch",
     lambda c: c["metrics"]["smsp__inst_executed_op_branch"]),
    ("smsp__inst_executed_op_misc",
     lambda c: c["metrics"]["smsp__inst_executed_op_misc"]),
    ("l1tex__t_requests_pipe_lsu_mem_global_op_ld",
     lambda c: c["l1"]["read_reqs"]),
    ("l1tex__t_requests_pipe_lsu_mem_global_op_st",
     lambda c: c["l1"]["write_reqs"]),
    ("l1tex__t_requests_pipe_lsu_mem_global_op_atom",
     lambda c: c["l1"]["atomic_reqs"]),
    ("l1tex__t_hit_count_pipe_lsu", lambda c: c["l1"]["read_hits"]),
    ("l1tex__t_mem_requests_pipe_lsu", lambda c: c["l1"]["mem_reqs"]),
    ("l1tex__t_bytes_pipe_lsu", lambda c: c["l1"]["mem_bytes"]),
    ("smsp__inst_fetch_requests", lambda c: c["icache"]["reqs"]),
    ("smsp__inst_fetch_hits", lambda c: c["icache"]["hits"]),
    ("smsp__inst_fetch_mem_requests", lambda c: c["icache"]["mem_reqs"]),
    ("smsp__inst_fetch_bytes", lambda c: c["icache"]["mem_bytes"]),
    ("smsp__scoreboard_pending_cycles",
     lambda c: c["scoreboard"]["pending_cycles"]),
    ("smsp__scheduler_eligible_warp_cycles",
     lambda c: c["scoreboard"]["sched_eligible"]),
    ("l1tex__data_bank_conflicts_pipe_lsu",
     lambda c: c["shared_memory"]["bank_conflicts"]),
]


def assemble(name: str, out_dir: str) -> tuple[str, str, object]:
    src = os.path.join(ROOT, "tests", "programs", name + ".s")
    hex_path = os.path.join(out_dir, name + ".hex")
    img_path = os.path.join(out_dir, name + ".img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", hex_path, "--image", img_path],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))
    return src, img_path, assembler.assemble_file(src)


def run_sim(sim: str, image: str, dump: str, trace: str, *,
            grid: int = 1, block: int = 32,
            dump_addr: int = 0x1000, dump_size: int = 0x100,
            script: str | None = None,
            max_cycles: int = 500000) -> dict:
    cmd = [sim, "--image", image, "--max-cycles", str(max_cycles),
           "--dump", dump, "--dump-addr", hex(dump_addr),
           "--dump-size", hex(dump_size), "--perf-trace", trace]
    if script is not None:
        cmd += ["--script", script]
    else:
        cmd += ["--grid", str(grid), "--block", str(block)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {sim}: simulator exited {proc.returncode}")
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {sim}: no cycle/status line")
    status = int(m.group(2), 16)
    if not status & 0x2 or status & 0x4:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {sim}: did not complete cleanly "
                         f"(status=0x{status:x})")
    if not os.path.exists(dump):
        raise SystemExit(f"FAIL {sim}: simulator did not write dump {dump}")
    with open(trace, encoding="utf-8") as fh:
        perf = json.load(fh)
    return {"cycles": int(m.group(1)), "dump": open(dump, "rb").read(),
            "perf": perf, "log": out}


def emulator_run(program, grid: int, block: int,
                 entry: int | None = None) -> emu.Result:
    ref = emu.run(program, grid=(grid, 1, 1), block=(block, 1, 1),
                  memory=bytearray(MEM_SIZE), entry=entry)
    if not ref.ok:
        raise SystemExit(f"FAIL emulator faulted: {ref.fault}")
    return ref


def check_words(name: str, model: str, dump: bytes, reference: bytes,
                dump_addr: int, dump_size: int) -> None:
    if len(dump) != dump_size:
        raise SystemExit(f"FAIL {name}/{model}: dump size {len(dump)} "
                         f"!= {dump_size}")
    for off in range(0, dump_size, 4):
        got = int.from_bytes(dump[off:off + 4], "little")
        want = int.from_bytes(reference[dump_addr + off:dump_addr + off + 4],
                              "little")
        if got != want:
            raise SystemExit(
                f"FAIL {name}/{model}: RTL/emulator mismatch at "
                f"0x{dump_addr + off:04x}: RTL {got:#x} != emulator {want:#x}")
    print(f"ok   {name}/{model}: {dump_size // 4} data words match emulator")


def check(name: str, condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def check_config(name: str, model: str, perf: dict) -> None:
    cfg = perf["config"]
    if model == "fast":
        want = {"num_cus": 1, "cluster_cus": 1, "num_clusters": 1,
                "warps_per_cu": 2}
    else:
        want = {"num_cus": 2, "cluster_cus": 2, "num_clusters": 1,
                "warps_per_cu": 4}
    for key, value in want.items():
        check(f"{name}/{model} config {key}", int(cfg[key]) == value,
              f"{cfg[key]} == {value}")
    check(f"{name}/{model} per-CU windows", len(perf["cus"]) == want["num_cus"],
          f"{len(perf['cus'])} CU records")


def check_aggregates(name: str, model: str, perf: dict) -> None:
    cus = perf["cus"]
    metrics = perf["metrics"]
    for metric, extract in CU_AGGREGATES:
        total = sum(int(extract(cu)) for cu in cus)
        got = int(metrics[metric])
        if got != total:
            raise SystemExit(
                f"FAIL {name}/{model}: aggregate {metric}={got} != "
                f"sum over CUs {total}")
    print(f"ok   {name}/{model}: {len(CU_AGGREGATES)} aggregate counters equal "
          f"the sum over {len(cus)} CUs")


def check_distribution(name: str, model: str, perf: dict, grid: int,
                       kernels: int = 1, require_both_cus: bool = True) -> None:
    wgs = perf["workgroups"]
    check(f"{name}/{model} workgroup count", len(wgs) == kernels * grid,
          f"{len(wgs)} == {kernels} x {grid}")
    seen: dict[tuple[int, int], int] = {}
    by_cu = [0] * len(perf["cus"])
    for wg in wgs:
        key = (int(wg["kernel"]), int(wg["wg"]))
        if key in seen:
            raise SystemExit(f"FAIL {name}/{model}: duplicate workgroup {key}")
        seen[key] = int(wg["cu"])
        by_cu[int(wg["cu"])] += 1
        if not 0 <= int(wg["cu"]) < len(perf["cus"]):
            raise SystemExit(f"FAIL {name}/{model}: bad CU id {wg['cu']}")
        check(f"{name}/{model} wg {key} interval",
              0 <= int(wg["start"]) < int(wg["end"]),
              f"{wg['start']}..{wg['end']} cycles on CU {wg['cu']}")
    check(f"{name}/{model} per-CU workgroups sum",
          sum(int(cu["workgroups"]) for cu in perf["cus"]) == len(wgs),
          f"{[int(cu['workgroups']) for cu in perf['cus']]} sum to {len(wgs)}")
    if require_both_cus:
        check(f"{name}/{model} uses both CUs",
              len(by_cu) > 1 and all(n > 0 for n in by_cu),
              f"workgroups per CU: {by_cu}")
    elif len(by_cu) > 1:
        print(f"info {name}/{model}: workgroups per CU: {by_cu}")


def check_warp_streams(name: str, model: str, perf: dict) -> None:
    warps = int(perf["config"]["warps_per_cu"])
    for cu in perf["cus"]:
        issued = [int(x) for x in cu["warp_issued"]]
        check(f"{name}/{model} CU{cu['cu']} warp array length",
              len(issued) == warps, f"{len(issued)} == {warps}")
        check(f"{name}/{model} CU{cu['cu']} all wave32 streams issued",
              all(x > 0 for x in issued), f"warp_issued={issued}")
        pending = int(cu["scoreboard"]["max_pending"])
        check(f"{name}/{model} CU{cu['cu']} multi-warp scoreboard",
              pending >= warps, f"max_pending={pending} (warps={warps})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-sim",
                    default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--wide-sim",
                    default=os.path.join(ROOT, "build/obj_dir_wide/aurora_sim"))
    ap.add_argument("--max-cycles", default="500000")
    ap.add_argument("--skip-if-missing", action="store_true",
                    help="return 77 when either simulator is absent (CTest)")
    args = ap.parse_args()

    sims = {"fast": args.fast_sim, "wide": args.wide_sim}
    missing = [f"{k}={v}" for k, v in sims.items() if not os.path.exists(v)]
    if missing:
        if args.skip_if_missing:
            print("SKIP: simulator(s) missing: " + ", ".join(missing))
            return 77
        raise SystemExit("FAIL simulator(s) missing: " + ", ".join(missing) +
                         " (run scripts/build_sim.sh and "
                         "AURORA_WIDE_SIM=1 scripts/build_sim.sh)")

    build = os.path.join(ROOT, "build", "cluster-regression")
    os.makedirs(build, exist_ok=True)
    max_cycles = int(args.max_cycles)
    results: dict[tuple[str, str], dict] = {}

    # -- kernel corpus on both models --------------------------------------
    for name, src_name, grid, block, addr, size, models in CORPUS:
        _, img, program = assemble(src_name[:-2], build)
        ref = emulator_run(program, grid, block)
        for model in models:
            dump = os.path.join(build, f"{name}.{model}.out")
            trace = os.path.join(build, f"{name}.{model}.json")
            res = run_sim(sims[model], img, dump, trace,
                          grid=grid, block=block,
                          dump_addr=addr, dump_size=size,
                          max_cycles=max_cycles)
            check_words(name, model, res["dump"], ref.memory, addr, size)
            check_config(name, model, res["perf"])
            check_aggregates(name, model, res["perf"])
            if name in ("cluster_grid", "cluster_warps"):
                check_distribution(name, model, res["perf"], grid,
                                   require_both_cus=len(res["perf"]["cus"]) > 1)
            if name == "cluster_warps":
                check_warp_streams(name, model, res["perf"])
            results[(name, model)] = res

    # -- fast vs wide multi-workgroup grid-cycle comparison ----------------
    fast_grid = int(results[("cluster_grid", "fast")]["perf"]["metrics"]
                    ["sm__cycles_grid"])
    wide_grid = int(results[("cluster_grid", "wide")]["perf"]["metrics"]
                    ["sm__cycles_grid"])
    speedup = fast_grid / wide_grid if wide_grid else 0.0
    check("cluster_grid wide parallel speedup", wide_grid < fast_grid,
          f"wide {wide_grid} < fast {fast_grid} grid cycles "
          f"({speedup:.2f}x, grid 8 x block 32)")
    print(f"PASS cluster_grid cycles: fast={fast_grid} wide={wide_grid} "
          f"speedup={speedup:.2f}x")

    # -- mixed two-grid workload through a script on both models -----------
    _, mixed_img, mixed_prog = assemble("preempt_grid", build)
    ref_a = emulator_run(mixed_prog, 4, 32, entry=0)
    ref_b = emulator_run(mixed_prog, 4, 32, entry=0x200)
    expected = bytearray(0x600)
    expected[0x000:0x200] = ref_a.memory[0x2000:0x2200]
    expected[0x400:0x600] = ref_b.memory[0x2400:0x2600]
    script_path = os.path.join(build, "mixed.script")
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write("L 0 4 32 0 0\n")
        fh.write("L 0 4 32 0 0x200\n")
    for model in ("fast", "wide"):
        dump = os.path.join(build, f"mixed.{model}.out")
        trace = os.path.join(build, f"mixed.{model}.json")
        res = run_sim(sims[model], mixed_img, dump, trace,
                      dump_addr=0x2000, dump_size=0x600,
                      script=script_path, max_cycles=max_cycles)
        check_words("mixed", model, res["dump"], bytes(expected), 0x0, 0x600)
        check_config("mixed", model, res["perf"])
        check_aggregates("mixed", model, res["perf"])
        check_distribution("mixed", model, res["perf"], grid=4, kernels=2,
                           require_both_cus=len(res["perf"]["cus"]) > 1)
        check(f"mixed/{model} kernel count",
              int(res["perf"]["meta"]["kernels"]) == 2,
              f"{res['perf']['meta']['kernels']} kernels")
        results[("mixed", model)] = res

    print(f"\nPASS A3 shader-cluster test: fast and wide models match the "
          f"emulator on the corpus; cluster_grid fast={fast_grid} "
          f"wide={wide_grid} grid cycles ({speedup:.2f}x)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
