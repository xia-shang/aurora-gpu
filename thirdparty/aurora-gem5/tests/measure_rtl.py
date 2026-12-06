#!/usr/bin/env python3
"""Measure the timing kernel set on the RTL Verilator simulator.

Runs every kernel in a ``vectors.json`` manifest through ``aurora_sim
--perf``, checks that the dumped result window is byte-identical to the
reference-emulator gold, and records the ``sm__cycles_active`` counter plus
the stall-reason and fetch/bank counters used by the ``g8timing-v2`` fit.

The RTL counter is the performance-window ``sm_active`` value (the
``sm__cycles_active`` metric in the ``--perf-trace`` JSON), never the
host-visible ``cycles=`` line: the latter contains launch/host overhead and
the post-kernel L2 flush.

Usage::

    python3 thirdparty/aurora-gem5/tests/measure_rtl.py \
        --vectors build/gem5/timing/vectors.json \
        --images build/gem5/timing/images \
        --gold build/gem5/timing/gold \
        --sim build/obj_dir/aurora_sim \
        --outdir build/gem5/timing/rtl \
        --out build/gem5/timing/rtl.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

#: Metrics copied into the result so the fit/report tools do not need to
#: reopen every per-kernel perf trace.
METRICS = (
    "sm__cycles_active",
    "sm__cycles_grid",
    "sm__cycles_exec",
    "smsp__inst_executed",
    "smsp__inst_executed_op_alu",
    "smsp__inst_executed_op_fp32",
    "smsp__inst_executed_op_lsu",
    "smsp__inst_executed_op_branch",
    "smsp__inst_executed_op_misc",
    "smsp__inst_executed_op_mma",
    "smsp__warp_issue_stalled_no_ready",
    "smsp__warp_issue_stalled_long_scoreboard",
    "smsp__warp_issue_stalled_barrier",
    "smsp__warp_issue_stalled_icache",
    "smsp__inst_fetch_requests",
    "smsp__inst_fetch_hits",
    "smsp__inst_fetch_mem_requests",
    "smsp__inst_fetch_bytes",
    "l1tex__data_bank_conflicts_pipe_lsu",
    "l1tex__t_requests_pipe_lsu",
    "l1tex__t_hit_count_pipe_lsu",
    "lts__t_hit_count",
    "lts__t_miss_count",
    "lts__t_writebacks",
    "dram__bytes_read",
    "dram__bytes_write",
)


def parse_cycles(log: str) -> int | None:
    match = re.search(r"^cycles=([0-9]+)", log, re.MULTILINE)
    return int(match.group(1)) if match else None


def run_kernel(sim: Path, kernel: dict, images: Path,
               gold: Path, outdir: Path, timeout: float) -> dict:
    name = kernel["name"]
    grid = int(kernel["grid"])
    block = int(kernel["block"])
    gold_base = int(kernel["gold_base"])
    gold_bytes = int(kernel["gold_bytes"])
    image = images / f"{name}.img"
    expected = gold / f"{name}.gold"
    for path in (image, expected):
        if not path.is_file():
            raise SystemExit(f"error: missing {path}")
    perf = outdir / f"perf-{name}.json"
    dump = outdir / f"{name}.dump"
    cmd = [
        str(sim),
        "--image", str(image),
        "--grid", str(grid),
        "--block", str(block),
        "--perf",
        "--perf-trace", str(perf),
        "--dump", str(dump),
        "--dump-addr", hex(gold_base),
        "--dump-size", str(gold_bytes),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"error: {name}: aurora_sim timed out after "
                         f"{timeout:.0f}s")
    log = proc.stdout + proc.stderr
    (outdir / f"rtl-{name}.log").write_text(log, encoding="utf-8")
    if proc.returncode != 0:
        raise SystemExit(f"error: {name}: aurora_sim exited "
                         f"{proc.returncode} (see {outdir}/rtl-{name}.log)")
    if not re.search(r"status=0x2([^0-9a-fA-F]|$)", log):
        raise SystemExit(f"error: {name}: kernel did not complete "
                         f"(see {outdir}/rtl-{name}.log)")
    if dump.read_bytes() != expected.read_bytes():
        raise SystemExit(f"error: {name}: dumped result window differs from "
                         f"the reference-emulator gold")

    trace = json.loads(perf.read_text(encoding="utf-8"))
    raw = trace.get("metrics", {})
    metrics = {key: raw.get(key) for key in METRICS if key in raw}
    active = metrics.get("sm__cycles_active")
    if active is None:
        raise SystemExit(f"error: {name}: perf trace has no "
                         "sm__cycles_active")
    grid_cycles = metrics.get("sm__cycles_grid")
    total = parse_cycles(log)
    return {
        "rtl_active_cycles": int(active),
        "rtl_grid_cycles": int(grid_cycles) if grid_cycles is not None else None,
        "rtl_total_cycles": total,
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vectors", required=True,
                    help="vectors.json written by gen_*_vectors.py")
    ap.add_argument("--images", required=True, help="directory of .img files")
    ap.add_argument("--gold", required=True,
                    help="directory of emulator .gold windows")
    ap.add_argument("--sim", required=True, help="aurora_sim executable")
    ap.add_argument("--mma-sim", default="",
                    help="MMA-enabled aurora_sim executable for MMA kernels")
    ap.add_argument("--mma-kernels",
                    default="gemm_mma,gemm_mma_f16,coopmat_gemm_f16,"
                            "coopmat_gemm_int8",
                    help="comma-separated kernels that need --mma-sim")
    ap.add_argument("--outdir", required=True,
                    help="directory for per-kernel logs and perf traces")
    ap.add_argument("--out", required=True, help="result JSON path")
    ap.add_argument("--timeout", type=float, default=900.0,
                    help="per-kernel timeout in seconds (default 900)")
    ap.add_argument("--only", default="",
                    help="comma-separated kernel names to measure")
    args = ap.parse_args(argv)

    sim = Path(args.sim)
    if not sim.is_file():
        raise SystemExit(f"error: RTL simulator not found: {sim}")
    mma_sim = Path(args.mma_sim) if args.mma_sim else None
    if mma_sim is not None and not mma_sim.is_file():
        raise SystemExit(f"error: MMA RTL simulator not found: {mma_sim}")
    mma_names = {name for name in args.mma_kernels.split(",") if name}
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    images = Path(args.images)
    gold = Path(args.gold)

    data = json.loads(Path(args.vectors).read_text(encoding="utf-8"))
    kernels = data.get("kernels", data)
    if isinstance(kernels, dict):
        kernels = [dict(name=name, **entry) for name, entry in kernels.items()]
    if not kernels:
        raise SystemExit("error: vectors manifest has no kernels")

    results = {}
    only = {name for name in args.only.split(",") if name}
    for kernel in kernels:
        if only and kernel["name"] not in only:
            continue
        kernel_sim = mma_sim if (mma_sim is not None
                                 and kernel["name"] in mma_names) else sim
        entry = run_kernel(kernel_sim, kernel, images, gold, outdir,
                           args.timeout)
        results[kernel["name"]] = entry
        print(f"  {kernel['name']:20s} sm_active="
              f"{entry['rtl_active_cycles']:6d} "
              f"grid={entry['rtl_grid_cycles']} "
              f"icache={entry['metrics'].get('smsp__warp_issue_stalled_icache')} "
              f"ifetch={entry['metrics'].get('smsp__inst_fetch_requests')} "
              f"imiss={entry['metrics'].get('smsp__inst_fetch_mem_requests')} "
              f"bconf={entry['metrics'].get('l1tex__data_bank_conflicts_pipe_lsu')}")

    out = {
        "sim": str(sim),
        "sim_mma": str(mma_sim) if mma_sim is not None else None,
        "counter": "sm__cycles_active",
        "kernels": results,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path} ({len(results)} kernels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
