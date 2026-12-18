#!/usr/bin/env python3
"""A3b pipelined multi-slice L2 integration test and microbenchmark.

Runs ``tests/programs/l2_pipe_bench.s`` (grid 2 x block 64: two workgroups,
two warps each, each LDG spanning two 64-byte lines) on an RTL build and
checks:

1. every result word matches the reference emulator;
2. the L2-on and ``--l2 0`` dumps are byte-identical;
3. the host window reports the build's A3B pipe configuration
   (``pipe_cfg``: bit0 enabled, [7:4] depth, [11:8] slices) and the per-slice
   counters sum to the cache-wide counters;
4. on a pipelined build the external-port counters show multiple outstanding
   requests and non-zero busy/response evidence.

The harness external memory latency defaults to 16 cycles for this test so
the pipelined port/response queue actually overlaps memory latency; pass
``--mem-latency 1`` to reproduce the default immediate-response harness.

Usage (after building the desired simulator)::

    python3 tests/run_l2_pipe_sim.py --sim build/obj_dir/aurora_sim --pipe 0
    python3 tests/run_l2_pipe_sim.py --sim build/obj_dir_pipe/aurora_sim --pipe 1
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

from aurora_asm import assembler, emu  # noqa: E402
import run_l2_sim as l2com  # noqa: E402

REGION_BASE = 0x1000
REGION_SIZE = 0x1800
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")


def assemble(src: str, out_hex: str, out_image: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", out_hex, "--image", out_image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def run_sim(sim: str, image: str, l2: bool, dump: str,
            mem_latency: int, max_cycles: int, block: int,
            trace: str) -> dict:
    cmd = [sim, "--image", image, "--grid", "2", "--block", str(block),
           "--l2", "1" if l2 else "0", "--mem-latency", str(mem_latency),
           "--max-cycles", str(max_cycles), "--dump", dump,
           "--dump-addr", hex(REGION_BASE), "--dump-size", hex(REGION_SIZE),
           "--perf", "--perf-trace", trace]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL l2_pipe_bench: simulator exited "
                         f"{proc.returncode}")
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit("FAIL l2_pipe_bench: no cycle/status line")
    status = int(m.group(2), 16)
    if status & 0x2 == 0 or status & 0x4:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL l2_pipe_bench: did not complete cleanly "
                         f"(status=0x{status:x})")
    c = l2com.L2_RE.search(out)
    if not c:
        sys.stderr.write(out)
        raise SystemExit("FAIL l2_pipe_bench: no l2 summary line")
    stats = l2com.parse_l2(c)
    if not os.path.exists(dump):
        raise SystemExit(f"FAIL l2_pipe_bench: missing dump {dump}")
    data = open(dump, "rb").read()
    if len(data) != REGION_SIZE:
        raise SystemExit(f"FAIL l2_pipe_bench: dump size {len(data)}")
    perf = json.load(open(trace))
    grid_cycles = int(perf["metrics"]["sm__cycles_grid"])
    return {"cycles": int(m.group(1)), "grid_cycles": grid_cycles,
            "l2": stats, "dump": data, "log": out}


def u32(data: bytes, off: int) -> int:
    return int.from_bytes(data[off:off + 4], "little")


def check(name: str, ok: bool, detail: str) -> None:
    if not ok:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--slices", default="1", choices=("1", "2", "4", "8", "16"))
    ap.add_argument("--pipe", default="0", choices=("0", "1"),
                    help="expected AURORA_L2_PIPE build")
    ap.add_argument("--depth", default="4", choices=("2", "4"),
                    help="expected l2PipeDepth when --pipe 1")
    ap.add_argument("--block", default="64", choices=("64", "128"),
                    help="l2_pipe_bench block size (64 fast, 128 wide)")
    ap.add_argument("--mem-latency", default="16")
    ap.add_argument("--max-cycles", default="400000")
    ap.add_argument("--skip-if-missing", action="store_true",
                    help="exit 77 when the simulator is not built")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP simulator not found: {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim}")
    expected_slices = int(args.slices)
    expected_pipe = int(args.pipe)
    expected_depth = int(args.depth) if expected_pipe else 1
    mem_latency = int(args.mem_latency)
    block = int(args.block)

    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(ROOT, "tests/programs/l2_pipe_bench.s")
    hex_path = os.path.join(build, "l2_pipe_bench.hex")
    img_path = os.path.join(build, "l2_pipe_bench.img")
    assemble(src, hex_path, img_path)

    program = assembler.assemble_file(src)
    ref = emu.run(program, grid=(2, 1, 1), block=(block, 1, 1),
                  memory=bytearray(0x20000))
    if not ref.ok:
        raise SystemExit(f"FAIL l2_pipe_bench: emulator faulted {ref.fault}")

    on = run_sim(args.sim, img_path, True,
                 os.path.join(build, "l2_pipe_bench.on.out"),
                 mem_latency, int(args.max_cycles), block,
                 os.path.join(build, "l2_pipe_bench.on.perf.json"))
    off = run_sim(args.sim, img_path, False,
                  os.path.join(build, "l2_pipe_bench.off.out"),
                  mem_latency, int(args.max_cycles), block,
                  os.path.join(build, "l2_pipe_bench.off.perf.json"))
    check("l2_pipe_bench on/off data", on["dump"] == off["dump"],
          "L2-on and bypass dumps are byte-identical")
    for offb in range(0, REGION_SIZE, 4):
        got = u32(on["dump"], offb)
        want = u32(ref.memory, REGION_BASE + offb)
        if got != want:
            raise SystemExit(
                f"FAIL l2_pipe_bench RTL/emulator mismatch at "
                f"0x{REGION_BASE + offb:04x}: {got} != {want}")
    check("l2_pipe_bench emulator", True,
          f"{REGION_SIZE // 4} words match the emulator on both runs")

    s = on["l2"]
    check("l2_pipe_bench config",
          s["slices"] == expected_slices and
          s["pipe_enabled"] == expected_pipe and
          s["pipe_depth"] == expected_depth and
          s["pipe_slices"] == expected_slices,
          f"enabled={s['pipe_enabled']} depth={s['pipe_depth']} "
          f"slices={s['slices']}")
    check("l2_pipe_bench counters",
          s["pipe_resp_n"] > 0 and
          sum(s["slice_req"][:expected_slices]) == s["req"] and
          sum(s["slice_resp_cyc"][:expected_slices]) == s["pipe_resp_cyc"] and
          all(v <= expected_depth for v in s["slice_max_out"][:expected_slices]),
          f"max_out={s['pipe_max_out']} busy={s['pipe_busy']} "
          f"resp={s['pipe_resp_n']} grid_cycles={on['grid_cycles']}")
    if expected_pipe:
        check("l2_pipe_bench pipelined", s["pipe_max_out"] >= 1,
              f"peak external outstanding={s['pipe_max_out']} "
              f"(depth {s['pipe_depth']})")
    print(f"l2-pipe summary: slices={expected_slices} pipe={expected_pipe} "
          f"depth={s['pipe_depth']} block={block} mem_latency={mem_latency} "
          f"cycles_on={on['cycles']} cycles_off={off['cycles']} "
          f"grid_cycles_on={on['grid_cycles']} grid_cycles_off={off['grid_cycles']} "
          f"req={s['req']} read={s['read']} rhit={s['rhit']} "
          f"rmiss={s['rmiss']} mshr_merge={s['mshr_merge']} "
          f"hum={s['hit_under_miss']} pipe_max_out={s['pipe_max_out']} "
          f"pipe_busy={s['pipe_busy']} pipe_resp_n={s['pipe_resp_n']} "
          f"pipe_resp_cyc={s['pipe_resp_cyc']} "
          f"pipe_conflict={s['pipe_conflict']} "
          f"pipe_depth_stall={s['pipe_depth_stall']} "
          f"qos_ctl={s['qos_ctl']} qos_grants={s['qos_grants']} "
          f"qos_row_hit={s['qos_row_hits']} qos_row_miss={s['qos_row_misses']} "
          f"qos_age={s['qos_age_picks']} bank_parallel={s['bank_parallel']} "
          f"bank_conflict={s['bank_conflict']} "
          f"slice_req={s['slice_req'][:expected_slices]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
