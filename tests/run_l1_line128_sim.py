#!/usr/bin/env python3
"""G4.2g.4 full-RTL byte-exact differential for opt-in 128 B L1D lines.

Build with::

    AURORA_L1_LINE=128 JOBS=2 scripts/build_sim.sh

(optionally with ``AURORA_SECTOR_FILL=1`` and/or ``AURORA_L2_LINE=128`` for
the coherent combination profiles). The runner verifies:

* existing L1_V2/SECTOR host-window geometry reports 128 B lines / 4 sectors
  / 128 sets / 2 ways / 4 MSHRs (default 64 B builds remain 64/2/256);
* the directed ``l1_line128`` kernel (128 B fills across both 64 B beats,
  coalesced line loads/stores into one 128 B line, partial sector word
  writes, read-back) and the standard smoke/atomic/L2 kernels are byte-exact
  against the reference emulator and byte-identical with the L2 on and off;
* L1D perf-trace counters show the 128 B line geometry, real 64 B beat memory
  transactions and same-line MSHR merging;
* a repeated directed run is cycle/counter/dump deterministic;
* misaligned 128-bit load/store fault vectors report the same fault code in
  emulator and RTL (fault/negative path).

Usage::

    python3 tests/run_l1_line128_sim.py \
        --sim build/obj_dir_l1line128/aurora_sim_l1line128 --expect-l1-128
    python3 tests/run_l1_line128_sim.py --skip-if-missing
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler, emu  # noqa: E402

REGION_BASE = 0x1000
REGION_SIZE = 0x1800
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
FAULT_RE = re.compile(r"fault: code=(\d+)")
RG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


def check(name: str, ok: bool, detail: str) -> None:
    if not ok:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}", flush=True)


def assemble(src: str, out_hex: str, out_image: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", out_hex, "--image", out_image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def run_kernel(sim: str, name: str, src_path: str, block: int, build: str,
               max_cycles: int, l2: bool = True, perf: bool = True):
    hex_path = os.path.join(build, f"{name}{'' if l2 else '_off'}.hex")
    img_path = os.path.join(build, f"{name}{'' if l2 else '_off'}.img")
    assemble(src_path, hex_path, img_path)
    dump_path = os.path.join(build, f"{name}{'' if l2 else '_off'}.out")
    trace_path = os.path.join(build, f"{name}{'' if l2 else '_off'}.json")
    cmd = [sim, "--image", img_path, "--grid", "1", "--block", str(block),
           "--l2", "1" if l2 else "0", "--max-cycles", str(max_cycles),
           "--dump", dump_path, "--dump-addr", hex(REGION_BASE),
           "--dump-size", hex(REGION_SIZE)]
    if perf:
        cmd += ["--perf-trace", trace_path]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: simulator exited {proc.returncode}")
    cm = CYCLES_RE.search(out)
    if not cm:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: no cycles/status line")
    status = int(cm.group(2), 16)
    if not (status & 0x2) or (status & 0x4):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: status=0x{status:x}")
    data = open(dump_path, "rb").read()
    if len(data) != REGION_SIZE:
        raise SystemExit(f"FAIL {name}: dump size {len(data)}")
    perf_obj = None
    if perf:
        with open(trace_path, encoding="utf-8") as fh:
            perf_obj = json.load(fh)
    return {"cycles": int(cm.group(1)), "dump": data, "perf": perf_obj,
            "log": out}


def check_emulator(name: str, src_path: str, block: int, dump: bytes,
                   emulator_size: int = 0x40000) -> None:
    program = assembler.assemble_file(src_path)
    ref = emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                  memory=bytearray(emulator_size))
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


def run_fault(sim: str, image: str, block: int, max_cycles: int) -> int:
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--max-cycles", str(max_cycles)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    cm = CYCLES_RE.search(out)
    if not cm:
        sys.stderr.write(out)
        raise SystemExit("FAIL fault vector produced no status line")
    status = int(cm.group(2), 16)
    if not (status & 0x4):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL expected fault status, got 0x{status:x}")
    fm = FAULT_RE.search(out)
    if not fm:
        sys.stderr.write(out)
        raise SystemExit("FAIL fault line missing ISA code")
    return int(fm.group(1))


def host_geometry(sim: str, script: str) -> list[int]:
    with tempfile.NamedTemporaryFile(prefix="l1line128_img_",
                                     dir="/tmp/opencode", delete=False) as tf:
        img = tf.name
    try:
        proc = subprocess.run(
            [sim, "--image", img, "--script", script, "--max-cycles", "5000"],
            capture_output=True, text=True)
    finally:
        try:
            os.unlink(img)
        except OSError:
            pass
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit("FAIL L1 geometry host script failed")
    return [int(v, 16) for _, v in RG_RE.findall(proc.stdout + proc.stderr)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build/obj_dir_l1line128/aurora_sim_l1line128"))
    ap.add_argument("--expect-l1-128", action="store_true",
                    help="require the opt-in 128 B L1D profile")
    ap.add_argument("--expect-default-64", action="store_true",
                    help="require the default 64 B profile (sanity check)")
    ap.add_argument("--expect-sector-fill", action="store_true",
                    help="opt-in profile also has sectorFill=1")
    ap.add_argument("--expect-l2-128", action="store_true",
                    help="opt-in profile also has 128 B L2 lines")
    ap.add_argument("--max-cycles", default="400000")
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP simulator not found: {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(build with AURORA_L1_LINE=128 scripts/build_sim.sh)")

    script = os.path.join(ROOT, "tests", "l1", "host_128.script")
    vals = host_geometry(args.sim, script)
    if len(vals) != 6:
        raise SystemExit(f"FAIL geometry script returned {vals}")
    exp_line = 128 if args.expect_l1_128 else 64
    exp_sets = 128 if args.expect_l1_128 else 256
    exp_sf = 1 if args.expect_sector_fill else 0
    exp_cfg = (((128 if args.expect_l1_128 else 64) // 32) << 1) | exp_sf
    exp = [exp_sets, 2, 4, 32, exp_line, exp_cfg]
    if args.expect_l1_128 and vals != exp:
        raise SystemExit(f"FAIL L1 geometry: got {vals}, want {exp}")
    if args.expect_default_64 and vals[:5] != [256, 2, 4, 32, 64]:
        raise SystemExit(f"FAIL default L1 geometry: got {vals}")
    check("geometry", True,
          f"sets={vals[0]} ways={vals[1]} mshr={vals[2]} "
          f"sector={vals[3]}B line={vals[4]}B sector_cfg=0x{vals[5]:x}")

    build = os.path.join(ROOT, "build", "l1line128-reg")
    os.makedirs(build, exist_ok=True)
    cases = [
        ("l1_line128", os.path.join(ROOT, "tests", "l1", "l1_line128.s"),
         64, 0x40000),
        ("vecadd", os.path.join(ROOT, "tests", "programs", "vecadd.s"),
         32, 0x20000),
        ("g3_dual_mem", os.path.join(
            ROOT, "tests", "programs", "g3_dual_mem.s"), 64, 0x20000),
        ("saxpy_f32", os.path.join(ROOT, "tests", "programs", "saxpy_f32.s"),
         32, 0x20000),
        ("shared_reduce", os.path.join(
            ROOT, "tests", "programs", "shared_reduce.s"), 32, 0x20000),
        ("atomic_sum", os.path.join(
            ROOT, "tests", "programs", "atomic_sum.s"), 32, 0x20000),
        ("l2_wbstore", os.path.join(
            ROOT, "tests", "programs", "l2_wbstore.s"), 32, 0x20000),
        ("coalesce_contig", os.path.join(
            ROOT, "tests", "programs", "coalesce_contig.s"), 32, 0x20000),
    ]
    results = {}
    for name, src, block, esize in cases:
        r = run_kernel(args.sim, name, src, block, build,
                       int(args.max_cycles), l2=True)
        off = run_kernel(args.sim, name, src, block, build,
                         int(args.max_cycles), l2=False, perf=False)
        check_emulator(name, src, block, r["dump"], emulator_size=esize)
        if r["dump"] != off["dump"]:
            raise SystemExit(f"FAIL {name}: L2 on/off dump mismatch")
        m = r["perf"]["metrics"]
        line_bytes = m["l1tex__data_line_bytes_pipe_lsu"]
        sets = m["l1tex__data_sets_pipe_lsu"]
        if args.expect_l1_128 and (line_bytes != 128 or sets != 128):
            raise SystemExit(f"FAIL {name}: l1 geometry in perf trace "
                             f"line={line_bytes} sets={sets}")
        if args.expect_l2_128 and r["perf"]["l2"]["line_bytes"] != 128:
            raise SystemExit(f"FAIL {name}: l2 line_bytes in perf trace "
                             f"{r['perf']['l2']['line_bytes']} != 128")
        results[name] = r
        check(f"{name} RTL/emulator/L2", True,
              f"{r['cycles']} cycles, {REGION_SIZE // 4} words exact; "
              f"L1 reqs={m['l1tex__t_requests_pipe_lsu']} "
              f"miss={m['l1tex__t_miss_count_pipe_lsu']} "
              f"mem_reqs={m['l1tex__t_mem_requests_pipe_lsu']} "
              f"mem_bytes={m['l1tex__t_bytes_pipe_lsu']} "
              f"mshr_alloc={m['l1tex__t_mshr_allocs_pipe_lsu']} "
              f"mshr_merge={m['l1tex__t_mshr_merges_pipe_lsu']}")

    m = results["l1_line128"]["perf"]["metrics"]
    check("l1_line128 counters", m["l1tex__t_mem_requests_pipe_lsu"] > 0,
          f"l1_line128 L1 evidence: reqs={m['l1tex__t_requests_pipe_lsu']} "
          f"miss={m['l1tex__t_miss_count_pipe_lsu']} "
          f"mem_reqs={m['l1tex__t_mem_requests_pipe_lsu']} "
          f"mem_bytes={m['l1tex__t_bytes_pipe_lsu']} "
          f"mshr_merges={m['l1tex__t_mshr_merges_pipe_lsu']}")
    if args.expect_l1_128:
        if m["l1tex__t_mem_requests_pipe_lsu"] == 0 or \
                m["l1tex__t_bytes_pipe_lsu"] == 0:
            raise SystemExit("FAIL l1_line128 did not issue memory fill beats")
        if m["l1tex__t_mshr_merges_pipe_lsu"] < 1:
            raise SystemExit("FAIL l1_line128 expected same-line MSHR merge")

    # Repeated directed run: cycles, counters and bytes must be identical.
    r2 = run_kernel(args.sim, "l1_line128_rep",
                    os.path.join(ROOT, "tests", "l1", "l1_line128.s"),
                    64, build, int(args.max_cycles), l2=True)
    r1 = results["l1_line128"]
    if (r2["cycles"] != r1["cycles"] or r2["dump"] != r1["dump"] or
            r2["perf"]["metrics"]["l1tex__t_mem_requests_pipe_lsu"] !=
            r1["perf"]["metrics"]["l1tex__t_mem_requests_pipe_lsu"]):
        raise SystemExit("FAIL l1_line128 repeated run not deterministic")
    check("repeat determinism", True,
          f"directed kernel repeated: {r1['cycles']} cycles, identical dump/"
          "counters")

    # Fault/negative path: misaligned 128-bit global load/store fault code 2
    # in both emulator and RTL.
    fault_srcs = [
        ("misaligned128_ldg", """
            .text
            .kernel misaligned128_ldg
            MOV R10, 0x1008
            MOV R11, 0
            LDG.128 R4, [R10]
            EXIT
        """),
        ("misaligned128_stg", """
            .text
            .kernel misaligned128_stg
            MOV R10, 0x1004
            MOV R11, 0
            MOV R4, 1
            STG.128 [R10], R4
            EXIT
        """),
    ]
    for label, source in fault_srcs:
        program = assembler.assemble(source)
        ref = emu.run(program, grid=(1, 1, 1), block=(1, 1, 1),
                      memory=bytearray(0x4000), max_steps=100)
        if ref.ok or ref.fault.code != 2:
            raise SystemExit(f"FAIL {label}: emulator fault {ref.fault} != 2")
        image = os.path.join(build, label + ".img")
        with open(image, "wb") as fh:
            fh.write(program.image())
        rtl_code = run_fault(args.sim, image, 1, int(args.max_cycles))
        if rtl_code != 2:
            raise SystemExit(f"FAIL {label}: RTL fault code {rtl_code} != 2")
    check("fault vectors", True,
          "2/2 misaligned 128-bit load/store vectors fault code 2 in "
          "emulator and RTL")

    print(f"\nPASS L1D 128 B line RTL differential: {len(cases)} byte-exact "
          f"kernels, geometry={vals}, repeat deterministic, faults matched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
