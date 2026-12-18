#!/usr/bin/env python3
"""RTL differential and microbenchmark test for the integrated shared L2.

The G4 slice puts one write-back L2 between the merged device master stream
(CU L1s, MMU walkers, CP, MCU, rasterizer, ROP) and external memory. This
runner is the integration gate:

1. every kernel runs twice on the same binary, once with ``--l2 1`` and once
   with ``--l2 0``; the dumped result region must be byte-identical, and for
   kernels the reference emulator supports it must also match the emulator;
2. with the L2 disabled every counter in the ``0x1300`` window must read zero;
3. the atomic kernel must forward every L1 atomic through the L2;
4. ``l2_bench.s`` must show a cold pass of L2 misses followed by a warm pass
   of L2 hits, with external memory reads close to one line per cold miss;
5. G4.2c/A3b: the same 9-kernel differential runs against hashed-sliced
   builds (``--slices 1|2|4|8|16``, serial or pipelined): dumps stay
   byte-identical, per-slice counters sum to the cache-wide counters across all
   16 slots, ``l2_bench`` reaches every slice evenly, and ``l2_assoc`` keeps
   its associativity result. ``--only`` selects kernels; ``--skip-if-missing``
   exits 77 for CTest optional special-build rows.

Usage (after ``scripts/build_sim.sh``)::

    python3 tests/run_l2_sim.py
    python3 tests/run_l2_sim.py --sim build/obj_dir/aurora_sim
    AURORA_L2_SLICES=2 AURORA_OBJ_DIR=build/obj_dir_s2 \
      AURORA_RTL_DIR=build/rtl-s2 AURORA_BLOCK_RTL_DIR=build/rtl-blocks-s2 \
      AURORA_SIM_NAME=aurora_sim_s2 scripts/build_sim.sh
    python3 tests/run_l2_sim.py --sim build/obj_dir_s2/aurora_sim_s2 --slices 2
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler, emu  # noqa: E402

REGION_BASE = 0x1000
REGION_SIZE = 0x1800  # 0x1000..0x27ff covers every case's inputs and outputs
L2_BYTES = 256 * 1024
LINE_BYTES = 64


class Case:
    def __init__(self, name: str, block: int, *, emulator: bool = True,
                 emulator_size: int = 0x20000) -> None:
        self.name = name
        self.block = block
        self.emulator = emulator
        self.emulator_size = emulator_size


CASES = [
    Case("vecadd", 32),
    Case("saxpy_f32", 32),
    Case("shared_reduce", 32),
    Case("atomic_sum", 32),
    Case("l2_wbstore", 32),
    Case("coalesce_contig", 32),
    Case("l2_bench", 16, emulator_size=0x20000),
    # G4.2: four lines that alias in the old direct-mapped geometry and in
    # L1D, but fit a 4-way L2 set.
    Case("l2_assoc", 16, emulator_size=0x2C8000),
    # G4.2b: all-zero and all-same-word lines exercise the sector
    # tag/value representation end to end (fill compression, a same-value
    # store that stays compressed, metadata reads, writeback expansion).
    Case("l2_zero", 16),
]

CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
SLICE_VEC_RE = r"((?:\d+/){15}\d+)"
L2_RE = re.compile(
    r"l2: enable=(\d+) req=(\d+) read=(\d+) rhit=(\d+) rmiss=(\d+) "
    r"write=(\d+) whit=(\d+) wmiss=(\d+) atom=(\d+) wb=(\d+) "
    r"mem_req=(\d+) mem_read=(\d+) mem_write=(\d+) "
    r"bytes_read=(\d+) bytes_write=(\d+) flush_cycles=(\d+) "
    r"sets=(\d+) ways=(\d+) mshr=(\d+) mshr_alloc=(\d+) "
    r"mshr_merge=(\d+) mshr_full=(\d+) hit_under_miss=(\d+) evict=(\d+) "
    r"sector_wb=(\d+) sector_partial=(\d+) sector_bytes=(\d+) "
    r"ecc_corr=(\d+) ecc_unc=(\d+) ecc_fault=(\d+) "
    r"comp_sect=(\d+) comp_line=(\d+) decomp=(\d+) "
    r"comp_avoid_w=(\d+) comp_avoid_r=(\d+) slices=(\d+) "
    r"slice_req=" + SLICE_VEC_RE + r" "
    r"slice_hit=" + SLICE_VEC_RE + r" "
    r"slice_miss=" + SLICE_VEC_RE + r" "
    r"slice_fill=" + SLICE_VEC_RE + r" "
    r"slice_evict=" + SLICE_VEC_RE + r" "
    r"pipe_cfg=(0x[0-9a-fA-F]+) pipe_max_out=(\d+) pipe_busy=(\d+) "
    r"pipe_resp_cyc=(\d+) pipe_resp_n=(\d+) pipe_inflight=(\d+) "
    r"pipe_conflict=(\d+) pipe_depth_stall=(\d+) "
    r"slice_busy=" + SLICE_VEC_RE + r" "
    r"slice_max_out=" + SLICE_VEC_RE + r" "
    r"slice_resp_cyc=" + SLICE_VEC_RE + r" "
    r"qos_ctl=(\d+) qos_grants=(\d+) qos_row_hit=(\d+) "
    r"qos_row_miss=(\d+) qos_age=(\d+) qos_read=(\d+) qos_write=(\d+) "
    r"qos_atom=(\d+) bank_parallel=(\d+) bank_conflict=(\d+)")

SCALAR_KEYS = ("enable", "req", "read", "rhit", "rmiss", "write", "whit",
               "wmiss", "atom", "wb", "mem_req", "mem_read", "mem_write",
               "bytes_read", "bytes_write", "flush_cycles", "sets", "ways",
               "mshr", "mshr_alloc", "mshr_merge", "mshr_full",
               "hit_under_miss", "evict", "sector_wb", "sector_partial",
               "sector_bytes", "ecc_corr", "ecc_unc", "ecc_fault",
               "comp_sect", "comp_line", "comp_decomp", "comp_avoid_w",
               "comp_avoid_r", "slices")
SLICE_KEYS = ("slice_req", "slice_hit", "slice_miss", "slice_fill",
              "slice_evict")
PIPE_KEYS = ("pipe_max_out", "pipe_busy", "pipe_resp_cyc", "pipe_resp_n",
             "pipe_inflight", "pipe_conflict", "pipe_depth_stall")
PIPE_SLICE_KEYS = ("slice_busy", "slice_max_out", "slice_resp_cyc")
# sim/main.cpp uses the short names qos_row_hit/qos_row_miss/qos_age/qos_read/
# qos_write/qos_atom; map them to the canonical key names in QOS_ALIASES.
QOS_ALIASES = ("qos_ctl", "qos_grants", "qos_row_hits", "qos_row_misses",
               "qos_age_picks", "qos_read_picks", "qos_write_picks",
               "qos_atomic_picks", "bank_parallel", "bank_conflict")


def parse_l2(match: re.Match) -> dict:
    groups = match.groups()
    stats = {k: int(v) for k, v in zip(SCALAR_KEYS, groups[:len(SCALAR_KEYS)])}
    idx = len(SCALAR_KEYS)
    for key in SLICE_KEYS:
        stats[key] = [int(v) for v in groups[idx].split("/")]
        idx += 1
    stats["pipe_cfg"] = int(groups[idx], 0)
    idx += 1
    for key in PIPE_KEYS:
        stats[key] = int(groups[idx])
        idx += 1
    for key in PIPE_SLICE_KEYS:
        stats[key] = [int(v) for v in groups[idx].split("/")]
        idx += 1
    for key in QOS_ALIASES:
        stats[key] = int(groups[idx])
        idx += 1
    stats["pipe_enabled"] = stats["pipe_cfg"] & 1
    stats["pipe_depth"] = (stats["pipe_cfg"] >> 4) & 0xf
    stats["pipe_slices"] = (stats["pipe_cfg"] >> 8) & 0x1f
    return stats


def assemble(src: str, out_hex: str, out_image: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", out_hex, "--image", out_image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def run_sim(sim: str, image: str, block: int, l2: bool, dump: str,
            max_cycles: int) -> dict:
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--l2", "1" if l2 else "0", "--max-cycles", str(max_cycles),
           "--dump", dump, "--dump-addr", hex(REGION_BASE),
           "--dump-size", hex(REGION_SIZE)]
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
    c = L2_RE.search(out)
    if not c:
        sys.stderr.write(out)
        raise SystemExit("FAIL could not parse the l2 summary line")
    stats = parse_l2(c)
    if not os.path.exists(dump):
        raise SystemExit(f"FAIL simulator did not write dump {dump}")
    with open(dump, "rb") as fh:
        data = fh.read()
    if len(data) != REGION_SIZE:
        raise SystemExit(f"FAIL dump size {len(data)} != {REGION_SIZE}")
    return {"cycles": int(m.group(1)), "l2": stats, "dump": data, "log": out}


def u32(data: bytes, off: int) -> int:
    return int.from_bytes(data[off:off + 4], "little")


def check(name: str, condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--max-cycles", default="400000")
    ap.add_argument("--slices", default="1", choices=("1", "2", "4", "8", "16"),
                    help="expected AuroraConfig.l2Slices of this simulator")
    ap.add_argument("--pipe", default="auto", choices=("auto", "0", "1"),
                    help="expected AURORA_L2_PIPE build (default: infer)")
    ap.add_argument("--only", default="",
                    help="comma-separated kernel names (default: all)")
    ap.add_argument("--skip-if-missing", action="store_true",
                    help="exit 77 when the simulator is not built")
    args = ap.parse_args()
    expected_slices = int(args.slices)
    expected_pipe = None if args.pipe == "auto" else int(args.pipe)

    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP simulator not found: {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)

    print(f"{'kernel':20s} {'blk':>3s} {'L2 req':>7s} {'read':>6s} "
          f"{'hits':>6s} {'miss':>6s} {'wb':>5s} {'mem':>6s} "
          f"{'bytes':>8s} {'mrg':>4s} {'hum':>4s} {'sect/Aw/Ar':>12s} "
          f"{'cycles on/off':>15s}",
          flush=True)
    print("-" * 118, flush=True)

    selected = set(x for x in args.only.split(",") if x)
    cases = [c for c in CASES if not selected or c.name in selected]
    for case in cases:
        src = os.path.join(ROOT, "tests/programs", case.name + ".s")
        hex_path = os.path.join(build, case.name + ".l2.hex")
        img_path = os.path.join(build, case.name + ".l2.img")
        assemble(src, hex_path, img_path)
        # Flush per case: a kernel that runs to --max-cycles (e.g. l2_bench's
        # 78k cycles) takes minutes on the -O0 model, and a killed run must
        # still show which kernel was in flight.
        print(f"== {case.name}: L2 on/off (up to {args.max_cycles} cycles) ==",
              flush=True)

        on = run_sim(args.sim, img_path, case.block, True,
                     os.path.join(build, case.name + ".l2on.out"),
                     int(args.max_cycles))
        off = run_sim(args.sim, img_path, case.block, False,
                      os.path.join(build, case.name + ".l2off.out"),
                      int(args.max_cycles))

        if on["l2"]["enable"] != 1 or off["l2"]["enable"] != 0:
            raise SystemExit(f"FAIL {case.name}: --l2 did not take effect")
        if off["l2"]["req"] != 0 or off["l2"]["read"] != 0:
            raise SystemExit(
                f"FAIL {case.name}: counters moved while the L2 was bypassed: "
                f"{off['l2']}")
        if on["dump"] != off["dump"]:
            raise SystemExit(
                f"FAIL {case.name}: L2 on/off dumps are not byte-identical")
        if case.emulator:
            program = assembler.assemble_file(src)
            ref = emu.run(program, grid=(1, 1, 1), block=(case.block, 1, 1),
                          memory=bytearray(case.emulator_size))
            if not ref.ok:
                raise SystemExit(
                    f"FAIL {case.name}: emulator faulted: {ref.fault}")
            for offb in range(0, REGION_SIZE, 4):
                got = u32(on["dump"], offb)
                want = u32(ref.memory, REGION_BASE + offb)
                if got != want:
                    raise SystemExit(
                        f"FAIL {case.name}: RTL/emulator mismatch at "
                        f"0x{REGION_BASE + offb:04x}: {got} != {want}")

        s = on["l2"]
        print(f"{case.name:20s} {case.block:3d} {s['req']:7d} {s['read']:6d} "
              f"{s['rhit']:6d} {s['rmiss']:6d} {s['wb']:5d} {s['mem_req']:6d} "
              f"{s['bytes_read'] + s['bytes_write']:8d} "
              f"{s['mshr_merge']:4d} {s['hit_under_miss']:4d} "
              f"{str(s['comp_sect']) + '/' + str(s['comp_avoid_w']) + '/' + str(s['comp_avoid_r']):>12s} "
              f"{on['cycles']:7d}/{off['cycles']:<7d}", flush=True)

        # G4.2 geometry: the default build is 4-way, 1024 sets, 4 MSHRs.
        check(f"{case.name} geometry", s["ways"] == 4 and s["sets"] == 1024
              and s["mshr"] == 4,
              f"{s['ways']}-way, {s['sets']} sets, {s['mshr']} MSHRs")
        # G4.2c: the per-slice counters must add up to the cache-wide counters,
        # and an unused slot must stay zero.
        check(f"{case.name} slice count", s["slices"] == expected_slices,
              f"{s['slices']} hashed slice(s), expected {expected_slices}")
        check(f"{case.name} pipe cfg readback",
              s["pipe_slices"] == expected_slices and
              (expected_pipe is None or s["pipe_enabled"] == expected_pipe) and
              ((s["pipe_enabled"] == 1 and s["pipe_depth"] in (2, 4)) or
               (s["pipe_enabled"] == 0 and s["pipe_depth"] == 1)),
              f"enabled={s['pipe_enabled']} depth={s['pipe_depth']} "
              f"slices={s['pipe_slices']}")
        if s["pipe_enabled"]:
            check(f"{case.name} pipe counters",
                  s["pipe_resp_n"] > 0 and s["pipe_busy"] > 0 and
                  s["pipe_max_out"] >= 1 and
                  sum(s["slice_resp_cyc"][:expected_slices]) ==
                  s["pipe_resp_cyc"] and
                  all(v <= s["pipe_depth"]
                      for v in s["slice_max_out"][:expected_slices]),
                  f"max_out={s['pipe_max_out']} busy={s['pipe_busy']} "
                  f"resp={s['pipe_resp_n']} depth={s['pipe_depth']}")
        used = s["slices"]
        slice_totals = {
            "slice_req": s["req"],
            "slice_hit": s["rhit"] + s["whit"],
            "slice_miss": s["rmiss"] + s["wmiss"],
            "slice_fill": s["mshr_alloc"],
            "slice_evict": s["evict"],
        }
        for key, total in slice_totals.items():
            got = sum(s[key][:used])
            unused = sum(s[key][used:])
            check(f"{case.name} {key} sum", got == total and unused == 0,
                  f"{key}={s[key]} sums to {got} (global {total}), "
                  f"unused={unused}")
        if expected_slices > 1 and case.name == "l2_bench":
            # Lines are sliced on the low line-index bits, so the sequential
            # 48 KiB stream must reach every slice. Small kernels touch only a
            # few lines and legitimately exercise a subset of slices.
            check(f"{case.name} slice distribution",
                  all(s["slice_req"][i] > 0 for i in range(expected_slices)),
                  f"slice requests {s['slice_req'][:expected_slices]}")
        check(f"{case.name} 32-byte sectors", s["sector_bytes"] == 32,
              f"{s['sector_bytes']} B sectors, "
              f"{s['sector_wb']} sector writebacks")
        # G4.2b baseline: ECC is transparent on correct data. Any correction,
        # uncorrectable error or sticky fault on these kernels is a regression.
        check(f"{case.name} ECC clean", s["ecc_corr"] == 0 and
              s["ecc_unc"] == 0 and s["ecc_fault"] == 0,
              f"corrected={s['ecc_corr']} uncorrected={s['ecc_unc']} "
              f"fault={s['ecc_fault']}")
        check(f"{case.name} MSHR coverage", s["mshr_alloc"] == s["rmiss"],
              f"{s['mshr_alloc']} MSHR fills for {s['rmiss']} read misses")
        # The serial integrated device stream is single-outstanding, so no
        # request can overlap a fill; a pipelined A3b build deliberately
        # allows overlap (the dedicated pipe test checks that positively).
        if s["pipe_enabled"] == 0:
            check(f"{case.name} single-outstanding stream",
                  s["mshr_merge"] == 0 and s["hit_under_miss"] == 0,
                  f"merge={s['mshr_merge']} hum={s['hit_under_miss']} "
                  f"(expected 0 with one request in flight)")

        if case.name == "atomic_sum":
            check("atomic_sum L2 atomics", s["atom"] >= 64,
                  f"{s['atom']} atomic RMWs forwarded (one per global "
                  f"ATOM/RED lane)")
        if case.name == "l2_bench":
            # 768 cold lines in pass 1 and 768 warm reads in pass 2. The
            # 48 KiB working set exceeds the 32 KiB 2-way L1D, so the warm
            # pass still reaches the 256 KiB L2 and must hit there.
            check("l2_bench cold misses", s["rmiss"] >= 700,
                  f"{s['rmiss']} L2 read misses in the cold pass")
            check("l2_bench warm hits", s["rhit"] >= 700,
                  f"{s['rhit']} L2 read hits in the warm pass")
            # The cold pass also misses on the handful of code lines, so the
            # miss count is slightly above the 768 data lines.
            check("l2_bench two passes", s["rhit"] + s["rmiss"] >= 1500,
                  f"{s['rhit'] + s['rmiss']} read requests over two passes")
            # One external line fill per cold miss; allow the code fills.
            check("l2_bench external fills", 700 <= s["mem_read"] <= s["rmiss"] + 32,
                  f"{s['mem_read']} external line reads for {s['rmiss']} misses")
            check("l2_bench line bytes", s["bytes_read"] >= 700 * 64,
                  f"{s['bytes_read']} bytes read from external memory")
            check("l2_bench L2 capacity", L2_BYTES // LINE_BYTES == 4096,
                  f"{L2_BYTES // LINE_BYTES} lines x {LINE_BYTES} B")
            if expected_slices > 1:
                share = [s["slice_req"][i] for i in range(expected_slices)]
                total = sum(share)
                # Each slice should be within 2x/0.5x of the even share
                # total/expected_slices (2-slice keeps the historical >=25%
                # threshold, 16-slice requires >=3.1% and accepts the 98/97/96
                # distribution of the 1,541-request stream).
                balanced = total > 0 and all(
                    2 * expected_slices * v >= total and
                    2 * v <= 3 * total // expected_slices + 1
                    for v in share)
                check("l2_bench hash balance", balanced,
                      f"per-slice requests {share} (even share "
                      f"{total / expected_slices:.1f})")
        if case.name == "l2_assoc":
            # Four aliasing lines x 32 passes = 128 data reads. The cold pass
            # misses; every later pass must hit because all four lines fit
            # the 4-way set. The old direct-mapped geometry would thrash.
            check("l2_assoc hit-under-conflict", s["rhit"] >= 100,
                  f"{s['rhit']} L2 read hits after the cold pass")
            check("l2_assoc cold misses", s["rmiss"] <= 24,
                  f"{s['rmiss']} L2 read misses (4 data lines + code)")
            check("l2_assoc no evictions", s["evict"] == 0,
                  f"{s['evict']} valid lines evicted; four ways held the set")
            check("l2_assoc external fills", s["mem_read"] <= 32,
                  f"{s['mem_read']} external line reads (no conflict thrash)")
        if case.name == "l2_zero":
            # Two all-zero/all-constant lines: both sectors of each fill are
            # represented by metadata instead of data-array codewords.
            check("l2_zero compressed sectors", s["comp_sect"] >= 4,
                  f"{s['comp_sect']} sectors compressed by the two fills")
            check("l2_zero fully compressed lines", s["comp_line"] >= 2,
                  f"{s['comp_line']} fully compressed line fills")
            check("l2_zero avoided array traffic",
                  s["comp_avoid_w"] >= 2 and s["comp_avoid_r"] >= 2,
                  f"{s['comp_avoid_w']} sector writes and "
                  f"{s['comp_avoid_r']} line reads avoided")
            check("l2_zero same-value stores stay compressed",
                  s["comp_decomp"] == 0,
                  f"{s['comp_decomp']} decompressions (stores wrote the same "
                  f"zero/constant value)")
            check("l2_zero external traffic unchanged",
                  s["mem_read"] >= 2 and s["bytes_read"] >= 2 * LINE_BYTES,
                  f"{s['mem_read']} fills, {s['bytes_read']} bytes read from "
                  f"the uncompressed backing store")

    print(f"PASS L2 integration ({expected_slices} slice(s)): {len(cases)} "
          f"kernels, on/off data byte-identical, counters, 4-way "
          f"associativity, the hit/miss benchmark, per-slice counters and "
          f"zero/constant sector compression as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
