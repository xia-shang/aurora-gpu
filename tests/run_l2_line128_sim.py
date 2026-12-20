#!/usr/bin/env python3
"""G4.2g.2 host MMIO + integrated RTL differential for 128 B L2 mode,
compressed backing and per-request cache-policy sideband.

Default build (``AuroraConfig.l2LineBytes=64``, no sideband/compressed
backing): the whole ``L2X_*`` window (``0x2420..0x247f``) reads zero and
writes are ignored. Opt-in build (``AURORA_L2_LINE=128
AURORA_L2_COMP_BACKING=1 AURORA_L2_SIDEBAND=1``): validate capability/control
status and the loud rejection matrix, then run short RTL kernels through the
128 B L2 + compressed backing sidecar, check byte-exact dumps against the
emulator and L2-off, and check line/beat/compressed-backing counters, cycle
determinism and drain-on-flush. Exits 77 with ``--skip-if-missing``.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
from aurora_asm import assembler, emu  # noqa: E402

SCRIPT = os.path.join(ROOT, "tests", "l2x", "host.script")
RG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
L2X_RE = re.compile(
    r"l2x: cap=(0x[0-9a-fA-F]+) ctl=(0x[0-9a-fA-F]+) "
    r"status=(0x[0-9a-fA-F]+) faults=(\d+) last=(0x[0-9a-fA-F]+) "
    r"line_bytes=(\d+) sectors=(\d+) beats=(\d+) sets=(\d+) "
    r"busy_cyc=(\d+) sb_reqs=(\d+) sb_rejects=(\d+) comp_entries=(\d+) "
    r"comp_occ=(\d+) comp_peak=(\d+) comp_writes=(\d+) "
    r"comp_avoid_w=(\d+) comp_avoid_wb=(\d+) comp_rhit=(\d+) "
    r"comp_avoid_r=(\d+) comp_avoid_rb=(\d+) comp_expand=(\d+) "
    r"comp_drain=(\d+) comp_back_reqs=(\d+)")
KEYS = (
    "cap", "ctl", "status", "faults", "last", "line_bytes", "sectors",
    "beats", "sets", "busy_cyc", "sb_reqs", "sb_rejects", "comp_entries",
    "comp_occ", "comp_peak", "comp_writes", "comp_avoid_w", "comp_avoid_wb",
    "comp_rhit", "comp_avoid_r", "comp_avoid_rb", "comp_expand",
    "comp_drain", "comp_back_reqs",
)

# Default build RGs: probe 0x2420 and the fields written by host.script are
# all zero; opt-in expectation below lists every RG in host.script order.
PROBE_REGS = [0x2420, 0x2424, 0x2428, 0x242C, 0x2430, 0x2434, 0x2438,
              0x243C, 0x2440]
OPT_EXPECT = [
    0x0100488F,  # CAP: ver1, 4 sectors, 8 entries, line 128, all built
    0x11, 0x07,  # reset CTL/STATUS
    0, 0, 128, 4, 2, 512,  # faults, last, line bytes/sectors/beats, sets
    0x10, 0x05,  # disable comp backing valid
    0x11, 0x07, 0, 0,  # re-enable + clear W1P
    0x11, 0x0F, 1, 0x1,  # mismatched mode 0 rejected (sticky status/faults/last)
    0x11, 0x07, 1, 0x1,  # clear fault
    2, 0x21, 0x0F,  # mode 2 rejected
    3, 0x31,  # mode 3 rejected
    0x07, 3, 0x31,  # clear fault with 0x51
    4, 0x13, 0x0F,  # low reserved bit rejected
    5, 0x80000011,  # high reserved bits rejected
    0x11, 0x07, 5, 0x80000011,  # clear W1P, faults/last remain
    0, 0, 8, 0, 0,  # idle counters: sb req/rej, comp entries/occ/writes
]


def assemble(src: str, hex_path: str, img_path: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", hex_path, "--image", img_path],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def run_kernel(sim: str, name: str, block: int, build: str, extra=(),
               emulator_size: int = 0x20000):
    src = os.path.join(ROOT, "tests", "programs", name + ".s")
    hex_path = os.path.join(build, name + ".hex")
    img_path = os.path.join(build, name + ".img")
    assemble(src, hex_path, img_path)
    dump_path = os.path.join(build, name + ".out")
    cmd = [sim, "--image", img_path, "--grid", "1", "--block", str(block),
           "--l2", "1", "--max-cycles", "400000",
           "--dump", dump_path, "--dump-addr", "0x1000",
           "--dump-size", "0x1800", *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: simulator exited {proc.returncode}")
    cm = CYCLES_RE.search(out)
    if not cm:
        raise SystemExit(f"FAIL {name}: no cycles/status line")
    status = int(cm.group(2), 16)
    if not (status & 0x2) or (status & 0x4):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: status=0x{status:x}")
    lm = L2X_RE.search(out)
    if not lm:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: no l2x summary line")
    st = {k: int(v, 0) for k, v in zip(KEYS, lm.groups())}
    data = open(dump_path, "rb").read()
    if len(data) != 0x1800:
        raise SystemExit(f"FAIL {name}: dump size {len(data)}")
    program = assembler.assemble_file(src)
    ref = emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                  memory=bytearray(emulator_size))
    if not ref.ok:
        raise SystemExit(f"FAIL {name}: emulator faulted: {ref.fault}")
    for off in range(0, 0x1800, 4):
        got = int.from_bytes(data[off:off + 4], "little")
        want = int.from_bytes(ref.memory[0x1000 + off:0x1004 + off], "little")
        if got != want:
            raise SystemExit(f"FAIL {name}: RTL/emulator mismatch at "
                             f"0x{0x1000 + off:04x}: {got} != {want}")
    return {"cycles": int(cm.group(1)), "dump": data, "l2x": st, "log": out}


def run_kernel_l2off(sim: str, name: str, block: int, build: str):
    src = os.path.join(ROOT, "tests", "programs", name + ".s")
    hex_path = os.path.join(build, name + "_off.hex")
    img_path = os.path.join(build, name + "_off.img")
    assemble(src, hex_path, img_path)
    dump_path = os.path.join(build, name + "_off.out")
    cmd = [sim, "--image", img_path, "--grid", "1", "--block", str(block),
           "--l2", "0", "--max-cycles", "400000",
           "--dump", dump_path, "--dump-addr", "0x1000",
           "--dump-size", "0x1800"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name} l2-off: exited {proc.returncode}")
    return open(dump_path, "rb").read()


def check(name: str, ok: bool, detail: str) -> None:
    if not ok:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--expect-opt-in", action="store_true")
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP simulator not found: {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim}")

    with tempfile.NamedTemporaryFile(prefix="l2x_img_", dir="/tmp/opencode",
                                     delete=False) as tf:
        img = tf.name
    try:
        proc = subprocess.run(
            [args.sim, "--image", img, "--script", SCRIPT,
             "--max-cycles", "20000"],
            capture_output=True, text=True)
    finally:
        try:
            os.unlink(img)
        except OSError:
            pass
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL l2x host script exited {proc.returncode}")
    vals = [int(v, 16) for _, v in RG_RE.findall(out)]
    is_opt_in = bool(vals and (vals[0] & 1))
    if args.expect_opt_in and not is_opt_in:
        sys.stderr.write(out)
        raise SystemExit("FAIL --expect-opt-in but L2X_CAP bit0=0 "
                         "(rebuild with AURORA_L2_LINE=128 "
                         "AURORA_L2_COMP_BACKING=1 AURORA_L2_SIDEBAND=1)")
    if not is_opt_in:
        if any(vals):
            raise SystemExit(f"FAIL default build L2X window not zero: {vals}")
        # Probe every word in the window on the default build too.
        probe = [0] * (0x60 // 4)
        with tempfile.NamedTemporaryFile(prefix="l2x_probe_", dir="/tmp/opencode",
                                         delete=False) as tf:
            pimg = tf.name
        with tempfile.NamedTemporaryFile(prefix="l2x_p_", suffix=".script",
                                         dir="/tmp/opencode", delete=False) as tf:
            script = tf.name
            tf.write(b"E\n")
            for addr in range(0x2420, 0x2480, 4):
                tf.write(f"RG 0x{addr:x}\n".encode())
        try:
            pp = subprocess.run(
                [args.sim, "--image", pimg, "--script", script,
                 "--max-cycles", "5000"], capture_output=True, text=True)
        finally:
            for f in (pimg, script):
                try:
                    os.unlink(f)
                except OSError:
                    pass
        if pp.returncode != 0:
            sys.stderr.write(pp.stdout + pp.stderr)
            raise SystemExit("FAIL default L2X probe script failed")
        probe = [int(v, 16) for _, v in RG_RE.findall(pp.stdout + pp.stderr)]
        if any(probe):
            raise SystemExit(f"FAIL default build L2X window reads nonzero: {probe}")
        print(f"PASS l2x default build: {len(probe)} window words zero, "
              f"host script {len(vals)} writes/reads ignored", flush=True)
        return 0

    if vals != OPT_EXPECT:
        for i, (g, w) in enumerate(zip(vals, OPT_EXPECT)):
            if g != w:
                raise SystemExit(f"FAIL L2X host RG#{i}: got 0x{g:x} want 0x{w:x}")
        raise SystemExit(f"FAIL L2X host expected {len(OPT_EXPECT)} values, got {len(vals)}")
    check("host MMIO opt-in", True,
          f"{len(vals)} checks: CAP=0x{vals[0]:x}, valid controls, mismatched "
          "line modes 0/2/3 and reserved bits rejected loudly with sticky "
          "fault/count/last, clear W1P paths")

    build = os.path.join(ROOT, "build", "l2x-reg")
    os.makedirs(build, exist_ok=True)
    cases = [
        ("vecadd", 32, 0x20000), ("saxpy_f32", 32, 0x20000),
        ("shared_reduce", 32, 0x20000), ("atomic_sum", 32, 0x20000),
        ("l2_wbstore", 32, 0x20000), ("l2_zero", 16, 0x20000),
        ("l2_assoc", 16, 0x2C8000), ("l2_backing", 32, 0x80000),
    ]
    results = {}
    for name, block, esize in cases:
        r = run_kernel(args.sim, name, block, build,
                       emulator_size=esize)
        off = run_kernel_l2off(args.sim, name, block, build)
        if r["dump"] != off:
            raise SystemExit(f"FAIL {name}: L2 on/off dump mismatch")
        s = r["l2x"]
        ok = (s["line_bytes"] == 128 and s["sectors"] == 4 and
              s["beats"] == 2 and s["sets"] == 512 and
              s["cap"] == 0x0100488F)
        check(f"{name} geometry/on-off", ok,
              f"{r['cycles']} cycles, l2x={s['line_bytes']}B/"
              f"{s['sectors']}sectors/{s['beats']}beats/{s['sets']}sets, "
              f"back_reqs={s['comp_back_reqs']} comp_w={s['comp_writes']} "
              f"avoid_w={s['comp_avoid_w']}/{s['comp_avoid_wb']}B "
              f"rhit={s['comp_rhit']} avoid_r={s['comp_avoid_r']}/"
              f"{s['comp_avoid_rb']}B expand={s['comp_expand']} "
              f"drain={s['comp_drain']}, dump byte-identical L2 on/off")
        results[name] = r

    # Compression + compressed backing values.
    z = results["l2_zero"]["l2x"]
    check("l2_zero compressed backing writes", z["comp_writes"] > 0 and
          z["comp_avoid_w"] > 0 and z["comp_avoid_wb"] > 0 and
          z["comp_expand"] > 0,
          f"writes={z['comp_writes']} avoid_w={z['comp_avoid_w']}/"
          f"{z['comp_avoid_wb']}B expand={z['comp_expand']} "
          f"drains={z['comp_drain']}")
    check("l2_zero flush drains sidecar", z["comp_occ"] == 0 and
          z["comp_drain"] > 0,
          f"occupancy={z['comp_occ']} drainEntries={z['comp_drain']}")
    b = results["l2_backing"]["l2x"]
    check("l2_backing compressed read elision", b["comp_rhit"] > 0 and
          b["comp_avoid_r"] > 0 and b["comp_avoid_rb"] > 0 and
          b["comp_avoid_w"] > 0 and b["comp_drain"] > 0 and
          b["comp_occ"] == 0,
          f"rhit={b['comp_rhit']} avoid_r={b['comp_avoid_r']}/"
          f"{b['comp_avoid_rb']}B avoid_w={b['comp_avoid_w']} "
          f"drains={b['comp_drain']} occupancy={b['comp_occ']}")
    a = results["atomic_sum"]["l2x"]
    check("atomic_sum compressed backing/atomic path", a["comp_back_reqs"] > 0,
          f"backing_reqs={a['comp_back_reqs']} comp_writes={a['comp_writes']} "
          f"expansions={a['comp_expand']} (atomics forwarded byte-exact)")
    # Deterministic repeat of l2_wbstore.
    again = run_kernel(args.sim, "l2_wbstore", 32, build)
    wb = results["l2_wbstore"]
    check("l2_wbstore deterministic", again["cycles"] == wb["cycles"] and
          again["l2x"] == wb["l2x"] and again["dump"] == wb["dump"],
          f"{wb['cycles']} cycles/counters/dump identical on repeat")
    print(f"PASS l2x opt-in integration: {len(cases)} kernels byte-exact "
          "on/off, 128 B geometry, compressed backing and counters verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
