#!/usr/bin/env python3
"""G4.2g host MMIO + integrated differential check for the memory controller.

On a default build (``AuroraConfig.memCtl=false``) the ``MEMCTL_*`` window
(``0x19b0..0x19fc``) reads zero and writes are ignored. On an opt-in
``AURORA_MEMCTL=1`` build the script validates capability/control/status and
loud rejection of the unsupported 128-byte line mode and reserved encodings,
then runs short RTL kernels (``l2_wbstore``, ``atomic_sum``, ``l2_zero``)
through L2 + controller, checks byte-exact output against the emulator and
checks the exposed row/refresh/queue/grant counters. One kernel is re-run to
confirm deterministic cycles and counters.

Exit 77 (CTest SKIP) with ``--skip-if-missing`` when ``--sim`` is absent.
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
sys.path.insert(0, os.path.join(ROOT, "tests"))

from aurora_asm import assembler, emu  # noqa: E402

HOST_SCRIPT = os.path.join(ROOT, "tests", "memctl", "host.script")
REGION_BASE = 0x1000
REGION_SIZE = 0x1800
RG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
MEMCTL_RE = re.compile(
    r"memctl: cap=(0x[0-9a-fA-F]+) ctl=(0x[0-9a-fA-F]+) "
    r"status=(0x[0-9a-fA-F]+) faults=(\d+) last=(0x[0-9a-fA-F]+) "
    r"reqs=(\d+) row_hit=(\d+) row_miss=(\d+) bank_conflict=(\d+) "
    r"refresh=(\d+) refresh_defer=(\d+) aging=(\d+) read=(\d+) "
    r"write=(\d+) atomic=(\d+) qcyc=(\d+) maxq=(\d+) active=(\d+) "
    r"refactive=(\d+) last_addr_lo=(0x[0-9a-fA-F]+)")

CAP_OPT_IN = 0x40424441
# One entry per RG in tests/memctl/host.script.
EXPECT_OPT_IN = [
    CAP_OPT_IN, 7, 1, 0, 0,
    1, 7,
    7, 0x11, 1, 0x10,
    7, 2, 0x80000007,
    3, 0x20,
    4, 0x30,
    7, 1, 4,
    0, 0,
    7, 1,
    0, 0, 0,
]
EXPECT_DEFAULT = [0] * len(EXPECT_OPT_IN)


def check(name: str, ok: bool, detail: str) -> None:
    if not ok:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}", flush=True)


def assemble(src: str, hex_path: str, img_path: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", hex_path, "--image", img_path],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def parse_memctl(out: str) -> dict:
    m = MEMCTL_RE.search(out)
    if not m:
        raise SystemExit("FAIL no memctl summary line in simulator output")
    keys = ("cap", "ctl", "status", "faults", "last", "reqs", "row_hit",
            "row_miss", "bank_conflict", "refresh", "refresh_defer", "aging",
            "read", "write", "atomic", "qcyc", "maxq", "active",
            "refactive", "last_addr_lo")
    vals = {}
    for k, v in zip(keys, m.groups()):
        vals[k] = int(v, 0)
    return vals


def run_kernel(sim: str, name: str, block: int, build: str,
               max_cycles: int = 200000) -> dict:
    src = os.path.join(ROOT, "tests", "programs", name + ".s")
    hex_path = os.path.join(build, name + ".hex")
    img_path = os.path.join(build, name + ".img")
    assemble(src, hex_path, img_path)
    dump_path = os.path.join(build, name + ".out")
    cmd = [sim, "--image", img_path, "--grid", "1", "--block", str(block),
           "--l2", "1", "--max-cycles", str(max_cycles), "--dump", dump_path,
           "--dump-addr", hex(REGION_BASE), "--dump-size", hex(REGION_SIZE)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: simulator exited {proc.returncode}")
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: no cycles/status line")
    status = int(m.group(2), 16)
    if status & 0x2 == 0 or status & 0x4:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {name}: did not complete cleanly "
                         f"(status=0x{status:x})")
    prog = assembler.assemble_file(src)
    ref = emu.run(prog, grid=(1, 1, 1), block=(block, 1, 1),
                  memory=bytearray(0x30000))
    if not ref.ok:
        raise SystemExit(f"FAIL {name}: emulator faulted: {ref.fault}")
    data = open(dump_path, "rb").read()
    if len(data) != REGION_SIZE:
        raise SystemExit(f"FAIL {name}: dump size {len(data)}")
    for off in range(0, REGION_SIZE, 4):
        got = int.from_bytes(data[off:off + 4], "little")
        want = int.from_bytes(ref.memory[REGION_BASE + off:
                                         REGION_BASE + off + 4], "little")
        if got != want:
            raise SystemExit(f"FAIL {name}: RTL/emulator mismatch at "
                             f"0x{REGION_BASE + off:04x}: {got} != {want}")
    stats = parse_memctl(out)
    return {"cycles": int(m.group(1)), "memctl": stats,
            "line": MEMCTL_RE.search(out).group(0), "out": out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--expect-opt-in", action="store_true",
                    help="require AURORA_MEMCTL=1 cap bit0 and run kernels")
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP simulator not found: {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim}")

    # First probe capability with the host script itself; an opt-in build is
    # identified by CAP bit0. If expectations disagree with --expect-opt-in,
    # fail loudly.
    with tempfile.NamedTemporaryFile(prefix="memctl_img_", dir="/tmp/opencode",
                                     delete=False) as tf:
        img = tf.name
    try:
        proc = subprocess.run(
            [args.sim, "--image", img, "--script", HOST_SCRIPT,
             "--max-cycles", "20000"], capture_output=True, text=True)
    finally:
        try:
            os.unlink(img)
        except OSError:
            pass
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL memctl host script exited {proc.returncode}")
    vals = [int(v, 16) for _, v in RG_RE.findall(out)]
    is_opt_in = bool(vals and (vals[0] & 1))
    if args.expect_opt_in and not is_opt_in:
        sys.stderr.write(out)
        raise SystemExit("FAIL --expect-opt-in but MEMCTL_CAP bit0=0 "
                         "(rebuild with AURORA_MEMCTL=1)")
    expect = EXPECT_OPT_IN if is_opt_in else EXPECT_DEFAULT
    if vals != expect:
        sys.stderr.write(out)
        for i, (g, w) in enumerate(zip(vals, expect)):
            if g != w:
                raise SystemExit(f"FAIL host MMIO RG#{i}: got 0x{g:x}, "
                                 f"want 0x{w:x}")
        raise SystemExit(f"FAIL host MMIO expected {len(expect)} values, "
                         f"got {len(vals)}")
    if not is_opt_in:
        print(f"PASS memctl default build: {len(vals)} MMIO checks, "
              "CAP=0 and window reads zero (writes ignored)", flush=True)
        if args.expect_opt_in:
            return 1
        if not os.path.exists(args.sim):
            return 77
        # Exercise one smoke kernel on the default build? Keep this script
        # focused on the controller window; existing smoke tests cover cycles.
        return 0

    check("host MMIO opt-in", True,
          f"{len(vals)} checks: CAP=0x{vals[0]:x}, valid control accepted, "
          "128 B line mode/reserved/mode 2/3 rejected with sticky fault + "
          "count + last raw value, clear/disable/re-enable W1P paths")

    build = os.path.join(ROOT, "build", "memctl-reg")
    os.makedirs(build, exist_ok=True)
    cases = [("l2_wbstore", 32), ("atomic_sum", 32), ("l2_zero", 16)]
    results = {}
    total_ok = True
    for name, block in cases:
        r = run_kernel(args.sim, name, block, build)
        s = r["memctl"]
        ok = (s["cap"] & 1) == 1 and s["reqs"] > 0 and \
            s["reqs"] == s["read"] + s["write"] + s["atomic"] and \
            s["row_hit"] + s["row_miss"] == s["reqs"] and \
            s["refresh"] > 0 and s["qcyc"] > 0 and 1 <= s["maxq"] <= 4
        if name == "atomic_sum":
            ok = ok and s["atomic"] > 0 and s["write"] > 0
        if name == "l2_wbstore":
            ok = ok and s["read"] > 0 and s["write"] > 0
        if name == "l2_zero":
            ok = ok and s["read"] > 0
        check(f"{name} integrated", ok,
              f"{r['cycles']} cycles, reqs={s['reqs']} "
              f"(r/w/a={s['read']}/{s['write']}/{s['atomic']}), "
              f"row_hit/miss={s['row_hit']}/{s['row_miss']}, "
              f"refresh={s['refresh']}/defer={s['refresh_defer']}, "
              f"bank_conflict={s['bank_conflict']}, qcyc={s['qcyc']}, "
              f"maxq={s['maxq']}, active={s['active']}")
        results[name] = r
        total_ok = total_ok and ok

    # Deterministic repeat of one kernel: identical cycles and counters.
    again = run_kernel(args.sim, "l2_wbstore", 32, build)
    check("integration deterministic", again["cycles"] ==
          results["l2_wbstore"]["cycles"] and
          again["line"] == results["l2_wbstore"]["line"],
          f"l2_wbstore repeated {again['cycles']} cycles, counters identical")
    total_ok = total_ok and again["cycles"] == results["l2_wbstore"]["cycles"] \
        and again["line"] == results["l2_wbstore"]["line"]
    return 0 if total_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
