#!/usr/bin/env python3
"""G7 closure full-RTL firmware service/query/preemption/telemetry matrix.

Boots the unchanged real PicoRV32 firmware and exercises existing query
surfaces: G74 service query (0x83) matching the independent
``service_split_model`` + ``service_ext_model``, read-only firmware boot/IRQ
info (0x1d/0x19), scheduler preemption query fields (0x43), and heartbeat
(0x02, checked nonzero).  Both 24-word G74 window snapshots must match the
independent model exactly, proving queries and preemption telemetry do not
mutate service ownership or evidence unexpectedly.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from service_ext_model import (  # noqa: E402
    ServiceExtModel, svc_query_arg,
    CMD_HEARTBEAT, CMD_IRQ_STATS, CMD_BOOT_INFO, CMD_SCHED_QUERY,
    CMD_SVC_QUERY, F_SCHED_PREEMPT_STATUS, F_SCHED_PREEMPT_CYCLES,
    F_SCHED_STATE,
)
from service_split_model import ServiceSplitModel, SVC_PM, SVC_SEC  # noqa: E402

DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
FW_BIN = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")
FW_SRC = os.path.join(ROOT, "sw", "gpu-fw")
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
MB_RE = re.compile(
    r"script: mcu op=0x([0-9a-fA-F]+) arg=0x([0-9a-fA-F]+) "
    r"reply=0x([0-9a-fA-F]+) status=0x([0-9a-fA-F]+)")
G74_ADDRS = [0x2780 + 4 * i for i in range(24)]


def build_script():
    lines = ["# G7 closure service/query/preemption/telemetry differential.",
             "E", "X 0x02c4 0x2 0x2 5000000"]
    expected_mb = []
    expected_regs = []
    svc = ServiceSplitModel()
    model = ServiceExtModel(svc)

    def snapshot_g74():
        for addr in G74_ADDRS:
            lines.append(f"RG 0x{addr:x}")
        expected_regs.extend(svc.registers())

    def mb(op, arg):
        arg &= 0xFFFFFFFF
        lines.append(f"MB 0x{op:x} 0x{arg:x} 2000000")
        expected = model.predict(op, arg)
        if expected is None:
            expected_mb.append((op, arg, None, 0))
        else:
            expected_mb.append((op, arg, expected[0], expected[1]))

    snapshot_g74()
    # Dynamic heartbeat is checked separately for nonzero; all deterministic
    # replies are compared exactly.
    mb(CMD_HEARTBEAT, 0)
    mb(CMD_IRQ_STATS, 0)
    mb(CMD_BOOT_INFO, 0)
    mb(CMD_SCHED_QUERY, F_SCHED_STATE)
    mb(CMD_SCHED_QUERY, F_SCHED_PREEMPT_STATUS)
    mb(CMD_SCHED_QUERY, F_SCHED_PREEMPT_CYCLES)
    mb(CMD_SCHED_QUERY, 0x0901)
    # G74 service query closure: open PM/SEC domain queries + invalid selector
    # reject with isolated fault evidence.
    mb(CMD_SVC_QUERY, svc_query_arg(SVC_PM, 7))
    mb(CMD_SVC_QUERY, svc_query_arg(SVC_SEC, 7))
    mb(CMD_SVC_QUERY, svc_query_arg(SVC_SEC, 9))
    mb(CMD_SVC_QUERY, svc_query_arg(SVC_SEC, 0))
    snapshot_g74()
    return lines, expected_mb, expected_regs, model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", DEFAULT_SIM))
    ap.add_argument("--max-cycles", default="20000000")
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        print(f"SKIP: simulator not available at {args.sim}")
        return 77
    stale = not os.path.isfile(FW_BIN)
    if not stale:
        mt = os.path.getmtime(FW_BIN)
        for dp, _dn, files in os.walk(FW_SRC):
            for name in files:
                if os.path.getmtime(os.path.join(dp, name)) > mt:
                    stale = True
    if stale:
        subprocess.run(["bash", os.path.join(ROOT, "scripts", "build_gpu_fw.sh")],
                       check=True, cwd=ROOT)
    out_dir = os.path.join(ROOT, "build", "g74_ext")
    os.makedirs(out_dir, exist_ok=True)
    image_path = os.path.join(out_dir, "g74_ext_zero.img")
    with open(image_path, "wb") as f:
        f.write(bytes(0x40000))
    lines, expected_mb, expected_regs, model = build_script()
    script_path = os.path.join(out_dir, "g74_ext.script")
    with open(script_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    cmd = [args.sim, "--image", image_path, "--gpu-fw", FW_BIN,
           "--script", script_path, "--max-cycles", args.max_cycles]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        print(f"FAIL simulator exited {proc.returncode}", file=sys.stderr)
        return 1
    mbs = [(int(op, 16), int(arg, 16), int(reply, 16), int(status, 16))
           for op, arg, reply, status in MB_RE.findall(out)]
    if len(mbs) != len(expected_mb):
        sys.stderr.write(out)
        print(f"FAIL expected {len(expected_mb)} replies, got {len(mbs)}",
              file=sys.stderr)
        return 1
    for idx, (got, exp) in enumerate(zip(mbs, expected_mb)):
        if got[0] != exp[0] or got[1] != exp[1] or got[3] != exp[3]:
            sys.stderr.write(out)
            print(f"FAIL action {idx}: got {got} expected {exp}",
                  file=sys.stderr)
            return 1
        if exp[2] is None:
            if got[2] == 0:
                sys.stderr.write(out)
                print(f"FAIL heartbeat reply is zero: {got}", file=sys.stderr)
                return 1
        elif got[2] != exp[2]:
            sys.stderr.write(out)
            print(f"FAIL action {idx}: got {got} expected {exp}",
                  file=sys.stderr)
            return 1
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(expected_regs):
        sys.stderr.write(out)
        print(f"FAIL expected {len(expected_regs)} register reads, got "
              f"{len(vals)}", file=sys.stderr)
        return 1
    for idx, (got, exp) in enumerate(zip(vals, expected_regs)):
        if got != (exp & 0xFFFFFFFF):
            sys.stderr.write(out)
            print(f"FAIL G74 register {idx}: got 0x{got:08x} expected "
                  f"0x{exp & 0xFFFFFFFF:08x}", file=sys.stderr)
            return 1
    cyc = re.search(r"cycles=(\d+)", out)
    cycles = int(cyc.group(1)) if cyc else 0
    print(f"PASS g74_ext_rtl: cycles={cycles} actions={len(mbs)} "
          f"reads={len(vals)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
