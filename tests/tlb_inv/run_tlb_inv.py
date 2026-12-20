#!/usr/bin/env python3
"""Directed Verilator differential for the bounded invalidation protocol.

Elaborates ``aurora.TlbInvalidationGen`` and builds ``tb_tlb_inv.cpp``.
Covers capability/reset, disabled rejection, global/VMID/ASID/VA-range
scope pulses and field matching, malformed-descriptor negative matrix,
four-entry queue full/backpressure, FIFO ordering, local-busy drain deferral,
timeout/retry success and retry-exhausted fault, stale-epoch suppression,
completion/fault IRQ masking and W1C clear.

Exit code 77 when Verilator is unavailable and ``--skip-if-missing`` is set.

    python3 tests/tlb_inv/run_tlb_inv.py [--skip-build]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = os.path.join(ROOT, "hw", "build", "tlb_inv")
RTL_DIR = os.path.join(ROOT, "hw", "build", "rtl-tlb-inv-unit")
RTL = os.path.join(RTL_DIR, "TlbInvalidation.sv")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "tlb_inv_tb")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    if not shutil.which("verilator"):
        if args.skip_if_missing:
            print("SKIP: verilator not available")
            return 77
        raise SystemExit("verilator not available")
    os.makedirs(BUILD, exist_ok=True)
    env = dict(os.environ)

    def run(cmd: list[str], cwd: str = ROOT) -> None:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True,
                              text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout + proc.stderr)
            raise SystemExit(f"command failed: {' '.join(cmd)}")

    if not args.skip_build:
        run([os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
             "runMain aurora.TlbInvalidationGen build/rtl-tlb-inv-unit"])
        os.makedirs(OBJ_DIR, exist_ok=True)
        run(["verilator", "--cc", "--exe", "--build", "-O1", "-j",
             str(int(os.environ.get("JOBS", "2"))),
             "--top-module", "TlbInvalidation", "-Mdir", OBJ_DIR,
             "-o", "tlb_inv_tb", "-Wno-fatal", "-Wno-WIDTH",
             "-Wno-UNOPTFLAT", "-Wno-CASEINCOMPLETE", "-Wno-UNUSEDSIGNAL",
             "-Wno-LATCH", "-Wno-MULTIDRIVEN", "-Wno-INFINITELOOP",
             RTL, os.path.join(ROOT, "tests", "tlb_inv", "tb_tlb_inv.cpp")])
    if not os.path.isfile(SIM):
        raise SystemExit(f"missing simulator {SIM}")
    proc = subprocess.run([SIM], cwd=ROOT, env=env, capture_output=True,
                          text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"FAIL tlb_inv_tb exited {proc.returncode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
