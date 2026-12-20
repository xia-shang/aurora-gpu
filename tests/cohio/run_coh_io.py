#!/usr/bin/env python3
"""Directed Verilator differential for the bounded coherent I/O coordinator.

Elaborates ``aurora.CohIoCoordinatorGen`` and builds ``tb_coh_io.cpp``.
Covers capability/reset, disabled reject, ordered participant
invalidate/flush/fence acknowledgements with programmable master delays and
L2 writeback flush timing, stale-epoch suppression, malformed/unsupported
command/master/domain matrix, queue full/FIFO, timeout/retry/exhausted
evidence (including L2 flush timeout), active-master status and IRQ
mask/W1C.

Exit code 77 when Verilator is unavailable and ``--skip-if-missing`` is set.

    python3 tests/cohio/run_coh_io.py [--skip-build]
"""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = os.path.join(ROOT, "hw", "build", "coh_io")
RTL_DIR = os.path.join(ROOT, "hw", "build", "rtl-coh-io-unit")
RTL = os.path.join(RTL_DIR, "CohIoCoordinator.sv")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "coh_io_tb")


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
    os.makedirs("/tmp/opencode", exist_ok=True)
    env = dict(os.environ)

    def run(cmd: list[str], cwd: str = ROOT) -> None:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True,
                              text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout + proc.stderr)
            raise SystemExit(f"command failed: {' '.join(cmd)}")

    if not args.skip_build:
        # Follow the repository single-heavy-build rule: serialize elaboration
        # and Verilator compilation with every full simulator build.
        lock = open("/tmp/opencode/aurora-build.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            run([os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
                 "runMain aurora.CohIoCoordinatorGen build/rtl-coh-io-unit"])
            os.makedirs(OBJ_DIR, exist_ok=True)
            run(["verilator", "--cc", "--exe", "--build", "-O1", "-j",
                 str(int(os.environ.get("JOBS", "2"))),
                 "--top-module", "CohIoCoordinator", "-Mdir", OBJ_DIR,
                 "-o", "coh_io_tb", "-Wno-fatal", "-Wno-WIDTH",
                 "-Wno-UNOPTFLAT", "-Wno-CASEINCOMPLETE", "-Wno-UNUSEDSIGNAL",
                 "-Wno-LATCH", "-Wno-MULTIDRIVEN", "-Wno-INFINITELOOP",
                 RTL, os.path.join(ROOT, "tests", "cohio", "tb_coh_io.cpp")])
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
    if not os.path.isfile(SIM):
        raise SystemExit(f"missing simulator {SIM}")
    proc = subprocess.run([SIM], cwd=ROOT, env=env, capture_output=True,
                          text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"FAIL coh_io_tb exited {proc.returncode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
