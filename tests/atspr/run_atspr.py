#!/usr/bin/env python3
"""Directed Verilator differential for the bounded ATS/PRI service.

Elaborates ``aurora.AtsPriGen`` and builds ``tb_atspr.cpp`` with Verilator.
Covers capability/reset, disabled rejection, ASID/VMID/VA/permission/access/
form/scope validation fault matrix, ordered PRG responses, four-entry queue
capacity/backpressure, PRGI global/VMID/ASID/VA-range broadcasts and flush
acknowledgement, stale-epoch suppression, response/invalidation timeout/
retry/terminal faults, start-block priority, IRQ mask/pending/W1C.

Exit code 77 when Verilator is unavailable and ``--skip-if-missing`` is set.

    python3 tests/atspr/run_atspr.py [--skip-build]
"""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = os.path.join(ROOT, "hw", "build", "atspr")
RTL_DIR = os.path.join(ROOT, "hw", "build", "rtl-atspr-unit")
RTL = os.path.join(RTL_DIR, "AtsPri.sv")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "atspr_tb")
LOCK = "/tmp/opencode/aurora-build.lock"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)
    env = dict(os.environ)
    jobs = int(env.get("JOBS", "2"))
    # Prefer the repository-local toolchain when the caller has not sourced
    # scripts/env.sh (e.g. a bare CTest invocation).
    local_bin = os.path.join(ROOT, ".tools", "root", "usr", "bin")
    local_vbin = os.path.join(ROOT, ".tools", "root", "usr", "share",
                              "verilator", "bin")
    env["PATH"] = os.pathsep.join(
        [p for p in (local_bin, local_vbin, env.get("PATH", "")) if p])
    env.setdefault("VERILATOR_ROOT",
                   os.path.join(ROOT, ".tools", "root", "usr", "share",
                                "verilator"))
    if not args.skip_build and not shutil.which("verilator", path=env["PATH"]):
        if args.skip_if_missing:
            print("SKIP: verilator not available")
            return 77
        raise SystemExit("verilator not available")

    def run(cmd: list[str], cwd: str = ROOT) -> None:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True,
                              text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout + proc.stderr)
            raise SystemExit(f"command failed: {' '.join(cmd)}")

    if not args.skip_build:
        os.makedirs(os.path.dirname(LOCK), exist_ok=True)
        with open(LOCK, "w") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            run([os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
                 "runMain aurora.AtsPriGen build/rtl-atspr-unit"])
            os.makedirs(OBJ_DIR, exist_ok=True)
            run(["verilator", "--cc", "--exe", "--build", "-O1", "-j",
                 str(jobs), "--top-module", "AtsPri", "-Mdir", OBJ_DIR,
                 "-o", "atspr_tb", "-Wno-fatal", "-Wno-WIDTH",
                 "-Wno-UNOPTFLAT", "-Wno-CASEINCOMPLETE", "-Wno-UNUSEDSIGNAL",
                 "-Wno-LATCH", "-Wno-MULTIDRIVEN", "-Wno-INFINITELOOP",
                 RTL, os.path.join(ROOT, "tests", "atspr", "tb_atspr.cpp")])
    if not os.path.isfile(SIM):
        raise SystemExit(f"missing simulator {SIM}")
    proc = subprocess.run([SIM], cwd=ROOT, env=env, capture_output=True,
                          text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"FAIL atspr_tb exited {proc.returncode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
