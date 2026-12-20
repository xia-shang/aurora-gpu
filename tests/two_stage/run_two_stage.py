#!/usr/bin/env python3
"""Directed Verilator differential for the bounded two-stage Sv39 unit.

Elaborates ``aurora.TwoStageMmuGen`` and builds the standalone bench in
``tests/two_stage/tb_two_stage.cpp``. The bench covers:

* stage-2-disabled single-stage pass-through with zero stage-2 requests or
  counters;
* VA -> GPA -> HPA two-stage translation with both walkers and line reads;
* stage-1/stage-2 fault attribution (invalid PTE, permission, A/D), sticky
  fault evidence including intermediate GPA and access, clear/recovery;
* GPA range rejection (code 11) and unsupported stage-2 configuration
  rejection (code 10) with no memory request issued;
* flush-all, flush-by-ASID and stage-2-only flush remap observation;
* translation/request/TLB/walk/flush counters and enable=0 bypass;
* G4.4.3 opt-in nested stage-1 PTE GPA->HPA fetch translation: translated
  memS1 line addresses, stage-2 walk/TLB reuse, stage-1 PWC reuse, write PTE
  read semantics with stage-2 D=0 table leaves, nested PTE-fetch and data
  fault attribution, alternate-HPA table remap + flush/reload, in-flight
  flush epoch protection, flush-by-ASID and the nested config-rejection
  matrix (code 12 nested-without-stage-2, code 10 bad stage-2 config, bypass).

Exit code 77 when Verilator is unavailable and ``--skip-if-missing`` is set.

    python3 tests/two_stage/run_two_stage.py [--skip-build]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = os.path.join(ROOT, "hw", "build", "two_stage")
RTL_DIR = os.path.join(ROOT, "hw", "build", "rtl-two-stage")
RTL = os.path.join(RTL_DIR, "TwoStageMmu.sv")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "two_stage_tb")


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
             "runMain aurora.TwoStageMmuGen build/rtl-two-stage"])
        os.makedirs(OBJ_DIR, exist_ok=True)
        run(["verilator", "--cc", "--exe", "--build", "-O1", "-j",
             str(int(os.environ.get("JOBS", "2"))),
             "--top-module", "TwoStageMmu", "-Mdir", OBJ_DIR,
             "-o", "two_stage_tb", "-Wno-fatal", "-Wno-WIDTH",
             "-Wno-UNOPTFLAT", "-Wno-CASEINCOMPLETE", "-Wno-UNUSEDSIGNAL",
             "-Wno-LATCH", "-Wno-MULTIDRIVEN", "-Wno-INFINITELOOP",
             RTL, os.path.join(ROOT, "tests", "two_stage", "tb_two_stage.cpp")])
    if not os.path.isfile(SIM):
        raise SystemExit(f"missing simulator {SIM}")
    proc = subprocess.run([SIM], cwd=ROOT, env=env, capture_output=True,
                          text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"FAIL two_stage_tb exited {proc.returncode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
