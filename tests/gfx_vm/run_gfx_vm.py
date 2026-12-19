#!/usr/bin/env python3
"""Directed Verilator RTL test for the graphics memory translator.

Elaborates ``aurora.GfxVmGen`` (``GfxMemTranslator`` with the internal Sv39
walker) and drives its three slave ports (rasterizer, ROP, primitive
assembler) against a flat line-memory model with independent data and walker
channels. Covers:

* legacy physical bypass with zero translation requests and unchanged
  request/response timing;
* translated raster read, ROP write and assembler read at VA != PA with
  physical requests issued only at the translated PAs and page-table walks on
  the real walker master;
* per-context isolation: the same VAs under a second root map to different
  physical pages; explicit flush-by-ASID observes a leaf remap; flush-all
  clears global/non-global entries;
* precise fault evidence (invalid PTE code 2, write access, ROP engine,
  context/ASID/VMID/VA), no physical request issued on fault, sticky clear via
  ``faultClear`` with post-mortem fields retained, repair+flush recovery;
* loud rejection of an unsupported atomic attribute (code 9) and bad satp
  mode (code 6);
* translation hit/miss/walk/walk-line/flush counters.

Exit code 77 when Verilator is unavailable and ``--skip-if-missing`` is set.

    python3 tests/gfx_vm/run_gfx_vm.py [--skip-build]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = os.path.join(ROOT, "hw", "build", "gfx_vm")
RTL_DIR = os.path.join(BUILD, "rtl")
RTL = os.path.join(RTL_DIR, "GfxMemTranslator.sv")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "gfx_vm_tb")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    # CTest does not always source scripts/env.sh; locate the repo-pinned
    # Verilator under .tools before deciding to skip.
    local_bin = os.path.join(ROOT, ".tools", "root", "usr", "bin")
    if not shutil.which("verilator") and os.path.isdir(local_bin):
        os.environ["PATH"] = local_bin + os.pathsep + os.environ.get("PATH", "")
    verilator_root = os.path.join(ROOT, ".tools", "root", "usr", "share",
                                  "verilator")
    if "VERILATOR_ROOT" not in os.environ and os.path.isdir(verilator_root):
        os.environ["VERILATOR_ROOT"] = verilator_root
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
             "runMain aurora.GfxVmGen build/gfx_vm/rtl"])
        os.makedirs(OBJ_DIR, exist_ok=True)
        run(["verilator", "--cc", "--exe", "--build", "-O1", "-j",
             str(int(os.environ.get("JOBS", "2"))),
             "--top-module", "GfxMemTranslator", "-Mdir", OBJ_DIR,
             "-o", "gfx_vm_tb", "-Wno-fatal", "-Wno-WIDTH", "-Wno-UNOPTFLAT",
             "-Wno-CASEINCOMPLETE", "-Wno-UNUSEDSIGNAL", "-Wno-LATCH",
             "-Wno-MULTIDRIVEN", "-Wno-INFINITELOOP",
             RTL, os.path.join(ROOT, "tests", "gfx_vm", "tb_gfx_vm.cpp")])
    if not os.path.isfile(SIM):
        raise SystemExit(f"missing simulator {SIM}")
    proc = subprocess.run([SIM], cwd=ROOT, env=env, capture_output=True,
                          text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"FAIL gfx_vm_tb exited {proc.returncode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
