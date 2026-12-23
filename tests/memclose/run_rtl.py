#!/usr/bin/env python3
"""Build and run the Batch-14 memclose standalone RTL benches.

All elaboration/Verilator builds are serialized under the shared
``/tmp/opencode/aurora-build.lock`` with ``JOBS=2``.  Generators are reused
from the repository (``AtsPriGen``, ``TwoStageMmuGen``, ``MemControllerGen``,
``CohIoCoordinatorGen``, ``CompressedBackingGen``) and only the new benches in
``tests/memclose/`` are compiled.

    python3 tests/memclose/run_rtl.py [--only h1,h2,...] [--skip-build]
                                      [--save-baseline]
"""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOCK = "/tmp/opencode/aurora-build.lock"

SLICES = {
    "h1": {
        "gen": "aurora.AtsPriGen",
        "rtl_dir": "build/memclose/rtl-h1-atspr",
        "rtl_file": "AtsPri.sv",
        "top": "AtsPri",
        "bench": "h1_ats_race_tb.cpp",
        "sim": "h1_ats_race_tb",
    },
    "h2": {
        "gen": "aurora.TwoStageMmuGen",
        "rtl_dir": "build/memclose/rtl-h2-two-stage",
        "rtl_file": "TwoStageMmu.sv",
        "top": "TwoStageMmu",
        "bench": "h2_two_stage_race_tb.cpp",
        "sim": "h2_two_stage_race_tb",
    },
    "h3": {
        "gen": "aurora.MemControllerGen",
        "rtl_dir": "build/memclose/rtl-h3-memctl",
        "rtl_file": "MemController.sv",
        "top": "MemController",
        "bench": "h3_dram_trace_tb.cpp",
        "sim": "h3_dram_trace_tb",
        "baseline": "h3_rtl_trace.jsonl",
    },
    "h4": {
        "gen": "aurora.CohIoCoordinatorGen",
        "rtl_dir": "build/memclose/rtl-h4-cohio",
        "rtl_file": "CohIoCoordinator.sv",
        "top": "CohIoCoordinator",
        "bench": "h4_coh_race_tb.cpp",
        "sim": "h4_coh_race_tb",
    },
    "h5": {
        "gen": "aurora.CompressedBackingGen",
        "rtl_dir": "build/memclose/rtl-h5-l2comp",
        "rtl_file": "CompressedBacking.sv",
        "top": "CompressedBacking",
        "bench": "h5_cache_stress_tb.cpp",
        "sim": "h5_cache_stress_tb",
        "baseline": "h5_rtl_trace.jsonl",
    },
}


def tool_env() -> dict:
    env = dict(os.environ)
    tools = os.path.join(ROOT, ".tools")
    java = os.path.join(tools, "root", "usr", "lib", "jvm",
                        "java-21-openjdk-amd64")
    paths = [
        os.path.join(java, "bin"),
        os.path.join(tools, "sbt", "bin"),
        os.path.join(tools, "root", "usr", "bin"),
        os.path.join(tools, "root", "usr", "share", "verilator", "bin"),
        env.get("PATH", ""),
    ]
    env["JAVA_HOME"] = java
    env["PATH"] = os.pathsep.join(p for p in paths if p)
    env["VERILATOR_ROOT"] = os.path.join(tools, "root", "usr", "share",
                                         "verilator")
    env.setdefault("JOBS", "2")
    return env


def run(cmd: list[str], env: dict, capture: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=ROOT, env=env, text=True,
                          capture_output=capture)
    if proc.returncode != 0:
        if capture:
            sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(f"command failed: {' '.join(cmd)}")
    return proc


def build_slice(key: str, cfg: dict, env: dict, skip_build: bool,
                skip_sbt: bool = False) -> str:
    # sbt runs from hw/, so the generator output argument is relative to hw/
    # while the Verilator source path is resolved under ROOT/hw/.
    rtl_dir = os.path.join(ROOT, "hw", cfg["rtl_dir"])
    rtl = os.path.join(rtl_dir, cfg["rtl_file"])
    obj = os.path.join(ROOT, "build", "memclose", f"obj_{key}")
    sim = os.path.join(obj, cfg["sim"])
    if not skip_build:
        if not skip_sbt:
            run([os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
                 f"runMain {cfg['gen']} {cfg['rtl_dir']}"], env)
        os.makedirs(obj, exist_ok=True)
        run(["verilator", "--cc", "--exe", "--build", "-O1", "-j",
             str(env.get("JOBS", "2")), "--top-module", cfg["top"],
             "-Mdir", obj, "-o", cfg["sim"], "-Wno-fatal",
             "-Wno-WIDTH", "-Wno-UNOPTFLAT", "-Wno-CASEINCOMPLETE",
             "-Wno-UNUSEDSIGNAL", "-Wno-LATCH", "-Wno-MULTIDRIVEN",
             "-Wno-INFINITELOOP", rtl,
             os.path.join(ROOT, "tests", "memclose", cfg["bench"])],
            env)
    if not os.path.isfile(sim):
        raise SystemExit(f"missing simulator {sim}")
    return sim


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="h1,h2,h3,h4,h5")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-sbt", action="store_true")
    ap.add_argument("--save-baseline", action="store_true")
    args = ap.parse_args()
    want = [k.strip().lower() for k in args.only.split(",") if k.strip()]
    for key in want:
        if key not in SLICES:
            raise SystemExit(f"unknown slice {key}")
    env = tool_env()
    ok = True
    sims: dict[str, str] = {}
    if not args.skip_build:
        os.makedirs("/tmp/opencode", exist_ok=True)
        with open(LOCK, "w") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                for key in want:
                    sims[key] = build_slice(key, SLICES[key], env, False,
                                            args.skip_sbt)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    for key in want:
        cfg = SLICES[key]
        sim = (build_slice(key, cfg, env, True) if args.skip_build
               else sims[key])
        proc = subprocess.run([sim], cwd=ROOT, env=env, text=True,
                              capture_output=True)
        sys.stdout.write(proc.stdout)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            ok = False
            print(f"FAIL {key}: simulator exited {proc.returncode}",
                  file=sys.stderr)
            continue
        if args.save_baseline and "baseline" in cfg:
            path = os.path.join(ROOT, "tests", "memclose", cfg["baseline"])
            lines = [ln for ln in proc.stdout.splitlines()
                     if ln.startswith(("H3TRACE ", "H5TRACE "))]
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            print(f"saved {len(lines)} trace records to {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
