#!/usr/bin/env python3
"""Batch 14 P1/P2 render-breadth host/RTL differential.

Runs test_render_breadth on RefBackend and SimBackend and requires
byte-identical dumps for partial renderArea clear/draw (dynamic + render pass),
all four ROP colour formats, partial/unmatched colour resolves, D24S8/
D32S8 load-store operations and secondary query/conditional inheritance.
Skips (77) without an executable simulator.
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys

TIMEOUT = 7200
EXPECTED_FILES = 24


def skip(msg: str):
    print(f"skip: {msg}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str, log: str):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_RENDER_BREADTH_OUT": outdir,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log, "w") as f:
        p = subprocess.run([test], env=env, stdout=f,
                           stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return p.returncode, open(log).read()


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not executable")
    ref_dir = os.path.join(outdir, "ref")
    rtl_dir = os.path.join(outdir, "rtl")
    hashes = {}
    failures = []
    for backend, d in (("ref", ref_dir), ("sim", rtl_dir)):
        rc, log = run(test, icd, backend, d,
                      os.path.join(outdir, f"{backend}.log"))
        hashes[backend] = (rc, log)
        if rc != 0:
            failures.append(f"{backend} run exit {rc}")
        if "test_render_breadth: PASS" not in log:
            failures.append(f"{backend} missing PASS")
    rtl_log = hashes["sim"][1]
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not execute a graphics draw")
    ref_files = sorted(os.path.basename(p) for p in glob.glob(ref_dir + "/*.bin"))
    rtl_files = sorted(os.path.basename(p) for p in glob.glob(rtl_dir + "/*.bin"))
    if len(ref_files) != EXPECTED_FILES:
        failures.append(f"ref dumps {len(ref_files)} != {EXPECTED_FILES}")
    if ref_files != rtl_files:
        failures.append(f"dump sets differ: {ref_files} vs {rtl_files}")
    total = 0
    for name in ref_files:
        rp = os.path.join(ref_dir, name)
        tp = os.path.join(rtl_dir, name)
        if not os.path.exists(tp):
            continue
        a = open(rp, "rb").read()
        b = open(tp, "rb").read()
        if len(a) != len(b):
            failures.append(f"{name}: size {len(a)} != {len(b)}")
            continue
        diff = sum(1 for x, y in zip(a, b) if x != y)
        total += diff
        if diff:
            failures.append(f"{name}: {diff} ref/RTL byte differences")
    print(f"info: {len(ref_files)} dumps, {total} ref/RTL byte differences")
    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print(f"render_breadth_rtl: PASS ({len(ref_files)} dumps, {total} diffs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
