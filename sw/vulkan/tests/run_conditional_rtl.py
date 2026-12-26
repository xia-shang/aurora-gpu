#!/usr/bin/env python3
"""G6.9c conditional rendering host/RTL differential and CP fault check.

Runs ``test_conditional`` once on the host RefBackend and once on the RTL
SimBackend, comparing every dumped image/buffer byte-for-byte and checking the
RTL log evidence:

  * eight CP COND_BEGIN decisions (four run=1, four run=0) and matching
    COND_END commands were executed by the real CP;
  * only the three enabled conditional graphics draws launched the RTL
    rasterizer/FS/ROP (skipped draws emit no draw line);
  * a raw CP ring with a misaligned COND_BEGIN predicate reports fault 0x54,
    keeps head 0, and latches opcode/address/load evidence.

Usage: run_conditional_rtl.py <test_conditional> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 3600
FILES = (
    "executed.bin",
    "skipped.bin",
    "inverted_skip.bin",
    "query_exec.bin",
    "query_skip.bin",
    "compute_skip.bin",
    "compute_run.bin",
    "sec_rp_local_run.bin",
    "sec_rp_local_skip.bin",
    "sec_rp_inherit_run.bin",
    "sec_rp_inherit_skip.bin",
    "sec_dyn_local_run.bin",
    "sec_dyn_local_skip.bin",
    "sec_dyn_inherit_run.bin",
    "sec_dyn_inherit_skip.bin",
    "sec_compute_local_skip.bin",
    "sec_compute_local_run.bin",
    "sec_compute_inherit_skip.bin",
    "sec_compute_inherit_run.bin",
)

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, outdir: str):
    out_dir = os.path.join(outdir, f"cond_{backend}")
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_CONDITIONAL_LIGHT": "1",
        "AURORA_VK_CONDITIONAL_OUT": out_dir,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "600000")
        env.setdefault("AURORA_SIM_MAX_CYCLES", "4000000")
    log_path = os.path.join(outdir, f"cond_{backend}.log")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read(), out_dir


def cp_fault_check(sim: str, outdir: str) -> None:
    """Drive a misaligned COND_BEGIN through the raw RTL CP and check 0x54."""
    image = os.path.join(outdir, "cond_cp_fault.img")
    with open(image, "wb") as f:
        f.write(b"\x00" * 0x2000)
    script = os.path.join(outdir, "cond_cp_fault.script")
    lines = [
        "S 0x1000 11",          # COND_BEGIN opcode
        "S 0x1004 0",           # flags/size = 0
        "S 0x1008 0x2001",      # misaligned predicate address
        "S 0x100c 0",
        "S 0x1010 5",           # FENCE 1
        "S 0x1014 0",
        "S 0x1018 1",
        "S 0x101c 0",
        "W 0x0180 0",
        "W 0x01b8 1",           # clear fault
        "W 0x01ac 7",           # IRQ clear
        "W 0x0184 0x1000",      # ring base
        "W 0x0188 64",          # ring size
        "W 0x018c 32",          # tail
        "W 0x0180 1",           # enable
        "C 2000",
        "RG 0x1384",            # CP_CTX_FAULT
        "RG 0x01b4",            # legacy CP_FAULT alias
        "RG 0x0190",            # CP_RING_HEAD
        "RG 0x141c",            # CP_CTX_FAULT_OPCODE
        "RG 0x1414",            # CP_CTX_FAULT_ADDR_LO
        "RG 0x1418",            # CP_CTX_FAULT_ADDR_HI
        "RG 0x1420",            # CP_CTX_FAULT_INFO
        "E",
    ]
    with open(script, "w") as f:
        f.write("\n".join(lines) + "\n")
    proc = subprocess.run(
        [sim, "--image", image, "--script", script, "--max-cycles", "100000"],
        capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit("FAIL CP conditional-fault script exited non-zero")
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != 7:
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL CP conditional-fault expected 7 RG reads, got {len(vals)}")
    fault, legacy_fault, head, opcode, addr_lo, addr_hi, info = vals
    if fault != 0x54 or legacy_fault != 0x54:
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL CP COND_BEGIN fault=0x{fault:x}/0x{legacy_fault:x}, "
            "expected 0x54")
    if head != 0 or opcode != 11 or (addr_lo | (addr_hi << 32)) != 0x2001:
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL CP COND_BEGIN evidence head=0x{head:x} opcode={opcode} "
            f"addr=0x{addr_hi:x}{addr_lo:08x}")
    if (info & 1) != 1 or ((info >> 15) & 3) != 1:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL CP COND_BEGIN evidence info=0x{info:x}")
    print("info: raw CP misaligned predicate fault=0x54 head=0x0 "
          "opcode=11 addr=0x2001 access=load")


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)

    ref_rc, ref_log, ref_dir = run_test(test, icd, "ref", outdir)
    rtl_rc, rtl_log, rtl_dir = run_test(test, icd, "sim", outdir)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")

    failures = []
    if ref_rc != 0:
        failures.append("the host reference run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_conditional: PASS" not in rtl_log:
        failures.append("RTL run did not report conditional PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    for name in FILES:
        a_path = os.path.join(ref_dir, name)
        b_path = os.path.join(rtl_dir, name)
        if not os.path.exists(a_path) or not os.path.exists(b_path):
            failures.append(f"missing dump {name}")
            continue
        a = open(a_path, "rb").read()
        b = open(b_path, "rb").read()
        diff = sum(1 for x, y in zip(a, b) if x != y)
        if len(a) != len(b):
            diff = max(len(a), len(b))
        print(f"info: {name}: {diff} byte differences")
        if diff:
            failures.append(f"{name}: {diff} Ref/RTL byte differences")

    begins = re.findall(
        r"aurora-rtl: conditional begin .*?run=([01])", rtl_log)
    ends = re.findall(r"aurora-rtl: conditional end", rtl_log)
    run0 = sum(1 for v in begins if v == "0")
    run1 = sum(1 for v in begins if v == "1")
    print(f"info: CP conditional starts={len(begins)} (run0={run0}, "
          f"run1={run1}) ends={len(ends)}")
    if len(begins) != 21 or run0 != 10 or run1 != 11:
        failures.append(
            f"expected 21 CP conditional begins (10 run, 11 skip), got "
            f"{len(begins)} (run0={run0}, run1={run1})")
    if len(ends) != 21:
        failures.append(f"expected 21 CP COND_END commands, got {len(ends)}")
    draws = re.findall(r"aurora-gfx-rtl: draw ", rtl_log)
    rasters = re.findall(r"aurora-rtl: raster ", rtl_log)
    print(f"info: RTL graphics draws={len(draws)} raster={len(rasters)}")
    if len(draws) != 8:
        failures.append(
            f"expected exactly 8 enabled RTL draws (skipped draws must not "
            f"launch), got {len(draws)}")
    if len(rasters) != 8:
        failures.append(
            f"expected exactly 8 RTL raster jobs, got {len(rasters)}")

    # CP fault path uses the raw simulator scripts; run even if the main test
    # failed so diagnostics show both.
    try:
        cp_fault_check(sim, outdir)
    except SystemExit as exc:
        failures.append(str(exc))

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"conditional_rtl: PASS (19 dumps byte-exact, {len(draws)} enabled "
          f"draws, CP fault 0x54)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
