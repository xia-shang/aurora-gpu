#!/usr/bin/env python3
"""Verilator test for the in-GPU PicoRV32 firmware processor.

Builds the RV32I firmware image, then runs the self-checking `--mcu-test`
inside `aurora_sim`.  The test covers firmware boot from local SRAM, heartbeat
and mailbox, the GPU-memory aperture, MCU-driven CP ring configuration,
doorbell, fence completion, head writeback and a context switch.

Usage:
    python3 tests/run_gpu_mcu_sim.py [--sim PATH] [--skip-build]

Skips with exit code 0 when the simulator has not been built yet.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
FW_BIN = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")


def build_firmware():
    script = os.path.join(ROOT, "scripts", "build_gpu_fw.sh")
    print("== building GPU firmware ==")
    subprocess.run(["bash", script], check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", default=DEFAULT_SIM)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--max-cycles", default="20000000")
    args = parser.parse_args()

    if not os.path.exists(args.sim):
        print(f"SKIP: simulator not built at {args.sim}")
        print("      run scripts/build_sim.sh first")
        return 0

    if not args.skip_build:
        build_firmware()
    if not os.path.exists(FW_BIN):
        print(f"SKIP: firmware image missing at {FW_BIN}")
        return 0

    cmd = [args.sim, "--gpu-fw", FW_BIN, "--mcu-test",
           "--max-cycles", args.max_cycles]
    print("== running:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    sys.stdout.write(out)
    if proc.returncode != 0 or "GPU MCU TEST PASS" not in out:
        print("FAIL: GPU MCU test did not pass", file=sys.stderr)
        return 1
    print("PASS: GPU MCU firmware boot/mailbox/CP ring test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
