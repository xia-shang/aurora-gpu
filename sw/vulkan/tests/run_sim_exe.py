#!/usr/bin/env python3
"""Run one Vulkan test executable with AURORA_VK_BACKEND=sim.

Usage: run_sim_exe.py <aurora_sim> <test-executable> [args...]

Exit code 77 (CTest SKIP) when the simulator is missing, so a build without
the RTL model does not turn the whole texture CTest row red.
"""

from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    sim, exe, *rest = sys.argv[1:]
    if not os.access(sim, os.X_OK):
        print(f"skip: simulator '{sim}' is not executable")
        return 77
    env = dict(os.environ)
    env["AURORA_SIM"] = os.path.abspath(sim)
    env["AURORA_VK_BACKEND"] = "sim"
    env["VK_LOADER_DEBUG"] = "error"
    # The -O0 Verilator system model is slow; a 64x64 texture pass can exceed
    # the ICD's 300 s default.  Keep the CTest harness timeout as the bound.
    env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    # The RTL fragment pass is wall-clock bound; the full filter/wrap matrix is
    # covered by the raw-kernel differential.  Keep the ICD end-to-end run to
    # nearest, bilinear, REPEAT and TLD.
    env.setdefault("AURORA_VK_TEXTURE_ONLY", "nearest,linear,repeat,fetch")
    return subprocess.run([exe] + rest, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
