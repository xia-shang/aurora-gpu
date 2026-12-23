#!/usr/bin/env python3
"""Run real loud-rejection checks for unsupported memory/cache profile combos.

Each case invokes ``scripts/build_sim.sh`` with an invalid AURORA_* profile
combination.  The script's pre-elaboration guards must exit 2 before any RTL
elaboration/Verilator work with the expected diagnostic.  Cases are serialized
by ``scripts/build_sim.sh``'s own build lock.

    python3 tests/memclose/run_negative_matrix.py
"""
from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

CASES = [
    ({"AURORA_L2_LINE": "128", "AURORA_SHARED_MMU": "1"},
     "the L2 extension profile is a separate opt-in build"),
    ({"AURORA_L2_SIDEBAND": "1", "AURORA_COH_IO": "1"},
     "the L2 extension profile is a separate opt-in build"),
    ({"AURORA_ATS_PRI": "1", "AURORA_COH_IO": "1"},
     "AURORA_ATS_PRI is a separate opt-in build profile"),
    ({"AURORA_COH_IO": "1", "AURORA_SHARED_MMU": "1"},
     "AURORA_COH_IO is a separate opt-in build profile"),
    ({"AURORA_L1_LINE": "128", "AURORA_L2_LINE": "128",
      "AURORA_SECTOR_FILL": "1"},
     "unsupported with AURORA_SECTOR_FILL=1"),
    ({"AURORA_WEAK_MEM": "1", "AURORA_USE_MMU": "1"},
     "AURORA_WEAK_MEM is a separate opt-in build profile"),
    ({"AURORA_SHARED_L0I": "1", "AURORA_L2_LINE": "128"},
     "AURORA_SHARED_L0I is a separate opt-in build profile"),
    ({"AURORA_MCU_SHARED_MMU": "1", "AURORA_MEMCTL": "1"},
     "AURORA_MCU_SHARED_MMU is a separate opt-in build profile"),
]


def main() -> int:
    env_base = {k: v for k, v in os.environ.items()
                if not k.startswith("AURORA_") or k in ("AURORA_VMEM_KB",)}
    # These cases exercise only the pre-elaboration guard block: every case
    # must exit 2 before any sbt/Verilator work. The shared heavy-build lock
    # wait is elided in a temporary mirror of the exact script text so a busy
    # full-simulator build queue cannot stall a guard-only negative test; no
    # build is ever started for a rejected combination.
    script = os.path.join(ROOT, "scripts", "build_sim.sh")
    text = open(script, encoding="utf-8").read()
    assert "\nflock 9\n" in text
    mirror = text.replace("\nflock 9\n", "\n: # guard-only mirror: no heavy-build lock\n", 1)
    mirror_dir = os.path.join(ROOT, "build")
    os.makedirs(mirror_dir, exist_ok=True)
    mirror_path = os.path.join(mirror_dir,
                               "memclose_negative_guard_mirror.sh")
    with open(mirror_path, "w", encoding="utf-8") as f:
        f.write(mirror)
    failures = 0
    for i, (overrides, needle) in enumerate(CASES, 1):
        env = dict(env_base)
        env.update(overrides)
        env.setdefault("AURORA_VMEM_KB", "28000000")
        proc = subprocess.run(
            ["bash", mirror_path],
            cwd=ROOT, env=env, text=True, capture_output=True, timeout=30)
        out = proc.stdout + proc.stderr
        ok = proc.returncode == 2 and needle in out
        print(f"{'ok  ' if ok else 'FAIL'} neg#{i} rc={proc.returncode} "
              f"env={','.join(f'{k}={v}' for k, v in overrides.items())} "
              f"expect={needle!r}")
        if not ok:
            sys.stderr.write(out[-2000:] + "\n")
            failures += 1
    if failures:
        print(f"FAIL negative matrix: {failures} case(s)")
        return 1
    print(f"PASS negative matrix: {len(CASES)} unsupported combinations "
          "rejected rc=2 with explicit diagnostics")
    return 0


if __name__ == "__main__":
    sys.exit(main())
