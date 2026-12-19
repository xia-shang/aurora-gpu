#!/usr/bin/env python3
"""Directed host-MMIO check for G4.2f L2 policy/scrub validation.

Drives the validated L2_POLICY_CTL / L2_SCRUB_CTL registers of the full
AuroraTop through ``aurora_sim --script`` and checks reset defaults, accepted
encodings (0/1/2), loud rejection of value 3 and reserved bits (sticky fault,
fault count, last raw value, previous setting kept), the W1P clear path and
the scrub enable/inject/fault/clear fields. The cache data-path behavior is
covered by ``tests/l2/run.sh --policy --scrub --scrub-random``.

Exits 77 (CTest SKIP) with --skip-if-missing when aurora_sim is absent.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(ROOT, "tests", "l2", "policy_host.script")
RG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP simulator not found: {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim}")

    with tempfile.NamedTemporaryFile(prefix="l2p_img_", dir="/tmp/opencode", delete=False) as tf:
        img = tf.name
    try:
        proc = subprocess.run(
            [args.sim, "--image", img, "--script", SCRIPT,
             "--max-cycles", "20000"],
            capture_output=True, text=True)
    finally:
        try:
            os.unlink(img)
        except OSError:
            pass
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL l2 policy script exited {proc.returncode}")
    vals = [int(v, 16) for _, v in RG_RE.findall(out)]
    expected = [
        0, 0, 1, 1,                    # defaults: policy=0, scrub ctl=1 (enable)
        1, 1,                          # policy=1 accepted
        1, 5, 1, 3,                    # policy=3 rejected: fault bit2+policy1, faults=1, last=3
        5, 2, 0xfffffff8,              # reserved bits rejected: faults=2
        2, 6,                          # policy=2 accepted; sticky fault+policy2
        0, 0,                          # clear fault + policy 0
        0, 0,                          # scrub disabled: ctl=0, status=0
        0, 4, 1,                       # reserved scrub ctl rejected: ctl stays 0, status fault, faults=1
        1, 1,                          # enable+clear: ctl bit0=1 (bit1 W1P reads 0), status=1
        5, 1,                          # inject armed: ctl=5, status enable=1
        1, 1,                          # enabled no inject, fault cleared
    ]
    labels = [
        "policy reset", "policy status reset", "scrub ctl reset", "scrub status reset",
        "accept policy 1", "status policy 1",
        "reject policy 3 ctl", "reject policy 3 status", "reject policy 3 faults",
        "reject policy 3 last",
        "reject reserved status", "reject reserved faults", "reject reserved last",
        "accept policy 2", "status policy 2 sticky fault",
        "clear fault policy 0", "status cleared",
        "disable scrub ctl", "disable scrub status",
        "reject scrub ctl reserved ctl", "reject scrub ctl reserved status",
        "reject scrub ctl reserved faults",
        "enable+clear scrub ctl", "enable+clear scrub status",
        "arm scrub fault ctl", "arm scrub fault status",
        "restore scrub ctl", "restore scrub status",
    ]
    if len(vals) != len(expected):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL expected {len(expected)} RG values, got {len(vals)}: {vals}")
    for lab, got, want in zip(labels, vals, expected):
        if got != want:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {lab}: got 0x{got:x}, want 0x{want:x}")
    print(f"PASS l2 policy/scrub MMIO: {len(vals)} checks, "
          f"policy/scrub rejection and clear evidence verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
