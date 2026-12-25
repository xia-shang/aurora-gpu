#!/usr/bin/env python3
"""RefBackend vs RTL differential for graphics-stage storage and early tests."""
from __future__ import annotations

import os
import subprocess
import sys

TIMEOUT = 7200


def skip(msg: str):
    print(f"skip: {msg}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str):
    dump = os.path.join(outdir, f"gfx_storage_{backend}.bin")
    log_path = os.path.join(outdir, f"gfx_storage_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_GFX_STORAGE_DUMP": dump,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "1200000")
    try:
        os.unlink(dump)
    except FileNotFoundError:
        pass
    with open(log_path, "w") as log:
        p = subprocess.run([test], env=env, stdout=log,
                           stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return p.returncode, open(log_path).read(), dump


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not executable")
    os.makedirs(outdir, exist_ok=True)
    ref_rc, ref_log, ref_dump = run(test, icd, "ref", outdir)
    rtl_rc, rtl_log, rtl_dump = run(test, icd, "sim", outdir)
    failures = []
    if ref_rc != 0 or "test_graphics_storage: PASS" not in ref_log:
        failures.append("RefBackend run failed")
    if rtl_rc != 0 or "test_graphics_storage: PASS" not in rtl_log:
        failures.append("RTL run failed")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not execute a graphics draw")
    a = open(ref_dump, "rb").read() if os.path.exists(ref_dump) else b""
    b = open(rtl_dump, "rb").read() if os.path.exists(rtl_dump) else b""
    if not a or len(a) != len(b):
        failures.append(f"dump size mismatch {len(a)} vs {len(b)}")
    elif a != b:
        # The RTL rasterizer emits 24-bit fixed-point depth with at most one
        # storage LSB difference from the host interpolation, matching the
        # other RTL differentials' 1-LSB depth tolerance.  All storage buffers,
        # atomics, image stores, colour pixels, query counts and stencil bytes
        # remain byte-exact.
        depth_segments = [(868, 84), (1040, 84), (1212, 84), (1392, 84)]
        covered = set()
        for off, n in depth_segments:
            covered.update(range(off, off + n))
        bad = 0
        for i in range(len(a)):
            if i not in covered and a[i] != b[i]:
                bad += 1
        for off, n in depth_segments:
            for i in range(off, off + n, 4):
                wa = int.from_bytes(a[i:i + 4], "little")
                wb = int.from_bytes(b[i:i + 4], "little")
                if (wa >> 24) != (wb >> 24):
                    bad += 1
                elif abs((wa & 0xFFFFFF) - (wb & 0xFFFFFF)) > 1:
                    bad += 1
        if bad:
            failures.append(f"{bad} dump differences vs RefBackend")
        else:
            print(f"graphics_storage_rtl: {len(a)} dump bytes exact "
                  "(D24 depth within 1 LSB)")
    else:
        print(f"graphics_storage_rtl: {len(a)} dump bytes byte-identical")
    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print("graphics_storage_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
