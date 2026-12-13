#!/usr/bin/env python3
"""Vulkan/ICD early-Z test (G6.3): image identical, FS work drops.

Runs ``test_graphics`` in earlyz mode once on the host RefBackend and once on
the RTL SimBackend. The mode draws a small near triangle and then a large far
triangle into the same colour+depth attachment with depth test LESS. On the
RTL the second draw's occluded fragments are rejected by a depth-test-only ROP
pass before the fragment shader, so the far fragment stream is compacted and
fewer FS invocations are launched.

Requirements checked here:
  * the RTL colour image is byte-identical to the host reference;
  * the RTL log reports an early-Z pass with ``rejected > 0``;
  * that draw's FS invocations are strictly fewer than the fragments tested.

Usage: run_earlyz_rtl.py <test_graphics> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

SIZE = 64
TIMEOUT = 1800

DRAW_RE = re.compile(
    r"aurora-gfx-rtl: draw .*?fs_invocations=(\d+) .*?"
    r"early_z=(\w+) tested=(\d+) rejected=(\d+) shaded=(\d+) ez_cycles=(\d+)")


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run(test: str, icd: str, backend: str, outdir: str) -> tuple[int, str, str]:
    image = os.path.join(outdir, f"earlyz_{backend}.bin")
    log_path = os.path.join(outdir, f"earlyz_{backend}.log")
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_EARLYZ": "1",
        "AURORA_VK_EARLYZ_OUT": image,
        "VK_ICD_FILENAMES": icd,
    })
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read(), image


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)

    failures = []
    ref_rc, ref_log, ref_img = run(test, icd, "ref", outdir)
    rtl_rc, rtl_log, rtl_img = run(test, icd, "sim", outdir)
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}")
    if ref_rc != 0 or rtl_rc != 0:
        failures.append("a backend failed the early-Z pixel test")
    if "test_graphics earlyz: PASS" not in rtl_log:
        failures.append("RTL run did not report earlyz PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if "aurora-gfx-rtl: draw" not in rtl_log:
        failures.append("RTL run did not draw through the GPU")
    if "aurora-rtl: raster" not in rtl_log:
        failures.append("RTL run did not execute the RTL rasterizer")

    ref = open(ref_img, "rb").read() if os.path.exists(ref_img) else b""
    rtl = open(rtl_img, "rb").read() if os.path.exists(rtl_img) else b""
    if len(ref) != SIZE * SIZE * 4 or len(rtl) != len(ref):
        failures.append(f"bad image size {len(ref)}/{len(rtl)}")
    else:
        diff = sum(1 for a, b in zip(ref, rtl) if a != b)
        print(f"info: {diff} byte differences vs the host model")
        if diff:
            failures.append("RTL early-Z image differs from the RefBackend")

    draws = [m.groups() for m in DRAW_RE.finditer(rtl_log)]
    rejected_draws = [d for d in draws if int(d[3]) > 0 and d[1] == "on"]
    if not rejected_draws:
        failures.append("no RTL draw reported early-Z rejections")
    else:
        invocations, _state, tested, rejected, shaded, cycles = rejected_draws[-1]
        invocations, tested = int(invocations), int(tested)
        rejected, shaded, cycles = int(rejected), int(shaded), int(cycles)
        print(f"info: early-Z tested={tested} rejected={rejected} "
              f"shaded={shaded} fs_invocations={invocations} "
              f"ez_cycles={cycles}")
        if rejected <= 0 or shaded + rejected != tested:
            failures.append("early-Z counters are inconsistent")
        if not invocations < tested:
            failures.append(
                f"FS invocations {invocations} did not drop below {tested} "
                "tested fragments")
        if shaded == 0:
            failures.append("early-Z rejected every fragment (unexpected)")

    if failures:
        for f in failures:
            print(f"fail: {f}")
        return 1
    print("earlyz_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
