#!/usr/bin/env python3
"""G6.7 compute-based geometry staging differential (RefBackend vs RTL).

Runs ``test_geometry_staging`` twice through the ICD:

* ``AURORA_VK_BACKEND=ref`` -- host AISA interpreter + software rasterizer;
* ``AURORA_VK_BACKEND=sim`` -- the Verilator RTL model.  The compute shader
  ``geometry_stage.comp`` expands a 4-point control quad into 64 staged
  vertices and 96 UINT32 indices in device buffers; a buffer memory barrier
  orders compute writes before vertex-input/index reads; ``vkCmdDrawIndexed``
  consumes those device buffers and renders a 32x32 image.

The test executable checks the feature gate, the staged vertex/index bytes
against the CPU expansion, the image, and staged-vs-direct byte equality.
This driver additionally requires the RTL run to execute the compute kernel
and the draw on the SimBackend, requires the RefBackend and RTL dumps
(image + staged vertex + index bytes) to be byte-identical, and records the
measured dispatch/barrier/draw cycles and bytes.

Usage: run_geometry_staging_rtl.py <test_exe> <icd.json> <outdir> [repo_root]
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

TIMEOUT = 3600
DUMP_BYTES = 32 * 32 * 4 + 64 * 32 + 96 * 4  # image + vertices + indices


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def run_test(test: str, icd: str, backend: str, out: str, log_path: str):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_GEOM_OUT": out,
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    try:
        os.unlink(out)
    except FileNotFoundError:
        pass
    if backend == "sim":
        env.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    with open(log_path, "w") as log:
        proc = subprocess.run([test], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read()


def segment(text: str, begin: str, end: str) -> str:
    at = text.find(begin)
    if at < 0:
        return ""
    stop = text.find(end, at + len(begin))
    if stop < 0:
        return text[at:]
    return text[at:stop]


def parse_draw_cycles(seg: str):
    pattern = re.compile(
        r"aurora-gfx-rtl: draw .*?vs=(\d+) raster=(\d+) fs=(\d+) "
        r"fs_invocations=(\d+) rop=(\d+) cycles")
    matches = pattern.findall(seg)
    if not matches:
        return None
    fields = ("vs_cycles", "raster_cycles", "fs_cycles", "fs_invocations",
              "rop_cycles")
    out = {name: 0 for name in fields}
    draws = 0
    for m in matches:
        draws += 1
        for name, value in zip(fields, m):
            out[name] += int(value)
    out["draws"] = draws
    out["draw_cycles"] = (out["vs_cycles"] + out["raster_cycles"] +
                          out["fs_cycles"] + out["rop_cycles"])
    return out


def main() -> int:
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    test, icd, outdir = sys.argv[1:4]
    repo = sys.argv[4] if len(sys.argv) == 5 else os.getcwd()
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        for candidate in (
                os.path.join(repo, "build", "obj_dir", "aurora_sim"),
                os.path.join(os.getcwd(), "build", "obj_dir", "aurora_sim")):
            if os.access(candidate, os.X_OK):
                sim = candidate
                break
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)
    os.environ["AURORA_SIM"] = os.path.abspath(sim)

    ref_dump = os.path.join(outdir, "geometry_staging_ref.bin")
    rtl_dump = os.path.join(outdir, "geometry_staging_rtl.bin")
    ref_rc, ref_log = run_test(test, icd, "ref", ref_dump,
                               os.path.join(outdir, "geometry_staging_ref.log"))
    rtl_rc, rtl_log = run_test(test, icd, "sim", rtl_dump,
                               os.path.join(outdir, "geometry_staging_rtl.log"))
    print(f"info: ref exit {ref_rc}, rtl exit {rtl_rc}, sim={sim}")

    failures = []
    if ref_rc != 0:
        failures.append("the RefBackend run failed")
    if rtl_rc != 0:
        failures.append("the RTL run failed")
    if "test_geometry_staging: PASS (G6.7 compute staging on RefBackend)" not in ref_log:
        failures.append("RefBackend run did not report PASS")
    if "test_geometry_staging: PASS (G6.7 compute staging on RTL SimBackend)" not in rtl_log:
        failures.append("RTL run did not report PASS")
    if "Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("RTL run did not use the SimBackend")
    if rtl_log.count("aurora-gfx-rtl: draw") != 2:
        failures.append("RTL run did not execute both staged and direct draws")
    if rtl_log.count("aurora-rtl: raster") != 2:
        failures.append("RTL run did not rasterize both draws")
    if rtl_log.count("aurora-rtl: shade") != 2:
        failures.append("RTL run did not shade both draws")
    if rtl_log.count("aurora-rtl: rop") < 2:
        failures.append("RTL run did not ROP both draws")

    for label, log in (("ref", ref_log), ("rtl", rtl_log)):
        if "pixel-bytes=4096 diffs=0" not in log:
            failures.append(f"{label}: staged image did not match direct draw")

    ref_bytes = open(ref_dump, "rb").read() if os.path.exists(ref_dump) else b""
    rtl_bytes = open(rtl_dump, "rb").read() if os.path.exists(rtl_dump) else b""
    if len(ref_bytes) != DUMP_BYTES or len(rtl_bytes) != DUMP_BYTES:
        failures.append(
            f"dump size {len(ref_bytes)}/{len(rtl_bytes)} != {DUMP_BYTES}")
    else:
        diff = sum(1 for a, b in zip(ref_bytes, rtl_bytes) if a != b)
        print(f"info: dump {len(ref_bytes)} bytes (image+vertices+indices), "
              f"{diff} RefBackend-vs-RTL byte differences")
        if diff:
            first = next(i for i, (a, b) in enumerate(zip(ref_bytes, rtl_bytes))
                         if a != b)
            failures.append(
                f"{diff} RefBackend-vs-RTL byte differences, first at {first}")

    # ---- measured RTL cycles/bytes ----------------------------------------
    staged_seg = segment(rtl_log, "test_geometry_staging: staged-begin",
                         "test_geometry_staging: staged-end")
    direct_seg = segment(rtl_log, "test_geometry_staging: direct-begin",
                         "test_geometry_staging: direct-end")
    kernel_re = re.compile(
        r"aurora-sim: kernel '[^']*': (\d+) workgroup\(s\) x (\d+) "
        r"thread\(s\), cycles=(\d+), image=(\d+) bytes")
    staged_kernels = kernel_re.findall(staged_seg)
    direct_kernels = kernel_re.findall(direct_seg)
    # The staged segment starts with the 1x16 compute dispatch, followed by
    # the vertex-shader launch (unnamed kernel) inside the render pass.
    km = staged_kernels[0] if staged_kernels else None
    if not km or int(km[0]) != 1 or int(km[1]) != 16:
        failures.append("staged segment does not start with the 1x16 compute "
                        "dispatch on the RTL")
        km = None
    staged_vs_cycles = sum(int(k[2]) for k in staged_kernels[1:])
    direct_vs_cycles = sum(int(k[2]) for k in direct_kernels)
    staged_vs_image = int(staged_kernels[1][3]) if len(staged_kernels) > 1 else 0
    direct_vs_image = int(direct_kernels[0][3]) if direct_kernels else 0
    staged_draw = parse_draw_cycles(staged_seg)
    direct_draw = parse_draw_cycles(direct_seg)
    metrics = {}
    if km:
        metrics["dispatch_workgroups"] = int(km[0])
        metrics["dispatch_threads"] = int(km[1])
        metrics["dispatch_cycles"] = int(km[2])
        metrics["dispatch_image_bytes"] = int(km[3])
    if not staged_draw:
        failures.append("staged segment has no RTL draw record")
    if not direct_draw:
        failures.append("direct segment has no RTL draw record")
    bm = re.search(
        r"control_read=(\d+) vertex_write=(\d+) index_write=(\d+) "
        r"barrier_device=(\d+) draw_read=(\d+) direct_draw_read=(\d+) "
        r"staged-stage-total=(\d+)", rtl_log)
    if not bm:
        failures.append("test output did not report the staged byte counts")
    if km and staged_draw and direct_draw and bm:
        staged_draw_total = (
            staged_vs_cycles + staged_draw["vs_cycles"] +
            staged_draw["raster_cycles"] + staged_draw["fs_cycles"] +
            staged_draw["rop_cycles"])
        direct_draw_total = (
            direct_vs_cycles + direct_draw["vs_cycles"] +
            direct_draw["raster_cycles"] + direct_draw["fs_cycles"] +
            direct_draw["rop_cycles"])
        metrics.update({
            "barrier_cycles": 0,  # host seq_cst fence, no RTL launch
            "barrier_device_bytes": int(bm.group(4)),
            "control_read_bytes": int(bm.group(1)),
            "vertex_write_bytes": int(bm.group(2)),
            "index_write_bytes": int(bm.group(3)),
            "draw_read_bytes": int(bm.group(5)),
            "direct_draw_read_bytes": int(bm.group(6)),
            "staged_stage_bytes": int(bm.group(7)),
            "staged_draw_cycles": staged_draw_total,
            "staged_draw_vs_cycles": staged_vs_cycles + staged_draw["vs_cycles"],
            "staged_draw_raster_cycles": staged_draw["raster_cycles"],
            "staged_draw_fs_cycles": staged_draw["fs_cycles"],
            "staged_draw_rop_cycles": staged_draw["rop_cycles"],
            "staged_draw_fs_invocations": staged_draw["fs_invocations"],
            "staged_draw_image_bytes": staged_vs_image,
            "direct_draw_cycles": direct_draw_total,
            "direct_draw_vs_cycles": direct_vs_cycles + direct_draw["vs_cycles"],
            "direct_draw_raster_cycles": direct_draw["raster_cycles"],
            "direct_draw_fs_cycles": direct_draw["fs_cycles"],
            "direct_draw_rop_cycles": direct_draw["rop_cycles"],
            "direct_draw_image_bytes": direct_vs_image,
        })
        metrics["staged_total_cycles"] = (
            metrics["dispatch_cycles"] + metrics["barrier_cycles"] +
            metrics["staged_draw_cycles"])
        metrics["staging_overhead_cycles"] = (
            metrics["staged_total_cycles"] - metrics["direct_draw_cycles"])
        if metrics["staged_total_cycles"]:
            metrics["staging_overhead_pct"] = round(
                100.0 * metrics["staging_overhead_cycles"] /
                metrics["staged_total_cycles"], 2)
        metrics["staged_device_bytes"] = (
            metrics["staged_stage_bytes"] + metrics["draw_read_bytes"])
        metrics["direct_device_bytes"] = metrics["direct_draw_read_bytes"]
        metrics["simulator_save_bytes_per_launch"] = 256 * 1024 * 1024
        # 1 dispatch + 2 clears + 2 VS launches + 2 raster + 2 shade + 2 ROP.
        launches = len(re.findall(r"aurora-sim: kernel|aurora-rtl: (?:raster|"
                                  r"shade|rop)", rtl_log))
        metrics["rtl_simulator_launches"] = launches
        with open(os.path.join(outdir, "geometry_staging_metrics.json"),
                  "w") as f:
            json.dump(metrics, f, indent=2, sort_keys=True)
        print("info: measured RTL cycles/bytes:")
        print(f"  dispatch: cycles={metrics['dispatch_cycles']} "
              f"image={metrics['dispatch_image_bytes']} bytes "
              f"({metrics['dispatch_workgroups']} wg x "
              f"{metrics['dispatch_threads']} threads)")
        print(f"  barrier:  cycles={metrics['barrier_cycles']} "
              f"device_bytes={metrics['barrier_device_bytes']} "
              f"(host seq_cst fence)")
        print(f"  staged draw: cycles={metrics['staged_draw_cycles']} "
              f"(vs={metrics['staged_draw_vs_cycles']} "
              f"raster={metrics['staged_draw_raster_cycles']} "
              f"fs={metrics['staged_draw_fs_cycles']} "
              f"rop={metrics['staged_draw_rop_cycles']}) "
              f"read_bytes={metrics['draw_read_bytes']} "
              f"image={metrics['staged_draw_image_bytes']} bytes")
        print(f"  staged total: cycles={metrics['staged_total_cycles']} "
              f"device_bytes={metrics['staged_device_bytes']}")
        print(f"  direct draw: cycles={metrics['direct_draw_cycles']} "
              f"read_bytes={metrics['direct_draw_read_bytes']} "
              f"image={metrics['direct_draw_image_bytes']} bytes")
        print(f"  staging overhead: +{metrics['staging_overhead_cycles']} "
              f"cycles ({metrics['staging_overhead_pct']}% of staged total)")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"geometry_staging_rtl: PASS ({DUMP_BYTES} bytes byte-exact, "
          f"staged_total_cycles={metrics.get('staged_total_cycles')}, "
          f"direct_draw_cycles={metrics.get('direct_draw_cycles')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
