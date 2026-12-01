#!/usr/bin/env python3
"""Build and run the standalone Verilator ROP testbench.

The script:
  1. elaborates ``hw/src/main/scala/aurora/ROP.scala`` through
     ``aurora.ROPGen`` into ``hw/build/rop/rtl/ROP.sv``,
  2. compiles ``tests/rop/tb_rop.cpp`` against it with Verilator,
  3. generates a 16 KiB (256-line) memory image plus 8 jobs, drives the ROP,
  4. compares every per-job memory dump, ``passed`` and ``fault`` against the
     independent model in ``tests/test_rop_model.py``.

Run from the repository root::

    python3 tests/rop/run_rop.py [--skip-rtl] [--skip-build] [--random N]
"""

from __future__ import annotations

import argparse
import os
import random
import re
import struct
import subprocess
import sys
from dataclasses import dataclass

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_rop_model import (  # noqa: E402
    BLEND_ADDITIVE,
    BLEND_NONE,
    BLEND_SRC_ALPHA,
    DEPTH_ALWAYS,
    DEPTH_LEQUAL,
    DEPTH_LESS,
    DEPTH_NEVER,
    FAULT_BAD_CONFIG,
    FAULT_NONE,
    FAULT_OUT_OF_RANGE,
    Fragment,
    RopConfig,
    get_pixel_depth,
    rgba,
    run_rop,
    write_fragments,
)

MEM_BYTES = 256 * 64  # 256 cache lines
FRAG_BASE = 0x0000
COLOR_BASE = 0x1000
DEPTH_BASE = 0x2000
BUILD = os.path.join(ROOT, "hw", "build", "rop")
RTL_DIR = os.path.join(BUILD, "rtl")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "rop_sim")
IMAGE = os.path.join(BUILD, "rop_image.bin")
SCENARIO = os.path.join(BUILD, "rop_scenario.txt")
DUMP = os.path.join(BUILD, "rop_dump_{}.bin")


def depth_at(mem: bytearray, x: int, y: int, width: int = 16) -> int:
    word = struct.unpack_from("<I", mem, DEPTH_BASE + 4 * (y * width + x))[0]
    return word & 0xFFFFFF


@dataclass
class Job:
    label: str
    frag_base: int
    fragments: list[Fragment]
    width: int = 16
    height: int = 8
    depth_enable: bool = False
    depth_write: bool = False
    depth_func: int = DEPTH_LESS
    blend_mode: int = BLEND_NONE
    write_mask: int = 0xF
    color_base: int = COLOR_BASE
    depth_base: int = DEPTH_BASE
    frag_count: int = -1  # default: len(fragments)

    def config(self) -> RopConfig:
        count = len(self.fragments) if self.frag_count < 0 else self.frag_count
        return RopConfig(
            frag_base=self.frag_base,
            color_base=self.color_base,
            depth_base=self.depth_base,
            frag_count=count,
            width=self.width,
            height=self.height,
            depth_enable=self.depth_enable,
            depth_write=self.depth_write,
            depth_func=self.depth_func,
            blend_mode=self.blend_mode,
            write_mask=self.write_mask,
        )


def initial_memory() -> bytearray:
    """16 KiB of deterministic pattern data (all 256 lines are live)."""
    rng = random.Random(0xA0B0C0)
    words = [rng.getrandbits(32) for _ in range(MEM_BYTES // 4)]
    mem = bytearray(struct.pack("<{}I".format(len(words)), *words))
    # Make the depth buffer a recognisable 24-bit pattern with varying unused
    # top bytes, which the ROP must preserve on depth writes.
    for i in range((0x400) // 4):
        word = ((0xA0 + (i & 0x0F)) << 24) | ((i * 7919 + 12345) & 0xFFFFFF)
        struct.pack_into("<I", mem, DEPTH_BASE + 4 * i, word)
    return mem


def build_jobs(mem: bytearray) -> list[Job]:
    jobs: list[Job] = []
    base = FRAG_BASE

    # 0: depth disabled, no blend, all four edge pixels of a 16x8 viewport.
    jobs.append(Job(
        label="no-depth edge pixels",
        frag_base=base,
        fragments=[
            Fragment(0, 0, color=rgba(0x10, 0x11, 0x12), vertex_color=rgba(1, 1, 1)),
            Fragment(15, 0, color=rgba(0x20, 0x21, 0x22, 0x80)),
            Fragment(0, 7, color=rgba(0x30, 0x31, 0x32, 0x40)),
            Fragment(15, 7, color=rgba(0x40, 0x41, 0x42, 0xFF)),
        ],
        blend_mode=BLEND_NONE,
        write_mask=0xF,
    ))
    base += 0x100

    # 1: LESS + src-alpha, depth write, three pixels on the same 64-byte line.
    less_frags = []
    for x, y in ((1, 0), (3, 0), (7, 0), (15, 0)):
        dst = depth_at(mem, x, y)
        src_depth = (dst + 1) & 0xFFFFFF if x % 2 == 0 else (dst - 1) & 0xFFFFFF
        less_frags.append(Fragment(x, y, depth=src_depth,
                                   color=rgba(0x80 + x, 0x40, 0x20, 0xC0)))
    jobs.append(Job(
        label="LESS + src-alpha + depth write",
        frag_base=base,
        fragments=less_frags,
        depth_enable=True,
        depth_write=True,
        depth_func=DEPTH_LESS,
        blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF,
    ))
    base += 0x100

    # 2: LEQUAL + additive, no depth write, mask drops alpha. Row 1 is still
    # untouched by job 1, so equal/greater/less can be chosen from the image.
    lequal_frags = []
    for x, delta in ((2, 0), (6, 1), (14, -1)):
        dst = depth_at(mem, x, 1)
        src_depth = (dst + delta) & 0xFFFFFF
        lequal_frags.append(Fragment(x, 1, depth=src_depth,
                                     color=rgba(0x01, 0x02, 0x03, 0x04)))
    jobs.append(Job(
        label="LEQUAL + additive + mask 0x7",
        frag_base=base,
        fragments=lequal_frags,
        depth_enable=True,
        depth_write=False,
        depth_func=DEPTH_LEQUAL,
        blend_mode=BLEND_ADDITIVE,
        write_mask=0x7,
    ))
    base += 0x100

    # 3: ALWAYS + src-alpha on a non-square, non-power-of-two viewport.
    jobs.append(Job(
        label="ALWAYS non-square viewport",
        frag_base=base,
        fragments=[
            Fragment(0, 0, depth=0x010203, color=rgba(0xF0, 0xE0, 0xD0, 0x90)),
            Fragment(9, 6, depth=0x040506, color=rgba(0x0F, 0x1E, 0x2D, 0x30)),
            Fragment(3, 4, depth=0x070809, color=rgba(0xAA, 0xBB, 0xCC, 0x70)),
        ],
        width=10,
        height=7,
        depth_enable=True,
        depth_write=True,
        depth_func=DEPTH_ALWAYS,
        blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF,
    ))
    base += 0x100

    # 4: NEVER: nothing may change.
    jobs.append(Job(
        label="NEVER discards",
        frag_base=base,
        fragments=[
            Fragment(4, 2, depth=0, color=rgba(1, 2, 3, 4)),
            Fragment(5, 2, depth=0xFFFFFF, color=rgba(5, 6, 7, 8)),
        ],
        depth_enable=True,
        depth_write=True,
        depth_func=DEPTH_NEVER,
        blend_mode=BLEND_SRC_ALPHA,
        write_mask=0xF,
    ))
    base += 0x100

    # 5: out-of-range fragment aborts after the earlier fragment is applied.
    jobs.append(Job(
        label="out-of-range fragment",
        frag_base=base,
        fragments=[
            Fragment(1, 2, color=rgba(0xDE, 0xAD, 0xBE, 0xEF)),
            Fragment(16, 2, color=rgba(0x11, 0x22, 0x33, 0x44)),
            Fragment(3, 2, color=rgba(0x55, 0x66, 0x77, 0x88)),
        ],
        blend_mode=BLEND_NONE,
        write_mask=0xF,
    ))
    base += 0x100

    # 6: zero fragments completes cleanly.
    jobs.append(Job(
        label="zero fragments",
        frag_base=base,
        fragments=[],
        frag_count=0,
        depth_enable=True,
        depth_write=True,
    ))
    base += 0x100

    # 7: bad config (zero width) faults without touching memory.
    jobs.append(Job(
        label="bad config",
        frag_base=base,
        fragments=[Fragment(0, 0, color=rgba(1, 2, 3, 4))],
        width=0,
        height=8,
        depth_enable=True,
        depth_write=True,
    ))
    base += 0x100

    # 8: a fragment buffer that is not 64-byte aligned is bad config.
    jobs.append(Job(
        label="misaligned fragBase",
        frag_base=base + 1,
        fragments=[Fragment(0, 0, color=rgba(0xCA, 0xFE, 0xBA, 0xBE))],
        depth_enable=True,
        depth_write=True,
    ))
    base += 0x100

    # 9: pixel buffers that are 4-byte but not 64-byte aligned, to exercise the
    # line-offset/word-index path while preserving neighbouring pixels.
    jobs.append(Job(
        label="line-offset color/depth bases",
        frag_base=base,
        fragments=[
            Fragment(2, 3, depth=0x222222, color=rgba(0x77, 0x66, 0x55, 0x44)),
            Fragment(5, 6, depth=0x333333, color=rgba(0x11, 0x22, 0x33, 0x88)),
        ],
        depth_enable=True,
        depth_write=True,
        depth_func=DEPTH_ALWAYS,
        blend_mode=BLEND_NONE,
        write_mask=0xF,
        color_base=COLOR_BASE + 4,
        depth_base=DEPTH_BASE + 8,
    ))

    return jobs


def elaborate() -> None:
    print("[rop] elaborating ROP.sv")
    subprocess.check_call(
        [os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
         "runMain aurora.ROPGen build/rop/rtl"],
        cwd=ROOT,
    )


def build_sim() -> None:
    print("[rop] building Verilator model")
    cmd = (
        "source scripts/env.sh && exec verilator --cc --exe --build -O1 -j 8 "
        "--top-module ROP -Mdir hw/build/rop/obj_dir -o rop_sim "
        "-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE "
        "-Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN "
        "hw/build/rop/rtl/ROP.sv tests/rop/tb_rop.cpp"
    )
    subprocess.check_call(["bash", "-c", cmd], cwd=ROOT)


def run() -> int:
    if not (os.path.exists(SIM) and os.path.exists(os.path.join(RTL_DIR, "ROP.sv"))):
        print("[rop] simulator missing, building")
        elaborate()
        build_sim()

    mem = initial_memory()
    jobs = build_jobs(mem)
    for job in jobs:
        write_fragments(mem, job.frag_base, job.fragments)
    open(IMAGE, "wb").write(mem)

    lines = [f"image {IMAGE}"]
    for i, job in enumerate(jobs):
        cfg = job.config()
        lines.append(
            "job {frag_base} {color_base} {depth_base} {frag_count} {width} {height} "
            "{depth_enable} {depth_write} {depth_func} {blend_mode} {write_mask}".format(
                frag_base=cfg.frag_base,
                color_base=cfg.color_base,
                depth_base=cfg.depth_base,
                frag_count=cfg.frag_count,
                width=cfg.width,
                height=cfg.height,
                depth_enable=int(cfg.depth_enable),
                depth_write=int(cfg.depth_write),
                depth_func=cfg.depth_func,
                blend_mode=cfg.blend_mode,
                write_mask=cfg.write_mask,
            )
        )
        lines.append(f"dump {DUMP.format(i)}")
    open(SCENARIO, "w").write("\n".join(lines) + "\n")

    print("[rop] running", SIM)
    proc = subprocess.run([SIM, "--scenario", SCENARIO], cwd=ROOT,
                          capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        print(f"[rop] simulator exited {proc.returncode}")
        return 1

    reported = {}
    for line in proc.stdout.splitlines():
        m = re.match(r"job (\d+) passed=(\d+) fault=(\d+) cycles=(\d+)", line)
        if m:
            reported[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))

    expected = bytearray(mem)
    failures = 0
    for i, job in enumerate(jobs):
        cfg = job.config()
        result = run_rop(expected, cfg)
        if i not in reported:
            print(f"[rop] job {i} ({job.label}): no result from simulator")
            failures += 1
            continue
        passed, fault = reported[i]
        ok = (passed, fault) == (result.passed, result.fault)
        actual_mem = open(DUMP.format(i), "rb").read() if os.path.exists(DUMP.format(i)) else b""
        mem_ok = actual_mem == bytes(expected)
        detail = ""
        if not ok:
            detail += f" passed/fault got {passed}/{fault} want {result.passed}/{result.fault}"
        if not mem_ok:
            if len(actual_mem) != len(expected):
                detail += f" dump size {len(actual_mem)} != {len(expected)}"
            else:
                for off, (a, e) in enumerate(zip(actual_mem, expected)):
                    if a != e:
                        detail += (f" first diff @0x{off:04x}: got 0x{a:02x}"
                                   f" want 0x{e:02x}")
                        break
        status = "PASS" if ok and mem_ok else "FAIL"
        print(f"[rop] job {i} ({job.label}): {status}{detail}")
        if not (ok and mem_ok):
            failures += 1

    print(f"[rop] {len(jobs) - failures}/{len(jobs)} jobs matched the reference model")
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Randomised differential check: one fresh image + job per simulator run.
# ---------------------------------------------------------------------------
def random_differential(trials: int, seed: int = 0x5EED) -> int:
    rng = random.Random(seed)
    image = os.path.join(BUILD, "rop_rand_image.bin")
    dump = os.path.join(BUILD, "rop_rand_dump.bin")
    scenario = os.path.join(BUILD, "rop_rand_scenario.txt")
    failures = 0
    for trial in range(trials):
        mem = bytearray(rng.getrandbits(8) for _ in range(MEM_BYTES))
        width = rng.randint(1, 32)
        height = rng.randint(1, 16)
        if width * height > 240:
            height = max(1, 240 // width)
        frags = []
        for _ in range(rng.randint(0, 6)):
            if rng.random() < 0.1:
                x = width + rng.randint(0, 4)
                y = height + rng.randint(0, 4)
            else:
                x = rng.randrange(width)
                y = rng.randrange(height)
            frags.append(Fragment(x, y, rng.getrandbits(24), rng.getrandbits(32),
                                  rng.getrandbits(32), rng.getrandbits(32),
                                  rng.getrandbits(32)))
        write_fragments(mem, FRAG_BASE, frags)
        cfg = RopConfig(
            frag_base=FRAG_BASE, color_base=COLOR_BASE, depth_base=DEPTH_BASE,
            frag_count=len(frags), width=width, height=height,
            depth_enable=rng.random() < 0.7, depth_write=rng.random() < 0.6,
            depth_func=rng.randrange(4), blend_mode=rng.randrange(4),
            write_mask=rng.randrange(16),
        )
        open(image, "wb").write(mem)
        open(scenario, "w").write(
            f"image {image}\n"
            f"job {cfg.frag_base} {cfg.color_base} {cfg.depth_base} {cfg.frag_count} "
            f"{cfg.width} {cfg.height} {int(cfg.depth_enable)} {int(cfg.depth_write)} "
            f"{cfg.depth_func} {cfg.blend_mode} {cfg.write_mask}\n"
            f"dump {dump}\n"
        )
        proc = subprocess.run([SIM, "--scenario", scenario], cwd=ROOT,
                              capture_output=True, text=True)
        reported = re.search(r"job 0 passed=(\d+) fault=(\d+)", proc.stdout)
        if proc.returncode != 0 or reported is None:
            print(f"[rop] random trial {trial}: simulator failed ({proc.returncode})")
            failures += 1
            continue
        passed, fault = int(reported.group(1)), int(reported.group(2))
        expected = run_rop(mem, cfg)
        actual = open(dump, "rb").read()
        detail = ""
        if (passed, fault) != (expected.passed, expected.fault):
            detail = f" passed/fault got {passed}/{fault} want {expected.passed}/{expected.fault}"
        if actual != bytes(mem):
            for off, (a, e) in enumerate(zip(actual, mem)):
                if a != e:
                    detail += f" first diff @0x{off:04x}: got 0x{a:02x} want 0x{e:02x}"
                    break
        if detail:
            print(f"[rop] random trial {trial} (w={width} h={height} de={cfg.depth_enable} "
                  f"df={cfg.depth_func} bm={cfg.blend_mode} wm={cfg.write_mask} "
                  f"n={cfg.frag_count}): FAIL{detail}")
            failures += 1
    print(f"[rop] random differential: {trials - failures}/{trials} jobs matched")
    return 0 if failures == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-rtl", action="store_true", help="reuse hw/build/rop/rtl/ROP.sv")
    ap.add_argument("--skip-build", action="store_true", help="reuse the Verilator binary")
    ap.add_argument("--random", type=int, default=0,
                    help="extra randomised differential jobs (seeded)")
    ap.add_argument("--seed", type=int, default=0x5EED)
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)
    if not args.skip_rtl:
        elaborate()
    if not args.skip_build:
        build_sim()
    rc = run()
    if rc == 0 and args.random:
        rc = random_differential(args.random, args.seed)
    return rc


if __name__ == "__main__":
    sys.exit(main())
