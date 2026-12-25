#!/usr/bin/env python3
"""Directed RTL test for the hardware PipelineStats counter path.

Drives the real CP -> DrawEngine -> CU launch path with a DISPATCH command
while the PipelineStats register window is armed, then flushes the hardware
pending counters into packed result memory and verifies the slot ordering and
64-bit RMW. Also checks the hardware zero command used by vkCmdBeginQuery.

Exit code 77 (SKIP) when the simulator is absent.

    python3 tests/run_pipeline_stats_rtl.py --sim build/obj_dir/aurora_sim
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler  # noqa: E402

IMAGE_SIZE = 0x40000
CODE = 0x1000
CONST = 0x10000
DESC = 0x2000
RING = 0x3000
OUT_PACK = 0x4000
OUT_ZERO = 0x4100

CP_ENABLE = 0x0180
CP_RING_BASE = 0x0184
CP_RING_SIZE = 0x0188
CP_RING_TAIL = 0x018C
CP_RING_HEAD = 0x0190
CP_FENCE_SEQ_LO = 0x0194
CP_FENCE_SEQ_HI = 0x0198
CP_FENCE_ACK_LO = 0x019C
CP_IRQ_CLEAR = 0x01AC
CP_CLEAR_FAULT = 0x01B8

PS_ADDR = 0x2C00
PS_MASK = 0x2C04
PS_KIND = 0x2C08
PS_CMD = 0x2C0C
PS_ZERO_WORDS = 0x2C10
PS_STATUS = 0x2C14


def put32(img: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<I", img, addr, value & 0xFFFFFFFF)


def put64(img: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<Q", img, addr, value & 0xFFFFFFFFFFFFFFFF)


def put_cmd(img: bytearray, off: int, opcode: int, size: int,
            payload: int) -> None:
    put32(img, RING + off + 0, opcode)
    put32(img, RING + off + 4, (size & 0xFFFF) << 16)
    put64(img, RING + off + 8, payload)


def build_image() -> bytearray:
    img = bytearray(IMAGE_SIZE)
    kernel = assembler.assemble(".text\nEXIT\n")
    for i, word in enumerate(kernel.text_words):
        put64(img, CODE + 8 * i, word)
    # DISPATCH descriptor (cp-abi word layout): code [0], entryPc [3],
    # const [4], gridX/Y/Z [8..10], blockX/Y/Z [11..13], reserved word 15=0.
    # grid 2x1x1, block 4x1x1 => 8 compute invocations.
    put64(img, DESC + 0x00, CODE)
    put32(img, DESC + 0x0C, 0)   # entry PC (word 3)
    put64(img, DESC + 0x10, CONST)
    put32(img, DESC + 0x20, 2)   # gridX (word 8)
    put32(img, DESC + 0x24, 1)   # gridY
    put32(img, DESC + 0x28, 1)   # gridZ
    put32(img, DESC + 0x2C, 4)   # blockX (word 11)
    put32(img, DESC + 0x30, 1)   # blockY
    put32(img, DESC + 0x34, 1)   # blockZ
    # Ring: DISPATCH + FENCE(1).
    put_cmd(img, 0x00, 1, 64, DESC)
    put_cmd(img, 0x10, 5, 0, 1)
    # Packed result: bit0 IA_VERTICES + bit10 COMPUTE_SHADER_INVOCATIONS ->
    # two slots, IA vertices (zero) at slot 0 and compute invocations at slot 1.
    for i in range(4):
        put64(img, OUT_PACK + 8 * i, 0xA5A5A5A500000000 | i)
    put64(img, OUT_PACK + 8, 5)  # pre-existing low value to prove add (not set)
    for i in range(4):
        put32(img, OUT_ZERO + 4 * i, 0xDEADBEEF)
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build", "obj_dir", "aurora_sim")))
    ap.add_argument("--max-cycles", type=int, default=4000000)
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        print(f"SKIP: simulator not available at {args.sim}")
        return 77
    out_dir = os.path.join(ROOT, "build", "pipeline_stats_rtl")
    os.makedirs(out_dir, exist_ok=True)
    image_path = os.path.join(out_dir, "pipeline_stats.img")
    script_path = os.path.join(out_dir, "pipeline_stats.script")
    pack_dump = os.path.join(out_dir, "pack.bin")
    zero_dump = os.path.join(out_dir, "zero.bin")
    with open(image_path, "wb") as f:
        f.write(build_image())

    mask = (1 << 10) | (1 << 0)
    w = lambda a, v: f"W 0x{a:x} 0x{v:x}"
    lines = [
        w(CP_CLEAR_FAULT, 1),
        w(CP_IRQ_CLEAR, 7),
        w(CP_ENABLE, 0),
        w(PS_ADDR, OUT_PACK),
        w(PS_MASK, mask),
        w(PS_CMD, 4),  # clear pending/status
        w(CP_RING_BASE, RING),
        w(CP_RING_SIZE, 64),
        w(CP_FENCE_SEQ_LO, 1),
        w(CP_FENCE_SEQ_HI, 0),
        w(CP_ENABLE, 1),
        w(CP_RING_TAIL, 32),
        f"Y 0x{CP_RING_HEAD:x} 0xFFFFFFFF 32 {args.max_cycles}",
        f"Y 0x{CP_FENCE_ACK_LO:x} 0xFFFFFFFF 1 {args.max_cycles}",
        w(PS_CMD, 1),  # add hardware pending counters to result memory
        f"X 0x{PS_STATUS:x} 6 2 {args.max_cycles}",
        w(PS_MASK, 0),
        # Zero-mode command: zero two u64 words (16 bytes).
        w(PS_ADDR, OUT_ZERO),
        w(PS_ZERO_WORDS, 2),
        w(PS_CMD, 2),
        f"X 0x{PS_STATUS:x} 6 2 {args.max_cycles}",
        # Flush dirty L2 lines to the backing store so the direct D dump sees
        # the hardware result-memory writes.
        "W 0x1300 3",
        "C 5",
        f"X 0x1304 2 0 {args.max_cycles}",
        f"D 0x{OUT_PACK:x} 0x20 {pack_dump}",
        f"D 0x{OUT_ZERO:x} 0x10 {zero_dump}",
        "E",
    ]
    with open(script_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    proc = subprocess.run(
        [args.sim, "--image", image_path, "--script", script_path,
         "--max-cycles", str(args.max_cycles), "--quiet"],
        cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")

    pack = open(pack_dump, "rb").read()
    zero = open(zero_dump, "rb").read()
    vals = struct.unpack("<4Q", pack)
    if vals[0] != (0xA5A5A5A500000000 | 0):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL packed slot0 changed spuriously: {vals[0]:#x}")
    if vals[1] != 5 + 8:
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL CP CU compute counter slot1 = {vals[1]} (want 13)")
    if vals[2] != (0xA5A5A5A500000000 | 2):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL packed slot2 changed spuriously: {vals[2]:#x}")
    if zero != b"\x00" * 16:
        sys.stderr.write(out)
        raise SystemExit("FAIL hardware zero command left non-zero bytes")
    print("run_pipeline_stats_rtl: PASS (CP CU dispatch counter add + zero)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
