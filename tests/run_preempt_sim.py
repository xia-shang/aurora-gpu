#!/usr/bin/env python3
"""G7.7 mid-grid preemption/context-restore RTL system test.

The test assembles ``tests/programs/preempt_grid.s`` (two independent compute
grids at entry offsets 0 and 0x200), then runs the Verilator top twice:

* ``uninterrupted``: grid A runs to completion, then grid B;
* ``preempt``: A is preempted at a workgroup boundary after three launched
  workgroups, B runs to completion while A is paused, A resumes at its saved
  next-workgroup cursor, and both finish.

It requires the complete output region (A at 0x2000, B at 0x2400) to be
byte-identical between the two runs and to match the AISA reference emulator.
It also reads the G7.7 evidence registers (saved next-WG cursor, preempt
status, drain cycles) and bounds the drain.

Usage (from the repository root, after scripts/build_sim.sh)::

    python3 tests/run_preempt_sim.py
    python3 tests/run_preempt_sim.py --sim build/obj_dir/aurora_sim
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler, emu  # noqa: E402

OUT_A = 0x2000
OUT_B = 0x2400
OUT_A_SIZE = 8 * 32 * 4
OUT_B_SIZE = 6 * 32 * 4
DUMP_ADDR = OUT_A
DUMP_SIZE = OUT_B + OUT_B_SIZE - OUT_A

# Host-visible CP registers used by the script (Host.scala).
CP_CTX_SEL = 0x1350
CP_CTX_ENABLE = 0x1354
CP_CTX_BASE_LO = 0x1358
CP_CTX_BASE_HI = 0x135C
CP_CTX_SIZE = 0x1360
CP_CTX_TAIL = 0x1364
CP_CTX_HEAD = 0x1368
CP_CTX_FENCE_SEQ_LO = 0x136C
CP_CTX_FENCE_ACK_LO = 0x1374
CP_CTX_IRQ_MASK = 0x1380
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_WG_PROGRESS = 0x14F8
CP_CTX_SAVED_WG = 0x14FC
CP_CTX_PREEMPT_STATUS = 0x1500
CP_CTX_PREEMPT_CYCLES = 0x1504
CP_CTX_RESUME = 0x1508

RING_A = 0x6000
RING_B = 0x6100
DESC_A = 0x5000
DESC_B = 0x5100

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value:x}")

    def wait_eq(self, addr: int, mask: int, value: int,
                max_cycles: int = 500000) -> None:
        self.lines.append(
            f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr: int, mask: int, value: int,
                max_cycles: int = 500000) -> None:
        self.lines.append(
            f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, addr: int) -> None:
        self.lines.append(f"RG 0x{addr:x}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def put_dispatch_desc(sc: Script, base: int, grid: int, block: int,
                      entry: int) -> None:
    words = {
        0x00: 0,       # code address (low): the image has code at offset 0
        0x04: 0,
        0x08: 0,
        0x0C: entry,   # entry PC offset within the code image
        0x10: 0,
        0x14: 0,
        0x18: 0,
        0x1C: 0,
        0x20: grid,
        0x24: 1,
        0x28: 1,
        0x2C: block,
        0x30: 1,
        0x34: 1,
    }
    for off, val in words.items():
        sc.s(base + off, val)


def put_ring(sc: Script, base: int, desc: int, fence: int) -> None:
    # DISPATCH: opcode 1, size 64 bytes, payload = descriptor address.
    sc.s(base + 0x00, 1)
    sc.s(base + 0x04, 64 << 16)
    sc.s(base + 0x08, desc)
    sc.s(base + 0x0C, 0)
    # FENCE: opcode 5, size 0, payload = fence sequence.
    sc.s(base + 0x10, 5)
    sc.s(base + 0x14, 0)
    sc.s(base + 0x18, fence)
    sc.s(base + 0x1C, 0)


def config_ctx(sc: Script, ctx: int, ring: int, fence: int,
               priority: int) -> None:
    sc.w(CP_CTX_SEL, ctx)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_BASE_LO, ring)
    sc.w(CP_CTX_BASE_HI, 0)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_FENCE_SEQ_LO, fence)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, priority)
    sc.w(CP_CTX_PREEMPT, 0)


def build_script(preempt: bool) -> str:
    sc = Script()
    put_dispatch_desc(sc, DESC_A, 8, 32, 0)
    put_dispatch_desc(sc, DESC_B, 6, 32, 0x200)
    put_ring(sc, RING_A, DESC_A, 0xA1)
    put_ring(sc, RING_B, DESC_B, 0xB1)

    if not preempt:
        # Uninterrupted reference: A then B, each to its visible fence.
        config_ctx(sc, 0, RING_A, 0xA1, 3)
        sc.w(CP_CTX_ENABLE, 1)
        sc.w(CP_CTX_TAIL, 0x20)
        sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 1000000)
        sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1, 1000000)

        config_ctx(sc, 1, RING_B, 0xB1, 0)
        sc.w(CP_CTX_ENABLE, 1)
        sc.w(CP_CTX_TAIL, 0x20)
        sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 1000000)
        sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xB1, 1000000)
        sc.lines.append("E")
        return sc.text()

    # Mid-grid preempt: A runs three workgroups, pauses, B drains, A resumes.
    config_ctx(sc, 0, RING_A, 0xA1, 3)
    sc.w(CP_CTX_ENABLE, 1)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 3, 1000000)
    sc.w(CP_CTX_PREEMPT, 1)
    sc.wait_eq(CP_CTX_PREEMPT_STATUS, 0x1, 0x1, 1000000)
    sc.read(CP_CTX_WG_PROGRESS)
    sc.read(CP_CTX_SAVED_WG)
    sc.read(CP_CTX_PREEMPT_STATUS)
    sc.read(CP_CTX_PREEMPT_CYCLES)

    # B runs while A is held.
    config_ctx(sc, 1, RING_B, 0xB1, 0)
    sc.w(CP_CTX_ENABLE, 1)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xB1, 1000000)
    sc.read(CP_CTX_HEAD)

    # Explicit resume command, then A drains.
    sc.w(CP_CTX_SEL, 0)
    sc.w(CP_CTX_RESUME, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1, 1000000)
    sc.read(CP_CTX_HEAD)
    sc.read(CP_CTX_FENCE_ACK_LO)
    sc.read(CP_CTX_PREEMPT_STATUS)
    sc.lines.append("E")
    return sc.text()


def run_sim(sim: str, image: str, script_path: str, dump_path: str,
            max_cycles: int) -> tuple[str, dict[int, int]]:
    cmd = [
        sim, "--image", image, "--script", script_path,
        "--max-cycles", str(max_cycles),
        "--dump", dump_path,
        "--dump-addr", hex(DUMP_ADDR), "--dump-size", hex(DUMP_SIZE),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")
    regs = {int(a, 16): int(v, 16) for a, v in REG_RE.findall(out)}
    return out, regs


def u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little")


def golden() -> tuple[bytes, bytes]:
    program = assembler.assemble_file(
        os.path.join(ROOT, "tests/programs/preempt_grid.s"))
    mem_a = bytearray(0x4000)
    ra = emu.run(program, grid=(8, 1, 1), block=(32, 1, 1),
                 memory=mem_a, entry=0)
    if not ra.ok:
        raise SystemExit(f"FAIL emulator A: {ra.fault}")
    mem_b = bytearray(0x4000)
    rb = emu.run(program, grid=(6, 1, 1), block=(32, 1, 1),
                 memory=mem_b, entry=0x200)
    if not rb.ok:
        raise SystemExit(f"FAIL emulator B: {rb.fault}")
    return (bytes(mem_a[OUT_A:OUT_A + OUT_A_SIZE]),
            bytes(mem_b[OUT_B:OUT_B + OUT_B_SIZE]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--max-cycles", type=int, default=2000000)
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")

    build = os.path.join(ROOT, "build", "preempt")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(ROOT, "tests/programs/preempt_grid.s")
    image = os.path.join(build, "preempt_grid.img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", os.path.join(build, "preempt_grid.hex"), "--image", image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))

    gold_a, gold_b = golden()
    dumps = {}
    evidence = {}
    for name, preempt in (("uninterrupted", False), ("preempt", True)):
        script_path = os.path.join(build, name + ".script")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(build_script(preempt))
        dump_path = os.path.join(build, name + ".out")
        out, regs = run_sim(args.sim, image, script_path, dump_path,
                            args.max_cycles)
        dumps[name] = open(dump_path, "rb").read()
        evidence[name] = (out, regs)
        if len(dumps[name]) != DUMP_SIZE:
            raise SystemExit(f"FAIL {name}: dump size {len(dumps[name])}")

    pre, regs = evidence["preempt"]
    saved_wg = regs.get(CP_CTX_SAVED_WG)
    drain = regs.get(CP_CTX_PREEMPT_CYCLES)
    status = regs.get(CP_CTX_PREEMPT_STATUS)
    if saved_wg is None or not (3 <= saved_wg < 8):
        sys.stderr.write(pre)
        raise SystemExit(f"FAIL preempt saved WG cursor {saved_wg!r} "
                         "is not in [3, 8)")
    if drain is None or drain > 200:
        sys.stderr.write(pre)
        raise SystemExit(f"FAIL preempt drain {drain!r} cycles is not bounded")
    if status is None or (status & 0x2) == 0:
        sys.stderr.write(pre)
        raise SystemExit(f"FAIL resume evidence missing (status={status!r})")

    if dumps["preempt"] != dumps["uninterrupted"]:
        for off in range(0, DUMP_SIZE, 4):
            g = u32(dumps["preempt"], off)
            w = u32(dumps["uninterrupted"], off)
            if g != w:
                raise SystemExit(
                    f"FAIL preempted/uninterrupted mismatch at "
                    f"0x{DUMP_ADDR + off:04x}: {g} != {w}")
        raise SystemExit("FAIL dumps differ")

    # And both runs must match the independent emulator golden.
    for name in ("uninterrupted", "preempt"):
        data = dumps[name]
        for off in range(0, OUT_A_SIZE, 4):
            if data[off:off + 4] != gold_a[off:off + 4]:
                raise SystemExit(
                    f"FAIL {name}: A mismatch at 0x{OUT_A + off:04x}: "
                    f"{u32(data, off)} != {u32(gold_a, off)}")
        for off in range(0, OUT_B_SIZE, 4):
            pos = OUT_B - OUT_A + off
            if data[pos:pos + 4] != gold_b[off:off + 4]:
                raise SystemExit(
                    f"FAIL {name}: B mismatch at 0x{OUT_B + off:04x}: "
                    f"{u32(data, pos)} != {u32(gold_b, off)}")

    print(f"PASS preempt: savedWg={saved_wg}, drain={drain} cycles, "
          f"status=0x{status:x}, {DUMP_SIZE // 4} output words identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
