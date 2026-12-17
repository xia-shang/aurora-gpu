#!/usr/bin/env python3
"""Command-processor + RTL differential for bounded 2-D/3-D DISPATCH.

Drives the real CP ring path on ``aurora_sim`` with 3-D DISPATCH descriptors
(no host-launch shortcut):

* runs grid A (3x2x2 workgroups, 4x2x1 block) uninterrupted through context 0
  and grid B (2x2x1, 4x2x1) through context 1;
* repeats with a workgroup-boundary preemption of A after several workgroups,
  runs B while A is paused, resumes A from the CP cursor, and requires the
  complete A/B output words to equal the emulator CPU golden and the
  uninterrupted run;
* checks the saved cursor is in the 3-D linear x-fastest order and the drain
  is bounded.

Usage: run_dispatch3d_cp_sim.py [--sim build/obj_dir/aurora_sim]
Exit 77 when the simulator is absent.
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
OUT_A_SIZE = 3 * 2 * 2 * 4 * 2 * 1 * 4
OUT_B_SIZE = 2 * 2 * 1 * 4 * 2 * 1 * 4
DUMP_ADDR = OUT_A
DUMP_SIZE = OUT_B + OUT_B_SIZE - OUT_A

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

    def wait_ge(self, addr: int, mask: int, value: int,
                max_cycles: int = 500000) -> None:
        self.lines.append(f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_eq(self, addr: int, mask: int, value: int,
                max_cycles: int = 500000) -> None:
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, addr: int) -> None:
        self.lines.append(f"RG 0x{addr:x}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def put_desc(sc: Script, base: int, grid: tuple[int, int, int],
             block: tuple[int, int, int], entry: int) -> None:
    words = {
        0x00: 0, 0x04: 0, 0x08: 0, 0x0C: entry,
        0x10: 0, 0x14: 0, 0x18: 0, 0x1C: 0,
        0x20: grid[0], 0x24: grid[1], 0x28: grid[2],
        0x2C: block[0], 0x30: block[1], 0x34: block[2],
        0x38: 32, 0x3C: 0,
    }
    for off, val in words.items():
        sc.s(base + off, val)


def put_ring(sc: Script, base: int, desc: int, fence: int) -> None:
    sc.s(base + 0x00, 1)
    sc.s(base + 0x04, 64 << 16)
    sc.s(base + 0x08, desc)
    sc.s(base + 0x0C, 0)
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
    put_desc(sc, DESC_A, (3, 2, 2), (4, 2, 1), 0)
    put_desc(sc, DESC_B, (2, 2, 1), (4, 2, 1), 0x200)
    put_ring(sc, RING_A, DESC_A, 0xA1)
    put_ring(sc, RING_B, DESC_B, 0xB1)
    if not preempt:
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

    config_ctx(sc, 0, RING_A, 0xA1, 3)
    sc.w(CP_CTX_ENABLE, 1)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 5, 1000000)
    sc.w(CP_CTX_PREEMPT, 1)
    sc.wait_eq(CP_CTX_PREEMPT_STATUS, 0x1, 0x1, 1000000)
    sc.read(CP_CTX_WG_PROGRESS)
    sc.read(CP_CTX_SAVED_WG)
    sc.read(CP_CTX_PREEMPT_STATUS)
    sc.read(CP_CTX_PREEMPT_CYCLES)
    config_ctx(sc, 1, RING_B, 0xB1, 0)
    sc.w(CP_CTX_ENABLE, 1)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xB1, 1000000)
    sc.read(CP_CTX_HEAD)
    sc.w(CP_CTX_SEL, 0)
    sc.w(CP_CTX_RESUME, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1, 1000000)
    sc.read(CP_CTX_HEAD)
    sc.read(CP_CTX_FENCE_ACK_LO)
    sc.read(CP_CTX_PREEMPT_STATUS)
    sc.lines.append("E")
    return sc.text()


def cpu_output(grid, block, base):
    out = bytearray((OUT_A_SIZE if base == OUT_A else OUT_B_SIZE))
    width = grid[0] * block[0]
    height = grid[1] * block[1]
    for cz in range(grid[2]):
        for cy in range(grid[1]):
            for cx in range(grid[0]):
                for tz in range(block[2]):
                    for ty in range(block[1]):
                        for tx in range(block[0]):
                            gx = cx * block[0] + tx
                            gy = cy * block[1] + ty
                            gz = cz * block[2] + tz
                            idx = (gz * height + gy) * width + gx
                            word = (cx | (cy << 4) | (cz << 8) |
                                    (tx << 12) | (ty << 16) |
                                    (tz << 20) | (grid[0] << 24))
                            out[idx * 4:idx * 4 + 4] = word.to_bytes(
                                4, "little")
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--max-cycles", type=int, default=2000000)
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        print(f"skip: simulator not found: {args.sim}")
        return 77

    build = os.path.join(ROOT, "build", "dispatch3d-cp")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(ROOT, "tests", "programs", "dispatch3d_ids.s")
    image = os.path.join(build, "dispatch3d_ids.img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", os.path.join(build, "dispatch3d_ids.hex"), "--image", image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))

    # Independent emulator golden.
    prog = assembler.assemble_file(src)
    ra = emu.run(prog, grid=(3, 2, 2), block=(4, 2, 1),
                 memory=bytearray(0x4000), entry=0)
    rb = emu.run(prog, grid=(2, 2, 1), block=(4, 2, 1),
                 memory=bytearray(0x4000), entry=0x200)
    if not ra.ok or not rb.ok:
        raise SystemExit(f"FAIL emulator: {ra.fault} {rb.fault}")
    gold_a = bytes(ra.memory[OUT_A:OUT_A + OUT_A_SIZE])
    gold_b = bytes(rb.memory[OUT_B:OUT_B + OUT_B_SIZE])
    cpu_a = cpu_output((3, 2, 2), (4, 2, 1), OUT_A)
    cpu_b = cpu_output((2, 2, 1), (4, 2, 1), OUT_B)
    if gold_a != cpu_a or gold_b != cpu_b:
        raise SystemExit("FAIL emulator golden disagrees with CPU formula")

    dumps = {}
    regs_by_name = {}
    for name, preempt in (("uninterrupted", False), ("preempt", True)):
        script_path = os.path.join(build, name + ".script")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(build_script(preempt))
        dump_path = os.path.join(build, name + ".out")
        proc = subprocess.run(
            [args.sim, "--image", image, "--script", script_path,
             "--max-cycles", str(args.max_cycles), "--dump", dump_path,
             "--dump-addr", hex(DUMP_ADDR), "--dump-size", hex(DUMP_SIZE)],
            capture_output=True, text=True)
        out = proc.stdout + proc.stderr
        if proc.returncode != 0:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {name}: simulator exited "
                             f"{proc.returncode}")
        dumps[name] = open(dump_path, "rb").read()
        regs_by_name[name] = {
            int(a, 16): int(v, 16) for a, v in REG_RE.findall(out)}
    if dumps["uninterrupted"] != dumps["preempt"]:
        raise SystemExit("FAIL preempted/uninterrupted output mismatch")
    data = dumps["preempt"]
    if data[:OUT_A_SIZE] != gold_a or data[OUT_B - OUT_A:] != gold_b:
        raise SystemExit("FAIL RTL output differs from emulator golden")

    regs = regs_by_name["preempt"]
    saved = regs.get(CP_CTX_SAVED_WG)
    drain = regs.get(CP_CTX_PREEMPT_CYCLES)
    status = regs.get(CP_CTX_PREEMPT_STATUS)
    if saved is None or not (5 <= saved < 12):
        raise SystemExit(f"FAIL saved 3-D WG cursor {saved!r} not in [5,12)")
    if drain is None or drain > 200:
        raise SystemExit(f"FAIL preempt drain {drain!r} cycles not bounded")
    if status is None or (status & 0x2) == 0:
        raise SystemExit(f"FAIL resume evidence missing (status={status!r})")

    print(f"PASS dispatch3d_cp: savedWg={saved}, drain={drain} cycles, "
          f"status=0x{status:x}, A={OUT_A_SIZE // 4} B={OUT_B_SIZE // 4} "
          "words identical to emulator/CPU")
    return 0


if __name__ == "__main__":
    sys.exit(main())
