#!/usr/bin/env python3
"""A2f bounded mid-workgroup compute preemption checkpoint/restore RTL test.

Drives the real Verilator top and CP through the opt-in A2f profile:

* uninterrupted reference vs mid-WG preempt/resume, compared byte-for-byte
  with each other and with the AISA reference emulator;
* actual mid-workgroup progress (saved cursor names the in-flight WG, not the
  next boundary), spill-dump header/state/shared-memory evidence, checkpoint
  counters/status/fault window, and completed-store persistence at checkpoint;
* two compute contexts checkpointed independently into disjoint spill windows
  while the other context runs and resumes, plus repeated preempt/resume;
* loud rejection matrix: out-of-budget state/warps, out-of-budget shared
  memory, unaligned/zero spill configuration, active barrier and active atomic
  states, each with fallback or recovery and exact final outputs.

Usage (after scripts/build_sim.sh)::

    python3 tests/run_preempt_ckpt_sim.py
    python3 tests/run_preempt_ckpt_sim.py --sim build/obj_dir/aurora_sim
"""

from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler, emu  # noqa: E402

SRC = os.path.join(ROOT, "tests/programs/preempt_ckpt.s")
NEG_SRC = os.path.join(ROOT, "tests/programs/preempt_ckpt_neg.s")

OUT_A = 0x2000
OUT_A_SIZE = 4 * 64 * 4
MARK_A = 0x3000
MARK_A_SIZE = 4 * 64 * 4
OUT_B = 0x4000
OUT_B_SIZE = 2 * 32 * 4

SPILL_A = 0x10000
SPILL_B = 0x20000
SPILL_SIZE = 0x4000
SPILL_DUMP_ADDR = 0x2000
SPILL_DUMP_SIZE = SPILL_B + SPILL_SIZE - SPILL_DUMP_ADDR

STATE_WORDS = 3272
STATE_BYTES = ((STATE_WORDS + 15) // 16) * 16 * 4
CK_MAGIC = 0x41324631
SMEM_WORDS = 128

# Host-visible registers (Host.scala).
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
CP_CTX_FAULT = 0x1384
CP_CTX_STATUS = 0x1388
CP_CTX_CLEAR_FAULT = 0x138C
CP_CTX_RESET = 0x1394
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_WG_PROGRESS = 0x14F8
CP_CTX_SAVED_WG = 0x14FC
CP_CTX_PREEMPT_STATUS = 0x1500
CP_CTX_PREEMPT_CYCLES = 0x1504
CP_CTX_RESUME = 0x1508

A2F_CTL = 0x1A80
A2F_CTX_SEL = 0x1A84
A2F_SPILL_BASE_LO = 0x1A88
A2F_SPILL_BASE_HI = 0x1A8C
A2F_SPILL_SIZE = 0x1A90
A2F_CTX_CTL = 0x1A94
A2F_STATUS = 0x1A98
A2F_FAULT = 0x1A9C
A2F_LAST_CTX = 0x1AA0
A2F_LAST_WG = 0x1AA4
A2F_LAST_PC = 0x1AA8
A2F_LAST_ACTIVE = 0x1AAC
A2F_LAST_WARPS = 0x1AB0
A2F_CHECKPOINTS = 0x1AB4
A2F_RESTORES = 0x1AB8
A2F_REJECTS = 0x1ABC
A2F_FAULTS = 0x1AC0
A2F_BYTES_SPILLED = 0x1AC4
A2F_BYTES_RESTORED = 0x1AC8
A2F_LAST_CYCLES = 0x1ACC
A2F_LAST_SMEM_WORDS = 0x1AD0
A2F_LAST_STATE_WORDS = 0x1AD4
A2F_LAST_SEQ = 0x1AD8
A2F_LAST_RESTORE_WG = 0x1ADC
A2F_LAST_RESTORE_PC = 0x1AE0
A2F_LAST_FAULT_PC = 0x1AE4
A2F_LAST_SPILL_BASE_LO = 0x1AE8
A2F_LAST_SPILL_BASE_HI = 0x1AEC
A2F_LAST_SPILL_BYTES = 0x1AF0
A2F_CTX_STATE = 0x1AF4
A2F_VERSION = 0x1AF8

L2_CTL = 0x1300
L2_STATUS = 0x1304
PERF_CU_MEM_INSTS = 0x032C
PERF_CU_TEX_INSTS = 0x033C

RING_A = 0x6000
RING_B = 0x6100
DESC_A = 0x5000
DESC_B = 0x5100

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
MEM_RE = re.compile(r"mem\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value:x}")

    def wait_eq(self, addr: int, mask: int, value: int,
                max_cycles: int = 60000) -> None:
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr: int, mask: int, value: int,
                max_cycles: int = 60000) -> None:
        self.lines.append(f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, addr: int) -> None:
        self.lines.append(f"RG 0x{addr:x}")

    def read_mem(self, addr: int) -> None:
        self.lines.append(f"RM 0x{addr:x}")

    def cycles(self, n: int) -> None:
        self.lines.append(f"C {n}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def put_dispatch_desc(sc: Script, base: int, grid: int, block: int,
                      entry: int) -> None:
    words = {
        0x00: 0, 0x04: 0, 0x08: 0, 0x0C: entry,
        0x10: 0, 0x14: 0, 0x18: 0, 0x1C: 0,
        0x20: grid, 0x24: 1, 0x28: 1, 0x2C: block,
        0x30: 1, 0x34: 1,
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


def config_a2f_ctx(sc: Script, ctx: int, base: int, size: int,
                   enable: int = 1) -> None:
    sc.w(A2F_CTX_SEL, ctx)
    sc.w(A2F_SPILL_BASE_LO, base & 0xFFFFFFFF)
    sc.w(A2F_SPILL_BASE_HI, (base >> 32) & 0xFF)
    sc.w(A2F_SPILL_SIZE, size)
    sc.w(A2F_CTX_CTL, enable)


def assemble_image(build: str, src: str, name: str) -> str:
    image = os.path.join(build, name + ".img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", os.path.join(build, name + ".hex"), "--image", image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))
    return image


def run_sim(sim: str, image: str, script_path: str, dump_path: str,
            max_cycles: int, dump_addr: int, dump_size: int,
            mem_latency: int | None = None) -> dict:
    cmd = [
        sim, "--image", image, "--script", script_path,
        "--max-cycles", str(max_cycles),
        "--dump", dump_path,
        "--dump-addr", hex(dump_addr), "--dump-size", hex(dump_size),
    ]
    if mem_latency is not None:
        cmd += ["--mem-latency", str(mem_latency)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}\n{out}")
    regs = {int(a, 16): int(v, 16) for a, v in REG_RE.findall(out)}
    mem = {int(a, 16): int(v, 16) for a, v in MEM_RE.findall(out)}
    events = []
    for line in out.splitlines():
        mr = REG_RE.search(line)
        if mr:
            events.append(("reg", int(mr.group(1), 16), int(mr.group(2), 16)))
            continue
        mm = MEM_RE.search(line)
        if mm:
            events.append(("mem", int(mm.group(1), 16), int(mm.group(2), 16)))
    cm = CYCLES_RE.search(out)
    cycles = int(cm.group(1)) if cm else -1
    data = open(dump_path, "rb").read() if os.path.exists(dump_path) else b""
    return {"out": out, "regs": regs, "mem": mem, "events": events,
            "cycles": cycles, "dump": data}


def u32(data: bytes, addr: int, base: int = 0) -> int:
    off = addr - base
    return int.from_bytes(data[off:off + 4], "little")


def golden() -> tuple[bytes, bytes, bytes]:
    prog = assembler.assemble_file(SRC)
    mem_a = bytearray(0x6000)
    ra = emu.run(prog, grid=(4, 1, 1), block=(64, 1, 1),
                 memory=mem_a, entry=0)
    if not ra.ok:
        raise SystemExit(f"FAIL emulator A: {ra.fault}")
    mem_b = bytearray(0x6000)
    rb = emu.run(prog, grid=(2, 1, 1), block=(32, 1, 1),
                 memory=mem_b, entry=0x800)
    if not rb.ok:
        raise SystemExit(f"FAIL emulator B: {rb.fault}")
    return (bytes(mem_a[OUT_A:OUT_A + OUT_A_SIZE]),
            bytes(mem_a[MARK_A:MARK_A + MARK_A_SIZE]),
            bytes(mem_b[OUT_B:OUT_B + OUT_B_SIZE]))


def check_outputs(name: str, dump: bytes, base: int, data: bytes,
                  addr: int, region_base: int = 0) -> None:
    if dump[addr - region_base:addr - region_base + len(data)] != data:
        for off in range(0, len(data), 4):
            got = u32(dump, addr + off, region_base)
            want = int.from_bytes(data[off:off + 4], "little")
            if got != want:
                raise SystemExit(
                    f"FAIL {name}: mismatch at 0x{addr + off:04x}: "
                    f"{got:#x} != {want:#x}")


def random_kernel_source(seed: int) -> str:
    rng = random.Random(seed)
    lines = ["    .text", "    .kernel rand_ckpt",
             "    S2R R1, %tid.x", "    SHL R2, R1, 2"]
    for r in range(4, 28):
        lines.append(f"    MOV R{r}, {rng.randint(0, 60000)}")
    for p in range(4):
        lines.append(f"    SETP.EQ P{p}, R{4 + p}, R{8 + p}")
    lines += ["    MOV R3, 0x40", "    IADD R3, R3, R2", "    STS [R3], R4",
              "    MOV R28, 0", "    MOV R29, 16", "rand_loop:"]
    ops = ["IADD", "ISUB", "XOR", "AND", "OR", "SHL", "SHR"]
    for _ in range(12):
        kind = rng.choice(ops + ["SETP", "PRED"])
        rd = rng.randint(4, 27)
        ra = rng.randint(4, 27)
        rb = rng.randint(4, 27)
        if kind in ("IADD", "ISUB", "XOR", "AND", "OR"):
            lines.append(f"    {kind} R{rd}, R{ra}, R{rb}")
        elif kind in ("SHL", "SHR"):
            lines.append(f"    {kind} R{rd}, R{ra}, {rng.randint(1, 7)}")
        elif kind == "SETP":
            cc = rng.choice(["EQ", "LT", "GE", "NE"])
            lines.append(f"    SETP.{cc} P{rng.randint(0, 3)}, R{ra}, R{rb}")
        else:
            lines.append(f"    @P{rng.randint(0, 3)} IADD R{rd}, R{ra}, R{rb}")
    lines += [
        "    IADD R28, R28, 1",
        "    SETP.LT P0, R28, R29",
        "    @P0 BRA rand_loop",
        "    LDS R4, [R3]",
        "    SHL R30, R1, 4",
        "    MOV R31, 0x2000",
        "    IADD R30, R31, R30",
        "    MOV R31, 0",
        "    STG [R30], R4",
        "    STG [R30+4], R5",
        "    STG [R30+8], R6",
        "    STG [R30+12], R7",
        "    EXIT",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--max-cycles", type=int, default=4000000)
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP simulator not found: {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build", "preempt_ckpt")
    os.makedirs(build, exist_ok=True)
    image = assemble_image(build, SRC, "preempt_ckpt")
    golden_a, golden_mark, golden_b = golden()

    # -------------------------------------------------- supported mid-WG test
    sc = Script()
    put_dispatch_desc(sc, DESC_A, 4, 64, 0)
    put_dispatch_desc(sc, DESC_B, 2, 32, 0x800)
    put_ring(sc, RING_A, DESC_A, 0xA1)
    put_ring(sc, RING_B, DESC_B, 0xB1)
    sc.w(A2F_CTL, 1)
    config_a2f_ctx(sc, 0, SPILL_A, SPILL_SIZE)
    config_a2f_ctx(sc, 1, SPILL_B, SPILL_SIZE)
    config_ctx(sc, 0, RING_A, 0xA1, 3)
    sc.w(CP_CTX_SEL, 0)
    sc.w(CP_CTX_ENABLE, 1)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 1)
    # Let both warps complete the pre-store marker + shared store before the
    # checkpoint request; completed stores must persist at the checkpoint.
    sc.wait_ge(PERF_CU_MEM_INSTS, 0xFFFFFFFF, 4)
    sc.w(CP_CTX_PREEMPT, 1)
    sc.wait_eq(CP_CTX_PREEMPT_STATUS, 0x11, 0x11)
    for addr in (CP_CTX_SAVED_WG, CP_CTX_PREEMPT_STATUS, CP_CTX_PREEMPT_CYCLES,
                 A2F_CHECKPOINTS, A2F_LAST_CTX, A2F_LAST_WG, A2F_LAST_PC,
                 A2F_LAST_ACTIVE, A2F_LAST_WARPS, A2F_LAST_CYCLES,
                 A2F_LAST_SMEM_WORDS, A2F_LAST_STATE_WORDS,
                 A2F_BYTES_SPILLED, A2F_FAULT, A2F_LAST_SPILL_BASE_LO):
        sc.read(addr)
    # Flush the L2 and sample backing memory while the workgroup is paused:
    # pre-loop marker stores are visible, the final output store is not.
    sc.w(L2_CTL, 3)
    sc.wait_eq(L2_STATUS, 0x4, 0x4)
    sc.read_mem(MARK_A)
    sc.read_mem(MARK_A + 4 * 63)
    sc.read_mem(OUT_A)

    # Run context B to a mid-WG checkpoint while A stays spilled.
    config_ctx(sc, 1, RING_B, 0xB1, 2)
    sc.w(CP_CTX_SEL, 1)
    sc.w(CP_CTX_ENABLE, 1)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 1)
    sc.cycles(80)
    sc.w(CP_CTX_PREEMPT, 1)
    sc.wait_eq(CP_CTX_PREEMPT_STATUS, 0x11, 0x11)
    for addr in (CP_CTX_SAVED_WG, A2F_CHECKPOINTS, A2F_LAST_CTX, A2F_LAST_WG,
                 A2F_LAST_SPILL_BASE_LO, A2F_LAST_SPILL_BYTES):
        sc.read(addr)

    # Resume A, let it reach WG2 and checkpoint mid-WG a second time.
    sc.w(CP_CTX_SEL, 0)
    sc.w(CP_CTX_RESUME, 1)
    sc.wait_ge(A2F_RESTORES, 0xFFFFFFFF, 1)
    sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 3)
    sc.cycles(320)
    sc.w(CP_CTX_PREEMPT, 1)
    sc.wait_eq(CP_CTX_PREEMPT_STATUS, 0x11, 0x11)
    for addr in (CP_CTX_SAVED_WG, A2F_CHECKPOINTS, A2F_LAST_CTX, A2F_LAST_WG,
                 A2F_LAST_PC, A2F_LAST_ACTIVE, A2F_LAST_SMEM_WORDS,
                 A2F_LAST_STATE_WORDS, A2F_LAST_SEQ, A2F_LAST_SPILL_BYTES):
        sc.read(addr)
    sc.w(CP_CTX_RESUME, 1)
    sc.wait_eq(CP_CTX_HEAD, 0xFFFFFFFF, 0x20)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1)

    # Resume B and drain its ring.
    sc.w(CP_CTX_SEL, 1)
    sc.w(CP_CTX_RESUME, 1)
    sc.wait_ge(A2F_RESTORES, 0xFFFFFFFF, 3)
    sc.wait_eq(CP_CTX_HEAD, 0xFFFFFFFF, 0x20)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xB1)
    for addr in (A2F_CHECKPOINTS, A2F_RESTORES, A2F_REJECTS, A2F_FAULTS,
                 A2F_BYTES_SPILLED, A2F_BYTES_RESTORED, A2F_LAST_SEQ,
                 A2F_LAST_RESTORE_WG, A2F_STATUS, A2F_CTX_STATE):
        sc.read(addr)
    sc.lines.append("E")

    scr = os.path.join(build, "supported.script")
    open(scr, "w", encoding="utf-8").write(sc.text())
    res = run_sim(args.sim, image, scr, os.path.join(build, "supported.out"),
                  args.max_cycles, SPILL_DUMP_ADDR, SPILL_DUMP_SIZE)
    dump = res["dump"]
    if len(dump) != SPILL_DUMP_SIZE:
        raise SystemExit(f"FAIL supported dump size {len(dump)}")
    check_outputs("supported A", dump, OUT_A, golden_a, OUT_A,
                  SPILL_DUMP_ADDR)
    check_outputs("supported markers", dump, MARK_A, golden_mark, MARK_A,
                  SPILL_DUMP_ADDR)
    check_outputs("supported B", dump, OUT_B, golden_b, OUT_B,
                  SPILL_DUMP_ADDR)
    if res["mem"].get(MARK_A) != 0x5A5A0000:
        raise SystemExit(f"FAIL pre-store marker 0 not visible at checkpoint: "
                         f"{res['mem'].get(MARK_A)}")
    if res["mem"].get(MARK_A + 4 * 63) != 0x5A5A003F:
        raise SystemExit("FAIL pre-store marker 63 not visible at checkpoint")
    if res["mem"].get(OUT_A) != 0:
        raise SystemExit("FAIL output store happened before checkpoint pause")

    # Evidence register reads are emitted in this order.
    ev = res["events"]
    regs = res["regs"]
    if regs.get(A2F_CHECKPOINTS) != 3 or regs.get(A2F_RESTORES) != 3:
        raise SystemExit(f"FAIL counters checkpoints={regs.get(A2F_CHECKPOINTS)} "
                         f"restores={regs.get(A2F_RESTORES)}")
    if regs.get(A2F_REJECTS) != 0 or regs.get(A2F_FAULTS) != 0:
        raise SystemExit("FAIL unexpected reject/fault in supported run")
    if regs.get(A2F_LAST_SEQ) != 3:
        raise SystemExit(f"FAIL last seq {regs.get(A2F_LAST_SEQ)}")
    if (regs.get(A2F_STATUS, 0) & 0x3F) != 0x1B:
        raise SystemExit(f"FAIL A2F status {regs.get(A2F_STATUS):#x}")
    if regs.get(A2F_LAST_SPILL_BYTES) != STATE_BYTES + 512:
        raise SystemExit(f"FAIL last spill bytes {regs.get(A2F_LAST_SPILL_BYTES)} "
                         f"(expected {STATE_BYTES + 512})")
    if regs.get(A2F_LAST_SMEM_WORDS) != SMEM_WORDS:
        raise SystemExit(f"FAIL last smem words {regs.get(A2F_LAST_SMEM_WORDS)}")
    if regs.get(A2F_LAST_STATE_WORDS) != STATE_WORDS:
        raise SystemExit(f"FAIL last state words {regs.get(A2F_LAST_STATE_WORDS)}")
    if regs.get(A2F_LAST_WARPS) != 2:
        raise SystemExit(f"FAIL last warps {regs.get(A2F_LAST_WARPS)}")
    if regs.get(A2F_FAULT) != 0:
        raise SystemExit(f"FAIL A2F fault {regs.get(A2F_FAULT):#x}")

    # Parse the ordered RG/RM evidence for the individual pauses.
    reads = [e for e in ev if e[0] == "reg"]
    # Order: 15 reads at A pause1, then 6 B, then 10 A pause2, then 10 final.
    a1 = reads[:15]
    b1 = reads[15:21]
    a2 = reads[21:31]
    fin = reads[31:41]
    if a1[0][2] != 0:
        raise SystemExit(f"FAIL A pause1 savedWg={a1[0][2]} (expected 0)")
    if (a1[1][2] & 0x11) != 0x11:
        raise SystemExit(f"FAIL A pause1 status {a1[1][2]:#x}")
    if a1[4][2] != 0 or a1[5][2] != 0:
        raise SystemExit("FAIL A pause1 ctx/wg metadata")
    if a1[8][2] != 2:
        raise SystemExit(f"FAIL A pause1 warps={a1[8][2]}")
    if a1[10][2] != SMEM_WORDS:
        raise SystemExit(f"FAIL A pause1 smem words={a1[10][2]}")
    if b1[0][2] != 0:
        raise SystemExit(f"FAIL B pause savedWg={b1[0][2]} (expected 0)")
    if b1[2][2] != 1 or b1[3][2] != 0:
        raise SystemExit("FAIL B pause ctx/wg metadata")
    if b1[4][2] != SPILL_B:
        raise SystemExit(f"FAIL B pause spill base {b1[4][2]:#x}")
    if b1[5][2] != STATE_BYTES:
        raise SystemExit(f"FAIL B pause spill bytes {b1[5][2]}")
    if a2[0][2] != 2:
        raise SystemExit(f"FAIL A pause2 savedWg={a2[0][2]} (expected 2)")
    if a2[2][2] != 0 or a2[3][2] != 2:
        raise SystemExit("FAIL A pause2 ctx/wg metadata")
    if a2[6][2] != SMEM_WORDS:
        raise SystemExit(f"FAIL A pause2 smem words={a2[6][2]}")
    if a2[8][2] != 3:
        raise SystemExit(f"FAIL A pause2 sequence {a2[8][2]}")
    if a2[9][2] != STATE_BYTES + 512:
        raise SystemExit(f"FAIL A pause2 spill bytes {a2[9][2]}")

    # Spill dump content: header/state metadata and the active LDS pattern.
    for base, ctx, wg, grid, block in ((SPILL_A, 0, 2, 4, 64),
                                       (SPILL_B, 1, 0, 2, 32)):
        h = [u32(dump, base + 4 * i, SPILL_DUMP_ADDR) for i in range(16)]
        if h[0] != CK_MAGIC:
            raise SystemExit(f"FAIL spill {base:#x} magic {h[0]:#x}")
        if h[1] != 1:
            raise SystemExit(f"FAIL spill {base:#x} version {h[1]}")
        if h[2] != wg or h[3] != ctx:
            raise SystemExit(f"FAIL spill {base:#x} ctx/wg {h[3]}/{h[2]}")
        if h[8] != grid or h[9] != block:
            raise SystemExit(f"FAIL spill {base:#x} grid/block {h[8]}/{h[9]}")
        if h[14] != STATE_WORDS:
            raise SystemExit(f"FAIL spill {base:#x} state words {h[14]}")
    hdr_a = [u32(dump, SPILL_A + 4 * i, SPILL_DUMP_ADDR) for i in range(16)]
    if hdr_a[13] != SMEM_WORDS:
        raise SystemExit(f"FAIL spill A smem words {hdr_a[13]}")
    if hdr_a[2] != a2[3][2] or hdr_a[2] != a2[0][2]:
        raise SystemExit("FAIL spill A wg does not match checkpoint evidence")
    pc_w0 = u32(dump, SPILL_A + 64, SPILL_DUMP_ADDR)
    act_w0 = u32(dump, SPILL_A + 68, SPILL_DUMP_ADDR)
    act_w1 = u32(dump, SPILL_A + 84, SPILL_DUMP_ADDR)
    if pc_w0 != a2[4][2] or act_w0 != a2[5][2]:
        raise SystemExit("FAIL spill A warp metadata does not match evidence")
    if act_w0 != 0xFFFFFFFF or act_w1 != 0xFFFFFFFF:
        raise SystemExit("FAIL spill A active masks")
    smem_base = SPILL_A + STATE_BYTES
    wg_now = hdr_a[2]
    for tid in range(64):
        got = u32(dump, smem_base + 4 * (64 + tid), SPILL_DUMP_ADDR)
        want = 12345 + wg_now * 17 + (wg_now * 64 + tid)
        if got != want:
            raise SystemExit(f"FAIL spill A shared word tid {tid}: "
                             f"{got:#x} != {want:#x}")
    hdr_b = [u32(dump, SPILL_B + 4 * i, SPILL_DUMP_ADDR) for i in range(16)]
    if hdr_b[13] != 0:
        raise SystemExit(f"FAIL spill B smem words {hdr_b[13]}")
    if u32(dump, SPILL_B + 68, SPILL_DUMP_ADDR) != 0xFFFFFFFF:
        raise SystemExit("FAIL spill B warp0 active mask")
    if u32(dump, SPILL_B + 84, SPILL_DUMP_ADDR) != 0:
        raise SystemExit("FAIL spill B warp1 active mask (block 32)")

    print(f"PASS supported: checkpoints={regs[A2F_CHECKPOINTS]} "
          f"restores={regs[A2F_RESTORES]} spillA=0x{SPILL_A:x} "
          f"spillB=0x{SPILL_B:x} bytes={regs[A2F_LAST_SPILL_BYTES]} "
          f"cycles={res['cycles']}")

    # ------------------------------------------ context reset recovery
    # Checkpoint a mid-WG context, reset it while paused, then release the
    # request: the fresh launch must not attempt a stale restore and completes
    # with exact output while A2F context-valid state is cleared.
    sc = Script()
    put_dispatch_desc(sc, DESC_A, 4, 64, 0)
    put_ring(sc, RING_A, DESC_A, 0xA1)
    sc.w(A2F_CTL, 1)
    config_a2f_ctx(sc, 0, SPILL_A, SPILL_SIZE)
    config_ctx(sc, 0, RING_A, 0xA1, 3)
    sc.w(CP_CTX_SEL, 0)
    sc.w(CP_CTX_ENABLE, 1)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 1)
    sc.wait_ge(PERF_CU_MEM_INSTS, 0xFFFFFFFF, 4)
    sc.w(CP_CTX_PREEMPT, 1)
    sc.wait_eq(CP_CTX_PREEMPT_STATUS, 0x11, 0x11)
    sc.read(A2F_CHECKPOINTS)
    sc.read(A2F_CTX_STATE)
    sc.w(CP_CTX_RESET, 1)
    sc.cycles(4)
    sc.read(A2F_CTX_STATE)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.wait_eq(CP_CTX_HEAD, 0xFFFFFFFF, 0x20)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1)
    sc.read(A2F_CHECKPOINTS)
    sc.read(A2F_RESTORES)
    sc.read(A2F_FAULTS)
    sc.lines.append("E")
    scr = os.path.join(build, "reset_recovery.script")
    open(scr, "w", encoding="utf-8").write(sc.text())
    res = run_sim(args.sim, image, scr,
                  os.path.join(build, "reset_recovery.out"), args.max_cycles,
                  OUT_A, OUT_A_SIZE)
    check_outputs("reset_recovery", res["dump"], OUT_A, golden_a, OUT_A, OUT_A)
    ev = [e for e in res["events"] if e[0] == "reg"]
    # reads: checkpoints, ctx_state(before), ctx_state(after), checkpoints,
    # restores, faults
    if ev[0][2] != 1 or (ev[1][2] & 0x1F) != 0x1F:
        raise SystemExit(f"FAIL reset_recovery pre-reset evidence "
                         f"ckpt={ev[0][2]} state={ev[1][2]:#x}")
    if (ev[2][2] & 0x1F) != 0x1B:
        raise SystemExit(f"FAIL reset_recovery ctx state not cleared: "
                         f"{ev[2][2]:#x}")
    if ev[3][2] != 1 or ev[4][2] != 0 or ev[5][2] != 0:
        raise SystemExit("FAIL reset_recovery stale restore or fault")
    print(f"PASS reset_recovery: cycles={res['cycles']}")

    # ------------------------------------------ restore fault recovery
    # Corrupt the spilled header after a checkpoint, resume, and verify a
    # loud restore fault (CP 0x5e / A2F fault evidence), then recover with
    # clearFault: the retried command runs fresh (no stale restore) and matches
    # the uninterrupted golden output.
    sc = Script()
    put_dispatch_desc(sc, DESC_A, 4, 64, 0)
    put_ring(sc, RING_A, DESC_A, 0xA1)
    sc.w(A2F_CTL, 1)
    config_a2f_ctx(sc, 0, SPILL_A, SPILL_SIZE)
    config_ctx(sc, 0, RING_A, 0xA1, 3)
    sc.w(CP_CTX_SEL, 0)
    sc.w(CP_CTX_ENABLE, 1)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 1)
    sc.wait_ge(PERF_CU_MEM_INSTS, 0xFFFFFFFF, 4)
    sc.w(CP_CTX_PREEMPT, 1)
    sc.wait_eq(CP_CTX_PREEMPT_STATUS, 0x11, 0x11)
    # Flush the checkpoint image to backing memory, invalidate L2, corrupt
    # the header magic, then resume.
    sc.w(L2_CTL, 3)
    sc.wait_eq(L2_STATUS, 0x4, 0x4)
    sc.w(L2_CTL, 5)
    sc.cycles(8)
    sc.s(SPILL_A, 0)
    sc.w(CP_CTX_RESUME, 1)
    sc.wait_eq(CP_CTX_STATUS, 0x2, 0x2)
    sc.read(CP_CTX_FAULT)
    sc.read(A2F_FAULTS)
    sc.read(A2F_FAULT)
    sc.read(A2F_RESTORES)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.wait_eq(CP_CTX_HEAD, 0xFFFFFFFF, 0x20)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1)
    sc.read(A2F_RESTORES)
    sc.lines.append("E")
    scr = os.path.join(build, "restore_fault.script")
    open(scr, "w", encoding="utf-8").write(sc.text())
    res = run_sim(args.sim, image, scr,
                  os.path.join(build, "restore_fault.out"), args.max_cycles,
                  OUT_A, OUT_A_SIZE)
    check_outputs("restore_fault", res["dump"], OUT_A, golden_a, OUT_A, OUT_A)
    ev = [e for e in res["events"] if e[0] == "reg"]
    # reads: cp fault, A2F faults, A2F fault, A2F restores(before clear),
    # A2F restores(after fresh completion)
    if ev[0][2] != 0x5E or ev[1][2] != 1 or (ev[2][2] & 0xFF) != 0x5E:
        raise SystemExit(
            f"FAIL restore_fault evidence: cp={ev[0][2]:#x} "
            f"faults={ev[1][2]} a2f={ev[2][2]:#x}")
    if ev[3][2] != 0 or ev[4][2] != 0:
        raise SystemExit("FAIL restore_fault unexpected restore count")
    print(f"PASS restore_fault: cycles={res['cycles']}")

    # ------------------------------------------ seeded random mid-WG RTL test
    # Randomize GPR/predicate/shared-memory instruction streams per seed and
    # interrupt each with a randomized preemption delay; outputs must match the
    # AISA emulator and the checkpoint evidence must show one clean restore.
    for seed in range(4):
        rsrc = os.path.join(build, f"rand_ckpt_{seed}.s")
        open(rsrc, "w", encoding="utf-8").write(random_kernel_source(seed))
        simg = assemble_image(build, rsrc, f"rand_ckpt_{seed}")
        rprog = assembler.assemble_file(rsrc)
        rm = bytearray(0x3000)
        rr = emu.run(rprog, grid=(1, 1, 1), block=(32, 1, 1),
                     memory=rm, entry=0)
        if not rr.ok:
            raise SystemExit(f"FAIL random seed {seed} emulator: {rr.fault}")
        rgold = bytes(rm[OUT_A:OUT_A + 0x200])
        delay = 20 + (seed * 37) % 130
        sc = Script()
        put_dispatch_desc(sc, DESC_A, 1, 32, 0)
        put_ring(sc, RING_A, DESC_A, 0xA1)
        sc.w(A2F_CTL, 1)
        config_a2f_ctx(sc, 0, SPILL_A, SPILL_SIZE)
        config_ctx(sc, 0, RING_A, 0xA1, 3)
        sc.w(CP_CTX_SEL, 0)
        sc.w(CP_CTX_ENABLE, 1)
        sc.w(CP_CTX_TAIL, 0x20)
        sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 1)
        sc.cycles(delay)
        sc.w(CP_CTX_PREEMPT, 1)
        sc.wait_eq(CP_CTX_PREEMPT_STATUS, 0x11, 0x11)
        sc.read(CP_CTX_SAVED_WG)
        sc.read(A2F_CHECKPOINTS)
        sc.read(A2F_RESTORES)
        sc.w(CP_CTX_RESUME, 1)
        sc.wait_eq(CP_CTX_HEAD, 0xFFFFFFFF, 0x20)
        sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1)
        sc.read(A2F_CHECKPOINTS)
        sc.read(A2F_RESTORES)
        sc.read(A2F_REJECTS)
        sc.read(A2F_FAULTS)
        sc.lines.append("E")
        scr = os.path.join(build, f"rand_ckpt_{seed}.script")
        open(scr, "w", encoding="utf-8").write(sc.text())
        res = run_sim(args.sim, simg, scr,
                      os.path.join(build, f"rand_ckpt_{seed}.out"),
                      args.max_cycles, OUT_A, 0x200)
        check_outputs(f"random seed {seed}", res["dump"], OUT_A, rgold,
                      OUT_A, OUT_A)
        r = res["regs"]
        if (r.get(CP_CTX_SAVED_WG) != 0 or
                r.get(A2F_CHECKPOINTS) != 1 or
                r.get(A2F_RESTORES) != 1 or
                r.get(A2F_REJECTS) != 0 or r.get(A2F_FAULTS) != 0):
            raise SystemExit(
                f"FAIL random seed {seed}: savedWg={r.get(CP_CTX_SAVED_WG)} "
                f"ckpts={r.get(A2F_CHECKPOINTS)} restores={r.get(A2F_RESTORES)} "
                f"rejects={r.get(A2F_REJECTS)} faults={r.get(A2F_FAULTS)}")
        print(f"PASS random seed {seed}: delay={delay} cycles={res['cycles']}")

    # ---------------------------------------------------- rejection matrix
    def reject_case(name: str, base: int, size: int, want_code: int,
                    entry: int = 0, grid: int = 4, block: int = 64,
                    mem_latency: int | None = None,
                    extra_setup=None) -> dict:
        sc = Script()
        put_dispatch_desc(sc, DESC_A, grid, block, entry)
        put_ring(sc, RING_A, DESC_A, 0xA1)
        sc.w(A2F_CTL, 1)
        config_a2f_ctx(sc, 0, base, size)
        config_ctx(sc, 0, RING_A, 0xA1, 3)
        sc.w(CP_CTX_SEL, 0)
        sc.w(CP_CTX_ENABLE, 1)
        sc.w(CP_CTX_TAIL, 0x20)
        sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 1)
        if extra_setup:
            extra_setup(sc)
        # Ensure the workgroup has issued the shared/global stores so the
        # touched-LDS high-water is populated before the budget check.
        sc.wait_ge(PERF_CU_MEM_INSTS, 0xFFFFFFFF, 4)
        sc.w(CP_CTX_PREEMPT, 1)
        sc.wait_ge(A2F_REJECTS, 0xFFFFFFFF, 1)
        sc.read(A2F_REJECTS)
        sc.read(A2F_FAULT)
        sc.read(A2F_CHECKPOINTS)
        sc.read(A2F_LAST_CTX)
        sc.read(A2F_LAST_WG)
        sc.read(A2F_LAST_PC)
        # Default profile fallback: no mid-WG pause, then a WG-boundary pause.
        sc.wait_eq(CP_CTX_PREEMPT_STATUS, 0x1, 0x1)
        sc.read(CP_CTX_PREEMPT_STATUS)
        sc.read(CP_CTX_SAVED_WG)
        sc.w(CP_CTX_PREEMPT, 0)
        if entry != 0:
            sc.w(CP_CTX_RESUME, 1)
        sc.wait_eq(CP_CTX_HEAD, 0xFFFFFFFF, 0x20)
        sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1)
        sc.lines.append("E")
        scr = os.path.join(build, name + ".script")
        open(scr, "w", encoding="utf-8").write(sc.text())
        dump_addr = OUT_A
        dump_size = OUT_A_SIZE if entry == 0 else OUT_B_SIZE
        if entry == 0:
            res = run_sim(args.sim, image, scr,
                          os.path.join(build, name + ".out"),
                          args.max_cycles, dump_addr, dump_size,
                          mem_latency)
            check_outputs(name, res["dump"], OUT_A, golden_a, OUT_A,
                          dump_addr)
        else:
            res = run_sim(args.sim, image, scr,
                          os.path.join(build, name + ".out"),
                          args.max_cycles, OUT_B, OUT_B_SIZE, mem_latency)
            check_outputs(name, res["dump"], OUT_B, golden_b, OUT_B, OUT_B)
        r = res["regs"]
        if (r.get(A2F_REJECTS) != 1 or r.get(A2F_CHECKPOINTS, 0) != 0 or
                (r.get(A2F_FAULT, 0) & 0xFF) != want_code):
            raise SystemExit(
                f"FAIL {name}: rejects={r.get(A2F_REJECTS)} "
                f"ckpts={r.get(A2F_CHECKPOINTS)} fault={r.get(A2F_FAULT)} "
                f"(want code {want_code})")
        if (r.get(A2F_LAST_CTX, 0) & 0xFF) != 0:
            raise SystemExit(f"FAIL {name}: last ctx {r.get(A2F_LAST_CTX)}")
        if (r.get(CP_CTX_PREEMPT_STATUS, 0) & 0x10) != 0:
            raise SystemExit(f"FAIL {name}: mid-WG bit set on rejection")
        if (r.get(CP_CTX_PREEMPT_STATUS, 0) & 0x1) == 0:
            raise SystemExit(f"FAIL {name}: no boundary fallback pause")
        if r.get(CP_CTX_SAVED_WG, 0) < 1:
            raise SystemExit(f"FAIL {name}: fallback savedWg="
                             f"{r.get(CP_CTX_SAVED_WG)}")
        print(f"PASS reject {name}: code={want_code} "
              f"fallbackWg={r.get(CP_CTX_SAVED_WG)} cycles={res['cycles']}")
        return res

    reject_case("reject_lds_budget", SPILL_A, STATE_BYTES + 64, 7)
    reject_case("reject_state_budget", SPILL_A, 4096, 6)
    reject_case("reject_zero_size", SPILL_A, 0, 8)
    reject_case("reject_unaligned_base", SPILL_A + 1, SPILL_SIZE, 8)

    # Negative execution-state matrix (barrier and atomic) from the small
    # second program. These reject without pausing mid-WG, then the released
    # workload finishes with exact emulator-matching output.
    if os.path.exists(NEG_SRC):
        neg_image = assemble_image(build, NEG_SRC, "preempt_ckpt_neg")
        neg_prog = assembler.assemble_file(NEG_SRC)
        neg_golden = {}
        for nm, entry, grid, block, out in (
                ("barrier", 0x000, 1, 64, 0x2400),
                ("atomic", 0x400, 1, 32, 0x2500)):
            m = bytearray(0x6000)
            r = emu.run(neg_prog, grid=(grid, 1, 1), block=(block, 1, 1),
                        memory=m, entry=entry)
            if not r.ok:
                raise SystemExit(f"FAIL emulator {nm}: {r.fault}")
            neg_golden[nm.replace("reject_", "")] = bytes(m[out:out + grid * block * 4])
        neg_specs = (
            ("reject_barrier", 0x000, 1, 64, 0x2400, 2,
             lambda sc: sc.cycles(300), None),
            ("reject_atomic", 0x400, 1, 32, 0x2500, 1,
             lambda sc: sc.wait_ge(PERF_CU_MEM_INSTS, 0xFFFFFFFF, 1),
             32),
        )
        for nm, entry, grid, block, out, code, setup, lat in neg_specs:
            sc = Script()
            put_dispatch_desc(sc, DESC_A, grid, block, entry)
            put_ring(sc, RING_A, DESC_A, 0xA1)
            sc.w(A2F_CTL, 1)
            config_a2f_ctx(sc, 0, SPILL_A, SPILL_SIZE)
            config_ctx(sc, 0, RING_A, 0xA1, 3)
            sc.w(CP_CTX_SEL, 0)
            sc.w(CP_CTX_ENABLE, 1)
            sc.w(CP_CTX_TAIL, 0x20)
            sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 1)
            setup(sc)
            sc.w(CP_CTX_PREEMPT, 1)
            sc.wait_ge(A2F_REJECTS, 0xFFFFFFFF, 1)
            sc.read(A2F_REJECTS)
            sc.read(A2F_FAULT)
            sc.read(A2F_CHECKPOINTS)
            sc.read(CP_CTX_PREEMPT_STATUS)
            # Release the request and let the unsupported workload finish.
            sc.w(CP_CTX_PREEMPT, 0)
            sc.wait_eq(CP_CTX_HEAD, 0xFFFFFFFF, 0x20)
            sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1)
            sc.lines.append("E")
            scr = os.path.join(build, nm + ".script")
            open(scr, "w", encoding="utf-8").write(sc.text())
            res = run_sim(args.sim, neg_image, scr,
                          os.path.join(build, nm + ".out"), args.max_cycles,
                          out, grid * block * 4, lat)
            check_outputs(nm, res["dump"], out, neg_golden[nm.replace("reject_", "")], out, out)
            r = res["regs"]
            if ((r.get(A2F_FAULT, 0) & 0xFF) != code or
                    r.get(A2F_REJECTS) != 1 or
                    r.get(A2F_CHECKPOINTS, 0) != 0):
                raise SystemExit(
                    f"FAIL {nm}: rejects={r.get(A2F_REJECTS)} "
                    f"fault={r.get(A2F_FAULT)} want {code}")
            st = r.get(CP_CTX_PREEMPT_STATUS, 0)
            if (st & 0x10) != 0:
                raise SystemExit(f"FAIL {nm}: mid-WG pause on unsupported state")
            print(f"PASS reject {nm}: code={code} recovered cycles={res['cycles']}")

    # Negative texture / texture-gradient rejection (codes 3 and 4). The
    # released workload output is compared against an uninterrupted reference
    # run of the same descriptor/kernel.
    if os.path.exists(NEG_SRC):
        def write_tex_desc(sc: Script, base: int) -> None:
            words = [0x1400, 0, 8, 8, 32, 0, 0, 0, 0, 0, 0, 0]
            for i, val in enumerate(words):
                sc.s(base + 4 * i, val)

        for nm, entry, code in (("reject_tex", 0x800, 3),
                                ("reject_tex_grad", 0xA00, 4)):
            out = 0x2600 if entry == 0x800 else 0x2800
            # Reference: same kernel/descriptor, no preemption.
            sc = Script()
            write_tex_desc(sc, 0x1000)
            write_tex_desc(sc, 0x1100)
            put_dispatch_desc(sc, DESC_A, 1, 32, entry)
            put_ring(sc, RING_A, DESC_A, 0xA1)
            config_ctx(sc, 0, RING_A, 0xA1, 3)
            sc.w(CP_CTX_SEL, 0)
            sc.w(CP_CTX_ENABLE, 1)
            sc.w(CP_CTX_TAIL, 0x20)
            sc.wait_eq(CP_CTX_HEAD, 0xFFFFFFFF, 0x20)
            sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1)
            sc.lines.append("E")
            scr = os.path.join(build, nm + "_ref.script")
            open(scr, "w", encoding="utf-8").write(sc.text())
            ref = run_sim(args.sim, neg_image, scr,
                          os.path.join(build, nm + "_ref.out"),
                          args.max_cycles, out, 0x200, 32)
            # Preempt while the TEX/TEX.GRAD unit is active; expect rejection
            # and then a clean completed output.
            sc = Script()
            write_tex_desc(sc, 0x1000)
            write_tex_desc(sc, 0x1100)
            put_dispatch_desc(sc, DESC_A, 1, 32, entry)
            put_ring(sc, RING_A, DESC_A, 0xA1)
            sc.w(A2F_CTL, 1)
            config_a2f_ctx(sc, 0, SPILL_A, SPILL_SIZE)
            config_ctx(sc, 0, RING_A, 0xA1, 3)
            sc.w(CP_CTX_SEL, 0)
            sc.w(CP_CTX_ENABLE, 1)
            sc.w(CP_CTX_TAIL, 0x20)
            sc.wait_ge(CP_CTX_WG_PROGRESS, 0xFFFFFFFF, 1)
            sc.wait_ge(PERF_CU_TEX_INSTS, 0xFFFFFFFF, 1)
            sc.w(CP_CTX_PREEMPT, 1)
            sc.wait_ge(A2F_REJECTS, 0xFFFFFFFF, 1)
            sc.read(A2F_REJECTS)
            sc.read(A2F_FAULT)
            sc.read(A2F_CHECKPOINTS)
            sc.read(CP_CTX_PREEMPT_STATUS)
            sc.w(CP_CTX_PREEMPT, 0)
            sc.wait_eq(CP_CTX_HEAD, 0xFFFFFFFF, 0x20)
            sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA1)
            sc.lines.append("E")
            scr = os.path.join(build, nm + ".script")
            open(scr, "w", encoding="utf-8").write(sc.text())
            res = run_sim(args.sim, neg_image, scr,
                          os.path.join(build, nm + ".out"), args.max_cycles,
                          out, 0x200, 32)
            if res["dump"] != ref["dump"]:
                raise SystemExit(f"FAIL {nm}: released output differs from reference")
            r = res["regs"]
            if ((r.get(A2F_FAULT, 0) & 0xFF) != code or
                    r.get(A2F_REJECTS) != 1 or
                    r.get(A2F_CHECKPOINTS, 0) != 0):
                raise SystemExit(
                    f"FAIL {nm}: rejects={r.get(A2F_REJECTS)} "
                    f"fault={r.get(A2F_FAULT)} want {code}")
            if r.get(CP_CTX_PREEMPT_STATUS, 0) & 0x10:
                raise SystemExit(f"FAIL {nm}: mid-WG pause on unsupported state")
            print(f"PASS reject {nm}: code={code} recovered cycles={res['cycles']}")

    print("PASS A2f mid-workgroup checkpoint/restore RTL tests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
