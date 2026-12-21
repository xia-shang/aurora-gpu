#!/usr/bin/env python3
"""G4.4.4a bounded cross-engine coherent I/O invalidation/fence full-RTL test.

Runs the opt-in ``AURORA_COH_IO=1`` AuroraTop simulator and exercises the
``COH_IO_*`` host window (``0x25a0..0x25ff``) with the real wired
CP/CU/MCU/DMA participants:

* capability/reset, disabled-doorbell and malformed/unsupported
  command/master/domain loud rejection;
* an async kernel that caches a stale flag/data line in the CU L1D and leaves
  a dirty phase-1 line in the L2: a FLUSH command writes the dirty L2 line to
  the backing store before participant acks, a host coherent store updates
  the flag/data without touching the L1D, and an INVALIDATE broadcast to the
  CU drops the stale L1D line so the kernel observes the new data and
  completes (byte-exact dump);
* a separate no-CU-invalidation run proving the same stale L1D line blocks
  the kernel until the simulator bound (CU ack counter unchanged);
* literal per-domain stale-epoch suppression with zero traffic/counters;
* a FENCE command with sequence publication in ``FENCE_ACK``;
* ordered acknowledgements while a real delay kernel keeps the CU busy: CP
  acks, the coordinator parks on active master CU with CU/MCU/DMA ack
  counters unchanged, then completes after the kernel retires;
* timeout/retry recovery under CTL hold-ack and a terminal exhausted fault
  with precise LAST_FAULT/LAST_COMPLETION/EPOCH counters and IRQ W1C.

On a default build (``CAP`` bit0 clear) the script verifies every window
word reads zero, writes are ignored and exits PASS. Exit 77 when the
simulator is absent.

    python3 tests/run_coh_io_sim.py --sim build/obj_dir_cohio/aurora_sim
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from aurora_asm import assembler  # noqa: E402
import run_gfxvm_sim as gfxvm  # noqa: E402

COH_IO_BASE = 0x25A0
COH_IO_CAP = 0x25A0
COH_IO_CTL = 0x25A4
COH_IO_DOORBELL = 0x25A8
COH_IO_DESC = 0x25AC
COH_IO_TIMEOUT = 0x25B0
COH_IO_FENCE_SEQ = 0x25B4
COH_IO_FENCE_ACK = 0x25B8
COH_IO_STATUS = 0x25BC
COH_IO_QUEUE_COUNT = 0x25C0
COH_IO_QUEUE_SEQ = 0x25C4
COH_IO_COMPLETED = 0x25C8
COH_IO_INVALIDATES = 0x25CC
COH_IO_FLUSHES = 0x25D0
COH_IO_FENCES = 0x25D4
COH_IO_ACK_CP = 0x25D8
COH_IO_ACK_CU = 0x25DC
COH_IO_ACK_MCU = 0x25E0
COH_IO_ACK_DMA = 0x25E4
COH_IO_TIMEOUTS = 0x25E8
COH_IO_FAULTS = 0x25EC
COH_IO_LAST_FAULT = 0x25F0
COH_IO_LAST_COMPLETION = 0x25F4
COH_IO_EPOCH = 0x25F8
COH_IO_IRQ = 0x25FC
COH_IO_END = 0x2600
COH_IO_CAP_VALUE = 0x010F04FF

ALL_WORDS = list(range(COH_IO_CAP, COH_IO_END, 4))

DATA_ADDR = 0x1000
FLAG_ADDR = 0x1040
OUT_ADDR = 0x1080
DELAY_OUT = 0x10C0

CMD_INVALIDATE, CMD_FLUSH, CMD_FENCE = 0, 1, 2
MST_CP, MST_CU, MST_MCU, MST_DMA = 0x1, 0x2, 0x4, 0x8
MST_ALL = 0xF

MAIN_KERNEL = """
    .text
    .kernel coh_io_spin
    MOV R2, 0x1000
    MOV R3, 0
    LDG R4, [R2]
    MOV R6, 0x1080
    MOV R7, 0
    LDG R8, [R6]
    STG [R6], R4
    MOV R10, 0x1040
    MOV R11, 0
spin:
    LDG R12, [R10]
    SETP.EQ P0, R12, R0
    @P0 BRA spin
    LDG R14, [R2]
    STG [R6], R14
    EXIT
"""

DELAY_KERNEL = """
    .text
    .kernel coh_io_delay
    MOV R1, 400
    MOV R2, 0
loop:
    IADD R2, R2, R1
    IADD R1, R1, -1
    SETP.GT P0, R1, R0
    @P0 BRA loop
    MOV R6, 0x10c0
    MOV R7, 0
    STG [R6], R2
    EXIT
"""


def desc_word(cmd: int, domain: int, epoch: int, mask: int,
              reserved_hi: int = 0, reserved_lo: int = 0) -> int:
    return ((cmd & 3) | ((domain & 0xF) << 2) |
            ((reserved_lo & 3) << 6) | ((epoch & 0xFF) << 8) |
            ((mask & 0xFF) << 16) | ((reserved_hi & 0xFF) << 24))


def issue(sc: gfxvm.Script, cmd: int, domain: int, epoch: int, mask: int,
          *, fence: int = 0, timeout: int = 0xFFFF, retries: int = 0) -> None:
    sc.w(COH_IO_FENCE_SEQ, fence)
    sc.w(COH_IO_TIMEOUT, (timeout & 0xFFFF) | ((retries & 0xF) << 16))
    sc.w(COH_IO_DESC, desc_word(cmd, domain, epoch, mask))
    sc.w(COH_IO_DOORBELL, 1)


def build_image(path: str) -> None:
    img = bytearray(0x2000)
    main = assembler.assemble(MAIN_KERNEL)
    main.write_image(img)
    delay = assembler.assemble(DELAY_KERNEL)
    code = delay.to_bin()
    assert len(code) <= 0x800
    img[0x800:0x800 + len(code)] = code
    with open(path, "wb") as f:
        f.write(img)


def write_probe_script(path: str, *, writes: bool) -> None:
    lines: list[str] = []
    if writes:
        lines += [
            f"W 0x{COH_IO_CTL:x} 0x7",
            f"W 0x{COH_IO_DESC:x} 0xffffffff",
            f"W 0x{COH_IO_TIMEOUT:x} 0xffffffff",
            f"W 0x{COH_IO_FENCE_SEQ:x} 0x12345678",
            f"W 0x{COH_IO_DOORBELL:x} 0x1",
            f"W 0x{COH_IO_IRQ:x} 0x3",
        ]
    for addr in ALL_WORDS:
        lines.append(f"RG 0x{addr:x}")
    lines.append("E")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def build_functional_script(out_dir: str, paths: dict) -> tuple[gfxvm.Script, int]:
    sc = gfxvm.Script()
    completed = 0
    # Reset/window values and disabled doorbell reject.
    sc.read("cap", COH_IO_CAP)
    sc.read("ctl_reset", COH_IO_CTL)
    sc.read("status_reset", COH_IO_STATUS)
    sc.read("faults_reset", COH_IO_FAULTS)
    sc.w(COH_IO_DESC, desc_word(CMD_INVALIDATE, 0, 1, MST_ALL))
    sc.w(COH_IO_DOORBELL, 1)
    sc.read("faults_disabled", COH_IO_FAULTS)
    sc.read("last_fault_disabled", COH_IO_LAST_FAULT)
    sc.w(COH_IO_IRQ, 3 | (1 << 8) | (1 << 9))
    sc.w(COH_IO_CTL, 5)  # enable + IRQ enable

    # Main stale-line / write visibility kernel.
    sc.s(DATA_ADDR, 0x11111111)
    sc.s(FLAG_ADDR, 0)
    sc.s(OUT_ADDR, 0)
    sc.s(DELAY_OUT, 0)
    sc.lines.append("LA 0x0 1 1 0x0 0x0")
    sc.lines.append("C 1200")
    sc.dump(OUT_ADDR, 4, "pre_flush.bin", paths)
    # FLUSH (CP|MCU|DMA, no CU): write dirty L2 phase-1 line back to backing.
    issue(sc, CMD_FLUSH, 0, 1, MST_CP | MST_MCU | MST_DMA)
    completed += 1
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.dump(OUT_ADDR, 4, "post_flush.bin", paths)
    sc.read("flush_completed", COH_IO_COMPLETED)
    sc.read("flush_flushes", COH_IO_FLUSHES)
    sc.read("flush_ack_cp", COH_IO_ACK_CP)
    sc.read("flush_ack_cu", COH_IO_ACK_CU)
    sc.read("flush_ack_mcu", COH_IO_ACK_MCU)
    sc.read("flush_ack_dma", COH_IO_ACK_DMA)
    sc.read("flush_lastcomp", COH_IO_LAST_COMPLETION)
    sc.read("flush_epoch", COH_IO_EPOCH)

    # Host coherent stores update backing and L2 but leave the CU L1D stale.
    sc.s(DATA_ADDR, 0x22222222)
    sc.s(FLAG_ADDR, 1)
    issue(sc, CMD_INVALIDATE, 0, 2, MST_ALL)
    completed += 1
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.wait_eq(0x0008, 0x6, 0x2, 400000)  # kernel done, no fault
    sc.dump(0x1000, 0x200, "kernel_out.bin", paths)
    sc.read("inv_completed", COH_IO_COMPLETED)
    sc.read("inv_invalidates", COH_IO_INVALIDATES)
    sc.read("inv_flushes", COH_IO_FLUSHES)
    sc.read("inv_ack_cp", COH_IO_ACK_CP)
    sc.read("inv_ack_cu", COH_IO_ACK_CU)
    sc.read("inv_ack_mcu", COH_IO_ACK_MCU)
    sc.read("inv_ack_dma", COH_IO_ACK_DMA)
    sc.read("inv_lastcomp", COH_IO_LAST_COMPLETION)
    sc.read("inv_epoch", COH_IO_EPOCH)
    sc.read("inv_status", COH_IO_STATUS)
    sc.w(COH_IO_IRQ, 3 | (1 << 8) | (1 << 9))

    # Unsupported command/master/domain reject loudly without queue movement.
    sc.read("neg_tail_pre", COH_IO_QUEUE_SEQ)
    sc.read("neg_faults_pre", COH_IO_FAULTS)
    for bad, name in (
        (desc_word(3, 0, 1, MST_ALL), "cmd"),
        (desc_word(CMD_INVALIDATE, 0, 1, 0x10), "master"),
        (desc_word(CMD_INVALIDATE, 4, 1, MST_ALL), "domain"),
        (desc_word(CMD_INVALIDATE, 0, 1, MST_ALL, reserved_hi=1), "rsvd"),
    ):
        sc.w(COH_IO_DESC, bad)
        sc.w(COH_IO_DOORBELL, 1)
        sc.read(f"neg_last_{name}", COH_IO_LAST_FAULT)
    sc.read("neg_tail_post", COH_IO_QUEUE_SEQ)
    sc.read("neg_faults_post", COH_IO_FAULTS)
    sc.w(COH_IO_IRQ, 3 | (1 << 8) | (1 << 9))

    # Literal stale epoch (domain 0 already at applied epoch 2): no traffic,
    # no command-counter change, completion record flagged stale.
    issue(sc, CMD_INVALIDATE, 0, 2, MST_ALL)
    completed += 1
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("stale_invalidates", COH_IO_INVALIDATES)
    sc.read("stale_ack_cp", COH_IO_ACK_CP)
    sc.read("stale_lastcomp", COH_IO_LAST_COMPLETION)
    sc.read("stale_epoch", COH_IO_EPOCH)
    sc.w(COH_IO_IRQ, 3 | (1 << 8) | (1 << 9))

    # FENCE publishes its captured sequence after L2 flush + all acks.
    issue(sc, CMD_FENCE, 0, 5, MST_ALL, fence=0xCAFEBABE)
    completed += 1
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("fence_fences", COH_IO_FENCES)
    sc.read("fence_ack", COH_IO_FENCE_ACK)
    sc.read("fence_completed", COH_IO_COMPLETED)
    sc.read("fence_ack_cp", COH_IO_ACK_CP)
    sc.read("fence_ack_cu", COH_IO_ACK_CU)
    sc.read("fence_ack_mcu", COH_IO_ACK_MCU)
    sc.read("fence_ack_dma", COH_IO_ACK_DMA)
    sc.read("fence_lastcomp", COH_IO_LAST_COMPLETION)
    sc.w(COH_IO_IRQ, 3 | (1 << 8) | (1 << 9))

    # Ordered acknowledgement while the CU is busy: CP acks first, the
    # coordinator parks on CU and MCU/DMA remain untouched until the delay
    # kernel retires.
    sc.lines.append("LA 0x800 1 1 0x0 0x0")
    sc.lines.append("C 40")
    issue(sc, CMD_INVALIDATE, 1, 1, MST_ALL, timeout=60000, retries=0)
    sc.lines.append("C 80")
    sc.read("stall_status", COH_IO_STATUS)
    sc.read("stall_completed", COH_IO_COMPLETED)
    sc.read("stall_invalidates", COH_IO_INVALIDATES)
    sc.read("stall_ack_cp", COH_IO_ACK_CP)
    sc.read("stall_ack_cu", COH_IO_ACK_CU)
    sc.read("stall_ack_mcu", COH_IO_ACK_MCU)
    sc.read("stall_ack_dma", COH_IO_ACK_DMA)
    sc.wait_eq(0x0008, 0x6, 0x2, 400000)
    completed += 1
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("ordered_completed", COH_IO_COMPLETED)
    sc.read("ordered_ack_cp", COH_IO_ACK_CP)
    sc.read("ordered_ack_cu", COH_IO_ACK_CU)
    sc.read("ordered_ack_mcu", COH_IO_ACK_MCU)
    sc.read("ordered_ack_dma", COH_IO_ACK_DMA)
    sc.read("ordered_invalidates", COH_IO_INVALIDATES)
    sc.read("ordered_lastcomp", COH_IO_LAST_COMPLETION)
    sc.w(COH_IO_IRQ, 3 | (1 << 8) | (1 << 9))

    # Timeout/retry recovery with CTL hold-ack: the first CP ack is withheld,
    # timeout records nonterminal code 6/master 1/attempt 1 and the retry
    # completes cleanly after release.
    sc.w(COH_IO_CTL, 7)  # enable + hold + IRQ enable
    issue(sc, CMD_INVALIDATE, 2, 1, MST_CP, timeout=24, retries=1)
    sc.wait_ge(COH_IO_TIMEOUTS, 0xFFFFFFFF, 1, 400000)
    # Release hold immediately so the retried CP dispatch sees an open gate;
    # the timeout event and fault record remain latched for the reads below.
    sc.w(COH_IO_CTL, 5)
    completed += 1
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("retry_last_fault", COH_IO_LAST_FAULT)
    sc.read("retry_timeouts", COH_IO_TIMEOUTS)
    sc.read("retry_faults", COH_IO_FAULTS)
    sc.read("retry_invalidates", COH_IO_INVALIDATES)
    sc.read("retry_ack_cp", COH_IO_ACK_CP)
    sc.read("retry_lastcomp", COH_IO_LAST_COMPLETION)
    sc.read("retry_epoch", COH_IO_EPOCH)
    sc.w(COH_IO_IRQ, 3 | (1 << 8) | (1 << 9))

    # Retry-exhausted terminal fault while hold is active.
    sc.w(COH_IO_CTL, 7)
    issue(sc, CMD_INVALIDATE, 3, 1, MST_CP, timeout=4, retries=0)
    completed += 1
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("term_last_fault", COH_IO_LAST_FAULT)
    sc.read("term_lastcomp", COH_IO_LAST_COMPLETION)
    sc.read("term_epoch", COH_IO_EPOCH)
    sc.read("term_invalidates", COH_IO_INVALIDATES)
    sc.read("term_ack_cp", COH_IO_ACK_CP)
    sc.read("term_timeouts", COH_IO_TIMEOUTS)
    sc.read("term_faults", COH_IO_FAULTS)
    sc.read("term_completed", COH_IO_COMPLETED)
    sc.read("term_status_irq", COH_IO_STATUS)
    sc.read("term_irq_before", COH_IO_IRQ)
    sc.w(COH_IO_IRQ, 3 | (1 << 8) | (1 << 9))
    sc.read("term_status_irq_cleared", COH_IO_STATUS)
    sc.read("term_irq_after", COH_IO_IRQ)
    sc.w(COH_IO_CTL, 5)
    sc.lines.append("E")
    return sc, completed


def build_stale_negative_script(out_dir: str) -> gfxvm.Script:
    sc = gfxvm.Script()
    sc.s(DATA_ADDR, 0xAAAA0001)
    sc.s(FLAG_ADDR, 0)
    sc.s(OUT_ADDR, 0)
    sc.s(DELAY_OUT, 0)
    sc.w(COH_IO_IRQ, 3 | (1 << 8) | (1 << 9))
    sc.w(COH_IO_CTL, 5)
    sc.lines.append("LA 0x0 1 1 0x0 0x0")
    sc.lines.append("C 1200")
    sc.s(DATA_ADDR, 0xBBBB0002)
    sc.s(FLAG_ADDR, 1)
    # Deliberately omit the CU participant: the cached stale L1D line must
    # survive and the spinning kernel must stay running.
    issue(sc, CMD_INVALIDATE, 0, 1, MST_CP | MST_MCU | MST_DMA)
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, 1, 400000)
    sc.lines.append("C 800")
    sc.read("neg_status", 0x0008)
    sc.read("neg_completed", COH_IO_COMPLETED)
    sc.read("neg_invalidates", COH_IO_INVALIDATES)
    sc.read("neg_ack_cp", COH_IO_ACK_CP)
    sc.read("neg_ack_cu", COH_IO_ACK_CU)
    sc.read("neg_ack_mcu", COH_IO_ACK_MCU)
    sc.read("neg_ack_dma", COH_IO_ACK_DMA)
    sc.read("neg_cap", COH_IO_CAP)
    sc.lines.append("E")
    return sc


def run_sim(sim: str, image: str, script: str, max_cycles: int) -> tuple[int, str]:
    proc = subprocess.run(
        [sim, "--image", image, "--script", script,
         "--max-cycles", str(max_cycles), "--quiet"],
        cwd=ROOT, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def parse_reads(out: str, names: list[str]) -> dict[str, int]:
    vals = [int(v, 16) for _a, v in gfxvm.REG_RE.findall(out)]
    if len(vals) != len(names):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL expected {len(names)} RG reads, got {len(vals)}")
    return dict(zip(names, vals))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build", "obj_dir_cohio",
                                   "aurora_sim")))
    ap.add_argument("--max-cycles", type=int, default=2000000)
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        if args.skip_if_missing:
            print(f"SKIP: simulator not available at {args.sim}")
            return 77
        raise SystemExit(f"simulator not available at {args.sim}")

    out_dir = os.path.join(ROOT, "build", "coh_io_sim")
    os.makedirs(out_dir, exist_ok=True)
    image = os.path.join(out_dir, "coh_io.img")
    build_image(image)

    # 1. Reset probe on every build. Default builds must read all zero; the
    # opt-in build must expose the capability and reset status.
    probe = os.path.join(out_dir, "reset_probe.script")
    write_probe_script(probe, writes=False)
    names = list(ALL_WORDS)
    rc, out = run_sim(args.sim, image, probe, 20000)
    if rc != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL reset probe exited {rc}")
    regs = parse_reads(out, [f"p{a:x}" for a in ALL_WORDS])
    reset_vals = [regs[f"p{a:x}"] for a in ALL_WORDS]
    cap = reset_vals[0]
    if (cap & 1) == 0:
        if any(reset_vals):
            raise SystemExit(f"FAIL default window reset reads nonzero: {reset_vals}")
        # Default-zero host-window write test: writes must be ignored.
        probe_w = os.path.join(out_dir, "write_probe.script")
        write_probe_script(probe_w, writes=True)
        rc, out = run_sim(args.sim, image, probe_w, 20000)
        if rc != 0:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL write probe exited {rc}")
        regs = parse_reads(out, [f"p{a:x}" for a in ALL_WORDS])
        written = [regs[f"p{a:x}"] for a in ALL_WORDS]
        if any(written):
            raise SystemExit(f"FAIL default host window not zero after writes: {written}")
        print("PASS coh_io_rtl: feature absent in this build; "
              f"{len(written)} window words read zero and writes are ignored")
        return 0

    if cap != COH_IO_CAP_VALUE:
        raise SystemExit(f"FAIL cap {cap:#x} != {COH_IO_CAP_VALUE:#x}")
    expect_reset = {a: 0 for a in ALL_WORDS}
    expect_reset[COH_IO_CAP] = COH_IO_CAP_VALUE
    expect_reset[COH_IO_STATUS] = 0x4
    for a in ALL_WORDS:
        if reset_vals[ALL_WORDS.index(a)] != expect_reset[a]:
            raise SystemExit(
                f"FAIL reset word 0x{a:x}=0x{reset_vals[ALL_WORDS.index(a)]:x} "
                f"want 0x{expect_reset[a]:x}")

    # 2. Full ordered/visibility/timeout differential.
    paths: dict[str, str] = {"out_dir": out_dir}
    sc, completed = build_functional_script(out_dir, paths)
    script_path = os.path.join(out_dir, "functional.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    rc, out = run_sim(args.sim, image, script_path, args.max_cycles)
    if rc != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL functional simulator exited {rc}")
    regs = parse_reads(out, [name for name, _addr in sc.reads])

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    def readf(name: str) -> bytes:
        return open(paths[name], "rb").read()

    def u32(data: bytes, addr: int = 0) -> int:
        return struct.unpack_from("<I", data, addr)[0]

    # Reset/disabled.
    need(regs["cap"] == COH_IO_CAP_VALUE, f"cap {regs['cap']:#x}")
    need(regs["ctl_reset"] == 0, "CTL reset")
    need(regs["status_reset"] == 0x4, f"STATUS reset {regs['status_reset']:#x}")
    need(regs["faults_reset"] == 0, "faults reset")
    need(regs["faults_disabled"] == 1, "disabled doorbell fault")
    need((regs["last_fault_disabled"] & 0xFF) == 2 and
         ((regs["last_fault_disabled"] >> 26) & 1) == 1,
         f"disabled fault fields {regs['last_fault_disabled']:#x}")

    # FLUSH writeback visibility and ordered acks (mask CP|MCU|DMA).
    need(u32(readf("pre_flush.bin")) == 0,
         f"pre-flush backing output not clean: {readf('pre_flush.bin').hex()}")
    need(u32(readf("post_flush.bin")) == 0x11111111,
         f"FLUSH did not write back dirty L2 line: {readf('post_flush.bin').hex()}")
    need(regs["flush_completed"] == 1, "flush completed count")
    need(regs["flush_flushes"] == 1, "flush counter")
    need(regs["flush_ack_cp"] == 1 and regs["flush_ack_cu"] == 0 and
         regs["flush_ack_mcu"] == 1 and regs["flush_ack_dma"] == 1,
         f"flush ack counters {regs['flush_ack_cp']}/{regs['flush_ack_cu']}/"
         f"{regs['flush_ack_mcu']}/{regs['flush_ack_dma']}")
    need((regs["flush_lastcomp"] & 0xFF) == 0 and
         ((regs["flush_lastcomp"] >> 8) & 3) == CMD_FLUSH and
         ((regs["flush_lastcomp"] >> 10) & 0xF) == 0 and
         ((regs["flush_lastcomp"] >> 21) & 0xFF) == 1,
         f"flush completion {regs['flush_lastcomp']:#x}")
    need((regs["flush_epoch"] & 0xFF) == 1, f"flush epoch {regs['flush_epoch']:#x}")

    # Stale-line invalidation: phase-1 old, phase-2 new after CU flush.
    out_bytes = readf("kernel_out.bin")
    need(out_bytes[0x80:0x84] == struct.pack("<I", 0x22222222),
         "phase-2 output did not observe host-written new data through CU invalidation")
    need(u32(out_bytes, DATA_ADDR - 0x1000) == 0x22222222 and
         u32(out_bytes, FLAG_ADDR - 0x1000) == 1,
         "host-written data/flag values not visible in dumped window")
    need(regs["inv_completed"] == 2, "invalidate completed")
    need(regs["inv_invalidates"] == 1 and regs["inv_flushes"] == 1,
         "invalidate/flush counters")
    need(regs["inv_ack_cp"] == 2 and regs["inv_ack_cu"] == 1 and
         regs["inv_ack_mcu"] == 2 and regs["inv_ack_dma"] == 2,
         f"invalidate ack counters {regs['inv_ack_cp']}/{regs['inv_ack_cu']}/"
         f"{regs['inv_ack_mcu']}/{regs['inv_ack_dma']}")
    need((regs["inv_lastcomp"] & 0xFF) == 1 and
         ((regs["inv_lastcomp"] >> 8) & 3) == CMD_INVALIDATE and
         ((regs["inv_lastcomp"] >> 21) & 0xFF) == 2,
         f"invalidate completion {regs['inv_lastcomp']:#x}")
    need((regs["inv_epoch"] & 0xFFFF) == 0x0202,
         f"invalidate epoch {regs['inv_epoch']:#x}")
    need((regs["inv_status"] & 0x45) == 0x45,
         f"invalidate status {regs['inv_status']:#x}")

    # Negative matrix.
    need(regs["neg_tail_pre"] == regs["neg_tail_post"], "bad desc advanced queue")
    need(regs["neg_faults_post"] == regs["neg_faults_pre"] + 4,
         f"negative fault delta {regs['neg_faults_post']} vs "
         f"{regs['neg_faults_pre']}")
    for key, code in (("cmd", 4), ("master", 5), ("domain", 8), ("rsvd", 1)):
        lf = regs[f"neg_last_{key}"]
        need((lf & 0xFF) == code and ((lf >> 26) & 1) == 1,
             f"negative {key} last_fault {lf:#x}")

    # Stale epoch: zero traffic and unchanged command/ack counters.
    need(regs["stale_invalidates"] == 1 and regs["stale_ack_cp"] == 2,
         "stale epoch emitted traffic or changed counters")
    need(((regs["stale_lastcomp"] >> 14) & 1) == 1 and
         ((regs["stale_lastcomp"] >> 10) & 0xF) == 0 and
         ((regs["stale_lastcomp"] & 0xFF) == 2),
         f"stale completion {regs['stale_lastcomp']:#x}")
    need((regs["stale_epoch"] & 0xFF) == 2 and
         ((regs["stale_epoch"] >> 16) & 0xFF) == 1,
         f"stale epoch/count {regs['stale_epoch']:#x}")

    # FENCE sequence and ack counters.
    need(regs["fence_fences"] == 1 and regs["fence_ack"] == 0xCAFEBABE,
         f"fence ack {regs['fence_ack']:#x}")
    need(regs["fence_completed"] == 4, "fence completed")
    need(regs["fence_ack_cp"] == 3 and regs["fence_ack_cu"] == 2 and
         regs["fence_ack_mcu"] == 3 and regs["fence_ack_dma"] == 3,
         "fence ack counters")
    need((regs["fence_lastcomp"] & 0xFF) == 3 and
         ((regs["fence_lastcomp"] >> 8) & 3) == CMD_FENCE and
         ((regs["fence_lastcomp"] >> 21) & 0xFF) == 5,
         f"fence completion {regs['fence_lastcomp']:#x}")

    # Ordered ack stall: active master = CU (id 2), CP acked, rest pending.
    st = regs["stall_status"]
    need((st & 0x2) != 0 and ((st >> 8) & 0xF) == 2,
         f"stall status busy/active-master {st:#x}")
    need(regs["stall_completed"] == 4 and regs["stall_invalidates"] == 1,
         "stalled command completed early")
    need(regs["stall_ack_cp"] == 4 and regs["stall_ack_cu"] == 2 and
         regs["stall_ack_mcu"] == 3 and regs["stall_ack_dma"] == 3,
         f"stall ack ordering {regs['stall_ack_cp']}/{regs['stall_ack_cu']}/"
         f"{regs['stall_ack_mcu']}/{regs['stall_ack_dma']}")
    need(regs["ordered_completed"] == 5 and regs["ordered_invalidates"] == 2,
         "ordered command completion")
    need(regs["ordered_ack_cp"] == 4 and regs["ordered_ack_cu"] == 3 and
         regs["ordered_ack_mcu"] == 4 and regs["ordered_ack_dma"] == 4,
         "ordered final ack counters")
    need((regs["ordered_lastcomp"] & 0xFF) == 4 and
         ((regs["ordered_lastcomp"] >> 10) & 0xF) == 1 and
         ((regs["ordered_lastcomp"] >> 21) & 0xFF) == 1,
         f"ordered completion {regs['ordered_lastcomp']:#x}")

    # Timeout/retry evidence and clean recovery.
    lf = regs["retry_last_fault"]
    need((lf & 0xFF) == 6 and ((lf >> 16) & 0xF) == 1 and
         ((lf >> 26) & 1) == 0 and ((lf >> 27) & 0x1F) == 1,
         f"retry timeout fault {lf:#x}")
    need(regs["retry_timeouts"] == 1 and regs["retry_faults"] == 6,
         f"retry timeout/fault counts {regs['retry_timeouts']}/"
         f"{regs['retry_faults']}")
    need(regs["retry_invalidates"] == 3 and regs["retry_ack_cp"] == 5,
         "retry did not apply/ack once")
    need(((regs["retry_lastcomp"] >> 15) & 1) == 0 and
         ((regs["retry_lastcomp"] >> 17) & 0xF) == 1,
         f"retry completion {regs['retry_lastcomp']:#x}")
    need((regs["retry_epoch"] & 0xFF) == 5 and
         ((regs["retry_epoch"] >> 24) & 0xFF) == 1,
         f"retry epoch/total {regs['retry_epoch']:#x}")

    # Terminal exhausted fault, IRQ and W1C.
    lf = regs["term_last_fault"]
    need((lf & 0xFF) == 7 and ((lf >> 16) & 0xF) == 1 and
         ((lf >> 20) & 0xF) == 3 and ((lf >> 26) & 1) == 1 and
         ((lf >> 27) & 0x1F) == 1,
         f"terminal last_fault {lf:#x}")
    need(((regs["term_lastcomp"] >> 15) & 1) == 1 and
         ((regs["term_lastcomp"] >> 16) & 1) == 1 and
         ((regs["term_lastcomp"] >> 10) & 0xF) == 3,
         f"terminal lastcomp {regs['term_lastcomp']:#x}")
    need(regs["term_invalidates"] == 3 and regs["term_ack_cp"] == 5,
         "terminal fault mutated applied counters")
    need(regs["term_timeouts"] == 2 and regs["term_faults"] == 7,
         f"terminal timeout/fault counts {regs['term_timeouts']}/"
         f"{regs['term_faults']}")
    need(regs["term_completed"] == 7, "terminal completed count")
    need((regs["term_epoch"] & 0xFF) == 5 and
         ((regs["term_epoch"] >> 24) & 0xFF) == 1,
         f"terminal epoch {regs['term_epoch']:#x}")
    need((regs["term_status_irq"] & 0x40) != 0 and
         ((regs["term_status_irq"] >> 5) & 1) == 1,
         f"terminal status irq {regs['term_status_irq']:#x}")
    need(((regs["term_irq_before"] >> 8) & 3) == 2,
         f"terminal IRQ pending {regs['term_irq_before']:#x}")
    need((regs["term_status_irq_cleared"] & 0x40) == 0 and
         regs["term_irq_after"] == 3,
         f"terminal IRQ W1C {regs['term_status_irq_cleared']:#x}/"
         f"{regs['term_irq_after']:#x}")

    # 3. Stale-line negative run: omitting CU from the participant mask
    # leaves the cached stale flag line and the kernel spinning.
    neg_sc = build_stale_negative_script(out_dir)
    neg_path = os.path.join(out_dir, "stale_negative.script")
    with open(neg_path, "w", encoding="utf-8") as f:
        f.write(neg_sc.text())
    rc, out_neg = run_sim(args.sim, image, neg_path, args.max_cycles)
    if rc != 0:
        sys.stderr.write(out_neg)
        raise SystemExit(f"FAIL stale-negative simulator exited {rc}")
    neg = parse_reads(out_neg, [name for name, _addr in neg_sc.reads])
    need((neg["neg_status"] & 0x2) == 0,
         f"kernel completed without CU invalidation: status {neg['neg_status']:#x}")
    need(neg["neg_completed"] == 1 and neg["neg_invalidates"] == 1 and
         neg["neg_ack_cp"] == 1 and neg["neg_ack_cu"] == 0 and
         neg["neg_ack_mcu"] == 1 and neg["neg_ack_dma"] == 1,
         "stale-negative counters")
    need(neg["neg_cap"] == COH_IO_CAP_VALUE, "stale-negative cap")

    print("PASS coh_io_rtl: window/ordered-acks/L2-writeback-flush/stale-line "
          "invalidation/FENCE/stale-epoch/timeout-retry/terminal-fault + "
          "no-CU-invalidation stale negative")
    print(f"  completed={completed} invalidates={regs['term_invalidates']} "
          f"flushes={regs['flush_flushes']} fences={regs['fence_fences']} "
          f"acks_cp/cu/mcu/dma={regs['ordered_ack_cp']}/{regs['ordered_ack_cu']}"
          f"/{regs['ordered_ack_mcu']}/{regs['ordered_ack_dma']} "
          f"timeouts={regs['term_timeouts']} faults={regs['term_faults']} "
          f"epoch={regs['term_epoch']:#x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
