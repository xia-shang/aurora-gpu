#!/usr/bin/env python3
"""S5.x coarse memfabric host-RTL differential.

Drives the opt-in ``AURORA_MEMFABRIC=1`` AuroraTop simulator and the default
build probe:
  * disjoint FABRIC_* window (0x2ac0..0x2aff) capability/control validation,
    reserved-bit loud rejects and readback;
  * S5.1 multi-controller capability + MEMCTL integrated traffic counters
    (standalone RTL multi-outstanding/RTL calibration is tests/memctl/);
  * S5.2 FABRIC mode line SNOOP through COH_IO: ordered per-device shootdown,
    L2 line writeback/invalidate, stale-epoch suppression, alignment fault;
  * S5.3 assembled/patch shader policy sideband: policy 2 LDG/STG reaches L2
    sideband counters, exact data result, reserved policy 4 faults code 1;
  * S5.4 write-back L1D kernel-end flush, dirty line data reaching L2 then
    backing via snoop/flush, and FABRIC_L1_WRITEBACKS counters;
  * S5.5 general class-2 compressed line: CP COPY write-through absorbs an
    alt2 line into the sidecar (backing stays zero), following kernel read
    reconstructs alt2 through a compressed read hit, a second absorbed line
    with injected metadata corruption raises a loud fault and falls back to
    the backing store.
Default build: every FABRIC/L2X/COH_IO/MEMCTL/MEMHINT window reads zero and
writes are ignored. Exits 77 when simulator missing with --skip-if-missing.
"""
from __future__ import annotations

import argparse
import os
import struct
from dataclasses import replace
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from aurora_asm import assembler, isa  # noqa: E402
import run_gfxvm_sim as gfxvm  # noqa: E402

FABRIC_BASE = 0x2AC0
FABRIC_CAP = 0x2AC0
FABRIC_CTL = 0x2AC4
FABRIC_STATUS = 0x2AC8
FABRIC_FAULTS = 0x2ACC
FABRIC_LAST = 0x2AD0
FABRIC_SNOOP_ADDR_LO = 0x2AD4
FABRIC_SNOOP_ADDR_HI = 0x2AD8
FABRIC_MEMCTL_PACK = 0x2ADC
FABRIC_MEMCTL_BANK_WAIT = 0x2AE0
FABRIC_SNOOPS = 0x2AE4
FABRIC_POLICY_EMITS = 0x2AE8
FABRIC_L1_WRITEBACKS = 0x2AEC
FABRIC_L1_EVICTIONS = 0x2AF0
FABRIC_COMP_GENERAL = 0x2AF4
FABRIC_COMP_FAULTS = 0x2AF8
FABRIC_COMP_ADDR = 0x2AFC
FABRIC_END = 0x2B00
FABRIC_CAP_VALUE = 0x0000011F
ALL_FABRIC = list(range(FABRIC_BASE, FABRIC_END, 4))

COH_IO_BASE = 0x25A0
COH_IO_CAP = 0x25A0
COH_IO_CTL = 0x25A4
COH_IO_DOORBELL = 0x25A8
COH_IO_DESC = 0x25AC
COH_IO_TIMEOUT = 0x25B0
COH_IO_COMPLETED = 0x25C8
COH_IO_INVALIDATES = 0x25CC
COH_IO_FLUSHES = 0x25D0
COH_IO_ACK_CP = 0x25D8
COH_IO_ACK_CU = 0x25DC
COH_IO_ACK_MCU = 0x25E0
COH_IO_ACK_DMA = 0x25E4
COH_IO_LAST_FAULT = 0x25F0
COH_IO_LAST_COMPLETION = 0x25F4
L2X_CAP = 0x2420
L2X_COMP_ENTRIES = 0x2450
L2X_COMP_OCCUPANCY = 0x2454
L2X_COMP_WRITES = 0x245C
L2X_COMP_READ_HITS = 0x2468
MEMCTL_CAP = 0x19B0
MEMCTL_REQUESTS = 0x19C4
MEMCTL_ROW_HITS = 0x19C8
MEMCTL_ROW_MISSES = 0x19CC
MEMHINT_CAP = 0x28A0

CP_CTX_SEL = 0x1350
CP_CTX_ENABLE = 0x1354
CP_CTX_BASE_LO = 0x1358
CP_CTX_BASE_HI = 0x135C
CP_CTX_SIZE = 0x1360
CP_CTX_TAIL = 0x1364
CP_CTX_HEAD = 0x1368
CP_CTX_FENCE_SEQ_LO = 0x136C
CP_CTX_FENCE_SEQ_HI = 0x1370
CP_CTX_IRQ_MASK = 0x1380
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_PT_ENABLE = 0x13B0
CP_CTX_PT_SATP_LO = 0x13B4
CP_CTX_PT_SATP_HI = 0x13B8
CP_CTX_WATCHDOG = 0x13EC
CP_CTX_RING_MODE = 0x1648

STATUS = 0x0008
CMD_INVALIDATE, CMD_FLUSH, CMD_FENCE, CMD_SNOOP = 0, 1, 2, 3
MST_ALL = 0xF

RSRC_KERNEL = """
    .text
    .kernel mf_wb
    MOV R4, 0x2000
    MOV R5, 0
    LDG R6, [R4]
    IADD R6, R6, 0x55
    STG [R4], R6
    STG [R4+4], R6
    EXIT
"""

DELAY_KERNEL = """
    .text
    .kernel mf_delay
    MOV R4, 0x2100
    MOV R5, 0
    LDG R6, [R4]
    IADD R6, R6, 0x55
    STG [R4], R6
    MOV R12, 0x6100
    MOV R13, 0
    LDG R14, [R12]
    MOV R16, 0xa100
    MOV R17, 0
    LDG R18, [R16]
    MOV R1, 100
    MOV R2, 0
loop:
    IADD R2, R2, R1
    IADD R1, R1, -1
    SETP.GT P0, R1, R0
    @P0 BRA loop
    EXIT
"""

READ_TEMPLATE = """
    .text
    .kernel mf_read
    S2R R1, %tid.x
    SHL R2, R1, 2
    MOV R4, {src}
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]
    MOV R10, {dst}
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R6
    EXIT
"""


def build_image(path: str) -> dict:
    img = bytearray(0x5000)
    progs = {}

    def put(name: str, addr: int, prog):
        code = prog.to_bin()
        assert len(code) <= 0x400, f"{name} too big"
        img[addr:addr + len(code)] = code
        progs[name] = addr

    put("wb", 0x0000, assembler.assemble(RSRC_KERNEL))
    put("read_zero", 0x0400,
        assembler.assemble(READ_TEMPLATE.format(src=0x1000, dst=0x1100)))
    pol = assembler.assemble(READ_TEMPLATE.format(src=0x1000, dst=0x1200))
    patched = []
    for w in pol.text_words:
        ins = isa.decode(w)
        if ins.cls == isa.CLS_MEM and ins.op_base in (0, 1, 2, 3):
            ins = replace(ins, rc=2)
            w = isa.encode(ins)
        patched.append(w)
    pol.text_words = patched
    put("policy", 0x0800, pol)
    bad = assembler.assemble(READ_TEMPLATE.format(src=0x1000, dst=0x1200))
    badw = []
    for w in bad.text_words:
        ins = isa.decode(w)
        if ins.cls == isa.CLS_MEM and ins.op_base in (0, 1, 2, 3):
            ins = replace(ins, rc=4)
            w = isa.encode(ins)
        badw.append(w)
    bad.text_words = badw
    put("policy_bad", 0x0C00, bad)
    put("comp_r", 0x1400,
        assembler.assemble(READ_TEMPLATE.format(src=0x3000, dst=0x3200)))
    put("comp_r2", 0x1500,
        assembler.assemble(READ_TEMPLATE.format(src=0x3300, dst=0x3500)))
    put("wb_delay", 0x1800, assembler.assemble(DELAY_KERNEL))
    with open(path, "wb") as f:
        f.write(img)
    return progs


def desc_word(cmd: int, domain: int, epoch: int, mask: int) -> int:
    return ((cmd & 3) | ((domain & 0xF) << 2) |
            ((epoch & 0xFF) << 8) | ((mask & 0xFF) << 16))


def issue_coh(sc: gfxvm.Script, cmd: int, epoch: int, mask: int,
              timeout: int = 0xFFFF, domain: int = 0) -> None:
    sc.w(COH_IO_TIMEOUT, timeout & 0xFFFF)
    sc.w(COH_IO_DESC, desc_word(cmd, domain, epoch, mask))
    sc.w(COH_IO_DOORBELL, 1)


def cp_copy(sc: gfxvm.Script, ctx: int, ring: int, desc: int,
            src: int, dst: int, length: int) -> None:
    """Stage and run one legacy physical CP COPY command."""
    words = [0] * 16
    words[0] = src & 0xFFFFFFFF
    words[1] = (src >> 32) & 0xFFFFFFFF
    words[2] = dst & 0xFFFFFFFF
    words[3] = (dst >> 32) & 0xFFFFFFFF
    words[4] = length
    for i, w in enumerate(words):
        sc.s(desc + 4 * i, w)
    # Legacy 16-byte command: opcode 3 (COPY), size 64, payload descriptor.
    sc.s(ring + 0, 3)
    sc.s(ring + 4, 64 << 16)
    sc.s(ring + 8, desc & 0xFFFFFFFF)
    sc.s(ring + 12, (desc >> 32) & 0xFFFFFFFF)
    sc.w(CP_CTX_SEL, ctx)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_BASE_LO, ring & 0xFFFFFFFF)
    sc.w(CP_CTX_BASE_HI, (ring >> 32) & 0xFF)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, 3)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_WATCHDOG, 0)
    sc.w(CP_CTX_PT_ENABLE, 0)
    sc.w(CP_CTX_PT_SATP_LO, 0)
    sc.w(CP_CTX_PT_SATP_HI, 0)
    sc.w(CP_CTX_RING_MODE, 0)
    sc.w(CP_CTX_FENCE_SEQ_LO, 0)
    sc.w(CP_CTX_FENCE_SEQ_HI, 0)
    sc.w(CP_CTX_TAIL, 16)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_HEAD, 0xFFFFFFFF, 16, 400000)
    sc.lines.append("C 200")
    sc.w(CP_CTX_ENABLE, 0)


def write_probe_script(path: str, *, writes: bool) -> None:
    lines = []
    if writes:
        for a in ALL_FABRIC:
            lines.append(f"W 0x{a:x} 0xffffffff")
        lines.append(f"W 0x{COH_IO_CTL:x} 0xffffffff")
        lines.append(f"W 0x{MEMCTL_REQUESTS:x} 0xffffffff")
        lines.append(f"W 0x{MEMHINT_CAP:x} 0xffffffff")
        lines.append(f"W 0x{L2X_CAP:x} 0xffffffff")
    for a in (ALL_FABRIC + [COH_IO_CAP, COH_IO_CTL, COH_IO_COMPLETED,
                            L2X_CAP, L2X_COMP_WRITES, MEMCTL_CAP,
                            MEMCTL_REQUESTS, MEMHINT_CAP]):
        lines.append(f"RG 0x{a:x}")
    lines.append("E")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_reads(out: str, names: list[str]) -> dict[str, int]:
    vals = [int(v, 16) for _a, v in gfxvm.REG_RE.findall(out)]
    # probe scripts have only RG lines; functional scripts also have RM lines
    if len(vals) != len(names):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL expected {len(names)} RG reads, got {len(vals)}")
    return dict(zip(names, vals))


def run_sim(sim: str, image: str, script: str, max_cycles: int):
    proc = subprocess.run(
        [sim, "--image", image, "--script", script,
         "--max-cycles", str(max_cycles), "--quiet"],
        cwd=ROOT, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def build_default_script() -> gfxvm.Script:
    sc = gfxvm.Script()
    for a in ALL_FABRIC + [COH_IO_CAP, COH_IO_CTL, L2X_CAP, L2X_COMP_WRITES,
                           MEMCTL_CAP, MEMCTL_REQUESTS, MEMHINT_CAP]:
        sc.w(a, 0xFFFFFFFF)
    for a in ALL_FABRIC + [COH_IO_CAP, COH_IO_CTL, L2X_CAP, L2X_COMP_WRITES,
                           MEMCTL_CAP, MEMCTL_REQUESTS, MEMHINT_CAP]:
        sc.read(f"w_{a:x}", a)
    sc.lines.append("E")
    return sc


def build_optin_script(progs: dict, out_dir: str) -> gfxvm.Script:
    sc = gfxvm.Script()
    sc.read("cap", FABRIC_CAP)
    sc.read("ctl_reset", FABRIC_CTL)
    sc.read("status_reset", FABRIC_STATUS)
    sc.read("memctl_cap", MEMCTL_CAP)
    sc.read("l2x_cap", L2X_CAP)
    sc.read("coh_cap", COH_IO_CAP)
    # Reserved-bit rejection on FABRIC_CTL, then valid mode + general comp.
    sc.w(FABRIC_CTL, 0xFFFFFFFF)
    sc.read("ctl_reject_status", FABRIC_STATUS)
    sc.read("faults_reject", FABRIC_FAULTS)
    sc.read("last_reject", FABRIC_LAST)
    sc.w(FABRIC_CTL, 0x7)  # mode + general + clear fault W1P
    sc.w(FABRIC_CTL, 0x3)
    sc.read("ctl_mode", FABRIC_CTL)
    sc.read("faults_cleared", FABRIC_FAULTS)
    # Snoop address reserved bits rejected loudly.
    sc.w(FABRIC_SNOOP_ADDR_HI, 0x100)
    sc.read("snoop_hi_bad_faults", FABRIC_FAULTS)
    sc.read("snoop_hi_bad_last", FABRIC_LAST)
    sc.w(FABRIC_CTL, 0x7)
    sc.w(FABRIC_SNOOP_ADDR_LO, 0x2000)
    sc.w(FABRIC_SNOOP_ADDR_HI, 0)
    sc.read("snoop_addr_lo", FABRIC_SNOOP_ADDR_LO)
    sc.w(FABRIC_COMP_ADDR, 0x3000)
    sc.read("comp_addr", FABRIC_COMP_ADDR)

    # COH_IO enabled for FLUSH/SNOOP commands.
    sc.w(COH_IO_CTL, 5)

    # S5.3: default policy inherits; policy kernel emits sideband 2.
    sc.s(0x1000, 0x41)
    sc.lines.append(f"LA 0x{progs['read_zero']:x} 1 16 0x0 0x0")
    sc.wait_eq(STATUS, 0x6, 0x2, 400000)
    sc.lines.append(f"LA 0x{progs['policy']:x} 1 16 0x0 0x0")
    sc.wait_eq(STATUS, 0x6, 0x2, 400000)
    sc.read("policy_emits", FABRIC_POLICY_EMITS)
    sc.read("l2x_sb_reqs_unused", L2X_CAP)  # keep read indexing simple
    sc.dump(0x1200, 4, "policy_out.bin", {"out_dir": out_dir})
    # Reserved policy 4 faults code 1 (status fault, done clear).
    sc.lines.append(f"LA 0x{progs['policy_bad']:x} 1 16 0x0 0x0")
    sc.wait_eq(STATUS, 0x6, 0x6, 400000)
    sc.read("bad_status", STATUS)

    # S5.4 + S5.2: write-back kernel updates line 0x2000; kernel-end flush
    # moves it to L2, then SNOOP writes back line 0x2000 without a full L2 flush.
    sc.s(0x2000, 7)
    sc.s(0x2004, 0)
    sc.s(0x2050, 0x55)  # another dirty candidate line in the 128 B L1D line pair
    sc.lines.append(f"LA 0x{progs['wb']:x} 1 1 0x0 0x0")
    sc.wait_eq(STATUS, 0x6, 0x2, 400000)
    sc.read("l1_wb_count", FABRIC_L1_WRITEBACKS)
    sc.dump(0x2000, 0x80, "wb_pre_snoop.bin", {"out_dir": out_dir})
    issue_coh(sc, CMD_SNOOP, 1, MST_ALL)
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, 1, 400000)
    sc.read("snoop1_completed", COH_IO_COMPLETED)
    sc.read("snoop1_count", FABRIC_SNOOPS)
    sc.read("snoop1_ack_cp", COH_IO_ACK_CP)
    sc.read("snoop1_ack_cu", COH_IO_ACK_CU)
    sc.read("snoop1_ack_mcu", COH_IO_ACK_MCU)
    sc.read("snoop1_ack_dma", COH_IO_ACK_DMA)
    sc.dump(0x2000, 0x80, "wb_post_snoop.bin", {"out_dir": out_dir})
    # Per-device shootdown mask CP only: only CP ack increments.
    sc.w(FABRIC_SNOOP_ADDR_LO, 0x2040)
    issue_coh(sc, CMD_SNOOP, 2, 0x1)
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, 2, 400000)
    sc.read("snoop2_ack_cp", COH_IO_ACK_CP)
    sc.read("snoop2_ack_cu", COH_IO_ACK_CU)
    sc.read("snoop2_count", FABRIC_SNOOPS)
    # Stale epoch snoop emits no traffic but increments completion.
    issue_coh(sc, CMD_SNOOP, 2, 0xF)
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, 3, 400000)
    sc.read("stale_count", FABRIC_SNOOPS)
    sc.read("stale_ack_cu", COH_IO_ACK_CU)
    # Misaligned snoop address rejected loudly by coordinator descriptor check.
    sc.w(FABRIC_SNOOP_ADDR_LO, 0x2044)
    sc.w(COH_IO_DESC, desc_word(CMD_SNOOP, 0, 3, MST_ALL))
    sc.w(COH_IO_DOORBELL, 1)
    sc.read("snoop_bad_fault", COH_IO_LAST_FAULT)

    # S5.2 dirty L2 writeback via SNOOP while a delay kernel keeps the CU
    # running: the kernel dirties 0x2100 in its write-back L1D and then reads
    # two conflicting same-set lines, evicting the dirty 0x2100 line into L2
    # (backing still holds the staged 0x1000). A CP-only SNOOP then cleans the
    # dirty L2 line to backing before acknowledging CP; using a mask without
    # CU avoids parking on the busy kernel. Domain 1 keeps the main domain-0
    # epoch sequence unaffected.
    sc.w(FABRIC_SNOOP_ADDR_LO, 0x2100)
    sc.s(0x2100, 0x1000)
    sc.s(0x2104, 0)
    sc.lines.append(f"LA 0x{progs['wb_delay']:x} 1 1 0x0 0x0")
    sc.lines.append("C 600")
    sc.dump(0x2100, 4, "delay_pre_snoop.bin", {"out_dir": out_dir})
    issue_coh(sc, CMD_SNOOP, 1, 0x1, domain=1)
    sc.wait_eq(COH_IO_COMPLETED, 0xFFFFFFFF, 4, 400000)
    sc.dump(0x2100, 4, "delay_post_l2_snoop.bin", {"out_dir": out_dir})
    sc.read("delay_snoop_count", FABRIC_SNOOPS)
    sc.read("delay_ack_cu", COH_IO_ACK_CU)
    sc.read("delay_ack_cp", COH_IO_ACK_CP)
    sc.wait_eq(STATUS, 0x6, 0x2, 800000)
    sc.dump(0x2100, 4, "delay_post_done.bin", {"out_dir": out_dir})

    # S5.5: a CP COPY write-through of an alt2 line is absorbed by the general
    # class-2 sidecar (occupied, backing still zero); a following kernel read
    # misses L2 and reconstructs the line through a compressed read hit.
    sc.w(FABRIC_CTL, 0x7)
    for i in range(16):
        sc.s(0x3000 + 4 * i, 0)
        sc.s(0x3300 + 4 * i, 0)
        sc.s(0x3500 + 4 * i, 0)
        sc.s(0x3400 + 4 * i, 0x11 if (i & 1) == 0 else 0x22)
    cp_copy(sc, 0, 0x3700, 0x3600, 0x3400, 0x3000, 0x40)
    sc.read("comp_general_w", FABRIC_COMP_GENERAL)
    sc.read("comp_occ", L2X_COMP_OCCUPANCY)
    sc.dump(0x3000, 0x40, "comp_backing.bin", {"out_dir": out_dir})
    # Drop any clean L2 copy so the reader must consult the sidecar.
    sc.w(0x1300, 0x5)  # L2_CTL enable + invalidate W1P
    sc.lines.append("C 100")
    sc.lines.append(f"LA 0x{progs['comp_r']:x} 1 16 0x0 0x0")
    sc.wait_eq(STATUS, 0x6, 0x2, 400000)
    sc.read("comp_comp_read_hits", L2X_COMP_READ_HITS)
    sc.dump(0x3200, 0x40, "comp_read.bin", {"out_dir": out_dir})
    # Absorb a fresh alt2 line at 0x3300 (backing stays zero), then corrupt its
    # metadata directly (CTL bit3 W1P) and make the next read miss L2 so it
    # must drop the entry loudly and fall back to the zero backing line.
    cp_copy(sc, 1, 0x3A00, 0x3900, 0x3400, 0x3300, 0x40)
    sc.read("comp_occ2", L2X_COMP_OCCUPANCY)
    sc.dump(0x3300, 0x40, "comp_backing2.bin", {"out_dir": out_dir})
    sc.w(FABRIC_COMP_ADDR, 0x3300)
    sc.w(FABRIC_CTL, 0xB)
    sc.w(FABRIC_CTL, 0x7)
    sc.w(0x1300, 0x5)  # L2_CTL enable + invalidate W1P
    sc.lines.append("C 100")
    sc.lines.append(f"LA 0x{progs['comp_r2']:x} 1 16 0x0 0x0")
    sc.wait_eq(STATUS, 0x6, 0x2, 400000)
    sc.read("comp_faults", FABRIC_COMP_FAULTS)
    sc.read("comp_faults_window", FABRIC_FAULTS)
    sc.dump(0x3500, 0x40, "comp_read2.bin", {"out_dir": out_dir})
    sc.read("memctl_requests", MEMCTL_REQUESTS)
    sc.read("memctl_row_hits", MEMCTL_ROW_HITS)
    sc.read("memctl_row_misses", MEMCTL_ROW_MISSES)
    sc.read("fabric_bank_wait", FABRIC_MEMCTL_BANK_WAIT)
    sc.lines.append("E")
    return sc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build/obj_dir_memfabric/aurora_sim_memfabric"))
    ap.add_argument("--expect-opt-in", action="store_true")
    ap.add_argument("--skip-if-missing", action="store_true")
    ap.add_argument("--max-cycles", type=int, default=2000000)
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        if args.skip_if_missing:
            print(f"SKIP simulator not available at {args.sim}")
            return 77
        raise SystemExit(f"simulator not available at {args.sim}")
    out_dir = os.path.join(ROOT, "build", "memfabric_sim")
    os.makedirs(out_dir, exist_ok=True)
    image = os.path.join(out_dir, "memfabric.img")
    progs = build_image(image)

    # Probe default/absent windows with writes.
    probe_path = os.path.join(out_dir, "probe.script")
    write_probe_script(probe_path, writes=True)
    rc, out = run_sim(args.sim, image, probe_path, args.max_cycles)
    if rc != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL probe simulator exited {rc}")
    probe_vals = [int(v, 16) for _a, v in gfxvm.REG_RE.findall(out)]
    if not args.expect_opt_in:
        if any(probe_vals):
            sys.stderr.write(out)
            raise SystemExit("FAIL default build: inactive window read nonzero")
        print("PASS memfabric default probe: FABRIC/L2X/COH_IO/MEMCTL/MEMHINT "
              "windows read zero and ignore writes")
        return 0

    sc = build_optin_script(progs, out_dir)
    script_path = os.path.join(out_dir, "functional.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    rc, out = run_sim(args.sim, image, script_path, args.max_cycles)
    if rc != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL functional simulator exited {rc}")
    regs = parse_reads(out, [name for name, _addr in sc.reads])

    def need(cond: bool, msg: str):
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    def readf(name: str) -> bytes:
        path = os.path.join(out_dir, name)
        return open(path, "rb").read()

    def u32(data: bytes, off: int = 0) -> int:
        return struct.unpack_from("<I", data, off)[0]

    need(regs["cap"] == FABRIC_CAP_VALUE, f"fabric cap {regs['cap']:#x}")
    need((regs["ctl_reset"] & 0x2) == 0x2, f"fabric ctl reset {regs['ctl_reset']:#x}")
    need((regs["memctl_cap"] >> 24) & 0xF == 4,
         f"memctl multi cap {regs['memctl_cap']:#x}")
    need(regs["l2x_cap"] != 0 and regs["coh_cap"] == 0x010F04FF,
         "L2X/COH_IO windows present in memfabric profile")
    need(regs["faults_reject"] >= 1 and regs["last_reject"] == 0xFFFFFFFF,
         "FABRIC_CTL reserved bits rejected loudly")
    need(regs["ctl_mode"] == 3, f"FABRIC_CTL valid mode {regs['ctl_mode']:#x}")
    need(regs["snoop_hi_bad_faults"] >= 1 and
         regs["snoop_hi_bad_last"] == 0x100,
         "FABRIC_SNOOP_ADDR_HI reserved bits rejected")
    need(regs["snoop_addr_lo"] == 0x2000 and regs["comp_addr"] == 0x3000,
         "FABRIC address registers readback")

    # S5.3 policy sideband + reserved fault.
    need(u32(readf("policy_out.bin")) == 0x41, "policy kernel output exact")
    need(regs["policy_emits"] > 0,
         f"policy sideband emits {regs['policy_emits']}")
    need((regs["bad_status"] & 0x6) == 0x6,
         f"reserved policy did not fault loudly: {regs['bad_status']:#x}")

    # S5.4 write-back L1D + S5.2 snoop writeback/per-device/stale/fault.
    need(u32(readf("wb_pre_snoop.bin")) == 0x5C,
         "write-back kernel data did not persist through L1D/L2 boundary flush")
    post = readf("wb_post_snoop.bin")
    need(u32(post, 0) == 0x5C and u32(post, 4) == 0x5C,
         f"snoop did not write back dirty L1D/L2 line: {u32(post,0):#x}/{u32(post,4):#x}")
    need(regs["l1_wb_count"] >= 1,
         f"L1 writeback counter {regs['l1_wb_count']}")
    need(regs["snoop1_completed"] == 1 and regs["snoop1_count"] == 1 and
         regs["snoop1_ack_cp"] == 1 and regs["snoop1_ack_cu"] == 1 and
         regs["snoop1_ack_mcu"] == 1 and regs["snoop1_ack_dma"] == 1,
         "snoop ordered all-master acks")
    need(regs["snoop2_ack_cp"] == 2 and regs["snoop2_ack_cu"] == 1 and
         regs["snoop2_count"] == 2,
         "per-device snoop mask only acked CP")
    need(regs["stale_count"] == 2 and regs["stale_ack_cu"] == 1,
         "stale epoch snoop emitted traffic")
    need((regs["snoop_bad_fault"] & 0xFF) == 9 and
         ((regs["snoop_bad_fault"] >> 26) & 1) == 1,
         f"misaligned snoop fault {regs['snoop_bad_fault']:#x}")
    need(u32(readf("delay_pre_snoop.bin")) == 0x1000,
         "dirty L2 line reached backing before snoop")
    need(u32(readf("delay_post_l2_snoop.bin")) == 0x1055,
         f"snoop did not clean dirty L2 line: "
         f"{u32(readf('delay_post_l2_snoop.bin')):#x}")
    need(u32(readf("delay_post_done.bin")) == 0x1055,
         "delay kernel completion changed snooped data")
    need(regs["delay_snoop_count"] == 3 and regs["delay_ack_cu"] == 1 and
         regs["delay_ack_cp"] == 3,
         f"delay snoop counts {regs['delay_snoop_count']}/"
         f"{regs['delay_ack_cu']}/{regs['delay_ack_cp']}")

    # S5.5 general compression / read elision / corrupt meta.
    need(regs["comp_general_w"] >= 1,
         f"general compressed writes {regs['comp_general_w']}")
    need(regs["comp_occ"] >= 1, f"compressed occupancy {regs['comp_occ']}")
    backing = readf("comp_backing.bin")
    need(all(u32(backing, i * 4) == 0 for i in range(16)),
         "compressed alt2 line was not absorbed (backing not zero)")
    comp = readf("comp_read.bin")
    want = [0x11 if (i & 1) == 0 else 0x22 for i in range(16)]
    got = [u32(comp, i * 4) for i in range(16)]
    need(got == want, f"compressed read hit reconstruction mismatch: {got[:4]}")
    need(regs["comp_comp_read_hits"] >= 1,
         f"compressed read hits {regs['comp_comp_read_hits']}")
    need(regs["comp_occ2"] >= 1, f"second compressed occupancy {regs['comp_occ2']}")
    backing2 = readf("comp_backing2.bin")
    need(all(u32(backing2, i * 4) == 0 for i in range(16)),
         "second compressed alt2 line was not absorbed")
    read2 = readf("comp_read2.bin")
    got2 = [u32(read2, i * 4) for i in range(16)]
    need(got2 == [0] * 16,
         f"corrupt metadata did not fall back to zero backing: {got2[:4]}")
    need(regs["comp_faults"] >= 1 and regs["comp_faults_window"] >= 1,
         f"compressed metadata fault {regs['comp_faults']}/{regs['comp_faults_window']}")
    need(regs["memctl_requests"] > 0 and
         regs["memctl_row_hits"] + regs["memctl_row_misses"] > 0,
         "integrated MEMCTL stats")

    print("PASS memfabric_rtl: FABRIC window/validation, policy sideband + "
          "reserved fault, L1D write-back flush, SNOOP writeback/per-device/"
          "stale/alignment fault, general compression absorb/read-elision/"
          "corrupt-metadata fault, integrated MEMCTL stats")
    print(f"  fabric cap={regs['cap']:#x} ctl={regs['ctl_mode']:#x} "
          f"snoops={regs['snoop1_count']} wb={regs['l1_wb_count']} "
          f"policy_emits={regs['policy_emits']} "
          f"comp_general={regs['comp_general_w']} "
          f"comp_read_hits={regs['comp_comp_read_hits']} "
          f"comp_faults={regs['comp_faults']} "
          f"memctl_reqs={regs['memctl_requests']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
