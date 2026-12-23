#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Batch 14 X1 full-RTL cross-engine coherence/ordering integration test.

Runs on the default ``aurora_sim`` (1 CU, 2 warps, MMA-free, 64 B serial L2):

* boots the real MCU firmware, exchanges a mailbox ping while the CPU is idle,
  then runs the host-owned engines (firmware stays responsive);
* starts a translated CP-VM DISPATCH of ``vecadd`` through real Sv39 page
  tables (ring, descriptor and TIMESTAMP at VA != PA) and additionally maps
  the kernel's global pages through the same root;
* while compute runs asynchronously, injects an async-DMA reserved-word
  descriptor fault (loud ``0x57`` evidence, isolated sticky DMA fault) and
  verifies the compute grid still retires byte-exactly with FENCE 0xA5 and its
  translated TIMESTAMP;
* clears/repairs DMA, performs an ordered fence-then-DMA copy of the compute
  output through the shared L2, flushes the L2 and compares the closed backing
  bytes; verifies the reverse-order translated CP-VM CP entry ring fault 0x49
  is isolated from the already-completed DMA/CP outputs and recovers after
  repair + ``CP_VM_FLUSH``.

Exit 77 when the simulator or firmware is absent.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "tests"))

from aurora_asm import assembler, emu  # noqa: E402
import dma_async as da  # noqa: E402
from xval.tiny_fw import build_ping_fw  # noqa: E402

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLE_RE = re.compile(r"cycles=(\d+)")

# Host windows (Host.scala).
MCU_CTL = 0x02C0
MCU_STATUS = 0x02C4
CP_CTX_SEL = 0x1350
CP_CTX_ENABLE = 0x1354
CP_CTX_BASE_LO = 0x1358
CP_CTX_BASE_HI = 0x135C
CP_CTX_SIZE = 0x1360
CP_CTX_TAIL = 0x1364
CP_CTX_HEAD = 0x1368
CP_CTX_FENCE_ACK_LO = 0x1374
CP_CTX_IRQ_MASK = 0x1380
CP_CTX_FAULT = 0x1384
CP_CTX_CLEAR_FAULT = 0x138C
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_PT_ENABLE = 0x13B0
CP_CTX_PT_SATP_LO = 0x13B4
CP_CTX_PT_SATP_HI = 0x13B8
CP_CTX_PT_VMID = 0x13BC
CP_CTX_WATCHDOG = 0x13EC
CP_CTX_FAULT_ADDR_LO = 0x1414
CP_CTX_FAULT_ADDR_HI = 0x1418
CP_CTX_FAULT_OPCODE = 0x141C
CP_CTX_FAULT_INFO = 0x1420
CP_VM_REQUESTS = 0x1600
CP_VM_TLB_HITS = 0x1604
CP_VM_TLB_MISSES = 0x1608
CP_VM_WALKS = 0x160C
CP_VM_WALK_LINES = 0x1610
CP_VM_FAULTS = 0x1614
CP_VM_FLUSH_ASID_COUNT = 0x1618
CP_VM_FLUSH_ALL_COUNT = 0x161C
CP_VM_LAST_FAULT_CODE = 0x1620
CP_VM_LAST_FAULT_ADDR_LO = 0x1624
CP_VM_LAST_FAULT_ADDR_HI = 0x1628
CP_VM_FLUSH = 0x162C

DMA_CTL = 0x2204
DMA_CMD = 0x2208
DMA_STATUS = 0x220C
DMA_IRQ_MASK = 0x2214
DMA_IRQ_CLEAR = 0x2218
DMA_RING_BASE_LO = 0x221C
DMA_RING_BASE_HI = 0x2220
DMA_RING_SIZE = 0x2224
DMA_RING_TAIL = 0x2228
DMA_RING_HEAD = 0x222C
DMA_DOORBELL = 0x2230
DMA_REJECTS = 0x2238
DMA_FENCE_SEQ_LO = 0x223C
DMA_FENCE_ACK_LO = 0x2244
DMA_CQ_BASE_LO = 0x224C
DMA_CQ_BASE_HI = 0x2250
DMA_CQ_SIZE = 0x2254
DMA_CQ_COUNT = 0x225C
DMA_CQ_SEQ = 0x2260
DMA_COMPLETIONS = 0x226C
DMA_FAULT_COUNT = 0x2274
DMA_LAST_FAULT = 0x2278
DMA_LAST_FAULT_ADDR_LO = 0x227C
DMA_LAST_OP = 0x22A8
DMA_BYTES_COPIED = 0x22AC
DMA_LINE_READS = 0x22B4
DMA_LINE_WRITES = 0x22B8
DMA_ACTIVE_CYCLES = 0x22C4
DMA_OVERLAP_COMPUTE_CYCLES = 0x22C8
L2_CTL = 0x1300
L2_STATUS = 0x1304

# Image layout.
VA_RING = 0x40000000
VA_DESC = 0x40001000
VA_TS = 0x40002000
TS_OFF = 0x8
PA_RING = 0x40000
PA_DESC = 0x41000
PA_TS = 0x42000
PA_REC_RING, PA_REC_DESC = 0x3C000, 0x3D000
ROOT_A, L1_A, L0_A = 0x30000, 0x31000, 0x32000
ROOT_C = 0x36000
DMA_SRC = 0x30000 + 0x8000  # 0x38000
DMA_DST = 0x39000
DMA_FAULT_DST = 0x3A000
DMA_RING = 0x50000
DMA_CQ = 0x51000
DMA_BAD_RING = 0x52000
DMA_REC_RING = 0x53000
COMP_C = 0x2000
DMA_LEN = 0x80

PTE_V, PTE_R, PTE_W, PTE_X = 0x001, 0x002, 0x004, 0x008
PTE_A, PTE_D = 0x040, 0x080
PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
PTE_ID_1G = PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D


class Script:
    def __init__(self):
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []

    def w(self, addr, value):
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s(self, addr, value):
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s64(self, addr, value):
        self.s(addr, value & 0xFFFFFFFF)
        self.s(addr + 4, (value >> 32) & 0xFFFFFFFF)

    def mb(self, op, arg, cycles=2000000):
        self.lines.append(f"MB 0x{op:x} 0x{arg & 0xFFFFFFFF:x} {cycles}")

    def wait_eq(self, addr, mask, value, max_cycles=2000000):
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr, mask, value, max_cycles=2000000):
        self.lines.append(f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, name, addr):
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr, size, path):
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def flush_l2(self):
        self.w(L2_CTL, 3)
        self.lines.append("C 8")
        self.wait_eq(L2_STATUS, 0x2, 0, 2000000)

    def text(self):
        return "\n".join(self.lines) + "\n"


def put32(buf, addr, value):
    struct.pack_into("<I", buf, addr, value & 0xFFFFFFFF)


def put64(buf, addr, value):
    struct.pack_into("<Q", buf, addr, value & 0xFFFFFFFFFFFFFFFF)


def put_leaf(buf, table, idx, pa, flags):
    put64(buf, table + 8 * idx, ((pa >> 12) << 10) | flags)


def put_cmd(buf, ring, off, opcode, size, payload):
    put32(buf, ring + off + 0x0, opcode)
    put32(buf, ring + off + 0x4, (size & 0xFFFF) << 16)
    put64(buf, ring + off + 0x8, payload)


def put_dispatch_desc(buf, base, grid, block):
    put32(buf, base + 0x20, grid)
    put32(buf, base + 0x24, 1)
    put32(buf, base + 0x28, 1)
    put32(buf, base + 0x2C, block)
    put32(buf, base + 0x30, 1)
    put32(buf, base + 0x34, 1)


def dma_desc(src, dst, length):
    return da.encode_dma_descriptor(src, dst, length)


def build_image(path):
    img = bytearray(0x60000)
    prog = assembler.assemble_file(str(ROOT / "tests/programs/vecadd.s"))
    prog.write_image(img)
    # CP-VM Sv39 root: low 1 GiB identity + translated ring/desc/TIMESTAMP.
    put64(img, ROOT_A + 0, PTE_ID_1G)
    put64(img, ROOT_A + 8, ((L1_A >> 12) << 10) | PTE_V)
    put64(img, L1_A + 0, ((L0_A >> 12) << 10) | PTE_V)
    put_leaf(img, L0_A, 0, PA_RING, PTE_RWAD)
    put_leaf(img, L0_A, 1, PA_DESC, PTE_RWAD)
    put_leaf(img, L0_A, 2, PA_TS, PTE_RWAD)
    # ROOT_C starts unmapped for the CP fault/recovery stage.
    # Recovery ring (identity physical addresses below 1 GiB) used after the
    # driver repairs ROOT_C with a low-1 GiB identity leaf.
    put_cmd(img, PA_REC_RING, 0x00, 1, 64, PA_REC_DESC)
    put_cmd(img, PA_REC_RING, 0x10, 5, 0, 0xA5)
    put_dispatch_desc(img, PA_REC_DESC, 1, 32)
    # Translated ring: DISPATCH, FENCE 0xA5, TIMESTAMP.
    put_cmd(img, PA_RING, 0x00, 1, 64, VA_DESC)
    put_cmd(img, PA_RING, 0x10, 5, 0, 0xA5)
    put_cmd(img, PA_RING, 0x20, 7, 0, VA_TS + TS_OFF)
    put_dispatch_desc(img, PA_DESC, 1, 32)
    # DMA source/destination sentinels and rings.
    src = bytes((i * 29 + 0x11) & 0xFF for i in range(DMA_LEN))
    img[DMA_SRC:DMA_SRC + DMA_LEN] = src
    img[DMA_DST:DMA_DST + DMA_LEN] = bytes([0x55]) * DMA_LEN
    good_desc = dma_desc(DMA_SRC, DMA_DST, DMA_LEN)
    img[DMA_RING:DMA_RING + 64] = good_desc
    # Bad descriptor has the intended compute-output copy payload but a
    # reserved nonzero word 8; repair clears word 8 and resumes it.
    bad = bytearray(dma_desc(COMP_C, DMA_DST + 0x200, DMA_LEN))
    bad[8 * 4:8 * 4 + 4] = struct.pack("<I", 1)
    img[DMA_BAD_RING:DMA_BAD_RING + 64] = bytes(bad)
    img[DMA_FAULT_DST:DMA_FAULT_DST + DMA_LEN] = bytes([0x66]) * DMA_LEN
    with open(path, "wb") as f:
        f.write(img)


def build_script(out_dir, fw_bin):
    sc = Script()
    paths = {}

    def dump(name, addr, size):
        path = os.path.join(out_dir, name + ".bin")
        paths[name] = path
        sc.dump(addr, size, path)

    # Load the tiny clean-room ping firmware through the normal MCU RAM
    # window, wait for ready, and keep host CP ownership.
    sc.lines.append(f"FW {fw_bin}")
    sc.wait_eq(MCU_STATUS, 0x2, 0x2, 500000)
    sc.w(MCU_CTL, 0x1)
    sc.mb(0x01, 0x1234ABCD)
    # Configure translated CP context 0 and start compute asynchronously.
    sc.w(CP_CTX_SEL, 0)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_BASE_LO, VA_RING & 0xFFFFFFFF)
    sc.w(CP_CTX_BASE_HI, (VA_RING >> 32) & 0xFF)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, 3)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_WATCHDOG, 0)
    sc.w(CP_CTX_PT_SATP_LO, (ROOT_A >> 12) & 0xFFFFFFFF)
    satp = (8 << 60) | (3 << 44) | ((ROOT_A >> 12) & 0xFFFFFFFFFF)
    sc.w(CP_CTX_PT_SATP_HI, (satp >> 32) & 0xFFFFFFFF)
    sc.w(CP_CTX_PT_VMID, 0x11)
    sc.w(CP_CTX_PT_ENABLE, 1)
    sc.w(CP_CTX_TAIL, 0x30)
    sc.w(CP_CTX_ENABLE, 1)
    # Configure async DMA and submit a bad descriptor while compute runs.
    sc.w(DMA_RING_BASE_LO, DMA_RING)
    sc.w(DMA_RING_BASE_HI, 0)
    sc.w(DMA_RING_SIZE, 0x1000)
    sc.w(DMA_CQ_BASE_LO, DMA_CQ)
    sc.w(DMA_CQ_BASE_HI, 0)
    sc.w(DMA_CQ_SIZE, 0x1000)
    sc.w(DMA_FENCE_SEQ_LO, 1)
    sc.w(DMA_IRQ_MASK, 0xF)
    sc.w(DMA_CTL, 1)
    # Bad descriptor ring is present in the loaded image; switch ring base
    # and doorbell it while the translated compute job is in flight.
    sc.w(DMA_RING_BASE_LO, DMA_BAD_RING)
    sc.w(DMA_DOORBELL, 64)
    sc.wait_eq(DMA_STATUS, 0x4, 0x4, 2000000)
    sc.read("dma_bad_fault", DMA_LAST_FAULT)
    sc.read("dma_bad_fault_addr", DMA_LAST_FAULT_ADDR_LO)
    sc.read("dma_bad_fault_count", DMA_FAULT_COUNT)
    sc.read("dma_bad_completions", DMA_COMPLETIONS)
    # Compute must still retire with exact 32 words and fence, alongside the
    # real firmware mailbox response.
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 4000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA5, 4000000)
    sc.read("cp_fault", CP_CTX_FAULT)
    sc.read("cp_head", CP_CTX_HEAD)
    sc.read("cp_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("cp_vm_req", CP_VM_REQUESTS)
    sc.read("cp_vm_hits", CP_VM_TLB_HITS)
    sc.read("cp_vm_misses", CP_VM_TLB_MISSES)
    sc.read("cp_vm_walks", CP_VM_WALKS)
    sc.read("cp_vm_walk_lines", CP_VM_WALK_LINES)
    sc.read("cp_vm_flush_asid", CP_VM_FLUSH_ASID_COUNT)
    sc.mb(0x01, 0xCAFE1234)
    sc.flush_l2()
    dump("vec_out", COMP_C, 128)
    dump("ts", PA_TS + TS_OFF, 8)
    # Repair reserved word 8 in the bad descriptor and clear the fault latch:
    # the repaired descriptor auto-resumes and copies the compute output.
    sc.s(DMA_BAD_RING + 0x20, 0)
    sc.w(DMA_CMD, 0x8)
    sc.wait_ge(DMA_RING_HEAD, 0xFFFFFFFF, 64, 4000000)
    sc.wait_ge(DMA_FENCE_ACK_LO, 0xFFFFFFFF, 1, 4000000)
    sc.flush_l2()
    sc.read("dma_good_fault_count", DMA_FAULT_COUNT)
    sc.read("dma_good_completions", DMA_COMPLETIONS)
    sc.read("dma_good_cq_count", DMA_CQ_COUNT)
    sc.read("dma_good_cq_seq", DMA_CQ_SEQ)
    sc.read("dma_good_fence", DMA_FENCE_ACK_LO)
    sc.read("dma_good_bytes", DMA_BYTES_COPIED)
    sc.read("dma_good_head", DMA_RING_HEAD)
    sc.read("dma_overlap", DMA_OVERLAP_COMPUTE_CYCLES)
    dump("dma_copy", DMA_DST + 0x200, DMA_LEN)
    dump("dma_bad_dst", DMA_FAULT_DST, DMA_LEN)
    # CP-VM unmapped context 2 fault + repair/recovery.
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_SEL, 2)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_BASE_LO, VA_RING & 0xFFFFFFFF)
    sc.w(CP_CTX_BASE_HI, (VA_RING >> 32) & 0xFF)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, 3)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_WATCHDOG, 0)
    sc.w(CP_CTX_PT_SATP_LO, (ROOT_C >> 12) & 0xFFFFFFFF)
    satp_c = (8 << 60) | (5 << 44) | ((ROOT_C >> 12) & 0xFFFFFFFFFF)
    sc.w(CP_CTX_PT_SATP_HI, (satp_c >> 32) & 0xFFFFFFFF)
    sc.w(CP_CTX_PT_VMID, 0x33)
    sc.w(CP_CTX_PT_ENABLE, 1)
    sc.w(CP_CTX_TAIL, 0x10)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x49, 2000000)
    sc.read("cp_fault_code", CP_CTX_FAULT)
    sc.read("cp_fault_addr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("cp_fault_info", CP_CTX_FAULT_INFO)
    sc.read("cp_vm_last_fault", CP_VM_LAST_FAULT_CODE)
    # Repair root C with identity leaf, flush, clear fault and recover.
    sc.s64(ROOT_C + 0, PTE_ID_1G)
    sc.w(CP_CTX_BASE_LO, PA_REC_RING)
    sc.w(CP_CTX_BASE_HI, 0)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.w(CP_VM_FLUSH, 1)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 2000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA5, 2000000)
    sc.read("cp_rec_fault", CP_CTX_FAULT)
    sc.read("cp_rec_head", CP_CTX_HEAD)
    sc.read("cp_rec_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("cp_rec_vm_flush", CP_VM_FLUSH_ALL_COUNT)
    # Final mailbox ping still responsive after faults and recovery.
    sc.mb(0x01, 0x5A5A5A5A)
    sc.lines.append("E")
    return sc, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", ""))
    ap.add_argument("--max-cycles", type=int, default=3000000)
    args = ap.parse_args()
    sim = args.sim or str(ROOT / "build/obj_dir/aurora_sim")
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        print(f"SKIP: simulator not available at {sim}")
        return 77
    out_dir = ROOT / "build/xval_order"
    out_dir.mkdir(parents=True, exist_ok=True)
    image = out_dir / "xval_order.img"
    build_image(image)
    fw_bin = out_dir / "tiny_ping_fw.bin"
    fw_bin.write_bytes(build_ping_fw())
    sc, paths = build_script(out_dir, fw_bin)
    script = out_dir / "xval_order.script"
    script.write_text(sc.text(), encoding="utf-8")
    cmd = [sim, "--image", str(image),
           "--script", str(script), "--max-cycles", str(args.max_cycles)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        print(f"FAIL simulator exited {proc.returncode}", file=sys.stderr)
        return 1
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(sc.reads):
        sys.stderr.write(out)
        print(f"FAIL expected {len(sc.reads)} reads got {len(vals)}",
              file=sys.stderr)
        return 1
    regs = dict(zip([n for n, _a in sc.reads], vals))

    def need(cond, msg):
        if not cond:
            sys.stderr.write(out)
            print(f"FAIL {msg}", file=sys.stderr)
            raise SystemExit(1)

    # Mailbox pings exact.
    need(re.search(r"mcu op=0x1 arg=0x1234abcd reply=0x1234abcd status=0x0", out),
         "boot mailbox ping")
    need(re.search(r"mcu op=0x1 arg=0xcafe1234 reply=0xcafe1234 status=0x0", out),
         "mid-run mailbox ping")
    need(re.search(r"mcu op=0x1 arg=0x5a5a5a5a reply=0x5a5a5a5a status=0x0", out),
         "recovery mailbox ping")
    # Compute output byte-exact vs independent emulator.
    ref = emu.run(assembler.assemble_file(str(ROOT / "tests/programs/vecadd.s")),
                  grid=(1, 1, 1), block=(32, 1, 1),
                  memory=bytearray(0x4000))
    need(ref.ok, "emulator reference faulted")
    vec = open(paths["vec_out"], "rb").read()
    need(len(vec) == 128, "vec output size")
    for i in range(32):
        got = struct.unpack_from("<I", vec, 4 * i)[0]
        want = struct.unpack_from("<I", ref.memory, COMP_C + 4 * i)[0]
        need(got == want, f"vecadd word {i}: {got} != {want}")
    # FIFO fault isolation and recovery evidence.
    need(regs["dma_bad_fault"] == 0x03000057,
         f"dma bad fault=0x{regs['dma_bad_fault']:x}")
    need(regs["dma_bad_fault_count"] == 1, "dma fault count")
    need(regs["dma_bad_completions"] == 0, "dma fault completed")
    need(regs["cp_fault"] == 0 and regs["cp_head"] == 0x30 and
         regs["cp_fence"] == 0xA5,
         f"cp fault/head/fence {regs['cp_fault']}/{regs['cp_head']}/"
         f"{regs['cp_fence']}")
    need(regs["cp_vm_req"] > 0 and regs["cp_vm_walks"] >= 2 and
         regs["cp_vm_walk_lines"] > 0 and regs["cp_vm_flush_asid"] >= 1,
         "CP-VM translation/WALK/flush counters")
    ts = struct.unpack("<Q", open(paths["ts"], "rb").read())[0]
    need(ts != 0, "translated TIMESTAMP did not write")
    # Ordered DMA copy of compute output.
    need(regs["dma_good_fault_count"] == 1, "dma good fault count changed")
    need(regs["dma_good_fence"] == 1, "dma good fence ack")
    need(regs["dma_good_completions"] == 1 and regs["dma_good_cq_count"] == 2
         and regs["dma_good_cq_seq"] == 3, "dma good completion evidence")
    need(regs["dma_good_bytes"] == DMA_LEN, "dma bytes copied")
    need(regs["dma_good_head"] == 64, "dma good head")
    need(regs["dma_overlap"] > 0, "DMA/compute overlap cycles zero")
    copy = open(paths["dma_copy"], "rb").read()
    need(copy == vec[:DMA_LEN], "fence-ordered DMA copy != compute output")
    need(open(paths["dma_bad_dst"], "rb").read() ==
         bytes([0x66]) * DMA_LEN, "bad DMA descriptor modified destination")
    # CP-VM fault/recovery.
    need(regs["cp_fault_code"] == 0x49, "CP fault stage code")
    need(regs["cp_fault_addr_lo"] == VA_RING, "CP fault VA")
    need(regs["cp_vm_last_fault"] == 0x102, "CP_VM last fault code")
    need(regs["cp_rec_fault"] == 0 and regs["cp_rec_head"] == 0x20 and
         regs["cp_rec_fence"] == 0xA5, "CP fault recovery")
    need(regs["cp_rec_vm_flush"] >= 1,
         f"CP_VM_FLUSH not counted: {regs['cp_rec_vm_flush']}")
    cycles = int(CYCLE_RE.search(out).group(1)) if CYCLE_RE.search(out) else 0
    print(f"PASS xval_order: cycles={cycles} vec=32/32 "
          f"vm_req={regs['cp_vm_req']} walks={regs['cp_vm_walks']} "
          f"dma_fault=0x{regs['dma_bad_fault']:x} "
          f"dma_copy={DMA_LEN} overlap={regs['dma_overlap']} "
          f"cp_fault=0x{regs['cp_fault_code']:x} "
          f"cp_rec_fence=0x{regs['cp_rec_fence']:x} "
          f"ts=0x{ts:x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
