#!/usr/bin/env python3
"""A1b packet-stream ring RTL system test.

Runs the full Verilator AuroraTop through a script that programs the packet
capability/mode MMIO registers and submits packet-stream rings:

* physical packet ring on context 0 with NOP/DISPATCH/FENCE/TIMESTAMP plus a
  fence-after flag, executing a real vecadd kernel and checking the 32-word
  output, the TIMESTAMP target, the packet counters and the capability
  registers;
* translated packet ring on context 1 (ptEnable=1, VA != PA, Sv39): the
  packet header and payload lines, DISPATCH descriptor and TIMESTAMP target
  all go through the CP-VM unit, with the kernel output verified and the
  CP_VM_* counters advancing;
* packet validation fault on context 2 (bad header type -> 0x4c), head and
  evidence preservation (raw header, ring offset, opcode, ring VA), then an
  in-place repair and clearFault recovery.

Exit code 77 (SKIP) when the simulator is not available.

Usage (from the repository root, after scripts/build_sim.sh)::

    python3 tests/run_packet_sim.py
    python3 tests/run_packet_sim.py --sim build/obj_dir/aurora_sim
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import packet_builder as pb  # noqa: E402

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

CP_PKT_CAP = 0x1640
CP_PKT_OPCODES = 0x1644
CP_CTX_RING_MODE = 0x1648
CP_PKT_PACKETS = 0x164C
CP_PKT_PAYLOAD_DWORDS = 0x1650
CP_PKT_FAULTS = 0x1654
CP_CTX_FAULT_PKT_HDR = 0x1658
CP_CTX_FAULT_PKT_OFF = 0x165C

# Device-memory layout (low addresses are identity-mapped for the kernel).
VA_RING = 0x40000000
VA_DESC = 0x40001000
VA_TS = 0x40002000
TS_OFF = 0x008

PA_RING_A = 0x40000
PA_DESC_A = 0x41000
PA_TS_A = 0x42000
ROOT_T, L1_T, L0_T = 0x30000, 0x31000, 0x32000
PA_RING_B = 0x44000
PA_DESC_B = 0x45000
PA_TS_B = 0x46000
PA_RING_F = 0x48000

PTE_V = 0x001
PTE_R = 0x002
PTE_W = 0x004
PTE_X = 0x008
PTE_A = 0x040
PTE_D = 0x080
PTE_ID_1G = PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D
PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xffffffff:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xffffffff:x}")

    def s64(self, addr: int, value: int) -> None:
        self.s(addr, value & 0xFFFFFFFF)
        self.s(addr + 4, (value >> 32) & 0xFFFFFFFF)

    def wait_eq(self, addr: int, mask: int, value: int,
                max_cycles: int = 500000) -> None:
        self.lines.append(
            f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr: int, mask: int, value: int,
                max_cycles: int = 500000) -> None:
        self.lines.append(
            f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, name: str, addr: int) -> None:
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr: int, size: int, path: str) -> None:
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def make_satp(root: int, asid: int) -> int:
    return (8 << 60) | ((asid & 0x1FF) << 44) | ((root >> 12) & 0xFFFFFFFFFF)


def put_words(sc: Script, base: int, off: int, words: list[int]) -> int:
    for i, word in enumerate(words):
        sc.s(base + off + 4 * i, word)
    return off + 4 * len(words)


def put_dispatch_desc(sc: Script, base: int, grid: int, block: int) -> None:
    sc.s(base + 0x20, grid)
    sc.s(base + 0x24, 1)
    sc.s(base + 0x28, 1)
    sc.s(base + 0x2C, block)
    sc.s(base + 0x30, 1)
    sc.s(base + 0x34, 1)


def put_leaf(sc: Script, table: int, idx: int, pa: int, flags: int) -> None:
    sc.s64(table + 8 * idx, ((pa >> 12) << 10) | flags)


def config_ctx(sc: Script, ctx: int, base: int, tail: int, root: int,
               asid: int, vmid: int, enable_pt: bool, packet: bool) -> None:
    sc.w(CP_CTX_SEL, ctx)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_BASE_LO, base & 0xFFFFFFFF)
    sc.w(CP_CTX_BASE_HI, (base >> 32) & 0xFF)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, 3)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_WATCHDOG, 0)
    sc.w(CP_CTX_PT_SATP_LO, (root >> 12) & 0xFFFFFFFF)
    sc.w(CP_CTX_PT_SATP_HI, make_satp(root, asid) >> 32)
    sc.w(CP_CTX_PT_VMID, vmid)
    sc.w(CP_CTX_PT_ENABLE, 1 if enable_pt else 0)
    sc.w(CP_CTX_RING_MODE, 1 if packet else 0)
    sc.w(CP_CTX_FENCE_SEQ_LO, 0)
    sc.w(CP_CTX_TAIL, tail)


def build_script(out_dir: str) -> Script:
    sc = Script()

    # Capability registers are readable before any ring traffic.
    sc.read("cap", CP_PKT_CAP)
    sc.read("opcodes", CP_PKT_OPCODES)

    # --- stage 1: physical packet ring on context 0 running vecadd.
    off = 0
    off = put_words(sc, PA_RING_A, off, pb.nop())
    off = put_words(sc, PA_RING_A, off, pb.dispatch(PA_DESC_A))
    off = put_words(sc, PA_RING_A, off, pb.fence(0xA1))
    off = put_words(sc, PA_RING_A, off, pb.timestamp(PA_TS_A + TS_OFF,
                                                     pb.FLAG_FENCE_AFTER))
    off = put_words(sc, PA_RING_A, off, pb.nop())
    put_dispatch_desc(sc, PA_DESC_A, 1, 32)
    sc.s64(PA_TS_A + TS_OFF, 0)
    config_ctx(sc, 0, PA_RING_A, off, 0, 1, 0x10, False, True)
    sc.w(CP_CTX_FENCE_SEQ_LO, 0xA2)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, off, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA2, 1000000)
    sc.read("c0_head", CP_CTX_HEAD)
    sc.read("c0_fault", CP_CTX_FAULT)
    sc.read("c0_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("c0_mode", CP_CTX_RING_MODE)
    sc.read("c0_packets", CP_PKT_PACKETS)
    sc.read("c0_payloads", CP_PKT_PAYLOAD_DWORDS)
    sc.read("c0_pkt_faults", CP_PKT_FAULTS)
    sc.read("c0_vm_requests", CP_VM_REQUESTS)
    sc.dump(0x2000, 128, os.path.join(out_dir, "packet_c_a.bin"))
    sc.dump(PA_TS_A + TS_OFF, 8, os.path.join(out_dir, "packet_ts_a.bin"))

    # --- stage 2: translated packet ring on context 1 (same VAs, private PA).
    sc.s64(ROOT_T + 0, PTE_ID_1G)
    sc.s64(ROOT_T + 8, ((L1_T >> 12) << 10) | PTE_V)
    sc.s64(L1_T + 0, ((L0_T >> 12) << 10) | PTE_V)
    put_leaf(sc, L0_T, 0, PA_RING_B, PTE_RWAD)
    put_leaf(sc, L0_T, 1, PA_DESC_B, PTE_RWAD)
    put_leaf(sc, L0_T, 2, PA_TS_B, PTE_RWAD)
    off = 0
    off = put_words(sc, PA_RING_B, off, pb.nop())
    off = put_words(sc, PA_RING_B, off, pb.dispatch(VA_DESC))
    off = put_words(sc, PA_RING_B, off, pb.fence(0xB1))
    off = put_words(sc, PA_RING_B, off, pb.timestamp(VA_TS + TS_OFF))
    put_dispatch_desc(sc, PA_DESC_B, 1, 32)
    sc.s64(PA_TS_B + TS_OFF, 0)
    config_ctx(sc, 1, VA_RING, off, ROOT_T, 3, 0x21, True, True)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, off, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xB1, 1000000)
    sc.read("c1_head", CP_CTX_HEAD)
    sc.read("c1_fault", CP_CTX_FAULT)
    sc.read("c1_mode", CP_CTX_RING_MODE)
    sc.read("c1_vm_requests", CP_VM_REQUESTS)
    sc.read("c1_vm_hits", CP_VM_TLB_HITS)
    sc.read("c1_vm_walks", CP_VM_WALKS)
    sc.read("c1_vm_faults", CP_VM_FAULTS)
    sc.dump(0x2000, 128, os.path.join(out_dir, "packet_c_b.bin"))
    sc.dump(PA_TS_B + TS_OFF, 8, os.path.join(out_dir, "packet_ts_b.bin"))
    # Physical alias VA_RING is not backed at the huge VA; only translated
    # PAs should have been touched (checked by the CP-VM counters and dump).

    # --- stage 3: bad header type on context 2, evidence and recovery.
    bad_hdr = (2 << 30) | (1 << 16) | pb.PKT_NOP
    sc.s(PA_RING_F + 0, bad_hdr)
    sc.s(PA_RING_F + 4, 0)
    config_ctx(sc, 2, PA_RING_F, 8, 0, 2, 0x32, False, True)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, pb.FAULT_PKT_BAD_TYPE, 1000000)
    sc.read("c2_fault", CP_CTX_FAULT)
    sc.read("c2_head", CP_CTX_HEAD)
    sc.read("c2_fopcode", CP_CTX_FAULT_OPCODE)
    sc.read("c2_faddr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("c2_faddr_hi", CP_CTX_FAULT_ADDR_HI)
    sc.read("c2_finfo", CP_CTX_FAULT_INFO)
    sc.read("c2_fhdr", CP_CTX_FAULT_PKT_HDR)
    sc.read("c2_foff", CP_CTX_FAULT_PKT_OFF)
    sc.read("c2_pkt_faults", CP_PKT_FAULTS)
    # Repair the header in place to a valid 8-byte NOP packet and clearFault.
    good = pb.nop()
    sc.s(PA_RING_F + 0, good[0])
    sc.s(PA_RING_F + 4, good[1])
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 8, 1000000)
    sc.read("c2_rec_fault", CP_CTX_FAULT)
    sc.read("c2_rec_head", CP_CTX_HEAD)
    sc.read("c2_rec_fhdr", CP_CTX_FAULT_PKT_HDR)
    sc.read("c2_rec_foff", CP_CTX_FAULT_PKT_OFF)
    sc.read("c2_packets", CP_PKT_PACKETS)
    sc.read("c2_payloads", CP_PKT_PAYLOAD_DWORDS)
    sc.lines.append("E")
    return sc


def run_sim(sim: str, image: str, script_path: str, read_names: list[str],
            max_cycles: int) -> tuple[str, dict[str, int]]:
    cmd = [sim, "--image", image, "--script", script_path,
           "--max-cycles", str(max_cycles)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")
    values = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(values) != len(read_names):
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL expected {len(read_names)} RG reads, parsed {len(values)}")
    return out, dict(zip(read_names, values))


def u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little")


def u64(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 8], "little")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", ""))
    ap.add_argument("--max-cycles", type=int, default=2000000)
    args = ap.parse_args()
    sim = args.sim or os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        print(f"SKIP: simulator not available at {sim} "
              "(set AURORA_SIM or run scripts/build_sim.sh)")
        return 77

    build = os.path.join(ROOT, "build", "packet")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(ROOT, "tests/programs/vecadd.s")
    image = os.path.join(build, "vecadd_packet.img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", os.path.join(build, "vecadd_packet.hex"), "--image", image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))

    sc = build_script(build)
    script_path = os.path.join(build, "packet.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    out, regs = run_sim(sim, image, script_path,
                        [name for name, _addr in sc.reads],
                        args.max_cycles)

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    out_a = open(os.path.join(build, "packet_c_a.bin"), "rb").read()
    out_b = open(os.path.join(build, "packet_c_b.bin"), "rb").read()
    ts_a = open(os.path.join(build, "packet_ts_a.bin"), "rb").read()
    ts_b = open(os.path.join(build, "packet_ts_b.bin"), "rb").read()
    need(len(out_a) == 128 and len(out_b) == 128, "output dump sizes")
    for i in range(32):
        need(u32(out_a, 4 * i) == i,
             f"stage1 vecadd C[{i}]={u32(out_a, 4 * i)}, expected {i}")
        need(u32(out_b, 4 * i) == i,
             f"stage2 vecadd C[{i}]={u32(out_b, 4 * i)}, expected {i}")
    need(u64(ts_a, 0) != 0, "stage1 packet TIMESTAMP did not write")
    need(u64(ts_b, 0) != 0, "stage2 translated packet TIMESTAMP did not write")

    need(regs["cap"] == pb.PKT_CAP,
         f"CP_PKT_CAP=0x{regs['cap']:x}, expected 0x{pb.PKT_CAP:x}")
    need(regs["opcodes"] == pb.PKT_OPCODE_BITMAP,
         f"CP_PKT_OPCODES=0x{regs['opcodes']:x}")

    need(regs["c0_fault"] == 0, f"ctx0 fault=0x{regs['c0_fault']:x}")
    need(regs["c0_head"] & 0xFFFFFFFF == 0x40,
         f"ctx0 head=0x{regs['c0_head']:x}, expected 0x40")
    need(regs["c0_fence"] & 0xFFFFFFFF == 0xA2,
         f"ctx0 fence-after ack=0x{regs['c0_fence']:x}, expected 0xA2")
    need(regs["c0_mode"] == 1, "ctx0 ring mode readback != packet")
    need(regs["c0_packets"] == 5,
         f"ctx0 packet counter={regs['c0_packets']}, expected 5")
    need(regs["c0_payloads"] == 11,
         f"ctx0 payload counter={regs['c0_payloads']}, expected 11")
    need(regs["c0_pkt_faults"] == 0, "ctx0 packet fault counter != 0")
    need(regs["c0_vm_requests"] == 0,
         "physical packet context advanced CP_VM requests")

    need(regs["c1_fault"] == 0, f"ctx1 fault=0x{regs['c1_fault']:x}")
    need(regs["c1_head"] & 0xFFFFFFFF == 0x38,
         f"ctx1 head=0x{regs['c1_head']:x}, expected 0x38")
    need(regs["c1_mode"] == 1, "ctx1 ring mode readback != packet")
    need(regs["c1_vm_requests"] > 0, "ctx1 CP_VM_REQUESTS did not advance")
    need(regs["c1_vm_walks"] >= 2, "ctx1 CP_VM_WALKS < 2")
    need(regs["c1_vm_faults"] == 0, "ctx1 CP_VM_FAULTS != 0")

    need(regs["c2_fault"] == pb.FAULT_PKT_BAD_TYPE,
         f"ctx2 fault=0x{regs['c2_fault']:x}, expected 0x4c")
    need(regs["c2_head"] & 0xFFFFFFFF == 0, "ctx2 fault moved head")
    need(regs["c2_fopcode"] == pb.PKT_NOP,
         f"ctx2 fault opcode={regs['c2_fopcode']}")
    need(regs["c2_faddr_lo"] == PA_RING_F and regs["c2_faddr_hi"] == 0,
         f"ctx2 fault addr=0x{regs['c2_faddr_hi']:x}{regs['c2_faddr_lo']:08x}")
    bad_hdr = (2 << 30) | (1 << 16) | pb.PKT_NOP
    need(regs["c2_fhdr"] == bad_hdr,
         f"ctx2 fault header=0x{regs['c2_fhdr']:x}, expected 0x{bad_hdr:x}")
    need(regs["c2_foff"] == 0, "ctx2 fault offset != 0")
    info = regs["c2_finfo"]
    need((info & 1) == 1 and ((info >> 1) & 0xF) == 2,
         f"ctx2 fault info valid/ctx mismatch: 0x{info:x}")
    need(regs["c2_pkt_faults"] == 1,
         f"ctx2 packet fault counter={regs['c2_pkt_faults']}, expected 1")

    need(regs["c2_rec_fault"] == 0,
         f"ctx2 recovery fault=0x{regs['c2_rec_fault']:x}")
    need(regs["c2_rec_head"] & 0xFFFFFFFF == 8,
         f"ctx2 recovery head=0x{regs['c2_rec_head']:x}, expected 8")
    need(regs["c2_rec_fhdr"] == 0 and regs["c2_rec_foff"] == 0,
         "clearFault did not clear packet fault evidence")
    need(regs["c2_packets"] == 10,
         f"total packet counter={regs['c2_packets']}, expected 10")
    need(regs["c2_payloads"] == 22,
         f"total payload counter={regs['c2_payloads']}, expected 22")

    print(f"PASS packet: vecadd 32/32 (physical+translated), "
          f"cap=0x{regs['cap']:x} opcodes=0x{regs['opcodes']:x}, "
          f"c0 packets={regs['c0_packets']} payloads={regs['c0_payloads']}, "
          f"c1 vm req={regs['c1_vm_requests']} walks={regs['c1_vm_walks']}, "
          f"fault=0x{regs['c2_fault']:x} recovered head=0x{regs['c2_rec_head']:x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
