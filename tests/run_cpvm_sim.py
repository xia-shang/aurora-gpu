#!/usr/bin/env python3
"""A1a CP-side unified virtual memory RTL system test.

Runs the full Verilator AuroraTop through a script that builds Sv39 page
tables in device memory and programs CP context page-table records. It covers:

* context 0 with ptEnable=1: a ring, DISPATCH descriptor and TIMESTAMP target
  mapped at VA 0x4000_0000 to private physical pages (VA != PA), running a
  real vecadd kernel through the CU (identity-mapped by the same root) and
  writing the TIMESTAMP to its translated physical page;
* context 1 reusing the same ring/descriptor/TIMESTAMP VAs with a private
  page table root and the same ASID: automatic flush-by-ASID must fetch its
  private ring and write only its private TIMESTAMP page;
* context 2 with an unmapped ring root: precise CP-VM fault 0x49 with detailed
  invalid-PTE code 2, fault address/head evidence, and clearFault recovery
  after installing an identity leaf and issuing CP_VM_FLUSH;
* the CP_VM_* translation counters/evidence MMIO window (0x1600..0x1630) and
  the vecadd output bytes.

Exit code 77 (SKIP) when the simulator is not available, so the CTest row is
skippable without AURORA_SIM.

Usage (from the repository root, after scripts/build_sim.sh)::

    python3 tests/run_cpvm_sim.py
    python3 tests/run_cpvm_sim.py --sim build/obj_dir/aurora_sim
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler  # noqa: E402

# Host-visible registers (Host.scala).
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

# Virtual and physical pages used by the script.
VA_RING = 0x40000000
VA_DESC = 0x40001000
VA_TS = 0x40002000
TS_OFF = 0x008

PA_RING = 0x40000
PA_DESC = 0x41000
PA_TS = 0x42000
PA_RING_B = 0x44000
PA_DESC_B = 0x45000
PA_TS_B = 0x46000
PA_RING_REC = 0x3A000

ROOT_A, L1_A, L0_A = 0x30000, 0x31000, 0x32000
ROOT_B, L1_B, L0_B = 0x33000, 0x34000, 0x35000
ROOT_C = 0x36000

PTE_V = 0x001
PTE_R = 0x002
PTE_W = 0x004
PTE_X = 0x008
PTE_A = 0x040
PTE_D = 0x080
PTE_ID_1G = PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D  # 0xcf, PPN=0
PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D            # 0xc7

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
        self.s(addr, value & 0xffffffff)
        self.s(addr + 4, (value >> 32) & 0xffffffff)

    def s64nz(self, addr: int, value: int) -> None:
        self.s64(addr, value)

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


def put_cmd(sc: Script, base: int, off: int, opcode: int, size: int,
            payload: int) -> None:
    sc.s(base + off + 0x0, opcode)
    sc.s(base + off + 0x4, (size & 0xFFFF) << 16)
    sc.s(base + off + 0x8, payload & 0xFFFFFFFF)
    hi = (payload >> 32) & 0xFFFFFFFF
    if hi:
        sc.s(base + off + 0xC, hi)


def put_dispatch_desc(sc: Script, base: int, grid: int, block: int) -> None:
    # code_addr=0 (low and high already zero), entry_pc=0, const_addr=0.
    sc.s(base + 0x20, grid)
    sc.s(base + 0x24, 1)
    sc.s(base + 0x28, 1)
    sc.s(base + 0x2C, block)
    sc.s(base + 0x30, 1)
    sc.s(base + 0x34, 1)


def put_leaf(sc: Script, table: int, idx: int, pa: int, flags: int) -> None:
    sc.s64(table + 8 * idx, ((pa >> 12) << 10) | flags)


def config_ctx(sc: Script, ctx: int, base: int, tail: int, root: int,
               asid: int, vmid: int, enable_pt: bool = True) -> None:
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
    sc.w(CP_CTX_TAIL, tail)


def build_script(out_dir: str) -> Script:
    sc = Script()

    # --- Sv39 trees: identity 1 GiB leaf for low kernel/data addresses and
    # remapped leaves for VA 0x4000_0000 / +0x1000 / +0x2000.
    sc.s64(ROOT_A + 0, PTE_ID_1G)
    sc.s64(ROOT_A + 8, ((L1_A >> 12) << 10) | PTE_V)
    sc.s64(L1_A + 0, ((L0_A >> 12) << 10) | PTE_V)
    put_leaf(sc, L0_A, 0, PA_RING, PTE_RWAD)
    put_leaf(sc, L0_A, 1, PA_DESC, PTE_RWAD)
    put_leaf(sc, L0_A, 2, PA_TS, PTE_RWAD)

    sc.s64(ROOT_B + 0, PTE_ID_1G)
    sc.s64(ROOT_B + 8, ((L1_B >> 12) << 10) | PTE_V)
    sc.s64(L1_B + 0, ((L0_B >> 12) << 10) | PTE_V)
    put_leaf(sc, L0_B, 0, PA_RING_B, PTE_RWAD)
    put_leaf(sc, L0_B, 1, PA_DESC_B, PTE_RWAD)
    put_leaf(sc, L0_B, 2, PA_TS_B, PTE_RWAD)

    # Root C starts unmapped (all zero) and is repaired during recovery.

    # --- rings and descriptors.
    put_cmd(sc, PA_RING, 0x00, 1, 64, VA_DESC)   # DISPATCH
    put_cmd(sc, PA_RING, 0x10, 5, 0, 0xA5)       # FENCE
    put_cmd(sc, PA_RING, 0x20, 7, 0, VA_TS + TS_OFF)  # TIMESTAMP
    put_dispatch_desc(sc, PA_DESC, 1, 32)

    put_cmd(sc, PA_RING_B, 0x00, 5, 0, 0xBEEF)   # FENCE
    put_cmd(sc, PA_RING_B, 0x10, 7, 0, VA_TS + TS_OFF)  # TIMESTAMP

    # Recovery ring for ctx2: NOP at 0x00 (zeros), FENCE at 0x10.
    put_cmd(sc, PA_RING_REC, 0x10, 5, 0, 0xCC)

    # --- stage 1: context 0 with translated ring/descriptor/TIMESTAMP.
    config_ctx(sc, 0, VA_RING, 0x30, ROOT_A, 3, 0x11)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x30, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xA5, 1000000)
    sc.read("c0_head", CP_CTX_HEAD)
    sc.read("c0_fault", CP_CTX_FAULT)
    sc.read("c0_vm_requests", CP_VM_REQUESTS)
    sc.read("c0_vm_hits", CP_VM_TLB_HITS)
    sc.read("c0_vm_misses", CP_VM_TLB_MISSES)
    sc.read("c0_vm_walks", CP_VM_WALKS)
    sc.read("c0_vm_walk_lines", CP_VM_WALK_LINES)
    sc.read("c0_vm_faults", CP_VM_FAULTS)
    sc.read("c0_vm_flush_asid", CP_VM_FLUSH_ASID_COUNT)
    out_path = os.path.join(out_dir, "cpvm_c.out")
    ts_a_path = os.path.join(out_dir, "cpvm_ts_a_before.bin")
    sc.dump(0x2000, 128, out_path)
    sc.dump(PA_TS + TS_OFF, 8, ts_a_path)

    # --- stage 2: context 1, same VA/ASID, private root/pages.
    sc.w(CP_CTX_ENABLE, 0)
    config_ctx(sc, 1, VA_RING, 0x20, ROOT_B, 3, 0x22)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xBEEF, 1000000)
    sc.read("c1_head", CP_CTX_HEAD)
    sc.read("c1_fault", CP_CTX_FAULT)
    sc.read("c1_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("c1_vm_faults", CP_VM_FAULTS)
    sc.read("c1_vm_flush_asid", CP_VM_FLUSH_ASID_COUNT)
    ts_a2_path = os.path.join(out_dir, "cpvm_ts_a_after.bin")
    ts_b_path = os.path.join(out_dir, "cpvm_ts_b.bin")
    sc.dump(PA_TS + TS_OFF, 8, ts_a2_path)
    sc.dump(PA_TS_B + TS_OFF, 8, ts_b_path)

    # --- stage 3: context 2 faults on an unmapped ring, then recovers.
    sc.w(CP_CTX_ENABLE, 0)
    config_ctx(sc, 2, VA_RING, 0x10, ROOT_C, 5, 0x33)
    sc.w(CP_CTX_ENABLE, 1)
    sc.wait_eq(CP_CTX_FAULT, 0xFF, 0x49, 1000000)
    sc.read("c2_fault", CP_CTX_FAULT)
    sc.read("c2_head", CP_CTX_HEAD)
    sc.read("c2_faddr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("c2_faddr_hi", CP_CTX_FAULT_ADDR_HI)
    sc.read("c2_fopcode", CP_CTX_FAULT_OPCODE)
    sc.read("c2_finfo", CP_CTX_FAULT_INFO)
    sc.read("c2_last_code", CP_VM_LAST_FAULT_CODE)
    sc.read("c2_last_lo", CP_VM_LAST_FAULT_ADDR_LO)
    sc.read("c2_last_hi", CP_VM_LAST_FAULT_ADDR_HI)
    sc.read("c2_vm_faults", CP_VM_FAULTS)

    # Repair root C with a 1 GiB identity leaf, shoot the CP TLB down through
    # the host CP_VM_FLUSH register, point ctx2 at an identity-mapped recovery
    # ring, then clearFault to resume at the saved head.
    sc.s64(ROOT_C + 0, PTE_ID_1G)
    sc.w(CP_VM_FLUSH, 1)
    sc.w(CP_CTX_BASE_LO, PA_RING_REC)
    sc.w(CP_CTX_BASE_HI, 0)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0x20)
    sc.w(CP_CTX_CLEAR_FAULT, 1)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, 0x20, 1000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 0xCC, 1000000)
    sc.read("c2_rec_fault", CP_CTX_FAULT)
    sc.read("c2_rec_head", CP_CTX_HEAD)
    sc.read("c2_rec_fence", CP_CTX_FENCE_ACK_LO)
    sc.read("c2_rec_finfo", CP_CTX_FAULT_INFO)
    sc.read("c2_rec_faddr_lo", CP_CTX_FAULT_ADDR_LO)
    sc.read("c2_vm_flush_all", CP_VM_FLUSH_ALL_COUNT)
    sc.read("c2_vm_faults_after", CP_VM_FAULTS)
    sc.read("c2_last_code_after", CP_VM_LAST_FAULT_CODE)
    sc.lines.append("E")
    return sc


def run_sim(sim: str, image: str, script_path: str, read_names: list[str],
            max_cycles: int) -> tuple[str, dict[str, int]]:
    cmd = [
        sim, "--image", image, "--script", script_path,
        "--max-cycles", str(max_cycles),
    ]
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

    build = os.path.join(ROOT, "build", "cpvm")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(ROOT, "tests/programs/vecadd.s")
    image = os.path.join(build, "vecadd_cpvm.img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", os.path.join(build, "vecadd_cpvm.hex"), "--image", image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))

    sc = build_script(build)
    script_path = os.path.join(build, "cpvm.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    out, regs = run_sim(sim, image, script_path,
                        [name for name, _addr in sc.reads],
                        args.max_cycles)

    # --- output / timestamp invariants.
    out_path = os.path.join(build, "cpvm_c.out")
    try:
        outdata = open(out_path, "rb").read()
        ts_a_before = open(os.path.join(build, "cpvm_ts_a_before.bin"), "rb").read()
        ts_a_after = open(os.path.join(build, "cpvm_ts_a_after.bin"), "rb").read()
        ts_b = open(os.path.join(build, "cpvm_ts_b.bin"), "rb").read()
    except OSError:
        sys.stderr.write(out)
        raise SystemExit("FAIL missing script dump files")
    if len(outdata) != 128:
        raise SystemExit(f"FAIL output dump size {len(outdata)} != 128")
    for i in range(32):
        got = u32(outdata, 4 * i)
        if got != i:
            sys.stderr.write(out)
            raise SystemExit(
                f"FAIL vecadd C[{i}] = {got}, expected {i} "
                "(CP-VM/DISPATCH path mismatch)")
    ts_a_val = u64(ts_a_before, 0)
    ts_a_after_val = u64(ts_a_after, 0)
    ts_b_val = u64(ts_b, 0)
    if ts_a_val == 0 or ts_a_after_val != ts_a_val:
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL ctx0 TIMESTAMP not isolated: before=0x{ts_a_val:x} "
            f"after=0x{ts_a_after_val:x}")
    if ts_b_val == 0:
        sys.stderr.write(out)
        raise SystemExit("FAIL ctx1 translated TIMESTAMP did not write its private page")

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    # --- stage 1 evidence.
    need(regs["c0_fault"] == 0, f"ctx0 fault=0x{regs['c0_fault']:x}")
    need(regs["c0_head"] & 0xFFFFFFFF == 0x30,
         f"ctx0 head=0x{regs['c0_head']:x}, expected 0x30")
    need(regs["c0_vm_requests"] > 0, "ctx0 CP_VM_REQUESTS did not advance")
    need(regs["c0_vm_hits"] > 0, "ctx0 CP_VM_TLB_HITS did not advance")
    need(regs["c0_vm_misses"] >= 2, "ctx0 CP_VM_TLB_MISSES < 2")
    need(regs["c0_vm_walks"] >= 2, "ctx0 CP_VM_WALKS < 2")
    need(regs["c0_vm_walk_lines"] > 0, "ctx0 CP_VM_WALK_LINES == 0")
    need(regs["c0_vm_faults"] == 0, "ctx0 CP_VM_FAULTS != 0")
    need(regs["c0_vm_flush_asid"] >= 1,
         "first translated context did not pulse flush-by-ASID")

    # --- stage 2 evidence.
    need(regs["c1_fault"] == 0, f"ctx1 fault=0x{regs['c1_fault']:x}")
    need(regs["c1_head"] & 0xFFFFFFFF == 0x20,
         f"ctx1 head=0x{regs['c1_head']:x}, expected 0x20")
    need(regs["c1_fence"] & 0xFFFFFFFF == 0xBEEF,
         f"ctx1 fence ack=0x{regs['c1_fence']:x}, expected 0xBEEF")
    need(regs["c1_vm_faults"] == 0, "ctx1 added CP_VM_FAULTS")
    need(regs["c1_vm_flush_asid"] >= regs["c0_vm_flush_asid"] + 1,
         "same-ASID root change did not add a flush-by-ASID pulse")

    # --- stage 3 fault evidence: VmRing=0x49, detailed invalid-PTE=2, load,
    # ctx id 2, VA=0x4000_0000, opcode 0 (header never arrived).
    need(regs["c2_fault"] == 0x49, f"ctx2 fault=0x{regs['c2_fault']:x}")
    need(regs["c2_head"] & 0xFFFFFFFF == 0, "ctx2 fault moved head")
    need(regs["c2_faddr_lo"] == VA_RING and regs["c2_faddr_hi"] == 0,
         f"ctx2 fault addr=0x{regs['c2_faddr_hi']:x}{regs['c2_faddr_lo']:08x}")
    need(regs["c2_fopcode"] == 0, "ctx2 fault opcode != 0")
    info = regs["c2_finfo"]
    need((info & 1) == 1, f"ctx2 fault info valid clear: 0x{info:x}")
    need(((info >> 1) & 0xF) == 2, f"ctx2 fault info context: 0x{info:x}")
    need(((info >> 15) & 3) == 1, f"ctx2 fault info access != load: 0x{info:x}")
    need(((info >> 17) & 0xFF) == 2,
         f"ctx2 fault info detailed MMU code != 2: 0x{info:x}")
    need(regs["c2_last_code"] == 0x102,
         f"CP_VM_LAST_FAULT_CODE=0x{regs['c2_last_code']:x}, expected 0x102")
    need(regs["c2_last_lo"] == VA_RING and regs["c2_last_hi"] == 0,
         "CP_VM_LAST_FAULT_ADDR mismatch")
    need(regs["c2_vm_faults"] >= 1, "CP_VM_FAULTS did not count the fault")

    # --- recovery evidence.
    need(regs["c2_rec_fault"] == 0, "ctx2 clearFault did not clear the fault")
    need(regs["c2_rec_head"] & 0xFFFFFFFF == 0x20,
         f"ctx2 recovery head=0x{regs['c2_rec_head']:x}")
    need(regs["c2_rec_fence"] & 0xFFFFFFFF == 0xCC,
         f"ctx2 recovery fence=0x{regs['c2_rec_fence']:x}")
    need(regs["c2_rec_finfo"] == 0, "ctx2 clearFault did not clear fault evidence")
    need(regs["c2_rec_faddr_lo"] == 0, "ctx2 clearFault did not clear fault address")
    need(regs["c2_vm_flush_all"] >= 1, "CP_VM_FLUSH was not counted")
    need(regs["c2_vm_faults_after"] == regs["c2_vm_faults"],
         "recovery changed CP_VM_FAULTS")
    need(regs["c2_last_code_after"] == 0x102,
         "CP_VM last-fault record did not survive recovery")

    print(f"PASS cpvm: vecadd 32/32, ctx0 req={regs['c0_vm_requests']} "
          f"hit={regs['c0_vm_hits']} miss={regs['c0_vm_misses']} "
          f"walks={regs['c0_vm_walks']} lines={regs['c0_vm_walk_lines']} "
          f"flushAsid={regs['c1_vm_flush_asid']} "
          f"fault=0x{regs['c2_fault']:x}(ctx2) "
          f"tsA=0x{ts_a_val:x} tsB=0x{ts_b_val:x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
