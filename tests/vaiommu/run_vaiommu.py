#!/usr/bin/env python3
"""Directed + random RTL/model differential for the bounded Vaiommu slice.

Elaborates ``aurora.VaiommuGen``, builds ``tests/vaiommu/tb_vaiommu.cpp`` with
Verilator, and drives the generated RTL over stdin with the independent
Python model in ``tests/vaiommu/model.py``.

Covers capability/reset, Sv39/Sv48 four-level walks, superpages, canonical
and PTE negative matrices, engine/access validation, hardware A/D update
(writeback and atomic OR persistence, walk and TLB-hit), nested two-stage
per-stage fault attribution and stage-2 range/config rejection, scanout
supported formats/loud feature rejects/fault reporting, scoped flush and
stale-epoch behavior, and seeded random differential vectors.

Exit code 77 when Verilator is unavailable and ``--skip-if-missing`` is set.

    python3 tests/vaiommu/run_vaiommu.py [--skip-build]
"""
from __future__ import annotations

import argparse
import fcntl
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = os.path.join(ROOT, "hw", "build", "vaiommu")
RTL_DIR = os.path.join(ROOT, "hw", "build", "rtl-vaiommu-unit")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "vaiommu_tb")
LOCK = "/tmp/opencode/aurora-build.lock"
sys.path.insert(0, os.path.join(ROOT, "tests", "vaiommu"))
import model as vm  # noqa: E402


class Rtl:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [SIM], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1)

    def _write(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _send(self, line: str) -> str:
        self._write(line)
        assert self.proc.stdout is not None
        out = self.proc.stdout.readline()
        if not out:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"simulator exited unexpectedly ({line}): {err}")
        return out.strip()

    def mw(self, addr: int, value: int) -> None:
        self._write(f"MW {addr:#x} {value:#x}")

    def mr(self, addr: int) -> int:
        got = self._send(f"MR {addr:#x}").split()
        assert got[0] == "MEM"
        return int(got[1], 16)

    def wr(self, word: int, value: int) -> None:
        self._write(f"W {word} {value:#x}")

    def rd(self, word: int) -> int:
        got = self._send(f"R {word}").split()
        assert got[0] == "READ"
        return int(got[1], 16)

    def ticks(self, n: int) -> None:
        self._write(f"T {n}")

    def wait_idle(self, maxc: int = 200000) -> int:
        got = self._send(f"WAIT_IDLE {maxc}").split()
        assert got[0] == "IDLE"
        return int(got[1])

    def wait_memreq(self, n: int, maxc: int = 200000) -> tuple[int, int]:
        got = self._send(f"WAIT_MEMREQ {n} {maxc}").split()
        assert got[0] == "MEMREQ"
        return int(got[1]), int(got[2])

    def memreqs(self) -> int:
        got = self._send("MEMREQS").split()
        assert got[0] == "MEMREQ"
        return int(got[1])

    def close(self) -> None:
        try:
            self._send("QUIT")
        except Exception:
            pass
        self.proc.wait(timeout=20)


class Harness:
    """Keeps the RTL simulator and Python model synchronized at command
    boundaries (wait for RTL idle after CMD writes)."""
    def __init__(self) -> None:
        self.rtl = Rtl()
        self.mem = vm.Memory(1 << 22)
        self.model = vm.VaiommuModel(self.mem)
        self.checks = 0
        self.case_tag = ""

    def close(self) -> None:
        self.rtl.close()

    def check(self, cond: bool, what: str) -> None:
        self.checks += 1
        if not cond:
            raise AssertionError(f"{self.case_tag}: {what}")

    def preload64(self, addr: int, value: int, apply_rtl: bool = True) -> None:
        self.mem.write64(addr, value)
        if apply_rtl:
            self.rtl.mw(addr, value)

    def put_pte(self, table: int, index: int, value: int) -> None:
        self.preload64(table + 8 * index, value)

    def sync_regs(self) -> None:
        for w in (1, 3, 4, 5, 6, 7, 8, 9, 10, 11):
            self.rtl.wr(w, self.model.read(w))

    def write_reg(self, word: int, value: int) -> None:
        self.model.write(word, value)
        self.rtl.wr(word, value)

    def wait_idle(self) -> None:
        self.rtl.wait_idle()

    def command(self, value: int, wait: bool = True) -> None:
        self.model.write(vm.CMD, value)
        self.rtl.wr(vm.CMD, value)
        if wait:
            self.rtl.wait_idle()

    def compare_state(self, what: str = "") -> None:
        for word, name in ((vm.STATUS, "status"), (vm.RESULT_LO, "result_lo"),
                           (vm.GPA_LO, "gpa_lo"), (vm.DIAG, "diag")):
            got = self.rtl.rd(word)
            want = self.model.read(word)
            self.check(got == want,
                       f"{what} {name}: rtl={got:#010x} model={want:#010x}")

    def compare_mem64(self, addr: int, what: str = "") -> None:
        got = self.rtl.mr(addr)
        want = self.mem.read64(addr)
        self.check(got == want,
                   f"{what} mem[{addr:#x}]: rtl={got:#018x} model={want:#018x}")

    def sync_beats(self, what: str = "") -> None:
        self.rtl._write("BEATS")
        assert self.rtl.proc.stdout is not None
        head = self.rtl.proc.stdout.readline().split()
        self.check(bool(head) and head[0] == "BEATS", f"{what} BEATS header")
        n = int(head[1]) if len(head) > 1 else 0
        rt = []
        for _ in range(n):
            p = self.rtl.proc.stdout.readline().split()
            self.check(bool(p) and p[0] == "BEAT", f"{what} BEAT line")
            words = [int(x, 16) for x in p[5:]]
            data = 0
            for i, w in enumerate(words):
                data |= w << (32 * i)
            rt.append(dict(hpa=int(p[1]), gpa=int(p[2]), page=int(p[3]),
                           last=int(p[4]), data=data))
        mt = list(self.model.scan_beats)
        self.check(rt == mt, f"{what} beats rtl={rt} model={mt}")

    def config_xlate(self, *, mode1=9, root1=0x10000, mode2=9, root2=0,
                     s2=False, nested=False, hwad=True, atomic=False,
                     sum_=False, mxr=False, shared=False, hold=False,
                     engine=0, access=1, user=0, ctx=0, asid=1, vmid=2,
                     va=0) -> None:
        ctl = ((1) | (int(hold) << 1) | (int(hwad) << 3) |
               (int(atomic) << 4) | (int(s2) << 5) | (int(nested) << 6) |
               (int(shared) << 7) | (int(sum_) << 8) | (int(mxr) << 9))
        self.write_reg(vm.CTL, ctl)
        self.write_reg(vm.DESC, vm.make_desc(engine, access, user, ctx,
                                             asid, vmid))
        self.write_reg(vm.VA_LO, va & 0xFFFFFFFF)
        self.write_reg(vm.VA_HI, (va >> 32) & 0xFFFFFFFF)
        satp1 = vm.make_satp(mode1, root1)
        satp2 = vm.make_satp(mode2, root2)
        self.write_reg(vm.SATP1_LO, satp1 & 0xFFFFFFFF)
        self.write_reg(vm.SATP1_HI, (satp1 >> 32) & 0xFFFFFFFF)
        self.write_reg(vm.SATP2_LO, satp2 & 0xFFFFFFFF)
        self.write_reg(vm.SATP2_HI, (satp2 >> 32) & 0xFFFFFFFF)

    def xlate(self, **kw) -> None:
        self.config_xlate(**kw)
        self.write_reg(vm.RANGE, 0)
        self.command(0x4 | 0x100)
        self.command(1)

    def setup_sv48_4k(self, base: int = 0x10000, pa: int = 0x20000,
                      flags: int = vm.PTE_V | vm.PTE_R | vm.PTE_W | vm.PTE_X |
                      vm.PTE_A | vm.PTE_D,
                      asid: int = 1, vmid: int = 2) -> int:
        # Returns VA with VPN[3]=1, VPN[2]=2, VPN[1]=3, VPN[0]=4.
        l3, l2, l1, l0 = base, base + 0x1000, base + 0x2000, base + 0x3000
        va = ((1 << 39) | (2 << 30) | (3 << 21) | (4 << 12)) | 0x234
        self.put_pte(l3, 1, vm.make_pte(l2, vm.PTE_V))
        self.put_pte(l2, 2, vm.make_pte(l1, vm.PTE_V))
        self.put_pte(l1, 3, vm.make_pte(l0, vm.PTE_V))
        self.put_pte(l0, 4, vm.make_pte(pa, flags))
        return va

    def setup_sv39_4k(self, base: int = 0x40000, pa: int = 0x50000,
                      flags: int = vm.PTE_V | vm.PTE_R | vm.PTE_W | vm.PTE_X |
                      vm.PTE_A | vm.PTE_D) -> int:
        l2, l1, l0 = base, base + 0x1000, base + 0x2000
        va = (5 << 30) | (6 << 21) | (7 << 12) | 0x345
        self.put_pte(l2, 5, vm.make_pte(l1, vm.PTE_V))
        self.put_pte(l1, 6, vm.make_pte(l0, vm.PTE_V))
        self.put_pte(l0, 7, vm.make_pte(pa, flags))
        return va

    def setup_nested(self, root2: int = 0x50000) -> int:
        # Stage-2 root maps stage-1 table GPAs 0x60000..0x63000 -> HPAs
        # 0x70000..0x73000 and data GPA 0x40000 -> HPA 0x90000.
        s2_l2, s2_l1, s2_l0 = root2 + 0x1000, root2 + 0x2000, root2 + 0x3000
        self.put_pte(root2, 0, vm.make_pte(s2_l2, vm.PTE_V))
        self.put_pte(s2_l2, 0, vm.make_pte(s2_l1, vm.PTE_V))
        self.put_pte(s2_l1, 0, vm.make_pte(s2_l0, vm.PTE_V))
        ra_flags = vm.PTE_V | vm.PTE_R | vm.PTE_A
        for i, hpa in enumerate((0x70000, 0x71000, 0x72000, 0x73000)):
            self.put_pte(s2_l0, 0x60 + i, vm.make_pte(hpa, ra_flags))
        self.put_pte(s2_l0, 0x40, vm.make_pte(0x90000,
                                              vm.PTE_V | vm.PTE_R | vm.PTE_W |
                                              vm.PTE_A | vm.PTE_D))
        # Stage-1 tables at GPAs (physically mapped by stage 2).
        va = ((1 << 39) | (2 << 30) | (3 << 21) | (4 << 12)) | 0x234
        self.put_pte(0x70000, 1, vm.make_pte(0x61000, vm.PTE_V))
        self.put_pte(0x71000, 2, vm.make_pte(0x62000, vm.PTE_V))
        self.put_pte(0x72000, 3, vm.make_pte(0x63000, vm.PTE_V))
        self.put_pte(0x73000, 4, vm.make_pte(0x40000,
                                             vm.PTE_V | vm.PTE_R | vm.PTE_W |
                                             vm.PTE_X | vm.PTE_A | vm.PTE_D))
        return va


def run_tests() -> int:
    h = Harness()
    try:
        # --- capability/reset -------------------------------------------
        h.case_tag = "cap"
        h.check(h.rtl.rd(vm.CAP) == vm.CAP_VALUE, "CAP value")
        h.check(h.rtl.rd(vm.CTL) == 0, "CTL reset 0")
        st = h.rtl.rd(vm.STATUS)
        h.check((st & 1) == 0 and ((st >> 1) & 1) == 0 and ((st >> 2) & 1) == 1,
                f"STATUS reset {st:#x}")
        h.check(h.rtl.rd(vm.DIAG) == 0, "DIAG reset 0")

        # --- S4.1 Sv48 four-level + canonical/high-half + engines --------
        h.case_tag = "sv48-basic"
        va = h.setup_sv48_4k(0x10000, 0x20000, asid=1, vmid=2)
        h.xlate(mode1=9, root1=0x10000, va=va, access=0, engine=0)
        h.compare_state("sv48-read")
        h.check(h.model.paddr == 0x20234, f"paddr {h.model.paddr:#x}")
        h.compare_mem64(0x13000 + 8 * 4, "sv48 pte")
        # high-half canonical alias of the same page table (different VPNs)
        h.case_tag = "sv48-highhalf"
        high_base = 0x14000
        l3, l2, l1, l0 = high_base, high_base + 0x1000, high_base + 0x2000, high_base + 0x3000
        h.put_pte(l3, 0x1FF, vm.make_pte(l2, vm.PTE_V))
        h.put_pte(l2, 0x1FF, vm.make_pte(l1, vm.PTE_V))
        h.put_pte(l1, 0x1FF, vm.make_pte(l0, vm.PTE_V))
        h.put_pte(l0, 0x1FF, vm.make_pte(0x21000, vm.PTE_V | vm.PTE_R |
                                         vm.PTE_W | vm.PTE_A | vm.PTE_D))
        hva = ((0xFFFF << 48) | (0x1FF << 39) | (0x1FF << 30) |
               (0x1FF << 21) | (0x1FF << 12) | 0x45)
        h.xlate(mode1=9, root1=high_base, va=hva, access=1)
        h.compare_state("sv48-highhalf")
        h.check(h.model.paddr == 0x21045, f"high paddr {h.model.paddr:#x}")

        # all engines accepted
        for eng in range(6):
            h.case_tag = f"engine-{eng}"
            h.command(0x4 | 0x100)  # flush all + clear fault
            h.config_xlate(mode1=9, root1=high_base, va=hva, access=0,
                           engine=eng, asid=1, vmid=2)
            h.command(1)
            h.compare_state(f"engine {eng}")
            h.check(h.model.paddr == 0x21045, "engine paddr")

        # --- S4.1 negative matrix ---------------------------------------
        h.case_tag = "sv48-noncanonical"
        bad_va = (1 << 48) | (1 << 39) | (2 << 30) | (3 << 21) | (4 << 12)
        h.xlate(mode1=9, root1=0x10000, va=bad_va, access=0)
        h.compare_state("noncanonical")
        h.check(h.model.fault and h.model.fault_code == vm.FAULT_NONCANONICAL,
                "noncanonical fault")

        h.case_tag = "bad-satp"
        h.xlate(mode1=10, root1=0x10000, va=va, access=0)
        h.compare_state("bad mode")
        h.check(h.model.fault_code == vm.FAULT_BAD_SATP, "bad mode fault")
        h.config_xlate(mode1=9, root1=0x10000, va=va, access=0)
        satp_lo = h.model.read(vm.SATP1_LO)
        h.write_reg(vm.SATP1_LO, satp_lo | (1 << 28))
        h.command(1)
        h.compare_state("bad root")
        h.check(h.model.fault_code == vm.FAULT_BAD_SATP, "bad root fault")

        h.case_tag = "bad-engine"
        h.xlate(mode1=9, root1=0x10000, va=va, access=0, engine=6)
        h.compare_state("engine6")
        h.check(h.model.fault_code == vm.FAULT_ENGINE, "engine fault")
        h.xlate(mode1=9, root1=0x10000, va=va, access=3)
        h.compare_state("access3")
        h.check(h.model.fault_code == vm.FAULT_BAD_ACCESS, "access fault")

        h.case_tag = "pte-invalid"
        h.put_pte(0x13000, 4, 0)
        h.xlate(mode1=9, root1=0x10000, va=va, access=0)
        h.compare_state("invalid pte")
        h.check(h.model.fault_code == vm.FAULT_INVALID_PTE, "invalid pte")

        h.case_tag = "pte-reserved"
        h.put_pte(0x13000, 4, vm.make_pte(0x20000, vm.PTE_V | vm.PTE_W | vm.PTE_A))
        h.xlate(mode1=9, root1=0x10000, va=va, access=0)
        h.compare_state("w-no-r")
        h.check(h.model.fault_code == vm.FAULT_RESERVED, "w-no-r")
        h.put_pte(0x13000, 4, vm.make_pte(0x20000, vm.PTE_V | vm.PTE_R |
                                             vm.PTE_A) | (1 << 40))
        h.xlate(mode1=9, root1=0x10000, va=va, access=0)
        h.compare_state("reserved bits")
        h.check(h.model.fault_code == vm.FAULT_RESERVED, "reserved bits")

        h.case_tag = "pte-invalid-level"
        h.put_pte(0x13000, 4, vm.make_pte(0x20000, vm.PTE_V))
        h.xlate(mode1=9, root1=0x10000, va=va, access=0)
        h.compare_state("nonleaf at l0")
        h.check(h.model.fault_code == vm.FAULT_INVALID_LEVEL, "invalid level")

        h.case_tag = "superpage-aligned"
        # Sv48 L2 1 GiB leaf at VPN[2]=7 maps to low physical page; test
        # misalignment loud rejection first.
        sp_root = 0x18000
        sp_l2 = 0x19000
        sp_va = (7 << 30) | (0x11 << 21) | (0x22 << 12) | 0x89
        h.put_pte(sp_root, 0, vm.make_pte(sp_l2, vm.PTE_V))
        h.put_pte(sp_l2, 7, vm.make_pte(0x20000, vm.PTE_V | vm.PTE_R |
                                        vm.PTE_A))
        h.xlate(mode1=9, root1=sp_root, va=sp_va, access=0)
        h.compare_state("misaligned 1g")
        h.check(h.model.fault_code == vm.FAULT_MISALIGNED, "misaligned")
        h.put_pte(sp_l2, 7, vm.make_pte(0x40000000, vm.PTE_V | vm.PTE_R |
                                        vm.PTE_A))
        h.xlate(mode1=9, root1=sp_root, va=sp_va, access=0)
        h.compare_state("aligned 1g")
        h.check(h.model.paddr ==
                (0x40000000 | (sp_va & 0x3FFFFFFF)), "1g paddr")

        # Sv39 still works as a distinct mode/tag.
        h.case_tag = "sv39"
        v39 = h.setup_sv39_4k()
        h.xlate(mode1=8, root1=0x40000, va=v39, access=0, asid=5, vmid=6)
        h.compare_state("sv39")
        h.check(h.model.paddr == 0x50345, "sv39 paddr")

        # --- S4.3 hardware A/D ------------------------------------------
        h.case_tag = "ad-off"
        ad_va = h.setup_sv48_4k(0x1A000, 0x22000,
                                flags=vm.PTE_V | vm.PTE_R | vm.PTE_W | vm.PTE_X,
                                asid=9, vmid=9)
        h.xlate(mode1=9, root1=0x1A000, va=ad_va, access=0, hwad=False,
                asid=9, vmid=9)
        h.compare_state("ad off")
        h.check(h.model.fault_code == vm.FAULT_AD, "ad fault")
        h.compare_mem64(0x1D000 + 8 * 4, "pte unchanged")

        h.case_tag = "ad-writeback"
        h.xlate(mode1=9, root1=0x1A000, va=ad_va, access=0, hwad=True,
                atomic=False, asid=9, vmid=9)
        h.compare_state("ad read")
        h.check(h.model.paddr == 0x22234, "ad paddr")
        h.compare_mem64(0x1D000 + 8 * 4, "pte A set")
        pte = h.mem.read64(0x1D000 + 8 * 4)
        h.check((pte & vm.PTE_A) and not (pte & vm.PTE_D), "A only on read")
        # Write hits TLB entry with D=0 and must update D on the hit without
        # re-walking: only one backing write request is issued.
        h.config_xlate(mode1=9, root1=0x1A000, va=ad_va, access=1, hwad=True,
                       atomic=False, asid=9, vmid=9)
        m0 = h.rtl.memreqs()
        h.command(1)
        m1 = h.rtl.memreqs()
        h.check((m1 - m0) == 1, f"TLB-hit D writeback reqs {m0}->{m1}")
        h.compare_state("ad write hit")
        h.compare_mem64(0x1D000 + 8 * 4, "pte D set on hit")
        pte = h.mem.read64(0x1D000 + 8 * 4)
        h.check(bool(pte & vm.PTE_D), "D set on hit")

        h.case_tag = "ad-atomic"
        at_va = h.setup_sv48_4k(0x1E000, 0x24000,
                                flags=vm.PTE_V | vm.PTE_R | vm.PTE_W | vm.PTE_X,
                                asid=10, vmid=10)
        h.xlate(mode1=9, root1=0x1E000, va=at_va, access=0, hwad=True,
                atomic=True, asid=10, vmid=10)
        h.compare_state("ad atomic read")
        h.config_xlate(mode1=9, root1=0x1E000, va=at_va, access=1, hwad=True,
                       atomic=True, asid=10, vmid=10)
        m0 = h.rtl.memreqs()
        h.command(1)
        m1 = h.rtl.memreqs()
        h.check((m1 - m0) == 1, f"TLB-hit D atomic reqs {m0}->{m1}")
        h.compare_state("ad atomic write hit")
        h.compare_mem64(0x21000 + 8 * 4, "atomic pte")
        pte = h.mem.read64(0x21000 + 8 * 4)
        h.check((pte & (vm.PTE_A | vm.PTE_D)) == (vm.PTE_A | vm.PTE_D),
                "atomic A|D")

        # --- S4.4 nested two-stage --------------------------------------
        h.case_tag = "nested"
        nva = h.setup_nested(0x50000)
        for eng in range(6):
            h.command(0x104)  # flush all + clear fault
            h.xlate(mode1=9, root1=0x60000, mode2=9, root2=0x50000,
                    va=nva, access=1, engine=eng, s2=True, nested=True,
                    hwad=True, asid=11, vmid=12)
            h.compare_state(f"nested eng {eng}")
            h.check(h.model.paddr == 0x90234, f"nested paddr {h.model.paddr:#x}")
            h.check(h.model.gpa == 0x40234, f"nested gpa {h.model.gpa:#x}")
            h.compare_mem64(0x73020, "nested stage1 pte")

        h.case_tag = "s2-config-and-range"
        # nested without stage 2 -> code12 stage2
        h.xlate(mode1=9, root1=0x60000, mode2=9, root2=0x50000,
                va=nva, access=0, s2=False, nested=True, asid=11, vmid=12)
        h.compare_state("nested-no-s2")
        h.check(h.model.fault_code == vm.FAULT_NESTED_CONFIG, "nested cfg")
        # bad stage2 MODE -> code10 stage2
        h.xlate(mode1=9, root1=0x60000, mode2=10, root2=0x50000,
                va=nva, access=0, s2=True, nested=True, asid=11, vmid=12)
        h.compare_state("bad-s2")
        h.check(h.model.fault_code == vm.FAULT_S2_CONFIG, "bad s2")
        # stage-2 range: stage1 leaf GPA bit39 set with Sv39 stage2 -> code11
        rng_root = 0x22000
        rng_l3, rng_l2, rng_l1, rng_l0 = (rng_root, rng_root + 0x1000,
                                          rng_root + 0x2000, rng_root + 0x3000)
        rva = (1 << 39) | (2 << 30) | (3 << 21) | (4 << 12)
        h.put_pte(rng_l3, 1, vm.make_pte(rng_l2, vm.PTE_V))
        h.put_pte(rng_l2, 2, vm.make_pte(rng_l1, vm.PTE_V))
        h.put_pte(rng_l1, 3, vm.make_pte(rng_l0, vm.PTE_V))
        bad_pte = vm.make_pte(1 << 39, vm.PTE_V | vm.PTE_R | vm.PTE_A)
        # PPN bit27 (pte bit37) => GPA bit39 set.
        h.put_pte(rng_l0, 4, bad_pte)
        h.xlate(mode1=9, root1=rng_root, mode2=8, root2=0x26000,
                va=rva, access=0, s2=True, nested=False, asid=13, vmid=13)
        h.compare_state("s2 range")
        h.check(h.model.fault_code == vm.FAULT_S2_RANGE, "range code")
        h.check(h.model.fault_stage == 2, "range stage2")

        # --- S4.2 scanout ------------------------------------------------
        h.case_tag = "scanout-ok"
        sbase = 0x30000
        sva = (5 << 39) | (2 << 30) | (3 << 21) | (4 << 12)
        s_l3, s_l2, s_l1, s_l0 = sbase, sbase + 0x1000, sbase + 0x2000, sbase + 0x3000
        h.put_pte(s_l3, 5, vm.make_pte(s_l2, vm.PTE_V))
        h.put_pte(s_l2, 2, vm.make_pte(s_l1, vm.PTE_V))
        h.put_pte(s_l1, 3, vm.make_pte(s_l0, vm.PTE_V))
        for i in range(2):
            h.put_pte(s_l0, 4 + i, vm.make_pte(0x28000 + i * 0x1000,
                                                vm.PTE_V | vm.PTE_R |
                                                vm.PTE_A))
        for fmt in (0, 1, 2, 3):
            h.case_tag = f"scanout-fmt-{fmt}"
            h.write_reg(vm.CTL, 1 | (1 << 3))
            h.write_reg(vm.DESC, vm.make_desc(asid=1, vmid=2))
            h.write_reg(vm.VA_LO, sva & 0xFFFFFFFF)
            h.write_reg(vm.VA_HI, (sva >> 32) & 0xFFFFFFFF)
            satp = vm.make_satp(9, sbase)
            h.write_reg(vm.SATP1_LO, satp & 0xFFFFFFFF)
            h.write_reg(vm.SATP1_HI, (satp >> 32) & 0xFFFFFFFF)
            h.write_reg(vm.CFG, fmt)
            h.write_reg(vm.RANGE, 2)
            if fmt == 0:
                # Backpressure: hold scanBeat.ready low so the fetched line
                # stalls in sScanReadWait (no beat captured, command busy);
                # releasing ready drains the same ordered beats.
                h.rtl._write("SCANREADY 0")
                h.command(2, wait=False)
                h.rtl.ticks(20)
                h.check((h.rtl.rd(vm.STATUS) & 2) != 0,
                        "scanout backpressure holds busy")
                h.rtl._write("SCANREADY 1")
                h.wait_idle()
            else:
                h.command(2)
            h.compare_state(f"scanout fmt {fmt}")
            h.sync_beats(f"scanout fmt {fmt}")
            h.check(h.model.scanout_done, "scanout done")
            h.check(h.model.paddr == 0x29000, f"scanout paddr {h.model.paddr:#x}")

        h.case_tag = "scanout-reject"
        for cfg, rng, want in (
            (4, 1, vm.FAULT_SCANOUT_FORMAT),
            (1 << 4, 1, vm.FAULT_SCANOUT_FEATURE),
            (1 << 8, 1, vm.FAULT_BAD_DESC),
            (0, 0, vm.FAULT_BAD_RANGE),
            (0, 65, vm.FAULT_BAD_RANGE),
            (0, 1 | (1 << 9), vm.FAULT_BAD_RANGE),
        ):
            h.config_xlate(mode1=9, root1=sbase, va=sva)
            h.write_reg(vm.CFG, cfg)
            h.write_reg(vm.RANGE, rng)
            h.command(2)
            h.compare_state(f"scanout reject {cfg:#x}/{rng:#x}")
            h.sync_beats(f"scanout reject {cfg:#x}/{rng:#x}")
            h.check(h.model.fault_code == want,
                    f"want {want} got {h.model.fault_code}")

        # scanout page 2 fault
        h.case_tag = "scanout-fault-page2"
        h.put_pte(s_l0, 5, 0)
        h.write_reg(vm.RANGE, 0)
        h.command(0x4 | 0x100)  # flush stale TLB/PWC after PTE edit
        h.write_reg(vm.CTL, 1 | (1 << 3))
        h.write_reg(vm.DESC, vm.make_desc(asid=1, vmid=2))
        h.write_reg(vm.VA_LO, sva & 0xFFFFFFFF)
        h.write_reg(vm.VA_HI, (sva >> 32) & 0xFFFFFFFF)
        satp = vm.make_satp(9, sbase)
        h.write_reg(vm.SATP1_LO, satp & 0xFFFFFFFF)
        h.write_reg(vm.SATP1_HI, (satp >> 32) & 0xFFFFFFFF)
        h.write_reg(vm.CFG, 0)
        h.write_reg(vm.RANGE, 2)
        h.command(2)
        h.compare_state("scanout fault")
        h.sync_beats("scanout fault")
        h.check(h.model.fault_code == vm.FAULT_INVALID_PTE, "page2 pte")
        h.check(h.model.fault_stage == 1, "page2 stage1")

        # --- flush validation + fence + clear ---------------------------
        h.case_tag = "fence-and-clear"
        h.config_xlate(mode1=9, root1=sbase, va=sva)
        h.command(1 << 8)
        h.compare_state("clear")
        h.command(1 << 6)
        h.compare_state("fence")
        # invalid flush range (unaligned VA / pages zero) -> BAD_RANGE
        h.write_reg(vm.DESC, vm.make_desc(asid=1, vmid=2))
        h.write_reg(vm.VA_LO, 0x123)
        h.write_reg(vm.VA_HI, 0)
        h.write_reg(vm.RANGE, 1)
        h.command(1 << 5)
        h.compare_state("bad flush va")
        h.check(h.model.fault_code == vm.FAULT_BAD_RANGE, "flush bad va")
        # valid flush increments DIAG flush counter
        h.write_reg(vm.VA_LO, 0)
        h.write_reg(vm.RANGE, 1)
        h.command(1 << 5)
        h.compare_state("valid flush")
        h.check(h.model.flushes > 0, "flush count")

        # --- RTL-only cache/flush/TLB tag evidence ----------------------
        h.case_tag = "rtl-cache-evidence"
        cva = h.setup_sv48_4k(0x1B000, 0x26000,
                              flags=vm.PTE_V | vm.PTE_R | vm.PTE_W |
                              vm.PTE_A | vm.PTE_D, asid=21, vmid=22)
        h.config_xlate(mode1=9, root1=0x1B000, va=cva, access=0, engine=0,
                       asid=21, vmid=22)
        h.command(0x4 | 0x100)  # flush all + clear
        m0 = h.rtl.memreqs()
        h.command(1)
        m1 = h.rtl.memreqs()
        h.check(m1 > m0, "walk reads memory")
        m2 = h.rtl.memreqs()
        h.command(1)
        m3 = h.rtl.memreqs()
        h.check(m3 == m2, f"TLB hit should not read memory ({m2}->{m3})")
        # Remap PTE without flush: TLB hit still returns old PA.
        h.put_pte(0x1E000, 4, vm.make_pte(0x27000, vm.PTE_V | vm.PTE_R |
                                          vm.PTE_W | vm.PTE_A | vm.PTE_D))
        h.command(1)
        h.check(h.rtl.rd(vm.RESULT_LO) == 0x26234, "stale TLB mapping")
        # Flush ASID clears TLB -> new PA.
        h.write_reg(vm.DESC, vm.make_desc(engine=0, asid=21, vmid=22))
        h.write_reg(vm.RANGE, 0)
        h.command(1 << 3)
        h.command(1)
        h.check(h.rtl.rd(vm.RESULT_LO) == 0x27234, "flush-asid remap")
        # Per-engine isolation vs shared tag: remap again and check engine 1.
        h.put_pte(0x1E000, 4, vm.make_pte(0x28000, vm.PTE_V | vm.PTE_R |
                                          vm.PTE_W | vm.PTE_A | vm.PTE_D))
        h.command(1 << 2)  # flush all
        h.config_xlate(mode1=9, root1=0x1B000, va=cva, access=0, engine=0,
                       asid=21, vmid=22, shared=False)
        h.command(1)
        m4 = h.rtl.memreqs()
        h.command(1)
        m5 = h.rtl.memreqs()
        h.config_xlate(mode1=9, root1=0x1B000, va=cva, access=0, engine=1,
                       asid=21, vmid=22, shared=False)
        h.command(1)
        m6 = h.rtl.memreqs()
        h.check((m5 - m4) == 0 and (m6 - m5) > 0,
                f"per-engine TLB isolation {m4}->{m5}->{m6}")
        # sharedTag allows cross-engine hit
        h.write_reg(vm.CTL, (h.rtl.rd(vm.CTL) & ~0) | (1 << 7))
        h.command(1 | 0)  # engine 1 request already; next engine 2
        h.config_xlate(mode1=9, root1=0x1B000, va=cva, access=0, engine=2,
                       asid=21, vmid=22, shared=True)
        m7 = h.rtl.memreqs()
        h.command(1)
        m8 = h.rtl.memreqs()
        h.check((m8 - m7) == 0, f"shared tag cross-engine hit {m7}->{m8}")

        # --- seeded random functional differential ----------------------
        rng = random.Random(0x4D4D)
        h.case_tag = "random"
        base = 0x60000
        for case in range(28):
            mode = 9 if (case % 2 == 0 or case == 2) else 8
            if mode == 8 and case in (8, 9):
                mode = 10  # bad satp
            root = base
            level_base = [root]
            cur = root
            for _ in range(3):
                cur += 0x1000
                level_base.append(cur)
            pa = 0x180000 + (case % 8) * 0x1000
            flags = vm.PTE_V | vm.PTE_R | vm.PTE_W | vm.PTE_X | vm.PTE_A | vm.PTE_D
            if case % 7 == 0:
                flags = vm.PTE_V | vm.PTE_R | vm.PTE_A  # read-only leaf
            elif case % 7 == 1:
                flags = vm.PTE_V | vm.PTE_R | vm.PTE_W  # missing A/D
            if mode == 9:
                idx = [rng.randrange(0, 512) for _ in range(4)]
                va = ((idx[0] << 39) | (idx[1] << 30) | (idx[2] << 21) |
                      (idx[3] << 12) | rng.randrange(0, 0x1000))
                h.put_pte(level_base[0], idx[0], vm.make_pte(level_base[1], vm.PTE_V))
                h.put_pte(level_base[1], idx[1], vm.make_pte(level_base[2], vm.PTE_V))
                h.put_pte(level_base[2], idx[2], vm.make_pte(level_base[3], vm.PTE_V))
                h.put_pte(level_base[3], idx[3], vm.make_pte(pa, flags))
            elif mode == 8:
                idx = [rng.randrange(0, 512) for _ in range(3)]
                va = ((idx[0] << 30) | (idx[1] << 21) | (idx[2] << 12) |
                      rng.randrange(0, 0x1000))
                h.put_pte(level_base[0], idx[0], vm.make_pte(level_base[1], vm.PTE_V))
                h.put_pte(level_base[1], idx[1], vm.make_pte(level_base[2], vm.PTE_V))
                h.put_pte(level_base[2], idx[2], vm.make_pte(pa, flags))
            else:
                idx = [0, 0, 0]
                va = rng.randrange(0, 1 << 48)
            access = rng.choice([0, 0, 1, 1, 2])
            engine = rng.randrange(0, 7)
            user = rng.randrange(0, 2)
            hwad = rng.randrange(0, 2)
            atomic = rng.randrange(0, 2)
            sum_ = rng.randrange(0, 2)
            mxr = rng.randrange(0, 2)
            asid = rng.randrange(0, 512)
            vmid = rng.randrange(0, 256)
            ctx = rng.randrange(0, 256)
            h.write_reg(vm.RANGE, 0)
            h.command(0x4 | 0x100)  # flush all + clear fault
            h.xlate(mode1=mode, root1=root, va=va, access=access, engine=engine,
                    user=user, hwad=bool(hwad), atomic=bool(atomic),
                    sum_=bool(sum_), mxr=bool(mxr), asid=asid, vmid=vmid,
                    ctx=ctx)
            h.compare_state(f"random {case}")
            if mode in (8, 9):
                h.compare_mem64(level_base[-1] + 8 * idx[-1],
                                f"random {case} pte")
            base += 0x4000
            if base > 0xC0000:
                base = 0x60000
    finally:
        h.close()
    print(f"PASS vaiommu differential: {h.checks} checks, "
          f"{h.model.translations}+{h.model.faults} outcomes, "
          f"diag trans={h.model.translations} faults={h.model.faults} "
          f"ad={h.model.ad_updates} flushes={h.model.flushes}")
    return 0


def _simulator_is_fresh() -> bool:
    """Reuse an already-built unit TB when every RTL/TB input predates it."""
    if not os.path.isfile(SIM):
        return False
    svs = sorted(Path(RTL_DIR).glob("*.sv"))
    if not any(p.name == "Vaiommu.sv" for p in svs):
        return False
    inputs = list(svs)
    for pat in (['hw/src/main/scala/aurora/Config.scala', 'hw/src/main/scala/aurora/Vaiommu.scala', 'hw/src/main/scala/aurora/VaiommuGen.scala', 'tests/vaiommu/tb_vaiommu.cpp']):
        inputs.extend(Path(ROOT).glob(pat))
    latest = max((p.stat().st_mtime for p in inputs if p.is_file()),
                 default=0.0)
    return os.path.getmtime(SIM) >= latest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    local_bin = os.path.join(ROOT, ".tools", "root", "usr", "bin")
    local_vbin = os.path.join(ROOT, ".tools", "root", "usr", "share",
                              "verilator", "bin")
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(
        [p for p in (local_bin, local_vbin, env.get("PATH", "")) if p])
    env.setdefault("VERILATOR_ROOT",
                   os.path.join(ROOT, ".tools", "root", "usr", "share",
                                "verilator"))
    if not args.skip_build and not shutil.which("verilator", path=env["PATH"]):
        if args.skip_if_missing:
            print("SKIP: verilator not available")
            return 77
        raise SystemExit("verilator not available")
    os.makedirs(BUILD, exist_ok=True)

    def run(cmd: list[str], cwd: str = ROOT) -> None:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True,
                              text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout + proc.stderr)
            raise SystemExit(f"command failed: {' '.join(cmd)}")

    if (not args.skip_build) and not _simulator_is_fresh():
        os.makedirs(os.path.dirname(LOCK), exist_ok=True)
        with open(LOCK, "w") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            run([os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
                 "runMain aurora.VaiommuGen build/rtl-vaiommu-unit"])
            svs = sorted(str(p) for p in Path(RTL_DIR).glob("*.sv"))
            if not any(p.endswith("Vaiommu.sv") for p in svs):
                raise SystemExit(f"missing Vaiommu.sv in {RTL_DIR}")
            os.makedirs(OBJ_DIR, exist_ok=True)
            run(["verilator", "--cc", "--exe", "--build", "-O1", "-j",
                 str(int(os.environ.get("JOBS", "2"))),
                 "--top-module", "Vaiommu", "-Mdir", OBJ_DIR,
                 "-o", "vaiommu_tb", "-Wno-fatal", "-Wno-WIDTH",
                 "-Wno-UNOPTFLAT", "-Wno-CASEINCOMPLETE", "-Wno-UNUSEDSIGNAL",
                 "-Wno-LATCH", "-Wno-MULTIDRIVEN", "-Wno-INFINITELOOP"]
                + svs + [os.path.join(ROOT, "tests", "vaiommu",
                                      "tb_vaiommu.cpp")])
    if not os.path.isfile(SIM):
        raise SystemExit(f"missing simulator {SIM}")
    return run_tests()


if __name__ == "__main__":
    sys.exit(main())
