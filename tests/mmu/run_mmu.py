#!/usr/bin/env python3
"""Build and run the standalone Verilator MMU testbench.

The script:
  1. elaborates ``hw/src/main/scala/aurora/MMU.scala`` through
     ``aurora.MMUGen`` into ``hw/build/rtl-mmu/MMU.sv``,
  2. compiles ``tests/mmu/tb_mmu.cpp`` against it with Verilator,
  3. builds a small physical-memory image with several page tables and a
     scenario of translation requests covering identity/4K/2M/1G leaves,
     permission and PTE faults, bypass modes, superpage alignment, the TLB
     and the page-walk cache,
  4. compares every request against ``tests/test_mmu_model.py`` and runs a
     seeded random differential sequence.

Run from the repository root::

    python3 tests/mmu/run_mmu.py [--skip-build] [--rebuild] [--random N]
"""

from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_mmu_model import (  # noqa: E402
    FAULT_AD,
    FAULT_BAD_SATP,
    FAULT_INVALID_PTE,
    FAULT_MISALIGNED,
    FAULT_NONE,
    FAULT_NONCANONICAL,
    FAULT_PERMISSION,
    FAULT_PRIVILEGE,
    FAULT_RESERVED,
    PageTableBuilder,
    canonical_va,
    make_pte,
    make_satp,
    read_pte,
    translate,
    write_pte,
)

MEM_BYTES = 1 << 20
BUILD = os.path.join(ROOT, "hw", "build", "mmu")
RTL_DIR = os.path.join(ROOT, "hw", "build", "rtl-mmu")
RTL = os.path.join(RTL_DIR, "MMU.sv")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "mmu_sim")
IMAGE = os.path.join(BUILD, "mmu_image.bin")
SCENARIO = os.path.join(BUILD, "mmu_scenario.txt")


@dataclass
class Request:
    vaddr: int
    write: bool
    exec_: bool
    satp: int
    enable: bool
    user: bool = False
    sum: bool = False
    mxr: bool = False
    label: str = ""
    memreads: Optional[int] = None
    result: Optional[tuple] = None


class Scenario:
    """Builds the image/scenario and the expected result for every request."""

    def __init__(self) -> None:
        self.image = bytearray(MEM_BYTES)
        self.next_free = 0x1000
        self.cmds: list[tuple] = []
        self.requests: list[Request] = []
        self.satp = 0
        self.enable = False
        self.sum = False
        self.mxr = False
        self.builder: Optional[PageTableBuilder] = None

    # -- page-table groups --------------------------------------------------
    def alloc_page(self) -> int:
        pa = self.next_free
        self.next_free += 0x1000
        assert self.next_free <= MEM_BYTES, "page tables do not fit in the image"
        return pa

    def new_group(self) -> PageTableBuilder:
        root = self.alloc_page()
        self.builder = PageTableBuilder(self.image, root, self.next_free)
        return self.builder

    def seal_group(self) -> None:
        assert self.builder is not None
        self.next_free = max(self.next_free, self.builder.next_free)

    # -- control commands ---------------------------------------------------
    def flush(self) -> None:
        self.cmds.append(("flush",))

    def flush_asid(self, asid: int) -> None:
        """SFENCE.VMA-with-ASID: drop the non-global entries of one ASID."""
        assert 0 <= asid < 512
        self.cmds.append(("flush-asid", asid))

    def set_satp(self, root: int, mode: int = 8, enable: bool = True,
                 asid: int = 0, flush: bool = True) -> None:
        if flush:
            self.cmds.append(("flush",))
        self.satp = make_satp(root, mode, asid=asid)
        self.cmds.append(("satp", self.satp))
        self.enable = enable
        self.cmds.append(("enable", 1 if enable else 0))

    def set_sum(self, value: bool) -> None:
        self.sum = value
        self.cmds.append(("sum", 1 if value else 0))

    def set_mxr(self, value: bool) -> None:
        self.mxr = value
        self.cmds.append(("mxr", 1 if value else 0))

    def set_enable(self, enable: bool) -> None:
        self.cmds.append(("flush",))
        self.enable = enable
        self.cmds.append(("enable", 1 if enable else 0))

    # -- requests -----------------------------------------------------------
    def req(self, vaddr: int, write: bool = False, exec_: bool = False,
            user: bool = False, memreads: Optional[int] = None,
            label: str = "") -> None:
        self.cmds.append(("req", len(self.requests)))
        self.requests.append(Request(
            vaddr=vaddr & ((1 << 64) - 1), write=write, exec_=exec_,
            satp=self.satp, enable=self.enable, user=user, sum=self.sum,
            mxr=self.mxr, label=label, memreads=memreads,
        ))

    def finalize(self) -> None:
        for r in self.requests:
            r.result = translate(self.image, r.satp, r.enable, r.vaddr,
                                 write=r.write, exec_=r.exec_, user=r.user,
                                 sum=r.sum, mxr=r.mxr)

    # -- output -------------------------------------------------------------
    def write_files(self) -> None:
        os.makedirs(BUILD, exist_ok=True)
        with open(IMAGE, "wb") as f:
            f.write(self.image)
        lines = [f"image {IMAGE}"]
        for cmd in self.cmds:
            if cmd[0] in ("satp", "enable", "sum", "mxr"):
                lines.append(f"{cmd[0]} {cmd[1]}")
            elif cmd[0] == "flush":
                lines.append("flush")
            elif cmd[0] == "flush-asid":
                lines.append(f"flush-asid {cmd[1]}")
            elif cmd[0] == "req":
                r = self.requests[cmd[1]]
                lines.append(f"req 0x{r.vaddr:016x} {int(r.write)} "
                             f"{int(r.exec_)} {int(r.user)}")
            else:
                raise AssertionError(cmd)
        with open(SCENARIO, "w") as f:
            f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Deterministic coverage sequences
# ---------------------------------------------------------------------------

def build_directed(sc: Scenario) -> None:
    # -- identity mapping and 4 KiB pages ---------------------------------
    b = sc.new_group()
    b.map(0x4000, 0x4000, 4096, r=True, w=True, x=True)
    b.map(0xA000, 0x123000, 4096)
    b.map(0x00B000, 0x00C000, 4096, r=True, w=True, x=False)
    sc.seal_group()
    sc.set_satp(b.root)
    sc.req(0x4123, label="identity 4K read")
    sc.req(0x4123, write=True, label="identity 4K write")
    sc.req(0x4FFF, label="identity last byte")
    sc.req(0xAABC, label="non-identity 4K")
    sc.req(0xB123, write=True, label="non-identity write")
    sc.req(0xB123, exec_=True, label="4K exec permission fault")

    # -- plain three-level walk and a 2 MiB / 1 GiB leaf -------------------
    b = sc.new_group()
    b.map(0x0000_0000, 0x0000_0000, 4096)
    b.map(0x4000_0000, 0x0020_0000, 2 * 1024 * 1024, r=True, w=True, x=True)
    b.map(0x8000_0000, 0x4000_0000, 1 << 30, r=True, w=True, x=True)
    sc.seal_group()
    sc.set_satp(b.root)
    sc.req(0x0123, label="three-level walk")
    sc.req(0x4001_2345, label="2M megapage")
    sc.req(0x8123_4567, label="1G gigapage")

    # -- permission faults --------------------------------------------------
    b = sc.new_group()
    b.map(0x1000_0000, 0x0010_0000, 4096, r=True, w=False, x=False)   # read-only
    b.map(0x1000_1000, 0x0010_1000, 4096, r=False, w=False, x=True)   # exec-only
    b.map(0x1000_2000, 0x0010_2000, 4096, r=True, w=True, x=False)    # read/write
    sc.seal_group()
    sc.set_satp(b.root)
    sc.req(0x1000_0000, label="RO read")
    sc.req(0x1000_0000, write=True, label="RO write fault")
    sc.req(0x1000_0000, exec_=True, label="RO exec fault")
    sc.req(0x1000_1000, label="XO read fault")
    sc.req(0x1000_1000, exec_=True, label="XO exec")
    sc.req(0x1000_2000, write=True, label="RW write")
    sc.req(0x1000_2000, exec_=True, label="RW exec fault")

    # -- invalid / reserved / misaligned PTEs -------------------------------
    b = sc.new_group()
    inv = b.map(0x2000_0000, 0x0020_0000, 4096)
    write_pte(sc.image, inv, make_pte(0x2000, v=False))
    nonleaf0 = b.map(0x2000_1000, 0x0020_1000, 4096)
    write_pte(sc.image, nonleaf0, make_pte(0x1234, a=False, d=False))
    reserved = b.map(0x2000_2000, 0x0020_2000, 4096)
    write_pte(sc.image, reserved, make_pte(0x2002, r=False, w=True))
    ppn_bad = b.map(0x2000_3000, 0x0020_3000, 4096)
    write_pte(sc.image, ppn_bad, read_pte(sc.image, ppn_bad) | (1 << 38))
    mis2m = b.map(0x6000_0000, 0x0040_0000, 2 * 1024 * 1024)
    write_pte(sc.image, mis2m, read_pte(sc.image, mis2m) | (1 << 10))
    mis1g = b.map(0x8000_0000, 0x4000_0000, 1 << 30)
    write_pte(sc.image, mis1g, read_pte(sc.image, mis1g) | (1 << 10))
    ad_no_a = b.map(0x2000_4000, 0x0020_4000, 4096, a=False)
    ad_no_d = b.map(0x2000_5000, 0x0020_5000, 4096, d=False)
    sc.seal_group()
    sc.set_satp(b.root)
    sc.req(0x2000_0000, label="invalid PTE")
    sc.req(0x2000_1000, label="non-leaf at level 0")
    sc.req(0x2000_2000, label="W=1 R=0 reserved")
    sc.req(0x2000_3000, label="PPN out of range")
    sc.req(0x6000_0000, label="misaligned 2M leaf")
    sc.req(0x8000_0000, label="misaligned 1G leaf")
    sc.req(0x2000_4000, label="A bit clear")
    sc.req(0x2000_5000, label="D bit clear: read fills the TLB")
    sc.req(0x2000_5000, write=True, label="D bit clear: write on TLB hit faults")
    sc.req(0x3800_0000, label="unmapped level-1 PTE")
    sc.req(0xC000_0000, label="unmapped root PTE")

    # -- non-leaf at level 2: the normal pointer chain, explicitly labelled --
    # (the three-level walk above covers it; this one crosses a different
    # root index and then hits an empty level-1 table)
    b = sc.new_group()
    _ = b.map(0x2400_0000, 0x0024_0000, 4096)
    sc.seal_group()
    sc.set_satp(b.root)
    sc.req(0x2400_0123, label="level-2 non-leaf walk")
    sc.req(0x2400_1000, label="empty level-0 entry")

    # -- satp / bypass / canonical checks ----------------------------------
    sc.set_enable(False)
    sc.req(0x1234_5678, label="MMU disabled bypass")
    sc.req(0xFFFF_FFFF_FFFF_FFFF, write=True, label="bypass low 40 bits")
    sc.set_satp(0x1000, mode=0, enable=True)
    sc.req(0x1234_5678, label="satp MODE 0 bare")
    sc.set_satp(0x1000, mode=9, enable=True)
    sc.req(0x0, label="unsupported MODE")
    sc.set_satp(0x1000, mode=8, enable=True)
    sc.req(0x0000_0100_0000_0000, label="non-canonical VA")
    sc.req(0x0000_0000_7FFF_FFFF, label="canonical positive VA")

    # Negative (sign-extended) canonical VA, mapped explicitly.
    b = sc.new_group()
    va39 = 0x7F00_0000_00  # bit 38 set => canonical negative in 64 bits
    b.map(va39, 0x0030_0000, 4096)
    sc.seal_group()
    sc.set_satp(b.root)
    sc.req(canonical_va(va39) + 0x123, label="canonical negative VA")

    # -- TLB hit/miss/flush and the page-walk cache ------------------------
    b = sc.new_group()
    b.map(0x3000_0000, 0x0030_0000, 4096)
    b.map(0x3000_1000, 0x0030_1000, 4096)
    sc.seal_group()
    sc.set_satp(b.root)
    sc.req(0x3000_0123, memreads=3, label="TLB cold miss")
    sc.req(0x3000_0123, memreads=0, label="TLB hit")
    sc.req(0x3000_0123, write=True, memreads=0, label="TLB hit write")
    sc.flush()
    sc.req(0x3000_0123, memreads=3, label="TLB miss after flush")
    sc.req(0x3000_1123, memreads=1, label="page-walk cache hit")

    b = sc.new_group()
    b.map(0x5000_0000, 0x0040_0000, 2 * 1024 * 1024)
    sc.seal_group()
    sc.set_satp(b.root)
    sc.req(0x5000_1234, memreads=2, label="2M cold miss")
    sc.req(0x5000_5678, memreads=0, label="2M TLB hit")

    b = sc.new_group()
    b.map(0x8000_0000, 0x4000_0000, 1 << 30)
    sc.seal_group()
    sc.set_satp(b.root)
    sc.req(0x8123_4567, memreads=1, label="1G cold miss")
    sc.req(0x8543_2100, memreads=0, label="1G TLB hit")

    # -- TLB replacement pressure (32 entries, 40 distinct pages) ----------
    b = sc.new_group()
    pages = [0x6000_0000 + i * 0x1000 for i in range(40)]
    for i, va in enumerate(pages):
        b.map(va, 0x0060_0000 + i * 0x1000, 4096)
    sc.seal_group()
    sc.set_satp(b.root)
    for i, va in enumerate(pages):
        sc.req(va + 0x10, label=f"replacement page {i}")
    sc.req(pages[0] + 0x10, label="replacement oldest page")

    # -- ASIDs: separation without a flush, reuse, flush-by-ASID -----------
    a_ctx = sc.new_group()
    a_ctx.map(0x4000_0000, 0x0010_0000, 4096, r=True, w=True)
    sc.seal_group()
    b_ctx = sc.new_group()
    b_ctx.map(0x4000_0000, 0x0020_0000, 4096, r=True, w=True)
    sc.seal_group()

    sc.set_satp(a_ctx.root, asid=0x005)
    sc.req(0x4000_0010, memreads=3, label="ASID 5 cold walk")
    sc.req(0x4000_0010, memreads=0, label="ASID 5 TLB hit")
    # Switch address space without a flush: the ASID tag must stop the TLB
    # from returning ASID 5's translation.
    sc.set_satp(b_ctx.root, asid=0x006, flush=False)
    sc.req(0x4000_0010, memreads=3, label="ASID 6 separation without flush")
    sc.req(0x4000_0010, memreads=0, label="ASID 6 TLB hit")
    # Switch back: ASID 5's entry is still resident and still correct.
    sc.set_satp(a_ctx.root, asid=0x005, flush=False)
    sc.req(0x4000_0010, memreads=0, label="ASID 5 reuse without flush")
    # Flush only ASID 6, then verify only it re-walks.
    sc.set_satp(b_ctx.root, asid=0x006, flush=False)
    sc.flush_asid(0x006)
    sc.req(0x4000_0010, memreads=3, label="ASID 6 after flush-asid")
    sc.set_satp(a_ctx.root, asid=0x005, flush=False)
    sc.req(0x4000_0010, memreads=0, label="ASID 5 kept by flush-asid 6")
    sc.flush()
    sc.req(0x4000_0010, memreads=3, label="ASID 5 after flush-all")

    # -- global entries: cross-ASID match, survive flush-by-ASID ------------
    g_a = sc.new_group()
    g_a.map(0x5000_0000, 0x0020_0000, 2 * 1024 * 1024, r=True, w=True, g=True)
    sc.seal_group()
    g_b = sc.new_group()
    g_b.map(0x5000_0000, 0x0020_0000, 2 * 1024 * 1024, r=True, w=True, g=True)
    sc.seal_group()
    sc.set_satp(g_a.root, asid=0x007)
    sc.req(0x5000_1234, memreads=2, label="global 2M cold walk")
    sc.set_satp(g_b.root, asid=0x008, flush=False)
    sc.req(0x5000_1234, memreads=0, label="global entry crosses ASID")
    sc.flush_asid(0x007)
    sc.req(0x5000_1234, memreads=0, label="global entry survives flush-asid")
    sc.flush()
    sc.req(0x5000_1234, memreads=2, label="global entry cleared by flush-all")

    # -- G propagates from a non-leaf: the leaf itself has G=0 --------------
    g_n = sc.new_group()
    g_n.map(0x5800_0000, 0x0040_0000, 2 * 1024 * 1024, r=True, w=True, g=False)
    root_idx = (0x5800_0000 >> 30) & 0x1FF
    root_pte = g_n.root + root_idx * 8
    write_pte(sc.image, root_pte, read_pte(sc.image, root_pte) | (1 << 5))
    sc.seal_group()
    g_n2 = sc.new_group()
    g_n2.map(0x5800_0000, 0x0040_0000, 2 * 1024 * 1024, r=True, w=True, g=False)
    root_pte = g_n2.root + root_idx * 8
    write_pte(sc.image, root_pte, read_pte(sc.image, root_pte) | (1 << 5))
    sc.seal_group()
    sc.set_satp(g_n.root, asid=0x009)
    sc.req(0x5800_1234, memreads=2, label="global from non-leaf G=1 cold")
    sc.set_satp(g_n2.root, asid=0x00A, flush=False)
    sc.req(0x5800_1234, memreads=0, label="non-leaf G makes the leaf global")

    # -- page-walk cache is ASID-tagged and flush-by-ASID clears it ---------
    p = sc.new_group()
    for i in range(4):
        p.map(0x6000_0000 + i * 0x1000, 0x0060_0000 + i * 0x1000, 4096)
    sc.seal_group()
    sc.set_satp(p.root, asid=0x00B)
    sc.req(0x6000_0010, memreads=3, label="PWC ASID 11 cold")
    sc.req(0x6000_1010, memreads=1, label="PWC ASID 11 hit")
    sc.flush_asid(0x00B)
    sc.req(0x6000_2010, memreads=3, label="PWC cleared by flush-asid")
    sc.flush_asid(0x00C)
    sc.req(0x6000_3010, memreads=1,
           label="PWC kept by another ASID's flush")

    # -- U/S privilege, SUM and MXR -----------------------------------------
    u = sc.new_group()
    u.map(0x7000_0000, 0x0070_0000, 4096, r=True, w=True, x=False, u=True)
    u.map(0x7000_1000, 0x0070_1000, 4096, r=False, w=False, x=True, u=True)
    u.map(0x7000_2000, 0x0070_2000, 4096, r=True, w=True, x=False, u=False)
    sc.seal_group()
    sc.set_satp(u.root, asid=0x00D)
    sc.req(0x7000_0010, user=True, memreads=3, label="U load on U page")
    sc.req(0x7000_0010, write=True, user=True, memreads=0,
           label="U store on U page")
    # The root/level-1 PTEs are already in the page-walk cache from the first
    # 4 KiB walk; only this leaf's level-0 PTE is fetched (1 read).
    sc.req(0x7000_1000, exec_=True, user=True, memreads=1,
           label="U exec on U X leaf")
    sc.req(0x7000_0010, exec_=True, user=True, memreads=0,
           label="U exec on U R page permission fault")
    sc.req(0x7000_0010, memreads=0, label="S load on U page without SUM")
    sc.set_sum(True)
    sc.req(0x7000_0010, memreads=0, label="S load on U page with SUM")
    sc.req(0x7000_0010, write=True, memreads=0, label="S store on U page with SUM")
    sc.req(0x7000_1000, exec_=True, memreads=0,
           label="S exec on U page faults even with SUM")
    sc.set_sum(False)
    sc.req(0x7000_2010, user=True, memreads=1,
           label="U load on S page privilege fault")
    sc.req(0x7000_2010, memreads=0, label="S load on S page")
    sc.req(0x7000_2000, exec_=True, memreads=0,
           label="S exec on S R page permission fault")
    sc.set_sum(True)
    sc.set_mxr(True)
    sc.req(0x7000_1000, memreads=0,
           label="S load X-only U page with SUM+MXR")
    sc.set_mxr(False)
    sc.req(0x7000_1000, memreads=0,
           label="S load X-only U page with SUM only")

    # -- A/D policy: fault, never update; TLB hits re-check ------------------
    ad = sc.new_group()
    ad.map(0x8000_0000, 0x0080_0000, 4096, r=True, w=True, x=True, a=False)
    ad.map(0x8000_1000, 0x0080_1000, 4096, r=True, w=True, x=True, d=False)
    sc.seal_group()
    sc.set_satp(ad.root, asid=0x00E)
    sc.req(0x8000_0010, memreads=3, label="A=0 read faults")
    # The faulting read still caches the raw PTEs in the page-walk cache, so
    # the retry walks entirely from the PWC (0 reads) and faults again.
    sc.req(0x8000_0010, exec_=True, memreads=0, label="A=0 exec faults")
    sc.req(0x8000_1010, memreads=1, label="D=0 read fills the TLB")
    sc.req(0x8000_1010, write=True, memreads=0,
           label="D=0 write on a TLB hit faults")


# ---------------------------------------------------------------------------
# Directed instruction-fetch (exec) group
# ---------------------------------------------------------------------------

def build_exec_directed(sc: Scenario) -> None:
    """Instruction-fetch translation coverage.

    Kept in its own group and appended after the data groups/random sequence so
    the existing directed ``memreads`` expectations cannot change. The CU now
    issues ``exec=1`` fetch translations; these requests pin the ISA-level
    permission, privilege, A/D, invalid-PTE and superpage behaviour.
    """
    b = sc.new_group()
    b.map(0x9000_0000, 0x0090_0000, 4096, r=True, w=False, x=True)
    b.map(0x9000_1000, 0x0090_1000, 4096, r=True, w=True, x=False)
    b.map(0x9000_2000, 0x0090_2000, 4096, r=False, w=False, x=True, u=True)
    b.map(0x9000_3000, 0x0090_3000, 4096, r=True, w=False, x=True, a=False)
    inv = b.map(0x9000_4000, 0x0090_4000, 4096, r=True, w=False, x=True)
    write_pte(sc.image, inv, make_pte(0x9004, v=False))
    b.map(0x9000_5000, 0x0090_5000, 4096, r=True, w=False, x=True, d=False)
    b.map(0x9020_0000, 0x0020_0000, 2 * 1024 * 1024,
          r=True, w=False, x=True)
    b.map(0xC000_0000, 0x4000_0000, 1 << 30, r=True, w=False, x=True)
    sc.seal_group()
    sc.set_satp(b.root)

    sc.req(0x9000_0000, exec_=True, label="exec 4K X ok")
    sc.req(0x9000_1000, exec_=True, label="exec 4K X=0 permission fault")
    sc.req(0x9000_2000, exec_=True,
           label="exec 4K U page in S-mode privilege fault")
    sc.req(0x9000_2000, exec_=True, user=True,
           label="exec 4K U page in U-mode")
    sc.req(0x9000_3000, exec_=True, label="exec 4K A=0 fault")
    sc.req(0x9000_4000, exec_=True, label="exec 4K invalid PTE")
    sc.req(0x9000_5000, exec_=True, label="exec 4K D=0 is legal")
    sc.req(0x9020_0000 + 0x1234, exec_=True, label="exec 2M X megapage")
    sc.req(0xC000_0000 + 0x5678, exec_=True, label="exec 1G X gigapage")
    sc.req(0x0000_0100_0000_0000, exec_=True,
           label="exec non-canonical VA")


# ---------------------------------------------------------------------------
# Random differential
# ---------------------------------------------------------------------------

def build_random(sc: Scenario, trials: int, seed: int) -> None:
    rng = random.Random(seed)
    b = sc.new_group()

    # 4 KiB leaves: VA 0x0000_0000..0x3FFF_FFFF (root index 0).
    pages_4k = []
    for i, idx in enumerate(rng.sample(range(0x4000_0000 // 4096), 48)):
        va = idx * 4096
        pa = 0x0100_0000 + i * 4096
        rw = rng.choice(["rw", "ro", "xo", "rwx", "bad_ad"])
        if rw == "ro":
            b.map(va, pa, 4096, r=True, w=False, x=False)
        elif rw == "xo":
            b.map(va, pa, 4096, r=False, w=False, x=True)
        elif rw == "rwx":
            b.map(va, pa, 4096, r=True, w=True, x=True)
        elif rw == "bad_ad":
            b.map(va, pa, 4096, r=True, w=True, x=False, a=False)
        else:
            b.map(va, pa, 4096, r=True, w=True, x=False)
        pages_4k.append((va, rw))

    # 2 MiB leaves: VA 0x4000_0000..0x7FFF_FFFF (root index 1).
    pages_2m = []
    slots = rng.sample(range(0x200), 12)
    for i, slot in enumerate(slots):
        va = 0x4000_0000 + slot * (2 * 1024 * 1024)
        pa = 0x0400_0000 + i * (2 * 1024 * 1024)
        rw = rng.choice(["rw", "ro", "rwx", "no_d"])
        if rw == "ro":
            b.map(va, pa, 2 * 1024 * 1024, r=True, w=False, x=False)
        elif rw == "rwx":
            b.map(va, pa, 2 * 1024 * 1024, r=True, w=True, x=True)
        elif rw == "no_d":
            b.map(va, pa, 2 * 1024 * 1024, r=True, w=True, x=False, d=False)
        else:
            b.map(va, pa, 2 * 1024 * 1024, r=True, w=True, x=False)
        pages_2m.append((va, rw))

    # 1 GiB leaves: root index 2 and 3.
    pages_1g = []
    for i, slot in enumerate((2, 3)):
        va = slot << 30
        pa = 0x4000_0000 + i * (1 << 30)
        b.map(va, pa, 1 << 30, r=True, w=True, x=(i == 0))
        pages_1g.append((va, "rwx" if i == 0 else "rw"))

    # An invalid leaf (V=0) inside the 4K region.
    used_4k = {va for va, _ in pages_4k}
    while True:
        inv_va = rng.randrange(0, 0x4000_0000 // 4096) * 4096
        if inv_va not in used_4k:
            break
    inv_leaf = b.map(inv_va, 0x0200_0000, 4096)
    write_pte(sc.image, inv_leaf, make_pte(0x20000, v=False))
    pages_4k.append((inv_va, "invalid"))

    sc.seal_group()
    sc.set_satp(b.root)

    def mapped_va(pages):
        va, _ = rng.choice(pages)
        return va

    for i in range(trials):
        kind = rng.random()
        if kind < 0.30:
            va = mapped_va(pages_4k) + rng.randrange(0, 4096)
        elif kind < 0.45:
            va = mapped_va(pages_2m) + rng.randrange(0, 0x200000)
        elif kind < 0.55:
            va = mapped_va(pages_1g) + rng.randrange(0, 1 << 30)
        elif kind < 0.70:
            va = rng.randrange(0, 0x4000_0000 // 4096) * 4096 + rng.randrange(0, 4096)
        elif kind < 0.85:
            va = rng.getrandbits(39)
        elif kind < 0.95:
            va = canonical_va(rng.getrandbits(39))
        else:
            va = rng.getrandbits(64)
        acc = rng.random()
        write = acc < 0.40
        exec_ = 0.40 <= acc < 0.60
        sc.req(va, write=write, exec_=exec_, label=f"random {i}")
        if i % 25 == 24:
            sc.flush()


# ---------------------------------------------------------------------------
# Build / run
# ---------------------------------------------------------------------------

def elaborate() -> None:
    print("[mmu] elaborating MMU.sv")
    subprocess.check_call(
        [os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
         "runMain aurora.MMUGen build/rtl-mmu"],
        cwd=ROOT,
    )


def build_sim() -> None:
    print("[mmu] building Verilator model")
    cmd = (
        "source scripts/env.sh && exec verilator --cc --exe --build -O1 "
        "-j ${JOBS:-2} "
        "--top-module MMU -Mdir hw/build/mmu/obj_dir -o mmu_sim "
        "-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE "
        "-Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN "
        "hw/build/rtl-mmu/MMU.sv tests/mmu/tb_mmu.cpp"
    )
    subprocess.check_call(["bash", "-c", cmd], cwd=ROOT)


def run_sim() -> str:
    print("[mmu] running", SIM)
    proc = subprocess.run([SIM, "--scenario", SCENARIO], cwd=ROOT,
                          capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"[mmu] simulator exited {proc.returncode}")
    return proc.stdout


RESULT_RE = re.compile(
    r"req (\d+) paddr=(0x[0-9a-fA-F]+) fault=(\d) code=(\d+) "
    r"memreads=(\d+) cycles=(\d+)"
)


def check(sc: Scenario, output: str) -> int:
    results = {}
    for line in output.splitlines():
        m = RESULT_RE.match(line)
        if m:
            results[int(m.group(1))] = (
                int(m.group(2), 16), int(m.group(3)), int(m.group(4)),
                int(m.group(5)),
            )
    failures = 0
    for i, r in enumerate(sc.requests):
        if i not in results:
            print(f"[mmu] req {i} ({r.label}): no result from simulator")
            failures += 1
            continue
        paddr, fault, code, memreads = results[i]
        want_paddr, want_fault, want_code = r.result
        problems = []
        if (paddr, fault, code) != (want_paddr, want_fault, want_code):
            problems.append(
                f"got paddr=0x{paddr:010x} fault={fault} code={code} "
                f"want paddr=0x{want_paddr:010x} fault={want_fault} "
                f"code={want_code}")
        if memreads > 3:
            problems.append(f"memreads={memreads} > 3")
        if r.memreads is not None and memreads != r.memreads:
            problems.append(f"memreads={memreads} want {r.memreads}")
        if problems:
            print(f"[mmu] req {i} ({r.label}): FAIL: " + "; ".join(problems))
            failures += 1

    if "done requests={}".format(len(sc.requests)) not in output:
        print("[mmu] simulator did not report the expected request count")
        failures += 1

    total = len(sc.requests)
    print(f"[mmu] {total - failures}/{total} requests matched the reference model "
          f"(faults={sum(1 for r in sc.requests if r.result[1])}, "
          f"tlb/pwc-memread checks included)")
    return failures


def needs_build() -> bool:
    if not os.path.exists(SIM):
        return True
    newest = max(
        os.path.getmtime(os.path.join(ROOT, "hw", "src", "main", "scala",
                                      "aurora", "MMU.scala")),
        os.path.getmtime(os.path.join(ROOT, "hw", "src", "main", "scala",
                                      "aurora", "MMUGen.scala")),
        os.path.getmtime(os.path.join(ROOT, "tests", "mmu", "tb_mmu.cpp")),
        os.path.getmtime(os.path.join(ROOT, "tests", "test_mmu_model.py")),
    )
    return os.path.getmtime(SIM) < newest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true",
                    help="reuse hw/build/mmu/obj_dir/mmu_sim")
    ap.add_argument("--rebuild", action="store_true",
                    help="force elaboration and Verilator rebuild")
    ap.add_argument("--random", type=int, default=200,
                    help="number of random differential requests")
    ap.add_argument("--seed", type=lambda x: int(x, 0), default=0x5EED)
    args = ap.parse_args()

    sc = Scenario()
    build_directed(sc)
    build_random(sc, args.random, args.seed)
    build_exec_directed(sc)
    sc.finalize()
    sc.write_files()

    if args.rebuild or (not args.skip_build and needs_build()):
        elaborate()
        build_sim()

    output = run_sim()
    failures = check(sc, output)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
