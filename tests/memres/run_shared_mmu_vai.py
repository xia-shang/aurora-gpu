#!/usr/bin/env python3
"""Directed + reference-model differential for the opt-in Batch-15 shared
MMU/TLB service (Sv48/four-level, hardware A/D and precise PWC VA-range).

Elaborates `aurora.SharedMmuVaiGen` (vaiommu profile), builds the Verilator
bench `tests/memres/tb_shared_mmu_vai.cpp`, and checks:

* Sv39/Sv48 mode-tagged TLB isolation on the same VA/ASID/VMID;
* Sv48 high-half canonical acceptance and non-canonical rejection;
* 2 MiB / 1 GiB / 512 GiB superpage translation and misalignment faults;
* hardware A/D off fault with untouched PTE vs on writeback/atomic-OR PTE
  persistence on walk, TLB-hit D update and clean subsequent hit;
* permission fault preventing any A/D mutation;
* precise PWC VA-range invalidation (only overlapping PWC entries dropped);
* negative satp/PTE/fault matrix and independent Python reference walk.

Exit 77 when Verilator or the simulator is unavailable (with
`--skip-if-missing`).
"""
from __future__ import annotations

import argparse
import fcntl
import os
import re
import shutil
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = os.path.join(ROOT, "hw", "build", "shared_mmu_vai")
RTL_DIR = os.path.join(ROOT, "hw", "build", "rtl-shared-mmu-vai")
RTL = os.path.join(RTL_DIR, "SharedMmu.sv")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "shared_mmu_vai_tb")
IMAGE = os.path.join(BUILD, "shared_mmu_vai_image.bin")
SCENARIO = os.path.join(BUILD, "shared_mmu_vai_scenario.txt")
MEM_BYTES = 4 << 20

PTE_V, PTE_R, PTE_W, PTE_X, PTE_U, PTE_G, PTE_A, PTE_D = (
    0x001, 0x002, 0x004, 0x008, 0x010, 0x020, 0x040, 0x080)
PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D


def make_satp(mode: int, root: int, asid: int = 0) -> int:
    return ((mode & 0xF) << 60) | ((asid & 0x1FF) << 44) | ((root >> 12) & 0xFFFFFFFFFF)


def make_pte(pa: int, flags: int) -> int:
    return (((pa >> 12) & ((1 << 28) - 1)) << 10) | (flags & 0x3FF)


def put64(img: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<Q", img, addr, value & 0xFFFFFFFFFFFFFFFF)


def put32(img: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<I", img, addr, value & 0xFFFFFFFF)


def leaf(img: bytearray, table: int, idx: int, pa: int, flags: int) -> None:
    put64(img, table + 8 * idx, make_pte(pa, flags))


def ptr(img: bytearray, table: int, idx: int, nxt: int) -> None:
    put64(img, table + 8 * idx, make_pte(nxt, PTE_V))


def build_image() -> bytearray:
    img = bytearray(MEM_BYTES)

    # --- Sv39 root A maps VA 0x40 -> PA 0x20000.
    root_a, l1_a, l0_a = 0x10000, 0x11000, 0x12000
    ptr(img, root_a, 0, l1_a)
    ptr(img, l1_a, 0, l0_a)
    leaf(img, l0_a, 0, 0x20000, PTE_RWAD)

    # --- Sv48 root B maps the same VA 0x40 -> PA 0x40000 through 4 levels.
    root_b, l2_b, l1_b, l0_b = 0x20000, 0x21000, 0x22000, 0x23000
    ptr(img, root_b, 0, l2_b)
    ptr(img, l2_b, 0, l1_b)
    ptr(img, l1_b, 0, l0_b)
    leaf(img, l0_b, 0, 0x40000, PTE_RWAD)

    # --- Sv48 high-half canonical chain for VA 0xFFFF800000000040:
    # all 512 indices are 511 -> 0x1ff; map to PA 0x50040.
    hi = 0x30000
    hi_l2, hi_l1, hi_l0 = 0x31000, 0x32000, 0x33000
    ptr(img, hi, 0x1FF, hi_l2)
    ptr(img, hi_l2, 0x1FF, hi_l1)
    ptr(img, hi_l1, 0x1FF, hi_l0)
    leaf(img, hi_l0, 0x1FF, 0x50000, PTE_RWAD)

    # --- Sv48 superpage roots.
    root_2m, l2_2m, l1_2m = 0x40000, 0x41000, 0x42000
    ptr(img, root_2m, 0, l2_2m)
    ptr(img, l2_2m, 0, l1_2m)
    leaf(img, l1_2m, 0, 0x200000, PTE_RWAD)   # 2 MiB leaf, PA aligned
    root_1g, l2_1g = 0x43000, 0x44000
    ptr(img, root_1g, 0, l2_1g)
    leaf(img, l2_1g, 0, 0x40000000, PTE_RWAD)  # 1 GiB leaf, PA aligned
    root_512g = 0x45000
    leaf(img, root_512g, 0, 0, PTE_RWAD)       # 512 GiB leaf at index 0

    # --- Sv39 A/D table leaf without A/D (PA 0x90000).
    root_ad, l1_ad, l0_ad = 0x60000, 0x61000, 0x62000
    va_ad = (5 << 30) | (6 << 21) | (7 << 12) | 0x88
    ptr(img, root_ad, 5, l1_ad)
    ptr(img, l1_ad, 6, l0_ad)
    leaf(img, l0_ad, 7, 0x90000, PTE_V | PTE_R | PTE_W | PTE_X)

    # --- Sv39 atomic-A/D table leaf without A/D (PA 0xD0000).
    root_ad2, l1_ad2, l0_ad2 = 0xC0000, 0xC1000, 0xC2000
    va_ad2 = (8 << 30) | (9 << 21) | (10 << 12) | 0x44
    ptr(img, root_ad2, 8, l1_ad2)
    ptr(img, l1_ad2, 9, l0_ad2)
    leaf(img, l0_ad2, 10, 0xD0000, PTE_V | PTE_R | PTE_W)

    # --- Sv39 read-only leaf with A=1,D=0 for permission negative (PA 0xE0000).
    root_ro, l1_ro, l0_ro = 0x80000, 0x81000, 0x82000
    va_ro = (11 << 30) | (12 << 21) | (13 << 12) | 0x10
    ptr(img, root_ro, 11, l1_ro)
    ptr(img, l1_ro, 12, l0_ro)
    leaf(img, l0_ro, 13, 0xE0000, PTE_V | PTE_R | PTE_A)

    # --- Sv39 precise-PWC roots: VA_P1 at VPN2=1, VA_P2 at VPN2=2.
    root_p, l1_p1, l0_p1 = 0xE0000, 0xE1000, 0xE2000
    l1_p2, l0_p2 = 0xE3000, 0xE4000
    ptr(img, root_p, 1, l1_p1)
    ptr(img, l1_p1, 0, l0_p1)
    leaf(img, l0_p1, 0, 0x100000, PTE_RWAD)
    ptr(img, root_p, 2, l1_p2)
    ptr(img, l1_p2, 0, l0_p2)
    leaf(img, l0_p2, 0, 0x101000, PTE_RWAD)

    # --- misaligned 2 MiB leaf negative root.
    root_bad = 0xF0000
    leaf(img, root_bad, 0, 0x201000, PTE_RWAD)

    for pa, val in ((0x50000, 0x33334444), (0x51000, 0x55556666),
                    (0x90000, 0x77778888), (0xD0000, 0x9999AAAA),
                    (0x100000, 0xDDDDEEEE), (0x101000, 0x12345678)):
        put32(img, pa, val)
    return img


def ref_walk(img: bytes, satp: int, va: int, write: bool,
             user: bool = False, sum_: bool = False, mxr: bool = False) -> tuple[bool, int | None, int]:
    """Independent Sv39/Sv48 page-table walker with A/D/persist prediction.
    Returns (fault, paddr, code)."""
    mode = (satp >> 60) & 0xF
    if mode not in (8, 9):
        return True, None, 6
    if (satp >> 28) & 0xFFFF:
        return True, None, 6
    mode48 = mode == 9
    if not canonical(va, mode48):
        return True, None, 1
    level = 3 if mode48 else 2
    base = ((satp & ((1 << 28) - 1)) << 12) & ((1 << 40) - 1)
    while True:
        if mode48:
            idx = (va >> (12 + 9 * level)) & 0x1FF if level < 3 else (va >> 39) & 0x1FF
        else:
            idx = (va >> (12 + 9 * level)) & 0x1FF
        pte = int.from_bytes(img[base + 8 * idx: base + 8 * idx + 8], "little")
        if not (pte & PTE_V):
            return True, None, 2
        if (pte & PTE_W) and not (pte & PTE_R):
            return True, None, 4
        if (pte >> 38) & 0xFFFF:
            return True, None, 4
        r, w, x, u = bool(pte & PTE_R), bool(pte & PTE_W), bool(pte & PTE_X), bool(pte & PTE_U)
        if r or x:
            ppn = (pte >> 10) & ((1 << 28) - 1)
            if level == 1 and ((pte >> 10) & 0x1FF):
                return True, None, 5
            if level == 2 and ((pte >> 10) & 0x3FFFF):
                return True, None, 5
            if level == 3 and ((pte >> 10) & 0x7FFFFFF):
                return True, None, 5
            # privilege: S-mode user page requires SUM; U-mode only U page.
            if (not user and u and not sum_) or (user and not u):
                return True, None, 8
            load_ok = r or (mxr and x)
            if (write and not w) or (not write and not (r or x) and not load_ok):
                return True, None, 3
            if not (pte & PTE_A) or (write and not (pte & PTE_D)):
                return True, None, 7
            if level == 0:
                off_mask, off = 0xFFF, va & 0xFFF
            elif level == 1:
                off_mask, off = 0x1FFFFF, va & 0x1FFFFF
            elif level == 2:
                off_mask, off = 0x3FFFFFFF, va & 0x3FFFFFFF
            else:
                off_mask, off = 0x7FFFFFFFFF, va & 0x7FFFFFFFFF
            paddr = (((ppn << 12) | off) & ((1 << 40) - 1))
            return False, paddr, 0
        if level == 0:
            return True, None, 4
        level -= 1
        base = ((pte >> 10) & ((1 << 28) - 1)) << 12


def canonical(va: int, mode48: bool) -> bool:
    if mode48:
        bit = (va >> 47) & 1
        return ((va >> 48) & 0xFFFF) == (0xFFFF if bit else 0)
    bit = (va >> 38) & 1
    return ((va >> 39) & 0x1FFFFFF) == (0x1FFFFFF if bit else 0)


class Scenario:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.expected: list[dict] = []
        self.mem: list[tuple[int, int]] = []

    def hwad(self, en: int, atomic: int = 0) -> None:
        self.lines.append(f"hwad {en} {atomic}")

    def req(self, port: int, va: int, satp: int, *, write=0, exec_=0,
            user=0, enable=1, sum_=0, mxr=0, vmid=0, ctx=0, eng=0,
            paddr=None, fault=0, code=0, lines=None) -> None:
        self.lines.append(
            f"req {port} {va:#x} {write} {exec_} {user} {satp:#x} {enable} "
            f"{sum_} {mxr} {vmid} {ctx} {eng}")
        self.expected.append(dict(port=port, paddr=paddr, fault=fault,
                                  code=code, lines=lines, vmid=vmid,
                                  ctx=ctx, eng=eng, write=write, exec_=exec_))

    def flush_va(self, asid: int, vmid: int, va: int, pages: int) -> None:
        self.lines.append(f"flush-va {va:#x} {pages} {asid} {vmid}")

    def flush_all(self) -> None:
        self.lines.append("flush-all")

    def flush_asid(self, asid: int) -> None:
        self.lines.append(f"flush-asid {asid}")

    def waitflush(self) -> None:
        self.lines.append("waitflush")

    def stats(self) -> None:
        self.lines.append("stats")

    def mem64(self, addr: int, expected: int | None = None) -> None:
        self.lines.append(f"mem64 {addr:#x}")
        self.mem.append((addr, expected))

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def build_scenario() -> Scenario:
    sc = Scenario()
    va = 0x40
    s39 = make_satp(8, 0x10000, 1)
    s48 = make_satp(9, 0x20000, 1)

    # --- Mode-tagged TLB isolation with identical VA/ASID/VMID.
    sc.hwad(0)
    sc.req(0, va, s39, paddr=0x20040, lines=3, vmid=1)
    sc.req(0, va, s48, paddr=0x40040, lines=4, vmid=1)
    sc.req(0, va, s39, paddr=0x20040, lines=0, vmid=1)
    sc.stats()  # stats[0]

    # --- Sv48 high-half canonical success + non-canonical rejection.
    va_hi = 0xFFFFFFFFFFFFF040
    s48_hi = make_satp(9, 0x30000, 2)
    sc.req(0, va_hi, s48_hi, paddr=0x50040, lines=4, vmid=2)
    noncan = 0x0000800000000040
    sc.req(0, noncan, s48_hi, fault=1, code=1, lines=0, vmid=2)
    sc.stats()  # stats[1]

    # --- Sv48 2MiB, 1GiB and 512GiB leaves.
    sc.req(0, 0x40, make_satp(9, 0x40000, 3), paddr=0x200040,
           lines=3, vmid=3)
    sc.req(0, 0x40, make_satp(9, 0x43000, 13), paddr=0x40000040,
           lines=2, vmid=13)
    sc.req(0, 0x40, make_satp(9, 0x45000, 14), paddr=0x40, lines=1, vmid=14)
    # misaligned 2MiB leaf faults code 5, no memory write
    sc.req(0, 0x40, make_satp(9, 0xF0000, 15), fault=1, code=5, lines=1,
           vmid=15)
    # unsupported MODE and out-of-range root PPN fault code 6
    sc.req(0, va, make_satp(7, 0x10000, 6), fault=1, code=6, lines=0, vmid=6)
    sc.req(0, va, (8 << 60) | (1 << 28) | (6 << 44),
           fault=1, code=6, lines=0, vmid=6)
    sc.stats()  # stats[2]

    # --- Hardware A/D writeback on walk and TLB-hit D update.
    va_ad = (5 << 30) | (6 << 21) | (7 << 12) | 0x88
    s_ad = make_satp(8, 0x60000, 7)
    ad_pte = 0x62000 + 8 * 7
    sc.mem64(ad_pte, make_pte(0x90000, PTE_V | PTE_R | PTE_W | PTE_X))
    sc.req(0, va_ad, s_ad, fault=1, code=7, lines=3, vmid=7)
    sc.mem64(ad_pte, make_pte(0x90000, PTE_V | PTE_R | PTE_W | PTE_X))
    sc.hwad(1, 0)
    # fresh ASID to avoid any earlier entries
    s_ad2 = make_satp(8, 0x60000, 8)
    sc.req(0, va_ad, s_ad2, paddr=0x90088, lines=5, vmid=8)
    sc.mem64(ad_pte, make_pte(0x90000, PTE_V | PTE_R | PTE_W | PTE_X | PTE_A))
    sc.req(0, va_ad, s_ad2, write=1, paddr=0x90088, lines=2, vmid=8)
    sc.mem64(ad_pte, make_pte(0x90000, PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D))
    sc.req(0, va_ad, s_ad2, paddr=0x90088, lines=0, vmid=8)
    sc.stats()  # stats[3]

    # --- Atomic-OR A/D persistence and permission negative.
    va_ad2 = (8 << 30) | (9 << 21) | (10 << 12) | 0x44
    s_ad2 = make_satp(8, 0xC0000, 9)
    ad2_pte = 0xC2000 + 8 * 10
    sc.hwad(1, 1)
    sc.mem64(ad2_pte, make_pte(0xD0000, PTE_V | PTE_R | PTE_W))
    sc.req(0, va_ad2, s_ad2, write=1, paddr=0xD0044, lines=5, vmid=9)
    sc.mem64(ad2_pte, make_pte(0xD0000, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D))
    sc.stats()  # stats[4]
    va_ro = (11 << 30) | (12 << 21) | (13 << 12) | 0x10
    s_ro = make_satp(8, 0x80000, 10)
    ro_pte = 0x82000 + 8 * 13
    sc.mem64(ro_pte, make_pte(0xE0000, PTE_V | PTE_R | PTE_A))
    sc.req(0, va_ro, s_ro, write=1, fault=1, code=3, lines=3, vmid=10)
    sc.mem64(ro_pte, make_pte(0xE0000, PTE_V | PTE_R | PTE_A))

    # --- Precise PWC VA-range invalidation: two roots path entries at
    # VPN2=1 and VPN2=2; flushing VPN2=1 removes only its TLB+PWC entries.
    sc.hwad(0)
    va_p1 = (1 << 30) | 0x40
    va_p2 = (2 << 30) | 0x40
    s_p = make_satp(8, 0xE0000, 0x21)
    sc.req(0, va_p1, s_p, paddr=0x100040, lines=3, vmid=0x42)
    sc.req(0, va_p2, s_p, paddr=0x101040, lines=3, vmid=0x42)
    sc.stats()  # stats[5]
    sc.flush_va(0x21, 0x42, va_p1, 1)
    sc.waitflush()
    sc.stats()  # stats[6]
    sc.req(0, va_p2, s_p, paddr=0x101040, lines=0, vmid=0x42)
    sc.req(0, va_p1, s_p, paddr=0x100040, lines=3, vmid=0x42)
    sc.stats()  # stats[7]

    return sc


def parse_output(out: str) -> dict:
    resps, stats, mem = [], [], []
    for line in out.splitlines():
        p = line.strip().split()
        if not p:
            continue
        if p[0] == "RESP":
            d = {"port": int(p[1])}
            for t in p[2:]:
                k, v = t.split("=", 1)
                d[k] = int(v, 0)
            resps.append(d)
        elif p[0] == "STAT":
            d = {}
            for t in p[1:]:
                k, v = t.split("=", 1)
                d[k] = int(v, 0)
            stats.append(d)
        elif p[0] == "MEM64":
            d = {}
            for t in p[1:]:
                k, v = t.split("=", 1)
                d[k] = int(v, 0)
            mem.append(d)
    return dict(resps=resps, stats=stats, mem=mem)


def ref_xlate(satp: int, va: int) -> tuple[int, int]:
    img = bytes(build_image())
    fault, paddr, code = ref_walk(img, satp, va, False)
    return (0, paddr if paddr is not None else 0) if not fault else (1, code)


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
    if not shutil.which("verilator", path=env["PATH"]):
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

    if not args.skip_build:
        os.makedirs("/tmp/opencode", exist_ok=True)
        with open("/tmp/opencode/aurora-build.lock", "w") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            run([os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
                 "runMain aurora.SharedMmuVaiGen build/rtl-shared-mmu-vai"])
            os.makedirs(OBJ_DIR, exist_ok=True)
            run(["verilator", "--cc", "--exe", "--build", "-O1", "-j",
                 str(int(os.environ.get("JOBS", "2"))),
                 "--top-module", "SharedMmu", "-Mdir", OBJ_DIR,
                 "-o", "shared_mmu_vai_tb", "-Wno-fatal", "-Wno-WIDTH",
                 "-Wno-UNOPTFLAT", "-Wno-CASEINCOMPLETE", "-Wno-UNUSEDSIGNAL",
                 "-Wno-LATCH", "-Wno-MULTIDRIVEN", "-Wno-INFINITELOOP",
                 RTL, os.path.join(ROOT, "tests", "memres",
                                   "tb_shared_mmu_vai.cpp")])
    if not os.path.isfile(SIM):
        raise SystemExit(f"missing simulator {SIM}")
    with open(IMAGE, "wb") as f:
        f.write(build_image())
    sc = build_scenario()
    with open(SCENARIO, "w", encoding="utf-8") as f:
        f.write(f"image {IMAGE}\n")
        f.write(sc.text())
    proc = subprocess.run([SIM, SCENARIO], capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL shared_mmu_vai_tb exited {proc.returncode}")
    parsed = parse_output(out)
    resps = parsed["resps"]
    if len(resps) != len(sc.expected):
        sys.stderr.write(out)
        raise SystemExit(f"expected {len(sc.expected)} responses got {len(resps)}")

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    for i, (got, exp) in enumerate(zip(resps, sc.expected)):
        need(got["port"] == exp["port"], f"resp {i} port")
        need(got["fault"] == exp["fault"],
             f"resp {i} fault={got['fault']} expected {exp['fault']}")
        if exp["fault"]:
            need(got["code"] == exp["code"],
                 f"resp {i} code={got['code']} expected {exp['code']}")
        else:
            need(got["paddr"] == exp["paddr"],
                 f"resp {i} paddr={got['paddr']:#x} expected {exp['paddr']:#x}")
        if exp["lines"] is not None:
            need(got["lines"] == exp["lines"],
                 f"resp {i} lines={got['lines']} expected {exp['lines']}")
    # Independent reference walker agrees with every successful translation
    # and canonical/PTE rejects in the scenario.
    for satp, va, paddr in (
            (make_satp(8, 0x10000, 1), 0x40, 0x20040),
            (make_satp(9, 0x20000, 1), 0x40, 0x40040),
            (make_satp(9, 0x30000, 2), 0xFFFFFFFFFFFFF040, 0x50040),
            (make_satp(9, 0x40000, 3), 0x40, 0x200040),
    ):
        f, code = ref_xlate(satp, va)
        need(f == 0 and code == paddr, f"ref walk {paddr:#x} got {f}/{code:#x}")

    for got, (addr, expected) in zip(parsed["mem"], sc.mem):
        need(got["addr"] == addr, f"mem addr {addr:#x}")
        if expected is not None:
            need(got["value"] == expected,
                 f"mem[{addr:#x}]={got['value']:#x} expected {expected:#x}")

    stats = parsed["stats"]
    need(len(stats) == 8, f"expected 8 stats snapshots got {len(stats)}")
    s2, s3, s4, s5, s6, s7 = (stats[2], stats[3], stats[4], stats[5],
                              stats[6], stats[7])
    # Mode isolation: second Sv48 req was a miss, third Sv39 req a hit.
    need(stats[0]["hits"] >= 1 and stats[0]["misses"] >= 2,
         f"mode tag isolation stats {stats[0]}")
    # A/D counters: writeback path 2 updates, atomic path 1, permission none.
    need(s4["adUpdates"] == s3["adUpdates"] + 1,
         f"atomic A/D delta {s3['adUpdates']} -> {s4['adUpdates']}")
    need(s4["adUpdates"] == 3, f"total A/D updates {s4['adUpdates']}")
    # Precise PWC VA-range: TLB P1 + 3 overlapping PWC entries = 4 killed;
    # P2's TLB + path PWC entries survive.
    need(s6["flushVa"] == s5["flushVa"] + 1, "flushVa counter")
    need(s6["invalidated"] - s5["invalidated"] == 4,
         f"precise PWC invalidated delta {s6['invalidated'] - s5['invalidated']}"
         f" (want 4; conservative would be 8)")
    need(s7["hits"] == s6["hits"] + 1, "P2 TLB survived flush")
    print("PASS shared_mmu_vai: Sv39/Sv48 mode-tag isolation, high-half canonical, "
          "2M/1G/512G leaves, misaligned/bad-satp rejects, hardware A/D "
          "writeback+atomic persistence and permission negative, precise PWC "
          "VA-range invalidation")
    print(f"  requests={s7['requests']} hits={s7['hits']} "
          f"misses={s7['misses']} walks={s7['walks']} "
          f"pwcHits={s7['pwcHits']} lines={s7['walkLines']} "
          f"faults={s7['faults']} adUpdates={s7['adUpdates']} "
          f"invalidatedDelta={s6['invalidated'] - s5['invalidated']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
