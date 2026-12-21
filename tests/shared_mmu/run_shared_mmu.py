#!/usr/bin/env python3
"""Directed Verilator differential for the shared GPU MMU/TLB hierarchy.

Elaborates `aurora.SharedMmuGen` (three requester ports: CP, CU0, CU1), builds
the standalone bench, and drives one scenario that covers:

* CP-fill/CU-hit sharing of a TLB/PWC entry (same ASID+VMID+root) and a
  same-VA mapping to a different physical page per context;
* PWC upper-level reuse across engines (TLB miss with a single PTE line read);
* ASID and VMID tag isolation when a context reuses another context's VA;
* global-leaf survival across flush-by-ASID and eviction by flush-all;
* flush-by-ASID across engines on an ASID root change, VMID flush, and
  full flush while idle;
* concurrent flush drain: a pending request is paused until the drained
  shootdown is applied and then observes the new root, not a stale entry;
* TLB hit/miss/walk/PWC/walk-line and shootdown/drain counters;
* precise fault attribution for unmapped, write-to-RO, non-executable fetch,
  A/D, and privilege faults with engine/context/ASID/VMID/VA/access.

Exit code 77 when the Verilator toolchain is unavailable and
`--skip-if-missing` is passed. Run from the repository root::

    python3 tests/shared_mmu/run_shared_mmu.py
    python3 tests/shared_mmu/run_shared_mmu.py --skip-build
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = os.path.join(ROOT, "hw", "build", "shared_mmu")
RTL_DIR = os.path.join(ROOT, "hw", "build", "rtl-shared-mmu")
RTL = os.path.join(RTL_DIR, "SharedMmu.sv")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "shared_mmu_sim")
IMAGE = os.path.join(BUILD, "shared_mmu_image.bin")
SCENARIO = os.path.join(BUILD, "shared_mmu_scenario.txt")

MEM_BYTES = 1 << 20
PTE_V, PTE_R, PTE_W, PTE_X, PTE_U, PTE_G, PTE_A, PTE_D = (
    0x001, 0x002, 0x004, 0x008, 0x010, 0x020, 0x040, 0x080)
PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
PTE_XO = PTE_V | PTE_X | PTE_A
PTE_RO = PTE_V | PTE_R | PTE_A | PTE_D
PTE_GLOBAL = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D | PTE_G
PTE_U_PAGE = PTE_V | PTE_R | PTE_A | PTE_U

ROOT_A, L1_A, L0_A = 0x10000, 0x11000, 0x12000
ROOT_B, L1_B, L0_B = 0x13000, 0x14000, 0x15000
ROOT_C, L1_C, L0_C = 0x16000, 0x17000, 0x18000

VA0 = 0x40000000
VA1 = 0x40001000  # +1 page
VA_RO = 0x40002000  # +2
VA_XO = 0x40003000  # +3
VA_UNMAPPED = 0x40004000  # +4
VA_AD0 = 0x40005000  # +5
VA_USER = 0x40006000  # +6
VA_GLOBAL = 0x40007000  # +7

PA1, PA2, PA_RO, PA_XO = 0x20000, 0x21000, 0x22000, 0x23000
PA_GLOBAL, PA_B, PA_C = 0x24000, 0x25000, 0x26000
PA_USER = 0x27000


def make_satp(root: int, asid: int) -> int:
    return (8 << 60) | ((asid & 0x1FF) << 44) | ((root >> 12) & 0xFFFFFFFFFF)


def build_image() -> bytearray:
    img = bytearray(MEM_BYTES)

    def put32(addr: int, v: int) -> None:
        for i in range(4):
            img[addr + i] = (v >> (8 * i)) & 0xFF

    def put64(addr: int, v: int) -> None:
        for i in range(8):
            img[addr + i] = (v >> (8 * i)) & 0xFF

    def leaf(table: int, idx: int, pa: int, flags: int) -> None:
        put64(table + 8 * idx, ((pa >> 12) << 10) | flags)

    def ptr(table: int, idx: int, pa: int) -> None:
        put64(table + 8 * idx, ((pa >> 12) << 10) | PTE_V)

    def build(root: int, l1: int, l0: int, pa0: int) -> None:
        ptr(root, 1, l1)
        ptr(l1, 0, l0)
        leaf(l0, 0, pa0, PTE_RWAD)

    build(ROOT_A, L1_A, L0_A, PA1)
    leaf(L0_A, 1, PA2, PTE_RWAD)
    leaf(L0_A, 2, PA_RO, PTE_RO)
    leaf(L0_A, 3, PA_XO, PTE_XO)
    # L0_A[4] deliberately invalid (V=0).
    leaf(L0_A, 5, PA2, PTE_V | PTE_R | PTE_W | PTE_D)  # A=0 -> AD fault
    leaf(L0_A, 6, PA_USER, PTE_U_PAGE)
    leaf(L0_A, 7, PA_GLOBAL, PTE_GLOBAL)

    build(ROOT_B, L1_B, L0_B, PA_B)
    leaf(L0_B, 1, PA_B, PTE_RWAD)
    leaf(L0_B, 2, PA_B, PTE_RO)
    leaf(L0_B, 3, PA_B, PTE_RWAD)

    build(ROOT_C, L1_C, L0_C, PA_C)
    leaf(L0_C, 1, PA_C, PTE_RWAD)

    for addr, val in ((PA1, 0x11111111), (PA2, 0x22222222),
                      (PA_B, 0xBBBBBBBB), (PA_C, 0xCCCCCCCC)):
        put32(addr, val)
    return img


class Scenario:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.expected_responses: list[dict] = []
        self.stats_snapshots: list[dict] = []
        self.flush_dones: list[dict] = []
        self.accepts: list[tuple[int, int]] = []

    def req_line(self, port: int, va: int, satp: int, *, write=0, exec_=0,
                 user=0, enable=1, sum_=0, mxr=0, vmid=0, ctx=0, eng=0) -> str:
        return (f"{va:#x} {write} {exec_} {user} {satp:#x} {enable} "
                f"{sum_} {mxr} {vmid} {ctx} {eng}")

    def req(self, port: int, va: int, satp: int, expect_pa: int | None = None,
            expect_fault: int = 0, expect_code: int = 0, expect_lines: int | None = None,
            **kw) -> None:
        if expect_lines is None:
            expect_lines = kw.pop("lines", None)
        if "lines" in kw:
            kw.pop("lines")
        self.lines.append(f"req {port} " + self.req_line(port, va, satp, **kw))
        self.expected_responses.append(dict(
            port=port, paddr=expect_pa, fault=expect_fault, code=expect_code,
            vmid=kw.get("vmid", 0), ctx=kw.get("ctx", 0),
            eng=kw.get("eng", 0), write=kw.get("write", 0),
            exec_=kw.get("exec_", 0), lines=expect_lines))

    def issue(self, port: int, va: int, satp: int, **kw) -> None:
        self.lines.append(f"issue {port} " + self.req_line(port, va, satp, **kw))

    def start(self, port: int, va: int, satp: int, **kw) -> None:
        self.lines.append(f"start {port} " + self.req_line(port, va, satp, **kw))

    def consume(self, port: int, expect_pa: int | None = None,
                expect_fault: int = 0, expect_code: int = 0,
                expect_lines: int | None = None, **kw) -> None:
        if expect_lines is None:
            expect_lines = kw.pop("lines", None)
        if "lines" in kw:
            kw.pop("lines")
        self.lines.append(f"consume {port}")
        self.expected_responses.append(dict(
            port=port, paddr=expect_pa, fault=expect_fault, code=expect_code,
            vmid=kw.get("vmid", 0), ctx=kw.get("ctx", 0),
            eng=kw.get("eng", 0), write=kw.get("write", 0),
            exec_=kw.get("exec_", 0), lines=expect_lines))

    def flush_asid(self, asid: int) -> None:
        self.lines.append(f"flush-asid {asid}")

    def flush_vmid(self, vmid: int) -> None:
        self.lines.append(f"flush-vmid {vmid}")

    def flush_va(self, asid: int, vmid: int, va: int, pages: int) -> None:
        self.lines.append(f"flush-va {va:#x} {pages} {asid} {vmid}")

    def flush_all(self) -> None:
        self.lines.append("flush-all")

    def waitflush(self) -> None:
        self.lines.append("waitflush")

    def stats(self) -> None:
        self.lines.append("stats")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def build_scenario() -> Scenario:
    sc = Scenario()
    sA3_11 = make_satp(ROOT_A, 3)
    sA3_22 = make_satp(ROOT_A, 3)
    sB3_22 = make_satp(ROOT_B, 3)
    sB4_11 = make_satp(ROOT_B, 4)
    sC3_11 = make_satp(ROOT_C, 3)
    sA5_33 = make_satp(ROOT_A, 5)
    sA7_44 = make_satp(ROOT_A, 7)
    sC7_44 = make_satp(ROOT_C, 7)
    sA8_55 = make_satp(ROOT_A, 8)

    # --- Phase A: cross-engine shared TLB/PWC and context tags.
    sc.req(0, VA0, sA3_11, PA1, lines=3, vmid=0x11, ctx=0, eng=0)
    sc.req(1, VA0, sA3_11, PA1, lines=0, vmid=0x11, ctx=0, eng=1)
    sc.req(1, VA1, sA3_11, PA2, lines=1, vmid=0x11, ctx=0, eng=1)
    sc.stats()  # snapshots[0]
    # Same VA/ASID but different VMID/root must not hit the CP entry.
    sc.req(1, VA0, sB3_22, 0x25000, lines=3, vmid=0x22, ctx=1, eng=1)
    # Different ASID on the same VA/root must not alias either.
    sc.req(1, VA0, sB4_11, 0x25000, lines=3, vmid=0x11, ctx=2, eng=1)
    # Global mapping: filled via CP, matched by a different CU context.
    sc.req(0, VA_GLOBAL, sA3_11, PA_GLOBAL, lines=1, vmid=0x11, ctx=0, eng=0)
    sc.req(2, VA_GLOBAL, sA5_33, PA_GLOBAL, lines=0, vmid=0x33, ctx=1, eng=1)
    sc.stats()  # snapshots[1]

    # --- Phase B: flush-by-ASID across engines + root change.
    sc.req(0, VA0, sA3_11, PA1, lines=0, vmid=0x11, ctx=0, eng=0)
    sc.flush_asid(3)
    sc.waitflush()
    # ASID 3 root change (root A -> root C, same VA) now must walk the new root.
    sc.req(1, VA0, sC3_11, PA_C, lines=3, vmid=0x11, ctx=0, eng=1)
    # ASID 4 entry and the global entry survive flush-by-ASID 3.
    sc.req(1, VA0, sB4_11, 0x25000, lines=0, vmid=0x11, ctx=2, eng=1)
    sc.req(2, VA_GLOBAL, sA5_33, PA_GLOBAL, lines=0, vmid=0x33, ctx=1, eng=1)
    sc.stats()  # snapshots[2]

    # --- Phase C: flush-by-VMID.
    sc.req(1, VA0, sB3_22, 0x25000, lines=3, vmid=0x22, ctx=1, eng=1)
    sc.flush_vmid(0x22)
    sc.waitflush()
    sc.req(1, VA0, sB3_22, 0x25000, lines=3, vmid=0x22, ctx=1, eng=1)
    # ASID 4 / VMID 0x11 still hits.
    sc.req(1, VA0, sB4_11, 0x25000, lines=0, vmid=0x11, ctx=2, eng=1)
    sc.stats()  # snapshots[3]

    # --- Phase D: flush-all while idle clears global and non-global.
    sc.req(2, VA_GLOBAL, sA5_33, PA_GLOBAL, lines=0, vmid=0x33, ctx=1, eng=1)
    sc.flush_all()
    sc.waitflush()
    sc.req(2, VA_GLOBAL, sA5_33, PA_GLOBAL, lines=3, vmid=0x33, ctx=1, eng=1)
    sc.req(1, VA0, sB4_11, 0x25000, lines=3, vmid=0x11, ctx=2, eng=1)
    sc.stats()  # snapshots[4]

    # --- Phase E: concurrent pending request during a shootdown drain.
    sc.flush_all()
    sc.waitflush()
    # Port 0 starts a walk under root A with ASID 7 / VMID 0x44.
    sc.issue(0, VA0, sA7_44, vmid=0x44, ctx=0, eng=0)
    # Shoot down ASID 7 while the walk/response is in flight.
    sc.flush_asid(7)
    # Port 1 presents a request for the new root C with the same tags while
    # the flush is draining; it must wait for the applied flush and then walk
    # root C, not hit a pre-flush root-A entry.
    sc.issue(1, VA0, sC7_44, vmid=0x44, ctx=0, eng=1)
    sc.consume(0, PA1, lines=3, vmid=0x44, ctx=0, eng=0)
    sc.lines.append("waitaccept 1")
    sc.consume(1, PA_C, lines=3, vmid=0x44, ctx=0, eng=1)
    sc.stats()  # snapshots[5]

    # --- Phase F: precise fault attribution.
    # Unmapped read from the CP.
    sc.req(0, VA_UNMAPPED, sA8_55, None, 1, 2, lines=3,
           vmid=0x55, ctx=1, eng=0)
    # Write to a read-only leaf from a CU data access.
    sc.req(1, VA_RO, sA8_55, None, 1, 3, lines=1, write=1,
           vmid=0x55, ctx=0, eng=1)
    # Execute from an XO page succeeds (and fills an entry).
    sc.req(2, VA_XO, sA8_55, PA_XO, lines=1, exec_=1,
           vmid=0x55, ctx=2, eng=1)
    # Execute from a non-executable RW page faults as a CU I-fetch fault.
    sc.req(2, VA0, sA8_55, None, 1, 3, lines=1, exec_=1,
           vmid=0x55, ctx=2, eng=1)
    # Load from an execute-only page without MXR faults in S-mode.
    sc.req(1, VA_XO, sA8_55, None, 1, 3, lines=0,
           vmid=0x55, ctx=0, eng=1)
    # A=0 on a read faults with the A/D code.
    sc.req(0, VA_AD0, sA8_55, None, 1, 7, lines=1,
           vmid=0x55, ctx=1, eng=0)
    # S-mode read of a U page without SUM faults with the privilege code.
    sc.req(1, VA_USER, sA8_55, None, 1, 8, lines=1,
           vmid=0x55, ctx=0, eng=1)
    sc.stats()  # snapshots[6]
    # --- Phase G: graphics engine class (engine=2) shares TLB entries with
    # the compute engines and gets its own fault attribution.
    sc.req(2, VA_RO, sA8_55, PA_RO, vmid=0x55, ctx=3, eng=2)
    sc.req(2, VA_RO, sA8_55, PA_RO, lines=0, vmid=0x55, ctx=3, eng=2)
    sc.req(2, VA_UNMAPPED, sA8_55, None, 1, 2, vmid=0x55, ctx=3, eng=2)
    sc.stats()  # snapshots[7]

    # --- Phase H: VA-range invalidation matching by (ASID, VMID, range).
    # Fill non-global entries under ASID 9/VMID 0x66 at VA0 and VA1, a global
    # leaf, plus same-VA entries with a different VMID and a different ASID.
    sA9_66 = make_satp(ROOT_A, 9)
    sA9_67 = make_satp(ROOT_A, 9)
    sA10_66 = make_satp(ROOT_A, 10)
    sc.req(0, VA0, sA9_66, PA1, lines=3, vmid=0x66, eng=0)
    sc.req(0, VA1, sA9_66, PA2, lines=1, vmid=0x66, eng=0)
    sc.req(0, VA_GLOBAL, sA9_66, PA_GLOBAL, lines=1, vmid=0x66, eng=0)
    sc.req(1, VA0, sA9_67, PA1, lines=3, vmid=0x67, eng=1)
    sc.req(1, VA0, sA10_66, PA1, lines=3, vmid=0x66, eng=1)
    sc.stats()  # snapshots[8]
    # Flush only [VA0, VA0+4KiB) for ASID 9/VMID 0x66.
    sc.flush_va(9, 0x66, VA0, 1)
    sc.waitflush()
    # VA0 misses/walks again; VA1 is outside the range and still hits.
    sc.req(0, VA0, sA9_66, PA1, lines=3, vmid=0x66, eng=0)
    sc.req(0, VA1, sA9_66, PA2, lines=0, vmid=0x66, eng=0)
    # Different VMID, different ASID and the global leaf survive.
    sc.req(1, VA0, sA9_67, PA1, lines=0, vmid=0x67, eng=1)
    sc.req(1, VA0, sA10_66, PA1, lines=0, vmid=0x66, eng=1)
    sc.req(2, VA_GLOBAL, sA9_66, PA_GLOBAL, lines=0, vmid=0x66, eng=2)
    # A two-page range covers VA0 and VA1 for ASID 9/VMID 0x66.
    sc.flush_va(9, 0x66, VA0, 2)
    sc.waitflush()
    sc.req(0, VA1, sA9_66, PA2, lines=3, vmid=0x66, eng=0)
    sc.stats()  # snapshots[9]

    # --- Phase I: MCU aperture engine class (engine=3) shares the same
    # ASID/VMID-tagged hierarchy; a CP request can hit an MCU-filled entry
    # and MCU faults are attributed separately.
    sA11_77 = make_satp(ROOT_A, 11)
    sc.req(1, VA0, sA11_77, PA1, lines=3, vmid=0x77, ctx=7, eng=3)
    sc.req(0, VA0, sA11_77, PA1, lines=0, vmid=0x77, ctx=7, eng=0)
    sc.req(1, VA_UNMAPPED, sA11_77, None, 1, 2,
           vmid=0x77, ctx=7, eng=3)
    sc.stats()  # snapshots[10]
    return sc


def parse_output(out: str) -> dict:
    resps, stats, flushes, accepts, lastfaults = [], [], [], [], []
    for line in out.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "RESP":
            d = {"port": int(parts[1])}
            for tok in parts[2:]:
                k, v = tok.split("=", 1)
                d[k] = int(v, 0)
            resps.append(d)
        elif parts[0] == "STAT":
            d = {}
            for tok in parts[1:]:
                k, v = tok.split("=", 1)
                d[k] = int(v, 0)
            stats.append(d)
        elif parts[0] == "LASTFAULT":
            d = {}
            for tok in parts[1:]:
                k, v = tok.split("=", 1)
                d[k] = int(v, 0)
            lastfaults.append(d)
        elif parts[0] == "FLUSH_DONE":
            d = {}
            for tok in parts[2:]:
                k, v = tok.split("=", 1)
                d[k] = int(v, 0)
            d["cycle"] = int(parts[1].split("=")[1], 0)
            flushes.append(d)
        elif parts[0] == "ACCEPT":
            accepts.append((int(parts[1]), int(parts[2].split("=")[1], 0)))
    return dict(resps=resps, stats=stats,
                lastfault=lastfaults[-1] if lastfaults else {},
                lastfaults=lastfaults, flushes=flushes, accepts=accepts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()

    if not shutil.which("verilator"):
        if args.skip_if_missing:
            print("SKIP: verilator not available")
            return 77
        raise SystemExit("verilator not available")
    os.makedirs(BUILD, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = env.get("PATH", "")

    def run(cmd: list[str], cwd: str = ROOT) -> None:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout + proc.stderr)
            raise SystemExit(f"command failed: {' '.join(cmd)}")

    if not args.skip_build:
        run([os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
             "runMain aurora.SharedMmuGen build/rtl-shared-mmu"])
        os.makedirs(OBJ_DIR, exist_ok=True)
        run(["verilator", "--cc", "--exe", "--build", "-O1", "-j",
             str(int(os.environ.get("JOBS", "2"))),
             "--top-module", "SharedMmu", "-Mdir", OBJ_DIR,
             "-o", "shared_mmu_sim", "-Wno-fatal", "-Wno-WIDTH",
             "-Wno-UNOPTFLAT", "-Wno-CASEINCOMPLETE", "-Wno-UNUSEDSIGNAL",
             "-Wno-LATCH", "-Wno-MULTIDRIVEN", "-Wno-INFINITELOOP",
             RTL, os.path.join(ROOT, "tests", "shared_mmu", "tb_shared_mmu.cpp")])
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
        raise SystemExit(f"FAIL shared_mmu_sim exited {proc.returncode}")

    parsed = parse_output(out)
    resps = parsed["resps"]
    if len(resps) != len(sc.expected_responses):
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL expected {len(sc.expected_responses)} responses, got {len(resps)}")

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    for i, (got, exp) in enumerate(zip(resps, sc.expected_responses)):
        ctxmsg = f"response {i} port {exp['port']}"
        need(got["port"] == exp["port"], f"{ctxmsg} port={got['port']}")
        need(got["fault"] == exp["fault"], f"{ctxmsg} fault={got['fault']}")
        if exp["fault"]:
            need(got["code"] == exp["code"],
                 f"{ctxmsg} code={got['code']} expected {exp['code']}")
        else:
            need(got["paddr"] == exp["paddr"],
                 f"{ctxmsg} paddr=0x{got['paddr']:x} expected 0x{exp['paddr']:x}")
        need(got["vmid"] == exp["vmid"], f"{ctxmsg} vmid={got['vmid']}")
        need(got["ctx"] == exp["ctx"], f"{ctxmsg} ctx={got['ctx']}")
        need(got["engine"] == exp["eng"], f"{ctxmsg} engine={got['engine']}")
        need(got["write"] == exp["write"], f"{ctxmsg} write={got['write']}")
        need(got["exec"] == exp["exec_"], f"{ctxmsg} exec={got['exec']}")
        if exp["lines"] is not None:
            need(got["lines"] == exp["lines"],
                 f"{ctxmsg} lines={got['lines']} expected {exp['lines']}")

    stats = parsed["stats"]
    need(len(stats) == 11, f"expected 11 stat snapshots, got {len(stats)}")
    # Phase A/B/C/D/E/F counter deltas.
    # snapshot 0: req 3, hit 1, miss 2, walks 2, pwc >=2, lines 4
    s0 = stats[0]
    need(s0["requests"] == 3 and s0["hits"] == 1 and s0["misses"] == 2 and
         s0["walks"] == 2, f"phase A counters {s0}")
    need(s0["pwcHits"] >= 2 and s0["walkLines"] == 4,
         f"phase A PWC counters {s0}")
    s1 = stats[1]
    need(s1["requests"] == 7 and s1["hits"] == 2,
         f"phase A isolation counters {s1}")
    # Phase B: hit + flush-asid + new root miss + surviving asid4/global hits.
    s2 = stats[2]
    need(s2["hits"] == s1["hits"] + 3,
         f"phase B hits {s2['hits']} vs {s1['hits']}")
    need(s2["flushAsid"] == s1["flushAsid"] + 1,
         f"phase B flushAsid {s2}")
    need(s2["invalidated"] > s1["invalidated"] + 3,
         f"phase B invalidated {s2['invalidated']} vs {s1['invalidated']}")
    need(s2["shootdowns"] == s1["shootdowns"] + 1,
         f"phase B shootdowns {s2}")
    # Phase C: flush-vmid kills only VMID 0x22, ASID4 hit survives.
    s3 = stats[3]
    need(s3["flushVmid"] == s2["flushVmid"] + 1,
         f"phase C flushVmid {s3}")
    need(s3["invalidated"] >= s2["invalidated"] + 1,
         f"phase C invalidated {s3}")
    # Phase D: flush-all clears global & non-global.
    s4 = stats[4]
    need(s4["flushAll"] == s3["flushAll"] + 1,
         f"phase D flushAll {s4}")
    need(s4["invalidated"] >= s3["invalidated"] + 2,
         f"phase D invalidated {s4}")
    # Phase E: concurrent drain.
    s5 = stats[5]
    need(s5["flushAll"] == s4["flushAll"] + 1, f"phase E flushAll {s5}")
    need(s5["flushAsid"] == s4["flushAsid"] + 1, f"phase E flushAsid {s5}")
    need(s5["drainCycles"] > s4["drainCycles"], f"phase E drainCycles {s5}")
    need(s5["maxDrain"] > s4["maxDrain"], f"phase E maxDrain {s5}")
    fl = parsed["flushes"]
    need(len(fl) >= 5, f"expected >=5 flush events, got {len(fl)}")
    # Find the ASID-7 flush and check pending port 1 was accepted after it.
    asid7 = [e for e in fl
             if e.get("appliedAsid") == 1 and e.get("appliedAsidVal") == 7
             and e.get("busy", 0) == 0]
    need(len(asid7) >= 1, "missing ASID-7 FLUSH_DONE")
    accept1 = [c for p, c in parsed["accepts"] if p == 1]
    need(accept1 and accept1[-1] > asid7[-1]["cycle"],
         f"pending port 1 accepted before ASID-7 flush applied: {parsed['accepts']}")
    # Phase F: faults, attribution and per-engine counters.
    s6 = stats[6]
    need(s6["faultCP"] == s5["faultCP"] + 2, f"phase F CP faults {s6}")
    need(s6["faultCUData"] == s5["faultCUData"] + 3, f"phase F CU data faults {s6}")
    need(s6["faultCUFetch"] == s5["faultCUFetch"] + 1, f"phase F CU fetch faults {s6}")
    need(s6["faults"] == s5["faults"] + 6, f"phase F total faults {s6}")
    # Phase G: graphics engine share hit and fault attribution.
    s7 = stats[7]
    need(s7["requests"] == s6["requests"] + 3 and
         s7["hits"] == s6["hits"] + 1 and
         s7["faults"] == s6["faults"] + 1 and
         s7["faultGraphics"] == s6["faultGraphics"] + 1,
         f"phase G graphics counters {s7}")
    # Phase H: VA-range TLB match and PWC conservative drop.
    s8 = stats[8]
    s9 = stats[9]
    need(s9["flushVa"] == s8["flushVa"] + 2,
         f"phase H flushVa counter {s9['flushVa']} vs {s8['flushVa']}")
    need(s9["shootdowns"] == s8["shootdowns"] + 2,
         f"phase H shootdowns {s9}")
    need(s9["invalidated"] >= s8["invalidated"] + 4,
         f"phase H invalidated {s9['invalidated']} vs {s8['invalidated']}")
    # The ASID-9/VMID-0x66 VA1 walk after the two-page flush shows the range
    # match reached a second 4 KiB entry (walk 3 lines because matching PWC
    # entries were conservatively dropped).
    # Phase I: MCU engine class shares a CP-visible TLB entry and gets its own
    # fault attribution counter/last-fault tags.
    s10 = stats[10]
    need(s10["faultMCU"] == s9["faultMCU"] + 1,
         f"phase I MCU fault counter {s10}")
    need(s10["requests"] == s9["requests"] + 3 and
         s10["hits"] == s9["hits"] + 1,
         f"phase I MCU sharing counters {s10}")
    # Phase H has no fault; preserve and check the earlier graphics fault.
    gfx_lf = {}
    for snap in parsed["lastfaults"]:
        if snap.get("engine") == 2 and snap.get("ctx") == 3:
            gfx_lf = snap
    need(gfx_lf.get("valid") == 1 and gfx_lf.get("code") == 2 and
         gfx_lf.get("addr") == VA_UNMAPPED and gfx_lf.get("write") == 0 and
         gfx_lf.get("exec") == 0 and gfx_lf.get("asid") == 8 and
         gfx_lf.get("vmid") == 0x55 and gfx_lf.get("engine") == 2 and
         gfx_lf.get("ctx") == 3, f"graphics fault attribution {gfx_lf}")
    lf = parsed["lastfault"]
    need(lf.get("valid") == 1 and lf.get("code") == 2 and
         lf.get("addr") == VA_UNMAPPED and lf.get("write") == 0 and
         lf.get("exec") == 0 and lf.get("asid") == 11 and
         lf.get("vmid") == 0x77 and lf.get("engine") == 3 and
         lf.get("ctx") == 7, f"MCU fault attribution {lf}")

    print("PASS shared_mmu: cross-engine share/hit, PWC reuse, ASID/VMID "
          "isolation, flush-all/asid/vmid, concurrent drain, faults, "
          "graphics/MCU engine attribution")
    print(f"  requests={s10['requests']} hits={s10['hits']} misses={s10['misses']} "
          f"walks={s10['walks']} pwcHits={s10['pwcHits']} lines={s10['walkLines']} "
          f"faults={s10['faults']} shootdowns={s10['shootdowns']} "
          f"invalidated={s10['invalidated']} drainCycles={s10['drainCycles']} "
          f"maxDrain={s10['maxDrain']} faultCP={s10['faultCP']} "
          f"faultCUData={s10['faultCUData']} faultCUFetch={s10['faultCUFetch']} "
          f"faultGraphics={s10['faultGraphics']} faultMCU={s10['faultMCU']} "
          f"flushVa={s10['flushVa']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
