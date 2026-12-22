#!/usr/bin/env python3
"""G4.4.4c bounded ATS/PRI page-request and invalidation full-RTL test.

Runs the opt-in ``AURORA_ATS_PRI=1`` AuroraTop simulator (which also enables
the shared MMU and device-TLB invalidation hierarchy it coordinates with).
Phase A drives the ``ATSPRI_*`` host window at ``0x28c4..0x28ff`` and
replays the same host operations through the independent Python model
(``tests/atspr/model.py``), comparing every read cycle-for-cycle:

* capability/reset, disabled rejection and the full validation fault matrix
  (form/opcode/access/permission/privilege/descriptor/range/queue-full);
* ordered PRG responses, four-entry capacity/peak and hold backpressure;
* PRG response timeout/retry and retry-exhausted terminal fault;
* completion/fault IRQ pending/mask/W1C and STATUS fields.

Phase B exercises the real wired hierarchy: PRGI global/VMID/ASID/VA-range
invalidations increment the SharedMmu shootdown/flush counters and the
CP/graphics flush counters, and a pending TlbInvalidation descriptor holds
off AtsPri's PRGI dispatch until it completes (start-block priority).

On a default build without the feature (``ATSPRI_CAP == 0``) the script
verifies the disabled window reads zero and ignores writes, then exits PASS.

Exit code 77 when the simulator is unavailable.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TESTS = os.path.join(ROOT, "tests")
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, TESTS)

import run_gfxvm_sim as gfxvm  # noqa: E402
from atspr.model import (  # noqa: E402
    ACCESS_EXEC, ACCESS_READ, ACCESS_WRITE, AtsPriModel, CAP, CAP_VALUE,
    COMPLETED, COUNTERS, CTL, DESC, DOORBELL, EVENTS, IRQ,
    LAST_COMPLETION, LAST_FAULT, QUEUE, RANGE_TIMEOUT, STATUS, VA_HI, VA_LO,
    make_desc, make_range_timeout,
)

# ATSPRI host window.
ATSPRI_BASE = 0x28C4
ATSPRI_CAP = 0x28C4
ATSPRI_CTL = 0x28C8
ATSPRI_DOORBELL = 0x28CC
ATSPRI_DESC = 0x28D0
ATSPRI_VA_LO = 0x28D4
ATSPRI_VA_HI = 0x28D8
ATSPRI_RANGE_TIMEOUT = 0x28DC
ATSPRI_STATUS = 0x28E0
ATSPRI_QUEUE = 0x28E4
ATSPRI_COMPLETED = 0x28E8
ATSPRI_COUNTERS = 0x28EC
ATSPRI_EVENTS = 0x28F0
ATSPRI_LAST_COMPLETION = 0x28F4
ATSPRI_LAST_FAULT = 0x28F8
ATSPRI_IRQ = 0x28FC
ATSPRI_END = 0x2900

# DTLB invalidation window (coordination peer).
DTLB_BASE = 0x2100
DTLB_CAP = 0x2100
DTLB_CTL = 0x2104
DTLB_DOORBELL = 0x2108
DTLB_TAGS = 0x210C
DTLB_VA_LO = 0x2110
DTLB_VA_HI = 0x2114
DTLB_RANGE = 0x2118
DTLB_TIMEOUT = 0x211C
DTLB_COMPLETED = 0x2130
DTLB_IRQ = 0x215C

# Shared MMU / graphics / CP evidence windows.
SH_MMU_SHOOTDOWNS = 0x189C
SH_MMU_FLUSH_ALL_COUNT = 0x18A0
SH_MMU_FLUSH_ASID_COUNT = 0x18A4
SH_MMU_FLUSH_VMID_COUNT = 0x18A8
GFX_VM_FLUSH_ASID = 0x1F18
GFX_VM_FLUSH_ALL = 0x1F1C
CP_VM_FLUSH_ASID = 0x1618
CP_VM_FLUSH_ALL = 0x161C

PERM_R = 0b1001


def tags_word(scope: int, asid: int, vmid: int) -> int:
    return ((scope & 3) | ((asid & 0x1FF) << 2) | ((vmid & 0xFF) << 11))


class DiffScript:
    """Build a simulator script and replay ATSPRI-window cycles in the model."""

    def __init__(self) -> None:
        self.sc = gfxvm.Script()
        self.m = AtsPriModel()
        self.track = True
        self.expected: dict[str, int] = {}

    def w(self, addr: int, value: int) -> None:
        self.sc.w(addr, value)
        if not self.track:
            return
        if ATSPRI_BASE <= addr < ATSPRI_END:
            self.m.host_write((addr - ATSPRI_BASE) // 4, value)
        else:
            self.m.tick()
            self.m.tick()

    def read(self, name: str, addr: int) -> None:
        self.sc.read(name, addr)
        if not self.track:
            return
        if ATSPRI_BASE <= addr < ATSPRI_END:
            idx = (addr - ATSPRI_BASE) // 4
            # sim/main.cpp RG calls host_read(addr) twice in fprintf args
            # (right-to-left): the printed value is the second call's read,
            # and two clock steps advance.
            self.m.host_read(idx)
            self.expected[name] = self.m.host_read(idx)
        else:
            self.m.tick()
            self.m.tick()

    def wait_eq(self, addr: int, mask: int, want: int,
                max_cycles: int = 200000) -> None:
        self.sc.wait_eq(addr, mask, want, max_cycles)
        if not self.track:
            return
        if not (ATSPRI_BASE <= addr < ATSPRI_END):
            raise RuntimeError("model-tracked wait must target ATSPRI window")
        idx = (addr - ATSPRI_BASE) // 4
        elapsed = 0
        ok = False
        while elapsed < max_cycles:
            got = self.m.host_read(idx) & mask
            elapsed += 1
            if got == want:
                ok = True
                break
            self.m.tick()
            elapsed += 1
        if not ok:
            raise TimeoutError(f"model wait_eq {addr:#x} mask={mask:#x} "
                               f"want={want:#x}")
        # The simulator prints host_read(addr) once after the loop.
        self.m.host_read(idx)

    def wait_ge(self, addr: int, mask: int, want: int,
                max_cycles: int = 200000) -> None:
        self.sc.wait_ge(addr, mask, want, max_cycles)
        if not self.track:
            return
        if not (ATSPRI_BASE <= addr < ATSPRI_END):
            raise RuntimeError("model-tracked wait must target ATSPRI window")
        idx = (addr - ATSPRI_BASE) // 4
        elapsed = 0
        ok = False
        while elapsed < max_cycles:
            got = self.m.host_read(idx) & mask
            elapsed += 1
            if got >= want:
                ok = True
                break
            self.m.tick()
            elapsed += 1
        if not ok:
            raise TimeoutError(f"model wait_ge {addr:#x} mask={mask:#x} "
                               f"want={want:#x}")
        self.m.host_read(idx)


def set_desc(ds: DiffScript, desc: int, va: int, pages: int,
             timeout: int, retries: int, *, doorbell: bool = True) -> None:
    ds.w(ATSPRI_DESC, desc)
    ds.w(ATSPRI_VA_LO, va & 0xFFFFFFFF)
    ds.w(ATSPRI_VA_HI, (va >> 32) & 0xFFFFFFFF)
    ds.w(ATSPRI_RANGE_TIMEOUT, make_range_timeout(pages, timeout, retries))
    if doorbell:
        ds.w(ATSPRI_DOORBELL, 1)


def build_phase_a(ds: DiffScript) -> None:
    # 1. Reset/capability and disabled doorbell.
    ds.read("cap", ATSPRI_CAP)
    ds.read("ctl_reset", ATSPRI_CTL)
    ds.read("status_reset", ATSPRI_STATUS)
    ds.read("queue_reset", ATSPRI_QUEUE)
    set_desc(ds, make_desc(0, 0, PERM_R, 0, 0, 3, 0x11, 1),
             0x40000000, 1, 8, 0)
    ds.read("events_disabled", ATSPRI_EVENTS)
    ds.read("last_fault_disabled", ATSPRI_LAST_FAULT)
    ds.read("queue_disabled", ATSPRI_QUEUE)
    ds.read("irq_disabled", ATSPRI_IRQ)

    # 2. Enable and clear pending; validation fault matrix.
    ds.w(ATSPRI_IRQ, 3 | (1 << 8) | (1 << 9))
    ds.w(ATSPRI_CTL, 5)
    ds.read("ctl_enabled", ATSPRI_CTL)
    bad = [
        (make_desc(form=1), 1, 0x40000000, 0, "form"),
        (make_desc(opcode=2), 1, 0x40000000, 0, "opcode"),
        (make_desc(access=3), 1, 0x40000000, 0, "access"),
        (make_desc(perm=0, user=0), 1, 0x40000000, 0, "empty_perm"),
        (make_desc(perm=0b0010, user=0), 1, 0x40000000, 0, "w_no_r"),
        (make_desc(perm=PERM_R, user=0), 1, 0x40000000, 0, "priv"),
        (make_desc(perm=PERM_R, access=ACCESS_WRITE), 1, 0x40000000, 0,
         "write_perm"),
        (make_desc(perm=PERM_R, access=ACCESS_EXEC), 1, 0x40000000, 0,
         "exec_perm"),
        (make_desc(reserved=1), 1, 0x40000000, 0, "reserved"),
        (make_desc(scope=2), 1, 0x40000000, 0, "prg_scope"),
        (make_desc(), 1, 0x40000001, 0, "unaligned"),
        (make_desc(), 1, 1 << 39, 0, "high_va"),
        (make_desc(), 0, 0x40000000, 0, "zero_pages"),
        (make_desc(), 65, 0x40000000, 0, "pages65"),
        (make_desc(), 2, 0x7FFFFFF000, 0, "overflow"),
        (make_desc(), 1, 0x40000000, 1, "range_reserved"),
    ]
    for desc, pages, va, rsvd, name in bad:
        set_desc(ds, desc, va, pages, 8, 0, doorbell=False)
        if rsvd:
            ds.w(ATSPRI_RANGE_TIMEOUT, make_range_timeout(pages, 8, 0, 1))
        ds.w(ATSPRI_DOORBELL, 1)
        ds.read(f"bad_{name}_fault", ATSPRI_LAST_FAULT)
        ds.read(f"bad_{name}_queue", ATSPRI_QUEUE)
    ds.read("events_bad", ATSPRI_EVENTS)
    ds.w(ATSPRI_IRQ, 3 | (1 << 8) | (1 << 9))

    # 3. Ordered PRG responses, capacity/peak and hold backpressure.
    ds.w(ATSPRI_CTL, 7)
    for i in range(4):
        perm = 0xB if i == 1 else (0xD if i == 2 else PERM_R)
        access = ACCESS_WRITE if i == 1 else (
            ACCESS_EXEC if i == 2 else ACCESS_READ)
        set_desc(ds, make_desc(0, access, perm, 0, 0, i + 1, i + 1, 1),
                 0x40000000 + i * 0x1000, 1, 200, 1)
    ds.read("queue_full", ATSPRI_QUEUE)
    ds.read("status_hold", ATSPRI_STATUS)
    set_desc(ds, make_desc(0, 0, PERM_R, 0, 0, 9, 9, 1),
             0x40008000, 1, 200, 1)
    ds.read("fault_queue_full", ATSPRI_LAST_FAULT)
    ds.read("queue_full_after_reject", ATSPRI_QUEUE)
    ds.w(ATSPRI_CTL, 5)
    ds.wait_eq(ATSPRI_COMPLETED, 0xFFFFFFFF, 4, 400000)
    ds.read("completed_prg", ATSPRI_COMPLETED)
    ds.read("counters_prg", ATSPRI_COUNTERS)
    ds.read("queue_prg", ATSPRI_QUEUE)
    ds.read("lastcomp_prg", ATSPRI_LAST_COMPLETION)
    ds.read("irq_prg", ATSPRI_IRQ)
    ds.read("events_prg", ATSPRI_EVENTS)
    ds.w(ATSPRI_IRQ, 3 | (1 << 8) | (1 << 9))

    # 4. PRG timeout/retry then clean completion; then terminal fault.
    ds.w(ATSPRI_CTL, 7)
    set_desc(ds, make_desc(0, 0, PERM_R, 0, 0, 5, 6, 1),
             0x40000000, 1, 32, 2)
    ds.wait_eq(ATSPRI_COUNTERS, 0x00FF0000, 2 << 16, 400000)
    ds.read("last_fault_timeout", ATSPRI_LAST_FAULT)
    ds.read("counters_timeout", ATSPRI_COUNTERS)
    ds.read("events_timeout", ATSPRI_EVENTS)
    ds.read("status_retrying", ATSPRI_STATUS)
    ds.w(ATSPRI_CTL, 5)
    ds.wait_eq(ATSPRI_COMPLETED, 0xFFFFFFFF, 5, 400000)
    ds.read("lastcomp_retry_ok", ATSPRI_LAST_COMPLETION)
    ds.read("counters_retry_ok", ATSPRI_COUNTERS)

    ds.w(ATSPRI_CTL, 7)
    set_desc(ds, make_desc(0, 0, PERM_R, 0, 0, 9, 1, 1),
             0x50000000, 1, 8, 0)
    ds.wait_eq(ATSPRI_COMPLETED, 0xFFFFFFFF, 6, 400000)
    ds.read("last_fault_exhausted", ATSPRI_LAST_FAULT)
    ds.read("lastcomp_exhausted", ATSPRI_LAST_COMPLETION)
    ds.read("counters_exhausted", ATSPRI_COUNTERS)
    ds.read("events_exhausted", ATSPRI_EVENTS)
    ds.w(ATSPRI_CTL, 5)

    # 5. IRQ pending/mask/W1C and disabled reject.
    ds.read("irq_before_clear", ATSPRI_IRQ)
    ds.w(ATSPRI_IRQ, 0)
    ds.read("status_irq_masked", ATSPRI_STATUS)
    ds.w(ATSPRI_IRQ, 1)
    ds.read("status_irq_unmasked", ATSPRI_STATUS)
    ds.w(ATSPRI_IRQ, 3 | (1 << 8) | (1 << 9))
    ds.read("irq_cleared", ATSPRI_IRQ)
    ds.w(ATSPRI_CTL, 4)  # disable + irq enable
    set_desc(ds, make_desc(0, 0, PERM_R, 0, 0, 1, 1, 1),
             0x40000000, 1, 8, 0)
    ds.read("last_fault_disabled2", ATSPRI_LAST_FAULT)
    ds.read("irq_fault_pending", ATSPRI_IRQ)
    ds.read("status_fault_pending", ATSPRI_STATUS)
    ds.w(ATSPRI_IRQ, 3 | (1 << 8) | (1 << 9))
    ds.read("irq_final_clear", ATSPRI_IRQ)
    ds.w(ATSPRI_CTL, 5)


def build_phase_b(ds: DiffScript) -> None:
    # Model tracking is complete after Phase A; Phase B checks the wired
    # flush hierarchy and DTLB start-block coordination.
    ds.track = False
    sc = ds.sc
    completed = 6

    def read_counter(addr: int, name: str) -> None:
        sc.read(name, addr)

    # Baseline counters.
    for name, addr in (
        ("base_shoot", SH_MMU_SHOOTDOWNS),
        ("base_sh_asid", SH_MMU_FLUSH_ASID_COUNT),
        ("base_sh_vmid", SH_MMU_FLUSH_VMID_COUNT),
        ("base_sh_all", SH_MMU_FLUSH_ALL_COUNT),
        ("base_gfx_asid", GFX_VM_FLUSH_ASID),
        ("base_gfx_all", GFX_VM_FLUSH_ALL),
        ("base_cp_asid", CP_VM_FLUSH_ASID),
        ("base_cp_all", CP_VM_FLUSH_ALL),
    ):
        read_counter(addr, name)

    sc.w(ATSPRI_IRQ, 3 | (1 << 8) | (1 << 9))
    sc.w(ATSPRI_CTL, 5)

    # 1. ASID invalidation (ASID 3 < 8 -> MCU PASID path + shared ASID flush).
    set_desc(ds, make_desc(1, 0, PERM_R, 0, 2, 3, 0x11, 1),
             0, 1, 64, 2)
    completed += 1
    sc.wait_eq(ATSPRI_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("prgi_asid_lastcomp", ATSPRI_LAST_COMPLETION)
    sc.read("prgi_asid_counters", ATSPRI_COUNTERS)
    read_counter(SH_MMU_SHOOTDOWNS, "after_asid_shoot")
    read_counter(SH_MMU_FLUSH_ASID_COUNT, "after_asid_sh")
    read_counter(GFX_VM_FLUSH_ASID, "after_asid_gfx")
    read_counter(CP_VM_FLUSH_ASID, "after_asid_cp")

    # 2. VA-range invalidation (exact shared VA-range flush; CP/graphics
    # conservatively widen to ASID flush).
    set_desc(ds, make_desc(1, 0, PERM_R, 0, 3, 4, 0x22, 1),
             0x40000000, 2, 64, 2)
    completed += 1
    sc.wait_eq(ATSPRI_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("prgi_va_lastcomp", ATSPRI_LAST_COMPLETION)
    read_counter(SH_MMU_SHOOTDOWNS, "after_va_shoot")
    read_counter(GFX_VM_FLUSH_ASID, "after_va_gfx")
    read_counter(CP_VM_FLUSH_ASID, "after_va_cp")

    # 3. VMID invalidation (shared VMID flush; CP/graphics widen to flush-all).
    set_desc(ds, make_desc(1, 0, PERM_R, 0, 1, 0, 0x33, 1),
             0, 1, 64, 2)
    completed += 1
    sc.wait_eq(ATSPRI_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("prgi_vmid_lastcomp", ATSPRI_LAST_COMPLETION)
    read_counter(SH_MMU_FLUSH_VMID_COUNT, "after_vmid_sh")
    read_counter(GFX_VM_FLUSH_ALL, "after_vmid_gfx")
    read_counter(CP_VM_FLUSH_ALL, "after_vmid_cp")

    # 4. Global invalidation.
    set_desc(ds, make_desc(1, 0, PERM_R, 0, 0, 0, 0, 1),
             0, 1, 64, 2)
    completed += 1
    sc.wait_eq(ATSPRI_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("prgi_global_lastcomp", ATSPRI_LAST_COMPLETION)
    read_counter(SH_MMU_FLUSH_ALL_COUNT, "after_global_sh")
    read_counter(GFX_VM_FLUSH_ALL, "after_global_gfx")
    read_counter(CP_VM_FLUSH_ALL, "after_global_cp")

    # 5. TlbInvalidation start-block coordination: hold a DTLB invalidation
    # unacknowledged, enqueue an AtsPri PRGI behind it, verify it waits, then
    # release DTLB and verify both complete.
    sc.read("dtlb_cap", DTLB_CAP)
    sc.w(DTLB_IRQ, 3 | (1 << 8) | (1 << 9))
    sc.w(DTLB_CTL, 7)  # enable + hold ack + irq enable
    sc.w(DTLB_TAGS, tags_word(2, 5, 0x44))
    sc.w(DTLB_VA_LO, 0)
    sc.w(DTLB_VA_HI, 0)
    sc.w(DTLB_RANGE, 1)
    sc.w(DTLB_TIMEOUT, 64 | (2 << 16))
    sc.w(DTLB_DOORBELL, 1)
    sc.w(ATSPRI_DESC, make_desc(1, 0, PERM_R, 0, 2, 6, 0x55, 1))
    sc.w(ATSPRI_VA_LO, 0)
    sc.w(ATSPRI_VA_HI, 0)
    sc.w(ATSPRI_RANGE_TIMEOUT, make_range_timeout(1, 64, 2))
    sc.w(ATSPRI_DOORBELL, 1)
    sc.read("blocked_atspri_completed", ATSPRI_COMPLETED)
    sc.read("blocked_atspri_status", ATSPRI_STATUS)
    sc.read("blocked_atspri_queue", ATSPRI_QUEUE)
    read_counter(SH_MMU_SHOOTDOWNS, "before_release_shoot")
    read_counter(GFX_VM_FLUSH_ASID, "before_release_gfx")
    read_counter(CP_VM_FLUSH_ASID, "before_release_cp")
    sc.w(DTLB_CTL, 5)
    sc.wait_eq(DTLB_COMPLETED, 0xFFFFFFFF, 1, 400000)
    completed += 1
    sc.wait_eq(ATSPRI_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("released_atspri_lastcomp", ATSPRI_LAST_COMPLETION)
    read_counter(SH_MMU_SHOOTDOWNS, "after_release_shoot")
    read_counter(GFX_VM_FLUSH_ASID, "after_release_gfx")
    read_counter(CP_VM_FLUSH_ASID, "after_release_cp")
    sc.w(ATSPRI_IRQ, 3 | (1 << 8) | (1 << 9))
    sc.w(ATSPRI_CTL, 0)
    sc.w(DTLB_CTL, 0)
    sc.lines.append("E")


def run_sim(sim: str, image: str, script: str,
            max_cycles: int) -> tuple[int, str]:
    proc = subprocess.run(
        [sim, "--image", image, "--script", script,
         "--max-cycles", str(max_cycles), "--quiet"],
        cwd=ROOT, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build", "obj_dir_atspr",
                                   "aurora_sim")))
    ap.add_argument("--max-cycles", type=int, default=4000000)
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        if args.skip_if_missing:
            print(f"SKIP: simulator not available at {args.sim}")
            return 77
        raise SystemExit(f"simulator not available at {args.sim}")

    out_dir = os.path.join(ROOT, "build", "atspr_sim")
    os.makedirs(out_dir, exist_ok=True)
    probe_img = os.path.join(out_dir, "probe.img")
    with open(probe_img, "wb") as f:
        f.write(b"\0" * 64)
    probe_script = os.path.join(out_dir, "probe.script")
    with open(probe_script, "w", encoding="utf-8") as f:
        f.write("RG 0x28c4\nRG 0x28c8\nRG 0x28d0\nRG 0x28e8\n"
                "W 0x28c8 0x5\nW 0x28d0 0x9\nRG 0x28c4\nRG 0x28e8\nE\n")
    rc, out = run_sim(args.sim, probe_img, probe_script, 1000)
    if rc != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL probe exited {rc}")
    pvals = [int(v, 16) for _a, v in gfxvm.REG_RE.findall(out)]
    if len(pvals) != 6:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL probe reads {pvals}")
    if (pvals[0] & 1) == 0:
        if any(v != 0 for v in pvals):
            raise SystemExit(f"FAIL default disabled window reads {pvals}")
        print("PASS atspr_rtl: feature absent in this build; "
              "disabled window reads zero/ignores writes")
        return 0
    if pvals[0] != CAP_VALUE:
        raise SystemExit(f"FAIL CAP {pvals[0]:#x}")

    ds = DiffScript()
    build_phase_a(ds)
    build_phase_b(ds)
    script_path = os.path.join(out_dir, "atspr.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(ds.sc.text())
    image = os.path.join(out_dir, "atspr.img")
    # Minimal zeroed image is sufficient (no CP/kernel launches).
    with open(image, "wb") as f:
        f.write(b"\0" * 0x200000)
    rc, out = run_sim(args.sim, image, script_path, args.max_cycles)
    if rc != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {rc}")
    vals = [int(v, 16) for _a, v in gfxvm.REG_RE.findall(out)]
    names = [name for name, _addr in ds.sc.reads]
    if len(vals) != len(names):
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL expected {len(names)} RG reads, got {len(vals)}")
    regs = dict(zip(names, vals))

    # Phase A: exact differential against the independent Python model.
    for name, want in ds.expected.items():
        got = regs[name]
        if got != want:
            sys.stderr.write(out)
            raise SystemExit(
                f"FAIL model mismatch {name}: rtl={got:#010x} "
                f"model={want:#010x}")
    # Phase A sanity checks on key semantics.
    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    need((regs["cap"] & 0xFFFFFFFF) == CAP_VALUE, "CAP")
    need(regs["ctl_reset"] == 0 and regs["queue_reset"] == 0,
         "reset state")
    need((regs["last_fault_disabled"] & 0xFF) == 2,
         "disabled fault code")
    need((regs["fault_queue_full"] & 0xFF) == 3, "queue full fault code")
    need((regs["queue_full"] & 0xFF) == 4 and
         ((regs["queue_full"] >> 24) & 0xFF) == 4,
         "four-entry queue peak")
    need(regs["completed_prg"] == 4, "four ordered PRG completions")
    need((regs["counters_prg"] & 0xFF) == 4, "PRG ok counter")
    need(((regs["last_fault_timeout"] >> 20) & 1) == 0,
         "timeout non-terminal")
    need((regs["last_fault_timeout"] & 0xFF) == 10, "timeout code")
    need((regs["last_fault_exhausted"] & 0xFF) == 11 and
         ((regs["last_fault_exhausted"] >> 20) & 1) == 1,
         "retry exhausted terminal")
    need((regs["lastcomp_exhausted"] >> 15 & 1) == 1 and
         (regs["lastcomp_exhausted"] >> 16 & 1) == 1,
         "exhausted completion record")

    # Phase B: wired SharedMmu/CP/graphics flush and DTLB coordination.
    def delta(a: str, b: str) -> int:
        return (regs[b] - regs[a]) & 0xFFFFFFFF

    need((regs["prgi_asid_lastcomp"] & 0xFF) == 6 and
         (regs["prgi_asid_lastcomp"] >> 8 & 3) == 1 and
         (regs["prgi_asid_lastcomp"] >> 10 & 3) == 2 and
         (regs["prgi_asid_lastcomp"] >> 12 & 3) == 0,
         "PRGI ASID completion record")
    need(delta("base_shoot", "after_asid_shoot") == 1,
         "PRGI ASID shared shootdown")
    need(delta("base_sh_asid", "after_asid_sh") == 1,
         "PRGI ASID shared flush-asid")
    need(delta("base_gfx_asid", "after_asid_gfx") == 1,
         "PRGI ASID graphics flush-asid")
    need(delta("base_cp_asid", "after_asid_cp") == 1,
         "PRGI ASID CP flush-asid")

    need((regs["prgi_va_lastcomp"] >> 10 & 3) == 3,
         "PRGI VA completion scope")
    need(delta("after_asid_shoot", "after_va_shoot") == 1,
         "PRGI VA shared shootdown")
    need(delta("after_asid_gfx", "after_va_gfx") == 1,
         "PRGI VA graphics widened flush-asid")
    need(delta("after_asid_cp", "after_va_cp") == 1,
         "PRGI VA CP widened flush-asid")

    need((regs["prgi_vmid_lastcomp"] >> 10 & 3) == 1,
         "PRGI VMID completion scope")
    need(delta("base_sh_vmid", "after_vmid_sh") == 1,
         "PRGI VMID shared flush-vmid")
    need(delta("base_gfx_all", "after_vmid_gfx") == 1,
         "PRGI VMID graphics widened flush-all")
    need(delta("base_cp_all", "after_vmid_cp") == 1,
         "PRGI VMID CP widened flush-all")

    need((regs["prgi_global_lastcomp"] >> 10 & 3) == 0,
         "PRGI global completion scope")
    need(delta("base_sh_all", "after_global_sh") == 1,
         "PRGI global shared flush-all")
    need(delta("after_vmid_gfx", "after_global_gfx") == 1,
         "PRGI global graphics flush-all")
    need(delta("after_vmid_cp", "after_global_cp") == 1,
         "PRGI global CP flush-all")

    need((regs["dtlb_cap"] & 1) == 1, "DTLB peer present")
    need(regs["blocked_atspri_completed"] == 10,
         "AtsPri PRGI blocked while DTLB owns invalidation")
    need((regs["blocked_atspri_status"] >> 1 & 1) == 1 and
         (regs["blocked_atspri_status"] >> 8 & 0xF) == 0,
         "AtsPri blocked status busy/idle")
    need((regs["blocked_atspri_queue"] & 0xFF) == 1,
         "AtsPri blocked queue count")
    need(delta("before_release_shoot", "after_release_shoot") >= 1,
         "DTLB + AtsPri serialized shootdowns")
    need((regs["released_atspri_lastcomp"] & 0xFF) == 10 and
         (regs["released_atspri_lastcomp"] >> 8 & 3) == 1,
         "AtsPri completion after DTLB release")
    need(delta("before_release_gfx", "after_release_gfx") >= 1,
         "released PRGI graphics flush")
    need(delta("before_release_cp", "after_release_cp") >= 1,
         "released PRGI CP flush")

    print("PASS atspr_rtl: Phase A model differential "
          f"({len(ds.expected)} reads exact) + Phase B wired "
          "SharedMmu/CP/graphics/DTLB coordination")
    return 0


if __name__ == "__main__":
    sys.exit(main())
