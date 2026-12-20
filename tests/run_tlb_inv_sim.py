#!/usr/bin/env python3
"""G4.4 continuation bounded invalidation protocol full-RTL test.

Runs the opt-in ``AURORA_TLB_INV=1`` AuroraTop simulator and exercises the
host window ``0x2100..0x215f`` plus the real wired invalidation paths:

* capability/reset and disabled-doorbell rejection;
* global/VMID/ASID/VA-range scopes, completion sequence/epoch/counters and
  IRQ pending/mask/W1C;
* malformed descriptor and queue-full negative matrix;
* timeout/retry success and retry-exhausted terminal fault;
* four-entry FIFO ordering and drain deferral;
* stale-epoch suppression of a queued ASID invalidation behind a global one;
* two-stage graphics translation: physical raw baseline vs VA->GPA->HPA
  byte-exact output, stage-2 remap applied through a DTLB VA-range
  invalidation (wired into the graphics two-stage TLB flush), and a
  concurrent CP->DrawEngine two-stage DRAW with a live DTLB invalidation.

On a build without the feature (`DTLB_CAP == 0`) the script verifies the
disabled window reads zero and exits PASS, so the CTest row is non-fatal on
the default simulator.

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
import run_two_stage_sim as ts  # noqa: E402

# Host-visible DTLB window.
DTLB_CAP = 0x2100
DTLB_CTL = 0x2104
DTLB_DOORBELL = 0x2108
DTLB_TAGS = 0x210C
DTLB_VA_LO = 0x2110
DTLB_VA_HI = 0x2114
DTLB_RANGE = 0x2118
DTLB_TIMEOUT = 0x211C
DTLB_STATUS = 0x2120
DTLB_QUEUE_COUNT = 0x2124
DTLB_QUEUE_TAIL = 0x2128
DTLB_QUEUE_ACK = 0x212C
DTLB_COMPLETED = 0x2130
DTLB_FLUSH_ALL = 0x2134
DTLB_FLUSH_ASID = 0x2138
DTLB_FLUSH_VMID = 0x213C
DTLB_FLUSH_VA = 0x2140
DTLB_TIMEOUTS = 0x2144
DTLB_DEFERRALS = 0x2148
DTLB_FAULTS = 0x214C
DTLB_LAST_FAULT = 0x2150
DTLB_LAST_COMPLETION = 0x2154
DTLB_EPOCH = 0x2158
DTLB_IRQ = 0x215C
DTLB_CAP_VALUE = 0x0140043F

# GFX/TS/CP windows used to observe wired flush paths.
GFX_VM_FLUSH_ASID = 0x1F18
GFX_VM_FLUSH_ALL = 0x1F1C
GFX_VM_FAULTS = 0x1F14
CP_VM_FLUSH_ASID = 0x1618
CP_VM_FLUSH_ALL = 0x161C

SCOPE_GLOBAL, SCOPE_VMID, SCOPE_ASID, SCOPE_VA = 0, 1, 2, 3


def tags_word(scope: int, asid: int, vmid: int) -> int:
    return ((scope & 3) | ((asid & 0x1FF) << 2) | ((vmid & 0xFF) << 11))


def new_script() -> gfxvm.Script:
    sc = gfxvm.Script()
    for ctx in range(4):
        sc.w(gfxvm.CP_CTX_SEL, ctx)
        sc.w(gfxvm.CP_CTX_ENABLE, 0)
    return sc


def build_full_script(out_dir: str, paths: dict) -> tuple[gfxvm.Script, int]:
    sc = new_script()
    completed = 0

    def desc(scope: int, asid: int, vmid: int, *,
             va: int | None = None, pages: int | None = None,
             timeout: int | None = None, retries: int | None = None,
             doorbell: bool = True) -> None:
        nonlocal completed
        sc.w(DTLB_TAGS, tags_word(scope, asid, vmid))
        if va is not None or scope == SCOPE_VA:
            va_val = va or 0
            sc.w(DTLB_VA_LO, va_val & 0xFFFFFFFF)
            sc.w(DTLB_VA_HI, (va_val >> 32) & 0xFFFFFFFF)
            sc.w(DTLB_RANGE, pages if pages is not None else 1)
        if timeout is not None or retries is not None:
            t = timeout if timeout is not None else 16
            r = retries if retries is not None else 2
            sc.w(DTLB_TIMEOUT, (t & 0xFFFF) | ((r & 0xF) << 16))
        if doorbell:
            sc.w(DTLB_DOORBELL, 1)

    # --- 1. Reset/disabled state.
    sc.read("cap", DTLB_CAP)
    sc.read("ctl_reset", DTLB_CTL)
    sc.read("status_reset", DTLB_STATUS)
    sc.w(DTLB_TAGS, tags_word(SCOPE_ASID, 3, 0x11))
    sc.w(DTLB_DOORBELL, 1)
    sc.read("faults_disabled", DTLB_FAULTS)
    sc.read("last_fault_disabled", DTLB_LAST_FAULT)
    sc.read("queue_disabled", DTLB_QUEUE_COUNT)

    # --- 2. Enable and run the four scopes (clear the disabled-fault IRQ
    # pending bit first so scope completion evidence is isolated).
    sc.w(DTLB_IRQ, 3 | (1 << 8) | (1 << 9))
    sc.w(DTLB_CTL, 5)  # enable + irq enable
    sc.w(DTLB_TIMEOUT, 64 | (2 << 16))
    sc.w(DTLB_TAGS, tags_word(SCOPE_ASID, 3, 0x11))
    sc.w(DTLB_DOORBELL, 1)
    completed += 1
    sc.wait_eq(DTLB_COMPLETED, 0xFFFFFFFF, completed, 200000)
    sc.read("flush_asid", DTLB_FLUSH_ASID)
    sc.read("lastcomp_asid", DTLB_LAST_COMPLETION)

    sc.w(DTLB_TAGS, tags_word(SCOPE_VMID, 0, 0x22))
    sc.w(DTLB_DOORBELL, 1)
    completed += 1
    sc.wait_eq(DTLB_COMPLETED, 0xFFFFFFFF, completed, 200000)
    sc.read("flush_vmid", DTLB_FLUSH_VMID)

    sc.w(DTLB_TAGS, tags_word(SCOPE_VA, 4, 0x33))
    sc.w(DTLB_VA_LO, 0x40000000)
    sc.w(DTLB_VA_HI, 0)
    sc.w(DTLB_RANGE, 2)
    sc.w(DTLB_DOORBELL, 1)
    completed += 1
    sc.wait_eq(DTLB_COMPLETED, 0xFFFFFFFF, completed, 200000)
    sc.read("flush_va", DTLB_FLUSH_VA)

    sc.w(DTLB_TAGS, tags_word(SCOPE_GLOBAL, 0, 0))
    sc.w(DTLB_DOORBELL, 1)
    completed += 1
    sc.wait_eq(DTLB_COMPLETED, 0xFFFFFFFF, completed, 200000)
    sc.read("flush_all", DTLB_FLUSH_ALL)
    sc.read("irq_pending_scopes", DTLB_IRQ)
    sc.read("status_scopes", DTLB_STATUS)
    sc.read("lastcomp_global", DTLB_LAST_COMPLETION)
    sc.read("epoch_scopes", DTLB_EPOCH)
    sc.read("tail_scopes", DTLB_QUEUE_TAIL)
    sc.read("ack_scopes", DTLB_QUEUE_ACK)
    # Clear both pending IRQ bits; mask remains 3.
    sc.w(DTLB_IRQ, 3 | (1 << 8) | (1 << 9))
    sc.read("irq_scopes_cleared", DTLB_IRQ)

    # --- 3. Malformed descriptor negative matrix.
    sc.read("faults_pre_bad", DTLB_FAULTS)
    sc.w(DTLB_TAGS, tags_word(SCOPE_ASID, 1, 1) | (1 << 19))
    sc.w(DTLB_DOORBELL, 1)
    sc.w(DTLB_TAGS, tags_word(SCOPE_VA, 1, 1))
    sc.w(DTLB_VA_LO, 0x40000001)
    sc.w(DTLB_VA_HI, 0)
    sc.w(DTLB_RANGE, 1)
    sc.w(DTLB_DOORBELL, 1)
    sc.w(DTLB_VA_LO, 0x40000000)
    sc.w(DTLB_RANGE, 0)
    sc.w(DTLB_DOORBELL, 1)
    sc.w(DTLB_RANGE, 65)
    sc.w(DTLB_DOORBELL, 1)
    sc.w(DTLB_VA_LO, 0xFFFFF000)
    sc.w(DTLB_VA_HI, 0x7F)
    sc.w(DTLB_RANGE, 2)
    sc.w(DTLB_DOORBELL, 1)
    sc.read("faults_post_bad", DTLB_FAULTS)
    sc.read("last_fault_bad", DTLB_LAST_FAULT)
    sc.read("queue_after_bad", DTLB_QUEUE_COUNT)
    sc.read("tail_after_bad", DTLB_QUEUE_TAIL)
    sc.read("irq_after_bad", DTLB_IRQ)
    sc.w(DTLB_IRQ, 3 | (1 << 9))
    sc.read("irq_bad_cleared", DTLB_IRQ)

    # --- 4. Timeout/retry followed by clean completion.
    sc.w(DTLB_CTL, 7)  # enable + hold ack + irq enable
    sc.w(DTLB_TIMEOUT, 16 | (2 << 16))
    sc.w(DTLB_TAGS, tags_word(SCOPE_ASID, 0x15, 0))
    sc.read("faults_pre_retry", DTLB_FAULTS)
    sc.w(DTLB_DOORBELL, 1)
    sc.wait_ge(DTLB_TIMEOUTS, 0xFFFFFFFF, 1, 200000)
    sc.read("last_fault_timeout", DTLB_LAST_FAULT)
    sc.w(DTLB_CTL, 5)  # release hold
    completed += 1
    sc.wait_eq(DTLB_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("flush_asid_retry", DTLB_FLUSH_ASID)
    sc.read("timeouts_retry", DTLB_TIMEOUTS)
    sc.read("faults_retry", DTLB_FAULTS)
    sc.read("epoch_retry", DTLB_EPOCH)
    sc.read("lastcomp_retry", DTLB_LAST_COMPLETION)
    sc.read("deferrals_retry", DTLB_DEFERRALS)
    sc.w(DTLB_IRQ, 3 | (1 << 8) | (1 << 9))

    # --- 5. Retry-exhausted terminal fault (retries=0, hold).
    sc.w(DTLB_CTL, 7)
    sc.w(DTLB_TIMEOUT, 2 | (0 << 16))
    sc.w(DTLB_TAGS, tags_word(SCOPE_ASID, 0x16, 0))
    sc.read("flush_asid_pre_term", DTLB_FLUSH_ASID)
    sc.read("epoch_pre_term", DTLB_EPOCH)
    sc.read("timeouts_pre_term", DTLB_TIMEOUTS)
    sc.read("faults_pre_term", DTLB_FAULTS)
    sc.w(DTLB_DOORBELL, 1)
    completed += 1
    sc.wait_eq(DTLB_COMPLETED, 0xFFFFFFFF, completed, 200000)
    sc.read("last_fault_term", DTLB_LAST_FAULT)
    sc.read("lastcomp_term", DTLB_LAST_COMPLETION)
    sc.read("flush_asid_term", DTLB_FLUSH_ASID)
    sc.read("epoch_term", DTLB_EPOCH)
    sc.read("timeouts_term", DTLB_TIMEOUTS)
    sc.read("faults_term", DTLB_FAULTS)
    sc.w(DTLB_IRQ, 3 | (1 << 8) | (1 << 9))

    # --- 6. Queue depth/full, drain deferral and FIFO ordering.
    sc.w(DTLB_CTL, 7)
    sc.w(DTLB_TIMEOUT, 1000 | (2 << 16))
    sc.read("tail_pre_queue", DTLB_QUEUE_TAIL)
    sc.read("faults_pre_queue", DTLB_FAULTS)
    sc.read("asid_pre_queue", DTLB_FLUSH_ASID)
    sc.read("vmid_pre_queue", DTLB_FLUSH_VMID)
    sc.read("va_pre_queue", DTLB_FLUSH_VA)
    sc.read("all_pre_queue", DTLB_FLUSH_ALL)
    sc.w(DTLB_TAGS, tags_word(SCOPE_ASID, 0x21, 0))
    sc.w(DTLB_DOORBELL, 1)
    sc.w(DTLB_TAGS, tags_word(SCOPE_VMID, 0, 0x22))
    sc.w(DTLB_DOORBELL, 1)
    sc.w(DTLB_TAGS, tags_word(SCOPE_VA, 0x23, 0x24))
    sc.w(DTLB_VA_LO, 0x40000000)
    sc.w(DTLB_VA_HI, 0)
    sc.w(DTLB_RANGE, 1)
    sc.w(DTLB_DOORBELL, 1)
    sc.w(DTLB_TAGS, tags_word(SCOPE_GLOBAL, 0, 0))
    sc.w(DTLB_DOORBELL, 1)
    sc.read("queue_count_full", DTLB_QUEUE_COUNT)
    sc.read("status_hold_full", DTLB_STATUS)
    sc.w(DTLB_TAGS, tags_word(SCOPE_ASID, 0x25, 0))
    sc.w(DTLB_DOORBELL, 1)
    sc.read("last_fault_qfull", DTLB_LAST_FAULT)
    sc.read("queue_count_still_full", DTLB_QUEUE_COUNT)
    sc.read("tail_after_qfull", DTLB_QUEUE_TAIL)
    sc.read("deferrals_full", DTLB_DEFERRALS)
    sc.w(DTLB_CTL, 5)
    completed += 4
    sc.wait_eq(DTLB_COMPLETED, 0xFFFFFFFF, completed, 1000000)
    sc.read("asid_post_queue", DTLB_FLUSH_ASID)
    sc.read("vmid_post_queue", DTLB_FLUSH_VMID)
    sc.read("va_post_queue", DTLB_FLUSH_VA)
    sc.read("all_post_queue", DTLB_FLUSH_ALL)
    sc.read("epoch_post_queue", DTLB_EPOCH)
    sc.read("lastcomp_queue", DTLB_LAST_COMPLETION)
    sc.read("irq_queue", DTLB_IRQ)
    sc.w(DTLB_IRQ, 3 | (1 << 8) | (1 << 9))

    # --- 7. Stale-epoch suppression (global ahead, ASID queued behind).
    sc.w(DTLB_CTL, 7)
    sc.w(DTLB_TIMEOUT, 16 | (2 << 16))
    sc.read("stale_pre", DTLB_EPOCH)
    sc.read("all_pre_stale", DTLB_FLUSH_ALL)
    sc.read("asid_pre_stale", DTLB_FLUSH_ASID)
    sc.w(DTLB_TAGS, tags_word(SCOPE_GLOBAL, 0, 0))
    sc.w(DTLB_DOORBELL, 1)
    sc.w(DTLB_TAGS, tags_word(SCOPE_ASID, 0x32, 0))
    sc.w(DTLB_DOORBELL, 1)
    sc.w(DTLB_CTL, 5)  # release hold; global clean then queued ASID is stale
    completed += 2
    sc.wait_eq(DTLB_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.read("stale_post", DTLB_EPOCH)
    sc.read("all_post_stale", DTLB_FLUSH_ALL)
    sc.read("asid_post_stale", DTLB_FLUSH_ASID)
    sc.read("lastcomp_stale", DTLB_LAST_COMPLETION)
    sc.w(DTLB_IRQ, 3 | (1 << 8) | (1 << 9))

    # --- 8. Two-stage graphics raw baseline and translated output.
    sc.read("ts_faults_phys", ts.TS_MMU_STAGE1_FAULTS)
    sc.read("ts_trans_phys", ts.TS_MMU_TRANSLATIONS)
    sc.lines.append(gfxvm.raw_a_line(
        gfxvm.RAW_IN, gfxvm.RAW_B_TRI, gfxvm.RAW_B_PRIMCOUNT,
        gfxvm.RAW_B_TV, gfxvm.RAW_B_FRAG, gfxvm.RAW_B_COUNT,
        gfxvm.RAW_IDX))
    sc.lines.append(gfxvm.raw_o_line(
        gfxvm.RAW_B_FRAG, gfxvm.RAW_B_COLOR, gfxvm.RAW_B_DEPTH,
        gfxvm.RAW_B_COUNT, gfxvm.RAW_B_STENCIL))
    for addr, name in (
            (gfxvm.RAW_B_TRI, "base_tri.bin"),
            (gfxvm.RAW_B_TV, "base_tv.bin"),
            (gfxvm.RAW_B_PRIMCOUNT, "base_primcount.bin"),
            (gfxvm.RAW_B_FRAG, "base_frag.bin"),
            (gfxvm.RAW_B_COUNT, "base_count.bin"),
            (gfxvm.RAW_B_COLOR, "base_color.bin"),
            (gfxvm.RAW_B_DEPTH, "base_depth.bin"),
            (gfxvm.RAW_B_STENCIL, "base_stencil.bin")):
        size = {gfxvm.RAW_B_PRIMCOUNT: 4, gfxvm.RAW_B_COUNT: 4,
                gfxvm.RAW_B_STENCIL: 16}.get(
                    addr, 128 if addr not in (gfxvm.RAW_B_COLOR,
                                              gfxvm.RAW_B_DEPTH) else 64)
        sc.dump(addr, size, name, paths)

    # Enable both stages; stage-2 ASID matches stage-1 ASID 5 so a by-ASID
    # invalidation (the conservative non-shared mapping of VA-range) clears
    # both stages on the graphics path.
    sc.w(gfxvm.SH_MMU_VMID, 0x44)
    sc.w(ts.MMU_SATP_LO, (ts.ROOT_S1 >> 12) & 0xFFFFFFFF)
    sc.w(ts.MMU_SATP_HI, ts.make_satp(ts.ROOT_S1, 5) >> 32)
    sc.w(ts.TS_MMU_S2_SATP_LO, (ts.ROOT_S2 >> 12) & 0xFFFFFFFF)
    sc.w(ts.TS_MMU_S2_SATP_HI, ts.make_satp(ts.ROOT_S2, 5) >> 32)
    sc.w(ts.TS_MMU_CTL, 1)
    sc.w(ts.MMU_ENABLE, 1)
    sc.w(ts.TS_MMU_FLUSH, 1)
    sc.lines.append(gfxvm.raw_a_line(
        gfxvm.VA_RAW_IN, gfxvm.VA_RAW_TRI, gfxvm.VA_RAW_PRIMCOUNT,
        gfxvm.VA_RAW_TV, gfxvm.VA_RAW_FRAG, gfxvm.VA_RAW_COUNT,
        gfxvm.VA_RAW_IDX))
    sc.lines.append(gfxvm.raw_o_line(
        gfxvm.VA_RAW_FRAG, gfxvm.VA_RAW_COLOR, gfxvm.VA_RAW_DEPTH,
        gfxvm.RAW_COUNT, gfxvm.VA_RAW_STENCIL))
    for addr, name in (
            (gfxvm.RAW_TRI, "tr_tri.bin"),
            (gfxvm.RAW_TV, "tr_tv.bin"),
            (gfxvm.RAW_PRIMCOUNT, "tr_primcount.bin"),
            (gfxvm.RAW_FRAG, "tr_frag.bin"),
            (gfxvm.RAW_COUNT, "tr_count.bin"),
            (gfxvm.RAW_COLOR, "tr_color.bin"),
            (gfxvm.RAW_DEPTH, "tr_depth.bin"),
            (gfxvm.RAW_STENCIL, "tr_stencil.bin")):
        size = {gfxvm.RAW_PRIMCOUNT: 4, gfxvm.RAW_COUNT: 4,
                gfxvm.RAW_STENCIL: 16}.get(
                    addr, 128 if addr not in (gfxvm.RAW_COLOR,
                                              gfxvm.RAW_DEPTH) else 64)
        sc.dump(addr, size, name, paths)
    sc.read("gfx_flush_asid_pre", GFX_VM_FLUSH_ASID)
    sc.read("gfx_flush_all_pre", GFX_VM_FLUSH_ALL)
    sc.read("ts_flush_pre", ts.TS_MMU_FLUSH_COUNT)
    sc.read("ts_flush_asid_pre", ts.TS_MMU_FLUSH_ASID_COUNT)
    sc.read("cp_flush_asid_pre", CP_VM_FLUSH_ASID)
    sc.read("cp_flush_all_pre", CP_VM_FLUSH_ALL)

    # Stage-2 colour-page remap applied with a DTLB VA-range invalidation.
    for off in range(0, 64, 4):
        sc.s(gfxvm.RAW_COLOR + off, 0xDEADBEEF)
    new_leaf = ts.leaf(ts.RAW_COLOR_NEW, ts.PTE_RWAD)
    sc.s(ts.L0_S2 + 8 * 7, new_leaf & 0xFFFFFFFF)
    sc.s(ts.L0_S2 + 8 * 7 + 4, (new_leaf >> 32) & 0xFFFFFFFF)
    for off in range(0, 64, 4):
        sc.s(ts.RAW_COLOR_NEW + off, 0xDEADBEEF)
    sc.w(DTLB_IRQ, 3)
    sc.w(DTLB_TAGS, tags_word(SCOPE_VA, 5, 0x44))
    sc.w(DTLB_VA_LO, gfxvm.VA_RAW_COLOR)
    sc.w(DTLB_VA_HI, 0)
    sc.w(DTLB_RANGE, 1)
    sc.w(DTLB_TIMEOUT, 64 | (2 << 16))
    sc.w(DTLB_DOORBELL, 1)
    completed += 1
    sc.wait_eq(DTLB_COMPLETED, 0xFFFFFFFF, completed, 400000)
    sc.lines.append(gfxvm.raw_o_line(
        gfxvm.VA_RAW_FRAG, gfxvm.VA_RAW_COLOR, gfxvm.VA_RAW_DEPTH,
        gfxvm.RAW_COUNT, gfxvm.VA_RAW_STENCIL))
    sc.dump(gfxvm.RAW_COLOR, 64, "remap_old.bin", paths)
    sc.dump(ts.RAW_COLOR_NEW, 64, "remap_new.bin", paths)
    sc.read("gfx_flush_asid_post", GFX_VM_FLUSH_ASID)
    sc.read("gfx_flush_all_post", GFX_VM_FLUSH_ALL)
    sc.read("ts_flush_post", ts.TS_MMU_FLUSH_COUNT)
    sc.read("ts_flush_asid_post", ts.TS_MMU_FLUSH_ASID_COUNT)
    sc.read("cp_flush_asid_post", CP_VM_FLUSH_ASID)
    sc.read("cp_flush_all_post", CP_VM_FLUSH_ALL)
    sc.read("dtlb_va_flushes", DTLB_FLUSH_VA)

    # --- 9. CP -> DrawEngine -> rasterizer/ROP two-stage DRAW, healthy then
    # with a concurrent DTLB invalidation during the draw.
    sc.w(ts.TS_MMU_S2_SATP_LO, (ts.ROOT_S2_CP >> 12) & 0xFFFFFFFF)
    sc.w(ts.TS_MMU_S2_SATP_HI, ts.make_satp(ts.ROOT_S2_CP, 3) >> 32)
    sc.w(ts.TS_MMU_FLUSH, 1)
    c1 = gfxvm.CtxCfg(1)
    c1.ring = gfxvm.VA_RING
    c1.tail = 0x30
    c1.fence = 0x121
    c1.root = gfxvm.ROOT_A
    c1.asid = 3
    c1.vmid = 0x11
    c1.enable_pt = True
    gfxvm.config_ctx(sc, c1)
    sc.w(gfxvm.CP_CTX_ENABLE, 1)
    gfxvm.wait_ctx(sc, 1, 0x30, 0x121)
    sc.read("cp_healthy_fault", gfxvm.CP_CTX_FAULT)
    sc.read("cp_healthy_gfx_faults", GFX_VM_FAULTS)
    sc.dump(gfxvm.PA_SETS[1] + gfxvm.OFF_COLOR, 64,
            "cp_healthy_color.bin", paths)
    sc.w(gfxvm.CP_CTX_ENABLE, 0)
    for off in range(0, 64, 4):
        sc.s(gfxvm.PA_SETS[1] + gfxvm.OFF_COLOR + off, 0xDEADBEEF)
    sc.read("gfx_flush_asid_pre_draw", GFX_VM_FLUSH_ASID)
    sc.read("ts_flush_asid_pre_draw", ts.TS_MMU_FLUSH_ASID_COUNT)
    sc.read("cp_flush_asid_pre_draw", CP_VM_FLUSH_ASID)
    c1.fence = 0x122
    c1.tail = 0x30
    gfxvm.config_ctx(sc, c1)
    sc.w(gfxvm.CP_CTX_ENABLE, 1)
    # Issue a DTLB VA-range invalidation while the CP two-stage DRAW runs.
    sc.w(DTLB_TAGS, tags_word(SCOPE_VA, 3, 0x11))
    sc.w(DTLB_VA_LO, gfxvm.VA_COLOR)
    sc.w(DTLB_VA_HI, 0)
    sc.w(DTLB_RANGE, 1)
    sc.w(DTLB_TIMEOUT, 64 | (2 << 16))
    sc.w(DTLB_DOORBELL, 1)
    completed += 1
    sc.wait_eq(DTLB_COMPLETED, 0xFFFFFFFF, completed, 400000)
    gfxvm.wait_ctx(sc, 1, 0x30, 0x122)
    sc.read("cp_inv_fault", gfxvm.CP_CTX_FAULT)
    sc.read("cp_inv_gfx_faults", GFX_VM_FAULTS)
    sc.dump(gfxvm.PA_SETS[1] + gfxvm.OFF_COLOR, 64,
            "cp_inv_color.bin", paths)
    sc.read("gfx_flush_asid_post_draw", GFX_VM_FLUSH_ASID)
    sc.read("ts_flush_asid_post_draw", ts.TS_MMU_FLUSH_ASID_COUNT)
    sc.read("cp_flush_asid_post_draw", CP_VM_FLUSH_ASID)
    sc.w(gfxvm.CP_CTX_ENABLE, 0)

    # Final protocol evidence.
    sc.read("final_completed", DTLB_COMPLETED)
    sc.read("final_epoch", DTLB_EPOCH)
    sc.read("final_timeouts", DTLB_TIMEOUTS)
    sc.read("final_faults", DTLB_FAULTS)
    sc.read("final_status", DTLB_STATUS)
    sc.w(DTLB_IRQ, 3 | (1 << 8) | (1 << 9))
    sc.read("final_irq", DTLB_IRQ)
    sc.w(ts.TS_MMU_CTL, 0)
    sc.w(ts.MMU_ENABLE, 0)
    sc.lines.append("E")
    return sc, completed


def run_sim(sim: str, image: str, script: str, max_cycles: int) -> tuple[int, str]:
    proc = subprocess.run(
        [sim, "--image", image, "--script", script,
         "--max-cycles", str(max_cycles), "--quiet"],
        cwd=ROOT, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build", "obj_dir", "aurora_sim")))
    ap.add_argument("--max-cycles", type=int, default=8000000)
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        if args.skip_if_missing:
            print(f"SKIP: simulator not available at {args.sim}")
            return 77
        raise SystemExit(f"simulator not available at {args.sim}")

    out_dir = os.path.join(ROOT, "build", "tlb_inv_sim")
    os.makedirs(out_dir, exist_ok=True)
    probe_img = os.path.join(out_dir, "probe.img")
    with open(probe_img, "wb") as f:
        f.write(b"\0" * 64)
    probe_script = os.path.join(out_dir, "probe.script")
    with open(probe_script, "w", encoding="utf-8") as f:
        f.write("RG 0x2100\nRG 0x2104\nRG 0x210c\nE\n")
    rc, out = run_sim(args.sim, probe_img, probe_script, 1000)
    if rc != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL probe exited {rc}")
    pvals = [int(v, 16) for _a, v in gfxvm.REG_RE.findall(out)]
    if len(pvals) != 3:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL probe reads {pvals}")
    if (pvals[0] & 1) == 0:
        if pvals != [0, 0, 0]:
            raise SystemExit(f"FAIL default disabled window reads {pvals}")
        print("PASS tlb_inv_rtl: feature absent in this build; "
              "disabled window reads zero")
        return 0

    image = os.path.join(out_dir, "tlb_inv.img")
    gfxvm.build_image(image)
    ts.add_stage_tables(image)
    paths: dict = {"out_dir": out_dir}
    sc, completed = build_full_script(out_dir, paths)
    script_path = os.path.join(out_dir, "tlb_inv.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    rc, out = run_sim(args.sim, image, script_path, args.max_cycles)
    if rc != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {rc}")
    vals = [int(v, 16) for _a, v in gfxvm.REG_RE.findall(out)]
    names = [name for name, _addr in sc.reads]
    if len(vals) != len(names):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL expected {len(names)} RG reads, got {len(vals)}")
    regs = dict(zip(names, vals))

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {msg}")

    def readf(name: str) -> bytes:
        return open(paths[name], "rb").read()

    # 1. Reset/disabled.
    need(regs["cap"] == DTLB_CAP_VALUE, f"CAP {regs['cap']:#x}")
    need(regs["ctl_reset"] == 0, "CTL reset nonzero")
    need((regs["status_reset"] & 0xFF) == 0x04,
         f"STATUS reset {regs['status_reset']:#x}")
    need(regs["faults_disabled"] == 1, "disabled doorbell fault count")
    need((regs["last_fault_disabled"] & 0xFF) == 2 and
         ((regs["last_fault_disabled"] >> 18) & 1) == 1,
         f"disabled fault {regs['last_fault_disabled']:#x}")
    need(regs["queue_disabled"] == 0, "disabled doorbell queued")

    # 2. Scopes/ordering/completion/IRQ.
    need(regs["flush_asid"] == 1 and regs["flush_vmid"] == 1 and
         regs["flush_va"] == 1 and regs["flush_all"] == 1,
         "scope counters")
    need((regs["lastcomp_asid"] & 0xFF) == 0 and
         ((regs["lastcomp_asid"] >> 8) & 3) == SCOPE_ASID,
         f"ASID completion {regs['lastcomp_asid']:#x}")
    need((regs["lastcomp_global"] & 0xFF) == 3 and
         ((regs["lastcomp_global"] >> 8) & 3) == SCOPE_GLOBAL,
         f"global completion {regs['lastcomp_global']:#x}")
    need((regs["irq_pending_scopes"] & 0x300) == 0x100,
         f"completion IRQ pending {regs['irq_pending_scopes']:#x}")
    need((regs["status_scopes"] & 0x45) == 0x45,
         f"status scopes {regs['status_scopes']:#x}")
    need((regs["epoch_scopes"] & 0xFF) == 4 and
         ((regs["epoch_scopes"] >> 16) & 0xFF) == 0,
         f"epoch scopes {regs['epoch_scopes']:#x}")
    need(regs["tail_scopes"] == 4 and regs["ack_scopes"] == 4,
         "scope queue seq counters")
    need((regs["irq_scopes_cleared"] & 0x300) == 0,
         f"W1C IRQ clear {regs['irq_scopes_cleared']:#x}")

    # 3. Negative matrix.
    need(regs["faults_post_bad"] == regs["faults_pre_bad"] + 5,
         f"bad descriptor fault delta {regs['faults_post_bad']} vs "
         f"{regs['faults_pre_bad']}")
    need((regs["last_fault_bad"] & 0xFF) == 1 and
         ((regs["last_fault_bad"] >> 18) & 1) == 1,
         f"bad descriptor code {regs['last_fault_bad']:#x}")
    need(regs["queue_after_bad"] == 0 and
         regs["tail_after_bad"] == regs["tail_scopes"],
         "bad descriptor queued/advanced tail")
    need((regs["irq_after_bad"] & 0x200) == 0x200,
         f"fault IRQ pending {regs['irq_after_bad']:#x}")
    need((regs["irq_bad_cleared"] & 0x300) == 0,
         f"fault IRQ clear {regs['irq_bad_cleared']:#x}")

    # 4. Timeout/retry success.
    need((regs["last_fault_timeout"] & 0xFF) == 4 and
         ((regs["last_fault_timeout"] >> 18) & 1) == 0,
         f"timeout retry fault {regs['last_fault_timeout']:#x}")
    need(regs["flush_asid_retry"] == 2, "retry completion not applied")
    need(regs["timeouts_retry"] >= 1 and
         regs["faults_retry"] >= regs["faults_pre_retry"] + 1,
         "timeout/fault counters")
    need(((regs["epoch_retry"] >> 24) & 0xFF) >= 1,
         f"retry total {regs['epoch_retry']:#x}")
    need(((regs["lastcomp_retry"] >> 11) & 1) == 0,
         "retry completion faulted")
    need(regs["deferrals_retry"] > 0, "deferral cycles not counted")

    # 5. Retry exhausted.
    need((regs["last_fault_term"] & 0xFF) == 5 and
         ((regs["last_fault_term"] >> 18) & 1) == 1,
         f"terminal fault {regs['last_fault_term']:#x}")
    need(((regs["lastcomp_term"] >> 11) & 1) == 1 and
         ((regs["lastcomp_term"] >> 12) & 1) == 1,
         f"terminal completion flags {regs['lastcomp_term']:#x}")
    need(regs["flush_asid_term"] == regs["flush_asid_pre_term"],
         "terminal fault incremented flush counter")
    need((regs["epoch_term"] & 0xFF) == (regs["epoch_pre_term"] & 0xFF),
         "terminal fault advanced epoch")
    need(regs["timeouts_term"] == regs["timeouts_pre_term"] + 1 and
         regs["faults_term"] == regs["faults_pre_term"] + 1,
         "terminal timeout/fault counters")

    # 6. Queue full/FIFO/IRQ.
    need(regs["queue_count_full"] == 4, f"queue full count {regs['queue_count_full']}")
    need((regs["status_hold_full"] & 0x09) == 0x09,
         f"status hold/busy {regs['status_hold_full']:#x}")
    need((regs["last_fault_qfull"] & 0xFF) == 3,
         f"queue full code {regs['last_fault_qfull']:#x}")
    need(regs["queue_count_still_full"] == 4, "queue full not preserved")
    need(regs["tail_after_qfull"] == regs["tail_pre_queue"] + 4,
         "queue full advanced tail")
    need(regs["deferrals_full"] > 0, "drain deferrals not counted")
    need(regs["asid_post_queue"] == regs["asid_pre_queue"] + 1 and
         regs["vmid_post_queue"] == regs["vmid_pre_queue"] + 1 and
         regs["va_post_queue"] == regs["va_pre_queue"] + 1 and
         regs["all_post_queue"] == regs["all_pre_queue"] + 1,
         "FIFO descriptors not applied in order")
    need((regs["lastcomp_queue"] & 0xFF) == (regs["tail_pre_queue"] + 3) & 0xFF and
         ((regs["lastcomp_queue"] >> 8) & 3) == SCOPE_GLOBAL,
         f"FIFO last completion {regs['lastcomp_queue']:#x}")
    need((regs["irq_queue"] & 0x300) != 0, "queue completion IRQ not pending")

    # 7. Stale epoch.
    need(regs["all_post_stale"] == regs["all_pre_stale"] + 1,
         "stale sequence global not applied")
    need(regs["asid_post_stale"] == regs["asid_pre_stale"],
         "stale ASID was re-applied")
    need(((regs["stale_post"] >> 16) & 0xFF) ==
         (((regs["stale_pre"] >> 16) & 0xFF) + 1),
         f"stale count {regs['stale_pre']:#x}->{regs['stale_post']:#x}")
    need(((regs["lastcomp_stale"] >> 10) & 1) == 1 and
         ((regs["lastcomp_stale"] >> 8) & 3) == SCOPE_ASID,
         f"stale completion {regs['lastcomp_stale']:#x}")

    # 8. Two-stage graphics output and remap via DTLB invalidate.
    need(regs["ts_faults_phys"] == 0 and regs["ts_trans_phys"] == 0,
         "physical baseline counted two-stage translations")
    for base_name, trans_name in (
            ("base_tri.bin", "tr_tri.bin"),
            ("base_tv.bin", "tr_tv.bin"),
            ("base_primcount.bin", "tr_primcount.bin"),
            ("base_frag.bin", "tr_frag.bin"),
            ("base_count.bin", "tr_count.bin"),
            ("base_color.bin", "tr_color.bin"),
            ("base_depth.bin", "tr_depth.bin"),
            ("base_stencil.bin", "tr_stencil.bin")):
        need(readf(base_name) == readf(trans_name),
             f"two-stage {trans_name} differs from physical baseline")
    need(readf("remap_old.bin") == struct.pack("<I", 0xDEADBEEF) * 16,
         "old colour HPA changed after DTLB remap")
    need(readf("remap_new.bin") == readf("base_color.bin"),
         "DTLB remapped colour HPA differs from baseline")
    need(regs["gfx_flush_asid_post"] > regs["gfx_flush_asid_pre"] and
         regs["ts_flush_asid_post"] > regs["ts_flush_asid_pre"],
         "DTLB VA-range did not reach graphics/TS flush-asid paths")
    need(regs["cp_flush_asid_post"] > regs["cp_flush_asid_pre"],
         "DTLB VA-range did not reach CP-VM flush-asid")
    need(regs["gfx_flush_all_post"] == regs["gfx_flush_all_pre"] and
         regs["ts_flush_post"] == regs["ts_flush_pre"],
         "VA-range conservatively flushed all instead of by-ASID")
    need(regs["dtlb_va_flushes"] >= 2, "DTLB flush-va counter")

    # 9. Concurrent CP two-stage DRAW with live invalidation.
    need(regs["cp_healthy_fault"] == 0 and
         regs["cp_healthy_gfx_faults"] == 0,
         f"healthy CP draw fault {regs['cp_healthy_fault']:#x}")
    need(regs["cp_inv_fault"] == 0 and regs["cp_inv_gfx_faults"] == 0,
         f"invalidated CP draw fault {regs['cp_inv_fault']:#x}")
    need(readf("cp_inv_color.bin") == readf("cp_healthy_color.bin"),
         "concurrent invalidated CP DRAW differs from healthy run")
    need(regs["gfx_flush_asid_post_draw"] >
         regs["gfx_flush_asid_pre_draw"] and
         regs["ts_flush_asid_post_draw"] >
         regs["ts_flush_asid_pre_draw"] and
         regs["cp_flush_asid_post_draw"] >
         regs["cp_flush_asid_pre_draw"],
         "concurrent DTLB invalidation not delivered to CP/GFX/TS paths")

    # Final protocol counters.
    need(regs["final_completed"] == completed,
         f"final completed {regs['final_completed']} != {completed}")
    need(((regs["final_epoch"] >> 16) & 0xFF) >= 1, "final stale counter")
    need(((regs["final_epoch"] >> 24) & 0xFF) >= 1, "final retry counter")
    need(regs["final_timeouts"] >= 2, "final timeouts")
    need((regs["final_status"] & 0x45) == 0x45,
         f"final status {regs['final_status']:#x}")
    need((regs["final_irq"] & 0x300) == 0, "final IRQ clear")

    print("PASS tlb_inv_rtl: window/scope/completion/IRQ, negative matrix, "
          "timeout+retry, queue-full/FIFO, stale epoch, two-stage remap via "
          "DTLB invalidation and concurrent CP two-stage DRAW")
    print(f"  completed={regs['final_completed']} "
          f"flush_all={regs['flush_all']} flush_asid={regs['flush_asid_retry']} "
          f"flush_vmid={regs['flush_vmid']} flush_va={regs['dtlb_va_flushes']} "
          f"timeouts={regs['final_timeouts']} faults={regs['final_faults']} "
          f"deferrals={regs['deferrals_retry']} "
          f"epoch={regs['final_epoch']:#x}")
    print(f"  graphics_flush_asid={regs['gfx_flush_asid_post_draw']} "
          f"ts_flush_asid={regs['ts_flush_asid_post_draw']} "
          f"cp_flush_asid={regs['cp_flush_asid_post_draw']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
