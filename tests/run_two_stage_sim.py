#!/usr/bin/env python3
"""G4.4 bounded two-stage translation full-RTL test (default aurora_sim).

Drives the default simulator through the new host window at
``0x1d80..0x1def`` and the real legacy-host graphics path
(``GfxMemTranslator`` -> Rasterizer/ROP/PrimitiveAssembler line ports):

* capability/status/reset defaults of the two-stage window;
* physical raw indexed graphics baseline (stage 1/2 disabled);
* stage-1 root mapping VA_RAW_* -> GPA 0x4000_0xxx and stage-2 root mapping
  GPA -> HPA raw pages, with both walkers reaching the shared L2 stream;
* the translated raw A/O job outputs match the physical baseline byte-for-byte,
  proving the final HPAs came from stage 2 (the GPAs are out of memory);
* stage-2 leaf remap + explicit ``TS_MMU_FLUSH`` observes the new HPA and
  leaves the old colour page untouched;
* ``TS_MMU_*`` request/TLB/walk/walk-line/translation counters and
  stage-1/stage-2 statistics; host status reflects an invalid stage-2
  configuration (MODE != Sv39) loudly;
* Bounded nested stage-1 PTE GPA->HPA walk (G4.4.3): stage-1 tables stored at
  HPAs 0x90000.. but addressed by GPAs 0x60000.. through a fresh stage-2 tree,
  raw A/O output byte-exact vs the physical baseline, stage-1 L0 table-page
  remap to an alternate HPA + ``TS_MMU_FLUSH`` (old colour untouched, new
  colour equals baseline), nested-without-stage-2 code-12 rejection on the
  real CP graphics fault path, and host status/capability/CTL bit evidence.

Exit code 77 when the simulator is unavailable.

    python3 tests/run_two_stage_sim.py --sim build/obj_dir/aurora_sim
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

from aurora_asm import assembler  # noqa: E402
import run_gfxvm_sim as gfxvm  # noqa: E402

# Host-visible window (Host.scala).
TS_MMU_CAP = 0x1D80
TS_MMU_CTL = 0x1D84
TS_MMU_S2_SATP_LO = 0x1D88
TS_MMU_S2_SATP_HI = 0x1D8C
TS_MMU_FLUSH = 0x1D90
TS_MMU_FLUSH_ASID = 0x1D94
TS_MMU_STATUS = 0x1D98
TS_MMU_REQUESTS = 0x1D9C
TS_MMU_STAGE1_TLB_HITS = 0x1DA0
TS_MMU_STAGE1_TLB_MISSES = 0x1DA4
TS_MMU_STAGE2_TLB_HITS = 0x1DA8
TS_MMU_STAGE2_TLB_MISSES = 0x1DAC
TS_MMU_STAGE1_WALKS = 0x1DB0
TS_MMU_STAGE2_WALKS = 0x1DB4
TS_MMU_WALK_LINES = 0x1DB8
TS_MMU_TRANSLATIONS = 0x1DBC
TS_MMU_STAGE1_FAULTS = 0x1DC0
TS_MMU_STAGE2_FAULTS = 0x1DC4
TS_MMU_REJECTS = 0x1DC8
TS_MMU_LAST_FAULT_INFO = 0x1DCC
TS_MMU_LAST_FAULT_VA_LO = 0x1DD0
TS_MMU_LAST_FAULT_VA_HI = 0x1DD4
TS_MMU_LAST_FAULT_GPA_LO = 0x1DD8
TS_MMU_LAST_FAULT_GPA_HI = 0x1DDC
TS_MMU_LAST_FAULT_TAGS = 0x1DE0
TS_MMU_FAULT_CLEAR = 0x1DE4
TS_MMU_FLUSH_COUNT = 0x1DE8
TS_MMU_FLUSH_ASID_COUNT = 0x1DEC
TS_MMU_CAP_VALUE = 0x27193F

MMU_ENABLE = 0x01E0
MMU_SATP_LO = 0x01E4
MMU_SATP_HI = 0x01E8
MMU_FLUSH = 0x01EC
SH_MMU_VMID = 0x18E4

ROOT_S1, L1_S1, L0_S1 = 0x82000, 0x83000, 0x84000
ROOT_S2, L1_S2, L0_S2 = 0x85000, 0x86000, 0x87000
RAW_COLOR_NEW = 0x8A000
# Identity stage-2 tree for the CP->DrawEngine->raster/ROP translated DRAW
# phase (maps the graphics GPA pages 0x40000..0x49000 to themselves).
ROOT_S2_CP, L1_S2_CP, L0_S2_CP = 0x8B000, 0x8C000, 0x8D000
# Nested G4.4.3: stage-1 tables live physically at 0x90000.. but are GPA
# 0x60000.., mapped by a fresh stage-2 tree at 0x94000... The stage-2 tree
# also maps the raw job's GPAs 0x4000_0000+ to the same HPA pages as baseline.
N_S1_ROOT_GPA, N_S1_L1_GPA, N_S1_L0_GPA, N_S1_ALT_L0_GPA = (
    0x60000, 0x61000, 0x62000, 0x63000)
N_S1_ROOT_HPA, N_S1_L1_HPA, N_S1_L0_HPA, N_S1_ALT_L0_HPA = (
    0x90000, 0x91000, 0x92000, 0x93000)
N_S2_ROOT, N_S2_L1_LOW, N_S2_L0_LOW = 0x94000, 0x95000, 0x96000
N_S2_L1_HIGH, N_S2_L0_HIGH = 0x97000, 0x98000
N_ALT_GPA = 0x4000A000

RAW_MAP = [
    gfxvm.RAW_IN, gfxvm.RAW_IDX, gfxvm.RAW_TRI, gfxvm.RAW_TV,
    gfxvm.RAW_PRIMCOUNT, gfxvm.RAW_FRAG, gfxvm.RAW_COUNT,
    gfxvm.RAW_COLOR, gfxvm.RAW_DEPTH, gfxvm.RAW_STENCIL,
]

PTE_V = 0x001
PTE_R = 0x002
PTE_W = 0x004
PTE_X = 0x008
PTE_A = 0x040
PTE_D = 0x080
PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
PTE_RA = PTE_V | PTE_R | PTE_A
PTE_ID_1G = PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D


def put64(buf: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<Q", buf, addr, value & 0xFFFFFFFFFFFFFFFF)


def leaf(pa: int, flags: int) -> int:
    return ((pa >> 12) << 10) | flags


def add_stage_tables(image: str) -> None:
    with open(image, "rb") as f:
        buf = bytearray(f.read())
    if len(buf) < 0xA0000:
        buf.extend(b"\x00" * (0xA0000 - len(buf)))
    # Stage 1: low 1 GiB identity leaf (keeps the raw count word and other
    # low physical inputs addressable) plus VA_RAW_* -> GPA_RAW_*.
    put64(buf, ROOT_S1 + 8 * 0, PTE_ID_1G)
    put64(buf, ROOT_S1 + 8 * 1, leaf(L1_S1, PTE_V))
    put64(buf, L1_S1 + 8 * 0, leaf(L0_S1, PTE_V))
    for i in range(len(RAW_MAP)):
        put64(buf, L0_S1 + 8 * i,
              leaf(0x40000000 + i * 0x1000, PTE_RWAD))
    # Stage 2: low 1 GiB identity (for low physical count/inputs) plus
    # GPA_RAW_* -> raw physical pages.
    put64(buf, ROOT_S2 + 8 * 0, PTE_ID_1G)
    put64(buf, ROOT_S2 + 8 * 1, leaf(L1_S2, PTE_V))
    put64(buf, L1_S2 + 8 * 0, leaf(L0_S2, PTE_V))
    for i, hpa in enumerate(RAW_MAP):
        put64(buf, L0_S2 + 8 * i, leaf(hpa, PTE_RWAD))
    # Identity stage-2 tree for graphical buffers in PA_SETS[1]
    # (GPA 0x40000..0x49000 -> HPA 0x40000..0x49000).
    put64(buf, ROOT_S2_CP + 0, leaf(L1_S2_CP, PTE_V))
    put64(buf, L1_S2_CP + 0, leaf(L0_S2_CP, PTE_V))
    for i in range(10):
        gpa = 0x40000 + i * 0x1000
        put64(buf, L0_S2_CP + 8 * (0x40 + i), leaf(gpa, PTE_RWAD))
    # Nested stage-1 tables at translated HPAs, with stage-1 pointers/leaves
    # encoded as GPAs 0x60000+/0x4000_0000+. Stage-2 PTE leaves are R/A only
    # (D=0, W=0) so nested writes prove PTE reads do not inherit access type.
    put64(buf, N_S2_ROOT + 8 * 0, leaf(N_S2_L1_LOW, PTE_V))
    put64(buf, N_S2_ROOT + 8 * 1, leaf(N_S2_L1_HIGH, PTE_V))
    put64(buf, N_S2_L1_LOW + 8 * 0, leaf(N_S2_L0_LOW, PTE_V))
    put64(buf, N_S2_L1_HIGH + 8 * 0, leaf(N_S2_L0_HIGH, PTE_V))
    for i, hpa in enumerate((N_S1_ROOT_HPA, N_S1_L1_HPA,
                             N_S1_L0_HPA, N_S1_ALT_L0_HPA)):
        put64(buf, N_S2_L0_LOW + 8 * (0x60 + i), leaf(hpa, PTE_RA))
    put64(buf, N_S2_L0_LOW + 8 * 0x76, leaf(gfxvm.RAW_COUNT, PTE_RWAD))
    for i, hpa in enumerate(RAW_MAP):
        put64(buf, N_S2_L0_HIGH + 8 * i, leaf(hpa, PTE_RWAD))
    put64(buf, N_S2_L0_HIGH + 8 * 10, leaf(RAW_COLOR_NEW, PTE_RWAD))
    put64(buf, N_S1_ROOT_HPA + 8 * 0, PTE_ID_1G)
    put64(buf, N_S1_ROOT_HPA + 8 * 1, leaf(N_S1_L1_GPA, PTE_V))
    put64(buf, N_S1_L1_HPA + 8 * 0, leaf(N_S1_L0_GPA, PTE_V))
    for i in range(10):
        gpa = 0x40000000 + i * 0x1000
        put64(buf, N_S1_L0_HPA + 8 * i, leaf(gpa, PTE_RWAD))
        alt_gpa = N_ALT_GPA if i == 7 else gpa
        put64(buf, N_S1_ALT_L0_HPA + 8 * i, leaf(alt_gpa, PTE_RWAD))
    with open(image, "wb") as f:
        f.write(buf)


def make_satp(root: int, asid: int) -> int:
    return (8 << 60) | ((asid & 0x1FF) << 44) | ((root >> 12) & 0xFFFFFFFFFF)


def build_script(out_dir: str, paths: dict) -> gfxvm.Script:
    sc = gfxvm.Script()
    for ctx in range(4):
        sc.w(gfxvm.CP_CTX_SEL, ctx)
        sc.w(gfxvm.CP_CTX_ENABLE, 0)

    sc.read("cap", TS_MMU_CAP)
    sc.read("status_reset", TS_MMU_STATUS)
    sc.read("ctl_reset", TS_MMU_CTL)

    # Physical raw graphics baseline (translation disabled).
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
                gfxvm.RAW_B_STENCIL: 16}.get(addr, 128 if addr != gfxvm.RAW_B_COLOR and addr != gfxvm.RAW_B_DEPTH else 64)
        sc.dump(addr, size, name, paths)
    sc.read("faults_phys", TS_MMU_STAGE1_FAULTS)
    sc.read("trans_phys", TS_MMU_TRANSLATIONS)

    # Enable stage-1 + stage-2 translation on the legacy graphics path.
    sc.w(SH_MMU_VMID, 0x44)
    sc.w(MMU_SATP_LO, (ROOT_S1 >> 12) & 0xFFFFFFFF)
    sc.w(MMU_SATP_HI, make_satp(ROOT_S1, 5) >> 32)
    sc.w(TS_MMU_S2_SATP_LO, (ROOT_S2 >> 12) & 0xFFFFFFFF)
    sc.w(TS_MMU_S2_SATP_HI, make_satp(ROOT_S2, 2) >> 32)
    sc.w(TS_MMU_CTL, 1)
    sc.w(MMU_ENABLE, 1)
    sc.w(TS_MMU_FLUSH, 1)
    sc.w(TS_MMU_FLUSH_ASID, 5)
    sc.read("status_on", TS_MMU_STATUS)
    sc.read("ctl_on", TS_MMU_CTL)
    sc.read("s2_lo", TS_MMU_S2_SATP_LO)
    sc.read("s2_hi", TS_MMU_S2_SATP_HI)

    # Same raw A/O job with VA_RAW_* translated VA->GPA (stage 1) and
    # GPA->HPA (stage 2). The HPAs are the RAW_* physical pages, not the GPAs.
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
                gfxvm.RAW_STENCIL: 16}.get(addr, 128 if addr != gfxvm.RAW_COLOR and addr != gfxvm.RAW_DEPTH else 64)
        sc.dump(addr, size, name, paths)
    for name, addr in (
            ("req", TS_MMU_REQUESTS),
            ("s1hit", TS_MMU_STAGE1_TLB_HITS),
            ("s1miss", TS_MMU_STAGE1_TLB_MISSES),
            ("s2hit", TS_MMU_STAGE2_TLB_HITS),
            ("s2miss", TS_MMU_STAGE2_TLB_MISSES),
            ("s1walk", TS_MMU_STAGE1_WALKS),
            ("s2walk", TS_MMU_STAGE2_WALKS),
            ("lines", TS_MMU_WALK_LINES),
            ("trans", TS_MMU_TRANSLATIONS),
            ("s1fault", TS_MMU_STAGE1_FAULTS),
            ("s2fault", TS_MMU_STAGE2_FAULTS),
            ("rejects", TS_MMU_REJECTS),
            ("flushes", TS_MMU_FLUSH_COUNT),
            ("flush_asids", TS_MMU_FLUSH_ASID_COUNT)):
        sc.read(name, addr)

    # Stage-2 remap of the colour page: old page is reset to a sentinel,
    # update the stage-2 L0 leaf, flush, and rerun only the O job.
    for off in range(0, 64, 4):
        sc.s(gfxvm.RAW_COLOR + off, 0xDEADBEEF)
    new_leaf = leaf(RAW_COLOR_NEW, PTE_RWAD)
    sc.s(L0_S2 + 8 * 7, new_leaf & 0xFFFFFFFF)
    sc.s(L0_S2 + 8 * 7 + 4, (new_leaf >> 32) & 0xFFFFFFFF)
    for off in range(0, 64, 4):
        sc.s(RAW_COLOR_NEW + off, 0xDEADBEEF)
    sc.w(TS_MMU_FLUSH, 1)
    sc.read("flushes_after", TS_MMU_FLUSH_COUNT)
    sc.lines.append(gfxvm.raw_o_line(
        gfxvm.VA_RAW_FRAG, gfxvm.VA_RAW_COLOR, gfxvm.VA_RAW_DEPTH,
        gfxvm.RAW_COUNT, gfxvm.VA_RAW_STENCIL))
    sc.dump(gfxvm.RAW_COLOR, 64, "remap_old.bin", paths)
    sc.dump(RAW_COLOR_NEW, 64, "remap_new.bin", paths)
    sc.read("trans_after", TS_MMU_TRANSLATIONS)
    sc.read("s2miss_after", TS_MMU_STAGE2_TLB_MISSES)

    # --- CP -> DrawEngine -> rasterizer/ROP translated DRAW through both
    # stages (the graphics buffers are GPA pages 0x40000..0x49000; the stage-2
    # identity tree maps them back to the same HPAs).
    sc.w(TS_MMU_S2_SATP_LO, (ROOT_S2_CP >> 12) & 0xFFFFFFFF)
    sc.w(TS_MMU_S2_SATP_HI, make_satp(ROOT_S2_CP, 2) >> 32)
    sc.w(TS_MMU_FLUSH, 1)
    sc.read("cp_ts_trans_before", TS_MMU_TRANSLATIONS)
    sc.read("cp_ts_s2walk_before", TS_MMU_STAGE2_WALKS)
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
    sc.read("cp_draw_fault", gfxvm.CP_CTX_FAULT)
    sc.read("cp_draw_gfx_faults", gfxvm.GFX_VM_FAULTS)
    sc.read("cp_draw_ts_trans", TS_MMU_TRANSLATIONS)
    sc.read("cp_draw_ts_s2walk", TS_MMU_STAGE2_WALKS)
    sc.dump(gfxvm.PA_SETS[1] + gfxvm.OFF_COLOR, 64,
            "cp_ts_color.bin", paths)
    sc.w(gfxvm.CP_CTX_ENABLE, 0)

    # Stage-2 vertex leaf fault (GPA 0x42000 = PA_SETS[1]+OFF_VERT): the CP
    # latches fault 0x5c, the TS window records code 2 / stage 2 / VA / GPA /
    # tags, and the colour page stays at its sentinel.
    for off in range(0, 64, 4):
        sc.s(gfxvm.PA_SETS[1] + gfxvm.OFF_COLOR + off, 0xDEADBEEF)
    sc.s(L0_S2_CP + 8 * 0x42, 0)
    sc.s(L0_S2_CP + 8 * 0x42 + 4, 0)
    sc.w(TS_MMU_FLUSH, 1)
    sc.w(gfxvm.CP_CTX_SEL, 1)
    sc.w(gfxvm.GFX_VM_FAULT_CLEAR, 1)
    sc.w(TS_MMU_FAULT_CLEAR, 1)
    sc.read("cp_fault_s2_before", TS_MMU_STAGE2_FAULTS)
    c1.fence = 0x122
    c1.tail = 0x30
    gfxvm.config_ctx(sc, c1)
    sc.w(gfxvm.CP_CTX_ENABLE, 1)
    sc.w(gfxvm.CP_CTX_SEL, 1)
    sc.wait_eq(gfxvm.CP_CTX_FAULT, 0xFF, 0x5C, 4000000)
    sc.read("cp_fault_code", gfxvm.CP_CTX_FAULT)
    sc.read("cp_fault_gfx_info", gfxvm.GFX_VM_LAST_FAULT_CODE)
    sc.read("cp_fault_ts_info", TS_MMU_LAST_FAULT_INFO)
    sc.read("cp_fault_ts_va_lo", TS_MMU_LAST_FAULT_VA_LO)
    sc.read("cp_fault_ts_va_hi", TS_MMU_LAST_FAULT_VA_HI)
    sc.read("cp_fault_ts_gpa_lo", TS_MMU_LAST_FAULT_GPA_LO)
    sc.read("cp_fault_ts_gpa_hi", TS_MMU_LAST_FAULT_GPA_HI)
    sc.read("cp_fault_ts_tags", TS_MMU_LAST_FAULT_TAGS)
    sc.read("cp_fault_s2_after", TS_MMU_STAGE2_FAULTS)
    sc.dump(gfxvm.PA_SETS[1] + gfxvm.OFF_COLOR, 64,
            "cp_fault_color.bin", paths)
    sc.w(gfxvm.CP_CTX_ENABLE, 0)

    # Repair the stage-2 leaf, flush, clear the graphics sticky faults and
    # retry: the draw completes with the same colour page as the healthy run.
    good_leaf = leaf(0x42000, PTE_RWAD)
    sc.s(L0_S2_CP + 8 * 0x42, good_leaf & 0xFFFFFFFF)
    sc.s(L0_S2_CP + 8 * 0x42 + 4, (good_leaf >> 32) & 0xFFFFFFFF)
    sc.w(TS_MMU_FLUSH, 1)
    sc.w(gfxvm.CP_CTX_SEL, 1)
    sc.w(gfxvm.GFX_VM_FAULT_CLEAR, 1)
    sc.w(TS_MMU_FAULT_CLEAR, 1)
    c1.fence = 0x123
    c1.tail = 0x30
    gfxvm.config_ctx(sc, c1)
    sc.w(gfxvm.CP_CTX_ENABLE, 1)
    gfxvm.wait_ctx(sc, 1, 0x30, 0x123)
    sc.read("cp_rec_fault", gfxvm.CP_CTX_FAULT)
    sc.read("cp_rec_gfx_info", gfxvm.GFX_VM_LAST_FAULT_CODE)
    sc.dump(gfxvm.PA_SETS[1] + gfxvm.OFF_COLOR, 64,
            "cp_rec_color.bin", paths)
    sc.w(gfxvm.CP_CTX_ENABLE, 0)

    # --- G4.4.3 nested stage-1 PTE GPA->HPA raw graphics differential.
    # Stage-1 tables are addressed by GPA 0x60000.. and stage 2 remaps them
    # to HPA 0x90000..; the raw A/O outputs must still match the physical
    # baseline byte-for-byte.
    sc.w(SH_MMU_VMID, 0x44)
    sc.w(MMU_SATP_LO, (N_S1_ROOT_GPA >> 12) & 0xFFFFFFFF)
    sc.w(MMU_SATP_HI, make_satp(N_S1_ROOT_GPA, 0x31) >> 32)
    sc.w(TS_MMU_S2_SATP_LO, (N_S2_ROOT >> 12) & 0xFFFFFFFF)
    sc.w(TS_MMU_S2_SATP_HI, make_satp(N_S2_ROOT, 2) >> 32)
    sc.w(TS_MMU_CTL, 3)
    sc.w(MMU_ENABLE, 1)
    sc.w(TS_MMU_FLUSH, 1)
    sc.read("status_nested_on", TS_MMU_STATUS)
    sc.read("ctl_nested_on", TS_MMU_CTL)
    sc.read("n_s1walk_be", TS_MMU_STAGE1_WALKS)
    sc.read("n_s2walk_be", TS_MMU_STAGE2_WALKS)
    sc.read("n_lines_be", TS_MMU_WALK_LINES)
    sc.read("n_trans_be", TS_MMU_TRANSLATIONS)
    sc.read("n_s1fault_be", TS_MMU_STAGE1_FAULTS)
    sc.read("n_s2fault_be", TS_MMU_STAGE2_FAULTS)
    sc.read("n_reject_be", TS_MMU_REJECTS)
    sc.lines.append(gfxvm.raw_a_line(
        gfxvm.VA_RAW_IN, gfxvm.VA_RAW_TRI, gfxvm.VA_RAW_PRIMCOUNT,
        gfxvm.VA_RAW_TV, gfxvm.VA_RAW_FRAG, gfxvm.VA_RAW_COUNT,
        gfxvm.VA_RAW_IDX))
    sc.lines.append(gfxvm.raw_o_line(
        gfxvm.VA_RAW_FRAG, gfxvm.VA_RAW_COLOR, gfxvm.VA_RAW_DEPTH,
        gfxvm.RAW_COUNT, gfxvm.VA_RAW_STENCIL))
    sc.read("n_s1walk", TS_MMU_STAGE1_WALKS)
    sc.read("n_s2walk", TS_MMU_STAGE2_WALKS)
    sc.read("n_lines", TS_MMU_WALK_LINES)
    sc.read("n_trans", TS_MMU_TRANSLATIONS)
    sc.read("n_s1fault", TS_MMU_STAGE1_FAULTS)
    sc.read("n_s2fault", TS_MMU_STAGE2_FAULTS)
    sc.read("n_reject", TS_MMU_REJECTS)
    for addr, name in (
            (gfxvm.RAW_TRI, "n_tri.bin"),
            (gfxvm.RAW_TV, "n_tv.bin"),
            (gfxvm.RAW_PRIMCOUNT, "n_primcount.bin"),
            (gfxvm.RAW_FRAG, "n_frag.bin"),
            (gfxvm.RAW_COUNT, "n_count.bin"),
            (gfxvm.RAW_COLOR, "n_color.bin"),
            (gfxvm.RAW_DEPTH, "n_depth.bin"),
            (gfxvm.RAW_STENCIL, "n_stencil.bin")):
        size = {gfxvm.RAW_PRIMCOUNT: 4, gfxvm.RAW_COUNT: 4,
                gfxvm.RAW_STENCIL: 16}.get(addr, 128 if addr not in (
                    gfxvm.RAW_COLOR, gfxvm.RAW_DEPTH) else 64)
        sc.dump(addr, size, name, paths)
    # Remap the stage-1 L0 table GPA to the alternate HPA page (which maps
    # VA_RAW_COLOR -> GPA 0x4000A000 -> RAW_COLOR_NEW) and full flush.
    for off in range(0, 64, 4):
        sc.s(gfxvm.RAW_COLOR + off, 0xDEADBEEF)
        sc.s(RAW_COLOR_NEW + off, 0xDEADBEEF)
    alt_leaf = leaf(N_S1_ALT_L0_HPA, PTE_RA)
    sc.s(N_S2_L0_LOW + 8 * 0x62, alt_leaf & 0xFFFFFFFF)
    sc.s(N_S2_L0_LOW + 8 * 0x62 + 4, (alt_leaf >> 32) & 0xFFFFFFFF)
    sc.w(TS_MMU_FLUSH, 1)
    sc.read("n_remap_trans_be", TS_MMU_TRANSLATIONS)
    sc.read("n_remap_s2walk_be", TS_MMU_STAGE2_WALKS)
    sc.read("n_remap_s2miss_be", TS_MMU_STAGE2_TLB_MISSES)
    sc.lines.append(gfxvm.raw_o_line(
        gfxvm.VA_RAW_FRAG, gfxvm.VA_RAW_COLOR, gfxvm.VA_RAW_DEPTH,
        gfxvm.RAW_COUNT, gfxvm.VA_RAW_STENCIL))
    sc.dump(gfxvm.RAW_COLOR, 64, "n_remap_old.bin", paths)
    sc.dump(RAW_COLOR_NEW, 64, "n_remap_new.bin", paths)
    sc.read("n_remap_trans", TS_MMU_TRANSLATIONS)
    sc.read("n_remap_s2walk", TS_MMU_STAGE2_WALKS)
    sc.read("n_remap_s2miss", TS_MMU_STAGE2_TLB_MISSES)
    sc.read("n_remap_reject", TS_MMU_REJECTS)

    # Negative nested configuration matrix: nested bit without stage 2 is
    # rejected loudly (code 12, stage 2, no memory request) and surfaced
    # through the CP graphics fault path.
    sc.w(TS_MMU_S2_SATP_LO, (N_S2_ROOT >> 12) & 0xFFFFFFFF)
    sc.w(TS_MMU_S2_SATP_HI, make_satp(N_S2_ROOT, 2) >> 32)
    sc.w(TS_MMU_CTL, 2)
    sc.read("status_nested_nos2", TS_MMU_STATUS)
    sc.w(gfxvm.CP_CTX_SEL, 1)
    sc.w(gfxvm.GFX_VM_FAULT_CLEAR, 1)
    sc.w(TS_MMU_FAULT_CLEAR, 1)
    sc.read("n_neg_reject_be", TS_MMU_REJECTS)
    c1.fence = 0x124
    c1.tail = 0x30
    gfxvm.config_ctx(sc, c1)
    sc.w(gfxvm.CP_CTX_ENABLE, 1)
    sc.wait_eq(gfxvm.CP_CTX_FAULT, 0xFF, 0x5C, 4000000)
    sc.read("n_neg_cp_fault", gfxvm.CP_CTX_FAULT)
    sc.read("n_neg_ts_info", TS_MMU_LAST_FAULT_INFO)
    sc.read("n_neg_reject", TS_MMU_REJECTS)
    sc.read("n_neg_s2fault", TS_MMU_STAGE2_FAULTS)
    sc.w(gfxvm.CP_CTX_ENABLE, 0)
    sc.w(gfxvm.CP_CTX_SEL, 1)
    sc.w(gfxvm.CP_CTX_CLEAR_FAULT, 1)
    sc.w(gfxvm.GFX_VM_FAULT_CLEAR, 1)
    sc.w(TS_MMU_FAULT_CLEAR, 1)
    sc.w(TS_MMU_CTL, 3)
    sc.w(MMU_SATP_LO, (ROOT_S1 >> 12) & 0xFFFFFFFF)
    sc.w(MMU_SATP_HI, make_satp(ROOT_S1, 5) >> 32)
    sc.w(TS_MMU_S2_SATP_LO, (ROOT_S2 >> 12) & 0xFFFFFFFF)
    sc.w(TS_MMU_S2_SATP_HI, make_satp(ROOT_S2, 2) >> 32)
    sc.w(TS_MMU_FLUSH, 1)

    # Invalid stage-2 configuration is visible in status (config-ok low).
    bad_hi = (9 << 28) | ((make_satp(ROOT_S2, 2) >> 32) & 0x0FFFFFFF)
    sc.w(TS_MMU_S2_SATP_HI, bad_hi)
    sc.read("status_bad", TS_MMU_STATUS)
    sc.w(TS_MMU_S2_SATP_HI, make_satp(ROOT_S2, 2) >> 32)
    sc.read("status_restored", TS_MMU_STATUS)
    sc.w(TS_MMU_CTL, 0)
    sc.w(MMU_ENABLE, 0)
    sc.lines.append("E")
    return sc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build", "obj_dir", "aurora_sim")))
    ap.add_argument("--max-cycles", type=int, default=6000000)
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        print(f"SKIP: simulator not available at {args.sim}")
        return 77
    out_dir = os.path.join(ROOT, "build", "two_stage_sim")
    os.makedirs(out_dir, exist_ok=True)
    image = os.path.join(out_dir, "two_stage.img")
    gfxvm.build_image(image)
    add_stage_tables(image)
    paths: dict = {"out_dir": out_dir}
    sc = build_script(out_dir, paths)
    script_path = os.path.join(out_dir, "two_stage.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    cmd = [args.sim, "--image", image, "--script", script_path,
           "--max-cycles", str(args.max_cycles), "--quiet"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")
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

    need(regs["cap"] == TS_MMU_CAP_VALUE,
         f"capability {regs['cap']:#x}")
    need(regs["status_reset"] & 0xF == 0x8,
         f"status reset {regs['status_reset']:#x}")
    need(regs["ctl_reset"] == 0, f"ctl reset {regs['ctl_reset']:#x}")
    need(regs["faults_phys"] == 0 and regs["trans_phys"] == 0,
         "physical baseline counted two-stage translations")
    need(regs["ctl_on"] == 1, "ctl enable readback")
    need(regs["status_on"] & 0xF == 0xB,
         f"status on {regs['status_on']:#x}")
    need(regs["s2_lo"] == ((ROOT_S2 >> 12) & 0xFFFFFFFF) and
         regs["s2_hi"] == (make_satp(ROOT_S2, 2) >> 32),
         "stage-2 satp readback")

    need(regs["req"] > 0 and regs["trans"] > 0,
         f"request/translation counters {regs}")
    need(regs["s1hit"] > 0 and regs["s1miss"] > 0 and regs["s1walk"] > 0 and
         regs["s2hit"] > 0 and regs["s2miss"] > 0 and regs["s2walk"] > 0 and
         regs["lines"] > 0,
         f"two-stage hierarchy counters {regs}")
    need(regs["s1fault"] == 0 and regs["s2fault"] == 0 and
         regs["rejects"] == 0,
         "successful translated job raised faults/rejects")
    need(regs["flushes"] >= 1 and regs["flush_asids"] >= 1,
         f"flush counters {regs['flushes']}/{regs['flush_asids']}")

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
    need(any(b == 0x5A for b in readf("tr_stencil.bin")),
         "two-stage raw stencil writes did not reach stage-2 HPA page")

    need(regs["flushes_after"] > regs["flushes"],
         "explicit flush count did not advance")
    need(readf("remap_old.bin") == struct.pack("<I", 0xDEADBEEF) * 16,
         "old colour HPA changed after stage-2 remap+flush")
    need(readf("remap_new.bin") == readf("base_color.bin"),
         "stage-2 remapped colour HPA does not match baseline colour")
    need(regs["trans_after"] > regs["trans"] and
         regs["s2miss_after"] > regs["s2miss"],
         "stage-2 remap did not translate/walk again")
    # CP translated DRAW through both stages and stage-2 fault/recovery.
    need(regs["cp_draw_fault"] == 0 and regs["cp_draw_gfx_faults"] == 0,
         f"CP two-stage DRAW faulted {regs['cp_draw_fault']:#x}")
    need(regs["cp_draw_ts_trans"] > regs["cp_ts_trans_before"] and
         regs["cp_draw_ts_s2walk"] > regs["cp_ts_s2walk_before"],
         "CP two-stage DRAW did not use stage-2 translation")
    sentinel = struct.pack("<I", 0xDEADBEEF) * 16
    cp_ts_color = readf("cp_ts_color.bin")
    need(cp_ts_color != sentinel and
         any(b != 0xEF for b in cp_ts_color),
         "CP two-stage DRAW wrote no colour")
    need(regs["cp_fault_code"] == 0x5C,
         f"stage-2 leaf fault CP code {regs['cp_fault_code']:#x}")
    need(regs["cp_fault_gfx_info"] & 0x1FF == 0x102,
         f"stage-2 gfx fault info {regs['cp_fault_gfx_info']:#x}")
    cfinfo = regs["cp_fault_ts_info"]
    need((cfinfo & 0xFF) == 2 and ((cfinfo >> 8) & 1) == 1 and
         ((cfinfo >> 11) & 3) == 2,
         f"TS fault info {cfinfo:#x}")
    need(regs["cp_fault_ts_va_lo"] == gfxvm.VA_VERT and
         regs["cp_fault_ts_va_hi"] == 0,
         f"TS fault VA {regs['cp_fault_ts_va_lo']:#x}")
    need(regs["cp_fault_ts_gpa_lo"] == 0x42000 and
         regs["cp_fault_ts_gpa_hi"] == 0,
         f"TS fault GPA {regs['cp_fault_ts_gpa_lo']:#x}")
    cftags = regs["cp_fault_ts_tags"]
    need((cftags & 0x1FF) == 3 and ((cftags >> 9) & 0xFF) == 0x11 and
         ((cftags >> 17) & 0x1F) == 1 and ((cftags >> 22) & 3) == 0 and
         ((cftags >> 24) & 3) == 2,
         f"TS fault tags {cftags:#x}")
    need(regs["cp_fault_s2_after"] == regs["cp_fault_s2_before"] + 1,
         "stage-2 fault counter did not increment")
    need(readf("cp_fault_color.bin") == sentinel,
         "stage-2 fault mutated colour page")
    need(regs["cp_rec_fault"] == 0 and
         (regs["cp_rec_gfx_info"] & 0x100) == 0,
         f"two-stage recovery fault {regs['cp_rec_fault']:#x}")
    need(readf("cp_rec_color.bin") == cp_ts_color,
         "recovered CP two-stage colour differs from healthy run")
    need(regs["status_bad"] & 0xF == 0x9,
         f"invalid stage-2 config status {regs['status_bad']:#x}")
    need(regs["status_restored"] & 0xF == 0xB,
         f"restored stage-2 config status {regs['status_restored']:#x}")

    # G4.4.3 nested checks.
    need(regs["cap"] & 0x20 != 0, f"nested capability bit missing {regs['cap']:#x}")
    need(regs["status_nested_on"] & 0x1F == 0x1B,
         f"nested status on {regs['status_nested_on']:#x}")
    need(regs["ctl_nested_on"] == 3,
         f"nested ctl readback {regs['ctl_nested_on']:#x}")
    need(regs["n_s1walk"] > regs["n_s1walk_be"] and
         regs["n_s2walk"] > regs["n_s2walk_be"] and
         regs["n_lines"] > regs["n_lines_be"] and
         regs["n_trans"] > regs["n_trans_be"],
         "nested counters did not advance")
    need(regs["n_s1fault"] == regs["n_s1fault_be"] and
         regs["n_s2fault"] == regs["n_s2fault_be"] and
         regs["n_reject"] == regs["n_reject_be"],
         "nested healthy raw job faulted/rejected")
    for b, n in (
            ("base_tri.bin", "n_tri.bin"),
            ("base_tv.bin", "n_tv.bin"),
            ("base_primcount.bin", "n_primcount.bin"),
            ("base_frag.bin", "n_frag.bin"),
            ("base_count.bin", "n_count.bin"),
            ("base_color.bin", "n_color.bin"),
            ("base_depth.bin", "n_depth.bin"),
            ("base_stencil.bin", "n_stencil.bin")):
        need(readf(b) == readf(n),
             f"nested raw {n} differs from physical baseline {b}")
    need(regs["n_remap_trans"] > regs["n_remap_trans_be"] and
         regs["n_remap_s2walk"] > regs["n_remap_s2walk_be"] and
         regs["n_remap_s2miss"] > regs["n_remap_s2miss_be"] and
         regs["n_remap_reject"] == regs["n_reject"],
         "nested PTE-page remap did not rewalk/translate")
    need(readf("n_remap_old.bin") ==
         struct.pack("<I", 0xDEADBEEF) * 16,
         "nested remap disturbed old colour page")
    need(readf("n_remap_new.bin") == readf("base_color.bin"),
         "nested remapped PTE table did not deliver baseline colour")
    need(regs["status_nested_nos2"] & 0x1F == 0x0A,
         f"nested-without-stage2 status {regs['status_nested_nos2']:#x}")
    need(regs["n_neg_cp_fault"] == 0x5C,
         f"nested negative CP fault {regs['n_neg_cp_fault']:#x}")
    ninfo = regs["n_neg_ts_info"]
    need((ninfo & 0xFF) == 12 and ((ninfo >> 8) & 1) == 1 and
         ((ninfo >> 11) & 3) == 2,
         f"nested negative TS fault info {ninfo:#x}")
    need(regs["n_neg_reject"] == regs["n_neg_reject_be"] + 1 and
         regs["n_neg_s2fault"] == regs["n_s2fault"],
         "nested negative config rejection counter mismatch")

    print("PASS two_stage_rtl: capability/reset, physical baseline, "
          "VA->GPA->HPA graphics translation, stage-2 remap+flush, "
          "stage-2 counters/status")
    print(f"  req={regs['req']} s1hit={regs['s1hit']} s1miss={regs['s1miss']} "
          f"s1walk={regs['s1walk']} s2hit={regs['s2hit']} "
          f"s2miss={regs['s2miss']} s2walk={regs['s2walk']} "
          f"lines={regs['lines']} trans={regs['trans']} "
          f"flushes={regs['flushes']} flushAsids={regs['flush_asids']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
