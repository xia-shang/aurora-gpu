#!/usr/bin/env python3
"""Full-RTL window/integration check for the G4.4.4d Vaiommu profile.

On a default simulator (no Vaiommu elaborated) verifies the free window
``0x2a80..0x2ab0`` reads zero and ignores writes. On an opt-in
``AURORA_VAIOMMU=1`` simulator verifies CAP/STATUS, a real Sv48 four-level
translation through the top memory arbiter, hardware A/D update persistence
in the backing image, and a bounded scanout rejection. Exit 77 when the
simulator is absent.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import run_gfxvm_sim as gfx  # noqa: E402

VAIOMMU_BASE = 0x2A80
VAIOMMU_CAP = 0x2A80
VAIOMMU_CTL = 0x2A84
VAIOMMU_CMD = 0x2A88
VAIOMMU_DESC = 0x2A8C
VAIOMMU_VA_LO = 0x2A90
VAIOMMU_VA_HI = 0x2A94
VAIOMMU_SATP1_LO = 0x2A98
VAIOMMU_SATP1_HI = 0x2A9C
VAIOMMU_CFG = 0x2AA8
VAIOMMU_RANGE = 0x2AAC
VAIOMMU_STATUS = 0x2AB0
VAIOMMU_RESULT_LO = 0x2AB4
VAIOMMU_GPA_LO = 0x2AB8
VAIOMMU_DIAG = 0x2ABC
VAIOMMU_END = 0x2AC0
CAP_VALUE = 0x014040FF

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

SH_MMU_FLUSH_ALL = 0x18D8
SH_MMU_FAULT_CP = 0x18C8
L2_CTL = 0x1300
L2_STATUS = 0x1304
REG_RE = gfx.REG_RE
MEM_RE = re.compile(r"mem\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


def run(sim: str, image: str, script_path: str, max_cycles: int = 300000):
    cmd = [sim, "--image", image, "--script", script_path,
           "--max-cycles", str(max_cycles), "--quiet"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")
    return out


def build_image(path: str) -> None:
    img = bytearray(0x80000)
    # Sv48 four-level tree for the Vaiommu service: VA =
    # (1<<39)|(2<<30)|(3<<21)|(4<<12)|0x234 -> PA 0x20000 + 0x234. PTE starts
    # with A/D clear for hardware A/D proof.
    l3, l2, l1, l0 = 0x10000, 0x11000, 0x12000, 0x13000
    def pte(pa, flags):
        return ((pa >> 12) << 10) | flags
    struct.pack_into("<Q", img, l3 + 8 * 1, pte(l2, 0x001))
    struct.pack_into("<Q", img, l2 + 8 * 2, pte(l1, 0x001))
    struct.pack_into("<Q", img, l1 + 8 * 3, pte(l0, 0x001))
    struct.pack_into("<Q", img, l0 + 8 * 4,
                     pte(0x20000, 0x001 | 0x002 | 0x004 | 0x008))
    # Shared GPU MMU Sv48 tree for the PRG translation residual: low-half VA
    # (VPN3=0) with A/D clear on the translated write leaf.
    sr3, sr2, sr1, sr0 = 0x40000, 0x41000, 0x42000, 0x43000
    struct.pack_into("<Q", img, sr3 + 0, pte(sr2, 0x001))
    struct.pack_into("<Q", img, sr2 + 8 * 2, pte(sr1, 0x001))
    struct.pack_into("<Q", img, sr1 + 8 * 3, pte(sr0, 0x001))
    struct.pack_into("<Q", img, sr0 + 8 * 4,
                     pte(0x60000, 0x001 | 0x002 | 0x004 | 0x008 | 0x010))
    # l0 index 5 deliberately invalid (translation-fault PRG).
    with open(path, "wb") as f:
        f.write(img)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build", "obj_dir", "aurora_sim")))
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        print(f"SKIP: simulator not available at {args.sim}")
        return 77
    out_dir = os.path.join(ROOT, "build", "vaiommu_sim")
    os.makedirs(out_dir, exist_ok=True)
    image = os.path.join(out_dir, "vaiommu.img")
    build_image(image)

    # Probe CAP first so the same row works on default and opt-in builds.
    probe = gfx.Script()
    probe.read("cap", VAIOMMU_CAP)
    probe_path = os.path.join(out_dir, "probe.script")
    with open(probe_path, "w") as f:
        f.write(probe.text() + "E\n")
    out = run(args.sim, image, probe_path, 10000)
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != 1:
        sys.stderr.write(out)
        raise SystemExit("FAIL probe read count")
    cap = vals[0]
    if cap == 0:
        sc = gfx.Script()
        sc.read("cap", VAIOMMU_CAP)
        for w in range(16):
            sc.w(VAIOMMU_BASE + 4 * w, 0xFFFFFFFF)
        sc.read("cap_after", VAIOMMU_CAP)
        sc.read("status", VAIOMMU_STATUS)
        sc.read("result", VAIOMMU_RESULT_LO)
        sc.read("diag", VAIOMMU_DIAG)
        sp = os.path.join(out_dir, "default_window.script")
        with open(sp, "w") as f:
            f.write(sc.text() + "E\n")
        out = run(args.sim, image, sp, 20000)
        vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
        if vals != [0, 0, 0, 0, 0]:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL default VAIOMMU window not zero: {vals}")
        print("PASS vaiommu_rtl: feature absent in this build; disabled "
              "window reads zero/ignores writes (5 checks)")
        return 0
    if cap != CAP_VALUE:
        raise SystemExit(f"FAIL unexpected VAIOMMU_CAP {cap:#x}")

    sc = gfx.Script()
    va = (1 << 39) | (2 << 30) | (3 << 21) | (4 << 12) | 0x234
    satp1 = (9 << 60) | (0x10000 >> 12)
    sc.read("cap", VAIOMMU_CAP)
    sc.w(VAIOMMU_CTL, 1 | (1 << 3))  # enable + hardware A/D
    desc = (0 | (1 << 3) | (1 << 15) | (2 << 24))  # CP write engine, access=write, asid=1, vmid=2
    sc.w(VAIOMMU_DESC, desc)
    sc.w(VAIOMMU_VA_LO, va & 0xFFFFFFFF)
    sc.w(VAIOMMU_VA_HI, (va >> 32) & 0xFFFFFFFF)
    sc.w(VAIOMMU_SATP1_LO, satp1 & 0xFFFFFFFF)
    sc.w(VAIOMMU_SATP1_HI, (satp1 >> 32) & 0xFFFFFFFF)
    sc.w(VAIOMMU_CMD, 1)
    sc.wait_eq(VAIOMMU_STATUS, 0x30, 0x10, 200000)  # done=1 fault=0
    sc.read("status", VAIOMMU_STATUS)
    sc.read("result", VAIOMMU_RESULT_LO)
    sc.read("gpa", VAIOMMU_GPA_LO)
    sc.read("diag", VAIOMMU_DIAG)
    paths = {"out_dir": out_dir}
    # bounded scanout format rejection
    sc.w(VAIOMMU_CFG, 4)
    sc.w(VAIOMMU_RANGE, 1)
    sc.w(VAIOMMU_CMD, 2)
    sc.wait_eq(VAIOMMU_STATUS, 0x30, 0x20, 200000)  # fault=1
    sc.read("status_fault", VAIOMMU_STATUS)
    sc.w(VAIOMMU_CMD, 0x100)  # clear fault
    sc.w(VAIOMMU_CMD, 0x40)   # fence
    sc.read("status_fence", VAIOMMU_STATUS)

    # --- Batch-15 residual: PRG page-request translation through SharedMmu
    va_prg = (2 << 30) | (3 << 21) | (4 << 12)  # PRG base must be 4 KiB aligned
    satp_s = (9 << 60) | (0x40000 >> 12)
    sc.w(VAIOMMU_SATP1_LO, satp_s & 0xFFFFFFFF)
    sc.w(VAIOMMU_SATP1_HI, (satp_s >> 32) & 0xFFFFFFFF)
    sc.w(VAIOMMU_CTL, 1 | (1 << 3))  # enable + hw A/D, stage2/nested off
    # ATSPRI: enable + translate + engine CU=1; PRG write with R/W/U.
    sc.w(ATSPRI_CTL, 1 | (1 << 7) | (1 << 4))
    prg_desc = ((1 << 2) | (0b1011 << 5) | (3 << 13) | (4 << 22) | (1 << 30))
    sc.w(ATSPRI_DESC, prg_desc)
    sc.w(ATSPRI_VA_LO, va_prg & 0xFFFFFFFF)
    sc.w(ATSPRI_VA_HI, (va_prg >> 32) & 0xFFFFFFFF)
    sc.w(ATSPRI_RANGE_TIMEOUT, 1 | (32 << 8) | (1 << 24))
    sc.w(ATSPRI_DOORBELL, 1)
    sc.wait_ge(ATSPRI_COMPLETED, 0xFF, 1, 200000)
    sc.read("prg_completed", ATSPRI_COMPLETED)       # 7
    sc.read("prg_last_comp", ATSPRI_LAST_COMPLETION) # 8
    sc.read("prg_counters", ATSPRI_COUNTERS)         # 9
    sc.read("prg_fault", ATSPRI_LAST_FAULT)          # 10
    sc.wait_eq(ATSPRI_STATUS, 0x4, 0x4, 200000)
    sc.read("prg_status_idle", ATSPRI_STATUS)        # 11
    sc.w(L2_CTL, 0x3)  # keep L2 enabled + flush pulse to backing memory
    sc.wait_eq(L2_STATUS, 0x4, 0x4, 200000)
    sc.lines.append("RM 0x43020")                    # leaf PTE backing word

    # Translation fault page (l0 idx 5 invalid) -> response code 1, fault 13.
    va_bad = va_prg + 0x1000
    sc.w(ATSPRI_VA_LO, va_bad & 0xFFFFFFFF)
    sc.w(ATSPRI_VA_HI, (va_bad >> 32) & 0xFFFFFFFF)
    sc.w(ATSPRI_RANGE_TIMEOUT, 1 | (32 << 8) | (1 << 24))
    sc.w(ATSPRI_DOORBELL, 1)
    sc.wait_ge(ATSPRI_COMPLETED, 0xFF, 2, 200000)
    sc.read("prg2_completed", ATSPRI_COMPLETED)      # 12
    sc.read("prg2_last_comp", ATSPRI_LAST_COMPLETION) # 13
    sc.read("prg2_last_fault", ATSPRI_LAST_FAULT)    # 14
    sc.read("prg2_counters", ATSPRI_COUNTERS)        # 15
    sc.wait_eq(ATSPRI_STATUS, 0x4, 0x4, 200000)
    sc.read("prg2_status_idle", ATSPRI_STATUS)       # 16

    # Unsupported translation engine 7 rejects at the doorbell without retire.
    sc.w(ATSPRI_CTL, 1 | (1 << 7) | (7 << 4))
    sc.w(ATSPRI_DOORBELL, 1)
    sc.read("prg_bad_engine_fault", ATSPRI_LAST_FAULT)  # 17
    sc.read("prg_bad_engine_completed", ATSPRI_COMPLETED)  # 18
    sp = os.path.join(out_dir, "functional.script")
    with open(sp, "w") as f:
        f.write(sc.text() + "E\n")
    out = run(args.sim, image, sp, 400000)
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    mems = [int(v, 16) for _a, v in MEM_RE.findall(out)]
    if len(vals) != 19:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL expected 19 reads got {len(vals)}")
    def need(c, m):
        if not c:
            raise SystemExit("FAIL " + m)
    need(vals[0] == CAP_VALUE, f"CAP {vals[0]:#x}")
    need((vals[1] & 0x30) == 0x10, f"status {vals[1]:#x}")
    need(vals[2] == 0x20234, f"result {vals[2]:#x}")
    need(vals[3] == 0x20234, f"gpa {vals[3]:#x}")
    need((vals[4] >> 20) & 0x3F == 1, f"diag ad count {vals[4]:#x}")
    need(((vals[5] >> 24) & 0xFF) == 15, f"scanout fault {vals[5]:#x}")
    need((vals[6] & 0x30) == 0x10, f"fence status {vals[6]:#x}")
    # PRG translation success: completed=1, response=0, clean PRG count=1,
    # no fault, idle status, PTE A|D persisted in backing memory.
    need(vals[7] == 1, f"prg completed {vals[7]:#x}")
    need(((vals[8] >> 12) & 3) == 0 and ((vals[8] >> 15) & 1) == 0,
         f"prg last completion {vals[8]:#x}")
    need((vals[9] & 0xFF) == 1, f"prg counters {vals[9]:#x}")
    need(vals[10] == 0, f"prg last fault {vals[10]:#x}")
    need((vals[11] & 0x4) != 0, f"prg idle status {vals[11]:#x}")
    need(bool(mems) and (mems[0] & 0xC0) == 0xC0,
         f"PRG PTE A|D memory {mems[:1]}")
    # Translation fault: response code 1, faulted, last fault code 13,
    # clean PRG counter does not increment.
    need(vals[12] == 2, f"prg2 completed {vals[12]:#x}")
    need(((vals[13] >> 12) & 3) == 1 and ((vals[13] >> 15) & 1) == 1,
         f"prg2 last completion {vals[13]:#x}")
    need((vals[14] & 0xFF) == 13, f"prg2 last fault {vals[14]:#x}")
    need((vals[15] & 0xFF) == 1, f"prg2 counters {vals[15]:#x}")
    need((vals[16] & 0x4) != 0, f"prg2 idle status {vals[16]:#x}")
    # Invalid translate engine 7 rejects at doorbell with code 1, no retire.
    need((vals[17] & 0xFF) == 1, f"bad engine fault {vals[17]:#x}")
    need(vals[18] == 2, f"bad engine completed {vals[18]:#x}")
    print("PASS vaiommu_opt_rtl: CAP/Sv48/A-D/scanout/fence + PRG "
          "translation success/fault/engine-reject full-RTL checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
