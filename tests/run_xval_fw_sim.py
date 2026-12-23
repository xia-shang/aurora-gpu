#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Batch 14 X4 full-RTL firmware/NVM/update/queue/runtime fault matrix.

Boots the real GPU firmware on default ``aurora_sim`` and combines:

* A2d completion-queue invalid-address/size fault evidence (queue fault);
* a valid 0x75 update PREPARE/PAYLOAD/VERIFY/COMMIT/ACTIVATE with exact
  persistent slot/floor register snapshots against the independent
  ``run_fwpwr_sim.UpdateModel``, then explicit BOOT_ROLLBACK (0x62) to slot A
  with floor 0x75 and exact rollback status/counters;
* a real firmware packet DISPATCH job writing exact compute output and
  completion records after a valid kernel-ring CQ configuration;
* a committed 0x76 update staged before a cold ``FW`` reload while an A2d
  queue descriptor is RUNNING: boot completes activation (UPD_RECOVERED) and
  the in-flight queue is restored as FAULT with code 0x60 / restore evidence;
* a runtime tampered 0x77 update rejected at COMMIT with BAD_HASH and
  candidate invalidation, downgrade rejection by the persisted floor, and a
  final recovery PING;
* exact mailbox reply/status log and persistent A2C/G74 register snapshots.

Exit code 77 when simulator or firmware is unavailable.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "tests"))

import run_a2d_qpersist_sim as a2d  # noqa: E402
import run_fwpwr_sim as fwpwr  # noqa: E402

MB_RE = re.compile(
    r"mcu op=0x([0-9a-fA-F]+) arg=0x([0-9a-fA-F]+) "
    r"reply=0x([0-9a-fA-F]+) status=0x([0-9a-fA-F]+)")
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLE_RE = re.compile(r"cycles=(\d+)")


class RollbackUpdateModel(fwpwr.UpdateModel):
    """UpdateModel plus the firmware's explicit BOOT_ROLLBACK (0x62) path."""

    def boot_rollback(self):
        active = self.active_slot()
        other = active ^ 1
        of = self.slots[other].flags
        av = self.slots[active].ver
        if not (of & fwpwr.F_VALID) or not (of & fwpwr.F_BOOT_OK):
            self.boot_fault(7, other, 2, av)
            v = fwpwr.boot_info_pack(av, 7, self.slots[active].length)
            self.boot_info = v
            return v, 1
        self.slots[active].flags &= ~(fwpwr.F_ACTIVE | fwpwr.F_BOOT_OK)
        self.slots[other].flags = (
            of | fwpwr.F_ACTIVE | fwpwr.F_BOOT_OK | fwpwr.F_VALID
        ) & ~fwpwr.F_PENDING
        self.rollback_count = (self.rollback_count + 1) & 0xFFFFFFFF
        self.boot_fault(6, other, 2, self.slots[other].ver)
        v = fwpwr.boot_info_pack(self.slots[other].ver, 6,
                                 self.slots[other].length)
        self.boot_info = v
        return v, 0


class ClosureDriver(fwpwr.Driver):
    def __init__(self):
        super().__init__()
        self.model = RollbackUpdateModel()
        self.checks: list[tuple[str, int, int, int]] = []

    def rollback(self):
        self.lines.append("MB 0x62 0x0 20000000")
        reply, status = self.model.boot_rollback()
        self.model.service.complete_service(0x62, 0, reply, status, None)
        self.model.sec_domain = self.model.pack_domain()
        self.model.service.sec_domain = self.model.sec_domain
        self.expected_mb.append((0x62, 0, reply & 0xFFFFFFFF,
                                 status & 0xFFFFFFFF))
        self._snapshot()
        return reply, status

    def raw_mb(self, op, arg, reply, status):
        self.lines.append(f"MB 0x{op:x} 0x{arg & 0xFFFFFFFF:x} 20000000")
        self.expected_mb.append((op, arg & 0xFFFFFFFF,
                                 reply & 0xFFFFFFFF, status & 0xFFFFFFFF))

    def read_check(self, name, addr, expected):
        self.read_check_bits(name, addr, 0xFFFFFFFF, expected)

    def read_check_bits(self, name, addr, mask, expected):
        idx = len(self.expected_regs)
        self.lines.append(f"RG 0x{addr:x}")
        self.expected_regs.append(0)
        self.checks.append((name, idx, mask, expected))

    def seed_update(self, addr, version):
        """Mirror an already image-preloaded update header into the model."""
        words = update_header_words(version)
        for i, word in enumerate(words):
            self.model.write_word(addr + 4 * i, word)
        self.model.write_word(addr + 64, 0)


UPD_ADDR = {0x75: 0x3400, 0x76: 0x3480, 0x77: 0x3500}


def update_header_words(version: int, payload: bytes = b"\0\0\0\0"):
    words = [fwpwr.UPD_MAGIC, version, len(payload), 0,
             (fwpwr.UPD_MAGIC + version + len(payload)) & 0xFFFFFFFF,
             0, 0, 0]
    words += fwpwr.sha_words(payload)
    return words


def prestage_updates(image_path):
    img = bytearray(Path(image_path).read_bytes())
    for ver, addr in UPD_ADDR.items():
        for i, word in enumerate(update_header_words(ver)):
            struct.pack_into("<I", img, addr + 4 * i, word & 0xFFFFFFFF)
        struct.pack_into("<I", img, addr + 64, 0)
    Path(image_path).write_bytes(img)


def build_script():
    d = ClosureDriver()
    d.lines += ["# Batch 14 X4 combined firmware/update/queue fault matrix.",
                "X 0x02c4 0x2 0x2 5000000",
                "W 0x02c0 0x9"]  # enable + CP owner for firmware queue jobs
    d._snapshot()
    d.mb(0x01, 0x11111111)

    # Queue runtime fault: invalid completion-ring address/size.
    d.raw_mb(0x4B, a2d.CQ_CFG_BAD_ADDR, 1, 1)
    d.read_check("bad_addr_status", a2d.A2D_CQ_STATUS, 2)
    d.read_check("bad_addr_faults", a2d.A2D_CQ_FAULTS, 1)
    d.read_check("bad_addr_last", a2d.A2D_CQ_LAST_FAULT, 1)
    d.raw_mb(0x4B, a2d.CQ_CFG_BAD_SIZE, 2, 1)
    d.read_check("bad_size_status", a2d.A2D_CQ_STATUS, 2)
    d.read_check("bad_size_faults", a2d.A2D_CQ_FAULTS, 2)
    d.read_check("bad_size_last", a2d.A2D_CQ_LAST_FAULT, 2)

    # Valid CQ via kernel command ring, then real firmware packet DISPATCH.
    d.raw_mb(0x45, 0x2, 0, 0)          # scheduler disable + clear stats
    d.raw_mb(0x70, a2d.KCFG, 0, 0)     # kernel ring config
    d.raw_mb(0x71, 0x10, 0x10, 0)      # kernel doorbell
    d.lines.append(f"X 0x{a2d.KCMD_HEAD:x} 0xFFFFFFFF 0x10 2000000")
    d.read_check("kcmd_head", a2d.KCMD_HEAD, 0x10)
    d.read_check("kcmd_cmds", a2d.KCMD_CMDS, 1)
    d.read_check("cq_status_good", a2d.A2D_CQ_STATUS, 1)
    d.read_check("cq_base_good", a2d.A2D_CQ_BASE_LO, a2d.CQ_RING)
    d.read_check("cq_size_good", a2d.A2D_CQ_SIZE, 0x400)

    # Valid live update 0x75: header/payload are already in the flat image
    # (mirrored into the model); activate.
    d.seed_update(UPD_ADDR[0x75], 0x75)
    for op, arg in ((0x63, UPD_ADDR[0x75]), (0x64, 0),
                    (0x65, 0), (0x66, 0), (0x67, 0)):
        d.mb(op, arg)
    m = d.model
    a = m.active_slot()
    d.read_check("s0_flags_after_075", 0x17C4, m.slots[0].flags)
    d.read_check("s0_ver_after_075", 0x17C8, m.slots[0].ver)
    d.read_check("s1_flags_after_075", 0x17F4, m.slots[1].flags)
    d.read_check("s1_ver_after_075", 0x17F8, m.slots[1].ver)
    d.read_check("floor_after_075", 0x1824, m.floor)
    d.read_check("active_ver_after_075", 0x1558, m.boot_info)

    # Explicit BOOT_ROLLBACK (0x62): slot0 becomes active again, floor stays
    # 0x75, rollback count/status 6 exact, then valid 0x76 is staged below.
    d.rollback()
    m = d.model
    d.read_check("rb_s0_flags", 0x17C4, m.slots[0].flags)
    d.read_check("rb_s0_ver", 0x17C8, m.slots[0].ver)
    d.read_check("rb_s1_flags", 0x17F4, m.slots[1].flags)
    d.read_check("rb_s1_ver", 0x17F8, m.slots[1].ver)
    d.read_check("rb_floor", 0x1824, m.floor)
    d.read_check("rb_count", 0x1828, m.rollback_count)
    d.read_check("rb_last_status", 0x1838, m.last_status)
    d.read_check("rb_boot_info", 0x1558, m.boot_info)

    # Run real firmware packet DISPATCH after update while CQ is valid.
    d.raw_mb(0x49, a2d.COMP_SPEC, 0x0200, 0)
    d.read_check("persist_q0", a2d.A2D_PERSIST_VALID, 0x1)
    d.raw_mb(0x45, 0x1, 1, 0)          # scheduler enable
    d.lines.append(f"X 0x{a2d.SCHED_QSTATE:x} 0xF 0x5 4000000")
    d.read_check("cq_tail_comp", a2d.A2D_CQ_TAIL, 0x20)
    d.read_check("cq_count_comp", a2d.A2D_CQ_COUNT, 1)
    d.read_check("cq_seq_comp", a2d.A2D_CQ_SEQ, 1)
    d.read_check("cq_last_comp", a2d.A2D_CQ_LAST_RECORD, 0x00000200)
    out_dump = os.path.join(ROOT, "build", "xval_fw", "comp.bin")
    d.lines.append(f"D 0x10000 0x200 {out_dump}")

    # Stage and commit pending 0x76 (no activate), then launch an in-flight
    # RUNNING queue and cold FW-reload. Boot should activate 0x76 and restore
    # the in-flight queue as FAULT 0x60.
    d.seed_update(UPD_ADDR[0x76], 0x76)
    for op, arg in ((0x63, UPD_ADDR[0x76]), (0x64, 0),
                    (0x65, 0), (0x66, 0)):
        d.mb(op, arg)
    d.raw_mb(0x40, a2d.QDESC_INFLIGHT, 0, 0)
    d.raw_mb(0x41, 0x0, 0, 0)
    d.raw_mb(0x45, 0x1, 1, 0)
    d.lines.append(f"X 0x{a2d.SCHED_QSTATE:x} 0xF 0x3 3000000")
    # Cold reload via driver fw() (model boot_reload + snapshot).
    d.fw()
    d.lines.append("W 0x02c0 0x9")
    m = d.model
    d.read_check("s0_flags_after_boot76", 0x17C4, m.slots[0].flags)
    d.read_check("s0_ver_after_boot76", 0x17C8, m.slots[0].ver)
    d.read_check("s1_flags_after_boot76", 0x17F4, m.slots[1].flags)
    d.read_check("s1_ver_after_boot76", 0x17F8, m.slots[1].ver)
    d.read_check("floor_after_boot76", 0x1824, m.floor)
    d.read_check("boot_info_after_boot76", 0x1558, m.boot_info)
    d.read_check("inflight_valid", a2d.A2D_PERSIST_VALID, 0x1)
    d.read_check("inflight_restored", a2d.A2D_PERSIST_RESTORED, 0)
    d.read_check("inflight_faults", a2d.A2D_PERSIST_RESTORE_FAULTS, 1)
    d.read_check("inflight_last_fault", a2d.A2D_PERSIST_LAST_FAULT,
                 0x30002)
    d.read_check("inflight_gstate", a2d.A2D_PERSIST_GSTATE, 1)
    d.lines.append(f"X 0x{a2d.SCHED_QSTATE:x} 0xF 0x6 2000000")
    d.read_check_bits("inflight_qstate", a2d.SCHED_QSTATE, 0xF, 0x6)
    d.lines.append(f"W 0x{a2d.A2D_QDESC_SEL:x} 0x0")
    d.read_check_bits("inflight_meta_state", a2d.A2D_QDESC_META, 0xF, 6)
    d.read_check_bits("inflight_meta_sticky", a2d.A2D_QDESC_META,
                      0x80000000, 0x80000000)
    d.read_check("inflight_aux", a2d.A2D_QDESC_AUX, 0x60)

    # Runtime tamper: prepare/payload/verify 0x77 succeed, then payload is
    # modified before COMMIT -> BAD_HASH rejection, candidate invalidated;
    # downgrade to 0x76 is rejected by the persisted floor, and PING recovers.
    d.seed_update(UPD_ADDR[0x77], 0x77)
    for op, arg in ((0x63, UPD_ADDR[0x77]), (0x64, 0), (0x65, 0)):
        d.mb(op, arg)
    d.s_word(UPD_ADDR[0x77] + 64, 1)  # tamper payload after VERIFY
    d.mb(0x66, 0)
    m = d.model
    d.read_check("tamper_s0_flags", 0x17C4, m.slots[0].flags)
    d.read_check("tamper_last_status", 0x1838, m.last_status)
    d.read_check("tamper_rejected", 0x1830, m.rejected)
    d.seed_update(UPD_ADDR[0x76], 0x76)
    d.mb(0x63, UPD_ADDR[0x76])  # downgrade rejected by floor 0x76
    d.read_check("downgrade_rejected", 0x1834, d.model.downgrade)
    d.mb(0x01, 0xCAFEBABE)
    d.lines.append("E")
    return d, out_dump


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", ""))
    ap.add_argument("--max-cycles", type=int, default=30000000)
    args = ap.parse_args()
    sim = args.sim or str(ROOT / "build/obj_dir/aurora_sim")
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        print(f"SKIP: simulator not available at {sim}")
        return 77
    fw_bin = ROOT / "build/gpu-fw/gpu_fw.bin"
    if not fw_bin.is_file():
        print(f"SKIP: firmware not available at {fw_bin}")
        return 77
    out_dir = ROOT / "build/xval_fw"
    out_dir.mkdir(parents=True, exist_ok=True)
    image = out_dir / "xval_fw.img"
    a2d.build_image(str(image))
    prestage_updates(image)
    d, out_dump = build_script()
    script = out_dir / "xval_fw.script"
    script.write_text("\n".join(d.lines) + "\n", encoding="utf-8")
    cmd = [sim, "--image", str(image), "--gpu-fw", str(fw_bin),
           "--script", str(script), "--max-cycles", str(args.max_cycles)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        print(f"FAIL simulator exited {proc.returncode}", file=sys.stderr)
        return 1
    mbs = [(int(op, 16), int(arg, 16), int(rep, 16), int(st, 16))
           for op, arg, rep, st in MB_RE.findall(out)]
    if len(mbs) != len(d.expected_mb):
        sys.stderr.write(out)
        print(f"FAIL expected {len(d.expected_mb)} mailbox replies got "
              f"{len(mbs)}", file=sys.stderr)
        return 1
    for idx, (got, exp) in enumerate(zip(mbs, d.expected_mb)):
        if got != exp:
            sys.stderr.write(out)
            print(f"FAIL mailbox {idx}: got op={got[0]:#x} arg={got[1]:#x} "
                  f"reply={got[2]:#x} status={got[3]:#x}; expected "
                  f"op={exp[0]:#x} arg={exp[1]:#x} reply={exp[2]:#x} "
                  f"status={exp[3]:#x}", file=sys.stderr)
            return 1
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(d.expected_regs):
        sys.stderr.write(out)
        print(f"FAIL expected {len(d.expected_regs)} register reads got "
              f"{len(vals)}", file=sys.stderr)
        return 1
    skipped = {idx for _n, idx, _m, _e in d.checks}
    for idx, (got, exp) in enumerate(zip(vals, d.expected_regs)):
        if idx in skipped:
            continue
        if got != (exp & 0xFFFFFFFF):
            sys.stderr.write(out)
            print(f"FAIL register read {idx}: got {got:#x} expected "
                  f"{exp & 0xFFFFFFFF:#x}", file=sys.stderr)
            return 1
    for name, idx, mask, exp in d.checks:
        if (vals[idx] & mask) != (exp & mask):
            sys.stderr.write(out)
            print(f"FAIL {name}: got {vals[idx]:#x} mask {mask:#x} expected "
                  f"{exp & 0xFFFFFFFF:#x}", file=sys.stderr)
            return 1
    # Exact compute output formula from A2d COMP_SPEC: wg*69 + lane.
    data = open(out_dump, "rb").read()
    if len(data) != 4 * 32 * 4:
        sys.stderr.write(out)
        print(f"FAIL compute dump size {len(data)}", file=sys.stderr)
        return 1
    for wg in range(4):
        for lane in range(32):
            idx = wg * 32 + lane
            got = struct.unpack_from("<I", data, 4 * idx)[0]
            if got != wg * 69 + lane:
                sys.stderr.write(out)
                print(f"FAIL compute word {idx}: {got} != {wg * 69 + lane}",
                      file=sys.stderr)
                return 1
    cyl = CYCLE_RE.search(out)
    cycles = int(cyl.group(1)) if cyl else 0
    print(f"PASS xval_fw: cycles={cycles} actions={len(mbs)} "
          f"reads={len(vals)} active_ver=0x"
          f"{d.model.slots[d.model.active_slot()].ver:02x} "
          f"floor=0x{d.model.floor:02x} accepted={d.model.accepted} "
          f"rejected={d.model.rejected} "
          f"rollback={d.model.rollback_count} "
          f"boots={d.model.boot_count} comp=4x32 exact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
