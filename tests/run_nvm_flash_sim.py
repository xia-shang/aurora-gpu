#!/usr/bin/env python3
"""G7 closure full-RTL NVM/live-flash/root-of-trust matrix.

Boots the real PicoRV32 firmware and drives the SEC update protocol through
interruption/tamper/downgrade/torn-write cases, comparing every mailbox reply
and persistent A2C/G74 register snapshot against the independent
``run_fwpwr_sim.UpdateModel`` (SHA-256 via Python hashlib).  The companion
``tests/nvm_flash_model.py`` unit suite models byte-level torn writes, power
cuts at every write prefix and explicit rollback/floor rules.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "sw"))

import run_fwpwr_sim as fw  # noqa: E402

DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")


class FastDriver(fw.Driver):
    """Same model as run_fwpwr_sim.Driver with a short simulation wait bound
    so a missing reply fails quickly instead of waiting 20M cycles."""

    def mb(self, op, arg=0):
        super().mb(op, arg)
        for i in range(len(self.lines) - 1, -1, -1):
            if self.lines[i].startswith("MB "):
                parts = self.lines[i].split()
                parts[3] = "50000"
                self.lines[i] = " ".join(parts)
                break


def build_script():
    d = FastDriver()
    d.lines += [
        "# G7 closure NVM/live-flash/root-of-trust matrix.",
        "E",
        "X 0x02c4 0x2 0x2 5000000",
    ]
    d._snapshot()

    # 1. Partial/torn header: write only the first 8 header words (digest
    # words remain zero), then PREPARE/PAYLOAD/VERIFY.  VERIFY must fail
    # BAD_HASH and invalidate the candidate with precise evidence.
    words = [fw.UPD_MAGIC, 0x75, 4, 0,
             (fw.UPD_MAGIC + 0x75 + 4) & 0xFFFFFFFF, 0, 0, 0]
    for i, w in enumerate(words):
        d.s_word(fw.UPD_HDR + 4 * i, w)
    d.mb(fw.CMD_UPDATE_PREPARE, fw.UPD_HDR)
    d.mb(fw.CMD_UPDATE_PAYLOAD, 0)
    d.mb(fw.CMD_UPDATE_VERIFY, 0)

    # 2. Out-of-order protocol transitions are rejected loudly.
    d.stage(0x75)
    d.mb(fw.CMD_UPDATE_PAYLOAD, 0)
    d.mb(fw.CMD_UPDATE_VERIFY, 0)
    d.mb(fw.CMD_UPDATE_COMMIT, 0)
    d.mb(fw.CMD_UPDATE_ACTIVATE, 0)

    # 3. Tampered payload between VERIFY and COMMIT: COMMIT re-hashes and
    # rejects BAD_HASH, invalidating the candidate; old slot stays active.
    d.stage(0x75)
    d.mb(fw.CMD_UPDATE_PREPARE, fw.UPD_HDR)
    d.mb(fw.CMD_UPDATE_PAYLOAD, 0)
    d.mb(fw.CMD_UPDATE_VERIFY, 0)
    d.tamper_payload()
    d.mb(fw.CMD_UPDATE_COMMIT, 0)
    d.restore_payload()

    # 4. Committed candidate tampered before boot: boot rollback to the
    # previous slot with BAD_HASH evidence and unchanged rollback floor.
    d.stage(0x75)
    d.mb(fw.CMD_UPDATE_PREPARE, fw.UPD_HDR)
    d.mb(fw.CMD_UPDATE_PAYLOAD, 0)
    d.mb(fw.CMD_UPDATE_VERIFY, 0)
    d.mb(fw.CMD_UPDATE_COMMIT, 0)
    d.tamper_payload()
    d.fw()
    d.restore_payload()

    # 5. Valid committed candidate recovers at boot and persists floor 0x75.
    d.stage(0x75)
    d.mb(fw.CMD_UPDATE_PREPARE, fw.UPD_HDR)
    d.mb(fw.CMD_UPDATE_PAYLOAD, 0)
    d.mb(fw.CMD_UPDATE_VERIFY, 0)
    d.mb(fw.CMD_UPDATE_COMMIT, 0)
    d.fw()

    # 6. Downgrade to the persisted floor and malformed headers reject
    # loudly without touching the active slot/floor.
    d.stage(0x75)
    d.mb(fw.CMD_UPDATE_PREPARE, fw.UPD_HDR)
    d.stage(0x76)
    d.s_word(fw.UPD_HDR, 0xDEADBEEF)
    d.mb(fw.CMD_UPDATE_PREPARE, fw.UPD_HDR)
    d.stage(0x76)
    d.s_word(fw.UPD_HDR + 4 * 4, 0)
    d.mb(fw.CMD_UPDATE_PREPARE, fw.UPD_HDR)

    # 7. Valid update to 0x76 commit + activate; then boot info/legacy ping.
    d.stage(0x76)
    d.mb(fw.CMD_UPDATE_PREPARE, fw.UPD_HDR)
    d.mb(fw.CMD_UPDATE_PAYLOAD, 0)
    d.mb(fw.CMD_UPDATE_VERIFY, 0)
    d.mb(fw.CMD_UPDATE_COMMIT, 0)
    d.mb(fw.CMD_UPDATE_ACTIVATE, 0)
    d.mb(fw.CMD_BOOT_INFO, 0)
    d.mb(fw.CMD_PING, 0x4e564d31)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", DEFAULT_SIM))
    ap.add_argument("--max-cycles", default="30000000")
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        print(f"SKIP: simulator not available at {args.sim}")
        return 77
    fw_bin = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")
    fw_src = os.path.join(ROOT, "sw", "gpu-fw")
    stale = not os.path.isfile(fw_bin)
    if not stale:
        mt = os.path.getmtime(fw_bin)
        for dp, _dn, files in os.walk(fw_src):
            for name in files:
                if os.path.getmtime(os.path.join(dp, name)) > mt:
                    stale = True
    if stale:
        subprocess.run(["bash", os.path.join(ROOT, "scripts", "build_gpu_fw.sh")],
                       check=True, cwd=ROOT)
    out_dir = os.path.join(ROOT, "build", "nvm_flash")
    os.makedirs(out_dir, exist_ok=True)
    image_path = os.path.join(out_dir, "nvm_flash.img")
    with open(image_path, "wb") as f:
        f.write(bytes(0x40000))
    d = build_script()
    script_path = os.path.join(out_dir, "nvm_flash.script")
    with open(script_path, "w") as f:
        f.write("\n".join(d.lines) + "\n")
    cmd = [args.sim, "--image", image_path, "--gpu-fw", fw_bin,
           "--script", script_path, "--max-cycles", args.max_cycles]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        print(f"FAIL simulator exited {proc.returncode}", file=sys.stderr)
        return 1
    mbs = [(int(op, 16), int(arg, 16), int(reply, 16), int(status, 16))
           for op, arg, reply, status in fw.MB_RE.findall(out)]
    if len(mbs) != len(d.expected_mb):
        sys.stderr.write(out)
        print(f"FAIL expected {len(d.expected_mb)} mailbox replies, got "
              f"{len(mbs)}", file=sys.stderr)
        return 1
    for idx, (got, exp) in enumerate(zip(mbs, d.expected_mb)):
        if got != exp:
            sys.stderr.write(out)
            print(f"FAIL mailbox action {idx}: got {got} expected {exp}",
                  file=sys.stderr)
            return 1
    vals = [int(v, 16) for _a, v in fw.REG_RE.findall(out)]
    if len(vals) != len(d.expected_regs):
        sys.stderr.write(out)
        print(f"FAIL expected {len(d.expected_regs)} register reads, got "
              f"{len(vals)}", file=sys.stderr)
        return 1
    for idx, (got, exp) in enumerate(zip(vals, d.expected_regs)):
        if got != (exp & 0xFFFFFFFF):
            sys.stderr.write(out)
            print(f"FAIL register read {idx}: got 0x{got:08x} expected "
                  f"0x{exp & 0xFFFFFFFF:08x}", file=sys.stderr)
            return 1
    m = re.search(r"cycles=(\d+)", out)
    cycles = int(m.group(1)) if m else 0
    m2 = d.model
    print(f"PASS nvm_flash_rtl: cycles={cycles} actions={len(mbs)} "
          f"reads={len(vals)} active=0x{m2.slots[m2.active_slot()].ver:02x} "
          f"floor=0x{m2.floor:02x} accepted={m2.accepted} "
          f"rejected={m2.rejected} downgrade={m2.downgrade} "
          f"rollback={m2.rollback_count} boots={m2.boot_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
