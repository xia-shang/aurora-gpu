#!/usr/bin/env python3
"""G7.4 directed full-RTL MCU/firmware differential for the service split.

Boots the real PicoRV32 firmware in ``aurora_sim`` and drives the mailbox
through the MCU window (``MB``) and the new host service-evidence window
(``RG``). The independent Python model in ``tests/service_split_model.py``
predicts every command reply/status and all 24 G74 register words after each
action; the script compares the full-RTL output against the model and checks
the firmware-owned power/update domain registers separately.

Coverage:
* reset-default open service behavior and CAP/status/reserved words;
* PM/SEC independent claim, lock, wrong-owner auth, one-shot auth consumption,
  release, per-service CLEAR and reset-clears-session;
* unauthorized power/clock and update/security commands rejected at the MCU
  mailbox front-end without waking firmware or mutating PWR_CTL / boot slots /
  A2c counters, while the other service's evidence stays isolated;
* invalid/valid service QUERY and handler-failure fault code mapping;
* real firmware power/idle control, verified update check (valid and bad
  magic/hash with Python hashlib), pending-slot boot activation across a real
  firmware reload, and rollback-floor evidence in the SEC domain word.

Exits with code 77 (CTest SKIP) when the simulator is not built.
"""
import argparse
import hashlib
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from service_split_model import (  # noqa: E402
    ServiceSplitModel, CAP_VALUE, SVC_PM, SVC_SEC,
    OP_CLAIM, OP_AUTH, OP_RELEASE, OP_QUERY, OP_CLEAR,
    ERR_ARG, ERR_LOCKED, ERR_OPEN, ERR_OWNER, ERR_AUTH,
)

DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
FW_BIN = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
MB_RE = re.compile(
    r"script: mcu op=0x([0-9a-fA-F]+) arg=0x([0-9a-fA-F]+) "
    r"reply=0x([0-9a-fA-F]+) status=0x([0-9a-fA-F]+)")

# Host windows.
G74_BASE = 0x2780
G74_ADDRS = [G74_BASE + 4 * i for i in range(24)]
REG_G74_CAP = 0x2780
REG_G74_STATUS = 0x2784
REG_G74_PM_STATE = 0x2790
REG_G74_PM_COUNTERS = 0x2794
REG_G74_PM_DOMAIN = 0x27AC
REG_G74_SEC_STATE = 0x27B8
REG_G74_SEC_COUNTERS = 0x27BC
REG_G74_SEC_DOMAIN = 0x27D4
REG_G74_SEC_LAST_FAULT = 0x27D0

REG_MCU_CTL = 0x02C0
REG_MCU_STATUS = 0x02C4
REG_MCU_MBOX_IN = 0x02CC
REG_MCU_MBOX_IN_CTL = 0x02D0
REG_MCU_EXT_IDLE_CTL = 0x1520
REG_MCU_EXT_BOOT_INFO = 0x1558
REG_A2C_S0_FLAGS = 0x17C4
REG_A2C_S0_VER = 0x17C8
REG_A2C_S1_FLAGS = 0x17F4
REG_A2C_S1_VER = 0x17F8
REG_A2C_ROLLBACK_CTR = 0x1824
REG_A2C_ROLLBACK_COUNT = 0x1828
REG_A2C_UPDATE_ACCEPTED = 0x182C
REG_A2C_UPDATE_REJECTED = 0x1830
REG_A2C_LAST_STATUS = 0x1838
REG_A2C_BOOT_COUNT = 0x1844

# Mailbox opcodes.
CMD_PING = 0x01
CMD_PWR_CTL = 0x50
CMD_PWR_STATUS = 0x51
CMD_SVC_BOOT_INFO = 0x60
CMD_SVC_UPDATE_CHECK = 0x61

UPD_GOOD = 0x3600
UPD_PAYLOAD = 0x3640
UPD_BAD_MAGIC = 0x2A00
UPD_BAD_HASH = 0x3700
UPD_BAD_PAYLOAD = 0x3740
UPD_MAGIC = 0x47505546
MCU_UPD_BAD_MAGIC = 1
MCU_UPD_BAD_HASH = 4


def sha_words(data: bytes):
    d = hashlib.sha256(data).digest()
    return [int.from_bytes(d[4 * i:4 * i + 4], "big") for i in range(8)]


def stage_update(image: bytearray, addr: int, version: int,
                 corrupt_payload: bool = False):
    length = 4
    words = [UPD_MAGIC, version, length, 0,
             (UPD_MAGIC + version + length) & 0xFFFFFFFF, 0, 0, 0]
    words += sha_words(bytes(length))
    for i, w in enumerate(words):
        struct.pack_into("<I", image, addr + 4 * i, w)
    if corrupt_payload:
        image[addr + 64] = 1


def build_image(path: str):
    img = bytearray(0x100000)
    stage_update(img, UPD_GOOD, 0x75)
    stage_update(img, UPD_BAD_HASH, 0x76, corrupt_payload=True)
    # Bad-magic header: nonzero magic fails before length/checksum/hash.
    struct.pack_into("<I", img, UPD_BAD_MAGIC, 0x12345678)
    with open(path, "wb") as f:
        f.write(img)


class DiffScript:
    def __init__(self):
        self.lines = []
        self.model = ServiceSplitModel()
        self.expected_regs = []
        self.expected_mb = []
        # Firmware boot/update integration state tracked separately from the
        # service front-end model.
        self.boot_info = 0x00000074
        self.boot_floor = 0x74
        self.update_accepted = 0
        self.update_rejected = 0
        self.boot_count = 1

    def _emit_snapshot(self):
        snap = self.model.registers()
        for addr in G74_ADDRS:
            self.lines.append(f"RG 0x{addr:x}")
        self.expected_regs.extend(snap)

    def read_check(self, addr: int, expected: int):
        self.lines.append(f"RG 0x{addr:x}")
        self.expected_regs.append(expected & 0xFFFFFFFF)

    def _fw_eval(self, op, arg):
        """Minimal independent firmware-side semantics for admitted calls."""
        if op == CMD_PWR_CTL:
            self.model.pwr_ctl = arg & 0xFFFFFFFF
            return arg & 0xFFFFFFFF, 0, None
        if op == CMD_PWR_STATUS:
            # No idle/IRQ mode active in this directed flow.
            return self.model.pwr_ctl & 0xFFFF, 0, None
        if op == CMD_SVC_BOOT_INFO:
            return self.boot_info, 0, None
        if op == CMD_SVC_UPDATE_CHECK:
            if arg == UPD_BAD_MAGIC:
                self.boot_info = (0 << 16) | (MCU_UPD_BAD_MAGIC << 8) | 0x74
                self.update_rejected += 1
                self.model.sec_domain = (0 << 24) | (MCU_UPD_BAD_MAGIC << 16) | \
                    (self.boot_floor << 8) | 0x74
                return self.boot_info, 1, MCU_UPD_BAD_MAGIC
            if arg == UPD_BAD_HASH:
                self.boot_info = (4 << 16) | (MCU_UPD_BAD_HASH << 8) | 0x74
                self.update_rejected += 1
                self.model.sec_domain = (0 << 24) | (MCU_UPD_BAD_HASH << 16) | \
                    (self.boot_floor << 8) | 0x74
                return self.boot_info, 1, MCU_UPD_BAD_HASH
            if arg == UPD_GOOD:
                self.boot_info = (4 << 16) | (0 << 8) | 0x74
                self.update_accepted += 1
                self.model.sec_domain = (0 << 24) | (0 << 16) | \
                    (self.boot_floor << 8) | 0x74
                return self.boot_info, 0, None
            raise AssertionError(f"unhandled update check arg 0x{arg:x}")
        raise AssertionError(f"unhandled admitted service op 0x{op:x}")

    def mb(self, op: int, arg: int):
        arg &= 0xFFFFFFFF
        self.lines.append(f"MB 0x{op:x} 0x{arg:x} 20000000")
        if op >= 0x80:
            reply, status = self.model.control(op, arg)
        elif self.model.service_of(op) is not None:
            gate = self.model.gate_service(op, arg)
            if gate is not None:
                reply, status = gate
            else:
                reply, status, fail_code = self._fw_eval(op, arg)
                self.model.complete_service(op, arg, reply, status, fail_code)
        else:
            # Non-service mailbox command (PING echo in this directed slice).
            assert op == CMD_PING
            reply, status = arg, 0
        self.expected_mb.append((op, arg, reply & 0xFFFFFFFF, status & 0xFFFFFFFF))
        self._emit_snapshot()
        return reply, status

    def reboot_fw(self):
        self.lines.append(f"FW {FW_BIN}")
        self.lines.append(f"X 0x{REG_MCU_STATUS:x} 0x2 0x2 5000000")
        # Pending slot B version 0x75 activates; service session/evidence
        # clears on MCU reset; persistent boot metadata survives.
        self.model.reset()
        self.boot_info = (4 << 16) | (0 << 8) | 0x75
        self.boot_floor = 0x75
        self.model.sec_domain = (1 << 24) | (0 << 16) | (0x75 << 8) | 0x75
        self.boot_count += 1
        self._emit_snapshot()


def svc_ao(svc, owner):
    return ((svc & 0xFF) << 24) | ((owner & 0xFF) << 16)


def svc_q(svc, field):
    return ((svc & 0xFF) << 24) | ((field & 0xFF) << 16)


def build_script():
    sc = DiffScript()
    sc.lines += [
        "# G7.4 service-split ownership/access/fault-isolation differential.",
        "E",
        f"X 0x{REG_MCU_STATUS:x} 0x2 0x2 2000000",
    ]

    # Reset-default open behavior and CAP/domain state.
    sc.mb(OP_CLEAR, svc_ao(SVC_PM, 0))
    sc.mb(OP_CLEAR, svc_ao(SVC_SEC, 0))
    sc.read_check(REG_G74_CAP, CAP_VALUE)
    sc.read_check(REG_MCU_EXT_IDLE_CTL, 0)
    sc.read_check(REG_A2C_UPDATE_ACCEPTED, 0)
    sc.read_check(REG_A2C_UPDATE_REJECTED, 0)

    # PM claim/lock, wrong owner, unauthorized power command.
    sc.mb(OP_CLAIM, svc_ao(SVC_PM, 0x11))
    sc.mb(OP_CLAIM, svc_ao(SVC_PM, 0x22))
    sc.mb(CMD_PWR_CTL, 0x0303)
    sc.read_check(REG_MCU_EXT_IDLE_CTL, 0)
    sc.mb(OP_AUTH, svc_ao(SVC_PM, 0x22))

    # SEC claim/lock; unauthorized update must not touch boot metadata/A2C.
    sc.mb(OP_CLAIM, svc_ao(SVC_SEC, 0x33))
    sc.mb(CMD_SVC_UPDATE_CHECK, UPD_GOOD)
    sc.read_check(REG_A2C_UPDATE_ACCEPTED, 0)
    sc.read_check(REG_A2C_UPDATE_REJECTED, 0)
    sc.read_check(REG_MCU_EXT_BOOT_INFO, 0x00000074)
    sc.read_check(REG_A2C_S1_FLAGS, 0)
    sc.mb(OP_QUERY, svc_q(SVC_SEC, 9))
    sc.mb(OP_QUERY, svc_q(SVC_SEC, 0))
    sc.mb(OP_QUERY, svc_q(SVC_PM, 1))

    # Valid one-shot PM grant: PWR_CTL succeeds, grant is consumed, restore
    # with a second grant.
    sc.mb(OP_AUTH, svc_ao(SVC_PM, 0x11))
    sc.mb(CMD_PWR_CTL, 0x0101)
    sc.read_check(REG_MCU_EXT_IDLE_CTL, 0x0101)
    sc.mb(CMD_PWR_STATUS, 0)
    sc.mb(OP_AUTH, svc_ao(SVC_PM, 0x11))
    sc.mb(CMD_PWR_CTL, 0)
    sc.read_check(REG_MCU_EXT_IDLE_CTL, 0)

    # Valid SEC grants: boot info, real update hash rejects (bad magic/hash)
    # with precise fault codes, then accepted update staging.
    sc.mb(OP_AUTH, svc_ao(SVC_SEC, 0x33))
    sc.mb(CMD_SVC_BOOT_INFO, 0)
    sc.read_check(REG_MCU_EXT_BOOT_INFO, 0x00000074)
    sc.mb(OP_AUTH, svc_ao(SVC_SEC, 0x33))
    sc.mb(CMD_SVC_UPDATE_CHECK, UPD_BAD_MAGIC)
    sc.read_check(REG_MCU_EXT_BOOT_INFO, 0x00000174)
    sc.read_check(REG_A2C_UPDATE_REJECTED, 1)
    sc.mb(OP_AUTH, svc_ao(SVC_SEC, 0x33))
    sc.mb(CMD_SVC_UPDATE_CHECK, UPD_BAD_HASH)
    sc.read_check(REG_MCU_EXT_BOOT_INFO, 0x00040474)
    sc.read_check(REG_A2C_UPDATE_REJECTED, 2)
    sc.mb(OP_AUTH, svc_ao(SVC_SEC, 0x33))
    sc.mb(CMD_SVC_UPDATE_CHECK, UPD_GOOD)
    sc.read_check(REG_A2C_UPDATE_ACCEPTED, 1)
    sc.read_check(REG_A2C_S0_FLAGS, 0x0B)
    sc.read_check(REG_A2C_S1_FLAGS, 0x05)
    sc.read_check(REG_A2C_S1_VER, 0x75)
    sc.read_check(REG_A2C_ROLLBACK_CTR, 0x74)

    # Release/open legacy, per-service CLEAR isolation, then session reset.
    sc.mb(OP_RELEASE, svc_ao(SVC_PM, 0x22))
    sc.mb(OP_RELEASE, svc_ao(SVC_PM, 0x11))
    sc.mb(CMD_PWR_CTL, 0x0202)
    sc.mb(CMD_PWR_CTL, 0)
    sc.read_check(REG_MCU_EXT_IDLE_CTL, 0)
    sc.mb(OP_CLEAR, svc_ao(SVC_SEC, 0x33))
    sc.mb(OP_CLEAR, svc_ao(SVC_PM, 0))
    sc.mb(OP_CLAIM, svc_ao(SVC_PM, 0x44))
    sc.mb(OP_RELEASE, svc_ao(SVC_SEC, 0x33))
    sc.mb(OP_CLAIM, svc_ao(SVC_SEC, 0x55))

    # Real firmware reload: pending slot 0x75 activates, rollback floor
    # becomes 0x75, service sessions/evidence clear, persistent metadata stays.
    sc.reboot_fw()
    sc.read_check(REG_A2C_S0_FLAGS, 0x09)
    sc.read_check(REG_A2C_S1_FLAGS, 0x0B)
    sc.read_check(REG_A2C_S1_VER, 0x75)
    sc.read_check(REG_A2C_ROLLBACK_CTR, 0x75)
    sc.read_check(REG_A2C_UPDATE_ACCEPTED, 1)
    sc.read_check(REG_A2C_UPDATE_REJECTED, 2)
    sc.read_check(REG_A2C_BOOT_COUNT, 2)
    sc.read_check(REG_MCU_EXT_BOOT_INFO, 0x00040075)
    sc.mb(CMD_PWR_STATUS, 0)
    sc.mb(CMD_PING, 0x47473447)
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", DEFAULT_SIM))
    ap.add_argument("--max-cycles", default="20000000")
    args = ap.parse_args()

    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        print(f"SKIP: simulator not available at {args.sim}")
        return 77
    fw_src = os.path.join(ROOT, "sw", "gpu-fw")
    stale = not os.path.isfile(FW_BIN)
    if not stale:
        bin_mtime = os.path.getmtime(FW_BIN)
        for dirpath, _dn, filenames in os.walk(fw_src):
            for name in filenames:
                if os.path.getmtime(os.path.join(dirpath, name)) > bin_mtime:
                    stale = True
    if stale:
        subprocess.run(["bash", os.path.join(ROOT, "scripts", "build_gpu_fw.sh")],
                       check=True, cwd=ROOT)

    out_dir = os.path.join(ROOT, "build", "g74")
    os.makedirs(out_dir, exist_ok=True)
    image_path = os.path.join(out_dir, "g74_svc.img")
    build_image(image_path)
    sc = build_script()
    script_path = os.path.join(out_dir, "g74_svc.script")
    with open(script_path, "w") as f:
        f.write("\n".join(sc.lines) + "\n")

    cmd = [args.sim, "--image", image_path, "--gpu-fw", FW_BIN,
           "--script", script_path, "--max-cycles", args.max_cycles]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        print(f"FAIL simulator exited {proc.returncode}", file=sys.stderr)
        return 1

    mbs = [(int(op, 16), int(arg, 16), int(reply, 16), int(status, 16))
           for op, arg, reply, status in MB_RE.findall(out)]
    if len(mbs) != len(sc.expected_mb):
        sys.stderr.write(out)
        print(f"FAIL expected {len(sc.expected_mb)} mailbox replies, "
              f"got {len(mbs)}", file=sys.stderr)
        return 1
    for idx, (got, exp) in enumerate(zip(mbs, sc.expected_mb)):
        if got[:2] != exp[:2] or got[2] != exp[2] or got[3] != exp[3]:
            sys.stderr.write(out)
            print(f"FAIL mailbox action {idx}: got op=0x{got[0]:x} "
                  f"arg=0x{got[1]:x} reply=0x{got[2]:x} status=0x{got[3]:x}; "
                  f"expected op=0x{exp[0]:x} arg=0x{exp[1]:x} "
                  f"reply=0x{exp[2]:x} status=0x{exp[3]:x}", file=sys.stderr)
            return 1

    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(sc.expected_regs):
        sys.stderr.write(out)
        print(f"FAIL expected {len(sc.expected_regs)} register reads, "
              f"got {len(vals)}", file=sys.stderr)
        return 1
    refs = [int(a, 16) for a, _v in REG_RE.findall(out)]
    for idx, (addr, got, exp) in enumerate(
            zip(refs, vals, sc.expected_regs)):
        if got != exp:
            sys.stderr.write(out)
            print(f"FAIL register read {idx} addr=0x{addr:04x}: "
                  f"got 0x{got:08x} expected 0x{exp:08x}", file=sys.stderr)
            return 1

    cycles_m = re.search(r"cycles=(\d+)", out)
    cycles = int(cycles_m.group(1)) if cycles_m else 0
    cap = vals[refs.index(REG_G74_CAP)]
    final_status = sc.model.registers()[1]
    print(f"PASS g74_svc_rtl: cycles={cycles} "
          f"actions={len(mbs)} reads={len(vals)} cap=0x{cap:08x} "
          f"final_status=0x{final_status:08x} "
          f"accepted={sc.update_accepted} rejected={sc.update_rejected} "
          f"rollback_floor=0x{sc.boot_floor:02x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
