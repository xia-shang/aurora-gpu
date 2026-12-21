#!/usr/bin/env python3
"""G7.5b full-RTL differential: bounded firmware live-update / power-fail atomicity.

Boots the real PicoRV32 firmware in ``aurora_sim`` and drives the SEC service
mailbox through durable update-protocol steps:

* PREPARE (header) -> PAYLOAD (payload marker) -> VERIFY (SHA-256) ->
  COMMIT (single-word atomic commit/journal marker) -> boot or ACTIVATE;
* simulated power loss between each step (firmware reload with persistent slot
  metadata intact) proves deterministic recovery: header/payload/verified
  uncommitted candidates are discarded with precise status codes and the
  active slot/rollback floor stay intact; a committed slot completes
  activation and persists the rollback floor on boot;
* tampered payload at verify/commit/activation/boot, downgrade, out-of-order
  steps and unauthorized service calls are rejected with precise A2C/G74
  status/error evidence;
* every mailbox reply and the full persistent A2C boot slot state and G74
  service window are compared against an independent Python model; legacy
  UPDATE_CHECK staging is exercised at the end.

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
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from service_split_model import (  # noqa: E402
    ServiceSplitModel, SVC_PM, SVC_SEC,
    OP_CLAIM, OP_AUTH, OP_RELEASE, OP_QUERY, OP_CLEAR,
    ERR_AUTH, ERR_OWNER,
)

DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
FW_BIN = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
MB_RE = re.compile(
    r"script: mcu op=0x([0-9a-fA-F]+) arg=0x([0-9a-fA-F]+) "
    r"reply=0x([0-9a-fA-F]+) status=0x([0-9a-fA-F]+)")

# Mailbox / boot ABI.
CMD_BOOT_INFO = 0x60
CMD_UPDATE_CHECK = 0x61
CMD_BOOT_ROLLBACK = 0x62
CMD_UPDATE_PREPARE = 0x63
CMD_UPDATE_PAYLOAD = 0x64
CMD_UPDATE_VERIFY = 0x65
CMD_UPDATE_COMMIT = 0x66
CMD_UPDATE_ACTIVATE = 0x67
CMD_PING = 0x01
UPD_MAGIC = 0x47505546
UPD_OK = 0
UPD_BAD_MAGIC = 1
UPD_BAD_LENGTH = 2
UPD_BAD_CHECKSUM = 3
UPD_BAD_HASH = 4
UPD_BAD_HDR = 8
UPD_BAD_VERSION = 5
UPD_INCOMPLETE = 9
UPD_UNVERIFIED = 10
UPD_UNCOMMITTED = 11
UPD_RECOVERED = 12
UPD_NOT_READY = 13

# Boot slot flags.
F_VALID = 0x01
F_ACTIVE = 0x02
F_PENDING = 0x04
F_BOOT_OK = 0x08
F_PREPARED = 0x10
F_PAYLOAD = 0x20
F_VERIFIED = 0x30
F_COMMITTED = 0x80
F_PHASE_MASK = 0x70

UPD_HDR = 0x3600
UPD_PAYLOAD = UPD_HDR + 64

# Host windows.
REG_BOOT_INFO = 0x1558
A2C_BOOT_REGS = [
    ("s0_flags", 0x17C4), ("s0_ver", 0x17C8), ("s0_len", 0x17CC),
    ("s0_addr", 0x17D0),
    *[("s0_hash%u" % i, 0x17D4 + 4 * i) for i in range(8)],
    ("s1_flags", 0x17F4), ("s1_ver", 0x17F8), ("s1_len", 0x17FC),
    ("s1_addr", 0x1800),
    *[("s1_hash%u" % i, 0x1804 + 4 * i) for i in range(8)],
    ("floor", 0x1824), ("rollback_count", 0x1828),
    ("update_accepted", 0x182C), ("update_rejected", 0x1830),
    ("downgrade_rejected", 0x1834), ("last_status", 0x1838),
    ("last_version", 0x183C), ("last_fault", 0x1840),
    ("boot_count", 0x1844),
]
G74_BASE = 0x2780
G74_ADDRS = [G74_BASE + 4 * i for i in range(24)]


def sha_words(data: bytes):
    d = hashlib.sha256(data).digest()
    return [int.from_bytes(d[4 * i:4 * i + 4], "big") for i in range(8)]


def boot_info_pack(ver, status, length):
    return (ver & 0xFF) | ((status & 0xFF) << 8) | ((length & 0xFFFF) << 16)


class Slot:
    def __init__(self, flags=0, ver=0, length=0, addr=0, digest=None):
        self.flags = flags
        self.ver = ver
        self.length = length
        self.addr = addr
        self.hash = list(digest or [0] * 8)

    def as_dict(self):
        return {
            "flags": self.flags, "ver": self.ver,
            "len": self.length, "addr": self.addr,
            "hash": list(self.hash),
        }


class UpdateModel:
    """Independent software model of the G7.5b boot/update protocol."""
    def __init__(self):
        self.slots = [Slot(F_VALID | F_ACTIVE | F_BOOT_OK, 0x74),
                      Slot()]
        self.floor = 0x74
        self.rollback_count = 0
        self.accepted = 0
        self.rejected = 0
        self.downgrade = 0
        self.last_status = 0
        self.last_version = 0x74
        self.last_fault = 1 << 16  # boot_start(OK, slot 0, source boot)
        self.boot_count = 1
        self.boot_info = boot_info_pack(0x74, 0, 0)
        self.mem = bytearray(0x100000)
        self.service = ServiceSplitModel()
        self.sec_domain = self.pack_domain()

    def active_slot(self):
        return 1 if (self.slots[1].flags & F_ACTIVE) else 0

    def pack_domain(self):
        a = self.active_slot()
        return ((a & 0xFF) << 24) | \
               (((self.boot_info >> 8) & 0xFF) << 16) | \
               ((self.floor & 0xFF) << 8) | \
               (self.slots[a].ver & 0xFF)

    def write_word(self, addr, val):
        struct.pack_into("<I", self.mem, addr, val & 0xFFFFFFFF)

    def read_word(self, addr):
        return struct.unpack_from("<I", self.mem, addr)[0]

    def boot_fault(self, status, slot, source, version):
        self.last_status = status & 0xFF
        self.last_version = version & 0xFFFFFFFF
        self.last_fault = (status & 0xFF) | ((slot & 0xFF) << 8) | \
                          ((source & 0xFF) << 16)

    def info_pack_active(self, status, length):
        a = self.active_slot()
        self.boot_info = boot_info_pack(self.slots[a].ver, status, length)
        return self.boot_info

    def header(self, hdr):
        w = [self.read_word(hdr + 4 * i) for i in range(16)]
        ver, length = w[1], w[2]
        if w[0] != UPD_MAGIC:
            return UPD_BAD_MAGIC, ver, length, None
        if length == 0 or length > 0x4000 or (length & 3):
            return UPD_BAD_LENGTH, ver, length, None
        if w[5] or w[6] or w[7]:
            return UPD_BAD_HDR, ver, length, None
        if ((w[0] + w[1] + w[2] + w[3]) & 0xFFFFFFFF) != w[4]:
            return UPD_BAD_CHECKSUM, ver, length, None
        if ver <= self.floor:
            return UPD_BAD_VERSION, ver, length, None
        return UPD_OK, ver, length, w[8:16]

    def hash_slot(self, slot):
        s = self.slots[slot]
        payload = bytes(self.mem[s.addr:s.addr + s.length])
        return UPD_OK if sha_words(payload) == s.hash else UPD_BAD_HASH

    def check_slot(self, slot, allow_equal):
        s = self.slots[slot]
        if not (s.flags & F_VALID) or s.length == 0 or \
                s.length > 0x4000 or (s.length & 3) or \
                s.addr >= 0x10000000:
            return UPD_BAD_LENGTH
        if (s.ver < self.floor) if allow_equal else (s.ver <= self.floor):
            return UPD_BAD_VERSION
        return self.hash_slot(slot)

    def reply(self, slot, ver, length, status):
        if status != UPD_OK:
            self.rejected = (self.rejected + 1) & 0xFFFFFFFF
            if status == UPD_BAD_VERSION:
                self.downgrade = (self.downgrade + 1) & 0xFFFFFFFF
        self.boot_fault(status, slot, 0, ver)
        self.info_pack_active(status, length)
        self.sec_domain = self.pack_domain()
        return self.boot_info, (0 if status == UPD_OK else 1), (status if status else None)

    def apply_slot(self, p, o, ver):
        if ver > self.floor:
            self.floor = ver
        self.slots[p].flags = F_VALID | F_ACTIVE | F_BOOT_OK | F_COMMITTED
        self.slots[o].flags = F_VALID | F_BOOT_OK
        self.slots[p].flags = F_VALID | F_ACTIVE | F_BOOT_OK

    def update_proto(self, op, arg):
        active = self.active_slot()
        t = active ^ 1
        s = self.slots[t]
        f, ver, length = s.flags, s.ver, s.length
        if op == CMD_UPDATE_PREPARE:
            st, hv, hl, digest = self.header(arg & ~3)
            if st != UPD_OK:
                return self.reply(t, hv, hl, st)
            s.ver, s.length = hv, hl
            s.addr = (arg & ~3) + 64
            s.hash = list(digest)
            s.flags = F_VALID | F_PREPARED
            self.accepted = (self.accepted + 1) & 0xFFFFFFFF
            return self.reply(t, hv, hl, UPD_OK)
        if op == CMD_UPDATE_ACTIVATE:
            if not (f & F_VALID) or not (f & F_COMMITTED):
                return self.reply(t, ver, length, UPD_NOT_READY)
            st = self.check_slot(t, allow_equal=False)
            if st != UPD_OK:
                s.flags = 0
                self.rollback_count = (self.rollback_count + 1) & 0xFFFFFFFF
                return self.reply(t, ver, length, st)
            self.apply_slot(t, active, ver)
            return self.reply(t, ver, length, UPD_OK)
        if op == CMD_UPDATE_PAYLOAD:
            if f != (F_VALID | F_PREPARED):
                return self.reply(t, ver, length, UPD_NOT_READY)
            s.flags = F_VALID | F_PAYLOAD
            return self.reply(t, ver, length, UPD_OK)
        if op == CMD_UPDATE_VERIFY:
            if f != (F_VALID | F_PAYLOAD):
                return self.reply(t, ver, length, UPD_NOT_READY)
            st = self.check_slot(t, allow_equal=False)
            if st != UPD_OK:
                s.flags = 0
                return self.reply(t, ver, length, st)
            s.flags = F_VALID | F_VERIFIED
            return self.reply(t, ver, length, UPD_OK)
        if op == CMD_UPDATE_COMMIT:
            if f != (F_VALID | F_VERIFIED):
                return self.reply(t, ver, length, UPD_NOT_READY)
            st = self.check_slot(t, allow_equal=False)
            if st != UPD_OK:
                s.flags = 0
                return self.reply(t, ver, length, st)
            s.flags = F_VALID | F_PENDING | F_VERIFIED | F_COMMITTED
            return self.reply(t, ver, length, UPD_OK)
        raise AssertionError(f"unknown proto op 0x{op:x}")

    def update_check(self, arg):
        active = self.active_slot()
        t = active ^ 1
        hdr = arg & ~3
        st, ver, length, digest = self.header(hdr)
        if st == UPD_OK:
            payload = bytes(self.mem[hdr + 64:hdr + 64 + length])
            if sha_words(payload) != digest:
                st = UPD_BAD_HASH
        if st == UPD_OK:
            self.slots[t] = Slot(F_VALID | F_PENDING, ver, length,
                                 hdr + 64, digest)
            self.slots[active].flags &= ~F_PENDING
            self.accepted = (self.accepted + 1) & 0xFFFFFFFF
        return self.reply(t, ver, length, st)

    def boot_reload(self):
        self.service.reset()
        self.boot_count = (self.boot_count + 1) & 0xFFFFFFFF
        f0, f1 = self.slots[0].flags, self.slots[1].flags
        cur = 1 if (f1 & F_ACTIVE) else 0
        status = UPD_OK
        p, kind = None, 0
        if f0 & F_COMMITTED:
            p, kind = 0, 2
        elif f1 & F_COMMITTED:
            p, kind = 1, 2
        elif f0 & F_PENDING:
            p, kind = 0, 1
        elif f1 & F_PENDING:
            p, kind = 1, 1
        if p is not None:
            o = p ^ 1
            pf, of = self.slots[p].flags, self.slots[o].flags
            ver, length = self.slots[p].ver, self.slots[p].length
            status = self.check_slot(p, allow_equal=(kind == 2))
            if status == UPD_OK:
                if kind == 2:
                    self.apply_slot(p, o, ver)
                    self.boot_fault(UPD_RECOVERED, p, 1, ver)
                    status = UPD_RECOVERED
                else:
                    self.slots[o].flags = of & ~F_ACTIVE
                    self.slots[p].flags = (pf | F_ACTIVE | F_BOOT_OK |
                                           F_VALID) & ~F_PENDING
                    self.floor = ver
                    self.boot_fault(UPD_OK, p, 1, ver)
                cur = p
            else:
                self.slots[p].flags = 0
                if kind == 2:
                    self.slots[o].flags = F_VALID | F_ACTIVE | F_BOOT_OK
                else:
                    self.slots[o].flags = of | F_ACTIVE | F_VALID | F_BOOT_OK
                self.rollback_count = (self.rollback_count + 1) & 0xFFFFFFFF
                self.boot_fault(status, p, 1, ver)
                cur = o
        else:
            t = cur ^ 1
            cf = self.slots[t].flags
            ph = cf & F_PHASE_MASK
            if ph:
                ver = self.slots[t].ver
                status = 8 + (ph >> 4)
                self.slots[t].flags = 0
                self.boot_fault(status, t, 1, ver)
            else:
                self.boot_fault(UPD_OK, cur, 1, self.slots[cur].ver)
        self.boot_info = boot_info_pack(self.slots[cur].ver, status,
                                        self.slots[cur].length)
        self.sec_domain = self.pack_domain()
        self.service.sec_domain = self.sec_domain

    def expected_boot_words(self):
        out = []
        for slot in self.slots:
            out += [slot.flags, slot.ver, slot.length, slot.addr]
            out += list(slot.hash)
        out += [self.floor, self.rollback_count, self.accepted,
                self.rejected, self.downgrade, self.last_status,
                self.last_version, self.last_fault, self.boot_count,
                self.boot_info]
        return out


class Driver:
    def __init__(self):
        self.lines = []
        self.model = UpdateModel()
        self.reads = []
        self.expected_regs = []
        self.expected_mb = []

    def s_word(self, addr, val):
        val &= 0xFFFFFFFF
        self.lines.append(f"S 0x{addr:x} 0x{val:x}")
        self.model.write_word(addr, val)

    def stage(self, version, payload=b"\0\0\0\0", corrupt=False):
        assert len(payload) % 4 == 0
        words = [UPD_MAGIC, version, len(payload), 0,
                 (UPD_MAGIC + version + len(payload)) & 0xFFFFFFFF, 0, 0, 0]
        words += sha_words(payload)
        for i, w in enumerate(words):
            self.s_word(UPD_HDR + 4 * i, w)
        for i, w in enumerate(struct.unpack("<%dI" % (len(payload) // 4),
                                            payload)):
            self.s_word(UPD_PAYLOAD + 4 * i, w)
        if corrupt:
            self.s_word(UPD_PAYLOAD, 1)

    def tamper_payload(self, word=0xFFFFFFFF):
        self.s_word(UPD_PAYLOAD, word)

    def restore_payload(self):
        self.s_word(UPD_PAYLOAD, 0)

    def _snapshot(self):
        for _name, addr in A2C_BOOT_REGS:
            self.lines.append(f"RG 0x{addr:x}")
        self.expected_regs.extend(self.model.expected_boot_words()[:len(A2C_BOOT_REGS)])
        self.lines.append(f"RG 0x{REG_BOOT_INFO:x}")
        self.expected_regs.append(self.model.boot_info)
        for addr in G74_ADDRS:
            self.lines.append(f"RG 0x{addr:x}")
        self.expected_regs.extend(self.model.service.registers())

    def mb(self, op, arg=0):
        arg &= 0xFFFFFFFF
        self.lines.append(f"MB 0x{op:x} 0x{arg:x} 20000000")
        model = self.model
        if op >= 0x80:
            reply, status = model.service.control(op, arg)
            fail = None
        elif model.service.service_of(op) is not None:
            gate = model.service.gate_service(op, arg)
            if gate is not None:
                reply, status = gate
                fail = None
            else:
                if op == CMD_BOOT_INFO:
                    reply, status, fail = model.boot_info, 0, None
                elif op == CMD_UPDATE_CHECK:
                    reply, status, fail = model.update_check(arg)
                elif op in (CMD_UPDATE_PREPARE, CMD_UPDATE_PAYLOAD,
                            CMD_UPDATE_VERIFY, CMD_UPDATE_COMMIT,
                            CMD_UPDATE_ACTIVATE):
                    reply, status, fail = model.update_proto(op, arg)
                elif op == CMD_PING:
                    reply, status, fail = arg, 0, None
                else:
                    raise AssertionError(f"unhandled op 0x{op:x}")
                model.service.complete_service(op, arg, reply, status, fail)
        else:
            assert op == CMD_PING
            reply, status = arg, 0
        model.sec_domain = model.pack_domain()
        model.service.sec_domain = model.sec_domain
        self.expected_mb.append((op, arg, reply & 0xFFFFFFFF, status & 0xFFFFFFFF))
        self._snapshot()
        return reply, status

    def fw(self):
        self.lines.append(f"FW {FW_BIN}")
        self.lines.append("X 0x02c4 0x2 0x2 5000000")
        self.model.boot_reload()
        self._snapshot()


def svc_ao(svc, owner):
    return ((svc & 0xFF) << 24) | ((owner & 0xFF) << 16)


def build_script():
    d = Driver()
    d.lines += ["# G7.5b bounded live-update / power-fail atomicity differential.",
                "E",
                "X 0x02c4 0x2 0x2 5000000"]
    d._snapshot()

    # Locked SEC service: unauthorized PREPARE rejected at the front-end
    # without touching slot metadata; wrong-owner auth rejected; valid auth
    # admits PREPARE and stages the header (phase 1) only.
    d.mb(OP_CLAIM, svc_ao(SVC_SEC, 0x33))
    d.stage(0x75)
    d.mb(CMD_UPDATE_PREPARE, UPD_HDR)
    d.mb(OP_AUTH, svc_ao(SVC_SEC, 0x22))
    d.mb(OP_AUTH, svc_ao(SVC_SEC, 0x33))
    d.mb(CMD_UPDATE_PREPARE, UPD_HDR)
    # Power loss after header prepare: discard uncommitted candidate.
    d.fw()

    # Payload interruption: prepare+payload, then power loss before verify.
    d.stage(0x75)
    d.mb(CMD_UPDATE_PREPARE, UPD_HDR)
    d.mb(CMD_UPDATE_PAYLOAD, 0)
    d.fw()

    # Verify interruption: prepared+payload+verified, then power loss before
    # commit; verified-but-uncommitted candidate must not activate.
    d.stage(0x75)
    d.mb(CMD_UPDATE_PREPARE, UPD_HDR)
    d.mb(CMD_UPDATE_PAYLOAD, 0)
    d.mb(CMD_UPDATE_VERIFY, 0)
    d.fw()

    # Slot-switch interruption: atomic COMMIT journal marker persisted, then
    # power loss before activation. Boot completes activation + floor persist.
    d.stage(0x75)
    d.mb(CMD_UPDATE_PREPARE, UPD_HDR)
    d.mb(CMD_UPDATE_PAYLOAD, 0)
    d.mb(CMD_UPDATE_VERIFY, 0)
    d.mb(CMD_UPDATE_COMMIT, 0)
    d.fw()

    # Explicit activate path: stage/verify/commit 0x76 into slot A, then
    # ACTIVATE without reboot (floor 0x75 -> 0x76, old slot B becomes 0x09).
    d.stage(0x76)
    d.mb(CMD_UPDATE_PREPARE, UPD_HDR)
    d.mb(CMD_UPDATE_PAYLOAD, 0)
    d.mb(CMD_UPDATE_VERIFY, 0)
    d.mb(CMD_UPDATE_COMMIT, 0)
    d.mb(CMD_UPDATE_ACTIVATE, 0)

    # Locked SEC tampered commit: 0x77 header prepared/payload/verified, then
    # payload modified before COMMIT -> handler BAD_HASH mapped into the G74
    # SEC reject/fault evidence; candidate invalidated.
    d.stage(0x77)
    d.mb(OP_CLAIM, svc_ao(SVC_SEC, 0x44))
    for op in (CMD_UPDATE_PREPARE, CMD_UPDATE_PAYLOAD, CMD_UPDATE_VERIFY):
        d.mb(OP_AUTH, svc_ao(SVC_SEC, 0x44))
        d.mb(op, UPD_HDR if op == CMD_UPDATE_PREPARE else 0)
    d.tamper_payload()
    d.mb(OP_AUTH, svc_ao(SVC_SEC, 0x44))
    d.mb(CMD_UPDATE_COMMIT, 0)
    d.mb(OP_RELEASE, svc_ao(SVC_SEC, 0x44))
    d.restore_payload()

    # Downgrade to the persisted floor (0x76) and out-of-order PAYLOAD are
    # rejected with precise status/counter evidence.
    d.stage(0x76)
    d.mb(CMD_UPDATE_PREPARE, UPD_HDR)
    d.mb(CMD_UPDATE_PAYLOAD, 0)

    # Tampered committed payload at boot: rollback to slot A, floor stays
    # 0x76, rollback_count increments, BAD_HASH evidence with source=1.
    d.stage(0x77)
    d.mb(CMD_UPDATE_PREPARE, UPD_HDR)
    d.mb(CMD_UPDATE_PAYLOAD, 0)
    d.mb(CMD_UPDATE_VERIFY, 0)
    d.mb(CMD_UPDATE_COMMIT, 0)
    d.tamper_payload()
    d.fw()
    d.restore_payload()

    # Legacy A2c UPDATE_CHECK path remains intact after the new protocol:
    # stages v0x77 pending (0x05), active slot/version stay 0x76.
    d.stage(0x77)
    d.mb(CMD_UPDATE_CHECK, UPD_HDR)
    d.mb(CMD_BOOT_INFO, 0)
    d.mb(CMD_PING, 0x6750f7b5)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", DEFAULT_SIM))
    ap.add_argument("--max-cycles", default="30000000")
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

    out_dir = os.path.join(ROOT, "build", "fwpwr")
    os.makedirs(out_dir, exist_ok=True)
    image_path = os.path.join(out_dir, "fwpwr_zero.img")
    with open(image_path, "wb") as f:
        f.write(bytes(0x40000))
    d = build_script()
    script_path = os.path.join(out_dir, "fwpwr.script")
    with open(script_path, "w") as f:
        f.write("\n".join(d.lines) + "\n")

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
    if len(mbs) != len(d.expected_mb):
        sys.stderr.write(out)
        print(f"FAIL expected {len(d.expected_mb)} mailbox replies, got {len(mbs)}",
              file=sys.stderr)
        return 1
    for idx, (got, exp) in enumerate(zip(mbs, d.expected_mb)):
        if got != exp:
            sys.stderr.write(out)
            print(f"FAIL mailbox action {idx}: got op=0x{got[0]:x} "
                  f"arg=0x{got[1]:x} reply=0x{got[2]:08x} status=0x{got[3]:x}; "
                  f"expected op=0x{exp[0]:x} arg=0x{exp[1]:x} "
                  f"reply=0x{exp[2]:08x} status=0x{exp[3]:x}", file=sys.stderr)
            return 1

    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    refs = [int(a, 16) for a, _v in REG_RE.findall(out)]
    if len(vals) != len(d.expected_regs):
        sys.stderr.write(out)
        print(f"FAIL expected {len(d.expected_regs)} register reads, "
              f"got {len(vals)}", file=sys.stderr)
        return 1
    for idx, (addr, got, exp) in enumerate(zip(refs, vals, d.expected_regs)):
        if got != (exp & 0xFFFFFFFF):
            sys.stderr.write(out)
            print(f"FAIL register read {idx} addr=0x{addr:04x}: "
                  f"got 0x{got:08x} expected 0x{exp & 0xFFFFFFFF:08x}",
                  file=sys.stderr)
            return 1

    m = re.search(r"cycles=(\d+)", out)
    cycles = int(m.group(1)) if m else 0
    print(f"PASS fwpwr_rtl: cycles={cycles} actions={len(mbs)} "
          f"reads={len(vals)} active_ver=0x{d.model.slots[d.model.active_slot()].ver:02x} "
          f"floor=0x{d.model.floor:02x} accepted={d.model.accepted} "
          f"rejected={d.model.rejected} downgrade={d.model.downgrade} "
          f"rollback={d.model.rollback_count} boots={d.model.boot_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
