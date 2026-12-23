#!/usr/bin/env python3
"""Deterministic NVM/live-flash/root-of-trust persistence model (G7 closure).

This is an *independent* software model of the bounded two-slot,
SHA-256-verified update protocol used by ``sw/gpu-fw``.  It models:

* a byte-addressed non-volatile store with explicit per-write application so
  a power cut can stop after any 32-bit word write, and a 32-bit register
  write can be torn at 1..3 byte boundaries;
* two firmware slots (flags/version/length/address/SHA-256 digest), a
  monotonic rollback floor and update/rollback counters;
* PREPARE -> PAYLOAD -> VERIFY -> COMMIT -> ACTIVATE transitions with the
  single-word COMMITTED journal marker as the activation point;
* boot recovery: a committed candidate is re-hashed and completed (floor
  persisted); an uncommitted verified/candidate phase is discarded loudly;
  a corrupt committed candidate rolls back to the previous bootable slot
  without lowering the floor.

Honest limits (also documented in docs/06-verification.md): this is a
deterministic storage/protocol model, not a flash-cell/wear/ECC/analog
brownout/power-rail model, has no hardware fuse/key storage or asymmetric
signature (integrity is SHA-256 only), and the RTL persistent A2C registers
implement the journal word as an atomic 32-bit register write rather than a
flash page program.
"""
from __future__ import annotations

import hashlib
import struct

MAGIC = 0x47505546
OK = 0
BAD_MAGIC = 1
BAD_LENGTH = 2
BAD_CHECKSUM = 3
BAD_HASH = 4
BAD_VERSION = 5
BAD_HDR = 8
INCOMPLETE = 9
UNVERIFIED = 10
UNCOMMITTED = 11
RECOVERED = 12
NO_ROLLBACK_SLOT = 13

F_VALID = 0x01
F_ACTIVE = 0x02
F_PENDING = 0x04
F_BOOT_OK = 0x08
F_PREPARED = 0x10
F_PAYLOAD = 0x20
F_VERIFIED = 0x30
F_COMMITTED = 0x80
F_PHASE_MASK = 0x70

SLOT_FLAGS = 0
SLOT_VER = 1
SLOT_LEN = 2
SLOT_ADDR = 3
SLOT_HASH = 4
SLOT_WORDS = 12

STORE_BYTES = 0x4000
S0_BASE = 0x100
S1_BASE = 0x200
FLOOR_ADDR = 0x300
ROLLBACK_COUNT_ADDR = 0x304
ACCEPTED_ADDR = 0x308
REJECTED_ADDR = 0x30C
DOWNGRADE_ADDR = 0x310
LAST_STATUS_ADDR = 0x314
LAST_VERSION_ADDR = 0x318
LAST_FAULT_ADDR = 0x31C
BOOT_COUNT_ADDR = 0x320
HEAP_BASE = 0x1000
MAX_IMAGE = 0x1000


def sha_words(data: bytes) -> list[int]:
    d = hashlib.sha256(data).digest()
    return [int.from_bytes(d[4 * i:4 * i + 4], "big") for i in range(8)]


def pack_header(version: int, payload_len: int, digest: list[int],
                entry: int = 0) -> list[int]:
    words = [MAGIC, version & 0xFFFFFFFF, payload_len & 0xFFFFFFFF,
             entry & 0xFFFFFFFF,
             (MAGIC + version + payload_len + entry) & 0xFFFFFFFF,
             0, 0, 0]
    return words + [h & 0xFFFFFFFF for h in digest]


class FlashStorage:
    """Byte-addressed NVM store with atomic or partially torn word writes."""

    def __init__(self):
        self.mem = bytearray(b"\xff" * STORE_BYTES)
        self.writes = 0

    def write_word(self, addr: int, value: int, torn_bytes: int | None = None):
        """Program one 32-bit word; torn_bytes=0..4 applies only that many
        low-order bytes (torn_bytes=None/4 = whole word)."""
        if addr < 0 or addr + 4 > STORE_BYTES or (addr & 3) != 0:
            raise ValueError("unaligned/out-of-range flash write")
        raw = struct.pack("<I", value & 0xFFFFFFFF)
        n = 4 if torn_bytes is None else max(0, min(4, torn_bytes))
        # Persistent A2C storage is word-addressed; a normal write replaces
        # the word, while a torn write updates only the first ``n`` bytes.
        for i in range(n):
            self.mem[addr + i] = raw[i]
        self.writes += 1

    def write_words(self, writes: list[tuple[int, int]],
                    cut_at: int | None = None,
                    torn_last: int | None = None):
        for idx, (addr, value) in enumerate(writes):
            if cut_at is not None and idx >= cut_at:
                break
            torn = torn_last if (cut_at is not None and idx == cut_at - 1
                                 and torn_last is not None) else None
            self.write_word(addr, value, torn)

    def read_word(self, addr: int) -> int:
        return struct.unpack_from("<I", self.mem, addr)[0]

    def read_bytes(self, addr: int, length: int) -> bytes:
        return bytes(self.mem[addr:addr + length])


class Slot:
    def __init__(self, flags=0, ver=0, length=0, addr=0, digest=None):
        self.flags = flags
        self.ver = ver
        self.length = length
        self.addr = addr
        self.hash = list(digest or [0] * 8)

    @classmethod
    def from_flash(cls, flash: FlashStorage, base: int) -> "Slot":
        w = [flash.read_word(base + 4 * i) for i in range(SLOT_WORDS)]
        return cls(w[0], w[1], w[2], w[3], w[4:12])

    def writes(self, base: int, mask_flags=None) -> list[tuple[int, int]]:
        out = [(base + 4 * SLOT_FLAGS, self.flags)]
        out += [(base + 4 * SLOT_VER, self.ver)]
        out += [(base + 4 * SLOT_LEN, self.length)]
        out += [(base + 4 * SLOT_ADDR, self.addr)]
        for i, h in enumerate(self.hash):
            out.append((base + 4 * (SLOT_HASH + i), h))
        return out


class NvmUpdateModel:
    """Independent reference model for the two-slot update/root-of-trust flow."""

    def __init__(self):
        self.flash = FlashStorage()
        # Initial image v0x74 active in slot 0; payload in flash heap.
        self.image = bytearray(b"\x00\x00\x00\x00")
        payload_addr = HEAP_BASE
        self.flash.mem[payload_addr:payload_addr + 4] = self.image
        digest = sha_words(bytes(self.image))
        s0 = Slot(F_VALID | F_ACTIVE | F_BOOT_OK, 0x74, 4, payload_addr,
                  digest)
        s1 = Slot()
        for addr, val in s0.writes(S0_BASE):
            self.flash.write_word(addr, val)
        for addr, val in s1.writes(S1_BASE):
            self.flash.write_word(addr, val)
        self.flash.write_word(FLOOR_ADDR, 0x74)
        for addr in (ROLLBACK_COUNT_ADDR, ACCEPTED_ADDR, REJECTED_ADDR,
                     DOWNGRADE_ADDR, LAST_STATUS_ADDR, LAST_VERSION_ADDR,
                     LAST_FAULT_ADDR):
            self.flash.write_word(addr, 0)
        self.flash.write_word(BOOT_COUNT_ADDR, 1)
        self.boot()
        self.boot_count = 1

    def slots(self):
        return [Slot.from_flash(self.flash, S0_BASE),
                Slot.from_flash(self.flash, S1_BASE)]

    def active_slot(self) -> int:
        s0, s1 = self.slots()
        return 1 if (s1.flags & F_ACTIVE) else 0

    def floor(self) -> int:
        return self.flash.read_word(FLOOR_ADDR)

    def _set_word(self, addr: int, value: int):
        self.flash.write_word(addr, value & 0xFFFFFFFF)

    def _bump(self, addr: int):
        self._set_word(addr, (self.flash.read_word(addr) + 1) & 0xFFFFFFFF)

    def _boot_fault(self, status: int, slot: int, source: int, version: int):
        self._set_word(LAST_STATUS_ADDR, status)
        self._set_word(LAST_VERSION_ADDR, version)
        self._set_word(LAST_FAULT_ADDR, (source << 16) | (slot << 8) | status)

    def _header(self, header_addr: int):
        w = [self.flash.read_word(header_addr + 4 * i) for i in range(16)]
        ver, length = w[1], w[2]
        if w[0] != MAGIC:
            return BAD_MAGIC, ver, length, None
        if length == 0 or length > MAX_IMAGE or (length & 3):
            return BAD_LENGTH, ver, length, None
        if w[5] or w[6] or w[7]:
            return BAD_HDR, ver, length, None
        if ((w[0] + w[1] + w[2] + w[3]) & 0xFFFFFFFF) != w[4]:
            return BAD_CHECKSUM, ver, length, None
        if ver <= self.floor():
            return BAD_VERSION, ver, length, None
        return OK, ver, length, w[8:16]

    def _hash_slot(self, slot: Slot) -> int:
        if slot.addr < HEAP_BASE or slot.addr + slot.length > STORE_BYTES:
            return BAD_HASH
        payload = self.flash.read_bytes(slot.addr, slot.length)
        return OK if sha_words(payload) == slot.hash else BAD_HASH

    def _check_slot(self, slot: Slot, allow_equal: bool) -> int:
        if not (slot.flags & F_VALID) or slot.length == 0 or \
                slot.length > MAX_IMAGE or (slot.length & 3) or \
                slot.addr < HEAP_BASE or slot.addr >= STORE_BYTES:
            return BAD_LENGTH
        if allow_equal:
            if slot.ver < self.floor():
                return BAD_VERSION
        elif slot.ver <= self.floor():
            return BAD_VERSION
        return self._hash_slot(slot)

    def _reject_update(self, status: int, slot: int, version: int, length: int):
        self._bump(REJECTED_ADDR)
        if status == BAD_VERSION:
            self._bump(DOWNGRADE_ADDR)
        self._boot_fault(status, slot, 1, version)
        return status

    def _reply(self, slot_idx: int, version: int, length: int, status: int):
        if status != OK:
            self._bump(REJECTED_ADDR)
            if status == BAD_VERSION:
                self._bump(DOWNGRADE_ADDR)
        self._boot_fault(status, slot_idx, 1, version)
        return status

    def prepare(self, header_addr: int, cut_at: int | None = None,
                torn_last: int | None = None):
        """PREPARE candidate into inactive slot; returns (status, writes)."""
        st, ver, length, digest = self._header(header_addr)
        active = self.active_slot()
        target = active ^ 1
        base = S1_BASE if target else S0_BASE
        if st != OK:
            return self._reply(target, ver, length, st), []
        payload_addr = header_addr + 64
        slot = Slot(F_VALID | F_PREPARED, ver, length, payload_addr, digest)
        writes = slot.writes(base)
        writes.append((ACCEPTED_ADDR, (self.flash.read_word(ACCEPTED_ADDR) + 1)
                       & 0xFFFFFFFF))
        writes.append((LAST_STATUS_ADDR, 0))
        writes.append((LAST_VERSION_ADDR, ver))
        writes.append((LAST_FAULT_ADDR, (1 << 16) | (target << 8)))
        self.flash.write_words(writes, cut_at, torn_last)
        return OK, writes

    def payload(self, cut_at: int | None = None, torn_last: int | None = None):
        active = self.active_slot()
        target = active ^ 1
        base = S1_BASE if target else S0_BASE
        slot = Slot.from_flash(self.flash, base)
        if slot.flags != (F_VALID | F_PREPARED):
            return self._reply(target, slot.ver, slot.length, UNCOMMITTED), []
        slot.flags = F_VALID | F_PAYLOAD
        writes = [(base + 4 * SLOT_FLAGS, slot.flags)]
        self.flash.write_words(writes, cut_at, torn_last)
        return OK, writes

    def verify(self, cut_at: int | None = None, torn_last: int | None = None):
        active = self.active_slot()
        target = active ^ 1
        base = S1_BASE if target else S0_BASE
        slot = Slot.from_flash(self.flash, base)
        if slot.flags != (F_VALID | F_PAYLOAD):
            return self._reply(target, slot.ver, slot.length, UNCOMMITTED), []
        st = self._check_slot(slot, allow_equal=False)
        if st != OK:
            writes = [(base + 4 * SLOT_FLAGS, 0)]
            self.flash.write_words(writes, cut_at, torn_last)
            return self._reply(target, slot.ver, slot.length, st), writes
        writes = [(base + 4 * SLOT_FLAGS, F_VALID | F_VERIFIED)]
        self.flash.write_words(writes, cut_at, torn_last)
        return OK, writes

    def commit(self, cut_at: int | None = None, torn_last: int | None = None):
        active = self.active_slot()
        target = active ^ 1
        base = S1_BASE if target else S0_BASE
        slot = Slot.from_flash(self.flash, base)
        if slot.flags != (F_VALID | F_VERIFIED):
            return self._reply(target, slot.ver, slot.length, UNCOMMITTED), []
        st = self._check_slot(slot, allow_equal=False)
        if st != OK:
            writes = [(base + 4 * SLOT_FLAGS, 0)]
            self.flash.write_words(writes, cut_at, torn_last)
            return self._reply(target, slot.ver, slot.length, st), writes
        # Commit is the single-word journal marker (atomic register write in RTL).
        writes = [(base + 4 * SLOT_FLAGS,
                   F_VALID | F_PENDING | F_VERIFIED | F_COMMITTED)]
        self.flash.write_words(writes, cut_at, torn_last)
        return OK, writes

    def activate(self, cut_at: int | None = None):
        active = self.active_slot()
        target = active ^ 1
        base = S1_BASE if target else S0_BASE
        other = S0_BASE if target else S1_BASE
        slot = Slot.from_flash(self.flash, base)
        if not (slot.flags & F_VALID) or not (slot.flags & F_COMMITTED):
            return self._reply(target, slot.ver, slot.length, UNCOMMITTED), []
        st = self._check_slot(slot, allow_equal=False)
        if st != OK:
            self._set_word(base + 4 * SLOT_FLAGS, 0)
            self._bump(ROLLBACK_COUNT_ADDR)
            return self._reply(target, slot.ver, slot.length, st), []
        old = Slot.from_flash(self.flash, other)
        old.flags = F_VALID | F_BOOT_OK
        new = Slot(slot.flags, slot.ver, slot.length, slot.addr, slot.hash)
        new.flags = F_VALID | F_ACTIVE | F_BOOT_OK
        writes = new.writes(base) + old.writes(other)
        if slot.ver > self.floor():
            writes.append((FLOOR_ADDR, slot.ver))
        self.flash.write_words(writes, cut_at)
        return OK, writes

    def boot(self):
        """Boot recovery from persistent flash only. Returns status code."""
        s0, s1 = self.slots()
        cur = 1 if (s1.flags & F_ACTIVE) else 0
        p = None
        kind = 0
        if s0.flags & F_COMMITTED:
            p, kind = 0, 2
        elif s1.flags & F_COMMITTED:
            p, kind = 1, 2
        elif s0.flags & F_PENDING:
            p, kind = 0, 1
        elif s1.flags & F_PENDING:
            p, kind = 1, 1
        if p is None:
            # Discard an uncommitted prepared/payload/verified phase loudly.
            t = cur ^ 1
            cand = self.slots()[t]
            ph = cand.flags & F_PHASE_MASK
            if ph and (cand.flags & F_VALID):
                status = BAD_HDR if (ph >> 4) == 0 else 8 + (ph >> 4)
                self._set_word((S1_BASE if t else S0_BASE) + 4 * SLOT_FLAGS, 0)
                self._boot_fault(status, t, 2, cand.ver)
                self._bump(BOOT_COUNT_ADDR)
                return status
            self._boot_fault(OK, cur, 2, self.slots()[cur].ver)
            self._bump(BOOT_COUNT_ADDR)
            return OK
        cand = self.slots()[p]
        other = p ^ 1
        st = self._check_slot(cand, allow_equal=(kind == 2))
        if st == OK:
            if kind == 2:
                old = self.slots()[other]
                old.flags = F_VALID | F_BOOT_OK
                new = Slot(F_VALID | F_ACTIVE | F_BOOT_OK, cand.ver,
                           cand.length, cand.addr, cand.hash)
                for addr, val in new.writes(S1_BASE if p else S0_BASE):
                    self._set_word(addr, val)
                for addr, val in old.writes(S1_BASE if other else S0_BASE):
                    self._set_word(addr, val)
                if cand.ver > self.floor():
                    self._set_word(FLOOR_ADDR, cand.ver)
                self._boot_fault(RECOVERED, p, 2, cand.ver)
                self._bump(BOOT_COUNT_ADDR)
                return RECOVERED
            # Legacy pending A2c slot (not part of the live-update journal).
            other_slot = self.slots()[other]
            other_slot.flags &= ~F_ACTIVE
            for addr, val in other_slot.writes(
                    S1_BASE if other else S0_BASE):
                self._set_word(addr, val)
            cand.flags = (cand.flags | F_ACTIVE | F_BOOT_OK) & ~F_PENDING
            for addr, val in cand.writes(S1_BASE if p else S0_BASE):
                self._set_word(addr, val)
            if cand.ver > self.floor():
                self._set_word(FLOOR_ADDR, cand.ver)
            self._boot_fault(OK, p, 2, cand.ver)
            self._bump(BOOT_COUNT_ADDR)
            return OK
        # Corrupt committed candidate: discard and restore the prior slot.
        self._set_word((S1_BASE if p else S0_BASE) + 4 * SLOT_FLAGS, 0)
        restored = Slot(F_VALID | F_ACTIVE | F_BOOT_OK, self.slots()[other].ver,
                        self.slots()[other].length, self.slots()[other].addr,
                        self.slots()[other].hash)
        for addr, val in restored.writes(S1_BASE if other else S0_BASE):
            self._set_word(addr, val)
        self._bump(ROLLBACK_COUNT_ADDR)
        self._boot_fault(st, p, 2, cand.ver)
        self._bump(BOOT_COUNT_ADDR)
        return st

    def rollback(self):
        active = self.active_slot()
        other = active ^ 1
        cand = self.slots()[other]
        if not (cand.flags & F_VALID) or not (cand.flags & F_BOOT_OK):
            self._boot_fault(NO_ROLLBACK_SLOT, other, 2,
                             self.slots()[active].ver)
            return NO_ROLLBACK_SLOT
        cur = self.slots()[active]
        cur.flags &= ~(F_ACTIVE | F_BOOT_OK)
        cand.flags |= F_ACTIVE | F_BOOT_OK | F_VALID
        cand.flags &= ~F_PENDING
        for addr, val in cur.writes(S1_BASE if active else S0_BASE):
            self._set_word(addr, val)
        for addr, val in cand.writes(S1_BASE if other else S0_BASE):
            self._set_word(addr, val)
        self._bump(ROLLBACK_COUNT_ADDR)
        self._boot_fault(RECOVERED, other, 2, cand.ver)
        return RECOVERED
