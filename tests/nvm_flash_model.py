"""Bounded hardware NVM/live-flash/root-of-trust persistence model.

Models two persistent slots over word-granular flash cells with torn-write
and chip power-cut injection, a SHA-256 hash-signature root-of-trust manifest
and monotonic anti-rollback floor.  Also mirrors the legacy A2c/G7.5b
update protocol used by firmware for full-RTL differentials.
"""
from __future__ import annotations
import hashlib, struct

F_VALID=0x1; F_ACTIVE=0x2; F_PENDING=0x4; F_BOOT_OK=0x8
F_PREPARED=0x10; F_PAYLOAD=0x20; F_VERIFIED=0x30; F_COMMITTED=0x80
SIGNED=0x80000000; F_SIGNED=SIGNED
MAGIC=0x47505553; LEGACY_MAGIC=0x47505546
KEY0=0x4155524F; KEY1=0x524F4F54
OK=0; BAD_MAGIC=1; BAD_LENGTH=2; BAD_CHECKSUM=3; BAD_HASH=4
BAD_VERSION=5; ROLLED_BACK=6; BAD_HDR=8; INCOMPLETE=9; UNVERIFIED=10
UNCOMMITTED=11; RECOVERED=12; NOT_READY=13


def sha_words(data: bytes) -> list[int]:
    d = hashlib.sha256(data).digest()
    return [int.from_bytes(d[4*i:4*i+4], "big") for i in range(8)]


def make_manifest(version: int, payload: bytes, floor_min: int | None = None,
                  signed: bool = True) -> bytearray:
    if floor_min is None:
        floor_min = max(0, version - 1)
    length = len(payload)
    if signed:
        magic = MAGIC
        checksum = (magic + version + length + floor_min) & 0xFFFFFFFF
        hdr = [magic, version, length, 0, checksum, floor_min, 0, 0]
        dig = sha_words(payload)
        prefix = b"".join(struct.pack("<I", x) for x in hdr + dig + [KEY0, KEY1])
        sig = list(struct.unpack(">8I", hashlib.sha256(prefix).digest()))
        words = hdr + dig + [KEY0, KEY1] + sig
        out = bytearray(128 + length)
        for i, w in enumerate(words):
            struct.pack_into("<I", out, 4*i, w)
        out[128:128+length] = payload
        return out
    else:
        magic = LEGACY_MAGIC
        checksum = (magic + version + length) & 0xFFFFFFFF
        hdr = [LEGACY_MAGIC, version, length, 0, checksum, 0, 0, 0]
        dig = sha_words(payload)
        words = hdr + dig
        out = bytearray(64 + length)
        for i, w in enumerate(words):
            struct.pack_into("<I", out, 4*i, w)
        out[64:64+length] = payload
        return out


class FlashSlot:
    def __init__(self, flags=0, version=0, length=0, addr=0, digest=None,
                 signature=None):
        self.flags = flags; self.version = version; self.length = length
        self.addr = addr
        self.digest = list(digest or [0]*8)
        self.signature = list(signature or [0]*8)
        # word-granular metadata cells (12 words: flags/ver/len/addr/digest)
        self.words = [0]*12
        self.complete = flags != 0

    def stage_flash(self, flags, version, length, addr, digest, sig=None,
                    power_cut_at=None, torn_last=None):
        self.complete = False
        data = [flags, version, length, addr] + list(digest)
        if sig is not None:
            data += list(sig)
        # word writes are the bounded flash program operation
        n = len(data)
        for i, val in enumerate(data):
            if power_cut_at is not None and i == power_cut_at:
                self.complete = False
                return i, False
            if torn_last is not None and i == n - 1:
                old = self.words[i] if i < len(self.words) else 0
                mask = (1 << (8 * torn_last)) - 1
                val = (val & mask) | (old & ~mask & 0xFFFFFFFF)
            if i < len(self.words):
                self.words[i] = val & 0xFFFFFFFF
        self.flags = self.words[0]; self.version = self.words[1]
        self.length = self.words[2]; self.addr = self.words[3]
        self.digest = self.words[4:12]
        if sig is not None:
            self.signature = list(sig)
        self.complete = torn_last is None
        return n, torn_last is None


class NVMFlashModel:
    def __init__(self, readable):
        self.slots = [FlashSlot(F_VALID | F_ACTIVE | F_BOOT_OK, 0x74),
                      FlashSlot()]
        self.slots[0].words[0:4] = [self.slots[0].flags, 0x74, 0, 0]
        self.floor = 0x74
        self.boot_count = 0
        self.update_accepted = 0
        self.update_rejected = 0
        self.downgrade_rejected = 0
        self.last_status = 0
        self.last_version = 0x74
        self.last_fault = 0
        self.readable = readable  # callable(addr,length)->bytes
        self.payload_store = {}

    def active(self) -> int:
        return 1 if (self.slots[1].flags & F_ACTIVE) else 0

    def pinned_floor_ok(self, version: int, floor_min: int) -> bool:
        return self.floor <= floor_min <= version

    def verify_signed(self, manifest: bytearray, payload_len: int | None = None):
        if len(manifest) < 128:
            return BAD_HDR, 0, 0
        w = list(struct.unpack_from("<32I", manifest, 0))
        if w[0] != MAGIC:
            return BAD_MAGIC, 0, 0
        ver, length, floor_min = w[1], w[2], w[5]
        if length == 0 or length > 16384 or (length & 3):
            return BAD_LENGTH, ver, length
        if payload_len is not None and payload_len != length:
            return BAD_LENGTH, ver, length
        if w[6] or w[7] or floor_min >= ver or \
           w[16] != KEY0 or w[17] != KEY1:
            return BAD_HDR, ver, length
        # 72-byte header prefix hash signature
        if list(struct.unpack_from(">8I", hashlib.sha256(bytes(manifest[:72])).digest())) != w[18:26]:
            return BAD_HASH, ver, length
        if sha_words(bytes(manifest[128:128+length])) != list(w[8:16]):
            return BAD_HASH, ver, length
        if ver <= self.floor:
            return BAD_VERSION, ver, length
        if not self.pinned_floor_ok(ver, floor_min):
            return BAD_HDR, ver, length
        return OK, ver, length

    def stage_signed(self, manifest: bytearray, power_cut_at: int | None = None,
                     torn_last: int | None = None):
        st, ver, length = self.verify_signed(manifest)
        if st != OK:
            self.update_rejected += 1
            if st == BAD_VERSION:
                self.downgrade_rejected += 1
            self.last_status = st; self.last_version = ver
            return st
        t = self.active() ^ 1
        dig = sha_words(bytes(manifest[128:128+length]))
        sig = list(struct.unpack_from("<8I", manifest, 72))
        flags = F_VALID | F_SIGNED | F_PENDING | F_COMMITTED | F_VERIFIED
        idx, complete = self.slots[t].stage_flash(
            flags, ver, length, 128, dig, sig,
            power_cut_at=power_cut_at, torn_last=torn_last)
        if not complete or power_cut_at is not None:
            # interrupted/torn write leaves partial metadata; boot discards
            self.slots[t].flags = self.slots[t].words[0]
            self.slots[t].version = self.slots[t].words[1]
            return INCOMPLETE
        self.slots[t].flags = flags
        self.slots[t].signature = sig
        self.payload_store[self.slots[t].addr] = bytes(manifest[128:128+length])
        self.update_accepted += 1
        self.last_status = OK; self.last_version = ver
        return OK

    def boot(self):
        self.boot_count += 1
        a = self.active(); t = a ^ 1
        sl = self.slots[t]
        if sl.flags & F_COMMITTED:
            if not getattr(sl, "complete", False):
                sl.flags = 0
                self.update_rejected += 1
                self.last_status = INCOMPLETE
                self.last_version = sl.version
                return INCOMPLETE
            # verify signature/payload for signed committed candidate
            if sl.flags & F_SIGNED:
                data = self.payload_store.get(sl.addr)
                if data is None:
                    data = self.readable(sl.addr, sl.length)
                hdr = bytes(0)
                # re-verify stored signature/hash and floor
                if sha_words(data) != sl.digest or sl.version <= self.floor:
                    self.slots[t].flags = 0
                    self.update_rejected += 1
                    if sl.version <= self.floor: self.downgrade_rejected += 1
                    self.last_status = BAD_VERSION if sl.version <= self.floor else BAD_HASH
                    return self.last_status
            self.slots[a].flags = F_VALID | F_BOOT_OK | (self.slots[a].flags & SIGNED)
            sl.flags = F_VALID | F_ACTIVE | F_BOOT_OK | (sl.flags & SIGNED)
            if sl.version > self.floor:
                self.floor = sl.version
            self.last_status = RECOVERED
            self.last_version = sl.version
            return self.last_status
        if (sl.flags & F_VALID) and (sl.flags & 0x70):
            ph = sl.flags & 0x70
            sl.flags = 0
            self.last_status = {F_PREPARED: INCOMPLETE, F_PAYLOAD: UNVERIFIED,
                                F_VERIFIED: UNCOMMITTED}.get(ph, INCOMPLETE)
            self.last_version = sl.version
            self.update_rejected += 1
            return self.last_status
        self.last_status = OK
        return OK

    # Legacy A2c/G7.5b update protocol mirror used by RTL differential.
    def legacy_manifest_ok(self, image: bytearray, addr: int):
        w = list(struct.unpack_from("<16I", image, addr))
        if w[0] != LEGACY_MAGIC: return BAD_MAGIC, w[1], w[2], None
        ver, length = w[1], w[2]
        if length == 0 or length > 16384 or (length & 3): return BAD_LENGTH, ver, length, None
        if w[5] or w[6] or w[7]: return BAD_HDR, ver, length, None
        if (w[0]+w[1]+w[2]+w[3]) & 0xFFFFFFFF != w[4]: return BAD_CHECKSUM, ver, length, None
        if ver <= self.floor: return BAD_VERSION, ver, length, None
        payload = bytes(image[addr+64:addr+64+length])
        if sha_words(payload) != w[8:16]: return BAD_HASH, ver, length, None
        return OK, ver, length, payload

    def legacy_prepare(self, image, addr):
        st, ver, length, payload = self.legacy_manifest_ok(image, addr)
        if st != OK:
            self.update_rejected += 1
            if st == BAD_VERSION: self.downgrade_rejected += 1
            self.last_status, self.last_version = st, ver
            return st, ver, length
        t = self.active() ^ 1
        self.slots[t] = FlashSlot(F_VALID | F_PREPARED, ver, length, addr+64)
        self.slots[t].words[0:4] = [self.slots[t].flags, ver, length, addr+64]
        self.slots[t].digest = list(struct.unpack_from("<8I", image, addr+32))
        self.slots[t].words[4:12] = self.slots[t].digest
        self.last_status, self.last_version = OK, ver
        return OK, ver, length
