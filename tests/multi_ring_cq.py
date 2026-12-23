"""Independent reference model for the G7.4b scatter-gather multi-ring CQ DMA.

Mirrors the ProtectedDoorbell CQ window contract (0x2b40..0x2b7f) used by
tests/test_multi_ring_cq.py and tests/run_cq_sg_sim.py.
"""
from __future__ import annotations
import struct

BASE = 0x2B40
CAP = 0x2B40
CTL = 0x2B44
STATUS = 0x2B48
FAULTS = 0x2B4C
LAST_FAULT = 0x2B50
FAULT_ADDR_LO = 0x2B54
FAULT_ADDR_HI = 0x2B58
FAULT_DATA = 0x2B5C
RING_SEL = 0x2B60
RING_BASE_LO = 0x2B64
RING_BASE_HI = 0x2B68
RING_CFG = 0x2B6C
RING_STATE = 0x2B70
SG_ADDR_LO = 0x2B74
SG_ADDR_HI = 0x2B78
SG_CTL = 0x2B7C
END = 0x2B80
CAP_VALUE = 0x00108401
LIMIT = 0x10000000


def pow2(v: int) -> bool:
    return v > 0 and (v & (v - 1)) == 0


class MultiRingCqModel:
    def __init__(self, mem: bytearray | None = None):
        self.mem = mem if mem is not None else bytearray(0x100000)
        self.clear_all()

    def clear_all(self):
        self.enable = False
        self.irq_enable = False
        self.fault_latched = False
        self.faults = 0
        self.last_fault = 0
        self.fault_addr = 0
        self.fault_data = 0
        self.ring_sel = 0
        self.base = [0] * 4
        self.base_hi = [0] * 4
        self.cfg = [0] * 4
        self.tail = [0] * 4
        self.count = [0] * 4
        self.full = [False] * 4
        self.irq = [False] * 4
        self.sg_addr_lo = 0
        self.sg_addr_hi = 0
        self.submitted = 0
        self.last_latency = 0
        self.done = False
        self.aborted = False
        self.last_ring = 0
        self.last_ring_valid = False

    def rd32(self, a):
        return struct.unpack_from("<I", self.mem, a)[0]

    def wr32(self, a, v):
        struct.pack_into("<I", self.mem, a, v & 0xFFFFFFFF)

    def fault(self, code, source, ring, detail, addr, data):
        self.faults = (self.faults + 1) & 0xFFFFFFFF
        self.fault_latched = True
        self.last_fault = (((detail & 0xFF) << 24) | ((ring & 0xFF) << 16) |
                           ((source & 0xFF) << 8) | (code & 0xFF))
        self.fault_addr = addr & ((1 << 40) - 1)
        self.fault_data = data & 0xFFFFFFFF

    def stop(self):
        self.done = False
        self.aborted = False

    def status_word(self):
        irq_mask = sum((1 << i) for i in range(4) if self.irq[i])
        full_mask = sum((1 << i) for i in range(4) if self.full[i])
        any_irq = 1 if irq_mask else 0
        return ((1 if self.enable else 0) |
                ((1 if self.fault_latched else 0) << 2) |
                (any_irq << 3) | ((1 if self.done else 0) << 4) |
                ((1 if self.aborted else 0) << 5) | (irq_mask << 8) |
                (full_mask << 12) | ((self.last_ring & 3) << 16) |
                ((1 if self.last_ring_valid else 0) << 20))

    def read(self, addr):
        s = self.ring_sel
        table = {
            CAP: CAP_VALUE,
            CTL: ((1 if self.irq_enable else 0) << 1) | (1 if self.enable else 0),
            STATUS: self.status_word(),
            FAULTS: self.faults,
            LAST_FAULT: self.last_fault,
            FAULT_ADDR_LO: self.fault_addr & 0xFFFFFFFF,
            FAULT_ADDR_HI: (self.fault_addr >> 32) & 0xFFFFFFFF,
            FAULT_DATA: self.fault_data,
            RING_SEL: s,
            RING_BASE_LO: self.base[s],
            RING_BASE_HI: self.base_hi[s],
            RING_CFG: self.cfg[s],
            RING_STATE: ((self.count[s] & 0xFFFF) << 16) |
                        (self.tail[s] & 0xFFFF),
            SG_ADDR_LO: self.sg_addr_lo,
            SG_ADDR_HI: self.sg_addr_hi,
            SG_CTL: ((self.last_latency & 0xFFFF) << 16) |
                    (self.submitted & 0xFFFF),
        }
        return table.get(addr, 0) & 0xFFFFFFFF

    def ring_cfg_ok(self, r):
        base = self.base[r]
        size = self.cfg[r]
        return (self.base_hi[r] == 0 and base != 0 and (base & 63) == 0 and
                64 <= size <= 65536 and pow2(size) and base + size <= LIMIT)

    def submit(self, cnt):
        if not self.enable:
            self.fault(8, 0, 0, 0, self.sg_addr_lo, 0)
            return
        if self.fault_latched:
            self.fault(11, 0, 0, 0, self.sg_addr_lo, 0)
            return
        if (self.sg_addr_hi != 0 or (self.sg_addr_lo & 31) != 0 or
                self.sg_addr_lo + cnt * 32 > LIMIT):
            self.fault(3, 2, 0, 0, self.sg_addr_lo, cnt)
            return
        self.done = False
        self.aborted = False
        self.submitted = (self.submitted + cnt) & 0xFFFF
        self.last_latency = 0
        for e in range(cnt):
            ea = self.sg_addr_lo + e * 32
            w = [self.rd32(ea + 4 * i) for i in range(8)]
            ring = w[0] & 3
            words = (w[0] >> 8) & 0xFF
            flags = (w[0] >> 16) & 0x3
            bad = ((w[0] & 0xFC) != 0 or (w[0] >> 18) != 0 or w[1] != 0 or
                   w[3] != 0 or any(w[i] != 0 for i in range(4, 8)) or
                   words == 0 or words > 8)
            if bad:
                self.fault(4, 2, ring, e, w[2], w[0])
                self.stop()
                return
            if not self.ring_cfg_ok(ring):
                self.fault(2, 1, ring, e, self.base[ring], self.cfg[ring])
                self.stop()
                return
            src = w[2] | (w[3] << 32)
            if (src & 3) != 0 or src >= LIMIT or src + words * 4 > LIMIT:
                self.fault(5, 2, ring, e, src, w[2])
                self.stop()
                return
            need = words * 4
            if self.tail[ring] + need > self.cfg[ring]:
                self.full[ring] = True
                self.fault(6, 1, ring, e, self.base[ring] + self.tail[ring],
                           need)
                self.stop()
                return
            for i in range(words):
                self.wr32(self.base[ring] + self.tail[ring] + 4 * i,
                          self.rd32(src + 4 * i))
            self.tail[ring] += need
            self.count[ring] = (self.count[ring] + 1) & 0xFFFF
            if flags & 1:
                self.irq[ring] = True
            self.last_ring = ring
            self.last_ring_valid = True
            self.last_latency = need + 8
            if flags & 2:
                self.aborted = True
                return
        self.done = True

    def write(self, addr, value):
        w = value & 0xFFFFFFFF
        if addr == CTL:
            if (w >> 8) != 0:
                self.fault(1, 0, 0, 0, 0, w)
                return
            if w & 0x80:
                self.clear_all()
                return
            sel = self.ring_sel
            if w & 0x20:
                self.tail[sel] = 0
                self.count[sel] = 0
                self.full[sel] = False
                self.irq[sel] = False
            if w & 0x40:
                self.tail = [0] * 4
                self.count = [0] * 4
                self.full = [False] * 4
                self.irq = [False] * 4
            self.enable = bool(w & 1)
            self.irq_enable = bool(w & 2)
            if w & 0x4:
                self.fault_latched = False
                self.last_fault = 0
                self.fault_addr = 0
                self.fault_data = 0
            if w & 0x8:
                self.irq = [False] * 4
        elif addr == RING_SEL:
            if (w >> 2) != 0:
                self.fault(1, 0, 0, 0, 0, w)
            else:
                self.ring_sel = w & 3
        elif addr == RING_BASE_LO:
            self.base[self.ring_sel] = w
        elif addr == RING_BASE_HI:
            self.base_hi[self.ring_sel] = w
        elif addr == RING_CFG:
            self.cfg[self.ring_sel] = w
        elif addr == SG_ADDR_LO:
            self.sg_addr_lo = w
        elif addr == SG_ADDR_HI:
            self.sg_addr_hi = w
        elif addr == SG_CTL:
            cnt = w & 0x1F
            if (w >> 5) != 0:
                self.fault(1, 0, 0, 0, self.sg_addr_lo, w)
            elif cnt == 0 or cnt > 16:
                self.fault(3, 2, 0, 0, self.sg_addr_lo, w)
            else:
                self.submit(cnt)
