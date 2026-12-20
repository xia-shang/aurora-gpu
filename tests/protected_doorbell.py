"""Independent reference model for the A2h protected doorbell/MSI engine.

The model mirrors the documented register contract in
``docs/11-gpu-mcu.md`` §3.1i/§4.17 and ``docs/cp-abi.md`` §9.16 so the
Python unit suite and the full-RTL directed script can compare register and
device-memory results against one deterministic description.
"""
from __future__ import annotations

import struct

BASE = 0x24E0
CAP = 0x24E0
CTL = 0x24E4
STATUS = 0x24E8
FAULTS = 0x24EC
LAST_FAULT = 0x24F0
FAULT_ADDR_LO = 0x24F4
FAULT_ADDR_HI = 0x24F8
FAULT_DATA = 0x24FC
Q_SEL = 0x2500
Q_BASE_LO = 0x2504
Q_SIZE = 0x2508
Q_OWNER = 0x250C
Q_ATTR = 0x2510
Q_ARM = 0x2514
Q_STATE = 0x2518
DB_RING = 0x251C
DB_ACCEPTED = 0x2520
MSI_ADDR_LO = 0x2524
MSI_ADDR_HI = 0x2528
MSI_DATA = 0x252C
MSI_MASK = 0x2530
MSI_PENDING = 0x2534
MSI_ACK = 0x2538
MSI_DELIVERED = 0x253C
END = 0x2540

CAP_VALUE = 0x00070801
NUM_QUEUES = 8
MIN_RING_BYTES = 64
MAX_RING_BYTES = 64 * 1024
MAX_MSI_ADDRESS = 0x10000000
ADDR_BITS = 40
ADDR_LIMIT = 1 << ADDR_BITS
ADDR_MASK = ADDR_LIMIT - 1

FAULT_DOORBELL_DISABLED = 0x61
FAULT_BAD_QUEUE = 0x62
FAULT_NOT_ARMED = 0x63
FAULT_STALE_GENERATION = 0x64
FAULT_OWNER_MISMATCH = 0x65
FAULT_BAD_TAIL = 0x66
FAULT_QUEUE_CONFIG = 0x67
FAULT_MSI_CONFIG = 0x68

SOURCE_DOORBELL = 0
SOURCE_QUEUE = 1
SOURCE_MSI = 2

REASON_DISABLED = 1
REASON_BAD_QUEUE = 2
REASON_NOT_ARMED = 3
REASON_STALE_GENERATION = 4
REASON_OWNER_MISMATCH = 5
REASON_BAD_TAIL = 6

CFG_BAD_SELECTOR = 1
CFG_RESERVED_BITS = 2
CFG_LOCKED_ARMED = 3
CFG_BAD_BASE = 4
CFG_BAD_SIZE = 5
CFG_BAD_ENGINE = 6
CFG_BAD_OWNER = 7
CFG_BAD_ARM_BITS = 8
CFG_ALREADY_ARMED = 9

MSI_RESERVED_BITS = 1
MSI_BAD_ADDRESS = 2
MSI_BUSY = 3
MSI_ENABLE_WITHOUT_ADDRESS = 4

DOORBELL_EVENT = 1
FAULT_IRQ_EVENT = 2


def _pow2(v: int) -> bool:
    return v != 0 and (v & (v - 1)) == 0


class ProtectedDoorbellModel:
    """Synchronous model with an explicit ``settle()`` for queued MSI writes."""

    def __init__(self, mem: bytearray | None = None):
        self.mem = mem if mem is not None else bytearray(0x80000)
        self.clear_all()

    def clear_all(self) -> None:
        self.enable_doorbell = False
        self.enable_msi = False
        self.fault_latched = False
        self.faults = 0
        self.last_fault = 0
        self.fault_addr = 0
        self.fault_data = 0
        self.qsel = 0
        self.qbase = [0] * NUM_QUEUES
        self.qsize = [0] * NUM_QUEUES
        self.qowner = [0] * NUM_QUEUES
        self.qengine = [0] * NUM_QUEUES
        self.qarmed = [False] * NUM_QUEUES
        self.qgen = [0] * NUM_QUEUES
        self.qtail = [0] * NUM_QUEUES
        self.qtail_valid = [False] * NUM_QUEUES
        self.qlast_reason = [0] * NUM_QUEUES
        self.db_accepted = 0
        self.msi_addr_lo = 0
        self.msi_addr_hi = 0
        self.msi_data = 0
        self.msi_mask = 3
        self.msi_pending = 0
        self.msi_sent = 0
        self.msi_delivered = 0
        self.busy = False
        self.active_mask = 0
        self.active_addr = 0
        self.active_data = 0
        self.writes: list[tuple[int, int]] = []

    # -------------------------------------------------------------- memory
    def write_word(self, addr: int, value: int) -> None:
        struct.pack_into("<I", self.mem, addr, value & 0xFFFFFFFF)

    def read_word(self, addr: int) -> int:
        return struct.unpack_from("<I", self.mem, addr)[0]

    def _msi_addr_valid(self) -> bool:
        return (self.msi_addr_hi == 0 and self.msi_addr_lo != 0 and
                (self.msi_addr_lo & 3) == 0 and
                self.msi_addr_lo < MAX_MSI_ADDRESS)

    def _eligible(self) -> int:
        return self.msi_pending & (~self.msi_mask & 3) & (~self.msi_sent & 3)

    def _maybe_start(self) -> None:
        if self.busy or not self.enable_msi or not self._msi_addr_valid():
            return
        eligible = self._eligible()
        if not eligible:
            return
        self.active_mask = 1 if (eligible & 1) else 2
        self.active_addr = self.msi_addr_lo
        self.active_data = self.msi_data
        self.busy = True

    def settle(self) -> None:
        """Complete queued message writes (bounded one write per pending bit)."""
        guard = 0
        while self.busy:
            guard += 1
            if guard > 4:
                raise RuntimeError("protected doorbell MSI settle loop")
            self.write_word(self.active_addr, self.active_data)
            self.writes.append((self.active_addr, self.active_data))
            self.msi_delivered = (self.msi_delivered + 1) & 0xFFFFFFFF
            self.msi_sent |= self.active_mask
            self.busy = False
            self.active_mask = 0
            self._maybe_start()

    def ext_irq_rise(self) -> None:
        self.msi_pending |= FAULT_IRQ_EVENT
        self._maybe_start()

    # -------------------------------------------------------------- faults
    def _raise_fault(self, code: int, source: int, qid: int, detail: int,
                     addr: int, data: int) -> None:
        self.faults = (self.faults + 1) & 0xFFFFFFFF
        self.fault_latched = True
        self.last_fault = ((detail & 0xFF) << 24 | (qid & 0xFF) << 16 |
                           (source & 0xFF) << 8 | (code & 0xFF))
        self.fault_addr = addr & ADDR_MASK
        self.fault_data = data & 0xFFFFFFFF
        self.msi_pending |= FAULT_IRQ_EVENT

    # --------------------------------------------------------------- reads
    def read(self, addr: int) -> int:
        any_armed = 1 if any(self.qarmed) else 0
        eligible = self._eligible()
        irq_line = 1 if (self.msi_pending & (~self.msi_mask & 3)) else 0
        status = ((irq_line << 7) |
                  (int(self.fault_latched) << 6) |
                  (int(self.busy) << 5) |
                  ((1 if eligible else 0) << 4) |
                  ((1 if self.msi_pending else 0) << 3) |
                  (any_armed << 2) |
                  (int(self.enable_msi) << 1) |
                  int(self.enable_doorbell))
        q = self.qsel
        qstate = ((self.qtail[q] & 0xFFFF) << 16 |
                  (self.qlast_reason[q] & 0xFF) << 8 |
                  (self.qgen[q] & 0xF) << 4 |
                  (self.qengine[q] & 3) << 2 |
                  (int(self.qtail_valid[q]) << 1) |
                  int(self.qarmed[q]))
        qattr = ((((self.qbase[q] >> 32) & 0xFF) << 24) |
                 (self.qengine[q] & 3))
        table = {
            CAP: CAP_VALUE,
            CTL: (int(self.enable_msi) << 1) | int(self.enable_doorbell),
            STATUS: status,
            FAULTS: self.faults,
            LAST_FAULT: self.last_fault,
            FAULT_ADDR_LO: self.fault_addr & 0xFFFFFFFF,
            FAULT_ADDR_HI: (self.fault_addr >> 32) & 0xFFFFFFFF,
            FAULT_DATA: self.fault_data,
            Q_SEL: self.qsel,
            Q_BASE_LO: self.qbase[q] & 0xFFFFFFFF,
            Q_SIZE: self.qsize[q],
            Q_OWNER: 0,
            Q_ATTR: qattr,
            Q_ARM: 0,
            Q_STATE: qstate,
            DB_RING: 0,
            DB_ACCEPTED: self.db_accepted,
            MSI_ADDR_LO: self.msi_addr_lo,
            MSI_ADDR_HI: self.msi_addr_hi,
            MSI_DATA: self.msi_data,
            MSI_MASK: self.msi_mask,
            MSI_PENDING: self.msi_pending,
            MSI_ACK: 0,
            MSI_DELIVERED: self.msi_delivered,
        }
        return table.get(addr, 0) & 0xFFFFFFFF

    # -------------------------------------------------------------- writes
    def _queue_fault(self, qid: int, detail: int, data: int,
                     addr: int | None = None) -> None:
        if addr is None:
            addr = self.qbase[self.qsel] if qid < NUM_QUEUES else 0
        self._raise_fault(FAULT_QUEUE_CONFIG, SOURCE_QUEUE, qid, detail,
                          addr, data)

    def _msi_fault(self, detail: int, data: int, addr: int | None = None) -> None:
        if addr is None:
            addr = self.msi_addr_lo
        self._raise_fault(FAULT_MSI_CONFIG, SOURCE_MSI, 0xF, detail,
                          addr, data)

    def write(self, addr: int, value: int) -> None:
        w = value & 0xFFFFFFFF
        # Dispatch first; _maybe_start observes the post-write state.
        if addr == CTL:
            if (w >> 3) != 0:
                self._msi_fault(MSI_RESERVED_BITS, w)
            elif (w & 2) and not self._msi_addr_valid():
                self._msi_fault(MSI_ENABLE_WITHOUT_ADDRESS, w)
            else:
                self.enable_doorbell = bool(w & 1)
                self.enable_msi = bool(w & 2)
                if w & 4:
                    self.fault_latched = False
                    self.last_fault = 0
                    self.fault_addr = 0
                    self.fault_data = 0
        elif addr == Q_SEL:
            if (w >> 4) != 0 or (w & 0xF) >= NUM_QUEUES:
                self._queue_fault(w & 0xF, CFG_BAD_SELECTOR, w, 0)
            else:
                self.qsel = w & 7
        elif addr == Q_BASE_LO:
            q = self.qsel
            if self.qarmed[q]:
                self._queue_fault(q, CFG_LOCKED_ARMED, w)
            else:
                self.qbase[q] = ((self.qbase[q] & ~0xFFFFFFFF) | w) & ADDR_MASK
        elif addr == Q_SIZE:
            q = self.qsel
            if self.qarmed[q]:
                self._queue_fault(q, CFG_LOCKED_ARMED, w)
            else:
                self.qsize[q] = w
        elif addr == Q_OWNER:
            q = self.qsel
            if self.qarmed[q]:
                self._queue_fault(q, CFG_LOCKED_ARMED, w)
            elif (w >> 8) != 0:
                self._queue_fault(q, CFG_RESERVED_BITS, w)
            else:
                self.qowner[q] = w & 0xFF
        elif addr == Q_ATTR:
            q = self.qsel
            if self.qarmed[q]:
                self._queue_fault(q, CFG_LOCKED_ARMED, w)
            elif (w & 0x00FFFFFC) != 0:
                self._queue_fault(q, CFG_RESERVED_BITS, w)
            elif (w & 3) == 3:
                self._queue_fault(q, CFG_BAD_ENGINE, w)
            else:
                self.qengine[q] = w & 3
                self.qbase[q] = (((w >> 24) & 0xFF) << 32 |
                                 (self.qbase[q] & 0xFFFFFFFF)) & ADDR_MASK
        elif addr == Q_ARM:
            q = self.qsel
            bits = w & 3
            if (w >> 2) != 0:
                self._queue_fault(q, CFG_RESERVED_BITS, w)
            elif bits == 3:
                self._queue_fault(q, CFG_BAD_ARM_BITS, w)
            elif bits == 1:
                base = self.qbase[q]
                size = self.qsize[q]
                if self.qarmed[q]:
                    self._queue_fault(q, CFG_ALREADY_ARMED, w)
                elif base == 0 or (base & 0x3F) != 0 or base + size > ADDR_LIMIT:
                    self._queue_fault(q, CFG_BAD_BASE, w)
                elif size < MIN_RING_BYTES or size > MAX_RING_BYTES or not _pow2(size):
                    self._queue_fault(q, CFG_BAD_SIZE, w)
                elif self.qowner[q] == 0:
                    self._queue_fault(q, CFG_BAD_OWNER, w)
                else:
                    self.qarmed[q] = True
                    self.qgen[q] = 1 if self.qgen[q] == 15 else self.qgen[q] + 1
                    self.qtail[q] = 0
                    self.qtail_valid[q] = False
                    self.qlast_reason[q] = 0
            elif bits == 2:
                self.qarmed[q] = False
                self.qtail[q] = 0
                self.qtail_valid[q] = False
                self.qlast_reason[q] = 0
        elif addr == DB_RING:
            qid = w & 0xF
            gen = (w >> 4) & 0xF
            owner = (w >> 8) & 0xFF
            tail = (w >> 16) & 0xFFFF
            qvalid = qid < NUM_QUEUES
            qbase = self.qbase[qid] if qvalid else 0
            if not self.enable_doorbell:
                self._raise_fault(FAULT_DOORBELL_DISABLED, SOURCE_DOORBELL,
                                  qid, REASON_DISABLED, qbase, w)
                if qvalid:
                    self.qlast_reason[qid] = REASON_DISABLED
            elif not qvalid:
                self._raise_fault(FAULT_BAD_QUEUE, SOURCE_DOORBELL, qid,
                                  REASON_BAD_QUEUE, 0, w)
            elif not self.qarmed[qid]:
                self._raise_fault(FAULT_NOT_ARMED, SOURCE_DOORBELL, qid,
                                  REASON_NOT_ARMED, qbase, w)
                self.qlast_reason[qid] = REASON_NOT_ARMED
            elif gen != self.qgen[qid]:
                self._raise_fault(FAULT_STALE_GENERATION, SOURCE_DOORBELL,
                                  qid, REASON_STALE_GENERATION, qbase, w)
                self.qlast_reason[qid] = REASON_STALE_GENERATION
            elif owner != self.qowner[qid]:
                self._raise_fault(FAULT_OWNER_MISMATCH, SOURCE_DOORBELL,
                                  qid, REASON_OWNER_MISMATCH, qbase, w)
                self.qlast_reason[qid] = REASON_OWNER_MISMATCH
            elif (tail & 3) != 0 or tail >= self.qsize[qid]:
                self._raise_fault(FAULT_BAD_TAIL, SOURCE_DOORBELL, qid,
                                  REASON_BAD_TAIL, qbase, w)
                self.qlast_reason[qid] = REASON_BAD_TAIL
            else:
                self.qtail[qid] = tail
                self.qtail_valid[qid] = True
                self.qlast_reason[qid] = 0
                self.db_accepted = (self.db_accepted + 1) & 0xFFFFFFFF
                self.msi_pending |= DOORBELL_EVENT
        elif addr == MSI_ADDR_LO:
            if self.busy:
                self._msi_fault(MSI_BUSY, w)
            elif w == 0 or (w & 3) != 0 or w >= MAX_MSI_ADDRESS:
                self._msi_fault(MSI_BAD_ADDRESS, w, w)
            else:
                self.msi_addr_lo = w
        elif addr == MSI_ADDR_HI:
            cand = (((w & 0xFF) << 32) | self.msi_addr_lo) & ADDR_MASK
            if self.busy:
                self._msi_fault(MSI_BUSY, w)
            elif w != 0:
                self._msi_fault(MSI_BAD_ADDRESS, w, cand)
            else:
                self.msi_addr_hi = 0
        elif addr == MSI_DATA:
            if self.busy:
                self._msi_fault(MSI_BUSY, w)
            else:
                self.msi_data = w
        elif addr == MSI_MASK:
            if (w >> 2) != 0:
                self._msi_fault(MSI_RESERVED_BITS, w)
            else:
                self.msi_mask = w & 3
        elif addr == MSI_ACK:
            if self.busy:
                self._msi_fault(MSI_BUSY, w)
            elif (w >> 2) != 0:
                self._msi_fault(MSI_RESERVED_BITS, w)
            else:
                mask = w & 3
                self.msi_pending &= (~mask & 3)
                self.msi_sent &= (~mask & 3)
        self._maybe_start()
