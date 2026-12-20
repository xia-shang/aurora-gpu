"""Independent reference model for the A2h.2 bounded multi-vector message
interrupt table.

The model extends the single-vector A2h model with the disjoint
``A2H_MV_*`` window at ``0x26c0..0x271f``.  It mirrors the documented
register contract in ``docs/11-gpu-mcu.md`` section 3.1j/4.18 and
``docs/cp-abi.md`` section 9.16:

* eight vectors, each with a validated 32-bit target address, 32-bit data,
  per-vector enable/mask, sticky pending/W1C acknowledge, sent latch and
  per-vector delivered counter;
* ten event sources (eight per-queue accepted protected doorbells, fault
  and rising edge of the existing device IRQ line) routed by a packed
  3-bit-per-source route table with a per-source mask;
* lowest-index eligible-vector delivery arbitration sharing the legacy A2h
  line master (legacy has priority when both are eligible), emitting a real
  4-byte-strobed 64-byte-line write;
* loud reserved/vector/address/busy/enable-without-address faults with
  isolated fault evidence; reset disabled and masked.
"""
from __future__ import annotations

import protected_doorbell as pdm

MV_BASE = 0x26C0
MV_CAP = 0x26C0
MV_CTL = 0x26C4
MV_STATUS = 0x26C8
MV_FAULTS = 0x26CC
MV_LAST_FAULT = 0x26D0
MV_FAULT_ADDR_LO = 0x26D4
MV_FAULT_ADDR_HI = 0x26D8
MV_FAULT_DATA = 0x26DC
MV_VEC_SEL = 0x26E0
MV_VEC_ADDR_LO = 0x26E4
MV_VEC_ADDR_HI = 0x26E8
MV_VEC_DATA = 0x26EC
MV_VEC_ENABLE = 0x26F0
MV_VEC_MASK = 0x26F4
MV_VEC_PENDING = 0x26F8
MV_VEC_ACK = 0x26FC
MV_VEC_DELIVERED = 0x2700
MV_VEC_STATE = 0x2704
MV_SRC_ROUTE = 0x2708
MV_SRC_MASK = 0x270C
MV_DELIVERED_TOTAL = 0x2710
MV_LAST_VEC = 0x2714
MV_LAST_SOURCE = 0x2718
MV_RESERVED = 0x271C
MV_END = 0x2720

MV_CAP_VALUE = 0x070A0801
NUM_VECTORS = 8
NUM_SOURCES = 10
SOURCE_FAULT = 8
SOURCE_EXTERNAL_IRQ = 9

MV_FAULT_CONFIG = 0x69
MV_SOURCE = 3

MV_RESERVED_BITS = 1
MV_BAD_ADDRESS = 2
MV_BUSY = 3
MV_BAD_VECTOR = 4
MV_ENABLE_WITHOUT_ADDRESS = 5

MAX_MSI_ADDRESS = pdm.MAX_MSI_ADDRESS
ADDR_MASK = pdm.ADDR_MASK
ADDR_LIMIT = pdm.ADDR_LIMIT
FAULT_IRQ_EVENT = pdm.FAULT_IRQ_EVENT


class MultiVectorDoorbellModel(pdm.ProtectedDoorbellModel):
    """Combined legacy A2h + A2h.2 reference model.

    Legacy writes use the inherited single-vector state machine; events are
    tapped into the multi-vector routing table exactly as in RTL.  Delivery
    shares one line master: when both engines are eligible the legacy vector
    starts first, otherwise the lowest eligible multi-vector is selected.
    """

    def clear_all(self) -> None:
        super().clear_all()
        self._suppress_start = False
        self.mv_enable = False
        self.mv_fault_latched = False
        self.mv_faults = 0
        self.mv_last_fault = 0
        self.mv_fault_addr = 0
        self.mv_fault_data = 0
        self.mv_vec_sel = 0
        self.mv_addr_lo = [0] * NUM_VECTORS
        self.mv_data = [0] * NUM_VECTORS
        self.mv_vec_enable = 0
        self.mv_vec_mask = 0xFF
        self.mv_vec_pending = 0
        self.mv_vec_sent = 0
        self.mv_delivered_vec = [0] * NUM_VECTORS
        self.mv_delivered_total = 0
        self.mv_last_vec = 0
        self.mv_src_route = 0
        self.mv_src_mask = 0x3FF
        self.mv_last_source = 0
        self.mv_busy = False
        self.mv_active_vec = 0
        self.mv_active_addr = 0
        self.mv_active_data = 0

    # ------------------------------------------------------------- MV helpers
    def _mv_addr_valid(self, v: int) -> bool:
        a = self.mv_addr_lo[v]
        return a != 0 and (a & 3) == 0 and a < MAX_MSI_ADDRESS

    def _mv_eligible(self) -> int:
        return (self.mv_vec_pending & self.mv_vec_enable &
                (~self.mv_vec_mask & 0xFF) & (~self.mv_vec_sent & 0xFF))

    def _mv_source_event(self, source: int) -> None:
        if (self.mv_src_mask >> source) & 1:
            return
        vec = (self.mv_src_route >> (3 * source)) & 7
        self.mv_vec_pending |= 1 << vec
        self.mv_last_source = (1 << 16) | (vec << 8) | (source & 0xF)

    def _mv_fault(self, detail: int, vec: int, addr: int, data: int) -> None:
        self.mv_faults = (self.mv_faults + 1) & 0xFFFFFFFF
        self.mv_fault_latched = True
        self.mv_last_fault = ((detail & 0xFF) << 24 |
                              (vec & 0xFF) << 16 |
                              (MV_SOURCE & 0xFF) << 8 |
                              (MV_FAULT_CONFIG & 0xFF))
        self.mv_fault_addr = addr & ADDR_MASK
        self.mv_fault_data = data & 0xFFFFFFFF
        self._mv_source_event(SOURCE_FAULT)

    # ------------------------------------------------------- shared delivery
    def _maybe_start(self) -> None:
        if getattr(self, "_suppress_start", False):
            return
        if self.busy or self.mv_busy:
            return
        legacy_eligible = self._eligible()
        if self.enable_msi and self._msi_addr_valid() and legacy_eligible:
            self.active_mask = 1 if (legacy_eligible & 1) else 2
            self.active_addr = self.msi_addr_lo
            self.active_data = self.msi_data
            self.busy = True
            return
        mv_eligible = self._mv_eligible()
        if self.mv_enable and mv_eligible:
            v = (mv_eligible & -mv_eligible).bit_length() - 1
            self.mv_active_vec = v
            self.mv_active_addr = self.mv_addr_lo[v]
            self.mv_active_data = self.mv_data[v]
            self.mv_busy = True

    def settle(self) -> None:
        guard = 0
        while self.busy or self.mv_busy:
            guard += 1
            if guard > 32:
                raise RuntimeError("multi-vector doorbell settle loop")
            if self.busy:
                self.write_word(self.active_addr, self.active_data)
                self.writes.append((self.active_addr, self.active_data))
                self.msi_delivered = (self.msi_delivered + 1) & 0xFFFFFFFF
                self.msi_sent |= self.active_mask
                self.busy = False
                self.active_mask = 0
                self._maybe_start()
            elif self.mv_busy:
                v = self.mv_active_vec
                self.write_word(self.mv_active_addr, self.mv_active_data)
                self.writes.append((self.mv_active_addr, self.mv_active_data))
                self.mv_delivered_vec[v] = (
                    self.mv_delivered_vec[v] + 1) & 0xFFFFFFFF
                self.mv_delivered_total = (
                    self.mv_delivered_total + 1) & 0xFFFFFFFF
                self.mv_last_vec = 0x8 | v
                self.mv_vec_sent |= 1 << v
                self.mv_busy = False
                self.mv_active_vec = 0
                self._maybe_start()

    def ext_irq_rise(self) -> None:
        self.msi_pending |= FAULT_IRQ_EVENT
        self._mv_source_event(SOURCE_EXTERNAL_IRQ)
        self._maybe_start()

    # --------------------------------------------------------------- reads
    def read(self, addr: int) -> int:
        if not (MV_BASE <= addr < MV_END):
            return super().read(addr)
        eligible = self._mv_eligible()
        irq_line = 1 if (self.mv_vec_pending & self.mv_vec_enable &
                         (~self.mv_vec_mask & 0xFF)) else 0
        status = ((irq_line << 6) |
                  (int(self.mv_fault_latched) << 5) |
                  (int(self.mv_busy) << 4) |
                  ((1 if eligible else 0) << 3) |
                  ((1 if self.mv_vec_pending else 0) << 2) |
                  ((1 if self.mv_vec_enable else 0) << 1) |
                  int(self.mv_enable))
        v = self.mv_vec_sel
        state = ((int((self.mv_vec_sent >> v) & 1) << 3) |
                 (int((self.mv_vec_pending >> v) & 1) << 2) |
                 (int((self.mv_vec_mask >> v) & 1) << 1) |
                 int((self.mv_vec_enable >> v) & 1))
        table = {
            MV_CAP: MV_CAP_VALUE,
            MV_CTL: int(self.mv_enable),
            MV_STATUS: status,
            MV_FAULTS: self.mv_faults,
            MV_LAST_FAULT: self.mv_last_fault,
            MV_FAULT_ADDR_LO: self.mv_fault_addr & 0xFFFFFFFF,
            MV_FAULT_ADDR_HI: (self.mv_fault_addr >> 32) & 0xFFFFFFFF,
            MV_FAULT_DATA: self.mv_fault_data,
            MV_VEC_SEL: v,
            MV_VEC_ADDR_LO: self.mv_addr_lo[v],
            MV_VEC_ADDR_HI: 0,
            MV_VEC_DATA: self.mv_data[v],
            MV_VEC_ENABLE: self.mv_vec_enable,
            MV_VEC_MASK: self.mv_vec_mask,
            MV_VEC_PENDING: self.mv_vec_pending,
            MV_VEC_ACK: 0,
            MV_VEC_DELIVERED: self.mv_delivered_vec[v],
            MV_VEC_STATE: state,
            MV_SRC_ROUTE: self.mv_src_route,
            MV_SRC_MASK: self.mv_src_mask,
            MV_DELIVERED_TOTAL: self.mv_delivered_total,
            MV_LAST_VEC: self.mv_last_vec,
            MV_LAST_SOURCE: self.mv_last_source,
            MV_RESERVED: 0,
        }
        return table.get(addr, 0) & 0xFFFFFFFF

    # -------------------------------------------------------------- writes
    def _write_mv(self, addr: int, w: int) -> None:
        if addr == MV_CTL:
            if (w >> 2) != 0:
                self._mv_fault(MV_RESERVED_BITS, 0xFF,
                               self.mv_addr_lo[self.mv_vec_sel], w)
            else:
                self.mv_enable = bool(w & 1)
                if w & 2:
                    self.mv_fault_latched = False
                    self.mv_last_fault = 0
                    self.mv_fault_addr = 0
                    self.mv_fault_data = 0
        elif addr == MV_VEC_SEL:
            if (w >> 3) != 0:
                self._mv_fault(MV_BAD_VECTOR, w & 0xFF, 0, w)
            else:
                self.mv_vec_sel = w & 7
        elif addr == MV_VEC_ADDR_LO:
            sel = self.mv_vec_sel
            if self.mv_busy:
                self._mv_fault(MV_BUSY, sel, self.mv_active_addr, w)
            elif w == 0 or (w & 3) != 0 or w >= MAX_MSI_ADDRESS:
                self._mv_fault(MV_BAD_ADDRESS, sel, w, w)
            else:
                self.mv_addr_lo[sel] = w
        elif addr == MV_VEC_ADDR_HI:
            sel = self.mv_vec_sel
            cand = (((w & 0xFF) << 32) | self.mv_addr_lo[sel]) & ADDR_MASK
            if self.mv_busy:
                self._mv_fault(MV_BUSY, sel, self.mv_active_addr, w)
            elif w != 0:
                self._mv_fault(MV_BAD_ADDRESS, sel, cand, w)
        elif addr == MV_VEC_DATA:
            sel = self.mv_vec_sel
            if self.mv_busy:
                self._mv_fault(MV_BUSY, sel, self.mv_active_addr, w)
            else:
                self.mv_data[sel] = w
        elif addr == MV_VEC_ENABLE:
            if (w >> 8) != 0:
                self._mv_fault(MV_RESERVED_BITS, 0xFF,
                               self.mv_addr_lo[self.mv_vec_sel], w)
            else:
                req = w & 0xFF
                bad = 0
                for v in range(NUM_VECTORS):
                    if ((req >> v) & 1) and not self._mv_addr_valid(v):
                        bad |= 1 << v
                if bad:
                    bv = (bad & -bad).bit_length() - 1
                    self._mv_fault(MV_ENABLE_WITHOUT_ADDRESS, bv,
                                   self.mv_addr_lo[bv], w)
                else:
                    self.mv_vec_enable = req
        elif addr == MV_VEC_MASK:
            if (w >> 8) != 0:
                self._mv_fault(MV_RESERVED_BITS, 0xFF,
                               self.mv_addr_lo[self.mv_vec_sel], w)
            else:
                self.mv_vec_mask = w & 0xFF
        elif addr == MV_VEC_ACK:
            if self.mv_busy:
                self._mv_fault(MV_BUSY, self.mv_active_vec,
                               self.mv_active_addr, w)
            elif (w >> 8) != 0:
                self._mv_fault(MV_RESERVED_BITS, 0xFF,
                               self.mv_addr_lo[self.mv_vec_sel], w)
            else:
                mask = w & 0xFF
                self.mv_vec_pending &= (~mask & 0xFF)
                self.mv_vec_sent &= (~mask & 0xFF)
        elif addr == MV_SRC_ROUTE:
            if (w >> 30) != 0:
                self._mv_fault(MV_RESERVED_BITS, 0xFF,
                               self.mv_addr_lo[self.mv_vec_sel], w)
            else:
                self.mv_src_route = w & ((1 << 30) - 1)
        elif addr == MV_SRC_MASK:
            if (w >> 10) != 0:
                self._mv_fault(MV_RESERVED_BITS, 0xFF,
                               self.mv_addr_lo[self.mv_vec_sel], w)
            else:
                self.mv_src_mask = w & 0x3FF

    def write(self, addr: int, value: int) -> None:
        w = value & 0xFFFFFFFF
        if MV_BASE <= addr < MV_END:
            self._write_mv(addr, w)
            self._maybe_start()
            return
        prev_acc = self.db_accepted
        prev_faults = self.faults
        saved_suppress = self._suppress_start
        self._suppress_start = True
        try:
            super().write(addr, w)
        finally:
            self._suppress_start = saved_suppress
        if self.faults != prev_faults:
            self._mv_source_event(SOURCE_FAULT)
        if self.db_accepted != prev_acc:
            self._mv_source_event(w & 0xF)
        self._maybe_start()
