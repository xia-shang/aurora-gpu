"""Independent reference model for the Aurora ProtectedMemory engine.

Mirrors the documented top-level hardware contract in
``hw/src/main/scala/aurora/ProtectedMemory.scala``:

* MMIO window 0x2f00..0x2f3f (CAP/CTL/STATUS/FAULTS/LAST_FAULT/addresses,
  RANGE_SEL/staging/COMMIT/STATE, CTX_PROT_MASK);
* 64-entry 64-byte-line-granular protected range table with commit validation
  (base alignment/range, size alignment/non-zero/overflow, overlap rejection);
* fault evidence for configuration rejects (code 3 with detail reason 1..6) and
  access violations (code 1 unprotected->protected, code 2 protected write->
  unprotected), with master/write/range-index detail and address capture;
* access rule when enabled: unprotected operations may not access protected
  memory; protected operations may read unprotected memory and read/write
  protected/internal memory but may not write unprotected application memory.
"""
from __future__ import annotations

BASE = 0x2F00
CAP = 0x2F00
CTL = 0x2F04
STATUS = 0x2F08
FAULTS = 0x2F0C
LAST_FAULT = 0x2F10
FAULT_ADDR_LO = 0x2F14
FAULT_ADDR_HI = 0x2F18
FAULT_DATA = 0x2F1C
RANGE_SEL = 0x2F20
RANGE_BASE_LO = 0x2F24
RANGE_BASE_HI = 0x2F28
RANGE_SIZE = 0x2F2C
RANGE_CMD = 0x2F30
RANGE_STATE = 0x2F34
CTX_PROT_MASK = 0x2F38
RESERVED = 0x2F3C
END = 0x2F40

CAP_VALUE = 0x504D4001  # "PM" | 64 ranges | version 1
NUM_RANGES = 64
ADDR_LIMIT = 1 << 40
LINE = 64

FAULT_UNPROTECTED_TO_PROTECTED = 1
FAULT_PROTECTED_WRITE_UNPROTECTED = 2
FAULT_CONFIG = 3

REASON_BAD_SELECTOR = 1
REASON_RESERVED_CTL = 2
REASON_BAD_BASE = 3
REASON_BAD_SIZE = 4
REASON_OVERLAP = 5
REASON_BAD_CMD = 6


class ProtectedMemoryModel:
    def __init__(self):
        self.reset()

    def reset(self):
        self.enable = False
        self.force = False
        self.ctx_mode = False
        self.faults = 0
        self.fault_latched = False
        self.last_fault = 0
        self.fault_addr = 0
        self.fault_data = 0
        self.ctx_prot_mask = 0
        self.sel = 0
        self.stage_base = 0
        self.stage_size = 0
        self.base = [0] * NUM_RANGES
        self.size = [0] * NUM_RANGES
        self.valid = [False] * NUM_RANGES

    # ------------------------------------------------------------- faults
    def _latch_fault(self, code: int, source: int, write: bool,
                     detail: int, addr: int, data: int) -> None:
        self.faults = (self.faults + 1) & 0xFFFFFFFF
        self.fault_latched = True
        self.last_fault = ((code & 0xFF) |
                           ((source & 0xFF) << 8) |
                           ((1 if write else 0) << 16) |
                           ((detail & 0x7F) << 17))
        self.fault_addr = addr & 0xFFFFFFFFFFFFFFFF
        self.fault_data = data & 0xFFFFFFFF

    def _invalid_range(self, index: int) -> int:
        base = self.stage_base
        size = self.stage_size
        if (base & 63) != 0 or base >= ADDR_LIMIT:
            return REASON_BAD_BASE
        if size == 0 or (size & 63) != 0:
            return REASON_BAD_SIZE
        if base + size > ADDR_LIMIT:
            return REASON_BAD_SIZE
        end = base + size
        for j in range(NUM_RANGES):
            if j == index or not self.valid[j]:
                continue
            ob = self.base[j]
            oe = ob + self.size[j]
            if base < oe and ob < end:
                return REASON_OVERLAP
        return 0

    # ------------------------------------------------------------- host MMIO
    def write(self, addr: int, value: int) -> None:
        value &= 0xFFFFFFFF
        if addr < BASE or addr >= END:
            return
        word = (addr - BASE) >> 2
        if word == 1:  # CTL
            if value & ~0xF:
                self._latch_fault(FAULT_CONFIG, 0, False,
                                  REASON_RESERVED_CTL, 0, value)
                return
            self.enable = bool(value & 1)
            self.force = bool(value & 2)
            self.ctx_mode = bool(value & 4)
            if value & 8:
                self.faults = 0
                self.fault_latched = False
                self.last_fault = 0
                self.fault_addr = 0
                self.fault_data = 0
        elif word == 8:  # RANGE_SEL
            if value >= NUM_RANGES:
                self._latch_fault(FAULT_CONFIG, 0, False,
                                  REASON_BAD_SELECTOR, 0, value)
                return
            self.sel = value
            self.stage_base = self.base[value]
            self.stage_size = self.size[value]
        elif word == 9:  # RANGE_BASE_LO
            self.stage_base = ((self.stage_base & 0xFFFFFFFF00000000) |
                               value)
        elif word == 10:  # RANGE_BASE_HI
            self.stage_base = ((value << 32) |
                               (self.stage_base & 0xFFFFFFFF))
        elif word == 11:  # RANGE_SIZE
            self.stage_size = value
        elif word == 12:  # RANGE_CMD
            if (value & ~3) != 0 or ((value & 1) and (value & 2)):
                self._latch_fault(FAULT_CONFIG, self.sel, False,
                                  REASON_BAD_CMD, 0, value)
                return
            if value & 2:
                self.valid[self.sel] = False
                self.base[self.sel] = 0
                self.size[self.sel] = 0
                self.stage_base = 0
                self.stage_size = 0
            elif value & 1:
                reason = self._invalid_range(self.sel)
                if reason:
                    self._latch_fault(FAULT_CONFIG, self.sel, False,
                                      reason, 0, value)
                    self.stage_base = self.base[self.sel]
                    self.stage_size = self.size[self.sel]
                else:
                    self.base[self.sel] = self.stage_base
                    self.size[self.sel] = self.stage_size
                    self.valid[self.sel] = True
        elif word == 14:  # CTX_PROT_MASK
            self.ctx_prot_mask = value

    def read(self, addr: int) -> int:
        if addr < BASE or addr >= END:
            return 0
        word = (addr - BASE) >> 2
        if word == 0:
            return CAP_VALUE
        if word == 1:
            return ((1 if self.enable else 0) |
                    (2 if self.force else 0) |
                    (4 if self.ctx_mode else 0))
        if word == 2:
            count = sum(1 for v in self.valid if v)
            return ((1 if self.enable else 0) |
                    (2 if self.force else 0) |
                    (4 if self.ctx_mode else 0) |
                    (8 if self.fault_latched else 0) |
                    ((count & 0xFF) << 8))
        if word == 3:
            return self.faults
        if word == 4:
            return self.last_fault
        if word == 5:
            return self.fault_addr & 0xFFFFFFFF
        if word == 6:
            return (self.fault_addr >> 32) & 0xFFFFFFFF
        if word == 7:
            return self.fault_data
        if word == 8:
            return self.sel
        if word == 9:
            return self.stage_base & 0xFFFFFFFF
        if word == 10:
            return (self.stage_base >> 32) & 0xFFFFFFFF
        if word == 11:
            return self.stage_size
        if word == 12:
            return 0
        if word == 13:
            return 1 if self.valid[self.sel] else 0
        if word == 14:
            return self.ctx_prot_mask
        return 0

    # ------------------------------------------------------------- access
    def protected_master(self, ctx_id: int = 0) -> bool:
        ctx_bit = bool((self.ctx_prot_mask >> ctx_id) & 1) if ctx_id < 32 else False
        return self.force or (self.ctx_mode and ctx_bit)

    def in_protected(self, addr: int) -> tuple[bool, int]:
        for i in range(NUM_RANGES):
            if not self.valid[i]:
                continue
            if self.base[i] <= addr < self.base[i] + self.size[i]:
                return True, i
        return False, 0

    def check_access(self, addr: int, write: bool, protected_master: bool,
                     master: int = 0) -> tuple[bool, int]:
        """Return (allowed, code) and latch a fault on violation."""
        if not self.enable:
            return True, 0
        inside, idx = self.in_protected(addr)
        if inside and not protected_master:
            self._latch_fault(FAULT_UNPROTECTED_TO_PROTECTED, master,
                              write, idx, addr, 0)
            return False, FAULT_UNPROTECTED_TO_PROTECTED
        if not inside and protected_master and write:
            self._latch_fault(FAULT_PROTECTED_WRITE_UNPROTECTED, master,
                              write, 0, addr, 0)
            return False, FAULT_PROTECTED_WRITE_UNPROTECTED
        return True, 0

    # ------------------------------------------------------------- helpers
    def add_range(self, index: int, base: int, size: int) -> None:
        assert 0 <= index < NUM_RANGES
        self.write(RANGE_SEL, index)
        self.write(RANGE_BASE_LO, base & 0xFFFFFFFF)
        self.write(RANGE_BASE_HI, (base >> 32) & 0xFFFFFFFF)
        self.write(RANGE_SIZE, size & 0xFFFFFFFF)
        self.write(RANGE_CMD, 1)

    def clear_range(self, index: int) -> None:
        self.write(RANGE_SEL, index)
        self.write(RANGE_CMD, 2)
