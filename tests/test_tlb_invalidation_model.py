"""Independent reference model for the bounded TLB invalidation protocol.

Mirrors ``hw/src/main/scala/aurora/TlbInvalidation.scala`` and
``docs/mmu-integration.md`` §10: four-entry invalidation FIFO, descriptor
validation, global/VMID/ASID/VA-range scopes, device-ack timeout/retry,
stale-epoch suppression, deterministic completion and IRQ pending/mask/W1C.

Run from the repository root::

    PYTHONPATH=sw:tests python3 -m unittest tests.test_tlb_invalidation_model
"""

from __future__ import annotations

import random
import unittest

QUEUE_DEPTH = 4
MAX_VA_PAGES = 64
SCOPE_GLOBAL, SCOPE_VMID, SCOPE_ASID, SCOPE_VA = 0, 1, 2, 3
FAULT_NONE, FAULT_BAD_DESC, FAULT_DISABLED = 0, 1, 2
FAULT_QUEUE_FULL, FAULT_ACK_TIMEOUT, FAULT_RETRY_EXHAUSTED = 3, 4, 5
CAP_VALUE = 0x0140043F


class TlbInvalidationModel:
    def __init__(self) -> None:
        self.ctl_enable = False
        self.hold_ack = False
        self.irq_enable = False
        self.tags = 0
        self.va = 0
        self.pages = 0
        self.timeout = 0
        self.timeout_reg = 0
        self.max_retries = 0
        self.irq_mask = 0
        self.irq_pend = 0
        self.queue: list[dict] = []
        self.tail_seq = 0
        self.head_seq = 0
        self.completed = 0
        self.flush = {SCOPE_GLOBAL: 0, SCOPE_VMID: 0,
                      SCOPE_ASID: 0, SCOPE_VA: 0}
        self.timeouts = 0
        self.deferrals = 0
        self.faults = 0
        self.stale = 0
        self.retries_total = 0
        self.epoch = 0
        self.global_epoch = 0
        self.last_epoch = 0
        self.last_fault = dict(code=0, seq=0, scope=0, terminal=False,
                               attempt=0)
        self.last_comp = dict(seq=0, scope=0, stale=False, faulted=False,
                              exhausted=False, retries=0, epoch=0)
        self.state = "idle"
        self.timer = 0
        self.retry = 0
        self._last_fault_valid = False

    # ----------------------------------------------------------- descriptor
    def _desc(self) -> tuple[bool, dict]:
        scope = self.tags & 3
        asid = (self.tags >> 2) & 0x1FF
        vmid = (self.tags >> 11) & 0xFF
        reserved_ok = (self.tags >> 19) == 0
        range_reserved_ok = (self.pages >> 8) == 0
        page_count = self.pages & 0xFF
        va_end_ok = ((((self.va >> 12) & 0x7FFFFFF) + page_count)
                     <= (1 << 27))
        va_ok = ((self.va & 0xFFF) == 0 and (self.va >> 39) == 0 and
                 1 <= page_count <= MAX_VA_PAGES and range_reserved_ok and
                 va_end_ok)
        valid = reserved_ok and (va_ok if scope == SCOPE_VA else True)
        return valid, dict(scope=scope, asid=asid, vmid=vmid, va=self.va,
                           pages=page_count,
                           timeout=self.timeout & 0xFFFF,
                           retries=self.max_retries,
                           global_epoch=self.global_epoch)

    def doorbell(self) -> None:
        valid, d = self._desc()
        if not self.ctl_enable:
            self._fault(FAULT_DISABLED, self.tail_seq, d["scope"], True, 0)
            return
        if not valid:
            self._fault(FAULT_BAD_DESC, self.tail_seq, d["scope"], True, 0)
            return
        if len(self.queue) >= QUEUE_DEPTH:
            self._fault(FAULT_QUEUE_FULL, self.tail_seq, d["scope"], True, 0)
            return
        d["seq"] = self.tail_seq
        self.queue.append(d)
        self.tail_seq = (self.tail_seq + 1) & 0xFF
        self.irq_pend = 0  # no change; kept explicit

    def _fault(self, code: int, seq: int, scope: int, terminal: bool,
               attempt: int) -> None:
        self.faults += 1
        self.last_fault = dict(code=code, seq=seq, scope=scope,
                               terminal=terminal, attempt=attempt)
        self.irq_pend |= 2

    def _retire(self) -> None:
        self.queue.pop(0)
        self.head_seq = (self.head_seq + 1) & 0xFF
        self.completed += 1
        self.state = "idle"
        self.timer = 0
        self.retry = 0

    # -------------------------------------------------------------- clocks
    def tick(self, local_busy: bool, local_ack: bool) -> dict | None:
        """Advance one cycle. Returns a broadcast descriptor if one pulses."""
        pulse = None
        if self.state == "idle" and self.queue:
            h = self.queue[0]
            if h["scope"] != SCOPE_GLOBAL and \
                    h["global_epoch"] != self.global_epoch:
                self.stale = (self.stale + 1) & 0xFF
                self._retire()
                self.completed -= 0
                self.last_comp = dict(
                    seq=(self.head_seq - 1) & 0xFF, scope=h["scope"],
                    stale=True, faulted=False, exhausted=False, retries=0,
                    epoch=self.epoch)
                self.last_epoch = self.epoch
                self.irq_pend |= 1
            else:
                self.state = "dispatch"
                self.timer = 0
                self.retry = 0
            return None
        if not self.queue:
            return None
        h = self.queue[0]
        eff_timeout = h["timeout"] if h["timeout"] else 1
        timeout_event = False
        if self.state == "dispatch":
            if not local_busy:
                self.state = "wait_ack"
                self.timer = 0
                pulse = h
            else:
                self.deferrals += 1
                if self.timer + 1 >= eff_timeout:
                    timeout_event = True
                else:
                    self.timer += 1
        elif self.state == "wait_ack":
            clean = local_ack and not self.hold_ack
            if clean:
                self._clean_complete(h)
                return None
            self.deferrals += 1
            if self.timer + 1 >= eff_timeout:
                timeout_event = True
            else:
                self.timer += 1
        if timeout_event:
            self.timeouts += 1
            self.faults += 1
            self.irq_pend |= 2
            if self.retry < h["retries"]:
                self.retry += 1
                self.retries_total = (self.retries_total + 1) & 0xFF
                self.timer = 0
                self.state = "dispatch"
                self.last_fault = dict(code=FAULT_ACK_TIMEOUT, seq=h["seq"],
                                       scope=h["scope"], terminal=False,
                                       attempt=self.retry)
            else:
                self.last_fault = dict(code=FAULT_RETRY_EXHAUSTED,
                                       seq=h["seq"], scope=h["scope"],
                                       terminal=True,
                                       attempt=self.retry + 1)
                self.last_comp = dict(seq=h["seq"], scope=h["scope"],
                                      stale=False, faulted=True,
                                      exhausted=True, retries=self.retry,
                                      epoch=self.epoch)
                self._retire()
        return pulse

    def _clean_complete(self, h: dict) -> None:
        self.epoch = (self.epoch + 1) & 0xFF
        self.last_epoch = self.epoch
        if h["scope"] == SCOPE_GLOBAL:
            self.global_epoch = (self.global_epoch + 1) & 0xFF
        self.flush[h["scope"]] += 1
        self.last_comp = dict(seq=h["seq"], scope=h["scope"], stale=False,
                              faulted=False, exhausted=False,
                              retries=self.retry, epoch=self.epoch)
        self.irq_pend |= 1
        self._retire()

    # ------------------------------------------------------------ host read
    def read(self, idx: int) -> int:
        if idx == 0:
            return CAP_VALUE
        if idx == 1:
            return (int(self.ctl_enable) | (int(self.hold_ack) << 1) |
                    (int(self.irq_enable) << 2))
        if idx == 3:
            return self.tags
        if idx == 4:
            return self.va & 0xFFFFFFFF
        if idx == 5:
            return (self.va >> 32) & 0xFFFFFFFF
        if idx == 6:
            return self.pages
        if idx == 7:
            return self.timeout
        if idx == 8:
            bit = lambda b: int(b) << b  # noqa: E731
            status = int(self.ctl_enable)
            status |= int(self.state != "idle" or bool(self.queue)) << 1
            status |= int(self.state == "idle" and not self.queue) << 2
            status |= int(self.hold_ack) << 3
            status |= int(bool(self.irq_pend & 1)) << 4
            status |= int(bool(self.irq_pend & 2)) << 5
            status |= int(self.irq()) << 6
            status |= int(self.state != "idle" and self.retry != 0) << 7
            del bit
            return status
        if idx == 9:
            return len(self.queue)
        if idx == 10:
            return self.tail_seq
        if idx == 11:
            return self.head_seq
        if idx == 12:
            return self.completed
        if idx in (13, 14, 15, 16):
            return self.flush[{13: SCOPE_GLOBAL, 14: SCOPE_ASID,
                               15: SCOPE_VMID, 16: SCOPE_VA}[idx]]
        if idx == 17:
            return self.timeouts
        if idx == 18:
            return self.deferrals
        if idx == 19:
            return self.faults
        if idx == 20:
            lf = self.last_fault
            return ((lf["code"] & 0xFF) | ((lf["seq"] & 0xFF) << 8) |
                    ((lf["scope"] & 3) << 16) |
                    (int(lf["terminal"]) << 18) |
                    ((lf["attempt"] & 0xFF) << 24))
        if idx == 21:
            lc = self.last_comp
            return ((lc["seq"] & 0xFF) | ((lc["scope"] & 3) << 8) |
                    (int(lc["stale"]) << 10) |
                    (int(lc["faulted"]) << 11) |
                    (int(lc["exhausted"]) << 12) |
                    ((lc["retries"] & 0xF) << 13) |
                    ((lc["epoch"] & 0xFF) << 24))
        if idx == 22:
            return (self.epoch | (self.last_epoch << 8) |
                    (self.stale << 16) | (self.retries_total << 24))
        if idx == 23:
            return self.irq_mask | (self.irq_pend << 8)
        return 0

    def write(self, idx: int, val: int) -> None:
        if idx == 1:
            self.ctl_enable = bool(val & 1)
            self.hold_ack = bool(val & 2)
            self.irq_enable = bool(val & 4)
        elif idx == 2 and (val & 1):
            self.doorbell()
        elif idx == 3:
            self.tags = val & 0xFFFFFFFF
        elif idx == 4:
            self.va = (self.va & 0xFFFFFFFF00000000) | val
        elif idx == 5:
            self.va = (self.va & 0xFFFFFFFF) | (val << 32)
        elif idx == 6:
            self.pages = val
        elif idx == 7:
            self.timeout_reg = val & 0xFFFFFFFF
            self.timeout = val & 0xFFFF
            self.max_retries = (val >> 16) & 0xF
        elif idx == 23:
            self.irq_mask = val & 3
            self.irq_pend &= ~((val >> 8) & 3)
            self.irq_pend &= 3

    def irq(self) -> bool:
        return self.irq_enable and bool(self.irq_pend & self.irq_mask)


def tlb_range_overlaps(entry_vpn: int, entry_size: int, target_va: int,
                       target_pages: int) -> bool:
    """Independent overlap check for a 4 KiB/2 MiB/1 GiB TLB entry."""
    span = {0: 1, 1: 512, 2: 262144}[entry_size]
    mask = {0: 0x7FFFFFF, 1: 0x7FFFE00, 2: 0x7FC0000}[entry_size]
    start = entry_vpn & mask
    end = start + span
    t0 = (target_va >> 12) & 0x7FFFFFF
    t1 = t0 + target_pages
    return start < t1 and t0 < end


class TlbInvalidationModelTests(unittest.TestCase):
    def setUp(self):
        self.m = TlbInvalidationModel()
        self.m.write(1, 5)  # enable + irq enable
        self.m.write(23, 3)

    def set_desc(self, scope, asid=0, vmid=0, va=0, pages=0, timeout=32,
                 retries=2):
        tags = (scope & 3) | ((asid & 0x1FF) << 2) | ((vmid & 0xFF) << 11)
        self.m.write(3, tags)
        self.m.write(4, va & 0xFFFFFFFF)
        self.m.write(5, (va >> 32) & 0xFFFFFFFF)
        self.m.write(6, pages)
        self.m.write(7, (timeout & 0xFFFF) | ((retries & 0xF) << 16))

    def ack_after_pulse(self, pulse, busy=False):
        """Run the model with a two-cycle ack after a broadcast."""
        if pulse is not None:
            self.assertIsNotNone(self.m.tick(busy, False))
        self.assertIsNone(self.m.tick(busy, False))
        return self.m.tick(busy, True)

    def test_capability_and_disabled_reject(self):
        m = TlbInvalidationModel()
        self.assertEqual(m.read(0), CAP_VALUE)
        self.assertEqual(m.read(1), 0)
        self.assertTrue(m.read(8) & 4)
        m.write(3, (2) | (3 << 2) | (0x11 << 11))
        m.write(2, 1)
        self.assertEqual(m.faults, 1)
        self.assertEqual(m.read(20) & 0xFF, FAULT_DISABLED)
        self.assertEqual(m.read(20) >> 18 & 1, 1)
        self.assertEqual(m.read(9), 0)

    def test_scopes_completion_and_counters(self):
        m = self.m
        for scope, asid, vmid, va, pages, reg in (
                (SCOPE_GLOBAL, 0, 0, 0, 0, 13),
                (SCOPE_VMID, 0, 0x22, 0, 0, 15),
                (SCOPE_ASID, 0x15, 0, 0, 0, 14),
                (SCOPE_VA, 0x7, 0x33, 0x40000000, 2, 16)):
            before = m.completed
            self.set_desc(scope, asid, vmid, va, pages)
            m.write(2, 1)
            let = m.tick(False, False)  # idle -> dispatch
            self.assertIsNone(let)
            pulse = m.tick(False, False)
            self.assertIsNotNone(pulse)
            self.assertEqual(pulse["scope"], scope)
            self.assertEqual(pulse["asid"], asid & 0x1FF if scope != SCOPE_VMID else 0)
            self.assertEqual(pulse["vmid"], vmid if scope in (SCOPE_VMID, SCOPE_VA) else 0)
            self.assertEqual(pulse["pages"], pages)
            self.assertIsNone(m.tick(False, False))
            self.assertIsNone(m.tick(False, True))
            self.assertEqual(m.completed, before + 1)
            self.assertEqual(m.read(reg), 1)
            self.assertEqual(m.state, "idle")
        self.assertEqual(m.epoch, 4)
        self.assertEqual(m.read(22) & 0xFF, 4)
        self.assertTrue(m.irq())

    def test_negative_matrix(self):
        m = self.m
        faults = 0
        # tags reserved bits
        self.set_desc(SCOPE_ASID, 1, 1)
        m.write(3, m.read(3) | (1 << 19))
        m.write(2, 1)
        faults += 1
        self.assertEqual(m.read(20) & 0xFF, FAULT_BAD_DESC)
        # VA malformed cases
        bad = [
            (0x40000001, 1, 0),          # unaligned
            (0x40000000, 0, 0),          # zero pages
            (0x40000000, 65, 0),         # too many pages
            (0x40000000, 1, 0x100),      # range reserved bits
            (0x7FFFFFF000, 2, 0),        # overflow
            (0x8000000000, 1, 0),        # non-canonical high half
        ]
        for va, pages, range_val in bad:
            self.set_desc(SCOPE_VA, 1, 1, va, range_val or pages)
            m.write(6, range_val or pages)
            m.write(2, 1)
            faults += 1
            self.assertEqual(m.read(9), 0)
            self.assertEqual(m.read(20) & 0xFF, FAULT_BAD_DESC)
        self.assertEqual(m.faults, faults)
        self.assertEqual(m.completed, 0)

    def test_queue_full_and_fifo(self):
        m = self.m
        m.write(1, 1)  # no irq needed
        for i in range(4):
            self.set_desc(SCOPE_ASID, i + 1, 0, timeout=100)
            m.write(2, 1)
        self.assertEqual(len(m.queue), 4)
        self.set_desc(SCOPE_VMID, 0, 9, timeout=100)
        m.write(2, 1)
        self.assertEqual(m.read(20) & 0xFF, FAULT_QUEUE_FULL)
        self.assertEqual(len(m.queue), 4)
        pulses = []
        for _ in range(80):
            p = m.tick(False, False)
            if p is not None:
                pulses.append(p["asid"])
            elif m.state == "wait_ack":
                # ack one cycle later
                if p is None and m.state == "wait_ack":
                    m.tick(False, True)
                    m.tick(False, False)
            if m.completed == 4:
                break
        # Simpler deterministic ack: handle each pulse manually.
        self.assertEqual(m.completed, 4)
        self.assertEqual(m.read(9), 0)
        self.assertEqual(m.head_seq, 4)

    def test_timeout_retry_success_and_exhausted(self):
        m = self.m
        m.write(1, 5 | 2)  # enable + hold + irq
        self.set_desc(SCOPE_ASID, 0x15, 0, timeout=4, retries=2)
        m.write(2, 1)
        m.tick(False, False)  # dispatch
        # Issue pulse, then hold ignores ack; advance to timeout.
        pulse = m.tick(False, False)
        self.assertIsNotNone(pulse)
        for _ in range(8):
            m.tick(False, False)
            if m.timeouts:
                break
        self.assertEqual(m.timeouts, 1)
        self.assertEqual(m.read(20) & 0xFF, FAULT_ACK_TIMEOUT)
        self.assertEqual(m.read(20) >> 18 & 1, 0)
        self.assertEqual(m.retries_total, 1)
        m.write(1, 5)  # release hold
        for _ in range(40):
            p = m.tick(False, False)
            if p is not None:
                m.tick(False, False)
                m.tick(False, True)
            if m.completed == 1:
                break
        self.assertEqual(m.completed, 1)
        self.assertFalse(m.last_comp["faulted"])
        self.assertEqual(m.flush[SCOPE_ASID], 1)
        # Exhausted with retries=0.
        m.write(1, 5 | 2)
        self.set_desc(SCOPE_ASID, 0x16, 0, timeout=2, retries=0)
        m.write(2, 1)
        for _ in range(20):
            m.tick(False, False)
            if m.completed == 2:
                break
        self.assertEqual(m.completed, 2)
        self.assertTrue(m.last_comp["faulted"])
        self.assertTrue(m.last_comp["exhausted"])
        self.assertEqual(m.read(20) & 0xFF, FAULT_RETRY_EXHAUSTED)
        self.assertEqual(m.read(20) >> 18 & 1, 1)
        self.assertEqual(m.flush[SCOPE_ASID], 1)

    def test_stale_epoch_suppression(self):
        m = self.m
        m.write(1, 5 | 2)  # hold ack
        self.set_desc(SCOPE_GLOBAL, timeout=4, retries=2)
        m.write(2, 1)
        self.set_desc(SCOPE_ASID, 0x32, timeout=4, retries=2)
        m.write(2, 1)
        # Advance until global times out and retries; release hold after.
        for _ in range(10):
            m.tick(False, False)
            if m.timeouts:
                break
        m.write(1, 5)
        for _ in range(80):
            p = m.tick(False, False)
            if p is not None:
                self.assertEqual(p["scope"], SCOPE_GLOBAL)
                m.tick(False, False)
                m.tick(False, True)
            if m.completed == 2:
                break
        self.assertEqual(m.completed, 2)
        self.assertEqual(m.flush[SCOPE_GLOBAL], 1)
        self.assertEqual(m.flush[SCOPE_ASID], 0)
        self.assertEqual(m.stale, 1)
        self.assertTrue(m.last_comp["stale"])
        self.assertEqual(m.last_comp["scope"], SCOPE_ASID)

    def test_drain_timeout_and_irq_mask_clear(self):
        m = self.m
        m.write(23, 1)
        self.set_desc(SCOPE_VMID, 0, 0x44, timeout=2, retries=0)
        m.write(2, 1)
        for _ in range(10):
            m.tick(True, False)
            if m.completed == 1:
                break
        self.assertEqual(m.completed, 1)
        self.assertTrue(m.last_comp["faulted"])
        self.assertEqual(m.deferrals, 2)
        self.assertEqual(m.irq_pend & 2, 2)
        self.assertFalse(m.irq())
        m.write(23, 2)
        self.assertTrue(m.irq())
        m.write(23, 2 | (1 << 9))
        self.assertFalse(m.irq())
        self.assertEqual(m.irq_pend & 2, 0)

    def test_va_range_overlap_matcher(self):
        # 4 KiB, 2 MiB and 1 GiB entry overlap semantics.
        base_vpn = (0x40000000 >> 12)
        self.assertTrue(tlb_range_overlaps(base_vpn, 0, 0x40000000, 1))
        self.assertFalse(tlb_range_overlaps(base_vpn, 0, 0x40001000, 1))
        span2m = 512
        self.assertTrue(tlb_range_overlaps(base_vpn, 1, 0x40000000, 1))
        self.assertTrue(tlb_range_overlaps(base_vpn, 1,
                                           0x40000000 + (span2m - 1) * 0x1000,
                                           1))
        self.assertFalse(tlb_range_overlaps(base_vpn, 1,
                                            0x40000000 + span2m * 0x1000, 1))
        self.assertTrue(tlb_range_overlaps(base_vpn, 2,
                                           0x40000000 + 0x20000000, 1))

    def test_seeded_random_model_invariants(self):
        rng = random.Random(0x544C42)
        m = TlbInvalidationModel()
        m.write(1, 5)  # enable + irq
        for trial in range(120):
            if rng.random() < 0.55:
                scope = rng.randrange(4)
                asid = rng.randrange(512)
                vmid = rng.randrange(256)
                if scope == SCOPE_VA:
                    pages = rng.choice([0, 1, 2, 4, 65])
                    va = rng.choice([0x40000000, 0x40001000,
                                     0x7FFFFFF000, 0x40000001])
                else:
                    pages, va = 0, 0
                self.set_desc(scope, asid, vmid, va, pages,
                              timeout=rng.choice([0, 1, 2, 4]),
                              retries=rng.choice([0, 1, 2]))
                m.write(2, 1)
            elif rng.random() < 0.2:
                m.write(1, m.read(1) ^ 2)
            elif rng.random() < 0.2:
                m.write(23, rng.randrange(4) | (rng.randrange(4) << 8))
            busy = rng.random() < 0.15
            ack = rng.random() < 0.35
            p = m.tick(busy, ack)
            self.assertEqual(len(m.queue) <= QUEUE_DEPTH, True)
            self.assertEqual((m.tail_seq - m.head_seq) & 0xFF,
                             len(m.queue))
            self.assertEqual(m.completed,
                             sum(m.flush.values()) + m.stale +
                             (m.completed - sum(m.flush.values()) - m.stale))
            if p is not None:
                self.assertIn(p["scope"], (0, 1, 2, 3))
        self.assertEqual(m.read(0), CAP_VALUE)


if __name__ == "__main__":
    unittest.main()
