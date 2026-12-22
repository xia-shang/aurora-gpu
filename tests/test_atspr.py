"""Unit tests for the independent bounded ATS/PRI reference model.

Run from the repository root::

    PYTHONPATH=sw:tests python3 -m unittest tests.test_atspr
"""

from __future__ import annotations

import random
import unittest

from atspr.model import (
    ACCESS_EXEC, ACCESS_READ, ACCESS_WRITE, AtsPriModel, CAP, CAP_VALUE,
    COMPLETED, COUNTERS, CTL, DESC, DOORBELL, EVENTS, FAULT_ACK_TIMEOUT,
    FAULT_BAD_DESC, FAULT_BAD_PERMISSION, FAULT_DISABLED, FAULT_NONE,
    FAULT_PERMISSION, FAULT_PRIVILEGE, FAULT_QUEUE_FULL,
    FAULT_RETRY_EXHAUSTED, FAULT_UNSUPPORTED_ACCESS,
    FAULT_UNSUPPORTED_FORM, FAULT_UNSUPPORTED_OPCODE, IRQ, LAST_COMPLETION,
    LAST_FAULT, OP_PRG, OP_PRGI, QUEUE, RANGE_TIMEOUT, RESP_FAILURE,
    RESP_SUCCESS, SCOPE_ASID, SCOPE_GLOBAL, SCOPE_VA, SCOPE_VMID, STATUS,
    VA_HI, VA_LO, make_desc, make_range_timeout, tags_desc,
)

# Permissions: R|U, W|R|U, X|U.
PERM_R = 0b1001
PERM_W = 0b1011
PERM_X = 0b1101
PERM_RWX = 0b1111


class AtsPriModelTests(unittest.TestCase):
    def new_model(self, enable=True, hold=False, irq=False):
        m = AtsPriModel()
        ctl = int(enable) | (int(hold) << 1) | (int(irq) << 2)
        m.host_write(CTL, ctl)
        return m

    def program(self, m, *, desc, va=0x40000000, pages=1,
                timeout=16, retries=2, doorbell=True, **kw):
        m.host_write(DESC, desc, **kw)
        m.host_write(VA_LO, va & 0xFFFFFFFF, **kw)
        m.host_write(VA_HI, (va >> 32) & 0xFFFFFFFF, **kw)
        m.host_write(RANGE_TIMEOUT,
                     make_range_timeout(pages=pages, timeout=timeout,
                                        retries=retries), **kw)
        if doorbell:
            m.host_write(DOORBELL, 1, **kw)

    def drain(self, m, cycles=200, *, prg_ready=True, inv_busy=False,
              inv_ack=False, start_block=False):
        for _ in range(cycles):
            if m.state == "idle" and not m.queue:
                return
            m.tick(None, 0, prg_ready=prg_ready, inv_busy=inv_busy,
                   inv_ack=inv_ack, start_block=start_block)
        raise AssertionError("model did not drain")

    def test_reset_capability_and_disabled_doorbell(self):
        m = AtsPriModel()
        self.assertEqual(m.read(CAP), CAP_VALUE)
        self.assertEqual(m.read(CTL), 0)
        self.assertEqual(m.read(STATUS) & 0x7, 0x4)  # idle/empty
        self.program(m, desc=tags_desc(SCOPE_ASID, 3, 0x11))
        self.assertEqual(m.read(EVENTS) & 0xFF, 1)
        self.assertEqual(m.read(EVENTS) >> 8 & 0xFF, 1)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, FAULT_DISABLED)
        self.assertEqual(m.read(LAST_FAULT) >> 8 & 0xFF, 0)
        self.assertEqual(m.read(QUEUE) & 0xFF, 0)
        self.assertEqual(m.read(QUEUE) >> 8 & 0xFF, 0)

    def test_descriptor_validation_fault_matrix(self):
        cases = [
            # (desc, pages, va, expected code)
            (make_desc(form=1), 1, 0x40000000,
             FAULT_UNSUPPORTED_FORM),
            (make_desc(opcode=2), 1, 0x40000000,
             FAULT_UNSUPPORTED_OPCODE),
            (make_desc(access=3), 1, 0x40000000,
             FAULT_UNSUPPORTED_ACCESS),
            (make_desc(perm=0, user=0), 1, 0x40000000,
             FAULT_BAD_PERMISSION),
            (make_desc(perm=0b0010, user=0), 1, 0x40000000,
             FAULT_BAD_PERMISSION),  # W without R
            (make_desc(perm=PERM_R, user=0), 1, 0x40000000,
             FAULT_PRIVILEGE),
            (make_desc(perm=PERM_R, access=ACCESS_WRITE), 1, 0x40000000,
             FAULT_PERMISSION),
            (make_desc(perm=PERM_R, access=ACCESS_EXEC), 1, 0x40000000,
             FAULT_PERMISSION),
            (make_desc(reserved=1), 1, 0x40000000, FAULT_BAD_DESC),
            (make_desc(opcode=OP_PRG, scope=SCOPE_ASID), 1, 0x40000000,
             FAULT_BAD_DESC),
            (make_desc(), 1, 0x40000001, FAULT_BAD_DESC),
            (make_desc(), 1, 1 << 39, FAULT_BAD_DESC),
            (make_desc(), 0, 0x40000000, FAULT_BAD_DESC),
            (make_desc(), 65, 0x40000000, FAULT_BAD_DESC),
            (make_desc(), 2, 0x7FFFFFF000, FAULT_BAD_DESC),
        ]
        for desc, pages, va, want in cases:
            with self.subTest(desc=hex(desc), pages=pages, va=hex(va)):
                m = self.new_model()
                m.host_write(DESC, desc)
                m.host_write(VA_LO, va & 0xFFFFFFFF)
                m.host_write(VA_HI, (va >> 32) & 0xFFFFFFFF)
                m.host_write(RANGE_TIMEOUT,
                             make_range_timeout(pages=pages, timeout=8,
                                                retries=0))
                m.host_write(DOORBELL, 1)
                self.assertEqual(m.read(LAST_FAULT) & 0xFF, want)
                self.assertEqual(m.read(QUEUE) & 0xFF, 0)
                self.assertEqual(m.read(QUEUE) >> 8 & 0xFF, 0)
                self.assertEqual(m.read(COMPLETED), 0)
                self.assertEqual(m.read(EVENTS) & 0xFF, 1)

    def test_range_reserved_and_valid_high_pages(self):
        m = self.new_model()
        m.host_write(DESC, make_desc())
        m.host_write(VA_LO, 0x40000000)
        m.host_write(VA_HI, 0)
        m.host_write(RANGE_TIMEOUT,
                     make_range_timeout(pages=1, timeout=8, retries=0,
                                        reserved=1))
        m.host_write(DOORBELL, 1)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, FAULT_BAD_DESC)
        # Maximum last page in the 39-bit Sv39 space with pages=1.
        self.program(m, desc=make_desc(perm=PERM_W,
                                       access=ACCESS_WRITE),
                     va=0x7FFFFFF000, pages=1, timeout=8, retries=0)
        self.drain(m)
        self.assertEqual(m.read(COMPLETED), 1)
        self.assertEqual(m.read(COUNTERS) & 0xFF, 1)

    def test_ordered_prg_responses_and_queue_capacity(self):
        m = self.new_model(hold=True)
        descs = [
            make_desc(asid=1, vmid=1, perm=PERM_R),
            make_desc(asid=2, vmid=2, perm=PERM_W,
                      access=ACCESS_WRITE),
            make_desc(asid=3, vmid=3, perm=PERM_X,
                      access=ACCESS_EXEC),
            make_desc(asid=4, vmid=4, perm=PERM_RWX,
                      access=ACCESS_READ),
        ]
        for i, d in enumerate(descs):
            self.program(m, desc=d, va=0x40000000 + i * 0x1000, pages=1,
                         timeout=200, retries=1)
        self.assertEqual(m.read(QUEUE) & 0xFF, 4)
        self.assertEqual(m.read(QUEUE) >> 24 & 0xFF, 4)
        # Fifth descriptor is rejected loudly without consuming a slot/seq.
        self.program(m, desc=descs[0], va=0x40008000, pages=1,
                     timeout=200, retries=1)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, FAULT_QUEUE_FULL)
        self.assertEqual(m.read(QUEUE) & 0xFF, 4)
        self.assertEqual(m.read(QUEUE) >> 8 & 0xFF, 4)
        # Release hold and record response completions in FIFO order.
        m.host_write(CTL, 1)
        self.drain(m)
        seen = [(c["seq"], c["opcode"], c["response"], c["epoch"])
                for c in m.completion_log]
        self.assertEqual([s[0] for s in seen], [0, 1, 2, 3])
        self.assertTrue(all(s[1] == OP_PRG for s in seen))
        self.assertTrue(all(s[2] == RESP_SUCCESS for s in seen))
        self.assertEqual([s[3] for s in seen], [1, 2, 3, 4])
        self.assertEqual(m.read(COMPLETED), 4)
        self.assertEqual(m.read(COUNTERS) & 0xFF, 4)
        self.assertEqual(m.read(QUEUE) >> 8 & 0xFF, 4)
        self.assertEqual(m.read(QUEUE) >> 16 & 0xFF, 4)
        self.assertEqual(m.read(LAST_COMPLETION) & 0xFF, 3)

    def test_prgi_scopes_and_shared_ack_coordination(self):
        m = self.new_model()
        scopes = [
            (SCOPE_VA, 0x40000000, 2, 5, 0x11),
            (SCOPE_ASID, 0, 1, 0x22, 0x11),
            (SCOPE_VMID, 0, 1, 0x05, 0x33),
            (SCOPE_GLOBAL, 0, 1, 0, 0),
        ]
        seen = []
        for scope, va, pages, asid, vmid in scopes:
            d = make_desc(opcode=OP_PRGI, scope=scope, asid=asid, vmid=vmid,
                          perm=PERM_R)
            self.program(m, desc=d, va=va, pages=pages, timeout=16,
                         retries=1, doorbell=False)
            m.host_write(DOORBELL, 1)
            # Dispatch cycle: pulse appears when invBusy is low.
            m.tick(None, 0, inv_busy=False, inv_ack=False)
            if m.last_inv is not None:
                seen.append(m.last_inv)
            # Wait for ack with hold=0; ack immediately next cycle.
            for _ in range(10):
                if m.state == "idle" and not m.queue:
                    break
                m.tick(None, 0, inv_busy=False, inv_ack=True)
                if m.last_inv is not None:
                    seen.append(m.last_inv)
            self.assertEqual(m.state, "idle")
            self.assertEqual(m.last_comp["opcode"], OP_PRGI)
            self.assertEqual(m.last_comp["scope"], scope)
            self.assertEqual(m.last_comp["response"], RESP_SUCCESS)
        self.assertEqual([x["scope"] for x in seen],
                         [SCOPE_VA, SCOPE_ASID, SCOPE_VMID, SCOPE_GLOBAL])
        self.assertEqual(seen[0]["va"], 0x40000000)
        self.assertEqual(seen[0]["pages"], 2)
        self.assertEqual(seen[0]["asid"], 5)
        self.assertEqual(seen[0]["vmid"], 0x11)
        self.assertEqual(seen[1]["asid"], 0x22)
        self.assertEqual(seen[2]["vmid"], 0x33)
        self.assertEqual(m.read(COMPLETED), 4)
        self.assertEqual(m.read(COUNTERS) >> 8 & 0xFF, 4)

    def test_stale_epoch_suppression_of_queued_prgi(self):
        m = self.new_model()
        # Hold the global PRGI in dispatch via inv_busy while queuing an ASID
        # PRGI behind it.
        d_global = make_desc(opcode=OP_PRGI, scope=SCOPE_GLOBAL,
                             perm=PERM_R)
        self.program(m, desc=d_global, va=0, pages=1, timeout=64,
                     retries=0, doorbell=False, inv_busy=True)
        m.host_write(DOORBELL, 1, inv_busy=True)
        # Let it enter dispatch (blocked by inv_busy).
        for _ in range(3):
            m.tick(None, 0, inv_busy=True, inv_ack=False)
        self.assertEqual(m.state, "inv_dispatch")
        d_asid = make_desc(opcode=OP_PRGI, scope=SCOPE_ASID, asid=7,
                           vmid=2, perm=PERM_R)
        self.program(m, desc=d_asid, va=0, pages=1, timeout=64, retries=0,
                     doorbell=False, inv_busy=True)
        m.host_write(DOORBELL, 1, inv_busy=True)
        self.assertEqual(len(m.queue), 2)
        # Complete global, then the queued ASID descriptor must retire stale
        # with no invalidation pulse.
        pulses = []
        for _ in range(50):
            m.tick(None, 0, inv_busy=False, inv_ack=True)
            if m.last_inv is not None:
                pulses.append(dict(m.last_inv))
            if not m.queue and m.state == "idle":
                break
        self.assertEqual(len(pulses), 1)
        self.assertEqual(pulses[0]["scope"], SCOPE_GLOBAL)
        self.assertEqual(m.read(COMPLETED), 2)
        self.assertEqual(m.read(EVENTS) >> 24 & 0xFF, 1)
        lc = m.read(LAST_COMPLETION)
        self.assertEqual(lc & 0xFF, 1)
        self.assertEqual(lc >> 10 & 3, SCOPE_ASID)
        self.assertTrue((lc >> 14) & 1)  # stale
        self.assertFalse((lc >> 15) & 1)

    def test_prg_response_timeout_retry_and_terminal(self):
        m = self.new_model(hold=True)
        self.program(m, desc=make_desc(asid=5, vmid=6, perm=PERM_R),
                     va=0x40000000, pages=1, timeout=6, retries=2,
                     doorbell=False)
        m.host_write(DOORBELL, 1)
        # Let two timeout/retry events happen under hold, then release.
        for _ in range(80):
            m.tick(None, 0, prg_ready=True)
            if m.timeouts >= 2:
                break
        self.assertEqual(m.timeouts, 2)
        self.assertEqual(m.retries_total, 2)
        self.assertEqual(m.last_fault["code"], FAULT_ACK_TIMEOUT)
        self.assertFalse(m.last_fault["terminal"])
        self.assertEqual(m.last_fault["attempt"], 2)
        m.host_write(CTL, 1)  # release hold
        self.drain(m)
        self.assertEqual(m.completed, 1)
        self.assertEqual(m.prg_ok, 1)
        self.assertEqual(m.last_comp["retries"], 2)
        self.assertEqual(m.last_comp["response"], RESP_SUCCESS)

        # Terminal retry exhaustion with zero retries.
        m2 = self.new_model(hold=True)
        self.program(m2, desc=make_desc(asid=9, vmid=1, perm=PERM_R),
                     va=0x50000000, pages=1, timeout=4, retries=0,
                     doorbell=False)
        m2.host_write(DOORBELL, 1)
        for _ in range(40):
            m2.tick(None, 0, prg_ready=True)
            if m2.completed:
                break
        self.assertEqual(m2.completed, 1)
        self.assertEqual(m2.last_fault["code"], FAULT_RETRY_EXHAUSTED)
        self.assertTrue(m2.last_fault["terminal"])
        self.assertEqual(m2.last_fault["attempt"], 1)
        self.assertTrue(m2.last_comp["faulted"])
        self.assertTrue(m2.last_comp["exhausted"])
        self.assertEqual(m2.last_comp["response"], RESP_FAILURE)
        self.assertEqual(m2.prg_ok, 0)
        self.assertEqual(m2.faults, 1)

    def test_invalidation_backpressure_timeout_retry_and_terminal(self):
        m = self.new_model()
        d = make_desc(opcode=OP_PRGI, scope=SCOPE_ASID, asid=3, vmid=4,
                      perm=PERM_R)
        self.program(m, desc=d, va=0, pages=1, timeout=5, retries=2,
                     doorbell=False)
        m.host_write(DOORBELL, 1)
        # inv_busy in dispatch causes backpressure then timeout/retry.
        for _ in range(80):
            m.tick(None, 0, inv_busy=True, inv_ack=False)
            if m.timeouts >= 2:
                break
        self.assertEqual(m.timeouts, 2)
        self.assertEqual(m.retries_total, 2)
        self.assertGreaterEqual(m.backpressure, 2)
        # Release busy and acknowledge -> clean completion.
        for _ in range(30):
            m.tick(None, 0, inv_busy=False, inv_ack=True)
            if not m.queue and m.state == "idle":
                break
        self.assertEqual(m.completed, 1)
        self.assertEqual(m.prgi_ok, 1)
        self.assertEqual(m.last_comp["retries"], 2)

        # Terminal invalidation timeout with retries=0 and no ack.
        m2 = self.new_model()
        self.program(m2, desc=d, va=0, pages=1, timeout=4, retries=0,
                     doorbell=False)
        m2.host_write(DOORBELL, 1)
        for _ in range(40):
            m2.tick(None, 0, inv_busy=False, inv_ack=False)
            if m2.completed:
                break
        self.assertEqual(m2.completed, 1)
        self.assertEqual(m2.last_fault["code"], FAULT_RETRY_EXHAUSTED)
        self.assertTrue(m2.last_comp["faulted"])
        self.assertEqual(m2.prgi_ok, 0)

    def test_start_block_priority_and_backpressure(self):
        m = self.new_model()
        d = make_desc(opcode=OP_PRGI, scope=SCOPE_GLOBAL, perm=PERM_R)
        self.program(m, desc=d, va=0, pages=1, timeout=64, retries=0,
                     doorbell=False, start_block=True)
        m.host_write(DOORBELL, 1, start_block=True)
        for _ in range(5):
            m.tick(None, 0, start_block=True)
        self.assertEqual(m.state, "idle")
        self.assertEqual(len(m.queue), 1)
        self.assertGreaterEqual(m.backpressure, 5)
        # Release priority; pulse and complete with ack.
        for _ in range(20):
            m.tick(None, 0, start_block=False, inv_busy=False, inv_ack=True)
            if not m.queue and m.state == "idle":
                break
        self.assertEqual(m.completed, 1)
        self.assertEqual(m.prgi_ok, 1)

    def test_irq_pending_mask_w1c(self):
        m = self.new_model(irq=False)
        m.host_write(IRQ, 3)
        self.assertEqual(m.read(IRQ), 3)
        # Completion event sets pending bit0 even with IRQ disabled.
        self.program(m, desc=make_desc(perm=PERM_R), va=0x40000000, pages=1,
                     timeout=8, retries=0)
        self.drain(m)
        self.assertEqual(m.read(IRQ) >> 8 & 3, 1)
        self.assertFalse(m.last_irq)
        # Enable IRQ output; completion pending bit0 is masked in.
        m.host_write(CTL, 1 | (1 << 2))
        self.assertTrue(m.last_irq)
        # W1C clears pending; fault event sets bit1.
        m.host_write(IRQ, 3 | (1 << 8))
        self.assertEqual(m.read(IRQ) >> 8 & 3, 0)
        # Disable and doorbell for a guaranteed disabled reject fault.
        m.host_write(CTL, 0 | (1 << 2))
        m.host_write(DOORBELL, 1)
        self.assertEqual(m.read(IRQ) >> 8 & 3, 2)
        self.assertTrue(m.last_irq)
        # W1C both bits; mask off fault bit and ensure output low.
        m.host_write(IRQ, 1 | (1 << 8) | (1 << 9))
        self.assertEqual(m.read(IRQ) >> 8 & 3, 0)
        self.assertFalse(m.last_irq)

    def test_8bit_counter_wrap_and_peak(self):
        m = self.new_model(hold=True)
        for i in range(4):
            self.program(m, desc=make_desc(asid=i, vmid=i, perm=PERM_R),
                         va=0x40000000 + i * 0x1000, pages=1, timeout=200,
                         retries=0, doorbell=False)
            m.host_write(DOORBELL, 1)
        self.assertEqual(m.read(QUEUE) >> 24 & 0xFF, 4)
        m.host_write(CTL, 1)
        self.drain(m)
        self.assertEqual(m.completed, 4)
        self.assertEqual(m.read(COUNTERS) & 0xFF, 4)

    def test_random_prg_prgi_sequence_matches_fifo_invariants(self):
        rng = random.Random(20261221)
        for _ in range(8):
            m = self.new_model()
            submitted = 0
            for step in range(120):
                if rng.random() < 0.35:
                    is_inv = rng.random() < 0.4
                    scope = rng.choice([SCOPE_GLOBAL, SCOPE_VMID,
                                        SCOPE_ASID, SCOPE_VA])
                    if is_inv:
                        desc = make_desc(opcode=OP_PRGI, scope=scope,
                                         asid=rng.randrange(512),
                                         vmid=rng.randrange(256),
                                         perm=PERM_R)
                    else:
                        desc = make_desc(scope=SCOPE_GLOBAL,
                                         asid=rng.randrange(512),
                                         vmid=rng.randrange(256),
                                         perm=PERM_R)
                    va = (rng.randrange(1 << 20) << 12) & 0x7FFFFFF000
                    self.program(m, desc=desc, va=va, pages=1,
                                 timeout=rng.randint(4, 20),
                                 retries=rng.randint(0, 2), doorbell=False)
                    before_tail = m.read(QUEUE) >> 8 & 0xFF
                    m.host_write(DOORBELL, 1)
                    after_tail = m.read(QUEUE) >> 8 & 0xFF
                    if after_tail != before_tail:
                        submitted += 1
                else:
                    inv_busy = rng.random() < 0.2
                    inv_ack = rng.random() < 0.6
                    m.tick(None, 0, prg_ready=True, inv_busy=inv_busy,
                           inv_ack=inv_ack)
                self.assertLessEqual(len(m.queue), 4)
                self.assertEqual(m.read(QUEUE) & 0xFF, len(m.queue))
            # Drain remainder.
            for _ in range(400):
                if not m.queue and m.state == "idle":
                    break
                m.tick(None, 0, prg_ready=True, inv_busy=False, inv_ack=True)
            self.assertEqual(m.completed, submitted)
            self.assertEqual(len(m.completion_log), submitted)


if __name__ == "__main__":
    unittest.main()
