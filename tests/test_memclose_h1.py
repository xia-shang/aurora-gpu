"""Batch-14 H1: ATS/PRI race, timeout/retry and per-VMID invalidation closure.

Uses the independent cycle model in ``tests/atspr/model.py`` plus a
race-oriented scoreboard checking ordered/duplicate/late response behavior,
timeout/retry/terminal evidence, stale epoch suppression, per-VMID
invalidation isolation, drain/fence ordering and duplicate-ack immunity.
"""

from __future__ import annotations

import random
import unittest

from atspr.model import (
    ACCESS_EXEC, ACCESS_READ, ACCESS_WRITE, AtsPriModel, CAP, CAP_VALUE,
    COMPLETED, COUNTERS, CTL, DESC, DOORBELL, EVENTS, FAULT_ACK_TIMEOUT,
    FAULT_BAD_DESC, FAULT_NONE, FAULT_QUEUE_FULL, FAULT_RETRY_EXHAUSTED,
    FAULT_UNSUPPORTED_FORM, IRQ, LAST_COMPLETION, LAST_FAULT, OP_PRG,
    OP_PRGI, QUEUE, RANGE_TIMEOUT, RESP_FAILURE, RESP_SUCCESS, SCOPE_ASID,
    SCOPE_GLOBAL, SCOPE_VA, SCOPE_VMID, STATUS, VA_HI, VA_LO, make_desc,
    make_range_timeout,
)

PERM_R, PERM_W, PERM_X, PERM_RWX = 0b1001, 0b1011, 0b1101, 0b1111


class AtsRaceScoreboard:
    """Independent invariant tracker over model-visible events."""

    def __init__(self) -> None:
        self.accepted = 0
        self.completed = 0
        self.last_seq = -1
        self.pulses: list[dict] = []
        self.responses: list[dict] = []

    def observe(self, m: AtsPriModel, before: dict) -> None:
        # New completions append exactly one increasing seq.
        while self.completed < len(m.completion_log):
            c = m.completion_log[self.completed]
            self.completed += 1
            if self.last_seq >= 0:
                # 8-bit wrapping sequence must advance by exactly one.
                assert c["seq"] == ((self.last_seq + 1) & 0xFF), (
                    c, self.last_seq)
            self.last_seq = c["seq"]
            if c["stale"]:
                assert c["response"] == RESP_SUCCESS, c
                assert c["retries"] == 0, c
            if c["faulted"]:
                assert c["exhausted"] and c["response"] == RESP_FAILURE, c
                assert c["stale"] is False, c
        if m.last_inv is not None:
            self.pulses.append(dict(m.last_inv))
        if m.last_prg is not None:
            # Record one entry per cycle the response is presented; the
            # caller correlates acceptance with completion/retire.
            self.responses.append(dict(m.last_prg))
        # Queue/sequence conservations.
        assert len(m.queue) <= 4
        assert m.tail_seq == ((m.head_seq + len(m.queue)) & 0xFF)
        assert m.completed == len(m.completion_log)
        assert m.completed >= 0

    def drain(self, m: AtsPriModel, limit: int = 5000) -> None:
        for _ in range(limit):
            before = {"q": len(m.queue)}
            m.tick(None, 0, prg_ready=True, inv_busy=False, inv_ack=True,
                   start_block=False)
            self.observe(m, before)
            if m.state == "idle" and not m.queue:
                return
        raise AssertionError("model did not drain")


class AtsRaceTests(unittest.TestCase):
    def enabled_model(self, hold=False, irq=False):
        m = AtsPriModel()
        m.host_write(CTL, 1 | (int(hold) << 1) | (int(irq) << 2))
        return m

    def push(self, m: AtsPriModel, *, desc, va=0x40000000, pages=1,
             timeout=16, retries=1, inv_busy=False, prg_ready=True,
             start_block=False):
        kw = dict(prg_ready=prg_ready, inv_busy=inv_busy, inv_ack=True,
                  start_block=start_block)
        for idx, val in ((DESC, desc), (VA_LO, va & 0xFFFFFFFF),
                         (VA_HI, (va >> 32) & 0xFFFFFFFF),
                         (RANGE_TIMEOUT,
                          make_range_timeout(pages, timeout, retries)),
                         (DOORBELL, 1)):
            m.tick(idx, val, **kw)
            m.tick(None, 0, **kw)

    def test_unordered_forms_rejected_and_ordered_fifo_no_duplicates(self):
        m = self.enabled_model()
        for form in (1, 2, 3):
            self.push(m, desc=make_desc(form=form))
            self.assertEqual(m.read(LAST_FAULT) & 0xFF,
                             FAULT_UNSUPPORTED_FORM)
            self.assertEqual(m.read(QUEUE) & 0xFF, 0)
            self.assertEqual(m.read(QUEUE) >> 8 & 0xFF, 0)
        self.assertEqual(m.read(EVENTS) >> 8 & 0xFF, 3)
        sb = AtsRaceScoreboard()
        # Hold acceptance to queue four ordered descriptors, then drain.
        m.host_write(CTL, 1 | 2)
        for i in range(4):
            self.push(m, desc=make_desc(
                0, ACCESS_WRITE if i == 1 else (ACCESS_EXEC if i == 2 else 0),
                PERM_W if i == 1 else (PERM_X if i == 2 else PERM_R),
                asid=10 + i, vmid=0x20 + i, user=1),
                va=0x40000000 + i * 0x1000, pages=1 + i, timeout=200,
                retries=0)
        self.assertEqual(m.read(QUEUE) & 0xFF, 4)
        self.push(m, desc=make_desc(asid=9, vmid=9), va=0x40008000,
                  timeout=200, retries=0)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, FAULT_QUEUE_FULL)
        self.assertEqual(m.read(QUEUE) & 0xFF, 4)
        self.assertEqual(m.read(QUEUE) >> 8 & 0xFF, 4)
        # Release hold via observed ticks so response 0 is captured.
        m.tick(CTL, 5, prg_ready=True, inv_ack=True)
        sb.observe(m, {})
        m.tick(None, 0, prg_ready=True, inv_ack=True)
        sb.observe(m, {})
        for _ in range(300):
            m.tick(None, 0, prg_ready=True, inv_ack=True)
            sb.observe(m, {})
            if m.state == "idle" and not m.queue:
                break
        self.assertEqual([c["seq"] for c in m.completion_log],
                         [0, 1, 2, 3])
        self.assertEqual([c["response"] for c in m.completion_log],
                         [RESP_SUCCESS] * 4)
        # Responses were presented in strict sequence order; after completion
        # repeated idle ticks with ready high produce no further response.
        offered = []
        for r in sb.responses:
            if not offered or offered[-1] != (r["seq"], r["asid"], r["vmid"]):
                offered.append((r["seq"], r["asid"], r["vmid"]))
        self.assertEqual([x[0] for x in offered[:4]], [0, 1, 2, 3])
        self.assertEqual(len(m.completion_log), 4)
        self.assertEqual(m.read(LAST_COMPLETION) & 0xFF, 3)
        self.assertEqual(m.read(QUEUE) >> 16 & 0xFF, 4)
        count_before = len(m.completion_log)
        for _ in range(20):
            m.tick(None, 0, prg_ready=True, inv_ack=True)
        self.assertEqual(len(m.completion_log), count_before)
        self.assertIsNone(m.last_prg)
        self.assertEqual(m.read(STATUS) & 0x7, 0x5)

    def test_response_hold_timeout_retry_terminal_and_late_ready(self):
        # Retry path: hold 2 times then release for clean completion.
        m = self.enabled_model()
        self.push(m, desc=make_desc(asid=1, vmid=2), va=0x41000000,
                  timeout=5, retries=2, prg_ready=False)
        for _ in range(200):
            m.tick(None, 0, prg_ready=False, inv_ack=True)
            if m.timeouts >= 2:
                break
        self.assertEqual(m.timeouts, 2)
        self.assertEqual(m.retries_total, 2)
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, FAULT_ACK_TIMEOUT)
        self.assertEqual(m.read(LAST_FAULT) >> 20 & 1, 0)
        self.assertEqual(m.read(LAST_FAULT) >> 24 & 0xFF, 2)
        self.assertEqual(m.read(STATUS) >> 7 & 1, 1)
        # Release and accept exactly once, with retry evidence preserved.
        for _ in range(20):
            m.tick(None, 0, prg_ready=True, inv_ack=True)
            if m.completed:
                break
        self.assertEqual(m.completed, 1)
        lc = m.last_comp
        self.assertEqual((lc["seq"], lc["response"], lc["faulted"],
                          lc["exhausted"], lc["retries"]),
                         (0, RESP_SUCCESS, False, False, 2))
        for _ in range(10):
            m.tick(None, 0, prg_ready=True, inv_ack=True)
        self.assertIsNone(m.last_prg)
        self.assertEqual(m.completed, 1)

        # Terminal path with ready asserted while held: exactly one failure
        # response code 2, then no late clean response after retirement.
        m = self.enabled_model(hold=True)
        self.push(m, desc=make_desc(asid=3, vmid=4), va=0x42000000,
                  timeout=4, retries=0)
        saw_failure = False
        for _ in range(100):
            m.tick(None, 0, prg_ready=True, inv_ack=True)
            if m.last_prg is not None and \
                    m.last_prg["responseCode"] == RESP_FAILURE:
                saw_failure = True
            if m.completed:
                break
        self.assertTrue(saw_failure)
        self.assertEqual(m.completed, 1)
        self.assertEqual(m.last_comp["response"], RESP_FAILURE)
        self.assertTrue(m.last_comp["faulted"])
        self.assertTrue(m.last_comp["exhausted"])
        self.assertEqual(m.read(LAST_FAULT) & 0xFF, FAULT_RETRY_EXHAUSTED)
        self.assertEqual(m.read(LAST_FAULT) >> 20 & 1, 1)
        m.host_write(CTL, 5)  # release hold
        for _ in range(10):
            m.tick(None, 0, prg_ready=True, inv_ack=True)
        self.assertIsNone(m.last_prg)
        self.assertEqual(m.completed, 1)

    def test_per_vmid_invalidation_closure_and_stale_suppression(self):
        m = self.enabled_model()
        sb = AtsRaceScoreboard()
        vmids = [0x01, 0x22, 0x7F, 0xFF]
        pulses = []
        for i, vmid in enumerate(vmids):
            before = m.completed
            self.push(m, desc=make_desc(asid=0x20 + i, vmid=vmid),
                      va=0x43000000 + i * 0x1000, timeout=64, retries=0,
                      start_block=True)
            self.push(m, desc=make_desc(OP_PRGI, 0, PERM_R, 0, SCOPE_VMID,
                                        0x30 + i, vmid, 1),
                      va=0, pages=1, timeout=64, retries=0,
                      start_block=True)
            for _ in range(300):
                m.tick(None, 0, prg_ready=True, inv_busy=False, inv_ack=True,
                       start_block=False)
                if m.last_inv is not None:
                    pulses.append(dict(m.last_inv))
                sb.observe(m, {})
                if m.completed == before + 2 and m.state == "idle" and \
                        not m.queue:
                    break
            self.assertEqual(m.completed, before + 2, f"vmid {vmid:#x}")
        self.assertEqual([p["scope"] for p in pulses],
                         [SCOPE_VMID] * 4)
        self.assertEqual([p["vmid"] for p in pulses], vmids)
        self.assertEqual(m.completed, 8)
        self.assertEqual(m.prg_ok, 4)
        self.assertEqual(m.prgi_ok, 4)
        # Global invalidation suppresses queued non-global VMID/ASID/VA PRGI.
        for _ in range(20):
            m.tick(None, 0, prg_ready=True, inv_busy=True, inv_ack=True)
        self.push(m, desc=make_desc(OP_PRGI, 0, PERM_R, 0, SCOPE_GLOBAL),
                  va=0, pages=1, timeout=64, retries=0, inv_busy=True)
        for scope, asid, vmid in ((SCOPE_VMID, 0, 0x0C),
                                  (SCOPE_ASID, 4, 0x0D),
                                  (SCOPE_VA, 5, 0x0E)):
            self.push(m, desc=make_desc(OP_PRGI, 0, PERM_R, 0, scope,
                                        asid, vmid, 1),
                      va=0x44000000, pages=1, timeout=64, retries=0,
                      inv_busy=True)
        self.assertEqual(m.read(QUEUE) & 0xFF, 4)
        stale_before = m.stale
        pulses.clear()
        for _ in range(500):
            m.tick(None, 0, prg_ready=True, inv_busy=False, inv_ack=True)
            if m.last_inv is not None:
                pulses.append(dict(m.last_inv))
            if m.state == "idle" and not m.queue:
                break
        self.assertEqual(len(pulses), 1)
        self.assertEqual(pulses[0]["scope"], SCOPE_GLOBAL)
        self.assertEqual(m.stale - stale_before, 3)
        self.assertEqual(len(m.completion_log), 12)
        # New descriptor after the global epoch applies cleanly.
        self.push(m, desc=make_desc(OP_PRGI, 0, PERM_R, 0, SCOPE_VMID,
                                    6, 0x0F, 1),
                  va=0, pages=1, timeout=64, retries=0, start_block=True)
        seen_after = None
        for _ in range(100):
            m.tick(None, 0, prg_ready=True, inv_busy=False, inv_ack=True,
                   start_block=False)
            if m.last_inv is not None:
                seen_after = dict(m.last_inv)
            if m.state == "idle" and not m.queue:
                break
        self.assertIsNotNone(seen_after)
        self.assertEqual(seen_after["vmid"], 0x0F)

    def test_start_block_drain_fence_and_duplicate_ack_immunity(self):
        m = self.enabled_model()
        # startBlock fences dispatch and counts backpressure.
        self.push(m, desc=make_desc(OP_PRGI, 0, PERM_R, 0, SCOPE_ASID,
                                    7, 0x11, 1), va=0, pages=1,
                  timeout=64, retries=0, start_block=True)
        bp = m.backpressure
        pulses = []
        for _ in range(10):
            m.tick(None, 0, prg_ready=True, inv_busy=False, inv_ack=True,
                   start_block=True)
            if m.last_inv is not None:
                pulses.append(dict(m.last_inv))
        self.assertEqual(pulses, [])
        self.assertGreaterEqual(m.backpressure - bp, 10)
        # Release: one pulse, one completion.
        for _ in range(50):
            m.tick(None, 0, prg_ready=True, inv_busy=False, inv_ack=True,
                   start_block=False)
            if m.last_inv is not None:
                pulses.append(dict(m.last_inv))
            if m.state == "idle" and not m.queue:
                break
        self.assertEqual(len(pulses), 1)
        self.assertEqual(pulses[0]["scope"], SCOPE_ASID)
        self.assertEqual(pulses[0]["asid"], 7)
        # Duplicate/late acks while idle are ignored.
        done = m.completed
        pcount = len(pulses)
        for _ in range(10):
            m.tick(None, 0, prg_ready=True, inv_busy=False, inv_ack=True)
            if m.last_inv is not None:
                pulses.append(dict(m.last_inv))
        self.assertEqual(len(pulses), pcount)
        self.assertEqual(m.completed, done)
        # Hold freezes clean retirement then drains in FIFO order.
        m.host_write(CTL, 7)
        for i in range(2):
            self.push(m, desc=make_desc(0, 0, PERM_R, 0, 0, 0x51 + i,
                                        1 + i, 1),
                      va=0x45000000 + i * 0x1000, timeout=200, retries=0)
        snapshot = m.completed
        for _ in range(8):
            m.tick(None, 0, prg_ready=True, inv_ack=True)
        self.assertEqual(m.completed, snapshot)
        seq0 = m.head_seq
        m.host_write(CTL, 5)
        for _ in range(300):
            m.tick(None, 0, prg_ready=True, inv_ack=True)
            if m.state == "idle" and not m.queue:
                break
        self.assertEqual(m.completed, snapshot + 2)
        self.assertEqual(m.completion_log[-2]["seq"], seq0)
        self.assertEqual(m.completion_log[-1]["seq"], (seq0 + 1) & 0xFF)
        self.assertEqual(m.head_seq, m.tail_seq)
        self.assertEqual(m.read(STATUS) & 0x7, 0x5)

    def test_seeded_random_races_match_fifo_invariants(self):
        rng = random.Random(0xA751)
        for trial in range(6):
            m = self.enabled_model()
            sb = AtsRaceScoreboard()
            st = rng.getrandbits(32)
            for step in range(900):
                st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
                op = st & 0xFF
                kw = dict(prg_ready=(rng.randrange(4) != 0),
                          inv_busy=(rng.randrange(5) == 0),
                          inv_ack=(rng.randrange(5) != 0),
                          start_block=(rng.randrange(7) == 0))
                if step % 17 == 0:
                    # occasionally toggle hold/drain via host CTL write
                    hold = 1 if rng.randrange(3) == 0 else 0
                    m.tick(CTL, 1 | (hold << 1) | 4, **kw)
                    m.tick(None, 0, **kw)
                elif op < 14 and len(m.queue) < 4:
                    is_prgi = rng.randrange(3) == 0
                    if is_prgi:
                        scope = rng.choice([SCOPE_GLOBAL, SCOPE_VMID,
                                            SCOPE_ASID, SCOPE_VA])
                        desc = make_desc(OP_PRGI, 0, PERM_R, 0, scope,
                                         rng.randrange(512),
                                         rng.randrange(256), 1)
                        va = (0x40000000 + rng.randrange(64) * 0x1000
                              if scope == SCOPE_VA else 0)
                    else:
                        perm, acc = rng.choice([
                            (PERM_R, ACCESS_READ),
                            (PERM_W, ACCESS_WRITE),
                            (PERM_X, ACCESS_EXEC),
                            (PERM_RWX, ACCESS_WRITE)])
                        desc = make_desc(0, acc, perm, 0, 0,
                                         rng.randrange(512),
                                         rng.randrange(256), 1)
                        va = 0x40000000 + rng.randrange(64) * 0x1000
                    for idx, val in (
                            (DESC, desc),
                            (VA_LO, va & 0xFFFFFFFF),
                            (VA_HI, (va >> 32) & 0xFFFFFFFF),
                            (RANGE_TIMEOUT,
                             make_range_timeout(1 + rng.randrange(4),
                                                1 + rng.randrange(8),
                                                rng.randrange(3))),
                            (DOORBELL, 1)):
                        m.tick(idx, val, **kw)
                        m.tick(None, 0, **kw)
                else:
                    m.tick(None, 0, **kw)
                sb.observe(m, {})
            m.host_write(CTL, 5)
            sb.drain(m)
            self.assertEqual(m.head_seq, m.tail_seq, f"trial {trial}")
            self.assertEqual(m.completed, len(m.completion_log))
            self.assertEqual(m.read(STATUS) & 0x6, 0x4)
            # Clean drain must not leave IRQ pending artefacts inconsistent
            # with counters.
            self.assertEqual(m.read(COMPLETED), m.completed & 0xFFFFFFFF)
            self.assertEqual(m.read(COUNTERS) & 0xFF, m.prg_ok & 0xFF)


if __name__ == "__main__":
    unittest.main()
