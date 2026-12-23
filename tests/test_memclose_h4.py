"""Batch-14 H4: coherent fabric / coherence race matrix closure.

Builds an independent fabric/participant model over the cycle-level
CohIoCoordinator model (``tests/test_coh_io_model.py``) covering host store,
L2 dirty write-back, CP/CU/MCU/DMA participant caches, FLUSH/FENCE ordering,
per-domain epoch races, timeout/retry late-ack races and recovery.
"""

from __future__ import annotations

import random
import unittest

from test_coh_io_model import (
    CAP_VALUE, CMD_FENCE, CMD_FLUSH, CMD_INVALIDATE, FAULT_ACK_TIMEOUT,
    FAULT_RETRY_EXHAUSTED, MST_CP, MST_CU, MST_DMA, MST_ID_L2, MST_MCU,
    CohIoModel, make_desc,
)

# Host window word indices (same contract as COH_IO_*).
CAP, CTL, DOORBELL, DESC, TIMEOUT, FENCE_SEQ, FENCE_ACK = 0, 1, 2, 3, 4, 5, 6
STATUS, QCOUNT, QSEQ, COMPLETED, INV, FLUSH, FENCE = 7, 8, 9, 10, 11, 12, 13
ACK_CP, ACK_CU, ACK_MCU, ACK_DMA = 14, 15, 16, 17
TIMEOUTS, FAULTS, LAST_FAULT, LAST_COMP, EPOCH, IRQ = 18, 19, 20, 21, 22, 23

MASTER_NAMES = ("cp", "cu", "mcu", "dma")


class RaceFabric:
    """Coordinator + host/L2/participant cache model with exact race hooks."""

    def __init__(self, *, l2_active=True, delays=None, l2_delay=2):
        self.m = CohIoModel()
        self.l2_active_flag = l2_active
        self.m.l2_enabled = l2_active
        self.delays = delays or {MST_CP: 1, MST_CU: 3, MST_MCU: 2,
                                 MST_DMA: 4}
        self.l2_delay = l2_delay
        self.ack_disable: set[int] = set()
        self.hold_ack = False
        self.cycle = 0
        self.ack_at: dict[int, int] = {}
        self.l2_ack_at: int | None = None
        self.events: list[tuple[int, int, int]] = []
        self.l2_events: list[int] = []
        self.prev_l2_req = False
        self.backing: dict[int, int] = {}
        self.l2_dirty: dict[int, int] = {}
        self.caches: list[dict[tuple[int, int], int]] = [
            {} for _ in range(4)]  # CP, CU, MCU, DMA
        self.pending_inv: list[int] = []
        self.timeouts_seen = 0
        self.late_ack_ignored = 0
        self.duplicate_ack_ignored = 0
        self.l2_writebacks: list[int] = []
        self.l2_ack_count = 0

    # -------------------------------------------------------- host/participants
    def enable(self, irq=False):
        self.write(IRQ, 3)
        self.write(CTL, 1 | (2 if self.hold_ack else 0) | (4 if irq else 0))

    def host_store(self, line: int, value: int) -> None:
        """Host coherent store: L2 dirty copy is written back first."""
        if line in self.l2_dirty:
            self.backing[line] = self.l2_dirty.pop(line)
            self.l2_writebacks.append(self.cycle)
        self.backing[line] = value & 0xFFFFFFFF

    def participant_read(self, idx: int, line: int, domain: int) -> int:
        key = (domain, line)
        if key in self.caches[idx]:
            return self.caches[idx][key]
        return self.backing.get(line, 0)

    def participant_write(self, idx: int, line: int, domain: int, value: int):
        self.caches[idx][(domain, line)] = value & 0xFFFFFFFF
        self.l2_dirty[line] = value & 0xFFFFFFFF

    def _l2_writeback(self):
        if self.l2_dirty:
            for line, value in sorted(self.l2_dirty.items()):
                self.backing[line] = value
            self.l2_dirty.clear()

    # ------------------------------------------------------------------- driver
    def step(self, *, host_wr=None, host_data=0, force_ack=None,
             extra_mst_ack=False, extra_l2_ack=False):
        m = self.m
        old_state, old_sel = m.state, m.active_sel
        hold_now = m.hold_ack
        mst_ack = extra_mst_ack
        if force_ack is not None:
            mst_ack = force_ack
        if (old_state == "wait" and old_sel in self.ack_at and
                self.ack_at[old_sel] <= self.cycle):
            mst_ack = True
        l2_ack = extra_l2_ack
        if old_state == "l2" and self.l2_ack_at is not None and \
                self.l2_ack_at <= self.cycle:
            l2_ack = True
        # A withheld ack still pulses while hold_ack is active.
        if self.hold_ack and old_state == "wait" and \
                old_sel in self.ack_at and self.ack_at[old_sel] <= self.cycle:
            mst_ack = True
        head_domain = m.queue[0]["domain"] if m.queue else None
        out = m.tick(mst_ack=mst_ack, l2_ack=l2_ack,
                     host_wr=host_wr, host_data=host_data)
        if mst_ack and old_state == "wait" and hold_now:
            self.late_ack_ignored += 1
        # Observe L2 request rise: write back dirty L2 lines to backing.
        if out["l2_req"] and not self.prev_l2_req:
            self.l2_events.append(self.cycle)
            if self.l2_active_flag and self.l2_delay is not None:
                self.l2_ack_at = self.cycle + self.l2_delay
        self.prev_l2_req = out["l2_req"]
        if l2_ack and old_state == "l2":
            self.l2_ack_count += 1
            if self.l2_ack_at is not None or not hold_now:
                self._l2_writeback()
        # Master dispatch event.
        if out["mst_start"]:
            sel = int(out["mst_sel"])
            self.events.append((self.cycle, sel, int(out["mst_cmd"])))
            if sel not in self.ack_disable:
                self.ack_at[sel] = self.cycle + self.delays[sel]
        # Apply participant invalidation at the accepted ack edge.
        if old_state == "wait" and mst_ack and not hold_now and \
                head_domain is not None:
            for key in [k for k in self.caches[old_sel]
                        if k[0] == head_domain]:
                del self.caches[old_sel][key]
        # Clear scheduled acks.
        if mst_ack and not hold_now:
            self.ack_at.pop(old_sel, None)
        if l2_ack:
            self.l2_ack_at = None
        self.cycle += 1
        return out

    def write(self, idx: int, value: int):
        return self.step(host_wr=idx, host_data=value)

    def doorbell(self, *, cmd, domain=0, epoch=1, mask=0xF, fence=0,
                 timeout=64, retries=2):
        self.write(5, fence)
        self.write(4, (timeout & 0xFFFF) | ((retries & 0xF) << 16))
        self.write(3, make_desc(cmd, domain, epoch, mask))
        return self.write(2, 1)

    def run_until(self, cond, limit=2000):
        for _ in range(limit):
            if cond():
                return
            self.step()
        if not cond():
            raise AssertionError("fabric driver timeout")

    def drain(self, limit=4000):
        self.hold_ack = False
        self.write(CTL, 1)
        self.run_until(lambda: self.m.state == "idle" and
                       not self.m.queue, limit)

    def popcount(self, mask):
        return bin(mask & 0xF).count("1")

    def expected_order(self, mask):
        return [i for i in range(4) if (mask >> i) & 1]


class CoherenceRaceTests(unittest.TestCase):
    def new_fabric(self, **kw):
        f = RaceFabric(**kw)
        f.enable()
        return f

    def test_host_flush_invalidate_stale_and_writeback_race(self):
        f = self.new_fabric(l2_delay=4)
        LINE, DOM = 0x1000, 0
        # Dirty phase-1 line in L2 and stale copies in every participant.
        f.participant_write(MST_CP, LINE, DOM, 0x11111111)
        for idx in range(4):
            f.caches[idx][(DOM, LINE)] = 0x11111111
        # FLUSH CP|MCU|DMA: L2 writeback must precede master dispatch;
        # CU is excluded so its stale cache survives.
        f.doorbell(cmd=CMD_FLUSH, domain=DOM, epoch=1, mask=0xD)
        f.run_until(lambda: f.m.completed == 1)
        self.assertEqual(f.backing[LINE], 0x11111111)
        self.assertEqual(len(f.l2_events), 1)
        self.assertEqual([e[1] for e in f.events], [0, 2, 3])
        self.assertLess(f.l2_events[0], f.events[0][0])
        self.assertEqual(f.participant_read(MST_CU, LINE, DOM), 0x11111111)
        # Host store updates backing; CU remains stale until INVALIDATE.
        f.host_store(LINE, 0x22222222)
        self.assertEqual(f.participant_read(MST_CU, LINE, DOM), 0x11111111)
        self.assertEqual(f.participant_read(MST_CP, LINE, DOM), 0x22222222)
        f.events.clear(); f.l2_events.clear()
        f.doorbell(cmd=CMD_INVALIDATE, domain=DOM, epoch=2, mask=0xF)
        f.run_until(lambda: f.m.completed == 2)
        self.assertEqual([e[1] for e in f.events], [0, 1, 2, 3])
        self.assertEqual(f.l2_events, [])  # invalidate does not flush L2
        for idx in range(4):
            self.assertEqual(f.participant_read(idx, LINE, DOM),
                             0x22222222)

        # Host store races an active INVALIDATE: CU ack is delayed while
        # host updates backing; read after CU ack observes the new value.
        f.caches[MST_CU][(DOM, LINE)] = 0x33333333
        f.delays[MST_CU] = 10
        f.events.clear()
        f.doorbell(cmd=CMD_INVALIDATE, domain=DOM, epoch=3,
                   mask=1 << MST_CU)
        # Step until CU dispatch, then host store while wait is pending.
        f.run_until(lambda: len(f.events) == 1)
        self.assertEqual(f.events[0][1], MST_CU)
        f.host_store(LINE, 0x44444444)
        credited_before = f.m.ack[MST_CU]
        f.run_until(lambda: f.m.completed == 3)
        self.assertEqual(f.m.ack[MST_CU], credited_before + 1)
        self.assertEqual(f.participant_read(MST_CU, LINE, DOM), 0x44444444)

    def test_fence_epoch_races_and_l2_timeout_recovery(self):
        f = self.new_fabric(l2_delay=2)
        DOM, LINE = 1, 0x2000
        f.l2_dirty[LINE] = 0xABCD0001
        f.caches[MST_CP][(DOM, LINE)] = 0xABCD0001
        f.events.clear(); f.l2_events.clear()
        f.doorbell(cmd=CMD_FENCE, domain=DOM, epoch=4, mask=0xF,
                   fence=0xCAFEBABE)
        f.run_until(lambda: f.m.completed == 1)
        self.assertEqual(f.backing[LINE], 0xABCD0001)
        self.assertEqual(f.m.fence_ack, 0xCAFEBABE)
        self.assertLess(f.l2_events[0], f.events[0][0])
        self.assertEqual([e[1] for e in f.events], [0, 1, 2, 3])
        # Stale same-domain epoch 4 and older epoch 3 emit no traffic.
        ack_before = list(f.m.ack)
        events_before = len(f.events)
        for ep in (4, 3):
            f.doorbell(cmd=CMD_INVALIDATE, domain=DOM, epoch=ep, mask=0xF)
            f.run_until(lambda: f.m.completed == (2 if ep == 4 else 3))
        self.assertEqual(len(f.events), events_before)
        self.assertEqual(f.m.ack, ack_before)
        self.assertTrue(f.m.last_comp["stale"])
        # Epoch race queued while an older active command is in flight:
        # newer 7 then older 6 for same domain; older becomes stale.
        f.events.clear()
        f.delays = {MST_CP: 5, MST_CU: 2, MST_MCU: 2, MST_DMA: 2}
        f.doorbell(cmd=CMD_INVALIDATE, domain=DOM, epoch=7, mask=0xF)
        f.doorbell(cmd=CMD_INVALIDATE, domain=DOM, epoch=6, mask=0xF)
        f.run_until(lambda: f.m.completed == 5)
        self.assertEqual(len(f.events), 4)
        self.assertTrue(f.m.last_comp["stale"])
        self.assertEqual(f.m.domain_epoch[DOM], 7)

        # L2 timeout race: dirty line retained on failed flush, late L2 ack
        # ignored, clean recovery flush writes back.
        f.l2_dirty[LINE] = 0x5555AAAA
        f.l2_delay = None
        f.events.clear(); f.l2_events.clear()
        comp0 = f.m.completed
        to0 = f.m.timeouts
        f.doorbell(cmd=CMD_FLUSH, domain=2, epoch=1, mask=0xF,
                   timeout=5, retries=0)
        f.run_until(lambda: f.m.completed == comp0 + 1)
        self.assertEqual(f.m.last_fault["code"], FAULT_RETRY_EXHAUSTED)
        self.assertEqual(f.m.last_fault["master"], MST_ID_L2)
        self.assertEqual(f.events, [])
        self.assertEqual(f.m.timeouts, to0 + 1)
        self.assertIn(LINE, f.l2_dirty)
        # L2 ack late after completion is ignored.
        f.step(extra_l2_ack=True)
        self.assertEqual(f.m.completed, comp0 + 1)
        # Recovery: enable L2 ack; new epoch flush completes and writes back.
        f.l2_delay = 3
        f.events.clear(); f.l2_events.clear()
        f.doorbell(cmd=CMD_FLUSH, domain=2, epoch=2, mask=0xF)
        f.run_until(lambda: f.m.completed == comp0 + 2)
        self.assertEqual(f.backing[LINE], 0x5555AAAA)
        self.assertEqual(f.l2_dirty, {})
        self.assertEqual(len(f.events), 4)
        self.assertEqual(f.m.last_comp["faulted"], False)

    def test_ack_timeout_late_duplicate_and_terminal_recovery(self):
        f = self.new_fabric()
        DOM = 3
        # Hold-ack causes timeout/retry; duplicate/late acks ignored while
        # held; release completes cleanly with one retry.
        f.hold_ack = True
        f.write(CTL, 7)
        f.delays = {MST_CP: 1, MST_CU: 1, MST_MCU: 1, MST_DMA: 1}
        f.events.clear()
        comp0 = f.m.completed
        f.doorbell(cmd=CMD_INVALIDATE, domain=DOM, epoch=1, mask=0x1,
                   timeout=5, retries=1)
        f.run_until(lambda: f.m.timeouts >= 1)
        self.assertEqual(f.m.last_fault["code"], FAULT_ACK_TIMEOUT)
        self.assertEqual(f.m.last_fault["master"], 1)
        self.assertEqual(f.m.last_fault["terminal"], False)
        self.assertEqual(f.m.last_fault["attempt"], 1)
        # Duplicate/late acks while held are ignored.
        for _ in range(3):
            f.step(extra_mst_ack=True)
        self.assertEqual(f.m.completed, comp0)
        f.hold_ack = False
        f.write(CTL, 5)
        f.run_until(lambda: f.m.completed == comp0 + 1)
        self.assertEqual(f.m.last_comp["faulted"], False)
        self.assertEqual(f.m.last_comp["retries"], 1)
        self.assertEqual(f.m.ack[MST_CP], 1)
        self.assertEqual(f.m.last_comp["domain"], DOM)

        # Terminal fault on DMA: no ack counted, no invalidation applied,
        # next command with fresh epoch recovers cleanly.
        f.ack_disable = {MST_DMA}
        f.events.clear()
        comp0 = f.m.completed
        f.doorbell(cmd=CMD_INVALIDATE, domain=DOM, epoch=2, mask=0x8,
                   timeout=4, retries=0)
        f.run_until(lambda: f.m.completed == comp0 + 1)
        self.assertEqual(f.m.last_fault["code"], FAULT_RETRY_EXHAUSTED)
        self.assertEqual(f.m.last_fault["master"], MST_DMA + 1)
        self.assertEqual(f.m.last_fault["terminal"], True)
        self.assertEqual(f.m.ack[MST_DMA], 0)
        self.assertEqual(f.m.last_comp["faulted"], True)
        f.ack_disable = set()
        f.events.clear()
        f.doorbell(cmd=CMD_INVALIDATE, domain=DOM, epoch=2, mask=0x8)
        f.run_until(lambda: f.m.completed == comp0 + 2)
        self.assertEqual(f.m.last_comp["faulted"], False)
        self.assertEqual(f.m.ack[MST_DMA], 1)
        self.assertEqual([e[1] for e in f.events], [MST_DMA])

    def test_seeded_random_fabric_race_matrix(self):
        rng = random.Random(0xC041)
        # Exact coordinator structural invariants across randomized commands,
        # participant delays, timeouts, duplicate acks, epochs and L2 toggles.
        for seed in range(6):
            f = self.new_fabric(l2_delay=1 + (seed % 4))
            f.hold_ack = False
            applied_epoch = [-1] * 4
            for cmd_i in range(18):
                dom = rng.randrange(4)
                epoch = (max(applied_epoch[dom], -1) + 1 +
                         (rng.randrange(3) - 1))
                if epoch < 0:
                    epoch = 0
                mask = rng.randrange(1, 16)
                cmd = rng.choice([CMD_INVALIDATE, CMD_FLUSH, CMD_FENCE])
                fence = rng.getrandbits(32)
                timeout = rng.choice([4, 8, 32, 64])
                retries = rng.choice([0, 1, 2])
                f.delays = {i: rng.randrange(1, 6) for i in range(4)}
                f.l2_delay = rng.choice([None, 1, 2, 4])
                if rng.randrange(6) == 0:
                    f.l2_active_flag = not f.l2_active_flag
                    f.m.l2_enabled = f.l2_active_flag
                    f.write(CTL, 1 | (2 if f.hold_ack else 0) |
                            (4 if f.m.irq_enable else 0))
                # Avoid unbounded terminal timeouts in this invariants sweep.
                if f.l2_delay is None:
                    timeout, retries = 4, 0
                ack0 = list(f.m.ack)
                ev0 = len(f.events)
                l2_0 = len(f.l2_events)
                comp0 = f.m.completed
                stale_before = f.m.stale
                dom_valid = f.m.domain_valid[dom]
                dom_epoch_before = f.m.domain_epoch[dom]
                # Stale prediction before running.
                expect_stale = bool(dom_valid and epoch <= dom_epoch_before)
                f.doorbell(cmd=cmd, domain=dom, epoch=epoch, mask=mask,
                           fence=fence, timeout=timeout, retries=retries)
                # Drain with a bounded loop, injecting occasional duplicate
                # acks and late L2 acks.
                for step_i in range(3000):
                    if f.m.completed > comp0:
                        break
                    extra = (step_i % 7 == 0)
                    f.step(extra_mst_ack=extra,
                           extra_l2_ack=(step_i % 11 == 0))
                self.assertEqual(f.m.completed, comp0 + 1,
                                 f"seed {seed} cmd {cmd_i}")
                if expect_stale:
                    self.assertTrue(f.m.last_comp["stale"])
                    self.assertEqual(len(f.events), ev0)
                    self.assertEqual(f.m.ack, ack0)
                    self.assertEqual(len(f.l2_events), l2_0)
                    self.assertEqual(f.m.stale, (stale_before + 1) & 0xFF)
                else:
                    self.assertFalse(f.m.last_comp["stale"])
                    if f.m.last_comp["faulted"]:
                        # Terminal fault does not advance applied epoch.
                        self.assertTrue(f.m.last_comp["exhausted"])
                        self.assertEqual(f.m.domain_epoch[dom],
                                         dom_epoch_before)
                    else:
                        self.assertEqual(f.m.domain_epoch[dom], epoch)
                        self.assertEqual(f.m.domain_valid[dom], True)
                        self.assertEqual(len(f.events) - ev0,
                                         f.popcount(mask))
                        self.assertEqual(
                            [e[1] for e in f.events[ev0:]],
                            f.expected_order(mask))
                        if cmd in (CMD_FLUSH, CMD_FENCE):
                            if f.l2_active_flag:
                                self.assertGreaterEqual(
                                    len(f.l2_events) - l2_0, 1)
                                self.assertLess(f.l2_events[l2_0],
                                                f.events[ev0][0])
                        if cmd == CMD_FENCE:
                            self.assertEqual(f.m.fence_ack, fence)
                applied_epoch[dom] = max(applied_epoch[dom],
                                         f.m.domain_epoch[dom])
                # Recover cleanly from any terminal state.
                if f.m.last_comp["faulted"]:
                    f.l2_delay = 2
                    f.l2_active_flag = True
                    f.m.l2_enabled = True
                    f.ack_disable = set()
                    f.hold_ack = False
                    f.write(CTL, 1)
                    comp_fail = f.m.completed
                    f.doorbell(cmd=CMD_FLUSH, domain=dom,
                               epoch=(f.m.domain_epoch[dom] + 1) & 0xFF
                               if f.m.domain_valid[dom] else 1,
                               mask=0xF, timeout=64, retries=1)
                    f.run_until(lambda: f.m.completed == comp_fail + 1, 500)
                    self.assertFalse(f.m.last_comp["faulted"])


if __name__ == "__main__":
    unittest.main()
