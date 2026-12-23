"""Independent reference model for the bounded coherent I/O coordinator.

Mirrors ``hw/src/main/scala/aurora/CohIoCoordinator.scala`` and
``docs/mmu-integration.md`` §11: explicit coherence-domain commands/epochs,
four-entry FIFO, fixed participant order CP -> CU -> MCU -> DMA, L2 writeback
flush ordering, per-domain stale-epoch suppression, timeout/retry and precise
fault evidence, completion/fence sequence and IRQ pending/mask/W1C.

Run from the repository root::

    PYTHONPATH=sw:tests python3 -m unittest tests.test_coh_io_model
"""

from __future__ import annotations

import random
import unittest

QUEUE_DEPTH = 4
NUM_MASTERS = 4
MAX_DOMAINS = 4
CMD_INVALIDATE, CMD_FLUSH, CMD_FENCE, CMD_UNSUPPORTED = 0, 1, 2, 3
CMD_SNOOP = 3
MST_CP, MST_CU, MST_MCU, MST_DMA = 0, 1, 2, 3
MST_ID_NONE, MST_ID_CP, MST_ID_CU, MST_ID_MCU, MST_ID_DMA, MST_ID_L2 = (
    0, 1, 2, 3, 4, 5)
MST_ID_SNOOP = 6
FAULT_NONE = 0
FAULT_BAD_DESC, FAULT_DISABLED, FAULT_QUEUE_FULL = 1, 2, 3
FAULT_UNSUPPORTED_CMD, FAULT_UNSUPPORTED_MASTER = 4, 5
FAULT_ACK_TIMEOUT, FAULT_RETRY_EXHAUSTED, FAULT_UNSUPPORTED_DOMAIN = 6, 7, 8
FAULT_SNOOP_ADDR = 9
CAP_VALUE = 0x010F04FF


def make_desc(cmd: int, domain: int = 0, epoch: int = 0, mask: int = 0xF,
              reserved_hi: int = 0, reserved_lo: int = 0) -> int:
    return ((cmd & 3) | ((domain & 0xF) << 2) |
            ((reserved_lo & 3) << 6) | ((epoch & 0xFF) << 8) |
            ((mask & 0xFF) << 16) | ((reserved_hi & 0xFF) << 24))


class CohIoModel:
    def __init__(self) -> None:
        self.ctl_enable = False
        self.hold_ack = False
        self.irq_enable = False
        self.desc = 0
        self.timeout_reg = 0
        self.fence_seq = 0
        self.fence_ack = 0
        self.irq_mask = 0
        self.irq_pend = 0
        self.queue: list[dict] = []
        self.tail_seq = 0
        self.head_seq = 0
        self.completed = 0
        self.inv_count = 0
        self.flush_count = 0
        self.fence_count = 0
        self.ack = [0, 0, 0, 0]
        self.timeouts = 0
        self.faults = 0
        self.stale = 0
        self.retries_total = 0
        self.epoch = 0
        self.last_request_epoch = 0
        self.domain_valid = [False] * MAX_DOMAINS
        self.domain_epoch = [0] * MAX_DOMAINS
        self.fabric_mode = False
        self.snoop_addr = 0
        self.snoop_count = 0
        self.last_fault = dict(code=0, seq=0, master=0, domain=0, cmd=0,
                               terminal=False, attempt=0)
        self.last_comp = dict(seq=0, cmd=0, domain=0, stale=False,
                              faulted=False, exhausted=False, retries=0,
                              epoch=0)
        self.state = "idle"
        self.timer = 0
        self.retry = 0
        self.rem_mask = 0
        self.active_sel = 0

    # ---------------------------------------------------------- outputs
    def l2_active(self) -> bool:
        return getattr(self, "l2_enabled", True)

    def mst_start(self) -> bool:
        return self.state == "dispatch" and (self.rem_mask & 0xF) != 0

    def mst_sel(self) -> int:
        if self.state == "dispatch":
            m = self.rem_mask & 0xF
            for i in range(NUM_MASTERS):
                if m & (1 << i):
                    return i
            return 0
        return self.active_sel

    def mst_cmd(self) -> int:
        if not self.queue:
            return 0
        return self.queue[0]["cmd"]

    def mst_busy(self) -> bool:
        return ((self.state == "dispatch" and (self.rem_mask & 0xF) != 0) or
                self.state == "wait")

    def l2_req(self) -> bool:
        return self.state == "l2" and self.l2_active()

    def snoop_req(self) -> bool:
        return self.state == "snoop"

    def irq(self) -> bool:
        return self.irq_enable and bool(self.irq_pend & self.irq_mask)

    def status(self) -> int:
        active = 0
        if self.state == "l2":
            active = MST_ID_L2
        elif self.state == "snoop":
            active = MST_ID_SNOOP
        elif self.state == "wait":
            active = self.active_sel + 1
        elif self.state == "dispatch" and (self.rem_mask & 0xF) != 0:
            active = self.mst_sel() + 1
        s = int(self.ctl_enable)
        s |= int(self.state != "idle" or bool(self.queue)) << 1
        s |= int(self.state == "idle" and not self.queue) << 2
        s |= int(self.hold_ack) << 3
        s |= int(bool(self.irq_pend & 1)) << 4
        s |= int(bool(self.irq_pend & 2)) << 5
        s |= int(self.irq()) << 6
        s |= int(self.state != "idle" and self.retry != 0) << 7
        s |= (active & 0xF) << 8
        return s

    # --------------------------------------------------- descriptor checks
    def desc_fields(self) -> dict:
        d = self.desc
        return dict(cmd=d & 3, domain=(d >> 2) & 0xF,
                    epoch=(d >> 8) & 0xFF, mask=(d >> 16) & 0xFF,
                    rsvd_lo=(d >> 6) & 3, rsvd_hi=(d >> 24) & 0xFF)

    def desc_fault_code(self) -> int:
        f = self.desc_fields()
        if f["rsvd_lo"] or f["rsvd_hi"]:
            return FAULT_BAD_DESC
        if f["cmd"] == CMD_SNOOP and not self.fabric_mode:
            return FAULT_UNSUPPORTED_CMD
        if f["cmd"] == CMD_SNOOP and self.fabric_mode and (self.snoop_addr & 63):
            return FAULT_SNOOP_ADDR
        if (f["mask"] & 0xF) == 0 or (f["mask"] >> 4):
            return FAULT_UNSUPPORTED_MASTER
        if f["domain"] >= MAX_DOMAINS:
            return FAULT_UNSUPPORTED_DOMAIN
        return FAULT_NONE

    # ------------------------------------------------------------- tick
    def tick(self, *, mst_ack: bool = False, l2_ack: bool = False,
             snoop_ack: bool = False,
             host_wr: int | None = None, host_data: int = 0) -> dict:
        """Advance one clock. ``host_wr`` is the word index written this cycle.
        Returns the combinational outputs seen during the cycle."""
        head = self.queue[0] if self.queue else None
        head_avail = head is not None
        head_stale = bool(
            head_avail and self.domain_valid[head["domain"]] and
            head["epoch"] <= self.domain_epoch[head["domain"]])
        eff_timeout = head["timeout"] if head_avail and head["timeout"] else 1
        needs_l2 = bool(head_avail and head["cmd"] in (CMD_FLUSH, CMD_FENCE)
                        and self.l2_active())
        is_snoop = bool(head_avail and self.fabric_mode and
                        head["cmd"] == CMD_SNOOP)

        doorbell = host_wr == 2 and (host_data & 1) != 0
        dfault = self.desc_fault_code()
        enq_accept = bool(doorbell and self.ctl_enable and
                          dfault == FAULT_NONE and
                          len(self.queue) < QUEUE_DEPTH)
        enq_fault = doorbell and not enq_accept
        if not self.ctl_enable:
            enq_code = FAULT_DISABLED
        elif dfault != FAULT_NONE:
            enq_code = dfault
        elif len(self.queue) >= QUEUE_DEPTH:
            enq_code = FAULT_QUEUE_FULL
        else:
            enq_code = FAULT_NONE
        df = self.desc_fields()

        stale_fire = self.state == "idle" and head_stale
        start_exec = (self.state == "idle" and head_avail and
                      not head_stale)
        l2_ack_fire = self.state == "l2" and l2_ack
        l2_timeout = bool(self.state == "l2" and self.l2_active() and
                          not l2_ack and self.timer + 1 >= eff_timeout)
        snoop_ack_fire = self.state == "snoop" and snoop_ack
        snoop_timeout = bool(self.state == "snoop" and not snoop_ack and
                             self.timer + 1 >= eff_timeout)
        dispatch_fire = self.state == "dispatch" and (self.rem_mask & 0xF) != 0
        ack_accept = self.state == "wait" and mst_ack and not self.hold_ack
        ack_timeout = bool(self.state == "wait" and not ack_accept and
                           self.timer + 1 >= eff_timeout)
        timeout_event = l2_timeout or snoop_timeout or ack_timeout
        timeout_master = (MST_ID_L2 if l2_timeout else
                          (MST_ID_SNOOP if snoop_timeout
                           else self.active_sel + 1))
        retry_left = bool(head_avail and self.retry < head["retries"])
        retry_fire = timeout_event and retry_left
        fail_fire = timeout_event and not retry_left
        clean_fire = ack_accept and (self.rem_mask & 0xF) == 0
        retire = stale_fire or clean_fire or fail_fire
        ack_fire = ack_accept

        outputs = dict(mst_start=dispatch_fire, mst_busy=self.mst_busy(),
                       mst_sel=self.mst_sel(), mst_cmd=self.mst_cmd(),
                       l2_req=self.l2_req(), snoop_req=self.snoop_req(),
                       irq=self.irq())

        # Snapshot old head fields and counters for simultaneous updates.
        old_retry = self.retry
        old_head_seq = self.head_seq
        old_tail_seq = self.tail_seq
        if head is not None:
            h_cmd = head["cmd"]
            h_domain = head["domain"]
            h_mask = head["mask"]
            h_epoch = head["epoch"]
            h_fence = head["fence"]
        else:
            h_cmd = h_domain = h_mask = h_epoch = h_fence = 0

        # 1. start execution.
        if start_exec:
            self.retry = 0
            self.timer = 0
            self.active_sel = 0
            self.rem_mask = h_mask
            self.state = ("l2" if needs_l2 else
                          ("snoop" if is_snoop else "dispatch"))

        # 2. L2 wait state.
        if self.state == "l2":
            if not self.l2_active():
                self.state = "dispatch"
                self.timer = 0
            elif l2_ack_fire:
                self.state = "dispatch"
                self.timer = 0
            elif not l2_timeout:
                self.timer += 1

        # 2b. snoop wait state.
        if self.state == "snoop":
            if snoop_ack_fire:
                self.state = "dispatch"
                self.timer = 0
            elif not snoop_timeout:
                self.timer += 1

        # 3. dispatch pulse.
        if dispatch_fire:
            sel = self.mst_sel()
            self.active_sel = sel
            self.rem_mask &= ~(1 << sel)
            self.state = "wait"
            self.timer = 0

        # 4. wait acknowledgement.
        if self.state == "wait":
            if ack_accept:
                if (self.rem_mask & 0xF) != 0:
                    self.state = "dispatch"
                    self.timer = 0
                else:
                    self.state = "idle"
                    self.timer = 0
            elif not ack_timeout:
                self.timer += 1

        if ack_fire:
            self.ack[self.active_sel] += 1

        if timeout_event:
            self.timeouts += 1
            if retry_fire:
                self.retry += 1
                self.retries_total = (self.retries_total + 1) & 0xFF
                self.timer = 0
                self.rem_mask = h_mask
                self.active_sel = 0
                self.state = ("l2" if needs_l2 else
                              ("snoop" if is_snoop else "dispatch"))

        if retire:
            self.head_seq = (self.head_seq + 1) & 0xFF
            self.state = "idle"
            self.timer = 0
            self.retry = 0
            self.rem_mask = 0
            self.active_sel = 0
            self.completed += 1
            self.last_comp = dict(
                seq=old_head_seq, cmd=h_cmd,
                domain=h_domain, stale=stale_fire, faulted=fail_fire,
                exhausted=fail_fire, retries=0 if stale_fire else old_retry,
                epoch=h_epoch)
            self.last_request_epoch = h_epoch

        if stale_fire:
            self.stale = (self.stale + 1) & 0xFF

        if clean_fire:
            self.epoch = (self.epoch + 1) & 0xFF
            self.domain_valid[h_domain] = True
            self.domain_epoch[h_domain] = h_epoch
            if h_cmd == CMD_INVALIDATE:
                self.inv_count += 1
            elif h_cmd == CMD_FLUSH:
                self.flush_count += 1
            elif h_cmd == CMD_FENCE:
                self.fence_count += 1
                self.fence_ack = h_fence
            else:
                self.snoop_count += 1

        # 5. enqueue.
        if enq_accept:
            self.queue.append(dict(
                cmd=df["cmd"], domain=df["domain"], epoch=df["epoch"],
                mask=df["mask"], fence=self.fence_seq,
                timeout=self.timeout_reg & 0xFFFF,
                retries=(self.timeout_reg >> 16) & 0xF,
                snoop_addr=self.snoop_addr,
                seq=self.tail_seq))
            self.tail_seq = (self.tail_seq + 1) & 0xFF
        if retire:
            self.queue.pop(0)

        # 6. fault evidence.
        fault_events = int(enq_fault) + int(timeout_event)
        self.faults += fault_events
        if enq_fault:
            self.last_fault = dict(code=enq_code, seq=old_tail_seq,
                                   master=MST_ID_NONE, domain=df["domain"],
                                   cmd=df["cmd"], terminal=True, attempt=0)
        if timeout_event:
            self.last_fault = dict(
                code=FAULT_RETRY_EXHAUSTED if fail_fire else FAULT_ACK_TIMEOUT,
                seq=old_head_seq if head_avail else 0,
                master=timeout_master, domain=h_domain, cmd=h_cmd,
                terminal=fail_fire, attempt=(old_retry + 1) & 0x1F)

        # 7. host writes.
        if host_wr == 1:
            self.ctl_enable = bool(host_data & 1)
            self.hold_ack = bool(host_data & 2)
            self.irq_enable = bool(host_data & 4)
        elif host_wr == 3:
            self.desc = host_data & 0xFFFFFFFF
        elif host_wr == 4:
            self.timeout_reg = host_data & 0xFFFFFFFF
        elif host_wr == 5:
            self.fence_seq = host_data & 0xFFFFFFFF
        elif host_wr == 23:
            self.irq_mask = host_data & 3

        clear = ((host_data >> 8) & 3) if host_wr == 23 else 0
        set_comp = stale_fire or clean_fire
        set_fault = enq_fault or timeout_event
        set_mask = (1 if set_comp else 0) | (2 if set_fault else 0)
        self.irq_pend = ((self.irq_pend & ~clear) | set_mask) & 3

        return outputs

    # ------------------------------------------------------- host access
    def write(self, idx: int, value: int, **kw) -> dict:
        return self.tick(host_wr=idx, host_data=value, **kw)

    def read(self, idx: int) -> int:
        if idx == 0:
            return CAP_VALUE
        if idx == 1:
            return (int(self.ctl_enable) | (int(self.hold_ack) << 1) |
                    (int(self.irq_enable) << 2))
        if idx == 3:
            return self.desc
        if idx == 4:
            return self.timeout_reg
        if idx == 5:
            return self.fence_seq
        if idx == 6:
            return self.fence_ack
        if idx == 7:
            return self.status()
        if idx == 8:
            return len(self.queue)
        if idx == 9:
            return self.tail_seq | (self.head_seq << 8)
        if idx == 10:
            return self.completed
        if idx == 11:
            return self.inv_count
        if idx == 12:
            return self.flush_count
        if idx == 13:
            return self.fence_count
        if 14 <= idx <= 17:
            return self.ack[idx - 14]
        if idx == 18:
            return self.timeouts
        if idx == 19:
            return self.faults
        if idx == 20:
            lf = self.last_fault
            return ((lf["code"] & 0xFF) | ((lf["seq"] & 0xFF) << 8) |
                    ((lf["master"] & 0xF) << 16) |
                    ((lf["domain"] & 0xF) << 20) |
                    ((lf["cmd"] & 3) << 24) |
                    (int(lf["terminal"]) << 26) |
                    ((lf["attempt"] & 0x1F) << 27))
        if idx == 21:
            lc = self.last_comp
            return ((lc["seq"] & 0xFF) | ((lc["cmd"] & 3) << 8) |
                    ((lc["domain"] & 0xF) << 10) |
                    (int(lc["stale"]) << 14) |
                    (int(lc["faulted"]) << 15) |
                    (int(lc["exhausted"]) << 16) |
                    ((lc["retries"] & 0xF) << 17) |
                    ((lc["epoch"] & 0xFF) << 21))
        if idx == 22:
            return (self.epoch | (self.last_request_epoch << 8) |
                    (self.stale << 16) | (self.retries_total << 24))
        if idx == 23:
            return self.irq_mask | (self.irq_pend << 8)
        return 0


class Driver:
    """Small participant/L2 responder used by the model tests."""

    def __init__(self, model: CohIoModel, delays: dict[int, int] | None = None,
                 l2_delay: int = 2) -> None:
        self.m = model
        self.delays = delays or {MST_CP: 1, MST_CU: 2, MST_MCU: 1,
                                 MST_DMA: 3}
        self.l2_delay = l2_delay
        self.ack_disable: set[int] = set()
        self.events: list[tuple[int, int, int]] = []
        self.l2_events: list[int] = []
        self.ack_at: dict[int, int] = {}
        self.l2_ack_at: int | None = None
        self.snoop_delay: int | None = 2
        self.snoop_ack_at: int | None = None
        self.snoop_events: list[int] = []
        self.cycle = 0

    def run_until(self, cond, limit: int = 200) -> None:
        for _ in range(limit):
            if cond():
                return
            self.step()
        if not cond():
            raise AssertionError("model driver timeout")

    def step(self, *, host_wr: int | None = None,
             host_data: int = 0) -> dict:
        # Determine pending acknowledgements for this cycle before evaluating
        # the coordinator's combinational outputs.
        old_active = self.m.active_sel
        mst_ack = False
        if self.m.state == "wait" and old_active in self.ack_at:
            if self.ack_at[old_active] <= self.cycle:
                mst_ack = True
        l2_ack = False
        if self.m.state == "l2" and self.l2_ack_at is not None:
            if self.l2_ack_at <= self.cycle:
                l2_ack = True
        snoop_ack = False
        if self.m.state == "snoop" and self.snoop_ack_at is not None:
            if self.snoop_ack_at <= self.cycle:
                snoop_ack = True
        out = self.m.tick(mst_ack=mst_ack, l2_ack=l2_ack,
                          snoop_ack=snoop_ack,
                          host_wr=host_wr, host_data=host_data)
        # Schedule responses to broadcasts/pulses observed this cycle.
        if out["mst_start"]:
            sel = out["mst_sel"]
            self.events.append((self.cycle, sel, out["mst_cmd"]))
            if sel not in self.ack_disable:
                self.ack_at[sel] = self.cycle + self.delays[sel]
        if out["l2_req"] and self.m.state == "l2" and self.l2_ack_at is None:
            self.l2_events.append(self.cycle)
            if self.l2_delay is not None:
                self.l2_ack_at = self.cycle + self.l2_delay
        if out["snoop_req"] and self.m.state == "snoop" and self.snoop_ack_at is None:
            self.snoop_events.append(self.cycle)
            if self.snoop_delay is not None:
                self.snoop_ack_at = self.cycle + self.snoop_delay
        # Clear one-cycle scheduled acknowledgements once emitted.
        if mst_ack:
            self.ack_at.pop(old_active, None)
        if l2_ack:
            self.l2_ack_at = None
        if snoop_ack:
            self.snoop_ack_at = None
        self.cycle += 1
        return out

    def write(self, idx: int, value: int) -> dict:
        return self.step(host_wr=idx, host_data=value)

    def doorbell(self, *, cmd: int, domain: int = 0, epoch: int = 1,
                 mask: int = 0xF, fence: int = 0, timeout: int = 64,
                 retries: int = 2) -> dict:
        self.write(5, fence)
        self.write(4, (timeout & 0xFFFF) | ((retries & 0xF) << 16))
        self.write(3, make_desc(cmd, domain, epoch, mask))
        return self.write(2, 1)

    def wait_idle(self, limit: int = 400) -> None:
        self.run_until(lambda: self.m.state == "idle" and
                       not self.m.queue, limit)


class CohIoModelTests(unittest.TestCase):
    def make(self, *, l2_enabled: bool = True, **kw) -> tuple[CohIoModel, Driver]:
        m = CohIoModel()
        m.l2_enabled = l2_enabled
        d = Driver(m, **kw)
        m.write(1, 5)  # enable + irq enable
        m.write(23, 3)
        return m, d

    def test_capability_reset_and_disabled_reject(self):
        m = CohIoModel()
        self.assertEqual(m.read(0), CAP_VALUE)
        self.assertEqual(m.read(1), 0)
        self.assertEqual(m.read(7) & 0xFF, 0x04)
        m.write(3, make_desc(CMD_INVALIDATE, 0, 1, 0xF))
        m.write(2, 1)
        self.assertEqual(m.read(8), 0)
        self.assertEqual(m.faults, 1)
        self.assertEqual(m.read(20) & 0xFF, FAULT_DISABLED)
        self.assertTrue((m.read(20) >> 26) & 1)
        self.assertEqual(m.read(9), 0)

    def test_invalidate_ordered_acks_and_counters(self):
        m, d = self.make()
        d.doorbell(cmd=CMD_INVALIDATE, domain=0, epoch=1)
        d.wait_idle()
        self.assertFalse(d.l2_events)
        self.assertEqual([(sel, cmd) for _, sel, cmd in d.events],
                         [(0, 0), (1, 0), (2, 0), (3, 0)])
        # Dense broadcast order: each master is dispatched only after the
        # prior master's acknowledgement was accepted.
        self.assertTrue(all(d.events[i][0] < d.events[i + 1][0]
                            for i in range(3)))
        self.assertEqual([m.read(i) for i in range(14, 18)], [1, 1, 1, 1])
        self.assertEqual(m.read(11), 1)
        self.assertEqual(m.read(12), 0)
        self.assertEqual(m.read(10), 1)
        self.assertEqual(m.read(9), 0x00000101)
        self.assertEqual(m.read(22) & 0xFF, 1)
        self.assertEqual(m.read(21) & 0xFF, 0)
        self.assertEqual((m.read(21) >> 8) & 3, CMD_INVALIDATE)
        self.assertEqual((m.read(21) >> 21) & 0xFF, 1)
        self.assertEqual((m.read(23) >> 8) & 3, 1)
        m.write(23, 3 | (1 << 8) | (1 << 9))
        self.assertEqual((m.read(23) >> 8) & 3, 0)

    def test_flush_writes_back_l2_before_master_acks(self):
        m, d = self.make(l2_delay=4)
        d.doorbell(cmd=CMD_FLUSH, domain=2, epoch=5, mask=0x5)
        d.wait_idle()
        self.assertEqual(len(d.l2_events), 1)
        self.assertLessEqual(d.l2_events[0], d.events[0][0])
        self.assertEqual([(sel, cmd) for _, sel, cmd in d.events],
                         [(0, 1), (2, 1)])
        self.assertEqual(m.read(12), 1)
        self.assertEqual(m.read(14), 1)
        self.assertEqual(m.read(15), 0)
        self.assertEqual(m.read(16), 1)
        self.assertEqual(m.read(17), 0)
        self.assertEqual(m.last_comp["domain"], 2)
        self.assertEqual((m.read(21) >> 21) & 0xFF, 5)

    def test_fence_sequence_and_l2_bypass(self):
        m, d = self.make(l2_delay=2)
        d.doorbell(cmd=CMD_FENCE, domain=1, epoch=3, mask=0xF,
                   fence=0x12345678)
        d.wait_idle()
        self.assertEqual(len(d.l2_events), 1)
        self.assertEqual([sel for _, sel, _ in d.events], [0, 1, 2, 3])
        self.assertEqual(m.read(6), 0x12345678)
        self.assertEqual(m.read(13), 1)
        self.assertEqual(m.read(22) & 0xFF, 1)
        # Without the L2 active no L2 request is made but the fence still
        # orders the selected participants and publishes its sequence.
        m2, d2 = self.make(l2_enabled=False)
        d2.doorbell(cmd=CMD_FENCE, domain=1, epoch=1, mask=0xF, fence=0x99)
        d2.wait_idle()
        self.assertFalse(d2.l2_events)
        self.assertEqual(m2.read(6), 0x99)
        self.assertEqual(m2.read(13), 1)

    def test_stale_epoch_suppression(self):
        m, d = self.make(l2_enabled=False)
        d.doorbell(cmd=CMD_INVALIDATE, domain=1, epoch=7)
        d.wait_idle()
        self.assertEqual(m.read(11), 1)
        events = len(d.events)
        # Same and older epochs retire stale without any broadcast or L2
        # traffic and without advancing the applied epoch.
        d.doorbell(cmd=CMD_FLUSH, domain=1, epoch=6)
        d.wait_idle()
        self.assertEqual(len(d.events), events)
        self.assertFalse(d.l2_events)
        self.assertEqual(m.read(12), 0)
        self.assertEqual(m.read(22) & 0xFF, 1)
        self.assertEqual((m.read(22) >> 16) & 0xFF, 1)
        self.assertEqual((m.read(21) >> 14) & 1, 1)
        self.assertEqual((m.read(21) >> 10) & 0xF, 1)
        # A new epoch in the same domain applies normally, and an independent
        # domain starts uninitialised.
        d.doorbell(cmd=CMD_INVALIDATE, domain=1, epoch=8)
        d.wait_idle()
        self.assertEqual(m.read(11), 2)
        d.doorbell(cmd=CMD_INVALIDATE, domain=0, epoch=0)
        d.wait_idle()
        self.assertEqual(m.read(11), 3)

    def test_negative_descriptor_matrix(self):
        m, d = self.make(l2_enabled=False)
        tail = m.tail_seq
        base_faults = m.faults
        cases = [
            (make_desc(CMD_INVALIDATE, 0, 1, 0xF, reserved_hi=1),
             FAULT_BAD_DESC),
            (make_desc(CMD_INVALIDATE, 0, 1, 0xF, reserved_lo=1),
             FAULT_BAD_DESC),
            (make_desc(CMD_UNSUPPORTED, 0, 1, 0xF),
             FAULT_UNSUPPORTED_CMD),
            (make_desc(CMD_INVALIDATE, 0, 1, 0),
             FAULT_UNSUPPORTED_MASTER),
            (make_desc(CMD_INVALIDATE, 0, 1, 0x1F),
             FAULT_UNSUPPORTED_MASTER),
            (make_desc(CMD_INVALIDATE, 4, 1, 0xF),
             FAULT_UNSUPPORTED_DOMAIN),
        ]
        for desc, code in cases:
            m.write(3, desc)
            m.write(2, 1)
            self.assertEqual(m.read(20) & 0xFF, code)
            self.assertEqual((m.read(20) >> 26) & 1, 1)
            self.assertEqual(m.read(8), 0)
            self.assertEqual(m.tail_seq, tail)
        self.assertEqual(m.faults, base_faults + len(cases))
        self.assertEqual((m.read(23) >> 8) & 3, 2)

    def test_queue_full_fifo_and_last_completion(self):
        m, d = self.make(l2_enabled=False)
        # Hold acknowledgements so the first command stays active while the
        # remaining queue slots fill.
        m.write(1, 7)  # enable + hold + irq enable
        d.doorbell(cmd=CMD_INVALIDATE, domain=0, epoch=1,
                   timeout=100, retries=1)
        for e in (2, 3, 4):
            d.doorbell(cmd=CMD_INVALIDATE, domain=0, epoch=e,
                       timeout=100, retries=0)
        self.assertEqual(m.read(8), 4)
        self.assertEqual((m.read(7) >> 1) & 1, 1)
        m.write(3, make_desc(CMD_INVALIDATE, 0, 5))
        m.write(2, 1)
        self.assertEqual(m.read(20) & 0xFF, FAULT_QUEUE_FULL)
        self.assertEqual(m.read(8), 4)
        # Release hold. The active command already missed its ack pulse, so
        # it completes after one timeout/retry re-broadcast; the rest run FIFO.
        m.write(1, 5)
        d.run_until(lambda: m.completed == 4, 2000)
        self.assertEqual(m.read(10), 4)
        self.assertEqual(m.read(11), 4)
        self.assertEqual(m.tail_seq, 4)
        self.assertEqual(m.head_seq, 4)
        self.assertEqual(m.last_comp["seq"], 3)
        self.assertEqual(m.last_comp["epoch"], 4)
        self.assertEqual(m.timeouts, 1)

    def test_timeout_retry_recovery_and_evidence(self):
        m, d = self.make(l2_enabled=False)
        d.ack_disable.add(MST_MCU)
        d.doorbell(cmd=CMD_INVALIDATE, domain=0, epoch=1, mask=0x4,
                   timeout=6, retries=2)
        d.run_until(lambda: m.timeouts == 1, 100)
        self.assertEqual(m.read(18), 1)
        self.assertEqual(m.read(19), 1)
        lf = m.read(20)
        self.assertEqual(lf & 0xFF, FAULT_ACK_TIMEOUT)
        self.assertEqual((lf >> 16) & 0xF, MST_ID_MCU)
        self.assertEqual((lf >> 24) & 3, CMD_INVALIDATE)
        self.assertEqual((lf >> 26) & 1, 0)
        self.assertEqual((lf >> 27) & 0x1F, 1)
        self.assertEqual((m.read(7) >> 7) & 1, 1)
        self.assertEqual(m.ack[MST_MCU], 0)
        # Re-enable the master; the retried broadcast is acknowledged once.
        d.ack_disable.discard(MST_MCU)
        d.wait_idle()
        self.assertEqual(m.read(10), 1)
        self.assertEqual(m.read(11), 1)
        self.assertEqual(m.ack[MST_MCU], 1)
        self.assertEqual(m.read(14), 0)
        self.assertEqual((m.read(22) >> 24) & 0xFF, 1)
        self.assertEqual(m.last_comp["faulted"], False)
        self.assertEqual(m.last_comp["retries"], 1)
        self.assertEqual(len([e for e in d.events if e[1] == MST_MCU]), 2)

    def test_retry_exhausted_terminal_fault(self):
        m, d = self.make(l2_enabled=False)
        d.ack_disable.add(MST_DMA)
        d.doorbell(cmd=CMD_INVALIDATE, domain=2, epoch=9, mask=0x8,
                   timeout=4, retries=0)
        d.wait_idle(200)
        self.assertEqual(m.read(10), 1)
        self.assertEqual(m.read(11), 0)
        self.assertEqual(m.read(18), 1)
        self.assertEqual(m.read(19), 1)
        lf = m.read(20)
        self.assertEqual(lf & 0xFF, FAULT_RETRY_EXHAUSTED)
        self.assertEqual((lf >> 16) & 0xF, MST_ID_DMA)
        self.assertEqual((lf >> 20) & 0xF, 2)
        self.assertEqual((lf >> 26) & 1, 1)
        self.assertEqual(m.last_comp["faulted"], True)
        self.assertEqual(m.last_comp["exhausted"], True)
        self.assertEqual(m.read(22) & 0xFF, 0)
        self.assertEqual(m.ack[MST_DMA], 0)
        self.assertEqual((m.read(23) >> 8) & 3, 2)

    def test_l2_flush_timeout_evidence(self):
        m, d = self.make(l2_delay=None)  # no L2 ack
        d.doorbell(cmd=CMD_FLUSH, domain=0, epoch=1, mask=0xF,
                   timeout=5, retries=0)
        d.wait_idle(200)
        self.assertEqual(m.read(12), 0)
        self.assertEqual(m.read(18), 1)
        lf = m.read(20)
        self.assertEqual(lf & 0xFF, FAULT_RETRY_EXHAUSTED)
        self.assertEqual((lf >> 16) & 0xF, MST_ID_L2)
        self.assertFalse(d.events)
        self.assertEqual(m.last_comp["faulted"], True)

    def test_irq_mask_w1c_and_active_master_status(self):
        m, d = self.make(l2_enabled=False, delays={0: 1, 1: 8, 2: 1, 3: 1})
        m.write(23, 0)  # mask all
        d.doorbell(cmd=CMD_INVALIDATE, epoch=1, mask=0x2)
        d.step()  # idle -> dispatch
        out = d.step()  # dispatch pulse
        self.assertTrue(out["mst_start"] and out["mst_sel"] == MST_CU)
        self.assertEqual((m.read(7) >> 8) & 0xF, MST_ID_CU)
        self.assertEqual((m.read(7) >> 1) & 1, 1)
        # completion pending but masked => irq output low
        d.wait_idle()
        self.assertEqual((m.read(23) >> 8) & 3, 1)
        self.assertFalse(m.irq())
        m.write(23, 1)
        self.assertTrue(m.irq())
        m.write(23, 1 | (1 << 8))
        self.assertFalse(m.irq())
        self.assertEqual((m.read(23) >> 8) & 3, 0)

    def test_fabric_snoop_writeback_shootdown_and_per_device(self):
        m, d = self.make(l2_enabled=True, l2_delay=2)
        m.fabric_mode = True
        m.snoop_addr = 0x00401000
        d.snoop_delay = 3
        d.doorbell(cmd=CMD_SNOOP, domain=0, epoch=1, mask=0x5)
        d.wait_idle()
        self.assertEqual(len(d.snoop_events), 1)
        self.assertEqual(len(d.l2_events), 0)
        self.assertEqual([(s, c) for _, s, c in d.events],
                         [(0, CMD_SNOOP), (2, CMD_SNOOP)])
        self.assertLessEqual(d.snoop_events[0], d.events[0][0])
        self.assertEqual(m.snoop_count, 1)
        self.assertEqual(m.read(14), 1)
        self.assertEqual(m.read(15), 0)
        self.assertEqual(m.read(16), 1)
        self.assertEqual(m.read(17), 0)
        self.assertEqual((m.read(21) >> 8) & 3, CMD_SNOOP)
        events = len(d.events)
        d.doorbell(cmd=CMD_SNOOP, domain=0, epoch=1, mask=0xF)
        d.wait_idle()
        self.assertEqual(len(d.events), events)
        self.assertEqual(m.snoop_count, 1)
        self.assertEqual((m.read(22) >> 16) & 0xFF, 1)

    def test_fabric_snoop_validation_and_timeout(self):
        m, d = self.make(l2_enabled=False)
        d.doorbell(cmd=CMD_SNOOP, domain=0, epoch=1, mask=0xF)
        self.assertEqual(m.read(20) & 0xFF, FAULT_UNSUPPORTED_CMD)
        m.fabric_mode = True
        m.snoop_addr = 0x1004
        d.doorbell(cmd=CMD_SNOOP, domain=0, epoch=1, mask=0xF)
        self.assertEqual(m.read(20) & 0xFF, FAULT_SNOOP_ADDR)
        self.assertEqual(m.read(8), 0)
        m.snoop_addr = 0x2000
        d.snoop_delay = None
        d.doorbell(cmd=CMD_SNOOP, domain=1, epoch=4, mask=0xF,
                   timeout=5, retries=0)
        d.wait_idle(200)
        lf = m.read(20)
        self.assertEqual(lf & 0xFF, FAULT_RETRY_EXHAUSTED)
        self.assertEqual((lf >> 16) & 0xF, MST_ID_SNOOP)
        self.assertEqual((lf >> 24) & 3, CMD_SNOOP)
        self.assertEqual(m.last_comp["faulted"], True)
        self.assertEqual(m.snoop_count, 0)

    def test_seeded_random_invariants(self):
        rng = random.Random(0xC0FFEE)
        for _ in range(4):
            m, d = self.make(l2_enabled=bool(rng.randrange(2)), l2_delay=2)
            d.delays = {MST_CP: rng.randint(1, 3),
                        MST_CU: rng.randint(1, 4),
                        MST_MCU: rng.randint(1, 3),
                        MST_DMA: rng.randint(1, 4)}
            expected = dict(inv=0, flush=0, fence=0, stale=0, completed=0)
            epochs = {}
            for _cmd in range(15):
                cmd = rng.randrange(3)
                domain = rng.randrange(4)
                epoch = rng.randrange(1, 6)
                mask = rng.randrange(1, 16)
                stale = domain in epochs and epoch <= epochs[domain]
                fence = rng.randrange(1, 1 << 16)
                d.events.clear()
                d.l2_events.clear()
                d.doorbell(cmd=cmd, domain=domain, epoch=epoch, mask=mask,
                           fence=fence, timeout=80, retries=2)
                d.wait_idle(2000)
                expected["completed"] += 1
                if stale:
                    expected["stale"] += 1
                    self.assertFalse(d.events)
                    self.assertFalse(d.l2_events)
                else:
                    epochs[domain] = epoch
                    kmap = {CMD_INVALIDATE: "inv", CMD_FLUSH: "flush",
                            CMD_FENCE: "fence"}
                    expected[kmap[cmd]] += 1
                    self.assertEqual(
                        [s for _, s, _ in d.events],
                        [i for i in range(4) if mask & (1 << i)])
                    if cmd == CMD_INVALIDATE or not m.l2_active():
                        self.assertFalse(d.l2_events)
                    else:
                        self.assertEqual(len(d.l2_events), 1)
                        self.assertLessEqual(d.l2_events[0], d.events[0][0])
                    if cmd == CMD_FENCE:
                        self.assertEqual(m.read(6), fence)
                self.assertEqual(m.read(10), expected["completed"])
                self.assertEqual(m.read(11), expected["inv"])
                self.assertEqual(m.read(12), expected["flush"])
                self.assertEqual(m.read(13), expected["fence"])
                self.assertEqual((m.read(22) >> 16) & 0xFF,
                                 expected["stale"] & 0xFF)


if __name__ == "__main__":
    unittest.main()
