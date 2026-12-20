"""G6.6s reference model for the bounded multi-slice texture requester scheduler.

This is a pure-Python cycle model of ``TmuSliceScheduler`` in
``hw/src/main/scala/aurora/TmuSlices.scala``: 2 or 4 per-CU requester context
slots, one buffered request per slot, deterministic round-robin issue into one
shared sampler, owner-slot response routing with backpressure, and per-slot
request/response/texel/fault plus stall/issue-wait counters.  It complements
the Scala configuration tests, the standalone Verilator bench
(``tests/tmu/slice_tb.cpp``) and the full-RTL differential
(``tests/run_tex_slices_sim.py``) without requiring a simulator build.
"""

from __future__ import annotations

import random
import unittest


def validate_slices(slices: int) -> None:
    if slices not in (1, 2, 4):
        raise ValueError("tmuSlices must be 1, 2 or 4")


class SliceSchedulerModel:
    """Cycle model matching the RTL scheduler's registered state and counters."""

    def __init__(self, slices: int, *, mask_bits: int = 32) -> None:
        validate_slices(slices)
        if slices == 1:
            raise ValueError("model expects the multi-slot profile (2 or 4)")
        self.slices = slices
        self.mask_bits = mask_bits
        self.buf_valid = [False] * slices
        self.buf_req: list[dict | None] = [None] * slices
        self.inflight = False
        self.owner = 0
        self.rr = 0
        self.tex_base = 0
        self.reqs = [0] * slices
        self.resps = [0] * slices
        self.texels = [0] * slices
        self.faults = [0] * slices
        self.req_stall = 0
        self.resp_stall = 0
        self.issue_wait = 0
        self.tmu_req_fires: list[tuple[int, dict | None]] = []
        self.tmu_resps: list[tuple[int, dict]] = []

    def _pick(self) -> int:
        for off in range(self.slices):
            idx = (self.rr + off) & (self.slices - 1)
            if self.buf_valid[idx]:
                return idx
        return self.rr

    def step(
        self,
        *,
        req_valid: list[bool],
        req_bits: list[dict | None],
        sampler_ready: bool = True,
        texels_now: int = 0,
        tmu_resp_valid: bool = False,
        tmu_resp_bits: dict | None = None,
        resp_ready: list[bool] | None = None,
        perf_clear: bool = False,
    ) -> dict:
        assert len(req_valid) == self.slices
        assert len(req_bits) == self.slices
        if resp_ready is None:
            resp_ready = [True] * self.slices

        # Combinational signals from pre-edge state (matches the RTL wires).
        req_ready = [not self.buf_valid[s] for s in range(self.slices)]
        req_fire = [req_valid[s] and req_ready[s]
                    for s in range(self.slices)]
        any_buf = any(self.buf_valid)
        pick = self._pick()
        tmu_req_valid = any_buf and not self.inflight
        tmu_req_fire = tmu_req_valid and sampler_ready
        out_valid = self.inflight and tmu_resp_valid
        owner = self.owner
        resp_fire = out_valid and resp_ready[owner]

        req_stall_now = any(req_valid[s] and not req_ready[s]
                            for s in range(self.slices))
        issue_wait_now = any_buf and (self.inflight or not sampler_ready)
        resp_stall_now = out_valid and not resp_ready[owner]

        resp_fault = bool((tmu_resp_bits or {}).get("fault", False))
        tex_delta = texels_now - self.tex_base if resp_fire else 0

        # Registered updates.
        for s in range(self.slices):
            if req_fire[s]:
                self.buf_valid[s] = True
                self.buf_req[s] = req_bits[s]
        if tmu_req_fire:
            self.tmu_req_fires.append((pick, self.buf_req[pick]))
            self.buf_valid[pick] = False
            self.inflight = True
            self.owner = pick
            self.rr = (pick + 1) & (self.slices - 1)
            self.tex_base = texels_now
        if resp_fire:
            self.tmu_resps.append((owner, tmu_resp_bits or {}))
            self.inflight = False
            self.owner = 0

        if perf_clear:
            self.reqs = [0] * self.slices
            self.resps = [0] * self.slices
            self.texels = [0] * self.slices
            self.faults = [0] * self.slices
            self.req_stall = 0
            self.resp_stall = 0
            self.issue_wait = 0
        else:
            for s in range(self.slices):
                if req_fire[s]:
                    self.reqs[s] += 1
            if resp_fire:
                self.resps[owner] += 1
                self.texels[owner] += tex_delta
                if resp_fault:
                    self.faults[owner] += 1
            if req_stall_now:
                self.req_stall += 1
            if resp_stall_now:
                self.resp_stall += 1
            if issue_wait_now:
                self.issue_wait += 1

        return {
            "req_ready": req_ready,
            "req_fire": req_fire,
            "tmu_req_valid": tmu_req_valid,
            "tmu_req_fire": tmu_req_fire,
            "pick": pick,
            "resp_fire": resp_fire,
            "resp_owner": owner,
            "resp_stall": resp_stall_now,
            "stalls": self.req_stall + self.resp_stall + self.issue_wait,
        }


class TestTmuSliceSchedulerModel(unittest.TestCase):
    def idle(self, m: SliceSchedulerModel, **kw) -> dict:
        return m.step(req_valid=[False] * m.slices,
                      req_bits=[None] * m.slices, **kw)

    def test_supported_configs_and_negative_rejection(self) -> None:
        for n in (2, 4):
            self.assertEqual(SliceSchedulerModel(n).slices, n)
        for bad in (0, 1, 3, 8):
            with self.assertRaises(ValueError):
                SliceSchedulerModel(bad)

    def test_round_robin_issue_and_owner_routing(self) -> None:
        m = SliceSchedulerModel(4)
        # Cycle 1: accept requests into slots 0 and 1 (no issue until buffered).
        m.step(req_valid=[True, True, False, False],
               req_bits=[{"id": 0}, {"id": 1}, None, None],
               texels_now=0)
        self.assertFalse(m.inflight)
        self.assertEqual(m.reqs, [1, 1, 0, 0])
        # Cycle 2: issue slot 0; slot 1 stays buffered.
        m.step(req_valid=[False] * 4, req_bits=[None] * 4, texels_now=0)
        self.assertEqual(m.tmu_req_fires, [(0, {"id": 0})])
        self.assertTrue(m.inflight)
        self.assertEqual(m.owner, 0)
        # Cycle 3: slot 0 response returns; no new issue while in flight.
        m.step(req_valid=[False] * 4, req_bits=[None] * 4,
               texels_now=2, tmu_resp_valid=True,
               tmu_resp_bits={"fault": False}, resp_ready=[True] * 4)
        self.assertEqual(m.tmu_req_fires, [(0, {"id": 0})])
        self.assertEqual(m.tmu_resps[-1][0], 0)
        self.assertEqual(m.texels[0], 2)
        self.assertFalse(m.inflight)
        # Cycle 4: round-robin issues slot 1.
        m.step(req_valid=[False] * 4, req_bits=[None] * 4, texels_now=2)
        self.assertEqual(m.tmu_req_fires[-1], (1, {"id": 1}))
        self.assertEqual(m.owner, 1)
        # Cycle 5: slot 1 response returns; slot 2 accepted.
        m.step(req_valid=[False, False, True, False],
               req_bits=[None, None, {"id": 2}, None],
               texels_now=5, tmu_resp_valid=True,
               tmu_resp_bits={"fault": False}, resp_ready=[True] * 4)
        self.assertEqual(m.tmu_resps[-1][0], 1)
        self.assertEqual(m.texels[1], 3)
        self.assertFalse(m.inflight)
        # Cycle 6: slot 2 issues; cycle 7 its response returns.
        m.step(req_valid=[False] * 4, req_bits=[None] * 4, texels_now=5)
        self.assertEqual(m.tmu_req_fires[-1], (2, {"id": 2}))
        m.step(req_valid=[False] * 4, req_bits=[None] * 4,
               texels_now=6, tmu_resp_valid=True,
               tmu_resp_bits={"fault": False}, resp_ready=[True] * 4)
        self.assertEqual(m.tmu_resps[-1][0], 2)
        self.assertEqual(m.texels[2], 1)
        self.assertEqual(m.reqs, [1, 1, 1, 0])
        self.assertEqual(m.resps, [1, 1, 1, 0])

    def test_response_backpressure_and_fault_counters(self) -> None:
        m = SliceSchedulerModel(4)
        m.step(req_valid=[True, False, False, False],
               req_bits=[{"id": 7}, None, None, None], texels_now=1)
        # Issue slot 0 to the sampler.
        m.step(req_valid=[False] * 4, req_bits=[None] * 4, texels_now=1)
        self.assertTrue(m.inflight)
        # Sampler response valid but owner port not ready: hold and count stall.
        r = m.step(req_valid=[False] * 4, req_bits=[None] * 4, texels_now=4,
                   tmu_resp_valid=True, tmu_resp_bits={"fault": True},
                   resp_ready=[False, True, True, True])
        self.assertTrue(r["resp_stall"])
        self.assertTrue(m.inflight)
        self.assertEqual(m.resp_stall, 1)
        self.assertEqual(m.resps[0], 0)
        # Release with fault; one response, one fault, full texel attribution.
        r = m.step(req_valid=[False] * 4, req_bits=[None] * 4, texels_now=4,
                   tmu_resp_valid=True, tmu_resp_bits={"fault": True},
                   resp_ready=[True, True, True, True])
        self.assertTrue(r["resp_fire"])
        self.assertFalse(m.inflight)
        self.assertEqual(m.resps[0], 1)
        self.assertEqual(m.faults[0], 1)
        self.assertEqual(m.texels[0], 3)
        self.assertEqual(m.resp_stall, 1)

    def test_request_buffer_stall_and_issue_wait_counters(self) -> None:
        m = SliceSchedulerModel(2)
        m.step(req_valid=[True, False], req_bits=[{"id": 10}, None],
               texels_now=0)
        # Slot 0 is still buffered, so a retry on slot 0 counts a request stall.
        m.step(req_valid=[True, False], req_bits=[{"id": 11}, None],
               texels_now=0)
        self.assertEqual(m.req_stall, 1)
        self.assertEqual(m.reqs[0], 1)  # retry was not accepted
        self.assertEqual(m.tmu_req_fires, [(0, {"id": 10})])
        # A second buffered slot waits while the sampler request is in flight.
        m.step(req_valid=[False, True], req_bits=[None, {"id": 12}],
               texels_now=1)
        self.assertEqual(m.issue_wait, 0)
        self.assertEqual(m.reqs, [1, 1])
        # Hold the in-flight response with backpressure; buffered slot 1 is
        # blocked behind the in-flight sampler request.
        r = m.step(req_valid=[False] * 2, req_bits=[None] * 2,
                   texels_now=2, tmu_resp_valid=True,
                   tmu_resp_bits={"fault": False}, resp_ready=[False, True])
        self.assertTrue(r["resp_stall"])
        self.assertEqual(m.resp_stall, 1)
        self.assertEqual(m.issue_wait, 1)
        # Release the response: still counted as an issue wait for that cycle.
        m.step(req_valid=[False] * 2, req_bits=[None] * 2,
               texels_now=2, tmu_resp_valid=True,
               tmu_resp_bits={"fault": False}, resp_ready=[True, True])
        self.assertEqual(m.issue_wait, 2)
        self.assertEqual(m.resps[0], 1)
        self.assertEqual(m.texels[0], 2)
        m.step(req_valid=[False] * 2, req_bits=[None] * 2, texels_now=2)
        self.assertEqual(m.tmu_req_fires[-1], (1, {"id": 12}))
        self.assertGreaterEqual(m.req_stall + m.resp_stall + m.issue_wait, 4)

    def test_two_warp_six_request_rotation_uses_all_slots(self) -> None:
        m = SliceSchedulerModel(4)
        pending = [dict(id=i) for i in range(6)]
        core_rr = 0
        cycles = 0
        while pending or m.inflight or any(m.buf_valid):
            cycles += 1
            self.assertLess(cycles, 100)
            req_valid = [False] * 4
            req_bits = [None] * 4
            if pending:
                busy = [m.buf_valid[s] or (m.inflight and m.owner == s)
                        for s in range(4)]
                for off in range(4):
                    s = (core_rr + off) & 3
                    if not busy[s]:
                        req_valid[s] = True
                        req_bits[s] = pending[0]
                        break
            res = m.step(req_valid=req_valid, req_bits=req_bits,
                         texels_now=cycles,
                         tmu_resp_valid=m.inflight,
                         tmu_resp_bits={"fault": False},
                         resp_ready=[True] * 4)
            if any(res["req_fire"]):
                used = res["req_fire"].index(True)
                core_rr = (used + 1) & 3
                pending.pop(0)
        self.assertEqual(sum(m.reqs), 6)
        self.assertEqual(m.reqs, m.resps)
        self.assertEqual(m.reqs, [2, 2, 1, 1])  # round-robin slot rotation
        self.assertEqual(sum(m.faults), 0)
        self.assertTrue(all(r > 0 for r in m.reqs))
        self.assertTrue(all(t > 0 for t in m.texels))

    def test_seeded_random_invariants(self) -> None:
        for seed in range(25):
            rng = random.Random(seed)
            slices = 2 if seed % 2 == 0 else 4
            m = SliceSchedulerModel(slices)
            next_id = 0
            texels_now = 0
            for cycle in range(250):
                req_valid = []
                req_bits = []
                for s in range(slices):
                    if rng.random() < 0.35:
                        req_valid.append(True)
                        req_bits.append({"id": next_id, "slot_hint": s})
                        next_id += 1
                    else:
                        req_valid.append(False)
                        req_bits.append(None)
                resp_ready = [rng.random() < 0.65 for _ in range(slices)]
                if rng.random() < 0.5:
                    texels_now += rng.randint(0, 4)
                fault = rng.random() < 0.05
                m.step(req_valid=req_valid, req_bits=req_bits,
                       sampler_ready=rng.random() < 0.8,
                       texels_now=texels_now,
                       tmu_resp_valid=(cycle % 3 != 0),
                       tmu_resp_bits={"fault": fault, "id": cycle},
                       resp_ready=resp_ready)
                self.assertTrue(all(t >= 0 for t in m.texels))
                for s in range(slices):
                    self.assertLessEqual(m.resps[s], m.reqs[s])
                    self.assertLessEqual(m.faults[s], m.resps[s])
                self.assertEqual(len(m.tmu_resps), sum(m.resps))
                self.assertLessEqual(len(m.tmu_req_fires), sum(m.reqs))
            # Drain the scheduler exactly (no dropped buffered request).
            guard = 0
            while m.inflight or any(m.buf_valid):
                guard += 1
                self.assertLess(guard, 100)
                texels_now += 1
                m.step(req_valid=[False] * slices,
                       req_bits=[None] * slices,
                       texels_now=texels_now,
                       tmu_resp_valid=m.inflight,
                       tmu_resp_bits={"fault": False},
                       resp_ready=[True] * slices)
            self.assertFalse(m.inflight)
            self.assertFalse(any(m.buf_valid))
            self.assertEqual(m.reqs, m.resps)
            self.assertEqual(len(m.tmu_req_fires), sum(m.reqs))
            self.assertEqual(len(m.tmu_resps), sum(m.resps))
            self.assertTrue(any(r > 0 for r in m.reqs))
            # perfClear zeros every counter while leaving geometry intact.
            m.step(req_valid=[False] * slices,
                   req_bits=[None] * slices, perf_clear=True)
            self.assertEqual(m.reqs, [0] * slices)
            self.assertEqual(m.resps, [0] * slices)
            self.assertEqual(m.texels, [0] * slices)
            self.assertEqual(m.faults, [0] * slices)
            self.assertEqual((m.req_stall, m.resp_stall, m.issue_wait),
                             (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
