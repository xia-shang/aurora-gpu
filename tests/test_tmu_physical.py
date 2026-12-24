"""G6.9g/rptmux reference model for physical 4-TMU/SM sampler replication.

Pure-Python cycle model of the four independent TextureUnit request contexts
and the single-outstanding round-robin downstream memory arbiter in
``hw/src/main/scala/aurora/TmuPhysical.scala``.  It pins exact per-TMU
request/response/texel/fault accounting, deterministic round-robin grants,
contention/wait counters, backpressure without drops and bounded starvation
behaviour without requiring a simulator build.  Complements the standalone
Verilator bench (``tests/tmu/run_physical.sh``) and the full-RTL differential
(``tests/run_tex_slices_sim.py`` against an ``AURORA_PHYS_TMU=4`` build).
"""

from __future__ import annotations

import random
import unittest


def validate_physical_config(*, physical_tmus: int = 1, tmu_slices: int = 1,
                             shared_l1t: bool = False,
                             shared_l0t: bool = False,
                             shared_l0i: bool = False,
                             shared_hier: bool = False,
                             shared_l0i_hier: bool = False,
                             texture_mmu: bool = False,
                             num_cu: int = 1) -> None:
    if physical_tmus not in (1, 4):
        raise ValueError("physicalTmus must be 1 or 4")
    if shared_l0t and not shared_l1t:
        raise ValueError("sharedL0t requires sharedL1t")
    if shared_l0i and not shared_hier and shared_l1t:
        raise ValueError("sharedL0i is separate from shared L1T/L0T unless sharedHier")
    if shared_l0i and not shared_hier and tmu_slices != 1:
        raise ValueError("sharedL0i with tmuSlices requires sharedHier")
    if shared_hier and not (shared_l1t and shared_l0t and shared_l0i):
        raise ValueError("sharedHier requires sharedL1t+sharedL0t+sharedL0i")
    if physical_tmus == 4:
        if tmu_slices != 4:
            raise ValueError("physicalTmus=4 requires tmuSlices=4")
        if texture_mmu:
            raise ValueError("physicalTmus=4 does not support textureMmu")
        if shared_l0i_hier:
            raise ValueError("physicalTmus=4 does not support sharedL0iHier")
        if shared_l1t and num_cu * physical_tmus > 16:
            raise ValueError("shared physical TMUs support up to 16 ports")
    else:
        if shared_l1t and num_cu > 16:
            raise ValueError("sharedL1t supports up to 16 CUs")


class PhysicalTmuModel:
    """Cycle model of the four TMUs + round-robin line-read arbiter."""

    def __init__(self, *, tmus: int = 4, mem_latency: int = 3) -> None:
        if tmus != 4:
            raise ValueError("physical model supports exactly four TMUs")
        self.n = tmus
        self.mem_latency = mem_latency
        self.rr = 0
        self.inflight = False
        self.owner = 0
        self.mem_resp_ready = True
        self.mem_resp_valid = False
        self.mem_resp_countdown = 0
        self.mem_granted: list[int] = []
        self.cycle = 0
        self.reset_stats()

    def reset_stats(self) -> None:
        self.reqs = [0] * self.n
        self.resps = [0] * self.n
        self.texels = [0] * self.n
        self.faults = [0] * self.n
        self.grants = [0] * self.n
        self.wait_cycles = [0] * self.n
        self.wait_age = [0] * self.n
        self.contention_cycles = 0
        self.grant_cycles = 0
        self.starvation_cycles = 0
        self.max_wait_age = 0
        self.req_stall_cycles = 0
        self.resp_stall_cycles = 0
        self.issue_wait_cycles = 0

    def step(self, *, up_req_valid: list[bool],
             up_req_ready: list[bool],
             up_resp_valid: list[bool],
             up_resp_ready: list[bool],
             up_resp_fault: list[bool],
             mem_req_valid: list[bool],
             texel_deltas: list[int] | None = None,
             perf_clear: bool = False) -> dict:
        assert len(up_req_valid) == self.n
        assert len(mem_req_valid) == self.n
        if texel_deltas is None:
            texel_deltas = [0] * self.n
        # combinational
        any_mem = any(mem_req_valid)
        pending_count = sum(1 for v in mem_req_valid if v)
        pick = self.rr
        for off in range(self.n):
            idx = (self.rr + off) % self.n
            if mem_req_valid[idx]:
                pick = idx
                break
        grant_fire = (not self.inflight) and any_mem and self.mem_resp_ready
        issue_wait_now = any_mem and not grant_fire
        req_stall_now = any(up_req_valid[i] and not up_req_ready[i]
                            for i in range(self.n))
        resp_stall_now = any(up_resp_valid[i] and not up_resp_ready[i]
                             for i in range(self.n))
        contention_now = pending_count >= 2
        starve_now = pending_count >= 2 and any(a >= 31 for a in self.wait_age)
        up_req_fire = [up_req_valid[i] and up_req_ready[i]
                       for i in range(self.n)]
        up_resp_fire = [up_resp_valid[i] and up_resp_ready[i]
                        for i in range(self.n)]
        # registered
        if grant_fire:
            self.mem_granted.append(pick)
            self.owner = pick
            self.inflight = True
            self.rr = (pick + 1) % self.n
            self.mem_resp_countdown = self.mem_latency
        # model memory response ready signals independent of DUT (test drives)
        resp_fire = (self.inflight and self.mem_resp_valid and
                     self.mem_resp_ready)
        new_inflight = self.inflight
        if resp_fire:
            new_inflight = False
        if perf_clear:
            self.reset_stats()
        else:
            for i in range(self.n):
                if up_req_fire[i]:
                    self.reqs[i] += 1
                if up_resp_fire[i]:
                    self.resps[i] += 1
                    self.texels[i] += texel_deltas[i]
                    if up_resp_fault[i]:
                        self.faults[i] += 1
                granted = grant_fire and pick == i
                waiting = mem_req_valid[i] and not granted
                if granted:
                    self.grants[i] += 1
                    self.wait_age[i] = 0
                elif waiting:
                    self.wait_cycles[i] += 1
                    self.wait_age[i] = min(0xFF, self.wait_age[i] + 1)
                else:
                    self.wait_age[i] = 0
            if req_stall_now:
                self.req_stall_cycles += 1
            if resp_stall_now:
                self.resp_stall_cycles += 1
            if issue_wait_now:
                self.issue_wait_cycles += 1
            if contention_now:
                self.contention_cycles += 1
            if grant_fire:
                self.grant_cycles += 1
            if starve_now:
                self.starvation_cycles += 1
            self.max_wait_age = max(self.max_wait_age, max(self.wait_age))
        self.inflight = new_inflight
        self.cycle += 1
        return {
            "grant_fire": grant_fire, "grant_owner": pick,
            "contention": contention_now, "issue_wait": issue_wait_now,
            "resp_fire": resp_fire, "inflight": self.inflight,
        }


class SharedPhysicalPortArbModel:
    """Four tagged TMU line-lookup ports arbitrated one grant per cycle."""

    def __init__(self, n: int = 4) -> None:
        self.n = n
        self.rr = 0
        self.reset_stats()

    def reset_stats(self) -> None:
        self.grants = [0] * self.n
        self.waits = [0] * self.n
        self.wait_age = [0] * self.n
        self.grant_cycles = 0
        self.contention_cycles = 0
        self.starvation_cycles = 0
        self.max_wait_age = 0
        self.issue_wait_cycles = 0

    def step(self, valid: list[bool]) -> list[bool]:
        assert len(valid) == self.n
        pending = sum(1 for v in valid if v)
        pick = None
        for off in range(self.n):
            idx = (self.rr + off) % self.n
            if valid[idx]:
                pick = idx
                break
        granted = [False] * self.n
        if pick is not None:
            granted[pick] = True
            self.rr = (pick + 1) % self.n
        contested = pending >= 2
        starve = contested and any(a >= 31 for a in self.wait_age)
        max_age_now = max(self.wait_age)
        for i in range(self.n):
            if granted[i]:
                self.grants[i] += 1
                self.wait_age[i] = 0
            elif valid[i]:
                self.waits[i] += 1
                self.wait_age[i] = min(0xFF, self.wait_age[i] + 1)
            else:
                self.wait_age[i] = 0
        if pick is not None:
            self.grant_cycles += 1
        if any(valid) and pick is None:
            self.issue_wait_cycles += 1
        if contested:
            self.contention_cycles += 1
        if starve:
            self.starvation_cycles += 1
        self.max_wait_age = max(self.max_wait_age, max_age_now,
                                max(self.wait_age))
        return granted


class TestPhysicalTmuModel(unittest.TestCase):
    def test_config_contract_and_negative_rejection(self) -> None:
        validate_physical_config(physical_tmus=1, tmu_slices=1)
        validate_physical_config(physical_tmus=4, tmu_slices=4)
        validate_physical_config(physical_tmus=4, tmu_slices=4,
                                 shared_l1t=True, shared_l0t=True)
        validate_physical_config(physical_tmus=4, tmu_slices=4,
                                 shared_l1t=True, shared_l0t=True,
                                 shared_l0i=True, shared_hier=True)
        validate_physical_config(physical_tmus=4, tmu_slices=4,
                                 shared_l1t=True, num_cu=4)
        for bad in (
            dict(physical_tmus=2),
            dict(physical_tmus=4, tmu_slices=1),
            dict(physical_tmus=4, tmu_slices=2),
            dict(physical_tmus=4, tmu_slices=4, texture_mmu=True),
            dict(physical_tmus=4, tmu_slices=4, shared_l0t=True),
            dict(physical_tmus=4, tmu_slices=4, shared_l0i=True),
            dict(physical_tmus=4, tmu_slices=4, shared_l1t=True,
                 shared_l0t=True, shared_l0i=True, shared_hier=True,
                 shared_l0i_hier=True),
            dict(physical_tmus=4, tmu_slices=4, shared_l1t=True, num_cu=5),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_physical_config(**bad)

    def test_shared_port_arbitration_evidence_and_contention(self) -> None:
        m = SharedPhysicalPortArbModel(4)
        order = []
        for _ in range(4):
            g = m.step([True] * 4)
            self.assertEqual(sum(g), 1)
            order.append(g.index(True))
        self.assertEqual(order, [0, 1, 2, 3])
        self.assertEqual(m.grants, [1, 1, 1, 1])
        self.assertEqual(m.grant_cycles, 4)
        self.assertEqual(m.contention_cycles, 4)
        self.assertEqual(m.starvation_cycles, 0)
        self.assertGreater(m.contention_cycles, 0)
        # Four continuous requesters wait 0..3 cycles respectively.
        m.reset_stats()
        for _ in range(40):
            g = m.step([True] * 4)
            self.assertEqual(sum(g), 1)
        self.assertEqual(m.grants, [10, 10, 10, 10])
        self.assertEqual(m.grant_cycles, 40)
        self.assertEqual(m.contention_cycles, 40)
        self.assertTrue(all(w > 0 for w in m.waits))
        self.assertGreater(m.max_wait_age, 0)
        self.assertEqual(m.starvation_cycles, 0)
        # Uncontended single-port traffic counts no contention.
        m.reset_stats()
        for _ in range(5):
            self.assertEqual(m.step([False, False, True, False]),
                             [False, False, True, False])
        self.assertEqual(m.grants, [0, 0, 5, 0])
        self.assertEqual(m.contention_cycles, 0)
        self.assertEqual(m.waits[2], 0)
        # Seeded randomized invariants keep exact per-port sums and fairness.
        rng = random.Random(0x4A2B)
        m.reset_stats()
        for _ in range(600):
            valid = [rng.random() < 0.6 for _ in range(4)]
            before = list(m.grants)
            g = m.step(valid)
            self.assertLessEqual(sum(g), 1)
            for i in range(4):
                if g[i]:
                    self.assertTrue(valid[i])
                    self.assertEqual(m.grants[i], before[i] + 1)
            self.assertEqual(sum(m.grants), m.grant_cycles)
            self.assertLessEqual(sum(m.grants), 600)
        self.assertEqual(m.starvation_cycles, 0)
        self.assertLessEqual(m.max_wait_age, 4)

    def test_physical_four_tmu_share_l0_cache_and_merge(self) -> None:
        from test_tmu_l0 import L0CacheModel
        cache = L0CacheModel(ports=4)
        line = 0x4000
        # All four physical TMUs request the same line: one miss + 3 merges.
        for p in range(4):
            self.assertTrue(cache.request(p, line + 4 * p, tag=0x30 + p))
        self.assertEqual((cache.reqs, cache.misses, cache.merges),
                         (4, 1, 3))
        self.assertEqual(cache.port_misses, [1, 0, 0, 0])
        issued = cache.issue_l1()
        self.assertEqual(issued, line)
        delivered = cache.complete_l1(issued, b"\x11" * 64)
        self.assertEqual(len(delivered), 4)
        cache.push_fill_responses(delivered, b"\x11" * 64)
        self.assertEqual(cache.fills, 1)
        for p in range(4):
            got = cache.pop_response(p)
            self.assertEqual(got, (0x30 + p, b"\x11" * 64))
        # Cross-TMU hits on the installed line, no downstream read.
        for p in range(4):
            self.assertTrue(cache.request(p, line, tag=0x40 + p))
        self.assertEqual(cache.issue_l1(), None)
        self.assertEqual(cache.hits, 4)
        for p in range(4):
            self.assertEqual(cache.pop_response(p)[0], 0x40 + p)
        # Host line invalidation poisons/removes the shared line once, and a
        # second physical TMU port refills it.
        cache.invalidate_line(line, kind=1)
        self.assertEqual((cache.host_invalidations, cache.invalidated_lines),
                         (1, 1))
        self.assertTrue(cache.request(3, line, tag=0x55))
        self.assertEqual(cache.issue_l1(), line)
        cache.complete_l1(line, b"\x22" * 64)
        self.assertEqual(sum(cache.port_reqs), cache.reqs)
        self.assertEqual(cache.reqs, cache.hits + cache.misses + cache.merges)

    def test_round_robin_fairness_and_exact_counters(self) -> None:
        m = PhysicalTmuModel(mem_latency=3)
        # Seed initial requests on all four TMUs without memory traffic.
        for i in range(4):
            m.step(up_req_valid=[i == p for p in range(4)],
                   up_req_ready=[True] * 4,
                   up_resp_valid=[False] * 4, up_resp_ready=[True] * 4,
                   up_resp_fault=[False] * 4,
                   mem_req_valid=[False] * 4)
        self.assertEqual(m.reqs, [1, 1, 1, 1])
        # All four TMUs now contend for memory; grants must rotate 0,1,2,3.
        grant_order = []
        for _ in range(4):
            m.inflight = False
            r = m.step(up_req_valid=[False] * 4, up_req_ready=[True] * 4,
                       up_resp_valid=[False] * 4, up_resp_ready=[True] * 4,
                       up_resp_fault=[False] * 4,
                       mem_req_valid=[True] * 4)
            self.assertTrue(r["grant_fire"])
            grant_order.append(r["grant_owner"])
        self.assertEqual(grant_order, [0, 1, 2, 3])
        self.assertEqual(m.grants, [1, 1, 1, 1])
        self.assertEqual(m.grant_cycles, 4)
        self.assertGreater(m.contention_cycles, 0)
        self.assertEqual(m.starvation_cycles, 0)
        self.assertLessEqual(m.max_wait_age, 4)
        self.assertEqual([sum(m.grants)], [4])
        # Drain all responses and verify per-TMU attribution.
        for i in range(4):
            m.step(up_req_valid=[False] * 4, up_req_ready=[True] * 4,
                   up_resp_valid=[p == i for p in range(4)],
                   up_resp_ready=[True] * 4,
                   up_resp_fault=[p == i for p in range(4)],
                   mem_req_valid=[False] * 4,
                   texel_deltas=[2 if p == i else 0 for p in range(4)])
        self.assertEqual(m.resps, [1, 1, 1, 1])
        self.assertEqual(m.texels, [2, 2, 2, 2])
        self.assertEqual(m.faults, [1, 1, 1, 1])

    def test_backpressure_no_drop_and_perf_clear(self) -> None:
        m = PhysicalTmuModel(mem_latency=1)
        m.step(up_req_valid=[True, False, False, False],
               up_req_ready=[False, True, True, True],
               up_resp_valid=[False] * 4, up_resp_ready=[True] * 4,
               up_resp_fault=[False] * 4,
               mem_req_valid=[False] * 4)
        self.assertEqual(m.req_stall_cycles, 1)
        self.assertEqual(m.reqs, [0, 0, 0, 0])  # not accepted while stalled
        m.step(up_req_valid=[False] * 4, up_req_ready=[True] * 4,
               up_resp_valid=[True, False, False, False],
               up_resp_ready=[False, True, True, True],
               up_resp_fault=[False] * 4,
               mem_req_valid=[False] * 4)
        self.assertEqual(m.resp_stall_cycles, 1)
        self.assertEqual(m.resps, [0, 0, 0, 0])
        m.reset_stats()
        self.assertEqual((m.reqs, m.resps, m.contention_cycles,
                          m.grant_cycles), ([0] * 4, [0] * 4, 0, 0))

    def test_seeded_random_invariants_and_bounded_wait(self) -> None:
        rng = random.Random(0x5EED)
        m = PhysicalTmuModel(mem_latency=2)
        for _ in range(400):
            mem_req_valid = [rng.random() < 0.45 for _ in range(4)]
            up_resp_valid = [rng.random() < 0.35 for _ in range(4)]
            resp_ready = [rng.random() < 0.7 for _ in range(4)]
            up_resp_fire = [up_resp_valid[i] and resp_ready[i]
                            for i in range(4)]
            m.inflight = False  # isolate grant/fairness accounting
            before = list(m.grants)
            r = m.step(
                up_req_valid=[rng.random() < 0.5 for _ in range(4)],
                up_req_ready=[rng.random() < 0.6 for _ in range(4)],
                up_resp_valid=up_resp_valid,
                up_resp_ready=resp_ready,
                up_resp_fault=[rng.random() < 0.05 for _ in range(4)],
                mem_req_valid=mem_req_valid,
                texel_deltas=[rng.randrange(0, 3) for _ in range(4)])
            if r["grant_fire"]:
                self.assertEqual(sum(m.grants), sum(before) + 1)
                self.assertEqual(m.grants[r["grant_owner"]],
                                 before[r["grant_owner"]] + 1)
            self.assertEqual(sum(m.grants), m.grant_cycles)
            self.assertEqual(m.starvation_cycles, 0)
            self.assertTrue(all(v >= 0 for v in m.reqs + m.resps +
                                m.texels + m.faults))
        self.assertLessEqual(m.max_wait_age, 8)
        self.assertEqual(sum(m.texels) >= 0, True)


if __name__ == "__main__":
    unittest.main()
