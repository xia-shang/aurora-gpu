"""G6.6q.4a model/unit tests for the bounded shared read-only L0 instruction cache.

This is a transaction-level Python model of ``SharedL0InstructionCache`` in
``hw/src/main/scala/aurora/SharedL0InstructionCache.scala``: bounded set-associative
lines with exact LRU, a bounded MSHR pool with same-line merges, single
outstanding downstream L1I-style lookups, per-port 8-entry response FIFOs/outstanding
caps, line invalidation with in-flight fill poisoning and global/L0-only
invalidation.  It complements the standalone Verilator bench
(``tests/l0i/l0i_tb.cpp``) and the full-RTL differential
(``tests/run_l0i_sim.py``).
"""

from __future__ import annotations

from collections import OrderedDict
import random
import unittest


def validate_geometry(bytes_: int, ways: int, mshrs: int) -> None:
    if ways not in (1, 2, 4):
        raise ValueError("sharedL0iWays must be 1, 2 or 4")
    if not (2 <= mshrs <= 8):
        raise ValueError("sharedL0iMshrEntries must be between 2 and 8")
    if bytes_ <= 0 or bytes_ % (64 * ways) != 0:
        raise ValueError("sharedL0iBytes must divide into 64 B x ways")
    sets = bytes_ // (64 * ways)
    if sets < 1 or (sets & (sets - 1)) != 0:
        raise ValueError("shared L0I set count must be a power of two")


class L0InstructionCacheModel:
    def __init__(self, *, bytes_: int = 2048, ways: int = 2,
                 mshrs: int = 2, ports: int = 4, fifo_depth: int = 8,
                 pending_depth: int = 16) -> None:
        validate_geometry(bytes_, ways, mshrs)
        if not (1 <= ports <= 16):
            raise ValueError("ports must be 1..16")
        self.bytes = bytes_
        self.ways = ways
        self.sets = bytes_ // (64 * ways)
        self.mshr_n = mshrs
        self.ports = ports
        self.fifo_depth = fifo_depth
        self.pending_depth = pending_depth
        # set -> list of line tags, oldest first (exact LRU); data separate.
        self.sets_lru: list[list[int]] = [[] for _ in range(self.sets)]
        self.data: dict[int, bytearray] = {}
        # MSHRs: line -> {"issued": bool, "poison": bool, "pending": [(p, tag)]}
        self.mshrs: dict[int, dict] = {}
        self.down_busy = False
        self.down_line: int | None = None
        self.down_discard = False
        self.resp_fifo: list[list[tuple[int, bytes]]] = [[] for _ in range(ports)]
        self.outstanding = [0] * ports
        # Counters
        self.reqs = self.hits = self.misses = self.merges = 0
        self.mshr_full_cycles = 0
        self.fills = self.evictions = 0
        self.down_reqs = self.down_bytes = 0
        self.invalidations = self.line_invalidations = 0
        self.host_invalidations = self.write_invalidations = 0
        self.invalidated_lines = 0
        self.fill_poisoned = 0
        self.hit_under_miss = 0
        self.resp_stall_cycles = 0
        self.down_stall_cycles = 0
        self.arb_stall_cycles = 0
        self.port_reqs = [0] * ports
        self.port_hits = [0] * ports
        self.port_misses = [0] * ports
        self.port_merges = [0] * ports

    @staticmethod
    def _line(addr: int) -> int:
        return addr & ~63

    def _set(self, line: int) -> int:
        return (line >> 6) & (self.sets - 1)

    def _hit(self, line: int) -> bool:
        return line in self.sets_lru[self._set(line)]

    def _touch(self, line: int) -> None:
        lru = self.sets_lru[self._set(line)]
        if line in lru:
            lru.remove(line)
        lru.append(line)

    def _evict_if_needed(self, line: int) -> bool:
        lru = self.sets_lru[self._set(line)]
        if line in lru:
            lru.remove(line)
        evicted = False
        while len(lru) >= self.ways:
            victim = lru.pop(0)
            self.data.pop(victim, None)
            evicted = True
        lru.append(line)
        return evicted

    def _can_accept(self, port: int, line: int) -> bool:
        if self.outstanding[port] >= self.fifo_depth:
            return False
        if self._hit(line):
            return True
        if line in self.mshrs and not self.mshrs[line]["poison"] and \
                len(self.mshrs[line]["pending"]) < self.pending_depth:
            return True
        return len(self.mshrs) < self.mshr_n

    def request(self, port: int, addr: int, tag: int) -> bool:
        line = self._line(addr)
        if not self._can_accept(port, line):
            if self.outstanding[port] >= self.fifo_depth:
                self.resp_stall_cycles += 1
            elif not self._hit(line) and line not in self.mshrs and \
                    len(self.mshrs) >= self.mshr_n:
                self.mshr_full_cycles += 1
            return False
        miss_active = bool(self.mshrs) or self.down_busy
        self.reqs += 1
        self.port_reqs[port] += 1
        self.outstanding[port] += 1
        if self._hit(line):
            self.hits += 1
            self.port_hits[port] += 1
            if miss_active:
                self.hit_under_miss += 1
            self._touch(line)
            self.resp_fifo[port].append((tag, bytes(self.data[line])))
        elif line in self.mshrs and not self.mshrs[line]["poison"] and \
                len(self.mshrs[line]["pending"]) < self.pending_depth:
            self.merges += 1
            self.port_merges[port] += 1
            self.mshrs[line]["pending"].append((port, tag))
        else:
            self.misses += 1
            self.port_misses[port] += 1
            self.mshrs[line] = {"issued": False, "poison": False,
                                "pending": [(port, tag)]}
        return True

    def issue_down(self) -> int | None:
        """Return the line address issued downstream, or None."""
        if self.down_busy:
            if any(not m["issued"] for m in self.mshrs.values()):
                self.down_stall_cycles += 1
            return None
        cand = [ln for ln, m in self.mshrs.items() if not m["issued"]]
        if not cand:
            return None
        line = cand[0]
        self.mshrs[line]["issued"] = True
        self.down_busy = True
        self.down_line = line
        self.down_reqs += 1
        self.down_bytes += 64
        return line

    def complete_down(self, line: int, payload: bytes, *,
                    force_stale: bytes | None = None) -> list[tuple[int, int]]:
        """Finish the outstanding downstream read for `line`.

        `payload` is the fetched line; `force_stale` optionally models a
        memory response that raced a write (the old line is delivered to
        already-accepted lookups but never installed when poisoned).
        """
        assert self.down_busy and self.down_line == line
        discard = self.down_discard
        self.down_busy = False
        self.down_line = None
        self.down_discard = False
        mshr = self.mshrs.pop(line, None)
        if mshr is None:
            if discard:
                self.fill_poisoned += 1
            return []
        deliver = list(mshr["pending"])
        if mshr["poison"] or discard:
            self.fill_poisoned += 1
            return deliver
        if self._evict_if_needed(line):
            self.evictions += 1
        self.data[line] = bytearray(payload)
        self.fills += 1
        return deliver

    def push_fill_responses(self, deliver: list[tuple[int, int]],
                            line_payload: bytes) -> None:
        for port, tag in deliver:
            self.resp_fifo[port].append((tag, line_payload))

    def pop_response(self, port: int) -> tuple[int, bytes] | None:
        if not self.resp_fifo[port]:
            return None
        item = self.resp_fifo[port].pop(0)
        self.outstanding[port] -= 1
        return item

    def invalidate_line(self, addr: int, kind: int = 2) -> None:
        line = self._line(addr)
        self.line_invalidations += 1
        if kind == 1:
            self.host_invalidations += 1
        elif kind == 2:
            self.write_invalidations += 1
        lru = self.sets_lru[self._set(line)]
        if line in lru:
            lru.remove(line)
            self.data.pop(line, None)
            self.invalidated_lines += 1
        if line in self.mshrs and not self.mshrs[line]["poison"]:
            self.mshrs[line]["poison"] = True
            self.invalidated_lines += 1

    def invalidate_local(self) -> None:
        """Invalidate L0 only; preserve/drain an in-flight downstream lookup."""
        self.invalidations += 1
        self.invalidated_lines += sum(len(v) for v in self.sets_lru)
        self.invalidated_lines += len(self.mshrs)
        self.invalidated_lines += sum(len(f) for f in self.resp_fifo)
        for lru in self.sets_lru:
            lru.clear()
        self.data.clear()
        self.mshrs.clear()
        for p in range(self.ports):
            self.resp_fifo[p].clear()
            self.outstanding[p] = 0
        if self.down_busy:
            self.down_discard = True

    def invalidate_all(self) -> None:
        self.invalidations += 1
        self.invalidated_lines += sum(len(v) for v in self.sets_lru)
        self.invalidated_lines += len(self.mshrs)
        self.invalidated_lines += sum(len(f) for f in self.resp_fifo)
        for lru in self.sets_lru:
            lru.clear()
        self.data.clear()
        self.mshrs.clear()
        self.down_busy = False
        self.down_line = None
        self.down_discard = False
        for p in range(self.ports):
            self.resp_fifo[p].clear()
            self.outstanding[p] = 0


def make_payload(seed: int) -> bytes:
    return bytes(((seed * 17 + i * 29) & 0xFF) for i in range(64))


class TestSharedL0InstructionCacheModel(unittest.TestCase):
    def test_geometry_and_negative_validation(self) -> None:
        for ways in (1, 2, 4):
            for mshrs in (2, 4, 8):
                validate_geometry(64 * ways * 8, ways, mshrs)
        for bad in ((True, 2, 2), (2048, 3, 2), (2048, 2, 1),
                    (2048, 2, 9), (100, 2, 2), (384, 2, 2), (0, 2, 2)):
            with self.assertRaises(ValueError):
                validate_geometry(*bad)

    def test_cross_port_hit_and_same_line_merge(self) -> None:
        m = L0InstructionCacheModel()
        a = 0x2400
        self.assertTrue(m.request(0, a, 0x11))
        self.assertEqual(m.issue_down(), a)
        self.assertEqual(m.complete_down(a, make_payload(1)), [(0, 0x11)])
        m.push_fill_responses([(0, 0x11)], make_payload(1))
        self.assertEqual(m.pop_response(0), (0x11, make_payload(1)))
        self.assertTrue(m.request(1, a, 0x22))
        self.assertIsNone(m.issue_down())
        self.assertEqual(m.pop_response(1), (0x22, make_payload(1)))
        self.assertEqual((m.hits, m.misses, m.port_hits[1]), (1, 1, 1))

        # Same-line cross-port merge: one downstream read for three ports.
        b = 0x2800
        for port, tag in ((0, 0x31), (1, 0x32), (2, 0x33)):
            self.assertTrue(m.request(port, b, tag))
        self.assertEqual(m.issue_down(), b)
        deliver = m.complete_down(b, make_payload(2))
        self.assertEqual(deliver, [(0, 0x31), (1, 0x32), (2, 0x33)])
        self.assertEqual(m.merges, 2)
        self.assertIsNone(m.issue_down())
        self.assertEqual(m.reqs, m.hits + m.misses + m.merges)

    def test_hit_under_miss_and_mshr_full(self) -> None:
        m = L0InstructionCacheModel(mshrs=2)
        hot, m0, m1, m2 = 0x0000, 0x4000, 0x4400, 0x4800
        self.assertTrue(m.request(0, hot, 1))
        self.assertEqual(m.issue_down(), hot)
        m.push_fill_responses(m.complete_down(hot, make_payload(3)),
                              make_payload(3))
        m.pop_response(0)
        self.assertTrue(m.request(0, m0, 2))
        self.assertTrue(m.request(1, m1, 3))
        self.assertEqual(m.issue_down(), m0)
        # Hit while an MSHR/fill is active.
        self.assertTrue(m.request(2, hot, 4))
        self.assertEqual(m.hit_under_miss, 1)
        self.assertIsNotNone(m.pop_response(2))
        # Third distinct miss stalls with both MSHRs busy.
        self.assertFalse(m.request(3, m2, 5))
        self.assertEqual(m.mshr_full_cycles, 1)
        self.assertEqual((m.hits, m.misses, m.merges), (1, 3, 0))

    def test_response_fifo_outstanding_backpressure(self) -> None:
        m = L0InstructionCacheModel()
        a = 0x0400
        self.assertTrue(m.request(0, a, 0))
        self.assertEqual(m.issue_down(), a)
        m.push_fill_responses(m.complete_down(a, make_payload(4)),
                              make_payload(4))
        self.assertEqual(m.pop_response(0)[0], 0)
        for i in range(8):
            self.assertTrue(m.request(0, a, 10 + i))
        self.assertFalse(m.request(0, a, 99))
        self.assertEqual(m.outstanding[0], 8)
        self.assertEqual(m.resp_stall_cycles, 1)
        for i in range(8):
            self.assertEqual(m.pop_response(0)[0], 10 + i)
        self.assertTrue(m.request(0, a, 99))

    def test_lru_eviction_exact(self) -> None:
        m = L0InstructionCacheModel(bytes_=256, ways=2)  # 2 sets x 2 ways
        base = 0x2000  # set 0
        t0, t1, t2 = base, base + 0x800, base + 0x1000
        # Fill t0, t1; touch t0 so t1 is LRU; fill t2 evicts t1.
        for addr, tag in ((t0, 1), (t1, 2)):
            self.assertTrue(m.request(0, addr, tag))
            self.assertEqual(m.issue_down(), addr)
            m.complete_down(addr, make_payload(tag))
        self.assertTrue(m.request(0, t0, 3))
        self.assertIsNone(m.issue_down())
        self.assertTrue(m.request(0, t2, 4))
        self.assertEqual(m.issue_down(), t2)
        m.complete_down(t2, make_payload(4))
        self.assertEqual(m.evictions, 1)
        self.assertTrue(m.request(0, t0, 5))       # survivor hits
        self.assertIsNone(m.issue_down())
        self.assertTrue(m.request(0, t1, 6))       # evicted misses
        self.assertEqual(m.issue_down(), t1)

    def test_line_invalidation_and_fill_poisoning(self) -> None:
        m = L0InstructionCacheModel()
        a = 0x2C00
        self.assertTrue(m.request(0, a, 1))
        self.assertEqual(m.issue_down(), a)
        m.complete_down(a, make_payload(5))
        self.assertTrue(m.request(0, a, 2))
        self.assertEqual(m.pop_response(0)[1], make_payload(5))
        m.invalidate_line(a, kind=1)
        self.assertEqual((m.host_invalidations, m.line_invalidations,
                          m.invalidated_lines), (1, 1, 1))
        self.assertTrue(m.request(0, a, 3))  # miss after invalidation
        self.assertEqual(m.issue_down(), a)
        self.assertEqual(m.complete_down(a, make_payload(7)), [(0, 3)])
        m.push_fill_responses([(0, 3)], make_payload(7))
        self.assertEqual(m.pop_response(0), (3, make_payload(7)))

        # Invalidate while the fill is in flight: response completes with the
        # old payload but the poisoned fill is not installed.
        p = 0x3000
        self.assertTrue(m.request(1, p, 4))
        self.assertEqual(m.issue_down(), p)
        old = make_payload(6)
        m.invalidate_line(p, kind=2)
        self.assertEqual((m.write_invalidations, m.fill_poisoned), (1, 0))
        self.assertEqual(m.complete_down(p, old), [(1, 4)])
        self.assertEqual(m.fill_poisoned, 1)
        m.push_fill_responses([(1, 4)], old)
        self.assertEqual(m.pop_response(1), (4, old))
        self.assertTrue(m.request(1, p, 5))
        self.assertEqual(m.issue_down(), p)  # was not installed

    def test_global_invalidation_and_perf_counters(self) -> None:
        m = L0InstructionCacheModel()
        a, b = 0x5000, 0x5400
        for port, addr, tag in ((0, a, 1), (1, b, 2)):
            self.assertTrue(m.request(port, addr, tag))
        self.assertEqual(m.issue_down(), a)
        m.invalidate_all()
        self.assertEqual(m.invalidations, 1)
        self.assertEqual(m.invalidated_lines, 2)  # two MSHRs
        self.assertFalse(m.down_busy)
        self.assertIsNone(m.issue_down())
        self.assertTrue(m.request(0, a, 3))
        self.assertEqual(m.issue_down(), a)
        # In-flight local invalidation keeps the downstream lookup draining
        # and discards its response without install or leak.
        m.invalidate_local()
        self.assertTrue(m.down_busy)
        self.assertEqual(m.complete_down(a, make_payload(8)), [])
        self.assertEqual(m.fill_poisoned, 1)
        self.assertFalse(m.down_busy)
        self.assertTrue(m.request(0, a, 4))
        self.assertEqual(m.issue_down(), a)
        self.assertEqual(m.complete_down(a, make_payload(9)), [(0, 4)])

    def test_seeded_random_invariants(self) -> None:
        for seed in range(8):
            rng = random.Random(seed)
            m = L0InstructionCacheModel(bytes_=512, ways=2, mshrs=2)
            next_tag = [0] * 4
            lines = [(0x10000 + (i * 0x80)) for i in range(12)]
            for _ in range(1200):
                port = rng.randrange(4)
                line = rng.choice(lines)
                addr = line + rng.randrange(0, 64, 4)
                tag = next_tag[port] & 0xFF
                if m.request(port, addr, tag):
                    next_tag[port] += 1
                if rng.random() < 0.5:
                    issued = m.issue_down()
                    if issued is not None:
                        payload = make_payload(rng.randrange(1, 200))
                        deliver = m.complete_down(issued, payload)
                        m.push_fill_responses(deliver, payload)
                if rng.random() < 0.3:
                    victim = rng.choice(lines)
                    m.invalidate_line(victim + rng.randrange(0, 64, 4),
                                      kind=rng.choice((1, 2)))
                if rng.random() < 0.7:
                    got = m.pop_response(port)
                    if got is not None:
                        _tag_r, data = got
                        self.assertEqual(len(data), 64)
                # Drain occasionally to keep bounded queues moving.
                if rng.random() < 0.1:
                    for p in range(4):
                        if rng.random() < 0.5:
                            m.pop_response(p)
            self.assertEqual(m.reqs,
                             m.hits + m.misses + m.merges)
            self.assertEqual(sum(m.port_reqs), m.reqs)
            self.assertEqual(sum(m.port_hits), m.hits)
            self.assertEqual(sum(m.port_misses), m.misses)
            self.assertEqual(sum(m.port_merges), m.merges)
            self.assertLessEqual(sum(m.outstanding), 4 * m.fifo_depth)
            self.assertLessEqual(len(m.mshrs), m.mshr_n)

    def test_source_wiring_and_window_constants(self) -> None:
        import pathlib
        root = pathlib.Path(__file__).resolve().parents[1]
        sim = (root / "hw/src/main/scala/aurora/SimConfig.scala").read_text()
        top = (root / "hw/src/main/scala/aurora/AuroraTop.scala").read_text()
        build = (root / "scripts/build_sim.sh").read_text()
        host = (root / "hw/src/main/scala/aurora/Host.scala").read_text()
        cu = (root / "hw/src/main/scala/aurora/ComputeUnit.scala").read_text()
        cache = (root / "hw/src/main/scala/aurora/SharedL0InstructionCache.scala").read_text()
        self.assertIn("AURORA_SHARED_L0I", sim)
        self.assertIn("simSharedL0i", sim)
        self.assertIn("SharedL0InstructionCache", top)
        self.assertIn("SharedL0ILineBridge", top)
        self.assertIn("sharedL0iCtlLocal", top)
        self.assertIn("sharedL0iCtlGlobal", top)
        self.assertIn("sharedL0iHostLineInv", top)
        self.assertIn("sharedL0iWriteSnoop", top)
        self.assertIn("L0I_SHARED_BASE = 0x2840", host)
        self.assertIn("L0I_SHARED_END = 0x28a0", host)
        self.assertIn("AURORA_SHARED_L0I", build)
        self.assertIn("obj_dir_shared_l0i", build)
        self.assertIn("AURORA_SHARED_L0I is a separate opt-in build profile",
                      build)
        self.assertIn("sharedL0iReq", cu)
        self.assertIn("class SharedL0InstructionCache", cache)
        self.assertIn("l0i_tb", (root / "tests/l0i/run.sh").read_text())


if __name__ == "__main__":
    unittest.main()
