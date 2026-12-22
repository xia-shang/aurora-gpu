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
        # Like the local invalidate, an in-flight downstream lookup is still
        # drained and discarded without install or leak.
        if self.down_busy:
            self.down_discard = True
        for p in range(self.ports):
            self.resp_fifo[p].clear()
            self.outstanding[p] = 0


def make_payload(seed: int) -> bytes:
    return bytes(((seed * 17 + i * 29) & 0xFF) for i in range(64))


def validate_hierarchy_config(*, shared_l0i: bool, shared_l0i_hier: bool,
                              l1i_bytes: int = 32 * 1024,
                              l1i_ways: int = 2,
                              l1i_mshrs: int = 4,
                              use_mmu: bool = False,
                              shared_l1t: bool = False,
                              l2_pipe: bool = False) -> None:
    """Mirror AuroraConfig's G6.6q.4c loud rejection rules."""
    if shared_l0i_hier and not shared_l0i:
        raise ValueError("sharedL0iHier requires sharedL0i=true")
    if not shared_l0i:
        return
    if use_mmu:
        raise ValueError("sharedL0i does not support useMmu=true")
    if shared_l1t:
        raise ValueError("sharedL0i is separate from shared L1T/L0T")
    if l2_pipe:
        raise ValueError("sharedL0i requires the default serial L2 path")
    if shared_l0i_hier:
        if l1i_ways != 2:
            raise ValueError("sharedL0iHier requires the 2-way private L1I")
        if not (2 <= l1i_mshrs <= 8):
            raise ValueError("private L1I MSHR entries must be 2..8")
        if l1i_bytes <= 0 or l1i_bytes % (64 * l1i_ways) != 0:
            raise ValueError("l1iBytes must divide into 64 B x l1iWays")
        sets = l1i_bytes // (64 * l1i_ways)
        if sets < 2 or (sets & (sets - 1)) != 0:
            raise ValueError("private L1I set count must be a power of two >= 2")


class PrivateL1IModel:
    """Transaction-level model of the coherent private per-CU L1I behind L0I.

    The model tracks the same bounded structures that matter for the hierarchy
    contract: exact per-set LRU lines, up to ``mshrs`` in-flight line fills
    with same-line merges and fill poisoning, a bounded in-order reply queue,
    a single-outstanding adapter to the shared L0 service, and replay of an
    accepted L0 fill dropped by an L0-only/global invalidate.
    """

    def __init__(self, *, bytes_: int = 32 * 1024, ways: int = 2,
                 mshrs: int = 4, reply_depth: int = 8) -> None:
        if ways != 2:
            raise ValueError("hierarchy private L1I implements 2-way assoc")
        if not (2 <= mshrs <= 8):
            raise ValueError("private L1I MSHRs must be 2..8")
        if bytes_ <= 0 or bytes_ % (64 * ways) != 0:
            raise ValueError("l1iBytes must divide into 64 B x ways")
        sets = bytes_ // (64 * ways)
        if sets < 2 or (sets & (sets - 1)) != 0:
            raise ValueError("private L1I set count must be power of two >= 2")
        self.bytes = bytes_
        self.ways = ways
        self.sets = sets
        self.mshr_n = mshrs
        self.reply_depth = reply_depth
        self.sets_lru: list[list[int]] = [[] for _ in range(sets)]
        self.data: dict[int, bytes] = {}
        self.mshrs: list[dict] = []
        self.pending_issue: list[dict] = []
        self.reply_q: list[tuple[int, bytes]] = []
        self.l0_pending: dict | None = None
        self.l0_replay: dict | None = None
        self.next_adapter_tag = 0
        # Counters.
        self.reqs = self.hits = self.misses = self.merges = 0
        self.mshr_full = 0
        self.reply_stall = 0
        self.line_fills = self.evictions = self.fill_poisoned = 0
        self.line_invalidations = self.global_invalidations = 0
        self.invalidated_lines = 0
        self.adapter_reqs = self.adapter_replays = self.adapter_stalls = 0

    @staticmethod
    def _line(addr: int) -> int:
        return addr & ~63

    def _set(self, line: int) -> int:
        return (line >> 6) & (self.sets - 1)

    def _touch(self, line: int) -> None:
        lru = self.sets_lru[self._set(line)]
        if line in lru:
            lru.remove(line)
        lru.append(line)

    def _install(self, line: int, payload: bytes) -> None:
        lru = self.sets_lru[self._set(line)]
        if line in lru:
            lru.remove(line)
        while len(lru) >= self.ways:
            victim = lru.pop(0)
            self.data.pop(victim, None)
            self.evictions += 1
        lru.append(line)
        self.data[line] = bytes(payload)
        self.line_fills += 1

    def access(self, addr: int, tag: int) -> bool:
        """Accept one line fetch. Returns False on bounded backpressure."""
        line = self._line(addr)
        if len(self.reply_q) >= self.reply_depth:
            self.reply_stall += 1
            return False
        lru = self.sets_lru[self._set(line)]
        if line in lru:
            self._touch(line)
            self.reqs += 1
            self.hits += 1
            self.reply_q.append((tag, self.data[line]))
            return True
        for m in self.mshrs:
            if m["line"] == line and not m["poison"] and \
                    len(m["waiters"]) < 16:
                self.reqs += 1
                self.merges += 1
                m["waiters"].append(tag)
                return True
        if len(self.mshrs) >= self.mshr_n:
            self.mshr_full += 1
            return False
        self.reqs += 1
        self.misses += 1
        m = {"line": line, "poison": False, "waiters": [tag]}
        self.mshrs.append(m)
        self.pending_issue.append(m)
        return True

    def next_l0_request(self) -> tuple[str, dict, int] | None:
        if self.l0_pending is not None:
            return None
        if self.l0_replay is not None:
            p = self.l0_replay
            return "replay", p["mshr"], p["addr"]
        if self.pending_issue:
            m = self.pending_issue[0]
            return "new", m, m["line"]
        return None

    def alloc_tag(self) -> int:
        t = self.next_adapter_tag
        self.next_adapter_tag = (self.next_adapter_tag + 1) & 0xFF
        return t

    def mark_l0_accepted(self, kind: str, m: dict, addr: int,
                         tag: int) -> None:
        if kind == "replay":
            self.l0_replay = None
            self.adapter_replays += 1
        else:
            self.pending_issue.pop(0)
            self.adapter_reqs += 1
        self.l0_pending = {"mshr": m, "addr": addr, "tag": tag}

    def complete_fill(self, mshr: dict, payload: bytes) -> None:
        self.l0_pending = None
        for i, item in enumerate(self.mshrs):
            if item is mshr:
                del self.mshrs[i]
                break
        for tag in mshr["waiters"]:
            self.reply_q.append((tag, bytes(payload)))
        if mshr["poison"]:
            self.fill_poisoned += 1
            return
        self._install(mshr["line"], payload)

    def pop_reply(self) -> tuple[int, bytes] | None:
        if not self.reply_q:
            return None
        return self.reply_q.pop(0)

    def invalidate_line(self, addr: int) -> None:
        line = self._line(addr)
        lru = self.sets_lru[self._set(line)]
        if line in lru:
            lru.remove(line)
            self.data.pop(line, None)
            self.invalidated_lines += 1
        for m in self.mshrs:
            if m["line"] == line and not m["poison"]:
                m["poison"] = True
                self.invalidated_lines += 1
        self.line_invalidations += 1

    def invalidate_global(self) -> None:
        self.global_invalidations += 1
        self.invalidated_lines += sum(len(v) for v in self.sets_lru)
        for lru in self.sets_lru:
            lru.clear()
        self.data.clear()
        for m in self.mshrs:
            if not m["poison"]:
                m["poison"] = True
                self.invalidated_lines += 1

    def drop_l0_response(self) -> None:
        if self.l0_pending is not None:
            self.l0_replay = {
                "mshr": self.l0_pending["mshr"],
                "addr": self.l0_pending["addr"],
            }
            self.l0_pending = None
        elif self.l0_replay is not None:
            # Keep the replay pending across the invalidate cycle.
            pass


class HierarchicalL0IModel:
    """Independent model of the G6.6q.4c two-level fetch hierarchy.

    ``num_cu`` coherent private L1Is sit behind one ``SharedL0InstructionCache``
    service. The model exposes the exact fill/eviction/backpressure,
    cross-CU tag/merge, line invalidation, host/device snoop, global, L0-only
    and L1I-only invalidation semantics used by the RTL differential.
    """

    def __init__(self, *, num_cu: int = 2, l0_bytes: int = 2048,
                 l0_ways: int = 2, l0_mshrs: int = 2,
                 l1i_bytes: int = 32 * 1024, l1i_ways: int = 2,
                 l1i_mshrs: int = 4) -> None:
        validate_hierarchy_config(shared_l0i=True, shared_l0i_hier=True,
                                  l1i_bytes=l1i_bytes, l1i_ways=l1i_ways,
                                  l1i_mshrs=l1i_mshrs)
        if not (1 <= num_cu <= 16):
            raise ValueError("hierarchy supports 1..16 CU requesters")
        self.num_cu = num_cu
        self.l0 = L0InstructionCacheModel(
            bytes_=l0_bytes, ways=l0_ways, mshrs=l0_mshrs, ports=num_cu)
        self.cus = [PrivateL1IModel(bytes_=l1i_bytes, ways=l1i_ways,
                                    mshrs=l1i_mshrs)
                    for _ in range(num_cu)]
        self.payloads: dict[int, bytes] = {}
        self.down_capture: tuple[int, bytes] | None = None
        self.rr = 0

    def memory_line(self, line: int) -> bytes:
        if line in self.payloads:
            return self.payloads[line]
        return make_payload(((line >> 6) & 0xFF) + 1)

    def set_memory_line(self, addr: int, payload: bytes) -> None:
        line = addr & ~63
        assert len(payload) == 64
        self.payloads[line] = bytes(payload)

    def request(self, cu: int, addr: int, tag: int) -> bool:
        return self.cus[cu].access(addr, tag)

    def express_request(self, cu: int, addr: int, tag: int) -> bool:
        """Request that bypasses private L1I hits (rejected if in flight)."""
        c = self.cus[cu]
        if c.l0_pending is not None or c.pending_issue or c.l0_replay:
            return False
        return c.access(addr, tag)

    def pump_l0_requests(self) -> None:
        for off in range(self.num_cu):
            idx = (self.rr + off) % self.num_cu
            cu = self.cus[idx]
            req = cu.next_l0_request()
            if req is None:
                continue
            kind, m, addr = req
            tag = cu.alloc_tag()
            if self.l0.request(idx, addr, tag):
                cu.mark_l0_accepted(kind, m, addr, tag)
            else:
                cu.adapter_stalls += 1
        self.rr = (self.rr + 1) % self.num_cu

    def start_down(self) -> None:
        if self.down_capture is not None:
            return
        line = self.l0.issue_down()
        if line is not None:
            self.down_capture = (line, self.memory_line(line))

    def finish_down(self) -> None:
        if self.down_capture is None:
            return
        line, payload = self.down_capture
        self.down_capture = None
        deliver = self.l0.complete_down(line, payload)
        self.l0.push_fill_responses(deliver, payload)

    def deliver_l0_responses(self) -> None:
        for idx, cu in enumerate(self.cus):
            if cu.l0_pending is None:
                continue
            got = self.l0.pop_response(idx)
            if got is None:
                continue
            tag, payload = got
            pending = cu.l0_pending
            if tag != pending["tag"]:
                raise AssertionError(
                    f"L0 response tag {tag:#x} != {pending['tag']:#x}")
            cu.complete_fill(pending["mshr"], payload)

    def step(self) -> None:
        self.pump_l0_requests()
        self.start_down()
        self.finish_down()
        self.deliver_l0_responses()

    def idle(self) -> bool:
        if self.down_capture is not None or self.l0.down_busy:
            return False
        if self.l0.mshrs or any(self.l0.resp_fifo[p]
                                for p in range(self.num_cu)):
            return False
        for cu in self.cus:
            if (cu.pending_issue or cu.l0_pending or cu.l0_replay or
                    cu.mshrs):
                return False
        return True

    def drain(self, limit: int = 64) -> None:
        for _ in range(limit):
            if self.idle():
                return
            self.step()
        if not self.idle():
            raise AssertionError("hierarchical L0I model did not drain")

    def line_invalidate(self, addr: int, kind: int = 1) -> None:
        self.l0.invalidate_line(addr, kind=kind)
        for cu in self.cus:
            cu.invalidate_line(addr)

    def invalidate_l0_only(self) -> None:
        self.l0.invalidate_local()
        for cu in self.cus:
            cu.drop_l0_response()

    def invalidate_l1_only(self) -> None:
        for cu in self.cus:
            cu.invalidate_global()

    def invalidate_global(self) -> None:
        self.l0.invalidate_all()
        for cu in self.cus:
            cu.invalidate_global()
            cu.drop_l0_response()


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
        # An in-flight downstream lookup is still drained/discarded without
        # install or leak, matching the global invalidate contract.
        self.assertTrue(m.down_busy)
        self.assertIsNone(m.issue_down())
        self.assertEqual(m.complete_down(a, make_payload(8)), [])
        self.assertEqual(m.fill_poisoned, 1)
        self.assertFalse(m.down_busy)
        self.assertTrue(m.request(0, a, 3))
        self.assertEqual(m.issue_down(), a)
        self.assertEqual(m.complete_down(a, make_payload(9)), [(0, 3)])
        m.push_fill_responses([(0, 3)], make_payload(9))
        self.assertEqual(m.pop_response(0), (3, make_payload(9)))
        # In-flight local invalidation keeps the downstream lookup draining
        # and discards its response without install or leak.
        m.invalidate_local()
        self.assertTrue(m.request(0, a, 4))
        self.assertEqual(m.issue_down(), a)
        m.invalidate_local()
        self.assertTrue(m.down_busy)
        self.assertEqual(m.complete_down(a, make_payload(10)), [])
        self.assertEqual(m.fill_poisoned, 2)
        self.assertFalse(m.down_busy)
        self.assertTrue(m.request(0, a, 5))
        self.assertEqual(m.issue_down(), a)
        self.assertEqual(m.complete_down(a, make_payload(11)), [(0, 5)])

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
        self.assertIn("AURORA_SHARED_L0I_HIER", sim)
        self.assertIn("simSharedL0iHier", sim)
        self.assertIn("sharedL0iHier", (root / "hw/src/main/scala/aurora/Config.scala").read_text())
        self.assertIn("SharedL0InstructionCache", top)
        self.assertIn("SharedL0ILineBridge", top)
        self.assertIn("sharedL0iCtlLocal", top)
        self.assertIn("sharedL0iCtlGlobal", top)
        self.assertIn("sharedL0iCtlL1", top)
        self.assertIn("sharedL0iHierGlobalInv", top)
        self.assertIn("sharedL0iInvalidateDrop", top)
        self.assertIn("sharedL0iHostLineInv", top)
        self.assertIn("sharedL0iWriteSnoop", top)
        self.assertIn("L0I_SHARED_BASE = 0x2840", host)
        self.assertIn("L0I_SHARED_END = 0x28a0", host)
        self.assertIn("AURORA_SHARED_L0I", build)
        self.assertIn("AURORA_SHARED_L0I_HIER", build)
        self.assertIn("obj_dir_shared_l0i", build)
        self.assertIn("obj_dir_shared_l0i_hier", build)
        self.assertIn("AURORA_SHARED_L0I is a separate opt-in build profile",
                      build)
        self.assertIn("sharedL0iReq", cu)
        self.assertIn("L1ISharedL0IAdapter", cache)
        self.assertIn("L1ISharedL0IAdapter", cu)
        self.assertIn("lineInvalidate", (root / "hw/src/main/scala/aurora/Memory.scala").read_text())
        self.assertIn("class SharedL0InstructionCache", cache)
        self.assertIn("l0i_tb", (root / "tests/l0i/run.sh").read_text())
        self.assertIn("texture_l0i_hier_rtl",
                      (root / "sw/vulkan/CMakeLists.txt").read_text())


class TestHierarchicalL0IModel(unittest.TestCase):
    def pop_tags(self, cu: PrivateL1IModel,
                 tags: set[int]) -> dict[int, bytes]:
        got: dict[int, bytes] = {}
        while cu.reply_q and len(got) < len(tags):
            tag, payload = cu.pop_reply()
            got[tag] = payload
        self.assertEqual(set(got), tags)
        return got

    def test_hierarchy_config_validation(self) -> None:
        validate_hierarchy_config(shared_l0i=True, shared_l0i_hier=True)
        validate_hierarchy_config(shared_l0i=True, shared_l0i_hier=False)
        with self.assertRaises(ValueError):
            validate_hierarchy_config(shared_l0i=False,
                                      shared_l0i_hier=True)
        for bad in (
            dict(shared_l0i=True, shared_l0i_hier=True, use_mmu=True),
            dict(shared_l0i=True, shared_l0i_hier=True, shared_l1t=True),
            dict(shared_l0i=True, shared_l0i_hier=True, l2_pipe=True),
            dict(shared_l0i=True, shared_l0i_hier=True, l1i_ways=1),
            dict(shared_l0i=True, shared_l0i_hier=True, l1i_ways=4),
            dict(shared_l0i=True, shared_l0i_hier=True, l1i_mshrs=1),
            dict(shared_l0i=True, shared_l0i_hier=True, l1i_bytes=128),
            dict(shared_l0i=True, shared_l0i_hier=True, l1i_bytes=192),
        ):
            with self.assertRaises(ValueError):
                validate_hierarchy_config(**bad)

    def test_private_hit_cross_cu_l0_hit_and_tags(self) -> None:
        m = HierarchicalL0IModel(num_cu=2)
        line = 0x4000
        payload = make_payload(21)
        m.set_memory_line(line, payload)
        self.assertTrue(m.request(0, line, 0x11))
        m.drain()
        self.assertEqual(m.cus[0].pop_reply(), (0x11, payload))
        self.assertEqual((m.l0.reqs, m.l0.misses, m.l0.down_reqs), (1, 1, 1))
        self.assertEqual((m.cus[0].misses, m.cus[0].line_fills), (1, 1))
        # A private L1I hit must not reach or disturb shared L0I.
        self.assertTrue(m.request(0, line, 0x12))
        self.assertEqual(m.cus[0].pop_reply(), (0x12, payload))
        self.assertEqual(m.cus[0].hits, 1)
        self.assertEqual(m.l0.reqs, 1)
        # A second CU misses its private L1I but hits the shared L0 line.
        self.assertTrue(m.request(1, line, 0x21))
        m.drain()
        self.assertEqual(m.cus[1].pop_reply(), (0x21, payload))
        self.assertEqual((m.l0.reqs, m.l0.hits, m.l0.misses,
                          m.l0.down_reqs), (2, 1, 1, 1))
        self.assertEqual((m.cus[1].misses, m.cus[1].line_fills), (1, 1))

    def test_cross_cu_same_line_merges_one_downstream(self) -> None:
        m = HierarchicalL0IModel(num_cu=2)
        line = 0x8000
        payload = make_payload(22)
        m.set_memory_line(line, payload)
        self.assertTrue(m.request(0, line, 0x31))
        self.assertTrue(m.request(1, line, 0x32))
        m.pump_l0_requests()
        self.assertEqual(m.l0.merges, 1)
        self.assertEqual(m.l0.misses, 1)
        m.start_down()
        m.finish_down()
        m.deliver_l0_responses()
        self.assertEqual(self.pop_tags(m.cus[0], {0x31})[0x31], payload)
        self.assertEqual(self.pop_tags(m.cus[1], {0x32})[0x32], payload)
        self.assertEqual(m.l0.down_reqs, 1)
        self.assertEqual(m.l0.down_bytes, 64)
        self.assertEqual(m.cus[0].line_fills, 1)
        self.assertEqual(m.cus[1].line_fills, 1)

    def test_private_l1i_exact_lru_and_backpressure(self) -> None:
        m = HierarchicalL0IModel(num_cu=1, l1i_bytes=256, l1i_mshrs=2)
        t0, t1, t2 = 0x2000, 0x2080, 0x2100
        for i, a in enumerate((t0, t1, t2)):
            m.set_memory_line(a, make_payload(30 + i))

        def fill(addr: int, tag: int) -> bytes:
            self.assertTrue(m.request(0, addr, tag))
            m.drain()
            return m.cus[0].pop_reply()[1]

        fill(t0, 1)
        fill(t1, 2)
        # Touch t0 so t1 is LRU, then fill t2 and evict t1.
        self.assertTrue(m.request(0, t0, 3))
        self.assertEqual(m.cus[0].pop_reply(), (3, make_payload(30)))
        fill(t2, 4)
        self.assertEqual(m.cus[0].evictions, 1)
        self.assertTrue(m.request(0, t0, 5))
        self.assertEqual(m.cus[0].pop_reply(), (5, make_payload(30)))
        self.assertEqual(m.cus[0].hits, 2)
        self.assertTrue(m.request(0, t1, 6))
        m.drain()
        self.assertEqual(m.cus[0].pop_reply(), (6, make_payload(31)))
        self.assertGreaterEqual(m.cus[0].misses, 4)

        # MSHR-full backpressure rejects (does not drop) a third distinct line.
        b = HierarchicalL0IModel(num_cu=1, l1i_mshrs=2)
        lines = [0xA000, 0xA400, 0xA800]
        for i, a in enumerate(lines):
            b.set_memory_line(a, make_payload(40 + i))
        self.assertTrue(b.request(0, lines[0], 0x41))
        self.assertTrue(b.request(0, lines[1], 0x42))
        self.assertFalse(b.request(0, lines[2], 0x43))
        self.assertEqual(b.cus[0].mshr_full, 1)
        b.drain()
        self.assertEqual(set(self.pop_tags(b.cus[0], {0x41, 0x42})),
                         {0x41, 0x42})
        self.assertTrue(b.request(0, lines[2], 0x43))
        b.drain()
        self.assertEqual(b.cus[0].pop_reply(), (0x43, make_payload(42)))

        # Reply-queue backpressure accepts exactly the bounded depth.
        c = HierarchicalL0IModel(num_cu=1, l1i_bytes=1024)
        a = 0xC000
        c.set_memory_line(a, make_payload(50))
        self.assertTrue(c.request(0, a, 0x50))
        c.drain()
        c.cus[0].pop_reply()
        for i in range(8):
            self.assertTrue(c.request(0, a, 0x60 + i))
        self.assertFalse(c.request(0, a, 0x7F))
        self.assertEqual(c.cus[0].reply_stall, 1)
        self.assertEqual(c.cus[0].pop_reply()[0], 0x60)
        self.assertTrue(c.request(0, a, 0x7F))
        self.assertEqual(len(c.cus[0].reply_q), 8)

    def test_line_invalidation_and_in_flight_fill_poisoning(self) -> None:
        m = HierarchicalL0IModel(num_cu=2)
        line = 0x6000
        old, new = make_payload(5), make_payload(6)
        m.set_memory_line(line, old)
        self.assertTrue(m.request(0, line, 0x41))
        m.drain()
        self.assertEqual(m.cus[0].pop_reply(), (0x41, old))
        m.set_memory_line(line, new)
        m.line_invalidate(line, kind=1)
        self.assertEqual((m.l0.host_invalidations,
                          m.l0.line_invalidations), (1, 1))
        self.assertEqual(m.cus[0].line_invalidations, 1)
        self.assertEqual(m.cus[0].invalidated_lines, 1)
        # The coherent line event is broadcast to every private L1I, but only
        # the cache holding the line drops it.
        self.assertEqual(m.cus[1].line_invalidations, 1)
        self.assertEqual(m.cus[1].invalidated_lines, 0)
        self.assertTrue(m.request(0, line, 0x42))
        m.drain()
        self.assertEqual(m.cus[0].pop_reply(), (0x42, new))
        self.assertEqual((m.l0.misses, m.l0.down_reqs), (2, 2))

        # Device-snoop invalidation of an in-flight fill poisons both levels:
        # the accepted request still completes with its old line, neither
        # cache installs it, and the next request fetches the new line.
        p = 0x6400
        p_old, p_new = make_payload(7), make_payload(8)
        m.set_memory_line(p, p_old)
        self.assertTrue(m.request(0, p, 0x51))
        m.pump_l0_requests()
        m.start_down()
        m.set_memory_line(p, p_new)
        m.line_invalidate(p, kind=2)
        self.assertEqual((m.l0.write_invalidations,
                          m.l0.line_invalidations), (1, 2))
        self.assertEqual(m.cus[0].fill_poisoned, 0)
        m.finish_down()
        m.deliver_l0_responses()
        self.assertEqual(m.l0.fill_poisoned, 1)
        self.assertEqual(m.cus[0].fill_poisoned, 1)
        self.assertEqual(m.cus[0].pop_reply(), (0x51, p_old))
        self.assertNotIn(p, m.cus[0].data)
        self.assertNotIn(p, m.l0.data)
        self.assertTrue(m.request(0, p, 0x52))
        m.drain()
        self.assertEqual(m.cus[0].pop_reply(), (0x52, p_new))

    def test_l0_only_l1_only_and_global_invalidation(self) -> None:
        m = HierarchicalL0IModel(num_cu=2)
        a = 0x7000
        payload = make_payload(9)
        m.set_memory_line(a, payload)
        # Warm both private L1Is and shared L0.
        self.assertTrue(m.request(0, a, 0x61))
        m.drain()
        self.assertEqual(m.cus[0].pop_reply(), (0x61, payload))
        self.assertTrue(m.request(1, a, 0x62))
        m.drain()
        self.assertEqual(m.cus[1].pop_reply(), (0x62, payload))
        self.assertEqual((m.l0.reqs, m.l0.hits, m.l0.misses), (2, 1, 1))

        # L1I-only invalidate drops private lines but preserves shared L0.
        m.invalidate_l1_only()
        self.assertEqual(m.cus[0].global_invalidations, 1)
        self.assertEqual(m.cus[1].global_invalidations, 1)
        self.assertEqual(m.l0.invalidations, 0)
        self.assertTrue(m.request(0, a, 0x63))
        m.drain()
        self.assertEqual(m.cus[0].pop_reply(), (0x63, payload))
        self.assertEqual((m.l0.reqs, m.l0.hits, m.l0.misses,
                          m.l0.down_reqs), (3, 2, 1, 1))

        # L0-only invalidate drops shared L0 but preserves private L1I hits.
        m.invalidate_l0_only()
        self.assertEqual(m.l0.invalidations, 1)
        self.assertEqual(m.cus[0].global_invalidations, 1)
        reqs_before = m.l0.reqs
        self.assertTrue(m.request(0, a, 0x64))
        self.assertEqual(m.cus[0].pop_reply(), (0x64, payload))
        self.assertEqual(m.l0.reqs, reqs_before)
        self.assertEqual(m.cus[0].hits, 1)

        # Drop private L1I as well, then global invalidate drops both levels.
        m.invalidate_l1_only()
        self.assertTrue(m.request(0, a, 0x65))
        m.drain()
        self.assertEqual(m.cus[0].pop_reply(), (0x65, payload))
        self.assertEqual((m.l0.reqs, m.l0.hits, m.l0.misses), (4, 2, 2))
        m.invalidate_global()
        self.assertEqual(m.l0.invalidations, 2)
        self.assertEqual(m.cus[0].global_invalidations, 3)
        self.assertEqual(m.cus[1].global_invalidations, 3)
        hits_before, down_before = m.l0.hits, m.l0.down_reqs
        self.assertTrue(m.request(0, a, 0x66))
        m.drain()
        self.assertEqual(m.cus[0].pop_reply(), (0x66, payload))
        self.assertEqual(m.l0.misses, 3)
        self.assertEqual(m.l0.hits, hits_before)
        self.assertEqual(m.l0.down_reqs, down_before + 1)
        # Another CU refills its private L1I from the freshly installed L0 line.
        self.assertTrue(m.request(1, a, 0x67))
        m.drain()
        self.assertEqual(m.cus[1].pop_reply(), (0x67, payload))
        self.assertEqual(m.l0.hits, hits_before + 1)
        self.assertEqual(m.l0.down_reqs, down_before + 1)

    def test_adapter_replay_on_l0_invalidation(self) -> None:
        m = HierarchicalL0IModel(num_cu=1)
        line = 0x9000
        old, new = make_payload(11), make_payload(12)
        m.set_memory_line(line, old)
        self.assertTrue(m.request(0, line, 0x71))
        m.pump_l0_requests()
        m.start_down()
        self.assertIsNotNone(m.cus[0].l0_pending)
        m.set_memory_line(line, new)
        m.invalidate_l0_only()
        self.assertIsNotNone(m.cus[0].l0_replay)
        self.assertIsNone(m.cus[0].l0_pending)
        m.finish_down()
        self.assertEqual(m.l0.fill_poisoned, 1)
        m.deliver_l0_responses()
        self.assertEqual(m.cus[0].reply_q, [])
        m.drain()
        self.assertEqual(m.cus[0].adapter_replays, 1)
        self.assertEqual(m.cus[0].fill_poisoned, 0)
        self.assertEqual(m.cus[0].pop_reply(), (0x71, new))
        self.assertEqual(m.l0.down_reqs, 2)
        self.assertIn(line, m.cus[0].data)

        # Global invalidation also replays the dropped fill, but the private
        # L1I fill is poisoned too: the accepted request completes without
        # installing stale/new data and the next access refills both levels.
        g = HierarchicalL0IModel(num_cu=1)
        p = 0x9400
        p_old, p_new = make_payload(13), make_payload(14)
        g.set_memory_line(p, p_old)
        self.assertTrue(g.request(0, p, 0x72))
        g.pump_l0_requests()
        g.start_down()
        g.set_memory_line(p, p_new)
        g.invalidate_global()
        self.assertEqual(g.cus[0].global_invalidations, 1)
        self.assertIsNotNone(g.cus[0].l0_replay)
        g.finish_down()
        self.assertEqual(g.l0.fill_poisoned, 1)
        g.drain()
        self.assertEqual(g.cus[0].adapter_replays, 1)
        self.assertEqual(g.cus[0].fill_poisoned, 1)
        self.assertEqual(g.cus[0].pop_reply()[0], 0x72)
        self.assertNotIn(p, g.cus[0].data)
        self.assertIn(p, g.l0.data)
        self.assertEqual(g.l0.data[p], bytearray(p_new))
        self.assertTrue(g.request(0, p, 0x73))
        g.drain()
        self.assertEqual(g.cus[0].pop_reply(), (0x73, p_new))

    def test_hierarchy_seeded_random_invariants(self) -> None:
        for seed in range(4):
            rng = random.Random(seed + 100)
            m = HierarchicalL0IModel(num_cu=2, l0_bytes=512,
                                     l1i_bytes=512, l0_mshrs=2,
                                     l1i_mshrs=2)
            lines = [0x10000 + i * 0x80 for i in range(10)]
            for i, ln in enumerate(lines):
                m.set_memory_line(ln, make_payload(70 + i))
            next_tag = [0, 0]
            seen_tags: list[set[int]] = [set(), set()]
            got_tags: list[set[int]] = [set(), set()]
            for step in range(350):
                cu = rng.randrange(2)
                if rng.random() < 0.65:
                    addr = rng.choice(lines)
                    tag = next_tag[cu]
                    if m.request(cu, addr, tag):
                        seen_tags[cu].add(tag)
                        next_tag[cu] += 1
                if rng.random() < 0.25:
                    m.line_invalidate(rng.choice(lines),
                                      kind=rng.choice((1, 2)))
                r = rng.random()
                if r < 0.008:
                    m.invalidate_l0_only()
                elif r < 0.016:
                    m.invalidate_l1_only()
                elif r < 0.024:
                    m.invalidate_global()
                m.step()
                for idx in range(2):
                    while m.cus[idx].reply_q and rng.random() < 0.8:
                        tag, payload = m.cus[idx].pop_reply()
                        self.assertEqual(len(payload), 64)
                        self.assertIn(tag, seen_tags[idx])
                        self.assertNotIn(tag, got_tags[idx])
                        got_tags[idx].add(tag)
            m.drain()
            for idx in range(2):
                while m.cus[idx].reply_q:
                    tag, payload = m.cus[idx].pop_reply()
                    self.assertEqual(len(payload), 64)
                    self.assertIn(tag, seen_tags[idx])
                    self.assertNotIn(tag, got_tags[idx])
                    got_tags[idx].add(tag)
                self.assertEqual(got_tags[idx], seen_tags[idx])
                c = m.cus[idx]
                self.assertEqual(c.reqs, c.hits + c.misses + c.merges)
                self.assertLessEqual(len(c.mshrs), c.mshr_n)
                self.assertLessEqual(len(c.reply_q), c.reply_depth)
            self.assertEqual(m.l0.reqs,
                             m.l0.hits + m.l0.misses + m.l0.merges)
            self.assertLessEqual(len(m.l0.mshrs), m.l0.mshr_n)
            self.assertLessEqual(m.l0.down_reqs, m.l0.misses)


if __name__ == "__main__":
    unittest.main()
