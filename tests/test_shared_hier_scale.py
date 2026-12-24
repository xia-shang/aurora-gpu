"""G6.9g/rptmux scale-out tests for the shared L0/L1T/L1I hierarchies.

Uses the normative transaction models in ``tests/test_tmu_l0.py`` (L0T over
L1T) and ``tests/test_l0i.py`` (L0I) with 8 and 16 requester ports to pin
multi-requester capacity, per-port response backpressure/FIFO ordering,
cross-port sharing/merges, invalidation and in-flight fill poisoning, and the
combined sharedHier profile's independent texture/instruction coherence.
Complements the Verilator multi-requester benches and full-RTL differentials.
"""

from __future__ import annotations

import random
import unittest

from test_l0i import L0InstructionCacheModel, make_payload
from test_tmu_l0 import L0CacheModel


class TestSharedHierarchyScaleOut(unittest.TestCase):
    def _exercise_cache(self, model_cls, issue_name: str, complete_name: str,
                        ports: int) -> None:
        m = model_cls(ports=ports)
        issue = getattr(m, issue_name)
        complete = getattr(m, complete_name)
        # Same-line merge across all requester ports: one miss, N-1 merges.
        line = 0x4000
        for p in range(ports):
            self.assertTrue(m.request(p, line + 4 * p, tag=0x10 + p))
        self.assertEqual((m.reqs, m.misses, m.merges), (ports, 1, ports - 1))
        self.assertEqual(m.hits, 0)
        issued = issue()
        self.assertIsNotNone(issued)
        delivered = complete(issued, make_payload(1))
        self.assertEqual(len(delivered), ports)
        m.push_fill_responses(delivered, make_payload(1))
        self.assertEqual(m.fills, 1)
        for p in range(ports):
            got = m.pop_response(p)
            self.assertIsNotNone(got)
            self.assertEqual(got[0], 0x10 + p)
            self.assertEqual(got[1], make_payload(1))
        self.assertEqual(m.outstanding, [0] * ports)
        # Cross-port hits on the installed line: no downstream reads.
        for p in range(ports):
            self.assertTrue(m.request(p, line + 4 * p, tag=0x20 + p))
        self.assertEqual(issue(), None)
        self.assertEqual(m.hits, ports)
        for p in range(ports):
            self.assertEqual(m.pop_response(p)[0], 0x20 + p)
        self.assertEqual(sum(m.port_reqs), m.reqs)
        self.assertEqual(sum(m.port_hits), m.hits)
        self.assertEqual(sum(m.port_misses), m.misses)
        self.assertEqual(sum(m.port_merges), m.merges)
        self.assertEqual(m.reqs, m.hits + m.misses + m.merges)

    def test_l0_texture_8_and_16_requester_scale_out(self) -> None:
        for ports in (8, 16):
            with self.subTest(ports=ports):
                self._exercise_cache(L0CacheModel, "issue_l1", "complete_l1",
                                     ports)

    def test_l0_instruction_8_and_16_requester_scale_out(self) -> None:
        for ports in (8, 16):
            with self.subTest(ports=ports):
                self._exercise_cache(L0InstructionCacheModel, "issue_down",
                                     "complete_down", ports)

    def test_requester_backpressure_fifo_order_and_capacity(self) -> None:
        for model_cls, issue_name, complete_name in (
            (L0CacheModel, "issue_l1", "complete_l1"),
            (L0InstructionCacheModel, "issue_down", "complete_down"),
        ):
            m = model_cls(ports=8)
            issue = getattr(m, issue_name)
            complete = getattr(m, complete_name)
            line = 0x8000
            # Prime one resident line, then issue fifo_depth responses to port
            # 0 without consuming them; the next request must backpressure.
            self.assertTrue(m.request(0, line, tag=1))
            complete(issue(), make_payload(3))
            m.push_fill_responses([(0, 1)], make_payload(3))
            m.pop_response(0)
            for tag in range(8):
                self.assertTrue(m.request(0, line, tag=tag))
            self.assertEqual(len(m.resp_fifo[0]), 8)
            self.assertFalse(m.request(0, line, tag=99))
            self.assertGreater(m.resp_stall_cycles, 0)
            self.assertEqual([m.pop_response(0)[0] for _ in range(8)],
                             list(range(8)))
            # Other ports remain independent while port 0 was full.
            self.assertTrue(m.request(7, line, tag=0x77))
            self.assertEqual(m.pop_response(7)[0], 0x77)
            self.assertEqual(m.outstanding[0], 0)

    def test_invalidation_and_fill_poisoning_multi_port(self) -> None:
        for model_cls, issue_name, complete_name in (
            (L0CacheModel, "issue_l1", "complete_l1"),
            (L0InstructionCacheModel, "issue_down", "complete_down"),
        ):
            m = model_cls(ports=8)
            issue = getattr(m, issue_name)
            complete = getattr(m, complete_name)
            line = 0xC000
            for p in range(4):
                self.assertTrue(m.request(p, line + p * 4, tag=p))
            issued = issue()
            self.assertEqual(issued, line)
            # Host coherent write invalidates the line while the fill is in
            # flight: the fill is poisoned, delivered with stale bytes, but
            # never installed; a later lookup must miss and refill.
            m.invalidate_line(line, kind=1)
            self.assertEqual(m.host_invalidations, 1)
            self.assertEqual(m.invalidated_lines, 1)
            stale = complete(issued, make_payload(5))
            self.assertEqual(len(stale), 4)
            self.assertEqual(m.fill_poisoned, 1)
            self.assertEqual(m.fills, 0)
            m.push_fill_responses(stale, make_payload(5))
            for p in range(4):
                self.assertEqual(m.pop_response(p)[1], make_payload(5))
            self.assertTrue(m.request(0, line, tag=9))
            issued2 = issue()
            self.assertEqual(issued2, line)
            fresh = complete(issued2, make_payload(9))
            m.push_fill_responses(fresh, make_payload(9))
            self.assertEqual(m.fills, 1)
            self.assertEqual(m.pop_response(0)[1], make_payload(9))
            # Global invalidate drops resident lines and pending state.
            m.invalidate_all()
            self.assertTrue(m.request(1, line, tag=11))
            self.assertEqual(issue(), line)
            # Local invalidate preserves the in-flight downstream lookup but
            # poisons its installation.
            m.invalidate_local()
            self.assertEqual(len(complete(line, make_payload(12))), 0)
            self.assertGreaterEqual(m.fill_poisoned, 2)

    def test_combined_shared_hier_independent_coherence_and_fetch_order(self) -> None:
        tex = L0CacheModel(ports=8)
        ins = L0InstructionCacheModel(ports=16)
        same = 0xD000
        # Both hierarchies hold the same line address with different payloads.
        self.assertTrue(tex.request(3, same, tag=1))
        self.assertEqual(tex.issue_l1(), same)
        tex.complete_l1(same, make_payload(20))
        tex.push_fill_responses([(3, 1)], make_payload(20))
        self.assertEqual(tex.pop_response(3)[1], make_payload(20))
        self.assertTrue(ins.request(15, same, tag=2))
        self.assertEqual(ins.issue_down(), same)
        ins.complete_down(same, make_payload(30))
        ins.push_fill_responses([(15, 2)], make_payload(30))
        self.assertEqual(ins.pop_response(15)[1], make_payload(30))
        # Invalidating the texture line must not disturb instruction lines.
        tex.invalidate_line(same, kind=2)
        self.assertEqual(tex.write_invalidations, 1)
        self.assertTrue(ins.request(15, same, tag=3))
        self.assertEqual(ins.pop_response(15), (3, make_payload(30)))
        self.assertTrue(tex.request(3, same, tag=4))
        self.assertEqual(tex.issue_l1(), same)
        tex.complete_l1(same, make_payload(21))
        tex.push_fill_responses([(3, 4)], make_payload(21))
        self.assertEqual(tex.pop_response(3)[1], make_payload(21))
        # Instruction fetch ordering across 16 requesters: distinct lines
        # complete one at a time, each response carries its own tag/payload.
        rng = random.Random(0x1616)
        expected = {p: [] for p in range(16)}
        lines = [0x20000 + p * 64 for p in range(16)]
        for p in range(16):
            tag = p + 1
            self.assertTrue(ins.request(p, lines[p], tag=tag))
            self.assertEqual(ins.issue_down(), lines[p])
            pl = make_payload(100 + p)
            ins.complete_down(lines[p], pl)
            ins.push_fill_responses([(p, tag)], pl)
            expected[p].append((tag, pl))
        for p in range(16):
            self.assertEqual(ins.pop_response(p), expected[p][0])
        # Seeded 8-port texture request stream with random backpressure keeps
        # exact per-port sums and no drops.
        tex2 = L0CacheModel(ports=8)
        pending: dict[int, list[int]] = {p: [] for p in range(8)}
        resident: set[int] = set()
        for step in range(600):
            if rng.random() < 0.7:
                p = rng.randrange(8)
                line = 0x40000 + (rng.randrange(4) * 64)
                tag = step & 0xFF
                if tex2.request(p, line, tag=tag):
                    pending[p].append(tag)
            issued = tex2.issue_l1()
            if issued is not None:
                deliv = tex2.complete_l1(issued, make_payload(issued & 0xFF))
                tex2.push_fill_responses(deliv, make_payload(issued & 0xFF))
            for p in range(8):
                if rng.random() < 0.5:
                    got = tex2.pop_response(p)
                    if got is not None:
                        self.assertEqual(got[0], pending[p].pop(0))
            self.assertEqual(tex2.reqs, tex2.hits + tex2.misses + tex2.merges)
            self.assertEqual(sum(tex2.port_reqs), tex2.reqs)
        for p in range(8):
            while tex2.pop_response(p) is not None:
                pending[p].pop(0)
            self.assertEqual(pending[p], [])
        self.assertEqual(sum(tex2.port_merges), tex2.merges)

    def test_negative_geometry_limits(self) -> None:
        for bad in (0, 17):
            with self.assertRaises(ValueError):
                L0CacheModel(ports=bad)
            with self.assertRaises(ValueError):
                L0InstructionCacheModel(ports=bad)

    def test_sixteen_port_wrappers_elaborated_and_models_bounded(self) -> None:
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        gen = (root / "hw/src/main/scala/aurora/TmuGen.scala").read_text()
        for name in ("SharedTextureCache16", "SharedL0TextureCache16",
                     "SharedL0InstructionCache16"):
            self.assertIn(f"class {name}", gen)
            self.assertIn(f"new {name}(", gen)
        # 16 is the exact upper bound accepted by the shared-cache RTL models.
        L0CacheModel(ports=16)
        L0InstructionCacheModel(ports=16)
        with self.assertRaises(ValueError):
            L0CacheModel(ports=17)
        with self.assertRaises(ValueError):
            L0InstructionCacheModel(ports=17)


if __name__ == "__main__":
    unittest.main()
