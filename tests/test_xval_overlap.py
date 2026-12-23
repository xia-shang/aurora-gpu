# SPDX-License-Identifier: Apache-2.0
"""Batch 14 X2: graphics/compute overlap, preemption and stress model tests."""

from __future__ import annotations

import random
import unittest

from tests.xval.overlap_model import (
    ConcurrencyModel,
    DMA_FAULT_BAD_DESC,
    FILL_COLOR,
    FAULT_OVERLAP,
    Job,
    VIEW,
    triangle_pixels,
    vecadd_words,
)


def make_graphics(ctx=1, fence=0x101):
    pix = triangle_pixels()
    return Job("graphics", "draw", ctx, fence, pixels=pix,
               writes_pixels=set(pix))


def make_compute(name="vec", ctx=3, fence=0x201, preemptible=False,
                 words=None, workgroups=4):
    words = words or vecadd_words(list(range(32)),
                                  [100 + 2 * i for i in range(32)])
    return Job("compute", name, ctx, fence, words=words,
               writes_words=set(words), workgroups=workgroups,
               preemptible=preemptible)


class OverlapModelTests(unittest.TestCase):
    def test_triangle_golden_mask(self):
        pix = triangle_pixels()
        self.assertEqual(len(pix), 72)
        self.assertNotIn(0, pix)
        self.assertEqual(pix[VIEW // 2 + (VIEW // 2) * VIEW], FILL_COLOR)
        self.assertTrue(all(v == FILL_COLOR for v in pix.values()))

    def test_overlap_preemption_fence_order_and_exact_outputs(self):
        g = make_graphics()
        c = make_compute(preemptible=True)
        d = Job("dma", "copy", 5, 0x301,
                words={0x400 + i: 0xA0 + i for i in range(16)},
                writes_words=set(range(0x400, 0x410)))
        m = ConcurrencyModel()
        r = m.run([(1, "graphics", g), (3, "compute", c), (5, "dma", d)],
                  overlap=True, preempt_after={"vec": 2})
        self.assertEqual(r["fault"], 0)
        self.assertEqual(r["hazards"], 0)
        self.assertEqual(r["parks"], 1)
        self.assertGreater(r["parked_cycles"], 0)
        self.assertGreater(r["overlap_cycles"], 0)
        self.assertGreaterEqual(r["braid_retired"], 1)
        self.assertEqual(r["preemptions"], 1)
        self.assertEqual(r["resumes"], 1)
        self.assertEqual(r["saved_cursor"], {3: 2})
        self.assertEqual(len(r["resume_log"]), 2)
        self.assertEqual(r["resume_log"][0][1], 2)
        # All three queues retired their independent fences.
        fences = {ctx: fence for ctx, fence, _kind in r["fence_log"]}
        self.assertEqual(fences, {1: 0x101, 3: 0x201, 5: 0x301})
        self.assertEqual(r["pixels"], triangle_pixels())
        self.assertEqual(r["mem"][32], 100)
        self.assertEqual(r["mem"][63], 100 + 3 * 31)
        for i in range(16):
            self.assertEqual(r["mem"][0x400 + i], 0xA0 + i)
        heads = {q["ctx"]: q["head"] for q in r["queues"]}
        self.assertEqual(heads, {1: 0x30, 3: 0x10, 5: 0x10})

    def test_no_overlap_serial_fallback_matches_outputs(self):
        g = make_graphics()
        c = make_compute()
        m = ConcurrencyModel()
        r = m.run([(1, "graphics", g), (3, "compute", c)], overlap=False)
        self.assertEqual(r["parks"], 0)
        self.assertEqual(r["overlap_cycles"], 0)
        self.assertEqual(r["pixels"], triangle_pixels())
        self.assertEqual(r["mem"][32], 100)
        # Serial order follows queue order and preserves both fences.
        self.assertEqual([x[0] for x in r["fence_log"]], [1, 3])

    def test_same_line_or_pixel_hazard_faults_both_queues(self):
        g = make_graphics()
        pix = triangle_pixels()
        # Compute job declaring a write to a pixel line outside its words
        # triggers the graphics/compute hazard.
        bad = Job("compute", "haz", 3, 0x211,
                  words={0x300: 0xDEAD},
                  writes_words={0x300}, writes_pixels=set(pix),
                  workgroups=1)
        m = ConcurrencyModel()
        r = m.run([(1, "graphics", g), (3, "compute", bad)], overlap=True)
        self.assertEqual(r["fault"], FAULT_OVERLAP)
        self.assertEqual(r["hazards"], 1)
        q = {x["ctx"]: x for x in r["queues"]}
        self.assertEqual(q[1]["fault"], FAULT_OVERLAP)
        self.assertEqual(q[3]["fault"], FAULT_OVERLAP)
        self.assertEqual(q[1]["head"], 0)
        self.assertEqual(q[3]["head"], 0)
        self.assertEqual(r["completed_jobs"], [])
        # Recovery clears faults and a clean run produces exact outputs.
        m.clear_faults()
        self.assertEqual(m.fault, 0)
        self.assertTrue(all(q.fault == 0 for q in m.queues))

    def test_dma_fault_isolation_and_recovery(self):
        g = make_graphics()
        good_words = {0x400 + i: i + 1 for i in range(16)}
        bad_dma = Job("dma", "bad_dma", 5, 0x302,
                      words={0x500: 0xBAD},
                      writes_words={0x500},
                      dma_fault=DMA_FAULT_BAD_DESC)
        good_dma = Job("dma", "good_dma", 5, 0x303,
                       words=good_words, writes_words=set(good_words))
        m = ConcurrencyModel()
        r = m.run([(1, "graphics", g), (3, "compute", make_compute()),
                   (5, "dma", bad_dma), (5, "dma", good_dma)],
                  overlap=True)
        # Graphics and compute complete byte/pixel-exact; DMA fault isolated.
        self.assertEqual(r["pixels"], triangle_pixels())
        self.assertEqual(r["mem"][32], 100)
        self.assertNotIn(0x500, r["mem"])
        q = {x["ctx"]: x for x in r["queues"]}
        self.assertEqual(q[5]["dma_fault"], DMA_FAULT_BAD_DESC)
        self.assertEqual(r["dma_fault_log"], [(5, DMA_FAULT_BAD_DESC)])
        self.assertEqual((q[1]["fault"], q[3]["fault"]), (0, 0))
        self.assertEqual((q[1]["head"], q[3]["head"]), (0x30, 0x10))
        # Clear the DMA fault and repair the descriptor; a fresh run completes
        # all good work and writes the exact data.
        m.clear_faults()
        bad_dma.dma_fault = None
        bad_dma.words = {0x500: 0x600D}
        r2 = ConcurrencyModel().run(
            [(1, "graphics", make_graphics()),
             (3, "compute", make_compute()),
             (5, "dma", bad_dma), (5, "dma", good_dma)], overlap=True)
        self.assertEqual(r2["fault"], 0)
        self.assertEqual(r2["mem"][0x500], 0x600D)
        for i in range(16):
            self.assertEqual(r2["mem"][0x400 + i], i + 1)

    def test_seeded_random_stress_exact_against_sequential(self):
        for seed in range(12):
            rng = random.Random(0xC0FFEE + seed)
            jobs = []
            expected_mem = {}
            expected_pix = {}
            for slot in range(4):
                if slot % 2 == 0:
                    g = make_graphics(ctx=10 + slot,
                                      fence=0x100 + slot)
                    jobs.append((10 + slot, "graphics", g))
                    expected_pix.update(g.pixels)
                else:
                    a = [rng.randrange(1000) for _ in range(32)]
                    b = [rng.randrange(1000) for _ in range(32)]
                    base = 0x200 + slot * 0x40
                    words = {base + i: (a[i] + b[i]) & 0xFFFFFFFF
                             for i in range(32)}
                    c = Job("compute", f"random_{slot}", 10 + slot,
                            0x200 + slot, words=words,
                            writes_words=set(words), workgroups=4,
                            preemptible=True)
                    jobs.append((10 + slot, "compute", c))
                    expected_mem.update(words)
            m = ConcurrencyModel()
            r = m.run(jobs, overlap=True,
                      preempt_after={f"random_{s}": rng.randrange(1, 4)
                                     for s in (1, 3)})
            self.assertEqual(r["fault"], 0, f"seed {seed}")
            self.assertEqual(r["pixels"], expected_pix, f"seed {seed}")
            for k, v in expected_mem.items():
                self.assertEqual(r["mem"][k], v,
                                 f"seed {seed} word 0x{k:x}")
            self.assertEqual(len(r["completed_jobs"]), 4)


if __name__ == "__main__":
    unittest.main()
