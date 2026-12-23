# SPDX-License-Identifier: Apache-2.0
"""Batch 14 X1: cross-engine coherence/ordering integration model tests.

Run from the repository root:

    PYTHONPATH=sw:tests python3 -m unittest tests.test_xval_order
"""

from __future__ import annotations

import random
import unittest

from tests.xval.order_model import (
    CMD_FENCE,
    DMA_FAULT_OVERLAP,
    DMA_FAULT_RESERVED,
    DMA_TRANSLATION_UNSUPPORTED,
    FAULT_ACK_TIMEOUT,
    FAULT_RETRY_EXHAUSTED,
    MST_ALL,
    MST_CP,
    MST_CU,
    MST_DMA,
    MST_MCU,
    UnsupportedFeature,
    CoherentMemory,
    CrossEngineOrderModel,
)


class OrderModelTests(unittest.TestCase):
    def test_directed_cross_subsystem_matrix(self):
        r = CrossEngineOrderModel().run_directed()
        self.assertTrue(r["mcu1_ok"])
        self.assertEqual(r["mcu1_data"], b"MCU-COH-1234")
        self.assertTrue(r["cp_ok"])
        self.assertEqual(r["cp_pa"], 0x40000)
        cp_bytes = bytes((i * 5 + 1) & 0xFF for i in range(64))
        self.assertEqual(r["cu_before"], cp_bytes)
        self.assertEqual(r["stale_probe"], cp_bytes[:4])
        self.assertEqual(r["cu_after"], b"\x11\x22\x33\x44" + cp_bytes[4:8])
        self.assertTrue(r["flush"]["ok"])
        self.assertEqual(r["flush"]["fence_ack"], 0xA5)
        self.assertEqual(r["flush"]["acks"], 3)
        self.assertEqual(r["flush"]["writebacks"], 1)
        self.assertEqual(r["invalidate_dropped"], 3)
        self.assertTrue(r["dma_ok"])
        self.assertEqual(r["dma_bytes"], 64)
        self.assertEqual(r["translated_reject"],
                         {"ok": False, "code": DMA_TRANSLATION_UNSUPPORTED})
        self.assertEqual(r["overlap_fault"], DMA_FAULT_OVERLAP)
        self.assertTrue(r["cp_after_dma_fault"]["ok"])
        self.assertEqual(r["cp_after_dma_fault"]["pa"], 0x41000)
        # Stale epoch invalidation is suppressed; fresh epoch drops CU line.
        self.assertEqual(r["stale_suppressed"], 0)
        self.assertEqual(r["counters"]["stale_suppressed"], 1)
        self.assertEqual(r["fresh_invalidate"], 1)
        self.assertEqual(r["cu3"], b"\x55\x66\x77\x88")
        # Device-IOMMU fault is contained; bypass read still returns data.
        self.assertEqual(r["device_fault"], 2)
        self.assertEqual(r["device_bypass"], b"MCU-")
        self.assertTrue(r["final_fence"]["ok"])
        self.assertEqual(r["final_fence"]["fence_ack"], 0xCAFE)
        self.assertEqual(r["final_fence"]["acks"], 4)
        self.assertEqual(r["backing_40000"][:4], b"\x55\x66\x77\x88")
        self.assertEqual(r["backing_41000"], b"\xAA\xBB\xCC\xDD\0\0\0\0")
        self.assertEqual(r["backing_50000"],
                         b"\x11\x22\x33\x44" + cp_bytes[4:64])
        self.assertEqual(r["dma_fault"], (0x03 << 24) | DMA_FAULT_OVERLAP)
        self.assertEqual(r["device_fault_reg"], 2)
        c = r["counters"]
        self.assertEqual(c["flushes"], 3)
        self.assertEqual(c["fence_completions"], 2)
        self.assertEqual(c["stale_suppressed"], 1)
        self.assertEqual(c["faults"], 2)
        self.assertGreaterEqual(c["l2_fills"], 4)

    def test_fence_timeout_retry_and_exhaustion(self):
        m = CoherentMemory()
        m.engine_write("CP", 0x1000, b"\x01" * 8)
        r = m.fence("HOST", domain=0, epoch=1, mask=MST_CP | MST_CU,
                    ack_masters={"CP"}, timeout=4, retry_attempts=2)
        self.assertFalse(r["ok"])
        self.assertEqual(r["fault"], FAULT_ACK_TIMEOUT)
        self.assertEqual(m.last_fault["code"], FAULT_ACK_TIMEOUT)
        self.assertEqual(m.counters["timeouts"], 1)
        r2 = m.fence("HOST", domain=0, epoch=1, mask=MST_CP | MST_CU,
                     ack_masters={"CP"}, timeout=4, retry_attempts=0)
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["fault"], FAULT_RETRY_EXHAUSTED)
        self.assertEqual(m.last_fault["code"], FAULT_RETRY_EXHAUSTED)
        self.assertEqual(m.counters["faults"], 2)

    def test_negative_validation_and_unsupported_dma(self):
        m = CrossEngineOrderModel()
        with self.assertRaises(UnsupportedFeature) as ctx:
            m.dma_copy(0x40000, 0x41000, 16, translated=True)
        self.assertEqual(ctx.exception.code, DMA_TRANSLATION_UNSUPPORTED)
        bad = m.dma_copy(0, 0, 0)
        self.assertEqual(bad["fault"], DMA_FAULT_RESERVED)
        self.assertTrue(m.dma_sticky)
        # A second operation after clear_fault works and is not contaminated
        # by the previous DMA fault.
        m.dma_clear_fault()
        ok = m.dma_copy(0x40000, 0x50000, 16)
        self.assertTrue(ok["ok"])
        # Invalid coherence domain/master are loud rejects without traffic.
        with self.assertRaises(ValueError):
            m.mem.invalidate("HOST", 0, domain=0)
        with self.assertRaises(ValueError):
            m.mem.invalidate("HOST", MST_ALL, domain=5)
        self.assertEqual(m.mem.counters["faults"], 3)

    def test_seeded_random_coherent_store_view(self):
        rng = random.Random(0x51A7)
        m = CoherentMemory(size=1 << 18)
        reference = bytearray(1 << 18)
        active: set[int] = set()
        for step in range(256):
            addr = rng.randrange(0, 0x4000, 4)
            size = rng.choice((4, 8, 16))
            master = rng.choice(("CP", "CU", "DMA", "MCU"))
            if rng.random() < 0.55:
                data = bytes(rng.randrange(256) for _ in range(size))
                m.engine_write(master, addr, data)
                reference[addr:addr + size] = data
                active.add(addr)
            elif active and rng.random() < 0.25:
                m.fence("HOST", domain=0, epoch=step + 1, mask=MST_ALL,
                        fence_seq=step)
                m.flush_all_to_backing()
                self.assertEqual(m.mem[:0x4000], reference[:0x4000],
                                 f"backing mismatch at step {step}")
            else:
                got = m.engine_read(master, addr, size)
                self.assertEqual(got, bytes(reference[addr:addr + size]),
                                 f"read mismatch master={master} step={step}")
        m.flush_all_to_backing()
        self.assertEqual(m.mem[:0x4000], reference[:0x4000])


if __name__ == "__main__":
    unittest.main()
