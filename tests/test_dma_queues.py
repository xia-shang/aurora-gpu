"""Host-side model tests for the A5d.3 two-queue asynchronous DMA engine.

Covers independent queue geometry/completion/fence/IRQ/fault state, the fair
round-robin descriptor scheduler, serialized interleaving order proven by
data dependencies, and fault isolation between queues.
"""

from __future__ import annotations

import struct
import unittest

import copy_engine as ce
import dma_async as da
import dma_queues as dq


def put_words(mem: ce.BoundedMemory, addr: int, data: bytes) -> None:
    mem.put_bytes(addr, data)


def configure_queue(q: dq.QueueState, ring: int, ring_size: int,
                    cq: int, cq_size: int, fence: int = 0,
                    irq_mask: int = 0xF) -> None:
    q.ring_base = ring
    q.ring_size = ring_size
    q.cq_base = cq
    q.cq_size = cq_size
    q.fence_seq = fence
    q.irq_mask = irq_mask
    q.enable = True


class TestDmaQueues(unittest.TestCase):
    def setUp(self):
        self.mem = ce.BoundedMemory(1 << 20, 0)

    def test_capability_contract(self):
        self.assertEqual(dq.MULTI_QUEUE_CAP, 0x40024001)
        self.assertEqual((dq.MULTI_QUEUE_CAP & 0xFF), 1)
        self.assertEqual(((dq.MULTI_QUEUE_CAP >> 8) & 0xFF), 64)
        self.assertEqual(((dq.MULTI_QUEUE_CAP >> 16) & 0xFF), 2)
        self.assertEqual(((dq.MULTI_QUEUE_CAP >> 24) & 0xFF), 64)
        self.assertEqual(dq.DMAQ_END - dq.DMAQ_BASE, 24 * 4)
        self.assertEqual(dq.DMA_END - dq.DMA_BASE, 52 * 4)

    def test_round_robin_order_with_data_dependencies(self):
        mem = self.mem
        # Four tiny buffers chained by the two queues' descriptors:
        # q0d0 writes marker A, q1d0 copies A->B, q0d1 copies B->C,
        # q1d1 copies C->D.  Final D proves the interleaved order.
        q0_ring, q1_ring = 0x1000, 0x2000
        cq0, cq1 = 0x3000, 0x3400
        a, b, c, d = 0x4000, 0x4100, 0x4200, 0x4300
        put_words(mem, a, b"A" * 32)
        put_words(mem, b, bytes([0]) * 32)
        put_words(mem, c, bytes([0]) * 32)
        put_words(mem, d, bytes([0]) * 32)
        d0 = da.encode_dma_descriptor(a, a, 32)
        # q0d0 is a self-copy no-op; use a source block then have q1 copy it.
        src = 0x4400
        put_words(mem, src, bytes((i * 11 + 3) & 0xFF for i in range(32)))
        # q0d0: copy src -> b (overwrites A marker)
        q0d0 = da.encode_dma_descriptor(src, b, 32)
        # q1d0: copy b -> c
        q1d0 = da.encode_dma_descriptor(b, c, 32)
        # q0d1: copy c -> a
        q0d1 = da.encode_dma_descriptor(c, a, 32)
        # q1d1: copy a -> d
        q1d1 = da.encode_dma_descriptor(a, d, 0x20)
        put_words(mem, q0_ring, q0d0 + q0d1)
        put_words(mem, q1_ring, q1d0 + q1d1)
        q0, q1 = dq.QueueState(0), dq.QueueState(1)
        configure_queue(q0, q0_ring, 0x100, cq0, 0x100, fence=2)
        configure_queue(q1, q1_ring, 0x100, cq1, 0x100, fence=2)
        self.assertTrue(q0.doorbell(128))
        self.assertTrue(q1.doorbell(128))
        model = dq.DualDmaModel(mem)
        model.queues = [q0, q1]
        trace = model.run()
        self.assertEqual([e["qid"] for e in trace], [0, 1, 0, 1])
        self.assertEqual([e["seq"] for e in trace], [1, 1, 2, 2])
        self.assertEqual([e["desc_addr"] for e in trace],
                         [q0_ring, q1_ring, q0_ring + 64, q1_ring + 64])
        want = bytes((i * 11 + 3) & 0xFF for i in range(32))
        self.assertEqual(mem.get_bytes(d, 32), want)
        self.assertEqual(q0.ring_head, 128)
        self.assertEqual(q1.ring_head, 128)
        self.assertEqual(q0.cq_count, 2)
        self.assertEqual(q1.cq_count, 2)
        self.assertEqual(q0.fence_seq, 2)
        self.assertEqual(q1.fence_seq, 2)
        self.assertEqual(q0.completed_seq, 2)
        self.assertEqual(q1.completed_seq, 2)
        # Independent completion rings, records byte-exact to the model.
        for qid, base in ((0, cq0), (1, cq1)):
            for idx in range(2):
                rec = mem.get_bytes(base + 32 * idx, 32)
                dec = da.decode_completion_record(rec)
                self.assertEqual(dec["magic"], da.COMPLETION_MAGIC)
                self.assertEqual(dec["seq"], idx + 1)
                self.assertEqual(dec["bytes"], 32)
                self.assertEqual(dec["fault"], 0)
                self.assertEqual(dec["desc_addr"],
                                 (q0_ring if qid == 0 else q1_ring) +
                                 64 * idx)
        self.assertEqual((q0.irq_status & 0x7), 0x5)
        self.assertEqual((q1.irq_status & 0x7), 0x5)
        q1.irq_clear(1)
        self.assertEqual((q1.irq_status & 0x7), 0x4)
        self.assertEqual((q0.irq_status & 0x7), 0x5)

    def test_fault_isolation_and_clear_recover(self):
        mem = self.mem
        q0_ring, q1_ring = 0x1000, 0x2000
        cq0, cq1 = 0x3000, 0x3400
        src, dst0, dst1 = 0x4000, 0x4100, 0x4200
        put_words(mem, src, bytes((i * 7) & 0xFF for i in range(0x80)))
        put_words(mem, dst0, bytes([0x11]) * 0x40)
        put_words(mem, dst1, bytes([0x22]) * 0x40)
        # q0 good then q1 bad (reserved word 8), then q0 second good.
        good0 = da.encode_dma_descriptor(src, dst0, 0x20)
        bad1 = bytearray(da.encode_dma_descriptor(src + 3, dst1 + 7, 0x10))
        bad1[8 * 4:8 * 4 + 4] = struct.pack("<I", 1)
        good0b = da.encode_dma_descriptor(src + 0x20, dst0 + 0x20, 0x20)
        put_words(mem, q0_ring, good0 + good0b)
        put_words(mem, q1_ring, bytes(bad1))
        q0, q1 = dq.QueueState(0), dq.QueueState(1)
        configure_queue(q0, q0_ring, 0x100, cq0, 0x100, fence=1)
        configure_queue(q1, q1_ring, 0x100, cq1, 0x100, fence=1)
        self.assertTrue(q0.doorbell(128))
        self.assertTrue(q1.doorbell(64))
        model = dq.DualDmaModel(mem)
        model.queues = [q0, q1]
        trace = model.run()
        # q0d0, q1 bad, q0d1; q1 stops faulted, q0 continues.
        self.assertEqual([(e["qid"], e["fault"]) for e in trace],
                         [(0, False), (1, True), (0, False)])
        self.assertTrue(q1.fault_sticky)
        self.assertEqual(q1.completions, 0)
        self.assertEqual(q1.ring_head, 0)
        self.assertEqual(q1.fault_count, 1)
        self.assertEqual(q1.last_fault & 0xFF, da.FAULT_BAD_DESC)
        self.assertEqual(q1.irq_status & 0x2, 0x2)
        self.assertFalse(q0.fault_sticky)
        self.assertEqual(q0.fault_count, 0)
        self.assertEqual(q0.completions, 2)
        self.assertEqual(q0.ring_head, 128)
        self.assertEqual((q0.irq_status & 0x7), 0x5)
        self.assertEqual(mem.get_bytes(dst0, 0x40),
                         mem.get_bytes(src, 0x20) +
                         mem.get_bytes(src + 0x20, 0x20))
        self.assertEqual(mem.get_bytes(dst1, 0x40), bytes([0x22]) * 0x40)
        # q1 error completion record was still committed with seq 1.
        rbad = da.decode_completion_record(mem.get_bytes(cq1, 32))
        self.assertEqual((rbad["fault"], rbad["fault_code"]),
                         (1, da.FAULT_BAD_DESC))
        self.assertEqual(rbad["seq"], 1)
        # Repair descriptor and clear only q1 fault; q1 recovers.
        mem.put_bytes(q1_ring + 0x20, bytes(4))
        q1.clear_fault()
        trace2 = model.run()
        self.assertEqual([(e["qid"], e["fault"]) for e in trace2],
                         [(1, False)])
        self.assertEqual(q1.completions, 1)
        self.assertEqual(q1.ring_head, 64)
        self.assertEqual(mem.get_bytes(dst1 + 7, 0x10),
                         mem.get_bytes(src + 3, 0x10))
        # q0 state was untouched by q1's fault/clear/recovery.
        self.assertEqual(q0.completions, 2)
        self.assertEqual(q0.fault_count, 0)
        self.assertEqual((q0.irq_status & 0x7), 0x5)
        # q1 completion record sequence advanced past the fault record.
        rgood = da.decode_completion_record(mem.get_bytes(cq1 + 32, 32))
        self.assertEqual((rgood["fault"], rgood["seq"]), (0, 2))
        self.assertEqual(rgood["bytes"], 0x10)

    def test_doorbell_and_control_negative_matrix(self):
        q = dq.QueueState(0)
        configure_queue(q, 0x1000, 0x1000, 0x2000, 0x1000)
        # Valid doorbell.
        self.assertTrue(q.doorbell(128))
        self.assertEqual((q.doorbells, q.rejects), (1, 0))
        self.assertFalse(q.doorbell(0x41))  # misaligned
        self.assertTrue(q.fault_sticky)
        self.assertEqual(q.rejects, 1)
        self.assertEqual(q.last_fault, 0x0005015E)
        q.clear_fault()
        self.assertFalse(q.write_ctl(0x3))  # translation request
        self.assertEqual(q.last_fault, 0x0001015D)
        self.assertEqual(q.fault_count, 2)
        q.clear_fault()
        self.assertFalse(q.write_ctl(0x4))  # reserved CTL bit
        self.assertEqual(q.last_fault & 0xFFFF, 0x015E)
        q.clear_fault()
        # Bad geometry blocks doorbell and latches config fault.
        q.ring_size = 0x30
        self.assertFalse(q.doorbell(0))
        self.assertEqual(q.last_fault, 0x0005015E)
        # CQ size 0 is valid (records disabled).
        q2 = dq.QueueState(1)
        configure_queue(q2, 0x3000, 0x100, 0, 0)
        self.assertTrue(q2.cq_geometry_ok())
        self.assertTrue(q2.doorbell(64))

    def test_fence_and_irq_stay_per_queue(self):
        mem = self.mem
        src, dst0, dst1 = 0x5000, 0x5100, 0x5200
        put_words(mem, src, bytes(range(64)))
        put_words(mem, dst0, bytes(64))
        put_words(mem, dst1, bytes(64))
        put_words(mem, 0x6000,
                  da.encode_dma_descriptor(src, dst0, 16) +
                  da.encode_dma_descriptor(src + 16, dst0 + 16, 16))
        put_words(mem, 0x7000, da.encode_dma_descriptor(src + 32, dst1, 16))
        q0, q1 = dq.QueueState(0), dq.QueueState(1)
        configure_queue(q0, 0x6000, 0x100, 0x8000, 0x100, fence=2)
        configure_queue(q1, 0x7000, 0x100, 0x8400, 0x100, fence=1)
        self.assertTrue(q0.doorbell(128))
        self.assertTrue(q1.doorbell(64))
        model = dq.DualDmaModel(mem)
        model.queues = [q0, q1]
        model.run()
        # q0 two completions reach fence 2; q1 one completion reaches fence 1.
        self.assertEqual((q0.completed_seq, q1.completed_seq), (2, 1))
        self.assertEqual(q0.fence_seq, 2)
        self.assertEqual(q1.fence_seq, 1)
        self.assertEqual(q0.irq_status & 0x7, 0x5)
        self.assertEqual(q1.irq_status & 0x7, 0x5)
        # Wipe q1 clears its fence/IRQ but leaves q0 untouched.
        q1.wipe()
        self.assertEqual(q1.irq_status, 0)
        self.assertEqual(q1.completed_seq, 0)
        self.assertEqual(q1.fence_seq, 0)
        self.assertEqual(q0.completed_seq, 2)
        self.assertEqual(q0.irq_status & 0x7, 0x5)
        self.assertEqual(q0.cq_count, 2)


if __name__ == "__main__":
    unittest.main()
