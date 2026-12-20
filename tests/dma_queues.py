"""Reference model for the A5d.3 two-queue asynchronous COPY/FILL/list DMA.

The legacy ``DMA_*`` window (0x2200..0x22cf) owns queue 0; the compact
``DMAQ_*`` window (0x27e0..0x283f) owns queue 1.  Both queues keep
independent descriptor rings, completion rings, fences, IRQ status/mask,
fault latches and completion/fault counters.  Descriptor execution is
serialized through one physical line master and scheduled fairly per
descriptor (round-robin) between startable queues; a fault latched in one
queue halts only that queue.  Within each ring execution is strict FIFO.

The model reuses the byte-exact descriptor/list executor in
:mod:`dma_async` and mirrors the compact register/status semantics checked by
the full-RTL test.
"""

from __future__ import annotations

import struct

import copy_engine as ce
import dma_async as da

QUEUE_COUNT = 2
MULTI_QUEUE_CAP = 0x40024001

# Legacy queue-0 register window (unchanged).
DMA_BASE = 0x2200
DMA_CAP = 0x2200
DMA_CTL = 0x2204
DMA_CMD = 0x2208
DMA_STATUS = 0x220C
DMA_IRQ_STATUS = 0x2210
DMA_IRQ_MASK = 0x2214
DMA_IRQ_CLEAR = 0x2218
DMA_RING_BASE_LO = 0x221C
DMA_RING_BASE_HI = 0x2220
DMA_RING_SIZE = 0x2224
DMA_RING_TAIL = 0x2228
DMA_RING_HEAD = 0x222C
DMA_DOORBELL = 0x2230
DMA_DOORBELLS = 0x2234
DMA_REJECTS = 0x2238
DMA_FENCE_SEQ_LO = 0x223C
DMA_FENCE_SEQ_HI = 0x2240
DMA_FENCE_ACK_LO = 0x2244
DMA_FENCE_ACK_HI = 0x2248
DMA_CQ_BASE_LO = 0x224C
DMA_CQ_BASE_HI = 0x2250
DMA_CQ_SIZE = 0x2254
DMA_CQ_TAIL = 0x2258
DMA_CQ_COUNT = 0x225C
DMA_END = 0x22D0

# Queue-1 compact window (DMAQ_*).
DMAQ_BASE = 0x27E0
DMAQ_CAP = 0x27E0
DMAQ_CTL = 0x27E4
DMAQ_CMD = 0x27E8
DMAQ_STATUS = 0x27EC
DMAQ_IRQ_STATUS = 0x27F0
DMAQ_IRQ_MASK = 0x27F4
DMAQ_IRQ_CLEAR = 0x27F8
DMAQ_RING_BASE_LO = 0x27FC
DMAQ_RING_BASE_HI = 0x2800
DMAQ_RING_SIZE = 0x2804
DMAQ_RING_TAIL = 0x2808
DMAQ_RING_HEAD = 0x280C
DMAQ_DOORBELL = 0x2810
DMAQ_DOORBELLS = 0x2814
DMAQ_REJECTS = 0x2818
DMAQ_FENCE_SEQ_LO = 0x281C
DMAQ_FENCE_SEQ_HI = 0x2820
DMAQ_FENCE_ACK_LO = 0x2824
DMAQ_FENCE_ACK_HI = 0x2828
DMAQ_CQ_BASE_LO = 0x282C
DMAQ_CQ_BASE_HI = 0x2830
DMAQ_CQ_SIZE = 0x2834
DMAQ_CQ_TAIL = 0x2838
DMAQ_LAST_FAULT = 0x283C
DMAQ_END = 0x2840

MAX_RING_BYTES = 16 * 1024 * 1024
MAX_CQ_BYTES = 16 * 1024 * 1024
ADDR_BITS = 40
ADDR_LIMIT = 1 << ADDR_BITS


def _pow2(v: int) -> bool:
    return v > 0 and (v & (v - 1)) == 0


class QueueState:
    """One DMA queue's host-visible configuration, completion and fault state."""

    def __init__(self, qid: int):
        self.qid = qid
        self.enable = False
        self.irq_mask = 0
        self.irq_status = 0
        self.ring_base = 0
        self.ring_size = 0
        self.ring_head = 0
        self.ring_tail = 0
        self.doorbells = 0
        self.rejects = 0
        self.fence_seq = 0
        self.completed_seq = 0
        self.cq_base = 0
        self.cq_size = 0
        self.cq_tail = 0
        self.cq_count = 0
        self.cq_next_seq = 1
        self.cq_last_record = 0
        self.cq_faults = 0
        self.completions = 0
        self.aborts = 0
        self.fault_count = 0
        self.last_fault = 0
        self.last_fault_addr = 0
        self.last_desc = 0
        self.last_src = 0
        self.last_dst = 0
        self.last_len = 0
        self.last_bytes = 0
        self.last_cycles = 0
        self.last_op = 0
        self.bytes_copied = 0
        self.bytes_filled = 0
        self.line_reads = 0
        self.line_writes = 0
        self.list_cmds = 0
        self.list_entries = 0
        self.fault_sticky = False
        self.aborted_last = False

    # ------------------------------------------------------------ validation
    def ring_geometry_ok(self) -> bool:
        if not (_pow2(self.ring_size) and 64 <= self.ring_size
                <= MAX_RING_BYTES):
            return False
        if self.ring_base >> ADDR_BITS:
            return False
        if self.ring_base & 0x3F:
            return False
        return self.ring_base + self.ring_size <= ADDR_LIMIT

    def cq_geometry_ok(self) -> bool:
        if self.cq_size == 0:
            return True
        if not (_pow2(self.cq_size) and 32 <= self.cq_size
                <= MAX_CQ_BYTES):
            return False
        if self.cq_base >> ADDR_BITS:
            return False
        if self.cq_base & 0x1F:
            return False
        return self.cq_base + self.cq_size <= ADDR_LIMIT

    @property
    def pending(self) -> bool:
        return self.ring_head != self.ring_tail

    @property
    def startable(self) -> bool:
        return (self.enable and not self.fault_sticky and
                not self.aborted_last and self.pending)

    @property
    def irq_line(self) -> bool:
        return bool(self.irq_status & self.irq_mask)

    def status_word(self) -> int:
        last_fault_bit = (self.last_op >> 0) & 1
        return ((1 if self.enable else 0) |
                (0 << 1) |  # busy is dynamic, supplied by model caller
                ((1 if self.fault_sticky else 0) << 2) |
                ((1 if self.irq_line else 0) << 3) |
                ((1 if self.pending else 0) << 4) |
                ((1 if self.cq_size else 0) << 5) |
                (last_fault_bit << 6) |
                ((1 if self.aborted_last else 0) << 7))

    def slot_addr(self) -> int:
        return (self.ring_base + (self.ring_head & (self.ring_size - 1))
                ) & (ADDR_LIMIT - 1)

    def cq_record_addr(self) -> int:
        return (self.cq_base + (self.cq_tail & (self.cq_size - 1))
                ) & (ADDR_LIMIT - 1)

    def config_fault(self, code: int, detail: int, opcode: int = 0) -> None:
        self.fault_sticky = True
        self.fault_count += 1
        self.rejects += 1
        self.last_fault = ((opcode & 0xFF) << 24) | ((detail & 0xFF) << 16) | \
            (1 << 8) | (code & 0xFF)
        self.last_fault_addr = 0
        self.irq_status |= 2

    def write_ctl(self, value: int) -> bool:
        if value >> 2:
            self.config_fault(da.FAULT_BAD_CONFIG, da.CFG_DETAIL_RESERVED_CTL)
            return False
        if value & 2:
            self.config_fault(da.FAULT_UNSUPPORTED,
                              da.CFG_DETAIL_UNSUPPORTED)
            return False
        self.enable = bool(value & 1)
        return True

    def doorbell(self, tail: int) -> bool:
        tail_ok = ((tail & 0x3F) == 0 and tail >= self.ring_tail and
                   tail >= self.ring_head and
                   (tail - self.ring_head) <= self.ring_size)
        if (self.enable and not self.fault_sticky and
                self.ring_geometry_ok() and self.cq_geometry_ok() and
                tail_ok):
            self.ring_tail = tail & 0xFFFFFFFF
            self.doorbells += 1
            return True
        self.config_fault(da.FAULT_BAD_CONFIG, da.CFG_DETAIL_DOORBELL)
        return False

    def clear_fault(self) -> None:
        self.fault_sticky = False
        self.aborted_last = False

    def irq_clear(self, mask: int) -> None:
        self.irq_status &= ~(mask & 0xF)

    def wipe(self) -> None:
        self.ring_head = 0
        self.ring_tail = 0
        self.completed_seq = 0
        self.fence_seq = 0
        self.cq_tail = 0
        self.cq_count = 0
        self.cq_next_seq = 1
        self.cq_last_record = 0
        self.cq_faults = 0
        self.doorbells = 0
        self.rejects = 0
        self.completions = 0
        self.aborts = 0
        self.fault_count = 0
        self.last_fault = 0
        self.last_fault_addr = 0
        self.last_desc = 0
        self.last_src = 0
        self.last_dst = 0
        self.last_len = 0
        self.last_bytes = 0
        self.last_cycles = 0
        self.last_op = 0
        self.bytes_copied = 0
        self.bytes_filled = 0
        self.line_reads = 0
        self.line_writes = 0
        self.list_cmds = 0
        self.list_entries = 0
        self.fault_sticky = False
        self.aborted_last = False
        self.irq_status = 0

    def soft_reset(self) -> None:
        self.enable = False
        self.irq_mask = 0
        self.ring_base = 0
        self.ring_size = 0
        self.cq_base = 0
        self.cq_size = 0
        self.wipe()


class DualDmaModel:
    """Two-queue fair round-robin model over one serialized execution path."""

    def __init__(self, mem: ce.BoundedMemory, addr_bits: int = ADDR_BITS):
        self.mem = mem
        self.addr_bits = addr_bits
        self.queues = [QueueState(0), QueueState(1)]
        self.rr_next = 0
        self.trace: list[dict] = []
        self.active = False

    def startable(self, qid: int) -> bool:
        return self.queues[qid].startable

    def pick_queue(self) -> int | None:
        for delta in range(QUEUE_COUNT):
            qid = (self.rr_next + delta) % QUEUE_COUNT
            if self.startable(qid):
                return qid
        return None

    def step(self) -> dict | None:
        qid = self.pick_queue()
        if qid is None:
            self.active = False
            return None
        q = self.queues[qid]
        self.active = True
        desc_addr = q.slot_addr()
        raw = self.mem.get_bytes(desc_addr, da.DESCRIPTOR_BYTES)
        seq = q.cq_next_seq
        result = da.run_descriptor(self.mem, raw, desc_addr, seq=seq,
                                   addr_bits=self.addr_bits)
        opcode = da.OPCODE_FILL if result["is_fill"] else da.OPCODE_COPY
        q.last_desc = desc_addr
        q.last_src = result["src"]
        q.last_dst = result["dst"]
        q.last_len = result["length"]
        q.last_bytes = result["bytes"]
        q.last_cycles = 1
        q.last_op = result["status"]
        if q.cq_size != 0:
            self.mem.put_bytes(q.cq_record_addr(), result["record"])
            q.cq_count += 1
            q.cq_next_seq += 1
            q.cq_tail += da.COMPLETION_BYTES
            q.cq_last_record = result["status"]
        if result["fault"]:
            q.fault_sticky = True
            q.fault_count += 1
            q.last_fault = (((opcode & 0xFF) << 24) |
                            ((result["list_index"] & 0xFF) << 16) |
                            (result["code"] & 0xFF))
            q.last_fault_addr = result["addr"]
            q.irq_status |= 2
        else:
            q.completions += 1
            q.completed_seq += 1
            q.ring_head = (q.ring_head + da.DESCRIPTOR_BYTES) & 0xFFFFFFFF
            if result["is_fill"]:
                q.bytes_filled += result["bytes"]
            else:
                q.bytes_copied += result["bytes"]
            q.line_reads += result["lines_read"]
            q.line_writes += result["lines_written"]
            if result["is_list"]:
                q.list_cmds += 1
                words = da.words_of(raw)
                q.list_entries += words[7] & 0xFFFFFFFF
            q.irq_status |= 1
            if q.fence_seq and q.completed_seq >= q.fence_seq:
                q.irq_status |= 4
        entry = {
            "qid": qid,
            "seq": seq,
            "desc_addr": desc_addr,
            "fault": result["fault"],
            "code": result["code"],
            "bytes": result["bytes"],
            "is_fill": result["is_fill"],
            "is_list": result["is_list"],
            "status": result["status"],
            "record": result["record"],
        }
        self.trace.append(entry)
        self.rr_next = 1 - qid
        return entry

    def run(self, limit: int = 4096) -> list[dict]:
        out = []
        while len(out) < limit:
            entry = self.step()
            if entry is None:
                break
            out.append(entry)
        else:
            raise RuntimeError("DMA model did not quiesce within limit")
        return out
