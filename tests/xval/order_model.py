# SPDX-License-Identifier: Apache-2.0
"""Cross-engine coherence/ordering integration model (Batch 14 X1).

This is an independent transaction-level model that composes the existing
engine contracts instead of replacing them:

* a coherent L2 / backing store with write-back dirty lines and explicit host
  flush/invalidate broadcasts ordered CP -> CU -> MCU -> DMA;
* per-engine L1 snapshots so stale-line observation (and its invalidation) is
  modelled explicitly;
* CP-VM Sv39 translation via ``test_mmu_model.translate``;
* graphics two-stage / nested translation via
  ``test_two_stage_mmu_model.translate_two_stage``;
* MCU aperture device-IOMMU translation via
  ``test_iommu_model.translate_iommu``;
* physical-only async DMA COPY/FILL with strict-overlap and translation
  rejection (the documented bounded contract);
* per-domain stale-epoch suppression, ordered completion/fence evidence and
  fault isolation/recovery.

It is intentionally bounded to the checked-in functional contracts and is not
a cache-coherence protocol or a hardware fault-injection model.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

_TESTS = Path(__file__).resolve().parents[1]
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from test_iommu_model import (  # noqa: E402
    N_PASID,
    parse_pasid_table,
    translate_iommu,
    write_pasid_table,
)
from test_mmu_model import (  # noqa: E402
    FAULT_NONE,
    PageTableBuilder,
    make_satp,
    translate,
)
from test_two_stage_mmu_model import translate_two_stage  # noqa: E402

LINE_BYTES = 64
ADDR_LIMIT = 1 << 40

CMD_INVALIDATE, CMD_FLUSH, CMD_FENCE = 0, 1, 2
MST_CP, MST_CU, MST_MCU, MST_DMA = 0x1, 0x2, 0x4, 0x8
MST_ALL = 0xF
MST_NAMES = ("CP", "CU", "MCU", "DMA")

FAULT_BAD_DESC = 1
FAULT_DISABLED = 2
FAULT_QUEUE_FULL = 3
FAULT_UNSUPPORTED_CMD = 4
FAULT_UNSUPPORTED_MASTER = 5
FAULT_ACK_TIMEOUT = 6
FAULT_RETRY_EXHAUSTED = 7
FAULT_UNSUPPORTED_DOMAIN = 8

DMA_TRANSLATION_UNSUPPORTED = 0x5D
DMA_FAULT_OVERLAP = 0x59
DMA_FAULT_RESERVED = 0x57


class UnsupportedFeature(ValueError):
    """Loud rejection of an unsupported cross-subsystem combination."""

    def __init__(self, feature: str, code: int):
        super().__init__(f"{feature} unsupported (code 0x{code:x})")
        self.feature = feature
        self.code = code


@dataclass
class L2Line:
    data: bytes = field(default_factory=lambda: bytes(LINE_BYTES))
    valid: bool = False
    dirty: bool = False


class CoherentMemory:
    """64-byte write-back L2 over a flat backing store with per-engine L1s."""

    def __init__(self, size: int = 1 << 20):
        self.mem = bytearray(size)
        self.l2: dict[int, L2Line] = {}
        self.l1: dict[str, dict[int, bytes]] = {
            "CP": {}, "CU": {}, "MCU": {}, "DMA": {}, "HOST": {}}
        self.epoch = 1
        self.domain_epoch = [0, 0, 0, 0]
        self.domain_valid = [False, False, False, False]
        self.counters = {
            "l2_fills": 0, "l2_hits": 0, "l2_writebacks": 0,
            "flushes": 0, "invalidates": 0, "fence_completions": 0,
            "stale_suppressed": 0, "timeouts": 0, "faults": 0,
        }
        self.last_fault: dict | None = None
        self.last_completion: dict | None = None
        self.event_log: list[tuple] = []

    # ------------------------------------------------------------ helpers
    def put_bytes(self, addr: int, data: bytes) -> None:
        self.mem[addr:addr + len(data)] = data

    def get_bytes(self, addr: int, size: int) -> bytes:
        return bytes(self.mem[addr:addr + size])

    def _lines(self, addr: int, size: int) -> list[int]:
        if addr < 0 or size < 0 or addr + size > len(self.mem):
            raise ValueError("memory access out of range")
        if addr + size > ADDR_LIMIT:
            raise ValueError("memory access exceeds 40-bit window")
        if size == 0:
            return []
        start = addr & ~(LINE_BYTES - 1)
        stop = ((addr + size - 1) & ~(LINE_BYTES - 1)) + LINE_BYTES
        return list(range(start, stop, LINE_BYTES))

    def _l2_line(self, line: int) -> L2Line:
        ent = self.l2.get(line)
        if ent is None or not ent.valid:
            data = bytes(self.mem[line:line + LINE_BYTES])
            ent = L2Line(data=data, valid=True, dirty=False)
            self.l2[line] = ent
            self.counters["l2_fills"] += 1
        else:
            self.counters["l2_hits"] += 1
        return ent

    def _set_line_data(self, line: int, data: bytes, dirty: bool) -> None:
        ent = self.l2.get(line)
        if ent is None or not ent.valid:
            ent = L2Line(data=bytes(data), valid=True, dirty=dirty)
            self.l2[line] = ent
            self.counters["l2_fills"] += 1
        else:
            ent.data = bytes(data)
            ent.dirty = dirty
            self.counters["l2_hits"] += 1

    # ---------------------------------------------------------- engine I/O
    def engine_read(self, master: str, addr: int, size: int) -> bytes:
        if master not in self.l1:
            raise ValueError(f"unknown master {master!r}")
        out = bytearray()
        for line in self._lines(addr, size):
            snap = self.l1[master].get(line)
            if snap is None:
                ent = self._l2_line(line)
                snap = ent.data
                self.l1[master][line] = snap
            out += snap
        base = addr & ~(LINE_BYTES - 1)
        off = addr - base
        return bytes(out[off:off + size])

    def engine_write(self, master: str, addr: int, data: bytes) -> None:
        if master not in self.l1:
            raise ValueError(f"unknown master {master!r}")
        for line in self._lines(addr, len(data)):
            ent = self._l2_line(line)
            buf = bytearray(ent.data)
            lo = max(addr, line)
            hi = min(addr + len(data), line + LINE_BYTES)
            buf[lo - line:hi - line] = data[lo - addr:hi - addr]
            new = bytes(buf)
            self._set_line_data(line, new, True)
            # Keep the writer's own L1 line coherent, as a write-through/own
            # store observation does in the checked-in contract.
            self.l1[master][line] = new
            self.event_log.append(("write", master, line, self.epoch))

    def flush(self, master: str) -> int:
        """Flush all dirty L2 lines to backing; returns lines written back."""
        written = 0
        for line, ent in sorted(self.l2.items()):
            if ent.valid and ent.dirty:
                self.mem[line:line + LINE_BYTES] = ent.data
                ent.dirty = False
                written += 1
        self.counters["l2_writebacks"] += written
        self.counters["flushes"] += 1
        self.event_log.append(("flush", master, written, self.epoch))
        return written

    def invalidate(self, master: str, mask: int, *,
                   domain: int = 0, epoch: int = 0) -> int:
        """Broadcast invalidation to participant L1s in fixed order."""
        if domain < 0 or domain >= 4:
            self.counters["faults"] += 1
            self.last_fault = dict(code=FAULT_UNSUPPORTED_DOMAIN,
                                   master=master, domain=domain)
            raise ValueError("unsupported coherence domain")
        if mask == 0 or (mask & ~MST_ALL):
            self.counters["faults"] += 1
            self.last_fault = dict(code=FAULT_UNSUPPORTED_MASTER,
                                   master=master, mask=mask)
            raise ValueError("unsupported participant mask")
        if (self.domain_valid[domain] and
                epoch <= self.domain_epoch[domain]):
            self.counters["stale_suppressed"] += 1
            self.event_log.append(("stale", master, domain, epoch))
            return 0
        dropped = 0
        for bit, name in zip((MST_CP, MST_CU, MST_MCU, MST_DMA), MST_NAMES):
            if mask & bit:
                dropped += len(self.l1[name])
                self.l1[name].clear()
                self.event_log.append(("ack", name, domain, epoch))
        self.domain_valid[domain] = True
        self.domain_epoch[domain] = epoch
        self.counters["invalidates"] += 1
        self.event_log.append(("invalidate", master, domain, epoch))
        return dropped

    def fence(self, master: str, *, domain: int = 0, epoch: int = 0,
              mask: int = MST_ALL, fence_seq: int = 1,
              timeout: int = 0, retry_attempts: int = 0,
              ack_masters: set[str] | None = None) -> dict:
        """Ordered FENCE: L2 flush, participant ack order, completion record."""
        if domain < 0 or domain >= 4:
            self.counters["faults"] += 1
            self.last_fault = dict(code=FAULT_UNSUPPORTED_DOMAIN,
                                   master=master, domain=domain)
            return dict(ok=False, fault=FAULT_UNSUPPORTED_DOMAIN)
        if mask == 0 or (mask & ~MST_ALL):
            self.counters["faults"] += 1
            self.last_fault = dict(code=FAULT_UNSUPPORTED_MASTER,
                                   master=master, mask=mask)
            return dict(ok=False, fault=FAULT_UNSUPPORTED_MASTER)
        if self.domain_valid[domain] and epoch <= self.domain_epoch[domain]:
            self.counters["stale_suppressed"] += 1
            self.last_completion = dict(
                cmd=CMD_FENCE, domain=domain, epoch=epoch, fence=fence_seq,
                stale=True, faulted=False)
            self.event_log.append(("fence_stale", master, domain, epoch))
            return dict(ok=True, stale=True, fence_ack=fence_seq,
                        writebacks=0, acks=0)
        writebacks = self.flush(master)
        acks = []
        # Missing/held peer evidence follows the bounded timeout/retry rule.
        ack_set = (set(MST_NAMES) if ack_masters is None else ack_masters)
        for bit, name in zip((MST_CP, MST_CU, MST_MCU, MST_DMA), MST_NAMES):
            if mask & bit and name in ack_set:
                acks.append(name)
        missing = [name for bit, name in
                   zip((MST_CP, MST_CU, MST_MCU, MST_DMA), MST_NAMES)
                   if (mask & bit) and name not in acks]
        if missing:
            self.counters["timeouts"] += 1
            exhausted = retry_attempts == 0
            if exhausted:
                self.counters["faults"] += 1
                self.last_fault = dict(
                    code=FAULT_RETRY_EXHAUSTED, master=master,
                    missing=missing, timeout=timeout)
            else:
                self.counters["faults"] += 1
                self.last_fault = dict(
                    code=FAULT_ACK_TIMEOUT, master=master,
                    missing=missing, timeout=timeout)
            self.last_completion = dict(
                cmd=CMD_FENCE, domain=domain, epoch=epoch, fence=fence_seq,
                stale=False, faulted=exhausted, retries=retry_attempts)
            return dict(ok=False, stale=False, fence_ack=None,
                        writebacks=writebacks, acks=len(acks),
                        fault=FAULT_RETRY_EXHAUSTED if exhausted
                        else FAULT_ACK_TIMEOUT)
        self.domain_valid[domain] = True
        self.domain_epoch[domain] = epoch
        self.epoch = (self.epoch + 1) & 0xFF
        self.counters["fence_completions"] += 1
        self.last_completion = dict(
            cmd=CMD_FENCE, domain=domain, epoch=epoch, fence=fence_seq,
            stale=False, faulted=False)
        self.event_log.append(("fence", master, domain, epoch, fence_seq))
        return dict(ok=True, stale=False, fence_ack=fence_seq,
                    writebacks=writebacks, acks=len(acks))

    def flush_all_to_backing(self) -> int:
        return self.flush("HOST")


class TranslationState:
    """Sv39 / nested two-stage / device-IOMMU state over the same memory."""

    def __init__(self, mem: CoherentMemory):
        self.mem = mem

    def build_tables(self, *, s1_root: int, s2_root: int,
                     pasid_table: int) -> None:
        mem = self.mem.mem
        # Stage-1 tree: low 1 GiB identity plus VA 0x4000_0000 window mapped
        # to guest GPAs 0x40000..0x43fff.
        b1 = PageTableBuilder(mem, s1_root, s1_root + 0x1000)
        b1.map(0, 0, 1 << 30, r=True, w=True, x=True)
        for i in range(4):
            b1.map(0x40000000 + i * 0x1000,
                   0x40000 + i * 0x1000, 0x1000, r=True, w=True)
        # Stage-2 tree: map the stage-1 table GPAs identity (for nested PTE
        # fetches) and remap GPA 0x40000.. to HPA 0x80000...
        b2 = PageTableBuilder(mem, s2_root, s2_root + 0x1000)
        for page in (s1_root, s1_root + 0x1000, s1_root + 0x2000):
            b2.map(page, page, 0x1000, r=True, w=True)
        for i in range(4):
            b2.map(0x40000 + i * 0x1000,
                   0x80000 + i * 0x1000, 0x1000, r=True, w=True)
        # PASID table: PASID 0 and 1 -> the same root.
        write_pasid_table(mem, pasid_table,
                          [(s1_root, True), (s1_root, True)])
        self.s1_root = s1_root
        self.s2_root = s2_root
        self.pasid_table = pasid_table
        self.pasid_table_size = 8
        self.iommu_loaded = False
        self.iommu_enabled = False

    def cp_translate(self, va: int, *, write: bool = False) -> tuple[int, int, int]:
        satp = make_satp(self.s1_root, asid=1)
        pa, fault, code = translate(
            self.mem.mem, satp, True, va, write=write)
        return pa, fault, code

    def graphics_translate(self, va: int, *, write: bool = False,
                           nested: bool = True,
                           s2_enable: bool = True) -> tuple[int, int, int, int]:
        s1 = make_satp(self.s1_root, asid=2)
        s2 = make_satp(self.s2_root, asid=3)
        pa, gpa, fault, code, stage = translate_two_stage(
            self.mem.mem, s1, True, s2_enable, s2, va,
            write=write, nested=nested)
        return pa, fault, code, stage

    def device_translate(self, *, pasid: int, iova: int,
                         write: bool = False) -> tuple[int, int, int]:
        table = parse_pasid_table(self.mem.mem, self.pasid_table,
                                  self.pasid_table_size)
        pa, fault, code = translate_iommu(
            self.mem.mem, table, self.iommu_loaded, self.iommu_enabled,
            pasid, iova, write=write)
        return pa, fault, code

    def reset_iommu(self) -> None:
        self.iommu_loaded = False
        self.iommu_enabled = False


class CrossEngineOrderModel:
    """Bounded cross-engine scenario model used by tests and doc evidence."""

    def __init__(self, size: int = 1 << 20):
        self.mem = CoherentMemory(size)
        self.tr = TranslationState(self.mem)
        # 1 MiB tables region: s1 at 0x30000, s2 at 0x34000, PASID table
        # at 0x38000.
        self.tr.build_tables(s1_root=0x30000, s2_root=0x38000,
                             pasid_table=0x3B000)
        self.dma_fault: int | None = None
        self.dma_sticky = False
        self.dma_aborts = 0
        self.dma_bytes = 0
        self.dma_completions = 0
        self.cp_fault: int | None = None
        self.cp_walks = 0
        self.device_fault: int | None = None
        self.device_requests = 0

    # ----------------------------------------------------------- directed
    def cp_translated_write(self, va: int, data: bytes) -> dict:
        pa, fault, code = self.tr.cp_translate(va)
        if fault:
            self.cp_fault = (self.mem.epoch << 8) | code
            self.mem.counters["faults"] += 1
            return dict(ok=False, fault=code)
        if pa + len(data) > self.mem.mem.__len__():
            self.cp_fault = (self.mem.epoch << 8) | 5
            return dict(ok=False, fault=5)
        self.mem.engine_write("CP", pa, data)
        return dict(ok=True, pa=pa, fault=0)

    def cu_read(self, pa: int, size: int) -> bytes:
        return self.mem.engine_read("CU", pa, size)

    def dma_copy(self, src: int, dst: int, length: int, *,
                 translated: bool = False) -> dict:
        if translated:
            raise UnsupportedFeature("async-DMA translation",
                                     DMA_TRANSLATION_UNSUPPORTED)
        if length <= 0 or length > 0x10000:
            self._dma_fault(DMA_FAULT_RESERVED)
            return dict(ok=False, fault=DMA_FAULT_RESERVED)
        if src < 0 or dst < 0 or src + length > len(self.mem.mem) or \
                dst + length > len(self.mem.mem):
            self._dma_fault(DMA_FAULT_RESERVED)
            return dict(ok=False, fault=DMA_FAULT_RESERVED)
        if src < dst + length and dst < src + length:
            self._dma_fault(DMA_FAULT_OVERLAP)
            return dict(ok=False, fault=DMA_FAULT_OVERLAP)
        data = bytes(self.mem.mem[src:src + length])
        # Physical DMA reaches memory through the same coherent L2 lines.
        for line in self.mem._lines(dst, length):
            ent = self.mem._l2_line(line)
            buf = bytearray(ent.data)
            lo = max(dst, line)
            hi = min(dst + length, line + LINE_BYTES)
            src_off = lo - dst
            buf[lo - line:hi - line] = data[src_off:src_off + (hi - lo)]
            self.mem._set_line_data(line, bytes(buf), True)
        self.dma_bytes += length
        self.dma_completions += 1
        return dict(ok=True, bytes=length, fault=0)

    def _dma_fault(self, code: int) -> None:
        self.dma_sticky = True
        self.dma_fault = (0x03 << 24) | code
        self.mem.counters["faults"] += 1

    def dma_clear_fault(self) -> None:
        self.dma_sticky = False
        self.dma_cq_faults = getattr(self, "dma_cq_faults", 0) + 1

    def mcu_device_read(self, *, pasid: int, iova: int, size: int,
                        enable: bool = True) -> dict:
        self.tr.iommu_enabled = enable
        self.tr.iommu_loaded = True
        self.device_requests += 1
        pa, fault, code = self.tr.device_translate(
            pasid=pasid, iova=iova)
        if fault:
            self.device_fault = (pasid << 16) | code
            self.mem.counters["faults"] += 1
            return dict(ok=False, fault=code)
        return dict(ok=True, pa=pa,
                    data=self.mem.engine_read("MCU", pa, size))

    def run_directed(self) -> dict:
        """Cross-subsystem ordering / coherence / fault-isolation scenario."""
        m = self.mem
        # Initial data and page-table resident bytes.
        m.put_bytes(0x40000, bytes((i * 13 + 7) & 0xFF for i in range(0x80)))
        m.put_bytes(0x80000, bytes([0]) * 0x80)
        # 1. MCU device-IOMMU read maps IOVA 0x1000 -> root -> VA mapping
        #    low identity page containing staged data at PA 0x1200.
        m.put_bytes(0x1200, b"MCU-COH-1234")
        mcu1 = self.mcu_device_read(pasid=0, iova=0x1200, size=12)
        # 2. CP translated store writes through VA 0x40000000 -> PA 0x40000.
        cp = self.cp_translated_write(
            0x40000000, bytes((i * 5 + 1) & 0xFF for i in range(64)))
        # 3. CU reads the same line (cold -> fetches L2).
        cu_before = self.cu_read(0x40000, 64)
        # 4. Host coherent store updates L2/backing plus CP writes a new
        #    translated value while CU holds the old L1 snapshot.
        stale_probe = self.cu_read(0x40000, 4)  # keeps CU snapshot live
        m.engine_write("HOST", 0x40000, b"\x11\x22\x33\x44")
        # 5. FLUSH ordered behind CP/MCU/DMA; dirty lines written back.
        flush = m.fence("HOST", domain=0, epoch=1, mask=MST_CP | MST_MCU | MST_DMA,
                        fence_seq=0xA5)
        # 6. INVALIDATE all participants for domain 0, epoch 2. Drops CU L1
        #    so the next CU read observes the new host bytes.
        inval = m.invalidate("HOST", MST_ALL, domain=0, epoch=2)
        cu_after = self.cu_read(0x40000, 8)
        # 7. DMA copy of CP output region to destination after a fence.
        dma = self.dma_copy(0x40000, 0x50000, 64)
        # 8. Unsupported translated DMA is rejected loudly, sticky fault
        #    latched in DMA only; CP/CU/MCU remain healthy on the next op.
        try:
            self.dma_copy(0x40000, 0x42000, 16, translated=True)
            translated = dict(ok=True)
        except UnsupportedFeature as exc:
            translated = dict(ok=False, code=exc.code)
        # 9. DMA strict-overlap fault isolated; CP translated write still works.
        ov = self.dma_copy(0x40000, 0x40008, 32)
        cp2 = self.cp_translated_write(0x40001000, b"\xAA\xBB\xCC\xDD")
        # 10. Stale-epoch invalidation is suppressed with no traffic; a newer
        #     epoch applies and invalidates CU's refreshed snapshot.
        stale = m.invalidate("HOST", MST_CU, domain=0, epoch=2)
        cu2_probe = self.cu_read(0x40000, 4)
        m.engine_write("HOST", 0x40000, b"\x55\x66\x77\x88")
        fresh = m.invalidate("HOST", MST_CU, domain=0, epoch=3)
        cu3 = self.cu_read(0x40000, 4)
        # 11. Device-IOMMU unmapped IOVA fault is isolated and recoverable
        #     (keep other engines healthy; bypass read still succeeds).
        dev_fault = self.mcu_device_read(pasid=0, iova=0x40005000, size=4)
        dev_bypass = self.mcu_device_read(pasid=0, iova=0x1200, size=4,
                                          enable=False)
        # 12. Final flush exposes dirty L2 data in backing.
        final = m.fence("HOST", domain=0, epoch=4, mask=MST_ALL,
                        fence_seq=0xCAFE)
        m.flush_all_to_backing()
        return {
            "mcu1_data": mcu1.get("data", b""),
            "mcu1_ok": mcu1["ok"],
            "cp_ok": cp["ok"] and cp2["ok"],
            "cp_pa": cp.get("pa"),
            "cu_before": cu_before,
            "stale_probe": stale_probe,
            "cu_after": cu_after,
            "flush": flush,
            "invalidate_dropped": inval,
            "dma_ok": dma["ok"],
            "dma_bytes": dma.get("bytes"),
            "translated_reject": translated,
            "overlap_fault": ov.get("fault"),
            "cp_after_dma_fault": cp2,
            "stale_suppressed": stale,
            "fresh_invalidate": fresh,
            "cu3": cu3,
            "device_fault": dev_fault.get("fault"),
            "device_bypass": dev_bypass.get("data"),
            "final_fence": final,
            "backing_40000": m.get_bytes(0x40000, 8),
            "backing_41000": m.get_bytes(0x41000, 8),
            "backing_50000": m.get_bytes(0x50000, 64),
            "backing_50000_src": m.get_bytes(0x40000, 64),
            "counters": dict(m.counters),
            "dma_fault": self.dma_fault,
            "device_fault_reg": self.device_fault,
        }
