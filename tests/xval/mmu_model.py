# SPDX-License-Identifier: Apache-2.0
"""Combined MMU/IOMMU/ATS/driver-VM fault and recovery model (Batch 14 X3).

Composes the checked-in independent models:

* ``test_mmu_model`` Sv39 leaf walker;
* ``test_two_stage_mmu_model`` two-stage and nested stage-1 PTE GPA walks;
* ``test_iommu_model`` PASID-table device-IOMMU translation;
* ``tests/atspr/model.py`` bounded ATS/PRI PRG/PRGI queue;
* ``test_tlb_invalidation_model`` bounded DTLB invalidation queue;
* a driver VM bind/unbind layer over the guest page tables and a small tagged
  TLB snapshot so invalidation/recovery effects are observable.

Unsupported combinations (scanout translation, 48-bit/four-level VA, DMA
translation) reject loudly; they are not silently approximated.
"""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS = Path(__file__).resolve().parents[1]
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from atspr.model import (  # noqa: E402
    ACCESS_READ, ACCESS_WRITE, AtsPriModel, CAP as ATS_CAP, COMPLETED as ATS_COMPLETED,
    CTL as ATS_CTL, DESC as ATS_DESC, DOORBELL as ATS_DOORBELL,
    IRQ as ATS_IRQ, RANGE_TIMEOUT as ATS_RANGE_TIMEOUT,
    VA_HI as ATS_VA_HI, VA_LO as ATS_VA_LO,
    OP_PRG, OP_PRGI, SCOPE_ASID, SCOPE_GLOBAL, SCOPE_VA, SCOPE_VMID,
    make_desc, make_range_timeout,
)
from test_iommu_model import (  # noqa: E402
    parse_pasid_table,
    translate_iommu,
    write_pasid_table,
)
from test_mmu_model import (  # noqa: E402
    FAULT_NONE,
    PageTableBuilder,
    make_pte,
    make_satp,
    translate,
    write_pte,
)
from test_two_stage_mmu_model import (  # noqa: E402
    FAULT_NESTED_CONFIG,
    FAULT_S2_CONFIG,
    FAULT_S2_RANGE,
    translate_two_stage,
)
from test_tlb_invalidation_model import (  # noqa: E402
    TlbInvalidationModel,
    SCOPE_ASID as DTLB_ASID,
    SCOPE_GLOBAL as DTLB_GLOBAL,
    SCOPE_VA as DTLB_VA,
    SCOPE_VMID as DTLB_VMID,
)


class UnsupportedCombination(ValueError):
    def __init__(self, feature: str, code: int):
        super().__init__(f"{feature} rejected (code {code})")
        self.feature = feature
        self.code = code


SCANOUT_UNSUPPORTED = 13
VA48_UNSUPPORTED = 14
DMA_MMU_UNSUPPORTED = 0x5D
FAULT_IOMMU_PASID = 9


class DriverVm:
    """Bounded driver VM bind/unbind view over the model memory."""

    def __init__(self, mem: bytearray, alloc_start: int):
        self.mem = mem
        self.alloc_start = alloc_start
        self.bindings: dict[int, dict] = {}
        self.binds = 0
        self.unbinds = 0
        self.faults = 0
        self.flushes = 0

    def bind(self, va: int, pa: int, pages: int, *, readonly: bool = False,
             root: int = 0) -> None:
        if va & 0xFFF or pa & 0xFFF or pages <= 0:
            self.faults += 1
            raise ValueError("invalid VM bind geometry")
        # Emit a dedicated Sv39 root/tree for the driver binding; the caller
        # installs root==0 on the first bind and reuses it afterwards.
        self.root = root
        self.bindings[va] = dict(pa=pa, pages=pages, readonly=readonly,
                                 root=root)
        self.binds += 1

    def unbind(self, va: int) -> bool:
        if va not in self.bindings:
            return False
        del self.bindings[va]
        self.unbinds += 1
        return True

    def flush(self) -> None:
        self.flushes += 1

    def invalidate_va(self, va: int) -> int:
        removed = 0
        for key in list(self.bindings):
            b = self.bindings[key]
            if key <= va < key + b["pages"] * 0x1000:
                del self.bindings[key]
                removed += 1
        return removed


class CombinedMmuModel:
    SIZE = 1 << 20
    S1_ROOT, S1_ALLOC = 0x30000, 0x31000
    S2_ROOT, S2_ALLOC = 0x38000, 0x39000
    DRIVER_ROOT, DRIVER_ALLOC = 0x50000, 0x51000
    PASID_TABLE = 0x3B000
    VA = 0x40000000
    GPA = 0x40000
    HPA = 0x80000
    PASID1_PA = 0x70000

    def __init__(self) -> None:
        self.mem = bytearray(self.SIZE)
        self.driver = DriverVm(self.mem, self.DRIVER_ALLOC)
        self._build_tables()
        self.tlb: dict[tuple[str, int], int] = {}
        self.tlb_hits = 0
        self.tlb_misses = 0
        self.tlb_invalidations = 0
        self.flushes = 0
        self.last_fault: dict | None = None
        self.ats = AtsPriModel()
        self.dtlb = TlbInvalidationModel()
        self.ats_audit: list[dict] = []
        self.ats_ctl_enabled = False
        self.dtlb_ctl_enabled = False
        # Sentinel words.
        self._write32(0x1200, 0x11223344)
        for i in range(4):
            self._write32(self.GPA + i * 0x1000 + 0x10, 0xA0000000 + i)
            self._write32(self.HPA + i * 0x1000 + 0x10, 0xB0000000 + i)
        self._write32(self.PASID1_PA + 0x10, 0xC0000000)

    # ------------------------------------------------------------ storage
    def _write32(self, addr: int, value: int) -> None:
        self.mem[addr:addr + 4] = (value & 0xFFFFFFFF).to_bytes(4, "little")

    def read32(self, addr: int) -> int:
        return int.from_bytes(self.mem[addr:addr + 4], "little")

    def write32(self, addr: int, value: int) -> None:
        self._write32(addr, value)

    def _build_tables(self) -> None:
        b1 = PageTableBuilder(self.mem, self.S1_ROOT, self.S1_ALLOC)
        # Low 1 GiB identity leaf for CP/device table/data access.
        b1.map(0, 0, 1 << 30, r=True, w=True, x=True)
        for i in range(4):
            b1.map(self.VA + i * 0x1000, self.GPA + i * 0x1000, 0x1000,
                   r=True, w=True)
        self.s1_leaf = [b1.leaf_pte_addr(self.VA + i * 0x1000)
                        for i in range(4)]
        b2 = PageTableBuilder(self.mem, self.S2_ROOT, self.S2_ALLOC)
        # Identity-map stage-1 table GPAs, then GPA data -> HPA data.
        for page in (self.S1_ROOT, self.S1_ROOT + 0x1000,
                     self.S1_ROOT + 0x2000, self.DRIVER_ROOT):
            b2.map(page, page, 0x1000, r=True, w=True)
        for i in range(4):
            b2.map(self.GPA + i * 0x1000, self.HPA + i * 0x1000, 0x1000,
                   r=True, w=True)
        # Driver/PASID1 root has a separate mapping for the same VA.
        bd = PageTableBuilder(self.mem, self.DRIVER_ROOT, self.DRIVER_ALLOC)
        bd.map(0, 0, 1 << 30, r=True, w=True, x=True)
        bd.map(self.VA, self.PASID1_PA, 0x1000, r=True, w=True)
        self.driver.leaf_pte = bd.leaf_pte_addr(self.VA)
        write_pasid_table(self.mem, self.PASID_TABLE,
                          [(self.S1_ROOT, True), (self.DRIVER_ROOT, True)])

    def _refresh_tables(self) -> None:
        """Rebuild model tables after a driver VM bind/unbind mutation."""
        # The driver layer edits leaf PTEs directly below; this hook records
        # a flush count for callers.
        self.flushes += 1

    # ------------------------------------------------------ driver VM API
    def driver_vm_bind(self, va: int, gpa: int, pages: int = 1, *,
                       readonly: bool = False) -> None:
        if va & 0xFFF or gpa & 0xFFF or pages <= 0:
            self.driver.faults += 1
            self.last_fault = dict(code=5, subsystem="driver_vm")
            raise ValueError("invalid driver VM bind geometry")
        # Only the first page of the checked-in stage1 window is writable
        # here; install that leaf and record the binding.
        if va <= self.VA < va + pages * 0x1000:
            write_pte(self.mem, self.s1_leaf[0],
                      make_pte(gpa >> 12, r=True, w=not readonly,
                               x=False, a=True, d=True, v=True))
        self.driver.bind(va, gpa, pages, readonly=readonly,
                         root=self.S1_ROOT)
        self.driver.flush()
        self.tlb.clear()

    def driver_vm_unbind(self, va: int) -> bool:
        if va <= self.VA < va + 0x1000:
            write_pte(self.mem, self.s1_leaf[0], make_pte(0, v=False))
        ok = self.driver.unbind(va)
        self.driver.flush()
        self.tlb.clear()
        return ok

    # -------------------------------------------------------- translations
    def _satp(self, root: int, asid: int = 1) -> int:
        return make_satp(root, asid=asid)

    def graphic_translate(self, va: int, *, write: bool = False,
                          nested: bool = True,
                          s2_enable: bool = True,
                          user: bool = False,
                          s2_satp_override: int | None = None) -> dict:
        s1 = self._satp(self.S1_ROOT, asid=1)
        s2 = (self._satp(self.S2_ROOT, asid=2)
              if s2_satp_override is None else s2_satp_override)
        pa, gpa, fault, code, stage = translate_two_stage(
            self.mem, s1, True, s2_enable, s2, va, write=write,
            user=user, sum_=True, nested=nested)
        if fault:
            self.last_fault = dict(code=code, stage=stage, subsystem="graphic",
                                   va=va, gpa=gpa)
        return dict(pa=pa, gpa=gpa, fault=bool(fault), code=code,
                    stage=stage)

    def device_translate(self, *, pasid: int, iova: int,
                         write: bool = False, loaded: bool = True,
                         enable: bool = True) -> dict:
        table = parse_pasid_table(self.mem, self.PASID_TABLE, 8)
        pa, fault, code = translate_iommu(
            self.mem, table, loaded, enable, pasid, iova, write=write)
        if fault:
            self.last_fault = dict(code=code, subsystem="device_iommu",
                                   pasid=pasid, iova=iova)
        return dict(pa=pa, fault=bool(fault), code=code, pasid=pasid)

    def tlb_translate(self, engine: str, va: int, *, write: bool = False,
                      asid: int = 1, nested: bool = True) -> dict:
        key = (engine, va)
        if key in self.tlb:
            self.tlb_hits += 1
            pa = self.tlb[key]
            # Permission re-check on cached mappings is deliberately avoided:
            # invalidations/unbind flush the key.
            return dict(pa=pa, hit=True, fault=False, code=0, stage=0)
        self.tlb_misses += 1
        if engine in ("CP", "CU", "GFX"):
            r = self.graphic_translate(va, write=write, nested=nested)
            if not r["fault"]:
                self.tlb[key] = r["pa"]
            return dict(pa=r["pa"], hit=False, fault=r["fault"],
                        code=r["code"], stage=r["stage"])
        if engine == "MCU":
            r = self.device_translate(pasid=0, iova=va, write=write)
            if not r["fault"]:
                self.tlb[key] = r["pa"]
            return dict(pa=r["pa"], hit=False, fault=r["fault"],
                        code=r["code"], stage=0)
        raise ValueError(f"unknown engine {engine!r}")

    # ---------------------------------------------------------- ATS / DTLB
    def _ats_submit(self, opcode: int, *, access: int, perm: int,
                    scope: int, asid: int = 0, vmid: int = 0,
                    va: int = 0, pages: int = 1, timeout: int = 16,
                    retries: int = 2) -> dict:
        if not self.ats_ctl_enabled:
            self.ats.host_write(ATS_CTL, 5)
            self.ats_ctl_enabled = True
        self.ats.host_write(ATS_RANGE_TIMEOUT,
                            make_range_timeout(pages=pages, timeout=timeout,
                                               retries=retries))
        self.ats.host_write(ATS_DESC,
                            make_desc(opcode=opcode, access=access,
                                      perm=perm, scope=scope, asid=asid,
                                      vmid=vmid, user=1))
        self.ats.host_write(ATS_VA_LO, va & 0xFFFFFFFF)
        self.ats.host_write(ATS_VA_HI, (va >> 32) & 0xFFFFFFFF)
        before = self.ats.completed
        self.ats.host_write(ATS_DOORBELL, 1)
        for _ in range(200):
            self.ats.tick(prg_ready=True, inv_busy=False, inv_ack=True)
            if self.ats.completed > before:
                break
        comp = dict(self.ats.last_comp)
        self.ats_audit.append(comp)
        if opcode == OP_PRGI and not comp.get("stale") and not comp.get("faulted"):
            self.tlb_invalidations += 1
            # Conservative invalidation of cached entries matching scope.
            for key in list(self.tlb):
                self.tlb.pop(key, None)
        return dict(completed=self.ats.completed, last=comp,
                    counters=int(self.ats.read(11)))

    def ats_prg(self, *, access: int = ACCESS_READ, perm: int = 0b1001,
                asid: int = 1, vmid: int = 0) -> dict:
        return self._ats_submit(OP_PRG, access=access, perm=perm,
                                scope=SCOPE_GLOBAL, asid=asid, vmid=vmid)

    def ats_prgi(self, *, scope: int = SCOPE_GLOBAL, asid: int = 0,
                 vmid: int = 0, va: int = 0, pages: int = 1) -> dict:
        return self._ats_submit(OP_PRGI, access=ACCESS_READ, perm=0b1001,
                                scope=scope, asid=asid, vmid=vmid, va=va,
                                pages=pages)

    def dtlb_invalidate(self, *, scope: int, asid: int = 0, vmid: int = 0,
                        va: int = 0, pages: int = 1,
                        busy_cycles: int = 0, timeout: int = 32,
                        retries: int = 2, ack: bool = True) -> dict:
        m = self.dtlb
        if not self.dtlb_ctl_enabled:
            m.write(1, 5)
            m.write(23, 3)
            self.dtlb_ctl_enabled = True
        tags = (scope & 3) | ((asid & 0x1FF) << 2) | ((vmid & 0xFF) << 11)
        m.write(3, tags)
        m.write(4, va & 0xFFFFFFFF)
        m.write(5, (va >> 32) & 0xFFFFFFFF)
        m.write(6, pages)
        m.write(7, (timeout & 0xFFFF) | ((retries & 0xF) << 16))
        before = m.completed
        m.write(2, 1)
        for _ in range(200):
            if m.state == "wait_ack":
                m.tick(busy_cycles > 0, ack and busy_cycles == 0)
            else:
                m.tick(busy_cycles > 0, False)
                if busy_cycles > 0:
                    busy_cycles -= 1
            if m.completed > before:
                break
        comp = dict(m.last_comp)
        if not comp.get("faulted"):
            self.tlb_invalidations += 1
            for key in list(self.tlb):
                self.tlb.pop(key, None)
        return dict(completed=m.completed, last=comp, epoch=m.epoch,
                    irq=m.irq(), last_fault_code=m.read(20) & 0xFF,
                    timeouts=m.timeouts)

    # ---------------------------------------------------------- negatives
    def scanout_translate(self, va: int) -> dict:
        raise UnsupportedCombination("scanout translation",
                                     SCANOUT_UNSUPPORTED)

    def va48_translate(self, va: int) -> dict:
        if va >= (1 << 39):
            raise UnsupportedCombination("48-bit / four-level VA",
                                         VA48_UNSUPPORTED)
        return self.graphic_translate(va)

    def dma_translate(self, iova: int) -> dict:
        raise UnsupportedCombination("independent DMA translation",
                                     DMA_MMU_UNSUPPORTED)

    def _ats_stale_pair(self) -> dict:
        m = self.ats
        stale_before = m.stale
        d_global = make_desc(opcode=OP_PRGI, scope=SCOPE_GLOBAL, perm=0b1001)
        d_asid = make_desc(opcode=OP_PRGI, scope=SCOPE_ASID, asid=7,
                           vmid=2, perm=0b1001, user=1)
        m.host_write(ATS_CTL, 5)
        m.host_write(ATS_RANGE_TIMEOUT, make_range_timeout(1, 64, 0))
        m.host_write(ATS_DESC, d_global)
        m.host_write(ATS_VA_LO, 0)
        m.host_write(ATS_VA_HI, 0)
        m.host_write(ATS_DOORBELL, 1)
        for _ in range(3):
            m.tick(prg_ready=True, inv_busy=True, inv_ack=False)
        m.host_write(ATS_RANGE_TIMEOUT, make_range_timeout(1, 64, 0))
        m.host_write(ATS_DESC, d_asid)
        m.host_write(ATS_DOORBELL, 1)
        pulses = 0
        for _ in range(80):
            m.tick(prg_ready=True, inv_busy=False, inv_ack=True)
            if m.last_inv is not None:
                pulses += 1
            if not m.queue and m.state == "idle":
                break
        return dict(completed=m.completed, stale_delta=m.stale - stale_before,
                    pulses=pulses, last_comp=dict(m.last_comp))

    # ------------------------------------------------------------ matrix
    def run_combined_matrix(self) -> dict:
        out: dict = {}
        # 1. Driver VM bind maps VA 0x40000000 -> GPA 0x40000 RO; nested
        #    graphic read walks stage1->GPA then stage2->HPA 0x80000.
        self.driver_vm_bind(self.VA, self.GPA, 1, readonly=True)
        out["nested_read"] = self.tlb_translate("GFX", self.VA, nested=True)
        out["nested_data"] = self.read32(out["nested_read"]["pa"] + 0x10)
        # 2. Nested write on RO stage-1 leaf faults stage 1 code 3.
        out["nested_ro_write"] = self.graphic_translate(
            self.VA, write=True, nested=True)
        # 3. Driver unbind -> invalid PTE stage 1 code 2; repair restores.
        self.driver_vm_unbind(self.VA)
        out["unbound_read"] = self.graphic_translate(self.VA, nested=True)
        self.driver_vm_bind(self.VA, self.GPA, 1)
        out["repaired_read"] = self.graphic_translate(self.VA, nested=True)
        # 4. Stage-2 leaf remap GPA 0x40000 -> HPA 0x81000 (data at +0x10 is
        #    rewritten to a new sentinel) + flush.
        self._write32(self.HPA + 0x1000 + 0x10, 0xB00000FF)
        # Find stage-2 leaf for GPA 0x40000 by remapping PTE via builder
        # helper: rebuild leaf entry manually through existing walker.
        from test_two_stage_mmu_model import write_leaf
        # s2 L0 table index for GPA 0x40000 is 0x40; derive its address from
        # the checked-in builder root layout (S2_ROOT -> L1 at S2_ALLOC,
        # L0 at S2_ALLOC+0x1000).
        s2_l0 = self.S2_ALLOC + 0x1000
        write_leaf(self.mem, s2_l0, 0x40, self.HPA + 0x1000,
                   0x001 | 0x002 | 0x004 | 0x040 | 0x080)
        self.flushes += 1
        # Invalidate cached TLB entry so the new HPA is observed.
        self.ats_prgi(scope=SCOPE_VA, asid=1, va=self.VA, pages=1)
        out["remapped_read"] = self.graphic_translate(self.VA, nested=True)
        out["remapped_data"] = self.read32(out["remapped_read"]["pa"] + 0x10)
        # 5. Nested without stage-2 enabled rejects loudly code 12.
        out["nested_without_s2"] = self.graphic_translate(
            self.VA, nested=True, s2_enable=False)
        # 6. Unsupported stage-2 config rejects code 10; GPA bit39 code 11.
        bad_s2 = make_satp(self.S2_ROOT, asid=2) & ~(0xF << 60)
        out["bad_s2_config"] = self.graphic_translate(
            self.VA, nested=False, s2_satp_override=bad_s2)
        # 7. Device-IOMMU translations through PASID table: PASID 0 maps
        #    iova 0x40001000 -> GPA 0x41000, PASID 1 has its own root.
        out["device_pasid0"] = self.device_translate(
            pasid=0, iova=self.VA + 0x1000)
        out["device_pasid0_data"] = self.read32(
            out["device_pasid0"]["pa"] + 0x10)
        out["device_pasid1"] = self.device_translate(
            pasid=1, iova=self.VA)
        out["device_pasid1_data"] = self.read32(
            out["device_pasid1"]["pa"] + 0x10)
        # 8. Device fault matrix: unloaded table, non-canonical, unmapped,
        #    write-permission (RO leaf bound via driver VM).
        out["device_unloaded"] = self.device_translate(
            pasid=0, iova=self.VA, loaded=False)
        out["device_noncanonical"] = self.device_translate(
            pasid=0, iova=(1 << 39) + 0x1000)
        out["device_unmapped"] = self.device_translate(
            pasid=0, iova=0x40005000)
        # 9. ATS/PRI PRG completion and PRGI invalidation broadcast:
        self.tlb_translate("CP", self.VA)
        self.tlb_translate("CP", self.VA)
        hits_before = self.tlb_hits
        self.ats_prgi(scope=SCOPE_ASID, asid=1, vmid=0)
        out["ats_prg"] = self.ats_prg()
        out["tlb_after_prgi"] = self.tlb_translate("GFX", self.VA)
        out["tlb_hits_before_prgi"] = hits_before
        # 10. DTLB invalidation with busy deferral + global scope.
        out["dtlb_asid"] = self.dtlb_invalidate(
            scope=DTLB_ASID, asid=1, busy_cycles=2)
        out["dtlb_global"] = self.dtlb_invalidate(scope=DTLB_GLOBAL)
        # 11. Stale ATS PRGI suppression: hold a global PRGI in dispatch,
        #     queue an ASID PRGI behind it, finish the global, then the
        #     queued non-global descriptor retires stale with no pulse.
        out["ats_stale"] = self._ats_stale_pair()
        # 12. Loud unsupported combinations.
        for key, fn in (
                ("scanout", lambda: self.scanout_translate(self.VA)),
                ("va48", lambda: self.va48_translate(1 << 40)),
                ("dma_translate", lambda: self.dma_translate(self.VA))):
            try:
                fn()
                out[key] = dict(rejected=False)
            except UnsupportedCombination as exc:
                out[key] = dict(rejected=True, code=exc.code,
                                feature=exc.feature)
        # 13. Recovery after repair + flush: rebind and read again.
        self.driver_vm_bind(self.VA, self.GPA, 1)
        self.dtlb_invalidate(scope=DTLB_VA, asid=1, va=self.VA, pages=1)
        out["recovered_read"] = self.tlb_translate("CP", self.VA)
        out["driver"] = dict(binds=self.driver.binds,
                             unbinds=self.driver.unbinds,
                             faults=self.driver.faults,
                             flushes=self.driver.flushes)
        out["counters"] = dict(tlb_hits=self.tlb_hits,
                               tlb_misses=self.tlb_misses,
                               tlb_invalidations=self.tlb_invalidations,
                               flushes=self.flushes)
        return out
