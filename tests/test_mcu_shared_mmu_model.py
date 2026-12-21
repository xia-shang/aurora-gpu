#!/usr/bin/env python3
"""Independent reference model for the G4.4.4b MCU shared-MMU unification.

The model captures the bounded opt-in contract in ``DeviceIommu.scala``,
``SharedMmu.scala`` and ``docs/mmu-integration.md`` §12 without importing RTL:

* ``IOMMU_CTL`` bit0 enables translation, bit1 selects the shared hierarchy
  only when the build has ``mcuSharedMmu``; reserved bits or an unsupported
  shared select fail loudly with code 10 and leave state unchanged;
* ``IOMMU_PASID`` packs PASID[2:0] and shared VMID[7:0] in bits[10:3];
  reserved high bits fail code 10;
* the aperture IOVA is a 40-bit sum; in shared mode a carry out of bit39 is
  rejected with code 11 instead of wrapping, and bit39 set is a canonical
  fault (code 1) in the Sv39 walker;
* device requests keep the G4.5 permission policy: supervisor data access
  with SUM=1 and MXR=1, so U pages and execute-only pages are readable while
  R/W/X and A/D remain enforced;
* shared-mode requests carry ``engine=MCU (3)``, ASID=PASID, VMID and the
  MCU context; TLB/PWC entries are shared by (ASID, VMID, VA) tags and global
  leaves match every tag;
* flush-all/by-ASID/by-VMID/VA-range, table reload and root changes follow
  the shared hierarchy's drain/invalidate semantics (PWC entries for the
  affected ASID/VMID are dropped conservatively).

Run from the repository root::

    PYTHONPATH=sw:tests python3 -m unittest tests.test_mcu_shared_mmu_model
"""

from __future__ import annotations

import random
import unittest

from test_iommu_model import (
    PASID_BITS,
    N_PASID,
    FAULT_PASID,
    parse_pasid_table,
    write_pasid_table,
)
from test_mmu_model import (
    FAULT_AD,
    FAULT_BAD_SATP,
    FAULT_INVALID_PTE,
    FAULT_MISALIGNED,
    FAULT_NONE,
    FAULT_NONCANONICAL,
    FAULT_PERMISSION,
    FAULT_PRIVILEGE,
    FAULT_RESERVED,
    PA_BITS,
    PA_MASK,
    PAGE_SIZE,
    PageTableBuilder,
    make_pte,
    make_satp,
    read_pte,
    translate,
    write_pte,
)

FAULT_UNSUPPORTED_MODE = 10
FAULT_APERTURE_WIDTH = 11
ENGINE_MCU = 3
STATUS_SHARED_BUILT_BIT = 19
STATUS_SHARED_MODE_BIT = 20

CTL_ENABLE = 1 << 0
CTL_SHARED = 1 << 1


def validate_config(mcu_shared_mmu: bool, shared_mmu: bool,
                    use_mmu: bool) -> None:
    """Mirror AuroraConfig's elaboration requirements."""
    if shared_mmu and not use_mmu:
        raise ValueError("sharedMmu requires useMmu=true")
    if mcu_shared_mmu and not shared_mmu:
        raise ValueError("mcuSharedMmu requires sharedMmu=true")


def decode_iommu_ctl(wdata: int, shared_built: bool):
    """Decode one IOMMU_CTL write.

    Returns ``(fault_code, enable, shared_mode)``. A nonzero fault code means
    the write is rejected and previous state is retained (fault code 10 masks
    the state fields with ``None``)."""
    wdata &= 0xFFFFFFFF
    if (wdata & ~0x3) != 0:
        return FAULT_UNSUPPORTED_MODE, None, None
    shared_mode = bool(wdata & CTL_SHARED)
    if shared_mode and not shared_built:
        return FAULT_UNSUPPORTED_MODE, None, None
    return 0, bool(wdata & CTL_ENABLE), shared_mode


def decode_iommu_pasid(wdata: int, shared_built: bool):
    """Decode IOMMU_PASID: PASID[2:0], VMID[10:3]."""
    wdata &= 0xFFFFFFFF
    if (wdata >> 11) != 0:
        return FAULT_UNSUPPORTED_MODE, None, None
    pasid = wdata & ((1 << PASID_BITS) - 1)
    vmid = (wdata >> 3) & 0xFF
    if not shared_built:
        # Legacy builds still accept and latch the packed word; the VMID is
        # ignored by the private IOMMU.
        pass
    return 0, pasid, vmid


def aperture_iova(mem_base: int, offset: int):
    """Return ``(iova40, overflow40)`` for the 256 MiB MCU aperture."""
    total = (mem_base & ((1 << PA_BITS) - 1)) + (offset & 0x0FFFFFFF)
    return total & ((1 << PA_BITS) - 1), bool(total >> PA_BITS)


class SharedTlbModel:
    """Small ASID/VMID-tagged shared TLB/PWC model used by unit tests."""

    def __init__(self, mem: bytearray, table, loaded: bool,
                 shared_built: bool = True):
        self.mem = mem
        self.table = table
        self.loaded = loaded
        self.shared_built = shared_built
        self.enabled = False
        self.shared_mode = False
        self.pasid = 0
        self.vmid = 0
        self.context = 0
        self.tlb = []
        self.pwc = []
        self.flushes = {"all": 0, "asid": 0, "vmid": 0, "va": 0,
                        "invalidated": 0}
        self.stats = {"requests": 0, "hits": 0, "misses": 0, "walks": 0,
                      "faults": 0, "fault_mcu": 0}
        self.last_fault = None

    # -- programming -----------------------------------------------------
    def write_ctl(self, wdata: int):
        code, enable, shared = decode_iommu_ctl(wdata, self.shared_built)
        if code:
            self._fault(code, 0, 0, False, shared=False)
            return code
        self.enabled = enable
        if shared != self.shared_mode:
            self.shared_mode = shared
            if shared:
                self.flush_all()
        return 0

    def write_pasid(self, wdata: int):
        code, pasid, vmid = decode_iommu_pasid(wdata, self.shared_built)
        if code:
            self._fault(code, 0, self.pasid, False, shared=False)
            return code
        self.pasid, self.vmid = pasid, vmid
        return 0

    def reload_table(self, table_pa: int, table_size: int):
        self.table = parse_pasid_table(self.mem, table_pa, table_size)
        self.loaded = True
        # A completed reload pulses a flush-all.
        self.flush_all()

    # -- invalidation ----------------------------------------------------
    def _matches_scope(self, e, *, asid=None, vmid=None, va_range=None):
        if e["global"]:
            return False
        if asid is not None and e["asid"] != asid:
            return False
        if vmid is not None and e["vmid"] != vmid:
            return False
        if va_range is not None:
            start, pages = va_range
            if e["va"] < start or e["va"] >= start + pages * PAGE_SIZE:
                return False
        return True

    def _kill(self, *, asid=None, vmid=None, va_range=None, all_=False):
        def match(e):
            if all_:
                return True
            return self._matches_scope(e, asid=asid, vmid=vmid,
                                       va_range=va_range)
        before = len(self.tlb) + len(self.pwc)
        self.tlb = [e for e in self.tlb if not match(e)]
        if all_ or asid is not None or vmid is not None:
            # PWC entries are keyed by (ASID, VMID, PTE PA); a VA-range
            # invalidation conservatively drops matching (ASID, VMID) PWC.
            def pmatch(e):
                if all_:
                    return True
                if e["global"]:
                    return False
                if asid is not None and e["asid"] != asid:
                    return False
                if vmid is not None and e["vmid"] != vmid:
                    return False
                return True
            self.pwc = [e for e in self.pwc if not pmatch(e)]
        self.flushes["invalidated"] += before - (len(self.tlb) + len(self.pwc))

    def flush_all(self):
        self.flushes["all"] += 1
        self._kill(all_=True)

    def flush_asid(self, asid: int):
        self.flushes["asid"] += 1
        self._kill(asid=asid & 0x1FF)

    def flush_vmid(self, vmid: int):
        self.flushes["vmid"] += 1
        self._kill(vmid=vmid & 0xFF)

    def flush_va(self, asid: int, vmid: int, va: int, pages: int):
        self.flushes["va"] += 1
        self._kill(asid=asid & 0x1FF, vmid=vmid & 0xFF,
                   va_range=(va, pages))

    def _fault(self, code, addr, pasid, write, *, context=None, vmid=None,
               asid=None, shared=True):
        self.stats["faults"] += 1
        if shared:
            self.stats["fault_mcu"] += 1
        self.last_fault = {
            "valid": True, "code": code, "addr": addr & PA_MASK,
            "write": int(bool(write)), "exec": 0,
            "asid": self.pasid if asid is None else asid,
            "vmid": self.vmid if vmid is None else vmid,
            "engine": ENGINE_MCU,
            "context": self.context if context is None else context,
            "pasid": self.pasid if pasid is None else pasid,
        }

    # -- translation -----------------------------------------------------
    def _ctx_valid(self, pasid: int) -> bool:
        return (self.loaded and 0 <= pasid < N_PASID and
                pasid < len(self.table) and self.table[pasid][1])

    def translate(self, iova: int, write: bool = False, *, pasid=None,
                  vmid=None, context=None, overflow: bool = False):
        """Translate one MCU aperture request.

        Returns ``(paddr, fault, code)`` and updates the shared stats/fault
        record. Legacy private mode bypasses this class's shared TLB, but the
        permission/root result is identical for the same PASID table; this
        model focuses on the opt-in shared path.
        """
        if pasid is None:
            pasid = self.pasid
        if vmid is None:
            vmid = self.vmid
        if context is None:
            context = self.context
        iova &= PA_MASK
        self.stats["requests"] += 1
        if not self.enabled:
            return iova, 0, FAULT_NONE
        if not self._ctx_valid(pasid):
            self._fault(FAULT_PASID, iova, pasid, write, vmid=vmid,
                        context=context, asid=pasid)
            return 0, 1, FAULT_PASID
        if self.shared_mode and not self.shared_built:
            self._fault(FAULT_UNSUPPORTED_MODE, iova, pasid, write,
                        vmid=vmid, context=context, asid=pasid)
            return 0, 1, FAULT_UNSUPPORTED_MODE
        if self.shared_mode and overflow:
            self._fault(FAULT_APERTURE_WIDTH, iova, pasid, write, vmid=vmid,
                        context=context, asid=pasid)
            return 0, 1, FAULT_APERTURE_WIDTH

        # Shared TLB lookup keyed by ASID/VMID/VA and global leaves.
        hit = None
        if self.shared_mode:
            for e in self.tlb:
                if (e["global"] or (e["asid"] == pasid and
                                    e["vmid"] == vmid)) and e["va"] == iova:
                    hit = e
                    break
        if hit is not None:
            self.stats["hits"] += 1
            p_w = hit["perm"]["w"]
            p_r = hit["perm"]["r"]
            p_x = hit["perm"]["x"]
            p_a = hit["perm"]["a"]
            p_d = hit["perm"]["d"]
            if write and not p_w:
                code = FAULT_PERMISSION
            elif not write and not p_r and not p_x:  # MXR=1 allows X reads
                code = FAULT_PERMISSION
            elif not p_a or (write and not p_d):
                code = FAULT_AD
            else:
                code = FAULT_NONE
            if code:
                self._fault(code, iova, pasid, write, vmid=vmid,
                            context=context, asid=pasid)
                return 0, 1, code
            return hit["paddr"] + (iova & 0xFFF), 0, FAULT_NONE

        if self.shared_mode:
            self.stats["misses"] += 1
        satp = make_satp(self.table[pasid][0], mode=8, asid=pasid)
        paddr, fault, code = translate(
            self.mem, satp, True, iova, write=write, exec_=False,
            user=False, sum=True, mxr=True)
        if self.shared_mode:
            self.stats["walks"] += 1
        if fault:
            self._fault(code, iova, pasid, write, vmid=vmid,
                        context=context, asid=pasid)
            return 0, 1, code
        if self.shared_mode:
            # Recover leaf permission bits from the walked page table by
            # asking the independent model for the leaf PTE.
            leaf = _find_leaf(self.mem, self.table[pasid][0], iova)
            self.tlb.append({
                "va": iova & ~0xFFF, "paddr": paddr & ~0xFFF,
                "asid": pasid, "vmid": vmid, "global": leaf["global"],
                "perm": leaf["perm"],
            })
        return paddr, 0, FAULT_NONE


def _find_leaf(mem, root_pa: int, va: int):
    table = root_pa
    global_ = False
    for level in (2, 1, 0):
        vpn = (va >> (12 + 9 * level)) & 0x1FF
        pte = read_pte(mem, table + 8 * vpn)
        fields = {
            "v": bool(pte & 1), "r": bool(pte & 2), "w": bool(pte & 4),
            "x": bool(pte & 8), "u": bool(pte & 0x10), "g": bool(pte & 0x20),
            "a": bool(pte & 0x40), "d": bool(pte & 0x80),
        }
        global_ = global_ or fields["g"]
        if fields["r"] or fields["x"]:
            return {"global": global_, "perm": fields}
        table = ((pte >> 10) & ((1 << 28) - 1)) << 12
    raise AssertionError("no leaf found")


class McuSharedModelTests(unittest.TestCase):
    MEM_BYTES = 0x40000

    def setUp(self):
        self.mem = bytearray(self.MEM_BYTES)
        self.table_pa = 0x1000
        self.root0 = 0x2000
        self.root1 = 0x3000
        self.root2 = 0x4000
        self.b0 = PageTableBuilder(self.mem, self.root0, 0x5000)
        self.b1 = PageTableBuilder(self.mem, self.root1, 0x8000)
        self.b2 = PageTableBuilder(self.mem, self.root2, 0xB000)
        write_pasid_table(self.mem, self.table_pa,
                          [(self.root0, True), (self.root1, True)])
        table = parse_pasid_table(self.mem, self.table_pa, 8)
        self.model = SharedTlbModel(self.mem, table, loaded=True)
        self.model.write_ctl(CTL_ENABLE | CTL_SHARED)
        self.model.write_pasid(0 | (0x10 << 3))

    def test_config_validation(self):
        validate_config(False, False, False)
        validate_config(True, True, True)
        with self.assertRaises(ValueError):
            validate_config(True, False, True)
        with self.assertRaises(ValueError):
            validate_config(False, True, False)

    def test_control_decode_rejects_unsupported_and_reserved(self):
        code, en, sh = decode_iommu_ctl(CTL_ENABLE, shared_built=False)
        self.assertEqual((code, en, sh), (0, True, False))
        self.assertEqual(decode_iommu_ctl(CTL_ENABLE | CTL_SHARED,
                                          shared_built=False)[0],
                         FAULT_UNSUPPORTED_MODE)
        self.assertEqual(decode_iommu_ctl(0x7, shared_built=True)[0],
                         FAULT_UNSUPPORTED_MODE)
        code, p, v = decode_iommu_pasid((0xAB << 3) | 5, shared_built=True)
        self.assertEqual((code, p, v), (0, 5, 0xAB))
        self.assertEqual(decode_iommu_pasid(1 << 11, shared_built=True)[0],
                         FAULT_UNSUPPORTED_MODE)
        # Model retains state on a rejected CTL write.
        self.mem2 = bytearray(self.MEM_BYTES)
        m = SharedTlbModel(self.mem2, self.model.table, True)
        self.assertEqual(m.write_ctl(0x7), FAULT_UNSUPPORTED_MODE)
        self.assertFalse(m.enabled)
        self.assertEqual(m.write_ctl(CTL_ENABLE | CTL_SHARED,
                                     ), 0)
        self.assertTrue(m.enabled and m.shared_mode)
        before = (m.enabled, m.shared_mode)
        self.assertEqual(m.write_ctl(0x4), FAULT_UNSUPPORTED_MODE)
        self.assertEqual((m.enabled, m.shared_mode), before)
        self.assertEqual(m.last_fault["code"], FAULT_UNSUPPORTED_MODE)

    def test_mapped_remapped_unmapped_permission_and_device_policy(self):
        self.b0.map(0x4000, 0x20000, 4096)
        self.b0.map(0x5000, 0x21000, 4096, r=True, w=False)
        self.b0.map(0x6000, 0x22000, 4096, r=False, w=True, x=False)  # reserved W!R
        # X-only page readable by a device due to MXR=1.
        self.b0.map(0x7000, 0x23000, 4096, r=False, w=False, x=True)
        # U page readable in S-mode because SUM=1.
        self.b0.map(0x8000, 0x24000, 4096, r=True, w=False, u=True)
        # D=0 write faults A/D; read succeeds.
        self.b0.map(0x9000, 0x25000, 4096, d=False)
        # Unmapped L0 slot.
        self.assertTrue(self.model.translate(0x4000)[0] == 0x20000)
        self.assertEqual(self.model.translate(0x4000)[2], FAULT_NONE)
        self.assertEqual(self.model.translate(0x4000)[1], 0)
        # Remap under same root and flush-by-ASID.
        self.b0.map(0x4000, 0x26000, 4096)
        self.assertEqual(self.model.translate(0x4000)[0], 0x20000)
        self.model.flush_asid(0)
        self.assertEqual(self.model.translate(0x4000)[0], 0x26000)
        # Permission and policy cases.
        self.assertEqual(self.model.translate(0x5000, write=True)[1:3],
                         (1, FAULT_PERMISSION))
        self.assertEqual(self.model.translate(0x6000)[2],
                         FAULT_RESERVED)
        self.assertEqual(self.model.translate(0x7000)[0], 0x23000)
        self.assertEqual(self.model.translate(0x8000)[0], 0x24000)
        self.assertEqual(self.model.translate(0x9000)[0], 0x25000)
        self.assertEqual(self.model.translate(0x9000, write=True)[2],
                         FAULT_AD)
        self.assertEqual(self.model.translate(0xA000)[2],
                         FAULT_INVALID_PTE)

    def test_asid_vmid_tagging_and_cross_engine_share(self):
        self.b0.map(0x4000, 0x20000, 4096)
        self.b1.map(0x4000, 0x21000, 4096)
        # MCU fills an entry on ASID 1 / VMID 0x20.
        self.model.write_pasid((0x20 << 3) | 1)
        self.model.context = 7
        self.assertEqual(self.model.translate(0x4000)[0], 0x21000)
        self.assertEqual(self.model.stats["misses"], 1)
        # CP request with same tags hits the MCU-filled shared entry.
        e = self.model.tlb[-1]
        self.assertEqual((e["asid"], e["vmid"], e["va"]), (1, 0x20, 0x4000))
        self.model.stats["hits"] = 0
        self.assertEqual(self.model.translate(0x4000, pasid=1, vmid=0x20,
                                              context=0)[0], 0x21000)
        self.assertEqual(self.model.stats["hits"], 1)
        # Different VMID misses (same ASID/root/VA), as does different ASID.
        self.model.stats["misses"] = 0
        self.assertEqual(self.model.translate(0x4000, pasid=1, vmid=0x21)[0],
                         0x21000)
        self.assertEqual(self.model.stats["misses"], 1)
        self.model.stats["misses"] = 0
        self.assertEqual(self.model.translate(0x4000, pasid=0, vmid=0x10)[0],
                         0x20000)
        self.assertEqual(self.model.stats["misses"], 1)

    def test_global_leaf_and_flush_scopes(self):
        self.b0.map(0x4000, 0x20000, 4096, g=True)
        self.b1.map(0x4000, 0x21000, 4096)
        self.assertEqual(self.model.translate(0x4000)[0], 0x20000)
        # Different ASID/VMID hits the global leaf.
        self.assertEqual(self.model.translate(0x4000, pasid=1, vmid=0x20)[0],
                         0x20000)
        # Flush-by-ASID leaves global entry resident.
        self.model.flush_asid(1)
        self.assertEqual(self.model.stats["hits"], 1)
        self.assertEqual(self.model.translate(0x4000, pasid=1, vmid=0x20)[0],
                         0x20000)
        self.assertEqual(self.model.stats["hits"], 2)
        self.model.flush_vmid(0x10)
        self.assertEqual(self.model.translate(0x4000, pasid=1, vmid=0x20)[0],
                         0x20000)
        self.model.flush_all()
        self.model.stats["hits"] = 0
        self.model.stats["misses"] = 0
        self.assertEqual(self.model.translate(0x4000, pasid=1, vmid=0x20)[0],
                         0x21000)
        self.assertEqual(self.model.stats["misses"], 1)

    def test_va_range_and_root_reload_flush(self):
        self.b0.map(0x4000, 0x20000, 4096)
        self.b0.map(0x5000, 0x21000, 4096)
        self.b0.map(0x6000, 0x22000, 4096)
        self.model.translate(0x4000)
        self.model.translate(0x5000)
        self.model.translate(0x6000)
        self.model.flush_va(0, 0x10, 0x4000, 1)
        self.model.stats["hits"] = 0
        self.model.translate(0x5000)
        self.assertEqual(self.model.stats["hits"], 1)
        # Root change through table reload flushes all tags.
        self.b0.map(0x4000, 0x27000, 4096)
        write_pasid_table(self.mem, self.table_pa,
                          [(self.root2, True), (self.root1, True)])
        self.b2.map(0x4000, 0x28000, 4096)
        self.model.reload_table(self.table_pa, 8)
        self.assertEqual(self.model.translate(0x4000)[0], 0x28000)
        self.assertEqual(self.model.flushes["all"], 2)

    def test_overflow_and_noncanonical_address_widths(self):
        self.b0.map(0x1000, 0x20000, 4096)
        iova, overflow = aperture_iova(0xFFFFFFFF00, 0x200)
        self.assertEqual((iova, overflow), (0x100, True))
        paddr, fault, code = self.model.translate(iova, overflow=overflow)
        self.assertEqual((paddr, fault, code),
                         (0, 1, FAULT_APERTURE_WIDTH))
        self.assertEqual(self.model.last_fault["engine"], ENGINE_MCU)
        # Bit 39 set is a 40-bit IOVA outside canonical Sv39 -> code 1.
        self.b0.map(0x1000, 0x20000, 4096)
        paddr, fault, code = self.model.translate(0x80_0000_1000)
        self.assertEqual((paddr, fault, code), (0, 1, FAULT_NONCANONICAL))
        # Bypass ignores overflow and returns the low 40-bit IOVA verbatim.
        self.model.enabled = False
        paddr, fault, code = self.model.translate(0x100, overflow=True)
        self.assertEqual((paddr, fault, code), (0x100, 0, FAULT_NONE))

    def test_fault_attribution_tags_and_clear(self):
        self.b0.map(0x4000, 0x20000, 4096, r=True, w=False)
        self.model.write_pasid((0x44 << 3) | 0)
        self.model.context = 0x17
        self.model.write_ctl(CTL_ENABLE | CTL_SHARED)
        self.model.translate(0x4000, write=True)
        lf = self.model.last_fault
        self.assertEqual(lf["code"], FAULT_PERMISSION)
        self.assertEqual(lf["addr"], 0x4000)
        self.assertEqual(lf["write"], 1)
        self.assertEqual(lf["engine"], ENGINE_MCU)
        self.assertEqual(lf["context"], 0x17)
        self.assertEqual(lf["vmid"], 0x44)
        self.assertEqual(lf["asid"], 0)
        self.assertEqual(self.model.stats["fault_mcu"], 1)

    def test_seeded_random_against_independent_walk(self):
        rng = random.Random(0x4D4355494F)
        for i in range(8):
            self.b0.map(i * 0x1000, 0x20000 + i * 0x1000, 4096,
                        r=True, w=(i % 2 == 0), x=False)
        self.b1.map(0x0000, 0x28000, 4096, r=True, w=True)
        self.b1.map(0x1000, 0x29000, 4096, r=True, w=False)
        for _ in range(80):
            pasid = rng.choice([0, 0, 1, 7])
            vmid = rng.choice([0x10, 0x20, 0x55])
            off = rng.choice([rng.randrange(0, 8) * 0x1000 +
                              rng.randrange(0, 0x1000),
                              rng.randrange(0, 2) * 0x1000 +
                              rng.randrange(0, 0x1000),
                              rng.getrandbits(20),
                              0x1F000 + rng.randrange(0, 0x1000)])
            write = rng.random() < 0.35
            paddr, fault, code = self.model.translate(
                off, write=write, pasid=pasid, vmid=vmid)
            if pasid not in (0, 1):
                self.assertEqual((fault, code), (1, FAULT_PASID))
                continue
            satp = make_satp(self.model.table[pasid][0], 8, pasid)
            exp_pa, exp_f, exp_c = translate(
                self.mem, satp, True, off, write=write, exec_=False,
                user=False, sum=True, mxr=True)
            self.assertEqual(fault, exp_f, hex(off))
            self.assertEqual(code, exp_c, hex(off))
            if not fault:
                self.assertEqual(paddr, exp_pa, hex(off))


if __name__ == "__main__":
    unittest.main()
