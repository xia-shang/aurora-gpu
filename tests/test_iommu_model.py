"""Independent reference model for the Aurora device IOMMU (G4.5).

The model reproduces the contract in
``hw/src/main/scala/aurora/DeviceIommu.scala`` and
``docs/mmu-integration.md`` §7, reusing the Sv39 leaf/walk model from
``tests/test_mmu_model.py``:

* A **PASID table** is one 64-byte line of eight 8-byte entries. Entry ``i``
  is valid when the low 32-bit word's bit 31 is set; its page-table root PPN is
  ``word0[27:0]``. ``tableSize`` entries are visible to translation. The table
  is loaded explicitly; before the load (or after a reload starts) every
  enabled request faults with code 9.
* When the IOMMU is disabled, ``PA = IOVA[39:0]`` (bring-up bypass).
* Otherwise the PASID selects the root and the translation is exactly Sv39
  with a synthetic ``satp`` (``MODE=8``, ``ASID=PASID``, ``PPN=root``).
  Device requests are supervisor accesses with ``SUM=1`` and ``MXR=1``; R/W/X
  and A/D are still enforced.
* A PASID outside the table or with ``valid=0`` faults with code 9. All other
  fault codes are the MMU v2 codes.
* The first fault after a clear is sticky and records the code, exact IOVA,
  PASID and access type. A later successful request does not clear it.

Run from the repository root::

    python3 -m unittest tests.test_iommu_model
"""

from __future__ import annotations

import unittest

from test_mmu_model import (
    FAULT_AD,
    FAULT_INVALID_PTE,
    FAULT_NONE,
    FAULT_NONCANONICAL,
    FAULT_PERMISSION,
    FAULT_RESERVED,
    PA_MASK,
    PAGE_SIZE,
    PPN_MASK,
    PageTableBuilder,
    make_pte,
    make_satp,
    read_pte,
    translate,
    write_pte,
)

PASID_BITS = 3
N_PASID = 1 << PASID_BITS
MAX_PASID = N_PASID

# MMU v2 codes 0..8 plus the device-context code.
FAULT_PASID = 9

TABLE_BYTES = 8 * N_PASID


def pasid_table_entry(root_pa: int, valid: bool = True) -> int:
    """Encode one 8-byte PASID-table entry as a little-endian integer."""
    assert root_pa % PAGE_SIZE == 0
    word0 = (1 << 31 if valid else 0) | ((root_pa >> 12) & PPN_MASK)
    return word0  # word1 (bits 63:32) is reserved


def write_pasid_table(mem, table_pa: int, entries) -> None:
    """Write up to eight ``(root_pa, valid)`` entries at a 64-byte-aligned PA."""
    assert table_pa % 64 == 0, "PASID table must be 64-byte aligned"
    for i in range(N_PASID):
        root, valid = entries[i] if i < len(entries) else (0, False)
        mem[table_pa + 8 * i:table_pa + 8 * i + 8] = \
            pasid_table_entry(root, valid).to_bytes(8, "little")


def parse_pasid_table(mem, table_pa: int, table_size: int):
    """Return ``[(root_pa, valid)]`` as the hardware sees the loaded table."""
    out = []
    for i in range(N_PASID):
        off = table_pa + 8 * i
        word0 = int.from_bytes(mem[off:off + 4], "little") if off + 4 <= len(mem) else 0
        valid = bool((word0 >> 31) & 1) and i < table_size
        out.append((((word0 & PPN_MASK) << 12) & PA_MASK, valid))
    return out


def translate_iommu(mem, table, loaded: bool, enable: bool, pasid: int,
                    iova: int, write: bool = False):
    """Translate one device access.

    ``table`` is the parsed table from :func:`parse_pasid_table`. Returns
    ``(paddr, fault, fault_code)``; ``paddr`` is zero on a fault.
    """
    iova &= (1 << 40) - 1
    if not enable:
        return iova, 0, FAULT_NONE
    if not loaded or pasid < 0 or pasid >= len(table) or not table[pasid][1]:
        return 0, 1, FAULT_PASID
    satp = make_satp(table[pasid][0], mode=8, asid=pasid)
    return translate(mem, satp, True, iova, write=write, exec_=False,
                     user=False, sum=True, mxr=True)


class IommuModelTestBase(unittest.TestCase):
    MEM_BYTES = 0x40000

    def setUp(self):
        self.mem = bytearray(self.MEM_BYTES)
        self.table_pa = 0x1000
        self.root0 = 0x2000
        self.root1 = 0x3000
        self.b0 = PageTableBuilder(self.mem, self.root0, 0x4000)
        self.b1 = PageTableBuilder(self.mem, self.root1, 0x6000)
        write_pasid_table(self.mem, self.table_pa,
                          [(self.root0, True), (self.root1, True)])
        self.table = parse_pasid_table(self.mem, self.table_pa, 8)

    def check(self, iova, paddr=None, fault=0, code=FAULT_NONE, pasid=0,
              write=False, loaded=True, enable=True):
        got = translate_iommu(self.mem, self.table, loaded, enable, pasid,
                              iova, write=write)
        if fault:
            self.assertEqual(got[1], 1, f"expected fault {code}, got {got}")
            self.assertEqual(got[2], code, f"expected code {code}, got {got}")
        else:
            self.assertEqual(got, (paddr, 0, FAULT_NONE),
                             f"iova=0x{iova:x} pasid={pasid} write={write}")


class PasidTableTests(IommuModelTestBase):
    def test_entry_layout(self):
        raw = pasid_table_entry(0x12345000)
        self.assertEqual(raw & 0x7FFFFFFF, 0x12345)
        self.assertEqual((raw >> 31) & 1, 1)
        raw = pasid_table_entry(0x12345000, valid=False)
        self.assertEqual((raw >> 31) & 1, 0)
        self.assertEqual(raw & 0x7FFFFFFF, 0x12345)

    def test_table_requires_load(self):
        self.b0.map(0x4000, 0x9000, 4096)
        self.check(0x4000, fault=1, code=FAULT_PASID, loaded=False)
        self.check(0x4000, paddr=0x9000, loaded=True)

    def test_invalid_and_out_of_range_pasid(self):
        self.b0.map(0x4000, 0x9000, 4096)
        self.check(0x4000, fault=1, code=FAULT_PASID, pasid=2)
        self.check(0x4000, fault=1, code=FAULT_PASID, pasid=7)
        # A table with a smaller programmed size hides the entry.
        table = parse_pasid_table(self.mem, self.table_pa, 1)
        got = translate_iommu(self.mem, table, True, True, 1, 0x4000)
        self.assertEqual(got, (0, 1, FAULT_PASID))

    def test_bypass(self):
        self.check(0x12345678, paddr=0x12345678, enable=False)
        self.check(0xFFFFFFFFFF, paddr=0xFFFFFFFFFF, enable=False)


class DeviceTranslationTests(IommuModelTestBase):
    def test_identity_2m_leaf(self):
        self.b0.map(0x0000_0000, 0x0000_0000, 2 * 1024 * 1024,
                    r=True, w=True, x=True)
        self.check(0x0000_0123, paddr=0x0000_0123)
        self.check(0x0012_3456, paddr=0x0012_3456)

    def test_remapped_4k_leaf(self):
        self.b0.map(0x0000_1000, 0x0002_0000, 4096)
        self.check(0x0000_1abc, paddr=0x0002_0abc)

    def test_pasid_isolation(self):
        self.b0.map(0x0000_1000, 0x0002_0000, 4096)
        self.b1.map(0x0000_1000, 0x0003_0000, 4096)
        self.check(0x0000_1000, paddr=0x0002_0000, pasid=0)
        self.check(0x0000_1000, paddr=0x0003_0000, pasid=1)

    def test_permission_and_mxr(self):
        self.b0.map(0x0000_2000, 0x0000_5000, 4096, r=True, w=False)
        self.b0.map(0x0000_3000, 0x0000_6000, 4096, r=False, w=False, x=True)
        self.check(0x0000_2000, paddr=0x0000_5000)
        self.check(0x0000_2000, write=True, fault=1, code=FAULT_PERMISSION)
        # A device load may read an execute-only page (MXR is on).
        self.check(0x0000_3000, paddr=0x0000_6000)

    def test_invalid_pte(self):
        addr = self.b0.map(0x0000_4000, 0x0000_7000, 4096)
        write_pte(self.mem, addr, make_pte(0x7, v=False))
        self.check(0x0000_4000, fault=1, code=FAULT_INVALID_PTE)

    def test_a_d_policy(self):
        self.b0.map(0x0000_5000, 0x0000_8000, 4096, a=False)
        self.check(0x0000_5000, fault=1, code=FAULT_AD)
        self.b0.map(0x0000_6000, 0x0000_9000, 4096, d=False)
        self.check(0x0000_6000, paddr=0x0000_9000)
        self.check(0x0000_6000, write=True, fault=1, code=FAULT_AD)
        # The walker never writes A/D.
        addr = self.b0.leaf_pte_addr(0x0000_5000)
        self.assertEqual(read_pte(self.mem, addr) & 0x40, 0)

    def test_noncanonical_iova(self):
        self.b0.map(0x0000_1000, 0x0000_2000, 4096)
        # The 40-bit IOVA container is zero-extended into Sv39: bit 39 set is
        # not a canonical 39-bit VA.
        self.check(0x80_0000_0000, fault=1, code=FAULT_NONCANONICAL)

    def test_reserved_pte(self):
        addr = self.b0.map(0x0000_7000, 0x0000_A000, 4096)
        write_pte(self.mem, addr, make_pte(0xA, r=False, w=True))
        self.check(0x0000_7000, fault=1, code=FAULT_RESERVED)


if __name__ == "__main__":
    unittest.main()
