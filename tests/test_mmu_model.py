"""Independent reference model for the Aurora MMU (Sv39-compatible).

This module re-implements the translation contract from scratch in Python
(standard library only). It is used by the unit tests here and by the
standalone Verilator differential runner (``tests/mmu/run_mmu.py``). It does
not import or parse the RTL.

Contract reproduced here (see ``hw/src/main/scala/aurora/MMU.scala`` and
``docs/mmu-integration.md``):

* 39-bit virtual address in a 64-bit container: bits 63:39 must replicate
  bit 38 (canonical). VPN = 9+9+9 bits at virtual address bits 38:30, 29:21,
  20:12; the page offset is 12 bits.
* 40-bit physical address. Leaf PPN = PTE[37:10] (28 bits); PTE[53:38] must
  be zero.
* 8-byte little-endian PTEs, 512-entry 4 KiB-aligned tables, ``V R W X U G A
  D RSW PPN``. A leaf at level 2 is 1 GiB, at level 1 2 MiB, at level 0
  4 KiB. Superpage leaves need their low PPN bits zero (PTE[18:10] for 2 MiB,
  PTE[27:10] for 1 GiB). A non-leaf at level 0 is reserved.
* ``W=1,R=0`` is reserved.
* ``satp[59:44]`` is the 9-bit ASID. Translation itself does not depend on it
  (the root PPN selects the address space); the RTL uses it to tag the TLB and
  page-walk cache and to implement flush-by-ASID. A leaf with ``G=1`` (or a
  leaf below a non-leaf with ``G=1``) is global and matches every ASID.
* ``U`` is enforced against the requester's privilege: U-mode (``user=True``)
  may only use U pages; S-mode may only execute S pages and may load/store U
  pages only when ``sum=True``. ``mxr=True`` lets a load read an X-only page.
* ``A`` is required for every access and ``D`` for writes. The implemented
  hardware policy is **fault and software-manage**: the walker never writes a
  PTE, it faults with code 7; software sets A/D, shoots the ASID down and
  retries. The RTL and this model agree on that policy.
* Translation is active when ``enable`` is set and ``satp`` MODE (bits
  63:60) is 8. MODE 0 and ``enable=0`` bypass with ``PA = VA[39:0]``. Other
  modes fault; MODE 8 with ``satp[43:28] != 0`` (root PPN outside the
  implemented 28-bit PPN / 40-bit physical space) faults.

Fault codes (``MmuResp.faultCode``; integration maps any non-zero code to the
ISA-level page fault 3)::

    0 none            4 reserved encoding       8 privilege (U/S mismatch)
    1 non-canonical   5 misaligned superpage
    2 invalid PTE     6 bad/unsupported satp
    3 permission      7 A/D bit not set

Run from the repository root::

    python3 -m unittest tests.test_mmu_model
"""

from __future__ import annotations

import unittest

# ---------------------------------------------------------------------------
# Constants (must match object MMU in hw/src/main/scala/aurora/MMU.scala)
# ---------------------------------------------------------------------------

PA_BITS = 40
VA_BITS = 39
PAGE_SHIFT = 12
PAGE_SIZE = 1 << PAGE_SHIFT
VPN_BITS = 27
PPN_BITS = 28
ASID_BITS = 9
ASID_MASK = (1 << ASID_BITS) - 1
PPN_MASK = (1 << PPN_BITS) - 1
PA_MASK = (1 << PA_BITS) - 1
VA_MASK = (1 << VA_BITS) - 1

SIZE_4K = 0
SIZE_2M = 1
SIZE_1G = 2

SIZE_BYTES = {SIZE_4K: 4096, SIZE_2M: 2 * 1024 * 1024, SIZE_1G: 1 << 30}
LEVEL_OF_SIZE = {4096: SIZE_4K, 2 * 1024 * 1024: SIZE_2M, 1 << 30: SIZE_1G}

FAULT_NONE = 0
FAULT_NONCANONICAL = 1
FAULT_INVALID_PTE = 2
FAULT_PERMISSION = 3
FAULT_RESERVED = 4
FAULT_MISALIGNED = 5
FAULT_BAD_SATP = 6
FAULT_AD = 7
FAULT_PRIVILEGE = 8

FAULT_NAMES = {
    FAULT_NONE: "none",
    FAULT_NONCANONICAL: "non-canonical",
    FAULT_INVALID_PTE: "invalid PTE",
    FAULT_PERMISSION: "permission",
    FAULT_RESERVED: "reserved",
    FAULT_MISALIGNED: "misaligned superpage",
    FAULT_BAD_SATP: "bad satp",
    FAULT_AD: "A/D bit not set",
    FAULT_PRIVILEGE: "privilege",
}


# ---------------------------------------------------------------------------
# PTE and satp helpers
# ---------------------------------------------------------------------------

def make_pte(ppn: int, *, r: bool = False, w: bool = False, x: bool = False,
             u: bool = False, g: bool = False, a: bool = True, d: bool = True,
             v: bool = True, rsw: int = 0) -> int:
    """Encode one Sv39 PTE (little-endian integer)."""
    pte = 0
    pte |= 1 if v else 0
    pte |= (1 if r else 0) << 1
    pte |= (1 if w else 0) << 2
    pte |= (1 if x else 0) << 3
    pte |= (1 if u else 0) << 4
    pte |= (1 if g else 0) << 5
    pte |= (1 if a else 0) << 6
    pte |= (1 if d else 0) << 7
    pte |= (rsw & 0x3) << 8
    pte |= (ppn & PPN_MASK) << 10
    return pte


def pte_fields(pte: int) -> dict:
    return {
        "v": (pte >> 0) & 1,
        "r": (pte >> 1) & 1,
        "w": (pte >> 2) & 1,
        "x": (pte >> 3) & 1,
        "u": (pte >> 4) & 1,
        "g": (pte >> 5) & 1,
        "a": (pte >> 6) & 1,
        "d": (pte >> 7) & 1,
        "rsw": (pte >> 8) & 0x3,
        "ppn": (pte >> 10) & PPN_MASK,
    }


def make_satp(root_pa: int, mode: int = 8, asid: int = 0) -> int:
    assert root_pa % PAGE_SIZE == 0, "root must be 4 KiB aligned"
    assert 0 <= root_pa <= PA_MASK
    assert 0 <= asid <= ASID_MASK, "ASID is 9 bits"
    return (((mode & 0xF) << 60) | ((asid & ASID_MASK) << 44) |
            ((root_pa >> PAGE_SHIFT) & ((1 << 44) - 1)))


def canonical_va(va39: int) -> int:
    """Sign-extend a 39-bit virtual address to its 64-bit container."""
    va39 &= VA_MASK
    if va39 & (1 << (VA_BITS - 1)):
        return va39 | (~VA_MASK & ((1 << 64) - 1))
    return va39


def is_canonical(vaddr: int) -> bool:
    vaddr &= (1 << 64) - 1
    upper = vaddr >> VA_BITS
    return upper == 0 or upper == ((1 << (64 - VA_BITS)) - 1)


def vpn(vaddr: int, level: int) -> int:
    return (vaddr >> (PAGE_SHIFT + 9 * level)) & 0x1FF


def read_pte(mem, addr: int) -> int:
    """Read an 8-byte little-endian PTE; out-of-range memory reads as zero."""
    if addr < 0 or addr + 8 > len(mem):
        return 0
    return int.from_bytes(mem[addr:addr + 8], "little")


def write_pte(mem, addr: int, pte: int) -> None:
    mem[addr:addr + 8] = (pte & ((1 << 64) - 1)).to_bytes(8, "little")


# ---------------------------------------------------------------------------
# Reference translation
# ---------------------------------------------------------------------------

def translate(mem, satp: int, enable: bool, vaddr: int,
              write: bool = False, exec_: bool = False, user: bool = False,
              sum: bool = False, mxr: bool = False):
    """Translate one access.

    Returns ``(paddr, fault, fault_code)``. ``paddr`` is zero on a fault.

    ``user`` selects U-mode (True) or S-mode (False); ``sum``/``mxr`` are the
    ``sstatus.SUM``/``sstatus.MXR`` bits. A/D are **not** updated: the policy
    is fault-and-software-manage, matching the RTL.
    """
    vaddr &= (1 << 64) - 1
    if not enable:
        return vaddr & PA_MASK, 0, FAULT_NONE

    mode = (satp >> 60) & 0xF
    if mode == 0:
        return vaddr & PA_MASK, 0, FAULT_NONE
    if mode != 8:
        return 0, 1, FAULT_BAD_SATP
    if (satp >> 28) & 0xFFFF:
        return 0, 1, FAULT_BAD_SATP
    if not is_canonical(vaddr):
        return 0, 1, FAULT_NONCANONICAL

    table = ((satp & ((1 << PPN_BITS) - 1)) << PAGE_SHIFT) & PA_MASK
    for level in (2, 1, 0):
        pte_addr = table + vpn(vaddr, level) * 8
        pte = read_pte(mem, pte_addr)
        f = pte_fields(pte)
        if not f["v"]:
            return 0, 1, FAULT_INVALID_PTE
        if f["w"] and not f["r"]:
            return 0, 1, FAULT_RESERVED
        if (pte >> 38) & 0xFFFF:
            return 0, 1, FAULT_RESERVED
        leaf = f["r"] or f["x"]
        if leaf:
            if level == 1 and ((pte >> 10) & 0x1FF):
                return 0, 1, FAULT_MISALIGNED
            if level == 2 and ((pte >> 10) & 0x3FFFF):
                return 0, 1, FAULT_MISALIGNED
            # Privilege: U-mode may only use U pages; S-mode may only execute
            # S pages and may only load/store U pages with SUM set.
            if user:
                if not f["u"]:
                    return 0, 1, FAULT_PRIVILEGE
            elif f["u"] and (exec_ or not sum):
                return 0, 1, FAULT_PRIVILEGE
            load_ok = f["r"] or (mxr and f["x"])
            if exec_ and not f["x"]:
                return 0, 1, FAULT_PERMISSION
            if write and not f["w"]:
                return 0, 1, FAULT_PERMISSION
            if not write and not exec_ and not load_ok:
                return 0, 1, FAULT_PERMISSION
            if not f["a"]:
                return 0, 1, FAULT_AD
            if write and not f["d"]:
                return 0, 1, FAULT_AD
            page = SIZE_BYTES[level]
            paddr = ((pte >> 10) & PPN_MASK) << PAGE_SHIFT
            paddr |= vaddr & (page - 1)
            return paddr & PA_MASK, 0, FAULT_NONE
        if level == 0:
            return 0, 1, FAULT_RESERVED
        table = ((pte >> 10) & PPN_MASK) << PAGE_SHIFT

    return 0, 1, FAULT_RESERVED


# ---------------------------------------------------------------------------
# Page-table builder (shared with tests/mmu/run_mmu.py)
# ---------------------------------------------------------------------------

class PageTableBuilder:
    """Builds 512-entry Sv39 page tables in a bytearray physical image.

    ``alloc_start`` must be above everything else that owns physical memory.
    Tables are allocated on demand; mappings can be mixed page sizes as long
    as their VA ranges do not overlap.
    """

    def __init__(self, mem, root_pa: int, alloc_start: int):
        assert root_pa % PAGE_SIZE == 0
        assert alloc_start % PAGE_SIZE == 0
        self.mem = mem
        self.root = root_pa
        self.next_free = alloc_start
        self._zero_table(root_pa)

    def _zero_table(self, pa: int) -> None:
        self.mem[pa:pa + PAGE_SIZE] = b"\x00" * PAGE_SIZE

    def alloc_table(self) -> int:
        pa = self.next_free
        self.next_free += PAGE_SIZE
        if self.next_free > len(self.mem):
            raise ValueError("page tables do not fit in the physical image")
        self._zero_table(pa)
        return pa

    def _ensure_child(self, table_pa: int, index: int) -> int:
        addr = table_pa + index * 8
        pte = read_pte(self.mem, addr)
        if not (pte & 1):
            child = self.alloc_table()
            write_pte(self.mem, addr, make_pte(child >> PAGE_SHIFT, a=False, d=False))
            return child
        if ((pte >> 1) & 0x7) == 0:
            return ((pte >> 10) & PPN_MASK) << PAGE_SHIFT
        raise ValueError("mapping overlaps an existing leaf")

    def map(self, vaddr: int, paddr: int, size: int = PAGE_SIZE, *,
            r: bool = True, w: bool = True, x: bool = False, u: bool = False,
            g: bool = False, a: bool = True, d: bool = True,
            v: bool = True) -> int:
        """Map one naturally aligned page; returns the leaf PTE address."""
        assert vaddr % size == 0, "virtual address must be page aligned"
        assert paddr % size == 0, "physical address must be superpage aligned"
        assert size in LEVEL_OF_SIZE, "size must be 4 KiB, 2 MiB or 1 GiB"
        level = LEVEL_OF_SIZE[size]
        vaddr &= VA_MASK
        assert vaddr % size == 0
        table = self.root
        for lvl in range(2, level, -1):
            table = self._ensure_child(table, vpn(vaddr, lvl))
        addr = table + vpn(vaddr, level) * 8
        write_pte(self.mem, addr,
                  make_pte(paddr >> PAGE_SHIFT, r=r, w=w, x=x, u=u, g=g,
                           a=a, d=d, v=v))
        return addr

    def leaf_pte_addr(self, vaddr: int) -> int:
        """Return the PTE address a walk reaches for this VA (no allocation)."""
        vaddr &= VA_MASK
        table = self.root
        for lvl in (2, 1, 0):
            addr = table + vpn(vaddr, lvl) * 8
            pte = read_pte(self.mem, addr)
            if lvl == 0 or ((pte >> 1) & 0x7) != 0 or not (pte & 1):
                return addr
            table = ((pte >> 10) & PPN_MASK) << PAGE_SHIFT
        raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Unit tests for the reference model itself
# ---------------------------------------------------------------------------

class MmuModelTestBase(unittest.TestCase):
    MEM_BYTES = 0x20000  # 128 KiB: enough for a root + two levels of tables

    def setUp(self):
        self.mem = bytearray(self.MEM_BYTES)
        self.root = 0x1000
        self.builder = PageTableBuilder(self.mem, self.root, 0x2000)
        self.satp = make_satp(self.root)

    def check(self, vaddr, paddr=None, fault=0, code=FAULT_NONE,
              write=False, exec_=False, user=False, sum=False, mxr=False):
        got = translate(self.mem, self.satp, True, vaddr, write=write,
                        exec_=exec_, user=user, sum=sum, mxr=mxr)
        if fault:
            self.assertEqual(got[1], 1, f"expected fault {code}, got {got}")
            self.assertEqual(got[2], code, f"expected code {code}, got {got}")
        else:
            self.assertEqual(got, (paddr, 0, FAULT_NONE))


class PteEncodingTests(unittest.TestCase):
    def test_pte_layout(self):
        pte = make_pte(0x0ABCDE, r=True, w=True, x=False, u=True, g=True, a=True, d=True)
        f = pte_fields(pte)
        self.assertEqual(f["v"], 1)
        self.assertEqual(f["r"], 1)
        self.assertEqual(f["w"], 1)
        self.assertEqual(f["x"], 0)
        self.assertEqual(f["u"], 1)
        self.assertEqual(f["g"], 1)
        self.assertEqual(f["a"], 1)
        self.assertEqual(f["d"], 1)
        self.assertEqual(f["ppn"], 0x0ABCDE)
        self.assertEqual(pte & 0xFF, 0b11110111)

    def test_satp_layout(self):
        satp = make_satp(0x12345000)
        self.assertEqual((satp >> 60) & 0xF, 8)
        self.assertEqual(satp & ((1 << 44) - 1), 0x12345)
        self.assertEqual((satp >> 44) & ASID_MASK, 0)
        satp = make_satp(0x12345000, asid=0x1AB)
        self.assertEqual((satp >> 60) & 0xF, 8)
        self.assertEqual((satp >> 44) & ASID_MASK, 0x1AB)
        self.assertEqual(satp & ((1 << 44) - 1), 0x12345)

    def test_canonical_sign_extension(self):
        self.assertTrue(is_canonical(0))
        self.assertTrue(is_canonical(0x0000007FFFFFFFFF))
        self.assertTrue(is_canonical(0xFFFFFF8000000000))
        self.assertFalse(is_canonical(1 << 39))
        self.assertFalse(is_canonical(0xFFFFFF0000000000))
        self.assertEqual(canonical_va(0x7FFFFFFF), 0x7FFFFFFF)
        self.assertEqual(canonical_va(0x7FFFFFFFFF), 0xFFFFFFFFFFFFFFFF)
        self.assertEqual(canonical_va(0x4000000000), 0xFFFFFFC000000000)


class TranslationTests(MmuModelTestBase):
    def test_identity_4k(self):
        self.builder.map(0x4000, 0x4000, 4096, r=True, w=True, x=True)
        self.check(0x4123, paddr=0x4123)
        self.check(0x4FFF, paddr=0x4FFF)

    def test_4k_offset(self):
        self.builder.map(0x00A000, 0x00123000)
        self.check(0x00AABC, paddr=0x00123ABC)

    def test_2m_leaf(self):
        self.builder.map(0x40000000, 0x00200000, 2 * 1024 * 1024, r=True, w=True, x=True)
        self.check(0x40012345, paddr=0x00212345)

    def test_1g_leaf(self):
        self.builder.map(0x80000000, 0x40000000, 1 << 30, r=True, w=True, x=True)
        self.check(0x81234567, paddr=0x41234567)

    def test_three_level_pointer_walk(self):
        # The root entry is a non-leaf at level 2, the level-1 entry is a
        # non-leaf, and the leaf is at level 0.
        self.builder.map(0x1234_5000, 0x0001_2000, 4096)
        self.check(0x1234_5678, paddr=0x0001_2678)

    def test_non_leaf_at_level_0_faults(self):
        # Build a valid two-level pointer chain, then make the level-0 PTE a
        # pointer (V=1, R=W=X=0) instead of a leaf.
        addr = self.builder.map(0x2000, 0x9000, 4096)
        write_pte(self.mem, addr, make_pte(0x1234, a=False, d=False))
        self.check(0x2000, fault=1, code=FAULT_RESERVED)

    def test_invalid_pte(self):
        addr = self.builder.map(0x3000, 0xA000, 4096)
        write_pte(self.mem, addr, make_pte(0xA, v=False))
        self.check(0x3000, fault=1, code=FAULT_INVALID_PTE)

    def test_invalid_root_pte(self):
        self.check(0x0000_0000, fault=1, code=FAULT_INVALID_PTE)

    def test_permission_read_only(self):
        self.builder.map(0x5000, 0xB000, 4096, r=True, w=False, x=False)
        self.check(0x5000, paddr=0xB000)
        self.check(0x5000, write=True, fault=1, code=FAULT_PERMISSION)
        self.check(0x5000, exec_=True, fault=1, code=FAULT_PERMISSION)

    def test_permission_exec_only(self):
        self.builder.map(0x6000, 0xC000, 4096, r=False, w=False, x=True)
        self.check(0x6000, exec_=True, paddr=0xC000)
        self.check(0x6000, fault=1, code=FAULT_PERMISSION)

    def test_exec_does_not_require_dirty_bit(self):
        # D is only required for stores; execute-only/read-execute leaves with
        # A=1, D=0 are legal fetch targets.
        self.builder.map(0x9000, 0x11000, 4096, r=True, w=False, x=True, d=False)
        self.check(0x9000, exec_=True, paddr=0x11000)

    def test_exec_superpages(self):
        self.builder.map(0x4000_0000, 0x0020_0000, 2 * 1024 * 1024,
                         r=True, w=False, x=True)
        self.builder.map(0x8000_0000, 0x4000_0000, 1 << 30,
                         r=True, w=False, x=True)
        self.check(0x4000_0000 + 0x1234, exec_=True,
                   paddr=0x0020_0000 + 0x1234)
        self.check(0x8000_0000 + 0x5678, exec_=True,
                   paddr=0x4000_0000 + 0x5678)

    def test_permission_write_requires_r(self):
        addr = self.builder.map(0x7000, 0xD000, 4096)
        write_pte(self.mem, addr, make_pte(0xD, r=False, w=True, x=False))
        self.check(0x7000, fault=1, code=FAULT_RESERVED)

    def test_a_d_bits(self):
        addr = self.builder.map(0x8000, 0xE000, 4096, a=False)
        self.check(0x8000, fault=1, code=FAULT_AD)
        write_pte(self.mem, addr, make_pte(0xE, r=True, w=True, a=True, d=False))
        self.check(0x8000, paddr=0xE000)
        self.check(0x8000, write=True, fault=1, code=FAULT_AD)

    def test_misaligned_2m_leaf(self):
        addr = self.builder.map(0x40000000, 0x00200000, 2 * 1024 * 1024)
        write_pte(self.mem, addr, read_pte(self.mem, addr) | (1 << 10))
        self.check(0x40000000, fault=1, code=FAULT_MISALIGNED)

    def test_misaligned_1g_leaf(self):
        addr = self.builder.map(0x80000000, 0x40000000, 1 << 30)
        write_pte(self.mem, addr, read_pte(self.mem, addr) | (1 << 10))
        self.check(0x80000000, fault=1, code=FAULT_MISALIGNED)

    def test_ppn_out_of_range(self):
        addr = self.builder.map(0x9000, 0xF000, 4096)
        write_pte(self.mem, addr, read_pte(self.mem, addr) | (1 << 38))
        self.check(0x9000, fault=1, code=FAULT_RESERVED)

    def test_noncanonical(self):
        self.builder.map(0xA000, 0x12000, 4096)
        self.check(0x0000_0000_0000_A000, paddr=0x12000)
        self.check(0x0000_0100_0000_A000, fault=1, code=FAULT_NONCANONICAL)
        # Negative (sign-extended) VA at the top of the 39-bit space.
        va = canonical_va(0x7FFF_FFFF_FF)
        self.assertEqual(va, 0xFFFF_FFFF_FFFF_FFFF)
        self.check(va, fault=1, code=FAULT_INVALID_PTE)

    def test_bad_satp(self):
        self.builder.map(0xB000, 0x13000, 4096)
        self.check(0xB000, paddr=0x13000)
        got = translate(self.mem, make_satp(self.root, mode=9), True, 0xB000)
        self.assertEqual(got, (0, 1, FAULT_BAD_SATP))
        got = translate(self.mem, make_satp(self.root) | (1 << 40), True, 0xB000)
        self.assertEqual(got, (0, 1, FAULT_BAD_SATP))

    def test_bare_modes(self):
        # enable=0: PA = VA[39:0] regardless of satp.
        self.assertEqual(translate(self.mem, self.satp, False, 0x1234_5678),
                         (0x1234_5678, 0, FAULT_NONE))
        # satp MODE 0: bare even with enable=1.
        self.assertEqual(translate(self.mem, self.satp & ~(0xF << 60), True, 0x1234_5678),
                         (0x1234_5678, 0, FAULT_NONE))

    def test_mixed_page_sizes(self):
        self.builder.map(0x0000_0000, 0x0000_0000, 4096)
        self.builder.map(0x4000_0000, 0x0020_0000, 2 * 1024 * 1024)
        self.builder.map(0x8000_0000, 0x4000_0000, 1 << 30)
        self.check(0x0000_0123, paddr=0x0000_0123)
        self.check(0x4012_3456, paddr=0x0032_3456)
        self.check(0x8123_4567, paddr=0x4123_4567)

    def test_megapage_and_small_page_in_same_1g_region(self):
        # 2 MiB leaf at VPN[2]=1, plus 4 KiB page in a different 2 MiB slot.
        self.builder.map(0x4000_0000, 0x0020_0000, 2 * 1024 * 1024)
        self.builder.map(0x4040_0000, 0x0040_0000, 4096)
        self.check(0x4000_0000, paddr=0x0020_0000)
        self.check(0x4012_3456, paddr=0x0032_3456)
        self.check(0x4040_0000, paddr=0x0040_0000)
        self.check(0x4040_0ABC, paddr=0x0040_0ABC)


class PrivilegeTests(MmuModelTestBase):
    """U/S privilege enforcement (MMU v2) plus the software-managed A/D policy."""

    def test_user_mode_supervisor_page(self):
        self.builder.map(0x5000, 0xB000, 4096, u=False)
        self.check(0x5000, user=True, fault=1, code=FAULT_PRIVILEGE)
        self.check(0x5000, write=True, user=True, fault=1, code=FAULT_PRIVILEGE)
        self.check(0x5000, exec_=True, user=True, fault=1, code=FAULT_PRIVILEGE)
        # Same page is fine in supervisor mode.
        self.check(0x5000, paddr=0xB000)
        self.check(0x5000, write=True, paddr=0xB000)

    def test_supervisor_user_page_without_sum(self):
        self.builder.map(0x6000, 0xC000, 4096, u=True)
        self.check(0x6000, fault=1, code=FAULT_PRIVILEGE)
        self.check(0x6000, write=True, fault=1, code=FAULT_PRIVILEGE)
        self.check(0x6000, exec_=True, fault=1, code=FAULT_PRIVILEGE)
        # SUM permits S-mode loads/stores but never execution of a U page.
        self.check(0x6000, paddr=0xC000, sum=True)
        self.check(0x6000, write=True, paddr=0xC000, sum=True)
        self.check(0x6000, exec_=True, sum=True, fault=1, code=FAULT_PRIVILEGE)

    def test_user_mode_permission_bits(self):
        self.builder.map(0x7000, 0xD000, 4096, r=True, w=False, x=False, u=True)
        self.check(0x7000, paddr=0xD000, user=True)
        self.check(0x7000, write=True, user=True, fault=1, code=FAULT_PERMISSION)
        self.check(0x7000, exec_=True, user=True, fault=1, code=FAULT_PERMISSION)

        self.builder.map(0x8000, 0xE000, 4096, r=False, w=False, x=True, u=True)
        self.check(0x8000, exec_=True, user=True, paddr=0xE000)
        self.check(0x8000, user=True, fault=1, code=FAULT_PERMISSION)
        # MXR lets a load read an execute-only page.
        self.check(0x8000, user=True, mxr=True, paddr=0xE000)

    def test_mxr_supervisor(self):
        self.builder.map(0xA000, 0x12000, 4096, r=False, w=False, x=True, u=True)
        self.check(0xA000, sum=True, fault=1, code=FAULT_PERMISSION)
        self.check(0xA000, sum=True, mxr=True, paddr=0x12000)
        self.check(0xA000, sum=True, mxr=True, write=True,
                   fault=1, code=FAULT_PERMISSION)

    def test_privilege_takes_precedence(self):
        # A U-page privilege mismatch is reported even when the access type
        # also mismatches R/W/X (S-mode load of an X-only U page, SUM=0).
        self.builder.map(0xB000, 0x13000, 4096, r=False, w=False, x=True, u=True)
        self.check(0xB000, fault=1, code=FAULT_PRIVILEGE)

    def test_ad_is_software_managed(self):
        # The implemented policy: the walker faults on A=0 (read) or D=0
        # (write) and never touches the PTE; software sets the bit and retries.
        addr = self.builder.map(0xC000, 0x14000, 4096, a=False, u=True)
        self.check(0xC000, user=True, fault=1, code=FAULT_AD)
        self.assertEqual(read_pte(self.mem, addr) & 0x40, 0)  # hardware wrote nothing
        write_pte(self.mem, addr, read_pte(self.mem, addr) | 0x40)
        self.check(0xC000, user=True, paddr=0x14000)

        addr = self.builder.map(0xD000, 0x15000, 4096, d=False, u=True)
        self.check(0xD000, user=True, paddr=0x15000)  # A=1, D=0 read is fine
        self.check(0xD000, write=True, user=True, fault=1, code=FAULT_AD)
        write_pte(self.mem, addr, read_pte(self.mem, addr) | 0x80)
        self.check(0xD000, write=True, user=True, paddr=0x15000)


class AsidTests(MmuModelTestBase):
    def test_asid_does_not_change_translation(self):
        # The root PPN selects the tables; the ASID only tags the RTL caches.
        self.builder.map(0x4000, 0x9000, 4096, u=True)
        for asid in (0, 1, 0x1AB, ASID_MASK):
            satp = make_satp(self.root, asid=asid)
            got = translate(self.mem, satp, True, 0x4000, user=True)
            self.assertEqual(got, (0x9000, 0, FAULT_NONE))

    def test_global_bit_encoding(self):
        pte = make_pte(0x123, g=True)
        self.assertEqual(pte_fields(pte)["g"], 1)
        pte = make_pte(0x123, g=False)
        self.assertEqual(pte_fields(pte)["g"], 0)


if __name__ == "__main__":
    unittest.main()
