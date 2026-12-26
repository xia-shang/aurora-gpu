#!/usr/bin/env python3
"""Independent model for the opt-in G6.6q.4b MMU-translated texture path.

This module is intentionally self-contained and does not import the RTL or the
existing emulator: it models the Sv39 walker/TLB/PWC with descriptor-provided
root/ASID/VMID tags, the 16-byte descriptor paging extension and the bounded
fixed-point texture-address/sampling contract used by tests/texmmu.  The
descriptor parser also validates the VK_EXT_sampler_filter_minmax reduction
bits (flags 16..17 when compare is disabled; bit 18 reserved).
"""
from __future__ import annotations

import math
import struct

PAGE = 4096
PA_BITS = 40
PA_MASK = (1 << PA_BITS) - 1
VA_BITS = 39
ASID_BITS = 9

FAULT_NONCANONICAL = 1
FAULT_INVALID_PTE = 2
FAULT_PERMISSION = 3
FAULT_RESERVED = 4
FAULT_MISALIGNED = 5
FAULT_BAD_SATP = 6
FAULT_AD = 7
FAULT_PRIVILEGE = 8

SIZE_4K = 0
SIZE_2M = 1
SIZE_1G = 2

EXT_MAGIC = 0x5445584D  # "TEXM"
FORMAT_MAX = 59


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_value(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def make_satp(root_pa: int, asid: int = 0, mode: int = 8) -> int:
    assert root_pa % PAGE == 0
    assert 0 <= asid < (1 << ASID_BITS)
    return (((mode & 0xF) << 60) | ((asid & 0x1FF) << 44) |
            ((root_pa >> 12) & ((1 << 28) - 1)))


def pte_leaf(pa: int, *, valid: bool = True, r: bool = True, w: bool = False,
             x: bool = False, user: bool = False, global_: bool = False,
             accessed: bool = True, dirty: bool = False) -> int:
    assert pa % PAGE == 0
    v = 0
    if valid:
        v |= 1
    if r:
        v |= 1 << 1
    if w:
        v |= 1 << 2
    if x:
        v |= 1 << 3
    if user:
        v |= 1 << 4
    if global_:
        v |= 1 << 5
    if accessed:
        v |= 1 << 6
    if dirty:
        v |= 1 << 7
    v |= ((pa >> 12) & ((1 << 28) - 1)) << 10
    return v


def pte_nonleaf(pa: int, *, global_: bool = False) -> int:
    assert pa % PAGE == 0
    v = 1 | (1 << 5 if global_ else 0)
    v |= ((pa >> 12) & ((1 << 28) - 1)) << 10
    return v


class PageTables:
    """Small Sv39 table builder with explicit leaf PTE addresses for patching."""

    def __init__(self, mem: bytearray, root_pa: int, alloc_pa: int):
        self.mem = mem
        self.root = root_pa
        self.next_pa = alloc_pa
        self.l1: dict[int, int] = {}
        self.l0: dict[tuple[int, int], int] = {}
        self.leaves: dict[int, int] = {}
        self._alloc_table(root_pa)

    def _alloc_table(self, pa: int) -> None:
        self.mem[pa:pa + PAGE] = b"\0" * PAGE

    def _new_table(self) -> int:
        pa = self.next_pa
        self.next_pa += PAGE
        self._alloc_table(pa)
        return pa

    def table_for_va(self, va: int) -> tuple[int, int, int]:
        vpn2 = (va >> 30) & 0x1FF
        vpn1 = (va >> 21) & 0x1FF
        vpn0 = (va >> 12) & 0x1FF
        if vpn2 not in self.l1:
            child = self._new_table()
            self.l1[vpn2] = child
            self._write_pte(self.root, vpn2, pte_nonleaf(child))
        l1pa = self.l1[vpn2]
        key = (vpn2, vpn1)
        if key not in self.l0:
            child = self._new_table()
            self.l0[key] = child
            self._write_pte(l1pa, vpn1, pte_nonleaf(child))
        l0pa = self.l0[key]
        return l0pa, vpn0, l0pa + vpn0 * 8

    def _write_pte(self, table_pa: int, idx: int, pte: int) -> None:
        off = table_pa + idx * 8
        struct.pack_into("<Q", self.mem, off, pte & 0xFFFFFFFFFFFFFFFF)

    def map(self, va: int, pa: int, **flags) -> None:
        assert va % PAGE == 0 and pa % PAGE == 0
        l0pa, vpn0, pte_addr = self.table_for_va(va)
        self._write_pte(l0pa, vpn0, pte_leaf(pa, **flags))
        self.leaves[va] = pte_addr

    def unmap(self, va: int) -> None:
        l0pa, vpn0, pte_addr = self.table_for_va(va)
        self._write_pte(l0pa, vpn0, 0)
        self.leaves[va] = pte_addr

    def patch(self, va: int, pa: int, **flags) -> None:
        self.map(va, pa, **flags)


def read_line(mem: bytearray, pa: int) -> bytes:
    if pa + 64 <= len(mem):
        return bytes(mem[pa:pa + 64])
    out = bytearray(64)
    for i in range(64):
        if pa + i < len(mem):
            out[i] = mem[pa + i]
    return bytes(out)


class TexMmu:
    """Independent Sv39 translation service with root/ASID/VMID-tagged TLB/PWC."""

    TLB_ENTRIES = 32
    PWC_ENTRIES = 8

    def __init__(self, mem: bytearray, tag_vmid: bool = True):
        self.mem = mem
        self.tag_vmid = tag_vmid
        self.tlb: list[dict] = []
        self.pwc: list[dict] = []
        self.tlb_hits = 0
        self.tlb_misses = 0
        self.walks = 0
        self.walk_lines = 0
        self.pwc_hits = 0
        self.faults = 0

    def flush(self) -> None:
        self.tlb.clear()
        self.pwc.clear()

    def flush_asid(self, asid: int) -> None:
        self.tlb = [e for e in self.tlb if not (not e["global"] and e["asid"] == asid)]
        self.pwc = [e for e in self.pwc if not (not e["global"] and e["asid"] == asid)]

    @staticmethod
    def _vpn_mask(size: int) -> int:
        return {SIZE_4K: 0x7FFFFFF, SIZE_2M: 0x7FFFE00,
                SIZE_1G: 0x7FC0000}[size]

    def _read_pte(self, pa: int) -> int:
        if pa + 8 > len(self.mem):
            return 0
        return struct.unpack_from("<Q", self.mem, pa)[0]

    def translate(self, vaddr: int, satp: int, enable: bool,
                  vmid: int = 0, *, write: bool = False, exec_: bool = False,
                  user: bool = False, sum_: bool = False,
                  mxr: bool = False) -> tuple[bool, int, int]:
        """Return (fault, paddr, code)."""
        if not enable:
            return False, vaddr & PA_MASK, 0
        mode = (satp >> 60) & 0xF
        if mode not in (0, 8) or ((satp >> 28) & 0xFFFF):
            self.faults += 1
            return True, 0, FAULT_BAD_SATP
        if mode == 0:
            return False, vaddr & PA_MASK, 0
        sign = (vaddr >> 38) & 1
        upper = (vaddr >> 39) & ((1 << 25) - 1)
        if upper not in ((0 if sign == 0 else (1 << 25) - 1),):
            self.faults += 1
            return True, 0, FAULT_NONCANONICAL
        asid = (satp >> 44) & 0x1FF
        root = satp & ((1 << 28) - 1)
        req_vpn = (vaddr >> 12) & 0x7FFFFFF

        # TLB lookup
        hit = None
        for e in self.tlb:
            m = self._vpn_mask(e["size"])
            tag_ok = e["global"] or (
                e["asid"] == asid and
                (not self.tag_vmid or (e["vmid"] == vmid and e["root"] == root)))
            if tag_ok and (e["vpn"] & m) == (req_vpn & m):
                hit = e
                break
        if hit is not None:
            self.tlb_hits += 1
            p_u = hit["u"]
            if user:
                priv_fault = not p_u
            else:
                priv_fault = p_u and (exec_ or not sum_)
            load_ok = hit["r"] or (mxr and hit["x"])
            perm_fault = ((exec_ and not hit["x"]) or
                          (write and not hit["w"]) or
                          (not exec_ and not write and not load_ok))
            ad_fault = (not hit["a"]) or (write and not hit["d"])
            if priv_fault:
                self.faults += 1
                return True, 0, FAULT_PRIVILEGE
            if perm_fault:
                self.faults += 1
                return True, 0, FAULT_PERMISSION
            if ad_fault:
                self.faults += 1
                return True, 0, FAULT_AD
            size = hit["size"]
            ppn = hit["ppn"]
            if size == SIZE_4K:
                pa = (ppn << 12) | (vaddr & 0xFFF)
            elif size == SIZE_2M:
                pa = ((ppn & ~0x1FF) << 12) | (vaddr & 0x1FFFFF)
            else:
                pa = ((ppn & ~0x3FFFF) << 12) | (vaddr & 0x3FFFFFFF)
            return False, pa & PA_MASK, 0

        self.tlb_misses += 1
        self.walks += 1
        level = 2
        table = root << 12
        vpn = req_vpn
        g_global = False
        while level >= 0:
            walk_vpn = (vpn >> (9 * level)) & 0x1FF
            pte_addr = table + walk_vpn * 8
            key_hit = None
            for e in self.pwc:
                tag_ok = e["global"] or (
                    e["asid"] == asid and
                    (not self.tag_vmid or (e["vmid"] == vmid and e["root"] == root)))
                if tag_ok and e["addr"] == pte_addr:
                    key_hit = e
                    break
            if key_hit is not None:
                pte = key_hit["pte"]
                self.pwc_hits += 1
            else:
                line = read_line(self.mem, pte_addr & ~63)
                self.walk_lines += 1
                pte = struct.unpack_from("<Q", line, pte_addr & 63)[0]
                if len(self.pwc) >= self.PWC_ENTRIES:
                    self.pwc.pop(0)
                self.pwc.append({
                    "addr": pte_addr, "pte": pte, "asid": asid,
                    "vmid": vmid, "root": root, "global": bool((pte >> 5) & 1),
                })
            v = pte & 1
            r = (pte >> 1) & 1
            w = (pte >> 2) & 1
            x = (pte >> 3) & 1
            u = (pte >> 4) & 1
            g = (pte >> 5) & 1
            a = (pte >> 6) & 1
            d = (pte >> 7) & 1
            leaf = r or x
            ppn = (pte >> 10) & ((1 << 28) - 1)
            ppn_out = (pte >> 38) & 0xFFFF
            if level == 1:
                misaligned = bool((pte >> 10) & 0x1FF)
            elif level == 2:
                misaligned = bool((pte >> 10) & 0x3FFFF)
            else:
                misaligned = False
            if not v:
                self.faults += 1
                return True, 0, FAULT_INVALID_PTE
            if w and not r:
                self.faults += 1
                return True, 0, FAULT_RESERVED
            if ppn_out:
                self.faults += 1
                return True, 0, FAULT_RESERVED
            if leaf:
                if misaligned:
                    self.faults += 1
                    return True, 0, FAULT_MISALIGNED
                priv_fault = (not u) if user else (bool(u) and (exec_ or not sum_))
                load_ok = bool(r) or (mxr and bool(x))
                perm_fault = ((exec_ and not x) or (write and not w) or
                              (not exec_ and not write and not load_ok))
                ad_fault = (not a) or (write and not d)
                if priv_fault:
                    self.faults += 1
                    return True, 0, FAULT_PRIVILEGE
                if perm_fault:
                    self.faults += 1
                    return True, 0, FAULT_PERMISSION
                if ad_fault:
                    self.faults += 1
                    return True, 0, FAULT_AD
                entry_global = g_global or bool(g)
                if len(self.tlb) >= self.TLB_ENTRIES:
                    self.tlb.pop(0)
                self.tlb.append({
                    "vpn": vpn, "ppn": ppn, "size": level,
                    "asid": asid, "vmid": vmid, "root": root,
                    "global": entry_global, "u": bool(u), "r": bool(r),
                    "w": bool(w), "x": bool(x), "a": bool(a), "d": bool(d),
                })
                if level == SIZE_4K:
                    pa = (ppn << 12) | (vaddr & 0xFFF)
                elif level == SIZE_2M:
                    pa = ((ppn & ~0x1FF) << 12) | (vaddr & 0x1FFFFF)
                else:
                    pa = ((ppn & ~0x3FFFF) << 12) | (vaddr & 0x3FFFFFFF)
                return False, pa & PA_MASK, 0
            if level == 0:
                self.faults += 1
                return True, 0, FAULT_RESERVED
            g_global = g_global or bool(g)
            table = ppn << 12
            level -= 1
        self.faults += 1
        return True, 0, FAULT_RESERVED


# ---------------------------------------------------------------------------
# Descriptor paging extension and bounded texture sampling contract
# ---------------------------------------------------------------------------

def pack_extension(root_pa: int, asid: int = 0, vmid: int = 0,
                   mode: int = 1) -> bytes:
    root_ppn = (root_pa >> 12) & ((1 << 28) - 1)
    ext0 = root_ppn
    ext1 = ((asid & 0x1FF) | ((vmid & 0xFF) << 9) | ((mode & 3) << 17))
    ext2 = EXT_MAGIC if mode == 1 else 0
    ext3 = 0
    return struct.pack("<IIII", ext0, ext1, ext2, ext3)


def make_descriptor(base: int, width: int, height: int, pitch: int,
                    *, filt: int = 0, wu: int = 0, wv: int = 0,
                    fmt: int = 0, mip_count: int = 0, mip_stride: int = 0,
                    flags: int = 0, layer_count: int = 0,
                    extension: bytes | None = None) -> bytes:
    mip_word = (mip_count & 0xFFFF) | ((layer_count & 0xFFFF) << 16)
    d = bytearray(64)
    struct.pack_into("<QIIIIIIIIII", d, 0, base & 0xFFFFFFFFFFFFFFFF,
                     width, height, pitch, filt, wu, wv, fmt, mip_word,
                     mip_stride, flags)
    if extension is not None:
        assert len(extension) == 16
        d[48:64] = extension
    else:
        d[48:64] = b"\0" * 16
    return bytes(d)


def parse_descriptor(raw: bytes, *, tex_mmu: bool = True,
                     enable: bool = True):
    """Parse/validate a 64-byte descriptor. Returns (ok, reason, dict)."""
    if len(raw) < 64:
        raw = bytes(raw) + b"\0" * (64 - len(raw))
    (base, width, height, pitch, filt, wu, wv, fmt, mip_word, mip_stride,
     flags) = struct.unpack_from("<QIIIIIIIIII", raw, 0)
    ext0, ext1, ext2, ext3 = struct.unpack_from("<IIII", raw, 48)
    mode = (ext1 >> 17) & 3
    asid = ext1 & 0x1FF
    vmid = (ext1 >> 9) & 0xFF
    root_ppn = ext0 & ((1 << 28) - 1)
    mips = 1 if (mip_word & 0xFFFF) <= 1 else (mip_word & 0xFFFF)
    layer_count = (mip_word >> 16) & 0xFFFF
    arrayed = bool((flags >> 7) & 1)
    cube = bool((flags >> 27) & 1)
    volume = bool((flags >> 28) & 1)
    raw_wrap_w = (flags >> 29) & 3
    mirror_clamp_w = (volume and bool((flags >> 31) & 1) and
                      raw_wrap_w == 2)
    wrap_w = 4 if mirror_clamp_w else raw_wrap_w
    compressed = (4 <= fmt <= 11) or (16 <= fmt <= 59)
    if width == 0 or height == 0 or width > 4096 or height > 4096:
        return False, "dimensions", {}
    if pitch < width * (1 if fmt in (12,) else 2 if fmt in (13, 14) else
                        4 if not compressed else 8):
        # Conservative; exact rowBytes checked below for RGBA8.
        if fmt in (0, 1, 2, 3) and pitch < width * 4:
            return False, "rowBytes", {}
    if filt > 1 or wu > 4 or wv > 4 or fmt > FORMAT_MAX:
        return False, "field-range", {}
    if (mip_word & 0xFFFF) > 13 or mips < 1:
        return False, "mips", {}
    if mip_stride != 0 and (mip_stride & 3) != 0:
        return False, "mipStride", {}
    if (not volume) and (((flags >> 28) & 0x7) != 0):
        return False, "reserved-flags", {}
    if volume and ((flags >> 31) & 1) and not mirror_clamp_w:
        return False, "reserved-w-mode", {}
    compare_flag = bool((flags >> 6) & 1)
    reduction = 0 if compare_flag else ((flags >> 16) & 0x3)
    if (not compare_flag) and (((flags >> 18) & 1) != 0 or reduction == 3):
        return False, "reduction", {}
    if cube and width != height:
        return False, "cube-nonsquare", {}
    if (not volume) and (not cube) and (not arrayed) and layer_count != 0:
        return False, "layerCount", {}
    ext_all_zero = (ext0 == 0 and ext1 == 0 and ext2 == 0 and ext3 == 0)
    translate = False
    if tex_mmu:
        if mode == 0:
            if not ext_all_zero:
                return False, "mode0-extension", {}
        elif mode == 1:
            if not enable:
                return False, "mmu-disabled", {}
            if (ext0 >> 28) != 0 or (ext1 >> 19) != 0 or ext3 != 0:
                return False, "extension-reserved", {}
            if ext2 != EXT_MAGIC:
                return False, "extension-magic", {}
            if compressed:
                return False, "compressed-translated", {}
            translate = True
        else:
            return False, "extension-mode", {}
    d = {
        "base": base, "width": width, "height": height, "pitch": pitch,
        "filter": filt, "wrap_u": wu, "wrap_v": wv, "format": fmt,
        "mips": mips, "mip_stride": mip_stride, "flags": flags,
        "reduction": reduction,
        "layer_count": layer_count, "arrayed": arrayed, "cube": cube,
        "volume": volume, "wrap_w": wrap_w, "compressed": compressed,
        "translate": translate,
        "root_ppn": root_ppn, "asid": asid, "vmid": vmid,
        "satp": make_satp(root_ppn << 12, asid) if translate else 0,
    }
    return True, "ok", d


def _q16_clamped(bits: int) -> int:
    nan = ((bits >> 23) & 0xFF) == 255 and (bits & 0x7FFFFF) != 0
    inf = ((bits >> 23) & 0xFF) == 255 and (bits & 0x7FFFFF) == 0
    sign = (bits >> 31) & 1
    if nan or sign:
        return 0
    if inf or bits > 0x3F800000:
        return 65536
    x = f32_value(bits)
    return max(0, min(65536, int(math.floor(x * 65536.0))))


def _q16_frac(bits: int) -> int:
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp == 255:
        return 0
    x = f32_value(bits)
    f = x - math.floor(x)
    return int(math.floor(f * 65536.0)) & 0xFFFF


def _q16_mirror(bits: int) -> int:
    exp = (bits >> 23) & 0xFF
    if exp == 255:
        return 0
    x = f32_value(bits)
    f = _q16_frac(bits)
    parity = int(math.floor(x)) & 1
    return (65536 - f) if parity else f


def coord_q16(bits: int, wrap: int) -> int:
    if wrap == 1:
        return _q16_frac(bits)
    if wrap == 2:
        return _q16_mirror(bits)
    if wrap == 4:
        # MIRROR_CLAMP_TO_EDGE: mirror once about zero (|x|), then clamp.
        return _q16_clamped(bits & 0x7FFFFFFF)
    return _q16_clamped(bits)


def _lod_q16(bits: int) -> int:
    exp = (bits >> 23) & 0xFF
    nan = exp == 255 and (bits & 0x7FFFFF) != 0
    sign = (bits >> 31) & 1
    if nan or sign:
        return 0
    if exp == 255 or bits >= 0x42000000:
        return 32 << 16
    x = f32_value(bits)
    return max(0, min(32 << 16, int(math.floor(x * 65536.0))))


def _outside01(bits: int) -> bool:
    exp = (bits >> 23) & 0xFF
    if exp == 255:
        return True
    x = f32_value(bits)
    return x < 0.0 or x > 1.0


def nearest_index(bits: int, dim: int, wrap: int) -> int:
    q = coord_q16(bits, wrap)
    idx = (q * dim) >> 16
    return max(0, min(dim - 1, idx))


def mip_level_from_lod(lod_bits: int, desc: dict) -> int:
    bias = ((desc["flags"] >> 8) & 0xFF)
    if bias >= 128:
        bias -= 256
    raw = _lod_q16(lod_bits) if lod_bits is not None else 0
    lod = raw + (bias << 12)
    max_mip = desc["mips"] - 1
    lod = max(0, min(max_mip << 16, lod))
    nearest = (lod + 0x8000) >> 16
    return max(0, min(max_mip, nearest))


def mip_level(desc: dict, level: int) -> tuple[int, int, int, int]:
    w = max(1, desc["width"] >> level)
    h = max(1, desc["height"] >> level)
    if level == 0:
        pitch = desc["pitch"]
    else:
        pitch = w * 4  # RGBA8 family used by translated tests
    size = pitch * h
    if desc["mip_stride"]:
        offset = level * desc["mip_stride"]
    else:
        offset = 0
        for j in range(level):
            wj = max(1, desc["width"] >> j)
            hj = max(1, desc["height"] >> j)
            pj = desc["pitch"] if j == 0 else wj * 4
            offset += pj * hj
    return w, h, pitch, offset


def _u8_to_f32_bits(v: int) -> int:
    return f32_bits(v / 255.0)


class TextureFault(Exception):
    def __init__(self, code: int, addr: int = 0, detailed: int = 0):
        super().__init__(f"texture fault code {code} detail {detailed}")
        self.code = code
        self.addr = addr
        self.detailed = detailed


def _fetch_texel(mem: bytearray, tlb: TexMmu | None, desc: dict,
                 byte_addr: int) -> tuple[int, int, int, int]:
    if desc["translate"]:
        assert tlb is not None
        fault, pa, code = tlb.translate(byte_addr & 0xFFFFFFFFFFFFFFFF,
                                        desc["satp"], True, desc["vmid"],
                                        sum_=True, mxr=False)
        if fault:
            raise TextureFault(3, byte_addr & 0xFFFFFFFFFFFFFFFF, code)
    else:
        pa = byte_addr & PA_MASK
    if pa + 4 > len(mem):
        return (0, 0, 0, 0)
    return tuple(mem[pa:pa + 4])


def sample_tex(mem: bytearray, tlb: TexMmu | None, desc: dict,
               u_bits: int, v_bits: int, *, op: str = "tex",
               x: int = 0, y: int = 0, lod_bits: int = 0):
    """Return raw RGBA8 bytes for TEX/TLD/TXL nearest (RGBA8 family).

    The nearest footprint is a single texel, so MIN/MAX reduction (bits 16..17
    when compare is disabled) returns the same texel as weighted average.
    """
    if desc["compressed"]:
        raise ValueError("model supports uncompressed RGBA8 family")
    if op in ("tex", "txl") and desc["filter"] != 0:
        raise ValueError("model supports nearest filtering")
    if op == "tld":
        if not (0 <= x < desc["width"] and 0 <= y < desc["height"]):
            raise TextureFault(3, 0, 0)
        lx, ly = x, y
        level = 0
    else:
        if desc["wrap_u"] == 3 and _outside01(u_bits):
            return (0, 0, 0, 0)
        if desc["wrap_v"] == 3 and _outside01(v_bits):
            return (0, 0, 0, 0)
        level = mip_level_from_lod(lod_bits if op == "txl" else 0, desc)
        w, h, _p, _off = mip_level(desc, level)
        lx = nearest_index(u_bits, w, desc["wrap_u"])
        ly = nearest_index(v_bits, h, desc["wrap_v"])
    w, h, pitch, off = mip_level(desc, level)
    if lx >= w or ly >= h:
        lx = max(0, min(w - 1, lx))
        ly = max(0, min(h - 1, ly))
    byte_addr = (desc["base"] + off + ly * pitch + lx * 4) & 0xFFFFFFFFFFFFFFFF
    return _fetch_texel(mem, tlb, desc, byte_addr)


def texel_byte_addr(desc: dict, u_bits: int, v_bits: int, *,
                    op: str = "tex", x: int = 0, y: int = 0,
                    lod_bits: int = 0) -> int:
    if op == "tld":
        lx, ly, level = x, y, 0
    else:
        level = mip_level_from_lod(lod_bits if op == "txl" else 0, desc)
        w, h, _p, _off = mip_level(desc, level)
        lx = nearest_index(u_bits, w, desc["wrap_u"])
        ly = nearest_index(v_bits, h, desc["wrap_v"])
    w, h, pitch, off = mip_level(desc, level)
    lx = max(0, min(w - 1, lx))
    ly = max(0, min(h - 1, ly))
    return (desc["base"] + off + ly * pitch + lx * 4) & 0xFFFFFFFFFFFFFFFF


def sample_words(mem: bytearray, tlb: TexMmu | None, desc: dict,
                 u_bits: int, v_bits: int, **kwargs) -> tuple[int, int, int, int]:
    r, g, b, a = sample_tex(mem, tlb, desc, u_bits, v_bits, **kwargs)
    return tuple(_u8_to_f32_bits(c) for c in (r, g, b, a))
