"""Independent Python model/unit tests for the G6.6q.4b opt-in texture MMU.

Covers the descriptor paging extension validation, descriptor-provided Sv39
root/ASID/VMID-tagged TLB/PWC behavior, canonical/privilege/PTE faults,
mapped/remapped/unmapped recovery, bounded fixed-point texture address
generation and the exact RGBA8 TEX/TLD/TXL model used by the full-RTL
differential.
"""
from __future__ import annotations

import struct
import unittest

from texmmu import model as tm

PAGE = 0x1000
VA_PAGE = 0x400000
VA_BASE = VA_PAGE + 0x40
ROOT_A = 0x6000
ROOT_B = 0x9000
TEX_A = 0x20000
TEX_B = 0x21000
IMAGE = 0x24000


def f32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def fill_page(mem: bytearray, pa: int, off: int, seed: int) -> None:
    for y in range(8):
        for x in range(8):
            p = pa + off + y * 32 + x * 4
            mem[p:p + 4] = bytes(((seed + x * 29 + y * 17) & 0xFF,
                                  (seed * 3 + 190 - x * 7 - y * 11) & 0xFF,
                                  (seed * 5 + 40 + x * 19 + y * 23) & 0xFF,
                                  (255 - seed - x * 3 - y * 5) & 0xFF))
    for y in range(4):
        for x in range(4):
            p = pa + off + 256 + y * 16 + x * 4
            mem[p:p + 4] = bytes(((seed * 7 + 80 + x * 41 + y * 13) & 0xFF,
                                  (seed + 130 - x * 9 - y * 5) & 0xFF,
                                  (seed * 11 + 20 + x * 31 + y * 37) & 0xFF,
                                  (230 - seed * 2 - x * 7 - y * 3) & 0xFF))


class DescExtensionTests(unittest.TestCase):
    def d(self, **kw):
        base = kw.pop("base", VA_BASE)
        ext = kw.pop("extension", None)
        return tm.make_descriptor(base, 8, 8, 32, **kw,
                                  extension=ext)

    def test_mode0_physical_and_all_zero_extension(self):
        raw = self.d(extension=None)
        ok, reason, desc = tm.parse_descriptor(raw, tex_mmu=True)
        self.assertTrue(ok, reason)
        self.assertFalse(desc["translate"])
        self.assertFalse(tm.parse_descriptor(raw, tex_mmu=False)[2]["translate"])

    def test_mode0_nonzero_extension_rejected(self):
        ext = struct.pack("<IIII", 1, 0, 0, 0)
        ok, reason, _ = tm.parse_descriptor(self.d(extension=ext), tex_mmu=True)
        self.assertFalse(ok)
        self.assertEqual(reason, "mode0-extension")

    def test_mode1_valid_provides_root_asid_vmid(self):
        ext = tm.pack_extension(ROOT_A, asid=0x1AB, vmid=0x5A, mode=1)
        ok, reason, desc = tm.parse_descriptor(self.d(extension=ext),
                                              tex_mmu=True)
        self.assertTrue(ok, reason)
        self.assertTrue(desc["translate"])
        self.assertEqual(desc["root_ppn"], ROOT_A >> 12)
        self.assertEqual(desc["asid"], 0x1AB)
        self.assertEqual(desc["vmid"], 0x5A)
        satp = desc["satp"]
        self.assertEqual((satp >> 60) & 0xF, 8)
        self.assertEqual((satp >> 44) & 0x1FF, 0x1AB)
        self.assertEqual(satp & ((1 << 28) - 1), ROOT_A >> 12)
        self.assertEqual((satp >> 28) & 0xFFFF, 0)

    def test_mode1_disabled_rejected(self):
        ext = tm.pack_extension(ROOT_A, 1, 2, mode=1)
        ok, reason, _ = tm.parse_descriptor(self.d(extension=ext),
                                            tex_mmu=True, enable=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "mmu-disabled")

    def test_modes2_and_3_rejected(self):
        for mode in (2, 3):
            ext = bytearray(tm.pack_extension(ROOT_A, 1, 2, 1))
            w1 = struct.unpack_from("<I", ext, 4)[0]
            w1 = (w1 & ~(3 << 17)) | (mode << 17)
            struct.pack_into("<I", ext, 4, w1)
            ok, reason, _ = tm.parse_descriptor(self.d(extension=bytes(ext)),
                                                tex_mmu=True)
            self.assertFalse(ok)
            self.assertEqual(reason, "extension-mode")

    def test_bad_magic_reserved_and_compressed_rejected(self):
        ext = bytearray(tm.pack_extension(ROOT_A, 1, 2, 1))
        struct.pack_into("<I", ext, 8, 0xDEADBEEF)
        self.assertEqual(tm.parse_descriptor(self.d(extension=bytes(ext)),
                                             tex_mmu=True)[1], "extension-magic")
        ext = bytearray(tm.pack_extension(ROOT_A, 1, 2, 1))
        struct.pack_into("<I", ext, 0, (ROOT_A >> 12) | (1 << 31))
        self.assertEqual(tm.parse_descriptor(self.d(extension=bytes(ext)),
                                             tex_mmu=True)[1],
                         "extension-reserved")
        ext = tm.pack_extension(ROOT_A, 1, 2, 1)
        ok, reason, _ = tm.parse_descriptor(self.d(extension=ext, fmt=4),
                                            tex_mmu=True)
        self.assertFalse(ok)

    def test_base_field_pack_unpack_64bit(self):
        base = 0xFFFF_FF80_0040_0040
        raw = self.d(base=base,
                     extension=tm.pack_extension(ROOT_A, 3, 4, 1))
        ok, _r, desc = tm.parse_descriptor(raw, tex_mmu=True)
        self.assertTrue(ok)
        self.assertEqual(desc["base"], base)


class TranslationTests(unittest.TestCase):
    def setUp(self):
        self.mem = bytearray(IMAGE)
        fill_page(self.mem, TEX_A, 0x40, 0x21)
        fill_page(self.mem, TEX_B, 0x40, 0x63)
        self.ta = tm.PageTables(self.mem, ROOT_A, 0x7000)
        self.ta.map(VA_PAGE, TEX_A, r=True, accessed=True)
        self.tb = tm.PageTables(self.mem, ROOT_B, 0xA000)
        self.tb.map(VA_PAGE, TEX_B, r=True, accessed=True)
        self.satp_a = tm.make_satp(ROOT_A, asid=0x2A)
        self.satp_b = tm.make_satp(ROOT_B, asid=0x2A)
        self.tlb = tm.TexMmu(self.mem)

    def test_mapped_and_root_tagged_isolation(self):
        f, pa, code = self.tlb.translate(VA_BASE + 0x12, self.satp_a, True,
                                         vmid=0x17)
        self.assertFalse(f, code)
        self.assertEqual(pa, TEX_A + 0x40 + 0x12)
        self.assertEqual(self.tlb.walks, 1)
        # Same VA/ASID/VMID but a different root must not hit the first TLB
        # entry without a flush.
        f2, pa2, _ = self.tlb.translate(VA_BASE + 0x12, self.satp_b, True,
                                       vmid=0x17)
        self.assertFalse(f2)
        self.assertEqual(pa2, TEX_B + 0x40 + 0x12)
        self.assertEqual(self.tlb.walks, 2)
        # Both root-tagged entries are now resident; replay hits.
        hits = self.tlb.tlb_hits
        self.assertEqual(self.tlb.translate(VA_BASE + 0x12, self.satp_a,
                                            True, vmid=0x17)[1], pa)
        self.assertEqual(self.tlb.translate(VA_BASE + 0x12, self.satp_b,
                                            True, vmid=0x17)[1], pa2)
        self.assertEqual(self.tlb.tlb_hits, hits + 2)

    def test_vmid_tag_isolation_and_global_survival(self):
        self.tlb.translate(VA_BASE, self.satp_a, True, vmid=1)
        walks = self.tlb.walks
        # Same root/ASID, different VMID: non-global entry must miss.
        self.assertFalse(self.tlb.translate(VA_BASE, self.satp_a, True,
                                            vmid=2)[0])
        self.assertEqual(self.tlb.walks, walks + 1)
        # Global leaf matches every ASID/VMID and survives flush-by-ASID.
        gmem = bytearray(IMAGE)
        gt = tm.PageTables(gmem, ROOT_A, 0x7000)
        gt.map(VA_PAGE, TEX_A, r=True, accessed=True, global_=True)
        gtl = tm.TexMmu(gmem)
        gtl.translate(VA_BASE, self.satp_a, True, vmid=1)
        gtl.flush_asid(0x2A)
        f, pa, _ = gtl.translate(VA_BASE, self.satp_a, True, vmid=9)
        self.assertFalse(f)
        self.assertEqual(pa, TEX_A + 0x40)
        self.assertGreaterEqual(gtl.tlb_hits, 1)

    def test_remap_and_flush(self):
        f, pa, _ = self.tlb.translate(VA_BASE, self.satp_a, True, vmid=1)
        self.assertFalse(f)
        self.assertEqual(pa, TEX_A + 0x40)
        self.ta.patch(VA_PAGE, TEX_B, r=True, accessed=True)
        # Stale TLB still returns old PA until a shootdown.
        self.assertEqual(self.tlb.translate(VA_BASE, self.satp_a, True,
                                            vmid=1)[1], TEX_A + 0x40)
        self.tlb.flush()
        self.assertEqual(self.tlb.translate(VA_BASE, self.satp_a, True,
                                            vmid=1)[1], TEX_B + 0x40)
        self.assertGreaterEqual(self.tlb.walks, 2)

    def test_flush_asid_keeps_other_asid_and_global(self):
        satp_other = tm.make_satp(ROOT_A, asid=0x2B)
        self.tlb.translate(VA_BASE, self.satp_a, True, vmid=1)
        self.tlb.translate(VA_BASE, satp_other, True, vmid=1)
        self.assertEqual(len(self.tlb.tlb), 2)
        self.tlb.flush_asid(0x2A)
        self.assertEqual(len(self.tlb.tlb), 1)
        self.assertEqual(self.tlb.tlb[0]["asid"], 0x2B)
        hits = self.tlb.tlb_hits
        self.assertFalse(self.tlb.translate(VA_BASE, self.satp_a, True,
                                            vmid=1)[0])
        self.assertEqual(self.tlb.tlb_hits, hits)
        self.assertFalse(self.tlb.translate(VA_BASE, satp_other, True,
                                            vmid=1)[0])
        self.assertEqual(self.tlb.tlb_hits, hits + 1)

    def test_unmapped_invalid_pte_and_recovery(self):
        self.ta.unmap(VA_PAGE)
        f, pa, code = self.tlb.translate(VA_BASE, self.satp_a, True, vmid=1)
        self.assertTrue(f)
        self.assertEqual(code, tm.FAULT_INVALID_PTE)
        self.ta.patch(VA_PAGE, TEX_A, r=True, accessed=True)
        self.tlb.flush()
        f, pa, _ = self.tlb.translate(VA_BASE, self.satp_a, True, vmid=1)
        self.assertFalse(f)
        self.assertEqual(pa, TEX_A + 0x40)

    def test_canonical_bad_satp_permission_and_ad_faults(self):
        # Non-canonical VA
        f, _pa, code = self.tlb.translate(
            0x0000008000400040, self.satp_a, True, vmid=1)
        self.assertTrue(f)
        self.assertEqual(code, tm.FAULT_NONCANONICAL)
        # bad satp mode and root outside PA
        f, _pa, code = self.tlb.translate(
            VA_BASE, tm.make_satp(ROOT_A, asid=1, mode=9), True, vmid=1)
        self.assertEqual((f, code), (True, tm.FAULT_BAD_SATP))
        bad_root = tm.make_satp(ROOT_A, asid=1) | (1 << 40)
        f, _pa, code = self.tlb.translate(VA_BASE, bad_root, True, vmid=1)
        self.assertEqual((f, code), (True, tm.FAULT_BAD_SATP))
        # permission: execute-only leaf
        xmem = bytearray(IMAGE)
        xt = tm.PageTables(xmem, ROOT_A, 0x7000)
        xt.map(VA_PAGE, TEX_A, r=False, x=True, accessed=True)
        xtl = tm.TexMmu(xmem)
        f, _pa, code = xtl.translate(VA_BASE, self.satp_a, True, vmid=1)
        self.assertEqual((f, code), (True, tm.FAULT_PERMISSION))
        # A/D missing
        amem = bytearray(IMAGE)
        at = tm.PageTables(amem, ROOT_A, 0x7000)
        at.map(VA_PAGE, TEX_A, r=True, accessed=False)
        atl = tm.TexMmu(amem)
        f, _pa, code = atl.translate(VA_BASE, self.satp_a, True, vmid=1)
        self.assertEqual((f, code), (True, tm.FAULT_AD))
        # W=1,R=0 reserved PTE
        rmem = bytearray(IMAGE)
        rt = tm.PageTables(rmem, ROOT_A, 0x7000)
        rt.map(VA_PAGE, TEX_A, r=False, w=True, accessed=True)
        rtl = tm.TexMmu(rmem)
        f, _pa, code = rtl.translate(VA_BASE, self.satp_a, True, vmid=1)
        self.assertEqual((f, code), (True, tm.FAULT_RESERVED))
        # disabled bypass returns low 40 bits
        f, pa, code = self.tlb.translate(VA_BASE, self.satp_a, False, vmid=1)
        self.assertEqual((f, pa, code), (False, VA_BASE & tm.PA_MASK, 0))


class TextureModelTests(unittest.TestCase):
    def setUp(self):
        self.mem = bytearray(IMAGE)
        fill_page(self.mem, TEX_A, 0x40, 0x21)
        fill_page(self.mem, TEX_B, 0x40, 0x63)
        self.tables = tm.PageTables(self.mem, ROOT_A, 0x7000)
        self.tables.map(VA_PAGE, TEX_A, r=True, accessed=True)
        self.ext = tm.pack_extension(ROOT_A, asid=0x2A, vmid=0x17, mode=1)
        self.raw = tm.make_descriptor(VA_BASE, 8, 8, 32, filt=0, wu=1, wv=1,
                                      fmt=0, mip_count=2, extension=self.ext)
        ok, reason, self.desc = tm.parse_descriptor(self.raw, tex_mmu=True)
        self.assertTrue(ok, reason)
        self.tlb = tm.TexMmu(self.mem)

    def test_q16_conversions(self):
        self.assertEqual(tm.coord_q16(f32(0.0), 0), 0)
        self.assertEqual(tm.coord_q16(f32(0.5), 0), 32768)
        self.assertEqual(tm.coord_q16(f32(1.0), 0), 65536)
        self.assertEqual(tm.coord_q16(f32(1.25), 1), 16384)
        self.assertEqual(tm.coord_q16(f32(-0.25), 1), 49152)
        self.assertEqual(tm.coord_q16(f32(1.25), 2), 65536 - 16384)
        self.assertEqual(tm.coord_q16(f32(0.0) | (1 << 31), 0), 0)
        nan = 0x7FC00000
        inf = 0x7F800000
        self.assertEqual(tm.coord_q16(nan, 1), 0)
        self.assertEqual(tm.coord_q16(inf, 0), 65536)
        # MIRROR_CLAMP_TO_EDGE: |x| then clamp to [0,1].
        self.assertEqual(tm.coord_q16(f32(-0.25), 4), 16384)
        self.assertEqual(tm.coord_q16(f32(0.25), 4), 16384)
        self.assertEqual(tm.coord_q16(f32(-1.25), 4), 65536)
        self.assertEqual(tm.coord_q16(f32(1.25), 4), 65536)
        self.assertEqual(tm.coord_q16(f32(-2.0), 4), 65536)
        self.assertEqual(tm.coord_q16(f32(0.0) | (1 << 31), 4), 0)
        self.assertEqual(tm.coord_q16(nan, 4), 0)
        self.assertEqual(tm.coord_q16(inf, 4), 65536)
        self.assertEqual(tm.coord_q16(inf | (1 << 31), 4), 65536)
        self.assertEqual(tm._lod_q16(f32(1.5)), 98304)

    def test_tex_tld_txl_nearest_exact_and_translation(self):
        # TEX nearest mip0, TXL explicit lod0/1, TLD integer fetch.
        tex = tm.sample_tex(self.mem, self.tlb, self.desc, f32(0.25),
                            f32(0.5), op="tex")
        self.assertEqual(tex, tm.sample_tex(self.mem, None, dict(
            self.desc, translate=False, base=TEX_A + 0x40, satp=0, vmid=0),
            f32(0.25), f32(0.5), op="tex"))
        tld = tm.sample_tex(self.mem, self.tlb, self.desc, 0, 0, op="tld",
                            x=7, y=7)
        self.assertEqual(tld, tuple(self.mem[TEX_A + 0x40 + 7 * 32 + 7 * 4:
                                             TEX_A + 0x40 + 7 * 32 + 7 * 4 + 4]))
        mip1 = tm.sample_tex(self.mem, self.tlb, self.desc, f32(0.25),
                             f32(0.5), op="txl", lod_bits=f32(1.0))
        self.assertEqual(mip1, tuple(self.mem[TEX_A + 0x40 + 256 + 2 * 16 + 1 * 4:
                                              TEX_A + 0x40 + 256 + 2 * 16 + 1 * 4 + 4]))
        self.assertNotEqual(tex, mip1)

    def test_border_returns_black_without_translation(self):
        bdesc = dict(self.desc, wrap_u=3)
        self.tables.unmap(VA_PAGE)
        out = tm.sample_tex(self.mem, self.tlb, bdesc, f32(2.0), f32(0.5),
                            op="tex")
        self.assertEqual(out, (0, 0, 0, 0))
        with self.assertRaises(tm.TextureFault) as ctx:
            tm.sample_tex(self.mem, self.tlb, bdesc, f32(0.25), f32(0.5),
                          op="tex")
        self.assertEqual(ctx.exception.code, 3)
        self.assertEqual(ctx.exception.detailed, tm.FAULT_INVALID_PTE)

    def test_unmapped_remapped_outputs_and_words(self):
        self.tables.unmap(VA_PAGE)
        self.tlb.flush()
        with self.assertRaises(tm.TextureFault) as ctx:
            tm.sample_tex(self.mem, self.tlb, self.desc, f32(0.0), f32(0.0),
                          op="tex")
        self.assertEqual(ctx.exception.detailed, tm.FAULT_INVALID_PTE)
        self.tables.patch(VA_PAGE, TEX_B, r=True, accessed=True)
        self.tlb.flush()
        words = tm.sample_words(self.mem, self.tlb, self.desc, f32(0.0),
                                f32(0.0), op="tex")
        rgb = self.mem[TEX_B + 0x40:TEX_B + 0x44]
        want = tuple(struct.unpack("<I", struct.pack("<f", v / 255.0))[0]
                     for v in rgb)
        self.assertEqual(words, want)

    def test_mip_base_and_address_helper(self):
        addr = tm.texel_byte_addr(self.desc, f32(0.999), f32(0.999), op="tex")
        self.assertEqual(addr, VA_BASE + 7 * 32 + 7 * 4)
        addr2 = tm.texel_byte_addr(self.desc, f32(0.0), f32(0.0),
                                   op="txl", lod_bits=f32(1.0))
        self.assertEqual(addr2, VA_BASE + 256)

    def test_mirror_clamp_parse_and_sample(self):
        raw = tm.make_descriptor(TEX_A + 0x40, 8, 8, 32, wu=4, wv=4)
        ok, reason, desc = tm.parse_descriptor(raw, tex_mmu=False)
        self.assertTrue(ok, reason)
        self.assertEqual(desc["wrap_u"], 4)
        self.assertEqual(desc["wrap_v"], 4)
        for u, v, x, y in ((-0.25, 0.25, 2, 2), (-1.25, 2.0, 7, 7),
                           (0.5, -0.5, 4, 4), (-0.001, 1.001, 0, 7)):
            got = tm.sample_tex(self.mem, None, desc, f32(u), f32(v))
            off = TEX_A + 0x40 + y * 32 + x * 4
            self.assertEqual(got, tuple(self.mem[off:off + 4]))
        for wu, wv in ((5, 0), (0, 5), (0xFFFFFFFF, 0)):
            bad = tm.make_descriptor(TEX_A + 0x40, 8, 8, 32, wu=wu, wv=wv)
            ok, reason, _ = tm.parse_descriptor(bad, tex_mmu=False)
            self.assertFalse(ok)
            self.assertEqual(reason, "field-range")

    def test_volume_mirror_clamp_descriptor_encoding(self):
        good = tm.make_descriptor(
            TEX_A + 0x40, 4, 4, 16, wu=4, wv=4, flags=(1 << 28) | (1 << 31) |
            (2 << 29), layer_count=4)
        ok, reason, desc = tm.parse_descriptor(good, tex_mmu=False)
        self.assertTrue(ok, reason)
        self.assertTrue(desc["volume"])
        self.assertEqual(desc["wrap_w"], 4)
        for code in (0, 1, 3):
            bad = tm.make_descriptor(
                TEX_A + 0x40, 4, 4, 16, flags=(1 << 28) | (1 << 31) |
                (code << 29), layer_count=4)
            ok, reason, _ = tm.parse_descriptor(bad, tex_mmu=False)
            self.assertFalse(ok)
            self.assertEqual(reason, "reserved-w-mode")
        # Non-volume bit31 remains the ASTC HDR-profile selector, not a
        # reserved W encoding; parse keeps accepting ASTC even footprints.
        astc = tm.make_descriptor(TEX_A + 0x40, 4, 4, 16, fmt=16,
                                  flags=1 << 31)
        ok, reason, _ = tm.parse_descriptor(astc, tex_mmu=False)
        self.assertTrue(ok, reason)

    def test_strided_mip_ladder_offset(self):
        raw = tm.make_descriptor(VA_BASE, 8, 8, 32, filt=0, wu=1, wv=1,
                                 fmt=0, mip_count=2, mip_stride=0x80,
                                 extension=self.ext)
        ok, _r, desc = tm.parse_descriptor(raw, tex_mmu=True)
        self.assertTrue(ok)
        self.assertEqual(tm.mip_level(desc, 1)[3], 0x80)


if __name__ == "__main__":
    unittest.main()
