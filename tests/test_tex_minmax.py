"""Python model/emulator tests for VK_EXT_sampler_filter_minmax.

The reference sampler below is an independent fixed-point Mini/Max footprint
model: it reads texels straight out of the flat image, excludes zero-weight
linear taps, blends mipmap-linear results with component-wise MIN/MAX, and
checks the RTL/emulator shared descriptor encoding (bits 16..17 when compare
is disabled, bit 18 reserved).  It is compared against the AISA reference
emulator for 2D nearest/linear, mip/trilinear, integer nearest and anisotropic
TEX.GRAD descriptors; the raw full-RTL differential (tests/run_tex_sim.py)
reuses the same emulator contract against aurora_sim.
"""

from __future__ import annotations

import math
import os
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(TESTS))

from aurora_asm import emu  # noqa: E402
from texmmu import model as tm  # noqa: E402

try:
    import run_tex_sim as rts  # noqa: E402
except Exception:  # pragma: no cover - surfaced by the tests that need it
    rts = None


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def q16_clamped(bits: int) -> int:
    x = bits_f32(bits)
    if math.isnan(x):
        return 0
    if x <= 0.0:
        return 0
    if x >= 1.0:
        return 1 << 16
    return int(math.floor(x * 65536.0))


def q16_frac(bits: int) -> int:
    x = bits_f32(bits)
    if math.isnan(x) or math.isinf(x):
        return 0
    f = x - math.floor(x)
    return int(math.floor(f * 65536.0)) & 0xFFFF


def coord_q16(bits: int, wrap: int) -> int:
    if wrap == 1:
        return q16_frac(bits)
    if wrap == 2:
        x = bits_f32(bits)
        if math.isnan(x) or math.isinf(x):
            return 0
        frac = q16_frac(bits)
        return (65536 - frac) if (math.floor(x) & 1) else frac
    return q16_clamped(bits)


def clamp_index(i: int, n: int) -> int:
    return 0 if i < 0 else (n - 1 if i >= n else i)


def reduce_minmax(vals, is_max: bool):
    out = list(vals[0])
    for v in vals[1:]:
        for c in range(4):
            out[c] = max(out[c], v[c]) if is_max else min(out[c], v[c])
    return tuple(out)


class RefTex:
    """Reads RGBA8 texels from a flat descriptor-addressed image."""

    def __init__(self, image: bytes, base: int, width: int, height: int,
                 pitch: int, mips: int = 1, depth: int = 1,
                 layers: int = 1, volume: bool = False):
        self.image = image
        self.base = base
        self.width = width
        self.height = height
        self.pitch = pitch
        self.mips = mips
        self.depth = depth
        self.layers = layers
        self.volume = volume
        self.layer_stride = self._packed_size()

    def dims(self, mip: int) -> tuple[int, int, int]:
        w = max(1, self.width >> mip)
        h = max(1, self.height >> mip)
        d = max(1, self.depth >> mip) if self.volume else 1
        return w, h, d

    def level_pitch(self, mip: int) -> int:
        return self.pitch if mip == 0 else self.dims(mip)[0] * 4

    def level_offset(self, mip: int) -> int:
        off = 0
        for m in range(mip):
            w, h, d = self.dims(m)
            off += self.level_pitch(m) * h * d
        return off

    def _packed_size(self) -> int:
        total = 0
        for m in range(self.mips):
            _w, h, d = self.dims(m)
            total += self.level_pitch(m) * h * d
        return total

    def fetch(self, layer: int, mip: int, x: int, y: int, z: int,
              c: int) -> int:
        w, h, d = self.dims(mip)
        x = clamp_index(x, w)
        y = clamp_index(y, h)
        z = clamp_index(z, d)
        addr = (self.base + layer * self.layer_stride +
                self.level_offset(mip) +
                z * self.level_pitch(mip) * h +
                y * self.level_pitch(mip) + x * 4 + c)
        return self.image[addr]


def sample_level(tex: RefTex, level: int, qu: int, qv: int, qw: int,
                 layer: int, du: int, dv: int, dw: int, linear: bool,
                 is_max: bool) -> tuple[int, int, int, int]:
    w, h, d = tex.dims(level)
    if not linear:
        x = clamp_index((qu * w + du) >> 16, w)
        y = clamp_index((qv * h + dv) >> 16, h)
        z = clamp_index((qw * d + dw) >> 16, d) if tex.volume else 0
        return tuple(tex.fetch(layer, level, x, y, z, c) for c in range(4))
    sx = qu * w + du
    sy = qv * h + dv
    fxs = sx - 32768
    fys = sy - 32768
    x0 = fxs >> 16
    y0 = fys >> 16
    tx = fxs & 0xFFFF
    ty = fys & 0xFFFF
    if tex.volume:
        sz = qw * d + dw
        fzs = sz - 32768
        z0 = fzs >> 16
        tz = fzs & 0xFFFF
        taps = [tuple(tex.fetch(layer, level, x0, y0, z0, c)
                      for c in range(4))]
        for xx, yy, zz, ok in (
                (x0 + 1, y0, z0, tx != 0),
                (x0, y0 + 1, z0, ty != 0),
                (x0 + 1, y0 + 1, z0, tx != 0 and ty != 0),
                (x0, y0, z0 + 1, tz != 0),
                (x0 + 1, y0, z0 + 1, tz != 0 and tx != 0),
                (x0, y0 + 1, z0 + 1, tz != 0 and ty != 0),
                (x0 + 1, y0 + 1, z0 + 1, tz != 0 and tx != 0 and ty != 0)):
            if ok:
                taps.append(tuple(tex.fetch(layer, level, xx, yy, zz, c)
                                  for c in range(4)))
        return reduce_minmax(taps, is_max)
    taps = [tuple(tex.fetch(layer, level, x0, y0, 0, c) for c in range(4))]
    if tx != 0:
        taps.append(tuple(tex.fetch(layer, level, x0 + 1, y0, 0, c)
                          for c in range(4)))
    if ty != 0:
        taps.append(tuple(tex.fetch(layer, level, x0, y0 + 1, 0, c)
                          for c in range(4)))
    if tx != 0 and ty != 0:
        taps.append(tuple(tex.fetch(layer, level, x0 + 1, y0 + 1, 0, c)
                          for c in range(4)))
    return reduce_minmax(taps, is_max)


def sample_mip(tex: RefTex, qu: int, qv: int, qw: int, layer: int,
               lod: float, linear: bool, is_max: bool, trilinear: bool,
               du: int = 0, dv: int = 0, dw: int = 0):
    lq = int(math.floor(lod * 65536.0))
    lq = min(max(lq, 0), (tex.mips - 1) << 16)
    if trilinear and tex.mips > 1:
        a = lq >> 16
        wgt = lq & 0xFFFF
        b = min(a + 1, tex.mips - 1)
        if a == b:
            wgt = 0
        ca = sample_level(tex, a, qu, qv, qw, layer, du, dv, dw, linear,
                          is_max)
        if wgt == 0:
            return ca
        cb = sample_level(tex, b, qu, qv, qw, layer, du, dv, dw, linear,
                          is_max)
        return tuple(max(ca[c], cb[c]) if is_max else min(ca[c], cb[c])
                     for c in range(4))
    mip = min((lq + 0x8000) >> 16, tex.mips - 1)
    return sample_level(tex, mip, qu, qv, qw, layer, du, dv, dw, linear,
                        is_max)


def words_of_bytes(rgba) -> tuple[int, int, int, int]:
    return tuple(f32_bits(v / 255.0) for v in rgba)


class EmulatorMinMaxTests(unittest.TestCase):
    def setUp(self):
        if rts is None:
            self.skipTest("run_tex_sim helper module unavailable")

    def _run(self, prog, image: bytes, bank: bytearray):
        return rts.run_emulator(prog, image, bank, expect_fault=False,
                                tld_oob=False)

    def test_2d_nearest_linear_min_max_matches_reference(self):
        prog, base_image, base_bank = rts.build_data()
        tex = RefTex(base_image, rts.TEX_ADDR, 8, 8, 32)
        cases = [
            (dict(filt=0, wu=0, wv=0, flags=1 << 16), False, False, 0),
            (dict(filt=0, wu=0, wv=0, flags=2 << 16), False, True, 0),
            (dict(filt=1, wu=0, wv=0, flags=1 << 16), True, False, 0),
            (dict(filt=1, wu=2, wv=2, flags=2 << 16), True, True, 2),
        ]
        for desc, linear, is_max, wrap in cases:
            image = bytearray(base_image)
            bank = bytearray(base_bank)
            rts.put_desc(image, bank, **desc)
            ref = self._run(prog, bytes(image), bank)
            for lane in range(32):
                ub, vb = struct.unpack_from("<II", image, 0x1100 + lane * 8)
                qu = coord_q16(ub, wrap)
                qv = coord_q16(vb, wrap)
                want = words_of_bytes(
                    sample_level(tex, 0, qu, qv, 0, 0, 0, 0, 0, linear,
                                 is_max))
                got = struct.unpack_from("<IIII", ref.memory,
                                         rts.OUT_TEX + lane * 16)
                self.assertEqual(got, want, f"{desc} lane {lane}")

    def test_2d_integer_min_max_identity(self):
        prog, base_image, base_bank = rts.build_data()
        for flag in (1 << 16, 2 << 16):
            image = bytearray(base_image)
            bank = bytearray(base_bank)
            rts.put_desc(image, bank, filt=0, wu=0, wv=0, fmt=2,
                         flags=flag)
            ref = self._run(prog, bytes(image), bank)
            tex = RefTex(base_image, rts.TEX_ADDR, 8, 8, 32)
            for lane in range(32):
                ub, vb = struct.unpack_from("<II", image, 0x1100 + lane * 8)
                want = sample_level(tex, 0, q16_clamped(ub), q16_clamped(vb),
                                    0, 0, 0, 0, 0, False, bool(flag & (2 << 16)))
                got = struct.unpack_from("<IIII", ref.memory,
                                         rts.OUT_TEX + lane * 16)
                self.assertEqual(got, tuple(want), f"flag {flag:#x} lane {lane}")
        # Multi-mip integer implicit LOD (TEX.GRAD) selects the nearest mip
        # and returns raw zero-/sign-extended integer words.
        gprog, gimage, gbank = rts.build_grad_data()
        for int_fmt in (2, 3):
            image = bytearray(gimage)
            bank = bytearray(gbank)
            rts.put_desc(image, bank, wu=0, wv=0, width=8, height=8,
                         pitch=32, mip_count=4, base=rts.GRAD_TEX, filt=0,
                         fmt=int_fmt, flags=15 << 23,
                         desc_image=rts.GRAD_DESC, desc_bank=rts.GRAD_BANK)
            ref = self._run(gprog, bytes(image), bank)
            for lane in range(32):
                level, _weight = rts.grad_sample_mip(0, lane % 8)
                c = rts.GRAD_LEVELS[level]
                want = tuple(
                    (v - 256) & 0xFFFFFFFF
                    if (int_fmt == 3 and v >= 128) else v for v in c)
                got = struct.unpack_from("<IIII", ref.memory,
                                         rts.GRAD_OUT + lane * 80)
                self.assertEqual(got, want,
                                 f"int {int_fmt} lane {lane}")

        # Additive bounded generic descriptor IDs 128..166: RGBA32F
        # block-texel-style nearest TEX/TLD on the 8x8 raw kernel.
        image = bytearray(base_image)
        bank = bytearray(base_bank)
        gen_base = 0x2600
        if len(image) < gen_base + 64 * 16:
            image.extend(b"\0" * (gen_base + 64 * 16 - len(image)))
        exp_texels = []
        for t in range(64):
            vals = (float(t + 1), float(t) * 0.5, 1.0 / float(t + 2),
                    4.0 - float(t % 4))
            exp_texels.append(tuple(f32_bits(v) for v in vals))
            struct.pack_into("<4f", image, gen_base + t * 16, *vals)
        rts.put_desc(image, bank, filt=0, wu=0, wv=0, width=8, height=8,
                     pitch=8 * 16, fmt=153, base=gen_base, mip_count=1)
        ref = self._run(prog, bytes(image), bank)
        for lane in range(32):
            ub, vb = struct.unpack_from("<II", image, 0x1100 + lane * 8)
            ub = bits_f32(ub)
            vb = bits_f32(vb)
            def g16(x):
                return min(max(int(math.floor(x * 8.0)), 0), 7)
            tx, ty = g16(ub), g16(vb)
            # Python floor vs fixed-point clamp at 1.0 boundary matches 8x8.
            if ub >= 1.0:
                tx = 7
            if vb >= 1.0:
                ty = 7
            if ub <= 0.0:
                tx = 0
            if vb <= 0.0:
                ty = 0
            got = struct.unpack_from("<IIII", ref.memory,
                                     rts.OUT_TEX + lane * 16)
            self.assertEqual(got, exp_texels[ty * 8 + tx],
                             f"generic RGBA32F TEX lane {lane}")
            x, y = struct.unpack_from("<ii", image, 0x1200 + lane * 8)
            got_tld = struct.unpack_from("<IIII", ref.memory,
                                         rts.OUT_TLD + lane * 16)
            self.assertEqual(got_tld, exp_texels[y * 8 + x],
                             f"generic RGBA32F TLD lane {lane}")

        # Additive UNORM/SNORM IDs 154..163: RGBA8_SNORM nearest TEX/TLD
        # through the full emulator, compared with the signed-normalized
        # reference (negative minimum clamps to -1.0).
        def snorm_bits(raw: int, bits: int) -> int:
            sign = 1 << (bits - 1)
            s = raw - (1 << bits) if raw & sign else raw
            maxv = sign - 1
            return f32_bits(max(s / float(maxv), -1.0))

        simg = bytearray(base_image)
        sbank = bytearray(base_bank)
        sgen = 0x3000
        if len(simg) < sgen + 64 * 4:
            simg.extend(b"\0" * (sgen + 64 * 4 - len(simg)))
        snorm_texels = []
        for t in range(64):
            raw = bytes(((t * 7 + 1) & 0xFF, (0xC0 + t) & 0xFF,
                         (0x40 + t * 3) & 0xFF, (0x80 + t * 5) & 0xFF))
            simg[sgen + t * 4:sgen + t * 4 + 4] = raw
            snorm_texels.append(tuple(snorm_bits(b, 8) for b in raw))
        rts.put_desc(simg, sbank, filt=0, wu=0, wv=0, width=8, height=8,
                     pitch=8 * 4, fmt=157, base=sgen, mip_count=1)
        sref = self._run(prog, bytes(simg), sbank)
        for lane in range(32):
            ub, vb = struct.unpack_from("<II", simg, 0x1100 + lane * 8)
            ub = bits_f32(ub)
            vb = bits_f32(vb)
            tx = min(max(int(math.floor(ub * 8.0)), 0), 7)
            ty = min(max(int(math.floor(vb * 8.0)), 0), 7)
            if ub >= 1.0:
                tx = 7
            if vb >= 1.0:
                ty = 7
            if ub <= 0.0:
                tx = 0
            if vb <= 0.0:
                ty = 0
            got = struct.unpack_from("<IIII", sref.memory,
                                     rts.OUT_TEX + lane * 16)
            self.assertEqual(got, snorm_texels[ty * 8 + tx],
                             f"generic RGBA8_SNORM TEX lane {lane}")
            x, y = struct.unpack_from("<ii", simg, 0x1200 + lane * 8)
            got_tld = struct.unpack_from("<IIII", sref.memory,
                                         rts.OUT_TLD + lane * 16)
            self.assertEqual(got_tld, snorm_texels[y * 8 + x],
                             f"generic RGBA8_SNORM TLD lane {lane}")

        # Additive generic MSAA sample fetch: 4x RGBA16F via the unpatched
        # TLD-Lod kernel (0x1300 supplies the ra+7 sample index).
        msprog = rts.assembler.assemble_file(
            os.path.join(str(ROOT), "tests/programs/tex_tld_lod.s"))
        msimg = bytearray(msprog.image())
        if len(msimg) < 0x1600:
            msimg.extend(b"\0" * (0x1600 - len(msimg)))
        msbase = 0x1400
        for y in range(2):
            for x in range(2):
                for sm in range(4):
                    hs = (0x3C00 + x, 0x4000 + y, 0x3800 + sm, 0x3C03)
                    struct.pack_into("<4H", msimg,
                                     msbase + y * 64 + (x * 4 + sm) * 8, *hs)
        for lane in range(32):
            struct.pack_into("<ii", msimg, 0x1100 + lane * 8,
                             lane % 2, (lane // 2) % 2)
            struct.pack_into("<i", msimg, 0x1300 + lane * 4, lane % 4)
        msbank = bytearray(0x10000)
        struct.pack_into("<III", msbank, 0x00, 1, 1, 1)
        rts.put_desc(msimg, msbank, filt=0, wu=0, wv=0, width=2, height=2,
                     pitch=64, fmt=144, base=msbase, layer_count=4,
                     mip_count=1)
        msref = self._run(msprog, bytes(msimg), msbank)
        for lane in range(32):
            x, y, sm = lane % 2, (lane // 2) % 2, lane % 4
            hs = (0x3C00 + x, 0x4000 + y, 0x3800 + sm, 0x3C03)
            want = tuple(rts.astc.half_to_f32_bits(h) for h in hs)
            got = struct.unpack_from("<IIII", msref.memory,
                                     rts.OUT_TLD + lane * 16)
            self.assertEqual(got, want, f"generic MSAA RGBA16F lane {lane}")
        # Bounded generic negatives fault code 1 (linear filter, unsupported
        # format ID, unaligned pitch).
        for desc in (dict(filt=1), dict(fmt=167), dict(pitch=33)):
            nimg = bytearray(msimg)
            nbank = bytearray(msbank)
            kw = dict(filt=0, wu=0, wv=0, width=2, height=2, pitch=64,
                      fmt=144, base=msbase, layer_count=4, mip_count=1)
            kw.update(desc)
            rts.put_desc(nimg, nbank, **kw)
            res = rts.run_emulator(msprog, bytes(nimg), nbank,
                                   expect_fault=True, tld_oob=False)
            self.assertEqual(res.fault.code, 1, f"generic negative {desc}")

        # Packed UFLOAT/RGBA10X6 generic IDs 164..166: full-emulator nearest TEX/TLD
        # decode matches the format_info bit contract (zero/subnormal/inf/NaN
        # edges and shared-exponent E5B9G9R9), and linear rejects loudly.
        def uf_component_bits(raw: int, mant_bits: int) -> int:
            exp = (raw >> mant_bits) & 0x1F
            mant = raw & ((1 << mant_bits) - 1)
            if exp == 31:
                return 0x7F800000 if mant == 0 else 0x7FC00000
            sig = mant if exp == 0 else ((1 << mant_bits) | mant)
            if sig == 0:
                return 0
            k = sig.bit_length() - 1
            p = (-14 - mant_bits) if exp == 0 else (exp - 15 - mant_bits)
            return ((127 + k + p) << 23) | ((sig << (23 - k)) & 0x7FFFFF)

        def e5_component_bits(word: int, shift: int) -> int:
            exp = (word >> 27) & 0x1F
            mant = (word >> shift) & 0x1FF
            if mant == 0:
                return 0
            k = mant.bit_length() - 1
            return ((127 + k + exp - 24) << 23) | (
                (mant << (23 - k)) & 0x7FFFFF)

        def uf_decode(fmt: int, word: int) -> tuple[int, int, int, int]:
            if fmt == 164:
                return (
                    uf_component_bits(word & 0x7FF, 6),
                    uf_component_bits((word >> 11) & 0x7FF, 6),
                    uf_component_bits((word >> 22) & 0x3FF, 5),
                    0x3F800000)
            if fmt == 166:
                return tuple(
                    f32_bits(((word >> (16 * c + 6)) & 0x3FF) / 1023.0)
                    for c in range(4))
            return (
                e5_component_bits(word, 0),
                e5_component_bits(word, 9),
                e5_component_bits(word, 18),
                0x3F800000)

        def pack_b10(r: int, g: int, b: int) -> int:
            return ((b & 0x3FF) << 22) | ((g & 0x7FF) << 11) | (r & 0x7FF)

        def pack_e5(e: int, r: int, g: int, b: int) -> int:
            return ((e & 0x1F) << 27) | ((b & 0x1FF) << 18) | (
                (g & 0x1FF) << 9) | (r & 0x1FF)

        def u11(e: int, m: int) -> int:
            return (e << 6) | m

        def u10(e: int, m: int) -> int:
            return (e << 5) | m

        def pack_rgba10(r: int, g: int, b: int, a: int,
                        pad: int) -> int:
            word = 0
            for c, v in enumerate((r, g, b, a)):
                word |= (((v & 0x3FF) << 6) | (pad & 0x3F)) << (16 * c)
            return word

        uf_edges = {
            164: [
                pack_b10(0, 0, 0),
                pack_b10(u11(0, 1), u11(0, 63), u10(0, 1)),
                pack_b10(u11(0, 63), u11(0, 1), u10(0, 31)),
                pack_b10(u11(1, 0), u11(1, 0), u10(1, 0)),
                pack_b10(u11(30, 63), u11(30, 63), u10(30, 31)),
                pack_b10(u11(31, 0), u11(31, 0), u10(31, 0)),
                pack_b10(u11(31, 1), u11(31, 63), u10(31, 1)),
                pack_b10(u11(0, 63), u11(1, 0), u10(0, 31)),
            ],
            165: [
                pack_e5(0, 0, 0, 0),
                pack_e5(0, 1, 511, 1),
                pack_e5(1, 511, 1, 256),
                pack_e5(15, 0, 511, 1),
                pack_e5(16, 256, 128, 511),
                pack_e5(24, 511, 255, 1),
                pack_e5(31, 511, 511, 511),
                pack_e5(31, 1, 0, 511),
            ],
            166: [
                pack_rgba10(0, 0, 0, 0, 0),
                pack_rgba10(1, 2, 4, 8, 0x2A),
                pack_rgba10(255, 511, 512, 1022, 0x15),
                pack_rgba10(1023, 1023, 1023, 1023, 0x3F),
                pack_rgba10(1023, 0, 511, 1, 0x01),
                pack_rgba10(17, 333, 777, 900, 0x22),
                pack_rgba10(512, 511, 513, 510, 0x3E),
                pack_rgba10(999, 1, 1022, 500, 0x07),
            ],
        }
        for fmt, edges in uf_edges.items():
            uimg = bytearray(base_image)
            ubase = 0x3800
            bpp = 8 if fmt == 166 else 4
            if len(uimg) < ubase + 64 * bpp:
                uimg.extend(b"\0" * (ubase + 64 * bpp - len(uimg)))
            uwords = [edges[t & 7] for t in range(64)]
            wfmt = "<Q" if bpp == 8 else "<I"
            for t, w in enumerate(uwords):
                struct.pack_into(wfmt, uimg, ubase + t * bpp, w)
            ubank = bytearray(base_bank)
            rts.put_desc(uimg, ubank, filt=0, wu=0, wv=0, width=8,
                         height=8, pitch=8 * bpp, fmt=fmt, base=ubase,
                         mip_count=1)
            uref = self._run(prog, bytes(uimg), ubank)
            for lane in range(32):
                ub, vb = struct.unpack_from("<II", uimg,
                                            0x1100 + lane * 8)
                fx = bits_f32(ub)
                fy = bits_f32(vb)
                tx = min(max(int(math.floor(fx * 8.0)), 0), 7)
                ty = min(max(int(math.floor(fy * 8.0)), 0), 7)
                if fx >= 1.0:
                    tx = 7
                if fy >= 1.0:
                    ty = 7
                if fx <= 0.0:
                    tx = 0
                if fy <= 0.0:
                    ty = 0
                want = uf_decode(fmt, edges[(ty * 8 + tx) & 7])
                got = struct.unpack_from("<IIII", uref.memory,
                                         rts.OUT_TEX + lane * 16)
                self.assertEqual(got, want,
                                 f"packed UFLOAT fmt {fmt} TEX lane {lane}")
                x, y = struct.unpack_from("<ii", uimg, 0x1200 + lane * 8)
                want_tld = uf_decode(fmt, edges[(y * 8 + x) & 7])
                got_tld = struct.unpack_from("<IIII", uref.memory,
                                             rts.OUT_TLD + lane * 16)
                self.assertEqual(
                    got_tld, want_tld,
                    f"packed UFLOAT fmt {fmt} TLD lane {lane}")
            # Linear filtering is RefBackend-only for generic IDs 164..166 and
            # faults code 1 in the bounded emulator.
            nimg = bytearray(uimg)
            nbank = bytearray(ubank)
            rts.put_desc(nimg, nbank, filt=1, wu=0, wv=0, width=8, height=8,
                         pitch=8 * bpp, fmt=fmt, base=ubase, mip_count=1)
            res = rts.run_emulator(prog, bytes(nimg), nbank,
                                   expect_fault=True, tld_oob=False)
            self.assertEqual(res.fault.code, 1,
                             f"packed UFLOAT fmt {fmt} linear rejected")

        # Single-plane packed 4:2:2 YCbCr additive IDs 167..174: exact
        # decode/nearest/linear against the shared Python model, plus loud
        # code-1 descriptor/TLD faults.  Extends this existing method with no
        # new test method or file.
        import test_ycbcr_model as ycm
        mprog, mimage, mbank = rts.build_mip_data()
        packed_cases = [
            (167, 3, False, True, True, False, 1, {}),
            (168, 2, True, False, False, True, 1,
             {"a": 1}),
            (169, 4, False, True, False, True, 1, {}),
            (170, 3, True, False, False, True, 0, {}),
            (171, 2, True, True, True, True, 1, {"r": 5, "b": 3}),
            (172, 4, False, False, False, False, 0, {}),
            (173, 0, False, False, False, False, 0, {"a": 1}),
            (174, 3, False, True, True, True, 1, {"a": 2}),
        ]
        for (fmt, model, narrow, xcos, ycos, clin, filt, swz) in packed_cases:
            bits, b_style = ycm.PACKED422_FORMATS[fmt]
            bps = 1 if bits == 8 else 2
            block = ycm.packed_block_bytes(fmt)
            pitch = (8 // 2) * block
            maxv = (1 << bits) - 1
            shift = 0 if bits >= 16 else 16 - bits
            buf = bytearray(pitch * 8)
            for y in range(8):
                for xb in range(4):
                    for widx in range(4):
                        raw = (fmt * 19 + xb * 53 + y * 29 +
                               widx * 17 + 11) % (maxv + 1)
                        off = y * pitch + xb * block + widx * bps
                        if bps == 1:
                            buf[off] = raw
                        else:
                            word = ((raw << shift) |
                                    ((xb + widx * 3 + y) &
                                     ((1 << shift) - 1) if shift else 0))
                            struct.pack_into("<H", buf, off, word & 0xFFFF)
            config = ycm.make_config(model, narrow=narrow, x_cosited=xcos,
                                     y_cosited=ycos, chroma_linear=clin,
                                     swizzle=swz)
            image = bytearray(mimage)
            bank = bytearray(mbank)
            if len(image) < rts.TEX_ADDR + len(buf):
                image.extend(b"\0" * (rts.TEX_ADDR + len(buf) - len(image)))
            image[rts.TEX_ADDR:rts.TEX_ADDR + len(buf)] = buf
            rts.put_desc(image, bank, filt=filt, wu=0, wv=0, width=8,
                         height=8, pitch=pitch, fmt=fmt, mip_count=1,
                         mip_stride=config, flags=0, base=rts.TEX_ADDR)
            ref = self._run(mprog, bytes(image), bank)
            for lane in range(32):
                ub, vb = struct.unpack_from("<II", image, 0x1100 + lane * 8)
                want = ycm.sample_packed_bits(fmt, bytes(buf), 8, 8,
                                              config, ub, vb,
                                              filter_linear=bool(filt))
                got = struct.unpack_from("<IIII", ref.memory,
                                         rts.OUT_TEX + lane * 16)
                self.assertEqual(got, want,
                                 f"packed 422 fmt {fmt} TEX lane {lane}")
                got_txl = struct.unpack_from("<IIII", ref.memory,
                                             rts.OUT_TLD + lane * 16)
                self.assertEqual(got_txl, want,
                                 f"packed 422 fmt {fmt} TXL lane {lane}")

        # Packed 422 TLD is rejected loudly (code 1); TEX executes first in
        # tex_sample.s but the warp faults before storing.
        pprog, pimage, pbank = rts.build_data()
        pdescbuf = bytearray(pimage)
        if len(pdescbuf) < rts.TEX_ADDR + 128:
            pdescbuf.extend(b"\0" * (rts.TEX_ADDR + 128 - len(pdescbuf)))
        pdescbuf[rts.TEX_ADDR:rts.TEX_ADDR + 128] = bytes(range(128))
        rts.put_desc(pdescbuf, pbank, filt=0, wu=0, wv=0, width=8, height=8,
                     pitch=16, fmt=167, mip_count=1, flags=0,
                     base=rts.TEX_ADDR)
        res_tld = rts.run_emulator(pprog, bytes(pdescbuf), pbank,
                                   expect_fault=True, tld_oob=False)
        self.assertEqual(res_tld.fault.code, 1, "packed 422 TLD faults code 1")
        # Malformed packed descriptor matrix faults code 1 loudly.
        base_config = ycm.make_config(ycm.MODEL_YCBCR_601)
        bad_descs = [
            dict(fmt=167, pitch=32),
            dict(fmt=169, pitch=16),
            dict(fmt=167, width=7, pitch=16),
            dict(fmt=167, wu=1),
            dict(fmt=167, flags=1),
            dict(fmt=167, mip_count=2),
            dict(fmt=167, mip_stride=base_config | (1 << 20)),
            dict(fmt=167, mip_stride=base_config | 7),
            dict(fmt=175, pitch=16),
        ]
        for bad in bad_descs:
            image = bytearray(mimage)
            bank = bytearray(mbank)
            if len(image) < rts.TEX_ADDR + 256:
                image.extend(b"\0" * (rts.TEX_ADDR + 256 - len(image)))
            image[rts.TEX_ADDR:rts.TEX_ADDR + 256] = bytes(range(256))
            params = dict(filt=0, wu=0, wv=0, width=8, height=8, pitch=16,
                          fmt=167, mip_count=1,
                          mip_stride=base_config, flags=0,
                          base=rts.TEX_ADDR)
            params.update(bad)
            rts.put_desc(image, bank, **params)
            r = rts.run_emulator(mprog, bytes(image), bank,
                                 expect_fault=True, tld_oob=False)
            self.assertEqual(r.fault.code, 1,
                             f"packed 422 malformed descriptor {bad}")

        # Generic IDs 128..166 on 2D-array and cube/cube-array descriptors:
        # full-emulator nearest single-mip TEX/TLD decode parity plus loud
        # code-1 descriptor faults and code-3 index/layer faults.
        def gen_raw(fmt: int, bpp: int, layer: int, x: int,
                    y: int) -> bytes:
            return bytes((fmt * 37 + layer * 71 + y * 19 + x * 7 + i * 23 +
                          5) & 0xFF for i in range(bpp))

        def gen_decode(fmt: int, raw: bytes) -> tuple[int, int, int, int]:
            if fmt == 155:
                return (f32_bits(raw[0] / 255.0),
                        f32_bits(raw[1] / 255.0), 0, f32_bits(1.0))
            if fmt == 156:
                def s8(v: int) -> int:
                    s = v - 256 if v & 0x80 else v
                    return f32_bits(max(s / 127.0, -1.0))
                return (s8(raw[0]), s8(raw[1]), 0, f32_bits(1.0))
            if fmt == 132:
                return (raw[0], raw[1], 0, 1)
            if fmt == 133:
                def sx(v: int) -> int:
                    return (v - 256 if v & 0x80 else v) & 0xFFFFFFFF
                return (sx(raw[0]), sx(raw[1]), 0, 1)
            if fmt == 153:
                return struct.unpack("<IIII", raw[:16])
            if fmt in (164, 165):
                w = int.from_bytes(raw[:4], "little")
                return uf_decode(fmt, w)
            if fmt == 166:
                out = []
                for c in range(4):
                    h = int.from_bytes(raw[2 * c:2 * c + 2], "little")
                    out.append(f32_bits(((h >> 6) & 0x3FF) / 1023.0))
                return tuple(out)  # type: ignore[return-value]
            raise AssertionError(f"unexpected generic fmt {fmt}")

        def fill_gen_image(image: bytearray, base: int, fmt: int, bpp: int,
                           w: int, h: int, pitch: int, layers: int) -> None:
            stride = pitch * h
            for l in range(layers):
                for y in range(h):
                    for x in range(w):
                        raw = gen_raw(fmt, bpp, l, x, y)
                        off = base + l * stride + y * pitch + x * bpp
                        image[off:off + bpp] = raw

        aprog = rts.assembler.assemble_file(rts.ARRAY_BASIC_SRC)
        cprog = rts.assembler.assemble_file(rts.CUBE_SRC)
        fprog = rts.assembler.assemble_file(
            rts.CUBE_FETCH_SRC if hasattr(rts, "CUBE_FETCH_SRC") else
            os.path.join(str(ROOT), "tests/programs/tex_cube_fetch.s"))
        specs = [(155, 2), (156, 2), (132, 2), (133, 2), (153, 16),
                 (164, 4), (165, 4), (166, 8)]
        adir = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
        for fmt, bpp in specs:
            # 2D-array TEX/TLD (program tex_array_basic.s).
            aimg = bytearray(aprog.image())
            if len(aimg) < 0x8000:
                aimg.extend(b"\0" * (0x8000 - len(aimg)))
            abank = bytearray(base_bank)
            abase, aw, ah, alayers = 0x4000, 3, 2, 3
            apitch = aw * bpp
            fill_gen_image(aimg, abase, fmt, bpp, aw, ah, apitch, alayers)
            ax = [0, 2, 1]
            ay = [0, 1, 0]
            for l in range(32):
                lx, ly, ll = ax[l % 3], ay[l % 3], l % 3
                struct.pack_into("<II", aimg, 0x1100 + l * 8,
                                 f32_bits((lx + 0.5) / aw),
                                 f32_bits((ly + 0.5) / ah))
                struct.pack_into("<ii", aimg, 0x1200 + l * 8, lx, ly)
                struct.pack_into("<I", aimg, 0x1600 + l * 4,
                                 f32_bits(float(ll)))
                struct.pack_into("<i", aimg, 0x1680 + l * 4, ll)
            rts.put_desc(aimg, abank, filt=0, wu=0, wv=0, width=aw,
                         height=ah, pitch=apitch, fmt=fmt, base=abase,
                         mip_count=1, layer_count=alayers, flags=1 << 7)
            aref = self._run(aprog, bytes(aimg), abank)
            for l in range(32):
                lx, ly, ll = ax[l % 3], ay[l % 3], l % 3
                want = gen_decode(fmt, gen_raw(fmt, bpp, ll, lx, ly))
                got_t = struct.unpack_from("<IIII", aref.memory,
                                           0x2000 + l * 16)
                got_f = struct.unpack_from("<IIII", aref.memory,
                                           0x2200 + l * 16)
                self.assertEqual(got_t, want,
                                 f"generic array TEX fmt {fmt} lane {l}")
                self.assertEqual(got_f, want,
                                 f"generic array TLD fmt {fmt} lane {l}")

            # Cube/cube-array TEX (tex_cube.s) and TLD fetch (tex_cube_fetch).
            base, w, h = 0x4000, 2, 2
            pitch = w * bpp
            for layers, flags_arr in ((6, 0), (12, 1 << 7)):
                cimg = bytearray(cprog.image())
                if len(cimg) < 0x8000:
                    cimg.extend(b"\0" * (0x8000 - len(cimg)))
                cbank = bytearray(base_bank)
                fill_gen_image(cimg, base, fmt, bpp, w, h, pitch, layers)
                for l in range(32):
                    n = 12 if flags_arr else 6
                    layer = l % n
                    face = layer % 6
                    cube = layer // 6
                    dx, dy, dz = adir[face]
                    struct.pack_into("<II", cimg, rts.CUBE_XY + l * 8,
                                     f32_bits(dx), f32_bits(dy))
                    struct.pack_into("<I", cimg, rts.CUBE_Z + l * 4,
                                     f32_bits(dz))
                    struct.pack_into("<I", cimg, rts.CUBE_LAYER + l * 4,
                                     f32_bits(float(cube)))
                    struct.pack_into("<I", cimg, 0x1400 + l * 4,
                                     f32_bits(0.0))
                    struct.pack_into("<II", cimg, 0x1500 + l * 8, 0, 0)
                    struct.pack_into("<II", cimg, 0x1600 + l * 8, 0, 0)
                cflags = (1 << 27) | flags_arr
                rts.put_desc(cimg, cbank, filt=0, wu=0, wv=0, width=w,
                             height=h, pitch=pitch, fmt=fmt, base=base,
                             mip_count=1, layer_count=layers,
                             flags=cflags)
                cref = self._run(cprog, bytes(cimg), cbank)
                for l in range(32):
                    n = 12 if flags_arr else 6
                    layer = l % n
                    want = gen_decode(fmt, gen_raw(fmt, bpp, layer, 1, 1))
                    got = struct.unpack_from("<IIII", cref.memory,
                                             0x2000 + l * 16)
                    self.assertEqual(
                        got, want,
                        f"generic cube/array TEX fmt {fmt} layers {layers} "
                        f"lane {l}")
                # Cube TLD selector 4 through tex_cube_fetch.s.
                fimg = bytearray(fprog.image())
                if len(fimg) < 0x8000:
                    fimg.extend(b"\0" * (0x8000 - len(fimg)))
                fbank = bytearray(base_bank)
                fill_gen_image(fimg, base, fmt, bpp, w, h, pitch, layers)
                for l in range(32):
                    n = 12 if flags_arr else 6
                    layer = l % n
                    struct.pack_into("<ii", fimg, 0x1100 + l * 8, 1, 0)
                    struct.pack_into("<i", fimg, 0x1200 + l * 4, layer)
                    struct.pack_into("<i", fimg, 0x1300 + l * 4, 0)
                    struct.pack_into("<i", fimg, 0x1400 + l * 4, 4)
                rts.put_desc(fimg, fbank, filt=0, wu=0, wv=0, width=w,
                             height=h, pitch=pitch, fmt=fmt, base=base,
                             mip_count=1, layer_count=layers,
                             flags=cflags)
                fref = self._run(fprog, bytes(fimg), fbank)
                for l in range(32):
                    n = 12 if flags_arr else 6
                    layer = l % n
                    want = gen_decode(fmt, gen_raw(fmt, bpp, layer, 1, 0))
                    got = struct.unpack_from("<IIII", fref.memory,
                                             0x3000 + l * 16)
                    self.assertEqual(
                        got, want,
                        f"generic cube/array TLD fmt {fmt} layers {layers} "
                        f"lane {l}")

        # Negative descriptor fault parity (code 1) and index/layer faults
        # (code 3) for generic array/cube descriptors.
        nimg = bytearray(aprog.image())
        if len(nimg) < 0x8000:
            nimg.extend(b"\0" * (0x8000 - len(nimg)))
        nbank = bytearray(base_bank)
        struct.pack_into("<ii", nimg, 0x1200, 0, 0)
        for l in range(32):
            struct.pack_into("<I", nimg, 0x1600 + l * 4, f32_bits(0.0))
            struct.pack_into("<i", nimg, 0x1680 + l * 4, 0)
        base_kw = dict(filt=0, wu=0, wv=0, width=2, height=2, pitch=32,
                       fmt=153, base=0x4000, mip_count=1, layer_count=2,
                       flags=1 << 7)
        negs = [
            dict(filt=1), dict(flags=(1 << 7) | (1 << 4)),
            dict(flags=(1 << 7) | 1), dict(mip_count=2),
            dict(flags=1 << 28), dict(flags=(1 << 7) | (1 << 6)),
            dict(flags=(1 << 7) | (1 << 16)), dict(layer_count=0),
            dict(layer_count=257), dict(flags=1 << 27, layer_count=5),
            dict(flags=1 << 27, layer_count=12),
            dict(flags=1 << 27, layer_count=6, height=1, pitch=32),
            dict(flags=(1 << 27) | (1 << 7), layer_count=7),
            dict(fmt=167), dict(layer_stride_mode=True, mip_stride=0),
        ]
        for over in negs:
            img2 = bytearray(nimg)
            bank2 = bytearray(nbank)
            kw = dict(base_kw)
            kw.update(over)
            rts.put_desc(img2, bank2, **kw)
            res = rts.run_emulator(aprog, bytes(img2), bank2,
                                   expect_fault=True, tld_oob=False)
            self.assertEqual(res.fault.code, 1,
                             f"generic array/cube negative {over}")
        # Out-of-range layer / cube-index faults code 3.
        struct.pack_into("<i", nimg, 0x1680, 2)  # layer 2 of 2 (TLD)
        img2 = bytearray(nimg)
        bank2 = bytearray(nbank)
        rts.put_desc(img2, bank2, **base_kw)
        res = rts.run_emulator(aprog, bytes(img2), bank2, expect_fault=True,
                               tld_oob=False)
        self.assertEqual(res.fault.code, 3,
                         "generic array TLD layer 2 of 2 faults code 3")
        # Cube TEX cube-index out of range and cube-array TLD layer bounds.
        cimg = bytearray(cprog.image())
        if len(cimg) < 0x8000:
            cimg.extend(b"\0" * (0x8000 - len(cimg)))
        cbank = bytearray(base_bank)
        for l in range(32):
            struct.pack_into("<II", cimg, rts.CUBE_XY + l * 8,
                             f32_bits(1.0), f32_bits(0.0))
            struct.pack_into("<I", cimg, rts.CUBE_Z + l * 4,
                             f32_bits(0.0))
            struct.pack_into("<I", cimg, rts.CUBE_LAYER + l * 4,
                             f32_bits(2.0))
        rts.put_desc(cimg, cbank, filt=0, wu=0, wv=0, width=2, height=2,
                     pitch=32, fmt=153, base=0x4000, mip_count=1,
                     layer_count=12, flags=(1 << 27) | (1 << 7))
        res = rts.run_emulator(cprog, bytes(cimg), cbank, expect_fault=True,
                               tld_oob=False)
        self.assertEqual(res.fault.code, 3,
                         "generic cube-array cube index 2 of 2 faults code 3")
        fimg = bytearray(fprog.image())
        if len(fimg) < 0x8000:
            fimg.extend(b"\0" * (0x8000 - len(fimg)))
        fbank = bytearray(base_bank)
        for l in range(32):
            struct.pack_into("<ii", fimg, 0x1100 + l * 8, 0, 0)
            struct.pack_into("<i", fimg, 0x1200 + l * 4, 12)
            struct.pack_into("<i", fimg, 0x1300 + l * 4, 0)
            struct.pack_into("<i", fimg, 0x1400 + l * 4, 4)
        rts.put_desc(fimg, fbank, filt=0, wu=0, wv=0, width=2, height=2,
                     pitch=32, fmt=153, base=0x4000, mip_count=1,
                     layer_count=12, flags=(1 << 27) | (1 << 7))
        res = rts.run_emulator(fprog, bytes(fimg), fbank, expect_fault=True,
                               tld_oob=False)
        self.assertEqual(res.fault.code, 3,
                         "generic cube-array TLD layer 12 of 12 faults code 3")

        # VK_EXT_non_seamless_cube_map (descriptor bit 29) on the generic
        # cube path: direction (1, 0, -1) selects +X with s=1.0, so a 2x2
        # face has raw x=2 at the right edge.  Clamp/repeat/border resolve
        # within face 0 while the seamless default crosses to face 5.
        nsimg = bytearray(cprog.image())
        if len(nsimg) < 0x8000:
            nsimg.extend(b"\0" * (0x8000 - len(nsimg)))
        nsbase, nsw, nsh, nsl = 0x4000, 2, 2, 6
        nspitch = nsw * 2
        def ns_raw(layer, x, y):
            return bytes((155 * 37 + layer * 71 + y * 19 + x * 7 + i * 23 +
                          5) & 0xFF for i in range(2))
        for layer in range(nsl):
            for y in range(nsh):
                for x in range(nsw):
                    off = nsbase + layer * nspitch * nsh + y * nspitch + x * 2
                    nsimg[off:off + 2] = ns_raw(layer, x, y)
        for l in range(32):
            struct.pack_into("<II", nsimg, rts.CUBE_XY + l * 8,
                             f32_bits(1.0), f32_bits(0.0))
            struct.pack_into("<I", nsimg, rts.CUBE_Z + l * 4,
                             f32_bits(-1.0))
            struct.pack_into("<I", nsimg, rts.CUBE_LAYER + l * 4,
                             f32_bits(0.0))

        def ns_want(layer, x, y):
            r = ns_raw(layer, x, y)
            return (f32_bits(r[0] / 255.0), f32_bits(r[1] / 255.0), 0,
                    f32_bits(1.0))

        ns_bank = bytearray(base_bank)
        for name, wu, wv, border, want in (
                ("clamp", 0, 0, 0, ns_want(0, 1, 1)),
                ("repeat", 1, 1, 0, ns_want(0, 0, 1)),
                ("border", 3, 3, 2, (0x3F800000,) * 4)):
            im = bytearray(nsimg)
            bk = bytearray(ns_bank)
            rts.put_desc(im, bk, filt=0, wu=wu, wv=wv, width=nsw,
                         height=nsh, pitch=nspitch, fmt=155, base=nsbase,
                         mip_count=1, layer_count=nsl,
                         flags=(1 << 27) | (1 << 29) | (border << 2))
            ref = self._run(cprog, bytes(im), bk)
            got = struct.unpack_from("<IIII", ref.memory, 0x2000)
            self.assertEqual(got, want,
                             f"generic cube non-seamless {name}")
        # Seamless clamp crosses to the neighboring face and differs.
        im = bytearray(nsimg)
        bk = bytearray(ns_bank)
        rts.put_desc(im, bk, filt=0, wu=0, wv=0, width=nsw, height=nsh,
                     pitch=nspitch, fmt=155, base=nsbase, mip_count=1,
                     layer_count=nsl, flags=(1 << 27))
        ref = self._run(cprog, bytes(im), bk)
        self.assertNotEqual(
            struct.unpack_from("<IIII", ref.memory, 0x2000),
            ns_want(0, 1, 1), "seamless cube crosses face edge")

    def test_mip_trilinear_min_max_matches_reference(self):
        prog, base_image, base_bank = rts.build_mip_data()
        tex = RefTex(base_image, rts.TEX_ADDR, 8, 8, 32, mips=4)
        cases = [
            (dict(filt=0, mip_count=4, wu=0, wv=0,
                  flags=(1 << 16) | (15 << 23)), False, False),
            (dict(filt=0, mip_count=4, wu=0, wv=0,
                  flags=(2 << 16) | (15 << 23)), False, True),
            (dict(filt=1, mip_count=4, wu=0, wv=0,
                  flags=2 | (1 << 16) | (15 << 23)), True, False),
            (dict(filt=1, mip_count=4, wu=0, wv=0,
                  flags=2 | (2 << 16) | (15 << 23)), True, True),
            (dict(filt=0, mip_count=4, wu=0, wv=0,
                  flags=2 | (1 << 16) | (15 << 23)), False, False),
            # Multi-mip RGBA8_UINT/SINT: TEX stays level 0 and TXL selects the
            # nearest mip from the per-lane explicit Lod; maxLod=minmax bit
            # stays the integer identity footprint.
            (dict(filt=0, mip_count=4, fmt=2, wu=0, wv=0,
                  flags=(1 << 16) | (15 << 23)), False, False),
            (dict(filt=0, mip_count=4, fmt=3, wu=0, wv=0,
                  flags=(2 << 16) | (15 << 23)), False, False),
        ]
        for desc, linear, is_max in cases:
            image = bytearray(base_image)
            bank = bytearray(base_bank)
            rts.put_desc(image, bank, **desc)
            ref = self._run(prog, bytes(image), bank)
            tri = bool(desc["flags"] & 2)
            int_fmt = desc.get("fmt") in (2, 3)
            for lane in range(32):
                ub, vb = struct.unpack_from("<II", image, 0x1100 + lane * 8)
                lod = bits_f32(struct.unpack_from(
                    "<I", image, rts.LOD_ADDR + lane * 8)[0])
                sample = sample_mip(tex, q16_clamped(ub), q16_clamped(vb),
                                    0, 0, lod, linear, is_max, tri)
                if int_fmt:
                    want = tuple(
                        (v - 256) & 0xFFFFFFFF
                        if (desc["fmt"] == 3 and v >= 128) else v
                        for v in sample)
                else:
                    want = words_of_bytes(sample)
                got = struct.unpack_from("<IIII", ref.memory,
                                         rts.OUT_TLD + lane * 16)
                self.assertEqual(got, want, f"{desc} lane {lane}")

    def test_aniso_min_max_matches_reference(self):
        prog, base_image, base_bank = rts.build_aniso_data()
        tex = RefTex(base_image, rts.GRAD_TEX, 8, 8, 32, mips=4)
        for flag, is_max in ((1 << 16, False), (2 << 16, True)):
            image = bytearray(base_image)
            bank = bytearray(base_bank)
            rts.fill_aniso_lanes(image, rts.ANISO_DERIVS)
            rts.put_desc(image, bank, filt=1, wu=0, wv=0, width=8, height=8,
                         pitch=32, mip_count=4, base=rts.GRAD_TEX,
                         flags=(3 << 4) | (15 << 23) | flag)
            ref = self._run(prog, bytes(image), bank)
            for lane in range(32):
                ub, vb = struct.unpack_from("<II", image,
                                            rts.GRAD_UV + lane * 8)
                dxu, dxv = struct.unpack_from("<II", image,
                                              rts.GRAD_DX + lane * 8)
                dyu, dyv = struct.unpack_from("<II", image,
                                              rts.GRAD_DY + lane * 8)
                qu = q16_clamped(ub)
                qv = q16_clamped(vb)
                a = rts._ref_scaled_signed(dxu, 8)
                b = rts._ref_scaled_signed(dxv, 8)
                c = rts._ref_scaled_signed(dyu, 8)
                d = rts._ref_scaled_signed(dyv, 8)
                taps, cos_q, sin_q, minor_len = rts._ref_ellipse(
                    a, b, c, d, 8)
                lq = min(max(rts._ref_lod_from_rho(minor_len), 0), 3 << 16)
                mip = min((lq + 0x8000) >> 16, 3)
                # Magnification (all derivatives <= 1 texel) uses a single
                # mag-filtered lookup; anisotropic taps apply only to
                # minification.
                if max(abs(a), abs(b), abs(c), abs(d)) <= 65536:
                    taps, cos_q, sin_q = 1, 65536, 0
                vals = []
                for s in range(taps):
                    off = ((2 * s + 1 - taps) * 32768
                           if taps > 1 else 0)
                    du = (cos_q * off) >> 16
                    dv = (sin_q * off) >> 16
                    vals.append(sample_level(tex, mip, qu, qv, 0, 0, du, dv,
                                             0, True, is_max))
                want = words_of_bytes(reduce_minmax(vals, is_max))
                got = struct.unpack_from("<IIII", ref.memory,
                                         rts.ANISO_OUT + lane * 16)
                self.assertEqual(got, want, f"flag {flag:#x} lane {lane}")

    def test_reserved_reduction_bits_fault(self):
        prog, base_image, base_bank = rts.build_data()
        for flags in (3 << 16, 1 << 18):
            image = bytearray(base_image)
            bank = bytearray(base_bank)
            rts.put_desc(image, bank, filt=0, wu=0, wv=0, flags=flags)
            mem = bytearray(0x8000)
            mem[:len(image)] = image
            result = emu.run(prog, grid=(1, 1, 1), block=(32, 1, 1),
                             memory=mem, const=bytes(bank), load_image=False)
            self.assertFalse(result.ok)
            self.assertEqual(result.fault.code, 1)


class TexMmuModelMinMaxTests(unittest.TestCase):
    def test_descriptor_reduction_parse_and_negative(self):
        for code in (0, 1, 2):
            raw = tm.make_descriptor(0x1000, 8, 8, 32, flags=code << 16)
            ok, reason, desc = tm.parse_descriptor(raw, tex_mmu=False)
            self.assertTrue(ok, reason)
            self.assertEqual(desc["reduction"], code)
        for flags in (3 << 16, 1 << 18):
            raw = tm.make_descriptor(0x1000, 8, 8, 32, flags=flags)
            ok, reason, _desc = tm.parse_descriptor(raw, tex_mmu=False)
            self.assertFalse(ok)
            self.assertEqual(reason, "reduction")
        # Compare descriptors keep bits 16..18 as VkCompareOp (bits 16..17
        # are not interpreted as a reduction mode when compare is enabled).
        raw = tm.make_descriptor(0x1000, 8, 8, 32, fmt=12, flags=(1 << 6) | 3 << 16)
        ok, reason, desc = tm.parse_descriptor(raw, tex_mmu=False)
        self.assertTrue(ok, reason)
        self.assertEqual(desc["reduction"], 0)

    def test_nearest_minmax_identity(self):
        mem = bytearray(0x3000)
        base = 0x1000
        for y in range(4):
            for x in range(4):
                mem[base + y * 16 + x * 4:base + y * 16 + x * 4 + 4] = bytes(
                    ((x * 37) & 0xFF, (y * 51) & 0xFF, (x + y) * 17 & 0xFF,
                     (x * y * 13) & 0xFF))
        for code in (0, 1, 2):
            raw = tm.make_descriptor(base, 4, 4, 16, filt=0, wu=1, wv=1,
                                     flags=code << 16)
            ok, reason, desc = tm.parse_descriptor(raw, tex_mmu=False)
            self.assertTrue(ok, reason)
            for u, v in ((0.1, 0.2), (0.5, 0.5), (0.9, 0.75)):
                got = tm.sample_tex(mem, None, desc, f32_bits(u), f32_bits(v))
                x = min(3, int((coord_q16(f32_bits(u), 1) * 4) >> 16))
                y = min(3, int((coord_q16(f32_bits(v), 1) * 4) >> 16))
                want = tuple(mem[base + y * 16 + x * 4 + c]
                             for c in range(4))
                self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
