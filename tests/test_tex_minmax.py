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
