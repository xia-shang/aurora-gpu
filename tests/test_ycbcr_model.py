"""Independent Python fixed-point model tests for sampler YCbCr conversion.

The model mirrors the shared descriptor/config, plane geometry and pixel-math
contract used by the Vulkan ICD, RefBackend and RTL TMU for the bounded core
Vulkan 1.1 multi-planar UNORM subset:

* internal descriptor IDs 96..101: 2-plane 4:2:0/4:2:2/4:4:4 and 3-plane
  4:2:0/4:2:2/4:4:4;
* plane 0 is width*height bytes; plane 1 starts at align64(rowPitch*height)
  and plane 2 (3-plane) at align64(plane1 + chroma plane bytes);
* conversion config in MIP_STRIDE bits 0..19 (model/range/chroma offsets/
  filter and R/G/B/A component swizzle);
* output components are IEEE-754 binary32 bits.
"""
from __future__ import annotations

import struct
import unittest

TEXTURE_FORMATS = {
    96: ("2plane", "420"),
    97: ("2plane", "422"),
    98: ("3plane", "420"),
    99: ("3plane", "422"),
    100: ("3plane", "444"),
    101: ("2plane", "444"),
}
MODEL_RGB_IDENTITY = 0
MODEL_YCBCR_IDENTITY = 1
MODEL_YCBCR_709 = 2
MODEL_YCBCR_601 = 3
MODEL_YCBCR_2020 = 4
FLAG_NARROW = 1 << 3
FLAG_X_COSITED = 1 << 4
FLAG_Y_COSITED = 1 << 5
FLAG_CHROMA_LINEAR = 1 << 6
FLAG_ALPHA_ZERO = 1 << 7
SWZ_SHIFT = {"r": 8, "g": 11, "b": 14, "a": 17}
SWZ_IDENTITY = 0
SWZ_ZERO = 1
SWZ_ONE = 2
SWZ_R = 3
SWZ_G = 4
SWZ_B = 5
SWZ_A = 6


def floor_shr(x: int, shift: int) -> int:
    return x >> shift


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def u8_to_f32_bits(v: int) -> int:
    return f32_bits(v / 255.0)


def q16_to_f32_bits(q: int) -> int:
    sign = 0x80000000 if q < 0 else 0
    mag = -q if q < 0 else q
    if mag == 0:
        return 0
    msb = mag.bit_length() - 1
    exp = 127 + msb - 16
    frac = ((mag << (23 - msb)) if msb <= 23 else (mag >> (msb - 23))) & 0x7FFFFF
    return sign | (exp << 23) | frac


def bits_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def make_config(model: int, *, narrow: bool = False, x_cosited: bool = True,
                y_cosited: bool = True, chroma_linear: bool = False,
                alpha_zero: bool = False, swizzle: dict[str, int] | None = None
                ) -> int:
    c = model & 0x7
    if narrow:
        c |= FLAG_NARROW
    if x_cosited:
        c |= FLAG_X_COSITED
    if y_cosited:
        c |= FLAG_Y_COSITED
    if chroma_linear:
        c |= FLAG_CHROMA_LINEAR
    if alpha_zero:
        c |= FLAG_ALPHA_ZERO
    for comp, code in (swizzle or {}).items():
        c |= (code & 0x7) << SWZ_SHIFT[comp]
    return c


def swizzle_byte(code: int, identity_byte: int, raw: list[int]) -> int:
    if code == SWZ_IDENTITY:
        return identity_byte
    if code == SWZ_ZERO:
        return 0
    if code == SWZ_ONE:
        return 255
    if SWZ_R <= code <= SWZ_A:
        return raw[code - SWZ_R]
    raise ValueError("invalid swizzle code")


def convert_bits(config: int, y: int, cb: int, cr: int) -> tuple[int, int, int, int]:
    model = config & 0x7
    narrow = bool(config & FLAG_NARROW)
    raw = [cr, y, cb, 255]
    codes = {
        comp: (config >> shift) & 0x7 for comp, shift in SWZ_SHIFT.items()
    }
    if codes["a"] == SWZ_IDENTITY and (config & FLAG_ALPHA_ZERO):
        codes["a"] = SWZ_ZERO
    sr = swizzle_byte(codes["r"], cr, raw)
    sg = swizzle_byte(codes["g"], y, raw)
    sb = swizzle_byte(codes["b"], cb, raw)
    sa = swizzle_byte(codes["a"], 255, raw)
    if model == MODEL_RGB_IDENTITY:
        return (u8_to_f32_bits(sr), u8_to_f32_bits(sg),
                u8_to_f32_bits(sb), u8_to_f32_bits(sa))
    if model not in (MODEL_YCBCR_IDENTITY, MODEL_YCBCR_601, MODEL_YCBCR_709,
                     MODEL_YCBCR_2020):
        raise ValueError("unsupported model")

    def clamp(v, lo, hi):
        return lo if v < lo else (hi if v > hi else v)

    if narrow:
        yq = clamp(floor_shr((sg - 16) * 76608, 8), 0, 65536)
        cbq = clamp(floor_shr((sb - 128) * 74898, 8), -32768, 32768)
        crq = clamp(floor_shr((sr - 128) * 74898, 8), -32768, 32768)
    else:
        yq = clamp(floor_shr(sg * 65793, 8), 0, 65536)
        cbq = clamp(floor_shr((sb - 128) * 65793, 8), -32768, 32768)
        crq = clamp(floor_shr((sr - 128) * 65793, 8), -32768, 32768)
    if model == MODEL_YCBCR_IDENTITY:
        return (q16_to_f32_bits(crq), q16_to_f32_bits(yq),
                q16_to_f32_bits(cbq), u8_to_f32_bits(sa))
    if model == MODEL_YCBCR_601:
        rcr, gcb, gcr, bcb = 91881, -22553, -46802, 116130
    elif model == MODEL_YCBCR_709:
        rcr, gcb, gcr, bcb = 103206, -12276, -30679, 121609
    else:
        rcr, gcb, gcr, bcb = 96639, -10784, -37444, 123299
    r = clamp(yq + floor_shr(rcr * crq, 16), 0, 65536)
    g = clamp(yq + floor_shr(gcb * cbq, 16) + floor_shr(gcr * crq, 16), 0, 65536)
    b = clamp(yq + floor_shr(bcb * cbq, 16), 0, 65536)
    return (q16_to_f32_bits(r), q16_to_f32_bits(g), q16_to_f32_bits(b),
            u8_to_f32_bits(sa))


def convert_floats(config: int, y: int, cb: int, cr: int
                   ) -> tuple[float, float, float, float]:
    return tuple(bits_f32(v) for v in convert_bits(config, y, cb, cr))  # type: ignore[return-value]


def align64(v: int) -> int:
    return (v + 63) & ~63


def plane_layout(fmt: int, width: int, height: int) -> list[tuple[int, int, int]]:
    """Return [(offset, row_pitch, plane_bytes)] for every plane."""
    if fmt not in TEXTURE_FORMATS:
        raise ValueError("unsupported format")
    kind, sub = TEXTURE_FORMATS[fmt]
    xsub = sub in ("420", "422")
    ysub = sub == "420"
    cw = width // 2 if xsub else width
    ch = height // 2 if ysub else height
    luma = width * height
    p1 = align64(luma)
    if kind == "2plane":
        p1_bytes = cw * 2 * ch  # interleaved Cb,Cr pairs: 2 bytes * cw
        p1_pitch = (width if xsub else width * 2)
        return [(0, width, luma), (p1, p1_pitch, p1_bytes)]
    cbytes = cw * ch
    p2 = align64(p1 + cbytes)
    return [(0, width, luma), (p1, cw, cbytes), (p2, cw, cbytes)]


def bilin8(a00, a10, a01, a11, tx, ty):
    invx, invy = 65536 - tx, 65536 - ty
    h0 = a00 * invx + a10 * tx
    h1 = a01 * invx + a11 * tx
    v = h0 * invy + h1 * ty
    return ((v + (1 << 31)) >> 32) & 0xFF


def plane1_offset(width: int, height: int, row_pitch: int | None = None) -> int:
    return align64((width if row_pitch is None else row_pitch) * height)


def sample_bits(fmt: int, luma: list[int], chroma: list[tuple[int, int]],
                width: int, height: int, config: int, u_bits: int,
                v_bits: int) -> tuple[int, int, int, int]:
    """Sample a 2-plane 4:2:0/4:2:2 or 3-plane 4:4:4 image from plane data."""
    if fmt not in TEXTURE_FORMATS:
        raise ValueError("unsupported format")
    kind, sub = TEXTURE_FORMATS[fmt]
    xsub = sub in ("420", "422")
    ysub = sub == "420"
    cw = width // 2 if xsub else width
    ch = height // 2 if ysub else height
    qu, qv = f32_to_q16_clamp(u_bits), f32_to_q16_clamp(v_bits)
    luma_u = qu * width
    luma_v = qv * height
    linear = bool(config & FLAG_CHROMA_LINEAR)

    def clamp_idx(i, n):
        if i < 0:
            i = 0
        if i >= n:
            i = n - 1
        return i

    if not linear:
        x = clamp_idx(luma_u >> 16, width)
        y = clamp_idx(luma_v >> 16, height)
        y8 = luma[y * width + x]
    else:
        fx, fy = luma_u - 32768, luma_v - 32768
        x0, y0 = floor_shr(fx, 16), floor_shr(fy, 16)
        tx, ty = fx & 0xFFFF, fy & 0xFFFF
        ix0, ix1 = clamp_idx(x0, width), clamp_idx(x0 + 1, width)
        iy0, iy1 = clamp_idx(y0, height), clamp_idx(y0 + 1, height)
        y8 = bilin8(luma[iy0 * width + ix0], luma[iy0 * width + ix1],
                    luma[iy1 * width + ix0], luma[iy1 * width + ix1], tx, ty)
    xcos = bool(config & FLAG_X_COSITED)
    ycos = bool(config & FLAG_Y_COSITED)
    # Implicit chroma reconstruction coordinate: cosited-even applies the
    # half-luma-texel alignment before nearest selection or chroma filtering.
    cu = ((luma_u + (32768 if xcos else 0)) >> 1) if xsub else luma_u
    cv = ((luma_v + (32768 if ycos else 0)) >> 1) if ysub else luma_v
    if not linear:
        x = clamp_idx(cu >> 16, cw)
        y = clamp_idx(cv >> 16, ch)
        cb8, cr8 = chroma[y * cw + x]
    else:
        fx, fy = cu - 32768, cv - 32768
        x0, y0 = floor_shr(fx, 16), floor_shr(fy, 16)
        tx, ty = fx & 0xFFFF, fy & 0xFFFF
        ix0, ix1 = clamp_idx(x0, cw), clamp_idx(x0 + 1, cw)
        iy0, iy1 = clamp_idx(y0, ch), clamp_idx(y0 + 1, ch)
        p00, p10 = chroma[iy0 * cw + ix0], chroma[iy0 * cw + ix1]
        p01, p11 = chroma[iy1 * cw + ix0], chroma[iy1 * cw + ix1]
        cb8 = bilin8(p00[0], p10[0], p01[0], p11[0], tx, ty)
        cr8 = bilin8(p00[1], p10[1], p01[1], p11[1], tx, ty)
    return convert_bits(config, y8, cb8, cr8)


def f32_to_q16_clamp(bits_or_float) -> int:
    if isinstance(bits_or_float, int):
        x = struct.unpack("<f", struct.pack("<I", bits_or_float & 0xFFFFFFFF))[0]
    else:
        x = bits_or_float
    if x != x or x <= 0.0:
        return 0
    if x >= 1.0:
        return 65536
    return int(x * 65536.0)


class YcbcrModelTests(unittest.TestCase):
    def test_formats_and_plane_layout(self):
        self.assertEqual(set(TEXTURE_FORMATS), {96, 97, 98, 99, 100, 101})
        self.assertEqual(plane_layout(96, 8, 8),
                         [(0, 8, 64), (64, 8, 32)])
        self.assertEqual(plane_layout(97, 8, 8),
                         [(0, 8, 64), (64, 8, 64)])
        self.assertEqual(plane_layout(98, 8, 8),
                         [(0, 8, 64), (64, 4, 16), (128, 4, 16)])
        self.assertEqual(plane_layout(99, 8, 8),
                         [(0, 8, 64), (64, 4, 32), (128, 4, 32)])
        self.assertEqual(plane_layout(100, 8, 4),
                         [(0, 8, 32), (64, 8, 32), (128, 8, 32)])
        self.assertEqual(plane_layout(101, 8, 8),
                         [(0, 8, 64), (64, 16, 128)])
        self.assertEqual(plane_layout(101, 7, 13),
                         [(0, 7, 91), (128, 14, 182)])
        self.assertEqual(plane1_offset(10, 8), (80 + 63) & ~63)
        self.assertEqual(plane1_offset(8, 8), 64)

    def test_config_bits_and_swizzle(self):
        self.assertEqual((SWZ_IDENTITY, SWZ_ZERO, SWZ_ONE, SWZ_R, SWZ_G,
                          SWZ_B, SWZ_A), (0, 1, 2, 3, 4, 5, 6))
        swz = convert_bits(
            make_config(MODEL_RGB_IDENTITY,
                        swizzle={"r": SWZ_B, "b": SWZ_R, "a": SWZ_ONE}),
            8, 9, 7)  # y=8, cb=9, cr=7
        self.assertEqual(swz, (u8_to_f32_bits(9), u8_to_f32_bits(8),
                               u8_to_f32_bits(7), u8_to_f32_bits(255)))
        swz_zero = convert_bits(
            make_config(MODEL_RGB_IDENTITY, swizzle={"a": SWZ_ZERO}),
            8, 9, 7)
        self.assertEqual(swz_zero[3], 0)
        cw = make_config(MODEL_YCBCR_709, narrow=True, x_cosited=False,
                         y_cosited=True, chroma_linear=True, alpha_zero=True,
                         swizzle={"r": SWZ_B, "g": SWZ_IDENTITY,
                                  "b": SWZ_R, "a": SWZ_ONE})
        self.assertEqual(cw & 0x7, MODEL_YCBCR_709)
        self.assertEqual((cw >> 8) & 7, SWZ_B)
        self.assertEqual((cw >> 14) & 7, SWZ_R)
        self.assertEqual((cw >> 17) & 7, SWZ_ONE)
        self.assertTrue(cw & FLAG_NARROW)
        self.assertTrue(cw & FLAG_ALPHA_ZERO)
        self.assertLessEqual(cw, 0xFFFFF)
        with self.assertRaises(ValueError):
            convert_bits(make_config(7), 128, 128, 128)

    def test_rgb_identity_identity_model_and_alpha(self):
        cw = make_config(MODEL_RGB_IDENTITY)
        self.assertEqual(convert_bits(cw, 10, 20, 30),
                         (u8_to_f32_bits(30), u8_to_f32_bits(10),
                          u8_to_f32_bits(20), u8_to_f32_bits(255)))
        cwz = make_config(MODEL_RGB_IDENTITY, alpha_zero=True)
        self.assertEqual(convert_floats(cwz, 10, 20, 30)[3], 0.0)
        # YCbCr identity performs range expansion without a matrix; full-range
        # chroma samples are centred around zero and may be negative.
        cy = make_config(MODEL_YCBCR_IDENTITY)
        r, g, b, a = convert_floats(cy, 128, 128, 128)
        self.assertAlmostEqual(r, 0.0, places=5)
        self.assertAlmostEqual(g, 128 / 255.0, places=4)
        self.assertAlmostEqual(b, 0.0, places=5)
        self.assertEqual(a, 1.0)
        rlo = convert_floats(cy, 128, 128, 0)[0]
        self.assertLess(rlo, -0.4)
        # R/B swizzle is applied before range expansion and model conversion.
        sw = make_config(MODEL_YCBCR_601,
                         swizzle={"r": SWZ_B, "b": SWZ_R})
        self.assertNotEqual(convert_bits(sw, 80, 200, 60),
                            convert_bits(make_config(MODEL_YCBCR_601),
                                         80, 200, 60))

    def test_range_expansion_known_values(self):
        full = make_config(MODEL_YCBCR_601)
        narrow = make_config(MODEL_YCBCR_601, narrow=True)
        r, g, b, a = convert_floats(full, 255, 128, 128)
        self.assertAlmostEqual(r, 1.0, places=4)
        self.assertAlmostEqual(g, 1.0, places=4)
        self.assertAlmostEqual(b, 1.0, places=4)
        self.assertEqual(a, 1.0)
        self.assertEqual(convert_floats(full, 0, 128, 128),
                         (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(convert_floats(narrow, 16, 128, 128),
                         (0.0, 0.0, 0.0, 1.0))
        r, g, b, a = convert_floats(narrow, 235, 128, 128)
        self.assertAlmostEqual(r, 1.0, places=4)
        self.assertAlmostEqual(g, 1.0, places=4)
        self.assertAlmostEqual(b, 1.0, places=4)
        self.assertEqual(a, 1.0)
        r, g, b, _ = convert_floats(full, 128, 255, 128)
        self.assertGreater(b, g)
        r, g, b, _ = convert_floats(full, 128, 128, 255)
        self.assertGreater(r, g)

    def test_model_matrix_difference(self):
        full = make_config(MODEL_YCBCR_601)
        c709 = make_config(MODEL_YCBCR_709)
        c2020 = make_config(MODEL_YCBCR_2020)
        px = (76, 200, 40)
        a, b, c = (convert_bits(full, *px), convert_bits(c709, *px),
                   convert_bits(c2020, *px))
        self.assertNotEqual(a, b)
        self.assertNotEqual(b, c)

    def test_chroma_reconstruction_offsets_and_filters(self):
        w = h = 8
        luma = [16 + (x * 37 + y * 53 + 17) % 220
                for y in range(h) for x in range(w)]
        chroma = [((x * 61 + y * 29 + 91) & 0xFF,
                   (x * 23 + y * 71 + 141) & 0xFF)
                  for y in range(h // 2) for x in range(w // 2)]
        cosited = make_config(MODEL_YCBCR_601, x_cosited=True, y_cosited=True)
        midpoint = make_config(MODEL_YCBCR_601, x_cosited=False, y_cosited=False)
        ub, vb = f32_bits(0.1875), f32_bits(0.3125)
        self.assertNotEqual(
            sample_bits(96, luma, chroma, w, h, cosited, ub, vb),
            sample_bits(96, luma, chroma, w, h, midpoint, ub, vb))
        lin = make_config(MODEL_YCBCR_601, chroma_linear=True)
        near = make_config(MODEL_YCBCR_601, chroma_linear=False)
        self.assertNotEqual(
            sample_bits(96, luma, chroma, w, h, lin, ub, vb),
            sample_bits(96, luma, chroma, w, h, near, ub, vb))
        # 4:2:2 chroma is full height and ignores yChromaOffset.
        c422_a = make_config(MODEL_YCBCR_601, x_cosited=True, y_cosited=True)
        c422_b = make_config(MODEL_YCBCR_601, x_cosited=True, y_cosited=False)
        chroma422 = [((x * 31 + y * 47 + 13) & 0xFF,
                      (x * 17 + y * 59 + 101) & 0xFF)
                     for y in range(h) for x in range(w // 2)]
        for i in range(8):
            u = f32_bits(-0.125 + i * 0.25)
            v = f32_bits(0.0625 + i * 0.125)
            self.assertEqual(
                sample_bits(97, luma, chroma422, w, h, c422_a, u, v),
                sample_bits(97, luma, chroma422, w, h, c422_b, u, v))


        # A 3-plane 4:4:4 image has no chroma subsampling: nearest sampling at
        # a texel centre returns that texel's swizzled/expanded components.
        w2, h2 = 4, 2
        luma2 = [10 + i * 13 for i in range(w2 * h2)]
        chroma2 = [((x * 31 + y * 17) & 0xFF, (x * 7 + y * 41) & 0xFF)
                   for y in range(h2) for x in range(w2)]
        cfg444 = make_config(MODEL_YCBCR_709)
        u2, v2 = f32_bits((2 + 0.5) / w2), f32_bits((1 + 0.5) / h2)
        self.assertEqual(
            sample_bits(100, luma2, chroma2, w2, h2, cfg444, u2, v2),
            convert_bits(cfg444, luma2[1 * w2 + 2], chroma2[1 * w2 + 2][0],
                         chroma2[1 * w2 + 2][1]))
        # 2-plane 4:4:4 has a full-resolution interleaved chroma plane and
        # identical nearest sampling to the 3-plane 4:4:4 layout.
        self.assertEqual(
            sample_bits(101, luma2, chroma2, w2, h2, cfg444, u2, v2),
            sample_bits(100, luma2, chroma2, w2, h2, cfg444, u2, v2))

    def test_clamp_and_extreme_coordinates(self):
        luma = [x * 20 for x in range(8)] * 8
        chroma = [(64 + x * 30, 192 - x * 30)
                  for _ in range(4) for x in range(4)]
        cw = make_config(MODEL_YCBCR_709, narrow=True, chroma_linear=True)
        for ub, vb in [(f32_bits(-0.5), f32_bits(-0.5)),
                       (f32_bits(1.5), f32_bits(1.5)),
                       (f32_bits(0.0), f32_bits(1.0))]:
            r, g, b, a = convert_floats(
                cw, 64, 64, 64)
            self.assertTrue(0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and
                            0.0 <= b <= 1.0)
            self.assertEqual(a, 1.0)
            bits = sample_bits(96, luma, chroma, 8, 8, cw, ub, vb)
            self.assertTrue(all(0.0 <= bits_f32(c) <= 1.0 for c in bits[:3]))
            self.assertEqual(bits_f32(bits[3]), 1.0)


if __name__ == "__main__":
    unittest.main()
