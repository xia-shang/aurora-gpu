"""Independent Python fixed-point model tests for sampler YCbCr conversion.

The model mirrors the shared descriptor/config and pixel-math contract used by
the Vulkan ICD RefBackend and RTL TMU for the bounded 2-plane G8_B8R8 4:2:0 /
4:2:2 surface.  Descriptor layout: 48-byte TEX descriptor, internal format IDs
96/97, conversion config in MIP_STRIDE bits 0..7, plane 1 at
align64(rowPitch*height) with interleaved Cb,Cr bytes and row pitch == width.
"""
from __future__ import annotations

import struct
import unittest

TEXTURE_FORMATS = {96: "420", 97: "422"}
MODEL_RGB_IDENTITY = 0
MODEL_YCBCR_709 = 2
MODEL_YCBCR_601 = 3
MODEL_YCBCR_2020 = 4
FLAG_NARROW = 1 << 3
FLAG_X_COSITED = 1 << 4
FLAG_Y_COSITED = 1 << 5
FLAG_CHROMA_LINEAR = 1 << 6
FLAG_ALPHA_ZERO = 1 << 7


def floor_shr(x: int, shift: int) -> int:
    return x >> shift


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def q16_clamp(bits: int) -> int:
    x = struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]
    if x != x or x <= 0.0:
        return 0
    if x >= 1.0:
        return 65536
    return int(x * 65536.0)


def make_config(model: int, *, narrow: bool = False, x_cosited: bool = True,
                y_cosited: bool = True, chroma_linear: bool = False,
                alpha_zero: bool = False) -> int:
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
    return c


def convert(config: int, y: int, cb: int, cr: int) -> tuple[int, int, int, int]:
    model = config & 0x7
    narrow = bool(config & FLAG_NARROW)
    alpha_zero = bool(config & FLAG_ALPHA_ZERO)
    if model == MODEL_RGB_IDENTITY:
        return cr, y, cb, 0 if alpha_zero else 255
    if model not in (MODEL_YCBCR_601, MODEL_YCBCR_709, MODEL_YCBCR_2020):
        raise ValueError("unsupported model")

    def clamp(v, lo, hi):
        return lo if v < lo else (hi if v > hi else v)

    if narrow:
        yq = clamp(floor_shr((y - 16) * 76608, 8), 0, 65536)
        cbq = clamp(floor_shr((cb - 128) * 74898, 8), -32768, 32768)
        crq = clamp(floor_shr((cr - 128) * 74898, 8), -32768, 32768)
    else:
        yq = clamp(floor_shr(y * 65793, 8), 0, 65536)
        cbq = clamp(floor_shr((cb - 128) * 65793, 8), -32768, 32768)
        crq = clamp(floor_shr((cr - 128) * 65793, 8), -32768, 32768)
    if model == MODEL_YCBCR_601:
        rcr, gcb, gcr, bcb = 91881, -22553, -46802, 116130
    elif model == MODEL_YCBCR_709:
        rcr, gcb, gcr, bcb = 103206, -12276, -30679, 121609
    else:
        rcr, gcb, gcr, bcb = 96639, -10784, -37444, 123299

    def q8(v):
        c = clamp(v, 0, 65536)
        return ((c * 255 + 32768) >> 16) & 0xFF

    r = q8(yq + floor_shr(rcr * crq, 16))
    g = q8(yq + floor_shr(gcb * cbq, 16) + floor_shr(gcr * crq, 16))
    b = q8(yq + floor_shr(bcb * cbq, 16))
    return r, g, b, 0 if alpha_zero else 255


def bilin8(a00, a10, a01, a11, tx, ty):
    invx, invy = 65536 - tx, 65536 - ty
    h0 = a00 * invx + a10 * tx
    h1 = a01 * invx + a11 * tx
    v = h0 * invy + h1 * ty
    return ((v + (1 << 31)) >> 32) & 0xFF


def plane1_offset(width: int, height: int) -> int:
    luma = width * height
    return (luma + 63) & ~63


def sample(fmt: int, luma: list[int], chroma: list[tuple[int, int]],
           width: int, height: int, config: int, u_bits: int,
           v_bits: int) -> tuple[int, int, int, int]:
    if fmt not in TEXTURE_FORMATS:
        raise ValueError("unsupported format")
    is422 = fmt == 97
    cw = width // 2
    ch = height if is422 else height // 2
    qu, qv = q16_clamp(u_bits), q16_clamp(v_bits)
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
    cu = (luma_u + (32768 if xcos else 0)) >> 1
    cv = luma_v if is422 else (luma_v + (32768 if ycos else 0)) >> 1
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
    return convert(config, y8, cb8, cr8)


class YcbcrModelTests(unittest.TestCase):
    def test_formats_and_plane_layout(self):
        self.assertEqual(TEXTURE_FORMATS, {96: "420", 97: "422"})
        self.assertEqual(plane1_offset(8, 8), 64)
        self.assertEqual(plane1_offset(8, 6), 64)
        self.assertEqual(plane1_offset(10, 8), (80 + 63) & ~63)
        self.assertEqual(plane1_offset(64, 64), 4096)

    def test_config_bits(self):
        cw = make_config(MODEL_YCBCR_709, narrow=True, x_cosited=False,
                         y_cosited=True, chroma_linear=True, alpha_zero=True)
        self.assertEqual(cw & 0x7, 2)
        self.assertTrue(cw & FLAG_NARROW)
        self.assertFalse(cw & FLAG_X_COSITED)
        self.assertTrue(cw & FLAG_Y_COSITED)
        self.assertTrue(cw & FLAG_CHROMA_LINEAR)
        self.assertTrue(cw & FLAG_ALPHA_ZERO)
        self.assertLessEqual(cw, 0xFF)
        with self.assertRaises(ValueError):
            convert(make_config(1), 128, 128, 128)

    def test_rgb_identity_and_alpha(self):
        cw = make_config(MODEL_RGB_IDENTITY)
        self.assertEqual(convert(cw, 10, 20, 30), (30, 10, 20, 255))
        cwz = make_config(MODEL_RGB_IDENTITY, alpha_zero=True)
        self.assertEqual(convert(cwz, 10, 20, 30), (30, 10, 20, 0))

    def test_range_expansion_known_values(self):
        full = make_config(MODEL_YCBCR_601)
        narrow = make_config(MODEL_YCBCR_601, narrow=True)
        # Neutral chroma 128 -> cb/cr 0; full-range Y=255 -> white (255s).
        self.assertEqual(convert(full, 255, 128, 128), (255, 255, 255, 255))
        self.assertEqual(convert(full, 0, 128, 128), (0, 0, 0, 255))
        # Narrow-range Y=16 -> black, Y=235 -> white, with 128 neutral chroma.
        self.assertEqual(convert(narrow, 16, 128, 128), (0, 0, 0, 255))
        self.assertEqual(convert(narrow, 235, 128, 128), (255, 255, 255, 255))
        # Primary colour directions: Cb raises blue, Cr raises red.
        r, g, b, _ = convert(full, 128, 255, 128)
        self.assertGreater(b, g)
        r, g, b, _ = convert(full, 128, 128, 255)
        self.assertGreater(r, g)

    def test_model_matrix_difference(self):
        full = make_config(MODEL_YCBCR_601)
        c709 = make_config(MODEL_YCBCR_709)
        c2020 = make_config(MODEL_YCBCR_2020)
        px = (76, 200, 40)  # Y, Cb, Cr
        a, b, c = convert(full, *px), convert(c709, *px), convert(c2020, *px)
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
        # A sample between chroma sample locations must differ between offsets.
        ub, vb = f32_bits(0.1875), f32_bits(0.3125)
        self.assertNotEqual(
            sample(96, luma, chroma, w, h, cosited, ub, vb),
            sample(96, luma, chroma, w, h, midpoint, ub, vb))
        # Linear reconstruction differs from nearest on a non-aligned sample.
        lin = make_config(MODEL_YCBCR_601, chroma_linear=True)
        near = make_config(MODEL_YCBCR_601, chroma_linear=False)
        self.assertNotEqual(
            sample(96, luma, chroma, w, h, lin, ub, vb),
            sample(96, luma, chroma, w, h, near, ub, vb))
        # 422 chroma is full height and ignores yChromaOffset.
        c422_a = make_config(MODEL_YCBCR_601, x_cosited=True, y_cosited=True)
        c422_b = make_config(MODEL_YCBCR_601, x_cosited=True, y_cosited=False)
        chroma422 = [((x * 31 + y * 47 + 13) & 0xFF,
                      (x * 17 + y * 59 + 101) & 0xFF)
                     for y in range(h) for x in range(w // 2)]
        for i in range(8):
            u = f32_bits(-0.125 + i * 0.25)
            v = f32_bits(0.0625 + i * 0.125)
            self.assertEqual(
                sample(97, luma, chroma422, w, h, c422_a, u, v),
                sample(97, luma, chroma422, w, h, c422_b, u, v))

    def test_clamp_and_extreme_coordinates(self):
        luma = [x * 20 for x in range(8)] * 8
        chroma = [(64 + x * 30, 192 - x * 30)
                  for _ in range(4) for x in range(4)]
        cw = make_config(MODEL_YCBCR_709, narrow=True, chroma_linear=True)
        for ub, vb in [(f32_bits(-0.5), f32_bits(-0.5)),
                       (f32_bits(1.5), f32_bits(1.5)),
                       (f32_bits(0.0), f32_bits(1.0))]:
            r, g, b, a = sample(96, luma, chroma, 8, 8, cw, ub, vb)
            self.assertTrue(0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255)
            self.assertEqual(a, 255)


if __name__ == "__main__":
    unittest.main()
