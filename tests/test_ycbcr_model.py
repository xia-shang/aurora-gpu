"""Independent Python fixed-point model tests for sampler YCbCr conversion.

The model mirrors the shared descriptor/config, plane geometry and pixel-math
contract used by the Vulkan ICD, RefBackend and RTL TMU for the bounded core
Vulkan 1.1 multi-planar UNORM subset:

* internal descriptor IDs 96..119: 8-bit and 10/12/16-bit 2-plane
  4:2:0/4:2:2 and 3-plane 4:2:0/4:2:2/4:4:4 plus 2-plane 4:4:4 formats
  (8-bit core and optional VK_EXT_ycbcr_2plane_444_formats high-bit forms);
* each sample is 1 byte for 8-bit or a little-endian 16-bit word with the
  valid UNORM sample in the MSBs and residual low X bits ignored for
  10/12-bit; plane 0 row pitch = width * bytes_per_sample, plane 1 starts at
  align64(luma row pitch * height) and plane 2 (3-plane) at
  align64(plane1 + chroma plane bytes);
* conversion config in MIP_STRIDE bits 0..19 (model/range/chroma offsets/
  filter and R/G/B/A component swizzle);
* linear filtering keeps Q16.16 fractional raw samples for high-bit
  formats (8-bit preserves the pinned round-to-integer contract) and rounds
  high-bit implicit coordinates to nearest; range expansion uses Q16.16
  K = floor(2^32 / span) and floor((sample_q16-offset_q16)*K / 2^32)
  clamped to the shared domain (bit-identical to the pinned 8-bit contract);
* RGB identity/alpha normalization and Q16->F32 conversion use exact integer
  round-to-nearest-even division to IEEE-754 binary32 bits.
"""
from __future__ import annotations

import struct
import unittest

# format_id -> (plane_kind, subsampling, bits)
TEXTURE_FORMATS = {
    96: ("2plane", "420", 8),
    97: ("2plane", "422", 8),
    98: ("3plane", "420", 8),
    99: ("3plane", "422", 8),
    100: ("3plane", "444", 8),
    101: ("2plane", "444", 8),
    102: ("2plane", "420", 10),
    103: ("2plane", "422", 10),
    104: ("3plane", "420", 10),
    105: ("3plane", "422", 10),
    106: ("3plane", "444", 10),
    107: ("2plane", "420", 12),
    108: ("2plane", "422", 12),
    109: ("3plane", "420", 12),
    110: ("3plane", "422", 12),
    111: ("3plane", "444", 12),
    112: ("2plane", "420", 16),
    113: ("2plane", "422", 16),
    114: ("3plane", "420", 16),
    115: ("3plane", "422", 16),
    116: ("3plane", "444", 16),
    117: ("2plane", "444", 10),
    118: ("2plane", "444", 12),
    119: ("2plane", "444", 16),
}
# Single-plane packed 4:2:2 formats: id -> (bits, b_style)
PACKED422_FORMATS = {
    167: (8, False), 168: (8, True),
    169: (10, False), 170: (10, True),
    171: (12, False), 172: (12, True),
    173: (16, False), 174: (16, True),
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
    # Python >> is floor division by 2**shift for negative integers, matching
    # the shared texture_ycbcr_floor_shr contract.
    return x >> shift


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def format_bits(fmt: int) -> int:
    return TEXTURE_FORMATS[fmt][2]


def decode_sample_word(fmt: int, word: int) -> int:
    """Decode one stored little-endian sample word (residual X bits ignored)."""
    bits = format_bits(fmt)
    if bits == 8:
        return word & 0xFF
    shift = 16 - bits
    return (word >> shift) & ((1 << bits) - 1)


def unorm_to_f32_bits_q16(v_q16: int, bits: int) -> int:
    maxv = (1 << bits) - 1
    den = maxv << 16
    if v_q16 == 0:
        return 0
    if v_q16 >= den:
        return 0x3F800000
    mv = v_q16.bit_length() - 1
    md = den.bit_length() - 1
    k = 23 + md - mv
    num = v_q16 << k
    if num < (den << 23):
        num <<= 1
        k += 1
    q, r = divmod(num, den)
    if 2 * r > den or (2 * r == den and (q & 1)):
        q += 1
    exp = 150 - k
    if q >= (1 << 24):
        q >>= 1
        exp += 1
    return (exp << 23) | (q & 0x7FFFFF)


def unorm_to_f32_bits(v: int, bits: int) -> int:
    return unorm_to_f32_bits_q16((v & ((1 << bits) - 1)) << 16, bits)


def u8_to_f32_bits(v: int) -> int:
    return unorm_to_f32_bits(v & 0xFF, 8)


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


def swizzle_sample(code: int, identity_value: int, raw: list[int],
                   maxv: int) -> int:
    if code == SWZ_IDENTITY:
        return identity_value
    if code == SWZ_ZERO:
        return 0
    if code == SWZ_ONE:
        return maxv
    if SWZ_R <= code <= SWZ_A:
        return raw[code - SWZ_R]
    raise ValueError("invalid swizzle code")


def convert_q16_bits(config: int, y_q16: int, cb_q16: int, cr_q16: int,
                     bits: int = 8) -> tuple[int, int, int, int]:
    model = config & 0x7
    narrow = bool(config & FLAG_NARROW)
    maxv = (1 << bits) - 1
    max_q16 = maxv << 16
    raw = [cr_q16, y_q16, cb_q16, max_q16]
    codes = {
        comp: (config >> shift) & 0x7 for comp, shift in SWZ_SHIFT.items()
    }
    if codes["a"] == SWZ_IDENTITY and (config & FLAG_ALPHA_ZERO):
        codes["a"] = SWZ_ZERO
    sr = swizzle_sample(codes["r"], cr_q16, raw, max_q16)
    sg = swizzle_sample(codes["g"], y_q16, raw, max_q16)
    sb = swizzle_sample(codes["b"], cb_q16, raw, max_q16)
    sa = swizzle_sample(codes["a"], max_q16, raw, max_q16)
    if model == MODEL_RGB_IDENTITY:
        return (unorm_to_f32_bits_q16(sr, bits),
                unorm_to_f32_bits_q16(sg, bits),
                unorm_to_f32_bits_q16(sb, bits),
                unorm_to_f32_bits_q16(sa, bits))
    if model not in (MODEL_YCBCR_IDENTITY, MODEL_YCBCR_601, MODEL_YCBCR_709,
                     MODEL_YCBCR_2020):
        raise ValueError("unsupported model")

    def clamp(v, lo, hi):
        return lo if v < lo else (hi if v > hi else v)

    scale = 1 << (bits - 8)
    full_span = (1 << bits) - 1
    span_y = (219 * scale) if narrow else full_span
    span_c = (224 * scale) if narrow else full_span
    k_y = (1 << 32) // span_y
    k_c = (1 << 32) // span_c
    off_y = (16 * scale) if narrow else 0
    off_c = 1 << (bits - 1)
    yq = clamp(floor_shr((sg - (off_y << 16)) * k_y, 32), 0, 65536)
    cbq = clamp(floor_shr((sb - (off_c << 16)) * k_c, 32), -32768, 32768)
    crq = clamp(floor_shr((sr - (off_c << 16)) * k_c, 32), -32768, 32768)
    if model == MODEL_YCBCR_IDENTITY:
        return (q16_to_f32_bits(crq), q16_to_f32_bits(yq),
                q16_to_f32_bits(cbq), unorm_to_f32_bits_q16(sa, bits))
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
            unorm_to_f32_bits_q16(sa, bits))


def convert_bits(config: int, y: int, cb: int, cr: int,
                 bits: int = 8) -> tuple[int, int, int, int]:
    return convert_q16_bits(config, y << 16, cb << 16, cr << 16, bits)


def convert_floats(config: int, y: int, cb: int, cr: int, bits: int = 8
                   ) -> tuple[float, float, float, float]:
    return tuple(bits_f32(v) for v in convert_bits(config, y, cb, cr, bits))  # type: ignore[return-value]


def align64(v: int) -> int:
    return (v + 63) & ~63


def plane_layout(fmt: int, width: int, height: int) -> list[tuple[int, int, int]]:
    """Return [(offset, row_pitch, plane_bytes)] for every plane."""
    if fmt not in TEXTURE_FORMATS:
        raise ValueError("unsupported format")
    kind, sub, bits = TEXTURE_FORMATS[fmt]
    bps = 1 if bits == 8 else 2
    xsub = sub in ("420", "422")
    ysub = sub == "420"
    cw = width // 2 if xsub else width
    ch = height // 2 if ysub else height
    luma_pitch = width * bps
    luma = luma_pitch * height
    p1 = align64(luma)
    if kind == "2plane":
        p1_pitch = cw * 2 * bps
        p1_bytes = p1_pitch * ch
        return [(0, luma_pitch, luma), (p1, p1_pitch, p1_bytes)]
    cbytes = cw * bps * ch
    c_pitch = cw * bps
    p2 = align64(p1 + cbytes)
    return [(0, luma_pitch, luma), (p1, c_pitch, cbytes),
            (p2, c_pitch, cbytes)]


def bilin_q16(a00, a10, a01, a11, tx, ty, bits):
    invx, invy = 65536 - tx, 65536 - ty
    h0 = a00 * invx + a10 * tx
    h1 = a01 * invx + a11 * tx
    v = h0 * invy + h1 * ty
    if bits == 8:
        return ((v + (1 << 31)) >> 32) << 16
    return (v + (1 << 15)) >> 16


def bilin8(a00, a10, a01, a11, tx, ty):
    return bilin_q16(a00, a10, a01, a11, tx, ty, 8) >> 16


def plane1_offset(width: int, height: int, row_pitch: int | None = None) -> int:
    return align64((width if row_pitch is None else row_pitch) * height)


def packed_block_bytes(fmt: int) -> int:
    bits, _b = PACKED422_FORMATS[fmt]
    return 4 * (1 if bits == 8 else 2)


def packed_layout(fmt: int, width: int, height: int
                  ) -> tuple[int, int, int]:
    if fmt not in PACKED422_FORMATS:
        raise ValueError("unsupported packed format")
    row_pitch = (width // 2) * packed_block_bytes(fmt)
    return (0, row_pitch, row_pitch * height)


def sample_packed_bits(fmt: int, packed: bytes, width: int, height: int,
                       config: int, u_bits: int, v_bits: int,
                       filter_linear: bool | None = None
                       ) -> tuple[int, int, int, int]:
    """Sample a single-plane packed 4:2:2 image at the shared contract."""
    if fmt not in PACKED422_FORMATS:
        raise ValueError("unsupported packed format")
    bits, b_style = PACKED422_FORMATS[fmt]
    bps = 1 if bits == 8 else 2
    shift = 0 if (bits == 8 or bits >= 16) else 16 - bits
    mask = (1 << bits) - 1
    block_bytes = packed_block_bytes(fmt)
    pitch = (width // 2) * block_bytes
    cw = width // 2
    ch = height

    def read_word(off: int) -> int:
        raw = packed[off]
        if bps == 2:
            raw |= packed[off + 1] << 8
        return (raw >> shift) & mask

    def luma_at(x: int, y: int) -> int:
        widx = (2 if (x & 1) else 0) + (1 if b_style else 0)
        return read_word(y * pitch + (x >> 1) * block_bytes + widx * bps)

    def chroma_at(x: int, y: int) -> tuple[int, int]:
        base = y * pitch + x * block_bytes
        return (read_word(base + (0 if b_style else 1) * bps),
                read_word(base + (2 if b_style else 3) * bps))

    qu = f32_to_q16_clamp(u_bits, bits != 8)
    qv = f32_to_q16_clamp(v_bits, bits != 8)
    luma_u = qu * width
    luma_v = qv * height
    chroma_lin = bool(config & FLAG_CHROMA_LINEAR)
    luma_lin = chroma_lin if filter_linear is None else filter_linear

    def clamp_idx(i, n):
        if i < 0:
            i = 0
        if i >= n:
            i = n - 1
        return i

    if not luma_lin:
        x = clamp_idx(luma_u >> 16, width)
        y = clamp_idx(luma_v >> 16, height)
        y_raw = luma_at(x, y) << 16
    else:
        fx, fy = luma_u - 32768, luma_v - 32768
        x0, y0 = floor_shr(fx, 16), floor_shr(fy, 16)
        tx, ty = fx & 0xFFFF, fy & 0xFFFF
        ix0, ix1 = clamp_idx(x0, width), clamp_idx(x0 + 1, width)
        iy0, iy1 = clamp_idx(y0, height), clamp_idx(y0 + 1, height)
        y_raw = bilin_q16(luma_at(ix0, iy0), luma_at(ix1, iy0),
                          luma_at(ix0, iy1), luma_at(ix1, iy1), tx, ty, bits)
    xcos = bool(config & FLAG_X_COSITED)
    cu = (luma_u + (32768 if xcos else 0)) >> 1
    cv = luma_v
    if not chroma_lin:
        x = clamp_idx(cu >> 16, cw)
        y = clamp_idx(cv >> 16, ch)
        cb_raw, cr_raw = chroma_at(x, y)
        cb_raw <<= 16
        cr_raw <<= 16
    else:
        fx, fy = cu - 32768, cv - 32768
        x0, y0 = floor_shr(fx, 16), floor_shr(fy, 16)
        tx, ty = fx & 0xFFFF, fy & 0xFFFF
        ix0, ix1 = clamp_idx(x0, cw), clamp_idx(x0 + 1, cw)
        iy0, iy1 = clamp_idx(y0, ch), clamp_idx(y0 + 1, ch)
        p00, p10 = chroma_at(ix0, iy0), chroma_at(ix1, iy0)
        p01, p11 = chroma_at(ix0, iy1), chroma_at(ix1, iy1)
        cb_raw = bilin_q16(p00[0], p10[0], p01[0], p11[0], tx, ty, bits)
        cr_raw = bilin_q16(p00[1], p10[1], p01[1], p11[1], tx, ty, bits)
    return convert_q16_bits(config, y_raw, cb_raw, cr_raw, bits)


def sample_bits(fmt: int, luma: list[int], chroma: list[tuple[int, int]],
                width: int, height: int, config: int, u_bits: int,
                v_bits: int) -> tuple[int, int, int, int]:
    """Sample a planar image from raw-domain plane samples."""
    if fmt not in TEXTURE_FORMATS:
        raise ValueError("unsupported format")
    kind, sub, bits = TEXTURE_FORMATS[fmt]
    xsub = sub in ("420", "422")
    ysub = sub == "420"
    cw = width // 2 if xsub else width
    ch = height // 2 if ysub else height
    qu, qv = (f32_to_q16_clamp(u_bits, bits != 8),
              f32_to_q16_clamp(v_bits, bits != 8))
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
        y_raw = luma[y * width + x] << 16
    else:
        fx, fy = luma_u - 32768, luma_v - 32768
        x0, y0 = floor_shr(fx, 16), floor_shr(fy, 16)
        tx, ty = fx & 0xFFFF, fy & 0xFFFF
        ix0, ix1 = clamp_idx(x0, width), clamp_idx(x0 + 1, width)
        iy0, iy1 = clamp_idx(y0, height), clamp_idx(y0 + 1, height)
        y_raw = bilin_q16(luma[iy0 * width + ix0],
                          luma[iy0 * width + ix1],
                          luma[iy1 * width + ix0],
                          luma[iy1 * width + ix1], tx, ty, bits)
    xcos = bool(config & FLAG_X_COSITED)
    ycos = bool(config & FLAG_Y_COSITED)
    # Implicit chroma reconstruction coordinate: cosited-even applies the
    # half-luma-texel alignment before nearest selection or chroma filtering.
    cu = ((luma_u + (32768 if xcos else 0)) >> 1) if xsub else luma_u
    cv = ((luma_v + (32768 if ycos else 0)) >> 1) if ysub else luma_v
    if not linear:
        x = clamp_idx(cu >> 16, cw)
        y = clamp_idx(cv >> 16, ch)
        cb_raw, cr_raw = chroma[y * cw + x]
        cb_raw <<= 16
        cr_raw <<= 16
    else:
        fx, fy = cu - 32768, cv - 32768
        x0, y0 = floor_shr(fx, 16), floor_shr(fy, 16)
        tx, ty = fx & 0xFFFF, fy & 0xFFFF
        ix0, ix1 = clamp_idx(x0, cw), clamp_idx(x0 + 1, cw)
        iy0, iy1 = clamp_idx(y0, ch), clamp_idx(y0 + 1, ch)
        p00, p10 = chroma[iy0 * cw + ix0], chroma[iy0 * cw + ix1]
        p01, p11 = chroma[iy1 * cw + ix0], chroma[iy1 * cw + ix1]
        cb_raw = bilin_q16(p00[0], p10[0], p01[0], p11[0], tx, ty, bits)
        cr_raw = bilin_q16(p00[1], p10[1], p01[1], p11[1], tx, ty, bits)
    return convert_q16_bits(config, y_raw, cb_raw, cr_raw, bits)


def f32_to_q16_clamp(bits_or_float, round_half=False) -> int:
    if isinstance(bits_or_float, int):
        x = struct.unpack("<f", struct.pack("<I", bits_or_float & 0xFFFFFFFF))[0]
    else:
        x = bits_or_float
    if x != x or x <= 0.0:
        return 0
    if x >= 1.0:
        return 65536
    v = x * 65536.0
    if round_half:
        return min(65536, int(v + 0.5))
    return int(v)


class YcbcrModelTests(unittest.TestCase):
    def test_formats_and_plane_layout(self):
        self.assertEqual(set(TEXTURE_FORMATS), set(range(96, 120)))
        self.assertEqual(set(PACKED422_FORMATS), set(range(167, 175)))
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
        # High-bit planar layouts: 16-bit words, plane0 rowPitch = width*2,
        # interleaved 2-plane chroma = 4 bytes/texel, 3-plane chroma = 2.
        self.assertEqual(plane_layout(102, 8, 8),
                         [(0, 16, 128), (128, 16, 64)])
        self.assertEqual(plane_layout(103, 8, 8),
                         [(0, 16, 128), (128, 16, 128)])
        self.assertEqual(plane_layout(104, 8, 8),
                         [(0, 16, 128), (128, 8, 32), (192, 8, 32)])
        self.assertEqual(plane_layout(106, 4, 2),
                         [(0, 8, 16), (64, 8, 16), (128, 8, 16)])
        self.assertEqual(plane_layout(112, 8, 8),
                         [(0, 16, 128), (128, 16, 64)])
        self.assertEqual(plane_layout(113, 8, 8),
                         [(0, 16, 128), (128, 16, 128)])
        self.assertEqual(plane_layout(116, 4, 2),
                         [(0, 8, 16), (64, 8, 16), (128, 8, 16)])
        self.assertEqual(plane_layout(117, 8, 8),
                         [(0, 16, 128), (128, 32, 256)])
        self.assertEqual(plane_layout(118, 4, 2),
                         [(0, 8, 16), (64, 16, 32)])
        self.assertEqual(plane_layout(119, 4, 2),
                         [(0, 8, 16), (64, 16, 32)])
        # 10/12-bit sample words are 16-bit little-endian with the residual X
        # bits in the low positions ignored.
        self.assertEqual(decode_sample_word(102, (0x155 << 6) | 0x3F), 0x155)
        self.assertEqual(decode_sample_word(107, (0xABC << 4) | 0xF), 0xABC)
        self.assertEqual(decode_sample_word(112, 0xBEEF), 0xBEEF)
        self.assertEqual(decode_sample_word(96, 0xAB), 0xAB)
        # Single-plane packed 4:2:2 block/row layout: 2x1 texel block, 4 bytes
        # for 8-bit and 8 bytes for 10/12/16-bit (2 samples per chroma block).
        self.assertEqual(packed_block_bytes(167), 4)
        self.assertEqual(packed_block_bytes(168), 4)
        for fmt in (169, 170):
            self.assertEqual(packed_block_bytes(fmt), 8)
        for fmt in (171, 172, 173, 174):
            self.assertEqual(packed_block_bytes(fmt), 8)
        self.assertEqual(packed_layout(167, 8, 8), (0, 16, 128))
        self.assertEqual(packed_layout(168, 8, 8), (0, 16, 128))
        self.assertEqual(packed_layout(169, 8, 8), (0, 32, 256))
        self.assertEqual(packed_layout(170, 4, 2), (0, 16, 32))
        self.assertEqual(packed_layout(171, 8, 4), (0, 32, 128))
        self.assertEqual(packed_layout(172, 6, 3), (0, 24, 72))
        self.assertEqual(packed_layout(173, 8, 8), (0, 32, 256))
        self.assertEqual(packed_layout(174, 2, 5), (0, 8, 40))
        # G-style blocks are Y0,Cb,Y1,Cr; B-style blocks are Cb,Y0,Cr,Y1.
        g8 = bytes([10, 20, 30, 40])
        b8 = bytes([20, 10, 40, 30])
        cfg = make_config(MODEL_RGB_IDENTITY)
        u, v = f32_bits(0.125), f32_bits(0.5)
        self.assertEqual(sample_packed_bits(167, g8, 2, 1, cfg, u, v),
                         sample_packed_bits(168, b8, 2, 1, cfg, u, v))
        self.assertEqual(sample_packed_bits(167, g8, 2, 1,
                                            make_config(MODEL_YCBCR_601),
                                            u, v),
                         convert_bits(make_config(MODEL_YCBCR_601),
                                      10, 20, 40))
        self.assertEqual(sample_packed_bits(168, b8, 2, 1,
                                            make_config(MODEL_YCBCR_601),
                                            u, v),
                         convert_bits(make_config(MODEL_YCBCR_601),
                                      10, 20, 40))
        # 10/12-bit packed words carry valid samples in the high bits and
        # residual low X bits are ignored.
        g10 = ((0x155 << 6) | 0x3F).to_bytes(2, "little") + \
              ((0x2AA << 6) | 0x15).to_bytes(2, "little") + \
              ((0x3FF << 6) | 0x01).to_bytes(2, "little") + \
              ((0x001 << 6) | 0x2A).to_bytes(2, "little")
        self.assertEqual(sample_packed_bits(169, g10, 2, 1,
                                            make_config(MODEL_RGB_IDENTITY),
                                            f32_bits(0.125), f32_bits(0.5)),
                         convert_bits(make_config(MODEL_RGB_IDENTITY),
                                      0x155, 0x2AA, 0x001, bits=10))
        with self.assertRaises(ValueError):
            sample_packed_bits(175, b"", 2, 1, cfg, u, v)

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
        # Config word unchanged for high-bit formats: swizzle ONE uses the
        # format's max sample, e.g. 1023 on 10-bit.
        swz10 = convert_bits(make_config(MODEL_RGB_IDENTITY,
                                         swizzle={"a": SWZ_ONE}),
                             10, 20, 30, bits=10)
        self.assertEqual(swz10[3], unorm_to_f32_bits(1023, 10))

    def test_rgb_identity_identity_model_and_alpha(self):
        cw = make_config(MODEL_RGB_IDENTITY)
        self.assertEqual(convert_bits(cw, 10, 20, 30),
                         (u8_to_f32_bits(30), u8_to_f32_bits(10),
                          u8_to_f32_bits(20), u8_to_f32_bits(255)))
        cwz = make_config(MODEL_RGB_IDENTITY, alpha_zero=True)
        self.assertEqual(convert_floats(cwz, 10, 20, 30)[3], 0.0)
        # High-bit RGB identity normalizes by 2^bits - 1 with exact rounding
        # and ignores residual X bits when the caller passes decoded samples.
        r, g, b, a = convert_bits(cw, 512, 0, 1023, bits=10)
        self.assertEqual((r, g, b, a),
                         (unorm_to_f32_bits(1023, 10), unorm_to_f32_bits(512, 10),
                          0, unorm_to_f32_bits(1023, 10)))
        r12, g12, b12, a12 = convert_bits(cw, 0, 4095, 2048, bits=12)
        self.assertEqual((r12, g12, b12, a12),
                         (unorm_to_f32_bits(2048, 12), 0,
                          unorm_to_f32_bits(4095, 12),
                          unorm_to_f32_bits(4095, 12)))
        r16, g16, b16, a16 = convert_bits(cw, 0x8000, 0x1234, 0xFFFF, bits=16)
        self.assertEqual((r16, g16, b16, a16),
                         (unorm_to_f32_bits(0xFFFF, 16),
                          unorm_to_f32_bits(0x8000, 16),
                          unorm_to_f32_bits(0x1234, 16), 0x3F800000))
        cwz16 = make_config(MODEL_RGB_IDENTITY, alpha_zero=True)
        self.assertEqual(convert_bits(cwz16, 1, 2, 3, bits=16)[3], 0)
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
        # Generalized per-depth range expansion: black/white/narrow levels.
        for bits in (10, 12, 16):
            maxv = (1 << bits) - 1
            scale = 1 << (bits - 8)
            cf = make_config(MODEL_YCBCR_601)
            cn = make_config(MODEL_YCBCR_601, narrow=True)
            black_full = convert_bits(cf, 0, 1 << (bits - 1),
                                      1 << (bits - 1), bits=bits)
            self.assertEqual(black_full,
                             (0, 0, 0, unorm_to_f32_bits(maxv, bits)))
            white_full = convert_bits(cf, maxv, 1 << (bits - 1),
                                      1 << (bits - 1), bits=bits)
            self.assertEqual(white_full[0], q16_to_f32_bits(65535))
            self.assertEqual(white_full[1], q16_to_f32_bits(65535))
            self.assertEqual(white_full[2], q16_to_f32_bits(65535))
            black_narrow = convert_bits(cn, 16 * scale, 1 << (bits - 1),
                                        1 << (bits - 1), bits=bits)
            self.assertEqual(black_narrow, (0, 0, 0,
                                            unorm_to_f32_bits(maxv, bits)))
            white_narrow = convert_bits(cn, 235 * scale, 1 << (bits - 1),
                                        1 << (bits - 1), bits=bits)
            self.assertGreater(bits_f32(white_narrow[0]), 0.9999)
            self.assertGreater(bits_f32(white_narrow[1]), 0.9999)
            self.assertGreater(bits_f32(white_narrow[2]), 0.9999)
            # Full-range chroma endpoints expand to the shared Q16 domain.
            self.assertEqual(
                convert_bits(make_config(MODEL_YCBCR_IDENTITY),
                             maxv, 0, 0, bits=bits)[0],
                q16_to_f32_bits(-32768))
        # The generalized K equations reproduce the pinned legacy 8-bit
        # range-expansion constants exactly for every sample after clamping.
        def legacy_clamp(v, lo, hi):
            return lo if v < lo else (hi if v > hi else v)
        for narrow_flag in (False, True):
            for sval in range(256):
                old_y = legacy_clamp(
                    floor_shr((sval - (16 if narrow_flag else 0)) *
                              (76608 if narrow_flag else 65793), 8),
                    0, 65536)
                old_c = legacy_clamp(
                    floor_shr((sval - 128) *
                              (74898 if narrow_flag else 65793), 8),
                    -32768, 32768)
                cfg = make_config(MODEL_YCBCR_IDENTITY, narrow=narrow_flag)
                y_bits = convert_bits(cfg, sval, 128, 128, bits=8)
                cr_bits = convert_bits(cfg, 128, 128, sval, bits=8)
                self.assertEqual(y_bits[1], q16_to_f32_bits(old_y))
                self.assertEqual(cr_bits[0], q16_to_f32_bits(old_c))
        # Legacy model matrix path matches for full/narrow and all YCbCr
        # models over a representative sample grid.
        for model in (MODEL_YCBCR_601, MODEL_YCBCR_709, MODEL_YCBCR_2020):
            for narrow_flag in (False, True):
                cfg = make_config(model, narrow=narrow_flag)
                for y, cb, cr in ((0, 0, 0), (16, 128, 128),
                                  (128, 128, 128), (235, 200, 80),
                                  (255, 255, 255), (76, 200, 40)):
                    got = convert_bits(cfg, y, cb, cr, bits=8)
                    if narrow_flag:
                        yq = legacy_clamp(floor_shr((y - 16) * 76608, 8),
                                          0, 65536)
                        cbq = legacy_clamp(floor_shr((cb - 128) * 74898, 8),
                                           -32768, 32768)
                        crq = legacy_clamp(floor_shr((cr - 128) * 74898, 8),
                                           -32768, 32768)
                    else:
                        yq = legacy_clamp(floor_shr(y * 65793, 8),
                                          0, 65536)
                        cbq = legacy_clamp(floor_shr((cb - 128) * 65793, 8),
                                           -32768, 32768)
                        crq = legacy_clamp(floor_shr((cr - 128) * 65793, 8),
                                           -32768, 32768)
                    if model == MODEL_YCBCR_601:
                        rcr, gcb, gcr, bcb = 91881, -22553, -46802, 116130
                    elif model == MODEL_YCBCR_709:
                        rcr, gcb, gcr, bcb = 103206, -12276, -30679, 121609
                    else:
                        rcr, gcb, gcr, bcb = 96639, -10784, -37444, 123299
                    rq = legacy_clamp(yq + floor_shr(rcr * crq, 16),
                                      0, 65536)
                    gq = legacy_clamp(yq + floor_shr(gcb * cbq, 16) +
                                      floor_shr(gcr * crq, 16), 0, 65536)
                    bq = legacy_clamp(yq + floor_shr(bcb * cbq, 16),
                                      0, 65536)
                    self.assertEqual(
                        got,
                        (q16_to_f32_bits(rq), q16_to_f32_bits(gq),
                         q16_to_f32_bits(bq), unorm_to_f32_bits(255, 8)))

    def test_model_matrix_difference(self):
        full = make_config(MODEL_YCBCR_601)
        c709 = make_config(MODEL_YCBCR_709)
        c2020 = make_config(MODEL_YCBCR_2020)
        px = (76, 200, 40)
        a, b, c = (convert_bits(full, *px), convert_bits(c709, *px),
                   convert_bits(c2020, *px))
        self.assertNotEqual(a, b)
        self.assertNotEqual(b, c)
        # High-bit matrix differences preserve the same Q16 coefficients.
        px10 = (300, 800, 160)
        a10, b10, c10 = (convert_bits(full, *px10, bits=10),
                         convert_bits(c709, *px10, bits=10),
                         convert_bits(c2020, *px10, bits=10))
        self.assertNotEqual(a10, b10)
        self.assertNotEqual(b10, c10)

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
        # Packed single-plane 4:2:2 shares the implicit chroma offset/filter
        # contract and supports all 8/10/12/16-bit G/B block layouts.
        for fmt in (167, 169, 171, 173):
            bits, _b = PACKED422_FORMATS[fmt]
            bps = 1 if bits == 8 else 2
            shift = 0 if bits >= 16 else 16 - bits
            maxv = (1 << bits) - 1
            w2, h2 = 8, 4
            pitch = (w2 // 2) * packed_block_bytes(fmt)
            block = packed_block_bytes(fmt)
            buf = bytearray(pitch * h2)
            for y in range(h2):
                for xb in range(w2 // 2):
                    for k in range(4):
                        raw = (xb * 37 + y * 53 + k * 17 + 11) % (maxv + 1)
                        off = y * pitch + xb * block + k * bps
                        if bps == 1:
                            buf[off] = raw
                        else:
                            word = ((raw << shift) | ((xb + k) & ((1 << shift) - 1))) & 0xFFFF
                            buf[off] = word & 0xFF
                            buf[off + 1] = word >> 8
            pb = bytes(buf)
            u2, v2 = f32_bits(0.1875), f32_bits(0.3125)
            ca = make_config(MODEL_YCBCR_601, x_cosited=True)
            cb = make_config(MODEL_YCBCR_601, x_cosited=False)
            self.assertNotEqual(
                sample_packed_bits(fmt, pb, w2, h2, ca, u2, v2),
                sample_packed_bits(fmt, pb, w2, h2, cb, u2, v2))
            self.assertNotEqual(
                sample_packed_bits(fmt, pb, w2, h2,
                                   make_config(MODEL_YCBCR_601,
                                               chroma_linear=True), u2, v2),
                sample_packed_bits(fmt, pb, w2, h2, ca, u2, v2))
            # yChromaOffset has no effect for 4:2:2.
            self.assertEqual(
                sample_packed_bits(fmt, pb, w2, h2,
                                   make_config(MODEL_YCBCR_601,
                                               x_cosited=True,
                                               y_cosited=True), u2, v2),
                sample_packed_bits(fmt, pb, w2, h2,
                                   make_config(MODEL_YCBCR_601,
                                               x_cosited=True,
                                               y_cosited=False), u2, v2))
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

        # High-bit 10/12/16-bit sampling uses raw-domain filtering and the
        # per-depth range expansion; nearest at a 4:4:4 texel centre equals
        # direct conversion of that texel.
        for bits, fmt3, fmt2 in ((10, 106, 117), (12, 111, 118),
                                 (16, 116, 119)):
            maxv = (1 << bits) - 1
            w2, h2 = 4, 2
            luma2 = [(10 + i * 13) % (maxv + 1) for i in range(w2 * h2)]
            chroma2 = [((x * 31 + y * 17) % (maxv + 1),
                        (x * 7 + y * 41) % (maxv + 1))
                       for y in range(h2) for x in range(w2)]
            cfg444 = make_config(MODEL_YCBCR_709)
            u2 = f32_bits((2 + 0.5) / w2)
            v2 = f32_bits((1 + 0.5) / h2)
            self.assertEqual(
                sample_bits(fmt3, luma2, chroma2, w2, h2, cfg444, u2, v2),
                convert_bits(cfg444, luma2[1 * w2 + 2],
                             chroma2[1 * w2 + 2][0],
                             chroma2[1 * w2 + 2][1], bits))
            # Optional high-bit 2-plane 4:4:4 has a full-size interleaved
            # chroma plane and samples identically to the 3-plane layout.
            self.assertEqual(
                sample_bits(fmt2, luma2, chroma2, w2, h2, cfg444, u2, v2),
                sample_bits(fmt3, luma2, chroma2, w2, h2, cfg444, u2, v2))
            self.assertEqual(
                sample_bits(fmt2, luma2, chroma2, w2, h2,
                            make_config(MODEL_YCBCR_601, chroma_linear=True),
                            f32_bits(1.25 / w2), f32_bits(1.75 / h2)),
                sample_bits(fmt3, luma2, chroma2, w2, h2,
                            make_config(MODEL_YCBCR_601, chroma_linear=True),
                            f32_bits(1.25 / w2), f32_bits(1.75 / h2)))
        # High-bit linear filtering retains Q16 fractional raw precision;
        # a 50% blend of raw 0 and 1023 is exactly 0.5 in RGB identity.
        half_q16 = bilin_q16(0, 1023, 0, 1023, 32768, 0, 10)
        self.assertEqual(half_q16, 511 * 65536 + 32768)
        self.assertEqual(
            convert_q16_bits(make_config(MODEL_RGB_IDENTITY), half_q16,
                             0, 0, bits=10)[1],
            f32_bits(0.5))
        # 10-bit 2-plane 4:2:0 linear vs nearest differs in raw weight math.
        luma10 = [64 + (x * 37 + y * 53 + 17) % 876
                  for y in range(h) for x in range(w)]
        chroma10 = [((512 + (x * 61 + y * 29 + 91) % 400) & 0x3FF,
                     (512 + (x * 23 + y * 71 + 141) % 400) & 0x3FF)
                    for y in range(h // 2) for x in range(w // 2)]
        cfg10 = make_config(MODEL_YCBCR_2020, narrow=True)
        self.assertNotEqual(
            sample_bits(102, luma10, chroma10, w, h, cfg10, ub, vb),
            sample_bits(102, luma10, chroma10, w, h,
                        make_config(MODEL_YCBCR_2020, narrow=False,
                                    chroma_linear=True), ub, vb))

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
        # Packed 422 clamp/border coordinates stay in the normalized domain.
        for fmt in (167, 169, 171, 173):
            bits, _b = PACKED422_FORMATS[fmt]
            bps = 1 if bits == 8 else 2
            maxv = (1 << bits) - 1
            w2, h2 = 8, 4
            pitch = (w2 // 2) * packed_block_bytes(fmt)
            block = packed_block_bytes(fmt)
            buf = bytearray(pitch * h2)
            for y in range(h2):
                for xb in range(w2 // 2):
                    for k in range(4):
                        raw = (xb * 71 + y * 19 + k * 43 + 5) % (maxv + 1)
                        off = y * pitch + xb * block + k * bps
                        if bps == 1:
                            buf[off] = raw
                        else:
                            buf[off] = raw & 0xFF
                            buf[off + 1] = raw >> 8
            pb = bytes(buf)
            cwp = make_config(MODEL_YCBCR_709, narrow=True,
                              chroma_linear=True)
            for ub, vb in [(f32_bits(-0.5), f32_bits(-0.5)),
                           (f32_bits(1.5), f32_bits(1.5)),
                           (f32_bits(0.0), f32_bits(1.0))]:
                outb = sample_packed_bits(fmt, pb, w2, h2, cwp, ub, vb)
                self.assertTrue(all(0.0 <= bits_f32(c) <= 1.0
                                    for c in outb[:3]))
                self.assertEqual(bits_f32(outb[3]), 1.0)
        # High-bit clamp and extreme coordinates stay in the normalized domain.
        luma16 = [(x * 4095 + 17) & 0xFFFF for x in range(8)] * 8
        chroma16 = [((0x8000 + x * 1000) & 0xFFFF,
                     (0x8000 - x * 1000) & 0xFFFF)
                    for _ in range(4) for x in range(4)]
        cw16 = make_config(MODEL_YCBCR_709, narrow=True, chroma_linear=True)
        for ub, vb in [(f32_bits(-0.5), f32_bits(-0.5)),
                       (f32_bits(1.5), f32_bits(1.5))]:
            bits = sample_bits(112, luma16, chroma16, 8, 8, cw16, ub, vb)
            self.assertTrue(all(0.0 <= bits_f32(c) <= 1.0 for c in bits[:3]))
            self.assertEqual(bits_f32(bits[3]), 1.0)


if __name__ == "__main__":
    unittest.main()
