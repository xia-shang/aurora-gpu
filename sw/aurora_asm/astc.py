"""Exact bounded Khronos ASTC 2D block decoder (G6.6h/r/r.2).

This module is the normative integer contract shared bit-for-bit with
``hw/src/main/scala/aurora/TextureUnit.scala`` and
``sw/vulkan/src/backend/astc_decode.h``.  It implements a documented bounded
subset of the public Khronos ASTC specification:

* all 14 standard 2D footprints (4x4, 5x4, 5x5, 6x5, 6x6, 8x5, 8x6, 8x8,
  10x5, 10x6, 10x8, 10x10, 12x10, 12x12) plus a bounded set of eight
  non-standard 2D footprints (6x4, 4x6, 7x5, 8x7, 9x8, 9x9, 11x9, 11x11)
  in UNORM and sRGB variants (16-byte blocks);
* 2D LDR void-extent blocks with UNORM16 colour and extent validation;
* all 2D block modes whose weight grid fits the footprint, using all 12
  weight ranges and the 24..96-bit weight-stream bound;
* 1, 2, 3 or 4 partitions (dual-plane with 4 partitions and more than 18
  endpoint integers remain loudly rejected), partition selection via hash52,
  shared CEM or generic per-partition class/M CEM selection;
* dual-plane weights with the 2-bit component selector;
* LDR endpoint modes 0, 1, 4, 5, 6, 8, 9, 10, 12 and 13 (direct and
  base+offset), including blue contraction and exact integer endpoint /
  weight unquantization and bilinear weight infill;
* exact LDR endpoint interpolation, with the specification's separate sRGB
  endpoint expansion (``<<8 | 0x80``) and linear bit replication;
* opt-in bounded HDR profile decode (``hdr=True``): HDR endpoint modes 2, 3,
  7, 11, 14, 15 and HDR void-extent blocks, using the specification's exact
  integer LNS endpoint/interpolation and FP16 intermediate.  The bounded
  RGBA8 pipeline converts the FP16 result to saturated UNORM8 with exact
  integer round-to-nearest (negative clamps to 0, >=1.0/Inf/NaN clamps to
  255).  LDR endpoint modes inside an HDR-profile decode remain valid and
  produce the same linear bytes.
* bounded ASTC HDR RGBA16F readback/sampling decode (``decode_hdr_f16``):
  additive descriptor format IDs 64..77 map the 14 standard 2D footprints
  (4x4..12x12, non-sRGB) to the HDR profile and return four IEEE-754 binary16
  words.  LNS channels use the exact ASTC LNS->FP16 contract; LNS-off (LDR and
  CEM14 alpha) 16-bit linear channels map to FP16 by exact integer
  round-to-nearest-even of ``C / 65536``; HDR void-extent returns the raw
  FP16 words and LDR void-extent expands its UNORM8 bytes through
  ``(c<<8)|c``.  Dual-plane blocks, non-standard footprints, 3D/volume use and
  odd/out-of-range additive IDs are rejected loudly.  ``half_to_f32_bits``
  is the exact shared binary16->binary32 bit conversion used by the TMU,
  emulator and RefBackend sampling output for these formats.  The RGBA8 and
  HDR-profile-to-UNORM8 ``decode`` paths are unchanged.
* opt-in bounded compressed-volume decode (``volume=True``): 2D-slice
  compressed volumes may use the 14 standard 2D ASTC footprints (format IDs
  16..43, UNORM/sRGB).  Non-standard volume footprints (44..59), reserved IDs
  60..63, HDR-profile/HDR endpoint blocks and dual-plane blocks are rejected
  loudly for volumes.  The per-texel block decoder is identical to the 2D
  slice contract; volume z-slice selection, padded edge blocks and mip
  geometry live in the TMU/emulator/RefBackend/ICD path.

By default (``hdr=False``) HDR endpoint modes and HDR void-extent blocks,
dual-plane 4-partition blocks, blocks requiring more than 18 endpoint
integers, reserved footprints and every illegal block encoding raise
``AstcError`` so the RTL, emulator and host backend reject deterministically
instead of returning garbage.

The API consumes a 16-byte block and the texel's block-local coordinates
``(x, y)`` in the range ``0..bw-1`` / ``0..bh-1`` and returns RGBA8 encoded
values.  For sRGB blocks the returned RGB bytes are still sRGB-encoded; the
sampler applies the shared sRGB LUT after filtering, matching the BC sRGB
contract.
"""

from __future__ import annotations

__all__ = ["AstcError", "is_astc", "is_astc_hdr_f16", "is_volume_format",
           "block_dims", "block_bytes", "unorm16_to_half",
           "half_to_f32_bits", "decode", "decode_hdr_f16"]


class AstcError(ValueError):
    """Raised for illegal or out-of-subset ASTC block encodings."""


_ASTC_DIMS = {
    16: (4, 4), 17: (4, 4),
    18: (6, 6), 19: (6, 6),
    20: (8, 8), 21: (8, 8),
    22: (5, 4), 23: (5, 4),
    24: (5, 5), 25: (5, 5),
    26: (6, 5), 27: (6, 5),
    28: (8, 5), 29: (8, 5),
    30: (8, 6), 31: (8, 6),
    32: (10, 5), 33: (10, 5),
    34: (10, 6), 35: (10, 6),
    36: (10, 8), 37: (10, 8),
    38: (10, 10), 39: (10, 10),
    40: (12, 10), 41: (12, 10),
    42: (12, 12), 43: (12, 12),
    # G6.6r.2 bounded non-standard 2D footprints (even UNORM, odd sRGB).
    44: (6, 4), 45: (6, 4),
    46: (4, 6), 47: (4, 6),
    48: (7, 5), 49: (7, 5),
    50: (8, 7), 51: (8, 7),
    52: (9, 8), 53: (9, 8),
    54: (9, 9), 55: (9, 9),
    56: (11, 9), 57: (11, 9),
    58: (11, 11), 59: (11, 11),
}

# G6.6r.6 additive internal descriptor formats: 64..77 select the 14 standard
# 2D footprints as ASTC HDR-profile RGBA16F surfaces (no sRGB; nearest TEX/TLD).
# Map each additive ID to its standard footprint ID (the even member of each
# 16/17..42/43 pair) so footprint/infill logic is shared verbatim.
_HDR_F16_TO_STD = {
    64: 16, 65: 18, 66: 20, 67: 22, 68: 24, 69: 26, 70: 28,
    71: 30, 72: 32, 73: 34, 74: 36, 75: 38, 76: 40, 77: 42,
}
for _hdr_fmt, _std_fmt in _HDR_F16_TO_STD.items():
    _ASTC_DIMS[_hdr_fmt] = _ASTC_DIMS[_std_fmt]


def is_astc(fmt: int) -> bool:
    return 16 <= fmt <= 59


def is_astc_hdr_f16(fmt: int) -> bool:
    """True for additive internal ASTC HDR RGBA16F format IDs 64..77."""
    return 64 <= fmt <= 77


def is_volume_format(fmt: int) -> bool:
    """True for the standard 2D ASTC footprints allowed in 2D-slice volumes."""
    return 16 <= fmt <= 43


def block_dims(fmt: int) -> tuple[int, int]:
    if fmt not in _ASTC_DIMS:
        raise ValueError(f"format {fmt} is not a supported ASTC format")
    return _ASTC_DIMS[fmt]


def block_bytes(fmt: int) -> int:
    if not is_astc(fmt):
        raise ValueError(f"format {fmt} is not ASTC")
    return 16


# ---------------------------------------------------------------------------
# Integer sequence encoding (BISE) and unquantization.
# ---------------------------------------------------------------------------
# Endpoint value ranges in descending size order.  Each entry is
# (max_value, trits, quints, bits, range_kind).  range_kind indexes the
# unquantization tables below.
_EP_RANGES = [
    (255, 0, 0, 8),
    (191, 1, 0, 6),
    (159, 0, 1, 5),
    (127, 0, 0, 7),
    (95, 1, 0, 5),
    (79, 0, 1, 4),
    (63, 0, 0, 6),
    (47, 1, 0, 4),
    (39, 0, 1, 3),
    (31, 0, 0, 5),
    (23, 1, 0, 3),
    (19, 0, 1, 2),
    (15, 0, 0, 4),
    (11, 1, 0, 2),
    (9, 0, 1, 1),
    (7, 0, 0, 3),
    (5, 1, 0, 1),
    (3, 0, 0, 2),
    (1, 0, 0, 1),
]


def _bits(stream: int, pos: int, n: int) -> int:
    return (stream >> pos) & ((1 << n) - 1)


def _decode_trits(T: int) -> tuple[int, int, int, int, int]:
    t = [0] * 5
    if ((T >> 2) & 7) == 7:
        C = (((T >> 5) & 7) << 2) | (T & 3)
        t[4] = t[3] = 2
    else:
        C = T & 0x1F
        if ((T >> 5) & 3) == 3:
            t[4] = 2
            t[3] = (T >> 7) & 1
        else:
            t[4] = (T >> 7) & 1
            t[3] = (T >> 5) & 3
    if (C & 3) == 3:
        t[2] = 2
        t[1] = (C >> 4) & 1
        c3 = (C >> 3) & 1
        c2 = (C >> 2) & 1
        t[0] = (c3 << 1) | (c2 & (c3 ^ 1))
    elif ((C >> 2) & 3) == 3:
        t[2] = 2
        t[1] = 2
        t[0] = C & 3
    else:
        t[2] = (C >> 4) & 1
        t[1] = (C >> 2) & 3
        c1 = (C >> 1) & 1
        c0 = C & 1
        t[0] = (c1 << 1) | (c0 & (c1 ^ 1))
    return t[0], t[1], t[2], t[3], t[4]


def _decode_quints(Q: int) -> tuple[int, int, int]:
    if ((Q >> 1) & 3) == 3 and ((Q >> 5) & 3) == 0:
        q0 = Q & 1
        q2 = (q0 << 2) | ((((Q >> 4) & 1) & (q0 ^ 1)) << 1) | \
            (((Q >> 3) & 1) & (q0 ^ 1))
        return 4, 4, q2
    if ((Q >> 1) & 3) == 3:
        q2 = 4
        C = (((Q >> 3) & 3) << 3) | ((((Q >> 5) ^ 3) & 3) << 1) | (Q & 1)
    else:
        q2 = (Q >> 5) & 3
        C = Q & 0x1F
    if (C & 7) == 5:
        q1 = 4
        q0 = (C >> 3) & 3
    else:
        q1 = (C >> 3) & 3
        q0 = C & 7
    return q0, q1, q2


def bise_value(stream: int, index: int, trits: int, quints: int,
               nbits: int) -> int:
    """Decode value ``index`` from a BISE bit stream (bit 0 = stream LSB)."""
    if trits == 0 and quints == 0:
        return _bits(stream, index * nbits, nbits)
    if trits:
        block_bits = 8 + 5 * nbits
        base = (index // 5) * block_bits
        sub = index % 5
        m = [0] * 5
        m[0] = _bits(stream, base, nbits)
        m[1] = _bits(stream, base + nbits + 2, nbits)
        m[2] = _bits(stream, base + 2 * nbits + 4, nbits)
        m[3] = _bits(stream, base + 3 * nbits + 5, nbits)
        m[4] = _bits(stream, base + 4 * nbits + 7, nbits)
        T = 0
        T |= _bits(stream, base + nbits, 2)
        T |= _bits(stream, base + 2 * nbits + 2, 2) << 2
        T |= _bits(stream, base + 3 * nbits + 4, 1) << 4
        T |= _bits(stream, base + 4 * nbits + 5, 2) << 5
        T |= _bits(stream, base + 5 * nbits + 7, 1) << 7
        tt = _decode_trits(T)
        return (tt[sub] << nbits) | m[sub]
    # quint
    block_bits = 7 + 3 * nbits
    base = (index // 3) * block_bits
    sub = index % 3
    m = [0] * 3
    m[0] = _bits(stream, base, nbits)
    m[1] = _bits(stream, base + nbits + 3, nbits)
    m[2] = _bits(stream, base + 2 * nbits + 5, nbits)
    Q = 0
    Q |= _bits(stream, base + nbits, 3)
    Q |= _bits(stream, base + 2 * nbits + 3, 2) << 3
    Q |= _bits(stream, base + 3 * nbits + 5, 2) << 5
    qq = _decode_quints(Q)
    return (qq[sub] << nbits) | m[sub]


def _bitcost(count: int, trits: int, quints: int, nbits: int) -> int:
    return ((count * 8 * trits + 4) // 5 +
            (count * 7 * quints + 2) // 3 +
            count * nbits)


def _replicate_bits(value: int, n: int, out_bits: int) -> int:
    if n >= out_bits:
        return value & ((1 << out_bits) - 1)
    out = 0
    for i in range(out_bits):
        src = (n - 1) - (i % n)
        out = (out << 1) | ((value >> src) & 1)
    return out


def _unquant_color(value: int, trits: int, quints: int,
                   nbits: int) -> int:
    if trits == 0 and quints == 0:
        return _replicate_bits(value, nbits, 8)
    a = value & 1
    A = 0x1FF if a else 0
    hi = value >> nbits
    if trits:
        D = hi
        if nbits == 1:      # 0..5
            B, C = 0, 204
        elif nbits == 2:    # 0..11
            b = value & 2
            B, C = (0x116 if b else 0), 93
        elif nbits == 3:    # 0..23
            c = (value >> 2) & 1
            b = (value >> 1) & 1
            B = (0x10A if c else 0) | (0x85 if b else 0)
            C = 44
        elif nbits == 4:    # 0..47
            d = (value >> 3) & 1
            c = (value >> 2) & 1
            b = (value >> 1) & 1
            B = ((0x104 if d else 0) | (0x82 if c else 0) |
                 (0x41 if b else 0))
            C = 22
        elif nbits == 5:    # 0..95
            e = (value >> 4) & 1
            d = (value >> 3) & 1
            c = (value >> 2) & 1
            b = (value >> 1) & 1
            B = ((0x102 if e else 0) | (0x81 if d else 0) |
                 (0x40 if c else 0) | (0x20 if b else 0))
            C = 11
        else:               # 0..191, nbits 6
            f = (value >> 5) & 1
            e = (value >> 4) & 1
            d = (value >> 3) & 1
            c = (value >> 2) & 1
            b = (value >> 1) & 1
            B = ((0x101 if f else 0) | (0x80 if e else 0) |
                 (0x40 if d else 0) | (0x20 if c else 0) |
                 (0x10 if b else 0))
            C = 5
    else:
        D = hi
        if nbits == 1:      # 0..9
            B, C = 0, 113
        elif nbits == 2:    # 0..19
            b = value & 2
            B, C = (0x10C if b else 0), 54
        elif nbits == 3:    # 0..39
            c = (value >> 2) & 1
            b = (value >> 1) & 1
            B = (0x105 if c else 0) | (0x82 if b else 0)
            C = 26
        elif nbits == 4:    # 0..79
            d = (value >> 3) & 1
            c = (value >> 2) & 1
            b = (value >> 1) & 1
            B = ((0x102 if d else 0) | (0x81 if c else 0) |
                 (0x40 if b else 0))
            C = 13
        elif nbits == 5:    # 0..159
            e = (value >> 4) & 1
            d = (value >> 3) & 1
            c = (value >> 2) & 1
            b = (value >> 1) & 1
            B = ((0x101 if e else 0) | (0x80 if d else 0) |
                 (0x40 if c else 0) | (0x20 if b else 0))
            C = 6
        else:
            raise AstcError("invalid endpoint quint range")
    T = D * C + B
    T ^= A
    return (A & 0x80) | ((T >> 2) & 0x7F)


def _unquant_weight(value: int, trits: int, quints: int,
                    nbits: int) -> int:
    if trits == 0 and quints == 0:
        unq = _replicate_bits(value, nbits, 6)
    elif trits and nbits == 0:
        unq = (0, 32, 63)[value & 3] if value < 3 else 63
    elif quints and nbits == 0:
        unq = (0, 16, 32, 47, 63)[value & 7] if value < 5 else 63
    else:
        a = value & 1
        A = 0x7F if a else 0
        D = value >> nbits
        if trits:
            if nbits == 1:      # 0..5
                B, C = 0, 50
            elif nbits == 2:    # 0..11
                b = (value >> 1) & 1
                B, C = (0x45 if b else 0), 23
            elif nbits == 3:    # 0..23
                c = (value >> 2) & 1
                b = (value >> 1) & 1
                B = (0x42 if c else 0) | (0x21 if b else 0)
                C = 11
            else:
                raise AstcError("invalid weight trit range")
        else:
            if nbits == 1:      # 0..9
                B, C = 0, 28
            elif nbits == 2:    # 0..19
                b = (value >> 1) & 1
                B, C = (0x42 if b else 0), 13
            else:
                raise AstcError("invalid weight quint range")
        T = D * C + B
        T ^= A
        unq = ((A & 0x20) | ((T >> 2) & 0x1F)) & 0x3F
    if unq > 32:
        unq += 1
    return unq


# ---------------------------------------------------------------------------
# Block mode and configuration parsing.
# ---------------------------------------------------------------------------

def _parse_block_mode(mode: int, bw: int, bh: int):
    # Returns (Ww, Wh, planes, P, rho, D) or raises AstcError.
    dp = (mode >> 10) & 1
    p = (mode >> 9) & 1
    low = mode & 3
    b3 = (mode >> 3) & 1
    b2 = (mode >> 2) & 1
    rho0 = (mode >> 4) & 1
    if low != 0:
        # first five rows: bits1..0 = rho2,rho1 (not both zero)
        rho2 = (mode >> 1) & 1
        rho1 = mode & 1
        rho = (rho2 << 2) | (rho1 << 1) | rho0
        if (b3, b2) == (0, 0):
            Wf, Hf = (mode >> 7) & 3, (mode >> 5) & 3
            Ww, Wh = Wf + 4, Hf + 2
        elif (b3, b2) == (0, 1):
            Wf, Hf = (mode >> 7) & 3, (mode >> 5) & 3
            Ww, Wh = Wf + 8, Hf + 2
        elif (b3, b2) == (1, 0):
            Hf, Wf = (mode >> 7) & 3, (mode >> 5) & 3
            Ww, Wh = Wf + 2, Hf + 8
        else:
            if ((mode >> 8) & 1) == 0:
                Hf = (mode >> 7) & 1
                Wf = (mode >> 5) & 3
                Ww, Wh = Wf + 2, Hf + 6
            else:
                Wf = (mode >> 7) & 1
                Hf = (mode >> 5) & 3
                Ww, Wh = Wf + 2, Hf + 2
        return Ww, Wh, (2 if dp else 1), p, rho, dp
    # low bits 00
    rho0 = (mode >> 4) & 1
    rho2 = (mode >> 3) & 1
    rho1 = (mode >> 2) & 1
    rho = (rho2 << 2) | (rho1 << 1) | rho0
    b8 = (mode >> 8) & 1
    b7 = (mode >> 7) & 1
    b6 = (mode >> 6) & 1
    b5 = (mode >> 5) & 1
    if b8 == 1 and b7 == 0:
        # row10: bits10..9 = H, bits6..5 = W, D=0, P=0
        Hf = (mode >> 9) & 3
        Wf = (mode >> 5) & 3
        return Wf + 6, Hf + 6, 1, 0, rho, 0
    if b8 == 1 and b7 == 1:
        if b6 == 0:
            if b5 == 0:
                return 6, 10, (2 if dp else 1), p, rho, dp
            return 10, 6, (2 if dp else 1), p, rho, dp
        raise AstcError("reserved 2D block mode")
    if b8 == 0:
        if b7 == 0:
            Hf = (mode >> 5) & 3
            return 12, Hf + 2, (2 if dp else 1), p, rho, dp
        Wf = (mode >> 5) & 3
        return Wf + 2, 12, (2 if dp else 1), p, rho, dp
    raise AstcError("reserved 2D block mode")


def _weight_range_params(p: int, rho: int):
    # Returns (trits, quints, bits).
    table = {
        (0, 2): (0, 0, 1), (0, 3): (1, 0, 0), (0, 4): (0, 0, 2),
        (0, 5): (0, 1, 0), (0, 6): (1, 0, 1), (0, 7): (0, 0, 3),
        (1, 2): (0, 1, 1), (1, 3): (1, 0, 2), (1, 4): (0, 0, 4),
        (1, 5): (0, 1, 2), (1, 6): (1, 0, 3), (1, 7): (0, 0, 5),
    }
    if rho < 2:
        raise AstcError("invalid weight range rho")
    return table[(p, rho)]


def _endpoint_mode_vals(cem: int) -> int:
    return 2 * ((cem >> 2) + 1)


def _decode_endpoints(cem: int, v: list[int]):
    def bt(a: int, b: int) -> tuple[int, int]:
        # bit_transfer_signed(a, b): both modified, a becomes signed -32..31
        b = (b >> 1) | (a & 0x80)
        a = (a >> 1) & 0x3F
        if a & 0x20:
            a -= 0x40
        return a, b

    def clamp(x: int) -> int:
        return 0 if x < 0 else (255 if x > 255 else x)

    def bc(r: int, g: int, bl: int, a: int):
        return ((r + bl) >> 1, (g + bl) >> 1, bl, a)

    if cem == 0:
        e0 = (v[0], v[0], v[0], 255)
        e1 = (v[1], v[1], v[1], 255)
    elif cem == 1:
        L0 = (v[0] >> 2) | (v[1] & 0xC0)
        L1 = min(255, L0 + (v[1] & 0x3F))
        e0 = (L0, L0, L0, 255)
        e1 = (L1, L1, L1, 255)
    elif cem == 4:
        e0 = (v[0], v[0], v[0], v[2])
        e1 = (v[1], v[1], v[1], v[3])
    elif cem == 5:
        a, b0 = bt(v[1], v[0])
        c, b2 = bt(v[3], v[2])
        e0 = (clamp(b0), clamp(b0), clamp(b0), clamp(b2))
        e1 = (clamp(b0 + a), clamp(b0 + a), clamp(b0 + a), clamp(b2 + c))
    elif cem == 6:
        e0 = (v[0] * v[3] >> 8, v[1] * v[3] >> 8, v[2] * v[3] >> 8, 255)
        e1 = (v[0], v[1], v[2], 255)
    elif cem == 8:
        s0 = v[0] + v[2] + v[4]
        s1 = v[1] + v[3] + v[5]
        if s1 >= s0:
            e0 = (v[0], v[2], v[4], 255)
            e1 = (v[1], v[3], v[5], 255)
        else:
            e0 = bc(v[1], v[3], v[5], 255)
            e1 = bc(v[0], v[2], v[4], 255)
    elif cem == 9:
        a0, b0 = bt(v[1], v[0])
        a2, b2 = bt(v[3], v[2])
        a4, b4 = bt(v[5], v[4])
        if a0 + a2 + a4 >= 0:
            e0 = (b0, b2, b4, 255)
            e1 = (b0 + a0, b2 + a2, b4 + a4, 255)
        else:
            e0 = bc(b0 + a0, b2 + a2, b4 + a4, 255)
            e1 = bc(b0, b2, b4, 255)
        e0 = tuple(clamp(x) for x in e0)
        e1 = tuple(clamp(x) for x in e1)
    elif cem == 10:
        e0 = (v[0] * v[3] >> 8, v[1] * v[3] >> 8, v[2] * v[3] >> 8, v[4])
        e1 = (v[0], v[1], v[2], v[5])
    elif cem == 12:
        s0 = v[0] + v[2] + v[4]
        s1 = v[1] + v[3] + v[5]
        if s1 >= s0:
            e0 = (v[0], v[2], v[4], v[6])
            e1 = (v[1], v[3], v[5], v[7])
        else:
            e0 = bc(v[1], v[3], v[5], v[7])
            e1 = bc(v[0], v[2], v[4], v[6])
    elif cem == 13:
        a0, b0 = bt(v[1], v[0])
        a2, b2 = bt(v[3], v[2])
        a4, b4 = bt(v[5], v[4])
        a6, b6 = bt(v[7], v[6])
        if a0 + a2 + a4 >= 0:
            e0 = (b0, b2, b4, b6)
            e1 = (b0 + a0, b2 + a2, b4 + a4, b6 + a6)
        else:
            e0 = bc(b0 + a0, b2 + a2, b4 + a4, b6 + a6)
            e1 = bc(b0, b2, b4, b6)
        e0 = tuple(clamp(x) for x in e0)
        e1 = tuple(clamp(x) for x in e1)
    else:
        raise AstcError(f"unsupported endpoint mode {cem}")
    return e0, e1


def _hash52(p: int) -> int:
    p &= 0xFFFFFFFF
    p ^= p >> 15
    p = (p - ((p << 17) & 0xFFFFFFFF)) & 0xFFFFFFFF
    p = (p + ((p << 7) & 0xFFFFFFFF)) & 0xFFFFFFFF
    p = (p + ((p << 4) & 0xFFFFFFFF)) & 0xFFFFFFFF
    p ^= p >> 5
    p = (p + ((p << 16) & 0xFFFFFFFF)) & 0xFFFFFFFF
    p ^= p >> 7
    p ^= p >> 3
    p ^= (p << 6) & 0xFFFFFFFF
    p ^= p >> 17
    return p & 0xFFFFFFFF


def select_partition(seed: int, x: int, y: int, z: int,
                     partitioncount: int, small_block: int) -> int:
    if small_block:
        x <<= 1
        y <<= 1
        z <<= 1
    seed = (seed + (partitioncount - 1) * 1024) & 0xFFFFFFFF
    rnum = _hash52(seed)
    s = [(rnum >> (4 * i)) & 0xF for i in range(8)]
    s += [(rnum >> 18) & 0xF, (rnum >> 22) & 0xF,
          (rnum >> 26) & 0xF, (((rnum >> 30) | (rnum << 2)) & 0xF)]
    s = [(v * v) & 0xFF for v in s]
    if seed & 1:
        sh1 = 4 if (seed & 2) else 5
        sh2 = 6 if partitioncount == 3 else 5
    else:
        sh1 = 6 if partitioncount == 3 else 5
        sh2 = 4 if (seed & 2) else 5
    sh3 = sh1 if (seed & 0x10) else sh2
    for i in (0, 2, 4, 6):
        s[i] >>= sh1
    for i in (1, 3, 5, 7):
        s[i] >>= sh2
    for i in (8, 9, 10, 11):
        s[i] >>= sh3
    a = (s[0] * x + s[1] * y + s[10] * z + (rnum >> 14)) & 0x3F
    b = (s[2] * x + s[3] * y + s[11] * z + (rnum >> 10)) & 0x3F
    c = (s[4] * x + s[5] * y + s[8] * z + (rnum >> 6)) & 0x3F
    d = (s[6] * x + s[7] * y + s[9] * z + (rnum >> 2)) & 0x3F
    if partitioncount < 4:
        d = 0
    if partitioncount < 3:
        c = 0
    if a >= b and a >= c and a >= d:
        return 0
    if b >= c and b >= d:
        return 1
    if c >= d:
        return 2
    return 3


def _clamp12(x: int) -> int:
    return 0 if x < 0 else (4095 if x > 4095 else x)


def _hdr_rgb_unpack(v: list[int]):
    """Exact integer ASTC HDR RGB direct/base+scale decoder (CEM 7/11/14/15).

    Returns two RGB endpoint triplets as 16-bit endpoint values: the 12-bit
    LNS component shifted left by 4, matching the specification endpoint
    representation before interpolation."""
    v0, v1, v2, v3, v4, v5 = v[:6]
    modeval = ((v1 & 0x80) >> 7) | (((v2 & 0x80) >> 7) << 1) | \
        (((v3 & 0x80) >> 7) << 2)
    majcomp = ((v4 & 0x80) >> 7) | (((v5 & 0x80) >> 7) << 1)
    if majcomp == 3:
        return ((v0 << 8, v2 << 8, (v4 & 0x7F) << 9),
                (v1 << 8, v3 << 8, (v5 & 0x7F) << 9))
    a = v0 | ((v1 & 0x40) << 2)
    b0 = v2 & 0x3F
    b1 = v3 & 0x3F
    c = v1 & 0x3F
    d0 = v4 & 0x7F
    d1 = v5 & 0x7F
    dbits = (7, 6, 7, 6, 5, 6, 5, 6)[modeval]
    bit0 = (v2 >> 6) & 1
    bit1 = (v3 >> 6) & 1
    bit2 = (v4 >> 6) & 1
    bit3 = (v5 >> 6) & 1
    bit4 = (v4 >> 5) & 1
    bit5 = (v5 >> 5) & 1
    ohmod = 1 << modeval
    if ohmod & 0xA4:
        a |= bit0 << 9
    if ohmod & 0x08:
        a |= bit2 << 9
    if ohmod & 0x50:
        a |= bit4 << 9
    if ohmod & 0x50:
        a |= bit5 << 10
    if ohmod & 0xA0:
        a |= bit1 << 10
    if ohmod & 0xC0:
        a |= bit2 << 11
    if ohmod & 0x04:
        c |= bit1 << 6
    if ohmod & 0xE8:
        c |= bit3 << 6
    if ohmod & 0x20:
        c |= bit2 << 7
    if ohmod & 0x5B:
        b0 |= bit0 << 6
        b1 |= bit1 << 6
    if ohmod & 0x12:
        b0 |= bit2 << 7
        b1 |= bit3 << 7
    if ohmod & 0xAF:
        d0 |= bit4 << 5
        d1 |= bit5 << 5
    if ohmod & 0x05:
        d0 |= bit2 << 6
        d1 |= bit3 << 6
    def sext(x: int, bits: int) -> int:
        x &= (1 << bits) - 1
        if x & (1 << (bits - 1)):
            x -= 1 << bits
        return x
    d0 = sext(d0, dbits)
    d1 = sext(d1, dbits)
    shamt = (modeval >> 1) ^ 3
    a <<= shamt
    b0 <<= shamt
    b1 <<= shamt
    c <<= shamt
    d0 <<= shamt
    d1 <<= shamt
    red1 = a
    green1 = a - b0
    blue1 = a - b1
    red0 = a - c
    green0 = a - b0 - c - d0
    blue0 = a - b1 - c - d1
    red0, green0, blue0 = _clamp12(red0), _clamp12(green0), _clamp12(blue0)
    red1, green1, blue1 = _clamp12(red1), _clamp12(green1), _clamp12(blue1)
    if majcomp == 1:
        red0, green0 = green0, red0
        red1, green1 = green1, red1
    elif majcomp == 2:
        red0, blue0 = blue0, red0
        red1, blue1 = blue1, red1
    return ((red0 << 4, green0 << 4, blue0 << 4),
            (red1 << 4, green1 << 4, blue1 << 4))


def _hdr_alpha_unpack(v6: int, v7: int):
    modeval = ((v6 >> 7) & 1) | ((v7 >> 6) & 2)
    v6 &= 0x7F
    v7 &= 0x7F
    if modeval == 3:
        return v6 << 9, v7 << 9
    v6 |= (v7 << (modeval + 1)) & 0x780
    v7 &= 0x3F >> modeval
    v7 ^= 0x20 >> modeval
    v7 -= 0x20 >> modeval
    v6 <<= 4 - modeval
    v7 <<= 4 - modeval
    v7 = 0 if v6 + v7 < 0 else (0xFFF if v6 + v7 > 0xFFF else v6 + v7)
    return v6 << 4, v7 << 4


def _decode_endpoints_ext(cem: int, v: list[int], srgb: bool, hdr: bool):
    """Return 16-bit endpoints + per-channel LNS flags for one partition."""
    ldr_cems = (0, 1, 4, 5, 6, 8, 9, 10, 12, 13)
    if cem in ldr_cems:
        e0, e1 = _decode_endpoints(cem, v)
        e0_16, e1_16 = [], []
        for ch in range(4):
            if srgb and ch != 3:
                e0_16.append((e0[ch] << 8) | 0x80)
                e1_16.append((e1[ch] << 8) | 0x80)
            else:
                e0_16.append((e0[ch] << 8) | e0[ch])
                e1_16.append((e1[ch] << 8) | e1[ch])
        return e0_16, e1_16, [False, False, False, False]
    if not hdr or cem not in (2, 3, 7, 11, 14, 15):
        raise AstcError(f"unsupported or reserved endpoint mode {cem}")
    if cem == 2:
        v0, v1 = v[0], v[1]
        if v1 >= v0:
            y0, y1 = v0 << 4, v1 << 4
        else:
            y0, y1 = (v1 << 4) + 8, (v0 << 4) - 8
        e0 = [y0 << 4] * 3 + [0x7800]
        e1 = [y1 << 4] * 3 + [0x7800]
        return e0, e1, [True, True, True, True]
    if cem == 3:
        v0, v1 = v[0], v[1]
        if v0 & 0x80:
            y0 = ((v1 & 0xE0) << 4) | ((v0 & 0x7F) << 2)
            d = (v1 & 0x1F) << 2
        else:
            y0 = ((v1 & 0xF0) << 4) | ((v0 & 0x7F) << 1)
            d = (v1 & 0x0F) << 1
        y1 = min(0xFFF, y0 + d)
        e0 = [y0 << 4] * 3 + [0x7800]
        e1 = [y1 << 4] * 3 + [0x7800]
        return e0, e1, [True, True, True, True]
    if cem == 7:
        v0, v1, v2, v3 = v[0], v[1], v[2], v[3]
        modeval = ((v0 & 0xC0) >> 6) | ((v1 & 0x80) >> 5) | \
            ((v2 & 0x80) >> 4)
        if (modeval & 0xC) != 0xC:
            majcomp = modeval >> 2
            mode = modeval & 3
        elif modeval != 0xF:
            majcomp = modeval & 3
            mode = 4
        else:
            majcomp = 0
            mode = 5
        red = v0 & 0x3F
        green = v1 & 0x1F
        blue = v2 & 0x1F
        scale = v3 & 0x1F
        bit0 = (v1 >> 6) & 1
        bit1 = (v1 >> 5) & 1
        bit2 = (v2 >> 6) & 1
        bit3 = (v2 >> 5) & 1
        bit4 = (v3 >> 7) & 1
        bit5 = (v3 >> 6) & 1
        bit6 = (v3 >> 5) & 1
        ohm = 1 << mode
        if ohm & 0x30:
            green |= bit0 << 6
        if ohm & 0x3A:
            green |= bit1 << 5
        if ohm & 0x30:
            blue |= bit2 << 6
        if ohm & 0x3A:
            blue |= bit3 << 5
        if ohm & 0x3D:
            scale |= bit6 << 5
        if ohm & 0x2D:
            scale |= bit5 << 6
        if ohm & 0x04:
            scale |= bit4 << 7
        if ohm & 0x3B:
            red |= bit4 << 6
        if ohm & 0x04:
            red |= bit3 << 6
        if ohm & 0x10:
            red |= bit5 << 7
        if ohm & 0x0F:
            red |= bit2 << 7
        if ohm & 0x05:
            red |= bit1 << 8
        if ohm & 0x0A:
            red |= bit0 << 8
        if ohm & 0x05:
            red |= bit0 << 9
        if ohm & 0x02:
            red |= bit6 << 9
        if ohm & 0x01:
            red |= bit3 << 10
        if ohm & 0x02:
            red |= bit5 << 10
        shamt = (1, 1, 2, 3, 4, 5)[mode]
        red <<= shamt
        green <<= shamt
        blue <<= shamt
        scale <<= shamt
        if mode != 5:
            green = red - green
            blue = red - blue
        if majcomp == 1:
            red, green = green, red
        elif majcomp == 2:
            red, blue = blue, red
        r0 = _clamp12(red - scale)
        g0 = _clamp12(green - scale)
        b0 = _clamp12(blue - scale)
        r1 = _clamp12(red)
        g1 = _clamp12(green)
        b1 = _clamp12(blue)
        e0 = [r0 << 4, g0 << 4, b0 << 4, 0x7800]
        e1 = [r1 << 4, g1 << 4, b1 << 4, 0x7800]
        return e0, e1, [True, True, True, True]
    if cem in (11, 14, 15):
        rgb0, rgb1 = _hdr_rgb_unpack(v)
        if cem == 11:
            e0 = list(rgb0) + [0x7800]
            e1 = list(rgb1) + [0x7800]
            return e0, e1, [True, True, True, True]
        if cem == 14:
            e0 = list(rgb0) + [v[6] * 257]
            e1 = list(rgb1) + [v[7] * 257]
            return e0, e1, [True, True, True, False]
        a0, a1 = _hdr_alpha_unpack(v[6], v[7])
        e0 = list(rgb0) + [a0]
        e1 = list(rgb1) + [a1]
        return e0, e1, [True, True, True, True]
    raise AstcError(f"unsupported endpoint mode {cem}")


def _lns_to_half(c: int) -> int:
    """Exact ASTC 16-bit LNS interpolation result -> FP16 bit pattern."""
    c &= 0xFFFF
    e = (c >> 11) & 0x1F
    m = c & 0x7FF
    if m < 512:
        mt = 3 * m
    elif m >= 1536:
        mt = 5 * m - 2048
    else:
        mt = 4 * m - 512
    h = ((e << 10) + (mt >> 3)) & 0xFFFF
    if e == 31:
        h = 0x7BFF
    return h


def _half_to_unorm8(h: int) -> int:
    """Saturating round-to-nearest FP16 -> UNORM8 for the bounded HDR path."""
    if h & 0x8000:
        return 0
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        return 0
    if exp >= 15:
        return 255
    shift = 25 - exp
    num = (1024 + mant) * 255
    v = (num + (1 << (shift - 1))) >> shift
    return 255 if v > 255 else v


def unorm16_to_half(c: int) -> int:
    """Exact integer UNORM16 (C/65536) -> IEEE FP16 round-to-nearest-even.

    Shared by HDR-profile LDR/CEM14-alpha channels and LDR void-extent in the
    RGBA16F float path.  ``c`` is an integer 0..65535 and the result is the
    binary16 bit pattern of ``c / 65536`` rounded to nearest, ties to even.
    """
    c &= 0xFFFF
    if c == 0:
        return 0
    k = c.bit_length() - 1  # 0..15 highest set bit
    if k <= 1:  # c in 1..3: exact half subnormal m = c << 8
        return (c << 8) & 0x3FF
    e = k - 1  # biased half exponent 1..14
    r = c - (1 << k)
    if k <= 10:
        m = r << (10 - k)
    else:
        sh = k - 10
        q = r >> sh
        rem = r & ((1 << sh) - 1)
        half = 1 << (sh - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
        if q == 1024:
            q = 0
            e += 1
        m = q
    return ((e & 0x1F) << 10) | (m & 0x3FF)


def half_to_f32_bits(h: int) -> int:
    """Exact IEEE binary16 -> binary32 bit conversion (no host float ops).

    Handles signed zero, subnormals, infinities and NaN payloads without host
    floating-point rounding so Python, C++ and the RTL agree bit-for-bit.
    """
    h &= 0xFFFF
    sign = (h >> 15) & 1
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        if mant == 0:
            return sign << 31
        k = mant.bit_length() - 1  # 0..9
        f_exp = k + 103
        f_mant = (mant << (23 - k)) & 0x7FFFFF
        return (sign << 31) | (f_exp << 23) | f_mant
    if exp == 31:
        return (sign << 31) | (0xFF << 23) | (mant << 13)
    return (sign << 31) | ((exp + 112) << 23) | (mant << 13)


def _decode_void_extent(block: int, srgb: bool, hdr: bool, f16: bool = False):
    # bits 0..8 = 0x1FC, bit9 = dynamic range, bits10..11 must be 1.
    if ((block >> 10) & 3) != 3:
        raise AstcError("void-extent reserved bits are not 1")
    hdr_void = bool((block >> 9) & 1)
    if hdr_void and not hdr:
        raise AstcError("HDR void-extent block is outside the LDR subset")
    min_s = (block >> 12) & 0x1FFF
    max_s = (block >> 25) & 0x1FFF
    min_t = (block >> 38) & 0x1FFF
    max_t = (block >> 51) & 0x1FFF
    all_ones = 0x1FFF
    if not (min_s == max_s == min_t == max_t == all_ones):
        if min_s >= max_s or min_t >= max_t:
            raise AstcError("void-extent min coordinate >= max coordinate")
    if hdr_void:
        out = []
        for i in range(4):
            h = (block >> (64 + 16 * i)) & 0xFFFF
            out.append(h if f16 else _half_to_unorm8(h))
        return tuple(out)
    r = ((block >> 64) >> 8) & 0xFF
    g = ((block >> 80) >> 8) & 0xFF
    b = ((block >> 96) >> 8) & 0xFF
    a = ((block >> 112) >> 8) & 0xFF
    if f16:
        return tuple(unorm16_to_half((c << 8) | c)
                     for c in (r, g, b, a))
    return (r, g, b, a)


def _decode_block(fmt: int, block: bytes, x: int, y: int, *,
                  hdr: bool, volume: bool, f16: bool,
                  reject_dual: bool) -> tuple[int, int, int, int]:
    if len(block) != 16:
        raise AstcError("ASTC block must be 16 bytes")
    std_fmt = _HDR_F16_TO_STD.get(fmt, fmt)
    bw, bh = block_dims(std_fmt)
    if not (0 <= x < bw and 0 <= y < bh):
        raise ValueError(f"texel ({x},{y}) is outside the {bw}x{bh} block")
    if volume:
        if hdr or f16:
            raise AstcError("ASTC HDR profile is not supported for volumes")
        if not is_volume_format(fmt):
            raise AstcError(
                f"ASTC volume footprint {fmt} is not a standard 2D footprint "
                "(16..43 UNORM/sRGB)")
    srgb = (std_fmt & 1) != 0 and not hdr and not f16
    b = int.from_bytes(block, "little")
    mode = b & 0x7FF

    # Void-extent detection is bits[8:0] == 0x1FC (bits 10..11 are checked
    # inside the void-extent decoder).
    if (b & 0x1FF) == 0x1FC:
        return _decode_void_extent(b, srgb, hdr, f16)

    Ww, Wh, planes, p, rho, dual = _parse_block_mode(mode, bw, bh)
    if Ww > bw or Wh > bh or Ww <= 0 or Wh <= 0:
        raise AstcError("weight grid exceeds block footprint")
    if volume and dual:
        raise AstcError("dual-plane ASTC blocks are not supported for volumes")
    if reject_dual and dual:
        raise AstcError(
            "dual-plane ASTC blocks are not supported for HDR RGBA16F")
    trits, quints, wbits = _weight_range_params(p, rho)
    grid_count = Ww * Wh
    num_weights = grid_count * planes
    weight_bits = _bitcost(num_weights, trits, quints, wbits)
    if num_weights > 64 or weight_bits > 96 or weight_bits < 24:
        raise AstcError("weight grid/stream violates ASTC bounds")

    part_m1 = (b >> 11) & 3
    part_count = part_m1 + 1
    # The public specification forbids dual-plane 4-partition blocks.
    if part_count == 4 and dual:
        raise AstcError("4 partitions with dual-plane weights are illegal")

    partition_index = (b >> 13) & 0x3FF
    extra_cem_bits = 0
    cems = [0, 0, 0, 0]
    if part_count == 1:
        cems[0] = cems[1] = cems[2] = cems[3] = (b >> 13) & 0xF
        config_bottom = 17
    else:
        selector = (b >> 23) & 3
        config_bottom = 29
        if selector == 0:
            cems = [(b >> 25) & 0xF] * 4
            extra_cem_bits = 0
        else:
            extra_cem_bits = 3 * part_count - 4
            weight_start = 128 - weight_bits
            if weight_start < extra_cem_bits:
                raise AstcError("CEM configuration overlaps the weight stream")
            high = (b >> (weight_start - extra_cem_bits)) & \
                ((1 << extra_cem_bits) - 1)
            et = ((b >> 23) & 0x3F) | (high << 6)
            base = selector - 1
            for i in range(part_count):
                cbit = (et >> (2 + i)) & 1
                m = (et >> (2 + part_count + 2 * i)) & 3
                cems[i] = (((base + cbit) & 3) << 2) | m
    ep_counts = [_endpoint_mode_vals(c) if i < part_count else 0
                 for i, c in enumerate(cems)]
    total_vals = sum(ep_counts)
    def cem_ok(c: int) -> bool:
        return hdr or c in (0, 1, 4, 5, 6, 8, 9, 10, 12, 13)
    if any(not cem_ok(cems[i]) for i in range(part_count)):
        raise AstcError("HDR or reserved endpoint mode is outside this profile")
    if total_vals > 18:
        raise AstcError("too many endpoint values")
    reserved_extra = extra_cem_bits + (2 if dual else 0)
    remaining_bits = 128 - config_bottom - reserved_extra - weight_bits
    if remaining_bits < 0 or remaining_bits < (13 * total_vals + 4) // 5:
        raise AstcError("insufficient endpoint bits")
    ep_range = None
    for entry in _EP_RANGES:
        maxv, et, eq, eb = entry
        if _bitcost(total_vals, et, eq, eb) <= remaining_bits:
            ep_range = entry
            break
    if ep_range is None:
        raise AstcError("no endpoint quantization range fits")
    _, etrits, equints, ebits = ep_range
    if dual:
        ccs_pos = 128 - weight_bits - extra_cem_bits - 2
        if ccs_pos < config_bottom:
            raise AstcError("dual-plane selector overlaps configuration")
        ccs = (b >> ccs_pos) & 3
    else:
        ccs = 0

    # Select this texel's partition.
    if part_count == 1:
        part = 0
    else:
        part = select_partition(
            partition_index, x, y, 0, part_count,
            1 if bw * bh < 31 else 0)
    cem_sel = cems[part]
    ep_offset = sum(ep_counts[:part])
    n_sel = ep_counts[part]

    # Weight stream: physical bits [128-weight_bits..127], reversed so stream
    # bit k is physical bit 127-k.  Unused tail bits are zero.
    rev = 0
    for k in range(weight_bits):
        if (b >> (127 - k)) & 1:
            rev |= 1 << k

    def weight_value(loc: int, plane: int) -> int:
        idx = loc * planes + plane
        raw = bise_value(rev, idx, trits, quints, wbits)
        return _unquant_weight(raw, trits, quints, wbits)

    plane_weights = []
    for plane in range(planes):
        D = (1024 + (bw // 2)) // (bw - 1)
        E = (1024 + (bh // 2)) // (bh - 1)
        cs = D * x
        ct = E * y
        gs = (cs * (Ww - 1) + 32) >> 6
        gt = (ct * (Wh - 1) + 32) >> 6
        js, fs = gs >> 4, gs & 15
        jt, ft = gt >> 4, gt & 15
        js1 = min(js + 1, Ww - 1)
        jt1 = min(jt + 1, Wh - 1)
        p00 = weight_value(jt * Ww + js, plane)
        p01 = weight_value(jt * Ww + js1, plane)
        p10 = weight_value(jt1 * Ww + js, plane)
        p11 = weight_value(jt1 * Ww + js1, plane)
        w11 = (fs * ft + 8) >> 4
        w10 = ft - w11
        w01 = fs - w11
        w00 = 16 - fs - ft + w11
        i = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 8) >> 4
        plane_weights.append(i)

    # Endpoint stream grows upward from config_bottom; bits beyond the
    # available field are zero-padded for the final integer-sequence group.
    estream = (b >> config_bottom) & ((1 << remaining_bits) - 1)
    vals = [_unquant_color(
        bise_value(estream, ep_offset + k, etrits, equints, ebits),
        etrits, equints, ebits) for k in range(n_sel)]
    # Pad to 8 values for the CEM decoder.
    while len(vals) < 8:
        vals.append(0)
    e0, e1, lns = _decode_endpoints_ext(cem_sel, vals, srgb, hdr)

    w0 = plane_weights[0]
    w1 = plane_weights[1] if planes == 2 else w0
    out = []
    for ch in range(4):
        w = w1 if (planes == 2 and ch == ccs) else w0
        C = (e0[ch] * (64 - w) + e1[ch] * w + 32) >> 6
        if f16:
            out.append(_lns_to_half(C) if lns[ch]
                       else unorm16_to_half(C))
        elif lns[ch]:
            out.append(_half_to_unorm8(_lns_to_half(C)))
        else:
            out.append((C >> 8) & 0xFF)
    return tuple(out)  # type: ignore[return-value]


def decode(fmt: int, block: bytes, x: int, y: int,
           hdr: bool = False, volume: bool = False) -> tuple[int, int, int, int]:
    if not is_astc(fmt):
        raise ValueError(f"format {fmt} is not ASTC")
    return _decode_block(fmt, block, x, y, hdr=hdr, volume=volume,
                         f16=False, reject_dual=False)


def decode_hdr_f16(fmt: int, block: bytes, x: int, y: int
                   ) -> tuple[int, int, int, int]:
    """Bounded ASTC HDR-profile RGBA16F texel decode (readback contract).

    ``fmt`` is either an additive internal descriptor ID 64..77 or the
    corresponding standard footprint ID 16..43.  Returns four IEEE-754
    binary16 bit patterns.  Dual-plane blocks and non-standard footprints are
    rejected loudly; no volume/3D path exists.
    """
    if is_astc_hdr_f16(fmt):
        pass
    elif 16 <= fmt <= 43:
        pass
    else:
        raise ValueError(
            f"format {fmt} is not a supported standard ASTC HDR RGBA16F "
            "format (IDs 64..77 or standard footprints 16..43)")
    return _decode_block(fmt, block, x, y, hdr=True, volume=False,
                         f16=True, reject_dual=True)
