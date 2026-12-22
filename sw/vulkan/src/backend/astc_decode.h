// Exact bounded Khronos ASTC 2D block decoder for the Aurora backend.
//
// This header is the C++ copy of the normative integer contract in
// sw/aurora_asm/astc.py and hw/src/main/scala/aurora/AstcDecode.scala.
// Supported subset (details in docs/05-vulkan.md and docs/13 G6.6):
//   * all 14 standard 2D footprints (4x4, 5x4, 5x5, 6x5, 6x6, 8x5, 8x6,
//     8x8, 10x5, 10x6, 10x8, 10x10, 12x10, 12x12) plus eight bounded
//     non-standard footprints (6x4, 4x6, 7x5, 8x7, 9x8, 9x9, 11x9, 11x11),
//     UNORM and sRGB (16-byte blocks; padded edge blocks are addressed by
//     block row/column);
//   * 2D LDR void-extent blocks;
//   * all valid 2D block modes whose weight grid fits the footprint, all
//     weight ranges, 24..96-bit weight stream bound, 1/2/3/4 partitions,
//     dual-plane weights (rejected with 4 partitions);
//   * LDR endpoint modes 0, 1, 4, 5, 6, 8, 9, 10, 12, 13;
//   * opt-in bounded HDR profile (hdr_profile=true): HDR endpoint modes
//     2, 3, 7, 11, 14, 15 and HDR void-extent blocks, exact integer LNS
//     interpolation to FP16 and exact saturating FP16->UNORM8 output (not
//     an RGBA16F/HDR float surface);
//   * G6.6r.6 bounded ASTC HDR-profile RGBA16F readback decode
//     (decode_astc_hdr_f16): additive internal format IDs 64..77 select the
//     14 standard 2D footprints and return four binary16 words; LNS channels
//     use the exact LNS->FP16 contract, LNS-off 16-bit linear channels map to
//     FP16 via exact integer round-to-nearest-even of C/65536, HDR void-extent
//     returns raw half words and LDR void-extent expands (c<<8)|c.  Dual-plane
//     blocks, non-standard footprints, volume/3D and out-of-range IDs reject
//     loudly.  astc_half_to_f32 is the exact shared binary16->binary32 bit
//     conversion used for nearest TEX/TLD sampling output;
//   * opt-in bounded compressed-volume slice contract (volume=true): only
//     the 14 standard 2D ASTC footprints (format IDs 16..43, UNORM/sRGB) are
//     accepted; non-standard volumes (44..59), reserved IDs (60..63), the
//     HDR profile/HDR blocks and dual-plane volume blocks are rejected loudly.
//     The per-texel decode matches the 2D slice contract; volume/z-slice
//     geometry and padded edge blocks are handled by the sampler/ICD.
// By default HDR endpoint modes, HDR void-extent, dual-plane 4-partition
// blocks, blocks requiring more than 18 endpoint values, reserved footprints
// and illegal block encodings return false so callers fault/reject
// deterministically.
#pragma once

#include <cstdint>
#include <cstring>
#include "bc_decode.h"

namespace aurora {
namespace tex {

inline bool is_astc_format(uint32_t fmt) { return fmt >= 16 && fmt <= 59; }

// G6.6r.6 additive internal descriptor formats: 64..77 select the 14 standard
// 2D footprints as ASTC HDR-profile RGBA16F surfaces (no sRGB; nearest TEX/TLD
// only in the bounded slice).  Map each additive ID to the even standard
// footprint member so footprint/infill logic is shared verbatim.
inline bool is_astc_hdr_f16_format(uint32_t fmt) {
    return fmt >= 64 && fmt <= 77;
}
inline bool is_astc_any_format(uint32_t fmt) {
    return is_astc_format(fmt) || is_astc_hdr_f16_format(fmt);
}
inline uint32_t astc_hdr_f16_std_format(uint32_t fmt) {
    static const uint32_t map[14] = {16, 18, 20, 22, 24, 26, 28,
                                     30, 32, 34, 36, 38, 40, 42};
    return is_astc_hdr_f16_format(fmt) ? map[fmt - 64] : 0u;
}

struct AstcF16 {
    uint16_t r = 0;
    uint16_t g = 0;
    uint16_t b = 0;
    uint16_t a = 0;
};

// Standard 2D ASTC footprints allowed in bounded 2D-slice 3D volumes.
inline bool is_astc_volume_format(uint32_t fmt) {
    return fmt >= 16 && fmt <= 43;
}

inline void astc_block_dims(uint32_t fmt, uint32_t* bw, uint32_t* bh) {
    switch (fmt) {
        case 18: case 19: *bw = 6; *bh = 6; break;
        case 20: case 21: *bw = 8; *bh = 8; break;
        case 22: case 23: *bw = 5; *bh = 4; break;
        case 24: case 25: *bw = 5; *bh = 5; break;
        case 26: case 27: *bw = 6; *bh = 5; break;
        case 28: case 29: *bw = 8; *bh = 5; break;
        case 30: case 31: *bw = 8; *bh = 6; break;
        case 32: case 33: *bw = 10; *bh = 5; break;
        case 34: case 35: *bw = 10; *bh = 6; break;
        case 36: case 37: *bw = 10; *bh = 8; break;
        case 38: case 39: *bw = 10; *bh = 10; break;
        case 40: case 41: *bw = 12; *bh = 10; break;
        case 42: case 43: *bw = 12; *bh = 12; break;
        case 44: case 45: *bw = 6; *bh = 4; break;
        case 46: case 47: *bw = 4; *bh = 6; break;
        case 48: case 49: *bw = 7; *bh = 5; break;
        case 50: case 51: *bw = 8; *bh = 7; break;
        case 52: case 53: *bw = 9; *bh = 8; break;
        case 54: case 55: *bw = 9; *bh = 9; break;
        case 56: case 57: *bw = 11; *bh = 9; break;
        case 58: case 59: *bw = 11; *bh = 11; break;
        case 65: *bw = 6; *bh = 6; break;
        case 66: *bw = 8; *bh = 8; break;
        case 67: *bw = 5; *bh = 4; break;
        case 68: *bw = 5; *bh = 5; break;
        case 69: *bw = 6; *bh = 5; break;
        case 70: *bw = 8; *bh = 5; break;
        case 71: *bw = 8; *bh = 6; break;
        case 72: *bw = 10; *bh = 5; break;
        case 73: *bw = 10; *bh = 6; break;
        case 74: *bw = 10; *bh = 8; break;
        case 75: *bw = 10; *bh = 10; break;
        case 76: *bw = 12; *bh = 10; break;
        case 77: *bw = 12; *bh = 12; break;
        default: *bw = 4; *bh = 4; break;
    }
}

// Bit access over a 128-bit little-endian ASTC block.  `reverse` maps
// stream bit k to physical bit 127-k (the weight stream, which grows down);
// otherwise stream bit k maps to physical bit base+k (the endpoint stream).
struct AstcBits {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool reverse = false;
    uint32_t base = 0;
    uint32_t total = 128;

    uint32_t phys(uint32_t p) const {
        if (p < 64) return static_cast<uint32_t>((lo >> p) & 1u);
        if (p < 128)
            return static_cast<uint32_t>((hi >> (p - 64)) & 1u);
        return 0;
    }
    uint32_t bit(uint32_t k) const {
        if (reverse) {
            if (k >= total) return 0;
            return phys(127u - k);
        }
        if (k >= total) return 0;
        return phys(base + k);
    }
    uint32_t get(uint32_t pos, uint32_t n) const {
        uint32_t v = 0;
        for (uint32_t i = 0; i < n; ++i)
            v |= bit(pos + i) << i;
        return v;
    }
};

inline void astc_decode_trits(uint32_t T, uint32_t t[5]) {
    uint32_t C;
    if (((T >> 2) & 7u) == 7u) {
        C = (((T >> 5) & 7u) << 2) | (T & 3u);
        t[4] = t[3] = 2;
    } else {
        C = T & 0x1Fu;
        if (((T >> 5) & 3u) == 3u) {
            t[4] = 2;
            t[3] = (T >> 7) & 1u;
        } else {
            t[4] = (T >> 7) & 1u;
            t[3] = (T >> 5) & 3u;
        }
    }
    if ((C & 3u) == 3u) {
        t[2] = 2;
        t[1] = (C >> 4) & 1u;
        const uint32_t c3 = (C >> 3) & 1u;
        const uint32_t c2 = (C >> 2) & 1u;
        t[0] = (c3 << 1) | (c2 & (c3 ^ 1u));
    } else if (((C >> 2) & 3u) == 3u) {
        t[2] = 2;
        t[1] = 2;
        t[0] = C & 3u;
    } else {
        t[2] = (C >> 4) & 1u;
        t[1] = (C >> 2) & 3u;
        const uint32_t c1 = (C >> 1) & 1u;
        const uint32_t c0 = C & 1u;
        t[0] = (c1 << 1) | (c0 & (c1 ^ 1u));
    }
}

inline void astc_decode_quints(uint32_t Q, uint32_t q[3]) {
    if (((Q >> 1) & 3u) == 3u && ((Q >> 5) & 3u) == 0u) {
        const uint32_t q0 = Q & 1u;
        const uint32_t q2 = (q0 << 2) |
                            ((((Q >> 4) & 1u) & (q0 ^ 1u)) << 1) |
                            (((Q >> 3) & 1u) & (q0 ^ 1u));
        q[0] = 4;
        q[1] = 4;
        q[2] = q2;
        return;
    }
    uint32_t C;
    if (((Q >> 1) & 3u) == 3u) {
        q[2] = 4;
        C = (((Q >> 3) & 3u) << 3) | ((((Q >> 5) ^ 3u) & 3u) << 1) |
            (Q & 1u);
    } else {
        q[2] = (Q >> 5) & 3u;
        C = Q & 0x1Fu;
    }
    if ((C & 7u) == 5u) {
        q[1] = 4;
        q[0] = (C >> 3) & 3u;
    } else {
        q[1] = (C >> 3) & 3u;
        q[0] = C & 7u;
    }
}

inline uint32_t astc_bise(const AstcBits& bits, uint32_t index,
                          uint32_t trits, uint32_t quints, uint32_t nbits) {
    if (trits == 0 && quints == 0)
        return bits.get(index * nbits, nbits);
    if (trits) {
        const uint32_t block_bits = 8u + 5u * nbits;
        const uint32_t base = (index / 5u) * block_bits;
        const uint32_t sub = index % 5u;
        uint32_t m[5];
        m[0] = bits.get(base, nbits);
        m[1] = bits.get(base + nbits + 2, nbits);
        m[2] = bits.get(base + 2u * nbits + 4, nbits);
        m[3] = bits.get(base + 3u * nbits + 5, nbits);
        m[4] = bits.get(base + 4u * nbits + 7, nbits);
        uint32_t T = 0;
        T |= bits.get(base + nbits, 2);
        T |= bits.get(base + 2u * nbits + 2, 2) << 2;
        T |= bits.get(base + 3u * nbits + 4, 1) << 4;
        T |= bits.get(base + 4u * nbits + 5, 2) << 5;
        T |= bits.get(base + 5u * nbits + 7, 1) << 7;
        uint32_t t[5];
        astc_decode_trits(T, t);
        return (t[sub] << nbits) | m[sub];
    }
    const uint32_t block_bits = 7u + 3u * nbits;
    const uint32_t base = (index / 3u) * block_bits;
    const uint32_t sub = index % 3u;
    uint32_t m[3];
    m[0] = bits.get(base, nbits);
    m[1] = bits.get(base + nbits + 3, nbits);
    m[2] = bits.get(base + 2u * nbits + 5, nbits);
    uint32_t Q = 0;
    Q |= bits.get(base + nbits, 3);
    Q |= bits.get(base + 2u * nbits + 3, 2) << 3;
    Q |= bits.get(base + 3u * nbits + 5, 2) << 5;
    uint32_t q[3];
    astc_decode_quints(Q, q);
    return (q[sub] << nbits) | m[sub];
}

inline uint32_t astc_bitcost(uint32_t count, uint32_t trits,
                             uint32_t quints, uint32_t nbits) {
    return (count * 8u * trits + 4u) / 5u +
           (count * 7u * quints + 2u) / 3u + count * nbits;
}

inline uint32_t astc_replicate_bits(uint32_t value, uint32_t n,
                                    uint32_t out_bits) {
    if (n >= out_bits) return value & ((1u << out_bits) - 1u);
    uint32_t out = 0;
    for (uint32_t i = 0; i < out_bits; ++i) {
        const uint32_t src = (n - 1u) - (i % n);
        out = (out << 1) | ((value >> src) & 1u);
    }
    return out;
}

inline uint32_t astc_unquant_color(uint32_t value, uint32_t trits,
                                   uint32_t quints, uint32_t nbits) {
    if (trits == 0 && quints == 0)
        return astc_replicate_bits(value, nbits, 8);
    const uint32_t A = (value & 1u) ? 0x1FFu : 0u;
    const uint32_t D = value >> nbits;
    uint32_t B = 0, C = 0;
    if (trits) {
        if (nbits == 1) {
            B = 0;
            C = 204;
        } else if (nbits == 2) {
            B = (value & 2u) ? 0x116u : 0u;
            C = 93;
        } else if (nbits == 3) {
            const uint32_t c = (value >> 2) & 1u;
            const uint32_t b = (value >> 1) & 1u;
            B = (c ? 0x10Au : 0u) | (b ? 0x85u : 0u);
            C = 44;
        } else if (nbits == 4) {
            const uint32_t d = (value >> 3) & 1u;
            const uint32_t c = (value >> 2) & 1u;
            const uint32_t b = (value >> 1) & 1u;
            B = (d ? 0x104u : 0u) | (c ? 0x82u : 0u) |
                (b ? 0x41u : 0u);
            C = 22;
        } else if (nbits == 5) {
            const uint32_t e = (value >> 4) & 1u;
            const uint32_t d = (value >> 3) & 1u;
            const uint32_t c = (value >> 2) & 1u;
            const uint32_t b = (value >> 1) & 1u;
            B = (e ? 0x102u : 0u) | (d ? 0x81u : 0u) |
                (c ? 0x40u : 0u) | (b ? 0x20u : 0u);
            C = 11;
        } else {
            const uint32_t f = (value >> 5) & 1u;
            const uint32_t e = (value >> 4) & 1u;
            const uint32_t d = (value >> 3) & 1u;
            const uint32_t c = (value >> 2) & 1u;
            const uint32_t b = (value >> 1) & 1u;
            B = (f ? 0x101u : 0u) | (e ? 0x80u : 0u) |
                (d ? 0x40u : 0u) | (c ? 0x20u : 0u) |
                (b ? 0x10u : 0u);
            C = 5;
        }
    } else {
        if (nbits == 1) {
            B = 0;
            C = 113;
        } else if (nbits == 2) {
            B = (value & 2u) ? 0x10Cu : 0u;
            C = 54;
        } else if (nbits == 3) {
            const uint32_t c = (value >> 2) & 1u;
            const uint32_t b = (value >> 1) & 1u;
            B = (c ? 0x105u : 0u) | (b ? 0x82u : 0u);
            C = 26;
        } else if (nbits == 4) {
            const uint32_t d = (value >> 3) & 1u;
            const uint32_t c = (value >> 2) & 1u;
            const uint32_t b = (value >> 1) & 1u;
            B = (d ? 0x102u : 0u) | (c ? 0x81u : 0u) |
                (b ? 0x40u : 0u);
            C = 13;
        } else {
            const uint32_t e = (value >> 4) & 1u;
            const uint32_t d = (value >> 3) & 1u;
            const uint32_t c = (value >> 2) & 1u;
            const uint32_t b = (value >> 1) & 1u;
            B = (e ? 0x101u : 0u) | (d ? 0x80u : 0u) |
                (c ? 0x40u : 0u) | (b ? 0x20u : 0u);
            C = 6;
        }
    }
    uint32_t T = D * C + B;
    T ^= A;
    return (A & 0x80u) | ((T >> 2) & 0x7Fu);
}

inline uint32_t astc_unquant_weight(uint32_t value, uint32_t trits,
                                    uint32_t quints, uint32_t nbits) {
    uint32_t unq = 0;
    if (trits == 0 && quints == 0) {
        unq = astc_replicate_bits(value, nbits, 6);
    } else if (trits && nbits == 0) {
        static const uint32_t table[3] = {0, 32, 63};
        unq = value < 3 ? table[value] : 63;
    } else if (quints && nbits == 0) {
        static const uint32_t table[5] = {0, 16, 32, 47, 63};
        unq = value < 5 ? table[value] : 63;
    } else {
        const uint32_t A = (value & 1u) ? 0x7Fu : 0u;
        const uint32_t D = value >> nbits;
        uint32_t B = 0, C = 0;
        if (trits) {
            if (nbits == 1) {
                B = 0;
                C = 50;
            } else if (nbits == 2) {
                B = ((value >> 1) & 1u) ? 0x45u : 0u;
                C = 23;
            } else {
                const uint32_t c = (value >> 2) & 1u;
                const uint32_t b = (value >> 1) & 1u;
                B = (c ? 0x42u : 0u) | (b ? 0x21u : 0u);
                C = 11;
            }
        } else {
            if (nbits == 1) {
                B = 0;
                C = 28;
            } else {
                B = ((value >> 1) & 1u) ? 0x42u : 0u;
                C = 13;
            }
        }
        uint32_t T = D * C + B;
        T ^= A;
        unq = ((A & 0x20u) | ((T >> 2) & 0x1Fu)) & 0x3Fu;
    }
    if (unq > 32) unq += 1;
    return unq;
}

struct AstcBlockMode {
    uint32_t Ww = 0, Wh = 0, planes = 1, P = 0, rho = 0, dual = 0;
};

inline bool astc_parse_block_mode(uint32_t mode, uint32_t bw, uint32_t bh,
                                  AstcBlockMode* out, bool* valid) {
    (void)bw;
    (void)bh;
    *valid = true;
    const uint32_t dp = (mode >> 10) & 1u;
    const uint32_t p = (mode >> 9) & 1u;
    const uint32_t low = mode & 3u;
    const uint32_t b3 = (mode >> 3) & 1u;
    const uint32_t b2 = (mode >> 2) & 1u;
    const uint32_t rho0 = (mode >> 4) & 1u;
    if (low != 0u) {
        const uint32_t rho2 = (mode >> 1) & 1u;
        const uint32_t rho1 = mode & 1u;
        out->rho = (rho2 << 2) | (rho1 << 1) | rho0;
        out->P = p;
        out->dual = dp;
        out->planes = dp ? 2u : 1u;
        if (b3 == 0 && b2 == 0) {
            out->Ww = ((mode >> 7) & 3u) + 4u;
            out->Wh = ((mode >> 5) & 3u) + 2u;
        } else if (b3 == 0 && b2 == 1) {
            out->Ww = ((mode >> 7) & 3u) + 8u;
            out->Wh = ((mode >> 5) & 3u) + 2u;
        } else if (b3 == 1 && b2 == 0) {
            out->Wh = ((mode >> 7) & 3u) + 8u;
            out->Ww = ((mode >> 5) & 3u) + 2u;
        } else if (((mode >> 8) & 1u) == 0) {
            out->Wh = ((mode >> 7) & 1u) + 6u;
            out->Ww = ((mode >> 5) & 3u) + 2u;
        } else {
            out->Ww = ((mode >> 7) & 1u) + 2u;
            out->Wh = ((mode >> 5) & 3u) + 2u;
        }
        return true;
    }
    const uint32_t rho2 = (mode >> 3) & 1u;
    const uint32_t rho1 = (mode >> 2) & 1u;
    out->rho = (rho2 << 2) | (rho1 << 1) | rho0;
    const uint32_t b8 = (mode >> 8) & 1u;
    const uint32_t b7 = (mode >> 7) & 1u;
    const uint32_t b6 = (mode >> 6) & 1u;
    const uint32_t b5 = (mode >> 5) & 1u;
    if (b8 == 1 && b7 == 0) {
        out->Wh = ((mode >> 9) & 3u) + 6u;
        out->Ww = ((mode >> 5) & 3u) + 6u;
        out->P = 0;
        out->dual = 0;
        out->planes = 1;
        return true;
    }
    if (b8 == 1 && b7 == 1) {
        if (b6 == 0) {
            if (b5 == 0) {
                out->Ww = 6;
                out->Wh = 10;
            } else {
                out->Ww = 10;
                out->Wh = 6;
            }
            out->P = p;
            out->dual = dp;
            out->planes = dp ? 2u : 1u;
            return true;
        }
        *valid = false;
        return false;
    }
    if (b8 == 0) {
        out->P = p;
        out->dual = dp;
        out->planes = dp ? 2u : 1u;
        if (b7 == 0) {
            out->Ww = 12;
            out->Wh = ((mode >> 5) & 3u) + 2u;
        } else {
            out->Ww = ((mode >> 5) & 3u) + 2u;
            out->Wh = 12;
        }
        return true;
    }
    *valid = false;
    return false;
}

inline bool astc_weight_range(uint32_t P, uint32_t rho, uint32_t* trits,
                              uint32_t* quints, uint32_t* bits) {
    if (rho < 2) return false;
    static const uint32_t table[2][8][3] = {
        {{0, 0, 0}, {0, 0, 0}, {0, 0, 1}, {1, 0, 0},
         {0, 0, 2}, {0, 1, 0}, {1, 0, 1}, {0, 0, 3}},
        {{0, 0, 0}, {0, 0, 0}, {0, 1, 1}, {1, 0, 2},
         {0, 0, 4}, {0, 1, 2}, {1, 0, 3}, {0, 0, 5}},
    };
    *trits = table[P & 1u][rho][0];
    *quints = table[P & 1u][rho][1];
    *bits = table[P & 1u][rho][2];
    return true;
}

inline uint32_t astc_ep_vals(uint32_t cem) { return 2u * ((cem >> 2) + 1u); }

inline bool astc_ldr_cem(uint32_t cem) {
    switch (cem) {
        case 0:
        case 1:
        case 4:
        case 5:
        case 6:
        case 8:
        case 9:
        case 10:
        case 12:
        case 13:
            return true;
        default:
            return false;
    }
}

inline void astc_bt_signed(int* a, int* b) {
    *b = (*b >> 1) | (*a & 0x80);
    *a = (*a >> 1) & 0x3F;
    if (*a & 0x20) *a -= 0x40;
}

inline int astc_clamp8(int x) {
    if (x < 0) return 0;
    if (x > 255) return 255;
    return x;
}

inline void astc_blue_contract(int r, int g, int b, int a, int out[4]) {
    out[0] = (r + b) >> 1;
    out[1] = (g + b) >> 1;
    out[2] = b;
    out[3] = a;
}

inline bool astc_decode_endpoints(uint32_t cem, const uint32_t v[8],
                                  int e0[4], int e1[4]) {
    if (!astc_ldr_cem(cem)) return false;
    auto clr = [&](int r0, int g0, int b0, int a0, int r1, int g1, int b1,
                   int a1) {
        e0[0] = r0; e0[1] = g0; e0[2] = b0; e0[3] = a0;
        e1[0] = r1; e1[1] = g1; e1[2] = b1; e1[3] = a1;
    };
    switch (cem) {
        case 0:
            clr(v[0], v[0], v[0], 255, v[1], v[1], v[1], 255);
            return true;
        case 1: {
            const int L0 = (v[0] >> 2) | (v[1] & 0xC0);
            const int L1 = L0 + (v[1] & 0x3F) > 255
                               ? 255
                               : L0 + static_cast<int>(v[1] & 0x3F);
            clr(L0, L0, L0, 255, L1, L1, L1, 255);
            return true;
        }
        case 4:
            clr(v[0], v[0], v[0], v[2], v[1], v[1], v[1], v[3]);
            return true;
        case 5: {
            int a0 = static_cast<int>(v[1]);
            int b0 = static_cast<int>(v[0]);
            int a2 = static_cast<int>(v[3]);
            int b2 = static_cast<int>(v[2]);
            astc_bt_signed(&a0, &b0);
            astc_bt_signed(&a2, &b2);
            clr(b0, b0, b0, b2, b0 + a0, b0 + a0, b0 + a0, b2 + a2);
            for (int c = 0; c < 4; ++c) {
                e0[c] = astc_clamp8(e0[c]);
                e1[c] = astc_clamp8(e1[c]);
            }
            return true;
        }
        case 6:
            clr(static_cast<int>(v[0] * v[3] >> 8),
                static_cast<int>(v[1] * v[3] >> 8),
                static_cast<int>(v[2] * v[3] >> 8), 255,
                static_cast<int>(v[0]), static_cast<int>(v[1]),
                static_cast<int>(v[2]), 255);
            return true;
        case 8:
        case 12: {
            const int s0 = static_cast<int>(v[0] + v[2] + v[4]);
            const int s1 = static_cast<int>(v[1] + v[3] + v[5]);
            const int a0 = cem == 12 ? static_cast<int>(v[6]) : 255;
            const int a1 = cem == 12 ? static_cast<int>(v[7]) : 255;
            if (s1 >= s0) {
                clr(v[0], v[2], v[4], a0, v[1], v[3], v[5], a1);
            } else {
                int c0[4], c1[4];
                astc_blue_contract(static_cast<int>(v[1]),
                                   static_cast<int>(v[3]),
                                   static_cast<int>(v[5]), a1, c0);
                astc_blue_contract(static_cast<int>(v[0]),
                                   static_cast<int>(v[2]),
                                   static_cast<int>(v[4]), a0, c1);
                clr(c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3]);
            }
            return true;
        }
        case 9:
        case 13: {
            int a0 = static_cast<int>(v[1]), b0 = static_cast<int>(v[0]);
            int a2 = static_cast<int>(v[3]), b2 = static_cast<int>(v[2]);
            int a4 = static_cast<int>(v[5]), b4 = static_cast<int>(v[4]);
            int a6 = static_cast<int>(v[7]), b6 = static_cast<int>(v[6]);
            astc_bt_signed(&a0, &b0);
            astc_bt_signed(&a2, &b2);
            astc_bt_signed(&a4, &b4);
            if (cem == 13) astc_bt_signed(&a6, &b6);
            const int alpha0 = cem == 13 ? b6 : 255;
            const int alpha1 = cem == 13 ? b6 + a6 : 255;
            if (a0 + a2 + a4 >= 0) {
                clr(b0, b2, b4, alpha0, b0 + a0, b2 + a2, b4 + a4, alpha1);
            } else {
                int c0[4], c1[4];
                astc_blue_contract(b0 + a0, b2 + a2, b4 + a4, alpha1, c0);
                astc_blue_contract(b0, b2, b4, alpha0, c1);
                clr(c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3]);
            }
            for (int c = 0; c < 4; ++c) {
                e0[c] = astc_clamp8(e0[c]);
                e1[c] = astc_clamp8(e1[c]);
            }
            return true;
        }
        case 10:
            clr(static_cast<int>(v[0] * v[3] >> 8),
                static_cast<int>(v[1] * v[3] >> 8),
                static_cast<int>(v[2] * v[3] >> 8),
                static_cast<int>(v[4]), static_cast<int>(v[0]),
                static_cast<int>(v[1]), static_cast<int>(v[2]),
                static_cast<int>(v[5]));
            return true;
        default:
            return false;
    }
}

inline int astc_clamp12(int x) {
    if (x < 0) return 0;
    if (x > 4095) return 4095;
    return x;
}

inline int astc_clamp8(int x);  // defined above

inline int astc_sext(int x, int bits) {
    x &= (1 << bits) - 1;
    const int sign = 1 << (bits - 1);
    if (x & sign) x -= 1 << bits;
    return x;
}

inline void astc_hdr_rgb_unpack(const int v[8], int e0[3], int e1[3]) {
    const int v0 = v[0], v1 = v[1], v2 = v[2];
    const int v3 = v[3], v4 = v[4], v5 = v[5];
    const int modeval = ((v1 & 0x80) >> 7) |
                        (((v2 & 0x80) >> 7) << 1) |
                        (((v3 & 0x80) >> 7) << 2);
    const int majcomp = ((v4 & 0x80) >> 7) |
                        (((v5 & 0x80) >> 7) << 1);
    if (majcomp == 3) {
        e0[0] = v0 << 8;
        e0[1] = v2 << 8;
        e0[2] = (v4 & 0x7F) << 9;
        e1[0] = v1 << 8;
        e1[1] = v3 << 8;
        e1[2] = (v5 & 0x7F) << 9;
        return;
    }
    int a = v0 | ((v1 & 0x40) << 2);
    int b0 = v2 & 0x3F;
    int b1 = v3 & 0x3F;
    int c = v1 & 0x3F;
    int d0 = v4 & 0x7F;
    int d1 = v5 & 0x7F;
    static const int dbits_tab[8] = {7, 6, 7, 6, 5, 6, 5, 6};
    const int dbits = dbits_tab[modeval];
    const int bit0 = (v2 >> 6) & 1;
    const int bit1 = (v3 >> 6) & 1;
    const int bit2 = (v4 >> 6) & 1;
    const int bit3 = (v5 >> 6) & 1;
    const int bit4 = (v4 >> 5) & 1;
    const int bit5 = (v5 >> 5) & 1;
    const int ohmod = 1 << modeval;
    if (ohmod & 0xA4) a |= bit0 << 9;
    if (ohmod & 0x08) a |= bit2 << 9;
    if (ohmod & 0x50) a |= bit4 << 9;
    if (ohmod & 0x50) a |= bit5 << 10;
    if (ohmod & 0xA0) a |= bit1 << 10;
    if (ohmod & 0xC0) a |= bit2 << 11;
    if (ohmod & 0x04) c |= bit1 << 6;
    if (ohmod & 0xE8) c |= bit3 << 6;
    if (ohmod & 0x20) c |= bit2 << 7;
    if (ohmod & 0x5B) { b0 |= bit0 << 6; b1 |= bit1 << 6; }
    if (ohmod & 0x12) { b0 |= bit2 << 7; b1 |= bit3 << 7; }
    if (ohmod & 0xAF) { d0 |= bit4 << 5; d1 |= bit5 << 5; }
    if (ohmod & 0x05) { d0 |= bit2 << 6; d1 |= bit3 << 6; }
    d0 = astc_sext(d0, dbits);
    d1 = astc_sext(d1, dbits);
    const int shamt = (modeval >> 1) ^ 3;
    a *= 1 << shamt;
    b0 *= 1 << shamt;
    b1 *= 1 << shamt;
    c *= 1 << shamt;
    d0 *= 1 << shamt;
    d1 *= 1 << shamt;
    int red1 = a;
    int green1 = a - b0;
    int blue1 = a - b1;
    int red0 = a - c;
    int green0 = a - b0 - c - d0;
    int blue0 = a - b1 - c - d1;
    red0 = astc_clamp12(red0);
    green0 = astc_clamp12(green0);
    blue0 = astc_clamp12(blue0);
    red1 = astc_clamp12(red1);
    green1 = astc_clamp12(green1);
    blue1 = astc_clamp12(blue1);
    if (majcomp == 1) {
        int t = red0; red0 = green0; green0 = t;
        t = red1; red1 = green1; green1 = t;
    } else if (majcomp == 2) {
        int t = red0; red0 = blue0; blue0 = t;
        t = red1; red1 = blue1; blue1 = t;
    }
    e0[0] = red0 << 4; e0[1] = green0 << 4; e0[2] = blue0 << 4;
    e1[0] = red1 << 4; e1[1] = green1 << 4; e1[2] = blue1 << 4;
}

inline void astc_hdr_alpha_unpack(int v6, int v7, int* out0, int* out1) {
    const int modeval = ((v6 >> 7) & 1) | ((v7 >> 6) & 2);
    v6 &= 0x7F;
    v7 &= 0x7F;
    if (modeval == 3) {
        *out0 = v6 << 9;
        *out1 = v7 << 9;
        return;
    }
    v6 |= (v7 << (modeval + 1)) & 0x780;
    v7 &= 0x3F >> modeval;
    v7 ^= 0x20 >> modeval;
    v7 -= 0x20 >> modeval;
    v6 *= 1 << (4 - modeval);
    v7 *= 1 << (4 - modeval);
    int y = v6 + v7;
    if (y < 0) y = 0;
    if (y > 0xFFF) y = 0xFFF;
    *out0 = v6 << 4;
    *out1 = y << 4;
}

inline bool astc_decode_endpoints_ext(uint32_t cem, const uint32_t v[8],
                                      bool srgb, bool hdr_profile,
                                      int e0[4], int e1[4], bool lns[4]) {
    for (int i = 0; i < 4; ++i) lns[i] = false;
    if (astc_ldr_cem(cem)) {
        int l0[4], l1[4];
        if (!astc_decode_endpoints(cem, v, l0, l1)) return false;
        for (int ch = 0; ch < 4; ++ch) {
            if (srgb && ch != 3) {
                e0[ch] = (l0[ch] << 8) | 0x80;
                e1[ch] = (l1[ch] << 8) | 0x80;
            } else {
                e0[ch] = (l0[ch] << 8) | l0[ch];
                e1[ch] = (l1[ch] << 8) | l1[ch];
            }
        }
        return true;
    }
    if (!hdr_profile) return false;
    int iv[8];
    for (int i = 0; i < 8; ++i) iv[i] = static_cast<int>(v[i]);
    switch (cem) {
        case 2: {
            const int v0 = iv[0], v1 = iv[1];
            int y0, y1;
            if (v1 >= v0) {
                y0 = v0 << 4;
                y1 = v1 << 4;
            } else {
                y0 = (v1 << 4) + 8;
                y1 = (v0 << 4) - 8;
            }
            for (int ch = 0; ch < 3; ++ch) {
                e0[ch] = y0 << 4;
                e1[ch] = y1 << 4;
                lns[ch] = true;
            }
            e0[3] = e1[3] = 0x7800;
            lns[3] = true;
            return true;
        }
        case 3: {
            const int v0 = iv[0], v1 = iv[1];
            int y0, d;
            if (v0 & 0x80) {
                y0 = ((v1 & 0xE0) << 4) | ((v0 & 0x7F) << 2);
                d = (v1 & 0x1F) << 2;
            } else {
                y0 = ((v1 & 0xF0) << 4) | ((v0 & 0x7F) << 1);
                d = (v1 & 0x0F) << 1;
            }
            int y1 = y0 + d;
            if (y1 > 0xFFF) y1 = 0xFFF;
            for (int ch = 0; ch < 3; ++ch) {
                e0[ch] = y0 << 4;
                e1[ch] = y1 << 4;
                lns[ch] = true;
            }
            e0[3] = e1[3] = 0x7800;
            lns[3] = true;
            return true;
        }
        case 7: {
            const int v0 = iv[0], v1 = iv[1], v2 = iv[2], v3 = iv[3];
            const int modeval = ((v0 & 0xC0) >> 6) |
                                ((v1 & 0x80) >> 5) |
                                ((v2 & 0x80) >> 4);
            int majcomp, mode;
            if ((modeval & 0xC) != 0xC) {
                majcomp = modeval >> 2;
                mode = modeval & 3;
            } else if (modeval != 0xF) {
                majcomp = modeval & 3;
                mode = 4;
            } else {
                majcomp = 0;
                mode = 5;
            }
            int red = v0 & 0x3F;
            int green = v1 & 0x1F;
            int blue = v2 & 0x1F;
            int scale = v3 & 0x1F;
            const int bit0 = (v1 >> 6) & 1;
            const int bit1 = (v1 >> 5) & 1;
            const int bit2 = (v2 >> 6) & 1;
            const int bit3 = (v2 >> 5) & 1;
            const int bit4 = (v3 >> 7) & 1;
            const int bit5 = (v3 >> 6) & 1;
            const int bit6 = (v3 >> 5) & 1;
            const int ohm = 1 << mode;
            if (ohm & 0x30) green |= bit0 << 6;
            if (ohm & 0x3A) green |= bit1 << 5;
            if (ohm & 0x30) blue |= bit2 << 6;
            if (ohm & 0x3A) blue |= bit3 << 5;
            if (ohm & 0x3D) scale |= bit6 << 5;
            if (ohm & 0x2D) scale |= bit5 << 6;
            if (ohm & 0x04) scale |= bit4 << 7;
            if (ohm & 0x3B) red |= bit4 << 6;
            if (ohm & 0x04) red |= bit3 << 6;
            if (ohm & 0x10) red |= bit5 << 7;
            if (ohm & 0x0F) red |= bit2 << 7;
            if (ohm & 0x05) red |= bit1 << 8;
            if (ohm & 0x0A) red |= bit0 << 8;
            if (ohm & 0x05) red |= bit0 << 9;
            if (ohm & 0x02) red |= bit6 << 9;
            if (ohm & 0x01) red |= bit3 << 10;
            if (ohm & 0x02) red |= bit5 << 10;
            static const int shamts[6] = {1, 1, 2, 3, 4, 5};
            const int shamt = shamts[mode];
            red <<= shamt;
            green <<= shamt;
            blue <<= shamt;
            scale <<= shamt;
            if (mode != 5) {
                green = red - green;
                blue = red - blue;
            }
            if (majcomp == 1) {
                int t = red; red = green; green = t;
            } else if (majcomp == 2) {
                int t = red; red = blue; blue = t;
            }
            const int r0 = astc_clamp12(red - scale);
            const int g0 = astc_clamp12(green - scale);
            const int b0 = astc_clamp12(blue - scale);
            const int r1 = astc_clamp12(red);
            const int g1 = astc_clamp12(green);
            const int b1 = astc_clamp12(blue);
            e0[0] = r0 << 4; e0[1] = g0 << 4; e0[2] = b0 << 4;
            e1[0] = r1 << 4; e1[1] = g1 << 4; e1[2] = b1 << 4;
            e0[3] = e1[3] = 0x7800;
            for (int ch = 0; ch < 4; ++ch) lns[ch] = true;
            return true;
        }
        case 11:
        case 14:
        case 15: {
            int rgb0[3], rgb1[3];
            astc_hdr_rgb_unpack(iv, rgb0, rgb1);
            for (int ch = 0; ch < 3; ++ch) {
                e0[ch] = rgb0[ch];
                e1[ch] = rgb1[ch];
                lns[ch] = true;
            }
            if (cem == 11) {
                e0[3] = e1[3] = 0x7800;
                lns[3] = true;
            } else if (cem == 14) {
                e0[3] = iv[6] * 257;
                e1[3] = iv[7] * 257;
                lns[3] = false;
            } else {
                int a0 = 0, a1 = 0;
                astc_hdr_alpha_unpack(iv[6], iv[7], &a0, &a1);
                e0[3] = a0;
                e1[3] = a1;
                lns[3] = true;
            }
            return true;
        }
        default:
            return false;
    }
}

inline uint32_t astc_lns_to_half(uint32_t c) {
    c &= 0xFFFFu;
    const uint32_t e = (c >> 11) & 0x1Fu;
    const uint32_t m = c & 0x7FFu;
    uint32_t mt;
    if (m < 512u) {
        mt = 3u * m;
    } else if (m >= 1536u) {
        mt = 5u * m - 2048u;
    } else {
        mt = 4u * m - 512u;
    }
    if (e == 31u) return 0x7BFFu;
    return ((e << 10) + (mt >> 3)) & 0xFFFFu;
}

inline uint32_t astc_unorm16_to_half(uint32_t c) {
    c &= 0xFFFFu;
    if (c == 0u) return 0u;
    int k = 0;
    while ((1u << (k + 1)) <= c) ++k;
    if (k <= 1) return (c << 8) & 0x3FFu;
    uint32_t e = static_cast<uint32_t>(k - 1);
    const uint32_t r = c - (1u << k);
    uint32_t m = 0;
    if (k <= 10) {
        m = r << (10 - k);
    } else {
        const uint32_t sh = static_cast<uint32_t>(k - 10);
        uint32_t q = r >> sh;
        const uint32_t rem = r & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
        if (q == 1024u) { q = 0u; ++e; }
        m = q;
    }
    return ((e & 0x1Fu) << 10) | (m & 0x3FFu);
}

inline uint32_t astc_half_to_f32(uint32_t h) {
    h &= 0xFFFFu;
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return sign << 31;
        int k = 0;
        while ((1u << (k + 1)) <= mant) ++k;
        const uint32_t fe = static_cast<uint32_t>(k + 103);
        const uint32_t fm = (mant << (23 - k)) & 0x7FFFFFu;
        return (sign << 31) | (fe << 23) | fm;
    }
    if (exp == 31u)
        return (sign << 31) | (0xFFu << 23) | (mant << 13);
    return (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
}

inline uint32_t astc_half_to_unorm8(uint32_t h) {
    if (h & 0x8000u) return 0u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0u) return 0u;
    if (exp >= 15u) return 255u;
    const uint32_t shift = 25u - exp;
    const uint32_t num = (1024u + mant) * 255u;
    const uint32_t v = (num + (1u << (shift - 1u))) >> shift;
    return v > 255u ? 255u : v;
}

inline uint32_t astc_hash52(uint32_t p) {
    p ^= p >> 15;
    p -= p << 17;
    p += p << 7;
    p += p << 4;
    p ^= p >> 5;
    p += p << 16;
    p ^= p >> 7;
    p ^= p >> 3;
    p ^= p << 6;
    p ^= p >> 17;
    return p;
}

inline uint32_t astc_select_partition(uint32_t seed, uint32_t x, uint32_t y,
                                      uint32_t z, uint32_t partitioncount,
                                      uint32_t small_block) {
    if (small_block) {
        x <<= 1;
        y <<= 1;
        z <<= 1;
    }
    seed += (partitioncount - 1u) * 1024u;
    const uint32_t rnum = astc_hash52(seed);
    uint32_t s[12];
    s[0] = rnum & 0xFu;
    s[1] = (rnum >> 4) & 0xFu;
    s[2] = (rnum >> 8) & 0xFu;
    s[3] = (rnum >> 12) & 0xFu;
    s[4] = (rnum >> 16) & 0xFu;
    s[5] = (rnum >> 20) & 0xFu;
    s[6] = (rnum >> 24) & 0xFu;
    s[7] = (rnum >> 28) & 0xFu;
    s[8] = (rnum >> 18) & 0xFu;
    s[9] = (rnum >> 22) & 0xFu;
    s[10] = (rnum >> 26) & 0xFu;
    s[11] = ((rnum >> 30) | (rnum << 2)) & 0xFu;
    for (int i = 0; i < 12; ++i) s[i] = (s[i] * s[i]) & 0xFFu;
    uint32_t sh1, sh2;
    if (seed & 1u) {
        sh1 = (seed & 2u) ? 4u : 5u;
        sh2 = (partitioncount == 3u) ? 6u : 5u;
    } else {
        sh1 = (partitioncount == 3u) ? 6u : 5u;
        sh2 = (seed & 2u) ? 4u : 5u;
    }
    const uint32_t sh3 = (seed & 0x10u) ? sh1 : sh2;
    s[0] >>= sh1; s[2] >>= sh1; s[4] >>= sh1; s[6] >>= sh1;
    s[1] >>= sh2; s[3] >>= sh2; s[5] >>= sh2; s[7] >>= sh2;
    s[8] >>= sh3; s[9] >>= sh3; s[10] >>= sh3; s[11] >>= sh3;
    uint32_t a = (s[0] * x + s[1] * y + s[10] * z + (rnum >> 14)) & 0x3Fu;
    uint32_t b = (s[2] * x + s[3] * y + s[11] * z + (rnum >> 10)) & 0x3Fu;
    uint32_t c = (s[4] * x + s[5] * y + s[8] * z + (rnum >> 6)) & 0x3Fu;
    uint32_t d = (s[6] * x + s[7] * y + s[9] * z + (rnum >> 2)) & 0x3Fu;
    if (partitioncount < 4u) d = 0;
    if (partitioncount < 3u) c = 0;
    if (a >= b && a >= c && a >= d) return 0;
    if (b >= c && b >= d) return 1;
    if (c >= d) return 2;
    return 3;
}

// Decode one texel.  Returns false for illegal or out-of-subset blocks.
// hdr_profile opts into the bounded HDR endpoint/void-extent subset with
// exact LNS->FP16->saturating-UNORM8 output; it is not an RGBA16F surface.
// volume selects the bounded 2D-slice volume contract (standard 2D footprints
// only, no HDR profile/HDR blocks and no dual-plane blocks).
// G6.6r.6: F16=true implements the bounded HDR RGBA16F readback decoder for
// additive formats 64..77 (or standard footprints 16..43): LNS channels give
// exact lns_to_half, LNS-off 16-bit linear channels give exact
// unorm16_to_half(C/65536); dual-plane blocks reject loudly.
template <bool F16>
inline bool astc_decode_impl(uint32_t fmt, const uint8_t* block, uint32_t x,
                             uint32_t y, uint8_t out8[4], uint16_t out16[4],
                             bool hdr_profile, bool volume, bool reject_dual) {
    uint32_t std_fmt = fmt;
    if (F16) {
        if (is_astc_hdr_f16_format(fmt))
            std_fmt = astc_hdr_f16_std_format(fmt);
        else if (!(fmt >= 16 && fmt <= 43))
            return false;
    } else if (!is_astc_format(fmt)) {
        return false;
    }
    if (volume && (hdr_profile || F16 || !is_astc_volume_format(std_fmt)))
        return false;
    uint32_t bw, bh;
    astc_block_dims(std_fmt, &bw, &bh);
    if (x >= bw || y >= bh) return false;
    const bool srgb = (std_fmt & 1u) != 0 && !hdr_profile && !F16;
    AstcBits bb;
    std::memcpy(&bb.lo, block, 8);
    std::memcpy(&bb.hi, block + 8, 8);
    uint32_t mode = bb.get(0, 11);
    if ((mode & 0x1FFu) == 0x1FCu) {
        // Void-extent block: bits10..11 reserved must be 1, bit9 selects HDR.
        if (bb.get(10, 2) != 3u) return false;
        const bool hdr_void = bb.get(9, 1) != 0u;
        if (hdr_void && !hdr_profile) return false;
        const uint32_t min_s = bb.get(12, 13);
        const uint32_t max_s = bb.get(25, 13);
        const uint32_t min_t = bb.get(38, 13);
        const uint32_t max_t = bb.get(51, 13);
        if (!(min_s == 0x1FFFu && max_s == 0x1FFFu && min_t == 0x1FFFu &&
              max_t == 0x1FFFu)) {
            if (min_s >= max_s || min_t >= max_t) return false;
        }
        if (F16) {
            for (uint32_t i = 0; i < 4u; ++i) {
                if (hdr_void) {
                    out16[i] = static_cast<uint16_t>(bb.get(64u + 16u * i, 16));
                } else {
                    const uint32_t c = bb.get(64u + 16u * i + 8u, 8);
                    out16[i] = static_cast<uint16_t>(
                        astc_unorm16_to_half((c << 8) | c));
                }
            }
            return true;
        }
        if (hdr_void) {
            const uint32_t cols[4] = {
                astc_half_to_unorm8(bb.get(64, 16)),
                astc_half_to_unorm8(bb.get(80, 16)),
                astc_half_to_unorm8(bb.get(96, 16)),
                astc_half_to_unorm8(bb.get(112, 16)),
            };
            out8[0] = static_cast<uint8_t>(cols[0]);
            out8[1] = static_cast<uint8_t>(cols[1]);
            out8[2] = static_cast<uint8_t>(cols[2]);
            out8[3] = static_cast<uint8_t>(cols[3]);
            return true;
        }
        out8[0] = static_cast<uint8_t>(bb.get(72, 8));
        out8[1] = static_cast<uint8_t>(bb.get(88, 8));
        out8[2] = static_cast<uint8_t>(bb.get(104, 8));
        out8[3] = static_cast<uint8_t>(bb.get(120, 8));
        (void)srgb;
        return true;
    }
    AstcBlockMode bm;
    bool valid = false;
    astc_parse_block_mode(mode, bw, bh, &bm, &valid);
    if (!valid) return false;
    if (bm.Ww > bw || bm.Wh > bh || bm.Ww == 0 || bm.Wh == 0) return false;
    if (volume && bm.dual) return false;
    if (reject_dual && bm.dual) return false;
    uint32_t trits = 0, quints = 0, wbits = 0;
    if (!astc_weight_range(bm.P, bm.rho, &trits, &quints, &wbits))
        return false;
    const uint32_t grid_count = bm.Ww * bm.Wh;
    const uint32_t num_weights = grid_count * bm.planes;
    const uint32_t weight_bits =
        astc_bitcost(num_weights, trits, quints, wbits);
    if (num_weights > 64 || weight_bits > 96 || weight_bits < 24) return false;

    const uint32_t part_m1 = bb.get(11, 2);
    const uint32_t part_count = part_m1 + 1u;
    // The public specification forbids dual-plane 4-partition blocks.
    if (part_count == 4u && bm.dual) return false;
    const uint32_t partition_index = bb.get(13, 10);
    uint32_t extra_cem_bits = 0;
    uint32_t cems[4] = {0, 0, 0, 0};
    uint32_t config_bottom = 17;
    if (part_count == 1u) {
        cems[0] = cems[1] = cems[2] = cems[3] = bb.get(13, 4);
        config_bottom = 17;
    } else {
        const uint32_t selector = bb.get(23, 2);
        config_bottom = 29;
        if (selector == 0u) {
            const uint32_t shared_cem = bb.get(25, 4);
            for (uint32_t i = 0; i < 4u; ++i) cems[i] = shared_cem;
            extra_cem_bits = 0;
        } else {
            extra_cem_bits = 3u * part_count - 4u;
            const uint32_t weight_start = 128u - weight_bits;
            if (weight_start < extra_cem_bits) return false;
            const uint32_t high =
                bb.get(23, 6) |
                (bb.get(weight_start - extra_cem_bits, extra_cem_bits) << 6);
            const uint32_t base = selector - 1u;
            for (uint32_t i = 0; i < part_count; ++i) {
                const uint32_t cbit = (high >> (2u + i)) & 1u;
                const uint32_t m =
                    (high >> (2u + part_count + 2u * i)) & 3u;
                cems[i] = (((base + cbit) & 3u) << 2) | m;
            }
        }
    }
    uint32_t ep_counts[4] = {0, 0, 0, 0};
    uint32_t total_vals = 0;
    for (uint32_t i = 0; i < part_count; ++i) {
        ep_counts[i] = astc_ep_vals(cems[i]);
        total_vals += ep_counts[i];
    }
    auto cem_ok = [&](uint32_t c) {
        return hdr_profile || astc_ldr_cem(c);
    };
    for (uint32_t i = 0; i < part_count; ++i)
        if (!cem_ok(cems[i])) return false;
    if (total_vals > 18u) return false;
    const uint32_t reserved_extra =
        extra_cem_bits + (bm.dual ? 2u : 0u);
    if (config_bottom + reserved_extra + weight_bits > 128u) return false;
    const uint32_t remaining_bits =
        128u - config_bottom - reserved_extra - weight_bits;
    if (remaining_bits < (13u * total_vals + 4u) / 5u) return false;

    struct EpRange {
        uint32_t maxv, trits, quints, bits;
    };
    static const EpRange ranges[] = {
        {255, 0, 0, 8}, {191, 1, 0, 6}, {159, 0, 1, 5}, {127, 0, 0, 7},
        {95, 1, 0, 5},  {79, 0, 1, 4},  {63, 0, 0, 6},  {47, 1, 0, 4},
        {39, 0, 1, 3},  {31, 0, 0, 5},  {23, 1, 0, 3},  {19, 0, 1, 2},
        {15, 0, 0, 4},  {11, 1, 0, 2},  {9, 0, 1, 1},   {7, 0, 0, 3},
        {5, 1, 0, 1},   {3, 0, 0, 2},   {1, 0, 0, 1},
    };
    const EpRange* ep = nullptr;
    for (const EpRange& r : ranges) {
        if (astc_bitcost(total_vals, r.trits, r.quints, r.bits) <=
            remaining_bits) {
            ep = &r;
            break;
        }
    }
    if (!ep) return false;
    uint32_t ccs = 0;
    if (bm.dual) {
        if (128u < weight_bits + extra_cem_bits + 2u) return false;
        const uint32_t ccs_pos = 128u - weight_bits - extra_cem_bits - 2u;
        if (ccs_pos < config_bottom) return false;
        ccs = bb.get(ccs_pos, 2);
    }
    uint32_t part = 0;
    if (part_count > 1u) {
        part = astc_select_partition(partition_index, x, y, 0, part_count,
                                     (bw * bh < 31u) ? 1u : 0u);
    }
    uint32_t cem_sel = cems[part];
    uint32_t ep_offset = 0;
    for (uint32_t i = 0; i < part; ++i) ep_offset += ep_counts[i];
    const uint32_t n_sel = ep_counts[part];

    // Weight stream: reversed physical order, tail bits zero.
    AstcBits wstream = bb;
    wstream.reverse = true;
    wstream.total = weight_bits;

    auto weight_value = [&](uint32_t loc, uint32_t plane) -> uint32_t {
        const uint32_t idx = loc * bm.planes + plane;
        return astc_unquant_weight(
            astc_bise(wstream, idx, trits, quints, wbits), trits, quints,
            wbits);
    };
    uint32_t plane_weights[2] = {0, 0};
    for (uint32_t plane = 0; plane < bm.planes; ++plane) {
        const uint32_t D = (1024u + (bw / 2u)) / (bw - 1u);
        const uint32_t E = (1024u + (bh / 2u)) / (bh - 1u);
        const uint32_t cs = D * x;
        const uint32_t ct = E * y;
        const uint32_t gs = (cs * (bm.Ww - 1u) + 32u) >> 6;
        const uint32_t gt = (ct * (bm.Wh - 1u) + 32u) >> 6;
        const uint32_t js = gs >> 4, fs = gs & 15u;
        const uint32_t jt = gt >> 4, ft = gt & 15u;
        const uint32_t js1 = js + 1u < bm.Ww ? js + 1u : bm.Ww - 1u;
        const uint32_t jt1 = jt + 1u < bm.Wh ? jt + 1u : bm.Wh - 1u;
        const uint32_t p00 = weight_value(jt * bm.Ww + js, plane);
        const uint32_t p01 = weight_value(jt * bm.Ww + js1, plane);
        const uint32_t p10 = weight_value(jt1 * bm.Ww + js, plane);
        const uint32_t p11 = weight_value(jt1 * bm.Ww + js1, plane);
        const uint32_t w11 = (fs * ft + 8u) >> 4;
        const uint32_t w10 = ft - w11;
        const uint32_t w01 = fs - w11;
        const uint32_t w00 = 16u - fs - ft + w11;
        plane_weights[plane] =
            (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 8u) >> 4;
    }

    AstcBits estream = bb;
    estream.reverse = false;
    estream.base = config_bottom;
    estream.total = remaining_bits;
    uint32_t vals[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t k = 0; k < n_sel && k < 8; ++k) {
        const uint32_t raw = astc_bise(estream, ep_offset + k, ep->trits,
                                       ep->quints, ep->bits);
        vals[k] = astc_unquant_color(raw, ep->trits, ep->quints, ep->bits);
    }
    int e0[4], e1[4];
    bool lns[4];
    if (!astc_decode_endpoints_ext(cem_sel, vals, srgb, hdr_profile, e0, e1,
                                   lns))
        return false;
    const uint32_t w0 = plane_weights[0];
    const uint32_t w1 = bm.planes == 2 ? plane_weights[1] : w0;
    if (F16) {
        for (uint32_t ch = 0; ch < 4; ++ch) {
            const uint32_t w = (bm.planes == 2 && ch == ccs) ? w1 : w0;
            const uint32_t C = (static_cast<uint32_t>(e0[ch]) * (64u - w) +
                                static_cast<uint32_t>(e1[ch]) * w + 32u) >>
                               6;
            out16[ch] = static_cast<uint16_t>(
                lns[ch] ? astc_lns_to_half(C) : astc_unorm16_to_half(C));
        }
        return true;
    }
    uint8_t outc[4];
    for (uint32_t ch = 0; ch < 4; ++ch) {
        const uint32_t w = (bm.planes == 2 && ch == ccs) ? w1 : w0;
        const uint32_t C = (static_cast<uint32_t>(e0[ch]) * (64u - w) +
                            static_cast<uint32_t>(e1[ch]) * w + 32u) >>
                           6;
        if (lns[ch]) {
            outc[ch] = static_cast<uint8_t>(astc_half_to_unorm8(
                astc_lns_to_half(C)));
        } else {
            outc[ch] = static_cast<uint8_t>((C >> 8) & 0xFFu);
        }
    }
    out8[0] = outc[0];
    out8[1] = outc[1];
    out8[2] = outc[2];
    out8[3] = outc[3];
    return true;
}

inline bool decode_astc(uint32_t fmt, const uint8_t* block, uint32_t x,
                        uint32_t y, Rgba8* out, bool hdr_profile = false,
                        bool volume = false) {
    uint8_t o8[4] = {0, 0, 0, 0};
    uint16_t o16[4] = {0, 0, 0, 0};
    if (!astc_decode_impl<false>(fmt, block, x, y, o8, o16, hdr_profile,
                                 volume, false))
        return false;
    out->r = o8[0];
    out->g = o8[1];
    out->b = o8[2];
    out->a = o8[3];
    return true;
}

// G6.6r.6 bounded HDR-profile RGBA16F readback decode.  `fmt` is an additive
// internal descriptor ID 64..77 or the matching standard footprint 16..43.
// Returns four IEEE binary16 words; dual-plane blocks and non-standard
// footprints return false.
inline bool decode_astc_hdr_f16(uint32_t fmt, const uint8_t* block,
                                uint32_t x, uint32_t y, AstcF16* out) {
    uint8_t o8[4] = {0, 0, 0, 0};
    uint16_t o16[4] = {0, 0, 0, 0};
    if (!astc_decode_impl<true>(fmt, block, x, y, o8, o16, true, false,
                                true))
        return false;
    out->r = o16[0];
    out->g = o16[1];
    out->b = o16[2];
    out->a = o16[3];
    return true;
}

}  // namespace tex
}  // namespace aurora
