// Exact BC1..BC5 block decode for the Aurora texture unit.
//
// This header is the C++ copy of the normative integer contract in
// sw/aurora_asm/bc.py and hw/src/main/scala/aurora/TextureUnit.scala:
// expanded 8-bit endpoints, truncating integer interpolation (c2=(2*c0+c1)/3,
// c3=(c0+2*c1)/3), BC2/BC3 always four-colour, BC1 three-colour plus
// transparent black only when color0 <= color1, and truncated /7, /5 alpha
// interpolation.  The Vulkan ICD testbench decodes with the same functions so
// the host reference, RefBackend and RTL agree bit for bit.
#pragma once

#include <cstdint>

namespace aurora {
namespace tex {

struct Rgba8 {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t a = 255;
};

inline bool is_bc_format(uint32_t fmt) { return fmt >= 4 && fmt <= 11; }

inline uint32_t bc_block_bytes(uint32_t fmt) {
    return (fmt == 6 || fmt == 7 || fmt == 8 || fmt == 9 || fmt == 11) ? 16
                                                                      : 8;
}

inline void expand565(uint16_t v, uint8_t* r, uint8_t* g, uint8_t* b) {
    const uint32_t r5 = (v >> 11) & 0x1f;
    const uint32_t g6 = (v >> 5) & 0x3f;
    const uint32_t b5 = v & 0x1f;
    *r = static_cast<uint8_t>((r5 << 3) | (r5 >> 2));
    *g = static_cast<uint8_t>((g6 << 2) | (g6 >> 4));
    *b = static_cast<uint8_t>((b5 << 3) | (b5 >> 2));
}

inline uint16_t le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

inline uint32_t le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t le48(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 6; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

inline uint64_t le64(const uint8_t* p) {
    return static_cast<uint64_t>(le32(p)) |
           (static_cast<uint64_t>(le32(p + 4)) << 32);
}

inline Rgba8 color_block(const uint8_t* block, uint32_t texel, bool force4) {
    const uint16_t c0 = le16(block);
    const uint16_t c1 = le16(block + 2);
    uint8_t r0, g0, b0, r1, g1, b1;
    expand565(c0, &r0, &g0, &b0);
    expand565(c1, &r1, &g1, &b1);
    const bool four = force4 || c0 > c1;
    Rgba8 out;
    if (four) {
        out.r = static_cast<uint8_t>((2 * r0 + r1) / 3);
        out.g = static_cast<uint8_t>((2 * g0 + g1) / 3);
        out.b = static_cast<uint8_t>((2 * b0 + b1) / 3);
    } else {
        out.r = static_cast<uint8_t>((r0 + r1) / 2);
        out.g = static_cast<uint8_t>((g0 + g1) / 2);
        out.b = static_cast<uint8_t>((b0 + b1) / 2);
    }
    Rgba8 third;
    third.r = static_cast<uint8_t>((r0 + 2 * r1) / 3);
    third.g = static_cast<uint8_t>((g0 + 2 * g1) / 3);
    third.b = static_cast<uint8_t>((b0 + 2 * b1) / 3);
    third.a = 255;
    const uint32_t idx = (le32(block + 4) >> (2 * texel)) & 0x3;
    if (idx == 0) return Rgba8{r0, g0, b0, 255};
    if (idx == 1) return Rgba8{r1, g1, b1, 255};
    if (idx == 2) return out;
    if (!four) return Rgba8{0, 0, 0, 0};
    return third;
}

inline uint8_t alpha_block(const uint8_t* block, uint32_t texel) {
    const uint32_t a0 = block[0];
    const uint32_t a1 = block[1];
    uint8_t table[8];
    table[0] = static_cast<uint8_t>(a0);
    table[1] = static_cast<uint8_t>(a1);
    if (a0 > a1) {
        table[2] = static_cast<uint8_t>((6 * a0 + a1) / 7);
        table[3] = static_cast<uint8_t>((5 * a0 + 2 * a1) / 7);
        table[4] = static_cast<uint8_t>((4 * a0 + 3 * a1) / 7);
        table[5] = static_cast<uint8_t>((3 * a0 + 4 * a1) / 7);
        table[6] = static_cast<uint8_t>((2 * a0 + 5 * a1) / 7);
        table[7] = static_cast<uint8_t>((a0 + 6 * a1) / 7);
    } else {
        table[2] = static_cast<uint8_t>((4 * a0 + a1) / 5);
        table[3] = static_cast<uint8_t>((3 * a0 + 2 * a1) / 5);
        table[4] = static_cast<uint8_t>((2 * a0 + 3 * a1) / 5);
        table[5] = static_cast<uint8_t>((a0 + 4 * a1) / 5);
        table[6] = 0;
        table[7] = 255;
    }
    const uint64_t bits = le48(block + 2);
    return table[(bits >> (3 * texel)) & 0x7];
}

// Decode one texel of a compressed block.  `fmt` uses the TEX descriptor
// encoding (4/5 BC1, 6/7 BC2, 8/9 BC3, 10 BC4, 11 BC5).
inline Rgba8 decode_bc(uint32_t fmt, const uint8_t* block, uint32_t texel) {
    switch (fmt) {
        case 4:
        case 5:
            return color_block(block, texel, false);
        case 6:
        case 7: {
            const uint32_t nib =
                (le64(block) >> (4 * texel)) & 0xf;
            Rgba8 c = color_block(block + 8, texel, true);
            c.a = static_cast<uint8_t>(nib * 17);
            return c;
        }
        case 8:
        case 9: {
            Rgba8 c = color_block(block + 8, texel, true);
            c.a = alpha_block(block, texel);
            return c;
        }
        case 10:
            return Rgba8{alpha_block(block, texel), 0, 0, 255};
        case 11:
            return Rgba8{alpha_block(block, texel),
                         alpha_block(block + 8, texel), 0, 255};
        default:
            return Rgba8{0, 0, 0, 0};
    }
}

}  // namespace tex
}  // namespace aurora
