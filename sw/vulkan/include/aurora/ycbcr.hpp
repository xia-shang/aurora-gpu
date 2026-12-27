// Shared Vulkan 1.1 sampler Y'CbCr conversion contract.
//
// Single source of truth for the internal multi-planar format IDs, plane
// geometry, descriptor configuration word and fixed-point conversion math
// shared by the ICD, RefBackend and the RTL TMU (TextureUnit.scala mirrors the
// integer contract).  This header is Vulkan-header-free so the host backends
// can include it; the ICD VkFormat mapping lives in src/icd/ycbcr_format.hpp.
#pragma once

#include <cstdint>
#include <cstring>

namespace aurora {
namespace ycbcr {

// Internal 48-byte TEX descriptor format IDs for the bounded core Vulkan 1.1
// multi-planar UNORM formats:
//   96  G8_B8R8_2PLANE_420_UNORM  (luma + interleaved Cb,Cr chroma)
//   97  G8_B8R8_2PLANE_422_UNORM
//   98  G8_B8_R8_3PLANE_420_UNORM (separate Y / Cb / Cr planes)
//   99  G8_B8_R8_3PLANE_422_UNORM
//   100 G8_B8_R8_3PLANE_444_UNORM
//   101 G8_B8R8_2PLANE_444_UNORM  (luma + full-size interleaved Cb,Cr)
// IDs 92..95 remain loud-rejected BC6H/BC7 holes.
constexpr uint32_t TEXTURE_FORMAT_G8_B8R8_2PLANE_420 = 96;
constexpr uint32_t TEXTURE_FORMAT_G8_B8R8_2PLANE_422 = 97;
constexpr uint32_t TEXTURE_FORMAT_G8_B8_R8_3PLANE_420 = 98;
constexpr uint32_t TEXTURE_FORMAT_G8_B8_R8_3PLANE_422 = 99;
constexpr uint32_t TEXTURE_FORMAT_G8_B8_R8_3PLANE_444 = 100;
constexpr uint32_t TEXTURE_FORMAT_G8_B8R8_2PLANE_444 = 101;
constexpr uint32_t TEXTURE_FORMAT_MAX = 101;

inline bool texture_is_ycbcr_format(uint32_t format) {
    return format >= TEXTURE_FORMAT_G8_B8R8_2PLANE_420 &&
           format <= TEXTURE_FORMAT_G8_B8R8_2PLANE_444;
}
inline bool texture_ycbcr_is_3plane(uint32_t format) {
    return format >= TEXTURE_FORMAT_G8_B8_R8_3PLANE_420 &&
           format <= TEXTURE_FORMAT_G8_B8_R8_3PLANE_444;
}
inline bool texture_ycbcr_x_subsampled(uint32_t format) {
    return format >= TEXTURE_FORMAT_G8_B8R8_2PLANE_420 &&
           format <= TEXTURE_FORMAT_G8_B8_R8_3PLANE_422;
}
inline bool texture_ycbcr_y_subsampled(uint32_t format) {
    return format == TEXTURE_FORMAT_G8_B8R8_2PLANE_420 ||
           format == TEXTURE_FORMAT_G8_B8_R8_3PLANE_420;
}

// YCbCr conversion configuration word stored in descriptor MIP_STRIDE
// (valid bits 0..19; upper bits must be zero and reject/fault loudly):
//   bits 0..2:  VkSamplerYcbcrModelConversion numeric value (0 RGB_IDENTITY,
//               1 YCBCR_IDENTITY, 2 YCBCR_709, 3 YCBCR_601, 4 YCBCR_2020;
//               5..7 reserved/unsupported)
//   bit  3:     VK_SAMPLER_YCBCR_RANGE_ITU_NARROW (0 = ITU_FULL)
//   bit  4:     xChromaOffset == COSITED_EVEN (0 = MIDPOINT)
//   bit  5:     yChromaOffset == COSITED_EVEN (0 = MIDPOINT; ignored for 422)
//   bit  6:     chromaFilter == VK_FILTER_LINEAR
//   bit  7:     legacy alpha ZERO alias (used when bits 17..19 are 0)
//   bits 8..10: components.r VkComponentSwizzle (0 IDENTITY, 1 ZERO, 2 ONE,
//               3 R, 4 G, 5 B, 6 A; 7 invalid)
//   bits 11..13 components.g
//   bits 14..16 components.b
//   bits 17..19 components.a
constexpr uint32_t TEXTURE_YCBCR_MODEL_SHIFT = 0;
constexpr uint32_t TEXTURE_YCBCR_MODEL_MASK = 0x7u;
constexpr uint32_t TEXTURE_YCBCR_FLAG_NARROW = 1u << 3;
constexpr uint32_t TEXTURE_YCBCR_FLAG_X_COSITED = 1u << 4;
constexpr uint32_t TEXTURE_YCBCR_FLAG_Y_COSITED = 1u << 5;
constexpr uint32_t TEXTURE_YCBCR_FLAG_CHROMA_LINEAR = 1u << 6;
constexpr uint32_t TEXTURE_YCBCR_FLAG_ALPHA_ZERO = 1u << 7;
constexpr uint32_t TEXTURE_YCBCR_SWIZZLE_R_SHIFT = 8;
constexpr uint32_t TEXTURE_YCBCR_SWIZZLE_G_SHIFT = 11;
constexpr uint32_t TEXTURE_YCBCR_SWIZZLE_B_SHIFT = 14;
constexpr uint32_t TEXTURE_YCBCR_SWIZZLE_A_SHIFT = 17;
constexpr uint32_t TEXTURE_YCBCR_SWIZZLE_MASK = 0x7u;
constexpr uint32_t TEXTURE_YCBCR_CONFIG_VALID = 0x000fffffu;
constexpr uint32_t TEXTURE_YCBCR_MODEL_RGB_IDENTITY = 0;
constexpr uint32_t TEXTURE_YCBCR_MODEL_YCBCR_IDENTITY = 1;
constexpr uint32_t TEXTURE_YCBCR_MODEL_YCBCR_709 = 2;
constexpr uint32_t TEXTURE_YCBCR_MODEL_YCBCR_601 = 3;
constexpr uint32_t TEXTURE_YCBCR_MODEL_YCBCR_2020 = 4;
// VkComponentSwizzle numeric encodings (same values as vulkan_core.h).
constexpr uint32_t TEXTURE_SWIZZLE_IDENTITY = 0;
constexpr uint32_t TEXTURE_SWIZZLE_ZERO = 1;
constexpr uint32_t TEXTURE_SWIZZLE_ONE = 2;
constexpr uint32_t TEXTURE_SWIZZLE_R = 3;
constexpr uint32_t TEXTURE_SWIZZLE_G = 4;
constexpr uint32_t TEXTURE_SWIZZLE_B = 5;
constexpr uint32_t TEXTURE_SWIZZLE_A = 6;

inline uint64_t texture_align64(uint64_t v) { return (v + 63ull) & ~63ull; }

inline uint32_t texture_ycbcr_chroma_width(uint32_t format, uint32_t width) {
    return texture_is_ycbcr_format(format) && texture_ycbcr_x_subsampled(format)
               ? width / 2u
               : width;
}
inline uint32_t texture_ycbcr_chroma_height(uint32_t format, uint32_t height) {
    return texture_is_ycbcr_format(format) && texture_ycbcr_y_subsampled(format)
               ? height / 2u
               : height;
}
// Plane 1 starts at align64(rowPitch * height) (rowPitch == width for Y).
inline uint64_t texture_ycbcr_plane1_offset(uint32_t width, uint32_t height,
                                             uint32_t row_pitch) {
    return texture_align64(static_cast<uint64_t>(row_pitch) * height);
}
// Plane 2 (3-plane formats only) starts at align64(plane1 + plane1 bytes).
inline uint64_t texture_ycbcr_plane2_offset(uint32_t format, uint32_t width,
                                             uint32_t height,
                                             uint32_t row_pitch) {
    if (!texture_ycbcr_is_3plane(format)) return 0ull;
    const uint64_t p1 = texture_ycbcr_plane1_offset(width, height, row_pitch);
    const uint64_t p1_bytes = static_cast<uint64_t>(
        texture_ycbcr_chroma_width(format, width)) *
        texture_ycbcr_chroma_height(format, height);
    return texture_align64(p1 + p1_bytes);
}
inline uint32_t texture_ycbcr_chroma_row_pitch(uint32_t format,
                                                uint32_t width) {
    if (texture_ycbcr_is_3plane(format))
        return texture_ycbcr_chroma_width(format, width);
    // 2-plane chroma is interleaved Cb,Cr (2 bytes per chroma texel):
    // subsampled x has width/2 texels -> width bytes; 4:4:4 has width texels
    // -> 2*width bytes.
    return texture_ycbcr_x_subsampled(format) ? width : width * 2u;
}
inline uint64_t texture_ycbcr_plane_bytes(uint32_t format, uint32_t width,
                                          uint32_t height, uint32_t plane) {
    if (plane == 0) return static_cast<uint64_t>(width) * height;
    const uint32_t cw = texture_ycbcr_chroma_width(format, width);
    const uint32_t ch = texture_ycbcr_chroma_height(format, height);
    if (texture_ycbcr_is_3plane(format))
        return static_cast<uint64_t>(cw) * ch;
    // 2-plane chroma: interleaved Cb,Cr pair (2 bytes per chroma texel).
    return static_cast<uint64_t>(cw) * 2ull * ch;
}
inline uint64_t texture_ycbcr_plane_offset(uint32_t format, uint32_t width,
                                           uint32_t height, uint32_t row_pitch,
                                           uint32_t plane) {
    if (plane == 0) return 0ull;
    if (plane == 1 || !texture_ycbcr_is_3plane(format))
        return texture_ycbcr_plane1_offset(width, height, row_pitch);
    return texture_ycbcr_plane2_offset(format, width, height, row_pitch);
}
inline uint64_t texture_ycbcr_image_bytes(uint32_t format, uint32_t width,
                                          uint32_t height, uint32_t row_pitch) {
    const uint32_t last = texture_ycbcr_is_3plane(format) ? 2u : 1u;
    return texture_ycbcr_plane_offset(format, width, height, row_pitch, last) +
           texture_ycbcr_plane_bytes(format, width, height, last);
}

inline uint32_t texture_ycbcr_swizzle(uint32_t config, uint32_t shift) {
    return (config >> shift) & TEXTURE_YCBCR_SWIZZLE_MASK;
}

inline int64_t texture_ycbcr_floor_shr(int64_t x, unsigned shift) {
    const int64_t mask = (1ll << shift) - 1ll;
    if (x >= 0) return x >> shift;
    return -(((-x) + mask) >> shift);
}

// Exact Q16.16 signed fixed-point -> IEEE-754 binary32 bit pattern, with
// truncation toward zero at 24 significant bits (inputs are bounded so the
// conversion is exact below 2^-7).  Shared with the RTL TMU.
inline uint32_t texture_ycbcr_q16_to_f32_bits(int32_t q) {
    const uint32_t sign = q < 0 ? 0x80000000u : 0u;
    const uint32_t mag =
        q < 0 ? static_cast<uint32_t>(-static_cast<int64_t>(q))
              : static_cast<uint32_t>(q);
    if (mag == 0) return 0u;
    int msb = 31;
    for (uint32_t t = mag; (t & 0x80000000u) == 0; t <<= 1) --msb;
    const uint32_t exp = static_cast<uint32_t>(127 + msb - 16);
    const uint32_t frac =
        static_cast<uint32_t>((static_cast<uint64_t>(mag) << (23 - msb)) &
                              0x7fffffu);
    return sign | (exp << 23) | frac;
}

inline uint32_t texture_ycbcr_u8_to_f32_bits(uint8_t v) {
    const float f = static_cast<float>(v) / 255.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof bits);
    return bits;
}

// Exact integer conversion contract shared by RefBackend, RTL TMU and the
// Python model.  Inputs are the filtered 8-bit samples (R/Cr, G/Y, B/Cb as
// stored in the multi-planar image).  The configured component swizzle is
// applied first, then range expansion, then the model conversion.  Outputs
// are IEEE-754 binary32 bit patterns (RGB in the sampled model domain, alpha
// 0/1 or the swizzled raw alpha sample).
inline void texture_ycbcr_sample_bits(uint32_t config, uint8_t y8,
                                       uint8_t cb8, uint8_t cr8,
                                       uint32_t out[4]) {
    const uint32_t model =
        (config >> TEXTURE_YCBCR_MODEL_SHIFT) & TEXTURE_YCBCR_MODEL_MASK;
    const bool narrow = (config & TEXTURE_YCBCR_FLAG_NARROW) != 0;
    const uint8_t raw[4] = {cr8, y8, cb8, 255u};
    auto apply_swizzle = [&](uint32_t code, uint32_t identity_idx) -> uint8_t {
        if (code == TEXTURE_SWIZZLE_IDENTITY) return raw[identity_idx];
        switch (code) {
            case TEXTURE_SWIZZLE_ZERO: return 0u;
            case TEXTURE_SWIZZLE_ONE: return 255u;
            case TEXTURE_SWIZZLE_R: return raw[0];
            case TEXTURE_SWIZZLE_G: return raw[1];
            case TEXTURE_SWIZZLE_B: return raw[2];
            case TEXTURE_SWIZZLE_A: return raw[3];
            default: return 0u;
        }
    };
    uint32_t code_r = texture_ycbcr_swizzle(config,
                                            TEXTURE_YCBCR_SWIZZLE_R_SHIFT);
    uint32_t code_g = texture_ycbcr_swizzle(config,
                                            TEXTURE_YCBCR_SWIZZLE_G_SHIFT);
    uint32_t code_b = texture_ycbcr_swizzle(config,
                                            TEXTURE_YCBCR_SWIZZLE_B_SHIFT);
    uint32_t code_a = texture_ycbcr_swizzle(config,
                                            TEXTURE_YCBCR_SWIZZLE_A_SHIFT);
    // Legacy bit-7 alpha ZERO encoding when bits 17..19 are clear.
    if (code_a == TEXTURE_SWIZZLE_IDENTITY &&
        (config & TEXTURE_YCBCR_FLAG_ALPHA_ZERO) != 0)
        code_a = TEXTURE_SWIZZLE_ZERO;
    const uint8_t sr = apply_swizzle(code_r, 0);
    const uint8_t sg = apply_swizzle(code_g, 1);
    const uint8_t sb = apply_swizzle(code_b, 2);
    const uint8_t sa = apply_swizzle(code_a, 3);
    if (model == TEXTURE_YCBCR_MODEL_RGB_IDENTITY) {
        out[0] = texture_ycbcr_u8_to_f32_bits(sr);
        out[1] = texture_ycbcr_u8_to_f32_bits(sg);
        out[2] = texture_ycbcr_u8_to_f32_bits(sb);
        out[3] = texture_ycbcr_u8_to_f32_bits(sa);
        return;
    }
    auto clamp_s = [](int64_t v, int64_t lo, int64_t hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    };
    int64_t yq =
        narrow ? texture_ycbcr_floor_shr((static_cast<int64_t>(sg) - 16) * 76608, 8)
               : texture_ycbcr_floor_shr(static_cast<int64_t>(sg) * 65793, 8);
    yq = clamp_s(yq, 0, 65536);
    int64_t cbq =
        narrow ? texture_ycbcr_floor_shr((static_cast<int64_t>(sb) - 128) * 74898, 8)
               : texture_ycbcr_floor_shr((static_cast<int64_t>(sb) - 128) * 65793, 8);
    int64_t crq =
        narrow ? texture_ycbcr_floor_shr((static_cast<int64_t>(sr) - 128) * 74898, 8)
               : texture_ycbcr_floor_shr((static_cast<int64_t>(sr) - 128) * 65793, 8);
    cbq = clamp_s(cbq, -32768, 32768);
    crq = clamp_s(crq, -32768, 32768);
    if (model == TEXTURE_YCBCR_MODEL_YCBCR_IDENTITY) {
        out[0] = texture_ycbcr_q16_to_f32_bits(static_cast<int32_t>(crq));
        out[1] = texture_ycbcr_q16_to_f32_bits(static_cast<int32_t>(yq));
        out[2] = texture_ycbcr_q16_to_f32_bits(static_cast<int32_t>(cbq));
        out[3] = texture_ycbcr_u8_to_f32_bits(sa);
        return;
    }
    int64_t r_q = 0, g_cb = 0, g_cr = 0, b_cb = 0;
    switch (model) {
        case TEXTURE_YCBCR_MODEL_YCBCR_601:
            r_q = 91881; g_cb = -22553; g_cr = -46802; b_cb = 116130;
            break;
        case TEXTURE_YCBCR_MODEL_YCBCR_709:
            r_q = 103206; g_cb = -12276; g_cr = -30679; b_cb = 121609;
            break;
        case TEXTURE_YCBCR_MODEL_YCBCR_2020:
            r_q = 96639; g_cb = -10784; g_cr = -37444; b_cb = 123299;
            break;
        default:
            r_q = g_cb = g_cr = b_cb = 0;
            break;
    }
    const int64_t rq =
        yq + texture_ycbcr_floor_shr(r_q * crq, 16);
    const int64_t gq =
        yq + texture_ycbcr_floor_shr(g_cb * cbq, 16) +
        texture_ycbcr_floor_shr(g_cr * crq, 16);
    const int64_t bq =
        yq + texture_ycbcr_floor_shr(b_cb * cbq, 16);
    out[0] = texture_ycbcr_q16_to_f32_bits(
        static_cast<int32_t>(clamp_s(rq, 0, 65536)));
    out[1] = texture_ycbcr_q16_to_f32_bits(
        static_cast<int32_t>(clamp_s(gq, 0, 65536)));
    out[2] = texture_ycbcr_q16_to_f32_bits(
        static_cast<int32_t>(clamp_s(bq, 0, 65536)));
    out[3] = texture_ycbcr_u8_to_f32_bits(sa);
}

}  // namespace ycbcr
}  // namespace aurora
