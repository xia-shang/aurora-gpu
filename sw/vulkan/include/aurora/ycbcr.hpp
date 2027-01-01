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
//   8-bit:
//     96  G8_B8R8_2PLANE_420_UNORM  (luma + interleaved Cb,Cr chroma)
//     97  G8_B8R8_2PLANE_422_UNORM
//     98  G8_B8_R8_3PLANE_420_UNORM (separate Y / Cb / Cr planes)
//     99  G8_B8_R8_3PLANE_422_UNORM
//     100 G8_B8_R8_3PLANE_444_UNORM
//     101 G8_B8R8_2PLANE_444_UNORM  (luma + full-size interleaved Cb,Cr)
//   10-bit (16-bit words, 10 valid MSBs; residual X = 6):
//     102 G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
//     103 G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16
//     104 G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16
//     105 G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16
//     106 G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16
//   12-bit (16-bit words, 12 valid MSBs; residual X = 4):
//     107 G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16
//     108 G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16
//     109 G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16
//     110 G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16
//     111 G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16
//   16-bit (16-bit words, residual = 0):
//     112 G16_B16R16_2PLANE_420_UNORM
//     113 G16_B16R16_2PLANE_422_UNORM
//     114 G16_B16_R16_3PLANE_420_UNORM
//     115 G16_B16_R16_3PLANE_422_UNORM
//     116 G16_B16_R16_3PLANE_444_UNORM
//   Optional VK_EXT_ycbcr_2plane_444_formats / Vulkan 1.3 2-plane 4:4:4
//   formats (full-size interleaved Cb,Cr plane, same geometry as ID 101):
//     117 G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16
//     118 G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16
//     119 G16_B16R16_2PLANE_444_UNORM
//   Single-plane packed 4:2:2 formats (2x1 texel block: Y even/Cb/Y odd/Cr
//   in G-style byte order or Cb/Y even/Cr/Y odd in B-style order, 4 bytes
//   for 8-bit and 8 bytes for 10/12/16-bit packed 16-bit words):
//     167 G8B8G8R8_422_UNORM
//     168 B8G8R8G8_422_UNORM
//     169 G10X6B10X6G10X6R10X6_422_UNORM_4PACK16
//     170 B10X6G10X6R10X6G10X6_422_UNORM_4PACK16
//     171 G12X4B12X4G12X4R12X4_422_UNORM_4PACK16
//     172 B12X4G12X4R12X4G12X4_422_UNORM_4PACK16
//     173 G16B16G16R16_422_UNORM
//     174 B16G16R16G16_422_UNORM
// IDs 92..95 remain loud-rejected BC6H/BC7 holes.
constexpr uint32_t TEXTURE_FORMAT_G8_B8R8_2PLANE_420 = 96;
constexpr uint32_t TEXTURE_FORMAT_G8_B8R8_2PLANE_422 = 97;
constexpr uint32_t TEXTURE_FORMAT_G8_B8_R8_3PLANE_420 = 98;
constexpr uint32_t TEXTURE_FORMAT_G8_B8_R8_3PLANE_422 = 99;
constexpr uint32_t TEXTURE_FORMAT_G8_B8_R8_3PLANE_444 = 100;
constexpr uint32_t TEXTURE_FORMAT_G8_B8R8_2PLANE_444 = 101;
constexpr uint32_t TEXTURE_FORMAT_G10X6_B10X6R10X6_2PLANE_420 = 102;
constexpr uint32_t TEXTURE_FORMAT_G10X6_B10X6R10X6_2PLANE_422 = 103;
constexpr uint32_t TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_420 = 104;
constexpr uint32_t TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_422 = 105;
constexpr uint32_t TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_444 = 106;
constexpr uint32_t TEXTURE_FORMAT_G12X4_B12X4R12X4_2PLANE_420 = 107;
constexpr uint32_t TEXTURE_FORMAT_G12X4_B12X4R12X4_2PLANE_422 = 108;
constexpr uint32_t TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_420 = 109;
constexpr uint32_t TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_422 = 110;
constexpr uint32_t TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_444 = 111;
constexpr uint32_t TEXTURE_FORMAT_G16_B16R16_2PLANE_420 = 112;
constexpr uint32_t TEXTURE_FORMAT_G16_B16R16_2PLANE_422 = 113;
constexpr uint32_t TEXTURE_FORMAT_G16_B16_R16_3PLANE_420 = 114;
constexpr uint32_t TEXTURE_FORMAT_G16_B16_R16_3PLANE_422 = 115;
constexpr uint32_t TEXTURE_FORMAT_G16_B16_R16_3PLANE_444 = 116;
constexpr uint32_t TEXTURE_FORMAT_G10X6_B10X6R10X6_2PLANE_444 = 117;
constexpr uint32_t TEXTURE_FORMAT_G12X4_B12X4R12X4_2PLANE_444 = 118;
constexpr uint32_t TEXTURE_FORMAT_G16_B16R16_2PLANE_444 = 119;
constexpr uint32_t TEXTURE_FORMAT_G8B8G8R8_422_UNORM = 167;
constexpr uint32_t TEXTURE_FORMAT_B8G8R8G8_422_UNORM = 168;
constexpr uint32_t TEXTURE_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16 = 169;
constexpr uint32_t TEXTURE_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16 = 170;
constexpr uint32_t TEXTURE_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16 = 171;
constexpr uint32_t TEXTURE_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16 = 172;
constexpr uint32_t TEXTURE_FORMAT_G16B16G16R16_422_UNORM = 173;
constexpr uint32_t TEXTURE_FORMAT_B16G16R16G16_422_UNORM = 174;
constexpr uint32_t TEXTURE_FORMAT_MAX = 174;

inline bool texture_ycbcr_is_packed422(uint32_t format) {
    return format >= TEXTURE_FORMAT_G8B8G8R8_422_UNORM &&
           format <= TEXTURE_FORMAT_B16G16R16G16_422_UNORM;
}
inline bool texture_is_ycbcr_format(uint32_t format) {
    return (format >= TEXTURE_FORMAT_G8_B8R8_2PLANE_420 && format <= 119u) ||
           texture_ycbcr_is_packed422(format);
}
inline bool texture_ycbcr_is_3plane(uint32_t format) {
    switch (format) {
        case TEXTURE_FORMAT_G8_B8_R8_3PLANE_420:
        case TEXTURE_FORMAT_G8_B8_R8_3PLANE_422:
        case TEXTURE_FORMAT_G8_B8_R8_3PLANE_444:
        case TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_420:
        case TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_422:
        case TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_444:
        case TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_420:
        case TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_422:
        case TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_444:
        case TEXTURE_FORMAT_G16_B16_R16_3PLANE_420:
        case TEXTURE_FORMAT_G16_B16_R16_3PLANE_422:
        case TEXTURE_FORMAT_G16_B16_R16_3PLANE_444:
            return true;
        default:
            return false;
    }
}
inline bool texture_ycbcr_x_subsampled(uint32_t format) {
    if (texture_ycbcr_is_packed422(format)) return true;
    switch (format) {
        case TEXTURE_FORMAT_G8_B8R8_2PLANE_420:
        case TEXTURE_FORMAT_G8_B8R8_2PLANE_422:
        case TEXTURE_FORMAT_G8_B8_R8_3PLANE_420:
        case TEXTURE_FORMAT_G8_B8_R8_3PLANE_422:
        case TEXTURE_FORMAT_G10X6_B10X6R10X6_2PLANE_420:
        case TEXTURE_FORMAT_G10X6_B10X6R10X6_2PLANE_422:
        case TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_420:
        case TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_422:
        case TEXTURE_FORMAT_G12X4_B12X4R12X4_2PLANE_420:
        case TEXTURE_FORMAT_G12X4_B12X4R12X4_2PLANE_422:
        case TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_420:
        case TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_422:
        case TEXTURE_FORMAT_G16_B16R16_2PLANE_420:
        case TEXTURE_FORMAT_G16_B16R16_2PLANE_422:
        case TEXTURE_FORMAT_G16_B16_R16_3PLANE_420:
        case TEXTURE_FORMAT_G16_B16_R16_3PLANE_422:
            return true;
        default:
            return false;
    }
}
inline bool texture_ycbcr_y_subsampled(uint32_t format) {
    switch (format) {
        case TEXTURE_FORMAT_G8_B8R8_2PLANE_420:
        case TEXTURE_FORMAT_G8_B8_R8_3PLANE_420:
        case TEXTURE_FORMAT_G10X6_B10X6R10X6_2PLANE_420:
        case TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_420:
        case TEXTURE_FORMAT_G12X4_B12X4R12X4_2PLANE_420:
        case TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_420:
        case TEXTURE_FORMAT_G16_B16R16_2PLANE_420:
        case TEXTURE_FORMAT_G16_B16_R16_3PLANE_420:
            return true;
        default:
            return false;
    }
}
inline uint32_t texture_ycbcr_bits(uint32_t format) {
    if (format == TEXTURE_FORMAT_G8B8G8R8_422_UNORM ||
        format == TEXTURE_FORMAT_B8G8R8G8_422_UNORM)
        return 8u;
    if (format == TEXTURE_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16 ||
        format == TEXTURE_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16)
        return 10u;
    if (format == TEXTURE_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16 ||
        format == TEXTURE_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16)
        return 12u;
    if (format == TEXTURE_FORMAT_G16B16G16R16_422_UNORM ||
        format == TEXTURE_FORMAT_B16G16R16G16_422_UNORM)
        return 16u;
    if ((format >= TEXTURE_FORMAT_G10X6_B10X6R10X6_2PLANE_420 &&
         format <= TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_444) ||
        format == TEXTURE_FORMAT_G10X6_B10X6R10X6_2PLANE_444)
        return 10u;
    if ((format >= TEXTURE_FORMAT_G12X4_B12X4R12X4_2PLANE_420 &&
         format <= TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_444) ||
        format == TEXTURE_FORMAT_G12X4_B12X4R12X4_2PLANE_444)
        return 12u;
    if ((format >= TEXTURE_FORMAT_G16_B16R16_2PLANE_420 &&
         format <= TEXTURE_FORMAT_G16_B16_R16_3PLANE_444) ||
        format == TEXTURE_FORMAT_G16_B16R16_2PLANE_444)
        return 16u;
    return 8u;
}
inline uint32_t texture_ycbcr_bytes_per_sample(uint32_t format) {
    return texture_ycbcr_bits(format) == 8u ? 1u : 2u;
}
inline uint32_t texture_ycbcr_word_shift(uint32_t format) {
    const uint32_t bits = texture_ycbcr_bits(format);
    if (bits == 8u || bits >= 16u) return 0u;
    return 16u - bits;
}
inline uint32_t texture_ycbcr_sample_mask(uint32_t format) {
    const uint32_t bits = texture_ycbcr_bits(format);
    return bits >= 16u ? 0xffffu : ((1u << bits) - 1u);
}
// Extract the valid UNORM sample from a little-endian 16-bit storage word;
// the residual low X bits of 10/12-bit formats are ignored.
inline uint32_t texture_ycbcr_decode_word(uint32_t format, uint32_t word) {
    return (word >> texture_ycbcr_word_shift(format)) &
           texture_ycbcr_sample_mask(format);
}
inline uint32_t texture_ycbcr_packed422_block_bytes(uint32_t format) {
    return 4u * texture_ycbcr_bytes_per_sample(format);
}
inline bool texture_ycbcr_packed422_is_b_layout(uint32_t format) {
    return format == TEXTURE_FORMAT_B8G8R8G8_422_UNORM ||
           format == TEXTURE_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16 ||
           format == TEXTURE_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16 ||
           format == TEXTURE_FORMAT_B16G16R16G16_422_UNORM;
}
inline uint32_t texture_ycbcr_packed422_y_word_offset(uint32_t format,
                                                       uint32_t x_parity) {
    return (x_parity ? 2u : 0u) +
           (texture_ycbcr_packed422_is_b_layout(format) ? 1u : 0u);
}
inline uint32_t texture_ycbcr_packed422_cb_word_offset(uint32_t format) {
    return texture_ycbcr_packed422_is_b_layout(format) ? 0u : 1u;
}
inline uint32_t texture_ycbcr_packed422_cr_word_offset(uint32_t format) {
    return texture_ycbcr_packed422_is_b_layout(format) ? 2u : 3u;
}
inline uint32_t texture_ycbcr_luma_row_pitch(uint32_t format,
                                             uint32_t width) {
    if (texture_ycbcr_is_packed422(format))
        return (width / 2u) * texture_ycbcr_packed422_block_bytes(format);
    return width * texture_ycbcr_bytes_per_sample(format);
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
// Plane 1 starts at align64(rowPitch * height); rowPitch is the luma byte
// row pitch (width * bytes_per_sample for 10/12/16-bit formats).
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
        texture_ycbcr_chroma_height(format, height) *
        texture_ycbcr_bytes_per_sample(format);
    return texture_align64(p1 + p1_bytes);
}
inline uint32_t texture_ycbcr_chroma_row_pitch(uint32_t format,
                                                uint32_t width) {
    if (texture_ycbcr_is_packed422(format))
        return texture_ycbcr_luma_row_pitch(format, width);
    const uint32_t bps = texture_ycbcr_bytes_per_sample(format);
    const uint32_t cw = texture_ycbcr_chroma_width(format, width);
    if (texture_ycbcr_is_3plane(format)) return cw * bps;
    // 2-plane chroma is interleaved Cb,Cr (2 samples per chroma texel):
    // subsampled x has width/2 texels -> width*bps bytes; 4:4:4 has width
    // texels -> 2*width*bps bytes.
    return cw * 2u * bps;
}
inline uint64_t texture_ycbcr_plane_bytes(uint32_t format, uint32_t width,
                                          uint32_t height, uint32_t plane) {
    if (texture_ycbcr_is_packed422(format)) {
        if (plane != 0) return 0ull;
        return static_cast<uint64_t>(
                   texture_ycbcr_luma_row_pitch(format, width)) *
               height;
    }
    const uint32_t bps = texture_ycbcr_bytes_per_sample(format);
    if (plane == 0)
        return static_cast<uint64_t>(width) * height * bps;
    const uint32_t cw = texture_ycbcr_chroma_width(format, width);
    const uint32_t ch = texture_ycbcr_chroma_height(format, height);
    if (texture_ycbcr_is_3plane(format))
        return static_cast<uint64_t>(cw) * ch * bps;
    // 2-plane chroma: interleaved Cb,Cr pair (2 samples per chroma texel).
    return static_cast<uint64_t>(cw) * 2ull * ch * bps;
}
inline uint64_t texture_ycbcr_plane_offset(uint32_t format, uint32_t width,
                                           uint32_t height, uint32_t row_pitch,
                                           uint32_t plane) {
    if (plane == 0 || texture_ycbcr_is_packed422(format)) return 0ull;
    if (plane == 1 || !texture_ycbcr_is_3plane(format))
        return texture_ycbcr_plane1_offset(width, height, row_pitch);
    return texture_ycbcr_plane2_offset(format, width, height, row_pitch);
}
inline uint64_t texture_ycbcr_image_bytes(uint32_t format, uint32_t width,
                                          uint32_t height, uint32_t row_pitch) {
    if (texture_ycbcr_is_packed422(format))
        return static_cast<uint64_t>(row_pitch) * height;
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

// Exact IEEE-754 binary32 bit pattern for a Q16.16 fixed raw UNORM sample:
// v_q16 represents raw_sample * 65536, and the normalized value is
// v_q16 / ((2^bits - 1) * 65536).  Integer round-to-nearest-even division
// keeps the C++, Python and RTL contracts bit-identical.  Passing exact
// integer samples as (sample << 16) reproduces the pinned 8/10/12/16-bit
// normalized conversions.
inline int texture_ycbcr_msb64(uint64_t v) {
    int msb = 63;
    for (uint64_t t = v; (t & 0x8000000000000000ull) == 0; t <<= 1) --msb;
    return msb;
}
inline uint32_t texture_ycbcr_unorm_to_f32_bits_q16(uint32_t v_q16,
                                                     uint32_t bits) {
    const uint32_t maxv = bits >= 16u ? 65535u : ((1u << bits) - 1u);
    const uint64_t den = static_cast<uint64_t>(maxv) << 16;
    if (v_q16 == 0) return 0u;
    if (static_cast<uint64_t>(v_q16) >= den) return 0x3f800000u;
    const uint64_t v64 = v_q16;
    const int mv = texture_ycbcr_msb64(v64);
    const int md = texture_ycbcr_msb64(den);
    int k = 23 + md - mv;
    uint64_t num = v64 << k;
    if (num < (den << 23)) {
        num <<= 1;
        ++k;
    }
    uint64_t q = num / den;
    const uint64_t rem = num % den;
    if (rem * 2 > den || (rem * 2 == den && (q & 1ull) != 0)) ++q;
    uint32_t exp = static_cast<uint32_t>(150 - k);
    if (q >= (1ull << 24)) {
        q >>= 1;
        ++exp;
    }
    return (exp << 23) | (static_cast<uint32_t>(q) & 0x7fffffu);
}
inline uint32_t texture_ycbcr_unorm_to_f32_bits(uint32_t v, uint32_t bits) {
    return texture_ycbcr_unorm_to_f32_bits_q16(v << 16, bits);
}
inline uint32_t texture_ycbcr_u8_to_f32_bits(uint32_t v) {
    return texture_ycbcr_unorm_to_f32_bits_q16((v & 0xffu) << 16, 8u);
}

// Exact integer conversion contract shared by RefBackend, RTL TMU and the
// Python model.  Inputs are filtered raw N-bit samples in Q16.16 fixed raw
// units (raw_sample * 65536; nearest sampling passes sample << 16); the
// configured component swizzle is applied first, then range expansion, then
// the model conversion.  Range expansion uses Q16.16 fixed point with
// K = floor(2^32 / span) and floor(delta_q16 * K / 2^32); for integer 8-bit
// samples this is bit-identical to the pinned legacy 8-bit contract after
// the standard clamp.  Outputs are IEEE-754 binary32 bit patterns.
inline void texture_ycbcr_sample_bits_depth_q16(uint32_t config,
                                                uint32_t bits,
                                                uint32_t y_q16,
                                                uint32_t cb_q16,
                                                uint32_t cr_q16,
                                                uint32_t out[4]) {
    if (bits != 8u && bits != 10u && bits != 12u && bits != 16u) bits = 8u;
    const uint32_t maxv =
        bits >= 16u ? 0xffffu : ((1u << bits) - 1u);
    const uint32_t max_q16 = maxv << 16;
    const uint32_t model =
        (config >> TEXTURE_YCBCR_MODEL_SHIFT) & TEXTURE_YCBCR_MODEL_MASK;
    const bool narrow = (config & TEXTURE_YCBCR_FLAG_NARROW) != 0;
    const uint32_t raw[4] = {cr_q16, y_q16, cb_q16, max_q16};
    auto apply_swizzle = [&](uint32_t code, uint32_t identity_idx) -> uint32_t {
        if (code == TEXTURE_SWIZZLE_IDENTITY) return raw[identity_idx];
        switch (code) {
            case TEXTURE_SWIZZLE_ZERO: return 0u;
            case TEXTURE_SWIZZLE_ONE: return max_q16;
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
    const uint32_t sr = apply_swizzle(code_r, 0);
    const uint32_t sg = apply_swizzle(code_g, 1);
    const uint32_t sb = apply_swizzle(code_b, 2);
    const uint32_t sa = apply_swizzle(code_a, 3);
    if (model == TEXTURE_YCBCR_MODEL_RGB_IDENTITY) {
        out[0] = texture_ycbcr_unorm_to_f32_bits_q16(sr, bits);
        out[1] = texture_ycbcr_unorm_to_f32_bits_q16(sg, bits);
        out[2] = texture_ycbcr_unorm_to_f32_bits_q16(sb, bits);
        out[3] = texture_ycbcr_unorm_to_f32_bits_q16(sa, bits);
        return;
    }
    auto clamp_s = [](int64_t v, int64_t lo, int64_t hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    };
    const uint32_t scale = 1u << (bits - 8u);
    const int64_t full_span = static_cast<int64_t>((1ull << bits) - 1ull);
    const int64_t span_y = narrow ? 219ll * scale : full_span;
    const int64_t span_c = narrow ? 224ll * scale : full_span;
    const int64_t offset_y = narrow ? 16ll * scale : 0ll;
    const int64_t offset_c = 1ll << (bits - 1u);
    const int64_t k_y = static_cast<int64_t>(0x100000000ull /
                                              static_cast<uint64_t>(span_y));
    const int64_t k_c = static_cast<int64_t>(0x100000000ull /
                                              static_cast<uint64_t>(span_c));
    auto expand = [&](uint32_t s, int64_t off, int64_t k,
                      int64_t lo, int64_t hi) -> int64_t {
        const int64_t q = texture_ycbcr_floor_shr(
            (static_cast<int64_t>(s) - (off << 16)) * k, 32);
        return clamp_s(q, lo, hi);
    };
    int64_t yq = expand(sg, offset_y, k_y, 0, 65536);
    int64_t cbq = expand(sb, offset_c, k_c, -32768, 32768);
    int64_t crq = expand(sr, offset_c, k_c, -32768, 32768);
    if (model == TEXTURE_YCBCR_MODEL_YCBCR_IDENTITY) {
        out[0] = texture_ycbcr_q16_to_f32_bits(static_cast<int32_t>(crq));
        out[1] = texture_ycbcr_q16_to_f32_bits(static_cast<int32_t>(yq));
        out[2] = texture_ycbcr_q16_to_f32_bits(static_cast<int32_t>(cbq));
        out[3] = texture_ycbcr_unorm_to_f32_bits_q16(sa, bits);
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
    out[3] = texture_ycbcr_unorm_to_f32_bits_q16(sa, bits);
}

inline void texture_ycbcr_sample_bits_depth(uint32_t config, uint32_t bits,
                                            uint32_t y, uint32_t cb,
                                            uint32_t cr, uint32_t out[4]) {
    texture_ycbcr_sample_bits_depth_q16(config, bits, y << 16, cb << 16,
                                         cr << 16, out);
}

// Pinned 8-bit wrapper preserving the legacy API/contract.
inline void texture_ycbcr_sample_bits(uint32_t config, uint8_t y8,
                                       uint8_t cb8, uint8_t cr8,
                                       uint32_t out[4]) {
    texture_ycbcr_sample_bits_depth(config, 8u, y8, cb8, cr8, out);
}

}  // namespace ycbcr
}  // namespace aurora
