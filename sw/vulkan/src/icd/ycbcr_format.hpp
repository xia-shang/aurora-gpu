// Vulkan VkFormat-level helpers for the core Vulkan 1.1 sampler Y'CbCr
// conversion subset (ICD-private; included only by src/icd/icd.cpp and
// src/icd/ycbcr_format.cpp).
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

#include "aurora/backend.hpp"
#include "aurora/ycbcr.hpp"

namespace aurora {
namespace ycbcr_icd {

struct YcbcrConfig {
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkSamplerYcbcrModelConversion model =
        VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
    VkSamplerYcbcrRange range = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
    VkComponentMapping components{};
    VkChromaLocation x_location = VK_CHROMA_LOCATION_COSITED_EVEN;
    VkChromaLocation y_location = VK_CHROMA_LOCATION_COSITED_EVEN;
    VkFilter chroma_filter = VK_FILTER_NEAREST;
    bool force_explicit = false;
    uint32_t config_word = 0;
};

inline bool ycbcr_config_equal(const YcbcrConfig& a, const YcbcrConfig& b) {
    return a.format == b.format && a.model == b.model && a.range == b.range &&
           a.components.r == b.components.r &&
           a.components.g == b.components.g &&
           a.components.b == b.components.b &&
           a.components.a == b.components.a &&
           a.x_location == b.x_location &&
           a.y_location == b.y_location &&
           a.chroma_filter == b.chroma_filter &&
           a.force_explicit == b.force_explicit &&
           a.config_word == b.config_word;
}

// Bounded core Vulkan 1.1 multi-planar UNORM formats:
//   8-bit:  2-plane G8_B8R8 420/422/444 and 3-plane G8_B8_R8 420/422/444
//   10-bit: 2-plane G10X6_B10X6R10X6 420/422 and 3-plane G10X6_B10X6_R10X6
//           420/422/444
//   12-bit: 2-plane G12X4_B12X4R12X4 420/422 and 3-plane G12X4_B12X4_R12X4
//           420/422/444
//   16-bit: 2-plane G16_B16R16 420/422 and 3-plane G16_B16_R16 420/422/444
// The VK_EXT_ycbcr_2plane_444_formats 2-plane 4:4:4 tokens (8-bit core in
// Vulkan 1.3 plus the optional 10/12/16-bit formats) are supported with the
// extension advertised; pre-1.3 devices gate their use on the
// ycbcr2plane444Formats feature, while Vulkan 1.3 devices expose the formats
// as core optional formats.  Single-plane packed 4:2:2 formats are also
// supported with 2x1 texel-block layout and the same conversion contract.
inline bool is_ycbcr_planar_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
        case VK_FORMAT_G8_B8R8_2PLANE_422_UNORM:
        case VK_FORMAT_G8_B8R8_2PLANE_444_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G16_B16R16_2PLANE_420_UNORM:
        case VK_FORMAT_G16_B16R16_2PLANE_422_UNORM:
        case VK_FORMAT_G16_B16R16_2PLANE_444_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM:
            return true;
        default:
            return false;
    }
}
inline bool is_ycbcr_packed_422_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_G8B8G8R8_422_UNORM:
        case VK_FORMAT_B8G8R8G8_422_UNORM:
        case VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16:
        case VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16:
        case VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16:
        case VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16:
        case VK_FORMAT_G16B16G16R16_422_UNORM:
        case VK_FORMAT_B16G16R16G16_422_UNORM:
            return true;
        default:
            return false;
    }
}
inline bool is_ycbcr_conversion_format(VkFormat format) {
    return is_ycbcr_planar_format(format) ||
           is_ycbcr_packed_422_format(format);
}
inline bool is_ycbcr_3plane_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM:
            return true;
        default:
            return false;
    }
}
inline bool is_ycbcr_420_format(VkFormat format) {
    return format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM ||
           format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 ||
           format == VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16 ||
           format == VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16 ||
           format == VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16 ||
           format == VK_FORMAT_G16_B16R16_2PLANE_420_UNORM ||
           format == VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM;
}
inline bool is_ycbcr_422_format(VkFormat format) {
    return format == VK_FORMAT_G8_B8R8_2PLANE_422_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM ||
           format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16 ||
           format == VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16 ||
           format == VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16 ||
           format == VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16 ||
           format == VK_FORMAT_G16_B16R16_2PLANE_422_UNORM ||
           format == VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM ||
           is_ycbcr_packed_422_format(format);
}
inline bool is_highbit_ycbcr_2plane_444_format(VkFormat format) {
    return format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16 ||
           format == VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16 ||
           format == VK_FORMAT_G16_B16R16_2PLANE_444_UNORM;
}
inline bool is_ycbcr_2plane_444_format(VkFormat format) {
    return format == VK_FORMAT_G8_B8R8_2PLANE_444_UNORM ||
           is_highbit_ycbcr_2plane_444_format(format);
}
inline bool is_ycbcr_444_format(VkFormat format) {
    return is_ycbcr_2plane_444_format(format) ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM ||
           format == VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16 ||
           format == VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16 ||
           format == VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM;
}
inline bool ycbcr_x_subsampled(VkFormat format) {
    return is_ycbcr_420_format(format) || is_ycbcr_422_format(format);
}
inline bool ycbcr_y_subsampled(VkFormat format) {
    return format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM ||
           format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 ||
           format == VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16 ||
           format == VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16 ||
           format == VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16 ||
           format == VK_FORMAT_G16_B16R16_2PLANE_420_UNORM ||
           format == VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM;
}
inline uint32_t ycbcr_bits(VkFormat format) {
    switch (format) {
        case VK_FORMAT_G8B8G8R8_422_UNORM:
        case VK_FORMAT_B8G8R8G8_422_UNORM:
            return 8u;
        case VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16:
        case VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16:
            return 10u;
        case VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16:
        case VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16:
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16:
            return 12u;
        case VK_FORMAT_G16B16G16R16_422_UNORM:
        case VK_FORMAT_B16G16R16G16_422_UNORM:
        case VK_FORMAT_G16_B16R16_2PLANE_420_UNORM:
        case VK_FORMAT_G16_B16R16_2PLANE_422_UNORM:
        case VK_FORMAT_G16_B16R16_2PLANE_444_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM:
        case VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM:
            return 16u;
        default:
            return 8u;
    }
}
inline uint32_t ycbcr_bytes_per_sample(VkFormat format) {
    return ycbcr_bits(format) == 8u ? 1u : 2u;
}
inline bool is_highbit_ycbcr_format(VkFormat format) {
    return is_ycbcr_planar_format(format) && ycbcr_bits(format) != 8u;
}
// Companion single-plane formats introduced for high-bit plane views/copies.
inline bool is_highbit_ycbcr_companion_format(VkFormat format) {
    return format == VK_FORMAT_R10X6_UNORM_PACK16 ||
           format == VK_FORMAT_R10X6G10X6_UNORM_2PACK16 ||
           format == VK_FORMAT_R12X4_UNORM_PACK16 ||
           format == VK_FORMAT_R12X4G12X4_UNORM_2PACK16 ||
           format == VK_FORMAT_R16G16_UNORM;
}
inline uint32_t ycbcr_plane_count(VkFormat format) {
    if (is_ycbcr_packed_422_format(format)) return 1u;
    if (is_ycbcr_3plane_format(format)) return 3u;
    return is_ycbcr_planar_format(format) ? 2u : (format ? 1u : 0u);
}
inline uint32_t ycbcr_plane_width(VkFormat format, uint32_t plane,
                                  uint32_t width) {
    if (!is_ycbcr_planar_format(format) || plane == 0) return width;
    return ycbcr_x_subsampled(format) ? width / 2u : width;
}
inline uint32_t ycbcr_plane_height(VkFormat format, uint32_t plane,
                                   uint32_t height) {
    if (!is_ycbcr_planar_format(format) || plane == 0) return height;
    return ycbcr_y_subsampled(format) ? height / 2u : height;
}
inline uint32_t ycbcr_plane_bytes_per_pixel(VkFormat format, uint32_t plane) {
    const uint32_t bps = ycbcr_bytes_per_sample(format);
    if (plane == 0) return bps;
    return is_ycbcr_3plane_format(format) ? bps : 2u * bps;
}
inline uint32_t ycbcr_internal_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G8_B8R8_2PLANE_420;
        case VK_FORMAT_G8_B8R8_2PLANE_422_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G8_B8R8_2PLANE_422;
        case VK_FORMAT_G8_B8R8_2PLANE_444_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G8_B8R8_2PLANE_444;
        case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G8_B8_R8_3PLANE_420;
        case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G8_B8_R8_3PLANE_422;
        case VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G8_B8_R8_3PLANE_444;
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G10X6_B10X6R10X6_2PLANE_420;
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G10X6_B10X6R10X6_2PLANE_422;
        case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G10X6_B10X6R10X6_2PLANE_444;
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_420;
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_422;
        case VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G10X6_B10X6_R10X6_3PLANE_444;
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G12X4_B12X4R12X4_2PLANE_420;
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G12X4_B12X4R12X4_2PLANE_422;
        case VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G12X4_B12X4R12X4_2PLANE_444;
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_420;
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_422;
        case VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G12X4_B12X4_R12X4_3PLANE_444;
        case VK_FORMAT_G16_B16R16_2PLANE_420_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G16_B16R16_2PLANE_420;
        case VK_FORMAT_G16_B16R16_2PLANE_422_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G16_B16R16_2PLANE_422;
        case VK_FORMAT_G16_B16R16_2PLANE_444_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G16_B16R16_2PLANE_444;
        case VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G16_B16_R16_3PLANE_420;
        case VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G16_B16_R16_3PLANE_422;
        case VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G16_B16_R16_3PLANE_444;
        case VK_FORMAT_G8B8G8R8_422_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G8B8G8R8_422_UNORM;
        case VK_FORMAT_B8G8R8G8_422_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_B8G8R8G8_422_UNORM;
        case VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16;
        case VK_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_B10X6G10X6R10X6G10X6_422_UNORM_4PACK16;
        case VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16;
        case VK_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16:
            return aurora::ycbcr::TEXTURE_FORMAT_B12X4G12X4R12X4G12X4_422_UNORM_4PACK16;
        case VK_FORMAT_G16B16G16R16_422_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_G16B16G16R16_422_UNORM;
        case VK_FORMAT_B16G16R16G16_422_UNORM:
            return aurora::ycbcr::TEXTURE_FORMAT_B16G16R16G16_422_UNORM;
        default:
            return 0;
    }
}
inline uint32_t ycbcr_luma_row_pitch(VkFormat format, uint32_t width) {
    if (is_ycbcr_packed_422_format(format))
        return (width / 2u) * 4u * ycbcr_bytes_per_sample(format);
    return width * ycbcr_bytes_per_sample(format);
}
inline uint64_t ycbcr_plane1_offset(uint32_t width, uint32_t height) {
    return aurora::ycbcr::texture_ycbcr_plane1_offset(width, height, width);
}
inline uint64_t ycbcr_plane1_offset(uint32_t width, uint32_t height,
                                     uint32_t row_pitch) {
    return aurora::ycbcr::texture_ycbcr_plane1_offset(width, height,
                                                       row_pitch);
}
inline uint32_t ycbcr_plane_row_pitch(VkFormat format, uint32_t plane,
                                      uint32_t width) {
    const uint32_t bps = ycbcr_bytes_per_sample(format);
    if (is_ycbcr_packed_422_format(format))
        return plane == 0 ? ycbcr_luma_row_pitch(format, width) : 0u;
    if (plane == 0 || !is_ycbcr_planar_format(format))
        return width * bps;
    if (is_ycbcr_3plane_format(format))
        return ycbcr_plane_width(format, plane, width) * bps;
    // 2-plane interleaved Cb,Cr chroma: 2 samples per chroma texel.
    return ycbcr_plane_width(format, plane, width) * 2u * bps;
}
inline uint64_t ycbcr_plane_internal_offset(VkFormat format, uint32_t width,
                                            uint32_t height, uint32_t plane) {
    const uint32_t fmt = ycbcr_internal_format(format);
    if (fmt == 0) return 0ull;
    return aurora::ycbcr::texture_ycbcr_plane_offset(
        fmt, width, height, ycbcr_luma_row_pitch(format, width), plane);
}
inline uint64_t ycbcr_plane_bytes(VkFormat format, uint32_t width,
                                  uint32_t height, uint32_t plane) {
    const uint32_t bps = ycbcr_bytes_per_sample(format);
    if (is_ycbcr_packed_422_format(format)) {
        if (plane != 0) return 0ull;
        return static_cast<uint64_t>(ycbcr_luma_row_pitch(format, width)) *
               height;
    }
    if (plane == 0)
        return static_cast<uint64_t>(width) * height * bps;
    const uint32_t pw = ycbcr_plane_width(format, plane, width);
    const uint32_t ph = ycbcr_plane_height(format, plane, height);
    return static_cast<uint64_t>(pw) *
           ycbcr_plane_bytes_per_pixel(format, plane) * ph;
}
inline uint64_t ycbcr_total_bytes(VkFormat format, uint32_t width,
                                  uint32_t height) {
    if (is_ycbcr_packed_422_format(format))
        return ycbcr_plane_bytes(format, width, height, 0);
    const uint32_t last = is_ycbcr_3plane_format(format) ? 2u : 1u;
    return ycbcr_plane_internal_offset(format, width, height, last) +
           ycbcr_plane_bytes(format, width, height, last);
}
// Arrayed YCbCr images pad each layer to a 64-byte boundary so every layer
// starts aligned to the Texel/RefBackend base-alignment contract:
//   layer_base = image_base + layer * ycbcr_array_layer_bytes(...)
inline uint64_t ycbcr_array_layer_bytes(VkFormat format, uint32_t width,
                                        uint32_t height,
                                        uint32_t array_layers) {
    uint64_t bytes = ycbcr_total_bytes(format, width, height);
    if (array_layers > 1) bytes = (bytes + 63ull) & ~63ull;
    return bytes;
}
inline VkFormat ycbcr_plane_compatible_format(VkFormat format,
                                               uint32_t plane) {
    if (!is_ycbcr_planar_format(format)) return VK_FORMAT_UNDEFINED;
    if (plane > 2 || (plane == 2 && !is_ycbcr_3plane_format(format)))
        return VK_FORMAT_UNDEFINED;
    const uint32_t bits = ycbcr_bits(format);
    if (plane == 1 && !is_ycbcr_3plane_format(format)) {
        switch (bits) {
            case 8: return VK_FORMAT_R8G8_UNORM;
            case 10: return VK_FORMAT_R10X6G10X6_UNORM_2PACK16;
            case 12: return VK_FORMAT_R12X4G12X4_UNORM_2PACK16;
            case 16: return VK_FORMAT_R16G16_UNORM;
            default: return VK_FORMAT_UNDEFINED;
        }
    }
    switch (bits) {
        case 8: return VK_FORMAT_R8_UNORM;
        case 10: return VK_FORMAT_R10X6_UNORM_PACK16;
        case 12: return VK_FORMAT_R12X4_UNORM_PACK16;
        case 16: return VK_FORMAT_R16_UNORM;
        default: return VK_FORMAT_UNDEFINED;
    }
}

// A component mapping is identity-equivalent when each component either uses
// the identity swizzle or explicitly selects its own format component
// (R/G/B/A).  Vulkan CTS exercises both spellings interchangeably for Y'CbCr
// conversion objects and COLOR-aspect image views.
inline bool ycbcr_component_is_identity(VkComponentSwizzle s,
                                        VkComponentSwizzle own) {
    return s == VK_COMPONENT_SWIZZLE_IDENTITY || s == own;
}
inline bool ycbcr_component_mapping_identity(const VkComponentMapping& cm) {
    return ycbcr_component_is_identity(cm.r, VK_COMPONENT_SWIZZLE_R) &&
           ycbcr_component_is_identity(cm.g, VK_COMPONENT_SWIZZLE_G) &&
           ycbcr_component_is_identity(cm.b, VK_COMPONENT_SWIZZLE_B) &&
           ycbcr_component_is_identity(cm.a, VK_COMPONENT_SWIZZLE_A);
}

// Convert/validate VkSamplerYcbcrConversionCreateInfo against the Vulkan 1.1
// valid usage rules for the supported format/feature subset.  On failure fills
// error and returns false; on success populates config (including the
// descriptor configuration word).  Explicit chroma reconstruction is not
// advertised (the fixed host/RTL TMU contract implements implicit chroma
// reconstruction), so forceExplicitReconstruction is rejected loudly.
bool build_ycbcr_config(const VkSamplerYcbcrConversionCreateInfo* create_info,
                        YcbcrConfig* config, std::string* error);

}  // namespace ycbcr_icd
}  // namespace aurora
