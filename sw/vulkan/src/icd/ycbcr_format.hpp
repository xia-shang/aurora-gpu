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
//   2-plane: G8_B8R8_2PLANE_420_UNORM, G8_B8R8_2PLANE_422_UNORM,
//            G8_B8R8_2PLANE_444_UNORM
//   3-plane: G8_B8_R8_3PLANE_420_UNORM, G8_B8_R8_3PLANE_422_UNORM,
//            G8_B8_R8_3PLANE_444_UNORM
// 10/12/16-bit and single-plane 422 packed formats are not advertised; their
// format properties stay zero so CTS skips them truthfully and direct use
// fails loudly.
inline bool is_ycbcr_planar_format(VkFormat format) {
    return format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
           format == VK_FORMAT_G8_B8R8_2PLANE_422_UNORM ||
           format == VK_FORMAT_G8_B8R8_2PLANE_444_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM;
}
inline bool is_ycbcr_3plane_format(VkFormat format) {
    return format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM;
}
inline bool is_ycbcr_420_format(VkFormat format) {
    return format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
}
inline bool is_ycbcr_422_format(VkFormat format) {
    return format == VK_FORMAT_G8_B8R8_2PLANE_422_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM;
}
inline bool is_ycbcr_444_format(VkFormat format) {
    return format == VK_FORMAT_G8_B8R8_2PLANE_444_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM;
}
inline bool ycbcr_x_subsampled(VkFormat format) {
    return format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
           format == VK_FORMAT_G8_B8R8_2PLANE_422_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM;
}
inline bool ycbcr_y_subsampled(VkFormat format) {
    return format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
           format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
}
inline uint32_t ycbcr_plane_count(VkFormat format) {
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
    if (plane == 0) return 1u;
    return is_ycbcr_3plane_format(format) ? 1u : 2u;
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
        default:
            return 0;
    }
}
inline uint64_t ycbcr_plane1_offset(uint32_t width, uint32_t height) {
    return aurora::ycbcr::texture_ycbcr_plane1_offset(width, height, width);
}
inline uint32_t ycbcr_plane_row_pitch(VkFormat format, uint32_t plane,
                                      uint32_t width) {
    if (plane == 0 || !is_ycbcr_planar_format(format)) return width;
    if (is_ycbcr_3plane_format(format))
        return ycbcr_plane_width(format, plane, width);
    // 2-plane interleaved Cb,Cr chroma: width bytes for x-subsampled formats,
    // 2*width bytes for 4:4:4.
    return ycbcr_x_subsampled(format) ? width : width * 2u;
}
inline uint64_t ycbcr_plane_internal_offset(VkFormat format, uint32_t width,
                                            uint32_t height, uint32_t plane) {
    const uint32_t fmt = ycbcr_internal_format(format);
    if (fmt == 0) return 0ull;
    return aurora::ycbcr::texture_ycbcr_plane_offset(fmt, width, height, width,
                                                     plane);
}
inline uint64_t ycbcr_plane_bytes(VkFormat format, uint32_t width,
                                  uint32_t height, uint32_t plane) {
    if (plane == 0) return static_cast<uint64_t>(width) * height;
    const uint32_t pw = ycbcr_plane_width(format, plane, width);
    const uint32_t ph = ycbcr_plane_height(format, plane, height);
    return static_cast<uint64_t>(pw) *
           ycbcr_plane_bytes_per_pixel(format, plane) * ph;
}
inline uint64_t ycbcr_total_bytes(VkFormat format, uint32_t width,
                                  uint32_t height) {
    const uint32_t last = is_ycbcr_3plane_format(format) ? 2u : 1u;
    return ycbcr_plane_internal_offset(format, width, height, last) +
           ycbcr_plane_bytes(format, width, height, last);
}
inline VkFormat ycbcr_plane_compatible_format(VkFormat format,
                                               uint32_t plane) {
    if (!is_ycbcr_planar_format(format)) return VK_FORMAT_UNDEFINED;
    if (plane == 1 && !is_ycbcr_3plane_format(format))
        return VK_FORMAT_R8G8_UNORM;
    return (plane <= 2) ? VK_FORMAT_R8_UNORM : VK_FORMAT_UNDEFINED;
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
