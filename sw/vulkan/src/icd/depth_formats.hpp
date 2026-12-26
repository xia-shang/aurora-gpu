// Clean-room depth/stencil format metadata and bounded host helpers.
//
// This table is the single source of truth for the storage layout, aspect
// presence, copy element sizes and blit capability of the Vulkan 1.1
// mandatory depth/stencil formats.  It is shared by the ICD query paths,
// copy/clear/aspect validation and the host depth/stencil blit/copy pixel
// helpers so every query and command agrees on the same contract.
#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace aurora
{
namespace depthfmt
{

struct DepthFormatInfo
{
    VkFormat format = VK_FORMAT_UNDEFINED;
    bool has_depth = false;
    bool has_stencil = false;
    uint8_t depth_bits = 0;       // 16, 24 or 32
    uint8_t stencil_bits = 0;     // 8 for combined/stencil-only formats
    uint8_t storage_bytes = 0;    // bytes per texel in the linear image store
    uint8_t depth_offset = 0;     // byte offset of the depth component
    uint8_t stencil_offset = 0;   // byte offset of the stencil component
    uint8_t depth_copy_bytes = 0; // bytes per texel when copying depth aspect
    uint8_t stencil_copy_bytes = 0;  // bytes per texel for the stencil aspect
    bool depth_is_float = false;
    bool supports_msaa = false;   // 4x/8x image creation/attachment support
    bool supports_blit = false;   // Bounded host depth blit implementation
};

// Depth/stencil formats are stored in the bounded linear image layout:
//   D16_UNORM                2 bytes, u16 low-16 depth
//   D32_SFLOAT               4 bytes, IEEE-754 float depth
//   X8_D24_UNORM_PACK32      4 bytes, low-24 depth, top 8 bits padding
//   S8_UINT                  1 byte stencil
//   D24_UNORM_S8_UINT        4 bytes, low-24 depth, top 8 bits stencil
//   D32_SFLOAT_S8_UINT       8 bytes, float depth at +0, stencil at +4
inline const DepthFormatInfo* info(VkFormat format)
{
    static const DepthFormatInfo kFormats[] = {
        {VK_FORMAT_D16_UNORM, true, false, 16, 0, 2, 0, 0, 2, 0, false,
         false, true},
        {VK_FORMAT_D32_SFLOAT, true, false, 32, 0, 4, 0, 0, 4, 0, true,
         true, true},
        {VK_FORMAT_X8_D24_UNORM_PACK32, true, false, 24, 0, 4, 0, 0, 4, 0,
         false, false, false},
        {VK_FORMAT_S8_UINT, false, true, 0, 8, 1, 0, 0, 0, 1, false, false,
         false},
        {VK_FORMAT_D24_UNORM_S8_UINT, true, true, 24, 8, 4, 0, 3, 4, 1, false,
         true, false},
        {VK_FORMAT_D32_SFLOAT_S8_UINT, true, true, 32, 8, 8, 0, 4, 4, 1, true,
         true, false},
    };
    for (const DepthFormatInfo& entry : kFormats)
        if (entry.format == format) return &entry;
    return nullptr;
}

inline bool is_depth_stencil_format(VkFormat format)
{
    return info(format) != nullptr;
}

inline VkImageAspectFlags present_aspects(VkFormat format)
{
    const DepthFormatInfo* di = info(format);
    if (!di) return 0;
    VkImageAspectFlags aspects = 0;
    if (di->has_depth) aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (di->has_stencil) aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
    return aspects;
}

inline bool aspect_valid_for_format(VkFormat format, VkImageAspectFlags aspect)
{
    const DepthFormatInfo* di = info(format);
    if (!di || aspect == 0) return false;
    const VkImageAspectFlags allowed = present_aspects(format);
    return (aspect & ~allowed) == 0;
}

// True when the aspect selection is a legal single aspect for a
// buffer<->image depth/stencil copy.
inline bool single_aspect_valid(VkFormat format, VkImageAspectFlags aspect)
{
    const DepthFormatInfo* di = info(format);
    if (!di || aspect == 0 || (aspect & (aspect - 1)) != 0) return false;
    return aspect_valid_for_format(format, aspect);
}

// Copy the requested aspect(s) of one depth/stencil texel from src to dst.
// The non-selected component of a combined destination texel is preserved.
inline void copy_texel_aspects(const DepthFormatInfo& di,
                               VkImageAspectFlags aspects,
                               const uint8_t* src, uint8_t* dst)
{
    if (aspects == 0 || (aspects & ~present_aspects(di.format)) != 0)
        return;
    if (aspects == present_aspects(di.format))
    {
        std::memcpy(dst, src, di.storage_bytes);
        return;
    }
    if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
    {
        if (di.format == VK_FORMAT_D24_UNORM_S8_UINT)
        {
            // Low 24 bits are depth; byte 3 is the preserved stencil byte.
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        }
        else if (di.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
        {
            // Depth is the leading float; bytes 4..7 (stencil/padding) stay.
            std::memcpy(dst, src, 4);
        }
        else
        {
            std::memcpy(dst, src, di.storage_bytes);
        }
        return;
    }
    if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
    {
        if (di.format == VK_FORMAT_D24_UNORM_S8_UINT)
            dst[di.stencil_offset] = src[di.stencil_offset];
        else if (di.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
            dst[di.stencil_offset] = src[di.stencil_offset];
        else if (di.format == VK_FORMAT_S8_UINT)
            dst[0] = src[0];
    }
}

// Extract the selected single aspect of an image texel into the tightly
// packed buffer representation used by vkCmdCopyImageToBuffer.
inline void extract_aspect_texel(const DepthFormatInfo& di,
                                 VkImageAspectFlags aspect,
                                 const uint8_t* src, uint8_t* dst)
{
    if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
    {
        if (di.format == VK_FORMAT_D24_UNORM_S8_UINT)
        {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = 0;
        }
        else if (di.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
        {
            std::memcpy(dst, src, 4);
        }
        else
        {
            std::memcpy(dst, src, di.depth_copy_bytes);
        }
        return;
    }
    if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
    {
        if (di.format == VK_FORMAT_D24_UNORM_S8_UINT ||
            di.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
            *dst = src[di.stencil_offset];
        else if (di.format == VK_FORMAT_S8_UINT)
            *dst = src[0];
    }
}

// Insert the selected single aspect from the tightly packed buffer
// representation into an image texel, preserving any other component.
inline void insert_aspect_texel(const DepthFormatInfo& di,
                                VkImageAspectFlags aspect,
                                const uint8_t* src, uint8_t* dst)
{
    if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
    {
        if (di.format == VK_FORMAT_D24_UNORM_S8_UINT)
        {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        }
        else if (di.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
        {
            std::memcpy(dst, src, 4);
        }
        else
        {
            std::memcpy(dst, src, di.depth_copy_bytes);
        }
        return;
    }
    if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
    {
        if (di.format == VK_FORMAT_D24_UNORM_S8_UINT ||
            di.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
            dst[di.stencil_offset] = *src;
        else if (di.format == VK_FORMAT_S8_UINT)
            dst[0] = *src;
    }
}

struct DepthBlitGeometry
{
    int64_t src_off[3] = {0, 0, 0};
    int64_t src_span[3] = {0, 0, 0};
    int64_t dst_off[3] = {0, 0, 0};
    int64_t dst_span[3] = {0, 0, 0};
    VkImageAspectFlags aspects = 0;
    bool volume = false;  // 3D src/dst images
};

inline int64_t floor_div(int64_t a, int64_t b)
{
    int64_t q = a / b;
    const int64_t rem = a % b;
    if (rem != 0 && ((rem < 0) != (b < 0))) --q;
    return q;
}

// Bounded nearest depth/stencil blit for one layer.  src/dst point at the
// layer's mip base; pitches/slices are the image's packed mip geometry.
inline void blit_depth_layer(const DepthFormatInfo& di,
                             const uint8_t* src, uint8_t* dst,
                             uint64_t src_pitch, uint64_t dst_pitch,
                             uint64_t src_slice, uint64_t dst_slice,
                             uint32_t src_w, uint32_t src_h, uint32_t src_d,
                             uint32_t dst_w, uint32_t dst_h, uint32_t dst_d,
                             const DepthBlitGeometry& g)
{
    const int64_t dims = g.volume ? 3 : 2;
    int64_t s_min[3] = {0, 0, 0}, s_max[3] = {0, 0, 0};
    int64_t d_min[3] = {0, 0, 0}, d_max[3] = {0, 0, 0};
    for (int a = 0; a < 3; ++a)
    {
        const int64_t s0 = g.src_off[a];
        const int64_t s1 = g.src_off[a] + g.src_span[a];
        const int64_t d0 = g.dst_off[a];
        const int64_t d1 = g.dst_off[a] + g.dst_span[a];
        s_min[a] = std::min(s0, s1);
        s_max[a] = std::max(s0, s1);
        d_min[a] = std::min(d0, d1);
        d_max[a] = std::max(d0, d1);
    }
    // Clamp helper keeps malformed (already validated) geometry in-bounds.
    auto clamp_src = [](int64_t v, int64_t lo, int64_t hi) -> int64_t {
        if (hi <= lo) return lo;
        return std::max(lo, std::min(v, hi - 1));
    };
    auto map = [&](int a, int64_t dst_coord) -> int64_t {
        if (a >= dims) return 0;
        const int64_t s0 = g.src_off[a];
        const int64_t s1 = g.src_off[a] + g.src_span[a];
        const int64_t d0 = g.dst_off[a];
        const int64_t d1 = g.dst_off[a] + g.dst_span[a];
        const int64_t s_span = s1 - s0;
        const int64_t d_span = d1 - d0;
        const int64_t rel = 2 * dst_coord + 1 - 2 * d0;
        const int64_t idx = s0 + floor_div(rel * s_span, 2 * d_span);
        const int64_t extent = a == 0 ? src_w : (a == 1 ? src_h : src_d);
        return clamp_src(idx, std::max<int64_t>(0, s_min[a]),
                         std::min<int64_t>(extent, s_max[a]));
    };
    const int64_t z_begin = g.volume ? d_min[2] : 0;
    const int64_t z_end = g.volume ? d_max[2] : 1;
    const int64_t y_begin = std::max<int64_t>(0, d_min[1]);
    const int64_t y_end = std::min<int64_t>(dst_h, d_max[1]);
    const int64_t x_begin = std::max<int64_t>(0, d_min[0]);
    const int64_t x_end = std::min<int64_t>(dst_w, d_max[0]);
    for (int64_t z = z_begin; z < z_end; ++z)
    {
        const int64_t sz = map(2, z);
        for (int64_t y = y_begin; y < y_end; ++y)
        {
            const int64_t sy = map(1, y);
            const uint8_t* srow =
                src + static_cast<uint64_t>(sz) * src_slice +
                static_cast<uint64_t>(sy) * src_pitch;
            uint8_t* drow = dst + static_cast<uint64_t>(g.volume ? z : 0) *
                                      dst_slice +
                            static_cast<uint64_t>(y) * dst_pitch;
            for (int64_t x = x_begin; x < x_end; ++x)
            {
                const int64_t sx = map(0, x);
                copy_texel_aspects(di, g.aspects,
                                   srow + static_cast<uint64_t>(sx) * di.storage_bytes,
                                   drow + static_cast<uint64_t>(x) * di.storage_bytes);
            }
        }
    }
    (void)dst_d;
}

}  // namespace depthfmt
}  // namespace aurora
