// Multiview/draw-view dispatch and RTL clear helpers.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

#include "../backend/astc_decode.h"

namespace aurora_icd {


YcbcrCopySide ycbcr_copy_side(const VkImage_T* img,
                              const VkImageSubresourceLayers& sub) {
    YcbcrCopySide s;
    if (!img || !is_obj(&img->h, ObjType::Image)) return s;
    const uint32_t layers = image_array_layers(img);
    if (img->info.imageType != VK_IMAGE_TYPE_2D || img->info.mipLevels != 1 ||
        sub.mipLevel != 0 || sub.layerCount == 0 ||
        sub.baseArrayLayer >= layers ||
        sub.layerCount > layers - sub.baseArrayLayer)
        return s;
    s.base_layer = sub.baseArrayLayer;
    s.layer_count = sub.layerCount;
    s.layer_stride = image_layer_size(img);
    if (is_ycbcr_planar_format(img->info.format)) {
        const bool aspect_ok =
            sub.aspectMask == VK_IMAGE_ASPECT_PLANE_0_BIT ||
            sub.aspectMask == VK_IMAGE_ASPECT_PLANE_1_BIT ||
            (is_ycbcr_3plane_format(img->info.format) &&
             sub.aspectMask == VK_IMAGE_ASPECT_PLANE_2_BIT);
        if (!aspect_ok) return s;
        s.planar = true;
        s.plane = sub.aspectMask == VK_IMAGE_ASPECT_PLANE_1_BIT
                      ? 1u
                      : (sub.aspectMask == VK_IMAGE_ASPECT_PLANE_2_BIT ? 2u
                                                                        : 0u);
        s.bpp = ycbcr_plane_bytes_per_pixel(img->info.format, s.plane);
        s.width = ycbcr_plane_width(img->info.format, s.plane,
                                    img->info.extent.width);
        s.height = ycbcr_plane_height(img->info.format, s.plane,
                                      img->info.extent.height);
        s.base = ycbcr_plane_internal_offset(img->info.format,
                                             img->info.extent.width,
                                             img->info.extent.height,
                                             s.plane);
        s.pitch = ycbcr_plane_row_pitch(img->info.format, s.plane,
                                        img->info.extent.width);
        s.element_stride = s.bpp;
        s.ok = true;
        return s;
    }
    if (sub.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT) return s;
    if (is_depth_image_format(img->info.format) ||
        is_compressed_image_format(img->info.format))
        return s;
    // Any supported single-plane format in the same 1-byte/2-byte/4-byte
    // plane compatibility class as a Y'CbCr plane is a valid raw-block copy
    // endpoint (R8*, R8G8*/R16*/R10X6*/R12X4*, R16G16_UNORM).
    const uint32_t bpp = format_bytes_per_pixel(img->info.format);
    if (bpp == 1) {
        s.bpp = 1;
        s.plane = 0;
    } else if (bpp == 2) {
        s.bpp = 2;
        s.plane = 1;
    } else if (bpp == 4) {
        s.bpp = 4;
        s.plane = 1;
    } else {
        return s;
    }
    s.planar = false;
    s.element_stride = s.bpp;
    s.width = img->info.extent.width;
    s.height = img->info.extent.height;
    s.base = 0;
    s.pitch = img->row_pitch;
    s.ok = true;
    return s;
}

VkResult execute_copy_image_region2(VkDevice_T* device, VkImage_T* src,
                                    VkImage_T* dst, const ImageCopyRegion& r,
                                    std::string* error) {
    std::string err;
    uint8_t* sp = image_pixels(device, src, &err);
    if (!sp) {
        *error = "image copy source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dp = image_pixels(device, dst, &err);
    if (!dp) {
        *error = "image copy destination: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const VkFormat fmt = src->info.format;
    const bool compressed = is_compressed_image_format(fmt);
    if (is_ycbcr_planar_format(src->info.format) ||
        is_ycbcr_planar_format(dst->info.format)) {
        const YcbcrCopySide ss = ycbcr_copy_side(src, r.src_subresource);
        const YcbcrCopySide ds = ycbcr_copy_side(dst, r.dst_subresource);
        if (!ss.ok || !ds.ok || ss.bpp != ds.bpp ||
            ss.layer_count != ds.layer_count) {
            *error = "image copy: invalid multi-planar copy side";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint64_t row_bytes = static_cast<uint64_t>(r.extent.width) *
                                   ss.bpp;
        for (uint32_t layer = 0; layer < ss.layer_count; ++layer) {
            const uint64_t src_layer = ss.base +
                static_cast<uint64_t>(ss.base_layer + layer) *
                    ss.layer_stride;
            const uint64_t dst_layer = ds.base +
                static_cast<uint64_t>(ds.base_layer + layer) *
                    ds.layer_stride;
            for (uint32_t y = 0; y < r.extent.height; ++y) {
                const uint64_t so = src_layer +
                    static_cast<uint64_t>(r.src_offset.y + y) * ss.pitch +
                    static_cast<uint64_t>(r.src_offset.x) * ss.element_stride;
                const uint64_t doff = dst_layer +
                    static_cast<uint64_t>(r.dst_offset.y + y) * ds.pitch +
                    static_cast<uint64_t>(r.dst_offset.x) * ds.element_stride;
                if (ss.element_stride != ss.bpp ||
                    ds.element_stride != ds.bpp) {
                    for (uint32_t x = 0; x < r.extent.width; ++x)
                        std::memmove(dp + doff + x * ds.element_stride,
                                     sp + so + x * ss.element_stride,
                                     ss.bpp);
                } else {
                    std::memmove(dp + doff, sp + so,
                                 static_cast<size_t>(row_bytes));
                }
            }
        }
        return VK_SUCCESS;
    }
    const uint32_t samples = image_sample_count(src);
    const uint32_t bpp = format_bytes_per_pixel(fmt) * samples;
    const uint32_t src_mip = r.src_subresource.mipLevel;
    const uint32_t dst_mip = r.dst_subresource.mipLevel;
    const uint32_t layers = r.src_subresource.layerCount;
    const bool src_3d = src->info.imageType == VK_IMAGE_TYPE_3D;
    const bool dst_3d = dst->info.imageType == VK_IMAGE_TYPE_3D;
    const bool copy_3d_to_2d = src_3d && !dst_3d;
    const bool copy_2d_to_3d = !src_3d && dst_3d;
    const uint32_t depth = r.extent.depth;
    // Invoke fn(src_layer, src_z, dst_layer, dst_z) for each copied slice.
    // Same-type copies pair layers and z offsets; 3D -> 2D maps each source z
    // slice to a destination array layer; 2D -> 3D maps each source array
    // layer to a destination z slice (Vulkan 1.1 / maintenance1).
    auto for_each_slice = [&](auto&& fn) {
        if (copy_3d_to_2d) {
            for (uint32_t z = 0; z < depth; ++z)
                fn(r.src_subresource.baseArrayLayer,
                   r.src_offset.z + z,
                   r.dst_subresource.baseArrayLayer + z, 0u);
        } else if (copy_2d_to_3d) {
            for (uint32_t l = 0; l < layers; ++l)
                fn(r.src_subresource.baseArrayLayer + l, 0u,
                   r.dst_subresource.baseArrayLayer,
                   r.dst_offset.z + l);
        } else {
            for (uint32_t layer = 0; layer < layers; ++layer)
                for (uint32_t z = 0; z < depth; ++z)
                    fn(r.src_subresource.baseArrayLayer + layer,
                       r.src_offset.z + z,
                       r.dst_subresource.baseArrayLayer + layer,
                       r.dst_offset.z + z);
        }
    };
    if (is_depth_image_format(fmt)) {
        const auto* di = aurora::depthfmt::info(fmt);
        VkImageAspectFlags aspects = r.src_subresource.aspectMask;
        if (fmt == VK_FORMAT_D16_UNORM &&
            aspects == VK_IMAGE_ASPECT_COLOR_BIT)
            aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
        if (!di || !aurora::depthfmt::aspect_valid_for_format(fmt, aspects)) {
            *error = "image copy: invalid depth/stencil aspect mask";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint64_t src_pitch = image_mip_pitch(src, src_mip);
        const uint64_t dst_pitch = image_mip_pitch(dst, dst_mip);
        const uint64_t src_slice = image_mip_slice_size(src, src_mip);
        const uint64_t dst_slice = image_mip_slice_size(dst, dst_mip);
        const uint32_t width = r.extent.width;
        const uint32_t height = r.extent.height;
        for_each_slice([&](uint32_t sl, uint32_t sz, uint32_t dl,
                           uint32_t dz) {
            const uint64_t src_base = image_subresource_offset(src, sl, src_mip);
            const uint64_t dst_base = image_subresource_offset(dst, dl, dst_mip);
            for (uint32_t y = 0; y < height; ++y) {
                const uint8_t* srow =
                    sp + src_base +
                    static_cast<uint64_t>(sz) * src_slice +
                    static_cast<uint64_t>(r.src_offset.y + y) * src_pitch;
                uint8_t* drow =
                    dp + dst_base +
                    static_cast<uint64_t>(dz) * dst_slice +
                    static_cast<uint64_t>(r.dst_offset.y + y) * dst_pitch;
                for (uint32_t x = 0; x < width; ++x) {
                    aurora::depthfmt::copy_texel_aspects(
                        *di, aspects,
                        srow + static_cast<uint64_t>(r.src_offset.x + x) *
                                   di->storage_bytes,
                        drow + static_cast<uint64_t>(r.dst_offset.x + x) *
                                   di->storage_bytes);
                }
            }
        });
        return VK_SUCCESS;
    }
    if (compressed || is_compressed_image_format(dst->info.format)) {
        uint32_t sbw = 1, sbh = 1, sbz = 1;
        uint32_t dbw = 1, dbh = 1, dbz = 1;
        format_texel_block_extent(src->info.format, &sbw, &sbh, &sbz);
        format_texel_block_extent(dst->info.format, &dbw, &dbh, &dbz);
        int64_t adj_dx = r.dst_offset.x;
        int64_t adj_dy = r.dst_offset.y;
        int64_t adj_dz = r.dst_offset.z;
        int64_t adj_ew = 0, adj_eh = 0, adj_ed = 0;
        if (!aurora::vk11::maint::copy_adjust_dst_extent(
                r.extent.width, sbw, dbw, &adj_ew) ||
            !aurora::vk11::maint::copy_adjust_dst_extent(
                r.extent.height, sbh, dbh, &adj_eh) ||
            !aurora::vk11::maint::copy_adjust_dst_extent(
                r.extent.depth, sbz, dbz, &adj_ed)) {
            *error = "image copy: destination extent is not size-compatible "
                     "with the format block extents";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        (void)adj_dz;
        const uint32_t elem_bytes = format_texel_block_bytes(fmt);
        if (elem_bytes == 0 ||
            elem_bytes != format_texel_block_bytes(dst->info.format)) {
            *error = "image copy: compressed/uncompressed copy requires equal "
                     "texel block byte sizes";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint64_t src_pitch = image_mip_pitch(src, src_mip);
        const uint64_t dst_pitch = image_mip_pitch(dst, dst_mip);
        const uint64_t src_slice = image_mip_slice_size(src, src_mip);
        const uint64_t dst_slice = image_mip_slice_size(dst, dst_mip);
        if (r.src_offset.x % static_cast<int>(sbw) != 0 ||
            r.src_offset.y % static_cast<int>(sbh) != 0 ||
            adj_dx < 0 || adj_dy < 0 || adj_dz < 0 ||
            adj_dx % static_cast<int>(dbw) != 0 ||
            adj_dy % static_cast<int>(dbh) != 0 ||
            adj_ew <= 0 || adj_eh <= 0 || adj_ed <= 0) {
            *error = "image copy: block copy offset/extent is not block-aligned";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint32_t elems_x =
            (r.extent.width + sbw - 1) / sbw;
        const uint32_t elems_y =
            (r.extent.height + sbh - 1) / sbh;
        const uint64_t row_bytes =
            static_cast<uint64_t>(elems_x) * elem_bytes;
        const uint32_t sx = r.src_offset.x / static_cast<int>(sbw);
        const uint32_t sy = r.src_offset.y / static_cast<int>(sbh);
        const uint32_t dx = static_cast<uint32_t>(adj_dx) / dbw;
        const uint32_t dy = static_cast<uint32_t>(adj_dy) / dbh;
        const uint32_t dst_ext_z = static_cast<uint32_t>(adj_ed);
        // Both compressed sides use the source block extent; compressed to
        // uncompressed (and vice versa) maps each compressed block to exactly
        // one uncompressed texel, so the source block count drives both loops.
        const uint32_t depth_slices = r.extent.depth;
        (void)dst_ext_z;
        auto copy_slice = [&](uint32_t sl, uint32_t sz, uint32_t dl,
                              uint32_t dz) {
            const uint64_t src_slice_base =
                image_subresource_offset(src, sl, src_mip) +
                static_cast<uint64_t>(sz) * src_slice;
            const uint64_t dst_slice_base =
                image_subresource_offset(dst, dl, dst_mip) +
                static_cast<uint64_t>(dz) * dst_slice;
            for (uint32_t by = 0; by < elems_y; ++by) {
                const uint64_t src_off =
                    src_slice_base +
                    static_cast<uint64_t>(sy + by) * src_pitch +
                    static_cast<uint64_t>(sx) * elem_bytes;
                const uint64_t dst_off =
                    dst_slice_base +
                    static_cast<uint64_t>(dy + by) * dst_pitch +
                    static_cast<uint64_t>(dx) * elem_bytes;
                std::memmove(dp + dst_off, sp + src_off,
                             static_cast<size_t>(row_bytes));
            }
        };
        if (copy_3d_to_2d) {
            for (uint32_t z = 0; z < depth_slices; ++z)
                copy_slice(r.src_subresource.baseArrayLayer,
                           r.src_offset.z + z,
                           r.dst_subresource.baseArrayLayer + z, 0u);
        } else if (copy_2d_to_3d) {
            for (uint32_t l = 0; l < layers; ++l)
                copy_slice(r.src_subresource.baseArrayLayer + l, 0u,
                           r.dst_subresource.baseArrayLayer,
                           r.dst_offset.z + l);
        } else {
            for (uint32_t layer = 0; layer < layers; ++layer)
                for (uint32_t z = 0; z < depth_slices; ++z)
                    copy_slice(r.src_subresource.baseArrayLayer + layer,
                               r.src_offset.z + z,
                               r.dst_subresource.baseArrayLayer + layer,
                               r.dst_offset.z + z);
        }
        return VK_SUCCESS;
    }
    const uint32_t src_pitch = image_mip_pitch(src, src_mip);
    const uint64_t dst_pitch = image_mip_pitch(dst, dst_mip);
    const uint64_t src_slice = image_mip_slice_size(src, src_mip);
    const uint64_t dst_slice = image_mip_slice_size(dst, dst_mip);
    const uint32_t width = r.extent.width;
    const uint32_t height = r.extent.height;
    const uint64_t row_bytes = static_cast<uint64_t>(width) * bpp;
    // vkCmdCopyImage copies raw texel-block bytes.  The ICD stores BGRA8 in
    // canonical internal byte order, so a copy between a BGRA8 and a non-BGRA8
    // image must swap the two outer color bytes per texel to preserve Vulkan's
    // raw memory reinterpretation.
    const bool swap_bgra_alias =
        samples == 1 && bpp == 4 &&
        is_bgra8_image_format(src->info.format) !=
            is_bgra8_image_format(dst->info.format);
    for_each_slice([&](uint32_t sl, uint32_t sz, uint32_t dl, uint32_t dz) {
        const uint64_t src_slice_base =
            image_subresource_offset(src, sl, src_mip) +
            static_cast<uint64_t>(sz) * src_slice;
        const uint64_t dst_slice_base =
            image_subresource_offset(dst, dl, dst_mip) +
            static_cast<uint64_t>(dz) * dst_slice;
        for (uint32_t y = 0; y < height; ++y) {
            const uint64_t src_off =
                src_slice_base +
                static_cast<uint64_t>(r.src_offset.y + y) * src_pitch +
                static_cast<uint64_t>(r.src_offset.x) * bpp;
            const uint64_t dst_off =
                dst_slice_base +
                static_cast<uint64_t>(r.dst_offset.y + y) * dst_pitch +
                static_cast<uint64_t>(r.dst_offset.x) * bpp;
            std::memmove(dp + dst_off, sp + src_off,
                         static_cast<size_t>(row_bytes));
            if (swap_bgra_alias)
                aurora_icd_alias::swap_rb_row(dp + dst_off, width);
        }
    });
    return VK_SUCCESS;
}

// Map the bounded BC1_RGBA/BC2/BC3/BC4/BC5 and ASTC LDR Vulkan formats to
// their shared TEX decoder format IDs (backend/astc_decode.h, bc_decode.h).
static bool compressed_blit_decode_format(VkFormat f, uint32_t* texfmt,
                                          bool* srgb) {
    *srgb = false;
    switch (f) {
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: *texfmt = 4; return true;
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: *texfmt = 5; *srgb = true; return true;
        case VK_FORMAT_BC2_UNORM_BLOCK: *texfmt = 6; return true;
        case VK_FORMAT_BC2_SRGB_BLOCK: *texfmt = 7; *srgb = true; return true;
        case VK_FORMAT_BC3_UNORM_BLOCK: *texfmt = 8; return true;
        case VK_FORMAT_BC3_SRGB_BLOCK: *texfmt = 9; *srgb = true; return true;
        case VK_FORMAT_BC4_UNORM_BLOCK: *texfmt = 10; return true;
        case VK_FORMAT_BC5_UNORM_BLOCK: *texfmt = 11; return true;
        default: break;
    }
    if (f >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK &&
        f <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK) {
        static const uint32_t kAstcIds[28] = {
            16, 17, 22, 23, 24, 25, 26, 27, 18, 19, 28, 29, 30, 31,
            20, 21, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43};
        const uint32_t idx =
            static_cast<uint32_t>(f) -
            static_cast<uint32_t>(VK_FORMAT_ASTC_4x4_UNORM_BLOCK);
        *texfmt = kAstcIds[idx];
        *srgb = (idx & 1u) != 0;  // SRGB token follows each UNORM token.
        return true;
    }
    return false;
}

VkResult execute_blit_image_region(VkDevice_T* device, VkImage_T* src,
                                   VkImage_T* dst, const ImageBlitRegion& r,
                                   VkFilter filter, std::string* error) {
    std::string err;
    const uint8_t* sp = image_pixels(device, src, &err);
    if (!sp) {
        *error = "blit source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dp = image_pixels(device, dst, &err);
    if (!dp) {
        *error = "blit destination: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    VkFormat sfmt = src->info.format;
    const VkFormat dfmt = dst->info.format;
    uint32_t src_bpp = format_bytes_per_pixel(sfmt);
    const uint32_t dst_bpp = format_bytes_per_pixel(dfmt);
    const uint32_t src_mip = r.src_subresource.mipLevel;
    const uint32_t dst_mip = r.dst_subresource.mipLevel;
    uint64_t src_pitch = image_mip_pitch(src, src_mip);
    const uint64_t dst_pitch = image_mip_pitch(dst, dst_mip);
    const bool is_3d = src->info.imageType == VK_IMAGE_TYPE_3D &&
                       dst->info.imageType == VK_IMAGE_TYPE_3D;
    const uint64_t src_slice =
        is_3d ? image_mip_slice_size(src, src_mip) : 0ull;
    const uint64_t dst_slice =
        is_3d ? image_mip_slice_size(dst, dst_mip) : 0ull;
    int64_t s0x = r.src_offsets[0].x;
    int64_t s0y = r.src_offsets[0].y;
    int64_t s1x = r.src_offsets[1].x;
    int64_t s1y = r.src_offsets[1].y;
    const int64_t d0x = r.dst_offsets[0].x;
    const int64_t d0y = r.dst_offsets[0].y;
    const int64_t d1x = r.dst_offsets[1].x;
    const int64_t d1y = r.dst_offsets[1].y;
    const int64_t s0z = is_3d ? r.src_offsets[0].z : 0;
    const int64_t s1z = is_3d ? r.src_offsets[1].z : 1;
    const int64_t d0z = is_3d ? r.dst_offsets[0].z : 0;
    const int64_t d1z = is_3d ? r.dst_offsets[1].z : 1;
    int64_t s_min_x = std::min(s0x, s1x);
    int64_t s_min_y = std::min(s0y, s1y);
    const int64_t s_min_z = std::min(s0z, s1z);
    int64_t s_max_x = std::max(s0x, s1x);
    int64_t s_max_y = std::max(s0y, s1y);
    const int64_t s_max_z = std::max(s0z, s1z);
    const int64_t d_min_x = std::min(d0x, d1x);
    const int64_t d_min_y = std::min(d0y, d1y);
    const int64_t d_min_z = std::min(d0z, d1z);
    const int64_t d_max_x = std::max(d0x, d1x);
    const int64_t d_max_y = std::max(d0y, d1y);
    const int64_t d_max_z = std::max(d0z, d1z);
    const int64_t d_span_x = d1x - d0x;
    const int64_t d_span_y = d1y - d0y;
    const int64_t d_span_z = d1z - d0z;
    const int64_t s_span_x = s1x - s0x;
    const int64_t s_span_y = s1y - s0y;
    const uint32_t blit_layers = r.src_subresource.layerCount;
    std::vector<uint8_t> decoded_src;
    uint64_t decoded_layer_size = 0;
    if (is_compressed_image_format(sfmt)) {
        if (is_ycbcr_packed_422_format(sfmt) ||
            is_ycbcr_packed_422_format(dfmt)) {
            *error = "packed 422 YCbCr blits are not supported";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (is_3d) {
            *error = "compressed 3D blits are not supported by the bounded "
                     "transfer path";
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (is_compressed_image_format(dfmt) ||
            is_astc_hdr_image_format(sfmt)) {
            *error = "compressed blit supports ASTC LDR/BC1_RGBA/BC2/BC3/"
                     "BC4/BC5 sources decoding to an uncompressed destination";
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        uint32_t texfmt = 0;
        bool src_srgb = false;
        if (!compressed_blit_decode_format(sfmt, &texfmt, &src_srgb)) {
            *error = "compressed blit source format is outside the bounded "
                     "BC1_RGBA/BC2/BC3/BC4/BC5 and ASTC LDR decode set";
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        uint32_t bw = 4, bh = 4;
        compressed_block_dims(sfmt, &bw, &bh);
        const uint32_t block_bytes = compressed_block_bytes(sfmt);
        const int64_t box_x = s_min_x;
        const int64_t box_y = s_min_y;
        const int64_t box_w = s_max_x - s_min_x;
        const int64_t box_h = s_max_y - s_min_y;
        if (box_w <= 0 || box_h <= 0 || block_bytes == 0 ||
            bw == 0 || bh == 0) {
            *error = "compressed blit has an invalid source region or block "
                     "geometry";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        decoded_layer_size = static_cast<uint64_t>(box_w) * box_h * 4u;
        decoded_src.resize(static_cast<size_t>(decoded_layer_size) * blit_layers);
        const bool src_astc = is_astc_image_format(sfmt);
        for (uint32_t layer = 0; layer < blit_layers; ++layer) {
            const uint64_t layer_base = image_subresource_offset(
                src, r.src_subresource.baseArrayLayer + layer, src_mip);
            uint8_t* dbase =
                decoded_src.data() + static_cast<size_t>(layer) * decoded_layer_size;
            for (int64_t y = 0; y < box_h; ++y) {
                const int64_t sy = box_y + y;
                for (int64_t x = 0; x < box_w; ++x) {
                    const int64_t sx = box_x + x;
                    const uint64_t block_base =
                        layer_base +
                        static_cast<uint64_t>(sy / bh) * src_pitch +
                        static_cast<uint64_t>(sx / bw) * block_bytes;
                    uint8_t block[16] = {0};
                    std::memcpy(block, sp + block_base, block_bytes);
                    aurora::tex::Rgba8 c{};
                    if (src_astc) {
                        if (!aurora::tex::decode_astc(
                                texfmt, block,
                                static_cast<uint32_t>(sx % bw),
                                static_cast<uint32_t>(sy % bh), &c, false,
                                false)) {
                            *error = "compressed blit ASTC block at (" +
                                     std::to_string(sx / bw) + "," +
                                     std::to_string(sy / bh) +
                                     ") uses an unsupported or illegal mode";
                            return VK_ERROR_FORMAT_NOT_SUPPORTED;
                        }
                    } else {
                        c = aurora::tex::decode_bc(
                            texfmt, block,
                            static_cast<uint32_t>(
                                ((sy & 3) * 4) + (sx & 3)));
                    }
                    uint8_t* px =
                        dbase + (static_cast<uint64_t>(y) * box_w + x) * 4u;
                    px[0] = c.r;
                    px[1] = c.g;
                    px[2] = c.b;
                    px[3] = c.a;
                }
            }
        }
        sp = decoded_src.data();
        sfmt = src_srgb ? VK_FORMAT_R8G8B8A8_SRGB
                        : VK_FORMAT_R8G8B8A8_UNORM;
        src_bpp = 4;
        src_pitch = static_cast<uint64_t>(box_w) * 4u;
        s0x -= box_x;
        s1x -= box_x;
        s0y -= box_y;
        s1y -= box_y;
        s_min_x = 0;
        s_max_x = box_w;
        s_min_y = 0;
        s_max_y = box_h;
    }
    const int64_t s_span_z = s1z - s0z;
    if (is_depth_image_format(src->info.format)) {
        const auto* di = aurora::depthfmt::info(src->info.format);
        if (!di || dst->info.format != src->info.format ||
            filter != VK_FILTER_NEAREST ||
            !aurora::depthfmt::aspect_valid_for_format(
                src->info.format, r.src_subresource.aspectMask)) {
            *error = "depth blit requires matching depth-stencil formats, "
                     "NEAREST filtering and a present depth/stencil aspect";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        aurora::depthfmt::DepthBlitGeometry g;
        g.aspects = r.src_subresource.aspectMask;
        g.volume = src->info.imageType == VK_IMAGE_TYPE_3D;
        const int64_t src_off[3] = {
            r.src_offsets[0].x, r.src_offsets[0].y, r.src_offsets[0].z};
        const int64_t src_end[3] = {
            r.src_offsets[1].x, r.src_offsets[1].y, r.src_offsets[1].z};
        const int64_t dst_off[3] = {
            r.dst_offsets[0].x, r.dst_offsets[0].y, r.dst_offsets[0].z};
        const int64_t dst_end[3] = {
            r.dst_offsets[1].x, r.dst_offsets[1].y, r.dst_offsets[1].z};
        for (int a = 0; a < 3; ++a) {
            g.src_off[a] = src_off[a];
            g.src_span[a] = src_end[a] - src_off[a];
            g.dst_off[a] = dst_off[a];
            g.dst_span[a] = dst_end[a] - dst_off[a];
        }
        const uint64_t src_slice = image_mip_slice_size(src, src_mip);
        const uint64_t dst_slice = image_mip_slice_size(dst, dst_mip);
        const uint32_t layers = r.src_subresource.layerCount;
        for (uint32_t layer = 0; layer < layers; ++layer) {
            const uint64_t src_base = image_subresource_offset(
                src, r.src_subresource.baseArrayLayer + layer, src_mip);
            const uint64_t dst_base = image_subresource_offset(
                dst, r.dst_subresource.baseArrayLayer + layer, dst_mip);
            aurora::depthfmt::blit_depth_layer(
                *di, sp + src_base, dp + dst_base, src_pitch, dst_pitch,
                src_slice, dst_slice, image_mip_width(src, src_mip),
                image_mip_height(src, src_mip), image_mip_depth(src, src_mip),
                image_mip_width(dst, dst_mip),
                image_mip_height(dst, dst_mip), image_mip_depth(dst, dst_mip),
                g);
        }
        return VK_SUCCESS;
    }
    const int64_t dw = d_max_x - d_min_x;
    const int64_t dh = d_max_y - d_min_y;
    const int64_t dhz = d_max_z - d_min_z;
    auto floor_div = [](int64_t a, int64_t b) -> int64_t {
        int64_t q = a / b;
        const int64_t rem = a % b;
        if (rem != 0 && ((rem < 0) != (b < 0))) --q;
        return q;
    };
    const bool src_int = aurora::fmt::is_integer_format(sfmt);
    const bool src_sint = aurora::fmt::is_sint_format(sfmt);
    const bool fast_rgba8_linear =
        !is_3d && filter == VK_FILTER_LINEAR &&
        (sfmt == VK_FORMAT_R8G8B8A8_UNORM ||
         sfmt == VK_FORMAT_B8G8R8A8_UNORM) &&
        (dfmt == VK_FORMAT_R8G8B8A8_UNORM ||
         dfmt == VK_FORMAT_B8G8R8A8_UNORM);
    const uint32_t layers = is_3d ? 1u : r.src_subresource.layerCount;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        const uint64_t src_base =
            decoded_src.empty()
                ? image_subresource_offset(
                      src, r.src_subresource.baseArrayLayer + layer, src_mip)
                : static_cast<uint64_t>(layer) * decoded_layer_size;
        const uint64_t dst_base = image_subresource_offset(
            dst, r.dst_subresource.baseArrayLayer + layer, dst_mip);
        for (int64_t z = 0; z < dhz; ++z) {
        const int64_t abs_z = d_min_z + z;
        const int64_t rz2 = 2 * abs_z + 1 - 2 * d0z;
        int64_t iz = s0z + floor_div(rz2 * s_span_z, 2 * d_span_z);
        iz = std::max(s_min_z, std::min(iz, s_max_z - 1));
        const uint64_t src_z_off =
            is_3d ? static_cast<uint64_t>(iz) * src_slice : 0ull;
        const uint64_t dst_z_off =
            is_3d ? static_cast<uint64_t>(abs_z) * dst_slice : 0ull;
        const int64_t uz_q =
            s0z * 65536 +
            floor_div(rz2 * s_span_z * 65536, 2 * d_span_z) - 32768;
        const int64_t min_z_q = s_min_z * 65536;
        const int64_t max_z_q = (s_max_z - 1) * 65536;
        const int64_t uz = std::max<int64_t>(
            min_z_q, std::min<int64_t>(uz_q, max_z_q));
        const int64_t iz0 = uz / 65536;
        const int64_t iz1 = std::min<int64_t>(iz0 + 1, s_max_z - 1);
        const uint32_t fz = static_cast<uint32_t>(uz - iz0 * 65536);
        const uint64_t src_z_base0 =
            src_base + (is_3d ? static_cast<uint64_t>(iz0) * src_slice : 0ull);
        const uint64_t src_z_base1 =
            src_base + (is_3d ? static_cast<uint64_t>(iz1) * src_slice : 0ull);
        const double wz0 = static_cast<double>(65536 - fz) / 65536.0;
        const double wz1 = static_cast<double>(fz) / 65536.0;
        for (int64_t y = 0; y < dh; ++y) {
            const int64_t abs_y = d_min_y + y;
            const int64_t ry2 = 2 * abs_y + 1 - 2 * d0y;
            for (int64_t x = 0; x < dw; ++x) {
                const int64_t abs_x = d_min_x + x;
                const int64_t rx2 = 2 * abs_x + 1 - 2 * d0x;
                uint8_t out[16] = {0};
                if (filter == VK_FILTER_NEAREST || src_int) {
                    int64_t ix = s0x + floor_div(rx2 * s_span_x,
                                                 2 * d_span_x);
                    int64_t iy = s0y + floor_div(ry2 * s_span_y,
                                                 2 * d_span_y);
                    ix = std::max(s_min_x, std::min(ix, s_max_x - 1));
                    iy = std::max(s_min_y, std::min(iy, s_max_y - 1));
                    const uint64_t off =
                        src_base + src_z_off +
                        static_cast<uint64_t>(iy) * src_pitch +
                        static_cast<uint64_t>(ix) * src_bpp;
                    uint8_t stex[16] = {0};
                    std::memcpy(stex, sp + off, src_bpp);
                    if (src_int) {
                        if (src_sint) {
                            int32_t v[4] = {0, 0, 0, 1};
                            aurora::fmt::decode_s32(sfmt, stex, v);
                            aurora::fmt::encode_s32(dfmt, v, out);
                        } else {
                            uint32_t v[4] = {0, 0, 0, 1};
                            aurora::fmt::decode_u32(sfmt, stex, v);
                            aurora::fmt::encode_u32(dfmt, v, out);
                        }
                    } else {
                        float f[4];
                        aurora::fmt::decode_f32(sfmt, stex, f);
                        aurora::fmt::encode_f32(dfmt, f, out);
                    }
                } else if (fast_rgba8_linear) {
                    // Preserve the original exact Q16.16 32-bit weighted
                    // bilinear contract for the 8-bit UNORM 4-byte path.
                    const int64_t ux_q =
                        s0x * 65536 +
                        floor_div(rx2 * s_span_x * 65536, 2 * d_span_x) -
                        32768;
                    const int64_t uy_q =
                        s0y * 65536 +
                        floor_div(ry2 * s_span_y * 65536, 2 * d_span_y) -
                        32768;
                    const int64_t min_x_q = s_min_x * 65536;
                    const int64_t max_x_q = (s_max_x - 1) * 65536;
                    const int64_t min_y_q = s_min_y * 65536;
                    const int64_t max_y_q = (s_max_y - 1) * 65536;
                    const int64_t ux = std::max<int64_t>(
                        min_x_q, std::min<int64_t>(ux_q, max_x_q));
                    const int64_t uy = std::max<int64_t>(
                        min_y_q, std::min<int64_t>(uy_q, max_y_q));
                    const int64_t ix0 = ux / 65536;
                    const int64_t iy0 = uy / 65536;
                    const int64_t ix1 = std::min<int64_t>(ix0 + 1, s_max_x - 1);
                    const int64_t iy1 = std::min<int64_t>(iy0 + 1, s_max_y - 1);
                    const uint32_t fx = static_cast<uint32_t>(ux - ix0 * 65536);
                    const uint32_t fy = static_cast<uint32_t>(uy - iy0 * 65536);
                    const uint64_t w00 =
                        static_cast<uint64_t>(65536 - fx) * (65536 - fy);
                    const uint64_t w10 =
                        static_cast<uint64_t>(fx) * (65536 - fy);
                    const uint64_t w01 =
                        static_cast<uint64_t>(65536 - fx) * fy;
                    const uint64_t w11 = static_cast<uint64_t>(fx) * fy;
                    const uint8_t* p00 = sp + src_base +
                                         static_cast<uint64_t>(iy0) * src_pitch +
                                         static_cast<uint64_t>(ix0) * 4;
                    const uint8_t* p10 = sp + src_base +
                                         static_cast<uint64_t>(iy0) * src_pitch +
                                         static_cast<uint64_t>(ix1) * 4;
                    const uint8_t* p01 = sp + src_base +
                                         static_cast<uint64_t>(iy1) * src_pitch +
                                         static_cast<uint64_t>(ix0) * 4;
                    const uint8_t* p11 = sp + src_base +
                                         static_cast<uint64_t>(iy1) * src_pitch +
                                         static_cast<uint64_t>(ix1) * 4;
                    for (int c = 0; c < 4; ++c) {
                        const uint64_t sum =
                            static_cast<uint64_t>(p00[c]) * w00 +
                            static_cast<uint64_t>(p10[c]) * w10 +
                            static_cast<uint64_t>(p01[c]) * w01 +
                            static_cast<uint64_t>(p11[c]) * w11;
                        out[c] = static_cast<uint8_t>(
                            (sum + (1ull << 31)) >> 32);
                    }
                } else {
                    // Generic Q16.16 bilinear blit in float space, handling
                    // sRGB decode before filtering and destination encode
                    // after clamping.
                    const int64_t ux_q =
                        s0x * 65536 +
                        floor_div(rx2 * s_span_x * 65536, 2 * d_span_x) -
                        32768;
                    const int64_t uy_q =
                        s0y * 65536 +
                        floor_div(ry2 * s_span_y * 65536, 2 * d_span_y) -
                        32768;
                    const int64_t min_x_q = s_min_x * 65536;
                    const int64_t max_x_q = (s_max_x - 1) * 65536;
                    const int64_t min_y_q = s_min_y * 65536;
                    const int64_t max_y_q = (s_max_y - 1) * 65536;
                    const int64_t ux = std::max<int64_t>(
                        min_x_q, std::min<int64_t>(ux_q, max_x_q));
                    const int64_t uy = std::max<int64_t>(
                        min_y_q, std::min<int64_t>(uy_q, max_y_q));
                    const int64_t ix0 = ux / 65536;
                    const int64_t iy0 = uy / 65536;
                    const int64_t ix1 = std::min<int64_t>(ix0 + 1, s_max_x - 1);
                    const int64_t iy1 = std::min<int64_t>(iy0 + 1, s_max_y - 1);
                    const uint32_t fx = static_cast<uint32_t>(ux - ix0 * 65536);
                    const uint32_t fy = static_cast<uint32_t>(uy - iy0 * 65536);
                    const double w00 = static_cast<double>(65536 - fx) *
                                       static_cast<double>(65536 - fy) /
                                       4294967296.0;
                    const double w10 = static_cast<double>(fx) *
                                       static_cast<double>(65536 - fy) /
                                       4294967296.0;
                    const double w01 = static_cast<double>(65536 - fx) *
                                       static_cast<double>(fy) / 4294967296.0;
                    const double w11 = static_cast<double>(fx) *
                                       static_cast<double>(fy) / 4294967296.0;
                    auto bilinear2d = [&](uint64_t plane_base,
                                          float sum[4]) {
                        const uint64_t off00 = plane_base +
                            static_cast<uint64_t>(iy0) * src_pitch +
                            static_cast<uint64_t>(ix0) * src_bpp;
                        const uint64_t off10 = plane_base +
                            static_cast<uint64_t>(iy0) * src_pitch +
                            static_cast<uint64_t>(ix1) * src_bpp;
                        const uint64_t off01 = plane_base +
                            static_cast<uint64_t>(iy1) * src_pitch +
                            static_cast<uint64_t>(ix0) * src_bpp;
                        const uint64_t off11 = plane_base +
                            static_cast<uint64_t>(iy1) * src_pitch +
                            static_cast<uint64_t>(ix1) * src_bpp;
                        uint8_t t00[16], t10[16], t01[16], t11[16];
                        std::memcpy(t00, sp + off00, src_bpp);
                        std::memcpy(t10, sp + off10, src_bpp);
                        std::memcpy(t01, sp + off01, src_bpp);
                        std::memcpy(t11, sp + off11, src_bpp);
                        float f00[4], f10[4], f01[4], f11[4];
                        aurora::fmt::decode_f32(sfmt, t00, f00);
                        aurora::fmt::decode_f32(sfmt, t10, f10);
                        aurora::fmt::decode_f32(sfmt, t01, f01);
                        aurora::fmt::decode_f32(sfmt, t11, f11);
                        for (int c = 0; c < 4; ++c)
                            sum[c] = static_cast<float>(
                                f00[c] * w00 + f10[c] * w10 +
                                f01[c] * w01 + f11[c] * w11);
                    };
                    float sum[4];
                    bilinear2d(src_z_base0, sum);
                    if (is_3d) {
                        float sum1[4];
                        bilinear2d(src_z_base1, sum1);
                        for (int c = 0; c < 4; ++c)
                            sum[c] = static_cast<float>(
                                sum[c] * wz0 + sum1[c] * wz1);
                    }
                    aurora::fmt::encode_f32(dfmt, sum, out);
                }
                const uint64_t dst_off =
                    dst_base + dst_z_off +
                    static_cast<uint64_t>(abs_y) * dst_pitch +
                    static_cast<uint64_t>(abs_x) * dst_bpp;
                std::memcpy(dp + dst_off, out, dst_bpp);
            }
        }
        }
    }
    return VK_SUCCESS;
}

VkResult execute_draw_view(VkDevice_T* device, const Cmd& cmd,
                           QueryExecuteState* qstate, std::string* error) {
    // The RTL backend drives the same vkCmdDraw through the A20 rasterizer and
    // ROP; there is no silent fallback to the host rasterizer.
    if (device->backend->rtl_graphics())
        return execute_rtl_draw(device, cmd, qstate, error);
    QuerySlotState* occ_slot =
        active_query_slot(qstate, VK_QUERY_TYPE_OCCLUSION);
    const bool query_active = occ_slot != nullptr;
    uint64_t query_count = 0;
    VkPipeline_T p_copy;
    VkPipeline_T* p = cmd.pipeline;
    if (!p || p->kind != PipelineKind::Graphics) {
        *error = "vkCmdDraw without a bound graphics pipeline";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cmd.has_graphics_snapshot) {
        p_copy = *p;
        p_copy.graphics = cmd.graphics;
        p = &p_copy;
    }
    RenderTarget target;
    if (!resolve_render_target(cmd, &target, error))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!viewport_depth_format_supported(
            device, effective_viewports(cmd), target.depth_format,
            target.has_depth && target.depth != nullptr, "vkCmdDraw"))
        return VK_ERROR_FEATURE_NOT_PRESENT;
    VkImage_T* depth_image = target.has_depth ? target.depth : nullptr;
    auto color_fmt = [&](uint32_t t) -> VkFormat {
        return t < target.color_formats.size()
                   ? target.color_formats[t]
                   : target.colors[t]->info.format;
    };
    auto color_bgra_swap = [&](uint32_t t) -> bool {
        if (t >= target.colors.size()) return false;
        const VkFormat vf = color_fmt(t);
        return format_bytes_per_pixel(vf) == 4 &&
               is_bgra8_image_format(vf) !=
                   is_bgra8_image_format(target.colors[t]->info.format);
    };
    const VkFormat depth_fmt =
        target.depth_format != VK_FORMAT_UNDEFINED
            ? target.depth_format
            : (depth_image ? depth_image->info.format : VK_FORMAT_UNDEFINED);
    const uint32_t color_count = static_cast<uint32_t>(target.colors.size());
    auto color_slot = [&](uint32_t t) -> uint32_t {
        return t < target.color_locations.size() ? target.color_locations[t]
                                                 : t;
    };
    std::vector<uint32_t> color_row_pitches(color_count, 0);
    uint32_t depth_row_pitch = 0;
    if (color_count > 4) {
        *error = "vkCmdDraw: 0..4 colour attachments are supported";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (color_count > 0 &&
        p->graphics.color_write_masks.size() < color_count) {
        *error = "vkCmdDraw: the pipeline declares " +
                 std::to_string(p->graphics.color_write_masks.size()) +
                 " colour blend attachment(s) but the render pass has " +
                 std::to_string(color_count);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::vector<uint32_t> color_formats(color_count, 0);
    for (uint32_t i = 0; i < color_count; ++i) {
        VkImage_T* ci = target.colors[i];
        VkImageView_T* cv = i < target.color_views.size()
                                ? target.color_views[i]
                                : nullptr;
        const ViewGeometry cg =
            cv ? image_view_geometry(cv)
               : ViewGeometry{};
        if ((cv && (!cg.ok || cg.width < target.width ||
                    cg.height < target.height)) ||
            (!cv && (ci->info.extent.width < target.width ||
                     ci->info.extent.height < target.height))) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " view extent is smaller than the framebuffer";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        color_row_pitches[i] = cv ? static_cast<uint32_t>(cg.row_pitch)
                                  : ci->row_pitch;
        if (image_sample_count(ci) != target.samples) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " sample count differs from attachment 0";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!host_color_format(color_fmt(i), &color_formats[i])) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " format " +
                     std::to_string(static_cast<int>(color_fmt(i))) +
                     " is not a ROP v2 colour attachment";
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        const uint32_t slot = color_slot(i);
        if (color_bgra_swap(i) &&
            ((slot < p->graphics.blend_enables.size() &&
              p->graphics.blend_enables[slot]) ||
             (slot < p->graphics.blend_generic.size() &&
              p->graphics.blend_generic[slot]) ||
             p->graphics.logic_op_enable)) {
            *error = "vkCmdDraw: BGRA/RGBA mutable-view alias colour "
                     "attachment " +
                     std::to_string(i) +
                     " supports replace/write-mask only (blend/logicOp are "
                     "unsupported)";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (depth_image) {
        const ViewGeometry dg =
            target.depth_view ? image_view_geometry(target.depth_view)
                              : ViewGeometry{};
        if (target.depth_view &&
            (!dg.ok || dg.width < target.width ||
             dg.height < target.height)) {
            *error = "vkCmdDraw: depth attachment view extent is smaller "
                     "than the framebuffer";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        depth_row_pitch =
            target.depth_view
                ? static_cast<uint32_t>(dg.row_pitch)
                : static_cast<uint32_t>(depth_image->row_pitch);
    }
    uint32_t depth_format = 0;
    if (depth_image &&
        !host_depth_format(depth_fmt, &depth_format)) {
        *error = "vkCmdDraw: depth format " +
                 std::to_string(static_cast<int>(depth_fmt)) +
                 " is not a supported depth attachment";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const bool depth_aspect =
        depth_image && format_has_depth_aspect(depth_fmt);
    const bool stencil_aspect =
        depth_image && format_has_stencil_aspect(depth_fmt);
    if (p->graphics.depth_bias_enable && depth_image && !depth_aspect &&
        (p->graphics.depth_bias_constant != 0.0f ||
         p->graphics.depth_bias_slope != 0.0f)) {
        *error = "vkCmdDraw: depth bias requires a depth aspect; "
                 "S8_UINT stencil-only attachments reject non-zero depth bias";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool effective_depth_test =
        p->graphics.depth_test_enable && depth_aspect;
    const bool effective_depth_write =
        p->graphics.depth_write_enable && depth_aspect;
    const bool effective_depth_bounds =
        p->graphics.depth_bounds_enable && depth_aspect;
    const bool effective_stencil =
        p->graphics.stencil_test_enable && stencil_aspect &&
        target.has_stencil;
    if (p->graphics.stencil_test_enable && target.has_stencil &&
        !stencil_aspect &&
        !(depth_image && is_x8d24_format(depth_fmt))) {
        *error = "vkCmdDraw: stencil testing needs a D24_UNORM_S8_UINT or "
                 "D32_SFLOAT_S8_UINT depth attachment";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    uint32_t depth_func = 2;  // ALWAYS
    if (effective_depth_test &&
        !rtl_depth_function(p->graphics.depth_compare_op, &depth_func)) {
        *error = "vkCmdDraw: depth comparison is not encodable by the ROP";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t samples_early = target.samples;
    if (samples_early != 1 && samples_early != 4 && samples_early != 8) {
        *error = "vkCmdDraw: 1x, 4x and fixed-pattern 8x MSAA only";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (samples_early >= 4) {
        if (depth_image &&
            (is_x8d24_format(depth_fmt) ||
             is_s8_uint_format(depth_fmt))) {
            *error = "vkCmdDraw: X8_D24_UNORM_PACK32 and S8_UINT attachments "
                     "support 1x only (got " +
                     std::to_string(samples_early) + " samples)";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        for (uint32_t i = 0; i < color_count; ++i) {
            if (!is_color_attachment_format(color_fmt(i)) ||
                is_narrow_color_attachment_format(color_fmt(i)) ||
                (i > 0 &&
                 format_bytes_per_pixel(color_fmt(i)) > 4)) {
                *error = "vkCmdDraw: MSAA colour attachment " +
                         std::to_string(i) + " format " +
                         std::to_string(static_cast<int>(
                             color_fmt(i))) +
                         " is unsupported (R8/R8G8 are 1x; 8/16-byte formats "
                         "are target-0 only)";
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
        if (depth_image &&
            ((depth_fmt != VK_FORMAT_D32_SFLOAT &&
              !is_stencil_image_format(depth_fmt)) ||
             image_sample_count(depth_image) != samples_early)) {
            *error = "vkCmdDraw: MSAA requires a matching "
                     "D32_SFLOAT/D24_UNORM_S8_UINT/D32_SFLOAT_S8_UINT depth "
                     "attachment (D16_UNORM is 1x only on the host backend)";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (p->graphics.sample_mask == 0) {
            *error = "vkCmdDraw: an MSAA pipeline with an empty sample mask is "
                     "not supported";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (cmd.indexed ? cmd.index_count == 0 : cmd.vertex_count == 0)
        return VK_SUCCESS;
    if (cmd.instance_count == 0) return VK_SUCCESS;
    if (cmd.instance_count > kMaxInstanceCount) {
        *error = "vkCmdDraw: instanceCount " +
                 std::to_string(cmd.instance_count) + " exceeds the backend "
                 "limit of " + std::to_string(kMaxInstanceCount) +
                 " instances per draw";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const aurora::GraphicsInfo& vi = p->vertex_info;
    const aurora::GraphicsInfo& fi = p->fragment_info;
    if (vi.stage != aurora::GraphicsInfo::Vertex ||
        (p->has_fragment && fi.stage != aurora::GraphicsInfo::Fragment)) {
        *error = "vkCmdDraw: pipeline stage metadata is missing";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const std::vector<VkViewport> draw_viewports = effective_viewports(cmd);
    if (!depth_clamp_draw_supported(
            device, p->graphics, draw_viewports, depth_fmt,
            depth_image != nullptr, fi.has_frag_depth,
            fi.early_fragment_tests,
            vi.has_viewport_index && draw_viewports.size() > 1, "vkCmdDraw"))
        return VK_ERROR_FEATURE_NOT_PRESENT;
    if (!validate_16bit_varyings(vi, fi, error))
        return VK_ERROR_FEATURE_NOT_PRESENT;
    std::string err;
    DrawInputs din;
    VkResult prep = prepare_draw_inputs(device, cmd, p, &din, error);
    if (prep != VK_SUCCESS) return prep;
    if (din.prim_count == 0) {
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        return VK_SUCCESS;
    }
    const uint32_t vcount = din.staged_count;
    const uint32_t instances = cmd.instance_count;
    uint32_t draw_layer_count = cmd.layer_count;
    if (!cmd.dynamic_rendering && cmd.framebuffer)
        draw_layer_count = cmd.framebuffer->layers;
    if (draw_layer_count == 0) draw_layer_count = 1;
    const uint32_t vblock = p->vertex_kernel.launch.block[0]
                                ? p->vertex_kernel.launch.block[0]
                                : 64;
    const uint32_t vpadded = ((vcount + vblock - 1) / vblock) * vblock;
    const uint32_t in_stride = vi.input_stride;
    const uint32_t out_stride = vi.output_stride;
    if (static_cast<uint64_t>(instances) * vpadded >
        kMaxInstancedVertexRecords) {
        *error = "vkCmdDraw: " + std::to_string(instances) + " instances x " +
                 std::to_string(vpadded) + " staged vertices exceeds the " +
                 std::to_string(kMaxInstancedVertexRecords) +
                 "-record instancing staging limit";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    // ---- fixed-function input assembler + vertex stage: one launch per
    // instance, with per-instance (divisor) attribute fetch and gl_InstanceIndex.
    ScratchAllocation vin, vout;
    if (in_stride != 0) {
        const size_t vin_bytes =
            static_cast<size_t>(vpadded) * in_stride;
        if (!vin.alloc(&device->memory, vin_bytes, &err)) {
            *error = "vertex input staging: " + err;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
    }
    const size_t instance_vout_bytes =
        static_cast<size_t>(vpadded) * out_stride;
    const size_t vout_bytes = instance_vout_bytes * instances;
    if (!vout.alloc(&device->memory, vout_bytes, &err)) {
        *error = "vertex output staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    VkResult vr = VK_SUCCESS;
    for (uint32_t inst = 0; inst < instances; ++inst) {
        std::vector<uint8_t> fetched;
        VkResult fetch_result = fetch_vertex_input_range(
            device, p, cmd, din.fetch_first, vcount, vpadded, in_stride,
            cmd.first_instance + inst, &fetched, error);
        if (fetch_result != VK_SUCCESS) return fetch_result;
        if (in_stride != 0) {
            if (!device->memory.write(vin.base, fetched.data(),
                                      fetched.size(), &err)) {
                *error = "vertex input staging: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
        }
        vr = launch_graphics_kernel(
            device, cmd, p, p->vertex_kernel, vpadded,
            in_stride ? vin.base : 0, in_stride,
            vout.base + static_cast<uint64_t>(inst) * instance_vout_bytes,
            out_stride, cmd.push, p->layout ? p->layout->push_size : 0, error,
            cmd.first_instance + inst, 0, 0, 0, vcount, din.fetch_first,
            cmd.view_index,
            cmd.indexed ? static_cast<uint32_t>(cmd.vertex_offset)
                        : cmd.first_vertex,
            cmd.first_instance, cmd.draw_index);
        if (vr != VK_SUCCESS) return vr;
    }
    // rasterizerDiscardEnable discards every primitive after vertex
    // processing: no rasterization, fragment shader or ROP writes occur.
    if (p->graphics.rasterizer_discard) {
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        return VK_SUCCESS;
    }
    if (target.samples == 1 && (p->graphics.sample_mask & 1u) == 0) {
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        return VK_SUCCESS;
    }
    std::vector<uint8_t> vdata(vout_bytes);
    if (!device->memory.read(vout.base, vdata.data(), vout_bytes, &err)) {
        *error = "vertex output readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    if (!p->has_fragment) {
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        return VK_SUCCESS;
    }

    // ---- primitive assembly: expand the topology into a triangle list and
    // gather the interpolated inputs per fragment ----
    const std::vector<uint32_t>& frag_locs = fi.input_locations;
    size_t host_nonflat = 0;
    for (uint32_t loc : frag_locs) {
        if (std::find(fi.flat_input_locations.begin(),
                      fi.flat_input_locations.end(),
                      loc) == fi.flat_input_locations.end())
            ++host_nonflat;
    }
    if (host_nonflat > 4) {
        *error = "vkCmdDraw: fragment shader has " +
                 std::to_string(host_nonflat) +
                 " non-flat varying locations; at most four are supported";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    auto prim_slot = [&](uint32_t prim, uint32_t k) -> uint32_t {
        const uint32_t pos = din.prim_slots[3ull * prim + k];
        if (!cmd.indexed) return pos;
        const int64_t eff =
            static_cast<int64_t>(cmd.vertex_offset) + din.indices[pos];
        return static_cast<uint32_t>(eff - din.base_vertex);
    };
    std::vector<aurora::RasterVertex> rverts(
        3ull * din.prim_count * instances);
    std::vector<uint8_t> host_provoking_slot;
    host_provoking_slot.reserve(
        static_cast<size_t>(din.prim_count) * instances);
    for (uint32_t inst = 0; inst < instances; ++inst) {
        for (uint32_t t = 0; t < din.prim_count; ++t) {
            host_provoking_slot.push_back(
                p->graphics.provoking_last ? din.provoking_last[t]
                                           : din.provoking_first[t]);
            for (uint32_t k = 0; k < 3; ++k) {
                const uint32_t slot = prim_slot(t, k);
                if (slot >= vcount) {
                    *error = "vkCmdDrawIndexed: assembled vertex index " +
                             std::to_string(slot) +
                             " is outside the staged vertex range";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                aurora::RasterVertex& rv =
                    rverts[3ull * (static_cast<size_t>(inst) *
                                       din.prim_count + t) +
                           k];
                const uint8_t* rec =
                    vdata.data() +
                    (static_cast<size_t>(inst) * vpadded + slot) * out_stride;
                std::memcpy(rv.clip, rec, 16);
                if (vi.has_point_size) {
                    float ps = 1.0f;
                    std::memcpy(&ps, rec + vi.point_size_offset, 4);
                    if (!std::isfinite(ps)) ps = 1.0f;
                    if (ps < 1.0f) ps = 1.0f;
                    if (ps > 64.0f) ps = 64.0f;
                    // pointSizeGranularity is 1/16: round to nearest step.
                    ps = static_cast<float>(
                        std::llround(static_cast<double>(ps) * 16.0) / 16.0);
                    rv.point_size = ps;
                }
                if (vi.has_viewport_index) {
                    int32_t vp_index = 0;
                    std::memcpy(&vp_index, rec + vi.viewport_index_offset, 4);
                    rv.viewport_index = vp_index;
                }
                if (vi.has_layer) {
                    int32_t layer = 0;
                    std::memcpy(&layer, rec + vi.layer_offset, 4);
                    rv.layer = layer;
                }
                if (vi.has_clip_distance) {
                    for (uint32_t p = 0;
                         p < vi.clip_distance_count && p < 8; ++p)
                        std::memcpy(&rv.clip_distance[p],
                                    rec + vi.clip_distance_offset + 4u * p,
                                    4);
                }
                if (vi.has_cull_distance) {
                    for (uint32_t p = 0;
                         p < vi.cull_distance_count && p < 8; ++p)
                        std::memcpy(&rv.cull_distance[p],
                                    rec + vi.cull_distance_offset + 4u * p,
                                    4);
                }
                rv.vary.assign(4ull * frag_locs.size(), 0.0f);
                const uint32_t vtx_varying_base = vertex_varying_base(vi);
                for (size_t li = 0; li < frag_locs.size(); ++li) {
                    const uint32_t loc = frag_locs[li];
                    const bool produced =
                        std::find(vi.output_locations.begin(),
                                  vi.output_locations.end(),
                                  loc) != vi.output_locations.end();
                    if (!produced) {
                        *error = "vkCmdDraw: fragment input location " +
                                 std::to_string(loc) +
                                 " is not written by the vertex stage";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    const aurora::StageVarying* fin =
                        find_stage_varying(fi.fragment_inputs, loc);
                    const uint8_t* src =
                        rec + vtx_varying_base + 16ull * loc;
                    if (fin && fin->is_16bit()) {
                        const aurora::StageVarying* vout =
                            find_stage_varying(vi.vertex_outputs, loc);
                        if (!vout || !vout->is_16bit() ||
                            vout->scalar != fin->scalar ||
                            vout->components != fin->components) {
                            *error = "vkCmdDraw: 16-bit varying location " +
                                     std::to_string(loc) +
                                     " does not match the vertex output";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        for (uint32_t c = 0; c < fin->components && c < 4;
                             ++c) {
                            if (fin->scalar == aurora::StageScalar::Float16) {
                                uint16_t h = 0;
                                std::memcpy(&h, src + 2ull * c, 2);
                                rv.vary[4ull * li + c] =
                                    aurora::f16_bits_to_float(h);
                            } else if (fin->scalar ==
                                       aurora::StageScalar::SInt16) {
                                int16_t v = 0;
                                std::memcpy(&v, src + 2ull * c, 2);
                                rv.vary[4ull * li + c] =
                                    static_cast<float>(v);
                            } else {
                                uint16_t v = 0;
                                std::memcpy(&v, src + 2ull * c, 2);
                                rv.vary[4ull * li + c] =
                                    static_cast<float>(v);
                            }
                        }
                    } else {
                        std::memcpy(rv.vary.data() + 4ull * li, src, 16);
                    }
                }
            }
        }
    }

    // ---- software rasterizer ----
    const VkViewport vp = effective_viewport(cmd);
    const VkRect2D sc = effective_scissor(cmd);
    const std::vector<VkViewport> eff_viewports = effective_viewports(cmd);
    const std::vector<VkRect2D> eff_scissors = effective_scissors(cmd);
    if (vi.has_viewport_index &&
        (eff_viewports.size() != eff_scissors.size() ||
         eff_viewports.empty() || eff_viewports.size() > 16)) {
        *error = "vkCmdDraw: effective viewport/scissor slots must match and "
                 "contain 1..16 entries";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!vi.has_viewport_index &&
        (sc.extent.width == 0 || sc.extent.height == 0)) {
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        return VK_SUCCESS;
    }
    aurora::RasterConfig cfg;
    cfg.target_width = target.width;
    cfg.target_height = target.height;
    // VK_EXT_discard_rectangles: shared bounded discard test applied before
    // scissor/sample coverage on the host rasterizer.
    cfg.discard_rectangles_enabled =
        p->graphics.discard_rectangles_active &&
        !p->graphics.discard_rectangles.empty();
    cfg.discard_rectangle_exclusive =
        p->graphics.discard_rectangle_mode ==
        VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT;
    for (const VkRect2D& r : p->graphics.discard_rectangles)
        cfg.discard_rectangles.push_back({r.offset.x, r.offset.y,
                                          r.extent.width, r.extent.height});
    // P1: clip the pipeline scissor to the active render area and attachment.
    const EffectiveScissorRect sc0 =
        clip_scissor_to_target(cmd, target.width, target.height, sc);
    cfg.scissor_x = sc0.x;
    cfg.scissor_y = sc0.y;
    cfg.scissor_width = sc0.width;
    cfg.scissor_height = sc0.height;
    cfg.viewport = {vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth};
    if (vi.has_viewport_index) {
        bool any_nonempty = false;
        for (size_t i = 0; i < eff_viewports.size(); ++i) {
            const VkViewport& s_vp = eff_viewports[i];
            cfg.viewports.push_back({s_vp.x, s_vp.y, s_vp.width, s_vp.height,
                                     s_vp.minDepth, s_vp.maxDepth});
            const EffectiveScissorRect s_sc =
                clip_scissor_to_target(cmd, target.width, target.height,
                                       eff_scissors[i]);
            if (s_sc.width != 0 && s_sc.height != 0) any_nonempty = true;
            cfg.scissors.push_back({s_sc.x, s_sc.y, s_sc.width, s_sc.height});
        }
        if (!any_nonempty) {
            record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
            return VK_SUCCESS;
        }
    }
    cfg.front_face_ccw = p->graphics.front_face ==
                         VK_FRONT_FACE_COUNTER_CLOCKWISE;
    cfg.cull_front = (p->graphics.cull_mode & VK_CULL_MODE_FRONT_BIT) != 0;
    cfg.cull_back = (p->graphics.cull_mode & VK_CULL_MODE_BACK_BIT) != 0;
    cfg.max_fragments = 1u << 20;
    cfg.samples = target.samples;
    const bool host_msaa = cfg.samples >= 4;
    const bool host_implicit_sample_shading =
        !p->graphics.sample_shading &&
        (fi.uses_sample_id || fi.uses_sample_position);
    const bool host_force_sample =
        host_msaa && (!fi.sample_input_locations.empty() ||
                      host_implicit_sample_shading);
    const bool host_sample_shading =
        host_msaa && (p->graphics.sample_shading || host_force_sample);
    cfg.sample_shading = host_sample_shading;
    cfg.shaded_samples =
        host_sample_shading
            ? (host_force_sample
                   ? cfg.samples
                   : shaded_sample_count(p->graphics.min_sample_shading,
                                         cfg.samples))
            : 0u;
    cfg.sample_mask = p->graphics.sample_mask;
    cfg.sample_builtins_offset = fi.sample_builtins_offset;
    cfg.primitive_id_offset =
        fi.has_primitive_id ? fi.primitive_id_offset : 0;
    cfg.point_coord_offset =
        fi.has_point_coord ? fi.point_coord_offset : 0;
    cfg.primitives_per_instance = din.prim_count;
    cfg.prim_kind =
        p->graphics.topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ? 1u
        : (p->graphics.topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
           p->graphics.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
           p->graphics.topology ==
               VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
           p->graphics.topology ==
               VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY)
            ? 2u
            : 0u;
    // Per-vertex gl_PointSize overrides this default in the rasterizer.
    cfg.point_size = 1.0f;
    cfg.line_width = cmd.line_width;
    cfg.polygon_mode = p->graphics.polygon_mode == VK_POLYGON_MODE_LINE
                           ? 1u
                           : (p->graphics.polygon_mode == VK_POLYGON_MODE_POINT
                                  ? 2u
                                  : 0u);
    cfg.depth_clamp = p->graphics.depth_clamp_enable;
    if (depth_clamp_range_user_defined(device, p->graphics) &&
        p->graphics.depth_clamp_requested) {
        cfg.depth_clamp_user_range = true;
        cfg.depth_clamp_min = p->graphics.depth_clamp_range.minDepthClamp;
        cfg.depth_clamp_max = p->graphics.depth_clamp_range.maxDepthClamp;
    }
    cfg.negative_one_to_one = p->graphics.negative_one_to_one;
    if (vi.has_clip_distance || vi.has_cull_distance) {
        const uint32_t nc = vi.has_clip_distance ? vi.clip_distance_count : 0;
        const uint32_t nu = vi.has_cull_distance ? vi.cull_distance_count : 0;
        if (nc > 8 || nu > 8 || nc + nu > 8) {
            *error = "vkCmdDraw: vertex ClipDistance/CullDistance exceeds the "
                     "8-plane combined limit";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((nc != 0 && (vi.clip_distance_offset + 32u > out_stride ||
                         (vi.clip_distance_offset % 16) != 0)) ||
            (nu != 0 && (vi.cull_distance_offset + 32u > out_stride ||
                         (vi.cull_distance_offset % 16) != 0))) {
            *error = "vkCmdDraw: vertex ClipDistance/CullDistance staging "
                     "does not fit the vertex output record";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    cfg.clip_distance_count = vi.has_clip_distance ? vi.clip_distance_count : 0;
    cfg.cull_distance_count = vi.has_cull_distance ? vi.cull_distance_count : 0;
    if (vi.has_layer) {
        if (draw_layer_count == 0 || draw_layer_count > 256) {
            *error = "vkCmdDraw: shader Layer output requires a framebuffer "
                     "layer count of 1..256";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        cfg.layer_count = draw_layer_count;
    }
    cfg.provoking_last = p->graphics.provoking_last;
    cfg.provoking_slot = std::move(host_provoking_slot);
    std::vector<uint32_t> varying_offsets;
    varying_offsets.reserve(frag_locs.size());
    for (uint32_t loc : frag_locs) varying_offsets.push_back(32u + 16u * loc);
    auto host_is_flat = [&](uint32_t loc) {
        return std::find(fi.flat_input_locations.begin(),
                         fi.flat_input_locations.end(),
                         loc) != fi.flat_input_locations.end();
    };
    auto host_is_centroid = [&](uint32_t loc) {
        return std::find(fi.centroid_input_locations.begin(),
                         fi.centroid_input_locations.end(),
                         loc) != fi.centroid_input_locations.end();
    };
    cfg.varying_mode.reserve(frag_locs.size());
    cfg.varying_centroid.reserve(frag_locs.size());
    cfg.varying_format.reserve(frag_locs.size());
    for (uint32_t loc : frag_locs) {
        const bool flat = host_is_flat(loc);
        if (flat)
            cfg.varying_mode.push_back(1);
        else if (std::find(fi.noperspective_input_locations.begin(),
                           fi.noperspective_input_locations.end(),
                           loc) != fi.noperspective_input_locations.end())
            cfg.varying_mode.push_back(2);
        else
            cfg.varying_mode.push_back(0);
        cfg.varying_centroid.push_back(
            (!flat && host_is_centroid(loc)) ? 1u : 0u);
        const aurora::StageVarying* fin =
            find_stage_varying(fi.fragment_inputs, loc);
        const uint8_t fmt = stage_varying_format_code(fin);
        if ((fmt == 2 || fmt == 3) && !flat) {
            *error = "vkCmdDraw: 16-bit integer fragment input location " +
                     std::to_string(loc) + " must be flat";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (fmt != 0 && !fi.derivative_input_locations.empty() &&
            std::find(fi.derivative_input_locations.begin(),
                      fi.derivative_input_locations.end(),
                      loc) != fi.derivative_input_locations.end()) {
            *error = "vkCmdDraw: derivatives of 16-bit fragment input "
                     "location " + std::to_string(loc) +
                     " are not supported";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        cfg.varying_format.push_back(fmt);
    }
    const uint32_t frag_stride = fi.input_stride;
    if (fi.has_primitive_id &&
        (fi.primitive_id_offset < 32 || (fi.primitive_id_offset % 4) != 0 ||
         fi.primitive_id_offset + 16u > frag_stride)) {
        *error = "vkCmdDraw: primitive id staging does not fit the fragment "
                 "input record";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (fi.has_point_coord &&
        (fi.point_coord_offset < 32 || (fi.point_coord_offset % 4) != 0 ||
         fi.point_coord_offset + 16u > frag_stride)) {
        *error = "vkCmdDraw: point coordinate staging does not fit the "
                 "fragment input record";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (fi.has_layer_input &&
        (fi.layer_input_offset < 32 || (fi.layer_input_offset % 4) != 0 ||
         fi.layer_input_offset + 16u > frag_stride)) {
        *error = "vkCmdDraw: Layer input staging does not fit the fragment "
                 "input record";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // G6.2d: the host rasterizer consumes the same derivative offsets the RTL
    // rasterizer emits. The supported set is the first two non-flat inputs,
    // matching the RTL staging ABI; anything else fails loudly.
    const uint32_t max_loc = frag_locs.empty() ? 0 : frag_locs.back();
    const uint32_t deriv_base = 32u + 16u * (frag_locs.empty() ? 0 : max_loc + 1);
    cfg.varying_deriv_offsets.assign(frag_locs.size(), 0u);
    if (fi.has_derivatives) {
        // G6.5i: derivatives are supported at 1x and 4x/8x MSAA and for
        // centroid-qualified inputs (the unqualified interpolation plane).
        std::vector<uint32_t> deriv_locs;
        for (uint32_t loc : frag_locs) {
            if (std::find(fi.flat_input_locations.begin(),
                          fi.flat_input_locations.end(),
                          loc) == fi.flat_input_locations.end() &&
                deriv_locs.size() < 2)
                deriv_locs.push_back(loc);
        }
        for (uint32_t loc : fi.derivative_input_locations) {
            if (std::find(deriv_locs.begin(), deriv_locs.end(), loc) ==
                deriv_locs.end()) {
                *error = "vkCmdDraw: dFdx/dFdy/fwidth of fragment input "
                         "location " +
                         std::to_string(loc) +
                         " is not supported: only the first two "
                         "smooth/noperspective inputs carry derivatives "
                         "(the host interpolates up to four locations)";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (frag_stride <
            deriv_base + 32u * (frag_locs.empty() ? 0 : max_loc + 1)) {
            *error = "vkCmdDraw: derivative staging does not fit the "
                     "fragment input record";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (size_t li = 0; li < frag_locs.size(); ++li) {
            if (std::find(fi.derivative_input_locations.begin(),
                          fi.derivative_input_locations.end(),
                          frag_locs[li]) !=
                fi.derivative_input_locations.end())
                cfg.varying_deriv_offsets[li] = deriv_base + 32 * frag_locs[li];
        }
    }
    std::vector<uint8_t> fragments;
    std::vector<aurora::RasterSampleInfo> sample_info;
    sample_info.reserve(cfg.samples >= 4 ? 4096u : 0u);
    aurora::RasterStats stats;
    if (!aurora::rasterize_triangle_list(rverts, static_cast<uint32_t>(
                                                     rverts.size()),
                                         varying_offsets, cfg,
                                         frag_stride, &fragments,
                                         &sample_info,
                                         &stats, &err)) {
        *error = "rasterizer: " + err;
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    uint8_t* depth_pixels_base = nullptr;
    if (depth_image) {
        depth_pixels_base = image_pixels(device, depth_image, &err);
        if (!depth_pixels_base) {
            *error = "depth attachment: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
    }
    auto fragment_layer = [&](uint32_t i) -> uint32_t {
        if (vi.has_layer && i < sample_info.size())
            return static_cast<uint32_t>(sample_info[i].layer);
        return cmd.view_index;
    };
    auto layer_byte_offset = [&](VkImageView_T* view, VkImage_T* image,
                                 uint32_t layer) -> uint64_t {
        return view ? image_view_layer_offset(view, layer)
                    : image_subresource_offset(image, layer, 0);
    };
    auto depth_ptr_for_layer = [&](uint32_t layer) -> uint8_t* {
        if (!depth_image || !depth_pixels_base) return nullptr;
        return depth_pixels_base +
               layer_byte_offset(target.depth_view, depth_image, layer);
    };
    uint32_t depth_bounds_min_raw = 0;
    uint32_t depth_bounds_max_raw = 0;
    depth_bounds_raw_range(depth_format, true,
                           p->graphics.depth_bounds_min,
                           p->graphics.depth_bounds_max,
                           &depth_bounds_min_raw, &depth_bounds_max_raw);
    // host_rop_1x indexes per-target blend state by colour target order;
    // remap subpass slot-indexed state when VK_ATTACHMENT_UNUSED slots shift
    // active output locations.
    GraphicsPipelineState host_gfx = p->graphics;
    bool gfx_slot_remap = false;
    for (uint32_t t = 0; t < color_count; ++t)
        if (color_slot(t) != t) gfx_slot_remap = true;
    if (gfx_slot_remap) {
        auto remap_required = [&](const auto& src, const auto& def,
                                  auto* dst) {
            dst->clear();
            for (uint32_t t = 0; t < color_count; ++t) {
                const uint32_t slot = color_slot(t);
                dst->push_back(slot < src.size() ? src[slot] : def);
            }
        };
        remap_required(p->graphics.color_write_masks,
                       static_cast<VkColorComponentFlags>(0xF),
                       &host_gfx.color_write_masks);
        remap_required(p->graphics.blend_enables, false,
                       &host_gfx.blend_enables);
        remap_required(p->graphics.blend_modes, uint32_t(0),
                       &host_gfx.blend_modes);
        remap_required(p->graphics.blend_generic, false,
                       &host_gfx.blend_generic);
        remap_required(p->graphics.blend_attachments,
                       VkPipelineColorBlendAttachmentState{},
                       &host_gfx.blend_attachments);
    }
    auto fragment_bias_units = [&](uint32_t fi) -> int32_t {
        double slope_m = 0.0;
        if (fi < sample_info.size())
            slope_m = static_cast<double>(sample_info[fi].depth_slope);
        return effective_depth_bias_units(
            p->graphics.depth_bias_constant, p->graphics.depth_bias_clamp,
            depth_format, p->graphics.depth_bias_slope, slope_m,
            p->graphics.depth_bias_representation, p->graphics.depth_bias_exact);
    };

    // SPIR-V EarlyFragmentTests: depth bounds/stencil/depth tests, attachment
    // writes and occlusion sample counting execute before fragment shading.
    // Compacting the surviving records here means the shader (including its
    // storage/atomic side effects) only runs for fragments that pass the
    // early tests, while early depth/stencil writes and query counts still
    // happen even if the shader later discards or alpha-to-coverage removes
    // the fragment.  FragDepth writes have no effect on these early tests.
    if (fi.early_fragment_tests && stats.fragments != 0) {
        std::vector<VkImage_T*> early_colors;
        std::vector<uint8_t*> early_color_pixels;
        std::vector<uint32_t> early_color_formats;
        std::vector<uint32_t> early_blend_modes;
        std::vector<VkColorComponentFlags> early_write_masks;
        std::vector<uint32_t> early_words;
        std::vector<float> early_color_f32;
        const VkStencilOpState& early_st = p->graphics.stencil;
        auto early_sample_passes = [&](uint32_t x, uint32_t y, float depth,
                                       uint32_t sample_index,
                                       uint32_t sample_count,
                                       int32_t bias_units,
                                       uint8_t* depth_bytes) -> bool {
            // Rasterized viewport depth saturates into the bounded 24-bit
            // storage domain [0,1] (a permitted poison resolution for
            // fixed-point attachments; the bounded D32 contract stores the
            // same 24-bit domain), matching the RTL rasterizer.
            if (!(depth >= 0.0f)) depth = 0.0f;
            if (depth > 1.0f) depth = 1.0f;
            return host_rop_1x(
                early_colors, early_color_pixels, early_color_formats,
                early_blend_modes, early_write_masks, early_words,
                early_words, early_color_f32, depth_image, depth_format,
                effective_depth_test, effective_depth_write, depth_func,
                effective_depth_bounds, depth_bounds_min_raw,
                depth_bounds_max_raw, bias_units, effective_stencil,
                static_cast<uint32_t>(early_st.compareOp),
                early_st.reference, early_st.compareMask,
                early_st.writeMask,
                static_cast<uint32_t>(early_st.failOp),
                static_cast<uint32_t>(early_st.depthFailOp),
                static_cast<uint32_t>(early_st.passOp), x, y, depth,
                depth_bytes, &host_gfx,
                0, 0, sample_index, sample_count, &target.color_formats,
                &color_row_pitches, depth_row_pitch);
        };
        std::vector<uint8_t> kept_fragments;
        std::vector<aurora::RasterSampleInfo> kept_samples;
        kept_fragments.reserve(fragments.size());
        kept_samples.reserve(sample_info.size());
        const uint32_t early_frag_count = stats.fragments;
        for (uint32_t i = 0; i < early_frag_count; ++i) {
            const uint8_t* rec =
                fragments.data() + static_cast<size_t>(i) * frag_stride;
            uint32_t x = 0, y = 0;
            std::memcpy(&x, rec + 0, 4);
            std::memcpy(&y, rec + 4, 4);
            if (x >= target.width || y >= target.height) continue;
            if (i >= sample_info.size()) {
                *error = "early fragment tests: missing coverage metadata "
                         "for fragment " +
                         std::to_string(i);
                return VK_ERROR_DEVICE_LOST;
            }
            const int32_t bias_units = fragment_bias_units(i);
            uint8_t* frag_depth_bytes =
                depth_ptr_for_layer(fragment_layer(i));
            if (target.samples == 1) {
                if ((p->graphics.sample_mask & 1u) == 0) continue;
                float depth = 0.0f;
                std::memcpy(&depth, rec + 8, 4);
                if (!early_sample_passes(x, y, depth, 0, 1, bias_units,
                                         frag_depth_bytes))
                    continue;
                if (query_active) ++query_count;
                kept_samples.push_back(sample_info[i]);
                kept_fragments.insert(kept_fragments.end(), rec,
                                      rec + frag_stride);
            } else {
                uint32_t coverage =
                    sample_info[i].coverage_mask & p->graphics.sample_mask;
                uint32_t pass_mask = 0;
                for (uint32_t s = 0; s < target.samples; ++s) {
                    if ((coverage & (1u << s)) == 0) continue;
                    if (!early_sample_passes(x, y, sample_info[i].depth[s],
                                             s, target.samples, bias_units,
                                             frag_depth_bytes))
                        continue;
                    pass_mask |= 1u << s;
                    if (query_active) ++query_count;
                }
                if (pass_mask == 0) continue;
                aurora::RasterSampleInfo kept = sample_info[i];
                kept.coverage_mask = pass_mask;
                kept_samples.push_back(kept);
                kept_fragments.insert(kept_fragments.end(), rec,
                                      rec + frag_stride);
            }
        }
        fragments.swap(kept_fragments);
        sample_info.swap(kept_samples);
        stats.fragments = frag_stride == 0
                              ? 0
                              : static_cast<uint32_t>(fragments.size() /
                                                      frag_stride);
    }

    // ---- fragment stage on RefBackend ----
    if (stats.fragments != 0) {
        const uint32_t fblock = p->fragment_kernel.launch.block[0]
                                    ? p->fragment_kernel.launch.block[0]
                                    : 64;
        const uint32_t fpad =
            ((stats.fragments + fblock - 1) / fblock) * fblock;
        std::vector<uint8_t> fin(static_cast<size_t>(fpad) * frag_stride, 0);
        std::memcpy(fin.data(), fragments.data(), fragments.size());
        for (uint32_t fi_idx = 0; fi_idx < stats.fragments; ++fi_idx) {
            if (fi.has_layer_input) {
                const int32_t layer =
                    static_cast<int32_t>(fragment_layer(fi_idx));
                std::memcpy(fin.data() +
                                static_cast<size_t>(fi_idx) * frag_stride +
                                fi.layer_input_offset,
                            &layer, 4);
            }
            const int32_t bias_units = fragment_bias_units(fi_idx);
            const double bias_norm =
                normalized_depth_bias(bias_units, depth_format);
            if (bias_norm == 0.0) continue;
            uint8_t* frec =
                fin.data() + static_cast<size_t>(fi_idx) * frag_stride;
            float d = 0.0f;
            std::memcpy(&d, frec + 8, 4);
            d = static_cast<float>(d + bias_norm);
            if (!(d >= 0.0f)) d = 0.0f;
            if (d > 1.0f) d = 1.0f;
            std::memcpy(frec + 8, &d, 4);
        }
        ScratchAllocation fstaging, color_out;
        if (!fstaging.alloc(&device->memory, fin.size(), &err)) {
            *error = "fragment input staging: " + err;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        if (!device->memory.write(fstaging.base, fin.data(), fin.size(), &err)) {
            *error = "fragment input staging: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        const uint32_t frag_out_stride = fi.output_stride ? fi.output_stride
                                                          : 16;
        if (fi.has_stencil_ref &&
            fi.stencil_ref_offset + 4u > frag_out_stride) {
            *error = "fragment output staging: FragStencilRefEXT slot does "
                     "not fit the fragment output record";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const size_t color_bytes =
            static_cast<size_t>(fpad) * frag_out_stride;
        if (!color_out.alloc(&device->memory, color_bytes, &err)) {
            *error = "fragment output staging: " + err;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        vr = launch_graphics_kernel(device, cmd, p, p->fragment_kernel, fpad,
                                    fstaging.base, frag_stride, color_out.base,
                                    frag_out_stride, cmd.push,
                                    p->layout ? p->layout->push_size : 0,
                                    error, 0, 0, 0, 0, stats.fragments, 0,
                                    cmd.view_index);
        if (vr != VK_SUCCESS) return vr;
        std::vector<uint8_t> colors(color_bytes);
        if (!device->memory.read(color_out.base, colors.data(), color_bytes,
                                 &err)) {
            *error = "fragment output readback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        // ---- ROP: per-target blend/mask into the attachments ----------------
        const uint32_t width = target.width;
        const uint32_t height = target.height;
        const uint32_t samples = target.samples;
        for (uint32_t i = 0; i < stats.fragments; ++i) {
            const uint8_t* rec =
                fragments.data() + static_cast<size_t>(i) * frag_stride;
            uint32_t x = 0, y = 0;
            std::memcpy(&x, rec + 0, 4);
            std::memcpy(&y, rec + 4, 4);
            if (x >= width || y >= height) continue;
            const uint8_t* out_rec =
                colors.data() + static_cast<size_t>(i) * frag_out_stride;
            if (fi.has_discard) {
                uint32_t discarded = 0;
                std::memcpy(&discarded, out_rec + fi.discard_offset, 4);
                if (discarded != 0) continue;
            }
            uint32_t shader_sample_mask = 0xFFFFFFFFu;
            if (fi.has_sample_mask) {
                std::memcpy(&shader_sample_mask,
                            out_rec + fi.sample_mask_offset, 4);
            }
            if (samples == 1) {
                if (fi.has_sample_mask && (shader_sample_mask & 1u) == 0)
                    continue;
                float depth = 0.0f;
                if (!fi.early_fragment_tests) {
                    std::memcpy(&depth, rec + 8, 4);
                    if (fi.has_frag_depth) {
                        std::memcpy(&depth,
                                    out_rec + fi.frag_depth_offset, 4);
                        if (!clamp_frag_depth_value(device, p->graphics, vp,
                                                    &depth))
                            continue;
                    } else {
                        // Rasterized viewport depth saturates to the bounded
                        // 24-bit [0,1] storage domain on both backends.
                        if (!(depth >= 0.0f)) depth = 0.0f;
                        if (depth > 1.0f) depth = 1.0f;
                    }
                }
                std::vector<uint8_t*> color_ptrs;
                std::vector<uint32_t> word0s(color_count, 0);
                std::vector<uint32_t> word1s(color_count, 0);
                std::vector<float> color_f32(color_count * 4, 0.0f);
                std::vector<uint32_t> bmodes(color_count, 0);
                std::vector<VkColorComponentFlags> masks(color_count, 0xF);
                for (uint32_t t = 0; t < color_count; ++t) {
                    uint8_t* cbase =
                        image_pixels(device, target.colors[t], &err);
                    if (!cbase) {
                        *error = "ROP: colour attachment " + std::to_string(t) +
                                 ": " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                    const uint32_t clayer = fragment_layer(i);
                    const uint64_t clayer_off =
                        layer_byte_offset(target.color_views[t],
                                          target.colors[t], clayer);
                    color_ptrs.push_back(cbase + clayer_off);
                    const uint32_t slot = color_slot(t);
                    float c[4] = {0, 0, 0, 0};
                    std::memcpy(c, out_rec + 16ull * slot, 16);
                    std::memcpy(color_f32.data() + 4 * t, c, 16);
                    pack_color_source(color_fmt(t), c,
                                      &word0s[t], &word1s[t]);
                    if (color_bgra_swap(t))
                        word0s[t] =
                            aurora_icd_alias::swap_rb_word(word0s[t]);
                    bmodes[t] = slot < p->graphics.blend_enables.size() &&
                                        p->graphics.blend_enables[slot]
                                    ? p->graphics.blend_modes[slot]
                                    : 0;
                    if (slot < p->graphics.color_write_masks.size())
                        masks[t] = p->graphics.color_write_masks[slot];
                    if (color_bgra_swap(t))
                        masks[t] =
                            aurora_icd_alias::swap_rb_mask(masks[t]);
                }
                uint32_t src1_word0 = 0, src1_word1 = 0;
                if (fi.has_dual_source && color_count > 0) {
                    float c1[4] = {0, 0, 0, 0};
                    std::memcpy(c1, out_rec + fi.dual_source_offset, 16);
                    pack_color_source(color_fmt(0), c1,
                                      &src1_word0, &src1_word1);
                    if (color_bgra_swap(0))
                        src1_word0 =
                            aurora_icd_alias::swap_rb_word(src1_word0);
                }
                const VkStencilOpState& st = p->graphics.stencil;
                const bool late = !fi.early_fragment_tests;
                uint32_t stencil_ref = st.reference;
                if (late && fi.has_stencil_ref) {
                    std::memcpy(&stencil_ref,
                                out_rec + fi.stencil_ref_offset, 4);
                    stencil_ref &= 0xFFu;
                }
                const bool frag_depth_late =
                    fi.has_frag_depth && !fi.early_fragment_tests;
                const int32_t frag_bias_units =
                    (depth_clamp_zero_one_enabled(device) && frag_depth_late)
                        ? 0
                        : fragment_bias_units(i);
                const bool passed = host_rop_1x(
                    target.colors, color_ptrs, color_formats, bmodes, masks,
                    word0s, word1s, color_f32,
                    late ? depth_image : nullptr, depth_format,
                    late && effective_depth_test,
                    late && effective_depth_write, depth_func,
                    late && effective_depth_bounds,
                    depth_bounds_min_raw, depth_bounds_max_raw,
                    frag_bias_units, late && effective_stencil,
                    static_cast<uint32_t>(st.compareOp), stencil_ref,
                    st.compareMask, st.writeMask,
                    static_cast<uint32_t>(st.failOp),
                    static_cast<uint32_t>(st.depthFailOp),
                    static_cast<uint32_t>(st.passOp), x, y, depth,
                    depth_ptr_for_layer(fragment_layer(i)), &host_gfx,
                    src1_word0, src1_word1, 0, 1, &target.color_formats,
                    &color_row_pitches, depth_row_pitch);
                if (passed && !fi.early_fragment_tests) ++query_count;
            } else {
                if (i >= sample_info.size()) {
                    *error = "ROP: missing per-sample coverage for fragment " +
                             std::to_string(i);
                    return VK_ERROR_DEVICE_LOST;
                }
                const aurora::RasterSampleInfo& info = sample_info[i];
                uint32_t coverage =
                    info.coverage_mask & p->graphics.sample_mask;
                if (fi.has_sample_mask)
                    coverage &= shader_sample_mask;
                if (p->graphics.alpha_to_coverage) {
                    // Target 0's source alpha (in its storage format) drives
                    // coverage for every active target; target-1..3 alpha is
                    // not consulted.
                    float c0[4] = {0, 0, 0, 0};
                    std::memcpy(c0, out_rec, 16);
                    uint32_t aw0 = 0, aw1 = 0;
                    pack_color_source(color_fmt(0), c0,
                                      &aw0, &aw1);
                    coverage &= alpha_to_coverage_mask(
                        aw0, aw1, color_formats[0], samples);
                }
                if (coverage == 0) continue;
                // Precompute every target's source word, blend and mask once
                // per fragment; the same depth decision applies to all
                // targets and each sample is blended independently.
                std::vector<uint8_t*> sample_color_ptrs(color_count, nullptr);
                std::vector<uint32_t> src_words(color_count, 0);
                std::vector<uint32_t> src_word1s(color_count, 0);
                std::vector<uint32_t> src1_words(color_count, 0);
                std::vector<uint32_t> src1_word1s(color_count, 0);
                std::vector<uint32_t> bmodes(color_count, 0);
                std::vector<VkColorComponentFlags> masks(color_count, 0xF);
                for (uint32_t t = 0; t < color_count; ++t) {
                    uint8_t* cp = image_pixels(device, target.colors[t], &err);
                    if (!cp) {
                        *error = "ROP: colour attachment " +
                                 std::to_string(t) + ": " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                    const uint64_t clayer_off =
                        layer_byte_offset(target.color_views[t],
                                          target.colors[t],
                                          fragment_layer(i));
                    cp += clayer_off;
                    sample_color_ptrs[t] = cp;
                    const uint32_t slot = color_slot(t);
                    float c[4] = {0, 0, 0, 0};
                    std::memcpy(c, out_rec + 16ull * slot, 16);
                    uint32_t w0 = 0, w1 = 0;
                    pack_color_source(color_fmt(t), c,
                                      &w0, &w1);
                    if (color_bgra_swap(t))
                        w0 = aurora_icd_alias::swap_rb_word(w0);
                    if (p->graphics.alpha_to_one)
                        apply_alpha_to_one(color_formats[t], &w0, &w1);
                    src_words[t] = w0;
                    src_word1s[t] = w1;
                    if (t == 0 && fi.has_dual_source) {
                        float c1[4] = {0, 0, 0, 0};
                        std::memcpy(c1, out_rec + fi.dual_source_offset, 16);
                        pack_color_source(color_fmt(0), c1,
                                          &src1_words[t], &src1_word1s[t]);
                        if (color_bgra_swap(0))
                            src1_words[t] = aurora_icd_alias::swap_rb_word(
                                src1_words[t]);
                    }
                    bmodes[t] = slot < p->graphics.blend_enables.size() &&
                                        p->graphics.blend_enables[slot]
                                    ? p->graphics.blend_modes[slot]
                                    : 0;
                    if (slot < p->graphics.color_write_masks.size())
                        masks[t] = p->graphics.color_write_masks[slot];
                    if (color_bgra_swap(t))
                        masks[t] =
                            aurora_icd_alias::swap_rb_mask(masks[t]);
                }
                const bool late = !fi.early_fragment_tests;
                uint8_t* const depth_bytes =
                    depth_ptr_for_layer(fragment_layer(i));
                const bool depth_active =
                    late && depth_bytes &&
                    (effective_depth_test || effective_depth_write);
                const bool stencil_active =
                    late && depth_bytes && effective_stencil;
                const VkStencilOpState& st_state = p->graphics.stencil;
                uint32_t stencil_ref = st_state.reference;
                if (late && fi.has_stencil_ref) {
                    std::memcpy(&stencil_ref,
                                out_rec + fi.stencil_ref_offset, 4);
                    stencil_ref &= 0xFFu;
                }
                const bool frag_depth_late =
                    fi.has_frag_depth && !fi.early_fragment_tests;
                const int32_t frag_bias_units =
                    (depth_clamp_zero_one_enabled(device) && frag_depth_late)
                        ? 0
                        : fragment_bias_units(i);
                for (uint32_t s = 0; s < samples; ++s) {
                    if ((coverage & (1u << s)) == 0) continue;
                    float depth = info.depth[s];
                    if (fi.has_frag_depth && !fi.early_fragment_tests)
                        std::memcpy(&depth, out_rec + fi.frag_depth_offset,
                                    4);
                    bool depth_ok = true;
                    bool stencil_ok = true;
                    uint32_t src_raw = 0, dst_raw = 0, packed_word = 0;
                    uint8_t stencil_val = 0;
                    size_t sample_byte = 0;
                    if (depth_bytes && (depth_active || stencil_active)) {
                        const size_t sample_bpp =
                            depth_format == 2 ? 8 : 4;
                        sample_byte =
                            static_cast<size_t>(y) * depth_row_pitch +
                            (static_cast<size_t>(x) * samples + s) *
                                sample_bpp;
                        if (depth_format == 0) {
                            float dst_float = 0.0f;
                            std::memcpy(&dst_float,
                                        depth_bytes + sample_byte, 4);
                            dst_raw = depth24_from_float(dst_float);
                        } else if (depth_format == 1) {
                            std::memcpy(&packed_word,
                                        depth_bytes + sample_byte, 4);
                            dst_raw = packed_word & 0xFFFFFFu;
                            stencil_val = static_cast<uint8_t>(
                                packed_word >> 24);
                        } else {
                            float dst_float = 0.0f;
                            std::memcpy(&dst_float,
                                        depth_bytes + sample_byte, 4);
                            dst_raw = depth32_from_float(dst_float);
                            stencil_val = depth_bytes[sample_byte + 4];
                        }
                    }
                    if (depth_active) {
                        // The same rule applies per sample: a shader
                        // FragDepth replacement uses the legacy clamp/drop
                        // contract when the zero-one feature is disabled and
                        // clamps to the depth clamp/zero-one range when enabled,
                        // while rasterized viewport depth saturates to the
                        // bounded 24-bit [0,1] storage domain.
                        if (fi.has_frag_depth && !fi.early_fragment_tests) {
                            if (!clamp_frag_depth_value(device, p->graphics,
                                                        vp, &depth))
                                continue;
                        } else {
                            if (!(depth >= 0.0f)) depth = 0.0f;
                            if (depth > 1.0f) depth = 1.0f;
                        }
                        if (depth_format == 2) {
                            src_raw = depth24_to_32(
                                depth24_from_float(depth));
                        } else {
                            src_raw = depth24_from_float(depth);
                        }
                        const uint32_t raw_max =
                            depth_format == 2 ? 0xFFFFFFFFu : 0xFFFFFFu;
                        int64_t biased = static_cast<int64_t>(src_raw) +
                                         frag_bias_units;
                        if (biased < 0) biased = 0;
                        if (biased > static_cast<int64_t>(raw_max))
                            biased = raw_max;
                        src_raw = static_cast<uint32_t>(biased);
                        if (effective_depth_bounds &&
                            (src_raw < depth_bounds_min_raw ||
                             src_raw > depth_bounds_max_raw))
                            depth_ok = false;
                        if (effective_depth_test &&
                            !host_depth_pass(depth_func, src_raw, dst_raw))
                            depth_ok = false;
                    }
                    if (stencil_active) {
                        stencil_ok = host_stencil_pass(
                            static_cast<uint32_t>(st_state.compareOp),
                            stencil_ref, st_state.compareMask, stencil_val);
                        const uint32_t op =
                            !stencil_ok ? static_cast<uint32_t>(st_state.failOp)
                            : (depth_ok
                                   ? static_cast<uint32_t>(st_state.passOp)
                                   : static_cast<uint32_t>(
                                         st_state.depthFailOp));
                        const uint8_t raw = host_stencil_apply(
                            op, stencil_ref, stencil_val);
                        const uint8_t merged = static_cast<uint8_t>(
                            (raw & st_state.writeMask) |
                            (stencil_val & ~st_state.writeMask));
                        if (depth_format == 1) {
                            packed_word = (packed_word & 0xFFFFFFu) |
                                          (static_cast<uint32_t>(merged)
                                           << 24);
                            std::memcpy(depth_bytes + sample_byte,
                                        &packed_word, 4);
                        } else if (depth_format == 2) {
                            depth_bytes[sample_byte + 4] = merged;
                        }
                    }
                    if (!(depth_ok && stencil_ok)) continue;
                    if (depth_bytes && depth_active &&
                        effective_depth_write) {
                        if (depth_format == 0) {
                            const float out_depth = depth_from_24(src_raw);
                            std::memcpy(depth_bytes + sample_byte,
                                        &out_depth, 4);
                        } else if (depth_format == 1) {
                            packed_word = (packed_word & 0xFF000000u) |
                                          (src_raw & 0xFFFFFFu);
                            std::memcpy(depth_bytes + sample_byte,
                                        &packed_word, 4);
                        } else {
                            const float out_depth = depth_from_32(src_raw);
                            std::memcpy(depth_bytes + sample_byte,
                                        &out_depth, 4);
                        }
                    }
                    // Occlusion query counts each covered sample that passes
                    // the depth/stencil test (MSAA 4x/8x).  Early fragment
                    // tests already performed this count before shading.
                    if (!fi.early_fragment_tests) ++query_count;
                    for (uint32_t t = 0; t < color_count; ++t) {
                        const uint32_t slot = color_slot(t);
                        VkImage_T* ci = target.colors[t];
                        const uint64_t bpp =
                            format_bytes_per_pixel(color_fmt(t));
                        uint8_t* cp =
                            sample_color_ptrs[t] +
                            static_cast<uint64_t>(y) *
                                (color_row_pitches[t] ? color_row_pitches[t]
                                                      : ci->row_pitch) +
                            (static_cast<uint64_t>(x) * samples + s) * bpp;
                        if (!masks[t]) continue;
                        if (color_formats[t] == 5 ||
                            color_formats[t] == 6 ||
                            (color_formats[t] >= 8 &&
                             color_formats[t] <= 33)) {
                            host_apply_ext_color(
                                color_formats[t], cp, src_words[t],
                                src_word1s[t],
                                reinterpret_cast<const float*>(
                                    out_rec + 16ull * slot),
                                bmodes[t], masks[t], &p->graphics, slot,
                                src1_words[t]);
                            continue;
                        }
                        if (is_narrow_color_attachment_format(
                                color_fmt(t))) {
                            host_store_narrow_color(color_fmt(t), cp,
                                                    src_words[t], masks[t]);
                            continue;
                        }
                        const bool logic_enable = p->graphics.logic_op_enable;
                        const bool generic_blend =
                            slot < p->graphics.blend_generic.size() &&
                            p->graphics.blend_generic[slot] &&
                            slot < p->graphics.blend_attachments.size();
                        if (color_formats[t] == 100) {
                            float srcf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            std::memcpy(srcf, out_rec + 16ull * slot, 16);
                            uint32_t sbits[4] = {0, 0, 0, 0};
                            std::memcpy(sbits, srcf, 16);
                            host_apply_table_color(
                                color_fmt(t), cp, srcf, sbits,
                                &p->graphics, slot, bmodes[t], masks[t],
                                nullptr);
                            continue;
                        }
                        if (color_formats[t] == 4) {
                            float srcf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            std::memcpy(srcf, out_rec + 16ull * t, 16);
                            float dstf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            std::memcpy(dstf, cp, 16);
                            for (int c = 0; c < 4; ++c)
                                if ((masks[t] >> c) & 1u) dstf[c] = srcf[c];
                            if (masks[t]) std::memcpy(cp, dstf, 16);
                            continue;
                        }
                        if (color_formats[t] == 3) {
                            uint32_t d0 = 0, d1 = 0, o0 = 0, o1 = 0;
                            std::memcpy(&d0, cp, 4);
                            std::memcpy(&d1, cp + 4, 4);
                            if (logic_enable) {
                                host_logic_apply_words16(
                                    p->graphics.logic_op, src_words[t],
                                    src_word1s[t], d0, d1, masks[t], &o0,
                                    &o1);
                            } else if (generic_blend) {
                                host_blend_generic_words16(
                                    src_words[t], src_word1s[t],
                                    src1_words[t], src1_word1s[t], d0, d1,
                                    p->graphics.blend_attachments[slot],
                                    p->graphics.blend_constants, masks[t],
                                    &o0, &o1);
                            } else {
                                host_blend_words16(src_words[t], src_word1s[t],
                                                   d0, d1, bmodes[t], masks[t],
                                                   &o0, &o1);
                            }
                            std::memcpy(cp, &o0, 4);
                            std::memcpy(cp + 4, &o1, 4);
                        } else if (color_formats[t] == 1) {
                            uint32_t dst_word = 0;
                            std::memcpy(&dst_word, cp, 4);
                            uint32_t out = 0;
                            if (logic_enable) {
                                out = host_logic_apply_word(
                                    1, p->graphics.logic_op, src_words[t],
                                    dst_word, masks[t]);
                            } else if (generic_blend) {
                                out = host_blend_generic_word10(
                                    src_words[t],
                                    slot == 0 ? src1_words[t] : 0, dst_word,
                                    p->graphics.blend_attachments[slot],
                                    p->graphics.blend_constants, masks[t]);
                            } else {
                                out = host_blend_word10(
                                    src_words[t], dst_word, bmodes[t],
                                    masks[t]);
                            }
                            std::memcpy(cp, &out, 4);
                        } else {
                            uint32_t dst_word = 0;
                            std::memcpy(&dst_word, cp, 4);
                            uint32_t out = 0;
                            if (logic_enable) {
                                out = host_logic_apply_word(
                                    color_formats[t], p->graphics.logic_op,
                                    src_words[t], dst_word, masks[t]);
                            } else if (generic_blend) {
                                host_blend_generic_word8(
                                    src_words[t],
                                    slot == 0 ? src1_words[t] : 0, dst_word,
                                    p->graphics.blend_attachments[slot],
                                    p->graphics.blend_constants, masks[t],
                                    color_formats[t] == 2, &out);
                            } else {
                                out = host_blend_word8(
                                    src_words[t], dst_word, bmodes[t],
                                    masks[t], color_formats[t] == 2);
                            }
                            std::memcpy(cp, &out, 4);
                        }
                    }
                }
            }
        }
    }
    if (query_active && query_count != 0) {
        uint64_t value = 0;
        std::string qerr;
        bool ok = device->memory.read(occ_slot->result_addr, &value,
                                      sizeof value, &qerr);
        if (ok) {
            value += query_count;
            ok = device->memory.write(occ_slot->result_addr, &value,
                                      sizeof value, &qerr);
        }
        if (!ok) {
            *error = "occlusion query counter update: " + qerr;
            return VK_ERROR_DEVICE_LOST;
        }
    }
    record_graphics_pipeline_stats(qstate, p, cmd, din, stats.fragments);
    return VK_SUCCESS;
}

// Core Vulkan 1.1 multiview broadcast: a draw in a subpass/dynamic rendering
// with viewMask executes once per set bit, with gl_ViewIndex set to the bit
// position and every attachment read/written in the layer for that view.
VkResult execute_draw(VkDevice_T* device, const Cmd& cmd,
                      QueryExecuteState* qstate, std::string* error) {
    uint32_t view_mask = 0;
    if (cmd.dynamic_rendering) {
        view_mask = cmd.view_mask;
    } else if (cmd.render_pass && cmd.subpass < cmd.render_pass->subpasses.size()) {
        view_mask = cmd.render_pass->subpasses[cmd.subpass].view_mask;
    } else {
        view_mask = cmd.view_mask;
    }
    if (view_mask != 0 && cmd.instance_count != 0 &&
        static_cast<uint64_t>(cmd.first_instance) +
                (cmd.instance_count - 1u) >
            kMaxMultiviewInstanceIndex) {
        *error = "vkCmdDraw: maximum instance index " +
                 std::to_string(static_cast<uint64_t>(cmd.first_instance) +
                                (cmd.instance_count - 1u)) +
                 " exceeds maxMultiviewInstanceIndex " +
                 std::to_string(kMaxMultiviewInstanceIndex);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (view_mask == 0) {
        Cmd c = cmd;
        c.view_index = 0;
        return execute_draw_view(device, c, qstate, error);
    }
    for (uint32_t v = 0; v < kMaxMultiviewViewCount; ++v) {
        if ((view_mask & (1u << v)) == 0) continue;
        Cmd c = cmd;
        c.view_index = v;
        VkResult r = execute_draw_view(device, c, qstate, error);
        if (r != VK_SUCCESS) return r;
    }
    return VK_SUCCESS;
}

// Core Vulkan 1.1 multiview attachment load/CLEAR semantics: an attachment's
// load operation applies per view, on the first subpass that uses that view's
// layer.  pending_* tracks the view bits whose layer still needs clearing and
// is consumed only for views present in the subpass view mask.
// VK_ATTACHMENT_LOAD_OP_NONE_EXT records no pending clear/load access, matching
// LOAD_OP_LOAD/DONT_CARE on this direct-attachment backend; STORE_OP_NONE_EXT
// performs no store pass (see the bounded direct-write contract in
// icd_command_execute.cpp).
VkResult clear_subpass_attachments(
    VkDevice_T* device, VkRenderPass_T* rp,
    const FramebufferViewSet& views, uint32_t fb_layers,
    uint32_t subpass_index, const std::vector<VkClearValue>& clear_values,
    const VkRect2D& area, std::vector<uint32_t>& pending,
    std::string* error) {
    const VkRenderSubpassDesc& sub = rp->subpasses[subpass_index];
    const uint32_t mask = rp->multiview ? sub.view_mask : 1u;
    const uint32_t layer_total = rp->multiview ? 1u : (fb_layers ? fb_layers : 1u);
    for (uint32_t a = 0; a < rp->attachments.size() && a < pending.size();
         ++a) {
        if (!attachment_used_by_subpass(sub, a, rp->attachments[a].roles))
            continue;
        uint32_t bits = mask & pending[a];
        if (!bits) continue;
        VkImageView_T* view =
            a < views.attachments.size() ? views.attachments[a] : nullptr;
        if (!view || !view->image) continue;
        VkImage_T* img = view->image;
        const VkAttachmentDescription& desc = rp->attachments[a].desc;
        const VkClearValue cv =
            a < clear_values.size() ? clear_values[a] : VkClearValue{};
        const bool depth_format = is_depth_image_format(desc.format);
        const bool clear_depth =
            depth_format && format_has_depth_aspect(desc.format) &&
            desc.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
        const bool clear_stencil =
            depth_format && format_has_stencil_aspect(desc.format) &&
            desc.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
        auto clear_one_layer = [&](uint32_t layer) -> VkResult {
            const bool full_area = rect_is_full_image(img, area);
            if (!depth_format) {
                const VkClearColorValue clear = cv.color;
                if (device->backend->rtl_graphics() && full_area) {
                    return execute_rtl_clear_color(device, img, clear, error,
                                                   layer, view->format, view);
                }
                return execute_clear_color_rect(device, img, clear, area,
                                                error, layer, view->format,
                                                view);
            }
            const float depth = cv.depthStencil.depth;
            const uint8_t stencil =
                static_cast<uint8_t>(cv.depthStencil.stencil);
            if (device->backend->rtl_graphics() && full_area) {
                return execute_rtl_clear_depth(device, img, depth, stencil,
                                               clear_depth, clear_stencil,
                                               error, layer, view->format,
                                               view);
            }
            return execute_clear_depth_rect(device, img, depth, stencil,
                                            clear_depth, clear_stencil, area,
                                            error, layer, view->format, view);
        };
        if (!rp->multiview) {
            for (uint32_t l = 0; l < layer_total; ++l) {
                VkResult r = clear_one_layer(view->base_array_layer + l);
                if (r != VK_SUCCESS) return r;
            }
        } else {
            while (bits) {
                const uint32_t view_index =
                    static_cast<uint32_t>(__builtin_ctz(bits));
                bits &= bits - 1;
                VkResult r =
                    clear_one_layer(view->base_array_layer + view_index);
                if (r != VK_SUCCESS) return r;
            }
        }
        pending[a] &= ~mask;
    }
    return VK_SUCCESS;
}

// Execute the fixed-function resolve operations of one subpass (colour
// resolve attachments and/or VkSubpassDescriptionDepthStencilResolve) at the
// point the subpass ends (vkCmdNextSubpass or vkCmdEndRenderPass).
VkResult resolve_subpass_attachments(
    VkDevice_T* device, VkRenderPass_T* rp, const FramebufferViewSet& views,
    uint32_t fb_layers, uint32_t subpass_index, const VkRect2D& area,
    std::string* error) {
    if (!rp || subpass_index >= rp->subpasses.size()) {
        *error = "resolve: invalid subpass";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkRenderSubpassDesc& sub = rp->subpasses[subpass_index];
    if (sub.has_resolves) {
        std::vector<VkImage_T*> srcs;
        std::vector<VkImage_T*> dsts;
        std::vector<VkImageView_T*> src_views;
        std::vector<VkImageView_T*> dst_views;
        std::vector<VkFormat> src_formats;
        std::vector<VkFormat> dst_formats;
        bool all_full = true;
        for (uint32_t i = 0; i < sub.colors.size(); ++i) {
            if (i >= sub.resolves.size()) continue;
            const VkAttachmentReference& rr = sub.resolves[i];
            const VkAttachmentReference& cr = sub.colors[i];
            if (rr.attachment == VK_ATTACHMENT_UNUSED) continue;
            if (cr.attachment == VK_ATTACHMENT_UNUSED) {
                *error = "render pass resolve: colour slot " +
                         std::to_string(i) + " is VK_ATTACHMENT_UNUSED";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (cr.attachment >= views.attachments.size() ||
                rr.attachment >= views.attachments.size() ||
                !views.attachments[cr.attachment] ||
                !views.attachments[rr.attachment] ||
                !views.attachments[cr.attachment]->image ||
                !views.attachments[rr.attachment]->image) {
                *error = "render pass resolve: invalid attachment view for "
                         "slots " + std::to_string(cr.attachment) + "/" +
                         std::to_string(rr.attachment);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkImageView_T* cv = views.attachments[cr.attachment];
            VkImageView_T* rv = views.attachments[rr.attachment];
            VkImage_T* src = cv->image;
            VkImage_T* dst = rv->image;
            if (image_sample_count(src) != 4 &&
                image_sample_count(src) != 8) {
                *error = "render pass resolve: colour source is not 4x/8x";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (image_sample_count(dst) != 1) {
                *error = "render pass resolve: resolve target is not 1x";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!rect_is_full_image(src, area) ||
                !rect_is_full_image(dst, area))
                all_full = false;
            srcs.push_back(src);
            dsts.push_back(dst);
            src_views.push_back(cv);
            dst_views.push_back(rv);
            src_formats.push_back(cv->format);
            dst_formats.push_back(rv->format);
        }
        if (!srcs.empty()) {
            const uint32_t resolve_mask =
                rp->multiview ? (sub.view_mask ? sub.view_mask : 1u) : 1u;
            // The multi-target RTL ROP resolve job carries one width/height
            // and sample count for all targets; fall back to per-target host
            // resolve when attachment extents or sample counts differ.
            bool rtl_full = all_full;
            const uint32_t rtl_samples = image_sample_count(srcs[0]);
            const uint32_t rtl_w = srcs[0]->info.extent.width;
            const uint32_t rtl_h = srcs[0]->info.extent.height;
            for (size_t i = 0; i < srcs.size() && rtl_full; ++i) {
                if (image_sample_count(srcs[i]) != rtl_samples ||
                    srcs[i]->info.extent.width != rtl_w ||
                    srcs[i]->info.extent.height != rtl_h ||
                    dsts[i]->info.extent.width != rtl_w ||
                    dsts[i]->info.extent.height != rtl_h)
                    rtl_full = false;
            }
            const uint32_t resolve_layers =
                rp->multiview ? 1u : (fb_layers ? fb_layers : 1u);
            if (device->backend->rtl_graphics() && rtl_full) {
                for (uint32_t li = 0; li < resolve_layers; ++li) {
                uint32_t bits = resolve_mask;
                while (bits) {
                    const uint32_t v =
                        static_cast<uint32_t>(__builtin_ctz(bits));
                    bits &= bits - 1;
                    const uint32_t layer_off = rp->multiview ? v : li;
                    std::vector<uint32_t> sl(srcs.size()), dl(dsts.size());
                    for (size_t i = 0; i < srcs.size(); ++i) {
                        sl[i] = src_views[i]->base_array_layer + layer_off;
                        dl[i] = dst_views[i]->base_array_layer + layer_off;
                    }
                    VkResult r = execute_rtl_resolve_color_job(
                        device, srcs, dsts, rtl_samples, error, &src_formats,
                        &dst_formats, sl, dl);
                    if (r != VK_SUCCESS) return r;
                }
                }
            } else {
                for (uint32_t li = 0; li < resolve_layers; ++li) {
                uint32_t bits = resolve_mask;
                while (bits) {
                    const uint32_t v =
                        static_cast<uint32_t>(__builtin_ctz(bits));
                    bits &= bits - 1;
                    const uint32_t layer_off = rp->multiview ? v : li;
                    for (size_t i = 0; i < srcs.size(); ++i) {
                        const uint32_t sl =
                            src_views[i]->base_array_layer + layer_off;
                        const uint32_t dl =
                            dst_views[i]->base_array_layer + layer_off;
                        VkResult r = execute_resolve_color_rect(
                            device, srcs[i], dsts[i], area, error,
                            src_formats[i], dst_formats[i], sl, dl);
                        if (r != VK_SUCCESS) return r;
                    }
                }
                }
            }
        }
    }
    if (sub.ds_resolve.enabled) {
        if (!sub.has_depth) {
            *error = "render pass depth/stencil resolve: no depth attachment";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint32_t sa = sub.depth.attachment;
        const uint32_t da = sub.ds_resolve.attachment.attachment;
        if (sa >= views.attachments.size() || da >= views.attachments.size() ||
            !views.attachments[sa] || !views.attachments[da] ||
            !views.attachments[sa]->image || !views.attachments[da]->image) {
            *error = "render pass depth/stencil resolve: invalid attachment "
                     "views";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint32_t ds_resolve_layers =
            rp->multiview ? 1u : (fb_layers ? fb_layers : 1u);
        const uint32_t ds_resolve_mask =
            rp->multiview ? (sub.view_mask ? sub.view_mask : 1u) : 1u;
        for (uint32_t li = 0; li < ds_resolve_layers; ++li) {
            uint32_t bits = ds_resolve_mask;
            while (bits) {
                const uint32_t v =
                    static_cast<uint32_t>(__builtin_ctz(bits));
                bits &= bits - 1;
                const uint32_t layer_off = rp->multiview ? v : li;
                VkResult r = execute_resolve_depth_stencil(
                    device, views.attachments[sa]->image,
                    views.attachments[da]->image,
                    sub.ds_resolve.depth_mode,
                    sub.ds_resolve.stencil_mode, area, error,
                    views.attachments[sa]->base_array_layer + layer_off,
                    views.attachments[da]->base_array_layer + layer_off);
                if (r != VK_SUCCESS) return r;
            }
        }
    }
    return VK_SUCCESS;
}


}  // namespace aurora_icd
