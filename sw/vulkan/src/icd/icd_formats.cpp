// Graphics subset format/layout helpers.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

namespace aurora_icd {

// ---------------------------------------------------------------------------
// Graphics subset format / layout helpers
// ---------------------------------------------------------------------------

bool is_srgb_image_format(VkFormat format) {
    return aurora::fmt::is_srgb_format(format);
}

// B8G8R8A8_UNORM is supported as an RGBA8 alias: image memory keeps the
// canonical R,G,B,A byte order used by the ROP/TEX/storage paths, and
// vkCmdCopyBufferToImage/vkCmdCopyImageToBuffer swap R/B on each row so the
// external buffer bytes stay in Vulkan's B,G,R,A order.  Commands that only
// consume/produce semantic colours (clear, render, resolve, sample, image-to-
// image copy/blit between matching BGRA8 images) need no extra swizzle.
// Directly mapped linear image memory therefore exposes the canonical internal
// RGBA8 bytes; use buffer<->image copies for the external BGRA8 order.
bool is_bgra8_image_format(VkFormat format) {
    return format == VK_FORMAT_B8G8R8A8_UNORM ||
           format == VK_FORMAT_B8G8R8A8_SRGB;
}

// YCbCr format helpers and conversion configuration live in
// src/icd/ycbcr_format.{hpp,cpp}; a per-image plane byte-size helper remains
// here because it depends on the ICD image object.
uint64_t ycbcr_plane_size(const VkImage_T* image, uint32_t plane) {
    return ycbcr_plane_bytes(image->info.format, image->info.extent.width,
                             image->info.extent.height, plane);
}

bool is_color_image_format(VkFormat format) {
    // All implemented colour image formats share the generic transfer/clear/
    // copy/blit path; attachment capability is carried by the format table.
    return aurora::fmt::is_implemented_color_format(format);
}

// Bounded 128-bit RGBA32F colour attachment: render-target clear/draw
// /copy/readback only on both the host RefBackend and the RTL ROP (format
// code 4). Sampled/storage/input-attachment/array/mip/MSAA/blend/resolve
// combinations stay loud rejections.
bool is_rgba32f_image_format(VkFormat format) {
    return format == VK_FORMAT_R32G32B32A32_SFLOAT;
}

// True for the mandatory colour formats that share the generic format path
// (all table entries).  Legacy/depth/compressed formats keep their dedicated
// helpers below.
bool is_table_color_format(VkFormat format) {
    const aurora::fmt::FormatDesc* d = aurora::fmt::find_format(format);
    return d && d->image_supported;
}

// G6.8: the ROP v2 colour formats a render pass / pipeline can select,
// including the bounded 128-bit RGBA32F target (format code 4).
bool is_color_attachment_format(VkFormat format) {
    if (aurora::fmt::has_color_attachment_feature(format)) return true;
    switch (format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8G8_UNORM:
            return true;
        default:
            return false;
    }
}

uint32_t fragment_format_components(VkFormat format) {
    const aurora::fmt::FormatDesc* d = aurora::fmt::find_format(format);
    if (!d) return 0;
    uint32_t n = 0;
    for (int c = 0; c < 4; ++c)
        if (d->component_bits[c] != 0) ++n;
    return n;
}

bool fragment_format_scalar(VkFormat format, aurora::StageScalar* out) {
    const aurora::fmt::FormatDesc* d = aurora::fmt::find_format(format);
    if (!d || !out) return false;
    switch (d->type) {
        case aurora::fmt::NumericType::UINT:
            *out = aurora::StageScalar::UInt32;
            return true;
        case aurora::fmt::NumericType::SINT:
            *out = aurora::StageScalar::SInt32;
            return true;
        case aurora::fmt::NumericType::UNORM:
        case aurora::fmt::NumericType::SNORM:
        case aurora::fmt::NumericType::USCALED:
        case aurora::fmt::NumericType::SSCALED:
        case aurora::fmt::NumericType::SRGB:
        case aurora::fmt::NumericType::SFLOAT:
        case aurora::fmt::NumericType::UFLOAT:
            *out = aurora::StageScalar::Float32;
            return true;
        default:
            return false;
    }
}

// Bounded 1x R8/R8G8 colour targets: linear 2D colour attachment role only
// (replace/write-mask, no blend/logic/MSAA/resolve). R8_UNORM keeps its
// existing sampled shadow/transfer role; mixing that role with attachment
// usage is rejected loudly.
bool is_narrow_color_attachment_format(VkFormat format) {
    return format == VK_FORMAT_R8_UNORM || format == VK_FORMAT_R8G8_UNORM;
}

bool is_numeric_color_format(VkFormat format) {
    return format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
           format == VK_FORMAT_R16G16B16A16_UNORM;
}

// G6.6d: block-compressed sampled formats. BC1/BC4 are 8-byte blocks; BC2,
// BC3 and BC5 are 16-byte blocks (two 8-byte halves).
uint32_t format_bytes_per_pixel(VkFormat format);  // defined below
bool depth_copy_aspect_layout(VkFormat fmt, VkImageAspectFlags aspect,
                              uint32_t* copy_bpp);  // defined below

bool is_bc_image_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC2_UNORM_BLOCK:
        case VK_FORMAT_BC2_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
            return true;
        default:
            return false;
    }
}

uint32_t bc_block_bytes(VkFormat format) {
    switch (format) {
        case VK_FORMAT_BC2_UNORM_BLOCK:
        case VK_FORMAT_BC2_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
            return 16;
        default:
            return 8;
    }
}

// G6.6h/G6.6r: bounded ASTC LDR 2D footprints (all 14 standard 2D
// footprints, UNORM and sRGB).
bool is_astc_image_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
        case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
        case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
        case VK_FORMAT_ASTC_5x4_UNORM_BLOCK:
        case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:
        case VK_FORMAT_ASTC_5x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_6x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x6_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x8_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x8_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x10_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x10_SRGB_BLOCK:
        case VK_FORMAT_ASTC_12x10_UNORM_BLOCK:
        case VK_FORMAT_ASTC_12x10_SRGB_BLOCK:
        case VK_FORMAT_ASTC_12x12_UNORM_BLOCK:
        case VK_FORMAT_ASTC_12x12_SRGB_BLOCK:
            return true;
        default:
            return false;
    }
}

// G6.6r.6/Batch14 X1: the 14 standard 2D ASTC HDR `*_SFLOAT_BLOCK` Vulkan
// formats map 1:1 onto the bounded internal RGBA16F descriptor format IDs
// 64..77.  They are sampled/transfer-only 2D single-mip nearest formats.
bool is_astc_hdr_image_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_6x6_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_8x8_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_5x4_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_5x5_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_6x5_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_8x5_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_8x6_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_10x5_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_10x6_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_10x8_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_10x10_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_12x10_SFLOAT_BLOCK:
        case VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK:
            return true;
        default:
            return false;
    }
}

uint32_t astc_hdr_internal_format(VkFormat format) {
    switch (format) {
        case VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK: return 64;
        case VK_FORMAT_ASTC_6x6_SFLOAT_BLOCK: return 65;
        case VK_FORMAT_ASTC_8x8_SFLOAT_BLOCK: return 66;
        case VK_FORMAT_ASTC_5x4_SFLOAT_BLOCK: return 67;
        case VK_FORMAT_ASTC_5x5_SFLOAT_BLOCK: return 68;
        case VK_FORMAT_ASTC_6x5_SFLOAT_BLOCK: return 69;
        case VK_FORMAT_ASTC_8x5_SFLOAT_BLOCK: return 70;
        case VK_FORMAT_ASTC_8x6_SFLOAT_BLOCK: return 71;
        case VK_FORMAT_ASTC_10x5_SFLOAT_BLOCK: return 72;
        case VK_FORMAT_ASTC_10x6_SFLOAT_BLOCK: return 73;
        case VK_FORMAT_ASTC_10x8_SFLOAT_BLOCK: return 74;
        case VK_FORMAT_ASTC_10x10_SFLOAT_BLOCK: return 75;
        case VK_FORMAT_ASTC_12x10_SFLOAT_BLOCK: return 76;
        case VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK: return 77;
        default: return 0;
    }
}

bool is_compressed_image_format(VkFormat format) {
    return is_bc_image_format(format) || is_astc_image_format(format) ||
           is_astc_hdr_image_format(format) ||
           is_ycbcr_packed_422_format(format);
}

void compressed_block_dims(VkFormat format, uint32_t* bw, uint32_t* bh) {
    if (is_ycbcr_packed_422_format(format)) {
        *bw = 2;
        *bh = 1;
        return;
    }
    switch (format) {
        case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
        case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
        case VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK:
            *bw = 4; *bh = 4; return;
        case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
        case VK_FORMAT_ASTC_6x6_SFLOAT_BLOCK:
            *bw = 6; *bh = 6; return;
        case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x8_SFLOAT_BLOCK:
            *bw = 8; *bh = 8; return;
        case VK_FORMAT_ASTC_5x4_UNORM_BLOCK:
        case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:
        case VK_FORMAT_ASTC_5x4_SFLOAT_BLOCK:
            *bw = 5; *bh = 4; return;
        case VK_FORMAT_ASTC_5x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_5x5_SFLOAT_BLOCK:
            *bw = 5; *bh = 5; return;
        case VK_FORMAT_ASTC_6x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_6x5_SFLOAT_BLOCK:
            *bw = 6; *bh = 5; return;
        case VK_FORMAT_ASTC_8x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x5_SFLOAT_BLOCK:
            *bw = 8; *bh = 5; return;
        case VK_FORMAT_ASTC_8x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:
        case VK_FORMAT_ASTC_8x6_SFLOAT_BLOCK:
            *bw = 8; *bh = 6; return;
        case VK_FORMAT_ASTC_10x5_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x5_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x5_SFLOAT_BLOCK:
            *bw = 10; *bh = 5; return;
        case VK_FORMAT_ASTC_10x6_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x6_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x6_SFLOAT_BLOCK:
            *bw = 10; *bh = 6; return;
        case VK_FORMAT_ASTC_10x8_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x8_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x8_SFLOAT_BLOCK:
            *bw = 10; *bh = 8; return;
        case VK_FORMAT_ASTC_10x10_UNORM_BLOCK:
        case VK_FORMAT_ASTC_10x10_SRGB_BLOCK:
        case VK_FORMAT_ASTC_10x10_SFLOAT_BLOCK:
            *bw = 10; *bh = 10; return;
        case VK_FORMAT_ASTC_12x10_UNORM_BLOCK:
        case VK_FORMAT_ASTC_12x10_SRGB_BLOCK:
        case VK_FORMAT_ASTC_12x10_SFLOAT_BLOCK:
            *bw = 12; *bh = 10; return;
        case VK_FORMAT_ASTC_12x12_UNORM_BLOCK:
        case VK_FORMAT_ASTC_12x12_SRGB_BLOCK:
        case VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK:
            *bw = 12; *bh = 12; return;
        default:
            *bw = 4;
            *bh = 4;
            return;
    }
}

uint32_t compressed_block_bytes(VkFormat format) {
    if (is_ycbcr_packed_422_format(format))
        return 4u * ycbcr_bytes_per_sample(format);
    return (is_astc_image_format(format) ||
            is_astc_hdr_image_format(format))
               ? 16
               : bc_block_bytes(format);
}

// Texel block extent of a format: compressed formats have their footprint
// (e.g. 4x4x1 for BC, 5x4x1 for ASTC_5x4) and uncompressed formats are 1x1x1.
void format_texel_block_extent(VkFormat format, uint32_t* bw, uint32_t* bh,
                               uint32_t* bz) {
    uint32_t w = 1, h = 1;
    if (is_compressed_image_format(format))
        compressed_block_dims(format, &w, &h);
    if (bw) *bw = w;
    if (bh) *bh = h;
    if (bz) *bz = 1u;
}

// Texel block size in bytes (compressed block bytes or uncompressed texel
// bytes), used by size-compatible image copies and block-texel views.
uint32_t format_texel_block_bytes(VkFormat format) {
    if (is_compressed_image_format(format))
        return compressed_block_bytes(format);
    return format_bytes_per_pixel(format);
}

// Bytes on one storage row: pixels are packed 4-byte RGBA8, compressed rows
// hold ceil(width/block_w) blocks.
uint64_t format_row_bytes(VkFormat format, uint32_t width) {
    if (is_compressed_image_format(format)) {
        uint32_t bw = 4, bh = 4;
        compressed_block_dims(format, &bw, &bh);
        return static_cast<uint64_t>((width + bw - 1) / bw) *
               compressed_block_bytes(format);
    }
    return static_cast<uint64_t>(width) * format_bytes_per_pixel(format);
}

uint32_t format_row_count(VkFormat format, uint32_t height) {
    if (!is_compressed_image_format(format)) return height;
    uint32_t bw = 4, bh = 4;
    compressed_block_dims(format, &bw, &bh);
    return (height + bh - 1) / bh;
}

// Formats the float sampled-image path (TEX/TLD) accepts: UNORM and sRGB share
// the same 4-byte layout, only the decode differs; BC1..BC5 blocks decode to
// RGBA8 before filtering.  Integer RGBA8 formats are sampled through the
// companion usampler2D/isampler2D path below.
bool is_sampled_color_format(VkFormat format) {
    if (aurora::fmt::has_sampled_feature(format)) return true;
    return is_bc_image_format(format) || is_astc_image_format(format) ||
           is_astc_hdr_image_format(format);
}

// G6.6g: integer sampled formats.  The RTL/emulator TMU implements RGBA8
// UINT/SINT (nearest-only, raw 32-bit lanes); R8/RG8 integer formats are not
// expressible by the 4-bit RGBA8 TEX format encoding and stay rejected
// loudly.
bool is_integer_sampled_format(VkFormat format) {
    return aurora::fmt::is_integer_format(format) &&
           aurora::fmt::has_sampled_feature(format);
}

// Bounded multi-mip integer sampled-image slice: only the legacy RGBA8
// UINT/SINT descriptor encodings (including the A8B8G8R8 packed aliases that
// share them) have a packed mip ladder on both RefBackend and the RTL TMU.
// Other integer sampled formats stay single-mip and reject mips>1 loudly.
bool is_multimip_integer_sampled_format(VkFormat format) {
    return format == VK_FORMAT_R8G8B8A8_UINT ||
           format == VK_FORMAT_R8G8B8A8_SINT ||
           format == VK_FORMAT_A8B8G8R8_UINT_PACK32 ||
           format == VK_FORMAT_A8B8G8R8_SINT_PACK32;
}

// G5.xa/G5.xc/S6.1/Batch-14: bounded storage-image-only formats.
// R32_UINT/R32_SINT support load/store plus bounded integer image atomics;
// R32_SFLOAT, RGBA16F and packed RGBA16_UINT/SINT support load/store without
// image atomics; RGBA8_UINT/RGBA8_SINT (S6.1) support component unpack/pack
// load/store (dual-use: they keep their sampled integer-texture path when
// bound without STORAGE usage).  Storage usage is restricted to the
// storage/transfer path (no sampled texture, colour attachment or
// compressed/array/mip/MSAA use).
bool is_storage_r32_integer_format(VkFormat format) {
    return format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT;
}
bool is_storage_rgba16f_format(VkFormat format) {
    return format == VK_FORMAT_R16G16B16A16_SFLOAT;
}
bool is_storage_rgba8_integer_format(VkFormat format) {
    return format == VK_FORMAT_R8G8B8A8_UINT ||
           format == VK_FORMAT_R8G8B8A8_SINT;
}
bool is_storage_r8r16_format(VkFormat format) {
    return format == VK_FORMAT_R8_UINT || format == VK_FORMAT_R8_SINT ||
           format == VK_FORMAT_R16_UINT || format == VK_FORMAT_R16_SINT ||
           format == VK_FORMAT_R16_SFLOAT ||
           format == VK_FORMAT_R16G16_UINT ||
           format == VK_FORMAT_R16G16_SINT ||
           format == VK_FORMAT_R16G16_SFLOAT;
}
bool is_storage_only_format(VkFormat format) {
    // Every former storage-only format is part of the mandatory Vulkan 1.1
    // colour format table and now also supports its required sampled/blit/
    // attachment roles.  Keep the predicate for legacy call sites only when
    // the format has no color-table entry.
    return !aurora::fmt::find_format(format) &&
           (is_storage_r32_integer_format(format) ||
            is_storage_rgba16f_format(format) ||
            is_storage_rgba8_integer_format(format) ||
            is_storage_r8r16_format(format) ||
            format == VK_FORMAT_R32_SFLOAT ||
            format == VK_FORMAT_R16G16B16A16_UINT ||
            format == VK_FORMAT_R16G16B16A16_SINT);
}
// Formats accepted by the storage-image descriptor/shader path.  RGBA8
// UINT/SINT are dual-use: they remain sampled integer textures and also
// support bounded storage access.
bool is_storage_image_format(VkFormat format) {
    if (aurora::fmt::has_storage_image_feature(format)) return true;
    return format == VK_FORMAT_R8G8B8A8_UNORM ||
           format == VK_FORMAT_B8G8R8A8_UNORM ||
           format == VK_FORMAT_R8G8B8A8_UINT ||
           format == VK_FORMAT_R8G8B8A8_SINT ||
           is_storage_only_format(format);
}

// Bounded Vulkan texel-buffer format subset.  Uniform texel buffers
// (samplerBuffer/usamplerBuffer/isamplerBuffer) support the R32 formats, which
// the SPIR-V sampled type determines without a layout() format qualifier.
// Storage texel buffers (imageBuffer) support R32_SFLOAT/UINT/SINT,
// RGBA8_UNORM and RGBA16F, all reusing the existing storage-image LDG/STG/ATOM
// lowering and guarded descriptor contract.
bool is_uniform_texel_buffer_format(VkFormat format) {
    if (aurora::fmt::has_uniform_texel_feature(format)) return true;
    return format == VK_FORMAT_R32_SFLOAT ||
           format == VK_FORMAT_R32_UINT ||
           format == VK_FORMAT_R32_SINT;
}
bool is_storage_texel_buffer_format(VkFormat format) {
    if (aurora::fmt::has_storage_texel_feature(format)) return true;
    return format == VK_FORMAT_R32_SFLOAT ||
           format == VK_FORMAT_R32_UINT ||
           format == VK_FORMAT_R32_SINT ||
           format == VK_FORMAT_R8G8B8A8_UNORM ||
           format == VK_FORMAT_R16G16B16A16_SFLOAT;
}

// Batch-14 bounded storage-image layout rule: storage-only formats may only
// move among layouts meaningful for the storage/transfer path.
bool is_storage_image_layout(VkImageLayout layout) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_UNDEFINED:
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            return true;
        default:
            return false;
    }
}

// G6.6e shadow-sampled formats: one depth/R channel compared against a
// reference.  R8/R16 are colour-aspect, D16/D32 depth-aspect in Vulkan, but the
// TEX unit treats them uniformly as a 1/2/4-byte scalar.
bool is_shadow_sample_format(VkFormat format) {
    return format == VK_FORMAT_R8_UNORM || format == VK_FORMAT_R16_UNORM ||
           format == VK_FORMAT_D16_UNORM || format == VK_FORMAT_D32_SFLOAT;
}

// Formats that truthfully support VK_SAMPLER_REDUCTION_MODE_MIN/MAX: every
// sampled colour/compressed/integer/ASTC-HDR format whose sampling path takes
// the TMU 8-bit/raw value path (or nearest-only identity footprint).  Shadow
// depth/R8/R16 formats stay compare-only (Vulkan forbids compareEnable with
// MIN/MAX), so they do not advertise the min/max feature bit.
bool is_minmax_filter_format(VkFormat format) {
    if (is_shadow_sample_format(format)) return false;
    const aurora::fmt::FormatDesc* fd = aurora::fmt::find_format(format);
    if (fd && fd->image_supported)
        return (fd->optimal_features &
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT) != 0;
    return is_sampled_color_format(format) ||
           is_astc_hdr_image_format(format) ||
           is_integer_sampled_format(format);
}

// G6.6l/G6.6r.4: bounded 3D/volume sampled formats.  Supported are
// uncompressed RGBA8 UNORM/sRGB/UINT/SINT, the scalar shadow formats
// R8/R16/D16/D32 and bounded 2D-slice ASTC volumes using the standard 2D
// ASTC footprints (4x4..12x12 UNORM/sRGB).  BC volumes, non-standard ASTC
// footprints (internal descriptors 44..59), HDR-profile volumes and ASTC
// HDR *SFLOAT formats are rejected loudly.
bool is_volume_image_format(VkFormat format) {
    if (is_rgba10x6_format(format)) return false;  // 2D/array/cube single-mip only; no 3D/1D
    if (is_compressed_image_format(format))
        return is_astc_image_format(format) || is_bc_image_format(format);
    if (is_table_color_format(format)) return true;
    return format == VK_FORMAT_R8G8B8A8_UNORM ||
           format == VK_FORMAT_B8G8R8A8_UNORM ||
           format == VK_FORMAT_R8G8B8A8_SRGB ||
           format == VK_FORMAT_R8G8B8A8_UINT ||
           format == VK_FORMAT_R8G8B8A8_SINT ||
           is_shadow_sample_format(format);
}

// Bounded core 1D image subset: uncompressed linear sampled/transfer formats
// shared with 2D, the RGBA8 colour-attachment role and the bounded storage-
// image format matrix (1D/1D_ARRAY storage images mapped to height/layer
// count descriptors).  Block-compressed BC/ASTC, numeric colour,
// depth/stencil-attachment and narrow R8/R8G8 colour-attachment formats are
// rejected loudly for 1D.
bool is_1d_image_format(VkFormat format) {
    if (is_rgba10x6_format(format)) return false;  // 2D/array/cube single-mip only; no 3D/1D
    if (is_table_color_format(format)) return true;
    return format == VK_FORMAT_R8G8B8A8_UNORM ||
           format == VK_FORMAT_B8G8R8A8_UNORM ||
           format == VK_FORMAT_R8G8B8A8_SRGB ||
           format == VK_FORMAT_R8G8B8A8_UINT ||
           format == VK_FORMAT_R8G8B8A8_SINT ||
           is_shadow_sample_format(format) ||
           is_storage_image_format(format);
}

bool is_supported_image_usage(VkFormat format, VkImageUsageFlags usage);

bool is_supported_1d_image_usage(VkFormat format, VkImageUsageFlags usage) {
    if (!is_1d_image_format(format) || usage == 0) return false;
    if (is_table_color_format(format))
        return is_supported_image_usage(format, usage);
    // Storage role: the same bounded format matrix as 2D storage images,
    // restricted to STORAGE + transfer (no sampling/attachment mixing).  For
    // 1D this also admits the storage-only formats (R32*, RGBA16*, R8/R16/
    // RG16*) that are rejected without STORAGE usage below.
    if ((usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) {
        if (!is_storage_image_format(format)) return false;
        const VkImageUsageFlags storage_allowed =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        return (usage & ~storage_allowed) == 0;
    }
    // Storage-only formats are valid 1D images only in the STORAGE role;
    // transfer-only/sampled use stays rejected loudly (unlike 2D, where they
    // can act as copy endpoints).
    if (is_storage_only_format(format) && !is_integer_sampled_format(format))
        return false;
    const VkImageUsageFlags sampled_transfer =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags allowed =
        (format == VK_FORMAT_R8G8B8A8_UNORM ||
         format == VK_FORMAT_B8G8R8A8_UNORM ||
         format == VK_FORMAT_R8G8B8A8_SRGB)
            ? (sampled_transfer | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
            : sampled_transfer;
    return (usage & ~allowed) == 0;
}

// Depth/stencil attachment formats.  X8_D24_UNORM_PACK32 is depth-only and
// S8_UINT is stencil-only; both are 1x render-pass attachments on the host
// reference path (the RTL path rejects them loudly).  Combined D24S8/D32S8
// carry both aspects.
bool format_has_depth_aspect(VkFormat format) {
    const auto* di = aurora::depthfmt::info(format);
    return di && di->has_depth;
}

bool format_has_stencil_aspect(VkFormat format) {
    const auto* di = aurora::depthfmt::info(format);
    return di && di->has_stencil;
}

bool is_depth_image_format(VkFormat format) {
    return aurora::depthfmt::is_depth_stencil_format(format);
}

// D16_UNORM serves two bounded roles in this ICD: a DEPTH_STENCIL_ATTACHMENT
// image uses the Vulkan depth aspect and depth semantics (host RefBackend, 1x
// only), while a sampled/transfer-only D16 image keeps the existing shadow
// scalar path and its COLOR aspect (and also accepts the spec DEPTH aspect
// for transfer/copy/blit/clear operations).  Combined depth+sampled usage is
// rejected loudly by is_supported_image_usage.
bool format_uses_depth_aspect(VkFormat format, VkImageUsageFlags usage) {
    if (format == VK_FORMAT_D16_UNORM) {
        return (usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
    }
    return is_depth_image_format(format);
}

bool image_uses_depth_aspect(const VkImage_T* image) {
    if (!image) return false;
    return format_uses_depth_aspect(image->info.format, image->info.usage);
}

VkImageUsageFlags image_aspect_usage(const VkImage_T* image,
                                     VkImageAspectFlags aspect) {
    if (!image) return 0;
    if (!image->has_separate_stencil_usage) return image->info.usage;
    const bool stencil = (aspect & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    const bool other = (aspect & ~VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    if (stencil && !other) return image->stencil_usage;
    if (stencil && other)
        return image->info.usage & image->stencil_usage;
    return image->info.usage;
}

// Allowed view/barrier/copy aspects for an image. D16_UNORM depth-attachment
// images expose DEPTH, transfer-only shadow images accept both the legacy
// COLOR view aspect and the Vulkan DEPTH aspect; combined formats expose their
// present depth/stencil bits.
VkImageAspectFlags image_allowed_aspect_mask(const VkImage_T* image) {
    if (!image) return 0;
    const VkFormat format = image->info.format;
    if (is_ycbcr_planar_format(format)) {
        VkImageAspectFlags mask = VK_IMAGE_ASPECT_COLOR_BIT |
                                  VK_IMAGE_ASPECT_PLANE_0_BIT |
                                  VK_IMAGE_ASPECT_PLANE_1_BIT;
        if (is_ycbcr_3plane_format(format))
            mask |= VK_IMAGE_ASPECT_PLANE_2_BIT;
        return mask;
    }
    if (format == VK_FORMAT_D16_UNORM)
        // Depth-attachment D16 exposes the depth aspect; the shadow sampled/
        // transfer role keeps the colour aspect and also accepts the depth
        // aspect used by depth/stencil transfer and barrier ranges.
        return image_uses_depth_aspect(image)
                   ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT)
                   : static_cast<VkImageAspectFlags>(
                         VK_IMAGE_ASPECT_COLOR_BIT |
                         VK_IMAGE_ASPECT_DEPTH_BIT);
    if (!is_depth_image_format(format)) return VK_IMAGE_ASPECT_COLOR_BIT;
    const VkImageAspectFlags aspects =
        aurora::depthfmt::present_aspects(format);
    return aspects ? aspects
                   : static_cast<VkImageAspectFlags>(
                         VK_IMAGE_ASPECT_COLOR_BIT);
}

bool is_stencil_image_format(VkFormat format) {
    return format_has_stencil_aspect(format);
}

bool is_x8d24_format(VkFormat format) {
    return format == VK_FORMAT_X8_D24_UNORM_PACK32;
}

bool is_s8_uint_format(VkFormat format) {
    return format == VK_FORMAT_S8_UINT;
}

bool format_single_mip_for_usage(VkFormat format, VkImageUsageFlags usage) {
    if (is_rgba10x6_format(format))
        return true;  // bounded packed 10-bit RGBA stays single-mip
    if (is_rgba32f_image_format(format))
        return true;  // bounded RGBA32F render target stays single-mip
    if (is_shadow_sample_format(format)) {
        // R8/R16/D16/D32 shadow sampled/transfer images keep the packed mip
        // ladder; only the depth-attachment role is bounded to one mip.
        const bool depth_attachment_role =
            is_depth_image_format(format) &&
            (usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
        return depth_attachment_role;
    }
    const bool sampled = (usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0;
    const bool depth_attachment =
        is_depth_image_format(format) &&
        (usage & (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) != 0;
    if (is_depth_image_format(format)) return sampled || depth_attachment;
    if (is_integer_sampled_format(format)) {
        if (is_multimip_integer_sampled_format(format)) return false;
        return sampled;
    }
    if (is_numeric_color_format(format)) return sampled;
    return false;
}

// Storage bytes per pixel for the linear image layout the ICD uses. The ROP
// staging matches this layout for RGBA8/RGB10A2/sRGB (4) and RGBA16 (8);
// D24S8 is a packed u32 and D32S8 is depth float + stencil byte (8).
uint32_t format_bytes_per_pixel(VkFormat format) {
    if (const auto* di = aurora::depthfmt::info(format))
        return di->storage_bytes;
    // Multi-planar formats report their plane-0 texel size (1 or 2 bytes for
    // 8-bit vs 10/12/16-bit samples); explicit plane helpers carry the
    // 2-plane interleaved chroma size.
    if (is_ycbcr_packed_422_format(format))
        return 2u * ycbcr_bytes_per_sample(format);
    if (is_ycbcr_planar_format(format))
        return ycbcr_plane_bytes_per_pixel(format, 0);
    const uint32_t table_bpp = aurora::fmt::bytes_per_texel(format);
    if (table_bpp != 0) return table_bpp;
    switch (format) {
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return 8;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            return 16;
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_S8_UINT:
            return 1;
        case VK_FORMAT_R8G8_UNORM:
            return 2;
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT:
            return 2;
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
            return 4;
        case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
        case VK_FORMAT_G8_B8R8_2PLANE_422_UNORM:
        case VK_FORMAT_G8_B8R8_2PLANE_444_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM:
        case VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM:
            // Plane 0 texel size; multi-planar copies/layouts use the
            // explicit plane helpers instead of this generic value.
            return 1;
        default:
            return 4;
    }
}

// G6.3: early-Z is enabled by default for the supported 1x depth path. The
// environment switch exists only for A/B testing/diagnostics; it is not a
// Vulkan-visible feature toggle.
bool rtl_graphics_early_z() {
    const char* v = std::getenv("AURORA_VK_EARLY_Z");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// G6.3b: conservative 8x8 Hi-Z is on by default for the eligible early-Z
// path; AURORA_VK_HIZ=0 keeps the per-fragment early-Z A/B comparison.
bool rtl_graphics_hiz() {
    const char* v = std::getenv("AURORA_VK_HIZ");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// ROP v2 colour-format encoding shared by the host RefBackend and the RTL
// ROP (hw/src/main/scala/aurora/ROP.scala). Code 4 is the bounded 128-bit
// RGBA32F render target (raw IEEE-754 float bits, replace/write-mask at 1x).
bool rtl_color_format(VkFormat format, uint32_t* out) {
    switch (format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_UNORM:  // canonical RGBA8 storage
        case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
            *out = 0;
            return true;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            *out = 1;
            return true;
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
            *out = 2;
            return true;
        case VK_FORMAT_R16G16B16A16_UNORM:
            *out = 3;
            return true;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            *out = 4;
            return true;
        case VK_FORMAT_R8_UNORM:
            *out = 5;
            return true;
        case VK_FORMAT_R8G8_UNORM:
            *out = 6;
            return true;
        case VK_FORMAT_R5G6B5_UNORM_PACK16:
            *out = 8;
            return true;
        case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
            *out = 9;
            return true;
        case VK_FORMAT_R8_UINT:
            *out = 10;
            return true;
        case VK_FORMAT_R8_SINT:
            *out = 11;
            return true;
        case VK_FORMAT_R8G8_UINT:
            *out = 12;
            return true;
        case VK_FORMAT_R8G8_SINT:
            *out = 13;
            return true;
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_A8B8G8R8_UINT_PACK32:
            *out = 14;
            return true;
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_A8B8G8R8_SINT_PACK32:
            *out = 15;
            return true;
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            *out = 16;
            return true;
        case VK_FORMAT_R16_UINT:
            *out = 17;
            return true;
        case VK_FORMAT_R16_SINT:
            *out = 18;
            return true;
        case VK_FORMAT_R16_SFLOAT:
            *out = 19;
            return true;
        case VK_FORMAT_R16G16_UINT:
            *out = 20;
            return true;
        case VK_FORMAT_R16G16_SINT:
            *out = 21;
            return true;
        case VK_FORMAT_R16G16_SFLOAT:
            *out = 22;
            return true;
        case VK_FORMAT_R16G16B16A16_UINT:
            *out = 23;
            return true;
        case VK_FORMAT_R16G16B16A16_SINT:
            *out = 24;
            return true;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            *out = 25;
            return true;
        case VK_FORMAT_R32_UINT:
            *out = 26;
            return true;
        case VK_FORMAT_R32_SINT:
            *out = 27;
            return true;
        case VK_FORMAT_R32_SFLOAT:
            *out = 28;
            return true;
        case VK_FORMAT_R32G32_UINT:
            *out = 29;
            return true;
        case VK_FORMAT_R32G32_SINT:
            *out = 30;
            return true;
        case VK_FORMAT_R32G32_SFLOAT:
            *out = 31;
            return true;
        case VK_FORMAT_R32G32B32A32_UINT:
            *out = 32;
            return true;
        case VK_FORMAT_R32G32B32A32_SINT:
            *out = 33;
            return true;
        default:
            return false;
    }
}

// Host reference colour-format encoding: identical to the RTL ROP codes,
// including code 4 for the 128-bit RGBA32F attachment.
bool host_color_format(VkFormat format, uint32_t* out) {
    // Every mandatory ROP v2 colour format shares the exact extended format
    // code table with the RTL ROP (codes 0..6 legacy, 4 RGBA32F, 8..33 new).
    // The legacy table formats keep their byte-exact host implementations;
    // extended codes use the shared integer/raw contract.
    if (rtl_color_format(format, out)) {
        // The newer SFLOAT colour formats keep the host generic blend path
        // (float factor/op math); the RTL ROP uses their extended raw codes
        // for replace/write-mask and rejects float blending loudly.
        if (*out == 19 || *out == 22 || *out == 25 || *out == 28 ||
            *out == 31) {
            *out = 100;
        }
        return true;
    }
    if (aurora::fmt::has_color_attachment_feature(format)) {
        *out = 100;
        return true;
    }
    return false;
}

// RTL ROP depth-format encoding: D24 (legacy quantised D32 path), packed
// D24S8, D32 + separate u8 stencil, D16_UNORM (u16/pixel), X8_D24_UNORM_PACK32
// (u32/pixel, low 24 depth + ignored top byte) and S8_UINT stencil-only
// (u8/pixel at stencil_base). The first three keep their historical codes.
bool rtl_depth_format(VkFormat format, uint32_t* out) {
    switch (format) {
        case VK_FORMAT_D32_SFLOAT:
            *out = 0;
            return true;
        case VK_FORMAT_D24_UNORM_S8_UINT:
            *out = 1;
            return true;
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            *out = 2;
            return true;
        case VK_FORMAT_D16_UNORM:
            *out = 3;
            return true;
        case VK_FORMAT_X8_D24_UNORM_PACK32:
            *out = 4;
            return true;
        case VK_FORMAT_S8_UINT:
            *out = 5;
            return true;
        default:
            return false;
    }
}

// Host RefBackend depth encoding keeps its own historical code assignment:
// 0 D24 (float-staged), 1 packed D24S8/X8, 2 D32 + separate stencil, 3 S8,
// 4 D16.
bool host_depth_format(VkFormat format, uint32_t* out) {
    switch (format) {
        case VK_FORMAT_D32_SFLOAT:
            *out = 0;
            return true;
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
            *out = 1;
            return true;
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            *out = 2;
            return true;
        case VK_FORMAT_S8_UINT:
            *out = 3;
            return true;
        case VK_FORMAT_D16_UNORM:
            *out = 4;
            return true;
        default:
            return false;
    }
}

bool is_supported_image_format(VkFormat format) {
    if (is_table_color_format(format)) return true;
    return is_sampled_color_format(format) ||
           is_ycbcr_conversion_format(format) ||
           is_astc_hdr_image_format(format) ||
           is_integer_sampled_format(format) ||
           is_storage_only_format(format) ||
           is_numeric_color_format(format) || is_shadow_sample_format(format) ||
           is_narrow_color_attachment_format(format) ||
           is_rgba32f_image_format(format) ||
           is_depth_image_format(format);
}

bool is_supported_color_layout(VkImageLayout layout) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_UNDEFINED:
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
            return true;
        default:
            return false;
    }
}

// Combined depth/stencil layouts apply to both aspects of a depth/stencil
// image (and remain usable without VK_KHR_separate_depth_stencil_layouts).
bool is_combined_depth_layout(VkImageLayout layout) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_UNDEFINED:
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            return true;
        default:
            return false;
    }
}

// Aspect-specific layouts introduced with VK_KHR_separate_depth_stencil_layouts
// (promoted to Vulkan 1.2): only legal when the device enabled the feature.
bool is_depth_only_layout(VkImageLayout layout) {
    return layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL ||
           layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
}
bool is_stencil_only_layout(VkImageLayout layout) {
    return layout == VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL ||
           layout == VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL;
}

bool is_supported_depth_layout(VkImageLayout layout, bool separate) {
    return is_combined_depth_layout(layout) ||
           (separate && (is_depth_only_layout(layout) ||
                         is_stencil_only_layout(layout)));
}

// Depth/stencil image layout transitions may pass through the transfer
// layouts for aspect-aware buffer<->image copies/clears.
bool is_supported_depth_transfer_layout(VkImageLayout layout,
                                        bool separate) {
    return is_combined_depth_layout(layout) ||
           (separate && (is_depth_only_layout(layout) ||
                         is_stencil_only_layout(layout)));
}

// Validates that a layout is usable for the given depth/stencil aspect mask.
// Aspect-specific layouts require the matching single aspect in a barrier;
// combined layouts are valid for either or both aspects.
bool depth_layout_valid_for_aspects(VkImageLayout layout,
                                    VkImageAspectFlags aspects,
                                    bool separate) {
    if (is_combined_depth_layout(layout)) return true;
    if (!separate) return false;
    const bool has_depth = (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    const bool has_stencil = (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    if (is_depth_only_layout(layout)) return has_depth && !has_stencil;
    if (is_stencil_only_layout(layout)) return has_stencil && !has_depth;
    return false;
}

bool is_depth_aspect_layout(VkImageLayout layout, bool separate) {
    return is_combined_depth_layout(layout) ||
           (separate && is_depth_only_layout(layout));
}
bool is_stencil_aspect_layout(VkImageLayout layout, bool separate) {
    return is_combined_depth_layout(layout) ||
           (separate && is_stencil_only_layout(layout));
}

bool is_supported_image_layout(VkImageLayout layout) {
    return is_supported_color_layout(layout) ||
           is_supported_depth_layout(layout);
}


// G6.9g.4 bounded subpass-dependency validation.  The synchronous host/RTL
// render-pass path supports graphics stages that can take part in the bounded
// attachment flow (plus pipe-boundary stages and TRANSFER for copy/resolve
// interop) and attachment/transfer access bits; broad compute/geometry/
// tessellation/host stages and unknown flags are rejected loudly at
// vkCreateRenderPass(2).
bool is_supported_subpass_stage_mask(VkPipelineStageFlags mask) {
    const VkPipelineStageFlags supported =
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT |
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_TRANSFER_BIT |
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT |
        VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
    return (mask & ~supported) == 0;
}

bool is_supported_subpass_access_mask(VkAccessFlags mask) {
    const VkAccessFlags supported =
        VK_ACCESS_INPUT_ATTACHMENT_READ_BIT |
        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_TRANSFER_READ_BIT |
        VK_ACCESS_TRANSFER_WRITE_BIT |
        VK_ACCESS_MEMORY_READ_BIT |
        VK_ACCESS_MEMORY_WRITE_BIT;
    return (mask & ~supported) == 0;
}

// Framebuffer-space stages for the bounded Vulkan 1.0 self-dependency rule.
VkPipelineStageFlags framebuffer_space_stages() {
    return VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
}

bool validate_subpass_dependency(const VkSubpassDependency& d,
                                 uint32_t subpass_count, uint32_t index,
                                 const char* api, bool allow_view_local,
                                 std::string* error) {
    const bool src_external = d.srcSubpass == VK_SUBPASS_EXTERNAL;
    const bool dst_external = d.dstSubpass == VK_SUBPASS_EXTERNAL;
    const bool src_ok = src_external || d.srcSubpass < subpass_count;
    const bool dst_ok = dst_external || d.dstSubpass < subpass_count;
    if (!src_ok || !dst_ok) {
        *error = std::string(api) +
                 ": subpass dependency " + std::to_string(index) +
                 " refers to a missing subpass (src=" +
                 std::to_string(d.srcSubpass) + " dst=" +
                 std::to_string(d.dstSubpass) + ", count=" +
                 std::to_string(subpass_count) + ")";
        return false;
    }
    if (src_external && dst_external) {
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) +
                 " uses VK_SUBPASS_EXTERNAL for both source and destination";
        return false;
    }
    if (!src_external && !dst_external && d.srcSubpass > d.dstSubpass) {
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) + " goes backwards from subpass " +
                 std::to_string(d.srcSubpass) + " to " +
                 std::to_string(d.dstSubpass);
        return false;
    }
    // VK_DEPENDENCY_VIEW_LOCAL_BIT is valid only for a multiview render pass
    // (Vulkan 1.1 subpass dependencies apply per-view); the synchronous
    // backend executes views sequentially and satisfies both view-local and
    // view-global ordering.
    const VkDependencyFlags allowed_dep_flags =
        VK_DEPENDENCY_BY_REGION_BIT |
        (allow_view_local ? VK_DEPENDENCY_VIEW_LOCAL_BIT : 0);
    if (d.dependencyFlags & ~allowed_dep_flags) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "0x%x",
                      static_cast<unsigned>(d.dependencyFlags));
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) +
                 " uses unsupported dependencyFlags " + buf;
        return false;
    }
    if ((d.dependencyFlags & VK_DEPENDENCY_VIEW_LOCAL_BIT) != 0 &&
        (src_external || dst_external)) {
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) +
                 " uses VK_DEPENDENCY_VIEW_LOCAL_BIT with "
                 "VK_SUBPASS_EXTERNAL";
        return false;
    }
    if (d.srcStageMask == 0 || d.dstStageMask == 0) {
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) +
                 " has a zero source/destination stage mask";
        return false;
    }
    if (!is_supported_subpass_stage_mask(d.srcStageMask) ||
        !is_supported_subpass_stage_mask(d.dstStageMask)) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "0x%x -> 0x%x",
                      static_cast<unsigned>(d.srcStageMask),
                      static_cast<unsigned>(d.dstStageMask));
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) +
                 " uses unsupported stage masks " + buf;
        return false;
    }
    if (!is_supported_subpass_access_mask(d.srcAccessMask) ||
        !is_supported_subpass_access_mask(d.dstAccessMask)) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "0x%x -> 0x%x",
                      static_cast<unsigned>(d.srcAccessMask),
                      static_cast<unsigned>(d.dstAccessMask));
        *error = std::string(api) + ": subpass dependency " +
                 std::to_string(index) +
                 " uses unsupported access masks " + buf;
        return false;
    }
    if (!src_external && !dst_external && d.srcSubpass == d.dstSubpass) {
        const VkPipelineStageFlags fb = framebuffer_space_stages();
        if ((d.srcStageMask & fb) && (d.dstStageMask & ~fb)) {
            *error = std::string(api) + ": self-dependency " +
                     std::to_string(index) +
                     " with a framebuffer-space source stage requires only "
                     "framebuffer-space destination stages";
            return false;
        }
        // Vulkan 1.1 multiview view-local self-dependencies are per-view
        // (and the 1.1 CTS expresses the self-dependency edge with
        // VIEW_LOCAL only); non-multiview self-dependencies still require
        // BY_REGION for framebuffer-space stages.
        if ((d.srcStageMask & fb) && (d.dstStageMask & fb) &&
            !(d.dependencyFlags & VK_DEPENDENCY_BY_REGION_BIT) &&
            !(d.dependencyFlags & VK_DEPENDENCY_VIEW_LOCAL_BIT)) {
            *error = std::string(api) + ": framebuffer-space self-dependency " +
                     std::to_string(index) +
                     " requires VK_DEPENDENCY_BY_REGION_BIT";
            return false;
        }
    }
    return true;
}

// High-bit YCbCr companion single-plane formats are generic-table formats
// sampled on the RefBackend; the RTL TMU decodes only the multi-planar YCbCr
// descriptor IDs 96..119 directly.  On the sim backend these formats keep
// their transfer/image-view role (plane views and plane copies) but do not
// advertise sampled/linear features they cannot execute.
static VkFormatFeatureFlags color_table_image_features(VkFormat format,
                                                        const aurora::fmt::FormatDesc* fd) {
    // R10X6/R12X4 companion formats remain RefBackend-only generic-table
    // formats on the RTL SimBackend.  R16G16_UNORM (and R16_UNORM) now have
    // bounded generic descriptor IDs and keep their sampled features.
    const bool refbackend_only_companion =
        format == VK_FORMAT_R10X6_UNORM_PACK16 ||
        format == VK_FORMAT_R10X6G10X6_UNORM_2PACK16 ||
        format == VK_FORMAT_R12X4_UNORM_PACK16 ||
        format == VK_FORMAT_R12X4G12X4_UNORM_2PACK16;
    if (fd && fd->image_supported && sim_backend_requested() &&
        refbackend_only_companion) {
        return VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
               VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    }
    return fd ? fd->optimal_features : 0;
}

bool is_supported_image_usage(VkFormat format, VkImageUsageFlags usage);

bool is_supported_separate_stencil_usage(VkFormat format,
                                         VkImageUsageFlags usage) {
    // VUID-VkImageStencilUsageCreateInfo-stencilUsage-parameter: stencilUsage
    // must be a valid combination of VkImageUsageFlagBits (zero is legal and
    // means the stencil aspect has no usage).
    if ((usage & ~kKnownImageUsageMask) != 0) return false;
    if (!format_has_depth_aspect(format) ||
        !format_has_stencil_aspect(format))
        return false;
    if (usage == 0) return true;
    // VUID-VkImageStencilUsageCreateInfo-stencilUsage-02539.
    if ((usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0 &&
        (usage & ~(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT)) != 0)
        return false;
    for (uint32_t bit = 1; bit != 0; bit <<= 1) {
        if ((usage & bit) == 0) continue;
        if (!format_usage_bit_supported(format, bit)) return false;
    }
    return true;
}

bool is_supported_image_usage(VkFormat format, VkImageUsageFlags usage) {
    if (usage == 0) return false;
    // Mandatory Vulkan 1.1 colour format table: usage bits are exactly those
    // implied by the format's feature flags, and combinations are legal.
    const aurora::fmt::FormatDesc* fd = aurora::fmt::find_format(format);
    if (fd && fd->image_supported) {
        const VkFormatFeatureFlags f = color_table_image_features(format, fd);
        VkImageUsageFlags allowed = 0;
        if (f & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT)
            allowed |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (f & VK_FORMAT_FEATURE_TRANSFER_DST_BIT)
            allowed |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)
            allowed |= VK_IMAGE_USAGE_SAMPLED_BIT;
        if (f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
            allowed |= VK_IMAGE_USAGE_STORAGE_BIT;
        if (f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)
            allowed |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
        if (f & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
            allowed |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
        if ((usage & ~allowed) != 0) return false;
        if ((usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0 &&
            (usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) == 0)
            return false;
        return true;
    }
    if (is_ycbcr_conversion_format(format)) {
        const VkImageUsageFlags ycbcr_allowed =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        return usage != 0 && (usage & ~ycbcr_allowed) == 0;
    }
    if (format == VK_FORMAT_D16_UNORM) {
        // Preserve the bounded shadow sampled/transfer subset and add the
        // host 1x depth-attachment role.  The format advertises
        // SAMPLED_IMAGE_BIT for its shadow role, so combined depth+sampled
        // images are legal (the attachment aspect remains DEPTH); combined
        // depth+storage still rejects loudly.
        const VkImageUsageFlags depth_allowed =
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT;
        const VkImageUsageFlags shadow_allowed =
            VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if ((usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0 &&
            (usage & (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) == 0)
            return false;
        if ((usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0)
            return (usage & ~depth_allowed) == 0;
        return (usage & ~shadow_allowed) == 0;
    }
    if (is_storage_only_format(format) &&
        (usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) {
        // G5.xa/G5.xc/S6.1 storage images (R32_UINT/R32_SINT/RGBA16F and
        // RGBA8_UINT/RGBA8_SINT) are uploaded/read back through the ordinary
        // transfer path and accessed by compute load/store (plus bounded
        // R32_UINT/R32_SINT atomics).  Sampling, attachments, arrays, mips
        // and MSAA stay rejected loudly for the storage path.
        const VkImageUsageFlags storage_only_allowed =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        return (usage & ~storage_only_allowed) == 0;
    }
    if (is_storage_only_format(format) && !is_integer_sampled_format(format)) {
        // Storage-only formats also support bounded transfer-only images
        // (no STORAGE descriptor/usage required) so size-compatible image
        // copies such as RGBA8_UINT <-> R32_UINT can use them as copy
        // endpoints.  Sampling/attachment usage remains rejected.
        const VkImageUsageFlags transfer_only_allowed =
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        return usage != 0 && (usage & ~transfer_only_allowed) == 0;
    }
    if (is_narrow_color_attachment_format(format)) {
        // R8_UNORM keeps its shadow-sampled/transfer role when no colour
        // attachment usage is requested; R8G8_UNORM is the bounded 1x
        // replace/write-mask colour target. The attachment role accepts only
        // COLOR_ATTACHMENT plus transfer, so mixing it with sampled/storage/
        // input usage rejects loudly instead of silently dropping a role.
        const bool r8_shadow =
            format == VK_FORMAT_R8_UNORM &&
            (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0;
        if (r8_shadow) {
            const VkImageUsageFlags allowed =
                VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            return usage != 0 && (usage & ~allowed) == 0;
        }
        const VkImageUsageFlags allowed =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        return usage != 0 && (usage & ~allowed) == 0;
    }
    if (is_shadow_sample_format(format) &&
        (usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0) {
        // G6.6e: shadow-sampled scalar images may be uploaded, sampled and
        // transferred; transfer-only usage (no SAMPLED bit) is legal too for
        // the bounded transfer/layout paths (R8/R16/D32 shadow role).
        const VkImageUsageFlags allowed =
            VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        return usage != 0 && (usage & ~allowed) == 0;
    }
    if (is_depth_image_format(format)) {
        // Depth/stencil images use the linear packed-depth layout for
        // attachments/clears and bounded aspect-aware buffer/image transfer
        // copies (also for X8_D24/S8); blit and colour-attachment usage remain
        // rejected loudly.  D16_UNORM and D32_SFLOAT advertise sampled-image
        // features (shadow-sampled scalar formats), so combined attachment +
        // sampled usage is accepted; D24S8/D32S8 remain attachment-only.
        VkImageUsageFlags allowed =
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
        if (format == VK_FORMAT_D32_SFLOAT)
            allowed |= VK_IMAGE_USAGE_SAMPLED_BIT;
        if ((usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0 &&
            (usage & (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) == 0)
            return false;
        return usage != 0 && (usage & ~allowed) == 0;
    }
    if (is_astc_hdr_image_format(format)) {
        // Batch 14 X1: the bounded ASTC HDR RGBA16F surface is a 2D single-mip
        // nearest sampled/transfer format only.
        const VkImageUsageFlags hdr_allowed =
            VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        return usage != 0 && (usage & ~hdr_allowed) == 0;
    }
    if (is_compressed_image_format(format)) {
        // Compressed images (BC1..BC5 and the bounded ASTC subset) are
        // sample/transfer sources: the decoder is in the TEX unit, and there
        // is no attachment or storage path.
        const VkImageUsageFlags bc_allowed =
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        return usage != 0 && (usage & ~bc_allowed) == 0;
    }
    if (is_integer_sampled_format(format)) {
        // Integer RGBA8 images are sampled/transfer textures and, since
        // Batch-14, may additionally carry STORAGE usage for the bounded
        // storage-image matrix (still restricted to 1x/mip1/layer1 2D).
        const VkImageUsageFlags int_allowed =
            VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_STORAGE_BIT;
        return usage != 0 && (usage & ~int_allowed) == 0;
    }
    if (is_srgb_image_format(format)) {
        // G6.8: the ROP encodes sRGB writes, so an sRGB attachment is now a
        // legal render target in addition to sampled/transfer usage.
        const VkImageUsageFlags srgb_allowed =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        return usage != 0 && (usage & ~srgb_allowed) == 0;
    }
    if (is_rgba32f_image_format(format)) {
        // Bounded RGBA32F render-target images accept the combined usage set
        // CTS attachment helpers create (colour attachment plus transfer/
        // sampled/storage/input bits) only when COLOR_ATTACHMENT is present.
        // Sampled RGBA32F uses bounded generic descriptor ID 153 (nearest
        // single-mip 2D/MSAA fetch on host and RTL); storage/input descriptor
        // paths still reject RGBA32F loudly; transfer copies, clears and both
        // host/RTL rendering are implemented.
        const VkImageUsageFlags allowed =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_STORAGE_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        return (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 &&
               (usage & ~allowed) == 0;
    }
    if (is_numeric_color_format(format)) {
        // RGB10A2/RGBA16 are ROP v2 render targets only: the transfer and
        // sampling paths assume 4-byte RGBA8 storage.
        return usage == VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    const VkImageUsageFlags allowed = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                      VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_STORAGE_BIT |
                                      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    if (!is_color_image_format(format)) return false;
    return usage != 0 && (usage & ~allowed) == 0;
}

uint32_t vertex_format_components(VkFormat format) {
    const aurora::fmt::FormatDesc* fd = aurora::fmt::find_format(format);
    if (fd) {
        if (!aurora::fmt::has_vertex_buffer_feature(format)) return 0;
        uint32_t n = 0;
        for (int c = 0; c < 4; ++c)
            if (fd->component_bits[c] != 0) ++n;
        return n;
    }
    switch (format) {
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
            return 1;
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT:
            return 2;
        case VK_FORMAT_R32G32B32_SFLOAT:
        case VK_FORMAT_R32G32B32_UINT:
        case VK_FORMAT_R32G32B32_SINT:
            return 3;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
            return 4;
        default:
            return 0;  // unsupported
    }
}

bool vertex_format_is_packed(VkFormat format) {
    switch (format) {
        case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
        case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
        case VK_FORMAT_A8B8G8R8_UINT_PACK32:
        case VK_FORMAT_A8B8G8R8_SINT_PACK32:
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_R10X6_UNORM_PACK16:
        case VK_FORMAT_R10X6G10X6_UNORM_2PACK16:
        case VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16:
        case VK_FORMAT_R12X4_UNORM_PACK16:
        case VK_FORMAT_R12X4G12X4_UNORM_2PACK16:
            return true;
        default:
            return false;
    }
}

uint32_t vertex_format_size_bytes(VkFormat format) {
    const aurora::fmt::FormatDesc* fd = aurora::fmt::find_format(format);
    if (fd && fd->bytes != 0) return fd->bytes;
    const uint32_t comps = vertex_format_components(format);
    return comps ? comps * 4u : 0u;
}

uint32_t vertex_format_component_bytes(VkFormat format) {
    const aurora::fmt::FormatDesc* fd = aurora::fmt::find_format(format);
    if (fd && fd->bytes != 0) {
        if (vertex_format_is_packed(format)) return fd->bytes;
        for (int c = 0; c < 4; ++c)
            if (fd->component_bits[c] != 0)
                return (static_cast<uint32_t>(fd->component_bits[c]) + 7u) /
                       8u;
        return 0;
    }
    return vertex_format_components(format) ? 4u : 0u;
}

uint32_t vertex_format_required_alignment(VkFormat format,
                                          bool legacy_vertex_attributes) {
    if (vertex_format_components(format) == 0) return 0;
    // Supported vertex-buffer formats have only 8/16/32-bit components; the
    // extension relaxes all non-64-bit alignment requirements.  Unsupported
    // 64-bit formats are rejected before reaching this helper.
    if (legacy_vertex_attributes) return 1u;
    if (vertex_format_is_packed(format))
        return vertex_format_size_bytes(format);
    return vertex_format_component_bytes(format);
}

bool vertex_format_numeric_matches_shader_input(VkFormat format,
                                                aurora::StageScalar scalar) {
    enum class Kind { Float, SInt, UInt };
    Kind fk = Kind::Float;
    bool known = true;
    const aurora::fmt::FormatDesc* fd = aurora::fmt::find_format(format);
    if (fd) {
        switch (fd->type) {
            case aurora::fmt::NumericType::SINT:
                fk = Kind::SInt;
                break;
            case aurora::fmt::NumericType::UINT:
                fk = Kind::UInt;
                break;
            case aurora::fmt::NumericType::UNORM:
            case aurora::fmt::NumericType::SNORM:
            case aurora::fmt::NumericType::USCALED:
            case aurora::fmt::NumericType::SSCALED:
            case aurora::fmt::NumericType::SRGB:
            case aurora::fmt::NumericType::SFLOAT:
            case aurora::fmt::NumericType::UFLOAT:
                fk = Kind::Float;
                break;
            default:
                known = false;
                break;
        }
    } else {
        switch (format) {
            case VK_FORMAT_R32_SINT:
            case VK_FORMAT_R32G32_SINT:
            case VK_FORMAT_R32G32B32_SINT:
            case VK_FORMAT_R32G32B32A32_SINT:
                fk = Kind::SInt;
                break;
            case VK_FORMAT_R32_UINT:
            case VK_FORMAT_R32G32_UINT:
            case VK_FORMAT_R32G32B32_UINT:
            case VK_FORMAT_R32G32B32A32_UINT:
                fk = Kind::UInt;
                break;
            case VK_FORMAT_R32_SFLOAT:
            case VK_FORMAT_R32G32_SFLOAT:
            case VK_FORMAT_R32G32B32_SFLOAT:
            case VK_FORMAT_R32G32B32A32_SFLOAT:
                fk = Kind::Float;
                break;
            default:
                known = false;
                break;
        }
    }
    if (!known) return false;
    switch (scalar) {
        case aurora::StageScalar::Float32:
        case aurora::StageScalar::Float16:
            return fk == Kind::Float;
        case aurora::StageScalar::SInt32:
        case aurora::StageScalar::SInt16:
            return fk == Kind::SInt;
        case aurora::StageScalar::UInt32:
        case aurora::StageScalar::UInt16:
            return fk == Kind::UInt;
    }
    return false;
}

void compute_format_properties_for_api(VkFormat format, uint32_t api_version,
                                       VkFormatProperties* out) {
    if (!out) return;
    std::memset(out, 0, sizeof *out);
    // All four 2-plane 4:4:4 formats (8-bit core 1.3 + optional 10/12/16-bit)
    // are exposed while VK_EXT_ycbcr_2plane_444_formats is advertised; the
    // device-level use of the pre-1.3 extension path is gated on the enabled
    // ycbcr2plane444Formats feature (VUID-VkImageCreateInfo-None-12279).
    (void)api_version;
    // Mandatory Vulkan 1.1 colour/vertex format table: exact per-format
    // linear/optimal feature words and buffer features (vertex, uniform/
    // storage texel buffer and atomics).  Vertex-only formats return zero
    // tiling features with their vertex-buffer bit.
    const aurora::fmt::FormatDesc* fd = aurora::fmt::find_format(format);
    if (fd) {
        out->bufferFeatures |= fd->buffer_features;
        if (!fd->image_supported) return;
        const VkFormatFeatureFlags f = color_table_image_features(format, fd);
        out->linearTilingFeatures = f;
        out->optimalTilingFeatures = f;
        return;
    }
    // Every VkFormat accepted by the vertex attribute fetch path advertises
    // VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT. This is independent of image
    // format support (e.g. R32G32B32_SFLOAT is a valid vertex buffer format
    // with no image role; R32G32B32A32_SFLOAT has both roles).
    if (vertex_format_components(format) != 0)
        out->bufferFeatures |=
            VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
    if (!is_supported_image_format(format)) return;
    if (is_uniform_texel_buffer_format(format))
        out->bufferFeatures |=
            VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;
    if (is_storage_texel_buffer_format(format)) {
        out->bufferFeatures |=
            VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
        if (format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT)
            out->bufferFeatures |=
                VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
    }
    if (is_storage_only_format(format)) {
        out->linearTilingFeatures =
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if (format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT)
            out->linearTilingFeatures |=
                VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT;
        if (is_integer_sampled_format(format)) {
            // RGBA8_UINT/SINT also keep the sampled integer path.
            out->linearTilingFeatures |=
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
        }
        out->optimalTilingFeatures =
            out->linearTilingFeatures;
        return;
    }
    if (is_ycbcr_conversion_format(format)) {
        // Bounded multi-planar/single-plane packed YCbCr support: sampled/
        // transfer plus cosited/midpoint
        // chroma location and linear reconstruction/filter features implemented
        // on both host and RTL TMU.  Explicit reconstruction is not advertised
        // (the fixed TMU tap budget implements the implicit chroma contract),
        // and there is no DISJOINT, storage or attachment role.
        const VkFormatFeatureFlags ycbcr_features =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT |
            VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT;
        out->linearTilingFeatures = ycbcr_features;
        out->optimalTilingFeatures = ycbcr_features;
        return;
    }
    if (is_shadow_sample_format(format)) {
        const auto* di = aurora::depthfmt::info(format);
        const VkFormatFeatureFlags blit_features =
            (di && di->supports_blit)
                ? (VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                   VK_FORMAT_FEATURE_BLIT_DST_BIT)
                : 0;
        out->linearTilingFeatures =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            (is_depth_image_format(format)
                 ? (VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                    blit_features)
                 : (format == VK_FORMAT_R8_UNORM
                        ? VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
                        : 0));
    } else if (format == VK_FORMAT_R8G8_UNORM) {
        // Bounded 1x colour attachment: replace/write-mask and transfer only
        // (no blend, blit, sampling or storage role).
        out->linearTilingFeatures =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    } else if (is_depth_image_format(format)) {
        const auto* di = aurora::depthfmt::info(format);
        const VkFormatFeatureFlags blit_features =
            (di && di->supports_blit)
                ? (VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                   VK_FORMAT_FEATURE_BLIT_DST_BIT)
                : 0;
        out->linearTilingFeatures =
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT | blit_features;
    } else if (is_astc_hdr_image_format(format)) {
        // Nearest-only bounded HDR RGBA16F surface: no linear-filter feature.
        // Nearest min/max reduction is the identity footprint and works.
        out->linearTilingFeatures =
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
    } else if (is_compressed_image_format(format)) {
        // Bounded BC/ASTC LDR decode: sampled, linear-filtered and a blit
        // source (decode to an uncompressed destination). There is no
        // compressed encoder, so BLIT_DST stays clear.
        out->linearTilingFeatures =
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
    } else if (is_integer_sampled_format(format)) {
        out->linearTilingFeatures =
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT |
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    } else if (is_rgba32f_image_format(format)) {
        out->linearTilingFeatures =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    } else if (is_numeric_color_format(format)) {
        out->linearTilingFeatures =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
    } else if (is_srgb_image_format(format)) {
        out->linearTilingFeatures =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
    } else {
        out->linearTilingFeatures =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_BLIT_DST_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
    }
    out->optimalTilingFeatures =
        out->linearTilingFeatures;
}

void compute_format_properties(VkFormat format, VkFormatProperties* out) {
    compute_format_properties_for_api(format, kApiVersion, out);
}



}  // namespace aurora_icd
