// Vulkan 1.1 format compatibility, format-list, and extended-usage rules.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

namespace aurora_icd {

// ---------------------------------------------------------------------------
// Vulkan 1.1 image format compatibility, format-list and extended-usage rules
// ---------------------------------------------------------------------------

bool format_is_depth_stencil_compat(VkFormat format) {
    return format_has_depth_aspect(format) ||
           format_has_stencil_aspect(format);
}

// Returns an equivalence-class id per Vulkan's Format Compatibility Classes
// table for the bounded format matrix, or -1 when the format is unsupported.
// Depth/stencil formats are each compatible only with themselves; compressed
// classes match only same-family/same-footprint formats.
int format_compat_class(VkFormat format) {
    if (!is_supported_image_format(format)) return -1;
    if (format_is_depth_stencil_compat(format))
        return 1000 + static_cast<int>(format);
    if (is_bc_image_format(format)) {
        switch (format) {
            case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
            case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
                return 10;
            case VK_FORMAT_BC2_UNORM_BLOCK:
            case VK_FORMAT_BC2_SRGB_BLOCK:
                return 11;
            case VK_FORMAT_BC3_UNORM_BLOCK:
            case VK_FORMAT_BC3_SRGB_BLOCK:
                return 12;
            case VK_FORMAT_BC4_UNORM_BLOCK:
                return 13;
            case VK_FORMAT_BC5_UNORM_BLOCK:
                return 14;
            default:
                return -1;
        }
    }
    if (is_astc_image_format(format) || is_astc_hdr_image_format(format)) {
        uint32_t bw = 4, bh = 4;
        compressed_block_dims(format, &bw, &bh);
        return 200 + static_cast<int>(bw) * 16 + static_cast<int>(bh);
    }
    if (aurora::fmt::is_implemented_color_format(format))
        return 10000 + aurora::fmt::color_compatibility_class(format);
    if (format == VK_FORMAT_R16_UNORM)
        return 10000 + 2;
    return -1;
}

bool formats_compatible(VkFormat a, VkFormat b) {
    if (a == b) return is_supported_image_format(a);
    const int ca = format_compat_class(a);
    const int cb = format_compat_class(b);
    return ca >= 0 && ca == cb;
}

bool format_supported_for_image_type(VkFormat format, VkImageType type) {
    if (!is_supported_image_format(format)) return false;
    if (type == VK_IMAGE_TYPE_1D) return is_1d_image_format(format);
    if (type == VK_IMAGE_TYPE_3D) return is_volume_image_format(format);
    return type == VK_IMAGE_TYPE_2D;
}

bool format_usage_bit_supported(VkFormat format, VkImageUsageFlags bit) {
    VkFormatProperties fp{};
    compute_format_properties(format, &fp);
    const VkFormatFeatureFlags f = fp.linearTilingFeatures;
    switch (bit) {
        case VK_IMAGE_USAGE_SAMPLED_BIT:
            return (f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
        case VK_IMAGE_USAGE_STORAGE_BIT:
            return (f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
        case VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT:
            return (f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
        case VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT:
            return (f & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
        case VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT:
            return (f & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                         VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0;
        case VK_IMAGE_USAGE_TRANSFER_SRC_BIT:
            return (f & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) != 0;
        case VK_IMAGE_USAGE_TRANSFER_DST_BIT:
            return (f & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) != 0;
        case VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT:
            return (f & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                         VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0;
        default:
            return false;
    }
}

bool extended_usage_supported(const std::vector<VkFormat>& view_formats,
                              VkImageUsageFlags usage) {
    if (usage == 0 || (usage & ~kKnownImageUsageMask) != 0) return false;
    if (view_formats.empty()) return false;
    for (uint32_t bit = 1; bit != 0; bit <<= 1) {
        if ((usage & bit) == 0) continue;
        bool found = false;
        for (VkFormat vf : view_formats) {
            if (format_usage_bit_supported(vf, bit)) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}


std::vector<VkFormat> collect_view_formats(VkFormat image_format,
                                           VkImageType type,
                                           VkImageCreateFlags flags,
                                           const std::vector<VkFormat>& list) {
    std::vector<VkFormat> out;
    auto add_unique = [&](VkFormat f) {
        if (std::find(out.begin(), out.end(), f) == out.end())
            out.push_back(f);
    };
    if (!list.empty()) {
        for (VkFormat f : list) add_unique(f);
        return out;
    }
    if ((flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0) {
        const bool block_texel_image =
            (flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) != 0 &&
            is_compressed_image_format(image_format);
        const uint32_t block_bytes =
            block_texel_image ? compressed_block_bytes(image_format) : 0u;
        for (VkFormat f : kSupportedImageFormats) {
            const bool block_view =
                block_texel_image &&
                aurora::vk11::maint::block_texel_uncompressed_format_size_ok(
                    f, block_bytes);
            if ((formats_compatible(image_format, f) || block_view) &&
                format_supported_for_image_type(f, type))
                add_unique(f);
        }
        add_unique(image_format);
        return out;
    }
    add_unique(image_format);
    return out;
}

bool validate_view_format_list(VkFormat image_format, VkImageType type,
                               VkImageCreateFlags flags,
                               const VkImageFormatListCreateInfo& fl,
                               std::string* diag) {
    if (fl.viewFormatCount == 0) return true;
    if (!fl.pViewFormats) {
        *diag = "VkImageFormatListCreateInfo viewFormatCount is non-zero "
                "with a null pViewFormats";
        return false;
    }
    if ((flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) == 0 &&
        fl.viewFormatCount > 1) {
        *diag = "VkImageFormatListCreateInfo with more than one view format "
                "requires VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT";
        return false;
    }
    for (uint32_t i = 0; i < fl.viewFormatCount; ++i) {
        const VkFormat vf = fl.pViewFormats[i];
        if (vf == VK_FORMAT_UNDEFINED || !is_supported_image_format(vf)) {
            *diag = "VkImageFormatListCreateInfo view format " +
                    std::to_string(i) + " (" +
                    std::to_string(static_cast<int>(vf)) +
                    ") is undefined or outside the supported format matrix";
            return false;
        }
        const bool block_texel_image =
            (flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) != 0 &&
            is_compressed_image_format(image_format);
        const bool block_view =
            block_texel_image &&
            aurora::vk11::maint::block_texel_uncompressed_format_size_ok(
                vf, compressed_block_bytes(image_format));
        if (!formats_compatible(image_format, vf) && !block_view) {
            *diag = "VkImageFormatListCreateInfo view format " +
                    std::to_string(i) + " (" +
                    std::to_string(static_cast<int>(vf)) +
                    ") is not compatible with image format " +
                    std::to_string(static_cast<int>(image_format));
            return false;
        }
        if (!format_supported_for_image_type(vf, type)) {
            *diag = "VkImageFormatListCreateInfo view format " +
                    std::to_string(i) + " (" +
                    std::to_string(static_cast<int>(vf)) +
                    ") is not supported for the image type";
            return false;
        }
    }
    return true;
}

uint64_t image_byte_size(uint32_t width, uint32_t height) {
    return static_cast<uint64_t>(width) * 4ull * height;
}

// VkImageFormatProperties::maxResourceSize reports an upper bound on the
// resource size; the bounded subset advertises the Vulkan 1.3 minimum floor
// (2 GiB) rather than the smaller theoretical extent estimate.

// Mip ladder layout.  Level 0 uses the image row pitch; each next level halves
// the extents (minimum 1) and is tightly packed at (width>>i)*4 bytes/row.
// This is exactly TEXTURE_MIP_STRIDE == 0 in the TEX descriptor ABI.
uint32_t image_mip_width(const VkImage_T* image, uint32_t mip) {
    const uint32_t w = image->info.extent.width >> mip;
    return w ? w : 1;
}
uint32_t image_mip_height(const VkImage_T* image, uint32_t mip) {
    const uint32_t h = image->info.extent.height >> mip;
    return h ? h : 1;
}
uint32_t image_mip_depth(const VkImage_T* image, uint32_t mip) {
    if (image->info.imageType != VK_IMAGE_TYPE_3D) return 1;
    const uint32_t d = image->info.extent.depth >> mip;
    return d ? d : 1;
}
uint64_t image_mip_pitch(const VkImage_T* image, uint32_t mip) {
    if (mip == 0) return image->row_pitch;
    return format_row_bytes(image->info.format, image_mip_width(image, mip));
}
uint64_t image_mip_slice_size(const VkImage_T* image, uint32_t mip) {
    return image_mip_pitch(image, mip) *
           format_row_count(image->info.format, image_mip_height(image, mip));
}
uint64_t image_mip_offset(const VkImage_T* image, uint32_t mip) {
    uint64_t off = 0;
    for (uint32_t i = 0; i < mip; ++i)
        off += image_mip_slice_size(image, i) * image_mip_depth(image, i);
    return off;
}
// Per-layer packed mip ladder size (level 0 plus all finer levels; each volume
// mip level packs its depth_i z-slices consecutively).
uint64_t image_layer_size(const VkImage_T* image) {
    if (is_ycbcr_conversion_format(image->info.format)) {
        return ycbcr_array_layer_bytes(image->info.format,
                                       image->info.extent.width,
                                       image->info.extent.height,
                                       image->info.arrayLayers);
    }
    const uint32_t mips = image->info.mipLevels ? image->info.mipLevels : 1;
    return image_mip_offset(image, mips);
}
uint64_t image_mip_size(const VkImage_T* image, uint32_t mip) {
    return image_mip_slice_size(image, mip) * image_mip_depth(image, mip);
}
uint32_t image_array_layers(const VkImage_T* image) {
    return image->info.arrayLayers ? image->info.arrayLayers : 1;
}
uint64_t image_subresource_offset(const VkImage_T* image, uint32_t layer,
                                  uint32_t mip) {
    return static_cast<uint64_t>(layer) * image_layer_size(image) +
           image_mip_offset(image, mip);
}

// Effective geometry of an image view: view-format extent, row pitch,
// starting byte offset of layer 0 and the byte stride between view layers.
// This is the single source of truth for:
//   * ordinary mip-0 views (matches the historical image geometry),
//   * 2D/2D_ARRAY views of a 3D image created with
//     VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT (layers are z slices at the
//     selected mip level),
//   * 2D views of a 3D image created with
//     VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT (one slice at the selected
//     mip level; the same slice geometry as the maintenance1 path),
//   * uncompressed block-texel views of a compressed image (extent is the
//     block grid; base is the selected image mip/layer).

ViewGeometry image_view_geometry(const VkImageView_T* view) {
    ViewGeometry g;
    if (!view || !view->image) {
        g.error = "image view has no image";
        return g;
    }
    const VkImage_T* image = view->image;
    const VkImageCreateInfo& ci = image->info;
    const uint32_t mips = ci.mipLevels ? ci.mipLevels : 1;
    const uint32_t mip = view->base_mip_level;
    if (mip >= mips) {
        g.error = "view base mip level is outside the image";
        return g;
    }
    const bool image_is_3d = ci.imageType == VK_IMAGE_TYPE_3D;
    const uint32_t mip_w = image_mip_width(image, mip);
    const uint32_t mip_h = image_mip_height(image, mip);
    const uint32_t mip_d = image_mip_depth(image, mip);
    const bool block =
        (ci.flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) != 0 &&
        is_compressed_image_format(ci.format) &&
        aurora::vk11::maint::uncompressed_view_texel_bytes(view->format) != 0;
    const bool is_3d_array =
        aurora::vk11::maint::is_3d_2d_array_view(
            ci.imageType, ci.flags, view->view_type);
    uint32_t block_w = 4, block_h = 4;
    if (block) compressed_block_dims(ci.format, &block_w, &block_h);
    const aurora::vk11::maint::ViewExtent ext =
        aurora::vk11::maint::view_effective_extent(
            mip_w, mip_h, mip_d, image_is_3d && !is_3d_array, block,
            block_w, block_h);
    g.ok = true;
    g.mip = mip;
    g.mip_levels = view->mip_levels ? view->mip_levels : 1u;
    g.width = ext.width;
    g.height = ext.height;
    g.depth = ext.depth;
    g.layers = view->layer_count ? view->layer_count : 1u;
    g.row_pitch = image_mip_pitch(image, mip);
    g.block_texel = block;
    g.is_3d_array_view = is_3d_array;
    if (is_3d_array) {
        g.base = image_mip_offset(image, mip) +
                 static_cast<uint64_t>(view->base_array_layer) *
                     image_mip_slice_size(image, mip);
        g.layer_stride = image_mip_slice_size(image, mip);
    } else if (block) {
        g.base = image_subresource_offset(image, view->base_array_layer, mip);
        g.layer_stride = image_layer_size(image);
    } else {
        g.base = image_subresource_offset(image, view->base_array_layer, mip);
        g.layer_stride = image_layer_size(image);
    }
    return g;
}

uint64_t image_view_layer_offset(const VkImageView_T* view,
                                 uint32_t view_layer) {
    const ViewGeometry g = image_view_geometry(view);
    if (!g.ok) return 0;
    return g.base + static_cast<uint64_t>(view_layer) * g.layer_stride;
}

uint32_t image_view_effective_width(const VkImageView_T* view) {
    const ViewGeometry g = image_view_geometry(view);
    return g.ok ? g.width : 0u;
}

uint32_t image_view_effective_height(const VkImageView_T* view) {
    const ViewGeometry g = image_view_geometry(view);
    return g.ok ? g.height : 0u;
}
uint32_t max_mip_levels_for(uint32_t width, uint32_t height,
                            uint32_t depth) {
    uint32_t n = 1;
    uint32_t m = width > height ? width : height;
    if (depth > m) m = depth;
    while (m > 1) {
        m >>= 1;
        ++n;
    }
    return n;
}

uint8_t unorm8(float value) {
    if (!(value > 0.0f)) return 0;  // NaN and negative clamp to 0
    if (value >= 1.0f) return 255;
    return static_cast<uint8_t>(std::lround(value * 255.0f));
}

// Defined with the RTL staging helpers below; the host reference ROP and the
// clear path need them earlier.
uint32_t depth16_from_float(float depth);
uint32_t depth24_from_float(float depth);
float depth_from_24(uint32_t depth);
uint32_t depth32_from_float(float depth);
float depth_from_32(uint32_t depth);

uint16_t unorm16(float value) {
    if (!(value > 0.0f)) return 0;
    if (value >= 1.0f) return 65535;
    return static_cast<uint16_t>(std::lround(value * 65535.0f));
}

uint32_t unorm10(float value) {
    if (!(value > 0.0f)) return 0;
    if (value >= 1.0f) return 1023;
    return static_cast<uint32_t>(std::lround(value * 1023.0f));
}

uint32_t unorm2(float value) {
    if (!(value > 0.0f)) return 0;
    if (value >= 1.0f) return 3;
    return static_cast<uint32_t>(std::lround(value * 3.0f));
}

// Exact IEC 61966-2-1 EOTF quantised to 16-bit linear, the same table the ROP
// and tests/test_rop_model.py use. Built once from the standard formula.
const uint16_t* srgb_decode16_table() {
    static const std::vector<uint16_t> table = [] {
        std::vector<uint16_t> t(256);
        for (int i = 0; i < 256; ++i) {
            const double c = i / 255.0;
            const double lin = c <= 0.04045
                                   ? c / 12.92
                                   : std::pow((c + 0.055) / 1.055, 2.4);
            t[static_cast<size_t>(i)] =
                static_cast<uint16_t>(std::lround(lin * 65535.0));
        }
        return t;
    }();
    return table.data();
}

// Nearest 8-bit sRGB code for a 16-bit linear value (ties to the upper code),
// matching ROP.srgbEncode / test_rop_model.srgb_encode16.
uint8_t srgb_encode16(uint16_t linear) {
    const uint16_t* dec = srgb_decode16_table();
    uint32_t hi = 0;
    while (hi < 256 && dec[hi] < linear) ++hi;
    if (hi == 0) return 0;
    if (hi >= 256) return 255;
    const uint16_t upper = dec[hi];
    const uint16_t lower = dec[hi - 1];
    return static_cast<uint8_t>(
        (static_cast<uint32_t>(upper) - linear <=
         static_cast<uint32_t>(linear) - lower)
            ? hi
            : hi - 1);
}

uint8_t srgb_encode_linear(float value) {
    return srgb_encode16(unorm16(value));
}

// Pack a clear/shaded linear colour into the ROP v2 storage layout.
void pack_color_storage(VkFormat format, const float rgba[4], uint32_t* w0,
                        uint32_t* w1) {
    switch (format) {
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            *w0 = unorm10(rgba[0]) | (unorm10(rgba[1]) << 10) |
                  (unorm10(rgba[2]) << 20) | (unorm2(rgba[3]) << 30);
            *w1 = 0;
            break;
        case VK_FORMAT_R8G8B8A8_SRGB:
            *w0 = static_cast<uint32_t>(srgb_encode_linear(rgba[0])) |
                  (static_cast<uint32_t>(srgb_encode_linear(rgba[1])) << 8) |
                  (static_cast<uint32_t>(srgb_encode_linear(rgba[2])) << 16) |
                  (static_cast<uint32_t>(unorm8(rgba[3])) << 24);
            *w1 = 0;
            break;
        case VK_FORMAT_B8G8R8A8_UNORM:
            // Stored in canonical RGBA8 order; buffer transfers swap R/B.
            *w0 = static_cast<uint32_t>(unorm8(rgba[0])) |
                  (static_cast<uint32_t>(unorm8(rgba[1])) << 8) |
                  (static_cast<uint32_t>(unorm8(rgba[2])) << 16) |
                  (static_cast<uint32_t>(unorm8(rgba[3])) << 24);
            *w1 = 0;
            break;
        case VK_FORMAT_R8_UNORM:
            // Low byte is the single stored red channel; absent G/B/A ignored.
            *w0 = static_cast<uint32_t>(unorm8(rgba[0]));
            *w1 = 0;
            break;
        case VK_FORMAT_R8G8_UNORM:
            // Low two bytes are stored R then G; absent B/A ignored.
            *w0 = static_cast<uint32_t>(unorm8(rgba[0])) |
                  (static_cast<uint32_t>(unorm8(rgba[1])) << 8);
            *w1 = 0;
            break;
        case VK_FORMAT_R16G16B16A16_UNORM:
            *w0 = static_cast<uint32_t>(unorm16(rgba[0])) |
                  (static_cast<uint32_t>(unorm16(rgba[1])) << 16);
            *w1 = static_cast<uint32_t>(unorm16(rgba[2])) |
                  (static_cast<uint32_t>(unorm16(rgba[3])) << 16);
            break;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
            // 128-bit targets carry four raw 32-bit words in the clear
            // registers and shader-record extension words; the 32/64-bit
            // word-pair helpers do not apply.
            *w0 = 0;
            *w1 = 0;
            break;
        default: {  // RGBA8 UNORM or an extended generic ROP format
            uint32_t code = 0;
            const aurora::fmt::FormatDesc* d = aurora::fmt::find_format(format);
            if (d && rtl_color_format(format, &code) && code >= 8 &&
                code <= 33) {
                uint8_t tmp[16] = {0};
                if (d->type == aurora::fmt::NumericType::UINT) {
                    uint32_t in[4];
                    std::memcpy(in, rgba, sizeof in);
                    aurora::fmt::encode_u32(format, in, tmp);
                } else if (d->type == aurora::fmt::NumericType::SINT) {
                    int32_t in[4];
                    std::memcpy(in, rgba, sizeof in);
                    aurora::fmt::encode_s32(format, in, tmp);
                } else {
                    float in[4];
                    std::memcpy(in, rgba, sizeof in);
                    aurora::fmt::encode_f32(format, in, tmp);
                }
                *w0 = 0;
                *w1 = 0;
                const uint32_t lo = std::min<uint32_t>(4, d->bytes);
                std::memcpy(w0, tmp, lo);
                if (d->bytes > 4) {
                    const uint32_t hi =
                        std::min<uint32_t>(4, d->bytes - 4);
                    std::memcpy(w1, tmp + 4, hi);
                }
                break;
            }
            *w0 = static_cast<uint32_t>(unorm8(rgba[0])) |
                  (static_cast<uint32_t>(unorm8(rgba[1])) << 8) |
                  (static_cast<uint32_t>(unorm8(rgba[2])) << 16) |
                  (static_cast<uint32_t>(unorm8(rgba[3])) << 24);
            *w1 = 0;
            break;
        }
    }
}

// Fragment-colour source word for the ROP.  For sRGB8_ALPHA8 the ROP takes
// the linear 8-bit source byte and performs the single sRGB encode after
// blending (matching ROP.srgbEncode / test_rop_model); clears still use
// pack_color_storage because fast clear writes the stored sRGB byte directly.
void pack_color_source(VkFormat format, const float rgba[4], uint32_t* w0,
                       uint32_t* w1) {
    if (format == VK_FORMAT_R32G32B32A32_SFLOAT) {
        *w0 = 0;
        *w1 = 0;  // raw 128-bit source handled by both RGBA32F ROP paths
        return;
    }
    if (format == VK_FORMAT_R8G8B8A8_SRGB) {
        *w0 = static_cast<uint32_t>(unorm8(rgba[0])) |
              (static_cast<uint32_t>(unorm8(rgba[1])) << 8) |
              (static_cast<uint32_t>(unorm8(rgba[2])) << 16) |
              (static_cast<uint32_t>(unorm8(rgba[3])) << 24);
        *w1 = 0;
        return;
    }
    if (format == VK_FORMAT_R8_UNORM) {
        // The ROP consumes byte 0 of the shaded colour word as R and byte 3
        // as the shader alpha used by generic sourcing/blending.
        *w0 = static_cast<uint32_t>(unorm8(rgba[0])) |
              (static_cast<uint32_t>(unorm8(rgba[3])) << 24);
        *w1 = 0;
        return;
    }
    if (format == VK_FORMAT_R8G8_UNORM) {
        // Bytes 0/1 of the shaded colour word are R/G, byte 3 is alpha.
        *w0 = static_cast<uint32_t>(unorm8(rgba[0])) |
              (static_cast<uint32_t>(unorm8(rgba[1])) << 8) |
              (static_cast<uint32_t>(unorm8(rgba[3])) << 24);
        *w1 = 0;
        return;
    }
    {
        uint32_t code = 0;
        const aurora::fmt::FormatDesc* d = aurora::fmt::find_format(format);
        if (d && rtl_color_format(format, &code) && code >= 8 && code <= 33) {
            if (d->bytes <= 8) {
                uint8_t tmp[16] = {0};
                if (d->type == aurora::fmt::NumericType::UINT) {
                    uint32_t in[4];
                    std::memcpy(in, rgba, sizeof in);
                    aurora::fmt::encode_u32(format, in, tmp);
                } else if (d->type == aurora::fmt::NumericType::SINT) {
                    int32_t in[4];
                    std::memcpy(in, rgba, sizeof in);
                    aurora::fmt::encode_s32(format, in, tmp);
                } else {
                    aurora::fmt::encode_f32(format, rgba, tmp);
                }
                *w0 = 0;
                *w1 = 0;
                const uint32_t lo = std::min<uint32_t>(4, d->bytes);
                std::memcpy(w0, tmp, lo);
                if (d->bytes > 4) {
                    const uint32_t hi =
                        std::min<uint32_t>(4, d->bytes - 4);
                    std::memcpy(w1, tmp + 4, hi);
                }
                if (format == VK_FORMAT_R5G6B5_UNORM_PACK16 ||
                    format == VK_FORMAT_A1R5G5B5_UNORM_PACK16) {
                    // Byte 3 carries the shader alpha8 used as the source
                    // alpha factor (the packed low 16 bits stay target bits).
                    *w0 |= static_cast<uint32_t>(unorm8(rgba[3])) << 24;
                }
                return;
            }
            // 16-byte raw formats (RGBA32 UINT/SINT) are copied verbatim by
            // the draw staging / host ROP from the shader output record.
            *w0 = 0;
            *w1 = 0;
            return;
        }
    }
    pack_color_storage(format, rgba, w0, w1);
}

// G6.5h alpha-to-coverage: sample s (0-based, lowest ids first) survives iff
// alpha * N >= (s + 1) * alphaMax on the target-0 source alpha field in its
// storage format. alpha = 0 drops every sample, alpha = 1 keeps all N. The
// same integer rule runs in ROP.scala and tests/test_rop_model.py.
uint32_t alpha_to_coverage_mask(uint32_t word0, uint32_t word1,
                                uint32_t format, uint32_t samples) {
    uint32_t alpha = 0, alpha_max = 255;
    if (format == 3) {
        alpha = (word1 >> 16) & 0xFFFFu;
        alpha_max = 65535;
    } else if (format == 1) {
        alpha = (word0 >> 30) & 3u;
        alpha_max = 3;
    } else {
        alpha = (word0 >> 24) & 0xFFu;
        alpha_max = 255;
    }
    uint32_t mask = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        if (static_cast<uint64_t>(alpha) * samples >=
            static_cast<uint64_t>(s + 1) * alpha_max) {
            mask |= 1u << s;
        }
    }
    return mask;
}

// G6.5h alpha-to-one: replace a target's source alpha field with its format
// maximum (1.0) before blending and storage.
void apply_alpha_to_one(uint32_t format, uint32_t* word0, uint32_t* word1) {
    switch (format) {
        case 3:
            *word1 |= 0xFFFF0000u;
            break;
        case 1:
            *word0 |= 0xC0000000u;
            break;
        default:
            *word0 |= 0xFF000000u;
            break;
    }
}

bool rect_is_full_image(const VkImage_T* img, const VkRect2D& rect);

bool device_lost(VkDevice_T* d) {
    if (!d || d->lost) {
        ICD_ERROR("device is lost");
        return true;
    }
    return false;
}


}  // namespace aurora_icd
