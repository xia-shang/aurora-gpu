// Vulkan 1.1 maintenance1/2/3 spec helpers.
//
// Pure, backend-independent predicates shared by the ICD and its tests.  The
// ICD keeps the object storage and validation plumbing; these helpers hold the
// numerical/spec rules that are easy to get subtly wrong (viewport height,
// 3D/2D copy compatibility, 2D-array-compatible 3D views, block-texel views
// and maintenance3 descriptor-layout rules).
#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>

namespace aurora {
namespace vk11 {
namespace maint {

// VK_KHR_maintenance1 / Vulkan 1.1: a zero or negative viewport height is
// legal (zero produces no fragments; a negative height flips Y).  Pre-1.1
// implementations without the extension require a strictly positive height.
inline bool viewport_height_ok(bool maintenance1_available, float height) {
    return height > 0.0f || maintenance1_available;
}

// VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT and the VK_EXT_image_2d_view_of_3d
// VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT flag both require a 3D image
// (VUID-VkImageCreateInfo-flags-00950 / 07755).
inline bool create_2d_array_compatible_flag_ok(VkImageType image_type) {
    return image_type == VK_IMAGE_TYPE_3D;
}

// A 3D image with VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT supports 2D and
// 2D_ARRAY views; VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT adds 2D views
// only (2D_ARRAY views still require the maintenance1 flag: VUID
// VkImageViewCreateInfo-image-06723 / 06728).  A normal 3D view remains
// legal.
inline bool view_type_allowed_for_3d_image(VkImageViewType view_type,
                                           bool array_compatible,
                                           bool view_compatible = false) {
    if (view_type == VK_IMAGE_VIEW_TYPE_3D) return true;
    if (view_type == VK_IMAGE_VIEW_TYPE_2D)
        return array_compatible || view_compatible;
    if (view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY)
        return array_compatible;
    return false;
}

// True when `flags` carries either 3D-to-2D slice-view compatibility flag.
inline bool has_3d_2d_slice_view_flag(VkImageCreateFlags flags) {
    return (flags & (VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                     VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT)) != 0;
}

// A 2D/2D_ARRAY view of a 3D image selects exactly one mip level (VUID
// VkImageViewCreateInfo-image-04970) and its base/array layer range selects
// z slices at that mip level.  2D_ARRAY views remain gated on the
// maintenance1 flag; 2D views accept either compatibility flag.
inline bool is_3d_2d_array_view(VkImageType image_type, VkImageCreateFlags flags,
                                VkImageViewType view_type) {
    if (image_type != VK_IMAGE_TYPE_3D) return false;
    if (view_type == VK_IMAGE_VIEW_TYPE_2D)
        return has_3d_2d_slice_view_flag(flags);
    if (view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY)
        return (flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) != 0;
    return false;
}

// Effective extent (in view-format texels) of an image view at a mip level.
// * For a normal view this is the mip extent of the image.
// * For an uncompressed block-texel view of a compressed image, one view
//   texel corresponds to one compressed texel block, so the extent is the
//   number of blocks along each axis (ceil division).
// * A 2D/2D_ARRAY view of a 3D image has depth 1 at the selected mip.
struct ViewExtent {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
};

inline ViewExtent view_effective_extent(uint32_t mip_width,
                                         uint32_t mip_height,
                                         uint32_t mip_depth,
                                         bool image_is_3d,
                                         bool block_texel_view,
                                         uint32_t block_w,
                                         uint32_t block_h) {
    ViewExtent out;
    if (block_texel_view) {
        out.width = (mip_width + block_w - 1u) / block_w;
        out.height = (mip_height + block_h - 1u) / block_h;
        out.depth = 1u;
        return out;
    }
    out.width = mip_width;
    out.height = mip_height;
    out.depth = image_is_3d ? mip_depth : 1u;
    return out;
}

// Depth (in z slices) of a mip level of a 3D image: max(1, extent.depth >> mip)
// per Vulkan's image mip-level sizing.
inline uint32_t image_mip_depth_sized(uint32_t base_depth, uint32_t mip) {
    const uint32_t d = base_depth >> mip;
    return d ? d : 1u;
}

// Validate the subresourceRange layer span for a 3D image used through a
// 2D/2D_ARRAY compatible view: baseArrayLayer + layerCount must be <= the
// depth of the selected mip level; layerCount must be non-zero.  Once created,
// the view exposes that many slices as array layers.
inline bool view_3d_layer_range_ok(uint32_t mip_depth, uint32_t base_layer,
                                   uint32_t layer_count) {
    return layer_count != 0 && base_layer < mip_depth &&
           layer_count <= mip_depth - base_layer;
}

// `VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT` requires a compressed
// image format and `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`.
inline bool block_texel_create_flag_ok(bool image_format_compressed,
                                       VkImageCreateFlags flags) {
    return (flags & (VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                     VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT)) ==
           (VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) &&
           image_format_compressed;
}

// Bytes per texel for the uncompressed view formats the ICD supports.  A
// compressed block-texel view is size-compatible when its block byte size
// equals the uncompressed view format's texel size (e.g. BC1/BC4 8-byte blocks
// with R16G16B16A16_* or R32G32_*, and BC2/BC3/BC5/ASTC 16-byte blocks with
// R32G32B32A32_*).  Returns 0 for compressed/depth/unsupported formats.
inline uint32_t uncompressed_view_texel_bytes(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8_SNORM:
            return 1;
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT:
            return 2;
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_R8G8B8A8_SNORM:
        case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32_SFLOAT:
            return 4;
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
            return 8;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
            return 16;
        default:
            return 0;
    }
}

// Size-adjust a source extent for the destination block extent per Vulkan's
// vkCmdCopyImage size-compatibility rules.  Compressed edge blocks are rounded
// up so the final partial source block (which is always transferred whole)
// maps to one destination texel block.
inline bool copy_adjust_dst_extent(int64_t src_extent, uint32_t src_block,
                                   uint32_t dst_block, int64_t* out) {
    if (!out) return false;
    if (src_extent < 0 || src_block == 0 || dst_block == 0) return false;
    if (src_block == dst_block) {
        *out = src_extent;
        return true;
    }
    if (dst_block % src_block == 0) {
        *out = src_extent * static_cast<int64_t>(dst_block / src_block);
        return true;
    }
    if (src_block % dst_block == 0) {
        const int64_t div = static_cast<int64_t>(src_block / dst_block);
        *out = (src_extent + div - 1) / div;
        return true;
    }
    return false;
}

// Spec rule for an uncompressed view of a block-texel-compatible compressed
// image: the view format must be an uncompressed format whose texel size is
// size-compatible with the compressed texel block.
inline bool block_texel_uncompressed_format_size_ok(
    VkFormat view_format, uint32_t compressed_block_bytes) {
    const uint32_t b = uncompressed_view_texel_bytes(view_format);
    return b != 0 && b == compressed_block_bytes;
}

// VUID-VkImageViewCreateInfo-image-07072 / 09487: with maintenance6's
// blockTexelViewCompatibleMultipleLayers disabled (not advertised by Aurora),
// an uncompressed view of a block-texel-compatible image has levelCount=1 and
// layerCount=1.
inline bool block_texel_view_subresource_ok(bool view_is_uncompressed,
                                            uint32_t level_count,
                                            uint32_t layer_count) {
    if (!view_is_uncompressed) return true;
    return level_count == 1u && layer_count == 1u;
}

// Cross-type image copies (maintenance1): one image may be 3D and the other
// 2D/2D array.  In that case extent.depth equals the 2D side's layerCount and
// the 3D side uses baseArrayLayer=0/layerCount=1.  Same-type copies require
// matching layerCount.  1D mixing is never allowed.
struct CopyTypeRule {
    bool ok = false;
    bool src_is_3d = false;
    bool dst_is_3d = false;
    bool cross_type = false;
    const char* reason = nullptr;
};

inline CopyTypeRule copy_image_type_rule(VkImageType src_type,
                                         VkImageType dst_type,
                                         uint32_t src_layers,
                                         uint32_t dst_layers,
                                         uint32_t extent_depth,
                                         bool maintenance1_available,
                                         bool maintenance5_enabled = false) {
    CopyTypeRule r;
    r.ok = true;
    r.src_is_3d = src_type == VK_IMAGE_TYPE_3D;
    r.dst_is_3d = dst_type == VK_IMAGE_TYPE_3D;
    const bool src_is_1d = src_type == VK_IMAGE_TYPE_1D;
    const bool dst_is_1d = dst_type == VK_IMAGE_TYPE_1D;
    if (src_type != VK_IMAGE_TYPE_1D && src_type != VK_IMAGE_TYPE_2D &&
        !r.src_is_3d) {
        r.ok = false;
        r.reason = "source image type is not supported for copy";
        return r;
    }
    if (dst_type != VK_IMAGE_TYPE_1D && dst_type != VK_IMAGE_TYPE_2D &&
        !r.dst_is_3d) {
        r.ok = false;
        r.reason = "destination image type is not supported for copy";
        return r;
    }
    if (maintenance5_enabled) {
        // VK_KHR_maintenance5: all image-type combinations are allowed,
        // treating 1D images as 2D images with height 1.  3D <-> non-3D
        // still maps depth slices to/from array layers as maintenance1.
        if (r.src_is_3d != r.dst_is_3d) {
            r.cross_type = true;
            if (!maintenance1_available) {
                r.ok = false;
                r.reason = "3D/2D array image copies require Vulkan 1.1 or "
                           "VK_KHR_maintenance1";
                return r;
            }
            if (r.src_is_3d) {
                if (src_layers != 1 || dst_layers == 0 ||
                    extent_depth != dst_layers) {
                    r.ok = false;
                    r.reason = "3D source copies require layerCount=1 and "
                               "extent.depth == destination layerCount";
                    return r;
                }
            } else {
                if (dst_layers != 1 || src_layers == 0 ||
                    extent_depth != src_layers) {
                    r.ok = false;
                    r.reason = "3D destination copies require layerCount=1 "
                               "and extent.depth == source layerCount";
                    return r;
                }
            }
            return r;
        }
        if (r.src_is_3d) {
            if (src_layers != dst_layers) {
                r.ok = false;
                r.reason = "same-type copy requires matching layer counts";
                return r;
            }
            if (src_layers != 1 || dst_layers != 1) {
                r.ok = false;
                r.reason = "3D image copies require layerCount=1";
                return r;
            }
            return r;
        }
        if (src_layers != dst_layers) {
            r.ok = false;
            r.reason = "same-type copy requires matching layer counts";
            return r;
        }
        if (extent_depth != 1) {
            r.ok = false;
            r.reason = "1D/2D image copies require extent.depth=1";
            return r;
        }
        return r;
    }
    if (src_is_1d || dst_is_1d) {
        if (src_type != dst_type) {
            r.ok = false;
            r.reason = "1D image copies require matching source/destination "
                       "image types";
            return r;
        }
        if (src_layers != dst_layers) {
            r.ok = false;
            r.reason = "same-type copy requires matching layer counts";
            return r;
        }
        return r;
    }
    if (r.src_is_3d == r.dst_is_3d) {
        if (src_layers != dst_layers) {
            r.ok = false;
            r.reason = "same-type copy requires matching layer counts";
            return r;
        }
        if (r.src_is_3d && (src_layers != 1 || dst_layers != 1)) {
            r.ok = false;
            r.reason = "3D image copies require layerCount=1";
            return r;
        }
        return r;
    }
    r.cross_type = true;
    if (!maintenance1_available) {
        r.ok = false;
        r.reason = "3D/2D array image copies require Vulkan 1.1 or "
                   "VK_KHR_maintenance1";
        return r;
    }
    if (r.src_is_3d) {
        if (src_layers != 1 || dst_layers == 0 || extent_depth != dst_layers) {
            r.ok = false;
            r.reason = "3D source copies require layerCount=1 and "
                       "extent.depth == destination layerCount";
            return r;
        }
    } else {
        if (dst_layers != 1 || src_layers == 0 || extent_depth != src_layers) {
            r.ok = false;
            r.reason = "3D destination copies require layerCount=1 and "
                       "extent.depth == source layerCount";
            return r;
        }
    }
    return r;
}

// Maintenance3 descriptor layout support.  A descriptor binding array is
// accepted for all bindings that can be arrays; separate samplers and input
// attachments can form arrays just like buffers/images.  Inline uniform blocks
// are not descriptor arrays (their descriptorCount is a byte count), and
// dynamic buffers cannot be variable-count arrays.
inline bool descriptor_binding_array_supported(VkDescriptorType type) {
    switch (type) {
        case VK_DESCRIPTOR_TYPE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            return true;
        default:
            return false;
    }
}

// Number of descriptors a binding contributes to maxPerSetDescriptors.
// Inline uniform block bindings count as one descriptor each regardless of
// the byte-sized descriptorCount.
inline uint32_t descriptor_binding_set_weight(VkDescriptorType type,
                                              uint32_t descriptor_count) {
    return type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
               ? 1u
               : descriptor_count;
}

// Input attachment aspect masks (maintenance2).  A render-pass input
// attachment aspect reference selects the aspect(s) of a color or
// depth/stencil image that shader reads are allowed to access.
inline VkImageAspectFlags present_aspects_for_format(bool has_color,
                                                     bool has_depth,
                                                     bool has_stencil) {
    VkImageAspectFlags m = 0;
    if (has_color) m |= VK_IMAGE_ASPECT_COLOR_BIT;
    if (has_depth) m |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (has_stencil) m |= VK_IMAGE_ASPECT_STENCIL_BIT;
    return m;
}

inline bool input_attachment_aspect_mask_ok(VkImageAspectFlags mask,
                                            VkImageAspectFlags present) {
    const VkImageAspectFlags known = VK_IMAGE_ASPECT_COLOR_BIT |
                                     VK_IMAGE_ASPECT_DEPTH_BIT |
                                     VK_IMAGE_ASPECT_STENCIL_BIT;
    return mask != 0 && (mask & ~known) == 0 && (mask & ~present) == 0;
}

// True when a depth/stencil aspect mask selects only aspects that exist in a
// combined or single-aspect depth/stencil format and is non-empty.
inline bool depth_stencil_aspect_mask_ok(VkImageAspectFlags mask,
                                         VkImageAspectFlags present) {
    const VkImageAspectFlags known =
        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    return mask != 0 && (mask & ~known) == 0 && (mask & ~present) == 0;
}

}  // namespace maint
}  // namespace vk11
}  // namespace aurora
