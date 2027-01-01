// Bounded Vulkan render-pass / input-attachment helpers shared by the ICD.
#ifndef AURORA_ICD_RENDERPASS_CORE_HPP
#define AURORA_ICD_RENDERPASS_CORE_HPP

#include <aurora/backend.hpp>
#include <aurora/format_info.hpp>
#include <vulkan/vulkan.h>

namespace aurora_renderpass {

// Layouts accepted for an input attachment view/descriptor in the bounded
// synchronous-backend subset.
inline bool is_supported_input_layout(VkImageLayout layout) {
    return layout == VK_IMAGE_LAYOUT_GENERAL ||
           layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
           layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
           layout ==
               VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL ||
           layout ==
               VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL ||
           layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
           layout == VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL;
}

// Map an input-attachment colour format to the TEX descriptor format used by
// the AISA TEX/TLD read path.  Formats outside the bounded TEX formats are
// rejected loudly instead of reading the wrong component layout.
inline bool input_attachment_tex_format(VkFormat format, uint32_t* out) {
    uint32_t v = 0;
    switch (format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_UNORM:
            v = aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM;
            break;
        case VK_FORMAT_R8G8B8A8_SRGB:
            v = aurora::abi::TEXTURE_FORMAT_RGBA8_SRGB;
            break;
        case VK_FORMAT_R8G8B8A8_UINT:
            v = aurora::abi::TEXTURE_FORMAT_RGBA8_UINT;
            break;
        case VK_FORMAT_R8G8B8A8_SINT:
            v = aurora::abi::TEXTURE_FORMAT_RGBA8_SINT;
            break;
        case VK_FORMAT_R8_UNORM:
            v = aurora::abi::TEXTURE_FORMAT_R8_UNORM;
            break;
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            // Depth/stencil input attachments carry a magic VkFormat code;
            // the descriptor builder adds the depth/stencil aspect selector.
            v = aurora::abi::TEXTURE_FORMAT_VULKAN_MAGIC |
                static_cast<uint32_t>(format);
            break;
        default:
            // The generic sampled-format descriptor encoding carries a
            // Vulkan format code and is decoded by the host/RTL texture path
            // for every implemented sampled colour format (UNORM/SNORM/float/
            // uint/sint, packed formats, sRGB and compressed formats).
            if (aurora::fmt::is_implemented_color_format(format)) {
                v = aurora::abi::texture_format_vulkan_magic(format);
                break;
            }
            return false;
    }
    if (out) *out = v;
    return true;
}

// Map a bounded depth/stencil input-attachment view and selected aspect to
// the additive RTL TMU descriptor format ID.  Unsupported format/aspect
// combinations return false so the draw fails loudly instead of running an
// illegal descriptor.
inline bool input_attachment_rtl_depth_format(VkFormat format,
                                               VkImageAspectFlags aspect,
                                               uint32_t* out) {
    const bool depth = (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    const bool stencil = (aspect & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    if (depth == stencil) return false;  // exactly one aspect
    uint32_t v = 0;
    switch (format) {
        case VK_FORMAT_D16_UNORM:
            v = depth ? aurora::abi::TEXTURE_FORMAT_INPUT_D16_DEPTH : 0;
            break;
        case VK_FORMAT_D32_SFLOAT:
            v = depth ? aurora::abi::TEXTURE_FORMAT_INPUT_D32_DEPTH : 0;
            break;
        case VK_FORMAT_X8_D24_UNORM_PACK32:
            v = depth ? aurora::abi::TEXTURE_FORMAT_INPUT_X8D24_DEPTH : 0;
            break;
        case VK_FORMAT_S8_UINT:
            v = stencil ? aurora::abi::TEXTURE_FORMAT_INPUT_S8_STENCIL : 0;
            break;
        case VK_FORMAT_D24_UNORM_S8_UINT:
            v = depth ? aurora::abi::TEXTURE_FORMAT_INPUT_D24S8_DEPTH
                      : aurora::abi::TEXTURE_FORMAT_INPUT_D24S8_STENCIL;
            break;
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            v = depth ? aurora::abi::TEXTURE_FORMAT_INPUT_D32S8_DEPTH
                      : aurora::abi::TEXTURE_FORMAT_INPUT_D32S8_STENCIL;
            break;
        default:
            return false;
    }
    if (out) *out = v;
    return true;
}

}  // namespace aurora_renderpass

#endif  // AURORA_ICD_RENDERPASS_CORE_HPP
