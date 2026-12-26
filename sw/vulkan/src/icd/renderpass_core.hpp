// Bounded Vulkan render-pass / input-attachment helpers shared by the ICD.
#ifndef AURORA_ICD_RENDERPASS_CORE_HPP
#define AURORA_ICD_RENDERPASS_CORE_HPP

#include <aurora/backend.hpp>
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
        default:
            return false;
    }
    if (out) *out = v;
    return true;
}

}  // namespace aurora_renderpass

#endif  // AURORA_ICD_RENDERPASS_CORE_HPP
