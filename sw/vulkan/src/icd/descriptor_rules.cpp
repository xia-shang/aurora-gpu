#include "descriptor_rules.hpp"

#include <limits>

namespace aurora {
namespace descriptors {

bool type_supported(VkDescriptorType type) {
    switch (type) {
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        case VK_DESCRIPTOR_TYPE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
            return true;
        default:
            return false;
    }
}

bool is_buffer(VkDescriptorType type) {
    return type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
           type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
           type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
           type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
}

bool is_dynamic_buffer(VkDescriptorType type) {
    return type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
           type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
}

bool is_image_info(VkDescriptorType type) {
    return type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
           type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
           type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
           type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
           type == VK_DESCRIPTOR_TYPE_SAMPLER;
}

bool is_texel_buffer(VkDescriptorType type) {
    return type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
           type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
}

bool is_inline_uniform_block(VkDescriptorType type) {
    return type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
}

bool is_mutable_descriptor_type(VkDescriptorType type) {
    return type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
}

bool mutable_list_type_supported(VkDescriptorType type) {
    switch (type) {
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        case VK_DESCRIPTOR_TYPE_SAMPLER:
            return true;
        default:
            return false;
    }
}

bool supports_immutable_samplers(VkDescriptorType type) {
    return type == VK_DESCRIPTOR_TYPE_SAMPLER ||
           type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
}

bool update_template_element_size(VkDescriptorType type, size_t* out) {
    if (!out) return false;
    if (is_buffer(type)) {
        *out = sizeof(VkDescriptorBufferInfo);
        return true;
    }
    if (is_image_info(type)) {
        *out = sizeof(VkDescriptorImageInfo);
        return true;
    }
    if (is_texel_buffer(type)) {
        *out = sizeof(VkBufferView);
        return true;
    }
    return false;
}

bool template_entry_span_fits(size_t offset, size_t stride, uint32_t count,
                              size_t element_size) {
    if (count == 0) return false;
    const size_t max = std::numeric_limits<size_t>::max();
    if (element_size > max - offset) return false;
    if (count > 1) {
        const size_t n = count - 1;
        if (stride > 0) {
            const size_t room = max - offset - element_size;
            if (n > room / stride) return false;
        }
    }
    return true;
}

bool template_inline_span_fits(size_t offset, uint32_t count) {
    if (count == 0) return false;
    return offset <= std::numeric_limits<size_t>::max() - count;
}

bool template_pointer_span_fits(uintptr_t base, size_t offset, size_t stride,
                                uint32_t count, size_t element_size,
                                bool inline_uniform_block) {
    const uintptr_t max = std::numeric_limits<uintptr_t>::max();
    if (offset > max - base) return false;
    const uintptr_t start = base + offset;
    if (inline_uniform_block)
        return static_cast<uintptr_t>(count) <= max - start;
    if (count == 0) return false;
    if (element_size > max - start) return false;
    if (count > 1) {
        const uintptr_t n = static_cast<uintptr_t>(count - 1);
        if (stride > 0) {
            const uintptr_t room = max - start - element_size;
            if (n > room / static_cast<uintptr_t>(stride)) return false;
        }
        const uintptr_t delta = n * static_cast<uintptr_t>(stride);
        if (delta > max - start - element_size) return false;
    }
    return true;
}

PoolBindingUsage pool_binding_usage(VkDescriptorType type,
                                    uint32_t layout_descriptor_count,
                                    bool variable_count,
                                    uint32_t requested_variable_count) {
    PoolBindingUsage usage;
    usage.type = type;
    if (is_inline_uniform_block(type)) {
        if (layout_descriptor_count == 0) return usage;  // reserved binding
        if (variable_count && layout_descriptor_count == 0) return usage;
        const uint32_t bytes = variable_count ? requested_variable_count
                                              : layout_descriptor_count;
        usage.count = bytes;
        usage.inline_bytes = bytes;
        usage.inline_binding = bytes > 0;
        return usage;
    }
    if (layout_descriptor_count == 0) return usage;  // reserved binding
    usage.count =
        variable_count ? requested_variable_count : layout_descriptor_count;
    return usage;
}

}  // namespace descriptors
}  // namespace aurora
