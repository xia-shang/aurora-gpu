// Pure Vulkan descriptor validation / accounting rules shared by the Aurora
// ICD.  Kept separate from the large entry-point translation unit so the
// descriptor type matrix, descriptor-update-template span arithmetic and
// descriptor-pool accounting can be reviewed and tested in isolation.
#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace aurora {
namespace descriptors {

// True for every descriptor type this ICD accepts in a descriptor set layout,
// pool or write/copy/template update.
bool type_supported(VkDescriptorType type);
bool is_buffer(VkDescriptorType type);
bool is_dynamic_buffer(VkDescriptorType type);
bool is_image_info(VkDescriptorType type);
bool is_texel_buffer(VkDescriptorType type);
bool is_inline_uniform_block(VkDescriptorType type);
// VK_DESCRIPTOR_TYPE_MUTABLE_EXT (VK_EXT_mutable_descriptor_type): a layout
// binding or pool size whose active concrete type is selected by writes/copies.
bool is_mutable_descriptor_type(VkDescriptorType type);
// True when a concrete descriptor type is a supported element of a
// VkMutableDescriptorTypeListEXT / pool list for this ICD.  Dynamic buffers,
// inline uniform blocks and MUTABLE_EXT itself are forbidden by the spec; types
// outside the bounded Aurora descriptor subset are rejected loudly.
bool mutable_list_type_supported(VkDescriptorType type);
// VK_DESCRIPTOR_TYPE_SAMPLER / COMBINED_IMAGE_SAMPLER support immutable
// samplers in VkDescriptorSetLayoutBinding::pImmutableSamplers.
bool supports_immutable_samplers(VkDescriptorType type);

// Size in pData of one element of a descriptor update template entry.
// Returns false for descriptor types that are not valid in a template (or
// inline uniform blocks, whose element size is byte-granular and handled by
// the caller).
bool update_template_element_size(VkDescriptorType type, size_t* out);

// Address-arithmetic overflow checks for descriptor update template entries.
bool template_entry_span_fits(size_t offset, size_t stride, uint32_t count,
                              size_t element_size);
bool template_inline_span_fits(size_t offset, uint32_t count);
bool template_pointer_span_fits(uintptr_t base, size_t offset, size_t stride,
                                uint32_t count, size_t element_size,
                                bool inline_uniform_block);

// Descriptor pool accounting: one layout binding consumes descriptorCount
// descriptors of its type, or for a variable-sized binding the allocation's
// requested count (which may be zero).  Inline uniform blocks consume a byte
// capacity from the pool's VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK entry and
// one maxInlineUniformBlockBindings slot (unless the binding is a reserved
// descriptorCount==0 placeholder).
struct PoolBindingUsage {
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    uint32_t count = 0;
    bool inline_binding = false;
    uint32_t inline_bytes = 0;
};

PoolBindingUsage pool_binding_usage(VkDescriptorType type,
                                    uint32_t layout_descriptor_count,
                                    bool variable_count,
                                    uint32_t requested_variable_count);

}  // namespace descriptors
}  // namespace aurora
