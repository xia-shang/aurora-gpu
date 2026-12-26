// Internal helpers for descriptor set layout compatibility and descriptor
// update template raw-data decoding.  Included inside the ICD's anonymous
// namespace after LayoutBinding / VkDescriptorSetLayout_T /
// VkPipelineLayout_T / VkDescriptorUpdateTemplate_T are defined.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

inline bool layout_bindings_equivalent(const LayoutBinding& a,
                                       const LayoutBinding& b) {
    return a.binding == b.binding && a.type == b.type &&
           a.count == b.count && a.stages == b.stages &&
           a.flags == b.flags && a.variable_count == b.variable_count &&
           a.immutable_samplers == b.immutable_samplers;
}

inline bool layout_bindings_vector_equivalent(std::vector<LayoutBinding> a,
                                              std::vector<LayoutBinding> b) {
    if (a.size() != b.size()) return false;
    auto by_binding = [](const LayoutBinding& x, const LayoutBinding& y) {
        return x.binding < y.binding;
    };
    std::sort(a.begin(), a.end(), by_binding);
    std::sort(b.begin(), b.end(), by_binding);
    for (size_t i = 0; i < a.size(); ++i)
        if (!layout_bindings_equivalent(a[i], b[i])) return false;
    return true;
}

// Descriptor set layout compatibility for descriptor-set update templates,
// push descriptors and pipeline-layout compatibility checks: identical
// bindings/types/counts/stages/binding-flags/immutable-samplers and layout
// flags.  Binding declaration order is not semantically significant.
inline bool descriptor_set_layouts_equivalent(
    const VkDescriptorSetLayout_T* a, const VkDescriptorSetLayout_T* b) {
    if (a == b) return true;
    if (!a || !b) return false;
    if (a->flags != b->flags) return false;
    return layout_bindings_vector_equivalent(a->bindings, b->bindings);
}

inline DescriptorLayoutSnapshot snapshot_descriptor_set_layout(
    const VkDescriptorSetLayout_T* layout) {
    DescriptorLayoutSnapshot snap;
    if (!layout) return snap;
    snap.flags = layout->flags;
    snap.bindings = layout->bindings;
    return snap;
}

inline bool layout_snapshot_matches(const DescriptorLayoutSnapshot& snap,
                                    const VkDescriptorSetLayout_T* layout) {
    if (!layout) return false;
    if (snap.flags != layout->flags) return false;
    return layout_bindings_vector_equivalent(snap.bindings, layout->bindings);
}

inline bool pipeline_layout_matches_snapshots(
    const VkPipelineLayout_T* layout,
    const std::vector<DescriptorLayoutSnapshot>& snaps) {
    if (!layout) return false;
    if (layout->set_layouts.size() != snaps.size()) return false;
    for (size_t i = 0; i < snaps.size(); ++i)
        if (!layout_snapshot_matches(snaps[i], layout->set_layouts[i]))
            return false;
    return true;
}

inline const LayoutBinding* find_template_layout_binding(
    const std::vector<LayoutBinding>& bindings, uint32_t binding) {
    for (const LayoutBinding& lb : bindings)
        if (lb.binding == binding) return &lb;
    return nullptr;
}

inline bool template_layout_matches(const VkDescriptorUpdateTemplate_T* tmpl,
                                    const VkDescriptorSetLayout_T* layout) {
    if (!tmpl || !layout) return false;
    if (layout->flags != tmpl->layout_flags) return false;
    return layout_bindings_vector_equivalent(tmpl->layout_bindings,
                                             layout->bindings);
}

// Decoded pData payloads + VkWriteDescriptorSet array for one template
// application.  The writes point into payload, so a TemplateWriteBatch must
// stay alive (and not be moved/copied) until the writes have been consumed.
struct TemplateWriteBatch {
    struct Payload {
        std::vector<VkDescriptorBufferInfo> buffers;
        std::vector<VkDescriptorImageInfo> images;
        std::vector<VkBufferView> texels;
        VkWriteDescriptorSetInlineUniformBlock inline_block{};
    };
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<Payload> payload;
};

inline bool build_template_writes(const VkDescriptorUpdateTemplate_T* tmpl,
                                  const std::map<uint32_t, uint32_t>& variable_counts,
                                  const void* pData, VkDescriptorSet dst_set,
                                  const char* api,
                                  TemplateWriteBatch* out) {
    if (!tmpl || !pData || !out) return false;
    const size_t entry_count = tmpl->entries.size();
    out->writes.clear();
    out->writes.resize(entry_count);
    out->payload.clear();
    out->payload.resize(entry_count);
    const uintptr_t base = reinterpret_cast<uintptr_t>(pData);
    for (size_t i = 0; i < entry_count; ++i) {
        const TemplateEntry& e = tmpl->entries[i];
        const LayoutBinding* lb =
            find_template_layout_binding(tmpl->layout_bindings, e.dst_binding);
        if (!lb || lb->type != e.descriptor_type) {
            ICD_ERROR("%s: entry %zu binding %u no longer matches the "
                      "template layout", api, i, e.dst_binding);
            return false;
        }
        uint32_t capacity = lb->count;
        auto vit = variable_counts.find(e.dst_binding);
        if (vit != variable_counts.end()) capacity = vit->second;
        const uint64_t end =
            static_cast<uint64_t>(e.dst_array_element) + e.descriptor_count;
        if (e.descriptor_count == 0 || end > capacity) {
            ICD_ERROR("%s: entry %zu binding %u range [%u, +%u) exceeds "
                      "destination capacity %u", api, i, e.dst_binding,
                      e.dst_array_element, e.descriptor_count, capacity);
            return false;
        }
        const bool inline_type =
            e.descriptor_type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        if (!aurora::descriptors::template_pointer_span_fits(
                base, e.offset, e.stride, e.descriptor_count, e.element_size,
                inline_type)) {
            ICD_ERROR("%s: entry %zu binding %u offset/stride arithmetic "
                      "overflows from pData", api, i, e.dst_binding);
            return false;
        }
        VkWriteDescriptorSet& w = out->writes[i];
        w = VkWriteDescriptorSet{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = dst_set;
        w.dstBinding = e.dst_binding;
        w.dstArrayElement = e.dst_array_element;
        w.descriptorCount = e.descriptor_count;
        w.descriptorType = e.descriptor_type;
        const uintptr_t entry_base = base + e.offset;
        if (inline_type) {
            out->payload[i].inline_block.sType =
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
            out->payload[i].inline_block.dataSize = e.descriptor_count;
            out->payload[i].inline_block.pData = reinterpret_cast<void*>(
                static_cast<uintptr_t>(entry_base));
            w.pNext = &out->payload[i].inline_block;
            continue;
        }
        if (aurora::descriptors::is_buffer(e.descriptor_type)) {
            out->payload[i].buffers.resize(e.descriptor_count);
            for (uint32_t j = 0; j < e.descriptor_count; ++j) {
                const uintptr_t p = entry_base +
                                    static_cast<uintptr_t>(j) *
                                        static_cast<uintptr_t>(e.stride);
                std::memcpy(&out->payload[i].buffers[j],
                            reinterpret_cast<const void*>(p),
                            sizeof(VkDescriptorBufferInfo));
            }
            w.pBufferInfo = out->payload[i].buffers.data();
        } else if (aurora::descriptors::is_image_info(e.descriptor_type)) {
            out->payload[i].images.resize(e.descriptor_count);
            for (uint32_t j = 0; j < e.descriptor_count; ++j) {
                const uintptr_t p = entry_base +
                                    static_cast<uintptr_t>(j) *
                                        static_cast<uintptr_t>(e.stride);
                std::memcpy(&out->payload[i].images[j],
                            reinterpret_cast<const void*>(p),
                            sizeof(VkDescriptorImageInfo));
            }
            w.pImageInfo = out->payload[i].images.data();
        } else if (aurora::descriptors::is_texel_buffer(e.descriptor_type)) {
            out->payload[i].texels.resize(e.descriptor_count);
            for (uint32_t j = 0; j < e.descriptor_count; ++j) {
                const uintptr_t p = entry_base +
                                    static_cast<uintptr_t>(j) *
                                        static_cast<uintptr_t>(e.stride);
                std::memcpy(&out->payload[i].texels[j],
                            reinterpret_cast<const void*>(p),
                            sizeof(VkBufferView));
            }
            w.pTexelBufferView = out->payload[i].texels.data();
        } else {
            ICD_ERROR("%s: entry %zu binding %u unsupported descriptorType "
                      "%d", api, i, e.dst_binding,
                      static_cast<int>(e.descriptor_type));
            return false;
        }
    }
    return true;
}
