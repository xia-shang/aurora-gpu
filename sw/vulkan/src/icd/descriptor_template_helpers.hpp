// Internal helpers for descriptor set layout compatibility and descriptor
// update template raw-data decoding.  Included inside the ICD's anonymous
// namespace after LayoutBinding / VkDescriptorSetLayout_T /
// VkPipelineLayout_T / VkDescriptorUpdateTemplate_T are defined.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

inline bool mutable_type_lists_equal(const std::vector<VkDescriptorType>& a,
                                     const std::vector<VkDescriptorType>& b) {
    if (a.size() != b.size()) return false;
    std::vector<VkDescriptorType> as = a;
    std::vector<VkDescriptorType> bs = b;
    std::sort(as.begin(), as.end());
    std::sort(bs.begin(), bs.end());
    return as == bs;
}

inline bool layout_bindings_equivalent(const LayoutBinding& a,
                                       const LayoutBinding& b) {
    return a.binding == b.binding && a.type == b.type &&
           a.count == b.count && a.stages == b.stages &&
           a.flags == b.flags && a.variable_count == b.variable_count &&
           a.immutable_samplers == b.immutable_samplers &&
           mutable_type_lists_equal(a.mutable_types, b.mutable_types);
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

// ---------------------------------------------------------------------------
// Consecutive binding updates (Vulkan descriptor update rules, VUIDs
// 00317/00318/00321/00346/00348/00349/00355).
// ---------------------------------------------------------------------------

struct ConsecutiveBindingSegment {
    const LayoutBinding* binding = nullptr;
    uint32_t array_element = 0;
    uint32_t count = 0;
};

inline uint32_t effective_layout_binding_count(
    const LayoutBinding& lb,
    const std::map<uint32_t, uint32_t>& variable_counts) {
    if (!lb.variable_count) return lb.count;
    auto it = variable_counts.find(lb.binding);
    return it != variable_counts.end() ? it->second : lb.count;
}

inline bool consecutive_bindings_consistent(const LayoutBinding& a,
                                            const LayoutBinding& b) {
    return a.type == b.type && a.stages == b.stages && a.flags == b.flags &&
           a.variable_count == b.variable_count &&
           a.immutable_samplers.empty() == b.immutable_samplers.empty() &&
           mutable_type_lists_equal(a.mutable_types, b.mutable_types);
}

inline std::vector<const LayoutBinding*> sorted_layout_bindings(
    const std::vector<LayoutBinding>& bindings) {
    std::vector<const LayoutBinding*> sorted;
    sorted.reserve(bindings.size());
    for (const LayoutBinding& lb : bindings) sorted.push_back(&lb);
    std::sort(sorted.begin(), sorted.end(),
              [](const LayoutBinding* a, const LayoutBinding* b) {
                  return a->binding < b->binding;
              });
    return sorted;
}

// Resolve a descriptor range starting at (binding, array_element) with length
// count into one or more single-binding segments, following ascending layout
// bindings and skipping reserved zero-layout-count bindings.  Every non-zero
// binding crossed must have identical descriptorType, stageFlags, binding
// flags and immutable-sampler usage.  For inline uniform blocks, array_element
// and count are byte counts; other descriptor types use element counts.
inline bool resolve_consecutive_binding_segments(
    const std::vector<LayoutBinding>& bindings,
    const std::map<uint32_t, uint32_t>& variable_counts, uint32_t binding,
    uint32_t array_element, uint32_t count,
    std::vector<ConsecutiveBindingSegment>* out, std::string* error) {
    if (out) out->clear();
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    if (!out) return fail("null segment output");
    if (count == 0)
        return fail("descriptorCount must be greater than zero");
    const std::vector<const LayoutBinding*> sorted =
        sorted_layout_bindings(bindings);
    size_t start = sorted.size();
    for (size_t i = 0; i < sorted.size(); ++i)
        if (sorted[i]->binding == binding) {
            start = i;
            break;
        }
    if (start == sorted.size())
        return fail("binding " + std::to_string(binding) +
                    " is not declared by the descriptor set layout");
    const LayoutBinding& orig = *sorted[start];
    if (orig.count == 0)
        return fail("binding " + std::to_string(binding) +
                    " has descriptorCount 0 and cannot be updated");
    uint64_t offset = array_element;
    uint64_t remaining = count;
    size_t idx = start;
    while (remaining > 0) {
        if (idx >= sorted.size())
            return fail("descriptor range starting at binding " +
                        std::to_string(binding) + " element " +
                        std::to_string(array_element) + " of length " +
                        std::to_string(count) +
                        " exceeds the layout's consecutive bindings");
        const LayoutBinding* lb = sorted[idx];
        if (lb->count == 0) {
            ++idx;  // reserved zero-count binding is skipped
            continue;
        }
        if (lb != &orig && !consecutive_bindings_consistent(orig, *lb)) {
            return fail("descriptor range starting at binding " +
                        std::to_string(binding) + " element " +
                        std::to_string(array_element) + " of length " +
                        std::to_string(count) + " crosses binding " +
                        std::to_string(lb->binding) +
                        " which is not consecutive-consistent "
                        "(descriptorType/stageFlags/bindingFlags/"
                        "immutable-sampler usage differ)");
        }
        const uint64_t cap = effective_layout_binding_count(*lb, variable_counts);
        if (offset >= cap) {
            offset -= cap;
            ++idx;
            continue;
        }
        const uint64_t take = std::min<uint64_t>(remaining, cap - offset);
        out->push_back({lb, static_cast<uint32_t>(offset),
                        static_cast<uint32_t>(take)});
        remaining -= take;
        offset = 0;
        ++idx;
    }
    return true;
}

// Global linear descriptor index (in sorted-binding order) corresponding to
// (binding, array_element).  Used for cross-binding copy overlap checks.
inline bool linear_descriptor_offset(
    const std::vector<LayoutBinding>& bindings,
    const std::map<uint32_t, uint32_t>& variable_counts, uint32_t binding,
    uint32_t array_element, uint64_t* out) {
    uint64_t prefix = 0;
    const std::vector<const LayoutBinding*> sorted =
        sorted_layout_bindings(bindings);
    for (const LayoutBinding* lb : sorted) {
        if (lb->binding == binding) {
            if (out)
                *out = prefix + static_cast<uint64_t>(array_element);
            return true;
        }
        prefix += effective_layout_binding_count(*lb, variable_counts);
    }
    return false;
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
    out->writes.clear();
    out->payload.clear();
    const uintptr_t base = reinterpret_cast<uintptr_t>(pData);
    struct PlannedSegment {
        size_t entry_index = 0;
        const TemplateEntry* entry = nullptr;
        const LayoutBinding* binding = nullptr;
        uint32_t array_element = 0;
        uint32_t count = 0;
        uint32_t element_start = 0;
    };
    std::vector<PlannedSegment> plan;
    for (size_t i = 0; i < tmpl->entries.size(); ++i) {
        const TemplateEntry& e = tmpl->entries[i];
        const LayoutBinding* lb =
            find_template_layout_binding(tmpl->layout_bindings, e.dst_binding);
        if (!lb || lb->type != e.descriptor_type) {
            ICD_ERROR("%s: entry %zu binding %u no longer matches the "
                      "template layout", api, i, e.dst_binding);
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
        // A template entry may span consecutive consistent bindings
        // (VUID-VkDescriptorUpdateTemplateEntry-dstArrayElement-00355).
        std::vector<ConsecutiveBindingSegment> segments;
        std::string err;
        if (!resolve_consecutive_binding_segments(
                tmpl->layout_bindings, variable_counts, e.dst_binding,
                e.dst_array_element, e.descriptor_count, &segments, &err)) {
            ICD_ERROR("%s: entry %zu binding %u range [%u, +%u) is invalid: "
                      "%s", api, i, e.dst_binding, e.dst_array_element,
                      e.descriptor_count, err.c_str());
            return false;
        }
        uint32_t element_start = 0;
        for (const ConsecutiveBindingSegment& seg : segments) {
            PlannedSegment ps;
            ps.entry_index = i;
            ps.entry = &e;
            ps.binding = seg.binding;
            ps.array_element = seg.array_element;
            ps.count = seg.count;
            ps.element_start = element_start;
            plan.push_back(ps);
            element_start += seg.count;
        }
    }
    out->writes.resize(plan.size());
    out->payload.resize(plan.size());
    for (size_t k = 0; k < plan.size(); ++k) {
        const PlannedSegment& ps = plan[k];
        const TemplateEntry& e = *ps.entry;
        VkWriteDescriptorSet& w = out->writes[k];
        w = VkWriteDescriptorSet{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = dst_set;
        w.dstBinding = ps.binding->binding;
        w.dstArrayElement = ps.array_element;
        w.descriptorCount = ps.count;
        w.descriptorType = e.descriptor_type;
        const bool inline_type =
            e.descriptor_type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        if (inline_type) {
            out->payload[k].inline_block.sType =
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
            out->payload[k].inline_block.pNext = nullptr;
            out->payload[k].inline_block.dataSize = ps.count;
            out->payload[k].inline_block.pData = reinterpret_cast<void*>(
                base + e.offset + ps.element_start);
            w.pNext = &out->payload[k].inline_block;
            continue;
        }
        const uintptr_t span_start =
            base + e.offset +
            static_cast<uintptr_t>(ps.element_start) *
                static_cast<uintptr_t>(e.stride);
        if (aurora::descriptors::is_buffer(e.descriptor_type)) {
            out->payload[k].buffers.resize(ps.count);
            for (uint32_t j = 0; j < ps.count; ++j) {
                const uintptr_t p =
                    span_start +
                    static_cast<uintptr_t>(j) *
                        static_cast<uintptr_t>(e.stride);
                std::memcpy(&out->payload[k].buffers[j],
                            reinterpret_cast<const void*>(p),
                            sizeof(VkDescriptorBufferInfo));
            }
            w.pBufferInfo = out->payload[k].buffers.data();
        } else if (aurora::descriptors::is_image_info(e.descriptor_type)) {
            out->payload[k].images.resize(ps.count);
            for (uint32_t j = 0; j < ps.count; ++j) {
                const uintptr_t p =
                    span_start +
                    static_cast<uintptr_t>(j) *
                        static_cast<uintptr_t>(e.stride);
                std::memcpy(&out->payload[k].images[j],
                            reinterpret_cast<const void*>(p),
                            sizeof(VkDescriptorImageInfo));
            }
            w.pImageInfo = out->payload[k].images.data();
        } else if (aurora::descriptors::is_texel_buffer(e.descriptor_type)) {
            out->payload[k].texels.resize(ps.count);
            for (uint32_t j = 0; j < ps.count; ++j) {
                const uintptr_t p =
                    span_start +
                    static_cast<uintptr_t>(j) *
                        static_cast<uintptr_t>(e.stride);
                std::memcpy(&out->payload[k].texels[j],
                            reinterpret_cast<const void*>(p),
                            sizeof(VkBufferView));
            }
            w.pTexelBufferView = out->payload[k].texels.data();
        } else {
            ICD_ERROR("%s: entry %zu binding %u unsupported descriptorType "
                      "%d", api, ps.entry_index, e.dst_binding,
                      static_cast<int>(e.descriptor_type));
            return false;
        }
    }
    return true;
}
