// Pipeline layout slot assignment and compute dispatch constant-bank construction.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"
#include <aurora/tex_formats.hpp>

namespace aurora_icd {

// ---------------------------------------------------------------------------
// Pipeline layout slot assignment and dispatch constant-bank construction
// ---------------------------------------------------------------------------

const LayoutBinding* find_layout_binding(const VkPipelineLayout_T* layout,
                                         uint32_t set, uint32_t binding);

VkResult assign_pipeline_layout_slots(VkPipelineLayout_T* layout) {
    struct B {
        uint32_t set;
        uint32_t binding;
    };
    std::vector<B> bindings;
    std::set<std::pair<uint32_t, uint32_t>> seen;
    for (uint32_t s = 0; s < layout->set_layouts.size(); ++s) {
        VkDescriptorSetLayout_T* sl = layout->set_layouts[s];
        if (!sl) {
            ICD_ERROR("pipeline layout has a null descriptor set layout");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (const LayoutBinding& lb : sl->bindings) {
            if (!seen.insert({s, lb.binding}).second) {
                ICD_ERROR("duplicate descriptor binding %u in set %u", lb.binding,
                          s);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            bindings.push_back({s, lb.binding});
        }
    }
    std::sort(bindings.begin(), bindings.end(),
              [](const B& x, const B& y) {
                  if (x.set != y.set) return x.set < y.set;
                  return x.binding < y.binding;
              });
    auto layout_has_mutable_type = [](const LayoutBinding* lb,
                                      VkDescriptorType type) -> bool {
        return lb->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
               std::find(lb->mutable_types.begin(), lb->mutable_types.end(),
                         type) != lb->mutable_types.end();
    };
    auto image_array_extra = [&](const LayoutBinding* lb) -> uint32_t {
        bool image_or_texel_array_type = false;
        const VkDescriptorType image_texel_types[] = {
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
            VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
        };
        for (VkDescriptorType t : image_texel_types) {
            if (lb->type == t || layout_has_mutable_type(lb, t)) {
                image_or_texel_array_type = true;
                break;
            }
        }
        return (image_or_texel_array_type && lb->count > 1) ? 1u : 0u;
    };
    uint32_t slots = 0;
    for (const B& b : bindings) {
        const LayoutBinding* lb = find_layout_binding(layout, b.set, b.binding);
        if (!lb) {
            ICD_ERROR("internal error: missing layout binding");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // Inline uniform blocks are not 16-byte descriptor slots; their data
        // lives in the constant-bank inline table assigned below.
        if (lb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) continue;
        slots += (lb->count ? lb->count : 1) + image_array_extra(lb);
    }
    if (slots > aurora::abi::DESCRIPTOR_MAX_SLOTS) {
        ICD_ERROR("pipeline layout uses %u descriptor slots, max is %u", slots,
                  aurora::abi::DESCRIPTOR_MAX_SLOTS);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    layout->inline_offsets.clear();
    layout->inline_sizes.clear();
    uint32_t cursor = 0;
    uint32_t inline_cursor = 0;
    uint32_t stage_inline[3] = {0, 0, 0};
    for (const B& b : bindings) {
        const LayoutBinding* lb = find_layout_binding(layout, b.set, b.binding);
        if (lb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
            // Count per-stage inline uniform blocks against the physical
            // limit before assigning capacity.
            uint32_t stage_mask = 0;
            if (lb->stages == VK_SHADER_STAGE_ALL ||
                lb->stages == VK_SHADER_STAGE_ALL_GRAPHICS)
                stage_mask = 0x7u;
            else {
                if (lb->stages & VK_SHADER_STAGE_VERTEX_BIT)
                    stage_mask |= 1u;
                if (lb->stages & VK_SHADER_STAGE_FRAGMENT_BIT)
                    stage_mask |= 2u;
                if (lb->stages & VK_SHADER_STAGE_COMPUTE_BIT)
                    stage_mask |= 4u;
            }
            for (uint32_t st = 0; st < 3; ++st) {
                if (stage_mask & (1u << st)) {
                    if (++stage_inline[st] >
                        kMaxPerStageInlineUniformBlocks) {
                        ICD_ERROR("pipeline layout exceeds "
                                  "maxPerStageDescriptorInlineUniformBlocks "
                                  "%u (set %u binding %u)",
                                  kMaxPerStageInlineUniformBlocks, b.set,
                                  b.binding);
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                }
            }
            // Align each block start to 16 bytes so vector members naturally
            // stay within a single aligned constant-bank range.
            inline_cursor = (inline_cursor + 15u) & ~15u;
            const uint32_t size = lb->count;
            if (size == 0 || (size % 4) != 0) {
                ICD_ERROR("inline uniform block set %u binding %u has invalid "
                          "descriptorCount %u (must be a nonzero multiple of "
                          "4)", b.set, b.binding, size);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (size > kMaxInlineUniformBlockSize) {
                ICD_ERROR("inline uniform block set %u binding %u is %u "
                          "bytes, maxInlineUniformBlockSize is %u", b.set,
                          b.binding, size, kMaxInlineUniformBlockSize);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (inline_cursor > aurora::abi::INLINE_UNIFORM_CAPACITY ||
                size > aurora::abi::INLINE_UNIFORM_CAPACITY - inline_cursor) {
                ICD_ERROR("pipeline layout inline uniform data (%u bytes) "
                          "exceeds the %u-byte constant-bank inline table",
                          inline_cursor + size,
                          aurora::abi::INLINE_UNIFORM_CAPACITY);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            layout->inline_offsets[{b.set, b.binding}] =
                aurora::abi::INLINE_UNIFORM_TABLE + inline_cursor;
            layout->inline_sizes[{b.set, b.binding}] = size;
            inline_cursor += size;
            continue;
        }
        const uint32_t stride =
            (lb->count ? lb->count : 1) + image_array_extra(lb);
        const bool needs_tex_table =
            lb->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
            lb->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
            lb->type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
            layout_has_mutable_type(
                lb, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) ||
            layout_has_mutable_type(
                lb, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) ||
            layout_has_mutable_type(
                lb, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        if (needs_tex_table &&
            cursor + stride > aurora::abi::TEXTURE_DESCRIPTOR_MAX) {
            ICD_ERROR("pipeline layout sampled-image descriptors end at "
                      "slot %u, max is %u", cursor + stride,
                      aurora::abi::TEXTURE_DESCRIPTOR_MAX);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const bool needs_storage_table =
            lb->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
            lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
            lb->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
            layout_has_mutable_type(lb, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) ||
            layout_has_mutable_type(
                lb, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) ||
            layout_has_mutable_type(
                lb, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
        if (needs_storage_table &&
            cursor + stride > aurora::abi::STORAGE_IMAGE_DESCRIPTOR_MAX) {
            ICD_ERROR("pipeline layout storage-image/texel-buffer descriptors "
                      "end at slot %u, max is %u", cursor + stride,
                      aurora::abi::STORAGE_IMAGE_DESCRIPTOR_MAX);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        layout->slot_offsets[{b.set, b.binding}] =
            aurora::abi::DESCRIPTOR_TABLE +
            cursor * aurora::abi::DESCRIPTOR_SLOT_BYTES;
        cursor += stride;
    }
    return VK_SUCCESS;
}

// Populate the bounded descriptorCount map consumed by the compiler for
// runtime-sized descriptor arrays (OpTypeRuntimeArray), and the inline
// uniform block constant-bank offsets/capacities.  Fixed arrays still take
// their length from SPIR-V and are checked against the layout after
// compilation.
void collect_binding_counts(const VkPipelineLayout_T* layout,
                            aurora::CompileOptions* opts) {
    if (!layout || !opts) return;
    for (uint32_t s = 0; s < layout->set_layouts.size(); ++s) {
        const VkDescriptorSetLayout_T* sl = layout->set_layouts[s];
        if (!sl) continue;
        for (const LayoutBinding& lb : sl->bindings) {
            if (lb.type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
                auto it = layout->inline_offsets.find({s, lb.binding});
                auto sit = layout->inline_sizes.find({s, lb.binding});
                if (it != layout->inline_offsets.end() &&
                    sit != layout->inline_sizes.end()) {
                    opts->inline_uniform_offsets[{s, lb.binding}] = it->second;
                    opts->inline_uniform_sizes[{s, lb.binding}] = sit->second;
                }
            } else {
                opts->binding_counts[{s, lb.binding}] = lb.count;
            }
        }
    }
}

const LayoutBinding* find_layout_binding(const VkPipelineLayout_T* layout,
                                         uint32_t set, uint32_t binding) {
    if (!layout || set >= layout->set_layouts.size()) return nullptr;
    const VkDescriptorSetLayout_T* sl = layout->set_layouts[set];
    if (!sl) return nullptr;
    for (const LayoutBinding& lb : sl->bindings)
        if (lb.binding == binding) return &lb;
    return nullptr;
}

// Expand the wildcard stage masks accepted by the bounded layout/pipeline
// contract to the shader stages this ICD actually implements.  ALL_GRAPHICS
// and ALL are valid Vulkan shader-stage masks, but geometry/tessellation and
// other stages are not implemented, so they cover only the supported subset.
VkShaderStageFlags effective_push_stage_mask(VkShaderStageFlags flags) {
    const VkShaderStageFlags supported =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
        VK_SHADER_STAGE_COMPUTE_BIT;
    if (flags == VK_SHADER_STAGE_ALL) return supported;
    if (flags == VK_SHADER_STAGE_ALL_GRAPHICS)
        return VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    return flags;
}

// True when every byte in [begin, end) is covered by some declared push
// constant range whose stage mask includes `stage_bit`.
bool push_constant_stage_range_covered(const VkPipelineLayout_T* layout,
                                       VkShaderStageFlags stage_bit,
                                       uint32_t begin, uint32_t end) {
    if (!layout || end <= begin) return end <= begin;
    for (uint32_t byte = begin; byte < end; ++byte) {
        bool covered = false;
        for (const VkPushConstantRange& r : layout->push_ranges) {
            if ((effective_push_stage_mask(r.stageFlags) & stage_bit) == 0)
                continue;
            if (byte >= r.offset && byte < r.offset + r.size) {
                covered = true;
                break;
            }
        }
        if (!covered) return false;
    }
    return true;
}

bool validate_pipeline_creation_feedback(
    const VkPipelineCreationFeedbackCreateInfo* fb, uint32_t stage_count) {
    if (!fb) return true;
    if (!fb->pPipelineCreationFeedback) {
        ICD_ERROR("pipeline creation feedback: null "
                  "pPipelineCreationFeedback");
        return false;
    }
    if (fb->pipelineStageCreationFeedbackCount > stage_count) {
        ICD_ERROR("pipeline creation feedback: stage count %u exceeds the "
                  "pipeline stage count %u",
                  fb->pipelineStageCreationFeedbackCount, stage_count);
        return false;
    }
    if (fb->pipelineStageCreationFeedbackCount > 0 &&
        !fb->pPipelineStageCreationFeedbacks) {
        ICD_ERROR("pipeline creation feedback: null "
                  "pPipelineStageCreationFeedbacks with count %u",
                  fb->pipelineStageCreationFeedbackCount);
        return false;
    }
    return true;
}

// Publish host-measured creation feedback.  Pipeline and stage durations are
// steady_clock nanoseconds measured by the callers around the per-pipeline
// create operation and each stage's SPIR-V->AISA compile/lower call.  The
// bounded pipeline cache stores no serialized pipeline blobs and always
// recompiles, and base pipelines are accepted only as hints, so no cache-hit
// or base-pipeline acceleration bits are claimed: VALID is the only flag.
void apply_pipeline_creation_feedback(
    const VkPipelineCreationFeedbackCreateInfo* fb, uint32_t stage_count,
    uint64_t pipeline_duration_ns, const uint64_t* stage_duration_ns) {
    if (!fb) return;
    if (fb->pPipelineCreationFeedback) {
        fb->pPipelineCreationFeedback->flags =
            VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT;
        fb->pPipelineCreationFeedback->duration = pipeline_duration_ns;
    }
    const uint32_t count =
        std::min(fb->pipelineStageCreationFeedbackCount, stage_count);
    if (fb->pPipelineStageCreationFeedbacks) {
        for (uint32_t i = 0; i < count; ++i) {
            fb->pPipelineStageCreationFeedbacks[i].flags =
                VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT;
            fb->pPipelineStageCreationFeedbacks[i].duration =
                stage_duration_ns ? stage_duration_ns[i] : 0;
        }
    }
}

// Rejects a shader/layout descriptor-type mismatch instead of silently
// treating a storage image as a sampled image (or vice versa).  This is the
// pipeline-layout half of the storage-image validation; the runtime half
// checks usage bits, layout and format at dispatch.
bool validate_used_binding_kinds(const VkPipelineLayout_T* layout,
                                 const std::vector<aurora::BindingSlot>& used,
                                 std::string* error) {
    for (const aurora::BindingSlot& b : used) {
        const LayoutBinding* lb =
            find_layout_binding(layout, b.set, b.binding);
        if (!lb) {
            *error = "descriptor set " + std::to_string(b.set) + " binding " +
                     std::to_string(b.binding) +
                     " is used by the shader but missing from the pipeline "
                     "layout";
            return false;
        }
        const bool mutable_binding =
            lb->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
        auto accepts = [&](VkDescriptorType concrete) {
            if (mutable_binding)
                return std::find(lb->mutable_types.begin(),
                                 lb->mutable_types.end(),
                                 concrete) != lb->mutable_types.end();
            return lb->type == concrete;
        };
        bool ok = false;
        const char* want = "";
        switch (b.kind) {
            case aurora::BindingSlot::Kind::Buffer:
                ok = accepts(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) ||
                     (!mutable_binding &&
                      lb->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
                want = "storage buffer";
                break;
            case aurora::BindingSlot::Kind::UniformBuffer:
                ok = accepts(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) ||
                     (!mutable_binding &&
                      lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
                want = "uniform buffer";
                break;
            case aurora::BindingSlot::Kind::InlineUniformBlock:
                ok = accepts(VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK);
                want = "inline uniform block";
                break;
            case aurora::BindingSlot::Kind::SampledImage:
                if (b.separate_image) {
                    ok = accepts(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
                    want = "separate sampled image (SAMPLED_IMAGE)";
                } else {
                    ok = accepts(
                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) ||
                         accepts(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
                    want = "combined/sampled image";
                }
                break;
            case aurora::BindingSlot::Kind::Sampler:
                ok = accepts(VK_DESCRIPTOR_TYPE_SAMPLER);
                want = "separate sampler";
                break;
            case aurora::BindingSlot::Kind::StorageImage:
                ok = accepts(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
                want = "storage image";
                break;
            case aurora::BindingSlot::Kind::InputAttachment:
                ok = accepts(VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
                want = "input attachment";
                break;
            case aurora::BindingSlot::Kind::UniformTexelBuffer:
                ok = accepts(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER);
                want = "uniform texel buffer";
                break;
            case aurora::BindingSlot::Kind::StorageTexelBuffer:
                ok = accepts(VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
                want = "storage texel buffer";
                break;
        }
        if (!ok) {
            *error = "descriptor set " + std::to_string(b.set) + " binding " +
                     std::to_string(b.binding) + " is declared with type " +
                     std::to_string(static_cast<int>(lb->type)) +
                     (mutable_binding
                          ? " (mutable descriptor type list does not allow "
                            "the shader's consuming type)"
                          : "") +
                     " but the shader uses it as a " + want;
            return false;
        }
        // The pipeline layout must provide at least the array length the
        // shader declares. glslang frequently emits a 1-element OpTypeArray
        // for an unused unsized descriptor block in the other stage; the
        // slot layout still comes from the pipeline-layout binding offsets,
        // so a smaller shader-visible length is safe while a shader that
        // exceeds descriptorCount would read slots the layout never
        // reserved and is rejected loudly.
        if (b.kind == aurora::BindingSlot::Kind::InlineUniformBlock) {
            // descriptorCount for an inline uniform block is the byte
            // capacity of the block, so the shader's Block struct size must
            // fit within it.
            if (b.inline_size > lb->count) {
                *error = "descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         " inline uniform block is " +
                         std::to_string(b.inline_size) +
                         " bytes but the layout descriptorCount is only " +
                         std::to_string(lb->count) + " bytes";
                return false;
            }
        } else if (b.count > lb->count) {
            *error = "descriptor set " + std::to_string(b.set) + " binding " +
                     std::to_string(b.binding) + " has descriptorCount " +
                     std::to_string(lb->count) +
                     " but the shader declares a " + std::to_string(b.count) +
                     "-element array";
            return false;
        }
    }
    return true;
}


uint32_t pipeline_layout_reserved_tex_slots(
    const VkPipelineLayout_T* layout) {
    uint32_t mask = 0;
    if (!layout) return mask;
    for (uint32_t s = 0; s < layout->set_layouts.size(); ++s) {
        const VkDescriptorSetLayout_T* sl = layout->set_layouts[s];
        if (!sl) continue;
        for (const LayoutBinding& lb : sl->bindings) {
            const bool mutable_types = lb.type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
            auto has_type = [&](VkDescriptorType t) {
                return lb.type == t ||
                       (mutable_types &&
                        std::find(lb.mutable_types.begin(),
                                  lb.mutable_types.end(),
                                  t) != lb.mutable_types.end());
            };
            const bool sampled_family =
                has_type(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) ||
                has_type(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
            const bool tex_table_used =
                sampled_family || has_type(VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
            if (!tex_table_used) continue;
            auto it = layout->slot_offsets.find({s, lb.binding});
            if (it == layout->slot_offsets.end() ||
                it->second < aurora::abi::DESCRIPTOR_TABLE)
                continue;
            const uint32_t slot_index =
                (it->second - aurora::abi::DESCRIPTOR_TABLE) /
                aurora::abi::DESCRIPTOR_SLOT_BYTES;
            uint32_t span = lb.count ? lb.count : 1u;
            if (sampled_family && lb.count > 1)
                span += 1u;  // trailing null descriptor slot
            for (uint32_t k = 0; k < span; ++k) {
                const uint32_t idx = slot_index + k;
                if (idx < aurora::abi::TEXTURE_DESCRIPTOR_MAX)
                    mask |= 1u << idx;
            }
        }
    }
    return mask;
}

bool validate_sampled_image_pairs(
    const VkPipelineLayout_T* layout,
    const std::vector<aurora::BindingSlot>& bindings,
    const std::vector<aurora::SampledImagePair>& pairs,
    const uint32_t reserved_tex_slots, std::string* error) {
    if (pairs.empty()) return true;
    // TEX descriptor slots occupied by this pipeline's sampled/input
    // bindings (descriptor-table slot index 0..31).
    uint32_t used_mask = reserved_tex_slots;
    for (const aurora::BindingSlot& b : bindings) {
        if (b.kind != aurora::BindingSlot::Kind::SampledImage &&
            b.kind != aurora::BindingSlot::Kind::InputAttachment)
            continue;
        if (b.const_bank_offset < aurora::abi::DESCRIPTOR_TABLE) continue;
        const uint32_t slot_index =
            (b.const_bank_offset - aurora::abi::DESCRIPTOR_TABLE) /
            aurora::abi::DESCRIPTOR_SLOT_BYTES;
        uint32_t span = b.count ? b.count : 1u;
        if (b.kind == aurora::BindingSlot::Kind::SampledImage && b.count > 1)
            span += 1u;
        for (uint32_t k = 0; k < span; ++k) {
            const uint32_t idx = slot_index + k;
            if (idx < aurora::abi::TEXTURE_DESCRIPTOR_MAX)
                used_mask |= 1u << idx;
        }
    }
    for (const aurora::SampledImagePair& pair : pairs) {
        const aurora::BindingSlot* image = nullptr;
        const aurora::BindingSlot* sampler = nullptr;
        for (const aurora::BindingSlot& b : bindings) {
            if (b.set == pair.image_set &&
                b.binding == pair.image_binding &&
                b.kind == aurora::BindingSlot::Kind::SampledImage)
                image = &b;
            if (b.set == pair.sampler_set &&
                b.binding == pair.sampler_binding &&
                b.kind == aurora::BindingSlot::Kind::Sampler)
                sampler = &b;
        }
        if (!image) {
            *error = "OpSampledImage pair references missing sampled-image "
                     "binding set " + std::to_string(pair.image_set) +
                     " binding " + std::to_string(pair.image_binding);
            return false;
        }
        if (!sampler) {
            *error = "OpSampledImage pair references missing sampler binding "
                     "set " + std::to_string(pair.sampler_set) + " binding " +
                     std::to_string(pair.sampler_binding);
            return false;
        }
        if (!image->separate_image) {
            *error = "OpSampledImage image binding is not a separate "
                     "OpTypeImage SAMPLED_IMAGE binding";
            return false;
        }
        if (image->count != 1 || image->runtime_array ||
            sampler->count != 1 || sampler->runtime_array) {
            *error = "OpSampledImage separate image/sampler bindings must be "
                     "single descriptors (descriptor arrays are not "
                     "supported)";
            return false;
        }
        if (!layout) continue;
        if (!find_layout_binding(layout, pair.image_set, pair.image_binding)) {
            *error = "OpSampledImage pair image binding is missing from the "
                     "pipeline layout";
            return false;
        }
        if (!find_layout_binding(layout, pair.sampler_set,
                                 pair.sampler_binding)) {
            *error = "OpSampledImage pair sampler binding is missing from the "
                     "pipeline layout";
            return false;
        }
        const uint32_t base = aurora::abi::TEXTURE_DESCRIPTOR_TABLE;
        if (pair.tex_descriptor_offset < base ||
            pair.tex_descriptor_offset >=
                base + aurora::abi::TEXTURE_DESCRIPTOR_MAX *
                           aurora::abi::TEXTURE_DESCRIPTOR_BYTES ||
            ((pair.tex_descriptor_offset - base) %
             aurora::abi::TEXTURE_DESCRIPTOR_BYTES) != 0) {
            *error = "OpSampledImage pair TEX descriptor offset is outside "
                     "the constant-bank TEX descriptor table";
            return false;
        }
        const uint32_t slot =
            (pair.tex_descriptor_offset - base) /
            aurora::abi::TEXTURE_DESCRIPTOR_BYTES;
        if (used_mask & (1u << slot)) {
            *error = "OpSampledImage pair TEX descriptor slot " +
                     std::to_string(slot) +
                     " collides with another sampled-image binding or pair";
            return false;
        }
        used_mask |= 1u << slot;
    }
    return true;
}

bool resolve_descriptor(const Cmd& cmd, uint32_t set, uint32_t binding,
                        uint32_t element, ResolvedDescriptor* out,
                        bool* has_dynamic_offset,
                        uint32_t* dynamic_offset) {
    if (has_dynamic_offset) *has_dynamic_offset = false;
    if (dynamic_offset) *dynamic_offset = 0;
    for (const BoundDescriptorSet& bs : cmd.sets) {
        if (bs.set != set) continue;
        const uint64_t key = (static_cast<uint64_t>(binding) << 32) | element;
        if (bs.pushed) {
            auto it = bs.pushed->buffers.find(key);
            if (it == bs.pushed->buffers.end()) return false;
            out->address = it->second.address;
            out->range = it->second.range;
            out->buffer_size = it->second.buffer_size;
            out->base_offset = it->second.base_offset;
            out->valid = it->second.valid;
            out->protected_resource = it->second.protected_resource;
            return true;
        }
        VkDescriptorSet_T* ds = bs.descriptor_set;
        if (!ds || ds->h.magic != kMagic) return false;
        auto it = ds->buffers.find(key);
        if (it == ds->buffers.end()) return false;
        out->address = it->second.address;
        out->range = it->second.range;
        out->buffer_size = it->second.buffer_size;
        out->base_offset = it->second.base_offset;
        out->valid = it->second.valid;
        out->protected_resource = it->second.protected_resource;
        auto dit = bs.dynamic_offsets.find(key);
        if (dit != bs.dynamic_offsets.end()) {
            if (has_dynamic_offset) *has_dynamic_offset = true;
            if (dynamic_offset) *dynamic_offset = dit->second;
        }
        return true;
    }
    return false;
}

bool resolve_image_descriptor(const Cmd& cmd, uint32_t set, uint32_t binding,
                              uint32_t element, AuroraImageDesc* out) {
    auto sanitize = [](AuroraImageDesc* d) {
        if (!d) return;
        if (!image_descriptor_resources_alive(*d)) {
            d->view = nullptr;
            d->sampler = nullptr;
            d->valid = false;
        }
    };
    for (const BoundDescriptorSet& bs : cmd.sets) {
        if (bs.set != set) continue;
        const uint64_t key =
            (static_cast<uint64_t>(binding) << 32) | element;
        if (bs.pushed) {
            auto it = bs.pushed->images.find(key);
            if (it == bs.pushed->images.end()) return false;
            *out = it->second;
            sanitize(out);
            return true;
        }
        VkDescriptorSet_T* ds = bs.descriptor_set;
        if (!ds || ds->h.magic != kMagic) return false;
        auto it = ds->images.find(key);
        if (it == ds->images.end()) return false;
        *out = it->second;
        sanitize(out);
        return true;
    }
    return false;
}

bool resolve_texel_descriptor(const Cmd& cmd, uint32_t set, uint32_t binding,
                              uint32_t element, AuroraTexelDesc* out) {
    auto sanitize = [](AuroraTexelDesc* d) {
        if (!d) return;
        if (!texel_descriptor_resources_alive(*d)) {
            d->view = nullptr;
            d->valid = false;
        }
    };
    for (const BoundDescriptorSet& bs : cmd.sets) {
        if (bs.set != set) continue;
        const uint64_t key =
            (static_cast<uint64_t>(binding) << 32) | element;
        if (bs.pushed) {
            auto it = bs.pushed->texel_buffers.find(key);
            if (it == bs.pushed->texel_buffers.end()) return false;
            *out = it->second;
            sanitize(out);
            return true;
        }
        VkDescriptorSet_T* ds = bs.descriptor_set;
        if (!ds || ds->h.magic != kMagic) return false;
        auto it = ds->texel_buffers.find(key);
        if (it == ds->texel_buffers.end()) return false;
        *out = it->second;
        sanitize(out);
        return true;
    }
    return false;
}

bool ensure_robust_scratch(VkDevice_T* device, std::string* error) {
    if (!device->robust_load_addr) {
        std::string err;
        device->robust_load_addr =
            device->memory.allocate(aurora::abi::ROBUST_NULL_SCRATCH_BYTES, 64,
                                    &err, false, true);
        if (!device->robust_load_addr) {
            *error = "robust buffer scratch allocation failed: " + err;
            return false;
        }
    }
    if (!device->robust_store_addr) {
        std::string err;
        device->robust_store_addr =
            device->memory.allocate(aurora::abi::ROBUST_NULL_SCRATCH_BYTES, 64,
                                    &err, false, true);
        if (!device->robust_store_addr) {
            *error = "robust buffer scratch allocation failed: " + err;
            return false;
        }
    }
    return true;
}

uint64_t ensure_zero_texel(VkDevice_T* device, std::string* error) {
    if (device->zero_texel_addr) return device->zero_texel_addr;
    std::string err;
    const uint64_t base = device->memory.allocate(4096, 64, &err, false, true);
    if (!base) {
        *error = "null sampled-image descriptor allocation failed: " + err;
        return 0;
    }
    device->zero_texel_addr = base;
    return base;
}

// Conservative null sampled-image descriptor: a valid 1x1 descriptor over a
// zero-filled 4 KiB device page with nearest/clamp sampling, format matching
// the shader's sampled type (D32_SFLOAT + compare NEVER for shadow samplers
// so both TEX compare and the bounded raw-depth TLD path return zero),
// and the binding's array/cube/volume shape so normal sampling returns zero
// and in-range texel fetches return zero.  Out-of-range layer/volume
// coordinates still follow the documented deterministic code-3 policy.
bool fill_null_sampled_descriptor(VkDevice_T* device,
                                  const aurora::BindingSlot& b,
                                  uint32_t tex,
                                  std::vector<uint8_t>* constants,
                                  std::string* error) {
    if (static_cast<uint64_t>(tex) +
            aurora::abi::TEXTURE_DESCRIPTOR_BYTES >
        constants->size()) {
        *error = "null TEX descriptor offset is outside the constant bank";
        return false;
    }
    const uint64_t base = ensure_zero_texel(device, error);
    if (!base) return false;
    uint8_t* d = constants->data() + tex;
    std::memset(d, 0, aurora::abi::TEXTURE_DESCRIPTOR_BYTES);
    const uint32_t one = 1;
    const uint32_t height = 1;
    // A null sampler2DMS descriptor advertises the minimum 4x MSAA layout
    // over the zero page (rowPitch = width * 4 * samples, sample count in
    // the MIP_COUNT high 16 bits) so texelFetch returns zero for all in-range
    // samples and OpImageQuerySamples reports 4.
    const uint32_t ms_samples = b.sampled_ms ? 4u : 1u;
    const uint32_t row_pitch = 4u * ms_samples;
    uint32_t format = aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM;
    if (b.sampled_depth)
        format = aurora::abi::TEXTURE_FORMAT_D32_SFLOAT;
    else if (b.sampled == aurora::BindingSlot::SampledType::Uint)
        format = aurora::abi::TEXTURE_FORMAT_RGBA8_UINT;
    else if (b.sampled == aurora::BindingSlot::SampledType::Sint)
        format = aurora::abi::TEXTURE_FORMAT_RGBA8_SINT;
    uint32_t high_word = 0;
    uint32_t flags = 0;
    if (b.sampled_ms) {
        high_word = ms_samples;
    } else if (b.sampled_volume) {
        high_word = aurora::abi::TEXTURE_MAX_DEPTH;
        flags |= aurora::abi::TEXTURE_FLAG_VOLUME;
    } else if (b.sampled_cube) {
        high_word = b.sampled_arrayed ? aurora::abi::TEXTURE_CUBE_MAX_LAYERS
                                      : aurora::abi::TEXTURE_CUBE_FACES;
        flags |= aurora::abi::TEXTURE_FLAG_CUBE;
        if (b.sampled_arrayed) flags |= aurora::abi::TEXTURE_FLAG_ARRAYED;
    } else if (b.sampled_arrayed) {
        high_word = aurora::abi::TEXTURE_MAX_LAYERS;
        flags |= aurora::abi::TEXTURE_FLAG_ARRAYED;
    }
    if (b.sampled_depth) {
        flags |= aurora::abi::TEXTURE_FLAG_COMPARE;
        // compare_op = VK_COMPARE_OP_NEVER (0): a shadow comparison yields
        // false/zero.
    }
    const uint32_t mip_word = (1u & 0xFFFFu) | (high_word << 16);
    std::memcpy(d + aurora::abi::TEXTURE_TEXEL_BASE, &base, 8);
    std::memcpy(d + aurora::abi::TEXTURE_WIDTH, &one, 4);
    std::memcpy(d + aurora::abi::TEXTURE_HEIGHT, &height, 4);
    std::memcpy(d + aurora::abi::TEXTURE_ROW_PITCH, &row_pitch, 4);
    std::memcpy(d + aurora::abi::TEXTURE_FORMAT, &format, 4);
    std::memcpy(d + aurora::abi::TEXTURE_MIP_COUNT, &mip_word, 4);
    std::memcpy(d + aurora::abi::TEXTURE_FLAGS, &flags, 4);
    return true;
}

// True when a view whose format differs in BGRA8 component order from the
// image's creation format observes the raw mutable-format memory with R/B
// swapped relative to the canonical RGBA8 internal byte order.
bool format_view_rb_alias_swap(VkFormat view_format, VkFormat image_format) {
    return format_bytes_per_pixel(view_format) == 4 &&
           is_bgra8_image_format(view_format) !=
               is_bgra8_image_format(image_format);
}

VkResult fill_pipeline_descriptors(VkDevice_T* device, const Cmd& cmd,
                                   const VkPipeline_T* p,
                                   std::vector<uint8_t>* constants,
                                   std::string* error) {
    if (device->robust_buffer_access || device->null_descriptor ||
        device->pipeline_robustness) {
        if (!ensure_robust_scratch(device, error))
            return VK_ERROR_INITIALIZATION_FAILED;
        const uint64_t load_addr = device->robust_load_addr;
        const uint64_t store_addr = device->robust_store_addr;
        std::memcpy(constants->data() + aurora::abi::ROBUST_NULL_LOAD_ADDR,
                    &load_addr, 8);
        std::memcpy(constants->data() + aurora::abi::ROBUST_NULL_STORE_ADDR,
                    &store_addr, 8);
    }
    // G5.xb: publish the contiguous live-allocation window for the
    // compiler-emitted PhysicalStorageBuffer range/alignment guard.  The
    // fields live in previously unused constant-bank space (no MMIO/ISA
    // change) and are ignored by shaders that do not use BDA.
    {
        const std::vector<aurora::Memory::RegionInfo> regions =
            device->memory.regions();
        if (!regions.empty()) {
            uint64_t lo = ~uint64_t{0}, hi = 0;
            for (const aurora::Memory::RegionInfo& r : regions) {
                if (r.base < lo) lo = r.base;
                if (r.base + r.size > hi) hi = r.base + r.size;
            }
            if (lo != ~uint64_t{0} && hi > lo) {
                std::memcpy(constants->data() + aurora::abi::BDA_VALID_BASE,
                            &lo, 8);
                std::memcpy(constants->data() + aurora::abi::BDA_VALID_LIMIT,
                            &hi, 8);
            }
        }
    }
    const uint64_t zero = 0;
    std::memset(constants->data() + aurora::abi::TEXTURE_ALIAS_FLAGS_TABLE, 0,
                aurora::abi::TEXTURE_DESCRIPTOR_MAX * sizeof(uint32_t));

    auto fill_sampled_valid = [&](uint32_t slot_off, uint32_t tex,
                                  const aurora::BindingSlot& b,
                                  const AuroraImageDesc& img,
                                  bool write_slot,
                                  bool image_only) -> VkResult {
            VkImage_T* image = img.view->image;
            const VkFormat view_format = img.view->format;
            if ((image_only || !b.separate_image) &&
                (b.uses_image_fetch || b.uses_image_gather) &&
                std::floor(static_cast<double>(img.view->min_lod)) >
                    static_cast<double>(img.view->base_mip_level)) {
                *error = "sampled image view with VK_EXT_image_view_min_lod "
                         "minLod=" +
                         std::to_string(img.view->min_lod) +
                         " (minLodInteger exceeds baseMipLevel " +
                         std::to_string(img.view->base_mip_level) +
                         ") is used by OpImageFetch/gather; the shared TLD "
                         "descriptor path cannot encode the spec zero/poison "
                         "result on both RefBackend and RTL, so this "
                         "combination is rejected loudly";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            const uint32_t generic_fmt =
                aurora::texfmt::generic_id(view_format);
            if (is_rgba10x6_format(view_format) &&
                !format_rgba10x6_usable(device, view_format)) {
                *error = "sampled R10X6G10X6B10X6A10X6_UNORM_4PACK16 requires "
                         "the enabled VK_EXT_rgba10x6_formats extension and "
                         "formatRgba10x6WithoutYCbCrSampler feature";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (format_view_rb_alias_swap(view_format, image->info.format) &&
                (b.count > 1 || b.runtime_array)) {
                *error = "sampled image descriptor array for set " +
                         std::to_string(b.set) + " binding " +
                         std::to_string(b.binding) +
                         " cannot use a BGRA8/RGBA8 mutable-view alias "
                         "swap (descriptor arrays are bounded to identity "
                         "mutable formats)";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const bool view_cube =
                img.view->view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
                img.view->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
            const bool view_arrayed =
                img.view->view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY ||
                img.view->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
                img.view->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
            const bool view_volume =
                img.view->view_type == VK_IMAGE_VIEW_TYPE_3D;
            const bool view_1d =
                img.view->view_type == VK_IMAGE_VIEW_TYPE_1D ||
                img.view->view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
            const bool view_ms =
                image->info.samples != VK_SAMPLE_COUNT_1_BIT;
            if (image->info.imageType == VK_IMAGE_TYPE_3D &&
                (image->info.flags &
                 VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) != 0) {
                if (img.view->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
                    // VUID-VkDescriptorImageInfo-imageView-06712.
                    *error = "sampled/combined image descriptor cannot bind a "
                             "2D_ARRAY view of a 3D image created with "
                             "VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (img.view->view_type == VK_IMAGE_VIEW_TYPE_2D &&
                    !device->sampler_2d_view_of_3d) {
                    // VUID-VkDescriptorImageInfo-descriptorType-06714.
                    *error = "sampled/combined image descriptor binding a 2D "
                             "view of a 3D image created with "
                             "VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT "
                             "requires the enabled VK_EXT_image_2d_view_of_3d "
                             "sampler2DViewOf3D feature";
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            if (b.sampled_ms != view_ms) {
                *error = b.sampled_ms
                             ? "descriptor set " + std::to_string(b.set) +
                                   " binding " + std::to_string(b.binding) +
                                   " is a multisampled sampler2DMS and "
                                   "requires a multisampled (4x/8x) 2D image "
                                   "view"
                             : "descriptor set " + std::to_string(b.set) +
                                   " binding " + std::to_string(b.binding) +
                                   " is a single-sampled sampler and cannot "
                                   "sample a multisampled image (use "
                                   "sampler2DMS with texelFetch)";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (view_ms) {
                if (b.sampled_1d || b.sampled_cube || b.sampled_volume ||
                    b.sampled_arrayed || view_arrayed || view_cube ||
                    view_volume ||
                    img.view->view_type != VK_IMAGE_VIEW_TYPE_2D ||
                    image->info.mipLevels != 1 ||
                    (img.view->mip_levels && img.view->mip_levels != 1)) {
                    *error = "multisampled sampled images are bounded to "
                             "single-mip, non-arrayed 2D sampler2DMS views "
                             "of 4x/8x images";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                // The combined sampler state is ignored by sampler2DMS
                // texelFetch (the descriptor is emitted with nearest
                // filtering, CLAMP_TO_EDGE and no mip/LOD/border flags);
                // only the 2D multisampled view shape is constrained above.
            }
            if (b.sampled_1d != view_1d) {
                *error = "descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         (b.sampled_1d
                              ? " is a 1D sampler (sampler1D/sampler1DArray) "
                                "and requires a VK_IMAGE_VIEW_TYPE_1D or "
                                "VK_IMAGE_VIEW_TYPE_1D_ARRAY view"
                              : " is not a 1D sampler and cannot sample a "
                                "VK_IMAGE_VIEW_TYPE_1D/1D_ARRAY view");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.sampled_cube != view_cube) {
                *error = "descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         (b.sampled_cube
                              ? " is a cube sampler and requires a "
                                "VK_IMAGE_VIEW_TYPE_CUBE/CUBE_ARRAY view"
                              : " is a non-cube sampler and cannot sample a "
                                "VK_IMAGE_VIEW_TYPE_CUBE/CUBE_ARRAY view");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.sampled_arrayed != view_arrayed) {
                *error = "descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         (b.sampled_arrayed
                              ? " is an arrayed sampler and requires a "
                                "matching 1D_ARRAY/2D_ARRAY/CUBE_ARRAY view"
                              : " is a non-arrayed sampler and requires a "
                                "matching 1D/2D/CUBE view");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.sampled_volume != view_volume) {
                *error = "descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         (b.sampled_volume
                              ? " is a 3D volume sampler (sampler3D) and "
                                "requires a VK_IMAGE_VIEW_TYPE_3D view"
                              : " is a non-volume sampler and cannot sample "
                                "a VK_IMAGE_VIEW_TYPE_3D view");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (view_1d &&
                (image->info.imageType != VK_IMAGE_TYPE_1D ||
                 image->info.extent.height != 1 ||
                 image->info.extent.depth != 1)) {
                *error = "1D sampler requires a VK_IMAGE_TYPE_1D image with "
                         "height=1 and depth=1";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (view_volume &&
                (image->info.imageType != VK_IMAGE_TYPE_3D ||
                 image->info.arrayLayers != 1 ||
                 image->info.extent.depth == 0 ||
                 image->info.extent.depth >
                     aurora::abi::TEXTURE_MAX_DEPTH)) {
                *error = "3D sampler requires a VK_IMAGE_TYPE_3D image with "
                         "arrayLayers=1 and depth in 1.." +
                         std::to_string(aurora::abi::TEXTURE_MAX_DEPTH);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (view_arrayed &&
                (img.view->layer_count == 0 ||
                 img.view->layer_count > kMaxImageArrayLayers)) {
                *error = "array view layer count is outside 1.." +
                         std::to_string(kMaxImageArrayLayers);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (view_cube &&
                ((image->info.flags &
                  VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) == 0 ||
                 (view_arrayed ? ((img.view->layer_count % 6) != 0 ||
                                  img.view->layer_count > 60)
                               : img.view->layer_count != 6))) {
                *error = "cube sampler requires a cube-compatible image and "
                         "a 6-layer CUBE view or 6*N-layer CUBE_ARRAY view";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if ((img.view->usage & VK_IMAGE_USAGE_SAMPLED_BIT) == 0) {
                *error = "image view for descriptor set " +
                         std::to_string(b.set) + " binding " +
                         std::to_string(b.binding) +
                         " lacks VK_IMAGE_USAGE_SAMPLED_BIT";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (image->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                image->layout != VK_IMAGE_LAYOUT_GENERAL) {
                *error = "image for descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         " is in layout " +
                         std::to_string(static_cast<int>(image->layout)) +
                         "; transition it to SHADER_READ_ONLY_OPTIMAL before "
                         "sampling";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (is_ycbcr_conversion_format(image->info.format) &&
                !img.view->ycbcr_plane_view) {
                if (!img.view->has_ycbcr || !img.sampler ||
                    !img.sampler->has_ycbcr ||
                    !ycbcr_config_equal(img.view->ycbcr,
                                        img.sampler->ycbcr)) {
                    *error = "YCbCr sampled image for descriptor set " +
                             std::to_string(b.set) + " binding " +
                             std::to_string(b.binding) +
                             " requires matching view and sampler YCbCr "
                             "conversions";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const bool ycbcr_arrays =
                    ycbcr_image_arrays_enabled(device);
                const bool ycbcr_view_2d =
                    img.view->view_type == VK_IMAGE_VIEW_TYPE_2D;
                const bool ycbcr_view_2d_array =
                    img.view->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                const uint32_t image_layers = image_array_layers(image);
                const bool ycbcr_layers_ok =
                    img.view->layer_count != 0 &&
                    img.view->layer_count <= kMaxImageArrayLayers &&
                    img.view->base_array_layer < image_layers &&
                    img.view->layer_count <=
                        image_layers - img.view->base_array_layer &&
                    (ycbcr_arrays ||
                     (image->info.arrayLayers == 1 &&
                      img.view->base_array_layer == 0 &&
                      img.view->layer_count == 1));
                if (image->info.mipLevels != 1 ||
                    image->info.samples != VK_SAMPLE_COUNT_1_BIT ||
                    !ycbcr_layers_ok ||
                    !(ycbcr_view_2d ||
                      (ycbcr_arrays && ycbcr_view_2d_array)) ||
                    (ycbcr_view_2d && img.view->layer_count != 1)) {
                    *error = "YCbCr sampled images are bounded to 2D "
                             "(single-layer) or 2D_ARRAY views of a "
                             "single-mip 1x image within its array layer "
                             "range; 2D_ARRAY requires enabled "
                             "ycbcrImageArrays";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (img.sampler->compare_enable ||
                    img.sampler->max_anisotropy > 1 ||
                    img.sampler->reduction_mode !=
                        VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE ||
                    img.sampler->address_u !=
                        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ||
                    img.sampler->address_v !=
                        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ||
                    img.sampler->address_w !=
                        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE) {
                    *error = "YCbCr sampler requires CLAMP_TO_EDGE, no "
                             "compare/anisotropy and WEIGHTED_AVERAGE "
                             "reduction";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const uint32_t yw = image->info.extent.width;
                const uint32_t yh = image->info.extent.height;
                if ((ycbcr_x_subsampled(image->info.format) &&
                     (yw & 1u) != 0) ||
                    (ycbcr_y_subsampled(image->info.format) &&
                     (yh & 1u) != 0)) {
                    *error = "YCbCr sampled image requires even width/height "
                             "for its chroma subsampling";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const uint32_t tex =
                    aurora::abi::texture_descriptor_offset(slot_off);
                if (static_cast<uint64_t>(tex) +
                        aurora::abi::TEXTURE_DESCRIPTOR_BYTES >
                    constants->size()) {
                    *error = "YCbCr TEX descriptor offset is outside the "
                             "constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                uint8_t* d = constants->data() + tex;
                std::memset(d, 0, aurora::abi::TEXTURE_DESCRIPTOR_BYTES);
                const uint64_t view_layer_stride = image_layer_size(image);
                const uint64_t base =
                    image->device_address +
                    static_cast<uint64_t>(img.view->base_array_layer) *
                        view_layer_stride;
                const uint32_t fmt = ycbcr_internal_format(image->info.format);
                const uint32_t filter = aurora::abi::texture_filter_encode(
                    img.sampler->min_filter == VK_FILTER_LINEAR,
                    img.sampler->mag_filter == VK_FILTER_LINEAR);
                const uint32_t wrap = aurora::abi::TEXTURE_ADDRESS_CLAMP;
                auto swz_code = [](VkComponentSwizzle s) -> uint32_t {
                    return static_cast<uint32_t>(s);
                };
                const uint32_t swz_word = aurora::abi::texture_swizzle_pack(
                    swz_code(img.view->components.r),
                    swz_code(img.view->components.g),
                    swz_code(img.view->components.b),
                    swz_code(img.view->components.a));
                const uint32_t wrap_u_word =
                    wrap | (swz_word << aurora::abi::TEXTURE_SWIZZLE_SHIFT);
                const uint32_t ycbcr_layers =
                    ycbcr_view_2d_array ? img.view->layer_count : 0u;
                const uint32_t mip_word = 1u | (ycbcr_layers << 16);
                const uint32_t mip_stride = img.view->ycbcr.config_word;
                const uint32_t flags =
                    ycbcr_view_2d_array
                        ? aurora::abi::TEXTURE_FLAG_ARRAYED
                        : 0u;
                std::memcpy(d + aurora::abi::TEXTURE_TEXEL_BASE, &base, 8);
                const uint32_t luma_pitch =
                    ycbcr_luma_row_pitch(image->info.format, yw);
                std::memcpy(d + aurora::abi::TEXTURE_WIDTH, &yw, 4);
                std::memcpy(d + aurora::abi::TEXTURE_HEIGHT, &yh, 4);
                std::memcpy(d + aurora::abi::TEXTURE_ROW_PITCH, &luma_pitch,
                            4);
                std::memcpy(d + aurora::abi::TEXTURE_FILTER, &filter, 4);
                std::memcpy(d + aurora::abi::TEXTURE_ADDRESS_U, &wrap_u_word,
                            4);
                std::memcpy(d + aurora::abi::TEXTURE_ADDRESS_V, &wrap, 4);
                std::memcpy(d + aurora::abi::TEXTURE_FORMAT, &fmt, 4);
                std::memcpy(d + aurora::abi::TEXTURE_MIP_COUNT, &mip_word,
                            4);
                std::memcpy(d + aurora::abi::TEXTURE_MIP_STRIDE, &mip_stride,
                            4);
                std::memcpy(d + aurora::abi::TEXTURE_FLAGS, &flags, 4);
                const uint64_t image_base = image->device_address;
                std::memcpy(constants->data() + slot_off, &image_base, 8);
                std::memcpy(constants->data() + slot_off + 8, &image->size, 8);
                const uint32_t alias_slot =
                    (slot_off - aurora::abi::DESCRIPTOR_TABLE) /
                    aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (alias_slot < aurora::abi::TEXTURE_DESCRIPTOR_MAX) {
                    const uint32_t alias =
                        format_view_rb_alias_swap(view_format,
                                                  image->info.format)
                            ? aurora::abi::TEXTURE_ALIAS_FLAG_RB_SWAP
                            : 0u;
                    std::memcpy(constants->data() +
                                    aurora::abi::TEXTURE_ALIAS_FLAGS_TABLE +
                                    alias_slot * sizeof(uint32_t),
                                &alias, 4);
                }
                return VK_SUCCESS;
            }
            const bool compare_on =
                img.sampler && img.sampler->compare_enable;
            // An image-only separate SAMPLED_IMAGE descriptor (used by
            // OpImageFetch after OpSampledImage extraction) carries the
            // conservative depth-compare descriptor flag for shadow images so
            // the bounded raw-depth TLD path stays available without a
            // sampler attached to this slot.
            const bool descriptor_compare =
                compare_on || (image_only && b.sampled_depth);
            const bool raw_r8_color =
                view_format == VK_FORMAT_R8_UNORM && !descriptor_compare;
            const bool shadow_image =
                is_shadow_sample_format(view_format) && !raw_r8_color;
            const bool hdr_float_image =
                is_astc_hdr_image_format(view_format);
            const VkSamplerReductionMode reduction_mode =
                (img.sampler && !view_ms)
                    ? img.sampler->reduction_mode
                    : VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
            if (compare_on && !shadow_image) {
                *error = "sampler compareEnable requires an R8/R16/D16/D32 "
                         "sampled image";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const bool legacy_r16_compare =
                view_format == VK_FORMAT_R16_UNORM && descriptor_compare;
            const bool rtl_generic =
                device->backend && device->backend->rtl_graphics();
            // Bounded generic-format slice (descriptor IDs 128..166):
            // unfiltered single-mip 2D/2D-array/cube/cube-array sampling and
            // fetching plus 2D sampler2DMS TLD fetches.  The RTL path gates
            // every generic descriptor form; the host RefBackend keeps its
            // wider generic 2D path (linear filtering / packed mip ladder)
            // while its new array/cube forms share the same bounded nearest
            // single-mip contract.  Compare-enabled R16_UNORM shadow sampling
            // keeps legacy descriptor ID 13.  Unsupported forms reject
            // loudly instead of silently falling back.
            const bool generic_bounded_form =
                generic_fmt != 0 && !legacy_r16_compare &&
                (rtl_generic || view_cube ||
                 (view_arrayed && !view_1d) || view_volume);
            if (generic_bounded_form) {
                const bool linear_filter =
                    !view_ms && img.sampler &&
                    (img.sampler->min_filter == VK_FILTER_LINEAR ||
                     img.sampler->mag_filter == VK_FILTER_LINEAR);
                const bool aniso_filter =
                    !view_ms && img.sampler &&
                    img.sampler->max_anisotropy > 1;
                const bool trilinear_filter =
                    !view_ms && img.sampler &&
                    img.sampler->mipmap_mode ==
                        VK_SAMPLER_MIPMAP_MODE_LINEAR;
                const uint32_t view_mips =
                    img.view->mip_levels ? img.view->mip_levels : 1u;
                if (view_1d || view_volume || view_mips != 1u ||
                    linear_filter || aniso_filter || trilinear_filter ||
                    reduction_mode !=
                        VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) {
                    *error = "bounded generic-format sampling supports "
                             "nearest single-mip 2D/2D-array/cube/cube-array "
                             "and sampler2DMS fetches only (no linear, "
                             "anisotropy, trilinear, multi-mip, 1D, volume "
                             "or min/max reduction)";
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            // R8/R16 are mandatory colour formats: compareEnable remains
            // available for the shadow-sampled subset, while normal float
            // sampling without compare is also valid.  True depth formats
            // keep the bounded compare-required contract.
            const bool compare_required =
                view_format == VK_FORMAT_D16_UNORM ||
                view_format == VK_FORMAT_D32_SFLOAT;
            if (compare_required && !compare_on && !image_only) {
                *error = "sampled D16/D32 depth images need a sampler with "
                         "compareEnable";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const bool integer_image =
                is_integer_sampled_format(view_format);
            if (!is_sampled_color_format(view_format) &&
                !shadow_image && !integer_image && !hdr_float_image &&
                !raw_r8_color) {
                *error = "sampled image must be RGBA8 UNORM/SRGB/UINT/SINT, "
                         "BC1/BC2/BC3/BC4/BC5, an ASTC LDR/HDR RGBA16F 2D "
                         "footprint or a shadow R8/R16/D16/D32 format";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (reduction_mode !=
                    VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE &&
                !is_minmax_filter_format(view_format)) {
                *error = "sampler reductionMode MIN/MAX requires a sampled "
                         "format advertising "
                         "VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT "
                         "(shadow/compare formats are excluded)";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (compare_on &&
                reduction_mode !=
                    VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) {
                *error = "compareEnable requires "
                         "VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            // The SPIR-V sampled type must match the image format class:
            // usampler requires UINT, isampler requires SINT, and plain
            // sampler requires a non-integer format.
            if (b.sampled == aurora::BindingSlot::SampledType::Uint &&
                !aurora::fmt::is_uint_format(view_format)) {
                *error = "usampler binding requires an unsigned integer "
                         "sampled image format";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.sampled == aurora::BindingSlot::SampledType::Sint &&
                !aurora::fmt::is_sint_format(view_format)) {
                *error = "isampler binding requires a signed integer sampled "
                         "image format";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.sampled == aurora::BindingSlot::SampledType::Float &&
                integer_image) {
                *error = "float sampler2D binding cannot sample an integer "
                         "format image (use usampler2D/isampler2D)";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (integer_image && !view_ms) {
                const uint32_t view_mips =
                    img.view->mip_levels ? img.view->mip_levels : 1u;
                const bool multi_mip_ok =
                    is_multimip_integer_sampled_format(view_format) &&
                    !img.view->block_texel_view;
                if (!multi_mip_ok) {
                    const bool single_view_mip =
                        img.view->block_texel_view && view_mips == 1u;
                    if ((image->info.mipLevels != 1 && !single_view_mip) ||
                        view_mips != 1u) {
                        *error = "integer sampled image format supports only "
                                 "one mip level (multi-mip integer sampling "
                                 "is bounded to RGBA8_UINT/SINT)";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                }
                if (!image_only) {
                    if (!img.sampler) {
                        *error = "integer sampled image is missing its sampler";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (img.sampler->min_filter != VK_FILTER_NEAREST ||
                        img.sampler->mag_filter != VK_FILTER_NEAREST) {
                        *error = "integer sampled images require "
                                 "VK_FILTER_NEAREST for both min and mag "
                                 "(linear filtering is invalid for integer "
                                 "formats)";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (img.sampler->mipmap_mode !=
                        VK_SAMPLER_MIPMAP_MODE_NEAREST) {
                        *error = "integer sampled images require nearest "
                                 "mipmapMode (no mip LOD sampling)";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (img.sampler->compare_enable) {
                        *error = "integer sampled images do not support "
                                 "compareEnable";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (img.sampler->max_anisotropy > 1) {
                        *error = "integer sampled images do not support "
                                 "anisotropy";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                }
                // Vulkan defines the sampled texel as undefined when the
                // sampler borderColor type does not match an integer image
                // view, rather than making the descriptor invalid.  Accept
                // both enum families and map the border colour
                // deterministically below.
            } else if (!shadow_image) {
                // Likewise accept integer border colours on non-integer views;
                // texel input validation makes only the border result
                // undefined.
            }
            if (hdr_float_image) {
                if (!image_only) {
                    if (!img.sampler) {
                        *error = "ASTC HDR SFLOAT images require a sampler";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (img.sampler->min_filter != VK_FILTER_NEAREST ||
                        img.sampler->mag_filter != VK_FILTER_NEAREST ||
                        img.sampler->mipmap_mode !=
                            VK_SAMPLER_MIPMAP_MODE_NEAREST) {
                        *error = "ASTC HDR SFLOAT images require nearest "
                                 "filtering and nearest mipmapMode";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (img.sampler->compare_enable ||
                        img.sampler->max_anisotropy > 1) {
                        *error = "ASTC HDR SFLOAT images do not support "
                                 "compare or anisotropy";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                }
                if (image->info.mipLevels != 1 ||
                    (img.view->mip_levels && img.view->mip_levels != 1) ||
                    image->info.arrayLayers != 1 ||
                    img.view->view_type != VK_IMAGE_VIEW_TYPE_2D) {
                    *error = "ASTC HDR SFLOAT images are bounded to 2D "
                             "single-layer single-mip views";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
            if (static_cast<uint64_t>(tex) +
                    aurora::abi::TEXTURE_DESCRIPTOR_BYTES >
                constants->size()) {
                *error = "TEX descriptor offset is outside the constant bank";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            // An uncompressed block-texel view of a compressed image is
            // sampled as a grid of uncompressed texels whose texel size equals
            // one compressed block.  The TEX descriptor below carries the
            // view's block-grid dimensions, compressed row pitch and the
            // view format encoding, so nearest/linear sampling and integer
            // texelFetch read the raw block bytes exactly like imageLoad.
            // The RTL TMU has no raw-block uncompressed format encoding
            // (generic table formats are RefBackend-only); reject the
            // sampled path loudly instead of dispatching an illegal format.
            const bool highbit_generic_plane =
                view_format == VK_FORMAT_R10X6_UNORM_PACK16 ||
                view_format == VK_FORMAT_R10X6G10X6_UNORM_2PACK16 ||
                view_format == VK_FORMAT_R12X4_UNORM_PACK16 ||
                view_format == VK_FORMAT_R12X4G12X4_UNORM_2PACK16 ||
                (img.view->ycbcr_plane_view &&
                 is_ycbcr_planar_format(image->info.format) &&
                 is_highbit_ycbcr_format(image->info.format));
            if (device->backend && device->backend->rtl_graphics() &&
                highbit_generic_plane) {
                *error = "high-bit YCbCr companion single-plane formats "
                         "(R10X6/R10X6G10X6/R12X4/R12X4G12X4/R16/R16G16) are "
                         "RefBackend generic-table plane-view formats; the "
                         "RTL TMU decodes multi-planar YCbCr descriptor IDs "
                         "96..119 directly, so sample the multi-planar "
                         "format or use the RefBackend";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (img.view->block_texel_view &&
                device->backend->rtl_graphics() && generic_fmt == 0) {
                *error = "uncompressed block-texel image view format has no "
                         "bounded RTL TMU generic descriptor encoding; use a "
                         "size-compatible R16G16B16A16*/R16G16B16A16_SNORM/"
                         "R32G32*/R32G32B32A32* view format or the "
                         "RefBackend";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            const bool plane_view = img.view->ycbcr_plane_view;
            const uint32_t plane = img.view->ycbcr_plane;
            uint64_t base = 0;
            uint32_t width = 0, height = 0, depth = 0, row_pitch = 0;
            if (plane_view) {
                base = image->device_address +
                       static_cast<uint64_t>(img.view->base_array_layer) *
                           image_layer_size(image) +
                       ycbcr_plane_internal_offset(
                           image->info.format, image->info.extent.width,
                           image->info.extent.height, plane);
                width = ycbcr_plane_width(image->info.format, plane,
                                          image->info.extent.width);
                height = ycbcr_plane_height(image->info.format, plane,
                                            image->info.extent.height);
                depth = 1u;
                row_pitch = ycbcr_plane_row_pitch(
                    image->info.format, plane, image->info.extent.width);
            } else {
                const ViewGeometry vg = image_view_geometry(img.view);
                if (!vg.ok) {
                    *error = std::string("sampled image view geometry: ") +
                             vg.error;
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                base = image->device_address + vg.base;
                width = vg.width;
                height = vg.height;
                depth = vg.depth;
                row_pitch = static_cast<uint32_t>(vg.row_pitch);
            }
            uint32_t filter =
                (!view_ms && img.sampler)
                    ? aurora::abi::texture_filter_encode(
                          img.sampler->min_filter == VK_FILTER_LINEAR,
                          img.sampler->mag_filter == VK_FILTER_LINEAR)
                    : 0u;
            auto clamp_lod_q8 = [](float x, float fallback) -> uint32_t {
                if (!(x == x)) x = fallback;  // NaN
                if (x < 0.0f) x = 0.0f;
                if (x > 15.0f) x = 15.0f;
                const uint32_t q =
                    static_cast<uint32_t>(std::lround(x * 256.0f));
                return std::min(q, 15u * 256u);
            };
            uint32_t min_lod_q8 = clamp_lod_q8(
                img.sampler ? img.sampler->min_lod : 0.0f, 0.0f);
            uint32_t max_lod_q8 = clamp_lod_q8(
                img.sampler ? img.sampler->max_lod : 15.0f, 15.0f);
            if (min_lod_q8 > max_lod_q8) min_lod_q8 = max_lod_q8;
            // VK_EXT_image_view_min_lod: Image Level(s) Selection uses
            // d' = max(baseMipLevel + clamp(lambda, 0, levelCount-1),
            //          minLod_imageView).  In the view-relative descriptor
            // coordinates this raises both sampled clamp bounds to
            // max(0, minLod - baseMipLevel), and the view minLod is applied
            // after the sampler clamp (so it wins when it exceeds sampler
            // maxLod).  Quantization matches sampler LOD: Q8.8 (1/256 mip).
            const double view_min_relative =
                static_cast<double>(img.view->min_lod) -
                static_cast<double>(img.view->base_mip_level);
            uint32_t view_min_q8 = 0u;
            if (view_min_relative > 0.0)
                view_min_q8 = clamp_lod_q8(
                    static_cast<float>(view_min_relative), 0.0f);
            if (view_min_q8 > min_lod_q8) min_lod_q8 = view_min_q8;
            if (view_min_q8 > max_lod_q8) max_lod_q8 = view_min_q8;
            if (min_lod_q8 > max_lod_q8) min_lod_q8 = max_lod_q8;
            const uint32_t min_lod = min_lod_q8 >> 8;
            const uint32_t max_lod = max_lod_q8 >> 8;
            if (!view_ms) {
                filter |= (min_lod_q8 & 0xffu)
                          << aurora::abi::TEXTURE_FILTER_MIN_FRAC_SHIFT;
                filter |= (max_lod_q8 & 0xffu)
                          << aurora::abi::TEXTURE_FILTER_MAX_FRAC_SHIFT;
            }
            auto wrap_mode = [](VkSamplerAddressMode m) -> uint32_t {
                switch (m) {
                    case VK_SAMPLER_ADDRESS_MODE_REPEAT:
                        return aurora::abi::TEXTURE_ADDRESS_REPEAT;
                    case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
                        return aurora::abi::TEXTURE_ADDRESS_MIRROR;
                    case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
                        return aurora::abi::TEXTURE_ADDRESS_BORDER;
                    case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
                        return aurora::abi::
                            TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE;
                    default:
                        return aurora::abi::TEXTURE_ADDRESS_CLAMP;
                }
            };
            const uint32_t wrap_u =
                (!view_ms && img.sampler)
                    ? wrap_mode(img.sampler->address_u)
                    : aurora::abi::TEXTURE_ADDRESS_CLAMP;
            // 1D samples map to a height-1 2D descriptor with V fixed to 0;
            // addressModeV/W are ignored by 1D samplers, so keep them at
            // clamp-to-edge in the descriptor.  Multisampled texelFetch also
            // ignores sampler address modes.
            const uint32_t wrap_v =
                (!view_1d && !view_ms && img.sampler)
                    ? wrap_mode(img.sampler->address_v)
                    : aurora::abi::TEXTURE_ADDRESS_CLAMP;
            const uint32_t wrap_w =
                (view_volume && !view_ms && img.sampler)
                    ? wrap_mode(img.sampler->address_w)
                    : aurora::abi::TEXTURE_ADDRESS_CLAMP;
            auto swz_code = [](VkComponentSwizzle s) -> uint32_t {
                return static_cast<uint32_t>(s);
            };
            const uint32_t swz_word = aurora::abi::texture_swizzle_pack(
                swz_code(img.view->components.r),
                swz_code(img.view->components.g),
                swz_code(img.view->components.b),
                swz_code(img.view->components.a));
            const uint32_t wrap_u_word =
                wrap_u | (swz_word << aurora::abi::TEXTURE_SWIZZLE_SHIFT);
            uint8_t* d = constants->data() + tex;
            std::memcpy(d + aurora::abi::TEXTURE_TEXEL_BASE, &base, 8);
            std::memcpy(d + aurora::abi::TEXTURE_WIDTH, &width, 4);
            std::memcpy(d + aurora::abi::TEXTURE_HEIGHT, &height, 4);
            std::memcpy(d + aurora::abi::TEXTURE_ROW_PITCH, &row_pitch, 4);
            std::memcpy(d + aurora::abi::TEXTURE_FILTER, &filter, 4);
            std::memcpy(d + aurora::abi::TEXTURE_ADDRESS_U, &wrap_u_word, 4);
            std::memcpy(d + aurora::abi::TEXTURE_ADDRESS_V, &wrap_v, 4);
            uint32_t format = aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM;
            bool srgb = false;
            switch (view_format) {
                case VK_FORMAT_R8G8B8A8_UNORM:
                case VK_FORMAT_B8G8R8A8_UNORM:  // canonical RGBA8 storage
                case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
                    format = aurora::abi::TEXTURE_FORMAT_RGBA8_UNORM;
                    break;
                case VK_FORMAT_R8G8B8A8_SRGB:
                case VK_FORMAT_B8G8R8A8_SRGB:
                case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
                    format = aurora::abi::TEXTURE_FORMAT_RGBA8_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_R8G8B8A8_UINT:
                case VK_FORMAT_A8B8G8R8_UINT_PACK32:
                    format = aurora::abi::TEXTURE_FORMAT_RGBA8_UINT;
                    break;
                case VK_FORMAT_R8G8B8A8_SINT:
                case VK_FORMAT_A8B8G8R8_SINT_PACK32:
                    format = aurora::abi::TEXTURE_FORMAT_RGBA8_SINT;
                    break;
                case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC1_UNORM;
                    break;
                case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC1_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_BC2_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC2_UNORM;
                    break;
                case VK_FORMAT_BC2_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC2_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_BC3_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC3_UNORM;
                    break;
                case VK_FORMAT_BC3_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC3_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_BC4_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC4_UNORM;
                    break;
                case VK_FORMAT_BC5_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_BC5_UNORM;
                    break;
                case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_4X4_UNORM;
                    break;
                case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_4X4_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_6X6_UNORM;
                    break;
                case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_6X6_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X8_UNORM;
                    break;
                case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X8_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_5x4_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_5X4_UNORM;
                    break;
                case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_5X4_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_5x5_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_5X5_UNORM;
                    break;
                case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_5X5_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_6x5_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_6X5_UNORM;
                    break;
                case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_6X5_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_8x5_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X5_UNORM;
                    break;
                case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X5_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_8x6_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X6_UNORM;
                    break;
                case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_8X6_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_10x5_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X5_UNORM;
                    break;
                case VK_FORMAT_ASTC_10x5_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X5_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_10x6_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X6_UNORM;
                    break;
                case VK_FORMAT_ASTC_10x6_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X6_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_10x8_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X8_UNORM;
                    break;
                case VK_FORMAT_ASTC_10x8_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X8_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_10x10_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X10_UNORM;
                    break;
                case VK_FORMAT_ASTC_10x10_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_10X10_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_12x10_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_12X10_UNORM;
                    break;
                case VK_FORMAT_ASTC_12x10_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_12X10_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_ASTC_12x12_UNORM_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_12X12_UNORM;
                    break;
                case VK_FORMAT_ASTC_12x12_SRGB_BLOCK:
                    format = aurora::abi::TEXTURE_FORMAT_ASTC_12X12_SRGB;
                    srgb = true;
                    break;
                case VK_FORMAT_R8_UNORM:
                    // R8_UNORM is the one depth-family format that also
                    // samples as an ordinary single-channel colour texture
                    // when compareEnable is off (YCbCr R8 plane views), on
                    // both RefBackend and the RTL TMU.
                    format = aurora::abi::TEXTURE_FORMAT_R8_UNORM;
                    break;
                case VK_FORMAT_R16_UNORM:
                    if (descriptor_compare) {
                        // Compare-enabled R16_UNORM shadow sampling keeps the
                        // legacy descriptor ID 13.
                        format = aurora::abi::TEXTURE_FORMAT_R16_UNORM;
                    } else if (generic_fmt != 0) {
                        // Non-compare R16_UNORM uses additive generic ID 158
                        // on both RefBackend and the bounded RTL TMU path.
                        format = generic_fmt;
                    } else {
                        format = aurora::abi::TEXTURE_FORMAT_VULKAN_MAGIC |
                                 static_cast<uint32_t>(view_format);
                    }
                    break;
                case VK_FORMAT_D16_UNORM:
                    format = aurora::abi::TEXTURE_FORMAT_D16_UNORM;
                    break;
                case VK_FORMAT_D32_SFLOAT:
                    format = aurora::abi::TEXTURE_FORMAT_D32_SFLOAT;
                    break;
                case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
                case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
                    // Packed unsigned-float sampled formats share the bounded
                    // generic descriptor path (IDs 164/165) on RefBackend,
                    // the emulator and the RTL TMU.
                    format = generic_fmt != 0
                                 ? generic_fmt
                                 : (aurora::abi::TEXTURE_FORMAT_VULKAN_MAGIC |
                                    static_cast<uint32_t>(view_format));
                    srgb = false;
                    break;
                case VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16:
                    // Packed 10-bit RGBA UNORM shares the bounded generic
                    // descriptor path (ID 166) with the exactly matching
                    // format_info decode.
                    format = generic_fmt != 0
                                 ? generic_fmt
                                 : (aurora::abi::TEXTURE_FORMAT_VULKAN_MAGIC |
                                    static_cast<uint32_t>(view_format));
                    srgb = false;
                    break;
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
                    format = astc_hdr_internal_format(view_format);
                    break;
                default:
                    if (generic_fmt != 0) {
                        // Additive bounded generic descriptor IDs 128..166
                        // shared by RefBackend, emulator and the RTL TMU.
                        format = generic_fmt;
                        srgb = false;
                    } else if (aurora::fmt::is_implemented_color_format(
                                   view_format) &&
                               aurora::fmt::has_sampled_feature(view_format)) {
                        format = aurora::abi::texture_format_vulkan_magic(
                            view_format);
                        srgb = false;
                    } else {
                        *error = "sampled image format has no TEX descriptor "
                                 "encoding";
                        return VK_ERROR_FORMAT_NOT_SUPPORTED;
                    }
                    break;
            }
            std::memcpy(d + aurora::abi::TEXTURE_FORMAT, &format, 4);
            // The view's level range bounds sampling; descriptor level 0 is
            // the view's base mip (the geometry/base above already select it),
            // so shader/descriptor LODs are relative to baseMipLevel.
            const uint32_t mip_count = img.view->mip_levels
                                           ? img.view->mip_levels
                                           : 1u;
            const uint32_t layer_count =
                (view_cube || view_arrayed) ? img.view->layer_count : 0u;
            // Multisampled 2D descriptors encode the 4x/8x sample count in
            // the MIP_COUNT high 16 bits (replacing the zero layer count);
            // rowPitch is width * bpp * samples in the MSAA image layout.
            const uint32_t ms_samples =
                view_ms ? static_cast<uint32_t>(image->info.samples) : 0u;
            const uint32_t high_word =
                view_volume ? depth : (view_ms ? ms_samples : layer_count);
            // Arrayed/cube views whose mip range is not the full image ladder
            // (base mip > 0 or a levelCount subset) need the absolute full
            // per-layer stride; legacy full-range/base-0 descriptors keep
            // the byte-identical packed encoding.
            const bool view_3d_2d_array =
                aurora::vk11::maint::is_3d_2d_array_view(
                    image->info.imageType, image->info.flags,
                    img.view->view_type);
            const bool array_storage_view =
                (view_cube || view_arrayed) && !view_3d_2d_array;
            const uint32_t image_mips =
                image->info.mipLevels ? image->info.mipLevels : 1u;
            const bool full_image_mip_range =
                img.view->base_mip_level == 0 && mip_count == image_mips;
            const bool layer_stride_mode =
                array_storage_view && !full_image_mip_range;
            uint32_t layer_stride = 0;
            if (layer_stride_mode) {
                const ViewGeometry layer_vg = image_view_geometry(img.view);
                if (!layer_vg.ok || layer_vg.layer_stride == 0 ||
                    layer_vg.layer_stride > 0xffffffffull) {
                    *error = "sampled array/cube view layer stride is outside "
                             "the 32-bit descriptor field";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                layer_stride = static_cast<uint32_t>(layer_vg.layer_stride);
            }
            const uint32_t mip_word_low =
                (mip_count & 0xFFFFu) |
                (layer_stride_mode
                     ? aurora::abi::TEXTURE_MIP_COUNT_LAYER_STRIDE
                     : 0u);
            const uint32_t mip_word = mip_word_low | (high_word << 16);
            const uint32_t mip_stride = layer_stride;
            std::memcpy(d + aurora::abi::TEXTURE_MIP_COUNT, &mip_word, 4);
            std::memcpy(d + aurora::abi::TEXTURE_MIP_STRIDE, &mip_stride, 4);
            uint32_t flags = 0;
            if (view_cube) flags |= aurora::abi::TEXTURE_FLAG_CUBE;
            if (view_cube && img.sampler &&
                img.sampler->non_seamless_cube_map)
                flags |= aurora::abi::TEXTURE_FLAG_CUBE_NON_SEAMLESS;
            if (view_arrayed) flags |= aurora::abi::TEXTURE_FLAG_ARRAYED;
            if (view_volume) {
                flags |= aurora::abi::TEXTURE_FLAG_VOLUME;
                if (wrap_w == aurora::abi::
                                  TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE)
                    flags |= aurora::abi::
                        TEXTURE_ADDRESS_W_MIRROR_CLAMP_FLAGS;
                else
                    flags |= wrap_w
                             << aurora::abi::TEXTURE_ADDRESS_W_SHIFT;
            }
            if (srgb) flags |= aurora::abi::TEXTURE_FLAG_SRGB;
            if (!view_ms && img.sampler &&
                img.sampler->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR)
                flags |= aurora::abi::TEXTURE_FLAG_TRILINEAR;
            if (!view_ms && img.sampler && img.sampler->max_anisotropy > 1) {
                const uint32_t code =
                    img.sampler->max_anisotropy >= 8 ? 3u
                    : img.sampler->max_anisotropy >= 4 ? 2u
                                                        : 1u;
                flags |= code << aurora::abi::TEXTURE_ANISO_SHIFT;
            }
            if (descriptor_compare) {
                flags |= aurora::abi::TEXTURE_FLAG_COMPARE;
                const uint32_t cmp_op =
                    compare_on ? static_cast<uint32_t>(img.sampler->compare_op)
                               : 0u;  // VK_COMPARE_OP_NEVER
                flags |= cmp_op << aurora::abi::TEXTURE_COMPARE_OP_SHIFT;
            } else if (reduction_mode !=
                       VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) {
                const uint32_t code =
                    reduction_mode == VK_SAMPLER_REDUCTION_MODE_MIN
                        ? aurora::abi::TEXTURE_REDUCTION_MIN
                        : aurora::abi::TEXTURE_REDUCTION_MAX;
                flags |= code << aurora::abi::TEXTURE_REDUCTION_SHIFT;
            }
            if (wrap_u == aurora::abi::TEXTURE_ADDRESS_BORDER ||
                wrap_v == aurora::abi::TEXTURE_ADDRESS_BORDER ||
                wrap_w == aurora::abi::TEXTURE_ADDRESS_BORDER) {
                uint32_t border = 0;
                if (img.sampler) {
                    switch (img.sampler->border_color) {
                        case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
                        case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
                            border = 1;
                            break;
                        case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
                        case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
                            border = 2;
                            break;
                        default:
                            border = 0;
                            break;
                    }
                }
                flags |= border << aurora::abi::TEXTURE_BORDER_SHIFT;
            }
            // G6.6f: the implicit LOD is computed by TEX.GRAD on the RTL from
            // the fragment UV derivatives.  The descriptor carries the Q4.4
            // mipLodBias plus the sampler [minLod, maxLod] clamp, quantized
            // to integer mip levels (15 saturates to mipCount-1, i.e.
            // VK_LOD_CLAMP_NONE).  Neither value is folded into the bias.
            float bias = img.sampler ? img.sampler->mip_lod_bias : 0.0f;
            if (!(bias >= -8.0f)) bias = -8.0f;  // also maps NaN to -8
            if (bias > 7.9375f) bias = 7.9375f;
            const int32_t bias_q44 = static_cast<int32_t>(std::lround(bias * 16.0f));
            flags |= static_cast<uint32_t>(bias_q44 & 0xff)
                     << aurora::abi::TEXTURE_LOD_BIAS_SHIFT;
            flags |= min_lod << aurora::abi::TEXTURE_MIN_LOD_SHIFT;
            flags |= max_lod << aurora::abi::TEXTURE_MAX_LOD_SHIFT;
            std::memcpy(d + aurora::abi::TEXTURE_FLAGS, &flags, 4);
            // Keep the descriptor-table slot populated with the whole image
            // range (base of layer 0, not the view's layer offset) too, so a
            // shader that loads the slot as a buffer address sees a valid (if
            // unused) range rather than a stale value.  Merged separate
            // image+sampler pair descriptors only overlay the TEX table entry
            // and alias flag for their allocated TEX slot; they must not
            // clobber the 16-byte descriptor table slot.
            if (write_slot) {
                const uint64_t image_base = image->device_address;
                std::memcpy(constants->data() + slot_off, &image_base, 8);
                std::memcpy(constants->data() + slot_off + 8,
                            &image->size, 8);
            }
            const uint32_t alias_slot =
                (tex - aurora::abi::TEXTURE_DESCRIPTOR_TABLE) /
                aurora::abi::TEXTURE_DESCRIPTOR_BYTES;
            if (alias_slot < aurora::abi::TEXTURE_DESCRIPTOR_MAX) {
                const uint32_t alias =
                    format_view_rb_alias_swap(view_format,
                                              image->info.format)
                        ? aurora::abi::TEXTURE_ALIAS_FLAG_RB_SWAP
                        : 0u;
                std::memcpy(constants->data() +
                                aurora::abi::TEXTURE_ALIAS_FLAGS_TABLE +
                                alias_slot * sizeof(uint32_t),
                            &alias, 4);
            }
            return VK_SUCCESS;
    };

    auto fill_storage_valid = [&](uint32_t slot_off,
                                  const aurora::BindingSlot& b,
                                  const AuroraImageDesc& img) -> VkResult {
            VkImage_T* image = img.view->image;
            const VkFormat view_format = img.view->format;
            const bool one_d = image->info.imageType == VK_IMAGE_TYPE_1D;
            const bool three_d = image->info.imageType == VK_IMAGE_TYPE_3D;
            if (one_d != b.storage_1d) {
                *error = std::string("storage image descriptor dimension "
                                     "mismatch: shader expects ") +
                         (b.storage_1d ? "a 1D/1DArray image1D*"
                                       : (b.storage_3d ? "a 3D image3D"
                                                       : "a 2D image2D")) +
                         " but the bound image is " +
                         (one_d ? "VK_IMAGE_TYPE_1D"
                                : (three_d ? "VK_IMAGE_TYPE_3D"
                                           : "VK_IMAGE_TYPE_2D"));
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.storage_3d && !three_d) {
                *error = std::string("storage image descriptor dimension "
                                     "mismatch: shader expects a 3D image3D "
                                     "but the bound image is ") +
                         (one_d ? "VK_IMAGE_TYPE_1D"
                                : "VK_IMAGE_TYPE_2D");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (one_d) {
                const VkImageViewType want_view =
                    b.storage_arrayed ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                                      : VK_IMAGE_VIEW_TYPE_1D;
                if ((img.view->view_type != VK_IMAGE_VIEW_TYPE_1D &&
                     img.view->view_type != VK_IMAGE_VIEW_TYPE_1D_ARRAY) ||
                    img.view->view_type != want_view ||
                    !is_storage_image_format(view_format) ||
                    img.view->mip_levels != 1 ||
                    img.view->layer_count < 1 ||
                    img.view->layer_count > image->info.arrayLayers ||
                    img.view->base_array_layer >= image->info.arrayLayers) {
                    *error = "1D storage image descriptor requires a 1x, "
                             "mipLevels=1 1D/1D_ARRAY view matching the "
                             "shader's image1D/image1DArray type";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            } else if (b.storage_3d) {
                if (img.view->view_type != VK_IMAGE_VIEW_TYPE_3D ||
                    img.view->layer_count != 1 ||
                    img.view->mip_levels != 1 ||
                    img.view->base_array_layer != 0) {
                    *error = "3D storage image descriptor requires a 1x, "
                             "single-mip, single-layer VK_IMAGE_VIEW_TYPE_3D "
                             "view";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            } else if (img.view->view_type != VK_IMAGE_VIEW_TYPE_2D ||
                       img.view->layer_count != 1 ||
                       img.view->mip_levels != 1) {
                // A 2D image2D storage descriptor may still bind a legacy
                // maintenance1 2D view of a 3D image when the image carries
                // VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT; view geometry
                // selects the requested z slice.
                *error = "storage image descriptor requires a single-mip, "
                         "single-layer 2D view";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (image->info.imageType == VK_IMAGE_TYPE_3D &&
                (image->info.flags &
                 VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) != 0 &&
                img.view->view_type == VK_IMAGE_VIEW_TYPE_2D &&
                !device->image_2d_view_of_3d) {
                // VUID-VkDescriptorImageInfo-descriptorType-06713.
                *error = "storage image descriptor binding a 2D view of a 3D "
                         "image created with "
                         "VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT requires "
                         "the enabled VK_EXT_image_2d_view_of_3d "
                         "image2DViewOf3D feature";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if ((img.view->usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0) {
                *error = "image view for descriptor set " +
                         std::to_string(b.set) + " binding " +
                         std::to_string(b.binding) +
                         " lacks VK_IMAGE_USAGE_STORAGE_BIT";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (image->layout != VK_IMAGE_LAYOUT_GENERAL) {
                *error = "storage image for descriptor set " +
                         std::to_string(b.set) + " binding " +
                         std::to_string(b.binding) + " is in layout " +
                         std::to_string(static_cast<int>(image->layout)) +
                         "; transition it to GENERAL before dispatch";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (img.layout != VK_IMAGE_LAYOUT_GENERAL) {
                *error = "storage image descriptor for descriptor set " +
                         std::to_string(b.set) + " binding " +
                         std::to_string(b.binding) + " declares layout " +
                         std::to_string(static_cast<int>(img.layout)) +
                         "; update it with VK_IMAGE_LAYOUT_GENERAL";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkFormat expect_format = VK_FORMAT_R8G8B8A8_UNORM;
            uint32_t fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_UNORM;
            const char* expect_name = "RGBA8_UNORM";
            switch (b.storage_format) {
                case aurora::BindingSlot::StorageFormat::Rgba8Unorm:
                    expect_format = VK_FORMAT_R8G8B8A8_UNORM;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_UNORM;
                    expect_name = "RGBA8_UNORM";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba8Uint:
                    expect_format = VK_FORMAT_R8G8B8A8_UINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_UINT;
                    expect_name = "RGBA8_UINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba8Sint:
                    expect_format = VK_FORMAT_R8G8B8A8_SINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_SINT;
                    expect_name = "RGBA8_SINT";
                    break;
                case aurora::BindingSlot::StorageFormat::R32Uint:
                    expect_format = VK_FORMAT_R32_UINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_UINT;
                    expect_name = "R32_UINT";
                    break;
                case aurora::BindingSlot::StorageFormat::R32Sint:
                    expect_format = VK_FORMAT_R32_SINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_SINT;
                    expect_name = "R32_SINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba16f:
                    expect_format = VK_FORMAT_R16G16B16A16_SFLOAT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA16F;
                    expect_name = "RGBA16F";
                    break;
                case aurora::BindingSlot::StorageFormat::R32Sfloat:
                    expect_format = VK_FORMAT_R32_SFLOAT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_SFLOAT;
                    expect_name = "R32_SFLOAT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba16Uint:
                    expect_format = VK_FORMAT_R16G16B16A16_UINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA16_UINT;
                    expect_name = "RGBA16_UINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba16Sint:
                    expect_format = VK_FORMAT_R16G16B16A16_SINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA16_SINT;
                    expect_name = "RGBA16_SINT";
                    break;
                case aurora::BindingSlot::StorageFormat::R8Uint:
                    expect_format = VK_FORMAT_R8_UINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R8_UINT;
                    expect_name = "R8_UINT";
                    break;
                case aurora::BindingSlot::StorageFormat::R8Sint:
                    expect_format = VK_FORMAT_R8_SINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R8_SINT;
                    expect_name = "R8_SINT";
                    break;
                case aurora::BindingSlot::StorageFormat::R16Uint:
                    expect_format = VK_FORMAT_R16_UINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R16_UINT;
                    expect_name = "R16_UINT";
                    break;
                case aurora::BindingSlot::StorageFormat::R16Sint:
                    expect_format = VK_FORMAT_R16_SINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R16_SINT;
                    expect_name = "R16_SINT";
                    break;
                case aurora::BindingSlot::StorageFormat::R16Sfloat:
                    expect_format = VK_FORMAT_R16_SFLOAT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R16_SFLOAT;
                    expect_name = "R16_SFLOAT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rg16Uint:
                    expect_format = VK_FORMAT_R16G16_UINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RG16_UINT;
                    expect_name = "RG16_UINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rg16Sint:
                    expect_format = VK_FORMAT_R16G16_SINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RG16_SINT;
                    expect_name = "RG16_SINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rg16Sfloat:
                    expect_format = VK_FORMAT_R16G16_SFLOAT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RG16_SFLOAT;
                    expect_name = "RG16_SFLOAT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba8Snorm:
                    expect_format = VK_FORMAT_R8G8B8A8_SNORM;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_SNORM;
                    expect_name = "RGBA8_SNORM";
                    break;
                case aurora::BindingSlot::StorageFormat::Rg32Uint:
                    expect_format = VK_FORMAT_R32G32_UINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RG32_UINT;
                    expect_name = "R32G32_UINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rg32Sint:
                    expect_format = VK_FORMAT_R32G32_SINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RG32_SINT;
                    expect_name = "R32G32_SINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rg32Sfloat:
                    expect_format = VK_FORMAT_R32G32_SFLOAT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RG32_SFLOAT;
                    expect_name = "R32G32_SFLOAT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba32Uint:
                    expect_format = VK_FORMAT_R32G32B32A32_UINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA32_UINT;
                    expect_name = "R32G32B32A32_UINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba32Sint:
                    expect_format = VK_FORMAT_R32G32B32A32_SINT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA32_SINT;
                    expect_name = "R32G32B32A32_SINT";
                    break;
                case aurora::BindingSlot::StorageFormat::Rgba32Sfloat:
                    expect_format = VK_FORMAT_R32G32B32A32_SFLOAT;
                    fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA32_SFLOAT;
                    expect_name = "R32G32B32A32_SFLOAT";
                    break;
                default:
                    *error = "unknown storage-image format metadata " +
                             std::to_string(
                                 static_cast<uint32_t>(b.storage_format));
                    return VK_ERROR_INITIALIZATION_FAILED;
            }
            bool storage_alias = false;
            if (b.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba8Unorm) {
                storage_alias =
                    view_format == VK_FORMAT_B8G8R8A8_UNORM ||
                    view_format == VK_FORMAT_A8B8G8R8_UNORM_PACK32;
            } else if (b.storage_format ==
                       aurora::BindingSlot::StorageFormat::Rgba8Snorm) {
                storage_alias =
                    view_format == VK_FORMAT_A8B8G8R8_SNORM_PACK32;
            } else if (b.storage_format ==
                       aurora::BindingSlot::StorageFormat::Rgba8Uint) {
                storage_alias =
                    view_format == VK_FORMAT_A8B8G8R8_UINT_PACK32;
            } else if (b.storage_format ==
                       aurora::BindingSlot::StorageFormat::Rgba8Sint) {
                storage_alias =
                    view_format == VK_FORMAT_A8B8G8R8_SINT_PACK32;
            }
            const bool bgra8_alias = storage_alias;
            if (view_format != expect_format && !bgra8_alias) {
                *error = std::string("storage image descriptor format "
                                     "mismatch: shader expects ") +
                         expect_name + " but the bound image is format " +
                         std::to_string(static_cast<int>(view_format));
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (image->info.samples != VK_SAMPLE_COUNT_1_BIT ||
                (one_d && image->info.mipLevels != 1)) {
                *error = "storage image must be 1x and 1D images must have "
                         "mipLevels=1";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const ViewGeometry vg = image_view_geometry(img.view);
            if (!vg.ok) {
                *error = std::string("storage image view geometry: ") +
                         vg.error;
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const uint32_t desc = aurora::abi::storage_image_descriptor_offset(
                slot_off);
            if (static_cast<uint64_t>(desc) +
                    aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES >
                constants->size()) {
                *error = "storage-image descriptor offset is outside the "
                         "constant bank";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            uint64_t view_base = image->device_address + vg.base;
            const uint32_t width = vg.width;
            // 1D descriptors reuse the height field as the view's layer
            // count: non-arrayed 1D views have height=1 (y fixed to 0), and
            // 1D_ARRAY views map the shader's layer coordinate onto y with
            // row_pitch = width * bpp as the per-layer byte stride.
            const uint32_t height = one_d ? img.view->layer_count
                                          : vg.height;
            const uint32_t row_pitch =
                static_cast<uint32_t>(vg.row_pitch);
            uint32_t depth_hi = 0;
            if (b.storage_3d) {
                // Single-mip 3D storage view.  A VkImageViewSlicedCreateInfoEXT
                // maps shader W=0..sliceCount-1 to original slices
                // sliceOffset..sliceOffset+sliceCount-1; unsliced views expose
                // the full effective mip depth.
                const uint32_t slice_offset =
                    img.view->sliced ? img.view->slice_offset : 0u;
                depth_hi =
                    img.view->sliced ? img.view->slice_count : vg.depth;
                if (depth_hi == 0) {
                    *error = "3D storage image view has zero effective depth";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (slice_offset != 0) {
                    const uint64_t slice_bytes = image_mip_slice_size(
                        image, img.view->base_mip_level);
                    view_base +=
                        static_cast<uint64_t>(slice_offset) * slice_bytes;
                }
            }
            const uint32_t flag_word =
                format_view_rb_alias_swap(view_format, image->info.format)
                    ? aurora::abi::STORAGE_IMAGE_FLAG_RB_SWAP
                    : 0u;
            uint8_t* d = constants->data() + desc;
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_BASE, &view_base, 8);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_WIDTH, &width, 4);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_HEIGHT, &height, 4);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_ROW_PITCH, &row_pitch,
                        4);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_FORMAT, &fmt, 4);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_FLAGS, &flag_word, 4);
            std::memcpy(d + aurora::abi::STORAGE_IMAGE_FLAGS + 4, &depth_hi,
                        4);
            // Also publish the whole image range (base of layer 0, not the
            // view's layer offset) in the ordinary descriptor slot so the
            // address is visible if the shader ever loads it as a buffer and
            // the RTL relocation range stays inside the allocation.
            const uint64_t image_base = image->device_address;
            std::memcpy(constants->data() + slot_off, &image_base, 8);
            std::memcpy(constants->data() + slot_off + 8,
                        &image->size, 8);
            return VK_SUCCESS;
    };

    auto uniform_texel_format_info =
        [](aurora::BindingSlot::SampledType st, VkFormat* vk_fmt,
           uint32_t* abi_fmt, const char** name) -> bool {
        switch (st) {
            case aurora::BindingSlot::SampledType::Float:
                *vk_fmt = VK_FORMAT_R32_SFLOAT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_SFLOAT;
                *name = "R32_SFLOAT";
                return true;
            case aurora::BindingSlot::SampledType::Uint:
                *vk_fmt = VK_FORMAT_R32_UINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_UINT;
                *name = "R32_UINT";
                return true;
            case aurora::BindingSlot::SampledType::Sint:
                *vk_fmt = VK_FORMAT_R32_SINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_SINT;
                *name = "R32_SINT";
                return true;
        }
        return false;
    };
    auto storage_texel_format_info =
        [](aurora::BindingSlot::StorageFormat sf, VkFormat* vk_fmt,
           uint32_t* abi_fmt, const char** name) -> bool {
        switch (sf) {
            case aurora::BindingSlot::StorageFormat::R32Uint:
                *vk_fmt = VK_FORMAT_R32_UINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_UINT;
                *name = "R32_UINT";
                return true;
            case aurora::BindingSlot::StorageFormat::R32Sint:
                *vk_fmt = VK_FORMAT_R32_SINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_SINT;
                *name = "R32_SINT";
                return true;
            case aurora::BindingSlot::StorageFormat::R32Sfloat:
                *vk_fmt = VK_FORMAT_R32_SFLOAT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_R32_SFLOAT;
                *name = "R32_SFLOAT";
                return true;
            case aurora::BindingSlot::StorageFormat::Rgba8Unorm:
                *vk_fmt = VK_FORMAT_R8G8B8A8_UNORM;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_UNORM;
                *name = "RGBA8_UNORM";
                return true;
            case aurora::BindingSlot::StorageFormat::Rgba16f:
                *vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA16F;
                *name = "RGBA16F";
                return true;
            case aurora::BindingSlot::StorageFormat::Rgba16Uint:
                *vk_fmt = VK_FORMAT_R16G16B16A16_UINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA16_UINT;
                *name = "RGBA16_UINT";
                return true;
            case aurora::BindingSlot::StorageFormat::Rgba16Sint:
                *vk_fmt = VK_FORMAT_R16G16B16A16_SINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA16_SINT;
                *name = "RGBA16_SINT";
                return true;
            case aurora::BindingSlot::StorageFormat::Rgba8Snorm:
                *vk_fmt = VK_FORMAT_R8G8B8A8_SNORM;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_SNORM;
                *name = "RGBA8_SNORM";
                return true;
            case aurora::BindingSlot::StorageFormat::Rgba8Uint:
                *vk_fmt = VK_FORMAT_R8G8B8A8_UINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_UINT;
                *name = "RGBA8_UINT";
                return true;
            case aurora::BindingSlot::StorageFormat::Rgba8Sint:
                *vk_fmt = VK_FORMAT_R8G8B8A8_SINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA8_SINT;
                *name = "RGBA8_SINT";
                return true;
            case aurora::BindingSlot::StorageFormat::Rg32Uint:
                *vk_fmt = VK_FORMAT_R32G32_UINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RG32_UINT;
                *name = "R32G32_UINT";
                return true;
            case aurora::BindingSlot::StorageFormat::Rg32Sint:
                *vk_fmt = VK_FORMAT_R32G32_SINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RG32_SINT;
                *name = "R32G32_SINT";
                return true;
            case aurora::BindingSlot::StorageFormat::Rg32Sfloat:
                *vk_fmt = VK_FORMAT_R32G32_SFLOAT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RG32_SFLOAT;
                *name = "R32G32_SFLOAT";
                return true;
            case aurora::BindingSlot::StorageFormat::Rgba32Uint:
                *vk_fmt = VK_FORMAT_R32G32B32A32_UINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA32_UINT;
                *name = "R32G32B32A32_UINT";
                return true;
            case aurora::BindingSlot::StorageFormat::Rgba32Sint:
                *vk_fmt = VK_FORMAT_R32G32B32A32_SINT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA32_SINT;
                *name = "R32G32B32A32_SINT";
                return true;
            case aurora::BindingSlot::StorageFormat::Rgba32Sfloat:
                *vk_fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
                *abi_fmt = aurora::abi::STORAGE_IMAGE_FORMAT_RGBA32_SFLOAT;
                *name = "R32G32B32A32_SFLOAT";
                return true;
            default:
                return false;
        }
    };

    std::vector<VkImage_T*> storage_images_used;
    std::vector<VkImage_T*> read_images_used;
    for (const aurora::BindingSlot& b : p->used_bindings) {
        const uint32_t bc = b.count ? b.count : 1;
        uint32_t effective = bc;
        bool partially_bound = false;
        for (const BoundDescriptorSet& kv : cmd.sets) {
            if (kv.set != b.set) continue;
            if (kv.pushed) {
                if (!kv.pushed->layout) continue;
                for (const LayoutBinding& lb : kv.pushed->layout->bindings)
                    if (lb.binding == b.binding &&
                        (lb.flags &
                         VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT))
                        partially_bound = true;
                continue;
            }
            VkDescriptorSet_T* ds = kv.descriptor_set;
            if (!ds || ds->h.magic != kMagic) continue;
            auto vit = ds->variable_counts.find(b.binding);
            if (vit != ds->variable_counts.end()) effective = vit->second;
            if (!ds->layout) continue;
            for (const LayoutBinding& lb : ds->layout->bindings)
                if (lb.binding == b.binding &&
                    (lb.flags & VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT))
                    partially_bound = true;
        }
        auto allow_null_at = [&](uint32_t e) {
            return partially_bound || device->null_descriptor || e >= effective;
        };
        if (b.kind != aurora::BindingSlot::Kind::InlineUniformBlock) {
            VkDescriptorSet_T* ds = nullptr;
            for (const BoundDescriptorSet& kv : cmd.sets) {
                if (kv.set == b.set && !kv.pushed && kv.descriptor_set) {
                    ds = kv.descriptor_set;
                    break;
                }
            }
            const LayoutBinding* lb = nullptr;
            if (ds && ds->h.magic == kMagic && ds->layout) {
                for (const LayoutBinding& candidate : ds->layout->bindings)
                    if (candidate.binding == b.binding) lb = &candidate;
            }
            if (lb && lb->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
                for (uint32_t e = 0; e < bc; ++e) {
                    const uint64_t key =
                        (static_cast<uint64_t>(b.binding) << 32) | e;
                    auto ait = ds->active_descriptor_types.find(key);
                    if (ait == ds->active_descriptor_types.end()) continue;
                    const VkDescriptorType active = ait->second;
                    if (active == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) continue;
                    bool compatible = false;
                    switch (b.kind) {
                        case aurora::BindingSlot::Kind::Buffer:
                            compatible =
                                active == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                                active ==
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
                            break;
                        case aurora::BindingSlot::Kind::UniformBuffer:
                            compatible =
                                active == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                                active ==
                                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
                            break;
                        case aurora::BindingSlot::Kind::SampledImage:
                            compatible =
                                b.separate_image
                                    ? active ==
                                          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                                    : (active ==
                                           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                                       active ==
                                           VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
                            break;
                        case aurora::BindingSlot::Kind::Sampler:
                            compatible =
                                active == VK_DESCRIPTOR_TYPE_SAMPLER;
                            break;
                        case aurora::BindingSlot::Kind::StorageImage:
                            compatible =
                                active == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                            break;
                        case aurora::BindingSlot::Kind::InputAttachment:
                            compatible =
                                active ==
                                VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
                            break;
                        case aurora::BindingSlot::Kind::UniformTexelBuffer:
                            compatible =
                                active ==
                                VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
                            break;
                        case aurora::BindingSlot::Kind::StorageTexelBuffer:
                            compatible =
                                active ==
                                VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                            break;
                        case aurora::BindingSlot::Kind::InlineUniformBlock:
                            break;
                    }
                    if (!compatible) {
                        *error = "descriptor set " + std::to_string(b.set) +
                                 " binding " + std::to_string(b.binding) +
                                 " element " + std::to_string(e) +
                                 " has active mutable descriptor type " +
                                 std::to_string(static_cast<int>(active)) +
                                 " which is incompatible with the consuming "
                                 "shader descriptor type";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                }
            }
        }
        if (b.kind == aurora::BindingSlot::Kind::InlineUniformBlock) {
            // Vulkan 1.3 inline uniform block: copy the descriptor-set bytes
            // into the pipeline constant bank at the compiler-assigned
            // offset.  Both RefBackend and the RTL SimBackend execute the
            // same LDC-based shader code.
            VkDescriptorSet_T* ds = nullptr;
            const PushedDescriptorSet* pushed_set = nullptr;
            for (const BoundDescriptorSet& kv : cmd.sets) {
                if (kv.set == b.set) {
                    if (kv.pushed) {
                        pushed_set = kv.pushed.get();
                    } else {
                        ds = kv.descriptor_set;
                    }
                    break;
                }
            }
            if (pushed_set) {
                *error = "descriptor set " + std::to_string(b.set) +
                         " is a push descriptor set and cannot provide "
                         "inline uniform block binding " +
                         std::to_string(b.binding);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!ds || ds->h.magic != kMagic) {
                *error = "descriptor set " + std::to_string(b.set) +
                         " is not bound for inline uniform block binding " +
                         std::to_string(b.binding);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const LayoutBinding* lb = nullptr;
            if (ds->layout) {
                for (const LayoutBinding& candidate : ds->layout->bindings)
                    if (candidate.binding == b.binding) lb = &candidate;
            }
            if (!lb ||
                lb->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
                *error = "descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         " is not a VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK "
                         "layout binding";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            uint32_t capacity = lb->count;
            auto vit = ds->variable_counts.find(b.binding);
            if (vit != ds->variable_counts.end()) capacity = vit->second;
            if (capacity == 0 || (capacity % 4) != 0 ||
                capacity > lb->count) {
                *error = "inline uniform block set " +
                         std::to_string(b.set) + " binding " +
                         std::to_string(b.binding) +
                         " has invalid effective capacity " +
                         std::to_string(capacity) + " bytes";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.inline_size > capacity) {
                *error = "inline uniform block set " +
                         std::to_string(b.set) + " binding " +
                         std::to_string(b.binding) + " capacity " +
                         std::to_string(capacity) +
                         " bytes is smaller than the shader's " +
                         std::to_string(b.inline_size) + "-byte block";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b.const_bank_offset <
                    aurora::abi::INLINE_UNIFORM_TABLE ||
                static_cast<uint64_t>(b.const_bank_offset) + lb->count >
                    constants->size()) {
                *error = "inline uniform block constant-bank offset is "
                         "outside the inline table";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            auto dit = ds->inline_data.find(b.binding);
            if (dit == ds->inline_data.end() ||
                dit->second.size() < capacity) {
                *error = "inline uniform block set " +
                         std::to_string(b.set) + " binding " +
                         std::to_string(b.binding) +
                         " has no allocated descriptor data";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            std::memcpy(constants->data() + b.const_bank_offset,
                        dit->second.data(), capacity);
            if (capacity < lb->count)
                std::memset(constants->data() + b.const_bank_offset + capacity,
                            0, lb->count - capacity);
            continue;
        }
        if (b.kind == aurora::BindingSlot::Kind::InputAttachment) {
            const VkRenderPass_T* rp = cmd.render_pass;
            if (!rp || cmd.subpass >= rp->subpasses.size()) {
                *error = "input attachment binding requires an active "
                         "render-pass subpass";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const VkRenderSubpassDesc& sub = rp->subpasses[cmd.subpass];
            if (b.input_attachment_index >= sub.inputs.size()) {
                *error = "shader input attachment index " +
                         std::to_string(b.input_attachment_index) +
                         " is outside the active subpass input attachments";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const VkAttachmentReference& iref =
                sub.inputs[b.input_attachment_index];
            if (iref.attachment == VK_ATTACHMENT_UNUSED) {
                *error = "shader input attachment index " +
                         std::to_string(b.input_attachment_index) +
                         " is VK_ATTACHMENT_UNUSED in the active subpass";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const uint32_t att = iref.attachment;
            VkImageView_T* expect_view = nullptr;
            if (cmd.has_fb_views) {
                if (att < cmd.fb_views.attachments.size())
                    expect_view = cmd.fb_views.attachments[att];
            } else if (cmd.framebuffer &&
                       att < cmd.framebuffer->attachments.size()) {
                expect_view = cmd.framebuffer->attachments[att];
            }
            if (!expect_view) {
                *error = "active framebuffer has no input attachment view for "
                         "attachment " + std::to_string(att);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            for (uint32_t e = 0; e < bc; ++e) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    e * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "input-attachment descriptor slot is outside the "
                             "constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                AuroraImageDesc img;
                const bool found =
                    resolve_image_descriptor(cmd, b.set, b.binding, e, &img);
                VkImageView_T* in_view = img.view;
                const VkFormat in_fmt =
                    in_view ? in_view->format : VK_FORMAT_UNDEFINED;
                const bool depth_input = is_depth_image_format(in_fmt);
                VkImageAspectFlags depth_aspect = 0;
                bool view_match =
                    img.view == expect_view && in_view != nullptr;
                if (depth_input && in_view && in_view->image &&
                    expect_view && expect_view->image == in_view->image &&
                    expect_view->format == in_fmt) {
                    // Combined depth/stencil input attachments may bind a
                    // per-aspect view of the same attachment image (the
                    // framebuffer attachment view carries all aspects).
                    view_match = true;
                }
                const VkImageAspectFlags allowed_input_aspects =
                    b.input_attachment_index < sub.input_aspects.size()
                        ? sub.input_aspects[b.input_attachment_index]
                        : 0;
                if (depth_input && in_view) {
                    const VkImageAspectFlags present =
                        aurora::depthfmt::present_aspects(in_fmt);
                    const VkImageAspectFlags view_aspect =
                        in_view->aspect_mask &
                        (VK_IMAGE_ASPECT_DEPTH_BIT |
                         VK_IMAGE_ASPECT_STENCIL_BIT);
                    if (view_aspect != 0 && (view_aspect & ~present) == 0 &&
                        (view_aspect & ~allowed_input_aspects) == 0)
                        depth_aspect = view_aspect;
                }
                const bool aspect_ok =
                    !depth_input ||
                    (depth_aspect != 0 &&
                     (((depth_aspect & VK_IMAGE_ASPECT_DEPTH_BIT) == 0) ||
                      format_has_depth_aspect(in_fmt)) &&
                     (((depth_aspect & VK_IMAGE_ASPECT_STENCIL_BIT) == 0) ||
                      format_has_stencil_aspect(in_fmt)));
                const bool ok =
                    found && img.valid &&
                    img.type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT &&
                    view_match && img.view && img.view->image &&
                    img.view->image->bound &&
                    input_attachment_tex_format(img.view->format, nullptr) &&
                    is_supported_input_layout(img.layout) &&
                    img.layout == iref.layout &&
                    img.view->image->layout == iref.layout && aspect_ok;
                if (!ok) {
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " is not a matching input attachment for subpass " +
                             std::to_string(cmd.subpass) +
                             (img.view && is_depth_image_format(img.view->format)
                                  ? " (depth/stencil input-attachment view "
                                    "aspect/layout must match the attachment "
                                    "and selected aspect)"
                                  : " (descriptor/subpass layout must match)");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                VkImage_T* image = in_view->image;
                read_images_used.push_back(image);
                const uint32_t tex =
                    aurora::abi::texture_descriptor_offset(slot_off);
                if (static_cast<uint64_t>(tex) +
                        aurora::abi::TEXTURE_DESCRIPTOR_BYTES >
                    constants->size()) {
                    *error = "input-attachment TEX descriptor offset is "
                             "outside the constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const ViewGeometry vg_in = image_view_geometry(in_view);
                if (!vg_in.ok) {
                    *error = "input-attachment view geometry: " +
                             std::string(vg_in.error);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                // Multiview input attachments read the view layer matching
                // the current view index (baseArrayLayer is baked into the
                // view geometry).
                const uint32_t input_view_layer =
                    (cmd.render_pass && cmd.render_pass->multiview)
                        ? cmd.view_index
                        : 0u;
                const uint64_t base =
                    image->device_address +
                    image_view_layer_offset(in_view, input_view_layer);
                const uint32_t width = vg_in.width;
                const uint32_t height = vg_in.height;
                const uint32_t row_pitch =
                    static_cast<uint32_t>(vg_in.row_pitch);
                uint32_t format = 0;
                if (!input_attachment_tex_format(img.view->format, &format)) {
                    *error = "input attachment format " +
                             std::to_string(
                                 static_cast<int>(img.view->format)) +
                             " has no bounded read encoding";
                    return VK_ERROR_FORMAT_NOT_SUPPORTED;
                }
                if (depth_input) {
                    // Select the aspect returned to OpImageRead.  A view
                    // that exposes both aspects falls back to the single
                    // aspect selected by VkRenderPassInputAttachmentAspect*.
                    VkImageAspectFlags sel = depth_aspect;
                    if (sel ==
                        (VK_IMAGE_ASPECT_DEPTH_BIT |
                         VK_IMAGE_ASPECT_STENCIL_BIT)) {
                        if (!(allowed_input_aspects &
                              VK_IMAGE_ASPECT_STENCIL_BIT))
                            sel = VK_IMAGE_ASPECT_DEPTH_BIT;
                        else if (!(allowed_input_aspects &
                                   VK_IMAGE_ASPECT_DEPTH_BIT))
                            sel = VK_IMAGE_ASPECT_STENCIL_BIT;
                        else
                            sel = format_has_depth_aspect(in_fmt)
                                      ? VK_IMAGE_ASPECT_DEPTH_BIT
                                      : VK_IMAGE_ASPECT_STENCIL_BIT;
                    }
                    if (device->backend &&
                        device->backend->rtl_graphics()) {
                        // The RTL TMU decodes the bounded depth/stencil
                        // input aspects through additive descriptor IDs
                        // (TLD-only, linear image layout).
                        if (!aurora_renderpass::
                                input_attachment_rtl_depth_format(
                                    in_fmt, sel, &format)) {
                            *error = "depth/stencil input-attachment format " +
                                     std::to_string(
                                         static_cast<int>(in_fmt)) +
                                     " aspect has no bounded RTL TMU "
                                     "encoding";
                            return VK_ERROR_FORMAT_NOT_SUPPORTED;
                        }
                    } else {
                        format |= (sel & VK_IMAGE_ASPECT_STENCIL_BIT)
                                      ? aurora::abi::
                                            TEXTURE_FORMAT_INPUT_STENCIL
                                      : aurora::abi::
                                            TEXTURE_FORMAT_INPUT_DEPTH;
                    }
                }
                const uint32_t mip_word = 1u;  // one level, no layers
                const uint32_t flags = 0;      // nearest, clamp, no compare
                uint8_t* d = constants->data() + tex;
                std::memset(d, 0, aurora::abi::TEXTURE_DESCRIPTOR_BYTES);
                std::memcpy(d + aurora::abi::TEXTURE_TEXEL_BASE, &base, 8);
                std::memcpy(d + aurora::abi::TEXTURE_WIDTH, &width, 4);
                std::memcpy(d + aurora::abi::TEXTURE_HEIGHT, &height, 4);
                std::memcpy(d + aurora::abi::TEXTURE_ROW_PITCH, &row_pitch,
                            4);
                std::memcpy(d + aurora::abi::TEXTURE_FORMAT, &format, 4);
                std::memcpy(d + aurora::abi::TEXTURE_MIP_COUNT, &mip_word,
                            4);
                std::memcpy(d + aurora::abi::TEXTURE_FLAGS, &flags, 4);
                const uint32_t input_alias_slot =
                    (slot_off - aurora::abi::DESCRIPTOR_TABLE) /
                    aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (input_alias_slot < aurora::abi::TEXTURE_DESCRIPTOR_MAX) {
                    const uint32_t alias =
                        format_view_rb_alias_swap(img.view->format,
                                                  image->info.format)
                            ? aurora::abi::TEXTURE_ALIAS_FLAG_RB_SWAP
                            : 0u;
                    std::memcpy(constants->data() +
                                    aurora::abi::TEXTURE_ALIAS_FLAGS_TABLE +
                                    input_alias_slot * sizeof(uint32_t),
                                &alias, 4);
                }
                // Keep the descriptor-table slot on the whole image from
                // layer 0 (the TEX descriptor above carries the per-view
                // layer base), so range checks against the allocation stay
                // valid for baseArrayLayer/view-index offsets.
                const uint64_t image_base = image->device_address;
                std::memcpy(constants->data() + slot_off, &image_base, 8);
                std::memcpy(constants->data() + slot_off + 8, &image->size,
                            8);
            }
            continue;
        }
        if (b.kind == aurora::BindingSlot::Kind::UniformTexelBuffer ||
            b.kind == aurora::BindingSlot::Kind::StorageTexelBuffer) {
            const bool uniform =
                b.kind == aurora::BindingSlot::Kind::UniformTexelBuffer;
            VkFormat expect_fmt = VK_FORMAT_UNDEFINED;
            uint32_t abi_fmt = 0;
            const char* expect_name = "";
            bool fmt_ok_meta = false;
            if (uniform) {
                fmt_ok_meta = uniform_texel_format_info(
                    b.sampled, &expect_fmt, &abi_fmt, &expect_name);
            } else {
                fmt_ok_meta = storage_texel_format_info(
                    b.storage_format, &expect_fmt, &abi_fmt, &expect_name);
            }
            if (!fmt_ok_meta) {
                *error = "shader metadata for texel buffer binding " +
                         std::to_string(b.binding) +
                         " uses an unsupported bound format";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const VkDescriptorType want_type =
                uniform ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                        : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
            for (uint32_t e = 0; e < bc; ++e) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    e * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "texel-buffer descriptor slot is outside the "
                             "constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const uint32_t desc =
                    aurora::abi::storage_image_descriptor_offset(slot_off);
                if (static_cast<uint64_t>(desc) +
                        aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES >
                    constants->size()) {
                    *error = "texel-buffer descriptor offset is outside the "
                             "constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                AuroraTexelDesc td;
                const bool found =
                    resolve_texel_descriptor(cmd, b.set, b.binding, e, &td);
                const bool ok =
                    found && td.valid && td.type == want_type && td.view &&
                    td.view->buffer && td.view->buffer->bound &&
                    (td.view->buffer->usage &
                     (uniform ? VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
                              : VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT)) !=
                        0;
                if (!ok) {
                    if (allow_null_at(e)) {
                        std::memset(constants->data() + desc, 0,
                                    aurora::abi::
                                        STORAGE_IMAGE_DESCRIPTOR_BYTES);
                        std::memcpy(constants->data() + slot_off, &zero, 8);
                        std::memcpy(constants->data() + slot_off + 8, &zero,
                                    8);
                        continue;
                    }
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " is not a bound " +
                             (uniform ? "uniform" : "storage") +
                             " texel buffer descriptor";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                VkBufferView_T* view = td.view;
                if (uniform) {
                    const aurora::fmt::FormatDesc* fd =
                        aurora::fmt::find_format(view->format);
                    bool type_ok = false;
                    if (fd) {
                        switch (b.sampled) {
                            case aurora::BindingSlot::SampledType::Float:
                                type_ok = !aurora::fmt::is_integer_format(
                                    view->format);
                                break;
                            case aurora::BindingSlot::SampledType::Uint:
                                type_ok =
                                    aurora::fmt::is_uint_format(view->format);
                                break;
                            case aurora::BindingSlot::SampledType::Sint:
                                type_ok =
                                    aurora::fmt::is_sint_format(view->format);
                                break;
                        }
                    }
                    if (!type_ok) {
                        *error = "uniform texel buffer descriptor format "
                                 "mismatch at set " +
                                 std::to_string(b.set) + " binding " +
                                 std::to_string(b.binding) +
                                 ": shader sampled type " +
                                 std::to_string(static_cast<int>(b.sampled)) +
                                 " is not compatible with bound view format " +
                                 std::to_string(
                                     static_cast<int>(view->format));
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    abi_fmt =
                        aurora::fmt::storage_abi_format(view->format);
                    if (abi_fmt == UINT32_MAX) {
                        *error = "uniform texel buffer view format " +
                                 std::to_string(
                                     static_cast<int>(view->format)) +
                                 " has no descriptor format id";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                } else {
                    bool storage_alias = false;
                    if (b.storage_format == aurora::BindingSlot::
                                                StorageFormat::Rgba8Unorm) {
                        storage_alias =
                            view->format == VK_FORMAT_B8G8R8A8_UNORM ||
                            view->format ==
                                VK_FORMAT_A8B8G8R8_UNORM_PACK32;
                    } else if (b.storage_format ==
                               aurora::BindingSlot::StorageFormat::
                                   Rgba8Snorm) {
                        storage_alias =
                            view->format ==
                            VK_FORMAT_A8B8G8R8_SNORM_PACK32;
                    } else if (b.storage_format ==
                               aurora::BindingSlot::StorageFormat::
                                   Rgba8Uint) {
                        storage_alias =
                            view->format ==
                            VK_FORMAT_A8B8G8R8_UINT_PACK32;
                    } else if (b.storage_format ==
                               aurora::BindingSlot::StorageFormat::
                                   Rgba8Sint) {
                        storage_alias =
                            view->format ==
                            VK_FORMAT_A8B8G8R8_SINT_PACK32;
                    }
                    if (view->format != expect_fmt && !storage_alias) {
                        *error = std::string("storage") +
                                 " texel buffer descriptor format mismatch: "
                                 "shader expects " + expect_name +
                                 " but the bound buffer view is format " +
                                 std::to_string(
                                     static_cast<int>(view->format));
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                }
                const uint64_t base =
                    view->buffer->device_address + view->offset;
                // The compiler maps a texel-buffer coordinate to (x=0,
                // y=index) so the existing storage-image LDG lowering computes
                // index * row_pitch.  width stays 1 for bounds checks, height
                // is the element count (used by imageSize queries) and
                // row_pitch carries the per-format texel stride.
                const uint32_t width = 1;
                const uint32_t height = view->texel_count;
                const uint32_t row_pitch = view->texel_bytes;
                const uint32_t flags =
                    aurora::fmt::texel_format_meta(view->format);
                uint8_t* d = constants->data() + desc;
                std::memcpy(d + aurora::abi::STORAGE_IMAGE_BASE, &base, 8);
                std::memcpy(d + aurora::abi::STORAGE_IMAGE_WIDTH, &width, 4);
                std::memcpy(d + aurora::abi::STORAGE_IMAGE_HEIGHT, &height, 4);
                std::memcpy(d + aurora::abi::STORAGE_IMAGE_ROW_PITCH,
                            &row_pitch, 4);
                std::memcpy(d + aurora::abi::STORAGE_IMAGE_FORMAT, &abi_fmt,
                            4);
                std::memcpy(d + aurora::abi::STORAGE_IMAGE_FLAGS, &flags, 4);
                std::memcpy(d + aurora::abi::STORAGE_IMAGE_FLAGS + 4, &flags,
                            4);
                const uint64_t range = view->range;
                std::memcpy(constants->data() + slot_off, &base, 8);
                std::memcpy(constants->data() + slot_off + 8, &range, 8);
            }
            if (bc > 1) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    bc * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "texel-buffer null slot is outside the constant "
                             "bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const uint32_t desc =
                    aurora::abi::storage_image_descriptor_offset(slot_off);
                if (static_cast<uint64_t>(desc) +
                        aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES >
                    constants->size()) {
                    *error = "texel-buffer null descriptor offset is outside "
                             "the constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                std::memset(constants->data() + desc, 0,
                            aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES);
                std::memcpy(constants->data() + slot_off, &zero, 8);
                std::memcpy(constants->data() + slot_off + 8, &zero, 8);
            }
            continue;
        }
        if (b.kind == aurora::BindingSlot::Kind::StorageImage) {
            for (uint32_t e = 0; e < bc; ++e) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    e * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "storage-image descriptor slot is outside the "
                             "constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                AuroraImageDesc img;
                const bool ok =
                    resolve_image_descriptor(cmd, b.set, b.binding, e, &img) &&
                    img.valid && img.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                    img.view && img.view->image && img.view->image->bound;
                if (!ok) {
                    if (allow_null_at(e)) {
                        const uint32_t desc =
                            aurora::abi::storage_image_descriptor_offset(
                                slot_off);
                        if (static_cast<uint64_t>(desc) +
                                aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES >
                            constants->size()) {
                            *error = "storage-image descriptor offset is "
                                     "outside the constant bank";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        std::memset(constants->data() + desc, 0,
                                    aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES);
                        std::memcpy(constants->data() + slot_off, &zero, 8);
                        std::memcpy(constants->data() + slot_off + 8, &zero, 8);
                        continue;
                    }
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " is not a bound storage image";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const VkResult r = fill_storage_valid(slot_off, b, img);
                if (r != VK_SUCCESS) return r;
                storage_images_used.push_back(img.view->image);
            }
            if (bc > 1) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    bc * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "storage-image null slot is outside the constant "
                             "bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const uint32_t desc =
                    aurora::abi::storage_image_descriptor_offset(slot_off);
                if (static_cast<uint64_t>(desc) +
                        aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES >
                    constants->size()) {
                    *error = "storage-image null descriptor offset is outside "
                             "the constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                std::memset(constants->data() + desc, 0,
                            aurora::abi::STORAGE_IMAGE_DESCRIPTOR_BYTES);
                std::memcpy(constants->data() + slot_off, &zero, 8);
                std::memcpy(constants->data() + slot_off + 8, &zero, 8);
            }
            continue;
        }
        if (b.kind == aurora::BindingSlot::Kind::SampledImage) {
            for (uint32_t e = 0; e < bc; ++e) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    e * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "sampled-image descriptor slot is outside the "
                             "constant bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                AuroraImageDesc img;
                const bool found =
                    resolve_image_descriptor(cmd, b.set, b.binding, e, &img);
                if (!found || !img.valid) {
                    if (allow_null_at(e)) {
                        const uint32_t tex =
                            aurora::abi::texture_descriptor_offset(slot_off);
                        if (!fill_null_sampled_descriptor(device, b, tex,
                                                          constants, error))
                            return VK_ERROR_INITIALIZATION_FAILED;
                        std::memcpy(constants->data() + slot_off, &zero, 8);
                        std::memcpy(constants->data() + slot_off + 8, &zero, 8);
                        continue;
                    }
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " is not a bound sampled image";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (b.separate_image &&
                    img.type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
                    *error = "separate sampled image binding set " +
                             std::to_string(b.set) + " binding " +
                             std::to_string(b.binding) + " element " +
                             std::to_string(e) +
                             " requires a VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE "
                             "descriptor (combined image samplers are not "
                             "valid for OpTypeImage)";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (img.type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
                    img.type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " is not a sampled-image descriptor";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (!img.view || !img.view->image ||
                    !img.view->image->bound) {
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " is not a bound sampled image";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const uint32_t tex_off =
                    aurora::abi::texture_descriptor_offset(slot_off);
                const VkResult r = fill_sampled_valid(
                    slot_off, tex_off, b, img, true,
                    b.separate_image && !img.sampler);
                if (r != VK_SUCCESS) return r;
                read_images_used.push_back(img.view->image);
            }
            if (bc > 1) {
                const uint32_t slot_off =
                    b.const_bank_offset +
                    bc * aurora::abi::DESCRIPTOR_SLOT_BYTES;
                if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                    constants->size()) {
                    *error = "sampled-image null slot is outside the constant "
                             "bank";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const uint32_t tex =
                    aurora::abi::texture_descriptor_offset(slot_off);
                if (!fill_null_sampled_descriptor(device, b, tex, constants,
                                                  error))
                    return VK_ERROR_INITIALIZATION_FAILED;
                std::memcpy(constants->data() + slot_off, &zero, 8);
                std::memcpy(constants->data() + slot_off + 8, &zero, 8);
            }
            continue;
        }
        if (b.kind == aurora::BindingSlot::Kind::Sampler) {
            // Separate sampler descriptors live in the descriptor set / push
            // snapshot and are merged into paired TEX descriptors in the pair
            // loop below; the SAMPLER binding's own constant-bank slot does
            // not hold shader-visible data.
            continue;
        }
        // Storage/uniform buffers (possibly a descriptor array).
        for (uint32_t e = 0; e < bc; ++e) {
            const uint32_t slot_off =
                b.const_bank_offset + e * aurora::abi::DESCRIPTOR_SLOT_BYTES;
            if (slot_off + aurora::abi::DESCRIPTOR_SLOT_BYTES >
                constants->size()) {
                *error = "descriptor array slot is outside the constant bank";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            ResolvedDescriptor d;
            bool dynamic = false;
            uint32_t dynamic_offset = 0;
            const bool present =
                e < effective &&
                resolve_descriptor(cmd, b.set, b.binding, e, &d, &dynamic,
                                   &dynamic_offset) &&
                d.valid;
            if (!present) {
                if (allow_null_at(e)) {
                    std::memcpy(constants->data() + slot_off, &zero, 8);
                    std::memcpy(constants->data() + slot_off + 8, &zero, 8);
                    continue;
                }
                *error = "descriptor set " + std::to_string(b.set) +
                         " binding " + std::to_string(b.binding) +
                         " element " + std::to_string(e) +
                         " is not bound/written before the command";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (dynamic) {
                if (d.base_offset > d.buffer_size ||
                    dynamic_offset > d.buffer_size - d.base_offset ||
                    d.range > d.buffer_size - d.base_offset - dynamic_offset) {
                    *error = "descriptor set " + std::to_string(b.set) +
                             " binding " + std::to_string(b.binding) +
                             " element " + std::to_string(e) +
                             " dynamic offset " +
                             std::to_string(dynamic_offset) +
                             " with descriptor offset " +
                             std::to_string(d.base_offset) + " range " +
                             std::to_string(d.range) + " exceeds the " +
                             std::to_string(d.buffer_size) +
                             "-byte buffer";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                d.address += dynamic_offset;
            }
            std::memcpy(constants->data() + slot_off, &d.address, 8);
            std::memcpy(constants->data() + slot_off + 8, &d.range, 8);
        }
    }
    // Bounded separate image + sampler pairings: merge each unique
    // (SAMPLED_IMAGE, SAMPLER) pairing into the compiler-allocated 48-byte TEX
    // descriptor slot.  Sampler state validation (filter/wrap/mipmap/bias/
    // anisotropic/compare/border/format pairing) is shared with combined
    // image samplers through fill_sampled_valid.
    auto pair_binding_allow_null = [&](uint32_t set, uint32_t binding) {
        if (device->null_descriptor) return true;
        for (const BoundDescriptorSet& kv : cmd.sets) {
            if (kv.set != set) continue;
            if (kv.pushed) {
                if (!kv.pushed->layout) continue;
                for (const LayoutBinding& lb : kv.pushed->layout->bindings)
                    if (lb.binding == binding &&
                        (lb.flags &
                         VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT))
                        return true;
                continue;
            }
            VkDescriptorSet_T* ds = kv.descriptor_set;
            if (!ds || ds->h.magic != kMagic || !ds->layout) continue;
            for (const LayoutBinding& lb : ds->layout->bindings)
                if (lb.binding == binding &&
                    (lb.flags & VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT))
                    return true;
        }
        return false;
    };
    for (const aurora::SampledImagePair& pair : p->sampled_image_pairs) {
        const uint32_t base = aurora::abi::TEXTURE_DESCRIPTOR_TABLE;
        if (pair.tex_descriptor_offset < base ||
            pair.tex_descriptor_offset >=
                base + aurora::abi::TEXTURE_DESCRIPTOR_MAX *
                           aurora::abi::TEXTURE_DESCRIPTOR_BYTES ||
            ((pair.tex_descriptor_offset - base) %
             aurora::abi::TEXTURE_DESCRIPTOR_BYTES) != 0) {
            *error = "separate image/sampler pair TEX descriptor offset is "
                     "outside the constant-bank TEX descriptor table";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const aurora::BindingSlot* image_b = nullptr;
        for (const aurora::BindingSlot& b : p->used_bindings) {
            if (b.set == pair.image_set &&
                b.binding == pair.image_binding &&
                b.kind == aurora::BindingSlot::Kind::SampledImage) {
                image_b = &b;
                break;
            }
        }
        if (!image_b || !image_b->separate_image) {
            *error = "separate image/sampler pair references no separate "
                     "sampled-image binding metadata";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        AuroraImageDesc image_desc;
        AuroraImageDesc sampler_desc;
        const bool image_present =
            resolve_image_descriptor(cmd, pair.image_set, pair.image_binding,
                                     0, &image_desc);
        const bool sampler_present =
            resolve_image_descriptor(cmd, pair.sampler_set,
                                     pair.sampler_binding, 0,
                                     &sampler_desc);
        if (image_present && image_desc.valid &&
            image_desc.type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
            *error = "separate image/sampler pair image binding set " +
                     std::to_string(pair.image_set) + " binding " +
                     std::to_string(pair.image_binding) +
                     " is not a VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE descriptor";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (sampler_present && sampler_desc.valid &&
            sampler_desc.type != VK_DESCRIPTOR_TYPE_SAMPLER) {
            *error = "separate image/sampler pair sampler binding set " +
                     std::to_string(pair.sampler_set) + " binding " +
                     std::to_string(pair.sampler_binding) +
                     " is not a VK_DESCRIPTOR_TYPE_SAMPLER descriptor";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const bool image_found =
            image_present && image_desc.valid && image_desc.view &&
            image_desc.view->image && image_desc.view->image->bound;
        const bool sampler_found =
            sampler_present && sampler_desc.valid && sampler_desc.sampler;
        if (!image_found || !sampler_found) {
            const bool image_ok =
                !image_found &&
                pair_binding_allow_null(pair.image_set, pair.image_binding);
            const bool sampler_ok =
                !sampler_found &&
                pair_binding_allow_null(pair.sampler_set,
                                        pair.sampler_binding);
            if ((!image_found && !image_ok) ||
                (!sampler_found && !sampler_ok)) {
                *error = "separate image/sampler pair (set " +
                         std::to_string(pair.image_set) + " binding " +
                         std::to_string(pair.image_binding) + " + set " +
                         std::to_string(pair.sampler_set) + " binding " +
                         std::to_string(pair.sampler_binding) +
                         ") has an unbound/invalid sampled image or sampler "
                         "descriptor";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!fill_null_sampled_descriptor(
                    device, *image_b, pair.tex_descriptor_offset, constants,
                    error))
                return VK_ERROR_INITIALIZATION_FAILED;
            const uint32_t alias_slot =
                (pair.tex_descriptor_offset - base) /
                aurora::abi::TEXTURE_DESCRIPTOR_BYTES;
            if (alias_slot < aurora::abi::TEXTURE_DESCRIPTOR_MAX) {
                const uint32_t alias = 0;
                std::memcpy(constants->data() +
                                aurora::abi::TEXTURE_ALIAS_FLAGS_TABLE +
                                alias_slot * sizeof(uint32_t),
                            &alias, 4);
            }
            continue;
        }
        if (sampler_desc.sampler->has_ycbcr) {
            *error = "separate SAMPLER descriptor enables YCbCr conversion; "
                     "YCbCr requires a combined image sampler with matching "
                     "view/sampler conversions";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        VkImage_T* pair_image = image_desc.view->image;
        if (is_ycbcr_conversion_format(pair_image->info.format) ||
            image_desc.view->ycbcr_plane_view) {
            *error = "separate image/sampler YCbCr multi-planar/plane view "
                     "pairings are not supported; use a combined image "
                     "sampler with matching YCbCr conversions";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        AuroraImageDesc merged = image_desc;
        merged.sampler = sampler_desc.sampler;
        merged.sampler_id = sampler_desc.sampler_id;
        const VkResult r = fill_sampled_valid(
            0, pair.tex_descriptor_offset, *image_b, merged, false, false);
        if (r != VK_SUCCESS) return r;
        read_images_used.push_back(pair_image);
    }
    // Bounded aliasing rule: an image may be bound by multiple storage-image
    // descriptors, but the same image may not be simultaneously used as a
    // storage image and as a sampled/combined/input-attachment image in one
    // dispatch (the storage path has no read/write hazard tracking).
    for (VkImage_T* s : storage_images_used) {
        for (VkImage_T* r : read_images_used) {
            if (s == r) {
                *error = "storage image aliases a sampled/input image in the "
                         "same dispatch; alias-free bindings are required";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
    }
    return VK_SUCCESS;
}

VkResult execute_dispatch(VkDevice_T* device, const Cmd& cmd,
                          QueryExecuteState* qstate, std::string* error) {
    if (!cmd.pipeline) {
        *error = "vkCmdDispatch without a bound compute pipeline";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPipeline_T* p = cmd.pipeline;
    aurora::Kernel kernel = p->kernel;
    kernel.protected_operation = g_protected_operation;
    kernel.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    auto put_u32 = [&](uint32_t off, uint32_t v) {
        std::memcpy(kernel.constants.data() + off, &v, 4);
    };
    put_u32(aurora::abi::HEADER_GRID + 0, cmd.gx);
    put_u32(aurora::abi::HEADER_GRID + 4, cmd.gy);
    put_u32(aurora::abi::HEADER_GRID + 8, cmd.gz);
    put_u32(aurora::abi::HEADER_BASE_GROUP + 0, cmd.bgx);
    put_u32(aurora::abi::HEADER_BASE_GROUP + 4, cmd.bgy);
    put_u32(aurora::abi::HEADER_BASE_GROUP + 8, cmd.bgz);
    put_u32(aurora::abi::HEADER_BLOCK + 0, p->local_size[0]);
    put_u32(aurora::abi::HEADER_BLOCK + 4, p->local_size[1]);
    put_u32(aurora::abi::HEADER_BLOCK + 8, p->local_size[2]);
    put_u32(aurora::abi::HEADER_SMEM, kernel.smem_bytes);
    std::memcpy(kernel.constants.data() + aurora::abi::PUSH_CONSTANT, cmd.push,
                kMaxPushConstantBytes);

    VkResult fill = fill_pipeline_descriptors(device, cmd, p,
                                              &kernel.constants, error);
    if (fill != VK_SUCCESS) return fill;
    kernel.launch.grid[0] = cmd.gx;
    kernel.launch.grid[1] = cmd.gy;
    kernel.launch.grid[2] = cmd.gz;
    kernel.launch.block[0] = p->local_size[0];
    kernel.launch.block[1] = p->local_size[1];
    kernel.launch.block[2] = p->local_size[2];
    kernel.max_instructions = 100'000'000;
    if (QuerySlotState* stats_slot =
            active_query_slot(qstate, VK_QUERY_TYPE_PIPELINE_STATISTICS)) {
        // RTL hardware counter path: the SimBackend programs PipelineStats to
        // add this dispatch's CU launch invocations to the packed result.
        kernel.pipeline_stats_addr = stats_slot->result_addr;
        kernel.pipeline_stats_mask = stats_slot->pool->statistics;
        kernel.pipeline_stats_kind = 1;  // compute
    }

    aurora::DispatchResult r = device->backend->dispatch(kernel, device->memory);
    if (!r.ok) {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "AISA %s at pc=0x%x (workgroup %u, warp %u, lane %u): %s",
                      aurora::fault_name(r.fault.code), r.fault.pc,
                      r.fault.workgroup, r.fault.warp, r.fault.lane,
                      r.fault.message.c_str());
        *error = buf;
        return VK_ERROR_DEVICE_LOST;
    }
    // PipelineStatistics COMPUTE_SHADER_INVOCATIONS counts every compute
    // shader invocation launched by this dispatch (workgroups * local size).
    const uint64_t invocations =
        static_cast<uint64_t>(cmd.gx) * cmd.gy * cmd.gz *
        p->local_size[0] * p->local_size[1] * p->local_size[2];
    add_pipeline_statistic(qstate, kStatComputeShaderInvocations,
                           invocations);
    return VK_SUCCESS;
}


}  // namespace aurora_icd
