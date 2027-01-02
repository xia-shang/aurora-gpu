// Pipeline layouts, pipelines, and pipeline caches.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

#include <algorithm>
#include <chrono>
#include <type_traits>

namespace {

uint64_t steady_elapsed_ns(std::chrono::steady_clock::time_point start,
                           std::chrono::steady_clock::time_point end) {
    const auto ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
    return ns > 0 ? static_cast<uint64_t>(ns) : uint64_t{0};
}

}  // namespace

// ---------------------------------------------------------------------------
// Pipeline layout / pipelines
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineLayout(
    VkDevice device, const VkPipelineLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkPipelineLayout* pPipelineLayout) {
    if (!valid_device(device) || !pCreateInfo || !pPipelineLayout)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType !=
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO) {
        ICD_ERROR("vkCreatePipelineLayout: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->flags != 0 || pCreateInfo->pNext) {
        ICD_ERROR("vkCreatePipelineLayout: layout flags/pNext are not "
                  "supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->setLayoutCount > 0 && !pCreateInfo->pSetLayouts) {
        ICD_ERROR("vkCreatePipelineLayout: null pSetLayouts with count %u",
                  pCreateInfo->setLayoutCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->pushConstantRangeCount > 0 &&
        !pCreateInfo->pPushConstantRanges) {
        ICD_ERROR("vkCreatePipelineLayout: null pPushConstantRanges with "
                  "count %u", pCreateInfo->pushConstantRangeCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->setLayoutCount > 8) {
        ICD_ERROR("vkCreatePipelineLayout: more than 8 descriptor sets");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    std::lock_guard<std::recursive_mutex> descriptor_lock(
        dev->descriptor_mutex);
    VkPipelineLayout_T* l =
        new_obj_alloc<VkPipelineLayout_T>(pAllocator);
    if (!l) return VK_ERROR_OUT_OF_HOST_MEMORY;
    l->h.type = ObjType::PipelineLayout;
    l->device = dev;
    uint32_t push_layout_count = 0;
    for (uint32_t i = 0; i < pCreateInfo->setLayoutCount; ++i) {
        VkDescriptorSetLayout_T* sl = reinterpret_cast<VkDescriptorSetLayout_T*>(
            pCreateInfo->pSetLayouts[i]);
        if (!is_obj(&sl->h, ObjType::DescriptorSetLayout) ||
            sl->device != dev ||
            dev->live_descriptor_set_layouts.count(sl) == 0) {
            ICD_ERROR("vkCreatePipelineLayout: invalid or destroyed descriptor "
                      "set layout %u", i);
            free_obj(l);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if ((sl->flags &
             VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) != 0) {
            ++push_layout_count;
            if (push_layout_count > 1) {
                // VUID-VkPipelineLayoutCreateInfo-pSetLayouts-00293.
                ICD_ERROR("vkCreatePipelineLayout: at most one descriptor set "
                          "layout may be created with "
                          "VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_"
                          "KHR");
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        l->set_layouts.push_back(sl);
    }
    // VK_KHR_maintenance7 / descriptor-indexing dynamic buffer limits:
    // count dynamic uniform/storage descriptors across all set layouts,
    // separating layouts created without UPDATE_AFTER_BIND_POOL_BIT (which
    // count against the non-update-after-bind total limits) from all layouts
    // (which count against the max(core/uab, maintenance7 total) limits).
    // With maintenance7 enabled the total limits replace the legacy core
    // per-type limits; both are reported truthfully as the same bounded
    // capacity in this implementation, so the validation is exact in either
    // feature state.
    {
        uint64_t all_uniform_dyn = 0, all_storage_dyn = 0;
        uint64_t non_uab_uniform_dyn = 0, non_uab_storage_dyn = 0;
        for (const VkDescriptorSetLayout_T* sl : l->set_layouts) {
            const bool uab_pool =
                (sl->flags &
                 VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) !=
                0;
            for (const LayoutBinding& lb : sl->bindings) {
                if (lb.count == 0) continue;
                if (lb.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
                    all_uniform_dyn += lb.count;
                    if (!uab_pool) non_uab_uniform_dyn += lb.count;
                } else if (lb.type ==
                           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
                    all_storage_dyn += lb.count;
                    if (!uab_pool) non_uab_storage_dyn += lb.count;
                }
            }
        }
        const uint64_t non_uab_uniform_limit =
            maintenance7_feature_enabled(dev)
                ? kMaxDescriptorSetTotalUniformBuffersDynamic
                : kMaxDescriptorSetUniformBuffersDynamic;
        const uint64_t non_uab_storage_limit =
            maintenance7_feature_enabled(dev)
                ? kMaxDescriptorSetTotalStorageBuffersDynamic
                : kMaxDescriptorSetStorageBuffersDynamic;
        const uint64_t all_uniform_limit = std::max(
            uint64_t{kMaxDescriptorSetTotalUniformBuffersDynamic},
            uint64_t{kMaxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic});
        const uint64_t all_storage_limit = std::max(
            uint64_t{kMaxDescriptorSetTotalStorageBuffersDynamic},
            uint64_t{kMaxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic});
        const uint64_t total_limit = std::max(
            uint64_t{kMaxDescriptorSetTotalBuffersDynamic},
            uint64_t{kMaxDescriptorSetUpdateAfterBindTotalBuffersDynamic});
        if (non_uab_uniform_dyn > non_uab_uniform_limit) {
            ICD_ERROR("vkCreatePipelineLayout: %llu non-UPDATE_AFTER_BIND "
                      "dynamic uniform buffer descriptor(s) exceed the limit "
                      "%llu (VUID-VkPipelineLayoutCreateInfo-maintenance7-"
                      "10003 / descriptorType-03030)",
                      static_cast<unsigned long long>(non_uab_uniform_dyn),
                      static_cast<unsigned long long>(non_uab_uniform_limit));
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (non_uab_storage_dyn > non_uab_storage_limit) {
            ICD_ERROR("vkCreatePipelineLayout: %llu non-UPDATE_AFTER_BIND "
                      "dynamic storage buffer descriptor(s) exceed the limit "
                      "%llu (VUID-VkPipelineLayoutCreateInfo-maintenance7-"
                      "10004 / descriptorType-03032)",
                      static_cast<unsigned long long>(non_uab_storage_dyn),
                      static_cast<unsigned long long>(non_uab_storage_limit));
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (maintenance7_feature_enabled(dev) &&
            non_uab_uniform_dyn + non_uab_storage_dyn > total_limit) {
            ICD_ERROR("vkCreatePipelineLayout: %llu non-UPDATE_AFTER_BIND "
                      "dynamic buffer descriptor(s) exceed the total limit "
                      "%llu (VUID-VkPipelineLayoutCreateInfo-None-10005)",
                      static_cast<unsigned long long>(
                          non_uab_uniform_dyn + non_uab_storage_dyn),
                      static_cast<unsigned long long>(total_limit));
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (all_uniform_dyn > all_uniform_limit) {
            ICD_ERROR("vkCreatePipelineLayout: %llu dynamic uniform buffer "
                      "descriptor(s) exceed the limit %llu (VUID-"
                      "VkPipelineLayoutCreateInfo-maintenance7-10007 / "
                      "pSetLayouts-03038)",
                      static_cast<unsigned long long>(all_uniform_dyn),
                      static_cast<unsigned long long>(all_uniform_limit));
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (all_storage_dyn > all_storage_limit) {
            ICD_ERROR("vkCreatePipelineLayout: %llu dynamic storage buffer "
                      "descriptor(s) exceed the limit %llu (VUID-"
                      "VkPipelineLayoutCreateInfo-maintenance7-10008 / "
                      "pSetLayouts-03040)",
                      static_cast<unsigned long long>(all_storage_dyn),
                      static_cast<unsigned long long>(all_storage_limit));
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (maintenance7_feature_enabled(dev) &&
            all_uniform_dyn + all_storage_dyn > total_limit) {
            ICD_ERROR("vkCreatePipelineLayout: %llu dynamic buffer "
                      "descriptor(s) exceed the total limit %llu (VUID-"
                      "VkPipelineLayoutCreateInfo-pSetLayouts-10006)",
                      static_cast<unsigned long long>(all_uniform_dyn +
                                                      all_storage_dyn),
                      static_cast<unsigned long long>(total_limit));
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    for (uint32_t i = 0; i < pCreateInfo->pushConstantRangeCount; ++i) {
        const VkPushConstantRange& r = pCreateInfo->pPushConstantRanges[i];
        const VkShaderStageFlags supported_stages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
            VK_SHADER_STAGE_COMPUTE_BIT;
        const bool stage_flags_ok =
            r.stageFlags != 0 &&
            (((r.stageFlags & ~supported_stages) == 0) ||
             r.stageFlags == VK_SHADER_STAGE_ALL ||
             r.stageFlags == VK_SHADER_STAGE_ALL_GRAPHICS);
        if (!stage_flags_ok) {
            ICD_ERROR("vkCreatePipelineLayout: push constant range %u has "
                      "unsupported stageFlags 0x%x", i,
                      static_cast<unsigned>(r.stageFlags));
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((r.offset % 4) != 0 || (r.size % 4) != 0 || r.size == 0 ||
            r.offset + r.size > kMaxPushConstantBytes ||
            r.offset > kMaxPushConstantBytes) {
            ICD_ERROR("vkCreatePipelineLayout: push constant range %u [%u, %u) "
                      "must be 4-byte aligned within the %u-byte limit", i,
                      r.offset, r.offset + r.size, kMaxPushConstantBytes);
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        for (uint32_t j = 0; j < i; ++j) {
            const VkPushConstantRange& p = pCreateInfo->pPushConstantRanges[j];
            if ((p.stageFlags & r.stageFlags) != 0 &&
                r.offset < p.offset + p.size &&
                p.offset < r.offset + r.size) {
                ICD_ERROR("vkCreatePipelineLayout: push constant ranges %u "
                          "and %u overlap for overlapping stages", j, i);
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        l->push_ranges.push_back(r);
        l->push_size = std::max(l->push_size, r.offset + r.size);
    }
    if (l->set_layouts.size() > 8) {
        ICD_ERROR("vkCreatePipelineLayout: more than 8 descriptor sets");
        free_obj(l);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkResult r = assign_pipeline_layout_slots(l);
    if (r != VK_SUCCESS) {
        free_obj(l);
        return r;
    }
    // Pipeline layouts own the descriptor set layout binding tables they
    // reference; the application may destroy descriptor set layout handles
    // once the pipeline layout has been created.
    for (VkDescriptorSetLayout_T* sl : l->set_layouts)
        add_descriptor_set_layout_ref(sl);
    *pPipelineLayout = reinterpret_cast<VkPipelineLayout>(l);
    return VK_SUCCESS;
}

static void dispose_pipeline_layout_storage(VkPipelineLayout_T* l) {
    if (!l) return;
    const bool was_live =
        l->h.magic == kMagic && !l->destroyed;
    for (VkDescriptorSetLayout_T* sl : l->set_layouts)
        release_descriptor_set_layout_ref(sl);
    l->set_layouts.clear();
    if (was_live)
        free_obj(l);
    else
        free_obj_force(l);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineLayout(
    VkDevice device, VkPipelineLayout pipelineLayout,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !pipelineLayout) return;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    VkPipelineLayout_T* l =
        reinterpret_cast<VkPipelineLayout_T*>(pipelineLayout);
    if (!is_obj(&l->h, ObjType::PipelineLayout) || l->device != dev) {
        ICD_ERROR("vkDestroyPipelineLayout: invalid pipeline layout or wrong "
                  "device");
        return;
    }
    if (l->pipeline_refs == 0) {
        dispose_pipeline_layout_storage(l);
        return;
    }
    // Pipelines keep raw pipeline-layout pointers for runtime descriptor and
    // protected-memory validation; clear the handle and retire storage until
    // the last referencing pipeline is destroyed.
    l->destroyed = true;
    l->h.magic = 0;
    --g_live_objects;
    dev->retired_pipeline_layouts.push_back(l);
}

namespace aurora_icd {

constexpr VkPipelineCreateFlags kPipelineDerivativeFlags =
    VK_PIPELINE_CREATE_ALLOW_DERIVATIVES_BIT |
    VK_PIPELINE_CREATE_DERIVATIVE_BIT;
constexpr VkPipelineCreateFlags kPipelineCacheControlFlags =
    VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT |
    VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT;

// Vulkan 1.2 shader feature gating shared by compute and graphics stages.
bool validate_vulkan12_shader_features(VkDevice_T* d,
                                       const aurora::CompileResult& cr,
                                       const char* api, const char* stage,
                                       const char* entry_point,
                                       VkResult* error) {
    if (cr.uses_int8_capability && !d->shader_int8) {
        ICD_ERROR("%s: %s stage '%s' declares the SPIR-V Int8 capability but "
                  "the shaderInt8 feature is not enabled", api, stage,
                  entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_int64_buffer_atomics && !d->shader_buffer_int64_atomics) {
        ICD_ERROR("%s: %s stage '%s' uses 64-bit buffer atomics but the "
                  "shaderBufferInt64Atomics feature is not enabled", api,
                  stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_int64_shared_atomics && !d->shader_shared_int64_atomics) {
        ICD_ERROR("%s: %s stage '%s' uses 64-bit shared atomics but the "
                  "shaderSharedInt64Atomics feature is not enabled", api,
                  stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_vulkan_memory_model && !d->vulkan_memory_model) {
        ICD_ERROR("%s: %s stage '%s' uses the Vulkan memory model but the "
                  "vulkanMemoryModel feature is not enabled", api, stage,
                  entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_subgroup_rotate && !d->shader_subgroup_rotate) {
        ICD_ERROR("%s: %s stage '%s' uses subgroup rotate "
                  "(GroupNonUniformRotateKHR/OpGroupNonUniformRotateKHR) but "
                  "the shaderSubgroupRotate feature is not enabled", api,
                  stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_subgroup_rotate_clustered &&
        !d->shader_subgroup_rotate_clustered) {
        ICD_ERROR("%s: %s stage '%s' uses the OpGroupNonUniformRotateKHR "
                  "ClusterSize operand but the shaderSubgroupRotateClustered "
                  "feature is not enabled", api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_subgroup_uniform_control_flow &&
        !d->shader_subgroup_uniform_control_flow) {
        ICD_ERROR("%s: %s stage '%s' declares the "
                  "SubgroupUniformControlFlowKHR execution mode but the "
                  "shaderSubgroupUniformControlFlow feature is not enabled",
                  api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_maximal_reconvergence &&
        !d->shader_maximal_reconvergence) {
        ICD_ERROR("%s: %s stage '%s' declares the "
                  "MaximallyReconvergesKHR execution mode but the "
                  "shaderMaximalReconvergence feature is not enabled",
                  api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_shader_expect_assume_extension &&
        d->enabled_extensions.count("VK_KHR_shader_expect_assume") == 0) {
        ICD_ERROR("%s: %s stage '%s' declares SPV_KHR_expect_assume but the "
                  "VK_KHR_shader_expect_assume extension is not enabled", api,
                  stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_shader_expect_assume && !d->shader_expect_assume) {
        ICD_ERROR("%s: %s stage '%s' declares the ExpectAssumeKHR capability "
                  "but the shaderExpectAssume feature is not enabled", api,
                  stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_shader_relaxed_extended_instruction_extension &&
        d->enabled_extensions.count(
            "VK_KHR_shader_relaxed_extended_instruction") == 0) {
        ICD_ERROR("%s: %s stage '%s' declares "
                  "SPV_KHR_relaxed_extended_instruction but the "
                  "VK_KHR_shader_relaxed_extended_instruction extension is "
                  "not enabled", api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_shader_relaxed_extended_instruction &&
        !d->shader_relaxed_extended_instruction) {
        ICD_ERROR("%s: %s stage '%s' uses OpExtInstWithForwardRefsKHR but "
                  "the shaderRelaxedExtendedInstruction feature is not "
                  "enabled", api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_shader_replicated_composites_extension &&
        d->enabled_extensions.count(
            "VK_EXT_shader_replicated_composites") == 0) {
        ICD_ERROR("%s: %s stage '%s' declares "
                  "SPV_EXT_replicated_composites but the "
                  "VK_EXT_shader_replicated_composites extension is not "
                  "enabled", api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_shader_replicated_composites &&
        !d->shader_replicated_composites) {
        ICD_ERROR("%s: %s stage '%s' declares the SPIR-V "
                  "ReplicatedCompositesEXT capability but the "
                  "shaderReplicatedComposites feature is not enabled", api,
                  stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_shader_float_controls2_extension &&
        d->enabled_extensions.count("VK_KHR_shader_float_controls2") == 0) {
        ICD_ERROR("%s: %s stage '%s' declares SPV_KHR_float_controls2 but the "
                  "VK_KHR_shader_float_controls2 extension is not enabled",
                  api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_shader_float_controls2 && !d->shader_float_controls2) {
        ICD_ERROR("%s: %s stage '%s' declares the FloatControls2 capability "
                  "but the shaderFloatControls2 feature is not enabled", api,
                  stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if ((cr.uses_shader_stencil_export ||
         cr.uses_shader_stencil_export_extension) &&
        d->enabled_extensions.count("VK_EXT_shader_stencil_export") == 0) {
        ICD_ERROR("%s: %s stage '%s' uses SPV_EXT_shader_stencil_export/"
                  "StencilExportEXT/FragStencilRefEXT but the "
                  "VK_EXT_shader_stencil_export extension is not enabled",
                  api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_non_semantic_info &&
        d->instance_api_version < VK_API_VERSION_1_3 &&
        d->enabled_extensions.count("VK_KHR_shader_non_semantic_info") == 0) {
        ICD_ERROR("%s: %s stage '%s' uses non-semantic extended instructions "
                  "but neither Vulkan 1.3 nor the "
                  "VK_KHR_shader_non_semantic_info extension is enabled",
                  api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_workgroup_memory_explicit_layout_extension &&
        d->enabled_extensions.count(
            "VK_KHR_workgroup_memory_explicit_layout") == 0) {
        ICD_ERROR("%s: %s stage '%s' declares "
                  "SPV_KHR_workgroup_memory_explicit_layout but the "
                  "VK_KHR_workgroup_memory_explicit_layout extension is not "
                  "enabled", api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_workgroup_memory_explicit_layout &&
        !d->workgroup_memory_explicit_layout) {
        ICD_ERROR("%s: %s stage '%s' declares the "
                  "WorkgroupMemoryExplicitLayoutKHR capability but the "
                  "workgroupMemoryExplicitLayout feature is not enabled",
                  api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_workgroup_memory_explicit_layout_scalar_block_layout &&
        !d->workgroup_memory_explicit_layout_scalar_block_layout) {
        ICD_ERROR("%s: %s stage '%s' uses scalar-aligned Workgroup Block "
                  "layout but the "
                  "workgroupMemoryExplicitLayoutScalarBlockLayout feature is "
                  "not enabled", api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if ((cr.uses_workgroup_memory_explicit_layout_8bit_access &&
         !d->workgroup_memory_explicit_layout_8bit_access) ||
        (cr.uses_workgroup_memory_explicit_layout_16bit_access &&
         !d->workgroup_memory_explicit_layout_16bit_access)) {
        ICD_ERROR("%s: %s stage '%s' declares a "
                  "WorkgroupMemoryExplicitLayout 8/16-bit access capability "
                  "that is not supported", api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_image_gather_extended && !d->shader_image_gather_extended) {
        ICD_ERROR("%s: %s stage '%s' uses the SPIR-V ImageGatherExtended "
                  "capability or gather Offset/ConstOffsets operands but the "
                  "shaderImageGatherExtended feature is not enabled at "
                  "device creation", api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_min_lod && !d->shader_resource_min_lod) {
        ICD_ERROR("%s: %s stage '%s' uses the SPIR-V MinLod image operand but "
                  "the shaderResourceMinLod feature is not enabled at device "
                  "creation", api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_image_cube_array && !d->image_cube_array) {
        ICD_ERROR("%s: %s stage '%s' uses cube-array image sampling "
                  "(ImageCubeArray/SampledCubeArray) but the imageCubeArray "
                  "feature is not enabled at device creation", api, stage,
                  entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_shader_clip_distance && !d->shader_clip_distance) {
        ICD_ERROR("%s: %s stage '%s' writes/declares ClipDistance but the "
                  "shaderClipDistance feature is not enabled at device "
                  "creation", api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if (cr.uses_shader_cull_distance && !d->shader_cull_distance) {
        ICD_ERROR("%s: %s stage '%s' writes/declares CullDistance but the "
                  "shaderCullDistance feature is not enabled at device "
                  "creation", api, stage, entry_point);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    struct FloatAtomicGate {
        bool used;
        bool enabled;
        const char* feature;
    };
    const FloatAtomicGate float_gates[] = {
        {cr.uses_float32_buffer_atomics, d->shader_buffer_float32_atomics,
         "shaderBufferFloat32Atomics (VK_EXT_shader_atomic_float)"},
        {cr.uses_float32_buffer_atomic_add,
         d->shader_buffer_float32_atomic_add,
         "shaderBufferFloat32AtomicAdd (VK_EXT_shader_atomic_float)"},
        {cr.uses_float32_buffer_atomic_minmax,
         d->shader_buffer_float32_atomic_minmax,
         "shaderBufferFloat32AtomicMinMax (VK_EXT_shader_atomic_float2)"},
        {cr.uses_float32_shared_atomics, d->shader_shared_float32_atomics,
         "shaderSharedFloat32Atomics (VK_EXT_shader_atomic_float)"},
        {cr.uses_float32_shared_atomic_add,
         d->shader_shared_float32_atomic_add,
         "shaderSharedFloat32AtomicAdd (VK_EXT_shader_atomic_float)"},
        {cr.uses_float32_shared_atomic_minmax,
         d->shader_shared_float32_atomic_minmax,
         "shaderSharedFloat32AtomicMinMax (VK_EXT_shader_atomic_float2)"},
        {cr.uses_float32_image_atomics, d->shader_image_float32_atomics,
         "shaderImageFloat32Atomics (VK_EXT_shader_atomic_float)"},
        {cr.uses_float32_image_atomic_add,
         d->shader_image_float32_atomic_add,
         "shaderImageFloat32AtomicAdd (VK_EXT_shader_atomic_float)"},
        {cr.uses_float32_image_atomic_minmax,
         d->shader_image_float32_atomic_minmax,
         "shaderImageFloat32AtomicMinMax (VK_EXT_shader_atomic_float2)"},
    };
    for (const FloatAtomicGate& gate : float_gates) {
        if (gate.used && !gate.enabled) {
            ICD_ERROR("%s: %s stage '%s' uses scalar float32 atomics that "
                      "require the %s feature to be enabled at device "
                      "creation", api, stage, entry_point, gate.feature);
            *error = VK_ERROR_FEATURE_NOT_PRESENT;
            return false;
        }
    }
    return true;
}

// Validates the common pipeline-create flags and derivative/base pair.  The
// implementation compiles every cache miss from scratch, so derivative flags
// are accepted as legal specialization hints (the base pipeline may be
// ignored for optimization) while unsupported flags fail loudly.
bool validate_pipeline_create_flags(
    VkDevice_T* d, VkPipelineCreateFlags flags, const char* api,
    VkResult* error, VkPipelineCreateFlags extra_allowed) {
    const VkPipelineCreateFlags protected_access_flags =
        VK_PIPELINE_CREATE_NO_PROTECTED_ACCESS_BIT_EXT |
        VK_PIPELINE_CREATE_PROTECTED_ACCESS_ONLY_BIT_EXT;
    const VkPipelineCreateFlags pipeline_executable_flags =
        VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
        VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    VkPipelineCreateFlags allowed =
        kPipelineDerivativeFlags | kPipelineCacheControlFlags |
        extra_allowed;
    if ((flags & pipeline_executable_flags) != 0) {
        if (d->enabled_extensions.count(
                "VK_KHR_pipeline_executable_properties") == 0 ||
            !d->pipeline_executable_info) {
            ICD_ERROR("%s: VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR/"
                      "VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_"
                      "BIT_KHR require the "
                      "VK_KHR_pipeline_executable_properties extension and "
                      "pipelineExecutableInfo feature",
                      api);
            *error = VK_ERROR_FEATURE_NOT_PRESENT;
            return false;
        }
        allowed |= pipeline_executable_flags;
    }
    if ((flags & protected_access_flags) != 0) {
        if (!d->pipeline_protected_access) {
            ICD_ERROR("%s: VK_PIPELINE_CREATE_NO_PROTECTED_ACCESS_BIT_EXT/"
                      "PROTECTED_ACCESS_ONLY_BIT_EXT require the "
                      "pipelineProtectedAccess feature from "
                      "VK_EXT_pipeline_protected_access", api);
            *error = VK_ERROR_FEATURE_NOT_PRESENT;
            return false;
        }
        if ((flags & protected_access_flags) == protected_access_flags) {
            ICD_ERROR("%s: NO_PROTECTED_ACCESS_BIT_EXT and "
                      "PROTECTED_ACCESS_ONLY_BIT_EXT are mutually exclusive",
                      api);
            *error = VK_ERROR_INITIALIZATION_FAILED;
            return false;
        }
        allowed |= protected_access_flags;
    }
    if ((flags & ~allowed) != 0) {
        ICD_ERROR("%s: pipeline create flags 0x%x are not supported", api,
                  static_cast<unsigned>(flags));
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    if ((flags & kPipelineCacheControlFlags) != 0 &&
        !d->pipeline_creation_cache_control) {
        ICD_ERROR("%s: FAIL_ON_PIPELINE_COMPILE_REQUIRED and "
                  "EARLY_RETURN_ON_FAILURE require the "
                  "pipelineCreationCacheControl feature", api);
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    return true;
}

bool validate_derivative_base(VkDevice_T* d, PipelineKind kind,
                              VkPipelineCreateFlags flags,
                              VkPipeline basePipelineHandle,
                              int32_t basePipelineIndex,
                              const VkPipeline* created, uint32_t index,
                              const char* api, VkResult* error) {
    if ((flags & VK_PIPELINE_CREATE_DERIVATIVE_BIT) == 0) {
        // Per the specification, basePipelineHandle/basePipelineIndex are
        // ignored unless VK_PIPELINE_CREATE_DERIVATIVE_BIT is set.
        return true;
    }
    const bool has_handle = basePipelineHandle != VK_NULL_HANDLE;
    const bool has_index = basePipelineIndex != -1;
    if (has_handle == has_index) {
        ICD_ERROR("%s: VK_PIPELINE_CREATE_DERIVATIVE_BIT requires exactly one "
                  "of basePipelineHandle or basePipelineIndex", api);
        *error = VK_ERROR_INITIALIZATION_FAILED;
        return false;
    }
    if (has_index) {
        if (basePipelineIndex < 0 ||
            static_cast<uint32_t>(basePipelineIndex) >= index ||
            created[basePipelineIndex] == VK_NULL_HANDLE) {
            ICD_ERROR("%s: basePipelineIndex %d does not refer to an earlier "
                      "valid pipeline in this batch", api, basePipelineIndex);
            *error = VK_ERROR_INITIALIZATION_FAILED;
            return false;
        }
    } else {
        VkPipeline_T* base =
            reinterpret_cast<VkPipeline_T*>(basePipelineHandle);
        if (!is_obj(&base->h, ObjType::Pipeline) || base->device != d ||
            base->kind != kind) {
            ICD_ERROR("%s: invalid base pipeline handle", api);
            *error = VK_ERROR_INITIALIZATION_FAILED;
            return false;
        }
    }
    return true;
}

bool collect_specialization_constants(
    const VkSpecializationInfo* si, const char* api,
    std::map<uint32_t, aurora::SpecConstantOverride>* out) {
    if (!si || si->mapEntryCount == 0) return true;
    if (!si->pMapEntries || (si->dataSize > 0 && !si->pData)) {
        ICD_ERROR("%s: malformed specialization info (null map entries/data)",
                  api);
        return false;
    }
    for (uint32_t e = 0; e < si->mapEntryCount; ++e) {
        const VkSpecializationMapEntry& me = si->pMapEntries[e];
        if (me.size != 1 && me.size != 2 && me.size != 4 && me.size != 8) {
            ICD_ERROR("%s: specialization constant %u has unsupported size %u "
                      "(scalar 1/2/4/8-byte overrides supported)",
                      api, me.constantID, static_cast<unsigned>(me.size));
            return false;
        }
        if (static_cast<uint64_t>(me.offset) + me.size > si->dataSize) {
            ICD_ERROR("%s: specialization constant %u range [%llu, +%llu) is "
                      "outside the %llu-byte data block",
                      api, me.constantID,
                      static_cast<unsigned long long>(me.offset),
                      static_cast<unsigned long long>(me.size),
                      static_cast<unsigned long long>(si->dataSize));
            return false;
        }
        if (out->count(me.constantID)) {
            ICD_ERROR("%s: duplicate specialization constant id %u", api,
                      me.constantID);
            return false;
        }
        aurora::SpecConstantOverride value;
        value.size = me.size;
        std::memcpy(&value.bits,
                    static_cast<const uint8_t*>(si->pData) + me.offset,
                    me.size);
        (*out)[me.constantID] = value;
    }
    return true;
}

VkResult validate_pipeline_cache(VkDevice_T* d, VkPipelineCache cache,
                                 const char* api) {
    if (cache == VK_NULL_HANDLE) return VK_SUCCESS;
    VkPipelineCache_T* c = reinterpret_cast<VkPipelineCache_T*>(cache);
    if (!is_obj(&c->h, ObjType::PipelineCache) || c->device != d) {
        ICD_ERROR("%s: invalid pipeline cache handle", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return VK_SUCCESS;
}

struct ResolvedPipelineRobustness {
    bool present = false;
    bool storage_guards = false;
    bool storage_access2 = false;
    bool uniform_guards = false;
    bool uniform_access2 = false;
};

// Validate and resolve VkPipelineRobustnessCreateInfoEXT into the compiler's
// per-pipeline buffer robustness policy.  Vertex-input robustness is only
// supported as DISABLED (robust vertex fetch is outside the subset), and
// image guards are always enabled so DISABLED/ROBUST_IMAGE_ACCESS_2 are
// rejected loudly rather than claimed.
VkResult resolve_pipeline_robustness(
    const VkDevice_T* d, const VkPipelineRobustnessCreateInfoEXT* info,
    const char* api, ResolvedPipelineRobustness* out) {
    *out = ResolvedPipelineRobustness{};
    if (!info) return VK_SUCCESS;
    if (!d->pipeline_robustness) {
        ICD_ERROR("%s: VkPipelineRobustnessCreateInfoEXT requires the "
                  "pipelineRobustness feature to be enabled", api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (info->sType !=
        VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT) {
        ICD_ERROR("%s: VkPipelineRobustnessCreateInfoEXT has bad sType",
                  api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    out->present = true;
    auto resolve_buffer = [&](VkPipelineRobustnessBufferBehaviorEXT v,
                              const char* field, bool* guards,
                              bool* access2) -> VkResult {
        switch (v) {
            case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT:
                *guards = d->robust_buffer_access || d->null_descriptor ||
                          d->robust_buffer_access2;
                *access2 = d->robust_buffer_access2;
                return VK_SUCCESS;
            case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT:
                *guards = false;
                *access2 = false;
                return VK_SUCCESS;
            case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT:
                *guards = true;
                *access2 = false;
                return VK_SUCCESS;
            case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT:
                *guards = true;
                *access2 = true;
                return VK_SUCCESS;
            default:
                ICD_ERROR("%s: invalid VkPipelineRobustnessCreateInfoEXT "
                          "%s value %d", api, field, static_cast<int>(v));
                return VK_ERROR_INITIALIZATION_FAILED;
        }
    };
    VkResult r = resolve_buffer(
        info->storageBuffers, "storageBuffers", &out->storage_guards,
        &out->storage_access2);
    if (r != VK_SUCCESS) return r;
    r = resolve_buffer(info->uniformBuffers, "uniformBuffers",
                       &out->uniform_guards, &out->uniform_access2);
    if (r != VK_SUCCESS) return r;
    switch (info->vertexInputs) {
        case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT:
        case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT:
            break;
        case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT:
        case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT:
            ICD_ERROR("%s: robust vertex-input access (%d) is not supported "
                      "(vertex input robustness is DISABLED-only in this "
                      "bounded ICD)", api,
                      static_cast<int>(info->vertexInputs));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        default:
            ICD_ERROR("%s: invalid VkPipelineRobustnessCreateInfoEXT "
                      "vertexInputs value %d", api,
                      static_cast<int>(info->vertexInputs));
            return VK_ERROR_INITIALIZATION_FAILED;
    }
    switch (info->images) {
        case VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DEVICE_DEFAULT_EXT:
        case VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_EXT:
            // Storage-image guards are always emitted (out-of-range loads
            // read zero, writes/atomics are discarded), matching the
            // advertised defaultRobustnessImages.
            break;
        case VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT:
            ICD_ERROR("%s: disabling image robustness is not supported "
                      "(image bounds guards are always enabled)", api);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        case VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2_EXT:
            ICD_ERROR("%s: ROBUST_IMAGE_ACCESS_2 image robustness is not "
                      "supported by this bounded ICD", api);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        default:
            ICD_ERROR("%s: invalid VkPipelineRobustnessCreateInfoEXT "
                      "images value %d", api,
                      static_cast<int>(info->images));
            return VK_ERROR_INITIALIZATION_FAILED;
    }
    return VK_SUCCESS;
}

void apply_pipeline_robustness_options(
    const VkDevice_T* d, const ResolvedPipelineRobustness& rr,
    aurora::CompileOptions* opts) {
    if (!rr.present) {
        // Preserve the pre-extension device-level behavior bit-exact.
        opts->robust_buffer_access =
            d->robust_buffer_access || d->null_descriptor ||
            d->robust_buffer_access2;
        opts->robust_buffer_access2 = d->robust_buffer_access2;
        return;
    }
    opts->pipeline_robustness_override = true;
    opts->robust_storage_buffer_access = rr.storage_guards;
    opts->robust_storage_buffer_access2 = rr.storage_access2;
    opts->robust_uniform_buffer_access = rr.uniform_guards;
    opts->robust_uniform_buffer_access2 = rr.uniform_access2;
    opts->robust_buffer_access = rr.storage_guards || rr.uniform_guards;
    opts->robust_buffer_access2 = rr.storage_access2 || rr.uniform_access2;
}

}  // namespace aurora_icd

namespace {

bool stage_pnext_has_module_identifier(
    const VkPipelineShaderStageCreateInfo& stage) {
    uint32_t chain_length = 0;
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(stage.pNext);
         b; b = b->pNext) {
        if (++chain_length > 64) return false;
        if (b->sType ==
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT)
            return true;
    }
    return false;
}

// Resolve VK_KHR_maintenance5 VkPipelineCreateFlags2CreateInfoKHR from a
// pipeline create pNext chain.  The structure replaces the 32-bit flags field
// rather than appending to it.  Duplicate/unknown extension availability is
// rejected loudly; when absent the core 32-bit flags remain authoritative.
bool resolve_pipeline_create_flags2(
    const VkDevice_T* d, const void* pnext, const char* api,
    VkPipelineCreateFlags2KHR* out_flags, bool* present, VkResult* error) {
    *out_flags = 0;
    *present = false;
    *error = VK_SUCCESS;
    const VkPipelineCreateFlags2CreateInfoKHR* f2 = nullptr;
    int chain_count = 0;
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(pnext);
         b; b = b->pNext) {
        if (++chain_count > 64) {
            ICD_ERROR("%s: malformed or cyclic pipeline create pNext chain",
                      api);
            *error = VK_ERROR_INITIALIZATION_FAILED;
            return false;
        }
        if (b->sType !=
            VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR)
            continue;
        if (!maintenance5_extension_enabled(d)) {
            ICD_ERROR("%s: VkPipelineCreateFlags2CreateInfoKHR requires the "
                      "VK_KHR_maintenance5 extension to be enabled", api);
            *error = VK_ERROR_FEATURE_NOT_PRESENT;
            return false;
        }
        if (f2) {
            ICD_ERROR("%s: duplicate "
                      "VkPipelineCreateFlags2CreateInfoKHR in pNext", api);
            *error = VK_ERROR_INITIALIZATION_FAILED;
            return false;
        }
        f2 = reinterpret_cast<
            const VkPipelineCreateFlags2CreateInfoKHR*>(b);
    }
    if (f2) {
        if (f2->flags == 0) {
            ICD_ERROR("%s: VkPipelineCreateFlags2CreateInfoKHR flags must "
                      "not be zero "
                      "(VUID-VkPipelineCreateFlags2CreateInfoKHR-flags-"
                      "requiredbitmask)",
                      api);
            *error = VK_ERROR_INITIALIZATION_FAILED;
            return false;
        }
        *out_flags = f2->flags;
        *present = true;
    }
    return true;
}

bool validate_pipeline_create_flags2(
    VkDevice_T* d, VkPipelineCreateFlags2KHR flags, const char* api,
    VkResult* error, VkPipelineCreateFlags2KHR extra_allowed) {
    if ((flags & ~static_cast<VkPipelineCreateFlags2KHR>(0xFFFFFFFFull)) !=
        0) {
        ICD_ERROR("%s: pipeline create flags2 0x%llx contain unsupported "
                  "high bits",
                  api, static_cast<unsigned long long>(flags));
        *error = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    return validate_pipeline_create_flags(
        d, static_cast<VkPipelineCreateFlags>(flags), api, error,
        static_cast<VkPipelineCreateFlags>(extra_allowed));
}

const VkShaderModuleCreateInfo* find_stage_shader_module_create_info(
    const VkPipelineShaderStageCreateInfo* stage) {
    if (!stage) return nullptr;
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(stage->pNext);
         b; b = b->pNext) {
        if (b->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO)
            return reinterpret_cast<const VkShaderModuleCreateInfo*>(b);
    }
    return nullptr;
}

// Validate a VkShaderModuleCreateInfo chained on a pipeline shader stage
// (VK_KHR_maintenance5 + maintenance5 feature).  Mirrors the bounded
// vkCreateShaderModule field/SPIR-V environment checks.
VkResult validate_stage_shader_module_create_info(
    const VkDevice_T* d, const VkShaderModuleCreateInfo* ci,
    const char* api) {
    if (!d || !maintenance5_feature_enabled(d)) {
        ICD_ERROR("%s: VkShaderModuleCreateInfo in shader stage pNext "
                  "requires the VK_KHR_maintenance5 extension and "
                  "maintenance5 feature to be enabled", api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (ci->sType != VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO ||
        ci->flags != 0 || ci->pNext != nullptr) {
        ICD_ERROR("%s: chained VkShaderModuleCreateInfo has bad sType or "
                  "unsupported flags/pNext", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (ci->codeSize == 0 || ci->codeSize % 4 != 0) {
        ICD_ERROR("%s: chained VkShaderModuleCreateInfo codeSize must be a "
                  "non-zero multiple of 4", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!ci->pCode) {
        ICD_ERROR("%s: chained VkShaderModuleCreateInfo pCode is null", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::string header_error;
    if (!aurora::validate_spirv_header(
            reinterpret_cast<const uint8_t*>(ci->pCode), ci->codeSize,
            &header_error)) {
        ICD_ERROR("%s: invalid chained SPIR-V module: %s", api,
                  header_error.c_str());
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    uint32_t max_spirv = 0x00010000u;
    if (d->instance_api_version >= VK_API_VERSION_1_3)
        max_spirv = 0x00010600u;
    else if (d->instance_api_version >= VK_API_VERSION_1_2)
        max_spirv = 0x00010500u;
    else if (d->instance_api_version >= VK_API_VERSION_1_1)
        max_spirv = d->enabled_extensions.count("VK_KHR_spirv_1_4")
                        ? 0x00010400u
                        : 0x00010300u;
    const uint32_t spirv_version = ci->pCode[1];
    if (spirv_version > max_spirv) {
        ICD_ERROR("%s: chained SPIR-V %u.%u requires a newer Vulkan API "
                  "version or extension (active maximum is %u.%u)", api,
                  (spirv_version >> 16) & 0xFFu,
                  (spirv_version >> 8) & 0xFFu, (max_spirv >> 16) & 0xFFu,
                  (max_spirv >> 8) & 0xFFu);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return VK_SUCCESS;
}

// Validate a VkPipelineShaderStageCreateInfo pNext chain for
// VK_EXT_shader_module_identifier and
// VK_EXT_subgroup_size_control/Vulkan 1.3 required subgroup sizes.  The
// bounded ICD has no serialized pipeline-cache blobs and cannot compile
// without SPIR-V, so a specified identifier only validates the stage contract
// and lets the caller report VK_PIPELINE_COMPILE_REQUIRED (the spec allows
// implementations to fail compilation with that result for identifier-only
// stages when VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT is
// set).  *required_subgroup_size is 0 when no required-size structure is
// present, otherwise the validated requested size.
VkResult validate_stage_module_identifier_pnext(
    const VkDevice_T* d, const VkPipelineShaderStageCreateInfo& stage,
    VkPipelineCreateFlags pipeline_flags, bool is_graphics,
    bool check_stage_fields, const char* api,
    bool* identifier_struct_present, bool* identifier_specified,
    uint32_t* required_subgroup_size,
    const VkShaderModuleCreateInfo** out_smci = nullptr) {
    *identifier_struct_present = false;
    *identifier_specified = false;
    if (required_subgroup_size) *required_subgroup_size = 0;
    if (out_smci) *out_smci = nullptr;
    if (check_stage_fields) {
        if (stage.sType !=
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO) {
            ICD_ERROR("%s: invalid shader stage sType", api);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (is_graphics) {
            if (stage.stage != VK_SHADER_STAGE_VERTEX_BIT &&
                stage.stage != VK_SHADER_STAGE_FRAGMENT_BIT) {
                ICD_ERROR("%s: stage 0x%x is not part of the Aurora graphics "
                          "subset", api,
                          static_cast<unsigned>(stage.stage));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        } else if (stage.stage != VK_SHADER_STAGE_COMPUTE_BIT) {
            ICD_ERROR("%s: stage is not a compute shader", api);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    const VkPipelineShaderStageModuleIdentifierCreateInfoEXT* id = nullptr;
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo* req = nullptr;
    const VkShaderModuleCreateInfo* smci = nullptr;
    uint32_t chain_length = 0;
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(stage.pNext);
         b; b = b->pNext) {
        if (++chain_length > 64) {
            ICD_ERROR("%s: shader stage pNext chain is cyclic or too long",
                      api);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (b->sType ==
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT) {
            if (id) {
                ICD_ERROR("%s: duplicate "
                          "VkPipelineShaderStageModuleIdentifierCreateInfoEXT "
                          "in shader stage pNext", api);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            id = reinterpret_cast<
                const VkPipelineShaderStageModuleIdentifierCreateInfoEXT*>(b);
        } else if (b->sType ==
                   VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) {
            if (req) {
                ICD_ERROR("%s: duplicate "
                          "VkPipelineShaderStageRequiredSubgroupSizeCreateInfo "
                          "in shader stage pNext", api);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            req = reinterpret_cast<
                const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(b);
        } else if (b->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            if (smci) {
                ICD_ERROR("%s: duplicate VkShaderModuleCreateInfo in shader "
                          "stage pNext", api);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            smci = reinterpret_cast<const VkShaderModuleCreateInfo*>(b);
        } else {
            ICD_ERROR("%s: unsupported shader stage pNext structure sType %u",
                      api, static_cast<unsigned>(b->sType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (req) {
        // VUID-VkPipelineShaderStageCreateInfo-pNext-02755: required size
        // requires subgroupSizeControl and a stage advertised in
        // requiredSubgroupSizeStages (compute only in this slice).
        if ((stage.stage & kRequiredSubgroupSizeStages) == 0) {
            ICD_ERROR("%s: VkPipelineShaderStageRequiredSubgroupSizeCreateInfo "
                      "is not supported for stage 0x%x "
                      "(requiredSubgroupSizeStages is compute only)",
                      api, static_cast<unsigned>(stage.stage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!d->subgroup_size_control) {
            ICD_ERROR("%s: VkPipelineShaderStageRequiredSubgroupSizeCreateInfo "
                      "requires the subgroupSizeControl feature to be enabled",
                      api);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((stage.flags &
             VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT) != 0) {
            // VUID-VkPipelineShaderStageCreateInfo-pNext-02754
            ICD_ERROR("%s: a required subgroup size must not be combined with "
                      "VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_"
                      "SIZE_BIT", api);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint32_t size = req->requiredSubgroupSize;
        const bool power_of_two = size != 0 && (size & (size - 1)) == 0;
        if (!power_of_two || size < kMinSubgroupSize ||
            size > kMaxSubgroupSize) {
            // VUID-VkPipelineShaderStageRequiredSubgroupSizeCreateInfo-
            // requiredSubgroupSize-02760/02761/02762
            ICD_ERROR("%s: requiredSubgroupSize %u must be a power of two in "
                      "[%u, %u]", api, size, kMinSubgroupSize,
                      kMaxSubgroupSize);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (required_subgroup_size) *required_subgroup_size = size;
    }
    if (smci) {
        const VkResult smci_result =
            validate_stage_shader_module_create_info(d, smci, api);
        if (smci_result != VK_SUCCESS) return smci_result;
    }
    if (!id) {
        if (out_smci && smci) *out_smci = smci;
        return VK_SUCCESS;
    }
    *identifier_struct_present = true;
    if (d->enabled_extensions.count("VK_EXT_shader_module_identifier") == 0) {
        ICD_ERROR("%s: VkPipelineShaderStageModuleIdentifierCreateInfoEXT "
                  "requires VK_EXT_shader_module_identifier to be enabled",
                  api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (id->identifierSize > VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT) {
        ICD_ERROR("%s: identifierSize %u exceeds "
                  "VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT (%u)", api,
                  id->identifierSize,
                  VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (id->identifierSize == 0) {
        // VUID-VkPipelineShaderStageModuleIdentifierCreateInfoEXT-pNext-06850
        // only requires the feature when identifierSize is non-zero.  A
        // zero-size struct leaves the stage on the normal shader-module path.
        if (out_smci && smci) *out_smci = smci;
        return VK_SUCCESS;
    }
    if (!d->shader_module_identifier) {
        ICD_ERROR("%s: shader module identifier requires the "
                  "shaderModuleIdentifier feature to be enabled", api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!id->pIdentifier) {
        ICD_ERROR("%s: identifierSize is %u but pIdentifier is null", api,
                  id->identifierSize);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (smci) {
        ICD_ERROR("%s: a shader module identifier must not be combined with "
                  "VkShaderModuleCreateInfo in the stage pNext chain", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (stage.module != VK_NULL_HANDLE) {
        ICD_ERROR("%s: shader stage module must be VK_NULL_HANDLE when a "
                  "shader module identifier is specified", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if ((pipeline_flags &
         VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) == 0) {
        ICD_ERROR("%s: a shader module identifier requires "
                  "VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT",
                  api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!stage.pName || stage.pName[0] == '\0') {
        ICD_ERROR("%s: shader module identifier stage requires a non-empty "
                  "entry point name", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *identifier_specified = true;
    return VK_SUCCESS;
}

// Validate VkPipelineShaderStageCreateInfo::flags for subgroup size control.
VkResult validate_stage_subgroup_flags(
    const VkDevice_T* d, const VkPipelineShaderStageCreateInfo& stage,
    const char* api) {
    const VkPipelineShaderStageCreateFlags mask =
        VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT |
        VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    if ((stage.flags & ~mask) != 0) {
        ICD_ERROR("%s: shader stage flags 0x%x are not supported", api,
                  static_cast<unsigned>(stage.flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if ((stage.flags &
         VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT) != 0 &&
        !d->subgroup_size_control) {
        // VUID-VkPipelineShaderStageCreateInfo-flags-02784
        ICD_ERROR("%s: ALLOW_VARYING_SUBGROUP_SIZE requires the "
                  "subgroupSizeControl feature", api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if ((stage.flags &
         VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) != 0) {
        if (!d->compute_full_subgroups) {
            // VUID-VkPipelineShaderStageCreateInfo-flags-02785
            ICD_ERROR("%s: REQUIRE_FULL_SUBGROUPS requires the "
                      "computeFullSubgroups feature", api);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (stage.stage != VK_SHADER_STAGE_COMPUTE_BIT) {
            // VUID-VkPipelineShaderStageCreateInfo-flags-08988
            ICD_ERROR("%s: REQUIRE_FULL_SUBGROUPS is only supported for "
                      "compute stages (got 0x%x)", api,
                      static_cast<unsigned>(stage.stage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    return VK_SUCCESS;
}

// Validate compute shader local workgroup constraints for required subgroup
// sizes and full-subgroup launches (VUIDs 02756/02757/02758/02759).
VkResult validate_compute_subgroup_local_size(
    const VkPipelineShaderStageCreateInfo& stage,
    const aurora::CompileResult& cr, uint32_t required_subgroup_size,
    const char* api, const char* entry_point) {
    const uint64_t local_invocations =
        static_cast<uint64_t>(cr.local_size[0]) * cr.local_size[1] *
        cr.local_size[2];
    if (required_subgroup_size != 0 &&
        local_invocations >
            static_cast<uint64_t>(required_subgroup_size) *
                kMaxComputeWorkgroupSubgroups) {
        ICD_ERROR("%s: pipeline '%s' local workgroup size %llu exceeds "
                  "requiredSubgroupSize %u * maxComputeWorkgroupSubgroups %u",
                  api, entry_point ? entry_point : "",
                  static_cast<unsigned long long>(local_invocations),
                  required_subgroup_size, kMaxComputeWorkgroupSubgroups);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if ((stage.flags &
         VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) != 0) {
        uint32_t required_multiple = kSubgroupSize;
        if (required_subgroup_size != 0) {
            required_multiple = required_subgroup_size;
        } else if ((stage.flags &
                    VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT) !=
                   0) {
            required_multiple = kMaxSubgroupSize;
        }
        if (cr.local_size[0] % required_multiple != 0) {
            ICD_ERROR("%s: pipeline '%s' local workgroup X size %u is not a "
                      "multiple of required/full subgroup size %u",
                      api, entry_point ? entry_point : "", cr.local_size[0],
                      required_multiple);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    return VK_SUCCESS;
}

}  // namespace

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateComputePipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkComputePipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator, VkPipeline* pPipelines) {
    aurora::trace::Span trace_span(
        "vkCreateComputePipelines",
        aurora::trace::Args().num("createInfoCount", createInfoCount));
    if (!valid_device(device) ||
        (createInfoCount > 0 && (!pCreateInfos || !pPipelines)))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    {
        VkResult cache_result =
            validate_pipeline_cache(d, pipelineCache, "vkCreateComputePipelines");
        if (cache_result != VK_SUCCESS) return cache_result;
    }
    for (uint32_t i = 0; i < createInfoCount; ++i)
        pPipelines[i] = VK_NULL_HANDLE;
    VkResult overall = VK_SUCCESS;
    for (uint32_t i = 0; i < createInfoCount; ++i) {
        const auto pipeline_start = std::chrono::steady_clock::now();
        const VkComputePipelineCreateInfo& ci = pCreateInfos[i];
        const VkPipelineShaderStageCreateInfo& stage = ci.stage;
        if (ci.sType != VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO) {
            ICD_ERROR("vkCreateComputePipelines: bad createInfo sType");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        VkPipelineCreateFlags2KHR flags2 = 0;
        bool flags2_present = false;
        VkResult flag_resolution_error = VK_SUCCESS;
        if (!resolve_pipeline_create_flags2(
                d, ci.pNext, "vkCreateComputePipelines", &flags2,
                &flags2_present, &flag_resolution_error)) {
            overall = flag_resolution_error;
            continue;
        }
        VkResult flag_error = VK_SUCCESS;
        const bool flags_ok =
            flags2_present
                ? validate_pipeline_create_flags2(
                      d, flags2, "vkCreateComputePipelines", &flag_error,
                      VK_PIPELINE_CREATE_2_DISPATCH_BASE_BIT_KHR)
                : validate_pipeline_create_flags(
                      d, ci.flags, "vkCreateComputePipelines", &flag_error,
                      VK_PIPELINE_CREATE_DISPATCH_BASE_BIT);
        if (!flags_ok) {
            overall = flag_error;
            continue;
        }
        const VkPipelineCreateFlags eff_flags =
            flags2_present ? static_cast<VkPipelineCreateFlags>(flags2)
                           : ci.flags;
        if ((eff_flags & VK_PIPELINE_CREATE_DISPATCH_BASE_BIT) != 0 &&
            !device_has_device_group(d)) {
            ICD_ERROR("vkCreateComputePipelines: "
                      "VK_PIPELINE_CREATE_DISPATCH_BASE_BIT requires "
                      "Vulkan 1.1 or VK_KHR_device_group");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (!validate_derivative_base(
                d, PipelineKind::Compute, eff_flags, ci.basePipelineHandle,
                ci.basePipelineIndex, pPipelines, i, "vkCreateComputePipelines",
                &flag_error)) {
            overall = flag_error;
            continue;
        }
        uint32_t required_subgroup_size = 0;
        const VkShaderModuleCreateInfo* stage_smci = nullptr;
        if (stage.pNext) {
            bool identifier_present = false;
            bool identifier_specified = false;
            VkResult id_result = validate_stage_module_identifier_pnext(
                d, stage, eff_flags, false, true,
                "vkCreateComputePipelines", &identifier_present,
                &identifier_specified, &required_subgroup_size, &stage_smci);
            if (id_result != VK_SUCCESS) {
                overall = id_result;
                continue;
            }
        }
        if ((eff_flags &
             VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0) {
            // The bounded pipeline cache stores no serialized pipeline blobs,
            // so every pipeline create requires compilation and must report
            // VK_PIPELINE_COMPILE_REQUIRED without creating an object.
            if (overall == VK_SUCCESS)
                overall = VK_PIPELINE_COMPILE_REQUIRED;
            if ((eff_flags &
                 VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT) != 0)
                break;
            continue;
        }
        const VkPipelineCreationFeedbackCreateInfo* feedback = nullptr;
        const VkPipelineRobustnessCreateInfoEXT* robustness_info = nullptr;
        bool robustness_seen = false;
        bool compute_pnext_ok = true;
        uint64_t compute_stage_duration_ns = 0;
        for (const VkBaseInStructure* b =
                 reinterpret_cast<const VkBaseInStructure*>(ci.pNext);
             b; b = b->pNext) {
            if (b->sType ==
                VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) {
                if (feedback) {
                    ICD_ERROR("vkCreateComputePipelines: duplicate pipeline "
                              "creation feedback pNext");
                    overall = VK_ERROR_INITIALIZATION_FAILED;
                    feedback = nullptr;
                    compute_pnext_ok = false;
                    break;
                }
                if (!pipeline_creation_feedback_usable(d)) {
                    ICD_ERROR("vkCreateComputePipelines: "
                              "VkPipelineCreationFeedbackCreateInfo requires "
                              "Vulkan 1.3 or the enabled "
                              "VK_EXT_pipeline_creation_feedback extension");
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    feedback = nullptr;
                    compute_pnext_ok = false;
                    break;
                }
                feedback = reinterpret_cast<
                    const VkPipelineCreationFeedbackCreateInfo*>(b);
            } else if (b->sType ==
                       VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT) {
                if (robustness_seen) {
                    ICD_ERROR("vkCreateComputePipelines: duplicate "
                              "VkPipelineRobustnessCreateInfoEXT pNext");
                    overall = VK_ERROR_INITIALIZATION_FAILED;
                    robustness_info = nullptr;
                    compute_pnext_ok = false;
                    break;
                }
                robustness_seen = true;
                robustness_info = reinterpret_cast<
                    const VkPipelineRobustnessCreateInfoEXT*>(b);
            } else if (b->sType ==
                       VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR) {
                // Resolved and duplicate-checked by
                // resolve_pipeline_create_flags2 above.
            } else {
                ICD_ERROR("vkCreateComputePipelines: unsupported pipeline "
                          "create pNext structure sType %u",
                          static_cast<unsigned>(b->sType));
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                feedback = nullptr;
                compute_pnext_ok = false;
                break;
            }
        }
        if (!compute_pnext_ok) continue;
        if (!validate_pipeline_creation_feedback(feedback, 1)) {
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        ResolvedPipelineRobustness robustness;
        {
            VkResult rr = resolve_pipeline_robustness(
                d, robustness_seen ? robustness_info : nullptr,
                "vkCreateComputePipelines", &robustness);
            if (rr != VK_SUCCESS) {
                overall = rr;
                continue;
            }
        }
        if (stage.sType !=
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO) {
            ICD_ERROR("vkCreateComputePipelines: invalid shader stage sType");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (stage.pNext) {
            bool identifier_present = false;
            bool identifier_specified = false;
            VkResult id_result = validate_stage_module_identifier_pnext(
                d, stage, eff_flags, false, false,
                "vkCreateComputePipelines", &identifier_present,
                &identifier_specified, &required_subgroup_size, &stage_smci);
            if (id_result != VK_SUCCESS) {
                overall = id_result;
                continue;
            }
        }
        if (stage.stage != VK_SHADER_STAGE_COMPUTE_BIT) {
            ICD_ERROR("vkCreateComputePipelines: stage is not a compute shader");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        {
            VkResult flag_result = validate_stage_subgroup_flags(
                d, stage, "vkCreateComputePipelines");
            if (flag_result != VK_SUCCESS) {
                overall = flag_result;
                continue;
            }
        }
        VkShaderModule_T* module =
            reinterpret_cast<VkShaderModule_T*>(stage.module);
        VkPipelineLayout_T* layout =
            reinterpret_cast<VkPipelineLayout_T*>(ci.layout);
        const bool module_valid =
            stage.module != VK_NULL_HANDLE && module &&
            is_obj(&module->h, ObjType::ShaderModule);
        const bool chained_module_ok =
            stage.module == VK_NULL_HANDLE && stage_smci != nullptr;
        if ((!module_valid && !chained_module_ok) ||
            !is_obj(&layout->h, ObjType::PipelineLayout)) {
            ICD_ERROR("vkCreateComputePipelines: invalid shader module or "
                      "pipeline layout");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (!stage.pName || stage.pName[0] == '\0') {
            ICD_ERROR("vkCreateComputePipelines: missing entry point name");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        aurora::CompileOptions opts;
        if (!collect_specialization_constants(
                stage.pSpecializationInfo, "vkCreateComputePipelines",
                &opts.spec_constant_overrides)) {
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        opts.binding_offsets = layout->slot_offsets;
        collect_binding_counts(layout, &opts);
        const uint32_t layout_reserved_tex_slots =
            pipeline_layout_reserved_tex_slots(layout);
        opts.reserved_tex_slots = layout_reserved_tex_slots;
        apply_pipeline_robustness_options(d, robustness, &opts);
        opts.scalar_block_layout = d->scalar_block_layout;
        opts.uniform_buffer_standard_layout =
            d->uniform_buffer_standard_layout;
        opts.relaxed_block_layout = d->relaxed_block_layout_available;
        opts.shader_demote_to_helper_invocation =
            d->shader_demote_to_helper_invocation;
        opts.shader_terminate_invocation = d->shader_terminate_invocation;
        opts.shader_zero_initialize_workgroup_memory =
            d->shader_zero_initialize_workgroup_memory;
        opts.workgroup_memory_explicit_layout =
            d->workgroup_memory_explicit_layout;
        // Compile scalar-aligned Workgroup Blocks so metadata can report the
        // feature requirement precisely (VK_ERROR_FEATURE_NOT_PRESENT when
        // the enabled device feature is absent).
        opts.workgroup_memory_explicit_layout_scalar_block_layout = true;
        opts.entry_point_name = stage.pName;
        opts.execution_model = 5;  // SPIR-V GLCompute
        // Keep the simulator's narrow-address compile mode; compile
        // storage-buffer addressing with 32-bit adds when that backend is
        // active.
        opts.narrow_addresses = d->backend->requires_narrow_addresses();
        opts.dispatch_base =
            (eff_flags & VK_PIPELINE_CREATE_DISPATCH_BASE_BIT) != 0;
        const uint32_t* shader_code =
            module_valid ? module->code.data() : stage_smci->pCode;
        const size_t shader_code_bytes =
            module_valid ? module->code.size() * 4u : stage_smci->codeSize;
        const auto compile_start = std::chrono::steady_clock::now();
        aurora::CompileResult cr = compile_shader(
            reinterpret_cast<const uint8_t*>(shader_code),
            shader_code_bytes, opts);
        const auto compile_end = std::chrono::steady_clock::now();
        compute_stage_duration_ns =
            steady_elapsed_ns(compile_start, compile_end);
        if (!cr.ok) {
            ICD_ERROR("compute pipeline for '%s' rejected: %s",
                      stage.pName, cr.error.c_str());
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        {
            VkResult feature_error = VK_SUCCESS;
            if (!validate_vulkan12_shader_features(
                    d, cr, "vkCreateComputePipelines", "compute",
                    stage.pName ? stage.pName : "", &feature_error)) {
                overall = feature_error;
                continue;
            }
        }
        {
            std::string storage16_error;
            if (!aurora_icd::validate_storage16_pipeline_features(
                    storage16_enabled_features(d), cr, "compute",
                    &storage16_error)) {
                ICD_ERROR("compute pipeline for '%s' rejected: %s",
                          stage.pName, storage16_error.c_str());
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        if (cr.uses_bda && !d->buffer_device_address) {
            ICD_ERROR("compute pipeline for '%s' rejected: "
                      "PhysicalStorageBuffer requires the bufferDeviceAddress "
                      "feature to be enabled at device creation",
                      stage.pName);
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (cr.uses_variable_pointers && !d->variable_pointers) {
            ICD_ERROR("compute pipeline for '%s' rejected: "
                      "VariablePointers (Workgroup pointer values) requires "
                      "the variablePointers feature to be enabled at device "
                      "creation",
                      stage.pName);
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (cr.uses_variable_pointers_storage_buffer &&
            !d->variable_pointers_storage_buffer) {
            ICD_ERROR("compute pipeline for '%s' rejected: "
                      "VariablePointersStorageBuffer (StorageBuffer pointer "
                      "values) requires the variablePointersStorageBuffer "
                      "feature to be enabled at device creation",
                      stage.pName);
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (cr.requires_shader_draw_parameters &&
            !d->shader_draw_parameters) {
            ICD_ERROR("compute pipeline for '%s' rejected: shader declares "
                      "the SPIR-V DrawParameters capability or "
                      "SPV_KHR_shader_draw_parameters extension but the "
                      "shaderDrawParameters feature is not enabled",
                      stage.pName);
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (cr.graphics.push_constant_access_end >
            cr.graphics.push_constant_access_offset) {
            const uint32_t begin = cr.graphics.push_constant_access_offset;
            const uint32_t end = cr.graphics.push_constant_access_end;
            if (!push_constant_stage_range_covered(
                    layout, VK_SHADER_STAGE_COMPUTE_BIT, begin, end)) {
                ICD_ERROR("vkCreateComputePipelines: shader reads push "
                          "constants in [%u, %u) but no declared compute "
                          "range covers those bytes", begin, end);
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        const uint64_t local_invocations =
            static_cast<uint64_t>(cr.local_size[0]) * cr.local_size[1] *
            cr.local_size[2];
        if (cr.local_size[0] == 0 || cr.local_size[0] > aurora::kAisaMaxWorkgroupSizeAxis ||
            cr.local_size[1] == 0 || cr.local_size[1] > aurora::kAisaMaxWorkgroupSizeAxis ||
            cr.local_size[2] == 0 || cr.local_size[2] > aurora::kAisaMaxWorkgroupSizeAxis ||
            local_invocations == 0 ||
            local_invocations > aurora::kAisaMaxWorkgroupInvocations) {
            ICD_ERROR("compute pipeline for '%s' rejected: local size "
                      "%ux%ux%u exceeds maxComputeWorkGroupSize 128 per axis "
                      "/ maxComputeWorkGroupInvocations 128",
                      stage.pName, cr.local_size[0], cr.local_size[1],
                      cr.local_size[2]);
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        {
            VkResult sub_result = validate_compute_subgroup_local_size(
                stage, cr, required_subgroup_size,
                "vkCreateComputePipelines", stage.pName);
            if (sub_result != VK_SUCCESS) {
                overall = sub_result;
                continue;
            }
        }
        std::string binding_error;
        if (!validate_used_binding_kinds(layout, cr.bindings,
                                         &binding_error) ||
            !validate_sampled_image_pairs(
                layout, cr.bindings, cr.sampled_image_pairs,
                layout_reserved_tex_slots, &binding_error)) {
            ICD_ERROR("compute pipeline for '%s' rejected: %s",
                      stage.pName, binding_error.c_str());
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        for (const auto& w : cr.warnings)
            ICD_WARN("pipeline '%s': %s", stage.pName, w.c_str());
        VkPipeline_T* p = new_obj_alloc<VkPipeline_T>(pAllocator);
        if (!p) {
            overall = VK_ERROR_OUT_OF_HOST_MEMORY;
            continue;
        }
        p->h.type = ObjType::Pipeline;
        p->device = d;
        p->layout = layout;
        p->kernel.name = stage.pName;
        p->kernel.code = cr.code;
        p->kernel.entry_pc = cr.entry_pc[0];
        p->kernel.smem_bytes = cr.smem_bytes;
        p->kernel.num_gprs = cr.num_gprs;
        p->kernel.lanes = cr.num_lanes;
        p->kernel.max_instructions = 100'000'000;
        p->used_bindings = cr.bindings;
        p->sampled_image_pairs = cr.sampled_image_pairs;
        p->local_size[0] = cr.local_size[0];
        p->local_size[1] = cr.local_size[1];
        p->local_size[2] = cr.local_size[2];
        p->required_subgroup_size = required_subgroup_size;
        p->allow_varying_subgroup_size =
            (stage.flags &
             VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT) !=
            0;
        p->require_full_subgroups =
            (stage.flags &
             VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) != 0;
        p->dispatch_base =
            (eff_flags & VK_PIPELINE_CREATE_DISPATCH_BASE_BIT) != 0;
        p->no_protected_access =
            (eff_flags & VK_PIPELINE_CREATE_NO_PROTECTED_ACCESS_BIT_EXT) != 0;
        p->protected_access_only =
            (eff_flags & VK_PIPELINE_CREATE_PROTECTED_ACCESS_ONLY_BIT_EXT) != 0;
        p->capture_statistics =
            (eff_flags & VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR) != 0;
        p->capture_internal_representations =
            (eff_flags &
             VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) != 0;
        const uint64_t pipeline_duration_ns = steady_elapsed_ns(
            pipeline_start, std::chrono::steady_clock::now());
        apply_pipeline_creation_feedback(feedback, 1, pipeline_duration_ns,
                                         &compute_stage_duration_ns);
        if (layout) ++layout->pipeline_refs;
        pPipelines[i] = reinterpret_cast<VkPipeline>(p);
        if (i == 0)
            trace_span.arg(aurora::trace::Args()
                               .u64("pipeline", reinterpret_cast<uintptr_t>(p))
                               .str("kernel", p->kernel.name.c_str()));
    }
    return overall;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateGraphicsPipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator, VkPipeline* pPipelines) {
    if (!valid_device(device) ||
        (createInfoCount > 0 && (!pCreateInfos || !pPipelines)))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->backend->supports_graphics()) {
        ICD_ERROR("vkCreateGraphicsPipelines: the %s backend has no "
                  "rasterizer; the RTL simulator only supports compute",
                  d->backend->name());
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    {
        VkResult cache_result = validate_pipeline_cache(
            d, pipelineCache, "vkCreateGraphicsPipelines");
        if (cache_result != VK_SUCCESS) return cache_result;
    }
    for (uint32_t i = 0; i < createInfoCount; ++i)
        pPipelines[i] = VK_NULL_HANDLE;
    VkResult overall = VK_SUCCESS;
    for (uint32_t i = 0; i < createInfoCount; ++i) {
        const auto pipeline_start = std::chrono::steady_clock::now();
        const VkGraphicsPipelineCreateInfo& ci = pCreateInfos[i];
        if (ci.sType != VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO) {
            ICD_ERROR("vkCreateGraphicsPipelines: bad sType");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        VkPipelineCreateFlags2KHR flags2 = 0;
        bool flags2_present = false;
        VkResult flag_resolution_error = VK_SUCCESS;
        if (!resolve_pipeline_create_flags2(
                d, ci.pNext, "vkCreateGraphicsPipelines", &flags2,
                &flags2_present, &flag_resolution_error)) {
            overall = flag_resolution_error;
            continue;
        }
        VkResult flag_error = VK_SUCCESS;
        const bool flags_ok =
            flags2_present
                ? validate_pipeline_create_flags2(
                      d, flags2, "vkCreateGraphicsPipelines", &flag_error, 0)
                : validate_pipeline_create_flags(
                      d, ci.flags, "vkCreateGraphicsPipelines", &flag_error);
        if (!flags_ok) {
            overall = flag_error;
            continue;
        }
        const VkPipelineCreateFlags eff_flags =
            flags2_present ? static_cast<VkPipelineCreateFlags>(flags2)
                           : ci.flags;
        if (!validate_derivative_base(
                d, PipelineKind::Graphics, eff_flags, ci.basePipelineHandle,
                ci.basePipelineIndex, pPipelines, i, "vkCreateGraphicsPipelines",
                &flag_error)) {
            overall = flag_error;
            continue;
        }
        if (ci.pStages && ci.stageCount >= 1 && ci.stageCount <= 2) {
            bool identifier_error = false;
            for (uint32_t s = 0; s < ci.stageCount; ++s) {
                const VkPipelineShaderStageCreateInfo& st = ci.pStages[s];
                if (!stage_pnext_has_module_identifier(st)) continue;
                bool identifier_present = false;
                bool identifier_specified = false;
                uint32_t required_subgroup_size = 0;
                VkResult id_result = validate_stage_module_identifier_pnext(
                    d, st, eff_flags, true, true,
                    "vkCreateGraphicsPipelines", &identifier_present,
                    &identifier_specified, &required_subgroup_size);
                if (id_result != VK_SUCCESS) {
                    overall = id_result;
                    identifier_error = true;
                    break;
                }
            }
            if (identifier_error) continue;
        }
        if ((eff_flags &
             VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0) {
            if (overall == VK_SUCCESS)
                overall = VK_PIPELINE_COMPILE_REQUIRED;
            if ((eff_flags &
                 VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT) != 0)
                break;
            continue;
        }
        if (ci.stageCount < 1 || ci.stageCount > 2 || !ci.pStages) {
            ICD_ERROR("vkCreateGraphicsPipelines: one vertex stage (and a "
                      "fragment stage unless rasterization is discarded) are "
                      "required (got %u stages)",
                      ci.stageCount);
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        std::vector<uint64_t> stage_durations_ns(ci.stageCount, 0);
        VkRenderPass_T* rp = reinterpret_cast<VkRenderPass_T*>(ci.renderPass);
        VkPipelineLayout_T* layout =
            reinterpret_cast<VkPipelineLayout_T*>(ci.layout);
        const bool dynamic_pipeline = ci.renderPass == VK_NULL_HANDLE;
        uint32_t pipeline_subpass = 0;
        uint32_t subpass_declared_colors = 0;
        uint32_t subpass_active_colors = 0;
        if (dynamic_pipeline) {
            // VkGraphicsPipelineCreateInfo::subpass is ignored when
            // renderPass is VK_NULL_HANDLE (dynamic rendering has no
            // subpasses).
            pipeline_subpass = 0;
        } else {
            if (!rp || !is_obj(&rp->h, ObjType::RenderPass)) {
                ICD_ERROR("vkCreateGraphicsPipelines: null or invalid render "
                          "pass");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            if (ci.subpass >= rp->subpasses.size()) {
                ICD_ERROR("vkCreateGraphicsPipelines: subpass %u is outside "
                          "the render pass (%zu subpass(es))", ci.subpass,
                          rp->subpasses.size());
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            pipeline_subpass = ci.subpass;
            const VkRenderSubpassDesc& psub = rp->subpasses[ci.subpass];
            subpass_declared_colors = psub.declared_color_count;
            for (const VkAttachmentReference& cr : psub.colors)
                if (cr.attachment != VK_ATTACHMENT_UNUSED)
                    ++subpass_active_colors;
        }
        std::vector<VkFormat> pipeline_color_formats;
        VkFormat pipeline_depth_format = VK_FORMAT_UNDEFINED;
        VkFormat pipeline_stencil_format = VK_FORMAT_UNDEFINED;
        bool pipeline_has_depth = false;
        const VkPipelineCreationFeedbackCreateInfo* feedback = nullptr;
        const VkPipelineRobustnessCreateInfoEXT* robustness_info = nullptr;
        bool robustness_seen = false;
        uint32_t pipeline_view_mask = 0;
        // VK_EXT_discard_rectangles pipeline state captured from the
        // VkGraphicsPipelineCreateInfo pNext chain.  pDiscardRectangles is
        // only dereferenced when VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT is
        // not declared (VUID 04058).
        bool pipeline_discard_seen = false;
        VkDiscardRectangleModeEXT pipeline_discard_mode =
            VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
        uint32_t pipeline_discard_count = 0;
        const VkRect2D* pipeline_discard_ptr = nullptr;
        std::vector<VkRect2D> pipeline_static_discard_rectangles;
        if (!dynamic_pipeline && rp && ci.subpass < rp->subpasses.size())
            pipeline_view_mask = rp->subpasses[ci.subpass].view_mask;
        if (dynamic_pipeline) {
            const VkPipelineRenderingCreateInfo* ri = nullptr;
            bool pnext_ok = true;
            for (const VkBaseInStructure* b =
                     reinterpret_cast<const VkBaseInStructure*>(ci.pNext);
                 b; b = b->pNext) {
                if (b->sType ==
                    VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
                    if (ri) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "VkPipelineRenderingCreateInfo in pNext");
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        pnext_ok = false;
                        break;
                    }
                    ri = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(
                        b);
                } else if (b->sType ==
                           VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) {
                    if (feedback) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "pipeline creation feedback in pNext");
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        pnext_ok = false;
                        break;
                    }
                    if (!pipeline_creation_feedback_usable(d)) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineCreationFeedbackCreateInfo "
                                  "requires Vulkan 1.3 or the enabled "
                                  "VK_EXT_pipeline_creation_feedback "
                                  "extension");
                        overall = VK_ERROR_FEATURE_NOT_PRESENT;
                        pnext_ok = false;
                        break;
                    }
                    feedback = reinterpret_cast<
                        const VkPipelineCreationFeedbackCreateInfo*>(b);
                } else if (b->sType ==
                           VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT) {
                    if (robustness_seen) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "VkPipelineRobustnessCreateInfoEXT pNext");
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        robustness_info = nullptr;
                        pnext_ok = false;
                        break;
                    }
                    robustness_seen = true;
                    robustness_info = reinterpret_cast<
                        const VkPipelineRobustnessCreateInfoEXT*>(b);
                } else if (b->sType ==
                           VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR) {
                    // Resolved and duplicate-checked by
                    // resolve_pipeline_create_flags2 above.
                } else if (b->sType ==
                           VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT) {
                    const auto* dr = reinterpret_cast<
                        const VkPipelineDiscardRectangleStateCreateInfoEXT*>(
                        b);
                    if (pipeline_discard_seen) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "VkPipelineDiscardRectangleStateCreateInfo"
                                  "EXT in pNext");
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        pnext_ok = false;
                        break;
                    }
                    if (!d || !d->enabled_extensions.count(
                                  "VK_EXT_discard_rectangles")) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineDiscardRectangleStateCreateInfo"
                                  "EXT requires the VK_EXT_discard_rectangles "
                                  "extension to be enabled");
                        overall = VK_ERROR_FEATURE_NOT_PRESENT;
                        pnext_ok = false;
                        break;
                    }
                    if (dr->flags != 0) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineDiscardRectangleStateCreateInfo"
                                  "EXT flags 0x%x must be 0",
                                  static_cast<unsigned>(dr->flags));
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        pnext_ok = false;
                        break;
                    }
                    if (dr->discardRectangleMode !=
                            VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT &&
                        dr->discardRectangleMode !=
                            VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT) {
                        ICD_ERROR("vkCreateGraphicsPipelines: invalid "
                                  "discardRectangleMode %d",
                                  static_cast<int>(dr->discardRectangleMode));
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        pnext_ok = false;
                        break;
                    }
                    if (dr->discardRectangleCount >
                        kMaxDiscardRectangles) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineDiscardRectangleStateCreateInfo"
                                  "EXT discardRectangleCount %u exceeds "
                                  "maxDiscardRectangles %u "
                                  "(VUID-VkPipelineDiscardRectangleState"
                                  "CreateInfoEXT-discardRectangleCount-"
                                  "00582)",
                                  dr->discardRectangleCount,
                                  kMaxDiscardRectangles);
                        overall = VK_ERROR_FEATURE_NOT_PRESENT;
                        pnext_ok = false;
                        break;
                    }
                    pipeline_discard_seen = true;
                    pipeline_discard_mode = dr->discardRectangleMode;
                    pipeline_discard_count = dr->discardRectangleCount;
                    pipeline_discard_ptr = dr->pDiscardRectangles;
                } else if (b->sType ==
                           VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT) {
                    ICD_ERROR("vkCreateGraphicsPipelines: transform feedback "
                              "rasterization stream state is not supported");
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    pnext_ok = false;
                    break;
                } else {
                    ICD_ERROR("vkCreateGraphicsPipelines: unsupported pNext "
                              "structure sType %u in the pipeline create "
                              "chain", static_cast<unsigned>(b->sType));
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    pnext_ok = false;
                    break;
                }
            }
            if (!pnext_ok) continue;
            if (!ri) {
                ICD_ERROR("vkCreateGraphicsPipelines: a pipeline with no "
                          "render pass requires VkPipelineRenderingCreateInfo "
                          "in pNext");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            // Core Vulkan 1.3 dynamic rendering multiview: the pipeline's
            // VkPipelineRenderingCreateInfo viewMask must be valid for the
            // enabled features and is checked against VkRenderingInfo at draw
            // time.
            if (ri->viewMask != 0) {
                if ((ri->viewMask & ~kMaxViewMask) != 0) {
                    ICD_ERROR("vkCreateGraphicsPipelines: dynamic rendering "
                              "viewMask 0x%x exceeds maxMultiviewViewCount %u",
                              ri->viewMask, kMaxMultiviewViewCount);
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
                if (!d->multiview) {
                    ICD_ERROR("vkCreateGraphicsPipelines: non-zero dynamic "
                              "rendering viewMask 0x%x requires the multiview "
                              "feature", ri->viewMask);
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
            }
            pipeline_view_mask = ri->viewMask;
            if (ri->colorAttachmentCount > 4 ||
                (ri->colorAttachmentCount > 0 &&
                 !ri->pColorAttachmentFormats)) {
                ICD_ERROR("vkCreateGraphicsPipelines: dynamic rendering "
                          "supports 0..4 colour attachments (got %u)",
                          ri->colorAttachmentCount);
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            bool formats_ok = true;
            for (uint32_t c = 0; c < ri->colorAttachmentCount; ++c) {
                const VkFormat f = ri->pColorAttachmentFormats[c];
                if (!is_color_attachment_format(f)) {
                    ICD_ERROR("vkCreateGraphicsPipelines: dynamic colour "
                              "format %d (attachment %u) is not a ROP v2 "
                              "colour attachment",
                              static_cast<int>(f), c);
                    overall = VK_ERROR_FORMAT_NOT_SUPPORTED;
                    formats_ok = false;
                    break;
                }
                if (c > 0 && f == VK_FORMAT_R16G16B16A16_UNORM) {
                    ICD_ERROR("vkCreateGraphicsPipelines: RGBA16 dynamic "
                              "colour attachment %u is not supported (the "
                              "batched ROP keeps RGBA16 at attachment 0 only)",
                              c);
                    overall = VK_ERROR_FORMAT_NOT_SUPPORTED;
                    formats_ok = false;
                    break;
                }
                pipeline_color_formats.push_back(f);
            }
            if (!formats_ok) continue;
            if (ri->depthAttachmentFormat != VK_FORMAT_UNDEFINED) {
                if (!is_depth_image_format(ri->depthAttachmentFormat) ||
                    !format_has_depth_aspect(ri->depthAttachmentFormat)) {
                    ICD_ERROR("vkCreateGraphicsPipelines: dynamic depth format "
                              "%d is not supported (depth aspect required: "
                              "D16_UNORM, D32_SFLOAT, D24_UNORM_S8_UINT, "
                              "D32_SFLOAT_S8_UINT, X8_D24_UNORM_PACK32)",
                              static_cast<int>(ri->depthAttachmentFormat));
                    overall = VK_ERROR_FORMAT_NOT_SUPPORTED;
                    continue;
                }
                pipeline_depth_format = ri->depthAttachmentFormat;
                pipeline_has_depth = true;
            }
            // Combined depth/stencil formats require the same explicit format
            // on both pipeline aspects; depth-only formats keep
            // stencilAttachmentFormat UNDEFINED. A standalone stencil-only
            // pipeline uses depthAttachmentFormat UNDEFINED and
            // stencilAttachmentFormat S8_UINT.
            if (ri->stencilAttachmentFormat != VK_FORMAT_UNDEFINED &&
                !is_stencil_image_format(ri->stencilAttachmentFormat)) {
                ICD_ERROR("vkCreateGraphicsPipelines: dynamic stencil "
                          "format %d is not a stencil format",
                          static_cast<int>(ri->stencilAttachmentFormat));
                overall = VK_ERROR_FORMAT_NOT_SUPPORTED;
                continue;
            }
            if (ri->depthAttachmentFormat != VK_FORMAT_UNDEFINED &&
                is_stencil_image_format(ri->depthAttachmentFormat)) {
                if (ri->stencilAttachmentFormat !=
                    ri->depthAttachmentFormat) {
                    ICD_ERROR("vkCreateGraphicsPipelines: combined dynamic "
                              "depth/stencil format %d requires "
                              "stencilAttachmentFormat to match (got %d)",
                              static_cast<int>(ri->depthAttachmentFormat),
                              static_cast<int>(ri->stencilAttachmentFormat));
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
            } else if (ri->stencilAttachmentFormat != VK_FORMAT_UNDEFINED) {
                if (ri->depthAttachmentFormat != VK_FORMAT_UNDEFINED ||
                    ri->stencilAttachmentFormat != VK_FORMAT_S8_UINT) {
                    ICD_ERROR("vkCreateGraphicsPipelines: depth-less dynamic "
                              "stencilAttachmentFormat %d must be S8_UINT "
                              "with depthAttachmentFormat UNDEFINED (got "
                              "depth %d)",
                              static_cast<int>(ri->stencilAttachmentFormat),
                              static_cast<int>(ri->depthAttachmentFormat));
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
            }
            pipeline_stencil_format = ri->stencilAttachmentFormat;
        } else {
            bool pnext_ok = true;
            for (const VkBaseInStructure* b =
                     reinterpret_cast<const VkBaseInStructure*>(ci.pNext);
                 b; b = b->pNext) {
                if (b->sType ==
                    VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) {
                    if (feedback) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "pipeline creation feedback in pNext");
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        pnext_ok = false;
                        break;
                    }
                    if (!pipeline_creation_feedback_usable(d)) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineCreationFeedbackCreateInfo "
                                  "requires Vulkan 1.3 or the enabled "
                                  "VK_EXT_pipeline_creation_feedback "
                                  "extension");
                        overall = VK_ERROR_FEATURE_NOT_PRESENT;
                        pnext_ok = false;
                        break;
                    }
                    feedback = reinterpret_cast<
                        const VkPipelineCreationFeedbackCreateInfo*>(b);
                } else if (b->sType ==
                           VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
                    // Vulkan allows VkPipelineRenderingCreateInfo in the
                    // pNext chain when renderPass is non-null; the structure
                    // is ignored because the render pass defines attachment
                    // formats.
                } else if (b->sType ==
                           VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT) {
                    if (robustness_seen) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "VkPipelineRobustnessCreateInfoEXT pNext");
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        robustness_info = nullptr;
                        pnext_ok = false;
                        break;
                    }
                    robustness_seen = true;
                    robustness_info = reinterpret_cast<
                        const VkPipelineRobustnessCreateInfoEXT*>(b);
                } else if (b->sType ==
                           VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR) {
                    // Resolved and duplicate-checked by
                    // resolve_pipeline_create_flags2 above.
                } else if (b->sType ==
                           VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT) {
                    const auto* dr = reinterpret_cast<
                        const VkPipelineDiscardRectangleStateCreateInfoEXT*>(
                        b);
                    if (pipeline_discard_seen) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "VkPipelineDiscardRectangleStateCreateInfo"
                                  "EXT in pNext");
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        pnext_ok = false;
                        break;
                    }
                    if (!d || !d->enabled_extensions.count(
                                  "VK_EXT_discard_rectangles")) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineDiscardRectangleStateCreateInfo"
                                  "EXT requires the VK_EXT_discard_rectangles "
                                  "extension to be enabled");
                        overall = VK_ERROR_FEATURE_NOT_PRESENT;
                        pnext_ok = false;
                        break;
                    }
                    if (dr->flags != 0) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineDiscardRectangleStateCreateInfo"
                                  "EXT flags 0x%x must be 0",
                                  static_cast<unsigned>(dr->flags));
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        pnext_ok = false;
                        break;
                    }
                    if (dr->discardRectangleMode !=
                            VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT &&
                        dr->discardRectangleMode !=
                            VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT) {
                        ICD_ERROR("vkCreateGraphicsPipelines: invalid "
                                  "discardRectangleMode %d",
                                  static_cast<int>(dr->discardRectangleMode));
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        pnext_ok = false;
                        break;
                    }
                    if (dr->discardRectangleCount >
                        kMaxDiscardRectangles) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineDiscardRectangleStateCreateInfo"
                                  "EXT discardRectangleCount %u exceeds "
                                  "maxDiscardRectangles %u "
                                  "(VUID-VkPipelineDiscardRectangleState"
                                  "CreateInfoEXT-discardRectangleCount-"
                                  "00582)",
                                  dr->discardRectangleCount,
                                  kMaxDiscardRectangles);
                        overall = VK_ERROR_FEATURE_NOT_PRESENT;
                        pnext_ok = false;
                        break;
                    }
                    pipeline_discard_seen = true;
                    pipeline_discard_mode = dr->discardRectangleMode;
                    pipeline_discard_count = dr->discardRectangleCount;
                    pipeline_discard_ptr = dr->pDiscardRectangles;
                } else {
                    ICD_ERROR("vkCreateGraphicsPipelines: pNext structure "
                              "sType %u is not supported when the pipeline "
                              "names a render pass",
                              static_cast<unsigned>(b->sType));
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    pnext_ok = false;
                    break;
                }
            }
            if (!pnext_ok) continue;
            if (!is_obj(&rp->h, ObjType::RenderPass)) {
                ICD_ERROR("vkCreateGraphicsPipelines: invalid render pass");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            if (subpass_active_colors > 0) {
                const VkRenderSubpassDesc& psub = rp->subpasses[ci.subpass];
                pipeline_color_formats.resize(psub.colors.size(),
                                              VK_FORMAT_UNDEFINED);
                for (uint32_t c = 0; c < psub.colors.size(); ++c) {
                    if (psub.colors[c].attachment != VK_ATTACHMENT_UNUSED)
                        pipeline_color_formats[c] =
                            rp->attachments[psub.colors[c].attachment]
                                .desc.format;
                }
            }
            if (rp->subpasses[ci.subpass].has_depth) {
                const VkFormat df =
                    rp->attachments[rp->subpasses[ci.subpass]
                                        .depth.attachment]
                        .desc.format;
                pipeline_has_depth = format_has_depth_aspect(df);
                if (pipeline_has_depth) pipeline_depth_format = df;
                if (is_stencil_image_format(df))
                    pipeline_stencil_format = df;
            }
        }
        if (!is_obj(&layout->h, ObjType::PipelineLayout)) {
            ICD_ERROR("vkCreateGraphicsPipelines: invalid pipeline layout");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (!validate_pipeline_creation_feedback(feedback, ci.stageCount)) {
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        ResolvedPipelineRobustness robustness;
        {
            VkResult rr = resolve_pipeline_robustness(
                d, robustness_seen ? robustness_info : nullptr,
                "vkCreateGraphicsPipelines", &robustness);
            if (rr != VK_SUCCESS) {
                overall = rr;
                continue;
            }
        }
        const VkPipelineShaderStageCreateInfo* vs = nullptr;
        const VkPipelineShaderStageCreateInfo* fs = nullptr;
        uint32_t vs_stage_index = 0;
        uint32_t fs_stage_index = 0;
        std::vector<const VkShaderModuleCreateInfo*> stage_smci(
            ci.stageCount, nullptr);
        bool bad_stage = false;
        bool graphics_allow_varying_subgroup_size = false;
        VkResult bad_stage_result = VK_ERROR_FEATURE_NOT_PRESENT;
        for (uint32_t s = 0; s < ci.stageCount; ++s) {
            const VkPipelineShaderStageCreateInfo& st = ci.pStages[s];
            if (st.sType !=
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO) {
                ICD_ERROR("vkCreateGraphicsPipelines: invalid shader stage "
                          "sType");
                bad_stage = true;
                break;
            }
            uint32_t required_subgroup_size = 0;
            if (st.pNext) {
                bool identifier_present = false;
                bool identifier_specified = false;
                VkResult id_result = validate_stage_module_identifier_pnext(
                    d, st, eff_flags, true, false,
                    "vkCreateGraphicsPipelines", &identifier_present,
                    &identifier_specified, &required_subgroup_size,
                    &stage_smci[s]);
                if (id_result != VK_SUCCESS) {
                    bad_stage = true;
                    bad_stage_result = id_result;
                    break;
                }
            }
            {
                VkResult flag_result = validate_stage_subgroup_flags(
                    d, st, "vkCreateGraphicsPipelines");
                if (flag_result != VK_SUCCESS) {
                    bad_stage = true;
                    bad_stage_result = flag_result;
                    break;
                }
                if ((st.flags &
                     VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT) !=
                    0)
                    graphics_allow_varying_subgroup_size = true;
            }

            if (st.stage == VK_SHADER_STAGE_VERTEX_BIT) {
                if (vs) {
                    ICD_ERROR("vkCreateGraphicsPipelines: duplicate vertex "
                              "stage");
                    bad_stage = true;
                    bad_stage_result = VK_ERROR_INITIALIZATION_FAILED;
                    break;
                }
                vs = &st;
                vs_stage_index = s;
            } else if (st.stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                if (fs) {
                    ICD_ERROR("vkCreateGraphicsPipelines: duplicate fragment "
                              "stage");
                    bad_stage = true;
                    bad_stage_result = VK_ERROR_INITIALIZATION_FAILED;
                    break;
                }
                fs = &st;
                fs_stage_index = s;
            } else {
                ICD_ERROR("vkCreateGraphicsPipelines: stage 0x%x is not part "
                          "of the Aurora graphics subset",
                          static_cast<unsigned>(st.stage));
                bad_stage = true;
                break;
            }
        }
        if (bad_stage) {
            overall = bad_stage_result;
            continue;
        }
        const bool has_fragment = fs != nullptr;
        if (!vs || (ci.stageCount == 2 && !fs)) {
            ICD_ERROR("vkCreateGraphicsPipelines: a vertex stage is required "
                      "and a two-stage pipeline needs a fragment stage");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        auto module_ok = [&](const VkPipelineShaderStageCreateInfo* st) {
            if (st->module != VK_NULL_HANDLE) {
                VkShaderModule_T* m =
                    reinterpret_cast<VkShaderModule_T*>(st->module);
                if (!m || !is_obj(&m->h, ObjType::ShaderModule)) return false;
            } else if (!find_stage_shader_module_create_info(st)) {
                return false;
            }
            if (!st->pName || st->pName[0] == '\0') return false;
            return true;
        };
        if (!module_ok(vs) || (has_fragment && !module_ok(fs))) {
            ICD_ERROR("vkCreateGraphicsPipelines: invalid shader module or "
                      "missing entry point");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }

        // Fixed-function state accepted by the software rasterizer.
        const bool subpass_omits_blend_state =
            dynamic_pipeline ? pipeline_color_formats.empty()
                             : subpass_active_colors == 0;
        // Per Vulkan, pTessellationState is ignored when the pipeline has no
        // tessellation stages; tessellation control/evaluation stages are
        // rejected above while tessellationShader remains VK_FALSE.
        bool dyn_viewport = false, dyn_scissor = false;
        bool dyn_line_width = false, dyn_blend_constants = false;
        bool dyn_cull_mode = false;
        bool dyn_front_face = false, dyn_depth_test = false;
        bool dyn_depth_write = false, dyn_depth_compare = false;
        bool dyn_stencil_test = false, dyn_stencil_ops = false;
        bool dyn_stencil_compare_mask = false, dyn_stencil_write_mask = false;
        bool dyn_stencil_reference = false;
        bool dyn_depth_bounds_test = false, dyn_depth_bounds = false;
        bool dyn_depth_bias_enable = false, dyn_depth_bias = false;
        bool dyn_topology = false, dyn_primitive_restart = false;
        bool dyn_vertex_stride = false;
        bool dyn_vertex_input = false;
        bool dyn_viewport_count = false, dyn_scissor_count = false;
        bool dyn_rasterizer_discard = false;
        bool dyn_depth_clamp = false;
        bool dyn_depth_clamp_range = false;
        bool dyn_polygon_mode = false;
        bool dyn_logic_op = false;
        bool dyn_logic_op_enable = false;
        bool dyn_provoking_vertex_mode = false;
        bool dyn_sample_mask = false;
        bool dyn_alpha_to_coverage = false;
        bool dyn_alpha_to_one = false;
        bool dyn_color_blend_enable = false;
        bool dyn_color_blend_equation = false;
        bool dyn_color_write_mask = false;
        bool dyn_color_write_enable = false;
        bool dyn_depth_clip_enable = false;
        bool dyn_negative_one_to_one = false;
        bool dyn_discard_rectangles = false;
        bool dyn_discard_rectangle_enable = false;
        bool dyn_discard_rectangle_mode = false;
        // Static VkPipelineRasterizationProvokingVertexStateCreateInfoEXT.
        // Vulkan's core default is FIRST_VERTEX; the extension can select
        // LAST_VERTEX when the provokingVertexLast feature is enabled.
        bool pipeline_provoking_last = false;
        bool pipeline_negative_one_to_one = false;
        bool pipeline_depth_clip_present = false;
        bool pipeline_depth_clip_enable = true;
        VkDepthClampModeEXT pipeline_depth_clamp_mode =
            VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT;
        VkDepthClampRangeEXT pipeline_depth_clamp_range{0.0f, 1.0f};
        VkDepthBiasRepresentationEXT pipeline_depth_bias_representation =
            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
        bool pipeline_depth_bias_exact = false;
        VkLineRasterizationModeKHR pipeline_line_rasterization_mode =
            VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR;
        if (ci.pDynamicState) {
            if (ci.pDynamicState->sType !=
                    VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO ||
                ci.pDynamicState->pNext != nullptr) {
                ICD_ERROR("vkCreateGraphicsPipelines: invalid dynamic state "
                          "sType or pNext");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            if (ci.pDynamicState->flags != 0) {
                ICD_ERROR("vkCreateGraphicsPipelines: dynamic state flags "
                          "0x%x are not supported",
                          static_cast<unsigned>(ci.pDynamicState->flags));
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        if (ci.pDynamicState && ci.pDynamicState->dynamicStateCount != 0) {
            if (!ci.pDynamicState->pDynamicStates) {
                ICD_ERROR("vkCreateGraphicsPipelines: dynamic state array is "
                          "null");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            bool dyn_ok = true;
            auto require_eds3 = [&](bool feature, const char* feature_name,
                                    const char* state_name) -> bool {
                if (!d ||
                    !d->enabled_extensions.count(
                        "VK_EXT_extended_dynamic_state3")) {
                    ICD_ERROR("vkCreateGraphicsPipelines: %s requires the "
                              "VK_EXT_extended_dynamic_state3 extension to "
                              "be enabled", state_name);
                    return false;
                }
                if (!feature) {
                    ICD_ERROR("vkCreateGraphicsPipelines: %s requires the "
                              "%s feature to be enabled", state_name,
                              feature_name);
                    return false;
                }
                return true;
            };
            for (uint32_t i = 0; i < ci.pDynamicState->dynamicStateCount;
                 ++i) {
                bool* flag = nullptr;
                switch (ci.pDynamicState->pDynamicStates[i]) {
                    case VK_DYNAMIC_STATE_VIEWPORT:
                        if (dyn_viewport || dyn_viewport_count) {
                            dyn_ok = false; break;
                        }
                        dyn_viewport = true; flag = &dyn_viewport; break;
                    case VK_DYNAMIC_STATE_SCISSOR:
                        if (dyn_scissor || dyn_scissor_count) {
                            dyn_ok = false; break;
                        }
                        dyn_scissor = true; flag = &dyn_scissor; break;
                    case VK_DYNAMIC_STATE_LINE_WIDTH:
                        if (dyn_line_width) { dyn_ok = false; break; }
                        dyn_line_width = true; flag = &dyn_line_width; break;
                    case VK_DYNAMIC_STATE_LINE_STIPPLE_KHR:
                        // All stippled line features stay disabled, so the
                        // bounded ICD rejects the dynamic stippling state
                        // loudly instead of silently accepting unused state.
                        if (!d ||
                            (d->enabled_extensions.count(
                                 "VK_KHR_line_rasterization") == 0 &&
                             d->enabled_extensions.count(
                                 "VK_EXT_line_rasterization") == 0)) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_LINE_STIPPLE_KHR "
                                      "requires the "
                                      "VK_KHR_line_rasterization or "
                                      "VK_EXT_line_rasterization extension "
                                      "to be enabled");
                        } else {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_LINE_STIPPLE_KHR is "
                                      "unsupported because stippled line "
                                      "rasterization features are not "
                                      "implemented");
                        }
                        dyn_ok = false;
                        break;
                    case VK_DYNAMIC_STATE_BLEND_CONSTANTS:
                        if (dyn_blend_constants) { dyn_ok = false; break; }
                        dyn_blend_constants = true;
                        flag = &dyn_blend_constants; break;
                    case VK_DYNAMIC_STATE_CULL_MODE:
                        if (dyn_cull_mode) { dyn_ok = false; break; }
                        dyn_cull_mode = true; flag = &dyn_cull_mode; break;
                    case VK_DYNAMIC_STATE_FRONT_FACE:
                        if (dyn_front_face) { dyn_ok = false; break; }
                        dyn_front_face = true; flag = &dyn_front_face; break;
                    case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE:
                        if (dyn_depth_test) { dyn_ok = false; break; }
                        dyn_depth_test = true; flag = &dyn_depth_test; break;
                    case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE:
                        if (dyn_depth_write) { dyn_ok = false; break; }
                        dyn_depth_write = true; flag = &dyn_depth_write; break;
                    case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP:
                        if (dyn_depth_compare) { dyn_ok = false; break; }
                        dyn_depth_compare = true;
                        flag = &dyn_depth_compare; break;
                    case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE:
                        if (dyn_stencil_test) { dyn_ok = false; break; }
                        dyn_stencil_test = true;
                        flag = &dyn_stencil_test; break;
                    case VK_DYNAMIC_STATE_STENCIL_OP:
                        if (dyn_stencil_ops) { dyn_ok = false; break; }
                        dyn_stencil_ops = true;
                        flag = &dyn_stencil_ops; break;
                    case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK:
                        if (dyn_stencil_compare_mask) { dyn_ok = false; break; }
                        dyn_stencil_compare_mask = true;
                        flag = &dyn_stencil_compare_mask; break;
                    case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:
                        if (dyn_stencil_write_mask) { dyn_ok = false; break; }
                        dyn_stencil_write_mask = true;
                        flag = &dyn_stencil_write_mask; break;
                    case VK_DYNAMIC_STATE_STENCIL_REFERENCE:
                        if (dyn_stencil_reference) { dyn_ok = false; break; }
                        dyn_stencil_reference = true;
                        flag = &dyn_stencil_reference; break;
                    case VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE:
                        if (dyn_depth_bounds_test) { dyn_ok = false; break; }
                        dyn_depth_bounds_test = true;
                        flag = &dyn_depth_bounds_test; break;
                    case VK_DYNAMIC_STATE_DEPTH_BOUNDS:
                        if (dyn_depth_bounds) { dyn_ok = false; break; }
                        dyn_depth_bounds = true;
                        flag = &dyn_depth_bounds; break;
                    case VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE:
                        if (dyn_depth_bias_enable) { dyn_ok = false; break; }
                        dyn_depth_bias_enable = true;
                        flag = &dyn_depth_bias_enable; break;
                    case VK_DYNAMIC_STATE_DEPTH_BIAS:
                        if (dyn_depth_bias) { dyn_ok = false; break; }
                        dyn_depth_bias = true;
                        flag = &dyn_depth_bias; break;
                    case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:
                        if (dyn_topology) { dyn_ok = false; break; }
                        dyn_topology = true;
                        flag = &dyn_topology; break;
                    case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE:
                        if (dyn_primitive_restart) { dyn_ok = false; break; }
                        dyn_primitive_restart = true;
                        flag = &dyn_primitive_restart; break;
                    case VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE:
                        if (dyn_vertex_stride) { dyn_ok = false; break; }
                        dyn_vertex_stride = true;
                        flag = &dyn_vertex_stride; break;
                    case VK_DYNAMIC_STATE_VERTEX_INPUT_EXT:
                        if (dyn_vertex_input) { dyn_ok = false; break; }
                        if (!d ||
                            !d->enabled_extensions.count(
                                "VK_EXT_vertex_input_dynamic_state")) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_VERTEX_INPUT_EXT "
                                      "requires the "
                                      "VK_EXT_vertex_input_dynamic_state "
                                      "extension to be enabled");
                            dyn_ok = false;
                            break;
                        }
                        if (!d->vertex_input_dynamic_state) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_VERTEX_INPUT_EXT "
                                      "requires the vertexInputDynamicState "
                                      "feature to be enabled");
                            dyn_ok = false;
                            break;
                        }
                        dyn_vertex_input = true;
                        flag = &dyn_vertex_input; break;
                    case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT:
                        if (dyn_viewport_count || dyn_viewport) {
                            dyn_ok = false; break;
                        }
                        dyn_viewport_count = true;
                        flag = &dyn_viewport_count; break;
                    case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT:
                        if (dyn_scissor_count || dyn_scissor) {
                            dyn_ok = false; break;
                        }
                        dyn_scissor_count = true;
                        flag = &dyn_scissor_count; break;
                    case VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE:
                        if (dyn_rasterizer_discard) {
                            dyn_ok = false; break;
                        }
                        dyn_rasterizer_discard = true;
                        flag = &dyn_rasterizer_discard; break;
                    case VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT:
                        if (dyn_depth_clamp) { dyn_ok = false; break; }
                        if (!require_eds3(
                                d->eds3_depth_clamp_enable,
                                "extendedDynamicState3DepthClampEnable",
                                "VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        dyn_depth_clamp = true;
                        flag = &dyn_depth_clamp; break;
                    case VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT:
                        if (dyn_depth_clamp_range) {
                            dyn_ok = false; break;
                        }
                        if (!d ||
                            !d->enabled_extensions.count(
                                "VK_EXT_depth_clamp_control")) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT"
                                      " requires the "
                                      "VK_EXT_depth_clamp_control extension "
                                      "to be enabled");
                            dyn_ok = false;
                            break;
                        }
                        if (!d->depth_clamp_control) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT"
                                      " requires the depthClampControl "
                                      "feature to be enabled");
                            dyn_ok = false;
                            break;
                        }
                        dyn_depth_clamp_range = true;
                        flag = &dyn_depth_clamp_range; break;
                    case VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT:
                        if (dyn_depth_clip_enable) {
                            dyn_ok = false; break;
                        }
                        if (!require_eds3(
                                d->eds3_depth_clip_enable,
                                "extendedDynamicState3DepthClipEnable",
                                "VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        if (!d ||
                            !d->enabled_extensions.count(
                                "VK_EXT_depth_clip_enable")) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT"
                                      " requires the "
                                      "VK_EXT_depth_clip_enable extension to "
                                      "be enabled");
                            dyn_ok = false;
                            break;
                        }
                        dyn_depth_clip_enable = true;
                        flag = &dyn_depth_clip_enable; break;
                    case VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT:
                        if (dyn_negative_one_to_one) {
                            dyn_ok = false; break;
                        }
                        if (!require_eds3(
                                d->eds3_depth_clip_negative_one_to_one,
                                "extendedDynamicState3DepthClipNegativeOneToOne",
                                "VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        if (!d ||
                            !d->enabled_extensions.count(
                                "VK_EXT_depth_clip_control")) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_"
                                      "ONE_TO_ONE_EXT requires the "
                                      "VK_EXT_depth_clip_control extension "
                                      "to be enabled");
                            dyn_ok = false;
                            break;
                        }
                        dyn_negative_one_to_one = true;
                        flag = &dyn_negative_one_to_one; break;
                    case VK_DYNAMIC_STATE_POLYGON_MODE_EXT:
                        if (dyn_polygon_mode) { dyn_ok = false; break; }
                        if (!require_eds3(
                                d->eds3_polygon_mode,
                                "extendedDynamicState3PolygonMode",
                                "VK_DYNAMIC_STATE_POLYGON_MODE_EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        dyn_polygon_mode = true;
                        flag = &dyn_polygon_mode; break;
                    case VK_DYNAMIC_STATE_SAMPLE_MASK_EXT:
                        if (dyn_sample_mask) { dyn_ok = false; break; }
                        if (!require_eds3(
                                d->eds3_sample_mask,
                                "extendedDynamicState3SampleMask",
                                "VK_DYNAMIC_STATE_SAMPLE_MASK_EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        dyn_sample_mask = true;
                        flag = &dyn_sample_mask; break;
                    case VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT:
                        if (dyn_alpha_to_coverage) { dyn_ok = false; break; }
                        if (!require_eds3(
                                d->eds3_alpha_to_coverage_enable,
                                "extendedDynamicState3AlphaToCoverageEnable",
                                "VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_"
                                "EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        dyn_alpha_to_coverage = true;
                        flag = &dyn_alpha_to_coverage; break;
                    case VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT:
                        if (dyn_alpha_to_one) { dyn_ok = false; break; }
                        if (!require_eds3(
                                d->eds3_alpha_to_one_enable,
                                "extendedDynamicState3AlphaToOneEnable",
                                "VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        dyn_alpha_to_one = true;
                        flag = &dyn_alpha_to_one; break;
                    case VK_DYNAMIC_STATE_LOGIC_OP_EXT:
                        if (dyn_logic_op) { dyn_ok = false; break; }
                        if (!d || !d->extended_dynamic_state2_logic_op) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_LOGIC_OP_EXT "
                                      "requires the extendedDynamicState2LogicOp "
                                      "feature and VK_EXT_extended_dynamic_"
                                      "state2 extension to be enabled");
                            dyn_ok = false;
                            break;
                        }
                        dyn_logic_op = true;
                        flag = &dyn_logic_op; break;
                    case VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT:
                        if (dyn_logic_op_enable) { dyn_ok = false; break; }
                        if (!require_eds3(
                                d->eds3_logic_op_enable,
                                "extendedDynamicState3LogicOpEnable",
                                "VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        dyn_logic_op_enable = true;
                        flag = &dyn_logic_op_enable; break;
                    case VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT:
                        if (dyn_color_blend_enable) { dyn_ok = false; break; }
                        if (!require_eds3(
                                d->eds3_color_blend_enable,
                                "extendedDynamicState3ColorBlendEnable",
                                "VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        dyn_color_blend_enable = true;
                        flag = &dyn_color_blend_enable; break;
                    case VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT:
                        if (dyn_color_blend_equation) {
                            dyn_ok = false; break;
                        }
                        if (!require_eds3(
                                d->eds3_color_blend_equation,
                                "extendedDynamicState3ColorBlendEquation",
                                "VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        dyn_color_blend_equation = true;
                        flag = &dyn_color_blend_equation; break;
                    case VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT:
                        if (dyn_color_write_mask) { dyn_ok = false; break; }
                        if (!require_eds3(
                                d->eds3_color_write_mask,
                                "extendedDynamicState3ColorWriteMask",
                                "VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        dyn_color_write_mask = true;
                        flag = &dyn_color_write_mask; break;
                    case VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT:
                        if (dyn_color_write_enable) { dyn_ok = false; break; }
                        if (!d ||
                            !d->enabled_extensions.count(
                                "VK_EXT_color_write_enable")) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_"
                                      "EXT requires the "
                                      "VK_EXT_color_write_enable extension to "
                                      "be enabled");
                            dyn_ok = false;
                            break;
                        }
                        if (!d->color_write_enable) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_"
                                      "EXT requires the colorWriteEnable "
                                      "feature to be enabled");
                            dyn_ok = false;
                            break;
                        }
                        dyn_color_write_enable = true;
                        flag = &dyn_color_write_enable; break;
                    case VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT:
                        if (dyn_provoking_vertex_mode) {
                            dyn_ok = false; break;
                        }
                        if (!require_eds3(
                                d->eds3_provoking_vertex_mode,
                                "extendedDynamicState3ProvokingVertexMode",
                                "VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT")) {
                            dyn_ok = false;
                            break;
                        }
                        dyn_provoking_vertex_mode = true;
                        flag = &dyn_provoking_vertex_mode; break;
                    case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT:
                        if (dyn_discard_rectangles) {
                            dyn_ok = false; break;
                        }
                        if (!d ||
                            !d->enabled_extensions.count(
                                "VK_EXT_discard_rectangles")) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT"
                                      " requires the "
                                      "VK_EXT_discard_rectangles extension to "
                                      "be enabled");
                            dyn_ok = false;
                            break;
                        }
                        dyn_discard_rectangles = true;
                        flag = &dyn_discard_rectangles; break;
                    case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT: {
                        if (dyn_discard_rectangle_enable) {
                            dyn_ok = false; break;
                        }
                        const aurora_icd::ExtensionEntry* dre =
                            find_device_extension(
                                "VK_EXT_discard_rectangles");
                        if (!d ||
                            !d->enabled_extensions.count(
                                "VK_EXT_discard_rectangles") ||
                            !dre || dre->spec_version < 2) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_DISCARD_RECTANGLE_"
                                      "ENABLE_EXT requires "
                                      "VK_EXT_discard_rectangles specVersion 2 "
                                      "to be advertised and enabled");
                            dyn_ok = false;
                            break;
                        }
                        dyn_discard_rectangle_enable = true;
                        flag = &dyn_discard_rectangle_enable; break;
                    }
                    case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT: {
                        if (dyn_discard_rectangle_mode) {
                            dyn_ok = false; break;
                        }
                        const aurora_icd::ExtensionEntry* dre =
                            find_device_extension(
                                "VK_EXT_discard_rectangles");
                        if (!d ||
                            !d->enabled_extensions.count(
                                "VK_EXT_discard_rectangles") ||
                            !dre || dre->spec_version < 2) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_DYNAMIC_STATE_DISCARD_RECTANGLE_"
                                      "MODE_EXT requires "
                                      "VK_EXT_discard_rectangles specVersion 2 "
                                      "to be advertised and enabled");
                            dyn_ok = false;
                            break;
                        }
                        dyn_discard_rectangle_mode = true;
                        flag = &dyn_discard_rectangle_mode; break;
                    }
                    default:
                        ICD_ERROR("vkCreateGraphicsPipelines: dynamic state %d "
                                  "is not supported by the bounded EDS1/EDS2/"
                                  "EDS3 subset (unsupported EDS3 states such "
                                  "as rasterization samples, tessellation "
                                  "domain origin, vertex input, conservative "
                                  "rasterization, extra overestimation, "
                                  "advanced blend/line/coverage/shading-rate "
                                  "are rejected loudly)",
                                  static_cast<int>(
                                      ci.pDynamicState->pDynamicStates[i]));
                        dyn_ok = false;
                        break;
                }
                if (!dyn_ok) {
                    if (flag == nullptr &&
                        ci.pDynamicState->pDynamicStates[i] >=
                            VK_DYNAMIC_STATE_VIEWPORT)
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate or "
                                  "unsupported dynamic state entry");
                    break;
                }
            }
            if (!dyn_ok) {
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        if (pipeline_discard_seen && !dyn_discard_rectangles &&
            pipeline_discard_count > 0) {
            if (!pipeline_discard_ptr) {
                // VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-04058.
                ICD_ERROR("vkCreateGraphicsPipelines: "
                          "VkPipelineDiscardRectangleStateCreateInfoEXT with "
                          "discardRectangleCount %u requires a non-null "
                          "pDiscardRectangles when "
                          "VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT is not "
                          "enabled",
                          pipeline_discard_count);
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            pipeline_static_discard_rectangles.assign(
                pipeline_discard_ptr,
                pipeline_discard_ptr + pipeline_discard_count);
        }
        const bool static_rasterizer_discard =
            ci.pRasterizationState &&
            ci.pRasterizationState->sType ==
                VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO &&
            ci.pRasterizationState->rasterizerDiscardEnable != VK_FALSE;
        // VUID-VkGraphicsPipelineCreateInfo-rasterizerDiscardEnable-09024:
        // pViewportState may be omitted when static rasterizer discard is
        // enabled and discard is not dynamic.  A vertex-only discarded
        // pipeline also has no fragment output interface state, so
        // pMultisampleState is optional (VUID 09026).
        const bool discard_omits_viewport_state =
            static_rasterizer_discard && !dyn_rasterizer_discard;
        const bool discard_omits_multisample_state =
            discard_omits_viewport_state && !has_fragment;
        // VUID-VkGraphicsPipelineCreateInfo-rasterizerDiscardEnable-09024
        // family: when rasterization is statically discarded the fixed-
        // function viewport/multisample/depth-stencil/colour-blend structs
        // are ignored, so do not dereference them even if non-NULL.
        const VkPipelineViewportStateCreateInfo* viewport_state_ci =
            discard_omits_viewport_state ? nullptr : ci.pViewportState;
        const VkPipelineMultisampleStateCreateInfo* multisample_state_ci =
            discard_omits_multisample_state ? nullptr : ci.pMultisampleState;
        const VkPipelineDepthStencilStateCreateInfo* depth_stencil_state_ci =
            static_rasterizer_discard ? nullptr : ci.pDepthStencilState;
        const VkPipelineColorBlendStateCreateInfo* color_blend_state_ci =
            (static_rasterizer_discard && subpass_omits_blend_state)
                ? nullptr
                : ci.pColorBlendState;
        if ((!ci.pVertexInputState && !dyn_vertex_input) ||
            !ci.pInputAssemblyState || !ci.pRasterizationState ||
            (!viewport_state_ci && !discard_omits_viewport_state) ||
            (!multisample_state_ci && !discard_omits_multisample_state) ||
            (!color_blend_state_ci && !subpass_omits_blend_state)) {
            ICD_ERROR("vkCreateGraphicsPipelines: vertex input (unless "
                      "VK_DYNAMIC_STATE_VERTEX_INPUT_EXT is declared), input "
                      "assembly and rasterization state are required, as are "
                      "viewport/multisample/colour blend state unless "
                      "omitted by static rasterizer discard and a colourless "
                      "subpass");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        // Rasterization pNext chain: default line rasterization state and
        // VkPipelineRasterizationProvokingVertexStateCreateInfoEXT (bounded
        // FIRST/LAST with extension and feature validation per VUID
        // 04883).  Transform feedback stream state stays rejected loudly.
        bool raster_pnext_ok = true;
        VkResult raster_pnext_result = VK_ERROR_FEATURE_NOT_PRESENT;
        if (ci.pRasterizationState &&
            ci.pRasterizationState->sType ==
                VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO) {
            bool line_state_seen = false;
            bool provoking_state_seen = false;
            bool depth_clip_seen = false;
            bool depth_bias_rep_seen = false;
            for (const VkBaseInStructure* s =
                     reinterpret_cast<const VkBaseInStructure*>(
                         ci.pRasterizationState->pNext);
                 s; s = s->pNext) {
                if (s->sType ==
                    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT) {
                    ICD_ERROR("vkCreateGraphicsPipelines: transform feedback "
                              "rasterization pNext is not supported");
                    raster_pnext_ok = false;
                    break;
                }
                if (s->sType ==
                    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR) {
                    const auto* line = reinterpret_cast<
                        const VkPipelineRasterizationLineStateCreateInfoKHR*>(
                        s);
                    if (line_state_seen) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "VkPipelineRasterizationLineStateCreateInfo"
                                  "KHR/EXT in pNext");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                    if (line->pNext != nullptr) {
                        const auto* child = reinterpret_cast<
                            const VkBaseInStructure*>(line->pNext);
                        if (child->sType ==
                            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR) {
                            ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                      "VkPipelineRasterizationLineState"
                                      "CreateInfoKHR/EXT in pNext");
                            raster_pnext_result =
                                VK_ERROR_INITIALIZATION_FAILED;
                        } else {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "unsupported pNext structure chained "
                                      "after VkPipelineRasterizationLine"
                                      "StateCreateInfoKHR/EXT");
                            raster_pnext_result =
                                VK_ERROR_FEATURE_NOT_PRESENT;
                        }
                        raster_pnext_ok = false;
                        break;
                    }
                    if (!d ||
                        (d->enabled_extensions.count(
                             "VK_KHR_line_rasterization") == 0 &&
                         d->enabled_extensions.count(
                             "VK_EXT_line_rasterization") == 0)) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineRasterizationLineStateCreateInfo"
                                  "KHR/EXT requires the "
                                  "VK_KHR_line_rasterization or "
                                  "VK_EXT_line_rasterization extension to be "
                                  "enabled");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    }
                    if (line->stippledLineEnable != VK_FALSE &&
                        line->stippledLineEnable != VK_TRUE) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "stippledLineEnable must be a boolean "
                                  "value");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                    const VkLineRasterizationModeKHR mode =
                        line->lineRasterizationMode;
                    if (mode != VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR &&
                        mode != VK_LINE_RASTERIZATION_MODE_RECTANGULAR_KHR &&
                        mode != VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR &&
                        mode !=
                            VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_KHR) {
                        ICD_ERROR("vkCreateGraphicsPipelines: invalid "
                                  "lineRasterizationMode %d",
                                  static_cast<int>(mode));
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                    if (line->stippledLineEnable == VK_TRUE) {
                        if (line->lineStippleFactor < 1 ||
                            line->lineStippleFactor > 256) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "lineStippleFactor %u must be in "
                                      "[1, 256] when stippledLineEnable is "
                                      "TRUE",
                                      line->lineStippleFactor);
                            raster_pnext_ok = false;
                            raster_pnext_result =
                                VK_ERROR_INITIALIZATION_FAILED;
                            break;
                        }
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "stippledLineEnable TRUE requires the "
                                  "stippled line rasterization features "
                                  "(stippledRectangularLines/"
                                  "stippledBresenhamLines/"
                                  "stippledSmoothLines), which are not "
                                  "implemented or advertised");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    }
                    if (mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_KHR) {
                        if (!d->line_rasterization_rectangular) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "lineRasterizationMode RECTANGULAR "
                                      "requires the rectangularLines feature "
                                      "to be enabled");
                            raster_pnext_ok = false;
                            raster_pnext_result =
                                VK_ERROR_FEATURE_NOT_PRESENT;
                            break;
                        }
                    } else if (mode ==
                               VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "lineRasterizationMode BRESENHAM requires "
                                  "the bresenhamLines feature, which is not "
                                  "implemented or advertised");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    } else if (mode ==
                               VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_KHR) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "lineRasterizationMode RECTANGULAR_SMOOTH "
                                  "requires the smoothLines feature, which is "
                                  "not implemented or advertised");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    }
                    pipeline_line_rasterization_mode = mode;
                    line_state_seen = true;
                    continue;
                }
                if (s->sType ==
                    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT) {
                    const auto* pv = reinterpret_cast<
                        const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT*>(
                        s);
                    if (provoking_state_seen) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "VkPipelineRasterizationProvokingVertexState"
                                  "CreateInfoEXT in pNext");
                        raster_pnext_ok = false;
                        break;
                    }
                    if (!d->enabled_extensions.count(
                            "VK_EXT_provoking_vertex")) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineRasterizationProvokingVertexState"
                                  "CreateInfoEXT requires the "
                                  "VK_EXT_provoking_vertex extension to be "
                                  "enabled");
                        raster_pnext_ok = false;
                        break;
                    }
                    if (pv->provokingVertexMode ==
                        VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT) {
                        pipeline_provoking_last = false;
                    } else if (pv->provokingVertexMode ==
                               VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT) {
                        if (!d->provoking_vertex_last) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_"
                                      "EXT requires the provokingVertexLast "
                                      "feature to be enabled");
                            raster_pnext_ok = false;
                            break;
                        }
                        pipeline_provoking_last = true;
                    } else {
                        ICD_ERROR("vkCreateGraphicsPipelines: invalid "
                                  "provokingVertexMode %d",
                                  static_cast<int>(
                                      pv->provokingVertexMode));
                        raster_pnext_ok = false;
                        break;
                    }
                    provoking_state_seen = true;
                    continue;
                }
                if (s->sType ==
                    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT) {
                    const auto* dc = reinterpret_cast<
                        const VkPipelineRasterizationDepthClipStateCreateInfoEXT*>(
                        s);
                    if (depth_clip_seen) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "VkPipelineRasterizationDepthClipStateCreate"
                                  "InfoEXT in pNext");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                    if (dc->flags != 0) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineRasterizationDepthClipStateCreate"
                                  "InfoEXT flags 0x%x are reserved and must be "
                                  "0", static_cast<unsigned>(dc->flags));
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                    if (dc->depthClipEnable != VK_FALSE &&
                        dc->depthClipEnable != VK_TRUE) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "depthClipEnable must be a boolean value");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                    if (!d ||
                        !d->enabled_extensions.count(
                            "VK_EXT_depth_clip_enable")) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineRasterizationDepthClipStateCreate"
                                  "InfoEXT requires the "
                                  "VK_EXT_depth_clip_enable extension to be "
                                  "enabled");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    }
                    if (dc->depthClipEnable == VK_FALSE &&
                        !d->depth_clip_enable) {
                        ICD_ERROR("vkCreateGraphicsPipelines: explicit "
                                  "depthClipEnable FALSE requires the "
                                  "depthClipEnable feature to be enabled");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    }
                    pipeline_depth_clip_present = true;
                    pipeline_depth_clip_enable =
                        dc->depthClipEnable != VK_FALSE;
                    depth_clip_seen = true;
                    continue;
                }
                if (s->sType ==
                    VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT) {
                    const auto* br = reinterpret_cast<
                        const VkDepthBiasRepresentationInfoEXT*>(s);
                    if (depth_bias_rep_seen) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "VkDepthBiasRepresentationInfoEXT in pNext");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                    if (br->depthBiasExact != VK_FALSE &&
                        br->depthBiasExact != VK_TRUE) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "depthBiasExact must be a boolean value");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                    if (br->depthBiasRepresentation !=
                            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT &&
                        br->depthBiasRepresentation !=
                            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT &&
                        br->depthBiasRepresentation !=
                            VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT) {
                        ICD_ERROR("vkCreateGraphicsPipelines: invalid "
                                  "depthBiasRepresentation %d",
                                  static_cast<int>(
                                      br->depthBiasRepresentation));
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                    if (!d ||
                        !d->enabled_extensions.count(
                            "VK_EXT_depth_bias_control")) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkDepthBiasRepresentationInfoEXT requires "
                                  "the VK_EXT_depth_bias_control extension to "
                                  "be enabled");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    }
                    if (!d->depth_bias_control) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkDepthBiasRepresentationInfoEXT requires "
                                  "the depthBiasControl feature to be enabled");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    }
                    if (br->depthBiasRepresentation ==
                            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT &&
                        !d->least_representable_value_force_unorm_representation) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT "
                                  "requires the leastRepresentableValueForce"
                                  "UnormRepresentation feature to be enabled");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    }
                    if (br->depthBiasRepresentation ==
                            VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT &&
                        !d->float_representation) {
                        ICD_ERROR("vkCreateGraphicsPipelines: FLOAT_EXT "
                                  "requires the floatRepresentation feature "
                                  "to be enabled");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    }
                    if (br->depthBiasExact == VK_TRUE &&
                        !d->depth_bias_exact) {
                        ICD_ERROR("vkCreateGraphicsPipelines: depthBiasExact "
                                  "requires the depthBiasExact feature to be "
                                  "enabled");
                        raster_pnext_ok = false;
                        raster_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    }
                    pipeline_depth_bias_representation =
                        br->depthBiasRepresentation;
                    pipeline_depth_bias_exact =
                        br->depthBiasExact != VK_FALSE;
                    depth_bias_rep_seen = true;
                    continue;
                }
                ICD_ERROR("vkCreateGraphicsPipelines: unsupported "
                          "rasterization pNext structure sType %u",
                          static_cast<unsigned>(s->sType));
                raster_pnext_ok = false;
                break;
            }
        }
        if (!raster_pnext_ok) {
            overall = raster_pnext_result;
            continue;
        }
        auto state_type_ok = [&](const void* pnext, VkStructureType stype,
                                 const char* name, bool allow_divisor,
                                 bool allow_line_state = false,
                                 bool allow_color_write = false) {
            if (pnext) {
                const auto* b =
                    reinterpret_cast<const VkBaseInStructure*>(pnext);
                if (b->sType ==
                    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT) {
                    ICD_ERROR("vkCreateGraphicsPipelines: transform feedback "
                              "%s pNext is not supported", name);
                    return false;
                }
                if (allow_divisor &&
                    b->sType ==
                        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT)
                    return true;
                if (allow_line_state &&
                    b->sType ==
                        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR) {
                    // Line state is validated in the rasterization pNext
                    // loop above; this path is reserved for fixed-function
                    // chains that declare support.
                    return b->pNext == nullptr;
                }
                if (allow_color_write &&
                    b->sType ==
                        VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT) {
                    if (b->pNext != nullptr) {
                        ICD_ERROR("vkCreateGraphicsPipelines: VkPipelineColor"
                                  "WriteCreateInfoEXT must be the final pNext "
                                  "structure");
                        return false;
                    }
                    if (!d || !d->enabled_extensions.count(
                                  "VK_EXT_color_write_enable")) {
                        ICD_ERROR("vkCreateGraphicsPipelines: VkPipelineColor"
                                  "WriteCreateInfoEXT requires the "
                                  "VK_EXT_color_write_enable extension to be "
                                  "enabled");
                        return false;
                    }
                    if (!d->color_write_enable) {
                        ICD_ERROR("vkCreateGraphicsPipelines: VkPipelineColor"
                                  "WriteCreateInfoEXT requires the "
                                  "colorWriteEnable feature to be enabled");
                        return false;
                    }
                    return true;
                }
                ICD_ERROR("vkCreateGraphicsPipelines: unsupported %s pNext "
                          "structure sType %u", name,
                          static_cast<unsigned>(b->sType));
                return false;
            }
            (void)stype;
            return true;
        };
        if ((ci.pVertexInputState &&
             (ci.pVertexInputState->sType !=
                  VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO ||
              !state_type_ok(ci.pVertexInputState->pNext,
                             VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                             "vertex input", true))) ||
            ci.pInputAssemblyState->sType !=
                VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO ||
            !state_type_ok(ci.pInputAssemblyState->pNext,
                           VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                           "input assembly", false) ||
            ci.pRasterizationState->sType !=
                VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO ||
            (multisample_state_ci &&
             (multisample_state_ci->sType !=
                  VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO ||
              !state_type_ok(multisample_state_ci->pNext,
                             VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                             "multisample", false))) ||
            (depth_stencil_state_ci &&
             (depth_stencil_state_ci->sType !=
                  VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO ||
              !state_type_ok(depth_stencil_state_ci->pNext,
                             VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                             "depth/stencil", false))) ||
            (color_blend_state_ci &&
             (color_blend_state_ci->sType !=
                  VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO ||
              !state_type_ok(color_blend_state_ci->pNext,
                             VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                             "colour blend", false, false, true)))) {
            if ((ci.pVertexInputState &&
                 ci.pVertexInputState->sType !=
                     VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO) ||
                ci.pInputAssemblyState->sType !=
                    VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO ||
                ci.pRasterizationState->sType !=
                    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO ||
                (multisample_state_ci &&
                 multisample_state_ci->sType !=
                     VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO) ||
                (depth_stencil_state_ci &&
                 depth_stencil_state_ci->sType !=
                     VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO) ||
                (color_blend_state_ci &&
                 color_blend_state_ci->sType !=
                     VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO))
                ICD_ERROR("vkCreateGraphicsPipelines: invalid fixed-function "
                          "state sType");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        VkPipelineVertexInputStateCreateInfo empty_vis{};
        empty_vis.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        const VkPipelineVertexInputStateCreateInfo& vis =
            ci.pVertexInputState ? *ci.pVertexInputState : empty_vis;
        bool vertex_state_ok = true;
        std::map<uint32_t, uint32_t> binding_divisors;
        std::set<uint32_t> explicit_divisors;
        if (!dyn_vertex_input) {
        for (uint32_t b = 0; b < vis.vertexBindingDescriptionCount; ++b)
            if (vis.pVertexBindingDescriptions)
                binding_divisors[vis.pVertexBindingDescriptions[b].binding] = 0;
        // G6.10: VkPipelineVertexInputDivisorStateCreateInfo{EXT,KHR} in the
        // vertex-input pNext chain. Only the KHR/EXT numeric sType exists;
        // the structs share it, so one case covers both spellings.
        for (const VkBaseInStructure* s =
                 reinterpret_cast<const VkBaseInStructure*>(vis.pNext);
             s; s = s->pNext) {
            if (s->sType !=
                VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT) {
                ICD_ERROR("vkCreateGraphicsPipelines: unsupported vertex "
                          "input pNext structure sType %u",
                          static_cast<unsigned>(s->sType));
                vertex_state_ok = false;
                break;
            }
            const auto* ds = reinterpret_cast<
                const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(s);
            if (ds->vertexBindingDivisorCount &&
                !ds->pVertexBindingDivisors) {
                ICD_ERROR("vkCreateGraphicsPipelines: vertex divisor state "
                          "has a null array");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                vertex_state_ok = false;
                break;
            }
            for (uint32_t d = 0; d < ds->vertexBindingDivisorCount; ++d) {
                const VkVertexInputBindingDivisorDescriptionEXT& bd =
                    ds->pVertexBindingDivisors[d];
                if (binding_divisors.find(bd.binding) ==
                    binding_divisors.end()) {
                    ICD_ERROR("vkCreateGraphicsPipelines: divisor refers to "
                              "missing binding %u", bd.binding);
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    vertex_state_ok = false;
                    break;
                }
                if (bd.divisor > kMaxVertexAttribDivisor) {
                    ICD_ERROR("vkCreateGraphicsPipelines: binding %u divisor "
                              "%u exceeds maxVertexAttribDivisor %u",
                              bd.binding, bd.divisor,
                              kMaxVertexAttribDivisor);
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    vertex_state_ok = false;
                    break;
                }
                binding_divisors[bd.binding] = bd.divisor;
                explicit_divisors.insert(bd.binding);
            }
            if (!vertex_state_ok) break;
        }
        if (!vertex_state_ok) continue;
        if (vis.vertexBindingDescriptionCount > kMaxVertexInputBindings ||
            vis.vertexAttributeDescriptionCount > 16 ||
            (vis.vertexBindingDescriptionCount &&
             !vis.pVertexBindingDescriptions) ||
            (vis.vertexAttributeDescriptionCount &&
             !vis.pVertexAttributeDescriptions)) {
            ICD_ERROR("vkCreateGraphicsPipelines: vertex input description "
                      "limits exceeded or null arrays");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        for (uint32_t b = 0; b < vis.vertexBindingDescriptionCount; ++b) {
            const VkVertexInputBindingDescription& bd =
                vis.pVertexBindingDescriptions[b];
            if ((bd.inputRate != VK_VERTEX_INPUT_RATE_VERTEX &&
                 bd.inputRate != VK_VERTEX_INPUT_RATE_INSTANCE) ||
                (!dyn_vertex_stride &&
                 (bd.stride > 2048 ||
                  (bd.stride == 0 &&
                   bd.inputRate != VK_VERTEX_INPUT_RATE_INSTANCE &&
                   !d->legacy_vertex_attributes)))) {
                ICD_ERROR("vkCreateGraphicsPipelines: binding %u must have "
                          "VERTEX rate with stride 1..2048 (or 0 with "
                          "legacyVertexAttributes) or INSTANCE rate with "
                          "stride 0..2048",
                          bd.binding);
                vertex_state_ok = false;
                break;
            }
            if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE) {
                // Vulkan's divisor default is 1 for an instance-rate binding.
                const bool explicit_div =
                    explicit_divisors.count(bd.binding) != 0;
                if (!explicit_div) binding_divisors[bd.binding] = 1;
                const uint32_t divisor = binding_divisors[bd.binding];
                if (explicit_div && divisor != 1 &&
                    !d->vertex_attribute_divisor) {
                    ICD_ERROR("vkCreateGraphicsPipelines: binding %u divisor "
                              "%u requires the vertexAttributeInstanceRate"
                              "Divisor feature",
                              bd.binding, divisor);
                    vertex_state_ok = false;
                    break;
                }
                if (explicit_div && divisor == 0 &&
                    !d->vertex_attribute_zero_divisor) {
                    ICD_ERROR("vkCreateGraphicsPipelines: binding %u divisor "
                              "0 requires the vertexAttributeInstanceRate"
                              "ZeroDivisor feature",
                              bd.binding);
                    vertex_state_ok = false;
                    break;
                }
            } else if (binding_divisors[bd.binding] != 0 ||
                       explicit_divisors.count(bd.binding) != 0) {
                ICD_ERROR("vkCreateGraphicsPipelines: binding %u is "
                          "vertex-rate but declares a divisor description",
                          bd.binding);
                vertex_state_ok = false;
                break;
            }
        }
        for (uint32_t a = 0; vertex_state_ok &&
                             a < vis.vertexAttributeDescriptionCount; ++a) {
            const VkVertexInputAttributeDescription& ad =
                vis.pVertexAttributeDescriptions[a];
            if (ad.location >= 16) {
                ICD_ERROR("vkCreateGraphicsPipelines: attribute location %u is "
                          "outside the 0..15 subset",
                          ad.location);
                vertex_state_ok = false;
                break;
            }
            for (uint32_t prev = 0; prev < a; ++prev) {
                if (vis.pVertexAttributeDescriptions[prev].location ==
                    ad.location) {
                    ICD_ERROR("vkCreateGraphicsPipelines: duplicate vertex "
                              "attribute location %u",
                              ad.location);
                    vertex_state_ok = false;
                    break;
                }
            }
            if (!vertex_state_ok) break;
            uint32_t comps = vertex_format_components(ad.format);
            const VkVertexInputBindingDescription* bd = nullptr;
            for (uint32_t b = 0; b < vis.vertexBindingDescriptionCount; ++b)
                if (vis.pVertexBindingDescriptions[b].binding == ad.binding)
                    bd = &vis.pVertexBindingDescriptions[b];
            if (!bd) {
                ICD_ERROR("vkCreateGraphicsPipelines: attribute location %u "
                          "refers to missing binding %u",
                          ad.location, ad.binding);
                vertex_state_ok = false;
                break;
            }
            if (comps == 0) {
                ICD_ERROR("vkCreateGraphicsPipelines: attribute location %u "
                          "format %d is not supported (32-bit float/uint/sint "
                          "vertex formats only)",
                          ad.location, static_cast<int>(ad.format));
                vertex_state_ok = false;
                break;
            }
            // Static vertex attribute offsets may extend past the binding
            // stride (Vulkan only rejects that under an unenabled portability
            // subset); fetch bounds are checked per draw against the bound
            // buffer.
        }
        }  // !dyn_vertex_input
        if (!vertex_state_ok) {
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        const VkPipelineInputAssemblyStateCreateInfo& ias =
            *ci.pInputAssemblyState;
        if (!dyn_topology &&
            ias.topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST &&
            ias.topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP &&
            ias.topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN &&
            ias.topology != VK_PRIMITIVE_TOPOLOGY_POINT_LIST &&
            ias.topology != VK_PRIMITIVE_TOPOLOGY_LINE_LIST &&
            ias.topology != VK_PRIMITIVE_TOPOLOGY_LINE_STRIP &&
            ias.topology !=
                VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY &&
            ias.topology !=
                VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY &&
            ias.topology !=
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY &&
            ias.topology !=
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY) {
            ICD_ERROR("vkCreateGraphicsPipelines: only TRIANGLE_LIST, "
                      "TRIANGLE_STRIP, TRIANGLE_FAN, POINT_LIST, LINE_LIST, "
                      "LINE_STRIP and the four adjacency topologies are "
                      "supported (topology %d)",
                      static_cast<int>(ias.topology));
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        // Primitive restart is always available on strip/fan topologies.
        // List topologies (including adjacency lists) additionally require
        // the VK_EXT_primitive_topology_list_restart
        // primitiveTopologyListRestart feature enabled at device creation;
        // patch list stays outside the supported topology whitelist above.
        const bool strip_topology =
            ias.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
            ias.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ||
            ias.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
            ias.topology ==
                VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ||
            ias.topology ==
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
        const bool list_restart_ok =
            list_restart_topology(ias.topology) && d &&
            d->primitive_topology_list_restart;
        if (!dyn_topology && !dyn_primitive_restart &&
            ias.primitiveRestartEnable != VK_FALSE && !strip_topology &&
            !list_restart_ok) {
            if (list_restart_topology(ias.topology)) {
                ICD_ERROR("vkCreateGraphicsPipelines: primitive restart on "
                          "list topology %d requires the "
                          "primitiveTopologyListRestart feature from "
                          "VK_EXT_primitive_topology_list_restart",
                          static_cast<int>(ias.topology));
            } else {
                ICD_ERROR("vkCreateGraphicsPipelines: primitive restart "
                          "requires a strip topology or a supported list "
                          "topology (topology %d)",
                          static_cast<int>(ias.topology));
            }
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        const VkPipelineViewportStateCreateInfo vps_default{};
        const VkPipelineViewportStateCreateInfo& vps =
            viewport_state_ci ? *viewport_state_ci : vps_default;
        // Viewport-state pNext chain: VkPipelineViewportDepthClipControl
        // CreateInfoEXT (VK_EXT_depth_clip_control) and
        // VkPipelineViewportDepthClampControlCreateInfoEXT
        // (VK_EXT_depth_clamp_control).  Duplicate/unknown structures and
        // disabled extension/feature forms reject loudly.
        bool viewport_pnext_ok = true;
        VkResult viewport_pnext_result = VK_ERROR_INITIALIZATION_FAILED;
        if (viewport_state_ci &&
            viewport_state_ci->sType ==
                VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO) {
            bool depth_clip_seen = false;
            bool depth_clamp_seen = false;
            for (const VkBaseInStructure* s =
                     reinterpret_cast<const VkBaseInStructure*>(
                         viewport_state_ci->pNext);
                 s; s = s->pNext) {
                if (s->sType ==
                    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT) {
                    const auto* dc = reinterpret_cast<
                        const VkPipelineViewportDepthClipControlCreateInfoEXT*>(
                        s);
                    if (depth_clip_seen) {
                        ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                                  "VkPipelineViewportDepthClipControlCreate"
                                  "InfoEXT in pNext");
                        viewport_pnext_ok = false;
                        viewport_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                    if (dc->negativeOneToOne != VK_FALSE &&
                        dc->negativeOneToOne != VK_TRUE) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "negativeOneToOne must be a boolean value");
                        viewport_pnext_ok = false;
                        viewport_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                    if (!d || d->enabled_extensions.count(
                                  "VK_EXT_depth_clip_control") == 0) {
                        ICD_ERROR("vkCreateGraphicsPipelines: "
                                  "VkPipelineViewportDepthClipControlCreate"
                                  "InfoEXT requires the "
                                  "VK_EXT_depth_clip_control extension to be "
                                  "enabled");
                        viewport_pnext_ok = false;
                        viewport_pnext_result =
                            VK_ERROR_FEATURE_NOT_PRESENT;
                        break;
                    }
                    if (dc->negativeOneToOne) {
                        if (!d->depth_clip_control) {
                            ICD_ERROR("vkCreateGraphicsPipelines: "
                                      "negativeOneToOne requires the "
                                      "depthClipControl feature to be "
                                      "enabled");
                            viewport_pnext_ok = false;
                            viewport_pnext_result =
                                VK_ERROR_FEATURE_NOT_PRESENT;
                            break;
                        }
                        pipeline_negative_one_to_one = true;
                    }
                    depth_clip_seen = true;
                    continue;
                }
                if (s->sType !=
                    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT) {
                    ICD_ERROR("vkCreateGraphicsPipelines: unsupported "
                              "viewport state pNext structure sType %u",
                              static_cast<unsigned>(s->sType));
                    viewport_pnext_ok = false;
                    viewport_pnext_result = VK_ERROR_FEATURE_NOT_PRESENT;
                    break;
                }
                const auto* dcc = reinterpret_cast<
                    const VkPipelineViewportDepthClampControlCreateInfoEXT*>(
                    s);
                if (depth_clamp_seen) {
                    ICD_ERROR("vkCreateGraphicsPipelines: duplicate "
                              "VkPipelineViewportDepthClampControlCreateInfo"
                              "EXT in pNext");
                    viewport_pnext_ok = false;
                    viewport_pnext_result = VK_ERROR_INITIALIZATION_FAILED;
                    break;
                }
                if (!d || d->enabled_extensions.count(
                              "VK_EXT_depth_clamp_control") == 0) {
                    ICD_ERROR("vkCreateGraphicsPipelines: "
                              "VkPipelineViewportDepthClampControlCreateInfo"
                              "EXT requires the VK_EXT_depth_clamp_control "
                              "extension to be enabled");
                    viewport_pnext_ok = false;
                    viewport_pnext_result = VK_ERROR_FEATURE_NOT_PRESENT;
                    break;
                }
                if (dcc->depthClampMode !=
                        VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT &&
                    dcc->depthClampMode !=
                        VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT) {
                    ICD_ERROR("vkCreateGraphicsPipelines: invalid "
                              "depthClampMode %d",
                              static_cast<int>(dcc->depthClampMode));
                    viewport_pnext_ok = false;
                    viewport_pnext_result = VK_ERROR_INITIALIZATION_FAILED;
                    break;
                }
                if (dcc->depthClampMode ==
                        VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT &&
                    !d->depth_clamp_control) {
                    ICD_ERROR("vkCreateGraphicsPipelines: "
                              "VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT "
                              "requires the depthClampControl feature to be "
                              "enabled");
                    viewport_pnext_ok = false;
                    viewport_pnext_result = VK_ERROR_FEATURE_NOT_PRESENT;
                    break;
                }
                if (dcc->pDepthClampRange) {
                    if (!validate_depth_clamp_range(
                            d, *dcc->pDepthClampRange,
                            "vkCreateGraphicsPipelines")) {
                        viewport_pnext_ok = false;
                        viewport_pnext_result =
                            VK_ERROR_INITIALIZATION_FAILED;
                        break;
                    }
                } else if (!dyn_depth_clamp_range &&
                           dcc->depthClampMode ==
                               VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT) {
                    // VUID-VkPipelineViewportDepthClampControlCreateInfoEXT-
                    // pDepthClampRange-09646.
                    ICD_ERROR("vkCreateGraphicsPipelines: "
                              "VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT "
                              "requires pDepthClampRange unless "
                              "VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT is "
                              "enabled");
                    viewport_pnext_ok = false;
                    viewport_pnext_result = VK_ERROR_INITIALIZATION_FAILED;
                    break;
                }
                pipeline_depth_clamp_mode = dcc->depthClampMode;
                if (dcc->depthClampMode ==
                        VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT &&
                    dcc->pDepthClampRange) {
                    pipeline_depth_clamp_range = *dcc->pDepthClampRange;
                }
                depth_clamp_seen = true;
            }
        }
        if (!viewport_pnext_ok ||
            (viewport_state_ci &&
             vps.sType !=
                 VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO)) {
            if (viewport_state_ci &&
                vps.sType !=
                    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO) {
                ICD_ERROR("vkCreateGraphicsPipelines: invalid viewport state "
                          "sType");
                overall = VK_ERROR_INITIALIZATION_FAILED;
            } else {
                overall = viewport_pnext_result;
            }
            continue;
        }
        const uint32_t pipeline_viewport_count =
            viewport_state_ci ? vps.viewportCount : 0u;
        const uint32_t pipeline_scissor_count =
            viewport_state_ci ? vps.scissorCount : 0u;
        // Per VUID-VkPipelineViewportStateCreateInfo-viewport/scissorCount-
        // 04135/04136, a dynamic count form requires the static count to be 0.
        // Keep accepting matching nonzero counts for compatibility with the
        // existing bounded pipelines, while also supporting the spec-required
        // zero count.  The two counts only need to match when neither count is
        // dynamic (VUID 04134).
        const bool viewport_count_ok =
            !viewport_state_ci ||
            (dyn_viewport_count ? pipeline_viewport_count <= 16
                                : (pipeline_viewport_count >= 1 &&
                                   pipeline_viewport_count <= 16));
        const bool scissor_count_ok =
            !viewport_state_ci ||
            (dyn_scissor_count ? pipeline_scissor_count <= 16
                               : (pipeline_scissor_count >= 1 &&
                                  pipeline_scissor_count <= 16));
        const bool counts_match_ok =
            !viewport_state_ci || dyn_viewport_count || dyn_scissor_count ||
            pipeline_viewport_count == pipeline_scissor_count;
        if (!viewport_count_ok || !scissor_count_ok || !counts_match_ok ||
            (viewport_state_ci && !dyn_viewport && !dyn_viewport_count &&
             !vps.pViewports) ||
            (viewport_state_ci && !dyn_scissor && !dyn_scissor_count &&
             !vps.pScissors)) {
            ICD_ERROR("vkCreateGraphicsPipelines: 1..16 viewports/scissors "
                      "are required (got %u/%u, dynamic count viewport=%d "
                      "scissor=%d)",
                      pipeline_viewport_count, pipeline_scissor_count,
                      dyn_viewport_count ? 1 : 0,
                      dyn_scissor_count ? 1 : 0);
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if ((pipeline_viewport_count > 1 || pipeline_scissor_count > 1) &&
            !d->multi_viewport) {
            ICD_ERROR("vkCreateGraphicsPipelines: multiple viewports/scissors "
                      "require the multiViewport feature to be enabled");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        const uint32_t viewport_slots =
            std::max<uint32_t>(pipeline_viewport_count, 1u);
        const uint32_t scissor_slots =
            std::max<uint32_t>(pipeline_scissor_count, 1u);
        std::vector<VkViewport> static_viewports(viewport_slots,
                                                 VkViewport{0.0f, 0.0f,
                                                            1.0f, 1.0f,
                                                            0.0f, 1.0f});
        std::vector<VkRect2D> static_scissors(scissor_slots,
                                              VkRect2D{{0, 0}, {1, 1}});
        bool viewport_ok = true;
        if (viewport_state_ci && !dyn_viewport && !dyn_viewport_count) {
            for (uint32_t i = 0; i < pipeline_viewport_count; ++i) {
                const VkViewport& v = vps.pViewports[i];
                if (!validate_viewport_values(
                        d, v, "vkCreateGraphicsPipelines", i)) {
                    viewport_ok = false;
                    break;
                }
                static_viewports[i] = v;
            }
        }
        if (viewport_ok && viewport_state_ci && !dyn_scissor &&
            !dyn_scissor_count) {
            for (uint32_t i = 0; i < pipeline_scissor_count; ++i) {
                const VkRect2D& r = vps.pScissors[i];
                if (r.offset.x < 0 || r.offset.y < 0) {
                    ICD_ERROR("vkCreateGraphicsPipelines: scissor %u offset "
                              "must be non-negative", i);
                    viewport_ok = false;
                    break;
                }
                static_scissors[i] = r;
            }
        }
        if (!viewport_ok) {
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        VkViewport vp = static_viewports.empty()
                            ? VkViewport{0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f}
                            : static_viewports[0];
        VkRect2D sc = static_scissors.empty()
                          ? VkRect2D{{0, 0}, {1, 1}}
                          : static_scissors[0];
        const VkPipelineRasterizationStateCreateInfo& rs =
            *ci.pRasterizationState;
        const VkCullModeFlags cull = dyn_cull_mode
            ? static_cast<VkCullModeFlags>(VK_CULL_MODE_NONE)
            : rs.cullMode;
        const bool static_depth_bias_active =
            !dyn_depth_bias && (rs.depthBiasEnable != VK_FALSE ||
                                dyn_depth_bias_enable);
        const bool bias_valid =
            !static_depth_bias_active ||
            (std::isfinite(rs.depthBiasConstantFactor) &&
             std::isfinite(rs.depthBiasClamp) && rs.depthBiasClamp >= 0.0f &&
             std::isfinite(rs.depthBiasSlopeFactor));
        const bool bias_slope_topology_ok =
            !(static_depth_bias_active && !dyn_topology &&
              rs.depthBiasSlopeFactor != 0.0f &&
              (ias.topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ||
               ias.topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
               ias.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
               ias.topology ==
                   VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
               ias.topology ==
                   VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY));
        const bool bias_effective =
            rs.depthBiasConstantFactor != 0.0f ||
            rs.depthBiasSlopeFactor != 0.0f;
        const bool bias_s8_ok =
            !(static_depth_bias_active && !pipeline_has_depth &&
              pipeline_stencil_format == VK_FORMAT_S8_UINT && bias_effective);
        if (!bias_valid || !bias_slope_topology_ok || !bias_s8_ok ||
            (!dyn_depth_bias && rs.depthBiasClamp != 0.0f &&
             !d->depth_bias_clamp) ||
            (!dyn_depth_clamp && rs.depthClampEnable != VK_FALSE &&
             !d->depth_clamp) ||
            (!dyn_polygon_mode && rs.polygonMode != VK_POLYGON_MODE_FILL &&
             !d->fill_mode_non_solid) ||
            (!dyn_polygon_mode && rs.polygonMode != VK_POLYGON_MODE_FILL &&
             rs.polygonMode != VK_POLYGON_MODE_LINE &&
             rs.polygonMode != VK_POLYGON_MODE_POINT) ||
            (!dyn_cull_mode &&
             (cull & ~(VK_CULL_MODE_FRONT_BIT | VK_CULL_MODE_BACK_BIT)) != 0) ||
            (!dyn_front_face &&
             (rs.frontFace != VK_FRONT_FACE_COUNTER_CLOCKWISE &&
              rs.frontFace != VK_FRONT_FACE_CLOCKWISE)) ||
            (dyn_provoking_vertex_mode &&
             (!d || !d->enabled_extensions.count(
                        "VK_EXT_extended_dynamic_state3") ||
              !d->eds3_provoking_vertex_mode))) {
            ICD_ERROR("vkCreateGraphicsPipelines: rasterization state is "
                      "invalid or requires an unenabled feature (polygon mode "
                      "FILL/LINE/POINT needs fillModeNonSolid, non-zero "
                      "depthBiasClamp needs depthBiasClamp, depthClampEnable "
                      "needs depthClamp, non-zero depthBiasSlopeFactor is "
                      "bounded to triangle topology)");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (!dyn_line_width && !std::isfinite(rs.lineWidth)) {
            ICD_ERROR("vkCreateGraphicsPipelines: lineWidth must be finite "
                      "(got %f)",
                      static_cast<double>(rs.lineWidth));
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        // The advertised lineWidthRange is [1.0, 8.0] and granularity is
        // 1/16 pixel.  Vulkan's nearest-supported-width rule clamps finite
        // values outside that range (including 0 or negative widths, which
        // some CTS pipelines leave zero-initialized because lineWidth is
        // only meaningful for line topologies) instead of rejecting them.
        uint32_t line_width_fixed = 65536u;
        if (!dyn_line_width) {
            const double clamped = std::clamp(
                static_cast<double>(rs.lineWidth), 1.0, 8.0);
            const double lw_scaled = clamped * 65536.0;
            line_width_fixed = static_cast<uint32_t>(
                std::llround(lw_scaled / 4096.0) * 4096.0);
            if (line_width_fixed < 65536u) line_width_fixed = 65536u;
            if (line_width_fixed > (8u << 16)) line_width_fixed = 8u << 16;
        }
        VkPipelineMultisampleStateCreateInfo ms_default{};
        ms_default.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        const VkPipelineMultisampleStateCreateInfo& ms =
            multisample_state_ci ? *multisample_state_ci : ms_default;
        const VkSampleCountFlagBits pipeline_samples = ms.rasterizationSamples;
        const bool non_triangle_topology =
            ias.topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ||
            ias.topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
            ias.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
            ias.topology ==
                VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
            ias.topology ==
                VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
        if (!dyn_topology && non_triangle_topology && !dyn_cull_mode &&
            cull != VK_CULL_MODE_NONE) {
            ICD_ERROR("vkCreateGraphicsPipelines: front/back culling does "
                      "not apply to point/line topologies");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (!dyn_topology && non_triangle_topology &&
            pipeline_samples != VK_SAMPLE_COUNT_1_BIT) {
            ICD_ERROR("vkCreateGraphicsPipelines: point/line rasterization "
                      "supports 1x only (got %d samples)",
                      static_cast<int>(pipeline_samples));
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (pipeline_samples != VK_SAMPLE_COUNT_1_BIT &&
            pipeline_samples != VK_SAMPLE_COUNT_4_BIT &&
            pipeline_samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCreateGraphicsPipelines: rasterizationSamples %d is "
                      "outside the 1x/4x/8x subset",
                      static_cast<int>(pipeline_samples));
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        const bool subpass_has_attachments =
            !dynamic_pipeline &&
            (subpass_active_colors > 0 ||
             rp->subpasses[pipeline_subpass].has_depth);
        if (!dynamic_pipeline && subpass_has_attachments &&
            pipeline_samples != rp->subpasses[pipeline_subpass].samples) {
            ICD_ERROR("vkCreateGraphicsPipelines: rasterizationSamples %d "
                      "does not match the subpass sample count %d",
                      static_cast<int>(pipeline_samples),
                      static_cast<int>(
                          rp->subpasses[pipeline_subpass].samples));
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (pipeline_samples != VK_SAMPLE_COUNT_1_BIT) {
            bool msaa_formats_ok = true;
            for (uint32_t c = 0; c < pipeline_color_formats.size(); ++c) {
                if (pipeline_color_formats[c] == VK_FORMAT_UNDEFINED)
                    continue;
                if (!is_color_attachment_format(
                        pipeline_color_formats[c]) ||
                    is_narrow_color_attachment_format(
                        pipeline_color_formats[c]) ||
                    (is_rgba32f_image_format(pipeline_color_formats[c]) &&
                     pipeline_samples != VK_SAMPLE_COUNT_4_BIT &&
                     pipeline_samples != VK_SAMPLE_COUNT_8_BIT) ||
                    (c > 0 &&
                     (pipeline_color_formats[c] ==
                          VK_FORMAT_R16G16B16A16_UNORM ||
                      format_bytes_per_pixel(pipeline_color_formats[c]) > 4))) {
                    ICD_ERROR("vkCreateGraphicsPipelines: MSAA colour "
                              "attachment %u format %d is not supported "
                              "(1.1 mandatory formats with 8/16-byte "
                              "targets at attachment 0; narrow R8/R8G8 are "
                              "1x only)", c,
                              static_cast<int>(pipeline_color_formats[c]));
                    overall = VK_ERROR_FORMAT_NOT_SUPPORTED;
                    msaa_formats_ok = false;
                    break;
                }
            }
            if (!msaa_formats_ok) continue;
            if (pipeline_has_depth &&
                pipeline_depth_format != VK_FORMAT_D32_SFLOAT &&
                !is_stencil_image_format(pipeline_depth_format)) {
                ICD_ERROR("vkCreateGraphicsPipelines: MSAA depth format %d "
                          "is not supported",
                          static_cast<int>(pipeline_depth_format));
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        // G6.5: the RTL path implements fixed-pattern 4x/8x for the same
        // RGBA8 colour / D32 depth attachments as the host reference. The
        // format combination is checked when the draw runs (the pipeline
        // object does not retain the render-pass attachment formats).

        const bool static_alpha_to_coverage =
            !dyn_alpha_to_coverage && ms.alphaToCoverageEnable != VK_FALSE;
        const bool static_alpha_to_one =
            !dyn_alpha_to_one && ms.alphaToOneEnable != VK_FALSE;
        if (static_alpha_to_coverage || static_alpha_to_one) {
            // G6.5h: alpha-to-coverage/alpha-to-one are defined only for the
            // bounded 4x/8x MSAA path; 1x (and any other count) is rejected
            // loudly rather than silently ignored.  Dynamic EDS3 alpha states
            // validate the effective value at draw time.
            if (pipeline_samples != VK_SAMPLE_COUNT_4_BIT &&
                pipeline_samples != VK_SAMPLE_COUNT_8_BIT) {
                ICD_ERROR("vkCreateGraphicsPipelines: alpha-to-coverage and "
                          "alpha-to-one require 4x or 8x MSAA (got %d "
                          "samples)",
                          static_cast<int>(pipeline_samples));
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            if (pipeline_color_formats.empty()) {
                ICD_ERROR("vkCreateGraphicsPipelines: alpha-to-coverage and "
                          "alpha-to-one require a colour attachment (target "
                          "0 alpha drives coverage)");
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        if (ms.sampleShadingEnable != VK_FALSE) {
            // G6.5 fractional sample-rate shading: minSampleShading must be
            // finite and in (0, 1].  The number of samples shaded per covered
            // pixel is max(1, ceil(minSampleShading * rasterizationSamples)),
            // selecting the lowest N covered sample ids.
            if (!(ms.minSampleShading > 0.0f) ||
                ms.minSampleShading > 1.0f) {
                ICD_ERROR("vkCreateGraphicsPipelines: sample shading requires "
                          "minSampleShading in (0, 1] (got %f)",
                          static_cast<double>(ms.minSampleShading));
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            if (pipeline_samples == VK_SAMPLE_COUNT_1_BIT) {
                // One sample per pixel is identical to ordinary 1x shading;
                // keep the feature path but no per-sample launch is needed.
            }
        }
        if (depth_stencil_state_ci) {
            const VkPipelineDepthStencilStateCreateInfo& ds =
                *depth_stencil_state_ci;
            if (ds.depthBoundsTestEnable != VK_FALSE &&
                !dyn_depth_bounds_test) {
                const bool unrestricted =
                    depth_range_unrestricted_enabled(d);
                if (!pipeline_has_depth ||
                    (!dyn_depth_bounds &&
                     (!std::isfinite(ds.minDepthBounds) ||
                      !std::isfinite(ds.maxDepthBounds) ||
                      ds.minDepthBounds > ds.maxDepthBounds ||
                      (!unrestricted &&
                       (ds.minDepthBounds < 0.0f ||
                        ds.maxDepthBounds > 1.0f))))) {
                    // VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-02510
                    // (0..1 unless VK_EXT_depth_range_unrestricted) and
                    // VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-10913
                    // (minDepthBounds <= maxDepthBounds).
                    ICD_ERROR("vkCreateGraphicsPipelines: depth bounds need a "
                              "depth attachment and finite min <= max%s",
                              unrestricted ? "" : " in [0,1]");
                    overall = VK_ERROR_INITIALIZATION_FAILED;
                    continue;
                }
            }
            const bool pipeline_stencil_capable =
                is_stencil_image_format(pipeline_depth_format) ||
                is_stencil_image_format(pipeline_stencil_format);
            if (ds.stencilTestEnable != VK_FALSE &&
                !dyn_stencil_test && pipeline_stencil_capable) {
                // Stencil state on attachments without a stencil aspect is
                // ignored by the fragment operations; only stencil-capable
                // attachments are constrained by the bounded one-state RTL
                // ROP path.
                {
                    // G6.5b: per-sample stencil is supported at 4x/8x on
                    // D24S8/D32S8 attachments with the same front=back state.
                    const VkStencilOpState& f = ds.front;
                    const VkStencilOpState& b = ds.back;
                    if (f.failOp != b.failOp || f.passOp != b.passOp ||
                        f.depthFailOp != b.depthFailOp ||
                        f.compareOp != b.compareOp ||
                        f.compareMask != b.compareMask ||
                        f.writeMask != b.writeMask ||
                        f.reference != b.reference) {
                        ICD_ERROR("vkCreateGraphicsPipelines: the RTL ROP has "
                                  "one stencil state; front and back must "
                                  "match");
                        overall = VK_ERROR_FEATURE_NOT_PRESENT;
                        continue;
                    }
                    if (f.compareOp < VK_COMPARE_OP_NEVER ||
                        f.compareOp > VK_COMPARE_OP_ALWAYS ||
                        f.failOp > VK_STENCIL_OP_DECREMENT_AND_WRAP ||
                        f.passOp > VK_STENCIL_OP_DECREMENT_AND_WRAP ||
                        f.depthFailOp > VK_STENCIL_OP_DECREMENT_AND_WRAP) {
                        ICD_ERROR("vkCreateGraphicsPipelines: invalid stencil "
                                  "compare/op state");
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        continue;
                    }
                }
            }
            // Static stencil fields that are not overridden dynamically are
            // still effective whenever stencil testing can be enabled (either
            // statically or through VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE).
            if ((ds.stencilTestEnable != VK_FALSE || dyn_stencil_test) &&
                pipeline_stencil_capable) {
                const VkStencilOpState& f = ds.front;
                const VkStencilOpState& b = ds.back;
                if (!dyn_stencil_ops) {
                    if (f.failOp != b.failOp || f.passOp != b.passOp ||
                        f.depthFailOp != b.depthFailOp ||
                        f.compareOp != b.compareOp) {
                        ICD_ERROR("vkCreateGraphicsPipelines: the RTL ROP has "
                                  "one stencil state; static front and back "
                                  "ops/compareOp must match");
                        overall = VK_ERROR_FEATURE_NOT_PRESENT;
                        continue;
                    }
                    if (f.compareOp < VK_COMPARE_OP_NEVER ||
                        f.compareOp > VK_COMPARE_OP_ALWAYS ||
                        f.failOp > VK_STENCIL_OP_DECREMENT_AND_WRAP ||
                        f.passOp > VK_STENCIL_OP_DECREMENT_AND_WRAP ||
                        f.depthFailOp > VK_STENCIL_OP_DECREMENT_AND_WRAP) {
                        ICD_ERROR("vkCreateGraphicsPipelines: invalid static "
                                  "stencil compare/op state");
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        continue;
                    }
                }
                if (!dyn_stencil_compare_mask &&
                    f.compareMask != b.compareMask) {
                    ICD_ERROR("vkCreateGraphicsPipelines: the RTL ROP has one "
                              "stencil state; static front and back "
                              "compareMask must match");
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
                if (!dyn_stencil_write_mask &&
                    f.writeMask != b.writeMask) {
                    ICD_ERROR("vkCreateGraphicsPipelines: the RTL ROP has one "
                              "stencil state; static front and back "
                              "writeMask must match");
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
                if (!dyn_stencil_reference &&
                    f.reference != b.reference) {
                    ICD_ERROR("vkCreateGraphicsPipelines: the RTL ROP has one "
                              "stencil state; static front and back reference "
                              "must match");
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
            }
            const bool depth_used =
                !dyn_depth_test && !dyn_depth_write &&
                (ds.depthTestEnable != VK_FALSE ||
                 ds.depthWriteEnable != VK_FALSE);
            if (!dyn_depth_compare &&
                (ds.depthTestEnable != VK_FALSE || dyn_depth_test) &&
                (ds.depthCompareOp < VK_COMPARE_OP_NEVER ||
                 ds.depthCompareOp > VK_COMPARE_OP_ALWAYS)) {
                ICD_ERROR("vkCreateGraphicsPipelines: invalid depthCompareOp "
                          "%d",
                          static_cast<int>(ds.depthCompareOp));
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            // Vulkan allows depth test/write state on a pipeline whose
            // render pass has no depth attachment; those tests and writes
            // are simply skipped at draw time (same for stencil below).
            (void)depth_used;
        }
        const bool uses_color_attachments =
            dynamic_pipeline ? !pipeline_color_formats.empty()
                             : subpass_active_colors > 0;
        bool pipeline_uses_dual_source = false;
        VkPipelineColorBlendStateCreateInfo cbs{};
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        std::vector<uint32_t> blend_modes;
        std::vector<bool> blend_generic;
        std::vector<bool> color_write_enables;
        if (uses_color_attachments) {
            if (!color_blend_state_ci) {
                ICD_ERROR("vkCreateGraphicsPipelines: pColorBlendState is "
                          "required when the subpass uses colour attachments");
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            cbs = *color_blend_state_ci;
            if (cbs.attachmentCount < 1 || cbs.attachmentCount > 4 ||
                !cbs.pAttachments) {
                ICD_ERROR("vkCreateGraphicsPipelines: 1..4 colour blend "
                          "attachments are required (got %u)",
                          cbs.attachmentCount);
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            if (!dynamic_pipeline &&
                cbs.attachmentCount != subpass_declared_colors) {
                ICD_ERROR("vkCreateGraphicsPipelines: pColorBlendState "
                          "attachmentCount %u does not match the subpass "
                          "colourAttachmentCount %u",
                          cbs.attachmentCount, subpass_declared_colors);
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            const VkPipelineColorWriteCreateInfoEXT* color_write_info = nullptr;
            if (cbs.pNext) {
                const auto* b = reinterpret_cast<const VkBaseInStructure*>(
                    cbs.pNext);
                if (b->sType !=
                    VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT) {
                    ICD_ERROR("vkCreateGraphicsPipelines: unsupported colour "
                              "blend pNext structure sType %u",
                              static_cast<unsigned>(b->sType));
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
                color_write_info =
                    reinterpret_cast<const VkPipelineColorWriteCreateInfoEXT*>(
                        b);
                if (color_write_info->attachmentCount != cbs.attachmentCount) {
                    ICD_ERROR("vkCreateGraphicsPipelines: VkPipelineColorWrite"
                              "CreateInfoEXT attachmentCount %u must match "
                              "the colour blend attachmentCount %u",
                              color_write_info->attachmentCount,
                              cbs.attachmentCount);
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    continue;
                }
                if (color_write_info->attachmentCount != 0 &&
                    !color_write_info->pColorWriteEnables) {
                    ICD_ERROR("vkCreateGraphicsPipelines: VkPipelineColorWrite"
                              "CreateInfoEXT has a null pColorWriteEnables "
                              "array");
                    overall = VK_ERROR_INITIALIZATION_FAILED;
                    continue;
                }
            }
            color_write_enables.assign(cbs.attachmentCount, true);
            if (color_write_info) {
                for (uint32_t i = 0; i < cbs.attachmentCount; ++i)
                    color_write_enables[i] =
                        color_write_info->pColorWriteEnables[i] != VK_FALSE;
            }
            if (!dyn_logic_op && !dyn_logic_op_enable &&
                cbs.logicOpEnable != VK_FALSE &&
                (cbs.logicOp < VK_LOGIC_OP_CLEAR ||
                 cbs.logicOp > VK_LOGIC_OP_SET)) {
                ICD_ERROR("vkCreateGraphicsPipelines: logicOp %d is invalid",
                          static_cast<int>(cbs.logicOp));
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            if (!dyn_logic_op && cbs.logicOpEnable != VK_FALSE &&
                !d->logic_op) {
                ICD_ERROR("vkCreateGraphicsPipelines: logicOpEnable requires "
                          "the logicOp feature to be enabled");
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            if (dyn_logic_op_enable && !dyn_logic_op &&
                (cbs.logicOp < VK_LOGIC_OP_CLEAR ||
                 cbs.logicOp > VK_LOGIC_OP_SET)) {
                // Static logicOp is still used when dynamic logicOpEnable is
                // turned on; validate it whenever it can become effective.
                ICD_ERROR("vkCreateGraphicsPipelines: static logicOp %d is "
                          "invalid for dynamic logicOpEnable",
                          static_cast<int>(cbs.logicOp));
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
            blend_modes.assign(cbs.attachmentCount, 0);
            blend_generic.assign(cbs.attachmentCount, false);
            bool blend_ok = true;
            bool uses_src1 = false;
            for (uint32_t i = 0; i < cbs.attachmentCount; ++i) {
                const VkPipelineColorBlendAttachmentState& ba =
                    cbs.pAttachments[i];
                if (!dyn_color_write_mask &&
                    (ba.colorWriteMask & ~0xFu) != 0) {
                    ICD_ERROR("vkCreateGraphicsPipelines: colour attachment %u "
                              "write mask 0x%x has bits outside R/G/B/A",
                              i, static_cast<unsigned>(ba.colorWriteMask));
                    blend_ok = false;
                    break;
                }
                if (i > 0 && !d->independent_blend &&
                    std::memcmp(&ba, &cbs.pAttachments[0], sizeof ba) != 0) {
                    ICD_ERROR("vkCreateGraphicsPipelines: colour attachment %u "
                              "differs from attachment 0 but the "
                              "independentBlend feature is not enabled", i);
                    blend_ok = false;
                    break;
                }
                const bool static_logic_enable =
                    !dyn_logic_op_enable &&
                    cbs.logicOpEnable != VK_FALSE;
                const bool static_blend_enable =
                    !dyn_color_blend_enable &&
                    ba.blendEnable != VK_FALSE;
                // R8/R8G8 are now mandatory Vulkan 1.1 colour formats and
                // support blending/logicOp in the generic host ROP path.
                if (static_logic_enable && static_blend_enable) {
                    ICD_ERROR("vkCreateGraphicsPipelines: logicOpEnable "
                              "requires blendEnable VK_FALSE on attachment %u",
                              i);
                    blend_ok = false;
                    break;
                }
                const bool static_equation_active =
                    !dyn_color_blend_equation &&
                    (ba.blendEnable != VK_FALSE || dyn_color_blend_enable);
                if (static_equation_active) {
                    if (!valid_blend_factor(ba.srcColorBlendFactor) ||
                        !valid_blend_factor(ba.dstColorBlendFactor) ||
                        !valid_blend_factor(ba.srcAlphaBlendFactor) ||
                        !valid_blend_factor(ba.dstAlphaBlendFactor) ||
                        !valid_blend_op(ba.colorBlendOp) ||
                        !valid_blend_op(ba.alphaBlendOp)) {
                        ICD_ERROR("vkCreateGraphicsPipelines: colour "
                                  "attachment %u has an invalid blend "
                                  "factor/op enum", i);
                        overall = VK_ERROR_INITIALIZATION_FAILED;
                        blend_ok = false;
                        break;
                    }
                    if (dual_source_blend_factor(ba.srcColorBlendFactor) ||
                        dual_source_blend_factor(ba.dstColorBlendFactor) ||
                        dual_source_blend_factor(ba.srcAlphaBlendFactor) ||
                        dual_source_blend_factor(ba.dstAlphaBlendFactor)) {
                        if (!d->dual_src_blend) {
                            ICD_ERROR("vkCreateGraphicsPipelines: attachment "
                                      "%u uses dual-source blend factors but "
                                      "the dualSrcBlend feature is not "
                                      "enabled", i);
                            blend_ok = false;
                            break;
                        }
                        if (i != 0) {
                            ICD_ERROR("vkCreateGraphicsPipelines: dual-source "
                                      "blend factors are only valid on "
                                      "attachment 0 (maxFragmentDualSrc"
                                      "Attachments=1), got attachment %u",
                                      i);
                            blend_ok = false;
                            break;
                        }
                        uses_src1 = true;
                        if (!dyn_color_blend_enable)
                            pipeline_uses_dual_source = true;
                    }
                    // RGBA32F and the table colour formats support blending
                    // through the generic host ROP path (Vulkan 1.1 requires
                    // COLOR_ATTACHMENT_BLEND for RGBA32F).
                }
                if (!rtl_blend_mode(ba, &blend_modes[i])) {
                    blend_modes[i] = 0;
                    blend_generic[i] = true;
                }
            }
            if (uses_src1 && blend_ok) {
                bool float_dual = false;
                for (VkFormat f : pipeline_color_formats) {
                    if (f == VK_FORMAT_UNDEFINED) continue;
                    if (is_rgba32f_image_format(f) ||
                        aurora::fmt::is_sfloat_format(f))
                        float_dual = true;
                }
                if (float_dual) {
                    ICD_ERROR("vkCreateGraphicsPipelines: dual-source SRC1 "
                              "blend factors are not supported on "
                              "floating-point colour attachments (bounded "
                              "float blend factors are 0..14)");
                    blend_ok = false;
                }
            }
            if (!blend_ok) {
                overall = (overall == VK_SUCCESS)
                              ? VK_ERROR_FEATURE_NOT_PRESENT
                              : overall;
                continue;
            }
            (void)uses_src1;
            cba = cbs.pAttachments[0];
        } else if (color_blend_state_ci && subpass_declared_colors > 0) {
            // A subpass with zero declared colour attachments ignores colour
            // blend state (spec: colour blend state applies only when the
            // pipeline has colour attachments); a declared-but-UNUSED slot
            // keeps the attachmentCount/logicOp validation.
            const VkPipelineColorBlendStateCreateInfo* ps =
                color_blend_state_ci;
            if (ps->logicOpEnable != VK_FALSE ||
                ps->attachmentCount != subpass_declared_colors) {
                ICD_ERROR("vkCreateGraphicsPipelines: pColorBlendState for a "
                          "subpass with no active colour attachments must "
                          "have logicOpEnable false and attachmentCount %u "
                          "(got %u)",
                          subpass_declared_colors, ps->attachmentCount);
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }

        // Compile both stages through the SPIR-V -> AISA compiler.  The RTL
        // graphics path runs both stages as 32-thread blocks (the fragment
        // launch and the ROP share the rasterizer's fragment stream) and needs
        // the narrow-address codegen; the host reference keeps 64.
        aurora::CompileOptions opts;
        opts.graphics_block = d->backend->rtl_graphics() ? 32 : 64;
        opts.fragment_samples =
            pipeline_samples == VK_SAMPLE_COUNT_4_BIT
                ? 4u
                : (pipeline_samples == VK_SAMPLE_COUNT_8_BIT ? 8u : 1u);
        opts.narrow_addresses = d->backend->requires_narrow_addresses();
        opts.binding_offsets = layout->slot_offsets;
        collect_binding_counts(layout, &opts);
        const uint32_t layout_reserved_tex_slots =
            pipeline_layout_reserved_tex_slots(layout);
        opts.reserved_tex_slots = layout_reserved_tex_slots;
        apply_pipeline_robustness_options(d, robustness, &opts);
        opts.scalar_block_layout = d->scalar_block_layout;
        opts.uniform_buffer_standard_layout =
            d->uniform_buffer_standard_layout;
        opts.relaxed_block_layout = d->relaxed_block_layout_available;
        opts.shader_demote_to_helper_invocation =
            d->shader_demote_to_helper_invocation;
        opts.shader_terminate_invocation = d->shader_terminate_invocation;
        opts.shader_zero_initialize_workgroup_memory =
            d->shader_zero_initialize_workgroup_memory;
        opts.workgroup_memory_explicit_layout =
            d->workgroup_memory_explicit_layout;
        opts.workgroup_memory_explicit_layout_scalar_block_layout = true;
        auto compile_stage = [&](const VkPipelineShaderStageCreateInfo* st,
                                 aurora::CompileResult* out,
                                 VkResult* err_out,
                                 uint64_t* duration_ns) -> bool {
            aurora::CompileOptions stage_opts = opts;
            if (!collect_specialization_constants(
                    st->pSpecializationInfo, "vkCreateGraphicsPipelines",
                    &stage_opts.spec_constant_overrides)) {
                *err_out = VK_ERROR_FEATURE_NOT_PRESENT;
                return false;
            }
            const uint32_t* shader_code = nullptr;
            size_t shader_code_bytes = 0;
            if (st->module != VK_NULL_HANDLE) {
                VkShaderModule_T* m =
                    reinterpret_cast<VkShaderModule_T*>(st->module);
                if (!m || !is_obj(&m->h, ObjType::ShaderModule)) {
                    *err_out = VK_ERROR_INITIALIZATION_FAILED;
                    return false;
                }
                shader_code = m->code.data();
                shader_code_bytes = m->code.size() * 4;
            } else {
                const VkShaderModuleCreateInfo* smci =
                    find_stage_shader_module_create_info(st);
                if (!smci) {
                    *err_out = VK_ERROR_INITIALIZATION_FAILED;
                    return false;
                }
                shader_code = smci->pCode;
                shader_code_bytes = smci->codeSize;
            }
            stage_opts.entry_point_name = st->pName;
            stage_opts.execution_model =
                st->stage == VK_SHADER_STAGE_VERTEX_BIT ? 0 : 4;
            const auto compile_start = std::chrono::steady_clock::now();
            *out = compile_shader(
                reinterpret_cast<const uint8_t*>(shader_code),
                shader_code_bytes, stage_opts);
            const auto compile_end = std::chrono::steady_clock::now();
            *duration_ns = steady_elapsed_ns(compile_start, compile_end);
            if (!out->ok) {
                ICD_ERROR("graphics pipeline %s stage '%s' rejected: %s",
                          st->stage == VK_SHADER_STAGE_VERTEX_BIT
                              ? "vertex"
                              : "fragment",
                          st->pName, out->error.c_str());
                *err_out = VK_ERROR_INITIALIZATION_FAILED;
                return false;
            }
            return true;
        };
        aurora::CompileResult vcr, fcr;
        VkResult stage_err = VK_ERROR_INITIALIZATION_FAILED;
        if (!compile_stage(vs, &vcr, &stage_err,
                           &stage_durations_ns[vs_stage_index])) {
            overall = stage_err;
            continue;
        }
        if (has_fragment) {
            // Reserve the vertex stage's merged separate image/sampler TEX
            // descriptor slots before compiling the fragment stage so both
            // stages never write the same constant-bank table entry.
            for (const aurora::SampledImagePair& pair :
                 vcr.sampled_image_pairs) {
                if (pair.tex_descriptor_offset >=
                        aurora::abi::TEXTURE_DESCRIPTOR_TABLE &&
                    pair.tex_descriptor_offset <
                        aurora::abi::TEXTURE_DESCRIPTOR_TABLE +
                            aurora::abi::TEXTURE_DESCRIPTOR_MAX *
                                aurora::abi::TEXTURE_DESCRIPTOR_BYTES) {
                    const uint32_t slot =
                        (pair.tex_descriptor_offset -
                         aurora::abi::TEXTURE_DESCRIPTOR_TABLE) /
                        aurora::abi::TEXTURE_DESCRIPTOR_BYTES;
                    opts.reserved_tex_slots |= 1u << slot;
                }
            }
        }
        if (has_fragment &&
            !compile_stage(fs, &fcr, &stage_err,
                           &stage_durations_ns[fs_stage_index])) {
            overall = stage_err;
            continue;
        }
        {
            VkResult feature_error = VK_SUCCESS;
            if (!validate_vulkan12_shader_features(
                    d, vcr, "vkCreateGraphicsPipelines", "vertex",
                    vs->pName ? vs->pName : "", &feature_error) ||
                (has_fragment &&
                 !validate_vulkan12_shader_features(
                     d, fcr, "vkCreateGraphicsPipelines", "fragment",
                     fs->pName ? fs->pName : "", &feature_error))) {
                overall = feature_error;
                continue;
            }
        }
        if (vcr.uses_bda || (has_fragment && fcr.uses_bda)) {
            if (!d->buffer_device_address) {
                ICD_ERROR("graphics pipeline rejected: PhysicalStorageBuffer "
                          "requires the bufferDeviceAddress feature to be "
                          "enabled at device creation");
            } else {
                ICD_ERROR("graphics pipeline rejected: PhysicalStorageBuffer "
                          "(buffer device address) is implemented for compute "
                          "pipelines only in the bounded G5.xb slice");
            }
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        {
            auto check_vp = [&](const aurora::CompileResult& cr,
                                const char* stage) -> bool {
                if (cr.uses_variable_pointers && !d->variable_pointers) {
                    ICD_ERROR("vkCreateGraphicsPipelines: %s stage uses "
                              "VariablePointers (Workgroup pointer values) "
                              "but the variablePointers feature is not "
                              "enabled at device creation",
                              stage);
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    return false;
                }
                if (cr.uses_variable_pointers_storage_buffer &&
                    !d->variable_pointers_storage_buffer) {
                    ICD_ERROR("vkCreateGraphicsPipelines: %s stage uses "
                              "VariablePointersStorageBuffer (StorageBuffer "
                              "pointer values) but the "
                              "variablePointersStorageBuffer feature is not "
                              "enabled at device creation",
                              stage);
                    overall = VK_ERROR_FEATURE_NOT_PRESENT;
                    return false;
                }
                return true;
            };
            if (!check_vp(vcr, "vertex") ||
                (has_fragment && !check_vp(fcr, "fragment")))
                continue;
        }
        {
            const aurora_icd::Storage16EnabledFeatures enabled =
                storage16_enabled_features(d);
            std::string storage16_error;
            const char* failed_stage = nullptr;
            if (!aurora_icd::validate_storage16_pipeline_features(
                    enabled, vcr, "vertex", &storage16_error))
                failed_stage = "vertex";
            else if (has_fragment &&
                     !aurora_icd::validate_storage16_pipeline_features(
                         enabled, fcr, "fragment", &storage16_error))
                failed_stage = "fragment";
            if (failed_stage) {
                ICD_ERROR("vkCreateGraphicsPipelines: %s stage rejected: %s",
                          failed_stage, storage16_error.c_str());
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        if (vcr.graphics.stage != aurora::GraphicsInfo::Vertex) {
            ICD_ERROR("vkCreateGraphicsPipelines: vertex stage module is not a "
                      "Vertex SPIR-V entry point");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (has_fragment &&
            fcr.graphics.stage != aurora::GraphicsInfo::Fragment) {
            ICD_ERROR("vkCreateGraphicsPipelines: fragment stage module is not "
                      "a Fragment SPIR-V entry point");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (graphics_uses_16bit_stage_io(vcr.graphics) ||
            (has_fragment &&
             graphics_uses_16bit_stage_io(fcr.graphics))) {
            if (!d->storage_input_output_16) {
                ICD_ERROR("vkCreateGraphicsPipelines: shaders use 16-bit "
                          "graphics stage I/O but the storageInputOutput16 "
                          "feature is not enabled");
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            const bool need_f16 =
                graphics_uses_float16_stage_io(vcr.graphics) ||
                (has_fragment &&
                 graphics_uses_float16_stage_io(fcr.graphics));
            const bool need_i16 =
                graphics_uses_int16_stage_io(vcr.graphics) ||
                (has_fragment &&
                 graphics_uses_int16_stage_io(fcr.graphics));
            if (need_f16 && !d->shader_float16) {
                ICD_ERROR("vkCreateGraphicsPipelines: 16-bit float stage I/O "
                          "requires the shaderFloat16 feature");
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
            if (need_i16 && !d->shader_int16) {
                ICD_ERROR("vkCreateGraphicsPipelines: 16-bit integer stage "
                          "I/O requires the shaderInt16 feature");
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        if ((vcr.graphics.uses_view_index ||
             fcr.graphics.uses_view_index) &&
            !d->multiview) {
            ICD_ERROR("vkCreateGraphicsPipelines: shader reads gl_ViewIndex "
                      "but the multiview feature is not enabled");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (vcr.graphics.has_point_size && !d->large_points) {
            ICD_ERROR("vkCreateGraphicsPipelines: vertex shader gl_PointSize "
                      "output requires the largePoints feature to be enabled");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (vcr.graphics.has_viewport_index &&
            !d->shader_output_viewport_index) {
            ICD_ERROR("vkCreateGraphicsPipelines: vertex shader "
                      "gl_ViewportIndex output requires the "
                      "shaderOutputViewportIndex feature to be enabled");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (vcr.graphics.has_layer && !d->shader_output_layer) {
            ICD_ERROR("vkCreateGraphicsPipelines: vertex shader gl_Layer "
                      "output requires the shaderOutputLayer feature to be "
                      "enabled");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (vcr.graphics.has_layer && pipeline_view_mask != 0) {
            ICD_ERROR("vkCreateGraphicsPipelines: gl_Layer output in the "
                      "pipeline interface is not allowed with a non-zero "
                      "multiview viewMask 0x%x", pipeline_view_mask);
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if ((vcr.requires_shader_draw_parameters ||
             vcr.graphics.uses_shader_draw_parameters ||
             (has_fragment &&
              (fcr.requires_shader_draw_parameters ||
               fcr.graphics.uses_shader_draw_parameters))) &&
            !d->shader_draw_parameters) {
            ICD_ERROR("vkCreateGraphicsPipelines: shader declares the SPIR-V "
                      "DrawParameters capability or "
                      "SPV_KHR_shader_draw_parameters extension but the "
                      "shaderDrawParameters feature is not enabled");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (fcr.graphics.has_dual_source && !d->dual_src_blend) {
            ICD_ERROR("vkCreateGraphicsPipelines: dual-source fragment output "
                      "(Location 0, Index 1) requires the dualSrcBlend feature");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (pipeline_uses_dual_source && !fcr.graphics.has_dual_source) {
            ICD_ERROR("vkCreateGraphicsPipelines: dual-source blend factors "
                      "require a fragment output at Location 0, Index 1");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (fcr.graphics.has_dual_source) {
            bool dual_wide = false;
            for (VkFormat f : pipeline_color_formats) {
                if (f == VK_FORMAT_UNDEFINED) continue;
                if (is_rgba32f_image_format(f) ||
                    (format_bytes_per_pixel(f) >= 8 &&
                     f != VK_FORMAT_R16G16B16A16_UNORM))
                    dual_wide = true;
            }
            if (dual_wide) {
                ICD_ERROR("vkCreateGraphicsPipelines: dual-source fragment "
                          "output (Location 0, Index 1) cannot share the ROP "
                          "fragment record with an 8/16-byte colour "
                          "attachment source");
                overall = VK_ERROR_FEATURE_NOT_PRESENT;
                continue;
            }
        }
        // Fragment output interface vs output attachment formats: the scalar
        // numeric type/signedness must match the attachment numeric format,
        // and any explicit Component offset must land inside the attachment's
        // component range (a write entirely outside the attachment format is
        // rejected instead of being silently discarded).  Shader outputs with
        // fewer components than the attachment leave those attachment
        // component words without a shader output; Vulkan calls those poison,
        // while this implementation keeps the staging record zero-initialized
        // so they are deterministic zero on both host and RTL.  Extra shader
        // output components are discarded as Vulkan specifies.
        bool frag_outputs_ok = true;
        if (has_fragment) {
            for (const aurora::StageVarying& out :
                 fcr.graphics.fragment_outputs) {
                if (out.location >= pipeline_color_formats.size()) continue;
                const VkFormat fmt = pipeline_color_formats[out.location];
                if (fmt == VK_FORMAT_UNDEFINED) continue;
                aurora::StageScalar want = aurora::StageScalar::Float32;
                const uint32_t ncomp = fragment_format_components(fmt);
                if (ncomp == 0 || !fragment_format_scalar(fmt, &want)) {
                    ICD_ERROR("vkCreateGraphicsPipelines: fragment output at "
                              "Location %u references unsupported colour "
                              "attachment format %d", out.location,
                              static_cast<int>(fmt));
                    frag_outputs_ok = false;
                    break;
                }
                const bool same_numeric_class =
                    out.scalar == want ||
                    (out.scalar == aurora::StageScalar::Float16 &&
                     want == aurora::StageScalar::Float32) ||
                    (out.scalar == aurora::StageScalar::SInt16 &&
                     want == aurora::StageScalar::SInt32) ||
                    (out.scalar == aurora::StageScalar::UInt16 &&
                     want == aurora::StageScalar::UInt32);
                if (!same_numeric_class) {
                    ICD_ERROR("vkCreateGraphicsPipelines: fragment output at "
                              "Location %u Component %u has scalar type %s "
                              "but colour attachment format %d requires %s "
                              "(numeric type/signedness mismatch)",
                              out.location, out.component,
                              stage_scalar_name(out.scalar),
                              static_cast<int>(fmt),
                              stage_scalar_name(want));
                    frag_outputs_ok = false;
                    break;
                }
                if (out.component >= ncomp) {
                    ICD_ERROR("vkCreateGraphicsPipelines: fragment output at "
                              "Location %u Component %u is outside the %u "
                              "component(s) of colour attachment format %d",
                              out.location, out.component, ncomp,
                              static_cast<int>(fmt));
                    frag_outputs_ok = false;
                    break;
                }
            }
            if (frag_outputs_ok) {
                const uint32_t loc_count = static_cast<uint32_t>(
                    std::min<size_t>(4, pipeline_color_formats.size()));
                for (uint32_t loc = 0; loc < loc_count; ++loc) {
                    bool seen[2] = {false, false};
                    for (const aurora::StageVarying& out :
                         fcr.graphics.fragment_outputs) {
                        if (out.location == loc && out.index < 2)
                            seen[out.index] = true;
                    }
                    if (seen[1] && !seen[0]) {
                        ICD_ERROR("vkCreateGraphicsPipelines: fragment output "
                                  "Location %u Index 1 requires a matching "
                                  "Index 0 output at that Location", loc);
                        frag_outputs_ok = false;
                        break;
                    }
                }
            }
        }
        if (!frag_outputs_ok) {
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        // Every shader vertex input location must be supplied by a static
        // attribute unless VK_DYNAMIC_STATE_VERTEX_INPUT_EXT defers the
        // vertex input layout to vkCmdSetVertexInputEXT; the draw-time
        // snapshot validation enforces the same coverage then.
        bool inputs_ok = true;
        if (!dyn_vertex_input) {
            for (uint32_t loc : vcr.graphics.input_locations) {
                bool found = false;
                for (uint32_t a = 0;
                     a < vis.vertexAttributeDescriptionCount; ++a)
                    if (vis.pVertexAttributeDescriptions[a].location == loc)
                        found = true;
                if (!found) {
                    ICD_ERROR("vkCreateGraphicsPipelines: vertex shader input "
                              "location %u has no "
                              "VkVertexInputAttributeDescription",
                              loc);
                    inputs_ok = false;
                }
            }
            // VK_EXT_legacy_vertex_attributes relaxes numeric-type matching
            // only for dynamic vertex input state; static pipeline vertex
            // input keeps VUID-VkGraphicsPipelineCreateInfo-Input-08733.
            // Enforce it when the legacy feature is enabled without changing
            // the pre-existing feature-off bounded behavior.
            if (inputs_ok && d->legacy_vertex_attributes) {
                for (uint32_t a = 0;
                     a < vis.vertexAttributeDescriptionCount; ++a) {
                    const VkVertexInputAttributeDescription& ad =
                        vis.pVertexAttributeDescriptions[a];
                    const aurora::StageVarying* input =
                        find_stage_varying(vcr.graphics.vertex_inputs,
                                           ad.location);
                    if (!input) continue;
                    if (!vertex_format_numeric_matches_shader_input(
                            ad.format, input->scalar)) {
                        ICD_ERROR("vkCreateGraphicsPipelines: static vertex "
                                  "attribute location %u format numeric type "
                                  "does not match the vertex shader input "
                                  "(VUID-VkGraphicsPipelineCreateInfo-Input-"
                                  "08733; legacyVertexAttributes only applies "
                                  "to dynamic vertex input state)",
                                  ad.location);
                        inputs_ok = false;
                        break;
                    }
                }
            }
        }
        if (!inputs_ok) {
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        // Every fragment varying must be written by the vertex stage.
        bool varyings_ok = true;
        if (has_fragment) {
            for (uint32_t loc : fcr.graphics.input_locations) {
                if (std::find(vcr.graphics.output_locations.begin(),
                              vcr.graphics.output_locations.end(),
                              loc) == vcr.graphics.output_locations.end()) {
                    ICD_ERROR("vkCreateGraphicsPipelines: fragment input "
                              "location %u is not written by the vertex stage",
                              loc);
                    varyings_ok = false;
                    continue;
                }
                const aurora::StageVarying* vo = find_stage_varying(
                    vcr.graphics.vertex_outputs, loc);
                const aurora::StageVarying* fi = find_stage_varying(
                    fcr.graphics.fragment_inputs, loc);
                const bool vo16 = vo && vo->is_16bit();
                const bool fi16 = fi && fi->is_16bit();
                // 16-bit stage I/O requires an exactly matching interface
                // (width, signedness, component count); 32-bit interfaces
                // keep their existing legacy validation.
                if ((vo16 || fi16) &&
                    (!vo || !fi || vo->scalar != fi->scalar ||
                     vo->components != fi->components)) {
                    ICD_ERROR("vkCreateGraphicsPipelines: 16-bit varying "
                              "location %u mismatch between vertex output "
                              "(%s, %u component(s)) and fragment input "
                              "(%s, %u component(s))",
                              loc, vo ? stage_scalar_name(vo->scalar) : "none",
                              vo ? vo->components : 0u,
                              fi ? stage_scalar_name(fi->scalar) : "none",
                              fi ? fi->components : 0u);
                    varyings_ok = false;
                }
            }
        }
        if (!varyings_ok) {
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        // Every push-constant byte actually read by each shader stage must
        // be covered by a declared range for that stage.  This permits
        // non-zero range offsets and disjoint vertex/fragment ranges while
        // still refusing a silent read of zero-filled constant-bank bytes.
        auto push_stage_ok = [&](const char* stage_name,
                                 const aurora::GraphicsInfo& info,
                                 VkShaderStageFlags stage_bit) -> bool {
            const uint32_t begin = info.push_constant_access_offset;
            const uint32_t end = info.push_constant_access_end;
            if (end <= begin) return true;
            if (push_constant_stage_range_covered(layout, stage_bit, begin,
                                                  end))
                return true;
            ICD_ERROR("vkCreateGraphicsPipelines: %s shader reads push "
                      "constants in [%u, %u) but no declared range for that "
                      "stage covers those bytes", stage_name, begin, end);
            return false;
        };
        if (!push_stage_ok("vertex", vcr.graphics,
                           VK_SHADER_STAGE_VERTEX_BIT) ||
            !push_stage_ok("fragment", fcr.graphics,
                           VK_SHADER_STAGE_FRAGMENT_BIT)) {
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }

        VkPipeline_T* p = new_obj_alloc<VkPipeline_T>(pAllocator);
        if (!p) {
            overall = VK_ERROR_OUT_OF_HOST_MEMORY;
            continue;
        }
        p->h.type = ObjType::Pipeline;
        p->kind = PipelineKind::Graphics;
        p->device = d;
        p->layout = layout;
        p->allow_varying_subgroup_size =
            graphics_allow_varying_subgroup_size;
        p->no_protected_access =
            (eff_flags & VK_PIPELINE_CREATE_NO_PROTECTED_ACCESS_BIT_EXT) != 0;
        p->protected_access_only =
            (eff_flags & VK_PIPELINE_CREATE_PROTECTED_ACCESS_ONLY_BIT_EXT) != 0;
        p->capture_statistics =
            (eff_flags & VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR) != 0;
        p->capture_internal_representations =
            (eff_flags &
             VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) != 0;
        p->vertex_entry_point = vs->pName ? vs->pName : "";
        p->fragment_entry_point =
            (has_fragment && fs && fs->pName) ? fs->pName : "";
        p->render_pass = dynamic_pipeline ? nullptr : rp;
        p->render_pass_compat =
            dynamic_pipeline ? RenderPassCompatData{}
                             : snapshot_render_pass_compat(rp);
        p->subpass = pipeline_subpass;
        p->dynamic_rendering = dynamic_pipeline;
        p->dynamic_color_formats = pipeline_color_formats;
        p->dynamic_depth_format = pipeline_depth_format;
        p->dynamic_stencil_format = pipeline_stencil_format;
        p->dynamic_samples = pipeline_samples;
        p->has_fragment = has_fragment;
        p->dynamic_view_mask = pipeline_view_mask;
        if (!dyn_vertex_input) {
            p->graphics.bindings.assign(
                vis.pVertexBindingDescriptions,
                vis.pVertexBindingDescriptions +
                    vis.vertexBindingDescriptionCount);
            p->graphics.attributes.assign(
                vis.pVertexAttributeDescriptions,
                vis.pVertexAttributeDescriptions +
                    vis.vertexAttributeDescriptionCount);
            p->graphics.divisors = binding_divisors;
        }
        p->graphics.topology = ias.topology;
        p->graphics.primitive_restart =
            ias.primitiveRestartEnable != VK_FALSE;
        p->graphics.viewport = vp;
        p->graphics.scissor = sc;
        p->graphics.viewports = static_viewports;
        p->graphics.scissors = static_scissors;
        p->graphics.polygon_mode =
            dyn_polygon_mode ? VK_POLYGON_MODE_FILL : rs.polygonMode;
        p->graphics.provoking_last = pipeline_provoking_last;
        p->graphics.rasterizer_discard =
            static_rasterizer_discard && !dyn_rasterizer_discard;
        p->graphics.depth_clamp_enable =
            !dyn_depth_clamp && rs.depthClampEnable != VK_FALSE;
        p->graphics.depth_clamp_requested = p->graphics.depth_clamp_enable;
        p->graphics.depth_clamp_mode =
            dyn_depth_clamp_range
                ? VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT
                : pipeline_depth_clamp_mode;
        p->graphics.depth_clamp_range =
            dyn_depth_clamp_range ? VkDepthClampRangeEXT{0.0f, 1.0f}
                                  : pipeline_depth_clamp_range;
        p->graphics.depth_clip_state_present = pipeline_depth_clip_present;
        p->graphics.depth_clip_enable = pipeline_depth_clip_enable;
        p->graphics.negative_one_to_one =
            dyn_negative_one_to_one ? false : pipeline_negative_one_to_one;
        p->graphics.depth_bias_clamp = rs.depthBiasClamp;
        p->graphics.depth_bias_slope = rs.depthBiasSlopeFactor;
        p->graphics.depth_bias_representation =
            dyn_depth_bias
                ? VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT
                : pipeline_depth_bias_representation;
        p->graphics.depth_bias_exact =
            dyn_depth_bias ? false : pipeline_depth_bias_exact;
        p->graphics.logic_op_enable =
            cbs.logicOpEnable != VK_FALSE && !dyn_logic_op_enable;
        p->graphics.logic_op = cbs.logicOp;
        p->graphics.blend_attachments.clear();
        if (uses_color_attachments && cbs.pAttachments) {
            p->graphics.blend_attachments.assign(
                cbs.pAttachments, cbs.pAttachments + cbs.attachmentCount);
        } else {
            p->graphics.blend_attachments.push_back(cba);
        }
        p->graphics.blend_generic = blend_generic;
        if (p->graphics.blend_generic.empty())
            p->graphics.blend_generic.push_back(false);
        p->graphics.dynamic_viewport = dyn_viewport;
        p->graphics.dynamic_scissor = dyn_scissor;
        p->graphics.dynamic_line_width = dyn_line_width;
        p->graphics.cull_mode = cull;
        p->graphics.front_face =
            dyn_front_face ? VK_FRONT_FACE_COUNTER_CLOCKWISE : rs.frontFace;
        p->graphics.line_width_fixed = line_width_fixed;
        p->graphics.line_rasterization_mode =
            pipeline_line_rasterization_mode;
        p->graphics.dyn_viewport = dyn_viewport;
        p->graphics.dyn_scissor = dyn_scissor;
        p->graphics.dyn_line_width = dyn_line_width;
        p->graphics.dyn_blend_constants = dyn_blend_constants;
        p->graphics.dyn_cull_mode = dyn_cull_mode;
        p->graphics.dyn_front_face = dyn_front_face;
        p->graphics.dyn_depth_test = dyn_depth_test;
        p->graphics.dyn_depth_write = dyn_depth_write;
        p->graphics.dyn_depth_compare = dyn_depth_compare;
        p->graphics.dyn_stencil_test = dyn_stencil_test;
        p->graphics.dyn_stencil_ops = dyn_stencil_ops;
        p->graphics.dyn_stencil_compare_mask = dyn_stencil_compare_mask;
        p->graphics.dyn_stencil_write_mask = dyn_stencil_write_mask;
        p->graphics.dyn_stencil_reference = dyn_stencil_reference;
        p->graphics.dyn_depth_bounds_test = dyn_depth_bounds_test;
        p->graphics.dyn_depth_bounds = dyn_depth_bounds;
        p->graphics.dyn_depth_bias_enable = dyn_depth_bias_enable;
        p->graphics.dyn_depth_bias = dyn_depth_bias;
        p->graphics.dyn_topology = dyn_topology;
        p->graphics.dyn_primitive_restart = dyn_primitive_restart;
        p->graphics.dyn_vertex_stride = dyn_vertex_stride;
        p->graphics.dyn_vertex_input = dyn_vertex_input;
        p->graphics.dyn_viewport_count = dyn_viewport_count;
        p->graphics.dyn_scissor_count = dyn_scissor_count;
        p->graphics.dyn_rasterizer_discard = dyn_rasterizer_discard;
        p->graphics.dyn_depth_clamp = dyn_depth_clamp;
        p->graphics.dyn_depth_clamp_range = dyn_depth_clamp_range;
        p->graphics.dyn_polygon_mode = dyn_polygon_mode;
        p->graphics.dyn_logic_op = dyn_logic_op;
        p->graphics.dyn_logic_op_enable = dyn_logic_op_enable;
        p->graphics.dyn_provoking_vertex_mode = dyn_provoking_vertex_mode;
        p->graphics.dyn_sample_mask = dyn_sample_mask;
        p->graphics.dyn_alpha_to_coverage = dyn_alpha_to_coverage;
        p->graphics.dyn_alpha_to_one = dyn_alpha_to_one;
        p->graphics.dyn_color_blend_enable = dyn_color_blend_enable;
        p->graphics.dyn_color_blend_equation = dyn_color_blend_equation;
        p->graphics.dyn_color_write_mask = dyn_color_write_mask;
        p->graphics.dyn_color_write_enable = dyn_color_write_enable;
        p->graphics.dyn_depth_clip_enable = dyn_depth_clip_enable;
        p->graphics.dyn_negative_one_to_one = dyn_negative_one_to_one;
        p->graphics.has_discard_rectangle_state = pipeline_discard_seen;
        p->graphics.static_discard_rectangle_count = pipeline_discard_count;
        p->graphics.static_discard_rectangle_mode = pipeline_discard_mode;
        p->graphics.static_discard_rectangles =
            std::move(pipeline_static_discard_rectangles);
        p->graphics.dyn_discard_rectangles = dyn_discard_rectangles;
        p->graphics.dyn_discard_rectangle_enable =
            dyn_discard_rectangle_enable;
        p->graphics.dyn_discard_rectangle_mode = dyn_discard_rectangle_mode;
        p->graphics.discard_rectangle_mode = pipeline_discard_mode;
        p->graphics.discard_rectangles_active =
            pipeline_discard_seen && pipeline_discard_count > 0 &&
            !dyn_discard_rectangles && !dyn_discard_rectangle_enable;
        if (p->graphics.discard_rectangles_active)
            p->graphics.discard_rectangles =
                p->graphics.static_discard_rectangles;
        p->graphics.rasterization_samples = pipeline_samples;
        p->graphics.line_width =
            static_cast<float>(line_width_fixed) / 65536.0f;
        p->graphics.color_write_enables.clear();
        if (!color_write_enables.empty()) {
            p->graphics.color_write_enables = color_write_enables;
        } else {
            p->graphics.color_write_enables.assign(1, true);
        }
        p->graphics.color_write_mask = cba.colorWriteMask;
        p->graphics.blend_enable = cba.blendEnable != VK_FALSE;
        (void)rtl_blend_mode(cba, &p->graphics.blend_mode);
        p->graphics.color_write_masks.clear();
        p->graphics.blend_enables.clear();
        p->graphics.blend_modes.clear();
        for (uint32_t i = 0; i < cbs.attachmentCount; ++i) {
            p->graphics.color_write_masks.push_back(
                p->graphics.color_write_enables[i]
                    ? cbs.pAttachments[i].colorWriteMask
                    : 0u);
            p->graphics.blend_enables.push_back(
                cbs.pAttachments[i].blendEnable != VK_FALSE);
            p->graphics.blend_modes.push_back(blend_modes[i]);
        }
        if (!p->graphics.color_write_masks.empty())
            p->graphics.color_write_mask =
                p->graphics.color_write_masks[0];
        for (int k = 0; k < 4; ++k)
            p->graphics.blend_constants[k] =
                dyn_blend_constants ? 0.0f : cbs.blendConstants[k];
        if (dyn_sample_mask) {
            p->graphics.sample_mask = 0u;
        } else if (ms.pSampleMask) {
            p->graphics.sample_mask = ms.pSampleMask[0];
            if (pipeline_samples == VK_SAMPLE_COUNT_8_BIT)
                p->graphics.sample_mask &= 0xFFu;
            else if (pipeline_samples == VK_SAMPLE_COUNT_4_BIT)
                p->graphics.sample_mask &= 0xFu;
            else
                p->graphics.sample_mask =
                    (p->graphics.sample_mask & 1u) ? 1u : 0u;
        } else {
            p->graphics.sample_mask =
                pipeline_samples == VK_SAMPLE_COUNT_8_BIT
                    ? 0xFFu
                    : (pipeline_samples == VK_SAMPLE_COUNT_4_BIT ? 0xFu : 1u);
        }
        p->graphics.sample_shading =
            ms.sampleShadingEnable != VK_FALSE &&
            (pipeline_samples == VK_SAMPLE_COUNT_4_BIT ||
             pipeline_samples == VK_SAMPLE_COUNT_8_BIT);
        p->graphics.min_sample_shading = ms.minSampleShading;
        p->graphics.alpha_to_coverage =
            !dyn_alpha_to_coverage && ms.alphaToCoverageEnable != VK_FALSE;
        p->graphics.alpha_to_one =
            !dyn_alpha_to_one && ms.alphaToOneEnable != VK_FALSE;
        p->graphics.depth_bias_enable =
            !dyn_depth_bias_enable && rs.depthBiasEnable != VK_FALSE;
        p->graphics.depth_bias_constant =
            (dyn_depth_bias_enable || rs.depthBiasEnable != VK_FALSE)
                ? rs.depthBiasConstantFactor
                : 0.0f;
        p->graphics.depth_bias_slope =
            (dyn_depth_bias_enable || rs.depthBiasEnable != VK_FALSE)
                ? rs.depthBiasSlopeFactor
                : 0.0f;
        if (depth_stencil_state_ci) {
            p->graphics.depth_test_enable =
                !dyn_depth_test &&
                depth_stencil_state_ci->depthTestEnable != VK_FALSE;
            p->graphics.depth_write_enable =
                !dyn_depth_write &&
                depth_stencil_state_ci->depthWriteEnable != VK_FALSE;
            p->graphics.depth_compare_op =
                dyn_depth_compare ? VK_COMPARE_OP_ALWAYS
                                  : depth_stencil_state_ci->depthCompareOp;
            p->graphics.depth_bounds_enable =
                !dyn_depth_bounds_test &&
                depth_stencil_state_ci->depthBoundsTestEnable != VK_FALSE;
            p->graphics.depth_bounds_min = depth_stencil_state_ci->minDepthBounds;
            p->graphics.depth_bounds_max = depth_stencil_state_ci->maxDepthBounds;
            p->graphics.stencil_test_enable =
                !dyn_stencil_test &&
                depth_stencil_state_ci->stencilTestEnable != VK_FALSE;
            p->graphics.stencil = depth_stencil_state_ci->front;
        }
        auto fill_kernel = [](aurora::Kernel* k,
                              const aurora::CompileResult& cr) {
            k->code = cr.code;
            k->entry_pc = cr.entry_pc[0];
            k->smem_bytes = cr.smem_bytes;
            k->num_gprs = cr.num_gprs;
            k->lanes = cr.num_lanes;
            k->launch.block[0] = cr.local_size[0];
            k->launch.block[1] = cr.local_size[1];
            k->launch.block[2] = cr.local_size[2];
            k->max_instructions = 100'000'000;
        };
        fill_kernel(&p->vertex_kernel, vcr);
        if (has_fragment) fill_kernel(&p->fragment_kernel, fcr);
        p->vertex_info = vcr.graphics;
        if (has_fragment) p->fragment_info = fcr.graphics;
        p->uses_dual_source = pipeline_uses_dual_source;
        // Descriptor bindings used by either stage (the ICD fills the same
        // constant-bank slots for both stage launches).  If both stages
        // declare the same binding, keep the larger shader-visible array
        // length: glslang lowers an unused unsized buffer block in the other
        // stage to a 1-element OpTypeArray, and the runtime-array stage still
        // needs all pipeline-layout slots filled.
        auto add_binding = [&](const aurora::BindingSlot& b) {
            for (aurora::BindingSlot& e : p->used_bindings)
                if (e.set == b.set && e.binding == b.binding) {
                    if (b.count > e.count) e.count = b.count;
                    if (b.runtime_array) e.runtime_array = true;
                    return;
                }
            p->used_bindings.push_back(b);
        };
        for (const aurora::BindingSlot& b : vcr.bindings) add_binding(b);
        if (has_fragment)
            for (const aurora::BindingSlot& b : fcr.bindings) add_binding(b);
        std::string binding_error;
        if (!validate_used_binding_kinds(layout, p->used_bindings,
                                         &binding_error) ||
            !validate_sampled_image_pairs(
                layout, vcr.bindings, vcr.sampled_image_pairs,
                layout_reserved_tex_slots, &binding_error) ||
            (has_fragment &&
             !validate_sampled_image_pairs(
                 layout, fcr.bindings, fcr.sampled_image_pairs,
                 layout_reserved_tex_slots, &binding_error))) {
            ICD_ERROR("graphics pipeline rejected: %s",
                      binding_error.c_str());
            free_obj(p);
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        // Merge separate image/sampler pair metadata across stages, rejecting
        // cross-stage TEX descriptor slot collisions while preserving each
        // stage's own merged descriptor slot.
        {
            std::map<uint32_t, std::pair<uint64_t, uint64_t>> pair_slots;
            auto add_pair = [&](const aurora::SampledImagePair& pair) {
                const std::pair<uint64_t, uint64_t> key = {
                    (static_cast<uint64_t>(pair.image_set) << 32) |
                        pair.image_binding,
                    (static_cast<uint64_t>(pair.sampler_set) << 32) |
                        pair.sampler_binding};
                auto it = pair_slots.find(pair.tex_descriptor_offset);
                if (it != pair_slots.end()) return it->second == key;
                pair_slots[pair.tex_descriptor_offset] = key;
                p->sampled_image_pairs.push_back(pair);
                return true;
            };
            bool pairs_ok = true;
            for (const aurora::SampledImagePair& pair :
                 vcr.sampled_image_pairs)
                if (!add_pair(pair)) pairs_ok = false;
            if (has_fragment)
                for (const aurora::SampledImagePair& pair :
                     fcr.sampled_image_pairs)
                    if (!add_pair(pair)) pairs_ok = false;
            if (!pairs_ok) {
                ICD_ERROR("graphics pipeline rejected: separate "
                          "image/sampler TEX descriptor slot collision "
                          "between stages");
                free_obj(p);
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
        }
        if (!dynamic_pipeline) {
            const bool input_ok = [&]() {
                for (const aurora::BindingSlot& b : p->used_bindings) {
                    if (b.kind !=
                        aurora::BindingSlot::Kind::InputAttachment)
                        continue;
                    if (b.input_attachment_index >=
                        rp->subpasses[pipeline_subpass].inputs.size()) {
                        ICD_ERROR("graphics pipeline rejected: shader input "
                                  "attachment index %u is outside subpass "
                                  "%u (%zu input attachment(s))",
                                  b.input_attachment_index,
                                  pipeline_subpass,
                                  rp->subpasses[pipeline_subpass]
                                      .inputs.size());
                        return false;
                    }
                }
                return true;
            }();
            if (!input_ok) {
                free_obj(p);
                overall = VK_ERROR_INITIALIZATION_FAILED;
                continue;
            }
        }
        const uint64_t pipeline_duration_ns = steady_elapsed_ns(
            pipeline_start, std::chrono::steady_clock::now());
        apply_pipeline_creation_feedback(feedback, ci.stageCount,
                                         pipeline_duration_ns,
                                         stage_durations_ns.data());
        if (layout) ++layout->pipeline_refs;
        pPipelines[i] = reinterpret_cast<VkPipeline>(p);
    }
    return overall;
}

namespace {

// Clean-room deterministic identifier derivation for VK_EXT_pipeline_properties.
// The identifier is a domain-separated SHA-256 digest (first 16 bytes) over
// the pipeline object's durable monotonic identity plus its immutable bounded
// pipeline state: creation flags/kind, pipeline-layout binding declarations,
// compiled kernel metadata/code, and captured fixed-function state.  Including
// the monotonic object_id makes identifiers unique per pipeline object even
// when two pipelines are created from identical create infos, while the same
// live pipeline always returns the same identifier.  No randomness, pointer
// values, or uninitialized bytes are hashed.
constexpr char kPipelineIdentifierDomain[] =
    "aurora-gpu/VK_EXT_pipeline_properties/SHA-256/v1";

void hash_bytes(Sha256& sha, const void* data, size_t size) {
    if (size != 0)
        sha.update(static_cast<const uint8_t*>(data), size);
}

void hash_u32(Sha256& sha, uint32_t value) {
    uint8_t bytes[4] = {
        static_cast<uint8_t>(value),
        static_cast<uint8_t>(value >> 8),
        static_cast<uint8_t>(value >> 16),
        static_cast<uint8_t>(value >> 24),
    };
    sha.update(bytes, sizeof bytes);
}

void hash_u64(Sha256& sha, uint64_t value) {
    uint8_t bytes[8];
    for (uint32_t i = 0; i < 8; ++i)
        bytes[i] = static_cast<uint8_t>(value >> (i * 8u));
    sha.update(bytes, sizeof bytes);
}

void hash_bool(Sha256& sha, bool value) {
    const uint8_t byte = value ? 1u : 0u;
    sha.update(&byte, 1);
}

void hash_float(Sha256& sha, float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    hash_u32(sha, bits);
}

void hash_string(Sha256& sha, const std::string& value) {
    hash_u64(sha, static_cast<uint64_t>(value.size()));
    if (!value.empty())
        sha.update(reinterpret_cast<const uint8_t*>(value.data()),
                   value.size());
}

void hash_kernel(Sha256& sha, const aurora::Kernel& kernel) {
    hash_string(sha, kernel.name);
    hash_u64(sha, static_cast<uint64_t>(kernel.code.size()));
    for (uint64_t word : kernel.code) hash_u64(sha, word);
    hash_u32(sha, kernel.entry_pc);
    hash_u64(sha, static_cast<uint64_t>(kernel.constants.size()));
    if (!kernel.constants.empty())
        sha.update(kernel.constants.data(), kernel.constants.size());
    hash_u32(sha, kernel.smem_bytes);
    hash_u32(sha, kernel.num_gprs);
    hash_u32(sha, kernel.lanes);
    hash_u64(sha, kernel.max_instructions);
    for (uint32_t i = 0; i < 3; ++i) hash_u32(sha, kernel.launch.grid[i]);
    for (uint32_t i = 0; i < 3; ++i) hash_u32(sha, kernel.launch.block[i]);
}

void hash_layout(Sha256& sha, const VkPipelineLayout_T* layout) {
    hash_u32(sha, layout ? static_cast<uint32_t>(layout->set_layouts.size())
                          : 0u);
    if (!layout) return;
    for (const VkDescriptorSetLayout_T* sl : layout->set_layouts) {
        if (!sl) {
            hash_bool(sha, false);
            continue;
        }
        hash_bool(sha, true);
        hash_u32(sha, static_cast<uint32_t>(sl->bindings.size()));
        for (const LayoutBinding& lb : sl->bindings) {
            hash_u32(sha, lb.binding);
            hash_u32(sha, static_cast<uint32_t>(lb.type));
            hash_u32(sha, lb.count);
            hash_u32(sha, lb.stages);
            hash_u32(sha, lb.flags);
            hash_bool(sha, lb.variable_count);
            hash_u32(sha,
                     static_cast<uint32_t>(lb.mutable_types.size()));
            for (VkDescriptorType t : lb.mutable_types)
                hash_u32(sha, static_cast<uint32_t>(t));
            hash_u32(sha,
                     static_cast<uint32_t>(lb.immutable_samplers.size()));
        }
    }
    hash_u32(sha, layout->push_size);
    hash_u32(sha, static_cast<uint32_t>(layout->push_ranges.size()));
    for (const VkPushConstantRange& r : layout->push_ranges) {
        hash_u32(sha, r.stageFlags);
        hash_u32(sha, r.offset);
        hash_u32(sha, r.size);
    }
}

void hash_graphics_state(Sha256& sha,
                         const GraphicsPipelineState& gs) {
    hash_u32(sha, static_cast<uint32_t>(gs.bindings.size()));
    for (const VkVertexInputBindingDescription& b : gs.bindings) {
        hash_u32(sha, b.binding);
        hash_u32(sha, b.stride);
        hash_u32(sha, static_cast<uint32_t>(b.inputRate));
    }
    hash_u32(sha, static_cast<uint32_t>(gs.attributes.size()));
    for (const VkVertexInputAttributeDescription& a : gs.attributes) {
        hash_u32(sha, a.location);
        hash_u32(sha, a.binding);
        hash_u32(sha, static_cast<uint32_t>(a.format));
        hash_u32(sha, a.offset);
    }
    hash_u32(sha, static_cast<uint32_t>(gs.divisors.size()));
    for (const auto& d : gs.divisors) {
        hash_u32(sha, d.first);
        hash_u32(sha, d.second);
    }
    hash_u32(sha, static_cast<uint32_t>(gs.topology));
    hash_bool(sha, gs.primitive_restart);
    auto hash_viewport = [&](const VkViewport& v) {
        hash_float(sha, v.x);
        hash_float(sha, v.y);
        hash_float(sha, v.width);
        hash_float(sha, v.height);
        hash_float(sha, v.minDepth);
        hash_float(sha, v.maxDepth);
    };
    auto hash_scissor = [&](const VkRect2D& r) {
        hash_u32(sha, static_cast<uint32_t>(r.offset.x));
        hash_u32(sha, static_cast<uint32_t>(r.offset.y));
        hash_u32(sha, r.extent.width);
        hash_u32(sha, r.extent.height);
    };
    hash_viewport(gs.viewport);
    hash_scissor(gs.scissor);
    hash_u32(sha, static_cast<uint32_t>(gs.viewports.size()));
    for (const VkViewport& v : gs.viewports) hash_viewport(v);
    hash_u32(sha, static_cast<uint32_t>(gs.scissors.size()));
    for (const VkRect2D& r : gs.scissors) hash_scissor(r);
    hash_u32(sha, static_cast<uint32_t>(gs.polygon_mode));
    hash_bool(sha, gs.rasterizer_discard);
    hash_u32(sha, gs.cull_mode);
    hash_u32(sha, static_cast<uint32_t>(gs.front_face));
    hash_bool(sha, gs.provoking_last);
    hash_float(sha, gs.line_width);
    hash_u32(sha, gs.line_width_fixed);
    hash_u32(sha, static_cast<uint32_t>(gs.line_rasterization_mode));
    hash_u32(sha, static_cast<uint32_t>(gs.color_write_masks.size()));
    for (VkColorComponentFlags m : gs.color_write_masks) hash_u32(sha, m);
    hash_u32(sha, static_cast<uint32_t>(gs.color_write_enables.size()));
    for (bool b : gs.color_write_enables) hash_bool(sha, b);
    hash_u32(sha, static_cast<uint32_t>(gs.blend_enables.size()));
    for (bool b : gs.blend_enables) hash_bool(sha, b);
    hash_u32(sha, static_cast<uint32_t>(gs.blend_modes.size()));
    for (uint32_t m : gs.blend_modes) hash_u32(sha, m);
    hash_u32(sha, static_cast<uint32_t>(gs.blend_attachments.size()));
    for (const VkPipelineColorBlendAttachmentState& a :
         gs.blend_attachments) {
        hash_bool(sha, a.blendEnable != VK_FALSE);
        hash_u32(sha, static_cast<uint32_t>(a.srcColorBlendFactor));
        hash_u32(sha, static_cast<uint32_t>(a.dstColorBlendFactor));
        hash_u32(sha, static_cast<uint32_t>(a.colorBlendOp));
        hash_u32(sha, static_cast<uint32_t>(a.srcAlphaBlendFactor));
        hash_u32(sha, static_cast<uint32_t>(a.dstAlphaBlendFactor));
        hash_u32(sha, static_cast<uint32_t>(a.alphaBlendOp));
        hash_u32(sha, a.colorWriteMask);
    }
    hash_u32(sha, static_cast<uint32_t>(gs.blend_generic.size()));
    for (bool b : gs.blend_generic) hash_bool(sha, b);
    hash_bool(sha, gs.logic_op_enable);
    hash_u32(sha, static_cast<uint32_t>(gs.logic_op));
    for (uint32_t i = 0; i < 4; ++i)
        hash_float(sha, gs.blend_constants[i]);
    hash_u32(sha, gs.color_write_mask);
    hash_bool(sha, gs.depth_test_enable);
    hash_bool(sha, gs.depth_write_enable);
    hash_u32(sha, static_cast<uint32_t>(gs.depth_compare_op));
    hash_bool(sha, gs.depth_bounds_enable);
    hash_float(sha, gs.depth_bounds_min);
    hash_float(sha, gs.depth_bounds_max);
    hash_bool(sha, gs.depth_clamp_enable);
    hash_u32(sha, static_cast<uint32_t>(gs.depth_clamp_mode));
    hash_float(sha, gs.depth_clamp_range.minDepthClamp);
    hash_float(sha, gs.depth_clamp_range.maxDepthClamp);
    hash_bool(sha, gs.negative_one_to_one);
    hash_bool(sha, gs.depth_clip_state_present);
    hash_bool(sha, gs.depth_clip_enable);
    hash_float(sha, gs.depth_bias_constant);
    hash_float(sha, gs.depth_bias_clamp);
    hash_float(sha, gs.depth_bias_slope);
    hash_u32(sha, static_cast<uint32_t>(gs.depth_bias_representation));
    hash_bool(sha, gs.depth_bias_exact);
    hash_bool(sha, gs.blend_enable);
    hash_u32(sha, gs.blend_mode);
    hash_bool(sha, gs.stencil_test_enable);
    hash_u32(sha, static_cast<uint32_t>(gs.stencil.failOp));
    hash_u32(sha, static_cast<uint32_t>(gs.stencil.passOp));
    hash_u32(sha, static_cast<uint32_t>(gs.stencil.depthFailOp));
    hash_u32(sha, static_cast<uint32_t>(gs.stencil.compareOp));
    hash_u32(sha, gs.stencil.compareMask);
    hash_u32(sha, gs.stencil.writeMask);
    hash_u32(sha, gs.stencil.reference);
    hash_u32(sha, gs.sample_mask);
    hash_bool(sha, gs.sample_shading);
    hash_float(sha, gs.min_sample_shading);
    hash_bool(sha, gs.alpha_to_coverage);
    hash_bool(sha, gs.alpha_to_one);
    hash_bool(sha, gs.dyn_viewport);
    hash_bool(sha, gs.dyn_scissor);
    hash_bool(sha, gs.dyn_line_width);
    hash_bool(sha, gs.dyn_blend_constants);
    hash_bool(sha, gs.dyn_cull_mode);
    hash_bool(sha, gs.dyn_front_face);
    hash_bool(sha, gs.dyn_depth_test);
    hash_bool(sha, gs.dyn_depth_write);
    hash_bool(sha, gs.dyn_depth_compare);
    hash_bool(sha, gs.dyn_stencil_test);
    hash_bool(sha, gs.dyn_stencil_ops);
    hash_bool(sha, gs.dyn_stencil_compare_mask);
    hash_bool(sha, gs.dyn_stencil_write_mask);
    hash_bool(sha, gs.dyn_stencil_reference);
    hash_bool(sha, gs.dyn_depth_bounds_test);
    hash_bool(sha, gs.dyn_depth_bounds);
    hash_bool(sha, gs.dyn_depth_bias_enable);
    hash_bool(sha, gs.dyn_depth_bias);
    hash_bool(sha, gs.dyn_topology);
    hash_bool(sha, gs.dyn_primitive_restart);
    hash_bool(sha, gs.dyn_vertex_stride);
    hash_bool(sha, gs.dyn_vertex_input);
    hash_bool(sha, gs.dyn_viewport_count);
    hash_bool(sha, gs.dyn_scissor_count);
    hash_bool(sha, gs.dyn_rasterizer_discard);
    hash_bool(sha, gs.dyn_depth_clamp);
    hash_bool(sha, gs.dyn_depth_clamp_range);
    hash_bool(sha, gs.dyn_polygon_mode);
    hash_bool(sha, gs.dyn_logic_op);
    hash_bool(sha, gs.dyn_logic_op_enable);
    hash_bool(sha, gs.dyn_provoking_vertex_mode);
    hash_bool(sha, gs.dyn_sample_mask);
    hash_bool(sha, gs.dyn_alpha_to_coverage);
    hash_bool(sha, gs.dyn_alpha_to_one);
    hash_bool(sha, gs.dyn_color_blend_enable);
    hash_bool(sha, gs.dyn_color_blend_equation);
    hash_bool(sha, gs.dyn_color_write_mask);
    hash_bool(sha, gs.dyn_color_write_enable);
    hash_bool(sha, gs.dyn_depth_clip_enable);
    hash_bool(sha, gs.dyn_negative_one_to_one);
    hash_bool(sha, gs.depth_bias_enable);
    hash_u32(sha, static_cast<uint32_t>(gs.rasterization_samples));
    hash_bool(sha, gs.dynamic_viewport);
    hash_bool(sha, gs.dynamic_scissor);
    hash_bool(sha, gs.dynamic_line_width);
    hash_bool(sha, gs.has_discard_rectangle_state);
    hash_u32(sha, gs.static_discard_rectangle_count);
    hash_u32(sha, static_cast<uint32_t>(gs.static_discard_rectangle_mode));
    hash_u32(sha, static_cast<uint32_t>(gs.static_discard_rectangles.size()));
    for (const VkRect2D& r : gs.static_discard_rectangles) hash_scissor(r);
    hash_bool(sha, gs.dyn_discard_rectangles);
    hash_bool(sha, gs.dyn_discard_rectangle_enable);
    hash_bool(sha, gs.dyn_discard_rectangle_mode);
}

void compute_pipeline_identifier(const VkPipeline_T* p,
                                 uint8_t out[VK_UUID_SIZE]) {
    Sha256 sha;
    sha.reset();
    hash_bytes(sha, kPipelineIdentifierDomain,
               sizeof(kPipelineIdentifierDomain) - 1);
    hash_u32(sha, 1u);  // identifier scheme version
    hash_u64(sha, p->h.object_id);
    hash_u32(sha, static_cast<uint32_t>(p->kind));
    hash_bool(sha, p->dispatch_base);
    hash_bool(sha, p->no_protected_access);
    hash_bool(sha, p->protected_access_only);
    hash_layout(sha, p->layout);
    if (p->kind == PipelineKind::Compute) {
        for (uint32_t i = 0; i < 3; ++i) hash_u32(sha, p->local_size[i]);
        hash_kernel(sha, p->kernel);
    } else {
        hash_bool(sha, p->has_fragment);
        hash_bool(sha, p->dynamic_rendering);
        hash_u32(sha, p->subpass);
        hash_u32(sha, static_cast<uint32_t>(p->dynamic_color_formats.size()));
        for (VkFormat f : p->dynamic_color_formats)
            hash_u32(sha, static_cast<uint32_t>(f));
        hash_u32(sha, static_cast<uint32_t>(p->dynamic_depth_format));
        hash_u32(sha, static_cast<uint32_t>(p->dynamic_stencil_format));
        hash_u32(sha, static_cast<uint32_t>(p->dynamic_samples));
        hash_u32(sha, p->dynamic_view_mask);
        hash_bool(sha, p->uses_dual_source);
        hash_kernel(sha, p->vertex_kernel);
        hash_kernel(sha, p->fragment_kernel);
        hash_graphics_state(sha, p->graphics);
    }
    uint8_t digest[32];
    sha.finish(digest);
    std::memcpy(out, digest, VK_UUID_SIZE);
}

}  // namespace

namespace {

// VK_KHR_pipeline_executable_properties helpers.  The bounded compiler emits
// one AISA kernel per shader stage and performs no optimization-pass split or
// specialization expansion, so each pipeline reports exactly one executable
// per compiled stage (one compute kernel, or vertex plus optional fragment
// kernels for graphics).  All reported metadata is derived from immutable
// kernel state retained for the pipeline lifetime.

struct PipelineExecutableView {
    VkShaderStageFlags stages = 0;
    const aurora::Kernel* kernel = nullptr;
    std::string entry_point;
    const char* stage_label = "";
};

std::vector<PipelineExecutableView> collect_pipeline_executables(
    const VkPipeline_T* p) {
    std::vector<PipelineExecutableView> out;
    if (p->kind == PipelineKind::Compute) {
        PipelineExecutableView ex;
        ex.stages = VK_SHADER_STAGE_COMPUTE_BIT;
        ex.kernel = &p->kernel;
        ex.entry_point = p->kernel.name;
        ex.stage_label = "compute";
        out.push_back(std::move(ex));
        return out;
    }
    PipelineExecutableView vertex;
    vertex.stages = VK_SHADER_STAGE_VERTEX_BIT;
    vertex.kernel = &p->vertex_kernel;
    vertex.entry_point = p->vertex_entry_point;
    vertex.stage_label = "vertex";
    out.push_back(std::move(vertex));
    if (p->has_fragment) {
        PipelineExecutableView fragment;
        fragment.stages = VK_SHADER_STAGE_FRAGMENT_BIT;
        fragment.kernel = &p->fragment_kernel;
        fragment.entry_point = p->fragment_entry_point;
        fragment.stage_label = "fragment";
        out.push_back(std::move(fragment));
    }
    return out;
}

// Copy a UTF-8 string into a fixed VkPipelineExecutable* char array with NUL
// termination, truncating on a code-point boundary if it exceeds the field.
void write_bounded_description(char (&dst)[VK_MAX_DESCRIPTION_SIZE],
                               const std::string& value) {
    std::memset(dst, 0, sizeof dst);
    size_t n = std::min(value.size(),
                        static_cast<size_t>(VK_MAX_DESCRIPTION_SIZE - 1));
    if (n < value.size()) {
        while (n > 0 &&
               (static_cast<unsigned char>(value[n]) & 0xC0u) == 0x80u)
            --n;
    }
    if (n != 0) std::memcpy(dst, value.data(), n);
    dst[n] = '\0';
}

std::string executable_name(const PipelineExecutableView& ex) {
    const std::string entry =
        ex.entry_point.empty() ? std::string("<unknown>") : ex.entry_point;
    return std::string(ex.stage_label) + ":" + entry;
}

std::string executable_description(const PipelineExecutableView& ex) {
    const std::string entry =
        ex.entry_point.empty() ? std::string("<unknown>") : ex.entry_point;
    return std::string("Aurora AISA ") + ex.stage_label +
           " kernel compiled from entry point '" + entry + "'";
}

VkResult validate_output_pnext_null(const void* pnext,
                                    VkStructureType self_type,
                                    const char* api) {
    if (!pnext) return VK_SUCCESS;
    const auto* extra =
        reinterpret_cast<const VkBaseOutStructure*>(pnext);
    bool duplicate = false;
    bool unknown = false;
    uint32_t guard = 0;
    while (extra && guard < 64) {
        if (extra->sType == self_type)
            duplicate = true;
        else
            unknown = true;
        extra = extra->pNext;
        ++guard;
    }
    if (extra != nullptr) {
        ICD_ERROR("%s: cyclic or malformed output pNext chain", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (duplicate) {
        ICD_ERROR("%s: duplicate output structure in pNext chain", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (unknown) {
        ICD_ERROR("%s: unsupported structure in output pNext chain (pNext "
                  "must be NULL)", api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    ICD_ERROR("%s: output pNext must be NULL", api);
    return VK_ERROR_INITIALIZATION_FAILED;
}

VkResult pipeline_executable_device_enabled(VkDevice device, const char* api,
                                            VkDevice_T** out) {
    if (!valid_device(device)) {
        ICD_ERROR("%s: invalid device", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (d->enabled_extensions.count(
            "VK_KHR_pipeline_executable_properties") == 0) {
        ICD_ERROR("%s: requires the VK_KHR_pipeline_executable_properties "
                  "extension to be enabled", api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!d->pipeline_executable_info) {
        ICD_ERROR("%s: requires the pipelineExecutableInfo feature to be "
                  "enabled", api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    *out = d;
    return VK_SUCCESS;
}

VkResult resolve_executable_info(VkDevice_T* d, const char* api,
                                 const VkPipelineExecutableInfoKHR* info,
                                 VkPipeline_T** out_pipeline,
                                 std::vector<PipelineExecutableView>* out) {
    if (!info) {
        ICD_ERROR("%s: pExecutableInfo must not be null", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info->sType !=
        VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR) {
        ICD_ERROR("%s: pExecutableInfo->sType must be "
                  "VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info->pNext != nullptr) {
        ICD_ERROR("%s: VkPipelineExecutableInfoKHR pNext must be NULL",
                  api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!info->pipeline) {
        ICD_ERROR("%s: pipeline must not be VK_NULL_HANDLE", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPipeline_T* p =
        reinterpret_cast<VkPipeline_T*>(info->pipeline);
    if (!is_obj(&p->h, ObjType::Pipeline) || p->device != d) {
        ICD_ERROR("%s: invalid pipeline handle or pipeline was not created "
                  "with device", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::vector<PipelineExecutableView> execs =
        collect_pipeline_executables(p);
    if (info->executableIndex >= execs.size()) {
        ICD_ERROR("%s: executableIndex %u is out of range for the %zu "
                  "pipeline executable(s)", api, info->executableIndex,
                  execs.size());
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *out_pipeline = p;
    *out = std::move(execs);
    return VK_SUCCESS;
}

struct PipelineStatisticSpec {
    const char* name;
    const char* description;
    uint64_t value;
};

std::vector<PipelineStatisticSpec> collect_executable_statistics(
    const aurora::Kernel* kernel) {
    std::vector<PipelineStatisticSpec> stats;
    if (!kernel) return stats;
    const uint64_t instruction_words =
        static_cast<uint64_t>(kernel->code.size());
    const uint64_t code_bytes =
        instruction_words * static_cast<uint64_t>(sizeof(uint64_t));
    stats.push_back(
        {"AISA instruction words",
         "Number of 64-bit AISA instruction words in the compiled executable",
         instruction_words});
    stats.push_back(
        {"AISA code size",
         "Size in bytes of the compiled AISA instruction stream",
         code_bytes});
    stats.push_back(
        {"GPRs per lane",
         "General-purpose registers per lane in the compiled executable",
         static_cast<uint64_t>(kernel->num_gprs)});
    stats.push_back(
        {"Shared memory bytes",
         "Workgroup shared memory bytes declared by the compiled executable",
         static_cast<uint64_t>(kernel->smem_bytes)});
    stats.push_back(
        {"Subgroup size",
         "Subgroup width in lanes used to dispatch the compiled executable",
         static_cast<uint64_t>(kernel->lanes)});
    return stats;
}

struct InternalRepresentationSpec {
    const char* name;
    std::string description;
    bool is_text = false;
    const uint8_t* data = nullptr;
    size_t size = 0;
};

std::vector<InternalRepresentationSpec> collect_internal_representations(
    const PipelineExecutableView& ex) {
    std::vector<InternalRepresentationSpec> reps;
    if (!ex.kernel) return reps;
    InternalRepresentationSpec rep;
    rep.name = "AISA binary";
    rep.description = std::string("Compiled AISA instruction stream for the ") +
                      ex.stage_label + " executable";
    rep.is_text = false;
    rep.size = ex.kernel->code.size() * sizeof(uint64_t);
    rep.data = rep.size != 0
                   ? reinterpret_cast<const uint8_t*>(
                         ex.kernel->code.data())
                   : nullptr;
    reps.push_back(std::move(rep));
    return reps;
}

}  // namespace

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetPipelinePropertiesEXT(
    VkDevice device, const VkPipelineInfoEXT* pPipelineInfo,
    VkBaseOutStructure* pPipelineProperties) {
    if (!valid_device(device)) {
        ICD_ERROR("vkGetPipelinePropertiesEXT: invalid device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (d->enabled_extensions.count("VK_EXT_pipeline_properties") == 0) {
        ICD_ERROR("vkGetPipelinePropertiesEXT: requires the "
                  "VK_EXT_pipeline_properties extension to be enabled");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!d->pipeline_properties_identifier) {
        ICD_ERROR("vkGetPipelinePropertiesEXT: requires the "
                  "pipelinePropertiesIdentifier feature to be enabled");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!pPipelineInfo) {
        ICD_ERROR("vkGetPipelinePropertiesEXT: pPipelineInfo must not be "
                  "null");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pPipelineInfo->sType != VK_STRUCTURE_TYPE_PIPELINE_INFO_EXT) {
        ICD_ERROR("vkGetPipelinePropertiesEXT: pPipelineInfo->sType must be "
                  "VK_STRUCTURE_TYPE_PIPELINE_INFO_EXT");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pPipelineInfo->pNext != nullptr) {
        ICD_ERROR("vkGetPipelinePropertiesEXT: VkPipelineInfoEXT pNext must "
                  "be NULL");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!pPipelineProperties) {
        // VUID-vkGetPipelinePropertiesEXT-pPipelineProperties-06739 requires
        // a valid pointer to VkPipelinePropertiesIdentifierEXT; NULL is not a
        // validation-only query mode.
        ICD_ERROR("vkGetPipelinePropertiesEXT: pPipelineProperties must not "
                  "be null");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pPipelineProperties->sType !=
        VK_STRUCTURE_TYPE_PIPELINE_PROPERTIES_IDENTIFIER_EXT) {
        ICD_ERROR("vkGetPipelinePropertiesEXT: pPipelineProperties->sType "
                  "must be VK_STRUCTURE_TYPE_PIPELINE_PROPERTIES_IDENTIFIER_"
                  "EXT");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pPipelineProperties->pNext != nullptr) {
        // VUID-VkPipelinePropertiesIdentifierEXT-pNext-pNext requires pNext
        // to be NULL.  Walk the chain defensively to classify duplicate vs
        // unsupported nodes and reject cycles without writing output.
        const VkBaseOutStructure* extra =
            reinterpret_cast<const VkBaseOutStructure*>(
                pPipelineProperties->pNext);
        bool duplicate = false;
        bool unknown = false;
        uint32_t guard = 0;
        while (extra && guard < 64) {
            if (extra->sType ==
                VK_STRUCTURE_TYPE_PIPELINE_PROPERTIES_IDENTIFIER_EXT)
                duplicate = true;
            else
                unknown = true;
            extra = extra->pNext;
            ++guard;
        }
        if (extra != nullptr) {
            ICD_ERROR("vkGetPipelinePropertiesEXT: cyclic or malformed "
                      "output pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (duplicate) {
            ICD_ERROR("vkGetPipelinePropertiesEXT: duplicate "
                      "VkPipelinePropertiesIdentifierEXT in output pNext "
                      "chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (unknown) {
            ICD_ERROR("vkGetPipelinePropertiesEXT: unsupported structure in "
                      "output pNext chain (VkPipelinePropertiesIdentifierEXT "
                      "pNext must be NULL)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        ICD_ERROR("vkGetPipelinePropertiesEXT: output pNext must be NULL");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!pPipelineInfo->pipeline) {
        ICD_ERROR("vkGetPipelinePropertiesEXT: pipeline must not be "
                  "VK_NULL_HANDLE");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPipeline_T* p =
        reinterpret_cast<VkPipeline_T*>(pPipelineInfo->pipeline);
    if (!is_obj(&p->h, ObjType::Pipeline) || p->device != d) {
        ICD_ERROR("vkGetPipelinePropertiesEXT: invalid pipeline handle or "
                  "pipeline was not created with device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    uint8_t identifier[VK_UUID_SIZE];
    compute_pipeline_identifier(p, identifier);
    auto* out =
        reinterpret_cast<VkPipelinePropertiesIdentifierEXT*>(
            pPipelineProperties);
    std::memcpy(out->pipelineIdentifier, identifier, VK_UUID_SIZE);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPipelineExecutablePropertiesKHR(
    VkDevice device, const VkPipelineInfoKHR* pPipelineInfo,
    uint32_t* pExecutableCount,
    VkPipelineExecutablePropertiesKHR* pProperties) {
    const char* api = "vkGetPipelineExecutablePropertiesKHR";
    VkDevice_T* d = nullptr;
    VkResult rr = pipeline_executable_device_enabled(device, api, &d);
    if (rr != VK_SUCCESS) return rr;
    if (!pPipelineInfo) {
        ICD_ERROR("%s: pPipelineInfo must not be null", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pPipelineInfo->sType != VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR) {
        ICD_ERROR("%s: pPipelineInfo->sType must be "
                  "VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pPipelineInfo->pNext != nullptr) {
        // VUID-VkPipelineInfoKHR-pNext-pNext requires pNext to be NULL.
        ICD_ERROR("%s: VkPipelineInfoKHR pNext must be NULL", api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!pPipelineInfo->pipeline) {
        ICD_ERROR("%s: pipeline must not be VK_NULL_HANDLE", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPipeline_T* p =
        reinterpret_cast<VkPipeline_T*>(pPipelineInfo->pipeline);
    if (!is_obj(&p->h, ObjType::Pipeline) || p->device != d) {
        // VUID-vkGetPipelineExecutablePropertiesKHR-pipeline-03271.
        ICD_ERROR("%s: invalid pipeline handle or pipeline was not created "
                  "with device", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!pExecutableCount) {
        ICD_ERROR("%s: pExecutableCount must not be null", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const std::vector<PipelineExecutableView> execs =
        collect_pipeline_executables(p);
    const uint32_t count = static_cast<uint32_t>(execs.size());
    if (!pProperties) {
        *pExecutableCount = count;
        return VK_SUCCESS;
    }
    const uint32_t capacity = *pExecutableCount;
    const uint32_t write_count = std::min(capacity, count);
    // Validate every output structure before writing any entry or count so a
    // malformed array leaves all caller memory untouched.
    for (uint32_t i = 0; i < write_count; ++i) {
        if (pProperties[i].sType !=
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR) {
            ICD_ERROR("%s: pProperties[%u].sType must be "
                      "VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR",
                      api, i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        rr = validate_output_pnext_null(
            pProperties[i].pNext,
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR, api);
        if (rr != VK_SUCCESS) return rr;
    }
    for (uint32_t i = 0; i < write_count; ++i) {
        VkPipelineExecutablePropertiesKHR& out = pProperties[i];
        const PipelineExecutableView& ex = execs[i];
        out.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        out.pNext = nullptr;
        out.stages = ex.stages;
        write_bounded_description(out.name, executable_name(ex));
        write_bounded_description(out.description,
                                  executable_description(ex));
        out.subgroupSize = ex.kernel ? ex.kernel->lanes : 0u;
    }
    *pExecutableCount = write_count;
    // VUID-vkGetPipelineExecutablePropertiesKHR-pProperties-parameter and
    // the command description require VK_INCOMPLETE when the caller's array
    // is smaller than the available executable count.
    return capacity < count ? VK_INCOMPLETE : VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPipelineExecutableStatisticsKHR(
    VkDevice device, const VkPipelineExecutableInfoKHR* pExecutableInfo,
    uint32_t* pStatisticCount,
    VkPipelineExecutableStatisticKHR* pStatistics) {
    const char* api = "vkGetPipelineExecutableStatisticsKHR";
    VkDevice_T* d = nullptr;
    VkResult rr = pipeline_executable_device_enabled(device, api, &d);
    if (rr != VK_SUCCESS) return rr;
    VkPipeline_T* p = nullptr;
    std::vector<PipelineExecutableView> execs;
    rr = resolve_executable_info(d, api, pExecutableInfo, &p, &execs);
    if (rr != VK_SUCCESS) return rr;
    if (!p->capture_statistics) {
        // VUID-vkGetPipelineExecutableStatisticsKHR-pipeline-03274.
        ICD_ERROR("%s: pipeline was not created with "
                  "VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR", api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!pStatisticCount) {
        ICD_ERROR("%s: pStatisticCount must not be null", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const std::vector<PipelineStatisticSpec> stats =
        collect_executable_statistics(
            execs[pExecutableInfo->executableIndex].kernel);
    const uint32_t count = static_cast<uint32_t>(stats.size());
    if (!pStatistics) {
        *pStatisticCount = count;
        return VK_SUCCESS;
    }
    const uint32_t capacity = *pStatisticCount;
    const uint32_t write_count = std::min(capacity, count);
    for (uint32_t i = 0; i < write_count; ++i) {
        if (pStatistics[i].sType !=
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR) {
            ICD_ERROR("%s: pStatistics[%u].sType must be "
                      "VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR",
                      api, i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        rr = validate_output_pnext_null(
            pStatistics[i].pNext,
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR, api);
        if (rr != VK_SUCCESS) return rr;
    }
    for (uint32_t i = 0; i < write_count; ++i) {
        VkPipelineExecutableStatisticKHR& out = pStatistics[i];
        const PipelineStatisticSpec& spec = stats[i];
        out.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        out.pNext = nullptr;
        write_bounded_description(out.name, spec.name);
        write_bounded_description(out.description, spec.description);
        out.format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
        out.value = {};
        out.value.u64 = spec.value;
    }
    *pStatisticCount = write_count;
    return capacity < count ? VK_INCOMPLETE : VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPipelineExecutableInternalRepresentationsKHR(
    VkDevice device, const VkPipelineExecutableInfoKHR* pExecutableInfo,
    uint32_t* pInternalRepresentationCount,
    VkPipelineExecutableInternalRepresentationKHR*
        pInternalRepresentations) {
    const char* api =
        "vkGetPipelineExecutableInternalRepresentationsKHR";
    VkDevice_T* d = nullptr;
    VkResult rr = pipeline_executable_device_enabled(device, api, &d);
    if (rr != VK_SUCCESS) return rr;
    VkPipeline_T* p = nullptr;
    std::vector<PipelineExecutableView> execs;
    rr = resolve_executable_info(d, api, pExecutableInfo, &p, &execs);
    if (rr != VK_SUCCESS) return rr;
    if (!p->capture_internal_representations) {
        // VUID-vkGetPipelineExecutableInternalRepresentationsKHR-pipeline-03278.
        ICD_ERROR("%s: pipeline was not created with "
                  "VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR",
                  api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!pInternalRepresentationCount) {
        ICD_ERROR("%s: pInternalRepresentationCount must not be null", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const std::vector<InternalRepresentationSpec> reps =
        collect_internal_representations(
            execs[pExecutableInfo->executableIndex]);
    const uint32_t count = static_cast<uint32_t>(reps.size());
    if (!pInternalRepresentations) {
        *pInternalRepresentationCount = count;
        return VK_SUCCESS;
    }
    const uint32_t capacity = *pInternalRepresentationCount;
    const uint32_t write_count = std::min(capacity, count);
    // Validate all output structures and destination buffers before any
    // write so an undersized pData buffer fails cleanly without overflow.
    for (uint32_t i = 0; i < write_count; ++i) {
        const VkPipelineExecutableInternalRepresentationKHR& out =
            pInternalRepresentations[i];
        if (out.sType !=
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR) {
            ICD_ERROR("%s: pInternalRepresentations[%u].sType must be "
                      "VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_"
                      "REPRESENTATION_KHR",
                      api, i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        rr = validate_output_pnext_null(
            out.pNext,
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR,
            api);
        if (rr != VK_SUCCESS) return rr;
        if (out.pData != nullptr && out.dataSize < reps[i].size) {
            ICD_ERROR("%s: pInternalRepresentations[%u].dataSize %zu is "
                      "smaller than the %zu-byte representation",
                      api, i, out.dataSize, reps[i].size);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    for (uint32_t i = 0; i < write_count; ++i) {
        VkPipelineExecutableInternalRepresentationKHR& out =
            pInternalRepresentations[i];
        const InternalRepresentationSpec& rep = reps[i];
        out.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        out.pNext = nullptr;
        write_bounded_description(out.name, rep.name);
        write_bounded_description(out.description, rep.description);
        out.isText = rep.is_text ? VK_TRUE : VK_FALSE;
        if (out.pData != nullptr) {
            if (rep.size != 0)
                std::memcpy(out.pData, rep.data, rep.size);
            out.dataSize = rep.size;
        } else {
            out.dataSize = rep.size;
        }
    }
    *pInternalRepresentationCount = write_count;
    return capacity < count ? VK_INCOMPLETE : VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyPipeline(VkDevice device, VkPipeline pipeline,
                  const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !pipeline) return;
    VkPipeline_T* p = reinterpret_cast<VkPipeline_T*>(pipeline);
    if (is_obj(&p->h, ObjType::Pipeline)) {
        if (p->layout) {
            VkPipelineLayout_T* l = p->layout;
            p->layout = nullptr;
            if (l->pipeline_refs > 0) --l->pipeline_refs;
            if (l->destroyed && l->pipeline_refs == 0) {
                if (p->device) {
                    auto& retired = p->device->retired_pipeline_layouts;
                    retired.erase(
                        std::remove(retired.begin(), retired.end(), l),
                        retired.end());
                }
                dispose_pipeline_layout_storage(l);
            }
        }
        free_obj(p);
    }
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineCache(
    VkDevice device, const VkPipelineCacheCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkPipelineCache* pPipelineCache) {
    if (!valid_device(device) || !pPipelineCache)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!pCreateInfo ||
        pCreateInfo->sType != VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO ||
        pCreateInfo->pNext ||
        (pCreateInfo->flags &
         ~VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT) != 0 ||
        (pCreateInfo->initialDataSize > 0 && !pCreateInfo->pInitialData)) {
        ICD_ERROR("vkCreatePipelineCache: invalid create info or "
                  "unsupported pNext/flags (only "
                  "EXTERNALLY_SYNCHRONIZED_BIT is accepted)");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    VkPipelineCache_T* c =
        new_obj_alloc<VkPipelineCache_T>(pAllocator);
    if (!c) return VK_ERROR_OUT_OF_HOST_MEMORY;
    c->h.type = ObjType::PipelineCache;
    c->device = d;
    // Fixed 32-byte Vulkan cache header: length(4), version(4), vendorID(4),
    // deviceID(4), pipelineCacheUUID(16).  initialData is validated by the
    // ICD contract but not replayed into compiled pipelines.
    const uint32_t header[4] = {32u, 1u, d->props.vendorID,
                                d->props.deviceID};
    c->data.resize(32);
    std::memcpy(c->data.data(), header, 16);
    std::memcpy(c->data.data() + 16, d->props.pipelineCacheUUID,
                VK_UUID_SIZE);
    *pPipelineCache = reinterpret_cast<VkPipelineCache>(c);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineCache(
    VkDevice device, VkPipelineCache pipelineCache,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !pipelineCache) return;
    VkPipelineCache_T* c = reinterpret_cast<VkPipelineCache_T*>(pipelineCache);
    if (is_obj(&c->h, ObjType::PipelineCache)) free_obj(c);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetPipelineCacheData(
    VkDevice device, VkPipelineCache pipelineCache, size_t* pDataSize,
    void* pData) {
    if (!valid_device(device) || !pDataSize)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkPipelineCache_T* c = reinterpret_cast<VkPipelineCache_T*>(pipelineCache);
    if (!is_obj(&c->h, ObjType::PipelineCache) || c->device != device) {
        ICD_ERROR("vkGetPipelineCacheData: invalid pipeline cache");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    constexpr size_t kCacheHeaderBytes = 32;
    const size_t size = c->data.size();
    if (!pData) {
        *pDataSize = size;
        return VK_SUCCESS;
    }
    // If even the fixed 32-byte cache header does not fit, Vulkan requires
    // no bytes to be written and pDataSize to be set to zero.
    if (*pDataSize < kCacheHeaderBytes) {
        *pDataSize = 0;
        return VK_INCOMPLETE;
    }
    const size_t copy = std::min(*pDataSize, size);
    std::memcpy(pData, c->data.data(), copy);
    if (*pDataSize < size) {
        *pDataSize = copy;
        return VK_INCOMPLETE;
    }
    *pDataSize = size;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkMergePipelineCaches(
    VkDevice device, VkPipelineCache dstCache, uint32_t srcCacheCount,
    const VkPipelineCache* pSrcCaches) {
    if (!valid_device(device) || !dstCache)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkPipelineCache_T* dst =
        reinterpret_cast<VkPipelineCache_T*>(dstCache);
    if (!is_obj(&dst->h, ObjType::PipelineCache) || dst->device != device) {
        ICD_ERROR("vkMergePipelineCaches: invalid destination pipeline cache");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (srcCacheCount > 0 && !pSrcCaches) {
        ICD_ERROR("vkMergePipelineCaches: null pSrcCaches with count %u",
                  srcCacheCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    for (uint32_t i = 0; i < srcCacheCount; ++i) {
        VkPipelineCache_T* src =
            reinterpret_cast<VkPipelineCache_T*>(pSrcCaches[i]);
        if (!src || !is_obj(&src->h, ObjType::PipelineCache) ||
            src->device != device) {
            ICD_ERROR("vkMergePipelineCaches: invalid source pipeline cache "
                      "%u", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (src == dst) {
            ICD_ERROR("vkMergePipelineCaches: destination cache appears in "
                      "pSrcCaches[%u]", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    // Bounded cache payload: each cache carries only the fixed header, which
    // is identical for caches of the same device, so merging has no
    // additional serialized blobs to combine.
    return VK_SUCCESS;
}
