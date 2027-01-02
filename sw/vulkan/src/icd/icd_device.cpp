// Device creation, device lifetime, and device properties.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateDevice(VkPhysicalDevice physicalDevice,
               const VkDeviceCreateInfo* pCreateInfo,
               const VkAllocationCallbacks* pAllocator, VkDevice* pDevice) {
    aurora::trace::Span trace_span(
        "vkCreateDevice",
        aurora::trace::Args()
            .num("extensionCount",
                 pCreateInfo ? pCreateInfo->enabledExtensionCount : 0)
            .num("queueCreateInfoCount",
                 pCreateInfo ? pCreateInfo->queueCreateInfoCount : 0));
    if (!is_obj(reinterpret_cast<ObjHeader*>(physicalDevice),
                ObjType::PhysicalDevice))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!pCreateInfo || !pDevice) return VK_ERROR_INITIALIZATION_FAILED;
    VkPhysicalDevice_T* phys_dev =
        reinterpret_cast<VkPhysicalDevice_T*>(physicalDevice);
    const uint32_t instance_api_version = phys_dev->instance_api_version;
    bool mirror_clamp_ext_enabled = false;
    bool external_memory_ext_enabled = false;
    bool external_memory_fd_ext_enabled = false;
    bool timeline_semaphore_ext_enabled = false;
    bool shader_draw_parameters_ext_enabled = false;
    bool device_group_ext_enabled = false;
    if (pCreateInfo->enabledExtensionCount > 0 &&
        !pCreateInfo->ppEnabledExtensionNames) {
        ICD_ERROR("vkCreateDevice: null ppEnabledExtensionNames");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    bool ycbcr_ext_enabled = false;
    bool host_query_reset_ext_enabled = false;
    bool sampler_filter_minmax_ext_enabled = false;
    std::set<std::string> enabled_ext_names;
    for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
        const char* name = pCreateInfo->ppEnabledExtensionNames[i];
        if (!find_device_extension(name)) {
            ICD_ERROR("vkCreateDevice: device extension '%s' is not supported",
                      name);
            return VK_ERROR_EXTENSION_NOT_PRESENT;
        }
        enabled_ext_names.insert(name);
        if (std::strcmp(name, "VK_KHR_sampler_mirror_clamp_to_edge") == 0)
            mirror_clamp_ext_enabled = true;
        if (std::strcmp(name, "VK_KHR_external_memory") == 0)
            external_memory_ext_enabled = true;
        if (std::strcmp(name, "VK_KHR_external_memory_fd") == 0)
            external_memory_fd_ext_enabled = true;
        if (std::strcmp(name, "VK_KHR_timeline_semaphore") == 0)
            timeline_semaphore_ext_enabled = true;
        if (std::strcmp(name, "VK_KHR_shader_draw_parameters") == 0)
            shader_draw_parameters_ext_enabled = true;
        if (std::strcmp(name, "VK_KHR_sampler_ycbcr_conversion") == 0)
            ycbcr_ext_enabled = true;
        if (std::strcmp(name, "VK_KHR_device_group") == 0)
            device_group_ext_enabled = true;
        if (std::strcmp(name, "VK_EXT_host_query_reset") == 0)
            host_query_reset_ext_enabled = true;
        if (std::strcmp(name, "VK_EXT_sampler_filter_minmax") == 0)
            sampler_filter_minmax_ext_enabled = true;
    }
    const bool core_1_1_instance =
        phys_dev->instance_api_version >= VK_API_VERSION_1_1;
    if (device_group_ext_enabled && !core_1_1_instance &&
        !phys_dev->device_group_creation_enabled) {
        ICD_ERROR("vkCreateDevice: VK_KHR_device_group on a Vulkan 1.0 "
                  "instance requires the VK_KHR_device_group_creation "
                  "instance extension");
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    // Spec section 55.6: enabling a device extension requires every extension
    // or core version it depends on to be enabled/supported at device-create
    // time.  Validate all requested extensions before inspecting their
    // individual fields so the result is order-independent.
    for (const std::string& ext : enabled_ext_names) {
        std::string missing;
        if (!aurora_icd::extension_dependencies_satisfied(
                ext.c_str(), instance_api_version,
                phys_dev->instance_extensions, enabled_ext_names, &missing)) {
            ICD_ERROR("vkCreateDevice: device extension '%s' requires '%s'",
                      ext.c_str(), missing.c_str());
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (external_memory_ext_enabled &&
        !phys_dev->external_memory_capabilities) {
        ICD_ERROR("vkCreateDevice: VK_KHR_external_memory requires a Vulkan "
                  "1.1 instance or the enabled "
                  "VK_KHR_external_memory_capabilities instance extension");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (external_memory_fd_ext_enabled) {
        if (!phys_dev->external_memory_capabilities) {
            ICD_ERROR("vkCreateDevice: VK_KHR_external_memory_fd requires "
                      "external memory capabilities (Vulkan 1.1 instance or "
                      "VK_KHR_external_memory_capabilities)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!core_1_1_instance && !external_memory_ext_enabled) {
            ICD_ERROR("vkCreateDevice: VK_KHR_external_memory_fd requires "
                      "VK_KHR_external_memory on a Vulkan 1.0 instance");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (pCreateInfo->enabledLayerCount > 0) {
        ICD_ERROR("vkCreateDevice: device layers are not supported");
        return VK_ERROR_LAYER_NOT_PRESENT;
    }
    if (pCreateInfo->queueCreateInfoCount == 0) {
        ICD_ERROR("vkCreateDevice: at least one queue create info is "
                  "required");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!pCreateInfo->pQueueCreateInfos) {
        ICD_ERROR("vkCreateDevice: null pQueueCreateInfos");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // Flatten the requested queue list; family 0 advertises queueCount=2 so a
    // device can own one protected-capable queue list and one unprotected queue
    // list (with independent queueIndex spaces per flags value).
    // VK_KHR_global_priority / VK_EXT_global_priority specifies one
    // system-wide priority per VkDeviceQueueCreateInfo through its pNext
    // chain.
    std::vector<VkDeviceQueueCreateFlags> requested_queue_flags;
    std::vector<VkQueueGlobalPriorityKHR> requested_queue_priorities;
    requested_queue_flags.reserve(2);
    requested_queue_priorities.reserve(2);
    bool queue_protected_requested = false;
    bool queue_create_unprotected_seen = false;
    bool queue_create_protected_seen = false;
    bool queue_global_priority_seen = false;
    VkQueueGlobalPriorityKHR queue_global_priority =
        VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
    const bool global_priority_create_ext_enabled =
        enabled_ext_names.count("VK_KHR_global_priority") != 0 ||
        enabled_ext_names.count("VK_EXT_global_priority") != 0;
    for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; ++i) {
        const VkDeviceQueueCreateInfo& q = pCreateInfo->pQueueCreateInfos[i];
        if (q.sType != VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO) {
            ICD_ERROR("vkCreateDevice: queue create info %u has bad sType",
                      i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (q.queueFamilyIndex != 0) {
            ICD_ERROR("vkCreateDevice: queue family %u does not exist",
                      q.queueFamilyIndex);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (q.queueCount > 0 && !q.pQueuePriorities) {
            ICD_ERROR("vkCreateDevice: null pQueuePriorities");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (q.flags & ~(VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT)) {
            ICD_ERROR("vkCreateDevice: unsupported queue create flags 0x%x",
                      static_cast<unsigned>(q.flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (q.queueCount == 0) {
            ICD_ERROR("vkCreateDevice: queue create info %u requests zero "
                      "queues", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        VkQueueGlobalPriorityKHR ci_priority =
            VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
        {
            bool seen_priority_struct = false;
            int chain_count = 0;
            std::vector<const void*> visited;
            visited.push_back(&q);
            const VkBaseInStructure* qs =
                reinterpret_cast<const VkBaseInStructure*>(q.pNext);
            while (qs) {
                if (++chain_count > 16) {
                    ICD_ERROR("vkCreateDevice: queue create info %u has a "
                              "malformed or cyclic pNext chain", i);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                for (const void* seen : visited) {
                    if (seen == qs) {
                        ICD_ERROR("vkCreateDevice: queue create info %u has "
                                  "a cyclic pNext chain", i);
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                }
                visited.push_back(qs);
                if (qs->sType ==
                    VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR) {
                    if (seen_priority_struct) {
                        ICD_ERROR("vkCreateDevice: queue create info %u has "
                                  "duplicate VkDeviceQueueGlobalPriority"
                                  "CreateInfoKHR structures in pNext", i);
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    seen_priority_struct = true;
                    const auto* gp = reinterpret_cast<
                        const VkDeviceQueueGlobalPriorityCreateInfoKHR*>(qs);
                    if (!global_priority_create_ext_enabled) {
                        ICD_ERROR("vkCreateDevice: "
                                  "VkDeviceQueueGlobalPriorityCreateInfoKHR "
                                  "requires VK_KHR_global_priority or "
                                  "VK_EXT_global_priority to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    const VkQueueGlobalPriorityKHR p = gp->globalPriority;
                    if (p != VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR &&
                        p != VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR &&
                        p != VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR &&
                        p != VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR) {
                        ICD_ERROR("vkCreateDevice: queue create info %u has "
                                  "invalid globalPriority enum value %d", i,
                                  static_cast<int>(p));
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    ci_priority = p;
                } else {
                    ICD_ERROR("vkCreateDevice: queue create info %u has "
                              "unsupported pNext structure sType %u", i,
                              static_cast<unsigned>(qs->sType));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                qs = qs->pNext;
            }
        }
        if (!queue_global_priority_seen) {
            queue_global_priority_seen = true;
            queue_global_priority = ci_priority;
        } else if (ci_priority != queue_global_priority) {
            ICD_ERROR("vkCreateDevice: VkDeviceCreateInfo elements sharing "
                      "queueFamilyIndex 0 must use the same global priority "
                      "(VUID-VkDeviceCreateInfo-pQueueCreateInfos-06654)");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        {
            const bool ci_protected =
                (q.flags & VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT) != 0;
            bool& seen = ci_protected ? queue_create_protected_seen
                                      : queue_create_unprotected_seen;
            if (seen) {
                ICD_ERROR("vkCreateDevice: queueFamilyIndex 0 appears more "
                          "than once in pQueueCreateInfos with the same "
                          "protection flags (VUID-VkDeviceCreateInfo-"
                          "queueFamilyIndex-02802 allows at most one "
                          "protected and one unprotected entry)");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            seen = true;
        }
        if (q.queueCount >
            g_physical.queue_family.queueCount - requested_queue_flags.size()) {
            ICD_ERROR("vkCreateDevice: queue family 0 has only %u queues "
                      "(requested %zu + %u)",
                      g_physical.queue_family.queueCount,
                      requested_queue_flags.size(), q.queueCount);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if ((q.flags & VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT) != 0)
            queue_protected_requested = true;
        for (uint32_t k = 0; k < q.queueCount; ++k) {
            requested_queue_flags.push_back(q.flags);
            requested_queue_priorities.push_back(ci_priority);
        }
    }
    const bool core_vk12 =
        reinterpret_cast<VkPhysicalDevice_T*>(physicalDevice)
            ->instance_api_version >= VK_API_VERSION_1_2;
    bool robust_requested = false;
    bool robust_buffer_access2_requested = false;
    bool pipeline_robustness_requested = false;
    bool shader_module_identifier_requested = false;
    bool pipeline_properties_identifier_requested = false;
    bool subgroup_size_control_requested = false;
    bool compute_full_subgroups_requested = false;
    bool pipeline_executable_info_requested = false;
    bool subpass_merge_feedback_requested = false;
    bool robust_image_access_requested = false;
    bool robust_image_access2_requested = false;
    bool null_requested = false;
    bool inherited_conditional_requested = false;
    bool bda_requested = false;
    bool variable_pointers_storage_buffer_requested = false;
    bool variable_pointers_requested = false;
    bool pipeline_stats_requested = false;
    bool sampler_filter_minmax_requested = false;
    bool sampler_mirror_clamp_requested = false;
    bool v12_feature_struct_present = false;
    bool v12_sampler_mirror_clamp = false;
    bool v12_descriptor_indexing = false;
    bool di_shader_storage_buffer_nonuniform = false;
    bool di_shader_storage_image_nonuniform = false;
    bool di_uniform_buffer_uab = false;
    bool di_sampled_image_uab = false;
    bool di_storage_image_uab = false;
    bool di_storage_buffer_uab = false;
    bool di_uniform_texel_uab = false;
    bool di_storage_texel_uab = false;
    bool di_update_unused_while_pending = false;
    bool di_partially_bound = false;
    bool di_variable_descriptor_count = false;
    bool di_runtime_descriptor_array = false;
    bool sampler_ycbcr_requested = false;
    bool v11_sampler_ycbcr = false;
    bool ycbcr_2plane444_requested = false;
    bool ycbcr_image_arrays_requested = false;
    bool format_a4r4g4b4_requested = false;
    bool format_a4b4g4r4_requested = false;
    bool format_rgba10x6_requested = false;
    bool inherited_queries_requested = false;
    bool occlusion_query_precise_requested = false;
    bool index_type_uint8_requested = false;
    bool primitive_topology_list_restart_requested = false;
    bool extended_dynamic_state_requested = false;
    bool extended_dynamic_state2_requested = false;
    bool extended_dynamic_state2_logic_op_requested = false;
    bool vertex_input_dynamic_state_requested = false;
    bool legacy_vertex_attributes_requested = false;
    bool eds3_depth_clamp_enable_requested = false;
    bool eds3_polygon_mode_requested = false;
    bool eds3_sample_mask_requested = false;
    bool eds3_alpha_to_coverage_enable_requested = false;
    bool eds3_alpha_to_one_enable_requested = false;
    bool eds3_logic_op_enable_requested = false;
    bool eds3_color_blend_enable_requested = false;
    bool eds3_color_blend_equation_requested = false;
    bool eds3_color_write_mask_requested = false;
    bool eds3_provoking_vertex_mode_requested = false;
    bool eds3_depth_clip_enable_requested = false;
    bool eds3_depth_clip_negative_one_to_one_requested = false;
    bool color_write_enable_requested = false;
    bool provoking_vertex_last_requested = false;
    bool imageless_framebuffer_requested = false;
    bool fragment_stores_enabled = false;
    bool scalar_block_layout_enabled = false;
    bool uniform_buffer_standard_layout_enabled = false;
    bool shader_demote_enabled = false;
    bool shader_terminate_enabled = false;
    bool shader_zero_initialize_enabled = false;
    bool depth_clamp_enabled = false;
    bool depth_clip_control_requested = false;
    bool depth_clip_enable_requested = false;
    bool depth_clamp_zero_one_requested = false;
    bool depth_clamp_control_requested = false;
    bool non_seamless_cube_map_requested = false;
    bool texel_buffer_alignment_requested = false;
    bool image_sliced_view_of_3d_requested = false;
    bool image_view_min_lod_requested = false;
    bool image_2d_view_of_3d_requested = false;
    bool sampler_2d_view_of_3d_requested = false;
    bool depth_bias_control_requested = false;
    bool least_representable_value_force_unorm_requested = false;
    bool float_representation_requested = false;
    bool depth_bias_exact_requested = false;
    bool depth_bias_clamp_enabled = false;
    bool fill_mode_non_solid_enabled = false;
    bool large_points_enabled = false;
    bool independent_blend_enabled = false;
    bool dual_src_blend_enabled = false;
    bool logic_op_enabled = false;
    bool multi_viewport_enabled = false;
    bool shader_output_viewport_index_requested = false;
    bool shader_output_layer_requested = false;
    bool shader_draw_parameters_requested = false;
    bool v11_feature_struct_present = false;
    bool v11_shader_draw_parameters = false;
    bool storage_buffer_16bit_access_requested = false;
    bool uniform_and_storage_buffer_16bit_access_requested = false;
    bool storage_push_constant_16_requested = false;
    bool multi_draw_indirect_enabled = false;
    bool draw_indirect_first_instance_enabled = false;
    bool multi_draw_requested = false;
    bool vertex_attribute_divisor_requested = false;
    bool vertex_attribute_zero_divisor_requested = false;
    bool storage_input_output_16_requested = false;
    bool shader_float16_requested = false;
    bool shader_int16_requested = false;
    bool shader_int8_requested = false;
    bool shader_buffer_int64_atomics_requested = false;
    bool shader_shared_int64_atomics_requested = false;
    bool shader_buffer_float32_atomics_requested = false;
    bool shader_buffer_float32_atomic_add_requested = false;
    bool shader_buffer_float32_atomic_minmax_requested = false;
    bool shader_shared_float32_atomics_requested = false;
    bool shader_shared_float32_atomic_add_requested = false;
    bool shader_shared_float32_atomic_minmax_requested = false;
    bool shader_image_float32_atomics_requested = false;
    bool shader_image_float32_atomic_add_requested = false;
    bool shader_image_float32_atomic_minmax_requested = false;
    bool shader_subgroup_rotate_requested = false;
    bool shader_subgroup_rotate_clustered_requested = false;
    bool shader_subgroup_uniform_control_flow_requested = false;
    bool shader_maximal_reconvergence_requested = false;
    bool shader_expect_assume_requested = false;
    bool shader_relaxed_extended_instruction_requested = false;
    bool shader_replicated_composites_requested = false;
    bool shader_float_controls2_requested = false;
    bool workgroup_memory_explicit_layout_requested = false;
    bool workgroup_memory_explicit_layout_scalar_requested = false;
    bool line_rasterization_rectangular_requested = false;
    bool global_priority_query_requested = false;
    bool shader_image_gather_extended_requested = false;
    bool shader_clip_distance_requested = false;
    bool shader_cull_distance_requested = false;
    bool shader_resource_min_lod_requested = false;
    bool image_cube_array_requested = false;
    auto capture_raster_features = [&](VkPhysicalDeviceFeatures& f) {
        if (f.multiDrawIndirect == VK_TRUE) multi_draw_indirect_enabled = true;
        if (f.drawIndirectFirstInstance == VK_TRUE)
            draw_indirect_first_instance_enabled = true;
        f.multiDrawIndirect = VK_FALSE;
        f.drawIndirectFirstInstance = VK_FALSE;
        if (f.depthClamp == VK_TRUE) depth_clamp_enabled = true;
        if (f.depthBiasClamp == VK_TRUE) depth_bias_clamp_enabled = true;
        if (f.fillModeNonSolid == VK_TRUE) fill_mode_non_solid_enabled = true;
        if (f.largePoints == VK_TRUE) large_points_enabled = true;
        if (f.independentBlend == VK_TRUE) independent_blend_enabled = true;
        if (f.dualSrcBlend == VK_TRUE) dual_src_blend_enabled = true;
        if (f.logicOp == VK_TRUE) logic_op_enabled = true;
        if (f.multiViewport == VK_TRUE) multi_viewport_enabled = true;
        f.depthClamp = VK_FALSE;
        f.depthBiasClamp = VK_FALSE;
        f.fillModeNonSolid = VK_FALSE;
        f.largePoints = VK_FALSE;
        f.independentBlend = VK_FALSE;
        f.dualSrcBlend = VK_FALSE;
        f.logicOp = VK_FALSE;
        f.multiViewport = VK_FALSE;
    };
    if (pCreateInfo->pEnabledFeatures) {
        VkPhysicalDeviceFeatures f = *pCreateInfo->pEnabledFeatures;
        robust_requested = f.robustBufferAccess == VK_TRUE;
        pipeline_stats_requested = f.pipelineStatisticsQuery == VK_TRUE;
        inherited_queries_requested = f.inheritedQueries == VK_TRUE;
        occlusion_query_precise_requested =
            f.occlusionQueryPrecise == VK_TRUE;
        fragment_stores_enabled = f.fragmentStoresAndAtomics == VK_TRUE;
        shader_int16_requested = f.shaderInt16 == VK_TRUE;
        shader_image_gather_extended_requested =
            f.shaderImageGatherExtended == VK_TRUE;
        shader_clip_distance_requested = f.shaderClipDistance == VK_TRUE;
        shader_cull_distance_requested = f.shaderCullDistance == VK_TRUE;
        shader_resource_min_lod_requested =
            f.shaderResourceMinLod == VK_TRUE;
        image_cube_array_requested = f.imageCubeArray == VK_TRUE;
        capture_raster_features(f);
        // The optional core features that are executed: dynamic indexing of
        // buffer/image descriptor arrays, robust buffer access, precise
        // occlusion queries and pipeline-statistics queries.
        f.robustBufferAccess = VK_FALSE;
        f.shaderStorageBufferArrayDynamicIndexing = VK_FALSE;
        f.shaderSampledImageArrayDynamicIndexing = VK_FALSE;
        f.shaderStorageImageArrayDynamicIndexing = VK_FALSE;
        f.occlusionQueryPrecise = VK_FALSE;
        f.pipelineStatisticsQuery = VK_FALSE;
        f.inheritedQueries = VK_FALSE;
        f.sampleRateShading = VK_FALSE;
        f.shaderInt64 = VK_FALSE;
        f.shaderInt16 = VK_FALSE;
        f.shaderStorageImageExtendedFormats = VK_FALSE;
        f.shaderImageGatherExtended = VK_FALSE;
        f.shaderClipDistance = VK_FALSE;
        f.shaderCullDistance = VK_FALSE;
        f.shaderResourceMinLod = VK_FALSE;
        f.imageCubeArray = VK_FALSE;
        f.alphaToOne = VK_FALSE;
        f.wideLines = VK_FALSE;
        f.textureCompressionASTC_LDR = VK_FALSE;
        f.fragmentStoresAndAtomics = VK_FALSE;
        f.vertexPipelineStoresAndAtomics = VK_FALSE;
        const unsigned char* p = reinterpret_cast<const unsigned char*>(&f);
        for (size_t i = 0; i < sizeof f; ++i) {
            if (p[i] != 0) {
                ICD_ERROR("vkCreateDevice: an optional VkPhysicalDeviceFeature "
                          "outside robustBufferAccess/descriptor-array "
                          "dynamic indexing/occlusionQueryPrecise is not "
                          "supported by the Aurora Vulkan ICD");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }
    auto nonzero = [](const void* p, size_t n) {
        const unsigned char* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i)
            if (b[i] != 0) return true;
        return false;
    };
    bool timeline_enabled = false;
    bool timeline_feature_specified = false;
    bool sync2_requested = false;
    bool conditional_enabled = false;
    bool separate_ds_layouts_requested = false;
    bool host_query_reset_requested = false;
    bool maintenance4_requested = false;
    bool maintenance5_requested = false;
    // A feature struct inside VkPhysicalDeviceFeatures2.pNext is visited by
    // both the nested-chain loop and the outer pNext walk in this function,
    // so deduplicate by pointer but reject distinct duplicate structs.
    std::set<const void*> maintenance5_feature_structs;
    bool maintenance6_requested = false;
    bool maintenance7_requested = false;
    bool memory_priority_requested = false;
    bool image_compression_control_requested = false;
    bool private_data_requested = false;
    bool pipeline_cache_control_requested = false;
    uint64_t private_data_reserved = 0;
    bool inline_uniform_block_requested = false;
    bool inline_block_uab_requested = false;
    bool multiview_requested = false;
    bool protected_memory_requested = false;
    bool pipeline_protected_access_requested = false;
    bool mutable_descriptor_type_requested = false;
    bool device_group_info_seen = false;
    auto feature_gating_ok = [&](bool requested, const char* extension,
                                 uint32_t core_version, const char* name) {
        if (!requested) return true;
        if (instance_api_version >= core_version) return true;
        if (extension && enabled_ext_names.count(extension)) return true;
        ICD_ERROR("vkCreateDevice: feature %s requires Vulkan %u.%u or the "
                  "enabled %s extension", name,
                  VK_API_VERSION_MAJOR(core_version),
                  VK_API_VERSION_MINOR(core_version),
                  extension ? extension : "(none)");
        return false;
    };
    auto capture_subgroup_size_control =
        [&](const VkPhysicalDeviceSubgroupSizeControlFeatures* f)
        -> VkResult {
        if ((f->subgroupSizeControl != VK_FALSE &&
             f->subgroupSizeControl != VK_TRUE) ||
            (f->computeFullSubgroups != VK_FALSE &&
             f->computeFullSubgroups != VK_TRUE)) {
            ICD_ERROR("vkCreateDevice: subgroupSizeControl and "
                      "computeFullSubgroups must be boolean values");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!feature_gating_ok(
                f->subgroupSizeControl || f->computeFullSubgroups,
                "VK_EXT_subgroup_size_control", VK_API_VERSION_1_3,
                "subgroupSizeControl/computeFullSubgroups"))
            return VK_ERROR_FEATURE_NOT_PRESENT;
        if (f->subgroupSizeControl) subgroup_size_control_requested = true;
        if (f->computeFullSubgroups)
            compute_full_subgroups_requested = true;
        return VK_SUCCESS;
    };
    auto capture_maintenance6 =
        [&](const VkPhysicalDeviceMaintenance6FeaturesKHR* f) -> VkResult {
        if (f->maintenance6 != VK_FALSE &&
            f->maintenance6 != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: maintenance6 must be a boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->maintenance6 == VK_TRUE) {
            if (!feature_gating_ok(
                    true, "VK_KHR_maintenance6",
                    VK_MAKE_API_VERSION(0, 1, 4, 0), "maintenance6"))
                return VK_ERROR_FEATURE_NOT_PRESENT;
            maintenance6_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_maintenance7 =
        [&](const VkPhysicalDeviceMaintenance7FeaturesKHR* f) -> VkResult {
        if (f->maintenance7 != VK_FALSE &&
            f->maintenance7 != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: maintenance7 must be a boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->maintenance7 == VK_TRUE) {
            if (enabled_ext_names.count("VK_KHR_maintenance7") == 0) {
                ICD_ERROR("vkCreateDevice: maintenance7 requires the "
                          "VK_KHR_maintenance7 extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            maintenance7_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_maintenance5 =
        [&](const VkPhysicalDeviceMaintenance5FeaturesKHR* f) -> VkResult {
        if (!maintenance5_feature_structs.insert(f).second) {
            // Same pointer revisited by the nested/outer walk above.
        } else if (maintenance5_feature_structs.size() > 1) {
            ICD_ERROR("vkCreateDevice: duplicate "
                      "VkPhysicalDeviceMaintenance5FeaturesKHR in pNext");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (f->maintenance5 != VK_FALSE &&
            f->maintenance5 != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: maintenance5 must be a boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->maintenance5 == VK_TRUE) {
            if (enabled_ext_names.count("VK_KHR_maintenance5") == 0) {
                ICD_ERROR("vkCreateDevice: maintenance5 requires the "
                          "VK_KHR_maintenance5 extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            maintenance5_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_memory_priority =
        [&](const VkPhysicalDeviceMemoryPriorityFeaturesEXT* f) -> VkResult {
        if (f->memoryPriority != VK_FALSE &&
            f->memoryPriority != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: memoryPriority must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->memoryPriority == VK_TRUE) {
            if (enabled_ext_names.count("VK_EXT_memory_priority") == 0) {
                ICD_ERROR("vkCreateDevice: memoryPriority requires the "
                          "VK_EXT_memory_priority extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            memory_priority_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_image_compression_control =
        [&](const VkPhysicalDeviceImageCompressionControlFeaturesEXT* f)
        -> VkResult {
        if (f->imageCompressionControl != VK_FALSE &&
            f->imageCompressionControl != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: imageCompressionControl must be a "
                      "boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->imageCompressionControl == VK_TRUE) {
            if (enabled_ext_names.count(
                    "VK_EXT_image_compression_control") == 0) {
                ICD_ERROR("vkCreateDevice: imageCompressionControl requires "
                          "the VK_EXT_image_compression_control extension to "
                          "be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            image_compression_control_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_vulkan13_features =
        [&](const VkPhysicalDeviceVulkan13Features* f) -> VkResult {
        if (instance_api_version < VK_API_VERSION_1_3) {
            ICD_ERROR("vkCreateDevice: VkPhysicalDeviceVulkan13Features "
                      "requires a Vulkan 1.3 instance");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        VkPhysicalDeviceVulkan13Features allowed{};
        allowed.synchronization2 = VK_TRUE;
        if (f->synchronization2) sync2_requested = true;
        allowed.shaderIntegerDotProduct = VK_TRUE;
        allowed.textureCompressionASTC_HDR = VK_TRUE;
        allowed.dynamicRendering = VK_TRUE;
        if (f->robustImageAccess != VK_FALSE &&
            f->robustImageAccess != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: robustImageAccess must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        allowed.robustImageAccess = VK_TRUE;
        allowed.inlineUniformBlock = VK_TRUE;
        allowed.descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE;
        if (f->robustImageAccess) robust_image_access_requested = true;
        allowed.maintenance4 = VK_TRUE;
        if (f->maintenance4) maintenance4_requested = true;
        allowed.privateData = VK_TRUE;
        if (f->privateData) private_data_requested = true;
        allowed.pipelineCreationCacheControl = VK_TRUE;
        if (f->pipelineCreationCacheControl)
            pipeline_cache_control_requested = true;
        if (f->inlineUniformBlock) inline_uniform_block_requested = true;
        if (f->descriptorBindingInlineUniformBlockUpdateAfterBind)
            inline_block_uab_requested = true;
        allowed.shaderDemoteToHelperInvocation = VK_TRUE;
        allowed.shaderTerminateInvocation = VK_TRUE;
        allowed.shaderZeroInitializeWorkgroupMemory = VK_TRUE;
        if (f->shaderDemoteToHelperInvocation) shader_demote_enabled = true;
        if (f->shaderTerminateInvocation) shader_terminate_enabled = true;
        if (f->shaderZeroInitializeWorkgroupMemory)
            shader_zero_initialize_enabled = true;
        if ((f->subgroupSizeControl != VK_FALSE &&
             f->subgroupSizeControl != VK_TRUE) ||
            (f->computeFullSubgroups != VK_FALSE &&
             f->computeFullSubgroups != VK_TRUE)) {
            ICD_ERROR("vkCreateDevice: subgroupSizeControl and "
                      "computeFullSubgroups must be boolean values");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        allowed.subgroupSizeControl = VK_TRUE;
        allowed.computeFullSubgroups = VK_TRUE;
        if (f->subgroupSizeControl) subgroup_size_control_requested = true;
        if (f->computeFullSubgroups)
            compute_full_subgroups_requested = true;
        const auto* want =
            reinterpret_cast<const VkBool32*>(&f->robustImageAccess);
        const auto* ok =
            reinterpret_cast<const VkBool32*>(&allowed.robustImageAccess);
        const size_t n = sizeof(*f) -
                         offsetof(VkPhysicalDeviceVulkan13Features,
                                  robustImageAccess);
        for (size_t i = 0; i < n / 4; ++i)
            if (want[i] && !ok[i]) {
                ICD_ERROR("vkCreateDevice: a Vulkan 1.3 feature in the "
                          "chain is not supported");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        return VK_SUCCESS;
    };
    auto capture_primitive_topology_list_restart =
        [&](const VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT* f)
        -> VkResult {
        if ((f->primitiveTopologyListRestart != VK_FALSE &&
             f->primitiveTopologyListRestart != VK_TRUE) ||
            (f->primitiveTopologyPatchListRestart != VK_FALSE &&
             f->primitiveTopologyPatchListRestart != VK_TRUE)) {
            ICD_ERROR("vkCreateDevice: primitiveTopologyListRestart and "
                      "primitiveTopologyPatchListRestart must be boolean "
                      "values");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->primitiveTopologyPatchListRestart != VK_FALSE) {
            ICD_ERROR("vkCreateDevice: primitiveTopologyPatchListRestart is "
                      "not supported (patch-list tessellation is outside the "
                      "Aurora graphics subset)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->primitiveTopologyListRestart != VK_FALSE) {
            if (enabled_ext_names.count(
                    "VK_EXT_primitive_topology_list_restart") == 0) {
                ICD_ERROR("vkCreateDevice: primitiveTopologyListRestart "
                          "requires the "
                          "VK_EXT_primitive_topology_list_restart extension "
                          "to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            primitive_topology_list_restart_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_depth_clip_control =
        [&](const VkPhysicalDeviceDepthClipControlFeaturesEXT* f)
        -> VkResult {
        if (f->depthClipControl != VK_FALSE &&
            f->depthClipControl != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: depthClipControl must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->depthClipControl) {
            if (enabled_ext_names.count("VK_EXT_depth_clip_control") == 0) {
                ICD_ERROR("vkCreateDevice: depthClipControl requires the "
                          "VK_EXT_depth_clip_control extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            depth_clip_control_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_depth_clip_enable =
        [&](const VkPhysicalDeviceDepthClipEnableFeaturesEXT* f)
        -> VkResult {
        if (f->depthClipEnable != VK_FALSE &&
            f->depthClipEnable != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: depthClipEnable must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->depthClipEnable) {
            if (enabled_ext_names.count("VK_EXT_depth_clip_enable") == 0) {
                ICD_ERROR("vkCreateDevice: depthClipEnable requires the "
                          "VK_EXT_depth_clip_enable extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            depth_clip_enable_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_depth_clamp_zero_one =
        [&](const VkPhysicalDeviceDepthClampZeroOneFeaturesEXT* f)
        -> VkResult {
        if (f->depthClampZeroOne != VK_FALSE &&
            f->depthClampZeroOne != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: depthClampZeroOne must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->depthClampZeroOne) {
            if (enabled_ext_names.count("VK_EXT_depth_clamp_zero_one") == 0 &&
                enabled_ext_names.count("VK_KHR_depth_clamp_zero_one") == 0) {
                ICD_ERROR("vkCreateDevice: depthClampZeroOne requires the "
                          "VK_EXT_depth_clamp_zero_one or "
                          "VK_KHR_depth_clamp_zero_one extension to be "
                          "enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            depth_clamp_zero_one_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_depth_clamp_control =
        [&](const VkPhysicalDeviceDepthClampControlFeaturesEXT* f)
        -> VkResult {
        if (f->depthClampControl != VK_FALSE &&
            f->depthClampControl != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: depthClampControl must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->depthClampControl) {
            if (enabled_ext_names.count("VK_EXT_depth_clamp_control") == 0) {
                ICD_ERROR("vkCreateDevice: depthClampControl requires the "
                          "VK_EXT_depth_clamp_control extension to be "
                          "enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            depth_clamp_control_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_non_seamless_cube_map =
        [&](const VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT* f)
        -> VkResult {
        if (f->nonSeamlessCubeMap != VK_FALSE &&
            f->nonSeamlessCubeMap != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: nonSeamlessCubeMap must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->nonSeamlessCubeMap) {
            if (enabled_ext_names.count("VK_EXT_non_seamless_cube_map") == 0) {
                ICD_ERROR("vkCreateDevice: nonSeamlessCubeMap requires the "
                          "VK_EXT_non_seamless_cube_map extension to be "
                          "enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            non_seamless_cube_map_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_legacy_vertex_attributes =
        [&](const VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT* f)
        -> VkResult {
        if (f->legacyVertexAttributes != VK_FALSE &&
            f->legacyVertexAttributes != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: legacyVertexAttributes must be a "
                      "boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->legacyVertexAttributes) {
            if (enabled_ext_names.count(
                    "VK_EXT_legacy_vertex_attributes") == 0) {
                ICD_ERROR("vkCreateDevice: legacyVertexAttributes requires "
                          "the VK_EXT_legacy_vertex_attributes extension to "
                          "be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            legacy_vertex_attributes_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_ycbcr_image_arrays =
        [&](const VkPhysicalDeviceYcbcrImageArraysFeaturesEXT* f)
        -> VkResult {
        if (f->ycbcrImageArrays != VK_FALSE &&
            f->ycbcrImageArrays != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: ycbcrImageArrays must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->ycbcrImageArrays) {
            if (enabled_ext_names.count("VK_EXT_ycbcr_image_arrays") == 0) {
                ICD_ERROR("vkCreateDevice: ycbcrImageArrays requires the "
                          "VK_EXT_ycbcr_image_arrays extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            ycbcr_image_arrays_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_rgba10x6 =
        [&](const VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT* f)
        -> VkResult {
        if (f->formatRgba10x6WithoutYCbCrSampler != VK_FALSE &&
            f->formatRgba10x6WithoutYCbCrSampler != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: formatRgba10x6WithoutYCbCrSampler must "
                      "be a boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->formatRgba10x6WithoutYCbCrSampler) {
            if (enabled_ext_names.count("VK_EXT_rgba10x6_formats") == 0) {
                ICD_ERROR("vkCreateDevice: formatRgba10x6WithoutYCbCrSampler "
                          "requires the VK_EXT_rgba10x6_formats extension to "
                          "be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            format_rgba10x6_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_texel_buffer_alignment =
        [&](const VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT* f)
        -> VkResult {
        if (f->texelBufferAlignment != VK_FALSE &&
            f->texelBufferAlignment != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: texelBufferAlignment must be a "
                      "boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->texelBufferAlignment) {
            if (enabled_ext_names.count("VK_EXT_texel_buffer_alignment") ==
                0) {
                ICD_ERROR("vkCreateDevice: texelBufferAlignment requires the "
                          "VK_EXT_texel_buffer_alignment extension to be "
                          "enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            texel_buffer_alignment_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_pipeline_robustness =
        [&](const VkPhysicalDevicePipelineRobustnessFeaturesEXT* f)
        -> VkResult {
        if (f->pipelineRobustness != VK_FALSE &&
            f->pipelineRobustness != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: pipelineRobustness must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->pipelineRobustness) {
            if (enabled_ext_names.count("VK_EXT_pipeline_robustness") == 0) {
                ICD_ERROR("vkCreateDevice: pipelineRobustness requires the "
                          "VK_EXT_pipeline_robustness extension to be "
                          "enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            pipeline_robustness_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_image_sliced_view_of_3d =
        [&](const VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT* f)
        -> VkResult {
        if (f->imageSlicedViewOf3D != VK_FALSE &&
            f->imageSlicedViewOf3D != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: imageSlicedViewOf3D must be a "
                      "boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->imageSlicedViewOf3D) {
            if (enabled_ext_names.count("VK_EXT_image_sliced_view_of_3d") ==
                0) {
                ICD_ERROR("vkCreateDevice: imageSlicedViewOf3D requires the "
                          "VK_EXT_image_sliced_view_of_3d extension to be "
                          "enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            image_sliced_view_of_3d_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_image_view_min_lod =
        [&](const VkPhysicalDeviceImageViewMinLodFeaturesEXT* f)
        -> VkResult {
        if (f->minLod != VK_FALSE && f->minLod != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: minLod must be a boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->minLod == VK_TRUE) {
            if (enabled_ext_names.count("VK_EXT_image_view_min_lod") == 0) {
                ICD_ERROR("vkCreateDevice: minLod requires the "
                          "VK_EXT_image_view_min_lod extension to be "
                          "enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            image_view_min_lod_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_image_2d_view_of_3d =
        [&](const VkPhysicalDeviceImage2DViewOf3DFeaturesEXT* f)
        -> VkResult {
        if ((f->image2DViewOf3D != VK_FALSE &&
             f->image2DViewOf3D != VK_TRUE) ||
            (f->sampler2DViewOf3D != VK_FALSE &&
             f->sampler2DViewOf3D != VK_TRUE)) {
            ICD_ERROR("vkCreateDevice: image2DViewOf3D and "
                      "sampler2DViewOf3D must be boolean values");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->image2DViewOf3D || f->sampler2DViewOf3D) {
            if (enabled_ext_names.count("VK_EXT_image_2d_view_of_3d") == 0) {
                ICD_ERROR("vkCreateDevice: image2DViewOf3D/"
                          "sampler2DViewOf3D require the "
                          "VK_EXT_image_2d_view_of_3d extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (f->image2DViewOf3D) image_2d_view_of_3d_requested = true;
            if (f->sampler2DViewOf3D) sampler_2d_view_of_3d_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_mutable_descriptor_type =
        [&](const VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT* f)
        -> VkResult {
        if (f->mutableDescriptorType != VK_FALSE &&
            f->mutableDescriptorType != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: mutableDescriptorType must be a "
                      "boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->mutableDescriptorType) {
            if (enabled_ext_names.count("VK_EXT_mutable_descriptor_type") ==
                0) {
                ICD_ERROR("vkCreateDevice: mutableDescriptorType requires the "
                          "VK_EXT_mutable_descriptor_type extension to be "
                          "enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            mutable_descriptor_type_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_subgroup_uniform_control_flow =
        [&](const VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR*
                f) -> VkResult {
        if (f->shaderSubgroupUniformControlFlow != VK_FALSE &&
            f->shaderSubgroupUniformControlFlow != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: shaderSubgroupUniformControlFlow must "
                      "be a boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->shaderSubgroupUniformControlFlow) {
            if (enabled_ext_names.count(
                    "VK_KHR_shader_subgroup_uniform_control_flow") == 0) {
                ICD_ERROR("vkCreateDevice: shaderSubgroupUniformControlFlow "
                          "requires the "
                          "VK_KHR_shader_subgroup_uniform_control_flow "
                          "extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            shader_subgroup_uniform_control_flow_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_maximal_reconvergence =
        [&](const VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR* f)
        -> VkResult {
        if (f->shaderMaximalReconvergence != VK_FALSE &&
            f->shaderMaximalReconvergence != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: shaderMaximalReconvergence must be a "
                      "boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->shaderMaximalReconvergence) {
            if (enabled_ext_names.count(
                    "VK_KHR_shader_maximal_reconvergence") == 0) {
                ICD_ERROR("vkCreateDevice: shaderMaximalReconvergence requires "
                          "the VK_KHR_shader_maximal_reconvergence extension "
                          "to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            shader_maximal_reconvergence_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_shader_expect_assume =
        [&](const VkPhysicalDeviceShaderExpectAssumeFeaturesKHR* f)
        -> VkResult {
        if (f->shaderExpectAssume != VK_FALSE &&
            f->shaderExpectAssume != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: shaderExpectAssume must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->shaderExpectAssume) {
            if (enabled_ext_names.count("VK_KHR_shader_expect_assume") == 0) {
                ICD_ERROR("vkCreateDevice: shaderExpectAssume requires the "
                          "VK_KHR_shader_expect_assume extension to be "
                          "enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            shader_expect_assume_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_shader_relaxed_extended_instruction =
        [&](const VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR*
                f) -> VkResult {
        if (f->shaderRelaxedExtendedInstruction != VK_FALSE &&
            f->shaderRelaxedExtendedInstruction != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: shaderRelaxedExtendedInstruction must "
                      "be a boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->shaderRelaxedExtendedInstruction) {
            if (enabled_ext_names.count(
                    "VK_KHR_shader_relaxed_extended_instruction") == 0) {
                ICD_ERROR("vkCreateDevice: shaderRelaxedExtendedInstruction "
                          "requires the "
                          "VK_KHR_shader_relaxed_extended_instruction "
                          "extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            shader_relaxed_extended_instruction_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_shader_replicated_composites =
        [&](const VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT*
                f) -> VkResult {
        if (f->shaderReplicatedComposites != VK_FALSE &&
            f->shaderReplicatedComposites != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: shaderReplicatedComposites must be a "
                      "boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->shaderReplicatedComposites) {
            if (enabled_ext_names.count(
                    "VK_EXT_shader_replicated_composites") == 0) {
                ICD_ERROR("vkCreateDevice: shaderReplicatedComposites "
                          "requires the "
                          "VK_EXT_shader_replicated_composites extension to "
                          "be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            shader_replicated_composites_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_shader_float_controls2 =
        [&](const VkPhysicalDeviceShaderFloatControls2FeaturesKHR* f)
        -> VkResult {
        if (f->shaderFloatControls2 != VK_FALSE &&
            f->shaderFloatControls2 != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: shaderFloatControls2 must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->shaderFloatControls2) {
            if (enabled_ext_names.count("VK_KHR_shader_float_controls2") == 0) {
                ICD_ERROR("vkCreateDevice: shaderFloatControls2 requires the "
                          "VK_KHR_shader_float_controls2 extension to be "
                          "enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            shader_float_controls2_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_workgroup_memory_explicit_layout =
        [&](const VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR*
                f) -> VkResult {
        const VkBool32 bits[] = {
            f->workgroupMemoryExplicitLayout,
            f->workgroupMemoryExplicitLayoutScalarBlockLayout,
            f->workgroupMemoryExplicitLayout8BitAccess,
            f->workgroupMemoryExplicitLayout16BitAccess};
        for (VkBool32 b : bits) {
            if (b != VK_FALSE && b != VK_TRUE) {
                ICD_ERROR("vkCreateDevice: "
                          "VkPhysicalDeviceWorkgroupMemoryExplicitLayout"
                          "FeaturesKHR fields must be boolean values");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (f->workgroupMemoryExplicitLayout8BitAccess ||
            f->workgroupMemoryExplicitLayout16BitAccess) {
            ICD_ERROR("vkCreateDevice: "
                      "workgroupMemoryExplicitLayout8BitAccess and "
                      "workgroupMemoryExplicitLayout16BitAccess are not "
                      "supported by the Aurora ICD");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->workgroupMemoryExplicitLayout ||
            f->workgroupMemoryExplicitLayoutScalarBlockLayout) {
            if (enabled_ext_names.count(
                    "VK_KHR_workgroup_memory_explicit_layout") == 0) {
                ICD_ERROR("vkCreateDevice: "
                          "workgroupMemoryExplicitLayout/"
                          "workgroupMemoryExplicitLayoutScalarBlockLayout "
                          "require the "
                          "VK_KHR_workgroup_memory_explicit_layout extension "
                          "to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (f->workgroupMemoryExplicitLayout)
                workgroup_memory_explicit_layout_requested = true;
            if (f->workgroupMemoryExplicitLayoutScalarBlockLayout)
                workgroup_memory_explicit_layout_scalar_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_line_rasterization =
        [&](const VkPhysicalDeviceLineRasterizationFeaturesKHR* f)
        -> VkResult {
        if ((f->rectangularLines != VK_FALSE &&
             f->rectangularLines != VK_TRUE) ||
            (f->bresenhamLines != VK_FALSE &&
             f->bresenhamLines != VK_TRUE) ||
            (f->smoothLines != VK_FALSE && f->smoothLines != VK_TRUE) ||
            (f->stippledRectangularLines != VK_FALSE &&
             f->stippledRectangularLines != VK_TRUE) ||
            (f->stippledBresenhamLines != VK_FALSE &&
             f->stippledBresenhamLines != VK_TRUE) ||
            (f->stippledSmoothLines != VK_FALSE &&
             f->stippledSmoothLines != VK_TRUE)) {
            ICD_ERROR("vkCreateDevice: VkPhysicalDeviceLineRasterization"
                      "FeaturesKHR fields must be boolean values");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->bresenhamLines || f->smoothLines ||
            f->stippledRectangularLines || f->stippledBresenhamLines ||
            f->stippledSmoothLines) {
            ICD_ERROR("vkCreateDevice: bresenhamLines, smoothLines and the "
                      "stippled line rasterization features are not "
                      "implemented or advertised");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->rectangularLines == VK_TRUE) {
            if (enabled_ext_names.count("VK_KHR_line_rasterization") == 0 &&
                enabled_ext_names.count("VK_EXT_line_rasterization") == 0) {
                ICD_ERROR("vkCreateDevice: rectangularLines requires the "
                          "VK_KHR_line_rasterization or "
                          "VK_EXT_line_rasterization extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            line_rasterization_rectangular_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_global_priority_query =
        [&](const VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR* f)
        -> VkResult {
        if (f->globalPriorityQuery != VK_FALSE &&
            f->globalPriorityQuery != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: globalPriorityQuery must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->globalPriorityQuery == VK_TRUE) {
            if (enabled_ext_names.count("VK_KHR_global_priority") == 0 &&
                enabled_ext_names.count("VK_EXT_global_priority_query") ==
                    0) {
                ICD_ERROR("vkCreateDevice: globalPriorityQuery requires "
                          "VK_KHR_global_priority or "
                          "VK_EXT_global_priority_query to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            global_priority_query_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_astc_decode_mode =
        [&](const VkPhysicalDeviceASTCDecodeFeaturesEXT* f) -> VkResult {
        if (f->decodeModeSharedExponent != VK_FALSE &&
            f->decodeModeSharedExponent != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: VkPhysicalDeviceASTCDecodeFeaturesEXT::"
                      "decodeModeSharedExponent must be a boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->decodeModeSharedExponent == VK_TRUE) {
            // The required decode-mode selection works without this optional
            // feature; E5B9G9R9 shared-exponent decode is not implemented on
            // RefBackend or the RTL TMU and is never advertised.
            ICD_ERROR("vkCreateDevice: decodeModeSharedExponent is not "
                      "implemented or advertised");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        return VK_SUCCESS;
    };
    auto capture_depth_bias_control =
        [&](const VkPhysicalDeviceDepthBiasControlFeaturesEXT* f)
        -> VkResult {
        if ((f->depthBiasControl != VK_FALSE &&
             f->depthBiasControl != VK_TRUE) ||
            (f->leastRepresentableValueForceUnormRepresentation != VK_FALSE &&
             f->leastRepresentableValueForceUnormRepresentation != VK_TRUE) ||
            (f->floatRepresentation != VK_FALSE &&
             f->floatRepresentation != VK_TRUE) ||
            (f->depthBiasExact != VK_FALSE &&
             f->depthBiasExact != VK_TRUE)) {
            ICD_ERROR("vkCreateDevice: VkPhysicalDeviceDepthBiasControl"
                      "FeaturesEXT fields must be boolean values");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->depthBiasControl || f->leastRepresentableValueForceUnormRepresentation ||
            f->floatRepresentation || f->depthBiasExact) {
            if (enabled_ext_names.count("VK_EXT_depth_bias_control") == 0) {
                ICD_ERROR("vkCreateDevice: VkPhysicalDeviceDepthBiasControl"
                          "FeaturesEXT features require the "
                          "VK_EXT_depth_bias_control extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (f->depthBiasControl) depth_bias_control_requested = true;
        if (f->leastRepresentableValueForceUnormRepresentation)
            least_representable_value_force_unorm_requested = true;
        if (f->floatRepresentation) float_representation_requested = true;
        if (f->depthBiasExact) depth_bias_exact_requested = true;
        return VK_SUCCESS;
    };
    auto capture_shader_module_identifier =
        [&](const VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT* f)
        -> VkResult {
        if (f->shaderModuleIdentifier != VK_FALSE &&
            f->shaderModuleIdentifier != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: shaderModuleIdentifier must be a "
                      "boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->shaderModuleIdentifier == VK_TRUE) {
            if (enabled_ext_names.count(
                    "VK_EXT_shader_module_identifier") == 0) {
                ICD_ERROR("vkCreateDevice: shaderModuleIdentifier requires "
                          "the VK_EXT_shader_module_identifier extension to "
                          "be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            shader_module_identifier_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_pipeline_properties =
        [&](const VkPhysicalDevicePipelinePropertiesFeaturesEXT* f)
        -> VkResult {
        if (f->pipelinePropertiesIdentifier != VK_FALSE &&
            f->pipelinePropertiesIdentifier != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: pipelinePropertiesIdentifier must be "
                      "a boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->pipelinePropertiesIdentifier == VK_TRUE) {
            if (enabled_ext_names.count("VK_EXT_pipeline_properties") == 0) {
                ICD_ERROR("vkCreateDevice: pipelinePropertiesIdentifier "
                          "requires the VK_EXT_pipeline_properties extension "
                          "to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            pipeline_properties_identifier_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_pipeline_executable_info =
        [&](const VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR* f)
        -> VkResult {
        if (f->pipelineExecutableInfo != VK_FALSE &&
            f->pipelineExecutableInfo != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: pipelineExecutableInfo must be a "
                      "boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->pipelineExecutableInfo == VK_TRUE) {
            if (enabled_ext_names.count(
                    "VK_KHR_pipeline_executable_properties") == 0) {
                ICD_ERROR("vkCreateDevice: pipelineExecutableInfo requires "
                          "the VK_KHR_pipeline_executable_properties "
                          "extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            pipeline_executable_info_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_subpass_merge_feedback =
        [&](const VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT* f)
        -> VkResult {
        if (f->subpassMergeFeedback != VK_FALSE &&
            f->subpassMergeFeedback != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: subpassMergeFeedback must be a "
                      "boolean value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (f->subpassMergeFeedback == VK_TRUE) {
            if (enabled_ext_names.count(
                    "VK_EXT_subpass_merge_feedback") == 0) {
                ICD_ERROR("vkCreateDevice: subpassMergeFeedback requires the "
                          "VK_EXT_subpass_merge_feedback extension to be "
                          "enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            subpass_merge_feedback_requested = true;
        }
        return VK_SUCCESS;
    };
    auto capture_image_robustness =
        [&](const VkPhysicalDeviceImageRobustnessFeatures* f) -> VkResult {
        if (f->robustImageAccess != VK_FALSE &&
            f->robustImageAccess != VK_TRUE) {
            ICD_ERROR("vkCreateDevice: robustImageAccess must be a boolean "
                      "value");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!feature_gating_ok(f->robustImageAccess == VK_TRUE,
                               "VK_EXT_image_robustness", VK_API_VERSION_1_3,
                               "robustImageAccess"))
            return VK_ERROR_FEATURE_NOT_PRESENT;
        if (f->robustImageAccess == VK_TRUE)
            robust_image_access_requested = true;
        return VK_SUCCESS;
    };
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         s; s = s->pNext) {
        switch (s->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: {
                const VkPhysicalDeviceFeatures2* f2 =
                    reinterpret_cast<const VkPhysicalDeviceFeatures2*>(s);
                VkPhysicalDeviceFeatures allowed_features = f2->features;
                robust_requested =
                    allowed_features.robustBufferAccess == VK_TRUE;
                pipeline_stats_requested =
                    allowed_features.pipelineStatisticsQuery == VK_TRUE;
                inherited_queries_requested =
                    allowed_features.inheritedQueries == VK_TRUE;
                occlusion_query_precise_requested =
                    allowed_features.occlusionQueryPrecise == VK_TRUE;
                fragment_stores_enabled =
                    allowed_features.fragmentStoresAndAtomics == VK_TRUE;
                shader_int16_requested =
                    allowed_features.shaderInt16 == VK_TRUE;
                shader_image_gather_extended_requested =
                    allowed_features.shaderImageGatherExtended == VK_TRUE;
                shader_clip_distance_requested =
                    allowed_features.shaderClipDistance == VK_TRUE;
                shader_cull_distance_requested =
                    allowed_features.shaderCullDistance == VK_TRUE;
                shader_resource_min_lod_requested =
                    allowed_features.shaderResourceMinLod == VK_TRUE;
                image_cube_array_requested =
                    allowed_features.imageCubeArray == VK_TRUE;
                capture_raster_features(allowed_features);
                allowed_features.robustBufferAccess = VK_FALSE;
                allowed_features.shaderStorageBufferArrayDynamicIndexing =
                    VK_FALSE;
                allowed_features.shaderSampledImageArrayDynamicIndexing =
                    VK_FALSE;
                allowed_features.shaderStorageImageArrayDynamicIndexing =
                    VK_FALSE;
                allowed_features.occlusionQueryPrecise = VK_FALSE;
                allowed_features.pipelineStatisticsQuery = VK_FALSE;
                allowed_features.inheritedQueries = VK_FALSE;
                allowed_features.sampleRateShading = VK_FALSE;
                allowed_features.shaderInt64 = VK_FALSE;
                allowed_features.shaderInt16 = VK_FALSE;
                allowed_features.shaderStorageImageExtendedFormats = VK_FALSE;
                allowed_features.shaderImageGatherExtended = VK_FALSE;
                allowed_features.shaderClipDistance = VK_FALSE;
                allowed_features.shaderCullDistance = VK_FALSE;
                allowed_features.shaderResourceMinLod = VK_FALSE;
                allowed_features.imageCubeArray = VK_FALSE;
                allowed_features.alphaToOne = VK_FALSE;
                allowed_features.wideLines = VK_FALSE;
                allowed_features.textureCompressionASTC_LDR = VK_FALSE;
                allowed_features.fragmentStoresAndAtomics = VK_FALSE;
                allowed_features.vertexPipelineStoresAndAtomics = VK_FALSE;
                if (nonzero(&allowed_features,
                            sizeof allowed_features)) {
                    ICD_ERROR("vkCreateDevice: requested optional core "
                              "features are not supported");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                for (const VkBaseInStructure* inner =
                         reinterpret_cast<const VkBaseInStructure*>(
                             f2->pNext);
                     inner; inner = inner->pNext) {
                    if (inner->sType ==
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT) {
                        VkResult rr = capture_primitive_topology_list_restart(
                            reinterpret_cast<const VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT) {
                        VkResult rr = capture_depth_clip_control(
                            reinterpret_cast<const VkPhysicalDeviceDepthClipControlFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT) {
                        VkResult rr = capture_depth_clip_enable(
                            reinterpret_cast<const VkPhysicalDeviceDepthClipEnableFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT) {
                        VkResult rr = capture_depth_clamp_zero_one(
                            reinterpret_cast<const VkPhysicalDeviceDepthClampZeroOneFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT) {
                        VkResult rr = capture_depth_clamp_control(
                            reinterpret_cast<const VkPhysicalDeviceDepthClampControlFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT) {
                        VkResult rr = capture_non_seamless_cube_map(
                            reinterpret_cast<const VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT) {
                        VkResult rr = capture_legacy_vertex_attributes(
                            reinterpret_cast<const VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT) {
                        VkResult rr = capture_ycbcr_image_arrays(
                            reinterpret_cast<const VkPhysicalDeviceYcbcrImageArraysFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT) {
                        VkResult rr = capture_rgba10x6(
                            reinterpret_cast<const VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT) {
                        VkResult rr = capture_depth_bias_control(
                            reinterpret_cast<const VkPhysicalDeviceDepthBiasControlFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT) {
                        VkResult rr = capture_texel_buffer_alignment(
                            reinterpret_cast<const VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT) {
                        VkResult rr = capture_pipeline_robustness(
                            reinterpret_cast<const VkPhysicalDevicePipelineRobustnessFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT) {
                        VkResult rr = capture_image_2d_view_of_3d(
                            reinterpret_cast<const VkPhysicalDeviceImage2DViewOf3DFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT) {
                        VkResult rr = capture_image_sliced_view_of_3d(
                            reinterpret_cast<const VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT) {
                        VkResult rr = capture_image_view_min_lod(
                            reinterpret_cast<const VkPhysicalDeviceImageViewMinLodFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT) {
                        VkResult rr = capture_mutable_descriptor_type(
                            reinterpret_cast<const VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR) {
                        VkResult rr = capture_subgroup_uniform_control_flow(
                            reinterpret_cast<const VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR) {
                        VkResult rr = capture_maximal_reconvergence(
                            reinterpret_cast<const VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR) {
                        VkResult rr = capture_shader_expect_assume(
                            reinterpret_cast<const VkPhysicalDeviceShaderExpectAssumeFeaturesKHR*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR) {
                        VkResult rr =
                            capture_shader_relaxed_extended_instruction(
                                reinterpret_cast<const VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR*>(
                                    inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT) {
                        VkResult rr =
                            capture_shader_replicated_composites(
                                reinterpret_cast<const VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT*>(
                                    inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR) {
                        VkResult rr = capture_shader_float_controls2(
                            reinterpret_cast<const VkPhysicalDeviceShaderFloatControls2FeaturesKHR*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR) {
                        VkResult rr = capture_workgroup_memory_explicit_layout(
                            reinterpret_cast<const VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR) {
                        VkResult rr = capture_line_rasterization(
                            reinterpret_cast<const VkPhysicalDeviceLineRasterizationFeaturesKHR*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR) {
                        VkResult rr = capture_global_priority_query(
                            reinterpret_cast<const VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT) {
                        VkResult rr = capture_astc_decode_mode(
                            reinterpret_cast<const VkPhysicalDeviceASTCDecodeFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT) {
                        VkResult rr = capture_memory_priority(
                            reinterpret_cast<const VkPhysicalDeviceMemoryPriorityFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES) {
                        VkResult rr = capture_image_robustness(
                            reinterpret_cast<const VkPhysicalDeviceImageRobustnessFeatures*>(

                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT) {
                        VkResult rr = capture_shader_module_identifier(
                            reinterpret_cast<const VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT) {
                        VkResult rr = capture_pipeline_properties(
                            reinterpret_cast<const VkPhysicalDevicePipelinePropertiesFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES) {
                        VkResult rr = capture_subgroup_size_control(
                            reinterpret_cast<const VkPhysicalDeviceSubgroupSizeControlFeatures*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR) {
                        VkResult rr = capture_maintenance5(
                            reinterpret_cast<const VkPhysicalDeviceMaintenance5FeaturesKHR*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR) {
                        VkResult rr = capture_maintenance6(
                            reinterpret_cast<const VkPhysicalDeviceMaintenance6FeaturesKHR*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR) {
                        VkResult rr = capture_maintenance7(
                            reinterpret_cast<const VkPhysicalDeviceMaintenance7FeaturesKHR*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT) {
                        VkResult rr = capture_image_compression_control(
                            reinterpret_cast<const VkPhysicalDeviceImageCompressionControlFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) {
                        VkResult rr = capture_vulkan13_features(
                            reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR) {
                        VkResult rr = capture_pipeline_executable_info(
                            reinterpret_cast<const VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    } else if (inner->sType ==
                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT) {
                        VkResult rr = capture_subpass_merge_feedback(
                            reinterpret_cast<const VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT*>(
                                inner));
                        if (rr != VK_SUCCESS) return rr;
                    }
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
                if (instance_api_version < VK_API_VERSION_1_1) {
                    ICD_ERROR("vkCreateDevice: VkPhysicalDeviceVulkan11Features "
                              "requires a Vulkan 1.1 instance");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceVulkan11Features*>(s);
                v11_feature_struct_present = true;
                v11_sampler_ycbcr =
                    f->samplerYcbcrConversion == VK_TRUE;
                VkPhysicalDeviceVulkan11Features allowed{};
                allowed.storageBuffer16BitAccess = VK_TRUE;
                allowed.uniformAndStorageBuffer16BitAccess = VK_TRUE;
                allowed.storagePushConstant16 = VK_TRUE;
                allowed.storageInputOutput16 = VK_TRUE;
                allowed.multiview = VK_TRUE;
                allowed.protectedMemory = VK_TRUE;
                allowed.variablePointersStorageBuffer = VK_TRUE;
                allowed.variablePointers = VK_TRUE;
                if (f->multiview) multiview_requested = true;
                if (f->protectedMemory) protected_memory_requested = true;
                if (f->variablePointers && !f->variablePointersStorageBuffer) {
                    ICD_ERROR("vkCreateDevice: variablePointers requires "
                              "variablePointersStorageBuffer to also be "
                              "enabled");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->variablePointersStorageBuffer)
                    variable_pointers_storage_buffer_requested = true;
                if (f->variablePointers) {
                    variable_pointers_requested = true;
                    variable_pointers_storage_buffer_requested = true;
                }
                allowed.shaderDrawParameters = VK_TRUE;
                if (f->shaderDrawParameters != VK_FALSE &&
                    f->shaderDrawParameters != VK_TRUE) {
                    ICD_ERROR("vkCreateDevice: shaderDrawParameters must be a "
                              "boolean value");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->shaderDrawParameters) {
                    shader_draw_parameters_requested = true;
                    v11_shader_draw_parameters = true;
                }
                if (f->storageBuffer16BitAccess)
                    storage_buffer_16bit_access_requested = true;
                if (f->uniformAndStorageBuffer16BitAccess)
                    uniform_and_storage_buffer_16bit_access_requested = true;
                if (f->storagePushConstant16)
                    storage_push_constant_16_requested = true;
                if (f->storageInputOutput16)
                    storage_input_output_16_requested = true;
                allowed.samplerYcbcrConversion = VK_TRUE;
                if (f->samplerYcbcrConversion) {
                    sampler_ycbcr_requested = true;
                }
                const auto* want =
                    reinterpret_cast<const VkBool32*>(&f->storageBuffer16BitAccess);
                const auto* ok =
                    reinterpret_cast<const VkBool32*>(&allowed.storageBuffer16BitAccess);
                const size_t n = sizeof(*f) -
                                 offsetof(VkPhysicalDeviceVulkan11Features,
                                          storageBuffer16BitAccess);
                for (size_t i = 0; i < n / 4; ++i)
                    if (want[i] && !ok[i]) {
                        ICD_ERROR("vkCreateDevice: a Vulkan 1.1 feature in the "
                                  "chain is not supported");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
                if (instance_api_version < VK_API_VERSION_1_2) {
                    ICD_ERROR("vkCreateDevice: VkPhysicalDeviceVulkan12Features "
                              "requires a Vulkan 1.2 instance");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceVulkan12Features*>(s);
                v12_feature_struct_present = true;
                v12_sampler_mirror_clamp =
                    f->samplerMirrorClampToEdge == VK_TRUE;
                VkPhysicalDeviceVulkan12Features allowed{};
                allowed.drawIndirectCount = VK_TRUE;
                allowed.timelineSemaphore = VK_TRUE;
                allowed.hostQueryReset = VK_TRUE;
                timeline_feature_specified = true;
                if (f->timelineSemaphore) timeline_enabled = true;
                allowed.shaderFloat16 = VK_TRUE;
                allowed.shaderInt8 = VK_TRUE;
                if (f->shaderFloat16) shader_float16_requested = true;
                if (f->shaderInt8) shader_int8_requested = true;
                allowed.storageBuffer8BitAccess = VK_TRUE;
                allowed.uniformAndStorageBuffer8BitAccess = VK_TRUE;
                allowed.storagePushConstant8 = VK_TRUE;
                allowed.shaderBufferInt64Atomics = VK_TRUE;
                allowed.shaderSharedInt64Atomics = VK_TRUE;
                if (f->shaderBufferInt64Atomics)
                    shader_buffer_int64_atomics_requested = true;
                if (f->shaderSharedInt64Atomics)
                    shader_shared_int64_atomics_requested = true;
                allowed.descriptorIndexing = VK_TRUE;
                allowed.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                allowed.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                allowed.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
                allowed.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                allowed.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
                allowed.descriptorBindingPartiallyBound = VK_TRUE;
                allowed.descriptorBindingVariableDescriptorCount = VK_TRUE;
                allowed.runtimeDescriptorArray = VK_TRUE;
                if (f->descriptorIndexing) v12_descriptor_indexing = true;
                if (f->shaderStorageBufferArrayNonUniformIndexing)
                    di_shader_storage_buffer_nonuniform = true;
                if (f->shaderStorageImageArrayNonUniformIndexing)
                    di_shader_storage_image_nonuniform = true;
                if (f->descriptorBindingUniformBufferUpdateAfterBind)
                    di_uniform_buffer_uab = true;
                if (f->descriptorBindingSampledImageUpdateAfterBind)
                    di_sampled_image_uab = true;
                if (f->descriptorBindingStorageImageUpdateAfterBind)
                    di_storage_image_uab = true;
                if (f->descriptorBindingStorageBufferUpdateAfterBind)
                    di_storage_buffer_uab = true;
                if (f->descriptorBindingUniformTexelBufferUpdateAfterBind)
                    di_uniform_texel_uab = true;
                if (f->descriptorBindingStorageTexelBufferUpdateAfterBind)
                    di_storage_texel_uab = true;
                if (f->descriptorBindingUpdateUnusedWhilePending)
                    di_update_unused_while_pending = true;
                if (f->descriptorBindingPartiallyBound)
                    di_partially_bound = true;
                if (f->descriptorBindingVariableDescriptorCount)
                    di_variable_descriptor_count = true;
                if (f->runtimeDescriptorArray)
                    di_runtime_descriptor_array = true;
                allowed.bufferDeviceAddress = VK_TRUE;
                if (f->bufferDeviceAddress) bda_requested = true;
                allowed.subgroupBroadcastDynamicId = VK_TRUE;
                allowed.shaderSubgroupExtendedTypes = VK_TRUE;
                allowed.samplerFilterMinmax = VK_TRUE;
                if (f->samplerFilterMinmax)
                    sampler_filter_minmax_requested = true;
                allowed.samplerMirrorClampToEdge = VK_TRUE;
                if (f->samplerMirrorClampToEdge)
                    sampler_mirror_clamp_requested = true;
                allowed.separateDepthStencilLayouts = VK_TRUE;
                if (f->separateDepthStencilLayouts)
                    separate_ds_layouts_requested = true;
                allowed.hostQueryReset = VK_TRUE;
                if (f->hostQueryReset) host_query_reset_requested = true;
                allowed.scalarBlockLayout = VK_TRUE;
                allowed.uniformBufferStandardLayout = VK_TRUE;
                allowed.shaderOutputViewportIndex = VK_TRUE;
                allowed.shaderOutputLayer = VK_TRUE;
                allowed.imagelessFramebuffer = VK_TRUE;
                if (f->scalarBlockLayout) scalar_block_layout_enabled = true;
                if (f->uniformBufferStandardLayout)
                    uniform_buffer_standard_layout_enabled = true;
                if (f->shaderOutputViewportIndex)
                    shader_output_viewport_index_requested = true;
                if (f->shaderOutputLayer)
                    shader_output_layer_requested = true;
                if (f->imagelessFramebuffer) {
                    bool ext_enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_KHR_imageless_framebuffer") == 0)
                            ext_enabled = true;
                    if (!ext_enabled && !core_vk12) {
                        ICD_ERROR("vkCreateDevice: imagelessFramebuffer "
                                  "requires Vulkan 1.2 or the "
                                  "VK_KHR_imageless_framebuffer extension to "
                                  "be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    imageless_framebuffer_requested = true;
                }
                const auto* want = reinterpret_cast<const VkBool32*>(
                    &f->samplerMirrorClampToEdge);  // first feature field
                const auto* ok = reinterpret_cast<const VkBool32*>(
                    &allowed.samplerMirrorClampToEdge);
                const size_t n = sizeof(*f) -
                                 offsetof(VkPhysicalDeviceVulkan12Features,
                                          samplerMirrorClampToEdge);
                for (size_t i = 0; i < n / 4; ++i)
                    if (want[i] && !ok[i]) {
                        ICD_ERROR("vkCreateDevice: a Vulkan 1.2 feature in the "
                                  "chain is not supported");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceVulkan13Features*>(s);
                VkResult rr = capture_vulkan13_features(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderFloat16Int8Features*>(s);
                if (!feature_gating_ok(
                        f->shaderFloat16 || f->shaderInt8,
                        "VK_KHR_shader_float16_int8", VK_API_VERSION_1_2,
                        "shaderFloat16/shaderInt8"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->shaderFloat16) shader_float16_requested = true;
                if (f->shaderInt8) shader_int8_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures*>(
                    s);
                if (!feature_gating_ok(
                        f->shaderSubgroupExtendedTypes,
                        "VK_KHR_shader_subgroup_extended_types",
                        VK_API_VERSION_1_2, "shaderSubgroupExtendedTypes"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR*>(s);
                if ((f->shaderSubgroupRotate != VK_FALSE &&
                     f->shaderSubgroupRotate != VK_TRUE) ||
                    (f->shaderSubgroupRotateClustered != VK_FALSE &&
                     f->shaderSubgroupRotateClustered != VK_TRUE)) {
                    ICD_ERROR("vkCreateDevice: shaderSubgroupRotate and "
                              "shaderSubgroupRotateClustered must be boolean "
                              "values");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->shaderSubgroupRotate || f->shaderSubgroupRotateClustered) {
                    if (enabled_ext_names.count(
                            "VK_KHR_shader_subgroup_rotate") == 0) {
                        ICD_ERROR("vkCreateDevice: shaderSubgroupRotate/"
                                  "shaderSubgroupRotateClustered require the "
                                  "VK_KHR_shader_subgroup_rotate extension to "
                                  "be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                }
                if (f->shaderSubgroupRotate)
                    shader_subgroup_rotate_requested = true;
                if (f->shaderSubgroupRotateClustered)
                    shader_subgroup_rotate_clustered_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR*>(
                    s);
                VkResult rr = capture_subgroup_uniform_control_flow(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR*>(
                    s);
                VkResult rr = capture_maximal_reconvergence(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderExpectAssumeFeaturesKHR*>(s);
                VkResult rr = capture_shader_expect_assume(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR*>(
                    s);
                VkResult rr =
                    capture_shader_relaxed_extended_instruction(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT*>(
                    s);
                VkResult rr =
                    capture_shader_replicated_composites(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderFloatControls2FeaturesKHR*>(s);
                VkResult rr = capture_shader_float_controls2(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR*>(
                    s);
                VkResult rr = capture_workgroup_memory_explicit_layout(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceLineRasterizationFeaturesKHR*>(s);
                VkResult rr = capture_line_rasterization(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR*>(s);
                VkResult rr = capture_global_priority_query(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDevice16BitStorageFeatures*>(s);
                if (!feature_gating_ok(
                        f->storageBuffer16BitAccess ||
                            f->uniformAndStorageBuffer16BitAccess ||
                            f->storagePushConstant16 ||
                            f->storageInputOutput16,
                        "VK_KHR_16bit_storage", VK_API_VERSION_1_1,
                        "16-bit storage"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->storageBuffer16BitAccess)
                    storage_buffer_16bit_access_requested = true;
                if (f->uniformAndStorageBuffer16BitAccess)
                    uniform_and_storage_buffer_16bit_access_requested = true;
                if (f->storagePushConstant16)
                    storage_push_constant_16_requested = true;
                if (f->storageInputOutput16)
                    storage_input_output_16_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDevice8BitStorageFeatures*>(s);
                if (!feature_gating_ok(
                        f->storageBuffer8BitAccess ||
                            f->uniformAndStorageBuffer8BitAccess ||
                            f->storagePushConstant8,
                        "VK_KHR_8bit_storage", VK_API_VERSION_1_2,
                        "8-bit storage"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceDynamicRenderingFeatures*>(s);
                if (!feature_gating_ok(
                        f->dynamicRendering != VK_FALSE, nullptr,
                        VK_API_VERSION_1_3, "dynamicRendering"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderIntegerDotProductFeatures*>(s);
                if (!feature_gating_ok(
                        f->shaderIntegerDotProduct != VK_FALSE,
                        "VK_KHR_shader_integer_dot_product",
                        VK_API_VERSION_1_3, "shaderIntegerDotProduct"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceSynchronization2Features*>(s);
                if (!feature_gating_ok(
                        f->synchronization2 != VK_FALSE,
                        "VK_KHR_synchronization2", VK_API_VERSION_1_3,
                        "synchronization2"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->synchronization2) sync2_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceTimelineSemaphoreFeatures*>(s);
                if (!feature_gating_ok(
                        f->timelineSemaphore != VK_FALSE,
                        "VK_KHR_timeline_semaphore", VK_API_VERSION_1_2,
                        "timelineSemaphore"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                timeline_feature_specified = true;
                if (f->timelineSemaphore) timeline_enabled = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(s);
                if (f->cooperativeMatrix ||
                    f->cooperativeMatrixRobustBufferAccess) {
                    ICD_ERROR("vkCreateDevice: VK_KHR_cooperative_matrix "
                              "features are out of product scope and not "
                              "supported");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceDescriptorIndexingFeatures*>(s);
                const bool ext_enabled = [&]() {
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_descriptor_indexing") == 0)
                            return true;
                    return false;
                }();
                const bool any_bits = nonzero(
                    &f->shaderInputAttachmentArrayDynamicIndexing,
                    sizeof(*f) - offsetof(
                        VkPhysicalDeviceDescriptorIndexingFeatures,
                        shaderInputAttachmentArrayDynamicIndexing));
                if (any_bits && !core_vk12 && !ext_enabled) {
                    ICD_ERROR("vkCreateDevice: VkPhysicalDeviceDescriptor"
                              "IndexingFeatures requires Vulkan 1.2 or the "
                              "VK_EXT_descriptor_indexing extension to be "
                              "enabled");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                VkPhysicalDeviceDescriptorIndexingFeatures allowed{};
                allowed.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                allowed.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                allowed.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
                allowed.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                allowed.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
                allowed.descriptorBindingPartiallyBound = VK_TRUE;
                allowed.descriptorBindingVariableDescriptorCount = VK_TRUE;
                allowed.runtimeDescriptorArray = VK_TRUE;
                const auto* want = reinterpret_cast<const VkBool32*>(
                    &f->shaderInputAttachmentArrayDynamicIndexing);
                const auto* ok = reinterpret_cast<const VkBool32*>(
                    &allowed.shaderInputAttachmentArrayDynamicIndexing);
                const size_t n = sizeof(*f) -
                                 offsetof(VkPhysicalDeviceDescriptorIndexingFeatures,
                                          shaderInputAttachmentArrayDynamicIndexing);
                bool any_requested = false;
                for (size_t i = 0; i < n / 4; ++i) {
                    if (want[i] && !ok[i]) {
                        ICD_ERROR("vkCreateDevice: a descriptor-indexing "
                                  "feature in the chain is not supported "
                                  "(only storage-buffer/storage-image arrays, "
                                  "runtime arrays, partial binding, "
                                  "update-after-bind and variable descriptor "
                                  "count)");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    if (want[i]) any_requested = true;
                }
                if (!feature_gating_ok(any_requested,
                                       "VK_EXT_descriptor_indexing",
                                       VK_API_VERSION_1_2,
                                       "descriptor indexing"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->shaderStorageBufferArrayNonUniformIndexing)
                    di_shader_storage_buffer_nonuniform = true;
                if (f->shaderStorageImageArrayNonUniformIndexing)
                    di_shader_storage_image_nonuniform = true;
                if (f->descriptorBindingUniformBufferUpdateAfterBind)
                    di_uniform_buffer_uab = true;
                if (f->descriptorBindingSampledImageUpdateAfterBind)
                    di_sampled_image_uab = true;
                if (f->descriptorBindingStorageImageUpdateAfterBind)
                    di_storage_image_uab = true;
                if (f->descriptorBindingStorageBufferUpdateAfterBind)
                    di_storage_buffer_uab = true;
                if (f->descriptorBindingUniformTexelBufferUpdateAfterBind)
                    di_uniform_texel_uab = true;
                if (f->descriptorBindingStorageTexelBufferUpdateAfterBind)
                    di_storage_texel_uab = true;
                if (f->descriptorBindingUpdateUnusedWhilePending)
                    di_update_unused_while_pending = true;
                if (f->descriptorBindingPartiallyBound)
                    di_partially_bound = true;
                if (f->descriptorBindingVariableDescriptorCount)
                    di_variable_descriptor_count = true;
                if (f->runtimeDescriptorArray)
                    di_runtime_descriptor_array = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceBufferDeviceAddressFeatures*>(s);
                if (f->bufferDeviceAddressCaptureReplay ||
                    f->bufferDeviceAddressMultiDevice) {
                    ICD_ERROR("vkCreateDevice: bufferDeviceAddress capture "
                              "replay and multi-device are not implemented");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->bufferDeviceAddress) {
                    if (!feature_gating_ok(
                            true, "VK_KHR_buffer_device_address",
                            VK_API_VERSION_1_2, "bufferDeviceAddress"))
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    bda_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO:
                // Internal Vulkan loader terminator in the device-create chain.
                break;
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceRobustness2FeaturesEXT*>(s);
                if (f->nullDescriptor || f->robustBufferAccess2 ||
                    f->robustImageAccess2) {
                    bool enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_robustness2") == 0)
                            enabled = true;
                    if (!enabled) {
                        ICD_ERROR("vkCreateDevice: nullDescriptor/"
                                  "robustBufferAccess2/robustImageAccess2 "
                                  "require the VK_EXT_robustness2 extension "
                                  "to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    if (f->nullDescriptor) null_requested = true;
                    if (f->robustBufferAccess2)
                        robust_buffer_access2_requested = true;
                    if (f->robustImageAccess2)
                        robust_image_access2_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDevicePipelineRobustnessFeaturesEXT*>(s);
                VkResult rr = capture_pipeline_robustness(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceTextureCompressionASTCHDRFeatures*>(s);
                if (!feature_gating_ok(
                        f->textureCompressionASTC_HDR != VK_FALSE,
                        "VK_EXT_texture_compression_astc_hdr",
                        VK_API_VERSION_1_3,
                        "textureCompressionASTC_HDR"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceASTCDecodeFeaturesEXT*>(s);
                VkResult rr = capture_astc_decode_mode(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceMemoryPriorityFeaturesEXT*>(s);
                VkResult rr = capture_memory_priority(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceMultiviewFeatures*>(s);
                if (f->multiviewGeometryShader ||
                    f->multiviewTessellationShader) {
                    ICD_ERROR("vkCreateDevice: multiview geometry/tessellation "
                              "shaders are not supported");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (!feature_gating_ok(
                        f->multiview != VK_FALSE, "VK_KHR_multiview",
                        VK_API_VERSION_1_1, "multiview"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->multiview) multiview_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceVariablePointersFeatures*>(s);
                if (!feature_gating_ok(
                        f->variablePointers ||
                            f->variablePointersStorageBuffer,
                        "VK_KHR_variable_pointers", VK_API_VERSION_1_1,
                        "variablePointers"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->variablePointers && !f->variablePointersStorageBuffer) {
                    ICD_ERROR("vkCreateDevice: variablePointers requires "
                              "variablePointersStorageBuffer to also be "
                              "enabled");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->variablePointersStorageBuffer)
                    variable_pointers_storage_buffer_requested = true;
                if (f->variablePointers) {
                    variable_pointers_requested = true;
                    variable_pointers_storage_buffer_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceProtectedMemoryFeatures*>(s);
                if (!feature_gating_ok(
                        f->protectedMemory != VK_FALSE, nullptr,
                        VK_API_VERSION_1_1, "protectedMemory"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->protectedMemory) protected_memory_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDevicePipelineProtectedAccessFeaturesEXT*>(s);
                if (f->pipelineProtectedAccess != VK_FALSE &&
                    f->pipelineProtectedAccess != VK_TRUE) {
                    ICD_ERROR("vkCreateDevice: pipelineProtectedAccess must "
                              "be a boolean value");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->pipelineProtectedAccess == VK_TRUE) {
                    // The CTS chains the feature struct whenever the
                    // extension is advertised, without necessarily adding the
                    // extension name to ppEnabledExtensionNames.  Gate on the
                    // extension being advertised for this API profile rather
                    // than requiring the name to be present; pipeline flag
                    // validation still requires this feature to be enabled.
                    if (!aurora_icd::find_device_extension(
                            "VK_EXT_pipeline_protected_access",
                            instance_api_version)) {
                        ICD_ERROR("vkCreateDevice: pipelineProtectedAccess "
                                  "requires VK_EXT_pipeline_protected_access "
                                  "to be supported");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    pipeline_protected_access_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceSamplerYcbcrConversionFeatures*>(s);
                if (f->samplerYcbcrConversion) sampler_ycbcr_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_2_PLANE_444_FORMATS_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT*>(s);
                if (f->ycbcr2plane444Formats != VK_FALSE &&
                    f->ycbcr2plane444Formats != VK_TRUE) {
                    ICD_ERROR("vkCreateDevice: ycbcr2plane444Formats must be "
                              "a boolean value");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->ycbcr2plane444Formats) {
                    if (enabled_ext_names.count(
                            "VK_EXT_ycbcr_2plane_444_formats") == 0) {
                        ICD_ERROR("vkCreateDevice: ycbcr2plane444Formats "
                                  "requires the "
                                  "VK_EXT_ycbcr_2plane_444_formats extension "
                                  "to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    ycbcr_2plane444_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceYcbcrImageArraysFeaturesEXT*>(s);
                VkResult rr = capture_ycbcr_image_arrays(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDevice4444FormatsFeaturesEXT*>(s);
                if ((f->formatA4R4G4B4 != VK_FALSE &&
                     f->formatA4R4G4B4 != VK_TRUE) ||
                    (f->formatA4B4G4R4 != VK_FALSE &&
                     f->formatA4B4G4R4 != VK_TRUE)) {
                    ICD_ERROR("vkCreateDevice: formatA4R4G4B4 and "
                              "formatA4B4G4R4 must be boolean values");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->formatA4R4G4B4 || f->formatA4B4G4R4) {
                    if (enabled_ext_names.count("VK_EXT_4444_formats") == 0) {
                        ICD_ERROR("vkCreateDevice: formatA4R4G4B4/"
                                  "formatA4B4G4R4 require the "
                                  "VK_EXT_4444_formats extension to be "
                                  "enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    if (f->formatA4R4G4B4) format_a4r4g4b4_requested = true;
                    if (f->formatA4B4G4R4) format_a4b4g4r4_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT*>(s);
                VkResult rr = capture_rgba10x6(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceShaderDrawParametersFeatures*>(s);
                if (f->shaderDrawParameters != VK_FALSE &&
                    f->shaderDrawParameters != VK_TRUE) {
                    ICD_ERROR("vkCreateDevice: shaderDrawParameters must be a "
                              "boolean value");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (!feature_gating_ok(
                        f->shaderDrawParameters != VK_FALSE,
                        "VK_KHR_shader_draw_parameters", VK_API_VERSION_1_1,
                        "shaderDrawParameters"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->shaderDrawParameters)
                    shader_draw_parameters_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT*>(s);
                if (f->vertexAttributeInstanceRateDivisor != VK_FALSE &&
                    f->vertexAttributeInstanceRateDivisor != VK_TRUE) {
                    ICD_ERROR("vkCreateDevice: vertexAttributeInstanceRate"
                              "Divisor must be a boolean value");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->vertexAttributeInstanceRateZeroDivisor != VK_FALSE &&
                    f->vertexAttributeInstanceRateZeroDivisor != VK_TRUE) {
                    ICD_ERROR("vkCreateDevice: vertexAttributeInstanceRate"
                              "ZeroDivisor must be a boolean value");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->vertexAttributeInstanceRateDivisor ||
                    f->vertexAttributeInstanceRateZeroDivisor) {
                    bool ext_enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_vertex_attribute_divisor") == 0 ||
                            std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_KHR_vertex_attribute_divisor") == 0)
                            ext_enabled = true;
                    if (!ext_enabled) {
                        ICD_ERROR("vkCreateDevice: vertex attribute divisor "
                                  "features require VK_EXT_vertex_attribute_"
                                  "divisor or VK_KHR_vertex_attribute_divisor "
                                  "to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    if (f->vertexAttributeInstanceRateDivisor)
                        vertex_attribute_divisor_requested = true;
                    if (f->vertexAttributeInstanceRateZeroDivisor)
                        vertex_attribute_zero_divisor_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceShaderAtomicInt64Features*>(s);
                const bool any = f->shaderBufferInt64Atomics ||
                                 f->shaderSharedInt64Atomics;
                if (!feature_gating_ok(
                        any, "VK_KHR_shader_atomic_int64", VK_API_VERSION_1_2,
                        "shaderBufferInt64Atomics/shaderSharedInt64Atomics"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->shaderBufferInt64Atomics)
                    shader_buffer_int64_atomics_requested = true;
                if (f->shaderSharedInt64Atomics)
                    shader_shared_int64_atomics_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderAtomicFloatFeaturesEXT*>(s);
                if (f->shaderBufferFloat64Atomics ||
                    f->shaderBufferFloat64AtomicAdd ||
                    f->shaderSharedFloat64Atomics ||
                    f->shaderSharedFloat64AtomicAdd ||
                    f->sparseImageFloat32Atomics ||
                    f->sparseImageFloat32AtomicAdd) {
                    ICD_ERROR("vkCreateDevice: VK_EXT_shader_atomic_float "
                              "float64/sparse feature bits are not supported "
                              "(only scalar float32 buffer/shared/image "
                              "load/store/exchange/add are implemented)");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const bool any =
                    f->shaderBufferFloat32Atomics ||
                    f->shaderBufferFloat32AtomicAdd ||
                    f->shaderSharedFloat32Atomics ||
                    f->shaderSharedFloat32AtomicAdd ||
                    f->shaderImageFloat32Atomics ||
                    f->shaderImageFloat32AtomicAdd;
                if (any && enabled_ext_names.count(
                               "VK_EXT_shader_atomic_float") == 0) {
                    ICD_ERROR("vkCreateDevice: VK_EXT_shader_atomic_float "
                              "features require the "
                              "VK_EXT_shader_atomic_float extension to be "
                              "enabled");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->shaderBufferFloat32Atomics)
                    shader_buffer_float32_atomics_requested = true;
                if (f->shaderBufferFloat32AtomicAdd)
                    shader_buffer_float32_atomic_add_requested = true;
                if (f->shaderSharedFloat32Atomics)
                    shader_shared_float32_atomics_requested = true;
                if (f->shaderSharedFloat32AtomicAdd)
                    shader_shared_float32_atomic_add_requested = true;
                if (f->shaderImageFloat32Atomics)
                    shader_image_float32_atomics_requested = true;
                if (f->shaderImageFloat32AtomicAdd)
                    shader_image_float32_atomic_add_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT*>(s);
                if (f->shaderBufferFloat16Atomics ||
                    f->shaderBufferFloat16AtomicAdd ||
                    f->shaderBufferFloat16AtomicMinMax ||
                    f->shaderSharedFloat16Atomics ||
                    f->shaderSharedFloat16AtomicAdd ||
                    f->shaderSharedFloat16AtomicMinMax ||
                    f->shaderBufferFloat64AtomicMinMax ||
                    f->shaderSharedFloat64AtomicMinMax ||
                    f->sparseImageFloat32AtomicMinMax) {
                    ICD_ERROR("vkCreateDevice: VK_EXT_shader_atomic_float2 "
                              "float16/float64/sparse feature bits are not "
                              "supported (only scalar float32 min/max on "
                              "buffer/shared/image memory is implemented)");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const bool any =
                    f->shaderBufferFloat32AtomicMinMax ||
                    f->shaderSharedFloat32AtomicMinMax ||
                    f->shaderImageFloat32AtomicMinMax;
                if (any && enabled_ext_names.count(
                               "VK_EXT_shader_atomic_float2") == 0) {
                    ICD_ERROR("vkCreateDevice: VK_EXT_shader_atomic_float2 "
                              "features require the "
                              "VK_EXT_shader_atomic_float2 extension to be "
                              "enabled");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->shaderBufferFloat32AtomicMinMax)
                    shader_buffer_float32_atomic_minmax_requested = true;
                if (f->shaderSharedFloat32AtomicMinMax)
                    shader_shared_float32_atomic_minmax_requested = true;
                if (f->shaderImageFloat32AtomicMinMax)
                    shader_image_float32_atomic_minmax_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceScalarBlockLayoutFeatures*>(s);
                if (!feature_gating_ok(
                        f->scalarBlockLayout != VK_FALSE,
                        "VK_EXT_scalar_block_layout", VK_API_VERSION_1_2,
                        "scalarBlockLayout"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->scalarBlockLayout)
                    scalar_block_layout_enabled = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceVulkanMemoryModelFeatures*>(s);
                if (nonzero(&f->vulkanMemoryModel,
                            sizeof(*f) - offsetof(VkPhysicalDeviceVulkanMemoryModelFeatures, vulkanMemoryModel))) {
                    ICD_ERROR("vkCreateDevice: Vulkan memory model is not supported");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceImagelessFramebufferFeatures*>(s);
                if (f->imagelessFramebuffer) {
                    bool ext_enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_KHR_imageless_framebuffer") == 0)
                            ext_enabled = true;
                    if (!ext_enabled && !core_vk12) {
                        ICD_ERROR("vkCreateDevice: imagelessFramebuffer "
                                  "requires Vulkan 1.2 or the "
                                  "VK_KHR_imageless_framebuffer extension to "
                                  "be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    imageless_framebuffer_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceUniformBufferStandardLayoutFeatures*>(s);
                if (!feature_gating_ok(
                        f->uniformBufferStandardLayout != VK_FALSE,
                        "VK_KHR_uniform_buffer_standard_layout",
                        VK_API_VERSION_1_2, "uniformBufferStandardLayout"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->uniformBufferStandardLayout)
                    uniform_buffer_standard_layout_enabled = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures*>(s);
                if (!feature_gating_ok(
                        f->separateDepthStencilLayouts != VK_FALSE,
                        "VK_KHR_separate_depth_stencil_layouts",
                        VK_API_VERSION_1_2, "separateDepthStencilLayouts"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->separateDepthStencilLayouts)
                    separate_ds_layouts_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceHostQueryResetFeatures*>(s);
                if (!feature_gating_ok(
                        f->hostQueryReset != VK_FALSE,
                        "VK_EXT_host_query_reset", VK_API_VERSION_1_2,
                        "hostQueryReset"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->hostQueryReset) host_query_reset_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceShaderTerminateInvocationFeatures*>(s);
                if (!feature_gating_ok(
                        f->shaderTerminateInvocation != VK_FALSE,
                        "VK_KHR_shader_terminate_invocation",
                        VK_API_VERSION_1_3, "shaderTerminateInvocation"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->shaderTerminateInvocation)
                    shader_terminate_enabled = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures*>(s);
                if (!feature_gating_ok(
                        f->shaderDemoteToHelperInvocation != VK_FALSE,
                        "VK_EXT_shader_demote_to_helper_invocation",
                        VK_API_VERSION_1_3, "shaderDemoteToHelperInvocation"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->shaderDemoteToHelperInvocation)
                    shader_demote_enabled = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDevicePrivateDataFeatures*>(s);
                if (!feature_gating_ok(
                        f->privateData != VK_FALSE, "VK_EXT_private_data",
                        VK_API_VERSION_1_3, "privateData"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->privateData) private_data_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDevicePipelineCreationCacheControlFeatures*>(s);
                // The 1.3.9.2 API object-management tests request this
                // feature struct on a Vulkan 1.1 device without enabling the
                // extension name, so accept the implemented feature directly
                // (the cache-control pipeline flags are still gated on the
                // recorded request bit).
                if (f->pipelineCreationCacheControl)
                    pipeline_cache_control_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_DEVICE_PRIVATE_DATA_CREATE_INFO: {
                // VkDevicePrivateDataCreateInfo reserves private-data slots.
                // The ICD dynamically creates slots up to kMaxPrivateDataSlots,
                // so the request is recorded but never required for allocation.
                const auto* f = reinterpret_cast<
                    const VkDevicePrivateDataCreateInfo*>(s);
                private_data_reserved += f->privateDataSlotRequestCount;
                if (private_data_reserved > kMaxPrivateDataSlots)
                    private_data_reserved = kMaxPrivateDataSlots;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures*>(s);
                if (!feature_gating_ok(
                        f->shaderZeroInitializeWorkgroupMemory != VK_FALSE,
                        "VK_KHR_zero_initialize_workgroup_memory",
                        VK_API_VERSION_1_3,
                        "shaderZeroInitializeWorkgroupMemory"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->shaderZeroInitializeWorkgroupMemory)
                    shader_zero_initialize_enabled = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceSubgroupSizeControlFeatures*>(s);
                VkResult rr = capture_subgroup_size_control(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceInlineUniformBlockFeatures*>(s);
                // Both inlineUniformBlock and
                // descriptorBindingInlineUniformBlockUpdateAfterBind are
                // implemented (descriptor data in the constant-bank inline
                // table; update-after-bind descriptor writes are visible at
                // dispatch time through the same descriptor-set pointer).
                if (f->descriptorBindingInlineUniformBlockUpdateAfterBind &&
                    !f->inlineUniformBlock) {
                    ICD_ERROR("vkCreateDevice: "
                              "descriptorBindingInlineUniformBlockUpdateAfter"
                              "Bind requires inlineUniformBlock");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (!feature_gating_ok(
                        f->inlineUniformBlock ||
                            f->descriptorBindingInlineUniformBlockUpdateAfterBind,
                        "VK_EXT_inline_uniform_block", VK_API_VERSION_1_3,
                        "inlineUniformBlock"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->inlineUniformBlock)
                    inline_uniform_block_requested = true;
                if (f->descriptorBindingInlineUniformBlockUpdateAfterBind)
                    inline_block_uab_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceMaintenance4Features*>(s);
                if (!feature_gating_ok(
                        f->maintenance4 != VK_FALSE, "VK_KHR_maintenance4",
                        VK_API_VERSION_1_3, "maintenance4"))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                if (f->maintenance4) maintenance4_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceMaintenance5FeaturesKHR*>(s);
                VkResult rr = capture_maintenance5(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceMaintenance6FeaturesKHR*>(s);
                VkResult rr = capture_maintenance6(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceMaintenance7FeaturesKHR*>(s);
                VkResult rr = capture_maintenance7(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceImageCompressionControlFeaturesEXT*>(
                    s);
                VkResult rr = capture_image_compression_control(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT: {
                const auto* f = reinterpret_cast<const VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT*>(s);
                VkResult rr = capture_texel_buffer_alignment(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceImage2DViewOf3DFeaturesEXT*>(s);
                VkResult rr = capture_image_2d_view_of_3d(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT*>(s);
                VkResult rr = capture_image_sliced_view_of_3d(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceImageViewMinLodFeaturesEXT*>(s);
                VkResult rr = capture_image_view_min_lod(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT*>(s);
                VkResult rr = capture_mutable_descriptor_type(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceImageRobustnessFeatures*>(s);
                VkResult rr = capture_image_robustness(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT*>(
                    s);
                VkResult rr = capture_shader_module_identifier(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDevicePipelinePropertiesFeaturesEXT*>(s);
                VkResult rr = capture_pipeline_properties(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR*>(
                    s);
                VkResult rr = capture_pipeline_executable_info(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT*>(s);
                VkResult rr = capture_subpass_merge_feedback(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT*>(
                    s);
                VkResult rr = capture_primitive_topology_list_restart(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceIndexTypeUint8FeaturesKHR*>(s);
                if (f->indexTypeUint8) {
                    bool ext_enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i) {
                        const char* name =
                            pCreateInfo->ppEnabledExtensionNames[i];
                        if (std::strcmp(name, "VK_EXT_index_type_uint8") == 0 ||
                            std::strcmp(name, "VK_KHR_index_type_uint8") == 0)
                            ext_enabled = true;
                    }
                    if (!ext_enabled) {
                        ICD_ERROR("vkCreateDevice: indexTypeUint8 requires "
                                  "the VK_EXT_index_type_uint8 or "
                                  "VK_KHR_index_type_uint8 extension to be "
                                  "enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    index_type_uint8_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceExtendedDynamicStateFeaturesEXT*>(s);
                if (f->extendedDynamicState) {
                    bool ext_enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_extended_dynamic_state") == 0)
                            ext_enabled = true;
                    if (!ext_enabled) {
                        ICD_ERROR("vkCreateDevice: extendedDynamicState "
                                  "requires the VK_EXT_extended_dynamic_state "
                                  "extension to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    extended_dynamic_state_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceExtendedDynamicState2FeaturesEXT*>(s);
                if (f->extendedDynamicState2PatchControlPoints) {
                    ICD_ERROR("vkCreateDevice: "
                              "extendedDynamicState2PatchControlPoints "
                              "requires tessellation stages, which are not "
                              "supported");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->extendedDynamicState2 ||
                    f->extendedDynamicState2LogicOp) {
                    bool ext_enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_extended_dynamic_state2") == 0)
                            ext_enabled = true;
                    if (!ext_enabled) {
                        ICD_ERROR("vkCreateDevice: extendedDynamicState2/"
                                  "extendedDynamicState2LogicOp require the "
                                  "VK_EXT_extended_dynamic_state2 extension "
                                  "to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    if (f->extendedDynamicState2)
                        extended_dynamic_state2_requested = true;
                    if (f->extendedDynamicState2LogicOp)
                        extended_dynamic_state2_logic_op_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceExtendedDynamicState3FeaturesEXT*>(s);
                const bool unsupported =
                    f->extendedDynamicState3TessellationDomainOrigin ||
                    f->extendedDynamicState3RasterizationSamples ||
                    f->extendedDynamicState3RasterizationStream ||
                    f->extendedDynamicState3ConservativeRasterizationMode ||
                    f->extendedDynamicState3ExtraPrimitiveOverestimationSize ||
                    f->extendedDynamicState3SampleLocationsEnable ||
                    f->extendedDynamicState3ColorBlendAdvanced ||
                    f->extendedDynamicState3LineRasterizationMode ||
                    f->extendedDynamicState3LineStippleEnable ||
                    f->extendedDynamicState3ViewportWScalingEnable ||
                    f->extendedDynamicState3ViewportSwizzle ||
                    f->extendedDynamicState3CoverageToColorEnable ||
                    f->extendedDynamicState3CoverageToColorLocation ||
                    f->extendedDynamicState3CoverageModulationMode ||
                    f->extendedDynamicState3CoverageModulationTableEnable ||
                    f->extendedDynamicState3CoverageModulationTable ||
                    f->extendedDynamicState3CoverageReductionMode ||
                    f->extendedDynamicState3RepresentativeFragmentTestEnable ||
                    f->extendedDynamicState3ShadingRateImageEnable;
                if (unsupported) {
                    ICD_ERROR("vkCreateDevice: requested an unsupported "
                              "VK_EXT_extended_dynamic_state3 feature bit "
                              "(tessellation domain origin / rasterization "
                              "samples / vertex input / conservative "
                              "rasterization / extra overestimation / color "
                              "blend advanced / line / coverage / shading "
                              "rate features are not supported)");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const bool any_supported =
                    f->extendedDynamicState3DepthClampEnable ||
                    f->extendedDynamicState3PolygonMode ||
                    f->extendedDynamicState3SampleMask ||
                    f->extendedDynamicState3AlphaToCoverageEnable ||
                    f->extendedDynamicState3AlphaToOneEnable ||
                    f->extendedDynamicState3LogicOpEnable ||
                    f->extendedDynamicState3ColorBlendEnable ||
                    f->extendedDynamicState3ColorBlendEquation ||
                    f->extendedDynamicState3ColorWriteMask ||
                    f->extendedDynamicState3ProvokingVertexMode ||
                    f->extendedDynamicState3DepthClipEnable ||
                    f->extendedDynamicState3DepthClipNegativeOneToOne;
                if (any_supported) {
                    bool ext_enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_extended_dynamic_state3") == 0)
                            ext_enabled = true;
                    if (!ext_enabled) {
                        ICD_ERROR("vkCreateDevice: VK_EXT_extended_dynamic_"
                                  "state3 feature bits require the "
                                  "VK_EXT_extended_dynamic_state3 extension "
                                  "to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                }
                if (f->extendedDynamicState3DepthClampEnable)
                    eds3_depth_clamp_enable_requested = true;
                if (f->extendedDynamicState3PolygonMode)
                    eds3_polygon_mode_requested = true;
                if (f->extendedDynamicState3SampleMask)
                    eds3_sample_mask_requested = true;
                if (f->extendedDynamicState3AlphaToCoverageEnable)
                    eds3_alpha_to_coverage_enable_requested = true;
                if (f->extendedDynamicState3AlphaToOneEnable)
                    eds3_alpha_to_one_enable_requested = true;
                if (f->extendedDynamicState3LogicOpEnable)
                    eds3_logic_op_enable_requested = true;
                if (f->extendedDynamicState3ColorBlendEnable)
                    eds3_color_blend_enable_requested = true;
                if (f->extendedDynamicState3ColorBlendEquation)
                    eds3_color_blend_equation_requested = true;
                if (f->extendedDynamicState3ColorWriteMask)
                    eds3_color_write_mask_requested = true;
                if (f->extendedDynamicState3ProvokingVertexMode)
                    eds3_provoking_vertex_mode_requested = true;
                if (f->extendedDynamicState3DepthClipEnable)
                    eds3_depth_clip_enable_requested = true;
                if (f->extendedDynamicState3DepthClipNegativeOneToOne)
                    eds3_depth_clip_negative_one_to_one_requested = true;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceColorWriteEnableFeaturesEXT*>(s);
                if (f->colorWriteEnable) {
                    bool ext_enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_color_write_enable") == 0)
                            ext_enabled = true;
                    if (!ext_enabled) {
                        ICD_ERROR("vkCreateDevice: colorWriteEnable requires "
                                  "the VK_EXT_color_write_enable extension to "
                                  "be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    color_write_enable_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT*>(
                    s);
                if (f->vertexInputDynamicState != VK_FALSE &&
                    f->vertexInputDynamicState != VK_TRUE) {
                    ICD_ERROR("vkCreateDevice: vertexInputDynamicState must "
                              "be a boolean value");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->vertexInputDynamicState) {
                    if (enabled_ext_names.count(
                            "VK_EXT_vertex_input_dynamic_state") == 0) {
                        ICD_ERROR("vkCreateDevice: vertexInputDynamicState "
                                  "requires the "
                                  "VK_EXT_vertex_input_dynamic_state "
                                  "extension to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    vertex_input_dynamic_state_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceProvokingVertexFeaturesEXT*>(s);
                if (f->transformFeedbackPreservesProvokingVertex) {
                    ICD_ERROR("vkCreateDevice: "
                              "transformFeedbackPreservesProvokingVertex is "
                              "not supported (no transform feedback stage)");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->provokingVertexLast) {
                    bool ext_enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_provoking_vertex") == 0)
                            ext_enabled = true;
                    if (!ext_enabled) {
                        ICD_ERROR("vkCreateDevice: provokingVertexLast "
                                  "requires the VK_EXT_provoking_vertex "
                                  "extension to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    provoking_vertex_last_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceDepthClipControlFeaturesEXT*>(s);
                VkResult rr = capture_depth_clip_control(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceDepthClipEnableFeaturesEXT*>(s);
                VkResult rr = capture_depth_clip_enable(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceDepthClampZeroOneFeaturesEXT*>(s);
                VkResult rr = capture_depth_clamp_zero_one(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceDepthClampControlFeaturesEXT*>(s);
                VkResult rr = capture_depth_clamp_control(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT*>(s);
                VkResult rr = capture_non_seamless_cube_map(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT*>(s);
                VkResult rr = capture_legacy_vertex_attributes(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceDepthBiasControlFeaturesEXT*>(s);
                VkResult rr = capture_depth_bias_control(f);
                if (rr != VK_SUCCESS) return rr;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceMultiDrawFeaturesEXT*>(s);
                if (f->multiDraw) {
                    bool enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_multi_draw") == 0)
                            enabled = true;
                    if (!enabled) {
                        ICD_ERROR("vkCreateDevice: multiDraw requires the "
                                  "VK_EXT_multi_draw extension to be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    multi_draw_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT: {
                const auto* f = reinterpret_cast<
                    const VkPhysicalDeviceConditionalRenderingFeaturesEXT*>(s);
                if (f->conditionalRendering ||
                    f->inheritedConditionalRendering) {
                    bool enabled = false;
                    for (uint32_t i = 0;
                         i < pCreateInfo->enabledExtensionCount; ++i)
                        if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                                        "VK_EXT_conditional_rendering") == 0)
                            enabled = true;
                    if (!enabled) {
                        ICD_ERROR("vkCreateDevice: conditionalRendering/"
                                  "inheritedConditionalRendering require the "
                                  "VK_EXT_conditional_rendering extension to "
                                  "be enabled");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    if (f->conditionalRendering) conditional_enabled = true;
                    if (f->inheritedConditionalRendering)
                        inherited_conditional_requested = true;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO: {
                const auto* f = reinterpret_cast<
                    const VkDeviceGroupDeviceCreateInfo*>(s);
                if (device_group_info_seen) {
                    ICD_ERROR("vkCreateDevice: duplicate "
                              "VkDeviceGroupDeviceCreateInfo in pNext");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                device_group_info_seen = true;
                const VkPhysicalDevice_T* pd =
                    reinterpret_cast<const VkPhysicalDevice_T*>(
                        physicalDevice);
                if (pd->instance_api_version < VK_API_VERSION_1_1 &&
                    !pd->device_group_creation_enabled) {
                    ICD_ERROR("vkCreateDevice: VkDeviceGroupDeviceCreateInfo "
                              "requires Vulkan 1.1 or "
                              "VK_KHR_device_group_creation");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (f->physicalDeviceCount == 0) {
                    // No explicit list: the single physical device passed to
                    // vkCreateDevice forms the group.
                } else if (f->physicalDeviceCount == 1) {
                    if (!f->pPhysicalDevices ||
                        f->pPhysicalDevices[0] != physicalDevice) {
                        ICD_ERROR("vkCreateDevice: "
                                  "VkDeviceGroupDeviceCreateInfo physical "
                                  "device list must reference the requested "
                                  "physical device");
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                } else {
                    if (!f->pPhysicalDevices) {
                        ICD_ERROR("vkCreateDevice: "
                                  "VkDeviceGroupDeviceCreateInfo "
                                  "pPhysicalDevices is null with "
                                  "physicalDeviceCount %u",
                                  f->physicalDeviceCount);
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    ICD_ERROR("vkCreateDevice: multi-device groups are not "
                              "supported (physicalDeviceCount=%u; this ICD "
                              "exposes one physical device group of size 1)",
                              f->physicalDeviceCount);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                break;
            }
            default:
                ICD_ERROR("vkCreateDevice: unsupported pNext structure "
                          "sType %u in the device-create chain",
                          static_cast<unsigned>(s->sType));
                return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }

    if (host_query_reset_requested && !core_vk12 &&
        !host_query_reset_ext_enabled) {
        ICD_ERROR("vkCreateDevice: the hostQueryReset feature requires a "
                  "Vulkan 1.2 instance or the enabled VK_EXT_host_query_reset "
                  "extension");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    // VUID-VkDeviceCreateInfo-pNext-04723: if the promoted extension is
    // enabled and a Vulkan 1.2 features struct is chained, its promoted
    // feature bit must be VK_TRUE.
    if (mirror_clamp_ext_enabled && v12_feature_struct_present &&
        !v12_sampler_mirror_clamp) {
        ICD_ERROR("vkCreateDevice: VK_KHR_sampler_mirror_clamp_to_edge with "
                  "VkPhysicalDeviceVulkan12Features requires "
                  "samplerMirrorClampToEdge = VK_TRUE");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (v12_feature_struct_present && !v12_descriptor_indexing) {
        for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i)
            if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                            "VK_EXT_descriptor_indexing") == 0) {
                ICD_ERROR("vkCreateDevice: VK_EXT_descriptor_indexing with "
                          "VkPhysicalDeviceVulkan12Features requires "
                          "descriptorIndexing = VK_TRUE");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
    }
    if (queue_protected_requested && !protected_memory_requested) {
        ICD_ERROR("vkCreateDevice: VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT "
                  "requires the Vulkan 1.1 protectedMemory feature");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    // The single UMA queue family reports only VK_QUEUE_GLOBAL_PRIORITY_
    // MEDIUM_KHR and accepts only that priority.  When the globalPriorityQuery
    // feature is enabled the spec requires VK_ERROR_INITIALIZATION_FAILED for
    // any unreported priority; without it, requests above the default may be
    // denied with VK_ERROR_NOT_PERMITTED_KHR and other unsupported values fail
    // queue allocation with VK_ERROR_INITIALIZATION_FAILED.
    for (VkQueueGlobalPriorityKHR p : requested_queue_priorities) {
        if (p == VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR) continue;
        if (global_priority_query_requested) {
            ICD_ERROR("vkCreateDevice: requested global queue priority %d is "
                      "not reported by the queue family", static_cast<int>(p));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (p == VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR ||
            p == VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR) {
            ICD_ERROR("vkCreateDevice: global queue priority %d above the "
                      "default is not permitted by this implementation",
                      static_cast<int>(p));
            return VK_ERROR_NOT_PERMITTED_KHR;
        }
        ICD_ERROR("vkCreateDevice: unsupported global queue priority %d",
                  static_cast<int>(p));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (shader_draw_parameters_ext_enabled && v11_feature_struct_present &&
        !v11_shader_draw_parameters) {
        ICD_ERROR("vkCreateDevice: VK_KHR_shader_draw_parameters with "
                  "VkPhysicalDeviceVulkan11Features requires "
                  "shaderDrawParameters = VK_TRUE");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (sampler_ycbcr_requested) {
        const auto* phys =
            reinterpret_cast<const VkPhysicalDevice_T*>(physicalDevice);
        const bool core11 =
            phys && phys->instance_api_version >= VK_API_VERSION_1_1;
        if (!ycbcr_ext_enabled && !core11) {
            ICD_ERROR("vkCreateDevice: samplerYcbcrConversion requires a "
                      "Vulkan 1.1 instance or the enabled "
                      "VK_KHR_sampler_ycbcr_conversion extension");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (ycbcr_ext_enabled && v11_feature_struct_present &&
        !v11_sampler_ycbcr) {
        ICD_ERROR("vkCreateDevice: VK_KHR_sampler_ycbcr_conversion with "
                  "VkPhysicalDeviceVulkan11Features requires "
                  "samplerYcbcrConversion = VK_TRUE");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDevice_T* dev = new_obj_alloc<VkDevice_T>(pAllocator);
    if (!dev) return VK_ERROR_OUT_OF_HOST_MEMORY;
    dev->h.type = ObjType::Device;
    dev->instance = nullptr;
    dev->phys = phys_dev;
    dev->props = phys_dev->props;
    // Advertised VK_KHR_timeline_semaphore devices implement the extension's
    // only feature.  A device that enables the extension without chaining an
    // explicit VkPhysicalDeviceTimelineSemaphoreFeatures/12Features struct
    // (Vulkan 1.1 CTS custom devices) gets the implemented feature enabled by
    // default; an explicit VK_FALSE request still gates creation loudly.
    if (!timeline_feature_specified) {
        for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i)
            if (std::strcmp(pCreateInfo->ppEnabledExtensionNames[i],
                            "VK_KHR_timeline_semaphore") == 0)
                timeline_enabled = true;
    }
    dev->protected_memory = protected_memory_requested;
    dev->pipeline_protected_access = pipeline_protected_access_requested;
    dev->timeline_semaphore = timeline_enabled;
    dev->synchronization2 = sync2_requested;
    dev->conditional_rendering = conditional_enabled;
    dev->depth_clamp = depth_clamp_enabled;
    dev->depth_clamp_zero_one = depth_clamp_zero_one_requested;
    dev->depth_clamp_control = depth_clamp_control_requested;
    dev->non_seamless_cube_map = non_seamless_cube_map_requested;
    dev->depth_clip_control = depth_clip_control_requested;
    dev->depth_clip_enable = depth_clip_enable_requested;
    dev->texel_buffer_alignment = texel_buffer_alignment_requested;
    dev->depth_bias_control = depth_bias_control_requested;
    dev->least_representable_value_force_unorm_representation =
        least_representable_value_force_unorm_requested;
    dev->float_representation = float_representation_requested;
    dev->depth_bias_exact = depth_bias_exact_requested;
    dev->depth_bias_clamp = depth_bias_clamp_enabled;
    dev->fill_mode_non_solid = fill_mode_non_solid_enabled;
    dev->large_points = large_points_enabled;
    dev->independent_blend = independent_blend_enabled;
    dev->dual_src_blend = dual_src_blend_enabled;
    dev->logic_op = logic_op_enabled;
    dev->multi_viewport = multi_viewport_enabled;
    dev->robust_buffer_access =
        robust_requested || robust_buffer_access2_requested;
    dev->robust_buffer_access2 = robust_buffer_access2_requested;
    dev->robust_image_access = robust_image_access_requested;
    dev->robust_image_access2 = robust_image_access2_requested;
    dev->pipeline_robustness = pipeline_robustness_requested;
    dev->inherited_conditional_rendering = inherited_conditional_requested;
    dev->null_descriptor = null_requested;
    dev->buffer_device_address = bda_requested;
    dev->variable_pointers_storage_buffer =
        variable_pointers_storage_buffer_requested;
    dev->variable_pointers = variable_pointers_requested;
    dev->separate_depth_stencil_layouts = separate_ds_layouts_requested;
    dev->host_query_reset = host_query_reset_requested;
    dev->maintenance4 = maintenance4_requested;
    dev->maintenance5 = maintenance5_requested;
    dev->maintenance6 = maintenance6_requested;
    dev->maintenance7 = maintenance7_requested;
    dev->memory_priority = memory_priority_requested;
    dev->image_compression_control = image_compression_control_requested;
    dev->private_data = private_data_requested;
    dev->pipeline_creation_cache_control = pipeline_cache_control_requested;
    dev->shader_module_identifier = shader_module_identifier_requested;
    dev->pipeline_properties_identifier =
        pipeline_properties_identifier_requested;
    dev->subgroup_size_control = subgroup_size_control_requested;
    dev->compute_full_subgroups = compute_full_subgroups_requested;
    dev->pipeline_executable_info = pipeline_executable_info_requested;
    dev->subpass_merge_feedback = subpass_merge_feedback_requested;
    dev->private_data_reserved_slots =
        static_cast<uint32_t>(private_data_reserved);
    dev->inline_uniform_block = inline_uniform_block_requested;
    dev->descriptor_binding_inline_uniform_block_update_after_bind =
        inline_block_uab_requested;
    dev->descriptor_indexing =
        v12_descriptor_indexing ||
        di_shader_storage_buffer_nonuniform ||
        di_shader_storage_image_nonuniform || di_uniform_buffer_uab ||
        di_sampled_image_uab || di_storage_image_uab ||
        di_storage_buffer_uab || di_uniform_texel_uab ||
        di_storage_texel_uab || di_update_unused_while_pending ||
        di_partially_bound || di_variable_descriptor_count ||
        di_runtime_descriptor_array;
    dev->descriptor_binding_uniform_buffer_update_after_bind =
        di_uniform_buffer_uab;
    dev->descriptor_binding_sampled_image_update_after_bind =
        di_sampled_image_uab;
    dev->descriptor_binding_storage_image_update_after_bind =
        di_storage_image_uab;
    dev->descriptor_binding_storage_buffer_update_after_bind =
        di_storage_buffer_uab;
    dev->descriptor_binding_uniform_texel_buffer_update_after_bind =
        di_uniform_texel_uab;
    dev->descriptor_binding_storage_texel_buffer_update_after_bind =
        di_storage_texel_uab;
    dev->descriptor_binding_update_unused_while_pending =
        di_update_unused_while_pending;
    dev->descriptor_binding_partially_bound = di_partially_bound;
    dev->descriptor_binding_variable_descriptor_count =
        di_variable_descriptor_count;
    dev->runtime_descriptor_array = di_runtime_descriptor_array;
    dev->shader_storage_buffer_array_non_uniform_indexing =
        di_shader_storage_buffer_nonuniform;
    dev->shader_storage_image_array_non_uniform_indexing =
        di_shader_storage_image_nonuniform;
    dev->pipeline_statistics = pipeline_stats_requested;
    // VK_EXT_sampler_filter_minmax has no separate feature struct on a
    // Vulkan 1.1/1.0 device; enabling the extension enables MIN/MAX
    // reduction.  On 1.2+ the core samplerFilterMinmax feature can also
    // request it through VkPhysicalDeviceVulkan12Features.
    dev->sampler_filter_minmax =
        sampler_filter_minmax_requested ||
        sampler_filter_minmax_ext_enabled;
    dev->sampler_mirror_clamp_to_edge =
        sampler_mirror_clamp_requested || mirror_clamp_ext_enabled;
    dev->sampler_ycbcr_conversion = sampler_ycbcr_requested;
    dev->ycbcr_2plane_444_formats = ycbcr_2plane444_requested;
    dev->ycbcr_image_arrays = ycbcr_image_arrays_requested;
    dev->format_a4r4g4b4 = format_a4r4g4b4_requested;
    dev->format_a4b4g4r4 = format_a4b4g4r4_requested;
    dev->format_rgba10x6 = format_rgba10x6_requested;
    dev->image_sliced_view_of_3d = image_sliced_view_of_3d_requested;
    dev->image_view_min_lod = image_view_min_lod_requested;
    dev->image_2d_view_of_3d = image_2d_view_of_3d_requested;
    dev->sampler_2d_view_of_3d = sampler_2d_view_of_3d_requested;
    dev->mutable_descriptor_type = mutable_descriptor_type_requested;
    dev->inherited_queries = inherited_queries_requested;
    dev->occlusion_query_precise = occlusion_query_precise_requested;
    dev->index_type_uint8 = index_type_uint8_requested;
    dev->primitive_topology_list_restart =
        primitive_topology_list_restart_requested;
    dev->extended_dynamic_state = extended_dynamic_state_requested;
    dev->extended_dynamic_state2 = extended_dynamic_state2_requested;
    dev->extended_dynamic_state2_logic_op =
        extended_dynamic_state2_logic_op_requested;
    dev->vertex_input_dynamic_state = vertex_input_dynamic_state_requested;
    dev->legacy_vertex_attributes = legacy_vertex_attributes_requested;
    dev->eds3_depth_clamp_enable = eds3_depth_clamp_enable_requested;
    dev->eds3_polygon_mode = eds3_polygon_mode_requested;
    dev->eds3_sample_mask = eds3_sample_mask_requested;
    dev->eds3_alpha_to_coverage_enable =
        eds3_alpha_to_coverage_enable_requested;
    dev->eds3_alpha_to_one_enable = eds3_alpha_to_one_enable_requested;
    dev->eds3_logic_op_enable = eds3_logic_op_enable_requested;
    dev->eds3_color_blend_enable = eds3_color_blend_enable_requested;
    dev->eds3_color_blend_equation = eds3_color_blend_equation_requested;
    dev->eds3_color_write_mask = eds3_color_write_mask_requested;
    dev->eds3_provoking_vertex_mode = eds3_provoking_vertex_mode_requested;
    dev->eds3_depth_clip_enable = eds3_depth_clip_enable_requested;
    dev->eds3_depth_clip_negative_one_to_one =
        eds3_depth_clip_negative_one_to_one_requested;
    dev->color_write_enable = color_write_enable_requested;
    dev->provoking_vertex_last = provoking_vertex_last_requested;
    dev->imageless_framebuffer = imageless_framebuffer_requested;
    (void)fragment_stores_enabled;
    dev->scalar_block_layout = scalar_block_layout_enabled;
    dev->uniform_buffer_standard_layout =
        uniform_buffer_standard_layout_enabled;
    dev->shader_demote_to_helper_invocation = shader_demote_enabled;
    dev->shader_terminate_invocation = shader_terminate_enabled;
    dev->shader_zero_initialize_workgroup_memory =
        shader_zero_initialize_enabled;
    dev->multiview = multiview_requested;
    dev->storage_buffer_16bit_access =
        storage_buffer_16bit_access_requested;
    dev->uniform_and_storage_buffer_16bit_access =
        uniform_and_storage_buffer_16bit_access_requested;
    dev->storage_push_constant_16 = storage_push_constant_16_requested;
    dev->storage_input_output_16 = storage_input_output_16_requested;
    dev->shader_float16 = shader_float16_requested;
    dev->shader_int16 = shader_int16_requested;
    dev->shader_int8 = shader_int8_requested;
    dev->shader_buffer_int64_atomics =
        shader_buffer_int64_atomics_requested;
    dev->shader_shared_int64_atomics =
        shader_shared_int64_atomics_requested;
    dev->shader_buffer_float32_atomics =
        shader_buffer_float32_atomics_requested;
    dev->shader_buffer_float32_atomic_add =
        shader_buffer_float32_atomic_add_requested;
    dev->shader_buffer_float32_atomic_minmax =
        shader_buffer_float32_atomic_minmax_requested;
    dev->shader_shared_float32_atomics =
        shader_shared_float32_atomics_requested;
    dev->shader_shared_float32_atomic_add =
        shader_shared_float32_atomic_add_requested;
    dev->shader_shared_float32_atomic_minmax =
        shader_shared_float32_atomic_minmax_requested;
    dev->shader_image_float32_atomics =
        shader_image_float32_atomics_requested;
    dev->shader_image_float32_atomic_add =
        shader_image_float32_atomic_add_requested;
    dev->shader_image_float32_atomic_minmax =
        shader_image_float32_atomic_minmax_requested;
    dev->shader_subgroup_rotate = shader_subgroup_rotate_requested;
    dev->shader_subgroup_rotate_clustered =
        shader_subgroup_rotate_clustered_requested;
    dev->shader_subgroup_uniform_control_flow =
        shader_subgroup_uniform_control_flow_requested;
    dev->shader_maximal_reconvergence =
        shader_maximal_reconvergence_requested;
    dev->shader_expect_assume = shader_expect_assume_requested;
    dev->shader_relaxed_extended_instruction =
        shader_relaxed_extended_instruction_requested;
    dev->shader_replicated_composites =
        shader_replicated_composites_requested;
    dev->shader_float_controls2 = shader_float_controls2_requested;
    dev->workgroup_memory_explicit_layout =
        workgroup_memory_explicit_layout_requested;
    dev->workgroup_memory_explicit_layout_scalar_block_layout =
        workgroup_memory_explicit_layout_scalar_requested;
    dev->workgroup_memory_explicit_layout_8bit_access = false;
    dev->workgroup_memory_explicit_layout_16bit_access = false;
    dev->line_rasterization_rectangular =
        line_rasterization_rectangular_requested;
    dev->global_priority_query = global_priority_query_requested;
    dev->shader_image_gather_extended =
        shader_image_gather_extended_requested;
    dev->shader_clip_distance = shader_clip_distance_requested;
    dev->shader_cull_distance = shader_cull_distance_requested;
    dev->shader_resource_min_lod = shader_resource_min_lod_requested;
    dev->image_cube_array = image_cube_array_requested;
    const bool viewport_layer_ext_enabled =
        enabled_ext_names.count("VK_EXT_shader_viewport_index_layer") != 0;
    dev->shader_output_viewport_index =
        shader_output_viewport_index_requested ||
        viewport_layer_ext_enabled;
    dev->shader_output_layer =
        shader_output_layer_requested || viewport_layer_ext_enabled;
    dev->external_memory =
        core_1_1_instance || external_memory_ext_enabled;
    dev->external_memory_fd = external_memory_fd_ext_enabled;
    dev->shader_draw_parameters =
        shader_draw_parameters_requested ||
        shader_draw_parameters_ext_enabled;
    dev->multi_draw_indirect = multi_draw_indirect_enabled;
    dev->draw_indirect_first_instance =
        draw_indirect_first_instance_enabled;
    dev->multi_draw = multi_draw_requested;
    dev->vertex_attribute_divisor = vertex_attribute_divisor_requested;
    dev->vertex_attribute_zero_divisor =
        vertex_attribute_zero_divisor_requested;
    const char* backend = backend_env();
    if (!backend || backend[0] == '\0' || std::strcmp(backend, "ref") == 0) {
        dev->backend = aurora::make_ref_backend();
    } else if (std::strcmp(backend, "sim") == 0) {
        std::string error;
        dev->backend = aurora::make_sim_backend(&error);
        if (!dev->backend) {
            ICD_ERROR("vkCreateDevice: AURORA_VK_BACKEND=sim: %s",
                      error.c_str());
            free_obj(dev);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        ICD_INFO("using the Verilator RTL simulator backend");
    } else {
        ICD_ERROR("vkCreateDevice: unknown AURORA_VK_BACKEND '%s' (expected "
                  "'ref' or 'sim')",
                  backend);
        free_obj(dev);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (dev->backend && dev->backend->requires_narrow_addresses() &&
        dev->buffer_device_address) {
        // G5.xb: give allocations deterministic 64-bit image addresses so
        // vkGetBufferDeviceAddress values are directly usable by the RTL
        // physical-storage-buffer path without rewriting pointer graphs.
        dev->memory.use_image_address_space(aurora::abi::SIM_IMAGE_BUFFER_BASE,
                                            aurora::abi::SIM_IMAGE_BYTES);
    }
    for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i)
        dev->enabled_extensions.insert(
            pCreateInfo->ppEnabledExtensionNames[i]);
    dev->instance_api_version = instance_api_version;
    dev->instance_extensions =
        reinterpret_cast<VkPhysicalDevice_T*>(physicalDevice)
            ->instance_extensions;
    const bool core_11 = dev->instance_api_version >= VK_API_VERSION_1_1;
    dev->device_group_available =
        dev->instance_api_version >= VK_API_VERSION_1_1 ||
        dev->enabled_extensions.count("VK_KHR_device_group") != 0;
    dev->descriptor_update_template_available =
        core_11 ||
        dev->enabled_extensions.count("VK_KHR_descriptor_update_template") !=
            0;
    dev->image_format_list_available =
        core_11 ||
        dev->enabled_extensions.count("VK_KHR_image_format_list") != 0;
    dev->relaxed_block_layout_available =
        core_11 ||
        dev->enabled_extensions.count("VK_KHR_relaxed_block_layout") != 0;
    dev->maintenance1_available =
        core_11 || dev->enabled_extensions.count("VK_KHR_maintenance1") != 0;
    dev->maintenance2_available =
        core_11 || dev->enabled_extensions.count("VK_KHR_maintenance2") != 0;
    {
        uint32_t next_index[2] = {0, 0};
        for (size_t qi = 0; qi < requested_queue_flags.size(); ++qi) {
            const VkDeviceQueueCreateFlags flags = requested_queue_flags[qi];
            const uint32_t slot = dev->queue_count++;
            VkQueue_T* q = &dev->queues[slot];
            set_loader_magic_value(q);
            q->h.magic = kMagic;
            q->h.type = ObjType::Queue;
            q->h.object_id =
                g_next_object_id.fetch_add(1, std::memory_order_relaxed);
            q->device = dev;
            q->flags = flags;
            q->family = 0;
            q->global_priority = requested_queue_priorities[qi];
            const uint32_t list = (flags & VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT)
                                      ? 1u
                                      : 0u;
            q->queue_index = next_index[list]++;
        }
    }
    *pDevice = reinterpret_cast<VkDevice>(dev);
    trace_span.arg(aurora::trace::Args()
                       .u64("device", reinterpret_cast<uintptr_t>(dev))
                       .str("backend", dev->backend->name()));
    return VK_SUCCESS;
}

void release_descriptor_set_layout_ref(VkDescriptorSetLayout_T* layout);
