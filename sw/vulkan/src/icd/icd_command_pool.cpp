// Command pools and command buffer lifecycle.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

// ---------------------------------------------------------------------------
// Command pools / buffers
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateCommandPool(
    VkDevice device, const VkCommandPoolCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkCommandPool* pCommandPool) {
    if (!valid_device(device) || !pCreateInfo || !pCommandPool)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO) {
        ICD_ERROR("vkCreateCommandPool: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->pNext ||
        (pCreateInfo->flags &
         ~(VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
           VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
           VK_COMMAND_POOL_CREATE_PROTECTED_BIT)) != 0) {
        ICD_ERROR("vkCreateCommandPool: unsupported flags 0x%x or pNext",
                  static_cast<unsigned>(pCreateInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    if ((pCreateInfo->flags & VK_COMMAND_POOL_CREATE_PROTECTED_BIT) != 0 &&
        !dev->protected_memory) {
        ICD_ERROR("vkCreateCommandPool: VK_COMMAND_POOL_CREATE_PROTECTED_BIT "
                  "requires the Vulkan 1.1 protectedMemory feature");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->queueFamilyIndex != 0) {
        ICD_ERROR("vkCreateCommandPool: only queue family 0 exists");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkCommandPool_T* p = new_obj_alloc<VkCommandPool_T>(pAllocator);
    if (!p) return VK_ERROR_OUT_OF_HOST_MEMORY;
    p->h.type = ObjType::CommandPool;
    p->device = reinterpret_cast<VkDevice_T*>(device);
    p->family = pCreateInfo->queueFamilyIndex;
    p->flags = pCreateInfo->flags;
    *pCommandPool = reinterpret_cast<VkCommandPool>(p);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyCommandPool(
    VkDevice device, VkCommandPool commandPool,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !commandPool) return;
    VkCommandPool_T* p = reinterpret_cast<VkCommandPool_T*>(commandPool);
    if (!is_obj(&p->h, ObjType::CommandPool)) return;
    for (VkCommandBuffer_T* cb : p->buffers) {
        cb->pool = nullptr;
        free_obj(cb);
    }
    p->buffers.clear();
    free_obj(p);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandPool(
    VkDevice device, VkCommandPool commandPool,
    VkCommandPoolResetFlags flags) {
    (void)flags;
    if (!valid_device(device) || !commandPool)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandPool_T* p = reinterpret_cast<VkCommandPool_T*>(commandPool);
    if (!is_obj(&p->h, ObjType::CommandPool))
        return VK_ERROR_INITIALIZATION_FAILED;
    for (VkCommandBuffer_T* cb : p->buffers) {
        cb->recording = false;
        cb->executable = false;
        cb->graphics_pipeline = nullptr;
        cb->compute_pipeline = nullptr;
        cb->bound_sets.clear();
        cb->push_graphics = PushDescriptorBank{};
        cb->push_compute = PushDescriptorBank{};
        cb->vertex_buffers.clear();
        cb->vertex_buffer_sizes.clear();
        cb->index_buffer = nullptr;
        cb->null_index_buffer = false;
        cb->index_offset = 0;
        cb->index_size = 0;
        cb->index_type = VK_INDEX_TYPE_UINT16;
        cb->active_render_pass = nullptr;
        cb->active_framebuffer = nullptr;
        cb->active_fb_views = FramebufferViewSet{};
        cb->active_fb_views_valid = false;
        cb->active_subpass = 0;
        cb->active_render_pass_drew = false;
        cb->active_secondary_contents = false;
        cb->active_inline_allowed = true;
        cb->active_dynamic_rendering = false;
        cb->active_rendering_flags = 0;
        cb->inherited_render_pass = nullptr;
        cb->inherited_subpass = 0;
        cb->inherited_framebuffer = nullptr;
        cb->inherited_dynamic_rendering = false;
        cb->inherited_rendering_flags = 0;
        cb->inherited_color_formats.clear();
        cb->inherited_depth_format = VK_FORMAT_UNDEFINED;
        cb->inherited_stencil_format = VK_FORMAT_UNDEFINED;
        cb->inherited_samples = VK_SAMPLE_COUNT_1_BIT;
        cb->inherited_view_mask = 0;
        cb->inherited_occlusion_query = false;
        cb->inherited_query_flags = 0;
        cb->inherited_pipeline_statistics = 0;
        cb->inherited_conditional_rendering = false;
        cb->secondary_drew = false;
        cb->active_render_area = VkRect2D{};
        cb->active_viewport = VkViewport{};
        cb->active_scissor = VkRect2D{};
        cb->has_dynamic_viewport = false;
        cb->has_dynamic_scissor = false;
        cb->active_line_width = 1.0f;
        cb->active_line_width_fixed = 65536u;
        cb->has_dynamic_line_width = false;
        cb->dyn_has_blend_constants = false;
        std::memset(cb->dyn_blend_constants, 0, sizeof cb->dyn_blend_constants);
        cb->dyn_has_sample_mask = false;
        cb->dyn_sample_mask_samples = VK_SAMPLE_COUNT_1_BIT;
        cb->dyn_sample_mask = 0;
        cb->dyn_has_alpha_to_coverage = false;
        cb->dyn_alpha_to_coverage = false;
        cb->dyn_has_alpha_to_one = false;
        cb->dyn_alpha_to_one = false;
        cb->dyn_has_color_blend_enable = false;
        cb->dyn_has_color_blend_equation = false;
        cb->dyn_has_color_write_mask = false;
        cb->dyn_has_color_write_enable = false;
        cb->dyn_has_vertex_input = false;
        cb->dyn_vertex_bindings.clear();
        cb->dyn_vertex_attributes.clear();
        cb->dyn_vertex_divisors.clear();
        cb->dyn_discard_rectangles.clear();
        cb->dyn_discard_rectangle_set.clear();
        cb->dyn_has_discard_rectangle_enable = false;
        cb->dyn_discard_rectangle_enable = VK_FALSE;
        cb->dyn_has_discard_rectangle_mode = false;
        cb->dyn_discard_rectangle_mode =
            VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
        for (int di = 0; di < 4; ++di) {
            cb->dyn_color_blend_enables[di] = false;
            cb->dyn_color_blend_enable_set[di] = false;
            cb->dyn_color_blend_equations[di] = VkColorBlendEquationEXT{};
            cb->dyn_color_blend_equation_set[di] = false;
            cb->dyn_color_write_masks[di] = 0;
            cb->dyn_color_write_mask_set[di] = false;
            cb->dyn_color_write_enables[di] = false;
            cb->dyn_color_write_enable_set[di] = false;
        }
        cb->initial_device_mask = 1;
        cb->active_device_mask = 1;
        cb->active_render_pass_device_mask = 1;
        cb->active_rasterizer_discard = false;
        cb->has_rasterizer_discard = false;
        cb->active_color_views.clear();
        cb->active_color_formats.clear();
        cb->active_color_layouts.clear();
        cb->active_color_resolve_views.clear();
        cb->active_color_resolve_layouts.clear();
        cb->active_depth_view = nullptr;
        cb->active_has_depth = false;
        cb->active_depth_layout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        cb->active_stencil_view = nullptr;
        cb->active_has_stencil = false;
        cb->active_stencil_layout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        cb->active_depth_resolve_view = nullptr;
        cb->active_depth_resolve_layout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        cb->active_depth_resolve_mode = 0;
        cb->active_stencil_resolve_view = nullptr;
        cb->active_stencil_resolve_layout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        cb->active_stencil_resolve_mode = 0;
        cb->active_conditional = false;
        for (ActiveQueryRecord& aq : cb->active_queries)
            aq = ActiveQueryRecord{};
        std::memset(cb->push, 0, sizeof cb->push);
        cb->cmds.clear();
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkAllocateCommandBuffers(
    VkDevice device, const VkCommandBufferAllocateInfo* pAllocateInfo,
    VkCommandBuffer* pCommandBuffers) {
    if (!valid_device(device) || !pAllocateInfo || !pCommandBuffers)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandPool_T* pool =
        reinterpret_cast<VkCommandPool_T*>(pAllocateInfo->commandPool);
    if (!is_obj(&pool->h, ObjType::CommandPool))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pAllocateInfo->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
        pAllocateInfo->level != VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
        ICD_ERROR("vkAllocateCommandBuffers: unknown command buffer level %d",
                  static_cast<int>(pAllocateInfo->level));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // G6.9g: secondary command buffers are allocated for the bounded
    // render-pass inheritance/execution subset; see vkBeginCommandBuffer and
    // vkCmdExecuteCommands for validation.
    for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; ++i)
        pCommandBuffers[i] = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; ++i) {
        VkCommandBuffer_T* cb = new_obj_alloc<VkCommandBuffer_T>(
            obj_callbacks(pool->h));
        if (!cb) {
            for (uint32_t j = 0; j < i; ++j) {
                VkCommandBuffer_T* prev =
                    reinterpret_cast<VkCommandBuffer_T*>(
                        pCommandBuffers[j]);
                if (prev) {
                    auto it = std::find(pool->buffers.begin(),
                                        pool->buffers.end(), prev);
                    if (it != pool->buffers.end()) pool->buffers.erase(it);
                    free_obj(prev);
                }
                pCommandBuffers[j] = VK_NULL_HANDLE;
            }
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        cb->h.type = ObjType::CommandBuffer;
        cb->device = reinterpret_cast<VkDevice_T*>(device);
        cb->pool = pool;
        cb->is_secondary =
            pAllocateInfo->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        cb->protected_cmdbuf =
            (pool->flags & VK_COMMAND_POOL_CREATE_PROTECTED_BIT) != 0;
        pool->buffers.push_back(cb);
        pCommandBuffers[i] = reinterpret_cast<VkCommandBuffer>(cb);
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkFreeCommandBuffers(
    VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount,
    const VkCommandBuffer* pCommandBuffers) {
    if (!valid_device(device) || !commandPool || !pCommandBuffers) return;
    VkCommandPool_T* pool = reinterpret_cast<VkCommandPool_T*>(commandPool);
    if (!is_obj(&pool->h, ObjType::CommandPool)) return;
    for (uint32_t i = 0; i < commandBufferCount; ++i) {
        VkCommandBuffer_T* cb =
            reinterpret_cast<VkCommandBuffer_T*>(pCommandBuffers[i]);
        if (!cb || !is_obj(&cb->h, ObjType::CommandBuffer)) continue;
        auto it = std::find(pool->buffers.begin(), pool->buffers.end(), cb);
        if (it != pool->buffers.end()) pool->buffers.erase(it);
        free_obj(cb);
    }
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkBeginCommandBuffer(
    VkCommandBuffer commandBuffer,
    const VkCommandBufferBeginInfo* pBeginInfo) {
    aurora::trace::Span trace_span(
        "vkBeginCommandBuffer",
        aurora::trace::Args().u64(
            "commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer)));
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!pBeginInfo ||
        pBeginInfo->sType != VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO) {
        ICD_ERROR("vkBeginCommandBuffer: null pBeginInfo or bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    uint32_t begin_device_mask = 1;
    {
        const VkDeviceGroupCommandBufferBeginInfo* group_begin = nullptr;
        for (const VkBaseInStructure* b =
                 reinterpret_cast<const VkBaseInStructure*>(
                     pBeginInfo->pNext);
             b; b = b->pNext) {
            if (b->sType !=
                VK_STRUCTURE_TYPE_DEVICE_GROUP_COMMAND_BUFFER_BEGIN_INFO) {
                ICD_ERROR("vkBeginCommandBuffer: unsupported pNext structure "
                          "sType %u", static_cast<unsigned>(b->sType));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (group_begin) {
                ICD_ERROR("vkBeginCommandBuffer: duplicate "
                          "VkDeviceGroupCommandBufferBeginInfo in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            group_begin = reinterpret_cast<
                const VkDeviceGroupCommandBufferBeginInfo*>(b);
        }
        if (group_begin) {
            if (!device_has_device_group(cb->device)) {
                ICD_ERROR("vkBeginCommandBuffer: "
                          "VkDeviceGroupCommandBufferBeginInfo requires "
                          "Vulkan 1.1 or VK_KHR_device_group");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (!valid_device_mask(group_begin->deviceMask)) {
                ICD_ERROR("vkBeginCommandBuffer: deviceMask 0x%x is invalid "
                          "for the single-device group (must be 0x1)",
                          group_begin->deviceMask);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            begin_device_mask = group_begin->deviceMask;
        }
    }
    VkRenderPass_T* inherited_rp = nullptr;
    uint32_t inherited_subpass = 0;
    VkFramebuffer_T* inherited_fb = nullptr;
    bool inherited_dynamic = false;
    bool inherited_non_rendering = false;
    VkRenderingFlags inherited_render_flags = 0;
    std::vector<VkFormat> inherited_color_formats;
    VkFormat inherited_depth_format = VK_FORMAT_UNDEFINED;
    VkFormat inherited_stencil_format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits inherited_samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t inherited_view_mask = 0;
    bool inherited_occlusion_query = false;
    VkQueryControlFlags inherited_query_flags = 0;
    VkQueryPipelineStatisticFlags inherited_pipeline_statistics = 0;
    bool inherited_conditional = false;
    if (cb->is_secondary) {
        if (!pBeginInfo ||
            pBeginInfo->sType !=
                VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO ||
            !pBeginInfo->pInheritanceInfo ||
            pBeginInfo->pInheritanceInfo->sType !=
                VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO) {
            ICD_ERROR("vkBeginCommandBuffer: a secondary command buffer "
                      "requires VkCommandBufferInheritanceInfo with a valid "
                      "sType");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const VkCommandBufferInheritanceInfo* ih =
            pBeginInfo->pInheritanceInfo;
        const bool occ_enable = ih->occlusionQueryEnable != VK_FALSE;
        const bool occ_precise =
            cb->device->occlusion_query_precise;
        // Vulkan 1.0 inheritedQueries feature gating:
        //  * VUID-VkCommandBufferInheritanceInfo-occlusionQueryEnable-00056
        //  * VUID-VkCommandBufferInheritanceInfo-queryFlags-02788
        //  * VUID-vkBeginCommandBuffer-commandBuffer-00052 (queryFlags
        //    PRECISE requires occlusionQueryEnable and occlusionQueryPrecise)
        if (!cb->device->inherited_queries &&
            (occ_enable || ih->queryFlags != 0)) {
            ICD_ERROR("vkBeginCommandBuffer: secondary occlusionQueryEnable="
                      "%d/queryFlags 0x%x require the inheritedQueries "
                      "feature to be enabled at device creation",
                      occ_enable ? 1 : 0,
                      static_cast<unsigned>(ih->queryFlags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (ih->queryFlags & ~VK_QUERY_CONTROL_PRECISE_BIT) {
            ICD_ERROR("vkBeginCommandBuffer: unsupported secondary query "
                      "inheritance queryFlags 0x%x",
                      static_cast<unsigned>(ih->queryFlags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((ih->queryFlags & VK_QUERY_CONTROL_PRECISE_BIT) != 0 &&
            (!occ_enable || !occ_precise)) {
            ICD_ERROR("vkBeginCommandBuffer: inherited queryFlags PRECISE "
                      "requires occlusionQueryEnable=VK_TRUE and the "
                      "occlusionQueryPrecise feature (enable=%d precise=%d)",
                      occ_enable ? 1 : 0, occ_precise ? 1 : 0);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        // pipelineStatistics is gated by pipelineStatisticsQuery (current
        // spec VUIDs -00058 and -02789), not by inheritedQueries.
        if (ih->pipelineStatistics != 0 &&
            !cb->device->pipeline_statistics) {
            ICD_ERROR("vkBeginCommandBuffer: secondary pipelineStatistics "
                      "0x%x requires the pipelineStatisticsQuery feature",
                      static_cast<unsigned>(ih->pipelineStatistics));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((ih->pipelineStatistics &
             ~static_cast<VkQueryPipelineStatisticFlags>(
                 kPipelineStatisticAllMask)) != 0) {
            ICD_ERROR("vkBeginCommandBuffer: unsupported secondary "
                      "pipelineStatistics flags 0x%x",
                      static_cast<unsigned>(ih->pipelineStatistics));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        inherited_occlusion_query = occ_enable;
        inherited_query_flags = ih->queryFlags;
        inherited_pipeline_statistics = ih->pipelineStatistics;
        inherited_rp =
            reinterpret_cast<VkRenderPass_T*>(ih->renderPass);
        if (inherited_rp) {
            bool seen_conditional = false;
            for (const VkBaseInStructure* b =
                     reinterpret_cast<const VkBaseInStructure*>(ih->pNext);
                 b; b = b->pNext) {
                if (b->sType ==
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT) {
                    if (seen_conditional) {
                        ICD_ERROR("vkBeginCommandBuffer: duplicate "
                                  "VkCommandBufferInheritanceConditional"
                                  "RenderingInfoEXT in the inheritance pNext "
                                  "chain");
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    seen_conditional = true;
                    const auto* ci = reinterpret_cast<
                        const VkCommandBufferInheritanceConditionalRenderingInfoEXT*>(
                        b);
                    if (ci->conditionalRenderingEnable != VK_FALSE) {
                        if (!cb->device->inherited_conditional_rendering) {
                            ICD_ERROR("vkBeginCommandBuffer: inherited "
                                      "conditional rendering requires "
                                      "VK_EXT_conditional_rendering with "
                                      "inheritedConditionalRendering enabled");
                            return VK_ERROR_FEATURE_NOT_PRESENT;
                        }
                        inherited_conditional = true;
                    }
                } else {
                    ICD_ERROR("vkBeginCommandBuffer: unsupported secondary "
                              "render-pass inheritance pNext structure sType "
                              "%d (only conditional rendering inheritance is "
                              "supported)", static_cast<int>(b->sType));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            if (!is_obj(&inherited_rp->h, ObjType::RenderPass) ||
                inherited_rp->device != cb->device) {
                ICD_ERROR("vkBeginCommandBuffer: secondary command buffer "
                          "inheritance requires a valid render pass for the "
                          "same device");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (ih->subpass >= inherited_rp->subpasses.size()) {
                ICD_ERROR("vkBeginCommandBuffer: inherited subpass %u is not "
                          "part of the render pass (%zu subpass(es))",
                          ih->subpass, inherited_rp->subpasses.size());
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            inherited_subpass = ih->subpass;
            inherited_fb =
                reinterpret_cast<VkFramebuffer_T*>(ih->framebuffer);
            if (inherited_fb &&
                (!is_obj(&inherited_fb->h, ObjType::Framebuffer) ||
                 inherited_fb->device != cb->device ||
                 !render_passes_compatible(
                     inherited_fb->render_pass_compat,
                     snapshot_render_pass_compat(inherited_rp)))) {
                ICD_ERROR("vkBeginCommandBuffer: secondary command buffer "
                          "inherited framebuffer is invalid or not compatible "
                          "with the inherited render pass");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        } else {
            // G6.9g.3: dynamic-rendering secondary command buffer.  The
            // VkCommandBufferInheritanceRenderingInfo structure describes the
            // attachment formats/sample count the primary rendering must use
            // when the secondary is executed.
            if (ih->framebuffer != VK_NULL_HANDLE) {
                ICD_ERROR("vkBeginCommandBuffer: dynamic-rendering secondary "
                          "inheritance requires framebuffer VK_NULL_HANDLE");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            // VkCommandBufferInheritanceInfo::subpass is ignored with
            // dynamic rendering (there is no render pass / subpass index).
            inherited_subpass = 0;
            const VkCommandBufferInheritanceRenderingInfo* iri = nullptr;
            bool seen_conditional = false;
            for (const VkBaseInStructure* b =
                     reinterpret_cast<const VkBaseInStructure*>(ih->pNext);
                 b; b = b->pNext) {
                if (b->sType ==
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO) {
                    if (iri) {
                        ICD_ERROR("vkBeginCommandBuffer: duplicate "
                                  "VkCommandBufferInheritanceRenderingInfo "
                                  "in the inheritance pNext chain");
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    iri = reinterpret_cast<
                        const VkCommandBufferInheritanceRenderingInfo*>(b);
                } else if (b->sType ==
                           VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT) {
                    if (seen_conditional) {
                        ICD_ERROR("vkBeginCommandBuffer: duplicate "
                                  "VkCommandBufferInheritanceConditional"
                                  "RenderingInfoEXT in the inheritance pNext "
                                  "chain");
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    seen_conditional = true;
                    const auto* ci = reinterpret_cast<
                        const VkCommandBufferInheritanceConditionalRenderingInfoEXT*>(
                        b);
                    if (ci->conditionalRenderingEnable != VK_FALSE) {
                        if (!cb->device->inherited_conditional_rendering) {
                            ICD_ERROR("vkBeginCommandBuffer: inherited "
                                      "conditional rendering requires "
                                      "VK_EXT_conditional_rendering with "
                                      "inheritedConditionalRendering enabled");
                            return VK_ERROR_FEATURE_NOT_PRESENT;
                        }
                        inherited_conditional = true;
                    }
                } else {
                    ICD_ERROR("vkBeginCommandBuffer: unsupported secondary "
                              "inheritance pNext structure sType %d "
                              "(only RenderingInfo and ConditionalRendering "
                              "inheritance are supported)",
                              static_cast<int>(b->sType));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            if (!iri) {
                // A secondary command buffer with no render pass, no
                // VkCommandBufferInheritanceRenderingInfo and without
                // RENDER_PASS_CONTINUE is a non-rendering secondary that may
                // record synchronization commands executed outside a render
                // pass (Vulkan 1.3 secondary command buffer rules).  Keep the
                // dynamic-rendering inheritance requirement loud when the
                // caller marks the buffer as RENDER_PASS_CONTINUE.
                if ((pBeginInfo->flags &
                     VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) != 0) {
                    ICD_ERROR("vkBeginCommandBuffer: dynamic-rendering "
                              "secondary inheritance requires "
                              "VkCommandBufferInheritanceRenderingInfo in "
                              "the pNext chain");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                // Non-rendering secondaries support the conditional
                // rendering inheritance structure as well: an enabled
                // secondary may be executed while the primary conditional
                // region is active, and its compute dispatch is gated by
                // the inherited predicate.
                inherited_non_rendering = true;
            } else {
            {
                const VkRenderingFlags allowed_inherited =
                    maintenance7_feature_enabled(cb->device)
                        ? VK_RENDERING_CONTENTS_INLINE_BIT_KHR
                        : 0;
                if (iri->flags & ~allowed_inherited) {
                    if ((iri->flags & VK_RENDERING_CONTENTS_INLINE_BIT_KHR) &&
                        !maintenance7_feature_enabled(cb->device) &&
                        !(iri->flags &
                          ~VK_RENDERING_CONTENTS_INLINE_BIT_KHR)) {
                        ICD_ERROR("vkBeginCommandBuffer: dynamic rendering "
                                  "inheritance flags 0x%x include "
                                  "VK_RENDERING_CONTENTS_INLINE_BIT_KHR which "
                                  "requires the VK_KHR_maintenance7 extension "
                                  "and maintenance7 feature",
                                  static_cast<unsigned>(iri->flags));
                    } else {
                        ICD_ERROR("vkBeginCommandBuffer: unsupported dynamic "
                                  "rendering inheritance flags 0x%x "
                                  "(suspend/resume, legacy dithering and "
                                  "secondary contents flags are outside the "
                                  "subset)",
                                  static_cast<unsigned>(iri->flags));
                    }
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                inherited_render_flags = iri->flags;
            }
            if (iri->viewMask != 0) {
                if ((iri->viewMask & ~kMaxViewMask) != 0) {
                    ICD_ERROR("vkBeginCommandBuffer: inherited dynamic "
                              "rendering viewMask 0x%x exceeds "
                              "maxMultiviewViewCount %u", iri->viewMask,
                              kMaxMultiviewViewCount);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (!cb->device->multiview) {
                    ICD_ERROR("vkBeginCommandBuffer: non-zero inherited "
                              "dynamic rendering viewMask 0x%x requires the "
                              "multiview feature", iri->viewMask);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                // Multiview dynamic-rendering secondaries are outside the
                // bounded subset: the primary rejects viewMask with secondary
                // contents, so reject the inheritance loudly here as well.
                ICD_ERROR("vkBeginCommandBuffer: inherited dynamic rendering "
                          "viewMask 0x%x is not supported (dynamic secondary "
                          "multiview is outside the bounded subset; use "
                          "viewMask=0)", iri->viewMask);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (iri->colorAttachmentCount > 4 ||
                (iri->colorAttachmentCount > 0 &&
                 !iri->pColorAttachmentFormats)) {
                ICD_ERROR("vkBeginCommandBuffer: dynamic rendering secondary "
                          "inheritance supports 0..4 colour formats (got %u)",
                          iri->colorAttachmentCount);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (iri->colorAttachmentCount > 0)
                inherited_color_formats.assign(
                    iri->pColorAttachmentFormats,
                    iri->pColorAttachmentFormats + iri->colorAttachmentCount);
            for (uint32_t i = 0; i < inherited_color_formats.size(); ++i) {
                const VkFormat f = inherited_color_formats[i];
                if (!is_color_attachment_format(f)) {
                    ICD_ERROR("vkBeginCommandBuffer: inherited dynamic colour "
                              "format %d (attachment %u) is not a ROP v2 "
                              "colour attachment",
                              static_cast<int>(f), i);
                    return VK_ERROR_FORMAT_NOT_SUPPORTED;
                }
                if (i > 0 && f == VK_FORMAT_R16G16B16A16_UNORM) {
                    ICD_ERROR("vkBeginCommandBuffer: RGBA16 inherited dynamic "
                              "colour attachment %u is not supported (the "
                              "batched ROP keeps RGBA16 at attachment 0 only)",
                              i);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            inherited_depth_format = iri->depthAttachmentFormat;
            inherited_stencil_format = iri->stencilAttachmentFormat;
            if (inherited_depth_format != VK_FORMAT_UNDEFINED) {
                if (!is_depth_image_format(inherited_depth_format) ||
                    !format_has_depth_aspect(inherited_depth_format)) {
                    ICD_ERROR("vkBeginCommandBuffer: inherited dynamic depth "
                              "format %d is not supported (depth aspect "
                              "required: D16_UNORM, D32_SFLOAT, "
                              "D24_UNORM_S8_UINT, D32_SFLOAT_S8_UINT, "
                              "X8_D24_UNORM_PACK32)",
                              static_cast<int>(inherited_depth_format));
                    return VK_ERROR_FORMAT_NOT_SUPPORTED;
                }
            }
            if (inherited_stencil_format != VK_FORMAT_UNDEFINED &&
                !is_stencil_image_format(inherited_stencil_format)) {
                ICD_ERROR("vkBeginCommandBuffer: inherited dynamic "
                          "stencil format %d is not a stencil format",
                          static_cast<int>(inherited_stencil_format));
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            if (inherited_depth_format != VK_FORMAT_UNDEFINED &&
                is_stencil_image_format(inherited_depth_format)) {
                if (inherited_stencil_format != inherited_depth_format) {
                    ICD_ERROR("vkBeginCommandBuffer: combined dynamic "
                              "depth/stencil format %d requires "
                              "stencilAttachmentFormat to match (got %d)",
                              static_cast<int>(inherited_depth_format),
                              static_cast<int>(inherited_stencil_format));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            } else if (inherited_stencil_format != VK_FORMAT_UNDEFINED) {
                if (inherited_depth_format != VK_FORMAT_UNDEFINED ||
                    inherited_stencil_format != VK_FORMAT_S8_UINT) {
                    ICD_ERROR("vkBeginCommandBuffer: depth-less inherited "
                              "dynamic stencil format %d must be S8_UINT "
                              "with depth UNDEFINED (got depth %d)",
                              static_cast<int>(inherited_stencil_format),
                              static_cast<int>(inherited_depth_format));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            if (iri->rasterizationSamples != VK_SAMPLE_COUNT_1_BIT &&
                iri->rasterizationSamples != VK_SAMPLE_COUNT_4_BIT &&
                iri->rasterizationSamples != VK_SAMPLE_COUNT_8_BIT) {
                ICD_ERROR("vkBeginCommandBuffer: inherited dynamic "
                          "rasterizationSamples %d is outside the 1x/4x/8x "
                          "subset",
                          static_cast<int>(iri->rasterizationSamples));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            inherited_samples = iri->rasterizationSamples;
            inherited_dynamic = true;
            }
        }
    }
    cb->recording = true;
    cb->executable = false;
    cb->graphics_pipeline = nullptr;
    cb->compute_pipeline = nullptr;
    cb->has_dynamic_viewport = false;
    cb->has_dynamic_scissor = false;
    cb->active_viewport = VkViewport{};
    cb->active_scissor = VkRect2D{};
    cb->bound_sets.clear();
    cb->push_graphics = PushDescriptorBank{};
    cb->push_compute = PushDescriptorBank{};
    cb->vertex_buffers.clear();
    cb->vertex_buffer_sizes.clear();
    cb->index_buffer = nullptr;
    cb->null_index_buffer = false;
    cb->index_offset = 0;
    cb->index_size = 0;
    cb->index_type = VK_INDEX_TYPE_UINT16;
    cb->active_render_pass = nullptr;
    cb->active_framebuffer = nullptr;
    cb->active_fb_views = FramebufferViewSet{};
    cb->active_fb_views_valid = false;
    cb->active_subpass = 0;
    cb->active_render_pass_drew = false;
    cb->active_secondary_contents = false;
    cb->active_inline_allowed = true;
    cb->active_dynamic_rendering = false;
    cb->active_rendering_flags = 0;
    cb->active_render_area_valid = false;
    cb->active_render_area = VkRect2D{};
    cb->inherited_render_pass = inherited_rp;
    cb->inherited_subpass = inherited_subpass;
    cb->inherited_framebuffer = inherited_fb;
    cb->inherited_dynamic_rendering = inherited_dynamic;
    cb->inherited_non_rendering = inherited_non_rendering;
    cb->inherited_rendering_flags = inherited_render_flags;
    cb->inherited_color_formats = std::move(inherited_color_formats);
    cb->inherited_depth_format = inherited_depth_format;
    cb->inherited_stencil_format = inherited_stencil_format;
    cb->inherited_samples = inherited_samples;
    cb->inherited_view_mask = inherited_view_mask;
    cb->inherited_occlusion_query = inherited_occlusion_query;
    cb->inherited_query_flags = inherited_query_flags;
    cb->inherited_pipeline_statistics = inherited_pipeline_statistics;
    cb->inherited_conditional_rendering = inherited_conditional;
    cb->secondary_drew = false;
    cb->active_render_area = VkRect2D{};
    cb->active_viewport = VkViewport{};
    cb->active_scissor = VkRect2D{};
    cb->has_dynamic_viewport = false;
    cb->has_dynamic_scissor = false;
    cb->active_line_width = 1.0f;
    cb->active_line_width_fixed = 65536u;
    cb->has_dynamic_line_width = false;
    cb->initial_device_mask = begin_device_mask;
    cb->active_device_mask = begin_device_mask;
    cb->active_render_pass_device_mask = begin_device_mask;
    cb->active_rasterizer_discard = false;
    cb->has_rasterizer_discard = false;
    cb->active_color_views.clear();
    cb->active_color_formats.clear();
    cb->active_color_layouts.clear();
    cb->active_color_resolve_views.clear();
    cb->active_color_resolve_layouts.clear();
    cb->active_depth_view = nullptr;
    cb->active_has_depth = false;
    cb->active_depth_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_stencil_view = nullptr;
    cb->active_has_stencil = false;
    cb->active_stencil_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_depth_resolve_view = nullptr;
    cb->active_depth_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_depth_resolve_mode = 0;
    cb->active_stencil_resolve_view = nullptr;
    cb->active_stencil_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_stencil_resolve_mode = 0;
    for (ActiveQueryRecord& aq : cb->active_queries) aq = ActiveQueryRecord{};
    cb->active_conditional = false;
    cb->dyn_has_viewport = false;
    cb->dyn_has_scissor = false;
    cb->dyn_has_line_width = false;
    cb->dyn_has_line_stipple = false;
    cb->dyn_line_stipple_factor = 1;
    cb->dyn_line_stipple_pattern = 0;
    cb->dyn_has_blend_constants = false;
    std::memset(cb->dyn_blend_constants, 0, sizeof cb->dyn_blend_constants);
    cb->dyn_has_sample_mask = false;
    cb->dyn_sample_mask_samples = VK_SAMPLE_COUNT_1_BIT;
    cb->dyn_sample_mask = 0;
    cb->dyn_has_alpha_to_coverage = false;
    cb->dyn_alpha_to_coverage = false;
    cb->dyn_has_alpha_to_one = false;
    cb->dyn_alpha_to_one = false;
    cb->dyn_has_color_blend_enable = false;
    cb->dyn_has_color_blend_equation = false;
    cb->dyn_has_color_write_mask = false;
    cb->dyn_has_color_write_enable = false;
    cb->dyn_has_vertex_input = false;
    cb->dyn_vertex_bindings.clear();
    cb->dyn_vertex_attributes.clear();
    cb->dyn_vertex_divisors.clear();
    for (int di = 0; di < 4; ++di) {
        cb->dyn_color_blend_enables[di] = false;
        cb->dyn_color_blend_enable_set[di] = false;
        cb->dyn_color_blend_equations[di] = VkColorBlendEquationEXT{};
        cb->dyn_color_blend_equation_set[di] = false;
        cb->dyn_color_write_masks[di] = 0;
        cb->dyn_color_write_mask_set[di] = false;
        cb->dyn_color_write_enables[di] = false;
        cb->dyn_color_write_enable_set[di] = false;
    }
    cb->dyn_has_cull_mode = false;
    cb->dyn_has_front_face = false;
    cb->dyn_has_depth_test = false;
    cb->dyn_has_depth_write = false;
    cb->dyn_has_depth_compare = false;
    cb->dyn_has_stencil_test = false;
    cb->dyn_has_stencil_ops = false;
    cb->dyn_has_stencil_compare_mask_front = false;
    cb->dyn_has_stencil_compare_mask_back = false;
    cb->dyn_has_stencil_write_mask_front = false;
    cb->dyn_has_stencil_write_mask_back = false;
    cb->dyn_has_stencil_reference_front = false;
    cb->dyn_has_stencil_reference_back = false;
    cb->dyn_has_depth_bounds_test = false;
    cb->dyn_has_depth_bounds = false;
    cb->dyn_has_depth_bias_enable = false;
    cb->dyn_has_depth_bias = false;
    cb->dyn_depth_bias_representation =
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    cb->dyn_depth_bias_exact = false;
    cb->dyn_has_topology = false;
    cb->dyn_has_primitive_restart = false;
    cb->dyn_has_vertex_strides = false;
    cb->dyn_has_viewport_count = false;
    cb->dyn_has_scissor_count = false;
    cb->dyn_viewports.clear();
    cb->dyn_viewport_set.clear();
    cb->dyn_scissors.clear();
    cb->dyn_scissor_set.clear();
    cb->dyn_has_rasterizer_discard = false;
    cb->dyn_has_depth_clamp = false;
    cb->dyn_has_depth_clamp_range = false;
    cb->dyn_depth_clamp_mode = VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT;
    cb->dyn_depth_clamp_range = VkDepthClampRangeEXT{0.0f, 1.0f};
    cb->dyn_has_depth_clip_enable = false;
    cb->dyn_depth_clip_enable = false;
    cb->dyn_has_depth_clip_negative_one_to_one = false;
    cb->dyn_depth_clip_negative_one_to_one = false;
    cb->dyn_has_polygon_mode = false;
    cb->dyn_has_logic_op = false;
    cb->dyn_has_logic_op_enable = false;
    cb->dyn_has_provoking_vertex_mode = false;
    cb->dyn_provoking_vertex_mode =
        VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
    cb->dyn_discard_rectangles.clear();
    cb->dyn_discard_rectangle_set.clear();
    cb->dyn_has_discard_rectangle_enable = false;
    cb->dyn_discard_rectangle_enable = VK_FALSE;
    cb->dyn_has_discard_rectangle_mode = false;
    cb->dyn_discard_rectangle_mode =
        VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    cb->dyn_vertex_strides.clear();
    std::memset(cb->push, 0, sizeof cb->push);
    cb->cmds.clear();
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEndCommandBuffer(VkCommandBuffer commandBuffer) {
    aurora::trace::Span trace_span(
        "vkEndCommandBuffer",
        aurora::trace::Args().u64(
            "commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer)));
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!cb->recording) {
        ICD_ERROR("vkEndCommandBuffer: command buffer is not recording");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cb->active_render_pass) {
        ICD_ERROR("vkEndCommandBuffer: a render pass is still active");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cb->active_dynamic_rendering) {
        ICD_ERROR("vkEndCommandBuffer: dynamic rendering is still active");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    for (const ActiveQueryRecord& aq : cb->active_queries) {
        if (aq.pool) {
            ICD_ERROR("vkEndCommandBuffer: %s query (%u) is still active",
                      query_type_label(aq.pool->type), aq.index);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    if (cb->active_conditional) {
        ICD_ERROR("vkEndCommandBuffer: conditional rendering is still active");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    cb->recording = false;
    cb->executable = true;
    trace_span.arg(aurora::trace::Args().num(
        "commandCount", static_cast<int64_t>(cb->cmds.size())));
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandBuffer(
    VkCommandBuffer commandBuffer, VkCommandBufferResetFlags flags) {
    (void)flags;
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer_T* cb = commandBuffer;
    cb->recording = false;
    cb->executable = false;
    cb->graphics_pipeline = nullptr;
    cb->compute_pipeline = nullptr;
    cb->has_dynamic_viewport = false;
    cb->has_dynamic_scissor = false;
    cb->active_viewport = VkViewport{};
    cb->active_scissor = VkRect2D{};
    cb->bound_sets.clear();
    cb->push_graphics = PushDescriptorBank{};
    cb->push_compute = PushDescriptorBank{};
    cb->vertex_buffers.clear();
    cb->vertex_buffer_sizes.clear();
    cb->index_buffer = nullptr;
    cb->null_index_buffer = false;
    cb->index_offset = 0;
    cb->index_size = 0;
    cb->index_type = VK_INDEX_TYPE_UINT16;
    cb->active_render_pass = nullptr;
    cb->active_framebuffer = nullptr;
    cb->active_fb_views = FramebufferViewSet{};
    cb->active_fb_views_valid = false;
    cb->active_subpass = 0;
    cb->active_render_pass_drew = false;
    cb->active_secondary_contents = false;
    cb->active_inline_allowed = true;
    cb->active_dynamic_rendering = false;
    cb->active_rendering_flags = 0;
    cb->active_render_area_valid = false;
    cb->active_render_area = VkRect2D{};
    cb->active_viewport = VkViewport{};
    cb->active_scissor = VkRect2D{};
    cb->has_dynamic_viewport = false;
    cb->has_dynamic_scissor = false;
    cb->active_line_width = 1.0f;
    cb->active_line_width_fixed = 65536u;
    cb->has_dynamic_line_width = false;
    cb->initial_device_mask = 1;
    cb->active_device_mask = 1;
    cb->active_render_pass_device_mask = 1;
    cb->active_rasterizer_discard = false;
    cb->has_rasterizer_discard = false;
    cb->inherited_render_pass = nullptr;
    cb->inherited_subpass = 0;
    cb->inherited_framebuffer = nullptr;
    cb->inherited_dynamic_rendering = false;
    cb->inherited_rendering_flags = 0;
    cb->inherited_color_formats.clear();
    cb->inherited_depth_format = VK_FORMAT_UNDEFINED;
    cb->inherited_stencil_format = VK_FORMAT_UNDEFINED;
    cb->inherited_samples = VK_SAMPLE_COUNT_1_BIT;
    cb->inherited_view_mask = 0;
    cb->inherited_occlusion_query = false;
    cb->inherited_query_flags = 0;
    cb->inherited_pipeline_statistics = 0;
    cb->inherited_conditional_rendering = false;
    cb->secondary_drew = false;
    cb->active_color_views.clear();
    cb->active_color_formats.clear();
    cb->active_color_layouts.clear();
    cb->active_color_resolve_views.clear();
    cb->active_color_resolve_layouts.clear();
    cb->active_depth_view = nullptr;
    cb->active_has_depth = false;
    cb->active_depth_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_stencil_view = nullptr;
    cb->active_has_stencil = false;
    cb->active_stencil_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_depth_resolve_view = nullptr;
    cb->active_depth_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_depth_resolve_mode = 0;
    cb->active_stencil_resolve_view = nullptr;
    cb->active_stencil_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    cb->active_stencil_resolve_mode = 0;
    for (ActiveQueryRecord& aq : cb->active_queries) aq = ActiveQueryRecord{};
    cb->active_conditional = false;
    cb->dyn_has_viewport = false;
    cb->dyn_has_scissor = false;
    cb->dyn_has_line_width = false;
    cb->dyn_has_line_stipple = false;
    cb->dyn_line_stipple_factor = 1;
    cb->dyn_line_stipple_pattern = 0;
    cb->dyn_has_blend_constants = false;
    std::memset(cb->dyn_blend_constants, 0, sizeof cb->dyn_blend_constants);
    cb->dyn_has_sample_mask = false;
    cb->dyn_sample_mask_samples = VK_SAMPLE_COUNT_1_BIT;
    cb->dyn_sample_mask = 0;
    cb->dyn_has_alpha_to_coverage = false;
    cb->dyn_alpha_to_coverage = false;
    cb->dyn_has_alpha_to_one = false;
    cb->dyn_alpha_to_one = false;
    cb->dyn_has_color_blend_enable = false;
    cb->dyn_has_color_blend_equation = false;
    cb->dyn_has_color_write_mask = false;
    cb->dyn_has_color_write_enable = false;
    cb->dyn_has_vertex_input = false;
    cb->dyn_vertex_bindings.clear();
    cb->dyn_vertex_attributes.clear();
    cb->dyn_vertex_divisors.clear();
    for (int di = 0; di < 4; ++di) {
        cb->dyn_color_blend_enables[di] = false;
        cb->dyn_color_blend_enable_set[di] = false;
        cb->dyn_color_blend_equations[di] = VkColorBlendEquationEXT{};
        cb->dyn_color_blend_equation_set[di] = false;
        cb->dyn_color_write_masks[di] = 0;
        cb->dyn_color_write_mask_set[di] = false;
        cb->dyn_color_write_enables[di] = false;
        cb->dyn_color_write_enable_set[di] = false;
    }
    cb->dyn_has_cull_mode = false;
    cb->dyn_has_front_face = false;
    cb->dyn_has_depth_test = false;
    cb->dyn_has_depth_write = false;
    cb->dyn_has_depth_compare = false;
    cb->dyn_has_stencil_test = false;
    cb->dyn_has_stencil_ops = false;
    cb->dyn_has_stencil_compare_mask_front = false;
    cb->dyn_has_stencil_compare_mask_back = false;
    cb->dyn_has_stencil_write_mask_front = false;
    cb->dyn_has_stencil_write_mask_back = false;
    cb->dyn_has_stencil_reference_front = false;
    cb->dyn_has_stencil_reference_back = false;
    cb->dyn_has_depth_bounds_test = false;
    cb->dyn_has_depth_bounds = false;
    cb->dyn_has_depth_bias_enable = false;
    cb->dyn_has_depth_bias = false;
    cb->dyn_depth_bias_representation =
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    cb->dyn_depth_bias_exact = false;
    cb->dyn_has_topology = false;
    cb->dyn_has_primitive_restart = false;
    cb->dyn_has_vertex_strides = false;
    cb->dyn_has_viewport_count = false;
    cb->dyn_has_scissor_count = false;
    cb->dyn_viewports.clear();
    cb->dyn_viewport_set.clear();
    cb->dyn_scissors.clear();
    cb->dyn_scissor_set.clear();
    cb->dyn_has_rasterizer_discard = false;
    cb->dyn_has_depth_clamp = false;
    cb->dyn_has_depth_clamp_range = false;
    cb->dyn_depth_clamp_mode = VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT;
    cb->dyn_depth_clamp_range = VkDepthClampRangeEXT{0.0f, 1.0f};
    cb->dyn_has_depth_clip_enable = false;
    cb->dyn_depth_clip_enable = false;
    cb->dyn_has_depth_clip_negative_one_to_one = false;
    cb->dyn_depth_clip_negative_one_to_one = false;
    cb->dyn_has_polygon_mode = false;
    cb->dyn_has_logic_op = false;
    cb->dyn_has_logic_op_enable = false;
    cb->dyn_has_provoking_vertex_mode = false;
    cb->dyn_provoking_vertex_mode =
        VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
    cb->dyn_discard_rectangles.clear();
    cb->dyn_discard_rectangle_set.clear();
    cb->dyn_has_discard_rectangle_enable = false;
    cb->dyn_discard_rectangle_enable = VK_FALSE;
    cb->dyn_has_discard_rectangle_mode = false;
    cb->dyn_discard_rectangle_mode =
        VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    cb->dyn_vertex_strides.clear();
    std::memset(cb->push, 0, sizeof cb->push);
    cb->cmds.clear();
    return VK_SUCCESS;
}
