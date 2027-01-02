// Graphics command recording (rendering, draw commands, dynamic state setters).
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

// ---------------------------------------------------------------------------
// Graphics command recording
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBeginRenderPass(
    VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo* pBeginInfo,
    VkSubpassContents contents) {
    if (!check_recording(commandBuffer, "vkCmdBeginRenderPass")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdBeginRenderPass")) return;
    if (!pBeginInfo ||
        pBeginInfo->sType != VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO) {
        ICD_ERROR("vkCmdBeginRenderPass: bad or null pBeginInfo");
        return;
    }
    VkRenderPass_T* rp =
        reinterpret_cast<VkRenderPass_T*>(pBeginInfo->renderPass);
    VkFramebuffer_T* fb =
        reinterpret_cast<VkFramebuffer_T*>(pBeginInfo->framebuffer);
    if (!rp || !is_obj(&rp->h, ObjType::RenderPass) || !fb ||
        !is_obj(&fb->h, ObjType::Framebuffer)) {
        ICD_ERROR("vkCmdBeginRenderPass: invalid render pass or framebuffer");
        return;
    }
    if (fb->render_pass_compat.attachments.empty() &&
        !fb->render_pass_compat.subpasses.empty()) {
        fb->render_pass_compat = snapshot_render_pass_compat(fb->render_pass);
    }
    if (fb->render_pass_compat.subpasses.empty() ||
        !render_passes_compatible(fb->render_pass_compat,
                                  snapshot_render_pass_compat(rp))) {
        ICD_ERROR("vkCmdBeginRenderPass: the framebuffer render pass is not "
                  "compatible with this render pass");
        return;
    }
    if (commandBuffer->active_render_pass ||
        commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdBeginRenderPass: a render pass or dynamic rendering is "
                  "already active");
        return;
    }
    if (commandBuffer->active_conditional) {
        ICD_ERROR("vkCmdBeginRenderPass: conditional rendering is active; it "
                  "must not span render-pass boundaries");
        return;
    }
    const bool maintenance7_contents =
        contents ==
        VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR;
    if (contents != VK_SUBPASS_CONTENTS_INLINE &&
        contents != VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS &&
        !maintenance7_contents) {
        ICD_ERROR("vkCmdBeginRenderPass: unsupported subpass contents %d "
                  "(only INLINE, SECONDARY_COMMAND_BUFFERS and "
                  "INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR are supported)",
                  static_cast<int>(contents));
        return;
    }
    if (maintenance7_contents &&
        !maintenance7_feature_enabled(commandBuffer->device)) {
        ICD_ERROR("vkCmdBeginRenderPass: "
                  "VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_"
                  "KHR requires the VK_KHR_maintenance7 extension and "
                  "maintenance7 feature (VUID-vkCmdBeginRenderPass-contents-"
                  "09640)");
        return;
    }
    const VkRenderPassAttachmentBeginInfo* begin_attachments = nullptr;
    const VkDeviceGroupRenderPassBeginInfo* group_begin = nullptr;
    int begin_chain_count = 0;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pBeginInfo->pNext);
         s; s = s->pNext) {
        if (++begin_chain_count > 16) {
            ICD_ERROR("vkCmdBeginRenderPass: malformed or cyclic pNext chain");
            return;
        }
        if (s->sType ==
            VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO) {
            if (begin_attachments) {
                ICD_ERROR("vkCmdBeginRenderPass: duplicate "
                          "VkRenderPassAttachmentBeginInfo in pNext");
                return;
            }
            begin_attachments = reinterpret_cast<
                const VkRenderPassAttachmentBeginInfo*>(s);
        } else if (s->sType ==
                   VK_STRUCTURE_TYPE_DEVICE_GROUP_RENDER_PASS_BEGIN_INFO) {
            if (group_begin) {
                ICD_ERROR("vkCmdBeginRenderPass: duplicate "
                          "VkDeviceGroupRenderPassBeginInfo in pNext");
                return;
            }
            group_begin = reinterpret_cast<
                const VkDeviceGroupRenderPassBeginInfo*>(s);
        } else {
            ICD_ERROR("vkCmdBeginRenderPass: unsupported pNext structure "
                      "sType %u", static_cast<unsigned>(s->sType));
            return;
        }
    }
    VkRect2D effective_render_area = pBeginInfo->renderArea;
    if (!resolve_device_group_render_pass_begin(
            "vkCmdBeginRenderPass", commandBuffer, group_begin, fb->width,
            fb->height, pBeginInfo->renderArea, &effective_render_area))
        return;
    const bool use_device_render_area =
        group_begin && group_begin->deviceRenderAreaCount != 0;
    FramebufferViewSet resolved_views;
    if (fb->imageless) {
        if (!begin_attachments) {
            ICD_ERROR("vkCmdBeginRenderPass: the imageless framebuffer "
                      "requires VkRenderPassAttachmentBeginInfo in the "
                      "pBeginInfo pNext chain");
            return;
        }
        if (begin_attachments->attachmentCount !=
            fb->attachment_infos.size()) {
            ICD_ERROR("vkCmdBeginRenderPass: VkRenderPassAttachmentBeginInfo "
                      "attachmentCount %u does not match the imageless "
                      "framebuffer attachment count %zu",
                      begin_attachments->attachmentCount,
                      fb->attachment_infos.size());
            return;
        }
        if (begin_attachments->attachmentCount > 0 &&
            !begin_attachments->pAttachments) {
            ICD_ERROR("vkCmdBeginRenderPass: null pAttachments with "
                      "attachmentCount %u",
                      begin_attachments->attachmentCount);
            return;
        }
        std::vector<VkImageView_T*> views;
        views.reserve(begin_attachments->attachmentCount);
        for (uint32_t i = 0; i < begin_attachments->attachmentCount; ++i)
            views.push_back(reinterpret_cast<VkImageView_T*>(
                begin_attachments->pAttachments[i]));
        VkResult vrv = resolve_imageless_framebuffer_views(
            fb, rp, views, &resolved_views, "vkCmdBeginRenderPass");
        if (vrv != VK_SUCCESS) return;
    } else {
        if (begin_attachments && begin_attachments->attachmentCount != 0) {
            ICD_ERROR("vkCmdBeginRenderPass: VkRenderPassAttachmentBeginInfo "
                      "with attachmentCount %u requires an imageless "
                      "framebuffer", begin_attachments->attachmentCount);
            return;
        }
        resolved_views = framebuffer_view_set(fb);
    }
    if (!use_device_render_area &&
        !validate_render_area("vkCmdBeginRenderPass", pBeginInfo->renderArea,
                              fb->width, fb->height))
        return;
    if ((!group_begin || group_begin->deviceRenderAreaCount == 0) &&
        (pBeginInfo->renderArea.extent.width == 0 ||
         pBeginInfo->renderArea.extent.height == 0)) {
        ICD_ERROR("vkCmdBeginRenderPass: renderArea extent must be non-zero "
                  "(%ux%u)", pBeginInfo->renderArea.extent.width,
                  pBeginInfo->renderArea.extent.height);
        return;
    }
    const VkRect2D rp_area = effective_render_area;
    Cmd c;
    c.kind = Cmd::Kind::BeginRenderPass;
    c.render_pass = rp;
    c.framebuffer = fb;
    c.fb_views = resolved_views;
    c.has_fb_views = true;
    c.has_render_area = true;
    c.render_area = effective_render_area;
    const uint32_t color_count =
        static_cast<uint32_t>(rp->attachments.size());
    // Vulkan clearValueCount must cover the highest attachment index that
    // uses loadOp (or stencilLoadOp) CLEAR.
    uint32_t needed_clears = 0;
    for (uint32_t i = 0; i < color_count; ++i) {
        const VkAttachmentDescription& ad = rp->attachments[i].desc;
        const bool clear =
            ad.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
            (format_has_stencil_aspect(ad.format) &&
             ad.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
        if (clear) needed_clears = i + 1;
    }
    if (pBeginInfo->clearValueCount < needed_clears) {
        ICD_ERROR("vkCmdBeginRenderPass: loadOp CLEAR requires %u clear "
                  "value(s), got %u",
                  needed_clears, pBeginInfo->clearValueCount);
        return;
    }
    if (pBeginInfo->clearValueCount > 0 && !pBeginInfo->pClearValues) {
        ICD_ERROR("vkCmdBeginRenderPass: null pClearValues with "
                  "clearValueCount %u", pBeginInfo->clearValueCount);
        return;
    }
    if (pBeginInfo->clearValueCount > 0 && pBeginInfo->pClearValues) {
        for (uint32_t i = 0; i < pBeginInfo->clearValueCount; ++i)
            c.clear_values.push_back(pBeginInfo->pClearValues[i]);
        c.clear_value = c.clear_values[0];
        const uint32_t check_count =
            std::min<uint32_t>(pBeginInfo->clearValueCount,
                               static_cast<uint32_t>(rp->attachments.size()));
        for (uint32_t i = 0; i < check_count; ++i) {
            const VkAttachmentDescription& ad = rp->attachments[i].desc;
            if (format_has_depth_aspect(ad.format) &&
                ad.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
                !validate_clear_depth_value(
                    commandBuffer->device, ad.format,
                    pBeginInfo->pClearValues[i].depthStencil.depth,
                    "vkCmdBeginRenderPass"))
                return;
        }
    }
    if (!validate_protected_record(commandBuffer, c, "vkCmdBeginRenderPass"))
        return;
    commandBuffer->active_render_pass = rp;
    commandBuffer->active_framebuffer = fb;
    commandBuffer->active_fb_views = resolved_views;
    commandBuffer->active_fb_views_valid = true;
    commandBuffer->active_layer_count = fb->layers;
    commandBuffer->active_subpass = 0;
    commandBuffer->active_render_pass_drew = false;
    commandBuffer->active_render_area_valid = true;
    commandBuffer->active_render_area = rp_area;
    commandBuffer->active_render_pass_device_mask =
        group_begin ? group_begin->deviceMask
                    : commandBuffer->active_device_mask;
    commandBuffer->active_secondary_contents =
        contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS ||
        maintenance7_contents;
    commandBuffer->active_inline_allowed =
        contents != VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS;
    commandBuffer->active_clear = c.clear_value;
    commandBuffer->active_depth_clear = c.depth_clear;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdEndRenderPass(VkCommandBuffer commandBuffer) {
    if (!check_recording(commandBuffer, "vkCmdEndRenderPass")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdEndRenderPass")) return;
    if (!commandBuffer->active_render_pass) {
        ICD_ERROR("vkCmdEndRenderPass: no render pass is active");
        return;
    }
    // Queries begun outside (scope 0) may contain the complete render pass.
    // Queries begun inside this render pass must end in the same subpass.
    for (const ActiveQueryRecord& aq : commandBuffer->active_queries) {
        if (aq.pool && aq.scope != 0) {
            ICD_ERROR("vkCmdEndRenderPass: %s query %u was begun inside the "
                      "render pass; end it before ending the render pass",
                      query_type_label(aq.pool->type), aq.index);
            return;
        }
    }
    if (commandBuffer->active_conditional) {
        ICD_ERROR("vkCmdEndRenderPass: conditional rendering is still active; "
                  "end it before ending the render pass");
        return;
    }
    const uint32_t subpass_count = static_cast<uint32_t>(
        commandBuffer->active_render_pass->subpasses.size());
    if (commandBuffer->active_subpass + 1 != subpass_count) {
        ICD_ERROR("vkCmdEndRenderPass: subpass %u of %u is active; call "
                  "vkCmdNextSubpass before ending the render pass",
                  commandBuffer->active_subpass, subpass_count);
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::EndRenderPass;
    c.render_pass = commandBuffer->active_render_pass;
    c.framebuffer = commandBuffer->active_framebuffer;
    c.fb_views = commandBuffer->active_fb_views;
    c.has_fb_views = commandBuffer->active_fb_views_valid;
    c.render_pass_drew = commandBuffer->active_render_pass_drew;
    if (!validate_protected_record(commandBuffer, c, "vkCmdEndRenderPass"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
    commandBuffer->active_render_pass = nullptr;
    commandBuffer->active_framebuffer = nullptr;
    commandBuffer->active_fb_views = FramebufferViewSet{};
    commandBuffer->active_fb_views_valid = false;
    commandBuffer->active_layer_count = 1;
    commandBuffer->active_subpass = 0;
    commandBuffer->active_render_pass_drew = false;
    commandBuffer->active_secondary_contents = false;
    commandBuffer->active_inline_allowed = true;
    commandBuffer->active_render_area_valid = false;
    commandBuffer->active_render_area = VkRect2D{};
    commandBuffer->active_render_pass_device_mask =
        commandBuffer->active_device_mask;
}

// G6.9g.2 bounded multi-subpass transitions (core + render-pass 2 forms).
static void record_next_subpass(VkCommandBuffer_T* cb,
                                VkSubpassContents contents,
                                const char* what) {
    if (!check_recording(cb, what)) return;
    if (reject_secondary_command(cb, what)) return;
    if (!cb->active_render_pass) {
        ICD_ERROR("%s: no render pass is active", what);
        return;
    }
    for (const ActiveQueryRecord& aq : cb->active_queries) {
        if (aq.pool && aq.scope != 0) {
            ICD_ERROR("%s: %s query %u was begun inside the render pass; "
                      "end it before vkCmdNextSubpass", what,
                      query_type_label(aq.pool->type), aq.index);
            return;
        }
    }
    if (cb->active_conditional) {
        ICD_ERROR("%s: conditional rendering is active; it must not span "
                  "subpass transitions", what);
        return;
    }
    const bool maintenance7_contents =
        contents ==
        VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR;
    if (contents != VK_SUBPASS_CONTENTS_INLINE &&
        contents != VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS &&
        !maintenance7_contents) {
        ICD_ERROR("%s: unsupported subpass contents %d", what,
                  static_cast<int>(contents));
        return;
    }
    if (maintenance7_contents &&
        !maintenance7_feature_enabled(cb->device)) {
        ICD_ERROR("%s: VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_"
                  "BUFFERS_KHR requires the VK_KHR_maintenance7 extension and "
                  "maintenance7 feature (VUID-VkSubpassBeginInfo-contents-"
                  "09382)", what);
        return;
    }
    const uint32_t subpass_count = static_cast<uint32_t>(
        cb->active_render_pass->subpasses.size());
    if (cb->active_subpass + 1 >= subpass_count) {
        ICD_ERROR("%s: subpass %u is the last subpass of the render pass",
                  what, cb->active_subpass);
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::NextSubpass;
    c.render_pass = cb->active_render_pass;
    c.framebuffer = cb->active_framebuffer;
    c.fb_views = cb->active_fb_views;
    c.has_fb_views = cb->active_fb_views_valid;
    c.subpass = cb->active_subpass;
    c.next_subpass = cb->active_subpass + 1;
    if (!validate_protected_record(cb, c, what)) return;
    cb->cmds.push_back(std::move(c));
    cb->active_subpass = c.next_subpass;
    cb->active_secondary_contents =
        contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS ||
        maintenance7_contents;
    cb->active_inline_allowed =
        contents != VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdNextSubpass(VkCommandBuffer commandBuffer, VkSubpassContents contents) {
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return;
    record_next_subpass(commandBuffer, contents, "vkCmdNextSubpass");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdNextSubpass2(
    VkCommandBuffer commandBuffer, const VkSubpassBeginInfo* pSubpassBeginInfo,
    const VkSubpassEndInfo* pSubpassEndInfo) {
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return;
    if (!pSubpassBeginInfo ||
        pSubpassBeginInfo->sType !=
            VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO ||
        !pSubpassEndInfo ||
        pSubpassEndInfo->sType != VK_STRUCTURE_TYPE_SUBPASS_END_INFO) {
        ICD_ERROR("vkCmdNextSubpass2: bad or null subpass begin/end info");
        return;
    }
    if (pSubpassBeginInfo->pNext || pSubpassEndInfo->pNext) {
        ICD_ERROR("vkCmdNextSubpass2: subpass begin/end pNext chains are not "
                  "supported");
        return;
    }
    record_next_subpass(commandBuffer, pSubpassBeginInfo->contents,
                        "vkCmdNextSubpass2");
}

// G6.9g bounded secondary command buffer execution.  Only render-pass
// secondary buffers recorded with a matching inherited render pass/subpass 0
// (and either the matching framebuffer or a null framebuffer resolved to the
// active one) can be executed while a render pass begun with
// VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS is active.  The whole list is
// validated before anything is recorded.
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdExecuteCommands(
    VkCommandBuffer commandBuffer, uint32_t commandBufferCount,
    const VkCommandBuffer* pCommandBuffers) {
    if (!check_recording(commandBuffer, "vkCmdExecuteCommands")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (cb->is_secondary) {
        ICD_ERROR("vkCmdExecuteCommands: nested execution from a secondary "
                  "command buffer is not supported");
        return;
    }
    const bool non_rendering_execute =
        !cb->active_render_pass && !cb->active_dynamic_rendering;
    if (!non_rendering_execute && !cb->active_secondary_contents) {
        if (cb->active_dynamic_rendering) {
            ICD_ERROR("vkCmdExecuteCommands: the active dynamic rendering was "
                      "begun without "
                      "VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT");
        } else {
            ICD_ERROR("vkCmdExecuteCommands: the active render pass was begun "
                      "with VK_SUBPASS_CONTENTS_INLINE; use "
                      "VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS or "
                      "VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_"
                      "BUFFERS_KHR");
        }
        return;
    }
    if (commandBufferCount == 0) return;
    if (!pCommandBuffers) {
        ICD_ERROR("vkCmdExecuteCommands: commandBufferCount %u with a null "
                  "pCommandBuffers",
                  commandBufferCount);
        return;
    }
    VkImageView_T* active_anchor_view = nullptr;
    if (!cb->active_color_views.empty() && cb->active_color_views[0])
        active_anchor_view = cb->active_color_views[0];
    else if (cb->active_has_depth && cb->active_depth_view)
        active_anchor_view = cb->active_depth_view;
    else if (cb->active_has_stencil && cb->active_stencil_view)
        active_anchor_view = cb->active_stencil_view;
    const VkSampleCountFlagBits active_samples =
        (active_anchor_view && active_anchor_view->image)
            ? active_anchor_view->image->info.samples
            : VK_SAMPLE_COUNT_1_BIT;
    auto validate_dynamic_secondary = [&](VkCommandBuffer_T* sec,
                                          uint32_t i) -> bool {
        if (!sec->inherited_dynamic_rendering ||
            sec->inherited_render_pass != nullptr) {
            ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u was "
                      "not recorded with dynamic-rendering inheritance "
                      "(renderPass must be VK_NULL_HANDLE)", i);
            return false;
        }
        if (sec->inherited_framebuffer != nullptr) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u must inherit a null framebuffer", i);
            return false;
        }
        if (sec->inherited_rendering_flags !=
                (cb->active_rendering_flags &
                 ~VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) ||
            sec->inherited_view_mask != cb->active_view_mask) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u inheritance flags/viewMask do not "
                      "match the active rendering", i);
            return false;
        }
        if (sec->inherited_color_formats.size() !=
                cb->active_color_formats.size() ||
            sec->inherited_color_formats != cb->active_color_formats) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u inherited colour attachment formats "
                      "that do not match the active rendering", i);
            return false;
        }
        const VkFormat want_depth = cb->active_has_depth
                                        ? cb->active_depth_format
                                        : VK_FORMAT_UNDEFINED;
        if (sec->inherited_depth_format != want_depth) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u inherited depth format %d but the "
                      "active depth attachment format is %d", i,
                      static_cast<int>(sec->inherited_depth_format),
                      static_cast<int>(want_depth));
            return false;
        }
        const VkFormat want_stencil = cb->active_has_stencil
                                          ? cb->active_depth_format
                                          : VK_FORMAT_UNDEFINED;
        if (sec->inherited_stencil_format != want_stencil) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u inherited stencil format %d but the "
                      "active stencil attachment format is %d", i,
                      static_cast<int>(sec->inherited_stencil_format),
                      static_cast<int>(want_stencil));
            return false;
        }
        if (sec->inherited_samples != active_samples) {
            ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                      "command buffer %u inherited %d samples but the active "
                      "attachments use %d", i,
                      static_cast<int>(sec->inherited_samples),
                      static_cast<int>(active_samples));
            return false;
        }
        for (const Cmd& sc : sec->cmds) {
            if (sc.kind == Cmd::Kind::BeginQuery ||
                sc.kind == Cmd::Kind::EndQuery ||
                sc.kind == Cmd::Kind::WriteTimestamp ||
                sc.kind == Cmd::Kind::BeginConditionalRendering ||
                sc.kind == Cmd::Kind::EndConditionalRendering) {
                continue;
            }
            if (sc.kind == Cmd::Kind::ClearAttachments) {
                if (!sc.dynamic_rendering || sc.render_pass != nullptr ||
                    sc.framebuffer != nullptr || sc.subpass != 0) {
                    ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering "
                              "secondary command buffer %u has a clear "
                              "recorded outside its inherited dynamic "
                              "rendering", i);
                    return false;
                }
                continue;
            }
            if (sc.kind != Cmd::Kind::Draw) {
                ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                          "command buffer %u contains a command outside the "
                          "bounded draw/query/conditional subset", i);
                return false;
            }
            if (!sc.dynamic_rendering || sc.render_pass != nullptr ||
                sc.framebuffer != nullptr || sc.subpass != 0) {
                ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                          "command buffer %u has a draw recorded outside its "
                          "inherited dynamic rendering", i);
                return false;
            }
            if (!sc.pipeline ||
                !is_obj(&sc.pipeline->h, ObjType::Pipeline) ||
                !sc.pipeline->dynamic_rendering ||
                sc.pipeline->device != cb->device) {
                ICD_ERROR("vkCmdExecuteCommands: dynamic-rendering secondary "
                          "command buffer %u has an invalid or incompatible "
                          "pipeline", i);
                return false;
            }
        }
        return true;
    };
    std::vector<VkCommandBuffer_T*> secondary;
    secondary.reserve(commandBufferCount);
    bool any_draw = false;
    for (uint32_t i = 0; i < commandBufferCount; ++i) {
        VkCommandBuffer_T* sec = reinterpret_cast<VkCommandBuffer_T*>(
            pCommandBuffers[i]);
        if (!is_obj(&sec->h, ObjType::CommandBuffer)) {
            ICD_ERROR("vkCmdExecuteCommands: command buffer %u is invalid", i);
            return;
        }
        if (sec->device != cb->device) {
            ICD_ERROR("vkCmdExecuteCommands: command buffer %u belongs to a "
                      "different device", i);
            return;
        }
        if (sec->protected_cmdbuf != cb->protected_cmdbuf) {
            ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u is "
                      "%s but the primary command buffer is %s "
                      "(protectedNoFault=VK_FALSE forbids mixing)", i,
                      sec->protected_cmdbuf ? "protected" : "unprotected",
                      cb->protected_cmdbuf ? "protected" : "unprotected");
            return;
        }
        if (!sec->is_secondary) {
            ICD_ERROR("vkCmdExecuteCommands: command buffer %u is not a "
                      "secondary command buffer", i);
            return;
        }
        if (sec->recording || !sec->executable) {
            ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u is "
                      "not executable (begin/end recording first)", i);
            return;
        }
        // inheritedQueries feature and query/conditional inheritance.
        // VUID-vkCmdExecuteCommands-commandBuffer-00101: without the
        // inheritedQueries feature the primary must not have any active
        // query when executing secondaries.
        bool primary_has_active_query = false;
        for (const ActiveQueryRecord& aq : cb->active_queries)
            if (aq.pool) {
                primary_has_active_query = true;
                break;
            }
        if (primary_has_active_query && !cb->device->inherited_queries) {
            ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u "
                      "cannot be executed while a primary query is active "
                      "because the inheritedQueries feature is not enabled",
                      i);
            return;
        }
        for (const ActiveQueryRecord& aq_rec : cb->active_queries) {
            if (!aq_rec.pool) continue;
            VkQueryPool_T* aq = aq_rec.pool;
            if (aq->type == VK_QUERY_TYPE_OCCLUSION) {
                // VUID-vkCmdExecuteCommands-pCommandBuffers-00102/00103:
                // occlusionQueryEnable must be VK_TRUE and every active
                // query flag bit must be enabled by the secondary's
                // conservative inheritance mask.
                if (!sec->inherited_occlusion_query) {
                    ICD_ERROR("vkCmdExecuteCommands: secondary command "
                              "buffer %u occlusionQueryEnable=VK_FALSE while "
                              "an occlusion query is active in the primary",
                              i);
                    return;
                }
                if ((aq_rec.flags & ~sec->inherited_query_flags) != 0) {
                    ICD_ERROR("vkCmdExecuteCommands: secondary command "
                              "buffer %u inherited queryFlags 0x%x do not "
                              "include active occlusion query flags 0x%x",
                              i,
                              static_cast<unsigned>(
                                  sec->inherited_query_flags),
                              static_cast<unsigned>(aq_rec.flags));
                    return;
                }
            } else if (aq->type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
                // VUID-vkCmdExecuteCommands-pCommandBuffers-00104: every
                // statistic counted by the active pool must be enabled by
                // the secondary's conservative inheritance mask.
                if ((aq->statistics &
                     ~sec->inherited_pipeline_statistics) != 0) {
                    ICD_ERROR("vkCmdExecuteCommands: secondary command "
                              "buffer %u inherited pipelineStatistics 0x%x "
                              "do not include active query statistics 0x%x",
                              i,
                              static_cast<unsigned>(
                                  sec->inherited_pipeline_statistics),
                              static_cast<unsigned>(aq->statistics));
                    return;
                }
            } else {
                ICD_ERROR("vkCmdExecuteCommands: primary active query type "
                          "%d is not inheritable",
                          static_cast<int>(aq->type));
                return;
            }
            // VUID-vkCmdExecuteCommands-pCommandBuffers-00105 forbids the
            // secondary from beginning a query type that is active in the
            // primary. A secondary-local query of a different type is allowed
            // and runs concurrently with the inherited primary query (the
            // bounded path supports one active query per query type).
            for (const Cmd& sc : sec->cmds) {
                if (sc.kind == Cmd::Kind::BeginQuery && sc.query_pool &&
                    query_type_slot(sc.query_pool->type) ==
                        query_type_slot(aq->type)) {
                    ICD_ERROR("vkCmdExecuteCommands: secondary command "
                              "buffer %u begins a query of type %s while the "
                              "primary has an active query of that type",
                              i, query_type_label(sc.query_pool->type));
                    return;
                }
                if (sc.kind == Cmd::Kind::ResetQueryPool &&
                    sc.query_pool == aq &&
                    aurora::query::ranges_overlap(
                        aq_rec.index, aq_rec.query_count, sc.query_index,
                        sc.query_count)) {
                    ICD_ERROR("vkCmdExecuteCommands: secondary command "
                              "buffer %u resets the active primary query",
                              i);
                    return;
                }
                if (sc.kind == Cmd::Kind::CopyQueryPoolResults &&
                    sc.query_pool == aq &&
                    aurora::query::ranges_overlap(
                        aq_rec.index, aq_rec.query_count, sc.query_index,
                        sc.query_count)) {
                    ICD_ERROR("vkCmdExecuteCommands: secondary command "
                              "buffer %u copies the active primary query",
                              i);
                    return;
                }
            }
        }
        // VK_EXT_conditional_rendering: conditionalRenderingEnable=VK_TRUE
        // permits execution both inside and outside an active primary
        // conditional region; VK_FALSE (or no inheritance structure) requires
        // the primary conditional region to be inactive. A secondary local
        // conditional region is self-contained and cannot be nested inside an
        // active inherited primary conditional region.
        if (cb->active_conditional && !sec->inherited_conditional_rendering) {
            ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u "
                      "conditionalRenderingEnable=VK_FALSE cannot execute "
                      "while primary conditional rendering is active", i);
            return;
        }
        if (cb->active_conditional) {
            for (const Cmd& sc : sec->cmds) {
                if (sc.kind == Cmd::Kind::BeginConditionalRendering) {
                    ICD_ERROR("vkCmdExecuteCommands: secondary command "
                              "buffer %u begins conditional rendering while "
                              "the primary conditional region is active "
                              "(nested conditional rendering is not allowed)",
                              i);
                    return;
                }
            }
        } else {
            bool local_active = false;
            for (const Cmd& sc : sec->cmds) {
                if (sc.kind == Cmd::Kind::BeginConditionalRendering) {
                    if (local_active) {
                        ICD_ERROR("vkCmdExecuteCommands: secondary command "
                                  "buffer %u has nested conditional rendering",
                                  i);
                        return;
                    }
                    local_active = true;
                } else if (sc.kind == Cmd::Kind::EndConditionalRendering) {
                    if (!local_active) {
                        ICD_ERROR("vkCmdExecuteCommands: secondary command "
                                  "buffer %u ends conditional rendering "
                                  "without a matching begin", i);
                        return;
                    }
                    local_active = false;
                }
            }
            if (local_active) {
                ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u "
                          "leaves conditional rendering open", i);
                return;
            }
        }
        if (non_rendering_execute) {
            if (!sec->inherited_non_rendering) {
                ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u "
                          "was not recorded as a non-rendering secondary "
                          "(renderPass must be VK_NULL_HANDLE and no "
                          "inheritance rendering info)", i);
                return;
            }
            for (const Cmd& sc : sec->cmds) {
                if (sc.kind == Cmd::Kind::Dispatch) {
                    if (sc.indirect || !sc.pipeline ||
                        !is_obj(&sc.pipeline->h, ObjType::Pipeline) ||
                        sc.pipeline->kind != PipelineKind::Compute ||
                        sc.pipeline->device != cb->device) {
                        ICD_ERROR("vkCmdExecuteCommands: non-rendering "
                                  "secondary command buffer %u has an "
                                  "invalid compute dispatch pipeline", i);
                        return;
                    }
                    continue;
                }
                if (sc.kind != Cmd::Kind::Barrier &&
                    sc.kind != Cmd::Kind::SetEvent &&
                    sc.kind != Cmd::Kind::ResetEvent &&
                    sc.kind != Cmd::Kind::WaitEvents &&
                    sc.kind != Cmd::Kind::BeginQuery &&
                    sc.kind != Cmd::Kind::EndQuery &&
                    sc.kind != Cmd::Kind::WriteTimestamp &&
                    sc.kind != Cmd::Kind::ResetQueryPool &&
                    sc.kind != Cmd::Kind::CopyQueryPoolResults &&
                    sc.kind != Cmd::Kind::BeginConditionalRendering &&
                    sc.kind != Cmd::Kind::EndConditionalRendering &&
                    sc.kind != Cmd::Kind::CopyBuffer &&
                    sc.kind != Cmd::Kind::FillBuffer &&
                    sc.kind != Cmd::Kind::UpdateBuffer &&
                    sc.kind != Cmd::Kind::CopyImageToBuffer &&
                    sc.kind != Cmd::Kind::CopyBufferToImage &&
                    sc.kind != Cmd::Kind::CopyImage &&
                    sc.kind != Cmd::Kind::BlitImage &&
                    sc.kind != Cmd::Kind::ResolveImage &&
                    sc.kind != Cmd::Kind::ClearColorImage &&
                    sc.kind != Cmd::Kind::ClearDepthStencilImage) {
                    ICD_ERROR("vkCmdExecuteCommands: non-rendering secondary "
                              "command buffer %u contains a command outside "
                              "the synchronization/query/compute-dispatch/"
                              "conditional subset", i);
                    return;
                }
            }
            secondary.push_back(sec);
            continue;
        }
        if (cb->active_dynamic_rendering) {
            if (!validate_dynamic_secondary(sec, i)) return;
        } else {
            if (sec->inherited_render_pass != cb->active_render_pass) {
                ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u "
                          "inherited a different render pass than the active "
                          "render pass", i);
                return;
            }
            if (sec->inherited_subpass != cb->active_subpass) {
                ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u "
                          "inherited subpass %u but subpass %u is active", i,
                          sec->inherited_subpass, cb->active_subpass);
                return;
            }
            if (sec->inherited_framebuffer &&
                cb->active_framebuffer &&
                sec->inherited_framebuffer->layers !=
                    cb->active_framebuffer->layers) {
                ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u "
                          "inherited a framebuffer with %u layer(s) but the "
                          "active render pass framebuffer has %u layer(s)",
                          i, sec->inherited_framebuffer->layers,
                          cb->active_framebuffer->layers);
                return;
            }
            if (sec->inherited_framebuffer &&
                sec->inherited_framebuffer != cb->active_framebuffer) {
                ICD_ERROR("vkCmdExecuteCommands: secondary command buffer %u "
                          "inherited a different framebuffer than the active "
                          "render pass framebuffer", i);
                return;
            }
            for (const Cmd& sc : sec->cmds) {
                if (sc.kind == Cmd::Kind::BeginQuery ||
                    sc.kind == Cmd::Kind::EndQuery ||
                    sc.kind == Cmd::Kind::WriteTimestamp ||
                    sc.kind == Cmd::Kind::BeginConditionalRendering ||
                    sc.kind == Cmd::Kind::EndConditionalRendering) {
                    continue;
                }
                if (sc.kind != Cmd::Kind::Draw &&
                    sc.kind != Cmd::Kind::ClearAttachments) {
                    ICD_ERROR("vkCmdExecuteCommands: secondary command buffer "
                              "%u contains a command outside the bounded "
                              "draw/clear/query/conditional subset", i);
                    return;
                }
                if (sc.render_pass != cb->active_render_pass ||
                    (sc.framebuffer &&
                     sc.framebuffer != cb->active_framebuffer) ||
                    sc.subpass != cb->active_subpass) {
                    ICD_ERROR("vkCmdExecuteCommands: secondary command buffer "
                              "%u has a command recorded for another "
                              "render-pass subpass/framebuffer", i);
                    return;
                }
            }
        }
        any_draw = any_draw || sec->secondary_drew;
        secondary.push_back(sec);
    }
    Cmd c;
    c.kind = Cmd::Kind::ExecuteCommands;
    c.non_rendering_execute = non_rendering_execute;
    c.has_render_area = cb->active_render_area_valid;
    c.render_area = cb->active_render_area;
    if (cb->active_dynamic_rendering) {
        c.dynamic_rendering = true;
        c.rendering_flags = cb->active_rendering_flags;
        c.render_area = cb->active_render_area;
        c.color_views = cb->active_color_views;
        c.color_formats = cb->active_color_formats;
        c.color_layouts = cb->active_color_layouts;
        c.color_resolve_views = cb->active_color_resolve_views;
        c.color_resolve_layouts = cb->active_color_resolve_layouts;
        c.depth_view = cb->active_depth_view;
        c.has_depth = cb->active_has_depth;
        c.depth_layout = cb->active_depth_layout;
        c.stencil_view = cb->active_stencil_view;
        c.has_stencil = cb->active_has_stencil;
        c.stencil_layout = cb->active_stencil_layout;
        c.depth_format = cb->active_depth_format;
        c.view_mask = cb->active_view_mask;
        c.layer_count = cb->active_layer_count;
    } else if (cb->active_render_pass) {
        c.fb_views = cb->active_fb_views;
        c.has_fb_views = cb->active_fb_views_valid;
    }
    c.secondary_cmds = std::move(secondary);
    if (!validate_protected_record(cb, c, "vkCmdExecuteCommands")) return;
    cb->cmds.push_back(std::move(c));
    if (any_draw && cb->active_render_pass) cb->active_render_pass_drew = true;
}

// Dynamic rendering is a second front end onto the same attachment machinery:
// 1..4 colour views (optional all-or-none per-attachment 1x AVERAGE colour
// resolves), an optional shared D32/D24S8/D32S8 depth/stencil attachment with
// bounded depth/stencil resolves, per-attachment load/store ops and clear
// values are validated here and carried on the BeginRendering/EndRendering
// commands. It never synthesizes a render pass or framebuffer and never falls
// back to another backend: draws use the same attachment lists and batched
// MRT ROP engine as render passes. The render area must cover the whole
// attachment because the RTL/RefBackend path renders the full attachment
// extent.
extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdBeginRendering(VkCommandBuffer commandBuffer,
                    const VkRenderingInfo* pRenderingInfo) {
    aurora::trace::Span trace_span(
        "vkCmdBeginRendering",
        aurora::trace::Args().num(
            "colorAttachmentCount",
            pRenderingInfo ? pRenderingInfo->colorAttachmentCount : 0));
    if (!check_recording(commandBuffer, "vkCmdBeginRendering")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdBeginRendering")) return;
    if (!pRenderingInfo ||
        pRenderingInfo->sType != VK_STRUCTURE_TYPE_RENDERING_INFO) {
        ICD_ERROR("vkCmdBeginRendering: bad or null pRenderingInfo");
        return;
    }
    const VkDeviceGroupRenderPassBeginInfo* group_begin = nullptr;
    int begin_chain_count = 0;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(
                 pRenderingInfo->pNext);
         s; s = s->pNext) {
        if (++begin_chain_count > 16) {
            ICD_ERROR("vkCmdBeginRendering: malformed or cyclic pNext chain");
            return;
        }
        if (s->sType !=
            VK_STRUCTURE_TYPE_DEVICE_GROUP_RENDER_PASS_BEGIN_INFO) {
            ICD_ERROR("vkCmdBeginRendering: unsupported pNext structure "
                      "sType %u", static_cast<unsigned>(s->sType));
            return;
        }
        if (group_begin) {
            ICD_ERROR("vkCmdBeginRendering: duplicate "
                      "VkDeviceGroupRenderPassBeginInfo in pNext");
            return;
        }
        group_begin = reinterpret_cast<
            const VkDeviceGroupRenderPassBeginInfo*>(s);
    }
    if (commandBuffer->active_render_pass ||
        commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdBeginRendering: a render pass or dynamic rendering is "
                  "already active");
        return;
    }
    if (commandBuffer->active_conditional) {
        ICD_ERROR("vkCmdBeginRendering: conditional rendering is active; it "
                  "must not span dynamic-rendering boundaries");
        return;
    }
    // G6.9g.3 / VK_KHR_maintenance7: dynamic rendering supports inline draws
    // (flags 0 or VK_RENDERING_CONTENTS_INLINE_BIT_KHR with maintenance7) and
    // secondary command buffers (VK_RENDERING_CONTENTS_SECONDARY_COMMAND_
    // BUFFERS_BIT), including both together when maintenance7 enables the
    // inline bit.  Suspend/resume, legacy dithering and fragment-shading-rate
    // flags remain outside the bounded subset.
    const bool m7_inline =
        maintenance7_feature_enabled(commandBuffer->device);
    const VkRenderingFlags allowed_contents_flags =
        VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
        (m7_inline ? VK_RENDERING_CONTENTS_INLINE_BIT_KHR : 0);
    if (pRenderingInfo->flags & ~allowed_contents_flags) {
        if ((pRenderingInfo->flags & VK_RENDERING_CONTENTS_INLINE_BIT_KHR) &&
            !m7_inline &&
            !(pRenderingInfo->flags &
              ~(VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
                VK_RENDERING_CONTENTS_INLINE_BIT_KHR))) {
            ICD_ERROR("vkCmdBeginRendering: "
                      "VK_RENDERING_CONTENTS_INLINE_BIT_KHR requires the "
                      "VK_KHR_maintenance7 extension and maintenance7 feature "
                      "(VUID-VkRenderingInfo-flags-10012)");
        } else {
            ICD_ERROR("vkCmdBeginRendering: flags 0x%x are not supported "
                      "(suspend/resume, legacy dithering and fragment shading "
                      "rate are outside the subset)",
                      static_cast<unsigned>(pRenderingInfo->flags));
        }
        return;
    }
    const uint32_t dynamic_view_mask = pRenderingInfo->viewMask;
    if (dynamic_view_mask != 0) {
        if ((dynamic_view_mask & ~kMaxViewMask) != 0) {
            ICD_ERROR("vkCmdBeginRendering: viewMask 0x%x exceeds "
                      "maxMultiviewViewCount %u", dynamic_view_mask,
                      kMaxMultiviewViewCount);
            return;
        }
        if (!commandBuffer->device->multiview) {
            ICD_ERROR("vkCmdBeginRendering: non-zero viewMask 0x%x requires "
                      "the multiview feature", dynamic_view_mask);
            return;
        }
    }
    // Vulkan 1.3 dynamic rendering: layerCount defines non-multiview layered
    // rendering and is ignored when viewMask is non-zero.  The bounded subset
    // supports layerCount 1..maxImageArrayLayers on 2D/2D_ARRAY views; every
    // attachment view must provide at least layerCount layers from its
    // baseArrayLayer.  Multiview broadcasts through the view mask.
    const uint32_t requested_layer_count = pRenderingInfo->layerCount;
    const bool secondary_contents =
        (pRenderingInfo->flags &
         VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) != 0;
    const bool inline_contents =
        !secondary_contents ||
        (pRenderingInfo->flags & VK_RENDERING_CONTENTS_INLINE_BIT_KHR) != 0;
    if (requested_layer_count > kMaxImageArrayLayers) {
        ICD_ERROR("vkCmdBeginRendering: layerCount %u exceeds "
                  "maxFramebufferLayers %u", requested_layer_count,
                  kMaxImageArrayLayers);
        return;
    }
    if (dynamic_view_mask == 0 && requested_layer_count == 0) {
        ICD_ERROR("vkCmdBeginRendering: layerCount must not be 0");
        return;
    }
    // Multiview dynamic-rendering secondaries are outside the bounded
    // subset because VkCommandBufferInheritanceRenderingInfo viewMask
    // inheritance is rejected at vkBeginCommandBuffer.  Reject the primary
    // combination loudly at begin instead of deferring to execution.
    if (dynamic_view_mask != 0 && secondary_contents) {
        ICD_ERROR("vkCmdBeginRendering: multiview viewMask 0x%x with "
                  "secondary command buffers is not supported (dynamic "
                  "secondary inheritance viewMask must be 0)",
                  dynamic_view_mask);
        return;
    }
    // Non-multiview layerCount>1 with secondary command buffers is allowed:
    // VkCommandBufferInheritanceRenderingInfo has no layerCount field, so the
    // primary render pass instance's layerCount governs shader Layer routing,
    // out-of-range discard and ClearAttachments bounds at execution.
    auto dynamic_view_mask_layers = [](uint32_t mask) -> uint32_t {
        uint32_t layers = 0;
        while (mask) {
            ++layers;
            mask >>= 1;
        }
        return layers ? layers : 1u;
    };
    const uint32_t required_dynamic_layers =
        dynamic_view_mask != 0 ? dynamic_view_mask_layers(dynamic_view_mask)
                               : 1u;
    auto dynamic_attachment_view_ok = [&](VkImageView_T* iv,
                                          const char* role,
                                          uint32_t index) -> bool {
        if (dynamic_view_mask == 0) {
            if (requested_layer_count > 1) {
                if (iv->view_type != VK_IMAGE_VIEW_TYPE_2D &&
                    iv->view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
                    ICD_ERROR("vkCmdBeginRendering: layered %s attachment %u "
                              "must be a 2D or 2D_ARRAY view", role, index);
                    return false;
                }
                if (iv->layer_count < requested_layer_count) {
                    ICD_ERROR("vkCmdBeginRendering: layered %s attachment %u "
                              "view layerCount %u is smaller than the %u "
                              "layer(s) required by layerCount %u", role,
                              index, iv->layer_count, requested_layer_count,
                              requested_layer_count);
                    return false;
                }
                return true;
            }
            if ((iv->view_type != VK_IMAGE_VIEW_TYPE_2D &&
                 iv->view_type != VK_IMAGE_VIEW_TYPE_1D &&
                 iv->view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
                 iv->view_type != VK_IMAGE_VIEW_TYPE_1D_ARRAY) ||
                iv->layer_count < 1) {
                ICD_ERROR("vkCmdBeginRendering: %s attachment %u must be a "
                          "1D or 2D view", role, index);
                return false;
            }
            return true;
        }
        if (iv->view_type != VK_IMAGE_VIEW_TYPE_2D &&
            iv->view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
            ICD_ERROR("vkCmdBeginRendering: multiview %s attachment %u must "
                      "be a 2D or 2D_ARRAY view", role, index);
            return false;
        }
        if (iv->layer_count < required_dynamic_layers) {
            ICD_ERROR("vkCmdBeginRendering: multiview %s attachment %u view "
                      "layerCount %u is smaller than the %u layer(s) required "
                      "by viewMask 0x%x", role, index, iv->layer_count,
                      required_dynamic_layers, dynamic_view_mask);
            return false;
        }
        if (iv->image->info.samples == VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: 8x multisampled multiview %s "
                      "attachment %u is not supported (1x/4x layered MSAA "
                      "only)", role, index);
            return false;
        }
        return true;
    };
    if (pRenderingInfo->colorAttachmentCount > 4 ||
        (pRenderingInfo->colorAttachmentCount > 0 &&
         !pRenderingInfo->pColorAttachments)) {
        ICD_ERROR("vkCmdBeginRendering: 0..4 colour attachments are supported "
                  "(got %u)",
                  pRenderingInfo->colorAttachmentCount);
        return;
    }
    const bool separate_ds =
        reinterpret_cast<VkDevice_T*>(commandBuffer->device)
            ->separate_depth_stencil_layouts;
    const uint32_t color_count = pRenderingInfo->colorAttachmentCount;
    std::vector<VkImageView_T*> color_views;
    std::vector<VkImage_T*> color_images;
    std::vector<VkFormat> color_formats;
    std::vector<VkImageLayout> color_layouts;
    std::vector<VkAttachmentLoadOp> color_load_ops;
    std::vector<VkAttachmentStoreOp> color_store_ops;
    std::vector<VkClearValue> color_clears;
    color_views.reserve(color_count);
    color_images.reserve(color_count);
    color_formats.reserve(color_count);
    color_layouts.reserve(color_count);
    color_load_ops.reserve(color_count);
    color_store_ops.reserve(color_count);
    color_clears.reserve(color_count);
    for (uint32_t i = 0; i < color_count; ++i) {
        const VkRenderingAttachmentInfo& ca =
            pRenderingInfo->pColorAttachments[i];
        if (ca.sType != VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO) {
            ICD_ERROR("vkCmdBeginRendering: bad colour attachment %u sType", i);
            return;
        }
        VkImageView_T* color_view =
            reinterpret_cast<VkImageView_T*>(ca.imageView);
        if (!is_obj(&color_view->h, ObjType::ImageView) ||
            !color_view->image ||
            !is_obj(&color_view->image->h, ObjType::Image)) {
            ICD_ERROR("vkCmdBeginRendering: invalid colour attachment %u view",
                      i);
            return;
        }
        if (color_view->device != commandBuffer->device ||
            color_view->image->device != commandBuffer->device) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u view or image "
                      "belongs to a different device", i);
            return;
        }
        VkImage_T* color_image = color_view->image;
        if (!dynamic_attachment_view_ok(color_view, "colour", i))
            return;
        if (!color_image->bound) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u image is not "
                      "bound",
                      i);
            return;
        }
        if (!(color_view->usage &
              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u image was "
                      "not created with COLOR_ATTACHMENT usage", i);
            return;
        }
        if (ca.imageLayout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
            ca.imageLayout != VK_IMAGE_LAYOUT_GENERAL) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u layout %d is "
                      "outside the subset (COLOR_ATTACHMENT_OPTIMAL or "
                      "GENERAL only)",
                      i, static_cast<int>(ca.imageLayout));
            return;
        }
        if (!attachment_load_op_supported(commandBuffer->device,
                                          ca.loadOp)) {
            ICD_ERROR("vkCmdBeginRendering: unsupported colour attachment %u "
                      "loadOp %d%s",
                      i, static_cast<int>(ca.loadOp),
                      ca.loadOp == VK_ATTACHMENT_LOAD_OP_NONE_EXT
                          ? " (VK_ATTACHMENT_LOAD_OP_NONE_EXT requires "
                            "VK_EXT_load_store_op_none)"
                          : "");
            return;
        }
        if (!attachment_store_op_supported(commandBuffer->device,
                                           ca.storeOp)) {
            ICD_ERROR("vkCmdBeginRendering: unsupported colour attachment %u "
                      "storeOp %d%s",
                      i, static_cast<int>(ca.storeOp),
                      ca.storeOp == VK_ATTACHMENT_STORE_OP_NONE_EXT
                          ? " (VK_ATTACHMENT_STORE_OP_NONE requires Vulkan "
                            "1.3 or VK_EXT_load_store_op_none)"
                          : "");
            return;
        }
        if (!is_color_attachment_format(color_view->format)) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u format %d is "
                      "not a ROP v2 colour attachment",
                      i, static_cast<int>(color_view->format));
            return;
        }
        if (i > 0 &&
            (color_view->format == VK_FORMAT_R16G16B16A16_UNORM ||
             format_bytes_per_pixel(color_view->format) > 4)) {
            ICD_ERROR("vkCmdBeginRendering: 8/16-byte colour attachment %u "
                      "is not supported (the batched ROP keeps 8/16-byte "
                      "formats at attachment 0 only)", i);
            return;
        }
        if (is_narrow_color_attachment_format(color_view->format) &&
            color_image->info.samples != VK_SAMPLE_COUNT_1_BIT) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u format %d "
                      "supports 1x only (narrow R8/R8G8)", i,
                      static_cast<int>(color_view->format));
            return;
        }
        if (color_image->info.samples != VK_SAMPLE_COUNT_1_BIT &&
            color_image->info.samples != VK_SAMPLE_COUNT_4_BIT &&
            color_image->info.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: colour attachment %u sample count "
                      "%d is outside the 1x/4x/8x subset",
                      i, static_cast<int>(color_image->info.samples));
            return;
        }
        if (i > 0) {
            if (image_view_effective_width(color_view) !=
                    image_view_effective_width(color_views[0]) ||
                image_view_effective_height(color_view) !=
                    image_view_effective_height(color_views[0])) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u extent "
                          "%ux%u does not match attachment 0 %ux%u",
                          i, image_view_effective_width(color_view),
                          image_view_effective_height(color_view),
                          image_view_effective_width(color_views[0]),
                          image_view_effective_height(color_views[0]));
                return;
            }
            if (color_image->info.samples != color_images[0]->info.samples) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u sample "
                          "count %d does not match attachment 0 %d",
                          i, static_cast<int>(color_image->info.samples),
                          static_cast<int>(color_images[0]->info.samples));
                return;
            }
        }
        // G6.9 MRT + MSAA supports all four ROP colour formats (RGBA8,
        // RGB10A2, sRGB8_ALPHA8, RGBA16 at attachment 0 only); vanish
        // unsupported sample counts were rejected above.
        color_views.push_back(color_view);
        color_images.push_back(color_image);
        color_formats.push_back(color_view->format);
        color_layouts.push_back(ca.imageLayout);
        color_load_ops.push_back(ca.loadOp);
        color_store_ops.push_back(ca.storeOp);
        color_clears.push_back(ca.clearValue);
    }
    for (size_t a = 0; a < color_images.size(); ++a) {
        for (size_t b = a + 1; b < color_images.size(); ++b) {
            if (color_images[a] == color_images[b]) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment slots %zu "
                          "and %zu alias the same image", a, b);
                return;
            }
        }
    }
    // G6.9f dynamic colour resolve: all-or-none per pass, exact per-field
    // average only (matching render-pass resolve attachments and the ROP's
    // bounded resolve phase). Every colour attachment must carry a valid 1x
    // matching-format resolve view and the AVERAGE resolve mode.
    // P2 dynamic colour resolve: per-attachment AVERAGE resolve or NONE
    // (partial resolves are supported).  A resolve view without AVERAGE mode,
    // AVERAGE without a view, or unsupported modes are rejected loudly.
    bool any_color_resolve = false;
    for (uint32_t i = 0; i < color_count; ++i) {
        const VkRenderingAttachmentInfo& ca =
            pRenderingInfo->pColorAttachments[i];
        if (ca.resolveMode != VK_RESOLVE_MODE_NONE ||
            ca.resolveImageView != VK_NULL_HANDLE)
            any_color_resolve = true;
    }
    std::vector<VkImageView_T*> color_resolve_views;
    std::vector<VkImageLayout> color_resolve_layouts;
    if (any_color_resolve) {
        for (uint32_t i = 0; i < color_count; ++i) {
            uint32_t rcode = 100;
            if (!(rtl_color_format(color_formats[i], &rcode) && rcode <= 4)) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u format "
                          "%d does not support MSAA resolve", i,
                          static_cast<int>(color_formats[i]));
                return;
            }
        }
        if (color_images[0]->info.samples != VK_SAMPLE_COUNT_4_BIT &&
            color_images[0]->info.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: dynamic colour resolve requires "
                      "4x or 8x colour attachments");
            return;
        }
        color_resolve_views.reserve(color_count);
        color_resolve_layouts.reserve(color_count);
        for (uint32_t i = 0; i < color_count; ++i) {
            const VkRenderingAttachmentInfo& ca =
                pRenderingInfo->pColorAttachments[i];
            if (ca.resolveMode == VK_RESOLVE_MODE_NONE) {
                if (ca.resolveImageView != VK_NULL_HANDLE) {
                    ICD_ERROR("vkCmdBeginRendering: colour attachment %u "
                              "resolveImageView must be null when resolveMode "
                              "is NONE", i);
                    return;
                }
                color_resolve_views.push_back(nullptr);
                color_resolve_layouts.push_back(
                    VK_IMAGE_LAYOUT_UNDEFINED);
                continue;
            }
            if (ca.resolveMode != VK_RESOLVE_MODE_AVERAGE_BIT) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u "
                          "resolveMode 0x%x is not supported (only NONE or "
                          "AVERAGE per attachment)", i,
                          static_cast<unsigned>(ca.resolveMode));
                return;
            }
            if (ca.resolveImageView == VK_NULL_HANDLE) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u AVERAGE "
                          "resolve requires a resolveImageView", i);
                return;
            }
            VkImageView_T* rv =
                reinterpret_cast<VkImageView_T*>(ca.resolveImageView);
            if (!is_obj(&rv->h, ObjType::ImageView) || !rv->image ||
                !is_obj(&rv->image->h, ObjType::Image)) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u has an "
                          "invalid resolve image view", i);
                return;
            }
            if (rv->device != commandBuffer->device ||
                rv->image->device != commandBuffer->device) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "view or image belongs to a different device", i);
                return;
            }
            VkImage_T* rimg = rv->image;
            if (!rimg->bound) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "image is not bound", i);
                return;
            }
            if (!(rv->usage &
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "image was not created with COLOR_ATTACHMENT usage",
                          i);
                return;
            }
            if (!dynamic_attachment_view_ok(rv, "colour resolve", i))
                return;
            if (rimg->info.samples != VK_SAMPLE_COUNT_1_BIT) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "attachment must be 1x", i);
                return;
            }
            if (rv->format != color_formats[i]) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "view format %d must match the colour attachment "
                          "view format %d", i,
                          static_cast<int>(rv->format),
                          static_cast<int>(color_formats[i]));
                return;
            }
            if (image_view_effective_width(rv) !=
                    image_view_effective_width(color_views[i]) ||
                image_view_effective_height(rv) !=
                    image_view_effective_height(color_views[i])) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "view extent does not match the colour attachment", i);
                return;
            }
            for (uint32_t s = 0; s < color_count; ++s) {
                if (rimg == color_images[s]) {
                    ICD_ERROR("vkCmdBeginRendering: colour attachment %u "
                              "resolve image aliases colour attachment %u", i,
                              s);
                    return;
                }
            }
            for (uint32_t s = 0; s < i; ++s) {
                if (rimg == color_resolve_views[s]->image) {
                    ICD_ERROR("vkCmdBeginRendering: colour attachment %u "
                              "resolve image aliases resolve attachment %u",
                              i, s);
                    return;
                }
            }
            if (ca.resolveImageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                !is_supported_color_layout(ca.resolveImageLayout)) {
                ICD_ERROR("vkCmdBeginRendering: colour attachment %u resolve "
                          "layout %d is outside the supported colour layouts",
                          i, static_cast<int>(ca.resolveImageLayout));
                return;
            }
            color_resolve_views.push_back(rv);
            color_resolve_layouts.push_back(ca.resolveImageLayout);
        }
    }
    VkImageView_T* depth_view = nullptr;
    VkImage_T* depth_image = nullptr;
    VkImageLayout depth_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentLoadOp depth_load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    VkAttachmentStoreOp depth_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    VkClearValue depth_clear{};
    VkImageView_T* depth_resolve_view = nullptr;
    VkImageLayout depth_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t depth_resolve_mode = 0;
    if (pRenderingInfo->pDepthAttachment &&
        pRenderingInfo->pDepthAttachment->imageView != VK_NULL_HANDLE) {
        const VkRenderingAttachmentInfo& da =
            *pRenderingInfo->pDepthAttachment;
        if (da.sType != VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO) {
            ICD_ERROR("vkCmdBeginRendering: bad depth attachment sType");
            return;
        }
        depth_view = reinterpret_cast<VkImageView_T*>(da.imageView);
        if (!is_obj(&depth_view->h, ObjType::ImageView) || !depth_view->image ||
            !is_obj(&depth_view->image->h, ObjType::Image)) {
            ICD_ERROR("vkCmdBeginRendering: invalid depth attachment view");
            return;
        }
        if (depth_view->device != commandBuffer->device ||
            depth_view->image->device != commandBuffer->device) {
            ICD_ERROR("vkCmdBeginRendering: depth attachment view or image "
                      "belongs to a different device");
            return;
        }
        depth_image = depth_view->image;
        for (uint32_t s = 0; s < color_images.size(); ++s) {
            if (depth_image == color_images[s]) {
                ICD_ERROR("vkCmdBeginRendering: depth attachment aliases "
                          "colour attachment %u", s);
                return;
            }
        }
        for (uint32_t s = 0; s < color_resolve_views.size(); ++s) {
            if (depth_image == color_resolve_views[s]->image) {
                ICD_ERROR("vkCmdBeginRendering: depth attachment aliases "
                          "colour resolve attachment %u", s);
                return;
            }
        }
        if (!dynamic_attachment_view_ok(depth_view, "depth", 0)) return;
        if (!depth_image->bound) {
            ICD_ERROR("vkCmdBeginRendering: depth attachment image is not "
                      "bound");
            return;
        }
        if (!(depth_view->usage &
              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
            ICD_ERROR("vkCmdBeginRendering: depth attachment image was not "
                      "created with DEPTH_STENCIL_ATTACHMENT usage");
            return;
        }
        if (!is_depth_image_format(depth_view->format) ||
            !format_has_depth_aspect(depth_view->format)) {
            ICD_ERROR("vkCmdBeginRendering: depth format %d is not supported "
                      "(depth aspect required: D16_UNORM, D32_SFLOAT, "
                      "D24_UNORM_S8_UINT, D32_SFLOAT_S8_UINT, "
                      "X8_D24_UNORM_PACK32; S8_UINT is stencil-only)",
                      static_cast<int>(depth_view->format));
            return;
        }
        if (depth_view->format == VK_FORMAT_D16_UNORM &&
            depth_image->info.samples != VK_SAMPLE_COUNT_1_BIT) {
            ICD_ERROR("vkCmdBeginRendering: D16_UNORM depth attachments are "
                      "1x only (MSAA D16 is not implemented)");
            return;
        }
        if (depth_image->info.samples != VK_SAMPLE_COUNT_1_BIT &&
            depth_image->info.samples != VK_SAMPLE_COUNT_4_BIT &&
            depth_image->info.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: depth attachment sample count %d "
                      "is outside the 1x/4x/8x subset",
                      static_cast<int>(depth_image->info.samples));
            return;
        }
        if (!resolve_mode_code(da.resolveMode, false,
                               &depth_resolve_mode)) {
            ICD_ERROR("vkCmdBeginRendering: unsupported dynamic depth resolve "
                      "mode 0x%x (SAMPLE_ZERO/AVERAGE/MIN/MAX supported)",
                      static_cast<unsigned>(da.resolveMode));
            return;
        }
        if (depth_resolve_mode != 0 &&
            depth_view->format == VK_FORMAT_D16_UNORM) {
            ICD_ERROR("vkCmdBeginRendering: D16_UNORM dynamic depth resolve "
                      "is not supported (D32_SFLOAT, D24_UNORM_S8_UINT and "
                      "D32_SFLOAT_S8_UINT only)");
            return;
        }
        if (depth_resolve_mode == 0) {
            if (da.resolveImageView != VK_NULL_HANDLE) {
                ICD_ERROR("vkCmdBeginRendering: depth resolveImageView must be "
                          "null when resolveMode is NONE");
                return;
            }
        } else {
            if (da.resolveImageView == VK_NULL_HANDLE) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve requires "
                          "a resolveImageView");
                return;
            }
            VkImageView_T* drv =
                reinterpret_cast<VkImageView_T*>(da.resolveImageView);
            if (!is_obj(&drv->h, ObjType::ImageView) || !drv->image ||
                !is_obj(&drv->image->h, ObjType::Image)) {
                ICD_ERROR("vkCmdBeginRendering: invalid dynamic depth resolve "
                          "image view");
                return;
            }
            if (drv->device != commandBuffer->device ||
                drv->image->device != commandBuffer->device) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve view or "
                          "image belongs to a different device");
                return;
            }
            VkImage_T* rimg = drv->image;
            if (!rimg->bound) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve image is "
                          "not bound");
                return;
            }
            if (!(drv->usage &
                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve image "
                          "was not created with DEPTH_STENCIL_ATTACHMENT "
                          "usage");
                return;
            }
            if (!dynamic_attachment_view_ok(drv, "depth resolve", 0))
                return;
            if (rimg->info.samples != VK_SAMPLE_COUNT_1_BIT) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve "
                          "attachment must be 1x");
                return;
            }
            if (drv->format != depth_view->format) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve view "
                          "format %d must match the depth attachment view "
                          "format %d",
                          static_cast<int>(drv->format),
                          static_cast<int>(depth_view->format));
                return;
            }
            if (image_view_effective_width(drv) !=
                    image_view_effective_width(depth_view) ||
                image_view_effective_height(drv) !=
                    image_view_effective_height(depth_view)) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve extent "
                          "does not match the depth attachment");
                return;
            }
            if (da.resolveImageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                da.resolveImageLayout ==
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                !is_depth_aspect_layout(da.resolveImageLayout, separate_ds)) {
                ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve layout "
                          "%d is outside the supported depth layouts",
                          static_cast<int>(da.resolveImageLayout));
                return;
            }
            if (rimg == depth_image) {
                ICD_ERROR("vkCmdBeginRendering: depth resolve image aliases "
                          "the depth attachment");
                return;
            }
            for (uint32_t s = 0; s < color_images.size(); ++s) {
                if (rimg == color_images[s]) {
                    ICD_ERROR("vkCmdBeginRendering: depth resolve image "
                              "aliases colour attachment %u", s);
                    return;
                }
            }
            for (uint32_t s = 0; s < color_resolve_views.size(); ++s) {
                if (rimg == color_resolve_views[s]->image) {
                    ICD_ERROR("vkCmdBeginRendering: depth resolve image "
                              "aliases colour resolve attachment %u", s);
                    return;
                }
            }
            depth_resolve_view = drv;
            depth_resolve_layout = da.resolveImageLayout;
        }
        if (depth_resolve_mode != 0 &&
            depth_image->info.samples != VK_SAMPLE_COUNT_4_BIT &&
            depth_image->info.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: dynamic depth resolve requires a "
                      "4x or 8x depth attachment");
            return;
        }
        if (da.imageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
            !is_depth_aspect_layout(da.imageLayout, separate_ds)) {
            ICD_ERROR("vkCmdBeginRendering: depth layout %d is not a valid "
                      "depth attachment layout%s",
                      static_cast<int>(da.imageLayout),
                      separate_ds ? "" : " (enable separateDepthStencilLayouts "
                                         "for depth-only layouts)");
            return;
        }
        depth_layout = da.imageLayout;
        if (!color_images.empty() &&
            (image_view_effective_width(depth_view) !=
                 image_view_effective_width(color_views[0]) ||
             image_view_effective_height(depth_view) !=
                 image_view_effective_height(color_views[0]) ||
             depth_image->info.samples != color_images[0]->info.samples)) {
            ICD_ERROR("vkCmdBeginRendering: depth attachment extent/samples "
                      "must match colour attachment 0");
            return;
        }
        if (!attachment_load_op_supported(commandBuffer->device,
                                          da.loadOp)) {
            ICD_ERROR("vkCmdBeginRendering: unsupported depth loadOp %d%s",
                      static_cast<int>(da.loadOp),
                      da.loadOp == VK_ATTACHMENT_LOAD_OP_NONE_EXT
                          ? " (VK_ATTACHMENT_LOAD_OP_NONE_EXT requires "
                            "VK_EXT_load_store_op_none)"
                          : "");
            return;
        }
        if (!attachment_store_op_supported(commandBuffer->device,
                                           da.storeOp)) {
            ICD_ERROR("vkCmdBeginRendering: unsupported depth storeOp %d%s",
                      static_cast<int>(da.storeOp),
                      da.storeOp == VK_ATTACHMENT_STORE_OP_NONE_EXT
                          ? " (VK_ATTACHMENT_STORE_OP_NONE requires Vulkan "
                            "1.3 or VK_EXT_load_store_op_none)"
                          : "");
            return;
        }
        depth_load_op = da.loadOp;
        depth_store_op = da.storeOp;
        depth_clear = da.clearValue;
        if (depth_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
            !validate_clear_depth_value(
                commandBuffer->device, depth_view->format,
                depth_clear.depthStencil.depth, "vkCmdBeginRendering"))
            return;
    }
    // G6.9f dynamic stencil attachment / combined depth-stencil support. A
    // combined D24S8/D32S8 depth attachment requires pStencilAttachment to
    // name the same non-arrayed 2D view/layout; stencil resolve modes are
    // SAMPLE_ZERO/MIN/MAX (AVERAGE rejected loudly).
    VkImageView_T* stencil_view = nullptr;
    VkImage_T* stencil_image = nullptr;
    VkImageLayout stencil_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentLoadOp stencil_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    VkAttachmentStoreOp stencil_store_op =
        VK_ATTACHMENT_STORE_OP_DONT_CARE;
    VkClearValue stencil_clear{};
    VkImageView_T* stencil_resolve_view = nullptr;
    VkImageLayout stencil_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t stencil_resolve_mode = 0;
    if (pRenderingInfo->pStencilAttachment &&
        pRenderingInfo->pStencilAttachment->imageView != VK_NULL_HANDLE) {
        const VkRenderingAttachmentInfo& sa =
            *pRenderingInfo->pStencilAttachment;
        if (sa.sType != VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO) {
            ICD_ERROR("vkCmdBeginRendering: bad stencil attachment sType");
            return;
        }
        if (depth_image &&
            !format_has_stencil_aspect(depth_image->info.format)) {
            ICD_ERROR("vkCmdBeginRendering: a stencil attachment requires a "
                      "combined D24_UNORM_S8_UINT or D32_SFLOAT_S8_UINT depth "
                      "attachment, or a standalone S8_UINT attachment without "
                      "pDepthAttachment");
            return;
        }
        stencil_view =
            reinterpret_cast<VkImageView_T*>(sa.imageView);
        if (!is_obj(&stencil_view->h, ObjType::ImageView) ||
            !stencil_view->image ||
            !is_obj(&stencil_view->image->h, ObjType::Image)) {
            ICD_ERROR("vkCmdBeginRendering: invalid stencil attachment view");
            return;
        }
        if (stencil_view->device != commandBuffer->device ||
            stencil_view->image->device != commandBuffer->device) {
            ICD_ERROR("vkCmdBeginRendering: stencil attachment view or image "
                      "belongs to a different device");
            return;
        }
        stencil_image = stencil_view->image;
        const bool stencil_only_s8 = depth_image == nullptr;
        if (stencil_only_s8) {
            if (!is_s8_uint_format(stencil_view->format)) {
                ICD_ERROR("vkCmdBeginRendering: depth-less stencil attachment "
                          "format %d must be S8_UINT",
                          static_cast<int>(stencil_view->format));
                return;
            }
        } else if (stencil_view != depth_view ||
                   stencil_image != depth_image) {
            ICD_ERROR("vkCmdBeginRendering: combined depth/stencil requires "
                      "pStencilAttachment to use the same image view as "
                      "pDepthAttachment");
            return;
        }
        if (!stencil_image->bound) {
            ICD_ERROR("vkCmdBeginRendering: stencil attachment image is not "
                      "bound");
            return;
        }
        if (!(stencil_view->usage &
              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
            ICD_ERROR("vkCmdBeginRendering: stencil attachment image was not "
                      "created with DEPTH_STENCIL_ATTACHMENT usage");
            return;
        }
        if (!dynamic_attachment_view_ok(stencil_view, "stencil", 0))
            return;
        if (stencil_image->info.samples != VK_SAMPLE_COUNT_1_BIT &&
            stencil_image->info.samples != VK_SAMPLE_COUNT_4_BIT &&
            stencil_image->info.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: stencil attachment sample count %d "
                      "is outside the 1x/4x/8x subset",
                      static_cast<int>(stencil_image->info.samples));
            return;
        }
        if (stencil_only_s8 &&
            stencil_image->info.samples != VK_SAMPLE_COUNT_1_BIT) {
            ICD_ERROR("vkCmdBeginRendering: S8_UINT stencil-only attachments "
                      "must be 1x");
            return;
        }
        if (!color_images.empty() &&
            (image_view_effective_width(stencil_view) !=
                 image_view_effective_width(color_views[0]) ||
             image_view_effective_height(stencil_view) !=
                 image_view_effective_height(color_views[0]) ||
             stencil_image->info.samples != color_images[0]->info.samples)) {
            ICD_ERROR("vkCmdBeginRendering: stencil attachment extent/samples "
                      "must match colour attachment 0");
            return;
        }
        if (sa.imageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
            !is_stencil_aspect_layout(sa.imageLayout, separate_ds)) {
            ICD_ERROR("vkCmdBeginRendering: stencil layout %d is not a valid "
                      "stencil attachment layout%s",
                      static_cast<int>(sa.imageLayout),
                      separate_ds ? "" : " (enable separateDepthStencilLayouts "
                                         "for stencil-only layouts)");
            return;
        }
        stencil_layout = sa.imageLayout;
        if (!attachment_load_op_supported(commandBuffer->device,
                                          sa.loadOp)) {
            ICD_ERROR("vkCmdBeginRendering: unsupported stencil loadOp %d%s",
                      static_cast<int>(sa.loadOp),
                      sa.loadOp == VK_ATTACHMENT_LOAD_OP_NONE_EXT
                          ? " (VK_ATTACHMENT_LOAD_OP_NONE_EXT requires "
                            "VK_EXT_load_store_op_none)"
                          : "");
            return;
        }
        if (!attachment_store_op_supported(commandBuffer->device,
                                           sa.storeOp)) {
            ICD_ERROR("vkCmdBeginRendering: unsupported stencil storeOp %d%s",
                      static_cast<int>(sa.storeOp),
                      sa.storeOp == VK_ATTACHMENT_STORE_OP_NONE_EXT
                          ? " (VK_ATTACHMENT_STORE_OP_NONE requires Vulkan "
                            "1.3 or VK_EXT_load_store_op_none)"
                          : "");
            return;
        }
        if (!resolve_mode_code(sa.resolveMode, true,
                               &stencil_resolve_mode)) {
            ICD_ERROR("vkCmdBeginRendering: unsupported dynamic stencil "
                      "resolve mode 0x%x (SAMPLE_ZERO/MIN/MAX supported; "
                      "AVERAGE is rejected loudly)",
                      static_cast<unsigned>(sa.resolveMode));
            return;
        }
        if (stencil_resolve_mode == 0) {
            if (sa.resolveImageView != VK_NULL_HANDLE) {
                ICD_ERROR("vkCmdBeginRendering: stencil resolveImageView must "
                          "be null when resolveMode is NONE");
                return;
            }
        } else if (!depth_image) {
            ICD_ERROR("vkCmdBeginRendering: S8_UINT stencil-only attachments "
                      "do not support dynamic stencil resolve");
            return;
        } else {
            if (sa.resolveImageView == VK_NULL_HANDLE) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve "
                          "requires a resolveImageView");
                return;
            }
            VkImageView_T* srv =
                reinterpret_cast<VkImageView_T*>(sa.resolveImageView);
            if (!is_obj(&srv->h, ObjType::ImageView) || !srv->image ||
                !is_obj(&srv->image->h, ObjType::Image)) {
                ICD_ERROR("vkCmdBeginRendering: invalid dynamic stencil "
                          "resolve image view");
                return;
            }
            if (srv->device != commandBuffer->device ||
                srv->image->device != commandBuffer->device) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve view "
                          "or image belongs to a different device");
                return;
            }
            VkImage_T* rimg = srv->image;
            if (!rimg->bound) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve image "
                          "is not bound");
                return;
            }
            if (!(srv->usage &
                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve image "
                          "was not created with DEPTH_STENCIL_ATTACHMENT "
                          "usage");
                return;
            }
            if (!dynamic_attachment_view_ok(srv, "stencil resolve", 0))
                return;
            if (rimg->info.samples != VK_SAMPLE_COUNT_1_BIT) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve "
                          "attachment must be 1x");
                return;
            }
            if (srv->format != depth_view->format) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve view "
                          "format %d must match the depth attachment view "
                          "format %d",
                          static_cast<int>(srv->format),
                          static_cast<int>(depth_view->format));
                return;
            }
            if (image_view_effective_width(srv) !=
                    image_view_effective_width(depth_view) ||
                image_view_effective_height(srv) !=
                    image_view_effective_height(depth_view)) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve extent "
                          "does not match the depth attachment");
                return;
            }
            if (sa.resolveImageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                sa.resolveImageLayout ==
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                !is_stencil_aspect_layout(sa.resolveImageLayout, separate_ds)) {
                ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve layout "
                          "%d is outside the supported stencil layouts",
                          static_cast<int>(sa.resolveImageLayout));
                return;
            }
            if (depth_resolve_mode != 0 &&
                (srv != depth_resolve_view ||
                 (!separate_ds &&
                  sa.resolveImageLayout != depth_resolve_layout))) {
                ICD_ERROR("vkCmdBeginRendering: simultaneous depth and stencil "
                          "resolve must share one resolveImageView and layout");
                return;
            }
            if (rimg == depth_image) {
                ICD_ERROR("vkCmdBeginRendering: stencil resolve image aliases "
                          "the depth/stencil attachment");
                return;
            }
            if (depth_resolve_view && rimg == depth_resolve_view->image &&
                srv != depth_resolve_view) {
                ICD_ERROR("vkCmdBeginRendering: stencil resolve image aliases "
                          "a distinct depth resolve view of the same image");
                return;
            }
            stencil_resolve_view = srv;
            stencil_resolve_layout = sa.resolveImageLayout;
        }
        if (stencil_resolve_mode != 0 &&
            depth_image->info.samples != VK_SAMPLE_COUNT_4_BIT &&
            depth_image->info.samples != VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCmdBeginRendering: dynamic stencil resolve requires a "
                      "4x or 8x depth/stencil attachment");
            return;
        }
        stencil_load_op = sa.loadOp;
        stencil_store_op = sa.storeOp;
        stencil_clear = sa.clearValue;
    }
    VkImageView_T* render_anchor_view =
        !color_views.empty()
            ? color_views[0]
            : (depth_view ? depth_view : stencil_view);
    if (!render_anchor_view || !render_anchor_view->image) {
        ICD_ERROR("vkCmdBeginRendering: zero colour attachments require a "
                  "depth or stencil attachment");
        return;
    }
    VkRect2D effective_render_area = pRenderingInfo->renderArea;
    if (!resolve_device_group_render_pass_begin(
            "vkCmdBeginRendering", commandBuffer, group_begin,
            image_view_effective_width(render_anchor_view),
            image_view_effective_height(render_anchor_view),
            pRenderingInfo->renderArea, &effective_render_area))
        return;
    const bool use_device_render_area =
        group_begin && group_begin->deviceRenderAreaCount != 0;
    if (!use_device_render_area &&
        !validate_render_area("vkCmdBeginRendering",
                              pRenderingInfo->renderArea,
                              image_view_effective_width(render_anchor_view),
                              image_view_effective_height(render_anchor_view)))
        return;
    // P2 format/attachment-alias rules: every distinct attachment role and
    // resolve destination must reference a distinct image.  The combined
    // depth/stencil pair is the sole intentional duplicate (same view/image)
    // and is added once here.
    {
        struct AliasSlot {
            const VkImage_T* image;
            const char* role;
            uint32_t index;
        };
        std::vector<AliasSlot> slots;
        for (uint32_t i = 0; i < color_images.size(); ++i)
            slots.push_back({color_images[i], "colour", i});
        for (uint32_t i = 0; i < color_resolve_views.size(); ++i)
            if (color_resolve_views[i])
                slots.push_back({color_resolve_views[i]->image,
                                 "colour resolve", i});
        if (depth_image)
            slots.push_back({depth_image, "depth/stencil", 0});
        else if (stencil_image)
            slots.push_back({stencil_image, "stencil", 0});
        if (depth_resolve_view)
            slots.push_back({depth_resolve_view->image, "depth resolve", 0});
        if (stencil_resolve_view &&
            stencil_resolve_view->image !=
                (depth_resolve_view ? depth_resolve_view->image : nullptr))
            slots.push_back({stencil_resolve_view->image, "stencil resolve",
                             0});
        for (size_t a = 0; a < slots.size(); ++a) {
            for (size_t b = a + 1; b < slots.size(); ++b) {
                if (slots[a].image == slots[b].image) {
                    ICD_ERROR("vkCmdBeginRendering: attachment storage alias "
                              "is not supported (%s %u and %s %u share an "
                              "image)", slots[a].role, slots[a].index,
                              slots[b].role, slots[b].index);
                    return;
                }
            }
        }
    }
    Cmd c;
    c.kind = Cmd::Kind::BeginRendering;
    c.dynamic_rendering = true;
    c.has_render_area = true;
    c.render_area = effective_render_area;
    c.color_views = color_views;
    c.color_layouts = color_layouts;
    c.color_resolve_views = color_resolve_views;
    c.color_resolve_layouts = color_resolve_layouts;
    c.color_formats = color_formats;
    c.color_load_ops = color_load_ops;
    c.color_store_ops = color_store_ops;
    c.clear_values = color_clears;
    c.clear_value = color_clears.empty() ? VkClearValue{} : color_clears[0];
    c.depth_view = depth_view;
    c.has_depth = depth_image != nullptr;
    c.depth_layout = depth_layout;
    c.stencil_view = stencil_view;
    c.has_stencil = stencil_image != nullptr;
    c.stencil_layout = stencil_layout;
    c.depth_format = depth_image ? depth_image->info.format
                    : (stencil_image ? stencil_image->info.format
                                     : VK_FORMAT_UNDEFINED);
    c.depth_load_op = depth_load_op;
    c.depth_store_op = depth_store_op;
    c.depth_clear = depth_clear;
    c.stencil_load_op = stencil_load_op;
    c.stencil_store_op = stencil_store_op;
    c.stencil_clear = stencil_clear;
    c.depth_resolve_view = depth_resolve_view;
    c.depth_resolve_layout = depth_resolve_layout;
    c.depth_resolve_mode = depth_resolve_mode;
    c.stencil_resolve_view = stencil_resolve_view;
    c.stencil_resolve_layout = stencil_resolve_layout;
    c.stencil_resolve_mode = stencil_resolve_mode;
    c.view_mask = dynamic_view_mask;
    c.layer_count = dynamic_view_mask ? 1u : pRenderingInfo->layerCount;
    if (!validate_protected_record(commandBuffer, c, "vkCmdBeginRendering"))
        return;
    commandBuffer->active_dynamic_rendering = true;
    commandBuffer->active_view_mask = dynamic_view_mask;
    commandBuffer->active_layer_count = c.layer_count;
    commandBuffer->active_rendering_flags = pRenderingInfo->flags;
    commandBuffer->active_render_area_valid = true;
    commandBuffer->active_render_area = effective_render_area;
    commandBuffer->active_render_pass_device_mask =
        group_begin ? group_begin->deviceMask
                    : commandBuffer->active_device_mask;
    commandBuffer->active_secondary_contents = secondary_contents;
    commandBuffer->active_inline_allowed = inline_contents;
    commandBuffer->active_color_views = color_views;
    commandBuffer->active_color_formats = color_formats;
    commandBuffer->active_color_layouts = color_layouts;
    commandBuffer->active_color_resolve_views = color_resolve_views;
    commandBuffer->active_color_resolve_layouts = color_resolve_layouts;
    commandBuffer->active_depth_view = depth_view;
    commandBuffer->active_has_depth = c.has_depth;
    commandBuffer->active_depth_layout = depth_layout;
    commandBuffer->active_stencil_view = stencil_view;
    commandBuffer->active_has_stencil = c.has_stencil;
    commandBuffer->active_stencil_layout = stencil_layout;
    commandBuffer->active_depth_format = c.depth_format;
    commandBuffer->active_clear = c.clear_value;
    commandBuffer->active_depth_clear = c.depth_clear;
    commandBuffer->active_depth_resolve_view = depth_resolve_view;
    commandBuffer->active_depth_resolve_layout = depth_resolve_layout;
    commandBuffer->active_depth_resolve_mode = depth_resolve_mode;
    commandBuffer->active_stencil_resolve_view = stencil_resolve_view;
    commandBuffer->active_stencil_resolve_layout = stencil_resolve_layout;
    commandBuffer->active_stencil_resolve_mode = stencil_resolve_mode;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdEndRendering(VkCommandBuffer commandBuffer) {
    if (!check_recording(commandBuffer, "vkCmdEndRendering")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdEndRendering")) return;
    if (!commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdEndRendering: no dynamic rendering is active");
        return;
    }
    // A query begun outside (scope 0) may contain the complete dynamic
    // rendering instance; one begun inside must end before vkCmdEndRendering.
    for (const ActiveQueryRecord& aq : commandBuffer->active_queries) {
        if (aq.pool && aq.scope != 0) {
            ICD_ERROR("vkCmdEndRendering: %s query %u was begun inside "
                      "dynamic rendering; end it before ending dynamic "
                      "rendering", query_type_label(aq.pool->type), aq.index);
            return;
        }
    }
    if (commandBuffer->active_conditional) {
        ICD_ERROR("vkCmdEndRendering: conditional rendering is still active; "
                  "end it before ending dynamic rendering");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::EndRendering;
    c.dynamic_rendering = true;
    c.view_mask = commandBuffer->active_view_mask;
    c.layer_count = commandBuffer->active_layer_count;
    c.render_area = commandBuffer->active_render_area;
    c.color_views = commandBuffer->active_color_views;
    c.color_formats = commandBuffer->active_color_formats;
    c.color_layouts = commandBuffer->active_color_layouts;
    c.color_resolve_views = commandBuffer->active_color_resolve_views;
    c.color_resolve_layouts = commandBuffer->active_color_resolve_layouts;
    c.depth_view = commandBuffer->active_depth_view;
    c.has_depth = commandBuffer->active_has_depth;
    c.depth_layout = commandBuffer->active_depth_layout;
    c.stencil_view = commandBuffer->active_stencil_view;
    c.has_stencil = commandBuffer->active_has_stencil;
    c.stencil_layout = commandBuffer->active_stencil_layout;
    c.depth_format = commandBuffer->active_depth_format;
    c.depth_resolve_view = commandBuffer->active_depth_resolve_view;
    c.depth_resolve_layout = commandBuffer->active_depth_resolve_layout;
    c.depth_resolve_mode = commandBuffer->active_depth_resolve_mode;
    c.stencil_resolve_view = commandBuffer->active_stencil_resolve_view;
    c.stencil_resolve_layout = commandBuffer->active_stencil_resolve_layout;
    c.stencil_resolve_mode = commandBuffer->active_stencil_resolve_mode;
    if (!validate_protected_record(commandBuffer, c, "vkCmdEndRendering"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
    commandBuffer->active_dynamic_rendering = false;
    commandBuffer->active_secondary_contents = false;
    commandBuffer->active_inline_allowed = true;
    commandBuffer->active_rendering_flags = 0;
    commandBuffer->active_view_mask = 0;
    commandBuffer->active_layer_count = 1;
    commandBuffer->active_render_area_valid = false;
    commandBuffer->active_render_area = VkRect2D{};
    commandBuffer->active_render_pass_device_mask =
        commandBuffer->active_device_mask;
    commandBuffer->active_color_views.clear();
    commandBuffer->active_color_formats.clear();
    commandBuffer->active_color_layouts.clear();
    commandBuffer->active_color_resolve_views.clear();
    commandBuffer->active_color_resolve_layouts.clear();
    commandBuffer->active_depth_view = nullptr;
    commandBuffer->active_has_depth = false;
    commandBuffer->active_depth_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    commandBuffer->active_stencil_view = nullptr;
    commandBuffer->active_has_stencil = false;
    commandBuffer->active_stencil_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    commandBuffer->active_depth_resolve_view = nullptr;
    commandBuffer->active_depth_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    commandBuffer->active_depth_resolve_mode = 0;
    commandBuffer->active_stencil_resolve_view = nullptr;
    commandBuffer->active_stencil_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    commandBuffer->active_stencil_resolve_mode = 0;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindVertexBuffers(
    VkCommandBuffer commandBuffer, uint32_t firstBinding,
    uint32_t bindingCount, const VkBuffer* pBuffers,
    const VkDeviceSize* pOffsets) {
    if (!check_recording(commandBuffer, "vkCmdBindVertexBuffers")) return;
    if (bindingCount > 0 && (!pBuffers || !pOffsets)) {
        ICD_ERROR("vkCmdBindVertexBuffers: null buffer or offset array");
        return;
    }
    if (bindingCount > 0 &&
        (firstBinding >= kMaxVertexInputBindings ||
         bindingCount > kMaxVertexInputBindings - firstBinding)) {
        ICD_ERROR("vkCmdBindVertexBuffers: bindings %u..%u exceed the %u "
                  "maxVertexInputBindings slots", firstBinding,
                  firstBinding + bindingCount, kMaxVertexInputBindings);
        return;
    }
    for (uint32_t i = 0; i < bindingCount; ++i) {
        VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(pBuffers[i]);
        if (!is_obj(&b->h, ObjType::Buffer) || !b->bound) {
            ICD_ERROR("vkCmdBindVertexBuffers: binding %u is not a bound "
                      "buffer",
                      firstBinding + i);
            return;
        }
        if (b->device != commandBuffer->device) {
            ICD_ERROR("vkCmdBindVertexBuffers: binding %u belongs to a "
                      "different device",
                      firstBinding + i);
            return;
        }
        if (pOffsets[i] >= b->size) {
            ICD_ERROR("vkCmdBindVertexBuffers: binding %u offset %llu is "
                      "outside the %llu-byte buffer", firstBinding + i,
                      static_cast<unsigned long long>(pOffsets[i]),
                      static_cast<unsigned long long>(b->size));
            return;
        }
        commandBuffer->vertex_buffers[firstBinding + i] = {b, pOffsets[i]};
        commandBuffer->vertex_buffer_sizes.erase(firstBinding + i);
    }
}

static void bind_index_buffer_common(VkCommandBuffer commandBuffer,
                                     VkBuffer buffer, VkDeviceSize offset,
                                     VkDeviceSize size, bool explicit_size,
                                     bool requires_maintenance5,
                                     VkIndexType indexType, const char* api) {
    if (!check_recording(commandBuffer, api)) return;
    if (requires_maintenance5 &&
        !maintenance5_extension_enabled(commandBuffer->device)) {
        ICD_ERROR("%s: requires the VK_KHR_maintenance5 extension to be "
                  "enabled", api);
        return;
    }
    uint32_t element = 0;
    if (!index_element_bytes(indexType, &element)) {
        ICD_ERROR("%s: index type %d is not supported "
                  "(UINT8/UINT16/UINT32 only)",
                  api, static_cast<int>(indexType));
        return;
    }
    if (indexType == VK_INDEX_TYPE_UINT8_EXT &&
        !commandBuffer->device->index_type_uint8) {
        ICD_ERROR("%s: VK_INDEX_TYPE_UINT8_EXT requires the "
                  "indexTypeUint8 feature and VK_EXT_index_type_uint8/"
                  "VK_KHR_index_type_uint8 extension to be enabled",
                  api);
        return;
    }
    if (!buffer) {
        // VK_KHR_maintenance6: VK_NULL_HANDLE is accepted only with the
        // maintenance6 feature and offset == 0 (VUID-09493/09494).
        if (!maintenance6_feature_enabled(commandBuffer->device)) {
            ICD_ERROR("%s: VK_NULL_HANDLE requires the "
                      "VK_KHR_maintenance6 extension and maintenance6 "
                      "feature to be enabled",
                      api);
            return;
        }
        if (offset != 0) {
            ICD_ERROR("%s: offset must be zero when buffer "
                      "is VK_NULL_HANDLE",
                      api);
            return;
        }
        commandBuffer->index_buffer = nullptr;
        commandBuffer->null_index_buffer = true;
        commandBuffer->index_offset = 0;
        commandBuffer->index_size = 0;
        commandBuffer->index_type = indexType;
        return;
    }
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    if (!is_obj(&b->h, ObjType::Buffer) || !b->bound) {
        ICD_ERROR("%s: buffer is not bound", api);
        return;
    }
    if (b->device != commandBuffer->device) {
        ICD_ERROR("%s: buffer belongs to a different device", api);
        return;
    }
    if ((b->usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) == 0) {
        ICD_ERROR("%s: buffer was not created with "
                  "VK_BUFFER_USAGE_INDEX_BUFFER_BIT "
                  "(VUID-vkCmdBindIndexBuffer2KHR-buffer-08784)", api);
        return;
    }
    if (offset >= b->size) {
        ICD_ERROR("%s: offset %llu must be less than the %llu-byte buffer "
                  "(VUID-%s-offset-08782)",
                  api, static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(b->size), api);
        return;
    }
    if ((offset % element) != 0 ||
        ((b->device_address + offset) % element) != 0) {
        ICD_ERROR("%s: offset %llu with backing memory base is not aligned to "
                  "the %u-byte index size (VUID-%s-offset-08783)",
                  api, static_cast<unsigned long long>(offset), element, api);
        return;
    }
    VkDeviceSize bound_size = 0;
    if (explicit_size) {
        if (size == VK_WHOLE_SIZE) {
            bound_size = b->size - offset;
        } else {
            if ((size % element) != 0) {
                ICD_ERROR("%s: size %llu is not a multiple of the %u-byte "
                          "index size (VUID-vkCmdBindIndexBuffer2KHR-size-"
                          "08767)",
                          api, static_cast<unsigned long long>(size),
                          element);
                return;
            }
            if (size > b->size - offset) {
                ICD_ERROR("%s: offset %llu + size %llu exceeds the "
                          "%llu-byte buffer (VUID-vkCmdBindIndexBuffer2KHR-"
                          "size-08768)",
                          api, static_cast<unsigned long long>(offset),
                          static_cast<unsigned long long>(size),
                          static_cast<unsigned long long>(b->size));
                return;
            }
            bound_size = size;
        }
    } else {
        bound_size = b->size - offset;
    }
    commandBuffer->index_buffer = b;
    commandBuffer->null_index_buffer = false;
    commandBuffer->index_offset = offset;
    commandBuffer->index_size = bound_size;
    commandBuffer->index_type = indexType;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindIndexBuffer(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkIndexType indexType) {
    aurora::trace::Span trace_span(
        "vkCmdBindIndexBuffer",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset))
            .num("indexType", static_cast<int>(indexType)));
    bind_index_buffer_common(commandBuffer, buffer, offset, 0, false, false,
                             indexType, "vkCmdBindIndexBuffer");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindIndexBuffer2KHR(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkDeviceSize size, VkIndexType indexType) {
    aurora::trace::Span trace_span(
        "vkCmdBindIndexBuffer2KHR",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset))
            .num("size", static_cast<int64_t>(size))
            .num("indexType", static_cast<int>(indexType)));
    bind_index_buffer_common(commandBuffer, buffer, offset, size, true, true,
                             indexType, "vkCmdBindIndexBuffer2KHR");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDraw(
    VkCommandBuffer commandBuffer, uint32_t vertexCount,
    uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) {
    aurora::trace::Span trace_span(
        "vkCmdDraw",
        aurora::trace::Args()
            .num("vertexCount", vertexCount)
            .num("instanceCount", instanceCount)
            .num("firstVertex", firstVertex)
            .u64("pipeline",
                 reinterpret_cast<uintptr_t>(commandBuffer
                                                 ? commandBuffer->graphics_pipeline
                                                 : nullptr)));
    if (!check_recording(commandBuffer, "vkCmdDraw")) return;
    if (reject_inline_in_secondary_contents(commandBuffer, "vkCmdDraw"))
        return;
    if (!recording_render_pass(commandBuffer) &&
        !commandBuffer->active_dynamic_rendering &&
        !commandBuffer->inherited_dynamic_rendering) {
        ICD_ERROR("vkCmdDraw: no render pass or dynamic rendering is active");
        return;
    }
    if (!commandBuffer->graphics_pipeline ||
        commandBuffer->graphics_pipeline->kind != PipelineKind::Graphics) {
        ICD_ERROR("vkCmdDraw: no graphics pipeline is bound");
        return;
    }
    if (!check_pipeline_matches_target(commandBuffer,
                                       commandBuffer->graphics_pipeline, "vkCmdDraw"))
        return;
    if (!check_dynamic_pipeline_state(commandBuffer, commandBuffer->graphics_pipeline,
                                      "vkCmdDraw"))
        return;
    if (instanceCount > kMaxInstanceCount) {
        ICD_ERROR("vkCmdDraw: instanceCount=%u exceeds the backend limit of "
                  "%u instances per draw",
                  instanceCount, kMaxInstanceCount);
        return;
    }
    if (instanceCount != 0 &&
        firstInstance > 0xFFFFFFFFu - (instanceCount - 1u)) {
        ICD_ERROR("vkCmdDraw: firstInstance=%u + instanceCount=%u overflows "
                  "the 32-bit instance index range",
                  firstInstance, instanceCount);
        return;
    }
    if (recording_view_mask(commandBuffer) != 0 && instanceCount != 0 &&
        firstInstance + (instanceCount - 1u) > kMaxMultiviewInstanceIndex) {
        ICD_ERROR("vkCmdDraw: maximum instance index %llu exceeds "
                  "maxMultiviewInstanceIndex %u in a multiview render pass",
                  static_cast<unsigned long long>(firstInstance) +
                      (instanceCount - 1u),
                  kMaxMultiviewInstanceIndex);
        return;
    }
    if (vertexCount == 0 || instanceCount == 0) return;
    Cmd c;
    c.kind = Cmd::Kind::Draw;
    c.pipeline = commandBuffer->graphics_pipeline;
    if (!apply_dynamic_state(commandBuffer, commandBuffer->graphics_pipeline,
                             &c.graphics, "vkCmdDraw"))
        return;
    c.has_graphics_snapshot = true;
    capture_draw_target(commandBuffer, &c);
    if (!prepare_command_descriptor_sets(
            commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, c.pipeline,
            &c.sets, "vkCmdDraw"))
        return;
    std::memcpy(c.push, commandBuffer->push, sizeof c.push);
    c.vertex_buffers = commandBuffer->vertex_buffers;
    c.vertex_buffer_sizes = commandBuffer->vertex_buffer_sizes;
    c.vertex_count = vertexCount;
    c.first_vertex = firstVertex;
    c.instance_count = instanceCount;
    c.first_instance = firstInstance;
    if (!validate_vertex_fetch_rules(commandBuffer, c, "vkCmdDraw")) return;
    trace_span.arg(aurora::trace::Args().str(
        "kernel", commandBuffer->graphics_pipeline->kernel.name.c_str()));
    if (!validate_protected_record(commandBuffer, c, "vkCmdDraw")) return;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexed(
    VkCommandBuffer commandBuffer, uint32_t indexCount, uint32_t instanceCount,
    uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    aurora::trace::Span trace_span(
        "vkCmdDrawIndexed",
        aurora::trace::Args()
            .num("indexCount", indexCount)
            .num("instanceCount", instanceCount)
            .num("firstIndex", firstIndex)
            .num("vertexOffset", vertexOffset)
            .num("firstInstance", firstInstance));
    if (!check_recording(commandBuffer, "vkCmdDrawIndexed")) return;
    if (reject_inline_in_secondary_contents(commandBuffer, "vkCmdDrawIndexed"))
        return;
    if (!recording_render_pass(commandBuffer) &&
        !commandBuffer->active_dynamic_rendering &&
        !commandBuffer->inherited_dynamic_rendering) {
        ICD_ERROR("vkCmdDrawIndexed: no render pass or dynamic rendering is "
                  "active");
        return;
    }
    if (!commandBuffer->graphics_pipeline ||
        commandBuffer->graphics_pipeline->kind != PipelineKind::Graphics) {
        ICD_ERROR("vkCmdDrawIndexed: no graphics pipeline is bound");
        return;
    }
    if (!check_pipeline_matches_target(
            commandBuffer, commandBuffer->graphics_pipeline, "vkCmdDrawIndexed"))
        return;
    if (!check_dynamic_pipeline_state(commandBuffer, commandBuffer->graphics_pipeline,
                                      "vkCmdDrawIndexed"))
        return;
    if (instanceCount > kMaxInstanceCount) {
        ICD_ERROR("vkCmdDrawIndexed: instanceCount=%u exceeds the backend "
                  "limit of %u instances per draw",
                  instanceCount, kMaxInstanceCount);
        return;
    }
    if (instanceCount != 0 &&
        firstInstance > 0xFFFFFFFFu - (instanceCount - 1u)) {
        ICD_ERROR("vkCmdDrawIndexed: firstInstance=%u + instanceCount=%u "
                  "overflows the 32-bit instance index range",
                  firstInstance, instanceCount);
        return;
    }
    if (recording_view_mask(commandBuffer) != 0 && instanceCount != 0 &&
        firstInstance + (instanceCount - 1u) > kMaxMultiviewInstanceIndex) {
        ICD_ERROR("vkCmdDrawIndexed: maximum instance index %llu exceeds "
                  "maxMultiviewInstanceIndex %u in a multiview render pass",
                  static_cast<unsigned long long>(firstInstance) +
                      (instanceCount - 1u),
                  kMaxMultiviewInstanceIndex);
        return;
    }
    if (indexCount == 0 || instanceCount == 0) return;
    VkBuffer_T* ib = commandBuffer->index_buffer;
    const bool null_index =
        ib == nullptr && commandBuffer->null_index_buffer;
    uint32_t element = 0;
    if (null_index) {
        if (!maintenance6_feature_enabled(commandBuffer->device)) {
            ICD_ERROR("vkCmdDrawIndexed: VK_NULL_HANDLE index buffer requires "
                      "the VK_KHR_maintenance6 extension and maintenance6 "
                      "feature");
            return;
        }
    } else if (!ib || !is_obj(&ib->h, ObjType::Buffer) || !ib->bound) {
        ICD_ERROR("vkCmdDrawIndexed: no index buffer is bound with "
                  "vkCmdBindIndexBuffer");
        return;
    }
    if (commandBuffer->index_type == VK_INDEX_TYPE_UINT8_EXT &&
        !commandBuffer->device->index_type_uint8) {
        ICD_ERROR("vkCmdDrawIndexed: VK_INDEX_TYPE_UINT8_EXT requires the "
                  "indexTypeUint8 feature and VK_EXT_index_type_uint8/"
                  "VK_KHR_index_type_uint8 extension to be enabled");
        return;
    }
    if (!index_element_bytes(commandBuffer->index_type, &element)) {
        ICD_ERROR("vkCmdDrawIndexed: index type %d is not supported "
                  "(UINT8/UINT16/UINT32 only)",
                  static_cast<int>(commandBuffer->index_type));
        return;
    }
    if ((commandBuffer->index_offset % element) != 0) {
        ICD_ERROR("vkCmdDrawIndexed: index buffer offset is not aligned");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::Draw;
    c.pipeline = commandBuffer->graphics_pipeline;
    if (!apply_dynamic_state(commandBuffer, commandBuffer->graphics_pipeline,
                             &c.graphics, "vkCmdDrawIndexed"))
        return;
    c.has_graphics_snapshot = true;
    capture_draw_target(commandBuffer, &c);
    if (!prepare_command_descriptor_sets(
            commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, c.pipeline,
            &c.sets, "vkCmdDrawIndexed"))
        return;
    std::memcpy(c.push, commandBuffer->push, sizeof c.push);
    c.vertex_buffers = commandBuffer->vertex_buffers;
    c.vertex_buffer_sizes = commandBuffer->vertex_buffer_sizes;
    c.indexed = true;
    c.index_buffer = null_index ? nullptr : ib;
    c.null_index_buffer = null_index;
    c.index_offset = commandBuffer->index_offset;
    c.index_size = commandBuffer->index_size;
    c.index_type = commandBuffer->index_type;
    c.index_count = indexCount;
    c.first_index = firstIndex;
    c.vertex_offset = vertexOffset;
    c.instance_count = instanceCount;
    c.first_instance = firstInstance;
    if (!validate_vertex_fetch_rules(commandBuffer, c, "vkCmdDrawIndexed"))
        return;
    trace_span.arg(aurora::trace::Args().str(
        "kernel", commandBuffer->graphics_pipeline->kernel.name.c_str()));
    if (!validate_protected_record(commandBuffer, c, "vkCmdDrawIndexed"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
}

namespace aurora_icd {
// Shared record path for vkCmdDrawIndirect/vkCmdDrawIndexedIndirect and their
// bounded *Count forms.
void record_indirect_draw(VkCommandBuffer_T* cb, VkBuffer buffer,
                          VkDeviceSize offset, uint32_t draw_count,
                          uint32_t stride, bool indexed,
                          VkBuffer count_buffer, VkDeviceSize count_offset,
                          bool count_from_buffer, const char* what) {
    if (!check_recording(cb, what)) return;
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    if (!count_from_buffer && draw_count > kMaxDrawIndirectCount) {
        ICD_ERROR("%s: drawCount %u exceeds maxDrawIndirectCount %u", what,
                  draw_count, kMaxDrawIndirectCount);
        return;
    }
    if (!count_from_buffer && draw_count > 1 &&
        !cb->device->multi_draw_indirect) {
        ICD_ERROR("%s: drawCount %u requires the multiDrawIndirect feature "
                  "(drawCount must be 0 or 1 when it is not enabled)",
                  what, draw_count);
        return;
    }
    if (count_from_buffer) {
        VkBuffer_T* count_buf = reinterpret_cast<VkBuffer_T*>(count_buffer);
        if (!validate_indirect_count_buffer(count_buf, count_offset, draw_count,
                                            what))
            return;
    }
    const uint64_t struct_bytes = indexed
                                      ? sizeof(VkDrawIndexedIndirectCommand)
                                      : sizeof(VkDrawIndirectCommand);
    if (!validate_indirect_struct_range(b, offset, draw_count, stride,
                                        struct_bytes, what))
        return;
    Cmd c;
    if (!prepare_indirect_draw(cb, what, &c)) return;
    c.indirect = true;
    c.indirect_count = count_from_buffer;
    c.indirect_buffer = b;
    c.indirect_offset = offset;
    c.indirect_stride = stride;
    c.indirect_draw_count = draw_count;
    if (count_from_buffer) {
        c.indirect_count_buffer = reinterpret_cast<VkBuffer_T*>(count_buffer);
        c.indirect_count_offset = count_offset;
    }
    if (indexed) {
        VkBuffer_T* ib = cb->index_buffer;
        const bool null_index = ib == nullptr && cb->null_index_buffer;
        uint32_t element = 0;
        if (null_index) {
            if (!maintenance6_feature_enabled(cb->device)) {
                ICD_ERROR("%s: VK_NULL_HANDLE index buffer requires the "
                          "VK_KHR_maintenance6 extension and maintenance6 "
                          "feature", what);
                return;
            }
        } else if (!ib || !is_obj(&ib->h, ObjType::Buffer) || !ib->bound) {
            ICD_ERROR("%s: no index buffer is bound with vkCmdBindIndexBuffer",
                      what);
            return;
        }
        if (cb->index_type == VK_INDEX_TYPE_UINT8_EXT &&
            !cb->device->index_type_uint8) {
            ICD_ERROR("%s: VK_INDEX_TYPE_UINT8_EXT requires the "
                      "indexTypeUint8 feature and VK_EXT_index_type_uint8/"
                      "VK_KHR_index_type_uint8 extension to be enabled",
                      what);
            return;
        }
        if (!index_element_bytes(cb->index_type, &element)) {
            ICD_ERROR("%s: index type %d is not supported "
                      "(UINT8/UINT16/UINT32 only)",
                      what, static_cast<int>(cb->index_type));
            return;
        }
        if ((cb->index_offset % element) != 0) {
            ICD_ERROR("%s: index buffer offset is not aligned", what);
            return;
        }
        c.indexed = true;
        c.index_buffer = null_index ? nullptr : ib;
        c.null_index_buffer = null_index;
        c.index_offset = cb->index_offset;
        c.index_size = cb->index_size;
        c.index_type = cb->index_type;
    }
    if (!validate_protected_record(cb, c, what)) return;
    cb->cmds.push_back(std::move(c));
}
}  // namespace aurora_icd

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    uint32_t drawCount, uint32_t stride) {
    aurora::trace::Span trace_span(
        "vkCmdDrawIndirect",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset))
            .num("drawCount", drawCount)
            .num("stride", stride));
    record_indirect_draw(commandBuffer, buffer, offset, drawCount, stride,
                         false, VK_NULL_HANDLE, 0, false, "vkCmdDrawIndirect");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    uint32_t drawCount, uint32_t stride) {
    aurora::trace::Span trace_span(
        "vkCmdDrawIndexedIndirect",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset))
            .num("drawCount", drawCount)
            .num("stride", stride));
    record_indirect_draw(commandBuffer, buffer, offset, drawCount, stride, true,
                         VK_NULL_HANDLE, 0, false,
                         "vkCmdDrawIndexedIndirect");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirectCount(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
    uint32_t stride) {
    aurora::trace::Span trace_span(
        "vkCmdDrawIndirectCount",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset))
            .num("countBufferOffset", static_cast<int64_t>(countBufferOffset))
            .num("maxDrawCount", maxDrawCount)
            .num("stride", stride));
    record_indirect_draw(commandBuffer, buffer, offset, maxDrawCount, stride,
                         false, countBuffer, countBufferOffset, true,
                         "vkCmdDrawIndirectCount");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirectCount(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
    uint32_t stride) {
    aurora::trace::Span trace_span(
        "vkCmdDrawIndexedIndirectCount",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset))
            .num("countBufferOffset", static_cast<int64_t>(countBufferOffset))
            .num("maxDrawCount", maxDrawCount)
            .num("stride", stride));
    record_indirect_draw(commandBuffer, buffer, offset, maxDrawCount, stride,
                         true, countBuffer, countBufferOffset, true,
                         "vkCmdDrawIndexedIndirectCount");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirectCountKHR(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
    uint32_t stride) {
    vkCmdDrawIndirectCount(commandBuffer, buffer, offset, countBuffer,
                           countBufferOffset, maxDrawCount, stride);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirectCountKHR(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
    VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
    uint32_t stride) {
    vkCmdDrawIndexedIndirectCount(commandBuffer, buffer, offset, countBuffer,
                                  countBufferOffset, maxDrawCount, stride);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetViewport(
    VkCommandBuffer commandBuffer, uint32_t firstViewport,
    uint32_t viewportCount, const VkViewport* pViewports) {
    if (!check_recording(commandBuffer, "vkCmdSetViewport")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!pViewports || viewportCount == 0 || viewportCount > 16 ||
        firstViewport >= 16 || firstViewport + viewportCount > 16) {
        ICD_ERROR("vkCmdSetViewport: viewports %u..%u are outside the "
                  "1..16 maxViewports range (first=%u count=%u)",
                  firstViewport, firstViewport + viewportCount,
                  firstViewport, viewportCount);
        return;
    }
    if ((!cb->device || !cb->device->multi_viewport) &&
        (firstViewport != 0 || viewportCount != 1)) {
        ICD_ERROR("vkCmdSetViewport: firstViewport %u/count %u require the "
                  "multiViewport feature", firstViewport, viewportCount);
        return;
    }
    for (uint32_t i = 0; i < viewportCount; ++i) {
        if (!validate_viewport_values(cb->device, pViewports[i],
                                      "vkCmdSetViewport",
                                      firstViewport + i))
            return;
    }
    const uint32_t need = firstViewport + viewportCount;
    if (cb->dyn_viewports.size() < need)
        cb->dyn_viewports.resize(need, VkViewport{0, 0, 1, 1, 0, 1});
    if (cb->dyn_viewport_set.size() < need)
        cb->dyn_viewport_set.resize(need, false);
    for (uint32_t i = 0; i < viewportCount; ++i) {
        cb->dyn_viewports[firstViewport + i] = pViewports[i];
        cb->dyn_viewport_set[firstViewport + i] = true;
    }
    if (!cb->dyn_viewport_set.empty() && cb->dyn_viewport_set[0]) {
        cb->dyn_viewport = cb->dyn_viewports[0];
        cb->dyn_has_viewport = true;
        cb->active_viewport = cb->dyn_viewports[0];
        cb->has_dynamic_viewport = true;
    } else {
        cb->dyn_has_viewport = false;
        cb->has_dynamic_viewport = false;
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetScissor(
    VkCommandBuffer commandBuffer, uint32_t firstScissor,
    uint32_t scissorCount, const VkRect2D* pScissors) {
    if (!check_recording(commandBuffer, "vkCmdSetScissor")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!pScissors || scissorCount == 0 || scissorCount > 16 ||
        firstScissor >= 16 || firstScissor + scissorCount > 16) {
        ICD_ERROR("vkCmdSetScissor: scissors %u..%u are outside the 1..16 "
                  "maxViewports range (first=%u count=%u)",
                  firstScissor, firstScissor + scissorCount,
                  firstScissor, scissorCount);
        return;
    }
    if ((!cb->device || !cb->device->multi_viewport) &&
        (firstScissor != 0 || scissorCount != 1)) {
        ICD_ERROR("vkCmdSetScissor: firstScissor %u/count %u require the "
                  "multiViewport feature", firstScissor, scissorCount);
        return;
    }
    for (uint32_t i = 0; i < scissorCount; ++i) {
        const VkRect2D& sc = pScissors[i];
        if (sc.offset.x < 0 || sc.offset.y < 0) {
            ICD_ERROR("vkCmdSetScissor: scissor %u offset must be "
                      "non-negative", firstScissor + i);
            return;
        }
    }
    const uint32_t need = firstScissor + scissorCount;
    if (cb->dyn_scissors.size() < need)
        cb->dyn_scissors.resize(need, VkRect2D{{0, 0}, {1, 1}});
    if (cb->dyn_scissor_set.size() < need)
        cb->dyn_scissor_set.resize(need, false);
    for (uint32_t i = 0; i < scissorCount; ++i) {
        cb->dyn_scissors[firstScissor + i] = pScissors[i];
        cb->dyn_scissor_set[firstScissor + i] = true;
    }
    if (!cb->dyn_scissor_set.empty() && cb->dyn_scissor_set[0]) {
        cb->dyn_scissor = cb->dyn_scissors[0];
        cb->dyn_has_scissor = true;
        cb->active_scissor = cb->dyn_scissors[0];
        cb->has_dynamic_scissor = true;
    } else {
        cb->dyn_has_scissor = false;
        cb->has_dynamic_scissor = false;
    }
}

namespace {
void set_line_stipple_state(VkCommandBuffer commandBuffer,
                            uint32_t lineStippleFactor,
                            uint16_t lineStipplePattern,
                            const char* what) {
    if (!check_recording(commandBuffer, what)) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!cb->device ||
        (cb->device->enabled_extensions.count("VK_KHR_line_rasterization") ==
             0 &&
         cb->device->enabled_extensions.count("VK_EXT_line_rasterization") ==
             0)) {
        ICD_ERROR("%s: requires the VK_KHR_line_rasterization or "
                  "VK_EXT_line_rasterization extension to be enabled", what);
        return;
    }
    if (lineStippleFactor < 1 || lineStippleFactor > 256) {
        ICD_ERROR("%s: lineStippleFactor %u must be in the range [1, 256]",
                  what, lineStippleFactor);
        return;
    }
    // Stippled line rasterization features are not implemented, so the
    // validated factor/pattern state is stored non-observably (matches the
    // spec's ignored state when stippledLineEnable is FALSE).
    cb->dyn_line_stipple_factor = lineStippleFactor;
    cb->dyn_line_stipple_pattern = lineStipplePattern;
    cb->dyn_has_line_stipple = true;
}
}  // namespace

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetLineStippleKHR(
    VkCommandBuffer commandBuffer, uint32_t lineStippleFactor,
    uint16_t lineStipplePattern) {
    set_line_stipple_state(commandBuffer, lineStippleFactor,
                           lineStipplePattern, "vkCmdSetLineStippleKHR");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetLineStippleEXT(
    VkCommandBuffer commandBuffer, uint32_t lineStippleFactor,
    uint16_t lineStipplePattern) {
    set_line_stipple_state(commandBuffer, lineStippleFactor,
                           lineStipplePattern, "vkCmdSetLineStippleEXT");
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetLineWidth(VkCommandBuffer commandBuffer, float lineWidth) {
    if (!check_recording(commandBuffer, "vkCmdSetLineWidth")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!std::isfinite(lineWidth)) {
        ICD_ERROR("vkCmdSetLineWidth: lineWidth must be finite");
        return;
    }
    // Clamp finite widths to the advertised lineWidthRange [1.0, 8.0] and
    // round to the nearest 1/16-pixel step (nearest-supported-width rule).
    const double clamped =
        std::clamp(static_cast<double>(lineWidth), 1.0, 8.0);
    uint32_t fixed = static_cast<uint32_t>(
        std::llround(clamped * 65536.0 / 4096.0) * 4096.0);
    if (fixed < 65536u) fixed = 65536u;
    if (fixed > (8u << 16)) fixed = 8u << 16;
    cb->dyn_line_width_fixed = fixed;
    cb->dyn_has_line_width = true;
    cb->active_line_width_fixed = fixed;
    cb->active_line_width = static_cast<float>(fixed) / 65536.0f;
    cb->has_dynamic_line_width = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetBlendConstants(VkCommandBuffer commandBuffer,
                       const float blendConstants[4]) {
    if (!check_recording(commandBuffer, "vkCmdSetBlendConstants")) return;
    if (!blendConstants) {
        ICD_ERROR("vkCmdSetBlendConstants: blendConstants is null");
        return;
    }
    VkCommandBuffer_T* cb = commandBuffer;
    for (int k = 0; k < 4; ++k)
        cb->dyn_blend_constants[k] = blendConstants[k];
    cb->dyn_has_blend_constants = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetCullMode(VkCommandBuffer commandBuffer, VkCullModeFlags cullMode) {
    if (!check_recording(commandBuffer, "vkCmdSetCullMode")) return;
    if ((cullMode &
         ~(VK_CULL_MODE_FRONT_BIT | VK_CULL_MODE_BACK_BIT)) != 0) {
        ICD_ERROR("vkCmdSetCullMode: cull mode 0x%x is outside "
                  "NONE/FRONT/BACK", static_cast<unsigned>(cullMode));
        return;
    }
    commandBuffer->dyn_cull_mode = cullMode;
    commandBuffer->dyn_has_cull_mode = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetFrontFace(VkCommandBuffer commandBuffer, VkFrontFace frontFace) {
    if (!check_recording(commandBuffer, "vkCmdSetFrontFace")) return;
    if (frontFace != VK_FRONT_FACE_COUNTER_CLOCKWISE &&
        frontFace != VK_FRONT_FACE_CLOCKWISE) {
        ICD_ERROR("vkCmdSetFrontFace: invalid front face %d",
                  static_cast<int>(frontFace));
        return;
    }
    commandBuffer->dyn_front_face = frontFace;
    commandBuffer->dyn_has_front_face = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetDepthTestEnable(VkCommandBuffer commandBuffer, VkBool32 enable) {
    if (!check_recording(commandBuffer, "vkCmdSetDepthTestEnable")) return;
    commandBuffer->dyn_depth_test = enable != VK_FALSE;
    commandBuffer->dyn_has_depth_test = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetDepthWriteEnable(VkCommandBuffer commandBuffer, VkBool32 enable) {
    if (!check_recording(commandBuffer, "vkCmdSetDepthWriteEnable")) return;
    commandBuffer->dyn_depth_write = enable != VK_FALSE;
    commandBuffer->dyn_has_depth_write = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetDepthCompareOp(VkCommandBuffer commandBuffer,
                       VkCompareOp compareOp) {
    if (!check_recording(commandBuffer, "vkCmdSetDepthCompareOp")) return;
    if (compareOp < VK_COMPARE_OP_NEVER || compareOp > VK_COMPARE_OP_ALWAYS) {
        ICD_ERROR("vkCmdSetDepthCompareOp: invalid compare op %d",
                  static_cast<int>(compareOp));
        return;
    }
    commandBuffer->dyn_depth_compare = compareOp;
    commandBuffer->dyn_has_depth_compare = true;
}

static bool stencil_face_front_back(VkStencilFaceFlags faceMask,
                                    const char* what) {
    if (faceMask != VK_STENCIL_FACE_FRONT_AND_BACK) {
        ICD_ERROR("%s: faceMask 0x%x must be FRONT_AND_BACK (the ROP has one "
                  "shared stencil state)",
                  what, static_cast<unsigned>(faceMask));
        return false;
    }
    return true;
}

// Stencil compare/write masks and reference accept FRONT, BACK or
// FRONT_AND_BACK; the ROP has one shared state, so a draw requires the two
// faces to carry equal effective values when set separately.
static bool stencil_face_mask_valid(VkStencilFaceFlags faceMask,
                                    const char* what) {
    if (faceMask == 0 ||
        (faceMask & ~(VK_STENCIL_FACE_FRONT_BIT |
                      VK_STENCIL_FACE_BACK_BIT)) != 0) {
        ICD_ERROR("%s: faceMask 0x%x must be FRONT, BACK or FRONT_AND_BACK",
                  what, static_cast<unsigned>(faceMask));
        return false;
    }
    return true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetStencilTestEnable(VkCommandBuffer commandBuffer,
                          VkBool32 stencilTestEnable) {
    if (!check_recording(commandBuffer, "vkCmdSetStencilTestEnable")) return;
    commandBuffer->dyn_stencil_test = stencilTestEnable != VK_FALSE;
    commandBuffer->dyn_has_stencil_test = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetStencilOp(VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask,
                  VkStencilOp failOp, VkStencilOp passOp,
                  VkStencilOp depthFailOp, VkCompareOp compareOp) {
    if (!check_recording(commandBuffer, "vkCmdSetStencilOp")) return;
    if (!stencil_face_front_back(faceMask, "vkCmdSetStencilOp")) return;
    if (failOp > VK_STENCIL_OP_DECREMENT_AND_WRAP ||
        passOp > VK_STENCIL_OP_DECREMENT_AND_WRAP ||
        depthFailOp > VK_STENCIL_OP_DECREMENT_AND_WRAP ||
        compareOp < VK_COMPARE_OP_NEVER ||
        compareOp > VK_COMPARE_OP_ALWAYS) {
        ICD_ERROR("vkCmdSetStencilOp: invalid stencil op/compare enum");
        return;
    }
    commandBuffer->dyn_stencil_fail = failOp;
    commandBuffer->dyn_stencil_pass = passOp;
    commandBuffer->dyn_stencil_depth_fail = depthFailOp;
    commandBuffer->dyn_stencil_compare = compareOp;
    commandBuffer->dyn_has_stencil_ops = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetStencilCompareMask(VkCommandBuffer commandBuffer,
                           VkStencilFaceFlags faceMask,
                           uint32_t compareMask) {
    if (!check_recording(commandBuffer, "vkCmdSetStencilCompareMask")) return;
    if (!stencil_face_mask_valid(faceMask, "vkCmdSetStencilCompareMask"))
        return;
    if (faceMask & VK_STENCIL_FACE_FRONT_BIT) {
        commandBuffer->dyn_stencil_compare_mask_front = compareMask;
        commandBuffer->dyn_has_stencil_compare_mask_front = true;
    }
    if (faceMask & VK_STENCIL_FACE_BACK_BIT) {
        commandBuffer->dyn_stencil_compare_mask_back = compareMask;
        commandBuffer->dyn_has_stencil_compare_mask_back = true;
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetStencilWriteMask(VkCommandBuffer commandBuffer,
                         VkStencilFaceFlags faceMask, uint32_t writeMask) {
    if (!check_recording(commandBuffer, "vkCmdSetStencilWriteMask")) return;
    if (!stencil_face_mask_valid(faceMask, "vkCmdSetStencilWriteMask"))
        return;
    if (faceMask & VK_STENCIL_FACE_FRONT_BIT) {
        commandBuffer->dyn_stencil_write_mask_front = writeMask;
        commandBuffer->dyn_has_stencil_write_mask_front = true;
    }
    if (faceMask & VK_STENCIL_FACE_BACK_BIT) {
        commandBuffer->dyn_stencil_write_mask_back = writeMask;
        commandBuffer->dyn_has_stencil_write_mask_back = true;
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetStencilReference(VkCommandBuffer commandBuffer,
                         VkStencilFaceFlags faceMask, uint32_t reference) {
    if (!check_recording(commandBuffer, "vkCmdSetStencilReference")) return;
    if (!stencil_face_mask_valid(faceMask, "vkCmdSetStencilReference"))
        return;
    if (faceMask & VK_STENCIL_FACE_FRONT_BIT) {
        commandBuffer->dyn_stencil_reference_front = reference;
        commandBuffer->dyn_has_stencil_reference_front = true;
    }
    if (faceMask & VK_STENCIL_FACE_BACK_BIT) {
        commandBuffer->dyn_stencil_reference_back = reference;
        commandBuffer->dyn_has_stencil_reference_back = true;
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetDepthBoundsTestEnable(VkCommandBuffer commandBuffer,
                              VkBool32 depthBoundsTestEnable) {
    if (!check_recording(commandBuffer, "vkCmdSetDepthBoundsTestEnable"))
        return;
    commandBuffer->dyn_depth_bounds_test =
        depthBoundsTestEnable != VK_FALSE;
    commandBuffer->dyn_has_depth_bounds_test = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetDepthBounds(VkCommandBuffer commandBuffer, float minDepthBounds,
                    float maxDepthBounds) {
    if (!check_recording(commandBuffer, "vkCmdSetDepthBounds")) return;
    const bool unrestricted =
        depth_range_unrestricted_enabled(commandBuffer->device);
    // VUID-vkCmdSetDepthBounds-minDepthBounds-00600/-maxDepthBounds-00601
    // require [0,1] unless VK_EXT_depth_range_unrestricted is enabled;
    // VUID-vkCmdSetDepthBounds-minDepthBounds-10912 still requires
    // minDepthBounds <= maxDepthBounds.
    if (!std::isfinite(minDepthBounds) || !std::isfinite(maxDepthBounds) ||
        minDepthBounds > maxDepthBounds ||
        (!unrestricted &&
         (minDepthBounds < 0.0f || maxDepthBounds > 1.0f))) {
        ICD_ERROR("vkCmdSetDepthBounds: finite bounds with min <= max%s are "
                  "required",
                  unrestricted ? "" : " in [0,1]");
        return;
    }
    commandBuffer->dyn_depth_bounds_min = minDepthBounds;
    commandBuffer->dyn_depth_bounds_max = maxDepthBounds;
    commandBuffer->dyn_has_depth_bounds = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetDepthBiasEnable(VkCommandBuffer commandBuffer,
                        VkBool32 depthBiasEnable) {
    if (!check_recording(commandBuffer, "vkCmdSetDepthBiasEnable")) return;
    commandBuffer->dyn_depth_bias_enable = depthBiasEnable != VK_FALSE;
    commandBuffer->dyn_has_depth_bias_enable = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetDepthBias(VkCommandBuffer commandBuffer, float depthBiasConstantFactor,
                  float depthBiasClamp, float depthBiasSlopeFactor) {
    if (!check_recording(commandBuffer, "vkCmdSetDepthBias")) return;
    if (!std::isfinite(depthBiasConstantFactor) ||
        !std::isfinite(depthBiasClamp) ||
        !std::isfinite(depthBiasSlopeFactor) || depthBiasClamp < 0.0f) {
        ICD_ERROR("vkCmdSetDepthBias: finite constant/clamp/slope factors and "
                  "non-negative clamp are required");
        return;
    }
    if (depthBiasClamp != 0.0f &&
        (!commandBuffer->device || !commandBuffer->device->depth_bias_clamp)) {
        ICD_ERROR("vkCmdSetDepthBias: non-zero depthBiasClamp requires the "
                  "depthBiasClamp feature to be enabled");
        return;
    }
    commandBuffer->dyn_depth_bias_constant = depthBiasConstantFactor;
    commandBuffer->dyn_depth_bias_clamp = depthBiasClamp;
    commandBuffer->dyn_depth_bias_slope = depthBiasSlopeFactor;
    // vkCmdSetDepthBias is equivalent to vkCmdSetDepthBias2EXT without a
    // VkDepthBiasRepresentationInfoEXT chain: reset to the format default.
    commandBuffer->dyn_depth_bias_representation =
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    commandBuffer->dyn_depth_bias_exact = false;
    commandBuffer->dyn_has_depth_bias = true;
}

// Validate a VkDepthBiasRepresentationInfoEXT in isolation.  The pNext chain
// walk is owned by the caller so duplicate/unknown structures are rejected
// atomically.  On success the selected representation and exact flag are
// written to the out parameters.
static bool validate_depth_bias_representation_info(
    VkDevice_T* device, const VkDepthBiasRepresentationInfoEXT* br,
    const char* what, VkDepthBiasRepresentationEXT* rep_out,
    bool* exact_out) {
    if (br->depthBiasExact != VK_FALSE && br->depthBiasExact != VK_TRUE) {
        ICD_ERROR("%s: depthBiasExact must be a boolean value", what);
        return false;
    }
    if (br->depthBiasRepresentation !=
            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT &&
        br->depthBiasRepresentation !=
            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT &&
        br->depthBiasRepresentation !=
            VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT) {
        ICD_ERROR("%s: invalid depthBiasRepresentation %d", what,
                  static_cast<int>(br->depthBiasRepresentation));
        return false;
    }
    if (!device ||
        !device->enabled_extensions.count("VK_EXT_depth_bias_control")) {
        ICD_ERROR("%s: VkDepthBiasRepresentationInfoEXT requires the "
                  "VK_EXT_depth_bias_control extension to be enabled", what);
        return false;
    }
    if (!device->depth_bias_control) {
        ICD_ERROR("%s: VkDepthBiasRepresentationInfoEXT requires the "
                  "depthBiasControl feature to be enabled", what);
        return false;
    }
    if (br->depthBiasRepresentation ==
            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT &&
        !device->least_representable_value_force_unorm_representation) {
        ICD_ERROR("%s: LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT requires "
                  "the leastRepresentableValueForceUnormRepresentation "
                  "feature to be enabled", what);
        return false;
    }
    if (br->depthBiasRepresentation ==
            VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT &&
        !device->float_representation) {
        ICD_ERROR("%s: FLOAT_EXT requires the floatRepresentation feature "
                  "to be enabled", what);
        return false;
    }
    if (br->depthBiasExact == VK_TRUE && !device->depth_bias_exact) {
        ICD_ERROR("%s: depthBiasExact requires the depthBiasExact feature to "
                  "be enabled", what);
        return false;
    }
    *rep_out = br->depthBiasRepresentation;
    *exact_out = br->depthBiasExact != VK_FALSE;
    return true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthBias2EXT(
    VkCommandBuffer commandBuffer, const VkDepthBiasInfoEXT* pDepthBiasInfo) {
    if (!check_recording(commandBuffer, "vkCmdSetDepthBias2EXT")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!cb->device ||
        !cb->device->enabled_extensions.count("VK_EXT_depth_bias_control")) {
        ICD_ERROR("vkCmdSetDepthBias2EXT: requires the "
                  "VK_EXT_depth_bias_control extension to be enabled");
        return;
    }
    if (!cb->device->depth_bias_control) {
        ICD_ERROR("vkCmdSetDepthBias2EXT: requires the depthBiasControl "
                  "feature to be enabled");
        return;
    }
    if (!pDepthBiasInfo) {
        ICD_ERROR("vkCmdSetDepthBias2EXT: pDepthBiasInfo must not be null");
        return;
    }
    if (pDepthBiasInfo->sType != VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT) {
        ICD_ERROR("vkCmdSetDepthBias2EXT: pDepthBiasInfo->sType must be "
                  "VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT (got %u)",
                  static_cast<unsigned>(pDepthBiasInfo->sType));
        return;
    }
    if (!std::isfinite(pDepthBiasInfo->depthBiasConstantFactor) ||
        !std::isfinite(pDepthBiasInfo->depthBiasClamp) ||
        !std::isfinite(pDepthBiasInfo->depthBiasSlopeFactor) ||
        pDepthBiasInfo->depthBiasClamp < 0.0f) {
        ICD_ERROR("vkCmdSetDepthBias2EXT: finite constant/clamp/slope factors "
                  "and non-negative clamp are required");
        return;
    }
    if (pDepthBiasInfo->depthBiasClamp != 0.0f &&
        !cb->device->depth_bias_clamp) {
        ICD_ERROR("vkCmdSetDepthBias2EXT: non-zero depthBiasClamp requires "
                  "the depthBiasClamp feature to be enabled");
        return;
    }
    VkDepthBiasRepresentationEXT representation =
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    bool exact = false;
    bool representation_seen = false;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(
                 pDepthBiasInfo->pNext);
         s; s = s->pNext) {
        if (s->sType != VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT) {
            ICD_ERROR("vkCmdSetDepthBias2EXT: unsupported pNext structure "
                      "sType %u", static_cast<unsigned>(s->sType));
            return;
        }
        if (representation_seen) {
            ICD_ERROR("vkCmdSetDepthBias2EXT: duplicate "
                      "VkDepthBiasRepresentationInfoEXT in pNext");
            return;
        }
        const auto* br = reinterpret_cast<
            const VkDepthBiasRepresentationInfoEXT*>(s);
        if (!validate_depth_bias_representation_info(
                cb->device, br, "vkCmdSetDepthBias2EXT", &representation,
                &exact))
            return;
        representation_seen = true;
    }
    cb->dyn_depth_bias_constant =
        pDepthBiasInfo->depthBiasConstantFactor;
    cb->dyn_depth_bias_clamp = pDepthBiasInfo->depthBiasClamp;
    cb->dyn_depth_bias_slope = pDepthBiasInfo->depthBiasSlopeFactor;
    cb->dyn_depth_bias_representation = representation;
    cb->dyn_depth_bias_exact = exact;
    cb->dyn_has_depth_bias = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetPrimitiveTopology(VkCommandBuffer commandBuffer,
                          VkPrimitiveTopology primitiveTopology) {
    if (!check_recording(commandBuffer, "vkCmdSetPrimitiveTopology")) return;
    if (!supported_topology(primitiveTopology)) {
        ICD_ERROR("vkCmdSetPrimitiveTopology: topology %d is outside the "
                  "supported list/strip/fan/point/line/adjacency set",
                  static_cast<int>(primitiveTopology));
        return;
    }
    commandBuffer->dyn_topology = primitiveTopology;
    commandBuffer->dyn_has_topology = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetPrimitiveRestartEnable(VkCommandBuffer commandBuffer,
                               VkBool32 primitiveRestartEnable) {
    if (!check_recording(commandBuffer, "vkCmdSetPrimitiveRestartEnable"))
        return;
    commandBuffer->dyn_primitive_restart =
        primitiveRestartEnable != VK_FALSE;
    commandBuffer->dyn_has_primitive_restart = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetViewportWithCount(VkCommandBuffer commandBuffer,
                          uint32_t viewportCount,
                          const VkViewport* pViewports) {
    if (!check_recording(commandBuffer, "vkCmdSetViewportWithCount")) return;
    if (viewportCount == 0 || viewportCount > 16 || !pViewports) {
        ICD_ERROR("vkCmdSetViewportWithCount: 1..16 viewports are required "
                  "(count=%u)", viewportCount);
        return;
    }
    if (viewportCount != 1 &&
        (!commandBuffer->device ||
         !commandBuffer->device->multi_viewport)) {
        ICD_ERROR("vkCmdSetViewportWithCount: viewportCount %u requires the "
                  "multiViewport feature", viewportCount);
        return;
    }
    for (uint32_t i = 0; i < viewportCount; ++i) {
        if (!validate_viewport_values(commandBuffer->device, pViewports[i],
                                      "vkCmdSetViewportWithCount", i))
            return;
    }
    VkCommandBuffer_T* cb = commandBuffer;
    cb->dyn_viewports.assign(pViewports, pViewports + viewportCount);
    cb->dyn_viewport_set.assign(viewportCount, true);
    cb->dyn_viewport_count = pViewports[0];
    cb->dyn_viewport_count_value = viewportCount;
    cb->dyn_has_viewport_count = true;
    cb->dyn_viewport = pViewports[0];
    cb->dyn_has_viewport = true;
    cb->active_viewport = pViewports[0];
    cb->has_dynamic_viewport = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetScissorWithCount(VkCommandBuffer commandBuffer, uint32_t scissorCount,
                         const VkRect2D* pScissors) {
    if (!check_recording(commandBuffer, "vkCmdSetScissorWithCount")) return;
    if (scissorCount == 0 || scissorCount > 16 || !pScissors) {
        ICD_ERROR("vkCmdSetScissorWithCount: 1..16 scissors are required "
                  "(count=%u)", scissorCount);
        return;
    }
    if (scissorCount != 1 &&
        (!commandBuffer->device ||
         !commandBuffer->device->multi_viewport)) {
        ICD_ERROR("vkCmdSetScissorWithCount: scissorCount %u requires the "
                  "multiViewport feature", scissorCount);
        return;
    }
    for (uint32_t i = 0; i < scissorCount; ++i) {
        const VkRect2D& sc = pScissors[i];
        if (sc.offset.x < 0 || sc.offset.y < 0 || sc.extent.width == 0 ||
            sc.extent.height == 0) {
            ICD_ERROR("vkCmdSetScissorWithCount: scissor %u must be a "
                      "non-empty non-negative rectangle", i);
            return;
        }
    }
    VkCommandBuffer_T* cb = commandBuffer;
    cb->dyn_scissors.assign(pScissors, pScissors + scissorCount);
    cb->dyn_scissor_set.assign(scissorCount, true);
    cb->dyn_scissor_count = pScissors[0];
    cb->dyn_scissor_count_value = scissorCount;
    cb->dyn_has_scissor_count = true;
    cb->dyn_scissor = pScissors[0];
    cb->dyn_has_scissor = true;
    cb->active_scissor = pScissors[0];
    cb->has_dynamic_scissor = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdBindVertexBuffers2(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                        uint32_t bindingCount, const VkBuffer* pBuffers,
                        const VkDeviceSize* pOffsets,
                        const VkDeviceSize* pSizes,
                        const VkDeviceSize* pStrides) {
    if (!check_recording(commandBuffer, "vkCmdBindVertexBuffers2")) return;
    if (bindingCount > 0 && (!pBuffers || !pOffsets)) {
        ICD_ERROR("vkCmdBindVertexBuffers2: null buffer or offset array");
        return;
    }
    if (bindingCount == 0 && (pSizes || pStrides)) {
        ICD_ERROR("vkCmdBindVertexBuffers2: pSizes/pStrides require a "
                  "positive bindingCount");
        return;
    }
    if (pSizes && !maintenance5_feature_enabled(commandBuffer->device)) {
        ICD_ERROR("vkCmdBindVertexBuffers2: pSizes with VK_WHOLE_SIZE/size "
                  "bounds requires the VK_KHR_maintenance5 extension and "
                  "maintenance5 feature");
        return;
    }
    if (bindingCount > 0 && firstBinding >= kMaxVertexInputBindings) {
        ICD_ERROR("vkCmdBindVertexBuffers2: firstBinding %u is outside the "
                  "0..%u maxVertexInputBindings range", firstBinding,
                  kMaxVertexInputBindings - 1);
        return;
    }
    if (bindingCount > kMaxVertexInputBindings - firstBinding) {
        ICD_ERROR("vkCmdBindVertexBuffers2: bindings %u..%u exceed the %u "
                  "maxVertexInputBindings slots", firstBinding,
                  firstBinding + bindingCount, kMaxVertexInputBindings);
        return;
    }
    if (bindingCount == 0) return;
    std::vector<VkDeviceSize> resolved_sizes(bindingCount, 0);
    // Validate the whole binding array before mutating command-buffer state so
    // an invalid stride/buffer cannot leave a partially applied bind.
    for (uint32_t i = 0; i < bindingCount; ++i) {
        VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(pBuffers[i]);
        if (!is_obj(&b->h, ObjType::Buffer) || !b->bound) {
            ICD_ERROR("vkCmdBindVertexBuffers2: binding %u is not a bound "
                      "buffer", firstBinding + i);
            return;
        }
        if (b->device != commandBuffer->device) {
            ICD_ERROR("vkCmdBindVertexBuffers2: binding %u belongs to a "
                      "different device", firstBinding + i);
            return;
        }
        if (pSizes) {
            if (pOffsets[i] >= b->size) {
                ICD_ERROR("vkCmdBindVertexBuffers2: binding %u offset %llu "
                          "must be less than the %llu-byte buffer "
                          "(VUID-vkCmdBindVertexBuffers2-pOffsets-03357)",
                          firstBinding + i,
                          static_cast<unsigned long long>(pOffsets[i]),
                          static_cast<unsigned long long>(b->size));
                return;
            }
            if (pSizes[i] == VK_WHOLE_SIZE) {
                resolved_sizes[i] = b->size - pOffsets[i];
            } else if (pSizes[i] > b->size - pOffsets[i]) {
                ICD_ERROR("vkCmdBindVertexBuffers2: binding %u offset %llu + "
                          "size %llu exceeds the %llu-byte buffer "
                          "(VUID-vkCmdBindVertexBuffers2-pSizes-03358)",
                          firstBinding + i,
                          static_cast<unsigned long long>(pOffsets[i]),
                          static_cast<unsigned long long>(pSizes[i]),
                          static_cast<unsigned long long>(b->size));
                return;
            } else {
                resolved_sizes[i] = pSizes[i];
            }
        }
        if (pStrides && (pStrides[i] == 0 || pStrides[i] > 2048)) {
            ICD_ERROR("vkCmdBindVertexBuffers2: binding %u stride %llu is "
                      "outside 1..2048", firstBinding + i,
                      static_cast<unsigned long long>(pStrides[i]));
            return;
        }
    }
    for (uint32_t i = 0; i < bindingCount; ++i) {
        VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(pBuffers[i]);
        if (pStrides)
            commandBuffer->dyn_vertex_strides[firstBinding + i] =
                static_cast<uint32_t>(pStrides[i]);
        commandBuffer->vertex_buffers[firstBinding + i] = {b, pOffsets[i]};
        if (pSizes)
            commandBuffer->vertex_buffer_sizes[firstBinding + i] =
                resolved_sizes[i];
        else
            commandBuffer->vertex_buffer_sizes.erase(firstBinding + i);
    }
    if (pStrides) commandBuffer->dyn_has_vertex_strides = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawMultiEXT(
    VkCommandBuffer commandBuffer, uint32_t drawCount,
    const VkMultiDrawInfoEXT* pVertexInfo, uint32_t instanceCount,
    uint32_t firstInstance, uint32_t stride) {
    if (!check_recording(commandBuffer, "vkCmdDrawMultiEXT")) return;
    if (!commandBuffer->device->multi_draw) {
        ICD_ERROR("vkCmdDrawMultiEXT: requires the VK_EXT_multi_draw "
                  "multiDraw feature to be enabled");
        return;
    }
    if (drawCount > 64) {
        ICD_ERROR("vkCmdDrawMultiEXT: drawCount %u exceeds the bounded "
                  "maxMultiDrawCount 64", drawCount);
        return;
    }
    if (drawCount != 0 && !pVertexInfo) {
        ICD_ERROR("vkCmdDrawMultiEXT: pVertexInfo is null");
        return;
    }
    if (drawCount > 1 &&
        (stride < sizeof(VkMultiDrawInfoEXT) || (stride % 4) != 0)) {
        ICD_ERROR("vkCmdDrawMultiEXT: stride %u must be a multiple of 4 and "
                  "at least 8 bytes", stride);
        return;
    }
    for (uint32_t i = 0; i < drawCount; ++i) {
        VkMultiDrawInfoEXT info{};
        std::memcpy(&info,
                    reinterpret_cast<const uint8_t*>(pVertexInfo) +
                        static_cast<size_t>(i) * stride,
                    sizeof info);
        if (info.vertexCount == 0) continue;
        const size_t before = commandBuffer->cmds.size();
        vkCmdDraw(commandBuffer, info.vertexCount, instanceCount,
                  info.firstVertex, firstInstance);
        if (commandBuffer->cmds.size() > before)
            commandBuffer->cmds.back().draw_index = i;
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDrawMultiIndexedEXT(
    VkCommandBuffer commandBuffer, uint32_t drawCount,
    const VkMultiDrawIndexedInfoEXT* pIndexInfo, uint32_t instanceCount,
    uint32_t firstInstance, uint32_t stride, const int32_t* pVertexOffset) {
    if (!check_recording(commandBuffer, "vkCmdDrawMultiIndexedEXT")) return;
    if (!commandBuffer->device->multi_draw) {
        ICD_ERROR("vkCmdDrawMultiIndexedEXT: requires the VK_EXT_multi_draw "
                  "multiDraw feature to be enabled");
        return;
    }
    if (drawCount > 64) {
        ICD_ERROR("vkCmdDrawMultiIndexedEXT: drawCount %u exceeds the "
                  "bounded maxMultiDrawCount 64", drawCount);
        return;
    }
    if (drawCount != 0 && !pIndexInfo) {
        ICD_ERROR("vkCmdDrawMultiIndexedEXT: pIndexInfo is null");
        return;
    }
    if (drawCount > 1 &&
        (stride < sizeof(VkMultiDrawIndexedInfoEXT) || (stride % 4) != 0)) {
        ICD_ERROR("vkCmdDrawMultiIndexedEXT: stride %u must be a multiple of "
                  "4 and at least 12 bytes", stride);
        return;
    }
    for (uint32_t i = 0; i < drawCount; ++i) {
        VkMultiDrawIndexedInfoEXT info{};
        std::memcpy(&info,
                    reinterpret_cast<const uint8_t*>(pIndexInfo) +
                        static_cast<size_t>(i) * stride,
                    sizeof info);
        if (info.indexCount == 0) continue;
        const int32_t voff =
            pVertexOffset ? pVertexOffset[i] : info.vertexOffset;
        const size_t before = commandBuffer->cmds.size();
        vkCmdDrawIndexed(commandBuffer, info.indexCount, instanceCount,
                         info.firstIndex, voff, firstInstance);
        if (commandBuffer->cmds.size() > before)
            commandBuffer->cmds.back().draw_index = i;
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdClearColorImage(
    VkCommandBuffer commandBuffer, VkImage image, VkImageLayout imageLayout,
    const VkClearColorValue* pColor, uint32_t rangeCount,
    const VkImageSubresourceRange* pRanges) {
    if (!check_recording(commandBuffer, "vkCmdClearColorImage")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdClearColorImage")) return;
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (!is_obj(&img->h, ObjType::Image) || !img->bound) {
        ICD_ERROR("vkCmdClearColorImage: image is not a bound VkImage");
        return;
    }
    if (!is_color_attachment_format(img->info.format) &&
        !aurora::fmt::is_implemented_color_format(img->info.format) &&
        !is_clearable_color_format(img->info.format)) {
        ICD_ERROR("vkCmdClearColorImage: image format %d is not a supported "
                  "clear colour format", static_cast<int>(img->info.format));
        return;
    }
    // Multisampled colour attachments are bounded to render-pass/clear use
    // (the image-creation matrix rejects TRANSFER_* on plain MSAA colour
    // attachments), so allow an MSAA colour attachment target to be cleared
    // even though its usage omits TRANSFER_DST.  Single-sampled images keep
    // the strict TRANSFER_DST usage VUID.
    const bool msaa_color_clear =
        image_sample_count(img) > 1 &&
        (img->info.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 &&
        is_color_attachment_format(img->info.format);
    if ((img->info.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0 &&
        !msaa_color_clear) {
        ICD_ERROR("vkCmdClearColorImage: image was not created with "
                  "VK_IMAGE_USAGE_TRANSFER_DST_BIT");
        return;
    }
    VkFormatProperties fp{};
    compute_format_properties(img->info.format, &fp);
    if ((fp.linearTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) == 0) {
        ICD_ERROR("vkCmdClearColorImage: format %d does not support "
                  "VK_FORMAT_FEATURE_TRANSFER_DST_BIT",
                  static_cast<int>(img->info.format));
        return;
    }
    if (!pColor || rangeCount == 0 || !pRanges) {
        ICD_ERROR("vkCmdClearColorImage: null colour or ranges");
        return;
    }
    if (imageLayout != VK_IMAGE_LAYOUT_GENERAL &&
        imageLayout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        ICD_ERROR("vkCmdClearColorImage: layout %d must be GENERAL or "
                  "TRANSFER_DST_OPTIMAL", static_cast<int>(imageLayout));
        return;
    }
    const uint32_t img_mips =
        img->info.mipLevels ? img->info.mipLevels : 1;
    const uint32_t img_layers = image_array_layers(img);
    for (uint32_t i = 0; i < rangeCount; ++i) {
        const VkImageSubresourceRange& r = pRanges[i];
        const uint32_t layers =
            r.layerCount == VK_REMAINING_ARRAY_LAYERS
                ? (r.baseArrayLayer < img_layers
                       ? img_layers - r.baseArrayLayer
                       : 0u)
                : r.layerCount;
        const uint32_t mips =
            r.levelCount == VK_REMAINING_MIP_LEVELS
                ? (r.baseMipLevel < img_mips ? img_mips - r.baseMipLevel
                                             : 0u)
                : r.levelCount;
        const bool valid_color_range =
            r.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
            r.baseMipLevel < img_mips && mips > 0 &&
            mips <= img_mips - r.baseMipLevel &&
            r.baseArrayLayer < img_layers && layers > 0 &&
            layers <= img_layers - r.baseArrayLayer;
        if (!valid_color_range) {
            ICD_ERROR("vkCmdClearColorImage: colour clear requires the colour "
                      "aspect, a valid mip range and a valid array-layer range "
                      "(aspect 0x%x, base mip %u, mips %u of %u, base layer "
                      "%u, layers %u of %u)",
                      static_cast<unsigned>(r.aspectMask), r.baseMipLevel,
                      mips, img_mips, r.baseArrayLayer, layers, img_layers);
            return;
        }
        for (uint32_t m = 0; m < mips; ++m) {
            for (uint32_t l = 0; l < layers; ++l) {
                Cmd c;
                c.kind = Cmd::Kind::ClearColorImage;
                c.image = img;
                c.clear_color = *pColor;
                c.image_layout = imageLayout;
                c.clear_layer = r.baseArrayLayer + l;
                c.clear_mip = r.baseMipLevel + m;
                if (!validate_protected_record(commandBuffer, c,
                                               "vkCmdClearColorImage"))
                    return;
                commandBuffer->cmds.push_back(std::move(c));
            }
        }
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdClearDepthStencilImage(
    VkCommandBuffer commandBuffer, VkImage image, VkImageLayout imageLayout,
    const VkClearDepthStencilValue* pDepthStencil, uint32_t rangeCount,
    const VkImageSubresourceRange* pRanges) {
    if (!check_recording(commandBuffer, "vkCmdClearDepthStencilImage")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdClearDepthStencilImage")) return;
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (!is_obj(&img->h, ObjType::Image) || !img->bound) {
        ICD_ERROR("vkCmdClearDepthStencilImage: image is not a bound VkImage");
        return;
    }
    if (!is_depth_image_format(img->info.format)) {
        ICD_ERROR("vkCmdClearDepthStencilImage: image format %d is not a "
                  "supported depth/stencil image (D16/D32/D24S8/D32S8/S8 and "
                  "X8_D24 supported)",
                  static_cast<int>(img->info.format));
        return;
    }
    if (!pDepthStencil || rangeCount == 0 || !pRanges) {
        ICD_ERROR("vkCmdClearDepthStencilImage: null clear value or ranges");
        return;
    }
    if (!validate_clear_depth_value(commandBuffer->device,
                                    img->info.format, pDepthStencil->depth,
                                    "vkCmdClearDepthStencilImage"))
        return;
    const bool separate_ds =
        reinterpret_cast<VkDevice_T*>(commandBuffer->device)
            ->separate_depth_stencil_layouts;
    if (!is_supported_depth_transfer_layout(imageLayout, separate_ds) ||
        imageLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
        imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        ICD_ERROR("vkCmdClearDepthStencilImage: layout %d is not usable for "
                  "clears", static_cast<int>(imageLayout));
        return;
    }
    const VkImageAspectFlags allowed_aspects =
        image_allowed_aspect_mask(img) &
        (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    if (allowed_aspects == 0) {
        ICD_ERROR("vkCmdClearDepthStencilImage: image format %d exposes no "
                  "clearable depth/stencil aspect",
                  static_cast<int>(img->info.format));
        return;
    }
    const uint32_t img_mips =
        img->info.mipLevels ? img->info.mipLevels : 1;
    const uint32_t img_layers = image_array_layers(img);
    for (uint32_t i = 0; i < rangeCount; ++i) {
        const VkImageSubresourceRange& r = pRanges[i];
        const uint32_t layers =
            r.layerCount == VK_REMAINING_ARRAY_LAYERS
                ? (r.baseArrayLayer < img_layers
                       ? img_layers - r.baseArrayLayer
                       : 0u)
                : r.layerCount;
        const uint32_t mips =
            r.levelCount == VK_REMAINING_MIP_LEVELS
                ? (r.baseMipLevel < img_mips ? img_mips - r.baseMipLevel
                                             : 0u)
                : r.levelCount;
        if (r.aspectMask == 0 ||
            (r.aspectMask & ~allowed_aspects) != 0 ||
            !depth_layout_valid_for_aspects(imageLayout, r.aspectMask,
                                            separate_ds) ||
            r.baseMipLevel >= img_mips || mips == 0 ||
            mips > img_mips - r.baseMipLevel ||
            r.baseArrayLayer >= img_layers || layers == 0 ||
            layers > img_layers - r.baseArrayLayer) {
            ICD_ERROR("vkCmdClearDepthStencilImage: requires valid mip and "
                      "array-layer ranges matching the image aspects (aspect "
                      "0x%x, layout %d, format %d, base mip %u, mips %u of %u, "
                      "base layer %u, layers %u of %u)",
                      static_cast<unsigned>(r.aspectMask),
                      static_cast<int>(imageLayout),
                      static_cast<int>(img->info.format), r.baseMipLevel,
                      mips, img_mips, r.baseArrayLayer, layers, img_layers);
            return;
        }
        if (img->has_separate_stencil_usage) {
            if ((r.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                (img->info.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0) {
                ICD_ERROR("vkCmdClearDepthStencilImage: depth aspect clear "
                          "requires VK_IMAGE_USAGE_TRANSFER_DST_BIT in the "
                          "image usage "
                          "(VUID-vkCmdClearDepthStencilImage-pRanges-02660)");
                return;
            }
            if ((r.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                (img->stencil_usage &
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0) {
                ICD_ERROR("vkCmdClearDepthStencilImage: stencil aspect clear "
                          "requires VK_IMAGE_USAGE_TRANSFER_DST_BIT in "
                          "stencilUsage "
                          "(VUID-vkCmdClearDepthStencilImage-pRanges-02658)");
                return;
            }
        }
        for (uint32_t m = 0; m < mips; ++m) {
            for (uint32_t l = 0; l < layers; ++l) {
                Cmd c;
                c.kind = Cmd::Kind::ClearDepthStencilImage;
                c.image = img;
                c.clear_layer = r.baseArrayLayer + l;
                c.clear_mip = r.baseMipLevel + m;
                c.clear_aspects = r.aspectMask;
                c.clear_depth =
                    (r.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
                c.clear_stencil =
                    (r.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
                c.depth_clear.depthStencil.depth = pDepthStencil->depth;
                c.depth_clear.depthStencil.stencil = pDepthStencil->stencil;
                c.image_layout = imageLayout;
                if (!validate_protected_record(
                        commandBuffer, c, "vkCmdClearDepthStencilImage"))
                    return;
                commandBuffer->cmds.push_back(std::move(c));
            }
        }
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer(
    VkCommandBuffer commandBuffer, VkImage srcImage, VkImageLayout srcImageLayout,
    VkBuffer dstBuffer, uint32_t regionCount,
    const VkBufferImageCopy* pRegions) {
    if (!check_recording(commandBuffer, "vkCmdCopyImageToBuffer")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdCopyImageToBuffer")) return;
    if (regionCount == 0 || !pRegions) {
        ICD_ERROR("vkCmdCopyImageToBuffer: null or empty region list");
        return;
    }
    std::vector<VkBufferImageCopy> regions(pRegions, pRegions + regionCount);
    record_buffer_image_copy(
        commandBuffer, reinterpret_cast<VkImage_T*>(srcImage),
        reinterpret_cast<VkBuffer_T*>(dstBuffer), srcImageLayout, true,
        regions, "vkCmdCopyImageToBuffer");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage(
    VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkImage dstImage,
    VkImageLayout dstImageLayout, uint32_t regionCount,
    const VkBufferImageCopy* pRegions) {
    if (!check_recording(commandBuffer, "vkCmdCopyBufferToImage")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdCopyBufferToImage")) return;
    if (regionCount == 0 || !pRegions) {
        ICD_ERROR("vkCmdCopyBufferToImage: null or empty region list");
        return;
    }
    std::vector<VkBufferImageCopy> regions(pRegions, pRegions + regionCount);
    record_buffer_image_copy(
        commandBuffer, reinterpret_cast<VkImage_T*>(dstImage),
        reinterpret_cast<VkBuffer_T*>(srcBuffer), dstImageLayout, false,
        regions, "vkCmdCopyBufferToImage");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage(
    VkCommandBuffer commandBuffer, VkImage srcImage,
    VkImageLayout srcImageLayout, VkImage dstImage,
    VkImageLayout dstImageLayout, uint32_t regionCount,
    const VkImageCopy* pRegions) {
    aurora::trace::Span trace_span(
        "vkCmdCopyImage",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount", regionCount));
    if (!check_recording(commandBuffer, "vkCmdCopyImage")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdCopyImage")) return;
    if (regionCount == 0 || !pRegions) {
        ICD_ERROR("vkCmdCopyImage: null or empty region list");
        return;
    }
    std::vector<ImageCopyRegion> regions;
    regions.reserve(regionCount);
    for (uint32_t i = 0; i < regionCount; ++i) {
        const VkImageCopy& r = pRegions[i];
        ImageCopyRegion out;
        out.src_subresource = r.srcSubresource;
        out.src_offset = r.srcOffset;
        out.dst_subresource = r.dstSubresource;
        out.dst_offset = r.dstOffset;
        out.extent = r.extent;
        regions.push_back(out);
    }
    record_copy_image(commandBuffer, reinterpret_cast<VkImage_T*>(srcImage),
                      srcImageLayout, reinterpret_cast<VkImage_T*>(dstImage),
                      dstImageLayout, regions, "vkCmdCopyImage");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage(
    VkCommandBuffer commandBuffer, VkImage srcImage,
    VkImageLayout srcImageLayout, VkImage dstImage,
    VkImageLayout dstImageLayout, uint32_t regionCount,
    const VkImageBlit* pRegions, VkFilter filter) {
    aurora::trace::Span trace_span(
        "vkCmdBlitImage",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount", regionCount)
            .num("filter", static_cast<int>(filter)));
    if (!check_recording(commandBuffer, "vkCmdBlitImage")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdBlitImage")) return;
    if (regionCount == 0 || !pRegions) {
        ICD_ERROR("vkCmdBlitImage: null or empty region list");
        return;
    }
    std::vector<ImageBlitRegion> regions;
    regions.reserve(regionCount);
    for (uint32_t i = 0; i < regionCount; ++i) {
        const VkImageBlit& r = pRegions[i];
        ImageBlitRegion out;
        out.src_subresource = r.srcSubresource;
        out.src_offsets[0] = r.srcOffsets[0];
        out.src_offsets[1] = r.srcOffsets[1];
        out.dst_subresource = r.dstSubresource;
        out.dst_offsets[0] = r.dstOffsets[0];
        out.dst_offsets[1] = r.dstOffsets[1];
        regions.push_back(out);
    }
    record_blit_image(commandBuffer, reinterpret_cast<VkImage_T*>(srcImage),
                      srcImageLayout, reinterpret_cast<VkImage_T*>(dstImage),
                      dstImageLayout, regions, filter, "vkCmdBlitImage");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage(
    VkCommandBuffer commandBuffer, VkImage srcImage,
    VkImageLayout srcImageLayout, VkImage dstImage,
    VkImageLayout dstImageLayout, uint32_t regionCount,
    const VkImageResolve* pRegions) {
    if (!check_recording(commandBuffer, "vkCmdResolveImage")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdResolveImage")) return;
    if (regionCount == 0 || !pRegions) {
        ICD_ERROR("vkCmdResolveImage: null or empty region list");
        return;
    }
    std::vector<VkImageResolve> regions(pRegions, pRegions + regionCount);
    record_resolve_image(commandBuffer,
                         reinterpret_cast<VkImage_T*>(srcImage),
                         srcImageLayout, reinterpret_cast<VkImage_T*>(dstImage),
                         dstImageLayout, regions, "vkCmdResolveImage");
}
