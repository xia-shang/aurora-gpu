// Command recording, dynamic state, and copy/blit/resolve validation.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

// ---------------------------------------------------------------------------
// Command recording
// ---------------------------------------------------------------------------

namespace aurora_icd {
bool check_recording(VkCommandBuffer cb, const char* what) {
    if (!cb || !is_obj(&cb->h, ObjType::CommandBuffer) || !cb->recording) {
        ICD_ERROR("%s: command buffer is not recording", what);
        return false;
    }
    return true;
}

// Pipeline layout compatibility ignores push-constant ranges and requires
// identically defined descriptor set layouts for every set index.
bool pipeline_layouts_compatible(const VkPipelineLayout_T* a,
                                 const VkPipelineLayout_T* b) {
    if (a == b) return true;
    if (!a || !b) return false;
    if (a->set_layouts.size() != b->set_layouts.size()) return false;
    for (size_t i = 0; i < a->set_layouts.size(); ++i)
        if (!descriptor_set_layouts_equivalent(a->set_layouts[i],
                                               b->set_layouts[i]))
            return false;
    return true;
}

bool find_push_set_layout(const VkPipelineLayout_T* layout, uint32_t* set,
                          VkDescriptorSetLayout_T** set_layout) {
    if (!layout) return false;
    bool found = false;
    for (uint32_t s = 0; s < layout->set_layouts.size(); ++s) {
        VkDescriptorSetLayout_T* sl = layout->set_layouts[s];
        if (!sl ||
            (sl->flags &
             VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) == 0)
            continue;
        if (found) {
            ICD_ERROR("pipeline layout contains more than one push "
                      "descriptor set layout");
            return false;
        }
        found = true;
        if (set) *set = s;
        if (set_layout) *set_layout = sl;
    }
    return found;
}

bool pushed_binding_present(const PushedDescriptorSet& data,
                            const aurora::BindingSlot& b) {
    const uint32_t count = b.count ? b.count : 1;
    for (uint32_t e = 0; e < count; ++e) {
        const uint64_t key =
            (static_cast<uint64_t>(b.binding) << 32) | e;
        switch (b.kind) {
            case aurora::BindingSlot::Kind::Buffer:
            case aurora::BindingSlot::Kind::UniformBuffer:
                if (data.buffers.count(key) == 0) return false;
                break;
            case aurora::BindingSlot::Kind::SampledImage:
            case aurora::BindingSlot::Kind::StorageImage:
            case aurora::BindingSlot::Kind::InputAttachment:
            case aurora::BindingSlot::Kind::Sampler:
                if (data.images.count(key) == 0) return false;
                break;
            case aurora::BindingSlot::Kind::UniformTexelBuffer:
            case aurora::BindingSlot::Kind::StorageTexelBuffer:
                if (data.texel_buffers.count(key) == 0) return false;
                break;
            case aurora::BindingSlot::Kind::InlineUniformBlock:
                return false;
        }
    }
    return true;
}

// Validate the push descriptor set required by pipeline `p` and copy bound
// sets (including an immutable pushed snapshot when present) for the command
// being recorded.  Statically used push descriptors that were never pushed or
// were poisoned fail loudly at record time.
bool prepare_command_descriptor_sets(VkCommandBuffer_T* cb,
                                     VkPipelineBindPoint bind_point,
                                     const VkPipeline_T* p,
                                     std::vector<BoundDescriptorSet>* out,
                                     const char* what) {
    out->clear();
    if (!cb) return false;
    *out = cb->bound_sets;
    if (!p || !p->layout) return true;
    uint32_t push_set = 0;
    VkDescriptorSetLayout_T* push_layout = nullptr;
    if (!find_push_set_layout(p->layout, &push_set, &push_layout)) return true;
    const PushDescriptorBank& bank =
        bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS ? cb->push_graphics
                                                      : cb->push_compute;
    const bool usable =
        bank.active && bank.data && bank.set == push_set && bank.set_layout &&
        descriptor_set_layouts_equivalent(bank.set_layout, push_layout) &&
        pipeline_layouts_compatible(bank.pipeline_layout, p->layout);
    for (const aurora::BindingSlot& b : p->used_bindings) {
        if (b.set != push_set) continue;
        if (b.kind == aurora::BindingSlot::Kind::InlineUniformBlock) {
            ICD_ERROR("%s: push descriptor set %u cannot supply inline uniform "
                      "block binding %u", what, push_set, b.binding);
            return false;
        }
        if (!usable || !bank.data ||
            !pushed_binding_present(*bank.data, b)) {
            ICD_ERROR("%s: statically used push descriptor set %u binding %u "
                      "is poisoned/not pushed (bind a compatible pipeline "
                      "layout and call vkCmdPushDescriptorSetKHR before the "
                      "command)", what, push_set, b.binding);
            return false;
        }
    }
    if (usable) {
        out->erase(std::remove_if(out->begin(), out->end(),
                                  [&](const BoundDescriptorSet& bs) {
                                      return bs.set == push_set;
                                  }),
                   out->end());
        BoundDescriptorSet bs;
        bs.set = push_set;
        bs.pushed = bank.data;
        out->push_back(std::move(bs));
    }
    return true;
}

// G6.9g: the render pass a recording command buffer draws into.  Primary
// command buffers use the render pass begun by vkCmdBeginRenderPass while
// secondary command buffers use the render pass inherited at
// vkBeginCommandBuffer.
VkRenderPass_T* recording_render_pass(const VkCommandBuffer_T* cb) {
    return cb->active_render_pass ? cb->active_render_pass
                                  : cb->inherited_render_pass;
}

VkFramebuffer_T* recording_framebuffer(const VkCommandBuffer_T* cb) {
    return cb->active_render_pass ? cb->active_framebuffer
                                  : cb->inherited_framebuffer;
}

uint32_t recording_subpass(const VkCommandBuffer_T* cb) {
    return cb->active_render_pass ? cb->active_subpass
                                  : cb->inherited_subpass;
}

// Active subpass/dynamic-rendering view mask for multiview draw validation.
uint32_t recording_view_mask(const VkCommandBuffer_T* cb) {
    if (!cb) return 0;
    if (cb->active_dynamic_rendering) return cb->active_view_mask;
    if (cb->inherited_dynamic_rendering) return cb->inherited_view_mask;
    const VkRenderPass_T* rp = recording_render_pass(cb);
    if (!rp) return 0;
    const uint32_t subpass = recording_subpass(cb);
    if (subpass < rp->subpasses.size())
        return rp->subpasses[subpass].view_mask;
    return 0;
}

// Vulkan query render-pass scope: 0 outside a render pass instance, 1 inside
// a render-pass subpass, 2 inside dynamic rendering.
int recording_query_scope(const VkCommandBuffer_T* cb) {
    if (cb->active_render_pass || cb->inherited_render_pass) return 1;
    if (cb->active_dynamic_rendering || cb->inherited_dynamic_rendering)
        return 2;
    return 0;
}

// Commands outside the bounded secondary subset are rejected loudly at
// record time without recording anything.
bool reject_secondary_command(VkCommandBuffer cb, const char* what) {
    VkCommandBuffer_T* c = cb;
    if (c && c->is_secondary) {
        ICD_ERROR("%s: secondary command buffers support only graphics-state "
                  "binds and draws inside an inherited render pass or "
                  "dynamic-rendering inheritance, and synchronization/query/"
                  "compute-dispatch commands in a non-rendering secondary",
                  what);
        return true;
    }
    return false;
}

// Compute dispatch is part of the bounded non-rendering secondary subset
// (renderPass null, no inheritance rendering info, outside a render pass).
// Render-pass and dynamic-rendering secondaries still reject it loudly.
bool reject_non_rendering_secondary_command(VkCommandBuffer cb,
                                            const char* what) {
    VkCommandBuffer_T* c = cb;
    if (c && c->is_secondary && !c->inherited_non_rendering) {
        ICD_ERROR("%s: outside-render-pass commands in a secondary command "
                  "buffer require a non-rendering secondary (renderPass must "
                  "be VK_NULL_HANDLE and no inheritance rendering info)",
                  what);
        return true;
    }
    return false;
}

// Query-pool reset/copy commands have render-pass scope Outside.  They may
// be recorded in a primary command buffer or in a non-rendering secondary
// command buffer (executed outside a render pass), but not in a secondary
// recorded with RENDER_PASS_CONTINUE / inherited render-pass or dynamic
// rendering state.
bool reject_secondary_inside_render_pass(VkCommandBuffer cb,
                                         const char* what) {
    VkCommandBuffer_T* c = cb;
    if (c && c->is_secondary && !c->inherited_non_rendering) {
        ICD_ERROR("%s: this outside-render-pass command cannot be recorded in "
                  "a render-pass secondary command buffer", what);
        return true;
    }
    return false;
}

// Synchronization commands are the bounded command set for a non-rendering
// secondary command buffer (renderPass null, no inheritance rendering info).
// Other secondary forms still reject them loudly.
bool reject_sync_secondary_command(VkCommandBuffer cb, const char* what) {
    VkCommandBuffer_T* c = cb;
    if (c && c->is_secondary && !c->inherited_non_rendering) {
        ICD_ERROR("%s: synchronization commands in a secondary command buffer "
                  "require a non-rendering secondary (no render pass and no "
                  "inheritance rendering info)", what);
        return true;
    }
    return false;
}

// A render pass/dynamic rendering begun with secondary-only contents
// (VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS or dynamic rendering with
// only VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) accepts only
// vkCmdExecuteCommands until the render pass instance ends (apart from state
// binds which record nothing).  VK_KHR_maintenance7's mixed inline/secondary
// modes set active_inline_allowed true so inline draws are accepted alongside
// executed secondary command buffers.
bool reject_inline_in_secondary_contents(const VkCommandBuffer_T* cb,
                                          const char* what) {
    if (!cb->active_inline_allowed) {
        ICD_ERROR("%s: the active render pass or dynamic rendering was begun "
                  "with secondary-only command buffer contents; record the "
                  "draw in a secondary command buffer and execute it with "
                  "vkCmdExecuteCommands", what);
        return true;
    }
    return false;
}

// Vulkan render-pass compatibility for the bounded attachment model: two
// distinct VkRenderPass objects with identical subpass attachment references,
// formats and sample count are compatible (load/store ops, initial/final
// layouts and dependencies are irrelevant to pipeline compatibility).  This is
// required by pipeline-cache tests that create two equivalent render passes
// and bind a pipeline built with the first against the second.
bool render_passes_compatible(const RenderPassCompatData& a,
                              const RenderPassCompatData& b) {
    if (&a == &b) return true;
    if (a.attachments.size() != b.attachments.size()) return false;
    for (size_t i = 0; i < a.attachments.size(); ++i) {
        const VkAttachmentDescription& da = a.attachments[i].desc;
        const VkAttachmentDescription& db = b.attachments[i].desc;
        if (da.format != db.format || da.samples != db.samples)
            return false;
    }
    if (a.subpasses.size() != b.subpasses.size()) return false;
    const bool single_subpass = a.subpasses.size() == 1;
    auto ref_fmt_samples = [](const RenderPassCompatData& rp,
                              const VkAttachmentReference& ref,
                              VkFormat* fmt, VkSampleCountFlagBits* samples) {
        if (ref.attachment == VK_ATTACHMENT_UNUSED ||
            ref.attachment >= rp.attachments.size())
            return false;
        *fmt = rp.attachments[ref.attachment].desc.format;
        *samples = rp.attachments[ref.attachment].desc.samples;
        return true;
    };
    auto arrays_compatible = [&](const RenderPassCompatData& ra,
                                 const std::vector<VkAttachmentReference>& xa,
                                 const RenderPassCompatData& rb,
                                 const std::vector<VkAttachmentReference>& xb) {
        const size_t n = std::max(xa.size(), xb.size());
        for (size_t i = 0; i < n; ++i) {
            const bool ua = i >= xa.size() ||
                            xa[i].attachment == VK_ATTACHMENT_UNUSED;
            const bool ub = i >= xb.size() ||
                            xb[i].attachment == VK_ATTACHMENT_UNUSED;
            if (ua || ub) {
                if (ua != ub) return false;
                continue;
            }
            VkFormat fa = VK_FORMAT_UNDEFINED, fb = VK_FORMAT_UNDEFINED;
            VkSampleCountFlagBits sa = VK_SAMPLE_COUNT_1_BIT,
                                  sb = VK_SAMPLE_COUNT_1_BIT;
            if (!ref_fmt_samples(ra, xa[i], &fa, &sa) ||
                !ref_fmt_samples(rb, xb[i], &fb, &sb))
                return false;
            if (fa != fb || sa != sb) return false;
        }
        return true;
    };
    auto depth_compatible = [&](const RenderPassCompatData& ra,
                                const VkRenderSubpassDesc& xa,
                                const RenderPassCompatData& rb,
                                const VkRenderSubpassDesc& xb) {
        if (!xa.has_depth || !xb.has_depth) return !xa.has_depth && !xb.has_depth;
        VkFormat fa = VK_FORMAT_UNDEFINED, fb = VK_FORMAT_UNDEFINED;
        VkSampleCountFlagBits sa = VK_SAMPLE_COUNT_1_BIT,
                              sb = VK_SAMPLE_COUNT_1_BIT;
        if (!ref_fmt_samples(ra, xa.depth, &fa, &sa) ||
            !ref_fmt_samples(rb, xb.depth, &fb, &sb))
            return false;
        return fa == fb && sa == sb;
    };
    (void)ref_fmt_samples;
    for (size_t i = 0; i < a.subpasses.size(); ++i) {
        const VkRenderSubpassDesc& sa = a.subpasses[i];
        const VkRenderSubpassDesc& sb = b.subpasses[i];
        if (sa.view_mask != sb.view_mask) return false;
        if (sa.preserves != sb.preserves) return false;
        if (!arrays_compatible(a, sa.colors, b, sb.colors)) return false;
        if (!arrays_compatible(a, sa.inputs, b, sb.inputs)) return false;
        if (!depth_compatible(a, sa, b, sb)) return false;
        if (!single_subpass) {
            if (!arrays_compatible(a, sa.resolves, b, sb.resolves))
                return false;
            if (sa.ds_resolve.enabled != sb.ds_resolve.enabled) return false;
            if (sa.ds_resolve.enabled) {
                if (sa.ds_resolve.depth_mode != sb.ds_resolve.depth_mode ||
                    sa.ds_resolve.stencil_mode != sb.ds_resolve.stencil_mode)
                    return false;
            }
        } else {
            // Single-subpass special case: resolve attachment reference and
            // depth/stencil resolve mode compatibility requirements are
            // ignored.
            if (sa.ds_resolve.enabled && sb.ds_resolve.enabled &&
                sa.ds_resolve.attachment.attachment !=
                    sb.ds_resolve.attachment.attachment) {
                // ignored by the single-subpass exception
            }
        }
    }
    return true;
}

bool render_passes_compatible(const VkRenderPass_T* a,
                              const VkRenderPass_T* b) {
    if (a == b) return true;
    if (!a || !b) return false;
    if (!is_obj(&a->h, ObjType::RenderPass) ||
        !is_obj(&b->h, ObjType::RenderPass))
        return false;
    return render_passes_compatible(snapshot_render_pass_compat(a),
                                    snapshot_render_pass_compat(b));
}

// Both render-pass and dynamic-rendering draws require the pipeline to be
// compatible with the active attachments.  Dynamic pipelines carry the
// formats from VkPipelineRenderingCreateInfo instead of a VkRenderPass.
bool check_pipeline_matches_target(VkCommandBuffer_T* cb, VkPipeline_T* p,
                                   const char* what) {
    if (p->device != cb->device) {
        ICD_ERROR("%s: the bound pipeline belongs to a different device",
                  what);
        return false;
    }
    if (cb->active_dynamic_rendering) {
        if (!p->dynamic_rendering) {
            ICD_ERROR("%s: the bound pipeline was created with a render pass, "
                      "but dynamic rendering is active",
                      what);
            return false;
        }
        if (p->dynamic_color_formats.size() !=
            cb->active_color_formats.size()) {
            ICD_ERROR("%s: pipeline declares %zu dynamic colour attachment(s) "
                      "but the active rendering has %zu",
                      what, p->dynamic_color_formats.size(),
                      cb->active_color_formats.size());
            return false;
        }
        if (p->dynamic_view_mask != cb->active_view_mask) {
            ICD_ERROR("%s: pipeline dynamic viewMask 0x%x does not match the "
                      "active rendering viewMask 0x%x", what,
                      p->dynamic_view_mask, cb->active_view_mask);
            return false;
        }
        for (size_t i = 0; i < p->dynamic_color_formats.size(); ++i) {
            if (p->dynamic_color_formats[i] != cb->active_color_formats[i]) {
                ICD_ERROR("%s: pipeline colour format %d for attachment %zu "
                          "does not match the dynamic colour attachment format "
                          "%d",
                          what,
                          static_cast<int>(p->dynamic_color_formats[i]), i,
                          static_cast<int>(cb->active_color_formats[i]));
                return false;
            }
        }
        const VkFormat want_depth = cb->active_has_depth
                                        ? cb->active_depth_format
                                        : VK_FORMAT_UNDEFINED;
        if (p->dynamic_depth_format != want_depth) {
            ICD_ERROR("%s: pipeline depth format %d does not match the dynamic "
                      "depth attachment format %d",
                      what, static_cast<int>(p->dynamic_depth_format),
                      static_cast<int>(want_depth));
            return false;
        }
        // A combined depth format requires the pipeline to declare the same
        // stencil format even when dynamic rendering binds only
        // pDepthAttachment (the stencil aspect is simply not attached).
        const VkFormat want_stencil =
            cb->active_has_stencil
                ? cb->active_depth_format
                : ((cb->active_has_depth &&
                    is_stencil_image_format(cb->active_depth_format))
                       ? cb->active_depth_format
                       : VK_FORMAT_UNDEFINED);
        if (p->dynamic_stencil_format != want_stencil) {
            ICD_ERROR("%s: pipeline stencil format %d does not match the "
                      "dynamic stencil attachment format %d",
                      what, static_cast<int>(p->dynamic_stencil_format),
                      static_cast<int>(want_stencil));
            return false;
        }
        for (size_t i = 0; i < cb->active_color_views.size(); ++i) {
            VkImageView_T* v = cb->active_color_views[i];
            if (v && v->image &&
                v->image->info.samples != p->dynamic_samples) {
                ICD_ERROR("%s: pipeline sample count %d does not match the "
                          "dynamic colour attachment %zu sample count %d",
                          what, static_cast<int>(p->dynamic_samples), i,
                          static_cast<int>(v->image->info.samples));
                return false;
            }
        }
        if (cb->active_has_depth && cb->active_depth_view &&
            cb->active_depth_view->image &&
            cb->active_depth_view->image->info.samples != p->dynamic_samples) {
            ICD_ERROR("%s: pipeline sample count %d does not match the dynamic "
                      "depth attachment sample count %d",
                      what, static_cast<int>(p->dynamic_samples),
                      static_cast<int>(
                          cb->active_depth_view->image->info.samples));
            return false;
        }
        if (cb->active_has_stencil && cb->active_stencil_view &&
            cb->active_stencil_view->image &&
            cb->active_stencil_view->image->info.samples != p->dynamic_samples) {
            ICD_ERROR("%s: pipeline sample count %d does not match the dynamic "
                      "stencil attachment sample count %d",
                      what, static_cast<int>(p->dynamic_samples),
                      static_cast<int>(
                          cb->active_stencil_view->image->info.samples));
            return false;
        }
        return true;
    }
    if (cb->inherited_dynamic_rendering) {
        if (!p->dynamic_rendering) {
            ICD_ERROR("%s: the bound pipeline was created with a render pass, "
                      "but the secondary command buffer inherited dynamic "
                      "rendering",
                      what);
            return false;
        }
        if (p->dynamic_color_formats.size() !=
            cb->inherited_color_formats.size()) {
            ICD_ERROR("%s: pipeline declares %zu dynamic colour attachment(s) "
                      "but the inherited dynamic rendering has %zu",
                      what, p->dynamic_color_formats.size(),
                      cb->inherited_color_formats.size());
            return false;
        }
        if (p->dynamic_view_mask != cb->inherited_view_mask) {
            ICD_ERROR("%s: pipeline dynamic viewMask 0x%x does not match the "
                      "inherited dynamic rendering viewMask 0x%x", what,
                      p->dynamic_view_mask, cb->inherited_view_mask);
            return false;
        }
        for (size_t i = 0; i < p->dynamic_color_formats.size(); ++i) {
            if (p->dynamic_color_formats[i] != cb->inherited_color_formats[i]) {
                ICD_ERROR("%s: pipeline colour format %d for attachment %zu "
                          "does not match the inherited dynamic colour "
                          "attachment format %d",
                          what,
                          static_cast<int>(p->dynamic_color_formats[i]), i,
                          static_cast<int>(cb->inherited_color_formats[i]));
                return false;
            }
        }
        if (p->dynamic_depth_format != cb->inherited_depth_format) {
            ICD_ERROR("%s: pipeline depth format %d does not match the "
                      "inherited dynamic depth attachment format %d",
                      what, static_cast<int>(p->dynamic_depth_format),
                      static_cast<int>(cb->inherited_depth_format));
            return false;
        }
        if (p->dynamic_stencil_format != cb->inherited_stencil_format) {
            ICD_ERROR("%s: pipeline stencil format %d does not match the "
                      "inherited dynamic stencil attachment format %d",
                      what, static_cast<int>(p->dynamic_stencil_format),
                      static_cast<int>(cb->inherited_stencil_format));
            return false;
        }
        if (p->dynamic_samples != cb->inherited_samples) {
            ICD_ERROR("%s: pipeline sample count %d does not match the "
                      "inherited dynamic rendering sample count %d",
                      what, static_cast<int>(p->dynamic_samples),
                      static_cast<int>(cb->inherited_samples));
            return false;
        }
        return true;
    }
    VkRenderPass_T* rp = recording_render_pass(cb);
    if (p->dynamic_rendering || !rp ||
        !render_passes_compatible(p->render_pass_compat,
                                  snapshot_render_pass_compat(rp))) {
        ICD_ERROR("%s: the bound pipeline was not created for the active "
                  "render pass",
                  what);
        return false;
    }
    if (p->subpass != recording_subpass(cb)) {
        ICD_ERROR("%s: the bound pipeline was created for subpass %u but "
                  "subpass %u is active",
                  what, p->subpass, recording_subpass(cb));
        return false;
    }
    return true;
}

// P1/P2: a render area is valid when it is non-negative and fully contained
// in the target extent.  Zero-width/height areas are allowed no-ops.
bool validate_render_area(const char* what, const VkRect2D& area,
                          uint32_t width, uint32_t height) {
    if (area.offset.x < 0 || area.offset.y < 0) {
        ICD_ERROR("%s: renderArea offset (%d,%d) must be non-negative", what,
                  area.offset.x, area.offset.y);
        return false;
    }
    if (static_cast<int64_t>(area.offset.x) + area.extent.width >
            static_cast<int64_t>(width) ||
        static_cast<int64_t>(area.offset.y) + area.extent.height >
            static_cast<int64_t>(height)) {
        ICD_ERROR("%s: renderArea %dx%d+%d+%d exceeds the %ux%u attachment",
                  what, area.extent.width, area.extent.height, area.offset.x,
                  area.offset.y, width, height);
        return false;
    }
    return true;
}

// Vulkan 1.1 VkDeviceGroupRenderPassBeginInfo validation shared by render
// passes and dynamic rendering.  The single-physical-device group accepts only
// deviceMask 0x1, a deviceRenderAreaCount of 0 (use renderArea) or 1 (replace
// renderArea with pDeviceRenderAreas[0]); multi-device masks/areas reject
// loudly.  The chosen area is written to *effective_render_area.
bool resolve_device_group_render_pass_begin(
    const char* what, VkCommandBuffer_T* cb,
    const VkDeviceGroupRenderPassBeginInfo* group_begin, uint32_t width,
    uint32_t height, const VkRect2D& fallback_render_area,
    VkRect2D* effective_render_area) {
    *effective_render_area = fallback_render_area;
    if (!group_begin) return true;
    if (!device_has_device_group(cb->device)) {
        ICD_ERROR("%s: VkDeviceGroupRenderPassBeginInfo requires Vulkan 1.1 "
                  "or VK_KHR_device_group", what);
        return false;
    }
    if (!valid_device_mask(group_begin->deviceMask) ||
        (group_begin->deviceMask & ~cb->initial_device_mask) != 0) {
        ICD_ERROR("%s: deviceMask 0x%x is invalid for the single-device "
                  "group (initial mask 0x%x)", what, group_begin->deviceMask,
                  cb->initial_device_mask);
        return false;
    }
    if (group_begin->deviceRenderAreaCount != 0 &&
        group_begin->deviceRenderAreaCount != 1) {
        ICD_ERROR("%s: deviceRenderAreaCount %u is not supported by the "
                  "single-device group (expected 0 or 1)", what,
                  group_begin->deviceRenderAreaCount);
        return false;
    }
    if (group_begin->deviceRenderAreaCount == 0) return true;
    if (!group_begin->pDeviceRenderAreas) {
        ICD_ERROR("%s: null pDeviceRenderAreas with deviceRenderAreaCount 1",
                  what);
        return false;
    }
    const VkRect2D area = group_begin->pDeviceRenderAreas[0];
    if (area.extent.width == 0 || area.extent.height == 0) {
        ICD_ERROR("%s: device render area extent %ux%u must be greater than "
                  "zero", what, area.extent.width, area.extent.height);
        return false;
    }
    if (!validate_render_area(what, area, width, height)) return false;
    *effective_render_area = area;
    return true;
}

bool rect_is_full_image(const VkImage_T* img, const VkRect2D& rect) {
    return img && rect.offset.x == 0 && rect.offset.y == 0 &&
           rect.extent.width == img->info.extent.width &&
           rect.extent.height == img->info.extent.height;
}

// P5: dynamic state must be supplied before a draw when the bound pipeline
// declared that state dynamic.
bool check_dynamic_pipeline_state(const VkCommandBuffer_T* cb,
                                  const VkPipeline_T* p, const char* what) {
    if (!p || p->kind != PipelineKind::Graphics) return true;
    if (p->graphics.dynamic_viewport && !cb->has_dynamic_viewport) {
        ICD_ERROR("%s: the pipeline declares VK_DYNAMIC_STATE_VIEWPORT but "
                  "vkCmdSetViewport was not recorded", what);
        return false;
    }
    if (p->graphics.dynamic_scissor && !cb->has_dynamic_scissor) {
        ICD_ERROR("%s: the pipeline declares VK_DYNAMIC_STATE_SCISSOR but "
                  "vkCmdSetScissor was not recorded", what);
        return false;
    }
    if (p->graphics.dynamic_line_width && !cb->has_dynamic_line_width) {
        ICD_ERROR("%s: the pipeline declares VK_DYNAMIC_STATE_LINE_WIDTH but "
                  "vkCmdSetLineWidth was not recorded", what);
        return false;
    }
    if (p->graphics.dyn_blend_constants &&
        !cb->dyn_has_blend_constants) {
        ICD_ERROR("%s: the pipeline declares "
                  "VK_DYNAMIC_STATE_BLEND_CONSTANTS but "
                  "vkCmdSetBlendConstants was not recorded", what);
        return false;
    }
    return true;
}

// Copies the active render-pass or dynamic-rendering target and effective
// state into a draw command.  The execution path resolves it again through
// resolve_render_target().
void capture_draw_target(VkCommandBuffer_T* cb, Cmd* c) {
    c->render_pass = recording_render_pass(cb);
    c->framebuffer = recording_framebuffer(cb);
    c->subpass = recording_subpass(cb);
    c->dynamic_rendering =
        cb->active_dynamic_rendering || cb->inherited_dynamic_rendering;
    if (cb->active_render_pass) cb->active_render_pass_drew = true;
    if (cb->is_secondary) cb->secondary_drew = true;
    c->render_area = cb->active_render_area;
    const VkPipeline_T* p = cb->graphics_pipeline;
    if (p && p->kind == PipelineKind::Graphics) {
        c->viewport = p->graphics.dynamic_viewport
                          ? cb->active_viewport
                          : p->graphics.viewport;
        c->scissor = p->graphics.dynamic_scissor
                         ? cb->active_scissor
                         : p->graphics.scissor;
        c->line_width = p->graphics.dynamic_line_width
                            ? cb->active_line_width
                            : p->graphics.line_width;
        c->line_width_fixed = p->graphics.dynamic_line_width
                                  ? cb->active_line_width_fixed
                                  : p->graphics.line_width_fixed;
    }
    c->color_views = cb->active_color_views;
    c->color_formats = cb->active_color_formats;
    c->color_layouts = cb->active_color_layouts;
    c->color_resolve_views = cb->active_color_resolve_views;
    c->color_resolve_layouts = cb->active_color_resolve_layouts;
    c->depth_view = cb->active_depth_view;
    if (!c->dynamic_rendering) {
        if (cb->active_render_pass && cb->active_fb_views_valid) {
            c->fb_views = cb->active_fb_views;
            c->has_fb_views = true;
        } else if (VkFramebuffer_T* fb = recording_framebuffer(cb)) {
            if (!fb->imageless) {
                c->fb_views = framebuffer_view_set(fb);
                c->has_fb_views = true;
            }
        }
    }
    c->has_render_area = cb->active_render_area_valid;
    c->render_area = cb->active_render_area;
    c->has_depth = cb->active_has_depth;
    c->depth_layout = cb->active_depth_layout;
    c->stencil_view = cb->active_stencil_view;
    c->has_stencil = cb->active_has_stencil;
    c->stencil_layout = cb->active_stencil_layout;
    c->depth_format = cb->active_depth_format;
    if (c->dynamic_rendering) {
        c->view_mask = cb->active_dynamic_rendering
                           ? cb->active_view_mask
                           : cb->inherited_view_mask;
        c->layer_count = cb->active_dynamic_rendering
                             ? cb->active_layer_count
                             : 1u;
    } else if (c->render_pass && c->subpass < c->render_pass->subpasses.size()) {
        c->view_mask = c->render_pass->subpasses[c->subpass].view_mask;
        if (VkFramebuffer_T* fb = recording_framebuffer(cb))
            c->layer_count = fb->layers;
    }
}

// Batch-15 residual bounded dynamic-state snapshot: copy the pipeline's
// static state and apply the command buffer's latest vkCmdSet* values for
// the states declared dynamic at pipeline creation.  A declared dynamic
// state that was never set is rejected loudly (no silent fallback).
bool supported_topology(VkPrimitiveTopology t) {
    switch (t) {
        case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
            return true;
        default:
            return false;
    }
}

bool strip_topology(VkPrimitiveTopology t) {
    return t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
           t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ||
           t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
           t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ||
           t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
}

bool list_restart_topology(VkPrimitiveTopology t) {
    return t == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ||
           t == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
           t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST ||
           t == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
           t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
}

bool point_line_topology(VkPrimitiveTopology t) {
    return t == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ||
           t == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
           t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
           t == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
           t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
}

bool apply_dynamic_state(VkCommandBuffer_T* cb, const VkPipeline_T* p,
                         GraphicsPipelineState* gs, const char* what) {
    *gs = p->graphics;
    auto reject = [&](const std::string& msg) {
        ICD_ERROR("%s: %s", what, msg.c_str());
        return false;
    };
    if (gs->dyn_viewport || gs->dyn_viewport_count) {
        uint32_t need = 0;
        if (gs->dyn_viewport_count) {
            if (!cb->dyn_has_viewport_count)
                return reject("dynamic viewport-with-count state was not set "
                              "before draw");
            need = cb->dyn_viewport_count_value;
        } else {
            if (!cb->dyn_has_viewport)
                return reject("dynamic viewport state was not set before draw");
            need = static_cast<uint32_t>(gs->viewports.size());
        }
        if (need < 1 || need > 16)
            return reject("dynamic viewport count must be 1..16");
        if (need > 1 && (!cb->device || !cb->device->multi_viewport))
            return reject("dynamic viewport count > 1 requires the "
                          "multiViewport feature");
        if (cb->dyn_viewports.size() < need)
            return reject("dynamic viewport slot was not set before draw");
        gs->viewports.resize(need);
        for (uint32_t i = 0; i < need; ++i) {
            if (i >= cb->dyn_viewport_set.size() ||
                !cb->dyn_viewport_set[i])
                return reject("dynamic viewport slot " + std::to_string(i) +
                              " was not set before draw");
            const VkViewport& vp = cb->dyn_viewports[i];
            if (!validate_viewport_values(cb->device, vp, what, i))
                return reject("dynamic viewport has an invalid extent/depth");
            gs->viewports[i] = vp;
        }
        gs->viewport = gs->viewports[0];
    }
    if (gs->dyn_scissor || gs->dyn_scissor_count) {
        uint32_t need = 0;
        if (gs->dyn_scissor_count) {
            if (!cb->dyn_has_scissor_count)
                return reject("dynamic scissor-with-count state was not set "
                              "before draw");
            need = cb->dyn_scissor_count_value;
        } else {
            if (!cb->dyn_has_scissor)
                return reject("dynamic scissor state was not set before draw");
            need = static_cast<uint32_t>(gs->scissors.size());
        }
        if (need < 1 || need > 16)
            return reject("dynamic scissor count must be 1..16");
        if (need > 1 && (!cb->device || !cb->device->multi_viewport))
            return reject("dynamic scissor count > 1 requires the "
                          "multiViewport feature");
        if (cb->dyn_scissors.size() < need)
            return reject("dynamic scissor slot was not set before draw");
        gs->scissors.resize(need);
        for (uint32_t i = 0; i < need; ++i) {
            if (i >= cb->dyn_scissor_set.size() ||
                !cb->dyn_scissor_set[i])
                return reject("dynamic scissor slot " + std::to_string(i) +
                              " was not set before draw");
            const VkRect2D& sc = cb->dyn_scissors[i];
            if (sc.offset.x < 0 || sc.offset.y < 0 ||
                sc.extent.width == 0 || sc.extent.height == 0)
                return reject("dynamic scissor is empty or negative");
            gs->scissors[i] = sc;
        }
        gs->scissor = gs->scissors[0];
    }
    if (gs->viewports.size() != gs->scissors.size())
        return reject("effective viewport and scissor counts differ");
    if (gs->dyn_line_width) {
        if (!cb->dyn_has_line_width)
            return reject("dynamic line width was not set before draw");
        gs->line_width_fixed = cb->dyn_line_width_fixed;
        gs->line_width =
            static_cast<float>(cb->dyn_line_width_fixed) / 65536.0f;
    }
    if (gs->dyn_blend_constants) {
        if (!cb->dyn_has_blend_constants)
            return reject("dynamic blend constants state was not set before "
                          "draw");
        for (int k = 0; k < 4; ++k)
            gs->blend_constants[k] = cb->dyn_blend_constants[k];
    }
    if (gs->dyn_cull_mode) {
        if (!cb->dyn_has_cull_mode)
            return reject("dynamic cull mode was not set before draw");
        if ((cb->dyn_cull_mode &
             ~(VK_CULL_MODE_FRONT_BIT | VK_CULL_MODE_BACK_BIT)) != 0)
            return reject("dynamic cull mode is outside NONE/FRONT/BACK");
        gs->cull_mode = cb->dyn_cull_mode;
    }
    if (gs->dyn_front_face) {
        if (!cb->dyn_has_front_face)
            return reject("dynamic front face was not set before draw");
        if (cb->dyn_front_face != VK_FRONT_FACE_COUNTER_CLOCKWISE &&
            cb->dyn_front_face != VK_FRONT_FACE_CLOCKWISE)
            return reject("dynamic front face is invalid");
        gs->front_face = cb->dyn_front_face;
    }
    if (gs->dyn_depth_test) {
        if (!cb->dyn_has_depth_test)
            return reject("dynamic depth test enable was not set before draw");
        gs->depth_test_enable = cb->dyn_depth_test;
    }
    if (gs->dyn_depth_write) {
        if (!cb->dyn_has_depth_write)
            return reject("dynamic depth write enable was not set before draw");
        gs->depth_write_enable = cb->dyn_depth_write;
    }
    if (gs->dyn_depth_compare) {
        if (!cb->dyn_has_depth_compare)
            return reject("dynamic depth compare op was not set before draw");
        if (cb->dyn_depth_compare < VK_COMPARE_OP_NEVER ||
            cb->dyn_depth_compare > VK_COMPARE_OP_ALWAYS)
            return reject("dynamic depth compare op is invalid");
        gs->depth_compare_op = cb->dyn_depth_compare;
    }

    if (gs->dyn_stencil_test) {
        if (!cb->dyn_has_stencil_test)
            return reject("dynamic stencil test enable was not set before "
                          "draw");
        gs->stencil_test_enable = cb->dyn_stencil_test;
    }
    if (gs->dyn_stencil_ops) {
        if (!cb->dyn_has_stencil_ops)
            return reject("dynamic stencil op state was not set before draw");
        gs->stencil.failOp = cb->dyn_stencil_fail;
        gs->stencil.passOp = cb->dyn_stencil_pass;
        gs->stencil.depthFailOp = cb->dyn_stencil_depth_fail;
        gs->stencil.compareOp = cb->dyn_stencil_compare;
    }
    if (gs->dyn_stencil_compare_mask) {
        if (!cb->dyn_has_stencil_compare_mask_front ||
            !cb->dyn_has_stencil_compare_mask_back)
            return reject("dynamic stencil compare mask was not set before "
                          "draw");
        if (cb->dyn_stencil_compare_mask_front !=
            cb->dyn_stencil_compare_mask_back)
            return reject("dynamic stencil front/back compare masks differ "
                          "(the ROP has one shared stencil state)");
        gs->stencil.compareMask = cb->dyn_stencil_compare_mask_front;
    }
    if (gs->dyn_stencil_write_mask) {
        if (!cb->dyn_has_stencil_write_mask_front ||
            !cb->dyn_has_stencil_write_mask_back)
            return reject("dynamic stencil write mask was not set before "
                          "draw");
        if (cb->dyn_stencil_write_mask_front !=
            cb->dyn_stencil_write_mask_back)
            return reject("dynamic stencil front/back write masks differ "
                          "(the ROP has one shared stencil state)");
        gs->stencil.writeMask = cb->dyn_stencil_write_mask_front;
    }
    if (gs->dyn_stencil_reference) {
        if (!cb->dyn_has_stencil_reference_front ||
            !cb->dyn_has_stencil_reference_back)
            return reject("dynamic stencil reference was not set before "
                          "draw");
        if (cb->dyn_stencil_reference_front !=
            cb->dyn_stencil_reference_back)
            return reject("dynamic stencil front/back references differ "
                          "(the ROP has one shared stencil state)");
        gs->stencil.reference = cb->dyn_stencil_reference_front;
    }
    if (gs->dyn_depth_bounds_test) {
        if (!cb->dyn_has_depth_bounds_test)
            return reject("dynamic depth bounds test enable was not set "
                          "before draw");
        gs->depth_bounds_enable = cb->dyn_depth_bounds_test;
    }
    if (gs->dyn_depth_bounds) {
        if (!cb->dyn_has_depth_bounds)
            return reject("dynamic depth bounds values were not set before "
                          "draw");
        gs->depth_bounds_min = cb->dyn_depth_bounds_min;
        gs->depth_bounds_max = cb->dyn_depth_bounds_max;
    }
    if (gs->dyn_depth_bias_enable) {
        if (!cb->dyn_has_depth_bias_enable)
            return reject("dynamic depth bias enable was not set before "
                          "draw");
        gs->depth_bias_enable = cb->dyn_depth_bias_enable;
    }
    if (gs->dyn_depth_bias) {
        if (!cb->dyn_has_depth_bias)
            return reject("dynamic depth bias values were not set before "
                          "draw");
        gs->depth_bias_constant = cb->dyn_depth_bias_constant;
        gs->depth_bias_clamp = cb->dyn_depth_bias_clamp;
        gs->depth_bias_slope = cb->dyn_depth_bias_slope;
        gs->depth_bias_representation =
            cb->dyn_depth_bias_representation;
        gs->depth_bias_exact = cb->dyn_depth_bias_exact;
    }
    if (!gs->depth_bias_enable) {
        gs->depth_bias_constant = 0.0f;
        gs->depth_bias_clamp = 0.0f;
        gs->depth_bias_slope = 0.0f;
        gs->depth_bias_representation =
            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
        gs->depth_bias_exact = false;
    }
    if (gs->depth_bias_enable && gs->depth_bias_clamp != 0.0f &&
        (!cb->device || !cb->device->depth_bias_clamp))
        return reject("non-zero depthBiasClamp requires the depthBiasClamp "
                      "feature to be enabled");
    // ---- EDS3 / color-write-enable dynamic snapshot ----------------------
    if (gs->dyn_sample_mask) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_extended_dynamic_state3") ||
            !cb->device->eds3_sample_mask)
            return reject("dynamic sample mask requires the "
                          "VK_EXT_extended_dynamic_state3 extension and "
                          "extendedDynamicState3SampleMask feature");
        if (!cb->dyn_has_sample_mask)
            return reject("dynamic sample mask was not set before draw");
        if (cb->dyn_sample_mask_samples != gs->rasterization_samples)
            return reject("dynamic sample mask sample count differs from the "
                          "pipeline rasterizationSamples");
        uint32_t mask = cb->dyn_sample_mask;
        if (gs->rasterization_samples == VK_SAMPLE_COUNT_8_BIT)
            mask &= 0xFFu;
        else if (gs->rasterization_samples == VK_SAMPLE_COUNT_4_BIT)
            mask &= 0xFu;
        else
            mask = (mask & 1u) ? 1u : 0u;
        gs->sample_mask = mask;
    }
    if (gs->dyn_alpha_to_coverage) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_extended_dynamic_state3") ||
            !cb->device->eds3_alpha_to_coverage_enable)
            return reject("dynamic alpha-to-coverage requires the "
                          "VK_EXT_extended_dynamic_state3 extension and "
                          "extendedDynamicState3AlphaToCoverageEnable "
                          "feature");
        if (!cb->dyn_has_alpha_to_coverage)
            return reject("dynamic alpha-to-coverage enable was not set "
                          "before draw");
        gs->alpha_to_coverage = cb->dyn_alpha_to_coverage;
    }
    if (gs->dyn_alpha_to_one) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_extended_dynamic_state3") ||
            !cb->device->eds3_alpha_to_one_enable)
            return reject("dynamic alpha-to-one requires the "
                          "VK_EXT_extended_dynamic_state3 extension and "
                          "extendedDynamicState3AlphaToOneEnable feature");
        if (!cb->dyn_has_alpha_to_one)
            return reject("dynamic alpha-to-one enable was not set before "
                          "draw");
        gs->alpha_to_one = cb->dyn_alpha_to_one;
    }
    if (gs->alpha_to_coverage || gs->alpha_to_one) {
        if (gs->rasterization_samples != VK_SAMPLE_COUNT_4_BIT &&
            gs->rasterization_samples != VK_SAMPLE_COUNT_8_BIT)
            return reject("alpha-to-coverage/alpha-to-one require 4x or 8x "
                          "MSAA");
        if (gs->color_write_masks.empty())
            return reject("alpha-to-coverage/alpha-to-one require a colour "
                          "attachment");
    }
    const size_t color_attachment_count = gs->color_write_masks.size();
    if (gs->dyn_color_blend_equation) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_extended_dynamic_state3") ||
            !cb->device->eds3_color_blend_equation)
            return reject("dynamic color blend equation requires the "
                          "VK_EXT_extended_dynamic_state3 extension and "
                          "extendedDynamicState3ColorBlendEquation feature");
        if (gs->blend_attachments.size() < color_attachment_count)
            return reject("dynamic color blend equation has no static "
                          "attachment record");
        for (size_t i = 0; i < color_attachment_count; ++i) {
            if (!cb->dyn_color_blend_equation_set[i])
                return reject("dynamic color blend equation for attachment " +
                              std::to_string(i) + " was not set before draw");
            const VkColorBlendEquationEXT& eq =
                cb->dyn_color_blend_equations[i];
            if (!valid_blend_factor(eq.srcColorBlendFactor) ||
                !valid_blend_factor(eq.dstColorBlendFactor) ||
                !valid_blend_factor(eq.srcAlphaBlendFactor) ||
                !valid_blend_factor(eq.dstAlphaBlendFactor) ||
                !valid_blend_op(eq.colorBlendOp) ||
                !valid_blend_op(eq.alphaBlendOp))
                return reject("dynamic color blend equation has an invalid "
                              "factor/op enum");
            gs->blend_attachments[i].srcColorBlendFactor =
                eq.srcColorBlendFactor;
            gs->blend_attachments[i].dstColorBlendFactor =
                eq.dstColorBlendFactor;
            gs->blend_attachments[i].colorBlendOp = eq.colorBlendOp;
            gs->blend_attachments[i].srcAlphaBlendFactor =
                eq.srcAlphaBlendFactor;
            gs->blend_attachments[i].dstAlphaBlendFactor =
                eq.dstAlphaBlendFactor;
            gs->blend_attachments[i].alphaBlendOp = eq.alphaBlendOp;
        }
    }
    if (gs->dyn_color_blend_enable) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_extended_dynamic_state3") ||
            !cb->device->eds3_color_blend_enable)
            return reject("dynamic color blend enable requires the "
                          "VK_EXT_extended_dynamic_state3 extension and "
                          "extendedDynamicState3ColorBlendEnable feature");
        for (size_t i = 0; i < color_attachment_count; ++i)
            if (!cb->dyn_color_blend_enable_set[i])
                return reject("dynamic color blend enable for attachment " +
                              std::to_string(i) + " was not set before draw");
    }
    if (gs->dyn_color_blend_equation || gs->dyn_color_blend_enable) {
        if (gs->blend_attachments.size() < color_attachment_count)
            return reject("dynamic color blend state has no static attachment "
                          "record");
        gs->blend_enables.resize(color_attachment_count, false);
        gs->blend_modes.resize(color_attachment_count, 0);
        gs->blend_generic.resize(color_attachment_count, false);
        for (size_t i = 0; i < color_attachment_count; ++i) {
            VkPipelineColorBlendAttachmentState& ba =
                gs->blend_attachments[i];
            const bool enable = gs->dyn_color_blend_enable
                                    ? cb->dyn_color_blend_enables[i]
                                    : (ba.blendEnable != VK_FALSE);
            ba.blendEnable = enable ? VK_TRUE : VK_FALSE;
            gs->blend_enables[i] = enable;
            uint32_t mode = 0;
            if (enable && !rtl_blend_mode(ba, &mode)) {
                gs->blend_modes[i] = 0;
                gs->blend_generic[i] = true;
            } else {
                gs->blend_modes[i] = enable ? mode : 0;
                gs->blend_generic[i] = false;
            }
            if (enable) {
                if (!valid_blend_factor(ba.srcColorBlendFactor) ||
                    !valid_blend_factor(ba.dstColorBlendFactor) ||
                    !valid_blend_factor(ba.srcAlphaBlendFactor) ||
                    !valid_blend_factor(ba.dstAlphaBlendFactor) ||
                    !valid_blend_op(ba.colorBlendOp) ||
                    !valid_blend_op(ba.alphaBlendOp))
                    return reject("effective blend state has an invalid "
                                  "factor/op enum");
                const bool dual =
                    dual_source_blend_factor(ba.srcColorBlendFactor) ||
                    dual_source_blend_factor(ba.dstColorBlendFactor) ||
                    dual_source_blend_factor(ba.srcAlphaBlendFactor) ||
                    dual_source_blend_factor(ba.dstAlphaBlendFactor);
                if (dual) {
                    if (!cb->device || !cb->device->dual_src_blend)
                        return reject("dual-source blend factors require the "
                                      "dualSrcBlend feature");
                    if (i != 0)
                        return reject("dual-source blend factors are only "
                                      "valid on attachment 0");
                    if (!p || !p->fragment_info.has_dual_source)
                        return reject("dual-source blend factors require a "
                                      "fragment output at Location 0, Index "
                                      "1");
                }
            }
        }
        if (color_attachment_count > 0) {
            gs->blend_enable = gs->blend_enables[0];
            gs->blend_mode = gs->blend_modes[0];
        }
    }
    if (gs->dyn_color_write_mask) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_extended_dynamic_state3") ||
            !cb->device->eds3_color_write_mask)
            return reject("dynamic color write mask requires the "
                          "VK_EXT_extended_dynamic_state3 extension and "
                          "extendedDynamicState3ColorWriteMask feature");
        for (size_t i = 0; i < color_attachment_count; ++i) {
            if (!cb->dyn_color_write_mask_set[i])
                return reject("dynamic color write mask for attachment " +
                              std::to_string(i) + " was not set before draw");
            if ((cb->dyn_color_write_masks[i] & ~0xFu) != 0)
                return reject("dynamic color write mask has bits outside "
                              "R/G/B/A");
        }
    }
    if (gs->dyn_color_write_enable) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_color_write_enable") ||
            !cb->device->color_write_enable)
            return reject("dynamic color write enable requires the "
                          "VK_EXT_color_write_enable extension and "
                          "colorWriteEnable feature");
        for (size_t i = 0; i < color_attachment_count; ++i) {
            if (!cb->dyn_color_write_enable_set[i])
                return reject("dynamic color write enable for attachment " +
                              std::to_string(i) + " was not set before draw");
        }
    }
    if (gs->dyn_color_write_mask || gs->dyn_color_write_enable) {
        for (size_t i = 0; i < color_attachment_count; ++i) {
            VkColorComponentFlags base =
                gs->dyn_color_write_mask
                    ? cb->dyn_color_write_masks[i]
                    : (i < gs->blend_attachments.size()
                           ? gs->blend_attachments[i].colorWriteMask
                           : gs->color_write_masks[i]);
            if ((base & ~0xFu) != 0)
                return reject("effective color write mask has bits outside "
                              "R/G/B/A");
            const bool enable =
                gs->dyn_color_write_enable
                    ? cb->dyn_color_write_enables[i]
                    : (i < gs->color_write_enables.size()
                           ? gs->color_write_enables[i]
                           : true);
            gs->color_write_masks[i] = enable ? base : 0u;
        }
        if (color_attachment_count > 0)
            gs->color_write_mask = gs->color_write_masks[0];
    }
    if (gs->dyn_rasterizer_discard) {
        if (!cb->dyn_has_rasterizer_discard)
            return reject("dynamic rasterizer discard enable was not set "
                          "before draw");
        gs->rasterizer_discard = cb->dyn_rasterizer_discard;
    }
    if (gs->dyn_depth_clamp) {
        if (!cb->dyn_has_depth_clamp)
            return reject("dynamic depth clamp enable was not set before "
                          "draw");
        gs->depth_clamp_enable = cb->dyn_depth_clamp;
    }
    if (gs->depth_clamp_enable && (!cb->device || !cb->device->depth_clamp))
        return reject("depthClampEnable requires the depthClamp feature to "
                      "be enabled");
    if (gs->dyn_depth_clamp_range) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_depth_clamp_control") ||
            !cb->device->depth_clamp_control)
            return reject("dynamic depth clamp range requires the "
                          "VK_EXT_depth_clamp_control extension and "
                          "depthClampControl feature");
        if (gs->depth_clamp_enable) {
            if (!cb->dyn_has_depth_clamp_range)
                return reject("VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT was "
                              "declared but vkCmdSetDepthClampRangeEXT was "
                              "not recorded before draw");
            gs->depth_clamp_mode = cb->dyn_depth_clamp_mode;
            gs->depth_clamp_range = cb->dyn_depth_clamp_range;
        } else if (cb->dyn_has_depth_clamp_range) {
            gs->depth_clamp_mode = cb->dyn_depth_clamp_mode;
            gs->depth_clamp_range = cb->dyn_depth_clamp_range;
        } else {
            gs->depth_clamp_mode =
                VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT;
            gs->depth_clamp_range = VkDepthClampRangeEXT{0.0f, 1.0f};
        }
    }
    if (gs->dyn_depth_clip_enable) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_extended_dynamic_state3") ||
            !cb->device->eds3_depth_clip_enable)
            return reject("dynamic depth clip enable requires the "
                          "VK_EXT_extended_dynamic_state3 extension and "
                          "extendedDynamicState3DepthClipEnable feature");
        if (!cb->device->enabled_extensions.count(
                "VK_EXT_depth_clip_enable"))
            return reject("dynamic depth clip enable requires the "
                          "VK_EXT_depth_clip_enable extension");
        if (!cb->device->depth_clip_enable)
            return reject("dynamic depth clip enable requires the "
                          "depthClipEnable feature");
        if (!cb->dyn_has_depth_clip_enable)
            return reject("dynamic depth clip enable was not set before "
                          "draw");
        gs->depth_clip_state_present = true;
        gs->depth_clip_enable = cb->dyn_depth_clip_enable;
    }
    if (gs->dyn_negative_one_to_one) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_extended_dynamic_state3") ||
            !cb->device->eds3_depth_clip_negative_one_to_one)
            return reject("dynamic depth clip negative-one-to-one requires "
                          "the VK_EXT_extended_dynamic_state3 extension and "
                          "extendedDynamicState3DepthClipNegativeOneToOne "
                          "feature");
        if (!cb->device->enabled_extensions.count(
                "VK_EXT_depth_clip_control"))
            return reject("dynamic depth clip negative-one-to-one requires "
                          "the VK_EXT_depth_clip_control extension");
        if (!cb->device->depth_clip_control)
            return reject("dynamic depth clip negative-one-to-one requires "
                          "the depthClipControl feature");
        if (!cb->dyn_has_depth_clip_negative_one_to_one)
            return reject("dynamic depth clip negative-one-to-one was not "
                          "set before draw");
        gs->negative_one_to_one =
            cb->dyn_depth_clip_negative_one_to_one;
    }
    // VK_EXT_discard_rectangles: resolve static/dynamic rectangle enable,
    // mode and per-index rectangle values.  When both
    // VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT and
    // VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT are declared,
    // discardRectangleCount is ignored and all maxDiscardRectangles slots
    // are operational (Vulkan spec v2 dynamic-state rules); otherwise the
    // pipeline's discardRectangleCount bounds the active rectangle set.
    {
        const bool ext_enabled =
            cb->device &&
            cb->device->enabled_extensions.count(
                "VK_EXT_discard_rectangles") != 0;
        const aurora_icd::ExtensionEntry* dre =
            find_device_extension("VK_EXT_discard_rectangles");
        const bool ext_v2 = dre && dre->spec_version >= 2;
        VkDiscardRectangleModeEXT mode =
            gs->static_discard_rectangle_mode;
        if (gs->dyn_discard_rectangle_mode) {
            if (!ext_enabled || !ext_v2)
                return reject("dynamic discard rectangle mode requires the "
                              "VK_EXT_discard_rectangles extension spec "
                              "version 2");
            if (!cb->dyn_has_discard_rectangle_mode)
                return reject("VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT "
                              "was declared but "
                              "vkCmdSetDiscardRectangleModeEXT was not "
                              "recorded before draw "
                              "(VUID-vkCmdDraw-None-07881)");
            if (cb->dyn_discard_rectangle_mode !=
                    VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT &&
                cb->dyn_discard_rectangle_mode !=
                    VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT)
                return reject("dynamic discard rectangle mode is invalid");
            mode = cb->dyn_discard_rectangle_mode;
        }
        bool enabled = gs->has_discard_rectangle_state &&
                       gs->static_discard_rectangle_count > 0;
        if (gs->dyn_discard_rectangle_enable) {
            if (!ext_enabled || !ext_v2)
                return reject("dynamic discard rectangle enable requires "
                              "the VK_EXT_discard_rectangles extension spec "
                              "version 2");
            if (!cb->dyn_has_discard_rectangle_enable)
                return reject("VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT "
                              "was declared but "
                              "vkCmdSetDiscardRectangleEnableEXT was not "
                              "recorded before draw "
                              "(VUID-vkCmdDraw-None-07880)");
            if (cb->dyn_discard_rectangle_enable != VK_FALSE &&
                cb->dyn_discard_rectangle_enable != VK_TRUE)
                return reject("dynamic discard rectangle enable must be a "
                              "boolean value");
            enabled = cb->dyn_discard_rectangle_enable == VK_TRUE;
        }
        const uint32_t declared =
            gs->has_discard_rectangle_state
                ? gs->static_discard_rectangle_count
                : 0u;
        const uint32_t effective_count =
            (gs->dyn_discard_rectangles &&
             gs->dyn_discard_rectangle_enable)
                ? kMaxDiscardRectangles
                : declared;
        std::vector<VkRect2D> active_rects;
        if (gs->dyn_discard_rectangles) {
            if (!ext_enabled)
                return reject("dynamic discard rectangle state requires the "
                              "VK_EXT_discard_rectangles extension to be "
                              "enabled");
            uint32_t required = 0;
            if (gs->has_discard_rectangle_state) {
                required = (gs->dyn_discard_rectangle_enable && enabled)
                               ? kMaxDiscardRectangles
                               : declared;
            } else if (gs->dyn_discard_rectangle_enable && enabled) {
                required = kMaxDiscardRectangles;
            }
            for (uint32_t i = 0; i < required; ++i) {
                if (i >= cb->dyn_discard_rectangle_set.size() ||
                    !cb->dyn_discard_rectangle_set[i])
                    return reject(
                        "VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT was declared "
                        "but vkCmdSetDiscardRectangleEXT was not recorded "
                        "for discard rectangle index " +
                        std::to_string(i) + " before draw "
                        "(VUID-vkCmdDraw-None-07751)");
            }
            if (enabled && effective_count > 0) {
                active_rects.reserve(effective_count);
                for (uint32_t i = 0; i < effective_count; ++i)
                    active_rects.push_back(
                        i < cb->dyn_discard_rectangles.size()
                            ? cb->dyn_discard_rectangles[i]
                            : VkRect2D{});
            }
        } else if (enabled) {
            active_rects = gs->static_discard_rectangles;
        }
        gs->discard_rectangle_mode = mode;
        gs->discard_rectangles = std::move(active_rects);
        gs->discard_rectangles_active =
            enabled && !gs->discard_rectangles.empty();
    }
    // VK_EXT_depth_clip_enable: an explicit static or dynamic depth clip
    // state controls depth clipping; without one, depthClampEnable disables
    // depth clipping as in core Vulkan.  Both backends consume the effective
    // depth_clamp flag (clipping skipped and depth clamped to [0,1]).
    {
        gs->depth_clamp_requested = gs->depth_clamp_enable;
        const bool clip_enabled = gs->depth_clip_state_present
                                      ? gs->depth_clip_enable
                                      : !gs->depth_clamp_enable;
        gs->depth_clamp_enable = !clip_enabled;
    }
    if (gs->dyn_polygon_mode) {
        if (!cb->dyn_has_polygon_mode)
            return reject("dynamic polygon mode was not set before draw");
        if (cb->dyn_polygon_mode != VK_POLYGON_MODE_FILL &&
            cb->dyn_polygon_mode != VK_POLYGON_MODE_LINE &&
            cb->dyn_polygon_mode != VK_POLYGON_MODE_POINT)
            return reject("dynamic polygon mode is invalid");
        if (cb->dyn_polygon_mode != VK_POLYGON_MODE_FILL &&
            (!cb->device || !cb->device->fill_mode_non_solid))
            return reject("non-fill polygon mode requires the "
                          "fillModeNonSolid feature to be enabled");
        gs->polygon_mode = cb->dyn_polygon_mode;
    }
    if (gs->dyn_logic_op) {
        if (!cb->dyn_has_logic_op)
            return reject("dynamic logic op was not set before draw");
        if (cb->dyn_logic_op < VK_LOGIC_OP_CLEAR ||
            cb->dyn_logic_op > VK_LOGIC_OP_SET)
            return reject("dynamic logic op is invalid");
        gs->logic_op = cb->dyn_logic_op;
    }
    if (gs->dyn_logic_op_enable) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_extended_dynamic_state3") ||
            !cb->device->eds3_logic_op_enable)
            return reject("dynamic logic op enable requires the "
                          "VK_EXT_extended_dynamic_state3 extension and "
                          "extendedDynamicState3LogicOpEnable feature");
        if (!cb->dyn_has_logic_op_enable)
            return reject("dynamic logic op enable was not set before draw");
        gs->logic_op_enable = cb->dyn_logic_op_enable;
    }
    if (gs->logic_op_enable) {
        if (!cb->device || !cb->device->logic_op)
            return reject("logicOpEnable requires the logicOp feature to be "
                          "enabled");
        for (bool enabled : gs->blend_enables)
            if (enabled)
                return reject("logicOpEnable requires every attachment "
                              "blendEnable to be VK_FALSE");
    }
    if (gs->dyn_provoking_vertex_mode) {
        if (!cb->dyn_has_provoking_vertex_mode)
            return reject("dynamic provoking vertex mode was not set before "
                          "draw");
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_extended_dynamic_state3") ||
            !cb->device->eds3_provoking_vertex_mode)
            return reject("dynamic provoking vertex mode requires the "
                          "VK_EXT_extended_dynamic_state3 extension and "
                          "extendedDynamicState3ProvokingVertexMode feature");
        if (cb->dyn_provoking_vertex_mode !=
                VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT &&
            cb->dyn_provoking_vertex_mode !=
                VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)
            return reject("dynamic provoking vertex mode is invalid");
        if (cb->dyn_provoking_vertex_mode ==
                VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT &&
            !cb->device->provoking_vertex_last)
            return reject("dynamic LAST_VERTEX provoking vertex mode "
                          "requires the provokingVertexLast feature");
        gs->provoking_last =
            cb->dyn_provoking_vertex_mode ==
            VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
    }
    // Bounded RGBA32F/SFLOAT float blending is validated and staged by
    // execute_rtl_draw at submit (1x factors 0..14, no MSAA float blend, no
    // dual-source float factors, no RGBA32F logicOp); recording does not
    // blanket-reject these formats.
    if (gs->polygon_mode != VK_POLYGON_MODE_FILL) {
        if (gs->rasterization_samples != VK_SAMPLE_COUNT_1_BIT)
            return reject("non-fill polygon mode supports 1x only");
        if (p && p->fragment_info.has_derivatives)
            return reject("non-fill polygon mode does not support fragment "
                          "derivatives");
    }
    if (gs->dyn_topology) {
        if (!cb->dyn_has_topology)
            return reject("dynamic primitive topology was not set before "
                          "draw");
        if (!supported_topology(cb->dyn_topology))
            return reject("dynamic primitive topology is outside the "
                          "supported list/strip/fan/point/line/adjacency set");
        gs->topology = cb->dyn_topology;
    }
    if (gs->dyn_primitive_restart) {
        if (!cb->dyn_has_primitive_restart)
            return reject("dynamic primitive restart enable was not set "
                          "before draw");
        gs->primitive_restart = cb->dyn_primitive_restart;
    }
    if (gs->primitive_restart && !strip_topology(gs->topology)) {
        if (!list_restart_topology(gs->topology))
            return reject("primitive restart requires a strip or supported "
                          "list topology");
        if (!cb->device || !cb->device->primitive_topology_list_restart)
            return reject("primitive restart on list topologies requires the "
                          "primitiveTopologyListRestart feature from "
                          "VK_EXT_primitive_topology_list_restart");
    }
    if (gs->dyn_vertex_input) {
        if (!cb->device ||
            !cb->device->enabled_extensions.count(
                "VK_EXT_vertex_input_dynamic_state") ||
            !cb->device->vertex_input_dynamic_state)
            return reject("dynamic vertex input state requires the "
                          "VK_EXT_vertex_input_dynamic_state extension and "
                          "vertexInputDynamicState feature");
        if (!cb->dyn_has_vertex_input)
            return reject("dynamic vertex input state was not set before "
                          "draw");
        gs->bindings = cb->dyn_vertex_bindings;
        gs->attributes = cb->dyn_vertex_attributes;
        gs->divisors = cb->dyn_vertex_divisors;
        std::set<uint32_t> binding_ids;
        for (const VkVertexInputBindingDescription& bd : gs->bindings) {
            if (!binding_ids.insert(bd.binding).second)
                return reject("dynamic vertex input has duplicate binding " +
                              std::to_string(bd.binding));
            if ((bd.inputRate != VK_VERTEX_INPUT_RATE_VERTEX &&
                 bd.inputRate != VK_VERTEX_INPUT_RATE_INSTANCE) ||
                bd.stride > 2048u ||
                (bd.stride == 0 &&
                 bd.inputRate != VK_VERTEX_INPUT_RATE_INSTANCE &&
                 !(cb->device && cb->device->legacy_vertex_attributes)))
                return reject("dynamic vertex binding " +
                              std::to_string(bd.binding) +
                              " has an invalid rate/stride");
        }
        std::set<uint32_t> attribute_locations;
        for (const VkVertexInputAttributeDescription& ad : gs->attributes) {
            if (ad.location >= 16u ||
                !attribute_locations.insert(ad.location).second)
                return reject("dynamic vertex attribute location " +
                              std::to_string(ad.location) +
                              " is invalid or duplicated");
            if (binding_ids.find(ad.binding) == binding_ids.end())
                return reject("dynamic vertex attribute location " +
                              std::to_string(ad.location) +
                              " refers to missing binding " +
                              std::to_string(ad.binding));
            if (vertex_format_components(ad.format) == 0)
                return reject("dynamic vertex attribute location " +
                              std::to_string(ad.location) +
                              " has an unsupported format");
            if (ad.offset > 2047u)
                return reject("dynamic vertex attribute location " +
                              std::to_string(ad.location) +
                              " offset exceeds 2047");
        }
        if (p) {
            for (const VkVertexInputAttributeDescription& ad :
                 gs->attributes) {
                const aurora::StageVarying* input = nullptr;
                for (const aurora::StageVarying& sv :
                     p->vertex_info.vertex_inputs)
                    if (sv.location == ad.location) {
                        input = &sv;
                        break;
                    }
                if (!input) continue;
                const bool legacy =
                    cb->device && cb->device->legacy_vertex_attributes;
                if (!vertex_format_numeric_matches_shader_input(
                        ad.format, input->scalar) &&
                    !legacy) {
                    return reject(
                        "dynamic vertex attribute location " +
                        std::to_string(ad.location) +
                        " format numeric type does not match the vertex "
                        "shader input numeric type "
                        "(VUID-vkCmdDraw-Input-08734)");
                }
            }
            for (uint32_t loc : p->vertex_info.input_locations) {
                bool found = false;
                for (const VkVertexInputAttributeDescription& ad :
                     gs->attributes)
                    if (ad.location == loc) found = true;
                if (!found)
                    return reject("vertex shader input location " +
                                  std::to_string(loc) +
                                  " has no dynamic vertex attribute");
            }
        }
    }
    if (gs->dyn_vertex_stride) {
        if (!cb->dyn_has_vertex_strides)
            return reject("dynamic vertex binding stride was not set before "
                          "draw");
        for (VkVertexInputBindingDescription& bd : gs->bindings) {
            auto it = cb->dyn_vertex_strides.find(bd.binding);
            if (it == cb->dyn_vertex_strides.end())
                return reject("dynamic vertex stride missing for binding " +
                              std::to_string(bd.binding));
            const uint32_t stride = it->second;
            if (stride == 0 || stride > 2048)
                return reject("dynamic vertex stride for binding " +
                              std::to_string(bd.binding) +
                              " is outside 1..2048");
            for (const VkVertexInputAttributeDescription& ad :
                 gs->attributes) {
                if (ad.binding != bd.binding) continue;
                const uint32_t comps = vertex_format_components(ad.format);
                if (comps == 0 ||
                    static_cast<uint64_t>(ad.offset) + comps * 4ull > stride)
                    return reject("dynamic vertex stride for binding " +
                                  std::to_string(bd.binding) +
                                  " is overrun by attribute " +
                                  std::to_string(ad.location));
            }
            bd.stride = stride;
        }
    }
    if (gs->depth_bounds_enable &&
        (!std::isfinite(gs->depth_bounds_min) ||
         !std::isfinite(gs->depth_bounds_max) ||
         gs->depth_bounds_min > gs->depth_bounds_max ||
         (!depth_range_unrestricted_enabled(cb->device) &&
          (gs->depth_bounds_min < 0.0f || gs->depth_bounds_max > 1.0f))))
        return reject("effective depth bounds must be finite with min <= max"
                      " (and in [0,1] without "
                      "VK_EXT_depth_range_unrestricted)");
    if (gs->depth_test_enable &&
        (gs->depth_compare_op < VK_COMPARE_OP_NEVER ||
         gs->depth_compare_op > VK_COMPARE_OP_ALWAYS))
        return reject("effective depth compare op is invalid");
    if (gs->stencil_test_enable) {
        const VkStencilOpState& st = gs->stencil;
        if (st.compareOp < VK_COMPARE_OP_NEVER ||
            st.compareOp > VK_COMPARE_OP_ALWAYS ||
            st.failOp > VK_STENCIL_OP_DECREMENT_AND_WRAP ||
            st.passOp > VK_STENCIL_OP_DECREMENT_AND_WRAP ||
            st.depthFailOp > VK_STENCIL_OP_DECREMENT_AND_WRAP)
            return reject("effective stencil compare/op state is invalid");
    }
    const bool non_triangle = point_line_topology(gs->topology);
    if (non_triangle && gs->cull_mode != VK_CULL_MODE_NONE)
        return reject("dynamic cull mode does not apply to point/line "
                      "topologies");
    if (non_triangle && gs->rasterization_samples != VK_SAMPLE_COUNT_1_BIT)
        return reject("point/line rasterization supports 1x only");
    if (gs->depth_bias_enable &&
        (!std::isfinite(gs->depth_bias_constant) ||
         !std::isfinite(gs->depth_bias_clamp) ||
         !std::isfinite(gs->depth_bias_slope) ||
         gs->depth_bias_clamp < 0.0f))
        return reject("effective depth bias must be finite with a "
                      "non-negative clamp");
    if (gs->depth_bias_enable && gs->depth_bias_slope != 0.0f &&
        non_triangle)
        return reject("non-zero depthBiasSlopeFactor is bounded to triangle "
                      "topology; point/line primitives support constant "
                      "depth bias only");
    return true;
}

bool validate_vertex_fetch_rules(VkCommandBuffer_T* cb, const Cmd& c,
                                 const char* what) {
    if (!cb || !cb->device || !c.pipeline) return true;
    const VkPipeline_T* p = c.pipeline;
    const bool legacy = cb->device->legacy_vertex_attributes;
    bool need_indices = false;
    for (const VkVertexInputAttributeDescription& ad : c.graphics.attributes) {
        const uint32_t align =
            vertex_format_required_alignment(ad.format, legacy);
        if (align <= 1) continue;
        const VkVertexInputBindingDescription* bd = nullptr;
        for (const VkVertexInputBindingDescription& cand :
             c.graphics.bindings)
            if (cand.binding == ad.binding) {
                bd = &cand;
                break;
            }
        if (!bd) continue;
        if (bd->inputRate == VK_VERTEX_INPUT_RATE_VERTEX && c.indexed &&
            bd->stride % align != 0) {
            need_indices = true;
            break;
        }
    }
    std::vector<uint32_t> raw_indices;
    bool indices_loaded = false;
    bool indices_ok = false;
    auto load_indices = [&]() -> bool {
        if (indices_loaded) return indices_ok;
        indices_loaded = true;
        std::string err;
        indices_ok = read_draw_indices(cb->device, c, &raw_indices, &err) ==
                     VK_SUCCESS;
        return indices_ok;
    };
    if (need_indices && !load_indices()) {
        // Invalid index buffer/range wording is reported by the existing
        // execution-time validation; do not preempt it here.
        return true;
    }
    uint32_t restart_value = 0;
    const bool has_restart =
        c.indexed && c.graphics.primitive_restart &&
        index_restart_value(c.index_type, &restart_value);

    auto alignment_ok = [](uint64_t base, uint64_t stride, uint32_t align,
                           uint64_t first_elem, uint64_t elem_count) -> bool {
        if (elem_count == 0) return true;
        if (align <= 1) return true;
        if (stride % align == 0) return base % align == 0;
        // The address residue repeats with a period no larger than align.
        const uint64_t checks =
            std::min<uint64_t>(elem_count, static_cast<uint64_t>(align));
        for (uint64_t i = 0; i < checks; ++i)
            if ((base + (first_elem + i) * stride) % align != 0) return false;
        return true;
    };
    auto report_misaligned = [&](const VkVertexInputAttributeDescription& ad,
                                 uint64_t address, uint32_t align) -> bool {
        const char* api = c.indexed ? "vkCmdDrawIndexed" : "vkCmdDraw";
        const char* vuid = vertex_format_is_packed(ad.format)
                               ? "format-10389"
                               : "format-10390";
        ICD_ERROR("%s: vertex attribute location %u binding %u format %d "
                  "attribAddress 0x%llx is not %u-byte aligned "
                  "(VUID-%s-%s); enable legacyVertexAttributes for "
                  "unaligned non-64-bit vertex fetches",
                  what, ad.location, ad.binding,
                  static_cast<int>(ad.format),
                  static_cast<unsigned long long>(address), align, api, vuid);
        return false;
    };
    for (const VkVertexInputAttributeDescription& ad :
         c.graphics.attributes) {
        const uint32_t align =
            vertex_format_required_alignment(ad.format, legacy);
        if (align <= 1) continue;
        const aurora::StageVarying* input = nullptr;
        for (const aurora::StageVarying& sv : p->vertex_info.vertex_inputs) {
            if (sv.location == ad.location) {
                input = &sv;
                break;
            }
        }
        if (!input) continue;  // VUID applies to statically used inputs.
        const VkVertexInputBindingDescription* bd = nullptr;
        for (const VkVertexInputBindingDescription& cand :
             c.graphics.bindings)
            if (cand.binding == ad.binding) {
                bd = &cand;
                break;
            }
        if (!bd) continue;
        auto vit = c.vertex_buffers.find(ad.binding);
        if (vit == c.vertex_buffers.end()) continue;
        VkBuffer_T* buf = vit->second.first;
        if (!buf || !is_obj(&buf->h, ObjType::Buffer) || !buf->bound)
            continue;
        const uint64_t base =
            buf->device_address + vit->second.second + ad.offset;
        if (bd->inputRate == VK_VERTEX_INPUT_RATE_VERTEX) {
            if (!c.indexed) {
                if (!alignment_ok(base, bd->stride, align, c.first_vertex,
                                  c.vertex_count)) {
                    // Report the concrete failing vertex address.
                    uint64_t bad = base + static_cast<uint64_t>(c.first_vertex) *
                                              bd->stride;
                    if (bd->stride % align != 0) {
                        const uint64_t checks = std::min<uint64_t>(
                            c.vertex_count, static_cast<uint64_t>(align));
                        for (uint64_t i = 0; i < checks; ++i) {
                            const uint64_t a =
                                base + (static_cast<uint64_t>(c.first_vertex) +
                                        i) *
                                           bd->stride;
                            if (a % align != 0) {
                                bad = a;
                                break;
                            }
                        }
                    }
                    return report_misaligned(ad, bad, align);
                }
                continue;
            }
            // Indexed draw: validate each referenced vertex index.  When
            // stride is already aligned to the required alignment every
            // vertex address has the same residue as the base.  Otherwise
            // the primitive-restart marker (not fetched) is skipped.
            if (bd->stride % align == 0) {
                if (base % align != 0)
                    return report_misaligned(ad, base, align);
                continue;
            }
            bool skipped_invalid = false;
            bool failed = false;
            uint64_t bad = 0;
            for (uint32_t raw : raw_indices) {
                if (has_restart && raw == restart_value) continue;
                const int64_t eff =
                    static_cast<int64_t>(c.vertex_offset) +
                    static_cast<int64_t>(raw);
                if (eff < 0 || eff > static_cast<int64_t>(0xFFFFFFFFu)) {
                    skipped_invalid = true;
                    break;
                }
                const uint64_t address =
                    base + static_cast<uint64_t>(eff) * bd->stride;
                if (address % align != 0) {
                    failed = true;
                    bad = address;
                    break;
                }
            }
            if (skipped_invalid) continue;
            if (failed) return report_misaligned(ad, bad, align);
        } else if (bd->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE) {
            uint32_t divisor = 0;
            auto dit = c.graphics.divisors.find(ad.binding);
            if (dit != c.graphics.divisors.end()) divisor = dit->second;
            uint64_t first_elem = static_cast<uint64_t>(c.first_instance);
            uint64_t elems = 1;
            if (divisor != 0)
                elems = (static_cast<uint64_t>(c.instance_count) - 1u) /
                            divisor +
                        1u;
            if (!alignment_ok(base, bd->stride, align, first_elem, elems)) {
                uint64_t bad = base + first_elem * bd->stride;
                if (bd->stride % align != 0) {
                    const uint64_t checks = std::min<uint64_t>(
                        elems, static_cast<uint64_t>(align));
                    for (uint64_t i = 0; i < checks; ++i) {
                        const uint64_t a =
                            base + (first_elem + i) * bd->stride;
                        if (a % align != 0) {
                            bad = a;
                            break;
                        }
                    }
                }
                return report_misaligned(ad, bad, align);
            }
        }
    }
    return true;
}

// Record-time checks shared by vkCmdDraw*Indirect.  The argument contents are
// not readable yet (Vulkan requires execution-time reads); only the buffer,
// offset, stride, range and count bound are checked here.
bool validate_indirect_buffer(VkBuffer_T* b, const char* what) {
    if (!b || !is_obj(&b->h, ObjType::Buffer)) {
        ICD_ERROR("%s: invalid indirect buffer", what);
        return false;
    }
    if (!b->bound) {
        ICD_ERROR("%s: the indirect buffer is not bound to device memory", what);
        return false;
    }
    if (!(b->usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)) {
        ICD_ERROR("%s: the buffer was not created with "
                  "VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT",
                  what);
        return false;
    }
    return true;
}

bool validate_indirect_struct_range(VkBuffer_T* b, uint64_t offset,
                                    uint32_t count, uint32_t stride,
                                    uint64_t struct_bytes, const char* what) {
    if (!validate_indirect_buffer(b, what)) return false;
    if (offset % 4 != 0) {
        ICD_ERROR("%s: offset %llu is not 4-byte aligned", what,
                  static_cast<unsigned long long>(offset));
        return false;
    }
    // Vulkan constrains stride only when more than one structure is read.
    if (count > 1) {
        if (stride % 4 != 0) {
            ICD_ERROR("%s: stride %u is not a multiple of 4", what, stride);
            return false;
        }
        if (stride < struct_bytes) {
            ICD_ERROR("%s: stride %u is smaller than the %llu-byte argument "
                      "structure for drawCount=%u",
                      what, stride,
                      static_cast<unsigned long long>(struct_bytes), count);
            return false;
        }
    }
    if (count == 0) return true;
    const uint64_t bytes =
        static_cast<uint64_t>(count - 1) * stride + struct_bytes;
    if (offset > b->size || bytes > b->size - offset) {
        ICD_ERROR("%s: argument range [%llu, +%llu) is outside the %llu-byte "
                  "buffer",
                  what, static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(bytes),
                  static_cast<unsigned long long>(b->size));
        return false;
    }
    return true;
}

bool validate_indirect_count_buffer(VkBuffer_T* b, uint64_t offset,
                                    uint32_t max_draw_count, const char* what) {
    if (!validate_indirect_buffer(b, what)) return false;
    if (offset % 4 != 0) {
        ICD_ERROR("%s: count-buffer offset %llu is not 4-byte aligned", what,
                  static_cast<unsigned long long>(offset));
        return false;
    }
    if (max_draw_count > kMaxDrawIndirectCount) {
        ICD_ERROR("%s: maxDrawCount %u exceeds maxDrawIndirectCount %u", what,
                  max_draw_count, kMaxDrawIndirectCount);
        return false;
    }
    if (offset > b->size || sizeof(uint32_t) > b->size - offset) {
        ICD_ERROR("%s: count-buffer range [%llu, +4) is outside the %llu-byte "
                  "buffer",
                  what, static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(b->size));
        return false;
    }
    return true;
}

// Captures the same pipeline/target/vertex state as vkCmdDraw.
bool prepare_indirect_draw(VkCommandBuffer_T* cb, const char* what, Cmd* c) {
    if (reject_inline_in_secondary_contents(cb, what)) return false;
    if (!recording_render_pass(cb) && !cb->active_dynamic_rendering &&
        !cb->inherited_dynamic_rendering) {
        ICD_ERROR("%s: no render pass or dynamic rendering is active", what);
        return false;
    }
    if (!cb->graphics_pipeline || cb->graphics_pipeline->kind != PipelineKind::Graphics) {
        ICD_ERROR("%s: no graphics pipeline is bound", what);
        return false;
    }
    if (!check_pipeline_matches_target(cb, cb->graphics_pipeline, what)) return false;
    if (!check_dynamic_pipeline_state(cb, cb->graphics_pipeline, what)) return false;
    c->kind = Cmd::Kind::Draw;
    c->pipeline = cb->graphics_pipeline;
    if (!apply_dynamic_state(cb, cb->graphics_pipeline, &c->graphics, what))
        return false;
    c->has_graphics_snapshot = true;
    capture_draw_target(cb, c);
    if (!prepare_command_descriptor_sets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                         cb->graphics_pipeline, &c->sets,
                                         what))
        return false;
    std::memcpy(c->push, cb->push, sizeof c->push);
    c->vertex_buffers = cb->vertex_buffers;
    c->vertex_buffer_sizes = cb->vertex_buffer_sizes;
    return true;
}

// ---------------------------------------------------------------------------
// Copy / blit / resolve command validation (Vulkan 1.0 + copy_commands2)
// ---------------------------------------------------------------------------

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    *out = a + b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    *out = a * b;
    return true;
}

// A non-null pNext chain on a copy command or region would request a copy
// transform or another unadvertised extension structure.  Only the identity
// path (no pNext) is implemented, so any chain is rejected loudly instead of
// being ignored.
bool validate_copy_pnext(const void* pnext, const char* what) {
    if (!pnext) return true;
    ICD_ERROR("%s: non-null pNext chains are not supported (copy transform "
              "and extension pNext structures must be NULL)", what);
    return false;
}

bool validate_copy_struct_type(VkStructureType actual,
                               VkStructureType expected, const char* what,
                               uint32_t index) {
    if (actual == expected) return true;
    ICD_ERROR("%s: region %u has sType %d, expected %d", what, index,
              static_cast<int>(actual), static_cast<int>(expected));
    return false;
}

// Linear-image formats have a single plane; depth/stencil attachment formats
// accept only their present aspect(s) (combined D24S8/D32S8 accept DEPTH,
// STENCIL or both where the API permits, while buffer<->image copies require
// a single aspect).  D16 shadow-sampled/transfer images use the colour aspect.
bool image_copy_aspect_valid(const VkImage_T* image, VkImageAspectFlags aspect) {
    if (!image || aspect == 0) return false;
    if (is_ycbcr_planar_format(image->info.format)) {
        return aspect == VK_IMAGE_ASPECT_PLANE_0_BIT ||
               aspect == VK_IMAGE_ASPECT_PLANE_1_BIT ||
               (is_ycbcr_3plane_format(image->info.format) &&
                aspect == VK_IMAGE_ASPECT_PLANE_2_BIT);
    }
    if (is_depth_image_format(image->info.format)) {
        if (image->info.format == VK_FORMAT_D16_UNORM &&
            !image_uses_depth_aspect(image))
            return aspect == VK_IMAGE_ASPECT_COLOR_BIT ||
                   aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
        const VkImageAspectFlags allowed = image_allowed_aspect_mask(image);
        return (aspect & ~allowed) == 0;
    }
    return aspect == VK_IMAGE_ASPECT_COLOR_BIT;
}

// Buffer<->image copies of depth/stencil formats select exactly one aspect
// and copy that aspect's tightly packed element layout: 4-byte depth (low 24
// bits for D24S8/X8_D24, IEEE float for D32/D32S8) or 1-byte stencil.
bool depth_copy_aspect_layout(VkFormat fmt, VkImageAspectFlags aspect,
                              uint32_t* copy_bpp) {
    if (!is_depth_image_format(fmt)) {
        *copy_bpp = format_bytes_per_pixel(fmt);
        return true;
    }
    if (aspect == 0 || (aspect & (aspect - 1)) != 0) return false;
    if (fmt == VK_FORMAT_D16_UNORM) {
        if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT ||
            aspect == VK_IMAGE_ASPECT_COLOR_BIT) {
            *copy_bpp = 2;
            return true;
        }
        return false;
    }
    if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT &&
        format_has_depth_aspect(fmt)) {
        *copy_bpp = 4;
        return true;
    }
    if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT &&
        format_has_stencil_aspect(fmt)) {
        *copy_bpp = 1;
        return true;
    }
    return false;
}


bool spans_overlap(const ImageRectSpan& a, const ImageRectSpan& b) {
    return a.mip == b.mip && a.plane == b.plane &&
           (a.aspect_mask & b.aspect_mask) != 0 &&
           a.layer0 < b.layer1 && b.layer0 < a.layer1 &&
           a.z0 < b.z1 && b.z0 < a.z1 && a.x0 < b.x1 && b.x0 < a.x1 &&
           a.y0 < b.y1 && b.y0 < a.y1;
}

bool buffer_ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
    return a0 < b1 && b0 < a1;
}

bool image_copy_side_valid(const VkImage_T* image,
                           const VkImageSubresourceLayers& sub,
                           const VkOffset3D& offset,
                           const VkExtent3D& extent, const char* what,
                           uint32_t index, const char* side,
                           ImageRectSpan* span,
                           bool allow_2d_depth_extent) {
    const uint32_t mips = image->info.mipLevels ? image->info.mipLevels : 1;
    const uint32_t layers = image_array_layers(image);
    const uint32_t mip = sub.mipLevel;
    const bool volume = image->info.imageType == VK_IMAGE_TYPE_3D;
    if (!image_copy_aspect_valid(image, sub.aspectMask)) {
        ICD_ERROR("%s: region %u %s aspect 0x%x is not valid for format %d "
                  "(single-plane image; depth images use DEPTH, others COLOR)",
                  what, index, side, static_cast<unsigned>(sub.aspectMask),
                  static_cast<int>(image->info.format));
        return false;
    }
    if (mip >= mips) {
        ICD_ERROR("%s: region %u %s mip %u is outside 0..%u", what, index,
                  side, mip, mips - 1);
        return false;
    }
    if (sub.layerCount == 0) {
        ICD_ERROR("%s: region %u %s layerCount is 0", what, index, side);
        return false;
    }
    if (offset.x < 0 || offset.y < 0 || offset.z < 0) {
        ICD_ERROR("%s: region %u %s negative image offset (%d,%d,%d)", what,
                  index, side, offset.x, offset.y, offset.z);
        return false;
    }
    if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
        ICD_ERROR("%s: region %u %s has a zero image extent", what, index,
                  side);
        return false;
    }
    const uint32_t mip_w = image_mip_width(image, mip);
    const uint32_t mip_h = image_mip_height(image, mip);
    const uint32_t mip_d = image_mip_depth(image, mip);
    if (volume) {
        if (sub.baseArrayLayer != 0 || sub.layerCount != 1) {
            ICD_ERROR("%s: region %u %s 3D images require baseArrayLayer=0 "
                      "and layerCount=1", what, index, side);
            return false;
        }
        if (static_cast<uint64_t>(offset.z) + extent.depth > mip_d) {
            ICD_ERROR("%s: region %u %s z range %d..%llu is outside mip %u "
                      "depth %u", what, index, side, offset.z,
                      static_cast<unsigned long long>(
                          static_cast<uint64_t>(offset.z) + extent.depth),
                      mip, mip_d);
            return false;
        }
    } else {
        if (offset.z != 0 ||
            (!allow_2d_depth_extent && extent.depth != 1)) {
            ICD_ERROR("%s: region %u %s 2D images require imageOffset.z=0 and "
                      "imageExtent.depth=1", what, index, side);
            return false;
        }
        if (sub.baseArrayLayer >= layers ||
            sub.layerCount > layers - sub.baseArrayLayer) {
            ICD_ERROR("%s: region %u %s layer range %u+%u is outside %u "
                      "layer(s)", what, index, side, sub.baseArrayLayer,
                      sub.layerCount, layers);
            return false;
        }
    }
    if (static_cast<uint64_t>(offset.x) + extent.width > mip_w ||
        static_cast<uint64_t>(offset.y) + extent.height > mip_h) {
        ICD_ERROR("%s: region %u %s extent %ux%u at (%d,%d) is outside mip %u "
                  "(%ux%u)", what, index, side, extent.width, extent.height,
                  offset.x, offset.y, mip, mip_w, mip_h);
        return false;
    }
    if (is_compressed_image_format(image->info.format)) {
        // Batch 14 X1: BC1..BC5 and standard-footprint ASTC both support
        // 2D-slice compressed volumes (the block grid repeats per z slice).
        uint32_t bw = 4, bh = 4;
        compressed_block_dims(image->info.format, &bw, &bh);
        // G6.6r.2/G6.6r.5 bounded compressed partial copies (BC1..BC5 and
        // ASTC): block-aligned offsets and extents that are either a whole
        // number of blocks or end at the mip edge (padded edge blocks).
        if (offset.x % static_cast<int>(bw) != 0 ||
            offset.y % static_cast<int>(bh) != 0) {
            ICD_ERROR("%s: region %u %s compressed offset (%d,%d) must be "
                      "block-aligned (%ux%u)", what, index, side, offset.x,
                      offset.y, bw, bh);
            return false;
        }
        if ((extent.width % bw != 0 &&
             static_cast<uint64_t>(offset.x) + extent.width != mip_w) ||
            (extent.height % bh != 0 &&
             static_cast<uint64_t>(offset.y) + extent.height != mip_h)) {
            ICD_ERROR("%s: region %u %s compressed extent %ux%u is not a "
                      "multiple of the %ux%u block and does not end at the "
                      "mip edge", what, index, side, extent.width,
                      extent.height, bw, bh);
            return false;
        }
    }
    span->mip = mip;
    span->aspect_mask = sub.aspectMask;
    if (volume) {
        span->layer0 = 0;
        span->layer1 = 1;
        span->z0 = offset.z;
        span->z1 = static_cast<int64_t>(offset.z) + extent.depth;
    } else {
        span->layer0 = sub.baseArrayLayer;
        span->layer1 = sub.baseArrayLayer + sub.layerCount;
        span->z0 = 0;
        span->z1 = 1;
    }
    span->x0 = offset.x;
    span->y0 = offset.y;
    span->x1 = static_cast<int64_t>(offset.x) + extent.width;
    span->y1 = static_cast<int64_t>(offset.y) + extent.height;
    return true;
}

bool record_buffer_copy(VkCommandBuffer_T* cb, VkBuffer_T* src, VkBuffer_T* dst,
                        const std::vector<VkBufferCopy>& regions,
                        const char* what) {
    if (!src || !dst || !is_obj(&src->h, ObjType::Buffer) ||
        !is_obj(&dst->h, ObjType::Buffer)) {
        ICD_ERROR("%s: invalid source or destination buffer", what);
        return false;
    }
    if (!src->bound || !dst->bound) {
        ICD_ERROR("%s: source or destination buffer is not bound to memory",
                  what);
        return false;
    }
    if (!(src->usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
        !(dst->usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        ICD_ERROR("%s: source needs TRANSFER_SRC and destination needs "
                  "TRANSFER_DST usage", what);
        return false;
    }
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const VkBufferCopy& r = regions[i];
        if (!buffer_range_ok(src, r.srcOffset, r.size) ||
            !buffer_range_ok(dst, r.dstOffset, r.size)) {
            ICD_ERROR("%s: region %u [%llu,+%llu) -> [%llu,+%llu) is out of "
                      "bounds (src %llu, dst %llu bytes)", what, i,
                      static_cast<unsigned long long>(r.srcOffset),
                      static_cast<unsigned long long>(r.size),
                      static_cast<unsigned long long>(r.dstOffset),
                      static_cast<unsigned long long>(r.size),
                      static_cast<unsigned long long>(src->size),
                      static_cast<unsigned long long>(dst->size));
            return false;
        }
    }
    // Destination ranges may not overlap each other; a same-buffer copy may
    // not have any source range overlap a destination range.
    for (uint32_t i = 0; i < regions.size(); ++i) {
        if (regions[i].size == 0) continue;
        for (uint32_t j = i + 1; j < regions.size(); ++j) {
            if (regions[j].size == 0) continue;
            if (buffer_ranges_overlap(regions[i].dstOffset,
                                      regions[i].dstOffset + regions[i].size,
                                      regions[j].dstOffset,
                                      regions[j].dstOffset + regions[j].size)) {
                ICD_ERROR("%s: destination regions %u and %u overlap in the "
                          "destination buffer", what, i, j);
                return false;
            }
            if (src == dst &&
                buffer_ranges_overlap(regions[i].srcOffset,
                                      regions[i].srcOffset + regions[i].size,
                                      regions[j].srcOffset,
                                      regions[j].srcOffset +
                                          regions[j].size)) {
                ICD_ERROR("%s: source regions %u and %u overlap in a "
                          "same-buffer copy", what, i, j);
                return false;
            }
        }
        if (src == dst) {
            for (uint32_t j = 0; j < regions.size(); ++j) {
                if (regions[j].size == 0) continue;
                if (buffer_ranges_overlap(regions[i].srcOffset,
                                          regions[i].srcOffset +
                                              regions[i].size,
                                          regions[j].dstOffset,
                                          regions[j].dstOffset +
                                              regions[j].size)) {
                    ICD_ERROR("%s: source region %u overlaps destination "
                              "region %u in the same buffer", what, i, j);
                    return false;
                }
            }
        }
    }
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const VkBufferCopy& r = regions[i];
        if (r.size == 0) continue;
        Cmd c;
        c.kind = Cmd::Kind::CopyBuffer;
        c.src = src;
        c.dst = dst;
        c.src_offset = r.srcOffset;
        c.dst_offset = r.dstOffset;
        c.size = r.size;
        if (!validate_protected_record(cb, c, what)) return false;
        cb->cmds.push_back(std::move(c));
    }
    return true;
}

// VK_KHR_maintenance5: resolve VK_REMAINING_ARRAY_LAYERS in a
// VkImageSubresourceLayers copy-side range against the image's arrayLayers.
// When the feature is disabled the sentinel is rejected loudly
// (VUID-VkImageSubresourceLayers-layerCount-09243).
bool resolve_copy_subresource_layers(const VkDevice_T* dev,
                                     const VkImage_T* image,
                                     VkImageSubresourceLayers* sub,
                                     const char* what, uint32_t index,
                                     const char* side) {
    if (!sub || sub->layerCount != VK_REMAINING_ARRAY_LAYERS) return true;
    if (!maintenance5_feature_enabled(dev)) {
        ICD_ERROR("%s: region %u %s layerCount VK_REMAINING_ARRAY_LAYERS "
                  "requires the VK_KHR_maintenance5 extension and maintenance5 "
                  "feature (VUID-VkImageSubresourceLayers-layerCount-09243)",
                  what, index, side);
        return false;
    }
    const uint32_t layers = image_array_layers(image);
    sub->layerCount = sub->baseArrayLayer < layers
                          ? layers - sub->baseArrayLayer
                          : 0u;
    return true;
}

bool record_buffer_image_copy(VkCommandBuffer_T* cb, VkImage_T* image,
                              VkBuffer_T* buffer, VkImageLayout layout,
                              bool image_to_buffer,
                              const std::vector<VkBufferImageCopy>&
                                  input_regions,
                              const char* what) {
    if (!image || !is_obj(&image->h, ObjType::Image) || !image->bound ||
        !buffer || !is_obj(&buffer->h, ObjType::Buffer) || !buffer->bound) {
        ICD_ERROR("%s: invalid or unbound image/buffer", what);
        return false;
    }
    std::vector<VkBufferImageCopy> regions = input_regions;
    for (uint32_t i = 0; i < regions.size(); ++i) {
        if (!resolve_copy_subresource_layers(cb->device, image,
                                             &regions[i].imageSubresource,
                                             what, i, "image"))
            return false;
    }
    if (!(buffer->usage & (image_to_buffer ? VK_BUFFER_USAGE_TRANSFER_DST_BIT
                                           : VK_BUFFER_USAGE_TRANSFER_SRC_BIT))) {
        ICD_ERROR("%s: buffer was not created with %s", what,
                  image_to_buffer ? "VK_BUFFER_USAGE_TRANSFER_DST_BIT"
                                  : "VK_BUFFER_USAGE_TRANSFER_SRC_BIT");
        return false;
    }
    if (image_sample_count(image) != 1) {
        ICD_ERROR("%s: multisampled images cannot be copied directly; use a "
                  "resolve", what);
        return false;
    }
    const VkImageLayout want_layout =
        image_to_buffer ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                        : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    if (layout != want_layout && layout != VK_IMAGE_LAYOUT_GENERAL) {
        ICD_ERROR("%s: image layout %d must be %s or GENERAL", what,
                  static_cast<int>(layout),
                  image_to_buffer ? "TRANSFER_SRC_OPTIMAL"
                                  : "TRANSFER_DST_OPTIMAL");
        return false;
    }
    const VkImageUsageFlags want_usage =
        image_to_buffer ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                        : VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!image->has_separate_stencil_usage &&
        !(image->info.usage & want_usage)) {
        ICD_ERROR("%s: image was not created with %s", what,
                  image_to_buffer ? "VK_IMAGE_USAGE_TRANSFER_SRC_BIT"
                                  : "VK_IMAGE_USAGE_TRANSFER_DST_BIT");
        return false;
    }
    if (regions.empty()) {
        ICD_ERROR("%s: null or empty region list", what);
        return false;
    }
    const VkFormat fmt = image->info.format;
    const uint32_t mips = image->info.mipLevels ? image->info.mipLevels : 1;
    const uint32_t layers = image_array_layers(image);
    const bool volume = image->info.imageType == VK_IMAGE_TYPE_3D;
    const bool compressed = is_compressed_image_format(fmt);
    const bool astc_compressed = is_astc_image_format(fmt);
    const bool ycbcr_copy = is_ycbcr_planar_format(fmt);
    const uint32_t bpp = format_bytes_per_pixel(fmt);
    const uint32_t block_bytes =
        compressed ? compressed_block_bytes(fmt) : bpp;
    uint32_t block_w = 4, block_h = 4;
    if (compressed) compressed_block_dims(fmt, &block_w, &block_h);
    struct BufferImageSpan {
        ImageRectSpan image;
        uint64_t b0 = 0;
        uint64_t b1 = 0;
    };
    std::vector<BufferImageSpan> spans;
    spans.reserve(regions.size());
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const VkBufferImageCopy& r = regions[i];
        const uint32_t mip = r.imageSubresource.mipLevel;
        if (ycbcr_copy &&
            r.imageSubresource.aspectMask != VK_IMAGE_ASPECT_PLANE_0_BIT &&
            r.imageSubresource.aspectMask != VK_IMAGE_ASPECT_PLANE_1_BIT &&
            !(is_ycbcr_3plane_format(fmt) &&
              r.imageSubresource.aspectMask == VK_IMAGE_ASPECT_PLANE_2_BIT)) {
            ICD_ERROR("%s: region %u multi-planar image aspect 0x%x must be "
                      "one PLANE_0/PLANE_1 (or PLANE_2 for 3-plane) aspect "
                      "bit", what, i,
                      static_cast<unsigned>(r.imageSubresource.aspectMask));
            return false;
        }
        if (!ycbcr_copy &&
            !image_copy_aspect_valid(image, r.imageSubresource.aspectMask)) {
            ICD_ERROR("%s: region %u aspect 0x%x is not valid for format %d "
                      "(single-plane image; depth images use DEPTH, others "
                      "COLOR)", what, i,
                      static_cast<unsigned>(r.imageSubresource.aspectMask),
                      static_cast<int>(fmt));
            return false;
        }
        const uint32_t copy_plane =
            !ycbcr_copy
                ? 0u
                : (r.imageSubresource.aspectMask ==
                           VK_IMAGE_ASPECT_PLANE_1_BIT
                       ? 1u
                       : (r.imageSubresource.aspectMask ==
                                  VK_IMAGE_ASPECT_PLANE_2_BIT
                              ? 2u
                              : 0u));
        uint32_t copy_bpp = ycbcr_copy
            ? ycbcr_plane_bytes_per_pixel(fmt, copy_plane)
            : bpp;
        if (!ycbcr_copy &&
            !depth_copy_aspect_layout(fmt, r.imageSubresource.aspectMask,
                                      &copy_bpp)) {
            ICD_ERROR("%s: region %u aspect 0x%x must select one present "
                      "aspect for format %d", what, i,
                      static_cast<unsigned>(r.imageSubresource.aspectMask),
                      static_cast<int>(fmt));
            return false;
        }
        if (image->has_separate_stencil_usage) {
            const VkImageUsageFlags region_usage =
                image_aspect_usage(image, r.imageSubresource.aspectMask);
            if (!(region_usage & want_usage)) {
                ICD_ERROR("%s: region %u aspect 0x%x usage 0x%x does not "
                          "include %s",
                          what, i,
                          static_cast<unsigned>(
                              r.imageSubresource.aspectMask),
                          static_cast<unsigned>(region_usage),
                          image_to_buffer
                              ? "VK_IMAGE_USAGE_TRANSFER_SRC_BIT"
                              : "VK_IMAGE_USAGE_TRANSFER_DST_BIT");
                return false;
            }
        }
        if (mip >= mips) {
            ICD_ERROR("%s: region %u mip %u is outside 0..%u", what, i, mip,
                      mips - 1);
            return false;
        }
        if (r.imageSubresource.layerCount == 0) {
            ICD_ERROR("%s: region %u layerCount is 0", what, i);
            return false;
        }
        if (r.imageOffset.x < 0 || r.imageOffset.y < 0 ||
            r.imageOffset.z < 0) {
            ICD_ERROR("%s: region %u negative image offset (%d,%d,%d)", what,
                      i, r.imageOffset.x, r.imageOffset.y, r.imageOffset.z);
            return false;
        }
        if (r.imageExtent.width == 0 || r.imageExtent.height == 0 ||
            r.imageExtent.depth == 0) {
            ICD_ERROR("%s: region %u has a zero image extent", what, i);
            return false;
        }
        const uint32_t mip_w =
            ycbcr_copy
                ? ycbcr_plane_width(fmt, copy_plane,
                                    image->info.extent.width)
                : image_mip_width(image, mip);
        const uint32_t mip_h =
            ycbcr_copy
                ? ycbcr_plane_height(fmt, copy_plane,
                                     image->info.extent.height)
                : image_mip_height(image, mip);
        const uint32_t mip_d = image_mip_depth(image, mip);
        if (ycbcr_copy && mip != 0) {
            ICD_ERROR("%s: region %u YCbCr images have one mip level", what,
                      i);
            return false;
        }
        if (ycbcr_copy && volume) {
            ICD_ERROR("%s: region %u YCbCr images are 2D only", what, i);
            return false;
        }
        if (volume) {
            if (r.imageSubresource.baseArrayLayer != 0 ||
                r.imageSubresource.layerCount != 1) {
                ICD_ERROR("%s: region %u 3D images require baseArrayLayer=0 "
                          "and layerCount=1", what, i);
                return false;
            }
            if (static_cast<uint64_t>(r.imageOffset.z) +
                    r.imageExtent.depth > mip_d) {
                ICD_ERROR("%s: region %u z range %d depth %u is outside mip %u "
                          "depth %u", what, i, r.imageOffset.z,
                          r.imageExtent.depth, mip, mip_d);
                return false;
            }
        } else {
            if (r.imageOffset.z != 0 || r.imageExtent.depth != 1) {
                ICD_ERROR("%s: region %u 1D/2D images require imageOffset.z=0 and "
                          "imageExtent.depth=1", what, i);
                return false;
            }
            if (r.imageSubresource.baseArrayLayer >= layers ||
                r.imageSubresource.layerCount >
                    layers - r.imageSubresource.baseArrayLayer) {
                ICD_ERROR("%s: region %u layer range %u+%u is outside %u "
                          "layer(s)", what, i,
                          r.imageSubresource.baseArrayLayer,
                          r.imageSubresource.layerCount, layers);
                return false;
            }
        }
        if (static_cast<uint64_t>(r.imageOffset.x) + r.imageExtent.width >
                mip_w ||
            static_cast<uint64_t>(r.imageOffset.y) + r.imageExtent.height >
                mip_h) {
            ICD_ERROR("%s: region %u extent %ux%u at (%d,%d) is outside mip %u "
                      "(%ux%u)", what, i, r.imageExtent.width,
                      r.imageExtent.height, r.imageOffset.x, r.imageOffset.y,
                      mip, mip_w, mip_h);
            return false;
        }
        if (compressed) {
            (void)astc_compressed;
            // G6.6r.2/G6.6r.4/G6.6r.5/Batch14 X1 bounded compressed partial copies
            // (BC1..BC5 and ASTC): block-aligned offsets, extents multiple of
            // the block or ending at the mip edge, optional block-aligned
            // padded row/height.  Standard 2D ASTC volumes may also upload
            // arbitrary z-slice ranges (imageOffset.z/imageExtent.depth).
            if (r.imageOffset.x % static_cast<int>(block_w) != 0 ||
                r.imageOffset.y % static_cast<int>(block_h) != 0) {
                ICD_ERROR("%s: region %u compressed partial copy offset "
                          "(%d,%d) must be block-aligned (%ux%u)", what, i,
                          r.imageOffset.x, r.imageOffset.y, block_w, block_h);
                return false;
            }
            if ((r.imageExtent.width % block_w != 0 &&
                 static_cast<uint64_t>(r.imageOffset.x) +
                         r.imageExtent.width != mip_w) ||
                (r.imageExtent.height % block_h != 0 &&
                 static_cast<uint64_t>(r.imageOffset.y) +
                         r.imageExtent.height != mip_h)) {
                ICD_ERROR("%s: region %u compressed partial extent %ux%u is "
                          "not a multiple of the %ux%u block and does not "
                          "end at the mip edge", what, i,
                          r.imageExtent.width, r.imageExtent.height,
                          block_w, block_h);
                return false;
            }
            if ((r.bufferRowLength != 0 &&
                 (r.bufferRowLength % block_w != 0 ||
                  r.bufferRowLength < r.imageExtent.width)) ||
                (r.bufferImageHeight != 0 &&
                 (r.bufferImageHeight % block_h != 0 ||
                  r.bufferImageHeight < r.imageExtent.height))) {
                ICD_ERROR("%s: region %u compressed bufferRowLength=%u / "
                          "bufferImageHeight=%u must be 0 or block-aligned "
                          "and >= the extent", what, i, r.bufferRowLength,
                          r.bufferImageHeight);
                return false;
            }
        } else {
            if (r.bufferRowLength != 0 &&
                r.bufferRowLength < r.imageExtent.width) {
                ICD_ERROR("%s: region %u bufferRowLength %u is smaller than "
                          "the extent width %u", what, i, r.bufferRowLength,
                          r.imageExtent.width);
                return false;
            }
            if (r.bufferImageHeight != 0 &&
                r.bufferImageHeight < r.imageExtent.height) {
                ICD_ERROR("%s: region %u bufferImageHeight %u is smaller than "
                          "the extent height %u", what, i,
                          r.bufferImageHeight, r.imageExtent.height);
                return false;
            }
        }
        const uint32_t region_block_bytes =
            compressed ? block_bytes : copy_bpp;
        if (region_block_bytes > 1 &&
            (r.bufferOffset % region_block_bytes) != 0) {
            ICD_ERROR("%s: region %u bufferOffset %llu is not a multiple of "
                      "the %u-byte texel block", what, i,
                      static_cast<unsigned long long>(r.bufferOffset),
                      region_block_bytes);
            return false;
        }
        const uint64_t row_bytes =
            compressed ? format_row_bytes(fmt, r.imageExtent.width)
                       : static_cast<uint64_t>(r.imageExtent.width) * copy_bpp;
        const uint64_t row_stride =
            compressed
                ? (r.bufferRowLength != 0
                       ? static_cast<uint64_t>(r.bufferRowLength / block_w) *
                             block_bytes
                       : row_bytes)
                : static_cast<uint64_t>(r.bufferRowLength
                                            ? r.bufferRowLength
                                            : r.imageExtent.width) *
                      copy_bpp;
        const uint64_t rows =
            compressed ? format_row_count(fmt, r.imageExtent.height)
                       : static_cast<uint64_t>(r.imageExtent.height);
        const uint64_t slice_rows =
            compressed
                ? (r.bufferImageHeight != 0
                       ? static_cast<uint64_t>(r.bufferImageHeight / block_h)
                       : rows)
                : static_cast<uint64_t>(r.bufferImageHeight
                                            ? r.bufferImageHeight
                                            : r.imageExtent.height);
        uint64_t slice_stride = 0;
        if (!checked_mul_u64(row_stride, slice_rows, &slice_stride)) {
            ICD_ERROR("%s: region %u buffer slice stride overflows", what, i);
            return false;
        }
        const uint64_t slices =
            volume ? static_cast<uint64_t>(r.imageExtent.depth)
                   : static_cast<uint64_t>(r.imageSubresource.layerCount);
        uint64_t last_slice = 0, last_row = 0, footprint = 0;
        if (!checked_mul_u64(slices - 1, slice_stride, &last_slice) ||
            !checked_mul_u64(rows - 1, row_stride, &last_row) ||
            !checked_add_u64(last_slice, last_row, &footprint) ||
            !checked_add_u64(footprint, row_bytes, &footprint) ||
            r.bufferOffset > buffer->size ||
            footprint > buffer->size - r.bufferOffset) {
            ICD_ERROR("%s: region %u (with %llu slice(s)) overruns the "
                      "%llu-byte buffer at offset %llu", what, i,
                      static_cast<unsigned long long>(slices),
                      static_cast<unsigned long long>(buffer->size),
                      static_cast<unsigned long long>(r.bufferOffset));
            return false;
        }
        BufferImageSpan sp;
        sp.image.mip = mip;
        sp.image.plane = copy_plane;
        sp.image.aspect_mask = r.imageSubresource.aspectMask;
        if (volume) {
            sp.image.layer0 = 0;
            sp.image.layer1 = 1;
            sp.image.z0 = r.imageOffset.z;
            sp.image.z1 =
                static_cast<int64_t>(r.imageOffset.z) + r.imageExtent.depth;
        } else {
            sp.image.layer0 = r.imageSubresource.baseArrayLayer;
            sp.image.layer1 = r.imageSubresource.baseArrayLayer +
                              r.imageSubresource.layerCount;
            sp.image.z0 = 0;
            sp.image.z1 = 1;
        }
        sp.image.x0 = r.imageOffset.x;
        sp.image.y0 = r.imageOffset.y;
        sp.image.x1 =
            static_cast<int64_t>(r.imageOffset.x) + r.imageExtent.width;
        sp.image.y1 =
            static_cast<int64_t>(r.imageOffset.y) + r.imageExtent.height;
        sp.b0 = r.bufferOffset;
        sp.b1 = r.bufferOffset + footprint;
        for (uint32_t j = 0; j < spans.size(); ++j) {
            // Only the destination side has a non-overlap rule: image->buffer
            // regions write the buffer (source image rectangles may overlap),
            // while buffer->image regions write the image (source buffer
            // ranges may be shared).  Overlapping writes stay rejected.
            if (image_to_buffer &&
                buffer_ranges_overlap(sp.b0, sp.b1, spans[j].b0,
                                      spans[j].b1)) {
                ICD_ERROR("%s: region %u destination buffer range overlaps "
                          "region %u", what, i, j);
                return false;
            }
            if (!image_to_buffer &&
                spans_overlap(sp.image, spans[j].image)) {
                ICD_ERROR("%s: region %u destination image subresource "
                          "overlaps region %u", what, i, j);
                return false;
            }
        }
        spans.push_back(sp);
    }
    Cmd c;
    c.kind = image_to_buffer ? Cmd::Kind::CopyImageToBuffer
                             : Cmd::Kind::CopyBufferToImage;
    c.image = image;
    c.image_buffer = buffer;
    c.regions = regions;
    c.image_layout = layout;
    if (!validate_protected_record(cb, c, what)) return false;
    cb->cmds.push_back(std::move(c));
    return true;
}

// Two uncompressed colour/depth images with the same texel block size are
// size-compatible for vkCmdCopyImage (raw texel-block copies): for example
// RGBA8_UNORM/BGRA8_UNORM/R32_UINT/R16G16_* are all 4-byte color formats.
// Texel block extent of a colour format (1x1 for uncompressed formats).
void image_copy_block_extent(VkFormat format, uint32_t* bw, uint32_t* bh) {
    if (!is_compressed_image_format(format)) {
        *bw = 1;
        *bh = 1;
        return;
    }
    compressed_block_dims(format, bw, bh);
}

bool image_copy_formats_compatible(const VkImage_T* src,
                                   const VkImage_T* dst) {
    const VkFormat sf = src->info.format;
    const VkFormat df = dst->info.format;
    if (sf == df) return true;
    // Depth/stencil formats are compatible only with themselves; never copy a
    // depth/stencil format through a same-size colour format or across
    // distinct depth/stencil formats.
    if (is_depth_image_format(src->info.format) ||
        is_depth_image_format(dst->info.format))
        return false;
    const bool src_compressed = is_compressed_image_format(src->info.format);
    const bool dst_compressed = is_compressed_image_format(dst->info.format);
    const uint32_t src_block = format_texel_block_bytes(src->info.format);
    const uint32_t dst_block = format_texel_block_bytes(dst->info.format);
    if (src_block == 0 || src_block != dst_block) return false;
    if (src_compressed || dst_compressed) {
        // Compressed/compressed copies additionally require the same texel
        // block extent (VUID-vkCmdCopyImage-srcImage-09247), while
        // compressed/uncompressed copies are size-compatible by matching
        // block byte size with size-adjusted destination coordinates.
        if (src_compressed && dst_compressed) {
            uint32_t sbw = 0, sbh = 0, sbz = 0;
            uint32_t dbw = 0, dbh = 0, dbz = 0;
            format_texel_block_extent(src->info.format, &sbw, &sbh, &sbz);
            format_texel_block_extent(dst->info.format, &dbw, &dbh, &dbz);
            if (sbw != dbw || sbh != dbh || sbz != dbz) return false;
        }
        return true;
    }
    if (image_uses_depth_aspect(src) != image_uses_depth_aspect(dst))
        return false;
    return src_block == dst_block;
}

bool record_copy_image(VkCommandBuffer_T* cb, VkImage_T* src,
                       VkImageLayout src_layout, VkImage_T* dst,
                       VkImageLayout dst_layout,
                       const std::vector<ImageCopyRegion>& input_regions,
                       const char* what) {
    if (!src || !is_obj(&src->h, ObjType::Image) || !src->bound || !dst ||
        !is_obj(&dst->h, ObjType::Image) || !dst->bound) {
        ICD_ERROR("%s: invalid or unbound source/destination image", what);
        return false;
    }
    std::vector<ImageCopyRegion> regions = input_regions;
    for (uint32_t i = 0; i < regions.size(); ++i) {
        if (!resolve_copy_subresource_layers(
                cb->device, src, &regions[i].src_subresource, what, i,
                "source") ||
            !resolve_copy_subresource_layers(
                cb->device, dst, &regions[i].dst_subresource, what, i,
                "destination"))
            return false;
    }
    const uint32_t copy_samples = image_sample_count(src);
    if (copy_samples != image_sample_count(dst)) {
        ICD_ERROR("%s: source and destination sample counts differ (%u vs %u)",
                  what, copy_samples, image_sample_count(dst));
        return false;
    }
    if (copy_samples != 1) {
        if (!is_color_attachment_format(src->info.format) ||
            image_uses_depth_aspect(src) ||
            is_compressed_image_format(src->info.format)) {
            ICD_ERROR("%s: multisampled image copy is supported only between "
                      "matching uncompressed colour-attachment images", what);
            return false;
        }
    }
    if ((src_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
         src_layout != VK_IMAGE_LAYOUT_GENERAL) ||
        (dst_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
         dst_layout != VK_IMAGE_LAYOUT_GENERAL)) {
        ICD_ERROR("%s: source layout must be TRANSFER_SRC_OPTIMAL/GENERAL and "
                  "destination layout TRANSFER_DST_OPTIMAL/GENERAL", what);
        return false;
    }
    if ((!src->has_separate_stencil_usage &&
         !(src->info.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) ||
        (!dst->has_separate_stencil_usage &&
         !(dst->info.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT))) {
        ICD_ERROR("%s: source needs TRANSFER_SRC and destination needs "
                  "TRANSFER_DST usage", what);
        return false;
    }
    if (is_ycbcr_planar_format(src->info.format) ||
        is_ycbcr_planar_format(dst->info.format)) {
        if (regions.empty()) {
            ICD_ERROR("%s: null or empty region list", what);
            return false;
        }
        std::vector<ImageRectSpan> src_spans, dst_spans;
        for (uint32_t i = 0; i < regions.size(); ++i) {
            const ImageCopyRegion& r = regions[i];
            const YcbcrCopySide ss =
                ycbcr_copy_side(src, r.src_subresource);
            const YcbcrCopySide ds =
                ycbcr_copy_side(dst, r.dst_subresource);
            if (!ss.ok || !ds.ok || ss.bpp != ds.bpp ||
                ss.layer_count != ds.layer_count ||
                r.extent.depth != 1) {
                ICD_ERROR("%s: region %u multi-planar copy requires PLANE_0/"
                          "PLANE_1 aspects (or PLANE_2 for 3-plane, or "
                          "compatible R8/R8G8/R10X6/R10X6G10X6/R12X4/"
                          "R12X4G12X4/R16/R16G16 single-plane endpoints) with "
                          "matching plane byte size, matching layerCount and "
                          "depth=1", what, i);
                return false;
            }
            if (r.src_offset.z != 0 || r.dst_offset.z != 0 ||
                r.src_offset.x < 0 || r.src_offset.y < 0 ||
                r.dst_offset.x < 0 || r.dst_offset.y < 0 ||
                r.extent.width == 0 || r.extent.height == 0 ||
                static_cast<uint64_t>(r.src_offset.x) + r.extent.width >
                    ss.width ||
                static_cast<uint64_t>(r.src_offset.y) + r.extent.height >
                    ss.height ||
                static_cast<uint64_t>(r.dst_offset.x) + r.extent.width >
                    ds.width ||
                static_cast<uint64_t>(r.dst_offset.y) + r.extent.height >
                    ds.height) {
                ICD_ERROR("%s: region %u multi-planar copy extent/offset is "
                          "outside the selected plane bounds", what, i);
                return false;
            }
            ImageRectSpan a{}, b{};
            a.plane = ss.plane;
            b.plane = ds.plane;
            a.layer0 = ss.base_layer;
            a.layer1 = ss.base_layer + ss.layer_count;
            b.layer0 = ds.base_layer;
            b.layer1 = ds.base_layer + ds.layer_count;
            a.z0 = 0; a.z1 = 1;
            b.z0 = 0; b.z1 = 1;
            a.x0 = r.src_offset.x; a.y0 = r.src_offset.y;
            a.x1 = a.x0 + r.extent.width; a.y1 = a.y0 + r.extent.height;
            b.x0 = r.dst_offset.x; b.y0 = r.dst_offset.y;
            b.x1 = b.x0 + r.extent.width; b.y1 = b.y0 + r.extent.height;
            for (const auto& prior : dst_spans)
                if (spans_overlap(b, prior)) {
                    ICD_ERROR("%s: destination region %u overlaps an earlier "
                              "region", what, i);
                    return false;
                }
            if (src == dst) {
                if (spans_overlap(a, b)) {
                    ICD_ERROR("%s: source region %u overlaps destination "
                              "region %u in the same image", what, i, i);
                    return false;
                }
                for (const auto& prior : dst_spans)
                    if (spans_overlap(a, prior)) {
                        ICD_ERROR("%s: source region %u overlaps destination "
                                  "region", what, i);
                        return false;
                    }
                for (const auto& prior : src_spans)
                    if (spans_overlap(b, prior)) {
                        ICD_ERROR("%s: destination region %u overlaps source "
                                  "region", what, i);
                        return false;
                    }
            }
            src_spans.push_back(a);
            dst_spans.push_back(b);
        }
        Cmd c;
        c.kind = Cmd::Kind::CopyImage;
        c.copy_src_image = src;
        c.copy_dst_image = dst;
        c.image_copy_regions = regions;
        c.copy_src_layout = src_layout;
        c.copy_dst_layout = dst_layout;
        if (!validate_protected_record(cb, c, what)) return false;
        cb->cmds.push_back(std::move(c));
        return true;
    }
    if (!image_copy_formats_compatible(src, dst)) {
        ICD_ERROR("%s: source format %d and destination format %d are not "
                  "size-compatible for an image copy", what,
                  static_cast<int>(src->info.format),
                  static_cast<int>(dst->info.format));
        return false;
    }
    if (!is_supported_image_format(src->info.format)) {
        ICD_ERROR("%s: format %d is not supported", what,
                  static_cast<int>(src->info.format));
        return false;
    }
    if (regions.empty()) {
        ICD_ERROR("%s: null or empty region list", what);
        return false;
    }
    const bool cross_copy_possible =
        (src->info.imageType == VK_IMAGE_TYPE_3D) !=
        (dst->info.imageType == VK_IMAGE_TYPE_3D);
    if (cross_copy_possible && !device_has_maintenance1(cb->device)) {
        ICD_ERROR("%s: 3D/2D array image copies require Vulkan 1.1 or "
                  "VK_KHR_maintenance1", what);
        return false;
    }
    uint32_t src_bw = 1, src_bh = 1, dst_bw = 1, dst_bh = 1;
    image_copy_block_extent(src->info.format, &src_bw, &src_bh);
    image_copy_block_extent(dst->info.format, &dst_bw, &dst_bh);
    std::vector<ImageRectSpan> src_spans, dst_spans;
    src_spans.reserve(regions.size());
    dst_spans.reserve(regions.size());
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const ImageCopyRegion& r = regions[i];
        const aurora::vk11::maint::CopyTypeRule rule =
            aurora::vk11::maint::copy_image_type_rule(
                src->info.imageType, dst->info.imageType,
                r.src_subresource.layerCount, r.dst_subresource.layerCount,
                r.extent.depth, device_has_maintenance1(cb->device),
                maintenance5_feature_enabled(cb->device));
        if (!rule.ok) {
            ICD_ERROR("%s: region %u: %s", what, i,
                      rule.reason ? rule.reason
                                  : "unsupported image type/layer copy");
            return false;
        }
        // Size-adjust the destination offset/extent when the source and
        // destination formats have different texel block extents (e.g. a
        // 4x4 compressed block and a 1x1 uncompressed texel), per the
        // vkCmdCopyImage addressing rules.
        uint32_t sbw = 1, sbh = 1, sbz = 1;
        uint32_t dbw = 1, dbh = 1, dbz = 1;
        format_texel_block_extent(src->info.format, &sbw, &sbh, &sbz);
        format_texel_block_extent(dst->info.format, &dbw, &dbh, &dbz);
        VkOffset3D dst_offset = r.dst_offset;
        VkExtent3D dst_extent = r.extent;
        if (sbw != dbw || sbh != dbh || sbz != dbz) {
            int64_t ex = 0, ey = 0, ez = 0;
            if (!aurora::vk11::maint::copy_adjust_dst_extent(
                    r.extent.width, sbw, dbw, &ex) ||
                !aurora::vk11::maint::copy_adjust_dst_extent(
                    r.extent.height, sbh, dbh, &ey) ||
                !aurora::vk11::maint::copy_adjust_dst_extent(
                    r.extent.depth, sbz, dbz, &ez)) {
                ICD_ERROR("%s: region %u destination extent cannot be "
                          "size-adjusted between source block extent %ux%ux%u "
                          "and destination block extent %ux%ux%u", what, i,
                          sbw, sbh, sbz, dbw, dbh, dbz);
                return false;
            }
            dst_extent = {static_cast<uint32_t>(ex),
                          static_cast<uint32_t>(ey),
                          static_cast<uint32_t>(ez)};
        }
        ImageRectSpan ss, ds;
        if (!image_copy_side_valid(
                src, r.src_subresource, r.src_offset, r.extent, what, i,
                "source", &ss, rule.cross_type && !rule.src_is_3d) ||
            !image_copy_side_valid(
                dst, r.dst_subresource, dst_offset, dst_extent, what, i,
                "destination", &ds, rule.cross_type && !rule.dst_is_3d)) {
            return false;
        }
        if (is_depth_image_format(src->info.format) &&
            r.src_subresource.aspectMask != r.dst_subresource.aspectMask) {
            ICD_ERROR("%s: region %u depth/stencil source aspect 0x%x differs "
                      "from destination aspect 0x%x", what, i,
                      static_cast<unsigned>(r.src_subresource.aspectMask),
                      static_cast<unsigned>(r.dst_subresource.aspectMask));
            return false;
        }
        if (src->has_separate_stencil_usage &&
            !(image_aspect_usage(src, r.src_subresource.aspectMask) &
              VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
            ICD_ERROR("%s: region %u source aspect 0x%x does not include "
                      "VK_IMAGE_USAGE_TRANSFER_SRC_BIT for the selected "
                      "aspect usage",
                      what, i,
                      static_cast<unsigned>(r.src_subresource.aspectMask));
            return false;
        }
        if (dst->has_separate_stencil_usage &&
            !(image_aspect_usage(dst, r.dst_subresource.aspectMask) &
              VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
            ICD_ERROR("%s: region %u destination aspect 0x%x does not include "
                      "VK_IMAGE_USAGE_TRANSFER_DST_BIT for the selected "
                      "aspect usage",
                      what, i,
                      static_cast<unsigned>(r.dst_subresource.aspectMask));
            return false;
        }
        for (uint32_t j = 0; j < dst_spans.size(); ++j) {
            if (spans_overlap(ds, dst_spans[j])) {
                ICD_ERROR("%s: destination region %u overlaps region %u",
                          what, i, j);
                return false;
            }
        }
        if (src == dst) {
            if (spans_overlap(ss, ds)) {
                ICD_ERROR("%s: source region %u overlaps destination region "
                          "%u in the same image", what, i, i);
                return false;
            }
            for (uint32_t j = 0; j < dst_spans.size(); ++j) {
                if (spans_overlap(ss, dst_spans[j])) {
                    ICD_ERROR("%s: source region %u overlaps destination "
                              "region %u in the same image", what, i, j);
                    return false;
                }
            }
            for (uint32_t j = 0; j < src_spans.size(); ++j) {
                if (spans_overlap(ds, src_spans[j])) {
                    ICD_ERROR("%s: destination region %u overlaps source "
                              "region %u in the same image", what, i, j);
                    return false;
                }
            }
        }
        src_spans.push_back(ss);
        dst_spans.push_back(ds);
    }
    Cmd c;
    c.kind = Cmd::Kind::CopyImage;
    c.copy_src_image = src;
    c.copy_dst_image = dst;
    c.image_copy_regions = regions;
    c.copy_src_layout = src_layout;
    c.copy_dst_layout = dst_layout;
    if (!validate_protected_record(cb, c, what)) return false;
    cb->cmds.push_back(std::move(c));
    return true;
}

bool blit_format_supported(VkFormat format, VkFilter filter) {
    if (is_ycbcr_packed_422_format(format)) return false;
    if (is_astc_hdr_image_format(format)) {
        // ASTC HDR SFLOAT is 2D sampled/transfer only (no BLIT_SRC feature).
        return false;
    }
    if (is_compressed_image_format(format))
        return filter == VK_FILTER_NEAREST || filter == VK_FILTER_LINEAR;
    if (!aurora::fmt::is_implemented_color_format(format)) {
        // Legacy accepted 8-bit set through the table (all of these are
        // table formats now), reject depth/YCbCr.
        return false;
    }
    // Vulkan 1.1 vkCmdBlitImage supports NEAREST and LINEAR.  The linear
    // filter feature requirement applies to the source format only (see
    // record_blit_image); the destination only needs BLIT_DST.
    return filter == VK_FILTER_NEAREST || filter == VK_FILTER_LINEAR;
}

bool record_blit_image(VkCommandBuffer_T* cb, VkImage_T* src,
                       VkImageLayout src_layout, VkImage_T* dst,
                       VkImageLayout dst_layout,
                       const std::vector<ImageBlitRegion>& input_regions,
                       VkFilter filter, const char* what) {
    if (!src || !is_obj(&src->h, ObjType::Image) || !src->bound || !dst ||
        !is_obj(&dst->h, ObjType::Image) || !dst->bound) {
        ICD_ERROR("%s: invalid or unbound source/destination image", what);
        return false;
    }
    std::vector<ImageBlitRegion> regions = input_regions;
    for (uint32_t i = 0; i < regions.size(); ++i) {
        if (!resolve_copy_subresource_layers(
                cb->device, src, &regions[i].src_subresource, what, i,
                "source") ||
            !resolve_copy_subresource_layers(
                cb->device, dst, &regions[i].dst_subresource, what, i,
                "destination"))
            return false;
    }
    if (image_sample_count(src) != 1 || image_sample_count(dst) != 1) {
        ICD_ERROR("%s: multisampled images cannot be blitted", what);
        return false;
    }
    if ((src_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
         src_layout != VK_IMAGE_LAYOUT_GENERAL) ||
        (dst_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
         dst_layout != VK_IMAGE_LAYOUT_GENERAL)) {
        ICD_ERROR("%s: source layout must be TRANSFER_SRC_OPTIMAL/GENERAL and "
                  "destination layout TRANSFER_DST_OPTIMAL/GENERAL", what);
        return false;
    }
    if (!(src->info.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
        !(dst->info.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        ICD_ERROR("%s: source needs TRANSFER_SRC and destination needs "
                  "TRANSFER_DST usage", what);
        return false;
    }
    const bool src_depth = is_depth_image_format(src->info.format);
    const bool dst_depth = is_depth_image_format(dst->info.format);
    const bool depth_blit = src_depth || dst_depth;
    if (depth_blit) {
        const auto* di = aurora::depthfmt::info(src->info.format);
        if (!src_depth || !dst_depth || !di || !di->supports_blit ||
            src->info.format != dst->info.format) {
            ICD_ERROR("%s: depth/stencil blit requires matching D16_UNORM or "
                      "D32_SFLOAT source/destination formats (depth/stencil "
                      "formats cannot mix with colour formats; combined/X8/S8 "
                      "blits are not supported)",
                      what);
            return false;
        }
        if (filter != VK_FILTER_NEAREST) {
            ICD_ERROR("%s: depth/stencil blits require VK_FILTER_NEAREST "
                      "(got filter %d)", what, static_cast<int>(filter));
            return false;
        }
        if (src->info.imageType != dst->info.imageType ||
            (src->info.imageType != VK_IMAGE_TYPE_1D &&
             src->info.imageType != VK_IMAGE_TYPE_2D &&
             src->info.imageType != VK_IMAGE_TYPE_3D)) {
            ICD_ERROR("%s: depth blit requires matching 1D/2D/3D image types",
                      what);
            return false;
        }
    } else {
    const bool src_table = aurora::fmt::is_implemented_color_format(
        src->info.format);
    const bool dst_table = aurora::fmt::is_implemented_color_format(
        dst->info.format);
    const bool src_compressed_ok =
        is_compressed_image_format(src->info.format) &&
        !is_ycbcr_packed_422_format(src->info.format) &&
        !is_astc_hdr_image_format(src->info.format);
    if ((!src_table && !src_compressed_ok) || !dst_table) {
        ICD_ERROR("%s: blits require an uncompressed colour-table destination "
                  "and either an uncompressed colour-table source or the "
                  "bounded ASTC LDR/BC1_RGBA/BC2/BC3/BC4/BC5 compressed "
                  "decode set (got source %d / destination %d)", what,
                  static_cast<int>(src->info.format),
                  static_cast<int>(dst->info.format));
        return false;
    }
    if (aurora::fmt::is_integer_format(src->info.format) !=
            aurora::fmt::is_integer_format(dst->info.format) ||
        (aurora::fmt::is_uint_format(src->info.format) &&
         !aurora::fmt::is_uint_format(dst->info.format)) ||
        (aurora::fmt::is_sint_format(src->info.format) &&
         !aurora::fmt::is_sint_format(dst->info.format))) {
        ICD_ERROR("%s: blit source/destination integer signedness must match "
                  "(src format %d, dst format %d)", what,
                  static_cast<int>(src->info.format),
                  static_cast<int>(dst->info.format));
        return false;
    }
    VkFormatProperties src_fp{}, dst_fp{};
    compute_format_properties(src->info.format, &src_fp);
    compute_format_properties(dst->info.format, &dst_fp);
    if (!blit_format_supported(src->info.format, filter) ||
        !blit_format_supported(dst->info.format, filter) ||
        !(src_fp.optimalTilingFeatures &
          VK_FORMAT_FEATURE_BLIT_SRC_BIT) ||
        !(dst_fp.optimalTilingFeatures &
          VK_FORMAT_FEATURE_BLIT_DST_BIT) ||
        (filter == VK_FILTER_LINEAR &&
         !(src_fp.optimalTilingFeatures &
           VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))) {
        ICD_ERROR("%s: format %d -> %d with filter %d is not supported "
                  "(source needs BLIT_SRC and linear-filter feature for "
                  "VK_FILTER_LINEAR, destination needs BLIT_DST)",
                  what, static_cast<int>(src->info.format),
                  static_cast<int>(dst->info.format),
                  static_cast<int>(filter));
        return false;
    }
    const VkImageType src_type = src->info.imageType;
    const VkImageType dst_type = dst->info.imageType;
    const bool both_1d = src_type == VK_IMAGE_TYPE_1D &&
                         dst_type == VK_IMAGE_TYPE_1D;
    const bool both_2d = src_type == VK_IMAGE_TYPE_2D &&
                         dst_type == VK_IMAGE_TYPE_2D;
    const bool both_3d = src_type == VK_IMAGE_TYPE_3D &&
                         dst_type == VK_IMAGE_TYPE_3D;
    if (!both_1d && !both_2d && !both_3d) {
        ICD_ERROR("%s: blits require matching image types (1D/1D_ARRAY, "
                  "2D/2D_ARRAY or 3D/3D); mixing 1D/2D/3D images is rejected",
                  what);
        return false;
    }
    }
    const bool volume_blit = src->info.imageType == VK_IMAGE_TYPE_3D &&
                             dst->info.imageType == VK_IMAGE_TYPE_3D;
    if (regions.empty()) {
        ICD_ERROR("%s: null or empty region list", what);
        return false;
    }
    std::vector<ImageRectSpan> src_spans, dst_spans;
    auto check_side = [&](const VkImage_T* image,
                          const VkImageSubresourceLayers& sub,
                          const VkOffset3D offsets[2], uint32_t index,
                          const char* side, ImageRectSpan* span) -> bool {
        const uint32_t mips =
            image->info.mipLevels ? image->info.mipLevels : 1;
        const uint32_t layers = image_array_layers(image);
        const bool depth_aspect_ok =
            depth_blit
                ? aurora::depthfmt::aspect_valid_for_format(
                      image->info.format, sub.aspectMask)
                : image_copy_aspect_valid(image, sub.aspectMask);
        if (!depth_aspect_ok) {
            ICD_ERROR("%s: region %u %s aspect 0x%x is not valid for format "
                      "%d", what, index, side,
                      static_cast<unsigned>(sub.aspectMask),
                      static_cast<int>(image->info.format));
            return false;
        }
        if (sub.mipLevel >= mips) {
            ICD_ERROR("%s: region %u %s mip %u is outside 0..%u", what, index,
                      side, sub.mipLevel, mips - 1);
            return false;
        }
        if (sub.layerCount == 0 || sub.baseArrayLayer >= layers ||
            sub.layerCount > layers - sub.baseArrayLayer) {
            ICD_ERROR("%s: region %u %s layer range %u+%u is outside %u "
                      "layer(s)", what, index, side, sub.baseArrayLayer,
                      sub.layerCount, layers);
            return false;
        }
        const bool volume_side =
            volume_blit && image->info.imageType == VK_IMAGE_TYPE_3D;
        if (offsets[0].x < 0 || offsets[0].y < 0 || offsets[1].x < 0 ||
            offsets[1].y < 0 ||
            (volume_side ? (offsets[0].z < 0 || offsets[1].z < 0)
                         : (offsets[0].z != 0 || offsets[1].z != 1))) {
            ICD_ERROR("%s: region %u %s offsets must have non-negative x/y "
                      "and %s", what, index, side,
                      volume_side ? "non-negative z" : "z=(0,1)");
            return false;
        }
        if (image->info.imageType == VK_IMAGE_TYPE_1D &&
            (offsets[0].y != 0 || offsets[1].y != 1)) {
            ICD_ERROR("%s: region %u %s 1D blit y offsets must be 0 and 1 "
                      "(got %d and %d)", what, index, side, offsets[0].y,
                      offsets[1].y);
            return false;
        }
        // Reversed (lower > upper) x/y endpoints mirror the blit axis; the
        // rectangle is the normalized min..max bounding box.
        const int32_t x0 = std::min(offsets[0].x, offsets[1].x);
        const int32_t x1 = std::max(offsets[0].x, offsets[1].x);
        const int32_t y0 = std::min(offsets[0].y, offsets[1].y);
        const int32_t y1 = std::max(offsets[0].y, offsets[1].y);
        if (x1 <= x0 || y1 <= y0) {
            ICD_ERROR("%s: region %u %s blit rectangle has a zero x or y "
                      "span", what, index, side);
            return false;
        }
        if (static_cast<uint64_t>(x1) >
                image_mip_width(image, sub.mipLevel) ||
            static_cast<uint64_t>(y1) >
                image_mip_height(image, sub.mipLevel)) {
            ICD_ERROR("%s: region %u %s blit rectangle %d,%d..%d,%d is "
                      "outside mip %u (%ux%u)", what, index, side,
                      x0, y0, x1, y1,
                      sub.mipLevel, image_mip_width(image, sub.mipLevel),
                      image_mip_height(image, sub.mipLevel));
            return false;
        }
        int32_t z0 = 0, z1 = 1;
        if (volume_side) {
            if (sub.baseArrayLayer != 0 || sub.layerCount != 1) {
                ICD_ERROR("%s: region %u %s 3D blits require baseArrayLayer=0 "
                          "and layerCount=1", what, index, side);
                return false;
            }
            z0 = std::min(offsets[0].z, offsets[1].z);
            z1 = std::max(offsets[0].z, offsets[1].z);
            if (z1 <= z0) {
                ICD_ERROR("%s: region %u %s blit rectangle has a zero z span",
                          what, index, side);
                return false;
            }
            if (static_cast<uint64_t>(z1) >
                image_mip_depth(image, sub.mipLevel)) {
                ICD_ERROR("%s: region %u %s blit z range %d..%d is outside "
                          "mip %u depth %u", what, index, side, z0, z1,
                          sub.mipLevel, image_mip_depth(image, sub.mipLevel));
                return false;
            }
        }
        span->mip = sub.mipLevel;
        span->aspect_mask = sub.aspectMask;
        span->layer0 = sub.baseArrayLayer;
        span->layer1 = sub.baseArrayLayer + sub.layerCount;
        span->z0 = z0;
        span->z1 = z1;
        span->x0 = x0;
        span->y0 = y0;
        span->x1 = x1;
        span->y1 = y1;
        return true;
    };
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const ImageBlitRegion& r = regions[i];
        if (r.src_subresource.layerCount != r.dst_subresource.layerCount) {
            ICD_ERROR("%s: region %u source layerCount %u differs from "
                      "destination layerCount %u", what, i,
                      r.src_subresource.layerCount,
                      r.dst_subresource.layerCount);
            return false;
        }
        if (depth_blit &&
            r.src_subresource.aspectMask != r.dst_subresource.aspectMask) {
            ICD_ERROR("%s: region %u depth/stencil source aspect 0x%x differs "
                      "from destination aspect 0x%x", what, i,
                      static_cast<unsigned>(r.src_subresource.aspectMask),
                      static_cast<unsigned>(r.dst_subresource.aspectMask));
            return false;
        }
        ImageRectSpan ss, ds;
        if (!check_side(src, r.src_subresource, r.src_offsets, i, "source",
                        &ss) ||
            !check_side(dst, r.dst_subresource, r.dst_offsets, i,
                        "destination", &ds)) {
            return false;
        }
        for (uint32_t j = 0; j < dst_spans.size(); ++j) {
            if (spans_overlap(ds, dst_spans[j])) {
                ICD_ERROR("%s: destination region %u overlaps region %u",
                          what, i, j);
                return false;
            }
        }
        if (src == dst) {
            if (spans_overlap(ss, ds)) {
                ICD_ERROR("%s: source region %u overlaps destination region "
                          "%u in the same image", what, i, i);
                return false;
            }
            for (uint32_t j = 0; j < dst_spans.size(); ++j) {
                if (spans_overlap(ss, dst_spans[j])) {
                    ICD_ERROR("%s: source region %u overlaps destination "
                              "region %u in the same image", what, i, j);
                    return false;
                }
            }
            for (uint32_t j = 0; j < src_spans.size(); ++j) {
                if (spans_overlap(ds, src_spans[j])) {
                    ICD_ERROR("%s: destination region %u overlaps source "
                              "region %u in the same image", what, i, j);
                    return false;
                }
            }
        }
        src_spans.push_back(ss);
        dst_spans.push_back(ds);
    }
    Cmd c;
    c.kind = Cmd::Kind::BlitImage;
    c.copy_src_image = src;
    c.copy_dst_image = dst;
    c.blit_regions = regions;
    c.blit_filter = filter;
    c.copy_src_layout = src_layout;
    c.copy_dst_layout = dst_layout;
    if (!validate_protected_record(cb, c, what)) return false;
    cb->cmds.push_back(std::move(c));
    return true;
}

bool record_resolve_image(VkCommandBuffer_T* cb, VkImage_T* src,
                          VkImageLayout src_layout, VkImage_T* dst,
                          VkImageLayout dst_layout,
                          const std::vector<VkImageResolve>& input_regions,
                          const char* what) {
    if (!src || !is_obj(&src->h, ObjType::Image) || !src->bound || !dst ||
        !is_obj(&dst->h, ObjType::Image) || !dst->bound) {
        ICD_ERROR("%s: invalid or unbound source/destination image", what);
        return false;
    }
    std::vector<VkImageResolve> regions = input_regions;
    for (uint32_t i = 0; i < regions.size(); ++i) {
        if (!resolve_copy_subresource_layers(
                cb->device, src, &regions[i].srcSubresource, what, i,
                "source") ||
            !resolve_copy_subresource_layers(
                cb->device, dst, &regions[i].dstSubresource, what, i,
                "destination"))
            return false;
    }
    if (src == dst) {
        ICD_ERROR("%s: source and destination images must be distinct", what);
        return false;
    }
    if (src->info.imageType == VK_IMAGE_TYPE_1D ||
        dst->info.imageType == VK_IMAGE_TYPE_1D) {
        ICD_ERROR("%s: 1D images do not support multisampled resolve "
                  "(1D MSAA images are rejected)", what);
        return false;
    }
    const uint32_t resolve_samples = image_sample_count(src);
    if ((resolve_samples != 4 && resolve_samples != 8) ||
        image_sample_count(dst) != 1) {
        ICD_ERROR("%s: source must be 4x or 8x and destination 1x", what);
        return false;
    }
    if (!is_color_attachment_format(src->info.format) ||
        is_narrow_color_attachment_format(src->info.format) ||
        src->info.format != dst->info.format) {
        ICD_ERROR("%s: only matching ROP colour-attachment formats "
                  "(RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16/RGBA32F) are supported; "
                  "depth/stencil resolve uses a render-pass or dynamic-"
                  "rendering resolve attachment with VkResolveMode", what);
        return false;
    }
    uint32_t resolve_code = 100;
    if (!(rtl_color_format(src->info.format, &resolve_code) &&
          resolve_code <= 4)) {
        ICD_ERROR("%s: narrow/extended 1.1 colour formats do not support "
                  "resolve", what);
        return false;
    }
    const bool src_usage_ok =
        (src->info.usage & (VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) != 0;
    const bool dst_usage_ok =
        (dst->info.usage & (VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) != 0;
    if (!src_usage_ok || !dst_usage_ok) {
        ICD_ERROR("%s: source image needs TRANSFER_SRC/COLOR_ATTACHMENT "
                  "usage and destination image needs TRANSFER_DST/"
                  "COLOR_ATTACHMENT usage", what);
        return false;
    }
    if ((src_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
         src_layout != VK_IMAGE_LAYOUT_GENERAL) ||
        (dst_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
         dst_layout != VK_IMAGE_LAYOUT_GENERAL)) {
        ICD_ERROR("%s: source layout must be TRANSFER_SRC_OPTIMAL/GENERAL and "
                  "destination layout TRANSFER_DST_OPTIMAL/GENERAL", what);
        return false;
    }
    if (regions.empty()) {
        ICD_ERROR("%s: null or empty region list", what);
        return false;
    }
    if (regions.size() > 16) {
        ICD_ERROR("%s: at most 16 resolve regions are supported (got %zu)",
                  what, regions.size());
        return false;
    }
    const uint32_t sw = src->info.extent.width;
    const uint32_t sh = src->info.extent.height;
    const uint32_t dw = dst->info.extent.width;
    const uint32_t dh = dst->info.extent.height;
    std::vector<ImageResolveRegion> out_regions;
    out_regions.reserve(regions.size());
    const uint32_t src_layers = image_array_layers(src);
    const uint32_t dst_layers = image_array_layers(dst);
    for (uint32_t i = 0; i < regions.size(); ++i) {
        const VkImageResolve& r = regions[i];
        const bool sub_ok =
            r.srcSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
            r.srcSubresource.mipLevel == 0 &&
            r.srcSubresource.layerCount != 0 &&
            r.dstSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
            r.dstSubresource.mipLevel == 0 &&
            r.dstSubresource.layerCount == r.srcSubresource.layerCount &&
            r.srcSubresource.baseArrayLayer < src_layers &&
            r.srcSubresource.baseArrayLayer + r.srcSubresource.layerCount <=
                src_layers &&
            r.dstSubresource.baseArrayLayer < dst_layers &&
            r.dstSubresource.baseArrayLayer + r.dstSubresource.layerCount <=
                dst_layers;
        if (!sub_ok) {
            ICD_ERROR("%s: region %u must use colour aspect, mip 0, matching "
                      "non-zero layer counts within the source/destination "
                      "array layers", what, i);
            return false;
        }
        if (r.srcOffset.z != 0 || r.dstOffset.z != 0 ||
            r.srcOffset.x < 0 || r.srcOffset.y < 0 ||
            r.dstOffset.x < 0 || r.dstOffset.y < 0 ||
            r.extent.depth != 1 || r.extent.width == 0 ||
            r.extent.height == 0) {
            ICD_ERROR("%s: region %u requires a non-empty 2D resolve rectangle "
                      "(zero/non-negative offsets, depth 1)", what, i);
            return false;
        }
        if (static_cast<uint64_t>(r.srcOffset.x) + r.extent.width > sw ||
            static_cast<uint64_t>(r.srcOffset.y) + r.extent.height > sh ||
            static_cast<uint64_t>(r.dstOffset.x) + r.extent.width > dw ||
            static_cast<uint64_t>(r.dstOffset.y) + r.extent.height > dh) {
            ICD_ERROR("%s: region %u extent %ux%u at src (%d,%d) / dst "
                      "(%d,%d) is outside the source %ux%u or destination "
                      "%ux%u image", what, i, r.extent.width, r.extent.height,
                      r.srcOffset.x, r.srcOffset.y, r.dstOffset.x,
                      r.dstOffset.y, sw, sh, dw, dh);
            return false;
        }
        if (out_regions.size() + r.srcSubresource.layerCount > 64) {
            ICD_ERROR("%s: expanded resolve layers exceed the bounded limit "
                      "of 64", what);
            return false;
        }
        for (uint32_t l = 0; l < r.srcSubresource.layerCount; ++l) {
            ImageResolveRegion rr;
            rr.src_x = r.srcOffset.x;
            rr.src_y = r.srcOffset.y;
            rr.dst_x = r.dstOffset.x;
            rr.dst_y = r.dstOffset.y;
            rr.width = r.extent.width;
            rr.height = r.extent.height;
            rr.src_layer = r.srcSubresource.baseArrayLayer + l;
            rr.dst_layer = r.dstSubresource.baseArrayLayer + l;
            for (const ImageResolveRegion& prev : out_regions) {
                const bool src_overlap =
                    rr.src_layer == prev.src_layer &&
                    rr.src_x < prev.src_x +
                                   static_cast<int32_t>(prev.width) &&
                    prev.src_x <
                        rr.src_x + static_cast<int32_t>(rr.width) &&
                    rr.src_y < prev.src_y +
                                   static_cast<int32_t>(prev.height) &&
                    prev.src_y <
                        rr.src_y + static_cast<int32_t>(rr.height);
                const bool dst_overlap =
                    rr.dst_layer == prev.dst_layer &&
                    rr.dst_x < prev.dst_x +
                                   static_cast<int32_t>(prev.width) &&
                    prev.dst_x <
                        rr.dst_x + static_cast<int32_t>(rr.width) &&
                    rr.dst_y < prev.dst_y +
                                   static_cast<int32_t>(prev.height) &&
                    prev.dst_y <
                        rr.dst_y + static_cast<int32_t>(rr.height);
                if (src_overlap || dst_overlap) {
                    ICD_ERROR("%s: region %u layer %u overlaps an earlier %s "
                              "resolve rectangle", what, i, l,
                              src_overlap ? "source" : "destination");
                    return false;
                }
            }
            out_regions.push_back(rr);
        }
    }
    Cmd c;
    c.kind = Cmd::Kind::ResolveImage;
    c.resolve_src = src;
    c.resolve_dst = dst;
    c.resolve_regions = std::move(out_regions);
    c.copy_src_layout = src_layout;
    c.copy_dst_layout = dst_layout;
    if (!validate_protected_record(cb, c, what)) return false;
    cb->cmds.push_back(std::move(c));
    return true;
}

}  // namespace aurora_icd

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindPipeline(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
    VkPipeline pipeline) {
    aurora::trace::Span trace_span(
        "vkCmdBindPipeline",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("bindPoint", static_cast<int>(pipelineBindPoint))
            .u64("pipeline", reinterpret_cast<uintptr_t>(pipeline)));
    if (!check_recording(commandBuffer, "vkCmdBindPipeline")) return;
    if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE &&
        pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS) {
        ICD_ERROR("vkCmdBindPipeline: bind point %d is not supported",
                  static_cast<int>(pipelineBindPoint));
        return;
    }
    VkPipeline_T* p = reinterpret_cast<VkPipeline_T*>(pipeline);
    if (!is_obj(&p->h, ObjType::Pipeline)) {
        ICD_ERROR("vkCmdBindPipeline: invalid pipeline");
        return;
    }
    if ((pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) !=
        (p->kind == PipelineKind::Graphics)) {
        ICD_ERROR("vkCmdBindPipeline: pipeline kind does not match the bind "
                  "point");
        return;
    }
    if (p->device != commandBuffer->device) {
        ICD_ERROR("vkCmdBindPipeline: the pipeline belongs to a different "
                  "device");
        return;
    }
    if (commandBuffer->device &&
        commandBuffer->device->pipeline_protected_access) {
        if (commandBuffer->protected_cmdbuf && p->no_protected_access) {
            ICD_ERROR("vkCmdBindPipeline: pipeline was created with "
                      "VK_PIPELINE_CREATE_NO_PROTECTED_ACCESS_BIT_EXT and "
                      "cannot be bound to a protected command buffer");
            return;
        }
        if (!commandBuffer->protected_cmdbuf && p->protected_access_only) {
            ICD_ERROR("vkCmdBindPipeline: pipeline was created with "
                      "VK_PIPELINE_CREATE_PROTECTED_ACCESS_ONLY_BIT_EXT and "
                      "cannot be bound to an unprotected command buffer");
            return;
        }
    }
    if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)
        commandBuffer->graphics_pipeline = p;
    else
        commandBuffer->compute_pipeline = p;
    trace_span.arg(aurora::trace::Args().str("kernel", p->kernel.name.c_str()));
}

// Shared maintenance6 pNext validation for the *2 descriptor/constant info
// structures.  The only registry-allowed pNext structure is
// VkPipelineLayoutCreateInfo, which requires dynamicPipelineLayout (not
// implemented/not advertised); any non-NULL chain is therefore rejected
// loudly after classifying duplicate/unknown/cyclic nodes.
static bool validate_maintenance6_info_pnext(const void* pnext, const char* api,
                                             const char* structure) {
    if (!pnext) return true;
    const VkBaseInStructure* b =
        reinterpret_cast<const VkBaseInStructure*>(pnext);
    bool layout_seen = false;
    bool duplicate = false;
    bool unknown = false;
    unsigned last_unknown = 0;
    int guard = 0;
    for (; b; b = b->pNext) {
        if (++guard > 16) {
            ICD_ERROR("%s: cyclic or malformed %s pNext chain", api,
                      structure);
            return false;
        }
        if (b->sType == VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO) {
            if (layout_seen) duplicate = true;
            layout_seen = true;
        } else {
            unknown = true;
            last_unknown = static_cast<unsigned>(b->sType);
        }
    }
    if (duplicate) {
        ICD_ERROR("%s: duplicate VkPipelineLayoutCreateInfo in %s pNext chain",
                  api, structure);
        return false;
    }
    if (unknown) {
        ICD_ERROR("%s: %s has unsupported pNext sType %u", api, structure,
                  last_unknown);
        return false;
    }
    ICD_ERROR("%s: %s pNext VkPipelineLayoutCreateInfo requires the "
              "dynamicPipelineLayout feature, which is not supported; layout "
              "must be a valid VkPipelineLayout handle",
              api, structure);
    return false;
}

// Validate the bounded stage subset accepted by maintenance6 *2 commands and
// expand it to the pipeline bind point(s) the operation affects.
static bool maintenance6_stage_bind_points(VkShaderStageFlags stage_flags,
                                           const char* api, bool* graphics,
                                           bool* compute) {
    *graphics = false;
    *compute = false;
    if (stage_flags == 0) {
        ICD_ERROR("%s: stageFlags must be non-zero", api);
        return false;
    }
    if (stage_flags == VK_SHADER_STAGE_ALL) {
        *graphics = true;
        *compute = true;
        return true;
    }
    // ALL_GRAPHICS (possibly ORed with COMPUTE) is a valid wildcard mask even
    // though this bounded device implements only vertex/fragment/compute.
    if ((stage_flags & VK_SHADER_STAGE_ALL_GRAPHICS) ==
        VK_SHADER_STAGE_ALL_GRAPHICS) {
        const VkShaderStageFlags rest =
            stage_flags & ~VK_SHADER_STAGE_ALL_GRAPHICS;
        if ((rest & ~VK_SHADER_STAGE_COMPUTE_BIT) != 0) {
            ICD_ERROR("%s: unsupported stageFlags 0x%x", api,
                      static_cast<unsigned>(stage_flags));
            return false;
        }
        *graphics = true;
        *compute = (rest & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        return true;
    }
    const VkShaderStageFlags supported =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
        VK_SHADER_STAGE_COMPUTE_BIT;
    if ((stage_flags & ~supported) != 0) {
        ICD_ERROR("%s: unsupported stageFlags 0x%x", api,
                  static_cast<unsigned>(stage_flags));
        return false;
    }
    *graphics = (stage_flags & (VK_SHADER_STAGE_VERTEX_BIT |
                                VK_SHADER_STAGE_FRAGMENT_BIT)) != 0;
    *compute = (stage_flags & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    if (!*graphics && !*compute) {
        ICD_ERROR("%s: stageFlags 0x%x does not map to a supported pipeline "
                  "bind point", api, static_cast<unsigned>(stage_flags));
        return false;
    }
    return true;
}

// Shared bounded descriptor-set binding implementation used by the legacy and
// maintenance6 *2 entry points so recorded state is identical.
static bool bind_descriptor_sets_common(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout, uint32_t firstSet, uint32_t descriptorSetCount,
    const VkDescriptorSet* pDescriptorSets, uint32_t dynamicOffsetCount,
    const uint32_t* pDynamicOffsets, const char* api) {
    if (!layout) {
        ICD_ERROR("%s: invalid pipeline layout", api);
        return false;
    }
    VkPipelineLayout_T* l = reinterpret_cast<VkPipelineLayout_T*>(layout);
    if (!is_obj(&l->h, ObjType::PipelineLayout)) {
        ICD_ERROR("%s: invalid pipeline layout", api);
        return false;
    }
    if (l->device != commandBuffer->device) {
        ICD_ERROR("%s: the pipeline layout belongs to a different device", api);
        return false;
    }
    if (descriptorSetCount > 0 && !pDescriptorSets) {
        ICD_ERROR("%s: null pDescriptorSets", api);
        return false;
    }
    if (dynamicOffsetCount > 0 && !pDynamicOffsets) {
        ICD_ERROR("%s: null pDynamicOffsets with %u dynamic offsets", api,
                  dynamicOffsetCount);
        return false;
    }
    const VkDevice_T* dev = commandBuffer->device;
    const VkPhysicalDeviceLimits& limits =
        dev ? dev->props.limits : physical_device()->props.limits;
    std::vector<BoundDescriptorSet> new_sets;
    new_sets.reserve(descriptorSetCount);
    uint32_t expected_offsets = 0;
    for (uint32_t i = 0; i < descriptorSetCount; ++i) {
        VkDescriptorSet_T* set =
            reinterpret_cast<VkDescriptorSet_T*>(pDescriptorSets[i]);
        if (!pDescriptorSets[i] ||
            !is_obj(&set->h, ObjType::DescriptorSet)) {
            ICD_ERROR("%s: invalid descriptor set %u", api, i);
            return false;
        }
        if (set->device != commandBuffer->device) {
            ICD_ERROR("%s: descriptor set %u belongs to a different device",
                      api, i);
            return false;
        }
        const uint32_t set_index = firstSet + i;
        if (set_index >= l->set_layouts.size()) {
            ICD_ERROR("%s: set %u is outside the pipeline layout's %zu set "
                      "layouts", api, set_index, l->set_layouts.size());
            return false;
        }
        VkDescriptorSetLayout_T* sl = l->set_layouts[set_index];
        if (!sl || !is_obj(&sl->h, ObjType::DescriptorSetLayout)) {
            ICD_ERROR("%s: pipeline layout set %u has an invalid descriptor "
                      "set layout", api, set_index);
            return false;
        }
        if (!descriptor_set_layouts_equivalent(set->layout, sl)) {
            ICD_ERROR("%s: descriptor set %u was allocated from a layout that "
                      "is not compatible with pipeline layout set %u", api, i,
                      set_index);
            return false;
        }
        BoundDescriptorSet bs;
        bs.set = set_index;
        bs.descriptor_set = set;
        std::vector<const LayoutBinding*> ordered;
        ordered.reserve(sl->bindings.size());
        for (const LayoutBinding& lb : sl->bindings) ordered.push_back(&lb);
        std::sort(ordered.begin(), ordered.end(),
                  [](const LayoutBinding* a, const LayoutBinding* b) {
                      return a->binding < b->binding;
                  });
        for (const LayoutBinding* lb : ordered) {
            const bool uniform_dynamic =
                lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            const bool storage_dynamic =
                lb->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
            if (!uniform_dynamic && !storage_dynamic) continue;
            uint32_t alignment =
                uniform_dynamic ? limits.minUniformBufferOffsetAlignment
                                : limits.minStorageBufferOffsetAlignment;
            if (alignment == 0) alignment = 1;
            for (uint32_t e = 0; e < lb->count; ++e) {
                if (expected_offsets >= dynamicOffsetCount) {
                    ICD_ERROR("%s: layout requires more than %u dynamic "
                              "offsets (set %u binding %u element %u)", api,
                              dynamicOffsetCount, set_index, lb->binding, e);
                    return false;
                }
                const uint32_t off = pDynamicOffsets[expected_offsets];
                if (off % alignment != 0) {
                    ICD_ERROR("%s: dynamic offset %u for set %u binding %u "
                              "element %u is not aligned to %u", api, off,
                              set_index, lb->binding, e, alignment);
                    return false;
                }
                bs.dynamic_offsets[
                    (static_cast<uint64_t>(lb->binding) << 32) | e] = off;
                ++expected_offsets;
            }
        }
        new_sets.push_back(std::move(bs));
    }
    if (expected_offsets != dynamicOffsetCount) {
        ICD_ERROR("%s: dynamicOffsetCount %u does not match the %u dynamic "
                  "descriptor(s) in the bound sets", api, dynamicOffsetCount,
                  expected_offsets);
        return false;
    }
    // Pipeline layout compatibility: binding descriptor sets through an
    // incompatible layout poisons push descriptors for the affected pipeline
    // bind point only (graphics and compute have separate push banks).
    PushDescriptorBank* bank =
        pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS
            ? &commandBuffer->push_graphics
            : &commandBuffer->push_compute;
    if (bank->active &&
        !pipeline_layouts_compatible(bank->pipeline_layout, l))
        *bank = PushDescriptorBank{};
    // The command updates only the [firstSet, firstSet + descriptorSetCount)
    // range; previously bound sets outside that range remain bound with their
    // recorded dynamic offsets.
    const uint64_t bind_begin = firstSet;
    const uint64_t bind_end =
        static_cast<uint64_t>(firstSet) + descriptorSetCount;
    std::vector<BoundDescriptorSet> merged;
    merged.reserve(commandBuffer->bound_sets.size() + new_sets.size());
    for (BoundDescriptorSet& existing : commandBuffer->bound_sets) {
        if (static_cast<uint64_t>(existing.set) >= bind_begin &&
            static_cast<uint64_t>(existing.set) < bind_end)
            continue;
        merged.push_back(std::move(existing));
    }
    for (BoundDescriptorSet& ns : new_sets)
        merged.push_back(std::move(ns));
    std::sort(merged.begin(), merged.end(),
              [](const BoundDescriptorSet& a, const BoundDescriptorSet& b) {
                  return a.set < b.set;
              });
    commandBuffer->bound_sets = std::move(merged);
    return true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorSets(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout, uint32_t firstSet, uint32_t descriptorSetCount,
    const VkDescriptorSet* pDescriptorSets, uint32_t dynamicOffsetCount,
    const uint32_t* pDynamicOffsets) {
    aurora::trace::Span trace_span(
        "vkCmdBindDescriptorSets",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("firstSet", firstSet)
            .num("descriptorSetCount", descriptorSetCount)
            .num("dynamicOffsetCount", dynamicOffsetCount));
    if (!check_recording(commandBuffer, "vkCmdBindDescriptorSets")) return;
    if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE &&
        pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS) {
        ICD_ERROR("vkCmdBindDescriptorSets: bind point 0x%x is not supported",
                  static_cast<unsigned>(pipelineBindPoint));
        return;
    }
    bind_descriptor_sets_common(commandBuffer, pipelineBindPoint, layout,
                                firstSet, descriptorSetCount, pDescriptorSets,
                                dynamicOffsetCount, pDynamicOffsets,
                                "vkCmdBindDescriptorSets");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorSets2KHR(
    VkCommandBuffer commandBuffer,
    const VkBindDescriptorSetsInfoKHR* pBindDescriptorSetsInfo) {
    aurora::trace::Span trace_span(
        "vkCmdBindDescriptorSets2KHR",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("firstSet", pBindDescriptorSetsInfo
                                 ? pBindDescriptorSetsInfo->firstSet
                                 : 0)
            .num("descriptorSetCount",
                 pBindDescriptorSetsInfo
                     ? pBindDescriptorSetsInfo->descriptorSetCount
                     : 0)
            .num("dynamicOffsetCount",
                 pBindDescriptorSetsInfo
                     ? pBindDescriptorSetsInfo->dynamicOffsetCount
                     : 0));
    if (!check_recording(commandBuffer, "vkCmdBindDescriptorSets2KHR")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!maintenance6_extension_enabled(cb->device)) {
        ICD_ERROR("vkCmdBindDescriptorSets2KHR: the VK_KHR_maintenance6 "
                  "extension must be enabled at device creation");
        return;
    }
    if (!pBindDescriptorSetsInfo) {
        ICD_ERROR("vkCmdBindDescriptorSets2KHR: pBindDescriptorSetsInfo must "
                  "not be null");
        return;
    }
    const VkBindDescriptorSetsInfoKHR* info = pBindDescriptorSetsInfo;
    if (info->sType !=
        VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR) {
        ICD_ERROR("vkCmdBindDescriptorSets2KHR: VkBindDescriptorSetsInfoKHR "
                  "sType must be VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_"
                  "KHR");
        return;
    }
    if (!validate_maintenance6_info_pnext(
            info->pNext, "vkCmdBindDescriptorSets2KHR",
            "VkBindDescriptorSetsInfoKHR"))
        return;
    bool graphics = false, compute = false;
    if (!maintenance6_stage_bind_points(
            info->stageFlags, "vkCmdBindDescriptorSets2KHR", &graphics,
            &compute))
        return;
    if (info->descriptorSetCount == 0) {
        ICD_ERROR("vkCmdBindDescriptorSets2KHR: descriptorSetCount must be "
                  "greater than zero");
        return;
    }
    if (!info->pDescriptorSets) {
        ICD_ERROR("vkCmdBindDescriptorSets2KHR: pDescriptorSets must not be "
                  "null");
        return;
    }
    if (info->layout == VK_NULL_HANDLE) {
        ICD_ERROR("vkCmdBindDescriptorSets2KHR: layout must be a valid "
                  "VkPipelineLayout (dynamicPipelineLayout is not supported)");
        return;
    }
    if (info->dynamicOffsetCount > 0 && !info->pDynamicOffsets) {
        ICD_ERROR("vkCmdBindDescriptorSets2KHR: pDynamicOffsets must not be "
                  "null with dynamicOffsetCount %u",
                  info->dynamicOffsetCount);
        return;
    }
    if (graphics &&
        !bind_descriptor_sets_common(
            cb, VK_PIPELINE_BIND_POINT_GRAPHICS, info->layout,
            info->firstSet, info->descriptorSetCount, info->pDescriptorSets,
            info->dynamicOffsetCount, info->pDynamicOffsets,
            "vkCmdBindDescriptorSets2KHR"))
        return;
    if (compute &&
        !bind_descriptor_sets_common(
            cb, VK_PIPELINE_BIND_POINT_COMPUTE, info->layout, info->firstSet,
            info->descriptorSetCount, info->pDescriptorSets,
            info->dynamicOffsetCount, info->pDynamicOffsets,
            "vkCmdBindDescriptorSets2KHR"))
        return;
}

namespace aurora_icd {
bool apply_push_writes(VkCommandBuffer_T* cb, VkPipelineBindPoint bind_point,
                       VkPipelineLayout_T* layout, uint32_t set,
                       VkDescriptorSetLayout_T* set_layout,
                       const VkWriteDescriptorSet* writes, uint32_t write_count,
                       const char* api) {
    if (!cb || !layout || !set_layout || write_count == 0 || !writes)
        return false;
    VkDevice_T* dev = cb->device;
    PushDescriptorBank& bank =
        bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS ? cb->push_graphics
                                                      : cb->push_compute;
    // Incremental updates persist while the same descriptor set layout is
    // pushed; a different descriptor set layout poisons all prior push
    // descriptors (fresh empty state).  Copy-on-write keeps previously
    // recorded commands' snapshots immutable.
    const bool preserve = bank.active && bank.data && bank.set == set &&
                          bank.set_layout == set_layout;
    auto next = std::make_shared<PushedDescriptorSet>();
    if (preserve) *next = *bank.data;
    next->layout = set_layout;
    static const std::map<uint32_t, uint32_t> empty_variable_counts;
    for (uint32_t i = 0; i < write_count; ++i) {
        std::vector<ExpandedDescriptorWrite> segments;
        if (!expand_descriptor_write(set_layout, empty_variable_counts,
                                     writes[i], api, i, &segments)) {
            ICD_ERROR("%s: write %u rejected; push descriptor set %u state is "
                      "unchanged", api, i, set);
            return false;
        }
        for (const ExpandedDescriptorWrite& ew : segments) {
            if (!apply_descriptor_write(
                    dev, set_layout, empty_variable_counts, next->buffers,
                    next->images, next->texel_buffers,
                    &next->active_descriptor_types, nullptr, ew.write, api, i,
                    true)) {
                ICD_ERROR("%s: write %u rejected; push descriptor set %u "
                          "state is unchanged", api, i, set);
                return false;
            }
        }
    }
    bank.active = true;
    bank.pipeline_layout = layout;
    bank.set = set;
    bank.set_layout = set_layout;
    bank.data = std::move(next);
    return true;
}
}  // namespace aurora_icd

static bool push_descriptor_set_common(
    VkCommandBuffer_T* cb, VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout, uint32_t set, uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet* pDescriptorWrites, const char* api) {
    VkDevice_T* dev = cb->device;
    if (!layout) {
        ICD_ERROR("%s: invalid pipeline layout", api);
        return false;
    }
    VkPipelineLayout_T* l = reinterpret_cast<VkPipelineLayout_T*>(layout);
    if (!is_obj(&l->h, ObjType::PipelineLayout)) {
        ICD_ERROR("%s: invalid pipeline layout", api);
        return false;
    }
    if (l->device != dev) {
        ICD_ERROR("%s: the pipeline layout belongs to a different device",
                  api);
        return false;
    }
    if (descriptorWriteCount == 0) {
        ICD_ERROR("%s: descriptorWriteCount must be greater than zero", api);
        return false;
    }
    if (!pDescriptorWrites) {
        ICD_ERROR("%s: null pDescriptorWrites with count %u", api,
                  descriptorWriteCount);
        return false;
    }
    if (set >= l->set_layouts.size()) {
        ICD_ERROR("%s: set %u is outside the pipeline layout's %zu set "
                  "layouts", api, set, l->set_layouts.size());
        return false;
    }
    VkDescriptorSetLayout_T* sl = l->set_layouts[set];
    if (!sl || !is_obj(&sl->h, ObjType::DescriptorSetLayout)) {
        ICD_ERROR("%s: pipeline layout set %u has an invalid descriptor set "
                  "layout", api, set);
        return false;
    }
    if ((sl->flags &
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) == 0) {
        ICD_ERROR("%s: pipeline layout set %u was not created with "
                  "VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR",
                  api, set);
        return false;
    }
    VkPipeline_T* active_pipeline =
        pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS
            ? cb->graphics_pipeline
            : cb->compute_pipeline;
    if (active_pipeline && active_pipeline->layout &&
        !pipeline_layouts_compatible(active_pipeline->layout, l)) {
        ICD_ERROR("%s: layout is not compatible with the pipeline layout of "
                  "the currently bound pipeline", api);
        return false;
    }
    return apply_push_writes(cb, pipelineBindPoint, l, set, sl,
                             pDescriptorWrites, descriptorWriteCount, api);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPushDescriptorSetKHR(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout, uint32_t set, uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet* pDescriptorWrites) {
    aurora::trace::Span trace_span(
        "vkCmdPushDescriptorSetKHR",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("set", set)
            .num("descriptorWriteCount", descriptorWriteCount));
    if (!check_recording(commandBuffer, "vkCmdPushDescriptorSetKHR")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    VkDevice_T* dev = cb->device;
    if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE &&
        pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS) {
        ICD_ERROR("vkCmdPushDescriptorSetKHR: bind point %d is not supported",
                  static_cast<int>(pipelineBindPoint));
        return;
    }
    if (!dev || dev->enabled_extensions.count("VK_KHR_push_descriptor") == 0) {
        ICD_ERROR("vkCmdPushDescriptorSetKHR: the VK_KHR_push_descriptor "
                  "extension must be enabled at device creation");
        return;
    }
    push_descriptor_set_common(cb, pipelineBindPoint, layout, set,
                               descriptorWriteCount, pDescriptorWrites,
                               "vkCmdPushDescriptorSetKHR");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPushDescriptorSet2KHR(
    VkCommandBuffer commandBuffer,
    const VkPushDescriptorSetInfoKHR* pPushDescriptorSetInfo) {
    aurora::trace::Span trace_span(
        "vkCmdPushDescriptorSet2KHR",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("set", pPushDescriptorSetInfo
                            ? pPushDescriptorSetInfo->set
                            : 0)
            .num("descriptorWriteCount",
                 pPushDescriptorSetInfo
                     ? pPushDescriptorSetInfo->descriptorWriteCount
                     : 0));
    if (!check_recording(commandBuffer, "vkCmdPushDescriptorSet2KHR")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    VkDevice_T* dev = cb->device;
    if (!maintenance6_extension_enabled(dev)) {
        ICD_ERROR("vkCmdPushDescriptorSet2KHR: the VK_KHR_maintenance6 "
                  "extension must be enabled at device creation");
        return;
    }
    if (!dev || dev->enabled_extensions.count("VK_KHR_push_descriptor") == 0) {
        ICD_ERROR("vkCmdPushDescriptorSet2KHR: VK_KHR_maintenance6 optional "
                  "push-descriptor command requires the "
                  "VK_KHR_push_descriptor extension to be enabled");
        return;
    }
    if (!pPushDescriptorSetInfo) {
        ICD_ERROR("vkCmdPushDescriptorSet2KHR: pPushDescriptorSetInfo must not "
                  "be null");
        return;
    }
    const VkPushDescriptorSetInfoKHR* info = pPushDescriptorSetInfo;
    if (info->sType != VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR) {
        ICD_ERROR("vkCmdPushDescriptorSet2KHR: VkPushDescriptorSetInfoKHR "
                  "sType must be "
                  "VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR");
        return;
    }
    if (!validate_maintenance6_info_pnext(
            info->pNext, "vkCmdPushDescriptorSet2KHR",
            "VkPushDescriptorSetInfoKHR"))
        return;
    bool graphics = false, compute = false;
    if (!maintenance6_stage_bind_points(
            info->stageFlags, "vkCmdPushDescriptorSet2KHR", &graphics,
            &compute))
        return;
    if (info->layout == VK_NULL_HANDLE) {
        ICD_ERROR("vkCmdPushDescriptorSet2KHR: layout must be a valid "
                  "VkPipelineLayout (dynamicPipelineLayout is not supported)");
        return;
    }
    if (info->descriptorWriteCount == 0) {
        ICD_ERROR("vkCmdPushDescriptorSet2KHR: descriptorWriteCount must be "
                  "greater than zero");
        return;
    }
    if (!info->pDescriptorWrites) {
        ICD_ERROR("vkCmdPushDescriptorSet2KHR: pDescriptorWrites must not be "
                  "null");
        return;
    }
    if (graphics &&
        !push_descriptor_set_common(
            cb, VK_PIPELINE_BIND_POINT_GRAPHICS, info->layout, info->set,
            info->descriptorWriteCount, info->pDescriptorWrites,
            "vkCmdPushDescriptorSet2KHR"))
        return;
    if (compute &&
        !push_descriptor_set_common(
            cb, VK_PIPELINE_BIND_POINT_COMPUTE, info->layout, info->set,
            info->descriptorWriteCount, info->pDescriptorWrites,
            "vkCmdPushDescriptorSet2KHR"))
        return;
}

static bool push_descriptor_set_with_template_common(
    VkCommandBuffer_T* cb, VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    VkPipelineLayout layout, uint32_t set, const void* pData, const char* api) {
    VkDevice_T* dev = cb->device;
    VkDescriptorUpdateTemplate_T* tmpl =
        reinterpret_cast<VkDescriptorUpdateTemplate_T*>(
            descriptorUpdateTemplate);
    bool tmpl_live = false;
    if (tmpl != nullptr) {
        std::lock_guard<std::recursive_mutex> lock(dev->descriptor_mutex);
        tmpl_live =
            std::find(dev->descriptor_update_templates.begin(),
                      dev->descriptor_update_templates.end(),
                      tmpl) != dev->descriptor_update_templates.end();
    }
    if (!tmpl_live ||
        !is_obj(&tmpl->h, ObjType::DescriptorUpdateTemplate) ||
        tmpl->device != dev) {
        ICD_ERROR("%s: invalid or destroyed template handle (or wrong device)",
                  api);
        return false;
    }
    if (tmpl->template_type !=
        VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR) {
        ICD_ERROR("%s: template was not created with PUSH_DESCRIPTORS_KHR "
                  "type", api);
        return false;
    }
    VkPipelineBindPoint bind_point = tmpl->pipeline_bind_point;
    if (bind_point != VK_PIPELINE_BIND_POINT_GRAPHICS &&
        bind_point != VK_PIPELINE_BIND_POINT_COMPUTE) {
        ICD_ERROR("%s: template pipeline bind point is invalid", api);
        return false;
    }
    if (!layout) {
        ICD_ERROR("%s: invalid pipeline layout or layout from another device",
                  api);
        return false;
    }
    VkPipelineLayout_T* l = reinterpret_cast<VkPipelineLayout_T*>(layout);
    if (!is_obj(&l->h, ObjType::PipelineLayout) || l->device != dev) {
        ICD_ERROR("%s: invalid pipeline layout or layout from another device",
                  api);
        return false;
    }
    if (!pipeline_layout_matches_snapshots(l, tmpl->pipeline_layout_sets)) {
        ICD_ERROR("%s: layout is not compatible with the layout used to "
                  "create the template", api);
        return false;
    }
    if (set != tmpl->set) {
        ICD_ERROR("%s: set %u does not match template set %u", api, set,
                  tmpl->set);
        return false;
    }
    if (set >= l->set_layouts.size()) {
        ICD_ERROR("%s: set %u is outside the pipeline layout's %zu set "
                  "layouts", api, set, l->set_layouts.size());
        return false;
    }
    VkDescriptorSetLayout_T* sl = l->set_layouts[set];
    if (!sl || !is_obj(&sl->h, ObjType::DescriptorSetLayout) ||
        (sl->flags &
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) == 0) {
        ICD_ERROR("%s: pipeline layout set %u is not a push descriptor set "
                  "layout", api, set);
        return false;
    }
    uint32_t push_set = 0;
    VkDescriptorSetLayout_T* unique_push = nullptr;
    if (!find_push_set_layout(l, &push_set, &unique_push) ||
        push_set != set || unique_push != sl) {
        ICD_ERROR("%s: set %u is not the unique push descriptor set layout in "
                  "layout", api, set);
        return false;
    }
    if (!pData) {
        ICD_ERROR("%s: pData is null", api);
        return false;
    }
    VkPipeline_T* active_pipeline =
        bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS ? cb->graphics_pipeline
                                                      : cb->compute_pipeline;
    if (active_pipeline && active_pipeline->layout &&
        !pipeline_layouts_compatible(active_pipeline->layout, l)) {
        ICD_ERROR("%s: layout is not compatible with the pipeline layout of "
                  "the currently bound pipeline", api);
        return false;
    }
    static const std::map<uint32_t, uint32_t> empty_variable_counts;
    TemplateWriteBatch batch;
    if (!build_template_writes(tmpl, empty_variable_counts, pData,
                               VK_NULL_HANDLE, api, &batch))
        return false;
    return apply_push_writes(cb, bind_point, l, set, sl, batch.writes.data(),
                             static_cast<uint32_t>(batch.writes.size()), api);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPushDescriptorSetWithTemplateKHR(
    VkCommandBuffer commandBuffer,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate, VkPipelineLayout layout,
    uint32_t set, const void* pData) {
    if (!check_recording(commandBuffer,
                         "vkCmdPushDescriptorSetWithTemplateKHR"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    VkDevice_T* dev = cb->device;
    if (!dev || dev->enabled_extensions.count("VK_KHR_push_descriptor") == 0) {
        ICD_ERROR("vkCmdPushDescriptorSetWithTemplateKHR: the "
                  "VK_KHR_push_descriptor extension must be enabled at device "
                  "creation");
        return;
    }
    if (!dev->descriptor_update_template_available) {
        ICD_ERROR("vkCmdPushDescriptorSetWithTemplateKHR: descriptor update "
                  "templates require a Vulkan 1.1 instance or the "
                  "VK_KHR_descriptor_update_template extension");
        return;
    }
    push_descriptor_set_with_template_common(
        cb, descriptorUpdateTemplate, layout, set, pData,
        "vkCmdPushDescriptorSetWithTemplateKHR");
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdPushDescriptorSetWithTemplate2KHR(
    VkCommandBuffer commandBuffer,
    const VkPushDescriptorSetWithTemplateInfoKHR*
        pPushDescriptorSetWithTemplateInfo) {
    if (!check_recording(commandBuffer,
                         "vkCmdPushDescriptorSetWithTemplate2KHR"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    VkDevice_T* dev = cb->device;
    if (!maintenance6_extension_enabled(dev)) {
        ICD_ERROR("vkCmdPushDescriptorSetWithTemplate2KHR: the "
                  "VK_KHR_maintenance6 extension must be enabled at device "
                  "creation");
        return;
    }
    if (!dev || dev->enabled_extensions.count("VK_KHR_push_descriptor") == 0) {
        ICD_ERROR("vkCmdPushDescriptorSetWithTemplate2KHR: "
                  "VK_KHR_maintenance6 optional push-descriptor command "
                  "requires the VK_KHR_push_descriptor extension to be "
                  "enabled");
        return;
    }
    if (!dev->descriptor_update_template_available) {
        ICD_ERROR("vkCmdPushDescriptorSetWithTemplate2KHR: descriptor update "
                  "templates require a Vulkan 1.1 instance or the "
                  "VK_KHR_descriptor_update_template extension");
        return;
    }
    if (!pPushDescriptorSetWithTemplateInfo) {
        ICD_ERROR("vkCmdPushDescriptorSetWithTemplate2KHR: "
                  "pPushDescriptorSetWithTemplateInfo must not be null");
        return;
    }
    const VkPushDescriptorSetWithTemplateInfoKHR* info =
        pPushDescriptorSetWithTemplateInfo;
    if (info->sType !=
        VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE_INFO_KHR) {
        ICD_ERROR("vkCmdPushDescriptorSetWithTemplate2KHR: "
                  "VkPushDescriptorSetWithTemplateInfoKHR sType must be "
                  "VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE_INFO_"
                  "KHR");
        return;
    }
    if (!validate_maintenance6_info_pnext(
            info->pNext, "vkCmdPushDescriptorSetWithTemplate2KHR",
            "VkPushDescriptorSetWithTemplateInfoKHR"))
        return;
    if (info->layout == VK_NULL_HANDLE) {
        ICD_ERROR("vkCmdPushDescriptorSetWithTemplate2KHR: layout must be a "
                  "valid VkPipelineLayout (dynamicPipelineLayout is not "
                  "supported)");
        return;
    }
    push_descriptor_set_with_template_common(
        cb, info->descriptorUpdateTemplate, info->layout, info->set,
        info->pData, "vkCmdPushDescriptorSetWithTemplate2KHR");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDescriptorBufferOffsets2EXT(
    VkCommandBuffer commandBuffer,
    const VkSetDescriptorBufferOffsetsInfoEXT* pSetDescriptorBufferOffsetsInfo) {
    (void)commandBuffer;
    (void)pSetDescriptorBufferOffsetsInfo;
    ICD_ERROR("vkCmdSetDescriptorBufferOffsets2EXT: requires "
              "VK_EXT_descriptor_buffer, which is not supported/advertised by "
              "this ICD");
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdBindDescriptorBufferEmbeddedSamplers2EXT(
    VkCommandBuffer commandBuffer,
    const VkBindDescriptorBufferEmbeddedSamplersInfoEXT*
        pBindDescriptorBufferEmbeddedSamplersInfo) {
    (void)commandBuffer;
    (void)pBindDescriptorBufferEmbeddedSamplersInfo;
    ICD_ERROR("vkCmdBindDescriptorBufferEmbeddedSamplers2EXT: requires "
              "VK_EXT_descriptor_buffer, which is not supported/advertised by "
              "this ICD");
}

static bool push_constants_common(VkCommandBuffer commandBuffer,
                                  VkPipelineLayout layout,
                                  VkShaderStageFlags stageFlags,
                                  uint32_t offset, uint32_t size,
                                  const void* pValues, const char* api) {
    if (!layout) {
        ICD_ERROR("%s: invalid pipeline layout or one from a different device",
                  api);
        return false;
    }
    VkPipelineLayout_T* pipeline_layout =
        reinterpret_cast<VkPipelineLayout_T*>(layout);
    if (!is_obj(&pipeline_layout->h, ObjType::PipelineLayout) ||
        pipeline_layout->device != commandBuffer->device) {
        ICD_ERROR("%s: invalid pipeline layout or one from a different device",
                  api);
        return false;
    }
    if (stageFlags == 0) {
        ICD_ERROR("%s: stageFlags must be non-zero", api);
        return false;
    }
    const VkShaderStageFlags supported_stages =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
        VK_SHADER_STAGE_COMPUTE_BIT;
    if (stageFlags != VK_SHADER_STAGE_ALL &&
        stageFlags != VK_SHADER_STAGE_ALL_GRAPHICS &&
        (stageFlags & ~supported_stages) != 0) {
        ICD_ERROR("%s: unsupported stageFlags 0x%x", api,
                  static_cast<unsigned>(stageFlags));
        return false;
    }
    if ((offset % 4) != 0 || (size % 4) != 0 || size == 0) {
        ICD_ERROR("%s: offset %u and size %u must be 4-byte aligned and "
                  "non-zero", api, offset, size);
        return false;
    }
    if (offset > kMaxPushConstantBytes ||
        size > kMaxPushConstantBytes - offset) {
        ICD_ERROR("%s: range [%u, %u) exceeds %u bytes", api, offset,
                  offset + size, kMaxPushConstantBytes);
        return false;
    }
    if (!pValues) {
        ICD_ERROR("%s: null data", api);
        return false;
    }
    const VkShaderStageFlags effective =
        effective_push_stage_mask(stageFlags);
    const VkShaderStageFlags stage_bits[3] = {
        VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT,
        VK_SHADER_STAGE_COMPUTE_BIT};
    for (VkShaderStageFlags bit : stage_bits) {
        if ((effective & bit) == 0) continue;
        if (!push_constant_stage_range_covered(pipeline_layout, bit, offset,
                                               offset + size)) {
            ICD_ERROR("%s: layout has no push constant range for stage 0x%x "
                      "covering [%u, %u)", api, static_cast<unsigned>(bit),
                      offset, offset + size);
            return false;
        }
    }
    // VUID-VkPushConstantsInfo-offset-01796 / vkCmdPushConstants
    // offset-01796: every stage of each push constant range overlapping the
    // updated byte range must be included in stageFlags.
    for (const VkPushConstantRange& r : pipeline_layout->push_ranges) {
        const uint32_t r_end = r.offset + r.size;
        if (offset >= r_end || r.offset >= offset + size) continue;
        const VkShaderStageFlags r_eff =
            effective_push_stage_mask(r.stageFlags);
        if ((r_eff & ~effective) != 0) {
            ICD_ERROR("%s: stageFlags 0x%x must include all stages 0x%x of "
                      "the overlapping push constant range [%u, %u)", api,
                      static_cast<unsigned>(stageFlags),
                      static_cast<unsigned>(r_eff), r.offset, r_end);
            return false;
        }
    }
    std::memcpy(commandBuffer->push + offset, pValues, size);
    return true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPushConstants(
    VkCommandBuffer commandBuffer, VkPipelineLayout layout,
    VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size,
    const void* pValues) {
    if (!check_recording(commandBuffer, "vkCmdPushConstants")) return;
    push_constants_common(commandBuffer, layout, stageFlags, offset, size,
                          pValues, "vkCmdPushConstants");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPushConstants2KHR(
    VkCommandBuffer commandBuffer,
    const VkPushConstantsInfoKHR* pPushConstantsInfo) {
    if (!check_recording(commandBuffer, "vkCmdPushConstants2KHR")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!maintenance6_extension_enabled(cb->device)) {
        ICD_ERROR("vkCmdPushConstants2KHR: the VK_KHR_maintenance6 extension "
                  "must be enabled at device creation");
        return;
    }
    if (!pPushConstantsInfo) {
        ICD_ERROR("vkCmdPushConstants2KHR: pPushConstantsInfo must not be "
                  "null");
        return;
    }
    const VkPushConstantsInfoKHR* info = pPushConstantsInfo;
    if (info->sType != VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR) {
        ICD_ERROR("vkCmdPushConstants2KHR: VkPushConstantsInfoKHR sType must "
                  "be VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR");
        return;
    }
    if (!validate_maintenance6_info_pnext(
            info->pNext, "vkCmdPushConstants2KHR", "VkPushConstantsInfoKHR"))
        return;
    if (info->layout == VK_NULL_HANDLE) {
        ICD_ERROR("vkCmdPushConstants2KHR: layout must be a valid "
                  "VkPipelineLayout (dynamicPipelineLayout is not supported)");
        return;
    }
    push_constants_common(cb, info->layout, info->stageFlags, info->offset,
                          info->size, info->pValues,
                          "vkCmdPushConstants2KHR");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDispatch(
    VkCommandBuffer commandBuffer, uint32_t groupCountX,
    uint32_t groupCountY, uint32_t groupCountZ) {
    aurora::trace::Span trace_span(
        "vkCmdDispatch",
        aurora::trace::Args()
            .num("gridX", groupCountX)
            .num("gridY", groupCountY)
            .num("gridZ", groupCountZ));
    if (!check_recording(commandBuffer, "vkCmdDispatch")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdDispatch"))
        return;
    if (!commandBuffer->compute_pipeline) {
        ICD_ERROR("vkCmdDispatch: no compute pipeline is bound");
        return;
    }
    if (commandBuffer->compute_pipeline->kind != PipelineKind::Compute) {
        ICD_ERROR("vkCmdDispatch: the bound pipeline is not a compute "
                  "pipeline");
        return;
    }
    if (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0) {
        ICD_ERROR("vkCmdDispatch: zero workgroup count");
        return;
    }
    const VkPhysicalDeviceLimits& limits = physical_device()->props.limits;
    if (groupCountX > limits.maxComputeWorkGroupCount[0] ||
        groupCountY > limits.maxComputeWorkGroupCount[1] ||
        groupCountZ > limits.maxComputeWorkGroupCount[2]) {
        ICD_ERROR("vkCmdDispatch: groupCount (%u, %u, %u) exceeds "
                  "maxComputeWorkGroupCount (%u, %u, %u)", groupCountX,
                  groupCountY, groupCountZ, limits.maxComputeWorkGroupCount[0],
                  limits.maxComputeWorkGroupCount[1],
                  limits.maxComputeWorkGroupCount[2]);
        return;
    }
    const uint64_t total_workgroups =
        static_cast<uint64_t>(groupCountX) * groupCountY * groupCountZ;
    if (total_workgroups > aurora::kAisaMaxTotalWorkgroups) {
        ICD_ERROR("vkCmdDispatch: total workgroup count %llu overflows the "
                  "32-bit workgroup index (max %llu)",
                  static_cast<unsigned long long>(total_workgroups),
                  static_cast<unsigned long long>(aurora::kAisaMaxTotalWorkgroups));
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::Dispatch;
    c.pipeline = commandBuffer->compute_pipeline;
    if (!prepare_command_descriptor_sets(
            commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipeline, &c.sets,
            "vkCmdDispatch"))
        return;
    std::memcpy(c.push, commandBuffer->push, sizeof c.push);
    c.gx = groupCountX;
    c.gy = groupCountY;
    c.gz = groupCountZ;
    trace_span.arg(aurora::trace::Args()
                       .u64("pipeline",
                            reinterpret_cast<uintptr_t>(c.pipeline))
                       .str("kernel", c.pipeline->kernel.name.c_str())
                       .num("blockX", c.pipeline->local_size[0])
                       .num("blockY", c.pipeline->local_size[1])
                       .num("blockZ", c.pipeline->local_size[2])
                       .num("workgroups",
                            static_cast<int64_t>(groupCountX) * groupCountY *
                                groupCountZ));
    if (!validate_protected_record(commandBuffer, c, "vkCmdDispatch"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDispatchIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset) {
    aurora::trace::Span trace_span(
        "vkCmdDispatchIndirect",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(buffer))
            .num("offset", static_cast<int64_t>(offset)));
    if (!check_recording(commandBuffer, "vkCmdDispatchIndirect")) return;
    if (reject_secondary_command(commandBuffer, "vkCmdDispatchIndirect")) return;
    if (!commandBuffer->compute_pipeline) {
        ICD_ERROR("vkCmdDispatchIndirect: no compute pipeline is bound");
        return;
    }
    if (commandBuffer->compute_pipeline->kind != PipelineKind::Compute) {
        ICD_ERROR("vkCmdDispatchIndirect: the bound pipeline is not a compute "
                  "pipeline");
        return;
    }
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    if (!validate_indirect_struct_range(
            b, offset, 1, 0, sizeof(VkDispatchIndirectCommand),
            "vkCmdDispatchIndirect"))
        return;
    Cmd c;
    c.kind = Cmd::Kind::Dispatch;
    c.pipeline = commandBuffer->compute_pipeline;
    if (!prepare_command_descriptor_sets(
            commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipeline, &c.sets,
            "vkCmdDispatchIndirect"))
        return;
    std::memcpy(c.push, commandBuffer->push, sizeof c.push);
    c.indirect = true;
    c.indirect_buffer = b;
    c.indirect_offset = offset;
    trace_span.arg(aurora::trace::Args()
                       .str("kernel", c.pipeline->kernel.name.c_str())
                       .num("indirect", 1));
    if (!validate_protected_record(commandBuffer, c,
                                   "vkCmdDispatchIndirect"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(
    VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkBuffer dstBuffer,
    uint32_t regionCount, const VkBufferCopy* pRegions) {
    aurora::trace::Span trace_span(
        "vkCmdCopyBuffer",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount", regionCount));
    if (!check_recording(commandBuffer, "vkCmdCopyBuffer")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdCopyBuffer")) return;
    if (regionCount > 0 && !pRegions) {
        ICD_ERROR("vkCmdCopyBuffer: regionCount %u with a null pRegions",
                  regionCount);
        return;
    }
    std::vector<VkBufferCopy> regions;
    regions.reserve(regionCount);
    for (uint32_t i = 0; i < regionCount; ++i) regions.push_back(pRegions[i]);
    record_buffer_copy(commandBuffer,
                       reinterpret_cast<VkBuffer_T*>(srcBuffer),
                       reinterpret_cast<VkBuffer_T*>(dstBuffer), regions,
                       "vkCmdCopyBuffer");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdFillBuffer(
    VkCommandBuffer commandBuffer, VkBuffer dstBuffer, VkDeviceSize dstOffset,
    VkDeviceSize size, uint32_t data) {
    aurora::trace::Span trace_span(
        "vkCmdFillBuffer",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .u64("dstOffset", dstOffset)
            .u64("size", size)
            .num("data", static_cast<int64_t>(data)));
    if (!check_recording(commandBuffer, "vkCmdFillBuffer")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdFillBuffer")) return;
    VkBuffer_T* dst = reinterpret_cast<VkBuffer_T*>(dstBuffer);
    if (!is_obj(&dst->h, ObjType::Buffer)) {
        ICD_ERROR("vkCmdFillBuffer: invalid buffer");
        return;
    }
    if (size == VK_WHOLE_SIZE) {
        if (dstOffset > dst->size) {
            ICD_ERROR("vkCmdFillBuffer: offset out of range");
            return;
        }
        // VUID-vkCmdFillBuffer-size-00003: VK_WHOLE_SIZE fills the range
        // from dstOffset to the end of the buffer rounded down to the
        // nearest 4-byte multiple.
        size = (dst->size - dstOffset) & ~static_cast<VkDeviceSize>(3);
    }
    if (dstOffset % 4 != 0 || size % 4 != 0) {
        ICD_ERROR("vkCmdFillBuffer: offset and size must be 4-byte aligned");
        return;
    }
    if (!buffer_range_ok(dst, dstOffset, size)) {
        ICD_ERROR("vkCmdFillBuffer: range out of bounds");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::FillBuffer;
    c.dst = dst;
    c.dst_offset = dstOffset;
    c.size = size;
    c.fill = data;
    if (!validate_protected_record(commandBuffer, c, "vkCmdFillBuffer"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdUpdateBuffer(
    VkCommandBuffer commandBuffer, VkBuffer dstBuffer, VkDeviceSize dstOffset,
    VkDeviceSize dataSize, const void* pData) {
    aurora::trace::Span trace_span(
        "vkCmdUpdateBuffer",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .u64("dstOffset", dstOffset)
            .u64("dataSize", dataSize));
    if (!check_recording(commandBuffer, "vkCmdUpdateBuffer")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdUpdateBuffer")) return;
    VkBuffer_T* dst = reinterpret_cast<VkBuffer_T*>(dstBuffer);
    if (!is_obj(&dst->h, ObjType::Buffer)) {
        ICD_ERROR("vkCmdUpdateBuffer: invalid buffer");
        return;
    }
    if (dataSize > 65536) {
        ICD_ERROR("vkCmdUpdateBuffer: dataSize %llu exceeds the 64 KiB limit",
                  static_cast<unsigned long long>(dataSize));
        return;
    }
    if (dataSize % 4 != 0 || dstOffset % 4 != 0) {
        ICD_ERROR("vkCmdUpdateBuffer: offset and size must be 4-byte aligned");
        return;
    }
    if (!buffer_range_ok(dst, dstOffset, dataSize)) {
        ICD_ERROR("vkCmdUpdateBuffer: range out of bounds");
        return;
    }
    if (dataSize > 0 && !pData) {
        ICD_ERROR("vkCmdUpdateBuffer: null data");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::UpdateBuffer;
    c.dst = dst;
    c.update_offset = dstOffset;
    c.update_data.assign(static_cast<const uint8_t*>(pData),
                         static_cast<const uint8_t*>(pData) + dataSize);
    if (!validate_protected_record(commandBuffer, c, "vkCmdUpdateBuffer"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
}
