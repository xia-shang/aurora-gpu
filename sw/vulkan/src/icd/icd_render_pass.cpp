// Render passes, framebuffers, samplers, and buffer views.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

// ---------------------------------------------------------------------------
// Render passes / framebuffers
// ---------------------------------------------------------------------------

static VkResult create_render_pass_impl(
    VkDevice device, const VkRenderPassCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    const std::vector<const VkSubpassDescriptionDepthStencilResolve*>&
        subpass_ds_resolves,
    const std::vector<uint32_t>& subpass_view_masks,
    const std::vector<int32_t>& subpass_view_offsets,
    bool view_local_without_multiview, VkRenderPass* pRenderPass,
    const VkRenderPassInputAttachmentAspectCreateInfo* input_aspect_refs) {
    if (!valid_device(device) || !pCreateInfo || !pRenderPass)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    const bool separate_ds = dev->separate_depth_stencil_layouts;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO) {
        ICD_ERROR("vkCreateRenderPass: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t attachment_count = pCreateInfo->attachmentCount;
    const uint32_t subpass_count = pCreateInfo->subpassCount;
    if (attachment_count > 64) {
        ICD_ERROR("vkCreateRenderPass: at most 64 attachments are supported "
                  "(got %u)", attachment_count);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (subpass_count < 1 || subpass_count > 64) {
        ICD_ERROR("vkCreateRenderPass: 1..64 subpasses are supported (got %u)",
                  subpass_count);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if ((attachment_count > 0 && !pCreateInfo->pAttachments) ||
        !pCreateInfo->pSubpasses)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->dependencyCount > 0 && !pCreateInfo->pDependencies) {
        ICD_ERROR("vkCreateRenderPass: null pDependencies with dependencyCount "
                  "%u", pCreateInfo->dependencyCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (subpass_view_masks.size() != subpass_count ||
        subpass_ds_resolves.size() != subpass_count) {
        ICD_ERROR("vkCreateRenderPass: internal subpass metadata mismatch");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // Vulkan 1.1 multiview is all-or-nothing across subpasses: either every
    // subpass has a non-zero view mask or every mask is zero.
    bool any_view_mask = false, all_view_masks = true;
    uint32_t all_view_mask = 0;
    for (uint32_t s = 0; s < subpass_count; ++s) {
        const uint32_t vm = subpass_view_masks[s];
        if ((vm & ~kMaxViewMask) != 0) {
            ICD_ERROR("vkCreateRenderPass: subpass %u viewMask 0x%x exceeds "
                      "maxMultiviewViewCount %u", s, vm,
                      kMaxMultiviewViewCount);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (vm != 0) {
            any_view_mask = true;
            all_view_mask |= vm;
        } else {
            all_view_masks = false;
        }
    }
    if (any_view_mask && !all_view_masks) {
        ICD_ERROR("vkCreateRenderPass: multiview is all-or-nothing; every "
                  "subpass view mask must be non-zero or all zero");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (any_view_mask && !dev->multiview) {
        ICD_ERROR("vkCreateRenderPass: non-zero subpass view masks require "
                  "the multiview feature to be enabled at device creation");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    std::vector<VkRenderPassAttachment> attachments(attachment_count);
    for (uint32_t i = 0; i < attachment_count; ++i)
        attachments[i].desc = pCreateInfo->pAttachments[i];

    std::vector<VkRenderSubpassDesc> subpasses(subpass_count);
    auto mark_use = [&](uint32_t s, uint32_t a, uint32_t role) {
        attachments[a].roles |= role;
        if (attachments[a].first_use == UINT32_MAX)
            attachments[a].first_use = s;
        attachments[a].last_use = s;
    };

    // ------------------------------------------------------------------
    // Parse every subpass reference list and classify attachment roles.
    // ------------------------------------------------------------------
    for (uint32_t s = 0; s < subpass_count; ++s) {
        const VkSubpassDescription& sp = pCreateInfo->pSubpasses[s];
        VkRenderSubpassDesc& sub = subpasses[s];
        sub.view_mask = subpass_view_masks[s];
        if (sp.pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS) {
            ICD_ERROR("vkCreateRenderPass: subpass %u is not a graphics "
                      "subpass", s);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (sp.flags != 0) {
            ICD_ERROR("vkCreateRenderPass: subpass %u flags 0x%x are not "
                      "supported", s, static_cast<unsigned>(sp.flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (sp.colorAttachmentCount > 4 ||
            (sp.colorAttachmentCount > 0 && !sp.pColorAttachments)) {
            ICD_ERROR("vkCreateRenderPass: subpass %u needs 0..4 colour "
                      "attachment references (got %u)", s,
                      sp.colorAttachmentCount);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        sub.declared_color_count = sp.colorAttachmentCount;
        sub.colors.resize(sp.colorAttachmentCount);
        for (uint32_t i = 0; i < sp.colorAttachmentCount; ++i) {
            const VkAttachmentReference r = sp.pColorAttachments[i];
            if (r.attachment != VK_ATTACHMENT_UNUSED) {
                if (r.attachment >= attachment_count) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u colour "
                              "reference %u attachment %u is out of range "
                              "(attachmentCount %u)", s, i, r.attachment,
                              attachment_count);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (r.layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
                    r.layout != VK_IMAGE_LAYOUT_GENERAL) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u colour "
                              "reference %u must use COLOR_ATTACHMENT_OPTIMAL "
                              "or GENERAL layout (got %d)", s, i,
                              static_cast<int>(r.layout));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                for (uint32_t j = 0; j < i; ++j)
                    if (sub.colors[j].attachment == r.attachment) {
                        ICD_ERROR("vkCreateRenderPass: subpass %u references "
                                  "colour attachment %u more than once", s,
                                  r.attachment);
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                mark_use(s, r.attachment, kAttColor);
            }
            sub.colors[i] = r;
        }
        if (sp.pResolveAttachments) {
            sub.has_resolves = true;
            sub.resolves.resize(sp.colorAttachmentCount);
            for (uint32_t i = 0; i < sp.colorAttachmentCount; ++i) {
                const VkAttachmentReference rr = sp.pResolveAttachments[i];
                if (rr.attachment == VK_ATTACHMENT_UNUSED) {
                    sub.resolves[i] = rr;
                    continue;
                }
                if (sub.colors[i].attachment == VK_ATTACHMENT_UNUSED) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u resolve "
                              "reference %u targets attachment %u but its "
                              "colour reference is VK_ATTACHMENT_UNUSED", s,
                              i, rr.attachment);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (rr.attachment >= attachment_count) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u resolve "
                              "reference %u attachment %u is out of range "
                              "(attachmentCount %u)", s, i, rr.attachment,
                              attachment_count);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (rr.layout !=
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
                    rr.layout != VK_IMAGE_LAYOUT_GENERAL) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u resolve "
                              "reference %u must use COLOR_ATTACHMENT_OPTIMAL "
                              "or GENERAL layout (got %d)", s, i,
                              static_cast<int>(rr.layout));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (rr.attachment == sub.colors[i].attachment) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u resolve "
                              "reference %u aliases its colour attachment %u",
                              s, i, rr.attachment);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                for (uint32_t j = 0; j < i; ++j)
                    if (sub.resolves[j].attachment == rr.attachment &&
                        rr.attachment != VK_ATTACHMENT_UNUSED) {
                        ICD_ERROR("vkCreateRenderPass: subpass %u resolve "
                                  "attachment %u is listed more than once",
                                  s, rr.attachment);
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                mark_use(s, rr.attachment, kAttResolve);
                sub.resolves[i] = rr;
            }
        }
        if (sp.inputAttachmentCount > 4 ||
            (sp.inputAttachmentCount > 0 && !sp.pInputAttachments) ||
            (sp.preserveAttachmentCount > 0 && !sp.pPreserveAttachments)) {
            ICD_ERROR("vkCreateRenderPass: subpass %u has malformed input/"
                      "preserve attachment arrays (inputs=%u, preserve=%u)",
                      s, sp.inputAttachmentCount,
                      sp.preserveAttachmentCount);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        sub.inputs.resize(sp.inputAttachmentCount);
        sub.input_aspects.assign(sp.inputAttachmentCount, 0);
        for (uint32_t i = 0; i < sp.inputAttachmentCount; ++i) {
            const VkAttachmentReference ir = sp.pInputAttachments[i];
            VkImageAspectFlags present = 0;
            if (ir.attachment != VK_ATTACHMENT_UNUSED) {
                if (ir.attachment >= attachment_count) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u input "
                              "attachment %u is out of range (attachmentCount "
                              "%u)", s, ir.attachment, attachment_count);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const VkAttachmentDescription& ia =
                    pCreateInfo->pAttachments[ir.attachment];
                const bool depth_fmt = is_depth_image_format(ia.format);
                if (!depth_fmt) {
                    present = VK_IMAGE_ASPECT_COLOR_BIT;
                    if (ir.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                        ir.layout != VK_IMAGE_LAYOUT_GENERAL) {
                        ICD_ERROR("vkCreateRenderPass: subpass %u colour input "
                                  "attachment %u must use "
                                  "SHADER_READ_ONLY_OPTIMAL or GENERAL layout",
                                  s, i);
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                } else {
                    present = aurora::vk11::maint::present_aspects_for_format(
                        false, format_has_depth_aspect(ia.format),
                        format_has_stencil_aspect(ia.format));
                    const VkImageLayout l = ir.layout;
                    const bool input_layout_ok =
                        l == VK_IMAGE_LAYOUT_GENERAL ||
                        l == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                        l == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
                        l == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL ||
                        l == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL ||
                        (separate_ds &&
                         (l == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
                          l == VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL));
                    if (!input_layout_ok) {
                        ICD_ERROR("vkCreateRenderPass: subpass %u depth/stencil "
                                  "input attachment %u layout %d is outside "
                                  "the read-only depth/stencil/GENERAL/"
                                  "SHADER_READ_ONLY input layouts",
                                  s, i, static_cast<int>(l));
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                }
                for (uint32_t j = 0; j < i; ++j)
                    if (sub.inputs[j].attachment == ir.attachment) {
                        ICD_ERROR("vkCreateRenderPass: subpass %u lists input "
                                  "attachment %u twice", s, ir.attachment);
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                mark_use(s, ir.attachment, kAttInput);
            }
            sub.inputs[i] = ir;
            sub.input_aspects[i] = present;
        }
        if (sp.pDepthStencilAttachment) {
            const VkAttachmentReference dr = *sp.pDepthStencilAttachment;
            sub.depth = dr;
            if (dr.attachment != VK_ATTACHMENT_UNUSED) {
                if (dr.attachment >= attachment_count) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u depth/stencil "
                              "attachment %u is out of range (attachmentCount "
                              "%u)", s, dr.attachment, attachment_count);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const bool depth_layout_ok =
                    dr.layout == VK_IMAGE_LAYOUT_GENERAL ||
                    dr.layout ==
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL ||
                    dr.layout ==
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
                    (separate_ds &&
                     (is_depth_only_layout(dr.layout) ||
                      is_stencil_only_layout(dr.layout)));
                if (!depth_layout_ok) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u depth "
                              "reference must use a valid depth/stencil layout "
                              "(got %d)", s, static_cast<int>(dr.layout));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                for (const VkAttachmentReference& cr : sub.colors)
                    if (cr.attachment == dr.attachment) {
                        ICD_ERROR("vkCreateRenderPass: subpass %u references "
                                  "attachment %u as both colour and "
                                  "depth/stencil", s, dr.attachment);
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                for (uint32_t j = 0; j < sub.resolves.size(); ++j)
                    if (sub.resolves[j].attachment == dr.attachment) {
                        ICD_ERROR("vkCreateRenderPass: subpass %u references "
                                  "attachment %u as both depth/stencil and "
                                  "resolve", s, dr.attachment);
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                sub.has_depth = true;
                mark_use(s, dr.attachment, kAttDepth);
            }
        }
        for (uint32_t i = 0; i < sp.preserveAttachmentCount; ++i) {
            const uint32_t pa = sp.pPreserveAttachments[i];
            if (pa >= attachment_count) {
                ICD_ERROR("vkCreateRenderPass: subpass %u preserve attachment "
                          "%u is outside the render pass", s, pa);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            bool used_here = false;
            for (const VkAttachmentReference& cr : sub.colors)
                if (cr.attachment == pa) used_here = true;
            for (const VkAttachmentReference& ir : sub.inputs)
                if (ir.attachment == pa) used_here = true;
            for (const VkAttachmentReference& rr : sub.resolves)
                if (rr.attachment == pa) used_here = true;
            if (sub.has_depth && sub.depth.attachment == pa) used_here = true;
            if (used_here) {
                ICD_ERROR("vkCreateRenderPass: subpass %u preserve attachment "
                          "%u is also used by the subpass", s, pa);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            for (uint32_t prev : sub.preserves)
                if (prev == pa) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u lists preserve "
                              "attachment %u twice", s, pa);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            attachments[pa].roles |= kAttPreserve;
            sub.preserves.push_back(pa);
        }
        // A subpass cannot give one attachment two different layouts.
        for (uint32_t a = 0; a < attachment_count; ++a) {
            bool have_layout = false;
            VkImageLayout seen = VK_IMAGE_LAYOUT_UNDEFINED;
            auto check_layout = [&](VkImageLayout l) -> bool {
                if (!have_layout) {
                    have_layout = true;
                    seen = l;
                    return true;
                }
                return l == seen;
            };
            for (const VkAttachmentReference& cr : sub.colors)
                if (cr.attachment == a && !check_layout(cr.layout)) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u references "
                              "attachment %u with conflicting colour layout",
                              s, a);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            if (sub.has_resolves)
                for (const VkAttachmentReference& rr : sub.resolves)
                    if (rr.attachment == a && !check_layout(rr.layout)) {
                        ICD_ERROR("vkCreateRenderPass: subpass %u references "
                                  "attachment %u with conflicting resolve "
                                  "layout", s, a);
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
            for (const VkAttachmentReference& ir : sub.inputs)
                if (ir.attachment == a && !check_layout(ir.layout)) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u references "
                              "attachment %u with conflicting input layout",
                              s, a);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            if (sub.has_depth && sub.depth.attachment == a &&
                !check_layout(sub.depth.layout)) {
                ICD_ERROR("vkCreateRenderPass: subpass %u references "
                          "attachment %u with conflicting depth/stencil "
                          "layout", s, a);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }

    if (input_aspect_refs) {
        for (uint32_t i = 0; i < input_aspect_refs->aspectReferenceCount;
             ++i) {
            const VkInputAttachmentAspectReference& ref =
                input_aspect_refs->pAspectReferences[i];
            if (ref.subpass >= subpasses.size() ||
                ref.inputAttachmentIndex >=
                    subpasses[ref.subpass].input_aspects.size()) {
                ICD_ERROR("vkCreateRenderPass: input attachment aspect "
                          "reference %u is outside the subpass input "
                          "attachments", i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            subpasses[ref.subpass].input_aspects[ref.inputAttachmentIndex] =
                ref.aspectMask;
        }
    }

    // ------------------------------------------------------------------
    // Attachment description validation (format, samples, load/store ops,
    // layouts, and initial-layout rules).
    // ------------------------------------------------------------------
    auto attachment_samples_ok = [](VkFormat format,
                                    VkSampleCountFlagBits samples) {
        if (samples != VK_SAMPLE_COUNT_1_BIT &&
            samples != VK_SAMPLE_COUNT_4_BIT &&
            samples != VK_SAMPLE_COUNT_8_BIT)
            return false;
        if (is_color_attachment_format(format)) {
            if (is_narrow_color_attachment_format(format))
                return samples == VK_SAMPLE_COUNT_1_BIT;
            if (is_rgba32f_image_format(format))
                return samples == VK_SAMPLE_COUNT_1_BIT ||
                       samples == VK_SAMPLE_COUNT_4_BIT ||
                       samples == VK_SAMPLE_COUNT_8_BIT;
            return true;
        }
        if (is_depth_image_format(format)) {
            if (samples != VK_SAMPLE_COUNT_1_BIT &&
                (format == VK_FORMAT_D16_UNORM ||
                 is_x8d24_format(format) || is_s8_uint_format(format)))
                return false;
            return true;
        }
        return false;
    };
    for (uint32_t i = 0; i < attachment_count; ++i) {
        const VkAttachmentDescription& a = attachments[i].desc;
        const uint32_t roles = attachments[i].roles;
        if (a.flags != 0) {
            ICD_ERROR("vkCreateRenderPass: attachment %u flags 0x%x are not "
                      "supported (attachment aliasing flags are outside the "
                      "bounded subset)", i, static_cast<unsigned>(a.flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const bool is_color = is_color_attachment_format(a.format);
        const bool is_depth = is_depth_image_format(a.format);
        if (!is_color && !is_depth) {
            // An attachment declared by the render pass but never referenced
            // by any subpass may use any supported image format; no
            // load/store/render operation executes for it.
            if (roles != 0 || !is_supported_image_format(a.format) ||
                a.samples != VK_SAMPLE_COUNT_1_BIT) {
                ICD_ERROR("vkCreateRenderPass: attachment %u format %d is not "
                          "a supported colour or depth/stencil attachment "
                          "format", i, static_cast<int>(a.format));
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        } else if (!attachment_samples_ok(a.format, a.samples)) {
            ICD_ERROR("vkCreateRenderPass: attachment %u format %d with "
                      "sample count %d is not supported", i,
                      static_cast<int>(a.format), static_cast<int>(a.samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((roles & kAttColor) && !is_color) {
            ICD_ERROR("vkCreateRenderPass: attachment %u format %d is not a "
                      "colour attachment format", i,
                      static_cast<int>(a.format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if ((roles & kAttResolve) && !is_color) {
            ICD_ERROR("vkCreateRenderPass: resolve attachment %u format %d is "
                      "not a colour attachment format", i,
                      static_cast<int>(a.format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if ((roles & kAttResolve) && a.samples != VK_SAMPLE_COUNT_1_BIT) {
            ICD_ERROR("vkCreateRenderPass: resolve attachment %u must be 1x "
                      "(got %d)", i, static_cast<int>(a.samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((roles & kAttDepth) && !is_depth) {
            ICD_ERROR("vkCreateRenderPass: depth/stencil attachment %u format "
                      "%d is not a depth/stencil format", i,
                      static_cast<int>(a.format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if ((roles & kAttDsResolve) && !is_depth) {
            ICD_ERROR("vkCreateRenderPass: depth/stencil resolve attachment %u "
                      "format %d is not a depth/stencil format", i,
                      static_cast<int>(a.format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if ((roles & kAttDsResolve) && a.samples != VK_SAMPLE_COUNT_1_BIT) {
            ICD_ERROR("vkCreateRenderPass: depth/stencil resolve attachment %u "
                      "must be 1x (got %d)", i,
                      static_cast<int>(a.samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((roles & kAttInput) && a.samples != VK_SAMPLE_COUNT_1_BIT) {
            ICD_ERROR("vkCreateRenderPass: input attachment %u must be 1x in "
                      "the bounded subset (got %d)", i,
                      static_cast<int>(a.samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        // Render-pass creation does not require an input attachment format to
        // have a bounded descriptor read encoding; unsupported input-read
        // formats stay valid at render-pass creation and reject loudly when
        // a shader actually binds/reads them.
        // VK_EXT_load_store_op_none has no feature struct; its load/store
        // NONE enum values are gated by the negotiated core version (store
        // NONE is core 1.3) and the enabled extension for load NONE/below
        // 1.3.  VK_ATTACHMENT_LOAD_OP_NONE_EXT never requests a clear and is
        // valid for color, depth/stencil, input-only first use and resolve
        // attachment descriptions alike; the existing CLEAR/LOAD layout rules
        // remain unchanged.
        if (!attachment_load_op_supported(dev, a.loadOp)) {
            ICD_ERROR("vkCreateRenderPass: unsupported loadOp %d on "
                      "attachment %u%s", static_cast<int>(a.loadOp), i,
                      a.loadOp == VK_ATTACHMENT_LOAD_OP_NONE_EXT
                          ? " (VK_ATTACHMENT_LOAD_OP_NONE_EXT requires "
                            "VK_EXT_load_store_op_none)"
                          : "");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!attachment_store_op_supported(dev, a.storeOp)) {
            ICD_ERROR("vkCreateRenderPass: unsupported storeOp %d on "
                      "attachment %u%s", static_cast<int>(a.storeOp), i,
                      a.storeOp == VK_ATTACHMENT_STORE_OP_NONE_EXT
                          ? " (VK_ATTACHMENT_STORE_OP_NONE requires Vulkan "
                            "1.3 or VK_EXT_load_store_op_none)"
                          : "");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!attachment_load_op_supported(dev, a.stencilLoadOp)) {
            ICD_ERROR("vkCreateRenderPass: unsupported stencilLoadOp %d on "
                      "attachment %u%s", static_cast<int>(a.stencilLoadOp), i,
                      a.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_NONE_EXT
                          ? " (VK_ATTACHMENT_LOAD_OP_NONE_EXT requires "
                            "VK_EXT_load_store_op_none)"
                          : "");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!attachment_store_op_supported(dev, a.stencilStoreOp)) {
            ICD_ERROR("vkCreateRenderPass: unsupported stencilStoreOp %d on "
                      "attachment %u%s", static_cast<int>(a.stencilStoreOp),
                      i, a.stencilStoreOp ==
                                 VK_ATTACHMENT_STORE_OP_NONE_EXT
                             ? " (VK_ATTACHMENT_STORE_OP_NONE requires "
                               "Vulkan 1.3 or VK_EXT_load_store_op_none)"
                             : "");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (is_depth) {
            if (!is_supported_depth_layout(a.initialLayout, separate_ds) ||
                !is_supported_depth_layout(a.finalLayout, separate_ds) ||
                a.initialLayout ==
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
                a.finalLayout ==
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                ICD_ERROR("vkCreateRenderPass: depth attachment %u layouts %d "
                          "-> %d are outside the supported depth/stencil "
                          "layouts", i, static_cast<int>(a.initialLayout),
                          static_cast<int>(a.finalLayout));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        } else {
            if (!is_supported_color_layout(a.initialLayout) ||
                !is_supported_color_layout(a.finalLayout)) {
                ICD_ERROR("vkCreateRenderPass: colour attachment %u layouts %d "
                          "-> %d are outside the graphics subset", i,
                          static_cast<int>(a.initialLayout),
                          static_cast<int>(a.finalLayout));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (roles == 0) {
            // An attachment declared but never referenced by a subpass is
            // legal; no load/store operations execute for it.
        }
    }

    // ------------------------------------------------------------------
    // Per-subpass semantic validation: sample counts, resolves, input
    // attachments, depth/stencil resolve, and load-op layout rules.
    // ------------------------------------------------------------------
    bool has_color = false, has_depth = false, has_resolve = false;
    bool has_ds_resolve = false;
    for (uint32_t s = 0; s < subpass_count; ++s) {
        VkRenderSubpassDesc& sub = subpasses[s];
        VkSampleCountFlagBits sub_samples = VK_SAMPLE_COUNT_1_BIT;
        bool samples_set = false;
        for (uint32_t i = 0; i < sub.colors.size(); ++i) {
            if (sub.colors[i].attachment == VK_ATTACHMENT_UNUSED) continue;
            const uint32_t a = sub.colors[i].attachment;
            const VkAttachmentDescription& d = attachments[a].desc;
            if (i > 0 && d.format == VK_FORMAT_R16G16B16A16_UNORM &&
                d.samples != VK_SAMPLE_COUNT_1_BIT) {
                ICD_ERROR("vkCreateRenderPass: subpass %u colour attachment %u "
                          "RGBA16_UNORM is only supported at colour slot 0 for "
                          "MSAA attachments", s, i);
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            if (!samples_set) {
                sub_samples = d.samples;
                samples_set = true;
            } else if (d.samples != sub_samples) {
                ICD_ERROR("vkCreateRenderPass: subpass %u colour attachments "
                          "must share one sample count (got %d and %d)", s,
                          static_cast<int>(sub_samples),
                          static_cast<int>(d.samples));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (sub.has_resolves && i < sub.resolves.size() &&
                sub.resolves[i].attachment != VK_ATTACHMENT_UNUSED) {
                const uint32_t ra = sub.resolves[i].attachment;
                const VkAttachmentDescription& rd = attachments[ra].desc;
                if (d.samples == VK_SAMPLE_COUNT_1_BIT) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u resolve slot %u "
                              "requires a multisampled colour attachment", s,
                              i);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (rd.samples != VK_SAMPLE_COUNT_1_BIT) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u resolve "
                              "attachment %u must be 1x", s, ra);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (rd.format != d.format) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u resolve "
                              "attachment %u format %d must match colour "
                              "attachment %u format %d", s, ra,
                              static_cast<int>(rd.format), a,
                              static_cast<int>(d.format));
                    return VK_ERROR_FORMAT_NOT_SUPPORTED;
                }
                has_resolve = true;
            }
        }
        if (sub.has_depth) {
            const uint32_t da = sub.depth.attachment;
            const VkAttachmentDescription& dd = attachments[da].desc;
            if (!samples_set) {
                sub_samples = dd.samples;
                samples_set = true;
            } else if (dd.samples != sub_samples) {
                ICD_ERROR("vkCreateRenderPass: subpass %u depth attachment %u "
                          "sample count %d does not match colour sample count "
                          "%d", s, da, static_cast<int>(dd.samples),
                          static_cast<int>(sub_samples));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        sub.samples = samples_set ? sub_samples : VK_SAMPLE_COUNT_1_BIT;

        // Input attachments must be colour or depth/stencil attachment
        // formats.  loadOp CLEAR is invalid when the first use of an
        // attachment is input-only in this subpass (VUID 00846).
        for (uint32_t i = 0; i < sub.inputs.size(); ++i) {
            if (sub.inputs[i].attachment == VK_ATTACHMENT_UNUSED) continue;
            const uint32_t a = sub.inputs[i].attachment;
            const VkAttachmentDescription& d = attachments[a].desc;
            if (!is_color_attachment_format(d.format) &&
                !is_depth_image_format(d.format)) {
                ICD_ERROR("vkCreateRenderPass: subpass %u input attachment %u "
                          "format %d is not a colour or depth/stencil format",
                          s, a, static_cast<int>(d.format));
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            // VUID-VkSubpassDescription-loadOp-00846.
            if (attachments[a].first_use == s &&
                d.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
                bool also_color_or_depth = false;
                for (const VkAttachmentReference& cr : sub.colors)
                    if (cr.attachment == a) also_color_or_depth = true;
                if (sub.has_depth && sub.depth.attachment == a)
                    also_color_or_depth = true;
                if (!also_color_or_depth) {
                    ICD_ERROR("vkCreateRenderPass: attachment %u has loadOp "
                              "CLEAR but its first use in subpass %u is as an "
                              "input attachment only", a, s);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
        }

        // VUID clear-load-op first use layout restriction and input-only
        // loadOp CLEAR are also checked for colour/depth refs via the first
        // use layout helper below.

        // Depth/stencil resolve (render pass 2 pNext).
        const VkSubpassDescriptionDepthStencilResolve* dsr =
            subpass_ds_resolves[s];
        if (dsr) {
            if (dsr->sType !=
                VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE) {
                ICD_ERROR("vkCreateRenderPass: subpass %u depth/stencil "
                          "resolve has a bad sType", s);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!dsr->pDepthStencilResolveAttachment) {
                // A missing reference indicates no depth/stencil resolve for
                // the subpass (VkSubpassDescriptionDepthStencilResolve).
            } else {
            const VkAttachmentReference2* dref2 =
                dsr->pDepthStencilResolveAttachment;
            const VkAttachmentReference dref{dref2->attachment,
                                             dref2->layout};
            if (dref.attachment != VK_ATTACHMENT_UNUSED) {
                if (!sub.has_depth) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u has a "
                              "depth/stencil resolve attachment but no active "
                              "depth/stencil attachment", s);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (dref.attachment >= attachment_count) {
                    ICD_ERROR("vkCreateRenderPass: subpass %u depth/stencil "
                              "resolve attachment %u is out of range", s,
                              dref.attachment);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const uint32_t da = sub.depth.attachment;
                const VkAttachmentDescription& dd = attachments[da].desc;
                const VkAttachmentDescription& rd =
                    attachments[dref.attachment].desc;
                if (dd.format == VK_FORMAT_D16_UNORM) {
                    ICD_ERROR("vkCreateRenderPass: D16_UNORM depth resolve is "
                              "not supported");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (sub.samples != VK_SAMPLE_COUNT_4_BIT &&
                    sub.samples != VK_SAMPLE_COUNT_8_BIT) {
                    ICD_ERROR("vkCreateRenderPass: depth/stencil resolve "
                              "requires a 4x or 8x depth attachment");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (dref.attachment == da) {
                    ICD_ERROR("vkCreateRenderPass: depth/stencil resolve "
                              "attachment must not alias the depth attachment");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const bool layout_ok =
                    dref.layout == VK_IMAGE_LAYOUT_GENERAL ||
                    dref.layout ==
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL ||
                    (separate_ds &&
                     (is_depth_only_layout(dref.layout) ||
                      is_stencil_only_layout(dref.layout) ||
                      dref.layout ==
                          VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL));
                if (!layout_ok) {
                    ICD_ERROR("vkCreateRenderPass: depth/stencil resolve "
                              "reference layout %d is invalid",
                              static_cast<int>(dref.layout));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (dref2->pNext) {
                    const VkBaseInStructure* b =
                        reinterpret_cast<const VkBaseInStructure*>(
                            dref2->pNext);
                    if (!separate_ds ||
                        b->sType != VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_STENCIL_LAYOUT ||
                        b->pNext) {
                        ICD_ERROR("vkCreateRenderPass: unsupported "
                                  "depth/stencil resolve reference pNext "
                                  "(requires separateDepthStencilLayouts and "
                                  "one VkAttachmentReferenceStencilLayout)");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    const auto* sl =
                        reinterpret_cast<
                            const VkAttachmentReferenceStencilLayout*>(b);
                    if (sl->stencilLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                        !is_stencil_aspect_layout(sl->stencilLayout, true)) {
                        ICD_ERROR("vkCreateRenderPass: depth/stencil resolve "
                                  "stencilLayout %d is invalid",
                                  static_cast<int>(sl->stencilLayout));
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                }
                if (rd.format != dd.format ||
                    rd.samples != VK_SAMPLE_COUNT_1_BIT) {
                    ICD_ERROR("vkCreateRenderPass: depth/stencil resolve "
                              "attachment %u must be 1x with the matching "
                              "depth format (format %d vs %d, samples %d)",
                              dref.attachment, static_cast<int>(rd.format),
                              static_cast<int>(dd.format),
                              static_cast<int>(rd.samples));
                    return VK_ERROR_FORMAT_NOT_SUPPORTED;
                }
                uint32_t dmode = 0, smode = 0;
                if (!resolve_mode_code(dsr->depthResolveMode, false, &dmode)) {
                    ICD_ERROR("vkCreateRenderPass: unsupported depthResolveMode "
                              "0x%x",
                              static_cast<unsigned>(dsr->depthResolveMode));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (!resolve_mode_code(dsr->stencilResolveMode, true,
                                       &smode)) {
                    ICD_ERROR("vkCreateRenderPass: unsupported stencilResolve"
                              "Mode 0x%x (stencil supports SAMPLE_ZERO/MIN/MAX; "
                              "AVERAGE is rejected loudly)",
                              static_cast<unsigned>(
                                  dsr->stencilResolveMode));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (dmode == 0 && smode == 0) {
                    ICD_ERROR("vkCreateRenderPass: depthResolveMode and "
                              "stencilResolveMode must not both be NONE");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                sub.ds_resolve.enabled = true;
                sub.ds_resolve.attachment = dref;
                sub.ds_resolve.depth_mode = dmode;
                sub.ds_resolve.stencil_mode = smode;
                mark_use(s, dref.attachment, kAttDsResolve);
                has_ds_resolve = true;
            }
            // When pDepthStencilResolveAttachment is NULL or names
            // VK_ATTACHMENT_UNUSED, no resolve operation is performed and the
            // resolve mode fields are ignored (the mode VUIDs apply only when
            // the resolve attachment is active).
            }
        }
    }

    // Validate loadOp/stencilLoadOp CLEAR first-use layouts for every
    // attachment used by at least one subpass.
    for (uint32_t a = 0; a < attachment_count; ++a) {
        const VkRenderPassAttachment& att = attachments[a];
        if (att.first_use == UINT32_MAX) continue;
        const VkSubpassDescription& sp = pCreateInfo->pSubpasses[att.first_use];
        auto first_use_layout_bad = [&](VkImageLayout l) {
            return l == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                   l == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
                   l ==
                       VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL ||
                   l ==
                       VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL;
        };
        if (att.desc.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
            att.desc.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            bool bad = false;
            for (uint32_t i = 0; i < sp.colorAttachmentCount; ++i)
                if (sp.pColorAttachments[i].attachment == a &&
                    first_use_layout_bad(sp.pColorAttachments[i].layout))
                    bad = true;
            for (uint32_t i = 0; i < sp.inputAttachmentCount; ++i)
                if (sp.pInputAttachments[i].attachment == a &&
                    first_use_layout_bad(sp.pInputAttachments[i].layout))
                    bad = true;
            if (sp.pResolveAttachments)
                for (uint32_t i = 0; i < sp.colorAttachmentCount; ++i)
                    if (sp.pResolveAttachments[i].attachment == a &&
                        first_use_layout_bad(sp.pResolveAttachments[i].layout))
                        bad = true;
            if (sp.pDepthStencilAttachment &&
                sp.pDepthStencilAttachment->attachment == a &&
                first_use_layout_bad(sp.pDepthStencilAttachment->layout))
                bad = true;
            if (subpasses[att.first_use].ds_resolve.enabled &&
                subpasses[att.first_use].ds_resolve.attachment.attachment == a &&
                first_use_layout_bad(
                    subpasses[att.first_use].ds_resolve.attachment.layout))
                bad = true;
            if (bad) {
                ICD_ERROR("vkCreateRenderPass: attachment %u has loadOp CLEAR "
                          "but its first use in subpass %u specifies a "
                          "read-only layout", a, att.first_use);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }

    for (uint32_t a = 0; a < attachment_count; ++a) {
        if (attachments[a].roles & kAttColor) has_color = true;
        if (attachments[a].roles & (kAttDepth | kAttDsResolve))
            has_depth = true;
    }
    if (any_view_mask) {
        for (const VkRenderSubpassDesc& sub : subpasses) {
            if (sub.samples == VK_SAMPLE_COUNT_8_BIT) {
                ICD_ERROR("vkCreateRenderPass: 8x multisampled multiview "
                          "attachments are not supported (1x/4x layered MSAA "
                          "only)");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }

    if (!subpass_view_offsets.empty() &&
        subpass_view_offsets.size() != pCreateInfo->dependencyCount) {
        ICD_ERROR("vkCreateRenderPass: internal view-offset count mismatch");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    for (uint32_t i = 0; i < pCreateInfo->dependencyCount; ++i) {
        const VkSubpassDependency& d = pCreateInfo->pDependencies[i];
        std::string derr;
        if (!validate_subpass_dependency(
                d, subpass_count, i, "vkCreateRenderPass",
                any_view_mask || view_local_without_multiview, &derr)) {
            ICD_ERROR("%s", derr.c_str());
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const int32_t view_offset = subpass_view_offsets.empty()
                                        ? 0
                                        : subpass_view_offsets[i];
        if (view_offset != 0 &&
            (d.dependencyFlags & VK_DEPENDENCY_VIEW_LOCAL_BIT) == 0) {
            ICD_ERROR("vkCreateRenderPass: non-zero multiview viewOffset %d "
                      "requires VK_DEPENDENCY_VIEW_LOCAL_BIT on dependency %u",
                      view_offset, i);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (view_offset != 0 && d.srcSubpass == d.dstSubpass) {
            ICD_ERROR("vkCreateRenderPass: non-zero multiview viewOffset %d "
                      "is invalid on self-dependency %u",
                      view_offset, i);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (d.srcSubpass == d.dstSubpass &&
            d.srcSubpass < subpass_count) {
            const uint32_t mask = subpass_view_masks[d.srcSubpass];
            if (__builtin_popcount(mask) > 1 &&
                (d.dependencyFlags & VK_DEPENDENCY_VIEW_LOCAL_BIT) == 0) {
                ICD_ERROR("vkCreateRenderPass: subpass %u self-dependency "
                          "with multiple views requires "
                          "VK_DEPENDENCY_VIEW_LOCAL_BIT", d.srcSubpass);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }

    VkRenderPass_T* rp = new_obj_alloc<VkRenderPass_T>(pAllocator);
    if (!rp) return VK_ERROR_OUT_OF_HOST_MEMORY;
    rp->h.type = ObjType::RenderPass;
    rp->device = dev;
    rp->attachments = std::move(attachments);
    rp->subpasses = std::move(subpasses);
    rp->multiview = any_view_mask;
    rp->all_view_mask = all_view_mask;
    rp->has_color = has_color;
    rp->has_depth = has_depth;
    rp->has_resolve = has_resolve;
    rp->has_ds_resolve = has_ds_resolve;
    if (pCreateInfo->dependencyCount)
        rp->dependencies.assign(
            pCreateInfo->pDependencies,
            pCreateInfo->pDependencies + pCreateInfo->dependencyCount);
    *pRenderPass = reinterpret_cast<VkRenderPass>(rp);
    return VK_SUCCESS;
}


extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateRenderPass(
    VkDevice device, const VkRenderPassCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    if (!pCreateInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO) {
        ICD_ERROR("vkCreateRenderPass: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->subpassCount < 1 || pCreateInfo->subpassCount > 64) {
        ICD_ERROR("vkCreateRenderPass: 1..64 subpasses are supported (got %u)",
                  pCreateInfo->subpassCount);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t subpass_count = pCreateInfo->subpassCount;
    std::vector<uint32_t> view_masks(subpass_count, 0);
    std::vector<int32_t> view_offsets;
    const VkRenderPassMultiviewCreateInfo* mv = nullptr;
    const VkRenderPassInputAttachmentAspectCreateInfo* ia_aspects = nullptr;
    int rp_chain_count = 0;
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         b; b = b->pNext) {
        if (++rp_chain_count > 64) {
            ICD_ERROR("vkCreateRenderPass: malformed or cyclic pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (b->sType ==
            VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO) {
            if (mv) {
                ICD_ERROR("vkCreateRenderPass: duplicate "
                          "VkRenderPassMultiviewCreateInfo in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            mv = reinterpret_cast<const VkRenderPassMultiviewCreateInfo*>(b);
        } else if (b->sType ==
                   VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO) {
            if (ia_aspects) {
                ICD_ERROR("vkCreateRenderPass: duplicate "
                          "VkRenderPassInputAttachmentAspectCreateInfo in "
                          "pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            ia_aspects = reinterpret_cast<
                const VkRenderPassInputAttachmentAspectCreateInfo*>(b);
        } else {
            ICD_ERROR("vkCreateRenderPass: unsupported pNext structure sType "
                      "%u", static_cast<unsigned>(b->sType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    // VK_KHR_maintenance2 / core 1.1 input-attachment aspect maintenance
    // rules: every aspect reference must name a declared non-unused input
    // attachment and only aspects present in that attachment's format.  The
    // bounded input-attachment path reads colour aspects only, so depth/
    // stencil aspect references reject loudly.
    if (ia_aspects) {
        if (!device_has_maintenance2(
                reinterpret_cast<VkDevice_T*>(device))) {
            ICD_ERROR("vkCreateRenderPass: "
                      "VkRenderPassInputAttachmentAspectCreateInfo requires "
                      "Vulkan 1.1 or VK_KHR_maintenance2");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (ia_aspects->aspectReferenceCount == 0 ||
            !ia_aspects->pAspectReferences) {
            ICD_ERROR("vkCreateRenderPass: "
                      "VkRenderPassInputAttachmentAspectCreateInfo requires "
                      "a non-zero aspectReferenceCount and non-null "
                      "pAspectReferences");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (uint32_t i = 0; i < ia_aspects->aspectReferenceCount; ++i) {
            const VkInputAttachmentAspectReference& ref =
                ia_aspects->pAspectReferences[i];
            if (ref.subpass >= subpass_count) {
                ICD_ERROR("vkCreateRenderPass: input attachment aspect "
                          "reference %u subpass %u is outside 0..%u", i,
                          ref.subpass, subpass_count - 1);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            const VkSubpassDescription& sp =
                pCreateInfo->pSubpasses[ref.subpass];
            if (ref.inputAttachmentIndex >= sp.inputAttachmentCount ||
                !sp.pInputAttachments) {
                ICD_ERROR("vkCreateRenderPass: input attachment aspect "
                          "reference %u index %u is outside subpass %u's "
                          "inputAttachmentCount %u", i,
                          ref.inputAttachmentIndex, ref.subpass,
                          sp.inputAttachmentCount);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            const VkAttachmentReference& ir =
                sp.pInputAttachments[ref.inputAttachmentIndex];
            if (ir.attachment == VK_ATTACHMENT_UNUSED ||
                ir.attachment >= pCreateInfo->attachmentCount) {
                ICD_ERROR("vkCreateRenderPass: input attachment aspect "
                          "reference %u targets an unused or out-of-range "
                          "attachment", i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            const VkFormat fmt =
                pCreateInfo->pAttachments[ir.attachment].format;
            const bool ds_format =
                format_has_depth_aspect(fmt) ||
                format_has_stencil_aspect(fmt);
            const VkImageAspectFlags present =
                ds_format
                    ? aurora::vk11::maint::present_aspects_for_format(
                          false, format_has_depth_aspect(fmt),
                          format_has_stencil_aspect(fmt))
                    : VK_IMAGE_ASPECT_COLOR_BIT;
            if (!aurora::vk11::maint::input_attachment_aspect_mask_ok(
                    ref.aspectMask, present)) {
                ICD_ERROR("vkCreateRenderPass: input attachment aspect "
                          "reference %u aspectMask 0x%x is not a non-empty "
                          "subset of attachment %u format %d's present "
                          "aspects 0x%x", i,
                          static_cast<unsigned>(ref.aspectMask),
                          ir.attachment, static_cast<int>(fmt),
                          static_cast<unsigned>(present));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }
    if (mv) {
        if (mv->subpassCount != 0) {
            if (mv->subpassCount != subpass_count || !mv->pViewMasks) {
                ICD_ERROR("vkCreateRenderPass: "
                          "VkRenderPassMultiviewCreateInfo subpassCount %u "
                          "must equal render-pass subpassCount %u and pViewMasks "
                          "must be non-null",
                          mv->subpassCount, subpass_count);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            std::memcpy(view_masks.data(), mv->pViewMasks,
                        static_cast<size_t>(subpass_count) * sizeof(uint32_t));
        }
        if (mv->dependencyCount != 0) {
            if (mv->dependencyCount != pCreateInfo->dependencyCount ||
                !mv->pViewOffsets) {
                ICD_ERROR("vkCreateRenderPass: "
                          "VkRenderPassMultiviewCreateInfo dependencyCount %u "
                          "must equal render-pass dependencyCount %u and "
                          "pViewOffsets must be non-null",
                          mv->dependencyCount, pCreateInfo->dependencyCount);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            view_offsets.assign(mv->pViewOffsets,
                                mv->pViewOffsets + mv->dependencyCount);
        }
        bool any_mask = false;
        for (uint32_t m : view_masks) if (m != 0) any_mask = true;
        if (!any_mask && mv->correlationMaskCount != 0) {
            ICD_ERROR("vkCreateRenderPass: correlationMaskCount %u requires "
                      "non-zero multiview view masks",
                      mv->correlationMaskCount);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (mv->correlationMaskCount != 0) {
            if (!mv->pCorrelationMasks) {
                ICD_ERROR("vkCreateRenderPass: correlationMaskCount %u with "
                          "null pCorrelationMasks",
                          mv->correlationMaskCount);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            uint32_t seen = 0;
            for (uint32_t i = 0; i < mv->correlationMaskCount; ++i) {
                const uint32_t cm = mv->pCorrelationMasks[i];
                if ((cm & ~kMaxViewMask) != 0) {
                    ICD_ERROR("vkCreateRenderPass: correlation mask 0x%x is "
                              "outside maxMultiviewViewCount %u", cm,
                              kMaxMultiviewViewCount);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if ((seen & cm) != 0) {
                    ICD_ERROR("vkCreateRenderPass: correlation mask 0x%x "
                              "overlaps an earlier correlation mask", cm);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                seen |= cm;
            }
        }
    }
    std::vector<const VkSubpassDescriptionDepthStencilResolve*> no_ds_resolve(
        subpass_count, nullptr);
    // Legacy vkCreateRenderPass without VkRenderPassMultiviewCreateInfo has
    // no view masks and no VUID forbidding VIEW_LOCAL_BIT; keep it accepted
    // (the synchronous backend trivially satisfies one-view ordering).  When
    // a multiview create-info is present with all-zero masks, 02514 rejects it
    // through any_view_mask == false and view_local_without_multiview == false.
    return create_render_pass_impl(device, pCreateInfo, pAllocator,
                                   no_ds_resolve, view_masks, view_offsets,
                                   mv == nullptr, pRenderPass, ia_aspects);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateRenderPass2(
    VkDevice device, const VkRenderPassCreateInfo2* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    if (!valid_device(device) || !pCreateInfo || !pRenderPass)
        return VK_ERROR_INITIALIZATION_FAILED;
    const bool separate_ds =
        reinterpret_cast<VkDevice_T*>(device)->separate_depth_stencil_layouts;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2) {
        ICD_ERROR("vkCreateRenderPass2: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    const VkRenderPassInputAttachmentAspectCreateInfo* rp2_ia_aspects =
        nullptr;
    bool rp2_creation_control_seen = false;
    bool rp2_disallow_merging = false;
    VkRenderPassCreationFeedbackInfoEXT* rp2_feedback = nullptr;
    bool rp2_feedback_seen = false;
    int rp2_chain_count = 0;
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         b; b = b->pNext) {
        if (++rp2_chain_count > 64) {
            ICD_ERROR("vkCreateRenderPass2: malformed or cyclic pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (b->sType ==
            VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO) {
            if (rp2_ia_aspects) {
                ICD_ERROR("vkCreateRenderPass2: duplicate "
                          "VkRenderPassInputAttachmentAspectCreateInfo in "
                          "pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            rp2_ia_aspects =
                reinterpret_cast<const VkRenderPassInputAttachmentAspectCreateInfo*>(
                    b);
        } else if (b->sType ==
                   VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT) {
            if (!dev->subpass_merge_feedback) {
                ICD_ERROR("vkCreateRenderPass2: "
                          "VkRenderPassCreationControlEXT requires the "
                          "VK_EXT_subpass_merge_feedback extension and "
                          "subpassMergeFeedback feature to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (rp2_creation_control_seen) {
                ICD_ERROR("vkCreateRenderPass2: duplicate "
                          "VkRenderPassCreationControlEXT in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const auto* control =
                reinterpret_cast<const VkRenderPassCreationControlEXT*>(b);
            if (control->disallowMerging != VK_FALSE &&
                control->disallowMerging != VK_TRUE) {
                ICD_ERROR("vkCreateRenderPass2: "
                          "VkRenderPassCreationControlEXT disallowMerging "
                          "must be a boolean value");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            rp2_creation_control_seen = true;
            rp2_disallow_merging = control->disallowMerging == VK_TRUE;
        } else if (b->sType ==
                   VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_FEEDBACK_CREATE_INFO_EXT) {
            if (!dev->subpass_merge_feedback) {
                ICD_ERROR("vkCreateRenderPass2: "
                          "VkRenderPassCreationFeedbackCreateInfoEXT requires "
                          "the VK_EXT_subpass_merge_feedback extension and "
                          "subpassMergeFeedback feature to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (rp2_feedback_seen) {
                ICD_ERROR("vkCreateRenderPass2: duplicate "
                          "VkRenderPassCreationFeedbackCreateInfoEXT in "
                          "pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const auto* feedback =
                reinterpret_cast<
                    const VkRenderPassCreationFeedbackCreateInfoEXT*>(b);
            if (!feedback->pRenderPassFeedback) {
                ICD_ERROR("vkCreateRenderPass2: "
                          "VkRenderPassCreationFeedbackCreateInfoEXT has a "
                          "null pRenderPassFeedback");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            rp2_feedback_seen = true;
            rp2_feedback = feedback->pRenderPassFeedback;
        } else {
            ICD_ERROR("vkCreateRenderPass2: unsupported pNext structure sType "
                      "%u", static_cast<unsigned>(b->sType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (pCreateInfo->attachmentCount > 64) {
        ICD_ERROR("vkCreateRenderPass2: at most 64 attachments are supported "
                  "(got %u)", pCreateInfo->attachmentCount);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->subpassCount < 1 || pCreateInfo->subpassCount > 64) {
        ICD_ERROR("vkCreateRenderPass2: 1..64 subpasses are supported "
                  "(got %u)", pCreateInfo->subpassCount);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if ((pCreateInfo->attachmentCount > 0 && !pCreateInfo->pAttachments) ||
        !pCreateInfo->pSubpasses)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (rp2_ia_aspects) {
        if (!device_has_maintenance2(reinterpret_cast<VkDevice_T*>(device))) {
            ICD_ERROR("vkCreateRenderPass2: "
                      "VkRenderPassInputAttachmentAspectCreateInfo requires "
                      "Vulkan 1.1 or VK_KHR_maintenance2");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (rp2_ia_aspects->aspectReferenceCount == 0 ||
            !rp2_ia_aspects->pAspectReferences) {
            ICD_ERROR("vkCreateRenderPass2: "
                      "VkRenderPassInputAttachmentAspectCreateInfo requires a "
                      "non-zero aspectReferenceCount and non-null "
                      "pAspectReferences");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (uint32_t i = 0; i < rp2_ia_aspects->aspectReferenceCount; ++i) {
            const VkInputAttachmentAspectReference& ref =
                rp2_ia_aspects->pAspectReferences[i];
            if (ref.subpass >= pCreateInfo->subpassCount) {
                ICD_ERROR("vkCreateRenderPass2: input attachment aspect "
                          "reference %u subpass %u is outside the render pass",
                          i, ref.subpass);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            const VkSubpassDescription2& sp =
                pCreateInfo->pSubpasses[ref.subpass];
            if (ref.inputAttachmentIndex >= sp.inputAttachmentCount ||
                !sp.pInputAttachments) {
                ICD_ERROR("vkCreateRenderPass2: input attachment aspect "
                          "reference %u index %u is outside subpass %u's "
                          "inputAttachmentCount %u", i,
                          ref.inputAttachmentIndex, ref.subpass,
                          sp.inputAttachmentCount);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            const VkAttachmentReference2& ir =
                sp.pInputAttachments[ref.inputAttachmentIndex];
            if (ir.attachment == VK_ATTACHMENT_UNUSED ||
                ir.attachment >= pCreateInfo->attachmentCount) {
                ICD_ERROR("vkCreateRenderPass2: input attachment aspect "
                          "reference %u targets an unused or out-of-range "
                          "attachment", i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            const VkFormat fmt =
                pCreateInfo->pAttachments[ir.attachment].format;
            if (ref.aspectMask == 0 ||
                (ref.aspectMask & ~VK_IMAGE_ASPECT_COLOR_BIT) != 0 ||
                !is_color_attachment_format(fmt)) {
                ICD_ERROR("vkCreateRenderPass2: input attachment aspect "
                          "reference %u aspectMask 0x%x is not a supported "
                          "colour aspect for attachment %u format %d", i,
                          static_cast<unsigned>(ref.aspectMask),
                          ir.attachment, static_cast<int>(fmt));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }
    if (pCreateInfo->correlatedViewMaskCount != 0) {
        if (!pCreateInfo->pCorrelatedViewMasks) {
            ICD_ERROR("vkCreateRenderPass2: correlatedViewMaskCount %u with "
                      "null pCorrelatedViewMasks",
                      pCreateInfo->correlatedViewMaskCount);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        uint32_t seen = 0;
        for (uint32_t i = 0; i < pCreateInfo->correlatedViewMaskCount; ++i) {
            const uint32_t cm = pCreateInfo->pCorrelatedViewMasks[i];
            if ((cm & ~kMaxViewMask) != 0) {
                ICD_ERROR("vkCreateRenderPass2: correlated view mask 0x%x is "
                          "outside maxMultiviewViewCount %u", cm,
                          kMaxMultiviewViewCount);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if ((seen & cm) != 0) {
                ICD_ERROR("vkCreateRenderPass2: correlated view mask 0x%x "
                          "overlaps an earlier correlated view mask", cm);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            seen |= cm;
        }
    }
    std::vector<VkAttachmentDescription> atts(pCreateInfo->attachmentCount);
    for (uint32_t i = 0; i < pCreateInfo->attachmentCount; ++i) {
        const VkAttachmentDescription2& a = pCreateInfo->pAttachments[i];
        if (a.sType != VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2) {
            ICD_ERROR("vkCreateRenderPass2: attachment %u has a bad sType",
                      i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (a.pNext) {
            const VkBaseInStructure* b =
                reinterpret_cast<const VkBaseInStructure*>(a.pNext);
            if (!separate_ds ||
                b->sType !=
                    VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT ||
                b->pNext) {
                ICD_ERROR("vkCreateRenderPass2: attachment %u pNext is not "
                          "supported (only a single "
                          "VkAttachmentDescriptionStencilLayout with "
                          "separateDepthStencilLayouts)", i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            const auto* sl =
                reinterpret_cast<const VkAttachmentDescriptionStencilLayout*>(
                    b);
            if (!is_stencil_image_format(a.format) ||
                !is_stencil_aspect_layout(sl->stencilInitialLayout, true) ||
                !is_stencil_aspect_layout(sl->stencilFinalLayout, true)) {
                ICD_ERROR("vkCreateRenderPass2: attachment %u stencil layouts "
                          "%d -> %d are invalid for format %d",
                          i, static_cast<int>(sl->stencilInitialLayout),
                          static_cast<int>(sl->stencilFinalLayout),
                          static_cast<int>(a.format));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (is_depth_image_format(a.format)) {
            if ((format_has_depth_aspect(a.format) &&
                 (!is_depth_aspect_layout(a.initialLayout, separate_ds) ||
                  !is_depth_aspect_layout(a.finalLayout, separate_ds))) ||
                (format_has_stencil_aspect(a.format) &&
                 (!is_supported_depth_layout(a.initialLayout, separate_ds) ||
                  !is_supported_depth_layout(a.finalLayout, separate_ds)))) {
                ICD_ERROR("vkCreateRenderPass2: attachment %u depth/stencil "
                          "layouts %d -> %d are invalid for format %d",
                          i, static_cast<int>(a.initialLayout),
                          static_cast<int>(a.finalLayout),
                          static_cast<int>(a.format));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        atts[i].flags = a.flags;
        atts[i].format = a.format;
        atts[i].samples = a.samples;
        atts[i].loadOp = a.loadOp;
        atts[i].storeOp = a.storeOp;
        atts[i].stencilLoadOp = a.stencilLoadOp;
        atts[i].stencilStoreOp = a.stencilStoreOp;
        atts[i].initialLayout = a.initialLayout;
        atts[i].finalLayout = a.finalLayout;
    }
    const uint32_t subpass_count = pCreateInfo->subpassCount;
    std::vector<uint32_t> view_masks(subpass_count, 0);
    std::vector<VkSubpassDescription> subs(subpass_count);
    std::vector<std::vector<VkAttachmentReference>> color_storage(
        subpass_count);
    std::vector<std::vector<VkAttachmentReference>> resolve_storage(
        subpass_count);
    std::vector<std::vector<VkAttachmentReference>> input_storage(
        subpass_count);
    std::vector<std::vector<uint32_t>> preserve_storage(subpass_count);
    std::vector<VkAttachmentReference> depth_storage(subpass_count);
    std::vector<const VkSubpassDescriptionDepthStencilResolve*> ds_resolves(
        subpass_count, nullptr);
    std::vector<uint8_t> subpass_disallow_merging(subpass_count, 0);
    std::vector<VkRenderPassSubpassFeedbackInfoEXT*> subpass_feedback_ptrs(
        subpass_count, nullptr);
    for (uint32_t s = 0; s < subpass_count; ++s) {
        const VkSubpassDescription2& sp2 = pCreateInfo->pSubpasses[s];
        if (sp2.sType != VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2) {
            ICD_ERROR("vkCreateRenderPass2: subpass %u has a bad sType", s);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        view_masks[s] = sp2.viewMask;
        if (sp2.flags != 0) {
            ICD_ERROR("vkCreateRenderPass2: subpass %u flags 0x%x are not "
                      "supported", s, static_cast<unsigned>(sp2.flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        bool subpass_creation_control_seen = false;
        bool subpass_feedback_seen = false;
        int subpass_chain_count = 0;
        for (const VkBaseInStructure* b =
                 reinterpret_cast<const VkBaseInStructure*>(sp2.pNext);
             b; b = b->pNext) {
            if (++subpass_chain_count > 64) {
                ICD_ERROR("vkCreateRenderPass2: subpass %u has a malformed "
                          "or cyclic pNext chain", s);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b->sType ==
                VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE) {
                if (ds_resolves[s]) {
                    ICD_ERROR("vkCreateRenderPass2: duplicate "
                              "VkSubpassDescriptionDepthStencilResolve in "
                              "subpass %u pNext", s);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                ds_resolves[s] = reinterpret_cast<
                    const VkSubpassDescriptionDepthStencilResolve*>(b);
            } else if (b->sType ==
                       VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT) {
                if (!dev->subpass_merge_feedback) {
                    ICD_ERROR("vkCreateRenderPass2: subpass %u "
                              "VkRenderPassCreationControlEXT requires the "
                              "VK_EXT_subpass_merge_feedback extension and "
                              "subpassMergeFeedback feature to be enabled", s);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (subpass_creation_control_seen) {
                    ICD_ERROR("vkCreateRenderPass2: subpass %u has a "
                              "duplicate VkRenderPassCreationControlEXT in "
                              "pNext", s);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const auto* control =
                    reinterpret_cast<const VkRenderPassCreationControlEXT*>(b);
                if (control->disallowMerging != VK_FALSE &&
                    control->disallowMerging != VK_TRUE) {
                    ICD_ERROR("vkCreateRenderPass2: subpass %u "
                              "VkRenderPassCreationControlEXT disallowMerging "
                              "must be a boolean value", s);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                subpass_creation_control_seen = true;
                if (control->disallowMerging == VK_TRUE)
                    subpass_disallow_merging[s] = 1;
            } else if (b->sType ==
                       VK_STRUCTURE_TYPE_RENDER_PASS_SUBPASS_FEEDBACK_CREATE_INFO_EXT) {
                if (!dev->subpass_merge_feedback) {
                    ICD_ERROR("vkCreateRenderPass2: subpass %u "
                              "VkRenderPassSubpassFeedbackCreateInfoEXT "
                              "requires the VK_EXT_subpass_merge_feedback "
                              "extension and subpassMergeFeedback feature to "
                              "be enabled", s);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (subpass_feedback_seen) {
                    ICD_ERROR("vkCreateRenderPass2: subpass %u has a "
                              "duplicate "
                              "VkRenderPassSubpassFeedbackCreateInfoEXT in "
                              "pNext", s);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                const auto* feedback = reinterpret_cast<
                    const VkRenderPassSubpassFeedbackCreateInfoEXT*>(b);
                if (!feedback->pSubpassFeedback) {
                    ICD_ERROR("vkCreateRenderPass2: subpass %u "
                              "VkRenderPassSubpassFeedbackCreateInfoEXT has "
                              "a null pSubpassFeedback", s);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                subpass_feedback_seen = true;
                subpass_feedback_ptrs[s] = feedback->pSubpassFeedback;
            } else {
                ICD_ERROR("vkCreateRenderPass2: unsupported subpass pNext "
                          "structure type %u",
                          static_cast<unsigned>(b->sType));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (sp2.colorAttachmentCount > 0 && !sp2.pColorAttachments) {
            ICD_ERROR("vkCreateRenderPass2: subpass %u has null colour "
                      "references", s);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        auto ref_pnext_ok = [&](const VkAttachmentReference2& r,
                                const char* what, uint32_t idx) {
            if (!r.pNext) return true;
            ICD_ERROR("vkCreateRenderPass2: subpass %u %s reference %u pNext "
                      "is not supported", s, what, idx);
            return false;
        };
        color_storage[s].resize(sp2.colorAttachmentCount);
        for (uint32_t i = 0; i < sp2.colorAttachmentCount; ++i) {
            const VkAttachmentReference2& r = sp2.pColorAttachments[i];
            if (!ref_pnext_ok(r, "colour", i))
                return VK_ERROR_FEATURE_NOT_PRESENT;
            color_storage[s][i] = {r.attachment, r.layout};
        }
        if (sp2.pResolveAttachments) {
            resolve_storage[s].resize(sp2.colorAttachmentCount);
            for (uint32_t i = 0; i < sp2.colorAttachmentCount; ++i) {
                const VkAttachmentReference2& r = sp2.pResolveAttachments[i];
                if (!ref_pnext_ok(r, "resolve", i))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                resolve_storage[s][i] = {r.attachment, r.layout};
            }
        }
        if (sp2.inputAttachmentCount > 0) {
            if (!sp2.pInputAttachments) {
                ICD_ERROR("vkCreateRenderPass2: subpass %u has null input "
                          "references", s);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            input_storage[s].resize(sp2.inputAttachmentCount);
            for (uint32_t i = 0; i < sp2.inputAttachmentCount; ++i) {
                const VkAttachmentReference2& r = sp2.pInputAttachments[i];
                if (!ref_pnext_ok(r, "input", i))
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                input_storage[s][i] = {r.attachment, r.layout};
            }
        }
        if (sp2.preserveAttachmentCount > 0) {
            if (!sp2.pPreserveAttachments) {
                ICD_ERROR("vkCreateRenderPass2: subpass %u has null preserve "
                          "attachments", s);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            preserve_storage[s].assign(sp2.pPreserveAttachments,
                                       sp2.pPreserveAttachments +
                                           sp2.preserveAttachmentCount);
        }
        if (sp2.pDepthStencilAttachment) {
            const VkAttachmentReference2& dr =
                *sp2.pDepthStencilAttachment;
            if (dr.pNext) {
                const VkBaseInStructure* b =
                    reinterpret_cast<const VkBaseInStructure*>(dr.pNext);
                if (!separate_ds ||
                    b->sType !=
                        VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_STENCIL_LAYOUT ||
                    b->pNext) {
                    ICD_ERROR("vkCreateRenderPass2: subpass %u depth/stencil "
                              "reference pNext is not supported (requires "
                              "separateDepthStencilLayouts and a single "
                              "VkAttachmentReferenceStencilLayout)", s);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const auto* sl =
                    reinterpret_cast<const VkAttachmentReferenceStencilLayout*>(
                        b);
                if (sl->stencilLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                    !is_stencil_aspect_layout(sl->stencilLayout, true)) {
                    ICD_ERROR("vkCreateRenderPass2: subpass %u depth/stencil "
                              "reference stencilLayout %d is not a valid "
                              "stencil layout", s,
                              static_cast<int>(sl->stencilLayout));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            depth_storage[s] = {dr.attachment, dr.layout};
        }
        VkSubpassDescription& sub = subs[s];
        sub.flags = sp2.flags;
        sub.pipelineBindPoint = sp2.pipelineBindPoint;
        sub.inputAttachmentCount = sp2.inputAttachmentCount;
        sub.colorAttachmentCount = sp2.colorAttachmentCount;
        sub.pColorAttachments = color_storage[s].empty()
                                    ? nullptr
                                    : color_storage[s].data();
        sub.pResolveAttachments = resolve_storage[s].empty()
                                      ? nullptr
                                      : resolve_storage[s].data();
        sub.pDepthStencilAttachment =
            sp2.pDepthStencilAttachment ? &depth_storage[s] : nullptr;
        sub.pInputAttachments = input_storage[s].empty()
                                    ? nullptr
                                    : input_storage[s].data();
        sub.preserveAttachmentCount = sp2.preserveAttachmentCount;
        sub.pPreserveAttachments = preserve_storage[s].empty()
                                       ? nullptr
                                       : preserve_storage[s].data();
    }
    std::vector<VkSubpassDependency> deps;
    std::vector<int32_t> view_offsets;
    if (pCreateInfo->dependencyCount && !pCreateInfo->pDependencies) {
        ICD_ERROR("vkCreateRenderPass2: null pDependencies with "
                  "dependencyCount %u", pCreateInfo->dependencyCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->dependencyCount && pCreateInfo->pDependencies) {
        deps.resize(pCreateInfo->dependencyCount);
        view_offsets.resize(pCreateInfo->dependencyCount, 0);
        for (uint32_t i = 0; i < pCreateInfo->dependencyCount; ++i) {
            const VkSubpassDependency2& d =
                pCreateInfo->pDependencies[i];
            if (d.sType != VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2) {
                ICD_ERROR("vkCreateRenderPass2: subpass dependency %u has a "
                          "bad sType", i);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (d.pNext) {
                ICD_ERROR("vkCreateRenderPass2: subpass dependency pNext is "
                          "not supported");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            view_offsets[i] = d.viewOffset;
            deps[i].srcSubpass = d.srcSubpass;
            deps[i].dstSubpass = d.dstSubpass;
            deps[i].srcStageMask = d.srcStageMask;
            deps[i].dstStageMask = d.dstStageMask;
            deps[i].srcAccessMask = d.srcAccessMask;
            deps[i].dstAccessMask = d.dstAccessMask;
            deps[i].dependencyFlags = d.dependencyFlags;
        }
    }
    bool any_rp2_view_mask = false;
    for (uint32_t m : view_masks) if (m != 0) any_rp2_view_mask = true;
    if (!any_rp2_view_mask && pCreateInfo->correlatedViewMaskCount != 0) {
        ICD_ERROR("vkCreateRenderPass2: correlatedViewMaskCount %u requires "
                  "non-zero subpass view masks",
                  pCreateInfo->correlatedViewMaskCount);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = static_cast<uint32_t>(atts.size());
    rpi.pAttachments = atts.data();
    rpi.subpassCount = subpass_count;
    rpi.pSubpasses = subs.data();
    rpi.dependencyCount = static_cast<uint32_t>(deps.size());
    rpi.pDependencies = deps.empty() ? nullptr : deps.data();
    // VUID-VkRenderPassCreateInfo2-viewMask-03059: all-zero view masks may
    // not carry VK_DEPENDENCY_VIEW_LOCAL_BIT on render pass 2.
    VkResult rp_result =
        create_render_pass_impl(device, &rpi, pAllocator, ds_resolves,
                                view_masks, view_offsets, false, pRenderPass,
                                rp2_ia_aspects);
    if (rp_result == VK_SUCCESS) {
        // The bounded synchronous implementation executes every subpass
        // separately and never merges subpasses.  Report the actual subpass
        // count and truthful unmerged subpass statuses; never claim MERGED.
        if (rp2_feedback)
            rp2_feedback->postMergeSubpassCount = subpass_count;
        for (uint32_t s = 0; s < subpass_count; ++s) {
            VkRenderPassSubpassFeedbackInfoEXT* fb =
                subpass_feedback_ptrs[s];
            if (!fb) continue;
            VkSubpassMergeStatusEXT status;
            const char* description;
            if (rp2_disallow_merging) {
                status = VK_SUBPASS_MERGE_STATUS_DISALLOWED_EXT;
                description =
                    "subpass merging disallowed for the render pass";
            } else if (subpass_disallow_merging[s]) {
                status = VK_SUBPASS_MERGE_STATUS_DISALLOWED_EXT;
                description =
                    "subpass merging disallowed for the subpass";
            } else if (subpass_count == 1) {
                status =
                    VK_SUBPASS_MERGE_STATUS_NOT_MERGED_SINGLE_SUBPASS_EXT;
                description = "render pass has a single subpass";
            } else {
                status = VK_SUBPASS_MERGE_STATUS_NOT_MERGED_UNSPECIFIED_EXT;
                description =
                    "implementation does not merge subpasses";
            }
            fb->subpassMergeStatus = status;
            std::memset(fb->description, 0, sizeof fb->description);
            std::strncpy(fb->description, description,
                         sizeof fb->description - 1);
            fb->postMergeIndex = s;
        }
    }
    return rp_result;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyRenderPass(
    VkDevice device, VkRenderPass renderPass,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !renderPass) return;
    VkRenderPass_T* rp = reinterpret_cast<VkRenderPass_T*>(renderPass);
    if (is_obj(&rp->h, ObjType::RenderPass)) free_obj(rp);
}

static uint32_t fb_view_mask_layers(uint32_t mask) {
    if (mask == 0) return 1u;
    uint32_t layers = 0;
    while (mask) {
        ++layers;
        mask >>= 1;
    }
    return layers;
}


// Attachment requirements in render-pass attachment order (shared by the
// ordinary and imageless framebuffer paths).
static std::vector<ExpectedAttachmentInfo> expected_render_pass_attachments(
    const VkRenderPass_T* rp) {
    std::vector<ExpectedAttachmentInfo> expected;
    expected.reserve(rp->attachments.size());
    for (uint32_t i = 0; i < rp->attachments.size(); ++i) {
        const VkRenderPassAttachment& att = rp->attachments[i];
        VkImageUsageFlags need = 0;
        const char* role = "unused";
        if (att.roles & kAttColor) {
            need |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            role = "colour";
        }
        if (att.roles & kAttResolve) {
            need |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            if (!(att.roles & kAttColor)) role = "resolve";
        }
        if (att.roles & (kAttDepth | kAttDsResolve)) {
            need |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            if (att.roles & kAttDepth) role = "depth/stencil";
            else if (!(att.roles & kAttColor)) {
                role = "depth/stencil resolve";
            }
        }
        if (att.roles & kAttInput) {
            need |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
            if (!(att.roles &
                  (kAttColor | kAttResolve | kAttDepth | kAttDsResolve)))
                role = "input";
        }
        uint32_t min_layers = 1;
        if (rp->multiview) {
            for (const VkRenderSubpassDesc& sub : rp->subpasses) {
                if (attachment_used_by_subpass(sub, i, att.roles))
                    min_layers = std::max(
                        min_layers, fb_view_mask_layers(sub.view_mask));
            }
        }
        expected.push_back({role, i, att.desc.format, att.desc.samples,
                            need, min_layers});
    }
    return expected;
}

// Two attachment views alias when they reference the same image and their
// selected array-layer ranges overlap (distinct disjoint layers are legal in
// a layered attachment framebuffer).
static bool attachment_views_overlap(const VkImageView_T* a,
                                     const VkImageView_T* b) {
    if (!a || !b || a->image != b->image) return false;
    const uint32_t a0 = a->base_array_layer;
    const uint32_t a1 = a0 + std::max(1u, a->layer_count);
    const uint32_t b0 = b->base_array_layer;
    const uint32_t b1 = b0 + std::max(1u, b->layer_count);
    return a0 < b1 && b0 < a1;
}

static void populate_legacy_view_aliases(const VkRenderPass_T* rp,
                                         const std::vector<VkImageView_T*>& views,
                                         FramebufferViewSet* out) {
    out->all_views = views;
    out->color_views.clear();
    out->resolve_views.clear();
    out->depth_view = nullptr;
    out->ds_resolve_view = nullptr;
    for (uint32_t i = 0; i < views.size() && i < rp->attachments.size(); ++i) {
        const uint32_t roles = rp->attachments[i].roles;
        if (roles & kAttColor) out->color_views.push_back(views[i]);
        if (roles & kAttResolve) out->resolve_views.push_back(views[i]);
        if ((roles & kAttDepth) && !out->depth_view)
            out->depth_view = views[i];
        if ((roles & kAttDsResolve) && !out->ds_resolve_view)
            out->ds_resolve_view = views[i];
    }
    out->color_view =
        out->color_views.empty() ? nullptr : out->color_views[0];
    out->resolve_view =
        out->resolve_views.empty() ? nullptr : out->resolve_views[0];
}

// Validate the VkFramebufferAttachmentImageInfo array of an imageless
// framebuffer against the render pass attachment roles, usage, dimensions,
// layer count and view formats.
static VkResult validate_imageless_attachment_infos(
    const VkRenderPass_T* rp, uint32_t width, uint32_t height,
    uint32_t layers, const std::vector<AttachmentImageInfo>& infos,
    const char* what) {
    const std::vector<ExpectedAttachmentInfo> expected =
        expected_render_pass_attachments(rp);
    if (infos.size() != expected.size()) {
        ICD_ERROR("%s: imageless framebuffer attachment image info count %zu "
                  "does not match the render pass attachment count %zu",
                  what, infos.size(), expected.size());
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (width == 0 || height == 0) {
        ICD_ERROR("%s: imageless framebuffer extent must be non-zero",
                  what);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (layers == 0 || layers > kMaxImageArrayLayers ||
        (rp->multiview && layers != 1)) {
        ICD_ERROR("%s: framebuffer layers %u is invalid%s", what, layers,
                  rp->multiview ? " (multiview requires layers=1 and selects "
                                  "layers via the view mask)"
                                : "");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        const ExpectedAttachmentInfo& e = expected[i];
        const AttachmentImageInfo& info = infos[i];
        if (info.flags != 0) {
            ICD_ERROR("%s: %s attachment %u image flags 0x%x are not "
                      "supported (only flags=0 attachment images)",
                      what, e.role, e.index,
                      static_cast<unsigned>(info.flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (info.usage == 0 ||
            (info.usage & ~kKnownImageUsageBits) != 0) {
            ICD_ERROR("%s: %s attachment %u has empty or unsupported usage "
                      "0x%x", what, e.role, e.index,
                      static_cast<unsigned>(info.usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        // Attachment image info usage carries the attach/clear capabilities;
        // input-attachment read usage is checked on the actual view at
        // vkCmdBeginRenderPass.  Accept a render pass where an attachment is
        // both colour and input without requiring the info to repeat INPUT.
        const VkImageUsageFlags info_required =
            e.required_usage & ~static_cast<VkImageUsageFlags>(
                                   VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
        if ((info.usage & info_required) != info_required) {
            ICD_ERROR("%s: %s attachment %u usage 0x%x does not include the "
                      "required 0x%x", what, e.role, e.index,
                      static_cast<unsigned>(info.usage),
                      static_cast<unsigned>(info_required));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (info.width < width || info.height < height) {
            ICD_ERROR("%s: %s attachment %u image info extent %ux%u is "
                      "smaller than the framebuffer extent %ux%u",
                      what, e.role, e.index, info.width, info.height, width,
                      height);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!rp->multiview) {
            if ((layers == 1 && info.layer_count != 1) ||
                (layers > 1 && info.layer_count < layers)) {
                ICD_ERROR("%s: non-multiview %s attachment %u image info "
                          "layerCount must be 1 when layers=1 or at least "
                          "framebuffer layers=%u (got %u)", what, e.role,
                          e.index, layers, info.layer_count);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        } else {
            if (info.layer_count < e.min_layers ||
                info.layer_count > kMaxImageArrayLayers) {
                ICD_ERROR("%s: multiview %s attachment %u image info "
                          "layerCount %u is outside %u..%u", what, e.role,
                          e.index, info.layer_count, e.min_layers,
                          kMaxImageArrayLayers);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (info.view_formats.empty()) {
            ICD_ERROR("%s: %s attachment %u image info has no view formats",
                      what, e.role, e.index);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        bool has_pass_format = false;
        for (VkFormat vf : info.view_formats) {
            if (vf == VK_FORMAT_UNDEFINED ||
                !is_supported_image_format(vf)) {
                ICD_ERROR("%s: %s attachment %u has unsupported view format "
                          "%d", what, e.role, e.index,
                          static_cast<int>(vf));
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            if (vf == e.format) has_pass_format = true;
        }
        if (!has_pass_format) {
            ICD_ERROR("%s: %s attachment %u view-format list does not "
                      "include the render pass format %d", what, e.role,
                      e.index, static_cast<int>(e.format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    return VK_SUCCESS;
}

// Resolve and validate VkRenderPassAttachmentBeginInfo views for an imageless
// framebuffer at vkCmdBeginRenderPass(2).  All validation happens before the
// caller mutates command-buffer state.
VkResult resolve_imageless_framebuffer_views(
    VkFramebuffer_T* fb, const VkRenderPass_T* rp,
    const std::vector<VkImageView_T*>& raw_views, FramebufferViewSet* out,
    const char* what) {
    *out = FramebufferViewSet{};
    const std::vector<ExpectedAttachmentInfo> expected =
        expected_render_pass_attachments(rp);
    if (raw_views.size() != expected.size() ||
        fb->attachment_infos.size() != expected.size()) {
        ICD_ERROR("%s: imageless framebuffer expects %zu attachment view(s) "
                  "and %zu image info record(s), got %zu view(s)",
                  what, expected.size(), fb->attachment_infos.size(),
                  raw_views.size());
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    auto layer_view_ok = [&](VkImageView_T* iv, uint32_t required,
                             const char* role, uint32_t index) -> bool {
        if (!rp->multiview) {
            if ((iv->view_type != VK_IMAGE_VIEW_TYPE_2D &&
                 iv->view_type != VK_IMAGE_VIEW_TYPE_1D &&
                 iv->view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
                 iv->view_type != VK_IMAGE_VIEW_TYPE_1D_ARRAY) ||
                iv->layer_count < 1) {
                ICD_ERROR("%s: %s attachment %u must be a non-arrayed/arrayed "
                          "1D or 2D view", what, role, index);
                return false;
            }
            return true;
        }
        if (iv->view_type != VK_IMAGE_VIEW_TYPE_2D &&
            iv->view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
            ICD_ERROR("%s: multiview %s attachment %u must be a 2D or "
                      "2D_ARRAY view", what, role, index);
            return false;
        }
        if (iv->layer_count < required) {
            ICD_ERROR("%s: multiview %s attachment %u view layerCount %u is "
                      "smaller than the %u layer(s) required by the subpass "
                      "view masks", what, role, index, iv->layer_count,
                      required);
            return false;
        }
        return true;
    };
    auto multiview_sample_ok = [&](VkImageView_T* iv, const char* role,
                                   uint32_t index) -> bool {
        if (rp->multiview &&
            iv->image->info.samples == VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("%s: 8x multisampled multiview %s attachment %u is not "
                      "supported (1x/4x layered MSAA only)", what, role,
                      index);
            return false;
        }
        return true;
    };
    std::vector<VkImageView_T*> all_views;
    all_views.reserve(raw_views.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        const ExpectedAttachmentInfo& e = expected[i];
        const AttachmentImageInfo& info = fb->attachment_infos[i];
        VkImageView_T* v = raw_views[i];
        if (!v || !is_obj(&v->h, ObjType::ImageView) || !v->image ||
            !is_obj(&v->image->h, ObjType::Image)) {
            ICD_ERROR("%s: %s attachment %u has a null or invalid image view",
                      what, e.role, e.index);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (v->device != fb->device || v->image->device != fb->device) {
            ICD_ERROR("%s: %s attachment %u image view belongs to a "
                      "different device", what, e.role, e.index);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!v->image->bound) {
            ICD_ERROR("%s: %s attachment %u image is not bound to memory",
                      what, e.role, e.index);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (v->image->info.flags != info.flags) {
            ICD_ERROR("%s: %s attachment %u image flags 0x%x do not match "
                      "the imageless framebuffer image info flags 0x%x",
                      what, e.role, e.index,
                      static_cast<unsigned>(v->image->info.flags),
                      static_cast<unsigned>(info.flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const VkImageUsageFlags inherited_usage =
            image_aspect_usage(v->image, v->aspect_mask);
        if ((inherited_usage & info.usage) != info.usage) {
            ICD_ERROR("%s: %s attachment %u inherited image usage 0x%x does "
                      "not include the imageless framebuffer image info usage "
                      "0x%x",
                      what, e.role, e.index,
                      static_cast<unsigned>(inherited_usage),
                      static_cast<unsigned>(info.usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((v->usage & info.usage) != info.usage) {
            ICD_ERROR("%s: %s attachment %u view usage 0x%x does not include "
                      "the imageless framebuffer image info usage 0x%x",
                      what, e.role, e.index,
                      static_cast<unsigned>(v->usage),
                      static_cast<unsigned>(info.usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const uint32_t view_w = image_view_effective_width(v);
        const uint32_t view_h = image_view_effective_height(v);
        if (view_w != info.width || view_h != info.height ||
            view_w < fb->width || view_h < fb->height) {
            ICD_ERROR("%s: %s attachment %u image view extent %ux%u does not "
                      "match the imageless framebuffer image info %ux%u "
                      "(framebuffer %ux%u)", what, e.role, e.index,
                      view_w, view_h, info.width, info.height,
                      fb->width, fb->height);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (v->mip_levels != 1) {
            ICD_ERROR("%s: %s attachment %u view must select a single mip "
                      "level (got %u)", what, e.role, e.index,
                      v->mip_levels);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (v->layer_count != info.layer_count) {
            ICD_ERROR("%s: %s attachment %u view layerCount %u does not "
                      "equal the imageless framebuffer image info layerCount "
                      "%u", what, e.role, e.index, v->layer_count,
                      info.layer_count);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (v->format != e.format) {
            ICD_ERROR("%s: %s attachment %u view format %d does not match "
                      "the render pass format %d", what, e.role, e.index,
                      static_cast<int>(v->format),
                      static_cast<int>(e.format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        bool format_in_info = false;
        for (VkFormat vf : info.view_formats)
            if (vf == v->format) format_in_info = true;
        if (!format_in_info) {
            ICD_ERROR("%s: %s attachment %u view format %d is not in the "
                      "imageless framebuffer view-format list", what, e.role,
                      e.index, static_cast<int>(v->format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if ((v->usage & e.required_usage) != e.required_usage) {
            ICD_ERROR("%s: %s attachment %u view usage 0x%x does not include "
                      "the required usage 0x%x", what, e.role, e.index,
                      static_cast<unsigned>(v->usage),
                      static_cast<unsigned>(e.required_usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!layer_view_ok(v, e.min_layers, e.role, e.index))
            return VK_ERROR_FEATURE_NOT_PRESENT;
        if (!fb->render_pass->multiview && v->layer_count < fb->layers) {
            ICD_ERROR("%s: %s attachment %u view layerCount %u is smaller than "
                      "the %u framebuffer layer(s)", what, e.role, e.index,
                      v->layer_count, fb->layers);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!multiview_sample_ok(v, e.role, e.index))
            return VK_ERROR_FEATURE_NOT_PRESENT;
        if (v->image->info.samples != e.samples) {
            ICD_ERROR("%s: %s attachment %u image is %dx but the render pass "
                      "declares %dx", what, e.role, e.index,
                      static_cast<int>(v->image->info.samples),
                      static_cast<int>(e.samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        all_views.push_back(v);
    }
    // Bounded path: no two attachment slots may alias the same image.
    for (size_t a = 0; a < all_views.size(); ++a) {
        for (size_t b = a + 1; b < all_views.size(); ++b) {
            if (all_views[a] && all_views[b] &&
                attachment_views_overlap(all_views[a], all_views[b])) {
                ICD_ERROR("%s: attachment slots %zu and %zu alias the same "
                          "image subresource (attachment aliasing is "
                          "rejected)", what, a, b);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }
    out->attachments = all_views;
    out->all_views = all_views;
    populate_legacy_view_aliases(rp, all_views, out);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateFramebuffer(
    VkDevice device, const VkFramebufferCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkFramebuffer* pFramebuffer) {
    if (!valid_device(device) || !pCreateInfo || !pFramebuffer)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO) {
        ICD_ERROR("vkCreateFramebuffer: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const bool imageless =
        (pCreateInfo->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0;
    if ((pCreateInfo->flags & ~VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0) {
        ICD_ERROR("vkCreateFramebuffer: unsupported framebuffer flags 0x%x",
                  static_cast<unsigned>(pCreateInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    if (imageless &&
        (!dev->imageless_framebuffer ||
         (!dev->enabled_extensions.count("VK_KHR_imageless_framebuffer") &&
          dev->instance_api_version < VK_API_VERSION_1_2))) {
        ICD_ERROR("vkCreateFramebuffer: VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT "
                  "requires the imagelessFramebuffer feature and Vulkan 1.2 "
                  "or the VK_KHR_imageless_framebuffer extension at device "
                  "creation");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const VkFramebufferAttachmentsCreateInfo* attachments_ci = nullptr;
    if (!imageless) {
        if (pCreateInfo->pNext != nullptr) {
            ICD_ERROR("vkCreateFramebuffer: framebuffer pNext is not "
                      "supported without VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    } else {
        for (const VkBaseInStructure* s =
                 reinterpret_cast<const VkBaseInStructure*>(
                     pCreateInfo->pNext);
             s; s = s->pNext) {
            if (s->sType !=
                VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO) {
                ICD_ERROR("vkCreateFramebuffer: unsupported pNext structure "
                          "sType %u for an imageless framebuffer",
                          static_cast<unsigned>(s->sType));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (attachments_ci) {
                ICD_ERROR("vkCreateFramebuffer: duplicate "
                          "VkFramebufferAttachmentsCreateInfo in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            attachments_ci = reinterpret_cast<
                const VkFramebufferAttachmentsCreateInfo*>(s);
        }
        if (!attachments_ci) {
            ICD_ERROR("vkCreateFramebuffer: an imageless framebuffer requires "
                      "VkFramebufferAttachmentsCreateInfo in the pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    VkRenderPass_T* rp =
        reinterpret_cast<VkRenderPass_T*>(pCreateInfo->renderPass);
    if (!rp || !is_obj(&rp->h, ObjType::RenderPass)) {
        ICD_ERROR("vkCreateFramebuffer: invalid render pass");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (rp->device != dev) {
        ICD_ERROR("vkCreateFramebuffer: render pass belongs to a different "
                  "device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t expected_attachments =
        static_cast<uint32_t>(rp->attachments.size());
    if (pCreateInfo->attachmentCount != expected_attachments ||
        (!imageless && expected_attachments > 0 &&
         !pCreateInfo->pAttachments)) {
        ICD_ERROR("vkCreateFramebuffer: the render pass expects %u "
                  "attachment(s), got %u", expected_attachments,
                  pCreateInfo->attachmentCount);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->width == 0 || pCreateInfo->height == 0) {
        ICD_ERROR("vkCreateFramebuffer: width and height must be non-zero "
                  "(got %ux%u)", pCreateInfo->width, pCreateInfo->height);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->layers == 0 || pCreateInfo->layers > kMaxImageArrayLayers ||
        (rp->multiview && pCreateInfo->layers != 1)) {
        ICD_ERROR("vkCreateFramebuffer: layers %u is invalid%s",
                  pCreateInfo->layers,
                  rp->multiview ? " (multiview requires layers=1 and selects "
                                  "layers via the view mask)"
                                : "");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (imageless) {
        if (attachments_ci->attachmentImageInfoCount != expected_attachments) {
            ICD_ERROR("vkCreateFramebuffer: "
                      "VkFramebufferAttachmentsCreateInfo "
                      "attachmentImageInfoCount %u must equal attachmentCount "
                      "%u", attachments_ci->attachmentImageInfoCount,
                      expected_attachments);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (expected_attachments > 0 &&
            !attachments_ci->pAttachmentImageInfos) {
            ICD_ERROR("vkCreateFramebuffer: null pAttachmentImageInfos with "
                      "attachmentImageInfoCount %u",
                      attachments_ci->attachmentImageInfoCount);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        std::vector<AttachmentImageInfo> infos;
        infos.reserve(expected_attachments);
        for (uint32_t i = 0; i < expected_attachments; ++i) {
            const VkFramebufferAttachmentImageInfo& ii =
                attachments_ci->pAttachmentImageInfos[i];
            if (ii.sType !=
                VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENT_IMAGE_INFO) {
                ICD_ERROR("vkCreateFramebuffer: attachment image info %u has "
                          "bad sType %u", i,
                          static_cast<unsigned>(ii.sType));
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (ii.pNext != nullptr) {
                ICD_ERROR("vkCreateFramebuffer: attachment image info %u "
                          "pNext is not supported", i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (ii.viewFormatCount > 0 && !ii.pViewFormats) {
                ICD_ERROR("vkCreateFramebuffer: attachment image info %u has "
                          "viewFormatCount %u with null pViewFormats", i,
                          ii.viewFormatCount);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            AttachmentImageInfo ai;
            ai.flags = ii.flags;
            ai.usage = ii.usage;
            ai.width = ii.width;
            ai.height = ii.height;
            ai.layer_count = ii.layerCount;
            if (ii.viewFormatCount > 0)
                ai.view_formats.assign(
                    ii.pViewFormats, ii.pViewFormats + ii.viewFormatCount);
            infos.push_back(std::move(ai));
        }
        VkResult vr = validate_imageless_attachment_infos(
            rp, pCreateInfo->width, pCreateInfo->height, pCreateInfo->layers,
            infos, "vkCreateFramebuffer");
        if (vr != VK_SUCCESS) return vr;
        VkFramebuffer_T* fb = new_obj_alloc<VkFramebuffer_T>(pAllocator);
        if (!fb) return VK_ERROR_OUT_OF_HOST_MEMORY;
        fb->h.type = ObjType::Framebuffer;
        fb->device = dev;
        fb->render_pass = rp;
        fb->render_pass_compat = snapshot_render_pass_compat(rp);
        fb->imageless = true;
        fb->attachment_infos = std::move(infos);
        fb->width = pCreateInfo->width;
        fb->height = pCreateInfo->height;
        fb->layers = pCreateInfo->layers;
        *pFramebuffer = reinterpret_cast<VkFramebuffer>(fb);
        return VK_SUCCESS;
    }
    const std::vector<ExpectedAttachmentInfo> expected =
        expected_render_pass_attachments(rp);
    auto layer_view_ok = [&](VkImageView_T* iv, uint32_t required,
                             const char* role, uint32_t index) -> bool {
        if (!rp->multiview) {
            if ((iv->view_type != VK_IMAGE_VIEW_TYPE_2D &&
                 iv->view_type != VK_IMAGE_VIEW_TYPE_1D &&
                 iv->view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
                 iv->view_type != VK_IMAGE_VIEW_TYPE_1D_ARRAY &&
                 iv->view_type != VK_IMAGE_VIEW_TYPE_CUBE &&
                 iv->view_type != VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) ||
                iv->layer_count < 1) {
                ICD_ERROR("vkCreateFramebuffer: %s attachment %u must be a "
                          "1D/2D array or cube view", role, index);
                return false;
            }
            return true;
        }
        if (iv->view_type != VK_IMAGE_VIEW_TYPE_2D &&
            iv->view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
            ICD_ERROR("vkCreateFramebuffer: multiview %s attachment %u must "
                      "be a 2D or 2D_ARRAY view", role, index);
            return false;
        }
        if (iv->layer_count < required) {
            ICD_ERROR("vkCreateFramebuffer: multiview %s attachment %u view "
                      "layerCount %u is smaller than the %u layer(s) required "
                      "by the subpass view masks", role, index,
                      iv->layer_count, required);
            return false;
        }
        return true;
    };
    auto multiview_sample_ok = [&](VkImageView_T* iv, const char* role,
                                   uint32_t index) -> bool {
        if (rp->multiview &&
            iv->image->info.samples == VK_SAMPLE_COUNT_8_BIT) {
            ICD_ERROR("vkCreateFramebuffer: 8x multisampled multiview %s "
                      "attachment %u is not supported (1x/4x layered MSAA "
                      "only)", role, index);
            return false;
        }
        return true;
    };
    std::vector<VkImageView_T*> views(expected_attachments, nullptr);
    for (uint32_t i = 0; i < expected_attachments; ++i) {
        const ExpectedAttachmentInfo& e = expected[i];
        VkImageView_T* v = reinterpret_cast<VkImageView_T*>(
            pCreateInfo->pAttachments[i]);
        if (!v || !is_obj(&v->h, ObjType::ImageView) || !v->image ||
            !is_obj(&v->image->h, ObjType::Image)) {
            ICD_ERROR("vkCreateFramebuffer: %s attachment %u is an invalid "
                      "image view", e.role, e.index);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (v->device != dev || v->image->device != dev) {
            ICD_ERROR("vkCreateFramebuffer: %s attachment %u belongs to a "
                      "different device", e.role, e.index);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!v->image->bound) {
            ICD_ERROR("vkCreateFramebuffer: %s attachment %u image is not "
                      "bound to memory", e.role, e.index);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if ((e.required_usage != 0 &&
             (v->usage & e.required_usage) != e.required_usage)) {
            ICD_ERROR("vkCreateFramebuffer: %s attachment %u view usage 0x%x "
                      "does not include the required usage 0x%x", e.role,
                      e.index, static_cast<unsigned>(v->usage),
                      static_cast<unsigned>(e.required_usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!layer_view_ok(v, e.min_layers, e.role, e.index))
            return VK_ERROR_FEATURE_NOT_PRESENT;
        if (!rp->multiview && v->layer_count < pCreateInfo->layers) {
            ICD_ERROR("vkCreateFramebuffer: %s attachment %u view layerCount "
                      "%u is smaller than the %u framebuffer layer(s)", e.role,
                      e.index, v->layer_count, pCreateInfo->layers);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!multiview_sample_ok(v, e.role, e.index))
            return VK_ERROR_FEATURE_NOT_PRESENT;
        if (v->format != e.format) {
            ICD_ERROR("vkCreateFramebuffer: %s attachment %u view format %d "
                      "does not match the render pass format %d", e.role,
                      e.index, static_cast<int>(v->format),
                      static_cast<int>(e.format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (v->image->info.samples != e.samples) {
            ICD_ERROR("vkCreateFramebuffer: %s attachment %u image has %d "
                      "samples but the render pass declares %d", e.role,
                      e.index, static_cast<int>(v->image->info.samples),
                      static_cast<int>(e.samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (v->mip_levels != 1) {
            ICD_ERROR("vkCreateFramebuffer: %s attachment %u view must select "
                      "a single mip level (got %u)", e.role, e.index,
                      v->mip_levels);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        {
            const ViewGeometry vg = image_view_geometry(v);
            if (!vg.ok || vg.width < pCreateInfo->width ||
                vg.height < pCreateInfo->height) {
                ICD_ERROR("vkCreateFramebuffer: %s attachment %u view "
                          "extent %ux%u is smaller than the framebuffer "
                          "%ux%u", e.role, e.index,
                          vg.ok ? vg.width : 0u, vg.ok ? vg.height : 0u,
                          pCreateInfo->width, pCreateInfo->height);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        views[i] = v;
    }
    // Bounded path: no two attachment slots may alias the same image.
    for (size_t a = 0; a < views.size(); ++a) {
        for (size_t b = a + 1; b < views.size(); ++b) {
            if (views[a] && views[b] &&
                attachment_views_overlap(views[a], views[b])) {
                ICD_ERROR("vkCreateFramebuffer: attachment slots %zu and %zu "
                          "alias the same image subresource (attachment "
                          "aliasing is rejected)", a, b);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }
    VkFramebuffer_T* fb = new_obj_alloc<VkFramebuffer_T>(pAllocator);
    if (!fb) return VK_ERROR_OUT_OF_HOST_MEMORY;
    fb->h.type = ObjType::Framebuffer;
    fb->device = dev;
    fb->render_pass = rp;
    fb->render_pass_compat = snapshot_render_pass_compat(rp);
    fb->attachments = views;
    fb->all_views = views;
    FramebufferViewSet legacy;
    populate_legacy_view_aliases(rp, views, &legacy);
    fb->color_views = legacy.color_views;
    fb->color_view = legacy.color_view;
    fb->depth_view = legacy.depth_view;
    fb->resolve_views = legacy.resolve_views;
    fb->resolve_view = legacy.resolve_view;
    fb->ds_resolve_view = legacy.ds_resolve_view;
    fb->width = pCreateInfo->width;
    fb->height = pCreateInfo->height;
    fb->layers = pCreateInfo->layers;
    *pFramebuffer = reinterpret_cast<VkFramebuffer>(fb);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyFramebuffer(
    VkDevice device, VkFramebuffer framebuffer,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !framebuffer) return;
    VkFramebuffer_T* fb = reinterpret_cast<VkFramebuffer_T*>(framebuffer);
    if (is_obj(&fb->h, ObjType::Framebuffer)) free_obj(fb);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateSampler(VkDevice device, const VkSamplerCreateInfo* pCreateInfo,
                const VkAllocationCallbacks* pAllocator, VkSampler* pSampler) {
    if (!valid_device(device) || !pCreateInfo || !pSampler)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO) {
        ICD_ERROR("vkCreateSampler: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkDevice_T* dev = reinterpret_cast<const VkDevice_T*>(device);
    const VkSamplerCreateFlags allowed_sampler_flags =
        VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
    if ((pCreateInfo->flags & ~allowed_sampler_flags) != 0) {
        ICD_ERROR("vkCreateSampler: unsupported sampler flags 0x%x",
                  static_cast<unsigned>(pCreateInfo->flags &
                                        ~allowed_sampler_flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool non_seamless_cube =
        (pCreateInfo->flags &
         VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT) != 0;
    if (non_seamless_cube && !dev->non_seamless_cube_map) {
        ICD_ERROR("vkCreateSampler: "
                  "VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT requires "
                  "the VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT::"
                  "nonSeamlessCubeMap feature to be enabled "
                  "(VUID-VkSamplerCreateInfo-nonSeamlessCubeMap-06788)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const VkSamplerReductionModeCreateInfo* reduction_info = nullptr;
    const VkSamplerYcbcrConversionInfo* ycbcr_info = nullptr;
    for (const VkBaseInStructure* s = reinterpret_cast<const VkBaseInStructure*>(
             pCreateInfo->pNext);
         s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO) {
            if (reduction_info) {
                ICD_ERROR("vkCreateSampler: duplicate "
                          "VkSamplerReductionModeCreateInfo in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            reduction_info =
                reinterpret_cast<const VkSamplerReductionModeCreateInfo*>(s);
        } else if (s->sType ==
                   VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO) {
            if (ycbcr_info) {
                ICD_ERROR("vkCreateSampler: duplicate "
                          "VkSamplerYcbcrConversionInfo in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            ycbcr_info = reinterpret_cast<
                const VkSamplerYcbcrConversionInfo*>(s);
        } else {
            ICD_ERROR("vkCreateSampler: unsupported pNext structure sType %u",
                      static_cast<unsigned>(s->sType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    YcbcrConfig sampler_ycbcr_cfg{};
    bool sampler_has_ycbcr = false;
    if (ycbcr_info) {
        if (ycbcr_info->conversion == VK_NULL_HANDLE) {
            ICD_ERROR("vkCreateSampler: VkSamplerYcbcrConversionInfo "
                      "conversion must not be VK_NULL_HANDLE");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        VkSamplerYcbcrConversion_T* conv =
            reinterpret_cast<VkSamplerYcbcrConversion_T*>(
                ycbcr_info->conversion);
        if (!is_obj(&conv->h, ObjType::SamplerYcbcrConversion) ||
            conv->device != dev) {
            ICD_ERROR("vkCreateSampler: invalid YCbCr conversion handle or "
                      "wrong device");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!dev->sampler_ycbcr_conversion) {
            ICD_ERROR("vkCreateSampler: YCbCr conversion requires the "
                      "samplerYcbcrConversion feature");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        sampler_ycbcr_cfg = conv->config;
        sampler_has_ycbcr = true;
    }
    VkSamplerReductionMode reduction_mode =
        VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
    if (reduction_info) {
        reduction_mode = reduction_info->reductionMode;
        if (reduction_mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE &&
            reduction_mode != VK_SAMPLER_REDUCTION_MODE_MIN &&
            reduction_mode != VK_SAMPLER_REDUCTION_MODE_MAX) {
            ICD_ERROR("vkCreateSampler: unsupported reductionMode %d "
                      "(only WEIGHTED_AVERAGE, MIN and MAX are supported)",
                      static_cast<int>(reduction_mode));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (pCreateInfo->anisotropyEnable != VK_FALSE) {
        if (!(pCreateInfo->maxAnisotropy >= 1.0f &&
              pCreateInfo->maxAnisotropy <= 8.0f)) {
            ICD_ERROR("vkCreateSampler: maxAnisotropy %f is outside 1..8",
                      static_cast<double>(pCreateInfo->maxAnisotropy));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    const VkFilter mag = pCreateInfo->magFilter;
    const VkFilter min = pCreateInfo->minFilter;
    if ((mag != VK_FILTER_NEAREST && mag != VK_FILTER_LINEAR) ||
        (min != VK_FILTER_NEAREST && min != VK_FILTER_LINEAR)) {
        ICD_ERROR("vkCreateSampler: filter %d/%d is not NEAREST/LINEAR",
                  static_cast<int>(mag), static_cast<int>(min));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    auto is_mirror_clamp = [](VkSamplerAddressMode m) {
        return m == VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
    };
    auto address_ok = [&](VkSamplerAddressMode m) {
        return m == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ||
               m == VK_SAMPLER_ADDRESS_MODE_REPEAT ||
               m == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT ||
               m == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
               (is_mirror_clamp(m) && dev->sampler_mirror_clamp_to_edge);
    };
    if (!address_ok(pCreateInfo->addressModeU) ||
        !address_ok(pCreateInfo->addressModeV) ||
        !address_ok(pCreateInfo->addressModeW)) {
        if ((is_mirror_clamp(pCreateInfo->addressModeU) ||
             is_mirror_clamp(pCreateInfo->addressModeV) ||
             is_mirror_clamp(pCreateInfo->addressModeW)) &&
            !dev->sampler_mirror_clamp_to_edge) {
            ICD_ERROR("vkCreateSampler: MIRROR_CLAMP_TO_EDGE requires "
                      "VkPhysicalDeviceVulkan12Features::"
                      "samplerMirrorClampToEdge or the enabled "
                      "VK_KHR_sampler_mirror_clamp_to_edge extension");
        } else {
            ICD_ERROR("vkCreateSampler: only CLAMP_TO_EDGE, REPEAT, "
                      "MIRRORED_REPEAT, CLAMP_TO_BORDER and enabled "
                      "MIRROR_CLAMP_TO_EDGE address modes are supported "
                      "(got U=%d V=%d W=%d)",
                      static_cast<int>(pCreateInfo->addressModeU),
                      static_cast<int>(pCreateInfo->addressModeV),
                      static_cast<int>(pCreateInfo->addressModeW));
        }
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    auto border_ok = [](VkBorderColor c) {
        return c == VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK ||
               c == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK ||
               c == VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE ||
               c == VK_BORDER_COLOR_INT_TRANSPARENT_BLACK ||
               c == VK_BORDER_COLOR_INT_OPAQUE_BLACK ||
               c == VK_BORDER_COLOR_INT_OPAQUE_WHITE;
    };
    if ((pCreateInfo->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
         pCreateInfo->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
         pCreateInfo->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) &&
        !border_ok(pCreateInfo->borderColor)) {
        ICD_ERROR("vkCreateSampler: CLAMP_TO_BORDER supports transparent "
                  "black, opaque black and opaque white border colours only "
                  "(got %d)",
                  static_cast<int>(pCreateInfo->borderColor));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->mipmapMode != VK_SAMPLER_MIPMAP_MODE_NEAREST &&
        pCreateInfo->mipmapMode != VK_SAMPLER_MIPMAP_MODE_LINEAR) {
        ICD_ERROR("vkCreateSampler: invalid mipmapMode %d",
                  static_cast<int>(pCreateInfo->mipmapMode));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->unnormalizedCoordinates != VK_FALSE) {
        ICD_ERROR("vkCreateSampler: unnormalized coordinates are not "
                  "supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    uint32_t max_aniso = 1;
    if (pCreateInfo->anisotropyEnable != VK_FALSE) {
        const float a = pCreateInfo->maxAnisotropy;
        // Reject NaN/inf and ratios outside the advertised [1, 8] bound, then
        // quantize to the bounded 1/2/4/8 sampler maximum encoded in descriptor
        // flags bits 4..5 (TEX.GRAD selects an eigen-ratio tap count <= this).
        if (!(a >= 1.0f && a <= 8.0f)) {
            ICD_ERROR("vkCreateSampler: maxAnisotropy %.3f is outside the "
                      "[1, 8] bound",
                      static_cast<double>(a));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        max_aniso = a >= 8.0f ? 8u : (a >= 4.0f ? 4u : (a >= 2.0f ? 2u : 1u));
    }
    if (pCreateInfo->compareEnable != VK_FALSE &&
        (pCreateInfo->compareOp < VK_COMPARE_OP_NEVER ||
         pCreateInfo->compareOp > VK_COMPARE_OP_ALWAYS)) {
        ICD_ERROR("vkCreateSampler: invalid compareOp %d",
                  static_cast<int>(pCreateInfo->compareOp));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (reduction_mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) {
        if (!dev->sampler_filter_minmax) {
            ICD_ERROR("vkCreateSampler: reductionMode MIN/MAX requires the "
                      "samplerFilterMinmax feature (VkPhysicalDeviceVulkan"
                      "12Features::samplerFilterMinmax)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->compareEnable != VK_FALSE) {
            ICD_ERROR("vkCreateSampler: compareEnable requires "
                      "VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (sampler_has_ycbcr) {
        if (pCreateInfo->addressModeU != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ||
            pCreateInfo->addressModeV != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ||
            pCreateInfo->addressModeW != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE) {
            ICD_ERROR("vkCreateSampler: YCbCr samplers require "
                      "CLAMP_TO_EDGE on U/V/W (VUID 01646)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->anisotropyEnable != VK_FALSE ||
            pCreateInfo->compareEnable != VK_FALSE ||
            reduction_mode != VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) {
            ICD_ERROR("vkCreateSampler: YCbCr samplers require anisotropy/"
                      "compare disabled and WEIGHTED_AVERAGE reduction");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (!(pCreateInfo->maxLod >= pCreateInfo->minLod)) {
        ICD_ERROR("vkCreateSampler: maxLod must be >= minLod");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!(pCreateInfo->mipLodBias >= -8.0f) ||
        pCreateInfo->mipLodBias > 8.0f) {
        ICD_ERROR("vkCreateSampler: mipLodBias %.3f is outside the bounded "
                  "[-8, 8] range",
                  static_cast<double>(pCreateInfo->mipLodBias));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkSampler_T* s = new_obj_alloc<VkSampler_T>(pAllocator);
    if (!s) return VK_ERROR_OUT_OF_HOST_MEMORY;
    s->h.type = ObjType::Sampler;
    s->device = reinterpret_cast<VkDevice_T*>(device);
    s->filter = min;
    s->min_filter = min;
    s->mag_filter = mag;
    s->address_u = pCreateInfo->addressModeU;
    s->address_v = pCreateInfo->addressModeV;
    s->address_w = pCreateInfo->addressModeW;
    s->mipmap_mode = pCreateInfo->mipmapMode;
    s->border_color = pCreateInfo->borderColor;
    s->min_lod = pCreateInfo->minLod;
    s->max_lod = pCreateInfo->maxLod;
    s->mip_lod_bias = pCreateInfo->mipLodBias;
    s->compare_enable = pCreateInfo->compareEnable != VK_FALSE;
    s->compare_op = pCreateInfo->compareOp;
    s->max_anisotropy = max_aniso;
    s->reduction_mode = reduction_mode;
    s->non_seamless_cube_map = non_seamless_cube;
    s->has_ycbcr = sampler_has_ycbcr;
    s->ycbcr = sampler_ycbcr_cfg;
    *pSampler = reinterpret_cast<VkSampler>(s);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroySampler(VkDevice device, VkSampler sampler,
                 const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !sampler) return;
    VkSampler_T* s = reinterpret_cast<VkSampler_T*>(sampler);
    if (is_obj(&s->h, ObjType::Sampler)) free_obj(s);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateBufferView(
    VkDevice device, const VkBufferViewCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkBufferView* pView) {
    if (!valid_device(device) || !pCreateInfo || !pView)
        return VK_ERROR_INITIALIZATION_FAILED;
    *pView = VK_NULL_HANDLE;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO) {
        ICD_ERROR("vkCreateBufferView: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    if (pCreateInfo->flags != 0) {
        ICD_ERROR("vkCreateBufferView: unsupported flags 0x%x",
                  static_cast<unsigned>(pCreateInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const VkBufferUsageFlags2CreateInfoKHR* usage2 = nullptr;
    int chain_count = 0;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         s; s = s->pNext) {
        if (++chain_count > 64) {
            ICD_ERROR("vkCreateBufferView: malformed or cyclic pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s->sType !=
            VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            ICD_ERROR("vkCreateBufferView: unsupported pNext structure sType "
                      "%u", static_cast<unsigned>(s->sType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (usage2) {
            ICD_ERROR("vkCreateBufferView: duplicate "
                      "VkBufferUsageFlags2CreateInfoKHR");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!maintenance5_feature_enabled(dev)) {
            ICD_ERROR("vkCreateBufferView: "
                      "VkBufferUsageFlags2CreateInfoKHR requires the "
                      "VK_KHR_maintenance5 extension and maintenance5 "
                      "feature to be enabled");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        usage2 = reinterpret_cast<
            const VkBufferUsageFlags2CreateInfoKHR*>(s);
    }
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(pCreateInfo->buffer);
    if (!is_obj(&b->h, ObjType::Buffer) || b->device != dev) {
        ICD_ERROR("vkCreateBufferView: invalid buffer handle");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkBufferUsageFlags2KHR view_usage = b->usage;
    if (usage2) {
        view_usage = usage2->usage;
        if (view_usage == 0) {
            ICD_ERROR("vkCreateBufferView: "
                      "VkBufferUsageFlags2CreateInfoKHR usage must not be "
                      "zero (VUID-VkBufferUsageFlags2CreateInfoKHR-usage-"
                      "requiredbitmask)");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const VkBufferUsageFlags2KHR allowed =
            VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT_KHR |
            VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT_KHR;
        if ((view_usage & ~allowed) != 0) {
            ICD_ERROR("vkCreateBufferView: "
                      "VkBufferUsageFlags2CreateInfoKHR usage 0x%llx contains "
                      "bits other than UNIFORM/STORAGE_TEXEL_BUFFER "
                      "(VUID-VkBufferViewCreateInfo-pNext-08780)",
                      static_cast<unsigned long long>(view_usage));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if ((view_usage & ~static_cast<VkBufferUsageFlags2KHR>(b->usage)) !=
            0) {
            ICD_ERROR("vkCreateBufferView: "
                      "VkBufferUsageFlags2CreateInfoKHR usage 0x%llx is not "
                      "a subset of buffer usage 0x%llx "
                      "(VUID-VkBufferViewCreateInfo-pNext-08781)",
                      static_cast<unsigned long long>(view_usage),
                      static_cast<unsigned long long>(b->usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    const VkFormat fmt = pCreateInfo->format;
    if (!is_uniform_texel_buffer_format(fmt) &&
        !is_storage_texel_buffer_format(fmt)) {
        ICD_ERROR("vkCreateBufferView: format %d is not a supported texel "
                  "buffer format (R32_SFLOAT/UINT/SINT uniform+storage, "
                  "RGBA8_UNORM/RGBA16F storage)",
                  static_cast<int>(fmt));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const bool has_uniform_usage =
        (view_usage & VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT) != 0;
    const bool has_storage_usage =
        (view_usage & VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT) != 0;
    const bool fmt_supports_usage =
        (has_uniform_usage && is_uniform_texel_buffer_format(fmt)) ||
        (has_storage_usage && is_storage_texel_buffer_format(fmt));
    if (!fmt_supports_usage) {
        ICD_ERROR("vkCreateBufferView: view usage 0x%llx does not include a "
                  "texel-buffer usage supported by format %d",
                  static_cast<unsigned long long>(view_usage),
                  static_cast<int>(fmt));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const uint32_t block_bytes = format_bytes_per_pixel(fmt);
    if (block_bytes == 0) {
        ICD_ERROR("vkCreateBufferView: format %d has no texel block size",
                  static_cast<int>(fmt));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // VK_EXT_texel_buffer_alignment / Vulkan 1.3: with the feature disabled
    // the offset must be a multiple of minTexelBufferOffsetAlignment; with
    // it enabled each texel-buffer role uses the advertised alignment
    // relaxed by single-texel alignment to min(alignmentBytes, texel bytes).
    // The supported texel-buffer formats have 1..16 byte texels, so the
    // advertised 16-byte/single-texel properties match this check exactly.
    const VkDeviceSize element_size =
        (block_bytes % 3 == 0) ? (block_bytes / 3) : block_bytes;
    auto offset_aligned_for_role = [&](VkDeviceSize alignment_bytes,
                                       VkBool32 single_texel_alignment,
                                       const char* role) -> bool {
        if (alignment_bytes == 0) {
            ICD_ERROR("vkCreateBufferView: %s texel buffer offset alignment "
                      "is zero", role);
            return false;
        }
        VkDeviceSize required = alignment_bytes;
        if (single_texel_alignment == VK_TRUE &&
            element_size < required)
            required = element_size;
        if ((pCreateInfo->offset % required) == 0) return true;
        ICD_ERROR("vkCreateBufferView: %s texel buffer offset %llu is not "
                  "aligned to the required %llu-byte alignment",
                  role,
                  static_cast<unsigned long long>(pCreateInfo->offset),
                  static_cast<unsigned long long>(required));
        return false;
    };
    if (dev->texel_buffer_alignment) {
        if (has_storage_usage &&
            !offset_aligned_for_role(
                kStorageTexelBufferOffsetAlignmentBytes,
                kStorageTexelBufferOffsetSingleTexelAlignment, "storage"))
            return VK_ERROR_INITIALIZATION_FAILED;
        if (has_uniform_usage &&
            !offset_aligned_for_role(
                kUniformTexelBufferOffsetAlignmentBytes,
                kUniformTexelBufferOffsetSingleTexelAlignment, "uniform"))
            return VK_ERROR_INITIALIZATION_FAILED;
    } else {
        const VkDeviceSize required =
            g_physical.props.limits.minTexelBufferOffsetAlignment;
        if (required == 0 ||
            (pCreateInfo->offset % required) != 0) {
            ICD_ERROR("vkCreateBufferView: offset %llu is not a multiple of "
                      "minTexelBufferOffsetAlignment %llu",
                      static_cast<unsigned long long>(pCreateInfo->offset),
                      static_cast<unsigned long long>(required));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    if (pCreateInfo->offset > b->size) {
        ICD_ERROR("vkCreateBufferView: offset exceeds buffer size");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDeviceSize range = pCreateInfo->range;
    if (range == VK_WHOLE_SIZE) range = b->size - pCreateInfo->offset;
    if (range == 0 || (range % block_bytes) != 0) {
        ICD_ERROR("vkCreateBufferView: range %llu must be a nonzero multiple "
                  "of the %u-byte texel block size",
                  static_cast<unsigned long long>(range), block_bytes);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (range > b->size - pCreateInfo->offset) {
        ICD_ERROR("vkCreateBufferView: offset+range exceeds buffer size");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint64_t texels = range / block_bytes;
    if (texels > g_physical.props.limits.maxTexelBufferElements) {
        ICD_ERROR("vkCreateBufferView: %llu texels exceeds "
                  "maxTexelBufferElements %u",
                  static_cast<unsigned long long>(texels),
                  g_physical.props.limits.maxTexelBufferElements);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (range > UINT32_MAX) {
        ICD_ERROR("vkCreateBufferView: bounded texel-buffer range %llu "
                  "exceeds the 32-bit descriptor pitch limit",
                  static_cast<unsigned long long>(range));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkBufferView_T* v = new_obj_alloc<VkBufferView_T>(pAllocator);
    if (!v) return VK_ERROR_OUT_OF_HOST_MEMORY;
    v->h.type = ObjType::BufferView;
    v->device = reinterpret_cast<VkDevice_T*>(device);
    v->buffer = b;
    v->format = fmt;
    v->usage = static_cast<VkBufferUsageFlags>(view_usage);
    v->offset = pCreateInfo->offset;
    v->range = range;
    v->texel_bytes = block_bytes;
    v->texel_count = static_cast<uint32_t>(texels);
    *pView = reinterpret_cast<VkBufferView>(v);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyBufferView(VkDevice device, VkBufferView bufferView,
                    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !bufferView) return;
    VkBufferView_T* v = reinterpret_cast<VkBufferView_T*>(bufferView);
    if (is_obj(&v->h, ObjType::BufferView)) free_obj(v);
}
