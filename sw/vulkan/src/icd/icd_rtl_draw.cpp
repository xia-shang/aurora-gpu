// RTL draw job execution and image copy/blit region execution.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

namespace aurora_icd {

VkResult execute_rtl_draw(VkDevice_T* device, const Cmd& cmd,
                          QueryExecuteState* qstate, std::string* error) {
    VkPipeline_T p_copy;
    VkPipeline_T* p = cmd.pipeline;
    if (!p || p->kind != PipelineKind::Graphics) {
        *error = "vkCmdDraw without a bound graphics pipeline";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cmd.has_graphics_snapshot) {
        p_copy = *p;
        p_copy.graphics = cmd.graphics;
        p = &p_copy;
    }
    RenderTarget target;
    if (!resolve_render_target(cmd, &target, error))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!viewport_depth_format_supported(
            device, effective_viewports(cmd), target.depth_format,
            target.has_depth && target.depth != nullptr, "vkCmdDraw"))
        return VK_ERROR_FEATURE_NOT_PRESENT;
    const uint32_t rtl_view_index = cmd.view_index;
    auto rtl_color_device_addr = [&](uint32_t t) -> uint64_t {
        VkImage_T* img = target.colors[t];
        VkImageView_T* cv = t < target.color_views.size()
                                ? target.color_views[t]
                                : nullptr;
        const uint64_t off =
            cv ? image_view_layer_offset(cv, rtl_view_index)
               : image_subresource_offset(img,
                                          rtl_view_index, 0);
        return img->device_address + off;
    };
    uint64_t rtl_depth_layer_off = 0;
    if (target.has_depth && target.depth) {
        rtl_depth_layer_off =
            target.depth_view
                ? image_view_layer_offset(target.depth_view, rtl_view_index)
                : image_subresource_offset(target.depth, rtl_view_index, 0);
    }
    VkImage_T* image = target.color ? target.color : target.depth;
    const uint32_t color_count = static_cast<uint32_t>(target.colors.size());
    auto color_slot = [&](uint32_t t) -> uint32_t {
        return t < target.color_locations.size() ? target.color_locations[t]
                                                 : t;
    };
    if (color_count > 4) {
        *error = "vkCmdDraw: the RTL graphics backend supports 0..4 colour "
                 "attachments";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (p->graphics.color_write_masks.size() < color_count) {
        *error = "vkCmdDraw: the pipeline declares " +
                 std::to_string(p->graphics.color_write_masks.size()) +
                 " colour blend attachment(s) but the render pass has " +
                 std::to_string(color_count);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t samples = target.samples;
    const uint32_t width = target.width;
    const uint32_t height = target.height;
    // Attachments may be larger than the framebuffer/render area.  The RTL
    // ROP assumes a row stride of image_width * bpp, so drive the ROP job
    // with the attachment extent while the rasterizer stays clipped to the
    // framebuffer dimensions.  All active attachments must share one extent.
    auto view_extent = [](VkImage_T* img, VkImageView_T* view,
                          uint32_t* w, uint32_t* h) {
        if (view) {
            const ViewGeometry vg = image_view_geometry(view);
            if (!vg.ok) return false;
            *w = vg.width;
            *h = vg.height;
            return true;
        }
        *w = img->info.extent.width;
        *h = img->info.extent.height;
        return true;
    };
    uint32_t rop_width = width;
    uint32_t rop_height = height;
    if (!target.colors.empty() && target.colors[0]) {
        VkImageView_T* v0 = !target.color_views.empty()
                                ? target.color_views[0]
                                : nullptr;
        if (!view_extent(target.colors[0], v0, &rop_width, &rop_height)) {
            *error = "vkCmdDraw: invalid colour attachment view geometry";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        for (size_t c = 1; c < target.colors.size(); ++c) {
            VkImageView_T* vc = c < target.color_views.size()
                                    ? target.color_views[c]
                                    : nullptr;
            uint32_t cw = 0, ch = 0;
            if (!view_extent(target.colors[c], vc, &cw, &ch)) {
                *error = "vkCmdDraw: invalid colour attachment view geometry";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (cw != rop_width || ch != rop_height) {
                *error = "vkCmdDraw: differing colour attachment view extents "
                         "are not supported on the RTL ROP (the hardware job "
                         "has one target row stride); use RefBackend for "
                         "different-size MRT attachments";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (target.has_depth && target.depth) {
            uint32_t dw = 0, dh = 0;
            if (!view_extent(target.depth, target.depth_view, &dw, &dh) ||
                dw != rop_width || dh != rop_height) {
                *error = "vkCmdDraw: active colour and depth view extents "
                         "must match on the RTL backend";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    } else if (target.has_depth && target.depth) {
        if (!view_extent(target.depth, target.depth_view, &rop_width,
                         &rop_height)) {
            *error = "vkCmdDraw: invalid depth attachment view geometry";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (width == 0 || height == 0 || rop_width == 0 ||
        rop_height == 0 || width > kRtlMaxDimension ||
        height > kRtlMaxDimension || rop_width > kRtlMaxDimension ||
        rop_height > kRtlMaxDimension) {
        *error = "vkCmdDraw: the RTL graphics backend is limited to " +
                 std::to_string(kRtlMaxDimension) + "x" +
                 std::to_string(kRtlMaxDimension) +
                 " framebuffers (got " + std::to_string(width) + "x" +
                 std::to_string(height) +
                 "); use AURORA_VK_BACKEND=ref for larger targets";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkImage_T* depth_image = target.has_depth ? target.depth : nullptr;
    auto color_fmt = [&](uint32_t t) -> VkFormat {
        return t < target.color_formats.size()
                   ? target.color_formats[t]
                   : target.colors[t]->info.format;
    };
    auto color_bgra_swap = [&](uint32_t t) -> bool {
        if (t >= target.colors.size()) return false;
        const VkFormat vf = color_fmt(t);
        return format_bytes_per_pixel(vf) == 4 &&
               is_bgra8_image_format(vf) !=
                   is_bgra8_image_format(target.colors[t]->info.format);
    };
    const VkFormat depth_fmt =
        target.depth_format != VK_FORMAT_UNDEFINED
            ? target.depth_format
            : (depth_image ? depth_image->info.format : VK_FORMAT_UNDEFINED);
    // Depth test/write/bounds state is ignored when the active render pass
    // has no depth attachment (Vulkan fragment operations skip those tests).
    std::vector<uint32_t> color_formats(color_count, 0);
    for (uint32_t i = 0; i < color_count; ++i) {
        VkImage_T* ci = target.colors[i];
        VkImageView_T* cv = i < target.color_views.size()
                                ? target.color_views[i]
                                : nullptr;
        const ViewGeometry cg = image_view_geometry(cv);
        if (!cv || !cg.ok || cg.width < width || cg.height < height ||
            cv->base_mip_level != 0) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " view extent is smaller than the framebuffer";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (image_sample_count(ci) != target.samples) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " sample count differs from attachment 0";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!rtl_color_format(color_fmt(i), &color_formats[i])) {
            *error = "vkCmdDraw: colour attachment " + std::to_string(i) +
                     " format " +
                     std::to_string(static_cast<int>(color_fmt(i))) +
                     " is not a ROP v2 colour attachment";
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        const uint32_t slot = color_slot(i);
        if (color_bgra_swap(i) &&
            ((slot < p->graphics.blend_enables.size() &&
              p->graphics.blend_enables[slot]) ||
             (slot < p->graphics.blend_generic.size() &&
              p->graphics.blend_generic[slot]) ||
             p->graphics.logic_op_enable)) {
            *error = "vkCmdDraw: BGRA/RGBA mutable-view alias colour "
                     "attachment " +
                     std::to_string(i) +
                     " supports replace/write-mask only (blend/logicOp are "
                     "unsupported)";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    // Default-profile blend configuration for active targets. Computed once
    // here so validation, source staging and the final ROP job agree.
    uint32_t blend_ext_words[4] = {0, 0, 0, 0};
    uint32_t blend_legacy_words[4] = {0, 0, 0, 0};
    uint32_t blend_eff_words[4] = {0, 0, 0, 0};
    bool float_blend_active[4] = {false, false, false, false};
    const bool logic_enable = p->graphics.logic_op_enable;
    const VkLogicOp logic_op = p->graphics.logic_op;
    auto is_float_code = [](uint32_t code) {
        return code == 4u || code == 19u || code == 22u || code == 25u ||
               code == 28u || code == 31u;
    };
    auto float_blend_word_active = [](uint32_t w) {
        if ((w & 0x80000000u) != 0) return ((w >> 30) & 1u) == 0;
        const uint32_t leg = w & 0xFu;
        return leg >= 1u && leg <= 8u;
    };
    for (uint32_t t = 0; t < color_count && t < 4; ++t) {
        const uint32_t slot = color_slot(t);
        const bool generic =
            slot < p->graphics.blend_generic.size() &&
            p->graphics.blend_generic[slot] &&
            slot < p->graphics.blend_attachments.size();
        const bool blend_enable =
            slot < p->graphics.blend_enables.size() &&
            p->graphics.blend_enables[slot];
        if (logic_enable && slot < p->graphics.blend_attachments.size()) {
            blend_ext_words[t] = rtl_pack_blend_ext(
                p->graphics.blend_attachments[slot], true, logic_op);
        } else if (blend_enable && generic) {
            blend_ext_words[t] = rtl_pack_blend_ext(
                p->graphics.blend_attachments[slot], false, logic_op);
        }
        if (!generic && blend_enable && slot < p->graphics.blend_modes.size())
            blend_legacy_words[t] = p->graphics.blend_modes[slot];
        blend_eff_words[t] = blend_ext_words[t] ? blend_ext_words[t]
                                                : blend_legacy_words[t];
        float_blend_active[t] =
            t < color_count && is_float_code(color_formats[t]) &&
            float_blend_word_active(blend_eff_words[t]);
    }
    bool any_float_blend = false;
    for (uint32_t t = 0; t < 4; ++t)
        any_float_blend = any_float_blend || float_blend_active[t];
    bool any_wide_mrt = false;
    for (uint32_t t = 1; t < color_count; ++t)
        if (format_bytes_per_pixel(color_fmt(t)) > 4) any_wide_mrt = true;
    // 1x extended-source record: two 64-byte lines (line 1 = four 16-byte
    // per-target source slots) for float blending or secondary wide targets.
    const bool ext_src_mode = samples == 1 && (any_float_blend || any_wide_mrt);
    auto validate_float_blend = [&](uint32_t i) -> bool {
        if (samples != 1) {
            *error = "vkCmdDraw: floating-point colour blending is 1x only on "
                     "the RTL ROP (MSAA floating-point targets support "
                     "replace/write-mask only)";
            return false;
        }
        const uint32_t w = blend_eff_words[i];
        if ((w & 0x80000000u) != 0) {
            const uint32_t sf = w & 0x1Fu;
            const uint32_t df = (w >> 5) & 0x1Fu;
            const uint32_t saf = (w >> 10) & 0x1Fu;
            const uint32_t daf = (w >> 15) & 0x1Fu;
            if (sf > 14u || df > 14u || saf > 14u || daf > 14u) {
                *error = "vkCmdDraw: floating-point colour blending supports "
                         "blend factors 0..14 only (dual-source SRC1 factors "
                         "15..18 reject loudly on the RTL ROP)";
                return false;
            }
        }
        return true;
    };
    uint32_t rgba32f_attachments = 0;
    uint32_t wide_source_attachments = 0;
    auto is_ext_float_format = [](VkFormat f) {
        switch (f) {
            case VK_FORMAT_R16_SFLOAT:
            case VK_FORMAT_R16G16_SFLOAT:
            case VK_FORMAT_R16G16B16A16_SFLOAT:
            case VK_FORMAT_R32_SFLOAT:
            case VK_FORMAT_R32G32_SFLOAT:
                return true;
            default:
                return false;
        }
    };
    for (uint32_t i = 0; i < color_count; ++i) {
        VkImage_T* ci = target.colors[i];
        const VkFormat cf = color_fmt(i);
        const uint32_t bpp = format_bytes_per_pixel(cf);
        if (bpp >= 8 && cf != VK_FORMAT_R16G16B16A16_UNORM)
            ++wide_source_attachments;
        const uint32_t slot = color_slot(i);
        const bool blend_on =
            slot < p->graphics.blend_enables.size() &&
            p->graphics.blend_enables[slot];
        const bool generic_blend =
            slot < p->graphics.blend_generic.size() &&
            p->graphics.blend_generic[slot];
        if (cf == VK_FORMAT_R32G32B32A32_SFLOAT) {
            ++rgba32f_attachments;
            if (logic_enable) {
                *error = "vkCmdDraw: RGBA32F colour attachment " +
                         std::to_string(i) +
                         " supports replace/blend only (logicOp unsupported)";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (blend_on || generic_blend) {
                if (!validate_float_blend(i)) return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        } else if (is_ext_float_format(cf) && (blend_on || generic_blend)) {
            if (!validate_float_blend(i)) return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (p->fragment_info.has_dual_source &&
        (rgba32f_attachments > 0 || wide_source_attachments > 0)) {
        *error = "vkCmdDraw: dual-source fragment output (Location 0, "
                 "Index 1) cannot share the RTL fragment record with an "
                 "8/16-byte colour attachment source";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t color_format = color_count > 0 ? color_formats[0] : 0;
    uint32_t depth_format = 0;
    if (depth_image &&
        !rtl_depth_format(depth_fmt, &depth_format)) {
        *error = "vkCmdDraw: depth format " +
                 std::to_string(static_cast<int>(depth_fmt)) +
                 " is not a ROP v2 depth attachment";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    // Depth/stencil state only applies to a format with the matching aspect.
    // Standalone X8_D24 is depth-only, S8_UINT is stencil-only, and combined
    // D24S8/D32S8 formats may bind only one aspect in dynamic rendering.
    const bool depth_aspect =
        depth_image && format_has_depth_aspect(depth_fmt);
    const bool stencil_aspect =
        depth_image && format_has_stencil_aspect(depth_fmt);
    if (p->graphics.depth_bias_enable && depth_image && !depth_aspect &&
        (p->graphics.depth_bias_constant != 0.0f ||
         p->graphics.depth_bias_slope != 0.0f)) {
        *error = "vkCmdDraw: depth bias requires a depth aspect; "
                 "S8_UINT stencil-only attachments reject non-zero depth bias";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool rtl_depth_test =
        p->graphics.depth_test_enable && depth_aspect;
    const bool rtl_depth_write =
        p->graphics.depth_write_enable && depth_aspect;
    const bool rtl_depth_bounds =
        p->graphics.depth_bounds_enable && depth_aspect;
    const bool stencil_requested = p->graphics.stencil_test_enable;
    const bool stencil_used = stencil_requested && target.has_stencil &&
                              stencil_aspect;
    if (stencil_requested && target.has_stencil && !stencil_aspect &&
        !(depth_image && is_x8d24_format(depth_fmt))) {
        *error = "vkCmdDraw: stencil testing needs a D24_UNORM_S8_UINT, "
                 "D32_SFLOAT_S8_UINT or S8_UINT stencil attachment";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (samples != 1 && samples != 4 && samples != 8) {
        *error = "vkCmdDraw: the RTL graphics backend supports 1x, 4x and "
                 "fixed-pattern 8x MSAA only";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (samples >= 4) {
        // G6.12/G6.5c: 1..4 colour attachments in any supported ROP v2
        // format share per-sample depth at 4x/8x (RGBA16 stays attachment 0
        // only because the fragment record has one 64-bit source pair).
        for (uint32_t i = 0; i < color_count; ++i) {
            const VkFormat cf = color_fmt(i);
            if (!is_color_attachment_format(cf) ||
                is_narrow_color_attachment_format(cf) ||
                (i > 0 && format_bytes_per_pixel(cf) > 4)) {
                *error = "vkCmdDraw: RTL MSAA colour attachment " +
                         std::to_string(i) + " format " +
                         std::to_string(static_cast<int>(cf)) +
                         " is unsupported (R8/R8G8 are 1x; 8/16-byte formats "
                         "are target-0 only)";
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
        if (depth_image && depth_format > 2) {
            *error = "vkCmdDraw: D16_UNORM, X8_D24_UNORM_PACK32 and S8_UINT "
                     "depth/stencil attachments are 1x only on the RTL "
                     "backend";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (depth_image &&
            ((depth_fmt != VK_FORMAT_D32_SFLOAT &&
              !is_stencil_image_format(depth_fmt)) ||
             image_sample_count(depth_image) != samples)) {
            *error = "vkCmdDraw: RTL MSAA requires a matching "
                     "D32_SFLOAT/D24_UNORM_S8_UINT/D32_SFLOAT_S8_UINT depth "
                     "attachment";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (p->graphics.sample_mask == 0) {
            *error = "vkCmdDraw: an MSAA pipeline with an empty sample mask is "
                     "not supported";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (cmd.indexed ? cmd.index_count == 0 : cmd.vertex_count == 0)
        return VK_SUCCESS;
    if (cmd.instance_count == 0) return VK_SUCCESS;
    if (cmd.instance_count > kMaxInstanceCount) {
        *error = "vkCmdDraw: instanceCount " +
                 std::to_string(cmd.instance_count) + " exceeds the backend "
                 "limit of " + std::to_string(kMaxInstanceCount) +
                 " instances per draw";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const aurora::GraphicsInfo& vi = p->vertex_info;
    const aurora::GraphicsInfo& fi = p->fragment_info;
    if (vi.stage != aurora::GraphicsInfo::Vertex ||
        (p->has_fragment && fi.stage != aurora::GraphicsInfo::Fragment)) {
        *error = "vkCmdDraw: pipeline stage metadata is missing";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!vi.has_position ||
        (p->has_fragment &&
         (fi.input_stride < 16 || (fi.input_stride % 16) != 0))) {
        *error = "vkCmdDraw: the RTL graphics backend needs a vertex shader "
                 "writing gl_Position and a 16-byte-aligned fragment input "
                 "record";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!validate_16bit_varyings(vi, fi, error))
        return VK_ERROR_FEATURE_NOT_PRESENT;
    const std::vector<VkViewport> draw_viewports = effective_viewports(cmd);
    if (!depth_clamp_draw_supported(
            device, p->graphics, draw_viewports, depth_fmt,
            depth_image != nullptr, fi.has_frag_depth,
            fi.early_fragment_tests,
            vi.has_viewport_index && draw_viewports.size() > 1, "vkCmdDraw"))
        return VK_ERROR_FEATURE_NOT_PRESENT;
    const bool shader_layer = vi.has_layer;
    uint32_t rtl_layer_count = cmd.layer_count;
    if (!cmd.dynamic_rendering && cmd.framebuffer)
        rtl_layer_count = cmd.framebuffer->layers;
    if (rtl_layer_count == 0) rtl_layer_count = 1;
    if (shader_layer && (rtl_layer_count == 0 || rtl_layer_count > 256)) {
        *error = "vkCmdDraw: shader Layer output requires a framebuffer "
                 "layer count of 1..256";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    std::string err;
    DrawInputs din;
    VkResult vr = prepare_draw_inputs(device, cmd, p, &din, error);
    if (vr != VK_SUCCESS) return vr;
    const uint32_t vcount = din.staged_count;
    if (din.prim_count == 0) {
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        return VK_SUCCESS;
    }
    const uint32_t instances = cmd.instance_count;
    const uint32_t total_input_tris = din.prim_count * instances;
    if ((din.prim_count != 0 &&
         total_input_tris / din.prim_count != instances) ||
        total_input_tris > (0xFFFFFFFFu / 16u)) {
        *error = "vkCmdDraw: instanceCount times the primitive count overflows "
                 "the triangle-record budget";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t vblock = p->vertex_kernel.launch.block[0]
                                ? p->vertex_kernel.launch.block[0]
                                : kRtlRasterBlock;
    const uint32_t vpadded = ((vcount + vblock - 1) / vblock) * vblock;
    const uint32_t in_stride = vi.input_stride;
    const uint32_t out_stride = vi.output_stride;
    if (static_cast<uint64_t>(instances) * vpadded >
        kMaxInstancedVertexRecords) {
        *error = "vkCmdDraw: " + std::to_string(instances) + " instances x " +
                 std::to_string(vpadded) + " staged vertices exceeds the " +
                 std::to_string(kMaxInstancedVertexRecords) +
                 "-record instancing staging limit";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    // ---- fixed-function input assembler + vertex stage, one launch per
    // instance. Each launch stages that instance's per-vertex and
    // per-instance (divisor) attributes and writes its VS records into a
    // contiguous per-instance block at vout.base + i * vpadded * out_stride.
    QuerySlotState* stats_slot =
        active_query_slot(qstate, VK_QUERY_TYPE_PIPELINE_STATISTICS);
    const bool stats_query_active = stats_slot != nullptr;
    const uint64_t stats_addr = stats_query_active ? stats_slot->result_addr : 0;
    const uint32_t stats_mask =
        stats_query_active ? stats_slot->pool->statistics : 0;
    ScratchAllocation vin, vout, null_index_scratch, staged_index_scratch;
    bool staged_index_range = false;
    if (in_stride != 0) {
        const size_t vin_bytes =
            static_cast<size_t>(vpadded) * in_stride;
        if (!vin.alloc(&device->memory, vin_bytes, &err)) {
            *error = "RTL vertex input staging: " + err;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
    }
    if (cmd.indexed && cmd.null_index_buffer) {
        uint32_t element = 0;
        if (!index_element_bytes(cmd.index_type, &element)) {
            *error = "vkCmdDrawIndexed: unsupported null index type " +
                     std::to_string(static_cast<int>(cmd.index_type));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const size_t index_bytes =
            std::max<size_t>(static_cast<size_t>(cmd.index_count) * element, 1u);
        if (!null_index_scratch.alloc(&device->memory, index_bytes, &err, 64)) {
            *error = "RTL null index buffer staging: " + err;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        std::vector<uint8_t> zeros(index_bytes, 0);
        if (!device->memory.write(null_index_scratch.base, zeros.data(),
                                  zeros.size(), &err)) {
            *error = "RTL null index buffer staging: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
    } else if (cmd.indexed && device->robust_buffer_access2) {
        // VK_KHR_maintenance5 / VUID-vkCmdDrawIndexed-robustBufferAccess2-08798:
        // with robustBufferAccess2 enabled, out-of-range indices in the bound
        // index buffer range read as zero.  The RTL primitive assembler
        // refetches indices from memory, so stage the host-resolved index
        // window (valid values plus zero fill) when the draw exceeds the bound
        // range.
        uint32_t element = 0;
        if (!index_element_bytes(cmd.index_type, &element)) {
            *error = "vkCmdDrawIndexed: unsupported index type " +
                     std::to_string(static_cast<int>(cmd.index_type));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const uint64_t begin =
            static_cast<uint64_t>(cmd.first_index) * element;
        const uint64_t bytes =
            static_cast<uint64_t>(cmd.index_count) * element;
        const bool in_range =
            begin <= cmd.index_size && bytes <= cmd.index_size - begin;
        if (!in_range) {
            const size_t index_bytes = std::max<size_t>(
                static_cast<size_t>(cmd.index_count) * element, 1u);
            if (!staged_index_scratch.alloc(&device->memory, index_bytes,
                                            &err, 64)) {
                *error = "RTL robust index buffer staging: " + err;
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
            std::vector<uint8_t> packed(index_bytes, 0);
            for (size_t i = 0; i < cmd.index_count; ++i) {
                const uint32_t v =
                    i < din.indices.size() ? din.indices[i] : 0u;
                if (element == 1) {
                    packed[i] = static_cast<uint8_t>(v);
                } else if (element == 2) {
                    packed[i * 2] = static_cast<uint8_t>(v & 0xFFu);
                    packed[i * 2 + 1] =
                        static_cast<uint8_t>((v >> 8) & 0xFFu);
                } else {
                    for (uint32_t b = 0; b < 4; ++b)
                        packed[i * 4 + b] =
                            static_cast<uint8_t>((v >> (b * 8)) & 0xFFu);
                }
            }
            if (!device->memory.write(staged_index_scratch.base, packed.data(),
                                      packed.size(), &err)) {
                *error = "RTL robust index buffer staging: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            staged_index_range = true;
        }
    }
    const size_t instance_vout_bytes =
        static_cast<size_t>(vpadded) * out_stride;
    const size_t vout_bytes = instance_vout_bytes * instances;
    if (!vout.alloc(&device->memory, vout_bytes, &err)) {
        *error = "RTL vertex output staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    aurora::DispatchResult vs_result;
    for (uint32_t inst = 0; inst < instances; ++inst) {
        std::vector<uint8_t> fetched;
        vr = fetch_vertex_input_range(device, p, cmd, din.fetch_first, vcount,
                                      vpadded, in_stride,
                                      cmd.first_instance + inst, &fetched,
                                      error);
        if (vr != VK_SUCCESS) return vr;
        if (in_stride != 0) {
            if (!device->memory.write(vin.base, fetched.data(),
                                      fetched.size(), &err)) {
                *error = "RTL vertex input staging: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
        }
        aurora::Kernel vkernel = p->vertex_kernel;
        vkernel.launch.block[0] = vblock;
        vkernel.launch.block[1] = 1;
        vkernel.launch.block[2] = 1;
        vr = launch_graphics_kernel(
            device, cmd, p, vkernel, vpadded, in_stride ? vin.base : 0,
            in_stride, vout.base + static_cast<uint64_t>(inst) *
                                       instance_vout_bytes,
            out_stride, cmd.push, p->layout ? p->layout->push_size : 0,
            error, cmd.first_instance + inst, stats_addr, stats_mask, 0,
            vcount, din.fetch_first, cmd.view_index,
            cmd.indexed ? static_cast<uint32_t>(cmd.vertex_offset)
                        : cmd.first_vertex,
            cmd.first_instance, cmd.draw_index);
        if (vr != VK_SUCCESS) return vr;
    }
    if (p->graphics.rasterizer_discard) {
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        return VK_SUCCESS;
    }
    // A 1x pipeline with the sole sample bit masked off has zero coverage:
    // no fragments are rasterized/shaded, matching the ROP's MSAA masking.
    if (target.samples == 1 && (p->graphics.sample_mask & 1u) == 0) {
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        return VK_SUCCESS;
    }
    std::vector<uint8_t> vdata(vout_bytes);
    if (!device->memory.read(vout.base, vdata.data(), vout_bytes, &err)) {
        *error = "RTL vertex output readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    // ---- primitive assembly on the RTL: near/far + guard-band clip, ------
    // culling, perspective divide and viewport transform all execute in the
    // PrimitiveAssembler. The host only validates the shader interface here.
    const VkViewport vp = effective_viewport(cmd);
    const VkRect2D sc = effective_scissor(cmd);
    const std::vector<VkViewport> eff_viewports = effective_viewports(cmd);
    const std::vector<VkRect2D> eff_scissors = effective_scissors(cmd);
    if (vi.has_viewport_index &&
        (eff_viewports.size() != eff_scissors.size() ||
         eff_viewports.empty() || eff_viewports.size() > 16)) {
        *error = "vkCmdDraw: effective viewport/scissor slots must match and "
                 "contain 1..16 entries";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!vi.has_viewport_index &&
        (sc.extent.width == 0 || sc.extent.height == 0 ||
         vp.height == 0.0f)) {
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        return VK_SUCCESS;
    }
    if (vi.has_viewport_index) {
        bool any_nonempty = false;
        for (size_t i = 0; i < eff_scissors.size(); ++i) {
            if (i < eff_viewports.size() &&
                eff_viewports[i].height == 0.0f)
                continue;
            const EffectiveScissorRect r =
                clip_scissor_to_target(cmd, width, height, eff_scissors[i]);
            if (r.width != 0 && r.height != 0) any_nonempty = true;
        }
        if (!any_nonempty) {
            record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
            return VK_SUCCESS;
        }
    }
    const bool cull_front = (p->graphics.cull_mode & VK_CULL_MODE_FRONT_BIT) != 0;
    const bool cull_back = (p->graphics.cull_mode & VK_CULL_MODE_BACK_BIT) != 0;
    const bool front_ccw =
        p->graphics.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
    const std::vector<uint32_t>& frag_locs = fi.input_locations;
    for (uint32_t loc : frag_locs) {
        if (std::find(vi.output_locations.begin(), vi.output_locations.end(),
                      loc) == vi.output_locations.end()) {
            *error = "vkCmdDraw: fragment input location " +
                     std::to_string(loc) +
                     " is not written by the vertex stage";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    const uint32_t input_tris = din.prim_count;
    // Sutherland-Hodgman against six clip-volume planes plus up to eight
    // user ClipDistance planes can produce at most 3+14 vertices, i.e.
    // fifteen fan triangles, per input primitive.
    const uint32_t max_out_tris = total_input_tris * 16u;
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    uint64_t frag_cap = std::min<uint64_t>(
        1u << 20, static_cast<uint64_t>(max_out_tris ? max_out_tris : 1u) *
                      pixels);
    if (frag_cap == 0) frag_cap = 1;

    // G6.2e: up to four non-flat (smooth/noperspective) fragment inputs run
    // in the RTL rasterizer (blocks 0..3); flat locations keep the provoking
    // payload path. Blocks 0/1 live in fragment line 0 words 8..15, blocks
    // 2/3 in a final 64-byte extension line. Derivative lines remain bounded
    // to blocks 0/1 (the first two non-flat locations).
    auto is_flat = [&](uint32_t loc) {
        return std::find(fi.flat_input_locations.begin(),
                         fi.flat_input_locations.end(),
                         loc) != fi.flat_input_locations.end();
    };
    auto is_noperspective = [&](uint32_t loc) {
        return std::find(fi.noperspective_input_locations.begin(),
                         fi.noperspective_input_locations.end(),
                         loc) != fi.noperspective_input_locations.end();
    };
    auto is_centroid = [&](uint32_t loc) {
        return std::find(fi.centroid_input_locations.begin(),
                         fi.centroid_input_locations.end(),
                         loc) != fi.centroid_input_locations.end();
    };
    std::vector<uint32_t> rtl_locs;
    uint32_t flat_loc = 0;
    bool have_flat = false;
    for (uint32_t loc : frag_locs) {
        if (is_flat(loc)) {
            if (!have_flat) { flat_loc = loc; have_flat = true; }
        } else {
            rtl_locs.push_back(loc);
        }
    }
    if (rtl_locs.size() > 4) {
        *error = "vkCmdDraw: fragment shader has " +
                 std::to_string(rtl_locs.size()) +
                 " non-flat varying locations; at most four are supported";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool rtl_interp = !rtl_locs.empty();
    const bool rtl_interp2 = rtl_locs.size() >= 2;
    const bool rtl_interp3 = rtl_locs.size() >= 3;
    const bool rtl_interp4 = rtl_locs.size() >= 4;
    const uint32_t rtl_tri_stride =
        (rtl_interp3 ? 256u : (rtl_interp2 ? 192u : 128u)) +
        (vi.has_point_size ? 64u : 0u) +
        (vi.has_viewport_index ? 64u : 0u);

    // 4x/8x MSAA line 1 carries coverage and the per-sample depths. G6.2d
    // derivatives use the next 64-byte line (offset 64 at 1x, 128 at 4x/8x).
    // G6.2e blocks 2/3 occupy a final 64-byte extension line; existing
    // <=2-block strides and the ROP prefix stay unchanged.
    const bool msaa = samples >= 4;
    // SPIR-V SampleId/SamplePosition imply sample shading with
    // minSampleShading = 1.0 when the pipeline did not enable sample shading
    // explicitly; an explicit sampleShadingEnable/minSampleShading keeps its
    // bounded fractional shading behavior.
    const bool implicit_sample_shading =
        !p->graphics.sample_shading &&
        (fi.uses_sample_id || fi.uses_sample_position);
    const bool force_sample_shading =
        msaa && (!fi.sample_input_locations.empty() ||
                 implicit_sample_shading);
    const bool sample_shading =
        msaa && (p->graphics.sample_shading || force_sample_shading);
    const uint32_t shaded_samples =
        sample_shading
            ? (force_sample_shading
                   ? samples
                   : shaded_sample_count(p->graphics.min_sample_shading,
                                         samples))
            : 0u;
    // Fragment record layout: line 0 (64 bytes) + optional MSAA side line +
    // optional derivative line + optional G6.2e block2/3 extension line.
    // Existing <=2-block records keep their 64/128/192-byte strides.
    const uint32_t frag_stride =
        64u + (msaa ? 64u : 0u) + (fi.has_derivatives ? 64u : 0u) +
        (rtl_interp3 ? 64u : 0u);
    // The derivative line is consumed by the host glue below; the RTL ROP
    // keeps its existing record stride (64 bytes, or 128 at 4x/8x MSAA).
    const uint32_t rop_stride = (msaa || ext_src_mode) ? 128u : 64u;
    const uint64_t fs_slots = ((frag_cap + kRtlRasterBlock - 1) /
                               kRtlRasterBlock) * kRtlRasterBlock;
    const uint64_t fs_stride = p->has_fragment ? fi.input_stride : 16u;
    if (fi.has_primitive_id &&
        (fi.primitive_id_offset < 32 || (fi.primitive_id_offset % 4) != 0 ||
         fi.primitive_id_offset + 16u > fs_stride)) {
        *error = "vkCmdDraw: primitive id staging does not fit the fragment "
                 "input record";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (fi.has_point_coord &&
        (fi.point_coord_offset < 32 || (fi.point_coord_offset % 4) != 0 ||
         fi.point_coord_offset + 16u > fs_stride)) {
        *error = "vkCmdDraw: point coordinate staging does not fit the "
                 "fragment input record";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (fi.has_layer_input &&
        (fi.layer_input_offset < 32 || (fi.layer_input_offset % 4) != 0 ||
         fi.layer_input_offset + 16u > fs_stride)) {
        *error = "vkCmdDraw: Layer input staging does not fit the fragment "
                 "input record";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t fout_stride = fi.output_stride ? fi.output_stride : 16;
    const bool depth_test_used = depth_aspect &&
        (p->graphics.depth_test_enable || p->graphics.depth_write_enable);
    const bool depth_used = depth_image != nullptr &&
                            (depth_test_used || stencil_used);
    uint32_t depth_func = 2;  // ALWAYS
    if (rtl_depth_test &&
        !rtl_depth_function(p->graphics.depth_compare_op, &depth_func)) {
        *error = "vkCmdDraw: the RTL ROP supports all eight depth "
                 "comparisons; this one is not encodable";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    ScratchAllocation tri_buf, tv_buf, prim_count_buf, frag_buf, count_buf, fin,
        depth_scratch, stencil_scratch;
    const size_t tri_bytes = std::max<size_t>(
        static_cast<size_t>(max_out_tris) * rtl_tri_stride, rtl_tri_stride);
    // The assembler writes 64-byte lines with a half-line strobe, so the last
    // transformed-vertex record can touch the rest of its line.
    const size_t tv_bytes = std::max<size_t>(
        (static_cast<size_t>(vcount) * 32u + 63u) & ~size_t(63u), 64u);
    if (!tri_buf.alloc(&device->memory, tri_bytes, &err, 64) ||
        !tv_buf.alloc(&device->memory, tv_bytes, &err, 64) ||
        !prim_count_buf.alloc(&device->memory, 4, &err, 64) ||
        !frag_buf.alloc(&device->memory,
                        frag_cap * std::max(frag_stride, rop_stride), &err,
                        64) ||
        !count_buf.alloc(&device->memory, 4, &err) ||
        !fin.alloc(&device->memory, fs_slots * fs_stride, &err)) {
        *error = "RTL graphics staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const uint32_t zero = 0;
    if (!device->memory.write(count_buf.base, &zero, 4, &err) ||
        !device->memory.write(prim_count_buf.base, &zero, 4, &err)) {
        *error = "RTL graphics count staging: " + err;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- primitive assembly + rasterization on the RTL ----
    aurora::RasterJob rj;
    rj.assemble = true;
    rj.vertex_base = vout.base;
    rj.vertex_count = vcount;
    rj.in_stride = out_stride;
    const VkPrimitiveTopology rtl_topology = p->graphics.topology;
    rj.topology =
        rtl_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ? 1u
        : rtl_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN  ? 2u
        : rtl_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST     ? 3u
        : rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST      ? 4u
        : rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP     ? 5u
        : rtl_topology ==
                  VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ? 6u
        : rtl_topology ==
                  VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ? 7u
        : rtl_topology ==
                  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY ? 8u
        : rtl_topology ==
                  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY ? 9u
                                                               : 0u;
    const bool rtl_line_topology =
        rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
        rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
        rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
        rtl_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
    rj.prim_kind = (rtl_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST) ? 1u
                   : rtl_line_topology ? 2u : 0u;
    // Point primitives default to 1.0; a vertex shader gl_PointSize output
    // is carried to the RTL assembler/rasterizer per vertex.
    rj.point_size = 65536u;
    rj.point_size_offset = vi.has_point_size ? vi.point_size_offset : 0u;
    if (vi.has_clip_distance || vi.has_cull_distance) {
        const uint32_t nc = vi.has_clip_distance ? vi.clip_distance_count : 0u;
        const uint32_t nu = vi.has_cull_distance ? vi.cull_distance_count : 0u;
        if (nc > 8 || nu > 8 || nc + nu > 8) {
            *error = "vkCmdDraw: vertex ClipDistance/CullDistance exceeds the "
                     "8-plane combined limit";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((nc != 0 &&
             ((vi.clip_distance_offset % 4) != 0 ||
              vi.clip_distance_offset + 32u > out_stride)) ||
            (nu != 0 &&
             ((vi.cull_distance_offset % 4) != 0 ||
              vi.cull_distance_offset + 32u > out_stride))) {
            *error = "vkCmdDraw: vertex ClipDistance/CullDistance staging "
                     "does not fit the vertex output record";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (nc != 0) {
            rj.clip_distance_offset = vi.clip_distance_offset;
            rj.clip_distance_count = nc;
        }
        if (nu != 0) {
            rj.cull_distance_offset = vi.cull_distance_offset;
            rj.cull_distance_count = nu;
        }
    }
    if (vi.has_viewport_index) {
        rj.viewport_index_offset = vi.viewport_index_offset;
        rj.viewport_count = static_cast<uint32_t>(eff_viewports.size());
        for (size_t i = 0; i < eff_viewports.size(); ++i) {
            const VkViewport& s_vp = eff_viewports[i];
            const bool zero_height = s_vp.height == 0.0f;
            aurora::RtlViewportSlot slot;
            slot.x = fixed16_16(s_vp.x);
            slot.y = fixed16_16(s_vp.y);
            slot.width = fixed16_16(s_vp.width);
            // Zero-height viewports are represented by an empty scissor and a
            // positive placeholder height so the assembler config stays valid
            // while no primitive assigned to this slot can produce fragments.
            slot.height =
                zero_height ? 65536 : fixed16_16(s_vp.height);
            slot.depth_min = fixed16_16(s_vp.minDepth);
            slot.depth_max = fixed16_16(s_vp.maxDepth);
            rj.viewports.push_back(slot);
            const EffectiveScissorRect s_sc =
                zero_height
                    ? EffectiveScissorRect{0, 0, 0, 0}
                    : clip_scissor_to_target(cmd, width, height,
                                             eff_scissors[i]);
            aurora::RtlScissorSlot sc_slot;
            sc_slot.x = s_sc.x;
            sc_slot.y = s_sc.y;
            sc_slot.width = s_sc.width;
            sc_slot.height = s_sc.height;
            rj.scissors.push_back(sc_slot);
        }
    }
    rj.polygon_mode = p->graphics.polygon_mode == VK_POLYGON_MODE_LINE
                          ? 1u
                          : (p->graphics.polygon_mode == VK_POLYGON_MODE_POINT
                                 ? 2u
                                 : 0u);
    rj.line_width = cmd.line_width_fixed;
    rj.prim_count = din.prim_count;
    rj.instance_count = instances;
    rj.instance_stride = static_cast<uint32_t>(instance_vout_bytes);
    rj.input_count = cmd.indexed ? cmd.index_count : cmd.vertex_count;
    rj.pipeline_stats_addr = stats_addr;
    rj.pipeline_stats_mask = stats_mask;
    rj.indexed = cmd.indexed;
    rj.vertex_base_index = din.base_vertex;
    rj.vertex_offset = cmd.vertex_offset;
    rj.index_first = cmd.first_index;
    rj.index_count = cmd.index_count;
    if (!index_format_code(cmd.index_type, &rj.index_format)) {
        *error = "vkCmdDraw: unsupported index type " +
                 std::to_string(static_cast<int>(cmd.index_type));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    rj.primitive_restart = p->graphics.primitive_restart;
    if (cmd.indexed) {
        if (cmd.null_index_buffer) {
            // Every fetched index is zero; start at the staging base.
            rj.index_base = null_index_scratch.base;
            rj.index_first = 0;
        } else if (staged_index_range) {
            // Host-resolved robustBufferAccess2 window, already zero-filled.
            rj.index_base = staged_index_scratch.base;
            rj.index_first = 0;
        } else {
            rj.index_base =
                cmd.index_buffer->device_address + cmd.index_offset;
        }
    }
    rj.triangle_base = tri_buf.base;
    rj.triangle_count_addr = prim_count_buf.base;
    rj.tv_base = tv_buf.base;
    rj.fragment_base = frag_buf.base;
    rj.count_addr = count_buf.base;
    rj.width = width;
    rj.height = height;
    {
        const int64_t rx0 =
            std::max<int64_t>({sc.offset.x, cmd.render_area.offset.x, 0});
        const int64_t ry0 =
            std::max<int64_t>({sc.offset.y, cmd.render_area.offset.y, 0});
        const int64_t rx1 = std::min<int64_t>(
            {static_cast<int64_t>(sc.offset.x) + sc.extent.width,
             static_cast<int64_t>(cmd.render_area.offset.x) +
                 cmd.render_area.extent.width,
             static_cast<int64_t>(width)});
        const int64_t ry1 = std::min<int64_t>(
            {static_cast<int64_t>(sc.offset.y) + sc.extent.height,
             static_cast<int64_t>(cmd.render_area.offset.y) +
                 cmd.render_area.extent.height,
             static_cast<int64_t>(height)});
        rj.scissor_x = static_cast<uint32_t>(std::max<int64_t>(rx0, 0));
        rj.scissor_y = static_cast<uint32_t>(std::max<int64_t>(ry0, 0));
        rj.scissor_w = static_cast<uint32_t>(
            std::max<int64_t>(rx1 - std::max<int64_t>(rx0, 0), 0));
        rj.scissor_h = static_cast<uint32_t>(
            std::max<int64_t>(ry1 - std::max<int64_t>(ry0, 0), 0));
    }
    rj.viewport_x = fixed16_16(vp.x);
    rj.viewport_y = fixed16_16(vp.y);
    rj.viewport_w = fixed16_16(vp.width);
    rj.viewport_h = fixed16_16(vp.height == 0.0f ? 1.0f : vp.height);
    rj.depth_min = fixed16_16(vp.minDepth);
    rj.depth_max = fixed16_16(vp.maxDepth);
    rj.depth_clamp = p->graphics.depth_clamp_enable;
    rj.negative_one_to_one = p->graphics.negative_one_to_one;
    rj.depth_bias_slope =
        p->graphics.depth_bias_enable && p->graphics.depth_bias_slope != 0.0f;
    rj.cull_front = cull_front;
    rj.cull_back = cull_back;
    rj.front_ccw = front_ccw;
    rj.provoking_last = p->graphics.provoking_last;
    rj.guard = 2;
    const uint32_t rtl_varying_base = vertex_varying_base(vi);
    rj.payload_offset =
        have_flat ? rtl_varying_base + 16u * flat_loc : 0u;
    rj.attr_offset = rtl_interp ? rtl_varying_base + 16u * rtl_locs[0] : 0u;
    rj.attr2_offset = rtl_interp2 ? rtl_varying_base + 16u * rtl_locs[1] : 0u;
    rj.attr3_offset = rtl_interp3 ? rtl_varying_base + 16u * rtl_locs[2] : 0u;
    rj.attr4_offset = rtl_interp4 ? rtl_varying_base + 16u * rtl_locs[3] : 0u;
    // Bit i marks non-flat RTL varying block i as packed binary16 vertex
    // outputs (the RTL assembler decodes it into Q8.24 for interpolation).
    uint32_t rtl_attr16 = 0;
    for (size_t bi = 0; bi < rtl_locs.size() && bi < 4; ++bi) {
        const aurora::StageVarying* fin =
            find_stage_varying(fi.fragment_inputs, rtl_locs[bi]);
        if (fin && fin->is_float16()) rtl_attr16 |= (1u << bi);
        else if (fin && fin->is_int16()) {
            *error = "vkCmdDraw: non-flat 16-bit integer fragment input "
                     "location " + std::to_string(rtl_locs[bi]) +
                     " is not supported";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    rj.attr16 = rtl_attr16;
    rj.interp_mode =
        (uint32_t)(rtl_interp && is_noperspective(rtl_locs[0])) |
        ((uint32_t)(rtl_interp2 && is_noperspective(rtl_locs[1])) << 1) |
        ((uint32_t)(rtl_interp && is_centroid(rtl_locs[0])) << 2) |
        ((uint32_t)(rtl_interp2 && is_centroid(rtl_locs[1])) << 3) |
        ((uint32_t)(rtl_interp3 && is_noperspective(rtl_locs[2])) << 4) |
        ((uint32_t)(rtl_interp4 && is_noperspective(rtl_locs[3])) << 5) |
        ((uint32_t)(rtl_interp3 && is_centroid(rtl_locs[2])) << 6) |
        ((uint32_t)(rtl_interp4 && is_centroid(rtl_locs[3])) << 7);
    rj.samples = samples;
    rj.sample_shading = sample_shading;
    rj.shaded_samples = shaded_samples;
    // G6.2d: derivative lines are bounded to the first two non-flat inputs
    // (blocks 0/1). Flat inputs, non-input expressions and the third/fourth
    // non-flat locations fail loudly instead of returning a fabricated
    // gradient.
    const uint32_t max_loc = frag_locs.empty() ? 0 : frag_locs.back();
    const uint32_t deriv_base = 32u + 16u * (frag_locs.empty() ? 0 : max_loc + 1);
    rj.derivatives = fi.has_derivatives;
    if (fi.has_derivatives) {
        // G6.5i: derivatives are supported at 1x and 4x/8x MSAA and for
        // centroid-qualified inputs (the unqualified interpolation plane).
        // The derivative line carries only the first two smooth/noperspective
        // inputs even when blocks 2/3 are interpolated by the extension line.
        for (uint32_t loc : fi.derivative_input_locations) {
            const auto it =
                std::find(rtl_locs.begin(), rtl_locs.end(), loc);
            const bool supported =
                !is_flat(loc) && it != rtl_locs.end() &&
                static_cast<size_t>(it - rtl_locs.begin()) < 2u;
            if (!supported) {
                *error = "vkCmdDraw: dFdx/dFdy/fwidth of fragment input "
                         "location " +
                         std::to_string(loc) +
                         " is not supported: only the first two "
                         "smooth/noperspective inputs carry derivatives "
                         "(the RTL interpolates up to four locations, but "
                         "the derivative line covers the first two)";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (fs_stride <
            deriv_base + 32u * (frag_locs.empty() ? 0 : max_loc + 1)) {
            *error = "vkCmdDraw: derivative staging does not fit the "
                     "fragment input record";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    if (fi.has_sample_mask && fi.sample_mask_offset + 4u > fout_stride) {
        *error = "vkCmdDraw: sample mask output staging does not fit the "
                 "fragment output record";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (fi.has_frag_depth && fi.frag_depth_offset + 4u > fout_stride) {
        *error = "vkCmdDraw: fragment depth output staging does not fit the "
                 "fragment output record";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (fi.has_stencil_ref &&
        fi.stencil_ref_offset + 4u > fout_stride) {
        *error = "vkCmdDraw: FragStencilRefEXT output staging does not fit the "
                 "fragment output record";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    rj.protected_operation = g_protected_operation;
    const aurora::DispatchResult raster_result =
        device->backend->rasterize(rj, device->memory);
    if (!raster_result.ok) {
        *error = "RTL primitive assembly/rasterizer: " +
                 raster_result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }
    uint32_t assembled_tris = 0;
    if (!device->memory.read(prim_count_buf.base, &assembled_tris, 4, &err)) {
        *error = "RTL assembled triangle count readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    if (assembled_tris > max_out_tris) {
        *error = "RTL primitive assembler produced " +
                 std::to_string(assembled_tris) +
                 " triangles but the staging buffer holds " +
                 std::to_string(max_out_tris);
        return VK_ERROR_DEVICE_LOST;
    }
    uint32_t produced = 0;
    if (!device->memory.read(count_buf.base, &produced, 4, &err)) {
        *error = "RTL fragment count readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    if (produced > frag_cap) {
        *error = "RTL rasterizer produced " + std::to_string(produced) +
                 " fragments but the staging buffer holds " +
                 std::to_string(frag_cap);
        return VK_ERROR_DEVICE_LOST;
    }
    if (!p->has_fragment) {
        // Vertex-only pipeline: the RTL vertex stage and primitive assembler
        // ran (their hardware counters were flushed by the raster script),
        // but no fragment stage or ROP executes.
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        return VK_SUCCESS;
    }

    // VK_EXT_discard_rectangles: the discard rectangle test is the first
    // fragment operation, before scissor/sample mask, fragment shading,
    // early fragment tests and ROP.  VkRect2D bounds are integers, so every
    // sample of a pixel is either inside or outside each rectangle; filtering
    // the RTL rasterizer's per-pixel fragment records here (before depth
    // staging, early-Z and fragment shading) is exactly the per-sample
    // coverage rule with no RTL port/MMIO/ABI change.  Active zero-area
    // rectangles remain in the list and still discard in inclusive mode.
    if (p->graphics.discard_rectangles_active &&
        !p->graphics.discard_rectangles.empty() && produced != 0) {
        const size_t bytes = static_cast<size_t>(produced) * frag_stride;
        std::vector<uint8_t> frecs(bytes);
        if (!device->memory.read(frag_buf.base, frecs.data(), bytes, &err)) {
            *error = "RTL discard rectangle fragment staging: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        std::vector<aurora::RasterScissor> rects;
        rects.reserve(p->graphics.discard_rectangles.size());
        for (const VkRect2D& r : p->graphics.discard_rectangles)
            rects.push_back({r.offset.x, r.offset.y, r.extent.width,
                             r.extent.height});
        const bool exclusive =
            p->graphics.discard_rectangle_mode ==
            VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT;
        uint32_t kept = 0;
        for (uint32_t i = 0; i < produced; ++i) {
            const uint8_t* rec =
                frecs.data() + static_cast<size_t>(i) * frag_stride;
            uint32_t x = 0, y = 0;
            std::memcpy(&x, rec + 0, 4);
            std::memcpy(&y, rec + 4, 4);
            if (aurora::raster_discard_rectangles_remove_pixel(
                    static_cast<int64_t>(x), static_cast<int64_t>(y),
                    exclusive, rects))
                continue;
            if (kept != i)
                std::memcpy(frecs.data() +
                                static_cast<size_t>(kept) * frag_stride,
                            rec, frag_stride);
            ++kept;
        }
        if (kept != produced) {
            if (kept != 0 &&
                !device->memory.write(frag_buf.base, frecs.data(),
                                      static_cast<size_t>(kept) * frag_stride,
                                      &err)) {
                *error = "RTL discard rectangle fragment write: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            if (!device->memory.write(count_buf.base, &kept, 4, &err)) {
                *error = "RTL discard rectangle count write: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            produced = kept;
        }
    }

    // Map the RTL encoding to the host bias-domain encoding (D16 -> raw_max
    // 65535, X8 -> 24-bit domain, S8 -> no depth domain).
    const uint32_t rtl_bias_fmt = depth_format == 3   ? 4u
                                 : depth_format == 4 ? 1u
                                 : depth_format == 5 ? 3u
                                                      : depth_format;
    const uint32_t rtl_bias_raw_max = depth_bias_raw_max_u32(rtl_bias_fmt);
    const bool rtl_bias_slope_enabled =
        p->graphics.depth_bias_enable && p->graphics.depth_bias_slope != 0.0f;
    const bool rtl_bias_active =
        p->graphics.depth_bias_enable &&
        (p->graphics.depth_bias_constant != 0.0f ||
         p->graphics.depth_bias_slope != 0.0f ||
         p->graphics.depth_bias_clamp != 0.0f);
    auto rtl_slope_for_record = [&](const uint8_t* rec) -> double {
        if (!rtl_bias_slope_enabled) return 0.0;
        uint32_t mq = 0;
        std::memcpy(&mq, rec + 12, 4);
        return static_cast<double>(mq) / 16777215.0;
    };
    auto rtl_bias_units_for_record = [&](const uint8_t* rec) -> int32_t {
        return effective_depth_bias_units(
            p->graphics.depth_bias_constant, p->graphics.depth_bias_clamp,
            rtl_bias_fmt, p->graphics.depth_bias_slope,
            rtl_slope_for_record(rec), p->graphics.depth_bias_representation,
            p->graphics.depth_bias_exact);
    };

    // D32_S8/D16 compare and write wider storage words while the RTL
    // rasterizer emits 24-bit depths; scale each fragment record's depth word
    // (and each per-sample depth word for MSAA) once before the early-Z pass
    // and host glue/late ROP. Depth bias (constant+slope, clamped together) is
    // applied in the same staging pass in the attachment's raw depth domain
    // so early-Z/Hi-Z and the late ROP test/write the identical biased value.
    // VK_EXT_depth_clamp_control USER_DEFINED_RANGE_EXT clamps the same
    // rasterized depths in [0,1] before bias/early-Z/Rop; the draw validation
    // guarantees the user range is contained in every viewport range so the
    // RTL rasterizer's viewport clamp does not discard information first.
    const bool rtl_user_clamp =
        depth_clamp_range_user_defined(device, p->graphics) &&
        p->graphics.depth_clamp_requested;
    uint32_t rtl_clamp_lo = 0;
    uint32_t rtl_clamp_hi = 0xFFFFFFu;
    if (rtl_user_clamp) {
        rtl_clamp_lo = depth24_from_float(
            p->graphics.depth_clamp_range.minDepthClamp);
        rtl_clamp_hi = depth24_from_float(
            p->graphics.depth_clamp_range.maxDepthClamp);
        if (rtl_clamp_lo > rtl_clamp_hi) std::swap(rtl_clamp_lo, rtl_clamp_hi);
    }
    const bool rtl_stage_depths =
        (depth_format == 2 || depth_format == 3) ||
        (rtl_bias_active && rtl_bias_raw_max > 0) || rtl_user_clamp;
    if (rtl_stage_depths && produced != 0) {
        const size_t bytes = static_cast<size_t>(produced) * frag_stride;
        std::vector<uint8_t> frecs(bytes);
        if (!device->memory.read(frag_buf.base, frecs.data(), bytes, &err)) {
            *error = "RTL depth fragment staging: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        for (uint32_t i = 0; i < produced; ++i) {
            uint8_t* rec = frecs.data() + static_cast<size_t>(i) * frag_stride;
            if (rtl_user_clamp) {
                auto clamp24 = [&](size_t off) {
                    uint32_t v = 0;
                    std::memcpy(&v, rec + off, 4);
                    v &= 0xFFFFFFu;
                    if (v < rtl_clamp_lo) v = rtl_clamp_lo;
                    if (v > rtl_clamp_hi) v = rtl_clamp_hi;
                    std::memcpy(rec + off, &v, 4);
                };
                clamp24(8);
                if (samples >= 4) {
                    for (uint32_t s = 0; s < samples; ++s)
                        clamp24(68 + 4 * s);
                }
            }
            const int32_t bias_units =
                (rtl_bias_active && rtl_bias_raw_max > 0)
                    ? rtl_bias_units_for_record(rec)
                    : 0;
            auto stage_depth = [&](size_t off) {
                uint32_t v = 0;
                std::memcpy(&v, rec + off, 4);
                if (depth_format == 2) v = depth24_to_32(v);
                else if (depth_format == 3) v = depth16_from_24(v);
                if (rtl_bias_active && rtl_bias_raw_max > 0)
                    v = apply_depth_bias_raw(v, bias_units,
                                             rtl_bias_raw_max);
                std::memcpy(rec + off, &v, 4);
            };
            if (samples >= 4) {
                // MSAA line 0 stays the rasterizer's 24-bit pixel/sample
                // depth for gl_FragCoord.z; the per-sample side-line depths
                // drive the early-Z/ROP tests and writes.
                for (uint32_t s = 0; s < samples; ++s)
                    stage_depth(68 + 4 * s);
            } else {
                stage_depth(8);
            }
        }
        if (!device->memory.write(frag_buf.base, frecs.data(), bytes, &err)) {
            *error = "RTL depth fragment write: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
    }

    // ---- RTL depth/stencil staging ----------------------------------------
    // D24S8 is already the packed ROP layout, so it is used in place. D32 is
    // compared as a 24-bit integer (legacy path) or as a full u32 with a
    // separate u8 stencil scratch (D32_SFLOAT_S8_UINT). Staging runs before
    // the early-Z pass, which reads the depth attachment.
    if (depth_used) {
        const size_t depth_values =
            static_cast<size_t>(pixels) * samples;
        if (depth_format == 0) {
            std::vector<uint32_t> d24(depth_values);
            const float* src = reinterpret_cast<const float*>(
                image_pixels(device, depth_image, &err));
            if (!src) {
                *error = "RTL depth staging: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            src = reinterpret_cast<const float*>(
                reinterpret_cast<const uint8_t*>(src) + rtl_depth_layer_off);
            for (size_t i = 0; i < d24.size(); ++i)
                d24[i] = depth24_from_float(src[i]);
            if (!depth_scratch.alloc(&device->memory, d24.size() * 4, &err,
                                     64) ||
                !device->memory.write(depth_scratch.base, d24.data(),
                                      d24.size() * 4, &err)) {
                *error = "RTL depth staging: " + err;
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        } else if (depth_format == 2) {
            const uint8_t* src = image_pixels(device, depth_image, &err);
            if (!src) {
                *error = "RTL D32S8 staging: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            src += rtl_depth_layer_off;
            std::vector<uint32_t> d32(depth_values);
            std::vector<uint8_t> st(depth_values);
            for (size_t i = 0; i < depth_values; ++i) {
                float d = 0.0f;
                std::memcpy(&d, src + i * 8, 4);
                d32[i] = depth32_from_float(d);
                st[i] = src[i * 8 + 4];
            }
            if (!depth_scratch.alloc(&device->memory, d32.size() * 4, &err,
                                     64) ||
                !stencil_scratch.alloc(&device->memory, st.size(), &err,
                                       64) ||
                !device->memory.write(depth_scratch.base, d32.data(),
                                      d32.size() * 4, &err) ||
                !device->memory.write(stencil_scratch.base, st.data(),
                                      st.size(), &err)) {
                *error = "RTL D32S8 staging: " + err;
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        }
    }

    // G6.3b: the ROP compares raw attachment units; VK_EXT_depth_range_unrestricted
    // allows bounds outside [0,1], handled by depth_bounds_raw_range without
    // folding a wholly-outside range onto a storage endpoint. The constant
    // bias is one depth-storage unit per Vulkan r (the fixed-point ULP).
    uint32_t depth_bounds_min_raw = 0;
    uint32_t depth_bounds_max_raw = 0;
    depth_bounds_raw_range(depth_format, false,
                           p->graphics.depth_bounds_min,
                           p->graphics.depth_bounds_max,
                           &depth_bounds_min_raw, &depth_bounds_max_raw);

    // ---- early-Z: test-only pass before the fragment shader ---------------
    // The supported 1x/4x/8x paths run a test-only ROP pass over the rasterized
    // fragments. It compacts the survivors in place (survivor count in
    // count_buf) and never writes colour, depth or stencil, so the normal ROP
    // below still owns every write and the image is unchanged. G6.3f tests all
    // eight depth compares exactly per fragment/sample; NOTEQUAL with
    // same-draw depth writes defers loudly because an earlier passing write can
    // change a later fragment's equality result. Stencil-aware early-Z is
    // enabled when the stencil attachment is invariant across the pass (write
    // mask zero or every stencil op KEEP); with a mutating stencil state the
    // pass is deferred loudly to the late-Z ROP instead of dropping stencil
    // writes. Hi-Z is restricted to the four monotone depth compares (with
    // invariant stencil when present); other early-Z compares fall back loudly
    // to the exact per-fragment/sample path.
    const VkStencilOpState& ez_stencil = p->graphics.stencil;
    const bool stencil_ops_noop =
        ez_stencil.writeMask == 0 ||
        (ez_stencil.failOp == VK_STENCIL_OP_KEEP &&
         ez_stencil.depthFailOp == VK_STENCIL_OP_KEEP &&
         ez_stencil.passOp == VK_STENCIL_OP_KEEP);
    const bool stencil_early_z_safe = !stencil_used || stencil_ops_noop;
    // G6.3e: 4x/8x MSAA extends the test-only pass with per-sample coverage,
    // per-sample depth and (on D24S8/D32S8) per-sample stencil decisions.
    // Alpha-to-coverage/alpha-to-one pipelines (coverage derived after
    // shading) stay on the late-Z path loudly. Derivative-producing fragments
    // use a second line that is not an MSAA side record, so they also defer.
    const bool hz_monotone = depth_func == 0u || depth_func == 1u ||
                             depth_func == 2u || depth_func == 4u ||
                             depth_func == 5u;
    const bool noteq_depth_write_deferred =
        depth_func == 7u && rtl_depth_test && rtl_depth_write;
    const bool alpha_early_z_unsafe =
        p->graphics.alpha_to_coverage || p->graphics.alpha_to_one;
    uint64_t ez_tested = 0, ez_rejected = 0, ez_shaded = 0, ez_cycles = 0;
    uint64_t ez_hz_tiles = 0, ez_hz_tiles_rejected = 0,
             ez_hz_frags_skipped = 0, ez_hz_cycles = 0;
    uint64_t ez_hz_l1_tiles = 0, ez_hz_l1_rejected = 0,
             ez_hz_l2_tiles = 0, ez_hz_l2_rejected = 0, ez_hz_levels = 0;
    bool early_z_used = false;
    // G6.2e: the early-Z ROP compacts 64-byte 1x or 128-byte MSAA prefixes;
    // fragment records with a final block 2/3 extension line (3/4 non-flat
    // varying locations) cannot be compacted at a different stride without
    // losing that extension, so they defer early-Z/Hi-Z loudly to late-Z.
    const bool early_tests = fi.early_fragment_tests;
    if (shader_layer && early_tests) {
        *error = "vkCmdDraw: EarlyFragmentTests with vertex gl_Layer output "
                 "is not supported on the RTL backend (use RefBackend)";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (shader_layer && depth_image != nullptr &&
        (depth_format == 0 || depth_format == 2)) {
        *error = "vkCmdDraw: vertex gl_Layer output with D32_SFLOAT or "
                 "D32_SFLOAT_S8_UINT depth on the RTL backend is not "
                 "supported (use D24_UNORM_S8_UINT or RefBackend)";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool early_tests_test_enabled =
        depth_image != nullptr &&
        (depth_test_used || stencil_used);
    const bool ez_test_enabled =
        early_tests ? early_tests_test_enabled : rtl_depth_test;
    // A fragment shader with storage side effects must not be skipped by a
    // late-Z optimization; it only runs for early-test survivors when the
    // shader itself declares EarlyFragmentTests.  gl_FragDepth writes change
    // the tested depth in the late-Z path, so such fragments must shade
    // before the depth test unless EarlyFragmentTests ignores FragDepth.
    // EarlyFragmentTests is required semantic early testing, not an optional
    // optimization.
    const bool ez_allowed =
        early_tests || (!fi.has_storage_side_effects &&
                        !fi.has_frag_depth && !fi.has_stencil_ref);
    const bool ez_eligible =
        produced != 0 && (samples == 1 || msaa) && depth_image != nullptr &&
        ez_test_enabled && ez_allowed &&
        stencil_early_z_safe && !fi.has_derivatives && !rtl_interp3 &&
        !noteq_depth_write_deferred && !alpha_early_z_unsafe &&
        !shader_layer && rtl_graphics_early_z();
    if (early_tests) {
        if (msaa) {
            *error = "vkCmdDraw: RTL EarlyFragmentTests at 4x/8x MSAA is not "
                     "implemented (use the host RefBackend)";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (early_tests_test_enabled && !ez_eligible) {
            *error = "vkCmdDraw: RTL EarlyFragmentTests requires the 1x "
                     "early-Z test pass, which cannot represent this "
                     "pipeline (mutating stencil ops, derivatives, alpha-to-"
                     "coverage/one, NOTEQUAL with depth writes, 3+ smooth "
                     "varyings, or AURORA_VK_EARLY_Z=0)";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (ez_eligible) {
        aurora::RopJob ez;
        ez.early_z = true;
        ez.fragment_base = frag_buf.base;
        ez.count_addr = count_buf.base;
        ez.color_count = color_count;
        ez.color_base = color_count > 0 ? rtl_color_device_addr(0) : 0;
        ez.width = rop_width;
        ez.height = rop_height;
        ez.depth_enable = rtl_depth_test;
        ez.depth_write = false;
        ez.depth_func = depth_func;
        ez.depth_format = depth_format;
        ez.samples = samples;
        ez.sample_mask = p->graphics.sample_mask &
                         (samples == 8 ? 0xFFu : (samples == 4 ? 0xFu : 0x1u));
        if (depth_format == 1 || depth_format == 3 || depth_format == 4) {
            ez.depth_base = depth_image->device_address + rtl_depth_layer_off;
        } else if (depth_format == 2) {
            ez.depth_base = depth_scratch.base;
        } else if (depth_format == 5) {
            ez.depth_base = 0;
            ez.stencil_base = depth_image->device_address + rtl_depth_layer_off;
        } else {
            ez.depth_base = depth_scratch.base;
        }
        ez.depth_bounds_enable = rtl_depth_bounds;
        ez.depth_bounds_min = depth_bounds_min_raw;
        ez.depth_bounds_max = depth_bounds_max_raw;
        ez.depth_bias = 0;  // bias already staged into the fragment depths
        if (stencil_used) {
            ez.stencil_enable = true;
            ez.stencil_func = static_cast<uint32_t>(ez_stencil.compareOp);
            ez.stencil_ref = ez_stencil.reference;
            ez.stencil_read_mask = ez_stencil.compareMask;
            ez.stencil_write_mask = ez_stencil.writeMask;
            ez.stencil_sfail = static_cast<uint32_t>(ez_stencil.failOp);
            ez.stencil_zfail = static_cast<uint32_t>(ez_stencil.depthFailOp);
            ez.stencil_zpass = static_cast<uint32_t>(ez_stencil.passOp);
            if (depth_format == 2)
                ez.stencil_base = stencil_scratch.base;
            else if (depth_format == 5)
                ez.stencil_base =
                    depth_image->device_address + rtl_depth_layer_off;
        }
        // Hi-Z covers the four monotone depth compares and, for invariant
        // stencil states, carries bounded per-tile masked stencil min/max so a
        // tile is rejected only when no covered sample can pass both tests.
        // Non-monotone depth compares stay on the exact early-Z path loudly.
        // Hi-Z is defined only for a depth-enabled early-Z job; a
        // stencil-only early test uses the exact per-fragment path.
        ez.hiz_enable = rtl_graphics_hiz() && hz_monotone &&
                        rtl_depth_test;
        if (rtl_graphics_hiz() && !hz_monotone)
            std::fprintf(stderr,
                         "aurora-gfx-rtl: Hi-Z deferred for non-monotone "
                         "depth compare %u; using the exact per-fragment/"
                         "per-sample early-Z test\n", depth_func);
        ez.protected_operation = g_protected_operation;
        const aurora::DispatchResult ez_result =
            device->backend->rop(ez, device->memory);
        if (!ez_result.ok) {
            *error = "RTL early-Z: " + ez_result.fault.message;
            return VK_ERROR_DEVICE_LOST;
        }
        ez_tested = ez_result.ez_tested;
        ez_rejected = ez_result.ez_rejected;
        ez_shaded = ez_result.ez_shaded;
        ez_cycles = ez_result.ez_cycles;
        ez_hz_tiles = ez_result.ez_hz_tiles;
        ez_hz_tiles_rejected = ez_result.ez_hz_tiles_rejected;
        ez_hz_frags_skipped = ez_result.ez_hz_frags_skipped;
        ez_hz_cycles = ez_result.ez_hz_cycles;
        ez_hz_l1_tiles = ez_result.ez_hz_l1_tiles;
        ez_hz_l1_rejected = ez_result.ez_hz_l1_tiles_rejected;
        ez_hz_l2_tiles = ez_result.ez_hz_l2_tiles;
        ez_hz_l2_rejected = ez_result.ez_hz_l2_tiles_rejected;
        ez_hz_levels = ez_result.ez_hz_levels;
        produced = static_cast<uint32_t>(ez_result.passed);
        early_z_used = true;
        if (produced > frag_cap) {
            *error = "RTL early-Z reported " + std::to_string(produced) +
                     " survivors but the staging buffer holds " +
                     std::to_string(frag_cap);
            return VK_ERROR_DEVICE_LOST;
        }
    } else if (produced != 0 &&
               (rtl_depth_test || stencil_used) &&
               rtl_graphics_early_z()) {
        if (stencil_used && !stencil_early_z_safe) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for stencil write "
                         "operations (writeMask=0x%02x fail/depthFail/pass=%u/%u/%u); "
                         "shading every rasterized fragment\n",
                         ez_stencil.writeMask,
                         static_cast<unsigned>(ez_stencil.failOp),
                         static_cast<unsigned>(ez_stencil.depthFailOp),
                         static_cast<unsigned>(ez_stencil.passOp));
        } else if (fi.has_derivatives) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for derivative-"
                         "producing fragment records (two-line record); "
                         "shading every rasterized fragment\n");
        } else if (rtl_interp3) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for G6.2e "
                         "block2/3 varying extension records (3/4 locations); "
                         "shading every rasterized fragment\n");
        } else if (alpha_early_z_unsafe) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for alpha-to-"
                         "coverage/alpha-to-one at %ux MSAA; shading every "
                         "covered pixel\n", samples);
        } else if (noteq_depth_write_deferred) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for NOTEQUAL depth "
                         "compare with depth writes (same-draw ordering); "
                         "shading every rasterized fragment\n");
        } else if (fi.has_storage_side_effects) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for fragment "
                         "storage side effects (late-Z semantics); shading "
                         "every rasterized fragment\n");
        } else if (fi.has_frag_depth) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for gl_FragDepth "
                         "writes (late-Z semantics); shading every rasterized "
                         "fragment\n");
        } else if (fi.has_stencil_ref) {
            std::fprintf(stderr,
                         "aurora-gfx-rtl: early-Z deferred for "
                         "FragStencilRefEXT writes (late-Z semantics); "
                         "shading every rasterized fragment\n");
        }
    }

    if (produced == 0) {
        // A fully occluded draw (or one the rasterizer produced no fragments
        // for) launches no FS and runs no normal ROP.  It still happened, so
        // keep one draw line per raster: the stage accounting in
        // run_graphics_rtl.py and the early-Z counters depend on it.
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        std::fprintf(stderr,
                     "aurora-gfx-rtl: draw %u vertices, %u/%u triangles, "
                     "0 fragments (0 passed), vs=%llu raster=%llu "
                     "fs=0 fs_invocations=0 rop=0 cycles, "
                     "early_z=%s tested=%llu rejected=%llu shaded=%llu "
                     "ez_cycles=%llu hiz_tiles=%llu hiz_rejected=%llu "
                     "hiz_skipped=%llu hiz_cycles=%llu "
                     "hiz_l1_tiles=%llu hiz_l1_rejected=%llu "
                     "hiz_l2_tiles=%llu hiz_l2_rejected=%llu "
                     "hiz_levels=%llu\n",
                     vcount, assembled_tris, total_input_tris,
                     static_cast<unsigned long long>(vs_result.cycles),
                     static_cast<unsigned long long>(raster_result.cycles),
                     early_z_used ? "on" : "off",
                     static_cast<unsigned long long>(ez_tested),
                     static_cast<unsigned long long>(ez_rejected),
                     static_cast<unsigned long long>(ez_shaded),
                     static_cast<unsigned long long>(ez_cycles),
                     static_cast<unsigned long long>(ez_hz_tiles),
                     static_cast<unsigned long long>(ez_hz_tiles_rejected),
                     static_cast<unsigned long long>(ez_hz_frags_skipped),
                     static_cast<unsigned long long>(ez_hz_cycles),
                     static_cast<unsigned long long>(ez_hz_l1_tiles),
                     static_cast<unsigned long long>(ez_hz_l1_rejected),
                     static_cast<unsigned long long>(ez_hz_l2_tiles),
                     static_cast<unsigned long long>(ez_hz_l2_rejected),
                     static_cast<unsigned long long>(ez_hz_levels));
        return VK_SUCCESS;
    }
    // EarlyFragmentTests performs the depth/stencil test, depth/stencil
    // writes, and occlusion sample counting before fragment shading.  The
    // early-Z pass above filtered and compacted the surviving records without
    // changing attachments; this zero-colour-mask ROP pass now applies the
    // writes and query count in fragment order before the shader runs.  The
    // final ROP after shading only writes colour.
    if (early_tests) {
        aurora::RopJob pre;
        pre.fragment_base = frag_buf.base;
        pre.count_addr = count_buf.base;
        pre.color_base = color_count > 0 ? rtl_color_device_addr(0) : 0;
        pre.width = rop_width;
        pre.height = rop_height;
        pre.depth_enable = depth_test_used && depth_image != nullptr;
        pre.depth_write = depth_test_used && depth_image != nullptr &&
                          rtl_depth_write;
        pre.depth_func = depth_func;
        pre.color_format = color_format;
        // The EarlyFragmentTests pass has zero colour write masks; extended
        // source records are not used there (the source line is added after
        // shading for the final ROP job), so keep its record stride 64.
        pre.color_count = ext_src_mode ? 0 : color_count;
        const uint64_t mrt_bases[4] = {
            color_count > 0 ? rtl_color_device_addr(0) : 0,
            color_count > 1 ? rtl_color_device_addr(1) : 0,
            color_count > 2 ? rtl_color_device_addr(2) : 0,
            color_count > 3 ? rtl_color_device_addr(3) : 0};
        pre.color_base1 = mrt_bases[1];
        pre.color_base2 = mrt_bases[2];
        pre.color_base3 = mrt_bases[3];
        pre.color_format1 = color_count > 1 ? color_formats[1] : 0;
        pre.color_format2 = color_count > 2 ? color_formats[2] : 0;
        pre.color_format3 = color_count > 3 ? color_formats[3] : 0;
        // Zero colour masks: the early pass only performs depth/stencil writes
        // and query counting; colour is written after shading.
        pre.write_mask = 0;
        pre.write_mask1 = 0;
        pre.write_mask2 = 0;
        pre.write_mask3 = 0;
        pre.depth_format = depth_format;
        pre.samples = samples;
        pre.sample_mask = p->graphics.sample_mask &
                          (samples == 8 ? 0xFFu
                                        : (samples == 4 ? 0xFu : 0x1u));
        pre.depth_bounds_enable = rtl_depth_bounds;
        pre.depth_bounds_min = depth_bounds_min_raw;
        pre.depth_bounds_max = depth_bounds_max_raw;
        pre.depth_bias = 0;  // bias already staged into the fragment depths
        QuerySlotState* occ_slot =
            active_query_slot(qstate, VK_QUERY_TYPE_OCCLUSION);
        pre.query_addr = occ_slot ? occ_slot->result_addr : 0;
        if (depth_image != nullptr) {
            if (depth_format == 1 || depth_format == 3 || depth_format == 4) {
                pre.depth_base =
                    depth_image->device_address + rtl_depth_layer_off;
            } else if (depth_format == 2) {
                pre.depth_base = depth_scratch.base;
                pre.stencil_base = stencil_scratch.base;
            } else if (depth_format == 5) {
                pre.depth_base = 0;
                pre.stencil_base =
                    depth_image->device_address + rtl_depth_layer_off;
            } else {
                pre.depth_base = depth_scratch.base;
            }
        }
        if (stencil_used) {
            const VkStencilOpState& st = p->graphics.stencil;
            pre.stencil_enable = true;
            pre.stencil_func = static_cast<uint32_t>(st.compareOp);
            pre.stencil_ref = st.reference;
            pre.stencil_read_mask = st.compareMask;
            pre.stencil_write_mask = st.writeMask;
            pre.stencil_sfail = static_cast<uint32_t>(st.failOp);
            pre.stencil_zfail = static_cast<uint32_t>(st.depthFailOp);
            pre.stencil_zpass = static_cast<uint32_t>(st.passOp);
        }
        pre.protected_operation = g_protected_operation;
        const aurora::DispatchResult pre_result =
            device->backend->rop(pre, device->memory);
        if (!pre_result.ok) {
            *error = "RTL early fragment tests: " +
                     pre_result.fault.message;
            return VK_ERROR_DEVICE_LOST;
        }
    }
    std::vector<uint8_t> frags(static_cast<size_t>(produced) * frag_stride);
    if (!device->memory.read(frag_buf.base, frags.data(), frags.size(), &err)) {
        *error = "RTL fragment readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- host glue: interpolated depth and varyings, compaction -----------
    std::vector<uint8_t> kept(static_cast<size_t>(produced) * rop_stride);
    std::vector<uint32_t> kept_layers;
    kept_layers.reserve(produced);
    std::vector<uint8_t> fin_data(static_cast<size_t>(fs_slots) * fs_stride, 0);
    uint32_t kept_count = 0;
    for (uint32_t i = 0; i < produced; ++i) {
        const uint8_t* rec = frags.data() + static_cast<size_t>(i) * frag_stride;
        uint32_t x = 0, y = 0, prim_index = 0;
        std::memcpy(&x, rec + 0, 4);
        std::memcpy(&y, rec + 4, 4);
        std::memcpy(&prim_index, rec + 28, 4);
        if (x >= width || y >= height) continue;
        if (prim_index >= total_input_tris) {
            *error = "RTL rasterizer emitted fragment with invalid primitive "
                     "index " +
                     std::to_string(prim_index);
            return VK_ERROR_DEVICE_LOST;
        }
        uint32_t rec_sample_id = 0;
        uint32_t rec_full_cov = 1;
        float rec_sx = 0.5f, rec_sy = 0.5f;
        if (msaa) {
            uint32_t covw = 0;
            std::memcpy(&covw, rec + 64, 4);
            rec_full_cov = covw & (samples == 8 ? 0xFFu : 0xFu);
        }
        if (sample_shading) {
            uint32_t sid = 0, full = 0;
            std::memcpy(&sid, rec + 100, 4);
            std::memcpy(&full, rec + 104, 4);
            rec_sample_id = sid & 7u;
            rec_full_cov = full & (samples == 8 ? 0xFFu : 0xFu);
            if (rec_sample_id >= samples ||
                (rec_full_cov & (1u << rec_sample_id)) == 0) {
                *error = "RTL rasterizer emitted an invalid sample-shaded "
                         "fragment (sample id " +
                         std::to_string(rec_sample_id) + ", coverage " +
                         std::to_string(rec_full_cov) + ")";
                return VK_ERROR_DEVICE_LOST;
            }
            if (!sample_position(samples, rec_sample_id, &rec_sx, &rec_sy)) {
                *error = "internal error: invalid sample position index";
                return VK_ERROR_DEVICE_LOST;
            }
        }
        const uint32_t frag_inst = prim_index / input_tris;
        const uint32_t local_prim = prim_index % input_tris;
        const uint32_t* prim_pos =
            din.prim_slots.data() + 3ull * local_prim;
        auto prim_slot = [&](int k) -> uint32_t {
            if (!cmd.indexed) return prim_pos[k];
            const int64_t eff =
                static_cast<int64_t>(cmd.vertex_offset) +
                din.indices[prim_pos[k]];
            return static_cast<uint32_t>(eff - din.base_vertex);
        };
        uint32_t frag_layer = rtl_view_index;
        if (shader_layer) {
            const uint8_t prov_slot =
                rj.provoking_last ? din.provoking_last[local_prim]
                                  : din.provoking_first[local_prim];
            const size_t pvtx =
                static_cast<size_t>(frag_inst) * vpadded +
                prim_slot(prov_slot);
            int32_t raw_layer = 0;
            std::memcpy(&raw_layer,
                        vdata.data() + pvtx * out_stride + vi.layer_offset,
                        4);
            if (raw_layer < 0 ||
                static_cast<uint32_t>(raw_layer) >= rtl_layer_count)
                continue;
            frag_layer = static_cast<uint32_t>(raw_layer);
        }
        // The RTL rasterizer owns coverage and now also interpolates the
        // 24-bit viewport depth and up to four non-flat varying blocks (blocks
        // 0/1 in line 0, blocks 2/3 in the final extension line). The host
        // only rewrites flat provoking values from the original vertex data.
        VkViewport prim_vp = vp;
        if (vi.has_viewport_index) {
            uint32_t prov_k = 0;
            if (rj.prim_kind == 0)
                prov_k = rj.provoking_last ? 2u : 0u;
            else if (rj.prim_kind == 2)
                prov_k = rj.provoking_last ? 1u : 0u;
            const size_t pvtx =
                static_cast<size_t>(frag_inst) * vpadded + prim_slot(prov_k);
            int32_t pidx = 0;
            std::memcpy(&pidx,
                        vdata.data() + pvtx * out_stride +
                            vi.viewport_index_offset,
                        4);
            if (pidx < 0 ||
                static_cast<size_t>(pidx) >= eff_viewports.size())
                continue;
            prim_vp = eff_viewports[static_cast<size_t>(pidx)];
        }
        double sx[3], sy[3], iw[3];
        for (int k = 0; k < 3; ++k) {
            const size_t vtx =
                static_cast<size_t>(frag_inst) * vpadded + prim_slot(k);
            float clip[4] = {0, 0, 0, 1};
            std::memcpy(clip, vdata.data() + vtx * out_stride, 16);
            const double w = clip[3];
            iw[k] = (std::fabs(w) >= 1e-12) ? 1.0 / w : 0.0;
            sx[k] = static_cast<double>(prim_vp.x) +
                    (static_cast<double>(clip[0]) * iw[k] * 0.5 + 0.5) *
                        static_cast<double>(prim_vp.width);
            sy[k] = static_cast<double>(prim_vp.y) +
                    (static_cast<double>(clip[1]) * iw[k] * 0.5 + 0.5) *
                        static_cast<double>(prim_vp.height);
        }
        const double px = static_cast<double>(x) + rec_sx;
        const double py = static_cast<double>(y) + rec_sy;
        auto edge = [](double ax, double ay, double bx, double by, double qx,
                       double qy) {
            return (bx - ax) * (qy - ay) - (by - ay) * (qx - ax);
        };
        const bool is_point = rj.prim_kind == 1;
        const bool is_line = rj.prim_kind == 2;
        double l0 = 0.0, l1 = 0.0, l2 = 0.0, denom = 0.0;
        double area2 = 0.0;
        bool front = true;
        if (is_point) {
            // A point's fragment carries the single vertex's data.
            l0 = 1.0;
            denom = iw[0];
        } else if (is_line) {
            // Strict-line projection of the fragment centre onto the segment;
            // the third slot duplicates the second endpoint.
            const double dx = sx[1] - sx[0];
            const double dy = sy[1] - sy[0];
            const double len2 = dx * dx + dy * dy;
            if (!(len2 > 0.0)) continue;
            const double t =
                ((px - sx[0]) * dx + (py - sy[0]) * dy) / len2;
            l0 = 1.0 - t;
            l1 = t;
            denom = l0 * iw[0] + l1 * iw[1];
            if (!(std::fabs(denom) >= 1e-12)) continue;
            front = true;
        } else {
            area2 = edge(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
            if (!(std::fabs(area2) >= 1e-12)) continue;
            front = front_ccw ? (area2 < 0.0) : (area2 > 0.0);
            l0 = edge(sx[1], sy[1], sx[2], sy[2], px, py) / area2;
            l1 = edge(sx[2], sy[2], sx[0], sy[0], px, py) / area2;
            l2 = 1.0 - l0 - l1;
            denom = l0 * iw[0] + l1 * iw[1] + l2 * iw[2];
            if (!(std::fabs(denom) >= 1e-12)) continue;
        }
        // Host-interpolated (third and later) centroid varyings evaluate at
        // the same shared averaged-centroid position as the RTL blocks: the
        // rounded Q16.16 average of the covered sample positions when MSAA is
        // active and sample shading is off; under sample shading the base
        // l/denom already point at the selected sample position, and at 1x
        // the pixel centre is the centroid.
        bool centroid_point = false;
        double cl0 = l0, cl1 = l1, cl2 = l2, cdenom = denom;
        if (msaa && !sample_shading && !is_point && !is_line &&
            !fi.centroid_input_locations.empty() &&
            std::fabs(area2) >= 1e-12 && rec_full_cov != 0) {
            double ox = 0.5, oy = 0.5;
            averaged_centroid_offset(samples, rec_full_cov, &ox, &oy);
            const double cx = static_cast<double>(x) + ox;
            const double cy = static_cast<double>(y) + oy;
            cl0 = edge(sx[1], sy[1], sx[2], sy[2], cx, cy) / area2;
            cl1 = edge(sx[2], sy[2], sx[0], sy[0], cx, cy) / area2;
            cl2 = 1.0 - cl0 - cl1;
            cdenom = cl0 * iw[0] + cl1 * iw[1] + cl2 * iw[2];
            centroid_point = std::fabs(cdenom) >= 1e-12;
        }

        uint32_t rtl_depth = 0;
        std::memcpy(&rtl_depth, rec + 8, 4);
        const uint32_t d24 = rtl_depth & 0xFFFFFFu;
        const bool depth_word_is_d32 = (depth_format == 2) && !msaa;
        const bool depth_word_is_d16 = (depth_format == 3) && !msaa;

        uint8_t* out = kept.data() + static_cast<size_t>(kept_count) * rop_stride;
        std::memset(out, 0, rop_stride);
        std::memcpy(out, rec, std::min(frag_stride, rop_stride));
        std::memset(out + 24, 0, 16);  // fragment shader writes the colour
        uint8_t* fin_rec = fin_data.data() + static_cast<size_t>(kept_count) * fs_stride;
        std::memcpy(fin_rec + 0, &x, 4);
        std::memcpy(fin_rec + 4, &y, 4);
        float frag_depth = depth_word_is_d32
                               ? depth_from_32(rtl_depth)
                               : depth_word_is_d16
                                     ? depth_from_16(rtl_depth)
                                     : depth_from_24(d24);
        // The 1x line-0 depth was biased in raw attachment units by the
        // staging pass; MSAA keeps line 0 in the 24-bit domain and exposes
        // the biased sample depths in the side line for the ROP, so add the
        // same normalized bias for gl_FragCoord.z here.
        if (msaa && rtl_bias_active && rtl_bias_raw_max > 0) {
            const double nb = normalized_depth_bias(
                rtl_bias_units_for_record(rec), rtl_bias_fmt);
            frag_depth = static_cast<float>(frag_depth + nb);
            if (!(frag_depth >= 0.0f)) frag_depth = 0.0f;
            if (frag_depth > 1.0f) frag_depth = 1.0f;
        }
        std::memcpy(fin_rec + 8, &frag_depth, 4);
        uint32_t rtl_invw_q = 0;
        std::memcpy(&rtl_invw_q, rec + 20, 4);
        const float frag_w = rtl_interp
            ? static_cast<float>(rtl_invw_q / 65536.0)
            : static_cast<float>(denom);
        std::memcpy(fin_rec + 12, &frag_w, 4);
        const uint32_t facing = front ? 1u : 0u;
        std::memcpy(fin_rec + 16, &facing, 4);
        if (fi.sample_builtins_offset != 0) {
            if (fi.sample_builtins_offset + 16u > fs_stride) {
                *error = "vkCmdDraw: sample builtins staging does not fit "
                         "the fragment input record";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const uint32_t off = fi.sample_builtins_offset;
            const uint32_t sid = sample_shading ? rec_sample_id : 0u;
            const float bsx = sample_shading ? rec_sx : 0.5f;
            const float bsy = sample_shading ? rec_sy : 0.5f;
            const uint32_t pmask =
                p->graphics.sample_mask &
                (samples == 8 ? 0xFFu : (samples == 4 ? 0xFu : 1u));
            const uint32_t mask_in =
                (msaa ? rec_full_cov : 1u) & pmask;
            std::memcpy(fin_rec + off + 0, &sid, 4);
            std::memcpy(fin_rec + off + 4, &bsx, 4);
            std::memcpy(fin_rec + off + 8, &bsy, 4);
            std::memcpy(fin_rec + off + 12, &mask_in, 4);
        }
        if (fi.has_primitive_id) {
            if (fi.primitive_id_offset + 16u > fs_stride) {
                *error = "vkCmdDraw: primitive id staging does not fit the "
                         "fragment input record";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            // Vulkan BuiltIn PrimitiveId is the 0-based input primitive
            // ordinal within the current instance: it resets for every
            // instance and primitive restart does not affect it. The RTL
            // assembler stamps the global primitive id across instances
            // (instance * input_tris + local_prim), so reduce it per instance.
            const int32_t prim_id = static_cast<int32_t>(local_prim);
            std::memcpy(fin_rec + fi.primitive_id_offset, &prim_id, 4);
        }
        if (fi.has_layer_input) {
            if (fi.layer_input_offset + 16u > fs_stride) {
                *error = "vkCmdDraw: Layer input staging does not fit the "
                         "fragment input record";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const int32_t layer_value = static_cast<int32_t>(frag_layer);
            std::memcpy(fin_rec + fi.layer_input_offset, &layer_value, 4);
        }
        if (fi.has_point_coord) {
            if (fi.point_coord_offset + 16u > fs_stride) {
                *error = "vkCmdDraw: point coordinate staging does not fit "
                         "the fragment input record";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            float pcu = 0.0f, pcv = 0.0f;
            if (is_point) {
                double ps = 1.0;
                if (vi.has_point_size) {
                    const size_t pvtx =
                        static_cast<size_t>(frag_inst) * vpadded +
                        prim_slot(0);
                    float raw_ps = 1.0f;
                    std::memcpy(&raw_ps,
                                vdata.data() + pvtx * out_stride +
                                    vi.point_size_offset,
                                4);
                    if (!std::isfinite(raw_ps)) raw_ps = 1.0f;
                    if (raw_ps < 1.0f) raw_ps = 1.0f;
                    if (raw_ps > 64.0f) raw_ps = 64.0f;
                    ps = std::llround(static_cast<double>(raw_ps) * 16.0) /
                         16.0;
                }
                const double half = ps * 0.5;
                const double u = (px - (sx[0] - half)) / ps;
                const double v = (py - (sy[0] - half)) / ps;
                pcu = static_cast<float>(
                    std::min(1.0, std::max(0.0, u)));
                pcv = static_cast<float>(
                    std::min(1.0, std::max(0.0, v)));
            }
            std::memcpy(fin_rec + fi.point_coord_offset, &pcu, 4);
            std::memcpy(fin_rec + fi.point_coord_offset + 4, &pcv, 4);
        }
        // Blocks 0/1 are inline at bytes 32/48 of line 0; blocks 2/3 live
        // in the final 64-byte extension line after the MSAA/derivative side
        // lines. Its offset is fixed for the whole job.
        const size_t ext_rec_off =
            64u + (msaa ? 64u : 0u) + (fi.has_derivatives ? 64u : 0u);
        for (size_t li = 0; li < frag_locs.size(); ++li) {
            const uint32_t loc = frag_locs[li];
            bool rtl_matched = false;
            for (size_t bi = 0; bi < rtl_locs.size(); ++bi) {
                if (loc != rtl_locs[bi]) continue;
                const size_t blk_off = bi == 0
                    ? 32u
                    : bi == 1 ? 48u
                              : ext_rec_off + 16u * (bi - 2u);
                const aurora::StageVarying* fin =
                    find_stage_varying(fi.fragment_inputs, loc);
                if (fin && fin->is_float16()) {
                    uint8_t* dst = fin_rec + 32 + 16 * loc;
                    for (int c = 0; c < 4; ++c) {
                        uint32_t q = 0;
                        std::memcpy(&q, rec + blk_off + 4 * c, 4);
                        const uint16_t h = aurora::f16_from_double(
                            static_cast<int32_t>(q) / 16777216.0);
                        std::memcpy(dst + 2 * c, &h, 2);
                    }
                } else {
                    float value[4];
                    for (int c = 0; c < 4; ++c) {
                        uint32_t q = 0;
                        std::memcpy(&q, rec + blk_off + 4 * c, 4);
                        value[c] = static_cast<float>(
                            static_cast<int32_t>(q) / 16777216.0);
                    }
                    std::memcpy(fin_rec + 32 + 16 * loc, value, 16);
                }
                rtl_matched = true;
                break;
            }
            if (rtl_matched) continue;
            const aurora::StageVarying* fin_flat =
                find_stage_varying(fi.fragment_inputs, loc);
            const uint8_t fin_fmt = stage_varying_format_code(fin_flat);
            if (fin_fmt != 0) {
                if (!is_flat(loc)) {
                    *error = "vkCmdDraw: 16-bit non-flat varying location " +
                             std::to_string(loc) +
                             " was not assigned an RTL interpolation block";
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const uint8_t prov_slot =
                    rj.provoking_last ? din.provoking_last[local_prim]
                                      : din.provoking_first[local_prim];
                const size_t pvtx =
                    static_cast<size_t>(frag_inst) * vpadded +
                    prim_slot(prov_slot);
                std::memcpy(fin_rec + 32 + 16 * loc,
                            vdata.data() + pvtx * out_stride +
                                rtl_varying_base + 16u * loc,
                            8);
                continue;
            }
            float v[3][4];
            for (int k = 0; k < 3; ++k) {
                const size_t vtx =
                    static_cast<size_t>(frag_inst) * vpadded + prim_slot(k);
                std::memcpy(v[k], vdata.data() + vtx * out_stride +
                                      rtl_varying_base + 16u * loc,
                            16);
            }
            float value[4];
            const bool flat = is_flat(loc);
            const bool centroid = !flat && is_centroid(loc);
            const bool noperspective = is_noperspective(loc);
            const uint8_t prov_slot =
                rj.provoking_last ? din.provoking_last[local_prim]
                                  : din.provoking_first[local_prim];
            const double ql0 = centroid && centroid_point ? cl0 : l0;
            const double ql1 = centroid && centroid_point ? cl1 : l1;
            const double ql2 = centroid && centroid_point ? cl2 : l2;
            const double qdenom = centroid && centroid_point ? cdenom : denom;
            for (int c = 0; c < 4; ++c) {
                if (flat) {
                    // Topology-correct FIRST/LAST provoking vertex for every
                    // list/strip/fan/adjacency primitive, including polygon
                    // modes and indexed restart segments.
                    value[c] = v[prov_slot][c];
                } else if (noperspective) {
                    const double a = ql0 * v[0][c];
                    const double b = ql1 * v[1][c];
                    const double d = ql2 * v[2][c];
                    value[c] = static_cast<float>(a + b + d);
                } else {
                    const double a = ql0 * iw[0] * v[0][c];
                    const double b = ql1 * iw[1] * v[1][c];
                    const double d = ql2 * iw[2] * v[2][c];
                    value[c] = static_cast<float>((a + b + d) / qdenom);
                }
            }
            std::memcpy(fin_rec + 32 + 16 * loc, value, 16);
        }
        if (fi.has_derivatives) {
            // G6.2d/G6.5i: the derivative line (byte 64 at 1x, byte 128 after
            // the MSAA side line at 4x/8x) carries ddx0/ddy0/ddx1/ddy1 in
            // Q8.24 for blocks 0/1 only; blocks 2/3 never have derivative
            // rows (draw validation rejects them before this point).
            const size_t deriv_rec_off = msaa ? 128u : 64u;
            const size_t deriv_blocks =
                std::min<size_t>(rtl_locs.size(), 2u);
            for (size_t bi = 0; bi < deriv_blocks; ++bi) {
                for (int dir = 0; dir < 2; ++dir) {
                    for (int c = 0; c < 4; ++c) {
                        uint32_t q = 0;
                        std::memcpy(
                            &q, rec + deriv_rec_off + 32 * bi +
                                    16 * dir + 4 * c, 4);
                        const float value = static_cast<float>(
                            static_cast<int32_t>(q) / 16777216.0);
                        std::memcpy(fin_rec + deriv_base +
                                        32 * rtl_locs[bi] + 16 * dir + 4 * c,
                                    &value, 4);
                    }
                }
            }
        }
        kept_layers.push_back(frag_layer);
        ++kept_count;
    }

    if (kept_count == 0) {
        record_graphics_pipeline_stats(qstate, p, cmd, din, 0);
        return VK_SUCCESS;
    }
    // Compact the surviving fragment records so the ROP sees exactly them.
    if (!device->memory.write(frag_buf.base, kept.data(),
                              static_cast<size_t>(kept_count) * rop_stride,
                              &err) ||
        !device->memory.write(count_buf.base, &kept_count, 4, &err) ||
        !device->memory.write(fin.base, fin_data.data(), fin_data.size(),
                              &err)) {
        *error = "RTL fragment staging: " + err;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- fragment shader on the RTL ----
    const uint32_t invocations =
        ((kept_count + kRtlRasterBlock - 1) / kRtlRasterBlock) * kRtlRasterBlock;
    ScratchAllocation color_out;
    if (!color_out.alloc(&device->memory,
                         static_cast<size_t>(invocations) * fout_stride,
                         &err)) {
        *error = "RTL fragment colour staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    // G6.6b: the fragment shader now receives the pipeline constant bank, so
    // the sampled-image descriptor (and push constants) reach the RTL TMU.
    // fill_pipeline_descriptors already rejects unsupported image/sampler
    // features loudly.
    std::vector<uint8_t> fconst(aurora::abi::CONST_BANK_BYTES, 0);
    VkResult desc_result =
        fill_pipeline_descriptors(device, cmd, p, &fconst, error);
    if (desc_result != VK_SUCCESS) return desc_result;
    {
        const uint32_t live = kept_count;
        const uint32_t vbase = 0;
        std::memcpy(fconst.data() + aurora::abi::GRAPHICS_INVOCATION_COUNT,
                    &live, 4);
        std::memcpy(fconst.data() + aurora::abi::GRAPHICS_VERTEX_INDEX_BASE,
                    &vbase, 4);
    }
    const uint32_t fpush = p->layout ? p->layout->push_size : 0;
    if (fpush) {
        std::memcpy(fconst.data() + aurora::abi::PUSH_CONSTANT, cmd.push,
                    fpush > aurora::abi::PUSH_CONSTANT_MAX_BYTES
                        ? aurora::abi::PUSH_CONSTANT_MAX_BYTES
                        : fpush);
    }
    std::memcpy(fconst.data() + aurora::abi::GRAPHICS_VIEW_INDEX,
                &rtl_view_index, 4);
    aurora::ShadeJob sj;
    sj.fragment = p->fragment_kernel;
    sj.fragment.constants = std::move(fconst);
    sj.in_base = fin.base;
    sj.in_stride = static_cast<uint32_t>(fs_stride);
    sj.out_base = color_out.base;
    sj.out_stride = fout_stride;
    sj.invocations = invocations;
    sj.block = kRtlRasterBlock;
    sj.fragment.pipeline_stats_addr = stats_addr;
    sj.fragment.pipeline_stats_mask = stats_mask;
    sj.fragment.pipeline_stats_kind = 3;  // fragment
    sj.protected_operation = g_protected_operation;
    const aurora::DispatchResult shade_result =
        device->backend->shade(sj, device->memory);
    if (!shade_result.ok) {
        *error = "RTL fragment shader: " + shade_result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }

    // ---- pack the float fragment colours into the ROP record --------------
    // Word 6 carries RGBA8 (linear for sRGB targets) or RGB10A2; RGBA16 uses
    // words 7/8 for the 64-bit source colour.
    std::vector<uint8_t> colors(static_cast<size_t>(invocations) *
                                fout_stride);
    if (!device->memory.read(color_out.base, colors.data(), colors.size(),
                             &err)) {
        *error = "RTL fragment colour readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    // OpKill leaves the fragment's discard status at byte 16.  Drop those
    // fragments before the ROP sees them, exactly like the host reference
    // ROP does.
    std::vector<uint8_t> visible;
    std::vector<uint32_t> visible_layers;
    visible.reserve(static_cast<size_t>(kept_count) * rop_stride);
    visible_layers.reserve(kept_count);
    uint32_t visible_count = 0;
    for (uint32_t i = 0; i < kept_count; ++i) {
        const uint8_t* crec = colors.data() + static_cast<size_t>(i) * fout_stride;
        if (fi.has_discard) {
            uint32_t discarded = 0;
            std::memcpy(&discarded, crec + fi.discard_offset, 4);
            if (discarded != 0) continue;
        }
        uint32_t shader_sample_mask = 0xFFFFFFFFu;
        if (fi.has_sample_mask) {
            std::memcpy(&shader_sample_mask, crec + fi.sample_mask_offset, 4);
        }
        const uint8_t* rec =
            kept.data() + static_cast<size_t>(i) * rop_stride;
        uint32_t masked_coverage = 0;
        if (fi.has_sample_mask) {
            if (msaa) {
                std::memcpy(&masked_coverage, rec + 64, 4);
                masked_coverage &= shader_sample_mask;
                if (masked_coverage == 0) continue;
            } else if ((shader_sample_mask & 1u) == 0) {
                continue;
            }
        }
        // gl_FragDepth replaces the interpolated clip depth for the late-Z ROP
        // depth test/write, matching the host reference. EarlyFragmentTests
        // performs the early test/write with the interpolated depth and
        // ignores the shader FragDepth output.
        bool use_frag_depth = fi.has_frag_depth && !fi.early_fragment_tests &&
                              depth_aspect && depth_image != nullptr;
        float shader_depth = 0.0f;
        if (use_frag_depth) {
            std::memcpy(&shader_depth, crec + fi.frag_depth_offset, 4);
            if (!clamp_frag_depth_value(device, p->graphics, vp,
                                        &shader_depth))
                continue;
        }
        visible.resize(static_cast<size_t>(visible_count + 1) * rop_stride);
        uint8_t* dst_rec = visible.data() +
                           static_cast<size_t>(visible_count) * rop_stride;
        std::memcpy(dst_rec, rec, rop_stride);
        if (fi.has_sample_mask && msaa) {
            std::memcpy(dst_rec + 64, &masked_coverage, 4);
        }
        if (fi.has_stencil_ref && stencil_used && !fi.early_fragment_tests) {
            // Internal ROP fragment-record word 4 (documented ignored by the
            // ROP outside atomic mode) carries the exported stencil reference
            // low 8 bits when the ROP job opts in via the clear-colour magic
            // pair set below.
            uint32_t exported_ref = 0;
            if (fi.stencil_ref_offset + 4u > fout_stride) {
                *error = "vkCmdDraw: FragStencilRefEXT output staging does "
                         "not fit the fragment output record";
                return VK_ERROR_DEVICE_LOST;
            }
            std::memcpy(&exported_ref, crec + fi.stencil_ref_offset, 4);
            exported_ref &= 0xFFu;
            std::memcpy(dst_rec + 16, &exported_ref, 4);
        }
        if (use_frag_depth) {
            uint32_t depth_raw =
                depth_format == 2 ? depth32_from_float(shader_depth)
                : depth_format == 3 ? depth16_from_float(shader_depth)
                                    : depth24_from_float(shader_depth);
            if (!depth_clamp_zero_one_enabled(device) && rtl_bias_active &&
                rtl_bias_raw_max > 0) {
                depth_raw = apply_depth_bias_raw(
                    depth_raw, rtl_bias_units_for_record(rec),
                    rtl_bias_raw_max);
            }
            std::memcpy(dst_rec + 8, &depth_raw, 4);
            if (msaa) {
                for (uint32_t s = 0; s < samples; ++s)
                    std::memcpy(dst_rec + 64 + 4 * (1u + s), &depth_raw, 4);
            }
        }
        // G6.9 MRT source words: target 0 -> word 6 (byte 24), targets 1..3
        // -> words 9..11 (bytes 36/40/44). RGBA16 stays target-0 only and
        // keeps words 7/8 (bytes 28/32).
        for (uint32_t t = 0; t < color_count; ++t) {
            const uint32_t loc = color_slot(t);
            const uint32_t cf_bpp =
                format_bytes_per_pixel(color_fmt(t));
            uint8_t* slotp = dst_rec + 64 + 16ull * t;
            if (cf_bpp == 16) {
                // 128-bit raw words (RGBA32F/UINT/SINT) occupy fragment
                // record words 12..15 (bytes 48..63) verbatim; two-line jobs
                // carry the per-target source in line 1 slot t.
                if (ext_src_mode) std::memcpy(slotp, crec + 16ull * loc, 16);
                if (!ext_src_mode || t == 0)
                    std::memcpy(dst_rec + 48, crec + 16ull * loc, 16);
                continue;
            }
            float color[4] = {0, 0, 0, 0};
            std::memcpy(color, crec + 16ull * loc, 16);
            uint32_t word0 = 0, word1 = 0;
            pack_color_source(color_fmt(t), color, &word0,
                              &word1);
            if (color_bgra_swap(t))
                word0 = aurora_icd_alias::swap_rb_word(word0);
            if (ext_src_mode) {
                if (is_float_code(color_formats[t]) &&
                    float_blend_active[t]) {
                    // Float blending consumes the raw shader float words, not
                    // the format-rounded storage encoding.
                    std::memcpy(slotp, crec + 16ull * loc, 16);
                } else if (cf_bpp == 8) {
                    std::memcpy(slotp, &word0, 4);
                    std::memcpy(slotp + 4, &word1, 4);
                } else if (cf_bpp > 4) {
                    std::memcpy(slotp, &word0, 4);
                    std::memcpy(slotp + 4, &word1, 4);
                }
            }
            if (cf_bpp == 8 && color_formats[t] != 3) {
                // New 8-byte generic formats: words 12/13 carry the raw
                // 64-bit target-0 source unless the two-line record supplies
                // every wide target source in line 1.
                if (!ext_src_mode || t == 0) {
                    std::memcpy(dst_rec + 48, &word0, 4);
                    std::memcpy(dst_rec + 52, &word1, 4);
                }
            } else if (t == 0 && color_formats[0] == 3) {
                std::memcpy(dst_rec + 28, &word0, 4);
                std::memcpy(dst_rec + 32, &word1, 4);
            } else if (!(ext_src_mode && cf_bpp == 8 && t > 0)) {
                static const uint32_t kMrtWordByte[4] = {24, 36, 40, 44};
                std::memcpy(dst_rec + kMrtWordByte[t], &word0, 4);
            }
        }
        if (fi.has_dual_source && color_count > 0) {
            float s1[4] = {0, 0, 0, 0};
            std::memcpy(s1, crec + fi.dual_source_offset, 16);
            uint32_t sw0 = 0, sw1 = 0;
            pack_color_source(color_fmt(0), s1, &sw0, &sw1);
            if (color_bgra_swap(0))
                sw0 = aurora_icd_alias::swap_rb_word(sw0);
            std::memcpy(dst_rec + 48, &sw0, 4);
            std::memcpy(dst_rec + 52, &sw1, 4);
        }
        visible_layers.push_back(kept_layers[i]);
        ++visible_count;
    }
    if (!shader_layer) {
        if (visible_count == 0) {
            if (!device->memory.write(count_buf.base, &visible_count, 4,
                                      &err)) {
                *error = "RTL fragment colour staging: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
        } else if (!device->memory.write(frag_buf.base, visible.data(),
                                         visible.size(), &err) ||
                   !device->memory.write(count_buf.base, &visible_count, 4,
                                         &err)) {
            *error = "RTL fragment colour staging: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
    }

    // ---- ROP on the RTL: formats, blend, stencil, depth and write mask ----
    auto color_addr_for_layer = [&](uint32_t t, uint32_t layer) -> uint64_t {
        VkImage_T* img = target.colors[t];
        VkImageView_T* cv = t < target.color_views.size()
                                ? target.color_views[t]
                                : nullptr;
        const uint64_t off =
            cv ? image_view_layer_offset(cv, layer)
               : image_subresource_offset(img, layer, 0);
        return img->device_address + off;
    };
    auto depth_layer_off_for = [&](uint32_t layer) -> uint64_t {
        if (!depth_image) return 0;
        return target.depth_view
                   ? image_view_layer_offset(target.depth_view, layer)
                   : image_subresource_offset(target.depth, layer, 0);
    };
    const bool late_tests = !early_tests;
    uint64_t rop_passed_total = 0;
    uint64_t rop_cycles_total = 0;
    auto run_layer_rop = [&](uint32_t layer) -> VkResult {
    const uint64_t layer_depth_off = depth_layer_off_for(layer);
    aurora::RopJob rj2;
    rj2.fragment_base = frag_buf.base;
    rj2.count_addr = count_buf.base;
    rj2.color_base =
        color_count > 0 ? color_addr_for_layer(0, layer) : 0;
    rj2.width = rop_width;
    rj2.height = rop_height;
    rj2.depth_enable =
        late_tests && depth_test_used && depth_image != nullptr;
    rj2.depth_write = late_tests && depth_test_used &&
                      depth_image != nullptr && rtl_depth_write;
    rj2.depth_func = depth_func;
    rj2.write_mask =
        color_bgra_swap(0)
            ? aurora_icd_alias::swap_rb_mask(
                  p->graphics.color_write_mask)
            : p->graphics.color_write_mask;
    rj2.color_format = color_format;
    rj2.color_count = color_count;
    const uint64_t mrt_bases[4] = {
        color_count > 0 ? color_addr_for_layer(0, layer) : 0,
        color_count > 1 ? color_addr_for_layer(1, layer) : 0,
        color_count > 2 ? color_addr_for_layer(2, layer) : 0,
        color_count > 3 ? color_addr_for_layer(3, layer) : 0};
    rj2.color_base1 = mrt_bases[1];
    rj2.color_base2 = mrt_bases[2];
    rj2.color_base3 = mrt_bases[3];
    rj2.color_format1 = color_count > 1 ? color_formats[1] : 0;
    rj2.color_format2 = color_count > 2 ? color_formats[2] : 0;
    rj2.color_format3 = color_count > 3 ? color_formats[3] : 0;
    auto gfx_mask = [&](uint32_t t) -> uint32_t {
        const uint32_t slot = color_slot(t);
        const uint32_t m =
            slot < p->graphics.color_write_masks.size()
                ? p->graphics.color_write_masks[slot]
                : 0xFu;
        return (t < color_count && color_bgra_swap(t))
                   ? aurora_icd_alias::swap_rb_mask(m)
                   : m;
    };
    auto gfx_blend = [&](uint32_t t) -> uint32_t {
        const uint32_t slot = color_slot(t);
        if (slot >= p->graphics.blend_enables.size()) return 0;
        if (slot < p->graphics.blend_generic.size() &&
            p->graphics.blend_generic[slot])
            return 0;
        return p->graphics.blend_enables[slot] &&
                       slot < p->graphics.blend_modes.size()
                   ? p->graphics.blend_modes[slot]
                   : 0;
    };
    rj2.write_mask1 = gfx_mask(1);
    rj2.write_mask2 = gfx_mask(2);
    rj2.write_mask3 = gfx_mask(3);
    rj2.blend_mode = gfx_blend(0);
    rj2.blend_mode1 = gfx_blend(1);
    rj2.blend_mode2 = gfx_blend(2);
    rj2.blend_mode3 = gfx_blend(3);
    // Default-profile extended blend/logic/dual-source per-target words.
    // Legacy-representable blend states keep the 4-bit mode above and leave
    // these zero; generic factors/ops, constant factors, dual-source and
    // logicOp use the marked 32-bit word with the shared RGBA16 constant.
    rj2.blend_ext0 = blend_ext_words[0];
    rj2.blend_ext1 = blend_ext_words[1];
    rj2.blend_ext2 = blend_ext_words[2];
    rj2.blend_ext3 = blend_ext_words[3];
    {
        const uint32_t c0 = rtl_blend_unorm16(p->graphics.blend_constants[0]);
        const uint32_t c1 = rtl_blend_unorm16(p->graphics.blend_constants[1]);
        const uint32_t c2 = rtl_blend_unorm16(p->graphics.blend_constants[2]);
        const uint32_t c3 = rtl_blend_unorm16(p->graphics.blend_constants[3]);
        rj2.blend_const0 = c0 | (c1 << 16);
        rj2.blend_const1 = c2 | (c3 << 16);
    }
    rj2.depth_format = depth_format;
    rj2.samples = samples;
    rj2.sample_mask = p->graphics.sample_mask &
                      (samples == 8 ? 0xFFu : (samples == 4 ? 0xFu : 0x1u));
    rj2.alpha_to_coverage = p->graphics.alpha_to_coverage;
    rj2.alpha_to_one = p->graphics.alpha_to_one;
    rj2.depth_bounds_enable = late_tests && rtl_depth_bounds;
    rj2.depth_bounds_min = depth_bounds_min_raw;
    rj2.depth_bounds_max = depth_bounds_max_raw;
    rj2.depth_bias = 0;  // bias already staged into the fragment depths
    // G6.9b: only the final (late) ROP job accumulates the active occlusion
    // query result counter; the early-Z pass never receives it.  With
    // EarlyFragmentTests sample counting already ran in the pre-shading ROP.
    QuerySlotState* late_occ_slot =
        active_query_slot(qstate, VK_QUERY_TYPE_OCCLUSION);
    rj2.query_addr =
        (late_tests && late_occ_slot) ? late_occ_slot->result_addr : 0;
    if (depth_image != nullptr) {
        if (depth_format == 1 || depth_format == 3 || depth_format == 4) {
            // Packed D24S8, D16 and X8_D24 are the ROP's native layouts:
            // operate in place on the attachment image.
            rj2.depth_base = depth_image->device_address + layer_depth_off;
        } else if (depth_format == 2) {
            rj2.depth_base = depth_scratch.base;
            rj2.stencil_base = stencil_scratch.base;
        } else if (depth_format == 5) {
            rj2.depth_base = 0;
            rj2.stencil_base =
                depth_image->device_address + layer_depth_off;
        } else {
            rj2.depth_base = depth_scratch.base;
        }
    }
    if (stencil_used && late_tests) {
        const VkStencilOpState& st = p->graphics.stencil;
        rj2.stencil_enable = true;
        rj2.stencil_func = static_cast<uint32_t>(st.compareOp);
        rj2.stencil_ref = st.reference;
        rj2.stencil_read_mask = st.compareMask;
        rj2.stencil_write_mask = st.writeMask;
        rj2.stencil_sfail = static_cast<uint32_t>(st.failOp);
        rj2.stencil_zfail = static_cast<uint32_t>(st.depthFailOp);
        rj2.stencil_zpass = static_cast<uint32_t>(st.passOp);
        if (fi.has_stencil_ref) {
            // Non-clear jobs do not use the clear-colour registers; carry a
            // 128-bit magic pair so the RTL ROP reads per-fragment stencil
            // reference word 4 from each record (no new port/MMIO field).
            rj2.clear_color0 = 0x5354454Eu;       // "NE TS"
            rj2.clear_color0_hi = 0x43494C52u;    // "RC IL"
            rj2.clear_color1 = 0x52454630u;       // "0FE R"
            rj2.clear_color1_hi = 0x4D414749u;    // "IG AM"
        }
    }
    // The render-pass resolve attachment(s) are produced by the RTL ROP from
    // each target's per-sample colour storage (the host duplicates the same
    // exact average for vkCmdResolveImage only). With per-attachment resolves
    // every active target writes its own resolve base in the same batched job.
    const std::vector<VkImageView_T*>* resolve_views = nullptr;
    bool partial_resolve = false;
    if (msaa) {
        if (cmd.dynamic_rendering && !cmd.color_resolve_views.empty()) {
            resolve_views = &cmd.color_resolve_views;
            for (const VkImageView_T* rv : *resolve_views)
                if (!rv) partial_resolve = true;
        }
        if (!image || !rect_is_full_image(image, cmd.render_area))
            partial_resolve = true;
    }
    if (!partial_resolve && resolve_views && color_count > 0 &&
        resolve_views->size() == color_count) {
        const std::vector<VkImageView_T*>& rvs = *resolve_views;
        auto resolve_layer_addr = [&](VkImageView_T* rv) -> uint64_t {
            if (!rv || !rv->image) return 0;
            return rv->image->device_address +
                   image_view_layer_offset(rv, layer);
        };
        const uint64_t resolve_bases[4] = {
            resolve_layer_addr(rvs[0]),
            color_count > 1 ? resolve_layer_addr(rvs[1]) : 0,
            color_count > 2 ? resolve_layer_addr(rvs[2]) : 0,
            color_count > 3 ? resolve_layer_addr(rvs[3]) : 0};
        rj2.resolve_base = resolve_bases[0];
        rj2.resolve_base1 = resolve_bases[1];
        rj2.resolve_base2 = resolve_bases[2];
        rj2.resolve_base3 = resolve_bases[3];
        rj2.resolve_enable = true;
    }
    rj2.protected_operation = g_protected_operation;
    const aurora::DispatchResult rop_result =
        device->backend->rop(rj2, device->memory);
    if (!rop_result.ok) {
        *error = "RTL ROP: " + rop_result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }
    rop_passed_total += rop_result.passed;
    rop_cycles_total += rop_result.cycles;
    return VK_SUCCESS;
    };
    if (!shader_layer) {
        VkResult rr = run_layer_rop(rtl_view_index);
        if (rr != VK_SUCCESS) return rr;
    } else if (visible_count == 0) {
        if (!device->memory.write(count_buf.base, &visible_count, 4, &err)) {
            *error = "RTL fragment colour staging: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        VkResult rr = run_layer_rop(rtl_view_index);
        if (rr != VK_SUCCESS) return rr;
    } else {
        // Per-primitive Layer output can address several framebuffer layers
        // in one draw.  The RTL ROP job has one layer base per dispatch, so
        // route fragments to deterministic per-layer ROP jobs (ascending layer
        // order; fragments within each layer keep raster/shade order).  Every
        // pixel write, blend and depth/stencil test still executes in the RTL
        // ROP, matching the multiview per-view broadcast in execute_draw().
        for (uint32_t layer = 0; layer < rtl_layer_count; ++layer) {
            std::vector<uint32_t> picks;
            for (uint32_t i = 0; i < visible_count; ++i)
                if (visible_layers[i] == layer) picks.push_back(i);
            if (picks.empty()) continue;
            std::vector<uint8_t> layer_records(
                picks.size() * static_cast<size_t>(rop_stride));
            for (size_t k = 0; k < picks.size(); ++k)
                std::memcpy(
                    layer_records.data() + k * rop_stride,
                    visible.data() +
                        static_cast<size_t>(picks[k]) * rop_stride,
                    rop_stride);
            const uint32_t layer_count = static_cast<uint32_t>(picks.size());
            if (!device->memory.write(frag_buf.base, layer_records.data(),
                                      layer_records.size(), &err) ||
                !device->memory.write(count_buf.base, &layer_count, 4,
                                      &err)) {
                *error = "RTL fragment colour staging: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            VkResult rr = run_layer_rop(layer);
            if (rr != VK_SUCCESS) return rr;
        }
    }

    // ---- dequantise the RTL depth/stencil buffers back into the image ------
    if (depth_used && rtl_depth_write && depth_format == 0) {
        std::vector<uint32_t> d24(static_cast<size_t>(pixels) * samples);
        if (!device->memory.read(depth_scratch.base, d24.data(),
                                 d24.size() * 4, &err)) {
            *error = "RTL depth readback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        float* dst =
            reinterpret_cast<float*>(image_pixels(device, depth_image, &err));
        if (!dst) {
            *error = "RTL depth writeback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        dst = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dst) +
                                       rtl_depth_layer_off);
        for (size_t i = 0; i < d24.size(); ++i)
            dst[i] = depth_from_24(d24[i]);
    } else if (depth_used && depth_format == 2) {
        const size_t depth_values = static_cast<size_t>(pixels) * samples;
        std::vector<uint32_t> d32(depth_values);
        std::vector<uint8_t> st(depth_values);
        if (!device->memory.read(depth_scratch.base, d32.data(),
                                 d32.size() * 4, &err) ||
            !device->memory.read(stencil_scratch.base, st.data(), st.size(),
                                 &err)) {
            *error = "RTL D32S8 readback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        uint8_t* dst = image_pixels(device, depth_image, &err);
        if (!dst) {
            *error = "RTL D32S8 writeback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        dst += rtl_depth_layer_off;
        const bool write_depth = rtl_depth_write && depth_test_used;
        for (size_t i = 0; i < depth_values; ++i) {
            if (write_depth) {
                const float d = depth_from_32(d32[i]);
                std::memcpy(dst + i * 8, &d, 4);
            }
            dst[i * 8 + 4] = st[i];
        }
    }

    std::fprintf(stderr,
                 "aurora-gfx-rtl: draw %u vertices, %u/%u triangles, "
                 "%u fragments (%llu passed), vs=%llu raster=%llu "
                 "fs=%llu fs_invocations=%u rop=%llu cycles, "
                 "early_z=%s tested=%llu rejected=%llu shaded=%llu "
                 "ez_cycles=%llu hiz_tiles=%llu hiz_rejected=%llu "
                 "hiz_skipped=%llu hiz_cycles=%llu "
                 "hiz_l1_tiles=%llu hiz_l1_rejected=%llu "
                 "hiz_l2_tiles=%llu hiz_l2_rejected=%llu "
                 "hiz_levels=%llu\n",
                 vcount, assembled_tris, total_input_tris, kept_count,
                 static_cast<unsigned long long>(rop_passed_total),
                 static_cast<unsigned long long>(vs_result.cycles),
                 static_cast<unsigned long long>(raster_result.cycles),
                 static_cast<unsigned long long>(shade_result.cycles),
                 invocations,
                 static_cast<unsigned long long>(rop_cycles_total),
                 early_z_used ? "on" : "off",
                 static_cast<unsigned long long>(ez_tested),
                 static_cast<unsigned long long>(ez_rejected),
                 static_cast<unsigned long long>(ez_shaded),
                 static_cast<unsigned long long>(ez_cycles),
                 static_cast<unsigned long long>(ez_hz_tiles),
                 static_cast<unsigned long long>(ez_hz_tiles_rejected),
                 static_cast<unsigned long long>(ez_hz_frags_skipped),
                 static_cast<unsigned long long>(ez_hz_cycles),
                 static_cast<unsigned long long>(ez_hz_l1_tiles),
                 static_cast<unsigned long long>(ez_hz_l1_rejected),
                 static_cast<unsigned long long>(ez_hz_l2_tiles),
                 static_cast<unsigned long long>(ez_hz_l2_rejected),
                 static_cast<unsigned long long>(ez_hz_levels));
    record_graphics_pipeline_stats(qstate, p, cmd, din, kept_count);
    return VK_SUCCESS;
}

VkResult execute_copy_image_region(VkDevice_T* device, VkImage_T* image,
                                   VkBuffer_T* buffer,
                                   const VkBufferImageCopy& r,
                                   bool image_to_buffer, std::string* error) {
    if (image_sample_count(image) != 1) {
        *error = "image copy: multisampled images can only be read through a "
                 "resolve, not vkCmdCopyImageToBuffer/vkCmdCopyBufferToImage";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::string err;
    uint8_t* pixels = image_pixels(device, image, &err);
    if (!pixels) {
        *error = "image copy: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const uint32_t width = r.imageExtent.width;
    const uint32_t height = r.imageExtent.height;
    const uint32_t mip = r.imageSubresource.mipLevel;
    const uint32_t base_layer = r.imageSubresource.baseArrayLayer;
    const uint32_t layer_count = r.imageSubresource.layerCount;
    const VkFormat fmt = image->info.format;
    if (is_ycbcr_planar_format(fmt)) {
        const VkImageAspectFlags aspect = r.imageSubresource.aspectMask;
        const bool aspect_ok =
            aspect == VK_IMAGE_ASPECT_PLANE_0_BIT ||
            aspect == VK_IMAGE_ASPECT_PLANE_1_BIT ||
            (is_ycbcr_3plane_format(fmt) &&
             aspect == VK_IMAGE_ASPECT_PLANE_2_BIT);
        const uint32_t aspect_plane =
            aspect == VK_IMAGE_ASPECT_PLANE_1_BIT
                ? 1u
                : (aspect == VK_IMAGE_ASPECT_PLANE_2_BIT ? 2u : 0u);
        if (!aspect_ok) {
            *error = "image copy: YCbCr copy requires one PLANE_0/PLANE_1"
                     " (or PLANE_2 for 3-plane) aspect";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint32_t plane = aspect_plane;
        const uint32_t copy_bpp = ycbcr_plane_bytes_per_pixel(fmt, plane);
        const uint64_t plane_offset = ycbcr_plane_internal_offset(
            fmt, image->info.extent.width, image->info.extent.height, plane);
        const uint32_t element_step = copy_bpp;
        const uint64_t plane_pitch =
            ycbcr_plane_row_pitch(fmt, plane, image->info.extent.width);
        const uint64_t row_bytes =
            static_cast<uint64_t>(width) * copy_bpp;
        const uint64_t buffer_row_bytes =
            static_cast<uint64_t>(r.bufferRowLength ? r.bufferRowLength
                                                    : width) *
            copy_bpp;
        const uint64_t slice_stride =
            buffer_row_bytes *
            static_cast<uint64_t>(r.bufferImageHeight ? r.bufferImageHeight
                                                      : height);
        if (mip != 0 || r.imageExtent.depth != 1 ||
            r.imageOffset.z != 0 || layer_count == 0 ||
            base_layer >= image_array_layers(image) ||
            layer_count > image_array_layers(image) - base_layer) {
            *error = "image copy: YCbCr copies are single-mip 2D with a "
                     "valid layer range";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        std::vector<uint8_t> row(static_cast<size_t>(row_bytes));
        const uint32_t x0 = static_cast<uint32_t>(r.imageOffset.x);
        const uint32_t y0 = static_cast<uint32_t>(r.imageOffset.y);
        const uint64_t layer_stride = image_layer_size(image);
        for (uint32_t layer = 0; layer < layer_count; ++layer) {
            const uint64_t layer_base =
                static_cast<uint64_t>(base_layer + layer) * layer_stride +
                plane_offset;
            const uint64_t layer_buf = r.bufferOffset +
                                       static_cast<uint64_t>(layer) *
                                           slice_stride;
            for (uint32_t y = 0; y < height; ++y) {
                const uint64_t img_off =
                    layer_base +
                    static_cast<uint64_t>(y0 + y) * plane_pitch +
                    static_cast<uint64_t>(x0) * element_step;
                const uint64_t buf_off =
                    layer_buf + static_cast<uint64_t>(y) * buffer_row_bytes;
                if (image_to_buffer) {
                    std::memcpy(row.data(), pixels + img_off,
                                static_cast<size_t>(row_bytes));
                    if (!device->memory.write(buffer->device_address + buf_off,
                                              row.data(),
                                              static_cast<size_t>(row_bytes),
                                              &err)) {
                        *error = "image copy: " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                } else {
                    if (!device->memory.read(buffer->device_address + buf_off,
                                             row.data(),
                                             static_cast<size_t>(row_bytes),
                                             &err)) {
                        *error = "image copy: " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                    std::memcpy(pixels + img_off, row.data(),
                                static_cast<size_t>(row_bytes));
                }
            }
        }
        return VK_SUCCESS;
    }
    if (is_depth_image_format(fmt)) {
        uint32_t copy_bpp = 0;
        const VkImageAspectFlags aspect = r.imageSubresource.aspectMask;
        if (!depth_copy_aspect_layout(fmt, aspect, &copy_bpp)) {
            *error = "image copy: depth/stencil copy requires one present "
                     "aspect";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint64_t mip_pitch = image_mip_pitch(image, mip);
        const uint64_t image_slice_bytes = image_mip_slice_size(image, mip);
        const uint32_t image_bpp = format_bytes_per_pixel(fmt);
        const uint64_t row_bytes =
            static_cast<uint64_t>(width) * copy_bpp;
        const uint64_t buffer_row_bytes =
            static_cast<uint64_t>(r.bufferRowLength ? r.bufferRowLength
                                                    : width) *
            copy_bpp;
        const uint64_t slice_stride =
            buffer_row_bytes *
            static_cast<uint64_t>(r.bufferImageHeight ? r.bufferImageHeight
                                                      : height);
        const uint32_t depth_count = r.imageExtent.depth;
        const uint32_t z_offset = r.imageOffset.z;
        const uint32_t x0 = static_cast<uint32_t>(r.imageOffset.x);
        const uint32_t y0 = static_cast<uint32_t>(r.imageOffset.y);
        std::vector<uint8_t> row(static_cast<size_t>(row_bytes));
        const aurora::depthfmt::DepthFormatInfo* depth_fmt_info =
            aurora::depthfmt::info(fmt);
        auto extract_pixel = [&](const uint8_t* src, uint8_t* dst) {
            aurora::depthfmt::extract_aspect_texel(*depth_fmt_info, aspect,
                                                   src, dst);
        };
        auto insert_pixel = [&](const uint8_t* src, uint8_t* dst) {
            aurora::depthfmt::insert_aspect_texel(*depth_fmt_info, aspect,
                                                  src, dst);
        };
        for (uint32_t layer = 0; layer < layer_count; ++layer) {
            const uint64_t mip_base =
                image_subresource_offset(image, base_layer + layer, mip);
            for (uint32_t z = 0; z < depth_count; ++z) {
                const uint64_t slice_base =
                    mip_base +
                    static_cast<uint64_t>(z_offset + z) * image_slice_bytes;
                const uint64_t slice_buf =
                    r.bufferOffset +
                    static_cast<uint64_t>(layer * depth_count + z) *
                        slice_stride;
                for (uint32_t y = 0; y < height; ++y) {
                    uint8_t* img_row = pixels + slice_base +
                                       static_cast<uint64_t>(y0 + y) *
                                           mip_pitch +
                                       static_cast<uint64_t>(x0) * image_bpp;
                    const uint64_t buf_off =
                        slice_buf + static_cast<uint64_t>(y) * buffer_row_bytes;
                    if (image_to_buffer) {
                        if (image_bpp == copy_bpp &&
                            fmt != VK_FORMAT_D24_UNORM_S8_UINT &&
                            fmt != VK_FORMAT_D32_SFLOAT_S8_UINT) {
                            std::memcpy(row.data(), img_row,
                                        static_cast<size_t>(row_bytes));
                        } else {
                            for (uint32_t x = 0; x < width; ++x)
                                extract_pixel(img_row + x * image_bpp,
                                              row.data() + x * copy_bpp);
                        }
                        if (!device->memory.write(
                                buffer->device_address + buf_off, row.data(),
                                static_cast<size_t>(row_bytes), &err)) {
                            *error = "image copy: " + err;
                            return VK_ERROR_DEVICE_LOST;
                        }
                    } else {
                        if (!device->memory.read(
                                buffer->device_address + buf_off, row.data(),
                                static_cast<size_t>(row_bytes), &err)) {
                            *error = "image copy: " + err;
                            return VK_ERROR_DEVICE_LOST;
                        }
                        if (image_bpp == copy_bpp &&
                            fmt != VK_FORMAT_D24_UNORM_S8_UINT &&
                            fmt != VK_FORMAT_D32_SFLOAT_S8_UINT) {
                            std::memcpy(img_row, row.data(),
                                        static_cast<size_t>(row_bytes));
                        } else {
                            for (uint32_t x = 0; x < width; ++x)
                                insert_pixel(row.data() + x * copy_bpp,
                                             img_row + x * image_bpp);
                        }
                    }
                }
            }
        }
        return VK_SUCCESS;
    }
    const uint64_t mip_pitch = image_mip_pitch(image, mip);
    const bool compressed = is_compressed_image_format(image->info.format);
    const uint32_t bpp = format_bytes_per_pixel(image->info.format);
    const uint32_t block_bytes =
        compressed ? compressed_block_bytes(image->info.format) : 0;
    uint32_t block_w = 4, block_h = 4;
    if (compressed)
        compressed_block_dims(image->info.format, &block_w, &block_h);
    const uint64_t row_bytes =
        compressed ? format_row_bytes(image->info.format, width)
                   : static_cast<uint64_t>(width) * bpp;
    const uint64_t rows =
        compressed ? format_row_count(image->info.format, height) : height;
    // BC1..BC5 and ASTC share the bounded compressed-copy contract: the
    // optional bufferRowLength/bufferImageHeight are in image texels, must be
    // block-aligned, and stride the buffer in whole blocks (8/16 bytes for
    // BC1/BC4 or BC2/BC3/BC5, 16 bytes for ASTC).
    const uint64_t buffer_row_bytes =
        compressed
            ? (r.bufferRowLength != 0
                   ? static_cast<uint64_t>(r.bufferRowLength / block_w) *
                         block_bytes
                   : row_bytes)
            : static_cast<uint64_t>(r.bufferRowLength ? r.bufferRowLength
                                                      : width) *
                  bpp;
    const uint64_t slice_stride =
        compressed
            ? buffer_row_bytes *
                  (r.bufferImageHeight != 0
                       ? static_cast<uint64_t>(r.bufferImageHeight / block_h)
                       : rows)
            : buffer_row_bytes *
                  static_cast<uint64_t>(r.bufferImageHeight
                                            ? r.bufferImageHeight
                                            : height);
    const uint64_t image_slice_bytes = image_mip_slice_size(image, mip);
    const uint32_t depth_count = r.imageExtent.depth;
    const uint32_t z_offset = r.imageOffset.z;
    const bool bgra8 = is_bgra8_image_format(image->info.format);
    std::vector<uint8_t> bgra_row;
    if (bgra8) bgra_row.resize(static_cast<size_t>(row_bytes));
    auto swap_rb_row = [](uint8_t* row, size_t bytes) {
        for (size_t i = 0; i + 3 < bytes; i += 4)
            std::swap(row[i], row[i + 2]);
    };
    for (uint32_t layer = 0; layer < layer_count; ++layer) {
        const uint64_t mip_base =
            image_subresource_offset(image, base_layer + layer, mip);
        for (uint32_t z = 0; z < depth_count; ++z) {
            const uint64_t slice_base =
                mip_base + static_cast<uint64_t>(z_offset + z) *
                               image_slice_bytes;
            const uint64_t slice_buf =
                r.bufferOffset +
                static_cast<uint64_t>(layer * depth_count + z) * slice_stride;
            for (uint64_t y = 0; y < rows; ++y) {
                const uint64_t img_off =
                    slice_base +
                    (compressed
                         ? (static_cast<uint64_t>(r.imageOffset.y / block_h) +
                            y) *
                                   mip_pitch +
                               static_cast<uint64_t>(r.imageOffset.x /
                                                     block_w) *
                                   block_bytes
                         : static_cast<uint64_t>(r.imageOffset.y + y) *
                                   mip_pitch +
                               static_cast<uint64_t>(r.imageOffset.x) * bpp);
                const uint64_t buf_off = slice_buf + y * buffer_row_bytes;
                if (image_to_buffer) {
                    const uint8_t* src_row = pixels + img_off;
                    if (bgra8) {
                        std::memcpy(bgra_row.data(), src_row,
                                    static_cast<size_t>(row_bytes));
                        swap_rb_row(bgra_row.data(),
                                    static_cast<size_t>(row_bytes));
                        src_row = bgra_row.data();
                    }
                    if (!device->memory.write(
                            buffer->device_address + buf_off, src_row,
                            row_bytes, &err)) {
                        *error = "image copy: " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                } else if (bgra8) {
                    if (!device->memory.read(
                            buffer->device_address + buf_off,
                            bgra_row.data(), row_bytes, &err)) {
                        *error = "image copy: " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                    swap_rb_row(bgra_row.data(),
                                static_cast<size_t>(row_bytes));
                    std::memcpy(pixels + img_off, bgra_row.data(),
                                static_cast<size_t>(row_bytes));
                } else {
                    if (!device->memory.read(
                            buffer->device_address + buf_off,
                            pixels + img_off, row_bytes, &err)) {
                        *error = "image copy: " + err;
                        return VK_ERROR_DEVICE_LOST;
                    }
                }
            }
        }
    }
    return VK_SUCCESS;
}

// Plane/compatible-format view for a multi-planar image-to-image copy side.
// A multi-planar side must select PLANE_0/PLANE_1; a single-plane side must
// be the compatible R8_UNORM (plane 0, 1 byte) or R8G8_UNORM (plane 1, 2
// bytes) transfer endpoint.

}  // namespace aurora_icd
