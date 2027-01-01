// Indirect command arguments and host graphics execution (staging, shaders, rasterizer, ROP).
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

namespace aurora_icd {

// ---------------------------------------------------------------------------
// Indirect command arguments
// ---------------------------------------------------------------------------
//
// The Aurora device heap is host-visible UMA: the bytes the CP/RTL model sees
// and the bytes `Memory::read` returns are the same allocation image.  The ICD
// reads the argument block from that image at submit time (not record time),
// so the application may update it between recording and submission, and then
// feeds the parsed counts into the same execute_draw()/execute_dispatch()
// routine as the direct command.  On the RTL backend the actual raster/shade/
// ROP and AISA execution therefore still happens in the model; only the
// argument fetch is host glue, because the RTL CP has no indirect-argument
// fetch command.
VkResult read_indirect_block(VkDevice_T* device, VkBuffer_T* buffer,
                             uint64_t offset, void* dst, size_t bytes,
                             const char* what, std::string* error) {
    if (!buffer || !is_obj(&buffer->h, ObjType::Buffer)) {
        *error = std::string(what) + ": the indirect buffer is not a VkBuffer";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!buffer->bound) {
        *error = std::string(what) +
                 ": the indirect buffer is not bound to device memory";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!(buffer->usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)) {
        *error = std::string(what) +
                 ": the buffer was not created with "
                 "VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (offset % 4 != 0) {
        *error = std::string(what) + ": offset " + std::to_string(offset) +
                 " is not 4-byte aligned";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (offset > buffer->size || bytes > buffer->size - offset) {
        *error = std::string(what) + ": argument range [" +
                 std::to_string(offset) + ", +" + std::to_string(bytes) +
                 ") is outside the " + std::to_string(buffer->size) +
                 "-byte buffer";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::string err;
    if (!device->memory.read(buffer->device_address + offset, dst, bytes,
                             &err)) {
        *error = std::string(what) + ": " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    return VK_SUCCESS;
}

// Expands one recorded indirect draw into the direct-draw commands the backend
// already executes.  drawCount/maxDrawCount is bounded at record time; the
// count buffer (VK_KHR_draw_indirect_count) is read here and clamped to that
// bound.
VkResult expand_indirect_draws(VkDevice_T* device, const Cmd& cmd,
                               std::vector<Cmd>* draws, std::string* error) {
    draws->clear();
    uint32_t count = cmd.indirect_draw_count;
    if (cmd.indirect_count) {
        uint32_t device_count = 0;
        VkResult r = read_indirect_block(device, cmd.indirect_count_buffer,
                                         cmd.indirect_count_offset,
                                         &device_count, sizeof device_count,
                                         "vkCmdDraw*IndirectCount", error);
        if (r != VK_SUCCESS) return r;
        count = std::min(count, device_count);
    }
    const size_t struct_bytes =
        cmd.indexed ? sizeof(VkDrawIndexedIndirectCommand)
                    : sizeof(VkDrawIndirectCommand);
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t offset =
            cmd.indirect_offset + static_cast<uint64_t>(i) * cmd.indirect_stride;
        Cmd d = cmd;
        d.indirect = false;
        d.indirect_count = false;
        d.indirect_buffer = nullptr;
        d.indirect_count_buffer = nullptr;
        if (!cmd.indexed) {
            VkDrawIndirectCommand a{};
            VkResult r = read_indirect_block(
                device, cmd.indirect_buffer, offset, &a, struct_bytes,
                "vkCmdDrawIndirect", error);
            if (r != VK_SUCCESS) return r;
            if (a.firstInstance != 0 && !device->draw_indirect_first_instance) {
                *error = "vkCmdDrawIndirect: firstInstance=" +
                         std::to_string(a.firstInstance) +
                         " requires the drawIndirectFirstInstance feature";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (a.instanceCount == 0) continue;
            if (a.instanceCount > kMaxInstanceCount) {
                *error = "vkCmdDrawIndirect: instanceCount=" +
                         std::to_string(a.instanceCount) + " exceeds the "
                         "backend limit of " +
                         std::to_string(kMaxInstanceCount) +
                         " instances per draw";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (a.firstInstance >
                0xFFFFFFFFu - (a.instanceCount - 1u)) {
                *error = "vkCmdDrawIndirect: firstInstance=" +
                         std::to_string(a.firstInstance) +
                         " + instanceCount=" +
                         std::to_string(a.instanceCount) +
                         " overflows the 32-bit instance index range";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (a.vertexCount == 0) continue;
            d.indexed = false;
            d.vertex_count = a.vertexCount;
            d.first_vertex = a.firstVertex;
            d.instance_count = a.instanceCount;
            d.first_instance = a.firstInstance;
        } else {
            VkDrawIndexedIndirectCommand a{};
            VkResult r = read_indirect_block(
                device, cmd.indirect_buffer, offset, &a, struct_bytes,
                "vkCmdDrawIndexedIndirect", error);
            if (r != VK_SUCCESS) return r;
            if (a.firstInstance != 0 && !device->draw_indirect_first_instance) {
                *error = "vkCmdDrawIndexedIndirect: firstInstance=" +
                         std::to_string(a.firstInstance) +
                         " requires the drawIndirectFirstInstance feature";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (a.instanceCount == 0) continue;
            if (a.instanceCount > kMaxInstanceCount) {
                *error = "vkCmdDrawIndexedIndirect: instanceCount=" +
                         std::to_string(a.instanceCount) + " exceeds the "
                         "backend limit of " +
                         std::to_string(kMaxInstanceCount) +
                         " instances per draw";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (a.firstInstance >
                0xFFFFFFFFu - (a.instanceCount - 1u)) {
                *error = "vkCmdDrawIndexedIndirect: firstInstance=" +
                         std::to_string(a.firstInstance) +
                         " + instanceCount=" +
                         std::to_string(a.instanceCount) +
                         " overflows the 32-bit instance index range";
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (a.indexCount == 0) continue;
            d.indexed = true;
            d.index_count = a.indexCount;
            d.first_index = a.firstIndex;
            d.vertex_offset = a.vertexOffset;
            d.instance_count = a.instanceCount;
            d.first_instance = a.firstInstance;
        }
        // gl_DrawIndex is the original command index in the indirect array,
        // even when earlier zero-instance/zero-index commands were skipped.
        d.draw_index = i;
        draws->push_back(std::move(d));
    }
    return VK_SUCCESS;
}

// Reads one VkDispatchIndirectCommand and applies the advertised workgroup
// limits.  A zero dimension is legal and means no work, like a direct
// dispatch with a zero count.
VkResult resolve_indirect_dispatch(VkDevice_T* device, const Cmd& cmd,
                                   Cmd* out, bool* has_work,
                                   std::string* error) {
    VkDispatchIndirectCommand a{};
    VkResult r = read_indirect_block(device, cmd.indirect_buffer,
                                     cmd.indirect_offset, &a, sizeof a,
                                     "vkCmdDispatchIndirect", error);
    if (r != VK_SUCCESS) return r;
    *out = cmd;
    out->indirect = false;
    out->indirect_count = false;
    out->indirect_buffer = nullptr;
    out->indirect_count_buffer = nullptr;
    *has_work = a.x != 0 && a.y != 0 && a.z != 0;
    if (!*has_work) return VK_SUCCESS;
    const VkPhysicalDeviceLimits& l = physical_device()->props.limits;
    if (a.x > l.maxComputeWorkGroupCount[0] ||
        a.y > l.maxComputeWorkGroupCount[1] ||
        a.z > l.maxComputeWorkGroupCount[2]) {
        *error = "vkCmdDispatchIndirect: groupCount (" + std::to_string(a.x) +
                 ", " + std::to_string(a.y) + ", " + std::to_string(a.z) +
                 ") exceeds maxComputeWorkGroupCount (" +
                 std::to_string(l.maxComputeWorkGroupCount[0]) + ", " +
                 std::to_string(l.maxComputeWorkGroupCount[1]) + ", " +
                 std::to_string(l.maxComputeWorkGroupCount[2]) + ")";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint64_t total_workgroups =
        static_cast<uint64_t>(a.x) * a.y * a.z;
    if (total_workgroups > aurora::kAisaMaxTotalWorkgroups) {
        *error = "vkCmdDispatchIndirect: total workgroup count " +
                 std::to_string(total_workgroups) +
                 " overflows the 32-bit workgroup index (max " +
                 std::to_string(aurora::kAisaMaxTotalWorkgroups) + ")";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    out->gx = a.x;
    out->gy = a.y;
    out->gz = a.z;
    return VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// Graphics execution: staging, shader stages, rasterizer and ROP
// ---------------------------------------------------------------------------

VkViewport effective_viewport(const Cmd& cmd) {
    return cmd.has_graphics_snapshot ? cmd.graphics.viewport : cmd.viewport;
}

VkRect2D clip_scissor_to_render_area(const Cmd& cmd, VkRect2D sc) {
    if (!cmd.has_render_area) return sc;
    const int64_t x0 = std::max<int64_t>(sc.offset.x, cmd.render_area.offset.x);
    const int64_t y0 = std::max<int64_t>(sc.offset.y, cmd.render_area.offset.y);
    const int64_t x1 = std::min<int64_t>(
        static_cast<int64_t>(sc.offset.x) + sc.extent.width,
        static_cast<int64_t>(cmd.render_area.offset.x) +
            cmd.render_area.extent.width);
    const int64_t y1 = std::min<int64_t>(
        static_cast<int64_t>(sc.offset.y) + sc.extent.height,
        static_cast<int64_t>(cmd.render_area.offset.y) +
            cmd.render_area.extent.height);
    if (x1 <= x0 || y1 <= y0) return VkRect2D{{0, 0}, {0, 0}};
    return VkRect2D{
        {static_cast<int32_t>(x0), static_cast<int32_t>(y0)},
        {static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0)}};
}

VkRect2D effective_scissor(const Cmd& cmd) {
    VkRect2D sc = cmd.has_graphics_snapshot ? cmd.graphics.scissor
                                            : cmd.scissor;
    return clip_scissor_to_render_area(cmd, sc);
}

// Effective viewport/scissor array for the draw. Dynamic and static state is
// snapshotted into cmd.graphics at record time; older non-snapshot commands
// fall back to their scalar slot 0.
std::vector<VkViewport> effective_viewports(const Cmd& cmd) {
    if (cmd.has_graphics_snapshot && !cmd.graphics.viewports.empty())
        return cmd.graphics.viewports;
    return {effective_viewport(cmd)};
}

std::vector<VkRect2D> effective_scissors(const Cmd& cmd) {
    if (cmd.has_graphics_snapshot && !cmd.graphics.scissors.empty()) {
        std::vector<VkRect2D> out;
        out.reserve(cmd.graphics.scissors.size());
        for (const VkRect2D& sc : cmd.graphics.scissors)
            out.push_back(clip_scissor_to_render_area(cmd, sc));
        return out;
    }
    return {effective_scissor(cmd)};
}

// Clip one effective scissor slot to the framebuffer/attachment dimensions
// and return a non-negative origin plus a possibly zero extent.

// First varying location in the vertex-shader output record after the
// optional gl_PointSize, gl_ViewportIndex and gl_Layer 16-byte slots.
uint32_t vertex_varying_base(const aurora::GraphicsInfo& vi) {
    return 16u + (vi.has_point_size ? 16u : 0u) +
           (vi.has_viewport_index ? 16u : 0u) +
           (vi.has_layer ? 16u : 0u);
}

const aurora::StageVarying* find_stage_varying(
    const std::vector<aurora::StageVarying>& varyings, uint32_t location) {
    for (const aurora::StageVarying& v : varyings)
        if (v.location == location) return &v;
    return nullptr;
}

// Rasterizer/ABI format code for a varying location: 0 = 32-bit float,
// 1 = binary16, 2 = signed 16-bit integer, 3 = unsigned 16-bit integer.
uint8_t stage_varying_format_code(const aurora::StageVarying* v) {
    if (!v) return 0;
    switch (v->scalar) {
        case aurora::StageScalar::Float16: return 1;
        case aurora::StageScalar::SInt16: return 2;
        case aurora::StageScalar::UInt16: return 3;
        default: return 0;
    }
}

bool graphics_uses_16bit_stage_io(const aurora::GraphicsInfo& g) {
    for (const aurora::StageVarying& v : g.vertex_inputs)
        if (v.is_16bit()) return true;
    for (const aurora::StageVarying& v : g.vertex_outputs)
        if (v.is_16bit()) return true;
    for (const aurora::StageVarying& v : g.fragment_inputs)
        if (v.is_16bit()) return true;
    for (const aurora::StageVarying& v : g.fragment_outputs)
        if (v.is_16bit()) return true;
    return false;
}

bool graphics_uses_float16_stage_io(const aurora::GraphicsInfo& g) {
    for (const aurora::StageVarying& v : g.vertex_inputs)
        if (v.is_float16()) return true;
    for (const aurora::StageVarying& v : g.vertex_outputs)
        if (v.is_float16()) return true;
    for (const aurora::StageVarying& v : g.fragment_inputs)
        if (v.is_float16()) return true;
    for (const aurora::StageVarying& v : g.fragment_outputs)
        if (v.is_float16()) return true;
    return false;
}

bool graphics_uses_int16_stage_io(const aurora::GraphicsInfo& g) {
    for (const aurora::StageVarying& v : g.vertex_inputs)
        if (v.is_int16()) return true;
    for (const aurora::StageVarying& v : g.vertex_outputs)
        if (v.is_int16()) return true;
    for (const aurora::StageVarying& v : g.fragment_inputs)
        if (v.is_int16()) return true;
    for (const aurora::StageVarying& v : g.fragment_outputs)
        if (v.is_int16()) return true;
    return false;
}

aurora_icd::Storage16EnabledFeatures storage16_enabled_features(
    const VkDevice_T* d) {
    aurora_icd::Storage16EnabledFeatures f;
    f.storage_buffer = d->storage_buffer_16bit_access;
    f.uniform_storage_buffer = d->uniform_and_storage_buffer_16bit_access;
    f.storage_push_constant = d->storage_push_constant_16;
    f.storage_input_output = d->storage_input_output_16;
    f.shader_float16 = d->shader_float16;
    f.shader_int16 = d->shader_int16;
    return f;
}

const char* stage_scalar_name(aurora::StageScalar s) {
    switch (s) {
        case aurora::StageScalar::Float32: return "float32";
        case aurora::StageScalar::SInt32: return "int32";
        case aurora::StageScalar::UInt32: return "uint32";
        case aurora::StageScalar::Float16: return "float16";
        case aurora::StageScalar::SInt16: return "int16";
        case aurora::StageScalar::UInt16: return "uint16";
    }
    return "unknown";
}

// Draw-time defensive validation of the 16-bit varying interface.  Pipeline
// creation already rejects mismatches; this catches malformed metadata and
// unsupported interpolation/derivative combinations loudly on both backends.
bool validate_16bit_varyings(const aurora::GraphicsInfo& vi,
                             const aurora::GraphicsInfo& fi,
                             std::string* error) {
    for (uint32_t loc : fi.input_locations) {
        const aurora::StageVarying* fin =
            find_stage_varying(fi.fragment_inputs, loc);
        const aurora::StageVarying* vout =
            find_stage_varying(vi.vertex_outputs, loc);
        const bool fin16 = fin && fin->is_16bit();
        const bool vout16 = vout && vout->is_16bit();
        if (!fin16 && !vout16) continue;
        if (!fin || !vout || fin->is_16bit() != vout->is_16bit() ||
            fin->scalar != vout->scalar ||
            fin->components != vout->components) {
            *error = "vkCmdDraw: 16-bit varying interface mismatch at "
                     "location " + std::to_string(loc);
            return false;
        }
        if (fin->is_int16()) {
            const bool flat =
                std::find(fi.flat_input_locations.begin(),
                          fi.flat_input_locations.end(),
                          loc) != fi.flat_input_locations.end();
            if (!flat) {
                *error = "vkCmdDraw: 16-bit integer fragment input location " +
                         std::to_string(loc) + " must be flat";
                return false;
            }
        }
        if (fin->is_16bit() &&
            std::find(fi.derivative_input_locations.begin(),
                      fi.derivative_input_locations.end(),
                      loc) != fi.derivative_input_locations.end()) {
            *error = "vkCmdDraw: derivatives of 16-bit fragment input "
                     "location " + std::to_string(loc) +
                     " are not supported";
            return false;
        }
    }
    return true;
}

EffectiveScissorRect clip_scissor_to_target(const Cmd& cmd, uint32_t width,
                                            uint32_t height,
                                            const VkRect2D& sc) {
    const int64_t x0 =
        std::max<int64_t>({sc.offset.x, cmd.has_render_area
                                             ? cmd.render_area.offset.x
                                             : 0,
                           0});
    const int64_t y0 =
        std::max<int64_t>({sc.offset.y, cmd.has_render_area
                                             ? cmd.render_area.offset.y
                                             : 0,
                           0});
    const int64_t x1 = std::min<int64_t>(
        {static_cast<int64_t>(sc.offset.x) + sc.extent.width,
         (cmd.has_render_area ? cmd.render_area.offset.x : 0) +
             (cmd.has_render_area ? cmd.render_area.extent.width
                                  : static_cast<int64_t>(width)),
         static_cast<int64_t>(width)});
    const int64_t y1 = std::min<int64_t>(
        {static_cast<int64_t>(sc.offset.y) + sc.extent.height,
         (cmd.has_render_area ? cmd.render_area.offset.y : 0) +
             (cmd.has_render_area ? cmd.render_area.extent.height
                                  : static_cast<int64_t>(height)),
         static_cast<int64_t>(height)});
    EffectiveScissorRect out;
    out.x = static_cast<int32_t>(std::max<int64_t>(x0, 0));
    out.y = static_cast<int32_t>(std::max<int64_t>(y0, 0));
    out.width =
        static_cast<uint32_t>(std::max<int64_t>(x1 - std::max<int64_t>(x0, 0), 0));
    out.height =
        static_cast<uint32_t>(std::max<int64_t>(y1 - std::max<int64_t>(y0, 0), 0));
    return out;
}


uint8_t* image_pixels(VkDevice_T* device, VkImage_T* image,
                      std::string* error) {
    return static_cast<uint8_t*>(device->memory.host_pointer(
        image->device_address, static_cast<size_t>(image->size), error));
}

uint32_t image_sample_count(const VkImage_T* image) {
    switch (image->info.samples) {
        case VK_SAMPLE_COUNT_8_BIT: return 8u;
        case VK_SAMPLE_COUNT_4_BIT: return 4u;
        default: return 1u;
    }
}

// Clamp a render-area rectangle to the image extent.  Returns false when the
// intersection is empty (a legal zero-width/height render area is a no-op).
bool clamp_render_rect_dims(uint32_t width, uint32_t height,
                            const VkRect2D& rect, uint32_t* x0,
                            uint32_t* y0, uint32_t* x1, uint32_t* y1) {
    const int64_t ix0 = std::max<int64_t>(rect.offset.x, 0);
    const int64_t iy0 = std::max<int64_t>(rect.offset.y, 0);
    const int64_t ix1 = std::min<int64_t>(
        static_cast<int64_t>(rect.offset.x) + rect.extent.width,
        static_cast<int64_t>(width));
    const int64_t iy1 = std::min<int64_t>(
        static_cast<int64_t>(rect.offset.y) + rect.extent.height,
        static_cast<int64_t>(height));
    if (ix1 <= ix0 || iy1 <= iy0) return false;
    *x0 = static_cast<uint32_t>(ix0);
    *y0 = static_cast<uint32_t>(iy0);
    *x1 = static_cast<uint32_t>(ix1);
    *y1 = static_cast<uint32_t>(iy1);
    return true;
}

bool clamp_render_rect(const VkImage_T* image, const VkRect2D& rect,
                       uint32_t* x0, uint32_t* y0, uint32_t* x1,
                       uint32_t* y1) {
    return clamp_render_rect_dims(image->info.extent.width,
                                  image->info.extent.height, rect, x0, y0,
                                  x1, y1);
}

// Effective attachment geometry and byte offset for an attachment view
// layer.  `layer` is the absolute image layer; when a view is supplied the
// view's baseArrayLayer and geometry (including 2D-array-compatible 3D slices
// and block-texel views) are applied.  Without a view the historical direct
// image geometry is used (vkCmdClearColorImage/vkCmdClearDepthStencilImage).

AttachmentGeometry attachment_geometry(const VkImage_T* image,
                                       const VkImageView_T* view,
                                       uint32_t layer, uint32_t mip) {
    AttachmentGeometry g;
    if (view) {
        const ViewGeometry vg = image_view_geometry(view);
        if (vg.ok) {
            g.width = vg.width;
            g.height = vg.height;
            g.row_pitch = vg.row_pitch;
            const uint32_t rel =
                layer >= view->base_array_layer
                    ? layer - view->base_array_layer
                    : 0u;
            g.offset = image_view_layer_offset(view, rel);
            return g;
        }
    }
    g.width = image_mip_width(image, mip);
    g.height = image_mip_height(image, mip);
    g.row_pitch = image_mip_pitch(image, mip);
    g.offset = image_subresource_offset(image, layer, mip);
    return g;
}

#include "format_clear.hpp"

bool is_clearable_color_format(VkFormat format) {
    if (!is_supported_image_format(format)) return false;
    if (is_depth_image_format(format)) return false;
    if (is_ycbcr_planar_format(format) || is_compressed_image_format(format))
        return false;
    return true;
}

bool pack_raw_clear_color(VkFormat fmt, const VkClearColorValue& color,
                          uint32_t* w0, uint32_t* w1) {
    auto half_bits = [](float f) -> uint32_t {
        return static_cast<uint32_t>(aurora::f16_from_double(
            static_cast<double>(f)));
    };
    const uint32_t* u = color.uint32;
    const int32_t* s = color.int32;
    const float* f = color.float32;
    *w0 = 0;
    *w1 = 0;
    auto u8 = [](int64_t v) { return static_cast<uint32_t>(v) & 0xFFu; };
    auto u16 = [](int64_t v) { return static_cast<uint32_t>(v) & 0xFFFFu; };
    auto s8 = [](int64_t v) { return static_cast<uint32_t>(v) & 0xFFu; };
    auto s16 = [](int64_t v) { return static_cast<uint32_t>(v) & 0xFFFFu; };
    switch (fmt) {
        case VK_FORMAT_R8_UINT: *w0 = u8(u[0]); return true;
        case VK_FORMAT_R8_SINT: *w0 = s8(s[0]); return true;
        case VK_FORMAT_R8G8_UINT:
            *w0 = u8(u[0]) | (u8(u[1]) << 8);
            return true;
        case VK_FORMAT_R8G8_SINT:
            *w0 = s8(s[0]) | (s8(s[1]) << 8);
            return true;
        case VK_FORMAT_R8G8B8A8_UINT:
            *w0 = u8(u[0]) | (u8(u[1]) << 8) | (u8(u[2]) << 16) |
                  (u8(u[3]) << 24);
            return true;
        case VK_FORMAT_R8G8B8A8_SINT:
            *w0 = s8(s[0]) | (s8(s[1]) << 8) | (s8(s[2]) << 16) |
                  (s8(s[3]) << 24);
            return true;
        case VK_FORMAT_R16_UINT: *w0 = u16(u[0]); return true;
        case VK_FORMAT_R16_SINT: *w0 = s16(s[0]); return true;
        case VK_FORMAT_R16_SFLOAT: *w0 = half_bits(f[0]); return true;
        case VK_FORMAT_R16_UNORM: *w0 = unorm16(f[0]); return true;
        case VK_FORMAT_R16G16_UINT:
            *w0 = u16(u[0]) | (u16(u[1]) << 16);
            return true;
        case VK_FORMAT_R16G16_SINT:
            *w0 = s16(s[0]) | (s16(s[1]) << 16);
            return true;
        case VK_FORMAT_R16G16_SFLOAT:
            *w0 = half_bits(f[0]) | (half_bits(f[1]) << 16);
            return true;
        case VK_FORMAT_R16G16B16A16_UINT:
            *w0 = u16(u[0]) | (u16(u[1]) << 16);
            *w1 = u16(u[2]) | (u16(u[3]) << 16);
            return true;
        case VK_FORMAT_R16G16B16A16_SINT:
            *w0 = s16(s[0]) | (s16(s[1]) << 16);
            *w1 = s16(s[2]) | (s16(s[3]) << 16);
            return true;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            *w0 = half_bits(f[0]) | (half_bits(f[1]) << 16);
            *w1 = half_bits(f[2]) | (half_bits(f[3]) << 16);
            return true;
        case VK_FORMAT_R32_UINT: *w0 = u[0]; return true;
        case VK_FORMAT_R32_SINT: *w0 = static_cast<uint32_t>(s[0]); return true;
        case VK_FORMAT_R32_SFLOAT:
            std::memcpy(w0, &f[0], sizeof(uint32_t));
            return true;
        case VK_FORMAT_R32G32_UINT:
            *w0 = u[0]; *w1 = u[1]; return true;
        case VK_FORMAT_R32G32_SINT:
            *w0 = static_cast<uint32_t>(s[0]);
            *w1 = static_cast<uint32_t>(s[1]);
            return true;
        case VK_FORMAT_R32G32_SFLOAT:
            std::memcpy(w0, &f[0], sizeof(uint32_t));
            std::memcpy(w1, &f[1], sizeof(uint32_t));
            return true;
        default:
            return false;
    }
}

VkResult execute_clear_color_rect(VkDevice_T* device, VkImage_T* image,
                                  const VkClearColorValue& color,
                                  const VkRect2D& rect, std::string* error,
                                  uint32_t layer, VkFormat format,
                                  const VkImageView_T* view, uint32_t mip) {
    const VkFormat fmt = format == VK_FORMAT_UNDEFINED ? image->info.format
                                                       : format;
    std::string err;
    uint8_t* pixels = image_pixels(device, image, &err);
    if (!pixels) {
        *error = "vkCmdClearColorImage: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const AttachmentGeometry ag = attachment_geometry(image, view, layer, mip);
    pixels += ag.offset;
    uint8_t texel[16] = {0};
    if (!aurora::fmt::is_implemented_color_format(fmt)) {
        *error = "vkCmdClearColorImage: format " +
                 std::to_string(static_cast<int>(fmt)) +
                 " is not a supported clear colour format";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    if (!clamp_render_rect_dims(ag.width, ag.height, rect, &x0, &y0, &x1,
                                &y1))
        return VK_SUCCESS;
    const uint32_t bpp = format_bytes_per_pixel(fmt);
    aurora::fmt::encode_clear_color(fmt, color, texel);
    if (bpp == 4 &&
        is_bgra8_image_format(fmt) !=
            is_bgra8_image_format(image->info.format))
        aurora_icd_alias::swap_rb_bytes(texel);
    const uint32_t samples = image_sample_count(image);
    const uint32_t depth = view ? 1u : image_mip_depth(image, mip);
    const uint64_t slice_stride =
        view ? 0ull : image_mip_slice_size(image, mip);
    for (uint32_t z = 0; z < depth; ++z) {
        uint8_t* slice = pixels + static_cast<uint64_t>(z) * slice_stride;
        for (uint32_t y = y0; y < y1; ++y) {
            uint8_t* row = slice + static_cast<uint64_t>(y) * ag.row_pitch;
            for (uint32_t x = x0; x < x1; ++x) {
                for (uint32_t s = 0; s < samples; ++s) {
                    uint8_t* dst = row +
                        static_cast<uint64_t>(x * samples + s) * bpp;
                    std::memcpy(dst, texel, bpp);
                }
            }
        }
    }
    return VK_SUCCESS;
}

VkResult execute_clear_color(VkDevice_T* device, VkImage_T* image,
                             const VkClearColorValue& color,
                             std::string* error) {
    const VkRect2D full{{0, 0},
                        {image->info.extent.width,
                         image->info.extent.height}};
    return execute_clear_color_rect(device, image, color, full, error);
}

VkResult execute_clear_depth_rect(VkDevice_T* device, VkImage_T* image,
                                  float depth, uint8_t stencil,
                                  bool clear_depth, bool clear_stencil,
                                  const VkRect2D& rect, std::string* error,
                                  uint32_t layer, VkFormat format,
                                  const VkImageView_T* view, uint32_t mip) {
    std::string err;
    uint8_t* pixels = image_pixels(device, image, &err);
    if (!pixels) {
        *error = "depth clear: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const AttachmentGeometry ag = attachment_geometry(image, view, layer, mip);
    pixels += ag.offset;
    uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    if (!clamp_render_rect_dims(ag.width, ag.height, rect, &x0, &y0, &x1,
                                &y1))
        return VK_SUCCESS;
    const uint32_t samples = image_sample_count(image);
    const VkFormat fmt = format == VK_FORMAT_UNDEFINED ? image->info.format
                                                       : format;
    // Vulkan clamps depth clears to [0, 1] before conversion.
    float value = depth;
    if (!(value >= 0.0f)) value = 0.0f;  // also maps NaN to 0
    if (value > 1.0f) value = 1.0f;
    const uint32_t z_slices = view ? 1u : image_mip_depth(image, mip);
    const uint64_t slice_stride =
        view ? 0ull : image_mip_slice_size(image, mip);
    for (uint32_t z = 0; z < z_slices; ++z) {
        uint8_t* slice = pixels + static_cast<uint64_t>(z) * slice_stride;
        for (uint32_t y = y0; y < y1; ++y) {
            uint8_t* row = slice + static_cast<uint64_t>(y) * ag.row_pitch;
            for (uint32_t x = x0; x < x1; ++x) {
                for (uint32_t s = 0; s < samples; ++s) {
                    uint8_t* dst = row +
                        static_cast<uint64_t>(x * samples + s) *
                            format_bytes_per_pixel(fmt);
                    if (fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                        uint32_t old = 0;
                        std::memcpy(&old, dst, 4);
                        const uint32_t depth_bits =
                            clear_depth ? depth24_from_float(value) & 0xFFFFFFu
                                        : (old & 0xFFFFFFu);
                        const uint32_t stencil_byte =
                            clear_stencil ? static_cast<uint32_t>(stencil)
                                          : (old >> 24);
                        const uint32_t packed =
                            depth_bits | (stencil_byte << 24);
                        std::memcpy(dst, &packed, 4);
                    } else if (fmt == VK_FORMAT_X8_D24_UNORM_PACK32) {
                        // Same low-24-bit depth packing as D24S8; the X8 byte is
                        // padding and is preserved (or left undefined).
                        uint32_t old = 0;
                        std::memcpy(&old, dst, 4);
                        const uint32_t depth_bits =
                            clear_depth ? depth24_from_float(value) & 0xFFFFFFu
                                        : (old & 0xFFFFFFu);
                        const uint32_t packed =
                            depth_bits | (old & 0xFF000000u);
                        std::memcpy(dst, &packed, 4);
                    } else if (fmt == VK_FORMAT_S8_UINT) {
                        if (clear_stencil) *dst = stencil;
                    } else if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                        if (clear_depth) std::memcpy(dst, &value, 4);
                        if (clear_stencil) dst[4] = stencil;
                    } else if (fmt == VK_FORMAT_D16_UNORM) {
                        if (clear_depth) {
                            const uint16_t d16 = static_cast<uint16_t>(
                                depth16_from_float(value));
                            std::memcpy(dst, &d16, 2);
                        }
                    } else if (clear_depth) {
                        std::memcpy(dst, &value, 4);
                    }
                }
            }
        }
    }
    return VK_SUCCESS;
}

VkResult execute_clear_depth(VkDevice_T* device, VkImage_T* image,
                             float depth, uint8_t stencil, bool clear_depth,
                             bool clear_stencil, std::string* error) {
    const VkRect2D full{{0, 0},
                        {image->info.extent.width,
                         image->info.extent.height}};
    return execute_clear_depth_rect(device, image, depth, stencil, clear_depth,
                                    clear_stencil, full, error);
}

// Resolves an Nx colour attachment into a 1x matching-format image.  Every
// resolved texel is the exact per-field average round((s0+...+sN-1)/N) in the
// format's stored representation: RGBA8/sRGB8_ALPHA8 average each stored 8-bit
// channel byte (sRGB stays encoded), RGB10A2 averages its 10:10:10:2 fields,
// and RGBA16 averages its four 16-bit fields.  Uncovered samples keep the
// clear/load value, so edges blend with the background without bleeding.
VkResult execute_resolve_color_regions(
    VkDevice_T* device, VkImage_T* src, VkImage_T* dst,
    const std::vector<ImageResolveRegion>& regions, std::string* error,
    VkFormat view_format,
    VkFormat dst_view_format) {
    if (!src || !dst || !is_obj(&src->h, ObjType::Image) ||
        !is_obj(&dst->h, ObjType::Image)) {
        *error = "resolve: invalid source/destination image";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!src->bound || !dst->bound) {
        *error = "resolve: source/destination image is not bound";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t src_samples = image_sample_count(src);
    if ((src_samples != 4 && src_samples != 8) ||
        image_sample_count(dst) != 1) {
        *error = "resolve: source must be 4x or 8x and destination 1x";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const VkFormat fmt =
        view_format == VK_FORMAT_UNDEFINED ? src->info.format : view_format;
    const VkFormat dst_fmt =
        dst_view_format != VK_FORMAT_UNDEFINED
            ? dst_view_format
            : (view_format != VK_FORMAT_UNDEFINED ? view_format
                                                  : dst->info.format);
    const bool formats_match =
        view_format == VK_FORMAT_UNDEFINED &&
                dst_view_format == VK_FORMAT_UNDEFINED
            ? src->info.format == dst->info.format
            : dst_fmt == fmt;
    uint32_t resolve_code = 100;
    const bool resolve_fmt_ok =
        rtl_color_format(fmt, &resolve_code) && resolve_code <= 4;
    if (!is_color_attachment_format(fmt) || !resolve_fmt_ok ||
        !formats_match) {
        *error = "resolve: only matching ROP colour-attachment formats "
                 "(RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16/RGBA32F) are supported; "
                 "narrow/extended 1.1 formats do not support resolve";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const bool swap_src =
        format_view_rb_alias_swap(fmt, src->info.format);
    const bool swap_dst =
        format_view_rb_alias_swap(dst_fmt, dst->info.format);
    const bool swap_out = swap_src != swap_dst;
    if ((swap_src || swap_dst) &&
        fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        *error = "resolve: BGRA8/RGBA8 mutable-view alias resolve is not "
                 "supported with the packed A2B10G10R10 layout";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const uint32_t src_width = src->info.extent.width;
    const uint32_t src_height = src->info.extent.height;
    const uint32_t dst_width = dst->info.extent.width;
    const uint32_t dst_height = dst->info.extent.height;
    for (const ImageResolveRegion& rr : regions) {
        if (rr.src_x < 0 || rr.src_y < 0 || rr.dst_x < 0 || rr.dst_y < 0 ||
            rr.width == 0 || rr.height == 0 ||
            static_cast<uint64_t>(rr.src_x) + rr.width > src_width ||
            static_cast<uint64_t>(rr.src_y) + rr.height > src_height ||
            static_cast<uint64_t>(rr.dst_x) + rr.width > dst_width ||
            static_cast<uint64_t>(rr.dst_y) + rr.height > dst_height) {
            *error = "resolve: region is empty or outside the source/"
                     "destination image";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    if (regions.empty()) return VK_SUCCESS;
    std::string err;
    uint8_t* sp = image_pixels(device, src, &err);
    if (!sp) {
        *error = "resolve source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dp = image_pixels(device, dst, &err);
    if (!dp) {
        *error = "resolve destination: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const uint32_t bpp = format_bytes_per_pixel(fmt);
    for (const ImageResolveRegion& rr : regions) {
        if (rr.src_layer >= image_array_layers(src) ||
            rr.dst_layer >= image_array_layers(dst)) {
            *error = "resolve: region layer is outside the source/destination "
                     "image array";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint8_t* sp_r =
            sp + image_subresource_offset(src, rr.src_layer, 0);
        uint8_t* dp_r = dp + image_subresource_offset(dst, rr.dst_layer, 0);
        for (uint32_t y = 0; y < rr.height; ++y) {
            const uint8_t* srow =
                sp_r + static_cast<uint64_t>(rr.src_y + y) * src->row_pitch;
            uint8_t* drow =
                dp_r + static_cast<uint64_t>(rr.dst_y + y) * dst->row_pitch;
            for (uint32_t x = 0; x < rr.width; ++x) {
                const uint32_t sx = static_cast<uint32_t>(rr.src_x) + x;
                const uint32_t dx = static_cast<uint32_t>(rr.dst_x) + x;
                if (fmt == VK_FORMAT_R16G16B16A16_UNORM) {
                    uint32_t out[4] = {0, 0, 0, 0};
                    for (int ch = 0; ch < 4; ++ch) {
                        uint32_t sum = 0;
                        for (uint32_t s = 0; s < src_samples; ++s) {
                            const uint8_t* p =
                                srow + (static_cast<uint64_t>(src_samples * sx + s)) * 8;
                            uint32_t lo = 0, hi = 0;
                            std::memcpy(&lo, p, 4);
                            std::memcpy(&hi, p + 4, 4);
                            const uint32_t v = ch < 2 ? lo : hi;
                            sum += (v >> (16 * (ch & 1))) & 0xFFFFu;
                        }
                        out[ch] =
                            ((sum + src_samples / 2) / src_samples) & 0xFFFFu;
                    }
                    uint32_t lo = out[0] | (out[1] << 16);
                    uint32_t hi = out[2] | (out[3] << 16);
                    std::memcpy(drow + 8ull * dx, &lo, 4);
                    std::memcpy(drow + 8ull * dx + 4, &hi, 4);
                    continue;
                }
                if (fmt == VK_FORMAT_R32G32B32A32_SFLOAT) {
                    float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int ch = 0; ch < 4; ++ch) {
                        double sum = 0.0;
                        for (uint32_t s = 0; s < src_samples; ++s) {
                            float v = 0.0f;
                            std::memcpy(
                                &v,
                                srow +
                                    (static_cast<uint64_t>(
                                         src_samples * sx + s)) *
                                        16 +
                                    4 * ch,
                                4);
                            sum += static_cast<double>(v);
                        }
                        out[ch] = static_cast<float>(
                            sum / static_cast<double>(src_samples));
                    }
                    std::memcpy(drow + 16ull * dx, out, 16);
                    continue;
                }
                if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
                    uint32_t out = 0;
                    for (int f = 0; f < 4; ++f) {
                        const int off = f == 3 ? 30 : f * 10;
                        const uint32_t mask = f == 3 ? 0x3u : 0x3FFu;
                        uint32_t sum = 0;
                        for (uint32_t s = 0; s < src_samples; ++s) {
                            const uint8_t* p =
                                srow +
                                (static_cast<uint64_t>(src_samples * sx + s)) *
                                    bpp;
                            uint32_t w = 0;
                            std::memcpy(&w, p, 4);
                            sum += (w >> off) & mask;
                        }
                        out |= (((sum + src_samples / 2) / src_samples) & mask)
                               << off;
                    }
                    std::memcpy(drow + 4ull * dx, &out, 4);
                    continue;
                }
                uint8_t px[4] = {0, 0, 0, 0};
                for (int c = 0; c < 4; ++c) {
                    uint32_t sum = 0;
                    for (uint32_t s = 0; s < src_samples; ++s)
                        sum += static_cast<uint32_t>(
                            srow[static_cast<uint64_t>(src_samples * sx + s) *
                                     4 +
                                 c]);
                    px[c] = static_cast<uint8_t>((sum + src_samples / 2) /
                                                 src_samples);
                }
                if (swap_out) std::swap(px[0], px[2]);
                std::memcpy(drow + 4ull * dx, px, 4);
            }
        }
    }
    return VK_SUCCESS;
}

VkResult execute_resolve_color(VkDevice_T* device, VkImage_T* src,
                               VkImage_T* dst, std::string* error) {
    std::vector<ImageResolveRegion> regions;
    if (src && dst) {
        regions.push_back(ImageResolveRegion{
            0, 0, 0, 0, src->info.extent.width, src->info.extent.height});
    }
    return execute_resolve_color_regions(device, src, dst, regions, error);
}

VkResult execute_resolve_color_rect(VkDevice_T* device, VkImage_T* src,
                                    VkImage_T* dst, const VkRect2D& rect,
                                    std::string* error,
                                    VkFormat view_format,
                                    VkFormat dst_view_format,
                                    uint32_t src_layer,
                                    uint32_t dst_layer) {
    std::vector<ImageResolveRegion> regions;
    if (rect.extent.width && rect.extent.height) {
        regions.push_back(ImageResolveRegion{
            rect.offset.x, rect.offset.y, rect.offset.x, rect.offset.y,
            rect.extent.width, rect.extent.height, src_layer, dst_layer});
    }
    return execute_resolve_color_regions(device, src, dst, regions, error,
                                         view_format, dst_view_format);
}

// Map a VkResolveModeFlagBits to the bounded ROP mode encoding: 0 NONE,
// 1 SAMPLE_ZERO, 2 AVERAGE (depth only), 3 MIN, 4 MAX.
bool resolve_mode_code(VkResolveModeFlagBits mode, bool stencil,
                       uint32_t* out) {
    switch (mode) {
        case VK_RESOLVE_MODE_NONE: *out = 0; return true;
        case VK_RESOLVE_MODE_SAMPLE_ZERO_BIT: *out = 1; return true;
        case VK_RESOLVE_MODE_AVERAGE_BIT:
            if (stencil) return false;
            *out = 2;
            return true;
        case VK_RESOLVE_MODE_MIN_BIT: *out = 3; return true;
        case VK_RESOLVE_MODE_MAX_BIT: *out = 4; return true;
        default: return false;
    }
}

// Depth/stencil resolve shared contract (host and RTL): every per-sample depth
// is quantised to 24 bits (D24/D24S8 low 24 bits; D32/D32S8 stored float via
// depth24_from_float) and the resolved 24-bit depth is re-encoded with
// depth_from_24 for D32/D32S8 outputs. Modes: SAMPLE_ZERO, AVERAGE
// round((sum+N/2)/N), MIN, MAX. Stencil is an 8-bit value (D24S8 top byte,
// D32S8 separate byte); supported modes are SAMPLE_ZERO, MIN and MAX (AVERAGE
// is rejected loudly).
void resolve_raw_depth_stencil(const VkImage_T* src, const uint8_t* sp,
                               uint32_t samples, uint32_t x, uint32_t y,
                               uint32_t depth_mode, uint32_t stencil_mode,
                               uint32_t* q_out, uint8_t* st_out) {
    uint32_t q[8] = {0};
    uint8_t st[8] = {0};
    const VkFormat fmt = src->info.format;
    for (uint32_t s = 0; s < samples; ++s) {
        const uint64_t idx = static_cast<uint64_t>(samples) * x + s;
        if (fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
            const uint8_t* p = sp + static_cast<uint64_t>(y) * src->row_pitch +
                               idx * 4;
            uint32_t w = 0;
            std::memcpy(&w, p, 4);
            q[s] = w & 0xFFFFFFu;
            st[s] = static_cast<uint8_t>(w >> 24);
        } else if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            const uint8_t* p = sp + static_cast<uint64_t>(y) * src->row_pitch +
                               idx * 8;
            float f = 0.0f;
            std::memcpy(&f, p, 4);
            q[s] = depth24_from_float(f);
            st[s] = p[4];
        } else {
            const uint8_t* p = sp + static_cast<uint64_t>(y) * src->row_pitch +
                               idx * 4;
            float f = 0.0f;
            std::memcpy(&f, p, 4);
            q[s] = depth24_from_float(f);
        }
    }
    auto fold_u32 = [&](const uint32_t* v, uint32_t mode) -> uint32_t {
        if (mode == 1) return v[0];
        if (mode == 2) {
            uint64_t sum = 0;
            for (uint32_t s = 0; s < samples; ++s) sum += v[s];
            return static_cast<uint32_t>((sum + samples / 2) / samples);
        }
        if (mode == 3) {
            uint32_t m = v[0];
            for (uint32_t s = 1; s < samples; ++s) m = std::min(m, v[s]);
            return m;
        }
        if (mode == 4) {
            uint32_t m = v[0];
            for (uint32_t s = 1; s < samples; ++s) m = std::max(m, v[s]);
            return m;
        }
        return v[0];
    };
    *q_out = fold_u32(q, depth_mode) & 0xFFFFFFu;
    uint32_t s32[8] = {0};
    for (uint32_t s = 0; s < samples; ++s) s32[s] = st[s];
    *st_out = static_cast<uint8_t>(fold_u32(s32, stencil_mode));
}

void write_resolved_depth_stencil(const VkImage_T* dst, uint8_t* dp,
                                  uint32_t x, uint32_t y, uint32_t q,
                                  uint8_t st, bool apply_depth,
                                  bool apply_stencil) {
    const VkFormat fmt = dst->info.format;
    uint8_t* row = dp + static_cast<uint64_t>(y) * dst->row_pitch;
    if (fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
        uint32_t old = 0;
        std::memcpy(&old, row + 4ull * x, 4);
        const uint32_t depth_bits =
            apply_depth ? (q & 0xFFFFFFu) : (old & 0xFFFFFFu);
        const uint32_t stencil_byte =
            apply_stencil ? static_cast<uint32_t>(st) : (old >> 24);
        const uint32_t w = depth_bits | (stencil_byte << 24);
        std::memcpy(row + 4ull * x, &w, 4);
    } else if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        uint8_t* p = row + 8ull * x;
        if (apply_depth) {
            const float f = depth_from_24(q);
            std::memcpy(p, &f, 4);
        }
        if (apply_stencil) p[4] = st;
        p[5] = 0;
        p[6] = 0;
        p[7] = 0;
    } else if (apply_depth) {
        const float f = depth_from_24(q);
        std::memcpy(row + 4ull * x, &f, 4);
    }
}

VkResult execute_resolve_depth_stencil_host(
    VkDevice_T* device, VkImage_T* src, VkImage_T* dst, uint32_t depth_mode,
    uint32_t stencil_mode, const VkRect2D& rect, std::string* error,
    uint32_t src_layer, uint32_t dst_layer) {
    std::string err;
    uint8_t* sp = image_pixels(device, src, &err);
    if (!sp) {
        *error = "depth/stencil resolve source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dp = image_pixels(device, dst, &err);
    if (!dp) {
        *error = "depth/stencil resolve destination: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    sp += image_subresource_offset(src, src_layer, 0);
    dp += image_subresource_offset(dst, dst_layer, 0);
    uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    if (!clamp_render_rect(src, rect, &x0, &y0, &x1, &y1)) return VK_SUCCESS;
    const uint32_t samples = image_sample_count(src);
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            uint32_t q = 0;
            uint8_t st = 0;
            resolve_raw_depth_stencil(src, sp, samples, x, y, depth_mode,
                                      stencil_mode, &q, &st);
            write_resolved_depth_stencil(dst, dp, x, y, q, st,
                                         depth_mode != 0,
                                         stencil_mode != 0);
        }
    }
    return VK_SUCCESS;
}

// RTL path: stage the N-sample depth/stencil attachment into the packed
// D24S8 layout consumed by the RTL ROP, run one resolve-only ROP job (zero
// fragments) with the bounded depth/stencil resolve modes, then write the 1x
// resolved outputs into the destination image. The ROP job itself performs
// the bounded per-sample min/max/average/sample-zero loop.
VkResult execute_resolve_depth_stencil_rtl(
    VkDevice_T* device, VkImage_T* src, VkImage_T* dst, uint32_t depth_mode,
    uint32_t stencil_mode, std::string* error, uint32_t src_layer,
    uint32_t dst_layer) {
    const uint32_t width = src->info.extent.width;
    const uint32_t height = src->info.extent.height;
    const uint32_t samples = image_sample_count(src);
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    const uint64_t values = pixels * samples;
    std::string err;
    uint8_t* sp = image_pixels(device, src, &err);
    if (!sp) {
        *error = "RTL depth/stencil resolve source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    sp += image_subresource_offset(src, src_layer, 0);
    // Pack every sample as low24 depth quantization + top8 stencil.
    std::vector<uint32_t> packed(static_cast<size_t>(values));
    const VkFormat fmt = src->info.format;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            for (uint32_t s = 0; s < samples; ++s) {
                const uint64_t idx =
                    (static_cast<uint64_t>(y) * width + x) * samples + s;
                const uint8_t* row = sp + static_cast<uint64_t>(y) * src->row_pitch;
                uint32_t q = 0;
                uint8_t st = 0;
                if (fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                    uint32_t w = 0;
                    std::memcpy(&w, row + (static_cast<uint64_t>(x) * samples + s) * 4, 4);
                    q = w & 0xFFFFFFu;
                    st = static_cast<uint8_t>(w >> 24);
                } else if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                    const uint8_t* p = row + (static_cast<uint64_t>(x) * samples + s) * 8;
                    float f = 0.0f;
                    std::memcpy(&f, p, 4);
                    q = depth24_from_float(f);
                    st = p[4];
                } else {
                    const uint8_t* p = row + (static_cast<uint64_t>(x) * samples + s) * 4;
                    float f = 0.0f;
                    std::memcpy(&f, p, 4);
                    q = depth24_from_float(f);
                }
                packed[static_cast<size_t>(idx)] =
                    (q & 0xFFFFFFu) | (static_cast<uint32_t>(st) << 24);
            }
        }
    }
    ScratchAllocation packed_alloc, frag_alloc, depth_out, stencil_out;
    if (!packed_alloc.alloc(&device->memory, packed.size() * 4, &err, 64) ||
        !frag_alloc.alloc(&device->memory, 192, &err, 64) ||
        !depth_out.alloc(&device->memory, pixels * 4, &err, 64) ||
        !stencil_out.alloc(&device->memory, pixels, &err, 64)) {
        *error = "RTL depth/stencil resolve staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    std::vector<uint8_t> zeros(192, 0);
    if (!device->memory.write(packed_alloc.base, packed.data(),
                              packed.size() * 4, &err) ||
        !device->memory.write(frag_alloc.base, zeros.data(), zeros.size(),
                              &err)) {
        *error = "RTL depth/stencil resolve staging write: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    aurora::RopJob job;
    job.width = width;
    job.height = height;
    job.samples = samples;
    job.sample_mask = samples == 8 ? 0xFFu : 0xFu;
    // Packed source is D24S8 (depth_format=1); no colour writes because the
    // fragment count is zero and colour resolve is not enabled.
    job.color_base = packed_alloc.base;
    job.depth_base = packed_alloc.base;
    job.depth_format = 1;
    job.color_count = 1;
    job.color_format = 0;
    job.fragment_base = frag_alloc.base;
    job.count_addr = frag_alloc.base + 128;
    job.resolve_depth_mode = depth_mode;
    job.resolve_stencil_mode = stencil_mode;
    job.resolve_depth_base = depth_out.base;
    job.resolve_stencil_base = stencil_out.base;
    job.protected_operation = g_protected_operation;
    const aurora::DispatchResult result =
        device->backend->rop(job, device->memory);
    if (!result.ok) {
        *error = "RTL depth/stencil resolve: " + result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }
    std::vector<uint32_t> q_out(static_cast<size_t>(pixels));
    std::vector<uint8_t> st_out(static_cast<size_t>(pixels));
    if (!device->memory.read(depth_out.base, q_out.data(),
                             q_out.size() * 4, &err) ||
        !device->memory.read(stencil_out.base, st_out.data(), st_out.size(),
                             &err)) {
        *error = "RTL depth/stencil resolve readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dp = image_pixels(device, dst, &err);
    if (!dp) {
        *error = "RTL depth/stencil resolve destination: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    dp += image_subresource_offset(dst, dst_layer, 0);
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < width; ++x)
            write_resolved_depth_stencil(dst, dp, x, y,
                                         q_out[y * width + x],
                                         st_out[y * width + x],
                                         depth_mode != 0,
                                         stencil_mode != 0);
    return VK_SUCCESS;
}

// RTL path for a colour resolve with no draw in the pass (for example a
// clear-only render pass with resolve attachments): run the ROP resolve phase
// as a zero-fragment job over the source attachments.
VkResult execute_rtl_resolve_color_job(
    VkDevice_T* device, const std::vector<VkImage_T*>& colors,
    const std::vector<VkImage_T*>& resolves, uint32_t samples,
    std::string* error,
    const std::vector<VkFormat>* view_formats,
    const std::vector<VkFormat>* dst_view_formats,
    const std::vector<uint32_t>& src_layers,
    const std::vector<uint32_t>& dst_layers) {
    if (colors.empty() || colors.size() != resolves.size()) {
        *error = "RTL colour resolve: missing source/destination image";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto src_layer_of = [&](size_t i) -> uint32_t {
        return i < src_layers.size() ? src_layers[i] : 0u;
    };
    auto dst_layer_of = [&](size_t i) -> uint32_t {
        return i < dst_layers.size() ? dst_layers[i] : 0u;
    };
    for (size_t i = 0; i < colors.size(); ++i) {
        if (src_layer_of(i) >= image_array_layers(colors[i]) ||
            dst_layer_of(i) >= image_array_layers(resolves[i])) {
            *error = "RTL colour resolve: layer is outside the source/"
                     "destination image array";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    const uint32_t width = colors[0]->info.extent.width;
    const uint32_t height = colors[0]->info.extent.height;
    std::string err;
    ScratchAllocation frag_alloc;
    if (!frag_alloc.alloc(&device->memory, 192, &err, 64)) {
        *error = "RTL colour resolve staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    std::vector<uint8_t> zeros(192, 0);
    if (!device->memory.write(frag_alloc.base, zeros.data(), zeros.size(),
                              &err)) {
        *error = "RTL colour resolve staging write: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    aurora::RopJob job;
    job.width = width;
    job.height = height;
    job.samples = samples;
    job.sample_mask = samples == 8 ? 0xFFu : 0xFu;
    job.color_count = static_cast<uint32_t>(colors.size());
    job.fragment_base = frag_alloc.base;
    job.count_addr = frag_alloc.base + 128;
    auto resolve_view_fmt = [&](size_t i) -> VkFormat {
        if (view_formats && i < view_formats->size())
            return (*view_formats)[i];
        return colors[i]->info.format;
    };
    auto resolve_dst_fmt = [&](size_t i) -> VkFormat {
        if (dst_view_formats && i < dst_view_formats->size())
            return (*dst_view_formats)[i];
        return resolves[i]->info.format;
    };
    std::vector<bool> swap_out(colors.size(), false);
    for (size_t i = 0; i < colors.size(); ++i) {
        const VkFormat fmt = resolve_view_fmt(i);
        const VkFormat dst_fmt = resolve_dst_fmt(i);
        uint32_t rc = 100;
        if (!(rtl_color_format(fmt, &rc) && rc <= 4)) {
            *error = "RTL colour resolve: narrow/extended 1.1 formats do "
                     "not support MSAA resolve";
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        const bool swap_src = format_view_rb_alias_swap(fmt, colors[i]->info.format);
        const bool swap_dst =
            format_view_rb_alias_swap(dst_fmt, resolves[i]->info.format);
        if ((swap_src || swap_dst) && fmt != dst_fmt) {
            *error = "RTL colour resolve: mismatched mutable-view formats";
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if ((swap_src || swap_dst) &&
            fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
            *error = "RTL colour resolve: BGRA8/RGBA8 mutable-view alias "
                     "resolve is not supported with the packed A2B10G10R10 "
                     "layout";
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        swap_out[i] = swap_src != swap_dst;
    }
    uint32_t fmt0 = 0;
    if (!rtl_color_format(resolve_view_fmt(0), &fmt0)) {
        *error = "RTL colour resolve: unsupported format";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    job.color_base = colors[0]->device_address +
                     image_subresource_offset(colors[0], src_layer_of(0), 0);
    job.color_format = fmt0;
    job.resolve_base = resolves[0]->device_address +
                       image_subresource_offset(resolves[0],
                                                dst_layer_of(0), 0);
    if (colors.size() > 1) {
        job.color_base1 = colors[1]->device_address +
                          image_subresource_offset(colors[1],
                                                   src_layer_of(1), 0);
        uint32_t f = 0;
        rtl_color_format(resolve_view_fmt(1), &f);
        job.color_format1 = f;
        job.resolve_base1 = resolves[1]->device_address +
                            image_subresource_offset(resolves[1],
                                                     dst_layer_of(1), 0);
    }
    if (colors.size() > 2) {
        job.color_base2 = colors[2]->device_address +
                          image_subresource_offset(colors[2],
                                                   src_layer_of(2), 0);
        uint32_t f = 0;
        rtl_color_format(resolve_view_fmt(2), &f);
        job.color_format2 = f;
        job.resolve_base2 = resolves[2]->device_address +
                            image_subresource_offset(resolves[2],
                                                     dst_layer_of(2), 0);
    }
    if (colors.size() > 3) {
        job.color_base3 = colors[3]->device_address +
                          image_subresource_offset(colors[3],
                                                   src_layer_of(3), 0);
        uint32_t f = 0;
        rtl_color_format(resolve_view_fmt(3), &f);
        job.color_format3 = f;
        job.resolve_base3 = resolves[3]->device_address +
                            image_subresource_offset(resolves[3],
                                                     dst_layer_of(3), 0);
    }
    job.resolve_enable = true;
    job.protected_operation = g_protected_operation;
    const aurora::DispatchResult result =
        device->backend->rop(job, device->memory);
    if (!result.ok) {
        *error = "RTL colour resolve: " + result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }
    for (size_t i = 0; i < resolves.size(); ++i) {
        if (!swap_out[i]) continue;
        uint8_t* pixels = image_pixels(device, resolves[i], &err);
        if (!pixels) {
            *error = "RTL colour resolve alias swap: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        uint8_t* layer_pixels =
            pixels + image_subresource_offset(resolves[i], dst_layer_of(i), 0);
        for (uint32_t y = 0; y < height; ++y) {
            uint8_t* row = layer_pixels +
                           static_cast<uint64_t>(y) * resolves[i]->row_pitch;
            aurora_icd_alias::swap_rb_row(row, width);
        }
    }
    return VK_SUCCESS;
}

// G6.9g.4 partial/unmatched explicit resolve on the RTL path: full-image
// regions use the direct ROP resolve job; partial regions resolve the full
// source into a bounded scratch destination with the same real RTL ROP
// resolve phase, then copy only the requested destination rectangles back so
// pixels outside the region remain untouched and match the host contract.
VkResult execute_rtl_resolve_color_regions(
    VkDevice_T* device, VkImage_T* src, VkImage_T* dst,
    const std::vector<ImageResolveRegion>& regions, std::string* error) {
    if (!src || !dst || !is_obj(&src->h, ObjType::Image) ||
        !is_obj(&dst->h, ObjType::Image) || !src->bound || !dst->bound) {
        *error = "RTL colour resolve: invalid or unbound source/destination";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t sw = src->info.extent.width;
    const uint32_t sh = src->info.extent.height;
    const uint32_t dw = dst->info.extent.width;
    const uint32_t dh = dst->info.extent.height;
    const uint32_t samples = image_sample_count(src);
    uint32_t src_code = 100;
    if ((samples != 4 && samples != 8) || image_sample_count(dst) != 1 ||
        !is_color_attachment_format(src->info.format) ||
        !(rtl_color_format(src->info.format, &src_code) && src_code <= 4) ||
        src->info.format != dst->info.format) {
        *error = "RTL colour resolve: unsupported sample/format combination";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (regions.empty()) return VK_SUCCESS;
    bool all_full_direct = (sw == dw && sh == dh);
    for (const ImageResolveRegion& rr : regions) {
        if (rr.src_x != 0 || rr.src_y != 0 || rr.dst_x != 0 ||
            rr.dst_y != 0 || rr.width != sw || rr.height != sh ||
            rr.src_layer >= image_array_layers(src) ||
            rr.dst_layer >= image_array_layers(dst))
            all_full_direct = false;
    }
    if (all_full_direct) {
        std::vector<VkImage_T*> srcs{src};
        std::vector<VkImage_T*> dsts{dst};
        for (const ImageResolveRegion& rr : regions) {
            VkResult r = execute_rtl_resolve_color_job(
                device, srcs, dsts, samples, error, nullptr, nullptr,
                {rr.src_layer}, {rr.dst_layer});
            if (r != VK_SUCCESS) return r;
        }
        return VK_SUCCESS;
    }
    for (const ImageResolveRegion& rr : regions) {
        if (rr.src_layer != 0 || rr.dst_layer != 0) {
            *error = "RTL colour resolve: partial array-layer resolves are "
                     "not supported";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    for (const ImageResolveRegion& rr : regions) {
        if (rr.src_x < 0 || rr.src_y < 0 || rr.dst_x < 0 || rr.dst_y < 0 ||
            rr.width == 0 || rr.height == 0 ||
            static_cast<uint64_t>(rr.src_x) + rr.width > sw ||
            static_cast<uint64_t>(rr.src_y) + rr.height > sh ||
            static_cast<uint64_t>(rr.dst_x) + rr.width > dw ||
            static_cast<uint64_t>(rr.dst_y) + rr.height > dh) {
            *error = "RTL colour resolve: region is empty or out of bounds";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    const uint32_t bpp = format_bytes_per_pixel(src->info.format);
    const size_t scratch_bytes =
        static_cast<size_t>(sw) * sh * bpp;
    std::string err;
    ScratchAllocation scratch;
    if (!scratch.alloc(&device->memory, scratch_bytes, &err, 64)) {
        *error = "RTL colour resolve staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    std::vector<uint8_t> zeros(scratch_bytes, 0);
    if (!device->memory.write(scratch.base, zeros.data(), zeros.size(), &err)) {
        *error = "RTL colour resolve staging clear: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    aurora::RopJob job;
    job.width = sw;
    job.height = sh;
    job.samples = samples;
    job.sample_mask = samples == 8 ? 0xFFu : 0xFu;
    job.color_count = 1;
    uint32_t fmt = 0;
    if (!rtl_color_format(src->info.format, &fmt)) {
        *error = "RTL colour resolve: unsupported format";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    job.color_base = src->device_address;
    job.color_format = fmt;
    job.resolve_base = scratch.base;
    job.resolve_enable = true;
    // The ROP resolve phase requires a fragment/count staging pair even with
    // zero fragments; present a valid zero count block.
    ScratchAllocation frag_alloc;
    if (!frag_alloc.alloc(&device->memory, 192, &err, 64)) {
        *error = "RTL colour resolve staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    std::vector<uint8_t> fzero(192, 0);
    if (!device->memory.write(frag_alloc.base, fzero.data(), fzero.size(),
                              &err)) {
        *error = "RTL colour resolve fragment staging: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    job.fragment_base = frag_alloc.base;
    job.count_addr = frag_alloc.base + 128;
    job.protected_operation = g_protected_operation;
    const aurora::DispatchResult result =
        device->backend->rop(job, device->memory);
    if (!result.ok) {
        *error = "RTL colour resolve: " + result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }
    std::vector<uint8_t> resolved(scratch_bytes);
    if (!device->memory.read(scratch.base, resolved.data(), resolved.size(),
                             &err)) {
        *error = "RTL colour resolve readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dp = image_pixels(device, dst, &err);
    if (!dp) {
        *error = "RTL colour resolve destination: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    const uint64_t scratch_pitch = static_cast<uint64_t>(sw) * bpp;
    for (const ImageResolveRegion& rr : regions) {
        for (uint32_t y = 0; y < rr.height; ++y) {
            const uint8_t* srow =
                resolved.data() +
                static_cast<uint64_t>(rr.src_y + y) * scratch_pitch +
                static_cast<uint64_t>(rr.src_x) * bpp;
            uint8_t* drow =
                dp + static_cast<uint64_t>(rr.dst_y + y) * dst->row_pitch +
                static_cast<uint64_t>(rr.dst_x) * bpp;
            std::memcpy(drow, srow, static_cast<size_t>(rr.width) * bpp);
        }
    }
    return VK_SUCCESS;
}

VkResult execute_resolve_depth_stencil(
    VkDevice_T* device, VkImage_T* src, VkImage_T* dst, uint32_t depth_mode,
    uint32_t stencil_mode, const VkRect2D& rect, std::string* error,
    uint32_t src_layer, uint32_t dst_layer) {
    if (!src || !dst || !is_obj(&src->h, ObjType::Image) ||
        !is_obj(&dst->h, ObjType::Image)) {
        *error = "depth/stencil resolve: invalid source/destination image";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!src->bound || !dst->bound) {
        *error = "depth/stencil resolve: source/destination image is not bound";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (src_layer >= image_array_layers(src) ||
        dst_layer >= image_array_layers(dst)) {
        *error = "depth/stencil resolve: layer is outside the source/"
                 "destination image array";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t samples = image_sample_count(src);
    if ((samples != 4 && samples != 8) ||
        image_sample_count(dst) != 1) {
        *error = "depth/stencil resolve: source must be 4x or 8x and "
                 "destination 1x";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!is_depth_image_format(src->info.format) ||
        src->info.format != dst->info.format) {
        *error = "depth/stencil resolve: source and destination must be "
                 "matching D32_SFLOAT/D24S8/D32S8 images";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (src->info.format == VK_FORMAT_D16_UNORM) {
        *error = "depth/stencil resolve: D16_UNORM depth resolve is not "
                 "supported (D32_SFLOAT, D24_UNORM_S8_UINT, "
                 "D32_SFLOAT_S8_UINT only)";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (src->info.extent.width != dst->info.extent.width ||
        src->info.extent.height != dst->info.extent.height) {
        *error = "depth/stencil resolve: source and destination extents differ";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (depth_mode > 4) {
        *error = "depth/stencil resolve: invalid depth resolve mode";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (stencil_mode > 4 || stencil_mode == 2) {
        *error = "depth/stencil resolve: unsupported stencil resolve mode "
                 "(SAMPLE_ZERO/MIN/MAX only; AVERAGE is not supported)";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    // Formats without a stencil aspect ignore stencilResolveMode (the
    // extension permits a supported mode to be specified for a depth-only
    // resolve attachment; it simply has no stored stencil to resolve).
    if (depth_mode == 0 && stencil_mode == 0) {
        *error = "depth/stencil resolve: at least one aspect must have a "
                 "non-NONE resolve mode";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool full_rect =
        rect.offset.x == 0 && rect.offset.y == 0 &&
        static_cast<uint32_t>(rect.extent.width) == src->info.extent.width &&
        static_cast<uint32_t>(rect.extent.height) == src->info.extent.height;
    if (device->backend->rtl_graphics() && full_rect)
        return execute_resolve_depth_stencil_rtl(device, src, dst, depth_mode,
                                                 stencil_mode, error,
                                                 src_layer, dst_layer);
    return execute_resolve_depth_stencil_host(
        device, src, dst, depth_mode, stencil_mode, rect, error, src_layer,
        dst_layer);
}

bool depth_compare(VkCompareOp op, float src, float dst) {
    // NaN never passes a depth comparison.
    if (!(src == src) || !(dst == dst)) return false;
    switch (op) {
        case VK_COMPARE_OP_NEVER:
            return false;
        case VK_COMPARE_OP_LESS:
            return src < dst;
        case VK_COMPARE_OP_EQUAL:
            return src == dst;
        case VK_COMPARE_OP_LESS_OR_EQUAL:
            return src <= dst;
        case VK_COMPARE_OP_GREATER:
            return src > dst;
        case VK_COMPARE_OP_NOT_EQUAL:
            return src != dst;
        case VK_COMPARE_OP_GREATER_OR_EQUAL:
            return src >= dst;
        case VK_COMPARE_OP_ALWAYS:
            return true;
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------
// Host reference ROP v2 (the RefBackend equivalent of ROP.scala). It mirrors
// the integer blend/stencil/depth rules byte for byte so a RefBackend image
// and a SimBackend/RTL image can be compared exactly.
// ---------------------------------------------------------------------------

bool host_stencil_pass(uint32_t func, uint32_t ref, uint32_t read_mask,
                       uint32_t value) {
    const uint32_t r = ref & read_mask;
    const uint32_t v = value & read_mask;
    switch (func) {
        case 0: return false;      // NEVER
        case 1: return r < v;      // LESS
        case 2: return r == v;     // EQUAL
        case 3: return r <= v;     // LEQUAL
        case 4: return r > v;      // GREATER
        case 5: return r != v;     // NOTEQUAL
        case 6: return r >= v;     // GEQUAL
        default: return true;      // ALWAYS
    }
}

uint8_t host_stencil_apply(uint32_t op, uint32_t ref, uint8_t value) {
    switch (op) {
        case 1: return 0;                       // ZERO
        case 2: return static_cast<uint8_t>(ref);  // REPLACE
        case 3: return value == 255 ? 255 : static_cast<uint8_t>(value + 1);
        case 4: return value == 0 ? 0 : static_cast<uint8_t>(value - 1);
        case 5: return static_cast<uint8_t>(~value);
        case 6: return static_cast<uint8_t>(value + 1);
        case 7: return static_cast<uint8_t>(value - 1);
        default: return value;                  // KEEP
    }
}

bool host_depth_pass(uint32_t func, uint32_t src, uint32_t dst) {
    switch (func) {
        case 0: return src < dst;
        case 1: return src <= dst;
        case 2: return true;
        case 3: return false;
        case 4: return src > dst;
        case 5: return src >= dst;
        case 6: return src == dst;
        case 7: return src != dst;
        default: return false;
    }
}

uint32_t host_blend_ch(uint32_t mode, uint32_t s, uint32_t d, uint32_t a,
                       uint32_t da, int maxv, int fmax, int w) {
    const uint64_t S = s, D = d, A = a, DA = da;
    const uint64_t FM = static_cast<uint64_t>(fmax);
    const uint64_t MX = static_cast<uint64_t>(maxv);
    auto div = [&](uint64_t x) {
        return static_cast<uint32_t>(((x + FM / 2) / FM) &
                                     ((1ull << w) - 1ull));
    };
    const uint64_t sum = S + D;
    const uint32_t add = sum > MX ? static_cast<uint32_t>(MX)
                                  : static_cast<uint32_t>(sum);
    switch (mode) {
        case 1: return div(S * A + D * (FM - A));
        case 2: return add;
        case 3: return s < d ? s : d;
        case 4: return s > d ? s : d;
        case 5: return d > s ? d - s : 0;
        case 6: return s > d ? s - d : 0;
        case 7: return div(S * (FM - DA) + D * DA);
        case 8: return div(S * (FM - A) + D * A);
        default: return s;
    }
}

uint32_t host_blend_word8(uint32_t src, uint32_t dst, uint32_t mode,
                          uint32_t mask, bool srgb) {
    const uint32_t sa = (src >> 24) & 0xFF, da = (dst >> 24) & 0xFF;
    uint32_t out = 0;
    for (int c = 0; c < 3; ++c) {
        const uint32_t s = (src >> (8 * c)) & 0xFF;
        const uint32_t d = (dst >> (8 * c)) & 0xFF;
        uint32_t blended;
        if (srgb) {
            const uint16_t* dec = srgb_decode16_table();
            const uint32_t s16 = s * 257;
            const uint32_t d16 = dec[d];
            const uint32_t b16 =
                host_blend_ch(mode, s16, d16, sa * 257, da * 257, 65535,
                              65535, 16);
            blended = srgb_encode16(static_cast<uint16_t>(b16));
        } else {
            blended = host_blend_ch(mode, s, d, sa, da, 255, 255, 8);
        }
        const uint32_t v = ((mask >> c) & 1u) ? blended : d;
        out |= v << (8 * c);
    }
    const uint32_t alpha =
        ((mask >> 3) & 1u) ? host_blend_ch(mode, sa, da, sa, da, 255, 255, 8)
                           : da;
    return (alpha << 24) | out;
}

uint32_t host_blend_word10(uint32_t src, uint32_t dst, uint32_t mode,
                           uint32_t mask) {
    auto unpack = [](uint32_t w, int off) { return (w >> off) & 0x3FF; };
    const uint32_t src_a = (src >> 30) & 3u, dst_a = (dst >> 30) & 3u;
    const uint32_t a8 = src_a * 85u, da8 = dst_a * 85u;
    uint32_t out = 0;
    for (int c = 0; c < 3; ++c) {
        const uint32_t s = unpack(src, 10 * c);
        const uint32_t d = unpack(dst, 10 * c);
        const uint32_t blended =
            host_blend_ch(mode, s, d, a8, da8, 1023, 255, 10);
        const uint32_t v = ((mask >> c) & 1u) ? blended : d;
        out |= v << (10 * c);
    }
    const uint32_t alpha =
        ((mask >> 3) & 1u) ? host_blend_ch(mode, src_a, dst_a, a8, da8, 3, 255,
                                           2)
                           : dst_a;
    return out | (alpha << 30);
}

void host_blend_words16(uint32_t s0, uint32_t s1, uint32_t d0, uint32_t d1,
                        uint32_t mode, uint32_t mask, uint32_t* o0,
                        uint32_t* o1) {
    const uint64_t src = (static_cast<uint64_t>(s1) << 32) | s0;
    const uint64_t dst = (static_cast<uint64_t>(d1) << 32) | d0;
    const uint32_t sa = (src >> 48) & 0xFFFF;
    const uint32_t da = (dst >> 48) & 0xFFFF;
    uint64_t out = 0;
    for (int c = 0; c < 4; ++c) {
        const uint32_t s = (src >> (16 * c)) & 0xFFFF;
        const uint32_t d = (dst >> (16 * c)) & 0xFFFF;
        const uint32_t blended =
            host_blend_ch(mode, s, d, sa, da, 65535, 65535, 16);
        const uint64_t v = ((mask >> c) & 1u) ? blended : d;
        out |= v << (16 * c);
    }
    *o0 = static_cast<uint32_t>(out);
    *o1 = static_cast<uint32_t>(out >> 32);
}

// ---------------------------------------------------------------------------
// Core logic-op and generic blend-factor evaluation (host reference ROP).
//
// The nine legacy ROP modes remain the byte-exact RTL-shared fast path.  The
// generic path below implements the Vulkan 1.3 blend-factor/equation matrix
// (including dual-source SRC1 factors and blend constants) and the 16 logic
// operations on the raw stored attachment bits.
// ---------------------------------------------------------------------------

uint32_t host_logic_op_bits(VkLogicOp op, uint32_t s, uint32_t d) {
    switch (op) {
        case VK_LOGIC_OP_CLEAR: return 0u;
        case VK_LOGIC_OP_AND: return s & d;
        case VK_LOGIC_OP_AND_REVERSE: return s & ~d;
        case VK_LOGIC_OP_COPY: return s;
        case VK_LOGIC_OP_AND_INVERTED: return ~s & d;
        case VK_LOGIC_OP_NO_OP: return d;
        case VK_LOGIC_OP_XOR: return s ^ d;
        case VK_LOGIC_OP_OR: return s | d;
        case VK_LOGIC_OP_NOR: return ~(s | d);
        case VK_LOGIC_OP_EQUIVALENT: return ~(s ^ d);
        case VK_LOGIC_OP_INVERT: return ~d;
        case VK_LOGIC_OP_OR_REVERSE: return s | ~d;
        case VK_LOGIC_OP_COPY_INVERTED: return ~s;
        case VK_LOGIC_OP_OR_INVERTED: return ~s | d;
        case VK_LOGIC_OP_NAND: return ~(s & d);
        case VK_LOGIC_OP_SET: return 0xFFFFFFFFu;
        default: return s;
    }
}

uint32_t host_logic_apply_word(uint32_t color_format, VkLogicOp op,
                               uint32_t src, uint32_t dst,
                               VkColorComponentFlags mask) {
    const uint32_t r = host_logic_op_bits(op, src, dst);
    if (color_format == 1) {
        // RGB10A2: four packed fields with independent component masks.
        const uint32_t fields[4] = {0x3FFu, 0x3FFu, 0x3FFu, 0x3u};
        const uint32_t shifts[4] = {0u, 10u, 20u, 30u};
        uint32_t out = 0;
        for (int c = 0; c < 4; ++c) {
            const uint32_t v = ((mask >> c) & 1u) ? r : dst;
            out |= ((v >> shifts[c]) & fields[c]) << shifts[c];
        }
        return out;
    }
    // RGBA8 and sRGB8 operate on stored encoded bytes; bitwise operations are
    // independent per byte, so a full-word op with byte write masks is exact.
    uint32_t out = 0;
    for (int c = 0; c < 4; ++c) {
        const uint32_t v = ((mask >> c) & 1u) ? r : dst;
        out |= (v & (0xFFu << (8 * c)));
    }
    return out;
}

void host_logic_apply_words16(VkLogicOp op, uint32_t s0, uint32_t s1,
                              uint32_t d0, uint32_t d1,
                              VkColorComponentFlags mask, uint32_t* o0,
                              uint32_t* o1) {
    const uint32_t r0 = host_logic_op_bits(op, s0, d0);
    const uint32_t r1 = host_logic_op_bits(op, s1, d1);
    uint32_t a0 = 0, a1 = 0;
    for (int c = 0; c < 2; ++c) {
        const uint32_t v = ((mask >> c) & 1u) ? r0 : d0;
        a0 |= v & (0xFFFFu << (16 * c));
    }
    for (int c = 0; c < 2; ++c) {
        const uint32_t v = ((mask >> (c + 2)) & 1u) ? r1 : d1;
        a1 |= v & (0xFFFFu << (16 * c));
    }
    *o0 = a0;
    *o1 = a1;
}

double host_blend_factor_value(VkBlendFactor f, int c, const double s[4],
                               const double d[4], const double s1[4],
                               const double cn[4]) {
    auto one_minus = [](double v) { return 1.0 - v; };
    switch (f) {
        case VK_BLEND_FACTOR_ZERO: return 0.0;
        case VK_BLEND_FACTOR_ONE: return 1.0;
        case VK_BLEND_FACTOR_SRC_COLOR: return s[c];
        case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: return one_minus(s[c]);
        case VK_BLEND_FACTOR_DST_COLOR: return d[c];
        case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR: return one_minus(d[c]);
        case VK_BLEND_FACTOR_SRC_ALPHA: return s[3];
        case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: return one_minus(s[3]);
        case VK_BLEND_FACTOR_DST_ALPHA: return d[3];
        case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return one_minus(d[3]);
        case VK_BLEND_FACTOR_CONSTANT_COLOR: return cn[c];
        case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR: return one_minus(cn[c]);
        case VK_BLEND_FACTOR_CONSTANT_ALPHA: return cn[3];
        case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA:
            return one_minus(cn[3]);
        case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE:
            // For the alpha channel the saturation factor is defined as 1.
            return c == 3 ? 1.0 : std::min(s[3], one_minus(d[3]));
        case VK_BLEND_FACTOR_SRC1_COLOR: return s1[c];
        case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR: return one_minus(s1[c]);
        case VK_BLEND_FACTOR_SRC1_ALPHA: return s1[3];
        case VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA: return one_minus(s1[3]);
        default: return 0.0;
    }
}

double host_blend_equation(VkBlendOp op, double sv, double dv, double sf,
                           double df) {
    auto clamp01 = [](double v) {
        return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
    };
    const double s = clamp01(sv * sf);
    const double d = clamp01(dv * df);
    switch (op) {
        case VK_BLEND_OP_SUBTRACT: return clamp01(s - d);
        case VK_BLEND_OP_REVERSE_SUBTRACT: return clamp01(d - s);
        case VK_BLEND_OP_MIN: return std::min(s, d);
        case VK_BLEND_OP_MAX: return std::max(s, d);
        case VK_BLEND_OP_ADD:
        default: return clamp01(s + d);
    }
}

uint32_t host_unorm_quantize(double v, uint32_t maxv) {
    if (!(v > 0.0)) return 0;
    if (v >= 1.0) return maxv;
    return static_cast<uint32_t>(std::llround(v * static_cast<double>(maxv)));
}

void host_blend_generic_word8(uint32_t src, uint32_t src1, uint32_t dst,
                              const VkPipelineColorBlendAttachmentState& ba,
                              const float cnst[4], uint32_t mask, bool srgb,
                              uint32_t* out) {
    double s[4], d[4], s1[4], cn[4];
    if (srgb) {
        const uint16_t* dec = srgb_decode16_table();
        for (int c = 0; c < 3; ++c) {
            s[c] = dec[(src >> (8 * c)) & 0xFF] / 65535.0;
            d[c] = dec[(dst >> (8 * c)) & 0xFF] / 65535.0;
            s1[c] = dec[(src1 >> (8 * c)) & 0xFF] / 65535.0;
        }
        s[3] = ((src >> 24) & 0xFF) / 255.0;
        d[3] = ((dst >> 24) & 0xFF) / 255.0;
        s1[3] = ((src1 >> 24) & 0xFF) / 255.0;
    } else {
        for (int c = 0; c < 4; ++c) {
            s[c] = ((src >> (8 * c)) & 0xFF) / 255.0;
            d[c] = ((dst >> (8 * c)) & 0xFF) / 255.0;
            s1[c] = ((src1 >> (8 * c)) & 0xFF) / 255.0;
        }
    }
    for (int c = 0; c < 4; ++c) cn[c] = cnst[c];
    uint32_t r[4];
    for (int c = 0; c < 3; ++c) {
        const double sf = host_blend_factor_value(ba.srcColorBlendFactor, c,
                                                  s, d, s1, cn);
        const double df = host_blend_factor_value(ba.dstColorBlendFactor, c,
                                                  s, d, s1, cn);
        const double v = host_blend_equation(ba.colorBlendOp, s[c], d[c],
                                             sf, df);
        if (srgb) {
            r[c] = srgb_encode16(
                static_cast<uint16_t>(host_unorm_quantize(v, 65535)));
        } else {
            r[c] = host_unorm_quantize(v, 255);
        }
    }
    {
        const double sf = host_blend_factor_value(ba.srcAlphaBlendFactor, 3,
                                                  s, d, s1, cn);
        const double df = host_blend_factor_value(ba.dstAlphaBlendFactor, 3,
                                                  s, d, s1, cn);
        const double v =
            host_blend_equation(ba.alphaBlendOp, s[3], d[3], sf, df);
        r[3] = host_unorm_quantize(v, 255);
    }
    if (srgb) {
        // srgb_encode16 preserves the stored byte when the component mask is
        // disabled; recompose the word directly.
        uint32_t o = 0;
        for (int c = 0; c < 4; ++c) {
            const uint32_t oldb = (dst >> (8 * c)) & 0xFF;
            const uint32_t nb = ((mask >> c) & 1u) ? r[c] : oldb;
            o |= nb << (8 * c);
        }
        *out = o;
    } else {
        uint32_t o = 0;
        for (int c = 0; c < 4; ++c) {
            const uint32_t oldv = (dst >> (8 * c)) & 0xFF;
            const uint32_t nv = ((mask >> c) & 1u) ? r[c] : oldv;
            o |= nv << (8 * c);
        }
        *out = o;
    }
}

uint32_t host_blend_generic_word10(uint32_t src, uint32_t src1, uint32_t dst,
                                   const VkPipelineColorBlendAttachmentState& ba,
                                   const float cnst[4], uint32_t mask) {
    double s[4], d[4], s1[4], cn[4];
    for (int c = 0; c < 3; ++c) {
        s[c] = ((src >> (10 * c)) & 0x3FF) / 1023.0;
        d[c] = ((dst >> (10 * c)) & 0x3FF) / 1023.0;
        s1[c] = ((src1 >> (10 * c)) & 0x3FF) / 1023.0;
    }
    s[3] = ((src >> 30) & 0x3) / 3.0;
    d[3] = ((dst >> 30) & 0x3) / 3.0;
    s1[3] = ((src1 >> 30) & 0x3) / 3.0;
    for (int c = 0; c < 4; ++c) cn[c] = cnst[c];
    uint32_t out = 0;
    for (int c = 0; c < 3; ++c) {
        const double sf = host_blend_factor_value(ba.srcColorBlendFactor, c,
                                                  s, d, s1, cn);
        const double df = host_blend_factor_value(ba.dstColorBlendFactor, c,
                                                  s, d, s1, cn);
        const double v =
            host_blend_equation(ba.colorBlendOp, s[c], d[c], sf, df);
        const uint32_t nv = ((mask >> c) & 1u)
                                ? host_unorm_quantize(v, 1023)
                                : ((dst >> (10 * c)) & 0x3FF);
        out |= nv << (10 * c);
    }
    const double sf =
        host_blend_factor_value(ba.srcAlphaBlendFactor, 3, s, d, s1, cn);
    const double df =
        host_blend_factor_value(ba.dstAlphaBlendFactor, 3, s, d, s1, cn);
    const double av =
        host_blend_equation(ba.alphaBlendOp, s[3], d[3], sf, df);
    const uint32_t na = ((mask >> 3) & 1u)
                            ? host_unorm_quantize(av, 3)
                            : ((dst >> 30) & 0x3);
    return out | (na << 30);
}

void host_blend_generic_words16(
    uint32_t s0, uint32_t s1, uint32_t src1_0, uint32_t src1_1,
    uint32_t d0, uint32_t d1, const VkPipelineColorBlendAttachmentState& ba,
    const float cnst[4], uint32_t mask, uint32_t* o0, uint32_t* o1) {
    const uint64_t src = (static_cast<uint64_t>(s1) << 32) | s0;
    const uint64_t src1 = (static_cast<uint64_t>(src1_1) << 32) | src1_0;
    const uint64_t dst = (static_cast<uint64_t>(d1) << 32) | d0;
    double s[4], d[4], s1v[4], cn[4];
    for (int c = 0; c < 4; ++c) {
        s[c] = ((src >> (16 * c)) & 0xFFFF) / 65535.0;
        d[c] = ((dst >> (16 * c)) & 0xFFFF) / 65535.0;
        s1v[c] = ((src1 >> (16 * c)) & 0xFFFF) / 65535.0;
        cn[c] = cnst[c];
    }
    uint64_t out = 0;
    for (int c = 0; c < 3; ++c) {
        const double sf = host_blend_factor_value(ba.srcColorBlendFactor, c,
                                                  s, d, s1v, cn);
        const double df = host_blend_factor_value(ba.dstColorBlendFactor, c,
                                                  s, d, s1v, cn);
        const double v =
            host_blend_equation(ba.colorBlendOp, s[c], d[c], sf, df);
        const uint64_t nv = ((mask >> c) & 1u)
                                ? host_unorm_quantize(v, 65535)
                                : ((dst >> (16 * c)) & 0xFFFF);
        out |= nv << (16 * c);
    }
    const double sf =
        host_blend_factor_value(ba.srcAlphaBlendFactor, 3, s, d, s1v, cn);
    const double df =
        host_blend_factor_value(ba.dstAlphaBlendFactor, 3, s, d, s1v, cn);
    const double av =
        host_blend_equation(ba.alphaBlendOp, s[3], d[3], sf, df);
    const uint64_t na = ((mask >> 3) & 1u)
                            ? host_unorm_quantize(av, 65535)
                            : ((dst >> 48) & 0xFFFF);
    out |= na << 48;
    *o0 = static_cast<uint32_t>(out);
    *o1 = static_cast<uint32_t>(out >> 32);
}

// Legacy ROP blend mode -> equivalent Vulkan blend attachment state (the
// generic host ROP path evaluates it with the same factor/equation helper as
// VkPipelineColorBlendAttachmentState).
VkPipelineColorBlendAttachmentState host_legacy_blend_ba(uint32_t mode) {
    VkPipelineColorBlendAttachmentState ba{};
    ba.blendEnable = VK_TRUE;
    ba.colorBlendOp = VK_BLEND_OP_ADD;
    ba.alphaBlendOp = VK_BLEND_OP_ADD;
    ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    ba.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    switch (mode) {
        case 1:
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            break;
        case 2:
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            break;
        case 3:
            ba.colorBlendOp = VK_BLEND_OP_MIN;
            ba.alphaBlendOp = VK_BLEND_OP_MIN;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            break;
        case 4:
            ba.colorBlendOp = VK_BLEND_OP_MAX;
            ba.alphaBlendOp = VK_BLEND_OP_MAX;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            break;
        case 5:
            ba.colorBlendOp = VK_BLEND_OP_REVERSE_SUBTRACT;
            ba.alphaBlendOp = VK_BLEND_OP_REVERSE_SUBTRACT;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            break;
        case 6:
            ba.colorBlendOp = VK_BLEND_OP_SUBTRACT;
            ba.alphaBlendOp = VK_BLEND_OP_SUBTRACT;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            break;
        case 7:
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_DST_ALPHA;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_DST_ALPHA;
            break;
        case 8:
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            break;
        default:
            ba.blendEnable = VK_FALSE;
            break;
    }
    return ba;
}

double host_blend_equation_unclamped(VkBlendOp op, double sv, double dv,
                                     double sf, double df) {
    const double s = sv * sf;
    const double d = dv * df;
    switch (op) {
        case VK_BLEND_OP_SUBTRACT: return s - d;
        case VK_BLEND_OP_REVERSE_SUBTRACT: return d - s;
        case VK_BLEND_OP_MIN: return std::min(s, d);
        case VK_BLEND_OP_MAX: return std::max(s, d);
        case VK_BLEND_OP_ADD:
        default: return s + d;
    }
}

void host_blend_generic_f32(const double s[4], const double d[4],
                            const double s1[4], const double cn[4],
                            const VkPipelineColorBlendAttachmentState& ba,
                            bool clamp01, bool clamp_signed, double out[4]) {
    for (int c = 0; c < 4; ++c) {
        const VkBlendFactor sf_f =
            c == 3 ? ba.srcAlphaBlendFactor : ba.srcColorBlendFactor;
        const VkBlendFactor df_f =
            c == 3 ? ba.dstAlphaBlendFactor : ba.dstColorBlendFactor;
        const VkBlendOp op = c == 3 ? ba.alphaBlendOp : ba.colorBlendOp;
        const double sf = host_blend_factor_value(sf_f, c, s, d, s1, cn);
        const double df = host_blend_factor_value(df_f, c, s, d, s1, cn);
        double v = host_blend_equation_unclamped(op, s[c], d[c], sf, df);
        if (clamp01) v = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
        if (clamp_signed) v = v < -1.0 ? -1.0 : (v > 1.0 ? 1.0 : v);
        out[c] = v;
    }
}

// Generic table-format colour target store: decodes the destination texel,
// applies the Vulkan blend/logic op and write mask, and re-encodes.  Integer
// formats use raw 32-bit fragment output words; normalized/float/sRGB formats
// blend in float/linear space.
void host_apply_table_color(VkFormat vfmt, uint8_t* cp, const float src_f[4],
                            const uint32_t src_bits[4],
                            const GraphicsPipelineState* gfx, uint32_t t,
                            uint32_t blend_mode, uint32_t write_mask,
                            const float* src1_f) {
    const aurora::fmt::FormatDesc* fd = aurora::fmt::find_format(vfmt);
    if (!fd) return;
    if (write_mask == 0) return;
    const bool is_int = aurora::fmt::is_integer_format(vfmt);
    const bool is_sint = aurora::fmt::is_sint_format(vfmt);
    const bool logic_enable = gfx && gfx->logic_op_enable;
    if (is_int) {
        uint32_t sd[4];
        std::memcpy(sd, src_bits, 16);
        uint32_t dv[4] = {0, 0, 0, 1};
        aurora::fmt::decode_u32(vfmt, cp, dv);
        if (logic_enable) {
            for (int c = 0; c < 4; ++c) {
                if ((write_mask >> c) & 1u) {
                    const uint32_t sb = src_bits[c];
                    const uint32_t b = host_logic_op_bits(gfx->logic_op, sb,
                                                          dv[c]);
                    dv[c] = b;
                }
            }
        } else {
            for (int c = 0; c < 4; ++c)
                if ((write_mask >> c) & 1u) dv[c] = sd[c];
        }
        if (is_sint) {
            int32_t sv[4];
            std::memcpy(sv, dv, 16);
            aurora::fmt::encode_s32(vfmt, sv, cp);
        } else {
            aurora::fmt::encode_u32(vfmt, dv, cp);
        }
        return;
    }
    float s[4];
    std::memcpy(s, src_f, 16);
    if (gfx && gfx->alpha_to_one) s[3] = 1.0f;
    float d_f[4];
    aurora::fmt::decode_f32(vfmt, cp, d_f);
    double sd[4] = {s[0], s[1], s[2], s[3]};
    double dd[4] = {d_f[0], d_f[1], d_f[2], d_f[3]};
    const bool blend_enabled =
        gfx && t < gfx->blend_enables.size() && gfx->blend_enables[t];
    if (logic_enable) {
        // Raw byte-wise bitwise operation on the stored texel bytes; the
        // component write mask is applied by only writing selected bytes when
        // the format has byte-aligned 8-bit components (the legacy path
        // handles the common 4-byte formats), otherwise full-texel.
        uint8_t sb[16];
        float sf_clamped[4];
        for (int c = 0; c < 4; ++c)
            sf_clamped[c] = std::min(1.0f, std::max(-1.0f, s[c]));
        aurora::fmt::encode_f32(vfmt, sf_clamped, sb);
        for (uint32_t i = 0; i < fd->bytes; ++i) {
            const uint8_t o = static_cast<uint8_t>(host_logic_op_bits(
                gfx->logic_op, sb[i], cp[i]));
            cp[i] = o;
        }
        return;
    }
    if (!blend_enabled && blend_mode == 0) {
        float out[4] = {d_f[0], d_f[1], d_f[2], d_f[3]};
        for (int c = 0; c < 4; ++c)
            if ((write_mask >> c) & 1u) out[c] = s[c];
        aurora::fmt::encode_f32(vfmt, out, cp);
        return;
    }
    VkPipelineColorBlendAttachmentState ba = host_legacy_blend_ba(blend_mode);
    if (gfx && t < gfx->blend_generic.size() && gfx->blend_generic[t] &&
        t < gfx->blend_attachments.size()) {
        ba = gfx->blend_attachments[t];
    }
    if (ba.blendEnable == VK_FALSE) {
        float out[4] = {d_f[0], d_f[1], d_f[2], d_f[3]};
        for (int c = 0; c < 4; ++c)
            if ((write_mask >> c) & 1u) out[c] = s[c];
        aurora::fmt::encode_f32(vfmt, out, cp);
        return;
    }
    const float zero4[4] = {0, 0, 0, 0};
    const float* cnst = gfx ? gfx->blend_constants : zero4;
    double s1d[4] = {sd[0], sd[1], sd[2], sd[3]};
    if (src1_f) {
        for (int c = 0; c < 4; ++c) s1d[c] = src1_f[c];
    }
    double cn[4] = {cnst[0], cnst[1], cnst[2], cnst[3]};
    const bool clamp01 = fd->type == aurora::fmt::NumericType::UNORM ||
                         fd->type == aurora::fmt::NumericType::SRGB;
    const bool clamp_signed =
        fd->type == aurora::fmt::NumericType::SNORM;
    double bo[4];
    host_blend_generic_f32(sd, dd, s1d, cn, ba, clamp01, clamp_signed, bo);
    float out[4] = {d_f[0], d_f[1], d_f[2], d_f[3]};
    for (int c = 0; c < 4; ++c)
        if ((write_mask >> c) & 1u) out[c] = static_cast<float>(bo[c]);
    aurora::fmt::encode_f32(vfmt, out, cp);
}

// Bounded 1x R8/R8G8 replace/write-mask store: present channels are written
// from the low bytes of the packed shaded colour word; absent channel bits
// in the Vulkan write mask are ignored.
void host_store_narrow_color(VkFormat format, uint8_t* dst, uint32_t src,
                             uint32_t mask) {
    if (format == VK_FORMAT_R8_UNORM) {
        if ((mask & 1u) != 0) dst[0] = static_cast<uint8_t>(src & 0xFFu);
        return;
    }
    if (format == VK_FORMAT_R8G8_UNORM) {
        if ((mask & 1u) != 0) dst[0] = static_cast<uint8_t>(src & 0xFFu);
        if ((mask & 2u) != 0) dst[1] = static_cast<uint8_t>((src >> 8) & 0xFFu);
    }
}

// ---------------------------------------------------------------------------
// Shared extended ROP v2 colour contract (codes 5/6/8..33).
//
// The RTL ROP and the host RefBackend both use these exact integer/raw rules:
// packed UNORM codes decode to an RGBA8 working domain, blend with the legacy
// integer formulas or the default-profile extended factor matrix, and encode
// back to their native fields; integer/float/128-bit raw formats use
// component-wise replace / logic-op / write-mask over their stored bits.
// ---------------------------------------------------------------------------
uint32_t host_ext_rd_bits(const uint8_t* p, uint32_t bit_off, uint32_t bits) {
    const uint32_t start = bit_off >> 3;
    const uint32_t sh = bit_off & 7u;
    const uint32_t need = (sh + bits + 7u) >> 3;
    uint64_t v = 0;
    for (uint32_t i = 0; i < need; ++i)
        v |= static_cast<uint64_t>(p[start + i]) << (8u * i);
    v >>= sh;
    if (bits < 64) v &= (1ull << bits) - 1ull;
    return static_cast<uint32_t>(v);
}

void host_ext_wr_bits(uint8_t* p, uint32_t bit_off, uint32_t bits,
                      uint32_t value) {
    const uint32_t start = bit_off >> 3;
    const uint32_t sh = bit_off & 7u;
    const uint32_t need = (sh + bits + 7u) >> 3;
    uint64_t cur = 0;
    for (uint32_t i = 0; i < need; ++i)
        cur |= static_cast<uint64_t>(p[start + i]) << (8u * i);
    const uint64_t mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1ull);
    cur &= ~(mask << sh);
    cur |= (static_cast<uint64_t>(value) & mask) << sh;
    for (uint32_t i = 0; i < need; ++i)
        p[start + i] = static_cast<uint8_t>((cur >> (8u * i)) & 0xFFu);
}

bool host_ext_is_unorm(uint32_t code) {
    return code == 5 || code == 6 || code == 8 || code == 9;
}

uint32_t host_ext_present_mask(uint32_t code) {
    switch (code) {
        case 5: case 10: case 11: case 17: case 18: case 19:
        case 26: case 27: case 28:
            return 0x1;
        case 6: case 12: case 13: case 20: case 21: case 22:
        case 29: case 30: case 31:
            return 0x3;
        case 8:
            return 0x7;
        default:
            return 0xF;
    }
}

uint8_t host_ext_field_to8(uint32_t v, int bits) {
    const uint32_t maxv = (1u << bits) - 1u;
    if (maxv == 255u) return static_cast<uint8_t>(v);
    return static_cast<uint8_t>((v * 255u + maxv / 2u) / maxv);
}

uint8_t host_ext_field_from8(uint8_t v, int bits) {
    const uint32_t maxv = (1u << bits) - 1u;
    if (maxv == 255u) return v;
    return static_cast<uint8_t>((static_cast<uint32_t>(v) * maxv + 127u) /
                                255u);
}

uint32_t host_ext_unorm_to8(uint32_t code, const uint8_t* pix,
                            uint8_t alpha_byte, bool is_dst) {
    uint32_t r = 0, g = 0, b = 0, a = 0;
    if (code == 5) {
        r = pix[0];
        g = 0;
        b = 0;
        a = is_dst ? 255u : alpha_byte;
    } else if (code == 6) {
        r = pix[0];
        g = pix[1];
        b = 0;
        a = is_dst ? 255u : alpha_byte;
    } else {
        const uint32_t raw16 = static_cast<uint32_t>(pix[0]) |
                               (static_cast<uint32_t>(pix[1]) << 8);
        if (code == 8) {
            r = host_ext_field_to8((raw16 >> 11) & 0x1Fu, 5);
            g = host_ext_field_to8((raw16 >> 5) & 0x3Fu, 6);
            b = host_ext_field_to8(raw16 & 0x1Fu, 5);
            a = is_dst ? 255u : alpha_byte;
        } else {
            r = host_ext_field_to8((raw16 >> 10) & 0x1Fu, 5);
            g = host_ext_field_to8((raw16 >> 5) & 0x1Fu, 5);
            b = host_ext_field_to8(raw16 & 0x1Fu, 5);
            a = is_dst ? (((raw16 >> 15) & 1u) ? 255u : 0u) : alpha_byte;
        }
    }
    return r | (g << 8) | (b << 16) | (a << 24);
}

void host_ext_from8(uint32_t code, uint8_t* cp, uint32_t out8,
                    uint32_t mask) {
    if (code == 5) {
        if (mask & 1u) cp[0] = static_cast<uint8_t>(out8 & 0xFFu);
        return;
    }
    if (code == 6) {
        if (mask & 1u) cp[0] = static_cast<uint8_t>(out8 & 0xFFu);
        if (mask & 2u) cp[1] = static_cast<uint8_t>((out8 >> 8) & 0xFFu);
        return;
    }
    uint32_t raw16 = static_cast<uint32_t>(cp[0]) |
                     (static_cast<uint32_t>(cp[1]) << 8);
    const uint8_t r5 = host_ext_field_from8(out8 & 0xFFu, 5);
    const uint8_t g6 = host_ext_field_from8((out8 >> 8) & 0xFFu, 6);
    const uint8_t g5 = host_ext_field_from8((out8 >> 8) & 0xFFu, 5);
    const uint8_t b5 = host_ext_field_from8((out8 >> 16) & 0xFFu, 5);
    const uint8_t a1 = host_ext_field_from8((out8 >> 24) & 0xFFu, 1);
    if (code == 8) {
        if (mask & 1u) raw16 = (raw16 & ~(0x1Fu << 11)) | (uint32_t(r5) << 11);
        if (mask & 2u) raw16 = (raw16 & ~(0x3Fu << 5)) | (uint32_t(g6) << 5);
        if (mask & 4u) raw16 = (raw16 & ~0x1Fu) | uint32_t(b5);
    } else {
        if (mask & 1u) raw16 = (raw16 & ~(0x1Fu << 10)) | (uint32_t(r5) << 10);
        if (mask & 2u) raw16 = (raw16 & ~(0x1Fu << 5)) | (uint32_t(g5) << 5);
        if (mask & 4u) raw16 = (raw16 & ~0x1Fu) | uint32_t(b5);
        if (mask & 8u) raw16 = (raw16 & ~(1u << 15)) | (uint32_t(a1) << 15);
    }
    cp[0] = static_cast<uint8_t>(raw16 & 0xFFu);
    cp[1] = static_cast<uint8_t>((raw16 >> 8) & 0xFFu);
}

uint32_t host_ext_scale_const(uint32_t c16, uint32_t M) {
    return (c16 * M + 32767u) / 65535u;
}

uint32_t host_ext2_factor(uint32_t f, uint32_t s, uint32_t d, uint32_t a,
                          uint32_t da, uint32_t s1, uint32_t a1, uint32_t c,
                          uint32_t ca, uint32_t M, bool alpha_ch) {
    switch (f) {
        case 0: return 0;
        case 1: return M;
        case 2: return s;
        case 3: return M - s;
        case 4: return d;
        case 5: return M - d;
        case 6: return a;
        case 7: return M - a;
        case 8: return da;
        case 9: return M - da;
        case 10: return c;
        case 11: return M - c;
        case 12: return ca;
        case 13: return M - ca;
        case 14: return alpha_ch ? M : std::min(a, M - da);
        case 15: return s1;
        case 16: return M - s1;
        case 17: return a1;
        case 18: return M - a1;
        default: return 0;
    }
}

uint32_t host_ext2_channel(uint32_t sf, uint32_t df, uint32_t op, uint32_t s,
                           uint32_t d, uint32_t a, uint32_t da, uint32_t s1,
                           uint32_t a1, uint32_t c, uint32_t ca, uint32_t M,
                           bool alpha_ch) {
    const uint64_t fs =
        host_ext2_factor(sf, s, d, a, da, s1, a1, c, ca, M, alpha_ch);
    const uint64_t fd =
        host_ext2_factor(df, s, d, a, da, s1, a1, c, ca, M, alpha_ch);
    const uint64_t sp = uint64_t(s) * fs;
    const uint64_t dp = uint64_t(d) * fd;
    auto rd = [&](uint64_t num) -> uint32_t {
        const uint64_t q = (num + M / 2u) / M;
        return static_cast<uint32_t>(std::min<uint64_t>(q, M));
    };
    switch (op) {
        case 1: return sp < dp ? 0u : rd(sp - dp);
        case 2: return dp < sp ? 0u : rd(dp - sp);
        case 3: return rd(std::min(sp, dp));
        case 4: return rd(std::max(sp, dp));
        default: return rd(sp + dp);
    }
}

uint32_t host_ext2_blend_word8(uint32_t src, uint32_t src1, uint32_t dst,
                               uint32_t cfg, uint32_t const0,
                               uint32_t const1, uint32_t mask) {
    const uint32_t sf = cfg & 0x1Fu;
    const uint32_t df = (cfg >> 5) & 0x1Fu;
    const uint32_t saf = (cfg >> 10) & 0x1Fu;
    const uint32_t daf = (cfg >> 15) & 0x1Fu;
    const uint32_t cop = (cfg >> 20) & 0x7u;
    const uint32_t aop = (cfg >> 23) & 0x7u;
    const uint32_t cr = host_ext_scale_const(const0 & 0xFFFFu, 255);
    const uint32_t cg = host_ext_scale_const((const0 >> 16) & 0xFFFFu, 255);
    const uint32_t cb = host_ext_scale_const(const1 & 0xFFFFu, 255);
    const uint32_t ca = host_ext_scale_const((const1 >> 16) & 0xFFFFu, 255);
    auto ch = [](uint32_t w, int i) { return (w >> (8 * i)) & 0xFFu; };
    const uint32_t sa = ch(src, 3), da = ch(dst, 3), s1a = ch(src1, 3);
    const uint32_t cc[3] = {cr, cg, cb};
    uint32_t out = 0;
    for (int c = 0; c < 3; ++c) {
        const uint32_t s = ch(src, c), d = ch(dst, c), s1 = ch(src1, c);
        const uint32_t b = host_ext2_channel(sf, df, cop, s, d, sa, da, s1,
                                             s1a, cc[c], ca, 255, false);
        out |= (((mask >> c) & 1u) ? b : d) << (8 * c);
    }
    const uint32_t ab = host_ext2_channel(saf, daf, aop, sa, da, sa, da, s1a,
                                          s1a, ca, ca, 255, true);
    out |= (((mask >> 3) & 1u) ? ab : da) << 24;
    return out;
}

void host_apply_ext_color(uint32_t code, uint8_t* cp, uint32_t color0,
                          uint32_t color1, const float* src_f32,
                          uint32_t blend_mode, uint32_t write_mask,
                          const GraphicsPipelineState* gfx, uint32_t t,
                          uint32_t src1_word0) {
    const uint32_t present = host_ext_present_mask(code);
    const uint32_t mask = write_mask & present;
    if (mask == 0) return;
    uint8_t srcb[16] = {0};
    const uint32_t bpp = (code == 4 || code == 32 || code == 33) ? 16u
                        : (code == 3 || code == 23 || code == 24 ||
                           code == 25 || code == 29 || code == 30 ||
                           code == 31)
                            ? 8u
                        : (code == 5 || code == 10 || code == 11) ? 1u
                        : (code == 6 || code == 8 || code == 9 ||
                           code == 12 || code == 13 || code == 17 ||
                           code == 18 || code == 19)
                            ? 2u
                            : 4u;
    if (bpp == 16) {
        if (src_f32) std::memcpy(srcb, src_f32, 16);
    } else {
        std::memcpy(srcb, &color0, 4);
        if (bpp > 4) std::memcpy(srcb + 4, &color1, 4);
    }
    const bool logic_en = gfx && gfx->logic_op_enable;
    const bool generic_blend =
        gfx && t < gfx->blend_generic.size() && gfx->blend_generic[t] &&
        t < gfx->blend_attachments.size();
    const bool blend_on = blend_mode != 0 || generic_blend;
    const bool unorm = host_ext_is_unorm(code);
    const bool blend_active = unorm && !logic_en && blend_on;
    if (blend_active) {
        const uint32_t src8 = host_ext_unorm_to8(code, srcb, srcb[3], false);
        const uint32_t src8a =
            (gfx && gfx->alpha_to_one) ? (src8 | 0xFF000000u) : src8;
        const uint32_t dst8 = host_ext_unorm_to8(code, cp, 0, true);
        uint8_t s1b[4] = {0};
        std::memcpy(s1b, &src1_word0, 4);
        const uint32_t s1_8 = host_ext_unorm_to8(code, s1b, s1b[3], false);
        uint32_t out8 = 0;
        if (blend_mode != 0 && !generic_blend) {
            out8 = host_blend_word8(src8a, dst8, blend_mode, mask, false);
        } else {
            const VkPipelineColorBlendAttachmentState& ba =
                gfx->blend_attachments[t];
            uint32_t cfg = 0x80000000u;
            cfg |= static_cast<uint32_t>(ba.srcColorBlendFactor) & 0x1Fu;
            cfg |= (static_cast<uint32_t>(ba.dstColorBlendFactor) & 0x1Fu)
                   << 5;
            cfg |= (static_cast<uint32_t>(ba.srcAlphaBlendFactor) & 0x1Fu)
                   << 10;
            cfg |= (static_cast<uint32_t>(ba.dstAlphaBlendFactor) & 0x1Fu)
                   << 15;
            cfg |= (static_cast<uint32_t>(ba.colorBlendOp) & 0x7u) << 20;
            cfg |= (static_cast<uint32_t>(ba.alphaBlendOp) & 0x7u) << 23;
            auto u16 = [](float v) -> uint32_t {
                if (!(v > 0.0f)) return 0u;
                if (v >= 1.0f) return 65535u;
                return static_cast<uint32_t>(
                    std::llround(static_cast<double>(v) * 65535.0));
            };
            const uint32_t c0 = u16(gfx->blend_constants[0]) |
                                (u16(gfx->blend_constants[1]) << 16);
            const uint32_t c1 = u16(gfx->blend_constants[2]) |
                                (u16(gfx->blend_constants[3]) << 16);
            out8 = host_ext2_blend_word8(src8a, s1_8, dst8, cfg, c0, c1,
                                         mask);
        }
        host_ext_from8(code, cp, out8, mask);
        return;
    }
    // Replace / logic-op / write-mask over the stored fields.
    const aurora::fmt::FormatDesc* d =
        code == 16 ? aurora::fmt::find_format(
                         VK_FORMAT_A2B10G10R10_UINT_PACK32)
                   : nullptr;
    uint32_t widths[4] = {0, 0, 0, 0};
    uint32_t offs[4] = {0, 0, 0, 0};
    switch (code) {
        case 5: case 10: case 11: widths[0] = 8; offs[0] = 0; break;
        case 6: case 12: case 13:
            widths[0] = 8; offs[0] = 0;
            widths[1] = 8; offs[1] = 8; break;
        case 8:
            widths[0] = 5; offs[0] = 11;
            widths[1] = 6; offs[1] = 5;
            widths[2] = 5; offs[2] = 0; break;
        case 9:
            widths[0] = 5; offs[0] = 10;
            widths[1] = 5; offs[1] = 5;
            widths[2] = 5; offs[2] = 0;
            widths[3] = 1; offs[3] = 15; break;
        case 14: case 15:
            for (int c = 0; c < 4; ++c) { widths[c] = 8; offs[c] = 8 * c; }
            break;
        case 16:
            widths[0] = 10; offs[0] = 0;
            widths[1] = 10; offs[1] = 10;
            widths[2] = 10; offs[2] = 20;
            widths[3] = 2; offs[3] = 30; break;
        case 17: case 18: case 19: widths[0] = 16; offs[0] = 0; break;
        case 20: case 21: case 22:
            widths[0] = 16; offs[0] = 0;
            widths[1] = 16; offs[1] = 16; break;
        case 23: case 24: case 25:
            for (int c = 0; c < 4; ++c) { widths[c] = 16; offs[c] = 16 * c; }
            break;
        case 26: case 27: case 28: widths[0] = 32; offs[0] = 0; break;
        case 29: case 30: case 31:
            widths[0] = 32; offs[0] = 0;
            widths[1] = 32; offs[1] = 32; break;
        case 32: case 33:
            for (int c = 0; c < 4; ++c) { widths[c] = 32; offs[c] = 32 * c; }
            break;
        default: break;
    }
    (void)d;
    const uint32_t logic_op = gfx ? static_cast<uint32_t>(gfx->logic_op) : 0u;
    for (int c = 0; c < 4; ++c) {
        if (widths[c] == 0 || !((mask >> c) & 1u)) continue;
        const uint32_t fm = widths[c] >= 32 ? 0xFFFFFFFFu
                                            : ((1u << widths[c]) - 1u);
        uint32_t sv = host_ext_rd_bits(srcb, offs[c], widths[c]);
        if (gfx && gfx->alpha_to_one && code == 9 && c == 3) sv = 1u;
        if (logic_en) {
            const uint32_t dv = host_ext_rd_bits(cp, offs[c], widths[c]);
            const uint32_t r = host_logic_op_bits(gfx->logic_op, sv, dv) & fm;
            host_ext_wr_bits(cp, offs[c], widths[c], r);
        } else {
            host_ext_wr_bits(cp, offs[c], widths[c], sv);
        }
    }
    (void)logic_op;
}

// One 1x fragment through the reference ROP, writing every colour target from
// the same depth/stencil decision. `depth_ptr` is the depth attachment base;
// the format selects the storage (D32 float, packed D24S8, D32 float +
// separate stencil byte, or host-only 16-bit UNORM D16). Color0/color1 are the
// packed source words per attachment (RGBA16 uses the pair, all other formats
// use color0).
bool host_rop_1x(const std::vector<VkImage_T*>& colors,
                 const std::vector<uint8_t*>& color_pixels,
                 const std::vector<uint32_t>& color_formats,
                 const std::vector<uint32_t>& blend_modes,
                 const std::vector<VkColorComponentFlags>& write_masks,
                 const std::vector<uint32_t>& color0,
                 const std::vector<uint32_t>& color1,
                 const std::vector<float>& color_f32, VkImage_T* depth,
                 uint32_t depth_format, bool depth_enable, bool depth_write,
                 uint32_t depth_func, bool depth_bounds_enable,
                 uint32_t depth_bounds_min, uint32_t depth_bounds_max,
                 int32_t depth_bias, bool stencil_enable,
                 uint32_t stencil_func, uint32_t stencil_ref,
                 uint32_t stencil_read_mask, uint32_t stencil_write_mask,
                 uint32_t stencil_sfail, uint32_t stencil_zfail,
                 uint32_t stencil_zpass, uint32_t x, uint32_t y,
                 float frag_depth, uint8_t* depth_pixels,
                 const GraphicsPipelineState* gfx, uint32_t src1_word0,
                 uint32_t src1_word1,
                 uint32_t sample_index, uint32_t sample_count,
                 const std::vector<VkFormat>* view_formats,
                 const std::vector<uint32_t>* color_row_pitches,
                 uint32_t depth_row_pitch) {
    uint32_t* depth32_ptr = nullptr;
    uint8_t* stencil_ptr = nullptr;
    uint8_t* depth16_ptr = nullptr;
    if (depth && depth_row_pitch == 0) depth_row_pitch = depth->row_pitch;
    // MSAA storage is interleaved per pixel: slot = x * samples + sample.
    const uint64_t slot =
        static_cast<uint64_t>(x) * sample_count + sample_index;
    if (depth) {
        if (depth_format == 3) {
            // S8_UINT stencil-only: one byte per pixel, no depth aspect.
            stencil_ptr = depth_pixels +
                          static_cast<uint64_t>(y) * depth_row_pitch + slot;
        } else if (depth_format == 4) {
            // D16_UNORM host-only depth: 16-bit UNORM storage.
            depth16_ptr =
                depth_pixels + static_cast<uint64_t>(y) * depth_row_pitch +
                slot * 2;
        } else if (depth_format == 0 || depth_format == 1) {
            depth32_ptr = reinterpret_cast<uint32_t*>(
                depth_pixels + static_cast<uint64_t>(y) * depth_row_pitch +
                slot * 4);
        } else {
            depth32_ptr = reinterpret_cast<uint32_t*>(
                depth_pixels + static_cast<uint64_t>(y) * depth_row_pitch +
                slot * 8);
            stencil_ptr = reinterpret_cast<uint8_t*>(depth32_ptr) + 4;
        }
    }

    uint32_t src_depth = 0, dst_depth = 0, stencil_val = 0;
    float dst_depth_float = 0.0f;
    const bool has_depth = depth32_ptr != nullptr || depth16_ptr != nullptr;
    const bool has_stencil = stencil_ptr != nullptr || depth_format == 1;
    if (has_depth) {
        if (depth_format == 0) {
            std::memcpy(&dst_depth_float, depth32_ptr, 4);
            src_depth = depth24_from_float(frag_depth);
            dst_depth = depth24_from_float(dst_depth_float);
        } else if (depth_format == 1) {
            const uint32_t packed = *depth32_ptr;
            src_depth = depth24_from_float(frag_depth);
            dst_depth = packed & 0xFFFFFFu;
            stencil_val = packed >> 24;
        } else if (depth_format == 4) {
            uint16_t dst16 = 0;
            std::memcpy(&dst16, depth16_ptr, 2);
            src_depth = depth16_from_float(frag_depth);
            dst_depth = dst16;
        } else {
            std::memcpy(&dst_depth_float, depth32_ptr, 4);
            src_depth = depth32_from_float(frag_depth);
            dst_depth = depth32_from_float(dst_depth_float);
            stencil_val = *stencil_ptr;
        }
    } else if (depth_format == 3 && stencil_ptr) {
        stencil_val = *stencil_ptr;
    }

    if (has_depth) {
        const uint32_t raw_max = depth_format == 2   ? 0xFFFFFFFFu
                                 : depth_format == 4 ? 0xFFFFu
                                                     : 0xFFFFFFu;
        int64_t biased = static_cast<int64_t>(src_depth) + depth_bias;
        if (biased < 0) biased = 0;
        if (biased > static_cast<int64_t>(raw_max)) biased = raw_max;
        src_depth = static_cast<uint32_t>(biased);
    }
    const bool bounds_ok =
        !(depth_enable && depth_bounds_enable) ||
        ((src_depth >= depth_bounds_min) && (src_depth <= depth_bounds_max));
    const bool stencil_ok =
        !stencil_enable ||
        host_stencil_pass(stencil_func, stencil_ref, stencil_read_mask,
                          stencil_val);
    const bool depth_ok =
        !(depth_enable && has_depth) ||
        (bounds_ok && host_depth_pass(depth_func, src_depth, dst_depth));
    const bool pass = stencil_ok && depth_ok;

    if (has_stencil && stencil_enable) {
        const uint32_t op = !stencil_ok
                                ? stencil_sfail
                                : (depth_ok ? stencil_zpass : stencil_zfail);
        const uint8_t raw = host_stencil_apply(op, stencil_ref,
                                               static_cast<uint8_t>(stencil_val));
        const uint8_t merged = static_cast<uint8_t>(
            (raw & stencil_write_mask) |
            (stencil_val & ~stencil_write_mask));
        if (depth_format == 1) {
            uint32_t packed = *depth32_ptr;
            packed = (packed & 0xFFFFFFu) |
                     (static_cast<uint32_t>(merged) << 24);
            *depth32_ptr = packed;
        } else if (depth_format == 2 || depth_format == 3) {
            *stencil_ptr = merged;
        }
    }
    if (has_depth && depth_enable && depth_write && stencil_ok && depth_ok) {
        if (depth_format == 0) {
            const float d = depth_from_24(src_depth);
            std::memcpy(depth32_ptr, &d, 4);
        } else if (depth_format == 1) {
            const uint32_t packed = (*depth32_ptr & 0xFF000000u) |
                                    (src_depth & 0xFFFFFFu);
            *depth32_ptr = packed;
        } else if (depth_format == 4) {
            const uint16_t d16 = static_cast<uint16_t>(src_depth & 0xFFFFu);
            std::memcpy(depth16_ptr, &d16, 2);
        } else {
            const float d = depth_from_32(src_depth);
            std::memcpy(depth32_ptr, &d, 4);
        }
    }

    if (!pass) return false;
    for (size_t t = 0; t < colors.size(); ++t) {
        VkImage_T* color = colors[t];
        const uint32_t color_format = color_formats[t];
        const uint32_t blend_mode = blend_modes[t];
        const uint32_t write_mask = write_masks[t];
        const VkFormat vfmt =
            (view_formats && t < view_formats->size())
                ? (*view_formats)[t]
                : color->info.format;
        const uint32_t color_bpp = format_bytes_per_pixel(vfmt);
        const uint32_t row_pitch =
            (color_row_pitches && t < color_row_pitches->size() &&
             (*color_row_pitches)[t] != 0)
                ? (*color_row_pitches)[t]
                : color->row_pitch;
        uint8_t* cp = color_pixels[t] +
                      static_cast<uint64_t>(y) * row_pitch +
                      static_cast<uint64_t>(x) * color_bpp;
        if (color_format == 100 || color_format == 4) {
            const float* sf = t < color_f32.size() / 4
                                  ? color_f32.data() + 4 * t
                                  : nullptr;
            float zero_src[4] = {0, 0, 0, 0};
            uint32_t sbits[4] = {0, 0, 0, 0};
            if (sf) std::memcpy(sbits, sf, 16);
            host_apply_table_color(
                vfmt, cp, sf ? sf : zero_src, sbits, gfx,
                static_cast<uint32_t>(t), blend_mode, write_mask, nullptr);
            continue;
        }
        if (color_format == 5 || color_format == 6 ||
            (color_format >= 8 && color_format <= 33)) {
            const float* sf = t < color_f32.size() / 4
                                  ? color_f32.data() + 4 * t
                                  : nullptr;
            host_apply_ext_color(
                color_format, cp, color0[t], color1[t], sf, blend_mode,
                write_mask, gfx, static_cast<uint32_t>(t), src1_word0);
            continue;
        }
        if (is_narrow_color_attachment_format(vfmt)) {
            host_store_narrow_color(vfmt, cp, color0[t], write_mask);
            continue;
        }
        if (color_format == 4) {
            // Host-only RGBA32F attachment: replace-only (blend is rejected
            // at pipeline creation) with per-component write mask.
            const float* src = color_f32.data() + 4 * t;
            float dstf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            std::memcpy(dstf, cp, 16);
            for (int c = 0; c < 4; ++c)
                if ((write_mask >> c) & 1u) dstf[c] = src[c];
            if (write_mask) std::memcpy(cp, dstf, 16);
            continue;
        }
        const bool logic_enable = gfx && gfx->logic_op_enable;
        const bool generic_blend =
            gfx && t < gfx->blend_generic.size() && gfx->blend_generic[t] &&
            t < gfx->blend_attachments.size();
        const bool use_src1 = t == 0 && gfx &&
                              static_cast<uint32_t>(t) <
                                  gfx->blend_attachments.size();
        if (color_format == 3) {
            uint32_t d0 = 0, d1 = 0, o0 = 0, o1 = 0;
            std::memcpy(&d0, cp, 4);
            std::memcpy(&d1, cp + 4, 4);
            if (logic_enable) {
                host_logic_apply_words16(gfx->logic_op, color0[t],
                                         color1[t], d0, d1, write_mask, &o0,
                                         &o1);
            } else if (generic_blend) {
                host_blend_generic_words16(
                    color0[t], color1[t], use_src1 ? src1_word0 : 0,
                    use_src1 ? src1_word1 : 0, d0, d1,
                    gfx->blend_attachments[t], gfx->blend_constants,
                    write_mask, &o0, &o1);
            } else {
                host_blend_words16(color0[t], color1[t], d0, d1, blend_mode,
                                   write_mask, &o0, &o1);
            }
            if (write_mask & 0x3u) std::memcpy(cp, &o0, 4);
            if (write_mask & 0xCu) std::memcpy(cp + 4, &o1, 4);
            continue;
        }
        uint32_t dst_word = 0;
        std::memcpy(&dst_word, cp, 4);
        uint32_t out = 0;
        if (logic_enable) {
            out = host_logic_apply_word(color_format, gfx->logic_op,
                                        color0[t], dst_word, write_mask);
            if (write_mask) std::memcpy(cp, &out, 4);
        } else if (generic_blend) {
            if (color_format == 1) {
                out = host_blend_generic_word10(
                    color0[t], use_src1 ? src1_word0 : 0, dst_word,
                    gfx->blend_attachments[t], gfx->blend_constants,
                    write_mask);
            } else {
                host_blend_generic_word8(
                    color0[t], use_src1 ? src1_word0 : 0, dst_word,
                    gfx->blend_attachments[t], gfx->blend_constants,
                    write_mask, color_format == 2, &out);
            }
            if (write_mask) std::memcpy(cp, &out, 4);
        } else if (color_format == 1) {
            out = host_blend_word10(color0[t], dst_word, blend_mode,
                                    write_mask);
            if (write_mask) std::memcpy(cp, &out, 4);
        } else {
            out = host_blend_word8(color0[t], dst_word, blend_mode,
                                   write_mask, color_format == 2);
            if (write_mask) std::memcpy(cp, &out, 4);
        }
    }
    return true;
}

VkResult launch_graphics_kernel(VkDevice_T* device, const Cmd& cmd,
                                const VkPipeline_T* pipeline,
                                const aurora::Kernel& src,
                                uint32_t invocations, uint64_t in_base,
                                uint32_t in_stride, uint64_t out_base,
                                uint32_t out_stride, const uint8_t* push,
                                uint32_t push_bytes, std::string* error,
                                uint32_t instance_index,
                                uint64_t stats_addr,
                                uint32_t stats_mask,
                                uint32_t stats_kind,
                                uint32_t live_invocations,
                                uint32_t vertex_index_base,
                                uint32_t view_index,
                                uint32_t base_vertex,
                                uint32_t base_instance,
                                uint32_t draw_index) {
    if (invocations == 0) return VK_SUCCESS;
    aurora::Kernel kernel = src;
    kernel.protected_operation = g_protected_operation;
    kernel.pipeline_stats_addr = stats_addr;
    kernel.pipeline_stats_mask = stats_mask;
    kernel.pipeline_stats_kind = stats_kind;
    const uint32_t block = kernel.launch.block[0] ? kernel.launch.block[0] : 64;
    kernel.launch.block[0] = block;
    kernel.launch.block[1] = 1;
    kernel.launch.block[2] = 1;
    kernel.launch.grid[0] = (invocations + block - 1) / block;
    kernel.launch.grid[1] = 1;
    kernel.launch.grid[2] = 1;
    kernel.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    auto put_u32 = [&](uint32_t off, uint32_t v) {
        std::memcpy(kernel.constants.data() + off, &v, 4);
    };
    auto put_u64 = [&](uint32_t off, uint64_t v) {
        std::memcpy(kernel.constants.data() + off, &v, 8);
    };
    put_u64(aurora::abi::GRAPHICS_IN_BASE, in_base);
    put_u32(aurora::abi::GRAPHICS_IN_STRIDE, in_stride);
    put_u64(aurora::abi::GRAPHICS_OUT_BASE, out_base);
    put_u32(aurora::abi::GRAPHICS_OUT_STRIDE, out_stride);
    put_u32(aurora::abi::GRAPHICS_INSTANCE_INDEX, instance_index);
    put_u32(aurora::abi::GRAPHICS_INVOCATION_COUNT,
            live_invocations ? live_invocations : invocations);
    put_u32(aurora::abi::GRAPHICS_VERTEX_INDEX_BASE, vertex_index_base);
    put_u32(aurora::abi::GRAPHICS_VIEW_INDEX, view_index);
    put_u32(aurora::abi::GRAPHICS_BASE_VERTEX, base_vertex);
    put_u32(aurora::abi::GRAPHICS_BASE_INSTANCE, base_instance);
    put_u32(aurora::abi::GRAPHICS_DRAW_INDEX, draw_index);
    if (push && push_bytes) {
        if (push_bytes > aurora::abi::PUSH_CONSTANT_MAX_BYTES)
            push_bytes = aurora::abi::PUSH_CONSTANT_MAX_BYTES;
        std::memcpy(kernel.constants.data() + aurora::abi::PUSH_CONSTANT, push,
                    push_bytes);
    }
    VkResult fill = fill_pipeline_descriptors(device, cmd, pipeline,
                                              &kernel.constants, error);
    if (fill != VK_SUCCESS) return fill;
    aurora::DispatchResult r =
        device->backend->dispatch(kernel, device->memory);
    if (!r.ok) {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "graphics stage AISA %s at pc=0x%x (workgroup %u, warp "
                      "%u, lane %u): %s",
                      aurora::fault_name(r.fault.code), r.fault.pc,
                      r.fault.workgroup, r.fault.warp, r.fault.lane,
                      r.fault.message.c_str());
        *error = buf;
        return VK_ERROR_DEVICE_LOST;
    }
    return VK_SUCCESS;
}


}  // namespace aurora_icd
