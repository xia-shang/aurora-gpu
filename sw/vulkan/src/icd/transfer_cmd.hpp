// Transfer-command execution extracted from execute_command_buffer so the
// same path runs for primary command buffers and non-rendering secondary
// command buffers (Vulkan transfer commands are legal in secondary command
// buffers outside a render pass).  Included inside icd.cpp's anonymous
// namespace after all transfer helpers are defined.
#pragma once

VkResult execute_transfer_command(VkDevice_T* device, const Cmd& c,
                                  std::string* error) {
    auto gpu_start = []() -> uint64_t {
        return aurora::trace::enabled() ? aurora::trace::now_ns() : 0;
    };
    auto gpu_event = [](const char* name, uint64_t start,
                        const aurora::trace::Args& args) {
        if (!aurora::trace::enabled()) return;
        aurora::trace::event(name, "gpu", start,
                             aurora::trace::now_ns() - start,
                             aurora::trace::kGpuPid, aurora::trace::kGpuTid,
                             args);
    };
    switch (c.kind) {
        case Cmd::Kind::CopyBuffer: {
            const uint64_t start = gpu_start();
            if (!c.src || !c.dst || !is_obj(&c.src->h, ObjType::Buffer) ||
                !is_obj(&c.dst->h, ObjType::Buffer)) {
                *error = "vkCmdCopyBuffer uses an invalid buffer";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!c.src->bound || !c.dst->bound) {
                *error = "vkCmdCopyBuffer buffer is not bound to memory";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            std::vector<uint8_t> tmp(c.size);
            std::string err;
            if (!device->memory.read(c.src->device_address + c.src_offset,
                                     tmp.data(), c.size, &err) ||
                !device->memory.write(c.dst->device_address + c.dst_offset,
                                      tmp.data(), c.size, &err)) {
                *error = "vkCmdCopyBuffer: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            gpu_event("CopyBuffer", start,
                      aurora::trace::Args().u64("size", c.size));
            return VK_SUCCESS;
        }
        case Cmd::Kind::FillBuffer: {
            const uint64_t start = gpu_start();
            if (!c.dst || !c.dst->bound) {
                *error = "vkCmdFillBuffer destination is not bound";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            std::vector<uint8_t> pattern(c.size);
            for (uint64_t i = 0; i + 4 <= c.size; i += 4)
                std::memcpy(pattern.data() + i, &c.fill, 4);
            std::string err;
            if (!device->memory.write(c.dst->device_address + c.dst_offset,
                                      pattern.data(), c.size, &err)) {
                *error = "vkCmdFillBuffer: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            gpu_event("FillBuffer", start,
                      aurora::trace::Args().u64("size", c.size));
            return VK_SUCCESS;
        }
        case Cmd::Kind::UpdateBuffer: {
            const uint64_t start = gpu_start();
            if (!c.dst || !c.dst->bound) {
                *error = "vkCmdUpdateBuffer destination is not bound";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            std::string err;
            if (!device->memory.write(c.dst->device_address + c.update_offset,
                                      c.update_data.data(),
                                      c.update_data.size(), &err)) {
                *error = "vkCmdUpdateBuffer: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            gpu_event("UpdateBuffer", start,
                      aurora::trace::Args().u64("size",
                                                c.update_data.size()));
            return VK_SUCCESS;
        }
        case Cmd::Kind::ClearColorImage: {
            if (!c.image || !is_obj(&c.image->h, ObjType::Image) ||
                !c.image->bound) {
                *error = "vkCmdClearColorImage: image is not bound";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!is_clearable_color_format(c.image->info.format)) {
                *error = "vkCmdClearColorImage: format " +
                         std::to_string(static_cast<int>(
                             c.image->info.format)) +
                         " is not a supported clear colour format";
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            VkResult r;
            const VkRect2D full_rect{
                {0, 0},
                {c.image->info.extent.width,
                 c.image->info.extent.height}};
            if (device->backend->rtl_graphics() &&
                is_color_attachment_format(c.image->info.format)) {
                r = execute_rtl_clear_color(device, c.image, c.clear_color,
                                            error, c.clear_layer,
                                            VK_FORMAT_UNDEFINED, nullptr,
                                            c.clear_mip);
            } else {
                r = execute_clear_color_rect(device, c.image, c.clear_color,
                                             full_rect, error, c.clear_layer,
                                             VK_FORMAT_UNDEFINED, nullptr,
                                             c.clear_mip);
            }
            if (r != VK_SUCCESS) return r;
            c.image->layout = c.image_layout;
            return VK_SUCCESS;
        }
        case Cmd::Kind::ClearDepthStencilImage: {
            if (!c.image || !is_obj(&c.image->h, ObjType::Image) ||
                !c.image->bound) {
                *error = "vkCmdClearDepthStencilImage: image is not bound";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!is_depth_image_format(c.image->info.format)) {
                *error = "vkCmdClearDepthStencilImage: image is not a "
                         "depth image";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const bool clear_depth =
                (c.clear_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                format_has_depth_aspect(c.image->info.format);
            const bool clear_stencil =
                (c.clear_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                format_has_stencil_aspect(c.image->info.format);
            VkResult r;
            const VkRect2D full_rect{
                {0, 0},
                {c.image->info.extent.width,
                 c.image->info.extent.height}};
            if (device->backend->rtl_graphics()) {
                r = execute_rtl_clear_depth(
                    device, c.image, c.depth_clear.depthStencil.depth,
                    c.depth_clear.depthStencil.stencil, clear_depth,
                    clear_stencil, error, c.clear_layer,
                    VK_FORMAT_UNDEFINED, nullptr, c.clear_mip);
            } else {
                r = execute_clear_depth_rect(
                    device, c.image, c.depth_clear.depthStencil.depth,
                    c.depth_clear.depthStencil.stencil, clear_depth,
                    clear_stencil, full_rect, error, c.clear_layer,
                    VK_FORMAT_UNDEFINED, nullptr, c.clear_mip);
            }
            if (r != VK_SUCCESS) return r;
            c.image->layout = c.image_layout;
            return VK_SUCCESS;
        }
        case Cmd::Kind::CopyImage: {
            const uint64_t start = gpu_start();
            VkImage_T* src = c.copy_src_image;
            VkImage_T* dst = c.copy_dst_image;
            if (!src || !dst || !is_obj(&src->h, ObjType::Image) ||
                !is_obj(&dst->h, ObjType::Image)) {
                *error = "copy image: invalid source/destination image";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            for (const ImageCopyRegion& r : c.image_copy_regions) {
                VkResult rv =
                    execute_copy_image_region2(device, src, dst, r, error);
                if (rv != VK_SUCCESS) return rv;
            }
            src->layout = c.copy_src_layout;
            dst->layout = c.copy_dst_layout;
            gpu_event("CopyImage", start,
                      aurora::trace::Args().num(
                          "regions",
                          static_cast<int64_t>(c.image_copy_regions.size())));
            return VK_SUCCESS;
        }
        case Cmd::Kind::BlitImage: {
            const uint64_t start = gpu_start();
            VkImage_T* src = c.copy_src_image;
            VkImage_T* dst = c.copy_dst_image;
            if (!src || !dst || !is_obj(&src->h, ObjType::Image) ||
                !is_obj(&dst->h, ObjType::Image)) {
                *error = "blit image: invalid source/destination image";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            for (const ImageBlitRegion& r : c.blit_regions) {
                VkResult rv = execute_blit_image_region(
                    device, src, dst, r, c.blit_filter, error);
                if (rv != VK_SUCCESS) return rv;
            }
            src->layout = c.copy_src_layout;
            dst->layout = c.copy_dst_layout;
            gpu_event("BlitImage", start,
                      aurora::trace::Args()
                          .num("regions",
                               static_cast<int64_t>(c.blit_regions.size()))
                          .num("filter", static_cast<int64_t>(c.blit_filter)));
            return VK_SUCCESS;
        }
        case Cmd::Kind::ResolveImage: {
            VkImage_T* src = c.resolve_src;
            VkImage_T* dst = c.resolve_dst;
            if (!src || !dst || !is_obj(&src->h, ObjType::Image) ||
                !is_obj(&dst->h, ObjType::Image)) {
                *error = "vkCmdResolveImage: invalid source/destination "
                         "image";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkResult r;
            if (device->backend->rtl_graphics()) {
                r = execute_rtl_resolve_color_regions(
                    device, src, dst, c.resolve_regions, error);
            } else {
                r = execute_resolve_color_regions(
                    device, src, dst, c.resolve_regions, error);
            }
            if (r != VK_SUCCESS) return r;
            src->layout = c.copy_src_layout;
            dst->layout = c.copy_dst_layout;
            return VK_SUCCESS;
        }
        case Cmd::Kind::CopyImageToBuffer:
        case Cmd::Kind::CopyBufferToImage: {
            if (!c.image || !is_obj(&c.image->h, ObjType::Image) ||
                !c.image->bound || !c.image_buffer ||
                !is_obj(&c.image_buffer->h, ObjType::Buffer) ||
                !c.image_buffer->bound) {
                *error = "image copy: invalid or unbound image/buffer";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const bool to_buffer = c.kind == Cmd::Kind::CopyImageToBuffer;
            for (const VkBufferImageCopy& region : c.regions) {
                VkResult r = execute_copy_image_region(
                    device, c.image, c.image_buffer, region, to_buffer, error);
                if (r != VK_SUCCESS) return r;
            }
            c.image->layout = c.image_layout;
            return VK_SUCCESS;
        }
        default:
            *error = "execute_transfer_command called for a non-transfer "
                     "command";
            return VK_ERROR_INITIALIZATION_FAILED;
    }
}
