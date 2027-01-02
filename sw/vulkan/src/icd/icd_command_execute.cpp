// Command buffer execution (sync validation, dispatch of recorded commands).
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

namespace aurora_icd {

// Vulkan queue-family ownership transfer rules: a barrier transfers
// ownership only when src and dst differ and at least one is not
// VK_QUEUE_FAMILY_IGNORED.  Equal non-ignored indices (including 0 == 0)
// are treated as a same-family no-op, not a transfer.
bool queue_family_ownership_transfer(uint32_t src, uint32_t dst) {
    return src != dst &&
           (src != VK_QUEUE_FAMILY_IGNORED ||
            dst != VK_QUEUE_FAMILY_IGNORED);
}

// Stages/accesses available in the bounded graphics/compute/transfer subset.
// Unknown bits and feature-gated stages without an implementation (geometry,
// tessellation, mesh/ray tracing, video, ...) fail loudly instead of being
// silently ignored.
VkPipelineStageFlags2 supported_sync2_stage_mask(const VkDevice_T* device) {
    VkPipelineStageFlags2 mask =
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
        VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
        VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT |
        VK_PIPELINE_STAGE_2_HOST_BIT |
        VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
        VK_PIPELINE_STAGE_2_COPY_BIT |
        VK_PIPELINE_STAGE_2_RESOLVE_BIT |
        VK_PIPELINE_STAGE_2_BLIT_BIT |
        VK_PIPELINE_STAGE_2_CLEAR_BIT |
        VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
        VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
    if (device && device->conditional_rendering)
        mask |= VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
    return mask;
}

VkAccessFlags2 supported_sync2_access_mask(const VkDevice_T* device) {
    VkAccessFlags2 mask =
        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
        VK_ACCESS_2_INDEX_READ_BIT |
        VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
        VK_ACCESS_2_UNIFORM_READ_BIT |
        VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
        VK_ACCESS_2_SHADER_READ_BIT |
        VK_ACCESS_2_SHADER_WRITE_BIT |
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_TRANSFER_READ_BIT |
        VK_ACCESS_2_TRANSFER_WRITE_BIT |
        VK_ACCESS_2_HOST_READ_BIT |
        VK_ACCESS_2_HOST_WRITE_BIT |
        VK_ACCESS_2_MEMORY_READ_BIT |
        VK_ACCESS_2_MEMORY_WRITE_BIT |
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    if (device && device->conditional_rendering)
        mask |= VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT;
    return mask;
}

bool validate_sync2_stage_mask(const VkDevice_T* device,
                               VkPipelineStageFlags2 mask,
                               const char* api, const char* field) {
    const VkPipelineStageFlags2 supported = supported_sync2_stage_mask(device);
    if ((mask & ~supported) != 0) {
        ICD_ERROR("%s: %s 0x%llx contains unsupported stage bits 0x%llx",
                  api, field, static_cast<unsigned long long>(mask),
                  static_cast<unsigned long long>(mask & ~supported));
        return false;
    }
    return true;
}

bool validate_sync2_access_mask(const VkDevice_T* device,
                                VkAccessFlags2 mask, const char* api,
                                const char* field) {
    const VkAccessFlags2 supported = supported_sync2_access_mask(device);
    if ((mask & ~supported) != 0) {
        ICD_ERROR("%s: %s 0x%llx contains unsupported access bits 0x%llx",
                  api, field, static_cast<unsigned long long>(mask),
                  static_cast<unsigned long long>(mask & ~supported));
        return false;
    }
    return true;
}

bool sync2_access_supported_by_stage(VkAccessFlags2 access,
                                     VkPipelineStageFlags2 stage) {
    const VkPipelineStageFlags2 shader =
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const VkPipelineStageFlags2 transfer_read =
        VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT |
        VK_PIPELINE_STAGE_2_RESOLVE_BIT |
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    const VkPipelineStageFlags2 transfer_write = transfer_read |
        VK_PIPELINE_STAGE_2_CLEAR_BIT;
    auto any = [&](VkPipelineStageFlags2 bits) {
        return (stage & bits) != 0;
    };
    if ((access & VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT) &&
        !any(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
             VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
        return false;
    if ((access & VK_ACCESS_2_INDEX_READ_BIT) &&
        !any(VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
             VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
             VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
        return false;
    if ((access & VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT) &&
        !any(VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
             VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
             VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
        return false;
    if ((access & VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT) &&
        !any(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
             VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
        return false;
    if ((access & (VK_ACCESS_2_UNIFORM_READ_BIT |
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                   VK_ACCESS_2_SHADER_READ_BIT |
                   VK_ACCESS_2_SHADER_WRITE_BIT)) &&
        !any(shader | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
        return false;
    if ((access & (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT)) &&
        !any(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
             VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
        return false;
    if ((access & (VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)) &&
        !any(VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
             VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
             VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
        return false;
    if ((access & VK_ACCESS_2_TRANSFER_READ_BIT) && !any(transfer_read))
        return false;
    if ((access & VK_ACCESS_2_TRANSFER_WRITE_BIT) && !any(transfer_write))
        return false;
    // ACCESS_2_HOST_READ/WRITE is synchronized by either the explicit HOST
    // stage or the ALL_COMMANDS shorthand (which includes every command and
    // host-synchronization scope in the legacy barrier contract).
    if ((access & (VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT)) &&
        !any(VK_PIPELINE_STAGE_2_HOST_BIT |
             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
        return false;
    if ((access & VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT) &&
        !any(VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
             VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
        return false;
    // VK_ACCESS_2_MEMORY_READ_BIT / WRITE_BIT and NONE have no stage/access
    // constraint in the Vulkan 1.3 table.
    return true;
}

bool validate_sync2_barrier_pair(const VkDevice_T* device,
                                 VkPipelineStageFlags2 src_stage,
                                 VkAccessFlags2 src_access,
                                 VkPipelineStageFlags2 dst_stage,
                                 VkAccessFlags2 dst_access,
                                 const char* api, const char* which) {
    if (!validate_sync2_stage_mask(device, src_stage, api, which))
        return false;
    if (!validate_sync2_access_mask(device, src_access, api, which))
        return false;
    if (!validate_sync2_stage_mask(device, dst_stage, api, which))
        return false;
    if (!validate_sync2_access_mask(device, dst_access, api, which))
        return false;
    if (!sync2_access_supported_by_stage(src_access, src_stage)) {
        ICD_ERROR("%s: %s source access mask 0x%llx is not supported by "
                  "source stage mask 0x%llx",
                  api, which, static_cast<unsigned long long>(src_access),
                  static_cast<unsigned long long>(src_stage));
        return false;
    }
    if (!sync2_access_supported_by_stage(dst_access, dst_stage)) {
        ICD_ERROR("%s: %s destination access mask 0x%llx is not supported by "
                  "destination stage mask 0x%llx",
                  api, which, static_cast<unsigned long long>(dst_access),
                  static_cast<unsigned long long>(dst_stage));
        return false;
    }
    return true;
}

bool validate_buffer_barrier_range(VkBuffer_T* buf, VkDeviceSize offset,
                                   VkDeviceSize size, const char* api,
                                   const char* which) {
    if (!buf || !is_obj(&buf->h, ObjType::Buffer)) {
        ICD_ERROR("%s: %s uses an invalid buffer", api, which);
        return false;
    }
    if (!buf->bound) {
        ICD_ERROR("%s: %s buffer is not bound to device memory", api, which);
        return false;
    }
    if (offset >= buf->size) {
        ICD_ERROR("%s: %s offset %llu must be less than buffer size %llu",
                  api, which, static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(buf->size));
        return false;
    }
    if (size != VK_WHOLE_SIZE) {
        if (size == 0) {
            ICD_ERROR("%s: %s size must be greater than 0 or VK_WHOLE_SIZE",
                      api, which);
            return false;
        }
        if (size > buf->size - offset) {
            ICD_ERROR("%s: %s range [%llu, %llu) exceeds buffer size %llu",
                      api, which, static_cast<unsigned long long>(offset),
                      static_cast<unsigned long long>(offset + size),
                      static_cast<unsigned long long>(buf->size));
            return false;
        }
    }
    return true;
}

bool validate_image_barrier_layout_and_range(
    VkCommandBuffer_T* cb, VkImage_T* img, VkImageLayout old_layout,
    VkImageLayout new_layout, const VkImageSubresourceRange& r,
    uint32_t src_qf, uint32_t dst_qf, VkPipelineStageFlags2 src_stage,
    VkPipelineStageFlags2 dst_stage, bool inside_render_pass,
    const char* api, const char* which) {
    if (!img || !is_obj(&img->h, ObjType::Image) ||
        (cb && img->device != cb->device)) {
        ICD_ERROR("%s: %s uses an invalid image", api, which);
        return false;
    }
    if (queue_family_ownership_transfer(src_qf, dst_qf)) {
        ICD_ERROR("%s: queue family ownership transfers are not supported",
                  api);
        return false;
    }
    if (new_layout == VK_IMAGE_LAYOUT_UNDEFINED ||
        new_layout == VK_IMAGE_LAYOUT_PREINITIALIZED) {
        ICD_ERROR("%s: %s newLayout must not be UNDEFINED or PREINITIALIZED",
                  api, which);
        return false;
    }
    const bool depth_image = image_uses_depth_aspect(img);
    // D16_UNORM transfer/sampled shadow images are legacy COLOR-aspect images
    // but also accept the Vulkan DEPTH aspect for transfer/copy/blit/clear
    // operations (the storage and mip layout are identical).
    const bool d16_dual =
        img->info.format == VK_FORMAT_D16_UNORM && !depth_image;
    // Plain storage-only images keep the storage/transfer layout subset
    // (e.g. SHADER_READ_ONLY_OPTIMAL stays invalid).  Extended-usage mutable
    // images may expose compatible colour/sampled views, so they use the
    // general colour-aspect layout subset below.
    const bool storage_only =
        is_storage_only_format(img->info.format) &&
        !is_integer_sampled_format(img->info.format) &&
        (img->info.flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) == 0;
    const bool separate_ds =
        cb && reinterpret_cast<VkDevice_T*>(cb->device)
                  ->separate_depth_stencil_layouts;
    const bool color_layouts_ok =
        (is_supported_color_layout(old_layout) ||
         old_layout == VK_IMAGE_LAYOUT_PREINITIALIZED) &&
        is_supported_color_layout(new_layout);
    const bool depth_layouts_ok =
        is_supported_depth_transfer_layout(old_layout, separate_ds) &&
        is_supported_depth_transfer_layout(new_layout, separate_ds);
    const bool layouts_ok = storage_only
        ? (is_storage_image_layout(old_layout) &&
           is_storage_image_layout(new_layout))
        : (depth_image ? depth_layouts_ok
                       : ((d16_dual ? (color_layouts_ok || depth_layouts_ok)
                                    : color_layouts_ok)));
    if (!layouts_ok) {
        ICD_ERROR("%s: %s image layout transition %d -> %d is outside the "
                  "supported graphics/transfer subset",
                  api, which, static_cast<int>(old_layout),
                  static_cast<int>(new_layout));
        return false;
    }
    if (inside_render_pass && old_layout != new_layout) {
        ICD_ERROR("%s: %s inside a render pass must keep oldLayout == "
                  "newLayout", api, which);
        return false;
    }
    const VkImageAspectFlags allowed_aspect = image_allowed_aspect_mask(img);
    const uint32_t mips = img->info.mipLevels ? img->info.mipLevels : 1;
    const uint32_t layers = image_array_layers(img);
    const uint32_t mip_count =
        r.levelCount == VK_REMAINING_MIP_LEVELS
            ? (r.baseMipLevel < mips ? mips - r.baseMipLevel : 0u)
            : r.levelCount;
    const uint32_t layer_count =
        r.layerCount == VK_REMAINING_ARRAY_LAYERS
            ? (r.baseArrayLayer < layers ? layers - r.baseArrayLayer : 0u)
            : r.layerCount;
    if (r.aspectMask == 0 || (r.aspectMask & ~allowed_aspect) != 0 ||
        r.baseMipLevel >= mips || mip_count == 0 ||
        mip_count > mips - r.baseMipLevel ||
        r.baseArrayLayer >= layers || layer_count == 0 ||
        layer_count > layers - r.baseArrayLayer) {
        ICD_ERROR("%s: %s image barrier has an invalid subresource range "
                  "(base mip %u, %u mip(s) of %u; base layer %u, %u layer(s) "
                  "of %u)",
                  api, which, r.baseMipLevel, mip_count, mips,
                  r.baseArrayLayer, layer_count, layers);
        return false;
    }
    if (depth_image &&
        (!depth_layout_valid_for_aspects(old_layout, r.aspectMask,
                                         separate_ds) ||
         !depth_layout_valid_for_aspects(new_layout, r.aspectMask,
                                         separate_ds))) {
        ICD_ERROR("%s: %s depth/stencil layouts %d -> %d are not valid for "
                  "aspect mask 0x%x",
                  api, which, static_cast<int>(old_layout),
                  static_cast<int>(new_layout),
                  static_cast<unsigned>(r.aspectMask));
        return false;
    }
    if (d16_dual && r.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT) {
        if ((r.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0 ||
            !depth_layout_valid_for_aspects(old_layout, r.aspectMask,
                                            separate_ds) ||
            !depth_layout_valid_for_aspects(new_layout, r.aspectMask,
                                            separate_ds)) {
            ICD_ERROR("%s: %s D16_UNORM depth layouts %d -> %d are not valid "
                      "for aspect mask 0x%x",
                      api, which, static_cast<int>(old_layout),
                      static_cast<int>(new_layout),
                      static_cast<unsigned>(r.aspectMask));
            return false;
        }
    }
    if (img->has_separate_stencil_usage &&
        (old_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
         new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
        const VkImageUsageFlags read_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        if (r.aspectMask != VK_IMAGE_ASPECT_STENCIL_BIT &&
            (img->info.usage & read_usage) == 0) {
            ICD_ERROR("%s: %s SHADER_READ_ONLY_OPTIMAL layout requires "
                      "SAMPLED or INPUT_ATTACHMENT image usage "
                      "(VUID-VkImageMemoryBarrier-oldLayout-01211)",
                      api, which);
            return false;
        }
        if ((r.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
            (img->stencil_usage & read_usage) == 0) {
            ICD_ERROR("%s: %s SHADER_READ_ONLY_OPTIMAL layout with a stencil "
                      "aspect requires SAMPLED or INPUT_ATTACHMENT in the "
                      "separate stencil usage "
                      "(VUID-VkImageMemoryBarrier-oldLayout-12565)",
                      api, which);
            return false;
        }
    }
    return true;
}

bool validate_sync2_dependency_info(
    const VkDevice_T* device, VkCommandBuffer_T* cb,
    const VkDependencyInfo* dep, const char* api, const char* where,
    VkDependencyFlags allowed_flags, bool forbid_src_host,
    bool forbid_dst_host, bool inside_render_pass,
    bool forbid_buffer_barriers_inside_pass, DependencySnapshot* snapshot,
    std::vector<Cmd::ImageLayoutTransition>* transitions) {
    if (!dep || dep->sType != VK_STRUCTURE_TYPE_DEPENDENCY_INFO) {
        ICD_ERROR("%s: %s null or bad sType VkDependencyInfo", api, where);
        return false;
    }
    if (dep->pNext) {
        ICD_ERROR("%s: %s VkDependencyInfo pNext chain is not supported",
                  api, where);
        return false;
    }
    if ((dep->dependencyFlags & ~allowed_flags) != 0) {
        ICD_ERROR("%s: %s unsupported dependencyFlags 0x%x (allowed 0x%x)",
                  api, where, static_cast<unsigned>(dep->dependencyFlags),
                  static_cast<unsigned>(allowed_flags));
        return false;
    }
    if (dep->memoryBarrierCount > 0 && !dep->pMemoryBarriers) {
        ICD_ERROR("%s: %s null memory barrier array", api, where);
        return false;
    }
    if (dep->bufferMemoryBarrierCount > 0 &&
        !dep->pBufferMemoryBarriers) {
        ICD_ERROR("%s: %s null buffer barrier array", api, where);
        return false;
    }
    if (dep->imageMemoryBarrierCount > 0 &&
        !dep->pImageMemoryBarriers) {
        ICD_ERROR("%s: %s null image barrier array", api, where);
        return false;
    }
    if (inside_render_pass && forbid_buffer_barriers_inside_pass &&
        dep->bufferMemoryBarrierCount > 0) {
        ICD_ERROR("%s: %s buffer memory barriers are not allowed inside a "
                  "render pass", api, where);
        return false;
    }
    DependencySnapshot snap;
    snap.flags = dep->dependencyFlags;
    for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
        const VkMemoryBarrier2& mb = dep->pMemoryBarriers[i];
        char which[64];
        std::snprintf(which, sizeof which, "%s memoryBarrier[%u]", where, i);
        if (mb.sType != VK_STRUCTURE_TYPE_MEMORY_BARRIER_2) {
            ICD_ERROR("%s: %s has bad sType", api, which);
            return false;
        }
        if (mb.pNext) {
            ICD_ERROR("%s: %s pNext chain is not supported", api, which);
            return false;
        }
        if (forbid_src_host &&
            (mb.srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT)) {
            ICD_ERROR("%s: %s srcStageMask must not include HOST", api,
                      which);
            return false;
        }
        if (forbid_dst_host &&
            (mb.dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT)) {
            ICD_ERROR("%s: %s dstStageMask must not include HOST", api,
                      which);
            return false;
        }
        if (!validate_sync2_barrier_pair(
                device, mb.srcStageMask, mb.srcAccessMask, mb.dstStageMask,
                mb.dstAccessMask, api, which))
            return false;
        snap.memory.push_back(
            {mb.srcStageMask, mb.srcAccessMask, mb.dstStageMask,
             mb.dstAccessMask});
    }
    for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
        const VkBufferMemoryBarrier2& bb = dep->pBufferMemoryBarriers[i];
        char which[64];
        std::snprintf(which, sizeof which, "%s bufferBarrier[%u]", where, i);
        if (bb.sType != VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2) {
            ICD_ERROR("%s: %s has bad sType", api, which);
            return false;
        }
        if (bb.pNext) {
            ICD_ERROR("%s: %s pNext chain is not supported", api, which);
            return false;
        }
        if (forbid_src_host &&
            (bb.srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT)) {
            ICD_ERROR("%s: %s srcStageMask must not include HOST", api,
                      which);
            return false;
        }
        if (forbid_dst_host &&
            (bb.dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT)) {
            ICD_ERROR("%s: %s dstStageMask must not include HOST", api,
                      which);
            return false;
        }
        if (!validate_sync2_barrier_pair(
                device, bb.srcStageMask, bb.srcAccessMask, bb.dstStageMask,
                bb.dstAccessMask, api, which))
            return false;
        if (queue_family_ownership_transfer(bb.srcQueueFamilyIndex,
                                            bb.dstQueueFamilyIndex)) {
            ICD_ERROR("%s: queue family ownership transfers are not "
                      "supported",
                      api);
            return false;
        }
        VkBuffer_T* buf = reinterpret_cast<VkBuffer_T*>(bb.buffer);
        if (!validate_buffer_barrier_range(buf, bb.offset, bb.size, api,
                                           which))
            return false;
        BufferBarrierSnapshot bs;
        bs.src_stage = bb.srcStageMask;
        bs.src_access = bb.srcAccessMask;
        bs.dst_stage = bb.dstStageMask;
        bs.dst_access = bb.dstAccessMask;
        bs.src_qf = bb.srcQueueFamilyIndex;
        bs.dst_qf = bb.dstQueueFamilyIndex;
        bs.buffer = reinterpret_cast<uint64_t>(bb.buffer);
        bs.offset = bb.offset;
        bs.size = bb.size;
        snap.buffers.push_back(bs);
    }
    for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
        const VkImageMemoryBarrier2& ib = dep->pImageMemoryBarriers[i];
        char which[64];
        std::snprintf(which, sizeof which, "%s imageBarrier[%u]", where, i);
        if (ib.sType != VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2) {
            ICD_ERROR("%s: %s has bad sType", api, which);
            return false;
        }
        if (ib.pNext) {
            ICD_ERROR("%s: %s pNext chain is not supported", api, which);
            return false;
        }
        if (forbid_src_host &&
            (ib.srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT)) {
            ICD_ERROR("%s: %s srcStageMask must not include HOST", api,
                      which);
            return false;
        }
        if (forbid_dst_host &&
            (ib.dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT)) {
            ICD_ERROR("%s: %s dstStageMask must not include HOST", api,
                      which);
            return false;
        }
        if (!validate_sync2_barrier_pair(
                device, ib.srcStageMask, ib.srcAccessMask, ib.dstStageMask,
                ib.dstAccessMask, api, which))
            return false;
        VkImage_T* img = reinterpret_cast<VkImage_T*>(ib.image);
        if (!validate_image_barrier_layout_and_range(
                cb, img, ib.oldLayout, ib.newLayout, ib.subresourceRange,
                ib.srcQueueFamilyIndex, ib.dstQueueFamilyIndex,
                ib.srcStageMask, ib.dstStageMask, inside_render_pass, api,
                which))
            return false;
        ImageBarrierSnapshot is;
        is.src_stage = ib.srcStageMask;
        is.src_access = ib.srcAccessMask;
        is.dst_stage = ib.dstStageMask;
        is.dst_access = ib.dstAccessMask;
        is.src_qf = ib.srcQueueFamilyIndex;
        is.dst_qf = ib.dstQueueFamilyIndex;
        is.old_layout = ib.oldLayout;
        is.new_layout = ib.newLayout;
        is.image = reinterpret_cast<uint64_t>(ib.image);
        is.range = ib.subresourceRange;
        snap.images.push_back(is);
        if (transitions)
            transitions->push_back({img, ib.newLayout});
    }
    if (snapshot) *snapshot = std::move(snap);
    return true;
}

bool validate_legacy_barriers(
    const VkDevice_T* device, VkCommandBuffer_T* cb,
    VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
    uint32_t memory_count, const VkMemoryBarrier* memory,
    uint32_t buffer_count, const VkBufferMemoryBarrier* buffers,
    uint32_t image_count, const VkImageMemoryBarrier* images,
    const char* api, bool inside_render_pass, bool forbid_src_host,
    bool forbid_buffer_barriers_inside_pass,
    std::vector<Cmd::ImageLayoutTransition>* transitions) {
    if (!validate_sync2_stage_mask(device,
                                   static_cast<VkPipelineStageFlags2>(
                                       src_stage),
                                   api, "srcStageMask"))
        return false;
    if (!validate_sync2_stage_mask(device,
                                   static_cast<VkPipelineStageFlags2>(
                                       dst_stage),
                                   api, "dstStageMask"))
        return false;
    if (!device->synchronization2 && (src_stage == 0 || dst_stage == 0)) {
        ICD_ERROR("%s: zero src/dstStageMask requires the synchronization2 "
                  "feature", api);
        return false;
    }
    if (memory_count > 0 && !memory) {
        ICD_ERROR("%s: null memory barrier array", api);
        return false;
    }
    if (buffer_count > 0 && !buffers) {
        ICD_ERROR("%s: null buffer barrier array", api);
        return false;
    }
    if (image_count > 0 && !images) {
        ICD_ERROR("%s: null image barrier array", api);
        return false;
    }
    if (inside_render_pass && forbid_buffer_barriers_inside_pass &&
        buffer_count > 0) {
        ICD_ERROR("%s: buffer memory barriers are not allowed inside a "
                  "render pass", api);
        return false;
    }
    for (uint32_t i = 0; i < memory_count; ++i) {
        const VkMemoryBarrier& mb = memory[i];
        char which[64];
        std::snprintf(which, sizeof which, "memoryBarrier[%u]", i);
        if (mb.sType != VK_STRUCTURE_TYPE_MEMORY_BARRIER) {
            ICD_ERROR("%s: %s has bad sType", api, which);
            return false;
        }
        if (mb.pNext) {
            ICD_ERROR("%s: %s pNext chain is not supported", api, which);
            return false;
        }
        if (forbid_src_host &&
            (src_stage & VK_PIPELINE_STAGE_HOST_BIT)) {
            ICD_ERROR("%s: %s srcStageMask must not include HOST", api,
                      which);
            return false;
        }
        if (!validate_sync2_barrier_pair(
                device, static_cast<VkPipelineStageFlags2>(src_stage),
                static_cast<VkAccessFlags2>(mb.srcAccessMask),
                static_cast<VkPipelineStageFlags2>(dst_stage),
                static_cast<VkAccessFlags2>(mb.dstAccessMask), api, which))
            return false;
    }
    for (uint32_t i = 0; i < buffer_count; ++i) {
        const VkBufferMemoryBarrier& bb = buffers[i];
        char which[64];
        std::snprintf(which, sizeof which, "bufferBarrier[%u]", i);
        if (bb.sType != VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER) {
            ICD_ERROR("%s: %s has bad sType", api, which);
            return false;
        }
        if (bb.pNext) {
            ICD_ERROR("%s: %s pNext chain is not supported", api, which);
            return false;
        }
        if (forbid_src_host &&
            (src_stage & VK_PIPELINE_STAGE_HOST_BIT)) {
            ICD_ERROR("%s: %s srcStageMask must not include HOST", api,
                      which);
            return false;
        }
        if (!validate_sync2_barrier_pair(
                device, static_cast<VkPipelineStageFlags2>(src_stage),
                static_cast<VkAccessFlags2>(bb.srcAccessMask),
                static_cast<VkPipelineStageFlags2>(dst_stage),
                static_cast<VkAccessFlags2>(bb.dstAccessMask), api, which))
            return false;
        if (queue_family_ownership_transfer(bb.srcQueueFamilyIndex,
                                            bb.dstQueueFamilyIndex)) {
            ICD_ERROR("%s: queue family ownership transfers are not "
                      "supported",
                      api);
            return false;
        }
        VkBuffer_T* buf = reinterpret_cast<VkBuffer_T*>(bb.buffer);
        if (!validate_buffer_barrier_range(buf, bb.offset, bb.size, api,
                                           which))
            return false;
    }
    for (uint32_t i = 0; i < image_count; ++i) {
        const VkImageMemoryBarrier& ib = images[i];
        char which[64];
        std::snprintf(which, sizeof which, "imageBarrier[%u]", i);
        if (ib.sType != VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER) {
            ICD_ERROR("%s: %s has bad sType", api, which);
            return false;
        }
        if (ib.pNext) {
            ICD_ERROR("%s: %s pNext chain is not supported", api, which);
            return false;
        }
        if (forbid_src_host &&
            (src_stage & VK_PIPELINE_STAGE_HOST_BIT)) {
            ICD_ERROR("%s: %s srcStageMask must not include HOST", api,
                      which);
            return false;
        }
        if (!validate_sync2_barrier_pair(
                device, static_cast<VkPipelineStageFlags2>(src_stage),
                static_cast<VkAccessFlags2>(ib.srcAccessMask),
                static_cast<VkPipelineStageFlags2>(dst_stage),
                static_cast<VkAccessFlags2>(ib.dstAccessMask), api, which))
            return false;
        VkImage_T* img = reinterpret_cast<VkImage_T*>(ib.image);
        if (!validate_image_barrier_layout_and_range(
                cb, img, ib.oldLayout, ib.newLayout, ib.subresourceRange,
                ib.srcQueueFamilyIndex, ib.dstQueueFamilyIndex,
                static_cast<VkPipelineStageFlags2>(src_stage),
                static_cast<VkPipelineStageFlags2>(dst_stage),
                inside_render_pass, api, which))
            return false;
        if (transitions)
            transitions->push_back({img, ib.newLayout});
    }
    return true;
}

bool dependency_snapshot_equal(const DependencySnapshot& a,
                               const DependencySnapshot& b) {
    if (a.flags != b.flags || a.memory.size() != b.memory.size() ||
        a.buffers.size() != b.buffers.size() ||
        a.images.size() != b.images.size())
        return false;
    for (size_t i = 0; i < a.memory.size(); ++i) {
        const MemoryBarrierSnapshot& x = a.memory[i];
        const MemoryBarrierSnapshot& y = b.memory[i];
        if (x.src_stage != y.src_stage || x.src_access != y.src_access ||
            x.dst_stage != y.dst_stage || x.dst_access != y.dst_access)
            return false;
    }
    for (size_t i = 0; i < a.buffers.size(); ++i) {
        const BufferBarrierSnapshot& x = a.buffers[i];
        const BufferBarrierSnapshot& y = b.buffers[i];
        if (x.src_stage != y.src_stage || x.src_access != y.src_access ||
            x.dst_stage != y.dst_stage || x.dst_access != y.dst_access ||
            x.src_qf != y.src_qf || x.dst_qf != y.dst_qf ||
            x.buffer != y.buffer || x.offset != y.offset ||
            x.size != y.size)
            return false;
    }
    for (size_t i = 0; i < a.images.size(); ++i) {
        const ImageBarrierSnapshot& x = a.images[i];
        const ImageBarrierSnapshot& y = b.images[i];
        if (x.src_stage != y.src_stage || x.src_access != y.src_access ||
            x.dst_stage != y.dst_stage || x.dst_access != y.dst_access ||
            x.src_qf != y.src_qf || x.dst_qf != y.dst_qf ||
            x.old_layout != y.old_layout ||
            x.new_layout != y.new_layout || x.image != y.image ||
            x.range.aspectMask != y.range.aspectMask ||
            x.range.baseMipLevel != y.range.baseMipLevel ||
            x.range.levelCount != y.range.levelCount ||
            x.range.baseArrayLayer != y.range.baseArrayLayer ||
            x.range.layerCount != y.range.layerCount)
            return false;
    }
    return true;
}

bool dependency_host_only_first_scope(const DependencySnapshot& dep) {
    const VkPipelineStageFlags2 host = VK_PIPELINE_STAGE_2_HOST_BIT;
    for (const MemoryBarrierSnapshot& b : dep.memory)
        if ((b.src_stage & ~host) != 0) return false;
    for (const BufferBarrierSnapshot& b : dep.buffers)
        if ((b.src_stage & ~host) != 0) return false;
    for (const ImageBarrierSnapshot& b : dep.images)
        if ((b.src_stage & ~host) != 0) return false;
    return true;
}

// Vulkan 1.1 protected-memory access enforcement.  The bounded model has no
// physical MMU/IOMMU protection: protected allocations are identified at the
// ICD/SoC model boundary, host mapping is denied, and every recorded command
// is checked against the protected/unprotected rules (protectedNoFault is
// VK_FALSE, so protected operations may read unprotected resources but may
// not write them, and unprotected operations may not access protected
// resources at all).  Used both while recording (so rejected commands are not
// appended) and during execution (equality with descriptor sets that may be
// updated after recording).
bool validate_cmd_protection(const VkCommandBuffer_T* cb, const Cmd& c,
                             std::string* error) {
    const bool prot = cb && cb->protected_cmdbuf;
    auto fail = [&](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    auto check_buf = [&](const VkBuffer_T* b, bool write,
                         const std::string& role) -> bool {
        if (!b) return true;
        if (!prot && b->protected_resource)
            return fail(role + " accesses a protected buffer from an "
                        "unprotected command buffer/queue operation");
        if (prot && write && !b->protected_resource)
            return fail(role + " writes an unprotected buffer from a "
                        "protected command buffer/queue operation "
                        "(protectedNoFault=VK_FALSE forbids this)");
        return true;
    };
    auto check_img = [&](const VkImage_T* img, bool write,
                         const std::string& role) -> bool {
        if (!img) return true;
        if (!prot && img->protected_resource)
            return fail(role + " accesses a protected image from an "
                        "unprotected command buffer/queue operation");
        if (prot && write && !img->protected_resource)
            return fail(role + " writes an unprotected image from a "
                        "protected command buffer/queue operation "
                        "(protectedNoFault=VK_FALSE forbids this)");
        return true;
    };
    auto check_view = [&](const VkImageView_T* v, bool write,
                          const std::string& role) -> bool {
        if (!v) return true;
        return check_img(v->image, write, role);
    };
    auto check_views = [&](const FramebufferViewSet& views,
                           const std::string& role) -> bool {
        if (!views.attachments.empty()) {
            for (size_t i = 0; i < views.attachments.size(); ++i)
                if (!check_view(views.attachments[i], true,
                                role + " attachment " +
                                    std::to_string(i)))
                    return false;
            return true;
        }
        for (size_t i = 0; i < views.color_views.size(); ++i)
            if (!check_view(views.color_views[i], true,
                            role + " colour attachment " +
                                std::to_string(i)))
                return false;
        if (!check_view(views.depth_view, true, role + " depth attachment"))
            return false;
        for (size_t i = 0; i < views.resolve_views.size(); ++i)
            if (!check_view(views.resolve_views[i], true,
                            role + " colour resolve attachment " +
                                std::to_string(i)))
                return false;
        if (!check_view(views.ds_resolve_view, true,
                        role + " depth/stencil resolve attachment"))
            return false;
        return true;
    };
    auto check_descriptors = [&](const VkPipeline_T* p,
                                 const std::string& role) -> bool {
        if (!p) return true;
        for (const aurora::BindingSlot& b : p->used_bindings) {
            const uint32_t bc = b.count ? b.count : 1;
            for (uint32_t e = 0; e < bc; ++e) {
                const std::string where =
                    role + " descriptor set " + std::to_string(b.set) +
                    " binding " + std::to_string(b.binding) + " element " +
                    std::to_string(e);
                switch (b.kind) {
                    case aurora::BindingSlot::Kind::UniformBuffer:
                    case aurora::BindingSlot::Kind::Buffer: {
                        ResolvedDescriptor d;
                        if (!resolve_descriptor(c, b.set, b.binding, e, &d) ||
                            !d.valid)
                            continue;
                        const bool write =
                            b.kind == aurora::BindingSlot::Kind::Buffer;
                        if (!prot && d.protected_resource)
                            return fail(where + " accesses a protected "
                                        "buffer from an unprotected command "
                                        "buffer/queue operation");
                        if (prot && write && !d.protected_resource)
                            return fail(where + " binds an unprotected "
                                        "storage buffer in a protected "
                                        "command buffer; protectedNoFault="
                                        "VK_FALSE forbids unprotected writes");
                        break;
                    }
                    case aurora::BindingSlot::Kind::SampledImage:
                    case aurora::BindingSlot::Kind::StorageImage:
                    case aurora::BindingSlot::Kind::InputAttachment: {
                        AuroraImageDesc img;
                        if (!resolve_image_descriptor(c, b.set, b.binding, e,
                                                      &img) ||
                            !img.valid || !img.view || !img.view->image)
                            continue;
                        const bool write =
                            b.kind == aurora::BindingSlot::Kind::StorageImage;
                        if (!check_img(img.view->image, write, where))
                            return false;
                        break;
                    }
                    case aurora::BindingSlot::Kind::Sampler:
                        break;
                    case aurora::BindingSlot::Kind::UniformTexelBuffer:
                    case aurora::BindingSlot::Kind::StorageTexelBuffer: {
                        AuroraTexelDesc td;
                        if (!resolve_texel_descriptor(c, b.set, b.binding, e,
                                                      &td) ||
                            !td.valid || !td.view || !td.view->buffer)
                            continue;
                        const bool write =
                            b.kind ==
                            aurora::BindingSlot::Kind::StorageTexelBuffer;
                        if (!check_buf(td.view->buffer, write, where))
                            return false;
                        break;
                    }
                    default:
                        break;
                }
            }
        }
        return true;
    };
    auto check_cmd_attachments = [&](const Cmd& dc,
                                     const std::string& role) -> bool {
        for (size_t i = 0; i < dc.color_views.size(); ++i)
            if (!check_view(dc.color_views[i], true,
                            role + " colour attachment " +
                                std::to_string(i)))
                return false;
        for (size_t i = 0; i < dc.color_resolve_views.size(); ++i)
            if (!check_view(dc.color_resolve_views[i], true,
                            role + " colour resolve attachment " +
                                std::to_string(i)))
                return false;
        if (!check_view(dc.depth_view, true, role + " depth attachment"))
            return false;
        if (!check_view(dc.stencil_view, true, role + " stencil attachment"))
            return false;
        if (!check_view(dc.depth_resolve_view, true,
                        role + " depth resolve attachment"))
            return false;
        if (!check_view(dc.stencil_resolve_view, true,
                        role + " stencil resolve attachment"))
            return false;
        return true;
    };

    switch (c.kind) {
        case Cmd::Kind::WriteTimestamp:
        case Cmd::Kind::ResetQueryPool:
        case Cmd::Kind::BeginQuery:
        case Cmd::Kind::EndQuery:
        case Cmd::Kind::CopyQueryPoolResults:
            if (prot)
                return fail("query commands are not allowed in a protected "
                            "command buffer/queue operation "
                            "(protectedNoFault=VK_FALSE)");
            if (c.kind == Cmd::Kind::CopyQueryPoolResults &&
                !check_buf(c.query_dst, true,
                           "vkCmdCopyQueryPoolResults destination"))
                return false;
            return true;
        default:
            break;
    }

    if (prot && (c.indirect || c.indirect_count))
        return fail("indirect operations are not allowed in a protected "
                    "command buffer/queue operation");

    switch (c.kind) {
        case Cmd::Kind::Dispatch:
            if (!check_descriptors(c.pipeline, "compute dispatch"))
                return false;
            if (c.indirect &&
                !check_buf(c.indirect_buffer, false,
                           "compute dispatch indirect arguments"))
                return false;
            return true;
        case Cmd::Kind::CopyBuffer:
            return check_buf(c.src, false, "vkCmdCopyBuffer source") &&
                   check_buf(c.dst, true, "vkCmdCopyBuffer destination");
        case Cmd::Kind::FillBuffer:
            return check_buf(c.dst, true, "vkCmdFillBuffer destination");
        case Cmd::Kind::UpdateBuffer:
            return check_buf(c.dst, true, "vkCmdUpdateBuffer destination");
        case Cmd::Kind::ClearColorImage:
        case Cmd::Kind::ClearDepthStencilImage:
            return check_img(c.image, true, "vkCmdClearImage target");
        case Cmd::Kind::ClearAttachment: {
            for (size_t i = 0; i < c.attachment_clears.size(); ++i)
                if (!check_img(c.attachment_clears[i].image, true,
                               "vkCmdClearAttachments target " +
                                   std::to_string(i)))
                    return false;
            return check_cmd_attachments(c, "vkCmdClearAttachments");
        }
        case Cmd::Kind::ClearAttachments: {
            if (c.has_fb_views) {
                if (!check_views(c.fb_views, "vkCmdClearAttachments render pass"))
                    return false;
            } else if (c.framebuffer) {
                if (!check_views(framebuffer_view_set(c.framebuffer),
                                 "vkCmdClearAttachments render pass"))
                    return false;
            }
            return check_cmd_attachments(c, "vkCmdClearAttachments");
        }
        case Cmd::Kind::CopyImageToBuffer:
            return check_img(c.image, false, "vkCmdCopyImageToBuffer source") &&
                   check_buf(c.image_buffer, true,
                             "vkCmdCopyImageToBuffer destination");
        case Cmd::Kind::CopyBufferToImage:
            return check_buf(c.image_buffer, false,
                             "vkCmdCopyBufferToImage source") &&
                   check_img(c.image, true, "vkCmdCopyBufferToImage target");
        case Cmd::Kind::CopyImage:
        case Cmd::Kind::BlitImage:
            return check_img(c.copy_src_image, false, "image copy/blit source") &&
                   check_img(c.copy_dst_image, true, "image copy/blit target");
        case Cmd::Kind::ResolveImage:
            return check_img(c.resolve_src, false, "resolve source") &&
                   check_img(c.resolve_dst, true, "resolve target");
        case Cmd::Kind::BeginRenderPass:
        case Cmd::Kind::NextSubpass:
        case Cmd::Kind::EndRenderPass: {
            if (c.has_fb_views) {
                if (!check_views(c.fb_views, "render pass"))
                    return false;
            } else if (c.framebuffer) {
                if (!check_views(framebuffer_view_set(c.framebuffer),
                                 "render pass"))
                    return false;
            }
            return check_cmd_attachments(c, "render pass");
        }
        case Cmd::Kind::BeginRendering:
        case Cmd::Kind::EndRendering:
            return check_cmd_attachments(c, "dynamic rendering");
        case Cmd::Kind::Draw:
            if (!check_descriptors(c.pipeline, "draw"))
                return false;
            for (const auto& kv : c.vertex_buffers)
                if (!check_buf(kv.second.first, false,
                               "vertex buffer binding " +
                                   std::to_string(kv.first)))
                    return false;
            if (!c.null_index_buffer &&
                !check_buf(c.index_buffer, false, "index buffer"))
                return false;
            if (c.indirect &&
                !check_buf(c.indirect_buffer, false,
                           "indirect draw arguments"))
                return false;
            if (c.indirect_count &&
                !check_buf(c.indirect_count_buffer, false,
                           "indirect draw count"))
                return false;
            if (c.has_fb_views &&
                !check_views(c.fb_views, "draw render pass"))
                return false;
            return check_cmd_attachments(c, "draw");
        case Cmd::Kind::BeginConditionalRendering:
            return check_buf(c.cond_buffer, false,
                             "conditional rendering predicate");
        case Cmd::Kind::ExecuteCommands: {
            for (const VkCommandBuffer_T* sec : c.secondary_cmds) {
                if (!sec || !is_obj(&sec->h, ObjType::CommandBuffer))
                    return fail("vkCmdExecuteCommands contains an invalid "
                                "secondary command buffer");
                if (sec->protected_cmdbuf != prot)
                    return fail("vkCmdExecuteCommands mixes protected and "
                                "unprotected secondary command buffers");
                for (const Cmd& sc : sec->cmds)
                    if (!validate_cmd_protection(sec, sc, error))
                        return false;
            }
            return true;
        }
        default:
            return true;
    }
}

bool validate_protected_record(VkCommandBuffer_T* cb, const Cmd& c,
                               const char* what) {
    std::string err;
    if (validate_cmd_protection(cb, c, &err)) return true;
    ICD_ERROR("%s: protected memory violation: %s", what, err.c_str());
    return false;
}

#include "transfer_cmd.hpp"

void complete_pending_submissions(VkDevice_T* d, VkEvent_T* event);

VkResult execute_command_buffer(VkDevice_T* device, VkCommandBuffer_T* cb,
                                std::string* error,
                                VkEvent_T** deferred_wait_event) {
    // Device-timeline spans (pid 2).  Recorded around the synchronous backend
    // call so the trace shows real GPU busy time, not just API call overhead.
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
    QueryExecuteState qstate;
    bool cond_active = false;
    bool cond_skip = false;
    VkRenderPass_T* exec_render_pass = nullptr;
    VkFramebuffer_T* exec_framebuffer = nullptr;
    FramebufferViewSet exec_fb_views;
    uint32_t exec_subpass = 0;
    bool exec_dynamic_rendering = false;
    VkRect2D exec_render_area{};
    std::vector<VkClearValue> exec_clear_values;
    std::vector<uint32_t> exec_pending_clear;
    auto run_draw_cmd = [&](const Cmd& dc) -> VkResult {
        const uint64_t start = gpu_start();
        if (dc.indirect) {
            std::vector<Cmd> draws;
            VkResult r = expand_indirect_draws(device, dc, &draws, error);
            if (r != VK_SUCCESS) return r;
            for (const Cmd& d : draws) {
                VkResult dr = execute_draw(device, d, &qstate, error);
                aurora::trace::Args args;
                args.num("vertexCount",
                         d.indexed ? d.index_count : d.vertex_count);
                args.str("kernel",
                         d.pipeline && !d.pipeline->kernel.name.empty()
                             ? d.pipeline->kernel.name.c_str()
                             : "graphics");
                if (d.pipeline)
                    args.u64("pipeline",
                             reinterpret_cast<uintptr_t>(d.pipeline));
                args.num("indirect", 1);
                gpu_event("DrawIndirect", start, args);
                if (dr != VK_SUCCESS) return dr;
            }
            return VK_SUCCESS;
        }
        VkResult r = execute_draw(device, dc, &qstate, error);
        aurora::trace::Args args;
        args.num("vertexCount", dc.vertex_count);
        args.str("kernel",
                 dc.pipeline && !dc.pipeline->kernel.name.empty()
                     ? dc.pipeline->kernel.name.c_str()
                     : "graphics");
        if (dc.pipeline)
            args.u64("pipeline",
                     reinterpret_cast<uintptr_t>(dc.pipeline));
        gpu_event("Draw", start, args);
        return r;
    };
    auto run_dispatch_cmd = [&](const Cmd& dc) -> VkResult {
        const uint64_t start = gpu_start();
        Cmd effective;
        const Cmd* run = &dc;
        if (dc.indirect) {
            bool has_work = false;
            VkResult r = resolve_indirect_dispatch(device, dc, &effective,
                                                   &has_work, error);
            if (r != VK_SUCCESS) return r;
            if (!has_work) {
                gpu_event("DispatchIndirect", start,
                          aurora::trace::Args().num("workgroups", 0));
                return VK_SUCCESS;
            }
            run = &effective;
        }
        VkResult r = execute_dispatch(device, *run, &qstate, error);
        aurora::trace::Args args;
        args.str("kernel", run->pipeline &&
                                   !run->pipeline->kernel.name.empty()
                               ? run->pipeline->kernel.name.c_str()
                               : "unknown");
        args.num("gridX", run->gx).num("gridY", run->gy).num("gridZ", run->gz);
        if (run->pipeline) {
            args.num("blockX", run->pipeline->local_size[0])
                .num("blockY", run->pipeline->local_size[1])
                .num("blockZ", run->pipeline->local_size[2])
                .u64("pipeline",
                     reinterpret_cast<uintptr_t>(run->pipeline));
        }
        args.num("workgroups",
                 static_cast<int64_t>(run->gx) * run->gy * run->gz);
        if (dc.indirect) args.num("indirect", 1);
        gpu_event(dc.indirect ? "DispatchIndirect" : "Dispatch", start, args);
        return r;
    };
    auto exec_write_timestamp = [&](const Cmd& qc) -> VkResult {
        const uint64_t start = gpu_start();
        VkQueryPool_T* q = qc.query_pool;
        if (!q || !is_obj(&q->h, ObjType::QueryPool) ||
            q->device != device) {
            *error = "vkCmdWriteTimestamp: the query pool was destroyed "
                     "before submission";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (q->type != VK_QUERY_TYPE_TIMESTAMP) {
            *error = "vkCmdWriteTimestamp: the pool is not a timestamp pool";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint32_t query_count = qc.query_count ? qc.query_count : 1u;
        if (!aurora::query::range_in_pool(qc.query_index, query_count,
                                          q->count)) {
            *error = "vkCmdWriteTimestamp: query range is outside the pool";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (uint32_t i = 0; i < query_count; ++i) {
            if (q->available[qc.query_index + i] != 0) {
                *error = "vkCmdWriteTimestamp: query " +
                         std::to_string(qc.query_index + i) +
                         " is already available; reset it before writing "
                         "again";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        std::string ts_err;
        if (!device->backend->write_timestamp(
                device->memory,
                q->base + static_cast<uint64_t>(qc.query_index) * 8,
                &ts_err)) {
            *error = "vkCmdWriteTimestamp: " + ts_err;
            return VK_ERROR_DEVICE_LOST;
        }
        // Multiview timestamp queries write the timestamp to the first query
        // and zero to the remaining queries in the N-query range.
        for (uint32_t i = 1; i < query_count; ++i) {
            const uint64_t zero = 0;
            if (!device->memory.write(
                    q->base +
                        static_cast<uint64_t>(qc.query_index + i) * 8,
                    &zero, sizeof zero, &ts_err)) {
                *error = "vkCmdWriteTimestamp: " + ts_err;
                return VK_ERROR_DEVICE_LOST;
            }
        }
        for (uint32_t i = 0; i < query_count; ++i)
            q->available[qc.query_index + i] = 1;
        gpu_event("WriteTimestamp", start,
                  aurora::trace::Args()
                      .num("query", qc.query_index)
                      .num("queryCount", query_count)
                      .u64("stage", static_cast<uint64_t>(qc.timestamp_stage)));
        return VK_SUCCESS;
    };
    auto exec_begin_query = [&](const Cmd& qc) -> VkResult {
        const uint64_t start = gpu_start();
        VkQueryPool_T* q = qc.query_pool;
        if (!q || !is_obj(&q->h, ObjType::QueryPool) ||
            q->device != device) {
            *error = "vkCmdBeginQuery: the query pool was destroyed before "
                     "submission";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const int slot_idx = query_type_slot(q->type);
        const uint32_t query_count = qc.query_count ? qc.query_count : 1u;
        if (slot_idx < 0 ||
            !aurora::query::range_in_pool(qc.query_index, query_count,
                                          q->count)) {
            *error = "vkCmdBeginQuery: invalid occlusion or "
                     "pipeline-statistics query range";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        QuerySlotState& slot = qstate.slots[slot_idx];
        if (slot.active) {
            *error = std::string("vkCmdBeginQuery: a ") +
                     query_type_label(q->type) +
                     " query is already active; the bounded hardware path "
                     "supports one concurrently active query per query type";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (uint32_t i = 0; i < query_count; ++i) {
            if (q->available[qc.query_index + i] != 0) {
                *error = "vkCmdBeginQuery: query " +
                         std::to_string(qc.query_index + i) +
                         " is already available; reset it before beginning "
                         "again";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        const uint64_t addr =
            q->base +
            static_cast<uint64_t>(qc.query_index) * q->words * 8ull;
        std::string qerr;
        {
            const size_t zero_words =
                static_cast<size_t>(query_count) * q->words;
            std::vector<uint64_t> zeros(zero_words, 0);
            if (!device->memory.write(addr, zeros.data(),
                                      zeros.size() * sizeof(uint64_t),
                                      &qerr)) {
                *error = "vkCmdBeginQuery: " + qerr;
                return VK_ERROR_DEVICE_LOST;
            }
        }
        if (q->type == VK_QUERY_TYPE_OCCLUSION) {
            if (!device->backend->query_begin(device->memory, addr, &qerr)) {
                *error = "vkCmdBeginQuery: " + qerr;
                return VK_ERROR_DEVICE_LOST;
            }
        } else {
            if (!device->backend->pipeline_stats_begin(
                    device->memory, addr, q->words, &qerr)) {
                *error = "vkCmdBeginQuery: " + qerr;
                return VK_ERROR_DEVICE_LOST;
            }
        }
        for (uint32_t b = 0; b < kPipelineStatisticCount; ++b)
            slot.stats[b] = 0;
        for (uint32_t i = 0; i < query_count; ++i)
            q->available[qc.query_index + i] = 0;
        slot.active = true;
        slot.pool = q;
        slot.index = qc.query_index;
        slot.query_count = query_count;
        slot.result_addr = addr;
        slot.flags = qc.query_flags;
        gpu_event("BeginQuery", start,
                  aurora::trace::Args()
                      .num("query", qc.query_index)
                      .num("queryCount", query_count));
        return VK_SUCCESS;
    };
    auto exec_end_query = [&](const Cmd& qc) -> VkResult {
        const uint64_t start = gpu_start();
        VkQueryPool_T* q = qc.query_pool;
        if (!q || !is_obj(&q->h, ObjType::QueryPool) ||
            q->device != device) {
            *error = "vkCmdEndQuery: the query pool was destroyed before "
                     "submission";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const int slot_idx = query_type_slot(q->type);
        if (slot_idx < 0 ||
            !aurora::query::range_in_pool(qc.query_index, 1u, q->count)) {
            *error = "vkCmdEndQuery: invalid occlusion or "
                     "pipeline-statistics query";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        QuerySlotState& slot = qstate.slots[slot_idx];
        if (!slot.active || slot.pool != q ||
            slot.index != qc.query_index) {
            *error = std::string("vkCmdEndQuery: no matching active ") +
                     query_type_label(q->type) + " query";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint32_t query_count = slot.query_count ? slot.query_count : 1u;
        if (!aurora::query::range_in_pool(slot.index, query_count,
                                          q->count)) {
            *error = "vkCmdEndQuery: active query range is outside the pool";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        std::string qerr;
        if (q->type == VK_QUERY_TYPE_OCCLUSION) {
            if (!device->backend->query_end(device->memory,
                                            slot.result_addr, &qerr)) {
                *error = "vkCmdEndQuery: " + qerr;
                return VK_ERROR_DEVICE_LOST;
            }
        } else if (!device->backend->rtl_graphics()) {
            // Host RefBackend: commit the bounded counters computed by the
            // ICD execution path into packed pool order. The RTL backends
            // already added each stage's hardware counters to the result
            // memory through PipelineStats.
            uint32_t result_word = 0;
            for (uint32_t b = 0; b < kPipelineStatisticCount; ++b) {
                if (!(q->statistics & (1u << b))) continue;
                const uint64_t value = slot.stats[b];
                const uint64_t at =
                    slot.result_addr + static_cast<uint64_t>(result_word) * 8ull;
                if (!device->memory.write(at, &value, sizeof value, &qerr)) {
                    *error = "vkCmdEndQuery: " + qerr;
                    return VK_ERROR_DEVICE_LOST;
                }
                ++result_word;
            }
        }
        // The accumulated result lives in the first query of a multiview
        // range; the remaining N-1 entries are written as zero so the sum of
        // the range equals the total across all views.
        if (query_count > 1) {
            std::vector<uint64_t> zeros(q->words, 0);
            for (uint32_t i = 1; i < query_count; ++i) {
                const uint64_t at =
                    q->base +
                    (static_cast<uint64_t>(slot.index + i) * q->words) * 8ull;
                if (!device->memory.write(at, zeros.data(),
                                          zeros.size() * sizeof(uint64_t),
                                          &qerr)) {
                    *error = "vkCmdEndQuery: multiview result padding: " +
                             qerr;
                    return VK_ERROR_DEVICE_LOST;
                }
            }
        }
        for (uint32_t b = 0; b < kPipelineStatisticCount; ++b)
            slot.stats[b] = 0;
        for (uint32_t i = 0; i < query_count; ++i)
            q->available[slot.index + i] = 1;
        slot.active = false;
        slot.pool = nullptr;
        slot.index = 0;
        slot.query_count = 1;
        slot.result_addr = 0;
        slot.flags = 0;
        gpu_event("EndQuery", start,
                  aurora::trace::Args()
                      .num("query", qc.query_index)
                      .num("queryCount", query_count));
        return VK_SUCCESS;
    };
    auto exec_reset_query_pool = [&](const Cmd& qc) -> VkResult {
        VkQueryPool_T* q = qc.query_pool;
        if (q && is_obj(&q->h, ObjType::QueryPool)) {
            for (const QuerySlotState& slot : qstate.slots) {
                if (slot.active && slot.pool == q &&
                    aurora::query::ranges_overlap(
                        slot.index, slot.query_count, qc.query_index,
                        qc.query_count)) {
                    *error = "vkCmdResetQueryPool: cannot reset a query while "
                             "it is active";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
        }
        if (!q || !is_obj(&q->h, ObjType::QueryPool) ||
            q->device != device) {
            *error = "vkCmdResetQueryPool: the query pool was destroyed "
                     "before submission";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const uint32_t first = qc.query_index;
        const uint32_t count = qc.query_count;
        if (!aurora::query::range_in_pool(first, count, q->count)) {
            *error = "vkCmdResetQueryPool: range is outside the pool "
                     "(firstQuery must be less than the pool queryCount)";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        std::string err;
        if (count) {
            const uint64_t slots = static_cast<uint64_t>(count) * q->words;
            std::vector<uint64_t> zero(static_cast<size_t>(slots), 0);
            if (!device->memory.write(
                    q->base +
                        static_cast<uint64_t>(first) * q->words * 8ull,
                    zero.data(), zero.size() * sizeof(uint64_t), &err)) {
                *error = "vkCmdResetQueryPool: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
        }
        for (uint32_t i = 0; i < count; ++i) q->available[first + i] = 0;
        return VK_SUCCESS;
    };
    auto exec_copy_query_pool_results = [&](const Cmd& qc) -> VkResult {
        VkQueryPool_T* q = qc.query_pool;
        VkBuffer_T* dst = qc.query_dst;
        if (!q || !is_obj(&q->h, ObjType::QueryPool) ||
            q->device != device) {
            *error = "vkCmdCopyQueryPoolResults: the query pool was destroyed "
                     "before submission";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!dst || !is_obj(&dst->h, ObjType::Buffer) || !dst->bound) {
            *error = "vkCmdCopyQueryPoolResults: destination buffer is not "
                     "bound to device memory";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!aurora::query::range_in_pool(qc.query_index, qc.query_count,
                                          q->count)) {
            *error = "vkCmdCopyQueryPoolResults: range is outside the query "
                     "pool (firstQuery must be less than the pool "
                     "queryCount)";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (const QuerySlotState& slot : qstate.slots) {
            if (slot.active && slot.pool == q &&
                aurora::query::ranges_overlap(
                    slot.index, slot.query_count, qc.query_index,
                    qc.query_count)) {
                *error = "vkCmdCopyQueryPoolResults: cannot copy an active "
                         "query";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        const bool with_avail =
            (qc.query_result_flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) !=
            0;
        const bool wide = (qc.query_result_flags & VK_QUERY_RESULT_64_BIT) != 0;
        const bool partial =
            (qc.query_result_flags & VK_QUERY_RESULT_PARTIAL_BIT) != 0;
        const uint64_t value_bytes = wide ? 8u : 4u;
        const uint64_t result_bytes =
            static_cast<uint64_t>(q->words) * value_bytes;
        const uint64_t avail_bytes = with_avail ? value_bytes : 0u;
        for (uint32_t i = 0; i < qc.query_count; ++i) {
            const uint32_t index = qc.query_index + i;
            const bool avail = q->available[index] != 0;
            const uint64_t at = dst->device_address + qc.query_dst_offset +
                                static_cast<uint64_t>(i) * qc.query_stride;
            if (avail || partial) {
                std::vector<uint8_t> results(
                    static_cast<size_t>(result_bytes), 0);
                if (avail) {
                    for (uint32_t w = 0; w < q->words; ++w) {
                        uint64_t value = 0;
                        std::string qerr;
                        const uint64_t src =
                            q->base +
                            (static_cast<uint64_t>(index) * q->words + w) *
                                8ull;
                        if (!device->memory.read(src, &value, sizeof value,
                                                 &qerr)) {
                            *error = "vkCmdCopyQueryPoolResults: " + qerr;
                            return VK_ERROR_DEVICE_LOST;
                        }
                        uint8_t* out = results.data() +
                                       static_cast<size_t>(w) * value_bytes;
                        if (wide) {
                            std::memcpy(out, &value, 8);
                        } else {
                            const uint32_t lo = static_cast<uint32_t>(value);
                            std::memcpy(out, &lo, 4);
                        }
                    }
                }
                std::string derr;
                if (!device->memory.write(at, results.data(), results.size(),
                                          &derr)) {
                    *error = "vkCmdCopyQueryPoolResults: " + derr;
                    return VK_ERROR_DEVICE_LOST;
                }
            }
            if (with_avail) {
                std::vector<uint8_t> ab(
                    static_cast<size_t>(avail_bytes), 0);
                if (wide) {
                    const uint64_t a = avail ? 1ull : 0ull;
                    std::memcpy(ab.data(), &a, 8);
                } else {
                    const uint32_t a = avail ? 1u : 0u;
                    std::memcpy(ab.data(), &a, 4);
                }
                std::string derr;
                if (!device->memory.write(at + result_bytes, ab.data(),
                                          ab.size(), &derr)) {
                    *error = "vkCmdCopyQueryPoolResults: " + derr;
                    return VK_ERROR_DEVICE_LOST;
                }
            }
        }
        return VK_SUCCESS;
    };
    auto exec_begin_conditional = [&](const Cmd& cc) -> VkResult {
        const uint64_t start = gpu_start();
        VkBuffer_T* b = cc.cond_buffer;
        if (!b || !is_obj(&b->h, ObjType::Buffer) || !b->bound ||
            b->device != device || !b->device_address) {
            *error = "vkCmdBeginConditionalRenderingEXT: predicate buffer "
                     "was destroyed or is not bound to device memory";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        bool run = false;
        std::string cerr;
        if (!device->backend->conditional_begin(
                device->memory, b->device_address + cc.cond_offset,
                cc.cond_inverted, &run, &cerr)) {
            *error = "vkCmdBeginConditionalRenderingEXT: " + cerr;
            return VK_ERROR_DEVICE_LOST;
        }
        cond_active = true;
        cond_skip = !run;
        gpu_event("BeginConditionalRendering", start,
                  aurora::trace::Args()
                      .num("run", run ? 1 : 0)
                      .num("inverted", cc.cond_inverted ? 1 : 0));
        return VK_SUCCESS;
    };
    auto exec_end_conditional = [&]() -> VkResult {
        const uint64_t start = gpu_start();
        std::string cerr;
        if (!device->backend->conditional_end(device->memory, &cerr)) {
            *error = "vkCmdEndConditionalRenderingEXT: " + cerr;
            return VK_ERROR_DEVICE_LOST;
        }
        cond_active = false;
        cond_skip = false;
        gpu_event("EndConditionalRendering", start,
                  aurora::trace::Args());
        return VK_SUCCESS;
    };
    // Validate a secondary command buffer's conditional-rendering
    // inheritance and local conditional region before executing any command
    // in the list. A secondary executed while conditional rendering is
    // inherited from the primary must have
    // VkCommandBufferInheritanceConditionalRenderingInfoEXT::
    // conditionalRenderingEnable = VK_TRUE and must not contain a nested
    // local conditional begin. A local conditional region is self-contained
    // (begin/end in the same command buffer) and only allowed when the
    // primary has no active conditional region.
    auto validate_secondary_conditional = [&](const VkCommandBuffer_T* sec,
                                              const char* what,
                                              uint32_t i) -> bool {
        if (cond_active && !sec->inherited_conditional_rendering) {
            *error = std::string(what) + ": secondary command buffer " +
                     std::to_string(i) +
                     " conditionalRenderingEnable=VK_FALSE cannot execute "
                     "while primary conditional rendering is active";
            return false;
        }
        bool local_active = false;
        for (const Cmd& sc : sec->cmds) {
            if (sc.kind == Cmd::Kind::BeginConditionalRendering) {
                if (cond_active) {
                    *error = std::string(what) + ": secondary command buffer " +
                             std::to_string(i) +
                             " begins conditional rendering while the "
                             "primary conditional region is active (nested "
                             "conditional rendering is not allowed)";
                    return false;
                }
                if (local_active) {
                    *error = std::string(what) + ": secondary command buffer " +
                             std::to_string(i) +
                             " has nested conditional rendering";
                    return false;
                }
                VkBuffer_T* b = sc.cond_buffer;
                if (!b || !is_obj(&b->h, ObjType::Buffer) || !b->bound ||
                    b->device != device || !b->device_address) {
                    *error = std::string(what) + ": secondary command buffer " +
                             std::to_string(i) +
                             " conditional predicate buffer was destroyed or "
                             "is not bound to device memory";
                    return false;
                }
                local_active = true;
            } else if (sc.kind == Cmd::Kind::EndConditionalRendering) {
                if (!local_active) {
                    *error = std::string(what) + ": secondary command buffer " +
                             std::to_string(i) +
                             " ends conditional rendering without a matching "
                             "begin";
                    return false;
                }
                local_active = false;
            }
        }
        if (local_active) {
            *error = std::string(what) + ": secondary command buffer " +
                     std::to_string(i) +
                     " leaves conditional rendering open at execution";
            return false;
        }
        return true;
    };
    auto validate_secondary_query_inheritance =
        [&](const VkCommandBuffer_T* sec, const char* what) -> bool {
        if (any_query_active(&qstate) && !device->inherited_queries) {
            *error = std::string(what) +
                     ": primary has an active query but the inheritedQueries "
                     "feature is not enabled";
            return false;
        }
        for (int type_slot = 0; type_slot < kQuerySlotCount; ++type_slot) {
            const QuerySlotState& slot = qstate.slots[type_slot];
            if (!slot.active) continue;
            VkQueryPool_T* aq = slot.pool;
            if (!aq) {
                *error = std::string(what) + ": active primary query has no "
                         "pool";
                return false;
            }
            if (aq->type == VK_QUERY_TYPE_OCCLUSION) {
                if (!sec->inherited_occlusion_query ||
                    (slot.flags & ~sec->inherited_query_flags) != 0) {
                    *error = std::string(what) +
                             ": secondary occlusion-query inheritance does "
                             "not cover the active primary occlusion query";
                    return false;
                }
            } else if (aq->type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
                if ((aq->statistics &
                     ~sec->inherited_pipeline_statistics) != 0) {
                    *error = std::string(what) +
                             ": secondary pipelineStatistics inheritance does "
                             "not cover the active primary query pool";
                    return false;
                }
            } else {
                *error = std::string(what) +
                         ": primary active query type is not inheritable";
                return false;
            }
            for (const Cmd& sc : sec->cmds) {
                if (sc.kind == Cmd::Kind::BeginQuery && sc.query_pool &&
                    query_type_slot(sc.query_pool->type) == type_slot) {
                    *error = std::string(what) +
                             ": secondary begins a query of type " +
                             query_type_label(sc.query_pool->type) +
                             " while the primary has an active query of that "
                             "type";
                    return false;
                }
                if (sc.kind == Cmd::Kind::ResetQueryPool &&
                    sc.query_pool == aq &&
                    aurora::query::ranges_overlap(
                        slot.index, slot.query_count, sc.query_index,
                        sc.query_count)) {
                    *error = std::string(what) +
                             ": secondary resets the active primary query";
                    return false;
                }
                if (sc.kind == Cmd::Kind::CopyQueryPoolResults &&
                    sc.query_pool == aq &&
                    aurora::query::ranges_overlap(
                        slot.index, slot.query_count, sc.query_index,
                        sc.query_count)) {
                    *error = std::string(what) +
                             ": secondary copies the active primary query";
                    return false;
                }
            }
        }
        return true;
    };
    auto apply_image_transitions = [&](const Cmd& cc) {
        for (const Cmd::ImageLayoutTransition& t :
             cc.image_layout_transitions) {
            if (t.image && is_obj(&t.image->h, ObjType::Image))
                t.image->layout = t.layout;
        }
    };
    auto exec_set_event = [&](const Cmd& ec) -> VkResult {
        VkEvent_T* e = ec.event;
        if (!e || !is_obj(&e->h, ObjType::Event) || e->device != device) {
            *error = "vkCmdSetEvent: the event was destroyed before "
                     "submission";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        apply_image_transitions(ec);
        e->signaled = true;
        if (ec.event_sync2) {
            e->signal_source = EventSignalSource::Sync2Command;
            e->sync2_dependency = ec.event_dependency;
            e->legacy_stage_mask = 0;
        } else {
            e->signal_source = EventSignalSource::LegacyCommand;
            e->legacy_stage_mask = ec.event_stage_mask;
            e->sync2_dependency = DependencySnapshot{};
        }
        gpu_event("SetEvent", gpu_start(),
                  aurora::trace::Args()
                      .u64("event", reinterpret_cast<uintptr_t>(e))
                      .num("sync2", ec.event_sync2 ? 1 : 0));
        complete_pending_submissions(device, e);
        return VK_SUCCESS;
    };
    auto exec_reset_event = [&](const Cmd& ec) -> VkResult {
        VkEvent_T* e = ec.event;
        if (!e || !is_obj(&e->h, ObjType::Event) || e->device != device) {
            *error = "vkCmdResetEvent: the event was destroyed before "
                     "submission";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        e->signaled = false;
        e->signal_source = EventSignalSource::None;
        e->legacy_stage_mask = 0;
        e->sync2_dependency = DependencySnapshot{};
        gpu_event("ResetEvent", gpu_start(),
                  aurora::trace::Args()
                      .u64("event", reinterpret_cast<uintptr_t>(e))
                      .num("sync2", ec.event_sync2 ? 1 : 0));
        return VK_SUCCESS;
    };
    auto exec_wait_events = [&](const Cmd& wc,
                                bool can_defer) -> VkResult {
        const uint64_t start = gpu_start();
        VkPipelineStageFlags expected_legacy = 0;
        bool defer_event = false;
        for (size_t i = 0; i < wc.wait_events.size(); ++i) {
            VkEvent_T* e = wc.wait_events[i];
            const char* api =
                wc.wait_sync2 ? "vkCmdWaitEvents2" : "vkCmdWaitEvents";
            if (!e || !is_obj(&e->h, ObjType::Event) ||
                e->device != device) {
                *error = std::string(api) +
                         ": an event was destroyed before submission";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!e->signaled) {
                // A legacy wait on a future event is valid Vulkan: the
                // queue blocks until a host or device signal sets the event.
                // The synchronous backend can model this for the common
                // tail-wait pattern by deferring this submission's semaphore
                // and fence signals until the event is set (no command
                // follows the wait).
                if (!wc.wait_sync2 && can_defer &&
                    wc.wait_events.size() == 1 &&
                    e->signal_source == EventSignalSource::None) {
                    defer_event = true;
                    break;
                }
                *error = std::string(api) +
                         ": event is not signaled at execution time; waiting "
                         "on a future/unset event cannot be executed by the "
                         "synchronous queue";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (wc.wait_sync2) {
                const DependencySnapshot& dep = wc.wait_dependencies[i];
                if (e->signal_source == EventSignalSource::LegacyCommand) {
                    *error = "vkCmdWaitEvents2: event was signaled by "
                             "vkCmdSetEvent and cannot be waited on by "
                             "vkCmdWaitEvents2";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (e->signal_source == EventSignalSource::Host) {
                    if (!dependency_host_only_first_scope(dep)) {
                        *error = "vkCmdWaitEvents2: event was signaled by "
                                 "vkSetEvent but the dependency first scope "
                                 "includes non-host operations";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                } else if (e->signal_source ==
                           EventSignalSource::Sync2Command) {
                    if (!dependency_snapshot_equal(e->sync2_dependency,
                                                   dep)) {
                        *error = "vkCmdWaitEvents2: event was signaled by "
                                 "vkCmdSetEvent2 with a different "
                                 "VkDependencyInfo";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                } else {
                    *error = "vkCmdWaitEvents2: event has no device signal "
                             "operation";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            } else {
                if (e->signal_source == EventSignalSource::Sync2Command) {
                    *error = "vkCmdWaitEvents: event was signaled by "
                             "vkCmdSetEvent2 and cannot be waited on by "
                             "vkCmdWaitEvents";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (e->signal_source == EventSignalSource::Host)
                    expected_legacy |= VK_PIPELINE_STAGE_HOST_BIT;
                else if (e->signal_source ==
                         EventSignalSource::LegacyCommand)
                    expected_legacy |= e->legacy_stage_mask;
            }
        }
        if (defer_event) {
            if (deferred_wait_event) {
                if (!wc.image_layout_transitions.empty()) {
                    *error = "vkCmdWaitEvents: a future-event wait with "
                             "image layout transitions is not supported by "
                             "the synchronous queue";
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                *deferred_wait_event = wc.wait_events[0];
                return VK_SUCCESS;
            }
            *error = "vkCmdWaitEvents: future-event wait cannot be deferred "
                     "in this submission path";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!wc.wait_sync2 &&
            wc.wait_legacy_src_stage != expected_legacy) {
            *error = "vkCmdWaitEvents: srcStageMask 0x" +
                     std::to_string(wc.wait_legacy_src_stage) +
                     " does not match the stageMasks of the signaling "
                     "vkCmdSetEvent/vkSetEvent operations (expected 0x" +
                     std::to_string(expected_legacy) + ")";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        apply_image_transitions(wc);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        gpu_event(wc.wait_sync2 ? "WaitEvents2" : "WaitEvents", start,
                  aurora::trace::Args().num(
                      "eventCount",
                      static_cast<int64_t>(wc.wait_events.size())));
        return VK_SUCCESS;
    };
    auto run_clear_attachments_cmd =
        [&](const Cmd& cc, VkRenderPass_T* rp_arg,
            VkFramebuffer_T* fb_arg, uint32_t subpass_arg,
            const FramebufferViewSet& fb_views_arg) -> VkResult {
        if (cc.dynamic_rendering) {
            if (!exec_dynamic_rendering) {
                *error = "vkCmdClearAttachments: no active dynamic "
                         "rendering at execution time";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        } else if (!rp_arg || !fb_arg ||
                   cc.render_pass != rp_arg ||
                   cc.framebuffer != fb_arg) {
            *error = "vkCmdClearAttachments: no matching active "
                     "render pass at execution time";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        VkRenderPass_T* rp = cc.dynamic_rendering ? nullptr : rp_arg;
        uint32_t view_mask = 0;
        const VkRenderSubpassDesc* sub = nullptr;
        if (cc.dynamic_rendering) {
            view_mask = cc.view_mask;
        } else {
            if (subpass_arg >= rp->subpasses.size()) {
                *error = "vkCmdClearAttachments: invalid subpass";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            sub = &rp->subpasses[subpass_arg];
            view_mask = sub->view_mask;
        }
        const std::vector<VkImageView_T*>& fb_atts =
            cc.dynamic_rendering ? cc.color_views
                                 : fb_views_arg.attachments;
        // The active render pass instance owns the rendered layer count:
        // dynamic rendering uses the primary's layerCount carried on the
        // ExecuteCommands command (or the inline command), while render-pass
        // commands use the active framebuffer layers.  A render-pass
        // secondary that inherited a null framebuffer is validated here.
        uint32_t render_layers = 1;
        if (cc.dynamic_rendering) {
            render_layers =
                view_mask != 0 ? 1u : (cc.layer_count ? cc.layer_count : 1u);
        } else {
            render_layers = fb_arg && fb_arg->layers ? fb_arg->layers : 1u;
        }
        for (const ClearAttachmentRecord& rec : cc.clear_attachments) {
            for (uint32_t r = 0; r < rec.rects.size(); ++r) {
                const VkClearRect& cr = rec.rects[r];
                if (view_mask != 0 &&
                    (cr.baseArrayLayer != 0 || cr.layerCount != 1)) {
                    *error = "vkCmdClearAttachments: multiview requires "
                             "baseArrayLayer=0 and layerCount=1";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (cr.layerCount == 0 ||
                    cr.baseArrayLayer >= render_layers ||
                    cr.layerCount > render_layers - cr.baseArrayLayer) {
                    *error = "vkCmdClearAttachments: rect layer range " +
                             std::to_string(cr.baseArrayLayer) + "+" +
                             std::to_string(cr.layerCount) +
                             " is outside the " +
                             std::to_string(render_layers) +
                             " active rendered layer(s)";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
            const VkClearAttachment& a = rec.attachment;
            const bool color_aspect =
                (a.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
            VkImageView_T* target = nullptr;
            if (color_aspect) {
                if (cc.dynamic_rendering) {
                    if (a.colorAttachment >= fb_atts.size()) {
                        *error = "vkCmdClearAttachments: invalid "
                                 "dynamic colour attachment";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    target = fb_atts[a.colorAttachment];
                } else {
                    if (!sub || a.colorAttachment >= sub->colors.size()) {
                        *error = "vkCmdClearAttachments: invalid "
                                 "subpass colour attachment";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    const VkAttachmentReference& ref =
                        sub->colors[a.colorAttachment];
                    if (ref.attachment == VK_ATTACHMENT_UNUSED) {
                        continue;
                    }
                    if (ref.attachment >= fb_atts.size()) {
                        *error = "vkCmdClearAttachments: colour "
                                 "attachment is outside the framebuffer";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    target = fb_atts[ref.attachment];
                }
                if (!target || !target->image ||
                    !is_color_attachment_format(target->format)) {
                    *error = "vkCmdClearAttachments: invalid colour "
                             "attachment target";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            } else {
                if (cc.dynamic_rendering) {
                    target = cc.depth_view ? cc.depth_view
                                           : cc.stencil_view;
                } else {
                    if (!sub) {
                        *error = "vkCmdClearAttachments: missing active "
                                 "subpass";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (!sub->has_depth) continue;
                    const uint32_t da = sub->depth.attachment;
                    if (da >= fb_atts.size()) {
                        *error = "vkCmdClearAttachments: depth/stencil "
                                 "attachment is outside the framebuffer";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    target = fb_atts[da];
                }
                if (!target || !target->image ||
                    !is_depth_image_format(target->format)) {
                    *error = "vkCmdClearAttachments: invalid depth/stencil "
                             "attachment target";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
            VkImage_T* img = target->image;
            if (!color_aspect) {
                if (((a.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                     !format_has_depth_aspect(target->format)) ||
                    ((a.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                     !format_has_stencil_aspect(target->format))) {
                    *error = "vkCmdClearAttachments: aspectMask includes an "
                             "aspect absent from the depth/stencil attachment "
                             "format";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
            for (const VkClearRect& cr : rec.rects) {
                uint32_t bits = view_mask ? view_mask : 1u;
                const uint32_t rect_layers =
                    view_mask ? 1u : cr.layerCount;
                while (bits) {
                    const uint32_t view_index =
                        view_mask ? static_cast<uint32_t>(__builtin_ctz(bits))
                                  : 0u;
                    bits &= bits - 1;
                    for (uint32_t cl = 0; cl < rect_layers; ++cl) {
                        const uint32_t layer =
                            target->base_array_layer + view_index +
                            (view_mask ? 0u
                                       : cr.baseArrayLayer + cl);
                        const VkRect2D rrect = cr.rect;
                        const bool full_area = rect_is_full_image(img, rrect);
                        VkResult r;
                        if (color_aspect) {
                            if (device->backend->rtl_graphics() && full_area) {
                                r = execute_rtl_clear_color(
                                    device, img, a.clearValue.color, error,
                                    layer, target->format, target);
                            } else {
                                r = execute_clear_color_rect(
                                    device, img, a.clearValue.color, rrect,
                                    error, layer, target->format, target);
                            }
                        } else {
                            const bool clear_depth =
                                (a.aspectMask &
                                 VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                                format_has_depth_aspect(target->format);
                            const bool clear_stencil =
                                (a.aspectMask &
                                 VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                                format_has_stencil_aspect(target->format);
                            if (device->backend->rtl_graphics() && full_area) {
                                r = execute_rtl_clear_depth(
                                    device, img,
                                    a.clearValue.depthStencil.depth,
                                    static_cast<uint8_t>(
                                        a.clearValue.depthStencil.stencil),
                                    clear_depth, clear_stencil, error, layer,
                                    target->format, target);
                            } else {
                                r = execute_clear_depth_rect(
                                    device, img,
                                    a.clearValue.depthStencil.depth,
                                    static_cast<uint8_t>(
                                        a.clearValue.depthStencil.stencil),
                                    clear_depth, clear_stencil, rrect, error,
                                    layer, target->format, target);
                            }
                        }
                        if (r != VK_SUCCESS) return r;
                    }
                }
            }
        }
        return VK_SUCCESS;
    };
    for (size_t command_index = 0; command_index < cb->cmds.size();
         ++command_index) {
        const Cmd& c = cb->cmds[command_index];
        {
            std::string perr;
            if (!validate_cmd_protection(cb, c, &perr)) {
                *error = "protected memory access violation: " + perr;
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        ProtectedOperationScope protected_scope(cb->protected_cmdbuf);
        switch (c.kind) {
            case Cmd::Kind::Barrier:
                // Apply deferred layout transitions at their command-stream
                // position, then issue a real host fence so the barrier has
                // observable memory-barrier semantics.
                apply_image_transitions(c);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                {
                    const uint64_t start = gpu_start();
                    gpu_event("Barrier", start, aurora::trace::Args());
                }
                break;
            case Cmd::Kind::SetEvent: {
                VkResult r = exec_set_event(c);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::ResetEvent: {
                VkResult r = exec_reset_event(c);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::WaitEvents: {
                VkResult r = exec_wait_events(
                    c, deferred_wait_event != nullptr &&
                           command_index + 1 == cb->cmds.size());
                if (r != VK_SUCCESS) return r;
                if (deferred_wait_event && *deferred_wait_event)
                    return VK_SUCCESS;
                break;
            }
            case Cmd::Kind::Dispatch: {
                if (cond_skip) break;
                VkResult r = run_dispatch_cmd(c);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::CopyBuffer:
            {
                if (cond_skip) break;
                VkResult r =
                    execute_transfer_command(device, c, error);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::FillBuffer:
            {
                if (cond_skip) break;
                VkResult r =
                    execute_transfer_command(device, c, error);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::UpdateBuffer:
            {
                if (cond_skip) break;
                VkResult r =
                    execute_transfer_command(device, c, error);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::ClearColorImage:
            {
                if (cond_skip) break;
                VkResult r =
                    execute_transfer_command(device, c, error);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::ClearDepthStencilImage:
            {
                if (cond_skip) break;
                VkResult r =
                    execute_transfer_command(device, c, error);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::ClearAttachment: {
                if (cond_skip) break;
                for (const AttachmentClearOp& op : c.attachment_clears) {
                    if (!op.image || !is_obj(&op.image->h, ObjType::Image) ||
                        !op.image->bound) {
                        *error = "vkCmdClearAttachments: attachment image is "
                                 "not bound";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    const bool full_area =
                        rect_is_full_image(op.image, op.rect);
                    VkResult r;
                    if ((op.aspect & VK_IMAGE_ASPECT_COLOR_BIT) != 0) {
                        if (device->backend->rtl_graphics() && full_area) {
                            r = execute_rtl_clear_color(device, op.image,
                                                        op.color, error);
                        } else {
                            r = execute_clear_color_rect(device, op.image,
                                                         op.color, op.rect,
                                                         error);
                        }
                    } else {
                        const bool clear_depth =
                            (op.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                            format_has_depth_aspect(op.image->info.format);
                        const bool clear_stencil =
                            (op.aspect & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                            format_has_stencil_aspect(
                                op.image->info.format);
                        if (!clear_depth && !clear_stencil) {
                            *error = "vkCmdClearAttachments: image format %d "
                                     "has none of the requested aspects";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        if (device->backend->rtl_graphics() && full_area) {
                            r = execute_rtl_clear_depth(
                                device, op.image,
                                op.depth_stencil.depth,
                                static_cast<uint8_t>(
                                    op.depth_stencil.stencil),
                                clear_depth, clear_stencil, error);
                        } else {
                            r = execute_clear_depth_rect(
                                device, op.image,
                                op.depth_stencil.depth,
                                static_cast<uint8_t>(
                                    op.depth_stencil.stencil),
                                clear_depth, clear_stencil, op.rect, error);
                        }
                    }
                    if (r != VK_SUCCESS) return r;
                }
                break;
            }
            case Cmd::Kind::ClearAttachments: {
                if (cond_skip) break;
                VkResult r = run_clear_attachments_cmd(
                    c, exec_render_pass, exec_framebuffer, exec_subpass,
                    exec_fb_views);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::BeginRenderPass: {
                if (!c.framebuffer ||
                    !is_obj(&c.framebuffer->h, ObjType::Framebuffer) ||
                    !c.render_pass ||
                    !is_obj(&c.render_pass->h, ObjType::RenderPass)) {
                    *error = "vkCmdBeginRenderPass: invalid render pass or "
                             "framebuffer";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                // G6.9g.4: VK_SUBPASS_EXTERNAL source dependencies order the
                // render pass after prior submission work.  The synchronous
                // backends execute commands in order; issue the same host
                // fence used for subpass transitions so the dependency has
                // observable barrier semantics.
                for (const VkSubpassDependency& dep :
                     c.render_pass->dependencies) {
                    if (dep.srcSubpass == VK_SUBPASS_EXTERNAL) {
                        std::atomic_thread_fence(
                            std::memory_order_seq_cst);
                        break;
                    }
                }
                FramebufferViewSet rp_view_fallback;
                const FramebufferViewSet* rp_views = &c.fb_views;
                if (!c.has_fb_views) {
                    rp_view_fallback =
                        framebuffer_view_set(c.framebuffer);
                    rp_views = &rp_view_fallback;
                }
                VkRenderPass_T* rp = c.render_pass;
                if (rp_views->attachments.size() != rp->attachments.size()) {
                    *error = "vkCmdBeginRenderPass: framebuffer attachment "
                             "count does not match the render pass";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                exec_clear_values = c.clear_values;
                exec_pending_clear.assign(rp->attachments.size(), 0);
                for (uint32_t a = 0; a < rp->attachments.size(); ++a) {
                    VkImageView_T* view = rp_views->attachments[a];
                    if (!view || !is_obj(&view->h, ObjType::ImageView) ||
                        !view->image ||
                        !is_obj(&view->image->h, ObjType::Image) ||
                        !view->image->bound) {
                        *error = "vkCmdBeginRenderPass: attachment " +
                                 std::to_string(a) +
                                 " image is not bound";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    view->image->layout =
                        rp->attachments[a].desc.initialLayout;
                    const uint32_t roles = rp->attachments[a].roles;
                    if (roles != 0) {
                        // Attachment load semantics on the synchronous
                        // RefBackend/RTL SimBackend: only LOAD_OP_CLEAR
                        // writes attachment contents at load time.  LOAD and
                        // DONT_CARE use the direct backing store as-is, and
                        // VK_ATTACHMENT_LOAD_OP_NONE_EXT likewise skips any
                        // load/clear access (the untreated bytes are the
                        // permitted poison value inside the render pass).
                        // Store semantics: no separate store pass is needed
                        // because draws/clears/resolves write the backing
                        // store directly.  STORE_OP_NONE_EXT leaves untouched
                        // attachments unmodified and keeps rendered values
                        // when values were written (the DONT_CARE outcome).
                        const bool clear_color =
                            (roles & (kAttColor | kAttResolve)) != 0 &&
                            rp->attachments[a].desc.loadOp ==
                                VK_ATTACHMENT_LOAD_OP_CLEAR;
                        const bool depth_format =
                            is_depth_image_format(
                                rp->attachments[a].desc.format);
                        const bool clear_ds =
                            (roles & (kAttDepth | kAttDsResolve)) != 0 &&
                            depth_format &&
                            ((format_has_depth_aspect(
                                  rp->attachments[a].desc.format) &&
                              rp->attachments[a].desc.loadOp ==
                                  VK_ATTACHMENT_LOAD_OP_CLEAR) ||
                             (format_has_stencil_aspect(
                                  rp->attachments[a].desc.format) &&
                              rp->attachments[a].desc.stencilLoadOp ==
                                  VK_ATTACHMENT_LOAD_OP_CLEAR));
                        if (clear_color || clear_ds)
                            exec_pending_clear[a] =
                                rp->multiview ? rp->all_view_mask : 1u;
                    }
                }
                // Load operations for attachments whose first use is subpass
                // 0 (others execute at vkCmdNextSubpass when first used).
                VkResult cr = clear_subpass_attachments(
                    device, rp, *rp_views, c.framebuffer->layers, 0,
                    exec_clear_values, c.render_area, exec_pending_clear,
                    error);
                if (cr != VK_SUCCESS) return cr;
                // Transition attachment software layouts into the first
                // subpass reference layouts.
                {
                    const VkRenderSubpassDesc& first = rp->subpasses[0];
                    for (const VkAttachmentReference& ref : first.colors) {
                        if (ref.attachment == VK_ATTACHMENT_UNUSED) continue;
                        VkImage_T* img =
                            rp_views->attachments[ref.attachment]->image;
                        img->layout = ref.layout;
                    }
                    if (first.has_resolves)
                        for (const VkAttachmentReference& ref :
                             first.resolves) {
                            if (ref.attachment == VK_ATTACHMENT_UNUSED)
                                continue;
                            rp_views->attachments[ref.attachment]
                                ->image->layout = ref.layout;
                        }
                    if (first.has_depth) {
                        const VkAttachmentReference& dref = first.depth;
                        rp_views->attachments[dref.attachment]
                            ->image->layout = dref.layout;
                    }
                    if (first.ds_resolve.enabled &&
                        first.ds_resolve.attachment.attachment !=
                            VK_ATTACHMENT_UNUSED) {
                        const VkAttachmentReference& dref =
                            first.ds_resolve.attachment;
                        rp_views->attachments[dref.attachment]
                            ->image->layout = dref.layout;
                    }
                    for (const VkAttachmentReference& ref : first.inputs) {
                        if (ref.attachment == VK_ATTACHMENT_UNUSED) continue;
                        rp_views->attachments[ref.attachment]
                            ->image->layout = ref.layout;
                    }
                }
                exec_render_pass = rp;
                exec_framebuffer = c.framebuffer;
                exec_fb_views = *rp_views;
                exec_subpass = 0;
                exec_render_area = c.render_area;
                break;
            }
            case Cmd::Kind::NextSubpass: {
                if (!exec_render_pass || !exec_framebuffer ||
                    c.render_pass != exec_render_pass ||
                    c.framebuffer != exec_framebuffer) {
                    *error = "vkCmdNextSubpass: no matching active render "
                             "pass at execution time";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (c.next_subpass != exec_subpass + 1 ||
                    c.next_subpass >= exec_render_pass->subpasses.size()) {
                    *error = "vkCmdNextSubpass: invalid subpass transition";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                // Synchronous backends are already coherent between stages;
                // issue a real host fence so the subpass dependency has
                // observable barrier semantics.
                const uint64_t start = gpu_start();
                std::atomic_thread_fence(std::memory_order_seq_cst);
                VkResult rr = resolve_subpass_attachments(
                    device, exec_render_pass, exec_fb_views,
                    exec_framebuffer ? exec_framebuffer->layers : 1u,
                    exec_subpass, exec_render_area, error);
                if (rr != VK_SUCCESS) return rr;
                const VkRenderSubpassDesc& next =
                    exec_render_pass->subpasses[c.next_subpass];
                for (const VkAttachmentReference& ref : next.colors) {
                    if (ref.attachment == VK_ATTACHMENT_UNUSED) continue;
                    exec_fb_views.attachments[ref.attachment]
                        ->image->layout = ref.layout;
                }
                if (next.has_resolves)
                    for (const VkAttachmentReference& ref : next.resolves) {
                        if (ref.attachment == VK_ATTACHMENT_UNUSED) continue;
                        exec_fb_views.attachments[ref.attachment]
                            ->image->layout = ref.layout;
                    }
                if (next.has_depth) {
                    const VkAttachmentReference& dref = next.depth;
                    exec_fb_views.attachments[dref.attachment]
                        ->image->layout = dref.layout;
                }
                if (next.ds_resolve.enabled &&
                    next.ds_resolve.attachment.attachment !=
                        VK_ATTACHMENT_UNUSED) {
                    const VkAttachmentReference& dref =
                        next.ds_resolve.attachment;
                    exec_fb_views.attachments[dref.attachment]
                        ->image->layout = dref.layout;
                }
                for (const VkAttachmentReference& ref : next.inputs) {
                    if (ref.attachment == VK_ATTACHMENT_UNUSED) continue;
                    exec_fb_views.attachments[ref.attachment]
                        ->image->layout = ref.layout;
                }
                exec_subpass = c.next_subpass;
                VkResult cr = clear_subpass_attachments(
                    device, exec_render_pass, exec_fb_views,
                    exec_framebuffer ? exec_framebuffer->layers : 1u,
                    exec_subpass, exec_clear_values, exec_render_area,
                    exec_pending_clear, error);
                if (cr != VK_SUCCESS) return cr;
                gpu_event("NextSubpass", start,
                          aurora::trace::Args().num("subpass",
                                                    exec_subpass));
                break;
            }
            case Cmd::Kind::EndRenderPass: {
                FramebufferViewSet end_view_fallback;
                const FramebufferViewSet* end_views = &c.fb_views;
                if (!c.has_fb_views) {
                    if (c.framebuffer)
                        end_view_fallback =
                            framebuffer_view_set(c.framebuffer);
                    end_views = &end_view_fallback;
                }
                if (c.framebuffer && c.render_pass) {
                    VkRenderPass_T* rp = c.render_pass;
                    const uint32_t last_subpass = static_cast<uint32_t>(
                        rp->subpasses.size() - 1);
                    VkResult rr = resolve_subpass_attachments(
                        device, rp, *end_views,
                        c.framebuffer ? c.framebuffer->layers : 1u,
                        last_subpass, exec_render_area, error);
                    if (rr != VK_SUCCESS) return rr;
                    for (uint32_t a = 0; a < rp->attachments.size() &&
                                         a < end_views->attachments.size();
                         ++a) {
                        VkImageView_T* v = end_views->attachments[a];
                        if (v && v->image &&
                            is_obj(&v->image->h, ObjType::Image))
                            v->image->layout =
                                rp->attachments[a].desc.finalLayout;
                    }
                }
                // G6.9g.4: VK_SUBPASS_EXTERNAL destination dependencies order
                // later submission work after the pass (including resolves).
                if (c.render_pass) {
                    for (const VkSubpassDependency& dep :
                         c.render_pass->dependencies) {
                        if (dep.dstSubpass == VK_SUBPASS_EXTERNAL) {
                            std::atomic_thread_fence(
                                std::memory_order_seq_cst);
                            break;
                        }
                    }
                }
                exec_render_pass = nullptr;
                exec_framebuffer = nullptr;
                exec_fb_views = FramebufferViewSet{};
                exec_subpass = 0;
                exec_render_area = VkRect2D{};
                exec_clear_values.clear();
                exec_pending_clear.clear();
                break;
            }
            case Cmd::Kind::BeginRendering: {
                // Dynamic rendering shares the render-pass load/store
                // contract above: only LOAD_OP_CLEAR clears, and
                // VK_ATTACHMENT_LOAD_OP_NONE_EXT performs no load/clear
                // access.  STORE_OP_NONE_EXT has no deferred store operation;
                // untouched attachments stay unchanged and direct renders are
                // a permitted DONT_CARE result when writes occurred.
                auto for_each_render_layer = [&](auto&& fn) -> VkResult {
                    if (c.view_mask) {
                        uint32_t bits = c.view_mask;
                        while (bits) {
                            const uint32_t layer_off =
                                static_cast<uint32_t>(__builtin_ctz(bits));
                            bits &= bits - 1;
                            VkResult r = fn(layer_off);
                            if (r != VK_SUCCESS) return r;
                        }
                        return VK_SUCCESS;
                    }
                    const uint32_t layers =
                        c.layer_count ? c.layer_count : 1u;
                    for (uint32_t layer_off = 0; layer_off < layers;
                         ++layer_off) {
                        VkResult r = fn(layer_off);
                        if (r != VK_SUCCESS) return r;
                    }
                    return VK_SUCCESS;
                };
                for (size_t i = 0; i < c.color_views.size(); ++i) {
                    VkImageView_T* view = c.color_views[i];
                    if (!view ||
                        !is_obj(&view->h, ObjType::ImageView) ||
                        !view->image ||
                        !is_obj(&view->image->h, ObjType::Image)) {
                        *error = "vkCmdBeginRendering: invalid colour "
                                 "attachment " + std::to_string(i) + " view";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    VkImage_T* img = view->image;
                    if (!img->bound) {
                        *error = "vkCmdBeginRendering: colour attachment " +
                                 std::to_string(i) + " image is not bound";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (i < c.color_load_ops.size() &&
                        c.color_load_ops[i] == VK_ATTACHMENT_LOAD_OP_CLEAR) {
                        const VkClearColorValue clear =
                            i < c.clear_values.size()
                                ? c.clear_values[i].color
                                : c.clear_value.color;
                        const bool full_area =
                            rect_is_full_image(img, c.render_area);
                        // Dynamic-rendering clears cover every view-mask
                        // bit (multiview) or every framebuffer layer.
                        VkResult lr = for_each_render_layer(
                            [&](uint32_t layer_off) -> VkResult {
                                const uint32_t layer =
                                    view->base_array_layer + layer_off;
                                if (device->backend->rtl_graphics() &&
                                    full_area) {
                                    return execute_rtl_clear_color(
                                        device, img, clear, error, layer,
                                        view->format, view);
                                }
                                return execute_clear_color_rect(
                                    device, img, clear, c.render_area, error,
                                    layer, view->format, view);
                            });
                        if (lr != VK_SUCCESS) return lr;
                    }
                    img->layout =
                        i < c.color_layouts.size()
                            ? c.color_layouts[i]
                            : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                }
                if (c.has_depth) {
                    if (!c.depth_view ||
                        !is_obj(&c.depth_view->h, ObjType::ImageView) ||
                        !c.depth_view->image ||
                        !is_obj(&c.depth_view->image->h, ObjType::Image)) {
                        *error = "vkCmdBeginRendering: invalid depth attachment "
                                 "view";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    VkImage_T* depth_img = c.depth_view->image;
                    if (!depth_img->bound) {
                        *error = "vkCmdBeginRendering: depth attachment image "
                                 "is not bound";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (c.has_stencil) {
                        if (!c.stencil_view ||
                            !is_obj(&c.stencil_view->h, ObjType::ImageView) ||
                            c.stencil_view->image != depth_img) {
                            *error = "vkCmdBeginRendering: stencil attachment "
                                     "must share the depth image view";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                    }
                    const bool clear_depth =
                        format_has_depth_aspect(c.depth_view->format) &&
                        c.depth_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
                    const bool clear_stencil =
                        c.has_stencil &&
                        format_has_stencil_aspect(c.depth_view->format) &&
                        c.stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
                    if (clear_depth || clear_stencil) {
                        const float depth = c.depth_clear.depthStencil.depth;
                        const uint8_t stencil = static_cast<uint8_t>(
                            c.stencil_clear.depthStencil.stencil);
                        const bool full_area =
                            rect_is_full_image(depth_img, c.render_area);
                        VkResult lr = for_each_render_layer(
                            [&](uint32_t layer_off) -> VkResult {
                                const uint32_t layer =
                                    c.depth_view->base_array_layer + layer_off;
                                if (device->backend->rtl_graphics() &&
                                    full_area) {
                                    return execute_rtl_clear_depth(
                                        device, depth_img, depth, stencil,
                                        clear_depth, clear_stencil, error,
                                        layer, c.depth_view->format,
                                        c.depth_view);
                                }
                                return execute_clear_depth_rect(
                                    device, depth_img, depth, stencil,
                                    clear_depth, clear_stencil, c.render_area,
                                    error, layer, c.depth_view->format,
                                    c.depth_view);
                            });
                        if (lr != VK_SUCCESS) return lr;
                    }
                    depth_img->layout = c.depth_layout;
                } else if (c.has_stencil) {
                    // Standalone stencil-only attachment (S8_UINT): clear the
                    // stencil aspect directly without requiring a colour or
                    // depth target.
                    if (!c.stencil_view ||
                        !is_obj(&c.stencil_view->h, ObjType::ImageView) ||
                        !c.stencil_view->image ||
                        !is_obj(&c.stencil_view->image->h, ObjType::Image)) {
                        *error = "vkCmdBeginRendering: invalid stencil "
                                 "attachment view";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    VkImage_T* stencil_img = c.stencil_view->image;
                    if (!stencil_img->bound) {
                        *error = "vkCmdBeginRendering: stencil attachment image "
                                 "is not bound";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    const bool clear_stencil =
                        format_has_stencil_aspect(c.stencil_view->format) &&
                        c.stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
                    if (clear_stencil) {
                        const float depth = c.depth_clear.depthStencil.depth;
                        const uint8_t stencil = static_cast<uint8_t>(
                            c.stencil_clear.depthStencil.stencil);
                        const bool full_area =
                            rect_is_full_image(stencil_img, c.render_area);
                        VkResult lr = for_each_render_layer(
                            [&](uint32_t layer_off) -> VkResult {
                                const uint32_t layer =
                                    c.stencil_view->base_array_layer +
                                    layer_off;
                                if (device->backend->rtl_graphics() &&
                                    full_area) {
                                    return execute_rtl_clear_depth(
                                        device, stencil_img, depth, stencil,
                                        false, true, error, layer,
                                        c.stencil_view->format,
                                        c.stencil_view);
                                }
                                return execute_clear_depth_rect(
                                    device, stencil_img, depth, stencil, false,
                                    true, c.render_area, error, layer,
                                    c.stencil_view->format, c.stencil_view);
                            });
                        if (lr != VK_SUCCESS) return lr;
                    }
                    stencil_img->layout = c.stencil_layout;
                }
                exec_dynamic_rendering = true;
                break;
            }
            case Cmd::Kind::EndRendering: {
                auto for_each_render_layer = [&](auto&& fn) -> VkResult {
                    if (c.view_mask) {
                        uint32_t bits = c.view_mask;
                        while (bits) {
                            const uint32_t layer_off =
                                static_cast<uint32_t>(__builtin_ctz(bits));
                            bits &= bits - 1;
                            VkResult r = fn(layer_off);
                            if (r != VK_SUCCESS) return r;
                        }
                        return VK_SUCCESS;
                    }
                    const uint32_t layers =
                        c.layer_count ? c.layer_count : 1u;
                    for (uint32_t layer_off = 0; layer_off < layers;
                         ++layer_off) {
                        VkResult r = fn(layer_off);
                        if (r != VK_SUCCESS) return r;
                    }
                    return VK_SUCCESS;
                };
                if (!c.color_resolve_views.empty()) {
                    if (c.color_resolve_views.size() != c.color_views.size() ||
                        c.color_resolve_layouts.size() !=
                            c.color_resolve_views.size()) {
                        *error = "vkCmdEndRendering: invalid dynamic colour "
                                 "resolve attachments";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    std::vector<VkImage_T*> srcs, dsts;
                    std::vector<VkFormat> src_formats, dst_formats;
                    std::vector<VkImageView_T*> src_views, dst_views;
                    srcs.reserve(c.color_views.size());
                    dsts.reserve(c.color_views.size());
                    for (size_t i = 0; i < c.color_views.size(); ++i) {
                        VkImageView_T* cv = c.color_views[i];
                        VkImageView_T* rv = c.color_resolve_views[i];
                        if (!cv || !is_obj(&cv->h, ObjType::ImageView) ||
                            !cv->image ||
                            !is_obj(&cv->image->h, ObjType::Image) ||
                            !cv->image->bound) {
                            *error = "vkCmdEndRendering: invalid dynamic "
                                     "colour resolve attachment " +
                                     std::to_string(i);
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        if (!rv) continue;  // partial resolve: NONE slot
                        if (!is_obj(&rv->h, ObjType::ImageView) ||
                            !rv->image ||
                            !is_obj(&rv->image->h, ObjType::Image) ||
                            !rv->image->bound) {
                            *error = "vkCmdEndRendering: invalid dynamic "
                                     "colour resolve attachment " +
                                     std::to_string(i);
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        srcs.push_back(cv->image);
                        dsts.push_back(rv->image);
                        src_formats.push_back(cv->format);
                        dst_formats.push_back(rv->format);
                        src_views.push_back(cv);
                        dst_views.push_back(rv);
                    }
                    if (!srcs.empty()) {
                        const bool full_area =
                            rect_is_full_image(srcs[0], c.render_area);
                        if (device->backend->rtl_graphics() && full_area) {
                            const uint32_t msaa_samples =
                                image_sample_count(srcs[0]);
                            VkResult lr = for_each_render_layer(
                                [&](uint32_t layer_off) -> VkResult {
                                    std::vector<uint32_t> sl(srcs.size()),
                                        dl(dsts.size());
                                    for (size_t k = 0; k < srcs.size(); ++k) {
                                        sl[k] = src_views[k]->base_array_layer +
                                                layer_off;
                                        dl[k] = dst_views[k]->base_array_layer +
                                                layer_off;
                                    }
                                    return execute_rtl_resolve_color_job(
                                        device, srcs, dsts, msaa_samples,
                                        error, &src_formats, &dst_formats, sl,
                                        dl);
                                });
                            if (lr != VK_SUCCESS) return lr;
                        } else {
                            VkResult lr = for_each_render_layer(
                                [&](uint32_t layer_off) -> VkResult {
                                    for (size_t k = 0; k < srcs.size(); ++k) {
                                        const uint32_t sl =
                                            src_views[k]->base_array_layer +
                                            layer_off;
                                        const uint32_t dl =
                                            dst_views[k]->base_array_layer +
                                            layer_off;
                                        VkResult r = execute_resolve_color_rect(
                                            device, srcs[k], dsts[k],
                                            c.render_area, error,
                                            src_formats[k], dst_formats[k], sl,
                                            dl);
                                        if (r != VK_SUCCESS) return r;
                                    }
                                    return VK_SUCCESS;
                                });
                            if (lr != VK_SUCCESS) return lr;
                        }
                    }
                    for (size_t i = 0; i < c.color_resolve_views.size(); ++i)
                        if (c.color_resolve_views[i])
                            c.color_resolve_views[i]->image->layout =
                                c.color_resolve_layouts[i];
                }
                if (c.depth_resolve_mode != 0 ||
                    c.stencil_resolve_mode != 0) {
                    VkImageView_T* rview = c.depth_resolve_mode != 0
                                               ? c.depth_resolve_view
                                               : c.stencil_resolve_view;
                    VkImageLayout rlayout = c.depth_resolve_mode != 0
                                                ? c.depth_resolve_layout
                                                : c.stencil_resolve_layout;
                    VkImage_T* dsrc = c.depth_view ? c.depth_view->image
                                                   : nullptr;
                    VkImage_T* ddst = rview ? rview->image : nullptr;
                    if (c.depth_resolve_mode != 0 &&
                        c.stencil_resolve_mode != 0 &&
                        (c.depth_resolve_view != c.stencil_resolve_view ||
                         (!device->separate_depth_stencil_layouts &&
                          c.depth_resolve_layout !=
                              c.stencil_resolve_layout))) {
                        *error = "vkCmdEndRendering: depth and stencil resolve "
                                 "must share one resolve attachment";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (!dsrc || !ddst ||
                        !is_obj(&dsrc->h, ObjType::Image) ||
                        !ddst->bound ||
                        !is_obj(&ddst->h, ObjType::Image)) {
                        *error = "vkCmdEndRendering: invalid dynamic "
                                 "depth/stencil resolve attachment";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    const uint32_t src_base_layer =
                        c.depth_view ? c.depth_view->base_array_layer : 0u;
                    const uint32_t dst_base_layer =
                        rview ? rview->base_array_layer : 0u;
                    VkResult r = for_each_render_layer(
                        [&](uint32_t layer_off) -> VkResult {
                            return execute_resolve_depth_stencil(
                                device, dsrc, ddst, c.depth_resolve_mode,
                                c.stencil_resolve_mode, c.render_area, error,
                                src_base_layer + layer_off,
                                dst_base_layer + layer_off);
                        });
                    if (r != VK_SUCCESS) return r;
                    ddst->layout = rlayout;
                }
                for (size_t i = 0; i < c.color_views.size(); ++i) {
                    VkImageView_T* view = c.color_views[i];
                    if (view && is_obj(&view->h, ObjType::ImageView) &&
                        view->image &&
                        is_obj(&view->image->h, ObjType::Image)) {
                        view->image->layout =
                            i < c.color_layouts.size()
                                ? c.color_layouts[i]
                                : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    }
                }
                if (c.has_depth && c.depth_view &&
                    is_obj(&c.depth_view->h, ObjType::ImageView) &&
                    c.depth_view->image &&
                    is_obj(&c.depth_view->image->h, ObjType::Image)) {
                    c.depth_view->image->layout = c.depth_layout;
                } else if (c.has_stencil && c.stencil_view &&
                    is_obj(&c.stencil_view->h, ObjType::ImageView) &&
                    c.stencil_view->image &&
                    is_obj(&c.stencil_view->image->h, ObjType::Image)) {
                    c.stencil_view->image->layout = c.stencil_layout;
                }
                exec_dynamic_rendering = false;
                break;
            }
            case Cmd::Kind::CopyImage:
            {
                if (cond_skip) break;
                VkResult r =
                    execute_transfer_command(device, c, error);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::BlitImage:
            {
                if (cond_skip) break;
                VkResult r =
                    execute_transfer_command(device, c, error);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::ResolveImage:
            {
                if (cond_skip) break;
                VkResult r =
                    execute_transfer_command(device, c, error);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::WriteTimestamp: {
                VkResult r = exec_write_timestamp(c);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::BeginConditionalRendering: {
                VkResult r = exec_begin_conditional(c);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::EndConditionalRendering: {
                VkResult r = exec_end_conditional();
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::CopyQueryPoolResults: {
                VkResult r = exec_copy_query_pool_results(c);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::BeginQuery: {
                VkResult r = exec_begin_query(c);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::EndQuery: {
                VkResult r = exec_end_query(c);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::ResetQueryPool: {
                VkResult r = exec_reset_query_pool(c);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::Draw: {
                if (cond_skip) break;
                VkResult r = run_draw_cmd(c);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::ExecuteCommands: {
                if (c.non_rendering_execute) {
                    if (exec_render_pass || exec_dynamic_rendering) {
                        *error = "vkCmdExecuteCommands: a non-rendering "
                                 "secondary was recorded for execution outside "
                                 "a render pass";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    // Validate the whole list before executing anything so a
                    // destroyed/re-recorded secondary cannot leave partial
                    // synchronization or query state.
                    for (uint32_t si = 0; si < c.secondary_cmds.size();
                         ++si) {
                        VkCommandBuffer_T* sec = c.secondary_cmds[si];
                        if (!sec ||
                            !is_obj(&sec->h, ObjType::CommandBuffer) ||
                            !sec->is_secondary || sec->recording ||
                            !sec->executable) {
                            *error = "vkCmdExecuteCommands: a non-rendering "
                                     "secondary command buffer was destroyed "
                                     "or re-recorded before submission";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        if (sec->device != device ||
                            !sec->inherited_non_rendering) {
                            *error = "vkCmdExecuteCommands: non-rendering "
                                     "secondary command buffer device or "
                                     "inheritance mismatch";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        if (!validate_secondary_query_inheritance(
                                sec, "vkCmdExecuteCommands"))
                            return VK_ERROR_INITIALIZATION_FAILED;
                        if (!validate_secondary_conditional(
                                sec, "vkCmdExecuteCommands", si))
                            return VK_ERROR_INITIALIZATION_FAILED;
                        for (const Cmd& sc : sec->cmds) {
                            if (sc.kind == Cmd::Kind::Dispatch) {
                                if (sc.indirect || !sc.pipeline ||
                                    !is_obj(&sc.pipeline->h,
                                            ObjType::Pipeline) ||
                                    sc.pipeline->kind !=
                                        PipelineKind::Compute ||
                                    sc.pipeline->device != device) {
                                    *error = "vkCmdExecuteCommands: "
                                             "non-rendering secondary has an "
                                             "invalid compute dispatch "
                                             "pipeline";
                                    return VK_ERROR_INITIALIZATION_FAILED;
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
                                sc.kind !=
                                    Cmd::Kind::BeginConditionalRendering &&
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
                                *error = "vkCmdExecuteCommands: "
                                         "non-rendering secondary contains an "
                                         "unsupported command";
                                return VK_ERROR_INITIALIZATION_FAILED;
                            }
                        }
                    }
                    for (VkCommandBuffer_T* sec : c.secondary_cmds) {
                        for (const Cmd& sc : sec->cmds) {
                            switch (sc.kind) {
                                case Cmd::Kind::Barrier: {
                                    for (const Cmd::ImageLayoutTransition& t :
                                         sc.image_layout_transitions) {
                                        if (t.image &&
                                            is_obj(&t.image->h,
                                                   ObjType::Image))
                                            t.image->layout = t.layout;
                                    }
                                    std::atomic_thread_fence(
                                        std::memory_order_seq_cst);
                                    const uint64_t start = gpu_start();
                                    gpu_event("Barrier", start,
                                              aurora::trace::Args());
                                    break;
                                }
                                case Cmd::Kind::SetEvent: {
                                    VkResult r = exec_set_event(sc);
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                case Cmd::Kind::ResetEvent: {
                                    VkResult r = exec_reset_event(sc);
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                case Cmd::Kind::WaitEvents: {
                                    VkResult r = exec_wait_events(sc, false);
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                case Cmd::Kind::BeginQuery: {
                                    VkResult r = exec_begin_query(sc);
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                case Cmd::Kind::EndQuery: {
                                    VkResult r = exec_end_query(sc);
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                case Cmd::Kind::WriteTimestamp: {
                                    VkResult r = exec_write_timestamp(sc);
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                case Cmd::Kind::Dispatch: {
                                    if (cond_skip) break;
                                    VkResult r = run_dispatch_cmd(sc);
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                case Cmd::Kind::CopyBuffer:
                                case Cmd::Kind::FillBuffer:
                                case Cmd::Kind::UpdateBuffer:
                                case Cmd::Kind::CopyImageToBuffer:
                                case Cmd::Kind::CopyBufferToImage:
                                case Cmd::Kind::CopyImage:
                                case Cmd::Kind::BlitImage:
                                case Cmd::Kind::ResolveImage:
                                case Cmd::Kind::ClearColorImage:
                                case Cmd::Kind::ClearDepthStencilImage: {
                                    if (cond_skip) break;
                                    VkResult r = execute_transfer_command(
                                        device, sc, error);
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                case Cmd::Kind::ResetQueryPool: {
                                    VkResult r = exec_reset_query_pool(sc);
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                case Cmd::Kind::CopyQueryPoolResults: {
                                    VkResult r =
                                        exec_copy_query_pool_results(sc);
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                case Cmd::Kind::BeginConditionalRendering: {
                                    VkResult r = exec_begin_conditional(sc);
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                case Cmd::Kind::EndConditionalRendering: {
                                    VkResult r = exec_end_conditional();
                                    if (r != VK_SUCCESS) return r;
                                    break;
                                }
                                default:
                                    *error = "vkCmdExecuteCommands: "
                                             "non-rendering secondary contains "
                                             "an unsupported command";
                                    return VK_ERROR_INITIALIZATION_FAILED;
                            }
                        }
                    }
                    break;
                }
                if (c.dynamic_rendering) {
                    if (!exec_dynamic_rendering) {
                        *error = "vkCmdExecuteCommands: no active dynamic "
                                 "rendering at execution time";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    VkImage_T* exec_anchor = nullptr;
                    if (!c.color_views.empty() && c.color_views[0]) {
                        if (!c.color_views[0]->image ||
                            !is_obj(&c.color_views[0]->image->h,
                                    ObjType::Image)) {
                            *error = "vkCmdExecuteCommands: invalid dynamic "
                                     "rendering colour attachment at "
                                     "execution";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        exec_anchor = c.color_views[0]->image;
                    } else if (c.has_depth && c.depth_view) {
                        exec_anchor = c.depth_view->image;
                    } else if (c.has_stencil && c.stencil_view) {
                        exec_anchor = c.stencil_view->image;
                    }
                    if (!exec_anchor || !exec_anchor->bound) {
                        *error = "vkCmdExecuteCommands: dynamic rendering has "
                                 "no valid attachment target at execution";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    const VkSampleCountFlagBits active_samples =
                        exec_anchor->info.samples;
                    const VkFormat want_depth =
                        c.has_depth ? c.depth_format : VK_FORMAT_UNDEFINED;
                    const VkFormat want_stencil =
                        c.has_stencil ? c.depth_format : VK_FORMAT_UNDEFINED;
                    // Validate the entire list (and every recorded command)
                    // before executing any command, so a destroyed or
                    // re-recorded secondary cannot leave partial output.
                    for (uint32_t si = 0; si < c.secondary_cmds.size();
                         ++si) {
                        VkCommandBuffer_T* sec = c.secondary_cmds[si];
                        if (!sec ||
                            !is_obj(&sec->h, ObjType::CommandBuffer) ||
                            !sec->is_secondary || sec->recording ||
                            !sec->executable) {
                            *error = "vkCmdExecuteCommands: a secondary "
                                     "command buffer was destroyed or "
                                     "re-recorded before submission";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        if (sec->device != device) {
                            *error = "vkCmdExecuteCommands: secondary command "
                                     "buffer belongs to a different device";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        if (!sec->inherited_dynamic_rendering ||
                            sec->inherited_render_pass != nullptr ||
                            sec->inherited_framebuffer != nullptr ||
                            sec->inherited_rendering_flags !=
                                (c.rendering_flags &
                                 ~VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) ||
                            sec->inherited_view_mask != c.view_mask) {
                            *error = "vkCmdExecuteCommands: secondary command "
                                     "buffer dynamic-rendering inheritance "
                                     "does not match the active rendering";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        if (sec->inherited_color_formats !=
                                c.color_formats ||
                            sec->inherited_depth_format != want_depth ||
                            sec->inherited_stencil_format != want_stencil ||
                            sec->inherited_samples != active_samples) {
                            *error = "vkCmdExecuteCommands: secondary command "
                                     "buffer inherited attachment formats or "
                                     "sample count do not match the active "
                                     "dynamic rendering";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        if (!validate_secondary_query_inheritance(
                                sec, "vkCmdExecuteCommands"))
                            return VK_ERROR_INITIALIZATION_FAILED;
                        if (!validate_secondary_conditional(
                                sec, "vkCmdExecuteCommands", si))
                            return VK_ERROR_INITIALIZATION_FAILED;
                        for (const Cmd& sc : sec->cmds) {
                            if (sc.kind == Cmd::Kind::BeginQuery ||
                                sc.kind == Cmd::Kind::EndQuery ||
                                sc.kind == Cmd::Kind::WriteTimestamp ||
                                sc.kind ==
                                    Cmd::Kind::BeginConditionalRendering ||
                                sc.kind == Cmd::Kind::EndConditionalRendering)
                                continue;
                            if (sc.kind == Cmd::Kind::ClearAttachments) {
                                if (!sc.dynamic_rendering ||
                                    sc.render_pass != nullptr ||
                                    sc.framebuffer != nullptr ||
                                    sc.subpass != 0) {
                                    *error = "vkCmdExecuteCommands: dynamic "
                                             "rendering secondary clear is "
                                             "not recorded for the inherited "
                                             "rendering";
                                    return VK_ERROR_INITIALIZATION_FAILED;
                                }
                                continue;
                            }
                            if (sc.kind != Cmd::Kind::Draw ||
                                !sc.dynamic_rendering ||
                                sc.render_pass != nullptr ||
                                sc.framebuffer != nullptr ||
                                sc.subpass != 0) {
                                *error = "vkCmdExecuteCommands: dynamic "
                                         "rendering secondary contains an "
                                         "unsupported command";
                                return VK_ERROR_INITIALIZATION_FAILED;
                            }
                            if (!sc.pipeline ||
                                !is_obj(&sc.pipeline->h,
                                        ObjType::Pipeline) ||
                                !sc.pipeline->dynamic_rendering ||
                                sc.pipeline->device != device ||
                                sc.pipeline->dynamic_color_formats !=
                                    c.color_formats ||
                                sc.pipeline->dynamic_depth_format !=
                                    want_depth ||
                                sc.pipeline->dynamic_stencil_format !=
                                    want_stencil ||
                                sc.pipeline->dynamic_samples !=
                                    active_samples ||
                                sc.pipeline->dynamic_view_mask !=
                                    c.view_mask) {
                                *error = "vkCmdExecuteCommands: dynamic "
                                         "rendering secondary draw pipeline "
                                         "is invalid or incompatible";
                                return VK_ERROR_INITIALIZATION_FAILED;
                            }
                        }
                    }
                    for (VkCommandBuffer_T* sec : c.secondary_cmds) {
                        for (const Cmd& sc : sec->cmds) {
                            if (sc.kind == Cmd::Kind::BeginQuery) {
                                VkResult r = exec_begin_query(sc);
                                if (r != VK_SUCCESS) return r;
                                continue;
                            }
                            if (sc.kind == Cmd::Kind::EndQuery) {
                                VkResult r = exec_end_query(sc);
                                if (r != VK_SUCCESS) return r;
                                continue;
                            }
                            if (sc.kind == Cmd::Kind::WriteTimestamp) {
                                VkResult r = exec_write_timestamp(sc);
                                if (r != VK_SUCCESS) return r;
                                continue;
                            }
                            if (sc.kind ==
                                Cmd::Kind::BeginConditionalRendering) {
                                VkResult r = exec_begin_conditional(sc);
                                if (r != VK_SUCCESS) return r;
                                continue;
                            }
                            if (sc.kind == Cmd::Kind::EndConditionalRendering) {
                                VkResult r = exec_end_conditional();
                                if (r != VK_SUCCESS) return r;
                                continue;
                            }
                            if (sc.kind == Cmd::Kind::ClearAttachments) {
                                if (cond_skip) continue;
                                Cmd eff = sc;
                                eff.dynamic_rendering = true;
                                eff.render_pass = nullptr;
                                eff.framebuffer = nullptr;
                                eff.subpass = 0;
                                eff.color_views = c.color_views;
                                eff.depth_view = c.depth_view;
                                eff.stencil_view = c.stencil_view;
                                eff.has_depth = c.has_depth;
                                eff.has_stencil = c.has_stencil;
                                eff.view_mask = c.view_mask;
                                eff.layer_count = c.layer_count;
                                if (c.has_render_area) {
                                    eff.has_render_area = true;
                                    eff.render_area = c.render_area;
                                }
                                VkResult r = run_clear_attachments_cmd(
                                    eff, nullptr, nullptr, 0,
                                    FramebufferViewSet{});
                                if (r != VK_SUCCESS) return r;
                                continue;
                            }
                            if (cond_skip) continue;
                            Cmd eff = sc;
                            eff.dynamic_rendering = true;
                            eff.render_pass = nullptr;
                            eff.framebuffer = nullptr;
                            eff.subpass = 0;
                            eff.render_area = c.render_area;
                            eff.color_views = c.color_views;
                            eff.color_formats = c.color_formats;
                            eff.color_layouts = c.color_layouts;
                            eff.color_resolve_views = c.color_resolve_views;
                            eff.color_resolve_layouts =
                                c.color_resolve_layouts;
                            eff.depth_view = c.depth_view;
                            eff.has_depth = c.has_depth;
                            eff.depth_layout = c.depth_layout;
                            eff.stencil_view = c.stencil_view;
                            eff.has_stencil = c.has_stencil;
                            eff.stencil_layout = c.stencil_layout;
                            eff.depth_format = c.depth_format;
                            eff.view_mask = c.view_mask;
                            eff.layer_count = c.layer_count;
                            if (c.has_render_area) {
                                eff.has_render_area = true;
                                eff.render_area = c.render_area;
                            }
                            VkResult r = run_draw_cmd(eff);
                            if (r != VK_SUCCESS) return r;
                        }
                    }
                    break;
                }
                if (!exec_render_pass || !exec_framebuffer) {
                    *error = "vkCmdExecuteCommands: no active render pass at "
                             "execution time";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                // Validate the entire list before executing any secondary
                // command so execution-time errors cannot leave partial
                // output or partial query state.
                for (uint32_t si = 0; si < c.secondary_cmds.size(); ++si) {
                    VkCommandBuffer_T* sec = c.secondary_cmds[si];
                    if (!sec ||
                        !is_obj(&sec->h, ObjType::CommandBuffer) ||
                        !sec->is_secondary || sec->recording ||
                        !sec->executable) {
                        *error = "vkCmdExecuteCommands: a secondary command "
                                 "buffer was destroyed or re-recorded before "
                                 "submission";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (sec->device != device) {
                        *error = "vkCmdExecuteCommands: secondary command "
                                 "buffer belongs to a different device";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (sec->inherited_render_pass != exec_render_pass) {
                        *error = "vkCmdExecuteCommands: secondary command "
                                 "buffer inheritance does not match the "
                                 "active render pass";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (sec->inherited_framebuffer &&
                        exec_framebuffer &&
                        sec->inherited_framebuffer->layers !=
                            exec_framebuffer->layers) {
                        *error = "vkCmdExecuteCommands: secondary command "
                                 "buffer inherited framebuffer layer count "
                                 "does not match the active framebuffer "
                                 "layer count";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (sec->inherited_framebuffer &&
                        sec->inherited_framebuffer != exec_framebuffer) {
                        *error = "vkCmdExecuteCommands: secondary command "
                                 "buffer framebuffer does not match the "
                                 "active framebuffer";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (sec->inherited_subpass != exec_subpass) {
                        *error = "vkCmdExecuteCommands: secondary command "
                                 "buffer subpass does not match the active "
                                 "subpass";
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    if (!validate_secondary_query_inheritance(
                            sec, "vkCmdExecuteCommands"))
                        return VK_ERROR_INITIALIZATION_FAILED;
                    if (!validate_secondary_conditional(
                            sec, "vkCmdExecuteCommands", si))
                        return VK_ERROR_INITIALIZATION_FAILED;
                    for (const Cmd& sc : sec->cmds) {
                        if (sc.kind == Cmd::Kind::BeginQuery ||
                            sc.kind == Cmd::Kind::EndQuery ||
                            sc.kind == Cmd::Kind::WriteTimestamp ||
                            sc.kind ==
                                Cmd::Kind::BeginConditionalRendering ||
                            sc.kind == Cmd::Kind::EndConditionalRendering)
                            continue;
                        if (sc.kind != Cmd::Kind::Draw &&
                            sc.kind != Cmd::Kind::ClearAttachments) {
                            *error = "vkCmdExecuteCommands: secondary command "
                                     "buffer contains an unsupported command";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                        VkFramebuffer_T* eff_fb =
                            sc.framebuffer ? sc.framebuffer : exec_framebuffer;
                        if (sc.render_pass != exec_render_pass ||
                            eff_fb != exec_framebuffer ||
                            sc.subpass != exec_subpass) {
                            *error = "vkCmdExecuteCommands: secondary command "
                                     "buffer draw target does not match the "
                                     "active render pass/subpass/framebuffer";
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                    }
                }
                for (VkCommandBuffer_T* sec : c.secondary_cmds) {
                    for (const Cmd& sc : sec->cmds) {
                        if (sc.kind == Cmd::Kind::BeginQuery) {
                            VkResult r = exec_begin_query(sc);
                            if (r != VK_SUCCESS) return r;
                            continue;
                        }
                        if (sc.kind == Cmd::Kind::EndQuery) {
                            VkResult r = exec_end_query(sc);
                            if (r != VK_SUCCESS) return r;
                            continue;
                        }
                        if (sc.kind == Cmd::Kind::WriteTimestamp) {
                            VkResult r = exec_write_timestamp(sc);
                            if (r != VK_SUCCESS) return r;
                            continue;
                        }
                        if (sc.kind ==
                            Cmd::Kind::BeginConditionalRendering) {
                            VkResult r = exec_begin_conditional(sc);
                            if (r != VK_SUCCESS) return r;
                            continue;
                        }
                        if (sc.kind == Cmd::Kind::EndConditionalRendering) {
                            VkResult r = exec_end_conditional();
                            if (r != VK_SUCCESS) return r;
                            continue;
                        }
                        if (cond_skip) continue;
                        if (sc.kind == Cmd::Kind::ClearAttachments) {
                            Cmd eff = sc;
                            if (!eff.framebuffer)
                                eff.framebuffer = exec_framebuffer;
                            eff.render_pass = exec_render_pass;
                            eff.subpass = exec_subpass;
                            eff.fb_views = exec_fb_views;
                            eff.has_fb_views = true;
                            eff.layer_count =
                                exec_framebuffer ? exec_framebuffer->layers
                                                 : 1u;
                            if (c.has_render_area) {
                                eff.has_render_area = true;
                                eff.render_area = c.render_area;
                            }
                            VkResult r = run_clear_attachments_cmd(
                                eff, exec_render_pass, exec_framebuffer,
                                exec_subpass, exec_fb_views);
                            if (r != VK_SUCCESS) return r;
                            continue;
                        }
                        Cmd eff = sc;
                        if (!eff.framebuffer) eff.framebuffer = exec_framebuffer;
                        // The active render pass instance owns the resolved
                        // attachment views; this is essential for imageless
                        // framebuffers reused with different view sets.
                        eff.fb_views = exec_fb_views;
                        eff.has_fb_views = true;
                        if (c.has_render_area) {
                            eff.has_render_area = true;
                            eff.render_area = c.render_area;
                        }
                        VkResult r = run_draw_cmd(eff);
                        if (r != VK_SUCCESS) return r;
                    }
                }
                break;
            }
            case Cmd::Kind::CopyImageToBuffer:
            case Cmd::Kind::CopyBufferToImage:
            {
                if (cond_skip) break;
                VkResult r =
                    execute_transfer_command(device, c, error);
                if (r != VK_SUCCESS) return r;
                break;
            }
        }
    }
    if (any_query_active(&qstate)) {
        *error = "query was not ended before the command buffer completed";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cond_active) {
        *error = "conditional rendering was not ended before the command "
                 "buffer completed";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return VK_SUCCESS;
}

bool buffer_range_ok(const VkBuffer_T* b, uint64_t offset, uint64_t size) {
    if (!b || !b->bound) return false;
    if (offset > b->size) return false;
    return size <= b->size - offset;
}


}  // namespace aurora_icd
