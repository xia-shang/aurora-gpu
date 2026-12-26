// VK_KHR_copy_commands2 / Vulkan 1.3 copy command entry points.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

// ---------------------------------------------------------------------------
// VK_KHR_copy_commands2 / Vulkan 1.3 copy command entry points
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer2(
    VkCommandBuffer commandBuffer, const VkCopyBufferInfo2* pCopyBufferInfo) {
    aurora::trace::Span trace_span(
        "vkCmdCopyBuffer2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pCopyBufferInfo ? pCopyBufferInfo->regionCount : 0));
    if (!check_recording(commandBuffer, "vkCmdCopyBuffer2")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdCopyBuffer2")) return;
    if (!pCopyBufferInfo ||
        pCopyBufferInfo->sType != VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2) {
        ICD_ERROR("vkCmdCopyBuffer2: null pCopyBufferInfo or bad sType");
        return;
    }
    if (!validate_copy_pnext(pCopyBufferInfo->pNext, "vkCmdCopyBuffer2"))
        return;
    if (pCopyBufferInfo->regionCount > 0 && !pCopyBufferInfo->pRegions) {
        ICD_ERROR("vkCmdCopyBuffer2: regionCount %u with a null pRegions",
                  pCopyBufferInfo->regionCount);
        return;
    }
    std::vector<VkBufferCopy> regions;
    regions.reserve(pCopyBufferInfo->regionCount);
    for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; ++i) {
        const VkBufferCopy2& r = pCopyBufferInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                                       "vkCmdCopyBuffer2", i))
            return;
        if (!validate_copy_pnext(r.pNext, "vkCmdCopyBuffer2 region")) return;
        VkBufferCopy out{};
        out.srcOffset = r.srcOffset;
        out.dstOffset = r.dstOffset;
        out.size = r.size;
        regions.push_back(out);
    }
    record_buffer_copy(commandBuffer,
                       reinterpret_cast<VkBuffer_T*>(
                           pCopyBufferInfo->srcBuffer),
                       reinterpret_cast<VkBuffer_T*>(
                           pCopyBufferInfo->dstBuffer),
                       regions, "vkCmdCopyBuffer2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage2(
    VkCommandBuffer commandBuffer, const VkCopyImageInfo2* pCopyImageInfo) {
    aurora::trace::Span trace_span(
        "vkCmdCopyImage2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pCopyImageInfo ? pCopyImageInfo->regionCount : 0));
    if (!check_recording(commandBuffer, "vkCmdCopyImage2")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdCopyImage2")) return;
    if (!pCopyImageInfo ||
        pCopyImageInfo->sType != VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2) {
        ICD_ERROR("vkCmdCopyImage2: null pCopyImageInfo or bad sType");
        return;
    }
    if (!validate_copy_pnext(pCopyImageInfo->pNext, "vkCmdCopyImage2"))
        return;
    if (pCopyImageInfo->regionCount == 0 || !pCopyImageInfo->pRegions) {
        ICD_ERROR("vkCmdCopyImage2: null or empty region list");
        return;
    }
    std::vector<ImageCopyRegion> regions;
    regions.reserve(pCopyImageInfo->regionCount);
    for (uint32_t i = 0; i < pCopyImageInfo->regionCount; ++i) {
        const VkImageCopy2& r = pCopyImageInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_IMAGE_COPY_2,
                                       "vkCmdCopyImage2", i))
            return;
        if (!validate_copy_pnext(r.pNext, "vkCmdCopyImage2 region")) return;
        ImageCopyRegion out;
        out.src_subresource = r.srcSubresource;
        out.src_offset = r.srcOffset;
        out.dst_subresource = r.dstSubresource;
        out.dst_offset = r.dstOffset;
        out.extent = r.extent;
        regions.push_back(out);
    }
    record_copy_image(
        commandBuffer, reinterpret_cast<VkImage_T*>(pCopyImageInfo->srcImage),
        pCopyImageInfo->srcImageLayout,
        reinterpret_cast<VkImage_T*>(pCopyImageInfo->dstImage),
        pCopyImageInfo->dstImageLayout, regions, "vkCmdCopyImage2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage2(
    VkCommandBuffer commandBuffer,
    const VkCopyBufferToImageInfo2* pCopyBufferToImageInfo) {
    aurora::trace::Span trace_span(
        "vkCmdCopyBufferToImage2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pCopyBufferToImageInfo
                     ? pCopyBufferToImageInfo->regionCount
                     : 0));
    if (!check_recording(commandBuffer, "vkCmdCopyBufferToImage2")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdCopyBufferToImage2")) return;
    if (!pCopyBufferToImageInfo ||
        pCopyBufferToImageInfo->sType !=
            VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2) {
        ICD_ERROR("vkCmdCopyBufferToImage2: null info or bad sType");
        return;
    }
    if (!validate_copy_pnext(pCopyBufferToImageInfo->pNext,
                             "vkCmdCopyBufferToImage2"))
        return;
    if (pCopyBufferToImageInfo->regionCount == 0 ||
        !pCopyBufferToImageInfo->pRegions) {
        ICD_ERROR("vkCmdCopyBufferToImage2: null or empty region list");
        return;
    }
    std::vector<VkBufferImageCopy> regions;
    regions.reserve(pCopyBufferToImageInfo->regionCount);
    for (uint32_t i = 0; i < pCopyBufferToImageInfo->regionCount; ++i) {
        const VkBufferImageCopy2& r = pCopyBufferToImageInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                                       "vkCmdCopyBufferToImage2", i))
            return;
        if (!validate_copy_pnext(r.pNext,
                                 "vkCmdCopyBufferToImage2 region"))
            return;
        VkBufferImageCopy out{};
        out.bufferOffset = r.bufferOffset;
        out.bufferRowLength = r.bufferRowLength;
        out.bufferImageHeight = r.bufferImageHeight;
        out.imageSubresource = r.imageSubresource;
        out.imageOffset = r.imageOffset;
        out.imageExtent = r.imageExtent;
        regions.push_back(out);
    }
    record_buffer_image_copy(
        commandBuffer,
        reinterpret_cast<VkImage_T*>(pCopyBufferToImageInfo->dstImage),
        reinterpret_cast<VkBuffer_T*>(pCopyBufferToImageInfo->srcBuffer),
        pCopyBufferToImageInfo->dstImageLayout, false, regions,
        "vkCmdCopyBufferToImage2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer2(
    VkCommandBuffer commandBuffer,
    const VkCopyImageToBufferInfo2* pCopyImageToBufferInfo) {
    aurora::trace::Span trace_span(
        "vkCmdCopyImageToBuffer2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pCopyImageToBufferInfo
                     ? pCopyImageToBufferInfo->regionCount
                     : 0));
    if (!check_recording(commandBuffer, "vkCmdCopyImageToBuffer2")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdCopyImageToBuffer2")) return;
    if (!pCopyImageToBufferInfo ||
        pCopyImageToBufferInfo->sType !=
            VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2) {
        ICD_ERROR("vkCmdCopyImageToBuffer2: null info or bad sType");
        return;
    }
    if (!validate_copy_pnext(pCopyImageToBufferInfo->pNext,
                             "vkCmdCopyImageToBuffer2"))
        return;
    if (pCopyImageToBufferInfo->regionCount == 0 ||
        !pCopyImageToBufferInfo->pRegions) {
        ICD_ERROR("vkCmdCopyImageToBuffer2: null or empty region list");
        return;
    }
    std::vector<VkBufferImageCopy> regions;
    regions.reserve(pCopyImageToBufferInfo->regionCount);
    for (uint32_t i = 0; i < pCopyImageToBufferInfo->regionCount; ++i) {
        const VkBufferImageCopy2& r = pCopyImageToBufferInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                                       "vkCmdCopyImageToBuffer2", i))
            return;
        if (!validate_copy_pnext(r.pNext,
                                 "vkCmdCopyImageToBuffer2 region"))
            return;
        VkBufferImageCopy out{};
        out.bufferOffset = r.bufferOffset;
        out.bufferRowLength = r.bufferRowLength;
        out.bufferImageHeight = r.bufferImageHeight;
        out.imageSubresource = r.imageSubresource;
        out.imageOffset = r.imageOffset;
        out.imageExtent = r.imageExtent;
        regions.push_back(out);
    }
    record_buffer_image_copy(
        commandBuffer,
        reinterpret_cast<VkImage_T*>(pCopyImageToBufferInfo->srcImage),
        reinterpret_cast<VkBuffer_T*>(pCopyImageToBufferInfo->dstBuffer),
        pCopyImageToBufferInfo->srcImageLayout, true, regions,
        "vkCmdCopyImageToBuffer2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage2(
    VkCommandBuffer commandBuffer, const VkBlitImageInfo2* pBlitImageInfo) {
    aurora::trace::Span trace_span(
        "vkCmdBlitImage2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pBlitImageInfo ? pBlitImageInfo->regionCount : 0)
            .num("filter",
                 pBlitImageInfo ? static_cast<int>(pBlitImageInfo->filter)
                                : 0));
    if (!check_recording(commandBuffer, "vkCmdBlitImage2")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdBlitImage2")) return;
    if (!pBlitImageInfo ||
        pBlitImageInfo->sType != VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2) {
        ICD_ERROR("vkCmdBlitImage2: null pBlitImageInfo or bad sType");
        return;
    }
    if (!validate_copy_pnext(pBlitImageInfo->pNext, "vkCmdBlitImage2")) return;
    if (pBlitImageInfo->regionCount == 0 || !pBlitImageInfo->pRegions) {
        ICD_ERROR("vkCmdBlitImage2: null or empty region list");
        return;
    }
    std::vector<ImageBlitRegion> regions;
    regions.reserve(pBlitImageInfo->regionCount);
    for (uint32_t i = 0; i < pBlitImageInfo->regionCount; ++i) {
        const VkImageBlit2& r = pBlitImageInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
                                       "vkCmdBlitImage2", i))
            return;
        if (!validate_copy_pnext(r.pNext, "vkCmdBlitImage2 region")) return;
        ImageBlitRegion out;
        out.src_subresource = r.srcSubresource;
        out.src_offsets[0] = r.srcOffsets[0];
        out.src_offsets[1] = r.srcOffsets[1];
        out.dst_subresource = r.dstSubresource;
        out.dst_offsets[0] = r.dstOffsets[0];
        out.dst_offsets[1] = r.dstOffsets[1];
        regions.push_back(out);
    }
    record_blit_image(
        commandBuffer, reinterpret_cast<VkImage_T*>(pBlitImageInfo->srcImage),
        pBlitImageInfo->srcImageLayout,
        reinterpret_cast<VkImage_T*>(pBlitImageInfo->dstImage),
        pBlitImageInfo->dstImageLayout, regions, pBlitImageInfo->filter,
        "vkCmdBlitImage2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage2(
    VkCommandBuffer commandBuffer,
    const VkResolveImageInfo2* pResolveImageInfo) {
    aurora::trace::Span trace_span(
        "vkCmdResolveImage2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("regionCount",
                 pResolveImageInfo ? pResolveImageInfo->regionCount : 0));
    if (!check_recording(commandBuffer, "vkCmdResolveImage2")) return;
    if (reject_non_rendering_secondary_command(commandBuffer, "vkCmdResolveImage2")) return;
    if (!pResolveImageInfo ||
        pResolveImageInfo->sType != VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2) {
        ICD_ERROR("vkCmdResolveImage2: null pResolveImageInfo or bad sType");
        return;
    }
    if (!validate_copy_pnext(pResolveImageInfo->pNext, "vkCmdResolveImage2"))
        return;
    if (pResolveImageInfo->regionCount == 0 || !pResolveImageInfo->pRegions) {
        ICD_ERROR("vkCmdResolveImage2: null or empty region list");
        return;
    }
    std::vector<VkImageResolve> regions;
    regions.reserve(pResolveImageInfo->regionCount);
    for (uint32_t i = 0; i < pResolveImageInfo->regionCount; ++i) {
        const VkImageResolve2& r = pResolveImageInfo->pRegions[i];
        if (!validate_copy_struct_type(r.sType,
                                       VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
                                       "vkCmdResolveImage2", i))
            return;
        if (!validate_copy_pnext(r.pNext, "vkCmdResolveImage2 region")) return;
        VkImageResolve out{};
        out.srcSubresource = r.srcSubresource;
        out.srcOffset = r.srcOffset;
        out.dstSubresource = r.dstSubresource;
        out.dstOffset = r.dstOffset;
        out.extent = r.extent;
        regions.push_back(out);
    }
    record_resolve_image(
        commandBuffer,
        reinterpret_cast<VkImage_T*>(pResolveImageInfo->srcImage),
        pResolveImageInfo->srcImageLayout,
        reinterpret_cast<VkImage_T*>(pResolveImageInfo->dstImage),
        pResolveImageInfo->dstImageLayout, regions, "vkCmdResolveImage2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer2KHR(
    VkCommandBuffer commandBuffer, const VkCopyBufferInfo2* pCopyBufferInfo) {
    vkCmdCopyBuffer2(commandBuffer, pCopyBufferInfo);
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage2KHR(
    VkCommandBuffer commandBuffer, const VkCopyImageInfo2* pCopyImageInfo) {
    vkCmdCopyImage2(commandBuffer, pCopyImageInfo);
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage2KHR(
    VkCommandBuffer commandBuffer,
    const VkCopyBufferToImageInfo2* pCopyBufferToImageInfo) {
    vkCmdCopyBufferToImage2(commandBuffer, pCopyBufferToImageInfo);
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer2KHR(
    VkCommandBuffer commandBuffer,
    const VkCopyImageToBufferInfo2* pCopyImageToBufferInfo) {
    vkCmdCopyImageToBuffer2(commandBuffer, pCopyImageToBufferInfo);
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage2KHR(
    VkCommandBuffer commandBuffer, const VkBlitImageInfo2* pBlitImageInfo) {
    vkCmdBlitImage2(commandBuffer, pBlitImageInfo);
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage2KHR(
    VkCommandBuffer commandBuffer,
    const VkResolveImageInfo2* pResolveImageInfo) {
    vkCmdResolveImage2(commandBuffer, pResolveImageInfo);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(
    VkCommandBuffer commandBuffer, VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask, VkDependencyFlags dependencyFlags,
    uint32_t memoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount,
    const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount,
    const VkImageMemoryBarrier* pImageMemoryBarriers) {
    aurora::trace::Span trace_span(
        "vkCmdPipelineBarrier",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("memoryBarrierCount", memoryBarrierCount)
            .num("bufferMemoryBarrierCount", bufferMemoryBarrierCount)
            .num("imageMemoryBarrierCount", imageMemoryBarrierCount));
    if (!check_recording(commandBuffer, "vkCmdPipelineBarrier")) return;
    if (reject_sync_secondary_command(commandBuffer, "vkCmdPipelineBarrier"))
        return;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(commandBuffer->device);
    if (commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdPipelineBarrier: pipeline barriers inside dynamic "
                  "rendering require dynamicRenderingLocalRead, which is not "
                  "implemented");
        return;
    }
    if ((dependencyFlags & ~VK_DEPENDENCY_BY_REGION_BIT) != 0) {
        ICD_ERROR("vkCmdPipelineBarrier: unsupported dependencyFlags 0x%x",
                  static_cast<unsigned>(dependencyFlags));
        return;
    }
    const bool inside_rp = commandBuffer->active_render_pass != nullptr;
    std::vector<Cmd::ImageLayoutTransition> barrier_transitions;
    if (!validate_legacy_barriers(
            dev, commandBuffer, srcStageMask, dstStageMask,
            memoryBarrierCount, pMemoryBarriers, bufferMemoryBarrierCount,
            pBufferMemoryBarriers, imageMemoryBarrierCount,
            pImageMemoryBarriers, "vkCmdPipelineBarrier", inside_rp, false,
            inside_rp, &barrier_transitions))
        return;
    Cmd c;
    c.kind = Cmd::Kind::Barrier;
    c.image_layout_transitions = std::move(barrier_transitions);
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier2(
    VkCommandBuffer commandBuffer, const VkDependencyInfo* pDependencyInfo) {
    aurora::trace::Span trace_span(
        "vkCmdPipelineBarrier2",
        aurora::trace::Args()
            .u64("commandBuffer", reinterpret_cast<uintptr_t>(commandBuffer))
            .num("memoryBarrierCount",
                 pDependencyInfo ? pDependencyInfo->memoryBarrierCount : 0)
            .num("bufferMemoryBarrierCount",
                 pDependencyInfo ? pDependencyInfo->bufferMemoryBarrierCount
                                : 0)
            .num("imageMemoryBarrierCount",
                 pDependencyInfo ? pDependencyInfo->imageMemoryBarrierCount
                                : 0));
    if (!check_recording(commandBuffer, "vkCmdPipelineBarrier2")) return;
    if (reject_sync_secondary_command(commandBuffer, "vkCmdPipelineBarrier2"))
        return;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(commandBuffer->device);
    if (!dev->synchronization2) {
        ICD_ERROR("vkCmdPipelineBarrier2: the synchronization2 feature must "
                  "be enabled at device creation");
        return;
    }
    if (commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdPipelineBarrier2: pipeline barriers inside dynamic "
                  "rendering require dynamicRenderingLocalRead, which is not "
                  "implemented");
        return;
    }
    const bool inside_rp = commandBuffer->active_render_pass != nullptr;
    DependencySnapshot snapshot;
    std::vector<Cmd::ImageLayoutTransition> barrier2_transitions;
    if (!validate_sync2_dependency_info(
            dev, commandBuffer, pDependencyInfo, "vkCmdPipelineBarrier2",
            "pDependencyInfo", VK_DEPENDENCY_BY_REGION_BIT, false, false,
            inside_rp, inside_rp, &snapshot, &barrier2_transitions))
        return;
    Cmd c;
    c.kind = Cmd::Kind::Barrier;
    c.image_layout_transitions = std::move(barrier2_transitions);
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier2KHR(
    VkCommandBuffer commandBuffer, const VkDependencyInfo* pDependencyInfo) {
    vkCmdPipelineBarrier2(commandBuffer, pDependencyInfo);
}

namespace aurora_icd {
VkEvent_T* validate_event_for_command(VkCommandBuffer commandBuffer,
                                      VkEvent event, const char* who) {
    if (!check_recording(commandBuffer, who)) return nullptr;
    if (reject_sync_secondary_command(commandBuffer, who)) return nullptr;
    VkEvent_T* e = reinterpret_cast<VkEvent_T*>(event);
    if (!is_obj(&e->h, ObjType::Event) ||
        e->device != reinterpret_cast<VkDevice_T*>(commandBuffer->device)) {
        ICD_ERROR("%s: invalid VkEvent handle", who);
        return nullptr;
    }
    return e;
}

bool reject_event_inside_render_pass(VkCommandBuffer cb, const char* who) {
    if (cb->active_render_pass || cb->active_dynamic_rendering) {
        ICD_ERROR("%s: event set/reset commands must be recorded outside a "
                  "render pass instance",
                  who);
        return true;
    }
    return false;
}

bool validate_legacy_event_stage_mask(VkDevice_T* dev,
                                      VkPipelineStageFlags stageMask,
                                      const char* api) {
    if (!validate_sync2_stage_mask(
            dev, static_cast<VkPipelineStageFlags2>(stageMask), api,
            "stageMask"))
        return false;
    if (stageMask & VK_PIPELINE_STAGE_HOST_BIT) {
        ICD_ERROR("%s: stageMask must not include HOST", api);
        return false;
    }
    if (!dev->synchronization2 && stageMask == 0) {
        ICD_ERROR("%s: zero stageMask requires the synchronization2 feature",
                  api);
        return false;
    }
    return true;
}
}  // namespace aurora_icd

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetEvent(
    VkCommandBuffer commandBuffer, VkEvent event,
    VkPipelineStageFlags stageMask) {
    VkEvent_T* e =
        validate_event_for_command(commandBuffer, event, "vkCmdSetEvent");
    if (!e) return;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(commandBuffer->device);
    if (reject_event_inside_render_pass(commandBuffer, "vkCmdSetEvent"))
        return;
    if (!validate_legacy_event_stage_mask(dev, stageMask, "vkCmdSetEvent"))
        return;
    Cmd c;
    c.kind = Cmd::Kind::SetEvent;
    c.event = e;
    c.event_sync2 = false;
    c.event_stage_mask = stageMask;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResetEvent(
    VkCommandBuffer commandBuffer, VkEvent event,
    VkPipelineStageFlags stageMask) {
    VkEvent_T* e =
        validate_event_for_command(commandBuffer, event, "vkCmdResetEvent");
    if (!e) return;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(commandBuffer->device);
    if (reject_event_inside_render_pass(commandBuffer, "vkCmdResetEvent"))
        return;
    if (!validate_legacy_event_stage_mask(dev, stageMask, "vkCmdResetEvent"))
        return;
    Cmd c;
    c.kind = Cmd::Kind::ResetEvent;
    c.event = e;
    c.event_sync2 = false;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetEvent2(
    VkCommandBuffer commandBuffer, VkEvent event,
    const VkDependencyInfo* pDependencyInfo) {
    VkEvent_T* e =
        validate_event_for_command(commandBuffer, event, "vkCmdSetEvent2");
    if (!e) return;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(commandBuffer->device);
    if (!dev->synchronization2) {
        ICD_ERROR("vkCmdSetEvent2: the synchronization2 feature must be "
                  "enabled at device creation");
        return;
    }
    if (reject_event_inside_render_pass(commandBuffer, "vkCmdSetEvent2"))
        return;
    DependencySnapshot snapshot;
    std::vector<Cmd::ImageLayoutTransition> transitions;
    if (!validate_sync2_dependency_info(
            dev, commandBuffer, pDependencyInfo, "vkCmdSetEvent2",
            "pDependencyInfo", 0, true, true, false, false, &snapshot,
            &transitions))
        return;
    Cmd c;
    c.kind = Cmd::Kind::SetEvent;
    c.event = e;
    c.event_sync2 = true;
    c.event_dependency = std::move(snapshot);
    c.image_layout_transitions = std::move(transitions);
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetEvent2KHR(
    VkCommandBuffer commandBuffer, VkEvent event,
    const VkDependencyInfo* pDependencyInfo) {
    vkCmdSetEvent2(commandBuffer, event, pDependencyInfo);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResetEvent2(
    VkCommandBuffer commandBuffer, VkEvent event,
    VkPipelineStageFlags2 stageMask) {
    VkEvent_T* e =
        validate_event_for_command(commandBuffer, event, "vkCmdResetEvent2");
    if (!e) return;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(commandBuffer->device);
    if (!dev->synchronization2) {
        ICD_ERROR("vkCmdResetEvent2: the synchronization2 feature must be "
                  "enabled at device creation");
        return;
    }
    if (reject_event_inside_render_pass(commandBuffer, "vkCmdResetEvent2"))
        return;
    if (!validate_sync2_stage_mask(dev, stageMask, "vkCmdResetEvent2",
                                   "stageMask"))
        return;
    if (stageMask & VK_PIPELINE_STAGE_2_HOST_BIT) {
        ICD_ERROR("vkCmdResetEvent2: stageMask must not include HOST");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::ResetEvent;
    c.event = e;
    c.event_sync2 = true;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResetEvent2KHR(
    VkCommandBuffer commandBuffer, VkEvent event,
    VkPipelineStageFlags2 stageMask) {
    vkCmdResetEvent2(commandBuffer, event, stageMask);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdWaitEvents(
    VkCommandBuffer commandBuffer, uint32_t eventCount,
    const VkEvent* pEvents, VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask, uint32_t memoryBarrierCount,
    const VkMemoryBarrier* pMemoryBarriers, uint32_t bufferMemoryBarrierCount,
    const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount,
    const VkImageMemoryBarrier* pImageMemoryBarriers) {
    if (!check_recording(commandBuffer, "vkCmdWaitEvents")) return;
    if (reject_sync_secondary_command(commandBuffer, "vkCmdWaitEvents"))
        return;
    if (eventCount == 0) {
        ICD_ERROR("vkCmdWaitEvents: eventCount must be greater than 0");
        return;
    }
    if (!pEvents) {
        ICD_ERROR("vkCmdWaitEvents: null event array");
        return;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(commandBuffer->device);
    if (commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdWaitEvents: wait events inside dynamic rendering is "
                  "outside the bounded dynamic-rendering subset");
        return;
    }
    const bool inside_rp = commandBuffer->active_render_pass != nullptr;
    std::vector<VkEvent_T*> events;
    events.reserve(eventCount);
    std::set<VkEvent_T*> unique_events;
    for (uint32_t i = 0; i < eventCount; ++i) {
        VkEvent_T* e = reinterpret_cast<VkEvent_T*>(pEvents[i]);
        if (!is_obj(&e->h, ObjType::Event) || e->device != dev) {
            ICD_ERROR("vkCmdWaitEvents: event %u is an invalid VkEvent handle",
                      i);
            return;
        }
        if (!unique_events.insert(e).second) {
            ICD_ERROR("vkCmdWaitEvents: duplicate event handle in pEvents is "
                      "outside the bounded wait set");
            return;
        }
        events.push_back(e);
    }
    if (inside_rp && (srcStageMask & VK_PIPELINE_STAGE_HOST_BIT)) {
        ICD_ERROR("vkCmdWaitEvents: srcStageMask must not include HOST inside "
                  "a render pass");
        return;
    }
    std::vector<Cmd::ImageLayoutTransition> transitions;
    if (!validate_legacy_barriers(
            dev, commandBuffer, srcStageMask, dstStageMask,
            memoryBarrierCount, pMemoryBarriers, bufferMemoryBarrierCount,
            pBufferMemoryBarriers, imageMemoryBarrierCount,
            pImageMemoryBarriers, "vkCmdWaitEvents", inside_rp,
            inside_rp, false, &transitions))
        return;
    Cmd c;
    c.kind = Cmd::Kind::WaitEvents;
    c.wait_sync2 = false;
    c.wait_events = std::move(events);
    c.wait_legacy_src_stage = srcStageMask;
    c.wait_legacy_dst_stage = dstStageMask;
    c.image_layout_transitions = std::move(transitions);
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdWaitEvents2(
    VkCommandBuffer commandBuffer, uint32_t eventCount, const VkEvent* pEvents,
    const VkDependencyInfo* pDependencyInfos) {
    if (!check_recording(commandBuffer, "vkCmdWaitEvents2")) return;
    if (reject_sync_secondary_command(commandBuffer, "vkCmdWaitEvents2"))
        return;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(commandBuffer->device);
    if (!dev->synchronization2) {
        ICD_ERROR("vkCmdWaitEvents2: the synchronization2 feature must be "
                  "enabled at device creation");
        return;
    }
    if (eventCount == 0) {
        ICD_ERROR("vkCmdWaitEvents2: eventCount must be greater than 0");
        return;
    }
    if (!pEvents || !pDependencyInfos) {
        ICD_ERROR("vkCmdWaitEvents2: null event or dependency array");
        return;
    }
    if (commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdWaitEvents2: wait events inside dynamic rendering is "
                  "outside the bounded dynamic-rendering subset");
        return;
    }
    const bool inside_rp = commandBuffer->active_render_pass != nullptr;
    std::vector<VkEvent_T*> events;
    events.reserve(eventCount);
    std::set<VkEvent_T*> unique_events;
    for (uint32_t i = 0; i < eventCount; ++i) {
        VkEvent_T* e = reinterpret_cast<VkEvent_T*>(pEvents[i]);
        if (!is_obj(&e->h, ObjType::Event) || e->device != dev) {
            ICD_ERROR("vkCmdWaitEvents2: event %u is an invalid VkEvent handle",
                      i);
            return;
        }
        if (!unique_events.insert(e).second) {
            ICD_ERROR("vkCmdWaitEvents2: duplicate event handle in pEvents is "
                      "outside the bounded wait set");
            return;
        }
        events.push_back(e);
    }
    std::vector<DependencySnapshot> deps;
    deps.reserve(eventCount);
    std::vector<Cmd::ImageLayoutTransition> transitions;
    for (uint32_t i = 0; i < eventCount; ++i) {
        char where[64];
        std::snprintf(where, sizeof where, "pDependencyInfos[%u]", i);
        DependencySnapshot snap;
        if (!validate_sync2_dependency_info(
                dev, commandBuffer, &pDependencyInfos[i], "vkCmdWaitEvents2",
                where, 0, inside_rp, false, inside_rp, false, &snap,
                &transitions))
            return;
        deps.push_back(std::move(snap));
    }
    Cmd c;
    c.kind = Cmd::Kind::WaitEvents;
    c.wait_sync2 = true;
    c.wait_events = std::move(events);
    c.wait_dependencies = std::move(deps);
    c.image_layout_transitions = std::move(transitions);
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdWaitEvents2KHR(
    VkCommandBuffer commandBuffer, uint32_t eventCount, const VkEvent* pEvents,
    const VkDependencyInfo* pDependencyInfos) {
    vkCmdWaitEvents2(commandBuffer, eventCount, pEvents, pDependencyInfos);
}
