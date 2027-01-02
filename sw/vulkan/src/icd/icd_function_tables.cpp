// Proc-address function tables and extension capability helpers.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

namespace aurora_icd {

// ---------------------------------------------------------------------------
// Function tables
// ---------------------------------------------------------------------------

#define AURORA_FN(name) {#name, reinterpret_cast<PFN_vkVoidFunction>(&name)}


bool name_is(const char* a, const char* b) { return std::strcmp(a, b) == 0; }

// Subgroup operations executed by the bounded wave32 compiler/backends:
// one 32-lane wave is one subgroup (compute stage only).  Batch-15 R4
// advertises VK_KHR_shader_subgroup_extended_types for bounded 8/16-bit
// result types; VK_KHR_shader_subgroup_rotate (spec version 2) advertises
// shaderSubgroupRotate/shaderSubgroupRotateClustered for unclustered and
// constant-ClusterSize 1..32 rotate.  Clustered/partitioned reductions and
// Float64 subgroup results remain compiler rejections.

// Extension enumeration, API-profile filtering and dependency metadata live
// in extension_metadata.{hpp,cpp}.  This convenience wrapper applies the
// active API profile to device-extension lookups.
const aurora_icd::ExtensionEntry* find_device_extension(const char* name) {
    return aurora_icd::find_device_extension(name, effective_api_version());
}

bool device_extension_advertised(const char* name) {
    return find_device_extension(name) != nullptr;
}

bool external_handle_type_supported(
    VkExternalMemoryHandleTypeFlagBits handle_type) {
    return handle_type == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
}

bool external_handle_flags_supported(
    VkExternalMemoryHandleTypeFlags handle_types) {
    return handle_types != 0 &&
           (handle_types & ~kSupportedExternalMemoryHandleTypes) == 0;
}

bool buffer_usage_supported(VkBufferUsageFlags usage) {
    // VkBufferUsageFlagBits is an extensible bitmask.  Flags that belong to
    // extensions this bounded implementation does not advertise are still
    // legal enum values for vkCreateBuffer / external capability queries; the
    // commands that would consume them remain gated/rejected.  Only unknown
    // bits and the zero mask are invalid.
    const VkBufferUsageFlags known =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
        VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
        VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT |
        VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
        VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
        VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT |
        VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR |
        VK_BUFFER_USAGE_VIDEO_DECODE_DST_BIT_KHR |
        VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR |
        VK_BUFFER_USAGE_VIDEO_ENCODE_SRC_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
        VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
        VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
        VK_BUFFER_USAGE_PUSH_DESCRIPTORS_DESCRIPTOR_BUFFER_BIT_EXT |
        VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT |
        VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT;
    return usage != 0 && (usage & ~known) == 0;
}

bool buffer_usage_flags2_supported(VkBufferUsageFlags2KHR usage) {
    // VK_KHR_maintenance5 introduces the 64-bit usage word; the current
    // bounded implementation supports the same 32-bit usage subset and
    // rejects high/unknown bits loudly.
    if (usage == 0 || (usage & ~static_cast<uint64_t>(0x7FFFFFFFu)) != 0)
        return false;
    return buffer_usage_supported(static_cast<VkBufferUsageFlags>(usage));
}

void fill_external_memory_properties(VkExternalMemoryProperties* props,
                                     VkExternalMemoryHandleTypeFlagBits type) {
    std::memset(props, 0, sizeof *props);
    if (!external_handle_type_supported(type)) return;
    props->externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                                    VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
    props->exportFromImportedHandleTypes =
        static_cast<VkExternalMemoryHandleTypeFlags>(type);
    props->compatibleHandleTypes =
        static_cast<VkExternalMemoryHandleTypeFlags>(type);
}

// Validates a POSIX file descriptor that a caller intends to import or query.
// Does not take ownership and never closes the descriptor.
bool validate_external_fd_basic(int fd, std::string* error) {
    if (fd < 0) {
        if (error) *error = "negative file descriptor";
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        if (error)
            *error = std::string("fstat failed: ") + std::strerror(errno);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        if (error)
            *error = "fd is not a regular file or memfd";
        return false;
    }
    const int flags = fcntl(fd, F_GETFL);
    if (flags < 0) {
        if (error)
            *error = std::string("fcntl(F_GETFL) failed: ") +
                     std::strerror(errno);
        return false;
    }
    if ((flags & O_ACCMODE) != O_RDWR) {
        if (error) *error = "fd is not opened read/write";
        return false;
    }
    if (st.st_size <= 0) {
        if (error) *error = "fd payload is empty";
        return false;
    }
    return true;
}

// Forward declarations for all exported entry points (the tables below need
// their addresses).

const FnEntry kGlobalFns[] = {
    AURORA_FN(vkEnumerateInstanceVersion),
    AURORA_FN(vkEnumerateInstanceExtensionProperties),
    AURORA_FN(vkEnumerateInstanceLayerProperties),
    AURORA_FN(vkCreateInstance),
    AURORA_FN(vkGetInstanceProcAddr),
};

const FnEntry kInstanceFns[] = {
    AURORA_FN(vkDestroyInstance),
    AURORA_FN(vkEnumeratePhysicalDevices),
    AURORA_FN(vkEnumeratePhysicalDeviceGroups),
    AURORA_FN(vkEnumeratePhysicalDeviceGroupsKHR),
    AURORA_FN(vkGetPhysicalDeviceFeatures),
    AURORA_FN(vkGetPhysicalDeviceProperties),
    AURORA_FN(vkGetPhysicalDeviceQueueFamilyProperties),
    AURORA_FN(vkGetPhysicalDeviceMemoryProperties),
    AURORA_FN(vkGetPhysicalDeviceFormatProperties),
    AURORA_FN(vkGetPhysicalDeviceImageFormatProperties),
    AURORA_FN(vkGetPhysicalDeviceFeatures2),
    AURORA_FN(vkGetPhysicalDeviceFeatures2KHR),
    AURORA_FN(vkGetPhysicalDeviceProperties2),
    AURORA_FN(vkGetPhysicalDeviceProperties2KHR),
    AURORA_FN(vkGetPhysicalDeviceQueueFamilyProperties2),
    AURORA_FN(vkGetPhysicalDeviceQueueFamilyProperties2KHR),
    AURORA_FN(vkGetPhysicalDeviceMemoryProperties2),
    AURORA_FN(vkGetPhysicalDeviceMemoryProperties2KHR),
    AURORA_FN(vkGetPhysicalDeviceFormatProperties2),
    AURORA_FN(vkGetPhysicalDeviceFormatProperties2KHR),
    AURORA_FN(vkGetPhysicalDeviceImageFormatProperties2),
    AURORA_FN(vkGetPhysicalDeviceImageFormatProperties2KHR),
    AURORA_FN(vkGetPhysicalDeviceSparseImageFormatProperties),
    AURORA_FN(vkGetPhysicalDeviceSparseImageFormatProperties2),
    AURORA_FN(vkGetPhysicalDeviceSparseImageFormatProperties2KHR),
    AURORA_FN(vkGetPhysicalDeviceExternalBufferProperties),
    AURORA_FN(vkGetPhysicalDeviceExternalBufferPropertiesKHR),
    AURORA_FN(vkGetPhysicalDeviceExternalFenceProperties),
    AURORA_FN(vkGetPhysicalDeviceExternalSemaphoreProperties),
    AURORA_FN(vkGetPhysicalDeviceExternalFencePropertiesKHR),
    AURORA_FN(vkGetPhysicalDeviceExternalSemaphorePropertiesKHR),
    AURORA_FN(vkGetPhysicalDeviceToolProperties),
    AURORA_FN(vkEnumerateDeviceExtensionProperties),
    AURORA_FN(vkEnumerateDeviceLayerProperties),
    AURORA_FN(vkCreateDevice),
    AURORA_FN(vkGetDeviceProcAddr),
};

const FnEntry kDeviceFns[] = {
    AURORA_FN(vkGetDeviceProcAddr),
    AURORA_FN(vkDestroyDevice),
    AURORA_FN(vkGetDeviceQueue),
    AURORA_FN(vkGetDeviceQueue2),
    AURORA_FN(vkQueueSubmit),
    AURORA_FN(vkQueueSubmit2),
    AURORA_FN(vkQueueSubmit2KHR),
    AURORA_FN(vkQueueWaitIdle),
    AURORA_FN(vkQueueBindSparse),
    AURORA_FN(vkDeviceWaitIdle),
    AURORA_FN(vkAllocateMemory),
    AURORA_FN(vkFreeMemory),
    AURORA_FN(vkMapMemory),
    AURORA_FN(vkMapMemory2KHR),
    AURORA_FN(vkUnmapMemory),
    AURORA_FN(vkUnmapMemory2KHR),
    AURORA_FN(vkFlushMappedMemoryRanges),
    AURORA_FN(vkInvalidateMappedMemoryRanges),
    AURORA_FN(vkGetDeviceMemoryCommitment),
    AURORA_FN(vkGetMemoryFdKHR),
    AURORA_FN(vkGetMemoryFdPropertiesKHR),
    AURORA_FN(vkGetBufferMemoryRequirements),
    AURORA_FN(vkBindBufferMemory),
    AURORA_FN(vkGetBufferDeviceAddress),
    AURORA_FN(vkGetBufferDeviceAddressKHR),
    AURORA_FN(vkGetImageMemoryRequirements),
    AURORA_FN(vkBindImageMemory),
    AURORA_FN(vkCreateBuffer),
    AURORA_FN(vkDestroyBuffer),
    AURORA_FN(vkCreateImage),
    AURORA_FN(vkDestroyImage),
    AURORA_FN(vkCreateImageView),
    AURORA_FN(vkDestroyImageView),
    AURORA_FN(vkGetImageSubresourceLayout),
    AURORA_FN(vkGetImageSubresourceLayout2EXT),
    AURORA_FN(vkGetImageSubresourceLayout2KHR),
    AURORA_FN(vkGetDeviceImageSubresourceLayoutKHR),
    AURORA_FN(vkCreateRenderPass),
    AURORA_FN(vkDestroyRenderPass),
    AURORA_FN(vkCreateFramebuffer),
    AURORA_FN(vkDestroyFramebuffer),
    AURORA_FN(vkCreateSampler),
    AURORA_FN(vkDestroySampler),
    AURORA_FN(vkCreateBufferView),
    AURORA_FN(vkDestroyBufferView),
    AURORA_FN(vkCreateShaderModule),
    AURORA_FN(vkDestroyShaderModule),
    AURORA_FN(vkGetShaderModuleIdentifierEXT),
    AURORA_FN(vkGetShaderModuleCreateInfoIdentifierEXT),
    AURORA_FN(vkGetPipelinePropertiesEXT),
    AURORA_FN(vkGetPipelineExecutablePropertiesKHR),
    AURORA_FN(vkGetPipelineExecutableStatisticsKHR),
    AURORA_FN(vkGetPipelineExecutableInternalRepresentationsKHR),
    AURORA_FN(vkCreateDescriptorSetLayout),
    AURORA_FN(vkDestroyDescriptorSetLayout),
    AURORA_FN(vkCreateDescriptorPool),
    AURORA_FN(vkDestroyDescriptorPool),
    AURORA_FN(vkResetDescriptorPool),
    AURORA_FN(vkAllocateDescriptorSets),
    AURORA_FN(vkFreeDescriptorSets),
    AURORA_FN(vkUpdateDescriptorSets),
    AURORA_FN(vkCreatePipelineLayout),
    AURORA_FN(vkDestroyPipelineLayout),
    AURORA_FN(vkCreateComputePipelines),
    AURORA_FN(vkCreateGraphicsPipelines),
    AURORA_FN(vkDestroyPipeline),
    AURORA_FN(vkCreatePipelineCache),
    AURORA_FN(vkDestroyPipelineCache),
    AURORA_FN(vkGetPipelineCacheData),
    AURORA_FN(vkMergePipelineCaches),
    AURORA_FN(vkCreateCommandPool),
    AURORA_FN(vkDestroyCommandPool),
    AURORA_FN(vkResetCommandPool),
    AURORA_FN(vkAllocateCommandBuffers),
    AURORA_FN(vkFreeCommandBuffers),
    AURORA_FN(vkBeginCommandBuffer),
    AURORA_FN(vkEndCommandBuffer),
    AURORA_FN(vkResetCommandBuffer),
    AURORA_FN(vkCmdBindPipeline),
    AURORA_FN(vkCmdSetViewport),
    AURORA_FN(vkCmdSetScissor),
    AURORA_FN(vkCmdSetLineWidth),
    AURORA_FN(vkCmdBindDescriptorSets),
    AURORA_FN(vkCmdBindDescriptorSets2KHR),
    AURORA_FN(vkCmdPushDescriptorSetKHR),
    AURORA_FN(vkCmdPushDescriptorSet2KHR),
    AURORA_FN(vkCmdPushDescriptorSetWithTemplateKHR),
    AURORA_FN(vkCmdPushDescriptorSetWithTemplate2KHR),
    AURORA_FN(vkCmdBindVertexBuffers),
    AURORA_FN(vkCmdBindIndexBuffer),
    AURORA_FN(vkCmdBindIndexBuffer2KHR),
    AURORA_FN(vkCmdSetViewport),
    AURORA_FN(vkCmdSetScissor),
    AURORA_FN(vkCmdPushConstants),
    AURORA_FN(vkCmdPushConstants2KHR),
    AURORA_FN(vkCmdDispatch),
    AURORA_FN(vkCmdDispatchIndirect),
    AURORA_FN(vkCmdDraw),
    AURORA_FN(vkCmdDrawIndexed),
    AURORA_FN(vkCmdDrawIndirect),
    AURORA_FN(vkCmdDrawIndexedIndirect),
    AURORA_FN(vkCmdDrawIndirectCount),
    AURORA_FN(vkCmdDrawIndexedIndirectCount),
    AURORA_FN(vkCmdDrawIndirectCountKHR),
    AURORA_FN(vkCmdDrawIndexedIndirectCountKHR),
    AURORA_FN(vkCmdSetViewport),
    AURORA_FN(vkCmdSetScissor),
    AURORA_FN(vkCmdSetLineWidth),
    AURORA_FN(vkCmdSetBlendConstants),
    AURORA_FN(vkCmdSetCullMode),
    AURORA_FN(vkCmdSetFrontFace),
    AURORA_FN(vkCmdSetDepthTestEnable),
    AURORA_FN(vkCmdSetDepthWriteEnable),
    AURORA_FN(vkCmdSetDepthCompareOp),
    AURORA_FN(vkCmdSetStencilTestEnable),
    AURORA_FN(vkCmdSetStencilOp),
    AURORA_FN(vkCmdSetStencilCompareMask),
    AURORA_FN(vkCmdSetStencilWriteMask),
    AURORA_FN(vkCmdSetStencilReference),
    AURORA_FN(vkCmdSetDepthBoundsTestEnable),
    AURORA_FN(vkCmdSetDepthBounds),
    AURORA_FN(vkCmdSetDepthBiasEnable),
    AURORA_FN(vkCmdSetDepthBias),
    AURORA_FN(vkCmdSetDepthBias2EXT),
    AURORA_FN(vkCmdSetPrimitiveTopology),
    AURORA_FN(vkCmdSetPrimitiveRestartEnable),
    AURORA_FN(vkCmdBindVertexBuffers2),
    AURORA_FN(vkCmdSetViewportWithCount),
    AURORA_FN(vkCmdSetScissorWithCount),
    AURORA_FN(vkCmdSetCullModeEXT),
    AURORA_FN(vkCmdSetFrontFaceEXT),
    AURORA_FN(vkCmdSetPrimitiveTopologyEXT),
    AURORA_FN(vkCmdSetViewportWithCountEXT),
    AURORA_FN(vkCmdSetScissorWithCountEXT),
    AURORA_FN(vkCmdBindVertexBuffers2EXT),
    AURORA_FN(vkCmdSetDepthTestEnableEXT),
    AURORA_FN(vkCmdSetDepthWriteEnableEXT),
    AURORA_FN(vkCmdSetDepthCompareOpEXT),
    AURORA_FN(vkCmdSetDepthBoundsTestEnableEXT),
    AURORA_FN(vkCmdSetStencilTestEnableEXT),
    AURORA_FN(vkCmdSetStencilOpEXT),
    AURORA_FN(vkCmdSetRasterizerDiscardEnableEXT),
    AURORA_FN(vkCmdSetDepthBiasEnableEXT),
    AURORA_FN(vkCmdSetPrimitiveRestartEnableEXT),
    AURORA_FN(vkCmdSetPatchControlPointsEXT),
    AURORA_FN(vkCmdDrawMultiEXT),
    AURORA_FN(vkCmdDrawMultiIndexedEXT),
    AURORA_FN(vkCmdBeginRenderPass),
    AURORA_FN(vkCmdEndRenderPass),
    AURORA_FN(vkCmdNextSubpass),
    AURORA_FN(vkCmdNextSubpass2),
    AURORA_FN(vkCmdNextSubpass2KHR),
    AURORA_FN(vkCmdBeginRendering),
    AURORA_FN(vkCmdEndRendering),
    AURORA_FN(vkCmdExecuteCommands),
    AURORA_FN(vkCmdClearColorImage),
    AURORA_FN(vkCmdClearDepthStencilImage),
    AURORA_FN(vkCmdCopyImageToBuffer),
    AURORA_FN(vkCmdCopyBufferToImage),
    AURORA_FN(vkCmdCopyImage),
    AURORA_FN(vkCmdBlitImage),
    AURORA_FN(vkCmdResolveImage),
    AURORA_FN(vkCmdCopyBuffer2),
    AURORA_FN(vkCmdCopyImage2),
    AURORA_FN(vkCmdCopyBufferToImage2),
    AURORA_FN(vkCmdCopyImageToBuffer2),
    AURORA_FN(vkCmdBlitImage2),
    AURORA_FN(vkCmdResolveImage2),
    AURORA_FN(vkCmdCopyBuffer2KHR),
    AURORA_FN(vkCmdCopyImage2KHR),
    AURORA_FN(vkCmdCopyBufferToImage2KHR),
    AURORA_FN(vkCmdCopyImageToBuffer2KHR),
    AURORA_FN(vkCmdBlitImage2KHR),
    AURORA_FN(vkCmdResolveImage2KHR),
    AURORA_FN(vkCreateRenderPass2),
    AURORA_FN(vkCreateRenderPass2KHR),
    AURORA_FN(vkCmdCopyBuffer),
    AURORA_FN(vkCmdFillBuffer),
    AURORA_FN(vkCmdUpdateBuffer),
    AURORA_FN(vkCmdPipelineBarrier),
    AURORA_FN(vkCmdPipelineBarrier2),
    AURORA_FN(vkCmdPipelineBarrier2KHR),
    AURORA_FN(vkCmdSetEvent),
    AURORA_FN(vkCmdResetEvent),
    AURORA_FN(vkCmdWaitEvents),
    AURORA_FN(vkCmdSetEvent2),
    AURORA_FN(vkCmdResetEvent2),
    AURORA_FN(vkCmdWaitEvents2),
    AURORA_FN(vkCmdSetEvent2KHR),
    AURORA_FN(vkCmdResetEvent2KHR),
    AURORA_FN(vkCmdWaitEvents2KHR),
    AURORA_FN(vkCreateFence),
    AURORA_FN(vkDestroyFence),
    AURORA_FN(vkGetFenceStatus),
    AURORA_FN(vkResetFences),
    AURORA_FN(vkWaitForFences),
    AURORA_FN(vkCreateSemaphore),
    AURORA_FN(vkDestroySemaphore),
    AURORA_FN(vkGetSemaphoreCounterValue),
    AURORA_FN(vkGetSemaphoreCounterValueKHR),
    AURORA_FN(vkWaitSemaphores),
    AURORA_FN(vkWaitSemaphoresKHR),
    AURORA_FN(vkSignalSemaphore),
    AURORA_FN(vkSignalSemaphoreKHR),
    AURORA_FN(vkImportFenceFdKHR),
    AURORA_FN(vkGetFenceFdKHR),
    AURORA_FN(vkImportSemaphoreFdKHR),
    AURORA_FN(vkGetSemaphoreFdKHR),
    AURORA_FN(vkCreateEvent),
    AURORA_FN(vkDestroyEvent),
    AURORA_FN(vkGetEventStatus),
    AURORA_FN(vkSetEvent),
    AURORA_FN(vkResetEvent),
    AURORA_FN(vkCreateQueryPool),
    AURORA_FN(vkDestroyQueryPool),
    AURORA_FN(vkResetQueryPool),
    AURORA_FN(vkResetQueryPoolEXT),
    AURORA_FN(vkGetQueryPoolResults),
    AURORA_FN(vkCmdResetQueryPool),
    AURORA_FN(vkCmdWriteTimestamp),
    AURORA_FN(vkCmdBeginQuery),
    AURORA_FN(vkCmdEndQuery),
    AURORA_FN(vkCmdCopyQueryPoolResults),
    AURORA_FN(vkCmdBeginConditionalRenderingEXT),
    AURORA_FN(vkCmdEndConditionalRenderingEXT),
    AURORA_FN(vkGetDeviceGroupPeerMemoryFeatures),
    AURORA_FN(vkGetDeviceGroupPeerMemoryFeaturesKHR),
    AURORA_FN(vkGetImageSparseMemoryRequirements),
    AURORA_FN(vkGetRenderAreaGranularity),
    AURORA_FN(vkGetRenderingAreaGranularityKHR),
    AURORA_FN(vkCmdClearAttachments),
    AURORA_FN(vkBindBufferMemory2),
    AURORA_FN(vkBindBufferMemory2KHR),
    AURORA_FN(vkBindImageMemory2),
    AURORA_FN(vkBindImageMemory2KHR),
    AURORA_FN(vkCmdSetDeviceMask),
    AURORA_FN(vkCmdSetDeviceMaskKHR),
    AURORA_FN(vkCmdDispatchBase),
    AURORA_FN(vkCmdDispatchBaseKHR),
    AURORA_FN(vkGetImageMemoryRequirements2),
    AURORA_FN(vkGetImageMemoryRequirements2KHR),
    AURORA_FN(vkGetBufferMemoryRequirements2),
    AURORA_FN(vkGetBufferMemoryRequirements2KHR),
    AURORA_FN(vkGetImageSparseMemoryRequirements2),
    AURORA_FN(vkGetImageSparseMemoryRequirements2KHR),
    AURORA_FN(vkTrimCommandPool),
    AURORA_FN(vkTrimCommandPoolKHR),
    AURORA_FN(vkCreateSamplerYcbcrConversion),
    AURORA_FN(vkDestroySamplerYcbcrConversion),
    AURORA_FN(vkCreateSamplerYcbcrConversionKHR),
    AURORA_FN(vkDestroySamplerYcbcrConversionKHR),
    AURORA_FN(vkCreateDescriptorUpdateTemplate),
    AURORA_FN(vkCreateDescriptorUpdateTemplateKHR),
    AURORA_FN(vkDestroyDescriptorUpdateTemplate),
    AURORA_FN(vkDestroyDescriptorUpdateTemplateKHR),
    AURORA_FN(vkUpdateDescriptorSetWithTemplate),
    AURORA_FN(vkUpdateDescriptorSetWithTemplateKHR),
    AURORA_FN(vkGetDescriptorSetLayoutSupport),
    AURORA_FN(vkGetDescriptorSetLayoutSupportKHR),
    AURORA_FN(vkCmdBeginRenderPass2),
    AURORA_FN(vkCmdBeginRenderPass2KHR),
    AURORA_FN(vkCmdEndRenderPass2),
    AURORA_FN(vkCmdEndRenderPass2KHR),
    AURORA_FN(vkGetBufferOpaqueCaptureAddress),
    AURORA_FN(vkGetBufferOpaqueCaptureAddressKHR),
    AURORA_FN(vkGetDeviceMemoryOpaqueCaptureAddress),
    AURORA_FN(vkGetDeviceMemoryOpaqueCaptureAddressKHR),
    AURORA_FN(vkCreatePrivateDataSlot),
    AURORA_FN(vkCreatePrivateDataSlotEXT),
    AURORA_FN(vkDestroyPrivateDataSlot),
    AURORA_FN(vkDestroyPrivateDataSlotEXT),
    AURORA_FN(vkSetPrivateData),
    AURORA_FN(vkSetPrivateDataEXT),
    AURORA_FN(vkGetPrivateData),
    AURORA_FN(vkGetPrivateDataEXT),
    AURORA_FN(vkCmdWriteTimestamp2),
    AURORA_FN(vkCmdWriteTimestamp2KHR),
    AURORA_FN(vkCmdSetRasterizerDiscardEnable),
    AURORA_FN(vkCmdSetDiscardRectangleEXT),
    AURORA_FN(vkCmdSetDiscardRectangleEnableEXT),
    AURORA_FN(vkCmdSetDiscardRectangleModeEXT),
    AURORA_FN(vkCmdSetDepthClampEnableEXT),
    AURORA_FN(vkCmdSetDepthClampRangeEXT),
    AURORA_FN(vkCmdSetPolygonModeEXT),
    AURORA_FN(vkCmdSetLogicOpEXT),
    AURORA_FN(vkCmdSetLogicOpEnableEXT),
    AURORA_FN(vkCmdSetProvokingVertexModeEXT),
    AURORA_FN(vkCmdSetSampleMaskEXT),
    AURORA_FN(vkCmdSetAlphaToCoverageEnableEXT),
    AURORA_FN(vkCmdSetAlphaToOneEnableEXT),
    AURORA_FN(vkCmdSetColorBlendEnableEXT),
    AURORA_FN(vkCmdSetColorBlendEquationEXT),
    AURORA_FN(vkCmdSetColorWriteMaskEXT),
    AURORA_FN(vkCmdSetColorWriteEnableEXT),
    AURORA_FN(vkCmdSetRasterizationSamplesEXT),
    AURORA_FN(vkCmdSetTessellationDomainOriginEXT),
    AURORA_FN(vkCmdSetRasterizationStreamEXT),
    AURORA_FN(vkCmdSetConservativeRasterizationModeEXT),
    AURORA_FN(vkCmdSetExtraPrimitiveOverestimationSizeEXT),
    AURORA_FN(vkCmdSetDepthClipEnableEXT),
    AURORA_FN(vkCmdSetSampleLocationsEnableEXT),
    AURORA_FN(vkCmdSetColorBlendAdvancedEXT),
    AURORA_FN(vkCmdSetLineRasterizationModeEXT),
    AURORA_FN(vkCmdSetLineStippleEnableEXT),
    AURORA_FN(vkCmdSetLineStippleKHR),
    AURORA_FN(vkCmdSetLineStippleEXT),
    AURORA_FN(vkCmdSetDepthClipNegativeOneToOneEXT),
    AURORA_FN(vkCmdSetVertexInputEXT),
    AURORA_FN(vkGetDeviceBufferMemoryRequirements),
    AURORA_FN(vkGetDeviceBufferMemoryRequirementsKHR),
    AURORA_FN(vkGetDeviceImageMemoryRequirements),
    AURORA_FN(vkGetDeviceImageMemoryRequirementsKHR),
    AURORA_FN(vkGetDeviceImageSparseMemoryRequirements),
    AURORA_FN(vkGetDeviceImageSparseMemoryRequirementsKHR),
};

PFN_vkVoidFunction find_fn(const FnEntry* table, size_t n, const char* name) {
    for (size_t i = 0; i < n; ++i)
        if (name_is(table[i].name, name)) return table[i].fn;
    return nullptr;
}

PFN_vkVoidFunction lookup_global_null(const char* name,
                                      uint32_t implementation_api_version) {
    if (!aurora_icd::global_command_available(name,
                                              implementation_api_version))
        return nullptr;
    return find_fn(kGlobalFns, sizeof(kGlobalFns) / sizeof(kGlobalFns[0]), name);
}

PFN_vkVoidFunction lookup_instance_with(VkInstance_T* inst, const char* name) {
    if (!inst || !name) return nullptr;
    // With a non-NULL instance, vkGetInstanceProcAddr resolves dispatchable
    // commands only; global commands (vkCreateInstance, enumeration commands,
    // ...) resolve solely in the NULL-instance table.  vkGetInstanceProcAddr
    // itself is always resolvable with an instance.
    if (std::strcmp(name, "vkGetInstanceProcAddr") == 0)
        return find_fn(kGlobalFns, sizeof(kGlobalFns) / sizeof(kGlobalFns[0]),
                       name);
    if (!aurora_icd::instance_command_available(
            name, inst->api_version, inst->enabled_extensions,
            device_extension_advertised))
        return nullptr;
    if (auto f = find_fn(kInstanceFns,
                         sizeof(kInstanceFns) / sizeof(kInstanceFns[0]), name))
        return f;
    return find_fn(kDeviceFns, sizeof(kDeviceFns) / sizeof(kDeviceFns[0]),
                   name);
}

PFN_vkVoidFunction lookup_physical(VkInstance_T* inst, const char* name) {
    if (!inst || !name) return nullptr;
    static const char* allowed[] = {
        "vkGetPhysicalDeviceFeatures",
        "vkGetPhysicalDeviceProperties",
        "vkGetPhysicalDeviceQueueFamilyProperties",
        "vkGetPhysicalDeviceMemoryProperties",
        "vkGetPhysicalDeviceFormatProperties",
        "vkGetPhysicalDeviceImageFormatProperties",
        "vkGetPhysicalDeviceFeatures2",
        "vkGetPhysicalDeviceFeatures2KHR",
        "vkGetPhysicalDeviceProperties2",
        "vkGetPhysicalDeviceProperties2KHR",
        "vkGetPhysicalDeviceQueueFamilyProperties2",
        "vkGetPhysicalDeviceQueueFamilyProperties2KHR",
        "vkGetPhysicalDeviceMemoryProperties2",
        "vkGetPhysicalDeviceMemoryProperties2KHR",
        "vkGetPhysicalDeviceFormatProperties2",
        "vkGetPhysicalDeviceFormatProperties2KHR",
        "vkGetPhysicalDeviceImageFormatProperties2",
        "vkGetPhysicalDeviceImageFormatProperties2KHR",
        "vkGetPhysicalDeviceSparseImageFormatProperties",
        "vkGetPhysicalDeviceSparseImageFormatProperties2",
        "vkGetPhysicalDeviceSparseImageFormatProperties2KHR",
        "vkGetPhysicalDeviceExternalBufferProperties",
        "vkGetPhysicalDeviceExternalBufferPropertiesKHR",
        "vkGetPhysicalDeviceExternalFenceProperties",
        "vkGetPhysicalDeviceExternalSemaphoreProperties",
        "vkGetPhysicalDeviceExternalFencePropertiesKHR",
        "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR",
        "vkGetPhysicalDeviceToolProperties",
        "vkEnumerateDeviceExtensionProperties",
        "vkEnumerateDeviceLayerProperties",
        "vkCreateDevice",
    };
    bool listed = false;
    for (const char* a : allowed)
        if (name_is(a, name)) listed = true;
    if (!listed) return nullptr;
    if (!aurora_icd::instance_command_available(
            name, inst->api_version, inst->enabled_extensions,
            device_extension_advertised))
        return nullptr;
    return find_fn(kInstanceFns, sizeof(kInstanceFns) / sizeof(kInstanceFns[0]),
                   name);
}

PFN_vkVoidFunction lookup_device(VkDevice_T* d, const char* name) {
    if (!d || !name) return nullptr;
    if (!aurora_icd::device_command_available(
            name, d->instance_api_version, d->enabled_extensions))
        return nullptr;
    return find_fn(kDeviceFns, sizeof(kDeviceFns) / sizeof(kDeviceFns[0]),
                   name);
}


}  // namespace aurora_icd
