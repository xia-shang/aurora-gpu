// Aurora Vulkan ICD internal shared declarations.
//
// Split from the single-file icd.cpp so subsystems live in separate translation
// units.  Module index:
//   icd_types.hpp              shared object model/constants/logging (included here)
//   icd_internal.hpp           shared internal declarations (this file)
//   icd.cpp                    loader-facing ICD interface, proc addr, test hook
//   icd_core.cpp               physical-device singleton and common helpers
//   icd_external_fd.cpp        OPAQUE_FD external fence/semaphore payload helpers
//   icd_formats.cpp            graphics subset format/layout helpers
//   icd_format_vulkan11.cpp    Vulkan 1.1 format compatibility, format-list and extended-usage rules
//   icd_function_tables.cpp    proc-address tables and extension capability helpers
//   icd_dispatch_build.cpp     pipeline layout slot assignment and dispatch constant-bank build
//   icd_graphics_host.cpp      indirect args + host graphics staging/ROP
//   icd_rtl_graphics.cpp       RTL graphics state/clear/topology/draw-input helpers
//   icd_rtl_draw.cpp           RTL draw job and image copy/blit execution
//   icd_rtl_draw_view.cpp      multiview/draw-view dispatch and clear helpers
//   icd_command_execute.cpp    command-buffer execution and sync validation
//   icd_instance.cpp           instance and physical-device queries
//   icd_device.cpp             device creation and device lifetime/properties
//   icd_queue_sync.cpp         queue submission, fences/semaphores/events, external FD sync
//   icd_memory.cpp             device memory, buffers, and images
//   icd_render_pass.cpp        render passes, framebuffers, samplers, buffer views
//   icd_descriptors.cpp        shader modules and descriptor sets/writes
//   icd_pipelines.cpp          pipeline layouts, pipelines, and caches
//   icd_command_pool.cpp       command pools and command buffer lifecycle
//   icd_command_recording.cpp  command recording, dynamic state, copy/blit/resolve validation
//   icd_graphics_commands.cpp  graphics command recording and dynamic state setters
//   icd_copy_commands2.cpp     copy_commands2 / Vulkan 1.3 copy entry points
//   icd_query.cpp              query pools and conditional rendering
//   icd_core11.cpp             Vulkan 1.1/1.2/1.3 core entry points and KHR aliases
#pragma once

#include "icd_types.hpp"

// VK_KHR_maintenance6 availability.  Commands added by the extension are
// available once the device extension is enabled (there is no core 1.4 in
// this ICD); feature-gated behavior (VkBindMemoryStatusKHR, null index buffer)
// additionally requires the maintenance6 feature.
inline bool maintenance6_extension_enabled(const VkDevice_T* dev) {
    return dev && dev->enabled_extensions.count("VK_KHR_maintenance6") != 0;
}
inline bool maintenance6_feature_enabled(const VkDevice_T* dev) {
    return maintenance6_extension_enabled(dev) && dev->maintenance6;
}

// VK_KHR_maintenance7 availability.  The feature member gates the mixed
// inline/secondary render-pass contents flags and the maintenance7 dynamic
// descriptor total-limit validation rules.
inline bool maintenance7_extension_enabled(const VkDevice_T* dev) {
    return dev && dev->enabled_extensions.count("VK_KHR_maintenance7") != 0;
}
inline bool maintenance7_feature_enabled(const VkDevice_T* dev) {
    return maintenance7_extension_enabled(dev) && dev->maintenance7;
}

// VK_KHR_maintenance5 availability.  The extension exposes the KHR entry
// points and *2 flag structures; the feature member gates the feature-level
// behavior list (VK_REMAINING_ARRAY_LAYERS, VK_WHOLE_SIZE vertex size,
// chained VkShaderModuleCreateInfo, cross-type image copy, buffer-view usage
// subset and the maintenance5 properties).
inline bool maintenance5_extension_enabled(const VkDevice_T* dev) {
    return dev && dev->enabled_extensions.count("VK_KHR_maintenance5") != 0;
}
inline bool maintenance5_feature_enabled(const VkDevice_T* dev) {
    return maintenance5_extension_enabled(dev) && dev->maintenance5;
}

// VK_EXT_memory_priority availability.  VkMemoryPriorityAllocateInfoEXT
// requires both the enabled extension and its memoryPriority feature.
inline bool memory_priority_extension_enabled(const VkDevice_T* dev) {
    return dev && dev->enabled_extensions.count("VK_EXT_memory_priority") != 0;
}

// VK_EXT_image_compression_control availability.  The extension command and
// VkImageCompressionControlEXT require the extension enabled at device create;
// controls and layout2 queries additionally require the imageCompressionControl
// feature bit enabled at device create.
inline bool image_compression_control_extension_enabled(
    const VkDevice_T* dev) {
    return dev &&
           dev->enabled_extensions.count("VK_EXT_image_compression_control") !=
               0;
}
inline bool image_compression_control_feature_enabled(
    const VkDevice_T* dev) {
    return image_compression_control_extension_enabled(dev) &&
           dev->image_compression_control;
}

// Shared VkImageCompressionControlEXT field validation (sType, pNext, flags,
// explicit plane count/pointer, fixed-rate flag bits) against the registry
// VUIDs 06747/06748 and 06743/06744.  Sets *fixed_rate_requested when the
// request asks for an actual fixed-rate mode (FIXED_RATE_DEFAULT or any
// non-NONE explicit plane rate): this ICD has only an uncompressed backing,
// so vkCreateImage rejects such requests with VK_ERROR_COMPRESSION_EXHAUSTED_EXT
// while format queries still report no supported fixed-rate rates.
inline VkResult validate_image_compression_control_fields(
    const VkImageCompressionControlEXT* cc, VkFormat format, const char* api,
    bool* fixed_rate_requested) {
    if (fixed_rate_requested) *fixed_rate_requested = false;
    if (!cc) return VK_ERROR_INITIALIZATION_FAILED;
    if (cc->sType != VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT) {
        ICD_ERROR("%s: bad VkImageCompressionControlEXT sType", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // cc->pNext continues the enclosing VkImageCreateInfo /
    // VkPhysicalDeviceImageFormatInfo2 chain; the caller validates that chain
    // for unknown, duplicate and cyclic structures.
    const VkImageCompressionFlagsEXT flags = cc->flags;
    if (flags != VK_IMAGE_COMPRESSION_DEFAULT_EXT &&
        flags != VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT &&
        flags != VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT &&
        flags != VK_IMAGE_COMPRESSION_DISABLED_EXT) {
        ICD_ERROR("%s: VkImageCompressionControlEXT flags 0x%x must be one "
                  "of DEFAULT/FIXED_RATE_DEFAULT/FIXED_RATE_EXPLICIT/"
                  "DISABLED (VUID-VkImageCompressionControlEXT-flags-06747)",
                  api, static_cast<unsigned>(flags));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (flags == VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT) {
        const uint32_t planes =
            is_ycbcr_planar_format(format) ? ycbcr_plane_count(format) : 1u;
        if (cc->compressionControlPlaneCount != planes) {
            ICD_ERROR("%s: VkImageCompressionControlEXT "
                      "compressionControlPlaneCount %u must equal the "
                      "format's %u plane(s) for FIXED_RATE_EXPLICIT "
                      "(VUID-VkImageCreateInfo-pNext-06743/06744)",
                      api, cc->compressionControlPlaneCount, planes);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!cc->pFixedRateFlags) {
            ICD_ERROR("%s: VkImageCompressionControlEXT pFixedRateFlags must "
                      "not be NULL with FIXED_RATE_EXPLICIT "
                      "(VUID-VkImageCompressionControlEXT-flags-06748)",
                      api);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        // Bitmask enum defines NONE=0 plus 1BPC..24BPC bits 0..23.
        constexpr VkImageCompressionFixedRateFlagsEXT kFixedRateMask =
            0x00FFFFFFu;
        bool any_rate = false;
        for (uint32_t i = 0; i < planes; ++i) {
            const VkImageCompressionFixedRateFlagsEXT rate =
                cc->pFixedRateFlags[i];
            if ((rate & ~kFixedRateMask) != 0) {
                ICD_ERROR("%s: VkImageCompressionControlEXT "
                          "pFixedRateFlags[%u]=0x%x has unknown bits",
                          api, i, static_cast<unsigned>(rate));
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (rate != VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT)
                any_rate = true;
        }
        if (fixed_rate_requested) *fixed_rate_requested = any_rate;
    } else if (flags == VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT) {
        if (fixed_rate_requested) *fixed_rate_requested = true;
    }
    return VK_SUCCESS;
}

// VK_KHR_map_memory2 availability.  The extension has no feature struct or
// feature bits; its commands are enabled by enabling the extension.
inline bool map_memory2_extension_enabled(const VkDevice_T* dev) {
    return dev && dev->enabled_extensions.count("VK_KHR_map_memory2") != 0;
}

// VK_EXT_depth_range_unrestricted availability.  The extension has no feature
// struct, feature bits, new functions or dependency metadata; enabling it
// removes the [0,1] range restrictions on viewport depth endpoints, depth
// bounds and clear depth values.
inline bool depth_range_unrestricted_enabled(const VkDevice_T* dev) {
    return dev &&
           dev->enabled_extensions.count("VK_EXT_depth_range_unrestricted") !=
               0;
}

// VK_EXT_depth_clamp_zero_one feature enabled at device creation.  The KHR
// name is the promoted alias of the same extension/feature.
inline bool depth_clamp_zero_one_enabled(const VkDevice_T* dev) {
    return dev && dev->depth_clamp_zero_one;
}

// VK_EXT_depth_clamp_control feature enabled at device creation.
inline bool depth_clamp_control_enabled(const VkDevice_T* dev) {
    return dev && dev->depth_clamp_control;
}

// 2-plane 4:4:4 formats are optional core Vulkan 1.3 formats; before 1.3 they
// require the VK_EXT_ycbcr_2plane_444_formats extension and its
// ycbcr2plane444Formats feature (VUID-VkImageCreateInfo-None-12279).
inline bool ycbcr_2plane444_formats_usable(const VkDevice_T* dev) {
    if (!dev) return false;
    if (dev->instance_api_version >= VK_API_VERSION_1_3) return true;
    return dev->ycbcr_2plane_444_formats &&
           dev->enabled_extensions.count("VK_EXT_ycbcr_2plane_444_formats") !=
               0;
}

// VK_EXT_ycbcr_image_arrays ycbcrImageArrays feature enabled at device
// creation.  Multi-layer YCbCr images and 2D_ARRAY conversion views are
// refused unless both the extension and the feature were enabled.
inline bool ycbcr_image_arrays_enabled(const VkDevice_T* dev) {
    return dev && dev->ycbcr_image_arrays &&
           dev->enabled_extensions.count("VK_EXT_ycbcr_image_arrays") != 0;
}

// VK_EXT_4444_formats packed 4-bit UNORM formats.  The extension feature
// struct was not promoted to Vulkan 1.3, so device use always requires the
// extension to be enabled and the corresponding per-format feature bit.
inline bool is_4444_packed_format(VkFormat format) {
    return format == VK_FORMAT_A4R4G4B4_UNORM_PACK16 ||
           format == VK_FORMAT_A4B4G4R4_UNORM_PACK16;
}

inline bool format_4444_usable(const VkDevice_T* dev, VkFormat format) {
    if (!is_4444_packed_format(format)) return true;
    if (!dev) return false;
    if (dev->enabled_extensions.count("VK_EXT_4444_formats") == 0)
        return false;
    if (format == VK_FORMAT_A4R4G4B4_UNORM_PACK16)
        return dev->format_a4r4g4b4;
    return dev->format_a4b4g4r4;
}

// VK_EXT_rgba10x6_formats packed 10-bit RGBA format.  The extension feature
// allows COLOR aspect image views of the 4-component format without a sampler
// YCbCr conversion; the bounded implementation gates sampled image/view and
// descriptor use on both the enabled extension and the feature bit.
inline bool is_rgba10x6_format(VkFormat format) {
    return format == VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16;
}

inline bool format_rgba10x6_usable(const VkDevice_T* dev, VkFormat format) {
    if (!is_rgba10x6_format(format)) return true;
    if (!dev) return false;
    if (dev->enabled_extensions.count("VK_EXT_rgba10x6_formats") == 0)
        return false;
    return dev->format_rgba10x6;
}

// VK_EXT_load_store_op_none (spec 1, no feature struct, no extension
// dependencies; promoted to VK_KHR_load_store_op_none and Vulkan 1.4) adds
// VK_ATTACHMENT_LOAD_OP_NONE_EXT and provides
// VK_ATTACHMENT_STORE_OP_NONE_EXT below Vulkan 1.3.  The store op is core
// Vulkan 1.3 (VK_ATTACHMENT_STORE_OP_NONE); the load op has no Vulkan 1.3
// core equivalent and is only usable when the extension is enabled.  Spec
// semantics are purely load/store access semantics: NONE load performs no
// clear/load access (contents inside the pass are undefined), and NONE store
// performs no store access when nothing was written (otherwise it is
// DONT_CARE-equivalent).  Both backends render directly into attachment
// backing storage, so a no-write render pass touches nothing and a written
// attachment keeps the rendered values as a permitted DONT_CARE outcome.
inline bool load_store_op_none_load_usable(const VkDevice_T* dev) {
    return dev &&
           dev->enabled_extensions.count("VK_EXT_load_store_op_none") != 0;
}

inline bool load_store_op_none_store_usable(const VkDevice_T* dev) {
    if (!dev) return false;
    return dev->instance_api_version >= VK_API_VERSION_1_3 ||
           dev->enabled_extensions.count("VK_EXT_load_store_op_none") != 0;
}

inline bool attachment_load_op_supported(const VkDevice_T* dev,
                                         VkAttachmentLoadOp op) {
    if (op == VK_ATTACHMENT_LOAD_OP_LOAD ||
        op == VK_ATTACHMENT_LOAD_OP_CLEAR ||
        op == VK_ATTACHMENT_LOAD_OP_DONT_CARE)
        return true;
    if (op == VK_ATTACHMENT_LOAD_OP_NONE_EXT)
        return load_store_op_none_load_usable(dev);
    return false;
}

inline bool attachment_store_op_supported(const VkDevice_T* dev,
                                          VkAttachmentStoreOp op) {
    if (op == VK_ATTACHMENT_STORE_OP_STORE ||
        op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
        return true;
    if (op == VK_ATTACHMENT_STORE_OP_NONE_EXT)
        return load_store_op_none_store_usable(dev);
    return false;
}

// VK_EXT_pipeline_creation_feedback has no feature struct and no extension
// dependencies; it was promoted to core Vulkan 1.3.  The feedback create-info
// pNext structure is valid as core 1.3 or when the extension is enabled on an
// older API version.
inline bool pipeline_creation_feedback_usable(const VkDevice_T* dev) {
    if (!dev) return false;
    if (dev->instance_api_version >= VK_API_VERSION_1_3) return true;
    return dev->enabled_extensions.count(
               "VK_EXT_pipeline_creation_feedback") != 0;
}

// Loader-facing Vulkan entry point declarations (definitions live in the
// icd_*.cpp entry-point modules).
extern "C" {
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceVersion(uint32_t*);
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(
    const char*, uint32_t*, VkExtensionProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceLayerProperties(
    uint32_t*, VkLayerProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateInstance(const VkInstanceCreateInfo*,
                                                const VkAllocationCallbacks*,
                                                VkInstance*);
VKAPI_ATTR void VKAPI_CALL vkDestroyInstance(VkInstance,
                                             const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkEnumeratePhysicalDevices(VkInstance, uint32_t*,
                                                          VkPhysicalDevice*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures(
    VkPhysicalDevice, VkPhysicalDeviceFeatures*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties(
    VkPhysicalDevice, VkPhysicalDeviceProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties(
    VkPhysicalDevice, VkFormat, VkFormatProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceImageFormatProperties(
    VkPhysicalDevice, VkFormat, VkImageType, VkImageTiling,
    VkImageUsageFlags, VkImageCreateFlags, VkImageFormatProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties2(
    VkPhysicalDevice, VkPhysicalDeviceProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties2(
    VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties2(
    VkPhysicalDevice, VkFormat, VkFormatProperties2*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceImageFormatProperties2(
    VkPhysicalDevice, const VkPhysicalDeviceImageFormatInfo2*,
    VkImageFormatProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceSparseImageFormatProperties(
    VkPhysicalDevice, VkFormat, VkImageType, VkSampleCountFlagBits,
    VkImageUsageFlags, VkImageTiling, uint32_t*,
    VkSparseImageFormatProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceExternalBufferProperties(
    VkPhysicalDevice, const VkPhysicalDeviceExternalBufferInfo*,
    VkExternalBufferProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceExternalBufferPropertiesKHR(
    VkPhysicalDevice, const VkPhysicalDeviceExternalBufferInfo*,
    VkExternalBufferProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceExternalFenceProperties(
    VkPhysicalDevice, const VkPhysicalDeviceExternalFenceInfo*,
    VkExternalFenceProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceExternalSemaphoreProperties(
    VkPhysicalDevice, const VkPhysicalDeviceExternalSemaphoreInfo*,
    VkExternalSemaphoreProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceExternalFencePropertiesKHR(
    VkPhysicalDevice, const VkPhysicalDeviceExternalFenceInfo*,
    VkExternalFenceProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceExternalSemaphorePropertiesKHR(
    VkPhysicalDevice, const VkPhysicalDeviceExternalSemaphoreInfo*,
    VkExternalSemaphoreProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceLayerProperties(
    VkPhysicalDevice, uint32_t*, VkLayerProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDevice(
    VkPhysicalDevice, const VkDeviceCreateInfo*,
    const VkAllocationCallbacks*, VkDevice*);
VKAPI_ATTR void VKAPI_CALL vkDestroyDevice(VkDevice,
                                           const VkAllocationCallbacks*);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice,
                                                             const char*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue(VkDevice, uint32_t, uint32_t,
                                            VkQueue*);
VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit(VkQueue, uint32_t,
                                             const VkSubmitInfo*, VkFence);
VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit2(VkQueue, uint32_t,
                                              const VkSubmitInfo2*, VkFence);
VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit2KHR(VkQueue, uint32_t,
                                                 const VkSubmitInfo2*,
                                                 VkFence);
VKAPI_ATTR VkResult VKAPI_CALL vkQueueWaitIdle(VkQueue);
VKAPI_ATTR VkResult VKAPI_CALL vkQueueBindSparse(VkQueue, uint32_t,
                                                 const VkBindSparseInfo*,
                                                 VkFence);
VKAPI_ATTR VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice);
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateMemory(
    VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*,
    VkDeviceMemory*);
VKAPI_ATTR void VKAPI_CALL vkFreeMemory(VkDevice, VkDeviceMemory,
                                        const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkMapMemory(VkDevice, VkDeviceMemory,
                                           VkDeviceSize, VkDeviceSize,
                                           VkMemoryMapFlags, void**);
VKAPI_ATTR void VKAPI_CALL vkUnmapMemory(VkDevice, VkDeviceMemory);
VKAPI_ATTR VkResult VKAPI_CALL vkMapMemory2KHR(
    VkDevice, const VkMemoryMapInfoKHR*, void**);
VKAPI_ATTR VkResult VKAPI_CALL vkUnmapMemory2KHR(
    VkDevice, const VkMemoryUnmapInfoKHR*);
VKAPI_ATTR VkResult VKAPI_CALL vkFlushMappedMemoryRanges(
    VkDevice, uint32_t, const VkMappedMemoryRange*);
VKAPI_ATTR VkResult VKAPI_CALL vkInvalidateMappedMemoryRanges(
    VkDevice, uint32_t, const VkMappedMemoryRange*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceMemoryCommitment(VkDevice,
                                                       VkDeviceMemory,
                                                       VkDeviceSize*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetMemoryFdKHR(
    VkDevice, const VkMemoryGetFdInfoKHR*, int*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetMemoryFdPropertiesKHR(
    VkDevice, VkExternalMemoryHandleTypeFlagBits, int,
    VkMemoryFdPropertiesKHR*);
VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements(
    VkDevice, VkBuffer, VkMemoryRequirements*);
VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory(VkDevice, VkBuffer,
                                                  VkDeviceMemory,
                                                  VkDeviceSize);
VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements(VkDevice, VkImage,
                                                        VkMemoryRequirements*);
VKAPI_ATTR VkResult VKAPI_CALL vkBindImageMemory(VkDevice, VkImage,
                                                 VkDeviceMemory, VkDeviceSize);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateBuffer(VkDevice,
                                              const VkBufferCreateInfo*,
                                              const VkAllocationCallbacks*,
                                              VkBuffer*);
VKAPI_ATTR void VKAPI_CALL vkDestroyBuffer(VkDevice, VkBuffer,
                                           const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateImage(VkDevice,
                                             const VkImageCreateInfo*,
                                             const VkAllocationCallbacks*,
                                             VkImage*);
VKAPI_ATTR void VKAPI_CALL vkDestroyImage(VkDevice, VkImage,
                                          const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateImageView(VkDevice,
                                                 const VkImageViewCreateInfo*,
                                                 const VkAllocationCallbacks*,
                                                 VkImageView*);
VKAPI_ATTR void VKAPI_CALL vkDestroyImageView(VkDevice, VkImageView,
                                              const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSampler(VkDevice,
                                               const VkSamplerCreateInfo*,
                                               const VkAllocationCallbacks*,
                                               VkSampler*);
VKAPI_ATTR void VKAPI_CALL vkDestroySampler(VkDevice, VkSampler,
                                            const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateBufferView(
    VkDevice, const VkBufferViewCreateInfo*, const VkAllocationCallbacks*,
    VkBufferView*);
VKAPI_ATTR void VKAPI_CALL vkDestroyBufferView(VkDevice, VkBufferView,
                                               const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateShaderModule(
    VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*,
    VkShaderModule*);
VKAPI_ATTR void VKAPI_CALL vkDestroyShaderModule(VkDevice, VkShaderModule,
                                                 const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkGetShaderModuleIdentifierEXT(
    VkDevice, VkShaderModule, VkShaderModuleIdentifierEXT*);
VKAPI_ATTR void VKAPI_CALL vkGetShaderModuleCreateInfoIdentifierEXT(
    VkDevice, const VkShaderModuleCreateInfo*, VkShaderModuleIdentifierEXT*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPipelinePropertiesEXT(
    VkDevice, const VkPipelineInfoEXT*, VkBaseOutStructure*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPipelineExecutablePropertiesKHR(
    VkDevice, const VkPipelineInfoKHR*, uint32_t*,
    VkPipelineExecutablePropertiesKHR*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPipelineExecutableStatisticsKHR(
    VkDevice, const VkPipelineExecutableInfoKHR*, uint32_t*,
    VkPipelineExecutableStatisticKHR*);
VKAPI_ATTR VkResult VKAPI_CALL
vkGetPipelineExecutableInternalRepresentationsKHR(
    VkDevice, const VkPipelineExecutableInfoKHR*, uint32_t*,
    VkPipelineExecutableInternalRepresentationKHR*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorSetLayout(
    VkDevice, const VkDescriptorSetLayoutCreateInfo*,
    const VkAllocationCallbacks*, VkDescriptorSetLayout*);
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorSetLayout(
    VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorPool(
    VkDevice, const VkDescriptorPoolCreateInfo*,
    const VkAllocationCallbacks*, VkDescriptorPool*);
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorPool(VkDevice, VkDescriptorPool,
                                                   const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkResetDescriptorPool(VkDevice,
                                                     VkDescriptorPool,
                                                     VkDescriptorPoolResetFlags);
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateDescriptorSets(
    VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
VKAPI_ATTR VkResult VKAPI_CALL vkFreeDescriptorSets(VkDevice,
                                                    VkDescriptorPool, uint32_t,
                                                    const VkDescriptorSet*);
VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSets(
    VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t,
    const VkCopyDescriptorSet*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineLayout(
    VkDevice, const VkPipelineLayoutCreateInfo*,
    const VkAllocationCallbacks*, VkPipelineLayout*);
VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineLayout(VkDevice,
                                                   VkPipelineLayout,
                                                   const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateComputePipelines(
    VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*,
    const VkAllocationCallbacks*, VkPipeline*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateGraphicsPipelines(
    VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo*,
    const VkAllocationCallbacks*, VkPipeline*);
VKAPI_ATTR void VKAPI_CALL vkDestroyPipeline(VkDevice, VkPipeline,
                                             const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineCache(
    VkDevice, const VkPipelineCacheCreateInfo*, const VkAllocationCallbacks*,
    VkPipelineCache*);
VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineCache(VkDevice, VkPipelineCache,
                                                  const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPipelineCacheData(VkDevice,
                                                      VkPipelineCache,
                                                      size_t*, void*);
VKAPI_ATTR VkResult VKAPI_CALL vkMergePipelineCaches(
    VkDevice, VkPipelineCache, uint32_t, const VkPipelineCache*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateCommandPool(
    VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*,
    VkCommandPool*);
VKAPI_ATTR void VKAPI_CALL vkDestroyCommandPool(VkDevice, VkCommandPool,
                                                const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandPool(VkDevice, VkCommandPool,
                                                  VkCommandPoolResetFlags);
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateCommandBuffers(
    VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
VKAPI_ATTR void VKAPI_CALL vkFreeCommandBuffers(VkDevice, VkCommandPool,
                                                uint32_t,
                                                const VkCommandBuffer*);
VKAPI_ATTR VkResult VKAPI_CALL vkBeginCommandBuffer(
    VkCommandBuffer, const VkCommandBufferBeginInfo*);
VKAPI_ATTR VkResult VKAPI_CALL vkEndCommandBuffer(VkCommandBuffer);
VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandBuffer(VkCommandBuffer,
                                                    VkCommandBufferResetFlags);
VKAPI_ATTR void VKAPI_CALL vkCmdBindPipeline(VkCommandBuffer,
                                             VkPipelineBindPoint, VkPipeline);
VKAPI_ATTR void VKAPI_CALL vkCmdSetViewport(VkCommandBuffer, uint32_t,
                                             uint32_t, const VkViewport*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetScissor(VkCommandBuffer, uint32_t,
                                            uint32_t, const VkRect2D*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetLineWidth(VkCommandBuffer, float);
VKAPI_ATTR void VKAPI_CALL vkCmdSetBlendConstants(VkCommandBuffer,
                                                  const float blendConstants[4]);
VKAPI_ATTR void VKAPI_CALL vkCmdSetStencilTestEnable(VkCommandBuffer,
                                                     VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetStencilOp(
    VkCommandBuffer, VkStencilFaceFlags, VkStencilOp, VkStencilOp,
    VkStencilOp, VkCompareOp);
VKAPI_ATTR void VKAPI_CALL vkCmdSetStencilCompareMask(VkCommandBuffer,
                                                      VkStencilFaceFlags,
                                                      uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdSetStencilWriteMask(VkCommandBuffer,
                                                    VkStencilFaceFlags,
                                                    uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdSetStencilReference(VkCommandBuffer,
                                                    VkStencilFaceFlags,
                                                    uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthBoundsTestEnable(VkCommandBuffer,
                                                         VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthBounds(VkCommandBuffer, float,
                                               float);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthBiasEnable(VkCommandBuffer, VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthBias(VkCommandBuffer, float, float,
                                             float);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthBias2EXT(
    VkCommandBuffer, const VkDepthBiasInfoEXT*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetPrimitiveTopology(VkCommandBuffer,
                                                     VkPrimitiveTopology);
VKAPI_ATTR void VKAPI_CALL vkCmdSetPrimitiveRestartEnable(VkCommandBuffer,
                                                          VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdBindVertexBuffers2(
    VkCommandBuffer, uint32_t, uint32_t, const VkBuffer*,
    const VkDeviceSize*, const VkDeviceSize*, const VkDeviceSize*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetViewportWithCount(VkCommandBuffer,
                                                     uint32_t,
                                                     const VkViewport*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetScissorWithCount(VkCommandBuffer, uint32_t,
                                                    const VkRect2D*);
VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorSets(
    VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t,
    const VkDescriptorSet*, uint32_t, const uint32_t*);
VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorSets2KHR(
    VkCommandBuffer, const VkBindDescriptorSetsInfoKHR*);
VKAPI_ATTR void VKAPI_CALL vkCmdPushDescriptorSetKHR(
    VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t,
    const VkWriteDescriptorSet*);
VKAPI_ATTR void VKAPI_CALL vkCmdPushDescriptorSet2KHR(
    VkCommandBuffer, const VkPushDescriptorSetInfoKHR*);
VKAPI_ATTR void VKAPI_CALL vkCmdPushDescriptorSetWithTemplateKHR(
    VkCommandBuffer, VkDescriptorUpdateTemplate, VkPipelineLayout, uint32_t,
    const void*);
VKAPI_ATTR void VKAPI_CALL vkCmdPushDescriptorSetWithTemplate2KHR(
    VkCommandBuffer, const VkPushDescriptorSetWithTemplateInfoKHR*);
// Optional VK_EXT_descriptor_buffer maintenance6 interaction commands are
// exported only to reject loudly: VK_EXT_descriptor_buffer is not advertised
// or implemented, and these symbols are intentionally absent from the
// dispatch/extension metadata tables (proc address always NULL).
VKAPI_ATTR void VKAPI_CALL vkCmdSetDescriptorBufferOffsets2EXT(
    VkCommandBuffer, const VkSetDescriptorBufferOffsetsInfoEXT*);
VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorBufferEmbeddedSamplers2EXT(
    VkCommandBuffer, const VkBindDescriptorBufferEmbeddedSamplersInfoEXT*);
VKAPI_ATTR void VKAPI_CALL vkCmdPushConstants(
    VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t, uint32_t,
    const void*);
VKAPI_ATTR void VKAPI_CALL vkCmdPushConstants2KHR(
    VkCommandBuffer, const VkPushConstantsInfoKHR*);
VKAPI_ATTR void VKAPI_CALL vkCmdDispatch(VkCommandBuffer, uint32_t, uint32_t,
                                         uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDispatchIndirect(VkCommandBuffer, VkBuffer,
                                                 VkDeviceSize);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(VkCommandBuffer, VkBuffer, VkBuffer,
                                           uint32_t,
                                           const VkBufferCopy*);
VKAPI_ATTR void VKAPI_CALL vkCmdFillBuffer(VkCommandBuffer, VkBuffer,
                                           VkDeviceSize, VkDeviceSize,
                                           uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdUpdateBuffer(VkCommandBuffer, VkBuffer,
                                             VkDeviceSize, VkDeviceSize,
                                             const void*);
VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(
    VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags,
    VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t,
    const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*);
VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier2(
    VkCommandBuffer, const VkDependencyInfo*);
VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier2KHR(
    VkCommandBuffer, const VkDependencyInfo*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateFence(VkDevice,
                                             const VkFenceCreateInfo*,
                                             const VkAllocationCallbacks*,
                                             VkFence*);
VKAPI_ATTR void VKAPI_CALL vkDestroyFence(VkDevice, VkFence,
                                          const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetFenceStatus(VkDevice, VkFence);
VKAPI_ATTR VkResult VKAPI_CALL vkResetFences(VkDevice, uint32_t,
                                             const VkFence*);
VKAPI_ATTR VkResult VKAPI_CALL vkWaitForFences(VkDevice, uint32_t,
                                               const VkFence*, VkBool32,
                                               uint64_t);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSemaphore(
    VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*,
    VkSemaphore*);
VKAPI_ATTR void VKAPI_CALL vkDestroySemaphore(VkDevice, VkSemaphore,
                                              const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetSemaphoreCounterValue(VkDevice,
                                                          VkSemaphore,
                                                          uint64_t*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetSemaphoreCounterValueKHR(VkDevice,
                                                             VkSemaphore,
                                                             uint64_t*);
VKAPI_ATTR VkResult VKAPI_CALL vkWaitSemaphoresKHR(
    VkDevice, const VkSemaphoreWaitInfo*, uint64_t);
VKAPI_ATTR VkResult VKAPI_CALL vkSignalSemaphoreKHR(
    VkDevice, const VkSemaphoreSignalInfo*);
VKAPI_ATTR void VKAPI_CALL vkResetQueryPoolEXT(VkDevice, VkQueryPool,
                                               uint32_t, uint32_t);
VKAPI_ATTR VkResult VKAPI_CALL vkWaitSemaphores(
    VkDevice, const VkSemaphoreWaitInfo*, uint64_t);
VKAPI_ATTR VkResult VKAPI_CALL vkWaitSemaphoresKHR(
    VkDevice, const VkSemaphoreWaitInfo*, uint64_t);
VKAPI_ATTR VkResult VKAPI_CALL vkSignalSemaphore(
    VkDevice, const VkSemaphoreSignalInfo*);
VKAPI_ATTR VkResult VKAPI_CALL vkSignalSemaphoreKHR(
    VkDevice, const VkSemaphoreSignalInfo*);
VKAPI_ATTR VkResult VKAPI_CALL vkImportFenceFdKHR(
    VkDevice, const VkImportFenceFdInfoKHR*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetFenceFdKHR(
    VkDevice, const VkFenceGetFdInfoKHR*, int*);
VKAPI_ATTR VkResult VKAPI_CALL vkImportSemaphoreFdKHR(
    VkDevice, const VkImportSemaphoreFdInfoKHR*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetSemaphoreFdKHR(
    VkDevice, const VkSemaphoreGetFdInfoKHR*, int*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateEvent(VkDevice,
                                             const VkEventCreateInfo*,
                                             const VkAllocationCallbacks*,
                                             VkEvent*);
VKAPI_ATTR void VKAPI_CALL vkDestroyEvent(VkDevice, VkEvent,
                                          const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetEventStatus(VkDevice, VkEvent);
VKAPI_ATTR VkResult VKAPI_CALL vkSetEvent(VkDevice, VkEvent);
VKAPI_ATTR VkResult VKAPI_CALL vkResetEvent(VkDevice, VkEvent);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateQueryPool(
    VkDevice, const VkQueryPoolCreateInfo*, const VkAllocationCallbacks*,
    VkQueryPool*);
VKAPI_ATTR void VKAPI_CALL vkDestroyQueryPool(VkDevice, VkQueryPool,
                                              const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkResetQueryPool(VkDevice, VkQueryPool, uint32_t,
                                            uint32_t);
VKAPI_ATTR void VKAPI_CALL vkResetQueryPoolEXT(VkDevice, VkQueryPool,
                                               uint32_t, uint32_t);
VKAPI_ATTR VkResult VKAPI_CALL vkGetQueryPoolResults(
    VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize,
    VkQueryResultFlags);
VKAPI_ATTR void VKAPI_CALL vkCmdResetQueryPool(VkCommandBuffer, VkQueryPool,
                                               uint32_t, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp(VkCommandBuffer,
                                               VkPipelineStageFlagBits,
                                               VkQueryPool, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdBeginQuery(VkCommandBuffer, VkQueryPool,
                                           uint32_t, VkQueryControlFlags);
VKAPI_ATTR void VKAPI_CALL vkCmdEndQuery(VkCommandBuffer, VkQueryPool,
                                         uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyQueryPoolResults(
    VkCommandBuffer, VkQueryPool, uint32_t, uint32_t, VkBuffer, VkDeviceSize,
    VkDeviceSize, VkQueryResultFlags);
VKAPI_ATTR void VKAPI_CALL vkCmdBeginConditionalRenderingEXT(
    VkCommandBuffer, const VkConditionalRenderingBeginInfoEXT*);
VKAPI_ATTR void VKAPI_CALL vkCmdEndConditionalRenderingEXT(VkCommandBuffer);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance,
                                                               const char*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceToolProperties(
    VkPhysicalDevice, uint32_t*, VkPhysicalDeviceToolProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceCooperativeMatrixFeaturesKHR(
    VkPhysicalDevice, VkPhysicalDeviceCooperativeMatrixFeaturesKHR*);
VKAPI_ATTR VkResult VKAPI_CALL
vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
    VkPhysicalDevice, uint32_t*, VkCooperativeMatrixPropertiesKHR*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceGroupPeerMemoryFeatures(
    VkDevice, uint32_t, uint32_t, uint32_t, VkPeerMemoryFeatureFlags*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue2(VkDevice,
                                             const VkDeviceQueueInfo2*,
                                             VkQueue*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateRenderPass(
    VkDevice, const VkRenderPassCreateInfo*, const VkAllocationCallbacks*,
    VkRenderPass*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateRenderPass2(
    VkDevice, const VkRenderPassCreateInfo2*, const VkAllocationCallbacks*,
    VkRenderPass*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateRenderPass2KHR(
    VkDevice, const VkRenderPassCreateInfo2*, const VkAllocationCallbacks*,
    VkRenderPass*);
VKAPI_ATTR void VKAPI_CALL vkDestroyRenderPass(VkDevice, VkRenderPass,
                                               const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateFramebuffer(
    VkDevice, const VkFramebufferCreateInfo*, const VkAllocationCallbacks*,
    VkFramebuffer*);
VKAPI_ATTR void VKAPI_CALL vkDestroyFramebuffer(VkDevice, VkFramebuffer,
                                                const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkGetImageSubresourceLayout(
    VkDevice, VkImage, const VkImageSubresource*, VkSubresourceLayout*);
VKAPI_ATTR void VKAPI_CALL vkGetImageSubresourceLayout2EXT(
    VkDevice, VkImage, const VkImageSubresource2KHR*,
    VkSubresourceLayout2KHR*);
VKAPI_ATTR void VKAPI_CALL vkGetImageSubresourceLayout2KHR(
    VkDevice, VkImage, const VkImageSubresource2KHR*,
    VkSubresourceLayout2KHR*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceImageSubresourceLayoutKHR(
    VkDevice, const VkDeviceImageSubresourceInfoKHR*,
    VkSubresourceLayout2KHR*);
VKAPI_ATTR void VKAPI_CALL vkCmdBeginRenderPass(
    VkCommandBuffer, const VkRenderPassBeginInfo*, VkSubpassContents);
VKAPI_ATTR void VKAPI_CALL vkCmdEndRenderPass(VkCommandBuffer);
VKAPI_ATTR void VKAPI_CALL vkCmdNextSubpass(VkCommandBuffer,
                                            VkSubpassContents);
VKAPI_ATTR void VKAPI_CALL vkCmdNextSubpass2(
    VkCommandBuffer, const VkSubpassBeginInfo*, const VkSubpassEndInfo*);
VKAPI_ATTR void VKAPI_CALL vkCmdNextSubpass2KHR(
    VkCommandBuffer, const VkSubpassBeginInfo*, const VkSubpassEndInfo*);
VKAPI_ATTR void VKAPI_CALL vkCmdBeginRendering(VkCommandBuffer,
                                               const VkRenderingInfo*);
VKAPI_ATTR void VKAPI_CALL vkCmdEndRendering(VkCommandBuffer);
VKAPI_ATTR void VKAPI_CALL vkCmdExecuteCommands(VkCommandBuffer, uint32_t,
                                                const VkCommandBuffer*);
VKAPI_ATTR void VKAPI_CALL vkCmdBindVertexBuffers(
    VkCommandBuffer, uint32_t, uint32_t, const VkBuffer*,
    const VkDeviceSize*);
VKAPI_ATTR void VKAPI_CALL vkCmdBindIndexBuffer(VkCommandBuffer, VkBuffer,
                                                VkDeviceSize, VkIndexType);
VKAPI_ATTR void VKAPI_CALL vkCmdBindIndexBuffer2KHR(VkCommandBuffer, VkBuffer,
                                                    VkDeviceSize, VkDeviceSize,
                                                    VkIndexType);
VKAPI_ATTR void VKAPI_CALL vkCmdSetViewport(VkCommandBuffer, uint32_t,
                                            uint32_t, const VkViewport*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetScissor(VkCommandBuffer, uint32_t, uint32_t,
                                           const VkRect2D*);
VKAPI_ATTR void VKAPI_CALL vkCmdDraw(VkCommandBuffer, uint32_t, uint32_t,
                                     uint32_t, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexed(VkCommandBuffer, uint32_t, uint32_t,
                                            uint32_t, int32_t, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirect(VkCommandBuffer, VkBuffer,
                                             VkDeviceSize, uint32_t,
                                             uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirect(VkCommandBuffer, VkBuffer,
                                                    VkDeviceSize, uint32_t,
                                                    uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirectCount(VkCommandBuffer, VkBuffer,
                                                  VkDeviceSize, VkBuffer,
                                                  VkDeviceSize, uint32_t,
                                                  uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirectCount(
    VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t,
    uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirectCountKHR(
    VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t,
    uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexedIndirectCountKHR(
    VkCommandBuffer, VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, uint32_t,
    uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdSetViewport(VkCommandBuffer, uint32_t,
                                            uint32_t, const VkViewport*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetScissor(VkCommandBuffer, uint32_t, uint32_t,
                                           const VkRect2D*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetLineWidth(VkCommandBuffer, float);
VKAPI_ATTR void VKAPI_CALL vkCmdSetCullMode(VkCommandBuffer, VkCullModeFlags);
VKAPI_ATTR void VKAPI_CALL vkCmdSetFrontFace(VkCommandBuffer, VkFrontFace);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthTestEnable(VkCommandBuffer, VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthWriteEnable(VkCommandBuffer, VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthCompareOp(VkCommandBuffer, VkCompareOp);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawMultiEXT(VkCommandBuffer, uint32_t,
                                             const VkMultiDrawInfoEXT*,
                                             uint32_t, uint32_t, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDrawMultiIndexedEXT(
    VkCommandBuffer, uint32_t, const VkMultiDrawIndexedInfoEXT*, uint32_t,
    uint32_t, uint32_t, const int32_t*);
VKAPI_ATTR void VKAPI_CALL vkCmdClearColorImage(
    VkCommandBuffer, VkImage, VkImageLayout, const VkClearColorValue*,
    uint32_t, const VkImageSubresourceRange*);
VKAPI_ATTR void VKAPI_CALL vkCmdClearDepthStencilImage(
    VkCommandBuffer, VkImage, VkImageLayout, const VkClearDepthStencilValue*,
    uint32_t, const VkImageSubresourceRange*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer(
    VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t,
    const VkBufferImageCopy*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage(
    VkCommandBuffer, VkBuffer, VkImage, VkImageLayout, uint32_t,
    const VkBufferImageCopy*);
VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage(
    VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t,
    const VkImageResolve*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage(
    VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t,
    const VkImageCopy*);
VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage(
    VkCommandBuffer, VkImage, VkImageLayout, VkImage, VkImageLayout, uint32_t,
    const VkImageBlit*, VkFilter);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer2(
    VkCommandBuffer, const VkCopyBufferInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage2(
    VkCommandBuffer, const VkCopyImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage2(
    VkCommandBuffer, const VkCopyBufferToImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer2(
    VkCommandBuffer, const VkCopyImageToBufferInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage2(
    VkCommandBuffer, const VkBlitImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage2(
    VkCommandBuffer, const VkResolveImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer2KHR(
    VkCommandBuffer, const VkCopyBufferInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage2KHR(
    VkCommandBuffer, const VkCopyImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage2KHR(
    VkCommandBuffer, const VkCopyBufferToImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer2KHR(
    VkCommandBuffer, const VkCopyImageToBufferInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage2KHR(
    VkCommandBuffer, const VkBlitImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkCmdResolveImage2KHR(
    VkCommandBuffer, const VkResolveImageInfo2*);
VKAPI_ATTR void VKAPI_CALL vkGetImageSparseMemoryRequirements(
    VkDevice, VkImage, uint32_t*, VkSparseImageMemoryRequirements*);
VKAPI_ATTR void VKAPI_CALL vkGetRenderAreaGranularity(VkDevice, VkRenderPass,
                                                      VkExtent2D*);
VKAPI_ATTR void VKAPI_CALL vkGetRenderingAreaGranularityKHR(
    VkDevice, const VkRenderingAreaInfoKHR*, VkExtent2D*);
VKAPI_ATTR void VKAPI_CALL vkCmdClearAttachments(
    VkCommandBuffer, uint32_t, const VkClearAttachment*, uint32_t,
    const VkClearRect*);
VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory2(
    VkDevice, uint32_t, const VkBindBufferMemoryInfo*);
VKAPI_ATTR VkResult VKAPI_CALL vkBindImageMemory2(
    VkDevice, uint32_t, const VkBindImageMemoryInfo*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDeviceMask(VkCommandBuffer, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDispatchBase(VkCommandBuffer, uint32_t,
                                             uint32_t, uint32_t, uint32_t,
                                             uint32_t, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements2(
    VkDevice, const VkImageMemoryRequirementsInfo2*,
    VkMemoryRequirements2*);
VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements2(
    VkDevice, const VkBufferMemoryRequirementsInfo2*,
    VkMemoryRequirements2*);
VKAPI_ATTR void VKAPI_CALL vkGetImageSparseMemoryRequirements2(
    VkDevice, const VkImageSparseMemoryRequirementsInfo2*, uint32_t*,
    VkSparseImageMemoryRequirements2*);
VKAPI_ATTR void VKAPI_CALL vkTrimCommandPool(VkDevice, VkCommandPool,
                                             VkCommandPoolTrimFlags);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSamplerYcbcrConversion(
    VkDevice, const VkSamplerYcbcrConversionCreateInfo*,
    const VkAllocationCallbacks*, VkSamplerYcbcrConversion*);
VKAPI_ATTR void VKAPI_CALL vkDestroySamplerYcbcrConversion(
    VkDevice, VkSamplerYcbcrConversion, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSamplerYcbcrConversionKHR(
    VkDevice, const VkSamplerYcbcrConversionCreateInfo*,
    const VkAllocationCallbacks*, VkSamplerYcbcrConversion*);
VKAPI_ATTR void VKAPI_CALL vkDestroySamplerYcbcrConversionKHR(
    VkDevice, VkSamplerYcbcrConversion, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorUpdateTemplate(
    VkDevice, const VkDescriptorUpdateTemplateCreateInfo*,
    const VkAllocationCallbacks*, VkDescriptorUpdateTemplate*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorUpdateTemplateKHR(
    VkDevice, const VkDescriptorUpdateTemplateCreateInfo*,
    const VkAllocationCallbacks*, VkDescriptorUpdateTemplate*);
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorUpdateTemplate(
    VkDevice, VkDescriptorUpdateTemplate, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorUpdateTemplateKHR(
    VkDevice, VkDescriptorUpdateTemplate, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSetWithTemplate(
    VkDevice, VkDescriptorSet, VkDescriptorUpdateTemplate, const void*);
VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSetWithTemplateKHR(
    VkDevice, VkDescriptorSet, VkDescriptorUpdateTemplate, const void*);
VKAPI_ATTR void VKAPI_CALL vkGetDescriptorSetLayoutSupport(
    VkDevice, const VkDescriptorSetLayoutCreateInfo*,
    VkDescriptorSetLayoutSupport*);
VKAPI_ATTR void VKAPI_CALL vkCmdBeginRenderPass2(
    VkCommandBuffer, const VkRenderPassBeginInfo*,
    const VkSubpassBeginInfo*);
VKAPI_ATTR void VKAPI_CALL vkCmdBeginRenderPass2KHR(
    VkCommandBuffer, const VkRenderPassBeginInfo*,
    const VkSubpassBeginInfo*);
VKAPI_ATTR void VKAPI_CALL vkCmdEndRenderPass2(VkCommandBuffer,
                                               const VkSubpassEndInfo*);
VKAPI_ATTR void VKAPI_CALL vkCmdEndRenderPass2KHR(
    VkCommandBuffer, const VkSubpassEndInfo*);
VKAPI_ATTR uint64_t VKAPI_CALL vkGetBufferOpaqueCaptureAddress(
    VkDevice, const VkBufferDeviceAddressInfo*);
VKAPI_ATTR uint64_t VKAPI_CALL vkGetBufferOpaqueCaptureAddressKHR(
    VkDevice, const VkBufferDeviceAddressInfo*);
VKAPI_ATTR uint64_t VKAPI_CALL vkGetDeviceMemoryOpaqueCaptureAddress(
    VkDevice, const VkDeviceMemoryOpaqueCaptureAddressInfo*);
VKAPI_ATTR uint64_t VKAPI_CALL vkGetDeviceMemoryOpaqueCaptureAddressKHR(
    VkDevice, const VkDeviceMemoryOpaqueCaptureAddressInfo*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreatePrivateDataSlot(
    VkDevice, const VkPrivateDataSlotCreateInfo*,
    const VkAllocationCallbacks*, VkPrivateDataSlot*);
VKAPI_ATTR void VKAPI_CALL vkDestroyPrivateDataSlot(
    VkDevice, VkPrivateDataSlot, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkSetPrivateData(VkDevice, VkObjectType,
                                                uint64_t, VkPrivateDataSlot,
                                                uint64_t);
VKAPI_ATTR void VKAPI_CALL vkGetPrivateData(VkDevice, VkObjectType, uint64_t,
                                            VkPrivateDataSlot, uint64_t*);
VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp2(VkCommandBuffer,
                                                VkPipelineStageFlags2,
                                                VkQueryPool, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp2KHR(VkCommandBuffer,
                                                   VkPipelineStageFlags2,
                                                   VkQueryPool, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdSetRasterizerDiscardEnable(VkCommandBuffer,
                                                           VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthClampEnableEXT(VkCommandBuffer,
                                                       VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthClampRangeEXT(
    VkCommandBuffer, VkDepthClampModeEXT, const VkDepthClampRangeEXT*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetPolygonModeEXT(VkCommandBuffer,
                                                  VkPolygonMode);
VKAPI_ATTR void VKAPI_CALL vkCmdSetLogicOpEXT(VkCommandBuffer, VkLogicOp);
VKAPI_ATTR void VKAPI_CALL vkCmdSetLogicOpEnableEXT(VkCommandBuffer,
                                                    VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetProvokingVertexModeEXT(
    VkCommandBuffer, VkProvokingVertexModeEXT);
VKAPI_ATTR void VKAPI_CALL vkCmdSetSampleMaskEXT(VkCommandBuffer,
                                                 VkSampleCountFlagBits,
                                                 const VkSampleMask*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetAlphaToCoverageEnableEXT(VkCommandBuffer,
                                                            VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetAlphaToOneEnableEXT(VkCommandBuffer,
                                                       VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetColorBlendEnableEXT(VkCommandBuffer,
                                                       uint32_t, uint32_t,
                                                       const VkBool32*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetColorBlendEquationEXT(
    VkCommandBuffer, uint32_t, uint32_t,
    const VkColorBlendEquationEXT*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetColorWriteMaskEXT(
    VkCommandBuffer, uint32_t, uint32_t, const VkColorComponentFlags*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetColorWriteEnableEXT(
    VkCommandBuffer, uint32_t, const VkBool32*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetRasterizationSamplesEXT(
    VkCommandBuffer, VkSampleCountFlagBits);
VKAPI_ATTR void VKAPI_CALL vkCmdSetTessellationDomainOriginEXT(
    VkCommandBuffer, VkTessellationDomainOrigin);
VKAPI_ATTR void VKAPI_CALL vkCmdSetRasterizationStreamEXT(VkCommandBuffer,
                                                           uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdSetConservativeRasterizationModeEXT(
    VkCommandBuffer, VkConservativeRasterizationModeEXT);
VKAPI_ATTR void VKAPI_CALL vkCmdSetExtraPrimitiveOverestimationSizeEXT(
    VkCommandBuffer, float);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthClipEnableEXT(VkCommandBuffer,
                                                      VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetSampleLocationsEnableEXT(VkCommandBuffer,
                                                            VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetColorBlendAdvancedEXT(
    VkCommandBuffer, uint32_t, uint32_t, const VkColorBlendAdvancedEXT*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetLineRasterizationModeEXT(
    VkCommandBuffer, VkLineRasterizationModeEXT);
VKAPI_ATTR void VKAPI_CALL vkCmdSetLineStippleEnableEXT(VkCommandBuffer,
                                                        VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetLineStippleKHR(VkCommandBuffer, uint32_t,
                                                  uint16_t);
VKAPI_ATTR void VKAPI_CALL vkCmdSetLineStippleEXT(VkCommandBuffer, uint32_t,
                                                  uint16_t);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthClipNegativeOneToOneEXT(
    VkCommandBuffer, VkBool32);
VKAPI_ATTR void VKAPI_CALL vkCmdSetVertexInputEXT(
    VkCommandBuffer, uint32_t,
    const VkVertexInputBindingDescription2EXT*, uint32_t,
    const VkVertexInputAttributeDescription2EXT*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceBufferMemoryRequirements(
    VkDevice, const VkDeviceBufferMemoryRequirements*,
    VkMemoryRequirements2*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceImageMemoryRequirements(
    VkDevice, const VkDeviceImageMemoryRequirements*, VkMemoryRequirements2*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceImageSparseMemoryRequirements(
    VkDevice, const VkDeviceImageMemoryRequirements*, uint32_t*,
    VkSparseImageMemoryRequirements2*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceBufferMemoryRequirementsKHR(
    VkDevice, const VkDeviceBufferMemoryRequirements*,
    VkMemoryRequirements2*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceImageMemoryRequirementsKHR(
    VkDevice, const VkDeviceImageMemoryRequirements*, VkMemoryRequirements2*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceImageSparseMemoryRequirementsKHR(
    VkDevice, const VkDeviceImageMemoryRequirements*, uint32_t*,
    VkSparseImageMemoryRequirements2*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreatePrivateDataSlotEXT(
    VkDevice, const VkPrivateDataSlotCreateInfo*,
    const VkAllocationCallbacks*, VkPrivateDataSlot*);
VKAPI_ATTR void VKAPI_CALL vkDestroyPrivateDataSlotEXT(
    VkDevice, VkPrivateDataSlot, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkSetPrivateDataEXT(
    VkDevice, VkObjectType, uint64_t, VkPrivateDataSlot, uint64_t);
VKAPI_ATTR void VKAPI_CALL vkGetPrivateDataEXT(
    VkDevice, VkObjectType, uint64_t, VkPrivateDataSlot, uint64_t*);
// Vulkan 1.1 core + promoted-extension entry points and KHR aliases.
VKAPI_ATTR VkResult VKAPI_CALL vkEnumeratePhysicalDeviceGroups(
    VkInstance, uint32_t*, VkPhysicalDeviceGroupProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkEnumeratePhysicalDeviceGroupsKHR(
    VkInstance, uint32_t*, VkPhysicalDeviceGroupProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2KHR(
    VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties2KHR(
    VkPhysicalDevice, VkPhysicalDeviceProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties2KHR(
    VkPhysicalDevice, VkFormat, VkFormatProperties2*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceImageFormatProperties2KHR(
    VkPhysicalDevice, const VkPhysicalDeviceImageFormatInfo2*,
    VkImageFormatProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties2KHR(
    VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties2KHR(
    VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceSparseImageFormatProperties2(
    VkPhysicalDevice, const VkPhysicalDeviceSparseImageFormatInfo2*,
    uint32_t*, VkSparseImageFormatProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceSparseImageFormatProperties2KHR(
    VkPhysicalDevice, const VkPhysicalDeviceSparseImageFormatInfo2*,
    uint32_t*, VkSparseImageFormatProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceGroupPeerMemoryFeaturesKHR(
    VkDevice, uint32_t, uint32_t, uint32_t, VkPeerMemoryFeatureFlags*);
VKAPI_ATTR void VKAPI_CALL vkCmdSetDeviceMaskKHR(VkCommandBuffer, uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDispatchBaseKHR(
    VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t);
VKAPI_ATTR void VKAPI_CALL vkTrimCommandPoolKHR(VkDevice, VkCommandPool,
                                                VkCommandPoolTrimFlags);
VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory2KHR(
    VkDevice, uint32_t, const VkBindBufferMemoryInfo*);
VKAPI_ATTR VkResult VKAPI_CALL vkBindImageMemory2KHR(
    VkDevice, uint32_t, const VkBindImageMemoryInfo*);
VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements2KHR(
    VkDevice, const VkImageMemoryRequirementsInfo2*,
    VkMemoryRequirements2*);
VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements2KHR(
    VkDevice, const VkBufferMemoryRequirementsInfo2*,
    VkMemoryRequirements2*);
VKAPI_ATTR void VKAPI_CALL vkGetImageSparseMemoryRequirements2KHR(
    VkDevice, const VkImageSparseMemoryRequirementsInfo2*, uint32_t*,
    VkSparseImageMemoryRequirements2*);
VKAPI_ATTR void VKAPI_CALL vkGetDescriptorSetLayoutSupportKHR(
    VkDevice, const VkDescriptorSetLayoutCreateInfo*,
    VkDescriptorSetLayoutSupport*);
}  // extern "C"

// Shared entry-module helper declarations (defined in the named modules).
struct ExpandedDescriptorWrite {
    VkWriteDescriptorSet write{};
    VkWriteDescriptorSetInlineUniformBlock inline_block{};
};

// Expand one VkWriteDescriptorSet across consecutive consistent bindings into
// single-binding write segments (with payload pointers shifted accordingly and
// per-segment inline uniform block pNext storage owned by the returned vector).
bool expand_descriptor_write(
    const VkDescriptorSetLayout_T* layout,
    const std::map<uint32_t, uint32_t>& variable_counts,
    const VkWriteDescriptorSet& w, const char* api, uint32_t write_index,
    std::vector<ExpandedDescriptorWrite>* out);
bool apply_descriptor_write(
    VkDevice_T* dev, const VkDescriptorSetLayout_T* layout,
    const std::map<uint32_t, uint32_t>& variable_counts,
    std::map<uint64_t, AuroraBufferDesc>& buffers,
    std::map<uint64_t, AuroraImageDesc>& images,
    std::map<uint64_t, AuroraTexelDesc>& texel_buffers,
    std::map<uint64_t, VkDescriptorType>* active_descriptor_types,
    std::map<uint32_t, std::vector<uint8_t>>* inline_data,
    const VkWriteDescriptorSet& w, const char* api, uint32_t write_index,
    bool push_descriptor);
void add_descriptor_set_layout_ref(VkDescriptorSetLayout_T* layout);
void release_descriptor_set_layout_ref(VkDescriptorSetLayout_T* layout);
VkResult resolve_imageless_framebuffer_views(
    VkFramebuffer_T* fb, const VkRenderPass_T* rp,
    const std::vector<VkImageView_T*>& raw_views, FramebufferViewSet* out,
    const char* what);

namespace aurora_icd {

// moved from icd.cpp: enum class ExtPayloadKind { Fence, SemaphoreBinary, SemaphoreTimeline };
enum class ExtPayloadKind { Fence, SemaphoreBinary, SemaphoreTimeline };

// moved from icd.cpp: constexpr uint64_t kEventfdMaxValue = 0xfffffffffffffffeull;
constexpr uint64_t kEventfdMaxValue = 0xfffffffffffffffeull;

// moved from icd.cpp: struct ExtFdKindInfo {
struct ExtFdKindInfo {
    ExtPayloadKind kind = ExtPayloadKind::Fence;
    // A private duplicate keeps the underlying eventfd file description alive
    // while any live Vulkan object references the payload or an application-
    // owned exported descriptor still refers to it.  kcmp(KCMP_FILE)
    // identifies duplicates of that same file description (anon_inode eventfds
    // all share one inode, so st_ino cannot be used).  The canary is released
    // when the last Vulkan reference and exported descriptor are gone; stale
    // entries left by closing an exported fd without another Vulkan call are
    // pruned lazily on the next external synchronization API call.
    int canary_fd = -1;
    int refs = 0;
};

// moved from icd.cpp: constexpr VkImageUsageFlags kKnownImageUsageMask =
constexpr VkImageUsageFlags kKnownImageUsageMask =
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;

// moved from icd.cpp: const VkFormat kSupportedImageFormats[] = {
const VkFormat kSupportedImageFormats[] = {
    VK_FORMAT_R8_UNORM,
    VK_FORMAT_R8_SNORM,
    VK_FORMAT_R8_UINT,
    VK_FORMAT_R8_SINT,
    VK_FORMAT_R8G8_UNORM,
    VK_FORMAT_R8G8_SNORM,
    VK_FORMAT_R10X6_UNORM_PACK16,
    VK_FORMAT_R10X6G10X6_UNORM_2PACK16,
    VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16,
    VK_FORMAT_R12X4_UNORM_PACK16,
    VK_FORMAT_R12X4G12X4_UNORM_2PACK16,
    VK_FORMAT_R16_UNORM,
    VK_FORMAT_R16_SNORM,
    VK_FORMAT_R16G16_UNORM,
    VK_FORMAT_R16G16_SNORM,
    VK_FORMAT_R16_UINT,
    VK_FORMAT_R16_SINT,
    VK_FORMAT_R16_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM,
    VK_FORMAT_R8G8B8A8_SNORM,
    VK_FORMAT_A8B8G8R8_SNORM_PACK32,
    VK_FORMAT_R8G8B8A8_SRGB,
    VK_FORMAT_R8G8B8A8_UINT,
    VK_FORMAT_R8G8B8A8_SINT,
    VK_FORMAT_B8G8R8A8_UNORM,
    VK_FORMAT_A2B10G10R10_UNORM_PACK32,
    VK_FORMAT_R16G16_UINT,
    VK_FORMAT_R16G16_SINT,
    VK_FORMAT_R16G16_SFLOAT,
    VK_FORMAT_R32_UINT,
    VK_FORMAT_R32_SINT,
    VK_FORMAT_R32_SFLOAT,
    VK_FORMAT_R16G16B16A16_UNORM,
    VK_FORMAT_R16G16B16A16_SNORM,
    VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_FORMAT_R16G16B16A16_UINT,
    VK_FORMAT_R16G16B16A16_SINT,
    VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_FORMAT_D16_UNORM,
    VK_FORMAT_D32_SFLOAT,
    VK_FORMAT_D24_UNORM_S8_UINT,
    VK_FORMAT_D32_SFLOAT_S8_UINT,
    VK_FORMAT_X8_D24_UNORM_PACK32,
    VK_FORMAT_S8_UINT,
    VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
    VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
    VK_FORMAT_BC2_UNORM_BLOCK,
    VK_FORMAT_BC2_SRGB_BLOCK,
    VK_FORMAT_BC3_UNORM_BLOCK,
    VK_FORMAT_BC3_SRGB_BLOCK,
    VK_FORMAT_BC4_UNORM_BLOCK,
    VK_FORMAT_BC5_UNORM_BLOCK,
    VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
    VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
    VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_6x6_UNORM_BLOCK,
    VK_FORMAT_ASTC_6x6_SRGB_BLOCK,
    VK_FORMAT_ASTC_6x6_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_8x8_UNORM_BLOCK,
    VK_FORMAT_ASTC_8x8_SRGB_BLOCK,
    VK_FORMAT_ASTC_8x8_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_5x4_UNORM_BLOCK,
    VK_FORMAT_ASTC_5x4_SRGB_BLOCK,
    VK_FORMAT_ASTC_5x4_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_5x5_UNORM_BLOCK,
    VK_FORMAT_ASTC_5x5_SRGB_BLOCK,
    VK_FORMAT_ASTC_5x5_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_6x5_UNORM_BLOCK,
    VK_FORMAT_ASTC_6x5_SRGB_BLOCK,
    VK_FORMAT_ASTC_6x5_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_8x5_UNORM_BLOCK,
    VK_FORMAT_ASTC_8x5_SRGB_BLOCK,
    VK_FORMAT_ASTC_8x5_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_8x6_UNORM_BLOCK,
    VK_FORMAT_ASTC_8x6_SRGB_BLOCK,
    VK_FORMAT_ASTC_8x6_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_10x5_UNORM_BLOCK,
    VK_FORMAT_ASTC_10x5_SRGB_BLOCK,
    VK_FORMAT_ASTC_10x5_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_10x6_UNORM_BLOCK,
    VK_FORMAT_ASTC_10x6_SRGB_BLOCK,
    VK_FORMAT_ASTC_10x6_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_10x8_UNORM_BLOCK,
    VK_FORMAT_ASTC_10x8_SRGB_BLOCK,
    VK_FORMAT_ASTC_10x8_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_10x10_UNORM_BLOCK,
    VK_FORMAT_ASTC_10x10_SRGB_BLOCK,
    VK_FORMAT_ASTC_10x10_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_12x10_UNORM_BLOCK,
    VK_FORMAT_ASTC_12x10_SRGB_BLOCK,
    VK_FORMAT_ASTC_12x10_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_12x12_UNORM_BLOCK,
    VK_FORMAT_ASTC_12x12_SRGB_BLOCK,
    VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK,
};

// moved from icd.cpp: constexpr VkDeviceSize kMaxImageResourceSize = 1ull << 31;
constexpr VkDeviceSize kMaxImageResourceSize = 1ull << 31;

// moved from icd.cpp: struct ViewGeometry {
struct ViewGeometry {
    bool ok = false;
    const char* error = "";
    uint32_t mip = 0;
    uint32_t mip_levels = 1;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    uint32_t layers = 1;
    uint64_t row_pitch = 0;
    uint64_t base = 0;
    uint64_t layer_stride = 0;
    bool block_texel = false;
    bool is_3d_array_view = false;
};

// moved from icd.cpp: struct FnEntry {
struct FnEntry {
    const char* name;
    PFN_vkVoidFunction fn;
};

// moved from icd.cpp: constexpr VkSubgroupFeatureFlags kSubgroupOperations =
constexpr VkSubgroupFeatureFlags kSubgroupOperations =
    VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
    VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
    VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
    VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT |
    VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR |
    VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR;

// moved from icd.cpp: constexpr VkShaderStageFlags kSubgroupStages = VK_SHADER_STAGE_COMPUTE_BIT;
// VK_EXT_subgroup_size_control / Vulkan 1.3 subgroup size control is a fixed
// wave32 compute slice.  The simulator/RefBackend execute one 32-lane wave
// per subgroup and allow up to kAisaMaxWorkgroupInvocations (128) threads per
// workgroup, so a workgroup can contain at most 128 / 32 = 4 subgroups.
constexpr uint32_t kSubgroupSize = 32;
constexpr uint32_t kMinSubgroupSize = kSubgroupSize;
constexpr uint32_t kMaxSubgroupSize = kSubgroupSize;
constexpr uint32_t kMaxComputeWorkgroupSubgroups =
    aurora::kAisaMaxWorkgroupInvocations / kSubgroupSize;
constexpr VkShaderStageFlags kRequiredSubgroupSizeStages =
    VK_SHADER_STAGE_COMPUTE_BIT;
constexpr VkShaderStageFlags kSubgroupStages = VK_SHADER_STAGE_COMPUTE_BIT;

// moved from icd.cpp: struct ResolvedDescriptor {
struct ResolvedDescriptor {
    uint64_t address = 0;
    uint64_t range = 0;
    uint64_t buffer_size = 0;
    uint64_t base_offset = 0;
    bool valid = false;
    bool protected_resource = false;
};

// moved from icd.cpp: struct EffectiveScissorRect {
struct EffectiveScissorRect {
    int32_t x = 0;
    int32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

// moved from icd.cpp: struct ScratchAllocation {
struct ScratchAllocation {
    aurora::Memory* memory = nullptr;
    uint64_t base = 0;

    ~ScratchAllocation() {
        if (base && memory) {
            std::string err;
            memory->release(base, &err);
        }
    }
    bool alloc(aurora::Memory* m, size_t bytes, std::string* error,
               size_t alignment = 16) {
        memory = m;
        base = m->allocate(bytes, alignment, error, false, true);
        return base != 0;
    }
};

// moved from icd.cpp: struct AttachmentGeometry {
struct AttachmentGeometry {
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t row_pitch = 0;
    uint64_t offset = 0;
};

// moved from icd.cpp: constexpr uint32_t kRtlMaxDimension = 128;
constexpr uint32_t kRtlMaxDimension = 128;

// moved from icd.cpp: constexpr uint32_t kRtlFragStride = 64;
constexpr uint32_t kRtlFragStride = 64;

// moved from icd.cpp: constexpr uint32_t kRtlRasterBlock = 32;
constexpr uint32_t kRtlRasterBlock = 32;

// moved from icd.cpp: constexpr float kSamplePosX4[4] = {0.375f, 0.875f, 0.125f, 0.625f};
constexpr float kSamplePosX4[4] = {0.375f, 0.875f, 0.125f, 0.625f};

// moved from icd.cpp: constexpr float kSamplePosY4[4] = {0.125f, 0.375f, 0.625f, 0.875f};
constexpr float kSamplePosY4[4] = {0.125f, 0.375f, 0.625f, 0.875f};

// moved from icd.cpp: constexpr float kSamplePosX8[8] = {0.5625f, 0.4375f, 0.8125f, 0.3125f,
constexpr float kSamplePosX8[8] = {0.5625f, 0.4375f, 0.8125f, 0.3125f,
                                   0.1875f, 0.0625f, 0.6875f, 0.9375f};

// moved from icd.cpp: constexpr float kSamplePosY8[8] = {0.3125f, 0.6875f, 0.5625f, 0.1875f,
constexpr float kSamplePosY8[8] = {0.3125f, 0.6875f, 0.5625f, 0.1875f,
                                   0.8125f, 0.4375f, 0.9375f, 0.0625f};

// moved from icd.cpp: struct ProvokingSlotPair {
struct ProvokingSlotPair {
    uint8_t first = 0;
    uint8_t last = 0;
};

// moved from icd.cpp: struct DrawInputs {
struct DrawInputs {
    uint32_t fetch_first = 0;   // effective index of staging record 0
    uint32_t staged_count = 0;  // vertex records the host stages
    uint32_t base_vertex = 0;   // RTL vertexBaseIndex (indexed draws)
    uint32_t prim_count = 0;
    // Three topology positions per output primitive. A position indexes the
    // draw's index list (0 = firstIndex) for indexed draws, or the vertex
    // stream for non-indexed draws. Primitive restart makes this mapping
    // non-arithmetic, so both the RTL host glue and RefBackend consume it.
    std::vector<uint32_t> prim_slots;
    // Full fetched index window per primitive (stride topology_fetch_count).
    // For adjacency topologies this includes the non-rasterized vertices so
    // validation and staged vertex range cover everything the RTL fetches.
    uint32_t fetch_stride = 3;
    std::vector<uint32_t> fetch_slots;
    // Per-primitive FIRST/LAST provoking-vertex slot in prim_slots (0..2),
    // computed with segment-local winding/fan parity under primitive restart.
    std::vector<uint8_t> provoking_first;
    std::vector<uint8_t> provoking_last;
    std::vector<uint32_t> indices;
};

// moved from icd.cpp: constexpr uint32_t kMaxIndexedStagedVertices = 1u << 16;
constexpr uint32_t kMaxIndexedStagedVertices = 1u << 16;

// moved from icd.cpp: struct RenderTarget {
struct RenderTarget {
    std::vector<VkImage_T*> colors;  // 0..4 active colour attachments
    std::vector<VkImageView_T*> color_views;  // matching attachment views
    std::vector<VkFormat> color_formats;      // view formats (mutable views)
    // Colour attachment slot (pColorAttachments index / shader output
    // location / pipeline blend-state index) for each active colour target.
    std::vector<uint32_t> color_locations;
    VkImage_T* color = nullptr;      // alias of colors[0]
    VkImage_T* depth = nullptr;
    VkImageView_T* depth_view = nullptr;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t samples = 1;
    bool has_depth = false;
    bool has_stencil = false;
};

// moved from icd.cpp: struct YcbcrCopySide {
struct YcbcrCopySide {
    bool ok = false;
    bool planar = false;
    uint32_t plane = 0;      // 0/1 for planar; bpp-derived class for single
    uint32_t bpp = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t base = 0;       // plane byte offset within image storage
    uint64_t pitch = 0;      // bytes per row
    uint32_t element_stride = 1;  // bytes between adjacent plane elements
    uint32_t base_layer = 0;      // selected first array layer
    uint32_t layer_count = 1;     // selected layer count
    uint64_t layer_stride = 0;    // bytes between adjacent image layers
};

// moved from icd.cpp: struct ImageRectSpan {
struct ImageRectSpan {
    uint32_t mip = 0;
    uint32_t plane = 0;
    VkImageAspectFlags aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t layer0 = 0;
    uint32_t layer1 = 0;
    int64_t z0 = 0;
    int64_t z1 = 0;
    int64_t x0 = 0;
    int64_t y0 = 0;
    int64_t x1 = 0;
    int64_t y1 = 0;
};

extern VkPhysicalDevice_T g_physical;
extern bool g_physical_initialized;

// Internal helper declarations (definitions split across the icd_*.cpp modules).
int ext_dup_cloexec(int fd);

bool ext_same_file(int a, int b);

bool ext_owned_try_add(int fd);

void ext_owned_forget(int fd);

void ext_close_owned(int fd);

void ext_register_kind(int fd, ExtPayloadKind kind);

void ext_note_exported_kind(int fd, ExtPayloadKind kind);

bool ext_check_kind(int fd, ExtPayloadKind expected, bool* known);

int ext_make_eventfd(uint64_t initial);

bool ext_fd_valid(int fd);

bool ext_fd_readable(int fd);

bool ext_fd_write_u64(int fd, uint64_t value);

bool ext_fd_signal(int fd, uint64_t value, const char* what);

bool ext_fd_drain(int fd, const char* what);

bool ext_fd_read_timeline_locked(int fd, uint64_t* out, const char* what);

bool ext_fd_read_timeline(int fd, uint64_t* out, const char* what);

bool ext_fd_timeline_signal(int fd, uint64_t next, uint64_t* current_out,
                            bool* advanced, const char* what);

bool fence_signaled_locked(VkFence_T* f);

bool fence_ensure_fd_locked(VkFence_T* f, std::string* error);

bool fence_signal_locked(VkFence_T* f, const char* what, std::string* error);

bool fence_unsignal_locked(VkFence_T* f, const char* what, std::string* error);

void fence_close_current_locked(VkFence_T* f);

void fence_clear_saved_locked(VkFence_T* f);

void fence_restore_saved_locked(VkFence_T* f);

bool sem_current_timeline_locked(VkSemaphore_T* s, uint64_t* out,
                                 const char* what);

bool sem_ensure_fd_locked(VkSemaphore_T* s, const char* what,
                          std::string* error);

bool sem_signal_binary_locked(VkSemaphore_T* s, const char* what,
                              std::string* error);

bool sem_timeline_signal_locked(VkSemaphore_T* s, uint64_t value,
                                const char* what, std::string* error);

void sem_close_current_locked(VkSemaphore_T* s);

void sem_clear_saved_locked(VkSemaphore_T* s);

void sem_restore_saved_locked(VkSemaphore_T* s);

VkPhysicalDevice_T* physical_device();

bool valid_instance(VkInstance instance);

bool valid_device(VkDevice device);

bool valid_device_mask(uint32_t mask);

bool valid_device_index(uint32_t index);

bool device_has_device_group(const VkDevice_T* d);

bool device_has_maintenance1(const VkDevice_T* d);

bool device_has_promoted_1_1(const VkDevice_T* d, const char* ext_name);

bool device_has_maintenance2(const VkDevice_T* d);

bool device_has_maintenance3(const VkDevice_T* d);

bool device_has_bind_memory2(const VkDevice_T* d);

bool device_has_get_memory_requirements2(const VkDevice_T* d);

bool device_has_dedicated_allocation(const VkDevice_T* d);

bool validate_viewport_values(const VkDevice_T* dev, const VkViewport& vp,
                              const char* what, uint32_t index);

// Validate a VkClearDepthStencilValue depth against
// VUID-VkClearDepthStencilValue-depth-00022 (0..1 unless
// VK_EXT_depth_range_unrestricted is enabled) and the bounded depth storage
// contract: fixed-point attachments clamp to [0,1] per UNORM conversion while
// out-of-[0,1] clear values on floating-point depth formats are rejected
// loudly because the bounded 24-bit depth path cannot store them.
bool validate_clear_depth_value(const VkDevice_T* dev, VkFormat format,
                                float depth, const char* what);

// True when any effective viewport's minDepth/maxDepth lies outside [0,1].
bool viewports_need_depth_range_unrestricted(
    const std::vector<VkViewport>& viewports);

// Reject out-of-[0,1] viewport depth ranges on floating-point depth formats.
// Fixed-point depth attachments are supported (out-of-[0,1] fragment depth is
// poison per the extension and the bounded 24-bit path saturates it to
// [0,1]); floating-point attachments would require preserving out-of-range
// D32 values, which the bounded 24-bit depth path cannot represent.
bool viewport_depth_format_supported(const VkDevice_T* dev,
                                     const std::vector<VkViewport>& viewports,
                                     VkFormat depth_format, bool has_depth,
                                     const char* what);

// VK_EXT_depth_clamp_control range validation shared by pipeline creation and
// vkCmdSetDepthClampRangeEXT: finite min <= max and, without
// VK_EXT_depth_range_unrestricted, both endpoints in [0,1].
bool validate_depth_clamp_range(const VkDevice_T* dev,
                                const VkDepthClampRangeEXT& range,
                                const char* what);

// True when the effective pipeline state selects the extension's
// USER_DEFINED_RANGE_EXT clamp mode with the feature enabled.
bool depth_clamp_range_user_defined(const VkDevice_T* dev,
                                    const GraphicsPipelineState& gs);

// Validate the bounded depth clamp/zero-one slice at draw time.  When neither
// relevant feature is active this always accepts (preserving the legacy path).
// It rejects loudly combinations whose spec-mandated behavior cannot be
// represented by the bounded depth pipeline (floating-point depth +
// VK_EXT_depth_range_unrestricted "unchanged" zf, depth-bias-before-clamp on
// fixed-point out-of-range depth, explicit depth-clipping disable without
// depthClamp with a depth attachment, multi-viewport FragDepth viewport
// clamping, and user-defined clamp ranges outside the bounded [0,1] domain or
// not contained in the active viewport depth ranges).
bool depth_clamp_draw_supported(
    const VkDevice_T* dev, const GraphicsPipelineState& gs,
    const std::vector<VkViewport>& viewports, VkFormat depth_format,
    bool has_depth_attachment, bool has_frag_depth, bool early_fragment_tests,
    bool shader_multiviewport, const char* what);

// Apply the fragment-depth clamp/drop rule used by both backends.  Returns
// false when a shader FragDepth outside [0,1] must be discarded (legacy
// behavior when depth clamping is not active and no clamp override applies).
// Feature-on clamps the active depth clamp range and then [0,1].
bool clamp_frag_depth_value(const VkDevice_T* dev,
                            const GraphicsPipelineState& gs,
                            const VkViewport& vp, float* depth);

VkResult unsupported(const char* what);

bool is_srgb_image_format(VkFormat format);

bool is_bgra8_image_format(VkFormat format);

uint64_t ycbcr_plane_size(const VkImage_T* image, uint32_t plane);

bool is_color_image_format(VkFormat format);

bool is_rgba32f_image_format(VkFormat format);

bool is_table_color_format(VkFormat format);

bool is_color_attachment_format(VkFormat format);

// Colour attachment component count (1..4) and the fragment shader scalar
// type Vulkan requires for that numeric format class.  Returns false when
// the format is not a supported colour/table format.
uint32_t fragment_format_components(VkFormat format);

bool fragment_format_scalar(VkFormat format, aurora::StageScalar* out);

bool is_narrow_color_attachment_format(VkFormat format);

bool is_numeric_color_format(VkFormat format);

uint32_t format_bytes_per_pixel(VkFormat format);  // defined below;

bool depth_copy_aspect_layout(VkFormat fmt, VkImageAspectFlags aspect,
                              uint32_t* copy_bpp);  // defined below;

// True when the format/usage combination is bounded to a single mip level
// (non-legacy sampled integer/numeric/RGBA32F and sampled/attachment depth
// formats).
bool format_single_mip_for_usage(VkFormat format, VkImageUsageFlags usage);

bool is_bc_image_format(VkFormat format);

uint32_t bc_block_bytes(VkFormat format);

bool is_astc_image_format(VkFormat format);

bool is_astc_hdr_image_format(VkFormat format);

uint32_t astc_hdr_internal_format(VkFormat format);

bool is_compressed_image_format(VkFormat format);

void compressed_block_dims(VkFormat format, uint32_t* bw, uint32_t* bh);

uint32_t compressed_block_bytes(VkFormat format);
void format_texel_block_extent(VkFormat format, uint32_t* bw, uint32_t* bh,
                               uint32_t* bz);
uint32_t format_texel_block_bytes(VkFormat format);

uint64_t format_row_bytes(VkFormat format, uint32_t width);

uint32_t format_row_count(VkFormat format, uint32_t height);

bool is_sampled_color_format(VkFormat format);

bool is_integer_sampled_format(VkFormat format);

bool is_multimip_integer_sampled_format(VkFormat format);

bool is_storage_r32_integer_format(VkFormat format);

bool is_storage_rgba16f_format(VkFormat format);

bool is_storage_rgba8_integer_format(VkFormat format);

bool is_storage_r8r16_format(VkFormat format);

bool is_storage_only_format(VkFormat format);

bool is_storage_image_format(VkFormat format);

bool is_uniform_texel_buffer_format(VkFormat format);

bool is_storage_texel_buffer_format(VkFormat format);

bool is_storage_image_layout(VkImageLayout layout);

bool is_shadow_sample_format(VkFormat format);

bool is_minmax_filter_format(VkFormat format);

bool is_volume_image_format(VkFormat format);

bool is_1d_image_format(VkFormat format);

bool is_supported_image_usage(VkFormat format, VkImageUsageFlags usage);
// VK_EXT_separate_stencil_usage / Vulkan 1.2 stencilUsage validation for a
// combined depth+stencil format.  A zero mask is legal (no stencil use).
bool is_supported_separate_stencil_usage(VkFormat format,
                                         VkImageUsageFlags usage);
// Effective usage of an image aspect selection: stencil-only selections use
// the separate stencilUsage, non-stencil selections use VkImageCreateInfo::
// usage, and combined depth+stencil selections use their intersection.
VkImageUsageFlags image_aspect_usage(const VkImage_T* image,
                                     VkImageAspectFlags aspect);

bool is_supported_1d_image_usage(VkFormat format, VkImageUsageFlags usage);

bool format_has_depth_aspect(VkFormat format);

bool format_has_stencil_aspect(VkFormat format);

bool is_depth_image_format(VkFormat format);

bool format_uses_depth_aspect(VkFormat format, VkImageUsageFlags usage);

bool image_uses_depth_aspect(const VkImage_T* image);

VkImageAspectFlags image_allowed_aspect_mask(const VkImage_T* image);

bool is_stencil_image_format(VkFormat format);

bool is_x8d24_format(VkFormat format);

bool is_s8_uint_format(VkFormat format);

uint32_t format_bytes_per_pixel(VkFormat format);

bool rtl_graphics_early_z();

bool rtl_graphics_hiz();

bool rtl_color_format(VkFormat format, uint32_t* out);

bool host_color_format(VkFormat format, uint32_t* out);

bool rtl_depth_format(VkFormat format, uint32_t* out);

bool host_depth_format(VkFormat format, uint32_t* out);

bool is_supported_image_format(VkFormat format);

bool is_supported_color_layout(VkImageLayout layout);

bool is_combined_depth_layout(VkImageLayout layout);

bool is_depth_only_layout(VkImageLayout layout);

bool is_stencil_only_layout(VkImageLayout layout);

bool is_supported_depth_layout(VkImageLayout layout, bool separate = false);

bool is_supported_depth_transfer_layout(VkImageLayout layout,
                                        bool separate = false);

bool depth_layout_valid_for_aspects(VkImageLayout layout,
                                    VkImageAspectFlags aspects,
                                    bool separate);

bool is_depth_aspect_layout(VkImageLayout layout, bool separate);

bool is_stencil_aspect_layout(VkImageLayout layout, bool separate);

bool is_supported_image_layout(VkImageLayout layout);

bool is_supported_subpass_stage_mask(VkPipelineStageFlags mask);

bool is_supported_subpass_access_mask(VkAccessFlags mask);

VkPipelineStageFlags framebuffer_space_stages();

bool validate_subpass_dependency(const VkSubpassDependency& d,
                                 uint32_t subpass_count, uint32_t index,
                                 const char* api, bool allow_view_local,
                                 std::string* error);

uint32_t vertex_format_components(VkFormat format);

// VK_EXT_legacy_vertex_attributes bounded vertex-format rules.
bool vertex_format_is_packed(VkFormat format);
uint32_t vertex_format_size_bytes(VkFormat format);
uint32_t vertex_format_component_bytes(VkFormat format);
// Required attribAddress alignment for the active legacyVertexAttributes
// feature state (1 = no alignment requirement).  Unsupported formats return 0.
uint32_t vertex_format_required_alignment(VkFormat format,
                                          bool legacy_vertex_attributes);
// Numeric type compatibility between a VkFormat and a vertex shader Input
// scalar (float-like, signed integer or unsigned integer).
bool vertex_format_numeric_matches_shader_input(VkFormat format,
                                                aurora::StageScalar scalar);

void compute_format_properties(VkFormat format, VkFormatProperties* out);
void compute_format_properties_for_api(VkFormat format, uint32_t api_version,
                                       VkFormatProperties* out);

bool format_is_depth_stencil_compat(VkFormat format);

int format_compat_class(VkFormat format);

bool formats_compatible(VkFormat a, VkFormat b);

bool format_supported_for_image_type(VkFormat format, VkImageType type);

bool format_usage_bit_supported(VkFormat format, VkImageUsageFlags bit);

bool extended_usage_supported(const std::vector<VkFormat>& view_formats,
                              VkImageUsageFlags usage);

std::vector<VkFormat> collect_view_formats(VkFormat image_format,
                                           VkImageType type,
                                           VkImageCreateFlags flags,
                                           const std::vector<VkFormat>& list);

bool validate_view_format_list(VkFormat image_format, VkImageType type,
                               VkImageCreateFlags flags,
                               const VkImageFormatListCreateInfo& fl,
                               std::string* diag);

uint64_t image_byte_size(uint32_t width, uint32_t height);

uint32_t image_mip_width(const VkImage_T* image, uint32_t mip);

uint32_t image_mip_height(const VkImage_T* image, uint32_t mip);

uint32_t image_mip_depth(const VkImage_T* image, uint32_t mip);

uint64_t image_mip_pitch(const VkImage_T* image, uint32_t mip);

uint64_t image_mip_slice_size(const VkImage_T* image, uint32_t mip);

uint64_t image_mip_offset(const VkImage_T* image, uint32_t mip);

uint64_t image_layer_size(const VkImage_T* image);

uint64_t image_mip_size(const VkImage_T* image, uint32_t mip);

uint32_t image_array_layers(const VkImage_T* image);

uint64_t image_subresource_offset(const VkImage_T* image, uint32_t layer,
                                  uint32_t mip);

ViewGeometry image_view_geometry(const VkImageView_T* view);

uint64_t image_view_layer_offset(const VkImageView_T* view,
                                 uint32_t view_layer);

uint32_t image_view_effective_width(const VkImageView_T* view);

uint32_t image_view_effective_height(const VkImageView_T* view);

uint32_t max_mip_levels_for(uint32_t width, uint32_t height,
                            uint32_t depth = 1);

uint8_t unorm8(float value);

uint32_t depth16_from_float(float depth);

uint32_t depth24_from_float(float depth);

float depth_from_24(uint32_t depth);

uint32_t depth32_from_float(float depth);

float depth_from_32(uint32_t depth);

// Convert pipeline/dynamic depth bounds (validated finite min <= max, and
// outside [0,1] only with VK_EXT_depth_range_unrestricted) into inclusive raw
// attachment storage bounds without incorrectly clamping a wholly-outside
// range onto the storage endpoints.  host_codes selects the RefBackend depth
// format encoding (0 D24/F32, 1 packed D24S8/X8, 2 D32S8, 3 S8, 4 D16);
// otherwise the RTL encoding is used (0 D32/D24, 1 D24S8, 2 D32S8, 3 D16,
// 4 X8_D24, 5 S8).  A range with no possible matching raw depth is encoded as
// min=1, max=0 so the ROP's inclusive comparison rejects every sample.
void depth_bounds_raw_range(uint32_t depth_format, bool host_codes,
                            float min_depth, float max_depth,
                            uint32_t* min_raw, uint32_t* max_raw);

uint16_t unorm16(float value);

uint32_t unorm10(float value);

uint32_t unorm2(float value);

const uint16_t* srgb_decode16_table();

uint8_t srgb_encode16(uint16_t linear);

uint8_t srgb_encode_linear(float value);

void pack_color_storage(VkFormat format, const float rgba[4], uint32_t* w0,
                        uint32_t* w1);

void pack_color_source(VkFormat format, const float rgba[4], uint32_t* w0,
                       uint32_t* w1);

uint32_t alpha_to_coverage_mask(uint32_t word0, uint32_t word1,
                                uint32_t format, uint32_t samples);

void apply_alpha_to_one(uint32_t format, uint32_t* word0, uint32_t* word1);

bool rect_is_full_image(const VkImage_T* img, const VkRect2D& rect);

bool device_lost(VkDevice_T* d);

bool name_is(const char* a, const char* b);

const aurora_icd::ExtensionEntry* find_device_extension(const char* name);

bool device_extension_advertised(const char* name);

bool external_handle_type_supported(
    VkExternalMemoryHandleTypeFlagBits handle_type);

bool external_handle_flags_supported(
    VkExternalMemoryHandleTypeFlags handle_types);

bool buffer_usage_supported(VkBufferUsageFlags usage);
bool buffer_usage_flags2_supported(VkBufferUsageFlags2KHR usage);

void fill_external_memory_properties(VkExternalMemoryProperties* props,
                                     VkExternalMemoryHandleTypeFlagBits type);

bool validate_external_fd_basic(int fd, std::string* error);

PFN_vkVoidFunction find_fn(const FnEntry* table, size_t n, const char* name);

PFN_vkVoidFunction lookup_global_null(const char* name,
                                      uint32_t implementation_api_version);

PFN_vkVoidFunction lookup_instance_with(VkInstance_T* inst, const char* name);

PFN_vkVoidFunction lookup_physical(VkInstance_T* inst, const char* name);

PFN_vkVoidFunction lookup_device(VkDevice_T* d, const char* name);

const LayoutBinding* find_layout_binding(const VkPipelineLayout_T* layout,
                                         uint32_t set, uint32_t binding);

VkResult assign_pipeline_layout_slots(VkPipelineLayout_T* layout);

void collect_binding_counts(const VkPipelineLayout_T* layout,
                            aurora::CompileOptions* opts);

VkShaderStageFlags effective_push_stage_mask(VkShaderStageFlags flags);

bool push_constant_stage_range_covered(const VkPipelineLayout_T* layout,
                                       VkShaderStageFlags stage_bit,
                                       uint32_t begin, uint32_t end);

bool validate_pipeline_creation_feedback(
    const VkPipelineCreationFeedbackCreateInfo* fb, uint32_t stage_count);

void apply_pipeline_creation_feedback(
    const VkPipelineCreationFeedbackCreateInfo* fb, uint32_t stage_count,
    uint64_t pipeline_duration_ns, const uint64_t* stage_duration_ns);

bool validate_used_binding_kinds(const VkPipelineLayout_T* layout,
                                 const std::vector<aurora::BindingSlot>& used,
                                 std::string* error);

// Bitmask of descriptor-table slot indices (0..31) whose TEX descriptor
// table entry is reserved by a sampled-image/combined/input-attachment
// binding in the pipeline layout.
uint32_t pipeline_layout_reserved_tex_slots(const VkPipelineLayout_T* layout);

// Validate compiled OpSampledImage separate image/sampler pair metadata
// against pipeline bindings: unique free TEX table slots, SAMPLED_IMAGE image
// binding and SAMPLER sampler binding, single-element static bindings.
bool validate_sampled_image_pairs(
    const VkPipelineLayout_T* layout,
    const std::vector<aurora::BindingSlot>& bindings,
    const std::vector<aurora::SampledImagePair>& pairs,
    const uint32_t reserved_tex_slots, std::string* error);

bool resolve_descriptor(const Cmd& cmd, uint32_t set, uint32_t binding,
                        uint32_t element, ResolvedDescriptor* out,
                        bool* has_dynamic_offset = nullptr,
                        uint32_t* dynamic_offset = nullptr);

bool resolve_image_descriptor(const Cmd& cmd, uint32_t set, uint32_t binding,
                              uint32_t element, AuroraImageDesc* out);

bool resolve_texel_descriptor(const Cmd& cmd, uint32_t set, uint32_t binding,
                              uint32_t element, AuroraTexelDesc* out);

bool ensure_robust_scratch(VkDevice_T* device, std::string* error);

uint64_t ensure_zero_texel(VkDevice_T* device, std::string* error);

bool fill_null_sampled_descriptor(VkDevice_T* device,
                                  const aurora::BindingSlot& b,
                                  uint32_t tex,
                                  std::vector<uint8_t>* constants,
                                  std::string* error);

bool format_view_rb_alias_swap(VkFormat view_format, VkFormat image_format);

VkResult fill_pipeline_descriptors(VkDevice_T* device, const Cmd& cmd,
                                   const VkPipeline_T* p,
                                   std::vector<uint8_t>* constants,
                                   std::string* error);

VkResult execute_dispatch(VkDevice_T* device, const Cmd& cmd,
                          QueryExecuteState* qstate, std::string* error);

VkResult read_indirect_block(VkDevice_T* device, VkBuffer_T* buffer,
                             uint64_t offset, void* dst, size_t bytes,
                             const char* what, std::string* error);

VkResult expand_indirect_draws(VkDevice_T* device, const Cmd& cmd,
                               std::vector<Cmd>* draws, std::string* error);

VkResult resolve_indirect_dispatch(VkDevice_T* device, const Cmd& cmd,
                                   Cmd* out, bool* has_work,
                                   std::string* error);

VkViewport effective_viewport(const Cmd& cmd);

VkRect2D clip_scissor_to_render_area(const Cmd& cmd, VkRect2D sc);

VkRect2D effective_scissor(const Cmd& cmd);

std::vector<VkViewport> effective_viewports(const Cmd& cmd);

std::vector<VkRect2D> effective_scissors(const Cmd& cmd);

uint32_t vertex_varying_base(const aurora::GraphicsInfo& vi);

const aurora::StageVarying* find_stage_varying(
    const std::vector<aurora::StageVarying>& varyings, uint32_t location);

uint8_t stage_varying_format_code(const aurora::StageVarying* v);

bool graphics_uses_16bit_stage_io(const aurora::GraphicsInfo& g);

bool graphics_uses_float16_stage_io(const aurora::GraphicsInfo& g);

bool graphics_uses_int16_stage_io(const aurora::GraphicsInfo& g);

aurora_icd::Storage16EnabledFeatures storage16_enabled_features(
    const VkDevice_T* d);

const char* stage_scalar_name(aurora::StageScalar s);

bool validate_16bit_varyings(const aurora::GraphicsInfo& vi,
                             const aurora::GraphicsInfo& fi,
                             std::string* error);

EffectiveScissorRect clip_scissor_to_target(const Cmd& cmd, uint32_t width,
                                            uint32_t height,
                                            const VkRect2D& sc);

uint8_t* image_pixels(VkDevice_T* device, VkImage_T* image,
                      std::string* error);

uint32_t image_sample_count(const VkImage_T* image);

bool clamp_render_rect_dims(uint32_t width, uint32_t height,
                            const VkRect2D& rect, uint32_t* x0,
                            uint32_t* y0, uint32_t* x1, uint32_t* y1);

bool clamp_render_rect(const VkImage_T* image, const VkRect2D& rect,
                       uint32_t* x0, uint32_t* y0, uint32_t* x1,
                       uint32_t* y1);

AttachmentGeometry attachment_geometry(const VkImage_T* image,
                                       const VkImageView_T* view,
                                       uint32_t layer, uint32_t mip = 0);

bool is_clearable_color_format(VkFormat format);

bool pack_raw_clear_color(VkFormat fmt, const VkClearColorValue& color,
                          uint32_t* w0, uint32_t* w1);

VkResult execute_clear_color_rect(VkDevice_T* device, VkImage_T* image,
                                  const VkClearColorValue& color,
                                  const VkRect2D& rect, std::string* error,
                                  uint32_t layer = 0,
                                  VkFormat format = VK_FORMAT_UNDEFINED,
                                  const VkImageView_T* view = nullptr,
                                  uint32_t mip = 0);

VkResult execute_clear_color(VkDevice_T* device, VkImage_T* image,
                             const VkClearColorValue& color,
                             std::string* error);

VkResult execute_clear_depth_rect(VkDevice_T* device, VkImage_T* image,
                                  float depth, uint8_t stencil,
                                  bool clear_depth, bool clear_stencil,
                                  const VkRect2D& rect, std::string* error,
                                  uint32_t layer = 0,
                                  VkFormat format = VK_FORMAT_UNDEFINED,
                                  const VkImageView_T* view = nullptr,
                                  uint32_t mip = 0);

VkResult execute_clear_depth(VkDevice_T* device, VkImage_T* image,
                             float depth, uint8_t stencil, bool clear_depth,
                             bool clear_stencil, std::string* error);

VkResult execute_resolve_color_regions(
    VkDevice_T* device, VkImage_T* src, VkImage_T* dst,
    const std::vector<ImageResolveRegion>& regions, std::string* error,
    VkFormat view_format = VK_FORMAT_UNDEFINED,
    VkFormat dst_view_format = VK_FORMAT_UNDEFINED);

VkResult execute_resolve_color(VkDevice_T* device, VkImage_T* src,
                               VkImage_T* dst, std::string* error);

VkResult execute_resolve_color_rect(VkDevice_T* device, VkImage_T* src,
                                    VkImage_T* dst, const VkRect2D& rect,
                                    std::string* error,
                                    VkFormat view_format = VK_FORMAT_UNDEFINED,
                                    VkFormat dst_view_format =
                                        VK_FORMAT_UNDEFINED,
                                    uint32_t src_layer = 0,
                                    uint32_t dst_layer = 0);

bool resolve_mode_code(VkResolveModeFlagBits mode, bool stencil,
                       uint32_t* out);

void resolve_raw_depth_stencil(const VkImage_T* src, const uint8_t* sp,
                               uint32_t samples, uint32_t x, uint32_t y,
                               uint32_t depth_mode, uint32_t stencil_mode,
                               uint32_t* q_out, uint8_t* st_out);

void write_resolved_depth_stencil(const VkImage_T* dst, uint8_t* dp,
                                  uint32_t x, uint32_t y, uint32_t q,
                                  uint8_t st, bool apply_depth,
                                  bool apply_stencil);

VkResult execute_resolve_depth_stencil_host(
    VkDevice_T* device, VkImage_T* src, VkImage_T* dst, uint32_t depth_mode,
    uint32_t stencil_mode, const VkRect2D& rect, std::string* error,
    uint32_t src_layer = 0, uint32_t dst_layer = 0);

VkResult execute_resolve_depth_stencil_rtl(
    VkDevice_T* device, VkImage_T* src, VkImage_T* dst, uint32_t depth_mode,
    uint32_t stencil_mode, std::string* error, uint32_t src_layer = 0,
    uint32_t dst_layer = 0);

VkResult execute_rtl_resolve_color_job(
    VkDevice_T* device, const std::vector<VkImage_T*>& colors,
    const std::vector<VkImage_T*>& resolves, uint32_t samples,
    std::string* error,
    const std::vector<VkFormat>* view_formats = nullptr,
    const std::vector<VkFormat>* dst_view_formats = nullptr,
    const std::vector<uint32_t>& src_layers = {},
    const std::vector<uint32_t>& dst_layers = {});

VkResult execute_rtl_resolve_color_regions(
    VkDevice_T* device, VkImage_T* src, VkImage_T* dst,
    const std::vector<ImageResolveRegion>& regions, std::string* error);

VkResult execute_resolve_depth_stencil(
    VkDevice_T* device, VkImage_T* src, VkImage_T* dst, uint32_t depth_mode,
    uint32_t stencil_mode, const VkRect2D& rect, std::string* error,
    uint32_t src_layer = 0, uint32_t dst_layer = 0);

bool depth_compare(VkCompareOp op, float src, float dst);

bool host_stencil_pass(uint32_t func, uint32_t ref, uint32_t read_mask,
                       uint32_t value);

uint8_t host_stencil_apply(uint32_t op, uint32_t ref, uint8_t value);

bool host_depth_pass(uint32_t func, uint32_t src, uint32_t dst);

uint32_t host_blend_ch(uint32_t mode, uint32_t s, uint32_t d, uint32_t a,
                       uint32_t da, int maxv, int fmax, int w);

uint32_t host_blend_word8(uint32_t src, uint32_t dst, uint32_t mode,
                          uint32_t mask, bool srgb);

uint32_t host_blend_word10(uint32_t src, uint32_t dst, uint32_t mode,
                           uint32_t mask);

void host_blend_words16(uint32_t s0, uint32_t s1, uint32_t d0, uint32_t d1,
                        uint32_t mode, uint32_t mask, uint32_t* o0,
                        uint32_t* o1);

uint32_t host_logic_op_bits(VkLogicOp op, uint32_t s, uint32_t d);

uint32_t host_logic_apply_word(uint32_t color_format, VkLogicOp op,
                               uint32_t src, uint32_t dst,
                               VkColorComponentFlags mask);

void host_logic_apply_words16(VkLogicOp op, uint32_t s0, uint32_t s1,
                              uint32_t d0, uint32_t d1,
                              VkColorComponentFlags mask, uint32_t* o0,
                              uint32_t* o1);

double host_blend_factor_value(VkBlendFactor f, int c, const double s[4],
                               const double d[4], const double s1[4],
                               const double cn[4]);

double host_blend_equation(VkBlendOp op, double sv, double dv, double sf,
                           double df);

uint32_t host_unorm_quantize(double v, uint32_t maxv);

void host_blend_generic_word8(uint32_t src, uint32_t src1, uint32_t dst,
                              const VkPipelineColorBlendAttachmentState& ba,
                              const float cnst[4], uint32_t mask, bool srgb,
                              uint32_t* out);

uint32_t host_blend_generic_word10(uint32_t src, uint32_t src1, uint32_t dst,
                                   const VkPipelineColorBlendAttachmentState& ba,
                                   const float cnst[4], uint32_t mask);

void host_blend_generic_words16(
    uint32_t s0, uint32_t s1, uint32_t src1_0, uint32_t src1_1,
    uint32_t d0, uint32_t d1, const VkPipelineColorBlendAttachmentState& ba,
    const float cnst[4], uint32_t mask, uint32_t* o0, uint32_t* o1);

VkPipelineColorBlendAttachmentState host_legacy_blend_ba(uint32_t mode);

double host_blend_equation_unclamped(VkBlendOp op, double sv, double dv,
                                     double sf, double df);

void host_blend_generic_f32(const double s[4], const double d[4],
                            const double s1[4], const double cn[4],
                            const VkPipelineColorBlendAttachmentState& ba,
                            bool clamp01, bool clamp_signed, double out[4]);

void host_apply_table_color(VkFormat vfmt, uint8_t* cp, const float src_f[4],
                            const uint32_t src_bits[4],
                            const GraphicsPipelineState* gfx, uint32_t t,
                            uint32_t blend_mode, uint32_t write_mask,
                            const float* src1_f);

void host_store_narrow_color(VkFormat format, uint8_t* dst, uint32_t src,
                             uint32_t mask);

void host_apply_ext_color(uint32_t code, uint8_t* cp, uint32_t color0,
                          uint32_t color1, const float* src_f32,
                          uint32_t blend_mode, uint32_t write_mask,
                          const GraphicsPipelineState* gfx, uint32_t t,
                          uint32_t src1_word0);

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
                 uint32_t sample_index = 0, uint32_t sample_count = 1,
                 const std::vector<VkFormat>* view_formats = nullptr,
                 const std::vector<uint32_t>* color_row_pitches = nullptr,
                 uint32_t depth_row_pitch = 0);

VkResult launch_graphics_kernel(VkDevice_T* device, const Cmd& cmd,
                                const VkPipeline_T* pipeline,
                                const aurora::Kernel& src,
                                uint32_t invocations, uint64_t in_base,
                                uint32_t in_stride, uint64_t out_base,
                                uint32_t out_stride, const uint8_t* push,
                                uint32_t push_bytes, std::string* error,
                                uint32_t instance_index = 0,
                                uint64_t stats_addr = 0,
                                uint32_t stats_mask = 0,
                                uint32_t stats_kind = 0,
                                uint32_t live_invocations = 0,
                                uint32_t vertex_index_base = 0,
                                uint32_t view_index = 0,
                                uint32_t base_vertex = 0,
                                uint32_t base_instance = 0,
                                uint32_t draw_index = 0);

int32_t fixed16_16(double pixels);

double depth_bias_raw_max(uint32_t depth_format);

int32_t effective_depth_bias_units(
    float constant, float clamp, uint32_t depth_format, float slope = 0.0f,
    double slope_m = 0.0,
    VkDepthBiasRepresentationEXT representation =
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT,
    bool exact = false);

uint32_t depth_bias_raw_max_u32(uint32_t depth_format);

uint32_t apply_depth_bias_raw(uint32_t src, int32_t bias, uint32_t raw_max);

double normalized_depth_bias(int32_t units, uint32_t depth_format);

uint32_t depth24_to_32(uint32_t depth);

uint32_t depth16_from_24(uint32_t depth);

float depth_from_16(uint32_t depth);

bool sample_position(uint32_t samples, uint32_t sample_id, float* x,
                     float* y);

void averaged_centroid_offset(uint32_t samples, uint32_t coverage, double* ox,
                              double* oy);

uint32_t shaded_sample_count(float min_sample_shading, uint32_t samples);

bool rtl_depth_function(VkCompareOp op, uint32_t* out);

bool rtl_blend_mode(const VkPipelineColorBlendAttachmentState& cba,
                    uint32_t* out);

bool valid_blend_factor(VkBlendFactor f);

bool dual_source_blend_factor(VkBlendFactor f);

bool valid_blend_op(VkBlendOp op);

uint32_t rtl_pack_blend_ext(const VkPipelineColorBlendAttachmentState& ba,
                            bool logic_enable, VkLogicOp logic_op);

uint32_t rtl_blend_unorm16(float v);

VkResult execute_rtl_clear_color(VkDevice_T* device, VkImage_T* image,
                                 const VkClearColorValue& color,
                                 std::string* error, uint32_t layer = 0,
                                 VkFormat format = VK_FORMAT_UNDEFINED,
                                 const VkImageView_T* view = nullptr,
                                 uint32_t mip = 0);

VkResult execute_rtl_clear_depth(VkDevice_T* device, VkImage_T* image,
                                 float depth, uint8_t stencil,
                                 bool clear_depth, bool clear_stencil,
                                 std::string* error, uint32_t layer = 0,
                                 VkFormat format = VK_FORMAT_UNDEFINED,
                                 const VkImageView_T* view = nullptr,
                                 uint32_t mip = 0);

VkResult fetch_vertex_input_range(VkDevice_T* device, VkPipeline_T* p,
                                  const Cmd& cmd, uint32_t first_vertex,
                                  uint32_t count, uint32_t vpadded,
                                  uint32_t in_stride, uint32_t instance_index,
                                  std::vector<uint8_t>* fetched,
                                  std::string* error);

uint32_t topology_primitive_count(VkPrimitiveTopology topology,
                                  uint32_t count);

void topology_positions(VkPrimitiveTopology topology, uint32_t prim,
                        uint32_t p[3]);

uint32_t topology_fetch_count(VkPrimitiveTopology topology);

void topology_fetch_positions(VkPrimitiveTopology topology, uint32_t prim,
                              uint32_t p[6]);

bool index_element_bytes(VkIndexType type, uint32_t* out);

bool index_restart_value(VkIndexType type, uint32_t* out);

bool index_format_code(VkIndexType type, uint32_t* out);

VkResult read_draw_indices(VkDevice_T* device, const Cmd& cmd,
                           std::vector<uint32_t>* indices,
                           std::string* error);

ProvokingSlotPair topology_provoking_slots(VkPrimitiveTopology topology,
                                           uint32_t prim);

void restart_primitive_slots(VkPrimitiveTopology topology,
                             const std::vector<uint32_t>& indices,
                             uint32_t reset, std::vector<uint32_t>* slots,
                             std::vector<uint32_t>* fetch_slots,
                             std::vector<uint8_t>* provoking_first,
                             std::vector<uint8_t>* provoking_last);

VkResult prepare_draw_inputs(VkDevice_T* device, const Cmd& cmd,
                             VkPipeline_T* p, DrawInputs* out,
                             std::string* error);

void record_graphics_pipeline_stats(QueryExecuteState* q,
                                    const VkPipeline_T* p, const Cmd& cmd,
                                    const DrawInputs& din,
                                    uint64_t fragment_invocations);

bool resolve_render_target(const Cmd& cmd, RenderTarget* t,
                           std::string* error);

VkResult execute_rtl_draw(VkDevice_T* device, const Cmd& cmd,
                          QueryExecuteState* qstate, std::string* error);

VkResult execute_copy_image_region(VkDevice_T* device, VkImage_T* image,
                                   VkBuffer_T* buffer,
                                   const VkBufferImageCopy& r,
                                   bool image_to_buffer, std::string* error);

YcbcrCopySide ycbcr_copy_side(const VkImage_T* img,
                              const VkImageSubresourceLayers& sub);

VkResult execute_copy_image_region2(VkDevice_T* device, VkImage_T* src,
                                    VkImage_T* dst, const ImageCopyRegion& r,
                                    std::string* error);

VkResult execute_blit_image_region(VkDevice_T* device, VkImage_T* src,
                                   VkImage_T* dst, const ImageBlitRegion& r,
                                   VkFilter filter, std::string* error);

VkResult execute_draw_view(VkDevice_T* device, const Cmd& cmd,
                           QueryExecuteState* qstate, std::string* error);

VkResult execute_draw(VkDevice_T* device, const Cmd& cmd,
                      QueryExecuteState* qstate, std::string* error);

VkResult clear_subpass_attachments(
    VkDevice_T* device, VkRenderPass_T* rp,
    const FramebufferViewSet& views, uint32_t fb_layers,
    uint32_t subpass_index, const std::vector<VkClearValue>& clear_values,
    const VkRect2D& area, std::vector<uint32_t>& pending,
    std::string* error);

VkResult resolve_subpass_attachments(
    VkDevice_T* device, VkRenderPass_T* rp, const FramebufferViewSet& views,
    uint32_t fb_layers, uint32_t subpass_index, const VkRect2D& area,
    std::string* error);

void complete_pending_submissions(VkDevice_T* d, VkEvent_T* event);

VkResult execute_command_buffer(VkDevice_T* device, VkCommandBuffer_T* cb,
                                std::string* error,
                                VkEvent_T** deferred_wait_event = nullptr);

bool buffer_range_ok(const VkBuffer_T* b, uint64_t offset, uint64_t size);

bool queue_family_ownership_transfer(uint32_t src, uint32_t dst);

VkPipelineStageFlags2 supported_sync2_stage_mask(const VkDevice_T* device);

VkAccessFlags2 supported_sync2_access_mask(const VkDevice_T* device);

bool validate_sync2_stage_mask(const VkDevice_T* device,
                               VkPipelineStageFlags2 mask,
                               const char* api, const char* field);

bool validate_sync2_access_mask(const VkDevice_T* device,
                                VkAccessFlags2 mask, const char* api,
                                const char* field);

bool sync2_access_supported_by_stage(VkAccessFlags2 access,
                                     VkPipelineStageFlags2 stage);

bool validate_sync2_barrier_pair(const VkDevice_T* device,
                                 VkPipelineStageFlags2 src_stage,
                                 VkAccessFlags2 src_access,
                                 VkPipelineStageFlags2 dst_stage,
                                 VkAccessFlags2 dst_access,
                                 const char* api, const char* which);

bool validate_buffer_barrier_range(VkBuffer_T* buf, VkDeviceSize offset,
                                   VkDeviceSize size, const char* api,
                                   const char* which);

bool validate_image_barrier_layout_and_range(
    VkCommandBuffer_T* cb, VkImage_T* img, VkImageLayout old_layout,
    VkImageLayout new_layout, const VkImageSubresourceRange& r,
    uint32_t src_qf, uint32_t dst_qf, VkPipelineStageFlags2 src_stage,
    VkPipelineStageFlags2 dst_stage, bool inside_render_pass,
    const char* api, const char* which);

bool validate_sync2_dependency_info(
    const VkDevice_T* device, VkCommandBuffer_T* cb,
    const VkDependencyInfo* dep, const char* api, const char* where,
    VkDependencyFlags allowed_flags, bool forbid_src_host,
    bool forbid_dst_host, bool inside_render_pass,
    bool forbid_buffer_barriers_inside_pass, DependencySnapshot* snapshot,
    std::vector<Cmd::ImageLayoutTransition>* transitions);

bool validate_legacy_barriers(
    const VkDevice_T* device, VkCommandBuffer_T* cb,
    VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
    uint32_t memory_count, const VkMemoryBarrier* memory,
    uint32_t buffer_count, const VkBufferMemoryBarrier* buffers,
    uint32_t image_count, const VkImageMemoryBarrier* images,
    const char* api, bool inside_render_pass, bool forbid_src_host,
    bool forbid_buffer_barriers_inside_pass,
    std::vector<Cmd::ImageLayoutTransition>* transitions);

bool dependency_snapshot_equal(const DependencySnapshot& a,
                               const DependencySnapshot& b);

bool dependency_host_only_first_scope(const DependencySnapshot& dep);

bool validate_cmd_protection(const VkCommandBuffer_T* cb, const Cmd& c,
                             std::string* error);

bool validate_protected_record(VkCommandBuffer_T* cb, const Cmd& c,
                               const char* what);

bool ext_instance_supports_fence_capabilities(const VkPhysicalDevice_T* pd);

bool ext_instance_supports_sem_capabilities(const VkPhysicalDevice_T* pd);

bool ext_fence_core_available(const VkDevice_T* d);

bool ext_sem_core_available(const VkDevice_T* d);

bool ext_fence_fd_available(const VkDevice_T* d);

bool ext_sem_fd_available(const VkDevice_T* d);

bool valid_single_handle_bit(VkFlags handle);

void zero_fence_props(VkExternalFenceProperties* p);

void zero_semaphore_props(VkExternalSemaphoreProperties* p);

VkQueue_T* find_device_queue(VkDevice_T* d, uint32_t family,
                             VkDeviceQueueCreateFlags flags,
                             uint32_t queue_index);

bool timeline_signal(VkSemaphore_T* s, uint64_t value, const char* what);

bool wait_binary_semaphore(VkSemaphore_T* s, const char* what);

bool binary_semaphore_wait_ready(VkSemaphore_T* s);

void signal_fence_best_effort(VkFence_T* f, const char* what);

const VkTimelineSemaphoreSubmitInfo* timeline_submit_info(const void* pnext);

const VkProtectedSubmitInfo* protected_submit_info(const void* pnext,
                                                   bool* duplicate);

VkResult check_semaphore(const VkSemaphore& sem, VkDevice_T* device,
                         VkSemaphore_T** out, const char* what);

bool queue_signal(VkDevice_T* d, VkSemaphore_T* s, uint64_t value,
                  const char* what);

bool timeline_value_at_least(VkSemaphore_T* s, uint64_t value);

bool timeline_batch_ready(const PendingTimelineBatch& b);

void pump_pending_timeline(VkDevice_T* d);

bool queue_has_pending_submission(VkDevice_T* d, VkQueue_T* queue);

VkResult wait_for_pending_idle(VkDevice_T* d, VkQueue_T* queue);

void subtract_pool_usage(
    VkDescriptorPool_T* pool,
    const std::map<VkDescriptorType, uint32_t>& usage,
    const std::map<uint32_t, uint32_t>& mutable_usage,
    uint32_t inline_bindings, uint32_t inline_bytes);

void release_descriptor_set_object(VkDescriptorPool_T* pool,
                                   VkDescriptorSet_T* s);

bool validate_pipeline_create_flags(
    VkDevice_T* d, VkPipelineCreateFlags flags, const char* api,
    VkResult* error, VkPipelineCreateFlags extra_allowed = 0);

bool validate_derivative_base(VkDevice_T* d, PipelineKind kind,
                              VkPipelineCreateFlags flags,
                              VkPipeline basePipelineHandle,
                              int32_t basePipelineIndex,
                              const VkPipeline* created, uint32_t index,
                              const char* api, VkResult* error);

bool collect_specialization_constants(
    const VkSpecializationInfo* si, const char* api,
    std::map<uint32_t, aurora::SpecConstantOverride>* out);

VkResult validate_pipeline_cache(VkDevice_T* d, VkPipelineCache cache,
                                 const char* api);

bool check_recording(VkCommandBuffer cb, const char* what);

bool pipeline_layouts_compatible(const VkPipelineLayout_T* a,
                                 const VkPipelineLayout_T* b);

bool find_push_set_layout(const VkPipelineLayout_T* layout, uint32_t* set,
                          VkDescriptorSetLayout_T** set_layout);

bool pushed_binding_present(const PushedDescriptorSet& data,
                            const aurora::BindingSlot& b);

bool prepare_command_descriptor_sets(VkCommandBuffer_T* cb,
                                     VkPipelineBindPoint bind_point,
                                     const VkPipeline_T* p,
                                     std::vector<BoundDescriptorSet>* out,
                                     const char* what);

VkRenderPass_T* recording_render_pass(const VkCommandBuffer_T* cb);

VkFramebuffer_T* recording_framebuffer(const VkCommandBuffer_T* cb);

uint32_t recording_subpass(const VkCommandBuffer_T* cb);

uint32_t recording_view_mask(const VkCommandBuffer_T* cb);

int recording_query_scope(const VkCommandBuffer_T* cb);

bool reject_secondary_command(VkCommandBuffer cb, const char* what);

bool reject_non_rendering_secondary_command(VkCommandBuffer cb,
                                            const char* what);

bool reject_secondary_inside_render_pass(VkCommandBuffer cb,
                                         const char* what);

bool reject_sync_secondary_command(VkCommandBuffer cb, const char* what);

bool reject_inline_in_secondary_contents(const VkCommandBuffer_T* cb,
                                          const char* what);

bool render_passes_compatible(const RenderPassCompatData& a,
                              const RenderPassCompatData& b);
bool render_passes_compatible(const VkRenderPass_T* a,
                              const VkRenderPass_T* b);

bool check_pipeline_matches_target(VkCommandBuffer_T* cb, VkPipeline_T* p,
                                   const char* what);

bool validate_render_area(const char* what, const VkRect2D& area,
                          uint32_t width, uint32_t height);

bool resolve_device_group_render_pass_begin(
    const char* what, VkCommandBuffer_T* cb,
    const VkDeviceGroupRenderPassBeginInfo* group_begin, uint32_t width,
    uint32_t height, const VkRect2D& fallback_render_area,
    VkRect2D* effective_render_area);

bool check_dynamic_pipeline_state(const VkCommandBuffer_T* cb,
                                  const VkPipeline_T* p, const char* what);

void capture_draw_target(VkCommandBuffer_T* cb, Cmd* c);

bool supported_topology(VkPrimitiveTopology t);

bool strip_topology(VkPrimitiveTopology t);

// Point/line/triangle list and adjacency-list topologies whose indexed
// primitive restart is enabled only by VK_EXT_primitive_topology_list_restart
// (primitiveTopologyListRestart).
bool list_restart_topology(VkPrimitiveTopology t);

bool point_line_topology(VkPrimitiveTopology t);

bool apply_dynamic_state(VkCommandBuffer_T* cb, const VkPipeline_T* p,
                         GraphicsPipelineState* gs, const char* what);

// Record-time validation of vertex-fetch address alignment rules
// (VK_EXT_legacy_vertex_attributes / VUID-vkCmdDraw-format-10389/10390).
// Returns false without recording the draw when the legacy feature is absent
// and a statically used vertex attribute would be fetched at a misaligned
// address.  With the feature enabled non-64-bit formats are unrestricted.
bool validate_vertex_fetch_rules(VkCommandBuffer_T* cb, const Cmd& c,
                                 const char* what);

bool validate_indirect_buffer(VkBuffer_T* b, const char* what);

bool validate_indirect_struct_range(VkBuffer_T* b, uint64_t offset,
                                    uint32_t count, uint32_t stride,
                                    uint64_t struct_bytes, const char* what);

bool validate_indirect_count_buffer(VkBuffer_T* b, uint64_t offset,
                                    uint32_t max_draw_count, const char* what);

bool prepare_indirect_draw(VkCommandBuffer_T* cb, const char* what, Cmd* c);

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out);

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out);

bool validate_copy_pnext(const void* pnext, const char* what);

bool validate_copy_struct_type(VkStructureType actual,
                               VkStructureType expected, const char* what,
                               uint32_t index);

bool image_copy_aspect_valid(const VkImage_T* image, VkImageAspectFlags aspect);

bool depth_copy_aspect_layout(VkFormat fmt, VkImageAspectFlags aspect,
                              uint32_t* copy_bpp);

bool spans_overlap(const ImageRectSpan& a, const ImageRectSpan& b);

bool buffer_ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1);

bool image_copy_side_valid(const VkImage_T* image,
                           const VkImageSubresourceLayers& sub,
                           const VkOffset3D& offset,
                           const VkExtent3D& extent, const char* what,
                           uint32_t index, const char* side,
                           ImageRectSpan* span,
                           bool allow_2d_depth_extent = false);

bool record_buffer_copy(VkCommandBuffer_T* cb, VkBuffer_T* src, VkBuffer_T* dst,
                        const std::vector<VkBufferCopy>& regions,
                        const char* what);

bool record_buffer_image_copy(VkCommandBuffer_T* cb, VkImage_T* image,
                              VkBuffer_T* buffer, VkImageLayout layout,
                              bool image_to_buffer,
                              const std::vector<VkBufferImageCopy>& regions,
                              const char* what);

bool image_copy_formats_compatible(const VkImage_T* src,
                                   const VkImage_T* dst);

bool record_copy_image(VkCommandBuffer_T* cb, VkImage_T* src,
                       VkImageLayout src_layout, VkImage_T* dst,
                       VkImageLayout dst_layout,
                       const std::vector<ImageCopyRegion>& regions,
                       const char* what);

bool blit_format_supported(VkFormat format, VkFilter filter);

bool record_blit_image(VkCommandBuffer_T* cb, VkImage_T* src,
                       VkImageLayout src_layout, VkImage_T* dst,
                       VkImageLayout dst_layout,
                       const std::vector<ImageBlitRegion>& regions,
                       VkFilter filter, const char* what);

bool record_resolve_image(VkCommandBuffer_T* cb, VkImage_T* src,
                          VkImageLayout src_layout, VkImage_T* dst,
                          VkImageLayout dst_layout,
                          const std::vector<VkImageResolve>& regions,
                          const char* what);

bool apply_push_writes(VkCommandBuffer_T* cb, VkPipelineBindPoint bind_point,
                       VkPipelineLayout_T* layout, uint32_t set,
                       VkDescriptorSetLayout_T* set_layout,
                       const VkWriteDescriptorSet* writes, uint32_t write_count,
                       const char* api);

void record_indirect_draw(VkCommandBuffer_T* cb, VkBuffer buffer,
                          VkDeviceSize offset, uint32_t draw_count,
                          uint32_t stride, bool indexed,
                          VkBuffer count_buffer, VkDeviceSize count_offset,
                          bool count_from_buffer, const char* what);

VkEvent_T* validate_event_for_command(VkCommandBuffer commandBuffer,
                                      VkEvent event, const char* who);

bool reject_event_inside_render_pass(VkCommandBuffer cb, const char* who);

bool validate_legacy_event_stage_mask(VkDevice_T* dev,
                                      VkPipelineStageFlags stageMask,
                                      const char* api);

bool timestamp_command_common(VkCommandBuffer commandBuffer,
                              VkPipelineStageFlags2 stage,
                              VkQueryPool queryPool, uint32_t query,
                              bool sync2, const char* api);

void fill_dedicated_requirements_output(void* pNext);

bool validate_bind_device_group_pnext(const void* pNext, bool image,
                                      std::string* err);

bool object_type_to_objtype(VkObjectType type, ObjType* out);

VkDevice_T* obj_owner_device(ObjHeader* h);

ObjHeader* resolve_private_data_object(VkDevice_T* d, VkObjectType type,
                                       uint64_t handle, const char* who);

// Clean-room SHA-256 (FIPS 180-4) shared by deterministic identifier paths
// (VK_EXT_shader_module_identifier and VK_EXT_pipeline_properties).
struct Sha256 {
    uint32_t state[8]{};
    uint8_t block[64]{};
    uint64_t total_bytes = 0;
    size_t block_len = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void reset() {
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        total_bytes = 0;
        block_len = 0;
        std::memset(block, 0, sizeof block);
    }

    void transform(const uint8_t chunk[64]) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t j = i * 4;
            w[i] = (static_cast<uint32_t>(chunk[j]) << 24) |
                   (static_cast<uint32_t>(chunk[j + 1]) << 16) |
                   (static_cast<uint32_t>(chunk[j + 2]) << 8) |
                   static_cast<uint32_t>(chunk[j + 3]);
        }
        for (uint32_t i = 16; i < 64; ++i) {
            const uint32_t s0 =
                rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^
                (w[i - 15] >> 3);
            const uint32_t s1 =
                rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^
                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t s1 =
                rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 =
                rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    void update(const uint8_t* data, size_t len) {
        total_bytes += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min(len, sizeof(block) - block_len);
            std::memcpy(block + block_len, data, take);
            block_len += take;
            data += take;
            len -= take;
            if (block_len == sizeof(block)) {
                transform(block);
                block_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bit_len = total_bytes * 8u;
        const uint8_t pad_one = 0x80u;
        update(&pad_one, 1);
        const uint8_t zero = 0;
        while (block_len != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (uint32_t i = 0; i < 8; ++i)
            len_be[i] =
                static_cast<uint8_t>(bit_len >> (56u - i * 8u));
        update(len_be, 8);
        for (uint32_t i = 0; i < 8; ++i) {
            out[i * 4] = static_cast<uint8_t>(state[i] >> 24);
            out[i * 4 + 1] = static_cast<uint8_t>(state[i] >> 16);
            out[i * 4 + 2] = static_cast<uint8_t>(state[i] >> 8);
            out[i * 4 + 3] = static_cast<uint8_t>(state[i]);
        }
    }
};

}  // namespace aurora_icd

using namespace aurora_icd;
