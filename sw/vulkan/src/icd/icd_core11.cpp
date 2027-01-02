// Vulkan 1.1/1.2/1.3 core promotion entry points and KHR aliases.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

// ---------------------------------------------------------------------------
// Vulkan 1.1/1.2/1.3 core entry points (bounded implementations and loud
// rejection for genuinely unsupported feature slices).
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageSparseMemoryRequirements(
    VkDevice device, VkImage image,
    uint32_t* pSparseMemoryRequirementCount,
    VkSparseImageMemoryRequirements* pSparseMemoryRequirements) {
    (void)image;
    (void)pSparseMemoryRequirements;
    if (!valid_device(device) || !pSparseMemoryRequirementCount) return;
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (!is_obj(&img->h, ObjType::Image)) {
        ICD_ERROR("vkGetImageSparseMemoryRequirements: invalid image handle");
        *pSparseMemoryRequirementCount = 0;
        return;
    }
    // Sparse binding is not advertised; no sparse image memory requirements.
    *pSparseMemoryRequirementCount = 0;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageSparseMemoryRequirements2(
    VkDevice device, const VkImageSparseMemoryRequirementsInfo2* pInfo,
    uint32_t* pSparseMemoryRequirementCount,
    VkSparseImageMemoryRequirements2* pSparseMemoryRequirements) {
    (void)pSparseMemoryRequirements;
    if (!valid_device(device) || !pSparseMemoryRequirementCount) return;
    *pSparseMemoryRequirementCount = 0;
    if (!device_has_get_memory_requirements2(
            reinterpret_cast<VkDevice_T*>(device))) {
        ICD_ERROR("vkGetImageSparseMemoryRequirements2: requires Vulkan 1.1 "
                  "or VK_KHR_get_memory_requirements2");
        return;
    }
    if (!pInfo || pInfo->sType !=
                     VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2 ||
        pInfo->pNext) {
        ICD_ERROR("vkGetImageSparseMemoryRequirements2: bad or null pInfo");
        return;
    }
    VkImage_T* img = reinterpret_cast<VkImage_T*>(pInfo->image);
    if (!is_obj(&img->h, ObjType::Image)) {
        ICD_ERROR("vkGetImageSparseMemoryRequirements2: invalid image handle");
        return;
    }
}

namespace aurora_icd {
void fill_dedicated_requirements_output(void* pNext) {
    for (VkBaseOutStructure* s =
             reinterpret_cast<VkBaseOutStructure*>(pNext);
         s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
            auto* d =
                reinterpret_cast<VkMemoryDedicatedRequirements*>(s);
            // The OPAQUE_FD slice advertises EXPORTABLE|IMPORTABLE without
            // DEDICATED_ONLY, and supports suballocated bindings as well as
            // explicit VkMemoryDedicatedAllocateInfo allocations.
            d->prefersDedicatedAllocation = VK_FALSE;
            d->requiresDedicatedAllocation = VK_FALSE;
        }
    }
}

bool validate_bind_device_group_pnext(const void* pNext, bool image,
                                      std::string* err) {
    int count = 0;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pNext);
         s; s = s->pNext) {
        if (++count > 16) {
            if (err) *err = "malformed or cyclic device-group pNext chain";
            return false;
        }
        if (image &&
            s->sType == VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_DEVICE_GROUP_INFO) {
            const auto* dg =
                reinterpret_cast<const VkBindImageMemoryDeviceGroupInfo*>(s);
            if (dg->deviceIndexCount > 1 ||
                (dg->deviceIndexCount == 1 &&
                 (!dg->pDeviceIndices || dg->pDeviceIndices[0] != 0))) {
                if (err)
                    *err = "device index list is outside the single-device "
                           "group";
                return false;
            }
            if (dg->splitInstanceBindRegionCount != 0) {
                if (err)
                    *err = "split-instance bind regions require "
                           "VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT, "
                           "which is not available for the single-physical-"
                           "device group";
                return false;
            }
            continue;
        }
        if (image &&
            s->sType ==
                VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR) {
            if (err)
                *err = "VkBindImageMemorySwapchainInfoKHR requires swapchain/"
                       "WSI support, which is not available";
            return false;
        }
        if (!image &&
            s->sType == VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_DEVICE_GROUP_INFO) {
            const auto* dg =
                reinterpret_cast<const VkBindBufferMemoryDeviceGroupInfo*>(s);
            if (dg->deviceIndexCount > 1 ||
                (dg->deviceIndexCount == 1 &&
                 (!dg->pDeviceIndices || dg->pDeviceIndices[0] != 0))) {
                if (err)
                    *err = "device index list is outside the single-device "
                           "group";
                return false;
            }
            continue;
        }
        if (err)
            *err = "unsupported bind-memory pNext structure sType " +
                   std::to_string(static_cast<unsigned>(s->sType));
        return false;
    }
    return true;
}
}  // namespace aurora_icd

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements2(
    VkDevice device, const VkImageMemoryRequirementsInfo2* pInfo,
    VkMemoryRequirements2* pMemoryRequirements) {
    if (!valid_device(device) || !pMemoryRequirements) return;
    std::memset(&pMemoryRequirements->memoryRequirements, 0,
                sizeof pMemoryRequirements->memoryRequirements);
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!device_has_get_memory_requirements2(d)) {
        ICD_ERROR("vkGetImageMemoryRequirements2: requires Vulkan 1.1 or "
                  "VK_KHR_get_memory_requirements2");
        return;
    }
    if (!pInfo ||
        pInfo->sType != VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2) {
        ICD_ERROR("vkGetImageMemoryRequirements2: bad or null pInfo");
        return;
    }
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pInfo->pNext);
         s; s = s->pNext) {
        if (s->sType ==
            VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO) {
            // VUID 01590: plane info is only valid for disjoint images, and
            // this ICD does not advertise VK_FORMAT_FEATURE_DISJOINT_BIT.
            ICD_ERROR("vkGetImageMemoryRequirements2: "
                      "VkImagePlaneMemoryRequirementsInfo requires a "
                      "disjoint multi-planar image, which is not supported");
            return;
        }
        ICD_ERROR("vkGetImageMemoryRequirements2: unsupported pNext "
                  "structure sType %u", static_cast<unsigned>(s->sType));
        return;
    }
    vkGetImageMemoryRequirements(device, pInfo->image,
                                 &pMemoryRequirements->memoryRequirements);
    for (VkBaseOutStructure* s = reinterpret_cast<VkBaseOutStructure*>(
             pMemoryRequirements->pNext);
         s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
            auto* d = reinterpret_cast<VkMemoryDedicatedRequirements*>(s);
            d->prefersDedicatedAllocation = VK_FALSE;
            d->requiresDedicatedAllocation = VK_FALSE;
        } else {
            ICD_ERROR("vkGetImageMemoryRequirements2: unsupported output "
                      "pNext structure sType %u",
                      static_cast<unsigned>(s->sType));
        }
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements2(
    VkDevice device, const VkBufferMemoryRequirementsInfo2* pInfo,
    VkMemoryRequirements2* pMemoryRequirements) {
    if (!valid_device(device) || !pMemoryRequirements) return;
    std::memset(&pMemoryRequirements->memoryRequirements, 0,
                sizeof pMemoryRequirements->memoryRequirements);
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!device_has_get_memory_requirements2(d)) {
        ICD_ERROR("vkGetBufferMemoryRequirements2: requires Vulkan 1.1 or "
                  "VK_KHR_get_memory_requirements2");
        return;
    }
    if (!pInfo || pInfo->sType !=
                      VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2 ||
        pInfo->pNext) {
        ICD_ERROR("vkGetBufferMemoryRequirements2: bad or null pInfo");
        return;
    }
    vkGetBufferMemoryRequirements(device, pInfo->buffer,
                                  &pMemoryRequirements->memoryRequirements);
    fill_dedicated_requirements_output(pMemoryRequirements->pNext);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory2(
    VkDevice device, uint32_t bindInfoCount,
    const VkBindBufferMemoryInfo* pBindInfos) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!device_has_bind_memory2(d)) {
        ICD_ERROR("vkBindBufferMemory2: requires Vulkan 1.1 or "
                  "VK_KHR_bind_memory2");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (bindInfoCount == 0 || !pBindInfos) {
        ICD_ERROR("vkBindBufferMemory2: bindInfoCount must be non-zero and "
                  "pBindInfos non-null");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::set<VkBuffer_T*> seen;
    std::vector<const VkBindMemoryStatusKHR*> statuses(bindInfoCount, nullptr);
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkBindBufferMemoryInfo& bi = pBindInfos[i];
        if (bi.sType != VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO) {
            ICD_ERROR("vkBindBufferMemory2: bind info %u has bad sType", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        bool group_seen = false;
        bool status_seen = false;
        int chain_count = 0;
        for (const VkBaseInStructure* b =
                 reinterpret_cast<const VkBaseInStructure*>(bi.pNext);
             b; b = b->pNext) {
            if (++chain_count > 16) {
                ICD_ERROR("vkBindBufferMemory2: malformed or cyclic pNext "
                          "chain in bind info %u", i);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b->sType == VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR) {
                if (!maintenance6_feature_enabled(d)) {
                    ICD_ERROR("vkBindBufferMemory2: VkBindMemoryStatusKHR "
                              "requires the VK_KHR_maintenance6 extension and "
                              "maintenance6 feature to be enabled");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (status_seen) {
                    ICD_ERROR("vkBindBufferMemory2: duplicate "
                              "VkBindMemoryStatusKHR in bind info %u", i);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                status_seen = true;
                const auto* st =
                    reinterpret_cast<const VkBindMemoryStatusKHR*>(b);
                if (!st->pResult) {
                    ICD_ERROR("vkBindBufferMemory2: VkBindMemoryStatusKHR "
                              "pResult must be a valid pointer in bind info "
                              "%u", i);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                statuses[i] = st;
                continue;
            }
            if (b->sType !=
                VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_DEVICE_GROUP_INFO) {
                ICD_ERROR("vkBindBufferMemory2: bind info %u has unsupported "
                          "pNext sType %u", i,
                          static_cast<unsigned>(b->sType));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (group_seen) {
                ICD_ERROR("vkBindBufferMemory2: duplicate "
                          "VkBindBufferMemoryDeviceGroupInfo in bind info %u",
                          i);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            group_seen = true;
            const auto* gi = reinterpret_cast<
                const VkBindBufferMemoryDeviceGroupInfo*>(b);
            if (!device_has_device_group(d)) {
                ICD_ERROR("vkBindBufferMemory2: device group bind info "
                          "requires Vulkan 1.1 or VK_KHR_device_group");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (gi->deviceIndexCount > 1) {
                ICD_ERROR("vkBindBufferMemory2: multi-device bind "
                          "deviceIndexCount %u is not supported by the "
                          "single-device group", gi->deviceIndexCount);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (gi->deviceIndexCount == 1) {
                if (!gi->pDeviceIndices ||
                    !valid_device_index(gi->pDeviceIndices[0])) {
                    ICD_ERROR("vkBindBufferMemory2: bind info %u device "
                              "index array is null or outside the "
                              "single-device group", i);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
        }
        VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(bi.buffer);
        VkDeviceMemory_T* m =
            reinterpret_cast<VkDeviceMemory_T*>(bi.memory);
        if (!is_obj(&b->h, ObjType::Buffer) || b->device != d ||
            !is_obj(&m->h, ObjType::DeviceMemory) || m->device != d) {
            ICD_ERROR("vkBindBufferMemory2: bind info %u has invalid handles",
                      i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!seen.insert(b).second) {
            ICD_ERROR("vkBindBufferMemory2: buffer appears more than once in "
                      "the same call");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    // With maintenance6 enabled every binding is attempted even when an
    // earlier one fails; individual results are reported through the optional
    // VkBindMemoryStatusKHR::pResult and any failing result may be returned.
    VkResult first_error = VK_SUCCESS;
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkResult r =
            vkBindBufferMemory(device, pBindInfos[i].buffer,
                               pBindInfos[i].memory,
                               pBindInfos[i].memoryOffset);
        if (statuses[i]) *statuses[i]->pResult = r;
        if (r != VK_SUCCESS) {
            if (!d->maintenance6) return r;
            if (first_error == VK_SUCCESS) first_error = r;
        }
    }
    return first_error;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkBindImageMemory2(
    VkDevice device, uint32_t bindInfoCount,
    const VkBindImageMemoryInfo* pBindInfos) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!device_has_bind_memory2(d)) {
        ICD_ERROR("vkBindImageMemory2: requires Vulkan 1.1 or "
                  "VK_KHR_bind_memory2");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (bindInfoCount == 0 || !pBindInfos) {
        ICD_ERROR("vkBindImageMemory2: bindInfoCount must be non-zero and "
                  "pBindInfos non-null");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::set<VkImage_T*> seen;
    std::vector<const VkBindMemoryStatusKHR*> statuses(bindInfoCount, nullptr);
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkBindImageMemoryInfo& bi = pBindInfos[i];
        if (bi.sType != VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO) {
            ICD_ERROR("vkBindImageMemory2: bind info %u has bad sType", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        bool group_seen = false;
        bool status_seen = false;
        int chain_count = 0;
        for (const VkBaseInStructure* b =
                 reinterpret_cast<const VkBaseInStructure*>(bi.pNext);
             b; b = b->pNext) {
            if (++chain_count > 16) {
                ICD_ERROR("vkBindImageMemory2: malformed or cyclic pNext "
                          "chain in bind info %u", i);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b->sType ==
                VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR) {
                const auto* si = reinterpret_cast<
                    const VkBindImageMemorySwapchainInfoKHR*>(b);
                ICD_ERROR("vkBindImageMemory2: bind info %u uses "
                          "VkBindImageMemorySwapchainInfoKHR (swapchain %p, "
                          "imageIndex %u) but VK_KHR_swapchain/WSI is not "
                          "supported by this ICD",
                          i, reinterpret_cast<void*>(si->swapchain),
                          si->imageIndex);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (b->sType == VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR) {
                if (!maintenance6_feature_enabled(d)) {
                    ICD_ERROR("vkBindImageMemory2: VkBindMemoryStatusKHR "
                              "requires the VK_KHR_maintenance6 extension and "
                              "maintenance6 feature to be enabled");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (status_seen) {
                    ICD_ERROR("vkBindImageMemory2: duplicate "
                              "VkBindMemoryStatusKHR in bind info %u", i);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                status_seen = true;
                const auto* st =
                    reinterpret_cast<const VkBindMemoryStatusKHR*>(b);
                if (!st->pResult) {
                    ICD_ERROR("vkBindImageMemory2: VkBindMemoryStatusKHR "
                              "pResult must be a valid pointer in bind info "
                              "%u", i);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                statuses[i] = st;
                continue;
            }
            if (b->sType !=
                VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_DEVICE_GROUP_INFO) {
                ICD_ERROR("vkBindImageMemory2: bind info %u has unsupported "
                          "pNext sType %u", i,
                          static_cast<unsigned>(b->sType));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (group_seen) {
                ICD_ERROR("vkBindImageMemory2: duplicate "
                          "VkBindImageMemoryDeviceGroupInfo in bind info %u",
                          i);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            group_seen = true;
            const auto* gi = reinterpret_cast<
                const VkBindImageMemoryDeviceGroupInfo*>(b);
            if (!device_has_device_group(d)) {
                ICD_ERROR("vkBindImageMemory2: device group bind info "
                          "requires Vulkan 1.1 or VK_KHR_device_group");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (gi->splitInstanceBindRegionCount != 0) {
                ICD_ERROR("vkBindImageMemory2: bind info %u split instance "
                          "bind region count %u requires "
                          "VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT, "
                          "which is not available for the single-physical-"
                          "device group", i, gi->splitInstanceBindRegionCount);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (gi->deviceIndexCount > 1) {
                ICD_ERROR("vkBindImageMemory2: bind info %u multi-device bind "
                          "deviceIndexCount %u is not supported by the "
                          "single-device group", i, gi->deviceIndexCount);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (gi->deviceIndexCount == 1 &&
                (!gi->pDeviceIndices ||
                 !valid_device_index(gi->pDeviceIndices[0]))) {
                ICD_ERROR("vkBindImageMemory2: bind info %u device index array "
                          "is null or outside the single-device group", i);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        VkImage_T* img = reinterpret_cast<VkImage_T*>(bi.image);
        VkDeviceMemory_T* m =
            reinterpret_cast<VkDeviceMemory_T*>(bi.memory);
        if (!is_obj(&img->h, ObjType::Image) || img->device != d ||
            !is_obj(&m->h, ObjType::DeviceMemory) || m->device != d) {
            ICD_ERROR("vkBindImageMemory2: bind info %u has invalid handles",
                      i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!seen.insert(img).second) {
            ICD_ERROR("vkBindImageMemory2: image appears more than once in "
                      "the same call");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    VkResult first_error = VK_SUCCESS;
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        const VkResult r =
            vkBindImageMemory(device, pBindInfos[i].image, pBindInfos[i].memory,
                              pBindInfos[i].memoryOffset);
        if (statuses[i]) *statuses[i]->pResult = r;
        if (r != VK_SUCCESS) {
            if (!d->maintenance6) return r;
            if (first_error == VK_SUCCESS) first_error = r;
        }
    }
    return first_error;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetRenderAreaGranularity(
    VkDevice device, VkRenderPass renderPass, VkExtent2D* pGranularity) {
    if (!valid_device(device) || !pGranularity) return;
    pGranularity->width = 0;
    pGranularity->height = 0;
    VkRenderPass_T* rp = reinterpret_cast<VkRenderPass_T*>(renderPass);
    if (!is_obj(&rp->h, ObjType::RenderPass)) {
        ICD_ERROR("vkGetRenderAreaGranularity: invalid render pass handle");
        return;
    }
    // Render areas always begin on pixel boundaries in this implementation.
    pGranularity->width = 1;
    pGranularity->height = 1;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetRenderingAreaGranularityKHR(
    VkDevice device, const VkRenderingAreaInfoKHR* pRenderingAreaInfo,
    VkExtent2D* pGranularity) {
    if (!valid_device(device) || !pGranularity) return;
    pGranularity->width = 0;
    pGranularity->height = 0;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!maintenance5_extension_enabled(d)) {
        ICD_ERROR("vkGetRenderingAreaGranularityKHR: requires "
                  "VK_KHR_maintenance5 to be enabled");
        return;
    }
    if (!pRenderingAreaInfo) {
        ICD_ERROR("vkGetRenderingAreaGranularityKHR: null "
                  "pRenderingAreaInfo");
        return;
    }
    if (pRenderingAreaInfo->sType !=
        VK_STRUCTURE_TYPE_RENDERING_AREA_INFO_KHR) {
        ICD_ERROR("vkGetRenderingAreaGranularityKHR: bad "
                  "VkRenderingAreaInfoKHR sType");
        return;
    }
    if (pRenderingAreaInfo->pNext != nullptr) {
        ICD_ERROR("vkGetRenderingAreaGranularityKHR: pNext must be NULL "
                  "(VUID-VkRenderingAreaInfo-pNext-pNext)");
        return;
    }
    if (pRenderingAreaInfo->colorAttachmentCount > 0 &&
        !pRenderingAreaInfo->pColorAttachmentFormats) {
        ICD_ERROR("vkGetRenderingAreaGranularityKHR: "
                  "pColorAttachmentFormats is NULL with "
                  "colorAttachmentCount %u",
                  pRenderingAreaInfo->colorAttachmentCount);
        return;
    }
    // Dynamic-rendering attachment granularity matches the render-pass query;
    // all render areas begin on pixel boundaries in this implementation.
    pGranularity->width = 1;
    pGranularity->height = 1;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceBufferMemoryRequirements(
    VkDevice device, const VkDeviceBufferMemoryRequirements* pInfo,
    VkMemoryRequirements2* pMemoryRequirements) {
    if (!valid_device(device) || !pMemoryRequirements) return;
    std::memset(&pMemoryRequirements->memoryRequirements, 0,
                sizeof pMemoryRequirements->memoryRequirements);
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->maintenance4) {
        ICD_ERROR("vkGetDeviceBufferMemoryRequirements: the maintenance4 "
                  "feature was not enabled on this device");
        return;
    }
    if (!pInfo ||
        pInfo->sType != VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS ||
        pInfo->pNext || !pInfo->pCreateInfo) {
        ICD_ERROR("vkGetDeviceBufferMemoryRequirements: bad or null pInfo");
        return;
    }
    // Maintenance4 requires the result to be identical to querying a buffer
    // created with pCreateInfo without actually creating a buffer object.
    // Buffer requirements are pure metadata in this UMA model, so validate
    // through the same creation path on a temporary metadata object.
    VkBuffer tmp = VK_NULL_HANDLE;
    if (vkCreateBuffer(device, pInfo->pCreateInfo, nullptr, &tmp) !=
        VK_SUCCESS)
        return;
    vkGetBufferMemoryRequirements(device, tmp,
                                  &pMemoryRequirements->memoryRequirements);
    fill_dedicated_requirements_output(pMemoryRequirements->pNext);
    vkDestroyBuffer(device, tmp, nullptr);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceImageMemoryRequirements(
    VkDevice device, const VkDeviceImageMemoryRequirements* pInfo,
    VkMemoryRequirements2* pMemoryRequirements) {
    if (!valid_device(device) || !pMemoryRequirements) return;
    std::memset(&pMemoryRequirements->memoryRequirements, 0,
                sizeof pMemoryRequirements->memoryRequirements);
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->maintenance4) {
        ICD_ERROR("vkGetDeviceImageMemoryRequirements: the maintenance4 "
                  "feature was not enabled on this device");
        return;
    }
    if (!pInfo ||
        pInfo->sType != VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS ||
        pInfo->pNext || !pInfo->pCreateInfo) {
        ICD_ERROR("vkGetDeviceImageMemoryRequirements: bad or null pInfo");
        return;
    }
    // planeAspect is ignored for non-disjoint images (VUID 12399); for
    // single-plane formats keep the legacy strict rejection of non-zero bits.
    if (pInfo->planeAspect != VK_IMAGE_ASPECT_NONE &&
        !is_ycbcr_planar_format(pInfo->pCreateInfo->format)) {
        ICD_ERROR("vkGetDeviceImageMemoryRequirements: non-zero planeAspect "
                  "0x%x for a non-multi-planar format",
                  static_cast<unsigned>(pInfo->planeAspect));
        return;
    }
    VkImage tmp = VK_NULL_HANDLE;
    if (vkCreateImage(device, pInfo->pCreateInfo, nullptr, &tmp) != VK_SUCCESS)
        return;
    vkGetImageMemoryRequirements(device, tmp,
                                 &pMemoryRequirements->memoryRequirements);
    fill_dedicated_requirements_output(pMemoryRequirements->pNext);
    vkDestroyImage(device, tmp, nullptr);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetDeviceImageSparseMemoryRequirements(
    VkDevice device, const VkDeviceImageMemoryRequirements* pInfo,
    uint32_t* pSparseMemoryRequirementCount,
    VkSparseImageMemoryRequirements2* pSparseMemoryRequirements) {
    (void)pSparseMemoryRequirements;
    if (!valid_device(device) || !pSparseMemoryRequirementCount) return;
    *pSparseMemoryRequirementCount = 0;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->maintenance4) {
        ICD_ERROR("vkGetDeviceImageSparseMemoryRequirements: the maintenance4 "
                  "feature was not enabled on this device");
        return;
    }
    if (!pInfo || pInfo->sType !=
                     VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS ||
        pInfo->pNext || !pInfo->pCreateInfo) {
        ICD_ERROR("vkGetDeviceImageSparseMemoryRequirements: bad or null "
                  "pInfo");
        return;
    }
    if (pInfo->planeAspect != VK_IMAGE_ASPECT_NONE) {
        ICD_ERROR("vkGetDeviceImageSparseMemoryRequirements: non-zero "
                  "planeAspect 0x%x for a non-multi-planar format",
                  static_cast<unsigned>(pInfo->planeAspect));
        return;
    }
    // Validate the image create info through the normal creation path.  A
    // valid non-sparse image has no sparse memory requirements; sparse image
    // creation remains rejected loudly while sparseBinding is unsupported.
    VkImage tmp = VK_NULL_HANDLE;
    if (vkCreateImage(device, pInfo->pCreateInfo, nullptr, &tmp) != VK_SUCCESS)
        return;
    vkDestroyImage(device, tmp, nullptr);
    *pSparseMemoryRequirementCount = 0;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkTrimCommandPool(
    VkDevice device, VkCommandPool commandPool, VkCommandPoolTrimFlags flags) {
    if (!valid_device(device) || !commandPool) return;
    if (!device_has_maintenance1(reinterpret_cast<VkDevice_T*>(device))) {
        ICD_ERROR("vkTrimCommandPool: requires Vulkan 1.1 or "
                  "VK_KHR_maintenance1");
        return;
    }
    VkCommandPool_T* p = reinterpret_cast<VkCommandPool_T*>(commandPool);
    if (!is_obj(&p->h, ObjType::CommandPool)) {
        ICD_ERROR("vkTrimCommandPool: invalid command pool handle");
        return;
    }
    if (flags != 0) {
        ICD_ERROR("vkTrimCommandPool: trim flags 0x%x are not supported",
                  static_cast<unsigned>(flags));
        return;
    }
    // Release spare capacity while keeping every live command buffer and its
    // recorded contents valid; command buffers freed through
    // vkFreeCommandBuffers have already been removed from the pool.
    p->buffers.erase(
        std::remove_if(p->buffers.begin(), p->buffers.end(),
                       [](VkCommandBuffer_T* cb) {
                           return !cb || !is_obj(&cb->h, ObjType::CommandBuffer);
                       }),
        p->buffers.end());
    p->buffers.shrink_to_fit();
    for (VkCommandBuffer_T* cb : p->buffers)
        if (cb && !cb->recording) cb->cmds.shrink_to_fit();
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkTrimCommandPoolKHR(
    VkDevice device, VkCommandPool commandPool, VkCommandPoolTrimFlags flags) {
    vkTrimCommandPool(device, commandPool, flags);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateSamplerYcbcrConversion(
    VkDevice device, const VkSamplerYcbcrConversionCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSamplerYcbcrConversion* pYcbcrConversion) {
    if (pYcbcrConversion) *pYcbcrConversion = VK_NULL_HANDLE;
    if (!valid_device(device) || !pCreateInfo || !pYcbcrConversion)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType !=
        VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO) {
        ICD_ERROR("vkCreateSamplerYcbcrConversion: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    if (!dev->sampler_ycbcr_conversion) {
        ICD_ERROR("vkCreateSamplerYcbcrConversion: requires the "
                  "samplerYcbcrConversion feature (Vulkan 1.1 or "
                  "VK_KHR_sampler_ycbcr_conversion) to be enabled");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (is_ycbcr_2plane_444_format(pCreateInfo->format) &&
        !ycbcr_2plane444_formats_usable(dev)) {
        ICD_ERROR("vkCreateSamplerYcbcrConversion: 2-plane 4:4:4 format %d "
                  "requires Vulkan 1.3 or the enabled "
                  "VK_EXT_ycbcr_2plane_444_formats ycbcr2plane444Formats "
                  "feature",
                  static_cast<int>(pCreateInfo->format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (pCreateInfo->pNext != nullptr) {
        ICD_ERROR("vkCreateSamplerYcbcrConversion: pNext chains are not "
                  "supported (external formats/degamma are outside the "
                  "bounded subset)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    YcbcrConfig cfg;
    std::string ycbcr_error;
    if (!build_ycbcr_config(pCreateInfo, &cfg, &ycbcr_error)) {
        ICD_ERROR("vkCreateSamplerYcbcrConversion: %s",
                  ycbcr_error.c_str());
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkSamplerYcbcrConversion_T* c =
        new_obj_alloc<VkSamplerYcbcrConversion_T>(pAllocator);
    if (!c) return VK_ERROR_OUT_OF_HOST_MEMORY;
    c->h.type = ObjType::SamplerYcbcrConversion;
    c->device = dev;
    c->config = cfg;
    *pYcbcrConversion = reinterpret_cast<VkSamplerYcbcrConversion>(c);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroySamplerYcbcrConversion(
    VkDevice device, VkSamplerYcbcrConversion ycbcrConversion,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !ycbcrConversion) return;
    VkSamplerYcbcrConversion_T* c =
        reinterpret_cast<VkSamplerYcbcrConversion_T*>(ycbcrConversion);
    if (!is_obj(&c->h, ObjType::SamplerYcbcrConversion)) {
        ICD_ERROR("vkDestroySamplerYcbcrConversion: invalid conversion "
                  "handle");
        return;
    }
    free_obj(c);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateSamplerYcbcrConversionKHR(
    VkDevice device, const VkSamplerYcbcrConversionCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSamplerYcbcrConversion* pYcbcrConversion) {
    return vkCreateSamplerYcbcrConversion(device, pCreateInfo, pAllocator,
                                          pYcbcrConversion);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroySamplerYcbcrConversionKHR(
    VkDevice device, VkSamplerYcbcrConversion ycbcrConversion,
    const VkAllocationCallbacks* pAllocator) {
    vkDestroySamplerYcbcrConversion(device, ycbcrConversion, pAllocator);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorUpdateTemplate(
    VkDevice device, const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDescriptorUpdateTemplate* pDescriptorUpdateTemplate) {
    if (pDescriptorUpdateTemplate) *pDescriptorUpdateTemplate = VK_NULL_HANDLE;
    if (!valid_device(device) || !pCreateInfo || !pDescriptorUpdateTemplate)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    std::lock_guard<std::recursive_mutex> descriptor_lock(
        dev->descriptor_mutex);
    if (pCreateInfo->sType !=
        VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO) {
        ICD_ERROR("vkCreateDescriptorUpdateTemplate: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!dev->descriptor_update_template_available) {
        ICD_ERROR("vkCreateDescriptorUpdateTemplate: descriptor update "
                  "templates require a Vulkan 1.1 instance or the "
                  "VK_KHR_descriptor_update_template extension to be enabled");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->pNext != nullptr) {
        ICD_ERROR("vkCreateDescriptorUpdateTemplate: pNext must be null");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->flags != 0) {
        ICD_ERROR("vkCreateDescriptorUpdateTemplate: flags 0x%x are reserved",
                  static_cast<unsigned>(pCreateInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->descriptorUpdateEntryCount == 0) {
        ICD_ERROR("vkCreateDescriptorUpdateTemplate: descriptorUpdateEntry"
                  "Count must be greater than zero");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!pCreateInfo->pDescriptorUpdateEntries) {
        ICD_ERROR("vkCreateDescriptorUpdateTemplate: null "
                  "pDescriptorUpdateEntries with count %u",
                  pCreateInfo->descriptorUpdateEntryCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const bool descriptor_set_type =
        pCreateInfo->templateType ==
        VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
    const bool push_type =
        pCreateInfo->templateType ==
        VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR;
    if (!descriptor_set_type && !push_type) {
        ICD_ERROR("vkCreateDescriptorUpdateTemplate: templateType %d is not "
                  "supported (expected DESCRIPTOR_SET or PUSH_DESCRIPTORS_KHR)",
                  static_cast<int>(pCreateInfo->templateType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    std::vector<LayoutBinding> layout_bindings;
    VkDescriptorSetLayoutCreateFlags layout_flags = 0;
    VkPipelineBindPoint pipeline_bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
    uint32_t push_set = 0;
    std::vector<DescriptorLayoutSnapshot> pipeline_layout_sets;
    if (descriptor_set_type) {
        // descriptorSetLayout is required for DESCRIPTOR_SET templates;
        // pipelineBindPoint/pipelineLayout/set are ignored by the spec for
        // this template type.
        if (pCreateInfo->descriptorSetLayout == VK_NULL_HANDLE) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: null "
                      "descriptorSetLayout");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        VkDescriptorSetLayout_T* layout =
            reinterpret_cast<VkDescriptorSetLayout_T*>(
                pCreateInfo->descriptorSetLayout);
        if (!dev->live_descriptor_set_layouts.count(layout) ||
            !is_obj(&layout->h, ObjType::DescriptorSetLayout) ||
            layout->device != dev) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: descriptorSetLayout "
                      "is not a valid live layout created on this device");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        layout_flags = layout->flags;
        layout_bindings = layout->bindings;
        for (const LayoutBinding& lb : layout_bindings) {
            if (lb.type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
                // VUID-VkDescriptorUpdateTemplateCreateInfo-templateType-
                // 04615.
                ICD_ERROR("vkCreateDescriptorUpdateTemplate: "
                          "DESCRIPTOR_SET template layout must not contain a "
                          "VK_DESCRIPTOR_TYPE_MUTABLE_EXT binding (binding "
                          "%u)", lb.binding);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
    } else {
        if (dev->enabled_extensions.count("VK_KHR_push_descriptor") == 0) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: "
                      "PUSH_DESCRIPTORS_KHR template requires the "
                      "VK_KHR_push_descriptor extension to be enabled");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        pipeline_bind_point = pCreateInfo->pipelineBindPoint;
        if (pipeline_bind_point != VK_PIPELINE_BIND_POINT_GRAPHICS &&
            pipeline_bind_point != VK_PIPELINE_BIND_POINT_COMPUTE) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: push template "
                      "pipelineBindPoint %d is not supported",
                      static_cast<int>(pipeline_bind_point));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        VkPipelineLayout_T* pl =
            reinterpret_cast<VkPipelineLayout_T*>(pCreateInfo->pipelineLayout);
        if (!is_obj(&pl->h, ObjType::PipelineLayout) || pl->device != dev) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: invalid push "
                      "template pipelineLayout or layout from another device");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        uint32_t found_set = 0;
        VkDescriptorSetLayout_T* push_layout = nullptr;
        if (!find_push_set_layout(pl, &found_set, &push_layout) ||
            !push_layout || found_set != pCreateInfo->set) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: push template set %u "
                      "must be the unique set in pipelineLayout created with "
                      "VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR",
                      pCreateInfo->set);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        push_set = found_set;
        layout_flags = push_layout->flags;
        layout_bindings = push_layout->bindings;
        pipeline_layout_sets.reserve(pl->set_layouts.size());
        for (VkDescriptorSetLayout_T* sl : pl->set_layouts)
            pipeline_layout_sets.push_back(
                snapshot_descriptor_set_layout(sl));
    }
    VkDescriptorUpdateTemplate_T* tmpl =
        new_obj_alloc<VkDescriptorUpdateTemplate_T>(pAllocator);
    if (!tmpl) return VK_ERROR_OUT_OF_HOST_MEMORY;
    tmpl->h.type = ObjType::DescriptorUpdateTemplate;
    tmpl->device = dev;
    tmpl->template_type = pCreateInfo->templateType;
    tmpl->layout_flags = layout_flags;
    tmpl->layout_bindings = layout_bindings;
    tmpl->pipeline_bind_point = pipeline_bind_point;
    tmpl->set = push_set;
    tmpl->pipeline_layout_sets = std::move(pipeline_layout_sets);
    auto fail = [&](VkResult result) {
        free_obj(tmpl);
        return result;
    };
    std::map<uint32_t, std::vector<std::pair<uint64_t, uint64_t>>> ranges;
    for (uint32_t i = 0; i < pCreateInfo->descriptorUpdateEntryCount; ++i) {
        const VkDescriptorUpdateTemplateEntry& raw =
            pCreateInfo->pDescriptorUpdateEntries[i];
        size_t element_size = 0;
        const bool inline_type =
            aurora::descriptors::is_inline_uniform_block(raw.descriptorType);
        if (!inline_type &&
            !aurora::descriptors::update_template_element_size(
                raw.descriptorType, &element_size)) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: entry %u has "
                      "unsupported descriptorType %d", i,
                      static_cast<int>(raw.descriptorType));
            return fail(VK_ERROR_FEATURE_NOT_PRESENT);
        }
        const LayoutBinding* lb =
            find_template_layout_binding(tmpl->layout_bindings,
                                         raw.dstBinding);
        if (!lb) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: entry %u binding %u "
                      "is not declared by the descriptor set layout", i,
                      raw.dstBinding);
            return fail(VK_ERROR_INITIALIZATION_FAILED);
        }
        if (lb->type != raw.descriptorType) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: entry %u binding %u "
                      "layout type %d does not match entry type %d", i,
                      raw.dstBinding, static_cast<int>(lb->type),
                      static_cast<int>(raw.descriptorType));
            return fail(VK_ERROR_INITIALIZATION_FAILED);
        }
        if (raw.descriptorCount == 0) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: entry %u binding %u "
                      "descriptorCount must be greater than zero", i,
                      raw.dstBinding);
            return fail(VK_ERROR_INITIALIZATION_FAILED);
        }
        if (lb->count == 0) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: entry %u binding %u "
                      "is a reserved descriptorCount==0 binding", i,
                      raw.dstBinding);
            return fail(VK_ERROR_INITIALIZATION_FAILED);
        }
        std::vector<ConsecutiveBindingSegment> segments;
        std::string segment_error;
        if (!resolve_consecutive_binding_segments(
                tmpl->layout_bindings, {}, raw.dstBinding,
                raw.dstArrayElement, raw.descriptorCount, &segments,
                &segment_error)) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: entry %u binding %u "
                      "range [%u, +%u) is invalid: %s",
                      i, raw.dstBinding, raw.dstArrayElement,
                      raw.descriptorCount, segment_error.c_str());
            return fail(VK_ERROR_INITIALIZATION_FAILED);
        }
        if (inline_type) {
            if ((raw.dstArrayElement % 4) != 0 ||
                (raw.descriptorCount % 4) != 0) {
                ICD_ERROR("vkCreateDescriptorUpdateTemplate: entry %u inline "
                          "uniform block binding %u byte offset %u/count %u "
                          "must be multiples of 4", i, raw.dstBinding,
                          raw.dstArrayElement, raw.descriptorCount);
                return fail(VK_ERROR_INITIALIZATION_FAILED);
            }
            if (!aurora::descriptors::template_inline_span_fits(
                    raw.offset, raw.descriptorCount)) {
                ICD_ERROR("vkCreateDescriptorUpdateTemplate: entry %u inline "
                          "uniform block binding %u offset %zu + count %u "
                          "overflows", i, raw.dstBinding, raw.offset,
                          raw.descriptorCount);
                return fail(VK_ERROR_INITIALIZATION_FAILED);
            }
            element_size = 1;  // byte range; stride is ignored per spec
        } else if (!aurora::descriptors::template_entry_span_fits(
                       raw.offset, raw.stride, raw.descriptorCount,
                       element_size)) {
            ICD_ERROR("vkCreateDescriptorUpdateTemplate: entry %u binding %u "
                      "offset %zu / stride %zu / count %u / element size %zu "
                      "overflows addressable memory", i, raw.dstBinding,
                      raw.offset, raw.stride, raw.descriptorCount,
                      element_size);
            return fail(VK_ERROR_INITIALIZATION_FAILED);
        }
        for (const ConsecutiveBindingSegment& seg : segments) {
            auto& binding_ranges = ranges[seg.binding->binding];
            const uint64_t seg_start = seg.array_element;
            const uint64_t seg_end = seg_start + seg.count;
            for (const auto& r : binding_ranges) {
                if (seg_start < r.second && r.first < seg_end) {
                    ICD_ERROR("vkCreateDescriptorUpdateTemplate: entry %u "
                              "binding %u overlaps a previous update template "
                              "entry ([%llu, %llu) vs [%llu, %llu))",
                              i, seg.binding->binding,
                              static_cast<unsigned long long>(r.first),
                              static_cast<unsigned long long>(r.second),
                              static_cast<unsigned long long>(seg_start),
                              static_cast<unsigned long long>(seg_end));
                    return fail(VK_ERROR_INITIALIZATION_FAILED);
                }
            }
            binding_ranges.push_back({seg_start, seg_end});
        }
        TemplateEntry e;
        e.dst_binding = raw.dstBinding;
        e.dst_array_element = raw.dstArrayElement;
        e.descriptor_count = raw.descriptorCount;
        e.descriptor_type = raw.descriptorType;
        e.offset = raw.offset;
        e.stride = inline_type ? 0 : raw.stride;
        e.element_size = element_size;
        tmpl->entries.push_back(e);
    }
    dev->descriptor_update_templates.push_back(tmpl);
    *pDescriptorUpdateTemplate =
        reinterpret_cast<VkDescriptorUpdateTemplate>(tmpl);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateDescriptorUpdateTemplateKHR(
    VkDevice device, const VkDescriptorUpdateTemplateCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDescriptorUpdateTemplate* pDescriptorUpdateTemplate) {
    return vkCreateDescriptorUpdateTemplate(device, pCreateInfo, pAllocator,
                                            pDescriptorUpdateTemplate);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorUpdateTemplate(
    VkDevice device, VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !descriptorUpdateTemplate) return;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    VkDescriptorUpdateTemplate_T* tmpl =
        reinterpret_cast<VkDescriptorUpdateTemplate_T*>(
            descriptorUpdateTemplate);
    std::lock_guard<std::recursive_mutex> lock(dev->descriptor_mutex);
    auto it = std::find(dev->descriptor_update_templates.begin(),
                        dev->descriptor_update_templates.end(), tmpl);
    if (it == dev->descriptor_update_templates.end() ||
        !is_obj(&tmpl->h, ObjType::DescriptorUpdateTemplate) ||
        tmpl->device != dev) {
        ICD_ERROR("vkDestroyDescriptorUpdateTemplate: invalid or already "
                  "destroyed template handle (or wrong device)");
        return;
    }
    dev->descriptor_update_templates.erase(it);
    free_obj(tmpl);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyDescriptorUpdateTemplateKHR(
    VkDevice device, VkDescriptorUpdateTemplate descriptorUpdateTemplate,
    const VkAllocationCallbacks* pAllocator) {
    vkDestroyDescriptorUpdateTemplate(device, descriptorUpdateTemplate,
                                      pAllocator);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSetWithTemplate(
    VkDevice device, VkDescriptorSet descriptorSet,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate, const void* pData) {
    if (!valid_device(device)) return;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    if (!dev->descriptor_update_template_available) {
        ICD_ERROR("vkUpdateDescriptorSetWithTemplate: descriptor update "
                  "templates require a Vulkan 1.1 instance or the "
                  "VK_KHR_descriptor_update_template extension to be enabled");
        return;
    }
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
        ICD_ERROR("vkUpdateDescriptorSetWithTemplate: invalid or destroyed "
                  "template handle (or wrong device)");
        return;
    }
    if (tmpl->template_type !=
        VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET) {
        ICD_ERROR("vkUpdateDescriptorSetWithTemplate: template is not a "
                  "DESCRIPTOR_SET template");
        return;
    }
    if (descriptorSet == VK_NULL_HANDLE) {
        ICD_ERROR("vkUpdateDescriptorSetWithTemplate: null descriptor set");
        return;
    }
    VkDescriptorSet_T* set =
        reinterpret_cast<VkDescriptorSet_T*>(descriptorSet);
    bool set_live = false;
    {
        std::lock_guard<std::recursive_mutex> lock(dev->descriptor_mutex);
        set_live = dev->live_descriptor_sets.count(set) != 0;
    }
    if (!set_live || !is_obj(&set->h, ObjType::DescriptorSet) ||
        set->device != dev) {
        ICD_ERROR("vkUpdateDescriptorSetWithTemplate: invalid destination "
                  "descriptor set (or wrong device)");
        return;
    }
    if (!set->layout ||
        !is_obj(&set->layout->h, ObjType::DescriptorSetLayout) ||
        set->layout->device != dev) {
        ICD_ERROR("vkUpdateDescriptorSetWithTemplate: destination set has no "
                  "valid descriptor set layout");
        return;
    }
    // A descriptor set layout matches the template layout when it is the same
    // object or defined identically (same create flags, bindings, stages,
    // binding flags and immutable samplers).
    if (!template_layout_matches(tmpl, set->layout)) {
        ICD_ERROR("vkUpdateDescriptorSetWithTemplate: destination set layout "
                  "does not match the layout used to create the template");
        return;
    }
    if (!pData) {
        ICD_ERROR("vkUpdateDescriptorSetWithTemplate: pData is null");
        return;
    }
    // Reject template writes targeting immutable SAMPLER bindings up front;
    // there is no writable sampler value for those descriptors.
    for (size_t i = 0; i < tmpl->entries.size(); ++i) {
        const TemplateEntry& e = tmpl->entries[i];
        if (e.descriptor_type != VK_DESCRIPTOR_TYPE_SAMPLER) continue;
        const LayoutBinding* lb =
            find_template_layout_binding(tmpl->layout_bindings,
                                         e.dst_binding);
        if (lb && !lb->immutable_samplers.empty()) {
            ICD_ERROR("vkUpdateDescriptorSetWithTemplate: entry %zu binding "
                      "%u targets an immutable SAMPLER binding", i,
                      e.dst_binding);
            return;
        }
    }
    TemplateWriteBatch batch;
    if (!build_template_writes(tmpl, set->variable_counts, pData,
                               descriptorSet,
                               "vkUpdateDescriptorSetWithTemplate", &batch))
        return;
    vkUpdateDescriptorSets(device,
                           static_cast<uint32_t>(batch.writes.size()),
                           batch.writes.data(), 0, nullptr);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkUpdateDescriptorSetWithTemplateKHR(
    VkDevice device, VkDescriptorSet descriptorSet,
    VkDescriptorUpdateTemplate descriptorUpdateTemplate, const void* pData) {
    vkUpdateDescriptorSetWithTemplate(device, descriptorSet,
                                      descriptorUpdateTemplate, pData);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDescriptorSetLayoutSupport(
    VkDevice device, const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    VkDescriptorSetLayoutSupport* pSupport) {
    if (!pSupport) return;
    pSupport->supported = VK_FALSE;
    if (!valid_device(device) || !pCreateInfo) {
        ICD_ERROR("vkGetDescriptorSetLayoutSupport: bad device or pCreateInfo");
        return;
    }
    if (!device_has_maintenance3(
            reinterpret_cast<VkDevice_T*>(device))) {
        ICD_ERROR("vkGetDescriptorSetLayoutSupport: requires Vulkan 1.1 or "
                  "VK_KHR_maintenance3");
        return;
    }
    if (pSupport->sType != VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT) {
        ICD_ERROR("vkGetDescriptorSetLayoutSupport: bad pSupport sType %u",
                  static_cast<unsigned>(pSupport->sType));
        return;
    }
    if (pCreateInfo->sType !=
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO) {
        ICD_ERROR("vkGetDescriptorSetLayoutSupport: bad pCreateInfo sType");
        return;
    }
    {
        bool seen_var_support = false;
        for (const VkBaseInStructure* b =
                 reinterpret_cast<const VkBaseInStructure*>(
                     pSupport->pNext);
             b; b = b->pNext) {
            if (b->sType !=
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT) {
                ICD_ERROR("vkGetDescriptorSetLayoutSupport: unsupported "
                          "pSupport pNext structure sType %u",
                          static_cast<unsigned>(b->sType));
                return;
            }
            if (seen_var_support) {
                ICD_ERROR("vkGetDescriptorSetLayoutSupport: duplicate "
                          "VkDescriptorSetVariableDescriptorCountLayoutSupport "
                          "in pSupport pNext");
                return;
            }
            seen_var_support = true;
        }
    }
    // VkDescriptorSetVariableDescriptorCountLayoutSupport: a variable-sized
    // binding with descriptorCount == 0 is treated as having a requested
    // count of 4 for VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK (bytes) or 1
    // otherwise, so the support query must not collapse it to an unsupported
    // zero-sized layout.
    const VkDescriptorSetLayoutBindingFlagsCreateInfo* support_flags =
        nullptr;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         s; s = s->pNext) {
        if (s->sType ==
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO)
            support_flags = reinterpret_cast<
                const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(s);
    }
    std::vector<VkDescriptorSetLayoutBinding> support_bindings;
    const VkDescriptorSetLayoutBinding* support_pBindings =
        pCreateInfo->pBindings;
    VkDescriptorSetLayoutCreateInfo support_ci = *pCreateInfo;
    if (support_flags && support_flags->pBindingFlags &&
        support_flags->bindingCount == pCreateInfo->bindingCount &&
        pCreateInfo->bindingCount > 0 && pCreateInfo->pBindings) {
        support_bindings.assign(pCreateInfo->pBindings,
                                pCreateInfo->pBindings +
                                    pCreateInfo->bindingCount);
        for (uint32_t i = 0; i < pCreateInfo->bindingCount; ++i) {
            if ((support_flags->pBindingFlags[i] &
                 VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0 &&
                support_bindings[i].descriptorCount == 0) {
                support_bindings[i].descriptorCount =
                    support_bindings[i].descriptorType ==
                            VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
                        ? 4u
                        : 1u;
            }
        }
        support_pBindings = support_bindings.data();
        support_ci.pBindings = support_pBindings;
    }
    VkDescriptorSetLayout tmp = VK_NULL_HANDLE;
    uint32_t max_variable = 0;
    if (vkCreateDescriptorSetLayout(device, &support_ci, nullptr, &tmp) ==
        VK_SUCCESS) {
        pSupport->supported = VK_TRUE;
        VkDescriptorSetLayout_T* l =
            reinterpret_cast<VkDescriptorSetLayout_T*>(tmp);
        for (const LayoutBinding& lb : l->bindings)
            if (lb.variable_count) max_variable = std::max(max_variable, lb.count);
        vkDestroyDescriptorSetLayout(device, tmp, nullptr);
    }
    for (VkBaseOutStructure* s = reinterpret_cast<VkBaseOutStructure*>(
             pSupport->pNext);
         s; s = s->pNext) {
        if (s->sType ==
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT) {
            auto* v = reinterpret_cast<
                VkDescriptorSetVariableDescriptorCountLayoutSupport*>(s);
            v->maxVariableDescriptorCount =
                pSupport->supported ? max_variable : 0;
        }
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdClearAttachments(
    VkCommandBuffer commandBuffer, uint32_t attachmentCount,
    const VkClearAttachment* pAttachments, uint32_t rectCount,
    const VkClearRect* pRects) {
    if (!check_recording(commandBuffer, "vkCmdClearAttachments")) return;
    if (!pAttachments || attachmentCount == 0) {
        ICD_ERROR("vkCmdClearAttachments: null pAttachments or zero "
                  "attachmentCount");
        return;
    }
    if (!pRects || rectCount == 0) {
        ICD_ERROR("vkCmdClearAttachments: null pRects or zero rectCount");
        return;
    }
    VkRenderPass_T* rp = recording_render_pass(commandBuffer);
    VkFramebuffer_T* fb = recording_framebuffer(commandBuffer);
    const bool dynamic = commandBuffer->active_dynamic_rendering ||
                         commandBuffer->inherited_dynamic_rendering;
    if (!rp && !dynamic) {
        ICD_ERROR("vkCmdClearAttachments: no render pass or dynamic rendering "
                  "is active");
        return;
    }
    uint32_t view_mask = 0;
    const VkRenderSubpassDesc* sub = nullptr;
    if (dynamic) {
        view_mask = commandBuffer->active_dynamic_rendering
                        ? commandBuffer->active_view_mask
                        : commandBuffer->inherited_view_mask;
    } else {
        const uint32_t active_subpass = recording_subpass(commandBuffer);
        if (active_subpass >= rp->subpasses.size()) {
            ICD_ERROR("vkCmdClearAttachments: invalid active subpass");
            return;
        }
        sub = &rp->subpasses[active_subpass];
        view_mask = sub->view_mask;
    }
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        const VkClearAttachment& a = pAttachments[i];
        VkFormat clear_depth_fmt = VK_FORMAT_UNDEFINED;
        if (a.aspectMask == 0 ||
            (a.aspectMask & ~(VK_IMAGE_ASPECT_COLOR_BIT |
                              VK_IMAGE_ASPECT_DEPTH_BIT |
                              VK_IMAGE_ASPECT_STENCIL_BIT)) != 0) {
            ICD_ERROR("vkCmdClearAttachments: attachment %u aspectMask 0x%x "
                      "is unsupported", i,
                      static_cast<unsigned>(a.aspectMask));
            return;
        }
        if ((a.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0 &&
            (a.aspectMask & ~VK_IMAGE_ASPECT_COLOR_BIT) != 0) {
            ICD_ERROR("vkCmdClearAttachments: attachment %u mixes colour and "
                      "depth/stencil aspects in one clear",
                      i);
            return;
        }
        if (a.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
            if (dynamic) {
                const bool inherited = commandBuffer->is_secondary;
                const size_t count =
                    inherited
                        ? commandBuffer->inherited_color_formats.size()
                        : commandBuffer->active_color_views.size();
                if (a.colorAttachment >= count) {
                    ICD_ERROR("vkCmdClearAttachments: colour attachment index "
                              "%u is outside the %s rendering",
                              a.colorAttachment,
                              inherited ? "inherited" : "active");
                    return;
                }
            } else if (a.colorAttachment >= sub->colors.size()) {
                ICD_ERROR("vkCmdClearAttachments: colour attachment index %u "
                          "is outside subpass %u colour references",
                          a.colorAttachment, recording_subpass(commandBuffer));
                return;
            }
        } else if (dynamic) {
            const bool inherited = commandBuffer->is_secondary;
            const bool has_ds =
                inherited
                    ? (commandBuffer->inherited_depth_format !=
                           VK_FORMAT_UNDEFINED ||
                       commandBuffer->inherited_stencil_format !=
                           VK_FORMAT_UNDEFINED)
                    : (commandBuffer->active_has_depth ||
                       commandBuffer->active_has_stencil);
            if (!has_ds) {
                ICD_ERROR("vkCmdClearAttachments: depth/stencil clear requires "
                          "an active depth/stencil attachment");
                return;
            }
            if (inherited) {
                const VkFormat df =
                    commandBuffer->inherited_depth_format !=
                            VK_FORMAT_UNDEFINED
                        ? commandBuffer->inherited_depth_format
                        : commandBuffer->inherited_stencil_format;
                if (((a.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                     !format_has_depth_aspect(df)) ||
                    ((a.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                     !format_has_stencil_aspect(df))) {
                    ICD_ERROR("vkCmdClearAttachments: aspectMask 0x%x is not "
                              "present in the inherited depth/stencil "
                              "attachment format %d",
                              static_cast<unsigned>(a.aspectMask),
                              static_cast<int>(df));
                    return;
                }
                clear_depth_fmt = df;
            } else {
                clear_depth_fmt = commandBuffer->active_depth_format;
            }
        } else if (sub && sub->has_depth) {
            const VkFormat df =
                rp->attachments[sub->depth.attachment].desc.format;
            if (((a.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                 !format_has_depth_aspect(df)) ||
                ((a.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                 !format_has_stencil_aspect(df))) {
                ICD_ERROR("vkCmdClearAttachments: aspectMask 0x%x is not "
                          "present in the active depth/stencil attachment "
                          "format %d", static_cast<unsigned>(a.aspectMask),
                          static_cast<int>(df));
                return;
            }
            clear_depth_fmt = df;
        }
        if ((a.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
            clear_depth_fmt != VK_FORMAT_UNDEFINED &&
            !validate_clear_depth_value(commandBuffer->device,
                                        clear_depth_fmt,
                                        a.clearValue.depthStencil.depth,
                                        "vkCmdClearAttachments"))
            return;
        // In a render pass, a depth/stencil clear with no active
        // depth/stencil attachment (including VK_ATTACHMENT_UNUSED) is a
        // valid no-op.
    }
    const VkRect2D active_area = commandBuffer->active_render_area;
    // Dynamic rendering secondaries have no inherited layerCount
    // (VkCommandBufferInheritanceRenderingInfo has no such field), and
    // render-pass secondaries may inherit a null framebuffer.  Defer the
    // layer-range bound to execution against the primary render pass
    // instance while still rejecting ranges beyond maxFramebufferLayers.
    uint32_t render_layers = 0;
    bool render_layers_known = true;
    if (dynamic) {
        if (view_mask != 0) {
            render_layers = 1;
        } else if (commandBuffer->active_dynamic_rendering) {
            render_layers = commandBuffer->active_layer_count;
        } else {
            render_layers_known = false;
        }
    } else if (commandBuffer->active_render_pass) {
        render_layers = fb ? fb->layers : 1u;
    } else if (fb) {
        render_layers = fb->layers;
    } else {
        render_layers_known = false;
    }
    const uint32_t bounded_layers =
        render_layers_known ? render_layers : kMaxImageArrayLayers;
    for (uint32_t r = 0; r < rectCount; ++r) {
        const VkClearRect& cr = pRects[r];
        if (cr.rect.offset.x < 0 || cr.rect.offset.y < 0 ||
            cr.rect.extent.width == 0 || cr.rect.extent.height == 0) {
            ICD_ERROR("vkCmdClearAttachments: rect %u is empty or negative",
                      r);
            return;
        }
        if (commandBuffer->active_render_area_valid &&
            (cr.rect.offset.x < active_area.offset.x ||
             cr.rect.offset.y < active_area.offset.y ||
             static_cast<int64_t>(cr.rect.offset.x) +
                     cr.rect.extent.width >
                 static_cast<int64_t>(active_area.offset.x) +
                     active_area.extent.width ||
             static_cast<int64_t>(cr.rect.offset.y) +
                     cr.rect.extent.height >
                 static_cast<int64_t>(active_area.offset.y) +
                     active_area.extent.height)) {
            ICD_ERROR("vkCmdClearAttachments: rect %u is outside the active "
                      "render area", r);
            return;
        }
        if (cr.layerCount == 0) {
            ICD_ERROR("vkCmdClearAttachments: rect %u layerCount must not be "
                      "0", r);
            return;
        }
        if (view_mask != 0 && (cr.baseArrayLayer != 0 || cr.layerCount != 1)) {
            ICD_ERROR("vkCmdClearAttachments: multiview requires "
                      "baseArrayLayer=0 and layerCount=1 (got %u/%u)",
                      cr.baseArrayLayer, cr.layerCount);
            return;
        }
        if (cr.baseArrayLayer >= bounded_layers ||
            cr.layerCount > bounded_layers - cr.baseArrayLayer) {
            if (render_layers_known) {
                ICD_ERROR("vkCmdClearAttachments: rect %u layer range %u+%u "
                          "is outside the %u rendered layer(s)", r,
                          cr.baseArrayLayer, cr.layerCount, render_layers);
            } else {
                ICD_ERROR("vkCmdClearAttachments: rect %u layer range %u+%u "
                          "exceeds maxFramebufferLayers %u", r,
                          cr.baseArrayLayer, cr.layerCount,
                          kMaxImageArrayLayers);
            }
            return;
        }
    }
    Cmd c;
    c.kind = Cmd::Kind::ClearAttachments;
    c.render_pass = rp;
    c.framebuffer = fb;
    c.subpass = recording_subpass(commandBuffer);
    c.dynamic_rendering = dynamic;
    c.view_mask = view_mask;
    c.layer_count = render_layers_known ? render_layers : 0u;
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        ClearAttachmentRecord rec;
        rec.attachment = pAttachments[i];
        rec.rects.assign(pRects, pRects + rectCount);
        c.clear_attachments.push_back(std::move(rec));
    }
    if (dynamic) {
        c.color_views = commandBuffer->active_color_views;
        c.depth_view = commandBuffer->active_depth_view;
        c.stencil_view = commandBuffer->active_stencil_view;
        c.has_depth = commandBuffer->active_has_depth;
        c.has_stencil = commandBuffer->active_has_stencil;
        c.has_render_area = commandBuffer->active_render_area_valid;
        c.render_area = commandBuffer->active_render_area;
    } else if (commandBuffer->active_render_pass) {
        c.fb_views = commandBuffer->active_fb_views;
        c.has_fb_views = commandBuffer->active_fb_views_valid;
    } else if (fb) {
        c.fb_views = framebuffer_view_set(fb);
        c.has_fb_views = true;
    }
    if (!validate_protected_record(commandBuffer, c,
                                   "vkCmdClearAttachments"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDeviceMask(
    VkCommandBuffer commandBuffer, uint32_t deviceMask) {
    if (!check_recording(commandBuffer, "vkCmdSetDeviceMask")) return;
    if (!commandBuffer->device ||
        !device_has_device_group(commandBuffer->device)) {
        ICD_ERROR("vkCmdSetDeviceMask: Vulkan 1.1 or VK_KHR_device_group is "
                  "required");
        return;
    }
    if (!valid_device_mask(deviceMask) ||
        (deviceMask & ~commandBuffer->initial_device_mask) != 0 ||
        ((commandBuffer->active_render_pass ||
          commandBuffer->active_dynamic_rendering) &&
         (deviceMask & ~commandBuffer->active_render_pass_device_mask) != 0)) {
        ICD_ERROR("vkCmdSetDeviceMask: device mask 0x%x is invalid for the "
                  "single-device group (initial mask 0x%x, render-pass mask "
                  "0x%x; only bit 0 is available)", deviceMask,
                  commandBuffer->initial_device_mask,
                  commandBuffer->active_render_pass_device_mask);
        return;
    }
    commandBuffer->active_device_mask = deviceMask;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDispatchBase(
    VkCommandBuffer commandBuffer, uint32_t baseGroupX, uint32_t baseGroupY,
    uint32_t baseGroupZ, uint32_t groupCountX, uint32_t groupCountY,
    uint32_t groupCountZ) {
    aurora::trace::Span trace_span(
        "vkCmdDispatchBase",
        aurora::trace::Args()
            .num("baseX", baseGroupX)
            .num("baseY", baseGroupY)
            .num("baseZ", baseGroupZ)
            .num("gridX", groupCountX)
            .num("gridY", groupCountY)
            .num("gridZ", groupCountZ));
    if (!check_recording(commandBuffer, "vkCmdDispatchBase")) return;
    if (reject_non_rendering_secondary_command(commandBuffer,
                                                "vkCmdDispatchBase"))
        return;
    if (!commandBuffer->device ||
        !device_has_device_group(commandBuffer->device)) {
        ICD_ERROR("vkCmdDispatchBase: Vulkan 1.1 or VK_KHR_device_group is "
                  "required");
        return;
    }
    if (!commandBuffer->compute_pipeline ||
        commandBuffer->compute_pipeline->kind != PipelineKind::Compute) {
        ICD_ERROR("vkCmdDispatchBase: no compute pipeline is bound");
        return;
    }
    if (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0) {
        ICD_ERROR("vkCmdDispatchBase: zero workgroup count");
        return;
    }
    const VkPhysicalDeviceLimits& limits = physical_device()->props.limits;
    if (baseGroupX >= limits.maxComputeWorkGroupCount[0] ||
        baseGroupY >= limits.maxComputeWorkGroupCount[1] ||
        baseGroupZ >= limits.maxComputeWorkGroupCount[2] ||
        groupCountX > limits.maxComputeWorkGroupCount[0] - baseGroupX ||
        groupCountY > limits.maxComputeWorkGroupCount[1] - baseGroupY ||
        groupCountZ > limits.maxComputeWorkGroupCount[2] - baseGroupZ) {
        ICD_ERROR("vkCmdDispatchBase: base (%u, %u, %u) + count (%u, %u, %u) "
                  "exceeds maxComputeWorkGroupCount (%u, %u, %u)",
                  baseGroupX, baseGroupY, baseGroupZ, groupCountX, groupCountY,
                  groupCountZ, limits.maxComputeWorkGroupCount[0],
                  limits.maxComputeWorkGroupCount[1],
                  limits.maxComputeWorkGroupCount[2]);
        return;
    }
    const bool nonzero_base =
        baseGroupX != 0 || baseGroupY != 0 || baseGroupZ != 0;
    if (nonzero_base && !commandBuffer->compute_pipeline->dispatch_base) {
        ICD_ERROR("vkCmdDispatchBase: non-zero base group (%u, %u, %u) "
                  "requires a compute pipeline created with "
                  "VK_PIPELINE_CREATE_DISPATCH_BASE_BIT",
                  baseGroupX, baseGroupY, baseGroupZ);
        return;
    }
    const uint64_t total_workgroups =
        static_cast<uint64_t>(groupCountX) * groupCountY * groupCountZ;
    if (total_workgroups > aurora::kAisaMaxTotalWorkgroups) {
        ICD_ERROR("vkCmdDispatchBase: total workgroup count %llu overflows "
                  "the 32-bit workgroup index (max %llu)",
                  static_cast<unsigned long long>(total_workgroups),
                  static_cast<unsigned long long>(
                      aurora::kAisaMaxTotalWorkgroups));
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::Dispatch;
    c.pipeline = commandBuffer->compute_pipeline;
    if (!prepare_command_descriptor_sets(
            commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipeline, &c.sets,
            "vkCmdDispatchBase"))
        return;
    std::memcpy(c.push, commandBuffer->push, sizeof c.push);
    c.gx = groupCountX;
    c.gy = groupCountY;
    c.gz = groupCountZ;
    c.bgx = baseGroupX;
    c.bgy = baseGroupY;
    c.bgz = baseGroupZ;
    trace_span.arg(aurora::trace::Args()
                       .u64("pipeline",
                            reinterpret_cast<uintptr_t>(c.pipeline))
                       .str("kernel", c.pipeline->kernel.name.c_str())
                       .num("workgroups",
                            static_cast<int64_t>(groupCountX) * groupCountY *
                                groupCountZ));
    if (!validate_protected_record(commandBuffer, c, "vkCmdDispatchBase"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBeginRenderPass2(
    VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo* pRenderPassBegin,
    const VkSubpassBeginInfo* pSubpassBeginInfo) {
    if (!commandBuffer ||
        !is_obj(&commandBuffer->h, ObjType::CommandBuffer)) return;
    if (!pRenderPassBegin || !pSubpassBeginInfo ||
        pRenderPassBegin->sType != VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO ||
        pSubpassBeginInfo->sType != VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO) {
        ICD_ERROR("vkCmdBeginRenderPass2: bad or null render-pass begin info");
        return;
    }
    if (pSubpassBeginInfo->pNext) {
        ICD_ERROR("vkCmdBeginRenderPass2: subpass begin pNext chain is not "
                  "supported");
        return;
    }
    // The render-pass begin pNext chain is validated by vkCmdBeginRenderPass
    // (VkRenderPassAttachmentBeginInfo for imageless framebuffers).
    vkCmdBeginRenderPass(commandBuffer, pRenderPassBegin,
                         pSubpassBeginInfo->contents);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdEndRenderPass2(
    VkCommandBuffer commandBuffer, const VkSubpassEndInfo* pSubpassEndInfo) {
    if (!commandBuffer ||
        !is_obj(&commandBuffer->h, ObjType::CommandBuffer)) return;
    if (!pSubpassEndInfo ||
        pSubpassEndInfo->sType != VK_STRUCTURE_TYPE_SUBPASS_END_INFO) {
        ICD_ERROR("vkCmdEndRenderPass2: bad or null subpass end info");
        return;
    }
    if (pSubpassEndInfo->pNext) {
        ICD_ERROR("vkCmdEndRenderPass2: pNext chains are not supported");
        return;
    }
    vkCmdEndRenderPass(commandBuffer);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateRenderPass2KHR(
    VkDevice device, const VkRenderPassCreateInfo2* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    return vkCreateRenderPass2(device, pCreateInfo, pAllocator, pRenderPass);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBeginRenderPass2KHR(
    VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo* pRenderPassBegin,
    const VkSubpassBeginInfo* pSubpassBeginInfo) {
    vkCmdBeginRenderPass2(commandBuffer, pRenderPassBegin, pSubpassBeginInfo);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdNextSubpass2KHR(
    VkCommandBuffer commandBuffer, const VkSubpassBeginInfo* pSubpassBeginInfo,
    const VkSubpassEndInfo* pSubpassEndInfo) {
    vkCmdNextSubpass2(commandBuffer, pSubpassBeginInfo, pSubpassEndInfo);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdEndRenderPass2KHR(
    VkCommandBuffer commandBuffer, const VkSubpassEndInfo* pSubpassEndInfo) {
    vkCmdEndRenderPass2(commandBuffer, pSubpassEndInfo);
}

extern "C" VKAPI_ATTR uint64_t VKAPI_CALL vkGetBufferOpaqueCaptureAddress(
    VkDevice device, const VkBufferDeviceAddressInfo* pInfo) {
    if (!valid_device(device) || !pInfo ||
        pInfo->sType != VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO) {
        ICD_ERROR("vkGetBufferOpaqueCaptureAddress: bad device or buffer info");
        return 0;
    }
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(pInfo->buffer);
    if (!is_obj(&b->h, ObjType::Buffer)) {
        ICD_ERROR("vkGetBufferOpaqueCaptureAddress: invalid buffer handle");
        return 0;
    }
    // Capture replay is not implemented; no opaque capture address exists.
    return 0;
}

extern "C" VKAPI_ATTR uint64_t VKAPI_CALL vkGetBufferOpaqueCaptureAddressKHR(
    VkDevice device, const VkBufferDeviceAddressInfo* pInfo) {
    return vkGetBufferOpaqueCaptureAddress(device, pInfo);
}

extern "C" VKAPI_ATTR uint64_t VKAPI_CALL
vkGetDeviceMemoryOpaqueCaptureAddress(
    VkDevice device,
    const VkDeviceMemoryOpaqueCaptureAddressInfo* pInfo) {
    if (!valid_device(device) || !pInfo ||
        pInfo->sType !=
            VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO) {
        ICD_ERROR("vkGetDeviceMemoryOpaqueCaptureAddress: bad device or "
                  "memory info");
        return 0;
    }
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(pInfo->memory);
    if (!is_obj(&m->h, ObjType::DeviceMemory)) {
        ICD_ERROR("vkGetDeviceMemoryOpaqueCaptureAddress: invalid memory "
                  "handle");
        return 0;
    }
    // Capture replay is not implemented; no opaque capture address exists.
    return 0;
}

extern "C" VKAPI_ATTR uint64_t VKAPI_CALL
vkGetDeviceMemoryOpaqueCaptureAddressKHR(
    VkDevice device,
    const VkDeviceMemoryOpaqueCaptureAddressInfo* pInfo) {
    return vkGetDeviceMemoryOpaqueCaptureAddress(device, pInfo);
}

namespace aurora_icd {

bool object_type_to_objtype(VkObjectType type, ObjType* out) {
    switch (type) {
        case VK_OBJECT_TYPE_DEVICE: *out = ObjType::Device; return true;
        case VK_OBJECT_TYPE_QUEUE: *out = ObjType::Queue; return true;
        case VK_OBJECT_TYPE_COMMAND_BUFFER:
            *out = ObjType::CommandBuffer;
            return true;
        case VK_OBJECT_TYPE_DEVICE_MEMORY:
            *out = ObjType::DeviceMemory;
            return true;
        case VK_OBJECT_TYPE_BUFFER: *out = ObjType::Buffer; return true;
        case VK_OBJECT_TYPE_IMAGE: *out = ObjType::Image; return true;
        case VK_OBJECT_TYPE_IMAGE_VIEW:
            *out = ObjType::ImageView;
            return true;
        case VK_OBJECT_TYPE_RENDER_PASS:
            *out = ObjType::RenderPass;
            return true;
        case VK_OBJECT_TYPE_FRAMEBUFFER:
            *out = ObjType::Framebuffer;
            return true;
        case VK_OBJECT_TYPE_SAMPLER: *out = ObjType::Sampler; return true;
        case VK_OBJECT_TYPE_BUFFER_VIEW:
            *out = ObjType::BufferView;
            return true;
        case VK_OBJECT_TYPE_SHADER_MODULE:
            *out = ObjType::ShaderModule;
            return true;
        case VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT:
            *out = ObjType::DescriptorSetLayout;
            return true;
        case VK_OBJECT_TYPE_DESCRIPTOR_POOL:
            *out = ObjType::DescriptorPool;
            return true;
        case VK_OBJECT_TYPE_DESCRIPTOR_SET:
            *out = ObjType::DescriptorSet;
            return true;
        case VK_OBJECT_TYPE_PIPELINE_LAYOUT:
            *out = ObjType::PipelineLayout;
            return true;
        case VK_OBJECT_TYPE_PIPELINE: *out = ObjType::Pipeline; return true;
        case VK_OBJECT_TYPE_PIPELINE_CACHE:
            *out = ObjType::PipelineCache;
            return true;
        case VK_OBJECT_TYPE_COMMAND_POOL:
            *out = ObjType::CommandPool;
            return true;
        case VK_OBJECT_TYPE_FENCE: *out = ObjType::Fence; return true;
        case VK_OBJECT_TYPE_SEMAPHORE: *out = ObjType::Semaphore; return true;
        case VK_OBJECT_TYPE_EVENT: *out = ObjType::Event; return true;
        case VK_OBJECT_TYPE_QUERY_POOL: *out = ObjType::QueryPool; return true;
        case VK_OBJECT_TYPE_PRIVATE_DATA_SLOT:
            *out = ObjType::PrivateDataSlot;
            return true;
        default:
            return false;
    }
}

VkDevice_T* obj_owner_device(ObjHeader* h) {
    switch (h->type) {
        case ObjType::Device:
            return reinterpret_cast<VkDevice_T*>(h);
        case ObjType::Queue:
            return reinterpret_cast<VkQueue_T*>(h)->device;
        case ObjType::CommandBuffer:
            return reinterpret_cast<VkCommandBuffer_T*>(h)->device;
        case ObjType::DeviceMemory:
            return reinterpret_cast<VkDeviceMemory_T*>(h)->device;
        case ObjType::Buffer:
            return reinterpret_cast<VkBuffer_T*>(h)->device;
        case ObjType::Image:
            return reinterpret_cast<VkImage_T*>(h)->device;
        case ObjType::ImageView:
            return reinterpret_cast<VkImageView_T*>(h)->device;
        case ObjType::RenderPass:
            return reinterpret_cast<VkRenderPass_T*>(h)->device;
        case ObjType::Framebuffer:
            return reinterpret_cast<VkFramebuffer_T*>(h)->device;
        case ObjType::Sampler:
            return reinterpret_cast<VkSampler_T*>(h)->device;
        case ObjType::BufferView:
            return reinterpret_cast<VkBufferView_T*>(h)->device;
        case ObjType::ShaderModule:
            return reinterpret_cast<VkShaderModule_T*>(h)->device;
        case ObjType::DescriptorSetLayout:
            return reinterpret_cast<VkDescriptorSetLayout_T*>(h)->device;
        case ObjType::DescriptorPool:
            return reinterpret_cast<VkDescriptorPool_T*>(h)->device;
        case ObjType::DescriptorSet:
            return reinterpret_cast<VkDescriptorSet_T*>(h)->device;
        case ObjType::PipelineLayout:
            return reinterpret_cast<VkPipelineLayout_T*>(h)->device;
        case ObjType::Pipeline:
            return reinterpret_cast<VkPipeline_T*>(h)->device;
        case ObjType::PipelineCache:
            return reinterpret_cast<VkPipelineCache_T*>(h)->device;
        case ObjType::CommandPool:
            return reinterpret_cast<VkCommandPool_T*>(h)->device;
        case ObjType::Fence: return reinterpret_cast<VkFence_T*>(h)->device;
        case ObjType::Semaphore:
            return reinterpret_cast<VkSemaphore_T*>(h)->device;
        case ObjType::Event: return reinterpret_cast<VkEvent_T*>(h)->device;
        case ObjType::QueryPool:
            return reinterpret_cast<VkQueryPool_T*>(h)->device;
        case ObjType::PrivateDataSlot:
            return reinterpret_cast<VkPrivateDataSlot_T*>(h)->device;
        default:
            return nullptr;
    }
}

ObjHeader* resolve_private_data_object(VkDevice_T* d, VkObjectType type,
                                       uint64_t handle, const char* who) {
    ObjType expected = ObjType::Instance;
    if (!object_type_to_objtype(type, &expected)) {
        ICD_ERROR("%s: unsupported objectType %d", who,
                  static_cast<int>(type));
        return nullptr;
    }
    if (handle == 0) {
        ICD_ERROR("%s: null object handle", who);
        return nullptr;
    }
    ObjHeader* h =
        reinterpret_cast<ObjHeader*>(static_cast<uintptr_t>(handle));
    if (!is_obj(h, expected)) {
        ICD_ERROR("%s: object handle does not match objectType %d", who,
                  static_cast<int>(type));
        return nullptr;
    }
    if (obj_owner_device(h) != d) {
        ICD_ERROR("%s: object does not belong to this device", who);
        return nullptr;
    }
    return h;
}

}  // namespace aurora_icd

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreatePrivateDataSlot(
    VkDevice device, const VkPrivateDataSlotCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkPrivateDataSlot* pPrivateDataSlot) {
    if (pPrivateDataSlot) *pPrivateDataSlot = VK_NULL_HANDLE;
    if (!valid_device(device) || !pCreateInfo || !pPrivateDataSlot)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_PRIVATE_DATA_SLOT_CREATE_INFO) {
        ICD_ERROR("vkCreatePrivateDataSlot: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->pNext || pCreateInfo->flags != 0) {
        ICD_ERROR("vkCreatePrivateDataSlot: unsupported pNext or flags 0x%x",
                  static_cast<unsigned>(pCreateInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->private_data) {
        ICD_ERROR("vkCreatePrivateDataSlot: the privateData feature was not "
                  "enabled on this device");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (d->private_data_slot_count >= kMaxPrivateDataSlots) {
        ICD_ERROR("vkCreatePrivateDataSlot: device slot limit %u reached",
                  kMaxPrivateDataSlots);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    VkPrivateDataSlot_T* s =
        new_obj_alloc<VkPrivateDataSlot_T>(pAllocator);
    if (!s) return VK_ERROR_OUT_OF_HOST_MEMORY;
    s->h.type = ObjType::PrivateDataSlot;
    s->device = d;
    {
        std::lock_guard<std::mutex> lock(d->private_data_mutex);
        s->slot_id = d->next_private_data_slot_id++;
        ++d->private_data_slot_count;
    }
    *pPrivateDataSlot = reinterpret_cast<VkPrivateDataSlot>(s);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyPrivateDataSlot(
    VkDevice device, VkPrivateDataSlot privateDataSlot,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !privateDataSlot) return;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    VkPrivateDataSlot_T* s =
        reinterpret_cast<VkPrivateDataSlot_T*>(privateDataSlot);
    if (!is_obj(&s->h, ObjType::PrivateDataSlot) || s->device != d) {
        ICD_ERROR("vkDestroyPrivateDataSlot: invalid or foreign slot handle");
        return;
    }
    {
        std::lock_guard<std::mutex> lock(d->private_data_mutex);
        for (auto it = d->private_data_values.begin();
             it != d->private_data_values.end();) {
            if (it->first.second == s->slot_id)
                it = d->private_data_values.erase(it);
            else
                ++it;
        }
        if (d->private_data_slot_count > 0)
            --d->private_data_slot_count;
    }
    free_obj(s);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkSetPrivateData(
    VkDevice device, VkObjectType objectType, uint64_t objectHandle,
    VkPrivateDataSlot privateDataSlot, uint64_t data) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->private_data) {
        ICD_ERROR("vkSetPrivateData: the privateData feature was not enabled "
                  "on this device");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkPrivateDataSlot_T* s =
        reinterpret_cast<VkPrivateDataSlot_T*>(privateDataSlot);
    if (!is_obj(&s->h, ObjType::PrivateDataSlot) || s->device != d) {
        ICD_ERROR("vkSetPrivateData: invalid or foreign private data slot");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    ObjHeader* obj = resolve_private_data_object(d, objectType, objectHandle,
                                                 "vkSetPrivateData");
    if (!obj) return VK_ERROR_INITIALIZATION_FAILED;
    const std::pair<uint64_t, uint64_t> key(obj->object_id, s->slot_id);
    std::lock_guard<std::mutex> lock(d->private_data_mutex);
    if (data == 0) {
        d->private_data_values.erase(key);
        return VK_SUCCESS;
    }
    if (d->private_data_values.find(key) == d->private_data_values.end() &&
        d->private_data_values.size() >= kMaxPrivateDataEntries) {
        ICD_ERROR("vkSetPrivateData: device private-data storage limit %zu "
                  "reached", kMaxPrivateDataEntries);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    d->private_data_values[key] = data;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPrivateData(
    VkDevice device, VkObjectType objectType, uint64_t objectHandle,
    VkPrivateDataSlot privateDataSlot, uint64_t* pData) {
    if (pData) *pData = 0;
    if (!valid_device(device) || !pData) {
        if (!pData) ICD_ERROR("vkGetPrivateData: pData is null");
        return;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->private_data) {
        ICD_ERROR("vkGetPrivateData: the privateData feature was not enabled "
                  "on this device");
        return;
    }
    VkPrivateDataSlot_T* s =
        reinterpret_cast<VkPrivateDataSlot_T*>(privateDataSlot);
    if (!is_obj(&s->h, ObjType::PrivateDataSlot) || s->device != d) {
        ICD_ERROR("vkGetPrivateData: invalid or foreign private data slot");
        return;
    }
    ObjHeader* obj = resolve_private_data_object(d, objectType, objectHandle,
                                                 "vkGetPrivateData");
    if (!obj) return;
    const std::pair<uint64_t, uint64_t> key(obj->object_id, s->slot_id);
    std::lock_guard<std::mutex> lock(d->private_data_mutex);
    const auto it = d->private_data_values.find(key);
    *pData = it == d->private_data_values.end() ? 0 : it->second;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp2(
    VkCommandBuffer commandBuffer, VkPipelineStageFlags2 stage,
    VkQueryPool queryPool, uint32_t query) {
    aurora::trace::Span trace_span(
        "vkCmdWriteTimestamp2",
        aurora::trace::Args()
            .u64("stage", static_cast<uint64_t>(stage))
            .u64("queryPool", reinterpret_cast<uintptr_t>(queryPool))
            .num("query", query));
    timestamp_command_common(commandBuffer, stage, queryPool, query, true,
                             "vkCmdWriteTimestamp2");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp2KHR(
    VkCommandBuffer commandBuffer, VkPipelineStageFlags2 stage,
    VkQueryPool queryPool, uint32_t query) {
    vkCmdWriteTimestamp2(commandBuffer, stage, queryPool, query);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetRasterizerDiscardEnable(
    VkCommandBuffer commandBuffer, VkBool32 rasterizerDiscardEnable) {
    if (!check_recording(commandBuffer, "vkCmdSetRasterizerDiscardEnable"))
        return;
    commandBuffer->active_rasterizer_discard =
        rasterizerDiscardEnable != VK_FALSE;
    commandBuffer->has_rasterizer_discard = true;
    commandBuffer->dyn_rasterizer_discard =
        rasterizerDiscardEnable != VK_FALSE;
    commandBuffer->dyn_has_rasterizer_discard = true;
}

static bool require_eds3_device(const VkCommandBuffer_T* cb, bool feature,
                                const char* feature_name, const char* what) {
    if (!cb->device ||
        !cb->device->enabled_extensions.count(
            "VK_EXT_extended_dynamic_state3")) {
        ICD_ERROR("%s: requires the VK_EXT_extended_dynamic_state3 extension "
                  "to be enabled", what);
        return false;
    }
    if (!feature) {
        ICD_ERROR("%s: requires the %s feature to be enabled", what,
                  feature_name);
        return false;
    }
    return true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthClampEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 depthClampEnable) {
    if (!check_recording(commandBuffer, "vkCmdSetDepthClampEnableEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(cb, cb->device &&
                                     cb->device->eds3_depth_clamp_enable,
                             "extendedDynamicState3DepthClampEnable",
                             "vkCmdSetDepthClampEnableEXT"))
        return;
    if (depthClampEnable != VK_FALSE &&
        (!cb->device || !cb->device->depth_clamp)) {
        ICD_ERROR("vkCmdSetDepthClampEnableEXT: depthClampEnable TRUE "
                  "requires the depthClamp feature to be enabled");
        return;
    }
    cb->dyn_depth_clamp = depthClampEnable != VK_FALSE;
    cb->dyn_has_depth_clamp = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthClampRangeEXT(
    VkCommandBuffer commandBuffer, VkDepthClampModeEXT depthClampMode,
    const VkDepthClampRangeEXT* pDepthClampRange) {
    if (!check_recording(commandBuffer, "vkCmdSetDepthClampRangeEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!cb->device ||
        !cb->device->enabled_extensions.count("VK_EXT_depth_clamp_control")) {
        ICD_ERROR("vkCmdSetDepthClampRangeEXT: requires the "
                  "VK_EXT_depth_clamp_control extension to be enabled");
        return;
    }
    if (!cb->device->depth_clamp_control) {
        ICD_ERROR("vkCmdSetDepthClampRangeEXT: requires the "
                  "depthClampControl feature to be enabled");
        return;
    }
    if (depthClampMode != VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT &&
        depthClampMode != VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT) {
        ICD_ERROR("vkCmdSetDepthClampRangeEXT: invalid depthClampMode %d",
                  static_cast<int>(depthClampMode));
        return;
    }
    VkDepthClampRangeEXT range{0.0f, 1.0f};
    if (depthClampMode == VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT) {
        if (!pDepthClampRange) {
            // VUID-vkCmdSetDepthClampRangeEXT-pDepthClampRange-09647.
            ICD_ERROR("vkCmdSetDepthClampRangeEXT: USER_DEFINED_RANGE_EXT "
                      "requires a non-null pDepthClampRange");
            return;
        }
        range = *pDepthClampRange;
        if (!validate_depth_clamp_range(cb->device, range,
                                        "vkCmdSetDepthClampRangeEXT"))
            return;
    } else if (pDepthClampRange) {
        // The implicit parameter VUID still requires a valid range struct
        // when a non-null pointer is supplied with the viewport-range mode.
        if (!validate_depth_clamp_range(cb->device, *pDepthClampRange,
                                        "vkCmdSetDepthClampRangeEXT"))
            return;
    }
    cb->dyn_depth_clamp_mode = depthClampMode;
    cb->dyn_depth_clamp_range = range;
    cb->dyn_has_depth_clamp_range = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthClipEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 depthClipEnable) {
    if (!check_recording(commandBuffer, "vkCmdSetDepthClipEnableEXT")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(cb,
                             cb->device && cb->device->eds3_depth_clip_enable,
                             "extendedDynamicState3DepthClipEnable",
                             "vkCmdSetDepthClipEnableEXT"))
        return;
    if (!cb->device ||
        !cb->device->enabled_extensions.count("VK_EXT_depth_clip_enable")) {
        ICD_ERROR("vkCmdSetDepthClipEnableEXT: requires the "
                  "VK_EXT_depth_clip_enable extension to be enabled");
        return;
    }
    if (!cb->device->depth_clip_enable) {
        ICD_ERROR("vkCmdSetDepthClipEnableEXT: requires the depthClipEnable "
                  "feature to be enabled");
        return;
    }
    if (depthClipEnable != VK_FALSE && depthClipEnable != VK_TRUE) {
        ICD_ERROR("vkCmdSetDepthClipEnableEXT: depthClipEnable must be a "
                  "boolean value");
        return;
    }
    cb->dyn_depth_clip_enable = depthClipEnable != VK_FALSE;
    cb->dyn_has_depth_clip_enable = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthClipNegativeOneToOneEXT(
    VkCommandBuffer commandBuffer, VkBool32 negativeOneToOne) {
    if (!check_recording(commandBuffer,
                         "vkCmdSetDepthClipNegativeOneToOneEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(
            cb,
            cb->device && cb->device->eds3_depth_clip_negative_one_to_one,
            "extendedDynamicState3DepthClipNegativeOneToOne",
            "vkCmdSetDepthClipNegativeOneToOneEXT"))
        return;
    if (!cb->device ||
        !cb->device->enabled_extensions.count("VK_EXT_depth_clip_control")) {
        ICD_ERROR("vkCmdSetDepthClipNegativeOneToOneEXT: requires the "
                  "VK_EXT_depth_clip_control extension to be enabled");
        return;
    }
    if (!cb->device->depth_clip_control) {
        ICD_ERROR("vkCmdSetDepthClipNegativeOneToOneEXT: requires the "
                  "depthClipControl feature to be enabled");
        return;
    }
    if (negativeOneToOne != VK_FALSE && negativeOneToOne != VK_TRUE) {
        ICD_ERROR("vkCmdSetDepthClipNegativeOneToOneEXT: negativeOneToOne "
                  "must be a boolean value");
        return;
    }
    cb->dyn_depth_clip_negative_one_to_one = negativeOneToOne != VK_FALSE;
    cb->dyn_has_depth_clip_negative_one_to_one = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDiscardRectangleEXT(
    VkCommandBuffer commandBuffer, uint32_t firstDiscardRectangle,
    uint32_t discardRectangleCount, const VkRect2D* pDiscardRectangles) {
    if (!check_recording(commandBuffer, "vkCmdSetDiscardRectangleEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!cb->device ||
        !cb->device->enabled_extensions.count(
            "VK_EXT_discard_rectangles")) {
        ICD_ERROR("vkCmdSetDiscardRectangleEXT: requires the "
                  "VK_EXT_discard_rectangles extension to be enabled");
        return;
    }
    if (discardRectangleCount == 0) {
        ICD_ERROR("vkCmdSetDiscardRectangleEXT: discardRectangleCount must "
                  "be greater than 0 "
                  "(VUID-vkCmdSetDiscardRectangleEXT-discardRectangleCount-"
                  "arraylength)");
        return;
    }
    if (!pDiscardRectangles) {
        ICD_ERROR("vkCmdSetDiscardRectangleEXT: pDiscardRectangles must not "
                  "be NULL (VUID-vkCmdSetDiscardRectangleEXT-"
                  "pDiscardRectangles-parameter)");
        return;
    }
    if (static_cast<uint64_t>(firstDiscardRectangle) +
            static_cast<uint64_t>(discardRectangleCount) >
        kMaxDiscardRectangles) {
        ICD_ERROR("vkCmdSetDiscardRectangleEXT: firstDiscardRectangle %u + "
                  "discardRectangleCount %u exceeds maxDiscardRectangles %u "
                  "(VUID-vkCmdSetDiscardRectangleEXT-firstDiscardRectangle-"
                  "00585)",
                  firstDiscardRectangle, discardRectangleCount,
                  kMaxDiscardRectangles);
        return;
    }
    for (uint32_t i = 0; i < discardRectangleCount; ++i) {
        const VkRect2D& r = pDiscardRectangles[i];
        if (r.offset.x < 0 || r.offset.y < 0) {
            ICD_ERROR("vkCmdSetDiscardRectangleEXT: rectangle %u offset "
                      "(%d,%d) must be non-negative "
                      "(VUID-vkCmdSetDiscardRectangleEXT-x-00587)",
                      firstDiscardRectangle + i, r.offset.x, r.offset.y);
            return;
        }
        const int64_t x_sum =
            static_cast<int64_t>(r.offset.x) +
            static_cast<int64_t>(r.extent.width);
        const int64_t y_sum =
            static_cast<int64_t>(r.offset.y) +
            static_cast<int64_t>(r.extent.height);
        if (x_sum > std::numeric_limits<int32_t>::max()) {
            ICD_ERROR("vkCmdSetDiscardRectangleEXT: rectangle %u offset.x + "
                      "extent.width overflows signed 32-bit "
                      "(VUID-vkCmdSetDiscardRectangleEXT-offset-00588)",
                      firstDiscardRectangle + i);
            return;
        }
        if (y_sum > std::numeric_limits<int32_t>::max()) {
            ICD_ERROR("vkCmdSetDiscardRectangleEXT: rectangle %u offset.y + "
                      "extent.height overflows signed 32-bit "
                      "(VUID-vkCmdSetDiscardRectangleEXT-offset-00589)",
                      firstDiscardRectangle + i);
            return;
        }
    }
    if (cb->dyn_discard_rectangles.size() < kMaxDiscardRectangles) {
        cb->dyn_discard_rectangles.resize(kMaxDiscardRectangles);
        cb->dyn_discard_rectangle_set.resize(kMaxDiscardRectangles, false);
    }
    for (uint32_t i = 0; i < discardRectangleCount; ++i) {
        const uint32_t slot = firstDiscardRectangle + i;
        cb->dyn_discard_rectangles[slot] = pDiscardRectangles[i];
        cb->dyn_discard_rectangle_set[slot] = true;
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDiscardRectangleEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 discardRectangleEnable) {
    if (!check_recording(commandBuffer,
                         "vkCmdSetDiscardRectangleEnableEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    const aurora_icd::ExtensionEntry* ext =
        find_device_extension("VK_EXT_discard_rectangles");
    if (!cb->device ||
        !cb->device->enabled_extensions.count(
            "VK_EXT_discard_rectangles") ||
        !ext || ext->spec_version < 2) {
        ICD_ERROR("vkCmdSetDiscardRectangleEnableEXT: requires the "
                  "VK_EXT_discard_rectangles extension enabled at spec "
                  "version >= 2 (VUID-vkCmdSetDiscardRectangleEnableEXT-"
                  "specVersion-07851)");
        return;
    }
    if (discardRectangleEnable != VK_FALSE &&
        discardRectangleEnable != VK_TRUE) {
        ICD_ERROR("vkCmdSetDiscardRectangleEnableEXT: discardRectangleEnable "
                  "must be a boolean value");
        return;
    }
    cb->dyn_discard_rectangle_enable =
        discardRectangleEnable == VK_TRUE ? VK_TRUE : VK_FALSE;
    cb->dyn_has_discard_rectangle_enable = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDiscardRectangleModeEXT(
    VkCommandBuffer commandBuffer,
    VkDiscardRectangleModeEXT discardRectangleMode) {
    if (!check_recording(commandBuffer, "vkCmdSetDiscardRectangleModeEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    const aurora_icd::ExtensionEntry* ext =
        find_device_extension("VK_EXT_discard_rectangles");
    if (!cb->device ||
        !cb->device->enabled_extensions.count(
            "VK_EXT_discard_rectangles") ||
        !ext || ext->spec_version < 2) {
        ICD_ERROR("vkCmdSetDiscardRectangleModeEXT: requires the "
                  "VK_EXT_discard_rectangles extension enabled at spec "
                  "version >= 2 (VUID-vkCmdSetDiscardRectangleModeEXT-"
                  "specVersion-07852)");
        return;
    }
    if (discardRectangleMode != VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT &&
        discardRectangleMode != VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT) {
        ICD_ERROR("vkCmdSetDiscardRectangleModeEXT: invalid mode %d "
                  "(VUID-vkCmdSetDiscardRectangleModeEXT-"
                  "discardRectangleMode-parameter)",
                  static_cast<int>(discardRectangleMode));
        return;
    }
    cb->dyn_discard_rectangle_mode = discardRectangleMode;
    cb->dyn_has_discard_rectangle_mode = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetPolygonModeEXT(
    VkCommandBuffer commandBuffer, VkPolygonMode polygonMode) {
    if (!check_recording(commandBuffer, "vkCmdSetPolygonModeEXT")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(cb, cb->device && cb->device->eds3_polygon_mode,
                             "extendedDynamicState3PolygonMode",
                             "vkCmdSetPolygonModeEXT"))
        return;
    if (polygonMode != VK_POLYGON_MODE_FILL &&
        polygonMode != VK_POLYGON_MODE_LINE &&
        polygonMode != VK_POLYGON_MODE_POINT) {
        ICD_ERROR("vkCmdSetPolygonModeEXT: invalid polygon mode %d",
                  static_cast<int>(polygonMode));
        return;
    }
    if (polygonMode != VK_POLYGON_MODE_FILL &&
        (!cb->device || !cb->device->fill_mode_non_solid)) {
        ICD_ERROR("vkCmdSetPolygonModeEXT: non-fill polygon mode requires the "
                  "fillModeNonSolid feature to be enabled");
        return;
    }
    cb->dyn_polygon_mode = polygonMode;
    cb->dyn_has_polygon_mode = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetLogicOpEXT(
    VkCommandBuffer commandBuffer, VkLogicOp logicOp) {
    if (!check_recording(commandBuffer, "vkCmdSetLogicOpEXT")) return;
    if (!commandBuffer->device ||
        !commandBuffer->device->extended_dynamic_state2_logic_op) {
        ICD_ERROR("vkCmdSetLogicOpEXT: requires the "
                  "extendedDynamicState2LogicOp feature and "
                  "VK_EXT_extended_dynamic_state2 extension to be enabled");
        return;
    }
    if (logicOp < VK_LOGIC_OP_CLEAR || logicOp > VK_LOGIC_OP_SET) {
        ICD_ERROR("vkCmdSetLogicOpEXT: invalid logic op %d",
                  static_cast<int>(logicOp));
        return;
    }
    commandBuffer->dyn_logic_op = logicOp;
    commandBuffer->dyn_has_logic_op = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetLogicOpEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 logicOpEnable) {
    if (!check_recording(commandBuffer, "vkCmdSetLogicOpEnableEXT")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(cb,
                             cb->device && cb->device->eds3_logic_op_enable,
                             "extendedDynamicState3LogicOpEnable",
                             "vkCmdSetLogicOpEnableEXT"))
        return;
    if (logicOpEnable != VK_FALSE &&
        (!cb->device || !cb->device->logic_op)) {
        ICD_ERROR("vkCmdSetLogicOpEnableEXT: logicOpEnable TRUE requires the "
                  "logicOp feature to be enabled");
        return;
    }
    cb->dyn_logic_op_enable = logicOpEnable != VK_FALSE;
    cb->dyn_has_logic_op_enable = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetSampleMaskEXT(
    VkCommandBuffer commandBuffer, VkSampleCountFlagBits samples,
    const VkSampleMask* pSampleMask) {
    if (!check_recording(commandBuffer, "vkCmdSetSampleMaskEXT")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(cb, cb->device && cb->device->eds3_sample_mask,
                             "extendedDynamicState3SampleMask",
                             "vkCmdSetSampleMaskEXT"))
        return;
    if (samples != VK_SAMPLE_COUNT_1_BIT &&
        samples != VK_SAMPLE_COUNT_4_BIT &&
        samples != VK_SAMPLE_COUNT_8_BIT) {
        ICD_ERROR("vkCmdSetSampleMaskEXT: samples %d is outside the 1x/4x/8x "
                  "subset", static_cast<int>(samples));
        return;
    }
    if (!pSampleMask) {
        ICD_ERROR("vkCmdSetSampleMaskEXT: pSampleMask is null");
        return;
    }
    cb->dyn_sample_mask = pSampleMask[0];
    cb->dyn_sample_mask_samples = samples;
    cb->dyn_has_sample_mask = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetAlphaToCoverageEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 alphaToCoverageEnable) {
    if (!check_recording(commandBuffer,
                         "vkCmdSetAlphaToCoverageEnableEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(
            cb, cb->device && cb->device->eds3_alpha_to_coverage_enable,
            "extendedDynamicState3AlphaToCoverageEnable",
            "vkCmdSetAlphaToCoverageEnableEXT"))
        return;
    cb->dyn_alpha_to_coverage = alphaToCoverageEnable != VK_FALSE;
    cb->dyn_has_alpha_to_coverage = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetAlphaToOneEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 alphaToOneEnable) {
    if (!check_recording(commandBuffer, "vkCmdSetAlphaToOneEnableEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(cb, cb->device &&
                                     cb->device->eds3_alpha_to_one_enable,
                             "extendedDynamicState3AlphaToOneEnable",
                             "vkCmdSetAlphaToOneEnableEXT"))
        return;
    cb->dyn_alpha_to_one = alphaToOneEnable != VK_FALSE;
    cb->dyn_has_alpha_to_one = true;
}

static bool color_blend_array_bounds(uint32_t firstAttachment,
                                     uint32_t attachmentCount, const void* p,
                                     const char* what) {
    if (firstAttachment >= 4u ||
        attachmentCount > 4u - firstAttachment) {
        ICD_ERROR("%s: attachment range [%u, +%u) is outside the 0..3 "
                  "maxColorAttachments domain", what, firstAttachment,
                  attachmentCount);
        return false;
    }
    if (attachmentCount != 0 && !p) {
        ICD_ERROR("%s: state array is null", what);
        return false;
    }
    return true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetColorBlendEnableEXT(
    VkCommandBuffer commandBuffer, uint32_t firstAttachment,
    uint32_t attachmentCount, const VkBool32* pColorBlendEnables) {
    if (!check_recording(commandBuffer, "vkCmdSetColorBlendEnableEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(cb,
                             cb->device && cb->device->eds3_color_blend_enable,
                             "extendedDynamicState3ColorBlendEnable",
                             "vkCmdSetColorBlendEnableEXT"))
        return;
    if (!color_blend_array_bounds(firstAttachment, attachmentCount,
                                  pColorBlendEnables,
                                  "vkCmdSetColorBlendEnableEXT"))
        return;
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        cb->dyn_color_blend_enables[firstAttachment + i] =
            pColorBlendEnables[i] != VK_FALSE;
        cb->dyn_color_blend_enable_set[firstAttachment + i] = true;
    }
    if (attachmentCount != 0) cb->dyn_has_color_blend_enable = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetColorBlendEquationEXT(
    VkCommandBuffer commandBuffer, uint32_t firstAttachment,
    uint32_t attachmentCount,
    const VkColorBlendEquationEXT* pColorBlendEquations) {
    if (!check_recording(commandBuffer, "vkCmdSetColorBlendEquationEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(
            cb, cb->device && cb->device->eds3_color_blend_equation,
            "extendedDynamicState3ColorBlendEquation",
            "vkCmdSetColorBlendEquationEXT"))
        return;
    if (!color_blend_array_bounds(firstAttachment, attachmentCount,
                                  pColorBlendEquations,
                                  "vkCmdSetColorBlendEquationEXT"))
        return;
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        const VkColorBlendEquationEXT& eq = pColorBlendEquations[i];
        if (!valid_blend_factor(eq.srcColorBlendFactor) ||
            !valid_blend_factor(eq.dstColorBlendFactor) ||
            !valid_blend_factor(eq.srcAlphaBlendFactor) ||
            !valid_blend_factor(eq.dstAlphaBlendFactor) ||
            !valid_blend_op(eq.colorBlendOp) ||
            !valid_blend_op(eq.alphaBlendOp)) {
            ICD_ERROR("vkCmdSetColorBlendEquationEXT: attachment %u has an "
                      "invalid blend factor/op enum",
                      firstAttachment + i);
            return;
        }
        const bool dual =
            dual_source_blend_factor(eq.srcColorBlendFactor) ||
            dual_source_blend_factor(eq.dstColorBlendFactor) ||
            dual_source_blend_factor(eq.srcAlphaBlendFactor) ||
            dual_source_blend_factor(eq.dstAlphaBlendFactor);
        if (dual) {
            if (!cb->device || !cb->device->dual_src_blend) {
                ICD_ERROR("vkCmdSetColorBlendEquationEXT: dual-source blend "
                          "factors require the dualSrcBlend feature");
                return;
            }
            if (firstAttachment + i != 0) {
                ICD_ERROR("vkCmdSetColorBlendEquationEXT: dual-source blend "
                          "factors are only valid on attachment 0");
                return;
            }
        }
    }
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        cb->dyn_color_blend_equations[firstAttachment + i] =
            pColorBlendEquations[i];
        cb->dyn_color_blend_equation_set[firstAttachment + i] = true;
    }
    if (attachmentCount != 0) cb->dyn_has_color_blend_equation = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetColorWriteMaskEXT(
    VkCommandBuffer commandBuffer, uint32_t firstAttachment,
    uint32_t attachmentCount, const VkColorComponentFlags* pColorWriteMasks) {
    if (!check_recording(commandBuffer, "vkCmdSetColorWriteMaskEXT")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(cb,
                             cb->device && cb->device->eds3_color_write_mask,
                             "extendedDynamicState3ColorWriteMask",
                             "vkCmdSetColorWriteMaskEXT"))
        return;
    if (!color_blend_array_bounds(firstAttachment, attachmentCount,
                                  pColorWriteMasks,
                                  "vkCmdSetColorWriteMaskEXT"))
        return;
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        if ((pColorWriteMasks[i] & ~0xFu) != 0) {
            ICD_ERROR("vkCmdSetColorWriteMaskEXT: attachment %u mask 0x%x "
                      "has bits outside R/G/B/A", firstAttachment + i,
                      static_cast<unsigned>(pColorWriteMasks[i]));
            return;
        }
    }
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        cb->dyn_color_write_masks[firstAttachment + i] =
            pColorWriteMasks[i];
        cb->dyn_color_write_mask_set[firstAttachment + i] = true;
    }
    if (attachmentCount != 0) cb->dyn_has_color_write_mask = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetColorWriteEnableEXT(
    VkCommandBuffer commandBuffer, uint32_t attachmentCount,
    const VkBool32* pColorWriteEnables) {
    if (!check_recording(commandBuffer, "vkCmdSetColorWriteEnableEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!cb->device ||
        !cb->device->enabled_extensions.count("VK_EXT_color_write_enable")) {
        ICD_ERROR("vkCmdSetColorWriteEnableEXT: requires the "
                  "VK_EXT_color_write_enable extension to be enabled");
        return;
    }
    if (!cb->device->color_write_enable) {
        ICD_ERROR("vkCmdSetColorWriteEnableEXT: requires the colorWriteEnable "
                  "feature to be enabled");
        return;
    }
    if (attachmentCount > 4u) {
        ICD_ERROR("vkCmdSetColorWriteEnableEXT: attachmentCount %u exceeds "
                  "maxColorAttachments 4", attachmentCount);
        return;
    }
    if (attachmentCount != 0 && !pColorWriteEnables) {
        ICD_ERROR("vkCmdSetColorWriteEnableEXT: pColorWriteEnables is null");
        return;
    }
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        cb->dyn_color_write_enables[i] =
            pColorWriteEnables[i] != VK_FALSE;
        cb->dyn_color_write_enable_set[i] = true;
    }
    if (attachmentCount != 0) cb->dyn_has_color_write_enable = true;
}

// Unsupported EDS3 feature commands are present so applications/pNext
// probes fail loudly without silently accepting unimplemented state.  Their
// feature bits are advertised VK_FALSE and pipeline creation rejects the
// corresponding dynamic states as well.
#define AURORA_EDS3_UNSUPPORTED(NAME, SIG, ARGS, DESC)                    \
    extern "C" VKAPI_ATTR void VKAPI_CALL NAME SIG {                      \
        if (!check_recording(commandBuffer, #NAME)) return;               \
        (void)commandBuffer;                                              \
        ICD_ERROR("%s: " DESC " is not supported by the bounded EDS3 "    \
                  "subset", #NAME);                                       \
    }
AURORA_EDS3_UNSUPPORTED(vkCmdSetRasterizationSamplesEXT,
                        (VkCommandBuffer commandBuffer,
                         VkSampleCountFlagBits rasterizationSamples),
                        (rasterizationSamples),
                        "dynamic rasterizationSamples")
AURORA_EDS3_UNSUPPORTED(vkCmdSetTessellationDomainOriginEXT,
                        (VkCommandBuffer commandBuffer,
                         VkTessellationDomainOrigin domainOrigin),
                        (domainOrigin), "dynamic tessellation domain origin")
AURORA_EDS3_UNSUPPORTED(vkCmdSetRasterizationStreamEXT,
                        (VkCommandBuffer commandBuffer,
                         uint32_t rasterizationStream),
                        (rasterizationStream),
                        "dynamic rasterizationStream (transform feedback)")
AURORA_EDS3_UNSUPPORTED(vkCmdSetConservativeRasterizationModeEXT,
                        (VkCommandBuffer commandBuffer,
                         VkConservativeRasterizationModeEXT mode),
                        (mode), "dynamic conservative rasterization mode")
AURORA_EDS3_UNSUPPORTED(vkCmdSetExtraPrimitiveOverestimationSizeEXT,
                        (VkCommandBuffer commandBuffer, float size),
                        (size),
                        "dynamic extra primitive overestimation size")
AURORA_EDS3_UNSUPPORTED(vkCmdSetSampleLocationsEnableEXT,
                        (VkCommandBuffer commandBuffer, VkBool32 enable),
                        (enable), "dynamic sample locations enable")
AURORA_EDS3_UNSUPPORTED(vkCmdSetColorBlendAdvancedEXT,
                        (VkCommandBuffer commandBuffer,
                         uint32_t firstAttachment, uint32_t attachmentCount,
                         const VkColorBlendAdvancedEXT* pColorBlendAdvanced),
                        (firstAttachment, attachmentCount,
                         pColorBlendAdvanced),
                        "dynamic advanced color blend")
AURORA_EDS3_UNSUPPORTED(vkCmdSetLineRasterizationModeEXT,
                        (VkCommandBuffer commandBuffer,
                         VkLineRasterizationModeEXT mode),
                        (mode), "dynamic line rasterization mode")
AURORA_EDS3_UNSUPPORTED(vkCmdSetLineStippleEnableEXT,
                        (VkCommandBuffer commandBuffer, VkBool32 enable),
                        (enable), "dynamic line stipple enable")
#undef AURORA_EDS3_UNSUPPORTED

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetVertexInputEXT(
    VkCommandBuffer commandBuffer, uint32_t vertexBindingDescriptionCount,
    const VkVertexInputBindingDescription2EXT* pVertexBindingDescriptions,
    uint32_t vertexAttributeDescriptionCount,
    const VkVertexInputAttributeDescription2EXT* pVertexAttributeDescriptions) {
    if (!check_recording(commandBuffer, "vkCmdSetVertexInputEXT")) return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!cb->device ||
        !cb->device->enabled_extensions.count(
            "VK_EXT_vertex_input_dynamic_state")) {
        ICD_ERROR("vkCmdSetVertexInputEXT: requires the "
                  "VK_EXT_vertex_input_dynamic_state extension to be enabled");
        return;
    }
    if (!cb->device->vertex_input_dynamic_state) {
        ICD_ERROR("vkCmdSetVertexInputEXT: requires the "
                  "vertexInputDynamicState feature to be enabled");
        return;
    }
    if (vertexBindingDescriptionCount > kMaxVertexInputBindings) {
        ICD_ERROR("vkCmdSetVertexInputEXT: vertexBindingDescriptionCount %u "
                  "exceeds maxVertexInputBindings %u",
                  vertexBindingDescriptionCount, kMaxVertexInputBindings);
        return;
    }
    if (vertexBindingDescriptionCount && !pVertexBindingDescriptions) {
        ICD_ERROR("vkCmdSetVertexInputEXT: pVertexBindingDescriptions is null");
        return;
    }
    if (vertexAttributeDescriptionCount > 16u) {
        ICD_ERROR("vkCmdSetVertexInputEXT: vertexAttributeDescriptionCount "
                  "%u exceeds maxVertexInputAttributes 16",
                  vertexAttributeDescriptionCount);
        return;
    }
    if (vertexAttributeDescriptionCount && !pVertexAttributeDescriptions) {
        ICD_ERROR(
            "vkCmdSetVertexInputEXT: pVertexAttributeDescriptions is null");
        return;
    }
    // Validate the complete argument set before mutating the command buffer
    // so an invalid call is atomic and preserves the previous dynamic state.
    std::vector<VkVertexInputBindingDescription> bindings;
    std::map<uint32_t, uint32_t> divisors;
    std::set<uint32_t> binding_ids;
    bindings.reserve(vertexBindingDescriptionCount);
    for (uint32_t i = 0; i < vertexBindingDescriptionCount; ++i) {
        const VkVertexInputBindingDescription2EXT& bd =
            pVertexBindingDescriptions[i];
        if (bd.sType !=
                VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT ||
            bd.pNext != nullptr) {
            ICD_ERROR("vkCmdSetVertexInputEXT: binding %u has invalid sType "
                      "or non-null pNext", i);
            return;
        }
        if (bd.binding >= kMaxVertexInputBindings) {
            ICD_ERROR("vkCmdSetVertexInputEXT: binding %u exceeds "
                      "maxVertexInputBindings %u", bd.binding,
                      kMaxVertexInputBindings);
            return;
        }
        if (!binding_ids.insert(bd.binding).second) {
            ICD_ERROR("vkCmdSetVertexInputEXT: duplicate binding %u",
                      bd.binding);
            return;
        }
        if (bd.inputRate != VK_VERTEX_INPUT_RATE_VERTEX &&
            bd.inputRate != VK_VERTEX_INPUT_RATE_INSTANCE) {
            ICD_ERROR("vkCmdSetVertexInputEXT: binding %u has invalid "
                      "inputRate %d", bd.binding,
                      static_cast<int>(bd.inputRate));
            return;
        }
        if (bd.stride > 2048u ||
            (bd.stride == 0 &&
             bd.inputRate != VK_VERTEX_INPUT_RATE_INSTANCE &&
             !(cb->device && cb->device->legacy_vertex_attributes))) {
            ICD_ERROR("vkCmdSetVertexInputEXT: binding %u must have VERTEX "
                      "rate with stride 1..2048 (or 0 with "
                      "legacyVertexAttributes) or INSTANCE rate with stride "
                      "0..2048 (got stride %u)", bd.binding, bd.stride);
            return;
        }
        if (bd.divisor > kMaxVertexAttribDivisor) {
            ICD_ERROR("vkCmdSetVertexInputEXT: binding %u divisor %u "
                      "exceeds maxVertexAttribDivisor %u", bd.binding,
                      bd.divisor, kMaxVertexAttribDivisor);
            return;
        }
        if (bd.divisor != 1u &&
            bd.inputRate != VK_VERTEX_INPUT_RATE_INSTANCE) {
            ICD_ERROR("vkCmdSetVertexInputEXT: binding %u divisor %u "
                      "requires VK_VERTEX_INPUT_RATE_INSTANCE", bd.binding,
                      bd.divisor);
            return;
        }
        if (bd.divisor != 1u && !cb->device->vertex_attribute_divisor) {
            ICD_ERROR("vkCmdSetVertexInputEXT: binding %u divisor %u "
                      "requires the vertexAttributeInstanceRateDivisor "
                      "feature", bd.binding, bd.divisor);
            return;
        }
        if (bd.divisor == 0u &&
            !cb->device->vertex_attribute_zero_divisor) {
            ICD_ERROR("vkCmdSetVertexInputEXT: binding %u divisor 0 "
                      "requires the vertexAttributeInstanceRateZeroDivisor "
                      "feature", bd.binding);
            return;
        }
        bindings.push_back(VkVertexInputBindingDescription{
            bd.binding, bd.stride, bd.inputRate});
        divisors[bd.binding] =
            bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE ? bd.divisor : 0u;
    }
    std::vector<VkVertexInputAttributeDescription> attributes;
    std::set<uint32_t> locations;
    attributes.reserve(vertexAttributeDescriptionCount);
    for (uint32_t i = 0; i < vertexAttributeDescriptionCount; ++i) {
        const VkVertexInputAttributeDescription2EXT& ad =
            pVertexAttributeDescriptions[i];
        if (ad.sType !=
                VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT ||
            ad.pNext != nullptr) {
            ICD_ERROR("vkCmdSetVertexInputEXT: attribute %u has invalid "
                      "sType or non-null pNext", i);
            return;
        }
        if (ad.location >= 16u) {
            ICD_ERROR("vkCmdSetVertexInputEXT: attribute location %u is "
                      "outside the 0..15 subset", ad.location);
            return;
        }
        if (!locations.insert(ad.location).second) {
            ICD_ERROR("vkCmdSetVertexInputEXT: duplicate vertex attribute "
                      "location %u", ad.location);
            return;
        }
        if (binding_ids.find(ad.binding) == binding_ids.end()) {
            ICD_ERROR("vkCmdSetVertexInputEXT: attribute location %u refers "
                      "to missing dynamic binding %u", ad.location, ad.binding);
            return;
        }
        if (vertex_format_components(ad.format) == 0) {
            ICD_ERROR("vkCmdSetVertexInputEXT: attribute location %u format "
                      "%d is not supported (32-bit float/uint/sint vertex "
                      "formats only)", ad.location,
                      static_cast<int>(ad.format));
            return;
        }
        if (ad.offset > 2047u) {
            ICD_ERROR("vkCmdSetVertexInputEXT: attribute location %u offset "
                      "%u exceeds maxVertexInputAttributeOffset 2047",
                      ad.location, ad.offset);
            return;
        }
        attributes.push_back(VkVertexInputAttributeDescription{
            ad.location, ad.binding, ad.format, ad.offset});
    }
    cb->dyn_vertex_bindings = std::move(bindings);
    cb->dyn_vertex_attributes = std::move(attributes);
    cb->dyn_vertex_divisors = std::move(divisors);
    cb->dyn_has_vertex_input = true;
}

// VK_EXT_extended_dynamic_state / VK_EXT_extended_dynamic_state2 entry point
// aliases.  Vulkan 1.3 keeps the core spellings; the extension spellings are
// the same bounded setters.
extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetCullModeEXT(VkCommandBuffer commandBuffer, VkCullModeFlags cullMode) {
    vkCmdSetCullMode(commandBuffer, cullMode);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdSetFrontFaceEXT(VkCommandBuffer commandBuffer, VkFrontFace frontFace) {
    vkCmdSetFrontFace(commandBuffer, frontFace);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetPrimitiveTopologyEXT(
    VkCommandBuffer commandBuffer, VkPrimitiveTopology primitiveTopology) {
    vkCmdSetPrimitiveTopology(commandBuffer, primitiveTopology);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetViewportWithCountEXT(
    VkCommandBuffer commandBuffer, uint32_t viewportCount,
    const VkViewport* pViewports) {
    vkCmdSetViewportWithCount(commandBuffer, viewportCount, pViewports);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetScissorWithCountEXT(
    VkCommandBuffer commandBuffer, uint32_t scissorCount,
    const VkRect2D* pScissors) {
    vkCmdSetScissorWithCount(commandBuffer, scissorCount, pScissors);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindVertexBuffers2EXT(
    VkCommandBuffer commandBuffer, uint32_t firstBinding,
    uint32_t bindingCount, const VkBuffer* pBuffers,
    const VkDeviceSize* pOffsets, const VkDeviceSize* pSizes,
    const VkDeviceSize* pStrides) {
    vkCmdBindVertexBuffers2(commandBuffer, firstBinding, bindingCount,
                            pBuffers, pOffsets, pSizes, pStrides);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthTestEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 depthTestEnable) {
    vkCmdSetDepthTestEnable(commandBuffer, depthTestEnable);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthWriteEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 depthWriteEnable) {
    vkCmdSetDepthWriteEnable(commandBuffer, depthWriteEnable);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthCompareOpEXT(
    VkCommandBuffer commandBuffer, VkCompareOp depthCompareOp) {
    vkCmdSetDepthCompareOp(commandBuffer, depthCompareOp);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthBoundsTestEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 depthBoundsTestEnable) {
    vkCmdSetDepthBoundsTestEnable(commandBuffer, depthBoundsTestEnable);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetStencilTestEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 stencilTestEnable) {
    vkCmdSetStencilTestEnable(commandBuffer, stencilTestEnable);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetStencilOpEXT(
    VkCommandBuffer commandBuffer, VkStencilFaceFlags faceMask,
    VkStencilOp failOp, VkStencilOp passOp, VkStencilOp depthFailOp,
    VkCompareOp compareOp) {
    vkCmdSetStencilOp(commandBuffer, faceMask, failOp, passOp, depthFailOp,
                      compareOp);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetRasterizerDiscardEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 rasterizerDiscardEnable) {
    vkCmdSetRasterizerDiscardEnable(commandBuffer, rasterizerDiscardEnable);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDepthBiasEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 depthBiasEnable) {
    vkCmdSetDepthBiasEnable(commandBuffer, depthBiasEnable);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetPrimitiveRestartEnableEXT(
    VkCommandBuffer commandBuffer, VkBool32 primitiveRestartEnable) {
    vkCmdSetPrimitiveRestartEnable(commandBuffer, primitiveRestartEnable);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetPatchControlPointsEXT(
    VkCommandBuffer commandBuffer, uint32_t patchControlPoints) {
    if (!check_recording(commandBuffer, "vkCmdSetPatchControlPointsEXT"))
        return;
    ICD_ERROR("vkCmdSetPatchControlPointsEXT: patchControlPoints=%u requires "
              "tessellation stages, which are not supported",
              patchControlPoints);

}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetProvokingVertexModeEXT(
    VkCommandBuffer commandBuffer,
    VkProvokingVertexModeEXT provokingVertexMode) {
    if (!check_recording(commandBuffer,
                         "vkCmdSetProvokingVertexModeEXT"))
        return;
    if (provokingVertexMode !=
            VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT &&
        provokingVertexMode !=
            VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT) {
        ICD_ERROR("vkCmdSetProvokingVertexModeEXT: invalid mode %d",
                  static_cast<int>(provokingVertexMode));
        return;
    }
    VkCommandBuffer_T* cb = commandBuffer;
    if (!require_eds3_device(
            cb, cb->device && cb->device->eds3_provoking_vertex_mode,
            "extendedDynamicState3ProvokingVertexMode",
            "vkCmdSetProvokingVertexModeEXT"))
        return;
    if (provokingVertexMode ==
            VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT &&
        !cb->device->provoking_vertex_last) {
        ICD_ERROR("vkCmdSetProvokingVertexModeEXT: LAST_VERTEX mode "
                  "requires the provokingVertexLast feature to be enabled");
        return;
    }
    commandBuffer->dyn_provoking_vertex_mode = provokingVertexMode;
    commandBuffer->dyn_has_provoking_vertex_mode = true;
}

// ---------------------------------------------------------------------------
// Vulkan 1.1 promoted-extension KHR aliases
// ---------------------------------------------------------------------------
extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2KHR(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    vkGetPhysicalDeviceFeatures2(physicalDevice, pFeatures);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties2KHR(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceProperties2* pProperties) {
    vkGetPhysicalDeviceProperties2(physicalDevice, pProperties);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties2KHR(
    VkPhysicalDevice physicalDevice, VkFormat format,
    VkFormatProperties2* pProperties) {
    vkGetPhysicalDeviceFormatProperties2(physicalDevice, format, pProperties);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPhysicalDeviceImageFormatProperties2KHR(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceImageFormatInfo2* pImageFormatInfo,
    VkImageFormatProperties2* pImageFormatProperties) {
    return vkGetPhysicalDeviceImageFormatProperties2(
        physicalDevice, pImageFormatInfo, pImageFormatProperties);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceQueueFamilyProperties2KHR(
    VkPhysicalDevice physicalDevice, uint32_t* pCount,
    VkQueueFamilyProperties2* pProps) {
    vkGetPhysicalDeviceQueueFamilyProperties2(physicalDevice, pCount, pProps);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceMemoryProperties2KHR(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties2* pProps) {
    vkGetPhysicalDeviceMemoryProperties2(physicalDevice, pProps);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceGroupPeerMemoryFeaturesKHR(
    VkDevice device, uint32_t heapIndex, uint32_t localDeviceIndex,
    uint32_t remoteDeviceIndex, VkPeerMemoryFeatureFlags* pPeerMemoryFeatures) {
    vkGetDeviceGroupPeerMemoryFeatures(device, heapIndex, localDeviceIndex,
                                       remoteDeviceIndex,
                                       pPeerMemoryFeatures);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdSetDeviceMaskKHR(
    VkCommandBuffer commandBuffer, uint32_t deviceMask) {
    vkCmdSetDeviceMask(commandBuffer, deviceMask);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDispatchBaseKHR(
    VkCommandBuffer commandBuffer, uint32_t baseGroupX, uint32_t baseGroupY,
    uint32_t baseGroupZ, uint32_t groupCountX, uint32_t groupCountY,
    uint32_t groupCountZ) {
    vkCmdDispatchBase(commandBuffer, baseGroupX, baseGroupY, baseGroupZ,
                      groupCountX, groupCountY, groupCountZ);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory2KHR(
    VkDevice device, uint32_t bindInfoCount,
    const VkBindBufferMemoryInfo* pBindInfos) {
    return vkBindBufferMemory2(device, bindInfoCount, pBindInfos);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkBindImageMemory2KHR(
    VkDevice device, uint32_t bindInfoCount,
    const VkBindImageMemoryInfo* pBindInfos) {
    return vkBindImageMemory2(device, bindInfoCount, pBindInfos);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements2KHR(
    VkDevice device, const VkImageMemoryRequirementsInfo2* pInfo,
    VkMemoryRequirements2* pMemoryRequirements) {
    vkGetImageMemoryRequirements2(device, pInfo, pMemoryRequirements);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements2KHR(
    VkDevice device, const VkBufferMemoryRequirementsInfo2* pInfo,
    VkMemoryRequirements2* pMemoryRequirements) {
    vkGetBufferMemoryRequirements2(device, pInfo, pMemoryRequirements);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageSparseMemoryRequirements2KHR(
    VkDevice device, const VkImageSparseMemoryRequirementsInfo2* pInfo,
    uint32_t* pSparseMemoryRequirementCount,
    VkSparseImageMemoryRequirements2* pSparseMemoryRequirements) {
    vkGetImageSparseMemoryRequirements2(device, pInfo,
                                        pSparseMemoryRequirementCount,
                                        pSparseMemoryRequirements);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDescriptorSetLayoutSupportKHR(
    VkDevice device, const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    VkDescriptorSetLayoutSupport* pSupport) {
    vkGetDescriptorSetLayoutSupport(device, pCreateInfo, pSupport);
}


// Vulkan 1.3 promoted-extension aliases for maintenance4 and private data.
extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceBufferMemoryRequirementsKHR(
    VkDevice device, const VkDeviceBufferMemoryRequirements* pInfo,
    VkMemoryRequirements2* pMemoryRequirements) {
    vkGetDeviceBufferMemoryRequirements(device, pInfo, pMemoryRequirements);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceImageMemoryRequirementsKHR(
    VkDevice device, const VkDeviceImageMemoryRequirements* pInfo,
    VkMemoryRequirements2* pMemoryRequirements) {
    vkGetDeviceImageMemoryRequirements(device, pInfo, pMemoryRequirements);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetDeviceImageSparseMemoryRequirementsKHR(
    VkDevice device, const VkDeviceImageMemoryRequirements* pInfo,
    uint32_t* pSparseMemoryRequirementCount,
    VkSparseImageMemoryRequirements2* pSparseMemoryRequirements) {
    vkGetDeviceImageSparseMemoryRequirements(
        device, pInfo, pSparseMemoryRequirementCount,
        pSparseMemoryRequirements);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreatePrivateDataSlotEXT(
    VkDevice device, const VkPrivateDataSlotCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkPrivateDataSlot* pPrivateDataSlot) {
    return vkCreatePrivateDataSlot(device, pCreateInfo, pAllocator,
                                   pPrivateDataSlot);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyPrivateDataSlotEXT(
    VkDevice device, VkPrivateDataSlot privateDataSlot,
    const VkAllocationCallbacks* pAllocator) {
    vkDestroyPrivateDataSlot(device, privateDataSlot, pAllocator);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkSetPrivateDataEXT(
    VkDevice device, VkObjectType objectType, uint64_t objectHandle,
    VkPrivateDataSlot privateDataSlot, uint64_t data) {
    return vkSetPrivateData(device, objectType, objectHandle, privateDataSlot,
                            data);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPrivateDataEXT(
    VkDevice device, VkObjectType objectType, uint64_t objectHandle,
    VkPrivateDataSlot privateDataSlot, uint64_t* pData) {
    vkGetPrivateData(device, objectType, objectHandle, privateDataSlot, pData);
}
