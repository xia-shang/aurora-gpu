// Loader-facing ICD entry points: vk_icd* interface, public vkGetInstanceProcAddr,
// and diagnostic test hooks.  (split from the single-file icd.cpp; all other
// implementation lives in the icd_*.cpp modules; see icd_internal.hpp.)
#include "icd_internal.hpp"

// ---------------------------------------------------------------------------
// ICD interface
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t* pVersion) {
    if (!pVersion) return VK_ERROR_INITIALIZATION_FAILED;
    const uint32_t supported = 5;
    if (*pVersion > supported) *pVersion = supported;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (std::getenv("AURORA_ICD_TRACE"))
        std::fprintf(stderr,
                     "aurora-icd-trace: vk_icdGetInstanceProcAddr(%p, %s)\n",
                     static_cast<void*>(instance), pName ? pName : "(null)");
    if (!instance) return lookup_global_null(pName, effective_api_version());
    if (!valid_instance(instance)) {
        ICD_ERROR("vk_icdGetInstanceProcAddr called with an invalid instance");
        return nullptr;
    }
    return lookup_instance_with(reinterpret_cast<VkInstance_T*>(instance),
                                pName);
}

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetPhysicalDeviceProcAddr(VkInstance instance, const char* pName) {
    if (!valid_instance(instance)) return nullptr;
    return lookup_physical(reinterpret_cast<VkInstance_T*>(instance), pName);
}


// ---------------------------------------------------------------------------
// Public instance proc addr and the test hook
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (!instance) return lookup_global_null(pName, effective_api_version());
    if (!valid_instance(instance)) return nullptr;
    return lookup_instance_with(reinterpret_cast<VkInstance_T*>(instance),
                                pName);
}

extern "C" VKAPI_ATTR int aurora_icd_live_objects(void) {
    return g_live_objects.load();
}

// Non-Vulkan test-only inspection hook for the VkMemoryPriorityAllocateInfoEXT
// hint stored on a VkDeviceMemory allocation (not observable through the
// Vulkan API because it is an implementation hint).  The readback reflects
// the stored priority (0.5 when the allocate pNext structure was absent) and
// never changes allocator behavior.
extern "C" VKAPI_ATTR VkResult VKAPI_CALL
aurora_icd_test_get_memory_priority(VkDevice device, VkDeviceMemory memory,
                                    float* pPriority) {
    if (!valid_device(device) || !memory || !pPriority)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (!is_obj(&m->h, ObjType::DeviceMemory) || m->device != d)
        return VK_ERROR_INITIALIZATION_FAILED;
    *pPriority = m->priority;
    return VK_SUCCESS;
}

// Non-Vulkan test-only inspection hook.  Protected device memory is never
// visible through any Vulkan API (vkMapMemory/vkFlushMappedMemoryRanges/
// vkInvalidateMappedMemoryRanges all reject protected allocations).  Because
// this bounded hardware model has no protected swapchain/display path, the
// RefBackend-vs-RTL differential uses this explicit diagnostic entry point
// (guarded by AURORA_VK_TEST_PROTECTED_READBACK=1) to compare device-side
// protected compute/draw outputs between the two backends.
extern "C" VKAPI_ATTR VkResult VKAPI_CALL
aurora_icd_test_read_protected_memory(VkDevice device, VkDeviceMemory memory,
                                      VkDeviceSize offset, VkDeviceSize size,
                                      void* out) {
    const char* enable = std::getenv("AURORA_VK_TEST_PROTECTED_READBACK");
    if (!enable || std::strcmp(enable, "1") != 0) {
        ICD_ERROR("aurora_icd_test_read_protected_memory: test hook is "
                  "disabled (set AURORA_VK_TEST_PROTECTED_READBACK=1)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!valid_device(device) || !memory || !out)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (!is_obj(&m->h, ObjType::DeviceMemory) || m->device != d) {
        ICD_ERROR("aurora_icd_test_read_protected_memory: invalid memory "
                  "handle or wrong device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!m->protected_memory) {
        ICD_ERROR("aurora_icd_test_read_protected_memory: memory is not a "
                  "protected allocation");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (offset > m->size || size > m->size - offset) {
        ICD_ERROR("aurora_icd_test_read_protected_memory: range [%llu, +%llu) "
                  "is outside the %llu-byte allocation",
                  static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(size),
                  static_cast<unsigned long long>(m->size));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::string err;
    if (!d->memory.read(m->base + offset, out, static_cast<size_t>(size),
                        &err)) {
        ICD_ERROR("aurora_icd_test_read_protected_memory: %s", err.c_str());
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return VK_SUCCESS;
}
