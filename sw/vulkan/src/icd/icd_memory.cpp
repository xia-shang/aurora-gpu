// Device memory, buffers, and images.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"
#include <aurora/tex_formats.hpp>

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

namespace {

// Reserve live VkDeviceMemory bytes against the single 256 MiB UMA heap.
// The reservation is committed to the global budget before backing memory is
// allocated and rolled back on every failure path so failed vkAllocateMemory
// calls never change heapUsage.
bool reserve_device_memory(VkDeviceSize bytes, VkDevice_T* d) {
    if (bytes > kHeapSize) return false;
    const uint64_t add = static_cast<uint64_t>(bytes);
    uint64_t cur = g_device_memory_live_bytes.load(std::memory_order_relaxed);
    for (;;) {
        if (cur > kHeapSize - add) return false;
        if (g_device_memory_live_bytes.compare_exchange_weak(
                cur, cur + add, std::memory_order_relaxed)) {
            if (d) d->device_memory_live_bytes.fetch_add(
                add, std::memory_order_relaxed);
            return true;
        }
    }
}

void release_device_memory(VkDeviceSize bytes, VkDevice_T* d) {
    const uint64_t sub = static_cast<uint64_t>(bytes);
    if (d) d->device_memory_live_bytes.fetch_sub(sub, std::memory_order_relaxed);
    g_device_memory_live_bytes.fetch_sub(sub, std::memory_order_relaxed);
}

void clear_memory_mapping(VkDeviceMemory_T* m) {
    if (!m) return;
    m->mapped = false;
    m->mapped_offset = 0;
    m->mapped_size = 0;
    m->mapped_ptr = nullptr;
}

// VK_KHR_map_memory2 has no independent feature bits and this ICD does not
// advertise VK_EXT_map_memory_placed.  Therefore VkMemoryMapInfoKHR::pNext
// has no supported structure (in particular VkMemoryMapPlacedInfoEXT requires
// the unadvertised placed-memory extension/features), and every non-NULL
// pNext chain or non-zero map flag is rejected loudly.
bool validate_map_info_pnext(const void* pNext, const char* api) {
    if (!pNext) return true;
    const auto* s = reinterpret_cast<const VkBaseInStructure*>(pNext);
    if (s->sType == VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT) {
        ICD_ERROR("%s: VkMemoryMapPlacedInfoEXT requires "
                  "VK_EXT_map_memory_placed, which is not supported",
                  api);
    } else {
        ICD_ERROR("%s: unsupported VkMemoryMapInfoKHR pNext structure "
                  "sType %u",
                  api, static_cast<unsigned>(s->sType));
    }
    return false;
}

VkResult map_memory_impl(VkDevice_T* d, VkDeviceMemory_T* m,
                         VkDeviceSize offset, VkDeviceSize size,
                         VkMemoryMapFlags flags, const void* pNext,
                         void** ppData, const char* api) {
    // VK_MEMORY_MAP_PLACED_BIT_EXT is the only defined map flag and depends
    // on VK_EXT_map_memory_placed (not advertised).  All other bits are
    // invalid; reject both loudly instead of silently ignoring them.
    if (flags != 0) {
        ICD_ERROR("%s: unsupported memory map flags 0x%x "
                  "(VK_MEMORY_MAP_PLACED_BIT_EXT/VK_EXT_map_memory_placed "
                  "is not supported)",
                  api, static_cast<unsigned>(flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!validate_map_info_pnext(pNext, api))
        return VK_ERROR_FEATURE_NOT_PRESENT;
    if (!ppData) {
        ICD_ERROR("%s: ppData must not be null", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!m || !is_obj(&m->h, ObjType::DeviceMemory)) {
        ICD_ERROR("%s: invalid VkDeviceMemory handle", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (m->device != d) {
        ICD_ERROR("%s: device memory was not allocated by this device", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (m->protected_memory || !(m->memory_property_flags &
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
        ICD_ERROR("%s: device memory %s cannot be host mapped",
                  api,
                  m->protected_memory
                      ? "allocated from a protected memory type"
                      : "with a non-host-visible memory type");
        // Preserve the legacy vkMapMemory protected-memory contract that a
        // failed protected map clears the returned pointer.
        *ppData = nullptr;
        return VK_ERROR_MEMORY_MAP_FAILED;
    }
    if (m->mapped) {
        ICD_ERROR("%s: memory is already currently host mapped "
                  "(VUID-VkMemoryMapInfoKHR-memory-07958)",
                  api);
        return VK_ERROR_MEMORY_MAP_FAILED;
    }
    if (offset >= m->size) {
        ICD_ERROR("%s: offset %llu is not less than allocation size %llu "
                  "(VUID-VkMemoryMapInfoKHR-offset-07959)",
                  api, static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(m->size));
        return VK_ERROR_MEMORY_MAP_FAILED;
    }
    VkDeviceSize map_size = size;
    if (map_size == VK_WHOLE_SIZE) {
        map_size = m->size - offset;
    } else if (map_size == 0) {
        ICD_ERROR("%s: size must be greater than 0 or VK_WHOLE_SIZE "
                  "(VUID-VkMemoryMapInfoKHR-size-07960)",
                  api);
        return VK_ERROR_MEMORY_MAP_FAILED;
    } else if (map_size > m->size - offset) {
        ICD_ERROR("%s: size %llu exceeds allocation size %llu minus offset "
                  "%llu (VUID-VkMemoryMapInfoKHR-size-07961)",
                  api, static_cast<unsigned long long>(map_size),
                  static_cast<unsigned long long>(m->size),
                  static_cast<unsigned long long>(offset));
        return VK_ERROR_MEMORY_MAP_FAILED;
    }
    std::string err;
    void* p = d->memory.host_pointer(m->base + offset,
                                     static_cast<size_t>(map_size), &err);
    if (!p) {
        ICD_ERROR("%s: %s", api, err.c_str());
        return VK_ERROR_MEMORY_MAP_FAILED;
    }
    m->mapped = true;
    m->mapped_offset = offset;
    m->mapped_size = map_size;
    m->mapped_ptr = p;
    *ppData = p;
    return VK_SUCCESS;
}

VkResult unmap_memory_impl(VkDevice_T* d, VkDeviceMemory_T* m,
                           VkMemoryUnmapFlagsKHR flags, const void* pNext,
                           const char* api) {
    // VK_MEMORY_UNMAP_RESERVE_BIT_EXT requires
    // VK_MEMORY_MAP_PLACED_BIT_EXT/VK_EXT_map_memory_placed support, which
    // this ICD does not advertise.  pNext must be NULL.
    if (flags != 0) {
        ICD_ERROR("%s: unsupported memory unmap flags 0x%x "
                  "(VK_MEMORY_UNMAP_RESERVE_BIT_EXT requires "
                  "VK_EXT_map_memory_placed, which is not supported)",
                  api, static_cast<unsigned>(flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pNext) {
        ICD_ERROR("%s: VkMemoryUnmapInfoKHR pNext must be NULL "
                  "(VUID-VkMemoryUnmapInfoKHR-pNext-pNext)",
                  api);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!m || !is_obj(&m->h, ObjType::DeviceMemory)) {
        ICD_ERROR("%s: invalid VkDeviceMemory handle", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (m->device != d) {
        ICD_ERROR("%s: device memory was not allocated by this device", api);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!m->mapped) {
        ICD_ERROR("%s: memory is not currently host mapped "
                  "(VUID-VkMemoryUnmapInfoKHR-memory-07964)",
                  api);
        return VK_ERROR_MEMORY_MAP_FAILED;
    }
    clear_memory_mapping(m);
    return VK_SUCCESS;
}

}  // namespace

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* pAllocateInfo,
                 const VkAllocationCallbacks* pAllocator,
                 VkDeviceMemory* pMemory) {
    if (!valid_device(device) || !pAllocateInfo || !pMemory)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pAllocateInfo->sType != VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO) {
        ICD_ERROR("vkAllocateMemory: bad sType %u",
                  static_cast<unsigned>(pAllocateInfo->sType));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (pAllocateInfo->sType != VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO) {
        ICD_ERROR("vkAllocateMemory: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pAllocateInfo->memoryTypeIndex >= g_physical.memory.memoryTypeCount) {
        ICD_ERROR("vkAllocateMemory: memory type %u does not exist",
                  pAllocateInfo->memoryTypeIndex);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkMemoryType& mt =
        g_physical.memory.memoryTypes[pAllocateInfo->memoryTypeIndex];
    const bool protected_alloc =
        (mt.propertyFlags & VK_MEMORY_PROPERTY_PROTECTED_BIT) != 0;
    if (protected_alloc && !d->protected_memory) {
        ICD_ERROR("vkAllocateMemory: memory type %u has "
                  "VK_MEMORY_PROPERTY_PROTECTED_BIT but the Vulkan 1.1 "
                  "protectedMemory feature was not enabled on this device",
                  pAllocateInfo->memoryTypeIndex);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pAllocateInfo->allocationSize == 0) {
        ICD_ERROR("vkAllocateMemory: zero-sized allocation");
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }

    bool has_export = false;
    VkExternalMemoryHandleTypeFlags export_handle_types = 0;
    bool import_struct_seen = false;
    bool has_import = false;
    VkExternalMemoryHandleTypeFlagBits import_handle_type =
        static_cast<VkExternalMemoryHandleTypeFlagBits>(0);
    int import_fd = -1;
    bool has_dedicated = false;
    VkBuffer_T* dedicated_buffer = nullptr;
    VkImage_T* dedicated_image = nullptr;
    bool has_allocate_flags = false;
    bool has_memory_priority = false;
    // VK_EXT_memory_priority default when VkMemoryPriorityAllocateInfoEXT is
    // absent.  The hint is stored on the allocation; this single-heap UMA
    // device has no host-local heap or OS paging mechanism to evict against.
    float memory_priority = 0.5f;
    int chain_count = 0;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(
                 pAllocateInfo->pNext);
         s; s = s->pNext) {
        if (++chain_count > 64) {
            ICD_ERROR("vkAllocateMemory: malformed or cyclic pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        switch (s->sType) {
            case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO: {
                if (has_export) {
                    ICD_ERROR("vkAllocateMemory: duplicate "
                              "VkExportMemoryAllocateInfo");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (!d->external_memory) {
                    ICD_ERROR("vkAllocateMemory: VkExportMemoryAllocateInfo "
                              "requires Vulkan 1.1 or VK_KHR_external_memory");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const auto* e =
                    reinterpret_cast<const VkExportMemoryAllocateInfo*>(s);
                if (protected_alloc && e->handleTypes != 0) {
                    ICD_ERROR("vkAllocateMemory: protected device memory "
                              "cannot be exported through external memory "
                              "(it must never be visible to the host)");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (e->handleTypes != 0 &&
                    !external_handle_flags_supported(e->handleTypes)) {
                    ICD_ERROR("vkAllocateMemory: unsupported export handle "
                              "types 0x%x (only OPAQUE_FD is implemented)",
                              static_cast<unsigned>(e->handleTypes));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                has_export = true;
                export_handle_types = e->handleTypes;
                break;
            }
            case VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR: {
                if (import_struct_seen) {
                    ICD_ERROR("vkAllocateMemory: more than one "
                              "VkImportMemoryFdInfoKHR in the pNext chain");
                    return VK_ERROR_INVALID_EXTERNAL_HANDLE;
                }
                if (!d->external_memory) {
                    ICD_ERROR("vkAllocateMemory: VkImportMemoryFdInfoKHR "
                              "requires Vulkan 1.1 or VK_KHR_external_memory");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const auto* im =
                    reinterpret_cast<const VkImportMemoryFdInfoKHR*>(s);
                import_struct_seen = true;
                if (protected_alloc && im->handleType != 0) {
                    ICD_ERROR("vkAllocateMemory: protected device memory "
                              "cannot be imported through external memory "
                              "(it must never be visible to the host)");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (im->handleType != 0) {
                    if (!external_handle_type_supported(im->handleType)) {
                        ICD_ERROR("vkAllocateMemory: unsupported import "
                                  "handle type 0x%x (only OPAQUE_FD is "
                                  "implemented)",
                                  static_cast<unsigned>(im->handleType));
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    has_import = true;
                    import_handle_type = im->handleType;
                    import_fd = im->fd;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO: {
                if (!device_has_dedicated_allocation(d)) {
                    ICD_ERROR("vkAllocateMemory: "
                              "VkMemoryDedicatedAllocateInfo requires "
                              "Vulkan 1.1 or VK_KHR_dedicated_allocation");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (has_dedicated) {
                    ICD_ERROR("vkAllocateMemory: duplicate "
                              "VkMemoryDedicatedAllocateInfo");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const auto* ded =
                    reinterpret_cast<const VkMemoryDedicatedAllocateInfo*>(s);
                if (ded->image != VK_NULL_HANDLE &&
                    ded->buffer != VK_NULL_HANDLE) {
                    ICD_ERROR("vkAllocateMemory: VkMemoryDedicatedAllocateInfo "
                              "names both an image and a buffer");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (ded->image != VK_NULL_HANDLE) {
                    auto* img = reinterpret_cast<VkImage_T*>(ded->image);
                    if (!is_obj(&img->h, ObjType::Image) ||
                        img->device != d) {
                        ICD_ERROR("vkAllocateMemory: dedicated image handle is "
                                  "invalid or belongs to another device");
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    dedicated_image = img;
                }
                if (ded->buffer != VK_NULL_HANDLE) {
                    auto* buf = reinterpret_cast<VkBuffer_T*>(ded->buffer);
                    if (!is_obj(&buf->h, ObjType::Buffer) ||
                        buf->device != d) {
                        ICD_ERROR("vkAllocateMemory: dedicated buffer handle "
                                  "is invalid or belongs to another device");
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    dedicated_buffer = buf;
                }
                has_dedicated = true;
                break;
            }
            case VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: {
                if (has_allocate_flags) {
                    ICD_ERROR("vkAllocateMemory: duplicate "
                              "VkMemoryAllocateFlagsInfo");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (!device_has_device_group(d) &&
                    !d->buffer_device_address) {
                    ICD_ERROR("vkAllocateMemory: "
                              "VkMemoryAllocateFlagsInfo requires Vulkan 1.1, "
                              "VK_KHR_device_group or "
                              "VK_KHR_buffer_device_address");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const auto* fl =
                    reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(s);
                const VkMemoryAllocateFlags allowed =
                    VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT |
                    VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                if ((fl->flags & ~allowed) != 0) {
                    ICD_ERROR("vkAllocateMemory: unsupported "
                              "VkMemoryAllocateFlagsInfo flags 0x%x",
                              static_cast<unsigned>(fl->flags));
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if ((fl->flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT) != 0 &&
                    !d->buffer_device_address) {
                    ICD_ERROR("vkAllocateMemory: "
                              "VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT requires "
                              "the bufferDeviceAddress feature");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if ((fl->flags & VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT) != 0) {
                    if (!device_has_device_group(d)) {
                        ICD_ERROR("vkAllocateMemory: "
                                  "VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT requires "
                                  "Vulkan 1.1 or VK_KHR_device_group");
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    if (!valid_device_mask(fl->deviceMask)) {
                        ICD_ERROR("vkAllocateMemory: deviceMask 0x%x is "
                                  "invalid for the single-device group",
                                  fl->deviceMask);
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                }
                has_allocate_flags = true;
                break;
            }
            case VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT: {
                if (has_memory_priority) {
                    ICD_ERROR("vkAllocateMemory: duplicate "
                              "VkMemoryPriorityAllocateInfoEXT");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (!memory_priority_extension_enabled(d)) {
                    ICD_ERROR("vkAllocateMemory: "
                              "VkMemoryPriorityAllocateInfoEXT requires the "
                              "VK_EXT_memory_priority extension to be "
                              "enabled");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (!d->memory_priority) {
                    ICD_ERROR("vkAllocateMemory: "
                              "VkMemoryPriorityAllocateInfoEXT requires the "
                              "memoryPriority feature to be enabled");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const auto* p =
                    reinterpret_cast<const VkMemoryPriorityAllocateInfoEXT*>(s);
                if (!std::isfinite(p->priority) || p->priority < 0.0f ||
                    p->priority > 1.0f) {
                    ICD_ERROR("vkAllocateMemory: "
                              "VkMemoryPriorityAllocateInfoEXT priority=%f "
                              "must be between 0 and 1 inclusive "
                              "(VUID-VkMemoryPriorityAllocateInfoEXT-"
                              "priority-02602)",
                              static_cast<double>(p->priority));
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                has_memory_priority = true;
                memory_priority = p->priority;
                break;
            }
            default:
                ICD_ERROR("vkAllocateMemory: unsupported pNext structure "
                          "sType %u",
                          static_cast<unsigned>(s->sType));
                return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (has_dedicated && !has_import) {
        if (dedicated_buffer &&
            pAllocateInfo->allocationSize != dedicated_buffer->size) {
            ICD_ERROR("vkAllocateMemory: dedicated allocation size %llu does "
                      "not match buffer size %llu",
                      static_cast<unsigned long long>(
                          pAllocateInfo->allocationSize),
                      static_cast<unsigned long long>(
                          dedicated_buffer->size));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (dedicated_image &&
            pAllocateInfo->allocationSize != dedicated_image->size) {
            ICD_ERROR("vkAllocateMemory: dedicated allocation size %llu does "
                      "not match image size %llu",
                      static_cast<unsigned long long>(
                          pAllocateInfo->allocationSize),
                      static_cast<unsigned long long>(dedicated_image->size));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    if (pAllocateInfo->allocationSize > kMaxMemoryAllocationSize) {
        ICD_ERROR("vkAllocateMemory: allocationSize %llu exceeds "
                  "maxMemoryAllocationSize %llu",
                  static_cast<unsigned long long>(
                      pAllocateInfo->allocationSize),
                  static_cast<unsigned long long>(kMaxMemoryAllocationSize));
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    if (pAllocateInfo->allocationSize > kHeapSize) {
        ICD_ERROR("vkAllocateMemory: allocationSize %llu exceeds memory heap "
                  "size %llu",
                  static_cast<unsigned long long>(
                      pAllocateInfo->allocationSize),
                  static_cast<unsigned long long>(kHeapSize));
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    if (!has_import &&
        d->memory.live_bytes() + pAllocateInfo->allocationSize > kHeapSize) {
        ICD_ERROR("vkAllocateMemory: out of device memory (%llu + %llu > %llu)",
                  static_cast<unsigned long long>(d->memory.live_bytes()),
                  static_cast<unsigned long long>(pAllocateInfo->allocationSize),
                  static_cast<unsigned long long>(kHeapSize));
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    if (!reserve_device_memory(pAllocateInfo->allocationSize, d)) {
        ICD_ERROR("vkAllocateMemory: out of device memory (heap usage %llu + "
                  "%llu > %llu)",
                  static_cast<unsigned long long>(
                      g_device_memory_live_bytes.load(
                          std::memory_order_relaxed)),
                  static_cast<unsigned long long>(pAllocateInfo->allocationSize),
                  static_cast<unsigned long long>(kHeapSize));
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    std::string err;
    uint64_t base = 0;
    if (has_import) {
        base = d->memory.allocate_imported(
            import_fd, static_cast<size_t>(pAllocateInfo->allocationSize),
            4096, &err);
        if (!base) {
            ICD_ERROR("vkAllocateMemory: external memory import failed: %s",
                      err.c_str());
            release_device_memory(pAllocateInfo->allocationSize, d);
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
    } else if (has_export && export_handle_types != 0) {
        base = d->memory.allocate_shared(
            static_cast<size_t>(pAllocateInfo->allocationSize), 4096, &err);
        if (!base) {
            ICD_ERROR("vkAllocateMemory: %s", err.c_str());
            release_device_memory(pAllocateInfo->allocationSize, d);
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
    } else {
        base = d->memory.allocate(
            static_cast<size_t>(pAllocateInfo->allocationSize), 4096, &err,
            protected_alloc, false);
        if (!base) {
            ICD_ERROR("vkAllocateMemory: %s", err.c_str());
            release_device_memory(pAllocateInfo->allocationSize, d);
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
    }
    VkDeviceMemory_T* m = new_obj_alloc<VkDeviceMemory_T>(pAllocator);
    if (!m) {
        std::string release_err;
        d->memory.release(base, &release_err);
        release_device_memory(pAllocateInfo->allocationSize, d);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    m->h.type = ObjType::DeviceMemory;
    m->device = d;
    m->base = base;
    m->size = pAllocateInfo->allocationSize;
    m->imported = has_import;
    m->shared = has_import || (has_export && export_handle_types != 0);
    m->export_handle_types = has_export ? export_handle_types : 0;
    m->import_handle_type =
        has_import ? static_cast<VkExternalMemoryHandleTypeFlags>(
                         import_handle_type)
                   : 0;
    m->dedicated_buffer = dedicated_buffer;
    m->dedicated_image = dedicated_image;
    m->protected_memory = protected_alloc;
    m->priority = memory_priority;
    m->memory_property_flags = mt.propertyFlags;
    *pMemory = reinterpret_cast<VkDeviceMemory>(m);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkFreeMemory(VkDevice device, VkDeviceMemory memory,
             const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !memory) return;
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (!is_obj(&m->h, ObjType::DeviceMemory)) return;
    if (m->mapped) {
        ICD_WARN("vkFreeMemory: freeing memory while it is mapped");
        clear_memory_mapping(m);
    }
    std::string err;
    if (!m->device->memory.release(m->base, &err))
        ICD_ERROR("vkFreeMemory: %s", err.c_str());
    release_device_memory(m->size, m->device);
    free_obj(m);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkMapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
            VkDeviceSize size, VkMemoryMapFlags flags, void** ppData) {
    if (!valid_device(device)) {
        ICD_ERROR("vkMapMemory: invalid device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    return map_memory_impl(d, m, offset, size, flags, nullptr, ppData,
                           "vkMapMemory");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkUnmapMemory(VkDevice device,
                                                     VkDeviceMemory memory) {
    if (!valid_device(device)) {
        ICD_ERROR("vkUnmapMemory: invalid device");
        return;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    (void)unmap_memory_impl(d, m, 0, nullptr, "vkUnmapMemory");
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkMapMemory2KHR(
    VkDevice device, const VkMemoryMapInfoKHR* pMemoryMapInfo,
    void** ppData) {
    if (!valid_device(device)) {
        ICD_ERROR("vkMapMemory2KHR: invalid device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!map_memory2_extension_enabled(d)) {
        ICD_ERROR("vkMapMemory2KHR: requires the VK_KHR_map_memory2 "
                  "extension to be enabled");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!pMemoryMapInfo) {
        ICD_ERROR("vkMapMemory2KHR: pMemoryMapInfo must not be null");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pMemoryMapInfo->sType !=
        VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR) {
        ICD_ERROR("vkMapMemory2KHR: pMemoryMapInfo->sType must be "
                  "VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR "
                  "(VUID-VkMemoryMapInfoKHR-sType-sType)");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDeviceMemory_T* m =
        reinterpret_cast<VkDeviceMemory_T*>(pMemoryMapInfo->memory);
    return map_memory_impl(d, m, pMemoryMapInfo->offset,
                           pMemoryMapInfo->size, pMemoryMapInfo->flags,
                           pMemoryMapInfo->pNext, ppData,
                           "vkMapMemory2KHR");
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkUnmapMemory2KHR(
    VkDevice device, const VkMemoryUnmapInfoKHR* pMemoryUnmapInfo) {
    if (!valid_device(device)) {
        ICD_ERROR("vkUnmapMemory2KHR: invalid device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!map_memory2_extension_enabled(d)) {
        ICD_ERROR("vkUnmapMemory2KHR: requires the VK_KHR_map_memory2 "
                  "extension to be enabled");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!pMemoryUnmapInfo) {
        ICD_ERROR("vkUnmapMemory2KHR: pMemoryUnmapInfo must not be null");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pMemoryUnmapInfo->sType !=
        VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR) {
        ICD_ERROR("vkUnmapMemory2KHR: pMemoryUnmapInfo->sType must be "
                  "VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR "
                  "(VUID-VkMemoryUnmapInfoKHR-sType-sType)");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDeviceMemory_T* m =
        reinterpret_cast<VkDeviceMemory_T*>(pMemoryUnmapInfo->memory);
    return unmap_memory_impl(d, m, pMemoryUnmapInfo->flags,
                             pMemoryUnmapInfo->pNext,
                             "vkUnmapMemory2KHR");
}

// Validate a VkMappedMemoryRange against the tracked mapping range.
// The implementation advertises host-coherent memory, so flush/invalidate are
// no-ops once the spec's mapped-state and range rules are satisfied.
bool validate_mapped_memory_range(const VkDeviceMemory_T* m,
                                  const VkMappedMemoryRange& range,
                                  const char* api) {
    if (!m->mapped) {
        ICD_ERROR("%s: memory is not currently host mapped "
                  "(VUID-VkMappedMemoryRange-memory-00684)",
                  api);
        return false;
    }
    if (range.sType != VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE) {
        ICD_ERROR("%s: VkMappedMemoryRange sType must be "
                  "VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE "
                  "(VUID-VkMappedMemoryRange-sType-sType)",
                  api);
        return false;
    }
    if (range.pNext) {
        ICD_ERROR("%s: VkMappedMemoryRange pNext must be NULL "
                  "(VUID-VkMappedMemoryRange-pNext-pNext)",
                  api);
        return false;
    }
    const VkDeviceSize mapped_end = m->mapped_offset + m->mapped_size;
    if (range.size == VK_WHOLE_SIZE) {
        if (range.offset < m->mapped_offset || range.offset >= mapped_end) {
            ICD_ERROR("%s: offset %llu is outside the mapped range [%llu, "
                      "%llu) (VUID-VkMappedMemoryRange-size-00686)",
                      api, static_cast<unsigned long long>(range.offset),
                      static_cast<unsigned long long>(m->mapped_offset),
                      static_cast<unsigned long long>(mapped_end));
            return false;
        }
        const VkDeviceSize atom =
            g_physical.props.limits.nonCoherentAtomSize;
        if ((mapped_end % atom) != 0 && mapped_end != m->size) {
            ICD_ERROR("%s: end of current mapping %llu is not aligned to "
                      "nonCoherentAtomSize %llu and is not the end of memory "
                      "(VUID-VkMappedMemoryRange-size-01389)",
                      api, static_cast<unsigned long long>(mapped_end),
                      static_cast<unsigned long long>(atom));
            return false;
        }
    } else {
        if (range.offset < m->mapped_offset || range.offset > mapped_end ||
            range.size > mapped_end - range.offset) {
            ICD_ERROR("%s: range [%llu, +%llu) is not contained in the "
                      "mapped range [%llu, %llu) "
                      "(VUID-VkMappedMemoryRange-size-00685)",
                      api, static_cast<unsigned long long>(range.offset),
                      static_cast<unsigned long long>(range.size),
                      static_cast<unsigned long long>(m->mapped_offset),
                      static_cast<unsigned long long>(mapped_end));
            return false;
        }
        const VkDeviceSize atom =
            g_physical.props.limits.nonCoherentAtomSize;
        if ((range.size % atom) != 0 &&
            range.offset + range.size != m->size) {
            ICD_ERROR("%s: size %llu is not aligned to nonCoherentAtomSize "
                      "%llu and does not end at memory size %llu "
                      "(VUID-VkMappedMemoryRange-size-01390)",
                      api, static_cast<unsigned long long>(range.size),
                      static_cast<unsigned long long>(atom),
                      static_cast<unsigned long long>(m->size));
            return false;
        }
    }
    const VkDeviceSize atom = g_physical.props.limits.nonCoherentAtomSize;
    if ((range.offset % atom) != 0) {
        ICD_ERROR("%s: offset %llu is not aligned to nonCoherentAtomSize %llu "
                  "(VUID-VkMappedMemoryRange-offset-00687)",
                  api, static_cast<unsigned long long>(range.offset),
                  static_cast<unsigned long long>(atom));
        return false;
    }
    return true;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkFlushMappedMemoryRanges(
    VkDevice device, uint32_t memoryRangeCount,
    const VkMappedMemoryRange* pMemoryRanges) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    if (memoryRangeCount > 0 && !pMemoryRanges)
        return VK_ERROR_INITIALIZATION_FAILED;
    for (uint32_t i = 0; i < memoryRangeCount; ++i) {
        VkDeviceMemory_T* m =
            reinterpret_cast<VkDeviceMemory_T*>(pMemoryRanges[i].memory);
        if (!m || !is_obj(&m->h, ObjType::DeviceMemory) ||
            m->device != device) {
            ICD_ERROR("vkFlushMappedMemoryRanges: invalid device memory "
                      "handle or wrong device");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (m->protected_memory) {
            ICD_ERROR("vkFlushMappedMemoryRanges: protected device memory "
                      "cannot be host-mapped or flushed");
            return VK_ERROR_MEMORY_MAP_FAILED;
        }
        if (!validate_mapped_memory_range(m, pMemoryRanges[i],
                                          "vkFlushMappedMemoryRanges"))
            return VK_ERROR_MEMORY_MAP_FAILED;
    }
    return VK_SUCCESS;  // host-coherent memory
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkInvalidateMappedMemoryRanges(
    VkDevice device, uint32_t memoryRangeCount,
    const VkMappedMemoryRange* pMemoryRanges) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    if (memoryRangeCount > 0 && !pMemoryRanges)
        return VK_ERROR_INITIALIZATION_FAILED;
    for (uint32_t i = 0; i < memoryRangeCount; ++i) {
        VkDeviceMemory_T* m =
            reinterpret_cast<VkDeviceMemory_T*>(pMemoryRanges[i].memory);
        if (!m || !is_obj(&m->h, ObjType::DeviceMemory) ||
            m->device != device) {
            ICD_ERROR("vkInvalidateMappedMemoryRanges: invalid device memory "
                      "handle or wrong device");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (m->protected_memory) {
            ICD_ERROR("vkInvalidateMappedMemoryRanges: protected device memory "
                      "cannot be host-mapped or invalidated");
            return VK_ERROR_MEMORY_MAP_FAILED;
        }
        if (!validate_mapped_memory_range(m, pMemoryRanges[i],
                                          "vkInvalidateMappedMemoryRanges"))
            return VK_ERROR_MEMORY_MAP_FAILED;
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceMemoryCommitment(
    VkDevice device, VkDeviceMemory memory, VkDeviceSize* pCommittedMemoryInBytes) {
    if (!valid_device(device) || !pCommittedMemoryInBytes) return;
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (is_obj(&m->h, ObjType::DeviceMemory))
        *pCommittedMemoryInBytes = m->size;
}

// VK_KHR_external_memory_fd: export an OPAQUE_FD handle to an exportable
// device memory object. Each call returns a fresh CLOEXEC fd owning a
// reference to the shared memfd payload.
extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetMemoryFdKHR(
    VkDevice device, const VkMemoryGetFdInfoKHR* pGetFdInfo, int* pFd) {
    if (!valid_device(device) || !pGetFdInfo || !pFd) {
        ICD_ERROR("vkGetMemoryFdKHR: invalid arguments");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->external_memory_fd) {
        ICD_ERROR("vkGetMemoryFdKHR: VK_KHR_external_memory_fd was not "
                  "enabled on this device");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pGetFdInfo->sType != VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR) {
        ICD_ERROR("vkGetMemoryFdKHR: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pGetFdInfo->pNext) {
        ICD_ERROR("vkGetMemoryFdKHR: unsupported pNext structure");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDeviceMemory_T* m =
        reinterpret_cast<VkDeviceMemory_T*>(pGetFdInfo->memory);
    if (!m || !is_obj(&m->h, ObjType::DeviceMemory) || m->device != d) {
        ICD_ERROR("vkGetMemoryFdKHR: invalid device memory handle");
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if (m->protected_memory) {
        ICD_ERROR("vkGetMemoryFdKHR: protected device memory cannot be "
                  "exported (it must never be visible to the host)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!external_handle_type_supported(pGetFdInfo->handleType)) {
        ICD_ERROR("vkGetMemoryFdKHR: unsupported handle type 0x%x (only "
                  "OPAQUE_FD is implemented)",
                  static_cast<unsigned>(pGetFdInfo->handleType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if ((m->export_handle_types &
         static_cast<VkExternalMemoryHandleTypeFlags>(
             pGetFdInfo->handleType)) == 0) {
        ICD_ERROR("vkGetMemoryFdKHR: handle type 0x%x was not included in "
                  "VkExportMemoryAllocateInfo::handleTypes for this memory",
                  static_cast<unsigned>(pGetFdInfo->handleType));
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    std::string err;
    const int fd = d->memory.export_fd(m->base, &err);
    if (fd < 0) {
        ICD_ERROR("vkGetMemoryFdKHR: %s", err.c_str());
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    *pFd = fd;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetMemoryFdPropertiesKHR(
    VkDevice device, VkExternalMemoryHandleTypeFlagBits handleType, int fd,
    VkMemoryFdPropertiesKHR* pMemoryFdProperties) {
    if (!valid_device(device) || !pMemoryFdProperties) {
        ICD_ERROR("vkGetMemoryFdPropertiesKHR: invalid arguments");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->external_memory_fd) {
        ICD_ERROR("vkGetMemoryFdPropertiesKHR: VK_KHR_external_memory_fd was "
                  "not enabled on this device");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pMemoryFdProperties->sType !=
            VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR ||
        pMemoryFdProperties->pNext) {
        ICD_ERROR("vkGetMemoryFdPropertiesKHR: bad sType or unsupported pNext");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT) {
        ICD_ERROR("vkGetMemoryFdPropertiesKHR: OPAQUE_FD must not be passed "
                  "to this query (VUID-vkGetMemoryFdPropertiesKHR-"
                  "handleType-00674)");
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if (!external_handle_type_supported(handleType)) {
        ICD_ERROR("vkGetMemoryFdPropertiesKHR: unsupported handle type 0x%x",
                  static_cast<unsigned>(handleType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    std::string err;
    if (!validate_external_fd_basic(fd, &err)) {
        ICD_ERROR("vkGetMemoryFdPropertiesKHR: invalid fd: %s", err.c_str());
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    pMemoryFdProperties->memoryTypeBits = 1;
    return VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// Buffers / images
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateBuffer(VkDevice device, const VkBufferCreateInfo* pCreateInfo,
               const VkAllocationCallbacks* pAllocator, VkBuffer* pBuffer) {
    aurora::trace::Span trace_span(
        "vkCreateBuffer",
        aurora::trace::Args()
            .u64("requestedSize", pCreateInfo ? pCreateInfo->size : 0)
            .u64("usage", pCreateInfo ? pCreateInfo->usage : 0));
    if (!valid_device(device) || !pCreateInfo || !pBuffer)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO) {
        ICD_ERROR("vkCreateBuffer: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if ((pCreateInfo->flags & ~VK_BUFFER_CREATE_PROTECTED_BIT) != 0) {
        ICD_ERROR("vkCreateBuffer: buffer flags 0x%x are not supported (only "
                  "VK_BUFFER_CREATE_PROTECTED_BIT is accepted; sparseBinding "
                  "is not advertised)",
                  static_cast<unsigned>(pCreateInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    const bool protected_buffer =
        (pCreateInfo->flags & VK_BUFFER_CREATE_PROTECTED_BIT) != 0;
    if (protected_buffer && !dev->protected_memory) {
        ICD_ERROR("vkCreateBuffer: VK_BUFFER_CREATE_PROTECTED_BIT requires "
                  "the Vulkan 1.1 protectedMemory feature");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkExternalMemoryHandleTypeFlags external_handle_types = 0;
    bool external_info_seen = false;
    VkBufferUsageFlags2KHR effective_usage = pCreateInfo->usage;
    bool usage2_seen = false;
    int chain_count = 0;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         s; s = s->pNext) {
        if (++chain_count > 64) {
            ICD_ERROR("vkCreateBuffer: malformed or cyclic pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s->sType ==
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO) {
            if (external_info_seen) {
                ICD_ERROR("vkCreateBuffer: duplicate "
                          "VkExternalMemoryBufferCreateInfo");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const auto* ext =
                reinterpret_cast<const VkExternalMemoryBufferCreateInfo*>(s);
            if (!dev->external_memory) {
                ICD_ERROR("vkCreateBuffer: VkExternalMemoryBufferCreateInfo "
                          "requires Vulkan 1.1 or VK_KHR_external_memory");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (ext->handleTypes != 0 &&
                !external_handle_flags_supported(ext->handleTypes)) {
                ICD_ERROR("vkCreateBuffer: unsupported external handle types "
                          "0x%x (only OPAQUE_FD is implemented)",
                          static_cast<unsigned>(ext->handleTypes));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            external_handle_types = ext->handleTypes;
            external_info_seen = true;
            continue;
        }
        if (s->sType ==
            VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            if (!maintenance5_extension_enabled(dev)) {
                ICD_ERROR("vkCreateBuffer: "
                          "VkBufferUsageFlags2CreateInfoKHR requires the "
                          "VK_KHR_maintenance5 extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (usage2_seen) {
                ICD_ERROR("vkCreateBuffer: duplicate "
                          "VkBufferUsageFlags2CreateInfoKHR");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const auto* u =
                reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(s);
            effective_usage = u->usage;
            usage2_seen = true;
            continue;
        }
        ICD_ERROR("vkCreateBuffer: unsupported pNext structure sType %u",
                  static_cast<unsigned>(s->sType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->sharingMode != VK_SHARING_MODE_EXCLUSIVE) {
        ICD_ERROR("vkCreateBuffer: only VK_SHARING_MODE_EXCLUSIVE is "
                  "supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!buffer_usage_flags2_supported(effective_usage)) {
        ICD_ERROR("vkCreateBuffer: effective usage 0x%llx is outside the "
                  "supported buffer usage subset",
                  static_cast<unsigned long long>(effective_usage));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    // Protected-memory access restrictions are enforced at command/resource
    // use time (protectedResources / protectedNoFault=VK_FALSE rules);
    // vkCreateBuffer itself accepts every valid VkBufferUsageFlagBits
    // combination for protected buffers, including vertex/index/indirect.
    if (pCreateInfo->size == 0) {
        ICD_ERROR("vkCreateBuffer: zero-sized buffer");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->size > kMaxBufferSize) {
        ICD_ERROR("vkCreateBuffer: size %llu exceeds the maintenance4 "
                  "maxBufferSize %llu",
                  static_cast<unsigned long long>(pCreateInfo->size),
                  static_cast<unsigned long long>(kMaxBufferSize));
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    VkBuffer_T* b = new_obj_alloc<VkBuffer_T>(pAllocator);
    if (!b) return VK_ERROR_OUT_OF_HOST_MEMORY;
    b->h.type = ObjType::Buffer;
    b->device = dev;
    b->size = pCreateInfo->size;
    b->usage = static_cast<VkBufferUsageFlags>(effective_usage);
    b->external_handle_types = external_handle_types;
    b->protected_resource = protected_buffer;
    *pBuffer = reinterpret_cast<VkBuffer>(b);
    trace_span.arg(aurora::trace::Args()
                       .u64("buffer", reinterpret_cast<uintptr_t>(b))
                       .u64("size", b->size));
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyBuffer(VkDevice device, VkBuffer buffer,
                const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !buffer) return;
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    if (!is_obj(&b->h, ObjType::Buffer)) return;
    free_obj(b);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements(
    VkDevice device, VkBuffer buffer, VkMemoryRequirements* pMemoryRequirements) {
    if (!valid_device(device) || !pMemoryRequirements) return;
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    std::memset(pMemoryRequirements, 0, sizeof *pMemoryRequirements);
    if (!is_obj(&b->h, ObjType::Buffer)) return;
    pMemoryRequirements->size = b->size;
    pMemoryRequirements->alignment = 16;
    pMemoryRequirements->memoryTypeBits =
        b->protected_resource ? (1u << 1) : (1u << 0);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkBindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory,
                   VkDeviceSize memoryOffset) {
    if (!valid_device(device) || !buffer || !memory)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (!is_obj(&b->h, ObjType::Buffer) ||
        !is_obj(&m->h, ObjType::DeviceMemory))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (b->device != reinterpret_cast<VkDevice_T*>(device) ||
        m->device != reinterpret_cast<VkDevice_T*>(device)) {
        ICD_ERROR("vkBindBufferMemory: buffer or memory belongs to a "
                  "different device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (b->protected_resource != m->protected_memory) {
        ICD_ERROR("vkBindBufferMemory: %s buffer must be bound to %s memory",
                  b->protected_resource ? "protected" : "unprotected",
                  b->protected_resource ? "protection-enabled" : "unprotected");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (memoryOffset % 16 != 0) {
        ICD_ERROR("vkBindBufferMemory: offset must be 16-byte aligned");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (m->export_handle_types != 0 &&
        (m->export_handle_types & b->external_handle_types) == 0) {
        ICD_ERROR("vkBindBufferMemory: memory exported handle types 0x%x do "
                  "not overlap buffer external handle types 0x%x",
                  static_cast<unsigned>(m->export_handle_types),
                  static_cast<unsigned>(b->external_handle_types));
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if (m->import_handle_type != 0 &&
        (m->import_handle_type & b->external_handle_types) == 0) {
        ICD_ERROR("vkBindBufferMemory: imported memory handle type 0x%x is "
                  "not included in buffer external handle types 0x%x",
                  static_cast<unsigned>(m->import_handle_type),
                  static_cast<unsigned>(b->external_handle_types));
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if ((m->dedicated_buffer && m->dedicated_buffer != b) ||
        m->dedicated_image) {
        ICD_ERROR("vkBindBufferMemory: memory is a dedicated allocation for "
                  "a different resource");
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if (memoryOffset > m->size || b->size > m->size - memoryOffset) {
        ICD_ERROR("vkBindBufferMemory: buffer does not fit in the memory");
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    b->bound = true;
    b->memory = m;
    b->memory_offset = memoryOffset;
    b->device_address = m->base + memoryOffset;
    return VK_SUCCESS;
}

// VK_KHR_buffer_device_address / Vulkan 1.2 core.  Device memory is host
// memory whose address is the device virtual address, so the query is direct.
// Buffers must have been created with
// VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT; the returned address is 16-byte
// aligned (the device-address alignment advertised by the implementation).
extern "C" VKAPI_ATTR VkDeviceAddress VKAPI_CALL
vkGetBufferDeviceAddress(VkDevice device,
                         const VkBufferDeviceAddressInfo* pInfo) {
    if (!valid_device(device) || !pInfo || !pInfo->buffer) {
        ICD_ERROR("vkGetBufferDeviceAddress: invalid buffer info");
        return 0;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    if (!dev->buffer_device_address) {
        ICD_ERROR("vkGetBufferDeviceAddress: the bufferDeviceAddress feature "
                  "was not enabled on this device");
        return 0;
    }
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(pInfo->buffer);
    if (!is_obj(&b->h, ObjType::Buffer)) {
        ICD_ERROR("vkGetBufferDeviceAddress: invalid buffer handle");
        return 0;
    }
    if (!(b->usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
        ICD_ERROR("vkGetBufferDeviceAddress: buffer was not created with "
                  "VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT");
        return 0;
    }
    if (!b->bound) {
        ICD_ERROR("vkGetBufferDeviceAddress: buffer is not bound to memory");
        return 0;
    }
    return static_cast<VkDeviceAddress>(b->device_address);
}

extern "C" VKAPI_ATTR VkDeviceAddress VKAPI_CALL
vkGetBufferDeviceAddressKHR(VkDevice device,
                            const VkBufferDeviceAddressInfo* pInfo) {
    return vkGetBufferDeviceAddress(device, pInfo);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateImage(VkDevice device, const VkImageCreateInfo* pCreateInfo,
              const VkAllocationCallbacks* pAllocator, VkImage* pImage) {
    aurora::trace::Span trace_span(
        "vkCreateImage",
        aurora::trace::Args()
            .num("width",
                 pCreateInfo ? static_cast<int64_t>(pCreateInfo->extent.width)
                             : 0)
            .num("height",
                 pCreateInfo ? static_cast<int64_t>(pCreateInfo->extent.height)
                             : 0)
            .num("format", pCreateInfo ? static_cast<int>(pCreateInfo->format)
                                       : 0));
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pImage)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO) {
        ICD_ERROR("vkCreateImage: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    if (is_ycbcr_2plane_444_format(pCreateInfo->format) &&
        !ycbcr_2plane444_formats_usable(dev)) {
        ICD_ERROR("vkCreateImage: 2-plane 4:4:4 format %d requires Vulkan 1.3 "
                  "or the enabled VK_EXT_ycbcr_2plane_444_formats "
                  "ycbcr2plane444Formats feature",
                  static_cast<int>(pCreateInfo->format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (is_4444_packed_format(pCreateInfo->format) &&
        !format_4444_usable(dev, pCreateInfo->format)) {
        ICD_ERROR("vkCreateImage: %d requires the enabled "
                  "VK_EXT_4444_formats extension and its formatA4R4G4B4/"
                  "formatA4B4G4R4 feature bit",
                  static_cast<int>(pCreateInfo->format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (is_rgba10x6_format(pCreateInfo->format) &&
        (pCreateInfo->usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0 &&
        !format_rgba10x6_usable(dev, pCreateInfo->format)) {
        ICD_ERROR("vkCreateImage: sampled R10X6G10X6B10X6A10X6_UNORM_4PACK16 "
                  "requires the enabled VK_EXT_rgba10x6_formats extension and "
                  "its formatRgba10x6WithoutYCbCrSampler feature");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if ((pCreateInfo->flags & VK_IMAGE_CREATE_PROTECTED_BIT) != 0 &&
        !dev->protected_memory) {
        ICD_ERROR("vkCreateImage: VK_IMAGE_CREATE_PROTECTED_BIT requires "
                  "the Vulkan 1.1 protectedMemory feature");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool protected_image =
        (pCreateInfo->flags & VK_IMAGE_CREATE_PROTECTED_BIT) != 0;
    std::vector<VkFormat> format_list;
    bool has_format_list_struct = false;
    VkExternalMemoryHandleTypeFlags external_handle_types = 0;
    bool external_info_seen = false;
    bool compression_control_seen = false;
    bool chain_has_non_compression_struct = false;
    VkImageCompressionFlagsEXT compression_control_flags =
        VK_IMAGE_COMPRESSION_DEFAULT_EXT;
    bool has_stencil_usage_info = false;
    VkImageUsageFlags stencil_usage = 0;
    int chain_count = 0;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         s;) {
        const VkBaseInStructure* next = s->pNext;
        if (++chain_count > 64) {
            ICD_ERROR("vkCreateImage: malformed or cyclic pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
            chain_has_non_compression_struct = true;
            if (!dev->image_format_list_available) {
                ICD_ERROR("vkCreateImage: VkImageFormatListCreateInfo requires "
                          "Vulkan 1.1 or the VK_KHR_image_format_list "
                          "extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (has_format_list_struct) {
                ICD_ERROR("vkCreateImage: duplicate "
                          "VkImageFormatListCreateInfo in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            has_format_list_struct = true;
            const auto* fl =
                reinterpret_cast<const VkImageFormatListCreateInfo*>(s);
            if (fl->viewFormatCount != 0 && !fl->pViewFormats) {
                ICD_ERROR("vkCreateImage: VkImageFormatListCreateInfo has "
                          "viewFormatCount %u with a null pViewFormats",
                          fl->viewFormatCount);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (fl->viewFormatCount != 0)
                format_list.assign(fl->pViewFormats,
                                   fl->pViewFormats + fl->viewFormatCount);
            s = next;
            continue;
        }
        if (s->sType == VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO) {
            const bool core12 =
                dev->instance_api_version >= VK_API_VERSION_1_2;
            if (!core12 &&
                dev->enabled_extensions.count(
                    "VK_EXT_separate_stencil_usage") == 0) {
                ICD_ERROR("vkCreateImage: VkImageStencilUsageCreateInfo "
                          "requires Vulkan 1.2 or the enabled "
                          "VK_EXT_separate_stencil_usage extension");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (has_stencil_usage_info) {
                ICD_ERROR("vkCreateImage: duplicate "
                          "VkImageStencilUsageCreateInfo in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const auto* su =
                reinterpret_cast<const VkImageStencilUsageCreateInfo*>(s);
            if ((su->stencilUsage & ~kKnownImageUsageMask) != 0) {
                ICD_ERROR("vkCreateImage: VkImageStencilUsageCreateInfo "
                          "stencilUsage 0x%x is not a valid combination of "
                          "VkImageUsageFlagBits "
                          "(VUID-VkImageStencilUsageCreateInfo-stencilUsage-"
                          "parameter)",
                          static_cast<unsigned>(su->stencilUsage));
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if ((su->stencilUsage &
                 VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0 &&
                (su->stencilUsage &
                 ~(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT)) != 0) {
                ICD_ERROR("vkCreateImage: VkImageStencilUsageCreateInfo "
                          "stencilUsage 0x%x with TRANSIENT_ATTACHMENT may "
                          "only contain DEPTH_STENCIL_ATTACHMENT or "
                          "INPUT_ATTACHMENT bits "
                          "(VUID-VkImageStencilUsageCreateInfo-stencilUsage-"
                          "02539)",
                          static_cast<unsigned>(su->stencilUsage));
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            has_stencil_usage_info = true;
            stencil_usage = su->stencilUsage;
            s = next;
            continue;
        }
        if (s->sType == VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR) {
            ICD_ERROR("vkCreateImage: VkImageSwapchainCreateInfoKHR requires "
                      "VK_KHR_swapchain/WSI support, which is not available "
                      "in this ICD");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (s->sType == VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT) {
            if (!image_compression_control_feature_enabled(dev)) {
                ICD_ERROR("vkCreateImage: VkImageCompressionControlEXT "
                          "requires the enabled VK_EXT_image_compression_control "
                          "extension and imageCompressionControl feature");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (compression_control_seen) {
                ICD_ERROR("vkCreateImage: duplicate "
                          "VkImageCompressionControlEXT in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            compression_control_seen = true;
            const auto* cc =
                reinterpret_cast<const VkImageCompressionControlEXT*>(s);
            bool fixed_rate_requested = false;
            VkResult vr = validate_image_compression_control_fields(
                cc, pCreateInfo->format, "vkCreateImage",
                &fixed_rate_requested);
            if (vr != VK_SUCCESS) return vr;
            if (fixed_rate_requested) {
                // No compressed backing exists in this single flat UMA
                // implementation.  Requests that ask for actual fixed-rate
                // compression fail loudly with the extension's image-create
                // error (usable only when fixed-rate compression is requested)
                // instead of silently claiming compressed storage; flags
                // requesting no fixed-rate (DEFAULT/DISABLED or explicit NONE)
                // are accepted and reported as uncompressed by layout2.
                ICD_ERROR("vkCreateImage: fixed-rate compression was "
                          "requested but this implementation supports only "
                          "uncompressed images");
                return VK_ERROR_COMPRESSION_EXHAUSTED_EXT;
            }
            compression_control_flags = cc->flags;
            s = next;
            continue;
        }
        if (s->sType == VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO) {
            chain_has_non_compression_struct = true;
            if (external_info_seen) {
                ICD_ERROR("vkCreateImage: duplicate "
                          "VkExternalMemoryImageCreateInfo");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const auto* ext =
                reinterpret_cast<const VkExternalMemoryImageCreateInfo*>(s);
            if (!dev->external_memory) {
                ICD_ERROR("vkCreateImage: VkExternalMemoryImageCreateInfo "
                          "requires Vulkan 1.1 or VK_KHR_external_memory");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (ext->handleTypes != 0 &&
                !external_handle_flags_supported(ext->handleTypes)) {
                ICD_ERROR("vkCreateImage: unsupported external handle types "
                          "0x%x (only OPAQUE_FD is implemented)",
                          static_cast<unsigned>(ext->handleTypes));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            external_handle_types = ext->handleTypes;
            external_info_seen = true;
            s = next;
            continue;
        }
        ICD_ERROR("vkCreateImage: unsupported pNext structure sType %u",
                  static_cast<unsigned>(s->sType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (has_stencil_usage_info) {
        // Separate stencil usage is defined for depth-stencil images
        // with both a depth and a stencil aspect.  Bounded supported formats
        // are D24_UNORM_S8_UINT and D32_SFLOAT_S8_UINT; other formats reject
        // loudly instead of silently ignoring stencilUsage.
        if (!format_has_depth_aspect(pCreateInfo->format) ||
            !format_has_stencil_aspect(pCreateInfo->format)) {
            ICD_ERROR("vkCreateImage: VkImageStencilUsageCreateInfo requires "
                      "a depth-stencil format with both depth and stencil "
                      "aspects (D24_UNORM_S8_UINT or D32_SFLOAT_S8_UINT); "
                      "format %d rejected",
                      static_cast<int>(pCreateInfo->format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        const bool usage_ds =
            (pCreateInfo->usage &
             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
        const bool stencil_ds =
            (stencil_usage &
             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
        if (usage_ds != stencil_ds) {
            ICD_ERROR("vkCreateImage: VkImageStencilUsageCreateInfo "
                      "stencilUsage 0x%x and usage 0x%x must agree on "
                      "VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT "
                      "(VUID-VkImageCreateInfo-format-02795 / 02796)",
                      static_cast<unsigned>(stencil_usage),
                      static_cast<unsigned>(pCreateInfo->usage));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const bool usage_transient =
            (pCreateInfo->usage &
             VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0;
        const bool stencil_transient =
            (stencil_usage &
             VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0;
        if (usage_transient != stencil_transient) {
            ICD_ERROR("vkCreateImage: VkImageStencilUsageCreateInfo "
                      "stencilUsage 0x%x and usage 0x%x must agree on "
                      "VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT "
                      "(VUID-VkImageCreateInfo-format-02797 / 02798)",
                      static_cast<unsigned>(stencil_usage),
                      static_cast<unsigned>(pCreateInfo->usage));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!is_supported_separate_stencil_usage(pCreateInfo->format,
                                                 stencil_usage)) {
            ICD_ERROR("vkCreateImage: VkImageStencilUsageCreateInfo "
                      "stencilUsage 0x%x is outside the supported usage bits "
                      "for format %d",
                      static_cast<unsigned>(stencil_usage),
                      static_cast<int>(pCreateInfo->format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    const VkImageUsageFlags structural_usage =
        pCreateInfo->usage | (has_stencil_usage_info ? stencil_usage : 0);
    if (external_handle_types != 0 &&
        pCreateInfo->initialLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
        ICD_ERROR("vkCreateImage: an image with external handle types 0x%x "
                  "must have initialLayout VK_IMAGE_LAYOUT_UNDEFINED",
                  static_cast<unsigned>(external_handle_types));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkImageCreateFlags allowed_create_flags =
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
        VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
        VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
        VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
        VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
        VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
        VK_IMAGE_CREATE_PROTECTED_BIT |
        VK_IMAGE_CREATE_ALIAS_BIT;
    if ((pCreateInfo->flags & ~allowed_create_flags) != 0) {
        if ((pCreateInfo->flags &
             VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT) != 0)
            // Every logical device this ICD creates belongs to the sole
            // single-physical-device group, so VUID-VkImageCreateInfo-
            // physicalDeviceCount-01421 forbids the split-instance flag.
            ICD_ERROR("vkCreateImage: "
                      "VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT is "
                      "forbidden when the logical device group has "
                      "physicalDeviceCount 1 "
                      "(VUID-VkImageCreateInfo-physicalDeviceCount-01421)");
        else
            ICD_ERROR("vkCreateImage: image create flags 0x%x are not "
                      "supported (allowed: CUBE_COMPATIBLE, MUTABLE_FORMAT, "
                      "EXTENDED_USAGE, 2D_ARRAY_COMPATIBLE, "
                      "2D_VIEW_COMPATIBLE_EXT, "
                      "BLOCK_TEXEL_VIEW_COMPATIBLE, PROTECTED, ALIAS)",
                      static_cast<unsigned>(pCreateInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool extended_usage =
        (pCreateInfo->flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) != 0;
    const bool array_compatible =
        (pCreateInfo->flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) != 0;
    const bool view_compatible =
        (pCreateInfo->flags &
         VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) != 0;
    const bool block_texel_view_compatible =
        (pCreateInfo->flags &
         VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) != 0;
    if ((extended_usage || array_compatible || block_texel_view_compatible) &&
        !dev->maintenance2_available) {
        ICD_ERROR("vkCreateImage: %s requires Vulkan 1.1 or the "
                  "VK_KHR_maintenance2 extension to be enabled",
                  array_compatible
                      ? "VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT"
                      : (block_texel_view_compatible
                             ? "VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_"
                               "BIT"
                             : "VK_IMAGE_CREATE_EXTENDED_USAGE_BIT"));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (array_compatible &&
        !aurora::vk11::maint::create_2d_array_compatible_flag_ok(
            pCreateInfo->imageType)) {
        ICD_ERROR("vkCreateImage: VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT "
                  "requires VK_IMAGE_TYPE_3D (VUID-VkImageCreateInfo-"
                  "flags-00950)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (view_compatible) {
        if (!dev->image_2d_view_of_3d) {
            ICD_ERROR("vkCreateImage: "
                      "VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT requires "
                      "the enabled VK_EXT_image_2d_view_of_3d extension and "
                      "image2DViewOf3D feature at device creation");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!aurora::vk11::maint::create_2d_array_compatible_flag_ok(
                pCreateInfo->imageType)) {
            ICD_ERROR("vkCreateImage: "
                      "VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT requires "
                      "VK_IMAGE_TYPE_3D (VUID-VkImageCreateInfo-flags-07755)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (block_texel_view_compatible) {
        if (!is_compressed_image_format(pCreateInfo->format) ||
            is_ycbcr_packed_422_format(pCreateInfo->format) ||
            (pCreateInfo->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) == 0) {
            ICD_ERROR("vkCreateImage: "
                      "VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT "
                      "requires a compressed image format and "
                      "VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->imageType != VK_IMAGE_TYPE_2D) {
            ICD_ERROR("vkCreateImage: block-texel views are bounded to 2D "
                      "and 2D array images (imageType %d is not supported)",
                      static_cast<int>(pCreateInfo->imageType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    const bool cube_compatible =
        (pCreateInfo->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
    if (pCreateInfo->format == VK_FORMAT_R16_UNORM && !extended_usage &&
        (pCreateInfo->usage &
         ~(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
           VK_IMAGE_USAGE_TRANSFER_DST_BIT)) != 0) {
        ICD_ERROR("vkCreateImage: R16_UNORM is a shadow-sampled format only "
                  "(no attachment usage)");
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (!is_supported_image_format(pCreateInfo->format)) {
        ICD_ERROR("vkCreateImage: format %d is not supported (RGBA8 UNORM/"
                  "UINT/SINT, A2B10G10R10_UNORM_PACK32, R8G8B8A8_SRGB, "
                  "R16G16B16A16_UNORM/SFLOAT/UINT/SINT, R32_UINT/SINT/SFLOAT, "
                  "BC1/BC2/BC3 RGBA and BC4/BC5, ASTC LDR 2D footprints "
                  "(4x4..12x12 UNORM/SRGB), ASTC HDR 2D footprints "
                  "(4x4..12x12 SFLOAT), D16_UNORM, D32_SFLOAT, "
                  "D24_UNORM_S8_UINT or D32_SFLOAT_S8_UINT); RGBA32F colour "
                  "attachments are single-mip/array-capable with 4x MSAA on "
                  "optimal tiling; BC6/BC7, non-standard ASTC footprints, "
                  "RGBA32UI, RGBA8_SNORM and R8/RG8 integer formats are "
                  "rejected",
                  static_cast<int>(pCreateInfo->format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const bool one_d_image = pCreateInfo->imageType == VK_IMAGE_TYPE_1D;
    const bool volume_image = pCreateInfo->imageType == VK_IMAGE_TYPE_3D;
    const bool ycbcr_image =
        is_ycbcr_conversion_format(pCreateInfo->format);
    if (ycbcr_image) {
        const bool ycbcr_initial_layout_ok =
            is_supported_color_layout(pCreateInfo->initialLayout) ||
            pCreateInfo->initialLayout == VK_IMAGE_LAYOUT_PREINITIALIZED;
        const bool ycbcr_arrays_allowed = ycbcr_image_arrays_enabled(dev);
        const bool ycbcr_layers_ok =
            pCreateInfo->arrayLayers == 1 ||
            (ycbcr_arrays_allowed &&
             pCreateInfo->arrayLayers <= kMaxImageArrayLayers);
        if (pCreateInfo->imageType != VK_IMAGE_TYPE_2D ||
            pCreateInfo->mipLevels != 1 || !ycbcr_layers_ok ||
            pCreateInfo->samples != VK_SAMPLE_COUNT_1_BIT ||
            (pCreateInfo->flags &
             ~(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
               VK_IMAGE_CREATE_ALIAS_BIT)) != 0 ||
            pCreateInfo->extent.depth != 1 ||
            chain_has_non_compression_struct || !ycbcr_initial_layout_ok) {
            ICD_ERROR("vkCreateImage: YCbCr format %d requires a 2D, "
                      "mipLevels=1, arrayLayers=%s, 1x, "
                      "flags=MUTABLE_FORMAT or 0, pNext=null or "
                      "compression-control only, supported-initial-layout "
                      "image (got type %d/%u mips/"
                      "%u layers/samples=%d/flags=0x%x/depth=%u/layout=%d)",
                      static_cast<int>(pCreateInfo->format),
                      ycbcr_arrays_allowed ? "1..256 with ycbcrImageArrays"
                                           : "1",
                      static_cast<int>(pCreateInfo->imageType),
                      pCreateInfo->mipLevels, pCreateInfo->arrayLayers,
                      static_cast<int>(pCreateInfo->samples),
                      static_cast<unsigned>(pCreateInfo->flags),
                      pCreateInfo->extent.depth,
                      static_cast<int>(pCreateInfo->initialLayout));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((ycbcr_x_subsampled(pCreateInfo->format) &&
             (pCreateInfo->extent.width & 1u) != 0) ||
            (ycbcr_y_subsampled(pCreateInfo->format) &&
             (pCreateInfo->extent.height & 1u) != 0)) {
            ICD_ERROR("vkCreateImage: YCbCr format %d requires even extent "
                      "width/height for its chroma subsampling (got %ux%u)",
                      static_cast<int>(pCreateInfo->format),
                      pCreateInfo->extent.width, pCreateInfo->extent.height);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    if (pCreateInfo->imageType != VK_IMAGE_TYPE_1D &&
        pCreateInfo->imageType != VK_IMAGE_TYPE_2D && !volume_image) {
        ICD_ERROR("vkCreateImage: only VK_IMAGE_TYPE_1D, VK_IMAGE_TYPE_2D and "
                  "VK_IMAGE_TYPE_3D are supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (one_d_image && !is_1d_image_format(pCreateInfo->format)) {
        ICD_ERROR("vkCreateImage: 1D images support only uncompressed "
                  "RGBA8 UNORM/SRGB/UINT/SINT (plus the BGRA8 UNORM alias), "
                  "R8/R16/D16/D32 shadow formats, and the bounded storage-"
                  "image format matrix with STORAGE usage; format %d rejected "
                  "(compressed/numeric/depth-attachment/other formats are not "
                  "supported as 1D images)",
                  static_cast<int>(pCreateInfo->format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (volume_image && !is_volume_image_format(pCreateInfo->format)) {
        ICD_ERROR("vkCreateImage: 3D images support only uncompressed "
                  "RGBA8 UNORM/SRGB/UINT/SINT, R8/R16/D16/D32 shadow formats, "
                  "BC1..BC5 and bounded 2D-slice ASTC standard 2D footprints "
                  "(4x4..12x12 UNORM/SRGB); format %d rejected: numeric/"
                  "non-standard ASTC/HDR or other formats are not supported "
                  "as volumes",
                  static_cast<int>(pCreateInfo->format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (!format_list.empty()) {
        VkImageFormatListCreateInfo fl{};
        fl.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
        fl.viewFormatCount = static_cast<uint32_t>(format_list.size());
        fl.pViewFormats = format_list.data();
        for (VkFormat vf : format_list) {
            if (is_4444_packed_format(vf) && !format_4444_usable(dev, vf)) {
                ICD_ERROR("vkCreateImage: view format %d requires the enabled "
                          "VK_EXT_4444_formats extension and its "
                          "formatA4R4G4B4/formatA4B4G4R4 feature bit",
                          static_cast<int>(vf));
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            if (is_rgba10x6_format(vf) && !format_rgba10x6_usable(dev, vf)) {
                ICD_ERROR("vkCreateImage: view format %d requires the enabled "
                          "VK_EXT_rgba10x6_formats extension and its "
                          "formatRgba10x6WithoutYCbCrSampler feature",
                          static_cast<int>(vf));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        std::string diag;
        if (!validate_view_format_list(pCreateInfo->format,
                                       pCreateInfo->imageType,
                                       pCreateInfo->flags, fl, &diag)) {
            ICD_ERROR("vkCreateImage: %s", diag.c_str());
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    const std::vector<VkFormat> permitted_view_formats = collect_view_formats(
        pCreateInfo->format, pCreateInfo->imageType, pCreateInfo->flags,
        format_list);
    if (is_astc_hdr_image_format(pCreateInfo->format)) {
        if (volume_image || pCreateInfo->arrayLayers != 1 ||
            pCreateInfo->mipLevels != 1 ||
            pCreateInfo->samples != VK_SAMPLE_COUNT_1_BIT ||
            (pCreateInfo->flags &
             ~(VK_IMAGE_CREATE_PROTECTED_BIT |
               VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
               VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
               VK_IMAGE_CREATE_ALIAS_BIT)) != 0 ||
            pCreateInfo->extent.depth != 1) {
            ICD_ERROR("vkCreateImage: ASTC HDR SFLOAT images are bounded to "
                      "2D single-layer, single-mip, 1x, flags=0 or PROTECTED "
                      "images (format %d, %u layers, %u mips, samples=%d, "
                      "flags=0x%x)",
                      static_cast<int>(pCreateInfo->format),
                      pCreateInfo->arrayLayers, pCreateInfo->mipLevels,
                      static_cast<int>(pCreateInfo->samples),
                      static_cast<unsigned>(pCreateInfo->flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (is_rgba10x6_format(pCreateInfo->format)) {
        const VkImageCreateFlags allowed_rgba10x6_flags =
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
            VK_IMAGE_CREATE_PROTECTED_BIT |
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
            VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
            VK_IMAGE_CREATE_ALIAS_BIT;
        const VkImageUsageFlags rgba10x6_allowed_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (pCreateInfo->imageType != VK_IMAGE_TYPE_2D ||
            pCreateInfo->mipLevels != 1 ||
            pCreateInfo->arrayLayers == 0 ||
            pCreateInfo->arrayLayers > kMaxImageArrayLayers ||
            pCreateInfo->extent.depth != 1 ||
            (pCreateInfo->flags & ~allowed_rgba10x6_flags) != 0) {
            ICD_ERROR("vkCreateImage: R10X6G10X6B10X6A10X6_UNORM_4PACK16 is "
                      "bounded to 2D/2D-array/cube single-mip images with "
                      "flags=CUBE_COMPATIBLE/MUTABLE_FORMAT/EXTENDED_USAGE/"
                      "PROTECTED/ALIAS (got type %d, %u layers, %u mips, "
                      "depth %u, flags 0x%x)",
                      static_cast<int>(pCreateInfo->imageType),
                      pCreateInfo->arrayLayers, pCreateInfo->mipLevels,
                      pCreateInfo->extent.depth,
                      static_cast<unsigned>(pCreateInfo->flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->usage == 0 ||
            (pCreateInfo->usage & ~rgba10x6_allowed_usage) != 0) {
            ICD_ERROR("vkCreateImage: R10X6G10X6B10X6A10X6_UNORM_4PACK16 "
                      "supports only SAMPLED/TRANSFER_SRC/TRANSFER_DST usage "
                      "(no attachment/storage roles; got usage 0x%x)",
                      static_cast<unsigned>(pCreateInfo->usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    const uint32_t max_depth = aurora::abi::TEXTURE_MAX_DEPTH;
    if (pCreateInfo->extent.width == 0 || pCreateInfo->extent.height == 0 ||
        pCreateInfo->extent.width > 4096 || pCreateInfo->extent.height > 4096 ||
        (volume_image
             ? (pCreateInfo->extent.depth == 0 ||
                pCreateInfo->extent.depth > max_depth)
             : pCreateInfo->extent.depth != 1) ||
        (one_d_image &&
         (pCreateInfo->extent.height != 1 ||
          pCreateInfo->extent.depth != 1))) {
        ICD_ERROR("vkCreateImage: extent %ux%ux%u is outside the %s subset",
                  pCreateInfo->extent.width, pCreateInfo->extent.height,
                  pCreateInfo->extent.depth,
                  volume_image ? "3D 1..4096 x 1..4096 x 1..256"
                               : (one_d_image
                                      ? "1D 1..4096 x 1 x 1"
                                      : "2D 1..4096"));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t array_layers = pCreateInfo->arrayLayers;
    if (volume_image) {
        if (array_layers != 1) {
            ICD_ERROR("vkCreateImage: 3D images require arrayLayers=1 "
                      "(got %u; 3D array textures are not supported)",
                      array_layers);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    } else if (array_layers == 0 || array_layers > kMaxImageArrayLayers) {
        ICD_ERROR("vkCreateImage: arrayLayers %u is outside 1..%u",
                  array_layers, kMaxImageArrayLayers);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t max_mips = max_mip_levels_for(
        pCreateInfo->extent.width, pCreateInfo->extent.height,
        volume_image ? pCreateInfo->extent.depth : 1);
    if (pCreateInfo->mipLevels == 0 || pCreateInfo->mipLevels > max_mips) {
        ICD_ERROR("vkCreateImage: mipLevels %u is outside 1..%u for a %ux%u "
                  "image",
                  pCreateInfo->mipLevels, max_mips,
                  pCreateInfo->extent.width, pCreateInfo->extent.height);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->mipLevels != 1 &&
        format_single_mip_for_usage(pCreateInfo->format,
                                    structural_usage)) {
        ICD_ERROR("vkCreateImage: %d mip levels are not supported for this "
                  "format/usage (sampled numeric/RGBA32F/non-legacy integer "
                  "or sampled/attachment depth images require mipLevels=1)",
                  pCreateInfo->mipLevels);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    // RGBA32F render targets support layered 2D colour attachments for the
    // multiview MSAA path (single mip level enforced above).
    const bool narrow_attachment_role =
        is_narrow_color_attachment_format(pCreateInfo->format) &&
        (pCreateInfo->format == VK_FORMAT_R8G8_UNORM ||
         (pCreateInfo->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0);
    if (false && narrow_attachment_role &&
        (one_d_image || volume_image || pCreateInfo->mipLevels != 1 ||
         array_layers != 1 ||
         (pCreateInfo->flags &
          ~(VK_IMAGE_CREATE_PROTECTED_BIT |
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
            VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
            VK_IMAGE_CREATE_ALIAS_BIT)) != 0 ||
         pCreateInfo->samples != VK_SAMPLE_COUNT_1_BIT)) {
        ICD_ERROR("vkCreateImage: R8/R8G8 colour attachments are bounded to "
                  "1x single-mip single-layer 2D images (format %d, %u mips, "
                  "%u layers, samples=%d, flags=0x%x, 1D=%d, 3D=%d)",
                  static_cast<int>(pCreateInfo->format),
                  pCreateInfo->mipLevels, array_layers,
                  static_cast<int>(pCreateInfo->samples),
                  static_cast<unsigned>(pCreateInfo->flags),
                  one_d_image ? 1 : 0, volume_image ? 1 : 0);
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const bool multisampled =
        pCreateInfo->samples == VK_SAMPLE_COUNT_4_BIT ||
        pCreateInfo->samples == VK_SAMPLE_COUNT_8_BIT;
    if (multisampled && pCreateInfo->mipLevels != 1) {
        ICD_ERROR("vkCreateImage: multisampled images cannot have mip levels");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->samples != VK_SAMPLE_COUNT_1_BIT && !multisampled) {
        ICD_ERROR("vkCreateImage: sample count %d is not supported (only 1x, "
                  "fixed-pattern 4x and 8x attachments)",
                  static_cast<int>(pCreateInfo->samples));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->tiling != VK_IMAGE_TILING_LINEAR &&
        pCreateInfo->tiling != VK_IMAGE_TILING_OPTIMAL) {
        ICD_ERROR("vkCreateImage: tiling %d is not supported",
                  static_cast<int>(pCreateInfo->tiling));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool usage_supported =
        extended_usage
            ? (format_is_depth_stencil_compat(pCreateInfo->format)
                   ? is_supported_image_usage(pCreateInfo->format,
                                              pCreateInfo->usage)
                   : extended_usage_supported(permitted_view_formats,
                                              pCreateInfo->usage))
            : (one_d_image
                   ? is_supported_1d_image_usage(pCreateInfo->format,
                                                 pCreateInfo->usage)
                   : is_supported_image_usage(pCreateInfo->format,
                                              pCreateInfo->usage));
    if (!usage_supported) {
        ICD_ERROR("vkCreateImage: format %d with usage 0x%x is outside the "
                  "supported subset (colour: "
                  "RGBA8 UNORM/UINT/SINT: COLOR_ATTACHMENT(opaque only)/"
                  "TRANSFER_SRC|DST/SAMPLED/STORAGE; sRGB: "
                  "+COLOR_ATTACHMENT; RGB10A2/RGBA16: COLOR_ATTACHMENT "
                  "only; RGBA8_UINT/SINT also SAMPLED|TRANSFER; R32_UINT/SINT/"
                  "SFLOAT, RGBA16F/UINT/SINT, R8/R16/RG16 UINT/SINT/SFLOAT: STORAGE|TRANSFER_SRC|"
                  "TRANSFER_DST (STORAGE or transfer-only copy endpoint); "
                  "depth: DEPTH_STENCIL_ATTACHMENT only; 1D: SAMPLED/TRANSFER, "
                  "plus COLOR_ATTACHMENT for RGBA8/BGRA8/sRGB, and STORAGE|"
                  "TRANSFER for the bounded storage-image format matrix)",
                  static_cast<int>(pCreateInfo->format),
                  static_cast<unsigned>(pCreateInfo->usage));
        if (extended_usage ||
            (pCreateInfo->usage & ~kKnownImageUsageMask) != 0 ||
            (is_storage_only_format(pCreateInfo->format) &&
             (pCreateInfo->usage &
              ~(VK_IMAGE_USAGE_STORAGE_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT)) != 0) ||
            (one_d_image &&
             (pCreateInfo->usage &
              ~(VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) != 0))
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (one_d_image) {
        if (pCreateInfo->samples != VK_SAMPLE_COUNT_1_BIT || multisampled) {
            ICD_ERROR("vkCreateImage: 1D images must be single-sampled "
                      "(samples=%d; MSAA 1D images are not supported)",
                      static_cast<int>(pCreateInfo->samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (cube_compatible) {
            ICD_ERROR("vkCreateImage: 1D images cannot be cube-compatible "
                      "(got flags 0x%x)",
                      static_cast<unsigned>(pCreateInfo->flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if ((pCreateInfo->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 &&
            array_layers != 1) {
            ICD_ERROR("vkCreateImage: 1D colour attachments are single-layer "
                      "(arrayLayers=%u; 1D array images are sampled/transfer "
                      "only)",
                      array_layers);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (volume_image) {
        VkImageUsageFlags volume_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        if (array_compatible)
            volume_usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        if ((pCreateInfo->usage & ~volume_usage) != 0) {
            ICD_ERROR("vkCreateImage: 3D images support only "
                      "SAMPLED/TRANSFER/STORAGE%s usage (got usage 0x%x); "
                      "VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT alone does "
                      "not add attachment usage",
                      array_compatible
                          ? " plus COLOUR/DEPTH_STENCIL/INPUT_ATTACHMENT with "
                            "VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT"
                          : " (no colour/depth attachment usage without "
                            "VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT)",
                      static_cast<unsigned>(pCreateInfo->usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->samples != VK_SAMPLE_COUNT_1_BIT || multisampled) {
            ICD_ERROR("vkCreateImage: 3D images must be single-sampled "
                      "(samples=%d; MSAA volumes are not supported)",
                      static_cast<int>(pCreateInfo->samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (cube_compatible) {
            ICD_ERROR("vkCreateImage: 3D images cannot be cube-compatible "
                      "(got flags 0x%x)",
                      static_cast<unsigned>(pCreateInfo->flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    bool narrow_storage_pad = false;
    if ((pCreateInfo->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0 &&
        !is_rgba32f_image_format(pCreateInfo->format)) {
        // Storage images are single-level, single-sample images over the
        // bounded storage format matrix (RGBA8 UNORM/UINT/SINT, R32
        // UINT/SINT/SFLOAT, RGBA16F/UINT/SINT and R8/R16/RG16 UINT/SINT/
        // SFLOAT).  2D storage images stay single-layer; 1D storage images
        // map naturally to height-1 (or layer-count) descriptors and admit
        // 1..maxImageArrayLayers layers with 1D/1D_ARRAY views.
        bool storage_format_ok = is_storage_image_format(pCreateInfo->format);
        VkFormat storage_view_format = pCreateInfo->format;
        if (extended_usage) {
            storage_format_ok = false;
            for (VkFormat vf : permitted_view_formats) {
                if (format_usage_bit_supported(vf,
                                               VK_IMAGE_USAGE_STORAGE_BIT) &&
                    is_storage_image_format(vf)) {
                    storage_format_ok = true;
                    storage_view_format = vf;
                    break;
                }
            }
        }
        const bool storage_layers_ok =
            one_d_image
                ? array_layers >= 1 && array_layers <= kMaxImageArrayLayers
                : array_layers == 1;
        // Block-texel views expose a compressed image through an uncompressed
        // view format; each uncompressed view selects one mip level and one
        // array layer (maintenance6 multi-layer block views are not
        // advertised), so the backing compressed image may have mips/layers.
        const bool block_texel_storage =
            block_texel_view_compatible && extended_usage && !one_d_image;
        const bool storage_shape_ok =
            block_texel_storage
                ? !multisampled
                : (pCreateInfo->mipLevels == 1 && !multisampled &&
                   storage_layers_ok);
        if (!storage_format_ok || !storage_shape_ok) {
            ICD_ERROR("vkCreateImage: STORAGE usage requires a 1x, mipLevels=1 "
                      "image over the bounded storage format matrix "
                      "(RGBA8_UNORM/UINT/SINT, R32_UINT/SINT/SFLOAT, "
                      "RGBA16F/UINT/SINT, R8/R16/RG16 UINT/SINT/SFLOAT); 2D "
                      "and 3D images are single-layer, 1D images allow "
                      "1..%u layers (format %d, %u mips, layers %u, 4x=%d, "
                      "1D=%d)",
                      kMaxImageArrayLayers,
                      static_cast<int>(pCreateInfo->format),
                      pCreateInfo->mipLevels, array_layers,
                      multisampled ? 1 : 0, one_d_image ? 1 : 0);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        narrow_storage_pad =
            is_storage_r8r16_format(pCreateInfo->format) ||
            is_storage_r8r16_format(storage_view_format);
    }
    if (multisampled && is_rgba32f_image_format(pCreateInfo->format)) {
        if ((pCreateInfo->samples != VK_SAMPLE_COUNT_4_BIT &&
             pCreateInfo->samples != VK_SAMPLE_COUNT_8_BIT) ||
            pCreateInfo->tiling != VK_IMAGE_TILING_OPTIMAL) {
            ICD_ERROR("vkCreateImage: multisampled RGBA32F colour attachments "
                      "are bounded to 4x/8x optimal-tiling images (got %d "
                      "samples, tiling %d)",
                      static_cast<int>(pCreateInfo->samples),
                      static_cast<int>(pCreateInfo->tiling));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    if (multisampled) {
        if (pCreateInfo->format == VK_FORMAT_D16_UNORM) {
            ICD_ERROR("vkCreateImage: D16_UNORM depth images are 1x only "
                      "(the host/RTL MSAA depth path supports D32_SFLOAT and "
                      "D24/D32 combined stencil formats, not D16)");
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (is_x8d24_format(pCreateInfo->format) ||
            is_s8_uint_format(pCreateInfo->format)) {
            ICD_ERROR("vkCreateImage: X8_D24_UNORM_PACK32 and S8_UINT "
                      "attachments are 1x only (got %d samples)",
                      static_cast<int>(pCreateInfo->samples));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        const bool msaa_generic_sampled =
            aurora::texfmt::generic_id(pCreateInfo->format) != 0 &&
            aurora::fmt::has_sampled_feature(pCreateInfo->format) &&
            (pCreateInfo->usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0;
        const bool msaa_color =
            (is_color_attachment_format(pCreateInfo->format) &&
             !is_narrow_color_attachment_format(pCreateInfo->format)) ||
            msaa_generic_sampled;
        const bool msaa_depth =
            pCreateInfo->format == VK_FORMAT_D32_SFLOAT ||
            pCreateInfo->format == VK_FORMAT_D24_UNORM_S8_UINT ||
            pCreateInfo->format == VK_FORMAT_D32_SFLOAT_S8_UINT;
        if (!msaa_color && !msaa_depth) {
            ICD_ERROR("vkCreateImage: multisample MSAA is implemented only "
                      "for RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 colour, bounded "
                      "generic sampled formats and "
                      "D32_SFLOAT/D24_UNORM_S8_UINT/D32_SFLOAT_S8_UINT depth "
                      "(format %d)",
                      static_cast<int>(pCreateInfo->format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        const bool depth_msaa = is_depth_image_format(pCreateInfo->format);
        // Colour MSAA images support COLOR_ATTACHMENT plus TRANSFER_SRC/DST,
        // INPUT_ATTACHMENT and SAMPLED (resolve/copy/input setup plus
        // sampler2DMS texelFetch sampling; depth/stencil MSAA sampling is not
        // implemented and rejects loudly below).
        // Depth/stencil MSAA accepts DEPTH_STENCIL_ATTACHMENT plus
        // TRANSFER_SRC/DST setup usage used by VK_KHR_depth_stencil_resolve.
        const VkImageUsageFlags msaa_color_allowed =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT;
        const VkImageUsageFlags msaa_depth_allowed =
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        const bool msaa_bad =
            depth_msaa
                ? (structural_usage == 0 ||
                   (structural_usage &
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0 ||
                   (structural_usage & ~msaa_depth_allowed) != 0)
                : (structural_usage == 0 ||
                   (structural_usage & ~msaa_color_allowed) != 0);
        if (msaa_bad) {
            ICD_ERROR("vkCreateImage: 4x/8x colour images support only "
                      "COLOR_ATTACHMENT/TRANSFER_SRC/TRANSFER_DST/"
                      "INPUT_ATTACHMENT/SAMPLED usage; depth/stencil MSAA "
                      "sampling is not implemented; got usage 0x%x",
                      static_cast<unsigned>(pCreateInfo->usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (array_layers > 1) {
        if (!one_d_image &&
            is_rgba32f_image_format(pCreateInfo->format) &&
            (pCreateInfo->usage &
             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) {
            ICD_ERROR("vkCreateImage: RGBA32F array/cube images require "
                      "VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT (got usage 0x%x)",
                      static_cast<unsigned>(pCreateInfo->usage));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        VkImageUsageFlags array_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        if (one_d_image) array_usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        if ((structural_usage & ~array_usage) != 0) {
            ICD_ERROR("vkCreateImage: %s array images support only "
                      "SAMPLED/TRANSFER/COLOUR_ATTACHMENT/INPUT_ATTACHMENT/"
                      "DEPTH_STENCIL_ATTACHMENT usage%s",
                      one_d_image ? "1D" : "2D",
                      one_d_image ? " plus STORAGE" : " (no storage usage)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->mipLevels != 1 &&
            format_single_mip_for_usage(pCreateInfo->format,
                                        structural_usage)) {
            ICD_ERROR("vkCreateImage: arrayed %d images do not support mip "
                      "levels for this sampled/attachment role "
                      "(mipLevels must be 1)",
                      static_cast<int>(pCreateInfo->format));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (!volume_image && cube_compatible) {
        // Cube-compatible images are 2D images with arrayLayers >= 6; any
        // trailing layers beyond the cube faces remain addressable by
        // non-cube array views.
        if (array_layers < 6 || array_layers > 60) {
            ICD_ERROR("vkCreateImage: cube-compatible arrayLayers %u must be "
                      "6..60",
                      array_layers);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->extent.width != pCreateInfo->extent.height) {
            ICD_ERROR("vkCreateImage: cube-compatible images require square "
                      "faces (got %ux%u)",
                      pCreateInfo->extent.width, pCreateInfo->extent.height);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (multisampled) {
            ICD_ERROR("vkCreateImage: cube-compatible images cannot be "
                      "multisampled (samples=%d)",
                      static_cast<int>(pCreateInfo->samples));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const VkImageUsageFlags cube_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        if ((structural_usage & ~cube_usage) != 0) {
            ICD_ERROR("vkCreateImage: cube-compatible images support only "
                      "SAMPLED/TRANSFER/colour/depth-stencil/input-attachment "
                      "usage (no storage usage)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    const bool depth_format =
        format_uses_depth_aspect(pCreateInfo->format, pCreateInfo->usage);
    const bool storage_only_format = is_storage_only_format(pCreateInfo->format);
    if (storage_only_format && !extended_usage) {
        if (!is_storage_image_layout(pCreateInfo->initialLayout)) {
            ICD_ERROR("vkCreateImage: storage-only format %d initialLayout %d "
                      "is not supported (UNDEFINED/GENERAL/TRANSFER_SRC/"
                      "TRANSFER_DST only)",
                      static_cast<int>(pCreateInfo->format),
                      static_cast<int>(pCreateInfo->initialLayout));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    } else if (depth_format
            ? !is_supported_depth_layout(
                  pCreateInfo->initialLayout,
                  reinterpret_cast<VkDevice_T*>(device)
                      ->separate_depth_stencil_layouts)
            : (!is_supported_color_layout(pCreateInfo->initialLayout) &&
               pCreateInfo->initialLayout != VK_IMAGE_LAYOUT_PREINITIALIZED)) {
        ICD_ERROR("vkCreateImage: initialLayout %d is not supported",
                  static_cast<int>(pCreateInfo->initialLayout));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->sharingMode != VK_SHARING_MODE_EXCLUSIVE) {
        ICD_ERROR("vkCreateImage: only VK_SHARING_MODE_EXCLUSIVE is supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkImage_T* img = new_obj_alloc<VkImage_T>(pAllocator);
    if (!img) return VK_ERROR_OUT_OF_HOST_MEMORY;
    img->h.type = ObjType::Image;
    img->device = reinterpret_cast<VkDevice_T*>(device);
    img->info = *pCreateInfo;
    img->info.pNext = nullptr;  // do not retain caller-owned chain storage
    img->info.pQueueFamilyIndices = nullptr;
    img->external_handle_types = external_handle_types;
    img->protected_resource = protected_image;
    img->view_formats = format_list;
    img->compression_control_requested = compression_control_seen;
    img->compression_control_flags = compression_control_flags;
    img->has_separate_stencil_usage = has_stencil_usage_info;
    img->stencil_usage = stencil_usage;
    const uint32_t samples = multisampled
        ? static_cast<uint32_t>(pCreateInfo->samples)
        : 1u;
    const bool compressed_format =
        is_compressed_image_format(pCreateInfo->format);
    img->row_pitch = compressed_format
        ? static_cast<VkDeviceSize>(format_row_bytes(
              pCreateInfo->format, pCreateInfo->extent.width))
        : static_cast<VkDeviceSize>(pCreateInfo->extent.width) *
              format_bytes_per_pixel(pCreateInfo->format) * samples;
    img->size = image_layer_size(img) * array_layers;
    if (narrow_storage_pad && (img->size % 4u) != 0) {
        // Narrow 8/16-bit storage stores use a masked 32-bit atomic RMW on the
        // containing aligned word; pad the allocation tail so the last word
        // stays in bounds for arbitrary image dimensions.
        img->size = (img->size + 3u) & ~static_cast<VkDeviceSize>(3u);
    }
    img->layout = pCreateInfo->initialLayout;
    *pImage = reinterpret_cast<VkImage>(img);
    trace_span.arg(aurora::trace::Args()
                       .u64("image", reinterpret_cast<uintptr_t>(img))
                       .u64("size", img->size));
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyImage(VkDevice device, VkImage image,
               const VkAllocationCallbacks* pAllocator) {
    if (!valid_device(device) || !image) return;
    (void)pAllocator;
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (is_obj(&img->h, ObjType::Image)) free_obj(img);
}

static VkDeviceSize image_bind_alignment(const VkImage_T* img) {
    if (is_ycbcr_conversion_format(img->info.format))
        return 64;
    const uint32_t samples = image_sample_count(img);
    if (samples == 4 || samples == 8) {
        if (!is_depth_image_format(img->info.format)) {
            // The ROP addresses MSAA colour tables directly from the image
            // base; every pixel's N samples must stay inside one 64-byte line.
            return static_cast<VkDeviceSize>(samples) *
                   format_bytes_per_pixel(img->info.format);
        }
        if (img->info.format == VK_FORMAT_D24_UNORM_S8_UINT) {
            return static_cast<VkDeviceSize>(samples) * 4;
        }
    }
    return 16;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements(
    VkDevice device, VkImage image, VkMemoryRequirements* pMemoryRequirements) {
    if (!valid_device(device) || !pMemoryRequirements) return;
    std::memset(pMemoryRequirements, 0, sizeof *pMemoryRequirements);
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (!is_obj(&img->h, ObjType::Image)) return;
    pMemoryRequirements->size = img->size;
    pMemoryRequirements->alignment = image_bind_alignment(img);
    pMemoryRequirements->memoryTypeBits =
        img->protected_resource ? (1u << 1) : (1u << 0);
}

// Dedicated-image memory may also be bound to an identical image created with
// VK_IMAGE_CREATE_ALIAS_BIT (bounded dedicated-allocation image aliasing): both
// images describe the same bytes in the flat UMA address space.  The check is
// deliberately exact so unrelated handles still fail loudly.
static bool images_dedicated_alias_compatible(const VkImage_T* a,
                                              const VkImage_T* b) {
    if (!a || !b) return false;
    if ((a->info.flags & VK_IMAGE_CREATE_ALIAS_BIT) == 0 ||
        (b->info.flags & VK_IMAGE_CREATE_ALIAS_BIT) == 0)
        return false;
    const VkImageCreateInfo& x = a->info;
    const VkImageCreateInfo& y = b->info;
    return x.imageType == y.imageType && x.format == y.format &&
           x.extent.width == y.extent.width &&
           x.extent.height == y.extent.height &&
           x.extent.depth == y.extent.depth &&
           x.mipLevels == y.mipLevels && x.arrayLayers == y.arrayLayers &&
           x.samples == y.samples && x.tiling == y.tiling &&
           x.usage == y.usage && x.sharingMode == y.sharingMode &&
           x.initialLayout == y.initialLayout &&
           a->view_formats == b->view_formats && a->size == b->size;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkBindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory,
                  VkDeviceSize memoryOffset) {
    if (!valid_device(device) || !image || !memory)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (!is_obj(&img->h, ObjType::Image) ||
        !is_obj(&m->h, ObjType::DeviceMemory))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (img->device != reinterpret_cast<VkDevice_T*>(device) ||
        m->device != reinterpret_cast<VkDevice_T*>(device)) {
        ICD_ERROR("vkBindImageMemory: image or memory belongs to a different "
                  "device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (img->protected_resource != m->protected_memory) {
        ICD_ERROR("vkBindImageMemory: %s image must be bound to %s memory",
                  img->protected_resource ? "protected" : "unprotected",
                  img->protected_resource ? "protection-enabled" : "unprotected");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkDeviceSize required_alignment = image_bind_alignment(img);
    if (memoryOffset % required_alignment != 0) {
        ICD_ERROR("vkBindImageMemory: offset must be %llu-byte aligned for "
                  "this image format/sample count",
                  static_cast<unsigned long long>(required_alignment));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (m->export_handle_types != 0 &&
        (m->export_handle_types & img->external_handle_types) == 0) {
        ICD_ERROR("vkBindImageMemory: memory exported handle types 0x%x do "
                  "not overlap image external handle types 0x%x",
                  static_cast<unsigned>(m->export_handle_types),
                  static_cast<unsigned>(img->external_handle_types));
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if (m->import_handle_type != 0 &&
        (m->import_handle_type & img->external_handle_types) == 0) {
        ICD_ERROR("vkBindImageMemory: imported memory handle type 0x%x is "
                  "not included in image external handle types 0x%x",
                  static_cast<unsigned>(m->import_handle_type),
                  static_cast<unsigned>(img->external_handle_types));
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if ((m->dedicated_image && m->dedicated_image != img &&
         !images_dedicated_alias_compatible(img, m->dedicated_image)) ||
        m->dedicated_buffer) {
        ICD_ERROR("vkBindImageMemory: memory is a dedicated allocation for "
                  "a different resource");
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if (memoryOffset > m->size || img->size > m->size - memoryOffset) {
        ICD_ERROR("vkBindImageMemory: image does not fit in the memory");
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    img->bound = true;
    img->memory = m;
    img->memory_offset = memoryOffset;
    img->device_address = m->base + memoryOffset;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateImageView(VkDevice device, const VkImageViewCreateInfo* pCreateInfo,
                  const VkAllocationCallbacks* pAllocator,
                  VkImageView* pView) {
    if (!valid_device(device) || !pCreateInfo || !pView)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO) {
        ICD_ERROR("vkCreateImageView: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->flags != 0) {
        ICD_ERROR("vkCreateImageView: view flags 0x%x are not supported",
                  static_cast<unsigned>(pCreateInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDevice_T* view_dev = reinterpret_cast<VkDevice_T*>(device);
    VkImageUsageFlags view_usage = 0;
    bool has_view_usage_info = false;
    const VkSamplerYcbcrConversionInfo* ycbcr_info = nullptr;
    const VkImageViewMinLodCreateInfoEXT* view_min_lod = nullptr;
    const VkImageViewSlicedCreateInfoEXT* view_sliced = nullptr;
    const VkImageViewASTCDecodeModeEXT* view_astc_decode = nullptr;
    int chain_count = 0;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         s;) {
        const VkBaseInStructure* next = s->pNext;
        if (++chain_count > 16) {
            ICD_ERROR("vkCreateImageView: malformed or cyclic pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO) {
            if (!view_dev->maintenance2_available) {
                ICD_ERROR("vkCreateImageView: VkImageViewUsageCreateInfo "
                          "requires Vulkan 1.1 or the VK_KHR_maintenance2 "
                          "extension to be enabled");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (has_view_usage_info) {
                ICD_ERROR("vkCreateImageView: duplicate "
                          "VkImageViewUsageCreateInfo in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            has_view_usage_info = true;
            view_usage =
                reinterpret_cast<const VkImageViewUsageCreateInfo*>(s)->usage;
            s = next;
            continue;
        }
        if (s->sType == VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO) {
            if (ycbcr_info) {
                ICD_ERROR("vkCreateImageView: duplicate "
                          "VkSamplerYcbcrConversionInfo in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            ycbcr_info =
                reinterpret_cast<const VkSamplerYcbcrConversionInfo*>(s);
            s = next;
            continue;
        }
        if (s->sType ==
            VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT) {
            if (view_min_lod) {
                ICD_ERROR("vkCreateImageView: duplicate "
                          "VkImageViewMinLodCreateInfoEXT in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            view_min_lod =
                reinterpret_cast<const VkImageViewMinLodCreateInfoEXT*>(s);
            s = next;
            continue;
        }
        if (s->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT) {
            if (view_sliced) {
                ICD_ERROR("vkCreateImageView: duplicate "
                          "VkImageViewSlicedCreateInfoEXT in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            view_sliced = reinterpret_cast<
                const VkImageViewSlicedCreateInfoEXT*>(s);
            s = next;
            continue;
        }
        if (s->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT) {
            if (view_astc_decode) {
                ICD_ERROR("vkCreateImageView: duplicate "
                          "VkImageViewASTCDecodeModeEXT in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (view_dev->enabled_extensions.count(
                    "VK_EXT_astc_decode_mode") == 0) {
                ICD_ERROR("vkCreateImageView: "
                          "VkImageViewASTCDecodeModeEXT requires the enabled "
                          "VK_EXT_astc_decode_mode extension");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            view_astc_decode = reinterpret_cast<
                const VkImageViewASTCDecodeModeEXT*>(s);
            s = next;
            continue;
        }
        ICD_ERROR("vkCreateImageView: unsupported pNext structure sType %u",
                  static_cast<unsigned>(s->sType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    // VK_EXT_image_view_min_lod: a zero minLod is a semantic no-op and is
    // accepted without the feature (VUID 06455 permits the core default);
    // non-zero values require the extension and feature.  Reject non-finite
    // and negative values loudly (bounded non-negative LOD domain).
    float view_min_lod_value = 0.0f;
    if (view_min_lod) {
        const float ml = view_min_lod->minLod;
        if (!std::isfinite(ml) || ml < 0.0f) {
            ICD_ERROR("vkCreateImageView: VkImageViewMinLodCreateInfoEXT "
                      "minLod=%f must be finite and non-negative",
                      static_cast<double>(ml));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (ml != 0.0f && !view_dev->image_view_min_lod) {
            ICD_ERROR("vkCreateImageView: VkImageViewMinLodCreateInfoEXT "
                      "minLod=%f requires the enabled "
                      "VK_EXT_image_view_min_lod extension and minLod "
                      "feature",
                      static_cast<double>(ml));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        view_min_lod_value = ml;
    }
    if (view_sliced &&
        (view_dev->enabled_extensions.count(
             "VK_EXT_image_sliced_view_of_3d") == 0 ||
         !view_dev->image_sliced_view_of_3d)) {
        ICD_ERROR("vkCreateImageView: VkImageViewSlicedCreateInfoEXT "
                  "requires the enabled VK_EXT_image_sliced_view_of_3d "
                  "extension and imageSlicedViewOf3D feature");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkImage_T* img = reinterpret_cast<VkImage_T*>(pCreateInfo->image);
    if (!is_obj(&img->h, ObjType::Image)) {
        ICD_ERROR("vkCreateImageView: invalid image");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (is_ycbcr_2plane_444_format(pCreateInfo->format) &&
        !ycbcr_2plane444_formats_usable(view_dev)) {
        ICD_ERROR("vkCreateImageView: 2-plane 4:4:4 view format %d requires "
                  "Vulkan 1.3 or the enabled "
                  "VK_EXT_ycbcr_2plane_444_formats ycbcr2plane444Formats "
                  "feature",
                  static_cast<int>(pCreateInfo->format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (is_4444_packed_format(pCreateInfo->format) &&
        !format_4444_usable(view_dev, pCreateInfo->format)) {
        ICD_ERROR("vkCreateImageView: view format %d requires the enabled "
                  "VK_EXT_4444_formats extension and its formatA4R4G4B4/"
                  "formatA4B4G4R4 feature bit",
                  static_cast<int>(pCreateInfo->format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (is_rgba10x6_format(pCreateInfo->format) &&
        !format_rgba10x6_usable(view_dev, pCreateInfo->format)) {
        ICD_ERROR("vkCreateImageView: R10X6G10X6B10X6A10X6_UNORM_4PACK16 "
                  "COLOR aspect image views without a YCbCr conversion require "
                  "the enabled VK_EXT_rgba10x6_formats extension and its "
                  "formatRgba10x6WithoutYCbCrSampler feature");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_1D &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_1D_ARRAY &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_2D &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_CUBE &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_CUBE_ARRAY &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_3D) {
        ICD_ERROR("vkCreateImageView: only 1D, 1D_ARRAY, 2D, 2D_ARRAY, CUBE, "
                  "CUBE_ARRAY and 3D views are supported (got %d)",
                  static_cast<int>(pCreateInfo->viewType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const VkFormat view_format = pCreateInfo->format;
    if (view_astc_decode) {
        const VkFormat dm = view_astc_decode->decodeMode;
        if (dm != VK_FORMAT_R16G16B16A16_SFLOAT &&
            dm != VK_FORMAT_R8G8B8A8_UNORM &&
            dm != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) {
            ICD_ERROR("vkCreateImageView: "
                      "VkImageViewASTCDecodeModeEXT decodeMode %d must be "
                      "VK_FORMAT_R16G16B16A16_SFLOAT, "
                      "VK_FORMAT_R8G8B8A8_UNORM or "
                      "VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 "
                      "(VUID-VkImageViewASTCDecodeModeEXT-decodeMode-02230)",
                      static_cast<int>(dm));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (dm == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) {
            ICD_ERROR("vkCreateImageView: "
                      "VkImageViewASTCDecodeModeEXT decodeMode "
                      "VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 requires the "
                      "decodeModeSharedExponent feature, which is not "
                      "implemented or advertised "
                      "(VUID-VkImageViewASTCDecodeModeEXT-decodeMode-02231)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!is_astc_image_format(view_format) &&
            !is_astc_hdr_image_format(view_format)) {
            ICD_ERROR("vkCreateImageView: "
                      "VkImageViewASTCDecodeModeEXT format %d must be an ASTC "
                      "compressed format "
                      "(VUID-VkImageViewASTCDecodeModeEXT-format-04084)",
                      static_cast<int>(view_format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (dm == VK_FORMAT_R8G8B8A8_UNORM &&
            is_astc_hdr_image_format(view_format)) {
            ICD_ERROR("vkCreateImageView: "
                      "VkImageViewASTCDecodeModeEXT decodeMode "
                      "VK_FORMAT_R8G8B8A8_UNORM cannot decode ASTC HDR "
                      "SFLOAT blocks (VUID-VkImageViewASTCDecodeModeEXT-"
                      "decodeMode-02232)");
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    const bool ycbcr_image =
        is_ycbcr_conversion_format(img->info.format);
    const bool ycbcr_planar = is_ycbcr_planar_format(img->info.format);
    const VkImageAspectFlags create_aspect =
        pCreateInfo->subresourceRange.aspectMask;
    uint32_t ycbcr_plane_idx = 0;
    bool ycbcr_plane_aspect = false;
    if (ycbcr_planar) {
        if (create_aspect == VK_IMAGE_ASPECT_PLANE_0_BIT) {
            ycbcr_plane_idx = 0;
            ycbcr_plane_aspect = true;
        } else if (create_aspect == VK_IMAGE_ASPECT_PLANE_1_BIT) {
            ycbcr_plane_idx = 1;
            ycbcr_plane_aspect = true;
        } else if (create_aspect == VK_IMAGE_ASPECT_PLANE_2_BIT &&
                   is_ycbcr_3plane_format(img->info.format)) {
            ycbcr_plane_idx = 2;
            ycbcr_plane_aspect = true;
        }
    }
    const VkFormat ycbcr_plane_format =
        ycbcr_plane_aspect
            ? ycbcr_plane_compatible_format(img->info.format, ycbcr_plane_idx)
            : VK_FORMAT_UNDEFINED;
    // A multi-planar plane view may use any supported format compatible with
    // the plane's format compatibility class (for the 8-bit planar formats:
    // 8-bit views of R8_UNORM planes and 16-bit views of R8G8_UNORM planes).
    const bool ycbcr_plane_candidate =
        ycbcr_plane_aspect && is_supported_image_format(view_format) &&
        formats_compatible(ycbcr_plane_format, view_format) &&
        pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D;
    if (!img->view_formats.empty() &&
        std::find(img->view_formats.begin(), img->view_formats.end(),
                  view_format) == img->view_formats.end()) {
        ICD_ERROR("vkCreateImageView: format %d is not in the image's "
                  "VkImageFormatListCreateInfo view format list",
                  static_cast<int>(view_format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const bool block_texel_image =
        (img->info.flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) !=
        0;
    const bool block_texel_view_is_uncompressed =
        block_texel_image && !is_compressed_image_format(view_format);
    if ((img->info.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0) {
        if (!is_supported_image_format(view_format)) {
            ICD_ERROR("vkCreateImageView: view format %d is outside the "
                      "supported format matrix",
                      static_cast<int>(view_format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        bool format_ok = formats_compatible(img->info.format, view_format);
        if (block_texel_image) {
            format_ok = is_compressed_image_format(view_format)
                            ? formats_compatible(img->info.format,
                                                 view_format)
                            : aurora::vk11::maint::
                                  block_texel_uncompressed_format_size_ok(
                                      view_format,
                                      compressed_block_bytes(
                                          img->info.format));
        }
        if (!format_ok && !ycbcr_plane_candidate) {
            ICD_ERROR("vkCreateImageView: mutable-format view format %d is "
                      "not compatible with image format %d in the bounded "
                      "format compatibility matrix%s",
                      static_cast<int>(view_format),
                      static_cast<int>(img->info.format),
                      block_texel_image
                          ? " (block-texel view format must be compressed "
                            "compatible or uncompressed with the same block "
                            "size)"
                          : "");
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    } else if (view_format != img->info.format && !ycbcr_plane_candidate) {
        ICD_ERROR("vkCreateImageView: format %d does not match image format "
                  "%d (image lacks VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT)",
                  static_cast<int>(view_format),
                  static_cast<int>(img->info.format));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (!format_supported_for_image_type(view_format, img->info.imageType)) {
        ICD_ERROR("vkCreateImageView: view format %d is not supported for "
                  "image type %d",
                  static_cast<int>(view_format),
                  static_cast<int>(img->info.imageType));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const VkImageUsageFlags implicit_view_usage =
        image_aspect_usage(img, create_aspect);
    if (!has_view_usage_info) view_usage = implicit_view_usage;
    const bool extended_usage_image =
        (img->info.flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) != 0;
    bool view_usage_ok =
        view_usage != 0 && (view_usage & ~kKnownImageUsageMask) == 0;
    if (view_usage_ok) {
        if (img->has_separate_stencil_usage) {
            if ((create_aspect & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                (view_usage & ~img->stencil_usage) != 0)
                view_usage_ok = false;
            if ((create_aspect & ~VK_IMAGE_ASPECT_STENCIL_BIT) != 0 &&
                (view_usage & ~img->info.usage) != 0)
                view_usage_ok = false;
        } else if ((view_usage & ~img->info.usage) != 0) {
            view_usage_ok = false;
        }
    }
    if (!view_usage_ok) {
        if (has_view_usage_info) {
            ICD_ERROR("vkCreateImageView: VkImageViewUsageCreateInfo usage "
                      "0x%x must be a non-zero subset of image usage 0x%x"
                      " (separate stencil usage 0x%x for aspect 0x%x; "
                      "VUID-VkImageViewCreateInfo-pNext-02662/02663/02664)",
                      static_cast<unsigned>(view_usage),
                      static_cast<unsigned>(img->info.usage),
                      static_cast<unsigned>(img->stencil_usage),
                      static_cast<unsigned>(create_aspect));
        } else {
            ICD_ERROR("vkCreateImageView: implicit image view usage 0x%x is "
                      "empty or unsupported for aspect 0x%x (image usage "
                      "0x%x, separate stencil usage 0x%x)",
                      static_cast<unsigned>(view_usage),
                      static_cast<unsigned>(create_aspect),
                      static_cast<unsigned>(img->info.usage),
                      static_cast<unsigned>(img->stencil_usage));
        }
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (has_view_usage_info || view_format != img->info.format ||
        extended_usage_image) {
        for (uint32_t bit = 1; bit != 0; bit <<= 1) {
            if ((view_usage & bit) == 0) continue;
            if (!format_usage_bit_supported(view_format, bit)) {
                ICD_ERROR("vkCreateImageView: view format %d does not "
                          "support image/view usage bit 0x%x",
                          static_cast<int>(view_format),
                          static_cast<unsigned>(bit));
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
    }
    const bool image_2d_view_compatible =
        (img->info.flags &
         VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) != 0;
    if (image_2d_view_compatible && !view_dev->image_2d_view_of_3d) {
        ICD_ERROR("vkCreateImageView: image was created with "
                  "VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT but the "
                  "VK_EXT_image_2d_view_of_3d extension and image2DViewOf3D "
                  "feature are not enabled on this device");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const VkImageSubresourceRange& r = pCreateInfo->subresourceRange;
    const VkImageAspectFlags allowed_aspect =
        image_allowed_aspect_mask(img);
    const uint32_t image_mips =
        img->info.mipLevels ? img->info.mipLevels : 1;
    const uint32_t image_layers = image_array_layers(img);
    const bool one_d_image = img->info.imageType == VK_IMAGE_TYPE_1D;
    const bool volume_image = img->info.imageType == VK_IMAGE_TYPE_3D;
    const bool volume_view = pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_3D;
    const bool cube_view = pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_CUBE;
    const bool cube_array_view =
        pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    const bool one_d_view = pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_1D ||
                            pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    const bool one_d_array_view =
        pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    const bool array_view =
        one_d_array_view ||
        pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
        cube_view || cube_array_view;
    const bool sliced_view = view_sliced != nullptr;
    if (sliced_view) {
        // VK_EXT_image_sliced_view_of_3d is a sliced 3D view: VUID
        // VkImageViewSlicedCreateInfoEXT-image-07869 / viewType-07909.
        if (img->info.imageType != VK_IMAGE_TYPE_3D) {
            ICD_ERROR("vkCreateImageView: VkImageViewSlicedCreateInfoEXT "
                      "requires a VK_IMAGE_TYPE_3D image (got image type %d)",
                      static_cast<int>(img->info.imageType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_3D) {
            ICD_ERROR("vkCreateImageView: VkImageViewSlicedCreateInfoEXT "
                      "requires VK_IMAGE_VIEW_TYPE_3D (got viewType %d)",
                      static_cast<int>(pCreateInfo->viewType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    const bool view_3d_2d_array =
        aurora::vk11::maint::is_3d_2d_array_view(
            img->info.imageType, img->info.flags, pCreateInfo->viewType);
    if (volume_image) {
        if (!volume_view && !view_3d_2d_array) {
            ICD_ERROR("vkCreateImageView: a VK_IMAGE_TYPE_3D image requires "
                      "VK_IMAGE_VIEW_TYPE_3D or a 2D/2D_ARRAY view of an "
                      "image created with "
                      "VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT or (2D only) "
                      "VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT (got "
                      "viewType %d)",
                      static_cast<int>(pCreateInfo->viewType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    } else if (volume_view) {
        ICD_ERROR("vkCreateImageView: VK_IMAGE_VIEW_TYPE_3D requires a "
                  "VK_IMAGE_TYPE_3D image");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (one_d_view != one_d_image) {
        ICD_ERROR("vkCreateImageView: 1D views require a VK_IMAGE_TYPE_1D "
                  "image and 1D images require VK_IMAGE_VIEW_TYPE_1D or "
                  "VK_IMAGE_VIEW_TYPE_1D_ARRAY (got viewType %d for image "
                  "type %d)",
                  static_cast<int>(pCreateInfo->viewType),
                  static_cast<int>(img->info.imageType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (block_texel_view_is_uncompressed &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_2D &&
        pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
        ICD_ERROR("vkCreateImageView: uncompressed block-texel views are "
                  "bounded to VK_IMAGE_VIEW_TYPE_2D/2D_ARRAY (got %d)",
                  static_cast<int>(pCreateInfo->viewType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool single_level_view =
        view_3d_2d_array || block_texel_view_is_uncompressed || sliced_view;
    const bool base_mip_ok = r.baseMipLevel < image_mips;
    const uint32_t sliced_effective_depth =
        base_mip_ok
            ? aurora::vk11::maint::image_mip_depth_sized(
                  img->info.extent.depth, r.baseMipLevel)
            : 0u;
    const uint32_t mip_depth_for_view =
        view_3d_2d_array ? sliced_effective_depth : image_layers;
    // VK_REMAINING_MIP_LEVELS / VK_REMAINING_ARRAY_LAYERS select the rest of
    // the image range.  Normalize them before validating and storing the view.
    // A 2D/2D_ARRAY view of a 3D image must still explicitly select one mip
    // level (VUID-VkImageViewCreateInfo-image-04970), while
    // VK_REMAINING_ARRAY_LAYERS is explicitly allowed for its layer range.
    const uint32_t remaining_mips =
        base_mip_ok ? image_mips - r.baseMipLevel : 0u;
    const uint32_t remaining_view_layers =
        view_3d_2d_array ? mip_depth_for_view : image_layers;
    const uint32_t resolved_levels =
        r.levelCount == VK_REMAINING_MIP_LEVELS
            ? remaining_mips
            : r.levelCount;
    const uint32_t resolved_layers =
        r.layerCount == VK_REMAINING_ARRAY_LAYERS
            ? (r.baseArrayLayer < remaining_view_layers
                   ? remaining_view_layers - r.baseArrayLayer
                   : 0u)
            : r.layerCount;
    uint32_t resolved_slice_offset = 0;
    uint32_t resolved_slice_count = 0;
    if (sliced_view) {
        if (!base_mip_ok) {
            ICD_ERROR("vkCreateImageView: sliced view baseMipLevel %u is "
                      "outside the image mip count %u",
                      r.baseMipLevel, image_mips);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (resolved_levels != 1u) {
            ICD_ERROR("vkCreateImageView: VkImageViewSlicedCreateInfoEXT "
                      "requires exactly one mip level in the view (got %u)",
                      static_cast<unsigned>(resolved_levels));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (view_sliced->sliceOffset >= sliced_effective_depth) {
            ICD_ERROR("vkCreateImageView: VkImageViewSlicedCreateInfoEXT "
                      "sliceOffset %u is >= the effective view depth %u",
                      view_sliced->sliceOffset, sliced_effective_depth);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        resolved_slice_offset = view_sliced->sliceOffset;
        if (view_sliced->sliceCount == VK_REMAINING_3D_SLICES_EXT) {
            resolved_slice_count =
                sliced_effective_depth - resolved_slice_offset;
        } else {
            if (view_sliced->sliceCount == 0 ||
                view_sliced->sliceCount >
                    sliced_effective_depth - resolved_slice_offset) {
                ICD_ERROR("vkCreateImageView: VkImageViewSlicedCreateInfoEXT "
                          "sliceOffset %u + sliceCount %u exceeds the "
                          "effective view depth %u (sliceCount must be "
                          "non-zero or VK_REMAINING_3D_SLICES_EXT)",
                          view_sliced->sliceOffset,
                          view_sliced->sliceCount, sliced_effective_depth);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            resolved_slice_count = view_sliced->sliceCount;
        }
        if (resolved_slice_count == 0) {
            ICD_ERROR("vkCreateImageView: sliced view resolved to zero "
                      "slices");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    // Any valid mip/layer subresource range is accepted for 1D/2D/3D and
    // array/cube views (including sampled views with baseMipLevel > 0 or a
    // levelCount subset): the sampled-image descriptor carries the view base
    // mip geometry/ladder and, for arrayed/cube views whose range is not the
    // full image mip ladder, the absolute full-layer byte stride.  Bounded
    // single-level forms (2D/2D_ARRAY views of 3D images, sliced views and
    // uncompressed block-texel views) still require exactly one mip level.
    const bool layer_ok =
        view_3d_2d_array
            ? (aurora::vk11::maint::view_3d_layer_range_ok(
                   mip_depth_for_view, r.baseArrayLayer, resolved_layers) &&
               (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
                resolved_layers == 1u))
            : (r.baseArrayLayer < image_layers && resolved_layers != 0 &&
               resolved_layers <= image_layers - r.baseArrayLayer &&
               (volume_view
                    ? (r.baseArrayLayer == 0 && resolved_layers == 1)
                    : (!array_view ? resolved_layers == 1
                                   : (single_level_view
                                          ? resolved_layers == 1
                                          : true))));
    const bool level_ok =
        resolved_levels != 0 && base_mip_ok &&
        r.baseMipLevel + resolved_levels <= image_mips &&
        (single_level_view ? resolved_levels == 1 : true);
    if (r.aspectMask == 0 || (r.aspectMask & ~allowed_aspect) != 0 ||
        !base_mip_ok || !level_ok || !layer_ok ||
        (view_3d_2d_array &&
         !aurora::vk11::maint::view_3d_layer_range_ok(
             mip_depth_for_view, r.baseArrayLayer, resolved_layers))) {
        ICD_ERROR("vkCreateImageView: unsupported %s subresource (base mip %u, "
                  "levels %u of %u, layers %u+%u of %u; 2D/2D_ARRAY views of "
                  "3D images require levelCount=1 and layers within the mip "
                  "depth (2D_ARRAY also requires "
                  "VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT and 2D views "
                  "require levelCount=1); 3D views select layer 0 only; "
                  "uncompressed "
                  "block-texel views require levelCount=1, layerCount=1)",
                  image_allowed_aspect_mask(img) == VK_IMAGE_ASPECT_COLOR_BIT
                      ? "colour"
                      : "depth/stencil",
                  r.baseMipLevel, static_cast<unsigned>(resolved_levels),
                  image_mips, r.baseArrayLayer,
                  static_cast<unsigned>(resolved_layers),
                  view_3d_2d_array ? mip_depth_for_view : image_layers);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (view_min_lod && view_min_lod_value > 0.0f) {
        const uint32_t last_accessible_mip =
            r.baseMipLevel + resolved_levels - 1u;
        if (!(view_min_lod_value <=
              static_cast<float>(last_accessible_mip))) {
            ICD_ERROR("vkCreateImageView: VkImageViewMinLodCreateInfoEXT "
                      "minLod=%f exceeds the last mipmap level accessible "
                      "to the view (%u = baseMipLevel %u + levelCount %u - 1)",
                      static_cast<double>(view_min_lod_value),
                      last_accessible_mip, r.baseMipLevel,
                      static_cast<unsigned>(resolved_levels));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (block_texel_view_is_uncompressed) {
        if (!aurora::vk11::maint::block_texel_view_subresource_ok(
                true, resolved_levels,
                resolved_layers)) {
            ICD_ERROR("vkCreateImageView: uncompressed block-texel view "
                      "requires levelCount=1 and layerCount=1 (maintenance6 "
                      "multi-layer block-texel views are not advertised)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (is_astc_hdr_image_format(view_format) &&
        (pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_2D ||
         resolved_levels != 1 || r.baseArrayLayer != 0 ||
         resolved_layers != 1)) {
        ICD_ERROR("vkCreateImageView: ASTC HDR SFLOAT views are bounded to a "
                  "single 2D layer/mip");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (is_rgba10x6_format(view_format)) {
        const bool rgba10x6_view_ok =
            pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D ||
            pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
            pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_CUBE ||
            pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        if (!rgba10x6_view_ok || resolved_levels != 1 ||
            r.baseMipLevel != 0 || resolved_layers == 0) {
            ICD_ERROR("vkCreateImageView: R10X6G10X6B10X6A10X6_UNORM_4PACK16 "
                      "views are bounded to single-mip 2D/2D_ARRAY/CUBE/"
                      "CUBE_ARRAY views (1D and 3D views are unsupported)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (cube_view || cube_array_view) {
        if (cube_array_view && !view_dev->image_cube_array) {
            ICD_ERROR("vkCreateImageView: VK_IMAGE_VIEW_TYPE_CUBE_ARRAY "
                      "requires the imageCubeArray feature enabled at device "
                      "creation");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const bool cube_image =
            (img->info.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
        if (!cube_image) {
            ICD_ERROR("vkCreateImageView: CUBE/CUBE_ARRAY views require an "
                      "image created with "
                      "VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const bool sampled_cube_view =
            (view_usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0;
        if ((sampled_cube_view && (r.baseArrayLayer % 6) != 0) ||
            (cube_view && resolved_layers != 6) ||
            (cube_array_view && (resolved_layers % 6) != 0)) {
            ICD_ERROR("vkCreateImageView: sampled cube view baseArrayLayer "
                      "%u must be a multiple of 6; CUBE layerCount must be 6 "
                      "and CUBE_ARRAY layerCount a multiple of 6 (got %u)",
                      r.baseArrayLayer, static_cast<unsigned>(resolved_layers));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    const VkComponentMapping& cm = pCreateInfo->components;
    auto swizzle_ok = [](VkComponentSwizzle s) {
        return s >= VK_COMPONENT_SWIZZLE_IDENTITY &&
               s <= VK_COMPONENT_SWIZZLE_A;
    };
    if (!swizzle_ok(cm.r) || !swizzle_ok(cm.g) || !swizzle_ok(cm.b) ||
        !swizzle_ok(cm.a)) {
        ICD_ERROR("vkCreateImageView: invalid component swizzle "
                  "(r=%d g=%d b=%d a=%d)",
                  static_cast<int>(cm.r), static_cast<int>(cm.g),
                  static_cast<int>(cm.b), static_cast<int>(cm.a));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    bool view_has_ycbcr = false;
    YcbcrConfig view_ycbcr{};
    bool ycbcr_plane_view = false;
    uint32_t ycbcr_plane = 0;
    if (ycbcr_image) {
        const bool ycbcr_arrays_allowed =
            ycbcr_image_arrays_enabled(view_dev);
        const bool ycbcr_view_type_ok =
            pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D ||
            (ycbcr_arrays_allowed &&
             pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
        if (!ycbcr_view_type_ok) {
            ICD_ERROR("vkCreateImageView: YCbCr views are bounded to "
                      "VK_IMAGE_VIEW_TYPE_2D%s (got viewType %d)",
                      ycbcr_arrays_allowed ? " or 2D_ARRAY with "
                                             "ycbcrImageArrays"
                                           : "",
                      static_cast<int>(pCreateInfo->viewType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (create_aspect == VK_IMAGE_ASPECT_COLOR_BIT) {
            if (view_format != img->info.format) {
                ICD_ERROR("vkCreateImageView: YCbCr COLOR aspect view format "
                          "%d must equal image format %d",
                          static_cast<int>(view_format),
                          static_cast<int>(img->info.format));
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            if (ycbcr_info) {
                if (ycbcr_info->conversion == VK_NULL_HANDLE) {
                    ICD_ERROR("vkCreateImageView: "
                              "VkSamplerYcbcrConversionInfo conversion must "
                              "not be VK_NULL_HANDLE");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                VkSamplerYcbcrConversion_T* conv =
                    reinterpret_cast<VkSamplerYcbcrConversion_T*>(
                        ycbcr_info->conversion);
                if (!is_obj(&conv->h, ObjType::SamplerYcbcrConversion) ||
                    conv->device != view_dev) {
                    ICD_ERROR("vkCreateImageView: invalid YCbCr conversion "
                              "handle or wrong device");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (conv->config.format != img->info.format) {
                    ICD_ERROR("vkCreateImageView: conversion format %d does "
                              "not match image format %d",
                              static_cast<int>(conv->config.format),
                              static_cast<int>(img->info.format));
                    return VK_ERROR_FORMAT_NOT_SUPPORTED;
                }
                view_has_ycbcr = true;
                view_ycbcr = conv->config;
            } else if (((img->info.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0) ||
                       ((view_usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0)) {
                ICD_ERROR("vkCreateImageView: YCbCr sampled image COLOR "
                          "aspect views require "
                          "VkSamplerYcbcrConversionInfo");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!ycbcr_component_mapping_identity(cm)) {
                ICD_ERROR("vkCreateImageView: YCbCr COLOR aspect image views "
                          "require the identity component mapping");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        } else if (ycbcr_plane_aspect) {
            if (pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_2D) {
                ICD_ERROR("vkCreateImageView: YCbCr plane views are bounded "
                          "to single-layer VK_IMAGE_VIEW_TYPE_2D (got "
                          "viewType %d)",
                          static_cast<int>(pCreateInfo->viewType));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (!ycbcr_plane_candidate) {
                ICD_ERROR("vkCreateImageView: YCbCr plane %u view format %d "
                          "must be compatible with the plane format %d",
                          ycbcr_plane_idx, static_cast<int>(view_format),
                          static_cast<int>(ycbcr_plane_format));
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            if (ycbcr_info) {
                ICD_ERROR("vkCreateImageView: "
                          "VkSamplerYcbcrConversionInfo is only valid on a "
                          "COLOR aspect view, not a PLANE_%u view",
                          ycbcr_plane_idx);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            ycbcr_plane_view = true;
            ycbcr_plane = ycbcr_plane_idx;
        } else {
            ICD_ERROR("vkCreateImageView: YCbCr image view aspect 0x%x "
                      "must be COLOR or exactly one present PLANE_N bit",
                      static_cast<unsigned>(create_aspect));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    } else if (ycbcr_info) {
        ICD_ERROR("vkCreateImageView: VkSamplerYcbcrConversionInfo is only "
                  "valid on YCbCr image views");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkImageView_T* v = new_obj_alloc<VkImageView_T>(pAllocator);
    if (!v) return VK_ERROR_OUT_OF_HOST_MEMORY;
    v->h.type = ObjType::ImageView;
    v->device = view_dev;
    v->image = img;
    v->format = pCreateInfo->format;
    v->view_type = pCreateInfo->viewType;
    v->components = cm;
    v->base_mip_level = r.baseMipLevel;
    v->mip_levels = r.levelCount ? resolved_levels : 1;
    v->min_lod = view_min_lod_value;
    v->base_array_layer = r.baseArrayLayer;
    v->layer_count = r.layerCount ? resolved_layers : 1;
    v->aspect_mask = r.aspectMask;
    v->sliced = sliced_view;
    v->slice_offset = sliced_view ? resolved_slice_offset : 0;
    v->slice_count = sliced_view ? resolved_slice_count : 0;
    v->block_texel_view = block_texel_view_is_uncompressed;
    v->usage = view_usage;
    v->usage_override = has_view_usage_info;
    v->has_ycbcr = view_has_ycbcr;
    v->ycbcr = view_ycbcr;
    v->ycbcr_plane_view = ycbcr_plane_view;
    v->ycbcr_plane = ycbcr_plane;
    v->astc_decode_mode =
        view_astc_decode ? view_astc_decode->decodeMode : VK_FORMAT_UNDEFINED;
    *pView = reinterpret_cast<VkImageView>(v);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyImageView(VkDevice device, VkImageView imageView,
                   const VkAllocationCallbacks* pAllocator) {
    if (!valid_device(device) || !imageView) return;
    (void)pAllocator;
    VkImageView_T* v = reinterpret_cast<VkImageView_T*>(imageView);
    if (is_obj(&v->h, ObjType::ImageView)) free_obj(v);
}

// Shared layout computation used by both vkGetImageSubresourceLayout and the
// extensible vkGetImageSubresourceLayout2EXT/KHR entry points.  Writes only to
// *out on success so callers can preserve no-write-on-failure semantics.
static bool compute_image_subresource_layout(
    const VkImage_T* img, const VkImageSubresource* pSubresource,
    VkSubresourceLayout* out, const char* api) {
    if (!img || !pSubresource || !out) return false;
    VkSubresourceLayout layout{};
    const VkImageAspectFlags allowed_aspect = image_allowed_aspect_mask(img);
    const uint32_t mips = img->info.mipLevels ? img->info.mipLevels : 1;
    const uint32_t layers = image_array_layers(img);
    if (is_ycbcr_planar_format(img->info.format)) {
        const bool plane2_ok =
            is_ycbcr_3plane_format(img->info.format) &&
            pSubresource->aspectMask == VK_IMAGE_ASPECT_PLANE_2_BIT;
        if (pSubresource->mipLevel != 0 ||
            pSubresource->arrayLayer >= layers ||
            (pSubresource->aspectMask != VK_IMAGE_ASPECT_PLANE_0_BIT &&
             pSubresource->aspectMask != VK_IMAGE_ASPECT_PLANE_1_BIT &&
             !plane2_ok)) {
            ICD_ERROR("%s: YCbCr images require "
                      "PLANE_0_BIT/PLANE_1_BIT (or PLANE_2_BIT for 3-plane) "
                      "aspect, mip 0 and a layer in 0..%u", api,
                      layers - 1);
            return false;
        }
        const uint32_t plane =
            pSubresource->aspectMask == VK_IMAGE_ASPECT_PLANE_1_BIT
                ? 1u
                : (plane2_ok ? 2u : 0u);
        const uint32_t w = img->info.extent.width;
        const uint32_t h = img->info.extent.height;
        layout.offset =
            static_cast<uint64_t>(pSubresource->arrayLayer) *
                image_layer_size(img) +
            ycbcr_plane_internal_offset(img->info.format, w, h, plane);
        layout.rowPitch = ycbcr_plane_row_pitch(img->info.format, plane, w);
        layout.size = ycbcr_plane_size(img, plane);
        layout.arrayPitch = image_layer_size(img);
        layout.depthPitch = ycbcr_plane_size(img, plane);
        *out = layout;
        return true;
    }
    if (pSubresource->aspectMask == 0 ||
        (pSubresource->aspectMask & ~allowed_aspect) != 0 ||
        pSubresource->mipLevel >= mips ||
        pSubresource->arrayLayer >= layers) {
        ICD_ERROR("%s: mip level must be 0..%u and "
                  "layer 0..%u of the image's aspect",
                  api, mips - 1, layers - 1);
        return false;
    }
    const uint32_t mip = pSubresource->mipLevel;
    const uint64_t off = image_subresource_offset(
        img, pSubresource->arrayLayer, mip);
    layout.offset = off;
    layout.rowPitch = image_mip_pitch(img, mip);
    if (img->info.imageType == VK_IMAGE_TYPE_3D) {
        // Volume contract: each mip packs its depth_i z-slices tightly; a
        // slice is rowPitch * blockRows bytes and depthPitch is that stride.
        // arrayPitch is unused for 3D images (0).
        layout.size = image_mip_size(img, mip);
        layout.arrayPitch = 0;
        layout.depthPitch = image_mip_slice_size(img, mip);
    } else {
        layout.size = image_mip_slice_size(img, mip);
        layout.arrayPitch = image_layer_size(img);
        layout.depthPitch = image_layer_size(img);
    }
    *out = layout;
    return true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageSubresourceLayout(
    VkDevice device, VkImage image, const VkImageSubresource* pSubresource,
    VkSubresourceLayout* pLayout) {
    if (!valid_device(device) || !pLayout) return;
    std::memset(pLayout, 0, sizeof *pLayout);
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (!is_obj(&img->h, ObjType::Image) || !pSubresource) return;
    VkSubresourceLayout layout{};
    if (!compute_image_subresource_layout(
            img, pSubresource, &layout, "vkGetImageSubresourceLayout"))
        return;
    *pLayout = layout;
}

static bool parse_layout2_output_pnext(
    VkDevice_T* dev, VkSubresourceLayout2KHR* pLayout,
    VkImageCompressionPropertiesEXT** out_props, const char* api) {
    *out_props = nullptr;
    int chain_count = 0;
    for (VkBaseOutStructure* s =
             reinterpret_cast<VkBaseOutStructure*>(pLayout->pNext);
         s;) {
        VkBaseOutStructure* next = s->pNext;
        if (++chain_count > 64) {
            ICD_ERROR("%s: malformed or cyclic output pNext chain", api);
            return false;
        }
        if (s->sType ==
            VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT) {
            if (!image_compression_control_feature_enabled(dev)) {
                ICD_ERROR("%s: VkImageCompressionPropertiesEXT requires the "
                          "enabled VK_EXT_image_compression_control "
                          "extension and imageCompressionControl feature",
                          api);
                return false;
            }
            if (*out_props) {
                ICD_ERROR("%s: duplicate VkImageCompressionPropertiesEXT in "
                          "pNext", api);
                return false;
            }
            *out_props =
                reinterpret_cast<VkImageCompressionPropertiesEXT*>(s);
            s = next;
            continue;
        }
        // Host image copy (VkSubresourceHostMemcpySizeEXT) is not advertised;
        // reject unknown/unavailable output structures loudly.
        ICD_ERROR("%s: unsupported output pNext structure sType %u", api,
                  static_cast<unsigned>(s->sType));
        return false;
    }
    return true;
}

static void get_image_subresource_layout2_impl(
    VkDevice device, VkImage image,
    const VkImageSubresource2KHR* pSubresource,
    VkSubresourceLayout2KHR* pLayout, const char* api, bool khr_entry) {
    if (!valid_device(device) || !image || !pSubresource || !pLayout) {
        ICD_ERROR("%s: invalid or null argument", api);
        return;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    const bool compression_ok =
        image_compression_control_feature_enabled(dev);
    if (!compression_ok &&
        !(khr_entry && maintenance5_extension_enabled(dev))) {
        ICD_ERROR("%s: requires the enabled VK_EXT_image_compression_control "
                  "extension and imageCompressionControl feature or the "
                  "VK_KHR_maintenance5 extension",
                  api);
        return;
    }
    if (pSubresource->sType !=
        VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2_KHR) {
        ICD_ERROR("%s: bad VkImageSubresource2KHR sType", api);
        return;
    }
    // VUID-VkImageSubresource2KHR-pNext-pNext requires pNext to be NULL.
    if (pSubresource->pNext != nullptr) {
        ICD_ERROR("%s: VkImageSubresource2KHR pNext must be NULL", api);
        return;
    }
    if (pLayout->sType != VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_KHR) {
        ICD_ERROR("%s: bad VkSubresourceLayout2KHR sType", api);
        return;
    }
    VkImageCompressionPropertiesEXT* compression_props = nullptr;
    if (!parse_layout2_output_pnext(dev, pLayout, &compression_props, api))
        return;
    VkImage_T* img = reinterpret_cast<VkImage_T*>(image);
    if (!is_obj(&img->h, ObjType::Image) || img->device != dev) {
        ICD_ERROR("%s: invalid image or image is not owned by device", api);
        return;
    }
    const VkImageAspectFlags aspect =
        pSubresource->imageSubresource.aspectMask;
    if (aspect != 0 && (aspect & (aspect - 1u)) != 0) {
        ICD_ERROR("%s: aspectMask must only have a single bit set "
                  "(VUID-vkGetImageSubresourceLayout2KHR-aspectMask-00997)",
                  api);
        return;
    }
    VkSubresourceLayout computed{};
    if (!compute_image_subresource_layout(
            img, &pSubresource->imageSubresource, &computed, api))
        return;
    // Commit only after every check and layout computation succeeds.
    pLayout->subresourceLayout = computed;
    if (compression_props) {
        // The image backing is flat/uncompressed: both lossless and fixed-rate
        // compression are absent, so the spec value is DISABLED (no
        // compression) with NONE fixed-rate bits.
        compression_props->imageCompressionFlags =
            VK_IMAGE_COMPRESSION_DISABLED_EXT;
        compression_props->imageCompressionFixedRateFlags =
            VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageSubresourceLayout2EXT(
    VkDevice device, VkImage image,
    const VkImageSubresource2KHR* pSubresource,
    VkSubresourceLayout2KHR* pLayout) {
    get_image_subresource_layout2_impl(
        device, image, pSubresource, pLayout,
        "vkGetImageSubresourceLayout2EXT", false);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageSubresourceLayout2KHR(
    VkDevice device, VkImage image,
    const VkImageSubresource2KHR* pSubresource,
    VkSubresourceLayout2KHR* pLayout) {
    get_image_subresource_layout2_impl(
        device, image, pSubresource, pLayout,
        "vkGetImageSubresourceLayout2KHR", true);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceImageSubresourceLayoutKHR(
    VkDevice device, const VkDeviceImageSubresourceInfoKHR* pInfo,
    VkSubresourceLayout2KHR* pLayout) {
    if (!valid_device(device) || !pInfo || !pLayout) {
        ICD_ERROR("vkGetDeviceImageSubresourceLayoutKHR: invalid or null "
                  "argument");
        return;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    if (!maintenance5_extension_enabled(dev)) {
        ICD_ERROR("vkGetDeviceImageSubresourceLayoutKHR: requires "
                  "VK_KHR_maintenance5 to be enabled");
        return;
    }
    if (pInfo->sType !=
        VK_STRUCTURE_TYPE_DEVICE_IMAGE_SUBRESOURCE_INFO_KHR) {
        ICD_ERROR("vkGetDeviceImageSubresourceLayoutKHR: bad "
                  "VkDeviceImageSubresourceInfoKHR sType");
        return;
    }
    if (pInfo->pNext != nullptr) {
        ICD_ERROR("vkGetDeviceImageSubresourceLayoutKHR: "
                  "VkDeviceImageSubresourceInfoKHR pNext must be NULL");
        return;
    }
    if (!pInfo->pCreateInfo || !pInfo->pSubresource) {
        ICD_ERROR("vkGetDeviceImageSubresourceLayoutKHR: null pCreateInfo or "
                  "pSubresource");
        return;
    }
    if (pInfo->pSubresource->sType !=
        VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2_KHR) {
        ICD_ERROR("vkGetDeviceImageSubresourceLayoutKHR: bad "
                  "VkImageSubresource2KHR sType");
        return;
    }
    if (pInfo->pSubresource->pNext != nullptr) {
        ICD_ERROR("vkGetDeviceImageSubresourceLayoutKHR: "
                  "VkImageSubresource2KHR pNext must be NULL");
        return;
    }
    if (pLayout->sType != VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_KHR) {
        ICD_ERROR("vkGetDeviceImageSubresourceLayoutKHR: bad "
                  "VkSubresourceLayout2KHR sType");
        return;
    }
    VkImageCompressionPropertiesEXT* compression_props = nullptr;
    if (!parse_layout2_output_pnext(
            dev, pLayout, &compression_props,
            "vkGetDeviceImageSubresourceLayoutKHR"))
        return;
    const VkImageAspectFlags aspect =
        pInfo->pSubresource->imageSubresource.aspectMask;
    if (aspect != 0 && (aspect & (aspect - 1u)) != 0) {
        ICD_ERROR("vkGetDeviceImageSubresourceLayoutKHR: aspectMask must only "
                  "have a single bit set "
                  "(VUID-VkDeviceImageSubresourceInfo-aspectMask-00997)");
        return;
    }
    // Validate the create info and derive the exact layout through the same
    // image-create/layout machinery used for a real image, then release the
    // temporary object without binding memory.
    VkImage temp_image = VK_NULL_HANDLE;
    const VkResult cr =
        vkCreateImage(device, pInfo->pCreateInfo, nullptr, &temp_image);
    if (cr != VK_SUCCESS || !temp_image) {
        ICD_ERROR("vkGetDeviceImageSubresourceLayoutKHR: invalid or "
                  "unsupported image create info (VkResult %d)",
                  static_cast<int>(cr));
        return;
    }
    VkImage_T* img = reinterpret_cast<VkImage_T*>(temp_image);
    VkSubresourceLayout computed{};
    const bool ok = compute_image_subresource_layout(
        img, &pInfo->pSubresource->imageSubresource, &computed,
        "vkGetDeviceImageSubresourceLayoutKHR");
    vkDestroyImage(device, temp_image, nullptr);
    if (!ok) return;
    pLayout->subresourceLayout = computed;
    if (compression_props) {
        compression_props->imageCompressionFlags =
            VK_IMAGE_COMPRESSION_DISABLED_EXT;
        compression_props->imageCompressionFixedRateFlags =
            VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
    }
}
