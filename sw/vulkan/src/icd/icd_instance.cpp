// Instance creation and physical-device queries.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"
#include <aurora/tex_formats.hpp>

// ---------------------------------------------------------------------------
// Instance
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateInstanceVersion(uint32_t* pApiVersion) {
    if (!pApiVersion) return VK_ERROR_INITIALIZATION_FAILED;
    const uint32_t api_version = effective_api_version();
    if (!api_version) return VK_ERROR_INITIALIZATION_FAILED;
    *pApiVersion = api_version;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateInstanceExtensionProperties(const char* pLayerName,
                                       uint32_t* pPropertyCount,
                                       VkExtensionProperties* pProperties) {
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    const uint32_t api = effective_api_version();
    const auto extensions =
        aurora_icd::advertised_instance_extensions(api ? api : kApiVersion);
    const uint32_t count = static_cast<uint32_t>(extensions.size());
    if (!pProperties) {
        *pPropertyCount = count;
        return VK_SUCCESS;
    }
    const uint32_t n = *pPropertyCount < count ? *pPropertyCount : count;
    for (uint32_t i = 0; i < n; ++i) {
        std::memset(&pProperties[i], 0, sizeof pProperties[i]);
        std::snprintf(pProperties[i].extensionName,
                      sizeof pProperties[i].extensionName, "%s",
                      extensions[i]->name);
        pProperties[i].specVersion = extensions[i]->spec_version;
    }
    *pPropertyCount = n;
    return n < count ? VK_INCOMPLETE : VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateInstanceLayerProperties(uint32_t* pPropertyCount,
                                   VkLayerProperties* pProperties) {
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    *pPropertyCount = 0;
    (void)pProperties;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateInstance(const VkInstanceCreateInfo* pCreateInfo,
                 const VkAllocationCallbacks* pAllocator, VkInstance* pInstance) {
    aurora::trace::Span trace_span(
        "vkCreateInstance",
        aurora::trace::Args()
            .num("extensionCount",
                 pCreateInfo ? pCreateInfo->enabledExtensionCount : 0)
            .num("layerCount",
                 pCreateInfo ? pCreateInfo->enabledLayerCount : 0));
    (void)pAllocator;
    if (!pCreateInfo || !pInstance) {
        trace_span.arg(aurora::trace::Args().str("result", "invalid-args"));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO) {
        ICD_ERROR("vkCreateInstance: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->enabledLayerCount > 0) {
        ICD_ERROR("vkCreateInstance: instance layers are not supported");
        return VK_ERROR_LAYER_NOT_PRESENT;
    }
    std::set<std::string> instance_extensions;
    bool device_group_creation = false;
    if (pCreateInfo->enabledExtensionCount > 0 &&
        !pCreateInfo->ppEnabledExtensionNames) {
        ICD_ERROR("vkCreateInstance: null ppEnabledExtensionNames");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t profile_api = effective_api_version();
    for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
        const char* name = pCreateInfo->ppEnabledExtensionNames[i];
        if (!aurora_icd::find_instance_extension(
                name, profile_api ? profile_api : kApiVersion)) {
            ICD_ERROR("vkCreateInstance: instance extension '%s' is not "
                      "supported", name);
            return VK_ERROR_EXTENSION_NOT_PRESENT;
        }
        instance_extensions.insert(name);
        if (std::strcmp(name, "VK_KHR_device_group_creation") == 0)
            device_group_creation = true;
    }
    uint32_t requested = VK_API_VERSION_1_0;
    if (pCreateInfo->pApplicationInfo &&
        pCreateInfo->pApplicationInfo->apiVersion != 0)
        requested = pCreateInfo->pApplicationInfo->apiVersion;
    const uint32_t effective_api = effective_api_version();
    if (!effective_api) return VK_ERROR_INITIALIZATION_FAILED;
    // Vulkan 1.1 and later never report VK_ERROR_INCOMPATIBLE_DRIVER for an
    // unsupported/invalid requested apiVersion: the version is negotiated
    // down to the supported version.  A 1.0 profile retains the 1.0 error.
    if ((VK_VERSION_MAJOR(requested) > 1 ||
         (VK_VERSION_MAJOR(requested) == 1 &&
          VK_VERSION_MINOR(requested) > 3)) &&
        effective_api < VK_API_VERSION_1_1) {
        ICD_ERROR("vkCreateInstance: apiVersion %u.%u is newer than 1.3",
                  VK_VERSION_MAJOR(requested), VK_VERSION_MINOR(requested));
        return VK_ERROR_INCOMPATIBLE_DRIVER;
    }
    // The override caps the negotiated instance API version.  dEQP's
    // framework probes an instance at its compiled-in maximum (1.3 here)
    // before inspecting VkPhysicalDeviceProperties::apiVersion, so a newer
    // request under AURORA_VK_FORCE_API_VERSION is clamped rather than
    // rejected; the CTS then derives usedApiVersion from the capped device
    // version and creates its real instance/device at that version.
    const uint32_t requested_minor = VK_VERSION_MINOR(requested);
    const uint32_t effective_minor = VK_VERSION_MINOR(effective_api);
    const uint32_t negotiated =
        (VK_VERSION_MAJOR(requested) > VK_VERSION_MAJOR(effective_api) ||
         (VK_VERSION_MAJOR(requested) == VK_VERSION_MAJOR(effective_api) &&
          requested_minor > effective_minor))
            ? effective_api
            : requested;
    const bool core_1_1 = negotiated >= VK_API_VERSION_1_1;
    static const std::set<std::string> kNoDeviceExtensions;
    for (const std::string& ext : instance_extensions) {
        std::string missing;
        if (!aurora_icd::extension_dependencies_satisfied(
                ext.c_str(), negotiated, instance_extensions,
                kNoDeviceExtensions, &missing)) {
            ICD_ERROR("vkCreateInstance: instance extension '%s' requires "
                      "'%s'", ext.c_str(), missing.c_str());
            return VK_ERROR_EXTENSION_NOT_PRESENT;
        }
    }
    VkInstance_T* inst = new_obj_alloc<VkInstance_T>(pAllocator);
    if (!inst) return VK_ERROR_OUT_OF_HOST_MEMORY;
    inst->h.type = ObjType::Instance;
    inst->api_version = negotiated;
    inst->enabled_extensions = std::move(instance_extensions);
    inst->device_group_creation_enabled = device_group_creation;
    VkPhysicalDevice_T* base_pd = physical_device();
    VkPhysicalDevice_T* pd =
        new_obj_alloc<VkPhysicalDevice_T>(pAllocator, *base_pd);
    if (!pd) {
        free_obj(inst);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    pd->h.type = ObjType::PhysicalDevice;
    pd->instance_api_version = negotiated;
    pd->instance_extensions = inst->enabled_extensions;
    pd->external_memory_capabilities =
        core_1_1 ||
        inst->enabled_extensions.count(
            "VK_KHR_external_memory_capabilities") != 0;
    pd->device_group_creation_enabled = device_group_creation;
    inst->physical_device = pd;
    *pInstance = reinterpret_cast<VkInstance>(inst);
    trace_span.arg(aurora::trace::Args()
                       .u64("instance", reinterpret_cast<uintptr_t>(inst))
                       .num("apiVersion", negotiated));
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_instance(instance)) return;
    VkInstance_T* inst = reinterpret_cast<VkInstance_T*>(instance);
    if (inst->physical_device) {
        free_obj(inst->physical_device);
        inst->physical_device = nullptr;
    }
    free_obj(inst);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumeratePhysicalDevices(VkInstance instance, uint32_t* pPhysicalDeviceCount,
                           VkPhysicalDevice* pPhysicalDevices) {
    if (!valid_instance(instance) || !pPhysicalDeviceCount)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!pPhysicalDevices) {
        *pPhysicalDeviceCount = 1;
        return VK_SUCCESS;
    }
    if (*pPhysicalDeviceCount < 1) {
        *pPhysicalDeviceCount = 0;
        return VK_INCOMPLETE;
    }
    VkInstance_T* inst = reinterpret_cast<VkInstance_T*>(instance);
    pPhysicalDevices[0] = reinterpret_cast<VkPhysicalDevice>(
        inst->physical_device ? inst->physical_device : physical_device());
    *pPhysicalDeviceCount = 1;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumeratePhysicalDeviceGroups(VkInstance instance,
                               uint32_t* pPhysicalDeviceGroupCount,
                               VkPhysicalDeviceGroupProperties*
                                   pPhysicalDeviceGroupProperties) {
    if (!valid_instance(instance) || !pPhysicalDeviceGroupCount)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkInstance_T* inst = reinterpret_cast<VkInstance_T*>(instance);
    if (inst->api_version < VK_API_VERSION_1_1 &&
        !inst->device_group_creation_enabled) {
        ICD_ERROR("vkEnumeratePhysicalDeviceGroups: requires Vulkan 1.1 or "
                  "VK_KHR_device_group_creation");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!pPhysicalDeviceGroupProperties) {
        *pPhysicalDeviceGroupCount = 1;
        return VK_SUCCESS;
    }
    if (*pPhysicalDeviceGroupCount < 1) {
        *pPhysicalDeviceGroupCount = 0;
        return VK_INCOMPLETE;
    }
    // Bounded single-device group: one physical device, device index 0 only,
    // no subset allocation across multiple devices.
    VkPhysicalDeviceGroupProperties& out =
        pPhysicalDeviceGroupProperties[0];
    std::memset(&out, 0, sizeof out);
    out.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
    out.physicalDeviceCount = 1;
    out.physicalDevices[0] = reinterpret_cast<VkPhysicalDevice>(
        inst->physical_device ? inst->physical_device : physical_device());
    out.subsetAllocation = VK_FALSE;
    *pPhysicalDeviceGroupCount = 1;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumeratePhysicalDeviceGroupsKHR(VkInstance instance,
                                   uint32_t* pPhysicalDeviceGroupCount,
                                   VkPhysicalDeviceGroupProperties*
                                       pPhysicalDeviceGroupProperties) {
    return vkEnumeratePhysicalDeviceGroups(instance, pPhysicalDeviceGroupCount,
                                           pPhysicalDeviceGroupProperties);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures* pFeatures) {
    if (!pFeatures) return;
    std::memset(pFeatures, 0, sizeof *pFeatures);
    if (is_obj(reinterpret_cast<ObjHeader*>(physicalDevice),
               ObjType::PhysicalDevice))
        *pFeatures = g_physical.features;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties* pProperties) {
    if (!pProperties) return;
    if (is_obj(reinterpret_cast<ObjHeader*>(physicalDevice),
               ObjType::PhysicalDevice))
        *pProperties = g_physical.props;
    else
        std::memset(pProperties, 0, sizeof *pProperties);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice physicalDevice, uint32_t* pQueueFamilyPropertyCount,
    VkQueueFamilyProperties* pQueueFamilyProperties) {
    if (!pQueueFamilyPropertyCount) return;
    if (!pQueueFamilyProperties) {
        *pQueueFamilyPropertyCount = 1;
        return;
    }
    const uint32_t n = *pQueueFamilyPropertyCount < 1 ? 0u : 1u;
    if (n == 1) pQueueFamilyProperties[0] = g_physical.queue_family;
    *pQueueFamilyPropertyCount = n;
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceMemoryProperties* pMemoryProperties) {
    if (!pMemoryProperties) return;
    *pMemoryProperties = g_physical.memory;
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties(
    VkPhysicalDevice physicalDevice, VkFormat format,
    VkFormatProperties* pFormatProperties) {
    if (!pFormatProperties) return;
    uint32_t api = kApiVersion;
    const auto* pd =
        reinterpret_cast<const VkPhysicalDevice_T*>(physicalDevice);
    if (pd && is_obj(&pd->h, ObjType::PhysicalDevice))
        api = pd->instance_api_version;
    compute_format_properties_for_api(format, api, pFormatProperties);
}

static VkResult query_image_format_properties_impl(
    VkFormat format, VkImageType type, VkImageTiling tiling,
    VkImageUsageFlags usage, VkImageCreateFlags flags,
    const std::vector<VkFormat>* format_list, uint32_t api_version,
    VkImageFormatProperties* pImageFormatProperties) {
    if (!pImageFormatProperties) return VK_ERROR_INITIALIZATION_FAILED;
    std::memset(pImageFormatProperties, 0, sizeof *pImageFormatProperties);
    (void)api_version;  // 2-plane 4:4:4 query support is extension/core-wide
    VkImageFormatProperties out{};
    const VkImageCreateFlags allowed_flags =
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
        VK_IMAGE_CREATE_PROTECTED_BIT |
        VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
        VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
        VK_IMAGE_CREATE_ALIAS_BIT |
        VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
        VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
        VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
    const bool volume_query = type == VK_IMAGE_TYPE_3D;
    const bool one_d_query = type == VK_IMAGE_TYPE_1D;
    if (!is_supported_image_format(format) ||
        (type != VK_IMAGE_TYPE_1D && type != VK_IMAGE_TYPE_2D &&
         type != VK_IMAGE_TYPE_3D) ||
        (tiling != VK_IMAGE_TILING_LINEAR &&
         tiling != VK_IMAGE_TILING_OPTIMAL) ||
        (flags & ~allowed_flags) != 0) {
        ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: format %d / "
                 "type %d / tiling %d / usage 0x%x / flags 0x%x is outside "
                 "the graphics subset",
                 static_cast<int>(format), static_cast<int>(type),
                 static_cast<int>(tiling), static_cast<unsigned>(usage),
                 static_cast<unsigned>(flags));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const bool query_array_compatible =
        (flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) != 0;
    const bool query_view_compatible =
        (flags & VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) != 0;
    const bool query_block_texel =
        (flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) != 0;
    // VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT is not advertised:
    // this ICD only exposes a single-physical-device group, where
    // VUID-VkImageCreateInfo-physicalDeviceCount-01421 forbids the flag.
    if (query_array_compatible && type != VK_IMAGE_TYPE_3D) {
        ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: "
                 "VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT requires a 3D "
                 "image type");
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (query_view_compatible && type != VK_IMAGE_TYPE_3D) {
        ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: "
                 "VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT requires a 3D "
                 "image type (VUID-VkImageCreateInfo-flags-07755)");
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (query_block_texel &&
        (!is_compressed_image_format(format) ||
         is_ycbcr_packed_422_format(format) ||
         is_astc_hdr_image_format(format) ||
         (flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) == 0 ||
         type != VK_IMAGE_TYPE_2D)) {
        ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: "
                 "VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT requires a "
                 "compressed 2D image with MUTABLE_FORMAT");
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const std::vector<VkFormat> empty_list;
    const std::vector<VkFormat>& list =
        format_list ? *format_list : empty_list;
    if (!list.empty()) {
        VkImageFormatListCreateInfo fl{};
        fl.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
        fl.viewFormatCount = static_cast<uint32_t>(list.size());
        fl.pViewFormats = list.data();
        std::string diag;
        if (!validate_view_format_list(format, type, flags, fl, &diag)) {
            ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: %s",
                     diag.c_str());
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    const std::vector<VkFormat> view_formats =
        collect_view_formats(format, type, flags, list);
    const bool extended_usage =
        (flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) != 0;
    const bool cube_flags =
        (flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
    if (cube_flags && type != VK_IMAGE_TYPE_2D) {
        ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: CUBE_COMPATIBLE "
                 "requires VK_IMAGE_TYPE_2D");
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    auto usage_supported = [&](bool one_d) -> bool {
        if (extended_usage) {
            // Depth/stencil formats are compatible only with themselves; keep
            // the bounded combined-usage role rules (e.g. D16 shadow vs depth)
            // intact rather than allowing an invalid mix through a view.
            if (format_is_depth_stencil_compat(format))
                return is_supported_image_usage(format, usage);
            return extended_usage_supported(view_formats, usage);
        }
        return one_d ? is_supported_1d_image_usage(format, usage)
                     : is_supported_image_usage(format, usage);
    };
    if (one_d_query) {
        if (!is_1d_image_format(format) || !usage_supported(true)) {
            ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: 1D query "
                     "format %d / usage 0x%x / flags 0x%x is outside the "
                     "bounded uncompressed sampled/transfer/colour-attachment/"
                     "storage 1D subset",
                     static_cast<int>(format), static_cast<unsigned>(usage),
                     static_cast<unsigned>(flags));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        out.maxExtent = {4096, 1, 1};
        const bool one_d_mips_bounded =
            format_single_mip_for_usage(format, usage) ||
            (usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
        out.maxMipLevels =
            one_d_mips_bounded ? 1u : max_mip_levels_for(4096, 1);
        out.maxArrayLayers =
            (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0
                ? 1u
                : kMaxImageArrayLayers;
        out.sampleCounts = VK_SAMPLE_COUNT_1_BIT;
        out.maxResourceSize = kMaxImageResourceSize;
        *pImageFormatProperties = out;
        return VK_SUCCESS;
    }
    if (!usage_supported(false)) {
        ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: format %d / "
                 "tiling %d / usage 0x%x is outside the graphics subset",
                 static_cast<int>(format), static_cast<int>(tiling),
                 static_cast<unsigned>(usage));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    if (is_ycbcr_conversion_format(format)) {
        if (type != VK_IMAGE_TYPE_2D ||
            (flags & ~(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                       VK_IMAGE_CREATE_ALIAS_BIT)) != 0) {
            ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: YCbCr "
                     "format %d requires a 2D non-cube image with flags 0, "
                     "MUTABLE_FORMAT or ALIAS", static_cast<int>(format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        out.maxExtent = {4096, 4096, 1};
        out.maxMipLevels = 1;
        out.maxArrayLayers = kMaxImageArrayLayers;
        out.sampleCounts = VK_SAMPLE_COUNT_1_BIT;
        out.maxResourceSize = kMaxImageResourceSize;
        *pImageFormatProperties = out;
        return VK_SUCCESS;
    }
    if (is_astc_hdr_image_format(format)) {
        // 2D single-layer single-mip nearest sampled/transfer only.
        if (type != VK_IMAGE_TYPE_2D || cube_flags) {
            ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: ASTC HDR "
                     "format %d requires a non-arrayed 2D non-cube image",
                     static_cast<int>(format));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        out.maxExtent = {4096, 4096, 1};
        out.maxMipLevels = 1;
        out.maxArrayLayers = 1;
        out.sampleCounts = VK_SAMPLE_COUNT_1_BIT;
        out.maxResourceSize = kMaxImageResourceSize;
        *pImageFormatProperties = out;
        return VK_SUCCESS;
    }
    if (is_rgba10x6_format(format)) {
        // VK_EXT_rgba10x6_formats bounded 2D/2D-array/cube single-mip
        // sampled/transfer-only surface.  Sampled 4x/8x MSAA is available on
        // non-cube 2D images on both tilings (the sampled image layout is
        // linear in memory); cube-compatible images are single-sampled.
        const VkImageCreateFlags allowed_rgba10x6_flags =
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
            VK_IMAGE_CREATE_PROTECTED_BIT |
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
            VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
            VK_IMAGE_CREATE_ALIAS_BIT;
        const VkImageUsageFlags allowed_rgba10x6_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (type != VK_IMAGE_TYPE_2D ||
            (flags & ~allowed_rgba10x6_flags) != 0 ||
            usage == 0 || (usage & ~allowed_rgba10x6_usage) != 0) {
            ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: R10X6G10X6"
                     "B10X6A10X6_UNORM_4PACK16 requires a 2D image, "
                     "flags=CUBE_COMPATIBLE/MUTABLE_FORMAT/EXTENDED_USAGE/"
                     "PROTECTED/ALIAS and SAMPLED/TRANSFER_SRC/TRANSFER_DST "
                     "usage");
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        out.maxExtent = {4096, 4096, 1};
        out.maxMipLevels = 1;
        out.maxArrayLayers = cube_flags ? 60u : kMaxImageArrayLayers;
        out.sampleCounts =
            !cube_flags && (usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0
                ? (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
                   VK_SAMPLE_COUNT_8_BIT)
                : VK_SAMPLE_COUNT_1_BIT;
        out.maxResourceSize = kMaxImageResourceSize;
        *pImageFormatProperties = out;
        return VK_SUCCESS;
    }
    const bool depth_format = is_depth_image_format(format);
    auto volume_mip_levels = [&]() -> uint32_t {
        const bool bounded = format_single_mip_for_usage(format, usage);
        return bounded
                   ? 1u
                   : max_mip_levels_for(4096, 4096,
                                        aurora::abi::TEXTURE_MAX_DEPTH);
    };
    if (volume_query) {
        VkImageUsageFlags volume_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        if (query_array_compatible)
            volume_usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        if (!is_volume_image_format(format) || cube_flags ||
            (usage & ~volume_usage) != 0 ||
            ((usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0 &&
             !is_storage_image_format(format))) {
            ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: 3D query "
                     "for format %d / usage 0x%x is outside the bounded "
                     "sampled/transfer/storage volume subset",
                     static_cast<int>(format), static_cast<unsigned>(usage));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        out.maxExtent = {
            4096, 4096, static_cast<uint32_t>(aurora::abi::TEXTURE_MAX_DEPTH)};
        out.maxMipLevels = volume_mip_levels();
        if ((usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) out.maxMipLevels = 1u;
        out.maxArrayLayers = 1;
        out.sampleCounts = VK_SAMPLE_COUNT_1_BIT;
        out.maxResourceSize = kMaxImageResourceSize;
        *pImageFormatProperties = out;
        return VK_SUCCESS;
    }
    // R8/R8G8 are now full mandatory colour formats (mips, arrays, 1x in the
    // current implementation).
    const bool narrow_attachment_role = false;
    out.maxExtent = {4096, 4096, 1};
    out.maxMipLevels =
        (format_single_mip_for_usage(format, usage) ||
         ((usage & VK_IMAGE_USAGE_STORAGE_BIT) && !query_block_texel) ||
         (is_storage_only_format(format) && !query_block_texel))
            ? 1u
            : max_mip_levels_for(4096, 4096);
    // 2D array/cube-compatible images support up to maxImageArrayLayers
    // (60 face layers for cubes), including colour/depth/input attachment
    // usage for the multiview path; storage and narrow colour-attachment
    // arrays stay single-layer (block-texel storage views use the separate
    // query_block_texel path).  RGBA32F supports 4x MSAA colour-attachment
    // arrays.
    const bool rgba32f_msaa_array =
        is_rgba32f_image_format(format) &&
        (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0;
    const bool array_capable =
        ((usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0 || query_block_texel) &&
        (!is_rgba32f_image_format(format) || rgba32f_msaa_array) &&
        !narrow_attachment_role;
    if (cube_flags) {
        const VkImageUsageFlags cube_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        if (!array_capable || (usage & ~cube_usage) != 0) {
            ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: cube query "
                     "for format %d / usage 0x%x is outside the sampled/"
                     "transfer/attachment subset",
                     static_cast<int>(format), static_cast<unsigned>(usage));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    out.maxArrayLayers =
        cube_flags ? 60u : (array_capable ? kMaxImageArrayLayers : 1u);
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
    const auto* depth_info = aurora::depthfmt::info(format);
    const bool depth_msaa_format = depth_info && depth_info->supports_msaa;
    const bool depth_msaa_usage =
        depth_format && depth_msaa_format &&
        usage != 0 &&
        (usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0 &&
        (usage & ~msaa_depth_allowed) == 0;
    const bool color_msaa_usage =
        !depth_format && is_color_attachment_format(format) &&
        !is_narrow_color_attachment_format(format) &&
        !is_rgba32f_image_format(format) &&
        (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 &&
        (usage & ~msaa_color_allowed) == 0;
    const bool generic_sampled_msaa_usage =
        !depth_format && aurora::texfmt::generic_id(format) != 0 &&
        aurora::fmt::has_sampled_feature(format) &&
        (usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0 &&
        (usage & ~msaa_color_allowed) == 0;
    if (tiling != VK_IMAGE_TILING_OPTIMAL) {
        out.sampleCounts = VK_SAMPLE_COUNT_1_BIT;
    } else if (depth_format) {
        out.sampleCounts = depth_msaa_usage
                               ? (VK_SAMPLE_COUNT_1_BIT |
                                  VK_SAMPLE_COUNT_4_BIT |
                                  VK_SAMPLE_COUNT_8_BIT)
                               : VK_SAMPLE_COUNT_1_BIT;
    } else if (is_rgba32f_image_format(format)) {
        const bool rgba32f_msaa_usage =
            (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 &&
            (usage & ~msaa_color_allowed) == 0;
        out.sampleCounts =
            rgba32f_msaa_usage
                ? (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
                   VK_SAMPLE_COUNT_8_BIT)
                : VK_SAMPLE_COUNT_1_BIT;
    } else {
        out.sampleCounts = (color_msaa_usage || generic_sampled_msaa_usage)
                               ? (VK_SAMPLE_COUNT_1_BIT |
                                  VK_SAMPLE_COUNT_4_BIT |
                                  VK_SAMPLE_COUNT_8_BIT)
                               : VK_SAMPLE_COUNT_1_BIT;
    }
    out.maxResourceSize = kMaxImageResourceSize;
    *pImageFormatProperties = out;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPhysicalDeviceImageFormatProperties(
    VkPhysicalDevice physicalDevice, VkFormat format, VkImageType type,
    VkImageTiling tiling, VkImageUsageFlags usage, VkImageCreateFlags flags,
    VkImageFormatProperties* pImageFormatProperties) {
    uint32_t api = kApiVersion;
    const auto* pd =
        reinterpret_cast<const VkPhysicalDevice_T*>(physicalDevice);
    if (pd && is_obj(&pd->h, ObjType::PhysicalDevice))
        api = pd->instance_api_version;
    return query_image_format_properties_impl(
        format, type, tiling, usage, flags, nullptr, api,
        pImageFormatProperties);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    if (!pFeatures) return;
    pFeatures->features = g_physical.features;
    // Feature bits backed by extensions that are filtered out for the active
    // API profile (or by post-1.1 core versions without an advertised
    // extension) must not be reported as available.
    const bool case_hidden = !find_device_extension("VK_KHR_shader_integer_dot_product");
    const bool sync2_hidden = !find_device_extension("VK_KHR_synchronization2");
    const bool m4_hidden = !find_device_extension("VK_KHR_maintenance4");
    const bool terminate_hidden =
        !find_device_extension("VK_KHR_shader_terminate_invocation");
    const bool zero_init_hidden =
        !find_device_extension("VK_KHR_zero_initialize_workgroup_memory");
    const bool sds_hidden =
        !find_device_extension("VK_KHR_separate_depth_stencil_layouts");
    const bool subgroup_rotate_hidden =
        !find_device_extension("VK_KHR_shader_subgroup_rotate");
    const bool subgroup_uniform_control_flow_hidden =
        !find_device_extension(
            "VK_KHR_shader_subgroup_uniform_control_flow");
    const bool maximal_reconvergence_hidden =
        !find_device_extension("VK_KHR_shader_maximal_reconvergence");
    const bool shader_expect_assume_hidden =
        !find_device_extension("VK_KHR_shader_expect_assume");
    const bool shader_relaxed_extended_instruction_hidden =
        !find_device_extension("VK_KHR_shader_relaxed_extended_instruction");
    const bool shader_replicated_composites_hidden =
        !find_device_extension("VK_EXT_shader_replicated_composites");
    const bool shader_float_controls2_hidden =
        !find_device_extension("VK_KHR_shader_float_controls2");
    const bool workgroup_explicit_layout_hidden =
        !find_device_extension("VK_KHR_workgroup_memory_explicit_layout");
    const bool line_rasterization_hidden =
        !find_device_extension("VK_KHR_line_rasterization");
    const bool global_priority_query_hidden =
        !find_device_extension("VK_KHR_global_priority") &&
        !find_device_extension("VK_EXT_global_priority_query");
    const bool core13_unavailable = effective_api_version() < VK_API_VERSION_1_3;
    // VK_EXT_subgroup_size_control is promoted to Vulkan 1.3; the extension
    // itself is advertised from Vulkan 1.1 onward (its registry dependency is
    // VK_VERSION_1_1).
    const bool subgroup_size_control_available =
        find_device_extension("VK_EXT_subgroup_size_control") != nullptr ||
        effective_api_version() >= VK_API_VERSION_1_3;
    for (VkBaseOutStructure* s = reinterpret_cast<VkBaseOutStructure*>(
             pFeatures->pNext);
         s;) {
        VkBaseOutStructure* next = s->pNext;
        switch (s->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceVulkan11Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
                f->storageBuffer16BitAccess = VK_TRUE;
                f->uniformAndStorageBuffer16BitAccess = VK_TRUE;
                f->storagePushConstant16 = VK_TRUE;
                f->storageInputOutput16 = VK_TRUE;
                f->multiview = VK_TRUE;
                f->multiviewGeometryShader = VK_FALSE;
                f->multiviewTessellationShader = VK_FALSE;
                f->protectedMemory = VK_TRUE;
                // Bounded VK_KHR_variable_pointers / core Vulkan 1.1 feature.
                f->variablePointersStorageBuffer = VK_TRUE;
                f->variablePointers = VK_TRUE;
                f->shaderDrawParameters = VK_TRUE;
                f->samplerYcbcrConversion = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
                // VK_KHR_draw_indirect_count is advertised and its indirect
                // draw count path is implemented; the promoted 1.2 feature
                // bit must match the extension enumeration.
                f->drawIndirectCount = VK_TRUE;
                f->timelineSemaphore = VK_TRUE;
                f->hostQueryReset = VK_TRUE;
                f->shaderFloat16 = VK_TRUE;
                f->shaderInt8 = VK_TRUE;
                f->storageBuffer8BitAccess = VK_TRUE;
                f->uniformAndStorageBuffer8BitAccess = VK_TRUE;
                f->storagePushConstant8 = VK_TRUE;
                // VK_KHR_shader_atomic_int64 promoted bits: the bounded
                // 64-bit buffer and shared integer atomic lowering executes
                // on both RefBackend and RTL SimBackend.
                f->shaderBufferInt64Atomics = VK_TRUE;
                f->shaderSharedInt64Atomics = VK_TRUE;
                // Descriptor arrays are implemented for storage buffers;
                // sampled/storage image arrays and runtime arrays are not.
                f->descriptorIndexing = VK_TRUE;
                f->shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                f->descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                f->shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
                f->descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                f->descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
                f->descriptorBindingPartiallyBound = VK_TRUE;
                f->descriptorBindingVariableDescriptorCount = VK_TRUE;
                f->runtimeDescriptorArray = VK_TRUE;
                // G5.xb: bounded PhysicalStorageBuffer execution is available
                // on both the host RefBackend and the RTL SimBackend
                // (capture replay/multi-device stay unadvertised).
                f->bufferDeviceAddress = VK_TRUE;
                // OpGroupNonUniformBroadcast/Shuffle accept a non-constant
                // per-lane source id through the AISA SHFL register form.
                f->subgroupBroadcastDynamicId = VK_TRUE;
                // Batch-15 R4: bounded 8/16-bit subgroup result types are
                // advertised; clustered/partitioned reductions and Float64
                // subgroup results stay loud compile rejections.
                f->shaderSubgroupExtendedTypes = VK_TRUE;
                // VK_EXT_sampler_filter_minmax promoted feature: bounded
                // WEIGHTED_AVERAGE/MIN/MAX sampler reduction on the formats
                // advertising VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT.
                f->samplerFilterMinmax = VK_TRUE;
                // Core 1.2 VK_KHR_sampler_mirror_clamp_to_edge promotion:
                // exact |x| -> [0,1] coordinate folding on host and RTL TMU.
                f->samplerMirrorClampToEdge = VK_TRUE;
                // Vulkan 1.2 promoted features implemented by the ICD:
                // separate depth/stencil layouts and host-side query reset.
                f->separateDepthStencilLayouts = sds_hidden ? VK_FALSE : VK_TRUE;
                f->hostQueryReset = VK_TRUE;
                // VK_KHR_imageless_framebuffer (core 1.2) is implemented for
                // host and RTL render-pass/framebuffer attachment resolution.
                f->imagelessFramebuffer = VK_TRUE;
                // S4: explicit SPIR-V block offsets/strides are honored for
                // scalar and std430 uniform-buffer layouts.
                f->scalarBlockLayout = VK_TRUE;
                f->uniformBufferStandardLayout = VK_TRUE;
                // Vertex-stage SPIR-V BuiltIn ViewportIndex output selects
                // the viewport/scissor slot per primitive and BuiltIn Layer
                // output routes fragments to the selected framebuffer layer
                // on both backends.  Both bits are also exposed through
                // VK_EXT_shader_viewport_index_layer for pre-1.2 profiles.
                f->shaderOutputViewportIndex = VK_TRUE;
                f->shaderOutputLayer = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceVulkan13Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
                f->synchronization2 = sync2_hidden ? VK_FALSE : VK_TRUE;
                f->shaderIntegerDotProduct = case_hidden ? VK_FALSE : VK_TRUE;
                f->dynamicRendering =
                    core13_unavailable ? VK_FALSE : VK_TRUE;
                // The bounded 2D nearest ASTC HDR RGBA16F path is implemented
                // as both the core 1.3 feature and VK_EXT_texture_compression_astc_hdr.
                f->textureCompressionASTC_HDR = VK_TRUE;
                // S6.4: storage-image out-of-range loads return zero and
                // writes/atomics are discarded on both backends.
                f->robustImageAccess = core13_unavailable ? VK_FALSE : VK_TRUE;
                // Vulkan 1.3 promoted features implemented by the ICD.
                f->maintenance4 = m4_hidden ? VK_FALSE : VK_TRUE;
                f->privateData = VK_TRUE;
                f->pipelineCreationCacheControl = VK_TRUE;
                // Core Vulkan 1.3 inline uniform blocks are implemented via
                // descriptor-set byte storage and constant-bank LDC lowering.
                f->inlineUniformBlock = VK_TRUE;
                f->descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE;
                // Shader invocation-control and workgroup-memory semantics.
                f->shaderDemoteToHelperInvocation = VK_TRUE;
                f->shaderTerminateInvocation =
                    terminate_hidden ? VK_FALSE : VK_TRUE;
                f->shaderZeroInitializeWorkgroupMemory =
                    zero_init_hidden ? VK_FALSE : VK_TRUE;
                // VK_EXT_subgroup_size_control promoted feature bits: fixed
                // wave32 compute supports both the varying/required-size
                // controls and full-subgroup launches.
                f->subgroupSizeControl =
                    subgroup_size_control_available ? VK_TRUE : VK_FALSE;
                f->computeFullSubgroups =
                    subgroup_size_control_available ? VK_TRUE : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderFloat16Int8Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
                f->shaderFloat16 = VK_TRUE;
                f->shaderInt8 = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
                f->shaderSubgroupExtendedTypes = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR;
                f->shaderSubgroupRotate =
                    subgroup_rotate_hidden ? VK_FALSE : VK_TRUE;
                f->shaderSubgroupRotateClustered =
                    subgroup_rotate_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR;
                f->shaderSubgroupUniformControlFlow =
                    subgroup_uniform_control_flow_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
                f->shaderMaximalReconvergence =
                    maximal_reconvergence_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderExpectAssumeFeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
                f->shaderExpectAssume =
                    shader_expect_assume_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR*>(
                    s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
                f->shaderRelaxedExtendedInstruction =
                    shader_relaxed_extended_instruction_hidden ? VK_FALSE
                                                               : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT*>(
                    s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
                f->shaderReplicatedComposites =
                    shader_replicated_composites_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderFloatControls2FeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
                f->shaderFloatControls2 =
                    shader_float_controls2_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR*>(
                    s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
                // The base and scalar-alignment features are executed on
                // both RefBackend and RTL SimBackend through the shared
                // AISA LDS/STS path.  8/16-bit Workgroup Block members are
                // not implemented and stay false.
                f->workgroupMemoryExplicitLayout =
                    workgroup_explicit_layout_hidden ? VK_FALSE : VK_TRUE;
                f->workgroupMemoryExplicitLayoutScalarBlockLayout =
                    workgroup_explicit_layout_hidden ? VK_FALSE : VK_TRUE;
                f->workgroupMemoryExplicitLayout8BitAccess = VK_FALSE;
                f->workgroupMemoryExplicitLayout16BitAccess = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceLineRasterizationFeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
                // Only rectangular line coverage is implemented (width-1
                // diamond-exit and 1..8 wide butt-capped rectangles, 1/16
                // steps, identical on RefBackend and RTL SimBackend).
                // Bresenham, smooth and all stippled modes stay false.
                f->rectangularLines =
                    line_rasterization_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
                // VK_KHR_global_priority and its VK_EXT_global_priority_query
                // alias expose queue-family global priority queries.
                f->globalPriorityQuery =
                    global_priority_query_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDevice16BitStorageFeatures*>(
                    s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
                f->storageBuffer16BitAccess = VK_TRUE;
                f->uniformAndStorageBuffer16BitAccess = VK_TRUE;
                f->storagePushConstant16 = VK_TRUE;
                f->storageInputOutput16 = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDevice8BitStorageFeatures*>(
                    s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
                f->storageBuffer8BitAccess = VK_TRUE;
                f->uniformAndStorageBuffer8BitAccess = VK_TRUE;
                f->storagePushConstant8 = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderIntegerDotProductFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
                f->shaderIntegerDotProduct =
                    case_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceTimelineSemaphoreFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
                f->timelineSemaphore = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceSynchronization2Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
                f->synchronization2 = sync2_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceDynamicRenderingFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
                f->dynamicRendering =
                    core13_unavailable ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
                // Cooperative matrix is legacy/out of product scope and is
                // never advertised; both feature bits report false.
                f->cooperativeMatrix = VK_FALSE;
                f->cooperativeMatrixRobustBufferAccess = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT*>(
                    s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT;
                f->primitiveTopologyListRestart =
                    find_device_extension(
                        "VK_EXT_primitive_topology_list_restart") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                // Patch-list tessellation is outside the supported topology
                // set; the pipeline topology whitelist also rejects it.
                f->primitiveTopologyPatchListRestart = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceIndexTypeUint8FeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT;
                f->indexTypeUint8 = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT;
                f->extendedDynamicState = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT;
                f->extendedDynamicState2 = VK_TRUE;
                f->extendedDynamicState2LogicOp = VK_TRUE;
                // Tessellation/geometry stages are not implemented, so patch
                // control points cannot be dynamic state.
                f->extendedDynamicState2PatchControlPoints = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
                // Only the bounded state set implemented on both the host
                // RefBackend and the RTL SimBackend is advertised.
                f->extendedDynamicState3DepthClampEnable = VK_TRUE;
                f->extendedDynamicState3PolygonMode = VK_TRUE;
                f->extendedDynamicState3SampleMask = VK_TRUE;
                f->extendedDynamicState3AlphaToCoverageEnable = VK_TRUE;
                f->extendedDynamicState3AlphaToOneEnable = VK_TRUE;
                f->extendedDynamicState3LogicOpEnable = VK_TRUE;
                f->extendedDynamicState3ColorBlendEnable = VK_TRUE;
                f->extendedDynamicState3ColorBlendEquation = VK_TRUE;
                f->extendedDynamicState3ColorWriteMask = VK_TRUE;
                f->extendedDynamicState3ProvokingVertexMode = VK_TRUE;
                f->extendedDynamicState3DepthClipEnable = VK_TRUE;
                f->extendedDynamicState3DepthClipNegativeOneToOne = VK_TRUE;
                // Unsupported feature bits stay honestly false.
                f->extendedDynamicState3TessellationDomainOrigin = VK_FALSE;
                f->extendedDynamicState3RasterizationSamples = VK_FALSE;
                f->extendedDynamicState3RasterizationStream = VK_FALSE;
                f->extendedDynamicState3ConservativeRasterizationMode =
                    VK_FALSE;
                f->extendedDynamicState3ExtraPrimitiveOverestimationSize =
                    VK_FALSE;
                f->extendedDynamicState3SampleLocationsEnable = VK_FALSE;
                f->extendedDynamicState3ColorBlendAdvanced = VK_FALSE;
                f->extendedDynamicState3LineRasterizationMode = VK_FALSE;
                f->extendedDynamicState3LineStippleEnable = VK_FALSE;
                f->extendedDynamicState3ViewportWScalingEnable = VK_FALSE;
                f->extendedDynamicState3ViewportSwizzle = VK_FALSE;
                f->extendedDynamicState3CoverageToColorEnable = VK_FALSE;
                f->extendedDynamicState3CoverageToColorLocation = VK_FALSE;
                f->extendedDynamicState3CoverageModulationMode = VK_FALSE;
                f->extendedDynamicState3CoverageModulationTableEnable =
                    VK_FALSE;
                f->extendedDynamicState3CoverageModulationTable = VK_FALSE;
                f->extendedDynamicState3CoverageReductionMode = VK_FALSE;
                f->extendedDynamicState3RepresentativeFragmentTestEnable =
                    VK_FALSE;
                f->extendedDynamicState3ShadingRateImageEnable = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceColorWriteEnableFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT;
                f->colorWriteEnable = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT;
                f->vertexInputDynamicState = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceProvokingVertexFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT;
                // Both bounded FIRST/LAST modes are implemented.  Transform
                // feedback is not supported, so that feature stays false.
                f->provokingVertexLast = VK_TRUE;
                f->transformFeedbackPreservesProvokingVertex = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceDepthClipControlFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
                // negativeOneToOne clip-space/NDC depth control is executed
                // on both the host RefBackend rasterizer and the RTL
                // PrimitiveAssembler.
                f->depthClipControl =
                    find_device_extension("VK_EXT_depth_clip_control") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceDepthClipEnableFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
                // Explicit depthClipEnable state is executed by the shared
                // depth-clamp plumbing on both RefBackend and RTL.
                f->depthClipEnable =
                    find_device_extension("VK_EXT_depth_clip_enable") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceDepthClampZeroOneFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
                // Shared bounded RefBackend/RTL [0,1] depth clamping; the
                // KHR structure/name is the promoted alias of the same
                // feature and sType value.
                const bool available =
                    find_device_extension("VK_EXT_depth_clamp_zero_one") !=
                        nullptr ||
                    find_device_extension("VK_KHR_depth_clamp_zero_one") !=
                        nullptr;
                f->depthClampZeroOne = available ? VK_TRUE : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceDepthClampControlFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT;
                // Shared bounded RefBackend/RTL user-defined clamp range with
                // the viewport-range default preserved.
                const bool available =
                    find_device_extension("VK_EXT_depth_clamp_control") !=
                    nullptr;
                f->depthClampControl = available ? VK_TRUE : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
                // Shared bounded RefBackend/RTL face-local cube addressing.
                f->nonSeamlessCubeMap =
                    find_device_extension("VK_EXT_non_seamless_cube_map") !=
                            nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT;
                // Shared host-staged vertex fetch used by both RefBackend
                // and RTL SimBackend; keep visibility consistent with the
                // VK_EXT_vertex_input_dynamic_state dependency.
                const bool available =
                    find_device_extension(
                        "VK_EXT_legacy_vertex_attributes") != nullptr &&
                    find_device_extension(
                        "VK_EXT_vertex_input_dynamic_state") != nullptr;
                f->legacyVertexAttributes =
                    available ? VK_TRUE : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceDepthBiasControlFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT;
                // All four bits are executed by the shared ICD staging on
                // both RefBackend and RTL SimBackend.
                const bool available =
                    find_device_extension("VK_EXT_depth_bias_control") != nullptr;
                f->depthBiasControl = available ? VK_TRUE : VK_FALSE;
                f->leastRepresentableValueForceUnormRepresentation =
                    available ? VK_TRUE : VK_FALSE;
                f->floatRepresentation = available ? VK_TRUE : VK_FALSE;
                f->depthBiasExact = available ? VK_TRUE : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
                f->vertexAttributeInstanceRateDivisor = VK_TRUE;
                f->vertexAttributeInstanceRateZeroDivisor = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES: {
                // The implemented slice is storage-buffer descriptor arrays
                // (fixed or variable count) with update-after-bind and
                // partial binding.  Image arrays and runtime arrays stay off.
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceDescriptorIndexingFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
                f->shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
                f->descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
                // G5.4 image arrays: dynamic sampled images are warp-uniform
                // (non-uniform stays false); storage-image arrays select
                // per lane; partial/variable/update-after-bind extend to both.
                f->shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
                f->descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
                f->descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
                f->descriptorBindingPartiallyBound = VK_TRUE;
                f->descriptorBindingVariableDescriptorCount = VK_TRUE;
                f->runtimeDescriptorArray = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceBufferDeviceAddressFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
                f->bufferDeviceAddress = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceRobustness2FeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
                f->nullDescriptor = VK_TRUE;
                f->robustBufferAccess2 = VK_TRUE;
                f->robustImageAccess2 = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDevicePipelineRobustnessFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
                f->pipelineRobustness =
                    find_device_extension("VK_EXT_pipeline_robustness") !=
                            nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
                // The extension-only feature is available whenever
                // VK_EXT_shader_module_identifier is advertised under the
                // active API profile (default 1.3 and forced 1.1 profiles).
                f->shaderModuleIdentifier =
                    find_device_extension(
                        "VK_EXT_shader_module_identifier") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDevicePipelinePropertiesFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
                // The extension-only feature is available whenever
                // VK_EXT_pipeline_properties is advertised under the active
                // API profile (default 1.3 and forced 1.1 profiles).
                f->pipelinePropertiesIdentifier =
                    find_device_extension(
                        "VK_EXT_pipeline_properties") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR*>(
                    s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
                // The extension-only feature is available whenever
                // VK_KHR_pipeline_executable_properties is advertised under
                // the active API profile (default 1.3 and forced 1.1).
                f->pipelineExecutableInfo =
                    find_device_extension(
                        "VK_KHR_pipeline_executable_properties") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT;
                // The extension is advertised on the default 1.3 and forced
                // 1.1 profiles; its single feature is always available when
                // the extension is visible.
                f->subpassMergeFeedback =
                    find_device_extension(
                        "VK_EXT_subpass_merge_feedback") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceMultiDrawFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT;
                f->multiDraw = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceConditionalRenderingFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
                f->conditionalRendering = VK_TRUE;
                f->inheritedConditionalRendering = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceTextureCompressionASTCHDRFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES;
                f->textureCompressionASTC_HDR = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceASTCDecodeFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
                // Shared-exponent (E5B9G9R9_UFLOAT_PACK32) ASTC decode is not
                // implemented on either RefBackend or the RTL TMU.  The
                // mandatory decode mode selection (RGBA16F/R8G8B8A8) does not
                // require this optional feature.
                f->decodeModeSharedExponent = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceMemoryPriorityFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
                // Extension-only feature: available whenever the extension
                // is advertised for the active API profile.
                f->memoryPriority =
                    find_device_extension("VK_EXT_memory_priority") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT;
                // VK_EXT_pageable_device_local_memory is not advertised: the
                // single 256 MiB UMA heap is host-backed with no OS paging or
                // device-local/host-local migration.
                f->pageableDeviceLocalMemory = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceMapMemoryPlacedFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT;
                // VK_EXT_map_memory_placed is not advertised; VK_KHR_map_memory2
                // itself has no feature struct/feature bits.  All placement and
                // unmap-reserve feature bits are therefore false.
                f->memoryMapPlaced = VK_FALSE;
                f->memoryMapRangePlaced = VK_FALSE;
                f->memoryUnmapReserve = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceMultiviewFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
                // Core multiview is implemented for vertex/fragment pipelines;
                // geometry and tessellation stages are not supported, so
                // multiviewGeometryShader/multiviewTessellationShader stay
                // false.
                f->multiview = VK_TRUE;
                f->multiviewGeometryShader = VK_FALSE;
                f->multiviewTessellationShader = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceVariablePointersFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES;
                f->variablePointersStorageBuffer = VK_TRUE;
                f->variablePointers = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceProtectedMemoryFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES;
                f->protectedMemory = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDevicePipelineProtectedAccessFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES_EXT;
                // VK_EXT_pipeline_protected_access is advertised for every
                // profile; enabling the feature at device creation makes the
                // per-pipeline protected-access create flags and binding
                // restrictions active.
                f->pipelineProtectedAccess =
                    find_device_extension(
                        "VK_EXT_pipeline_protected_access") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceSamplerYcbcrConversionFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
                f->samplerYcbcrConversion = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_2_PLANE_444_FORMATS_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_2_PLANE_444_FORMATS_FEATURES_EXT;
                f->ycbcr2plane444Formats =
                    find_device_extension(
                        "VK_EXT_ycbcr_2plane_444_formats")
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceYcbcrImageArraysFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
                f->ycbcrImageArrays =
                    find_device_extension("VK_EXT_ycbcr_image_arrays")
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDevice4444FormatsFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT;
                const bool have =
                    find_device_extension("VK_EXT_4444_formats") != nullptr;
                // Both packed formats are implemented on the host RefBackend
                // and the RTL TMU generic magic-format decode path.
                f->formatA4R4G4B4 = have ? VK_TRUE : VK_FALSE;
                f->formatA4B4G4R4 = have ? VK_TRUE : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT;
                // The packed 10-bit RGBA format samples without a YCbCr
                // conversion on the host RefBackend and the bounded RTL TMU
                // generic-format path (additive descriptor ID 166).
                f->formatRgba10x6WithoutYCbCrSampler =
                    find_device_extension("VK_EXT_rgba10x6_formats") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceShaderDrawParametersFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES;
                f->shaderDrawParameters = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceShaderAtomicInt64Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
                f->shaderBufferInt64Atomics = VK_TRUE;
                f->shaderSharedInt64Atomics = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
                if (find_device_extension("VK_EXT_shader_atomic_float")) {
                    f->shaderBufferFloat32Atomics = VK_TRUE;
                    f->shaderBufferFloat32AtomicAdd = VK_TRUE;
                    f->shaderSharedFloat32Atomics = VK_TRUE;
                    f->shaderSharedFloat32AtomicAdd = VK_TRUE;
                    f->shaderImageFloat32Atomics = VK_TRUE;
                    f->shaderImageFloat32AtomicAdd = VK_TRUE;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
                if (find_device_extension("VK_EXT_shader_atomic_float2")) {
                    f->shaderBufferFloat32AtomicMinMax = VK_TRUE;
                    f->shaderSharedFloat32AtomicMinMax = VK_TRUE;
                    f->shaderImageFloat32AtomicMinMax = VK_TRUE;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceScalarBlockLayoutFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES;
                f->scalarBlockLayout = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceVulkanMemoryModelFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
                // The SPIR-V Vulkan memory-model feature is not advertised
                // until availability/visibility semantics are implemented;
                // shaders requesting it are rejected at pipeline creation.
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceImagelessFramebufferFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES;
                f->imagelessFramebuffer = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceUniformBufferStandardLayoutFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES;
                f->uniformBufferStandardLayout = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES;
                f->separateDepthStencilLayouts =
                    sds_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceHostQueryResetFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
                // vkResetQueryPool is implemented for the bounded query pools
                // and is also core Vulkan 1.2 host query reset.
                f->hostQueryReset = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceShaderTerminateInvocationFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES;
                f->shaderTerminateInvocation =
                    terminate_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES;
                f->shaderDemoteToHelperInvocation = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDevicePrivateDataFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES;
                f->privateData = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDevicePipelineCreationCacheControlFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES;
                f->pipelineCreationCacheControl = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES;
                f->shaderZeroInitializeWorkgroupMemory =
                    zero_init_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceSubgroupSizeControlFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
                // The extension is visible on the 1.1/1.2/1.3 profiles and
                // the promoted core 1.3 feature is available on 1.3; both
                // bits are genuinely implemented for wave32 compute.
                f->subgroupSizeControl =
                    subgroup_size_control_available ? VK_TRUE : VK_FALSE;
                f->computeFullSubgroups =
                    subgroup_size_control_available ? VK_TRUE : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceInlineUniformBlockFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
                f->inlineUniformBlock = VK_TRUE;
                f->descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceMaintenance4Features*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
                f->maintenance4 = m4_hidden ? VK_FALSE : VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceMaintenance6FeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
                // Requires Vulkan 1.1 (the extension is hidden below 1.1).
                f->maintenance6 =
                    find_device_extension("VK_KHR_maintenance6") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceMaintenance7FeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
                // Requires Vulkan 1.1 (the extension is hidden below 1.1).
                f->maintenance7 =
                    find_device_extension("VK_KHR_maintenance7") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceMaintenance5FeaturesKHR*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
                // Dependency is (Vulkan 1.1 + VK_KHR_dynamic_rendering) or
                // Vulkan 1.3; this ICD has no dynamic-rendering extension, so
                // the extension is visible only on the Vulkan 1.3 profile.
                f->maintenance5 =
                    find_device_extension("VK_KHR_maintenance5") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceImageCompressionControlFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
                // The extension feature is mandatory when the extension is
                // supported; this ICD accepts compression-control requests
                // and reports the actual uncompressed layout via layout2.
                f->imageCompressionControl =
                    find_device_extension("VK_EXT_image_compression_control")
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT: {
                auto* f = reinterpret_cast<VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT;
                f->texelBufferAlignment =
                    find_device_extension("VK_EXT_texel_buffer_alignment")
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceImage2DViewOf3DFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
                const bool have =
                    find_device_extension("VK_EXT_image_2d_view_of_3d") !=
                    nullptr;
                // Both storage (image2DViewOf3D) and sampled/combined
                // (sampler2DViewOf3D) 2D views of flagged 3D images execute
                // through the bounded single-mip slice-geometry descriptor
                // path on RefBackend and RTL.
                f->image2DViewOf3D = have ? VK_TRUE : VK_FALSE;
                f->sampler2DViewOf3D = have ? VK_TRUE : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
                f->imageSlicedViewOf3D =
                    find_device_extension("VK_EXT_image_sliced_view_of_3d")
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceImageViewMinLodFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
                f->minLod =
                    find_device_extension("VK_EXT_image_view_min_lod") !=
                            nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES: {
                auto* f = reinterpret_cast<VkPhysicalDeviceImageRobustnessFeatures*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES;
                // S6.4: out-of-range storage-image accesses are guarded on
                // both backends.  The feature is core Vulkan 1.3 and is also
                // exposed through VK_EXT_image_robustness on earlier profiles
                // where that extension is advertised (with properties2/1.1
                // dependencies).
                const bool image_robustness_available =
                    !core13_unavailable ||
                    find_device_extension("VK_EXT_image_robustness") != nullptr;
                f->robustImageAccess =
                    image_robustness_available ? VK_TRUE : VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT: {
                auto* f = reinterpret_cast<
                    VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT*>(s);
                std::memset(f, 0, sizeof *f);
                f->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
                f->mutableDescriptorType =
                    find_device_extension(
                        "VK_EXT_mutable_descriptor_type") != nullptr
                        ? VK_TRUE
                        : VK_FALSE;
                break;
            }
            default:
                break;  // unknown chains are left untouched
        }
        s->pNext = next;  // memset() above may have cleared it
        s = next;
    }
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2* pProperties) {
    if (!pProperties) return;
    pProperties->properties = g_physical.props;
    const bool subgroup_size_control_available =
        find_device_extension("VK_EXT_subgroup_size_control") != nullptr ||
        effective_api_version() >= VK_API_VERSION_1_3;
    for (VkBaseOutStructure* s = reinterpret_cast<VkBaseOutStructure*>(
             pProperties->pNext);
         s;) {
        VkBaseOutStructure* next = s->pNext;
        switch (s->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceVulkan11Properties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
                std::memcpy(p->deviceUUID, kAuroraDeviceUUID, VK_UUID_SIZE);
                std::memcpy(p->driverUUID, kAuroraDriverUUID, VK_UUID_SIZE);
                std::memset(p->deviceLUID, 0, VK_LUID_SIZE);
                p->deviceNodeMask = 0;
                p->deviceLUIDValid = VK_FALSE;
                p->subgroupSize = 32;
                p->subgroupSupportedStages = kSubgroupStages;
                p->subgroupSupportedOperations = kSubgroupOperations;
                p->subgroupQuadOperationsInAllStages = VK_FALSE;
                p->pointClippingBehavior =
                    VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
                p->maxMultiviewViewCount = kMaxMultiviewViewCount;
                p->maxMultiviewInstanceIndex = kMaxMultiviewInstanceIndex;
                p->protectedNoFault = VK_FALSE;
                p->maxPerSetDescriptors = kMaxPerSetDescriptors;
                p->maxMemoryAllocationSize = kMaxMemoryAllocationSize;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceVulkan12Properties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
                p->driverID = VK_DRIVER_ID_MESA_LLVMPIPE;
                std::snprintf(p->driverName, sizeof p->driverName,
                              "aurora AISA RefBackend");
                std::snprintf(p->driverInfo, sizeof p->driverInfo,
                              "Aurora Vulkan compute subset");
                // No Vulkan conformance claim is made for this subset.
                p->conformanceVersion = {0, 0, 0, 0};
                // Mirror VkPhysicalDeviceFloatControlsProperties exactly so
                // the promoted 1.2 struct and the standalone query agree.
                p->denormBehaviorIndependence =
                    VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
                p->roundingModeIndependence =
                    VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
                p->shaderSignedZeroInfNanPreserveFloat16 = VK_TRUE;
                p->shaderSignedZeroInfNanPreserveFloat32 = VK_TRUE;
                p->shaderDenormPreserveFloat32 = VK_TRUE;
                p->shaderDenormPreserveFloat16 = VK_TRUE;
                p->shaderRoundingModeRTEFloat16 = VK_TRUE;
                p->shaderRoundingModeRTEFloat32 = VK_TRUE;
                p->framebufferIntegerColorSampleCounts =
                    VK_SAMPLE_COUNT_1_BIT;
                // Mirror VkPhysicalDeviceDescriptorIndexingProperties
                // exactly.  Populate every per-stage/per-set update-after-bind
                // limit from the corresponding base limit; leaving any zero
                // would violate the advertised minimum limits.
                const VkPhysicalDeviceLimits& dl =
                    g_physical.props.limits;
                p->maxUpdateAfterBindDescriptorsInAllPools = 500000;
                p->shaderUniformBufferArrayNonUniformIndexingNative =
                    VK_FALSE;
                p->shaderSampledImageArrayNonUniformIndexingNative =
                    VK_FALSE;
                p->shaderStorageBufferArrayNonUniformIndexingNative =
                    VK_TRUE;
                p->shaderStorageImageArrayNonUniformIndexingNative = VK_TRUE;
                p->shaderInputAttachmentArrayNonUniformIndexingNative =
                    VK_FALSE;
                p->robustBufferAccessUpdateAfterBind = VK_TRUE;
                p->quadDivergentImplicitLod = VK_FALSE;
                p->maxPerStageDescriptorUpdateAfterBindSamplers = 500000;
                p->maxPerStageDescriptorUpdateAfterBindUniformBuffers =
                    dl.maxPerStageDescriptorUniformBuffers;
                p->maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500000;
                p->maxPerStageDescriptorUpdateAfterBindSampledImages = 500000;
                p->maxPerStageDescriptorUpdateAfterBindStorageImages = 500000;
                p->maxPerStageDescriptorUpdateAfterBindInputAttachments =
                    dl.maxPerStageDescriptorInputAttachments;
                p->maxPerStageUpdateAfterBindResources = 500000;
                p->maxDescriptorSetUpdateAfterBindSamplers = 500000;
                p->maxDescriptorSetUpdateAfterBindUniformBuffers =
                    dl.maxDescriptorSetUniformBuffers;
                p->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic =
                    dl.maxDescriptorSetUniformBuffersDynamic;
                p->maxDescriptorSetUpdateAfterBindStorageBuffers = 500000;
                p->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic =
                    dl.maxDescriptorSetStorageBuffersDynamic;
                p->maxDescriptorSetUpdateAfterBindSampledImages = 500000;
                p->maxDescriptorSetUpdateAfterBindStorageImages = 500000;
                p->maxDescriptorSetUpdateAfterBindInputAttachments =
                    dl.maxDescriptorSetInputAttachments;
                p->maxTimelineSemaphoreValueDifference =
                    std::numeric_limits<uint64_t>::max();
                p->supportedDepthResolveModes =
                    VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
                    VK_RESOLVE_MODE_AVERAGE_BIT |
                    VK_RESOLVE_MODE_MIN_BIT |
                    VK_RESOLVE_MODE_MAX_BIT;
                p->supportedStencilResolveModes =
                    VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
                    VK_RESOLVE_MODE_MIN_BIT |
                    VK_RESOLVE_MODE_MAX_BIT;
                p->independentResolveNone = VK_TRUE;
                p->independentResolve = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceDepthStencilResolveProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES;
                p->supportedDepthResolveModes =
                    VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
                    VK_RESOLVE_MODE_AVERAGE_BIT |
                    VK_RESOLVE_MODE_MIN_BIT |
                    VK_RESOLVE_MODE_MAX_BIT;
                p->supportedStencilResolveModes =
                    VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
                    VK_RESOLVE_MODE_MIN_BIT |
                    VK_RESOLVE_MODE_MAX_BIT;
                p->independentResolveNone = VK_TRUE;
                p->independentResolve = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_KHR: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceLineRasterizationPropertiesKHR*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_KHR;
                // The advertised line width grid and line rasterization use
                // 4 fractional bits (1/16-pixel steps), matching the registry
                // minimum and the host/RTL fixed-point coverage arithmetic.
                p->lineSubPixelPrecisionBits = 4;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceDiscardRectanglePropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT;
                // Bounded active discard rectangle limit; the registry
                // minimum for implementations advertising the extension is 4.
                p->maxDiscardRectangles =
                    find_device_extension("VK_EXT_discard_rectangles") != nullptr
                        ? kMaxDiscardRectangles
                        : 0;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceLegacyVertexAttributesPropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_PROPERTIES_EXT;
                // Vertex fetch is staged in host memory on both backends,
                // with byte-wise decoding for unaligned addresses; no native
                // unaligned hardware fetch performance is claimed.
                p->nativeUnalignedPerformance = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceProvokingVertexPropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT;
                // Each pipeline stores its own FIRST/LAST mode, including
                // across pipeline switches in one render pass.
                p->provokingVertexModePerPipeline = VK_TRUE;
                p->transformFeedbackPreservesTriangleFanProvokingVertex =
                    VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR: {
                auto* p = reinterpret_cast<
                    VkPhysicalDevicePushDescriptorPropertiesKHR*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR;
                p->maxPushDescriptors = kMaxPushDescriptors;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceExtendedDynamicState3PropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT;
                // Dynamic topology stays bounded to the supported non-patch
                // list/strip/fan/point/line set.
                p->dynamicPrimitiveTopologyUnrestricted = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceMemoryBudgetPropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
                // VK_EXT_memory_budget on the single 256 MiB UMA heap.  The
                // budget is the full heap size and usage is the exact live
                // VkDeviceMemory total, bounded by heap size.  Unsupported
                // heap indices remain zero.
                p->heapBudget[0] = kHeapSize;
                const uint64_t live =
                    g_device_memory_live_bytes.load(std::memory_order_relaxed);
                p->heapUsage[0] = static_cast<VkDeviceSize>(
                    live <= kHeapSize ? live : kHeapSize);
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT;
                p->maxVertexAttribDivisor = kMaxVertexAttribDivisor;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceVertexAttributeDivisorPropertiesKHR*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR;
                p->maxVertexAttribDivisor = kMaxVertexAttribDivisor;
                p->supportsNonZeroFirstInstance = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceVulkan13Properties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
                // Mirror VkPhysicalDeviceTexelBufferAlignmentProperties.
                p->storageTexelBufferOffsetAlignmentBytes =
                    kStorageTexelBufferOffsetAlignmentBytes;
                p->storageTexelBufferOffsetSingleTexelAlignment =
                    kStorageTexelBufferOffsetSingleTexelAlignment;
                p->uniformTexelBufferOffsetAlignmentBytes =
                    kUniformTexelBufferOffsetAlignmentBytes;
                p->uniformTexelBufferOffsetSingleTexelAlignment =
                    kUniformTexelBufferOffsetSingleTexelAlignment;
                // Mirror VkPhysicalDeviceMaintenance4Properties.
                p->maxBufferSize = kMaxBufferSize;
                // Mirror VkPhysicalDeviceInlineUniformBlockProperties exactly
                // so promoted 1.3 properties and the standalone query agree.
                p->maxInlineUniformBlockSize = kMaxInlineUniformBlockSize;
                p->maxPerStageDescriptorInlineUniformBlocks =
                    kMaxPerStageInlineUniformBlocks;
                p->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks =
                    kMaxPerStageInlineUniformBlocks;
                p->maxDescriptorSetInlineUniformBlocks =
                    kMaxDescriptorSetInlineUniformBlocks;
                p->maxDescriptorSetUpdateAfterBindInlineUniformBlocks =
                    kMaxDescriptorSetInlineUniformBlocks;
                p->maxInlineUniformTotalSize = kMaxInlineUniformTotalSize;
                // Mirror VkPhysicalDeviceSubgroupSizeControlProperties.
                if (subgroup_size_control_available) {
                    p->minSubgroupSize = kMinSubgroupSize;
                    p->maxSubgroupSize = kMaxSubgroupSize;
                    p->maxComputeWorkgroupSubgroups =
                        kMaxComputeWorkgroupSubgroups;
                    p->requiredSubgroupSizeStages =
                        kRequiredSubgroupSizeStages;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceSubgroupProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
                p->subgroupSize = 32;
                p->supportedStages = kSubgroupStages;
                p->supportedOperations = kSubgroupOperations;
                p->quadOperationsInAllStages = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceDescriptorIndexingProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
                const VkPhysicalDeviceLimits& dl =
                    g_physical.props.limits;
                p->maxUpdateAfterBindDescriptorsInAllPools = 500000;
                p->shaderUniformBufferArrayNonUniformIndexingNative =
                    VK_FALSE;
                p->shaderSampledImageArrayNonUniformIndexingNative =
                    VK_FALSE;
                p->shaderStorageBufferArrayNonUniformIndexingNative =
                    VK_TRUE;
                p->shaderStorageImageArrayNonUniformIndexingNative = VK_TRUE;
                p->shaderInputAttachmentArrayNonUniformIndexingNative =
                    VK_FALSE;
                p->robustBufferAccessUpdateAfterBind = VK_TRUE;
                p->quadDivergentImplicitLod = VK_FALSE;
                p->maxPerStageDescriptorUpdateAfterBindSamplers = 500000;
                p->maxPerStageDescriptorUpdateAfterBindUniformBuffers =
                    dl.maxPerStageDescriptorUniformBuffers;
                p->maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500000;
                p->maxPerStageDescriptorUpdateAfterBindSampledImages = 500000;
                p->maxPerStageDescriptorUpdateAfterBindStorageImages = 500000;
                p->maxPerStageDescriptorUpdateAfterBindInputAttachments =
                    dl.maxPerStageDescriptorInputAttachments;
                p->maxPerStageUpdateAfterBindResources = 500000;
                p->maxDescriptorSetUpdateAfterBindSamplers = 500000;
                p->maxDescriptorSetUpdateAfterBindUniformBuffers =
                    dl.maxDescriptorSetUniformBuffers;
                p->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic =
                    dl.maxDescriptorSetUniformBuffersDynamic;
                p->maxDescriptorSetUpdateAfterBindStorageBuffers = 500000;
                p->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic =
                    dl.maxDescriptorSetStorageBuffersDynamic;
                p->maxDescriptorSetUpdateAfterBindSampledImages = 500000;
                p->maxDescriptorSetUpdateAfterBindStorageImages = 500000;
                p->maxDescriptorSetUpdateAfterBindInputAttachments =
                    dl.maxDescriptorSetInputAttachments;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceRobustness2PropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT;
                p->robustStorageBufferAccessSizeAlignment = 1;
                p->robustUniformBufferAccessSizeAlignment = 1;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT;
                if (find_device_extension(
                        "VK_EXT_shader_module_identifier") != nullptr) {
                    std::memcpy(
                        p->shaderModuleIdentifierAlgorithmUUID,
                        kAuroraShaderModuleIdentifierAlgorithmUUID,
                        VK_UUID_SIZE);
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDevicePipelineRobustnessPropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES_EXT;
                // Reported defaults describe out-of-bounds behavior when no
                // robustness features are enabled: the compiler emits no
                // buffer or vertex-input guards unless robust features are
                // requested, while the storage-image path is always guarded
                // (out-of-range loads read zero and writes are discarded) even
                // without robustImageAccess/robustImageAccess2.
                p->defaultRobustnessStorageBuffers =
                    VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
                p->defaultRobustnessUniformBuffers =
                    VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
                p->defaultRobustnessVertexInputs =
                    VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
                p->defaultRobustnessImages =
                    VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_EXT;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceMultiDrawPropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT;
                p->maxMultiDrawCount = 64;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceIDProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
                std::memcpy(p->deviceUUID, kAuroraDeviceUUID, VK_UUID_SIZE);
                std::memcpy(p->driverUUID, kAuroraDriverUUID, VK_UUID_SIZE);
                p->deviceLUIDValid = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT: {
                auto* p = reinterpret_cast<
                    VkPhysicalDevicePCIBusInfoPropertiesEXT*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
                // The UMA SoC model has no discrete PCI function; report the
                // zero (root) address when the struct is queried. The
                // VK_EXT_pci_bus_info extension itself is not advertised.
                p->pciDomain = 0;
                p->pciBus = 0;
                p->pciDevice = 0;
                p->pciFunction = 0;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceFloatControlsProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
                // The RefBackend uses the host's IEEE-754 float operations.
                p->denormBehaviorIndependence =
                    VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
                p->roundingModeIndependence =
                    VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
                p->shaderSignedZeroInfNanPreserveFloat16 = VK_TRUE;
                p->shaderSignedZeroInfNanPreserveFloat32 = VK_TRUE;
                p->shaderDenormPreserveFloat32 = VK_TRUE;
                p->shaderDenormPreserveFloat16 = VK_TRUE;
                p->shaderRoundingModeRTEFloat16 = VK_TRUE;
                p->shaderRoundingModeRTEFloat32 = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceShaderIntegerDotProductProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
                // Dot products are emulated with ALU instructions, not
                // hardware-accelerated: no *_accelerated flag is raised.
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceTimelineSemaphoreProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES;
                p->maxTimelineSemaphoreValueDifference =
                    std::numeric_limits<uint64_t>::max();
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceSamplerFilterMinmaxProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES;
                // The bounded min/max subset does not guarantee the minimum
                // single-component format set (depth/R8/R16 sampling stays
                // compare-only) and image views support identity/RGBA
                // component mappings only.
                p->filterMinmaxSingleComponentFormats = VK_FALSE;
                p->filterMinmaxImageComponentMapping = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceInlineUniformBlockProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES;
                p->maxInlineUniformBlockSize = kMaxInlineUniformBlockSize;
                p->maxPerStageDescriptorInlineUniformBlocks =
                    kMaxPerStageInlineUniformBlocks;
                p->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks =
                    kMaxPerStageInlineUniformBlocks;
                p->maxDescriptorSetInlineUniformBlocks =
                    kMaxDescriptorSetInlineUniformBlocks;
                p->maxDescriptorSetUpdateAfterBindInlineUniformBlocks =
                    kMaxDescriptorSetInlineUniformBlocks;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceMaintenance4Properties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES;
                p->maxBufferSize = kMaxBufferSize;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceMaintenance6PropertiesKHR*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR;
                // Uncompressed block-texel views remain single-layer
                // (VUID-VkImageViewCreateInfo-image-09487 enforced by
                // block_texel_view_subresource_ok), fragment shading rate is
                // not implemented, and YCbCr combined-image-sampler formats
                // each consume one descriptor.
                p->blockTexelViewCompatibleMultipleLayers = VK_FALSE;
                p->maxCombinedImageSamplerDescriptorCount =
                    kMaxCombinedImageSamplerDescriptorCount;
                p->fragmentShadingRateClampCombinerInputs = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceMaintenance7PropertiesKHR*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR;
                // Fragment shading rate attachments are not implemented
                // (VK_KHR_fragment_shading_rate is not advertised and FSR
                // pNext structures reject), so robust FSR attachment access
                // is truthfully false.  Combined depth/stencil storage uses
                // packed words whose single-aspect writes preserve/update the
                // sibling aspect via read-modify-write, so separate
                // depth/stencil attachment access is truthfully false.
                p->robustFragmentShadingRateAttachmentAccess = VK_FALSE;
                p->separateDepthStencilAttachmentAccess = VK_FALSE;
                p->maxDescriptorSetTotalUniformBuffersDynamic =
                    kMaxDescriptorSetTotalUniformBuffersDynamic;
                p->maxDescriptorSetTotalStorageBuffersDynamic =
                    kMaxDescriptorSetTotalStorageBuffersDynamic;
                p->maxDescriptorSetTotalBuffersDynamic =
                    kMaxDescriptorSetTotalBuffersDynamic;
                p->maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic =
                    kMaxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic;
                p->maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic =
                    kMaxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic;
                p->maxDescriptorSetUpdateAfterBindTotalBuffersDynamic =
                    kMaxDescriptorSetUpdateAfterBindTotalBuffersDynamic;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceMaintenance5PropertiesKHR*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR;
                // Early-fragment sample counting/coverage order is not
                // guaranteed after sample counting (false is the permitted
                // relaxed behavior), and depth/stencil SWIZZLE_ONE has no
                // defined guarantee.  Polygon point rasterization uses the
                // per-vertex PointSize with the feature's 1.0 default on both
                // backends.  Width-1 non-strict lines use the diamond-exit
                // (Bresenham) rule (false), while width>1 uses the
                // rectangular/parallelogram coverage path (true).
                p->earlyFragmentMultisampleCoverageAfterSampleCounting =
                    VK_FALSE;
                p->earlyFragmentSampleMaskTestBeforeSampleCounting = VK_FALSE;
                p->depthStencilSwizzleOneSupport = VK_FALSE;
                p->polygonModePointSize = VK_TRUE;
                p->nonStrictSinglePixelWideLinesUseParallelogram = VK_FALSE;
                p->nonStrictWideLinesUseParallelogram = VK_TRUE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceLayeredApiPropertiesListKHR*>(s);
                VkPhysicalDeviceLayeredApiPropertiesKHR* layered = p->pLayeredApis;
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR;
                // This ICD is not a layered implementation: report zero
                // layered APIs and never write pLayeredApis entries (or
                // forward nested VkPhysicalDeviceLayeredApiVulkanPropertiesKHR
                // found in those untouched entries).
                p->layeredApiCount = 0;
                p->pLayeredApis = layered;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceSubgroupSizeControlProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
                if (subgroup_size_control_available) {
                    p->minSubgroupSize = kMinSubgroupSize;
                    p->maxSubgroupSize = kMaxSubgroupSize;
                    p->maxComputeWorkgroupSubgroups =
                        kMaxComputeWorkgroupSubgroups;
                    p->requiredSubgroupSizeStages =
                        kRequiredSubgroupSizeStages;
                }
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceTexelBufferAlignmentProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES;
                p->storageTexelBufferOffsetAlignmentBytes =
                    kStorageTexelBufferOffsetAlignmentBytes;
                p->storageTexelBufferOffsetSingleTexelAlignment =
                    kStorageTexelBufferOffsetSingleTexelAlignment;
                p->uniformTexelBufferOffsetAlignmentBytes =
                    kUniformTexelBufferOffsetAlignmentBytes;
                p->uniformTexelBufferOffsetSingleTexelAlignment =
                    kUniformTexelBufferOffsetSingleTexelAlignment;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceMultiviewProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES;
                p->maxMultiviewViewCount = kMaxMultiviewViewCount;
                p->maxMultiviewInstanceIndex = kMaxMultiviewInstanceIndex;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceProtectedMemoryProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES;
                p->protectedNoFault = VK_FALSE;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDevicePointClippingProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES;
                p->pointClippingBehavior =
                    VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceMaintenance3Properties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
                p->maxPerSetDescriptors = kMaxPerSetDescriptors;
                p->maxMemoryAllocationSize = kMaxMemoryAllocationSize;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: {
                auto* p =
                    reinterpret_cast<VkPhysicalDeviceDriverProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
                p->driverID = VK_DRIVER_ID_MESA_LLVMPIPE;
                std::snprintf(p->driverName, sizeof p->driverName,
                              "aurora AISA RefBackend");
                std::snprintf(p->driverInfo, sizeof p->driverInfo,
                              "Aurora Vulkan compute subset");
                p->conformanceVersion = {0, 0, 0, 0};
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR: {
                auto* p = reinterpret_cast<
                    VkPhysicalDeviceCooperativeMatrixPropertiesKHR*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                // Cooperative matrix is not advertised or supported.
                p->cooperativeMatrixSupportedStages = 0;
                break;
            }
            default:
                break;
        }
        s->pNext = next;  // memset() above may have cleared it
        s = next;
    }
    (void)physicalDevice;
}

static bool validate_queue_family_props2_chain(
    const VkQueueFamilyProperties2& props) {
    if (props.sType != VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2) {
        ICD_ERROR("vkGetPhysicalDeviceQueueFamilyProperties2: bad "
                  "VkQueueFamilyProperties2 sType %u",
                  static_cast<unsigned>(props.sType));
        return false;
    }
    std::vector<const void*> visited;
    visited.push_back(&props);
    bool seen_global_priority = false;
    int chain_count = 0;
    const VkBaseInStructure* s =
        reinterpret_cast<const VkBaseInStructure*>(props.pNext);
    while (s) {
        if (++chain_count > 16) {
            ICD_ERROR("vkGetPhysicalDeviceQueueFamilyProperties2: malformed "
                      "or cyclic pNext chain");
            return false;
        }
        for (const void* seen : visited) {
            if (seen == s) {
                ICD_ERROR("vkGetPhysicalDeviceQueueFamilyProperties2: cyclic "
                          "pNext chain");
                return false;
            }
        }
        visited.push_back(s);
        if (s->sType ==
            VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR) {
            if (seen_global_priority) {
                ICD_ERROR("vkGetPhysicalDeviceQueueFamilyProperties2: "
                          "duplicate VkQueueFamilyGlobalPriorityProperties"
                          "KHR in pNext");
                return false;
            }
            seen_global_priority = true;
        } else {
            ICD_ERROR("vkGetPhysicalDeviceQueueFamilyProperties2: "
                      "unsupported pNext structure sType %u",
                      static_cast<unsigned>(s->sType));
            return false;
        }
        s = s->pNext;
    }
    return true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties2(
    VkPhysicalDevice physicalDevice, uint32_t* pCount,
    VkQueueFamilyProperties2* pProps) {
    if (!pCount) return;
    if (!pProps) {
        *pCount = 1;
        return;
    }
    const uint32_t n = *pCount < 1 ? 0u : 1u;
    if (n == 0) {
        *pCount = 0;
        return;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (!validate_queue_family_props2_chain(pProps[i])) return;
    }
    for (uint32_t i = 0; i < n; ++i) {
        pProps[i].queueFamilyProperties = g_physical.queue_family;
        VkBaseOutStructure* s =
            reinterpret_cast<VkBaseOutStructure*>(pProps[i].pNext);
        while (s) {
            VkBaseOutStructure* next = s->pNext;
            auto* p = reinterpret_cast<
                VkQueueFamilyGlobalPriorityPropertiesKHR*>(s);
            std::memset(p, 0, sizeof *p);
            p->sType =
                VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR;
            // The single UMA queue family accepts and reports only the
            // default MEDIUM priority.  The supported list is a continuous
            // ascending sequence (one element); all unused slots stay zero.
            p->priorityCount = 1;
            p->priorities[0] = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
            s->pNext = next;
            s = next;
        }
    }
    *pCount = n;
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties2* pProps) {
    if (!pProps) return;
    pProps->memoryProperties = g_physical.memory;
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties2(
    VkPhysicalDevice physicalDevice, VkFormat format,
    VkFormatProperties2* pProps) {
    if (!pProps) return;
    vkGetPhysicalDeviceFormatProperties(physicalDevice, format,
                                        &pProps->formatProperties);
    // Vulkan 1.3 / VK_KHR_format_feature_flags2: mirror the core format
    // feature flags into any chained VkFormatProperties3 output structure.
    for (VkBaseOutStructure* s =
             reinterpret_cast<VkBaseOutStructure*>(pProps->pNext);
         s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3) {
            auto* f3 = reinterpret_cast<VkFormatProperties3*>(s);
            f3->linearTilingFeatures =
                pProps->formatProperties.linearTilingFeatures;
            f3->optimalTilingFeatures =
                pProps->formatProperties.optimalTilingFeatures;
            f3->bufferFeatures = pProps->formatProperties.bufferFeatures;
        }
    }
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPhysicalDeviceImageFormatProperties2(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceImageFormatInfo2* pImageFormatInfo,
    VkImageFormatProperties2* pImageFormatProperties) {
    if (!pImageFormatInfo || !pImageFormatProperties)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pImageFormatInfo->sType !=
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2) {
        ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: bad "
                  "pImageFormatInfo sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    bool has_external_info = false;
    VkExternalMemoryHandleTypeFlagBits external_handle_type =
        static_cast<VkExternalMemoryHandleTypeFlagBits>(0);
    std::vector<VkFormat> format_list;
    bool seen_format_list = false;
    bool seen_compression_control = false;
    bool has_stencil_usage_info = false;
    VkImageUsageFlags stencil_usage = 0;
    uint32_t chain_api = kApiVersion;
    const VkPhysicalDevice_T* chain_pd =
        reinterpret_cast<const VkPhysicalDevice_T*>(physicalDevice);
    if (chain_pd && is_obj(&chain_pd->h, ObjType::PhysicalDevice))
        chain_api = chain_pd->instance_api_version;
    int chain_count = 0;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(
                 pImageFormatInfo->pNext);
         s;) {
        const VkBaseInStructure* next = s->pNext;
        if (++chain_count > 64) {
            ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: malformed "
                      "or cyclic pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s->sType ==
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO) {
            if (has_external_info) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "duplicate VkPhysicalDeviceExternalImageFormatInfo");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const auto* ext =
                reinterpret_cast<const VkPhysicalDeviceExternalImageFormatInfo*>(
                    s);
            has_external_info = true;
            external_handle_type = ext->handleType;
            s = next;
            continue;
        }
        if (s->sType == VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO) {
            if (chain_api < VK_API_VERSION_1_2 &&
                find_device_extension("VK_EXT_separate_stencil_usage",
                                      chain_api) == nullptr) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "VkImageStencilUsageCreateInfo requires Vulkan 1.2 "
                          "or the VK_EXT_separate_stencil_usage extension");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (has_stencil_usage_info) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "duplicate VkImageStencilUsageCreateInfo in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const auto* su =
                reinterpret_cast<const VkImageStencilUsageCreateInfo*>(s);
            if ((su->stencilUsage & ~kKnownImageUsageMask) != 0) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "VkImageStencilUsageCreateInfo stencilUsage 0x%x is "
                          "not a valid combination of VkImageUsageFlagBits "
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
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "VkImageStencilUsageCreateInfo stencilUsage 0x%x "
                          "with TRANSIENT_ATTACHMENT may only contain "
                          "DEPTH_STENCIL_ATTACHMENT or INPUT_ATTACHMENT bits "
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
        if (s->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
            if (seen_format_list) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "duplicate VkImageFormatListCreateInfo in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            seen_format_list = true;
            const auto* fl =
                reinterpret_cast<const VkImageFormatListCreateInfo*>(s);
            if (fl->viewFormatCount != 0 && !fl->pViewFormats) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "VkImageFormatListCreateInfo has viewFormatCount %u "
                          "with a null pViewFormats", fl->viewFormatCount);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (fl->viewFormatCount != 0)
                format_list.assign(fl->pViewFormats,
                                   fl->pViewFormats + fl->viewFormatCount);
            s = next;
            continue;
        }
        if (s->sType == VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT) {
            if (seen_compression_control) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "duplicate VkImageCompressionControlEXT in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!find_device_extension(
                    "VK_EXT_image_compression_control")) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "VkImageCompressionControlEXT requires "
                          "VK_EXT_image_compression_control");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            seen_compression_control = true;
            const auto* cc = reinterpret_cast<
                const VkImageCompressionControlEXT*>(s);
            bool fixed_rate_requested = false;
            VkResult vr = validate_image_compression_control_fields(
                cc, pImageFormatInfo->format,
                "vkGetPhysicalDeviceImageFormatProperties2",
                &fixed_rate_requested);
            (void)fixed_rate_requested;
            if (vr != VK_SUCCESS) return vr;
            s = next;
            continue;
        }
        ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: unsupported "
                  "pImageFormatInfo pNext structure sType %u",
                  static_cast<unsigned>(s->sType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkImageUsageFlags effective_query_usage = pImageFormatInfo->usage;
    if (has_stencil_usage_info) {
        const VkFormat fmt = pImageFormatInfo->format;
        if (!format_has_depth_aspect(fmt) || !format_has_stencil_aspect(fmt)) {
            ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                      "VkImageStencilUsageCreateInfo requires a format with "
                      "both depth and stencil aspects (D24_UNORM_S8_UINT or "
                      "D32_SFLOAT_S8_UINT); format %d rejected",
                      static_cast<int>(fmt));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        const bool usage_ds =
            (pImageFormatInfo->usage &
             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
        const bool stencil_ds =
            (stencil_usage &
             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
        const bool usage_transient =
            (pImageFormatInfo->usage &
             VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0;
        const bool stencil_transient =
            (stencil_usage &
             VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0;
        if (pImageFormatInfo->usage == 0) {
            ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: query "
                      "usage must not be zero with VkImageStencilUsageCreateInfo");
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        if (usage_ds != stencil_ds || usage_transient != stencil_transient) {
            ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: query "
                      "usage 0x%x and VkImageStencilUsageCreateInfo "
                      "stencilUsage 0x%x must agree on "
                      "DEPTH_STENCIL_ATTACHMENT and TRANSIENT_ATTACHMENT bits",
                      static_cast<unsigned>(pImageFormatInfo->usage),
                      static_cast<unsigned>(stencil_usage));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!is_supported_separate_stencil_usage(fmt, stencil_usage)) {
            ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                      "VkImageStencilUsageCreateInfo stencilUsage 0x%x is "
                      "outside the supported usage bits for format %d",
                      static_cast<unsigned>(stencil_usage),
                      static_cast<int>(fmt));
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        effective_query_usage |= stencil_usage;
    }
    if (pImageFormatProperties->sType !=
        VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2) {
        ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: bad output "
                  "sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkExternalImageFormatProperties* external_out = nullptr;
    VkSamplerYcbcrConversionImageFormatProperties* ycbcr_out = nullptr;
    VkImageCompressionPropertiesEXT* compression_out = nullptr;
    int output_chain_count = 0;
    for (VkBaseOutStructure* s = reinterpret_cast<VkBaseOutStructure*>(
             pImageFormatProperties->pNext);
         s;) {
        VkBaseOutStructure* next = s->pNext;
        if (++output_chain_count > 64) {
            ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: malformed "
                      "or cyclic output pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s->sType == VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES) {
            if (external_out) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "duplicate VkExternalImageFormatProperties output");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            external_out = reinterpret_cast<VkExternalImageFormatProperties*>(s);
            s = next;
            continue;
        }
        if (s->sType ==
            VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES) {
            if (ycbcr_out) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "duplicate "
                          "VkSamplerYcbcrConversionImageFormatProperties "
                          "output");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            ycbcr_out = reinterpret_cast<
                VkSamplerYcbcrConversionImageFormatProperties*>(s);
            s = next;
            continue;
        }
        if (s->sType == VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT) {
            if (compression_out) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "duplicate VkImageCompressionPropertiesEXT output");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!find_device_extension(
                    "VK_EXT_image_compression_control")) {
                ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: "
                          "VkImageCompressionPropertiesEXT requires "
                          "VK_EXT_image_compression_control");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            auto* cp = reinterpret_cast<VkImageCompressionPropertiesEXT*>(s);
            compression_out = cp;
            s = next;
            continue;
        }
        ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: unsupported "
                  "output pNext structure sType %u",
                  static_cast<unsigned>(s->sType));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const bool external_query =
        has_external_info &&
        external_handle_type != static_cast<VkExternalMemoryHandleTypeFlagBits>(0);
    if (external_query) {
        const VkPhysicalDevice_T* pd =
            reinterpret_cast<const VkPhysicalDevice_T*>(physicalDevice);
        if (!pd || !is_obj(&pd->h, ObjType::PhysicalDevice) ||
            !pd->external_memory_capabilities) {
            ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: external "
                      "memory capabilities are not enabled for this instance");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (!external_handle_type_supported(external_handle_type)) {
            ICD_ERROR("vkGetPhysicalDeviceImageFormatProperties2: external "
                      "handle type 0x%x is not supported (only "
                      "OPAQUE_FD)",
                      static_cast<unsigned>(external_handle_type));
            std::memset(&pImageFormatProperties->imageFormatProperties, 0,
                        sizeof pImageFormatProperties->imageFormatProperties);
            if (external_out)
                std::memset(&external_out->externalMemoryProperties, 0,
                            sizeof external_out->externalMemoryProperties);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    if (ycbcr_out)
        ycbcr_out->combinedImageSamplerDescriptorCount = 1;
    uint32_t api = kApiVersion;
    const auto* pd =
        reinterpret_cast<const VkPhysicalDevice_T*>(physicalDevice);
    if (pd && is_obj(&pd->h, ObjType::PhysicalDevice))
        api = pd->instance_api_version;
    const VkResult base_result = query_image_format_properties_impl(
        pImageFormatInfo->format, pImageFormatInfo->type,
        pImageFormatInfo->tiling, effective_query_usage,
        pImageFormatInfo->flags,
        seen_format_list ? &format_list : nullptr, api,
        &pImageFormatProperties->imageFormatProperties);
    if (external_out) {
        std::memset(&external_out->externalMemoryProperties, 0,
                    sizeof external_out->externalMemoryProperties);
        if (base_result == VK_SUCCESS && external_query)
            fill_external_memory_properties(
                &external_out->externalMemoryProperties, external_handle_type);
    }
    if (compression_out && base_result == VK_SUCCESS) {
        // This implementation has one uncompressed UMA backing and supports no
        // fixed-rate compression rates; the format query truthfully reports no
        // fixed-rate support (DEFAULT/NONE), matching the extension contract.
        compression_out->imageCompressionFlags =
            VK_IMAGE_COMPRESSION_DEFAULT_EXT;
        compression_out->imageCompressionFixedRateFlags =
            VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
    }
    return base_result;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceSparseImageFormatProperties(
    VkPhysicalDevice physicalDevice, VkFormat format, VkImageType type,
    VkSampleCountFlagBits samples, VkImageUsageFlags usage,
    VkImageTiling tiling, uint32_t* pPropertyCount,
    VkSparseImageFormatProperties* pProperties) {
    (void)physicalDevice;
    (void)format;
    (void)type;
    (void)samples;
    (void)usage;
    (void)tiling;
    (void)pProperties;
    if (pPropertyCount) *pPropertyCount = 0;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceSparseImageFormatProperties2(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceSparseImageFormatInfo2* pFormatInfo,
    uint32_t* pPropertyCount,
    VkSparseImageFormatProperties2* pProperties) {
    (void)physicalDevice;
    (void)pProperties;
    if (!pPropertyCount) return;
    *pPropertyCount = 0;
    if (!pFormatInfo ||
        pFormatInfo->sType !=
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SPARSE_IMAGE_FORMAT_INFO_2) {
        ICD_ERROR("vkGetPhysicalDeviceSparseImageFormatProperties2: null "
                  "pFormatInfo or bad sType");
        return;
    }
    int chain_count = 0;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pFormatInfo->pNext);
         s; s = s->pNext) {
        if (++chain_count > 64) {
            ICD_ERROR("vkGetPhysicalDeviceSparseImageFormatProperties2: "
                      "malformed or cyclic pNext chain");
            return;
        }
        ICD_ERROR("vkGetPhysicalDeviceSparseImageFormatProperties2: "
                  "unsupported pNext structure sType %u in a device without "
                  "sparse binding support",
                  static_cast<unsigned>(s->sType));
        return;
    }
    // Sparse binding is not advertised (sparseAddressSpaceSize = 0 and the
    // sparseBinding feature is false), so every format/usage reports zero
    // sparse image format properties consistently with the sparse memory
    // requirement queries.
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceSparseImageFormatProperties2KHR(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceSparseImageFormatInfo2* pFormatInfo,
    uint32_t* pPropertyCount,
    VkSparseImageFormatProperties2* pProperties) {
    vkGetPhysicalDeviceSparseImageFormatProperties2(
        physicalDevice, pFormatInfo, pPropertyCount, pProperties);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceExternalBufferProperties(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceExternalBufferInfo* pExternalBufferInfo,
    VkExternalBufferProperties* pExternalBufferProperties) {
    if (!pExternalBufferProperties) return;
    std::memset(&pExternalBufferProperties->externalMemoryProperties, 0,
                sizeof pExternalBufferProperties->externalMemoryProperties);
    if (!is_obj(reinterpret_cast<ObjHeader*>(physicalDevice),
                ObjType::PhysicalDevice)) {
        ICD_ERROR("vkGetPhysicalDeviceExternalBufferProperties: invalid "
                  "physical device");
        return;
    }
    const VkPhysicalDevice_T* pd =
        reinterpret_cast<const VkPhysicalDevice_T*>(physicalDevice);
    if (!pd->external_memory_capabilities) {
        ICD_ERROR("vkGetPhysicalDeviceExternalBufferProperties: external "
                  "memory capabilities are not enabled for this instance");
        return;
    }
    if (!pExternalBufferInfo) {
        ICD_ERROR("vkGetPhysicalDeviceExternalBufferProperties: null info");
        return;
    }
    if (pExternalBufferInfo->sType !=
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO) {
        ICD_ERROR("vkGetPhysicalDeviceExternalBufferProperties: bad info "
                  "sType");
        return;
    }
    VkBufferUsageFlags2KHR effective_usage = pExternalBufferInfo->usage;
    bool usage2_seen = false;
    int chain_count = 0;
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(
                 pExternalBufferInfo->pNext);
         b; b = b->pNext) {
        if (++chain_count > 16) {
            ICD_ERROR("vkGetPhysicalDeviceExternalBufferProperties: malformed "
                      "or cyclic pNext chain");
            return;
        }
        if (b->sType !=
            VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            ICD_ERROR("vkGetPhysicalDeviceExternalBufferProperties: "
                      "unsupported pNext structure sType %u",
                      static_cast<unsigned>(b->sType));
            return;
        }
        if (usage2_seen) {
            ICD_ERROR("vkGetPhysicalDeviceExternalBufferProperties: duplicate "
                      "VkBufferUsageFlags2CreateInfoKHR");
            return;
        }
        if (!aurora_icd::find_device_extension(
                "VK_KHR_maintenance5", pd->instance_api_version)) {
            ICD_ERROR("vkGetPhysicalDeviceExternalBufferProperties: "
                      "VkBufferUsageFlags2CreateInfoKHR requires "
                      "VK_KHR_maintenance5 support for this API profile");
            return;
        }
        usage2_seen = true;
        effective_usage = reinterpret_cast<
            const VkBufferUsageFlags2CreateInfoKHR*>(b)->usage;
    }
    if (!external_handle_type_supported(pExternalBufferInfo->handleType))
        return;
    if (pExternalBufferInfo->flags != 0 ||
        !buffer_usage_flags2_supported(effective_usage))
        return;
    fill_external_memory_properties(
        &pExternalBufferProperties->externalMemoryProperties,
        pExternalBufferInfo->handleType);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceExternalBufferPropertiesKHR(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceExternalBufferInfo* pExternalBufferInfo,
    VkExternalBufferProperties* pExternalBufferProperties) {
    vkGetPhysicalDeviceExternalBufferProperties(
        physicalDevice, pExternalBufferInfo, pExternalBufferProperties);
}

namespace aurora_icd {

bool ext_instance_supports_fence_capabilities(const VkPhysicalDevice_T* pd) {
    return pd && (pd->instance_api_version >= VK_API_VERSION_1_1 ||
                  pd->instance_extensions.count(
                      "VK_KHR_external_fence_capabilities") != 0);
}

bool ext_instance_supports_sem_capabilities(const VkPhysicalDevice_T* pd) {
    return pd && (pd->instance_api_version >= VK_API_VERSION_1_1 ||
                  pd->instance_extensions.count(
                      "VK_KHR_external_semaphore_capabilities") != 0);
}

// Device-side availability of the Vulkan 1.1 core external fence/semaphore
// object model (VkExport*CreateInfo, VkImport*Flags).  On a Vulkan 1.1+
// instance this is core functionality; on a 1.0 instance it requires both the
// device extension and its capability instance extension.
bool ext_fence_core_available(const VkDevice_T* d) {
    if (!d) return false;
    if (d->instance_api_version >= VK_API_VERSION_1_1) return true;
    return d->enabled_extensions.count("VK_KHR_external_fence") != 0 &&
           d->instance_extensions.count(
               "VK_KHR_external_fence_capabilities") != 0;
}

bool ext_sem_core_available(const VkDevice_T* d) {
    if (!d) return false;
    if (d->instance_api_version >= VK_API_VERSION_1_1) return true;
    return d->enabled_extensions.count("VK_KHR_external_semaphore") != 0 &&
           d->instance_extensions.count(
               "VK_KHR_external_semaphore_capabilities") != 0;
}

bool ext_fence_fd_available(const VkDevice_T* d) {
    return ext_fence_core_available(d) &&
           d->enabled_extensions.count("VK_KHR_external_fence_fd") != 0;
}

bool ext_sem_fd_available(const VkDevice_T* d) {
    return ext_sem_core_available(d) &&
           d->enabled_extensions.count("VK_KHR_external_semaphore_fd") != 0;
}

bool valid_single_handle_bit(VkFlags handle) {
    return handle != 0 && (handle & (handle - 1)) == 0;
}

void zero_fence_props(VkExternalFenceProperties* p) {
    if (!p) return;
    p->sType = VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES;
    p->exportFromImportedHandleTypes = 0;
    p->compatibleHandleTypes = 0;
    p->externalFenceFeatures = 0;
}

void zero_semaphore_props(VkExternalSemaphoreProperties* p) {
    if (!p) return;
    p->sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
    p->exportFromImportedHandleTypes = 0;
    p->compatibleHandleTypes = 0;
    p->externalSemaphoreFeatures = 0;
}

}  // namespace aurora_icd

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceExternalFenceProperties(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceExternalFenceInfo* pExternalFenceInfo,
    VkExternalFenceProperties* pExternalFenceProperties) {
    if (!is_obj(reinterpret_cast<ObjHeader*>(physicalDevice),
                ObjType::PhysicalDevice) ||
        !pExternalFenceInfo || !pExternalFenceProperties) {
        ICD_ERROR("vkGetPhysicalDeviceExternalFenceProperties: invalid "
                  "physical device or null argument");
        zero_fence_props(pExternalFenceProperties);
        return;
    }
    zero_fence_props(pExternalFenceProperties);
    if (!ext_instance_supports_fence_capabilities(
            reinterpret_cast<const VkPhysicalDevice_T*>(physicalDevice))) {
        ICD_ERROR("vkGetPhysicalDeviceExternalFenceProperties: requires "
                  "Vulkan 1.1 or VK_KHR_external_fence_capabilities");
        return;
    }
    if (pExternalFenceInfo->sType !=
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FENCE_INFO ||
        pExternalFenceInfo->pNext != nullptr) {
        ICD_ERROR("vkGetPhysicalDeviceExternalFenceProperties: bad sType or "
                  "unsupported pNext");
        return;
    }
    if (!valid_single_handle_bit(pExternalFenceInfo->handleType)) {
        ICD_ERROR("vkGetPhysicalDeviceExternalFenceProperties: invalid "
                  "handleType 0x%x",
                  static_cast<unsigned>(pExternalFenceInfo->handleType));
        return;
    }
    if (pExternalFenceInfo->handleType !=
        VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT) {
        // Valid but unsupported external fence handle types report zero
        // features (e.g. SYNC_FD, Win32).
        return;
    }
    pExternalFenceProperties->exportFromImportedHandleTypes =
        VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
    pExternalFenceProperties->compatibleHandleTypes =
        VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
    pExternalFenceProperties->externalFenceFeatures =
        VK_EXTERNAL_FENCE_FEATURE_EXPORTABLE_BIT |
        VK_EXTERNAL_FENCE_FEATURE_IMPORTABLE_BIT;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceExternalFencePropertiesKHR(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceExternalFenceInfo* pExternalFenceInfo,
    VkExternalFenceProperties* pExternalFenceProperties) {
    vkGetPhysicalDeviceExternalFenceProperties(
        physicalDevice, pExternalFenceInfo, pExternalFenceProperties);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceExternalSemaphoreProperties(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceExternalSemaphoreInfo* pExternalSemaphoreInfo,
    VkExternalSemaphoreProperties* pExternalSemaphoreProperties) {
    if (!is_obj(reinterpret_cast<ObjHeader*>(physicalDevice),
                ObjType::PhysicalDevice) ||
        !pExternalSemaphoreInfo || !pExternalSemaphoreProperties) {
        ICD_ERROR("vkGetPhysicalDeviceExternalSemaphoreProperties: invalid "
                  "physical device or null argument");
        zero_semaphore_props(pExternalSemaphoreProperties);
        return;
    }
    zero_semaphore_props(pExternalSemaphoreProperties);
    if (!ext_instance_supports_sem_capabilities(
            reinterpret_cast<const VkPhysicalDevice_T*>(physicalDevice))) {
        ICD_ERROR("vkGetPhysicalDeviceExternalSemaphoreProperties: requires "
                  "Vulkan 1.1 or VK_KHR_external_semaphore_capabilities");
        return;
    }
    if (pExternalSemaphoreInfo->sType !=
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO) {
        ICD_ERROR("vkGetPhysicalDeviceExternalSemaphoreProperties: bad sType");
        return;
    }
    const VkSemaphoreTypeCreateInfo* type_info = nullptr;
    int prop_chain_count = 0;
    for (const VkBaseInStructure* b = reinterpret_cast<
             const VkBaseInStructure*>(pExternalSemaphoreInfo->pNext);
         b; b = b->pNext) {
        if (++prop_chain_count > 16 ||
            b->sType != VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO ||
            type_info) {
            ICD_ERROR("vkGetPhysicalDeviceExternalSemaphoreProperties: "
                      "malformed, unsupported or duplicate pNext structure "
                      "sType %u",
                      static_cast<unsigned>(b->sType));
            return;
        }
        type_info = reinterpret_cast<const VkSemaphoreTypeCreateInfo*>(b);
    }
    if (type_info &&
        type_info->semaphoreType != VK_SEMAPHORE_TYPE_BINARY &&
        type_info->semaphoreType != VK_SEMAPHORE_TYPE_TIMELINE) {
        ICD_ERROR("vkGetPhysicalDeviceExternalSemaphoreProperties: invalid "
                  "semaphoreType %d",
                  static_cast<int>(type_info->semaphoreType));
        return;
    }
    if (!valid_single_handle_bit(pExternalSemaphoreInfo->handleType)) {
        ICD_ERROR("vkGetPhysicalDeviceExternalSemaphoreProperties: invalid "
                  "handleType 0x%x",
                  static_cast<unsigned>(pExternalSemaphoreInfo->handleType));
        return;
    }
    if (pExternalSemaphoreInfo->handleType !=
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
        // Valid but unsupported external semaphore handle types (SYNC_FD,
        // Win32, dma-buf/syncobj, ...) report zero features.
        return;
    }
    pExternalSemaphoreProperties->exportFromImportedHandleTypes =
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    pExternalSemaphoreProperties->compatibleHandleTypes =
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    pExternalSemaphoreProperties->externalSemaphoreFeatures =
        VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT |
        VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceExternalSemaphorePropertiesKHR(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceExternalSemaphoreInfo* pExternalSemaphoreInfo,
    VkExternalSemaphoreProperties* pExternalSemaphoreProperties) {
    vkGetPhysicalDeviceExternalSemaphoreProperties(
        physicalDevice, pExternalSemaphoreInfo, pExternalSemaphoreProperties);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceToolProperties(
    VkPhysicalDevice physicalDevice, uint32_t* pToolCount,
    VkPhysicalDeviceToolProperties* pToolProperties) {
    (void)physicalDevice;
    (void)pToolProperties;
    if (pToolCount) *pToolCount = 0;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
    VkPhysicalDevice physicalDevice, uint32_t* pPropertyCount,
    VkCooperativeMatrixPropertiesKHR* pProperties) {
    (void)physicalDevice;
    (void)pPropertyCount;
    (void)pProperties;
    ICD_ERROR("vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR: "
              "VK_KHR_cooperative_matrix is out of product scope and not "
              "supported");
    return VK_ERROR_FEATURE_NOT_PRESENT;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateDeviceExtensionProperties(VkPhysicalDevice physicalDevice,
                                     const char* pLayerName,
                                     uint32_t* pPropertyCount,
                                     VkExtensionProperties* pProperties) {
    (void)physicalDevice;
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    const uint32_t api = effective_api_version();
    const auto extensions =
        aurora_icd::advertised_device_extensions(api ? api : kApiVersion);
    const uint32_t count = static_cast<uint32_t>(extensions.size());
    if (!pProperties) {
        *pPropertyCount = count;
        return VK_SUCCESS;
    }
    const uint32_t n = *pPropertyCount < count ? *pPropertyCount : count;
    for (uint32_t i = 0; i < n; ++i) {
        std::memset(&pProperties[i], 0, sizeof pProperties[i]);
        std::snprintf(pProperties[i].extensionName,
                      sizeof pProperties[i].extensionName, "%s",
                      extensions[i]->name);
        pProperties[i].specVersion = extensions[i]->spec_version;
    }
    *pPropertyCount = n;
    return n < count ? VK_INCOMPLETE : VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateDeviceLayerProperties(VkPhysicalDevice physicalDevice,
                                 uint32_t* pPropertyCount,
                                 VkLayerProperties* pProperties) {
    (void)physicalDevice;
    (void)pProperties;
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    *pPropertyCount = 0;
    return VK_SUCCESS;
}
