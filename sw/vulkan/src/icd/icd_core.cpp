// Physical-device singleton initialization and common device/object helpers.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

namespace aurora_icd {

VkPhysicalDevice_T g_physical;
bool g_physical_initialized = false;

VkPhysicalDevice_T* physical_device() {
    if (!g_physical_initialized) {
        set_loader_magic_value(&g_physical);
        g_physical.h.magic = kMagic;
        g_physical.h.type = ObjType::PhysicalDevice;
        g_physical.h.object_id =
            g_next_object_id.fetch_add(1, std::memory_order_relaxed);
        VkPhysicalDeviceProperties& p = g_physical.props;
        const uint32_t api_version = effective_api_version();
        p.apiVersion = api_version ? api_version : kApiVersion;
        p.driverVersion = 1;
        p.vendorID = 0x4155;  // "AU"
        p.deviceID = 0x0001;
        p.deviceType = VK_PHYSICAL_DEVICE_TYPE_OTHER;
        std::snprintf(p.deviceName, sizeof p.deviceName,
                      sim_backend_requested()
                          ? "Aurora GPU (AISA SimBackend)"
                          : "Aurora GPU (AISA RefBackend)");
        p.pipelineCacheUUID[0] = 0xA0;
        p.pipelineCacheUUID[1] = 0x52;

        VkPhysicalDeviceLimits& l = p.limits;
        std::memset(&l, 0, sizeof l);
        l.maxImageDimension1D = 4096;
        l.maxImageDimension2D = 4096;
        l.maxImageDimension3D = aurora::abi::TEXTURE_MAX_DEPTH;
        l.maxImageDimensionCube = 4096;
        l.maxImageArrayLayers = kMaxImageArrayLayers;
        // Bounded texel-buffer element limit: views larger than this (in
        // texels of the view format) are rejected loudly.
        l.maxTexelBufferElements = 1u << 20;
        l.maxUniformBufferRange = 65536;
        l.maxStorageBufferRange = kHeapSize;
        l.maxPushConstantsSize = kMaxPushConstantBytes;
        l.maxMemoryAllocationCount = 4096;
        l.maxSamplerAllocationCount = 4000;
        l.bufferImageGranularity = 1;
        l.sparseAddressSpaceSize = 0;
        l.maxBoundDescriptorSets = 8;
        l.maxPerStageDescriptorSamplers = 16;
        l.maxPerStageDescriptorUniformBuffers = 16;
        l.maxPerStageDescriptorStorageBuffers = 16;
        l.maxPerStageDescriptorSampledImages = 16;
        l.maxPerStageDescriptorStorageImages = 8;
        l.maxPerStageDescriptorInputAttachments = 4;
        l.maxPerStageResources = 128;
        l.maxDescriptorSetSamplers = 64;
        l.maxDescriptorSetUniformBuffers = 64;
        l.maxDescriptorSetUniformBuffersDynamic =
            kMaxDescriptorSetUniformBuffersDynamic;
        l.maxDescriptorSetStorageBuffers = 64;
        l.maxDescriptorSetStorageBuffersDynamic =
            kMaxDescriptorSetStorageBuffersDynamic;
        l.maxDescriptorSetSampledImages = 64;
        l.maxDescriptorSetStorageImages = 32;
        l.maxDescriptorSetInputAttachments = 4;
        l.maxVertexInputAttributes = 16;
        l.maxVertexInputBindings = kMaxVertexInputBindings;
        l.maxVertexInputAttributeOffset = 2047;
        l.maxVertexInputBindingStride = 2048;
        l.maxVertexOutputComponents = 64;
        l.maxFragmentInputComponents = 64;
        l.maxFragmentOutputAttachments = 4;
        l.maxFragmentCombinedOutputResources = 4;
        l.maxComputeSharedMemorySize = 32 * 1024;
        // Bounded 3-D dispatch shape matching the AISA/CP/RTL ABI: each grid
        // axis up to 16 bits (total product must fit the 32-bit workgroup
        // index), max 128 threads per workgroup and per axis.
        l.maxComputeWorkGroupCount[0] = aurora::kAisaMaxWorkgroupCountAxis;
        l.maxComputeWorkGroupCount[1] = aurora::kAisaMaxWorkgroupCountAxis;
        l.maxComputeWorkGroupCount[2] = aurora::kAisaMaxWorkgroupCountAxis;
        l.maxComputeWorkGroupInvocations = aurora::kAisaMaxWorkgroupInvocations;
        l.maxComputeWorkGroupSize[0] = aurora::kAisaMaxWorkgroupSizeAxis;
        l.maxComputeWorkGroupSize[1] = aurora::kAisaMaxWorkgroupSizeAxis;
        l.maxComputeWorkGroupSize[2] = aurora::kAisaMaxWorkgroupSizeAxis;
        l.subPixelPrecisionBits = 4;
        // The TMU coordinate path uses signed/unsigned Q16.16 throughout
        // (RefBackend, Python emulator and RTL TextureUnit), so the honest
        // sub-texel weight precision is 16 bits.  Reporting the minimum 4
        // understates the contract and misleads conformance tolerance
        // checks for non-power-of-two sizes.
        l.subTexelPrecisionBits = 16;
        l.mipmapPrecisionBits = 4;
        // UINT32 indices are supported; the backend stages a contiguous
        // effective vertex range of at most 2^16 entries, which is a range
        // bound, not an index-value bound.
        l.maxDrawIndexedIndexValue = 0xFFFFFFFFu;
        l.maxDrawIndirectCount = kMaxDrawIndirectCount;
        l.maxSamplerLodBias = 8.0f;
        // Bounded rotated elliptical anisotropy: the TMU supports a
        // 1/2/4/8-tap budget and the derivative covariance eigen-ratio selects
        // the actual count up to this cap.
        l.maxSamplerAnisotropy = 8.0f;
        l.maxViewportDimensions[0] = 4096;
        l.maxViewportDimensions[1] = 4096;
        l.viewportBoundsRange[0] = -8192.0f;
        l.viewportBoundsRange[1] = 8191.0f;
        l.viewportSubPixelBits = 4;
        l.minMemoryMapAlignment = 4096;
        l.minTexelBufferOffsetAlignment = 4;
        l.minUniformBufferOffsetAlignment = 16;
        l.minStorageBufferOffsetAlignment = 16;
        l.minTexelOffset = -8;
        l.maxTexelOffset = 7;
        // Widened gather offset range; compiler validates constants against
        // these advertised limits and wraps each tap in the shader.
        l.minTexelGatherOffset = -32;
        l.maxTexelGatherOffset = 31;
        l.minInterpolationOffset = -0.5f;
        l.maxInterpolationOffset = 0.5f;
        l.subPixelInterpolationOffsetBits = 4;
        l.maxFramebufferWidth = 4096;
        l.maxFramebufferHeight = 4096;
        // Vulkan 1.2 minimum (256): 2D/2D_ARRAY colour/depth/input/resolve
        // attachments with 1..256 layers are supported per layer for loads,
        // stores, clears and resolves.  Vertex-stage BuiltIn Layer output
        // (shaderOutputLayer) routes fragments to the selected layer; draws
        // without it select layer 0 (or the multiview view index).
        l.maxFramebufferLayers = kMaxImageArrayLayers;
        l.framebufferColorSampleCounts =
            VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
            VK_SAMPLE_COUNT_8_BIT;
        // 1x, fixed-pattern 4x and 8x D32 depth attachments are supported.
        l.framebufferDepthSampleCounts =
            VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
            VK_SAMPLE_COUNT_8_BIT;
        l.framebufferStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
        l.framebufferNoAttachmentsSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
        l.maxColorAttachments = 4;
        l.sampledImageColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
        l.sampledImageIntegerSampleCounts = VK_SAMPLE_COUNT_1_BIT;
        l.sampledImageDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
        l.sampledImageStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
        // 1x storage-image accesses only; shaderStorageImageMultisample is
        // false and multisampled storage images are rejected.
        l.storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT;
        l.maxSampleMaskWords = 1;
        // Timestamp queries execute on the graphics/compute queue: the host
        // steady clock on RefBackend and the RTL CP TIMESTAMP counter on the
        // simulator.  The model treats one tick as one nanosecond (1 GHz
        // nominal timestamp clock), so timestampPeriod is 1.0.
        l.timestampComputeAndGraphics = VK_TRUE;
        l.timestampPeriod = 1.0f;
        // User-defined ClipDistance/CullDistance: up to 8 clip and 8 cull
        // planes, with at most 8 combined (matching the CTS user_defined
        // combined limit), implemented on both RefBackend and RTL.
        l.maxClipDistances = 8;
        l.maxCullDistances = 8;
        l.maxCombinedClipAndCullDistances = 8;
        l.discreteQueuePriorities = 2;
        // gl_PointSize is carried from the vertex stage to the rasterizer;
        // the bounded range is 1.0..64.0 in 1/16-pixel steps (largePoints).
        l.pointSizeRange[0] = 1.0f;
        l.pointSizeRange[1] = 64.0f;
        l.pointSizeGranularity = 1.0f / 16.0f;
        l.maxViewports = 16;
        l.maxFragmentDualSrcAttachments = 1;
        // Wide lines are supported for LINE_LIST/LINE_STRIP (including
        // adjacency and indexed strip restart) on the 1x path, in 1/16-pixel
        // steps from 1.0 to 8.0.  Width 1.0 keeps the diamond-exit rule.
        l.lineWidthRange[0] = 1.0f;
        l.lineWidthRange[1] = 8.0f;
        l.lineWidthGranularity = 1.0f / 16.0f;
        l.strictLines = VK_FALSE;
        l.standardSampleLocations = VK_TRUE;
        l.optimalBufferCopyOffsetAlignment = 1;
        l.optimalBufferCopyRowPitchAlignment = 1;
        l.nonCoherentAtomSize = 64;

        VkPhysicalDeviceFeatures& f = g_physical.features;
        std::memset(&f, 0, sizeof f);
        // Descriptor arrays are indexed dynamically in the shader; the
        // descriptor-indexing extension adds the non-uniform/partial/variable
        // binding flags below.
        f.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
        // G5.4: image arrays support dynamically uniform sampled indexing and
        // per-lane storage-image indexing; null/out-of-range buffer accesses
        // return zero / discard stores when robustBufferAccess is enabled.
        f.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
        f.shaderStorageImageArrayDynamicIndexing = VK_TRUE;
        f.robustBufferAccess = VK_TRUE;
        // User-defined clip/cull distances are executed by the vertex stage,
        // host rasterizer and RTL PrimitiveAssembler (pipeline-gated on the
        // enabled feature bits).
        f.shaderClipDistance = VK_TRUE;
        f.shaderCullDistance = VK_TRUE;
        // G6.9b: the occlusion counter is exact (64-bit accumulation), so the
        // precise occlusion-query control flag is supported and advertised.
        f.occlusionQueryPrecise = VK_TRUE;
        // Core pipeline-statistics queries are implemented with bounded
        // per-stage counters on both RefBackend and the RTL execution path.
        f.pipelineStatisticsQuery = VK_TRUE;
        // Core inherited queries: secondary command buffers may execute while
        // the primary has an active occlusion/pipeline-statistics query and
        // may record query commands; see VkCommandBufferInheritanceInfo and
        // vkCmdExecuteCommands validation below.
        f.inheritedQueries = VK_TRUE;
        // Multi-format compressed texture decode is bounded to the ASTC LDR
        // 4x4..12x12 UNORM/sRGB family (all 14 standard 2D footprints; the
        // BC subset is not a complete textureCompressionBC format set).
        // Every ASTC LDR * UNORM/SRGB format is sampled and transferred on
        // both RefBackend and the RTL TMU, so the core ASTC LDR feature is
        // advertised honestly while textureCompressionBC/ETC2 stay false.
        f.textureCompressionASTC_LDR = VK_TRUE;
        // G6.5: sample-rate shading is supported for 4x/8x MSAA with
        // minSampleShading in (0, 1] (lowest N covered samples, replicated).
        f.sampleRateShading = VK_TRUE;
        // G6.5h: alpha-to-one is supported on the bounded 4x/8x MSAA path.
        f.alphaToOne = VK_TRUE;
        // G6.11: wide lines 1..8 in 1/16-pixel steps are implemented on the
        // 1x line path; advertise the core feature required by Vulkan apps
        // and CTS line-width coverage.
        f.wideLines = VK_TRUE;
        // G5.x: scalar 64-bit integer shaders (arithmetic, bit operations,
        // conversions, 64-bit push constants and storage/shared memory) are
        // lowered and execute on both backends; 64-bit graphics stage I/O
        // and Float64 conversions are rejected loudly.
        f.shaderInt64 = VK_TRUE;
        // Batch-14 shader breadth: 16-bit integer arithmetic/conversions are
        // lowered as 32-bit ALU operations with explicit per-op truncation and
        // sign/zero extension, matching the storage path on both backends.
        f.shaderInt16 = VK_TRUE;
        // G5.xa: R32_UINT storage-image load/store/atomics are implemented on
        // both backends, so the extended storage-image format feature is
        // honest for this bounded integer slice (RGBA8_UNORM remains the
        // default float storage format).
        f.shaderStorageImageExtendedFormats = VK_TRUE;
        // Bounded OpImageGather/OpImageDrefGather: 2D/2D-array sampled gather
        // with ConstOffset/Offset/ConstOffsets lowers to four TLD fetches on
        // both RefBackend and RTL; DrefGather uses the bounded raw-depth D32
        // TLD path and the descriptor compare op.  min/maxTexelGatherOffset
        // are -8/7 as required by the extended gather feature.
        f.shaderImageGatherExtended = VK_TRUE;
        // Bounded MinLod image operand (textureOffsetClamp / textureClamp /
        // textureGradClamp): the compiler evaluates the selected mip level(s)
        // in shader arithmetic and reuses the existing TEX/TXL/TEX.GRAD/TEX.CUBE
        // instructions, so no new ABI/RTL contract is required.
        f.shaderResourceMinLod = VK_TRUE;
        // Bounded cube-array image views/sampling: samplerCubeArray and
        // imageCubeArray views are implemented on RefBackend and the RTL TMU
        // (cube/cube-array face layers 6..60 with full mip ladders).
        f.imageCubeArray = VK_TRUE;
        // Graphics-stage storage writes/atomics execute through the same AISA
        // global STG/ATOM path as compute on RefBackend and the RTL SIMT
        // core, with descriptors populated for both vertex and fragment
        // launches.  The two core bits are honest for the supported
        // vertex/fragment stage subset (geometry/tessellation stages are not
        // implemented).
        f.fragmentStoresAndAtomics = VK_TRUE;
        f.vertexPipelineStoresAndAtomics = VK_TRUE;
        // Core rasterization/ROP features implemented by the bounded
        // pipeline (host reference and RTL rasterizer/ROP; unsupported RTL
        // combinations reject loudly at pipeline creation/draw).
        f.depthClamp = VK_TRUE;
        f.depthBiasClamp = VK_TRUE;
        f.fillModeNonSolid = VK_TRUE;
        f.largePoints = VK_TRUE;
        f.independentBlend = VK_TRUE;
        f.dualSrcBlend = VK_TRUE;
        f.logicOp = VK_TRUE;
        f.multiViewport = VK_TRUE;
        // Indirect draw multi-draw and non-zero firstInstance are implemented
        // by the shared direct/indirect expansion path on host and RTL.
        f.multiDrawIndirect = VK_TRUE;
        f.drawIndirectFirstInstance = VK_TRUE;

        VkPhysicalDeviceMemoryProperties& mp = g_physical.memory;
        std::memset(&mp, 0, sizeof mp);
        mp.memoryTypeCount = 2;
        mp.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        mp.memoryTypes[0].heapIndex = 0;
        // Vulkan 1.1 protected memory type: device-local only; the spec
        // forbids HOST_VISIBLE/HOST_COHERENT/HOST_CACHED on protected types.
        mp.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                          VK_MEMORY_PROPERTY_PROTECTED_BIT;
        mp.memoryTypes[1].heapIndex = 0;
        mp.memoryHeapCount = 1;
        mp.memoryHeaps[0].size = kHeapSize;
        mp.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;

        VkQueueFamilyProperties& q = g_physical.queue_family;
        std::memset(&q, 0, sizeof q);
        q.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                       VK_QUEUE_TRANSFER_BIT | VK_QUEUE_PROTECTED_BIT;
        // One protected-capable and one unprotected queue list can be created
        // from this family (2 total).
        q.queueCount = 2;
        // 64-bit CP TIMESTAMP results / host steady-clock nanoseconds.
        q.timestampValidBits = 64;
        q.minImageTransferGranularity = {1, 1, 1};
        g_physical_initialized = true;
    }
    return &g_physical;
}

bool valid_instance(VkInstance instance) {
    return is_obj(reinterpret_cast<ObjHeader*>(instance), ObjType::Instance);
}

bool valid_device(VkDevice device) {
    return is_obj(reinterpret_cast<ObjHeader*>(device), ObjType::Device);
}

// Single-device group helpers: only device index 0 and device mask bit 0 are
// valid.  Anything else is rejected loudly by the callers instead of being
// silently mapped onto device 0.
bool valid_device_mask(uint32_t mask) { return mask == 1u; }
bool valid_device_index(uint32_t index) { return index == 0u; }

bool device_has_device_group(const VkDevice_T* d) {
    return d && d->device_group_available;
}

bool device_has_maintenance1(const VkDevice_T* d) {
    return d && d->maintenance1_available;
}

bool device_has_promoted_1_1(const VkDevice_T* d, const char* ext_name) {
    return d && (d->instance_api_version >= VK_API_VERSION_1_1 ||
                 d->enabled_extensions.count(ext_name) != 0);
}

bool device_has_maintenance2(const VkDevice_T* d) {
    return device_has_promoted_1_1(d, "VK_KHR_maintenance2");
}

bool device_has_maintenance3(const VkDevice_T* d) {
    return device_has_promoted_1_1(d, "VK_KHR_maintenance3");
}

bool device_has_bind_memory2(const VkDevice_T* d) {
    return device_has_promoted_1_1(d, "VK_KHR_bind_memory2");
}

bool device_has_get_memory_requirements2(const VkDevice_T* d) {
    return device_has_promoted_1_1(d, "VK_KHR_get_memory_requirements2");
}

bool device_has_dedicated_allocation(const VkDevice_T* d) {
    return device_has_promoted_1_1(d, "VK_KHR_dedicated_allocation");
}

// Validate a viewport extent/depth range.  Negative viewport height is a core
// Vulkan 1.1 / VK_KHR_maintenance1 feature; zero height is legal and produces
// no fragments.  Pre-1.1 devices without the extension still require a
// positive height.
bool validate_viewport_values(const VkDevice_T* dev, const VkViewport& vp,
                              const char* what, uint32_t index) {
    if (!std::isfinite(vp.width) || !(vp.width > 0.0f) ||
        !std::isfinite(vp.height) || !std::isfinite(vp.x) ||
        !std::isfinite(vp.y) || !std::isfinite(vp.minDepth) ||
        !std::isfinite(vp.maxDepth)) {
        ICD_ERROR("%s: viewport %u must have a positive finite width, finite "
                  "height/offset/depth range", what, index);
        return false;
    }
    if (!device_has_maintenance1(dev) && !(vp.height > 0.0f)) {
        ICD_ERROR("%s: viewport %u negative/zero height requires Vulkan 1.1 "
                  "or VK_KHR_maintenance1", what, index);
        return false;
    }
    if (vp.width > 4096.0f || std::fabs(vp.height) > 4096.0f) {
        ICD_ERROR("%s: viewport %u extent exceeds maxViewportDimensions 4096",
                  what, index);
        return false;
    }
    const double x1 = static_cast<double>(vp.x) + vp.width;
    const double y0 = std::min<double>(vp.y, vp.y + vp.height);
    const double y1 = std::max<double>(vp.y, vp.y + vp.height);
    if (vp.x < -8192.0f || x1 > 8191.0 || y0 < -8192.0 ||
        y1 > 8191.0 || vp.y < -8192.0f || vp.y > 8191.0f) {
        ICD_ERROR("%s: viewport %u is outside viewportBoundsRange "
                  "[-8192, 8191]", what, index);
        return false;
    }
    // VUID-VkViewport-minDepth-01234 / VUID-VkViewport-maxDepth-01235: when
    // VK_EXT_depth_range_unrestricted is not enabled, both endpoints must be
    // in [0,1].  The extension removes the range restriction; VkViewport
    // permits minDepth to be less than, equal to, or greater than maxDepth
    // (there is no ordering VUID), and the transform supports inverted ranges.
    if (!depth_range_unrestricted_enabled(dev) &&
        (vp.minDepth < 0.0f || vp.minDepth > 1.0f || vp.maxDepth < 0.0f ||
         vp.maxDepth > 1.0f)) {
        ICD_ERROR("%s: viewport %u depth range [%g, %g] is outside 0..1 and "
                  "VK_EXT_depth_range_unrestricted is not enabled",
                  what, index, vp.minDepth, vp.maxDepth);
        return false;
    }
    return true;
}

bool validate_clear_depth_value(const VkDevice_T* dev, VkFormat format,
                                float depth, const char* what) {
    if (!format_has_depth_aspect(format)) return true;
    if (!std::isfinite(depth)) {
        ICD_ERROR("%s: clear depth value must be finite", what);
        return false;
    }
    if (!depth_range_unrestricted_enabled(dev)) {
        if (depth < 0.0f || depth > 1.0f) {
            ICD_ERROR("%s: clear depth value %g is outside 0..1 "
                      "(VUID-VkClearDepthStencilValue-depth-00022; enable "
                      "VK_EXT_depth_range_unrestricted to use out-of-range "
                      "values)", what, static_cast<double>(depth));
            return false;
        }
        return true;
    }
    if (depth < 0.0f || depth > 1.0f) {
        const aurora::depthfmt::DepthFormatInfo* di =
            aurora::depthfmt::info(format);
        if (di && di->has_depth && di->depth_is_float) {
            ICD_ERROR("%s: out-of-[0,1] clear depth %g on floating-point "
                      "depth format %d is unsupported by the bounded 24-bit "
                      "depth path", what, static_cast<double>(depth),
                      static_cast<int>(format));
            return false;
        }
    }
    return true;
}

bool viewports_need_depth_range_unrestricted(
    const std::vector<VkViewport>& viewports) {
    for (const VkViewport& vp : viewports)
        if (vp.minDepth < 0.0f || vp.minDepth > 1.0f ||
            vp.maxDepth < 0.0f || vp.maxDepth > 1.0f)
            return true;
    return false;
}

bool viewport_depth_format_supported(const VkDevice_T* dev,
                                     const std::vector<VkViewport>& viewports,
                                     VkFormat depth_format, bool has_depth,
                                     const char* what) {
    if (!depth_range_unrestricted_enabled(dev)) return true;
    if (!has_depth || !format_has_depth_aspect(depth_format)) return true;
    if (!viewports_need_depth_range_unrestricted(viewports)) return true;
    const aurora::depthfmt::DepthFormatInfo* di =
        aurora::depthfmt::info(depth_format);
    if (di && di->has_depth && di->depth_is_float) {
        ICD_ERROR("%s: out-of-[0,1] viewport depth range on floating-point "
                  "depth format %d is unsupported by the bounded 24-bit "
                  "depth path (fixed-point D16/D24/X8_D24 depth attachments "
                  "are supported)", what, static_cast<int>(depth_format));
        return false;
    }
    return true;
}

VkResult unsupported(const char* what) {
    ICD_ERROR("%s is not supported by the Aurora Vulkan ICD", what);
    return VK_ERROR_FEATURE_NOT_PRESENT;
}


}  // namespace aurora_icd
