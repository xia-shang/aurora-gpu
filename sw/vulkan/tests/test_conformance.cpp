// Batch 14 X5: format/limit feature-query conformance matrix for the Aurora
// bounded Vulkan ICD.  Queries every documented format class, image query
// category, physical limits/features/extensions, sampler limits and the loud
// negative create-image matrix.  No RTL execution is claimed by this host/ICD
// query row; the RTL feature paths are covered by the texture/volume/state rows.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;
#define EXPECT(cond, msg)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,         \
                         __LINE__);                                          \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)
#define VK_CHECK(expr)                                                       \
    do {                                                                     \
        VkResult _r = (expr);                                                \
        if (_r != VK_SUCCESS) {                                              \
            std::fprintf(stderr, "FAIL: %s -> %d (%s:%d)\n", #expr,          \
                         static_cast<int>(_r), __FILE__, __LINE__);          \
            ++g_failures;                                                    \
            return false;                                                    \
        }                                                                    \
    } while (0)

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    bool init() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        EXPECT(count == 1, "one physical device");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        return true;
    }
    void destroy() {
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

const VkFormatFeatureFlags kTransfer =
    VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
const VkFormatFeatureFlags kSampled = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
const VkFormatFeatureFlags kLinear =
    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
const VkFormatFeatureFlags kColorAttach = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
const VkFormatFeatureFlags kDepthAttach =
    VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
const VkFormatFeatureFlags kStorage = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;

const VkFormat kAstcLdr[] = {
    VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
    VK_FORMAT_ASTC_5x4_UNORM_BLOCK, VK_FORMAT_ASTC_5x4_SRGB_BLOCK,
    VK_FORMAT_ASTC_5x5_UNORM_BLOCK, VK_FORMAT_ASTC_5x5_SRGB_BLOCK,
    VK_FORMAT_ASTC_6x5_UNORM_BLOCK, VK_FORMAT_ASTC_6x5_SRGB_BLOCK,
    VK_FORMAT_ASTC_6x6_UNORM_BLOCK, VK_FORMAT_ASTC_6x6_SRGB_BLOCK,
    VK_FORMAT_ASTC_8x5_UNORM_BLOCK, VK_FORMAT_ASTC_8x5_SRGB_BLOCK,
    VK_FORMAT_ASTC_8x6_UNORM_BLOCK, VK_FORMAT_ASTC_8x6_SRGB_BLOCK,
    VK_FORMAT_ASTC_8x8_UNORM_BLOCK, VK_FORMAT_ASTC_8x8_SRGB_BLOCK,
    VK_FORMAT_ASTC_10x5_UNORM_BLOCK, VK_FORMAT_ASTC_10x5_SRGB_BLOCK,
    VK_FORMAT_ASTC_10x6_UNORM_BLOCK, VK_FORMAT_ASTC_10x6_SRGB_BLOCK,
    VK_FORMAT_ASTC_10x8_UNORM_BLOCK, VK_FORMAT_ASTC_10x8_SRGB_BLOCK,
    VK_FORMAT_ASTC_10x10_UNORM_BLOCK, VK_FORMAT_ASTC_10x10_SRGB_BLOCK,
    VK_FORMAT_ASTC_12x10_UNORM_BLOCK, VK_FORMAT_ASTC_12x10_SRGB_BLOCK,
    VK_FORMAT_ASTC_12x12_UNORM_BLOCK, VK_FORMAT_ASTC_12x12_SRGB_BLOCK,
};
const VkFormat kAstcHdr[] = {
    VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, VK_FORMAT_ASTC_5x4_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_5x5_SFLOAT_BLOCK, VK_FORMAT_ASTC_6x5_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_6x6_SFLOAT_BLOCK, VK_FORMAT_ASTC_8x5_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_8x6_SFLOAT_BLOCK, VK_FORMAT_ASTC_8x8_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_10x5_SFLOAT_BLOCK, VK_FORMAT_ASTC_10x6_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_10x8_SFLOAT_BLOCK, VK_FORMAT_ASTC_10x10_SFLOAT_BLOCK,
    VK_FORMAT_ASTC_12x10_SFLOAT_BLOCK, VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK,
};
const VkFormat kCompressed[] = {
    VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
    VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC2_SRGB_BLOCK,
    VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC3_SRGB_BLOCK,
    VK_FORMAT_BC4_UNORM_BLOCK, VK_FORMAT_BC5_UNORM_BLOCK,
};
const VkFormat kUnsupported[] = {
    VK_FORMAT_BC6H_UFLOAT_BLOCK, VK_FORMAT_BC6H_SFLOAT_BLOCK,
    VK_FORMAT_BC7_UNORM_BLOCK, VK_FORMAT_BC7_SRGB_BLOCK,
    VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
    VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
    VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R8_UINT, VK_FORMAT_R8G8_UINT,
    VK_FORMAT_R8_SINT, VK_FORMAT_R16_UINT, VK_FORMAT_R32G32_SINT,
};

bool test_limits_and_features(Ctx& ctx) {
    VkPhysicalDeviceProperties p{};
    vkGetPhysicalDeviceProperties(ctx.phys, &p);
    EXPECT(p.apiVersion >= VK_API_VERSION_1_3, "API 1.3 reported");
    EXPECT(p.limits.maxImageDimension2D == 4096 &&
               p.limits.maxImageDimensionCube == 4096 &&
               p.limits.maxImageDimension3D == 256 &&
               p.limits.maxImageArrayLayers == 64 &&
               p.limits.maxSamplerAnisotropy == 8.0f &&
               p.limits.maxSamplerLodBias == 8.0f &&
               p.limits.maxVertexInputAttributes == 16 &&
               p.limits.maxVertexInputBindings == 4 &&
               p.limits.maxVertexInputBindingStride == 2048 &&
               p.limits.maxColorAttachments == 4 &&
               p.limits.maxDrawIndirectCount == 64 &&
               p.limits.maxComputeWorkGroupInvocations == 128 &&
               p.limits.lineWidthRange[0] == 1.0f &&
               p.limits.lineWidthRange[1] == 8.0f &&
               p.limits.lineWidthGranularity == 1.0f / 16.0f &&
               p.limits.pointSizeRange[0] == 1.0f &&
               p.limits.pointSizeRange[1] == 1.0f &&
               p.limits.maxPushConstantsSize == 256,
           "documented physical device limits exact");
    EXPECT(p.limits.framebufferColorSampleCounts ==
                   (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
                    VK_SAMPLE_COUNT_8_BIT) &&
               p.limits.framebufferDepthSampleCounts ==
                   (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
                    VK_SAMPLE_COUNT_8_BIT) &&
               p.limits.framebufferStencilSampleCounts == 0 &&
               p.limits.sampledImageColorSampleCounts ==
                   VK_SAMPLE_COUNT_1_BIT,
           "sample-count limit matrix exact");
    VkPhysicalDeviceFeatures f{};
    vkGetPhysicalDeviceFeatures(ctx.phys, &f);
    EXPECT(f.geometryShader == VK_FALSE && f.tessellationShader == VK_FALSE,
           "geometry/tessellation features remain false");
    EXPECT(f.robustBufferAccess == VK_TRUE && f.shaderInt64 == VK_TRUE &&
               f.shaderStorageImageExtendedFormats == VK_TRUE &&
               f.occlusionQueryPrecise == VK_TRUE &&
               f.sampleRateShading == VK_TRUE && f.alphaToOne == VK_TRUE &&
               f.shaderSampledImageArrayDynamicIndexing == VK_TRUE &&
               f.shaderStorageImageArrayDynamicIndexing == VK_TRUE,
           "implemented core features advertised");
    VkPhysicalDeviceTextureCompressionASTCHDRFeatures hf{};
    hf.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &hf;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(hf.textureCompressionASTC_HDR == VK_TRUE,
           "ASTC HDR extension feature advertised");
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, exts.data());
    const char* must_have[] = {
        "VK_KHR_shader_float16_int8", "VK_KHR_16bit_storage",
        "VK_KHR_8bit_storage", "VK_KHR_shader_integer_dot_product",
        "VK_KHR_timeline_semaphore", "VK_KHR_synchronization2",
        "VK_KHR_copy_commands2", "VK_KHR_draw_indirect_count",
        "VK_EXT_vertex_attribute_divisor", "VK_EXT_descriptor_indexing",
        "VK_EXT_conditional_rendering", "VK_EXT_robustness2",
        "VK_KHR_buffer_device_address", "VK_KHR_cooperative_matrix",
        "VK_EXT_texture_compression_astc_hdr",
    };
    for (const char* want : must_have) {
        bool found = false;
        for (const VkExtensionProperties& e : exts)
            if (std::strcmp(e.extensionName, want) == 0) found = true;
        EXPECT(found, (std::string("extension advertised: ") + want).c_str());
    }
    {
        // Vulkan 1.1/1.2 query entry points must mirror the core queries.
        VkFormatProperties p1{};
        VkFormatProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
        vkGetPhysicalDeviceFormatProperties(ctx.phys,
                                            VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,
                                            &p1);
        vkGetPhysicalDeviceFormatProperties2(ctx.phys,
                                             VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,
                                             &p2);
        EXPECT(p1.linearTilingFeatures == p2.formatProperties.linearTilingFeatures &&
                   p1.optimalTilingFeatures ==
                       p2.formatProperties.optimalTilingFeatures,
               "FormatProperties2 mirrors FormatProperties");
        VkImageFormatProperties i1{};
        VkImageFormatProperties2 i2{};
        i2.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        VkPhysicalDeviceImageFormatInfo2 info{};
        info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        info.format = VK_FORMAT_R8G8B8A8_UNORM;
        info.type = VK_IMAGE_TYPE_2D;
        info.tiling = VK_IMAGE_TILING_LINEAR;
        info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, info.format, info.type, info.tiling, info.usage,
                   0, &i1) == VK_SUCCESS &&
                   vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &info,
                                                             &i2) ==
                       VK_SUCCESS &&
                   i1.maxExtent.width == i2.imageFormatProperties.maxExtent.width &&
                   i1.maxMipLevels == i2.imageFormatProperties.maxMipLevels &&
                   i1.maxArrayLayers ==
                       i2.imageFormatProperties.maxArrayLayers &&
                   i1.sampleCounts ==
                       i2.imageFormatProperties.sampleCounts,
               "ImageFormatProperties2 mirrors ImageFormatProperties");
        VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT div{};
        div.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &div;
        vkGetPhysicalDeviceProperties2(ctx.phys, &props2);
        EXPECT(div.maxVertexAttribDivisor == 32,
               "divisor properties2 reports maxVertexAttribDivisor=32");
    }
    return true;
}

bool test_format_matrix(Ctx& ctx) {
    auto expect = [&](VkFormat fmt, VkFormatFeatureFlags want,
                      const char* label) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, fmt, &fp);
        EXPECT(fp.linearTilingFeatures == want, label);
        if (fp.linearTilingFeatures != want)
            std::fprintf(stderr, "  %s: fmt=%d got=0x%x want=0x%x\n", label,
                         static_cast<int>(fmt),
                         static_cast<unsigned>(fp.linearTilingFeatures),
                         static_cast<unsigned>(want));
        EXPECT(fp.optimalTilingFeatures == 0 && fp.bufferFeatures == 0,
               (std::string(label) + " no optimal/buffer features").c_str());
    };
    expect(VK_FORMAT_R8G8B8A8_UNORM,
           kColorAttach | kTransfer | kSampled | kStorage | kLinear,
           "RGBA8_UNORM feature matrix");
    expect(VK_FORMAT_R8G8B8A8_SRGB,
           kColorAttach | kTransfer | kSampled | kLinear,
           "RGBA8_SRGB feature matrix");
    expect(VK_FORMAT_A2B10G10R10_UNORM_PACK32, kColorAttach,
           "RGB10A2 feature matrix");
    expect(VK_FORMAT_R16G16B16A16_UNORM, kColorAttach,
           "RGBA16_UNORM feature matrix");
    expect(VK_FORMAT_R8G8B8A8_UINT, kStorage | kTransfer | kSampled,
           "RGBA8_UINT feature matrix");
    expect(VK_FORMAT_R8G8B8A8_SINT, kStorage | kTransfer | kSampled,
           "RGBA8_SINT feature matrix");
    expect(VK_FORMAT_R32_UINT,
           kStorage | kTransfer | VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT,
           "R32_UINT feature matrix");
    expect(VK_FORMAT_R32_SINT,
           kStorage | kTransfer | VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT,
           "R32_SINT feature matrix");
    expect(VK_FORMAT_R16G16B16A16_SFLOAT, kStorage | kTransfer,
           "RGBA16F storage feature matrix");
    for (VkFormat f : kCompressed)
        expect(f, kTransfer | kSampled | kLinear,
               "BC compressed feature matrix");
    for (VkFormat f : kAstcLdr)
        expect(f, kTransfer | kSampled | kLinear,
               "ASTC LDR feature matrix");
    for (VkFormat f : kAstcHdr)
        expect(f, kTransfer | kSampled, "ASTC HDR feature matrix");
    for (VkFormat f : {VK_FORMAT_R8_UNORM, VK_FORMAT_R16_UNORM,
                       VK_FORMAT_D16_UNORM})
        expect(f, kTransfer | kSampled | kLinear,
               "R8/R16/D16 shadow feature matrix");
    expect(VK_FORMAT_D32_SFLOAT, kTransfer | kSampled | kLinear | kDepthAttach,
           "D32_SFLOAT shadow+depth feature matrix");
    for (VkFormat f : {VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_FORMAT_D32_SFLOAT_S8_UINT})
        expect(f, kDepthAttach, "D24S8/D32S8 depth-only feature matrix");
    for (VkFormat f : kUnsupported)
        expect(f, 0, "unsupported format has zero features");
    return true;
}

bool test_image_query_matrix(Ctx& ctx) {
    const VkImageUsageFlags sampled = VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    auto query = [&](VkFormat fmt, VkImageType type, VkImageTiling tiling,
                     VkImageUsageFlags usage, VkImageCreateFlags flags,
                     VkImageFormatProperties* out) {
        return vkGetPhysicalDeviceImageFormatProperties(
            ctx.phys, fmt, type, tiling, usage, flags, out);
    };
    VkImageFormatProperties ifp{};
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) == VK_SUCCESS &&
               ifp.maxExtent.width == 4096 && ifp.maxExtent.height == 4096 &&
               ifp.maxMipLevels == 13 && ifp.maxArrayLayers == 64 &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
           "2D sampled RGBA8 query limits");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                 0, &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 1 && ifp.maxMipLevels == 13 &&
               ifp.sampleCounts == (VK_SAMPLE_COUNT_1_BIT |
                                    VK_SAMPLE_COUNT_4_BIT |
                                    VK_SAMPLE_COUNT_8_BIT),
           "2D colour attachment query limits");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, 0,
                 &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 1 && ifp.maxMipLevels == 1 &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
           "2D storage+sampled RGBA8 query limits");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled,
                 VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 60,
           "cube query maxArrayLayers=60");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                 VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp) != VK_SUCCESS,
           "cube colour-attachment query rejected");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UINT, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 1,
           "integer sampled query maxMipLevels=1");
    EXPECT(query(VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 1,
           "ASTC HDR query one mip/layer");
    EXPECT(query(VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled,
                 VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp) != VK_SUCCESS,
           "ASTC HDR cube query rejected");
    for (VkFormat f : {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                       VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
                       VK_FORMAT_R8_UNORM}) {
        EXPECT(query(f, VK_IMAGE_TYPE_3D, VK_IMAGE_TILING_LINEAR, sampled, 0,
                     &ifp) == VK_SUCCESS &&
                   ifp.maxExtent.depth == 256 && ifp.maxArrayLayers == 1,
               "3D volume query limits");
        EXPECT(query(f, VK_IMAGE_TYPE_3D, VK_IMAGE_TILING_LINEAR, sampled,
                     VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp) != VK_SUCCESS,
               "3D cube-flag query rejected");
    }
    EXPECT(query(VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, VK_IMAGE_TYPE_3D,
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) != VK_SUCCESS,
           "3D ASTC HDR query rejected");
    EXPECT(query(VK_FORMAT_BC6H_UFLOAT_BLOCK, VK_IMAGE_TYPE_3D,
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) != VK_SUCCESS,
           "3D unsupported BC6H query rejected");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) != VK_SUCCESS,
           "1D query rejected");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_OPTIMAL, sampled, 0, &ifp) != VK_SUCCESS,
           "optimal tiling query rejected");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, 0, 0, &ifp) != VK_SUCCESS,
           "zero usage query rejected");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled,
                 VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, &ifp) != VK_SUCCESS,
           "2D_ARRAY_COMPATIBLE query rejected");
    return true;
}

bool test_create_negative_matrix(Ctx& ctx) {
    auto fail = [&](const char* what, VkImageType type, VkFormat fmt,
                    uint32_t w, uint32_t h, uint32_t d, uint32_t mips,
                    uint32_t layers, VkSampleCountFlagBits samples,
                    VkImageCreateFlags flags, VkImageUsageFlags usage,
                    VkImageTiling tiling = VK_IMAGE_TILING_LINEAR) {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = type;
        ii.format = fmt;
        ii.extent = {w, h, d};
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = samples;
        ii.tiling = tiling;
        ii.usage = usage;
        ii.flags = flags;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r != VK_SUCCESS, what);
        if (r == VK_SUCCESS) std::fprintf(stderr, "FAIL: %s\n", what);
    };
    const VkSampleCountFlagBits one = VK_SAMPLE_COUNT_1_BIT;
    const VkImageUsageFlags sampled =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    fail("1D image rejected", VK_IMAGE_TYPE_1D, VK_FORMAT_R8G8B8A8_UNORM,
         8, 8, 1, 1, 1, one, 0, sampled);
    fail("optimal tiling rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, 1, one, 0, sampled,
         VK_IMAGE_TILING_OPTIMAL);
    fail("arrayLayers 0 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, 0, one, 0, sampled);
    fail("arrayLayers 65 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, 65, one, 0, sampled);
    fail("cube layer count 8 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, 8, one,
         VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, sampled);
    fail("non-square cube rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 4, 1, 1, 6, one,
         VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, sampled);
    fail("mipLevels 0 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 0, 1, one, 0, sampled);
    fail("mipLevels over max rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 5, 1, one, 0, sampled);
    fail("2x MSAA rejected", VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
         8, 8, 1, 1, 1, static_cast<VkSampleCountFlagBits>(2), 0,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    fail("4x sampled usage rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, 1, VK_SAMPLE_COUNT_4_BIT, 0,
         sampled);
    fail("depth with sampled usage rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_D24_UNORM_S8_UINT, 8, 8, 1, 1, 1, one, 0, sampled);
    fail("BC6H create rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_BC6H_UFLOAT_BLOCK, 8, 8, 1, 1, 1, one, 0, sampled);
    fail("BC7 create rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_BC7_UNORM_BLOCK, 8, 8, 1, 1, 1, one, 0, sampled);
    fail("BC colour attachment rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, 8, 1, 1, 1, one, 0,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    fail("BC storage rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, 8, 1, 1, 1, one, 0,
         VK_IMAGE_USAGE_STORAGE_BIT);
    fail("ASTC LDR attachment rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_ASTC_4x4_UNORM_BLOCK, 8, 8, 1, 1, 1, one, 0,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    fail("ASTC HDR mip2 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, 8, 8, 1, 2, 1, one, 0, sampled);
    fail("ASTC HDR array2 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, 8, 8, 1, 1, 2, one, 0, sampled);
    fail("ASTC HDR cube rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, 8, 8, 1, 1, 6, one,
         VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, sampled);
    fail("ASTC HDR 3D rejected", VK_IMAGE_TYPE_3D,
         VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, 8, 8, 2, 1, 1, one, 0, sampled);
    fail("ASTC HDR attachment rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, 8, 8, 1, 1, 1, one, 0,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    fail("ASTC HDR storage rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, 8, 8, 1, 1, 1, one, 0,
         VK_IMAGE_USAGE_STORAGE_BIT);
    fail("3D arrayLayers 2 rejected", VK_IMAGE_TYPE_3D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 2, 1, 2, one, 0, sampled);
    fail("3D MSAA rejected", VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM,
         8, 8, 2, 1, 1, VK_SAMPLE_COUNT_4_BIT, 0, sampled);
    fail("3D depth 257 rejected", VK_IMAGE_TYPE_3D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 257, 1, 1, one, 0, sampled);
    fail("3D BC6H rejected", VK_IMAGE_TYPE_3D, VK_FORMAT_BC6H_UFLOAT_BLOCK,
         8, 8, 2, 1, 1, one, 0, sampled);
    fail("3D numeric colour rejected", VK_IMAGE_TYPE_3D,
         VK_FORMAT_A2B10G10R10_UNORM_PACK32, 8, 8, 2, 1, 1, one, 0, sampled);
    fail("storage R32F rejected", VK_IMAGE_TYPE_2D, VK_FORMAT_R32_SFLOAT,
         8, 8, 1, 1, 1, one, 0, VK_IMAGE_USAGE_STORAGE_BIT);
    fail("storage RGBA8 mip2 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 2, 1, one, 0,
         VK_IMAGE_USAGE_STORAGE_BIT);
    fail("storage-only format sampled rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R32_UINT, 8, 8, 1, 1, 1, one, 0, sampled);
    fail("R8G8_UINT create rejected", VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8_UINT,
         8, 8, 1, 1, 1, one, 0, sampled);
    return true;
}

bool test_sampler_limits(Ctx& ctx) {
    auto create = [&](const char* what, VkFilter min, VkFilter mag,
                      VkSamplerMipmapMode mm, VkSamplerAddressMode am,
                      VkBorderColor bc, float minLod, float maxLod,
                      float bias, bool aniso, float maxA,
                      bool expect_ok) {
        VkSamplerCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = mag;
        si.minFilter = min;
        si.mipmapMode = mm;
        si.addressModeU = si.addressModeV = si.addressModeW = am;
        si.borderColor = bc;
        si.minLod = minLod;
        si.maxLod = maxLod;
        si.mipLodBias = bias;
        si.anisotropyEnable = aniso ? VK_TRUE : VK_FALSE;
        si.maxAnisotropy = maxA;
        VkSampler s = VK_NULL_HANDLE;
        const VkResult r = vkCreateSampler(ctx.device, &si, nullptr, &s);
        if (s) vkDestroySampler(ctx.device, s, nullptr);
        EXPECT((r == VK_SUCCESS) == expect_ok, what);
        if ((r == VK_SUCCESS) != expect_ok)
            std::fprintf(stderr, "  %s: result=%d\n", what,
                         static_cast<int>(r));
    };
    create("valid sampler limits edges", VK_FILTER_LINEAR, VK_FILTER_LINEAR,
           VK_SAMPLER_MIPMAP_MODE_LINEAR,
           VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
           VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE, 0.0f, 15.0f, 8.0f, true, 8.0f,
           true);
    create("anisotropy 9 rejected", VK_FILTER_LINEAR, VK_FILTER_LINEAR,
           VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, 0.0f, 15.0f, 0.0f, true, 9.0f,
           false);
    create("anisotropy NaN rejected", VK_FILTER_LINEAR, VK_FILTER_LINEAR,
           VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, 0.0f, 15.0f, 0.0f, true,
           std::numeric_limits<float>::quiet_NaN(), false);
    create("anisotropy 0.5 rejected", VK_FILTER_LINEAR, VK_FILTER_LINEAR,
           VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, 0.0f, 15.0f, 0.0f, true, 0.5f,
           false);
    create("mag/min mismatch rejected", VK_FILTER_LINEAR, VK_FILTER_NEAREST,
           VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, 0.0f, 15.0f, 0.0f, false, 1.0f,
           false);
    create("mip bias 9 rejected", VK_FILTER_LINEAR, VK_FILTER_LINEAR,
           VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, 0.0f, 15.0f, 9.0f, false, 1.0f,
           false);
    create("mip bias -9 rejected", VK_FILTER_LINEAR, VK_FILTER_LINEAR,
           VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, 0.0f, 15.0f, -9.0f, false,
           1.0f, false);
    create("maxLod < minLod rejected", VK_FILTER_LINEAR, VK_FILTER_LINEAR,
           VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, 3.0f, 2.0f, 0.0f, false, 1.0f,
           false);
    create("invalid address mode rejected", VK_FILTER_LINEAR,
           VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR,
           static_cast<VkSamplerAddressMode>(9),
           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, 0.0f, 15.0f, 0.0f, false, 1.0f,
           false);
    create("valid normalized clamp-to-edge sampler", VK_FILTER_LINEAR,
           VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR,
           VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, 0.0f, 15.0f, 0.0f, false, 1.0f,
           true);
    return true;
}

}  // namespace

int main() {
    Ctx ctx;
    bool ok = ctx.init();
    ok = ok && test_limits_and_features(ctx) && test_format_matrix(ctx) &&
         test_image_query_matrix(ctx) && test_create_negative_matrix(ctx) &&
         test_sampler_limits(ctx);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "conformance test leaves no live ICD objects");
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_conformance: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_conformance: PASS format/limit matrix\n");
    return 0;
}
