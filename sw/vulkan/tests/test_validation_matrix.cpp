// P4/P5 pipeline, layout, descriptor, format and feature-query negative
// validation matrix.  Every unsupported form must fail loudly with the
// expected VkResult and leave no newly created object behind.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

#include "spirv13_modules.hpp"

extern "C" int aurora_icd_live_objects(void);
extern "C" VkResult aurora_icd_test_get_memory_priority(
    VkDevice device, VkDeviceMemory memory, float* pPriority);

namespace {

int g_failures = 0;

#define EXPECT(cond, msg)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,       \
                         __LINE__);                                         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define EXPECT_RESULT(expr, want, msg)                                      \
    do {                                                                    \
        VkResult _r = (expr);                                               \
        if (_r != (want)) {                                                 \
            std::fprintf(stderr, "FAIL: %s: %s -> %d (expected %d) "         \
                                 "(%s:%d)\n", msg, #expr,                    \
                         static_cast<int>(_r), static_cast<int>(want),       \
                         __FILE__, __LINE__);                               \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define VK_CHECK(expr)                                                      \
    do {                                                                    \
        VkResult _r = (expr);                                               \
        if (_r != VK_SUCCESS) {                                             \
            std::fprintf(stderr, "VK_CHECK failed: %s -> %d (%s:%d)\n",     \
                         #expr, static_cast<int>(_r), __FILE__, __LINE__);  \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;

    bool init() {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        EXPECT_RESULT(vkCreateInstance(&ici, nullptr, &instance), VK_SUCCESS,
                      "vkCreateInstance");
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        EXPECT(count == 1, "exactly one physical device");
        vkEnumeratePhysicalDevices(instance, &count, &phys);
        VkPhysicalDeviceFeatures f{};
        f.occlusionQueryPrecise = VK_TRUE;
        f.wideLines = VK_TRUE;
        f.fragmentStoresAndAtomics = VK_TRUE;
        f.vertexPipelineStoresAndAtomics = VK_TRUE;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceSynchronization2Features sync2{};
        sync2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
        sync2.synchronization2 = VK_TRUE;
        VkPhysicalDeviceDescriptorIndexingFeatures di{};
        di.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
        di.descriptorBindingVariableDescriptorCount = VK_TRUE;
        VkPhysicalDevicePipelineCreationCacheControlFeatures pccc{};
        pccc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES;
        pccc.pipelineCreationCacheControl = VK_TRUE;
        VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT smi{};
        smi.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
        smi.shaderModuleIdentifier = VK_TRUE;
        VkPhysicalDevicePipelinePropertiesFeaturesEXT pp{};
        pp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
        pp.pipelinePropertiesIdentifier = VK_TRUE;
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pe{};
        pe.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        pe.pipelineExecutableInfo = VK_TRUE;
        VkPhysicalDeviceLineRasterizationFeaturesKHR line_feat{};
        line_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
        line_feat.rectangularLines = VK_TRUE;
        VkPhysicalDeviceImageCompressionControlFeaturesEXT icc_feat{};
        icc_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
        icc_feat.imageCompressionControl = VK_TRUE;
        VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT nonseamless{};
        nonseamless.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
        nonseamless.nonSeamlessCubeMap = VK_TRUE;
        VkPhysicalDeviceMaintenance5FeaturesKHR m5feat{};
        m5feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
        m5feat.maintenance5 = VK_TRUE;
        sync2.pNext = &di;
        di.pNext = &pccc;
        pccc.pNext = &smi;
        smi.pNext = &pp;
        pp.pNext = &pe;
        pe.pNext = &line_feat;
        line_feat.pNext = &icc_feat;
        icc_feat.pNext = &nonseamless;
        nonseamless.pNext = &m5feat;
        const char* exts[] = {"VK_EXT_descriptor_indexing",
                              "VK_EXT_shader_module_identifier",
                              "VK_EXT_pipeline_creation_cache_control",
                              "VK_KHR_line_rasterization",
                              "VK_EXT_pipeline_properties",
                              "VK_KHR_pipeline_executable_properties",
                              "VK_EXT_image_compression_control",
                              "VK_EXT_depth_range_unrestricted",
                              "VK_EXT_discard_rectangles",
                              "VK_EXT_non_seamless_cube_map",
                              "VK_KHR_maintenance5"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &f;
        dci.pNext = &sync2;
        dci.enabledExtensionCount = 11;
        dci.ppEnabledExtensionNames = exts;
        EXPECT_RESULT(vkCreateDevice(phys, &dci, nullptr, &device),
                      VK_SUCCESS, "vkCreateDevice");
        vkGetDeviceQueue(device, 0, 0, &queue);
        return device != VK_NULL_HANDLE;
    }
    void destroy() {
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

VkShaderModule load_shader(Ctx& ctx, const std::string& name) {
    auto blob = read_file(std::string(AURORA_SPV_DIR) + "/" + name);
    VkShaderModule m = VK_NULL_HANDLE;
    if (blob.empty()) {
        ++g_failures;
        return m;
    }
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    if (vkCreateShaderModule(ctx.device, &si, nullptr, &m) != VK_SUCCESS) {
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

std::vector<uint8_t> spec_local_size_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010300u, 0u, 9u, 0u};
    ins(17, {1});                        // OpCapability Shader
    ins(14, {0, 1});                     // OpMemoryModel Logical GLSL450
    ins(15, {5, 4, 0x6e69616du});         // OpEntryPoint GLCompute %main "main"
    ins(331, {4, 38, 5, 6, 7});          // OpExecutionModeId LocalSizeId
    ins(71, {5, 1, 0});                  // SpecId 0
    ins(71, {6, 1, 1});                  // SpecId 1
    ins(71, {7, 1, 2});                  // SpecId 2
    ins(19, {1});                        // OpTypeVoid
    ins(33, {2, 1});                     // OpTypeFunction
    ins(21, {3, 32, 0});                 // OpTypeInt %uint 32 0
    ins(50, {3, 5, 1});                  // OpSpecConstant %uint 1
    ins(50, {3, 6, 1});
    ins(50, {3, 7, 1});
    ins(54, {1, 4, 0, 2});               // OpFunction %void %main
    ins(248, {8});                       // OpLabel
    ins(253, {});                        // OpReturn
    ins(56, {});                         // OpFunctionEnd
    std::vector<uint8_t> bytes(w.size() * 4);
    std::memcpy(bytes.data(), w.data(), bytes.size());
    return bytes;
}

bool test_compute_specialization(Ctx& ctx) {
    std::vector<uint8_t> blob = spec_local_size_spirv();
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = blob.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule module = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateShaderModule(ctx.device, &smi, nullptr, &module),
                  VK_SUCCESS, "specialization shader module created");
    if (!module) return false;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout),
                  VK_SUCCESS, "specialization layout created");
    if (!layout) {
        vkDestroyShaderModule(ctx.device, module, nullptr);
        return false;
    }
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    int32_t data[3] = {4, 2, 1};
    VkSpecializationMapEntry entries[3] = {
        {0u, 0u, 4u}, {1u, 4u, 4u}, {2u, 8u, 4u}};
    VkSpecializationInfo si{3u, entries, sizeof data, data};
    cpi.stage.pSpecializationInfo = &si;
    VkPipeline pipe = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                           &cpi, nullptr, &pipe),
                  VK_SUCCESS,
                  "valid local-size specialization pipeline created");
    if (pipe) {
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        pipe = VK_NULL_HANDLE;
    }
    VkSpecializationInfo bad_null{1u, nullptr, 4u, data};
    cpi.stage.pSpecializationInfo = &bad_null;
    EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                           &cpi, nullptr, &pipe),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "null specialization map entries rejected");
    VkSpecializationMapEntry bad_size_entry{0u, 0u, 3u};
    VkSpecializationInfo bad_size{1u, &bad_size_entry, 4u, data};
    cpi.stage.pSpecializationInfo = &bad_size;
    EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                           &cpi, nullptr, &pipe),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "unsupported specialization entry size rejected");
    VkSpecializationMapEntry bad_id_entry{9u, 0u, 4u};
    VkSpecializationInfo bad_id{1u, &bad_id_entry, 4u, data};
    cpi.stage.pSpecializationInfo = &bad_id;
    EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                           &cpi, nullptr, &pipe),
                  VK_SUCCESS,
                  "unknown specialization constant id ignored");
    if (pipe) {
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        pipe = VK_NULL_HANDLE;
    }
    int32_t zero[3] = {0, 2, 1};
    VkSpecializationInfo zero_si{3u, entries, sizeof zero, zero};
    cpi.stage.pSpecializationInfo = &zero_si;
    EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                           &cpi, nullptr, &pipe),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "zero specialized workgroup size rejected");
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    return true;
}

bool test_device_and_queries(Ctx& ctx) {
    // Extension/proc query: transform feedback/geometry/tessellation absent.
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        for (const auto& e : exts) {
            EXPECT(std::strcmp(e.extensionName, "VK_EXT_transform_feedback") !=
                       0,
                   "transform feedback extension not advertised");
        }
        EXPECT(vkGetDeviceProcAddr(ctx.device,
                                   "vkCmdBindTransformFeedbackBuffersEXT") ==
                   nullptr,
               "transform feedback entry point is not exposed");
    }
    // Feature queries: unsupported optional features remain false.
    {
        VkPhysicalDeviceFeatures f{};
        vkGetPhysicalDeviceFeatures(ctx.phys, &f);
        EXPECT(f.geometryShader == VK_FALSE &&
                   f.tessellationShader == VK_FALSE &&
                   f.shaderFloat64 == VK_FALSE &&
                   f.shaderInt16 == VK_TRUE &&
                   f.sparseBinding == VK_FALSE &&
                   f.wideLines == VK_TRUE &&
                   f.pipelineStatisticsQuery == VK_TRUE &&
                   f.shaderStorageImageExtendedFormats == VK_TRUE &&
                   f.fragmentStoresAndAtomics == VK_TRUE &&
                   f.vertexPipelineStoresAndAtomics == VK_TRUE,
               "feature query reports implemented/unsupported core features "
               "truthfully");
    }
    // Promoted feature-struct queries are deterministic, all-false known
    // structs are accepted at device creation, and unsupported true bits
    // fault loudly.
    {
        VkPhysicalDeviceMaintenance4Features m4{};
        m4.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
        m4.maintenance4 = VK_TRUE;
        VkPhysicalDeviceImageRobustnessFeatures ir{};
        ir.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES;
        m4.pNext = &ir;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &m4;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(m4.maintenance4 == VK_TRUE &&
                   ir.robustImageAccess == VK_TRUE,
               "maintenance4 and imageRobustness are deterministic and enabled");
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
        dci.pNext = &f2;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &dci, nullptr, &d),
                      VK_SUCCESS,
                      "maintenance4 feature pNext struct accepted");
        if (d) vkDestroyDevice(d, nullptr);
        VkPhysicalDeviceMaintenance4Features m4_true{};
        m4_true.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
        m4_true.maintenance4 = VK_TRUE;
        f2.pNext = &m4_true;
        d = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &dci, nullptr, &d),
                      VK_SUCCESS,
                      "maintenance4 true accepted");
        if (d) vkDestroyDevice(d, nullptr);
        VkPhysicalDeviceInlineUniformBlockFeatures iub{};
        iub.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
        iub.inlineUniformBlock = VK_TRUE;
        iub.descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE;
        f2.pNext = &iub;
        d = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &dci, nullptr, &d),
                      VK_SUCCESS,
                      "inlineUniformBlock features accepted");
        if (d) vkDestroyDevice(d, nullptr);
        // Feature gating: a device without inlineUniformBlock cannot use the
        // descriptor type (VUID-VkDescriptorSetLayoutBinding-
        // descriptorType-04604).
        {
            VkDescriptorSetLayoutBinding ib{};
            ib.binding = 0;
            ib.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
            ib.descriptorCount = 16;
            ib.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorSetLayoutCreateInfo li{};
            li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            li.bindingCount = 1;
            li.pBindings = &ib;
            VkDescriptorSetLayout l = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &li,
                                                      nullptr, &l),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "inline uniform block descriptor type requires the "
                          "feature");
            if (l) vkDestroyDescriptorSetLayout(ctx.device, l, nullptr);
        }
    }
    // VK_EXT_non_seamless_cube_map metadata/feature/device gating: spec 1,
    // properties2-or-1.1 metadata, standalone feature query, direct/nested
    // gating, extension-only devices and VUID-06788 sampler flag checks.
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        uint32_t count = 0;
        bool spec1 = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_non_seamless_cube_map") == 0) {
                ++count;
                spec1 = e.specVersion == 1;
            }
        EXPECT(count == 1 && spec1,
               "VK_EXT_non_seamless_cube_map advertised once at spec 1");
        VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT q{};
        q.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 qf2{};
        qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        qf2.pNext = &q;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
        EXPECT(q.nonSeamlessCubeMap == VK_TRUE,
               "nonSeamlessCubeMap feature queried true");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* ext = "VK_EXT_non_seamless_cube_map";
        auto make_dev = [&](const void* pnext, bool with_ext,
                            VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = with_ext ? 1u : 0u;
            dci.ppEnabledExtensionNames = with_ext ? &ext : nullptr;
            dci.pNext = const_cast<void*>(pnext);
            return vkCreateDevice(ctx.phys, &dci, nullptr, out);
        };
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = 1.0f;
        sci.flags = VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT f{};
            f.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
            f.nonSeamlessCubeMap = VK_TRUE;
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            const void* pn = nested ? static_cast<const void*>(&f2)
                                    : static_cast<const void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT_RESULT(make_dev(pn, false, &bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "nested nonSeamlessCubeMap requires "
                                   "extension"
                                 : "direct nonSeamlessCubeMap requires "
                                   "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice good = VK_NULL_HANDLE;
            VK_CHECK(make_dev(pn, true, &good));
            if (good) {
                VkSampler s = VK_NULL_HANDLE;
                EXPECT_RESULT(vkCreateSampler(good, &sci, nullptr, &s),
                              VK_SUCCESS,
                              "non-seamless sampler on extension+feature "
                              "device");
                if (s) vkDestroySampler(good, s, nullptr);
                vkDestroyDevice(good, nullptr);
            }
            f.nonSeamlessCubeMap = static_cast<VkBool32>(2);
            bad = VK_NULL_HANDLE;
            EXPECT_RESULT(make_dev(pn, true, &bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "nested non-boolean nonSeamlessCubeMap "
                                   "rejected"
                                 : "direct non-boolean nonSeamlessCubeMap "
                                   "rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT_RESULT(make_dev(nullptr, true, &ext_only), VK_SUCCESS,
                      "non-seamless extension-only device accepted");
        if (ext_only) {
            VkSampler s = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateSampler(ext_only, &sci, nullptr, &s),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-seamless sampler rejected without feature "
                          "(VUID 06788)");
            EXPECT(s == VK_NULL_HANDLE,
                   "rejected non-seamless sampler handle stays null");
            sci.flags = 0;
            EXPECT_RESULT(vkCreateSampler(ext_only, &sci, nullptr, &s),
                          VK_SUCCESS,
                          "seamless sampler accepted on extension-only "
                          "device");
            if (s) vkDestroySampler(ext_only, s, nullptr);
            vkDestroyDevice(ext_only, nullptr);
        }
    }
    // VK_EXT_legacy_vertex_attributes metadata/feature/property and
    // dependency/boolean device gating (extension adds no commands; behavior
    // is exercised through dynamic vertex input state).
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        uint32_t count = 0;
        bool spec1 = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_legacy_vertex_attributes") == 0) {
                ++count;
                spec1 = e.specVersion == 1;
            }
        EXPECT(count == 1 && spec1 &&
                   VK_EXT_LEGACY_VERTEX_ATTRIBUTES_SPEC_VERSION == 1 &&
                   std::strcmp(VK_EXT_LEGACY_VERTEX_ATTRIBUTES_EXTENSION_NAME,
                               "VK_EXT_legacy_vertex_attributes") == 0,
               "VK_EXT_legacy_vertex_attributes advertised once at spec 1");
        VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT q{};
        q.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 qf2{};
        qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        qf2.pNext = &q;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
        EXPECT(q.legacyVertexAttributes == VK_TRUE,
               "legacyVertexAttributes feature queried true");
        VkPhysicalDeviceLegacyVertexAttributesPropertiesEXT qp{};
        qp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 qp2{};
        qp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        qp2.pNext = &qp;
        vkGetPhysicalDeviceProperties2(ctx.phys, &qp2);
        EXPECT(qp.nativeUnalignedPerformance == VK_FALSE,
               "nativeUnalignedPerformance truthfully false");
        const char* legacy_ext[] = {"VK_EXT_legacy_vertex_attributes"};
        const char* both_ext[] = {"VK_EXT_legacy_vertex_attributes",
                                  "VK_EXT_vertex_input_dynamic_state"};
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        auto make_dev = [&](const char* const* exts, uint32_t ext_count,
                            const void* pnext, VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = ext_count;
            dci.ppEnabledExtensionNames = ext_count ? exts : nullptr;
            dci.pNext = const_cast<void*>(pnext);
            return vkCreateDevice(ctx.phys, &dci, nullptr, out);
        };
        for (bool nested : {false, true}) {
            VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT f{};
            f.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT;
            f.legacyVertexAttributes = VK_TRUE;
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            const void* pn = nested ? static_cast<const void*>(&f2)
                                    : static_cast<const void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT_RESULT(make_dev(nullptr, 0, pn, &bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "nested legacyVertexAttributes requires "
                                   "extension"
                                 : "direct legacyVertexAttributes requires "
                                   "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            bad = VK_NULL_HANDLE;
            EXPECT_RESULT(make_dev(legacy_ext, 1, pn, &bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "nested legacyVertexAttributes requires "
                                   "dynamic vertex input dependency"
                                 : "direct legacyVertexAttributes requires "
                                   "dynamic vertex input dependency");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice good = VK_NULL_HANDLE;
            EXPECT_RESULT(make_dev(both_ext, 2, pn, &good), VK_SUCCESS,
                          nested ? "nested legacyVertexAttributes device "
                                   "created"
                                 : "direct legacyVertexAttributes device "
                                   "created");
            if (good) vkDestroyDevice(good, nullptr);
            f.legacyVertexAttributes = static_cast<VkBool32>(2);
            bad = VK_NULL_HANDLE;
            EXPECT_RESULT(make_dev(both_ext, 2, pn, &bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "nested non-boolean legacyVertexAttributes "
                                   "rejected"
                                 : "direct non-boolean legacyVertexAttributes "
                                   "rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT_RESULT(make_dev(both_ext, 2, nullptr, &ext_only), VK_SUCCESS,
                      "legacy extension-only device accepted");
        if (ext_only) vkDestroyDevice(ext_only, nullptr);
    }
    // VK_EXT_image_robustness metadata/feature/device gating: extension is
    // advertised at spec version 1, robustImageAccess is accepted through
    // direct and VkPhysicalDeviceFeatures2-nested chains (core 1.3 or enabled
    // extension), extension-only devices are accepted, and non-boolean values
    // are rejected loudly on both the standalone and Vulkan 1.3 structs.
    {
        uint32_t ext_count = 0;
        EXPECT(vkEnumerateDeviceExtensionProperties(
                   ctx.phys, nullptr, &ext_count, nullptr) == VK_SUCCESS &&
                   ext_count > 0,
               "device extensions enumerated for image robustness check");
        std::vector<VkExtensionProperties> exts(ext_count);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &ext_count,
                                             exts.data());
        bool found = false, spec1 = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_image_robustness") == 0) {
                found = true;
                spec1 = e.specVersion == 1;
            }
        EXPECT(found && spec1,
               "VK_EXT_image_robustness advertised at spec version 1");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceImageRobustnessFeaturesEXT ir{};
        ir.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
        ir.robustImageAccess = VK_TRUE;
        const char* ir_ext[] = {"VK_EXT_image_robustness"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 nf2{};
            nf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            nf2.pNext = &ir;
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.pNext = nested ? static_cast<void*>(&nf2)
                               : static_cast<void*>(&ir);
            for (bool ext_on : {false, true}) {
                dci.enabledExtensionCount = ext_on ? 1u : 0u;
                dci.ppEnabledExtensionNames = ext_on ? ir_ext : nullptr;
                VkDevice d = VK_NULL_HANDLE;
                EXPECT_RESULT(vkCreateDevice(ctx.phys, &dci, nullptr, &d),
                              VK_SUCCESS,
                              nested ? (ext_on ? "nested extension+"
                                                 "robustImageAccess accepted"
                                               : "nested core 1.3 "
                                                 "robustImageAccess accepted")
                                     : (ext_on ? "direct extension+"
                                                 "robustImageAccess accepted"
                                               : "direct core 1.3 "
                                                 "robustImageAccess accepted"));
                if (d) vkDestroyDevice(d, nullptr);
            }
            dci.enabledExtensionCount = 1;
            dci.ppEnabledExtensionNames = ir_ext;
            ir.robustImageAccess = static_cast<VkBool32>(2);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateDevice(ctx.phys, &dci, nullptr, &bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "nested non-boolean robustImageAccess "
                                   "rejected"
                                 : "direct non-boolean robustImageAccess "
                                   "rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
            ir.robustImageAccess = VK_TRUE;
        }
        VkPhysicalDeviceVulkan13Features v13bad{};
        v13bad.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        v13bad.robustImageAccess = static_cast<VkBool32>(2);
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pNext = &v13bad;
        VkDevice bad13 = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &dci, nullptr, &bad13),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "non-boolean Vulkan13 robustImageAccess rejected");
        if (bad13) vkDestroyDevice(bad13, nullptr);
        dci.pNext = nullptr;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = ir_ext;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &dci, nullptr, &nofeat),
                      VK_SUCCESS,
                      "VK_EXT_image_robustness extension-only device created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }
    // Format property and image-format queries.
    {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys,
                                            VK_FORMAT_R32G32B32A32_SFLOAT, &fp);
        const VkFormatFeatureFlags rgba32f_features =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_BLIT_DST_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        EXPECT(fp.linearTilingFeatures == rgba32f_features &&
                   fp.optimalTilingFeatures == rgba32f_features &&
                   fp.bufferFeatures ==
                       (VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT |
                        VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT |
                        VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT),
               "RGBA32F reports the mandatory colour + texel-buffer features");
        vkGetPhysicalDeviceFormatProperties(ctx.phys,
                                            VK_FORMAT_R8G8B8A8_UNORM, &fp);
        EXPECT((fp.linearTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) &&
                   (fp.linearTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT),
               "supported RGBA8 format reports attachment/storage features");
        vkGetPhysicalDeviceFormatProperties(ctx.phys,
                                            VK_FORMAT_B8G8R8A8_UNORM, &fp);
        EXPECT((fp.linearTilingFeatures &
                VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) &&
                   (fp.linearTilingFeatures &
                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) &&
                   (fp.linearTilingFeatures &
                    VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) &&
                   (fp.linearTilingFeatures &
                    VK_FORMAT_FEATURE_TRANSFER_DST_BIT) &&
                   (fp.linearTilingFeatures &
                    VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) &&
                   (fp.linearTilingFeatures &
                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT),
               "BGRA8 alias reports the same colour/sampled/transfer/storage "
               "features as RGBA8");
        EXPECT(fp.linearTilingFeatures == fp.optimalTilingFeatures,
               "BGRA8 alias linear/optimal features match");
        vkGetPhysicalDeviceFormatProperties(ctx.phys,
                                            VK_FORMAT_B8G8R8A8_SRGB, &fp);
        EXPECT((fp.linearTilingFeatures &
                VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) &&
                   (fp.linearTilingFeatures &
                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) &&
                   (fp.linearTilingFeatures &
                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) &&
                   (fp.linearTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
                   (fp.linearTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT),
               "mandatory BGRA8_SRGB features advertised");
        VkImageFormatProperties bgra_ifp{};
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                ctx.phys, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                    VK_IMAGE_USAGE_SAMPLED_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                0, &bgra_ifp),
            VK_SUCCESS, "BGRA8 alias colour/sampled/transfer query accepted");
        EXPECT(bgra_ifp.maxExtent.width >= 4096 &&
                   bgra_ifp.maxExtent.height >= 4096,
               "BGRA8 alias reports the RGBA8 extent limits");
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                ctx.phys, VK_FORMAT_B8G8R8A8_SRGB, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &bgra_ifp),
            VK_SUCCESS, "mandatory BGRA8_SRGB format query accepted");
        VkImageFormatProperties ifp{};
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0,
                &ifp),
            VK_SUCCESS,
            "optimal tiling image format query accepted");
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_LINEAR, 0, 0, &ifp),
            VK_ERROR_FORMAT_NOT_SUPPORTED,
            "zero-usage image format query rejected");
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                VK_IMAGE_CREATE_SPARSE_BINDING_BIT, &ifp),
            VK_ERROR_FORMAT_NOT_SUPPORTED,
            "unsupported image create flags query rejected");
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0,
                &ifp),
            VK_SUCCESS, "supported image format query accepted");
        VkPhysicalDeviceImageFormatInfo2 ifi{};
        ifi.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        ifi.format = VK_FORMAT_R8G8B8A8_UNORM;
        ifi.type = VK_IMAGE_TYPE_2D;
        ifi.tiling = VK_IMAGE_TILING_LINEAR;
        ifi.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImageFormatProperties2 ifp2{};
        ifp2.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                                &ifp2),
                      VK_SUCCESS, "image format properties2 accepted");
        ifi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                                &ifp2),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "bad image format info2 sType rejected");
        ifi.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        VkBaseInStructure bad_chain{};
        bad_chain.sType = static_cast<VkStructureType>(0x7fff0001);
        ifi.pNext = &bad_chain;
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                                &ifp2),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported image format info2 pNext rejected");
        ifi.pNext = nullptr;
        ifp2.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &ifi,
                                                                &ifp2),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "bad image format output sType rejected");
    }
    // Device creation negatives.
    {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo base{};
        base.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        base.queueCreateInfoCount = 1;
        base.pQueueCreateInfos = &qci;
        const char* bad_ext[] = {"VK_EXT_transform_feedback"};
        VkDeviceCreateInfo d = base;
        d.enabledExtensionCount = 1;
        d.ppEnabledExtensionNames = bad_ext;
        VkDevice dev = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &d, nullptr, &dev),
                      VK_ERROR_EXTENSION_NOT_PRESENT,
                      "unsupported device extension rejected");
        VkPhysicalDeviceFeatures2 wide2{};
        wide2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        wide2.features.wideLines = VK_TRUE;
        wide2.features.fragmentStoresAndAtomics = VK_TRUE;
        wide2.features.vertexPipelineStoresAndAtomics = VK_TRUE;
        d = base;
        d.pNext = &wide2;
        VkDevice wide_dev = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &d, nullptr, &wide_dev),
                      VK_SUCCESS,
                      "wideLines and graphics-stage stores/atomics enabled "
                      "via Features2 accepted");
        if (wide_dev) vkDestroyDevice(wide_dev, nullptr);
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.tessellationShader = VK_TRUE;
        d = base;
        d.pNext = &f2;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &d, nullptr, &dev),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported core feature rejected");
        VkPhysicalDeviceTransformFeedbackFeaturesEXT tf{};
        tf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT;
        tf.transformFeedback = VK_TRUE;
        f2.features = {};
        f2.pNext = &tf;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &d, nullptr, &dev),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "transform feedback pNext rejected");
        VkPhysicalDeviceRobustness2FeaturesEXT rob2{};
        rob2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        rob2.robustBufferAccess2 = VK_TRUE;
        f2.pNext = &rob2;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &d, nullptr, &dev),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "robustness2 feature without extension rejected");
        VkPhysicalDeviceConditionalRenderingFeaturesEXT cond{};
        cond.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
        cond.conditionalRendering = VK_TRUE;
        f2.pNext = &cond;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &d, nullptr, &dev),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "conditional rendering feature without extension "
                      "rejected");
    }
    // VK_KHR_global_priority / VK_EXT_global_priority_query /
    // VK_EXT_global_priority contract: properties-query chain validation,
    // truthful priority list, queue-create pNext validation/gating,
    // unsupported priority errors and VkDeviceQueueInfo2 pNext restrictions.
    {
        // ---- Queue-family properties2 chain validation ------------------
        uint32_t qc = 1;
        VkQueueFamilyGlobalPriorityPropertiesKHR gp{};
        gp.sType =
            VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR;
        VkQueueFamilyProperties2 qf{};
        qf.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
        qf.pNext = &gp;
        vkGetPhysicalDeviceQueueFamilyProperties2(ctx.phys, &qc, &qf);
        bool gp_unused_zero = true;
        for (uint32_t i = 1; i < VK_MAX_GLOBAL_PRIORITY_SIZE_KHR; ++i)
            if (gp.priorities[i] != 0) gp_unused_zero = false;
        EXPECT(qc == 1 && gp.priorityCount == 1 &&
                   gp.priorities[0] ==
                       VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR &&
                   gp_unused_zero && qf.pNext == &gp,
               "queue family properties2 fills truthful global priority "
               "list");
        VkQueueFamilyGlobalPriorityPropertiesEXT gpe{};
        gpe.sType =
            VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_EXT;
        VkQueueFamilyProperties2 qfe{};
        qfe.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
        qfe.pNext = &gpe;
        uint32_t qce = 1;
        vkGetPhysicalDeviceQueueFamilyProperties2(ctx.phys, &qce, &qfe);
        EXPECT(gpe.priorityCount == 1 &&
                   gpe.priorities[0] ==
                       VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_EXT,
               "EXT global priority properties alias matches KHR");

        // Duplicate structure in pNext is rejected without writing output.
        VkQueueFamilyGlobalPriorityPropertiesKHR gp_dup{};
        gp_dup.sType =
            VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR;
        gp.pNext = &gp_dup;
        qf.queueFamilyProperties.queueCount = 77;
        gp.priorityCount = 99;
        gp_dup.priorityCount = 88;
        qc = 1;
        vkGetPhysicalDeviceQueueFamilyProperties2(ctx.phys, &qc, &qf);
        EXPECT(qf.queueFamilyProperties.queueCount == 77 &&
                   gp.priorityCount == 99 && gp_dup.priorityCount == 88,
               "duplicate global priority properties pNext rejected loudly");
        gp.pNext = nullptr;

        // Unknown pNext structure is rejected without writing output.
        VkPhysicalDeviceMemoryBudgetPropertiesEXT unknown_prop{};
        unknown_prop.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        unknown_prop.heapBudget[0] = 1234;
        VkQueueFamilyProperties2 qf_unk{};
        qf_unk.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
        qf_unk.queueFamilyProperties.queueCount = 77;
        qf_unk.pNext = &unknown_prop;
        qc = 1;
        vkGetPhysicalDeviceQueueFamilyProperties2(ctx.phys, &qc, &qf_unk);
        EXPECT(qf_unk.queueFamilyProperties.queueCount == 77 &&
                   unknown_prop.heapBudget[0] == 1234,
               "unknown queue-family pNext structure rejected loudly");

        // Cyclic pNext chain is rejected without hanging/writing.
        VkQueueFamilyGlobalPriorityPropertiesKHR cyc{};
        cyc.sType =
            VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR;
        cyc.priorityCount = 55;
        cyc.pNext = &cyc;
        VkQueueFamilyProperties2 qf_cyc{};
        qf_cyc.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
        qf_cyc.queueFamilyProperties.queueCount = 77;
        qf_cyc.pNext = &cyc;
        qc = 1;
        vkGetPhysicalDeviceQueueFamilyProperties2(ctx.phys, &qc, &qf_cyc);
        EXPECT(qf_cyc.queueFamilyProperties.queueCount == 77 &&
                   cyc.priorityCount == 55,
               "cyclic queue-family pNext chain rejected loudly");

        // Bad outer VkQueueFamilyProperties2 sType rejected loudly.
        VkQueueFamilyProperties2 qf_bad{};
        qf_bad.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        qf_bad.queueFamilyProperties.queueCount = 77;
        qc = 1;
        vkGetPhysicalDeviceQueueFamilyProperties2(ctx.phys, &qc, &qf_bad);
        EXPECT(qf_bad.queueFamilyProperties.queueCount == 77,
               "bad VkQueueFamilyProperties2 sType rejected loudly");

        // ---- Queue creation pNext matrix --------------------------------
        float prio = 1.0f;
        VkDeviceQueueCreateInfo base_qci{};
        base_qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        base_qci.queueFamilyIndex = 0;
        base_qci.queueCount = 1;
        base_qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo base_dci{};
        base_dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        base_dci.queueCreateInfoCount = 1;
        base_dci.pQueueCreateInfos = &base_qci;
        const char* khr_name[] = {"VK_KHR_global_priority"};
        const char* legacy_name[] = {"VK_EXT_global_priority"};
        const char* query_names[] = {"VK_EXT_global_priority_query",
                                     "VK_EXT_global_priority"};
        VkDeviceQueueGlobalPriorityCreateInfoKHR qg{};
        qg.sType =
            VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR;
        qg.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
        VkDeviceQueueGlobalPriorityCreateInfoEXT qge{};
        qge.sType =
            VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_EXT;
        qge.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_EXT;
        auto create_probe = [&](const char* const* names, uint32_t n_ext,
                                const void* dev_next, const void* queue_next)
            -> VkResult {
            VkDeviceQueueCreateInfo q = base_qci;
            q.pNext = queue_next;
            VkDeviceCreateInfo d = base_dci;
            d.pQueueCreateInfos = &q;
            d.enabledExtensionCount = n_ext;
            d.ppEnabledExtensionNames = n_ext ? names : nullptr;
            d.pNext = dev_next;
            VkDevice dev = VK_NULL_HANDLE;
            const VkResult r = vkCreateDevice(ctx.phys, &d, nullptr, &dev);
            if (dev) vkDestroyDevice(dev, nullptr);
            return r;
        };
        EXPECT_RESULT(create_probe(khr_name, 1, nullptr, &qg), VK_SUCCESS,
                      "KHR global priority MEDIUM queue accepted");
        EXPECT_RESULT(create_probe(khr_name, 1, nullptr, &qge), VK_SUCCESS,
                      "EXT alias priority struct accepted on KHR device");
        EXPECT_RESULT(create_probe(legacy_name, 1, nullptr, &qge),
                      VK_SUCCESS,
                      "legacy EXT global priority MEDIUM queue accepted");
        EXPECT_RESULT(create_probe(legacy_name, 1, nullptr, &qg),
                      VK_SUCCESS,
                      "KHR alias priority struct accepted on EXT device");
        EXPECT_RESULT(create_probe(query_names, 2, nullptr, &qg),
                      VK_SUCCESS,
                      "EXT query + global priority device accepted");
        EXPECT_RESULT(
            create_probe(nullptr, 0, nullptr, &qg),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "global priority queue pNext requires extension");
        VkDeviceQueueGlobalPriorityCreateInfoKHR qg_bad_enum = qg;
        qg_bad_enum.globalPriority =
            static_cast<VkQueueGlobalPriorityKHR>(77);
        EXPECT_RESULT(create_probe(khr_name, 1, nullptr, &qg_bad_enum),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "invalid globalPriority enum rejected");
        VkDeviceQueueGlobalPriorityCreateInfoKHR qg_bad_stype = qg;
        qg_bad_stype.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        EXPECT_RESULT(create_probe(khr_name, 1, nullptr, &qg_bad_stype),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "bad queue pNext sType rejected");
        VkDeviceQueueGlobalPriorityCreateInfoKHR qg_dup = qg;
        qg.pNext = &qg_dup;
        EXPECT_RESULT(create_probe(khr_name, 1, nullptr, &qg),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate queue priority pNext rejected");
        qg.pNext = nullptr;
        VkMemoryAllocateFlagsInfo qg_unknown{};
        qg_unknown.sType =
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        EXPECT_RESULT(create_probe(khr_name, 1, nullptr, &qg_unknown),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown queue create pNext rejected");
        VkDeviceQueueGlobalPriorityCreateInfoKHR qg_cycle = qg;
        qg_cycle.pNext = &qg_cycle;
        EXPECT_RESULT(create_probe(khr_name, 1, nullptr, &qg_cycle),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "cyclic queue create pNext rejected");

        // Unsupported priorities with and without query feature.
        VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR gp_feat{};
        gp_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
        gp_feat.globalPriorityQuery = VK_TRUE;
        for (VkQueueGlobalPriorityKHR p : {
                 VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR,
                 VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR,
                 VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR}) {
            VkDeviceQueueGlobalPriorityCreateInfoKHR qp = qg;
            qp.globalPriority = p;
            EXPECT_RESULT(create_probe(khr_name, 1, &gp_feat, &qp),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "unreported global priority fails with query "
                          "feature");
        }
        {
            VkDeviceQueueGlobalPriorityCreateInfoKHR qp = qg;
            qp.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;
            EXPECT_RESULT(create_probe(khr_name, 1, nullptr, &qp),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "unsupported LOW priority rejected without query "
                          "feature");
            qp.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR;
            EXPECT_RESULT(create_probe(khr_name, 1, nullptr, &qp),
                          VK_ERROR_NOT_PERMITTED_KHR,
                          "HIGH priority denied with NOT_PERMITTED");
            qp.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR;
            EXPECT_RESULT(create_probe(legacy_name, 1, nullptr, &qp),
                          VK_ERROR_NOT_PERMITTED_KHR,
                          "REALTIME priority denied with NOT_PERMITTED on "
                          "legacy extension");
        }
        // Feature extension/boolean validation.
        EXPECT_RESULT(create_probe(nullptr, 0, &gp_feat, nullptr),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "globalPriorityQuery requires extension");
        EXPECT_RESULT(create_probe(khr_name, 1, &gp_feat, nullptr),
                      VK_SUCCESS, "globalPriorityQuery accepted with KHR");
        VkPhysicalDeviceGlobalPriorityQueryFeaturesEXT gp_feat_ext{};
        gp_feat_ext.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_EXT;
        gp_feat_ext.globalPriorityQuery = VK_TRUE;
        EXPECT_RESULT(create_probe(khr_name, 1, &gp_feat_ext, nullptr),
                      VK_SUCCESS,
                      "EXT globalPriorityQuery alias accepted with KHR");
        EXPECT_RESULT(create_probe(legacy_name, 1, &gp_feat, nullptr),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "globalPriorityQuery requires query extension or KHR");
        VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR gp_feat_bad{};
        gp_feat_bad.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
        gp_feat_bad.globalPriorityQuery = static_cast<VkBool32>(2);
        EXPECT_RESULT(create_probe(khr_name, 1, &gp_feat_bad, nullptr),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "non-boolean globalPriorityQuery rejected");

        // Multiple queue create infos sharing family 0 must have the same
        // effective global priority (VUID-VkDeviceCreateInfo-
        // pQueueCreateInfos-06654).
        {
            VkDeviceQueueCreateInfo qs[2] = {base_qci, base_qci};
            qs[0].pNext = &qg;
            qs[1].flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
            qs[1].pNext = nullptr;  // implicit MEDIUM default
            VkPhysicalDeviceProtectedMemoryFeatures pm{};
            pm.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES;
            pm.protectedMemory = VK_TRUE;
            VkDeviceCreateInfo d = base_dci;
            d.queueCreateInfoCount = 2;
            d.pQueueCreateInfos = qs;
            d.pNext = &pm;
            d.enabledExtensionCount = 1;
            d.ppEnabledExtensionNames = khr_name;
            VkDevice d_same = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateDevice(ctx.phys, &d, nullptr, &d_same),
                          VK_SUCCESS,
                          "explicit MEDIUM and implicit default queue "
                          "priorities agree");
            if (d_same) vkDestroyDevice(d_same, nullptr);
            VkDeviceQueueGlobalPriorityCreateInfoKHR qp_high = qg;
            qp_high.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR;
            qs[0].pNext = &qp_high;
            qs[1].pNext = nullptr;
            VkDevice d_mismatch = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateDevice(ctx.phys, &d, nullptr,
                                         &d_mismatch),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "conflicting global priorities for shared queue "
                          "family rejected");
            if (d_mismatch) vkDestroyDevice(d_mismatch, nullptr);
        }
        // VkDeviceQueueInfo2 pNext must be NULL (VUID-VkDeviceQueueInfo2-
        // pNext-pNext); the global priority create info is not allowed there.
        {
            VkDeviceQueueInfo2 qi{};
            qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
            qi.queueFamilyIndex = 0;
            qi.queueIndex = 0;
            qi.pNext = &qg;
            VkQueue q = reinterpret_cast<VkQueue>(1);
            vkGetDeviceQueue2(ctx.device, &qi, &q);
            EXPECT(q == VK_NULL_HANDLE,
                   "vkGetDeviceQueue2 rejects global priority pNext");
        }
    }
    return true;
}

template <typename Fn>
std::string capture_stderr(Fn&& fn) {
    std::fflush(stderr);
    int fds[2];
    if (pipe(fds) != 0) {
        fn();
        return {};
    }
    const int saved = dup(fileno(stderr));
    dup2(fds[1], fileno(stderr));
    close(fds[1]);
    fn();
    std::fflush(stderr);
    dup2(saved, fileno(stderr));
    close(saved);
    std::string out;
    char buf[256];
    ssize_t n = 0;
    while ((n = read(fds[0], buf, sizeof buf)) > 0)
        out.append(buf, static_cast<size_t>(n));
    close(fds[0]);
    return out;
}

bool test_pipeline_barrier_queue_families(Ctx& ctx) {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 64;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateBuffer(ctx.device, &bci, nullptr, &buf), VK_SUCCESS,
                  "barrier test buffer created");
    if (!buf) return false;
    VkMemoryRequirements breq{};
    vkGetBufferMemoryRequirements(ctx.device, buf, &breq);
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {4, 4, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_LINEAR;
    ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkImage img = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateImage(ctx.device, &ici, nullptr, &img), VK_SUCCESS,
                  "barrier test image created");
    if (!img) {
        vkDestroyBuffer(ctx.device, buf, nullptr);
        return false;
    }
    VkMemoryRequirements ireq{};
    vkGetImageMemoryRequirements(ctx.device, img, &ireq);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = breq.size;
    mai.memoryTypeIndex = 0;
    VkDeviceMemory bmem = VK_NULL_HANDLE;
    EXPECT_RESULT(vkAllocateMemory(ctx.device, &mai, nullptr, &bmem),
                  VK_SUCCESS, "barrier test buffer memory allocated");
    mai.allocationSize = ireq.size;
    VkDeviceMemory imem = VK_NULL_HANDLE;
    EXPECT_RESULT(vkAllocateMemory(ctx.device, &mai, nullptr, &imem),
                  VK_SUCCESS, "barrier test image memory allocated");
    if (!bmem || !imem) {
        if (bmem) vkFreeMemory(ctx.device, bmem, nullptr);
        if (imem) vkFreeMemory(ctx.device, imem, nullptr);
        vkDestroyImage(ctx.device, img, nullptr);
        vkDestroyBuffer(ctx.device, buf, nullptr);
        return false;
    }
    EXPECT_RESULT(vkBindBufferMemory(ctx.device, buf, bmem, 0), VK_SUCCESS,
                  "barrier test buffer bound");
    EXPECT_RESULT(vkBindImageMemory(ctx.device, img, imem, 0), VK_SUCCESS,
                  "barrier test image bound");

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateCommandPool(ctx.device, &cpci, nullptr, &pool),
                  VK_SUCCESS, "barrier test command pool");
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    EXPECT_RESULT(vkAllocateCommandBuffers(ctx.device, &cbai, &cb),
                  VK_SUCCESS, "barrier test command buffer");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    EXPECT_RESULT(vkBeginCommandBuffer(cb, &cbbi), VK_SUCCESS,
                  "barrier test begin");

    struct FamilyCase {
        uint32_t src;
        uint32_t dst;
        bool reject;
    };
    const FamilyCase cases[] = {
        {0, 0, false},
        {3, 3, false},
        {VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false},
        {0, 1, true},
        {1, 0, true},
        {VK_QUEUE_FAMILY_IGNORED, 0, true},
        {0, VK_QUEUE_FAMILY_IGNORED, true},
    };
    auto check_err = [&](const std::string& err, bool expect_reject,
                         const char* what) {
        if (expect_reject) {
            EXPECT(err.find("queue family ownership transfers are not "
                            "supported") != std::string::npos,
                   what);
        } else {
            EXPECT(err.empty(), what);
        }
    };
    for (const FamilyCase& c : cases) {
        VkBufferMemoryBarrier bb{};
        bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bb.srcQueueFamilyIndex = c.src;
        bb.dstQueueFamilyIndex = c.dst;
        bb.buffer = buf;
        bb.offset = 0;
        bb.size = VK_WHOLE_SIZE;
        VkImageMemoryBarrier ib{};
        ib.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib.srcQueueFamilyIndex = c.src;
        ib.dstQueueFamilyIndex = c.dst;
        ib.image = img;
        ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        std::string err = capture_stderr([&] {
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                                 nullptr, 1, &bb, 0, nullptr);
        });
        check_err(err, c.reject,
                  "vkCmdPipelineBarrier buffer barrier queue-family rule");
        err = capture_stderr([&] {
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &ib);
        });
        check_err(err, c.reject,
                  "vkCmdPipelineBarrier image barrier queue-family rule");

        VkBufferMemoryBarrier2 bb2{};
        bb2.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        bb2.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        bb2.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
        bb2.srcQueueFamilyIndex = c.src;
        bb2.dstQueueFamilyIndex = c.dst;
        bb2.buffer = buf;
        bb2.offset = 0;
        bb2.size = VK_WHOLE_SIZE;
        VkImageMemoryBarrier2 ib2{};
        ib2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        ib2.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        ib2.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
        ib2.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ib2.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib2.srcQueueFamilyIndex = c.src;
        ib2.dstQueueFamilyIndex = c.dst;
        ib2.image = img;
        ib2.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1;
        dep.pBufferMemoryBarriers = &bb2;
        err = capture_stderr([&] { vkCmdPipelineBarrier2(cb, &dep); });
        check_err(err, c.reject,
                  "vkCmdPipelineBarrier2 buffer barrier queue-family rule");
        dep.bufferMemoryBarrierCount = 0;
        dep.pBufferMemoryBarriers = nullptr;
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &ib2;
        err = capture_stderr([&] { vkCmdPipelineBarrier2(cb, &dep); });
        check_err(err, c.reject,
                  "vkCmdPipelineBarrier2 image barrier queue-family rule");
    }
    vkEndCommandBuffer(cb);
    vkDestroyCommandPool(ctx.device, pool, nullptr);
    vkDestroyImage(ctx.device, img, nullptr);
    vkDestroyBuffer(ctx.device, buf, nullptr);
    vkFreeMemory(ctx.device, imem, nullptr);
    vkFreeMemory(ctx.device, bmem, nullptr);
    return true;
}

bool test_buffer_image_sampler(Ctx& ctx) {
    VkBuffer buf = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 64;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    {
        VkBufferCreateInfo b = bci;
        b.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        EXPECT_RESULT(vkCreateBuffer(ctx.device, &b, nullptr, &buf),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "buffer bad sType rejected");
        b = bci;
        b.pNext = reinterpret_cast<const void*>(&bci);
        EXPECT_RESULT(vkCreateBuffer(ctx.device, &b, nullptr, &buf),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "buffer pNext rejected");
        b = bci;
        b.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
        EXPECT_RESULT(vkCreateBuffer(ctx.device, &b, nullptr, &buf),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "buffer flags rejected");
        b = bci;
        b.sharingMode = VK_SHARING_MODE_CONCURRENT;
        EXPECT_RESULT(vkCreateBuffer(ctx.device, &b, nullptr, &buf),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "concurrent buffer sharing rejected");
        b = bci;
        b.usage = 0;
        EXPECT_RESULT(vkCreateBuffer(ctx.device, &b, nullptr, &buf),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "zero buffer usage rejected");
        b = bci;
        b.usage = VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
        buf = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateBuffer(ctx.device, &b, nullptr, &buf),
                      VK_SUCCESS,
                      "storage texel buffer usage accepted");
        if (buf) {
            vkDestroyBuffer(ctx.device, buf, nullptr);
            buf = VK_NULL_HANDLE;
        }
        b = bci;
        b.usage = static_cast<VkBufferUsageFlags>(0x80000000u);
        EXPECT_RESULT(vkCreateBuffer(ctx.device, &b, nullptr, &buf),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported buffer usage rejected");
        b = bci;
        b.size = 0;
        EXPECT_RESULT(vkCreateBuffer(ctx.device, &b, nullptr, &buf),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "zero-sized buffer rejected");
    }
    VkImage img = VK_NULL_HANDLE;
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {8, 4, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_LINEAR;
    ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    {
        VkImageCreateInfo i = ici;
        i.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        EXPECT_RESULT(vkCreateImage(ctx.device, &i, nullptr, &img),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "image bad sType rejected");
        i = ici;
        i.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        img = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImage(ctx.device, &i, nullptr, &img),
                      VK_SUCCESS, "RGBA32F colour attachment image accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        img = VK_NULL_HANDLE;
        i = ici;
        i.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        i.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        EXPECT_RESULT(vkCreateImage(ctx.device, &i, nullptr, &img),
                      VK_SUCCESS,
                      "mandatory RGBA32F storage image accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        img = VK_NULL_HANDLE;
        i = ici;
        i.tiling = VK_IMAGE_TILING_OPTIMAL;
        img = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImage(ctx.device, &i, nullptr, &img),
                      VK_SUCCESS, "optimal image tiling accepted");
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        img = VK_NULL_HANDLE;
        i = ici;
        i.sharingMode = VK_SHARING_MODE_CONCURRENT;
        EXPECT_RESULT(vkCreateImage(ctx.device, &i, nullptr, &img),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "concurrent image sharing rejected");
        i = ici;
        i.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
        EXPECT_RESULT(vkCreateImage(ctx.device, &i, nullptr, &img),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "sparse image flag rejected");
    }
    // Valid image for view negatives.
    EXPECT_RESULT(vkCreateImage(ctx.device, &ici, nullptr, &img), VK_SUCCESS,
                  "valid image created");
    VkImageView view = VK_NULL_HANDLE;
    VkImageViewCreateInfo vci{};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image = img;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = VK_FORMAT_R8G8B8A8_UNORM;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    {
        VkImageViewCreateInfo v = vci;
        v.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        EXPECT_RESULT(vkCreateImageView(ctx.device, &v, nullptr, &view),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "image view bad sType rejected");
        v = vci;
        v.flags = static_cast<VkImageViewCreateFlags>(0x100);
        EXPECT_RESULT(vkCreateImageView(ctx.device, &v, nullptr, &view),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "image view flags rejected");
        v = vci;
        v.pNext = reinterpret_cast<const void*>(&vci);
        EXPECT_RESULT(vkCreateImageView(ctx.device, &v, nullptr, &view),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "image view pNext rejected");
        v = vci;
        v.format = VK_FORMAT_R32_UINT;
        EXPECT_RESULT(vkCreateImageView(ctx.device, &v, nullptr, &view),
                      VK_ERROR_FORMAT_NOT_SUPPORTED,
                      "image view format mismatch rejected");
    }
    VkSampler sampler = VK_NULL_HANDLE;
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    {
        VkSamplerCreateInfo s = sci;
        s.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        EXPECT_RESULT(vkCreateSampler(ctx.device, &s, nullptr, &sampler),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "sampler bad sType rejected");
        s = sci;
        s.pNext = reinterpret_cast<const void*>(&sci);
        EXPECT_RESULT(vkCreateSampler(ctx.device, &s, nullptr, &sampler),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "sampler pNext rejected");
        s = sci;
        s.flags = static_cast<VkSamplerCreateFlags>(0x1);
        EXPECT_RESULT(vkCreateSampler(ctx.device, &s, nullptr, &sampler),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "sampler flags rejected");
        s = sci;
        s.flags = VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
        EXPECT_RESULT(vkCreateSampler(ctx.device, &s, nullptr, &sampler),
                      VK_SUCCESS,
                      "non-seamless sampler flag accepted with feature");
        if (sampler) {
            vkDestroySampler(ctx.device, sampler, nullptr);
            sampler = VK_NULL_HANDLE;
        }
        s = sci;
        s.flags = static_cast<VkSamplerCreateFlags>(
            VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT | 0x1);
        EXPECT_RESULT(vkCreateSampler(ctx.device, &s, nullptr, &sampler),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported sampler flag bits rejected alongside "
                      "non-seamless");
        s = sci;
        s.magFilter = VK_FILTER_LINEAR;
        EXPECT_RESULT(vkCreateSampler(ctx.device, &s, nullptr, &sampler),
                      VK_SUCCESS,
                      "sampler mag/min mismatch accepted");
        s = sci;
        s.addressModeU = VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
        EXPECT_RESULT(vkCreateSampler(ctx.device, &s, nullptr, &sampler),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported sampler address mode rejected");
        s = sci;
        s.anisotropyEnable = VK_TRUE;
        s.maxAnisotropy = 16.0f;
        EXPECT_RESULT(vkCreateSampler(ctx.device, &s, nullptr, &sampler),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "sampler anisotropy above 8 rejected");
    }
    {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        fci.flags = static_cast<VkFenceCreateFlags>(0x4);
        EXPECT_RESULT(vkCreateFence(ctx.device, &fci, nullptr, &fence),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "fence unknown flags rejected");
        fci.flags = 0;
        fci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        EXPECT_RESULT(vkCreateFence(ctx.device, &fci, nullptr, &fence),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "fence bad sType rejected");
        VkEventCreateInfo eci{};
        eci.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
        VkEvent event = VK_NULL_HANDLE;
        eci.flags = static_cast<VkEventCreateFlags>(0x2);
        EXPECT_RESULT(vkCreateEvent(ctx.device, &eci, nullptr, &event),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "event unknown flags rejected");
        eci.flags = VK_EVENT_CREATE_DEVICE_ONLY_BIT;
        EXPECT_RESULT(vkCreateEvent(ctx.device, &eci, nullptr, &event),
                      VK_SUCCESS,
                      "device-only event flag accepted");
        if (event != VK_NULL_HANDLE)
            vkDestroyEvent(ctx.device, event, nullptr);
        VkQueryPoolCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qci.queryType = VK_QUERY_TYPE_OCCLUSION;
        qci.queryCount = 1;
        qci.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT;
        VkQueryPool qp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateQueryPool(ctx.device, &qci, nullptr, &qp),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "pipeline statistics query pool rejected");
        qci.pipelineStatistics = 0;
        qci.queryType = static_cast<VkQueryType>(99);
        EXPECT_RESULT(vkCreateQueryPool(ctx.device, &qci, nullptr, &qp),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported query type rejected");
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = 0;
        cpci.flags = static_cast<VkCommandPoolCreateFlags>(0x8);
        VkCommandPool cp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateCommandPool(ctx.device, &cpci, nullptr, &cp),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "command pool unknown flags rejected");
        VkSamplerCreateInfo bad_s = sci;
        bad_s.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        EXPECT_RESULT(vkCreateSampler(ctx.device, &bad_s, nullptr, &sampler),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "sampler bad sType rejected (second)");
    }
    {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        uint32_t word = 0x07230203u;
        smci.codeSize = 4;
        smci.pCode = &word;
        VkShaderModule sm = VK_NULL_HANDLE;
        smci.flags = 1;
        EXPECT_RESULT(vkCreateShaderModule(ctx.device, &smci, nullptr, &sm),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "shader module flags rejected");
        smci.flags = 0;
        smci.pNext = reinterpret_cast<const void*>(&smci);
        EXPECT_RESULT(vkCreateShaderModule(ctx.device, &smci, nullptr, &sm),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "shader module pNext rejected");
        smci.pNext = nullptr;
        smci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        EXPECT_RESULT(vkCreateShaderModule(ctx.device, &smci, nullptr, &sm),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "shader module bad sType rejected");
    }
    if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
    if (view) vkDestroyImageView(ctx.device, view, nullptr);
    if (img) vkDestroyImage(ctx.device, img, nullptr);
    if (buf) vkDestroyBuffer(ctx.device, buf, nullptr);
    return true;
}

bool test_layout_descriptors(Ctx& ctx) {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutBinding bind{};
    bind.binding = 0;
    bind.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bind.descriptorCount = 1;
    bind.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 1;
    sli.pBindings = &bind;
    EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr, &dsl),
                  VK_SUCCESS, "valid descriptor set layout");
    {
        VkDescriptorSetLayoutCreateInfo s = sli;
        s.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        VkDescriptorSetLayout l = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "descriptor layout bad sType rejected");
        s = sli;
        s.flags = 1;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported descriptor layout flag 0x1 rejected");
        s = sli;
        s.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_SUCCESS,
                      "descriptor layout UPDATE_AFTER_BIND_POOL flag 0x2 "
                      "accepted");
        if (l) {
            vkDestroyDescriptorSetLayout(ctx.device, l, nullptr);
            l = VK_NULL_HANDLE;
        }
        s = sli;
        s.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT |
                  static_cast<VkDescriptorSetLayoutCreateFlags>(0x1);
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "descriptor layout unsupported flag combination "
                      "rejected");
        s = sli;
        s.pNext = reinterpret_cast<const void*>(&sli);
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "descriptor layout pNext rejected");
        s = sli;
        s.pBindings = nullptr;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "descriptor layout null bindings rejected");
        VkDescriptorSetLayoutBinding b = bind;
        b.stageFlags = 0;
        s = sli;
        s.pBindings = &b;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "descriptor binding zero stageFlags rejected");
        b = bind;
        b.stageFlags = VK_SHADER_STAGE_GEOMETRY_BIT;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "descriptor binding geometry stage rejected");
        b = bind;
        b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        l = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_SUCCESS,
                      "storage texel buffer descriptor layout accepted");
        if (l) {
            vkDestroyDescriptorSetLayout(ctx.device, l, nullptr);
            l = VK_NULL_HANDLE;
        }
        b = bind;
        b.descriptorType = static_cast<VkDescriptorType>(0x7fffffff);
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "descriptor binding unsupported type rejected");
        b = bind;
        b.descriptorCount = 0;
        l = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_SUCCESS,
                      "descriptor binding zero count (reserved) accepted");
        if (l) {
            vkDestroyDescriptorSetLayout(ctx.device, l, nullptr);
            l = VK_NULL_HANDLE;
        }
        b = bind;
        VkSampler dummy = VK_NULL_HANDLE;
        b.pImmutableSamplers = &dummy;
        l = VK_NULL_HANDLE;
        // pImmutableSamplers is ignored for non-sampler descriptor types.
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_SUCCESS,
                      "pImmutableSamplers ignored for storage buffer");
        if (l) {
            vkDestroyDescriptorSetLayout(ctx.device, l, nullptr);
            l = VK_NULL_HANDLE;
        }
        b = bind;
        VkDescriptorSetLayoutBinding dup[2] = {bind, bind};
        s.bindingCount = 2;
        s.pBindings = dup;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate descriptor binding rejected");
        b = bind;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bf{};
        bf.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        bf.bindingCount = 1;
        VkDescriptorBindingFlags flag =
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
        bf.pBindingFlags = &flag;
        b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        s = sli;
        s.pBindings = &b;
        s.pNext = &bf;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "variable count on dynamic buffer binding rejected");
        flag = static_cast<VkDescriptorBindingFlags>(0x20);
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &s, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported descriptor binding flag rejected");
    }
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 8;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout),
                  VK_SUCCESS, "valid pipeline layout created");
    {
        VkPipelineLayoutCreateInfo p = pli;
        p.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        VkPipelineLayout l = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "pipeline layout bad sType rejected");
        p = pli;
        p.flags = 1;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "pipeline layout flags rejected");
        p = pli;
        p.pNext = reinterpret_cast<const void*>(&pli);
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "pipeline layout pNext rejected");
        p = pli;
        p.pSetLayouts = nullptr;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "pipeline layout null set layouts rejected");
        p = pli;
        p.pPushConstantRanges = nullptr;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "pipeline layout null push ranges rejected");
        p = pli;
        p.setLayoutCount = 9;
        VkDescriptorSetLayout nine[9] = {dsl, dsl, dsl, dsl, dsl,
                                         dsl, dsl, dsl, dsl};
        p.pSetLayouts = nine;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "pipeline layout >8 sets rejected");
        VkPushConstantRange bad_pc = pcr;
        bad_pc.stageFlags = 0;
        p = pli;
        p.pPushConstantRanges = &bad_pc;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "push range zero stage rejected");
        bad_pc = pcr;
        bad_pc.stageFlags = VK_SHADER_STAGE_GEOMETRY_BIT;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "push range geometry stage rejected");
        bad_pc = pcr;
        bad_pc.size = 0;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "push range zero size rejected");
        bad_pc = pcr;
        bad_pc.offset = 2;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "push range misaligned offset rejected");
        bad_pc = pcr;
        bad_pc.offset = 252;
        bad_pc.size = 8;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "push range beyond 256 bytes rejected");
        VkPushConstantRange overlap[2] = {pcr, pcr};
        overlap[1].offset = 4;
        p = pli;
        p.pushConstantRangeCount = 2;
        p.pPushConstantRanges = overlap;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "overlapping push ranges rejected");
        // Disjoint per-stage ranges (different offsets) are valid Vulkan.
        VkPushConstantRange disjoint[2] = {
            {VK_SHADER_STAGE_VERTEX_BIT, 0, 16},
            {VK_SHADER_STAGE_FRAGMENT_BIT, 16, 16}};
        p = pli;
        p.pushConstantRangeCount = 2;
        p.pPushConstantRanges = disjoint;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_SUCCESS,
                      "disjoint vertex/fragment push ranges accepted");
        if (l) {
            vkDestroyPipelineLayout(ctx.device, l, nullptr);
            l = VK_NULL_HANDLE;
        }
        // maxBoundDescriptorSets = 8: exactly eight empty set layouts are
        // accepted; nine are rejected above.
        VkDescriptorSetLayout eight_sets[8] = {dsl, dsl, dsl, dsl,
                                              dsl, dsl, dsl, dsl};
        p = pli;
        p.setLayoutCount = 8;
        p.pSetLayouts = eight_sets;
        p.pushConstantRangeCount = 0;
        p.pPushConstantRanges = nullptr;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_SUCCESS, "pipeline layout with 8 sets accepted");
        if (l) {
            vkDestroyPipelineLayout(ctx.device, l, nullptr);
            l = VK_NULL_HANDLE;
        }
        // A wider push range at a non-zero offset is valid layout state.
        VkPushConstantRange shifted{VK_SHADER_STAGE_VERTEX_BIT, 16, 32};
        p = pli;
        p.pushConstantRangeCount = 1;
        p.pPushConstantRanges = &shifted;
        EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &p, nullptr, &l),
                      VK_SUCCESS,
                      "non-zero-offset push constant range accepted");
        if (l) {
            vkDestroyPipelineLayout(ctx.device, l, nullptr);
            l = VK_NULL_HANDLE;
        }
    }
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 2;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &psz;
    EXPECT_RESULT(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &pool),
                  VK_SUCCESS, "valid descriptor pool created");
    {
        VkDescriptorPoolCreateInfo p = dpi;
        p.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        VkDescriptorPool bad = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorPool(ctx.device, &p, nullptr, &bad),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "descriptor pool bad sType rejected");
        p = dpi;
        p.flags = static_cast<VkDescriptorPoolCreateFlags>(0x100);
        EXPECT_RESULT(vkCreateDescriptorPool(ctx.device, &p, nullptr, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "descriptor pool unsupported flags rejected");
        p = dpi;
        p.maxSets = 0;
        EXPECT_RESULT(vkCreateDescriptorPool(ctx.device, &p, nullptr, &bad),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "descriptor pool maxSets=0 rejected");
        p = dpi;
        p.pPoolSizes = nullptr;
        EXPECT_RESULT(vkCreateDescriptorPool(ctx.device, &p, nullptr, &bad),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "descriptor pool null sizes rejected");
        VkDescriptorPoolSize bad_sz{VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1};
        p = dpi;
        p.pPoolSizes = &bad_sz;
        bad = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorPool(ctx.device, &p, nullptr, &bad),
                      VK_SUCCESS,
                      "descriptor pool storage texel buffer type accepted");
        if (bad) {
            vkDestroyDescriptorPool(ctx.device, bad, nullptr);
            bad = VK_NULL_HANDLE;
        }
        bad_sz.type = static_cast<VkDescriptorType>(0x7fffffff);
        p = dpi;
        p.pPoolSizes = &bad_sz;
        EXPECT_RESULT(vkCreateDescriptorPool(ctx.device, &p, nullptr, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "descriptor pool unsupported type rejected");
        bad_sz = psz;
        bad_sz.descriptorCount = 0;
        EXPECT_RESULT(vkCreateDescriptorPool(ctx.device, &p, nullptr, &bad),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "descriptor pool zero descriptorCount rejected");
    }
    // Allocate sets and exhaust the pool.
    VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = pool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &dsl;
    EXPECT_RESULT(vkAllocateDescriptorSets(ctx.device, &dai, &sets[0]),
                  VK_SUCCESS, "first descriptor set allocated");
    {
        VkDescriptorSetAllocateInfo bad = dai;
        bad.descriptorSetCount = 2;
        VkDescriptorSetLayout layouts[2] = {dsl, dsl};
        bad.pSetLayouts = layouts;
        EXPECT_RESULT(vkAllocateDescriptorSets(ctx.device, &bad, sets),
                      VK_ERROR_OUT_OF_POOL_MEMORY,
                      "descriptor pool exhaustion rejected");
        VkDescriptorSetVariableDescriptorCountAllocateInfo vd{};
        vd.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO;
        vd.descriptorSetCount = 1;
        uint32_t badcnt = 99;
        vd.pDescriptorCounts = &badcnt;
        VkDescriptorSetLayoutBinding vb = bind;
        vb.descriptorCount = 4;
        VkDescriptorBindingFlags vflag =
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo vbf{};
        vbf.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        vbf.bindingCount = 1;
        vbf.pBindingFlags = &vflag;
        VkDescriptorSetLayoutCreateInfo vsli{};
        vsli.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        vsli.bindingCount = 1;
        vsli.pBindings = &vb;
        vsli.pNext = &vbf;
        VkDescriptorSetLayout vdsl = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDescriptorSetLayout(ctx.device, &vsli, nullptr,
                                                  &vdsl),
                      VK_SUCCESS, "variable-count descriptor layout created");
        bad = dai;
        bad.pSetLayouts = &vdsl;
        bad.pNext = &vd;
        EXPECT_RESULT(vkAllocateDescriptorSets(ctx.device, &bad, &sets[1]),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "variable count outside bound rejected");
        if (vdsl)
            vkDestroyDescriptorSetLayout(ctx.device, vdsl, nullptr);
    }
    // Update negatives (void return, no crash; copy writes are rejected).
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 32;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        vkCreateBuffer(ctx.device, &bci, nullptr, &buf);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, buf, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        vkAllocateMemory(ctx.device, &mai, nullptr, &mem);
        vkBindBufferMemory(ctx.device, buf, mem, 0);
        VkDescriptorBufferInfo dbi{buf, 0, 32};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = sets[0];
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        // Copy descriptor set is unsupported and must be ignored loudly.
        VkCopyDescriptorSet cp{};
        cp.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        cp.srcSet = sets[0];
        cp.srcBinding = 0;
        cp.dstSet = sets[0];
        cp.dstBinding = 0;
        cp.descriptorCount = 1;
        vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &cp);
        // Malformed writes are rejected loudly.
        VkWriteDescriptorSet badw = w;
        badw.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        vkUpdateDescriptorSets(ctx.device, 1, &badw, 0, nullptr);
        badw = w;
        badw.pNext = reinterpret_cast<const void*>(&w);
        vkUpdateDescriptorSets(ctx.device, 1, &badw, 0, nullptr);
        badw = w;
        badw.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        vkUpdateDescriptorSets(ctx.device, 1, &badw, 0, nullptr);
        badw = w;
        badw.dstBinding = 9;
        vkUpdateDescriptorSets(ctx.device, 1, &badw, 0, nullptr);
        vkUpdateDescriptorSets(ctx.device, 1, nullptr, 0, nullptr);
        vkDestroyBuffer(ctx.device, buf, nullptr);
        vkFreeMemory(ctx.device, mem, nullptr);
    }
    vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    return true;
}

bool test_pipelines(Ctx& ctx) {
    VkShaderModule vs = load_shader(ctx, "depth_tri.vert.spv");
    VkShaderModule fs = load_shader(ctx, "depth_tri.frag.spv");
    VkShaderModule cs = load_shader(ctx, "vecadd.spv");
    if (!vs || !fs || !cs) return false;
    VkDescriptorSetLayoutBinding bind{0,
                                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                      1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutBinding cbind[3] = {bind, bind, bind};
    cbind[1].binding = 1;
    cbind[2].binding = 2;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 3;
    sli.pBindings = cbind;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr, &dsl);
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout clayout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(ctx.device, &pli, nullptr, &clayout);
    // Compute pipeline baseline and negatives.
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = cs;
    cpi.stage.pName = "main";
    cpi.layout = clayout;
    VkPipeline pipe = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                           &cpi, nullptr, &pipe),
                  VK_SUCCESS, "valid compute pipeline created");
    if (pipe) {
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        pipe = VK_NULL_HANDLE;
    }
    {
        VkComputePipelineCreateInfo c = cpi;
        c.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "compute pipeline bad sType rejected");
        c = cpi;
        c.flags = VK_PIPELINE_CREATE_ALLOW_DERIVATIVES_BIT;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_SUCCESS,
                      "compute pipeline ALLOW_DERIVATIVES_BIT accepted");
        if (pipe) {
            vkDestroyPipeline(ctx.device, pipe, nullptr);
            pipe = VK_NULL_HANDLE;
        }
        c = cpi;
        c.flags = VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "compute pipeline DISABLE_OPTIMIZATION rejected");
        c = cpi;
        c.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
        c.basePipelineHandle = VK_NULL_HANDLE;
        c.basePipelineIndex = -1;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "compute derivative without base rejected");
        c = cpi;
        c.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
        c.basePipelineHandle = reinterpret_cast<VkPipeline>(cs);
        c.basePipelineIndex = -1;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "compute derivative invalid base handle rejected");
        // Valid derivative handle is accepted as a bounded no-op hint.
        VkPipeline base_pipe = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &cpi, nullptr, &base_pipe),
                      VK_SUCCESS, "compute derivative base created");
        if (base_pipe) {
            c = cpi;
            c.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
            c.basePipelineHandle = base_pipe;
            c.basePipelineIndex = -1;
            EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                   &c, nullptr, &pipe),
                          VK_SUCCESS,
                          "compute derivative with valid base accepted");
            if (pipe) {
                vkDestroyPipeline(ctx.device, pipe, nullptr);
                pipe = VK_NULL_HANDLE;
            }
            vkDestroyPipeline(ctx.device, base_pipe, nullptr);
        }
        c = cpi;
        c.flags = VK_PIPELINE_CREATE_ALLOW_DERIVATIVES_BIT;
        VkPipeline derivative = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &derivative),
                      VK_SUCCESS,
                      "compute ALLOW_DERIVATIVES flag accepted");
        if (derivative) vkDestroyPipeline(ctx.device, derivative, nullptr);
        c = cpi;
        c.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
        c.basePipelineIndex = 1;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "invalid derivative base index rejected");
        c = cpi;
        c.pNext = reinterpret_cast<const void*>(&cpi);
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "compute pipeline unknown pNext rejected");
        c = cpi;
        c.stage.flags = 1;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "compute shader stage flags rejected");
        // Core 1.3 pipeline creation feedback pNext: host measured creation
        // and compute-stage durations with the VALID flag only (no cache-hit
        // or base-pipeline acceleration bits are claimed).
        const uint64_t kUnsetDuration = ~uint64_t{0};
        VkPipelineCreationFeedback fb{};
        VkPipelineCreationFeedback sfb{};
        fb.flags = 0xFFFFFFFFu;
        fb.duration = kUnsetDuration;
        sfb.flags = 0xFFFFFFFFu;
        sfb.duration = kUnsetDuration;
        VkPipelineCreationFeedbackCreateInfo fbci{};
        fbci.sType =
            VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO;
        fbci.pPipelineCreationFeedback = &fb;
        fbci.pipelineStageCreationFeedbackCount = 1;
        fbci.pPipelineStageCreationFeedbacks = &sfb;
        c = cpi;
        c.pNext = &fbci;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_SUCCESS,
                      "compute pipeline creation feedback pNext accepted");
        EXPECT(fb.flags == VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                   fb.duration != kUnsetDuration &&
                   sfb.flags ==
                       VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                   sfb.duration != kUnsetDuration,
               "compute creation feedback reports VALID measured durations");
        if (pipe) {
            vkDestroyPipeline(ctx.device, pipe, nullptr);
            pipe = VK_NULL_HANDLE;
        }
        // Zero stage feedback count is valid with a null stage array and
        // still reports the pipeline-level VALID duration.
        fb.flags = 0xFFFFFFFFu;
        fb.duration = kUnsetDuration;
        VkPipelineCreationFeedbackCreateInfo fbci_zero = fbci;
        fbci_zero.pipelineStageCreationFeedbackCount = 0;
        fbci_zero.pPipelineStageCreationFeedbacks = nullptr;
        c = cpi;
        c.pNext = &fbci_zero;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_SUCCESS,
                      "compute feedback zero stage count accepted");
        EXPECT(fb.flags == VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                   fb.duration != kUnsetDuration,
               "compute feedback zero stage count reports valid pipeline "
               "duration");
        if (pipe) {
            vkDestroyPipeline(ctx.device, pipe, nullptr);
            pipe = VK_NULL_HANDLE;
        }
        VkPipelineCreationFeedbackCreateInfo badfb = fbci;
        badfb.pPipelineCreationFeedback = nullptr;
        c = cpi;
        c.pNext = &badfb;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "compute feedback null pipeline pointer rejected");
        badfb = fbci;
        badfb.pipelineStageCreationFeedbackCount = 2;
        c = cpi;
        c.pNext = &badfb;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "compute feedback excessive stage count rejected");
        badfb = fbci;
        badfb.pPipelineStageCreationFeedbacks = nullptr;
        c = cpi;
        c.pNext = &badfb;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "compute feedback null stage array rejected");
        VkPipelineCreationFeedbackCreateInfo fbci2 = fbci;
        fbci.pNext = &fbci2;
        c = cpi;
        c.pNext = &fbci;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "compute duplicate feedback pNext rejected");
        fbci.pNext = nullptr;
        c = cpi;
        c.stage.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "compute stage bad sType rejected");
        c = cpi;
        c.stage.pNext = reinterpret_cast<const void*>(&cpi);
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "compute stage pNext rejected");
        c = cpi;
        c.stage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "compute pipeline non-compute stage rejected");
        c = cpi;
        c.layout = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "compute pipeline null layout rejected");
        c = cpi;
        c.stage.pName = "";
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "compute pipeline empty entry point rejected");
        VkSpecializationInfo spec{};
        spec.mapEntryCount = 1;
        c = cpi;
        c.stage.pSpecializationInfo = &spec;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &c, nullptr, &pipe),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "compute pipeline specialization rejected");

        // VK_EXT_shader_module_identifier pipeline stage validation.  The
        // bounded ICD has no serialized pipeline cache, so a valid identifier
        // stage with FAIL_ON_PIPELINE_COMPILE_REQUIRED honestly reports
        // VK_PIPELINE_COMPILE_REQUIRED and creates no pipeline; malformed
        // identifier chains are rejected loudly.
        VkShaderModuleIdentifierEXT mid{};
        mid.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
        vkGetShaderModuleIdentifierEXT(ctx.device, cs, &mid);
        EXPECT(mid.identifierSize > 0 &&
                   mid.identifierSize <=
                       VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT,
               "validation-matrix shader identifier populated");
        VkPipelineShaderStageModuleIdentifierCreateInfoEXT sid{};
        sid.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT;
        sid.identifierSize = mid.identifierSize;
        sid.pIdentifier = mid.identifier;
        VkComputePipelineCreateInfo idc = cpi;
        idc.stage.module = VK_NULL_HANDLE;
        idc.stage.pNext = &sid;
        idc.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        pipe = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &idc, nullptr, &pipe),
                      VK_PIPELINE_COMPILE_REQUIRED,
                      "valid identifier pipeline returns compile required");
        EXPECT(pipe == VK_NULL_HANDLE,
               "compile-required identifier pipeline leaves null output");
        idc.flags = 0;
        pipe = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &idc, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "identifier pipeline without compile-required flag "
                      "rejected");
        EXPECT(pipe == VK_NULL_HANDLE,
               "rejected identifier pipeline leaves null output");
        idc.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        sid.identifierSize = VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT + 1;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &idc, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "oversized identifier rejected");
        sid.identifierSize = mid.identifierSize;
        sid.pIdentifier = nullptr;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &idc, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "null identifier pointer rejected");
        sid.pIdentifier = mid.identifier;
        idc.stage.module = cs;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &idc, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "identifier with non-null module rejected");
        idc.stage.module = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo embedded_smci{};
        embedded_smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        embedded_smci.codeSize = 4;
        const uint32_t dummy_word = 0;
        embedded_smci.pCode = &dummy_word;
        sid.pNext = &embedded_smci;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &idc, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "identifier with VkShaderModuleCreateInfo rejected");
        sid.pNext = nullptr;
        VkPipelineShaderStageModuleIdentifierCreateInfoEXT sid2 = sid;
        sid.pNext = &sid2;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &idc, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate identifier pNext rejected");
        sid.pNext = nullptr;
        VkBaseInStructure unknown_chain{};
        unknown_chain.sType = static_cast<VkStructureType>(0x7fff0101);
        sid.pNext = &unknown_chain;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &idc, nullptr, &pipe),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown pNext alongside identifier rejected");
        sid.pNext = nullptr;
        // A zero-size identifier structure is a legal no-op and must not
        // affect ordinary shader-module pipeline creation.
        VkPipelineShaderStageModuleIdentifierCreateInfoEXT zero_id{};
        zero_id.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT;
        zero_id.identifierSize = 0;
        zero_id.pIdentifier = nullptr;
        VkComputePipelineCreateInfo zc = cpi;
        zc.stage.pNext = &zero_id;
        pipe = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &zc, nullptr, &pipe),
                      VK_SUCCESS,
                      "zero-size identifier struct leaves normal module "
                      "pipeline creation intact");
        if (pipe) {
            vkDestroyPipeline(ctx.device, pipe, nullptr);
            pipe = VK_NULL_HANDLE;
        }
        // Feature/extension gating for identifier pipeline stages.
        float gprio = 1.0f;
        VkDeviceQueueCreateInfo gqci{};
        gqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        gqci.queueFamilyIndex = 0;
        gqci.queueCount = 1;
        gqci.pQueuePriorities = &gprio;
        const char* ext_only[] = {"VK_EXT_shader_module_identifier"};
        VkPhysicalDevicePipelineCreationCacheControlFeatures local_pccc{};
        local_pccc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES;
        local_pccc.pipelineCreationCacheControl = VK_TRUE;
        VkDeviceCreateInfo edci{};
        edci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        edci.queueCreateInfoCount = 1;
        edci.pQueueCreateInfos = &gqci;
        edci.pNext = &local_pccc;
        edci.enabledExtensionCount = 1;
        edci.ppEnabledExtensionNames = ext_only;
        VkDevice ext_dev = VK_NULL_HANDLE;
        if (vkCreateDevice(ctx.phys, &edci, nullptr, &ext_dev) ==
                VK_SUCCESS &&
            ext_dev) {
            pipe = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateComputePipelines(ext_dev, VK_NULL_HANDLE, 1,
                                                   &idc, nullptr, &pipe),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "identifier stage requires shaderModuleIdentifier "
                          "feature");
            vkDestroyDevice(ext_dev, nullptr);
        }
        VkDeviceCreateInfo ndci = edci;
        ndci.enabledExtensionCount = 0;
        ndci.ppEnabledExtensionNames = nullptr;
        VkDevice noext_dev = VK_NULL_HANDLE;
        if (vkCreateDevice(ctx.phys, &ndci, nullptr, &noext_dev) ==
                VK_SUCCESS &&
            noext_dev) {
            pipe = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateComputePipelines(noext_dev, VK_NULL_HANDLE,
                                                   1, &idc, nullptr, &pipe),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "identifier stage requires shader-module-identifier "
                          "extension");
            vkDestroyDevice(noext_dev, nullptr);
        }
        // Valid pSpecializationInfo is permitted alongside an identifier.
        VkSpecializationMapEntry spec_entry{0u, 0u, 4u};
        uint32_t spec_data = 1;
        VkSpecializationInfo id_spec{1u, &spec_entry, sizeof spec_data,
                                     &spec_data};
        VkComputePipelineCreateInfo spc = idc;
        spc.stage.pSpecializationInfo = &id_spec;
        pipe = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &spc, nullptr, &pipe),
                      VK_PIPELINE_COMPILE_REQUIRED,
                      "identifier stage allows specialization info and "
                      "returns compile required");
    }
    // Graphics pipeline baseline and negatives.
    VkPipelineLayoutCreateInfo gpli{};
    gpli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout glayout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(ctx.device, &gpli, nullptr, &glayout);
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkVertexInputBindingDescription vbind{0, 24,
                                          VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattr[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12}};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &vbind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = vattr;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, 8, 4, 0, 1};
    VkRect2D sc{{0, 0}, {8, 4}};
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = 1;
    pri.pColorAttachmentFormats = &color_fmt;
    VkGraphicsPipelineCreateInfo gpi{};
    gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpi.pNext = &pri;
    gpi.stageCount = 2;
    gpi.pStages = stages;
    gpi.pVertexInputState = &vis;
    gpi.pInputAssemblyState = &ias;
    gpi.pViewportState = &vps;
    gpi.pRasterizationState = &rs;
    gpi.pMultisampleState = &ms;
    gpi.pColorBlendState = &cbs;
    gpi.layout = glayout;
    VkPipeline gpipe = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                            &gpi, nullptr, &gpipe),
                  VK_SUCCESS, "valid graphics pipeline created");
    if (gpipe) {
        vkDestroyPipeline(ctx.device, gpipe, nullptr);
        gpipe = VK_NULL_HANDLE;
    }
    {
        // Graphics-stage identifier-only pipeline: valid stage with the
        // compile-required flag reports compile required; a non-null module
        // or missing flag is rejected loudly.
        VkShaderModuleIdentifierEXT vsid{};
        vsid.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
        vkGetShaderModuleIdentifierEXT(ctx.device, vs, &vsid);
        VkPipelineShaderStageModuleIdentifierCreateInfoEXT gsid{};
        gsid.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT;
        gsid.identifierSize = vsid.identifierSize;
        gsid.pIdentifier = vsid.identifier;
        VkPipelineShaderStageCreateInfo id_stage{};
        id_stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        id_stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        id_stage.module = VK_NULL_HANDLE;
        id_stage.pName = "main";
        id_stage.pNext = &gsid;
        VkGraphicsPipelineCreateInfo gid = gpi;
        gid.stageCount = 1;
        gid.pStages = &id_stage;
        gid.flags =
            VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        gpipe = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &gid, nullptr, &gpipe),
                      VK_PIPELINE_COMPILE_REQUIRED,
                      "graphics identifier pipeline returns compile required");
        EXPECT(gpipe == VK_NULL_HANDLE,
               "compile-required graphics identifier pipeline leaves null "
               "output");
        gid.flags = 0;
        EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &gid, nullptr, &gpipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "graphics identifier pipeline without flag rejected");
        gid.flags =
            VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        id_stage.module = vs;
        EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &gid, nullptr, &gpipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "graphics identifier pipeline with module rejected");
    }
    // Bounded render-pass attachment breadth: zero-attachment/zero-colour
    // passes, depth-only/stencil-only formats, VK_ATTACHMENT_UNUSED colour
    // slots and omitted pColorBlendState; invalid mixes/aliases stay loud.
    {
        VkAttachmentReference unused_depth{VK_ATTACHMENT_UNUSED,
                                           VK_IMAGE_LAYOUT_GENERAL};
        VkSubpassDescription zero_sub{};
        zero_sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        zero_sub.colorAttachmentCount = 0;
        zero_sub.pDepthStencilAttachment = &unused_depth;
        VkRenderPassCreateInfo zero_rpi{};
        zero_rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        zero_rpi.attachmentCount = 0;
        zero_rpi.pAttachments = nullptr;
        zero_rpi.subpassCount = 1;
        zero_rpi.pSubpasses = &zero_sub;
        VkRenderPass zero_rp = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass(ctx.device, &zero_rpi, nullptr,
                                         &zero_rp),
                      VK_SUCCESS,
                      "zero-attachment render pass accepted");
        VkAttachmentReference2 unused_depth2{
            VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, nullptr,
            VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_GENERAL, 0};
        VkSubpassDescription2 zero_sub2{};
        zero_sub2.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
        zero_sub2.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        zero_sub2.pDepthStencilAttachment = &unused_depth2;
        VkRenderPassCreateInfo2 zero_rpi2{};
        zero_rpi2.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
        zero_rpi2.attachmentCount = 0;
        zero_rpi2.pAttachments = nullptr;
        zero_rpi2.subpassCount = 1;
        zero_rpi2.pSubpasses = &zero_sub2;
        VkRenderPass zero_rp2 = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass2(ctx.device, &zero_rpi2, nullptr,
                                          &zero_rp2),
                      VK_SUCCESS,
                      "zero-attachment render pass 2 accepted");
        if (zero_rp) {
            VkFramebufferCreateInfo fbi{};
            fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbi.renderPass = zero_rp;
            fbi.attachmentCount = 0;
            fbi.pAttachments = nullptr;
            fbi.width = 8;
            fbi.height = 4;
            fbi.layers = 1;
            VkFramebuffer zero_fb = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateFramebuffer(ctx.device, &fbi, nullptr,
                                              &zero_fb),
                          VK_SUCCESS,
                          "zero-attachment framebuffer accepted");
            if (zero_fb)
                vkDestroyFramebuffer(ctx.device, zero_fb, nullptr);
            VkFramebuffer bad_fb = VK_NULL_HANDLE;
            VkImageView one_view = reinterpret_cast<VkImageView>(0x1);
            fbi.attachmentCount = 1;
            fbi.pAttachments = &one_view;
            EXPECT_RESULT(vkCreateFramebuffer(ctx.device, &fbi, nullptr,
                                              &bad_fb),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "zero-attachment framebuffer rejects extra views");
        }
        // Depth-only/stencil-only attachment passes (X8_D24 and S8 are the
        // CTS simple.depth/simple.stencil formats; combined formats remain).
        const VkFormat depth_fmts[] = {
            VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT,
            VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_X8_D24_UNORM_PACK32,
            VK_FORMAT_S8_UINT};
        for (VkFormat fmt : depth_fmts) {
            const bool has_st = fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
                                fmt == VK_FORMAT_D32_SFLOAT_S8_UINT ||
                                fmt == VK_FORMAT_S8_UINT;
            VkAttachmentDescription att{};
            att.format = fmt;
            att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.stencilLoadOp = has_st ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                       : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.stencilStoreOp = has_st
                                     ? VK_ATTACHMENT_STORE_OP_STORE
                                     : VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att.finalLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            VkAttachmentReference dref{
                0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription dsub{};
            dsub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            dsub.colorAttachmentCount = 0;
            dsub.pDepthStencilAttachment = &dref;
            VkRenderPassCreateInfo drpi{};
            drpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            drpi.attachmentCount = 1;
            drpi.pAttachments = &att;
            drpi.subpassCount = 1;
            drpi.pSubpasses = &dsub;
            VkRenderPass drp = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateRenderPass(ctx.device, &drpi, nullptr,
                                             &drp),
                          VK_SUCCESS,
                          "zero-colour depth/stencil-only render pass "
                          "accepted");
            if (drp) vkDestroyRenderPass(ctx.device, drp, nullptr);
        }
        {
            // Depth/stencil images support bounded aspect-aware transfer
            // usage; wrong image-view aspects and D16 stay rejected.
            VkImageCreateInfo di{};
            di.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            di.imageType = VK_IMAGE_TYPE_2D;
            di.extent = {8, 4, 1};
            di.mipLevels = 1;
            di.arrayLayers = 1;
            di.samples = VK_SAMPLE_COUNT_1_BIT;
            di.tiling = VK_IMAGE_TILING_LINEAR;
            di.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            di.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            di.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            for (VkFormat fmt : {VK_FORMAT_X8_D24_UNORM_PACK32,
                                 VK_FORMAT_S8_UINT,
                                 VK_FORMAT_D24_UNORM_S8_UINT}) {
                di.format = fmt;
                VkImage img = VK_NULL_HANDLE;
                EXPECT_RESULT(vkCreateImage(ctx.device, &di, nullptr, &img),
                              VK_SUCCESS,
                              "depth/stencil +/- transfer usage accepted");
                if (img) {
                    VkImageViewCreateInfo vci{};
                    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                    vci.image = img;
                    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    vci.format = fmt;
                    VkImageAspectFlags aspect =
                        VK_IMAGE_ASPECT_DEPTH_BIT;
                    if (fmt == VK_FORMAT_S8_UINT)
                        aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
                    else if (fmt != VK_FORMAT_X8_D24_UNORM_PACK32)
                        aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
                    vci.subresourceRange = {aspect, 0, 1, 0, 1};
                    VkImageView view = VK_NULL_HANDLE;
                    EXPECT_RESULT(vkCreateImageView(ctx.device, &vci, nullptr,
                                                    &view),
                                  VK_SUCCESS,
                                  "valid depth/stencil image view aspect");
                    if (view) vkDestroyImageView(ctx.device, view, nullptr);
                    VkImageViewCreateInfo bad_vci = vci;
                    bad_vci.subresourceRange.aspectMask =
                        VK_IMAGE_ASPECT_COLOR_BIT;
                    VkImageView bad_view = VK_NULL_HANDLE;
                    EXPECT_RESULT(vkCreateImageView(ctx.device, &bad_vci,
                                                    nullptr, &bad_view),
                                  VK_ERROR_FEATURE_NOT_PRESENT,
                                  "invalid depth/stencil view aspect "
                                  "rejected");
                    if (bad_view)
                        vkDestroyImageView(ctx.device, bad_view, nullptr);
                    vkDestroyImage(ctx.device, img, nullptr);
                }
            }
            di.format = VK_FORMAT_D16_UNORM;
            VkImage d16 = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImage(ctx.device, &di, nullptr, &d16),
                          VK_SUCCESS,
                          "D16 depth attachment image creation accepted");
            if (d16) vkDestroyImage(ctx.device, d16, nullptr);
        }
        {
            // VK_ATTACHMENT_UNUSED colour reference accepted; mixed used/
            // unused slots and out-of-range attachment indices rejected.
            VkAttachmentDescription ca{};
            ca.format = VK_FORMAT_R8G8B8A8_UNORM;
            ca.samples = VK_SAMPLE_COUNT_1_BIT;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            ca.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            ca.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            VkAttachmentReference used_color{
                0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkAttachmentReference unused_color{
                VK_ATTACHMENT_UNUSED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription usub{};
            usub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            usub.colorAttachmentCount = 1;
            usub.pColorAttachments = &used_color;
            VkSubpassDescription usub_unused = usub;
            usub_unused.pColorAttachments = &unused_color;
            VkSubpassDescription usubs[2] = {usub, usub_unused};
            VkRenderPassCreateInfo urpi{};
            urpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            urpi.attachmentCount = 1;
            urpi.pAttachments = &ca;
            urpi.subpassCount = 2;
            urpi.pSubpasses = usubs;
            VkRenderPass urp = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateRenderPass(ctx.device, &urpi, nullptr,
                                             &urp),
                          VK_SUCCESS,
                          "VK_ATTACHMENT_UNUSED colour reference accepted");
            if (urp) {
                VkGraphicsPipelineCreateInfo upi = gpi;
                upi.pNext = nullptr;
                upi.renderPass = urp;
                upi.subpass = 1;
                upi.pColorBlendState = nullptr;
                VkPipeline up = VK_NULL_HANDLE;
                EXPECT_RESULT(vkCreateGraphicsPipelines(
                                  ctx.device, VK_NULL_HANDLE, 1, &upi,
                                  nullptr, &up),
                              VK_SUCCESS,
                              "pipeline may omit colour blend state when the "
                              "subpass colour slot is unused");
                if (up) vkDestroyPipeline(ctx.device, up, nullptr);
                VkPipelineColorBlendStateCreateInfo bad_cbs = cbs;
                bad_cbs.attachmentCount = 2;
                VkPipelineColorBlendAttachmentState two_cba[2] = {cba, cba};
                bad_cbs.pAttachments = two_cba;
                upi.pColorBlendState = &bad_cbs;
                VkPipeline bad = VK_NULL_HANDLE;
                EXPECT_RESULT(vkCreateGraphicsPipelines(
                                  ctx.device, VK_NULL_HANDLE, 1, &upi,
                                  nullptr, &bad),
                              VK_ERROR_FEATURE_NOT_PRESENT,
                              "unused colour slot still rejects mismatched "
                              "blend attachmentCount");
                if (bad) vkDestroyPipeline(ctx.device, bad, nullptr);
                vkDestroyRenderPass(ctx.device, urp, nullptr);
            }
            VkAttachmentReference mixed_refs[2] = {
                {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                {VK_ATTACHMENT_UNUSED,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
            VkSubpassDescription msub = usub;
            msub.colorAttachmentCount = 2;
            msub.pColorAttachments = mixed_refs;
            VkRenderPassCreateInfo mrpi{};
            mrpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            mrpi.attachmentCount = 1;
            mrpi.pAttachments = &ca;
            mrpi.subpassCount = 1;
            mrpi.pSubpasses = &msub;
            VkRenderPass mrp = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateRenderPass(ctx.device, &mrpi, nullptr,
                                             &mrp),
                          VK_SUCCESS,
                          "mixed used/unused colour slots accepted");
            if (mrp) vkDestroyRenderPass(ctx.device, mrp, nullptr);
            VkAttachmentReference oob{
                1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription osub = usub;
            osub.pColorAttachments = &oob;
            VkRenderPassCreateInfo orpi{};
            orpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            orpi.attachmentCount = 1;
            orpi.pAttachments = &ca;
            orpi.subpassCount = 1;
            orpi.pSubpasses = &osub;
            VkRenderPass orp = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateRenderPass(ctx.device, &orpi, nullptr,
                                             &orp),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "out-of-range colour attachment rejected");
            if (orp) vkDestroyRenderPass(ctx.device, orp, nullptr);
            VkAttachmentDescription d16 = ca;
            d16.format = VK_FORMAT_D16_UNORM;
            d16.finalLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            VkAttachmentReference dref0{
                0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            VkSubpassDescription d16sub{};
            d16sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            d16sub.pDepthStencilAttachment = &dref0;
            VkRenderPassCreateInfo d16rpi{};
            d16rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            d16rpi.attachmentCount = 1;
            d16rpi.pAttachments = &d16;
            d16rpi.subpassCount = 1;
            d16rpi.pSubpasses = &d16sub;
            VkRenderPass d16rp = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateRenderPass(ctx.device, &d16rpi, nullptr,
                                             &d16rp),
                          VK_SUCCESS,
                          "D16 render-pass depth attachment accepted");
            if (d16rp) vkDestroyRenderPass(ctx.device, d16rp, nullptr);
        }
        if (zero_rp2) vkDestroyRenderPass(ctx.device, zero_rp2, nullptr);
        if (zero_rp) vkDestroyRenderPass(ctx.device, zero_rp, nullptr);
    }
    {
        VkFormat bgra_fmt = VK_FORMAT_B8G8R8A8_UNORM;
        VkPipelineRenderingCreateInfo bpri = pri;
        bpri.pColorAttachmentFormats = &bgra_fmt;
        VkGraphicsPipelineCreateInfo bgpi = gpi;
        bgpi.pNext = &bpri;
        EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &bgpi, nullptr, &gpipe),
                      VK_SUCCESS, "BGRA8 alias colour attachment pipeline "
                                  "accepted");
        if (gpipe) {
            vkDestroyPipeline(ctx.device, gpipe, nullptr);
            gpipe = VK_NULL_HANDLE;
        }
        VkFormat bgra_srgb = VK_FORMAT_B8G8R8A8_SRGB;
        bpri.pColorAttachmentFormats = &bgra_srgb;
        EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &bgpi, nullptr, &gpipe),
                      VK_SUCCESS,
                      "mandatory BGRA8_SRGB colour attachment pipeline accepted");
        if (gpipe) {
            vkDestroyPipeline(ctx.device, gpipe, nullptr);
            gpipe = VK_NULL_HANDLE;
        }
    }
    auto expect_gfx_reject = [&](VkGraphicsPipelineCreateInfo& c,
                                 VkResult want, const char* msg) {
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &c, nullptr, &p),
                      want, msg);
        EXPECT(p == VK_NULL_HANDLE, "rejected graphics pipeline is null");
    };
    {
        // Fragment output interface validation against dynamic-rendering and
        // render-pass colour attachment formats: scalar numeric type and
        // component coverage.  Extra shader output components are allowed;
        // missing attachment component words are rejected loudly.
        VkShaderModule fs_scalar =
            load_shader(ctx, "frag_out_scalar.frag.spv");
        VkShaderModule fs_vec2 = load_shader(ctx, "frag_out_vec2.frag.spv");
        VkShaderModule fs_vec3 = load_shader(ctx, "frag_out_vec3.frag.spv");
        VkShaderModule fs_pack = load_shader(ctx, "frag_out_pack.frag.spv");
        VkShaderModule fs_pack_u =
            load_shader(ctx, "frag_out_pack_u.frag.spv");
        VkShaderModule fs_partial =
            load_shader(ctx, "frag_out_partial.frag.spv");
        EXPECT(fs_scalar && fs_vec2 && fs_vec3 && fs_pack && fs_pack_u &&
                   fs_partial,
               "fragment output validation shaders loaded");
        auto check_dynamic = [&](VkShaderModule mod,
                                 std::initializer_list<VkFormat> fmts,
                                 VkResult want, const char* msg) {
            std::vector<VkFormat> formats(fmts);
            VkPipelineRenderingCreateInfo rci = pri;
            rci.colorAttachmentCount =
                static_cast<uint32_t>(formats.size());
            rci.pColorAttachmentFormats = formats.data();
            VkPipelineColorBlendAttachmentState bas[4]{};
            for (auto& ba : bas) ba.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cbs2 = cbs;
            cbs2.attachmentCount = static_cast<uint32_t>(formats.size());
            cbs2.pAttachments = bas;
            stages[1].module = mod;
            VkGraphicsPipelineCreateInfo c = gpi;
            c.pNext = &rci;
            c.pStages = stages;
            c.pColorBlendState = &cbs2;
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device,
                                                    VK_NULL_HANDLE, 1, &c,
                                                    nullptr, &p),
                          want, msg);
            if (want != VK_SUCCESS)
                EXPECT(p == VK_NULL_HANDLE,
                       "rejected fragment output pipeline is null");
            if (p) vkDestroyPipeline(ctx.device, p, nullptr);
            stages[1].module = fs;
        };
        check_dynamic(fs_scalar, {VK_FORMAT_R8_UNORM}, VK_SUCCESS,
                      "scalar float output covers R8_UNORM attachment");
        check_dynamic(fs_scalar, {VK_FORMAT_R32_SFLOAT}, VK_SUCCESS,
                      "scalar float output covers R32_SFLOAT attachment");
        check_dynamic(fs_vec2, {VK_FORMAT_R8G8_UNORM}, VK_SUCCESS,
                      "vec2 float output covers R8G8_UNORM attachment");
        check_dynamic(fs_vec2, {VK_FORMAT_R8_UNORM}, VK_SUCCESS,
                      "extra shader output component is discarded");
        check_dynamic(fs_vec3, {VK_FORMAT_R8G8_UNORM}, VK_SUCCESS,
                      "vec3 output with two-component attachment accepted");
        check_dynamic(fs_pack,
                      {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8_UNORM},
                      VK_SUCCESS,
                      "Component-packed outputs match RGBA8 (two attachments)");
        check_dynamic(fs_pack_u, {VK_FORMAT_R32G32B32A32_UINT}, VK_SUCCESS,
                      "unsigned Component-packed output matches UINT format");
        check_dynamic(fs_partial, {VK_FORMAT_R8G8_UNORM}, VK_SUCCESS,
                      "partial Component packing covers R8G8_UNORM");
        check_dynamic(fs_scalar, {VK_FORMAT_R8G8_UNORM}, VK_SUCCESS,
                      "scalar float output leaves missing G deterministic on "
                      "R8G8_UNORM");
        check_dynamic(fs_scalar, {VK_FORMAT_R8G8B8A8_UNORM}, VK_SUCCESS,
                      "scalar float output leaves missing GBA deterministic "
                      "on RGBA8");
        check_dynamic(fs_scalar, {VK_FORMAT_R32_UINT},
                      VK_ERROR_INITIALIZATION_FAILED,
                      "float output to UINT attachment rejected");
        check_dynamic(fs_vec3, {VK_FORMAT_R8G8B8A8_UNORM}, VK_SUCCESS,
                      "vec3 float output leaves missing A deterministic on "
                      "RGBA8");
        check_dynamic(fs_partial, {VK_FORMAT_R8G8B8A8_UNORM}, VK_SUCCESS,
                      "partial Component packing leaves B/A deterministic on "
                      "RGBA8");
        check_dynamic(fs_pack,
                      {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM},
                      VK_SUCCESS,
                      "packed location 1 vec2 leaves B/A deterministic on "
                      "RGBA8");
        check_dynamic(fs_partial, {VK_FORMAT_R8_UNORM},
                      VK_ERROR_INITIALIZATION_FAILED,
                      "Component 1 output on one-component R8 attachment "
                      "rejected");
        check_dynamic(fs_pack, {VK_FORMAT_R8_UNORM},
                      VK_ERROR_INITIALIZATION_FAILED,
                      "Component-packed output with Component 2/3 on R8 "
                      "attachment rejected");
        check_dynamic(fs_pack, {VK_FORMAT_R8G8_UNORM},
                      VK_ERROR_INITIALIZATION_FAILED,
                      "Component 3 output on R8G8 attachment rejected");
        check_dynamic(
            fs_pack,
            {VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_UINT},
            VK_ERROR_INITIALIZATION_FAILED,
            "float Component-packed outputs to UINT attachments rejected");
        check_dynamic(
            fs_pack_u, {VK_FORMAT_R32G32B32A32_SINT},
            VK_ERROR_INITIALIZATION_FAILED,
            "uint output to SINT attachment rejected");
        check_dynamic(
            fs_pack_u, {VK_FORMAT_R8G8B8A8_UNORM},
            VK_ERROR_INITIALIZATION_FAILED,
            "uint output to normalized float attachment rejected");

        auto make_simple_rp = [&](VkFormat fmt) {
            VkAttachmentDescription att{};
            att.format = fmt;
            att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att.finalLayout =
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            VkAttachmentReference ref{
                0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.colorAttachmentCount = 1;
            sub.pColorAttachments = &ref;
            VkRenderPassCreateInfo rpi{};
            rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
            rpi.attachmentCount = 1;
            rpi.pAttachments = &att;
            rpi.subpassCount = 1;
            rpi.pSubpasses = &sub;
            VkRenderPass rp = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp),
                          VK_SUCCESS, "fragment output validation render pass");
            return rp;
        };
        auto check_renderpass = [&](VkShaderModule mod, VkFormat fmt,
                                    VkResult want, const char* msg) {
            VkRenderPass rp = make_simple_rp(fmt);
            if (!rp) return;
            stages[1].module = mod;
            VkGraphicsPipelineCreateInfo c = gpi;
            c.pNext = nullptr;
            c.pStages = stages;
            c.renderPass = rp;
            c.subpass = 0;
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device,
                                                    VK_NULL_HANDLE, 1, &c,
                                                    nullptr, &p),
                          want, msg);
            if (want != VK_SUCCESS)
                EXPECT(p == VK_NULL_HANDLE,
                       "rejected render-pass output pipeline is null");
            if (p) vkDestroyPipeline(ctx.device, p, nullptr);
            stages[1].module = fs;
            vkDestroyRenderPass(ctx.device, rp, nullptr);
        };
        check_renderpass(fs_scalar, VK_FORMAT_R8_UNORM, VK_SUCCESS,
                         "render-pass R8_UNORM accepts scalar output");
        check_renderpass(fs_scalar, VK_FORMAT_R8G8B8A8_UNORM, VK_SUCCESS,
                         "render-pass RGBA8 accepts scalar output with "
                         "deterministic missing components");
        check_renderpass(fs_partial, VK_FORMAT_R8_UNORM,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "render-pass R8 rejects Component 1 output");
        check_renderpass(fs_pack, VK_FORMAT_R8G8B8A8_UNORM, VK_SUCCESS,
                         "render-pass RGBA8 accepts Component-packed output");
        check_renderpass(fs_pack_u, VK_FORMAT_R32G32B32A32_UINT, VK_SUCCESS,
                         "render-pass UINT format accepts uint output");
        check_renderpass(fs_pack_u, VK_FORMAT_R32G32B32A32_SINT,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "render-pass SINT format rejects uint output");

        if (fs_scalar) vkDestroyShaderModule(ctx.device, fs_scalar, nullptr);
        if (fs_vec2) vkDestroyShaderModule(ctx.device, fs_vec2, nullptr);
        if (fs_vec3) vkDestroyShaderModule(ctx.device, fs_vec3, nullptr);
        if (fs_pack) vkDestroyShaderModule(ctx.device, fs_pack, nullptr);
        if (fs_pack_u) vkDestroyShaderModule(ctx.device, fs_pack_u, nullptr);
        if (fs_partial) vkDestroyShaderModule(ctx.device, fs_partial, nullptr);
    }
    {
        VkGraphicsPipelineCreateInfo c = gpi;
        c.flags = VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "graphics pipeline flags rejected");
        c = gpi;
        c.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
        c.basePipelineIndex = 5;
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "graphics pipeline invalid derivative base rejected");
        // ALLOW_DERIVATIVES and valid DERIVATIVE base are bounded accepts.
        VkPipeline base_gfx = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &gpi, nullptr, &base_gfx),
                      VK_SUCCESS, "graphics derivative base created");
        if (base_gfx) {
            c = gpi;
            c.flags = VK_PIPELINE_CREATE_ALLOW_DERIVATIVES_BIT;
            EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                    &c, nullptr, &gpipe),
                          VK_SUCCESS,
                          "graphics ALLOW_DERIVATIVES_BIT accepted");
            if (gpipe) {
                vkDestroyPipeline(ctx.device, gpipe, nullptr);
                gpipe = VK_NULL_HANDLE;
            }
            c = gpi;
            c.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
            c.basePipelineHandle = base_gfx;
            c.basePipelineIndex = -1;
            EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                    &c, nullptr, &gpipe),
                          VK_SUCCESS,
                          "graphics derivative with valid base accepted");
            if (gpipe) {
                vkDestroyPipeline(ctx.device, gpipe, nullptr);
                gpipe = VK_NULL_HANDLE;
            }
            vkDestroyPipeline(ctx.device, base_gfx, nullptr);
        }
        c = gpi;
        c.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
        c.basePipelineHandle = VK_NULL_HANDLE;
        c.basePipelineIndex = -1;
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "graphics derivative without base rejected");
        c = gpi;
        c.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
        c.basePipelineHandle = reinterpret_cast<VkPipeline>(cs);
        c.basePipelineIndex = -1;
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "graphics derivative invalid base rejected");
        // Creation feedback pNext alongside dynamic-rendering info.
        const uint64_t kUnsetDuration = ~uint64_t{0};
        VkPipelineCreationFeedback fb{};
        VkPipelineCreationFeedback sfb[2]{};
        VkPipelineCreationFeedbackCreateInfo fbci{};
        fbci.sType =
            VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO;
        fbci.pPipelineCreationFeedback = &fb;
        fbci.pipelineStageCreationFeedbackCount = 2;
        fbci.pPipelineStageCreationFeedbacks = sfb;
        VkPipelineRenderingCreateInfo pri_fb = pri;
        pri_fb.pNext = &fbci;
        c = gpi;
        c.pNext = &pri_fb;
        c.flags = VK_PIPELINE_CREATE_ALLOW_DERIVATIVES_BIT;
        fb.flags = 0xFFFFFFFFu;
        fb.duration = kUnsetDuration;
        for (auto& entry : sfb) {
            entry.flags = 0xFFFFFFFFu;
            entry.duration = kUnsetDuration;
        }
        EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &c, nullptr, &gpipe),
                      VK_SUCCESS,
                      "graphics pipeline creation feedback pNext accepted");
        EXPECT(fb.flags == VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                   fb.duration != kUnsetDuration &&
                   sfb[0].flags ==
                       VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                   sfb[0].duration != kUnsetDuration &&
                   sfb[1].flags ==
                       VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                   sfb[1].duration != kUnsetDuration,
               "graphics creation feedback reports VALID measured pipeline "
               "and per-stage durations");
        if (gpipe) {
            vkDestroyPipeline(ctx.device, gpipe, nullptr);
            gpipe = VK_NULL_HANDLE;
        }
        // Multiple graphics pipelines in one call carry independent feedback
        // structures and per-stage arrays.
        {
            VkPipelineCreationFeedback bfb[2]{};
            VkPipelineCreationFeedback bsfb[2][2]{};
            VkPipelineCreationFeedbackCreateInfo bfbci[2]{};
            VkPipelineRenderingCreateInfo bpri[2] = {pri, pri};
            VkGraphicsPipelineCreateInfo bci[2] = {gpi, gpi};
            for (int b = 0; b < 2; ++b) {
                bfb[b].flags = 0xFFFFFFFFu;
                bfb[b].duration = kUnsetDuration;
                for (int s = 0; s < 2; ++s) {
                    bsfb[b][s].flags = 0xFFFFFFFFu;
                    bsfb[b][s].duration = kUnsetDuration;
                }
                bfbci[b].sType =
                    VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO;
                bfbci[b].pPipelineCreationFeedback = &bfb[b];
                bfbci[b].pipelineStageCreationFeedbackCount = 2;
                bfbci[b].pPipelineStageCreationFeedbacks = bsfb[b];
                bpri[b].pNext = &bfbci[b];
                bci[b].pNext = &bpri[b];
            }
            VkPipeline bpipes[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
            EXPECT_RESULT(vkCreateGraphicsPipelines(
                              ctx.device, VK_NULL_HANDLE, 2, bci, nullptr,
                              bpipes),
                          VK_SUCCESS,
                          "graphics batch feedback pipelines created");
            for (int b = 0; b < 2; ++b) {
                EXPECT(bfb[b].flags ==
                               VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                           bfb[b].duration != kUnsetDuration &&
                           bsfb[b][0].flags ==
                               VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                           bsfb[b][0].duration != kUnsetDuration &&
                           bsfb[b][1].flags ==
                               VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                           bsfb[b][1].duration != kUnsetDuration,
                       "graphics batch pipeline has independent VALID "
                       "feedback and stage durations");
                if (bpipes[b])
                    vkDestroyPipeline(ctx.device, bpipes[b], nullptr);
            }
        }
        VkPipelineCreationFeedbackCreateInfo badfb = fbci;
        badfb.pPipelineCreationFeedback = nullptr;
        pri_fb.pNext = &badfb;
        c = gpi;
        c.pNext = &pri_fb;
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "graphics feedback null pipeline pointer rejected");
        badfb = fbci;
        badfb.pipelineStageCreationFeedbackCount = 3;
        pri_fb.pNext = &badfb;
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "graphics feedback excess stage count rejected");
        c = gpi;
        c.pStages = stages;
        VkPipelineShaderStageCreateInfo bad_stage = stages[0];
        bad_stage.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        VkPipelineShaderStageCreateInfo bad_stages[2] = {bad_stage, stages[1]};
        c.pStages = bad_stages;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "graphics shader stage bad sType rejected");
        bad_stage = stages[0];
        bad_stage.pNext = &cpi;
        bad_stages[0] = bad_stage;
        c.pStages = bad_stages;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "graphics shader stage pNext rejected");
        bad_stage = stages[0];
        bad_stage.flags = 1;
        bad_stages[0] = bad_stage;
        c.pStages = bad_stages;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "graphics shader stage flags rejected");
        c = gpi;
        VkBaseInStructure unknown{};
        unknown.sType = static_cast<VkStructureType>(0x7fff0002);
        c.pNext = &unknown;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "graphics pipeline unknown pNext rejected");
        c = gpi;
        c.pNext = nullptr;
        c.renderPass = reinterpret_cast<VkRenderPass>(ctx.queue);
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "graphics pipeline missing RenderingCreateInfo "
                          "rejected");
        // Transform feedback rasterization pNext.
        c = gpi;
        VkPipelineRasterizationStateStreamCreateInfoEXT stream{};
        stream.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT;
        VkPipelineRasterizationStateCreateInfo rs_tf = rs;
        rs_tf.pNext = &stream;
        c.pRasterizationState = &rs_tf;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "transform feedback stream pNext rejected");
        // Tessellation pointer: ignored when no tessellation stages exist,
        // so this is not a rejection case (see geometry_staging_host).
        // Bad state sTypes.
        c = gpi;
        VkPipelineVertexInputStateCreateInfo bad_vis = vis;
        bad_vis.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        c.pVertexInputState = &bad_vis;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "vertex input bad sType rejected");
        c = gpi;
        VkPipelineInputAssemblyStateCreateInfo bad_ias = ias;
        bad_ias.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        c.pInputAssemblyState = &bad_ias;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "input assembly bad sType rejected");
        c = gpi;
        VkPipelineViewportStateCreateInfo bad_vps = vps;
        bad_vps.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        c.pViewportState = &bad_vps;
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "viewport state bad sType rejected");
        c = gpi;
        VkPipelineRasterizationStateCreateInfo bad_rs = rs;
        bad_rs.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        c.pRasterizationState = &bad_rs;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "rasterization state bad sType rejected");
        c = gpi;
        VkPipelineMultisampleStateCreateInfo bad_ms = ms;
        bad_ms.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        c.pMultisampleState = &bad_ms;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "multisample state bad sType rejected");
        c = gpi;
        VkPipelineColorBlendStateCreateInfo bad_cbs = cbs;
        bad_cbs.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        c.pColorBlendState = &bad_cbs;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "colour blend state bad sType rejected");
        // State validation.
        c = gpi;
        VkPipelineRasterizationStateCreateInfo rs2 = rs;
        rs2.rasterizerDiscardEnable = VK_TRUE;
        c.pRasterizationState = &rs2;
        {
            VkPipeline discard_pipe = VK_NULL_HANDLE;
            VkResult rr = vkCreateGraphicsPipelines(
                ctx.device, VK_NULL_HANDLE, 1, &c, nullptr, &discard_pipe);
            EXPECT(rr == VK_SUCCESS && discard_pipe != VK_NULL_HANDLE,
                   "rasterizer discard pipeline accepted");
            if (discard_pipe)
                vkDestroyPipeline(ctx.device, discard_pipe, nullptr);
        }
        rs2 = rs;
        rs2.polygonMode = VK_POLYGON_MODE_LINE;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-fill polygon mode rejected");
        rs2 = rs;
        rs2.depthBiasEnable = VK_TRUE;
        rs2.depthBiasSlopeFactor = 1.0f;
        {
            VkPipeline slope_pipe = VK_NULL_HANDLE;
            VkResult rr = vkCreateGraphicsPipelines(
                ctx.device, VK_NULL_HANDLE, 1, &c, nullptr, &slope_pipe);
            EXPECT(rr == VK_SUCCESS && slope_pipe != VK_NULL_HANDLE,
                   "depth bias slope factor accepted");
            if (slope_pipe)
                vkDestroyPipeline(ctx.device, slope_pipe, nullptr);
        }
        rs2.depthBiasSlopeFactor = std::nanf("");
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-finite depth bias slope factor rejected");
        rs2 = rs;
        rs2.lineWidth = 9.0f;
        {
            VkPipeline width_pipe = VK_NULL_HANDLE;
            VkResult rr = vkCreateGraphicsPipelines(
                ctx.device, VK_NULL_HANDLE, 1, &c, nullptr, &width_pipe);
            EXPECT(rr == VK_SUCCESS && width_pipe != VK_NULL_HANDLE,
                   "finite lineWidth above range clamps to 8.0");
            if (width_pipe)
                vkDestroyPipeline(ctx.device, width_pipe, nullptr);
        }
        rs2 = rs;
        rs2.lineWidth = std::nanf("");
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-finite lineWidth rejected");
        // VK_KHR_line_rasterization / VK_EXT_line_rasterization pipeline
        // state validation: DEFAULT and RECTANGULAR accepted, unsupported
        // modes/stipple/malformed chains and dynamic stipple state reject.
        c = gpi;
        VkPipelineRasterizationLineStateCreateInfoKHR line{};
        line.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR;
        line.lineRasterizationMode =
            VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR;
        rs2 = rs;
        rs2.pNext = &line;
        c.pRasterizationState = &rs2;
        {
            VkPipeline lp = VK_NULL_HANDLE;
            VkResult rr = vkCreateGraphicsPipelines(
                ctx.device, VK_NULL_HANDLE, 1, &c, nullptr, &lp);
            EXPECT_RESULT(rr, VK_SUCCESS,
                          "DEFAULT line rasterization pipeline accepted");
            if (lp) vkDestroyPipeline(ctx.device, lp, nullptr);
        }
        line.lineRasterizationMode =
            VK_LINE_RASTERIZATION_MODE_RECTANGULAR_KHR;
        {
            VkPipeline lp = VK_NULL_HANDLE;
            VkResult rr = vkCreateGraphicsPipelines(
                ctx.device, VK_NULL_HANDLE, 1, &c, nullptr, &lp);
            EXPECT_RESULT(rr, VK_SUCCESS,
                          "RECTANGULAR line rasterization pipeline accepted");
            if (lp) vkDestroyPipeline(ctx.device, lp, nullptr);
        }
        line.lineRasterizationMode =
            VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "BRESENHAM line mode rejected without feature");
        line.lineRasterizationMode =
            VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_KHR;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "smooth line mode rejected without feature");
        line.lineRasterizationMode =
            VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR;
        line.stippledLineEnable = VK_TRUE;
        line.lineStippleFactor = 1;
        line.lineStipplePattern = 0xFFFF;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "stippled line rasterization rejected");
        line.lineStippleFactor = 0;
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "stippled factor 0 rejected");
        line.stippledLineEnable = VK_FALSE;
        line.lineStippleFactor = 0;
        {
            VkPipeline lp = VK_NULL_HANDLE;
            VkResult rr = vkCreateGraphicsPipelines(
                ctx.device, VK_NULL_HANDLE, 1, &c, nullptr, &lp);
            EXPECT_RESULT(rr, VK_SUCCESS,
                          "stipple factor/pattern ignored when stippling off");
            if (lp) vkDestroyPipeline(ctx.device, lp, nullptr);
        }
        line.lineRasterizationMode =
            static_cast<VkLineRasterizationModeKHR>(99);
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "invalid lineRasterizationMode rejected");
        line.lineRasterizationMode =
            VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR;
        line.stippledLineEnable = static_cast<VkBool32>(2);
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "non-boolean stippledLineEnable rejected");
        line.stippledLineEnable = VK_FALSE;
        VkPipelineRasterizationLineStateCreateInfoKHR line_dup = line;
        line.pNext = &line_dup;
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "duplicate line state pNext rejected");
        line.pNext = nullptr;
        VkBaseInStructure unknown_line_pnext{};
        unknown_line_pnext.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        line.pNext = &unknown_line_pnext;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "unknown line state pNext rejected");
        line.pNext = nullptr;
        rs2.pNext = nullptr;
        c.pRasterizationState = &rs;
        c = gpi;
        VkDynamicState line_dyn_state = VK_DYNAMIC_STATE_LINE_STIPPLE_KHR;
        VkPipelineDynamicStateCreateInfo line_dyn{};
        line_dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        line_dyn.dynamicStateCount = 1;
        line_dyn.pDynamicStates = &line_dyn_state;
        c.pDynamicState = &line_dyn;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "VK_DYNAMIC_STATE_LINE_STIPPLE_KHR rejected");
        c = gpi;
        VkPipelineInputAssemblyStateCreateInfo ias2 = ias;
        ias2.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        c.pInputAssemblyState = &ias2;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "patch list topology rejected");
        ias2 = ias;
        ias2.primitiveRestartEnable = VK_TRUE;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "primitive restart on triangle list rejected");
        c = gpi;
        VkPipelineViewportStateCreateInfo vps2 = vps;
        VkViewport bad_vp = vp;
        bad_vp.width = 0;
        vps2.pViewports = &bad_vp;
        c.pViewportState = &vps2;
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "zero-width viewport rejected");
        vps2 = vps;
        VkRect2D bad_sc{{-1, 0}, {8, 4}};
        vps2.pScissors = &bad_sc;
        c.pViewportState = &vps2;
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "negative scissor rejected");
        vps2 = vps;
        vps2.pViewports = nullptr;
        c.pViewportState = &vps2;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "null static viewport rejected");
        c = gpi;
        VkPipelineColorBlendStateCreateInfo cbs2 = cbs;
        cbs2.logicOpEnable = VK_TRUE;
        c.pColorBlendState = &cbs2;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "logic op rejected");
        VkPipelineColorBlendAttachmentState bad_cba = cba;
        bad_cba.blendEnable = VK_TRUE;
        bad_cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR;
        bad_cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        bad_cba.colorBlendOp = VK_BLEND_OP_ADD;
        bad_cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC1_ALPHA;
        bad_cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        bad_cba.alphaBlendOp = VK_BLEND_OP_ADD;
        cbs2 = cbs;
        cbs2.pAttachments = &bad_cba;
        c = gpi;
        c.pColorBlendState = &cbs2;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "dual-source blend factor requires dualSrcBlend");
        bad_cba = cba;
        bad_cba.colorWriteMask = 0x10;
        cbs2 = cbs;
        cbs2.pAttachments = &bad_cba;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "colour write mask outside RGBA bits rejected");
        c = gpi;
        VkPipelineMultisampleStateCreateInfo ms2 = ms;
        ms2.rasterizationSamples = VK_SAMPLE_COUNT_2_BIT;
        c.pMultisampleState = &ms2;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "2x sample count rejected");
        ms2 = ms;
        ms2.alphaToCoverageEnable = VK_TRUE;
        c.pMultisampleState = &ms2;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "alphaToCoverage at 1x rejected");
        ms2 = ms;
        ms2.sampleShadingEnable = VK_TRUE;
        ms2.minSampleShading = 0.0f;
        c.pMultisampleState = &ms2;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "minSampleShading=0 rejected");
        // Dynamic rendering format rules.
        c = gpi;
        VkFormat bad_fmt = VK_FORMAT_R8_SRGB;
        VkPipelineRenderingCreateInfo pri2 = pri;
        pri2.pColorAttachmentFormats = &bad_fmt;
        c.pNext = &pri2;
        expect_gfx_reject(c, VK_ERROR_FORMAT_NOT_SUPPORTED,
                          "unsupported dynamic colour format rejected");
        pri2 = pri;
        pri2.colorAttachmentCount = 0;
        c.pNext = &pri2;
        {
            VkPipeline zp = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateGraphicsPipelines(
                              ctx.device, VK_NULL_HANDLE, 1, &c, nullptr,
                              &zp),
                          VK_SUCCESS,
                          "zero dynamic colour attachments accepted");
            if (zp) vkDestroyPipeline(ctx.device, zp, nullptr);
        }
        pri2 = pri;
        VkFormat two_fmts[2] = {VK_FORMAT_R8G8B8A8_UNORM,
                                VK_FORMAT_R16G16B16A16_UNORM};
        pri2.colorAttachmentCount = 2;
        pri2.pColorAttachmentFormats = two_fmts;
        c.pNext = &pri2;
        expect_gfx_reject(c, VK_ERROR_FORMAT_NOT_SUPPORTED,
                          "RGBA16 at attachment 1 rejected");
        pri2 = pri;
        pri2.depthAttachmentFormat = VK_FORMAT_D24_UNORM_S8_UINT;
        pri2.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
        c.pNext = &pri2;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "combined dynamic depth without matching stencil "
                          "rejected");
        // Vertex input errors.
        c = gpi;
        VkVertexInputBindingDescription bd = vbind;
        bd.stride = 0;
        VkPipelineVertexInputStateCreateInfo vis2 = vis;
        vis2.pVertexBindingDescriptions = &bd;
        c.pVertexInputState = &vis2;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "zero vertex stride rejected");
        // A static INSTANCE-rate binding may use stride 0 (all instances
        // fetch element 0), as used by dEQP shader-library cases.
        c = gpi;
        VkVertexInputBindingDescription inst0 = vbind;
        inst0.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
        inst0.stride = 0;
        VkVertexInputAttributeDescription inst_attr[2] = {
            {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32_SFLOAT, 0}};
        vis2 = vis;
        vis2.pVertexBindingDescriptions = &inst0;
        vis2.pVertexAttributeDescriptions = inst_attr;
        c.pVertexInputState = &vis2;
        {
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE,
                                                    1, &c, nullptr, &p),
                          VK_SUCCESS,
                          "instance-rate zero-stride binding accepted");
            if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        }
        // 32-bit signed/unsigned integer vertex attribute formats are part of
        // the bounded vertex-input subset.
        c = gpi;
        VkVertexInputAttributeDescription int_attr[2] = {
            {0, 0, VK_FORMAT_R32G32_SINT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_UINT, 8}};
        vis2 = vis;
        vis2.pVertexAttributeDescriptions = int_attr;
        c.pVertexInputState = &vis2;
        {
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE,
                                                    1, &c, nullptr, &p),
                          VK_SUCCESS,
                          "integer vertex attribute formats accepted");
            if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        }
        // Mandatory 16-bit integer/float vertex attribute formats are now
        // accepted by the vertex fetch path.
        c = gpi;
        VkVertexInputAttributeDescription bad_int_attr[2] = {
            {0, 0, VK_FORMAT_R16G16B16A16_SINT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12}};
        vis2 = vis;
        vis2.pVertexAttributeDescriptions = bad_int_attr;
        c.pVertexInputState = &vis2;
        {
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE,
                                                    1, &c, nullptr, &p),
                          VK_SUCCESS,
                          "mandatory 16-bit integer vertex format accepted");
            if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        }
        c = gpi;
        VkVertexInputAttributeDescription bad_attr[2] = {vattr[0], vattr[1]};
        bad_attr[1].location = 16;
        vis2 = vis;
        vis2.pVertexAttributeDescriptions = bad_attr;
        c.pVertexInputState = &vis2;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "attribute location 16 rejected");
        // A vertex-only graphics pipeline is a bounded valid form; duplicate
        // vertex stages remain rejected.
        c = gpi;
        VkPipelineShaderStageCreateInfo one_stage[1] = {stages[0]};
        c.stageCount = 1;
        c.pStages = one_stage;
        {
            VkPipeline vertex_only = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateGraphicsPipelines(
                              ctx.device, VK_NULL_HANDLE, 1, &c, nullptr,
                              &vertex_only),
                          VK_SUCCESS,
                          "vertex-only graphics pipeline accepted");
            if (vertex_only)
                vkDestroyPipeline(ctx.device, vertex_only, nullptr);
        }
        c = gpi;
        VkPipelineShaderStageCreateInfo dup_stage[2] = {stages[0], stages[0]};
        c.pStages = dup_stage;
        expect_gfx_reject(c, VK_ERROR_INITIALIZATION_FAILED,
                          "duplicate vertex stage rejected");
        c = gpi;
        VkPipelineShaderStageCreateInfo geom[2] = {stages[0], stages[1]};
        geom[1].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
        c.pStages = geom;
        expect_gfx_reject(c, VK_ERROR_FEATURE_NOT_PRESENT,
                          "geometry stage rejected");
        // Pipeline cache flags, data/header and merge validation.
        VkPipelineCacheCreateInfo pcci{};
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        VkPipelineCache cache = VK_NULL_HANDLE;
        VkPipelineCache cache2 = VK_NULL_HANDLE;
        pcci.flags = static_cast<VkPipelineCacheCreateFlags>(0x2);
        EXPECT_RESULT(vkCreatePipelineCache(ctx.device, &pcci, nullptr,
                                            &cache),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "pipeline cache unsupported flags rejected");
        pcci.flags = VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT;
        EXPECT_RESULT(vkCreatePipelineCache(ctx.device, &pcci, nullptr,
                                            &cache),
                      VK_SUCCESS,
                      "pipeline cache EXTERNALLY_SYNCHRONIZED_BIT accepted");
        pcci.flags = 0;
        EXPECT_RESULT(vkCreatePipelineCache(ctx.device, &pcci, nullptr,
                                            &cache2), VK_SUCCESS,
                      "pipeline cache second cache created");
        pcci.initialDataSize = 8;
        EXPECT_RESULT(vkCreatePipelineCache(ctx.device, &pcci, nullptr,
                                            &cache),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "pipeline cache null initial data rejected");
        pcci.initialDataSize = 0;
        // Exact 32-byte header and data-size semantics.
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(ctx.phys, &props);
        size_t cache_size = 0;
        EXPECT_RESULT(vkGetPipelineCacheData(ctx.device, cache, &cache_size,
                                             nullptr),
                      VK_SUCCESS, "pipeline cache size query");
        EXPECT(cache_size == 32, "pipeline cache exposes 32-byte header");
        uint8_t cache_buf[64];
        std::memset(cache_buf, 0xA5, sizeof cache_buf);
        size_t small = 31;
        EXPECT_RESULT(vkGetPipelineCacheData(ctx.device, cache, &small,
                                             cache_buf),
                      VK_INCOMPLETE,
                      "pipeline cache data below header returns INCOMPLETE");
        EXPECT(small == 0 && cache_buf[0] == 0xA5,
               "below-header query writes nothing and reports size 0");
        std::memset(cache_buf, 0xA5, sizeof cache_buf);
        size_t exact = 32;
        EXPECT_RESULT(vkGetPipelineCacheData(ctx.device, cache, &exact,
                                             cache_buf),
                      VK_SUCCESS, "pipeline cache full header query");
        EXPECT(exact == 32, "pipeline cache full header writes 32 bytes");
        uint32_t header[4];
        std::memcpy(header, cache_buf, sizeof header);
        EXPECT(header[0] == 32 && header[1] == 1 &&
                   header[2] == props.vendorID &&
                   header[3] == props.deviceID &&
                   std::memcmp(cache_buf + 16, props.pipelineCacheUUID,
                               VK_UUID_SIZE) == 0,
               "pipeline cache header version/vendor/device/UUID exact");
        size_t bigger = sizeof cache_buf;
        std::memset(cache_buf, 0, sizeof cache_buf);
        EXPECT_RESULT(vkGetPipelineCacheData(ctx.device, cache, &bigger,
                                             cache_buf),
                      VK_SUCCESS, "pipeline cache oversized buffer query");
        EXPECT(bigger == 32, "pipeline cache oversized query reports 32");
        // Merge validation: valid merge succeeds, bad handles/counts fail,
        // destination cannot appear in the source list.
        VkPipelineCache src_cache = cache2;
        EXPECT_RESULT(vkMergePipelineCaches(ctx.device, cache, 1, &src_cache),
                      VK_SUCCESS, "pipeline cache merge succeeds");
        src_cache = cache;
        EXPECT_RESULT(vkMergePipelineCaches(ctx.device, cache, 1, &src_cache),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "pipeline cache self-merge rejected");
        EXPECT_RESULT(vkMergePipelineCaches(ctx.device, cache, 1, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "pipeline cache null source array rejected");
        VkPipelineCache bad_cache = reinterpret_cast<VkPipelineCache>(cs);
        EXPECT_RESULT(vkMergePipelineCaches(ctx.device, cache, 1, &bad_cache),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "pipeline cache invalid source rejected");
        EXPECT_RESULT(vkMergePipelineCaches(ctx.device, bad_cache, 0, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "pipeline cache invalid destination rejected");
        // The bounded cache stores no pipeline blobs, so creating a pipeline
        // with a real VkPipelineCache still compiles and reports VALID only
        // (never a false pipeline-cache-hit bit).
        {
            const uint64_t kUnset = ~uint64_t{0};
            VkPipelineCreationFeedback cfb{};
            VkPipelineCreationFeedback csfb{};
            cfb.flags = 0xFFFFFFFFu;
            cfb.duration = kUnset;
            csfb.flags = 0xFFFFFFFFu;
            csfb.duration = kUnset;
            VkPipelineCreationFeedbackCreateInfo cfbci{};
            cfbci.sType =
                VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO;
            cfbci.pPipelineCreationFeedback = &cfb;
            cfbci.pipelineStageCreationFeedbackCount = 1;
            cfbci.pPipelineStageCreationFeedbacks = &csfb;
            VkComputePipelineCreateInfo cci = cpi;
            cci.pNext = &cfbci;
            VkPipeline cp = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateComputePipelines(ctx.device, cache, 1, &cci,
                                                   nullptr, &cp),
                          VK_SUCCESS,
                          "cache-backed pipeline with feedback created");
            EXPECT(cfb.flags ==
                           VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                       cfb.duration != kUnset &&
                       csfb.flags ==
                           VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                       csfb.duration != kUnset,
                   "cache-backed creation reports VALID measured feedback "
                   "without a false cache-hit claim");
            if (cp) vkDestroyPipeline(ctx.device, cp, nullptr);
        }
        if (cache2) vkDestroyPipelineCache(ctx.device, cache2, nullptr);
        if (cache) vkDestroyPipelineCache(ctx.device, cache, nullptr);
    }
    // vkCmdSetLineStippleKHR / EXT command validation: valid factors are
    // accepted (non-observable because stippled features are disabled),
    // out-of-range factors and calls outside recording reject loudly.
    {
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = 0;
        VkCommandPool lpool = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateCommandPool(ctx.device, &cpci, nullptr, &lpool),
                      VK_SUCCESS, "line stipple command pool created");
        VkCommandBuffer lcb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = lpool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        EXPECT_RESULT(vkAllocateCommandBuffers(ctx.device, &cai, &lcb),
                      VK_SUCCESS, "line stipple command buffer allocated");
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        EXPECT_RESULT(vkBeginCommandBuffer(lcb, &cbi), VK_SUCCESS,
                      "line stipple command buffer began");
        std::string err = capture_stderr([&] {
            vkCmdSetLineStippleKHR(lcb, 1, 0xFFFF);
            vkCmdSetLineStippleEXT(lcb, 256, 0);
        });
        EXPECT(err.empty(), "valid line stipple commands accept factors 1..256");
        err = capture_stderr([&] { vkCmdSetLineStippleKHR(lcb, 0, 0); });
        EXPECT(err.find("lineStippleFactor") != std::string::npos,
               "line stipple factor 0 rejected loudly");
        err = capture_stderr([&] { vkCmdSetLineStippleKHR(lcb, 257, 0); });
        EXPECT(err.find("lineStippleFactor") != std::string::npos,
               "line stipple factor 257 rejected loudly");
        EXPECT_RESULT(vkEndCommandBuffer(lcb), VK_SUCCESS,
                      "line stipple command buffer ended");
        err = capture_stderr([&] { vkCmdSetLineStippleKHR(lcb, 1, 0); });
        EXPECT(err.find("not recording") != std::string::npos,
               "line stipple command outside recording rejected loudly");
        if (lpool) vkDestroyCommandPool(ctx.device, lpool, nullptr);
    }
    vkDestroyPipelineLayout(ctx.device, glayout, nullptr);
    vkDestroyPipelineLayout(ctx.device, clayout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyShaderModule(ctx.device, cs, nullptr);
    return true;
}


bool test_bgra8_alias_rendering_and_transfers(Ctx& ctx) {
    const uint32_t kSize = 4;
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory img_mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkBuffer vbuf = VK_NULL_HANDLE, sbuf = VK_NULL_HANDLE;
    VkDeviceMemory vmem = VK_NULL_HANDLE, smem = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool ok = true;

    // Negative: the unimplemented BGRA8 sRGB token stays rejected.
    {
        VkImageCreateInfo bad{};
        bad.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        bad.imageType = VK_IMAGE_TYPE_2D;
        bad.format = VK_FORMAT_B8G8R8A8_SRGB;
        bad.extent = {kSize, kSize, 1};
        bad.mipLevels = 1;
        bad.arrayLayers = 1;
        bad.samples = VK_SAMPLE_COUNT_1_BIT;
        bad.tiling = VK_IMAGE_TILING_LINEAR;
        bad.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        bad.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkImage bad_img = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImage(ctx.device, &bad, nullptr, &bad_img),
                      VK_SUCCESS,
                      "mandatory BGRA8_SRGB image creation accepted");
        if (bad_img) vkDestroyImage(ctx.device, bad_img, nullptr);
    }

    auto alloc_bind_image = [&](VkImage image, VkDeviceMemory* mem) -> bool {
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx.device, image, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = 0;
        if (vkAllocateMemory(ctx.device, &ai, nullptr, mem) != VK_SUCCESS)
            return false;
        return vkBindImageMemory(ctx.device, image, *mem, 0) == VK_SUCCESS;
    };
    auto alloc_bind_buffer = [&](VkBuffer buffer, VkDeviceMemory* mem,
                                 bool map, void** mapped) -> bool {
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, buffer, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = 0;
        if (vkAllocateMemory(ctx.device, &ai, nullptr, mem) != VK_SUCCESS)
            return false;
        if (vkBindBufferMemory(ctx.device, buffer, *mem, 0) != VK_SUCCESS)
            return false;
        if (map) {
            void* p = nullptr;
            if (vkMapMemory(ctx.device, *mem, 0, VK_WHOLE_SIZE, 0, &p) !=
                VK_SUCCESS)
                return false;
            *mapped = p;
        }
        return true;
    };

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_B8G8R8A8_UNORM;
    ici.extent = {kSize, kSize, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_LINEAR;
    ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_STORAGE_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    EXPECT_RESULT(vkCreateImage(ctx.device, &ici, nullptr, &img), VK_SUCCESS,
                  "BGRA8 alias image creation accepted with colour/sampled/"
                  "transfer/storage usage");
    if (img) ok = alloc_bind_image(img, &img_mem) && ok;

    VkImageViewCreateInfo vci{};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image = img;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = VK_FORMAT_B8G8R8A8_UNORM;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    EXPECT_RESULT(vkCreateImageView(ctx.device, &vci, nullptr, &view),
                  VK_SUCCESS, "BGRA8 alias image view created");

    // Render pass: BGRA8 accepted, BGRA8_SRGB still rejected.
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_B8G8R8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    EXPECT_RESULT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp),
                  VK_SUCCESS, "BGRA8 alias colour attachment render pass "
                  "accepted");
    {
        VkAttachmentDescription bad = att;
        bad.format = VK_FORMAT_B8G8R8A8_SRGB;
        VkRenderPass bad_rp = VK_NULL_HANDLE;
        VkRenderPassCreateInfo bad_rpi = rpi;
        bad_rpi.pAttachments = &bad;
        EXPECT_RESULT(vkCreateRenderPass(ctx.device, &bad_rpi, nullptr,
                                         &bad_rp),
                      VK_SUCCESS,
                      "mandatory BGRA8_SRGB render pass accepted");
        if (bad_rp) vkDestroyRenderPass(ctx.device, bad_rp, nullptr);
    }
    if (rp) {
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &view;
        fbi.width = kSize;
        fbi.height = kSize;
        fbi.layers = 1;
        EXPECT_RESULT(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb),
                      VK_SUCCESS, "BGRA8 alias framebuffer created");
    }

    VkShaderModule vs = load_shader(ctx, "depth_tri.vert.spv");
    VkShaderModule fs = load_shader(ctx, "depth_tri.frag.spv");
    if (!vs || !fs) ok = false;

    // Vertex buffer: full-screen quad, colour (0.25, 0.5, 0.75).
    const float verts[6][6] = {
        {-1.0f, -1.0f, 0.0f, 0.25f, 0.5f, 0.75f},
        {1.0f, -1.0f, 0.0f, 0.25f, 0.5f, 0.75f},
        {1.0f, 1.0f, 0.0f, 0.25f, 0.5f, 0.75f},
        {-1.0f, -1.0f, 0.0f, 0.25f, 0.5f, 0.75f},
        {1.0f, 1.0f, 0.0f, 0.25f, 0.5f, 0.75f},
        {-1.0f, 1.0f, 0.0f, 0.25f, 0.5f, 0.75f}};
    void* vmapped = nullptr;
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sizeof verts;
        bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        EXPECT_RESULT(vkCreateBuffer(ctx.device, &bci, nullptr, &vbuf),
                      VK_SUCCESS, "BGRA8 test vertex buffer created");
        if (vbuf) {
            ok = alloc_bind_buffer(vbuf, &vmem, true, &vmapped) && ok;
            if (vmapped) std::memcpy(vmapped, verts, sizeof verts);
        }
    }
    void* smapped = nullptr;
    const VkDeviceSize kStageBytes = kSize * kSize * 4;
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = kStageBytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        EXPECT_RESULT(vkCreateBuffer(ctx.device, &bci, nullptr, &sbuf),
                      VK_SUCCESS, "BGRA8 test staging buffer created");
        if (sbuf) ok = alloc_bind_buffer(sbuf, &smem, true, &smapped) && ok;
    }

    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout),
                  VK_SUCCESS, "BGRA8 test pipeline layout created");

    if (layout && rp && fs && vs) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";
        VkVertexInputBindingDescription vbind{0, 24,
                                              VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattr[2] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12}};
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &vbind;
        vis.vertexAttributeDescriptionCount = 2;
        vis.pVertexAttributeDescriptions = vattr;
        VkPipelineInputAssemblyStateCreateInfo ias{};
        ias.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, static_cast<float>(kSize),
                      static_cast<float>(kSize), 0, 1};
        VkRect2D sc{{0, 0}, {kSize, kSize}};
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1;
        vps.pViewports = &vp;
        vps.scissorCount = 1;
        vps.pScissors = &sc;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType =
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbs.attachmentCount = 1;
        cbs.pAttachments = &cba;
        VkGraphicsPipelineCreateInfo gpi{};
        gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpi.stageCount = 2;
        gpi.pStages = stages;
        gpi.pVertexInputState = &vis;
        gpi.pInputAssemblyState = &ias;
        gpi.pViewportState = &vps;
        gpi.pRasterizationState = &rs;
        gpi.pMultisampleState = &ms;
        gpi.pColorBlendState = &cbs;
        gpi.layout = layout;
        gpi.renderPass = rp;
        gpi.subpass = 0;
        EXPECT_RESULT(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &gpi, nullptr, &pipe),
                      VK_SUCCESS, "BGRA8 alias render-pass pipeline created");
    }

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = 0;
    EXPECT_RESULT(vkCreateCommandPool(ctx.device, &cpci, nullptr, &pool),
                  VK_SUCCESS, "BGRA8 test command pool created");
    if (pool) {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        EXPECT_RESULT(vkAllocateCommandBuffers(ctx.device, &ai, &cb),
                      VK_SUCCESS, "BGRA8 test command buffer allocated");
    }

    auto submit = [&]() -> bool {
        EXPECT_RESULT(vkEndCommandBuffer(cb), VK_SUCCESS,
                      "BGRA8 test end command buffer");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        EXPECT_RESULT(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE),
                      VK_SUCCESS, "BGRA8 test submit");
        return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
    };
    auto begin = [&]() -> bool {
        vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        return vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS;
    };

    if (cb && pipe && fb && vbuf && sbuf && smapped) {
        // Draw into the BGRA8 attachment, then read back through a buffer.
        ok = begin() && ok;
        VkClearValue clear{};
        clear.color.float32[0] = 0.0f;
        clear.color.float32[1] = 0.0f;
        clear.color.float32[2] = 0.0f;
        clear.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kSize, kSize}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cb, 0, 1, &vbuf, &off);
        vkCmdDraw(cb, 6, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = {kSize, kSize, 1};
        vkCmdCopyImageToBuffer(cb, img,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sbuf, 1,
                               &region);
        ok = submit() && ok;
        const uint8_t expected[4] = {191, 128, 64, 255};  // B,G,R,A
        bool pixels_ok = true;
        const uint8_t* got = static_cast<const uint8_t*>(smapped);
        for (uint32_t i = 0; i < kSize * kSize; ++i)
            for (uint32_t c = 0; c < 4; ++c)
                if (got[i * 4 + c] != expected[c]) pixels_ok = false;
        EXPECT(pixels_ok,
               "BGRA8 render target readback has B,G,R,A channel order "
               "(B=191,G=128,R=64,A=255)");
        ok = pixels_ok && ok;

        // Clear with semantic RGBA (0, 0.5, 1, 1) -> BGRA bytes [255,128,0,255].
        ok = begin() && ok;
        VkClearColorValue cc{};
        cc.float32[0] = 0.0f;
        cc.float32[1] = 0.5f;
        cc.float32[2] = 1.0f;
        cc.float32[3] = 1.0f;
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, img, VK_IMAGE_LAYOUT_GENERAL, &cc, 1,
                             &range);
        vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_GENERAL, sbuf, 1,
                               &region);
        ok = submit() && ok;
        const uint8_t clear_expected[4] = {255, 128, 0, 255};
        pixels_ok = true;
        for (uint32_t i = 0; i < kSize * kSize; ++i)
            for (uint32_t c = 0; c < 4; ++c)
                if (got[i * 4 + c] != clear_expected[c]) pixels_ok = false;
        EXPECT(pixels_ok,
               "BGRA8 clear/readback swaps R/B to B,G,R,A order");
        ok = pixels_ok && ok;

        // Buffer -> BGRA image -> buffer roundtrip preserves B,G,R,A bytes.
        uint8_t pattern[kSize * kSize * 4];
        for (uint32_t i = 0; i < kSize * kSize; ++i) {
            pattern[i * 4 + 0] = static_cast<uint8_t>(i * 4 + 3);   // B
            pattern[i * 4 + 1] = static_cast<uint8_t>(i * 4 + 2);   // G
            pattern[i * 4 + 2] = static_cast<uint8_t>(i * 4 + 1);   // R
            pattern[i * 4 + 3] = static_cast<uint8_t>(i * 4 + 0);   // A
        }
        std::memcpy(smapped, pattern, sizeof pattern);
        ok = begin() && ok;
        vkCmdCopyBufferToImage(cb, sbuf, img, VK_IMAGE_LAYOUT_GENERAL, 1,
                               &region);
        vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_GENERAL, sbuf, 1,
                               &region);
        ok = submit() && ok;
        EXPECT(std::memcmp(got, pattern, sizeof pattern) == 0,
               "BGRA8 buffer<->image roundtrip preserves external BGRA bytes");
        ok = (std::memcmp(got, pattern, sizeof pattern) == 0) && ok;
    }

    if (pool) vkDestroyCommandPool(ctx.device, pool, nullptr);
    if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
    if (view) vkDestroyImageView(ctx.device, view, nullptr);
    if (img) vkDestroyImage(ctx.device, img, nullptr);
    if (img_mem) vkFreeMemory(ctx.device, img_mem, nullptr);
    if (vmem) vkUnmapMemory(ctx.device, vmem);
    if (smem) vkUnmapMemory(ctx.device, smem);
    if (vbuf) vkDestroyBuffer(ctx.device, vbuf, nullptr);
    if (vmem) vkFreeMemory(ctx.device, vmem, nullptr);
    if (sbuf) vkDestroyBuffer(ctx.device, sbuf, nullptr);
    if (smem) vkFreeMemory(ctx.device, smem, nullptr);
    if (vs) vkDestroyShaderModule(ctx.device, vs, nullptr);
    if (fs) vkDestroyShaderModule(ctx.device, fs, nullptr);
    return ok;
}

bool test_clear_raw_and_d16_aspects(Ctx& ctx) {
    const int failures_before = g_failures;
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = 0;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateCommandPool(ctx.device, &pci, nullptr, &pool),
                  VK_SUCCESS, "clear/aspect command pool");
    if (!pool) return false;
    VkCommandBufferAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    EXPECT_RESULT(vkAllocateCommandBuffers(ctx.device, &cai, &cb),
                  VK_SUCCESS, "clear/aspect command buffer");

    auto begin = [&]() {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        return cb && vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS;
    };
    auto submit = [&]() {
        if (vkEndCommandBuffer(cb) != VK_SUCCESS) return false;
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        if (vkCreateFence(ctx.device, &fci, nullptr, &fence) != VK_SUCCESS)
            return false;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VkResult r = vkQueueSubmit(ctx.queue, 1, &si, fence);
        if (r == VK_SUCCESS)
            r = vkWaitForFences(ctx.device, 1, &fence, VK_TRUE,
                                1000000000ull);
        vkDestroyFence(ctx.device, fence, nullptr);
        return r == VK_SUCCESS;
    };

    struct OwnedImage {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };
    auto make_image = [&](VkFormat fmt, VkImageType type, VkExtent3D ext,
                          VkImageUsageFlags usage, OwnedImage* out) {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = type;
        ii.format = fmt;
        ii.extent = ext;
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &out->image);
        if (r != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx.device, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        r = vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory);
        if (r != VK_SUCCESS) return false;
        r = vkBindImageMemory(ctx.device, out->image, out->memory, 0);
        return r == VK_SUCCESS;
    };
    struct OwnedBuffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* mapped = nullptr;
        VkDeviceSize size = 0;
    };
    auto make_buffer = [&](VkDeviceSize size, VkBufferUsageFlags usage,
                           OwnedBuffer* out) {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult r = vkCreateBuffer(ctx.device, &bi, nullptr, &out->buffer);
        if (r != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, out->buffer, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        r = vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory);
        if (r != VK_SUCCESS) return false;
        r = vkBindBufferMemory(ctx.device, out->buffer, out->memory, 0);
        if (r != VK_SUCCESS) return false;
        void* p = nullptr;
        r = vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0, &p);
        if (r != VK_SUCCESS) return false;
        out->mapped = static_cast<uint8_t*>(p);
        out->size = size;
        return true;
    };
    auto destroy_image = [&](OwnedImage* img) {
        if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
        if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
        *img = OwnedImage{};
    };
    auto destroy_buffer = [&](OwnedBuffer* buf) {
        if (buf->mapped) vkUnmapMemory(ctx.device, buf->memory);
        if (buf->buffer) vkDestroyBuffer(ctx.device, buf->buffer, nullptr);
        if (buf->memory) vkFreeMemory(ctx.device, buf->memory, nullptr);
        *buf = OwnedBuffer{};
    };
    auto image_barrier = [&](VkImage image, VkImageAspectFlags aspect,
                             VkImageLayout old_layout,
                             VkImageLayout new_layout,
                             VkPipelineStageFlags src_stage,
                             VkPipelineStageFlags dst_stage,
                             VkAccessFlags src_access,
                             VkAccessFlags dst_access) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = src_access;
        b.dstAccessMask = dst_access;
        b.oldLayout = old_layout;
        b.newLayout = new_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = {aspect, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 0, nullptr, 0,
                             nullptr, 1, &b);
    };

    // Storage-only raw integer formats clear through the transfer path.
    {
        const VkFormat formats[] = {VK_FORMAT_R16_UINT,
                                    VK_FORMAT_R32_UINT};
        for (VkFormat fmt : formats) {
            OwnedImage img;
            OwnedBuffer buf;
            const VkDeviceSize pixel_bytes = fmt == VK_FORMAT_R16_UINT ? 2 : 4;
            const VkDeviceSize bytes = 4 * 4 * pixel_bytes;
            bool ok = make_image(fmt, VK_IMAGE_TYPE_2D, {4, 4, 1},
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                 &img) &&
                      make_buffer(bytes,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buf);
            EXPECT(ok, "create raw-clear image and readback buffer");
            if (ok && begin()) {
                image_barrier(img.image, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                              VK_ACCESS_TRANSFER_WRITE_BIT);
                VkClearColorValue color{};
                if (fmt == VK_FORMAT_R16_UINT) {
                    color.uint32[0] = 0x0000AABB;
                } else {
                    color.uint32[0] = 0xDEADBEEFu;
                }
                VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                              1, 0, 1};
                vkCmdClearColorImage(cb, img.image,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                     &color, 1, &range);
                image_barrier(img.image, VK_IMAGE_ASPECT_COLOR_BIT,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_TRANSFER_READ_BIT);
                VkBufferImageCopy region{};
                region.imageSubresource.aspectMask =
                    VK_IMAGE_ASPECT_COLOR_BIT;
                region.imageSubresource.layerCount = 1;
                region.imageExtent = {4, 4, 1};
                vkCmdCopyImageToBuffer(cb, img.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       buf.buffer, 1, &region);
                ok = submit();
                EXPECT(ok, "raw-format clear/copy submits");
                if (ok) {
                    bool match = true;
                    for (uint32_t i = 0; i < 16; ++i) {
                        if (pixel_bytes == 2) {
                            uint16_t v = 0;
                            std::memcpy(&v, buf.mapped + 2 * i, 2);
                            if (v != 0xAABBu) match = false;
                        } else {
                            uint32_t v = 0;
                            std::memcpy(&v, buf.mapped + 4 * i, 4);
                            if (v != 0xDEADBEEFu) match = false;
                        }
                    }
                    EXPECT(match,
                           "raw-format clear populates all pixels exactly");
                }
            }
            destroy_buffer(&buf);
            destroy_image(&img);
        }
    }

    // 3D raw-format clear visits every z slice.
    {
        OwnedImage img;
        OwnedBuffer buf;
        bool ok = make_image(VK_FORMAT_R8G8B8A8_UINT, VK_IMAGE_TYPE_3D,
                             {2, 2, 2},
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                             &img) &&
                  make_buffer(2 * 2 * 2 * 4,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buf);
        EXPECT(ok, "create 3D raw-clear image and buffer");
        if (ok && begin()) {
            image_barrier(img.image, VK_IMAGE_ASPECT_COLOR_BIT,
                          VK_IMAGE_LAYOUT_UNDEFINED,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                          VK_ACCESS_TRANSFER_WRITE_BIT);
            VkClearColorValue color{};
            color.uint32[0] = 1;
            color.uint32[1] = 2;
            color.uint32[2] = 3;
            color.uint32[3] = 4;
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                          1};
            vkCmdClearColorImage(cb, img.image,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &color, 1, &range);
            image_barrier(img.image, VK_IMAGE_ASPECT_COLOR_BIT,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.layerCount = 1;
            region.imageExtent = {2, 2, 2};
            vkCmdCopyImageToBuffer(cb, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   buf.buffer, 1, &region);
            ok = submit();
            EXPECT(ok, "3D clear/copy submits");
            if (ok) {
                bool match = true;
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint8_t* p = buf.mapped + 4 * i;
                    if (p[0] != 1 || p[1] != 2 || p[2] != 3 || p[3] != 4)
                        match = false;
                }
                EXPECT(match, "3D raw-format clear writes all depth slices");
            }
        }
        destroy_buffer(&buf);
        destroy_image(&img);
    }

    // D16 shadow/transfer images accept the DEPTH aspect for views, barriers,
    // depth-aspect clear and buffer<->image copies.
    {
        OwnedImage img;
        OwnedBuffer buf;
        bool ok = make_image(VK_FORMAT_D16_UNORM, VK_IMAGE_TYPE_2D,
                             {4, 4, 1},
                             VK_IMAGE_USAGE_SAMPLED_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                             &img) &&
                  make_buffer(4 * 4 * 2,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              &buf);
        EXPECT(ok, "create D16 shadow image and buffer");
        if (ok) {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = img.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_D16_UNORM;
            vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            VkImageView view = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImageView(ctx.device, &vi, nullptr, &view),
                          VK_SUCCESS,
                          "D16 shadow depth-aspect image view created");
            if (view) vkDestroyImageView(ctx.device, view, nullptr);
        }
        if (ok && begin()) {
            image_barrier(img.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                          VK_IMAGE_LAYOUT_UNDEFINED,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                          VK_ACCESS_TRANSFER_WRITE_BIT);
            VkClearDepthStencilValue clear{0.25f, 0};
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0,
                                          1};
            vkCmdClearDepthStencilImage(
                cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1,
                &range);
            image_barrier(img.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            region.imageSubresource.layerCount = 1;
            region.imageExtent = {4, 4, 1};
            vkCmdCopyImageToBuffer(cb, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   buf.buffer, 1, &region);
            ok = submit();
            EXPECT(ok, "D16 depth-aspect clear/copy-to-buffer submits");
            if (ok) {
                bool match = true;
                for (uint32_t i = 0; i < 16; ++i) {
                    uint16_t v = 0;
                    std::memcpy(&v, buf.mapped + 2 * i, 2);
                    if (v != 0x4000u) match = false;
                }
                EXPECT(match, "D16 depth-aspect clear writes 0.25 unorm");
            }
        }
        // Buffer -> image depth-aspect upload and readback roundtrip.
        if (ok) {
            for (uint32_t i = 0; i < 16; ++i) {
                const uint16_t v = static_cast<uint16_t>(0x1000u + i);
                std::memcpy(buf.mapped + 2 * i, &v, 2);
            }
            VkMappedMemoryRange flush{};
            flush.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            flush.memory = buf.memory;
            flush.offset = 0;
            flush.size = VK_WHOLE_SIZE;
            if (vkFlushMappedMemoryRanges(ctx.device, 1, &flush) !=
                VK_SUCCESS)
                ok = false;
        }
        if (ok && begin()) {
            image_barrier(img.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_TRANSFER_READ_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            region.imageSubresource.layerCount = 1;
            region.imageExtent = {4, 4, 1};
            vkCmdCopyBufferToImage(cb, buf.buffer, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &region);
            image_barrier(img.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_TRANSFER_READ_BIT);
            vkCmdCopyImageToBuffer(cb, img.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   buf.buffer, 1, &region);
            ok = submit();
            EXPECT(ok, "D16 depth-aspect copy roundtrip submits");
            if (ok) {
                bool match = true;
                for (uint32_t i = 0; i < 16; ++i) {
                    uint16_t v = 0;
                    std::memcpy(&v, buf.mapped + 2 * i, 2);
                    if (v != (0x1000u + i)) match = false;
                }
                EXPECT(match, "D16 depth-aspect buffer<->image preserves data");
            }
        }
        destroy_buffer(&buf);
        destroy_image(&img);
    }

    vkDestroyCommandPool(ctx.device, pool, nullptr);
    return g_failures == failures_before;
}

bool test_separate_stencil_usage(Ctx& ctx) {
    const int failures_before = g_failures;
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = 0;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateCommandPool(ctx.device, &pci, nullptr, &pool),
                  VK_SUCCESS, "separate stencil usage command pool");
    VkCommandBufferAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (pool) {
        EXPECT_RESULT(vkAllocateCommandBuffers(ctx.device, &cai, &cb),
                      VK_SUCCESS, "separate stencil usage command buffer");
    }
    auto begin = [&]() {
        if (!cb) return false;
        if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        return vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS;
    };
    struct OwnedImage {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };
    auto make_info = [](VkFormat fmt, VkImageUsageFlags usage,
                        const VkImageStencilUsageCreateInfo* su) {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.pNext = su;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        return ii;
    };
    auto create_image = [&](VkFormat fmt, VkImageUsageFlags usage,
                            const VkImageStencilUsageCreateInfo* su,
                            OwnedImage* out) {
        VkImageCreateInfo ii = make_info(fmt, usage, su);
        VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &out->image);
        return r;
    };
    auto bind_image = [&](OwnedImage* img) {
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx.device, img->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(ctx.device, &mai, nullptr, &img->memory) !=
            VK_SUCCESS)
            return false;
        return vkBindImageMemory(ctx.device, img->image, img->memory, 0) ==
               VK_SUCCESS;
    };
    auto destroy_image = [&](OwnedImage* img) {
        if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
        if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
        *img = OwnedImage{};
    };
    struct OwnedBuffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };
    auto make_buffer = [&](VkDeviceSize size, VkBufferUsageFlags usage,
                           OwnedBuffer* out) {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = size;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(ctx.device, &bi, nullptr, &out->buffer) !=
            VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, out->buffer, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory) !=
            VK_SUCCESS)
            return false;
        return vkBindBufferMemory(ctx.device, out->buffer, out->memory, 0) ==
               VK_SUCCESS;
    };
    auto destroy_buffer = [&](OwnedBuffer* b) {
        if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
        if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
        *b = OwnedBuffer{};
    };
    const VkFormat ds_fmts[] = {VK_FORMAT_D24_UNORM_S8_UINT,
                                VK_FORMAT_D32_SFLOAT_S8_UINT};
    const VkImageUsageFlags depth_usage =
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    const VkImageUsageFlags stencil_usage =
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;

    // Positive create/view/query matrix on the default 1.3 device (core 1.2
    // allows VkImageStencilUsageCreateInfo without the extension enabled).
    for (VkFormat fmt : ds_fmts) {
        VkImageStencilUsageCreateInfo su{};
        su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
        su.stencilUsage = stencil_usage;
        OwnedImage img;
        EXPECT_RESULT(create_image(fmt, depth_usage, &su, &img),
                      VK_SUCCESS,
                      "separate stencil usage image created on core 1.2");
        if (img.image) {
            auto make_view = [&](VkImageAspectFlags aspect,
                                 VkImageUsageFlags override_usage,
                                 bool with_override, VkImageView* out) {
                VkImageViewUsageCreateInfo vi_usage{};
                vi_usage.sType =
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
                vi_usage.usage = override_usage;
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.pNext = with_override ? &vi_usage : nullptr;
                vi.image = img.image;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vi.format = fmt;
                vi.subresourceRange = {aspect, 0, 1, 0, 1};
                *out = VK_NULL_HANDLE;
                return vkCreateImageView(ctx.device, &vi, nullptr, out);
            };
            VkImageView v = VK_NULL_HANDLE;
            EXPECT_RESULT(make_view(VK_IMAGE_ASPECT_DEPTH_BIT, 0, false, &v),
                          VK_SUCCESS, "depth-only view implicit usage");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            v = VK_NULL_HANDLE;
            EXPECT_RESULT(
                make_view(VK_IMAGE_ASPECT_STENCIL_BIT, 0, false, &v),
                VK_SUCCESS, "stencil-only view implicit usage");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            v = VK_NULL_HANDLE;
            EXPECT_RESULT(
                make_view(VK_IMAGE_ASPECT_DEPTH_BIT |
                              VK_IMAGE_ASPECT_STENCIL_BIT,
                          0, false, &v),
                VK_SUCCESS, "combined view implicit usage intersection");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            v = VK_NULL_HANDLE;
            EXPECT_RESULT(
                make_view(VK_IMAGE_ASPECT_STENCIL_BIT,
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT, true, &v),
                VK_SUCCESS,
                "stencil view override subset of stencilUsage accepted");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            v = VK_NULL_HANDLE;
            EXPECT_RESULT(
                make_view(VK_IMAGE_ASPECT_STENCIL_BIT,
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT, true, &v),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "stencil view override using depth-only usage rejected");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            v = VK_NULL_HANDLE;
            EXPECT_RESULT(
                make_view(VK_IMAGE_ASPECT_DEPTH_BIT,
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT, true, &v),
                VK_SUCCESS,
                "depth view override subset of image usage accepted");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            v = VK_NULL_HANDLE;
            EXPECT_RESULT(
                make_view(VK_IMAGE_ASPECT_DEPTH_BIT,
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT, true, &v),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "depth view override using stencil-only usage rejected");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            v = VK_NULL_HANDLE;
            EXPECT_RESULT(
                make_view(VK_IMAGE_ASPECT_DEPTH_BIT |
                              VK_IMAGE_ASPECT_STENCIL_BIT,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                          true, &v),
                VK_SUCCESS, "combined view override subset of intersection");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            v = VK_NULL_HANDLE;
            EXPECT_RESULT(
                make_view(VK_IMAGE_ASPECT_DEPTH_BIT |
                              VK_IMAGE_ASPECT_STENCIL_BIT,
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT, true, &v),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "combined view override with stencil-absent bit rejected");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            v = VK_NULL_HANDLE;
            EXPECT_RESULT(
                make_view(VK_IMAGE_ASPECT_DEPTH_BIT |
                              VK_IMAGE_ASPECT_STENCIL_BIT,
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT, true, &v),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "combined view override with depth-absent bit rejected");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
        }
        destroy_image(&img);

        VkImageStencilUsageCreateInfo su_ext{};
        su_ext.sType =
            VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO_EXT;
        su_ext.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        OwnedImage alias_img;
        EXPECT_RESULT(create_image(fmt,
                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                   &su_ext, &alias_img),
                      VK_SUCCESS,
                      "VkImageStencilUsageCreateInfoEXT alias accepted");
        destroy_image(&alias_img);

        VkPhysicalDeviceImageFormatInfo2 qinfo{};
        qinfo.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        qinfo.pNext = &su;
        qinfo.format = fmt;
        qinfo.type = VK_IMAGE_TYPE_2D;
        qinfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        qinfo.usage = depth_usage;
        VkImageFormatProperties2 qprops{};
        qprops.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &qinfo,
                                                       &qprops),
            VK_SUCCESS, "image format query with stencilUsage accepted");
    }

    // Zero stencilUsage is spec-legal; the stencil aspect has no usable
    // view/transfer and is rejected loudly at use time.
    {
        VkImageStencilUsageCreateInfo su{};
        su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
        su.stencilUsage = 0;
        OwnedImage zero_img;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &su, &zero_img),
            VK_SUCCESS, "zero stencilUsage image creation accepted");
        if (zero_img.image) {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = zero_img.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_D24_UNORM_S8_UINT;
            vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            VkImageView v = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImageView(ctx.device, &vi, nullptr, &v),
                          VK_SUCCESS,
                          "depth-only view with zero stencilUsage accepted");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
            v = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImageView(ctx.device, &vi, nullptr, &v),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "stencil-only view with zero stencilUsage rejected");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            vi.subresourceRange.aspectMask =
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
            v = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImageView(ctx.device, &vi, nullptr, &v),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "combined view with zero stencilUsage rejected");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
        }
        destroy_image(&zero_img);
    }

    // Negative pNext / format / aspect / usage matrix.
    {
        VkImageStencilUsageCreateInfo su{};
        su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        const VkFormat bad_formats[] = {
            VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_D16_UNORM, VK_FORMAT_X8_D24_UNORM_PACK32,
            VK_FORMAT_S8_UINT};
        for (VkFormat fmt : bad_formats) {
            OwnedImage img;
            EXPECT_RESULT(create_image(fmt,
                                       VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                       &su, &img),
                          VK_ERROR_FORMAT_NOT_SUPPORTED,
                          "stencilUsage requires combined depth+stencil format");
            EXPECT(img.image == VK_NULL_HANDLE,
                   "rejected image handle remains null");
            destroy_image(&img);
        }
        VkImageStencilUsageCreateInfo su2 = su;
        su.pNext = &su2;
        OwnedImage img;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &su,
                         &img),
            VK_ERROR_INITIALIZATION_FAILED,
            "duplicate VkImageStencilUsageCreateInfo rejected");
        destroy_image(&img);
        su.pNext = nullptr;
        VkBaseInStructure unknown{};
        unknown.sType = static_cast<VkStructureType>(0x7fff0001);
        su.pNext = &unknown;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &su,
                         &img),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "unknown structure after VkImageStencilUsageCreateInfo rejected");
        destroy_image(&img);
        su.pNext = &su;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &su,
                         &img),
            VK_ERROR_INITIALIZATION_FAILED,
            "cyclic VkImageStencilUsageCreateInfo chain rejected");
        destroy_image(&img);
        su.pNext = nullptr;
        su.stencilUsage = static_cast<VkImageUsageFlags>(0x80000000u);
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &su,
                         &img),
            VK_ERROR_INITIALIZATION_FAILED,
            "invalid stencilUsage flag bits rejected");
        destroy_image(&img);
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                         &su, &img),
            VK_ERROR_INITIALIZATION_FAILED,
            "stencilUsage TRANSIENT with transfer bit rejected (VUID 02539)");
        destroy_image(&img);
        su.stencilUsage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &su, &img),
            VK_SUCCESS, "stencilUsage without DS/transient relation accepted");
        destroy_image(&img);
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &su, &img),
            VK_ERROR_INITIALIZATION_FAILED,
            "stencilUsage DS mismatch rejected (VUID 02796)");
        destroy_image(&img);
        su.stencilUsage = 0;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &su,
                         &img),
            VK_ERROR_INITIALIZATION_FAILED,
            "usage DS with stencilUsage lacking DS rejected (VUID 02795)");
        destroy_image(&img);
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
                         &su, &img),
            VK_ERROR_INITIALIZATION_FAILED,
            "usage TRANSIENT with stencilUsage lacking TRANSIENT rejected "
            "(VUID 02797)");
        destroy_image(&img);
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &su,
                         &img),
            VK_ERROR_INITIALIZATION_FAILED,
            "stencilUsage TRANSIENT with usage lacking TRANSIENT rejected "
            "(VUID 02798)");
        destroy_image(&img);
        const VkImageUsageFlags unsupported_bits[] = {
            VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_STORAGE_BIT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
        for (VkImageUsageFlags bit : unsupported_bits) {
            su.stencilUsage = bit;
            EXPECT_RESULT(
                create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             &su, &img),
                VK_ERROR_FORMAT_NOT_SUPPORTED,
                "unsupported stencilUsage format bit rejected");
            destroy_image(&img);
        }
    }

    // Query path validation and no-write failures.
    {
        VkImageStencilUsageCreateInfo su{};
        su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VkPhysicalDeviceImageFormatInfo2 qi{};
        qi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        qi.pNext = &su;
        qi.format = VK_FORMAT_D24_UNORM_S8_UINT;
        qi.type = VK_IMAGE_TYPE_2D;
        qi.tiling = VK_IMAGE_TILING_OPTIMAL;
        qi.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VkImageFormatProperties2 out{};
        out.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        out.imageFormatProperties.maxMipLevels = 0x12345678u;
        auto query = [&]() {
            return vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &qi,
                                                              &out);
        };
        VkImageStencilUsageCreateInfo su2 = su;
        su.pNext = &su2;
        EXPECT_RESULT(query(), VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate stencilUsage in query pNext rejected");
        EXPECT(out.imageFormatProperties.maxMipLevels == 0x12345678u,
               "rejected query leaves output untouched");
        su.pNext = &su;
        EXPECT_RESULT(query(), VK_ERROR_INITIALIZATION_FAILED,
                      "cyclic stencilUsage query pNext rejected");
        su.pNext = nullptr;
        qi.format = VK_FORMAT_R8G8B8A8_UNORM;
        EXPECT_RESULT(query(), VK_ERROR_FORMAT_NOT_SUPPORTED,
                      "query stencilUsage on colour format rejected");
        qi.format = VK_FORMAT_D32_SFLOAT;
        EXPECT_RESULT(query(), VK_ERROR_FORMAT_NOT_SUPPORTED,
                      "query stencilUsage on depth-only format rejected");
        qi.format = VK_FORMAT_D24_UNORM_S8_UINT;
        su.stencilUsage = static_cast<VkImageUsageFlags>(0x80000000u);
        EXPECT_RESULT(query(), VK_ERROR_INITIALIZATION_FAILED,
                      "query invalid stencilUsage bits rejected");
        su.stencilUsage = VK_IMAGE_USAGE_SAMPLED_BIT;
        qi.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        EXPECT_RESULT(query(), VK_ERROR_FORMAT_NOT_SUPPORTED,
                      "query unsupported stencilUsage bit rejected");
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        qi.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        EXPECT_RESULT(query(), VK_ERROR_INITIALIZATION_FAILED,
                      "query stencilUsage DS mismatch rejected");
        qi.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        qi.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
        EXPECT_RESULT(query(), VK_ERROR_INITIALIZATION_FAILED,
                      "query stencilUsage TRANSIENT mismatch rejected");
        // Positive query with distinct depth/stencil transfer bits.
        qi.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        su.stencilUsage = VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        EXPECT_RESULT(query(), VK_SUCCESS,
                      "query distinct depth/stencil usages accepted");
    }

    // Gating below Vulkan 1.2: extension required, visible and enableable on
    // 1.0/1.1, and query accepts the extension-supported struct.
    for (uint32_t api : {VK_API_VERSION_1_0, VK_API_VERSION_1_1}) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = api;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateInstance(&ici, nullptr, &inst), VK_SUCCESS,
                      "pre-1.2 gating instance created");
        if (!inst) continue;
        uint32_t pn = 1;
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        vkEnumeratePhysicalDevices(inst, &pn, &pd);
        uint32_t ec = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> exts(ec);
        if (ec)
            vkEnumerateDeviceExtensionProperties(pd, nullptr, &ec,
                                                 exts.data());
        bool advertised = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_separate_stencil_usage") == 0)
                advertised = e.specVersion == 1;
        EXPECT(advertised,
               "VK_EXT_separate_stencil_usage advertised spec 1 pre-1.2");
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
        VkDevice dev_no = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(pd, &dci, nullptr, &dev_no),
                      VK_SUCCESS, "pre-1.2 device without extension created");
        VkImageStencilUsageCreateInfo su{};
        su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.pNext = &su;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_D24_UNORM_S8_UINT;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (dev_no) {
            VkImage img = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImage(dev_no, &ii, nullptr, &img),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "pre-1.2 image stencilUsage requires extension");
            EXPECT(img == VK_NULL_HANDLE,
                   "gated image handle remains null");
            vkDestroyDevice(dev_no, nullptr);
        }
        const char* ext_name[] = {"VK_EXT_separate_stencil_usage"};
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = ext_name;
        VkDevice dev_ext = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(pd, &dci, nullptr, &dev_ext),
                      VK_SUCCESS,
                      "pre-1.2 device with separate stencil extension created");
        if (dev_ext) {
            VkImage img = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImage(dev_ext, &ii, nullptr, &img),
                          VK_SUCCESS,
                          "pre-1.2 extension-enabled image stencilUsage "
                          "accepted");
            if (img) vkDestroyImage(dev_ext, img, nullptr);
            vkDestroyDevice(dev_ext, nullptr);
        }
        VkPhysicalDeviceImageFormatInfo2 qi{};
        qi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        qi.pNext = &su;
        qi.format = VK_FORMAT_D24_UNORM_S8_UINT;
        qi.type = VK_IMAGE_TYPE_2D;
        qi.tiling = VK_IMAGE_TILING_OPTIMAL;
        qi.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        VkImageFormatProperties2 qp{};
        qp.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties2(pd, &qi, &qp),
            VK_SUCCESS,
            "pre-1.2 query accepts advertised stencilUsage struct");
        vkDestroyInstance(inst, nullptr);
    }

    // View aspect usage reaches descriptors.
    {
        OwnedImage img_stencil_no_input;
        OwnedImage img_stencil_input;
        VkImageStencilUsageCreateInfo su{};
        su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                         &su, &img_stencil_no_input),
            VK_SUCCESS, "descriptor test image without stencil input created");
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        EXPECT_RESULT(
            create_image(VK_FORMAT_D24_UNORM_S8_UINT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                         &su, &img_stencil_input),
            VK_SUCCESS, "descriptor test image with stencil input created");
        if (img_stencil_no_input.image && img_stencil_input.image) {
            EXPECT(bind_image(&img_stencil_no_input) &&
                       bind_image(&img_stencil_input),
                   "descriptor test images bound");
            auto make_aspect_view = [&](VkImage image,
                                        VkImageAspectFlags aspect) {
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = image;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vi.format = VK_FORMAT_D24_UNORM_S8_UINT;
                vi.subresourceRange = {aspect, 0, 1, 0, 1};
                VkImageView v = VK_NULL_HANDLE;
                vkCreateImageView(ctx.device, &vi, nullptr, &v);
                return v;
            };
            VkImageView s_no = make_aspect_view(
                img_stencil_no_input.image, VK_IMAGE_ASPECT_STENCIL_BIT);
            VkImageView s_yes = make_aspect_view(
                img_stencil_input.image, VK_IMAGE_ASPECT_STENCIL_BIT);
            VkImageView d_yes = make_aspect_view(
                img_stencil_input.image, VK_IMAGE_ASPECT_DEPTH_BIT);
            EXPECT(s_no != VK_NULL_HANDLE && s_yes != VK_NULL_HANDLE &&
                       d_yes != VK_NULL_HANDLE,
                   "descriptor aspect views created");
            VkDescriptorSetLayoutBinding lb{};
            lb.binding = 0;
            lb.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
            lb.descriptorCount = 1;
            lb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            VkDescriptorSetLayoutCreateInfo dli{};
            dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dli.bindingCount = 1;
            dli.pBindings = &lb;
            VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
            VkDescriptorPoolSize ps{
                VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1};
            VkDescriptorPoolCreateInfo dpci{};
            dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            dpci.maxSets = 1;
            dpci.poolSizeCount = 1;
            dpci.pPoolSizes = &ps;
            VkDescriptorPool dpool = VK_NULL_HANDLE;
            VkDescriptorSet dset = VK_NULL_HANDLE;
            if (vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr,
                                            &dsl) == VK_SUCCESS &&
                vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &dpool) ==
                    VK_SUCCESS) {
                VkDescriptorSetAllocateInfo dsai{};
                dsai.sType =
                    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                dsai.descriptorPool = dpool;
                dsai.descriptorSetCount = 1;
                dsai.pSetLayouts = &dsl;
                vkAllocateDescriptorSets(ctx.device, &dsai, &dset);
            }
            if (dset) {
                auto update = [&](VkImageView view) {
                    VkDescriptorImageInfo dii{};
                    dii.imageView = view;
                    dii.imageLayout =
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                    VkWriteDescriptorSet w{};
                    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    w.dstSet = dset;
                    w.dstBinding = 0;
                    w.descriptorCount = 1;
                    w.descriptorType =
                        VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
                    w.pImageInfo = &dii;
                    return capture_stderr([&] {
                        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
                    });
                };
                EXPECT(!update(s_no).empty(),
                       "stencil-only input descriptor without stencilUsage "
                       "INPUT rejected");
                EXPECT(update(s_yes).empty(),
                       "stencil-only input descriptor with stencilUsage "
                       "INPUT accepted");
                EXPECT(update(d_yes).empty(),
                       "depth-only input descriptor with image INPUT accepted");
            }
            if (dpool) vkDestroyDescriptorPool(ctx.device, dpool, nullptr);
            if (dsl)
                vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
            if (s_no) vkDestroyImageView(ctx.device, s_no, nullptr);
            if (s_yes) vkDestroyImageView(ctx.device, s_yes, nullptr);
            if (d_yes) vkDestroyImageView(ctx.device, d_yes, nullptr);
        }
        destroy_image(&img_stencil_no_input);
        destroy_image(&img_stencil_input);
    }

    // Transfer, clear and barrier validation use the aspect-specific usage.
    if (cb) {
        OwnedBuffer buf;
        make_buffer(8 * 8 * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buf);
        struct Case {
            VkImageUsageFlags usage;
            VkImageUsageFlags stencil;
        };
        const Case cases[] = {
            {VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT},
            {VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT},
            {VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT},
            {VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT},
        };
        for (const Case& tc : cases) {
            OwnedImage img;
            VkImageStencilUsageCreateInfo su{};
            su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
            su.stencilUsage = tc.stencil;
            EXPECT_RESULT(
                create_image(VK_FORMAT_D24_UNORM_S8_UINT, tc.usage, &su,
                             &img),
                VK_SUCCESS, "command validation image created");
            if (!img.image || !bind_image(&img) || !begin()) {
                destroy_image(&img);
                continue;
            }
            VkClearDepthStencilValue clear{0.25f, 0x5A};
            VkImageSubresourceRange depth_range{
                VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            VkImageSubresourceRange stencil_range{
                VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
            VkImageSubresourceRange both_range{
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0,
                1, 0, 1};
            auto clear_err = [&](VkImageSubresourceRange range) {
                return capture_stderr([&] {
                    vkCmdClearDepthStencilImage(
                        cb, img.image, VK_IMAGE_LAYOUT_GENERAL, &clear, 1,
                        &range);
                });
            };
            const bool depth_tdst =
                (tc.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0;
            const bool stencil_tdst =
                (tc.stencil & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0;
            EXPECT(clear_err(depth_range).empty() == depth_tdst,
                   "depth clear follows image usage TRANSFER_DST");
            EXPECT(clear_err(stencil_range).empty() == stencil_tdst,
                   "stencil clear follows stencilUsage TRANSFER_DST");
            EXPECT(clear_err(both_range).empty() ==
                       (depth_tdst && stencil_tdst),
                   "combined clear requires both aspect transfer usage");

            auto copy_err = [&](VkImageAspectFlags aspect) {
                VkBufferImageCopy region{};
                region.imageSubresource.aspectMask = aspect;
                region.imageSubresource.layerCount = 1;
                region.imageExtent = {8, 8, 1};
                return capture_stderr([&] {
                    vkCmdCopyImageToBuffer(
                        cb, img.image, VK_IMAGE_LAYOUT_GENERAL, buf.buffer,
                        1, &region);
                });
            };
            const bool depth_tsrc =
                (tc.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
            const bool stencil_tsrc =
                (tc.stencil & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
            EXPECT(copy_err(VK_IMAGE_ASPECT_DEPTH_BIT).empty() ==
                       depth_tsrc,
                   "depth copy-to-buffer follows image usage TRANSFER_SRC");
            EXPECT(copy_err(VK_IMAGE_ASPECT_STENCIL_BIT).empty() ==
                       stencil_tsrc,
                   "stencil copy-to-buffer follows stencilUsage TRANSFER_SRC");
            auto barrier_err = [&](VkImageAspectFlags aspect) {
                VkImageMemoryBarrier b{};
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = img.image;
                b.subresourceRange = {aspect, 0, 1, 0, 1};
                return capture_stderr([&] {
                    vkCmdPipelineBarrier(
                        cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                        0, nullptr, 1, &b);
                });
            };
            const bool depth_read =
                (tc.usage & (VK_IMAGE_USAGE_SAMPLED_BIT |
                             VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) != 0;
            const bool stencil_read =
                (tc.stencil &
                 (VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) != 0;
            EXPECT(barrier_err(VK_IMAGE_ASPECT_DEPTH_BIT).empty() ==
                       depth_read,
                   "depth SHADER_READ_ONLY barrier follows image usage");
            EXPECT(barrier_err(VK_IMAGE_ASPECT_STENCIL_BIT).empty() ==
                       stencil_read,
                   "stencil SHADER_READ_ONLY barrier follows stencilUsage");
            EXPECT(barrier_err(VK_IMAGE_ASPECT_DEPTH_BIT |
                               VK_IMAGE_ASPECT_STENCIL_BIT)
                           .empty() == (depth_read && stencil_read),
                   "combined SHADER_READ_ONLY barrier requires both usages");
            vkEndCommandBuffer(cb);
            destroy_image(&img);
        }
        destroy_buffer(&buf);
    }

    if (pool) vkDestroyCommandPool(ctx.device, pool, nullptr);
    return g_failures == failures_before;
}

bool test_pipeline_properties(Ctx& ctx) {
    // VK_EXT_pipeline_properties validation matrix: metadata/feature query,
    // pPipelineInfo/pPipelineProperties negative inputs, required null-output
    // rejection (VUID-vkGetPipelinePropertiesEXT-pPipelineProperties-06739
    // has no NULL validation-only form), output pNext termination rules,
    // extension/feature gating and device ownership, identifier stability
    // and per-pipeline uniqueness across repeated/identical create infos.
    const int failures_before = g_failures;
    uint32_t n = 0;
    EXPECT(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                nullptr) == VK_SUCCESS && n > 0,
           "pipeline-properties extension enumeration count");
    std::vector<VkExtensionProperties> exts(n);
    EXPECT(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                exts.data()) == VK_SUCCESS,
           "pipeline-properties extension enumeration");
    uint32_t pp_count = 0;
    bool pp_spec1 = false;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName, "VK_EXT_pipeline_properties") == 0) {
            ++pp_count;
            pp_spec1 = e.specVersion == 1;
        }
    }
    EXPECT(pp_count == 1 && pp_spec1,
           "VK_EXT_pipeline_properties advertised once at spec version 1");
    {
        VkPhysicalDevicePipelinePropertiesFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &feat;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(feat.pipelinePropertiesIdentifier == VK_TRUE,
               "pipelinePropertiesIdentifier queried true");
    }

    auto make_spirv = [](uint32_t local_x) {
        std::vector<uint32_t> w;
        auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
            w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
            w.insert(w.end(), args.begin(), args.end());
        };
        w = {0x07230203u, 0x00010000u, 0u, 9u, 0u};
        ins(17, {1});                 // OpCapability Shader
        ins(14, {0, 1});              // OpMemoryModel Logical GLSL450
        ins(15, {5, 4, 0x6e69616du}); // OpEntryPoint GLCompute %main
        ins(16, {4, 17, local_x, 1u, 1u});  // OpExecutionMode LocalSize
        ins(19, {1});                 // OpTypeVoid
        ins(33, {2, 1});              // OpTypeFunction
        ins(54, {1, 4, 0, 2});        // OpFunction %void %main
        ins(248, {5});                // OpLabel
        ins(253, {});                 // OpReturn
        ins(56, {});                  // OpFunctionEnd
        return w;
    };
    auto create_pipeline = [&](VkDevice dev, uint32_t local_x,
                               VkPipeline* out) {
        *out = VK_NULL_HANDLE;
        const std::vector<uint32_t> spv = make_spirv(local_x);
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv.size() * sizeof(uint32_t);
        smi.pCode = spv.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &smi, nullptr, &mod) != VK_SUCCESS ||
            !mod)
            return false;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        if (vkCreatePipelineLayout(dev, &pli, nullptr, &layout) !=
                VK_SUCCESS ||
            !layout) {
            vkDestroyShaderModule(dev, mod, nullptr);
            return false;
        }
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        const VkResult rr = vkCreateComputePipelines(
            dev, VK_NULL_HANDLE, 1, &cpi, nullptr, out);
        vkDestroyPipelineLayout(dev, layout, nullptr);
        vkDestroyShaderModule(dev, mod, nullptr);
        return rr == VK_SUCCESS && *out != VK_NULL_HANDLE;
    };

    VkPipeline pipe1 = VK_NULL_HANDLE;
    VkPipeline pipe2 = VK_NULL_HANDLE;
    VkPipeline pipe3 = VK_NULL_HANDLE;
    EXPECT(create_pipeline(ctx.device, 1, &pipe1),
           "pipeline-properties baseline pipeline 1 created");
    EXPECT(create_pipeline(ctx.device, 1, &pipe2),
           "pipeline-properties baseline pipeline 2 (same create info) "
           "created");
    EXPECT(create_pipeline(ctx.device, 2, &pipe3),
           "pipeline-properties baseline pipeline 3 (different shader) "
           "created");

    VkPipelineInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_EXT;
    info.pipeline = pipe1;
    auto make_out = []() {
        VkPipelinePropertiesIdentifierEXT out{};
        out.sType =
            VK_STRUCTURE_TYPE_PIPELINE_PROPERTIES_IDENTIFIER_EXT;
        return out;
    };
    auto sentinel_out = [&]() {
        VkPipelinePropertiesIdentifierEXT out = make_out();
        std::memset(out.pipelineIdentifier, 0xA5, sizeof out.pipelineIdentifier);
        return out;
    };
    auto unchanged = [](const VkPipelinePropertiesIdentifierEXT& out) {
        for (uint32_t i = 0; i < VK_UUID_SIZE; ++i)
            if (out.pipelineIdentifier[i] != 0xA5u) return false;
        return true;
    };
    auto query = [&](VkDevice dev, const VkPipelineInfoEXT* pinfo,
                     VkPipelinePropertiesIdentifierEXT* out) {
        return vkGetPipelinePropertiesEXT(
            dev, pinfo, reinterpret_cast<VkBaseOutStructure*>(out));
    };

    VkPipelinePropertiesIdentifierEXT id1 = sentinel_out();
    EXPECT(query(ctx.device, &info, &id1) == VK_SUCCESS,
           "valid pipeline properties query succeeds");
    bool nonzero = false;
    for (uint32_t i = 0; i < VK_UUID_SIZE; ++i)
        if (id1.pipelineIdentifier[i] != 0) nonzero = true;
    EXPECT(nonzero, "pipeline identifier has non-zero bytes");
    VkPipelinePropertiesIdentifierEXT id1_repeat = sentinel_out();
    EXPECT(query(ctx.device, &info, &id1_repeat) == VK_SUCCESS &&
               std::memcmp(id1.pipelineIdentifier,
                           id1_repeat.pipelineIdentifier, VK_UUID_SIZE) == 0,
           "repeated identifier query for same pipeline is stable");
    info.pipeline = pipe2;
    VkPipelinePropertiesIdentifierEXT id2 = sentinel_out();
    EXPECT(query(ctx.device, &info, &id2) == VK_SUCCESS &&
               std::memcmp(id1.pipelineIdentifier, id2.pipelineIdentifier,
                           VK_UUID_SIZE) != 0,
           "identical create-info pipelines have distinct identifiers");
    info.pipeline = pipe3;
    VkPipelinePropertiesIdentifierEXT id3 = sentinel_out();
    EXPECT(query(ctx.device, &info, &id3) == VK_SUCCESS &&
               std::memcmp(id1.pipelineIdentifier, id3.pipelineIdentifier,
                           VK_UUID_SIZE) != 0 &&
               std::memcmp(id2.pipelineIdentifier, id3.pipelineIdentifier,
                           VK_UUID_SIZE) != 0,
           "different shader pipeline has distinct identifier");
    info.pipeline = pipe1;

    // Input pPipelineInfo validation.
    {
        VkPipelinePropertiesIdentifierEXT out = sentinel_out();
        EXPECT(query(ctx.device, nullptr, &out) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   unchanged(out),
               "null pPipelineInfo rejected without output write");
        VkPipelineInfoEXT bad = info;
        bad.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        out = sentinel_out();
        EXPECT(query(ctx.device, &bad, &out) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   unchanged(out),
               "bad pPipelineInfo sType rejected without output write");
        VkBaseInStructure dummy{};
        dummy.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_EXT;
        bad = info;
        bad.pNext = &dummy;
        out = sentinel_out();
        EXPECT(query(ctx.device, &bad, &out) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   unchanged(out),
               "non-null pPipelineInfo pNext rejected without output write");
        bad = info;
        bad.pipeline = VK_NULL_HANDLE;
        out = sentinel_out();
        EXPECT(query(ctx.device, &bad, &out) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   unchanged(out),
               "null pipeline rejected without output write");
        bad = info;
        bad.pipeline = reinterpret_cast<VkPipeline>(ctx.queue);
        out = sentinel_out();
        EXPECT(query(ctx.device, &bad, &out) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   unchanged(out),
               "non-pipeline handle rejected without output write");
        VkPipeline destroyed = pipe3;
        vkDestroyPipeline(ctx.device, destroyed, nullptr);
        pipe3 = VK_NULL_HANDLE;
        bad = info;
        bad.pipeline = destroyed;
        out = sentinel_out();
        EXPECT(query(ctx.device, &bad, &out) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   unchanged(out),
               "destroyed pipeline handle rejected without output write");
    }

    // Output pPipelineProperties validation: NULL is not accepted, caller
    // must supply sType=VK_STRUCTURE_TYPE_PIPELINE_PROPERTIES_IDENTIFIER_EXT
    // and pNext=NULL, and failures never write the identifier bytes.
    {
        EXPECT(vkGetPipelinePropertiesEXT(ctx.device, &info, nullptr) ==
                   VK_ERROR_INITIALIZATION_FAILED,
               "null pPipelineProperties rejected (no validation-only mode)");
        VkPipelinePropertiesIdentifierEXT out = sentinel_out();
        out.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_EXT;
        EXPECT(query(ctx.device, &info, &out) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   unchanged(out),
               "bad output sType rejected without writing identifier");
        VkPipelinePropertiesIdentifierEXT duplicate = make_out();
        out = sentinel_out();
        out.pNext = &duplicate;
        EXPECT(query(ctx.device, &info, &out) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   unchanged(out),
               "duplicate identifier in output pNext rejected");
        VkBaseOutStructure unknown{};
        unknown.sType = static_cast<VkStructureType>(0x7fff0101);
        out = sentinel_out();
        out.pNext = &unknown;
        EXPECT(query(ctx.device, &info, &out) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   unchanged(out),
               "unknown output pNext structure rejected");
        out = sentinel_out();
        out.pNext = reinterpret_cast<VkBaseOutStructure*>(&out);
        EXPECT(query(ctx.device, &info, &out) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   unchanged(out),
               "cyclic output pNext chain rejected");
    }

    // Feature/extension gating and extension-only device behavior.
    {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo base{};
        base.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        base.queueCreateInfoCount = 1;
        base.pQueueCreateInfos = &qci;
        const char* ext[] = {"VK_EXT_pipeline_properties"};
        VkPhysicalDevicePipelinePropertiesFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
        feat.pipelinePropertiesIdentifier = VK_TRUE;

        VkDeviceCreateInfo probe = base;
        probe.pNext = &feat;
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &probe, nullptr, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "feature true without extension rejected");
        if (bad) vkDestroyDevice(bad, nullptr);
        feat.pipelinePropertiesIdentifier = static_cast<VkBool32>(2);
        probe = base;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = ext;
        probe.pNext = &feat;
        bad = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &probe, nullptr, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "non-boolean pipelinePropertiesIdentifier rejected");
        if (bad) vkDestroyDevice(bad, nullptr);
        feat.pipelinePropertiesIdentifier = VK_TRUE;

        // Extension-only device: command resolves but queries require feature.
        probe = base;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &probe, nullptr, &ext_only),
                      VK_SUCCESS, "extension-only pipeline-properties device");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(ext_only,
                                       "vkGetPipelinePropertiesEXT") !=
                       nullptr,
                   "pipeline-properties command resolves with extension");
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT(create_pipeline(ext_only, 1, &p),
                   "extension-only device pipeline created");
            VkPipelineInfoEXT ei{};
            ei.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_EXT;
            ei.pipeline = p;
            VkPipelinePropertiesIdentifierEXT out = sentinel_out();
            EXPECT(query(ext_only, &ei, &out) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       unchanged(out),
                   "extension-only device query requires "
                   "pipelinePropertiesIdentifier feature");
            if (p) vkDestroyPipeline(ext_only, p, nullptr);
            vkDestroyDevice(ext_only, nullptr);
        }

        // Device without extension: command not resolvable through proc addr
        // and direct calls fail extension gating without writing output.
        VkDevice noext = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &base, nullptr, &noext),
                      VK_SUCCESS, "plain device for pipeline-properties "
                      "gating");
        if (noext) {
            EXPECT(vkGetDeviceProcAddr(noext,
                                       "vkGetPipelinePropertiesEXT") ==
                       nullptr,
                   "pipeline-properties command does not resolve without "
                   "extension");
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT(create_pipeline(noext, 1, &p),
                   "plain device pipeline created");
            VkPipelineInfoEXT ni{};
            ni.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_EXT;
            ni.pipeline = p;
            VkPipelinePropertiesIdentifierEXT out = sentinel_out();
            EXPECT(query(noext, &ni, &out) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       unchanged(out),
                   "query without extension rejected without output write");
            if (p) vkDestroyPipeline(noext, p, nullptr);
            vkDestroyDevice(noext, nullptr);
        }

        // Wrong device ownership with extension and feature enabled.
        probe = base;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = ext;
        probe.pNext = &feat;
        VkDevice other = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &probe, nullptr, &other),
                      VK_SUCCESS,
                      "second feature-enabled pipeline-properties device");
        if (other) {
            VkPipelinePropertiesIdentifierEXT out = sentinel_out();
            EXPECT(query(other, &info, &out) ==
                           VK_ERROR_INITIALIZATION_FAILED &&
                       unchanged(out),
                   "pipeline created with another device rejected without "
                   "output write");
            vkDestroyDevice(other, nullptr);
        }
    }

    // A newly created pipeline after destroying an earlier one must not reuse
    // the destroyed pipeline's identifier (monotonic pipeline identity).
    {
        VkPipeline pipe_new = VK_NULL_HANDLE;
        EXPECT(create_pipeline(ctx.device, 1, &pipe_new),
               "replacement pipeline created after destroy");
        VkPipelineInfoEXT ni{};
        ni.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_EXT;
        ni.pipeline = pipe_new;
        VkPipelinePropertiesIdentifierEXT id_new = sentinel_out();
        EXPECT(query(ctx.device, &ni, &id_new) == VK_SUCCESS &&
                   std::memcmp(id3.pipelineIdentifier,
                               id_new.pipelineIdentifier, VK_UUID_SIZE) != 0,
               "replacement pipeline identifier differs from destroyed "
               "pipeline identifier");
        if (pipe_new) vkDestroyPipeline(ctx.device, pipe_new, nullptr);
    }

    if (pipe3) vkDestroyPipeline(ctx.device, pipe3, nullptr);
    if (pipe2) vkDestroyPipeline(ctx.device, pipe2, nullptr);
    if (pipe1) vkDestroyPipeline(ctx.device, pipe1, nullptr);
    return g_failures == failures_before;
}

bool test_subgroup_size_control(Ctx& ctx) {
    // VK_EXT_subgroup_size_control / Vulkan 1.3 subgroup size control
    // validation matrix: metadata/feature/property truthfulness, direct and
    // nested device feature gating, extension-only and core-1.3 devices,
    // required-subgroup-size pNext validation (sType, duplicate, unknown,
    // values, stage restrictions, flag conflict) and full-subgroup local
    // workgroup multiple rules on RefBackend and RTL.
    const int failures_before = g_failures;
    uint32_t n = 0;
    EXPECT_RESULT(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr,
                                                      &n, nullptr),
                  VK_SUCCESS, "subgroup extension enumeration count");
    std::vector<VkExtensionProperties> exts(n);
    EXPECT_RESULT(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr,
                                                      &n, exts.data()),
                  VK_SUCCESS, "subgroup extension enumeration");
    uint32_t matches = 0;
    bool spec2 = false;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_EXT_subgroup_size_control") == 0) {
            ++matches;
            spec2 = e.specVersion == 2;
        }
    }
    EXPECT(matches == 1 && spec2,
           "VK_EXT_subgroup_size_control advertised once at spec version 2");

    {
        VkPhysicalDeviceSubgroupSizeControlFeatures qf{};
        qf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        VkPhysicalDeviceFeatures2 qf2{};
        qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        qf2.pNext = &qf;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
        EXPECT(qf.subgroupSizeControl == VK_TRUE &&
                   qf.computeFullSubgroups == VK_TRUE,
               "subgroupSizeControl/computeFullSubgroups queried true");
        VkPhysicalDeviceSubgroupSizeControlProperties qp{};
        qp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        VkPhysicalDeviceProperties2 qp2{};
        qp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        qp2.pNext = &qp;
        vkGetPhysicalDeviceProperties2(ctx.phys, &qp2);
        EXPECT(qp.minSubgroupSize == 32 && qp.maxSubgroupSize == 32 &&
                   qp.maxComputeWorkgroupSubgroups == 4 &&
                   qp.requiredSubgroupSizeStages ==
                       VK_SHADER_STAGE_COMPUTE_BIT,
               "subgroup size control properties are truthful wave32 compute");
    }

    auto make_dev = [&](const char* ext,
                        const VkPhysicalDeviceSubgroupSizeControlFeatures* feat,
                        bool nested, VkDevice* out) -> VkResult {
        *out = VK_NULL_HANDLE;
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
        dci.enabledExtensionCount = ext ? 1u : 0u;
        dci.ppEnabledExtensionNames = ext ? &ext : nullptr;
        VkPhysicalDeviceFeatures2 wrap{};
        if (feat && nested) {
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = const_cast<VkPhysicalDeviceSubgroupSizeControlFeatures*>(feat);
            dci.pNext = &wrap;
        } else if (feat) {
            dci.pNext = const_cast<VkPhysicalDeviceSubgroupSizeControlFeatures*>(feat);
        }
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };

    VkPhysicalDeviceSubgroupSizeControlFeatures feat_both{};
    feat_both.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
    feat_both.subgroupSizeControl = VK_TRUE;
    feat_both.computeFullSubgroups = VK_TRUE;
    VkPhysicalDeviceSubgroupSizeControlFeatures feat_varying = feat_both;
    feat_varying.computeFullSubgroups = VK_FALSE;
    VkPhysicalDeviceSubgroupSizeControlFeatures feat_full_only = feat_both;
    feat_full_only.subgroupSizeControl = VK_FALSE;

    for (bool nested : {false, true}) {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT_RESULT(make_dev("VK_EXT_subgroup_size_control", &feat_both,
                               nested, &d),
                      VK_SUCCESS,
                      nested ? "nested extension+features device created"
                             : "direct extension+features device created");
        if (d) vkDestroyDevice(d, nullptr);
        d = VK_NULL_HANDLE;
        EXPECT_RESULT(make_dev(nullptr, &feat_both, nested, &d), VK_SUCCESS,
                      nested ? "nested core 1.3 features device created"
                             : "direct core 1.3 features device created");
        if (d) vkDestroyDevice(d, nullptr);
        VkPhysicalDeviceSubgroupSizeControlFeatures bad = feat_both;
        bad.computeFullSubgroups = static_cast<VkBool32>(2);
        VkDevice bad_dev = VK_NULL_HANDLE;
        EXPECT_RESULT(make_dev("VK_EXT_subgroup_size_control", &bad, nested,
                               &bad_dev),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      nested ? "nested non-boolean computeFullSubgroups "
                               "rejected"
                             : "direct non-boolean computeFullSubgroups "
                               "rejected");
        if (bad_dev) vkDestroyDevice(bad_dev, nullptr);
        bad = feat_both;
        bad.subgroupSizeControl = static_cast<VkBool32>(2);
        bad_dev = VK_NULL_HANDLE;
        EXPECT_RESULT(make_dev("VK_EXT_subgroup_size_control", &bad, nested,
                               &bad_dev),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      nested ? "nested non-boolean subgroupSizeControl "
                               "rejected"
                             : "direct non-boolean subgroupSizeControl "
                               "rejected");
        if (bad_dev) vkDestroyDevice(bad_dev, nullptr);
    }

    VkDevice dev_ext_only = VK_NULL_HANDLE;
    VkDevice dev_varying = VK_NULL_HANDLE;
    VkDevice dev_full_only = VK_NULL_HANDLE;
    VkDevice dev_full = VK_NULL_HANDLE;
    EXPECT_RESULT(
        make_dev("VK_EXT_subgroup_size_control", nullptr, false,
                 &dev_ext_only),
        VK_SUCCESS, "extension-only subgroup device created");
    EXPECT_RESULT(
        make_dev("VK_EXT_subgroup_size_control", &feat_varying, false,
                 &dev_varying),
        VK_SUCCESS, "subgroupSizeControl-only device created");
    EXPECT_RESULT(
        make_dev("VK_EXT_subgroup_size_control", &feat_full_only, false,
                 &dev_full_only),
        VK_SUCCESS, "computeFullSubgroups-only device created");
    EXPECT_RESULT(
        make_dev("VK_EXT_subgroup_size_control", &feat_both, false,
                 &dev_full),
        VK_SUCCESS, "full subgroup feature device created");

    auto make_spirv = [](uint32_t local_x) {
        std::vector<uint32_t> w;
        auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
            w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
            w.insert(w.end(), args.begin(), args.end());
        };
        w = {0x07230203u, 0x00010000u, 0u, 9u, 0u};
        ins(17, {1});
        ins(14, {0, 1});
        ins(15, {5, 4, 0x6e69616du});
        ins(16, {4, 17, local_x, 1u, 1u});
        ins(19, {1});
        ins(33, {2, 1});
        ins(54, {1, 4, 0, 2});
        ins(248, {5});
        ins(253, {});
        ins(56, {});
        return w;
    };
    struct DevPipelines {
        VkDevice dev = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkShaderModule mod32 = VK_NULL_HANDLE;
        VkShaderModule mod48 = VK_NULL_HANDLE;
        VkShaderModule mod128 = VK_NULL_HANDLE;
    };
    auto setup_dev = [&](VkDevice dev, DevPipelines* out) -> bool {
        out->dev = dev;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        if (vkCreatePipelineLayout(dev, &pli, nullptr, &out->layout) !=
            VK_SUCCESS)
            return false;
        auto make_module = [&](uint32_t local_x) -> VkShaderModule {
            const std::vector<uint32_t> spv = make_spirv(local_x);
            VkShaderModuleCreateInfo smi{};
            smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smi.codeSize = spv.size() * sizeof(uint32_t);
            smi.pCode = spv.data();
            VkShaderModule mod = VK_NULL_HANDLE;
            if (vkCreateShaderModule(dev, &smi, nullptr, &mod) != VK_SUCCESS)
                return VK_NULL_HANDLE;
            return mod;
        };
        out->mod32 = make_module(32);
        out->mod48 = make_module(48);
        out->mod128 = make_module(128);
        return out->mod32 && out->mod48 && out->mod128;
    };
    auto destroy_dev = [&](DevPipelines* d) {
        if (d->mod128) vkDestroyShaderModule(d->dev, d->mod128, nullptr);
        if (d->mod48) vkDestroyShaderModule(d->dev, d->mod48, nullptr);
        if (d->mod32) vkDestroyShaderModule(d->dev, d->mod32, nullptr);
        if (d->layout) vkDestroyPipelineLayout(d->dev, d->layout, nullptr);
        if (d->dev) vkDestroyDevice(d->dev, nullptr);
        *d = DevPipelines{};
    };
    DevPipelines p_ext, p_varying, p_fullonly, p_full;
    EXPECT(setup_dev(dev_ext_only, &p_ext) &&
               setup_dev(dev_varying, &p_varying) &&
               setup_dev(dev_full_only, &p_fullonly) &&
               setup_dev(dev_full, &p_full),
           "subgroup validation device pipelines setup");

    auto make_compute = [&](const DevPipelines& d, VkShaderModule mod,
                            VkPipelineShaderStageCreateFlags flags,
                            const void* stage_pnext,
                            VkPipeline* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.stage.flags = flags;
        cpi.stage.pNext = const_cast<void*>(stage_pnext);
        cpi.layout = d.layout;
        return vkCreateComputePipelines(d.dev, VK_NULL_HANDLE, 1, &cpi,
                                        nullptr, out);
    };
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req{};
    req.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    req.requiredSubgroupSize = 32;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req_ext{};
    req_ext.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
    req_ext.requiredSubgroupSize = 32;
    const VkPipelineShaderStageCreateFlags varying =
        VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;
    const VkPipelineShaderStageCreateFlags varying_ext =
        VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT_EXT;
    const VkPipelineShaderStageCreateFlags full =
        VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    const VkPipelineShaderStageCreateFlags full_ext =
        VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;

    // Positive compute contract on the full-feature device.
    {
        struct Case {
            VkShaderModule mod;
            VkPipelineShaderStageCreateFlags flags;
            const void* pnext;
            const char* label;
        };
        const Case ok_cases[] = {
            {p_full.mod32, 0, nullptr, "baseline"},
            {p_full.mod32, 0, &req, "required size 32"},
            {p_full.mod32, 0, &req_ext, "required size 32 EXT alias"},
            {p_full.mod32, varying, nullptr, "varying flag"},
            {p_full.mod32, varying_ext, nullptr, "varying EXT flag"},
            {p_full.mod32, full, nullptr, "full flag"},
            {p_full.mod32, full_ext, nullptr, "full EXT flag"},
            {p_full.mod32, varying | full, nullptr, "varying + full"},
            {p_full.mod32, full, &req, "required + full"},
            {p_full.mod32, 0, &req, "required without full local_x 32"},
            {p_full.mod48, varying, nullptr, "varying local_x 48"},
            {p_full.mod128, full, &req, "required + full local_x 128"},
        };
        for (const Case& c : ok_cases) {
            VkPipeline p = VK_NULL_HANDLE;
            const VkResult r =
                make_compute(p_full, c.mod, c.flags, c.pnext, &p);
            EXPECT(r == VK_SUCCESS && p != VK_NULL_HANDLE, c.label);
            if (p) vkDestroyPipeline(p_full.dev, p, nullptr);
        }
    }

    // Negative compute matrix on feature-enabled device.
    {
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT_RESULT(make_compute(p_full, p_full.mod32, varying, &req, &p),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "required size + ALLOW_VARYING rejected (VUID 02754)");
        EXPECT(p == VK_NULL_HANDLE, "failed pipeline leaves null object");
        EXPECT_RESULT(make_compute(p_full, p_full.mod48, full, nullptr, &p),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "full subgroup local_x 48 rejected");
        EXPECT_RESULT(
            make_compute(p_full, p_full.mod48, varying | full, nullptr, &p),
            VK_ERROR_INITIALIZATION_FAILED,
            "varying + full subgroup local_x 48 rejected");
        EXPECT_RESULT(
            make_compute(p_full, p_full.mod48, full, &req, &p),
            VK_ERROR_INITIALIZATION_FAILED,
            "required + full subgroup local_x 48 rejected");
        EXPECT_RESULT(
            make_compute(p_full, p_full.mod32, 0x4u, nullptr, &p),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "unknown shader stage flag bit rejected");
        const uint32_t bad_sizes[] = {0u, 1u, 2u, 3u, 16u, 31u, 33u,
                                      64u, 128u};
        for (uint32_t bad : bad_sizes) {
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo br = req;
            br.requiredSubgroupSize = bad;
            EXPECT_RESULT(make_compute(p_full, p_full.mod32, 0, &br, &p),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "invalid requiredSubgroupSize rejected");
            EXPECT(p == VK_NULL_HANDLE,
                   "invalid required size leaves null pipeline");
        }
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wrong_stype = req;
        wrong_stype.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        EXPECT_RESULT(
            make_compute(p_full, p_full.mod32, 0, &wrong_stype, &p),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "required size structure with wrong sType rejected");
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo duplicate = req;
        VkBaseInStructure unknown{};
        unknown.sType = static_cast<VkStructureType>(0x7fff0011);
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo with_unknown = req;
        with_unknown.pNext = &unknown;
        EXPECT_RESULT(
            make_compute(p_full, p_full.mod32, 0, &with_unknown, &p),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "unknown structure chained from required subgroup size rejected");
        req.pNext = &duplicate;
        EXPECT_RESULT(make_compute(p_full, p_full.mod32, 0, &req, &p),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate required subgroup size structures rejected");
        req.pNext = nullptr;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo* cycle =
            &req;
        req.pNext = &req;
        EXPECT_RESULT(make_compute(p_full, p_full.mod32, 0, &req, &p),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "cyclic required subgroup pNext chain rejected");
        req.pNext = nullptr;
        (void)cycle;
    }

    // Feature/extension gating per device configuration.
    {
        // Use each device's own modules/layout through helper wrappers.
        auto expect_req = [&](DevPipelines& d, VkResult want,
                              const char* label) {
            VkPipeline out = VK_NULL_HANDLE;
            EXPECT_RESULT(make_compute(d, d.mod32, 0, &req, &out), want,
                          label);
            if (out) vkDestroyPipeline(d.dev, out, nullptr);
        };
        auto expect_flags = [&](DevPipelines& d,
                                VkPipelineShaderStageCreateFlags flags,
                                VkResult want, const char* label) {
            VkPipeline out = VK_NULL_HANDLE;
            EXPECT_RESULT(make_compute(d, d.mod32, flags, nullptr, &out),
                          want, label);
            if (out) vkDestroyPipeline(d.dev, out, nullptr);
        };
        expect_req(p_ext, VK_ERROR_FEATURE_NOT_PRESENT,
                   "extension-only device rejects required subgroup size");
        expect_flags(p_ext, varying, VK_ERROR_FEATURE_NOT_PRESENT,
                     "extension-only device rejects varying flag");
        expect_flags(p_ext, full, VK_ERROR_FEATURE_NOT_PRESENT,
                     "extension-only device rejects full flag");
        expect_req(p_varying, VK_SUCCESS,
                   "subgroupSizeControl-only device accepts required size");
        expect_flags(p_varying, varying, VK_SUCCESS,
                     "subgroupSizeControl-only device accepts varying flag");
        expect_flags(p_varying, full, VK_ERROR_FEATURE_NOT_PRESENT,
                     "subgroupSizeControl-only device rejects full flag");
        expect_flags(p_fullonly, full, VK_SUCCESS,
                     "computeFullSubgroups-only device accepts full flag");
        expect_flags(p_fullonly, varying, VK_ERROR_FEATURE_NOT_PRESENT,
                     "computeFullSubgroups-only device rejects varying flag");
        expect_req(p_fullonly, VK_ERROR_FEATURE_NOT_PRESENT,
                   "computeFullSubgroups-only device rejects required size");
        // Shader stage gating uses the context device without features.
        {
            VkShaderModule mod = VK_NULL_HANDLE;
            const std::vector<uint32_t> spv = make_spirv(32);
            VkShaderModuleCreateInfo smi{};
            smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smi.codeSize = spv.size() * sizeof(uint32_t);
            smi.pCode = spv.data();
            EXPECT_RESULT(vkCreateShaderModule(ctx.device, &smi, nullptr,
                                               &mod),
                          VK_SUCCESS, "context subgroup shader module");
            VkPipelineLayoutCreateInfo pli2{};
            pli2.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            VkPipelineLayout layout = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &pli2, nullptr,
                                                 &layout),
                          VK_SUCCESS, "context subgroup layout");
            DevPipelines ctxdev;
            ctxdev.dev = ctx.device;
            ctxdev.layout = layout;
            ctxdev.mod32 = mod;
            VkPipeline out = VK_NULL_HANDLE;
            EXPECT_RESULT(make_compute(ctxdev, mod, 0, &req, &out),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "device without subgroup feature rejects required "
                          "size");
            EXPECT_RESULT(make_compute(ctxdev, mod, varying, nullptr, &out),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "device without subgroup feature rejects varying "
                          "flag");
            EXPECT_RESULT(make_compute(ctxdev, mod, full, nullptr, &out),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "device without full subgroup feature rejects full "
                          "flag");
            EXPECT_RESULT(make_compute(ctxdev, mod, 0, nullptr, &out),
                          VK_SUCCESS,
                          "context baseline compute still accepted");
            if (out) vkDestroyPipeline(ctx.device, out, nullptr);
            vkDestroyPipelineLayout(ctx.device, layout, nullptr);
            vkDestroyShaderModule(ctx.device, mod, nullptr);
        }
    }

    // Graphics stages: required subgroup size is compute-only
    // (requiredSubgroupSizeStages), REQUIRE_FULL_SUBGROUPS is compute-only,
    // while ALLOW_VARYING_SUBGROUP_SIZE is accepted on graphics stages with
    // subgroupSizeControl enabled.
    if (p_full.dev) {
        VkPipelineLayoutCreateInfo gpli{};
        gpli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout glayout = VK_NULL_HANDLE;
        EXPECT_RESULT(
            vkCreatePipelineLayout(p_full.dev, &gpli, nullptr, &glayout),
            VK_SUCCESS, "subgroup graphics layout created");
        VkVertexInputBindingDescription vbind{0, 24,
                                              VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattr[2] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12}};
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &vbind;
        vis.vertexAttributeDescriptionCount = 2;
        vis.pVertexAttributeDescriptions = vattr;
        VkPipelineInputAssemblyStateCreateInfo ias{};
        ias.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, 8, 4, 0, 1};
        VkRect2D sc{{0, 0}, {8, 4}};
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1;
        vps.pViewports = &vp;
        vps.scissorCount = 1;
        vps.pScissors = &sc;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbs.attachmentCount = 1;
        cbs.pAttachments = &cba;
        VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo pri{};
        pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        pri.colorAttachmentCount = 1;
        pri.pColorAttachmentFormats = &color_fmt;
        auto try_gfx = [&](VkShaderModule vs, VkShaderModule fs,
                           VkPipelineShaderStageCreateFlags vflags,
                           const void* vpnext,
                           VkPipeline* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            VkPipelineShaderStageCreateInfo st[2]{};
            st[0].sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            st[0].module = vs;
            st[0].pName = "main";
            st[0].flags = vflags;
            st[0].pNext = const_cast<void*>(vpnext);
            st[1].sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            st[1].module = fs;
            st[1].pName = "main";
            VkGraphicsPipelineCreateInfo gpi{};
            gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            gpi.pNext = &pri;
            gpi.stageCount = 2;
            gpi.pStages = st;
            gpi.pVertexInputState = &vis;
            gpi.pInputAssemblyState = &ias;
            gpi.pViewportState = &vps;
            gpi.pRasterizationState = &rs;
            gpi.pMultisampleState = &ms;
            gpi.pColorBlendState = &cbs;
            gpi.layout = glayout;
            return vkCreateGraphicsPipelines(p_full.dev, VK_NULL_HANDLE, 1,
                                             &gpi, nullptr, out);
        };
        VkShaderModule vs_mod = VK_NULL_HANDLE;
        VkShaderModule fs_mod = VK_NULL_HANDLE;
        // Load depth_tri SPIR-V onto the feature device.
        {
            const std::vector<uint8_t> vb =
                read_file(std::string(AURORA_SPV_DIR) +
                          "/depth_tri.vert.spv");
            const std::vector<uint8_t> fb =
                read_file(std::string(AURORA_SPV_DIR) +
                          "/depth_tri.frag.spv");
            VkShaderModuleCreateInfo smi{};
            smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smi.pCode = reinterpret_cast<const uint32_t*>(vb.data());
            smi.codeSize = vb.size();
            if (!vb.empty())
                vkCreateShaderModule(p_full.dev, &smi, nullptr, &vs_mod);
            smi.pCode = reinterpret_cast<const uint32_t*>(fb.data());
            smi.codeSize = fb.size();
            if (!fb.empty())
                vkCreateShaderModule(p_full.dev, &smi, nullptr, &fs_mod);
        }
        if (vs_mod && fs_mod) {
            VkPipeline gp = VK_NULL_HANDLE;
            EXPECT_RESULT(try_gfx(vs_mod, fs_mod, 0, nullptr, &gp),
                          VK_SUCCESS, "graphics baseline pipeline created");
            if (gp) vkDestroyPipeline(p_full.dev, gp, nullptr);
            gp = VK_NULL_HANDLE;
            EXPECT_RESULT(try_gfx(vs_mod, fs_mod, varying, nullptr, &gp),
                          VK_SUCCESS,
                          "graphics ALLOW_VARYING flag accepted with "
                          "subgroupSizeControl");
            if (gp) vkDestroyPipeline(p_full.dev, gp, nullptr);
            gp = VK_NULL_HANDLE;
            EXPECT_RESULT(try_gfx(vs_mod, fs_mod, full, nullptr, &gp),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "graphics REQUIRE_FULL_SUBGROUPS flag rejected "
                          "(compute only)");
            gp = VK_NULL_HANDLE;
            EXPECT_RESULT(try_gfx(vs_mod, fs_mod, 0, &req, &gp),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "graphics vertex required subgroup size rejected "
                          "(compute-only requiredSubgroupSizeStages)");
        }
        if (vs_mod) vkDestroyShaderModule(p_full.dev, vs_mod, nullptr);
        if (fs_mod) vkDestroyShaderModule(p_full.dev, fs_mod, nullptr);
        if (glayout)
            vkDestroyPipelineLayout(p_full.dev, glayout, nullptr);
    }

    destroy_dev(&p_full);
    destroy_dev(&p_fullonly);
    destroy_dev(&p_varying);
    destroy_dev(&p_ext);
    return g_failures == failures_before;
}

bool test_pipeline_executable_properties(Ctx& ctx) {
    // VK_KHR_pipeline_executable_properties positive/negative validation
    // matrix: metadata/feature query, properties count/array/partial/NUL rules
    // for compute and graphics pipelines, capture-flag gating for statistics
    // and internal representations, two-pass pData handling, executableIndex
    // bounds, device ownership, extension/feature gating, destroyed handles,
    // and no-write-on-failure behavior.
    const int failures_before = g_failures;
    uint32_t n = 0;
    EXPECT_RESULT(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                       nullptr),
                  VK_SUCCESS, "pipeline-executable extension count");
    std::vector<VkExtensionProperties> exts(n);
    EXPECT_RESULT(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                       exts.data()),
                  VK_SUCCESS, "pipeline-executable extension enumeration");
    uint32_t pe_count = 0;
    bool pe_spec1 = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_KHR_pipeline_executable_properties") == 0) {
            ++pe_count;
            pe_spec1 = e.specVersion == 1;
        }
    }
    EXPECT(pe_count == 1 && pe_spec1,
           "VK_KHR_pipeline_executable_properties advertised once at spec "
           "version 1");
    {
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &feat;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(feat.pipelineExecutableInfo == VK_TRUE,
               "pipelineExecutableInfo queried true");
    }
    auto make_spirv = [](uint32_t local_x) {
        std::vector<uint32_t> w;
        auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
            w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
            w.insert(w.end(), args.begin(), args.end());
        };
        w = {0x07230203u, 0x00010000u, 0u, 9u, 0u};
        ins(17, {1});                 // OpCapability Shader
        ins(14, {0, 1});              // OpMemoryModel Logical GLSL450
        ins(15, {5, 4, 0x6e69616du}); // OpEntryPoint GLCompute %main
        ins(16, {4, 17, local_x, 1u, 1u});  // OpExecutionMode LocalSize
        ins(19, {1});                 // OpTypeVoid
        ins(33, {2, 1});              // OpTypeFunction
        ins(54, {1, 4, 0, 2});        // OpFunction %void %main
        ins(248, {5});                // OpLabel
        ins(253, {});                 // OpReturn
        ins(56, {});                  // OpFunctionEnd
        return w;
    };
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout),
                  VK_SUCCESS, "pipeline-executable layout created");
    const std::vector<uint32_t> spv = make_spirv(1);
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size() * sizeof(uint32_t);
    smi.pCode = spv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateShaderModule(ctx.device, &smi, nullptr, &mod),
                  VK_SUCCESS, "pipeline-executable shader module created");
    auto create_compute = [&](VkDevice dev, VkShaderModule module,
                              VkPipelineLayout pl, VkPipelineCreateFlags flags,
                              VkPipeline* out) {
        *out = VK_NULL_HANDLE;
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.flags = flags;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = module;
        cpi.stage.pName = "main";
        cpi.layout = pl;
        return vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr,
                                        out);
    };
    VkPipeline pipe_plain = VK_NULL_HANDLE;
    VkPipeline pipe_stats = VK_NULL_HANDLE;
    VkPipeline pipe_ir = VK_NULL_HANDLE;
    VkPipeline pipe_both = VK_NULL_HANDLE;
    EXPECT_RESULT(create_compute(ctx.device, mod, layout, 0, &pipe_plain),
                  VK_SUCCESS, "plain compute pipeline created");
    EXPECT_RESULT(create_compute(
                      ctx.device, mod, layout,
                      VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR,
                      &pipe_stats),
                  VK_SUCCESS, "stats-capture compute pipeline created");
    EXPECT_RESULT(create_compute(
                      ctx.device, mod, layout,
                      VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
                      &pipe_ir),
                  VK_SUCCESS, "IR-capture compute pipeline created");
    EXPECT_RESULT(create_compute(
                      ctx.device, mod, layout,
                      VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                          VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
                      &pipe_both),
                  VK_SUCCESS, "both-capture compute pipeline created");

    VkPipelineInfoKHR pinfo{};
    pinfo.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
    pinfo.pipeline = pipe_both;

    // ---- properties queries and validation --------------------------------
    uint32_t prop_count = 0;
    EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                      ctx.device, &pinfo, &prop_count, nullptr),
                  VK_SUCCESS,
                  "properties count-only query succeeds");
    EXPECT(prop_count == 1,
           "bounded compute pipeline reports one compiled executable");
    VkPipelineExecutablePropertiesKHR props[3]{};
    for (auto& p : props)
        p.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    for (auto& p : props) {
        p.stages = static_cast<VkShaderStageFlags>(0x1234);
        p.subgroupSize = 0xABCD;
        std::memset(p.name, 'X', sizeof p.name);
        std::memset(p.description, 'Y', sizeof p.description);
    }
    uint32_t prop_cap = 3;
    EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                      ctx.device, &pinfo, &prop_cap, props),
                  VK_SUCCESS,
                  "properties query with oversized array succeeds");
    EXPECT(prop_cap == 1 &&
               props[0].stages == VK_SHADER_STAGE_COMPUTE_BIT &&
               props[0].subgroupSize == 32u &&
               props[0].pNext == nullptr,
           "compute executable properties have truthful stage/subgroup");
    EXPECT(::strnlen(props[0].name, VK_MAX_DESCRIPTION_SIZE) <
               VK_MAX_DESCRIPTION_SIZE &&
               props[0].name[0] != '\0' &&
               std::strstr(props[0].name, "main") != nullptr &&
               ::strnlen(props[0].description,
                            VK_MAX_DESCRIPTION_SIZE) <
                   VK_MAX_DESCRIPTION_SIZE &&
               props[0].description[0] != '\0',
           "executable name/description are non-empty NUL-terminated strings");
    EXPECT(props[1].stages == static_cast<VkShaderStageFlags>(0x1234) &&
               props[1].name[0] == 'X',
           "properties query leaves entries beyond returned count untouched");
    VkPipelineExecutablePropertiesKHR prop_repeat{};
    prop_repeat.sType =
        VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    uint32_t repeat_cap = 1;
    EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                      ctx.device, &pinfo, &repeat_cap, &prop_repeat),
                  VK_SUCCESS,
                  "repeated properties query succeeds");
    EXPECT(prop_repeat.stages == props[0].stages &&
               prop_repeat.subgroupSize == props[0].subgroupSize &&
               std::strcmp(prop_repeat.name, props[0].name) == 0 &&
               std::strcmp(prop_repeat.description,
                           props[0].description) == 0,
           "repeated properties query is stable");
    {
        VkPipelineExecutablePropertiesKHR partial{};
        partial.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        std::memset(partial.name, 'Z', sizeof partial.name);
        uint32_t zero_cap = 0;
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &pinfo, &zero_cap, &partial),
                      VK_INCOMPLETE,
                      "properties query with zero capacity is incomplete");
        EXPECT(zero_cap == 0 && partial.name[0] == 'Z',
               "properties zero-capacity query writes nothing");
    }
    {
        uint32_t cnt = 0xDEADBEEFu;
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, nullptr, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "null pPipelineInfo rejected");
        EXPECT(cnt == 0xDEADBEEFu, "null pPipelineInfo writes nothing");
        VkPipelineInfoKHR bad = pinfo;
        bad.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "bad pPipelineInfo sType rejected");
        VkBaseInStructure dummy{};
        dummy.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        bad = pinfo;
        bad.pNext = &dummy;
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "non-null pPipelineInfo pNext rejected");
        bad = pinfo;
        bad.pipeline = VK_NULL_HANDLE;
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "null pipeline rejected by properties query");
        bad = pinfo;
        bad.pipeline = reinterpret_cast<VkPipeline>(mod);
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "non-pipeline handle rejected by properties query");
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &pinfo, nullptr, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "null pExecutableCount rejected by properties query");
        EXPECT(cnt == 0xDEADBEEFu, "failed properties query writes no count");
        VkPipelineExecutablePropertiesKHR out{};
        out.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        uint32_t cap = 1;
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &pinfo, &cap, &out),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "bad output properties sType rejected");
        EXPECT(cap == 1 && out.stages == 0,
               "bad output properties sType writes nothing");
        out.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        VkBaseOutStructure unknown{};
        unknown.sType = static_cast<VkStructureType>(0x7fff0101);
        out.pNext = &unknown;
        cap = 1;
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &pinfo, &cap, &out),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown output properties pNext rejected");
        EXPECT(cap == 1 && out.stages == 0,
               "unknown output pNext writes nothing");
        VkBaseOutStructure duplicate{};
        duplicate.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        out.pNext = &duplicate;
        cap = 1;
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &pinfo, &cap, &out),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate output properties pNext rejected");
        EXPECT(cap == 1, "duplicate output pNext writes nothing");
    }

    VkPipelineExecutableInfoKHR einfo{};
    einfo.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
    einfo.pipeline = pipe_both;
    einfo.executableIndex = 0;

    // ---- statistics positive/negative matrix ------------------------------
    {
        uint32_t cnt = 0xDEADBEEFu;
        VkPipelineExecutableInfoKHR plain_info = einfo;
        plain_info.pipeline = pipe_plain;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &plain_info, &cnt, nullptr),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "statistics require CAPTURE_STATISTICS create flag");
        EXPECT(cnt == 0xDEADBEEFu, "rejected statistics query writes nothing");
        VkPipelineExecutableInfoKHR ir_info = einfo;
        ir_info.pipeline = pipe_ir;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &ir_info, &cnt, nullptr),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "IR-only pipeline rejects statistics query");
        VkPipelineExecutableInfoKHR stats_info = einfo;
        stats_info.pipeline = pipe_stats;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &stats_info, &cnt, nullptr),
                      VK_SUCCESS, "stats-capture pipeline statistics query");
        EXPECT(cnt > 0, "statistics count-only query returns entries");
        const uint32_t stat_count = cnt;
        std::vector<VkPipelineExecutableStatisticKHR> stats(stat_count);
        for (auto& s : stats)
            s.sType =
                VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        uint32_t cap = stat_count;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &einfo, &cap, stats.data()),
                      VK_SUCCESS, "populated statistics query succeeds");
        EXPECT(cap == stat_count, "statistics count matches written entries");
        bool stats_ok = true;
        bool saw_code_size = false;
        for (const auto& s : stats) {
            if (::strnlen(s.name, VK_MAX_DESCRIPTION_SIZE) >=
                    VK_MAX_DESCRIPTION_SIZE ||
                s.name[0] == '\0' ||
                ::strnlen(s.description, VK_MAX_DESCRIPTION_SIZE) >=
                    VK_MAX_DESCRIPTION_SIZE ||
                s.description[0] == '\0' || s.pNext != nullptr ||
                s.format !=
                    VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR)
                stats_ok = false;
            if (std::strcmp(s.name, "AISA code size") == 0 &&
                s.value.u64 > 0)
                saw_code_size = true;
        }
        EXPECT(stats_ok && saw_code_size,
               "statistics metadata is NUL terminated and values truthful");
        std::vector<VkPipelineExecutableStatisticKHR> repeat(stat_count);
        for (auto& s : repeat)
            s.sType =
                VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        uint32_t repeat_cap = stat_count;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &einfo, &repeat_cap, repeat.data()),
                      VK_SUCCESS, "repeated statistics query succeeds");
        bool stable = true;
        for (uint32_t i = 0; i < stat_count; ++i)
            if (std::strcmp(stats[i].name, repeat[i].name) != 0 ||
                std::strcmp(stats[i].description,
                            repeat[i].description) != 0 ||
                stats[i].format != repeat[i].format ||
                stats[i].value.u64 != repeat[i].value.u64)
                stable = false;
        EXPECT(stable, "statistics are stable across repeated queries");
        VkPipelineExecutableStatisticKHR partial[2]{};
        for (auto& s : partial)
            s.sType =
                VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        uint32_t partial_cap = 2;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &einfo, &partial_cap, partial),
                      VK_INCOMPLETE,
                      "partial statistics array returns VK_INCOMPLETE");
        EXPECT(partial_cap == 2 &&
                   std::strcmp(partial[0].name, stats[0].name) == 0 &&
                   partial[0].value.u64 == stats[0].value.u64 &&
                   std::strcmp(partial[1].name, stats[1].name) == 0 &&
                   partial[1].value.u64 == stats[1].value.u64,
               "partial statistics writes matching prefix");
        VkPipelineExecutableStatisticKHR zero_partial{};
        zero_partial.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        std::memset(zero_partial.name, 'Z', sizeof zero_partial.name);
        uint32_t zero_cap = 0;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &einfo, &zero_cap, &zero_partial),
                      VK_INCOMPLETE,
                      "zero-capacity statistics array is incomplete");
        EXPECT(zero_cap == 0 && zero_partial.name[0] == 'Z',
               "zero-capacity statistics writes nothing");
    }
    {
        uint32_t cnt = 0xDEADBEEFu;
        VkPipelineExecutableInfoKHR bad = einfo;
        bad.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "bad pExecutableInfo sType rejected for statistics");
        VkBaseInStructure dummy{};
        dummy.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
        bad = einfo;
        bad.pNext = &dummy;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "non-null pExecutableInfo pNext rejected");
        bad = einfo;
        bad.pipeline = VK_NULL_HANDLE;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "null pExecutableInfo pipeline rejected");
        bad = einfo;
        bad.pipeline = reinterpret_cast<VkPipeline>(layout);
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "non-pipeline handle rejected for statistics");
        bad = einfo;
        bad.executableIndex = 1;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "out-of-range executableIndex rejected for statistics");
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &einfo, nullptr, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "null pStatisticCount rejected");
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, nullptr, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "null pExecutableInfo rejected for statistics");
        EXPECT(cnt == 0xDEADBEEFu,
               "failed statistics queries leave count unchanged");
        VkPipelineExecutableStatisticKHR out{};
        out.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        uint32_t cap = 1;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &einfo, &cap, &out),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "bad statistics output sType rejected");
        EXPECT(cap == 1 && out.format == 0 && out.value.u64 == 0,
               "bad statistics output writes nothing");
        out.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        VkBaseOutStructure unknown{};
        unknown.sType = static_cast<VkStructureType>(0x7fff0101);
        out.pNext = &unknown;
        cap = 1;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &einfo, &cap, &out),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown statistics output pNext rejected");
        EXPECT(cap == 1 && out.format == 0,
               "unknown statistics pNext writes nothing");
    }

    // ---- internal representations positive/negative matrix ----------------
    {
        uint32_t cnt = 0xDEADBEEFu;
        VkPipelineExecutableInfoKHR plain_info = einfo;
        plain_info.pipeline = pipe_plain;
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &plain_info, &cnt, nullptr),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "IR require CAPTURE_INTERNAL_REPRESENTATIONS create flag");
        EXPECT(cnt == 0xDEADBEEFu, "rejected IR query writes nothing");
        VkPipelineExecutableInfoKHR stats_info = einfo;
        stats_info.pipeline = pipe_stats;
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &stats_info, &cnt, nullptr),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "statistics-only pipeline rejects IR query");
        VkPipelineExecutableInfoKHR ir_info = einfo;
        ir_info.pipeline = pipe_ir;
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &ir_info, &cnt, nullptr),
            VK_SUCCESS, "IR-capture pipeline IR count query succeeds");
        EXPECT(cnt == 1, "bounded compiler reports one AISA binary IR");
        VkPipelineExecutableInternalRepresentationKHR rep{};
        rep.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        uint32_t cap = 1;
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &einfo, &cap, &rep),
            VK_SUCCESS, "IR size query succeeds");
        EXPECT(cap == 1 && rep.dataSize > 0 && rep.pData == nullptr &&
                   rep.isText == VK_FALSE &&
                   ::strnlen(rep.name, VK_MAX_DESCRIPTION_SIZE) <
                       VK_MAX_DESCRIPTION_SIZE &&
                   ::strnlen(rep.description, VK_MAX_DESCRIPTION_SIZE) <
                       VK_MAX_DESCRIPTION_SIZE,
               "IR size query returns NUL-terminated metadata and dataSize");
        const size_t data_size = rep.dataSize;
        std::vector<uint8_t> blob(data_size, 0);
        rep.pData = blob.data();
        rep.dataSize = blob.size();
        cap = 1;
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &einfo, &cap, &rep),
            VK_SUCCESS, "IR data query succeeds");
        EXPECT(rep.dataSize == data_size,
               "IR data query writes dataSize bytes");
        bool nonzero = false;
        for (uint8_t b : blob)
            if (b != 0) nonzero = true;
        EXPECT(nonzero, "IR binary data is non-zero");
        std::vector<uint8_t> repeat_blob(data_size, 0);
        VkPipelineExecutableInternalRepresentationKHR repeat{};
        repeat.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        repeat.pData = repeat_blob.data();
        repeat.dataSize = repeat_blob.size();
        cap = 1;
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &einfo, &cap, &repeat),
            VK_SUCCESS, "repeated IR data query succeeds");
        EXPECT(repeat.dataSize == data_size && repeat_blob == blob,
               "IR data is stable across repeated queries");
        VkPipelineExecutableInternalRepresentationKHR partial{};
        partial.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        std::memset(partial.name, 'Z', sizeof partial.name);
        uint32_t zero_cap = 0;
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &einfo, &zero_cap, &partial),
            VK_INCOMPLETE, "zero-capacity IR query is incomplete");
        EXPECT(zero_cap == 0 && partial.name[0] == 'Z',
               "zero-capacity IR query writes nothing");
        std::vector<uint8_t> small(data_size > 1 ? data_size - 1 : 0, 0xA5);
        VkPipelineExecutableInternalRepresentationKHR bad = repeat;
        bad.pData = small.data();
        bad.dataSize = small.size();
        cap = 1;
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &einfo, &cap, &bad),
            VK_ERROR_INITIALIZATION_FAILED,
            "undersized IR pData buffer rejected");
        EXPECT(cap == 1 && bad.dataSize == small.size() &&
                   (small.empty() || small[0] == 0xA5),
               "undersized IR buffer failure writes nothing");
    }
    {
        uint32_t cnt = 0xDEADBEEFu;
        VkPipelineExecutableInfoKHR bad = einfo;
        bad.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        EXPECT_RESULT(vkGetPipelineExecutableInternalRepresentationsKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "bad pExecutableInfo sType rejected for IR");
        VkBaseInStructure dummy{};
        dummy.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
        bad = einfo;
        bad.pNext = &dummy;
        EXPECT_RESULT(vkGetPipelineExecutableInternalRepresentationsKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "non-null pExecutableInfo pNext rejected for IR");
        bad = einfo;
        bad.pipeline = VK_NULL_HANDLE;
        EXPECT_RESULT(vkGetPipelineExecutableInternalRepresentationsKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "null pExecutableInfo pipeline rejected for IR");
        bad = einfo;
        bad.pipeline = reinterpret_cast<VkPipeline>(mod);
        EXPECT_RESULT(vkGetPipelineExecutableInternalRepresentationsKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "non-pipeline handle rejected for IR");
        bad = einfo;
        bad.executableIndex = 1;
        EXPECT_RESULT(vkGetPipelineExecutableInternalRepresentationsKHR(
                          ctx.device, &bad, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "out-of-range executableIndex rejected for IR");
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &einfo, nullptr, nullptr),
            VK_ERROR_INITIALIZATION_FAILED,
            "null pInternalRepresentationCount rejected");
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, nullptr, &cnt, nullptr),
            VK_ERROR_INITIALIZATION_FAILED,
            "null pExecutableInfo rejected for IR");
        EXPECT(cnt == 0xDEADBEEFu, "failed IR queries leave count unchanged");
        VkPipelineExecutableInternalRepresentationKHR out{};
        out.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        uint32_t cap = 1;
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &einfo, &cap, &out),
            VK_ERROR_INITIALIZATION_FAILED,
            "bad IR output sType rejected");
        EXPECT(cap == 1 && out.dataSize == 0 && out.isText == 0 &&
                   out.pData == nullptr,
               "bad IR output writes nothing");
        out.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        VkBaseOutStructure duplicate{};
        duplicate.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        out.pNext = &duplicate;
        cap = 1;
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &einfo, &cap, &out),
            VK_ERROR_INITIALIZATION_FAILED,
            "duplicate IR output pNext rejected");
        EXPECT(cap == 1 && out.dataSize == 0,
               "duplicate IR pNext writes nothing");
    }

    // ---- graphics pipeline: two executables, capture flags retained --------
    VkShaderModule vs = load_shader(ctx, "depth_tri.vert.spv");
    VkShaderModule fs = load_shader(ctx, "depth_tri.frag.spv");
    VkPipelineLayout glayout = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &glayout),
                  VK_SUCCESS, "graphics executable layout created");
    auto create_graphics = [&](VkPipelineCreateFlags flags,
                               VkPipeline* out) {
        *out = VK_NULL_HANDLE;
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";
        VkVertexInputBindingDescription vbind{0, 24,
                                              VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattr[2] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12}};
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &vbind;
        vis.vertexAttributeDescriptionCount = 2;
        vis.pVertexAttributeDescriptions = vattr;
        VkPipelineInputAssemblyStateCreateInfo ias{};
        ias.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, 8, 4, 0, 1};
        VkRect2D sc{{0, 0}, {8, 4}};
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1;
        vps.pViewports = &vp;
        vps.scissorCount = 1;
        vps.pScissors = &sc;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType =
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbs.attachmentCount = 1;
        cbs.pAttachments = &cba;
        VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo pri{};
        pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        pri.colorAttachmentCount = 1;
        pri.pColorAttachmentFormats = &color_fmt;
        VkGraphicsPipelineCreateInfo gpi{};
        gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpi.flags = flags;
        gpi.pNext = &pri;
        gpi.stageCount = 2;
        gpi.pStages = stages;
        gpi.pVertexInputState = &vis;
        gpi.pInputAssemblyState = &ias;
        gpi.pViewportState = &vps;
        gpi.pRasterizationState = &rs;
        gpi.pMultisampleState = &ms;
        gpi.pColorBlendState = &cbs;
        gpi.layout = glayout;
        return vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpi,
                                         nullptr, out);
    };
    VkPipeline gpipe_both = VK_NULL_HANDLE;
    VkPipeline gpipe_plain = VK_NULL_HANDLE;
    EXPECT_RESULT(create_graphics(
                      VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                          VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
                      &gpipe_both),
                  VK_SUCCESS,
                  "graphics pipeline with executable capture flags created");
    EXPECT_RESULT(create_graphics(0, &gpipe_plain), VK_SUCCESS,
                  "plain graphics pipeline created");
    if (gpipe_both) {
        VkPipelineInfoKHR ginfo{};
        ginfo.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        ginfo.pipeline = gpipe_both;
        uint32_t gcount = 0;
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &ginfo, &gcount, nullptr),
                      VK_SUCCESS,
                      "graphics executable properties count succeeds");
        EXPECT(gcount == 2,
               "graphics pipeline reports vertex and fragment executables");
        VkPipelineExecutablePropertiesKHR gprops[2]{};
        for (auto& p : gprops)
            p.sType =
                VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        uint32_t gcap = 2;
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &ginfo, &gcap, gprops),
                      VK_SUCCESS, "graphics executable properties query");
        EXPECT(gcap == 2 &&
                   gprops[0].stages == VK_SHADER_STAGE_VERTEX_BIT &&
                   gprops[1].stages == VK_SHADER_STAGE_FRAGMENT_BIT &&
                   gprops[0].subgroupSize == 32u &&
                   gprops[1].subgroupSize == 32u &&
                   std::strstr(gprops[0].name, "vertex") != nullptr &&
                   std::strstr(gprops[0].name, "main") != nullptr &&
                   std::strstr(gprops[1].name, "fragment") != nullptr &&
                   std::strstr(gprops[1].name, "main") != nullptr &&
                   ::strnlen(gprops[0].name, VK_MAX_DESCRIPTION_SIZE) <
                       VK_MAX_DESCRIPTION_SIZE &&
                   ::strnlen(gprops[1].description,
                                VK_MAX_DESCRIPTION_SIZE) <
                       VK_MAX_DESCRIPTION_SIZE,
               "graphics executables report truthful stage/entry identities");
        VkPipelineExecutableInfoKHR ginfo_exec{};
        ginfo_exec.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
        ginfo_exec.pipeline = gpipe_both;
        for (uint32_t idx = 0; idx < 2; ++idx) {
            ginfo_exec.executableIndex = idx;
            uint32_t scnt = 0;
            EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                              ctx.device, &ginfo_exec, &scnt, nullptr),
                          VK_SUCCESS,
                          "graphics executable statistics count succeeds");
            EXPECT(scnt > 0, "graphics executable statistics non-empty");
            std::vector<VkPipelineExecutableStatisticKHR> gs(scnt);
            for (auto& s : gs)
                s.sType =
                    VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
            uint32_t scap = scnt;
            EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                              ctx.device, &ginfo_exec, &scap, gs.data()),
                          VK_SUCCESS,
                          "graphics executable statistics query succeeds");
            uint32_t rcnt = 0;
            EXPECT_RESULT(
                vkGetPipelineExecutableInternalRepresentationsKHR(
                    ctx.device, &ginfo_exec, &rcnt, nullptr),
                VK_SUCCESS,
                "graphics executable IR count succeeds");
            EXPECT(rcnt == 1, "graphics executable has one AISA binary IR");
            VkPipelineExecutableInternalRepresentationKHR grep{};
            grep.sType =
                VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
            uint32_t rcap = 1;
            EXPECT_RESULT(
                vkGetPipelineExecutableInternalRepresentationsKHR(
                    ctx.device, &ginfo_exec, &rcap, &grep),
                VK_SUCCESS, "graphics executable IR size query succeeds");
            EXPECT(grep.dataSize > 0 && grep.pData == nullptr,
                   "graphics executable IR has non-zero dataSize");
        }
        ginfo_exec.executableIndex = 2;
        uint32_t gscnt = 0;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &ginfo_exec, &gscnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "graphics executableIndex 2 rejected for statistics");
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &ginfo_exec, &gscnt, nullptr),
            VK_ERROR_INITIALIZATION_FAILED,
            "graphics executableIndex 2 rejected for IR");
    }
    if (gpipe_plain) {
        VkPipelineExecutableInfoKHR plain_exec{};
        plain_exec.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
        plain_exec.pipeline = gpipe_plain;
        uint32_t cnt = 0;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &plain_exec, &cnt, nullptr),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "plain graphics pipeline rejects statistics query");
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &plain_exec, &cnt, nullptr),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "plain graphics pipeline rejects IR query");
    }

    // ---- destroyed handles ------------------------------------------------
    {
        VkPipeline doomed = VK_NULL_HANDLE;
        EXPECT_RESULT(create_compute(ctx.device, mod, layout, 0, &doomed),
                      VK_SUCCESS, "temporary pipeline created for destroy");
        if (doomed) vkDestroyPipeline(ctx.device, doomed, nullptr);
        VkPipelineInfoKHR dinfo = pinfo;
        dinfo.pipeline = doomed;
        uint32_t cnt = 0xDEADBEEFu;
        EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                          ctx.device, &dinfo, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "destroyed pipeline rejected by properties query");
        EXPECT(cnt == 0xDEADBEEFu,
               "destroyed pipeline properties failure writes nothing");
        VkPipelineExecutableInfoKHR deinfo = einfo;
        deinfo.pipeline = doomed;
        EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                          ctx.device, &deinfo, &cnt, nullptr),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "destroyed pipeline rejected by statistics query");
        EXPECT_RESULT(
            vkGetPipelineExecutableInternalRepresentationsKHR(
                ctx.device, &deinfo, &cnt, nullptr),
            VK_ERROR_INITIALIZATION_FAILED,
            "destroyed pipeline rejected by IR query");
    }

    // ---- extension/feature gating, device ownership, create-flag gating ----
    {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo base{};
        base.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        base.queueCreateInfoCount = 1;
        base.pQueueCreateInfos = &qci;
        const char* pe_ext[] = {"VK_KHR_pipeline_executable_properties"};

        // Extension-only device: commands resolve, queries reject until the
        // feature is enabled, and capture create flags are refused.
        VkDeviceCreateInfo probe = base;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = pe_ext;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &probe, nullptr, &ext_only),
                      VK_SUCCESS,
                      "extension-only pipeline-executable device created");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(
                       ext_only, "vkGetPipelineExecutablePropertiesKHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(
                           ext_only,
                           "vkGetPipelineExecutableStatisticsKHR") != nullptr &&
                       vkGetDeviceProcAddr(
                           ext_only,
                           "vkGetPipelineExecutableInternalRepresentationsKHR") !=
                           nullptr,
                   "pipeline executable commands resolve on extension-only "
                   "device");
            uint32_t cnt = 0;
            EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                              ext_only, &pinfo, &cnt, nullptr),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "extension-only device query requires feature");
            EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                              ext_only, &einfo, &cnt, nullptr),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "extension-only device statistics requires feature");
            EXPECT_RESULT(
                vkGetPipelineExecutableInternalRepresentationsKHR(
                    ext_only, &einfo, &cnt, nullptr),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "extension-only device IR requires feature");
            VkShaderModuleCreateInfo esmi = smi;
            VkShaderModule emod = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateShaderModule(ext_only, &esmi, nullptr,
                                               &emod),
                          VK_SUCCESS,
                          "extension-only device shader module created");
            VkPipelineLayoutCreateInfo epli = pli;
            VkPipelineLayout elayout = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreatePipelineLayout(ext_only, &epli, nullptr,
                                                 &elayout),
                          VK_SUCCESS,
                          "extension-only device layout created");
            VkPipeline epipe = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_compute(ext_only, emod, elayout,
                               VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR,
                               &epipe),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "capture-statistics create flag requires feature");
            EXPECT(epipe == VK_NULL_HANDLE,
                   "rejected capture-flag pipeline leaves handle null");
            EXPECT_RESULT(create_compute(ext_only, emod, elayout, 0, &epipe),
                          VK_SUCCESS,
                          "plain pipeline on extension-only device created");
            if (epipe) vkDestroyPipeline(ext_only, epipe, nullptr);
            if (elayout) vkDestroyPipelineLayout(ext_only, elayout, nullptr);
            if (emod) vkDestroyShaderModule(ext_only, emod, nullptr);
            vkDestroyDevice(ext_only, nullptr);
        }

        // Device without extension: commands do not resolve and direct calls
        // reject extension gating even with a valid pipeline info.
        VkDeviceCreateInfo no_ext = base;
        VkDevice noext = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &no_ext, nullptr, &noext),
                      VK_SUCCESS,
                      "plain device for pipeline-executable gating created");
        if (noext) {
            EXPECT(vkGetDeviceProcAddr(
                       noext, "vkGetPipelineExecutablePropertiesKHR") ==
                           nullptr &&
                       vkGetDeviceProcAddr(
                           noext, "vkGetPipelineExecutableStatisticsKHR") ==
                           nullptr &&
                       vkGetDeviceProcAddr(
                           noext,
                           "vkGetPipelineExecutableInternalRepresentationsKHR") ==
                           nullptr,
                   "pipeline executable commands do not resolve without "
                   "extension");
            uint32_t cnt = 0;
            EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                              noext, &pinfo, &cnt, nullptr),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "properties query without extension rejected");
            EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                              noext, &einfo, &cnt, nullptr),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "statistics query without extension rejected");
            EXPECT_RESULT(
                vkGetPipelineExecutableInternalRepresentationsKHR(
                    noext, &einfo, &cnt, nullptr),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "IR query without extension rejected");
            VkPipelineLayoutCreateInfo epli = pli;
            VkPipelineLayout elayout = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreatePipelineLayout(noext, &epli, nullptr,
                                                 &elayout),
                          VK_SUCCESS, "plain-device layout created");
            VkShaderModuleCreateInfo esmi = smi;
            VkShaderModule emod = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateShaderModule(noext, &esmi, nullptr, &emod),
                          VK_SUCCESS, "plain-device shader module created");
            VkPipeline epipe = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_compute(noext, emod, elayout,
                               VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
                               &epipe),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "capture-IR create flag requires feature and extension");
            if (elayout)
                vkDestroyPipelineLayout(noext, elayout, nullptr);
            if (emod) vkDestroyShaderModule(noext, emod, nullptr);
            vkDestroyDevice(noext, nullptr);
        }

        // Second feature-enabled device: pipelines belong to their creating
        // device and must be rejected by queries on another device.
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        feat.pipelineExecutableInfo = VK_TRUE;
        VkDeviceCreateInfo feat_dci = base;
        feat_dci.enabledExtensionCount = 1;
        feat_dci.ppEnabledExtensionNames = pe_ext;
        feat_dci.pNext = &feat;
        VkDevice other = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(ctx.phys, &feat_dci, nullptr, &other),
                      VK_SUCCESS,
                      "second feature-enabled pipeline-executable device "
                      "created");
        if (other) {
            uint32_t cnt = 0;
            EXPECT_RESULT(vkGetPipelineExecutablePropertiesKHR(
                              other, &pinfo, &cnt, nullptr),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "pipeline owned by another device rejected");
            EXPECT_RESULT(vkGetPipelineExecutableStatisticsKHR(
                              other, &einfo, &cnt, nullptr),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "statistics pipeline owned by another device "
                          "rejected");
            EXPECT_RESULT(
                vkGetPipelineExecutableInternalRepresentationsKHR(
                    other, &einfo, &cnt, nullptr),
                VK_ERROR_INITIALIZATION_FAILED,
                "IR pipeline owned by another device rejected");
            vkDestroyDevice(other, nullptr);
        }
    }

    if (gpipe_plain) vkDestroyPipeline(ctx.device, gpipe_plain, nullptr);
    if (gpipe_both) vkDestroyPipeline(ctx.device, gpipe_both, nullptr);
    if (glayout) vkDestroyPipelineLayout(ctx.device, glayout, nullptr);
    if (fs) vkDestroyShaderModule(ctx.device, fs, nullptr);
    if (vs) vkDestroyShaderModule(ctx.device, vs, nullptr);
    if (pipe_both) vkDestroyPipeline(ctx.device, pipe_both, nullptr);
    if (pipe_ir) vkDestroyPipeline(ctx.device, pipe_ir, nullptr);
    if (pipe_stats) vkDestroyPipeline(ctx.device, pipe_stats, nullptr);
    if (pipe_plain) vkDestroyPipeline(ctx.device, pipe_plain, nullptr);
    if (mod) vkDestroyShaderModule(ctx.device, mod, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    return g_failures == failures_before;
}

bool test_memory_priority(Ctx& ctx) {
    // VK_EXT_memory_priority bounded validation matrix: extension metadata,
    // truthful feature query, pageable extension/command absence, direct and
    // nested feature gating, boolean validation, extension-only devices, and
    // VkMemoryPriorityAllocateInfoEXT positive/negative pNext chains.  The
    // priority hint is a scheduling hint only; allocation size/budget
    // accounting is unchanged.
    const int failures_before = g_failures;
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        uint32_t mp_count = 0;
        uint32_t mp_version = 0;
        bool pageable = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, "VK_EXT_memory_priority") == 0) {
                ++mp_count;
                mp_version = e.specVersion;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_pageable_device_local_memory") == 0)
                pageable = true;
        }
        EXPECT(mp_count == 1 && mp_version == 1,
               "VK_EXT_memory_priority advertised once at spec version 1");
        EXPECT(!pageable,
               "VK_EXT_pageable_device_local_memory not advertised (no "
               "OS-pageable device-local memory)");
        VkPhysicalDeviceMemoryPriorityFeaturesEXT q{};
        q.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
        q.memoryPriority = VK_FALSE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &q;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(q.memoryPriority == VK_TRUE,
               "memoryPriority feature queried true");
        VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pq{};
        pq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT;
        pq.pageableDeviceLocalMemory = VK_TRUE;
        VkPhysicalDeviceFeatures2 pf2{};
        pf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        pf2.pNext = &pq;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &pf2);
        EXPECT(pq.pageableDeviceLocalMemory == VK_FALSE,
               "pageableDeviceLocalMemory feature queried false");
    }

    auto usage = [&]() -> VkDeviceSize {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b{};
        b.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &b;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        return b.heapUsage[0];
    };
    auto make_dev = [&](const char* const* exts, uint32_t ext_count,
                        const void* pnext, VkDevice* out) -> VkResult {
        *out = VK_NULL_HANDLE;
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
        dci.enabledExtensionCount = ext_count;
        dci.ppEnabledExtensionNames = ext_count ? exts : nullptr;
        dci.pNext = const_cast<void*>(pnext);
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };

    const char* mp_ext[] = {"VK_EXT_memory_priority"};
    VkPhysicalDeviceMemoryPriorityFeaturesEXT mp{};
    mp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
    mp.memoryPriority = VK_TRUE;
    for (bool nested : {false, true}) {
        VkPhysicalDeviceFeatures2 wrap{};
        wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        wrap.pNext = &mp;
        const void* pnext =
            nested ? static_cast<const void*>(&wrap)
                   : static_cast<const void*>(&mp);
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT(make_dev(nullptr, 0, pnext, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               nested ? "nested memoryPriority feature requires the extension"
                      : "direct memoryPriority feature requires the extension");
        if (bad) vkDestroyDevice(bad, nullptr);
        VkDevice ok = VK_NULL_HANDLE;
        EXPECT(make_dev(mp_ext, 1, pnext, &ok) == VK_SUCCESS &&
                   ok != VK_NULL_HANDLE,
               nested ? "nested memoryPriority extension+feature device "
                        "created"
                      : "direct memoryPriority extension+feature device "
                        "created");
        if (ok) vkDestroyDevice(ok, nullptr);
    }
    mp.memoryPriority = static_cast<VkBool32>(2);
    for (bool nested : {false, true}) {
        VkPhysicalDeviceFeatures2 wrap{};
        wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        wrap.pNext = &mp;
        const void* pnext =
            nested ? static_cast<const void*>(&wrap)
                   : static_cast<const void*>(&mp);
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT(make_dev(mp_ext, 1, pnext, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               nested ? "nested non-boolean memoryPriority rejected"
                      : "direct non-boolean memoryPriority rejected");
        if (bad) vkDestroyDevice(bad, nullptr);
    }
    mp.memoryPriority = VK_FALSE;
    VkDevice nofeat = VK_NULL_HANDLE;
    EXPECT(make_dev(mp_ext, 1, &mp, &nofeat) == VK_SUCCESS &&
               nofeat != VK_NULL_HANDLE,
           "memory priority extension-only (feature false) device created");
    VkDevice mpdev = VK_NULL_HANDLE;
    mp.memoryPriority = VK_TRUE;
    EXPECT(make_dev(mp_ext, 1, &mp, &mpdev) == VK_SUCCESS &&
               mpdev != VK_NULL_HANDLE,
           "memory priority extension+feature device created");
    const char* pageable_ext[] = {"VK_EXT_pageable_device_local_memory"};
    VkDevice pagedev = VK_NULL_HANDLE;
    EXPECT(make_dev(pageable_ext, 1, nullptr, &pagedev) ==
                   VK_ERROR_EXTENSION_NOT_PRESENT &&
               pagedev == VK_NULL_HANDLE,
           "unadvertised VK_EXT_pageable_device_local_memory refused");
    if (pagedev) vkDestroyDevice(pagedev, nullptr);
    if (mpdev) {
        EXPECT(vkGetDeviceProcAddr(mpdev,
                                   "vkSetDeviceMemoryPriorityEXT") == nullptr,
               "vkSetDeviceMemoryPriorityEXT not resolved without pageable "
               "extension");
    }

    const VkDeviceSize kSize = 4096;
    auto make_ai = [&](const void* pnext) {
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.pNext = pnext;
        ai.allocationSize = kSize;
        ai.memoryTypeIndex = 0;
        return ai;
    };
    if (ctx.device) {
        const VkDeviceSize before = usage();
        VkMemoryPriorityAllocateInfoEXT pri{};
        pri.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
        pri.priority = 0.75f;
        VkMemoryAllocateInfo ai = make_ai(&pri);
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT_RESULT(vkAllocateMemory(ctx.device, &ai, nullptr, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "priority allocate info requires extension");
        EXPECT(mem == VK_NULL_HANDLE && usage() == before,
               "ungated priority allocation leaves no memory or heap usage");
    }
    if (nofeat) {
        const VkDeviceSize before = usage();
        VkMemoryPriorityAllocateInfoEXT pri{};
        pri.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
        pri.priority = 0.5f;
        VkMemoryAllocateInfo ai = make_ai(&pri);
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT_RESULT(vkAllocateMemory(nofeat, &ai, nullptr, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "priority allocate info requires memoryPriority feature");
        EXPECT(mem == VK_NULL_HANDLE && usage() == before,
               "feature-gated priority allocation leaks no state");
        ai.pNext = nullptr;
        EXPECT_RESULT(vkAllocateMemory(nofeat, &ai, nullptr, &mem),
                      VK_SUCCESS,
                      "extension-only device allocates without priority "
                      "struct");
        if (mem) vkFreeMemory(nofeat, mem, nullptr);
        EXPECT(usage() == before,
               "extension-only device free restores heap usage");
    }
    if (mpdev) {
        const VkDeviceSize before = usage();
        auto alloc_and_check = [&](float value, const char* what,
                                   VkResult want) {
            VkMemoryPriorityAllocateInfoEXT pri{};
            pri.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
            pri.priority = value;
            VkMemoryAllocateInfo ai = make_ai(&pri);
            VkDeviceMemory mem = VK_NULL_HANDLE;
            EXPECT_RESULT(vkAllocateMemory(mpdev, &ai, nullptr, &mem), want,
                          what);
            if (want == VK_SUCCESS) {
                float stored = -1.0f;
                VK_CHECK(aurora_icd_test_get_memory_priority(mpdev, mem,
                                                             &stored));
                EXPECT(stored == value,
                       "stored memory priority matches allocation hint");
                EXPECT(usage() == before + kSize,
                       "priority allocation uses unchanged heap accounting");
                vkFreeMemory(mpdev, mem, nullptr);
                EXPECT(usage() == before,
                       "freeing priority allocation restores heap usage");
            } else {
                EXPECT(mem == VK_NULL_HANDLE && usage() == before,
                       "failed priority allocation leaves no memory or heap "
                       "usage");
            }
        };
        alloc_and_check(0.0f, "priority 0 accepted", VK_SUCCESS);
        alloc_and_check(0.25f, "priority 0.25 accepted", VK_SUCCESS);
        alloc_and_check(0.5f, "priority 0.5 accepted", VK_SUCCESS);
        alloc_and_check(1.0f, "priority 1 accepted", VK_SUCCESS);
        alloc_and_check(-0.001f, "negative priority rejected",
                        VK_ERROR_INITIALIZATION_FAILED);
        alloc_and_check(1.001f, "priority above 1 rejected",
                        VK_ERROR_INITIALIZATION_FAILED);
        alloc_and_check(std::numeric_limits<float>::quiet_NaN(),
                        "NaN priority rejected", VK_ERROR_INITIALIZATION_FAILED);
        alloc_and_check(std::numeric_limits<float>::infinity(),
                        "infinite priority rejected",
                        VK_ERROR_INITIALIZATION_FAILED);
        alloc_and_check(-std::numeric_limits<float>::infinity(),
                        "negative infinite priority rejected",
                        VK_ERROR_INITIALIZATION_FAILED);

        // Default priority 0.5 when the pNext structure is absent.
        {
            VkMemoryAllocateInfo ai = make_ai(nullptr);
            VkDeviceMemory mem = VK_NULL_HANDLE;
            EXPECT_RESULT(vkAllocateMemory(mpdev, &ai, nullptr, &mem),
                          VK_SUCCESS, "plain allocation without priority");
            float stored = -1.0f;
            VK_CHECK(aurora_icd_test_get_memory_priority(mpdev, mem,
                                                         &stored));
            EXPECT(stored == 0.5f,
                   "default memory priority is 0.5 when structure absent");
            vkFreeMemory(mpdev, mem, nullptr);
        }

        // Malformed sType / duplicate / unknown / cyclic pNext chains.
        {
            VkMemoryPriorityAllocateInfoEXT bads{};
            bads.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            bads.priority = 0.5f;
            VkMemoryAllocateInfo ai = make_ai(&bads);
            VkDeviceMemory mem = VK_NULL_HANDLE;
            EXPECT_RESULT(vkAllocateMemory(mpdev, &ai, nullptr, &mem),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "priority pNext bad sType rejected");
            EXPECT(mem == VK_NULL_HANDLE && usage() == before,
                   "bad priority sType leaves no state");

            VkMemoryPriorityAllocateInfoEXT p1{};
            p1.sType =
                VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
            p1.priority = 0.5f;
            VkMemoryPriorityAllocateInfoEXT p2 = p1;
            p1.pNext = &p2;
            ai = make_ai(&p1);
            EXPECT_RESULT(vkAllocateMemory(mpdev, &ai, nullptr, &mem),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "duplicate priority pNext structure rejected");
            EXPECT(mem == VK_NULL_HANDLE && usage() == before,
                   "duplicate priority leaves no state");

            p1.pNext = nullptr;
            VkBaseInStructure unknown{};
            unknown.sType = static_cast<VkStructureType>(0x7fff0f01);
            p1.pNext = &unknown;
            ai = make_ai(&p1);
            EXPECT_RESULT(vkAllocateMemory(mpdev, &ai, nullptr, &mem),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "unknown pNext alongside priority rejected");
            EXPECT(mem == VK_NULL_HANDLE && usage() == before,
                   "unknown priority chain leaves no state");

            p1.pNext = &p1;
            ai = make_ai(&p1);
            EXPECT_RESULT(vkAllocateMemory(mpdev, &ai, nullptr, &mem),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "cyclic priority pNext chain rejected");
            EXPECT(mem == VK_NULL_HANDLE && usage() == before,
                   "cyclic priority chain leaves no state");
        }

        // Priority hint composes with a dedicated allocation pNext structure.
        {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = kSize;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VkBuffer buf = VK_NULL_HANDLE;
            VK_CHECK(vkCreateBuffer(mpdev, &bci, nullptr, &buf));
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(mpdev, buf, &req);
            VkMemoryDedicatedAllocateInfo ded{};
            ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
            ded.buffer = buf;
            VkMemoryPriorityAllocateInfoEXT pri{};
            pri.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
            pri.priority = 0.9f;
            pri.pNext = &ded;
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.pNext = &pri;
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = 0;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            EXPECT_RESULT(vkAllocateMemory(mpdev, &ai, nullptr, &mem),
                          VK_SUCCESS,
                          "dedicated allocation with priority accepted");
            if (mem) {
                float stored = -1.0f;
                VK_CHECK(aurora_icd_test_get_memory_priority(mpdev, mem,
                                                             &stored));
                EXPECT(stored == 0.9f,
                       "dedicated allocation stores priority hint");
                EXPECT_RESULT(vkBindBufferMemory(mpdev, buf, mem, 0),
                              VK_SUCCESS,
                              "priority+dedicated memory binds to buffer");
                vkFreeMemory(mpdev, mem, nullptr);
            }
            vkDestroyBuffer(mpdev, buf, nullptr);
        }
        EXPECT(usage() == before,
               "memory priority matrix returns heap usage to baseline");
    }
    if (nofeat) vkDestroyDevice(nofeat, nullptr);
    if (mpdev) vkDestroyDevice(mpdev, nullptr);
    return g_failures == failures_before;
}

bool test_map_memory2(Ctx& ctx) {
    // VK_KHR_map_memory2 bounded validation matrix: metadata (spec 1, no
    // feature struct/dependencies), command resolution and extension gating,
    // struct/pointer/flag/pNext/ownership validation, range and VK_WHOLE_SIZE
    // rules, already-mapped/not-mapped/destroyed-state rejection, and
    // no-write-on-failure/no-state-corruption behavior.
    const int failures_before = g_failures;
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        uint32_t count = 0;
        uint32_t version = 0;
        bool placed = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, "VK_KHR_map_memory2") == 0) {
                ++count;
                version = e.specVersion;
            }
            if (std::strcmp(e.extensionName, "VK_EXT_map_memory_placed") == 0)
                placed = true;
        }
        EXPECT(count == 1 && version == 1,
               "VK_KHR_map_memory2 advertised once at spec version 1");
        EXPECT(!placed, "VK_EXT_map_memory_placed not advertised");
        EXPECT(vkGetDeviceProcAddr(ctx.device, "vkMapMemory2KHR") == nullptr &&
                   vkGetDeviceProcAddr(ctx.device, "vkUnmapMemory2KHR") ==
                       nullptr,
               "map_memory2 commands hidden without extension");
        VkMemoryMapInfoKHR hidden{};
        hidden.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
        hidden.size = VK_WHOLE_SIZE;
        void* hp = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1));
        EXPECT_RESULT(vkMapMemory2KHR(ctx.device, &hidden, &hp),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "direct map2 gated on enabled extension");
        EXPECT(hp == reinterpret_cast<void*>(static_cast<uintptr_t>(0x1)),
               "gated map2 leaves ppData unchanged");
        VkMemoryUnmapInfoKHR hu{};
        hu.sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR;
        EXPECT_RESULT(vkUnmapMemory2KHR(ctx.device, &hu),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "direct unmap2 gated on enabled extension");
    }

    auto make_dev = [&](const char* const* exts, uint32_t ext_count,
                        VkDevice* out) -> VkResult {
        *out = VK_NULL_HANDLE;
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
        dci.enabledExtensionCount = ext_count;
        dci.ppEnabledExtensionNames = exts;
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };
    const char* map_ext[] = {"VK_KHR_map_memory2"};
    VkDevice mapdev = VK_NULL_HANDLE;
    VkDevice mapdev2 = VK_NULL_HANDLE;
    EXPECT_RESULT(make_dev(map_ext, 1, &mapdev), VK_SUCCESS,
                  "map_memory2 device created");
    EXPECT_RESULT(make_dev(map_ext, 1, &mapdev2), VK_SUCCESS,
                  "second map_memory2 device created");
    if (!mapdev || !mapdev2) {
        if (mapdev) vkDestroyDevice(mapdev, nullptr);
        if (mapdev2) vkDestroyDevice(mapdev2, nullptr);
        return g_failures == failures_before;
    }
    EXPECT(vkGetDeviceProcAddr(mapdev, "vkMapMemory2KHR") != nullptr &&
               vkGetDeviceProcAddr(mapdev, "vkUnmapMemory2KHR") != nullptr,
           "map_memory2 commands resolve with extension enabled");

    const VkDeviceSize kSize = 4096;
    auto alloc = [&](VkDevice dev, VkDeviceSize size,
                     VkDeviceMemory* out) -> VkResult {
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = size;
        ai.memoryTypeIndex = 0;
        return vkAllocateMemory(dev, &ai, nullptr, out);
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceMemory mem2 = VK_NULL_HANDLE;
    EXPECT_RESULT(alloc(mapdev, kSize, &mem), VK_SUCCESS,
                  "map_memory2 host-visible allocation");
    EXPECT_RESULT(alloc(mapdev2, kSize, &mem2), VK_SUCCESS,
                  "second device allocation");
    if (!mem || !mem2) {
        if (mem) vkFreeMemory(mapdev, mem, nullptr);
        if (mem2) vkFreeMemory(mapdev2, mem2, nullptr);
        vkDestroyDevice(mapdev2, nullptr);
        vkDestroyDevice(mapdev, nullptr);
        return g_failures == failures_before;
    }

    void* sentinel = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1234));
    VkBaseInStructure dummy{};
    dummy.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    VkMemoryMapInfoKHR mi{};
    mi.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
    mi.memory = mem;
    mi.offset = 0;
    mi.size = VK_WHOLE_SIZE;
    VkMemoryUnmapInfoKHR ui{};
    ui.sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR;
    ui.memory = mem;

    // Positive map2/unmap2 and bidirectional legacy interoperability.
    void* base = nullptr;
    EXPECT_RESULT(vkMapMemory2KHR(mapdev, &mi, &base), VK_SUCCESS,
                  "map2 whole-size positive");
    EXPECT(base != nullptr, "map2 returns host pointer");
    if (base) {
        std::memset(base, 0x3c, static_cast<size_t>(kSize));
    }
    void* p = sentinel;
    EXPECT_RESULT(vkMapMemory2KHR(mapdev, &mi, &p),
                  VK_ERROR_MEMORY_MAP_FAILED,
                  "map2 rejects already-mapped memory");
    EXPECT(p == sentinel, "failed already-mapped map2 leaves ppData intact");
    p = sentinel;
    EXPECT_RESULT(vkMapMemory(mapdev, mem, 0, VK_WHOLE_SIZE, 0, &p),
                  VK_ERROR_MEMORY_MAP_FAILED,
                  "legacy map rejects map2-mapped memory");
    EXPECT(p == sentinel, "failed legacy map leaves ppData intact");
    vkUnmapMemory(mapdev, mem);  // legacy unmap clears map2 mapping
    EXPECT_RESULT(vkUnmapMemory2KHR(mapdev, &ui),
                  VK_ERROR_MEMORY_MAP_FAILED,
                  "unmap2 rejects not-mapped memory");
    void* lp = nullptr;
    EXPECT_RESULT(vkMapMemory(mapdev, mem, 0, VK_WHOLE_SIZE, 0, &lp),
                  VK_SUCCESS, "legacy map after map2/legacy unmap");
    EXPECT(lp && static_cast<uint8_t*>(lp)[0] == 0x3c,
           "legacy map sees bytes written through map2 pointer");
    EXPECT_RESULT(vkUnmapMemory2KHR(mapdev, &ui), VK_SUCCESS,
                  "unmap2 clears legacy mapping");

    // Subrange and VK_WHOLE_SIZE sizes/offsets.
    mi.offset = 256;
    mi.size = 512;
    void* sub = nullptr;
    EXPECT_RESULT(vkMapMemory2KHR(mapdev, &mi, &sub), VK_SUCCESS,
                  "map2 subrange positive");
    EXPECT(sub != nullptr, "map2 subrange returns host pointer");
    if (sub) {
        for (uint32_t i = 0; i < 512; ++i)
            static_cast<uint8_t*>(sub)[i] = static_cast<uint8_t>(i ^ 0xa5);
        // Flush/invalidate validate the tracked mapped range of the subrange.
        VkMappedMemoryRange fr{};
        fr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        fr.memory = mem;
        fr.offset = 256;
        fr.size = 512;
        EXPECT_RESULT(vkFlushMappedMemoryRanges(mapdev, 1, &fr), VK_SUCCESS,
                      "flush inside map2 subrange accepted");
        EXPECT_RESULT(vkInvalidateMappedMemoryRanges(mapdev, 1, &fr),
                      VK_SUCCESS,
                      "invalidate inside map2 subrange accepted");
        fr.offset = 0;
        fr.size = 64;
        EXPECT(vkFlushMappedMemoryRanges(mapdev, 1, &fr) != VK_SUCCESS,
               "flush outside mapped subrange rejected");
        fr.offset = 256;
        fr.size = 768;
        EXPECT(vkInvalidateMappedMemoryRanges(mapdev, 1, &fr) != VK_SUCCESS,
               "invalidate range beyond mapped subrange rejected");
        fr.offset = 320;
        fr.size = VK_WHOLE_SIZE;
        EXPECT_RESULT(vkFlushMappedMemoryRanges(mapdev, 1, &fr), VK_SUCCESS,
                      "flush WHOLE within mapped subrange accepted");
        fr.offset = 272;
        fr.size = 64;
        EXPECT(vkFlushMappedMemoryRanges(mapdev, 1, &fr) != VK_SUCCESS,
               "flush misaligned offset rejected");
        // Failed unmap attempts must not disturb an active mapping.
        VkMemoryUnmapInfoKHR bad_ui = ui;
        bad_ui.flags = VK_MEMORY_UNMAP_RESERVE_BIT_EXT;
        EXPECT(vkUnmapMemory2KHR(mapdev, &bad_ui) != VK_SUCCESS,
               "unmap2 reserve flag rejected");
        bad_ui = ui;
        bad_ui.pNext = &dummy;
        EXPECT(vkUnmapMemory2KHR(mapdev, &bad_ui) != VK_SUCCESS,
               "unmap2 non-null pNext rejected");
        p = sentinel;
        EXPECT(vkMapMemory(mapdev, mem, 0, VK_WHOLE_SIZE, 0, &p) !=
                       VK_SUCCESS &&
                   p == sentinel,
               "mapping still active after failed unmap2 attempts");
        EXPECT_RESULT(vkUnmapMemory2KHR(mapdev, &ui), VK_SUCCESS,
                      "unmap2 clears subrange mapping");
        fr.offset = 256;
        fr.size = 512;
        EXPECT(vkFlushMappedMemoryRanges(mapdev, 1, &fr) != VK_SUCCESS,
               "flush after unmap2 rejected as not mapped");
    }
    // Edge valid range: last byte and offset>0 with VK_WHOLE_SIZE.
    mi.offset = kSize - 1;
    mi.size = 1;
    p = sentinel;
    EXPECT_RESULT(vkMapMemory2KHR(mapdev, &mi, &p), VK_SUCCESS,
                  "map2 last-byte subrange positive");
    if (p != sentinel) vkUnmapMemory(mapdev, mem);
    mi.offset = 64;
    mi.size = VK_WHOLE_SIZE;
    p = sentinel;
    EXPECT_RESULT(vkMapMemory2KHR(mapdev, &mi, &p), VK_SUCCESS,
                  "map2 non-zero offset VK_WHOLE_SIZE positive");
    if (p != sentinel) {
        EXPECT_RESULT(vkUnmapMemory2KHR(mapdev, &ui), VK_SUCCESS,
                      "unmap2 non-zero offset whole mapping");
    }

    // Negative structure/pointer/flag/pNext matrix, all with no ppData write
    // and no state corruption.
    {
        mi.offset = 0;
        mi.size = VK_WHOLE_SIZE;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(VK_NULL_HANDLE, &mi, &p) != VK_SUCCESS &&
                   p == sentinel,
               "null device rejected");
        EXPECT(vkMapMemory2KHR(mapdev, nullptr, &p) != VK_SUCCESS &&
                   p == sentinel,
               "null map info rejected");
        EXPECT(vkMapMemory2KHR(mapdev, &mi, nullptr) != VK_SUCCESS,
               "null ppData rejected");
        VkMemoryMapInfoKHR bad = mi;
        bad.sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "bad map info sType rejected");
        bad = mi;
        bad.memory = VK_NULL_HANDLE;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "null memory rejected");
        bad = mi;
        bad.flags = VK_MEMORY_MAP_PLACED_BIT_EXT;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "placed map flag rejected without EXT/map_placed");
        bad.flags = 0x2u;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "unknown map flag rejected");
        bad = mi;
        VkMemoryMapPlacedInfoEXT placed{};
        placed.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT;
        bad.pNext = &placed;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "placed pNext struct rejected without EXT/map_placed");
        bad.pNext = &dummy;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "unknown map pNext struct rejected");
        // Offset/size rules.
        bad = mi;
        bad.offset = kSize;
        bad.size = VK_WHOLE_SIZE;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "offset equal to memory size rejected");
        bad.offset = kSize + 1;
        bad.size = 1;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "offset beyond memory size rejected");
        bad = mi;
        bad.offset = 0;
        bad.size = 0;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "zero non-WHOLE_SIZE rejected");
        bad = mi;
        bad.offset = 1;
        bad.size = kSize;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "size beyond memory minus offset rejected");
        bad = mi;
        bad.offset = kSize - 1;
        bad.size = 2;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "size overflowing memory end rejected");
        // Ownership: another device's memory is rejected by both APIs.
        bad = mi;
        bad.memory = mem2;
        p = sentinel;
        EXPECT(vkMapMemory2KHR(mapdev, &bad, &p) != VK_SUCCESS &&
                   p == sentinel,
               "unowned memory rejected by map2");
        p = sentinel;
        EXPECT(vkMapMemory(mapdev, mem2, 0, VK_WHOLE_SIZE, 0, &p) !=
                       VK_SUCCESS &&
                   p == sentinel,
               "unowned memory rejected by legacy map");
        // Unmap2 negative structure/flag/ownership/state rules.
        EXPECT(vkUnmapMemory2KHR(VK_NULL_HANDLE, &ui) != VK_SUCCESS,
               "unmap2 null device rejected");
        EXPECT(vkUnmapMemory2KHR(mapdev, nullptr) != VK_SUCCESS,
               "unmap2 null info rejected");
        VkMemoryUnmapInfoKHR badu = ui;
        badu.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
        EXPECT(vkUnmapMemory2KHR(mapdev, &badu) != VK_SUCCESS,
               "unmap2 bad sType rejected");
        badu = ui;
        badu.memory = VK_NULL_HANDLE;
        EXPECT(vkUnmapMemory2KHR(mapdev, &badu) != VK_SUCCESS,
               "unmap2 null memory rejected");
        badu = ui;
        badu.memory = mem2;
        EXPECT(vkUnmapMemory2KHR(mapdev, &badu) != VK_SUCCESS,
               "unmap2 unowned memory rejected");
        // Failed map attempts leave memory contents and mapping state intact.
        p = sentinel;
        EXPECT_RESULT(vkMapMemory2KHR(mapdev, &mi, &p), VK_SUCCESS,
                      "map2 succeeds after negative matrix");
        if (p != sentinel) {
            bool unchanged = true;
            const uint8_t* b = static_cast<const uint8_t*>(p);
            for (uint32_t i = 0; i < 256; ++i)
                if (b[i] != 0x3c) unchanged = false;
            for (uint32_t i = 0; i < 512; ++i)
                if (b[256 + i] != static_cast<uint8_t>(i ^ 0xa5))
                    unchanged = false;
            for (uint32_t i = 768; i < kSize; ++i)
                if (b[i] != 0x3c) unchanged = false;
            EXPECT(unchanged,
                   "failed map/unmap attempts preserve memory contents");
            vkUnmapMemory(mapdev, mem);
        }
    }

    // Destroyed memory handles must be rejected without writing ppData.
    {
        VkDeviceMemory dead = VK_NULL_HANDLE;
        EXPECT_RESULT(alloc(mapdev, kSize, &dead), VK_SUCCESS,
                      "allocation for destroyed-handle test");
        if (dead) vkFreeMemory(mapdev, dead, nullptr);
        void* dp = sentinel;
        VkMemoryMapInfoKHR dmi = mi;
        dmi.memory = dead;
        EXPECT(vkMapMemory2KHR(mapdev, &dmi, &dp) != VK_SUCCESS &&
                   dp == sentinel,
               "destroyed memory rejected by map2 without write");
        VkMemoryUnmapInfoKHR dui = ui;
        dui.memory = dead;
        EXPECT(vkUnmapMemory2KHR(mapdev, &dui) != VK_SUCCESS,
               "destroyed memory rejected by unmap2");
    }

    vkFreeMemory(mapdev2, mem2, nullptr);
    vkFreeMemory(mapdev, mem, nullptr);
    vkDestroyDevice(mapdev2, nullptr);
    vkDestroyDevice(mapdev, nullptr);
    return g_failures == failures_before;
}

bool test_maintenance6(Ctx& ctx) {
    // VK_KHR_maintenance6 bounded validation/execution matrix: truthful
    // metadata, *2 descriptor and push-constant parity with legacy commands,
    // optional push-descriptor commands, VkBindMemoryStatusKHR semantics and
    // loud rejection of malformed pNext/sType/stage/pointer/extension-gated
    // forms.
    const int failures_before = g_failures;
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        uint32_t count = 0;
        bool spec1 = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, "VK_KHR_maintenance6") == 0) {
                ++count;
                spec1 = e.specVersion == 1;
            }
        }
        EXPECT(count == 1 && spec1,
               "VK_KHR_maintenance6 advertised once at spec version 1");
        VkPhysicalDeviceMaintenance6FeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(f.maintenance6 == VK_TRUE,
               "maintenance6 feature queried true on 1.3");
        VkPhysicalDeviceMaintenance6PropertiesKHR p{};
        p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &p;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        EXPECT(p.blockTexelViewCompatibleMultipleLayers == VK_FALSE &&
                   p.maxCombinedImageSamplerDescriptorCount == 1 &&
                   p.fragmentShadingRateClampCombinerInputs == VK_FALSE,
               "maintenance6 properties truthful");
    }

    struct TempDev {
        VkDevice device = VK_NULL_HANDLE;
        VkQueue queue = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cb = VK_NULL_HANDLE;
    };
    auto make_dev = [&](const std::vector<const char*>& exts,
                        bool m6_feature, bool rob2_null,
                        TempDev* out) -> VkResult {
        *out = TempDev{};
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceMaintenance6FeaturesKHR m6{};
        m6.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
        m6.maintenance6 = m6_feature ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceRobustness2FeaturesEXT rob{};
        rob.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        rob.nullDescriptor = rob2_null ? VK_TRUE : VK_FALSE;
        if (rob2_null) m6.pNext = &rob;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &m6;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pNext = &f2;
        dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
        VkResult r = vkCreateDevice(ctx.phys, &dci, nullptr, &out->device);
        if (r != VK_SUCCESS) return r;
        vkGetDeviceQueue(out->device, 0, 0, &out->queue);
        VkCommandPoolCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpi.queueFamilyIndex = 0;
        if (vkCreateCommandPool(out->device, &cpi, nullptr, &out->pool) !=
            VK_SUCCESS)
            return VK_ERROR_INITIALIZATION_FAILED;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = out->pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(out->device, &ai, &out->cb) !=
            VK_SUCCESS)
            return VK_ERROR_INITIALIZATION_FAILED;
        return VK_SUCCESS;
    };
    auto destroy_dev = [&](TempDev* d) {
        if (!d) return;
        if (d->device) {
            if (d->pool) vkDestroyCommandPool(d->device, d->pool, nullptr);
            vkDestroyDevice(d->device, nullptr);
        }
        *d = TempDev{};
    };
    auto load_spv = [&](VkDevice dev, const std::string& name) {
        auto blob = read_file(std::string(AURORA_SPV_DIR) + "/" + name);
        VkShaderModule m = VK_NULL_HANDLE;
        if (blob.empty()) {
            ++g_failures;
            return m;
        }
        VkShaderModuleCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize = blob.size();
        si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
        if (vkCreateShaderModule(dev, &si, nullptr, &m) != VK_SUCCESS) {
            ++g_failures;
            return static_cast<VkShaderModule>(VK_NULL_HANDLE);
        }
        return m;
    };
    struct OwnedBuf {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* mapped = nullptr;
    };
    auto make_buf = [&](VkDevice dev, VkDeviceSize size,
                        VkBufferUsageFlags usage, OwnedBuf* out) -> bool {
        *out = OwnedBuf{};
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &out->buffer) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, out->buffer, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(dev, &mai, nullptr, &out->memory) != VK_SUCCESS)
            return false;
        if (vkBindBufferMemory(dev, out->buffer, out->memory, 0) != VK_SUCCESS)
            return false;
        if (vkMapMemory(dev, out->memory, 0, VK_WHOLE_SIZE, 0,
                        &out->mapped) != VK_SUCCESS)
            return false;
        std::memset(out->mapped, 0, static_cast<size_t>(size));
        return true;
    };
    auto destroy_buf = [&](VkDevice dev, OwnedBuf* b) {
        if (!b) return;
        if (b->mapped) vkUnmapMemory(dev, b->memory);
        if (b->buffer) vkDestroyBuffer(dev, b->buffer, nullptr);
        if (b->memory) vkFreeMemory(dev, b->memory, nullptr);
        *b = OwnedBuf{};
    };

    const char* m6_ext[] = {"VK_KHR_maintenance6"};
    const char* push_ext[] = {"VK_KHR_push_descriptor"};
    TempDev m6dev{}, ext_only{}, push_only{};
    EXPECT_RESULT(make_dev({"VK_KHR_maintenance6", "VK_KHR_push_descriptor"},
                           true, false, &m6dev),
                  VK_SUCCESS,
                  "maintenance6 feature device created");
    EXPECT_RESULT(make_dev({m6_ext[0]}, false, false, &ext_only), VK_SUCCESS,
                  "maintenance6 extension-only device created");
    EXPECT_RESULT(make_dev({push_ext[0]}, false, false, &push_only),
                  VK_SUCCESS,
                  "push-descriptor-only device created");
    if (!m6dev.device || !ext_only.device || !push_only.device) {
        destroy_dev(&m6dev);
        destroy_dev(&ext_only);
        destroy_dev(&push_only);
        return false;
    }

    // ---- VkBindMemoryStatusKHR matrix -----------------------------------
    {
        auto make_unbound = [&](VkDevice dev, VkBuffer* b,
                                VkDeviceMemory* mem,
                                VkMemoryRequirements* req) {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = 64;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vkCreateBuffer(dev, &bci, nullptr, b) != VK_SUCCESS) {
                ++g_failures;
                return;
            }
            vkGetBufferMemoryRequirements(dev, *b, req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req->size;
            mai.memoryTypeIndex = 0;
            if (vkAllocateMemory(dev, &mai, nullptr, mem) != VK_SUCCESS)
                ++g_failures;
        };
        VkBuffer b = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkMemoryRequirements req{};
        make_unbound(m6dev.device, &b, &mem, &req);
        VkResult result = VK_ERROR_UNKNOWN;
        VkBindMemoryStatusKHR st{};
        st.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        st.pResult = &result;
        VkBindBufferMemoryInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        bi.pNext = &st;
        bi.buffer = b;
        bi.memory = mem;
        bi.memoryOffset = 0;
        EXPECT_RESULT(vkBindBufferMemory2(m6dev.device, 1, &bi), VK_SUCCESS,
                      "bind buffer memory2 with status succeeds");
        EXPECT(result == VK_SUCCESS,
               "VkBindMemoryStatusKHR pResult reports VK_SUCCESS");

        // Missing extension/feature rejects the status structure loudly.
        VkBuffer eb = VK_NULL_HANDLE;
        VkDeviceMemory emem = VK_NULL_HANDLE;
        VkMemoryRequirements ereq{};
        make_unbound(ext_only.device, &eb, &emem, &ereq);
        VkResult er = VK_SUCCESS;
        VkBindMemoryStatusKHR est{};
        est.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        est.pResult = &er;
        VkBindBufferMemoryInfo ebi{};
        ebi.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        ebi.pNext = &est;
        ebi.buffer = eb;
        ebi.memory = emem;
        ebi.memoryOffset = 0;
        EXPECT_RESULT(vkBindBufferMemory2(ext_only.device, 1, &ebi),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "VkBindMemoryStatusKHR requires extension and "
                      "maintenance6 feature");
        EXPECT(er == VK_SUCCESS,
               "rejected status bind leaves pResult untouched");

        // Null pResult rejected.
        VkBindMemoryStatusKHR null_st{};
        null_st.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        null_st.pResult = nullptr;
        bi.pNext = &null_st;
        EXPECT_RESULT(vkBindBufferMemory2(m6dev.device, 1, &bi),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "VkBindMemoryStatusKHR null pResult rejected");

        // Duplicate status structures rejected.
        VkResult r1 = VK_SUCCESS, r2 = VK_SUCCESS;
        VkBindMemoryStatusKHR st1{};
        st1.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        st1.pResult = &r1;
        VkBindMemoryStatusKHR st2{};
        st2.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        st2.pResult = &r2;
        st1.pNext = &st2;
        bi.pNext = &st1;
        EXPECT_RESULT(vkBindBufferMemory2(m6dev.device, 1, &bi),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate VkBindMemoryStatusKHR rejected");

        // Bad status sType rejected loudly.
        VkBindMemoryStatusKHR bad_st{};
        bad_st.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bad_st.pResult = &r1;
        bi.pNext = &bad_st;
        EXPECT_RESULT(vkBindBufferMemory2(m6dev.device, 1, &bi),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "bad VkBindMemoryStatusKHR sType rejected");

        // Cyclic pNext chain rejected loudly.
        VkBindMemoryStatusKHR cyc{};
        cyc.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        cyc.pResult = &r1;
        cyc.pNext = &cyc;
        bi.pNext = &cyc;
        EXPECT_RESULT(vkBindBufferMemory2(m6dev.device, 1, &bi),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "cyclic bind-memory pNext chain rejected");

        // Partial failures are attempted per-bind and reported per-resource.
        VkBuffer b1 = VK_NULL_HANDLE;
        VkBuffer b2 = VK_NULL_HANDLE;
        VkDeviceMemory mem1 = VK_NULL_HANDLE;
        VkMemoryRequirements req1{};
        make_unbound(m6dev.device, &b1, &mem1, &req1);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 64;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(m6dev.device, &bci, nullptr, &b2));
        VkResult rr1 = VK_SUCCESS, rr2 = VK_SUCCESS;
        VkBindMemoryStatusKHR ms1{};
        ms1.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        ms1.pResult = &rr1;
        VkBindMemoryStatusKHR ms2{};
        ms2.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        ms2.pResult = &rr2;
        VkBindBufferMemoryInfo mbi[2]{};
        mbi[0].sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        mbi[0].pNext = &ms1;
        mbi[0].buffer = b1;
        mbi[0].memory = mem1;
        mbi[0].memoryOffset = 0;
        mbi[1].sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        mbi[1].pNext = &ms2;
        mbi[1].buffer = b2;
        mbi[1].memory = mem1;
        mbi[1].memoryOffset = req1.size;
        EXPECT_RESULT(vkBindBufferMemory2(m6dev.device, 2, mbi),
                      VK_ERROR_OUT_OF_DEVICE_MEMORY,
                      "bind memory2 continues per-bind and returns a failing "
                      "result");
        EXPECT(rr1 == VK_SUCCESS &&
                   rr2 == VK_ERROR_OUT_OF_DEVICE_MEMORY,
               "per-bind status results report success and failure");
        vkDestroyBuffer(m6dev.device, b1, nullptr);
        vkDestroyBuffer(m6dev.device, b2, nullptr);
        vkDestroyBuffer(m6dev.device, b, nullptr);
        vkDestroyBuffer(ext_only.device, eb, nullptr);
        vkFreeMemory(m6dev.device, mem, nullptr);
        vkFreeMemory(m6dev.device, mem1, nullptr);
        vkFreeMemory(ext_only.device, emem, nullptr);

        // VkBindImageMemoryInfo with status.
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {4, 4, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_LINEAR;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImage(m6dev.device, &ici, nullptr, &img));
        VkMemoryRequirements ireq{};
        vkGetImageMemoryRequirements(m6dev.device, img, &ireq);
        VkMemoryAllocateInfo imai{};
        imai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        imai.allocationSize = ireq.size;
        imai.memoryTypeIndex = 0;
        VkDeviceMemory imem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(m6dev.device, &imai, nullptr, &imem));
        VkResult ir = VK_ERROR_UNKNOWN;
        VkBindMemoryStatusKHR ist{};
        ist.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        ist.pResult = &ir;
        VkBindImageMemoryInfo ibi{};
        ibi.sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO;
        ibi.pNext = &ist;
        ibi.image = img;
        ibi.memory = imem;
        ibi.memoryOffset = 0;
        EXPECT_RESULT(vkBindImageMemory2(m6dev.device, 1, &ibi), VK_SUCCESS,
                      "bind image memory2 with status succeeds");
        EXPECT(ir == VK_SUCCESS,
               "VkBindMemoryStatusKHR image pResult reports VK_SUCCESS");
        vkDestroyImage(m6dev.device, img, nullptr);
        vkFreeMemory(m6dev.device, imem, nullptr);
    }

    // ---- descriptor/constant *2 commands and optional push descriptors ---
    VkShaderModule cs = load_spv(m6dev.device, "vecadd.spv");
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    OwnedBuf A{}, B{}, C{};
    float* a_ptr = nullptr;
    float* b_ptr = nullptr;
    float* c_ptr = nullptr;
    if (cs && make_buf(m6dev.device, 1024,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &A) &&
        make_buf(m6dev.device, 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                 &B) &&
        make_buf(m6dev.device, 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                 &C)) {
        a_ptr = static_cast<float*>(A.mapped);
        b_ptr = static_cast<float*>(B.mapped);
        c_ptr = static_cast<float*>(C.mapped);
        VkDescriptorSetLayoutBinding bind{0,
                                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                          1,
                                          VK_SHADER_STAGE_COMPUTE_BIT,
                                          nullptr};
        VkDescriptorSetLayoutBinding binds[3] = {bind, bind, bind};
        binds[1].binding = 1;
        binds[2].binding = 2;
        VkDescriptorSetLayoutCreateInfo sli{};
        sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        sli.bindingCount = 3;
        sli.pBindings = binds;
        VK_CHECK(vkCreateDescriptorSetLayout(m6dev.device, &sli, nullptr,
                                             &dsl));
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 8;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(m6dev.device, &pli, nullptr,
                                        &layout));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8};
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 2;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &dps;
        VK_CHECK(vkCreateDescriptorPool(m6dev.device, &dpi, nullptr, &pool));
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl;
        VK_CHECK(vkAllocateDescriptorSets(m6dev.device, &ai, &set));
        VkDescriptorBufferInfo dbi[3] = {
            {A.buffer, 0, VK_WHOLE_SIZE},
            {B.buffer, 0, VK_WHOLE_SIZE},
            {C.buffer, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet writes[3]{};
        for (int i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &dbi[i];
        }
        vkUpdateDescriptorSets(m6dev.device, 3, writes, 0, nullptr);
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = cs;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        VK_CHECK(vkCreateComputePipelines(m6dev.device, VK_NULL_HANDLE, 1,
                                          &cpi, nullptr, &pipeline));

        struct PushData {
            uint32_t n;
            float scale;
        };
        auto reset_and_begin = [&]() {
            vkResetCommandBuffer(m6dev.cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            if (vkBeginCommandBuffer(m6dev.cb, &bi) != VK_SUCCESS)
                ++g_failures;
        };
        auto submit = [&]() -> VkResult {
            if (vkEndCommandBuffer(m6dev.cb) != VK_SUCCESS)
                return VK_ERROR_INITIALIZATION_FAILED;
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &m6dev.cb;
            VkResult r = vkQueueSubmit(m6dev.queue, 1, &si, VK_NULL_HANDLE);
            if (r != VK_SUCCESS) return r;
            return vkQueueWaitIdle(m6dev.queue);
        };
        auto run_with = [&](bool use_v2, uint32_t n_val, float scale_val,
                            bool inject_bad_push, bool inject_bad_bind) {
            a_ptr[0] = 2.0f;
            b_ptr[0] = 3.0f;
            c_ptr[0] = 0.0f;
            PushData good{1u, 4.0f};
            reset_and_begin();
            vkCmdBindPipeline(m6dev.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                              pipeline);
            if (use_v2) {
                VkBindDescriptorSetsInfoKHR info{};
                info.sType =
                    VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR;
                info.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                info.layout = layout;
                info.firstSet = 0;
                info.descriptorSetCount = 1;
                info.pDescriptorSets = &set;
                vkCmdBindDescriptorSets2KHR(m6dev.cb, &info);
                if (inject_bad_bind) {
                    VkBaseInStructure unknown{};
                    unknown.sType = static_cast<VkStructureType>(0x7fff1234);
                    VkBindDescriptorSetsInfoKHR bad_info = info;
                    bad_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                    vkCmdBindDescriptorSets2KHR(m6dev.cb, &bad_info);
                    bad_info = info;
                    bad_info.pNext = &unknown;
                    vkCmdBindDescriptorSets2KHR(m6dev.cb, &bad_info);
                    bad_info = info;
                    bad_info.stageFlags = 0;
                    vkCmdBindDescriptorSets2KHR(m6dev.cb, &bad_info);
                    bad_info = info;
                    bad_info.stageFlags = VK_SHADER_STAGE_GEOMETRY_BIT;
                    vkCmdBindDescriptorSets2KHR(m6dev.cb, &bad_info);
                    bad_info = info;
                    bad_info.layout = VK_NULL_HANDLE;
                    vkCmdBindDescriptorSets2KHR(m6dev.cb, &bad_info);
                    bad_info = info;
                    bad_info.descriptorSetCount = 0;
                    vkCmdBindDescriptorSets2KHR(m6dev.cb, &bad_info);
                    bad_info = info;
                    bad_info.pDescriptorSets = nullptr;
                    vkCmdBindDescriptorSets2KHR(m6dev.cb, &bad_info);
                    bad_info = info;
                    bad_info.dynamicOffsetCount = 1;
                    bad_info.pDynamicOffsets = nullptr;
                    vkCmdBindDescriptorSets2KHR(m6dev.cb, &bad_info);
                    bad_info = info;
                    bad_info.firstSet = 4;
                    vkCmdBindDescriptorSets2KHR(m6dev.cb, &bad_info);
                    VkDescriptorSet null_set = VK_NULL_HANDLE;
                    bad_info = info;
                    bad_info.pDescriptorSets = &null_set;
                    vkCmdBindDescriptorSets2KHR(m6dev.cb, &bad_info);
                }
                VkPushConstantsInfoKHR pinfo{};
                pinfo.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR;
                pinfo.layout = layout;
                pinfo.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                pinfo.offset = 0;
                pinfo.size = 8;
                pinfo.pValues = &good;
                vkCmdPushConstants2KHR(m6dev.cb, &pinfo);
                if (inject_bad_push) {
                    VkBaseInStructure unknown{};
                    unknown.sType = static_cast<VkStructureType>(0x7fff5678);
                    VkPushConstantsInfoKHR bad = pinfo;
                    bad.pValues = &bad;
                    bad.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                    bad = pinfo;
                    bad.pValues = &bad;
                    bad.pNext = &unknown;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                    bad = pinfo;
                    bad.pValues = &bad;
                    bad.layout = VK_NULL_HANDLE;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                    bad = pinfo;
                    bad.pValues = &bad;
                    bad.stageFlags = 0;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                    bad = pinfo;
                    bad.pValues = &bad;
                    bad.stageFlags = VK_SHADER_STAGE_GEOMETRY_BIT;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                    bad = pinfo;
                    bad.pValues = &bad;
                    bad.offset = 2;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                    bad = pinfo;
                    bad.pValues = &bad;
                    bad.size = 6;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                    bad = pinfo;
                    bad.pValues = &bad;
                    bad.size = 0;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                    bad = pinfo;
                    bad.pValues = &bad;
                    bad.offset = 8;
                    bad.size = 4;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                    bad = pinfo;
                    bad.pValues = nullptr;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                    bad = pinfo;
                    bad.pValues = &bad;
                    bad.offset = 252;
                    bad.size = 8;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                    bad = pinfo;
                    bad.pValues = &bad;
                    VkPipelineLayoutCreateInfo dup{};
                    dup.sType =
                        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
                    VkPipelineLayoutCreateInfo dup2{};
                    dup2.sType =
                        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
                    dup.pNext = &dup2;
                    bad.pNext = &dup;
                    vkCmdPushConstants2KHR(m6dev.cb, &bad);
                }
            } else {
                vkCmdBindDescriptorSets(
                    m6dev.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                    &set, 0, nullptr);
                vkCmdPushConstants(m6dev.cb, layout,
                                   VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, &good);
            }
            vkCmdDispatch(m6dev.cb, 1, 1, 1);
            EXPECT_RESULT(submit(), VK_SUCCESS,
                          "maintenance6 command submission succeeds");
            (void)n_val;
            (void)scale_val;
        };

        // Positive execution through maintenance6 *2 commands.
        run_with(true, 1, 4.0f, false, false);
        EXPECT(c_ptr[0] == 11.0f,
               "vkCmdBindDescriptorSets2KHR/vkCmdPushConstants2KHR positive "
               "execution");
        // Invalid *2 commands are no-ops: previous bound set/push constants
        // remain active and the dispatch still produces 11.
        run_with(true, 1, 4.0f, true, true);
        EXPECT(c_ptr[0] == 11.0f,
               "invalid bind/push-constant *2 calls leave state unchanged");
        // Legacy parity.
        run_with(false, 1, 4.0f, false, false);
        EXPECT(c_ptr[0] == 11.0f, "legacy bind/push-constant parity");

        // Dynamic-offset validation.
        {
            VkDescriptorSetLayoutBinding db{};
            db.binding = 0;
            db.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
            db.descriptorCount = 1;
            db.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorSetLayoutCreateInfo dsli{};
            dsli.sType =
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dsli.bindingCount = 1;
            dsli.pBindings = &db;
            VkDescriptorSetLayout dyn_layout = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDescriptorSetLayout(m6dev.device, &dsli, nullptr,
                                                 &dyn_layout));
            VkPipelineLayoutCreateInfo dpli{};
            dpli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            dpli.setLayoutCount = 1;
            dpli.pSetLayouts = &dyn_layout;
            VkPipelineLayout dyn_pl = VK_NULL_HANDLE;
            VK_CHECK(vkCreatePipelineLayout(m6dev.device, &dpli, nullptr,
                                            &dyn_pl));
            VkDescriptorPoolSize ddps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                                      4};
            VkDescriptorPoolCreateInfo ddpi{};
            ddpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            ddpi.maxSets = 2;
            ddpi.poolSizeCount = 1;
            ddpi.pPoolSizes = &ddps;
            VkDescriptorPool dpool2 = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDescriptorPool(m6dev.device, &ddpi, nullptr,
                                            &dpool2));
            VkDescriptorSetAllocateInfo dai{};
            dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dai.descriptorPool = dpool2;
            dai.descriptorSetCount = 1;
            dai.pSetLayouts = &dyn_layout;
            VkDescriptorSet dset = VK_NULL_HANDLE;
            VK_CHECK(vkAllocateDescriptorSets(m6dev.device, &dai, &dset));
            reset_and_begin();
            VkBindDescriptorSetsInfoKHR info{};
            info.sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR;
            info.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            info.layout = dyn_pl;
            info.firstSet = 0;
            info.descriptorSetCount = 1;
            info.pDescriptorSets = &dset;
            uint32_t aligned = 16;
            uint32_t misaligned = 3;
            info.dynamicOffsetCount = 1;
            info.pDynamicOffsets = &aligned;
            vkCmdBindDescriptorSets2KHR(m6dev.cb, &info);
            info.pDynamicOffsets = &misaligned;
            vkCmdBindDescriptorSets2KHR(m6dev.cb, &info);
            info.pDynamicOffsets = nullptr;
            info.dynamicOffsetCount = 1;
            vkCmdBindDescriptorSets2KHR(m6dev.cb, &info);
            info.pDynamicOffsets = &aligned;
            info.dynamicOffsetCount = 0;
            vkCmdBindDescriptorSets2KHR(m6dev.cb, &info);
            VK_CHECK(vkEndCommandBuffer(m6dev.cb));
            vkResetCommandBuffer(m6dev.cb, 0);
            vkDestroyDescriptorPool(m6dev.device, dpool2, nullptr);
            vkDestroyPipelineLayout(m6dev.device, dyn_pl, nullptr);
            vkDestroyDescriptorSetLayout(m6dev.device, dyn_layout, nullptr);
        }

        // Optional push-descriptor *2 validation + positive execution and
        // template path on the device with both extensions.
        {
            VkDescriptorSetLayoutCreateInfo psli{};
            psli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            psli.flags =
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
            psli.bindingCount = 3;
            psli.pBindings = binds;
            VkDescriptorSetLayout push_layout = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDescriptorSetLayout(m6dev.device, &psli, nullptr,
                                                 &push_layout));
            VkPipelineLayoutCreateInfo ppli{};
            ppli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            ppli.setLayoutCount = 1;
            ppli.pSetLayouts = &push_layout;
            ppli.pushConstantRangeCount = 1;
            ppli.pPushConstantRanges = &pcr;
            VkPipelineLayout push_pl = VK_NULL_HANDLE;
            VK_CHECK(vkCreatePipelineLayout(m6dev.device, &ppli, nullptr,
                                            &push_pl));
            cpi.layout = push_pl;
            VkPipeline push_pipe = VK_NULL_HANDLE;
            VK_CHECK(vkCreateComputePipelines(m6dev.device, VK_NULL_HANDLE, 1,
                                              &cpi, nullptr, &push_pipe));
            VkWriteDescriptorSet pws[3]{};
            for (int i = 0; i < 3; ++i) {
                pws[i] = writes[i];
                pws[i].dstSet = VK_NULL_HANDLE;
            }
            reset_and_begin();
            vkCmdBindPipeline(m6dev.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                              push_pipe);
            VkPushDescriptorSetInfoKHR pds{};
            pds.sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR;
            pds.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pds.layout = push_pl;
            pds.set = 0;
            pds.descriptorWriteCount = 3;
            pds.pDescriptorWrites = pws;
            vkCmdPushDescriptorSet2KHR(m6dev.cb, &pds);
            // Negative forms are no-ops; the valid push above remains.
            VkPushDescriptorSetInfoKHR bad_pds = pds;
            bad_pds.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            vkCmdPushDescriptorSet2KHR(m6dev.cb, &bad_pds);
            VkBaseInStructure unknown{};
            unknown.sType = static_cast<VkStructureType>(0x7fff9999);
            bad_pds = pds;
            bad_pds.pNext = &unknown;
            vkCmdPushDescriptorSet2KHR(m6dev.cb, &bad_pds);
            bad_pds = pds;
            bad_pds.stageFlags = 0;
            vkCmdPushDescriptorSet2KHR(m6dev.cb, &bad_pds);
            bad_pds = pds;
            bad_pds.stageFlags = VK_SHADER_STAGE_GEOMETRY_BIT;
            vkCmdPushDescriptorSet2KHR(m6dev.cb, &bad_pds);
            bad_pds = pds;
            bad_pds.layout = VK_NULL_HANDLE;
            vkCmdPushDescriptorSet2KHR(m6dev.cb, &bad_pds);
            bad_pds = pds;
            bad_pds.set = 9;
            vkCmdPushDescriptorSet2KHR(m6dev.cb, &bad_pds);
            bad_pds = pds;
            bad_pds.descriptorWriteCount = 0;
            vkCmdPushDescriptorSet2KHR(m6dev.cb, &bad_pds);
            bad_pds = pds;
            bad_pds.pDescriptorWrites = nullptr;
            vkCmdPushDescriptorSet2KHR(m6dev.cb, &bad_pds);
            VkPushConstantsInfoKHR pcinfo{};
            pcinfo.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR;
            pcinfo.layout = push_pl;
            pcinfo.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pcinfo.offset = 0;
            pcinfo.size = 8;
            PushData pcv{1u, 5.0f};
            a_ptr[0] = 2.0f;
            b_ptr[0] = 3.0f;
            c_ptr[0] = 0.0f;
            pcinfo.pValues = &pcv;
            vkCmdPushConstants2KHR(m6dev.cb, &pcinfo);
            vkCmdDispatch(m6dev.cb, 1, 1, 1);
            VK_CHECK(submit());
            EXPECT(c_ptr[0] == 13.0f,
                   "vkCmdPushDescriptorSet2KHR positive execution");

            // Descriptor update template push path.
            VkDescriptorUpdateTemplateEntry entries[3]{};
            for (int i = 0; i < 3; ++i) {
                entries[i].dstBinding = static_cast<uint32_t>(i);
                entries[i].dstArrayElement = 0;
                entries[i].descriptorCount = 1;
                entries[i].descriptorType =
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                entries[i].offset = static_cast<size_t>(i) *
                                    sizeof(VkDescriptorBufferInfo);
                entries[i].stride = sizeof(VkDescriptorBufferInfo);
            }
            VkDescriptorUpdateTemplateCreateInfo dtci{};
            dtci.sType =
                VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
            dtci.descriptorUpdateEntryCount = 3;
            dtci.pDescriptorUpdateEntries = entries;
            dtci.templateType =
                VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR;
            dtci.pipelineBindPoint = VK_PIPELINE_BIND_POINT_COMPUTE;
            dtci.pipelineLayout = push_pl;
            dtci.set = 0;
            VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDescriptorUpdateTemplate(
                m6dev.device, &dtci, nullptr, &tmpl));
            VkDescriptorBufferInfo payload[3] = {
                {A.buffer, 0, VK_WHOLE_SIZE},
                {B.buffer, 0, VK_WHOLE_SIZE},
                {C.buffer, 0, VK_WHOLE_SIZE}};
            reset_and_begin();
            vkCmdBindPipeline(m6dev.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                              push_pipe);
            VkPushDescriptorSetWithTemplateInfoKHR tinfo{};
            tinfo.sType =
                VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE_INFO_KHR;
            tinfo.descriptorUpdateTemplate = tmpl;
            tinfo.layout = push_pl;
            tinfo.set = 0;
            tinfo.pData = payload;
            vkCmdPushDescriptorSetWithTemplate2KHR(m6dev.cb, &tinfo);
            VkPushDescriptorSetWithTemplateInfoKHR btin = tinfo;
            btin.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            vkCmdPushDescriptorSetWithTemplate2KHR(m6dev.cb, &btin);
            btin = tinfo;
            btin.layout = VK_NULL_HANDLE;
            vkCmdPushDescriptorSetWithTemplate2KHR(m6dev.cb, &btin);
            btin = tinfo;
            btin.set = 9;
            vkCmdPushDescriptorSetWithTemplate2KHR(m6dev.cb, &btin);
            btin = tinfo;
            btin.pData = nullptr;
            vkCmdPushDescriptorSetWithTemplate2KHR(m6dev.cb, &btin);
            pcinfo.layout = push_pl;
            pcinfo.pValues = &pcv;
            vkCmdPushConstants2KHR(m6dev.cb, &pcinfo);
            vkCmdDispatch(m6dev.cb, 1, 1, 1);
            a_ptr[0] = 2.0f;
            b_ptr[0] = 3.0f;
            c_ptr[0] = 0.0f;
            VK_CHECK(submit());
            EXPECT(c_ptr[0] == 13.0f,
                   "vkCmdPushDescriptorSetWithTemplate2KHR positive execution");
            vkDestroyDescriptorUpdateTemplate(m6dev.device, tmpl, nullptr);
            vkDestroyPipeline(m6dev.device, push_pipe, nullptr);
            vkDestroyPipelineLayout(m6dev.device, push_pl, nullptr);
            vkDestroyDescriptorSetLayout(m6dev.device, push_layout, nullptr);
        }

        // Optional commands reject loudly on devices missing maintenance6 or
        // push_descriptor (and never resolve through device proc addr).
        EXPECT(vkGetDeviceProcAddr(ext_only.device,
                                   "vkCmdPushDescriptorSet2KHR") == nullptr &&
                   vkGetDeviceProcAddr(ext_only.device,
                                       "vkCmdPushDescriptorSetWithTemplate2KHR") ==
                       nullptr &&
                   vkGetDeviceProcAddr(push_only.device,
                                       "vkCmdPushDescriptorSet2KHR") ==
                       nullptr &&
                   vkGetDeviceProcAddr(push_only.device,
                                       "vkCmdBindDescriptorSets2KHR") ==
                       nullptr,
               "optional/core maintenance6 commands do not resolve without "
               "their required extensions");
        {
            VkPushDescriptorSetInfoKHR pds{};
            pds.sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR;
            pds.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pds.layout = layout;
            pds.set = 0;
            pds.descriptorWriteCount = 1;
            VkWriteDescriptorSet dummy{};
            dummy.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            dummy.dstBinding = 0;
            dummy.descriptorCount = 1;
            dummy.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            pds.pDescriptorWrites = &dummy;
            vkResetCommandBuffer(ext_only.cb, 0);
            VkCommandBufferBeginInfo ebi{};
            ebi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(ext_only.cb, &ebi));
            vkCmdPushDescriptorSet2KHR(ext_only.cb, &pds);
            VK_CHECK(vkEndCommandBuffer(ext_only.cb));
            vkResetCommandBuffer(ext_only.cb, 0);
        }
        vkDestroyPipeline(m6dev.device, pipeline, nullptr);
        vkDestroyShaderModule(m6dev.device, cs, nullptr);
        vkDestroyDescriptorPool(m6dev.device, pool, nullptr);
        vkDestroyPipelineLayout(m6dev.device, layout, nullptr);
        vkDestroyDescriptorSetLayout(m6dev.device, dsl, nullptr);
        destroy_buf(m6dev.device, &A);
        destroy_buf(m6dev.device, &B);
        destroy_buf(m6dev.device, &C);
    } else {
        if (cs) vkDestroyShaderModule(m6dev.device, cs, nullptr);
        destroy_buf(m6dev.device, &A);
        destroy_buf(m6dev.device, &B);
        destroy_buf(m6dev.device, &C);
        if (pipeline) vkDestroyPipeline(m6dev.device, pipeline, nullptr);
        if (pool) vkDestroyDescriptorPool(m6dev.device, pool, nullptr);
        if (layout)
            vkDestroyPipelineLayout(m6dev.device, layout, nullptr);
        if (dsl)
            vkDestroyDescriptorSetLayout(m6dev.device, dsl, nullptr);
    }

    // Command gating on a device without the maintenance6 extension.
    {
        VkBindDescriptorSetsInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR;
        info.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        info.layout = VK_NULL_HANDLE;
        info.descriptorSetCount = 1;
        vkResetCommandBuffer(push_only.cb, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(push_only.cb, &bi));
        vkCmdBindDescriptorSets2KHR(push_only.cb, &info);
        VkPushConstantsInfoKHR pinfo{};
        pinfo.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR;
        pinfo.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pinfo.size = 4;
        const uint32_t v = 0;
        pinfo.pValues = &v;
        vkCmdPushConstants2KHR(push_only.cb, &pinfo);
        VK_CHECK(vkEndCommandBuffer(push_only.cb));
        vkResetCommandBuffer(push_only.cb, 0);
    }

    destroy_dev(&m6dev);
    destroy_dev(&ext_only);
    destroy_dev(&push_only);
    return g_failures == failures_before;
}

bool test_maintenance7(Ctx& ctx) {
    const int failures_before = g_failures;
    // Metadata, feature query, maintenance7 properties and layered API list
    // semantics for this non-layered implementation.
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        uint32_t count = 0;
        bool spec1 = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName, "VK_KHR_maintenance7") == 0) {
                ++count;
                spec1 = e.specVersion == 1;
            }
        EXPECT(count == 1 && spec1 &&
                   VK_KHR_MAINTENANCE_7_SPEC_VERSION == 1,
               "VK_KHR_maintenance7 advertised once at spec version 1");
        VkPhysicalDeviceMaintenance7FeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(f.maintenance7 == VK_TRUE,
               "maintenance7 feature queried true on 1.3");
        VkPhysicalDeviceMaintenance7PropertiesKHR p{};
        p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR;
        VkPhysicalDeviceLayeredApiPropertiesListKHR ll{};
        ll.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR;
        ll.layeredApiCount = 9;
        ll.pLayeredApis = nullptr;
        p.pNext = &ll;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &p;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        EXPECT(p.robustFragmentShadingRateAttachmentAccess == VK_FALSE &&
                   p.separateDepthStencilAttachmentAccess == VK_FALSE &&
                   p.maxDescriptorSetTotalUniformBuffersDynamic == 16 &&
                   p.maxDescriptorSetTotalStorageBuffersDynamic == 64 &&
                   p.maxDescriptorSetTotalBuffersDynamic == 80 &&
                   p.maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic ==
                       16 &&
                   p.maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic ==
                       64 &&
                   p.maxDescriptorSetUpdateAfterBindTotalBuffersDynamic == 80,
               "maintenance7 properties truthful");
        EXPECT(ll.layeredApiCount == 0 && ll.pLayeredApis == nullptr &&
                   p2.pNext == &p && p.pNext == &ll,
               "non-layered implementation returns zero layered APIs with "
               "null pLayeredApis and preserves the pNext chain");
        VkPhysicalDeviceLayeredApiPropertiesKHR entry{};
        entry.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_KHR;
        entry.vendorID = 0x11112222u;
        entry.deviceID = 0x33334444u;
        entry.layeredAPI = VK_PHYSICAL_DEVICE_LAYERED_API_VULKAN_KHR;
        std::snprintf(entry.deviceName, sizeof entry.deviceName, "sentinel");
        VkPhysicalDeviceLayeredApiVulkanPropertiesKHR vkprops{};
        vkprops.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_VULKAN_PROPERTIES_KHR;
        vkprops.properties.properties.driverVersion = 0xA5A5A5A5u;
        entry.pNext = &vkprops;
        const auto entry_before = entry;
        const auto vkprops_before = vkprops;
        ll.layeredApiCount = 1;
        ll.pLayeredApis = &entry;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        EXPECT(ll.layeredApiCount == 0 &&
                   std::memcmp(&entry, &entry_before, sizeof entry) == 0 &&
                   std::memcmp(&vkprops, &vkprops_before, sizeof vkprops) ==
                       0,
               "non-layered implementation overwrites layeredApiCount to 0 "
               "and leaves pLayeredApis/Vulkan-prop forward untouched");
        ll.layeredApiCount = 0;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        EXPECT(ll.layeredApiCount == 0 &&
                   std::memcmp(&entry, &entry_before, sizeof entry) == 0,
               "zero-count layered query leaves entry array untouched");
    }

    struct TempDev {
        VkDevice device = VK_NULL_HANDLE;
        VkQueue queue = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cb = VK_NULL_HANDLE;
    };
    auto make_dev = [&](const std::vector<const char*>& exts,
                        int m7_feature, bool nested,
                        TempDev* out) -> VkResult {
        *out = TempDev{};
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceMaintenance7FeaturesKHR m7{};
        m7.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
        if (m7_feature >= 0)
            m7.maintenance7 = static_cast<VkBool32>(m7_feature);
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = m7_feature >= 0 ? &m7 : nullptr;
        const void* pnext = nullptr;
        if (m7_feature >= 0)
            pnext = nested ? static_cast<const void*>(&f2)
                           : static_cast<const void*>(&m7);
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pNext = const_cast<void*>(pnext);
        dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
        VkResult r = vkCreateDevice(ctx.phys, &dci, nullptr, &out->device);
        if (r != VK_SUCCESS) return r;
        vkGetDeviceQueue(out->device, 0, 0, &out->queue);
        VkCommandPoolCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpi.queueFamilyIndex = 0;
        if (vkCreateCommandPool(out->device, &cpi, nullptr, &out->pool) !=
            VK_SUCCESS)
            return VK_ERROR_INITIALIZATION_FAILED;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = out->pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(out->device, &ai, &out->cb) !=
            VK_SUCCESS)
            return VK_ERROR_INITIALIZATION_FAILED;
        return VK_SUCCESS;
    };
    auto destroy_dev = [&](TempDev* d) {
        if (!d) return;
        if (d->device) {
            if (d->pool) vkDestroyCommandPool(d->device, d->pool, nullptr);
            vkDestroyDevice(d->device, nullptr);
        }
        *d = TempDev{};
    };

    // Direct/nested feature gating, boolean validation and extension-only
    // device support.
    {
        for (bool nested : {false, true}) {
            TempDev bad{};
            EXPECT_RESULT(make_dev({}, 1, nested, &bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "nested maintenance7 feature requires the "
                                   "extension"
                                 : "direct maintenance7 feature requires the "
                                   "extension");
            destroy_dev(&bad);
            TempDev ok{};
            EXPECT_RESULT(make_dev({"VK_KHR_maintenance7"}, 1, nested, &ok),
                          VK_SUCCESS,
                          nested ? "nested maintenance7 extension+feature "
                                   "device created"
                                 : "direct maintenance7 extension+feature "
                                   "device created");
            destroy_dev(&ok);
        }
        for (bool nested : {false, true}) {
            TempDev bad{};
            EXPECT_RESULT(make_dev({"VK_KHR_maintenance7"}, 2, nested, &bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "nested non-boolean maintenance7 rejected"
                                 : "direct non-boolean maintenance7 rejected");
            destroy_dev(&bad);
        }
        TempDev ext_only{};
        EXPECT_RESULT(make_dev({"VK_KHR_maintenance7"}, -1, false, &ext_only),
                      VK_SUCCESS,
                      "maintenance7 extension-only device created");
        destroy_dev(&ext_only);
    }

    TempDev plain{}, on{}, off{};
    VK_CHECK(make_dev({}, -1, false, &plain));
    VK_CHECK(make_dev({"VK_KHR_maintenance7"}, 1, false, &on));
    VK_CHECK(make_dev({"VK_KHR_maintenance7"}, 0, false, &off));

    // Dynamic descriptor total limits (maintenance7 enabled and feature-off).
    {
        auto make_dsl = [&](VkDevice dev, VkDescriptorSetLayoutCreateFlags flags,
                            const std::vector<std::pair<VkDescriptorType,
                                                        uint32_t>>& specs,
                            VkDescriptorSetLayout* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            std::vector<VkDescriptorSetLayoutBinding> bs;
            uint32_t binding = 0;
            for (const auto& sp : specs) {
                VkDescriptorSetLayoutBinding b{};
                b.binding = binding++;
                b.descriptorType = sp.first;
                b.descriptorCount = sp.second;
                b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                bs.push_back(b);
            }
            VkDescriptorSetLayoutCreateInfo ci{};
            ci.sType =
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            ci.flags = flags;
            ci.bindingCount = static_cast<uint32_t>(bs.size());
            ci.pBindings = bs.empty() ? nullptr : bs.data();
            return vkCreateDescriptorSetLayout(dev, &ci, nullptr, out);
        };
        auto make_pl = [&](VkDevice dev,
                           const std::vector<VkDescriptorSetLayout>& sls)
            -> VkResult {
            VkPipelineLayoutCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            ci.setLayoutCount = static_cast<uint32_t>(sls.size());
            ci.pSetLayouts = sls.empty() ? nullptr : sls.data();
            VkPipelineLayout pl = VK_NULL_HANDLE;
            VkResult r = vkCreatePipelineLayout(dev, &ci, nullptr, &pl);
            if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
            return r;
        };
        const VkDescriptorType u =
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        const VkDescriptorType s =
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        for (TempDev* d : {&on, &off}) {
            const bool m7 = d == &on;
            VkDescriptorSetLayout ok_u = VK_NULL_HANDLE;
            EXPECT_RESULT(make_dsl(d->device, 0, {{u, 16}}, &ok_u),
                          VK_SUCCESS,
                          "16 dynamic uniform descriptor set layout created");
            EXPECT_RESULT(make_pl(d->device, {ok_u}), VK_SUCCESS,
                          m7 ? "maintenance7 16 dynamic uniform layout "
                               "accepted"
                             : "feature-off 16 dynamic uniform layout "
                               "accepted");
            if (ok_u)
                vkDestroyDescriptorSetLayout(d->device, ok_u, nullptr);
            VkDescriptorSetLayout bad_u = VK_NULL_HANDLE;
            EXPECT_RESULT(make_dsl(d->device, 0, {{u, 17}}, &bad_u),
                          VK_SUCCESS,
                          "17 dynamic uniform descriptor set layout created");
            EXPECT_RESULT(make_pl(d->device, {bad_u}),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          m7 ? "maintenance7 17 dynamic uniform rejected "
                               "(10003/10007)"
                             : "feature-off 17 dynamic uniform rejected "
                               "(03030/03038)");
            if (bad_u)
                vkDestroyDescriptorSetLayout(d->device, bad_u, nullptr);
            VkDescriptorSetLayout ok_s = VK_NULL_HANDLE;
            EXPECT_RESULT(make_dsl(d->device, 0, {{s, 32}, {s, 32}}, &ok_s),
                          VK_SUCCESS,
                          "64 dynamic storage descriptor set layout created");
            EXPECT_RESULT(make_pl(d->device, {ok_s}), VK_SUCCESS,
                          m7 ? "maintenance7 64 dynamic storage layout "
                               "accepted"
                             : "feature-off 64 dynamic storage layout "
                               "accepted");
            if (ok_s)
                vkDestroyDescriptorSetLayout(d->device, ok_s, nullptr);
            VkDescriptorSetLayout bad_s = VK_NULL_HANDLE;
            EXPECT_RESULT(
                make_dsl(d->device, 0, {{s, 32}, {s, 32}, {s, 1}}, &bad_s),
                VK_SUCCESS,
                "65 dynamic storage descriptor set layout created");
            EXPECT_RESULT(make_pl(d->device, {bad_s}),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          m7 ? "maintenance7 65 dynamic storage rejected "
                               "(10004/10008)"
                             : "feature-off 65 dynamic storage rejected "
                               "(03032/03040)");
            if (bad_s)
                vkDestroyDescriptorSetLayout(d->device, bad_s, nullptr);
            VkDescriptorSetLayout combo = VK_NULL_HANDLE;
            EXPECT_RESULT(
                make_dsl(d->device, 0, {{u, 16}, {s, 32}, {s, 32}}, &combo),
                VK_SUCCESS,
                "80 combined dynamic descriptor set layout created");
            EXPECT_RESULT(make_pl(d->device, {combo}), VK_SUCCESS,
                          "80 combined dynamic buffers layout accepted");
            if (combo)
                vkDestroyDescriptorSetLayout(d->device, combo, nullptr);
        }
        // UPDATE_AFTER_BIND_POOL layouts are excluded from the non-UAB total
        // limits but still count toward the all-layout limits (10006-10008).
        VkDescriptorSetLayout uab = VK_NULL_HANDLE;
        EXPECT_RESULT(
            make_dsl(on.device,
                     VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
                     {{u, 16}}, &uab),
            VK_SUCCESS,
            "UAB-pool 16 dynamic uniform layout created");
        VkDescriptorSetLayout normal_u = VK_NULL_HANDLE;
        EXPECT_RESULT(make_dsl(on.device, 0, {{u, 1}}, &normal_u),
                      VK_SUCCESS,
                      "non-UAB 1 dynamic uniform layout created");
        EXPECT_RESULT(make_pl(on.device, {uab}), VK_SUCCESS,
                      "UAB-pool 16 dynamic uniform layout accepted");
        EXPECT_RESULT(make_pl(on.device, {uab, normal_u}),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "UAB-pool + non-UAB 17 dynamic uniform total rejected");
        if (uab) vkDestroyDescriptorSetLayout(on.device, uab, nullptr);
        if (normal_u)
            vkDestroyDescriptorSetLayout(on.device, normal_u, nullptr);
    }

    struct TestImg {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
    };
    auto make_img = [&](VkDevice dev, TestImg* out) -> bool {
        *out = TestImg{};
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(dev, &ii, nullptr, &out->image) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(dev, &mai, nullptr, &out->memory) !=
                VK_SUCCESS ||
            vkBindImageMemory(dev, out->image, out->memory, 0) != VK_SUCCESS)
            return false;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = out->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(dev, &vi, nullptr, &out->view) != VK_SUCCESS)
            return false;
        out->size = req.size;
        return true;
    };
    auto destroy_img = [&](VkDevice dev, TestImg* img) {
        if (img->view) vkDestroyImageView(dev, img->view, nullptr);
        if (img->image) vkDestroyImage(dev, img->image, nullptr);
        if (img->memory) vkFreeMemory(dev, img->memory, nullptr);
        *img = TestImg{};
    };
    auto seed_img = [&](VkDevice dev, TestImg& img, uint8_t v) {
        void* p = nullptr;
        if (vkMapMemory(dev, img.memory, 0, VK_WHOLE_SIZE, 0, &p) ==
            VK_SUCCESS) {
            std::memset(p, v, 8 * 8 * 4);
            vkUnmapMemory(dev, img.memory);
        }
    };
    auto read_rgb = [&](VkDevice dev, TestImg& img, uint8_t* rgb) {
        void* p = nullptr;
        if (vkMapMemory(dev, img.memory, 0, VK_WHOLE_SIZE, 0, &p) ==
            VK_SUCCESS) {
            std::memcpy(rgb, p, 3);
            vkUnmapMemory(dev, img.memory);
        }
    };
    auto submit_cb = [&](TempDev& d) -> bool {
        if (vkEndCommandBuffer(d.cb) != VK_SUCCESS) return false;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &d.cb;
        if (vkQueueSubmit(d.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
            return false;
        return vkQueueWaitIdle(d.queue) == VK_SUCCESS;
    };
    auto begin_cb = [&](TempDev& d) -> bool {
        vkResetCommandBuffer(d.cb, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        return vkBeginCommandBuffer(d.cb, &bi) == VK_SUCCESS;
    };
    auto make_fb = [&](VkDevice dev, VkRenderPass rp, VkImageView view,
                       VkFramebuffer* out) -> bool {
        VkFramebufferCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fi.renderPass = rp;
        fi.attachmentCount = 1;
        fi.pAttachments = &view;
        fi.width = 8;
        fi.height = 8;
        fi.layers = 1;
        return vkCreateFramebuffer(dev, &fi, nullptr, out) == VK_SUCCESS;
    };
    auto make_rp = [&](VkDevice dev, uint32_t subpasses,
                       VkRenderPass* out) -> bool {
        VkAttachmentDescription att{};
        att.format = VK_FORMAT_R8G8B8A8_UNORM;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        VkAttachmentReference ref{
            0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;
        std::vector<VkSubpassDescription> subs(subpasses, sub);
        VkRenderPassCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        ci.attachmentCount = 1;
        ci.pAttachments = &att;
        ci.subpassCount = subpasses;
        ci.pSubpasses = subs.data();
        return vkCreateRenderPass(dev, &ci, nullptr, out) == VK_SUCCESS;
    };
    auto clear_rbi = [&](VkRenderPass rp, VkFramebuffer fb, float r, float g,
                         float b, VkClearValue* cv) {
        cv->color.float32[0] = r;
        cv->color.float32[1] = g;
        cv->color.float32[2] = b;
        cv->color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {8, 8}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = cv;
        return rbi;
    };

    // Legacy render-pass mixed contents gating and vkCmdNextSubpass
    // INLINE_AND_SECONDARY acceptance, plus dynamic-rendering INLINE flag
    // gating, observed through clear colours written by accepted commands.
    {
        // Feature-off device: INLINE_AND_SECONDARY begin rejected; valid
        // subsequent INLINE render pass clears green (not the rejected red).
        TestImg oi{};
        if (!make_img(off.device, &oi)) return false;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        if (!make_rp(off.device, 1, &rp) ||
            !make_fb(off.device, rp, oi.view, &fb))
            return false;
        seed_img(off.device, oi, 0x5A);
        if (!begin_cb(off)) return false;
        VkClearValue red{}, green{};
        VkRenderPassBeginInfo rbi_red = clear_rbi(rp, fb, 1, 0, 0, &red);
        VkRenderPassBeginInfo rbi_green = clear_rbi(rp, fb, 0, 1, 0, &green);
        vkCmdBeginRenderPass(
            off.cb, &rbi_red,
            VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR);
        vkCmdBeginRenderPass(off.cb, &rbi_green, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(off.cb);
        if (!submit_cb(off)) return false;
        uint8_t rgb[3] = {0, 0, 0};
        read_rgb(off.device, oi, rgb);
        EXPECT(rgb[0] == 0 && rgb[1] == 255 && rgb[2] == 0,
               "feature-off maintenance7 mixed render-pass contents rejected "
               "without corrupting following valid pass");

        // Feature-off dynamic-rendering INLINE flag rejected; valid flags=0
        // clear green rather than the rejected red.
        seed_img(off.device, oi, 0x5A);
        if (!begin_cb(off)) return false;
        auto make_ri = [&](VkRenderingFlags flags, float r, float g,
                           VkClearValue* cv) {
            cv->color.float32[0] = r;
            cv->color.float32[1] = g;
            cv->color.float32[2] = 0.0f;
            cv->color.float32[3] = 1.0f;
            VkRenderingAttachmentInfo att{};
            att.sType =
                VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            att.imageView = oi.view;
            att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            att.clearValue = *cv;
            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.flags = flags;
            ri.renderArea = {{0, 0}, {8, 8}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &att;
            return std::pair<VkRenderingInfo, VkRenderingAttachmentInfo>{
                ri, att};
        };
        VkClearValue crev{};
        auto [ri_red, att_red] = make_ri(
            VK_RENDERING_CONTENTS_INLINE_BIT_KHR, 1.0f, 0.0f, &crev);
        ri_red.pColorAttachments = &att_red;
        vkCmdBeginRendering(off.cb, &ri_red);
        VkClearValue cgreen{};
        auto [ri_green, att_green] = make_ri(0, 0.0f, 1.0f, &cgreen);
        ri_green.pColorAttachments = &att_green;
        vkCmdBeginRendering(off.cb, &ri_green);
        vkCmdEndRendering(off.cb);
        if (!submit_cb(off)) return false;
        read_rgb(off.device, oi, rgb);
        EXPECT(rgb[0] == 0 && rgb[1] == 255 && rgb[2] == 0,
               "feature-off VK_RENDERING_CONTENTS_INLINE_BIT_KHR rejected "
               "without corrupting following valid dynamic rendering");

        // Secondary inheritance INLINE flag rejected on feature-off device
        // and accepted on feature-on device.
        auto inheritance_result = [&](TempDev& d) -> VkResult {
            VkCommandBuffer sec = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.commandPool = d.pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
            ai.commandBufferCount = 1;
            if (vkAllocateCommandBuffers(d.device, &ai, &sec) != VK_SUCCESS)
                return VK_ERROR_INITIALIZATION_FAILED;
            VkCommandBufferInheritanceRenderingInfo iri{};
            iri.sType =
                VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
            iri.flags = VK_RENDERING_CONTENTS_INLINE_BIT_KHR;
            iri.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
            VkCommandBufferInheritanceInfo ih{};
            ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
            ih.pNext = &iri;
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
            bi.pInheritanceInfo = &ih;
            VkResult r = vkBeginCommandBuffer(sec, &bi);
            if (r == VK_SUCCESS) vkEndCommandBuffer(sec);
            vkFreeCommandBuffers(d.device, d.pool, 1, &sec);
            return r;
        };
        EXPECT(inheritance_result(off) != VK_SUCCESS,
               "feature-off secondary inheritance INLINE flag rejected");
        EXPECT(inheritance_result(on) == VK_SUCCESS,
               "maintenance7 secondary inheritance INLINE flag accepted");

        vkDestroyFramebuffer(off.device, fb, nullptr);
        vkDestroyRenderPass(off.device, rp, nullptr);
        destroy_img(off.device, &oi);
        (void)plain;

        // Feature-on legacy INLINE_AND_SECONDARY begin + next subpass accepted
        // (second render pass clear green proves end/next were accepted).
        TestImg oi2{};
        if (!make_img(on.device, &oi2)) return false;
        VkRenderPass rp2 = VK_NULL_HANDLE, rp2sub = VK_NULL_HANDLE;
        VkFramebuffer fb2 = VK_NULL_HANDLE, fb2sub = VK_NULL_HANDLE;
        if (!make_rp(on.device, 1, &rp2) ||
            !make_rp(on.device, 2, &rp2sub) ||
            !make_fb(on.device, rp2, oi2.view, &fb2) ||
            !make_fb(on.device, rp2sub, oi2.view, &fb2sub))
            return false;
        seed_img(on.device, oi2, 0x5A);
        if (!begin_cb(on)) return false;
        VkClearValue red2{}, green2{};
        VkRenderPassBeginInfo rbi_red2 = clear_rbi(rp2sub, fb2sub, 1, 0, 0,
                                                   &red2);
        VkRenderPassBeginInfo rbi_green2 = clear_rbi(rp2, fb2, 0, 1, 0,
                                                     &green2);
        vkCmdBeginRenderPass(
            on.cb, &rbi_red2,
            VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR);
        vkCmdNextSubpass(
            on.cb,
            VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR);
        vkCmdEndRenderPass(on.cb);
        vkCmdBeginRenderPass(on.cb, &rbi_green2, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(on.cb);
        if (!submit_cb(on)) return false;
        read_rgb(on.device, oi2, rgb);
        EXPECT(rgb[0] == 0 && rgb[1] == 255 && rgb[2] == 0,
               "maintenance7 INLINE_AND_SECONDARY begin and next-subpass "
               "accepted");
        // Feature-on dynamic rendering INLINE and SECONDARY|INLINE flags
        // accepted (clears red).
        seed_img(on.device, oi2, 0x5A);
        if (!begin_cb(on)) return false;
        VkClearValue rv{};
        VkRenderingAttachmentInfo att{};
        att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView = oi2.view;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        rv.color.float32[0] = 1.0f;
        rv.color.float32[1] = 0.0f;
        rv.color.float32[2] = 0.0f;
        rv.color.float32[3] = 1.0f;
        att.clearValue = rv;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
                   VK_RENDERING_CONTENTS_INLINE_BIT_KHR;
        ri.renderArea = {{0, 0}, {8, 8}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;
        vkCmdBeginRendering(on.cb, &ri);
        vkCmdEndRendering(on.cb);
        if (!submit_cb(on)) return false;
        read_rgb(on.device, oi2, rgb);
        EXPECT(rgb[0] == 255 && rgb[1] == 0 && rgb[2] == 0,
               "maintenance7 dynamic SECONDARY|INLINE flags accepted");
        vkDestroyFramebuffer(on.device, fb2sub, nullptr);
        vkDestroyRenderPass(on.device, rp2sub, nullptr);
        vkDestroyFramebuffer(on.device, fb2, nullptr);
        vkDestroyRenderPass(on.device, rp2, nullptr);
        destroy_img(on.device, &oi2);
    }
    destroy_dev(&off);
    destroy_dev(&on);
    destroy_dev(&plain);
    std::printf("maintenance7 contract PASS\n");
    return g_failures == failures_before;
}

bool test_image_compression_control(Ctx& ctx) {
    const int failures_before = g_failures;

    // Feature query and extension metadata.
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        uint32_t matches = 0;
        bool spec1 = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_image_compression_control") == 0) {
                ++matches;
                spec1 = e.specVersion == 1;
            }
        }
        EXPECT(matches == 1 && spec1,
               "image compression control advertised once at spec version 1");
        VkPhysicalDeviceImageCompressionControlFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
        f.imageCompressionControl = VK_FALSE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(f.imageCompressionControl == VK_TRUE,
               "imageCompressionControl feature queried true");
    }

    auto make_dev = [&](bool use_ext, bool use_feature,
                        VkDevice* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceImageCompressionControlFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
        feat.imageCompressionControl = VK_TRUE;
        const char* exts[] = {"VK_EXT_image_compression_control"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (use_ext) {
            dci.enabledExtensionCount = 1;
            dci.ppEnabledExtensionNames = exts;
        }
        if (use_feature) dci.pNext = &feat;
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };

    auto base_create_info = [&](VkFormat fmt, uint32_t mips,
                                uint32_t layers, const void* pnext) {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.pNext = pnext;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {4, 4, 1};
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        return ii;
    };
    auto destroy_img = [](VkDevice dev, VkImage* img) {
        if (*img) vkDestroyImage(dev, *img, nullptr);
        *img = VK_NULL_HANDLE;
    };

    // ---- VkImageCompressionControlEXT image-create validation -----------
    {
        VkImageCompressionControlEXT ctl{};
        ctl.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT;
        VkImageCompressionFixedRateFlagsEXT none =
            VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
        VkImageCompressionFixedRateFlagsEXT rate =
            VK_IMAGE_COMPRESSION_FIXED_RATE_4BPC_BIT_EXT;
        const VkImageCreateInfo base =
            base_create_info(VK_FORMAT_R8G8B8A8_UNORM, 1, 1, &ctl);

        // DEFAULT / DISABLED / explicit NONE accepted.
        ctl.flags = VK_IMAGE_COMPRESSION_DEFAULT_EXT;
        ctl.compressionControlPlaneCount = 0;
        ctl.pFixedRateFlags = nullptr;
        VkImageCreateInfo ii = base;
        VkImage img = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                      VK_SUCCESS,
                      "compression DEFAULT image accepted");
        destroy_img(ctx.device, &img);
        ctl.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
        ctl.compressionControlPlaneCount = 99;  // ignored when not explicit
        ctl.pFixedRateFlags = nullptr;
        EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                      VK_SUCCESS,
                      "compression DISABLED image accepted");
        destroy_img(ctx.device, &img);
        ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
        ctl.compressionControlPlaneCount = 1;
        ctl.pFixedRateFlags = &none;
        EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                      VK_SUCCESS,
                      "explicit NONE fixed-rate request accepted");
        destroy_img(ctx.device, &img);

        // Sibling pNext structures continue the inner create chain normally.
        {
            VkImageFormatListCreateInfo fl{};
            fl.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
            VkFormat views[2] = {VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_FORMAT_R8G8B8A8_SRGB};
            fl.viewFormatCount = 2;
            fl.pViewFormats = views;
            ctl.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
            ctl.compressionControlPlaneCount = 0;
            ctl.pFixedRateFlags = nullptr;
            ctl.pNext = &fl;
            VkImageCreateInfo chained = base;
            chained.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            EXPECT_RESULT(vkCreateImage(ctx.device, &chained, nullptr, &img),
                          VK_SUCCESS,
                          "compression control chained with format list "
                          "accepted");
            destroy_img(ctx.device, &img);
            ctl.pNext = nullptr;
        }

        // Multi-planar plane counts: valid explicit plane counts succeed and
        // wrong counts fail VUID 06743/06744.
        {
            VkImageCompressionFixedRateFlagsEXT planes2[2] = {none, none};
            ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
            ctl.compressionControlPlaneCount = 2;
            ctl.pFixedRateFlags = planes2;
            VkImageCreateInfo ycbcr = base_create_info(
                VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, 1, 1, &ctl);
            ycbcr.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            EXPECT_RESULT(vkCreateImage(ctx.device, &ycbcr, nullptr, &img),
                          VK_SUCCESS,
                          "2-plane explicit compression plane count accepted");
            destroy_img(ctx.device, &img);
            ctl.compressionControlPlaneCount = 1;
            EXPECT_RESULT(vkCreateImage(ctx.device, &ycbcr, nullptr, &img),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "2-plane format rejects plane count 1");
            EXPECT(img == VK_NULL_HANDLE, "failed image create leaves null "
                   "handle");
            ctl.compressionControlPlaneCount = 3;
            EXPECT_RESULT(vkCreateImage(ctx.device, &ycbcr, nullptr, &img),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "2-plane format rejects plane count 3");
            VkImageCompressionFixedRateFlagsEXT planes3[3] = {none, none,
                                                              none};
            ctl.compressionControlPlaneCount = 3;
            ctl.pFixedRateFlags = planes3;
            VkImageCreateInfo ycbcr3 = base_create_info(
                VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM, 1, 1, &ctl);
            ycbcr3.usage = ycbcr.usage;
            EXPECT_RESULT(vkCreateImage(ctx.device, &ycbcr3, nullptr, &img),
                          VK_SUCCESS,
                          "3-plane explicit compression plane count accepted");
            destroy_img(ctx.device, &img);
            ctl.compressionControlPlaneCount = 2;
            ctl.pFixedRateFlags = planes2;
            EXPECT_RESULT(vkCreateImage(ctx.device, &ycbcr3, nullptr, &img),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "3-plane format rejects plane count 2");
            ctl.pFixedRateFlags = &none;
        }

        // Explicit fixed-rate rates cannot be honored -> exhausted; default
        // fixed-rate also fails loudly.
        ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
        ctl.compressionControlPlaneCount = 1;
        ctl.pFixedRateFlags = &rate;
        EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                      VK_ERROR_COMPRESSION_EXHAUSTED_EXT,
                      "explicit fixed-rate request returns "
                      "VK_ERROR_COMPRESSION_EXHAUSTED_EXT");
        EXPECT(img == VK_NULL_HANDLE, "exhausted request leaves null image");
        ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT;
        ctl.compressionControlPlaneCount = 3;
        ctl.pFixedRateFlags = nullptr;
        EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                      VK_ERROR_COMPRESSION_EXHAUSTED_EXT,
                      "FIXED_RATE_DEFAULT request fails loudly");
        EXPECT(img == VK_NULL_HANDLE, "default exhausted leaves null image");

        // Invalid flags (VUID 06747) and explicit pointer/count rules.
        for (VkImageCompressionFlagsEXT bad :
             {static_cast<VkImageCompressionFlagsEXT>(3),
              static_cast<VkImageCompressionFlagsEXT>(5),
              static_cast<VkImageCompressionFlagsEXT>(8),
              static_cast<VkImageCompressionFlagsEXT>(0x7fffffffu)}) {
            ctl.flags = bad;
            ctl.compressionControlPlaneCount = 0;
            ctl.pFixedRateFlags = nullptr;
            EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "invalid compression flags rejected (VUID 06747)");
            EXPECT(img == VK_NULL_HANDLE, "invalid flags leave null image");
        }
        ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
        ctl.compressionControlPlaneCount = 1;
        ctl.pFixedRateFlags = nullptr;
        EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "explicit fixed-rate null pFixedRateFlags rejected "
                      "(VUID 06748)");
        ctl.compressionControlPlaneCount = 0;
        ctl.pFixedRateFlags = &none;
        EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "non-multi-planar explicit plane count 0 rejected "
                      "(VUID 06744)");
        ctl.compressionControlPlaneCount = 2;
        EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "non-multi-planar explicit plane count 2 rejected "
                      "(VUID 06744)");
        ctl.compressionControlPlaneCount = 1;
        VkImageCompressionFixedRateFlagsEXT bad_rate =
            static_cast<VkImageCompressionFixedRateFlagsEXT>(0x80000000u);
        ctl.pFixedRateFlags = &bad_rate;
        EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "unknown fixed-rate flag bits rejected");
        ctl.pFixedRateFlags = &none;

        // Duplicate / unknown / cyclic pNext chain validation.
        {
            VkImageCompressionControlEXT dup{};
            dup.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT;
            dup.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
            ctl.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
            ctl.compressionControlPlaneCount = 0;
            ctl.pFixedRateFlags = nullptr;
            ctl.pNext = &dup;
            EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "duplicate VkImageCompressionControlEXT rejected");
            ctl.pNext = &ctl;
            EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "cyclic VkImageCompressionControlEXT pNext "
                          "rejected");
            VkBaseInStructure unknown{};
            unknown.sType = static_cast<VkStructureType>(0x7fff0102);
            ctl.pNext = &unknown;
            EXPECT_RESULT(vkCreateImage(ctx.device, &ii, nullptr, &img),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "unknown pNext structure in compression chain "
                          "rejected");
            ctl.pNext = nullptr;
            VkImageCreateInfo bad_stype = base;
            ctl.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            EXPECT(vkCreateImage(ctx.device, &bad_stype, nullptr, &img) !=
                           VK_SUCCESS &&
                       img == VK_NULL_HANDLE,
                   "bad compression-control sType rejected");
            ctl.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT;
        }
    }

    // ---- format query compression properties/control validation ---------
    {
        VkImageCompressionControlEXT ctl{};
        ctl.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT;
        ctl.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
        VkImageCompressionPropertiesEXT prop{};
        prop.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT;
        VkPhysicalDeviceImageFormatInfo2 info{};
        info.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        info.pNext = &ctl;
        info.format = VK_FORMAT_R8G8B8A8_UNORM;
        info.type = VK_IMAGE_TYPE_2D;
        info.tiling = VK_IMAGE_TILING_LINEAR;
        info.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkImageFormatProperties2 out{};
        out.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        out.pNext = &prop;
        prop.imageCompressionFlags =
            static_cast<VkImageCompressionFlagsEXT>(0x40);
        prop.imageCompressionFixedRateFlags =
            static_cast<VkImageCompressionFixedRateFlagsEXT>(0x40);
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(
                          ctx.phys, &info, &out),
                      VK_SUCCESS,
                      "format query with compression control/properties "
                      "accepted");
        EXPECT(prop.imageCompressionFlags ==
                       VK_IMAGE_COMPRESSION_DEFAULT_EXT &&
                   prop.imageCompressionFixedRateFlags ==
                       VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT,
               "format query reports DEFAULT/NONE without fixed-rate "
               "support");
        ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT;
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(
                          ctx.phys, &info, &out),
                      VK_SUCCESS,
                      "format query fixed-rate-default mode accepted");
        VkImageCompressionFixedRateFlagsEXT rate =
            VK_IMAGE_COMPRESSION_FIXED_RATE_4BPC_BIT_EXT;
        ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
        ctl.compressionControlPlaneCount = 1;
        ctl.pFixedRateFlags = &rate;
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(
                          ctx.phys, &info, &out),
                      VK_SUCCESS,
                      "format query explicit fixed-rate mode accepted");
        EXPECT(prop.imageCompressionFlags ==
                       VK_IMAGE_COMPRESSION_DEFAULT_EXT &&
                   prop.imageCompressionFixedRateFlags ==
                       VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT,
               "format query still reports no fixed-rate rates");
        ctl.pFixedRateFlags = nullptr;
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(
                          ctx.phys, &info, &out),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "format query explicit null pointer rejected");
        VkImageCompressionControlEXT dup{};
        dup.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT;
        dup.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
        ctl.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
        ctl.pFixedRateFlags = nullptr;
        ctl.compressionControlPlaneCount = 0;
        ctl.pNext = &dup;
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(
                          ctx.phys, &info, &out),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "format query duplicate compression control rejected");
        ctl.pNext = nullptr;
        VkImageCompressionPropertiesEXT prop2{};
        prop2.sType =
            VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT;
        prop.pNext = &prop2;
        prop.imageCompressionFlags =
            static_cast<VkImageCompressionFlagsEXT>(0x40);
        prop.imageCompressionFixedRateFlags =
            static_cast<VkImageCompressionFixedRateFlagsEXT>(0x40);
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(
                          ctx.phys, &info, &out),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "format query duplicate compression properties "
                      "rejected");
        EXPECT(static_cast<uint32_t>(prop.imageCompressionFlags) == 0x40u &&
                   static_cast<uint32_t>(
                       prop.imageCompressionFixedRateFlags) == 0x40u,
               "failed format query leaves compression properties untouched");
        VkBaseOutStructure unknown{};
        unknown.sType = static_cast<VkStructureType>(0x7fff0103);
        prop.pNext = &unknown;
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(
                          ctx.phys, &info, &out),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "format query unknown output pNext rejected");
        EXPECT(static_cast<uint32_t>(prop.imageCompressionFlags) == 0x40u,
               "unknown output pNext leaves properties untouched");
        prop.pNext = nullptr;
    }

    // ---- vkGetImageSubresourceLayout2EXT contract ------------------------
    {
        VkImageCompressionControlEXT ctl{};
        ctl.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT;
        ctl.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
        VkImageCreateInfo ii =
            base_create_info(VK_FORMAT_R8G8B8A8_UNORM, 2, 2, &ctl);
        VkImage img = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &img));

        VkImageSubresource2EXT sr{};
        sr.sType = VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2_EXT;
        sr.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1};
        VkSubresourceLayout2EXT l2{};
        l2.sType = VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_EXT;
        VkImageCompressionPropertiesEXT comp{};
        comp.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT;
        l2.pNext = &comp;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &sr, &l2);
        VkSubresourceLayout legacy{};
        VkImageSubresource sr_plain{VK_IMAGE_ASPECT_COLOR_BIT, 1, 1};
        vkGetImageSubresourceLayout(ctx.device, img, &sr_plain, &legacy);
        EXPECT(l2.subresourceLayout.offset == legacy.offset &&
                   l2.subresourceLayout.size == legacy.size &&
                   l2.subresourceLayout.rowPitch == legacy.rowPitch &&
                   l2.subresourceLayout.arrayPitch == legacy.arrayPitch &&
                   l2.subresourceLayout.depthPitch == legacy.depthPitch,
               "layout2 fields match legacy layout");
        EXPECT(comp.imageCompressionFlags ==
                       VK_IMAGE_COMPRESSION_DISABLED_EXT &&
                   comp.imageCompressionFixedRateFlags ==
                       VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT,
               "layout2 reports DISABLED/NONE for uncompressed image");

        auto send_l2 = [&]() {
            l2 = VkSubresourceLayout2EXT{};
            l2.sType = VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_EXT;
            l2.pNext = &comp;
            l2.subresourceLayout.offset = 0x11111111ull;
            l2.subresourceLayout.size = 0x22222222ull;
            l2.subresourceLayout.rowPitch = 0x33ull;
            l2.subresourceLayout.arrayPitch = 0x44ull;
            l2.subresourceLayout.depthPitch = 0x55ull;
            comp = VkImageCompressionPropertiesEXT{};
            comp.sType =
                VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT;
            comp.imageCompressionFlags =
                VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT;
            comp.imageCompressionFixedRateFlags =
                VK_IMAGE_COMPRESSION_FIXED_RATE_4BPC_BIT_EXT;
        };
        auto no_write = [&](const char* label) {
            EXPECT(l2.subresourceLayout.offset == 0x11111111ull &&
                       l2.subresourceLayout.size == 0x22222222ull &&
                       l2.subresourceLayout.rowPitch == 0x33ull &&
                       l2.subresourceLayout.arrayPitch == 0x44ull &&
                       l2.subresourceLayout.depthPitch == 0x55ull &&
                       comp.imageCompressionFlags ==
                           VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT &&
                       comp.imageCompressionFixedRateFlags ==
                           VK_IMAGE_COMPRESSION_FIXED_RATE_4BPC_BIT_EXT,
                   label);
        };

        // Argument / ownership / structure validation; no output writes.
        send_l2();
        vkGetImageSubresourceLayout2EXT(VK_NULL_HANDLE, img, &sr, &l2);
        no_write("layout2 null device rejected without output write");
        send_l2();
        vkGetImageSubresourceLayout2EXT(ctx.device, VK_NULL_HANDLE, &sr, &l2);
        no_write("layout2 null image rejected without output write");
        send_l2();
        vkGetImageSubresourceLayout2EXT(ctx.device, img, nullptr, &l2);
        no_write("layout2 null subresource rejected without output write");
        send_l2();
        VkImageSubresource2EXT bad_sr = sr;
        bad_sr.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &bad_sr, &l2);
        no_write("layout2 bad subresource sType rejected without write");
        send_l2();
        VkBaseInStructure input_ext{};
        input_ext.sType = static_cast<VkStructureType>(0x7fff0104);
        bad_sr = sr;
        bad_sr.pNext = &input_ext;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &bad_sr, &l2);
        no_write("layout2 non-null subresource pNext rejected");
        send_l2();
        l2.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &sr, &l2);
        no_write("layout2 bad output sType rejected without write");
        send_l2();
        VkBaseOutStructure unknown_out{};
        unknown_out.sType = static_cast<VkStructureType>(0x7fff0105);
        l2.pNext = &unknown_out;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &sr, &l2);
        no_write("layout2 unknown output pNext rejected without write");
        send_l2();
        VkImageCompressionPropertiesEXT comp2{};
        comp2.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT;
        comp2.imageCompressionFlags =
            VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT;
        comp2.imageCompressionFixedRateFlags =
            VK_IMAGE_COMPRESSION_FIXED_RATE_4BPC_BIT_EXT;
        comp.pNext = &comp2;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &sr, &l2);
        EXPECT(l2.subresourceLayout.offset == 0x11111111ull &&
                   comp.imageCompressionFlags ==
                       VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT &&
                   comp2.imageCompressionFlags ==
                       VK_IMAGE_COMPRESSION_FIXED_RATE_DEFAULT_EXT,
               "layout2 duplicate compression properties rejected without "
               "write");
        send_l2();
        comp.pNext = &comp;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &sr, &l2);
        no_write("layout2 cyclic compression properties rejected");
        send_l2();
        VkImageSubresource2EXT bad_aspect = sr;
        bad_aspect.imageSubresource.aspectMask = 0;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &bad_aspect, &l2);
        no_write("layout2 zero aspect rejected without write");
        bad_aspect = sr;
        bad_aspect.imageSubresource.aspectMask =
            VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &bad_aspect, &l2);
        no_write("layout2 multiple aspects rejected without write");
        bad_aspect = sr;
        bad_aspect.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &bad_aspect, &l2);
        no_write("layout2 wrong color aspect rejected without write");
        bad_aspect = sr;
        bad_aspect.imageSubresource.mipLevel = 2;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &bad_aspect, &l2);
        no_write("layout2 mip out of range rejected without write");
        bad_aspect = sr;
        bad_aspect.imageSubresource.arrayLayer = 2;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &bad_aspect, &l2);
        no_write("layout2 layer out of range rejected without write");

        // Feature/extension gating and cross-device image ownership.
        VkDevice ext_only = VK_NULL_HANDLE;
        VK_CHECK(make_dev(true, false, &ext_only));
        EXPECT(vkGetDeviceProcAddr(ext_only,
                                   "vkGetImageSubresourceLayout2EXT") !=
                   nullptr,
               "layout2 EXT resolves on extension-only device");
        send_l2();
        vkGetImageSubresourceLayout2EXT(ext_only, img, &sr, &l2);
        no_write("layout2 without feature rejected without write");
        VkDevice plain = VK_NULL_HANDLE;
        VK_CHECK(make_dev(false, false, &plain));
        EXPECT(vkGetDeviceProcAddr(plain,
                                   "vkGetImageSubresourceLayout2EXT") ==
                   nullptr,
               "layout2 EXT does not resolve without extension");
        send_l2();
        vkGetImageSubresourceLayout2EXT(plain, img, &sr, &l2);
        no_write("layout2 without extension rejected without write");
        // Image create control structure requires feature+extension gating.
        VkImageCompressionControlEXT gate_ctl{};
        gate_ctl.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT;
        gate_ctl.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
        VkImageCreateInfo gated =
            base_create_info(VK_FORMAT_R8G8B8A8_UNORM, 1, 1, &gate_ctl);
        VkImage gated_img = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImage(ext_only, &gated, nullptr, &gated_img),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "compression control rejected without feature");
        EXPECT(gated_img == VK_NULL_HANDLE, "no image on feature rejection");
        EXPECT_RESULT(vkCreateImage(plain, &gated, nullptr, &gated_img),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "compression control rejected without extension");
        EXPECT(gated_img == VK_NULL_HANDLE, "no image on ext rejection");
        VkDevice dev2 = VK_NULL_HANDLE;
        VK_CHECK(make_dev(true, true, &dev2));
        VkImage other_img = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImage(dev2, &ii, nullptr, &other_img));
        send_l2();
        vkGetImageSubresourceLayout2EXT(ctx.device, other_img, &sr, &l2);
        no_write("layout2 foreign image rejected without write");
        destroy_img(dev2, &other_img);
        vkDestroyDevice(dev2, nullptr);
        vkDestroyDevice(plain, nullptr);
        vkDestroyDevice(ext_only, nullptr);

        destroy_img(ctx.device, &img);
    }

    // ---- VK_EXT_ycbcr_image_arrays validation matrix --------------------
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        uint32_t matches = 0;
        bool spec1 = false;
        for (const VkExtensionProperties& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_ycbcr_image_arrays") == 0) {
                ++matches;
                spec1 = e.specVersion == 1;
            }
        EXPECT(matches == 1 && spec1,
               "VK_EXT_ycbcr_image_arrays advertised once at spec version 1");
        VkPhysicalDeviceYcbcrImageArraysFeaturesEXT yia_feat{};
        yia_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 qf2{};
        qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        qf2.pNext = &yia_feat;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
        EXPECT(yia_feat.ycbcrImageArrays == VK_TRUE,
               "ycbcrImageArrays feature queried true");
        VkImageFormatProperties yifp{};
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                ctx.phys, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                VK_IMAGE_USAGE_SAMPLED_BIT, 0, &yifp),
            VK_SUCCESS, "arrayed YCbCr image format query accepted");
        EXPECT(yifp.maxArrayLayers == 256 && yifp.maxMipLevels == 1,
               "arrayed YCbCr image format query advertises 256 layers");

        auto make_yia_dev = [&](bool ext, bool feature, bool nested,
                                VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            float prio = 1.0f;
            VkDeviceQueueCreateInfo qci{};
            qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qci.queueFamilyIndex = 0;
            qci.queueCount = 1;
            qci.pQueuePriorities = &prio;
            VkPhysicalDeviceYcbcrImageArraysFeaturesEXT f = yia_feat;
            f.ycbcrImageArrays = feature ? VK_TRUE : VK_FALSE;
            f.pNext = nullptr;
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &f;
            VkPhysicalDeviceVulkan11Features v11{};
            v11.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
            v11.samplerYcbcrConversion = VK_TRUE;
            v11.pNext = &f;
            const char* names[] = {"VK_EXT_ycbcr_image_arrays"};
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = ext ? 1u : 0u;
            dci.ppEnabledExtensionNames = ext ? names : nullptr;
            dci.pNext = nested ? static_cast<void*>(&wrap)
                               : static_cast<void*>(&v11);
            return vkCreateDevice(ctx.phys, &dci, nullptr, out);
        };
        for (bool nested : {false, true}) {
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT_RESULT(make_yia_dev(false, true, nested, &bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "ycbcrImageArrays requires extension");
            EXPECT(bad == VK_NULL_HANDLE,
                   "failed ycbcrImageArrays device stays null");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        // Feature-off ctx.device rejects multi-layer YCbCr images loudly.
        {
            VkImageCreateInfo arr = base_create_info(
                VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, 1, 2, nullptr);
            VkImage im = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImage(ctx.device, &arr, nullptr, &im),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "feature-off device rejects multi-layer YCbCr");
            EXPECT(im == VK_NULL_HANDLE,
                   "rejected multi-layer YCbCr image handle stays null");
        }
        VkDevice dev = VK_NULL_HANDLE;
        VK_CHECK(make_yia_dev(true, true, false, &dev));
        if (dev) {
            VkImageCreateInfo arr = base_create_info(
                VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, 1, 3, nullptr);
            VkImage im = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImage(dev, &arr, nullptr, &im), VK_SUCCESS,
                          "feature-on device creates 3-layer YCbCr image");
            if (im) {
                VkMemoryRequirements mr{};
                vkGetImageMemoryRequirements(dev, im, &mr);
                EXPECT(mr.size == 3 * 128 && mr.alignment == 64,
                       "arrayed YCbCr memory size uses aligned layer pitch");
                VkMemoryAllocateInfo mai{};
                mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                mai.allocationSize = mr.size;
                mai.memoryTypeIndex = 0;
                VkDeviceMemory mem = VK_NULL_HANDLE;
                VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
                VK_CHECK(vkBindImageMemory(dev, im, mem, 0));
                VkImageSubresource sr{};
                sr.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
                sr.arrayLayer = 2;
                VkSubresourceLayout lay{};
                vkGetImageSubresourceLayout(dev, im, &sr, &lay);
                EXPECT(lay.offset == 2 * 128 + 64 && lay.arrayPitch == 128 &&
                           lay.size == 8,
                       "arrayed YCbCr layer2 plane1 layout");
                VkSamplerYcbcrConversionCreateInfo kci{};
                kci.sType =
                    VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
                kci.format = arr.format;
                kci.ycbcrModel =
                    VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
                kci.ycbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
                kci.xChromaOffset = VK_CHROMA_LOCATION_COSITED_EVEN;
                kci.yChromaOffset = VK_CHROMA_LOCATION_COSITED_EVEN;
                kci.chromaFilter = VK_FILTER_NEAREST;
                VkSamplerYcbcrConversion conv = VK_NULL_HANDLE;
                VK_CHECK(vkCreateSamplerYcbcrConversion(dev, &kci, nullptr,
                                                        &conv));
                VkSamplerYcbcrConversionInfo yi{};
                yi.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
                yi.conversion = conv;
                auto make_view = [&](VkImageViewType vt,
                                     VkImageAspectFlags aspect,
                                     VkFormat fmt, const void* pnext,
                                     uint32_t base, uint32_t count,
                                     VkImageView* out) {
                    *out = VK_NULL_HANDLE;
                    VkImageViewCreateInfo vi{};
                    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                    vi.pNext = pnext;
                    vi.image = im;
                    vi.viewType = vt;
                    vi.format = fmt;
                    vi.subresourceRange = {aspect, 0, 1, base, count};
                    return vkCreateImageView(dev, &vi, nullptr, out);
                };
                VkImageView view = VK_NULL_HANDLE;
                EXPECT_RESULT(make_view(VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                        VK_IMAGE_ASPECT_COLOR_BIT, arr.format,
                                        &yi, 0, 3, &view),
                              VK_SUCCESS,
                              "3-layer 2D_ARRAY YCbCr conversion view");
                if (view) vkDestroyImageView(dev, view, nullptr);
                view = VK_NULL_HANDLE;
                EXPECT_RESULT(make_view(VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                        VK_IMAGE_ASPECT_COLOR_BIT, arr.format,
                                        &yi, 2, 2, &view),
                              VK_ERROR_FEATURE_NOT_PRESENT,
                              "2D_ARRAY YCbCr view layer overrun rejected");
                EXPECT(view == VK_NULL_HANDLE,
                       "overrun YCbCr view handle stays null");
                view = VK_NULL_HANDLE;
                EXPECT_RESULT(make_view(VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                        VK_IMAGE_ASPECT_PLANE_0_BIT,
                                        VK_FORMAT_R8_UNORM, nullptr, 0, 3,
                                        &view),
                              VK_ERROR_FORMAT_NOT_SUPPORTED,
                              "2D_ARRAY YCbCr plane view rejected");
                EXPECT(view == VK_NULL_HANDLE,
                       "rejected plane array view handle stays null");
                VkImage cube = VK_NULL_HANDLE;
                VkImageCreateInfo cubec = arr;
                cubec.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
                cubec.arrayLayers = 6;
                EXPECT_RESULT(vkCreateImage(dev, &cubec, nullptr, &cube),
                              VK_ERROR_FEATURE_NOT_PRESENT,
                              "cube-compatible YCbCr image rejected");
                EXPECT(cube == VK_NULL_HANDLE,
                       "rejected cube YCbCr image handle stays null");
                if (conv)
                    vkDestroySamplerYcbcrConversion(dev, conv, nullptr);
                vkFreeMemory(dev, mem, nullptr);
                vkDestroyImage(dev, im, nullptr);
            }
            vkDestroyDevice(dev, nullptr);
        }
    }

    return g_failures == failures_before;
}


bool test_depth_range_unrestricted(Ctx& ctx) {
    const int failures_before = g_failures;
    // Metadata: device extension 14, spec version 1, no feature struct/new
    // commands or dependencies.
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        uint32_t count = 0;
        bool spec1 = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_depth_range_unrestricted") == 0) {
                ++count;
                spec1 = e.specVersion == 1;
            }
        }
        EXPECT(count == 1 && spec1 &&
                   VK_EXT_DEPTH_RANGE_UNRESTRICTED_SPEC_VERSION == 1,
               "VK_EXT_depth_range_unrestricted advertised once at spec "
               "version 1");
    }

    struct TempDev {
        VkDevice device = VK_NULL_HANDLE;
        VkQueue queue = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cb = VK_NULL_HANDLE;
    };
    auto make_dev = [&](bool enable_ext, TempDev* out) -> VkResult {
        *out = TempDev{};
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* ext[] = {"VK_EXT_depth_range_unrestricted"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = enable_ext ? 1u : 0u;
        dci.ppEnabledExtensionNames = enable_ext ? ext : nullptr;
        VkResult r = vkCreateDevice(ctx.phys, &dci, nullptr, &out->device);
        if (r != VK_SUCCESS) return r;
        vkGetDeviceQueue(out->device, 0, 0, &out->queue);
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = 0;
        r = vkCreateCommandPool(out->device, &pci, nullptr, &out->pool);
        if (r != VK_SUCCESS) return r;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = out->pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        return vkAllocateCommandBuffers(out->device, &ai, &out->cb);
    };
    auto destroy_dev = [&](TempDev* d) {
        if (d->pool) vkDestroyCommandPool(d->device, d->pool, nullptr);
        if (d->device) vkDestroyDevice(d->device, nullptr);
        *d = TempDev{};
    };
    TempDev on{}, off{};
    VK_CHECK(make_dev(true, &on));
    VK_CHECK(make_dev(false, &off));

    auto load_mod = [&](VkDevice dev, const char* name) -> VkShaderModule {
        const std::vector<uint8_t> blob =
            read_file(std::string(AURORA_SPV_DIR) + "/" + name);
        if (blob.empty()) return VK_NULL_HANDLE;
        VkShaderModuleCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize = blob.size();
        si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
        VkShaderModule m = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &si, nullptr, &m) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        return m;
    };
    auto create_pipe = [&](VkDevice dev, VkViewport vp,
                           const std::vector<VkDynamicState>& dyns,
                           bool dyn_count, VkFormat depth_fmt, bool bounds,
                           float bmin, float bmax,
                           VkResult* out_res) -> VkPipeline {
        if (out_res) *out_res = VK_ERROR_INITIALIZATION_FAILED;
        VkShaderModule vs = load_mod(dev, "depth_tri.vert.spv");
        VkShaderModule fs = load_mod(dev, "depth_tri.frag.spv");
        if (!vs || !fs) return VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkResult r = vkCreatePipelineLayout(dev, &pli, nullptr, &layout);
        if (r != VK_SUCCESS) return VK_NULL_HANDLE;
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";
        VkVertexInputBindingDescription bind{
            0, 6u * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attrs[2] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 3u * sizeof(float)}};
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &bind;
        vis.vertexAttributeDescriptionCount = 2;
        vis.pVertexAttributeDescriptions = attrs;
        VkPipelineInputAssemblyStateCreateInfo ias{};
        ias.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkRect2D sc{{0, 0}, {8, 8}};
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        if (dyn_count) {
            vps.viewportCount = 0;
            vps.scissorCount = 0;
        } else {
            vps.viewportCount = 1;
            vps.pViewports = &vp;
            vps.scissorCount = 1;
            vps.pScissors = &sc;
        }
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType =
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType =
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        ds.depthBoundsTestEnable = bounds ? VK_TRUE : VK_FALSE;
        ds.minDepthBounds = bmin;
        ds.maxDepthBounds = bmax;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbs.attachmentCount = 1;
        cbs.pAttachments = &cba;
        VkPipelineDynamicStateCreateInfo dsi{};
        dsi.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dsi.dynamicStateCount = static_cast<uint32_t>(dyns.size());
        dsi.pDynamicStates = dyns.empty() ? nullptr : dyns.data();
        VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo pri{};
        pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        pri.colorAttachmentCount = 1;
        pri.pColorAttachmentFormats = &cfmt;
        pri.depthAttachmentFormat = depth_fmt;
        if (depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
            depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT)
            pri.stencilAttachmentFormat = depth_fmt;
        VkGraphicsPipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.pNext = &pri;
        ci.stageCount = 2;
        ci.pStages = stages;
        ci.pVertexInputState = &vis;
        ci.pInputAssemblyState = &ias;
        ci.pViewportState = &vps;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds;
        ci.pColorBlendState = &cbs;
        ci.pDynamicState = dyns.empty() ? nullptr : &dsi;
        ci.layout = layout;
        VkPipeline p = VK_NULL_HANDLE;
        r = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr,
                                      &p);
        if (out_res) *out_res = r;
        vkDestroyShaderModule(dev, vs, nullptr);
        vkDestroyShaderModule(dev, fs, nullptr);
        vkDestroyPipelineLayout(dev, layout, nullptr);
        if (r != VK_SUCCESS && p) {
            vkDestroyPipeline(dev, p, nullptr);
            p = VK_NULL_HANDLE;
        }
        return p;
    };
    auto expect_pipe = [&](VkDevice dev, const char* what, VkViewport vp,
                           const std::vector<VkDynamicState>& dyns,
                           bool dyn_count, VkFormat dfmt, bool bounds,
                           float bmin, float bmax, VkResult want) {
        VkResult r = VK_SUCCESS;
        VkPipeline p = create_pipe(dev, vp, dyns, dyn_count, dfmt, bounds,
                                   bmin, bmax, &r);
        EXPECT(r == want, what);
        if (p) vkDestroyPipeline(dev, p, nullptr);
    };

    const VkViewport vp_ok{0, 0, 8, 8, 0, 1};
    const VkViewport vp_min_out{0, 0, 8, 8, -1, 1};
    const VkViewport vp_max_out{0, 0, 8, 8, 0, 2};
    const VkViewport vp_inv{0, 0, 8, 8, 0.75f, 0.25f};
    const VkViewport vp_inv_out{0, 0, 8, 8, 2, -1};
    VkViewport vp_nan = vp_ok;
    vp_nan.minDepth = std::numeric_limits<float>::quiet_NaN();
    VkViewport vp_inf = vp_ok;
    vp_inf.maxDepth = std::numeric_limits<float>::infinity();
    VkViewport vp_ninf = vp_ok;
    vp_ninf.minDepth = -std::numeric_limits<float>::infinity();

    expect_pipe(on.device, "in-range static viewport accepted", vp_ok, {},
                false, VK_FORMAT_UNDEFINED, false, 0, 1, VK_SUCCESS);
    expect_pipe(on.device, "out-of-[0,1] minDepth accepted with extension",
                vp_min_out, {}, false, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_SUCCESS);
    expect_pipe(on.device, "out-of-[0,1] maxDepth accepted with extension",
                vp_max_out, {}, false, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_SUCCESS);
    expect_pipe(on.device,
                "minDepth > maxDepth viewport accepted (VkViewport permits "
                "inverted depth ranges)",
                vp_inv, {}, false, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_SUCCESS);
    expect_pipe(on.device,
                "inverted out-of-[0,1] viewport accepted with extension",
                vp_inv_out, {}, false, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_SUCCESS);
    expect_pipe(on.device, "NaN viewport minDepth rejected", vp_nan, {},
                false, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_ERROR_INITIALIZATION_FAILED);
    expect_pipe(on.device, "+inf viewport maxDepth rejected", vp_inf, {},
                false, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_ERROR_INITIALIZATION_FAILED);
    expect_pipe(on.device, "-inf viewport minDepth rejected", vp_ninf, {},
                false, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_ERROR_INITIALIZATION_FAILED);
    expect_pipe(off.device, "minDepth < 0 rejected without extension",
                vp_min_out, {}, false, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_ERROR_INITIALIZATION_FAILED);
    expect_pipe(off.device, "maxDepth > 1 rejected without extension",
                vp_max_out, {}, false, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_ERROR_INITIALIZATION_FAILED);
    expect_pipe(off.device,
                "in-range inverted viewport accepted without extension",
                vp_inv, {}, false, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_SUCCESS);
    expect_pipe(off.device, "out-of-range inverted viewport rejected without "
                "extension", vp_inv_out, {}, false, VK_FORMAT_UNDEFINED,
                false, 0, 1, VK_ERROR_INITIALIZATION_FAILED);

    // Static/dynamic depth bounds restrictions.
    expect_pipe(on.device, "out-of-[0,1] static depth bounds accepted",
                vp_ok, {}, false, VK_FORMAT_D24_UNORM_S8_UINT, true, -1, 2,
                VK_SUCCESS);
    expect_pipe(on.device, "all-above-1 static depth bounds accepted",
                vp_ok, {}, false, VK_FORMAT_D24_UNORM_S8_UINT, true, 2, 3,
                VK_SUCCESS);
    expect_pipe(on.device, "inverted static depth bounds rejected",
                vp_ok, {}, false, VK_FORMAT_D24_UNORM_S8_UINT, true, 0.9f,
                0.1f, VK_ERROR_INITIALIZATION_FAILED);
    expect_pipe(on.device, "NaN static depth bounds rejected", vp_ok, {},
                false, VK_FORMAT_D24_UNORM_S8_UINT, true,
                std::numeric_limits<float>::quiet_NaN(), 1,
                VK_ERROR_INITIALIZATION_FAILED);
    expect_pipe(off.device, "out-of-[0,1] static depth bounds rejected "
                "without extension", vp_ok, {}, false,
                VK_FORMAT_D24_UNORM_S8_UINT, true, -1, 2,
                VK_ERROR_INITIALIZATION_FAILED);

    const std::vector<VkDynamicState> dyn_vp = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const std::vector<VkDynamicState> dyn_count = {
        VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
        VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT};
    const std::vector<VkDynamicState> dyn_bounds = {
        VK_DYNAMIC_STATE_DEPTH_BOUNDS};
    expect_pipe(on.device, "dynamic viewport pipeline created", vp_ok,
                dyn_vp, false, VK_FORMAT_UNDEFINED, false, 0, 1, VK_SUCCESS);
    expect_pipe(off.device, "dynamic viewport pipeline created (no ext)",
                vp_ok, dyn_vp, false, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_SUCCESS);
    expect_pipe(on.device, "viewport-with-count pipeline created", vp_ok,
                dyn_count, true, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_SUCCESS);
    expect_pipe(off.device, "viewport-with-count pipeline created (no ext)",
                vp_ok, dyn_count, true, VK_FORMAT_UNDEFINED, false, 0, 1,
                VK_SUCCESS);
    expect_pipe(on.device, "dynamic depth-bounds pipeline created", vp_ok,
                dyn_bounds, false, VK_FORMAT_D24_UNORM_S8_UINT, true, 0, 1,
                VK_SUCCESS);

    // Dynamic setters reject malformed values loudly.
    auto begin_cb = [&](TempDev& d) {
        vkResetCommandBuffer(d.cb, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(d.cb, &bi) != VK_SUCCESS) ++g_failures;
    };
    auto end_submit = [&](TempDev& d) -> VkResult {
        if (vkEndCommandBuffer(d.cb) != VK_SUCCESS)
            return VK_ERROR_INITIALIZATION_FAILED;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &d.cb;
        VkResult r = vkQueueSubmit(d.queue, 1, &si, VK_NULL_HANDLE);
        if (r != VK_SUCCESS) return r;
        return vkQueueWaitIdle(d.queue);
    };
    begin_cb(on);
    vkCmdSetViewport(on.cb, 0, 1, &vp_min_out);
    vkCmdSetViewport(on.cb, 0, 1, &vp_nan);
    vkCmdSetViewportWithCount(on.cb, 1, &vp_max_out);
    vkCmdSetViewportWithCount(on.cb, 1, &vp_nan);
    vkCmdSetDepthBounds(on.cb, -1.0f, 2.0f);
    vkCmdSetDepthBounds(on.cb, 0.9f, 0.1f);
    vkCmdSetDepthBounds(on.cb,
                        std::numeric_limits<float>::quiet_NaN(), 1.0f);
    EXPECT(end_submit(on) == VK_SUCCESS,
           "dynamic out-of-range viewport/depth-bounds setters accepted; "
           "malformed setters ignored");
    begin_cb(off);
    vkCmdSetViewport(off.cb, 0, 1, &vp_min_out);
    vkCmdSetViewport(off.cb, 0, 1, &vp_nan);
    vkCmdSetViewportWithCount(off.cb, 1, &vp_max_out);
    vkCmdSetDepthBounds(off.cb, -1.0f, 2.0f);
    EXPECT(end_submit(off) == VK_SUCCESS,
           "out-of-range dynamic setters rejected without extension");

    struct Target {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        size_t bytes = 0;
    };
    auto make_target = [&](VkDevice dev, VkFormat fmt,
                           VkImageUsageFlags usage, VkImageAspectFlags aspect,
                           Target* out) -> bool {
        *out = Target{};
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(dev, &ii, nullptr, &out->image) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(dev, &mai, nullptr, &out->memory) !=
                VK_SUCCESS ||
            vkBindImageMemory(dev, out->image, out->memory, 0) != VK_SUCCESS)
            return false;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = out->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {aspect, 0, 1, 0, 1};
        if (vkCreateImageView(dev, &vi, nullptr, &out->view) != VK_SUCCESS)
            return false;
        out->bytes = static_cast<size_t>(req.size);
        return true;
    };
    auto destroy_target = [&](VkDevice dev, Target* t) {
        if (t->view) vkDestroyImageView(dev, t->view, nullptr);
        if (t->image) vkDestroyImage(dev, t->image, nullptr);
        if (t->memory) vkFreeMemory(dev, t->memory, nullptr);
        *t = Target{};
    };
    auto make_vb = [&](VkDevice dev, VkDeviceMemory* mem) -> VkBuffer {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = 3u * 6u * sizeof(float);
        bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        if (vkCreateBuffer(dev, &bi, nullptr, &buf) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buf, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(dev, &mai, nullptr, mem) != VK_SUCCESS ||
            vkBindBufferMemory(dev, buf, *mem, 0) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        return buf;
    };
    auto fill_vb = [&](VkDevice dev, VkDeviceMemory mem, float z) {
        void* p = nullptr;
        vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &p);
        const float v[18] = {-0.8f, -0.8f, z, 1, 0, 0,
                             0.8f,  -0.8f, z, 1, 0, 0,
                             0.0f,  0.8f,  z, 1, 0, 0};
        std::memcpy(p, v, sizeof v);
        vkUnmapMemory(dev, mem);
    };

    // Dynamic viewport execution: extension-enabled out-of-range viewport
    // draws; extension-disabled invalid setter is ignored so the draw is not
    // recorded and the clear remains.
    auto run_viewport_draw = [&](TempDev& d, bool with_count, bool on_ext,
                                 bool inject_nan, const char* what) {
        Target color{};
        EXPECT(make_target(d.device, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT, &color),
               "depth range color target created");
        VkDeviceMemory vbm = VK_NULL_HANDLE;
        VkBuffer vb = make_vb(d.device, &vbm);
        fill_vb(d.device, vbm, 0.0f);
        VkResult pr = VK_SUCCESS;
        VkPipeline p = create_pipe(
            d.device, vp_ok,
            with_count ? dyn_count : dyn_vp, with_count,
            VK_FORMAT_UNDEFINED, false, 0, 1, &pr);
        EXPECT(pr == VK_SUCCESS && p != VK_NULL_HANDLE,
               "depth range dynamic viewport pipeline");
        if (p) {
            const VkViewport vp{0, 0, 8, 8, -1, 2};
            const VkRect2D sc{{0, 0}, {8, 8}};
            begin_cb(d);
            VkRenderingAttachmentInfo ca{};
            ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            ca.imageView = color.view;
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            ca.clearValue.color.float32[3] = 1.0f;
            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = {{0, 0}, {8, 8}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            vkCmdBeginRendering(d.cb, &ri);
            vkCmdBindPipeline(d.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(d.cb, 0, 1, &vb, &off);
            if (with_count) {
                vkCmdSetViewportWithCount(d.cb, 1, &vp);
                if (inject_nan) vkCmdSetViewportWithCount(d.cb, 1, &vp_nan);
                vkCmdSetScissorWithCount(d.cb, 1, &sc);
            } else {
                vkCmdSetViewport(d.cb, 0, 1, &vp);
                if (inject_nan) vkCmdSetViewport(d.cb, 0, 1, &vp_nan);
                vkCmdSetScissor(d.cb, 0, 1, &sc);
            }
            vkCmdDraw(d.cb, 3, 1, 0, 0);
            vkCmdEndRendering(d.cb);
            EXPECT(end_submit(d) == VK_SUCCESS,
                   (std::string("depth range draw submit ") + what).c_str());
            void* cm = nullptr;
            vkMapMemory(d.device, color.memory, 0, VK_WHOLE_SIZE, 0, &cm);
            const size_t center = (4u * 8u + 4u) * 4u;
            const uint8_t* px = static_cast<const uint8_t*>(cm) + center;
            const uint8_t c0 = px[0];
            bool drawn = c0 == 255;
            if (on_ext) {
                EXPECT(drawn,
                       (std::string("depth range dynamic viewport draws ") +
                        what)
                           .c_str());
            } else {
                EXPECT(c0 == 0,
                       (std::string("depth range invalid dynamic viewport "
                                    "rejected ") +
                        what)
                           .c_str());
            }
            vkUnmapMemory(d.device, color.memory);
            vkDestroyPipeline(d.device, p, nullptr);
        }
        if (vb) vkDestroyBuffer(d.device, vb, nullptr);
        if (vbm) vkFreeMemory(d.device, vbm, nullptr);
        destroy_target(d.device, &color);
    };
    run_viewport_draw(on, false, true, true, "viewport+scissor ext on");
    run_viewport_draw(on, true, true, true, "viewport-with-count ext on");
    run_viewport_draw(off, false, false, false, "viewport ext off");
    run_viewport_draw(off, true, false, false, "viewport-with-count ext off");

    // Dynamic depth bounds execution with D24S8.
    auto run_bounds_draw = [&](TempDev& d, bool on_ext,
                               const char* what) {
        Target color{}, depth{};
        EXPECT(make_target(d.device, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT, &color) &&
                   make_target(d.device, VK_FORMAT_D24_UNORM_S8_UINT,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT, &depth),
               "depth range bounds targets created");
        VkDeviceMemory vbm = VK_NULL_HANDLE;
        VkBuffer vb = make_vb(d.device, &vbm);
        fill_vb(d.device, vbm, 0.5f);
        VkResult pr = VK_SUCCESS;
        VkPipeline p = create_pipe(d.device, vp_ok, dyn_bounds, false,
                                   VK_FORMAT_D24_UNORM_S8_UINT, true, 0, 1,
                                   &pr);
        EXPECT(pr == VK_SUCCESS && p != VK_NULL_HANDLE,
               "depth range dynamic bounds pipeline");
        if (p) {
            begin_cb(d);
            VkRenderingAttachmentInfo ca{};
            ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            ca.imageView = color.view;
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            ca.clearValue.color.float32[3] = 1.0f;
            VkRenderingAttachmentInfo da{};
            da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            da.imageView = depth.view;
            da.imageLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.clearValue.depthStencil.depth = 1.0f;
            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = {{0, 0}, {8, 8}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            ri.pDepthAttachment = &da;
            vkCmdBeginRendering(d.cb, &ri);
            vkCmdBindPipeline(d.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(d.cb, 0, 1, &vb, &off);
            if (on_ext) {
                vkCmdSetDepthBounds(d.cb, -1.0f, 2.0f); // out-of-range valid
                vkCmdSetDepthBounds(d.cb, 0.9f, 0.1f);  // rejected, ignored
            } else {
                vkCmdSetDepthBounds(d.cb, -1.0f, 2.0f); // rejected, ignored
            }
            vkCmdDraw(d.cb, 3, 1, 0, 0);
            vkCmdEndRendering(d.cb);
            EXPECT(end_submit(d) == VK_SUCCESS,
                   (std::string("depth range bounds submit ") + what).c_str());
            void* cm = nullptr;
            vkMapMemory(d.device, color.memory, 0, VK_WHOLE_SIZE, 0, &cm);
            const uint8_t* px = static_cast<const uint8_t*>(cm) +
                                (4u * 8u + 4u) * 4u;
            EXPECT(on_ext ? px[0] == 255 : px[0] == 0,
                   (std::string("depth range dynamic bounds ") + what +
                    (on_ext ? " passes" : " rejects out-of-range"))
                       .c_str());
            vkUnmapMemory(d.device, color.memory);
            vkDestroyPipeline(d.device, p, nullptr);
        }
        if (vb) vkDestroyBuffer(d.device, vb, nullptr);
        if (vbm) vkFreeMemory(d.device, vbm, nullptr);
        destroy_target(d.device, &color);
        destroy_target(d.device, &depth);
    };
    run_bounds_draw(on, true, "ext on");
    run_bounds_draw(off, false, "ext off");

    // Clear depth validation/gating: fixed-point clamps out-of-range values
    // when enabled; extension-off values must be in [0,1]; floating-point
    // out-of-exact-range clears are rejected loudly by the bounded path.
    auto read_clear_word = [&](VkDevice dev, VkDeviceMemory mem,
                               uint32_t* out) {
        void* p = nullptr;
        vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &p);
        std::memcpy(out, p, sizeof(uint32_t));
        vkUnmapMemory(dev, mem);
    };
    auto clear_depth_test = [&](TempDev& d, VkFormat fmt, bool on_ext) {
        Target img{};
        EXPECT(make_target(d.device, fmt,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                           VK_IMAGE_ASPECT_DEPTH_BIT, &img),
               "depth range clear target created");
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        VkClearDepthStencilValue half{0.5f, 0};
        VkClearDepthStencilValue over{2.0f, 0};
        begin_cb(d);
        vkCmdClearDepthStencilImage(d.cb, img.image, VK_IMAGE_LAYOUT_GENERAL,
                                    &half, 1, &range);
        vkCmdClearDepthStencilImage(d.cb, img.image, VK_IMAGE_LAYOUT_GENERAL,
                                    &over, 1, &range);
        EXPECT(end_submit(d) == VK_SUCCESS, "depth range clear submits");
        uint32_t w = 0;
        read_clear_word(d.device, img.memory, &w);
        const bool is_float = fmt == VK_FORMAT_D32_SFLOAT;
        if (is_float) {
            float f = 0.0f;
            std::memcpy(&f, &w, 4);
            if (on_ext) {
                EXPECT(std::fabs(f - 0.5f) < 1e-6f,
                       "out-of-range D32 clear rejected without clobber");
            } else {
                EXPECT(std::fabs(f - 0.5f) < 1e-6f,
                       "out-of-range extension-off D32 clear rejected");
            }
        } else if (on_ext) {
            EXPECT((w & 0xFFFFFFu) == 0xFFFFFFu,
                   "out-of-range fixed-point clear clamps to 1.0");
        } else {
            EXPECT((w & 0xFFFFFFu) == 0x800000u,
                   "out-of-range extension-off fixed-point clear rejected");
        }
        destroy_target(d.device, &img);
    };
    clear_depth_test(on, VK_FORMAT_D24_UNORM_S8_UINT, true);
    clear_depth_test(off, VK_FORMAT_D24_UNORM_S8_UINT, false);
    clear_depth_test(on, VK_FORMAT_D32_SFLOAT, true);

    // Out-of-[0,1] viewport depth range with D32_SFLOAT is rejected loudly at
    // draw execution (fixed-point depth attachments are the supported subset).
    {
        Target color{}, depth{};
        make_target(on.device, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT, &color);
        make_target(on.device, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                    VK_IMAGE_ASPECT_DEPTH_BIT, &depth);
        VkDeviceMemory vbm = VK_NULL_HANDLE;
        VkBuffer vb = make_vb(on.device, &vbm);
        fill_vb(on.device, vbm, 0.5f);
        VkResult pr = VK_SUCCESS;
        VkPipeline p = create_pipe(on.device, vp_max_out, {}, false,
                                   VK_FORMAT_D32_SFLOAT, false, 0, 1, &pr);
        EXPECT(pr == VK_SUCCESS && p != VK_NULL_HANDLE,
               "dynamically-rendered D32 out-of-range viewport pipeline "
               "creation accepted after validation");
        if (p) {
            begin_cb(on);
            VkRenderingAttachmentInfo ca{};
            ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            ca.imageView = color.view;
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            ca.clearValue.color.float32[3] = 1.0f;
            VkRenderingAttachmentInfo da{};
            da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            da.imageView = depth.view;
            da.imageLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.clearValue.depthStencil.depth = 1.0f;
            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = {{0, 0}, {8, 8}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            ri.pDepthAttachment = &da;
            vkCmdBeginRendering(on.cb, &ri);
            vkCmdBindPipeline(on.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(on.cb, 0, 1, &vb, &off);
            vkCmdDraw(on.cb, 3, 1, 0, 0);
            vkCmdEndRendering(on.cb);
            EXPECT(end_submit(on) != VK_SUCCESS,
                   "out-of-[0,1] viewport depth with D32 depth rejected "
                   "loudly on bounded 24-bit path");
            vkDestroyPipeline(on.device, p, nullptr);
        }
        if (vb) vkDestroyBuffer(on.device, vb, nullptr);
        if (vbm) vkFreeMemory(on.device, vbm, nullptr);
        destroy_target(on.device, &color);
        destroy_target(on.device, &depth);
    }

    destroy_dev(&off);
    destroy_dev(&on);
    return g_failures == failures_before;
}


bool test_depth_clamp_zero_one(Ctx& ctx) {
    const int failures_before = g_failures;
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        uint32_t ext_count = 0, khr_count = 0;
        bool ext_v1 = false, khr_v1 = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_depth_clamp_zero_one") == 0) {
                ++ext_count;
                ext_v1 = e.specVersion == 1;
            }
            if (std::strcmp(e.extensionName,
                            "VK_KHR_depth_clamp_zero_one") == 0) {
                ++khr_count;
                khr_v1 = e.specVersion == 1;
            }
        }
        EXPECT(ext_count == 1 && ext_v1,
               "VK_EXT_depth_clamp_zero_one advertised once at spec version 1");
        EXPECT(khr_count == 1 && khr_v1,
               "VK_KHR_depth_clamp_zero_one alias advertised once at spec "
               "version 1");
    }
    {
        VkPhysicalDeviceDepthClampZeroOneFeaturesEXT q{};
        q.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &q;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(q.depthClampZeroOne == VK_TRUE,
               "depthClampZeroOne feature queried true");
    }
    struct TempDev {
        VkDevice device = VK_NULL_HANDLE;
        VkQueue queue = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cb = VK_NULL_HANDLE;
    };
    auto make_dev = [&](bool enable_dczo, bool enable_unrestricted,
                        bool enable_dclip, TempDev* out,
                        bool enable_dcc = false,
                        bool enable_dcc_ext = false) -> VkResult {
        *out = TempDev{};
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        VkPhysicalDeviceDepthClampZeroOneFeaturesEXT dczo{};
        dczo.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
        dczo.depthClampZeroOne = enable_dczo ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceDepthClipEnableFeaturesEXT dce{};
        dce.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
        dce.depthClipEnable = enable_dclip ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceDepthClampControlFeaturesEXT dcc{};
        dcc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT;
        dcc.depthClampControl = enable_dcc ? VK_TRUE : VK_FALSE;
        void* head = nullptr;
        if (enable_dclip) {
            dce.pNext = nullptr;
            head = &dce;
        }
        if (enable_dczo) {
            dczo.pNext = head;
            head = &dczo;
        }
        if (enable_dcc) {
            dcc.pNext = head;
            head = &dcc;
            f2.features.depthClamp = VK_TRUE;
        }
        if (enable_dcc_ext) f2.features.depthClamp = VK_TRUE;
        void* pnext = nullptr;
        if (head || f2.features.depthClamp) {
            f2.pNext = head;
            pnext = &f2;
        }
        std::vector<const char*> exts;
        if (enable_dczo) exts.push_back("VK_EXT_depth_clamp_zero_one");
        if (enable_unrestricted)
            exts.push_back("VK_EXT_depth_range_unrestricted");
        if (enable_dclip) exts.push_back("VK_EXT_depth_clip_enable");
        if (enable_dcc || enable_dcc_ext)
            exts.push_back("VK_EXT_depth_clamp_control");
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
        dci.pNext = pnext;
        VkResult r = vkCreateDevice(ctx.phys, &dci, nullptr, &out->device);
        if (r != VK_SUCCESS) return r;
        vkGetDeviceQueue(out->device, 0, 0, &out->queue);
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = 0;
        r = vkCreateCommandPool(out->device, &pci, nullptr, &out->pool);
        if (r != VK_SUCCESS) return r;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = out->pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        return vkAllocateCommandBuffers(out->device, &ai, &out->cb);
    };
    auto destroy_dev = [&](TempDev* d) {
        if (d->pool) vkDestroyCommandPool(d->device, d->pool, nullptr);
        if (d->device) vkDestroyDevice(d->device, nullptr);
        *d = TempDev{};
    };
    struct Target {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        size_t bytes = 0;
    };
    auto make_target = [&](VkDevice dev, VkFormat fmt,
                           VkImageUsageFlags usage, VkImageAspectFlags aspect,
                           Target* out) -> bool {
        *out = Target{};
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(dev, &ii, nullptr, &out->image) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(dev, &mai, nullptr, &out->memory) !=
                VK_SUCCESS ||
            vkBindImageMemory(dev, out->image, out->memory, 0) != VK_SUCCESS)
            return false;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = out->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {aspect, 0, 1, 0, 1};
        if (vkCreateImageView(dev, &vi, nullptr, &out->view) != VK_SUCCESS)
            return false;
        out->bytes = static_cast<size_t>(req.size);
        return true;
    };
    auto destroy_target = [&](VkDevice dev, Target* t) {
        if (t->view) vkDestroyImageView(dev, t->view, nullptr);
        if (t->image) vkDestroyImage(dev, t->image, nullptr);
        if (t->memory) vkFreeMemory(dev, t->memory, nullptr);
        *t = Target{};
    };
    auto make_pipe = [&](VkDevice dev, VkFormat dfmt, bool depth_clamp,
                         bool depth_clip_state, bool depth_clip_enable,
                         bool bias_enable, VkViewport vp,
                         VkResult* out_res,
                         const VkPipelineViewportDepthClampControlCreateInfoEXT*
                             dcc = nullptr,
                         const std::vector<VkDynamicState>* dyn = nullptr)
        -> VkPipeline {
        if (out_res) *out_res = VK_ERROR_INITIALIZATION_FAILED;
        const std::vector<uint8_t> vs_blob = read_file(
            std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
        const std::vector<uint8_t> fs_blob = read_file(
            std::string(AURORA_SPV_DIR) + "/depth_tri.frag.spv");
        if (vs_blob.empty() || fs_blob.empty()) return VK_NULL_HANDLE;
        VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = vs_blob.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(vs_blob.data());
        if (vkCreateShaderModule(dev, &smi, nullptr, &vs) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        smi.codeSize = fs_blob.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(fs_blob.data());
        if (vkCreateShaderModule(dev, &smi, nullptr, &fs) != VK_SUCCESS) {
            vkDestroyShaderModule(dev, vs, nullptr);
            return VK_NULL_HANDLE;
        }
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        if (vkCreatePipelineLayout(dev, &pli, nullptr, &layout) !=
            VK_SUCCESS) {
            vkDestroyShaderModule(dev, vs, nullptr);
            vkDestroyShaderModule(dev, fs, nullptr);
            return VK_NULL_HANDLE;
        }
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";
        VkVertexInputBindingDescription bind{
            0, 6u * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attrs[2] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 3u * sizeof(float)}};
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &bind;
        vis.vertexAttributeDescriptionCount = 2;
        vis.pVertexAttributeDescriptions = attrs;
        VkPipelineInputAssemblyStateCreateInfo ias{};
        ias.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkRect2D sc{{0, 0}, {8, 8}};
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.pNext = dcc;
        vps.viewportCount = 1;
        vps.pViewports = &vp;
        vps.scissorCount = 1;
        vps.pScissors = &sc;
        VkPipelineDynamicStateCreateInfo dsi{};
        dsi.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        if (dyn && !dyn->empty()) {
            dsi.dynamicStateCount = static_cast<uint32_t>(dyn->size());
            dsi.pDynamicStates = dyn->data();
        }
        VkPipelineRasterizationDepthClipStateCreateInfoEXT dcs{};
        dcs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT;
        dcs.depthClipEnable = depth_clip_enable ? VK_TRUE : VK_FALSE;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.pNext = depth_clip_state ? &dcs : nullptr;
        rs.depthClampEnable = depth_clamp ? VK_TRUE : VK_FALSE;
        rs.depthBiasEnable = bias_enable ? VK_TRUE : VK_FALSE;
        rs.depthBiasConstantFactor = bias_enable ? 1.0f : 0.0f;
        rs.depthBiasSlopeFactor = 0.0f;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType =
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType =
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbs.attachmentCount = 1;
        cbs.pAttachments = &cba;
        VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo pri{};
        pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        pri.colorAttachmentCount = 1;
        pri.pColorAttachmentFormats = &cfmt;
        pri.depthAttachmentFormat = dfmt;
        if (dfmt == VK_FORMAT_D24_UNORM_S8_UINT ||
            dfmt == VK_FORMAT_D32_SFLOAT_S8_UINT)
            pri.stencilAttachmentFormat = dfmt;
        VkGraphicsPipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.pNext = &pri;
        ci.stageCount = 2;
        ci.pStages = stages;
        ci.pVertexInputState = &vis;
        ci.pInputAssemblyState = &ias;
        ci.pViewportState = &vps;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds;
        ci.pColorBlendState = &cbs;
        ci.pDynamicState = (dyn && !dyn->empty()) ? &dsi : nullptr;
        ci.layout = layout;
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci,
                                               nullptr, &p);
        if (out_res) *out_res = r;
        vkDestroyShaderModule(dev, vs, nullptr);
        vkDestroyShaderModule(dev, fs, nullptr);
        vkDestroyPipelineLayout(dev, layout, nullptr);
        if (r != VK_SUCCESS && p) {
            vkDestroyPipeline(dev, p, nullptr);
            p = VK_NULL_HANDLE;
        }
        return p;
    };
    auto run_draw = [&](TempDev& d, VkFormat dfmt, bool depth_clamp,
                        bool depth_clip_state, bool depth_clip_enable,
                        bool bias_enable, VkViewport vp, bool expect_ok,
                        float z, float expect_depth, const char* what,
                        const VkPipelineViewportDepthClampControlCreateInfoEXT*
                            dcc = nullptr,
                        const std::vector<VkDynamicState>* dyn = nullptr,
                        int dyn_cmd_mode = -1,
                        const VkDepthClampRangeEXT* dyn_range = nullptr) {
        Target color{}, depth{};
        EXPECT(make_target(d.device, VK_FORMAT_R8G8B8A8_UNORM,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT, &color) &&
                   make_target(d.device, dfmt,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT, &depth),
               (std::string("depth clamp zero one targets ") + what).c_str());
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 3u * 6u * sizeof(float);
        bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer vb = VK_NULL_HANDLE;
        VkDeviceMemory vbm = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBuffer(d.device, &bci, nullptr, &vb));
        VkMemoryRequirements breq{};
        vkGetBufferMemoryRequirements(d.device, vb, &breq);
        VkMemoryAllocateInfo bmai{};
        bmai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        bmai.allocationSize = breq.size;
        bmai.memoryTypeIndex = 0;
        VK_CHECK(vkAllocateMemory(d.device, &bmai, nullptr, &vbm));
        VK_CHECK(vkBindBufferMemory(d.device, vb, vbm, 0));
        void* vmap = nullptr;
        VK_CHECK(vkMapMemory(d.device, vbm, 0, VK_WHOLE_SIZE, 0, &vmap));
        const float v[18] = {-0.8f, -0.8f, z, 1, 0, 0,
                             0.8f,  -0.8f, z, 1, 0, 0,
                             0.0f,  0.8f,  z, 1, 0, 0};
        std::memcpy(vmap, v, sizeof v);
        vkUnmapMemory(d.device, vbm);
        VkResult pr = VK_SUCCESS;
        VkPipeline p = make_pipe(d.device, dfmt, depth_clamp,
                                 depth_clip_state, depth_clip_enable,
                                 bias_enable, vp, &pr, dcc, dyn);
        EXPECT(pr == VK_SUCCESS && p != VK_NULL_HANDLE,
               (std::string("depth clamp zero one pipeline ") + what).c_str());
        if (p) {
            vkResetCommandBuffer(d.cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(d.cb, &bi));
            if (dyn_cmd_mode >= 0) {
                vkCmdSetDepthClampRangeEXT(
                    d.cb, static_cast<VkDepthClampModeEXT>(dyn_cmd_mode),
                    dyn_range);
            }
            VkRenderingAttachmentInfo ca{};
            ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            ca.imageView = color.view;
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            ca.clearValue.color.float32[3] = 1.0f;
            VkRenderingAttachmentInfo da{};
            da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            da.imageView = depth.view;
            da.imageLayout =
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            da.clearValue.depthStencil.depth = 1.0f;
            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.renderArea = {{0, 0}, {8, 8}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            ri.pDepthAttachment = &da;
            vkCmdBeginRendering(d.cb, &ri);
            vkCmdBindPipeline(d.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(d.cb, 0, 1, &vb, &off);
            vkCmdDraw(d.cb, 3, 1, 0, 0);
            vkCmdEndRendering(d.cb);
            VkResult er = vkEndCommandBuffer(d.cb);
            VkResult sr = er;
            if (er == VK_SUCCESS) {
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &d.cb;
                sr = vkQueueSubmit(d.queue, 1, &si, VK_NULL_HANDLE);
                if (sr == VK_SUCCESS) sr = vkQueueWaitIdle(d.queue);
            }
            if (expect_ok) {
                EXPECT(sr == VK_SUCCESS,
                       (std::string("depth clamp zero one draw ") + what)
                           .c_str());
                if (sr == VK_SUCCESS) {
                    void* cm = nullptr;
                    vkMapMemory(d.device, color.memory, 0, VK_WHOLE_SIZE, 0,
                                &cm);
                    const uint8_t* px =
                        static_cast<const uint8_t*>(cm) +
                        (4u * 8u + 4u) * 4u;
                    EXPECT(px[0] == 255,
                           (std::string("depth clamp zero one colour ") +
                            what)
                               .c_str());
                    vkUnmapMemory(d.device, color.memory);
                    void* dm = nullptr;
                    vkMapMemory(d.device, depth.memory, 0, VK_WHOLE_SIZE, 0,
                                &dm);
                    const size_t off = (4u * 8u + 4u) * 4u;
                    double got = 0.0;
                    if (dfmt == VK_FORMAT_D32_SFLOAT ||
                        dfmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                        float f = 0.0f;
                        std::memcpy(&f,
                                    static_cast<const uint8_t*>(dm) + off,
                                    4);
                        got = f;
                    } else {
                        uint32_t w = 0;
                        std::memcpy(&w,
                                    static_cast<const uint8_t*>(dm) + off,
                                    4);
                        got = (w & 0xFFFFFFu) / 16777215.0;
                    }
                    EXPECT(std::fabs(got - expect_depth) < 2e-4,
                           (std::string("depth clamp zero one depth ") +
                            what)
                               .c_str());
                    vkUnmapMemory(d.device, depth.memory);
                }
            } else {
                EXPECT(sr != VK_SUCCESS,
                       (std::string("depth clamp zero one loud reject ") +
                        what)
                           .c_str());
            }
            vkDestroyPipeline(d.device, p, nullptr);
        }
        vkDestroyBuffer(d.device, vb, nullptr);
        vkFreeMemory(d.device, vbm, nullptr);
        destroy_target(d.device, &color);
        destroy_target(d.device, &depth);
    };
    const VkViewport vp_in{0, 0, 8, 8, 0, 1};
    const VkViewport vp_out{0, 0, 8, 8, -1, 2};
    // Feature-off + unrestricted + D32 keeps the pre-existing bounded path
    // (only the depth_clamp_zero_one "unchanged" combination is rejected).
    {
        TempDev d{};
        VK_CHECK(make_dev(false, true, false, &d));
        run_draw(d, VK_FORMAT_D32_SFLOAT, false, false, true, false, vp_in,
                 true, 0.5f, 0.5f, "feature-off d32+unrestricted");
        destroy_dev(&d);
    }
    // Feature-on fixed-point D24 + unrestricted (no bias) clamps to [0,1].
    {
        TempDev d{};
        VK_CHECK(make_dev(true, true, false, &d));
        run_draw(d, VK_FORMAT_D24_UNORM_S8_UINT, false, false, true, false,
                 vp_out, true, 0.8f, 1.0f,
                 "feature-on fixed+unrestricted clamp");
        destroy_dev(&d);
    }
    // Feature-on + float D32 + unrestricted is rejected loudly.
    {
        TempDev d{};
        VK_CHECK(make_dev(true, true, false, &d));
        run_draw(d, VK_FORMAT_D32_SFLOAT, false, false, true, false, vp_in,
                 false, 0.5f, 0.0f,
                 "feature-on float+unrestricted rejected");
        destroy_dev(&d);
    }
    // Feature-on + fixed-point + unrestricted + active depth bias rejects.
    {
        TempDev d{};
        VK_CHECK(make_dev(true, true, false, &d));
        run_draw(d, VK_FORMAT_D24_UNORM_S8_UINT, false, false, true, true,
                 vp_in, false, 0.5f, 0.0f,
                 "feature-on unrestricted+bias rejected");
        destroy_dev(&d);
    }
    // Feature-on + depthClipEnable=false with depthClampEnable=false rejects.
    {
        TempDev d{};
        VK_CHECK(make_dev(true, false, true, &d));
        run_draw(d, VK_FORMAT_D24_UNORM_S8_UINT, false, true, false, false,
                 vp_in, false, 0.5f, 0.0f,
                 "feature-on depth-clip-only rejected");
        destroy_dev(&d);
    }
    // ---- VK_EXT_depth_clamp_control metadata/feature/pipeline validation ---
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                             exts.data());
        uint32_t count = 0, khr_count = 0;
        bool spec1 = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_depth_clamp_control") == 0) {
                ++count;
                spec1 = e.specVersion == 1;
            }
            if (std::strcmp(e.extensionName,
                            "VK_KHR_depth_clamp_control") == 0)
                ++khr_count;
        }
        EXPECT(count == 1 && spec1 && khr_count == 0,
               "VK_EXT_depth_clamp_control advertised once at spec version 1 "
               "with no KHR alias");
        VkPhysicalDeviceDepthClampControlFeaturesEXT q{};
        q.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &q;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(q.depthClampControl == VK_TRUE,
               "depthClampControl feature queried true");
    }
    {
        // Extension gating for the pipeline struct and dynamic state.
        TempDev plain{};
        VK_CHECK(make_dev(false, false, false, &plain));
        const VkDepthClampRangeEXT urange{0.25f, 0.75f};
        VkPipelineViewportDepthClampControlCreateInfoEXT user{};
        user.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT;
        user.depthClampMode = VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT;
        user.pDepthClampRange = &urange;
        VkPipelineViewportDepthClampControlCreateInfoEXT view{};
        view.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT;
        view.depthClampMode = VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT;
        const std::vector<VkDynamicState> dyn = {
            VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT};
        VkResult rr = VK_SUCCESS;
        VkPipeline p = make_pipe(plain.device, VK_FORMAT_D24_UNORM_S8_UINT,
                                 true, false, true, false, vp_in, &rr,
                                 &view);
        EXPECT(rr == VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "depth clamp control pipeline struct requires extension");
        p = make_pipe(plain.device, VK_FORMAT_D24_UNORM_S8_UINT, true, false,
                      true, false, vp_in, &rr, nullptr, &dyn);
        EXPECT(rr == VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "depth clamp range dynamic state requires extension");
        destroy_dev(&plain);

        TempDev ext_only{};
        VK_CHECK(make_dev(false, false, false, &ext_only, false, true));
        p = make_pipe(ext_only.device, VK_FORMAT_D24_UNORM_S8_UINT, true,
                      false, true, false, vp_in, &rr, &view);
        EXPECT(rr == VK_SUCCESS && p != VK_NULL_HANDLE,
               "viewport-range mode accepted with extension and feature off");
        if (p) vkDestroyPipeline(ext_only.device, p, nullptr);
        p = make_pipe(ext_only.device, VK_FORMAT_D24_UNORM_S8_UINT, true,
                      false, true, false, vp_in, &rr, &user);
        EXPECT(rr == VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "user-defined mode requires depthClampControl feature");
        p = make_pipe(ext_only.device, VK_FORMAT_D24_UNORM_S8_UINT, true,
                      false, true, false, vp_in, &rr, nullptr, &dyn);
        EXPECT(rr == VK_ERROR_FEATURE_NOT_PRESENT &&
                   p == VK_NULL_HANDLE,
               "depth clamp range dynamic state requires feature");
        destroy_dev(&ext_only);
    }
    {
        TempDev d{};
        VK_CHECK(make_dev(false, false, false, &d, true, false));
        const VkViewport vp_in{0, 0, 8, 8, 0, 1};
        VkResult rr = VK_SUCCESS;
        auto try_pipe = [&](const VkDepthClampRangeEXT* range,
                            VkDepthClampModeEXT mode,
                            bool dyn_range,
                            VkResult want, const char* what) {
            VkPipelineViewportDepthClampControlCreateInfoEXT dcc{};
            dcc.sType =
                VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT;
            dcc.depthClampMode = mode;
            dcc.pDepthClampRange = range;
            std::vector<VkDynamicState> dyn = {
                VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT};
            VkPipeline p = make_pipe(
                d.device, VK_FORMAT_D24_UNORM_S8_UINT, true, false, true,
                false, vp_in, &rr, &dcc, dyn_range ? &dyn : nullptr);
            EXPECT(rr == want && ((rr == VK_SUCCESS) == (p != VK_NULL_HANDLE)),
                   what);
            if (p) vkDestroyPipeline(d.device, p, nullptr);
        };
        const VkDepthClampRangeEXT good{0.25f, 0.75f};
        const VkDepthClampRangeEXT inv{0.8f, 0.2f};
        const VkDepthClampRangeEXT below{-0.1f, 0.5f};
        const VkDepthClampRangeEXT above{0.5f, 1.1f};
        const VkDepthClampRangeEXT nanr{
            std::numeric_limits<float>::quiet_NaN(), 0.5f};
        try_pipe(nullptr, VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT, false,
                 VK_ERROR_INITIALIZATION_FAILED,
                 "user-defined static pipeline requires pDepthClampRange");
        try_pipe(&inv, VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT, false,
                 VK_ERROR_INITIALIZATION_FAILED,
                 "inverted depth clamp range rejected (VUID 00999)");
        try_pipe(&nanr, VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT, false,
                 VK_ERROR_INITIALIZATION_FAILED,
                 "NaN depth clamp range rejected");
        try_pipe(&below, VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT, false,
                 VK_ERROR_INITIALIZATION_FAILED,
                 "out-of-range min rejected without unrestricted (VUID "
                 "09648)");
        try_pipe(&above, VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT, false,
                 VK_ERROR_INITIALIZATION_FAILED,
                 "out-of-range max rejected without unrestricted (VUID "
                 "09649)");
        try_pipe(&good, VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT, false,
                 VK_SUCCESS, "valid static user-defined range accepted");
        try_pipe(nullptr, VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT, true,
                 VK_SUCCESS,
                 "dynamic range pipeline accepts null static range");
        try_pipe(&good, VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT, true,
                 VK_SUCCESS,
                 "dynamic range pipeline ignores static range");
        try_pipe(&good, static_cast<VkDepthClampModeEXT>(99), false,
                 VK_ERROR_INITIALIZATION_FAILED,
                 "invalid depthClampMode rejected");

        // Valid behavior on D24S8: static user, static viewport mode and
        // dynamic state override; legacy no-struct behavior is unchanged.
        VkPipelineViewportDepthClampControlCreateInfoEXT user{};
        user.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT;
        user.depthClampMode = VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT;
        user.pDepthClampRange = &good;
        VkPipelineViewportDepthClampControlCreateInfoEXT view{};
        view.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT;
        view.depthClampMode = VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT;
        run_draw(d, VK_FORMAT_D24_UNORM_S8_UINT, true, false, true, false,
                 vp_in, true, 1.5f, 0.75f, "dcc static user range clamps",
                 &user);
        run_draw(d, VK_FORMAT_D24_UNORM_S8_UINT, true, false, true, false,
                 vp_in, true, 1.5f, 1.0f, "dcc static viewport range clamps",
                 &view);
        run_draw(d, VK_FORMAT_D24_UNORM_S8_UINT, true, false, true, false,
                 vp_in, true, 1.5f, 1.0f,
                 "dcc feature device without struct preserves default");
        const std::vector<VkDynamicState> dyn = {
            VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT};
        run_draw(d, VK_FORMAT_D24_UNORM_S8_UINT, true, false, true, false,
                 vp_in, true, 1.5f, 0.75f,
                 "dcc dynamic state overrides static struct", &user, &dyn,
                 static_cast<int>(VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT),
                 &good);
        run_draw(d, VK_FORMAT_D24_UNORM_S8_UINT, true, false, true, false,
                 vp_in, true, 1.5f, 1.0f,
                 "dcc dynamic viewport mode clamps to viewport", &user, &dyn,
                 static_cast<int>(VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT),
                 nullptr);
        // Unsupported bounded combinations fail loudly at draw.
        const VkViewport vp_mid{0, 0, 8, 8, 0.2f, 0.8f};
        const VkDepthClampRangeEXT wide{0.1f, 0.9f};
        VkPipelineViewportDepthClampControlCreateInfoEXT wide_dcc = user;
        wide_dcc.pDepthClampRange = &wide;
        run_draw(d, VK_FORMAT_D24_UNORM_S8_UINT, true, false, true, false,
                 vp_mid, false, 0.5f, 0.0f,
                 "dcc range wider than viewport rejected loudly", &wide_dcc);
        destroy_dev(&d);
    }
    {
        TempDev d{};
        VK_CHECK(make_dev(false, true, false, &d, true, false));
        const VkViewport vp_in{0, 0, 8, 8, 0, 1};
        const VkDepthClampRangeEXT unrestricted_range{-0.5f, 1.5f};
        VkPipelineViewportDepthClampControlCreateInfoEXT dcc{};
        dcc.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT;
        dcc.depthClampMode = VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT;
        dcc.pDepthClampRange = &unrestricted_range;
        run_draw(d, VK_FORMAT_D24_UNORM_S8_UINT, true, false, true, false,
                 vp_in, false, 0.5f, 0.0f,
                 "dcc unrestricted out-of-[0,1] range rejected loudly",
                 &dcc);
        destroy_dev(&d);
    }
    return g_failures == failures_before;
}

bool test_shader_float_controls2(Ctx& ctx) {
    // Advertisement/feature metadata.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t fc2_count = 0;
    bool fc2_spec1 = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_KHR_shader_float_controls2") == 0) {
            ++fc2_count;
            fc2_spec1 = e.specVersion == 1;
        }
    }
    EXPECT(fc2_count == 1 && fc2_spec1,
           "VK_KHR_shader_float_controls2 advertised once at spec version 1");
    VkPhysicalDeviceShaderFloatControls2FeaturesKHR feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.shaderFloatControls2 == VK_TRUE,
           "shaderFloatControls2 feature queries true");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* both_ext[] = {"VK_KHR_shader_float_controls",
                              "VK_KHR_shader_float_controls2"};
    const char* only_fc2[] = {"VK_KHR_shader_float_controls2"};

    auto create_dev = [&](const char* const* exts_in, uint32_t ext_count,
                          const void* pnext, VkDevice* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = ext_count;
        dci.ppEnabledExtensionNames = exts_in;
        dci.pNext = const_cast<void*>(pnext);
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };

    // Direct/nested feature and extension dependency validation.
    {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT_RESULT(create_dev(both_ext, 2, nullptr, &d), VK_SUCCESS,
                      "float-controls2 extension-only device");
        if (d) vkDestroyDevice(d, nullptr);
        d = VK_NULL_HANDLE;
        EXPECT_RESULT(create_dev(only_fc2, 1, nullptr, &d),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "float-controls2 requires shader_float_controls");
        if (d) vkDestroyDevice(d, nullptr);
        feat.shaderFloatControls2 = VK_TRUE;
        d = VK_NULL_HANDLE;
        EXPECT_RESULT(create_dev(nullptr, 0, &feat, &d),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "shaderFloatControls2 feature requires extension");
        if (d) vkDestroyDevice(d, nullptr);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 ff{};
            ff.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            ff.pNext = &feat;
            d = VK_NULL_HANDLE;
            EXPECT_RESULT(create_dev(both_ext, 2,
                                     nested ? static_cast<const void*>(&ff)
                                            : static_cast<const void*>(&feat),
                                     &d),
                          VK_SUCCESS,
                          nested ? "nested extension+shaderFloatControls2 "
                                   "device accepted"
                                 : "direct extension+shaderFloatControls2 "
                                   "device accepted");
            if (d) vkDestroyDevice(d, nullptr);
        }
        feat.shaderFloatControls2 = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 ff{};
            ff.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            ff.pNext = &feat;
            d = VK_NULL_HANDLE;
            EXPECT_RESULT(create_dev(both_ext, 2,
                                     nested ? static_cast<const void*>(&ff)
                                            : static_cast<const void*>(&feat),
                                     &d),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "nested non-boolean shaderFloatControls2 "
                                   "rejected"
                                 : "direct non-boolean shaderFloatControls2 "
                                   "rejected");
            if (d) vkDestroyDevice(d, nullptr);
        }
        feat.shaderFloatControls2 = VK_TRUE;
    }

    auto create_pipeline = [&](VkDevice dev,
                               const std::vector<uint32_t>& spv,
                               VkPipeline* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv.size() * sizeof(uint32_t);
        smi.pCode = spv.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        VkResult r = vkCreateShaderModule(dev, &smi, nullptr, &mod);
        if (r != VK_SUCCESS) return r;
        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dli{};
        dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dli.bindingCount = 1;
        dli.pBindings = &binding;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        r = vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl);
        if (r != VK_SUCCESS) {
            vkDestroyShaderModule(dev, mod, nullptr);
            return r;
        }
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        r = vkCreatePipelineLayout(dev, &pli, nullptr, &layout);
        if (r == VK_SUCCESS) {
            VkComputePipelineCreateInfo cpi{};
            cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpi.stage.sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpi.stage.module = mod;
            cpi.stage.pName = "main";
            cpi.layout = layout;
            r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi,
                                         nullptr, out);
        }
        if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkDestroyShaderModule(dev, mod, nullptr);
        return r;
    };

    // Pipeline gating for full (capability) / extension-only modules and
    // invalid SPIR-V rejection on a properly configured device.
    {
        VkDevice full_dev = VK_NULL_HANDLE, ext_dev = VK_NULL_HANDLE,
                 plain_dev = VK_NULL_HANDLE;
        VK_CHECK(create_dev(both_ext, 2, &feat, &full_dev));
        VK_CHECK(create_dev(both_ext, 2, nullptr, &ext_dev));
        VK_CHECK(create_dev(nullptr, 0, nullptr, &plain_dev));
        const std::vector<uint8_t> full_blob =
            aurora_spirv13_test::shader_float_controls2_module();
        const std::vector<uint8_t> ext_blob =
            aurora_spirv13_test::shader_float_controls2_module(
                false, true, false, false);
        std::vector<uint32_t> full_spv(full_blob.size() / 4),
            ext_spv(ext_blob.size() / 4);
        std::memcpy(full_spv.data(), full_blob.data(), full_blob.size());
        std::memcpy(ext_spv.data(), ext_blob.data(), ext_blob.size());
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT_RESULT(create_pipeline(full_dev, full_spv, &p), VK_SUCCESS,
                      "float-controls2 pipeline accepted");
        if (p) vkDestroyPipeline(full_dev, p, nullptr);
        p = VK_NULL_HANDLE;
        EXPECT_RESULT(create_pipeline(ext_dev, full_spv, &p),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "float-controls2 pipeline requires feature");
        EXPECT(p == VK_NULL_HANDLE, "failed pipeline handle stays null");
        p = VK_NULL_HANDLE;
        EXPECT_RESULT(create_pipeline(plain_dev, full_spv, &p),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "float-controls2 pipeline requires extension");
        p = VK_NULL_HANDLE;
        EXPECT_RESULT(create_pipeline(ext_dev, ext_spv, &p), VK_SUCCESS,
                      "extension-only shader accepted without feature");
        if (p) vkDestroyPipeline(ext_dev, p, nullptr);
        p = VK_NULL_HANDLE;
        EXPECT_RESULT(create_pipeline(plain_dev, ext_spv, &p),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "extension-only shader requires extension enabled");
        {
            aurora_spirv13_test::FloatControls2ProbeOptions o;
            o.default_target = 1;  // invalid vector target
            const auto bad_blob =
                aurora_spirv13_test::shader_float_controls2_probe(o);
            std::vector<uint32_t> bad_spv(bad_blob.size() / 4);
            std::memcpy(bad_spv.data(), bad_blob.data(), bad_blob.size());
            p = VK_NULL_HANDLE;
            EXPECT_RESULT(create_pipeline(full_dev, bad_spv, &p),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "invalid FPFastMathDefault module rejected");
            EXPECT(p == VK_NULL_HANDLE, "invalid pipeline handle stays null");
        }
        {
            aurora_spirv13_test::FloatControls2ProbeOptions o;
            o.with_default_mode = false;
            o.with_decoration = true;
            o.decoration_mask = 0x40000u;  // missing Contract/Reassoc
            const auto bad_blob =
                aurora_spirv13_test::shader_float_controls2_probe(o);
            std::vector<uint32_t> bad_spv(bad_blob.size() / 4);
            std::memcpy(bad_spv.data(), bad_blob.data(), bad_blob.size());
            p = VK_NULL_HANDLE;
            EXPECT_RESULT(create_pipeline(full_dev, bad_spv, &p),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "invalid FPFastMathMode mask rejected");
        }
        if (plain_dev) vkDestroyDevice(plain_dev, nullptr);
        if (ext_dev) vkDestroyDevice(ext_dev, nullptr);
        if (full_dev) vkDestroyDevice(full_dev, nullptr);
    }
    return g_failures == 0;
}

}  // namespace

bool test_discard_rectangles(Ctx& ctx) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, exts.data());
    bool spec2 = false;
    uint32_t count = 0;
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName,
                        "VK_EXT_discard_rectangles") == 0) {
            ++count;
            spec2 = e.specVersion == 2;
        }
    EXPECT(count == 1 && spec2,
           "VK_EXT_discard_rectangles advertised once at spec version 2");
    VkPhysicalDeviceDiscardRectanglePropertiesEXT dp{};
    dp.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &dp;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(dp.maxDiscardRectangles == 4,
           "maxDiscardRectangles reports the bounded limit 4");
    for (const char* cmd : {"vkCmdSetDiscardRectangleEXT",
                            "vkCmdSetDiscardRectangleEnableEXT",
                            "vkCmdSetDiscardRectangleModeEXT"})
        EXPECT(vkGetDeviceProcAddr(ctx.device, cmd) != nullptr,
               (std::string("discard command resolves: ") + cmd).c_str());

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = 0;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    EXPECT_RESULT(vkCreateCommandPool(ctx.device, &pci, nullptr, &pool),
                  VK_SUCCESS, "discard validation command pool");
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    EXPECT_RESULT(vkAllocateCommandBuffers(ctx.device, &ai, &cb), VK_SUCCESS,
                  "discard validation command buffer");
    if (cb) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        EXPECT_RESULT(vkBeginCommandBuffer(cb, &bi), VK_SUCCESS,
                      "discard validation begin");
        const VkRect2D good{{1, 1}, {2, 2}};
        const VkRect2D rects4[4] = {
            {{0, 0}, {1, 1}}, {{0, 0}, {1, 1}},
            {{0, 0}, {1, 1}}, {{0, 0}, {1, 1}}};
        vkCmdSetDiscardRectangleEXT(cb, 0, 1, &good);
        vkCmdSetDiscardRectangleEXT(cb, 0, 4, rects4);  // valid all slots
        vkCmdSetDiscardRectangleEXT(cb, 3, 2, &good);  // sum > max
        vkCmdSetDiscardRectangleEXT(cb, 0, 0, &good);  // arraylength
        vkCmdSetDiscardRectangleEXT(cb, 0, 1, nullptr);
        const VkRect2D neg{{-1, 0}, {2, 2}};
        vkCmdSetDiscardRectangleEXT(cb, 0, 1, &neg);
        const VkRect2D negy{{0, -1}, {2, 2}};
        vkCmdSetDiscardRectangleEXT(cb, 0, 1, &negy);
        const VkRect2D ovx{
            {1, 0},
            {static_cast<uint32_t>(std::numeric_limits<int32_t>::max()),
             2}};
        vkCmdSetDiscardRectangleEXT(cb, 0, 1, &ovx);
        const VkRect2D ovy{
            {0, std::numeric_limits<int32_t>::max()}, {2, 1}};
        vkCmdSetDiscardRectangleEXT(cb, 0, 1, &ovy);
        const VkRect2D zero_area{{0, 0}, {0, 0}};
        vkCmdSetDiscardRectangleEXT(cb, 0, 1, &zero_area);  // valid
        vkCmdSetDiscardRectangleEnableEXT(cb, VK_TRUE);
        vkCmdSetDiscardRectangleEnableEXT(cb, static_cast<VkBool32>(2));
        vkCmdSetDiscardRectangleEnableEXT(cb, VK_FALSE);
        vkCmdSetDiscardRectangleModeEXT(
            cb, VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT);
        vkCmdSetDiscardRectangleModeEXT(
            cb, VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT);
        vkCmdSetDiscardRectangleModeEXT(
            cb, static_cast<VkDiscardRectangleModeEXT>(9));
        EXPECT_RESULT(vkEndCommandBuffer(cb), VK_SUCCESS,
                      "discard validation end");
        EXPECT_RESULT(vkResetCommandBuffer(cb, 0), VK_SUCCESS,
                      "discard validation reset");
        // After reset dynamic discard rectangle slots must be unset; the
        // draw-time loud rejection is exercised by test_dynamic_state_ext.
        EXPECT_RESULT(vkBeginCommandBuffer(cb, &bi), VK_SUCCESS,
                      "discard validation re-begin");
        vkCmdSetDiscardRectangleModeEXT(
            cb, VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT);
        vkCmdSetDiscardRectangleEnableEXT(cb, VK_FALSE);
        EXPECT_RESULT(vkEndCommandBuffer(cb), VK_SUCCESS,
                      "discard validation re-end");
        vkDestroyCommandPool(ctx.device, pool, nullptr);
    }
    std::printf("validation_matrix: VK_EXT_discard_rectangles command "
                "validation checked\n");
    return true;
}

bool test_maintenance5(Ctx& ctx) {
    const int failures_before = g_failures;
    // Feature and truthful properties.
    VkPhysicalDeviceMaintenance5FeaturesKHR m5{};
    m5.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &m5;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(m5.maintenance5 == VK_TRUE,
           "maintenance5 feature query reports true");
    VkPhysicalDeviceMaintenance5PropertiesKHR props{};
    props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &props;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(props.earlyFragmentMultisampleCoverageAfterSampleCounting ==
               VK_FALSE &&
           props.earlyFragmentSampleMaskTestBeforeSampleCounting == VK_FALSE &&
           props.depthStencilSwizzleOneSupport == VK_FALSE &&
           props.polygonModePointSize == VK_TRUE &&
           props.nonStrictSinglePixelWideLinesUseParallelogram == VK_FALSE &&
           props.nonStrictWideLinesUseParallelogram == VK_TRUE,
           "maintenance5 properties truthful");

    // Probe devices with/without extension and feature for feature gating.
    auto make_device = [&](bool with_ext, bool with_feature,
                           VkDevice* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceMaintenance5FeaturesKHR feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
        feat.maintenance5 = with_feature ? VK_TRUE : VK_FALSE;
        const char* ext[] = {"VK_KHR_maintenance5"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = with_ext ? 1u : 0u;
        dci.ppEnabledExtensionNames = with_ext ? ext : nullptr;
        dci.pNext = &feat;
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };

    // ---- vkGetRenderingAreaGranularityKHR ----
    {
        VkRenderingAreaInfoKHR rai{};
        rai.sType = VK_STRUCTURE_TYPE_RENDERING_AREA_INFO_KHR;
        const VkFormat colors[1] = {VK_FORMAT_R8G8B8A8_UNORM};
        rai.colorAttachmentCount = 1;
        rai.pColorAttachmentFormats = colors;
        rai.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
        VkExtent2D gran{7, 9};
        vkGetRenderingAreaGranularityKHR(ctx.device, &rai, &gran);
        EXPECT(gran.width == 1 && gran.height == 1,
               "rendering area granularity is 1x1");
        gran = {7, 9};
        rai.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        vkGetRenderingAreaGranularityKHR(ctx.device, &rai, &gran);
        EXPECT(gran.width == 0 && gran.height == 0,
               "bad VkRenderingAreaInfoKHR sType rejected");
        rai.sType = VK_STRUCTURE_TYPE_RENDERING_AREA_INFO_KHR;
        VkBaseInStructure bogus{};
        bogus.sType = static_cast<VkStructureType>(0x7fff0001);
        rai.pNext = &bogus;
        gran = {7, 9};
        vkGetRenderingAreaGranularityKHR(ctx.device, &rai, &gran);
        EXPECT(gran.width == 0 && gran.height == 0,
               "non-null VkRenderingAreaInfoKHR pNext rejected");
        rai.pNext = nullptr;
        rai.pColorAttachmentFormats = nullptr;
        gran = {7, 9};
        vkGetRenderingAreaGranularityKHR(ctx.device, &rai, &gran);
        EXPECT(gran.width == 0 && gran.height == 0,
               "null color formats with count rejected");
    }

    // ---- device/image subresource layout queries ----
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 2;
        ii.arrayLayers = 2;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &img));
        VkImageSubresource plain{VK_IMAGE_ASPECT_COLOR_BIT, 1, 1};
        VkSubresourceLayout legacy{};
        vkGetImageSubresourceLayout(ctx.device, img, &plain, &legacy);
        VkImageSubresource2KHR sr{};
        sr.sType = VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2_KHR;
        sr.imageSubresource = plain;
        VkSubresourceLayout2KHR dlayout{};
        dlayout.sType = VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_KHR;
        dlayout.subresourceLayout.offset = 0x11111111ull;
        VkDeviceImageSubresourceInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_SUBRESOURCE_INFO_KHR;
        info.pCreateInfo = &ii;
        info.pSubresource = &sr;
        vkGetDeviceImageSubresourceLayoutKHR(ctx.device, &info, &dlayout);
        EXPECT(dlayout.subresourceLayout.offset == legacy.offset &&
                   dlayout.subresourceLayout.size == legacy.size &&
                   dlayout.subresourceLayout.rowPitch == legacy.rowPitch &&
                   dlayout.subresourceLayout.arrayPitch == legacy.arrayPitch &&
                   dlayout.subresourceLayout.depthPitch == legacy.depthPitch,
               "device image layout query matches legacy layout");
        VkSubresourceLayout2KHR klayout{};
        klayout.sType = VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_KHR;
        vkGetImageSubresourceLayout2KHR(ctx.device, img, &sr, &klayout);
        EXPECT(klayout.subresourceLayout.offset == legacy.offset &&
                   klayout.subresourceLayout.size == legacy.size &&
                   klayout.subresourceLayout.rowPitch == legacy.rowPitch,
               "layout2 KHR matches legacy layout under maintenance5");
        auto expect_device_layout_reject = [&](const char* label) {
            VkSubresourceLayout2KHR l{};
            l.sType = VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_KHR;
            l.subresourceLayout.offset = 0x22222222ull;
            vkGetDeviceImageSubresourceLayoutKHR(ctx.device, &info, &l);
            EXPECT(l.subresourceLayout.offset == 0x22222222ull, label);
        };
        info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        expect_device_layout_reject("device layout bad info sType no write");
        info.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_SUBRESOURCE_INFO_KHR;
        VkBaseInStructure inb{};
        inb.sType = static_cast<VkStructureType>(0x7fff0002);
        info.pNext = &inb;
        expect_device_layout_reject("device layout non-null info pNext no write");
        info.pNext = nullptr;
        info.pCreateInfo = nullptr;
        expect_device_layout_reject("device layout null create info no write");
        info.pCreateInfo = &ii;
        VkImageSubresource2KHR bad_sr = sr;
        bad_sr.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        info.pSubresource = &bad_sr;
        expect_device_layout_reject("device layout bad subresource sType no write");
        bad_sr = sr;
        bad_sr.pNext = &inb;
        info.pSubresource = &bad_sr;
        expect_device_layout_reject("device layout non-null subresource pNext no write");
        bad_sr = sr;
        bad_sr.imageSubresource.aspectMask =
            VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT;
        info.pSubresource = &bad_sr;
        expect_device_layout_reject("device layout multiple aspects no write");
        bad_sr = sr;
        bad_sr.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        info.pSubresource = &bad_sr;
        expect_device_layout_reject("device layout wrong aspect no write");
        bad_sr = sr;
        bad_sr.imageSubresource.mipLevel = 2;
        info.pSubresource = &bad_sr;
        expect_device_layout_reject("device layout mip out of range no write");
        bad_sr = sr;
        bad_sr.imageSubresource.arrayLayer = 2;
        info.pSubresource = &bad_sr;
        expect_device_layout_reject("device layout layer out of range no write");
        info.pSubresource = &sr;
        VkImageCreateInfo bad_ci = ii;
        bad_ci.format = VK_FORMAT_UNDEFINED;
        info.pCreateInfo = &bad_ci;
        expect_device_layout_reject("device layout invalid create info no write");
        info.pCreateInfo = &ii;
        VkSubresourceLayout2KHR bad_l{};
        bad_l.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        bad_l.subresourceLayout.offset = 0x33333333ull;
        vkGetDeviceImageSubresourceLayoutKHR(ctx.device, &info, &bad_l);
        EXPECT(bad_l.subresourceLayout.offset == 0x33333333ull,
               "device layout bad output sType no write");
        vkDestroyImage(ctx.device, img, nullptr);
    }

    // ---- buffer usage flags2 / buffer-view subset ----
    {
        auto create_buffer = [&](VkDevice dev, const void* pnext,
                                 VkBuffer* out_buf, VkDeviceMemory* out_mem,
                                 VkResult* out_result) {
            *out_buf = VK_NULL_HANDLE;
            *out_mem = VK_NULL_HANDLE;
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.pNext = pnext;
            bi.size = 256;
            bi.usage = 0;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VkResult r = vkCreateBuffer(dev, &bi, nullptr, out_buf);
            *out_result = r;
            if (r != VK_SUCCESS || !*out_buf) return;
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(dev, *out_buf, &req);
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = 0;
            if (vkAllocateMemory(dev, &ai, nullptr, out_mem) != VK_SUCCESS)
                return;
            if (vkBindBufferMemory(dev, *out_buf, *out_mem, 0) != VK_SUCCESS) {
                vkDestroyBuffer(dev, *out_buf, nullptr);
                vkFreeMemory(dev, *out_mem, nullptr);
                *out_buf = VK_NULL_HANDLE;
                *out_mem = VK_NULL_HANDLE;
            }
        };
        VkBufferUsageFlags2CreateInfoKHR u2{};
        u2.sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
        u2.usage = VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT_KHR |
                   VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT_KHR |
                   VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT_KHR;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkResult br = VK_SUCCESS;
        create_buffer(ctx.device, &u2, &buf, &mem, &br);
        EXPECT_RESULT(br, VK_SUCCESS,
                      "usage2 buffer created with core usage zero ignored");
        if (buf) {
            VkBufferUsageFlags2CreateInfoKHR subset{};
            subset.sType =
                VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
            subset.usage = VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT_KHR;
            VkBufferViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
            vi.pNext = &subset;
            vi.buffer = buf;
            vi.format = VK_FORMAT_R32_SFLOAT;
            vi.offset = 0;
            vi.range = 64;
            VkBufferView view = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateBufferView(ctx.device, &vi, nullptr, &view),
                          VK_SUCCESS, "buffer-view uniform subset accepted");
            if (view) vkDestroyBufferView(ctx.device, view, nullptr);
            subset.usage = VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT_KHR |
                           VK_BUFFER_USAGE_2_TRANSFER_DST_BIT_KHR;
            view = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateBufferView(ctx.device, &vi, nullptr, &view),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "buffer-view usage beyond uniform/storage rejected");
            EXPECT(view == VK_NULL_HANDLE, "rejected view handle null");
            subset.usage = VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT_KHR;
            view = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateBufferView(ctx.device, &vi, nullptr, &view),
                          VK_SUCCESS, "buffer-view storage subset accepted");
            if (view) vkDestroyBufferView(ctx.device, view, nullptr);
            // Non-subset: create uniform-only buffer then request storage view.
            VkBufferUsageFlags2CreateInfoKHR only_u{};
            only_u.sType =
                VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
            only_u.usage =
                VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT_KHR;
            VkBuffer ubuf = VK_NULL_HANDLE;
            VkDeviceMemory umem = VK_NULL_HANDLE;
            VkResult ur = VK_SUCCESS;
            create_buffer(ctx.device, &only_u, &ubuf, &umem, &ur);
            EXPECT_RESULT(ur, VK_SUCCESS, "uniform-only usage2 buffer created");
            if (ubuf) {
                VkBufferUsageFlags2CreateInfoKHR non_sub{};
                non_sub.sType =
                    VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
                non_sub.usage =
                    VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT_KHR;
                VkBufferViewCreateInfo nvi = vi;
                nvi.pNext = &non_sub;
                nvi.buffer = ubuf;
                VkBufferView nview = VK_NULL_HANDLE;
                EXPECT_RESULT(
                    vkCreateBufferView(ctx.device, &nvi, nullptr, &nview),
                    VK_ERROR_FEATURE_NOT_PRESENT,
                    "buffer-view usage not subset of buffer usage rejected");
                vkDestroyBuffer(ctx.device, ubuf, nullptr);
                if (umem) vkFreeMemory(ctx.device, umem, nullptr);
            }
            VkBufferUsageFlags2CreateInfoKHR du2 = u2;
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.pNext = &u2;
            bi.size = 64;
            bi.usage = 0;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            u2.pNext = &du2;
            VkBuffer dup = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateBuffer(ctx.device, &bi, nullptr, &dup),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "duplicate usage2 struct rejected");
            u2.pNext = nullptr;
            u2.usage = 0;
            dup = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateBuffer(ctx.device, &bi, nullptr, &dup),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "zero usage2 rejected");
            u2.usage = 1ull << 40;
            dup = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateBuffer(ctx.device, &bi, nullptr, &dup),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "high usage2 bit rejected");
            VkBufferUsageFlags2CreateInfoKHR du2_view{};
            du2_view.sType =
                VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
            du2_view.usage = VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT_KHR;
            VkBufferUsageFlags2CreateInfoKHR u2_view{};
            u2_view.sType =
                VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
            u2_view.usage = VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT_KHR;
            u2_view.pNext = &du2_view;
            VkBufferViewCreateInfo dup_vi = vi;
            dup_vi.pNext = &u2_view;
            VkBufferView dup_view = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateBufferView(ctx.device, &dup_vi, nullptr,
                                             &dup_view),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "duplicate usage2 pNext on buffer view rejected");
            if (dup_view) vkDestroyBufferView(ctx.device, dup_view, nullptr);
            vkDestroyBuffer(ctx.device, buf, nullptr);
            if (mem) vkFreeMemory(ctx.device, mem, nullptr);
        }
        // Feature-off extension-only device rejects buffer-view subset; plain
        // device rejects the extension structure itself.
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT_RESULT(make_device(true, false, &ext_only), VK_SUCCESS,
                      "extension-only maintenance5 device created");
        if (ext_only) {
            VkBuffer ebuf = VK_NULL_HANDLE;
            VkDeviceMemory emem = VK_NULL_HANDLE;
            u2.usage = VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT_KHR;
            VkResult er = VK_SUCCESS;
            create_buffer(ext_only, &u2, &ebuf, &emem, &er);
            EXPECT_RESULT(er, VK_SUCCESS,
                          "extension-only usage2 buffer created");
            if (ebuf) {
                VkBufferViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
                vi.pNext = &u2;
                vi.buffer = ebuf;
                vi.format = VK_FORMAT_R32_SFLOAT;
                vi.range = VK_WHOLE_SIZE;
                VkBufferView v = VK_NULL_HANDLE;
                EXPECT_RESULT(vkCreateBufferView(ext_only, &vi, nullptr, &v),
                              VK_ERROR_FEATURE_NOT_PRESENT,
                              "feature-off buffer-view subset rejected");
                vkDestroyBuffer(ext_only, ebuf, nullptr);
                if (emem) vkFreeMemory(ext_only, emem, nullptr);
            }
            vkDestroyDevice(ext_only, nullptr);
        }
        VkDevice plain = VK_NULL_HANDLE;
        EXPECT_RESULT(make_device(false, false, &plain), VK_SUCCESS,
                      "plain probe device created");
        if (plain) {
            VkBuffer pb = VK_NULL_HANDLE;
            VkDeviceMemory pm = VK_NULL_HANDLE;
            VkResult pr = VK_SUCCESS;
            u2.usage = VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT_KHR;
            create_buffer(plain, &u2, &pb, &pm, &pr);
            EXPECT_RESULT(pr, VK_ERROR_FEATURE_NOT_PRESENT,
                          "usage2 struct requires maintenance5 extension");
            if (pb) vkDestroyBuffer(plain, pb, nullptr);
            if (pm) vkFreeMemory(plain, pm, nullptr);
            vkDestroyDevice(plain, nullptr);
        }
    }

    // ---- VK_REMAINING_ARRAY_LAYERS and cross-type copy execution ----
    {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = 0;
        VK_CHECK(vkCreateCommandPool(ctx.device, &pci, nullptr, &pool));
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(ctx.device, &cai, &cb));
        auto begin_cb = [&]() {
            vkResetCommandBuffer(cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            return vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS;
        };
        auto submit_cb = [&]() -> VkResult {
            VkResult r = vkEndCommandBuffer(cb);
            if (r != VK_SUCCESS) return r;
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
            if (r == VK_SUCCESS) r = vkQueueWaitIdle(ctx.queue);
            return r;
        };
        auto make_image = [&](VkImageType type, VkExtent3D extent,
                              uint32_t layers, VkImage* out_image,
                              VkDeviceMemory* out_mem) -> bool {
            *out_image = VK_NULL_HANDLE;
            *out_mem = VK_NULL_HANDLE;
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = type;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = extent;
            ii.mipLevels = 1;
            ii.arrayLayers = layers;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(ctx.device, &ii, nullptr, out_image) !=
                    VK_SUCCESS ||
                !*out_image)
                return false;
            VkMemoryRequirements req{};
            vkGetImageMemoryRequirements(ctx.device, *out_image, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = 0;
            if (vkAllocateMemory(ctx.device, &mai, nullptr, out_mem) !=
                    VK_SUCCESS ||
                vkBindImageMemory(ctx.device, *out_image, *out_mem, 0) !=
                    VK_SUCCESS)
                return false;
            return true;
        };
        auto make_buffer = [&](VkDeviceSize bytes, VkBufferUsageFlags usage,
                               VkBuffer* out_buf, VkDeviceMemory* out_mem,
                               void** out_map) -> bool {
            *out_buf = VK_NULL_HANDLE;
            *out_mem = VK_NULL_HANDLE;
            *out_map = nullptr;
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = bytes;
            bi.usage = usage;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vkCreateBuffer(ctx.device, &bi, nullptr, out_buf) !=
                    VK_SUCCESS ||
                !*out_buf)
                return false;
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(ctx.device, *out_buf, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = 0;
            if (vkAllocateMemory(ctx.device, &mai, nullptr, out_mem) !=
                    VK_SUCCESS ||
                vkBindBufferMemory(ctx.device, *out_buf, *out_mem, 0) !=
                    VK_SUCCESS)
                return false;
            if (vkMapMemory(ctx.device, *out_mem, 0, VK_WHOLE_SIZE, 0,
                            out_map) != VK_SUCCESS) {
                *out_map = nullptr;
                return false;
            }
            return true;
        };
        auto destroy_image = [&](VkImage image, VkDeviceMemory mem) {
            if (image) vkDestroyImage(ctx.device, image, nullptr);
            if (mem) vkFreeMemory(ctx.device, mem, nullptr);
        };
        auto destroy_buffer = [&](VkBuffer buf, VkDeviceMemory mem) {
            if (buf) vkDestroyBuffer(ctx.device, buf, nullptr);
            if (mem) vkFreeMemory(ctx.device, mem, nullptr);
        };

        // VK_REMAINING_ARRAY_LAYERS resolves to all remaining layers and
        // copies both array layers exactly.
        {
            VkImage src = VK_NULL_HANDLE, dst = VK_NULL_HANDLE;
            VkDeviceMemory src_mem = VK_NULL_HANDLE,
                          dst_mem = VK_NULL_HANDLE;
            VkBuffer in = VK_NULL_HANDLE, out = VK_NULL_HANDLE;
            VkDeviceMemory in_mem = VK_NULL_HANDLE,
                          out_mem = VK_NULL_HANDLE;
            void *in_map = nullptr, *out_map = nullptr;
            const bool created =
                make_image(VK_IMAGE_TYPE_2D, {2, 2, 1}, 2, &src, &src_mem) &&
                make_image(VK_IMAGE_TYPE_2D, {2, 2, 1}, 2, &dst, &dst_mem) &&
                make_buffer(32, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &in,
                            &in_mem, &in_map) &&
                make_buffer(32, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &out,
                            &out_mem, &out_map);
            EXPECT(created, "remaining-layer copy resources created");
            if (created && src && dst && in && out && in_map && out_map) {
                uint8_t pattern[32];
                for (size_t i = 0; i < sizeof pattern; ++i)
                    pattern[i] = static_cast<uint8_t>(0x30 + i);
                std::memcpy(in_map, pattern, sizeof pattern);
                std::memset(out_map, 0, sizeof pattern);
                if (begin_cb()) {
                    VkBufferImageCopy regions[2]{};
                    for (uint32_t l = 0; l < 2; ++l) {
                        regions[l].imageSubresource.aspectMask =
                            VK_IMAGE_ASPECT_COLOR_BIT;
                        regions[l].imageSubresource.mipLevel = 0;
                        regions[l].imageSubresource.baseArrayLayer = l;
                        regions[l].imageSubresource.layerCount = 1;
                        regions[l].imageExtent = {2, 2, 1};
                        regions[l].bufferOffset = l * 16u;
                    }
                    vkCmdCopyBufferToImage(cb, in, src,
                                           VK_IMAGE_LAYOUT_GENERAL, 2,
                                           regions);
                    VkImageCopy cp{};
                    cp.srcSubresource.aspectMask =
                        VK_IMAGE_ASPECT_COLOR_BIT;
                    cp.srcSubresource.mipLevel = 0;
                    cp.srcSubresource.baseArrayLayer = 0;
                    cp.srcSubresource.layerCount =
                        VK_REMAINING_ARRAY_LAYERS;
                    cp.dstSubresource = cp.srcSubresource;
                    cp.extent = {2, 2, 1};
                    vkCmdCopyImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, dst,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
                    vkCmdCopyImageToBuffer(cb, dst, VK_IMAGE_LAYOUT_GENERAL,
                                           out, 2, regions);
                    const VkResult sr = submit_cb();
                    EXPECT_RESULT(sr, VK_SUCCESS,
                                  "remaining-layer copy submit");
                    EXPECT(sr == VK_SUCCESS &&
                               std::memcmp(out_map, pattern,
                                           sizeof pattern) == 0,
                           "VK_REMAINING_ARRAY_LAYERS copies all layers "
                           "exactly");
                }
            }
            if (in_mem && in_map) vkUnmapMemory(ctx.device, in_mem);
            if (out_mem && out_map) vkUnmapMemory(ctx.device, out_mem);
            destroy_buffer(in, in_mem);
            destroy_buffer(out, out_mem);
            destroy_image(src, src_mem);
            destroy_image(dst, dst_mem);
        }

        // Cross-type 1D -> 2D copy treats the 1D image as a 2D height-1
        // image under the maintenance5 feature.
        {
            VkImage src = VK_NULL_HANDLE, dst = VK_NULL_HANDLE;
            VkDeviceMemory src_mem = VK_NULL_HANDLE,
                          dst_mem = VK_NULL_HANDLE;
            VkBuffer in = VK_NULL_HANDLE, out = VK_NULL_HANDLE;
            VkDeviceMemory in_mem = VK_NULL_HANDLE,
                          out_mem = VK_NULL_HANDLE;
            void *in_map = nullptr, *out_map = nullptr;
            const bool created =
                make_image(VK_IMAGE_TYPE_1D, {4, 1, 1}, 1, &src, &src_mem) &&
                make_image(VK_IMAGE_TYPE_2D, {4, 1, 1}, 1, &dst, &dst_mem) &&
                make_buffer(16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &in,
                            &in_mem, &in_map) &&
                make_buffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &out,
                            &out_mem, &out_map);
            EXPECT(created, "cross-type copy resources created");
            if (created && src && dst && in && out && in_map && out_map) {
                uint8_t pattern[16];
                for (size_t i = 0; i < sizeof pattern; ++i)
                    pattern[i] = static_cast<uint8_t>(0x80 + i);
                std::memcpy(in_map, pattern, sizeof pattern);
                std::memset(out_map, 0, sizeof pattern);
                if (begin_cb()) {
                    VkBufferImageCopy region{};
                    region.imageSubresource.aspectMask =
                        VK_IMAGE_ASPECT_COLOR_BIT;
                    region.imageSubresource.layerCount = 1;
                    region.imageExtent = {4, 1, 1};
                    vkCmdCopyBufferToImage(cb, in, src,
                                           VK_IMAGE_LAYOUT_GENERAL, 1,
                                           &region);
                    VkImageCopy cp{};
                    cp.srcSubresource.aspectMask =
                        VK_IMAGE_ASPECT_COLOR_BIT;
                    cp.srcSubresource.layerCount = 1;
                    cp.dstSubresource = cp.srcSubresource;
                    cp.extent = {4, 1, 1};
                    vkCmdCopyImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, dst,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
                    vkCmdCopyImageToBuffer(cb, dst, VK_IMAGE_LAYOUT_GENERAL,
                                           out, 1, &region);
                    const VkResult sr = submit_cb();
                    EXPECT_RESULT(sr, VK_SUCCESS,
                                  "1D-to-2D cross-type copy submit");
                    EXPECT(sr == VK_SUCCESS &&
                               std::memcmp(out_map, pattern,
                                           sizeof pattern) == 0,
                           "cross-type 1D/2D copy preserves pixels");
                }
            }
            if (in_mem && in_map) vkUnmapMemory(ctx.device, in_mem);
            if (out_mem && out_map) vkUnmapMemory(ctx.device, out_mem);
            destroy_buffer(in, in_mem);
            destroy_buffer(out, out_mem);
            destroy_image(src, src_mem);
            destroy_image(dst, dst_mem);
        }

        // Feature-off extension-only device rejects VK_REMAINING_ARRAY_LAYERS
        // during recording (the rejected command produces no copy bytes).
        {
            VkDevice ext_only = VK_NULL_HANDLE;
            EXPECT_RESULT(make_device(true, false, &ext_only), VK_SUCCESS,
                          "remaining-layer feature-off device created");
            if (ext_only) {
                VkImage fsrc = VK_NULL_HANDLE, fdst = VK_NULL_HANDLE;
                VkDeviceMemory fsrc_mem = VK_NULL_HANDLE,
                              fdst_mem = VK_NULL_HANDLE;
                VkCommandPool fpool = VK_NULL_HANDLE;
                VkCommandBuffer fcb = VK_NULL_HANDLE;
                VK_CHECK(vkCreateCommandPool(ext_only, &pci, nullptr,
                                             &fpool));
                VkCommandBufferAllocateInfo fcai = cai;
                fcai.commandPool = fpool;
                VK_CHECK(vkAllocateCommandBuffers(ext_only, &fcai, &fcb));
                auto make_fimage = [&](VkImage* out_image,
                                       VkDeviceMemory* out_mem) -> bool {
                    *out_image = VK_NULL_HANDLE;
                    *out_mem = VK_NULL_HANDLE;
                    VkImageCreateInfo ii{};
                    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                    ii.imageType = VK_IMAGE_TYPE_2D;
                    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
                    ii.extent = {2, 2, 1};
                    ii.mipLevels = 1;
                    ii.arrayLayers = 2;
                    ii.samples = VK_SAMPLE_COUNT_1_BIT;
                    ii.tiling = VK_IMAGE_TILING_LINEAR;
                    ii.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    if (vkCreateImage(ext_only, &ii, nullptr, out_image) !=
                            VK_SUCCESS ||
                        !*out_image)
                        return false;
                    VkMemoryRequirements req{};
                    vkGetImageMemoryRequirements(ext_only, *out_image, &req);
                    VkMemoryAllocateInfo mai{};
                    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    mai.allocationSize = req.size;
                    mai.memoryTypeIndex = 0;
                    return vkAllocateMemory(ext_only, &mai, nullptr,
                                            out_mem) == VK_SUCCESS &&
                           vkBindImageMemory(ext_only, *out_image, *out_mem,
                                             0) == VK_SUCCESS;
                };
                if (make_fimage(&fsrc, &fsrc_mem) &&
                    make_fimage(&fdst, &fdst_mem)) {
                    VkCommandBufferBeginInfo bi{};
                    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    VK_CHECK(vkBeginCommandBuffer(fcb, &bi));
                    VkImageCopy cp{};
                    cp.srcSubresource.aspectMask =
                        VK_IMAGE_ASPECT_COLOR_BIT;
                    cp.srcSubresource.layerCount =
                        VK_REMAINING_ARRAY_LAYERS;
                    cp.dstSubresource = cp.srcSubresource;
                    cp.extent = {2, 2, 1};
                    vkCmdCopyImage(fcb, fsrc, VK_IMAGE_LAYOUT_GENERAL, fdst,
                                   VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
                    EXPECT_RESULT(vkEndCommandBuffer(fcb), VK_SUCCESS,
                                  "feature-off remaining-layer recording "
                                  "does not corrupt command buffer");
                }
                if (fdst) vkDestroyImage(ext_only, fdst, nullptr);
                if (fsrc) vkDestroyImage(ext_only, fsrc, nullptr);
                if (fdst_mem) vkFreeMemory(ext_only, fdst_mem, nullptr);
                if (fsrc_mem) vkFreeMemory(ext_only, fsrc_mem, nullptr);
                if (fpool) vkDestroyCommandPool(ext_only, fpool, nullptr);
                vkDestroyDevice(ext_only, nullptr);
            }
        }

        if (pool) vkDestroyCommandPool(ctx.device, pool, nullptr);
    }

    // ---- vkCmdBindIndexBuffer2KHR validation/recording ----
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = 64;
        bi.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer ibuf = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &ibuf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, ibuf, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        VkDeviceMemory imem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &imem));
        VK_CHECK(vkBindBufferMemory(ctx.device, ibuf, imem, 0));
        bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        VkBuffer vbuf = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &vbuf));
        VkDeviceMemory vmem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &vmem));
        VK_CHECK(vkBindBufferMemory(ctx.device, vbuf, vmem, 0));
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = 0;
        VK_CHECK(vkCreateCommandPool(ctx.device, &pci, nullptr, &pool));
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(ctx.device, &cai, &cb));
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cb, &cbi));
        vkCmdBindIndexBuffer2KHR(cb, ibuf, 0, VK_WHOLE_SIZE,
                                 VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer2KHR(cb, ibuf, 2, 30, VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer2KHR(cb, ibuf, 0, 0, VK_INDEX_TYPE_UINT32);
        // Loud negatives must not crash or mutate to a valid binding.
        vkCmdBindIndexBuffer2KHR(cb, ibuf, 1, 30, VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer2KHR(cb, ibuf, 62, 4, VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer2KHR(cb, ibuf, 0, 3, VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer2KHR(cb, ibuf, 64, VK_WHOLE_SIZE,
                                 VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer2KHR(cb, vbuf, 0, VK_WHOLE_SIZE,
                                 VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer2KHR(cb, VK_NULL_HANDLE, 0, VK_WHOLE_SIZE,
                                 VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer2KHR(cb, ibuf, 0, VK_WHOLE_SIZE,
                                 VK_INDEX_TYPE_NONE_KHR);
        vkCmdBindIndexBuffer2KHR(cb, ibuf, 0, VK_WHOLE_SIZE,
                                 VK_INDEX_TYPE_UINT8_EXT);
        // vkCmdBindVertexBuffers2 pSizes/VK_WHOLE_SIZE validation.
        VkDeviceSize voff = 0;
        vkCmdBindVertexBuffers2(cb, 0, 1, &vbuf, &voff, nullptr, nullptr);
        VkDeviceSize psize = VK_WHOLE_SIZE;
        vkCmdBindVertexBuffers2(cb, 0, 1, &vbuf, &voff, &psize, nullptr);
        psize = 64;
        vkCmdBindVertexBuffers2(cb, 0, 1, &vbuf, &voff, &psize, nullptr);
        psize = 32;
        vkCmdBindVertexBuffers2(cb, 0, 1, &vbuf, &voff, &psize, nullptr);
        psize = 65;  // > buffer size
        vkCmdBindVertexBuffers2(cb, 0, 1, &vbuf, &voff, &psize, nullptr);
        VkDeviceSize too_far = 64;
        psize = 1;  // offset == buffer size (03357)
        vkCmdBindVertexBuffers2(cb, 0, 1, &vbuf, &too_far, &psize, nullptr);
        vkCmdBindVertexBuffers2(cb, 0, 0, nullptr, nullptr, &psize, nullptr);
        EXPECT_RESULT(vkEndCommandBuffer(cb), VK_SUCCESS,
                      "index buffer2 validation command buffer ends");
        vkDestroyCommandPool(ctx.device, pool, nullptr);
        vkDestroyBuffer(ctx.device, ibuf, nullptr);
        vkDestroyBuffer(ctx.device, vbuf, nullptr);
        vkFreeMemory(ctx.device, imem, nullptr);
        vkFreeMemory(ctx.device, vmem, nullptr);
    }

    // ---- pipeline create flags2 and chained VkShaderModuleCreateInfo ----
    {
        std::vector<uint32_t> spv;
        auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
            spv.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 |
                          op);
            spv.insert(spv.end(), args.begin(), args.end());
        };
        spv = {0x07230203u, 0x00010000u, 0u, 9u, 0u};
        ins(17, {1});                         // OpCapability Shader
        ins(14, {0, 1});                      // OpMemoryModel Logical GLSL450
        ins(15, {5, 4, 0x6e69616du});         // OpEntryPoint GLCompute main
        ins(16, {4, 17, 1, 1, 1});            // OpExecutionMode LocalSize 1 1 1
        ins(19, {1});                         // OpTypeVoid
        ins(33, {2, 1});                      // OpTypeFunction
        ins(54, {1, 4, 0, 2});                // OpFunction
        ins(248, {5});                        // OpLabel
        ins(253, {});                         // OpReturn
        ins(56, {});                          // OpFunctionEnd
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv.size() * sizeof(uint32_t);
        smi.pCode = spv.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &mod));
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkPipelineCreateFlags2CreateInfoKHR f2ci{};
        f2ci.sType =
            VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR;
        f2ci.flags = VK_PIPELINE_CREATE_2_ALLOW_DERIVATIVES_BIT_KHR;
        cpi.pNext = &f2ci;
        cpi.flags = VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &cpi, nullptr, &pipe),
                      VK_SUCCESS,
                      "flags2 replaces ignored core flags field");
        if (pipe) {
            vkDestroyPipeline(ctx.device, pipe, nullptr);
            pipe = VK_NULL_HANDLE;
        }
        f2ci.flags = VK_PIPELINE_CREATE_2_DISABLE_OPTIMIZATION_BIT_KHR;
        cpi.flags = 0;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &cpi, nullptr, &pipe),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported flags2 bit rejected");
        f2ci.flags = 1ull << 40;
        pipe = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &cpi, nullptr, &pipe),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "high flags2 bit rejected");
        f2ci.flags = 0;
        pipe = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &cpi, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "zero flags2 rejected");
        VkPipelineCreateFlags2CreateInfoKHR dup_f2 = f2ci;
        f2ci.flags = VK_PIPELINE_CREATE_2_ALLOW_DERIVATIVES_BIT_KHR;
        f2ci.pNext = &dup_f2;
        pipe = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &cpi, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate flags2 struct rejected");
        // Chained VkShaderModuleCreateInfo replaces the VkShaderModule handle.
        VkShaderModuleCreateInfo chained = smi;
        VkComputePipelineCreateInfo cpi2 = cpi;
        cpi2.pNext = nullptr;
        cpi2.flags = 0;
        cpi2.stage.module = VK_NULL_HANDLE;
        cpi2.stage.pNext = &chained;
        pipe = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &cpi2, nullptr, &pipe),
                      VK_SUCCESS,
                      "chained VkShaderModuleCreateInfo compute pipeline "
                      "created");
        if (pipe) {
            vkDestroyPipeline(ctx.device, pipe, nullptr);
            pipe = VK_NULL_HANDLE;
        }
        VkShaderModuleCreateInfo bad_code = smi;
        bad_code.codeSize = 4;
        uint32_t bad_magic = 0x12345678u;
        bad_code.pCode = &bad_magic;
        cpi2.stage.pNext = &bad_code;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &cpi2, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "invalid chained SPIR-V rejected");
        VkShaderModuleCreateInfo dup_sm = smi;
        chained.pNext = &dup_sm;
        cpi2.stage.pNext = &chained;
        pipe = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &cpi2, nullptr, &pipe),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate chained VkShaderModuleCreateInfo rejected");
        // Extension-only feature-off device rejects chained stage shader code.
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT_RESULT(make_device(true, false, &ext_only), VK_SUCCESS,
                      "probe extension-only device for chaining created");
        if (ext_only) {
            VkPipelineLayout pl2 = VK_NULL_HANDLE;
            VK_CHECK(vkCreatePipelineLayout(ext_only, &pli, nullptr, &pl2));
            chained.pNext = nullptr;
            cpi2.layout = pl2;
            cpi2.stage.module = VK_NULL_HANDLE;
            cpi2.stage.pNext = &chained;
            pipe = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateComputePipelines(ext_only, VK_NULL_HANDLE, 1,
                                                   &cpi2, nullptr, &pipe),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "chained shader module requires maintenance5 "
                          "feature");
            vkDestroyPipelineLayout(ext_only, pl2, nullptr);
            vkDestroyDevice(ext_only, nullptr);
        }
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyShaderModule(ctx.device, mod, nullptr);
    }

    std::printf("validation_matrix: VK_KHR_maintenance5 contract checked\n");
    return g_failures == failures_before;
}

int main() {
    Ctx ctx;
    if (!ctx.init()) return 1;
    bool ok = true;
    ok = test_device_and_queries(ctx) && ok;
    ok = test_buffer_image_sampler(ctx) && ok;
    ok = test_pipeline_barrier_queue_families(ctx) && ok;
    ok = test_layout_descriptors(ctx) && ok;
    ok = test_pipelines(ctx) && ok;
    ok = test_pipeline_properties(ctx) && ok;
    ok = test_subgroup_size_control(ctx) && ok;
    ok = test_pipeline_executable_properties(ctx) && ok;
    ok = test_compute_specialization(ctx) && ok;
    ok = test_bgra8_alias_rendering_and_transfers(ctx) && ok;
    ok = test_clear_raw_and_d16_aspects(ctx) && ok;
    ok = test_memory_priority(ctx) && ok;
    ok = test_map_memory2(ctx) && ok;
    ok = test_maintenance6(ctx) && ok;
    ok = test_maintenance7(ctx) && ok;
    ok = test_image_compression_control(ctx) && ok;
    ok = test_separate_stencil_usage(ctx) && ok;
    ok = test_depth_range_unrestricted(ctx) && ok;
    ok = test_depth_clamp_zero_one(ctx) && ok;
    ok = test_shader_float_controls2(ctx) && ok;
    ok = test_discard_rectangles(ctx) && ok;
    ok = test_maintenance5(ctx) && ok;
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD has no live objects");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_validation_matrix: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_validation_matrix: PASS\n");
    return 0;
}
