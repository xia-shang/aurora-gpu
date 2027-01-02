// Vulkan 1.1 information/metadata/limits/entry-point contract tests.
//
// Direct-linked ICD test covering:
//   * duplicate-free instance/device extension enumeration and 1.1 profile
//     filtering;
//   * extension dependency validation at vkCreateInstance/vkCreateDevice,
//     including promoted-extension dependencies satisfied by core versions;
//   * vkGetInstanceProcAddr / vkGetPhysicalDeviceProcAddr entry-point gating
//     for core names, global commands and promoted KHR/EXT aliases;
//   * spec-minimum physical-device limits and sample-count consistency;
//   * VkPhysicalDeviceFeatures2 / VkPhysicalDeviceProperties2 consistency
//     between the aggregate 1.1/1.2/1.3 structures and standalone queries;
//   * sparse-image-format-properties2 and enumeration count semantics.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT(cond, msg)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__,      \
                         __LINE__);                                         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define EXPECT_RESULT(expr, want, msg)                                      \
    do {                                                                    \
        VkResult r_ = (expr);                                               \
        if (r_ != (want)) {                                                 \
            std::fprintf(stderr, "FAIL: %s -> %d want %d (%s:%d)\n", #expr, \
                         static_cast<int>(r_), static_cast<int>(want),      \
                         __FILE__, __LINE__);                               \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define VK_CHECK(expr)                                                      \
    do {                                                                    \
        VkResult r_ = (expr);                                               \
        if (r_ != VK_SUCCESS) {                                             \
            std::fprintf(stderr, "FAIL: %s -> %d (%s:%d)\n", #expr,         \
                         static_cast<int>(r_), __FILE__, __LINE__);         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

bool has_ext(const std::vector<VkExtensionProperties>& exts,
             const char* name, uint32_t* version = nullptr) {
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) {
            if (version) *version = e.specVersion;
            return true;
        }
    }
    return false;
}

std::vector<VkExtensionProperties> enumerate_instance_exts() {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateInstanceExtensionProperties(
        nullptr, &n, exts.empty() ? nullptr : exts.data()));
    exts.resize(n);
    return exts;
}

std::vector<VkExtensionProperties> enumerate_device_exts(
    VkPhysicalDevice phys) {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(
        phys, nullptr, &n, exts.empty() ? nullptr : exts.data()));
    exts.resize(n);
    return exts;
}

size_t duplicate_extension_count(const std::vector<VkExtensionProperties>& exts) {
    std::set<std::string> seen;
    size_t dups = 0;
    for (const VkExtensionProperties& e : exts)
        if (!seen.insert(e.extensionName).second) ++dups;
    return dups;
}

VkResult create_instance(uint32_t api,
                         const std::vector<const char*>& exts,
                         VkInstance* out) {
    *out = VK_NULL_HANDLE;
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "info_metadata_test";
    app.applicationVersion = 1;
    app.pEngineName = "aurora";
    app.engineVersion = 1;
    app.apiVersion = api;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    ici.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
    return vkCreateInstance(&ici, nullptr, out);
}

VkResult create_device(VkPhysicalDevice phys,
                       const std::vector<const char*>& exts,
                       const void* pnext,
                       VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = pnext;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
    return vkCreateDevice(phys, &dci, nullptr, out);
}

VkPhysicalDevice get_single_phys(VkInstance inst) {
    uint32_t n = 1;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkResult r = vkEnumeratePhysicalDevices(inst, &n, &phys);
    EXPECT(r == VK_SUCCESS && n == 1 && phys != VK_NULL_HANDLE,
           "one physical device enumerated");
    return phys;
}

void test_features_properties2_consistency(VkPhysicalDevice phys,
                                           bool check_12_13) {
    // ---- Features2 aggregate vs standalone structures -------------------
    VkPhysicalDeviceVulkan11Features v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDevice16BitStorageFeatures s16{};
    s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDeviceMultiviewFeatures mv{};
    mv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
    VkPhysicalDeviceVariablePointersFeatures vp{};
    vp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES;
    VkPhysicalDeviceProtectedMemoryFeatures pm{};
    pm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES;
    VkPhysicalDeviceSamplerYcbcrConversionFeatures ycbcr{};
    ycbcr.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
    VkPhysicalDeviceShaderDrawParametersFeatures sdp{};
    sdp.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceShaderFloat16Int8Features f16{};
    f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDeviceShaderAtomicInt64Features a64{};
    a64.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
    VkPhysicalDeviceVulkanMemoryModelFeatures vmm{};
    vmm.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures sgext{};
    sgext.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
    VkPhysicalDevice8BitStorageFeatures s8{};
    s8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    VkPhysicalDeviceTimelineSemaphoreFeatures tl{};
    tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    VkPhysicalDeviceDescriptorIndexingFeatures di{};
    di.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    VkPhysicalDeviceBufferDeviceAddressFeatures bda{};
    bda.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    VkPhysicalDeviceScalarBlockLayoutFeatures sbl{};
    sbl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES;
    VkPhysicalDeviceUniformBufferStandardLayoutFeatures ubsl{};
    ubsl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES;
    VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures sd{};
    sd.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES;
    VkPhysicalDeviceHostQueryResetFeatures hqr{};
    hqr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
    VkPhysicalDeviceImagelessFramebufferFeatures ifb{};
    ifb.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES;
    VkPhysicalDeviceVulkan13Features v13{};
    v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceSynchronization2Features sync2{};
    sync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    VkPhysicalDeviceShaderIntegerDotProductFeatures dot{};
    dot.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    VkPhysicalDeviceDynamicRenderingFeatures dr{};
    dr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    VkPhysicalDeviceTextureCompressionASTCHDRFeatures astc{};
    astc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES;
    VkPhysicalDeviceImageRobustnessFeatures rob{};
    rob.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES;
    VkPhysicalDeviceInlineUniformBlockFeatures iub{};
    iub.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
    VkPhysicalDeviceMaintenance4Features m4{};
    m4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
    VkPhysicalDevicePrivateDataFeatures pd{};
    pd.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES;
    VkPhysicalDevicePipelineCreationCacheControlFeatures pcc{};
    pcc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES;
    VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures demote{};
    demote.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES;
    VkPhysicalDeviceShaderTerminateInvocationFeatures term{};
    term.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES;
    VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures zinit{};
    zinit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES;
    VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT smi{};
    smi.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
    VkPhysicalDeviceShaderExpectAssumeFeaturesKHR expect_assume{};
    expect_assume.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
    VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR relaxed_feat{};
    relaxed_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicated_feat{};
    replicated_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
    VkPhysicalDeviceShaderFloatControls2FeaturesKHR float_controls2_feat{};
    float_controls2_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg_explicit{};
    wg_explicit.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
    VkPhysicalDeviceLineRasterizationFeaturesKHR line_feat{};
    line_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
    VkPhysicalDevicePipelinePropertiesFeaturesEXT pp_feat{};
    pp_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
    VkPhysicalDeviceSubgroupSizeControlFeatures ssc_feat{};
    ssc_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR
        pipeline_exec_feat{};
    pipeline_exec_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
    VkPhysicalDeviceASTCDecodeFeaturesEXT astc_decode_feat{};
    astc_decode_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
    VkPhysicalDeviceMaintenance6FeaturesKHR m6_feat{};
    m6_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
    VkPhysicalDeviceMaintenance7FeaturesKHR m7_feat{};
    m7_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
    VkPhysicalDeviceMemoryPriorityFeaturesEXT memory_priority_feat{};
    memory_priority_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
    VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pageable_feat{};
    pageable_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT;
    pageable_feat.pageableDeviceLocalMemory = VK_TRUE;
    VkPhysicalDeviceImageCompressionControlFeaturesEXT
        image_compression_feat{};
    image_compression_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;

    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxreconv{};
    maxreconv.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
    VkPhysicalDeviceImageViewMinLodFeaturesEXT minlod{};
    minlod.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
    astc_decode_feat.pNext = &memory_priority_feat;
    memory_priority_feat.pNext = &pageable_feat;
    pageable_feat.pNext = &maxreconv;
    smi.pNext = &expect_assume;
    expect_assume.pNext = &relaxed_feat;
    relaxed_feat.pNext = &replicated_feat;
    replicated_feat.pNext = &float_controls2_feat;
    float_controls2_feat.pNext = &wg_explicit;
    wg_explicit.pNext = &astc_decode_feat;
    maxreconv.pNext = &minlod;
    minlod.pNext = &line_feat;
    line_feat.pNext = &pp_feat;
    pp_feat.pNext = &ssc_feat;
    ssc_feat.pNext = &pipeline_exec_feat;
    pipeline_exec_feat.pNext = &m6_feat;
    m6_feat.pNext = &m7_feat;
    m7_feat.pNext = &image_compression_feat;
    v11.pNext = &s16;
    s16.pNext = &mv;
    mv.pNext = &vp;
    vp.pNext = &pm;
    pm.pNext = &ycbcr;
    ycbcr.pNext = &sdp;
    if (check_12_13) {
        sdp.pNext = &v12;
        v12.pNext = &a64;
        a64.pNext = &f16;
        f16.pNext = &vmm;
        vmm.pNext = &sgext;
        sgext.pNext = &s8;
        s8.pNext = &tl;
        tl.pNext = &di;
        di.pNext = &bda;
        bda.pNext = &sbl;
        sbl.pNext = &ubsl;
        ubsl.pNext = &sd;
        sd.pNext = &hqr;
        hqr.pNext = &ifb;
        ifb.pNext = &v13;
        v13.pNext = &sync2;
        sync2.pNext = &dot;
        dot.pNext = &dr;
        dr.pNext = &astc;
        astc.pNext = &rob;
        rob.pNext = &iub;
        iub.pNext = &m4;
        m4.pNext = &pd;
        pd.pNext = &pcc;
        pcc.pNext = &demote;
        demote.pNext = &term;
        term.pNext = &zinit;
        zinit.pNext = &smi;
    } else {
        sdp.pNext = &smi;
    }
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &v11;
    vkGetPhysicalDeviceFeatures2(phys, &f2);

    VkPhysicalDeviceFeatures core_f{};
    vkGetPhysicalDeviceFeatures(phys, &core_f);
    EXPECT(core_f.textureCompressionASTC_LDR == VK_TRUE &&
               core_f.textureCompressionBC == VK_FALSE &&
               core_f.textureCompressionETC2 == VK_FALSE &&
               f2.features.textureCompressionASTC_LDR ==
                   core_f.textureCompressionASTC_LDR &&
               f2.features.textureCompressionBC ==
                   core_f.textureCompressionBC &&
               f2.features.textureCompressionETC2 ==
                   core_f.textureCompressionETC2,
           "core features2 compressed-texture bits match standalone query "
           "(ASTC LDR only)");
    EXPECT(core_f.shaderImageGatherExtended == VK_TRUE &&
               f2.features.shaderImageGatherExtended ==
                   core_f.shaderImageGatherExtended,
           "core features2 shaderImageGatherExtended matches standalone");
    EXPECT(core_f.shaderResourceMinLod == VK_TRUE &&
               f2.features.shaderResourceMinLod ==
                   core_f.shaderResourceMinLod,
           "core features2 shaderResourceMinLod matches standalone");
    EXPECT(core_f.imageCubeArray == VK_TRUE &&
               f2.features.imageCubeArray == core_f.imageCubeArray,
           "core features2 imageCubeArray matches standalone");
    EXPECT(maxreconv.shaderMaximalReconvergence == VK_TRUE,
           "shaderMaximalReconvergence feature true through Features2");

    EXPECT(v11.storageBuffer16BitAccess == s16.storageBuffer16BitAccess &&
               v11.uniformAndStorageBuffer16BitAccess ==
                   s16.uniformAndStorageBuffer16BitAccess &&
               v11.storagePushConstant16 == s16.storagePushConstant16 &&
               v11.storageInputOutput16 == s16.storageInputOutput16,
           "Vulkan11 16-bit storage features agree with standalone");
    EXPECT(v11.multiview == mv.multiview &&
               v11.multiviewGeometryShader == mv.multiviewGeometryShader &&
               v11.multiviewTessellationShader ==
                   mv.multiviewTessellationShader,
           "Vulkan11 multiview features agree with standalone");
    EXPECT(v11.variablePointers == vp.variablePointers &&
               v11.variablePointersStorageBuffer ==
                   vp.variablePointersStorageBuffer,
           "Vulkan11 variable pointers agree with standalone");
    EXPECT(v11.protectedMemory == pm.protectedMemory &&
               v11.samplerYcbcrConversion == ycbcr.samplerYcbcrConversion &&
               v11.shaderDrawParameters == sdp.shaderDrawParameters,
           "Vulkan11 protected-memory/YCbCr/draw-parameters features agree");
    EXPECT(smi.shaderModuleIdentifier == VK_TRUE,
           "VK_EXT_shader_module_identifier feature reports true in this "
           "profile");
    EXPECT(pp_feat.pipelinePropertiesIdentifier == VK_TRUE,
           "VK_EXT_pipeline_properties feature reports true in this profile");
    EXPECT(ssc_feat.subgroupSizeControl == VK_TRUE &&
               ssc_feat.computeFullSubgroups == VK_TRUE,
           "subgroup size control feature bits report true in this profile");
    EXPECT(pipeline_exec_feat.pipelineExecutableInfo == VK_TRUE,
           "VK_KHR_pipeline_executable_properties feature reports true in "
           "this profile");
    EXPECT(m6_feat.maintenance6 == VK_TRUE,
           "VK_KHR_maintenance6 maintenance6 feature reports true in this "
           "profile");
    EXPECT(m7_feat.maintenance7 == VK_TRUE,
           "VK_KHR_maintenance7 maintenance7 feature reports true in this "
           "profile");
    EXPECT(image_compression_feat.imageCompressionControl == VK_TRUE,
           "VK_EXT_image_compression_control imageCompressionControl feature "
           "reports true in this profile");
    EXPECT(expect_assume.shaderExpectAssume == VK_TRUE,
           "VK_KHR_shader_expect_assume feature reports true in this "
           "profile");
    EXPECT(relaxed_feat.shaderRelaxedExtendedInstruction == VK_TRUE,
           "VK_KHR_shader_relaxed_extended_instruction feature reports true "
           "in this profile");
    EXPECT(replicated_feat.shaderReplicatedComposites == VK_TRUE,
           "VK_EXT_shader_replicated_composites feature reports true in this "
           "profile");
    EXPECT(float_controls2_feat.shaderFloatControls2 == VK_TRUE,
           "VK_KHR_shader_float_controls2 shaderFloatControls2 feature "
           "reports true in this profile");
    EXPECT(minlod.minLod == VK_TRUE,
           "VK_EXT_image_view_min_lod feature reports true in this profile");
    EXPECT(wg_explicit.workgroupMemoryExplicitLayout == VK_TRUE &&
               wg_explicit.workgroupMemoryExplicitLayoutScalarBlockLayout ==
                   VK_TRUE &&
               wg_explicit.workgroupMemoryExplicitLayout8BitAccess ==
                   VK_FALSE &&
               wg_explicit.workgroupMemoryExplicitLayout16BitAccess ==
                   VK_FALSE,
           "VK_KHR_workgroup_memory_explicit_layout base/scalar true and "
           "8/16-bit false in this profile");
    EXPECT(line_feat.rectangularLines == VK_TRUE &&
               line_feat.bresenhamLines == VK_FALSE &&
               line_feat.smoothLines == VK_FALSE &&
               line_feat.stippledRectangularLines == VK_FALSE &&
               line_feat.stippledBresenhamLines == VK_FALSE &&
               line_feat.stippledSmoothLines == VK_FALSE,
           "line rasterization features report only rectangularLines true");
    EXPECT(astc_decode_feat.decodeModeSharedExponent == VK_FALSE,
           "astc_decode_mode optional shared-exponent feature reports false");
    EXPECT(memory_priority_feat.memoryPriority == VK_TRUE,
           "VK_EXT_memory_priority feature reports true in this profile");
    EXPECT(pageable_feat.pageableDeviceLocalMemory == VK_FALSE,
           "VK_EXT_pageable_device_local_memory feature reports false "
           "(extension not advertised)");

    if (check_12_13) {
        EXPECT(v12.timelineSemaphore == tl.timelineSemaphore &&
                   v12.hostQueryReset == hqr.hostQueryReset &&
                   v12.shaderFloat16 == f16.shaderFloat16 &&
                   v12.shaderInt8 == f16.shaderInt8 &&
                   v12.storageBuffer8BitAccess == s8.storageBuffer8BitAccess &&
                   v12.uniformAndStorageBuffer8BitAccess ==
                       s8.uniformAndStorageBuffer8BitAccess &&
                   v12.storagePushConstant8 == s8.storagePushConstant8 &&
                   v12.shaderSubgroupExtendedTypes ==
                       sgext.shaderSubgroupExtendedTypes &&
                   v12.bufferDeviceAddress == bda.bufferDeviceAddress &&
                   v12.scalarBlockLayout == sbl.scalarBlockLayout &&
                   v12.uniformBufferStandardLayout ==
                       ubsl.uniformBufferStandardLayout &&
                   v12.separateDepthStencilLayouts ==
                       sd.separateDepthStencilLayouts &&
                   v12.imagelessFramebuffer == ifb.imagelessFramebuffer &&
                   v12.shaderBufferInt64Atomics ==
                       a64.shaderBufferInt64Atomics &&
                   v12.shaderSharedInt64Atomics ==
                       a64.shaderSharedInt64Atomics &&
                   v12.vulkanMemoryModel == vmm.vulkanMemoryModel &&
                   v12.vulkanMemoryModelDeviceScope ==
                       vmm.vulkanMemoryModelDeviceScope &&
                   v12.vulkanMemoryModelAvailabilityVisibilityChains ==
                       vmm.vulkanMemoryModelAvailabilityVisibilityChains,
               "Vulkan12 feature fields agree with standalone structures");
        EXPECT(a64.shaderBufferInt64Atomics == VK_TRUE &&
                   a64.shaderSharedInt64Atomics == VK_TRUE &&
                   vmm.vulkanMemoryModel == VK_FALSE,
               "Vulkan 1.2 atomic int64 advertised and memory model false");
        EXPECT(v12.shaderStorageBufferArrayNonUniformIndexing ==
                   di.shaderStorageBufferArrayNonUniformIndexing &&
                   v12.shaderStorageImageArrayNonUniformIndexing ==
                       di.shaderStorageImageArrayNonUniformIndexing &&
                   v12.descriptorBindingStorageBufferUpdateAfterBind ==
                       di.descriptorBindingStorageBufferUpdateAfterBind &&
                   v12.descriptorBindingSampledImageUpdateAfterBind ==
                       di.descriptorBindingSampledImageUpdateAfterBind &&
                   v12.descriptorBindingStorageImageUpdateAfterBind ==
                       di.descriptorBindingStorageImageUpdateAfterBind &&
                   v12.descriptorBindingPartiallyBound ==
                       di.descriptorBindingPartiallyBound &&
                   v12.descriptorBindingVariableDescriptorCount ==
                       di.descriptorBindingVariableDescriptorCount &&
                   v12.runtimeDescriptorArray == di.runtimeDescriptorArray,
               "Vulkan12 descriptor-indexing fields agree with standalone");
        EXPECT(v13.subgroupSizeControl == ssc_feat.subgroupSizeControl &&
                   v13.computeFullSubgroups ==
                       ssc_feat.computeFullSubgroups,
               "Vulkan13 subgroup size control feature fields agree with "
               "standalone structure");
        EXPECT(v13.synchronization2 == sync2.synchronization2 &&
                   v13.shaderIntegerDotProduct == dot.shaderIntegerDotProduct &&
                   v13.dynamicRendering == dr.dynamicRendering &&
                   v13.textureCompressionASTC_HDR ==
                       astc.textureCompressionASTC_HDR &&
                   v13.robustImageAccess == rob.robustImageAccess &&
                   v13.inlineUniformBlock == iub.inlineUniformBlock &&
                   v13.descriptorBindingInlineUniformBlockUpdateAfterBind ==
                       iub.descriptorBindingInlineUniformBlockUpdateAfterBind &&
                   v13.maintenance4 == m4.maintenance4 &&
                   v13.privateData == pd.privateData &&
                   v13.pipelineCreationCacheControl ==
                       pcc.pipelineCreationCacheControl &&
                   v13.shaderDemoteToHelperInvocation ==
                       demote.shaderDemoteToHelperInvocation &&
                   v13.shaderTerminateInvocation ==
                       term.shaderTerminateInvocation &&
                   v13.shaderZeroInitializeWorkgroupMemory ==
                       zinit.shaderZeroInitializeWorkgroupMemory,
               "Vulkan13 feature fields agree with standalone structures");
        EXPECT(rob.robustImageAccess == VK_TRUE,
               "VK_EXT_image_robustness robustImageAccess advertised true");
    }

    // ---- Properties2 aggregate vs standalone structures -----------------
    VkPhysicalDeviceVulkan11Properties p11{};
    p11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    VkPhysicalDeviceSubgroupProperties sub{};
    sub.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceIDProperties id{};
    id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDeviceMaintenance3Properties m3{};
    m3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    VkPhysicalDeviceMultiviewProperties mp{};
    mp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES;
    VkPhysicalDevicePointClippingProperties clip{};
    clip.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES;
    VkPhysicalDeviceProtectedMemoryProperties pmp{};
    pmp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES;
    VkPhysicalDeviceLineRasterizationPropertiesKHR line_props{};
    line_props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_KHR;
    p11.pNext = &sub;
    sub.pNext = &id;
    id.pNext = &m3;
    m3.pNext = &mp;
    mp.pNext = &clip;
    clip.pNext = &pmp;
    pmp.pNext = &line_props;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &p11;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    EXPECT(std::memcmp(p11.deviceUUID, id.deviceUUID, VK_UUID_SIZE) == 0 &&
               std::memcmp(p11.driverUUID, id.driverUUID, VK_UUID_SIZE) == 0 &&
               p11.deviceLUIDValid == id.deviceLUIDValid &&
               p11.subgroupSize == sub.subgroupSize &&
               p11.subgroupSupportedStages == sub.supportedStages &&
               p11.subgroupSupportedOperations == sub.supportedOperations &&
               p11.subgroupQuadOperationsInAllStages ==
                   sub.quadOperationsInAllStages,
           "Vulkan11 subgroup/ID properties agree with standalone");
    EXPECT(p11.pointClippingBehavior == clip.pointClippingBehavior &&
               p11.maxMultiviewViewCount == mp.maxMultiviewViewCount &&
               p11.maxMultiviewInstanceIndex == mp.maxMultiviewInstanceIndex &&
               p11.protectedNoFault == pmp.protectedNoFault &&
               p11.maxPerSetDescriptors == m3.maxPerSetDescriptors &&
               p11.maxMemoryAllocationSize == m3.maxMemoryAllocationSize,
           "Vulkan11 clip/multiview/protected/maintenance3 properties agree");
    EXPECT((sub.supportedOperations &
            (VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR |
             VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR)) ==
               (VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR |
                VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR),
           "subgroup properties advertise rotate and rotate-clustered "
           "operations");
    EXPECT(line_props.lineSubPixelPrecisionBits == 4,
           "VK_KHR_line_rasterization lineSubPixelPrecisionBits reports 4");
    {
        VkPhysicalDeviceDiscardRectanglePropertiesEXT drp{};
        drp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 dp2{};
        dp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        dp2.pNext = &drp;
        vkGetPhysicalDeviceProperties2(phys, &dp2);
        EXPECT(drp.sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT &&
                   drp.maxDiscardRectangles == 4,
               "VK_EXT_discard_rectangles maxDiscardRectangles reports the "
               "bounded limit 4 in this profile");
    }

    VkPhysicalDeviceVulkan12Properties p12{};
    p12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
    VkPhysicalDeviceFloatControlsProperties fc{};
    fc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
    VkPhysicalDeviceDriverProperties drv{};
    drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    p12.pNext = &fc;
    fc.pNext = &drv;
    VkPhysicalDeviceProperties2 props12{};
    props12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props12.pNext = &p12;
    vkGetPhysicalDeviceProperties2(phys, &props12);
    EXPECT(p12.denormBehaviorIndependence == fc.denormBehaviorIndependence &&
               p12.roundingModeIndependence == fc.roundingModeIndependence &&
               p12.shaderSignedZeroInfNanPreserveFloat16 ==
                   fc.shaderSignedZeroInfNanPreserveFloat16 &&
               p12.shaderSignedZeroInfNanPreserveFloat32 ==
                   fc.shaderSignedZeroInfNanPreserveFloat32 &&
               p12.shaderRoundingModeRTEFloat16 ==
                   fc.shaderRoundingModeRTEFloat16 &&
               p12.shaderRoundingModeRTEFloat32 ==
                   fc.shaderRoundingModeRTEFloat32 &&
               p12.shaderDenormPreserveFloat16 ==
                   fc.shaderDenormPreserveFloat16 &&
               p12.shaderDenormPreserveFloat32 ==
                   fc.shaderDenormPreserveFloat32 &&
               p12.shaderDenormFlushToZeroFloat16 ==
                   fc.shaderDenormFlushToZeroFloat16 &&
               p12.shaderDenormFlushToZeroFloat32 ==
                   fc.shaderDenormFlushToZeroFloat32 &&
               p12.shaderRoundingModeRTZFloat16 ==
                   fc.shaderRoundingModeRTZFloat16 &&
               p12.shaderRoundingModeRTZFloat32 ==
                   fc.shaderRoundingModeRTZFloat32,
           "Vulkan12 float-controls properties match standalone");
    EXPECT(p12.driverID == drv.driverID &&
               std::strcmp(p12.driverName, drv.driverName) == 0 &&
               std::strcmp(p12.driverInfo, drv.driverInfo) == 0 &&
               p12.conformanceVersion.major == drv.conformanceVersion.major &&
               p12.conformanceVersion.minor == drv.conformanceVersion.minor &&
               p12.conformanceVersion.subminor ==
                   drv.conformanceVersion.subminor &&
               p12.conformanceVersion.patch == drv.conformanceVersion.patch &&
               p12.framebufferIntegerColorSampleCounts ==
                   VK_SAMPLE_COUNT_1_BIT &&
               p12.conformanceVersion.major == 0,
           "Vulkan12 driver/integer-sample properties consistent and no "
           "conformance claim");

    {
        // VK_EXT_memory_budget Properties2 chain with duplicate budget
        // structs, another known struct and an unknown struct: known structs
        // are filled, unknown ones are untouched and the chain is preserved.
        struct UnknownProperty {
            VkStructureType sType;
            void* pNext;
            uint64_t sentinel;
        };
        UnknownProperty unknown{static_cast<VkStructureType>(0x7fff0100), nullptr,
                                0x1122334455667788ull};
        VkPhysicalDeviceSubgroupProperties sub2{};
        sub2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b1{};
        b1.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b2{};
        b2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        for (uint32_t i = 0; i < VK_MAX_MEMORY_HEAPS; ++i) {
            b1.heapBudget[i] = 111;
            b1.heapUsage[i] = 222;
            b2.heapBudget[i] = 333;
            b2.heapUsage[i] = 444;
        }
        b1.pNext = &b2;
        b2.pNext = &sub2;
        sub2.pNext = &unknown;
        VkPhysicalDeviceProperties2 bp2{};
        bp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        bp2.pNext = &b1;
        vkGetPhysicalDeviceProperties2(phys, &bp2);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        EXPECT(mp.memoryHeapCount == 1 && mp.memoryHeaps[0].size > 0 &&
                   b1.heapBudget[0] == mp.memoryHeaps[0].size &&
                   b1.heapUsage[0] <= b1.heapBudget[0],
               "memory budget Properties2 chain reports heap budget/usage");
        EXPECT(b2.heapBudget[0] == b1.heapBudget[0] &&
                   b2.heapUsage[0] == b1.heapUsage[0],
               "duplicate budget property structs agree");
        bool unused_zero = true;
        for (uint32_t i = 1; i < VK_MAX_MEMORY_HEAPS; ++i)
            if (b1.heapBudget[i] != 0 || b1.heapUsage[i] != 0 ||
                b2.heapBudget[i] != 0 || b2.heapUsage[i] != 0)
                unused_zero = false;
        EXPECT(unused_zero,
               "unsupported heap indices in budget struct report zero");
        EXPECT(sub2.subgroupSize == 32,
               "budget chain still fills following property structs");
        EXPECT(unknown.sType == static_cast<VkStructureType>(0x7fff0100) &&
                   unknown.sentinel == 0x1122334455667788ull,
               "unknown property struct in budget chain is untouched");
    }
    // VK_EXT_texel_buffer_alignment / Vulkan 1.3 promoted properties must
    // match the offset alignment actually enforced by vkCreateBufferView.
    {
        VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT tba{};
        tba.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &tba;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(tba.texelBufferAlignment == VK_TRUE,
               "VK_EXT_texel_buffer_alignment texelBufferAlignment feature "
               "advertised true");
        VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT sliced_feat{};
        sliced_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 sf2{};
        sf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        sf2.pNext = &sliced_feat;
        vkGetPhysicalDeviceFeatures2(phys, &sf2);
        EXPECT(sliced_feat.imageSlicedViewOf3D == VK_TRUE,
               "VK_EXT_image_sliced_view_of_3d imageSlicedViewOf3D feature "
               "advertised true");
        VkPhysicalDeviceImage2DViewOf3DFeaturesEXT image2dview_feat{};
        image2dview_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 i2f2{};
        i2f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        i2f2.pNext = &image2dview_feat;
        vkGetPhysicalDeviceFeatures2(phys, &i2f2);
        EXPECT(image2dview_feat.image2DViewOf3D == VK_TRUE &&
                   image2dview_feat.sampler2DViewOf3D == VK_TRUE,
               "VK_EXT_image_2d_view_of_3d features advertised true");
        VkPhysicalDeviceTexelBufferAlignmentProperties tbp{};
        tbp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &tbp;
        vkGetPhysicalDeviceProperties2(phys, &props);
        EXPECT(tbp.uniformTexelBufferOffsetAlignmentBytes == 16 &&
                   tbp.uniformTexelBufferOffsetSingleTexelAlignment ==
                       VK_TRUE &&
                   tbp.storageTexelBufferOffsetAlignmentBytes == 16 &&
                   tbp.storageTexelBufferOffsetSingleTexelAlignment ==
                       VK_TRUE,
               "texel-buffer alignment properties report 16-byte base with "
               "single-texel alignment for uniform and storage roles");
        if (check_12_13) {
            VkPhysicalDeviceVulkan13Properties v13p{};
            v13p.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &v13p;
            vkGetPhysicalDeviceProperties2(phys, &p2);
            EXPECT(v13p.uniformTexelBufferOffsetAlignmentBytes ==
                       tbp.uniformTexelBufferOffsetAlignmentBytes &&
                   v13p.uniformTexelBufferOffsetSingleTexelAlignment ==
                       tbp.uniformTexelBufferOffsetSingleTexelAlignment &&
                   v13p.storageTexelBufferOffsetAlignmentBytes ==
                       tbp.storageTexelBufferOffsetAlignmentBytes &&
                   v13p.storageTexelBufferOffsetSingleTexelAlignment ==
                       tbp.storageTexelBufferOffsetSingleTexelAlignment,
                   "Vulkan13 texel-buffer alignment properties mirror "
                   "standalone query");
        }
    }

    // VK_EXT_pipeline_robustness feature/property query is consistent across
    // the default and forced 1.1 profiles (and exposes standalone without a
    // Vulkan 1.3 aggregate, as the extension is not promoted there).
    {
        VkPhysicalDevicePipelineRobustnessFeaturesEXT prf{};
        prf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 pr_f2{};
        pr_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        pr_f2.pNext = &prf;
        vkGetPhysicalDeviceFeatures2(phys, &pr_f2);
        EXPECT(prf.pipelineRobustness == VK_TRUE,
               "pipelineRobustness feature available in this profile");
        VkPhysicalDevicePipelineRobustnessPropertiesEXT prp{};
        prp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 pr_p2{};
        pr_p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        pr_p2.pNext = &prp;
        vkGetPhysicalDeviceProperties2(phys, &pr_p2);
        EXPECT(prp.defaultRobustnessStorageBuffers ==
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
                   prp.defaultRobustnessUniformBuffers ==
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
                   prp.defaultRobustnessVertexInputs ==
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
                   prp.defaultRobustnessImages ==
                       VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_EXT,
               "pipeline robustness defaults are consistent in this profile");
    }

    // VK_EXT_shader_module_identifier properties: the 16-byte algorithm UUID
    // is non-zero, deterministic and identical across repeated queries and
    // both API profiles.  The feature is exposed standalone (there is no
    // Vulkan 1.3 aggregate field).
    {
        VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT sp1{};
        sp1.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT;
        VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT sp2{};
        sp2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p1{};
        p1.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p1.pNext = &sp1;
        vkGetPhysicalDeviceProperties2(phys, &p1);
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sp2;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        bool nonzero = false;
        for (uint32_t i = 0; i < VK_UUID_SIZE; ++i)
            if (sp1.shaderModuleIdentifierAlgorithmUUID[i] != 0)
                nonzero = true;
        EXPECT(nonzero &&
                   std::memcmp(sp1.shaderModuleIdentifierAlgorithmUUID,
                               sp2.shaderModuleIdentifierAlgorithmUUID,
                               VK_UUID_SIZE) == 0,
               "shader module identifier algorithm UUID is non-zero and "
               "deterministic in this profile");
    }

    // VK_EXT_subgroup_size_control / Vulkan 1.3 subgroup size control
    // properties: fixed wave32 compute and mirroring in the 1.3 aggregate.
    {
        VkPhysicalDeviceSubgroupSizeControlProperties sscp{};
        sscp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        VkPhysicalDeviceVulkan13Properties v13p{};
        v13p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        if (check_12_13) sscp.pNext = &v13p;
        VkPhysicalDeviceProperties2 sp2{};
        sp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        sp2.pNext = &sscp;
        vkGetPhysicalDeviceProperties2(phys, &sp2);
        EXPECT(sscp.minSubgroupSize == 32 &&
                   sscp.maxSubgroupSize == 32 &&
                   sscp.maxComputeWorkgroupSubgroups == 4 &&
                   sscp.requiredSubgroupSizeStages ==
                       VK_SHADER_STAGE_COMPUTE_BIT,
               "subgroup size control properties are wave32 compute in this "
               "profile");
        if (check_12_13) {
            EXPECT(v13p.minSubgroupSize == sscp.minSubgroupSize &&
                       v13p.maxSubgroupSize == sscp.maxSubgroupSize &&
                       v13p.maxComputeWorkgroupSubgroups ==
                           sscp.maxComputeWorkgroupSubgroups &&
                       v13p.requiredSubgroupSizeStages ==
                           sscp.requiredSubgroupSizeStages,
                   "Vulkan13Properties subgroup size control fields mirror "
                   "standalone structure");
        }
    }

    // VK_KHR_maintenance6 properties are truthful and stable in every
    // supported API profile (standalone structure; not promoted to 1.3).
    {
        VkPhysicalDeviceMaintenance6PropertiesKHR m6p{};
        m6p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 mp2{};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        mp2.pNext = &m6p;
        vkGetPhysicalDeviceProperties2(phys, &mp2);
        EXPECT(m6p.sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR &&
                   m6p.blockTexelViewCompatibleMultipleLayers == VK_FALSE &&
                   m6p.maxCombinedImageSamplerDescriptorCount == 1 &&
                   m6p.fragmentShadingRateClampCombinerInputs == VK_FALSE,
               "maintenance6 properties report no multi-layer block-texel "
               "views, one combined-image-sampler descriptor and no "
               "fragment-shading-rate clamping in this profile");
    }

    // VK_KHR_maintenance7 properties are truthful and stable in every
    // supported API profile, and the layered-API list reports zero layers
    // for this non-layered implementation without writing pLayeredApis.
    {
        VkPhysicalDeviceMaintenance7PropertiesKHR m7p{};
        m7p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR;
        VkPhysicalDeviceLayeredApiPropertiesListKHR ll{};
        ll.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR;
        VkPhysicalDeviceLayeredApiPropertiesKHR entry{};
        entry.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_KHR;
        VkPhysicalDeviceLayeredApiVulkanPropertiesKHR vkprops{};
        vkprops.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_VULKAN_PROPERTIES_KHR;
        vkprops.properties.properties.apiVersion = 0xDEADBEEFu;
        entry.pNext = &vkprops;
        entry.vendorID = 0x12345678u;
        entry.deviceID = 0x9ABCDEF0u;
        entry.layeredAPI = VK_PHYSICAL_DEVICE_LAYERED_API_VULKAN_KHR;
        std::snprintf(entry.deviceName, sizeof entry.deviceName, "sentinel");
        const auto entry_before = entry;
        const auto vkprops_before = vkprops;
        ll.layeredApiCount = 1;
        ll.pLayeredApis = &entry;
        m7p.pNext = &ll;
        VkPhysicalDeviceProperties2 mp2{};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        mp2.pNext = &m7p;
        vkGetPhysicalDeviceProperties2(phys, &mp2);
        EXPECT(m7p.sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR &&
                   m7p.robustFragmentShadingRateAttachmentAccess == VK_FALSE &&
                   m7p.separateDepthStencilAttachmentAccess == VK_FALSE &&
                   m7p.maxDescriptorSetTotalUniformBuffersDynamic == 16 &&
                   m7p.maxDescriptorSetTotalStorageBuffersDynamic == 64 &&
                   m7p.maxDescriptorSetTotalBuffersDynamic == 80 &&
                   m7p.maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic ==
                       16 &&
                   m7p.maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic ==
                       64 &&
                   m7p.maxDescriptorSetUpdateAfterBindTotalBuffersDynamic == 80,
               "maintenance7 properties truthful in this profile");
        EXPECT(ll.sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR &&
                   ll.layeredApiCount == 0 &&
                   std::memcmp(&entry, &entry_before, sizeof entry) == 0 &&
                   std::memcmp(&vkprops, &vkprops_before, sizeof vkprops) ==
                       0,
               "non-layered implementation reports zero layered APIs and "
               "does not write entries or forward Vulkan layered properties");
        ll.pLayeredApis = nullptr;
        ll.layeredApiCount = 42;
        vkGetPhysicalDeviceProperties2(phys, &mp2);
        EXPECT(ll.layeredApiCount == 0,
               "null pLayeredApis query returns zero layered API count");
    }

    // Sparse image properties core and 2 queries agree (count 0: no sparse).
    VkPhysicalDeviceSparseImageFormatInfo2 sfi{};
    sfi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SPARSE_IMAGE_FORMAT_INFO_2;
    sfi.format = VK_FORMAT_R8G8B8A8_UNORM;
    sfi.type = VK_IMAGE_TYPE_2D;
    sfi.samples = VK_SAMPLE_COUNT_1_BIT;
    sfi.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sfi.tiling = VK_IMAGE_TILING_OPTIMAL;
    uint32_t core_sparse = 0xFFFFu, ext_sparse = 0xFFFFu;
    vkGetPhysicalDeviceSparseImageFormatProperties(
        phys, sfi.format, sfi.type, sfi.samples, sfi.usage, sfi.tiling,
        &core_sparse, nullptr);
    vkGetPhysicalDeviceSparseImageFormatProperties2(phys, &sfi, &ext_sparse,
                                                    nullptr);
    EXPECT(core_sparse == 0 && ext_sparse == 0,
           "sparse image format properties core and 2 counts agree at zero");
    // Sparse binding is not advertised, so every format/type/sample/usage
    // (including mandatory colour, depth/stencil, compressed and planar
    // YCbCr metadata formats) must report zero properties from both queries.
    const VkFormat sparse_formats[] = {
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_FORMAT_R16G16B16A16_UNORM,
        VK_FORMAT_D16_UNORM,
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
        VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
        VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
    };
    bool sparse_zero = true;
    for (VkFormat f : sparse_formats) {
        for (VkImageType t : {VK_IMAGE_TYPE_1D, VK_IMAGE_TYPE_2D,
                              VK_IMAGE_TYPE_3D}) {
            for (VkSampleCountFlagBits s : {VK_SAMPLE_COUNT_1_BIT,
                                            VK_SAMPLE_COUNT_4_BIT}) {
                VkPhysicalDeviceSparseImageFormatInfo2 info = sfi;
                info.format = f;
                info.type = t;
                info.samples = s;
                info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                             VK_IMAGE_USAGE_SAMPLED_BIT;
                uint32_t a = 99, b = 99;
                vkGetPhysicalDeviceSparseImageFormatProperties(
                    phys, info.format, info.type, info.samples, info.usage,
                    VK_IMAGE_TILING_OPTIMAL, &a, nullptr);
                vkGetPhysicalDeviceSparseImageFormatProperties2(phys, &info,
                                                                &b, nullptr);
                if (a != 0 || b != 0) sparse_zero = false;
            }
        }
    }
    EXPECT(sparse_zero,
           "sparse format properties report zero for all probed formats");
}

void test_default_api13() {
    // ---- Instance extension enumeration / dependency validation --------
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(create_instance(VK_API_VERSION_1_3, {}, &inst));
    if (!inst) return;
    const auto iexts = enumerate_instance_exts();
    EXPECT(!iexts.empty() && duplicate_extension_count(iexts) == 0,
           "instance extensions are non-empty and duplicate-free");
    uint32_t props2_ver = 0;
    EXPECT(has_ext(iexts, "VK_KHR_get_physical_device_properties2",
                   &props2_ver) &&
               props2_ver == 2,
           "instance get_physical_device_properties2 advertised once at v2");
    EXPECT(has_ext(iexts, "VK_KHR_external_fence_capabilities"),
           "external fence capabilities advertised");
    EXPECT(has_ext(iexts, "VK_KHR_external_semaphore_capabilities"),
           "external semaphore capabilities advertised");
    EXPECT(has_ext(iexts, "VK_KHR_external_memory_capabilities"),
           "external memory capabilities advertised");
    EXPECT(has_ext(iexts, "VK_KHR_device_group_creation"),
           "device_group_creation advertised");

    const VkPhysicalDevice phys = get_single_phys(inst);
    const auto dexts = enumerate_device_exts(phys);
    EXPECT(!dexts.empty() && duplicate_extension_count(dexts) == 0,
           "device extensions are non-empty and duplicate-free");
    for (const char* name : {
             "VK_KHR_shader_float16_int8", "VK_KHR_16bit_storage",
             "VK_KHR_8bit_storage", "VK_KHR_timeline_semaphore",
             "VK_KHR_synchronization2", "VK_KHR_copy_commands2",
             "VK_KHR_maintenance4", "VK_KHR_maintenance5",
             "VK_KHR_maintenance6", "VK_KHR_maintenance7",
             "VK_KHR_separate_depth_stencil_layouts",
             "VK_EXT_inline_uniform_block", "VK_EXT_private_data",
             "VK_KHR_buffer_device_address",
             "VK_KHR_shader_non_semantic_info", "VK_KHR_driver_properties",
             "VK_KHR_shader_atomic_int64", "VK_KHR_spirv_1_4",
             "VK_EXT_pipeline_protected_access",
             "VK_EXT_image_robustness",
             "VK_EXT_shader_module_identifier",
             "VK_EXT_pipeline_properties",
             "VK_EXT_subgroup_size_control",
             "VK_KHR_pipeline_executable_properties",
             "VK_EXT_subpass_merge_feedback",
             "VK_KHR_shader_expect_assume",
             "VK_KHR_shader_relaxed_extended_instruction",
             "VK_EXT_shader_replicated_composites",
             "VK_EXT_shader_stencil_export",
             "VK_KHR_shader_float_controls2",
             "VK_KHR_workgroup_memory_explicit_layout",
             "VK_KHR_line_rasterization",
             "VK_EXT_line_rasterization",
             "VK_KHR_global_priority",
             "VK_EXT_global_priority_query",
             "VK_EXT_global_priority",
             "VK_EXT_pipeline_robustness",
             "VK_EXT_pipeline_creation_feedback",
             "VK_KHR_shader_subgroup_rotate",
             "VK_KHR_shader_subgroup_uniform_control_flow",
             "VK_KHR_shader_maximal_reconvergence",
             "VK_EXT_depth_bias_control",
             "VK_EXT_memory_budget",
             "VK_EXT_memory_priority",
             "VK_KHR_map_memory2",
             "VK_EXT_depth_clip_control",
             "VK_EXT_depth_range_unrestricted",
             "VK_EXT_depth_clamp_control",
             "VK_EXT_depth_clamp_zero_one",
             "VK_KHR_depth_clamp_zero_one",
             "VK_EXT_ycbcr_image_arrays",
             "VK_EXT_discard_rectangles",
             "VK_EXT_non_seamless_cube_map",
             "VK_EXT_legacy_vertex_attributes",
             "VK_EXT_primitive_topology_list_restart",
             "VK_EXT_texel_buffer_alignment",
             "VK_EXT_image_sliced_view_of_3d",
             "VK_EXT_image_view_min_lod",
             "VK_EXT_image_2d_view_of_3d",
             "VK_EXT_mutable_descriptor_type",
             "VK_EXT_rgba10x6_formats",
             "VK_EXT_astc_decode_mode",
             "VK_EXT_image_compression_control",
             "VK_EXT_load_store_op_none"})
        EXPECT(has_ext(dexts, name), name);
    uint32_t rotate_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_shader_subgroup_rotate", &rotate_ver) &&
               rotate_ver == 2,
           "VK_KHR_shader_subgroup_rotate advertised at spec version 2");
    uint32_t uniform_cf_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_shader_subgroup_uniform_control_flow",
                   &uniform_cf_ver) &&
               uniform_cf_ver == 1,
           "VK_KHR_shader_subgroup_uniform_control_flow advertised at spec "
           "version 1");
    uint32_t maximal_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_shader_maximal_reconvergence",
                   &maximal_ver) &&
               maximal_ver == 1,
           "VK_KHR_shader_maximal_reconvergence advertised at spec version 1");
    uint32_t dbc_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_depth_bias_control", &dbc_ver) &&
               dbc_ver == 1,
           "VK_EXT_depth_bias_control advertised at spec version 1");
    uint32_t mem_budget_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_memory_budget", &mem_budget_ver) &&
               mem_budget_ver == 1,
           "VK_EXT_memory_budget advertised at spec version 1");
    uint32_t mem_priority_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_memory_priority", &mem_priority_ver) &&
               mem_priority_ver == 1,
           "VK_EXT_memory_priority advertised at spec version 1");
    EXPECT(!has_ext(dexts, "VK_EXT_pageable_device_local_memory"),
           "VK_EXT_pageable_device_local_memory not advertised");
    uint32_t map_memory2_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_map_memory2", &map_memory2_ver) &&
               map_memory2_ver == 1,
           "VK_KHR_map_memory2 advertised at spec version 1");
    uint32_t depth_range_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_depth_range_unrestricted",
                   &depth_range_ver) &&
               depth_range_ver == 1,
           "VK_EXT_depth_range_unrestricted advertised at spec version 1");
    uint32_t dcc_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_depth_clamp_control", &dcc_ver) &&
               dcc_ver == 1 &&
               VK_EXT_DEPTH_CLAMP_CONTROL_SPEC_VERSION == 1 &&
               std::strcmp(VK_EXT_DEPTH_CLAMP_CONTROL_EXTENSION_NAME,
                           "VK_EXT_depth_clamp_control") == 0 &&
               !has_ext(dexts, "VK_KHR_depth_clamp_control"),
           "VK_EXT_depth_clamp_control advertised once at spec version 1 with "
           "no promoted KHR alias");
    uint32_t discard_rect_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_discard_rectangles",
                   &discard_rect_ver) &&
               discard_rect_ver == 2 &&
               VK_EXT_DISCARD_RECTANGLES_SPEC_VERSION == 2 &&
               std::strcmp(VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME,
                           "VK_EXT_discard_rectangles") == 0,
           "VK_EXT_discard_rectangles advertised at spec version 2");
    uint32_t nscm_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_non_seamless_cube_map", &nscm_ver) &&
               nscm_ver == 1 &&
               VK_EXT_NON_SEAMLESS_CUBE_MAP_SPEC_VERSION == 1 &&
               std::strcmp(VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME,
                           "VK_EXT_non_seamless_cube_map") == 0,
           "VK_EXT_non_seamless_cube_map advertised at spec version 1");
    {
        VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT nq{};
        nq.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 nf{};
        nf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        nf.pNext = &nq;
        vkGetPhysicalDeviceFeatures2(phys, &nf);
        EXPECT(nq.nonSeamlessCubeMap == VK_TRUE,
               "nonSeamlessCubeMap feature advertised true");
    }
    {
        uint32_t legacy_ver = 0;
        EXPECT(has_ext(dexts, "VK_EXT_legacy_vertex_attributes",
                       &legacy_ver) &&
                   legacy_ver == 1 &&
                   VK_EXT_LEGACY_VERTEX_ATTRIBUTES_SPEC_VERSION == 1 &&
                   std::strcmp(VK_EXT_LEGACY_VERTEX_ATTRIBUTES_EXTENSION_NAME,
                               "VK_EXT_legacy_vertex_attributes") == 0,
               "VK_EXT_legacy_vertex_attributes advertised at spec version "
               "1");
        VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT lq{};
        lq.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 lf{};
        lf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        lf.pNext = &lq;
        vkGetPhysicalDeviceFeatures2(phys, &lf);
        EXPECT(lq.legacyVertexAttributes == VK_TRUE,
               "legacyVertexAttributes feature advertised true");
        VkPhysicalDeviceLegacyVertexAttributesPropertiesEXT lp{};
        lp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 lp2{};
        lp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        lp2.pNext = &lp;
        vkGetPhysicalDeviceProperties2(phys, &lp2);
        EXPECT(lp.nativeUnalignedPerformance == VK_FALSE,
               "nativeUnalignedPerformance truthfully reports false");
    }
    EXPECT(!has_ext(dexts, "VK_EXT_map_memory_placed"),
           "VK_EXT_map_memory_placed not advertised");
    uint32_t tba_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_texel_buffer_alignment", &tba_ver) &&
               tba_ver == 1,
           "VK_EXT_texel_buffer_alignment advertised at spec version 1");
    uint32_t pr_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_pipeline_robustness", &pr_ver) &&
               pr_ver == 1,
           "VK_EXT_pipeline_robustness advertised at spec version 1");
    uint32_t image_robustness_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_image_robustness",
                   &image_robustness_ver) &&
               image_robustness_ver == 1,
           "VK_EXT_image_robustness advertised at spec version 1");
    uint32_t shader_identifier_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_shader_module_identifier",
                   &shader_identifier_ver) &&
               shader_identifier_ver == 1,
           "VK_EXT_shader_module_identifier advertised at spec version 1");
    uint32_t pipeline_properties_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_pipeline_properties",
                   &pipeline_properties_ver) &&
               pipeline_properties_ver == 1,
           "VK_EXT_pipeline_properties advertised at spec version 1");
    uint32_t subgroup_size_control_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_subgroup_size_control",
                   &subgroup_size_control_ver) &&
               subgroup_size_control_ver == 2,
           "VK_EXT_subgroup_size_control advertised at spec version 2");
    uint32_t pipeline_executable_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_pipeline_executable_properties",
                   &pipeline_executable_ver) &&
               pipeline_executable_ver == 1,
           "VK_KHR_pipeline_executable_properties advertised at spec version "
           "1");
    uint32_t maintenance6_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_maintenance6", &maintenance6_ver) &&
               maintenance6_ver == 1,
           "VK_KHR_maintenance6 advertised at spec version 1");
    uint32_t maintenance7_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_maintenance7", &maintenance7_ver) &&
               maintenance7_ver == 1,
           "VK_KHR_maintenance7 advertised at spec version 1");
    uint32_t maintenance5_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_maintenance5", &maintenance5_ver) &&
               maintenance5_ver == 1 &&
               VK_KHR_MAINTENANCE_5_SPEC_VERSION == 1 &&
               std::strcmp(VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
                           "VK_KHR_maintenance5") == 0,
           "VK_KHR_maintenance5 advertised at spec version 1");
    {
        VkPhysicalDeviceMaintenance5FeaturesKHR m5{};
        m5.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 mf2{};
        mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mf2.pNext = &m5;
        vkGetPhysicalDeviceFeatures2(phys, &mf2);
        EXPECT(m5.maintenance5 == VK_TRUE,
               "maintenance5 feature reports true on the Vulkan 1.3 profile");
        VkPhysicalDeviceMaintenance5PropertiesKHR mp{};
        mp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 mp2{};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        mp2.pNext = &mp;
        vkGetPhysicalDeviceProperties2(phys, &mp2);
        EXPECT(mp.sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR &&
               mp.earlyFragmentMultisampleCoverageAfterSampleCounting ==
                   VK_FALSE &&
               mp.earlyFragmentSampleMaskTestBeforeSampleCounting == VK_FALSE &&
               mp.depthStencilSwizzleOneSupport == VK_FALSE &&
               mp.polygonModePointSize == VK_TRUE &&
               mp.nonStrictSinglePixelWideLinesUseParallelogram == VK_FALSE &&
               mp.nonStrictWideLinesUseParallelogram == VK_TRUE,
               "maintenance5 properties report truthful sample/line/point "
               "capabilities");
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(phys, VK_FORMAT_A8_UNORM_KHR, &fp);
        EXPECT(fp.linearTilingFeatures == 0 && fp.optimalTilingFeatures == 0 &&
                   fp.bufferFeatures == 0,
               "optional VK_FORMAT_A8_UNORM_KHR reports zero features");
        vkGetPhysicalDeviceFormatProperties(
            phys, VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR, &fp);
        EXPECT(fp.linearTilingFeatures == 0 && fp.optimalTilingFeatures == 0 &&
                   fp.bufferFeatures == 0,
               "optional VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR reports zero "
               "features");
    }
    uint32_t subpass_feedback_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_subpass_merge_feedback",
                   &subpass_feedback_ver) &&
               subpass_feedback_ver == 2,
           "VK_EXT_subpass_merge_feedback advertised at spec version 2");
    uint32_t shader_expect_assume_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_shader_expect_assume",
                   &shader_expect_assume_ver) &&
               shader_expect_assume_ver == 1,
           "VK_KHR_shader_expect_assume advertised at spec version 1");
    uint32_t relaxed_ext_inst_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_shader_relaxed_extended_instruction",
                   &relaxed_ext_inst_ver) &&
               relaxed_ext_inst_ver == 1,
           "VK_KHR_shader_relaxed_extended_instruction advertised at spec "
           "version 1");
    uint32_t replicated_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_shader_replicated_composites",
                   &replicated_ver) &&
               replicated_ver == 1,
           "VK_EXT_shader_replicated_composites advertised at spec version 1");
    uint32_t stencil_export_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_shader_stencil_export",
                   &stencil_export_ver) &&
               stencil_export_ver == 1 &&
               VK_EXT_SHADER_STENCIL_EXPORT_SPEC_VERSION == 1 &&
               std::strcmp(VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME,
                           "VK_EXT_shader_stencil_export") == 0,
           "VK_EXT_shader_stencil_export advertised at spec version 1 with "
           "no feature struct or dependency");
    uint32_t float_controls2_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_shader_float_controls2",
                   &float_controls2_ver) &&
               float_controls2_ver == 1,
           "VK_KHR_shader_float_controls2 advertised at spec version 1");
    uint32_t workgroup_explicit_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_workgroup_memory_explicit_layout",
                   &workgroup_explicit_ver) &&
               workgroup_explicit_ver == 1,
           "VK_KHR_workgroup_memory_explicit_layout advertised at spec "
           "version 1");
    uint32_t line_raster_ver = 0;
    uint32_t line_raster_ext_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_line_rasterization", &line_raster_ver) &&
               line_raster_ver == 1,
           "VK_KHR_line_rasterization advertised at spec version 1");
    EXPECT(has_ext(dexts, "VK_EXT_line_rasterization",
                   &line_raster_ext_ver) &&
               line_raster_ext_ver == 1,
           "VK_EXT_line_rasterization alias advertised at spec version 1");
    uint32_t global_priority_ver = 0;
    uint32_t global_priority_query_ver = 0;
    uint32_t global_priority_legacy_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_global_priority",
                   &global_priority_ver) &&
               global_priority_ver == 1,
           "VK_KHR_global_priority advertised at spec version 1");
    EXPECT(has_ext(dexts, "VK_EXT_global_priority_query",
                   &global_priority_query_ver) &&
               global_priority_query_ver == 1,
           "VK_EXT_global_priority_query advertised at spec version 1");
    EXPECT(has_ext(dexts, "VK_EXT_global_priority",
                   &global_priority_legacy_ver) &&
               global_priority_legacy_ver == 2,
           "VK_EXT_global_priority advertised at spec version 2");
    uint32_t sliced_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_image_sliced_view_of_3d", &sliced_ver) &&
               sliced_ver == 1,
           "VK_EXT_image_sliced_view_of_3d advertised at spec version 1");
    uint32_t minlod_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_image_view_min_lod", &minlod_ver) &&
               minlod_ver == 1,
           "VK_EXT_image_view_min_lod advertised at spec version 1");
    uint32_t image_2d_view_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_image_2d_view_of_3d",
                   &image_2d_view_ver) &&
               image_2d_view_ver == 1,
           "VK_EXT_image_2d_view_of_3d advertised at spec version 1");
    uint32_t mut_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_mutable_descriptor_type", &mut_ver) &&
               mut_ver == 1,
           "VK_EXT_mutable_descriptor_type advertised at spec version 1");
    uint32_t feedback_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_pipeline_creation_feedback",
                   &feedback_ver) &&
               feedback_ver == 1,
           "VK_EXT_pipeline_creation_feedback advertised at spec version 1");
    uint32_t load_store_none_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_load_store_op_none",
                   &load_store_none_ver) &&
               load_store_none_ver == 1,
           "VK_EXT_load_store_op_none advertised at spec version 1");
    uint32_t astc_decode_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_astc_decode_mode", &astc_decode_ver) &&
               astc_decode_ver == 1,
           "VK_EXT_astc_decode_mode advertised at spec version 1");
    uint32_t image_compression_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_image_compression_control",
                   &image_compression_ver) &&
               image_compression_ver == 1,
           "VK_EXT_image_compression_control advertised at spec version 1");
    uint32_t separate_stencil_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_separate_stencil_usage",
                   &separate_stencil_ver) &&
               separate_stencil_ver == 1,
           "VK_EXT_separate_stencil_usage advertised at spec version 1");
    {
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg{};
        wg.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 wgf2{};
        wgf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        wgf2.pNext = &wg;
        vkGetPhysicalDeviceFeatures2(phys, &wgf2);
        EXPECT(wg.workgroupMemoryExplicitLayout == VK_TRUE &&
                   wg.workgroupMemoryExplicitLayoutScalarBlockLayout ==
                       VK_TRUE &&
                   wg.workgroupMemoryExplicitLayout8BitAccess == VK_FALSE &&
                   wg.workgroupMemoryExplicitLayout16BitAccess == VK_FALSE,
               "default profile reports workgroup explicit layout features "
               "truthful");
        VkDevice dextonly = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_workgroup_memory_explicit_layout"}, nullptr,
            &dextonly));
        if (dextonly) vkDestroyDevice(dextonly, nullptr);
        wg.workgroupMemoryExplicitLayout = VK_TRUE;
        wg.workgroupMemoryExplicitLayoutScalarBlockLayout = VK_TRUE;
        VkDevice dfull = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_workgroup_memory_explicit_layout"}, &wg, &dfull));
        if (dfull) vkDestroyDevice(dfull, nullptr);
        VkDevice dnoext = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(phys, {}, &wg, &dnoext),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "workgroup explicit layout features require the extension");
        if (dnoext) vkDestroyDevice(dnoext, nullptr);
        wg.workgroupMemoryExplicitLayoutScalarBlockLayout =
            static_cast<VkBool32>(2);
        VkDevice dbad = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(
                phys, {"VK_KHR_workgroup_memory_explicit_layout"}, &wg,
                &dbad),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "non-boolean workgroup explicit layout feature rejected");
        if (dbad) vkDestroyDevice(dbad, nullptr);
    }
    {
        VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mut{};
        mut.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
        mut.mutableDescriptorType = VK_FALSE;
        VkPhysicalDeviceFeatures2 mf2{};
        mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mf2.pNext = &mut;
        vkGetPhysicalDeviceFeatures2(phys, &mf2);
        EXPECT(mut.mutableDescriptorType == VK_TRUE,
               "VK_EXT_mutable_descriptor_type feature queried true");
    }
    {
        VkPhysicalDeviceImageRobustnessFeaturesEXT ir{};
        ir.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
        ir.robustImageAccess = VK_FALSE;
        VkPhysicalDeviceFeatures2 irf2{};
        irf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        irf2.pNext = &ir;
        vkGetPhysicalDeviceFeatures2(phys, &irf2);
        EXPECT(ir.robustImageAccess == VK_TRUE,
               "VK_EXT_image_robustness feature queried true on 1.3");
    }
    {
        VkPhysicalDeviceImageViewMinLodFeaturesEXT minlod{};
        minlod.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
        minlod.minLod = VK_FALSE;
        VkPhysicalDeviceFeatures2 minlodf2{};
        minlodf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        minlodf2.pNext = &minlod;
        vkGetPhysicalDeviceFeatures2(phys, &minlodf2);
        EXPECT(minlod.minLod == VK_TRUE,
               "VK_EXT_image_view_min_lod feature queried true on 1.3");
    }
    {
        VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT smi{};
        smi.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
        smi.shaderModuleIdentifier = VK_FALSE;
        VkPhysicalDeviceFeatures2 smif2{};
        smif2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        smif2.pNext = &smi;
        vkGetPhysicalDeviceFeatures2(phys, &smif2);
        EXPECT(smi.shaderModuleIdentifier == VK_TRUE,
               "VK_EXT_shader_module_identifier feature queried true on 1.3");
    }
    {
        uint32_t m6v = 0;
        EXPECT(has_ext(dexts, "VK_KHR_maintenance6", &m6v) && m6v == 1,
               "1.1 profile advertises VK_KHR_maintenance6 at spec version 1");
        VkPhysicalDeviceMaintenance6FeaturesKHR m6{};
        m6.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 mf2{};
        mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mf2.pNext = &m6;
        vkGetPhysicalDeviceFeatures2(phys, &mf2);
        EXPECT(m6.maintenance6 == VK_TRUE,
               "1.1 profile reports maintenance6 feature true");
        VkPhysicalDeviceMaintenance6PropertiesKHR m6p{};
        m6p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 mp2{};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        mp2.pNext = &m6p;
        vkGetPhysicalDeviceProperties2(phys, &mp2);
        EXPECT(m6p.blockTexelViewCompatibleMultipleLayers == VK_FALSE &&
                   m6p.maxCombinedImageSamplerDescriptorCount == 1 &&
                   m6p.fragmentShadingRateClampCombinerInputs == VK_FALSE,
               "1.1 profile maintenance6 properties match default profile");
        VkDevice m6_ext_only = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, {"VK_KHR_maintenance6"}, nullptr,
                               &m6_ext_only));
        if (m6_ext_only) vkDestroyDevice(m6_ext_only, nullptr);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &m6;
            const void* pnext =
                nested ? static_cast<const void*>(&wrap)
                       : static_cast<const void*>(&m6);
            m6.maintenance6 = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(phys, {"VK_KHR_maintenance6"}, pnext,
                                   &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(phys, {}, pnext, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "1.1 nested maintenance6 feature requires "
                                   "the extension"
                                 : "1.1 direct maintenance6 feature requires "
                                   "the extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
        }
        m6.maintenance6 = static_cast<VkBool32>(2);
        VkDevice dbad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {"VK_KHR_maintenance6"}, &m6,
                                    &dbad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 non-boolean maintenance6 rejected");
        if (dbad) vkDestroyDevice(dbad, nullptr);
    }
    {
        uint32_t m7v = 0;
        EXPECT(has_ext(dexts, "VK_KHR_maintenance7", &m7v) && m7v == 1,
               "1.1 profile advertises VK_KHR_maintenance7 at spec version 1");
        VkPhysicalDeviceMaintenance7FeaturesKHR m7{};
        m7.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 mf2{};
        mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mf2.pNext = &m7;
        vkGetPhysicalDeviceFeatures2(phys, &mf2);
        EXPECT(m7.maintenance7 == VK_TRUE,
               "1.1 profile reports maintenance7 feature true");
        VkPhysicalDeviceMaintenance7PropertiesKHR m7p{};
        m7p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR;
        VkPhysicalDeviceLayeredApiPropertiesListKHR ll{};
        ll.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR;
        ll.pLayeredApis = nullptr;
        m7p.pNext = &ll;
        VkPhysicalDeviceProperties2 mp2{};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        mp2.pNext = &m7p;
        vkGetPhysicalDeviceProperties2(phys, &mp2);
        EXPECT(m7p.robustFragmentShadingRateAttachmentAccess == VK_FALSE &&
                   m7p.separateDepthStencilAttachmentAccess == VK_FALSE &&
                   m7p.maxDescriptorSetTotalUniformBuffersDynamic == 16 &&
                   m7p.maxDescriptorSetTotalStorageBuffersDynamic == 64 &&
                   m7p.maxDescriptorSetTotalBuffersDynamic == 80 &&
                   m7p.maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic ==
                       16 &&
                   m7p.maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic ==
                       64 &&
                   m7p.maxDescriptorSetUpdateAfterBindTotalBuffersDynamic == 80 &&
                   ll.layeredApiCount == 0,
               "1.1 profile maintenance7 properties and layered count match "
               "default profile");
        VkDevice m7_ext_only = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, {"VK_KHR_maintenance7"}, nullptr,
                               &m7_ext_only));
        if (m7_ext_only) vkDestroyDevice(m7_ext_only, nullptr);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &m7;
            const void* pnext =
                nested ? static_cast<const void*>(&wrap)
                       : static_cast<const void*>(&m7);
            m7.maintenance7 = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(phys, {"VK_KHR_maintenance7"}, pnext,
                                   &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(phys, {}, pnext, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "1.1 nested maintenance7 feature requires "
                                   "the extension"
                                 : "1.1 direct maintenance7 feature requires "
                                   "the extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
        }
        m7.maintenance7 = static_cast<VkBool32>(2);
        VkDevice dbad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {"VK_KHR_maintenance7"}, &m7,
                                    &dbad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 non-boolean maintenance7 rejected");
        if (dbad) vkDestroyDevice(dbad, nullptr);
    }
    {
        // VK_KHR_maintenance5 is visible on the Vulkan 1.3 profile (dependency
        // VK_VERSION_1_3); extension-only and extension+feature devices are
        // accepted, while feature true without the extension is refused.
        EXPECT(has_ext(dexts, "VK_KHR_maintenance5"),
               "1.3 profile advertises VK_KHR_maintenance5");
        VkPhysicalDeviceMaintenance5FeaturesKHR m5{};
        m5.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 mf2{};
        mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mf2.pNext = &m5;
        vkGetPhysicalDeviceFeatures2(phys, &mf2);
        EXPECT(m5.maintenance5 == VK_TRUE,
               "1.3 profile reports maintenance5 feature true");
        VkDevice d5 = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {"VK_KHR_maintenance5"}, nullptr,
                                    &d5),
                      VK_SUCCESS,
                      "1.3 extension-only maintenance5 device created");
        if (d5) vkDestroyDevice(d5, nullptr);
        m5.maintenance5 = VK_TRUE;
        d5 = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &m5, &d5),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "maintenance5 feature without extension rejected");
        if (d5) vkDestroyDevice(d5, nullptr);
        m5.maintenance5 = VK_FALSE;
        d5 = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {"VK_KHR_maintenance5"}, &m5, &d5),
                      VK_SUCCESS,
                      "maintenance5 extension with feature false device "
                      "created");
        if (d5) vkDestroyDevice(d5, nullptr);
    }
    {
        VkPhysicalDevicePipelinePropertiesFeaturesEXT pp{};
        pp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
        pp.pipelinePropertiesIdentifier = VK_FALSE;
        VkPhysicalDeviceFeatures2 ppf2{};
        ppf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        ppf2.pNext = &pp;
        vkGetPhysicalDeviceFeatures2(phys, &ppf2);
        EXPECT(pp.pipelinePropertiesIdentifier == VK_TRUE,
               "VK_EXT_pipeline_properties feature queried true on 1.3");
    }
    {
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pe{};
        pe.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        pe.pipelineExecutableInfo = VK_FALSE;
        VkPhysicalDeviceFeatures2 pef2{};
        pef2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        pef2.pNext = &pe;
        vkGetPhysicalDeviceFeatures2(phys, &pef2);
        EXPECT(pe.pipelineExecutableInfo == VK_TRUE,
               "VK_KHR_pipeline_executable_properties feature queried true "
               "on 1.3");
    }
    {
        VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT smf{};
        smf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT;
        smf.subpassMergeFeedback = VK_FALSE;
        VkPhysicalDeviceFeatures2 smff2{};
        smff2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        smff2.pNext = &smf;
        vkGetPhysicalDeviceFeatures2(phys, &smff2);
        EXPECT(smf.subpassMergeFeedback == VK_TRUE,
               "VK_EXT_subpass_merge_feedback feature queried true on 1.3");
        VkPhysicalDeviceShaderExpectAssumeFeaturesKHR ea{};
        ea.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
        ea.shaderExpectAssume = VK_FALSE;
        VkPhysicalDeviceFeatures2 eaf2{};
        eaf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        eaf2.pNext = &ea;
        vkGetPhysicalDeviceFeatures2(phys, &eaf2);
        EXPECT(ea.shaderExpectAssume == VK_TRUE,
               "VK_KHR_shader_expect_assume feature queried true on 1.3");
        VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR relaxed{};
        relaxed.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
        relaxed.shaderRelaxedExtendedInstruction = VK_FALSE;
        VkPhysicalDeviceFeatures2 relaxedf2{};
        relaxedf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        relaxedf2.pNext = &relaxed;
        vkGetPhysicalDeviceFeatures2(phys, &relaxedf2);
        EXPECT(relaxed.shaderRelaxedExtendedInstruction == VK_TRUE,
               "VK_KHR_shader_relaxed_extended_instruction feature queried "
               "true on 1.3");
        VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicated{};
        replicated.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
        replicated.shaderReplicatedComposites = VK_FALSE;
        VkPhysicalDeviceFeatures2 replicatedf2{};
        replicatedf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        replicatedf2.pNext = &replicated;
        vkGetPhysicalDeviceFeatures2(phys, &replicatedf2);
        EXPECT(replicated.shaderReplicatedComposites == VK_TRUE,
               "VK_EXT_shader_replicated_composites feature queried true on "
               "1.3");
        VkPhysicalDeviceShaderFloatControls2FeaturesKHR fc2_query{};
        fc2_query.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
        fc2_query.shaderFloatControls2 = VK_FALSE;
        VkPhysicalDeviceFeatures2 fc2f2{};
        fc2f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        fc2f2.pNext = &fc2_query;
        vkGetPhysicalDeviceFeatures2(phys, &fc2f2);
        EXPECT(fc2_query.shaderFloatControls2 == VK_TRUE,
               "VK_KHR_shader_float_controls2 feature queried true on 1.3");
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg{};
        wg.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
        wg.workgroupMemoryExplicitLayout = VK_FALSE;
        wg.workgroupMemoryExplicitLayoutScalarBlockLayout = VK_FALSE;
        wg.workgroupMemoryExplicitLayout8BitAccess = VK_TRUE;
        wg.workgroupMemoryExplicitLayout16BitAccess = VK_TRUE;
        VkPhysicalDeviceFeatures2 wgf2{};
        wgf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        wgf2.pNext = &wg;
        vkGetPhysicalDeviceFeatures2(phys, &wgf2);
        EXPECT(wg.workgroupMemoryExplicitLayout == VK_TRUE &&
                   wg.workgroupMemoryExplicitLayoutScalarBlockLayout ==
                       VK_TRUE &&
                   wg.workgroupMemoryExplicitLayout8BitAccess == VK_FALSE &&
                   wg.workgroupMemoryExplicitLayout16BitAccess == VK_FALSE,
               "workgroup explicit layout features queried truthful on 1.3");
        VkPhysicalDeviceLineRasterizationFeaturesKHR lr{};
        lr.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
        lr.rectangularLines = VK_FALSE;
        VkPhysicalDeviceFeatures2 lrf2{};
        lrf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        lrf2.pNext = &lr;
        vkGetPhysicalDeviceFeatures2(phys, &lrf2);
        EXPECT(lr.rectangularLines == VK_TRUE &&
                   lr.bresenhamLines == VK_FALSE &&
                   lr.smoothLines == VK_FALSE &&
                   lr.stippledRectangularLines == VK_FALSE &&
                   lr.stippledBresenhamLines == VK_FALSE &&
                   lr.stippledSmoothLines == VK_FALSE,
               "line features queried truthful on 1.3");
        VkPhysicalDeviceLineRasterizationPropertiesKHR lrp{};
        lrp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 lrp2{};
        lrp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        lrp2.pNext = &lrp;
        vkGetPhysicalDeviceProperties2(phys, &lrp2);
        EXPECT(lrp.lineSubPixelPrecisionBits == 4,
               "lineSubPixelPrecisionBits queried 4 on 1.3");
        VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR gpq{};
        gpq.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 gpqf2{};
        gpqf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        gpqf2.pNext = &gpq;
        vkGetPhysicalDeviceFeatures2(phys, &gpqf2);
        EXPECT(gpq.globalPriorityQuery == VK_TRUE,
               "globalPriorityQuery feature queried true on 1.3");
        VkPhysicalDeviceGlobalPriorityQueryFeaturesEXT gpqe{};
        gpqe.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 gpqef2{};
        gpqef2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        gpqef2.pNext = &gpqe;
        vkGetPhysicalDeviceFeatures2(phys, &gpqef2);
        EXPECT(gpqe.globalPriorityQuery == VK_TRUE,
               "globalPriorityQuery EXT alias queried true on 1.3");
        VkQueueFamilyGlobalPriorityPropertiesKHR gprop{};
        gprop.sType =
            VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR;
        VkQueueFamilyProperties2 gqf{};
        gqf.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
        gqf.pNext = &gprop;
        uint32_t gqc = 1;
        vkGetPhysicalDeviceQueueFamilyProperties2(phys, &gqc, &gqf);
        bool g_unused_zero = true;
        for (uint32_t i = 1; i < VK_MAX_GLOBAL_PRIORITY_SIZE_KHR; ++i)
            if (gprop.priorities[i] != 0) g_unused_zero = false;
        EXPECT(gqc == 1 && gprop.priorityCount == 1 &&
                   gprop.priorities[0] ==
                       VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR &&
                   g_unused_zero,
               "queue family reports only MEDIUM global priority with zeroed "
               "unused slots");
        VkQueueFamilyGlobalPriorityPropertiesEXT gprope{};
        gprope.sType =
            VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_EXT;
        VkQueueFamilyProperties2 gqfe{};
        gqfe.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
        gqfe.pNext = &gprope;
        uint32_t gqce = 1;
        vkGetPhysicalDeviceQueueFamilyProperties2(phys, &gqce, &gqfe);
        EXPECT(gprope.priorityCount == 1 &&
                   gprope.priorities[0] ==
                       VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_EXT,
               "EXT global priority property alias agrees with KHR");
    }
    {
        VkPhysicalDeviceDepthClampZeroOneFeaturesEXT dczo{};
        dczo.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
        dczo.depthClampZeroOne = VK_FALSE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &dczo;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(dczo.depthClampZeroOne == VK_TRUE,
               "depthClampZeroOne feature queried true on 1.3 for the "
               "EXT/KHR aliased structure");
    }
    {
        VkPhysicalDeviceDepthClampControlFeaturesEXT dcc{};
        dcc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT;
        dcc.depthClampControl = VK_FALSE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &dcc;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(dcc.depthClampControl == VK_TRUE,
               "depthClampControl feature queried true on 1.3");
    }
    {
        VkPhysicalDeviceYcbcrImageArraysFeaturesEXT yia{};
        yia.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
        yia.ycbcrImageArrays = VK_FALSE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &yia;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(yia.ycbcrImageArrays == VK_TRUE,
               "ycbcrImageArrays feature queried true on 1.3");
    }
    {
        VkPhysicalDeviceASTCDecodeFeaturesEXT ad{};
        ad.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
        ad.decodeModeSharedExponent = VK_TRUE;
        VkPhysicalDeviceFeatures2 adf2{};
        adf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        adf2.pNext = &ad;
        vkGetPhysicalDeviceFeatures2(phys, &adf2);
        EXPECT(ad.decodeModeSharedExponent == VK_FALSE,
               "VK_EXT_astc_decode_mode shared-exponent feature false on 1.3");
        VkDevice ad_ext_only = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, {"VK_EXT_astc_decode_mode"}, nullptr,
                               &ad_ext_only));
        if (ad_ext_only) vkDestroyDevice(ad_ext_only, nullptr);
        ad.decodeModeSharedExponent = VK_TRUE;
        VkDevice ad_bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {"VK_EXT_astc_decode_mode"}, &ad,
                                    &ad_bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported decodeModeSharedExponent refused on 1.3");
        if (ad_bad) vkDestroyDevice(ad_bad, nullptr);
        ad.decodeModeSharedExponent = static_cast<VkBool32>(2);
        ad_bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {"VK_EXT_astc_decode_mode"}, &ad,
                                    &ad_bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "non-boolean decodeModeSharedExponent refused on 1.3");
        if (ad_bad) vkDestroyDevice(ad_bad, nullptr);
    }
    {
        VkImageFormatProperties ifp{};
        const VkImageUsageFlags vol_usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
                VK_IMAGE_TILING_LINEAR, vol_usage,
                VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &ifp),
            VK_SUCCESS,
            "3D 2D-view-compatible sampled/transfer query accepted");
        EXPECT(ifp.maxExtent.depth == 256 && ifp.maxArrayLayers == 1 &&
                   ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
               "3D 2D-view-compatible query reports volume limits");
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
                VK_IMAGE_TILING_LINEAR,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &ifp),
            VK_SUCCESS,
            "3D 2D-view-compatible storage query accepted");
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
                VK_IMAGE_TILING_LINEAR,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &ifp),
            VK_ERROR_FORMAT_NOT_SUPPORTED,
            "3D 2D-view-compatible query rejects unsupported attachment usage");
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
                VK_IMAGE_TILING_LINEAR,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
                    VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT,
                &ifp),
            VK_SUCCESS,
            "3D both-slice-flags attachment query accepted");
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_LINEAR, vol_usage,
                VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &ifp),
            VK_ERROR_FORMAT_NOT_SUPPORTED,
            "2D image with 2D-view-compatible flag query rejected");
    }
    EXPECT(!has_ext(dexts, "VK_KHR_cooperative_matrix"),
           "cooperative matrix is not advertised");
    {
        VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR rot{};
        rot.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR;
        VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR ucf{};
        ucf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR;
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxreconv{};
        maxreconv.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
        VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT plr{};
        plr.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT;
        VkPhysicalDeviceDepthBiasControlFeaturesEXT dbc{};
        dbc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &rot;
        rot.pNext = &ucf;
        ucf.pNext = &maxreconv;
        maxreconv.pNext = &plr;
        plr.pNext = &dbc;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(rot.shaderSubgroupRotate == VK_TRUE &&
                   rot.shaderSubgroupRotateClustered == VK_TRUE,
               "subgroup rotate feature struct reports both bits true");
        EXPECT(ucf.shaderSubgroupUniformControlFlow == VK_TRUE,
               "shaderSubgroupUniformControlFlow feature struct reports true");
        EXPECT(maxreconv.shaderMaximalReconvergence == VK_TRUE,
               "shaderMaximalReconvergence feature struct reports true");
        EXPECT(plr.primitiveTopologyListRestart == VK_TRUE &&
                   plr.primitiveTopologyPatchListRestart == VK_FALSE,
               "list restart feature reports list true and patch-list false");
        EXPECT(dbc.depthBiasControl == VK_TRUE &&
                   dbc.leastRepresentableValueForceUnormRepresentation ==
                       VK_TRUE &&
                   dbc.floatRepresentation == VK_TRUE &&
                   dbc.depthBiasExact == VK_TRUE,
               "depth bias control feature struct reports all four bits true");
    }

    // Proc-addr global table cases for a non-NULL instance.
    EXPECT(vkGetInstanceProcAddr(inst, "vkCreateInstance") == nullptr,
           "global vkCreateInstance is null with a non-NULL instance");
    EXPECT(vkGetInstanceProcAddr(inst, "vkEnumerateInstanceVersion") ==
               nullptr,
           "global vkEnumerateInstanceVersion is null with a non-NULL "
           "instance");
    EXPECT(vkGetInstanceProcAddr(inst, "vkEnumerateInstanceExtensionProperties") ==
               nullptr,
           "global instance-extension enumeration is null with an instance");
    EXPECT(vkGetInstanceProcAddr(inst, "vkGetInstanceProcAddr") != nullptr,
           "vkGetInstanceProcAddr resolves with a non-NULL instance");
    EXPECT(vkGetInstanceProcAddr(nullptr, "vkCreateInstance") != nullptr &&
               vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion") !=
                   nullptr &&
               vkGetInstanceProcAddr(nullptr, "vkGetInstanceProcAddr") !=
                   nullptr,
           "global commands resolve with a NULL instance on API 1.3");
    EXPECT(vkGetInstanceProcAddr(nullptr, "vkGetDeviceProcAddr") == nullptr &&
               vkGetInstanceProcAddr(nullptr, "vkCreateBuffer") == nullptr,
           "dispatchable commands do not resolve with a NULL instance");
    EXPECT(vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2") !=
               nullptr,
           "core 1.1 features2 resolves");
    EXPECT(vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2KHR") ==
               nullptr,
           "KHR features2 alias is null when its instance extension is not "
           "enabled");
    EXPECT(vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2KHR") ==
               nullptr,
           "KHR properties2 alias is null when its instance extension is not "
           "enabled");
    EXPECT(vkGetInstanceProcAddr(
               inst, "vkGetPhysicalDeviceExternalFencePropertiesKHR") ==
               nullptr,
           "KHR external fence capability query is null when its extension is "
           "not enabled");
    EXPECT(vkGetInstanceProcAddr(
               inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR") ==
               nullptr,
           "hidden cooperative-matrix physical query does not resolve");
    EXPECT(vkGetInstanceProcAddr(inst, "vkCmdPushDescriptorSetKHR") != nullptr,
           "available device-extension command resolves through the instance");
    EXPECT(vkGetInstanceProcAddr(inst, "vkSomeName") == nullptr &&
               vkGetInstanceProcAddr(inst, "vkNonexistingKHR") == nullptr,
           "unknown entry points resolve to null");

    // ---- Device entry points: core names vs disabled aliases ------------
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(create_device(phys, {}, nullptr, &dev));
    if (dev) {
        for (const char* name : {
                 "vkGetDeviceProcAddr", "vkCreateBuffer", "vkBindBufferMemory2",
                 "vkCmdBindVertexBuffers2", "vkResetQueryPool",
                 "vkCreatePrivateDataSlot", "vkGetDeviceBufferMemoryRequirements",
                 "vkCreateRenderPass2", "vkGetSemaphoreCounterValue"})
            EXPECT(vkGetDeviceProcAddr(dev, name) != nullptr, name);
        for (const char* name : {
                 "vkBindBufferMemory2KHR", "vkCreateSamplerYcbcrConversionKHR",
                 "vkGetSemaphoreCounterValueKHR", "vkResetQueryPoolEXT",
                 "vkCreatePrivateDataSlotEXT",
                 "vkGetDeviceBufferMemoryRequirementsKHR",
                 "vkCmdPushDescriptorSetKHR",
                 "vkCmdPushDescriptorSetWithTemplateKHR",
                 "vkCmdSetDepthBias2EXT",
                 "vkGetShaderModuleIdentifierEXT",
                 "vkGetShaderModuleCreateInfoIdentifierEXT",
                 "vkTrimCommandPoolKHR"})
            EXPECT(vkGetDeviceProcAddr(dev, name) == nullptr, name);
        EXPECT(vkGetDeviceProcAddr(dev, "vkCreateInstance") == nullptr &&
                   vkGetDeviceProcAddr(dev, "vkGetInstanceProcAddr") ==
                       nullptr &&
                   vkGetDeviceProcAddr(dev, "vkGetPhysicalDeviceFeatures2") ==
                       nullptr &&
                   vkGetDeviceProcAddr(dev, "vkSomeName") == nullptr,
               "non-device/global/unknown names are null from device proc "
               "addr");
        vkDestroyDevice(dev, nullptr);
    }
    // Enabling all advertised device extensions satisfies every dependency
    // and exposes all extension entry points.
    {
        std::vector<const char*> all;
        for (const VkExtensionProperties& e : dexts) all.push_back(e.extensionName);
        VkDevice all_dev = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, all, nullptr, &all_dev));
        if (all_dev) {
            for (const char* name : {
                     "vkBindBufferMemory2KHR", "vkCreateSamplerYcbcrConversionKHR",
                     "vkGetSemaphoreCounterValueKHR", "vkResetQueryPoolEXT",
                     "vkCreatePrivateDataSlotEXT",
                     "vkGetDeviceBufferMemoryRequirementsKHR",
                     "vkCmdPushDescriptorSetKHR",
                     "vkCmdPushDescriptorSetWithTemplateKHR",
                     "vkCmdSetDepthBias2EXT",
                     "vkGetShaderModuleIdentifierEXT",
                     "vkGetShaderModuleCreateInfoIdentifierEXT",
                     "vkTrimCommandPoolKHR", "vkDestroyPrivateDataSlotEXT",
                     "vkSetPrivateDataEXT", "vkGetPrivateDataEXT",
                     "vkGetDeviceImageMemoryRequirementsKHR",
                     "vkGetDeviceImageSparseMemoryRequirementsKHR",
                     "vkCreateRenderPass2KHR", "vkCmdBeginRenderPass2KHR",
                     "vkCmdNextSubpass2KHR", "vkCmdEndRenderPass2KHR"})
                EXPECT(vkGetDeviceProcAddr(all_dev, name) != nullptr, name);
            vkDestroyDevice(all_dev, nullptr);
        }
    }
    vkDestroyInstance(inst, nullptr);

    // Instance with properties2 extension enabled exposes KHR alias.
    {
        VkInstance i = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_3,
            {"VK_KHR_get_physical_device_properties2",
             "VK_KHR_external_fence_capabilities"},
            &i));
        if (i) {
            EXPECT(vkGetInstanceProcAddr(i, "vkGetPhysicalDeviceProperties2") !=
                       nullptr &&
                       vkGetInstanceProcAddr(
                           i, "vkGetPhysicalDeviceProperties2KHR") != nullptr,
                   "properties2 core and enabled KHR alias resolve");
            EXPECT(vkGetInstanceProcAddr(
                       i, "vkGetPhysicalDeviceExternalFencePropertiesKHR") !=
                       nullptr,
                   "enabled external fence capability alias resolves");
            vkDestroyInstance(i, nullptr);
        }
    }

    // ---- Extension dependency validation --------------------------------
    {
        VkInstance bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_instance(
                          VK_API_VERSION_1_0,
                          {"VK_KHR_external_memory_capabilities"}, &bad),
                      VK_ERROR_EXTENSION_NOT_PRESENT,
                      "1.0 memory capabilities requires properties2 or 1.1");
        EXPECT(bad == VK_NULL_HANDLE, "failed instance creation yields null");
    }
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2",
             "VK_KHR_external_memory_capabilities"},
            &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {"VK_KHR_external_memory_fd"},
                                        nullptr, &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 external_memory_fd requires external_memory");
            VkDevice dchain = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_KHR_external_memory", "VK_KHR_external_memory_fd"},
                nullptr, &dchain));
            if (dchain) vkDestroyDevice(dchain, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
    }
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {"VK_KHR_imageless_framebuffer"},
                                        nullptr, &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 imageless framebuffer requires maintenance2 and "
                          "image_format_list");
            VkDevice dchain = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10,
                {"VK_KHR_imageless_framebuffer", "VK_KHR_maintenance2",
                 "VK_KHR_image_format_list"},
                nullptr, &dchain));
            if (dchain) vkDestroyDevice(dchain, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
    }
    // VK_EXT_primitive_topology_list_restart dependency: a 1.0 instance
    // without get_physical_device_properties2 rejects the extension, while
    // enabling properties2 permits device creation with the list feature.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10,
                              {"VK_EXT_primitive_topology_list_restart"},
                              nullptr, &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 list-restart extension requires properties2 or "
                          "Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT plr{};
            plr.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT;
            plr.primitiveTopologyListRestart = VK_TRUE;
            VkDevice d = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_primitive_topology_list_restart"}, &plr, &d));
            if (d) vkDestroyDevice(d, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &plr, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "list feature requires its extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT patch{};
            patch.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT;
            patch.primitiveTopologyListRestart = VK_TRUE;
            patch.primitiveTopologyPatchListRestart = VK_TRUE;
            VkDevice dpatch = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10,
                              {"VK_EXT_primitive_topology_list_restart"},
                              &patch, &dpatch),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "primitiveTopologyPatchListRestart rejected");
            if (dpatch) vkDestroyDevice(dpatch, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }

    // VK_EXT_rgba10x6_formats dependency: (VK_KHR_sampler_ycbcr_conversion)
    // OR Vulkan 1.1.  A Vulkan 1.0 instance without the sampler_ycbcr
    // conversion extension rejects enabling it.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_rgba10x6_formats"}, nullptr,
                              &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 rgba10x6 extension requires "
                          "VK_KHR_sampler_ycbcr_conversion or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
    }
    // VK_EXT_ycbcr_image_arrays dependency: (VK_KHR_sampler_ycbcr_conversion)
    // OR Vulkan 1.1.  The 1.0 dependency closure (properties2, maintenance1,
    // bind_memory2, get_memory_requirements2 and sampler_ycbcr_conversion)
    // enables it, while the bare 1.0 instance rejects it loudly.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_ycbcr_image_arrays"}, nullptr,
                              &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 ycbcr image arrays extension requires "
                          "VK_KHR_sampler_ycbcr_conversion or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10k = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10k));
        if (i10k) {
            VkPhysicalDevice p10 = get_single_phys(i10k);
            const std::vector<const char*> closure = {
                "VK_KHR_maintenance1", "VK_KHR_bind_memory2",
                "VK_KHR_get_memory_requirements2",
                "VK_KHR_sampler_ycbcr_conversion",
                "VK_EXT_ycbcr_image_arrays"};
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(p10, closure, nullptr, &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            VkPhysicalDeviceYcbcrImageArraysFeaturesEXT yia{};
            yia.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
            yia.ycbcrImageArrays = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(p10, closure, &yia, &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            // Feature true without enabling its own extension is refused.
            const std::vector<const char*> no_yia = {
                "VK_KHR_maintenance1", "VK_KHR_bind_memory2",
                "VK_KHR_get_memory_requirements2",
                "VK_KHR_sampler_ycbcr_conversion"};
            VkDevice dfeature = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, no_yia, &yia, &dfeature),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "ycbcrImageArrays feature requires the extension");
            if (dfeature) vkDestroyDevice(dfeature, nullptr);
            vkDestroyInstance(i10k, nullptr);
        }
    }
    // VK_EXT_depth_clip_control dependency: properties2 or Vulkan 1.1 is
    // required, and the depthClipControl feature requires its extension.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_depth_clip_control"}, nullptr,
                              &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 depth-clip-control extension requires "
                          "properties2 or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkPhysicalDeviceDepthClipControlFeaturesEXT dcc{};
            dcc.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
            dcc.depthClipControl = VK_TRUE;
            VkDevice d = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_depth_clip_control"}, &dcc, &d));
            if (d) vkDestroyDevice(d, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &dcc, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "depthClipControl feature requires its extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_depth_clamp_zero_one / VK_KHR_depth_clamp_zero_one dependency:
    // properties2 or Vulkan 1.1, with direct/nested feature gating and
    // extension-only acceptance.
    {
        for (const char* dczo_ext_name :
             {"VK_EXT_depth_clamp_zero_one", "VK_KHR_depth_clamp_zero_one"}) {
            VkInstance i10 = VK_NULL_HANDLE;
            VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
            if (i10) {
                VkPhysicalDevice p10 = get_single_phys(i10);
                VkDevice dmiss = VK_NULL_HANDLE;
                EXPECT_RESULT(
                    create_device(p10, {dczo_ext_name}, nullptr, &dmiss),
                    VK_ERROR_FEATURE_NOT_PRESENT,
                    "1.0 depth-clamp-zero-one extension requires properties2 "
                    "or Vulkan 1.1");
                if (dmiss) vkDestroyDevice(dmiss, nullptr);
                vkDestroyInstance(i10, nullptr);
            }
            VkInstance i10p = VK_NULL_HANDLE;
            VK_CHECK(create_instance(
                VK_API_VERSION_1_0,
                {"VK_KHR_get_physical_device_properties2"}, &i10p));
            if (i10p) {
                VkPhysicalDevice p10 = get_single_phys(i10p);
                VkDevice dextonly = VK_NULL_HANDLE;
                VK_CHECK(create_device(p10, {dczo_ext_name}, nullptr,
                                       &dextonly));
                if (dextonly) vkDestroyDevice(dextonly, nullptr);
                VkPhysicalDeviceDepthClampZeroOneFeaturesEXT f{};
                f.sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
                f.depthClampZeroOne = VK_TRUE;
                VkPhysicalDeviceFeatures2 f2{};
                f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                f2.pNext = &f;
                vkGetPhysicalDeviceFeatures2(p10, &f2);
                EXPECT(f.depthClampZeroOne == VK_TRUE,
                       "1.0 properties2 reports depthClampZeroOne true");
                VkDevice dfull = VK_NULL_HANDLE;
                VK_CHECK(create_device(p10, {dczo_ext_name}, &f2, &dfull));
                if (dfull) vkDestroyDevice(dfull, nullptr);
                VkDevice dnoext = VK_NULL_HANDLE;
                EXPECT_RESULT(create_device(p10, {}, &f, &dnoext),
                              VK_ERROR_FEATURE_NOT_PRESENT,
                              "depthClampZeroOne feature requires the "
                              "extension");
                if (dnoext) vkDestroyDevice(dnoext, nullptr);
                vkDestroyInstance(i10p, nullptr);
            }
        }
    }
    // VK_EXT_depth_clamp_control dependency: properties2 or Vulkan 1.1,
    // direct/nested feature gating, extension-only acceptance and command
    // entry point resolution.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(p10, {"VK_EXT_depth_clamp_control"}, nullptr,
                              &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 depth-clamp-control extension requires properties2 or "
                "Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(p10, {"VK_EXT_depth_clamp_control"},
                                   nullptr, &dextonly));
            if (dextonly) {
                EXPECT(vkGetDeviceProcAddr(
                           dextonly, "vkCmdSetDepthClampRangeEXT") != nullptr,
                       "1.0 properties2 depth-clamp-control command resolves "
                       "with extension");
                vkDestroyDevice(dextonly, nullptr);
            }
            for (bool nested : {false, true}) {
                VkPhysicalDeviceDepthClampControlFeaturesEXT f{};
                f.sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT;
                f.depthClampControl = VK_TRUE;
                VkPhysicalDeviceFeatures2 f2{};
                f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                f2.pNext = &f;
                VkPhysicalDeviceFeatures2 query{};
                query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                query.pNext = &f;
                vkGetPhysicalDeviceFeatures2(p10, &query);
                EXPECT(f.depthClampControl == VK_TRUE,
                       "1.0 properties2 reports depthClampControl true");
                const void* pnext =
                    nested ? static_cast<const void*>(&f2)
                           : static_cast<const void*>(&f);
                VkDevice dfull = VK_NULL_HANDLE;
                VK_CHECK(create_device(p10, {"VK_EXT_depth_clamp_control"},
                                       pnext, &dfull));
                if (dfull) vkDestroyDevice(dfull, nullptr);
                VkDevice dnoext = VK_NULL_HANDLE;
                EXPECT_RESULT(create_device(p10, {}, pnext, &dnoext),
                              VK_ERROR_FEATURE_NOT_PRESENT,
                              nested
                                  ? "nested depthClampControl feature "
                                    "requires the extension"
                                  : "direct depthClampControl feature "
                                    "requires the extension");
                if (dnoext) vkDestroyDevice(dnoext, nullptr);
            }
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_discard_rectangles dependency: properties2 or Vulkan 1.1.
    // Featureless extension; 1.0 without properties2 rejects it, while the
    // properties2 closure accepts extension-only devices, resolves all v2
    // commands and reports maxDiscardRectangles = 4.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(p10, {"VK_EXT_discard_rectangles"}, nullptr,
                              &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 discard-rectangles extension requires properties2 or "
                "Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkPhysicalDeviceDiscardRectanglePropertiesEXT drp{};
            drp.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 dp2{};
            dp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            dp2.pNext = &drp;
            vkGetPhysicalDeviceProperties2(p10, &dp2);
            EXPECT(drp.maxDiscardRectangles == 4,
                   "1.0 properties2 reports maxDiscardRectangles 4");
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(p10, {"VK_EXT_discard_rectangles"},
                                   nullptr, &dextonly));
            if (dextonly) {
                for (const char* cmd :
                     {"vkCmdSetDiscardRectangleEXT",
                      "vkCmdSetDiscardRectangleEnableEXT",
                      "vkCmdSetDiscardRectangleModeEXT"})
                    EXPECT(vkGetDeviceProcAddr(dextonly, cmd) != nullptr,
                           (std::string("1.0 properties2 discard command "
                                        "resolves: ") +
                            cmd)
                               .c_str());
                vkDestroyDevice(dextonly, nullptr);
            }
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_non_seamless_cube_map dependency: properties2 or Vulkan 1.1.
    // 1.0 without properties2 rejects it; with properties2 the feature query
    // is true, extension-only and extension+feature devices are accepted and
    // the feature without the extension is refused.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(p10, {"VK_EXT_non_seamless_cube_map"}, nullptr,
                              &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 non-seamless cube map extension requires properties2 or "
                "Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT f{};
            f.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
            VkPhysicalDeviceFeatures2 query{};
            query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            query.pNext = &f;
            vkGetPhysicalDeviceFeatures2(p10, &query);
            EXPECT(f.nonSeamlessCubeMap == VK_TRUE,
                   "1.0 properties2 reports nonSeamlessCubeMap true");
            for (bool nested : {false, true}) {
                f.nonSeamlessCubeMap = VK_TRUE;
                VkPhysicalDeviceFeatures2 f2{};
                f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                f2.pNext = &f;
                const void* pnext =
                    nested ? static_cast<const void*>(&f2)
                           : static_cast<const void*>(&f);
                VkDevice dfull = VK_NULL_HANDLE;
                VK_CHECK(create_device(p10,
                                       {"VK_EXT_non_seamless_cube_map"},
                                       pnext, &dfull));
                if (dfull) vkDestroyDevice(dfull, nullptr);
                VkDevice dnoext = VK_NULL_HANDLE;
                EXPECT_RESULT(create_device(p10, {}, pnext, &dnoext),
                              VK_ERROR_FEATURE_NOT_PRESENT,
                              nested ? "nested nonSeamlessCubeMap feature "
                                       "requires the extension"
                                     : "direct nonSeamlessCubeMap feature "
                                       "requires the extension");
                if (dnoext) vkDestroyDevice(dnoext, nullptr);
            }
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(p10, {"VK_EXT_non_seamless_cube_map"},
                                   nullptr, &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            f.nonSeamlessCubeMap = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10,
                                        {"VK_EXT_non_seamless_cube_map"},
                                        &f, &dbad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-boolean nonSeamlessCubeMap rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_legacy_vertex_attributes dependency: requires the
    // VK_EXT_vertex_input_dynamic_state extension (which in turn requires
    // properties2 or Vulkan 1.1).  Direct/nested feature gating, boolean
    // validation, extension-only devices and property visibility are checked.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(p10,
                              {"VK_EXT_legacy_vertex_attributes",
                               "VK_EXT_vertex_input_dynamic_state"},
                              nullptr, &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 legacy vertex attributes requires properties2 or "
                "Vulkan 1.1 through its dependency");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT f{};
            f.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT;
            VkPhysicalDeviceFeatures2 query{};
            query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            query.pNext = &f;
            vkGetPhysicalDeviceFeatures2(p10, &query);
            EXPECT(f.legacyVertexAttributes == VK_TRUE,
                   "1.0 properties2 reports legacyVertexAttributes true");
            VkPhysicalDeviceLegacyVertexAttributesPropertiesEXT prop{};
            prop.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &prop;
            vkGetPhysicalDeviceProperties2(p10, &p2);
            EXPECT(prop.nativeUnalignedPerformance == VK_FALSE,
                   "1.0 properties2 reports nativeUnalignedPerformance "
                   "false");
            for (bool nested : {false, true}) {
                f.legacyVertexAttributes = VK_TRUE;
                VkPhysicalDeviceFeatures2 f2{};
                f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                f2.pNext = &f;
                const void* pnext =
                    nested ? static_cast<const void*>(&f2)
                           : static_cast<const void*>(&f);
                VkDevice dfull = VK_NULL_HANDLE;
                VK_CHECK(create_device(
                    p10,
                    {"VK_EXT_legacy_vertex_attributes",
                     "VK_EXT_vertex_input_dynamic_state"},
                    pnext, &dfull));
                if (dfull) vkDestroyDevice(dfull, nullptr);
                VkDevice dnoext = VK_NULL_HANDLE;
                EXPECT_RESULT(create_device(p10, {}, pnext, &dnoext),
                              VK_ERROR_FEATURE_NOT_PRESENT,
                              nested ? "nested legacyVertexAttributes "
                                       "requires extension"
                                     : "direct legacyVertexAttributes "
                                       "requires extension");
                if (dnoext) vkDestroyDevice(dnoext, nullptr);
                VkDevice dnodep = VK_NULL_HANDLE;
                EXPECT_RESULT(create_device(
                                  p10,
                                  {"VK_EXT_legacy_vertex_attributes"},
                                  pnext, &dnodep),
                              VK_ERROR_FEATURE_NOT_PRESENT,
                              nested ? "nested legacyVertexAttributes "
                                       "requires dynamic vertex input "
                                       "dependency"
                                     : "direct legacyVertexAttributes "
                                       "requires dynamic vertex input "
                                       "dependency");
                if (dnodep) vkDestroyDevice(dnodep, nullptr);
            }
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10,
                {"VK_EXT_legacy_vertex_attributes",
                 "VK_EXT_vertex_input_dynamic_state"},
                nullptr, &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            f.legacyVertexAttributes = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10,
                              {"VK_EXT_legacy_vertex_attributes",
                               "VK_EXT_vertex_input_dynamic_state"},
                              &f, &dbad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-boolean legacyVertexAttributes rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_image_robustness dependency: properties2 or Vulkan 1.1 is
    // required.  On 1.0 without properties2 the extension is rejected; with
    // properties2 both extension-only and extension+feature devices are
    // accepted, while the feature without the extension is refused.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_image_robustness"}, nullptr,
                              &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 image-robustness extension requires "
                          "properties2 or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkPhysicalDeviceImageRobustnessFeaturesEXT ir{};
            ir.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
            ir.robustImageAccess = VK_TRUE;
            VkDevice d = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_image_robustness"}, &ir, &d));
            if (d) vkDestroyDevice(d, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &ir, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 robustImageAccess feature requires its "
                          "extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_image_robustness"}, nullptr, &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            ir.robustImageAccess = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_image_robustness"}, &ir, &dbad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-boolean robustImageAccess rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_KHR_shader_expect_assume dependency: properties2 or Vulkan 1.1.
    // A 1.0 instance without properties2 rejects the extension; with
    // properties2 extension-only and extension+feature devices are created
    // while requesting the feature without the extension or passing a
    // non-boolean value is refused loudly.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_KHR_shader_expect_assume"}, nullptr, &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 shader-expect-assume extension requires properties2 or "
                "Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_KHR_shader_expect_assume"}, nullptr, &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            VkPhysicalDeviceShaderExpectAssumeFeaturesKHR ea{};
            ea.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
            ea.shaderExpectAssume = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_KHR_shader_expect_assume"}, &ea, &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &ea, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "shaderExpectAssume feature requires the extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            ea.shaderExpectAssume = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(p10, {"VK_KHR_shader_expect_assume"}, &ea,
                              &dbad),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "non-boolean shaderExpectAssume rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_KHR_shader_relaxed_extended_instruction dependency: properties2 or
    // Vulkan 1.1.  A 1.0 instance without properties2 rejects the extension;
    // with properties2 extension-only and extension+feature devices are
    // created while missing extension and non-boolean values are refused.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10,
                    {"VK_KHR_shader_relaxed_extended_instruction"},
                    nullptr, &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 shader-relaxed-extended-instruction extension requires "
                "properties2 or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10,
                {"VK_KHR_shader_relaxed_extended_instruction"}, nullptr,
                &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR rl{};
            rl.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
            rl.shaderRelaxedExtendedInstruction = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10,
                {"VK_KHR_shader_relaxed_extended_instruction"}, &rl,
                &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &rl, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "shaderRelaxedExtendedInstruction feature requires "
                          "the extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            rl.shaderRelaxedExtendedInstruction = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10,
                    {"VK_KHR_shader_relaxed_extended_instruction"}, &rl,
                    &dbad),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "non-boolean shaderRelaxedExtendedInstruction rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_shader_replicated_composites dependency: properties2 or Vulkan
    // 1.1.  A 1.0 instance without properties2 rejects the extension; with
    // properties2 extension-only and extension+feature devices are created
    // while missing extension and non-boolean values are refused.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_shader_replicated_composites"}, nullptr,
                    &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 shader-replicated-composites extension requires "
                "properties2 or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            const auto rep_exts = enumerate_device_exts(p10);
            EXPECT(has_ext(rep_exts, "VK_EXT_shader_replicated_composites"),
                   "1.0 with properties2 advertises "
                   "VK_EXT_shader_replicated_composites");
            VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT rq{};
            rq.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
            VkPhysicalDeviceFeatures2 rq2{};
            rq2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            rq2.pNext = &rq;
            vkGetPhysicalDeviceFeatures2(p10, &rq2);
            EXPECT(rq.shaderReplicatedComposites == VK_TRUE,
                   "1.0 with properties2 reports shaderReplicatedComposites "
                   "true");
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_shader_replicated_composites"}, nullptr,
                &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT rc{};
            rc.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
            rc.shaderReplicatedComposites = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_shader_replicated_composites"}, &rc, &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &rc, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "shaderReplicatedComposites feature requires the "
                          "extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            rc.shaderReplicatedComposites = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_shader_replicated_composites"}, &rc,
                    &dbad),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "non-boolean shaderReplicatedComposites rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_KHR_workgroup_memory_explicit_layout dependency: properties2 or
    // Vulkan 1.1.  A 1.0 instance without properties2 rejects the extension;
    // with properties2 extension-only and extension+feature devices are
    // created while missing extension, non-boolean values and unsupported
    // 8/16-bit feature bits are refused loudly.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_KHR_workgroup_memory_explicit_layout"}, nullptr,
                    &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 workgroup explicit layout extension requires "
                "properties2 or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_KHR_workgroup_memory_explicit_layout"}, nullptr,
                &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg{};
            wg.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
            wg.workgroupMemoryExplicitLayout = VK_TRUE;
            wg.workgroupMemoryExplicitLayoutScalarBlockLayout = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_KHR_workgroup_memory_explicit_layout"}, &wg,
                &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &wg, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "workgroup explicit layout features require the "
                          "extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            wg.workgroupMemoryExplicitLayoutScalarBlockLayout =
                static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_KHR_workgroup_memory_explicit_layout"}, &wg,
                    &dbad),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "non-boolean workgroup explicit layout feature rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            wg.workgroupMemoryExplicitLayoutScalarBlockLayout = VK_TRUE;
            wg.workgroupMemoryExplicitLayout8BitAccess = VK_TRUE;
            VkDevice d8 = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_KHR_workgroup_memory_explicit_layout"}, &wg,
                    &d8),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "workgroupMemoryExplicitLayout8BitAccess rejected as "
                "unsupported");
            if (d8) vkDestroyDevice(d8, nullptr);
            wg.workgroupMemoryExplicitLayout8BitAccess = VK_FALSE;
            wg.workgroupMemoryExplicitLayout16BitAccess = VK_TRUE;
            VkDevice d16 = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_KHR_workgroup_memory_explicit_layout"}, &wg,
                    &d16),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "workgroupMemoryExplicitLayout16BitAccess rejected as "
                "unsupported");
            if (d16) vkDestroyDevice(d16, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_shader_module_identifier dependency:
    // (properties2 or Vulkan 1.1) AND (pipeline_creation_cache_control or
    // Vulkan 1.3).  A 1.0 instance needs both properties2 and
    // VK_EXT_pipeline_creation_cache_control to satisfy the dependency chain.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_shader_module_identifier"}, nullptr,
                    &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 shader-module-identifier extension requires properties2 "
                "or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dmiss_cc = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_shader_module_identifier"}, nullptr,
                    &dmiss_cc),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "shader-module-identifier requires pipeline_creation_cache_"
                "control or Vulkan 1.3");
            if (dmiss_cc) vkDestroyDevice(dmiss_cc, nullptr);
            const std::vector<const char*> both = {
                "VK_EXT_shader_module_identifier",
                "VK_EXT_pipeline_creation_cache_control"};
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(p10, both, nullptr, &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT smi{};
            smi.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
            smi.shaderModuleIdentifier = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(p10, both, &smi, &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_shader_module_identifier"}, &smi,
                    &dnoext),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "shaderModuleIdentifier without the pipeline-cache-control "
                "dependency is rejected");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            smi.shaderModuleIdentifier = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, both, &smi, &dbad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-boolean shaderModuleIdentifier rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_pipeline_properties dependency:
    // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1).
    // A 1.0 instance without properties2 rejects the extension; with
    // properties2 both extension-only and extension+feature devices are
    // accepted, while the feature without the extension and non-boolean
    // values are refused.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_pipeline_properties"}, nullptr, &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 pipeline-properties extension requires properties2 or "
                "Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_pipeline_properties"}, nullptr, &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            VkPhysicalDevicePipelinePropertiesFeaturesEXT pp{};
            pp.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
            pp.pipelinePropertiesIdentifier = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_pipeline_properties"}, &pp, &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(p10, {}, &pp, &dnoext),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "pipelinePropertiesIdentifier without the extension is "
                "rejected");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            pp.pipelinePropertiesIdentifier = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_pipeline_properties"}, &pp, &dbad),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "non-boolean pipelinePropertiesIdentifier rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_subgroup_size_control dependency: VK_VERSION_1_1 only.
    // A Vulkan 1.0 instance rejects the extension even with properties2
    // because the registry dependency is core Vulkan 1.1 (properties2 alone
    // is not sufficient); the standalone feature is also hidden below 1.1.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_subgroup_size_control"}, nullptr, &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 subgroup-size-control extension requires Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            VkDevice dmiss_pe = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_KHR_pipeline_executable_properties"}, nullptr,
                    &dmiss_pe),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 pipeline-executable-properties extension requires "
                "properties2 or Vulkan 1.1");
            if (dmiss_pe) vkDestroyDevice(dmiss_pe, nullptr);
            VkPhysicalDeviceSubgroupSizeControlFeatures f{};
            f.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
            f.subgroupSizeControl = VK_TRUE;
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &f, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 subgroupSizeControl feature rejected without "
                          "extension/core 1.3");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dmiss_ssc = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_subgroup_size_control"}, nullptr,
                    &dmiss_ssc),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 subgroup-size-control dependency is Vulkan 1.1, not "
                "properties2");
            if (dmiss_ssc) vkDestroyDevice(dmiss_ssc, nullptr);
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_KHR_pipeline_executable_properties"}, nullptr,
                &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pe{};
            pe.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
            pe.pipelineExecutableInfo = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_KHR_pipeline_executable_properties"}, &pe, &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(p10, {}, &pe, &dnoext),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "pipelineExecutableInfo without the extension is rejected");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            pe.pipelineExecutableInfo = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_KHR_pipeline_executable_properties"}, &pe,
                    &dbad),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "non-boolean pipelineExecutableInfo rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_KHR_maintenance6 dependency: VK_VERSION_1_1 only.  A Vulkan 1.0
    // instance rejects the extension even with properties2; the feature is
    // hidden below 1.1 and requires the extension outside core 1.4.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_KHR_maintenance6"}, nullptr, &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 maintenance6 extension requires Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            VkPhysicalDeviceMaintenance6FeaturesKHR m6{};
            m6.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
            m6.maintenance6 = VK_TRUE;
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &m6, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 maintenance6 feature rejected without "
                          "extension/core 1.4");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_KHR_maintenance6"}, nullptr, &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 maintenance6 dependency is Vulkan 1.1, not properties2");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_KHR_maintenance7 dependency: VK_VERSION_1_1 only.  A Vulkan 1.0
    // instance rejects the extension even with properties2; the feature and
    // extension are hidden below 1.1.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_KHR_maintenance7"}, nullptr, &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 maintenance7 extension requires Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            VkPhysicalDeviceMaintenance7FeaturesKHR m7{};
            m7.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
            m7.maintenance7 = VK_TRUE;
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &m7, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 maintenance7 feature rejected without "
                          "extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_KHR_maintenance7"}, nullptr, &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 maintenance7 dependency is Vulkan 1.1, not properties2");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_subpass_merge_feedback dependency:
    // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1).
    // A 1.0 instance without properties2 rejects the extension; with
    // properties2 both extension-only and extension+feature devices are
    // accepted, while the feature without the extension is refused.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_subpass_merge_feedback"}, nullptr, &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 subpass-merge-feedback extension requires properties2 or "
                "Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_subpass_merge_feedback"}, nullptr,
                &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT smf{};
            smf.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT;
            smf.subpassMergeFeedback = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_subpass_merge_feedback"}, &smf, &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(p10, {}, &smf, &dnoext),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "subpassMergeFeedback feature without extension refused");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            smf.subpassMergeFeedback = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_subpass_merge_feedback"}, &smf, &dbad),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "non-boolean subpassMergeFeedback rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_KHR_line_rasterization / VK_EXT_line_rasterization dependency:
    // properties2 or Vulkan 1.1, with direct/nested feature gating and
    // extension-only devices accepted.
    {
        for (const char* line_ext_name :
             {"VK_KHR_line_rasterization", "VK_EXT_line_rasterization"}) {
            VkInstance i10 = VK_NULL_HANDLE;
            VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
            if (i10) {
                VkPhysicalDevice p10 = get_single_phys(i10);
                VkDevice dmiss = VK_NULL_HANDLE;
                EXPECT_RESULT(
                    create_device(p10, {line_ext_name}, nullptr, &dmiss),
                    VK_ERROR_FEATURE_NOT_PRESENT,
                    "1.0 line-rasterization extension requires properties2 "
                    "or Vulkan 1.1");
                if (dmiss) vkDestroyDevice(dmiss, nullptr);
                vkDestroyInstance(i10, nullptr);
            }
            VkInstance i10p = VK_NULL_HANDLE;
            VK_CHECK(create_instance(
                VK_API_VERSION_1_0,
                {"VK_KHR_get_physical_device_properties2"}, &i10p));
            if (i10p) {
                VkPhysicalDevice p10 = get_single_phys(i10p);
                VkDevice dextonly = VK_NULL_HANDLE;
                VK_CHECK(create_device(p10, {line_ext_name}, nullptr,
                                       &dextonly));
                if (dextonly) vkDestroyDevice(dextonly, nullptr);
                VkPhysicalDeviceLineRasterizationFeaturesKHR lf{};
                lf.sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
                lf.rectangularLines = VK_TRUE;
                VkDevice dfull = VK_NULL_HANDLE;
                VK_CHECK(create_device(p10, {line_ext_name}, &lf, &dfull));
                if (dfull) vkDestroyDevice(dfull, nullptr);
                VkDevice dnoext = VK_NULL_HANDLE;
                EXPECT_RESULT(create_device(p10, {}, &lf, &dnoext),
                              VK_ERROR_FEATURE_NOT_PRESENT,
                              "rectangularLines feature requires the line "
                              "extension");
                if (dnoext) vkDestroyDevice(dnoext, nullptr);
                lf.rectangularLines = static_cast<VkBool32>(2);
                VkDevice dbad = VK_NULL_HANDLE;
                EXPECT_RESULT(
                    create_device(p10, {line_ext_name}, &lf, &dbad),
                    VK_ERROR_FEATURE_NOT_PRESENT,
                    "non-boolean rectangularLines rejected");
                if (dbad) vkDestroyDevice(dbad, nullptr);
                vkDestroyInstance(i10p, nullptr);
            }
        }
    }
    // VK_KHR_global_priority dependency: properties2 or Vulkan 1.1.
    // VK_EXT_global_priority has no dependencies; VK_EXT_global_priority_query
    // requires VK_EXT_global_priority AND (properties2 OR Vulkan 1.1).
    // VK_EXT_astc_decode_mode dependency: properties2 or Vulkan 1.1, with
    // truthful shared-exponent feature false and extension-only devices
    // accepted.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_KHR_global_priority"}, nullptr,
                              &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 global-priority extension requires properties2 "
                          "or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            VkDevice dlegacy = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_global_priority"}, nullptr, &dlegacy));
            if (dlegacy) vkDestroyDevice(dlegacy, nullptr);
            dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10,
                              {"VK_EXT_global_priority_query",
                               "VK_EXT_global_priority"},
                              nullptr, &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 global-priority-query extension requires "
                          "properties2 or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            EXPECT_RESULT(
                create_device(p10, {"VK_EXT_astc_decode_mode"}, nullptr,
                              &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 astc-decode-mode extension requires properties2 or "
                "Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_global_priority_query"},
                              nullptr, &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "global-priority-query requires "
                          "VK_EXT_global_priority");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            VkDevice dkhr = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_KHR_global_priority"}, nullptr, &dkhr));
            if (dkhr) vkDestroyDevice(dkhr, nullptr);
            VkDevice dquery = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10,
                {"VK_EXT_global_priority_query",
                 "VK_EXT_global_priority"},
                nullptr, &dquery));
            if (dquery) vkDestroyDevice(dquery, nullptr);
            auto get_qprops2 =
                reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties2KHR>(
                    vkGetInstanceProcAddr(
                        i10p,
                        "vkGetPhysicalDeviceQueueFamilyProperties2KHR"));
            EXPECT(get_qprops2 != nullptr,
                   "1.0 properties2 queue-family KHR alias resolves");
            if (get_qprops2) {
                VkQueueFamilyGlobalPriorityPropertiesEXT gprops{};
                gprops.sType =
                    VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_EXT;
                VkQueueFamilyProperties2 qf2{};
                qf2.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
                qf2.pNext = &gprops;
                uint32_t qc = 1;
                get_qprops2(p10, &qc, &qf2);
                EXPECT(qc == 1 && gprops.priorityCount == 1 &&
                           gprops.priorities[0] ==
                               VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_EXT,
                       "KHR queue-family alias fills EXT global priority "
                       "properties");
            }
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(p10, {"VK_EXT_astc_decode_mode"}, nullptr,
                                   &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            VkPhysicalDeviceASTCDecodeFeaturesEXT ad{};
            ad.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
            ad.decodeModeSharedExponent = VK_FALSE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(p10, {"VK_EXT_astc_decode_mode"}, &ad,
                                   &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            ad.decodeModeSharedExponent = VK_TRUE;
            VkDevice dtrue = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(p10, {"VK_EXT_astc_decode_mode"}, &ad, &dtrue),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "decodeModeSharedExponent true rejected as unsupported");
            if (dtrue) vkDestroyDevice(dtrue, nullptr);
            ad.decodeModeSharedExponent = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(p10, {"VK_EXT_astc_decode_mode"}, &ad, &dbad),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "non-boolean decodeModeSharedExponent rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_image_compression_control dependency: properties2 or Vulkan 1.1,
    // with the mandatory imageCompressionControl feature gated on the enabled
    // extension and boolean-validated.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_image_compression_control"}, nullptr,
                    &dmiss),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "1.0 image-compression-control extension requires properties2 "
                "or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_image_compression_control"}, nullptr,
                &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            VkPhysicalDeviceImageCompressionControlFeaturesEXT icc{};
            icc.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
            icc.imageCompressionControl = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_image_compression_control"}, &icc, &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &icc, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "imageCompressionControl without extension "
                          "rejected");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            icc.imageCompressionControl = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_device(
                    p10, {"VK_EXT_image_compression_control"}, &icc, &dbad),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "non-boolean imageCompressionControl rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_depth_bias_control dependency: properties2 or Vulkan 1.1 is
    // required, and its feature bits require the extension.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_depth_bias_control"}, nullptr,
                              &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 depth-bias-control extension requires "
                          "properties2 or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkPhysicalDeviceDepthBiasControlFeaturesEXT dbc{};
            dbc.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT;
            dbc.depthBiasControl = VK_TRUE;
            dbc.leastRepresentableValueForceUnormRepresentation = VK_TRUE;
            dbc.floatRepresentation = VK_TRUE;
            dbc.depthBiasExact = VK_TRUE;
            VkDevice d = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_depth_bias_control"}, &dbc, &d));
            if (d) {
                EXPECT(vkGetDeviceProcAddr(d, "vkCmdSetDepthBias2EXT") !=
                           nullptr,
                       "depth-bias-control command resolves with extension");
                vkDestroyDevice(d, nullptr);
            }
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &dbc, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "depth-bias-control features require the extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }

    // VK_EXT_mutable_descriptor_type dependency: VK_KHR_maintenance3 or
    // Vulkan 1.1.  The feature requires the extension; extension-only and
    // extension+feature devices are accepted when the dependency is met.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_mutable_descriptor_type"},
                              nullptr, &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 mutable descriptor extension requires "
                          "VK_KHR_maintenance3 or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mut{};
            mut.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
            mut.mutableDescriptorType = VK_TRUE;
            VkDevice d = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10,
                {"VK_KHR_maintenance3",
                 "VK_EXT_mutable_descriptor_type"},
                &mut, &d));
            if (d) vkDestroyDevice(d, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_KHR_maintenance3"}, &mut, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "mutableDescriptorType feature requires the "
                          "extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            VkDevice dextonly = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10,
                {"VK_KHR_maintenance3",
                 "VK_EXT_mutable_descriptor_type"},
                nullptr, &dextonly));
            if (dextonly) vkDestroyDevice(dextonly, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_pipeline_creation_feedback has no dependencies and no feature
    // struct: it is enabled extension-only even on a Vulkan 1.0 instance.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice d = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_pipeline_creation_feedback"}, nullptr, &d));
            if (d) vkDestroyDevice(d, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
    }
    // VK_EXT_load_store_op_none has no dependencies and no feature struct;
    // extension-only enable succeeds even on a Vulkan 1.0 instance.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice d = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_load_store_op_none"}, nullptr, &d));
            if (d) vkDestroyDevice(d, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
    }
    // VK_EXT_memory_budget dependency: properties2 or Vulkan 1.1.  The
    // extension adds no feature struct or command; Properties2 and the KHR
    // alias both expose the budget struct on a 1.0+properties2 instance.
    // VK_EXT_texel_buffer_alignment dependency: properties2 or Vulkan 1.1
    // is required, its feature requires the extension, and non-boolean
    // feature values are rejected loudly.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        if (i10) {
            VkPhysicalDevice p10 = get_single_phys(i10);
            VkDevice dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_memory_budget"}, nullptr, &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 memory-budget extension requires properties2 or "
                          "Vulkan 1.1");
            dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_memory_priority"}, nullptr,
                              &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 memory-priority extension requires properties2 "
                          "or Vulkan 1.1");
            VkPhysicalDeviceMemoryPriorityFeaturesEXT mp_noext{};
            mp_noext.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
            mp_noext.memoryPriority = VK_TRUE;
            dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &mp_noext, &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 memoryPriority feature rejected without "
                          "extension");
            dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_texel_buffer_alignment"}, nullptr,
                              &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 texel-buffer-alignment extension requires "
                          "properties2 or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_image_sliced_view_of_3d"}, nullptr,
                              &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 image-sliced-view extension requires "
                          "properties2 and maintenance1 or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            dmiss = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_image_view_min_lod"}, nullptr,
                              &dmiss),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 image-view-min-lod extension requires "
                          "properties2 or Vulkan 1.1");
            if (dmiss) vkDestroyDevice(dmiss, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_0,
            {"VK_KHR_get_physical_device_properties2"}, &i10p));
        if (i10p) {
            VkPhysicalDevice p10 = get_single_phys(i10p);
            auto get_props2_khr =
                reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2KHR>(
                    vkGetInstanceProcAddr(
                        i10p, "vkGetPhysicalDeviceProperties2KHR"));
            EXPECT(get_props2_khr != nullptr,
                   "1.0 properties2 KHR alias resolves for memory budget");
            if (get_props2_khr) {
                VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
                budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
                VkPhysicalDeviceProperties2 p2{};
                p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                p2.pNext = &budget;
                get_props2_khr(p10, &p2);
                VkPhysicalDeviceMemoryProperties mp{};
                vkGetPhysicalDeviceMemoryProperties(p10, &mp);
                EXPECT(mp.memoryHeapCount == 1 &&
                           budget.heapBudget[0] == mp.memoryHeaps[0].size &&
                           budget.heapUsage[0] <= budget.heapBudget[0],
                       "KHR properties2 alias fills memory budget struct");
                bool unused_zero = true;
                for (uint32_t i = 1; i < VK_MAX_MEMORY_HEAPS; ++i)
                    if (budget.heapBudget[i] != 0 ||
                        budget.heapUsage[i] != 0)
                        unused_zero = false;
                EXPECT(unused_zero,
                       "KHR memory budget query zeroes unsupported heaps");
            }
            VkDevice d = VK_NULL_HANDLE;
            VK_CHECK(create_device(p10, {"VK_EXT_memory_budget"}, nullptr,
                                   &d));
            if (d) vkDestroyDevice(d, nullptr);
            VkPhysicalDeviceMemoryPriorityFeaturesEXT mp10{};
            mp10.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
            mp10.memoryPriority = VK_FALSE;
            VkPhysicalDeviceFeatures2 mpf2{};
            mpf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            mpf2.pNext = &mp10;
            vkGetPhysicalDeviceFeatures2KHR(p10, &mpf2);
            EXPECT(mp10.memoryPriority == VK_TRUE,
                   "1.0 properties2 reports memoryPriority feature true");
            VkDevice dmp_only = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_memory_priority"}, nullptr, &dmp_only));
            if (dmp_only) vkDestroyDevice(dmp_only, nullptr);
            VkDevice dmp = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_memory_priority"}, &mp10, &dmp));
            if (dmp) vkDestroyDevice(dmp, nullptr);
            VkDevice dmp_noext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &mp10, &dmp_noext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "memoryPriority feature requires the extension");
            if (dmp_noext) vkDestroyDevice(dmp_noext, nullptr);
            mp10.memoryPriority = static_cast<VkBool32>(2);
            VkDevice dmp_bad = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_memory_priority"}, &mp10,
                              &dmp_bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-boolean memoryPriority rejected");
            if (dmp_bad) vkDestroyDevice(dmp_bad, nullptr);
            VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT tba{};
            tba.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT;
            tba.texelBufferAlignment = VK_TRUE;
            VkDevice dtexel = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_texel_buffer_alignment"}, &tba, &dtexel));
            if (dtexel) vkDestroyDevice(dtexel, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &tba, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "texelBufferAlignment feature requires the "
                          "extension");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
            tba.texelBufferAlignment = static_cast<VkBool32>(2);
            VkDevice dbad = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_texel_buffer_alignment"}, &tba,
                              &dbad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-boolean texelBufferAlignment rejected");
            if (dbad) vkDestroyDevice(dbad, nullptr);
            // VK_EXT_image_sliced_view_of_3d dependency: properties2 alone is
            // not enough at 1.0; VK_KHR_maintenance1 must also be enabled.
            VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT sfeat{};
            sfeat.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
            sfeat.imageSlicedViewOf3D = VK_TRUE;
            VkDevice dslice = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_image_sliced_view_of_3d"},
                              &sfeat, &dslice),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 sliced view extension with properties2 only "
                          "still requires maintenance1");
            if (dslice) vkDestroyDevice(dslice, nullptr);
            VkDevice dslice_ok = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10,
                {"VK_EXT_image_sliced_view_of_3d", "VK_KHR_maintenance1"},
                &sfeat, &dslice_ok));
            if (dslice_ok) vkDestroyDevice(dslice_ok, nullptr);
            VkDevice dslice_noext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &sfeat, &dslice_noext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "imageSlicedViewOf3D feature requires the extension");
            if (dslice_noext) vkDestroyDevice(dslice_noext, nullptr);
            sfeat.imageSlicedViewOf3D = static_cast<VkBool32>(2);
            VkDevice dslice_bad = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10,
                              {"VK_EXT_image_sliced_view_of_3d",
                               "VK_KHR_maintenance1"},
                              &sfeat, &dslice_bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-boolean imageSlicedViewOf3D rejected");
            if (dslice_bad) vkDestroyDevice(dslice_bad, nullptr);
            // VK_EXT_image_view_min_lod dependency: properties2 (or Vulkan
            // 1.1) is sufficient; extension-only and extension+feature
            // devices are accepted while feature-without-extension and
            // non-boolean values are rejected.
            VkPhysicalDeviceImageViewMinLodFeaturesEXT minlod_feat{};
            minlod_feat.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
            minlod_feat.minLod = VK_TRUE;
            VkDevice dminlod_ext = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_image_view_min_lod"}, nullptr, &dminlod_ext));
            if (dminlod_ext) vkDestroyDevice(dminlod_ext, nullptr);
            VkDevice dminlod_full = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10, {"VK_EXT_image_view_min_lod"}, &minlod_feat,
                &dminlod_full));
            if (dminlod_full) vkDestroyDevice(dminlod_full, nullptr);
            VkDevice dminlod_noext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &minlod_feat,
                                        &dminlod_noext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "minLod feature requires the extension");
            if (dminlod_noext) vkDestroyDevice(dminlod_noext, nullptr);
            minlod_feat.minLod = static_cast<VkBool32>(2);
            VkDevice dminlod_bad = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_image_view_min_lod"},
                              &minlod_feat, &dminlod_bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-boolean minLod rejected");
            if (dminlod_bad) vkDestroyDevice(dminlod_bad, nullptr);
            // VK_EXT_image_2d_view_of_3d dependency: properties2 alone is not
            // enough at 1.0; VK_KHR_maintenance1 must also be enabled.
            VkPhysicalDeviceImage2DViewOf3DFeaturesEXT v2feat{};
            v2feat.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
            v2feat.image2DViewOf3D = VK_TRUE;
            v2feat.sampler2DViewOf3D = VK_TRUE;
            VkDevice dv2 = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10, {"VK_EXT_image_2d_view_of_3d"},
                              &v2feat, &dv2),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.0 image 2D view extension with properties2 only "
                          "still requires maintenance1");
            if (dv2) vkDestroyDevice(dv2, nullptr);
            VkDevice dv2_ok = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                p10,
                {"VK_EXT_image_2d_view_of_3d", "VK_KHR_maintenance1"},
                &v2feat, &dv2_ok));
            if (dv2_ok) vkDestroyDevice(dv2_ok, nullptr);
            VkDevice dv2_noext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(p10, {}, &v2feat, &dv2_noext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "image2DViewOf3D/sampler2DViewOf3D features require "
                          "the extension");
            if (dv2_noext) vkDestroyDevice(dv2_noext, nullptr);
            v2feat.sampler2DViewOf3D = static_cast<VkBool32>(2);
            VkDevice dv2_bad = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(
                              p10,
                              {"VK_EXT_image_2d_view_of_3d",
                               "VK_KHR_maintenance1"},
                              &v2feat, &dv2_bad),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "non-boolean sampler2DViewOf3D rejected");
            if (dv2_bad) vkDestroyDevice(dv2_bad, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }

    // ---- Limits, object-count semantics, Features2/Properties2 ----------
    VkInstance inst3 = VK_NULL_HANDLE;
    VK_CHECK(create_instance(VK_API_VERSION_1_3, {}, &inst3));
    if (inst3) {
        uint32_t n = 0xFFFFFFFFu;
        VkPhysicalDevice dummy = VK_NULL_HANDLE;
        EXPECT(vkEnumeratePhysicalDevices(inst3, &n, nullptr) == VK_SUCCESS &&
                   n == 1,
                   "physical device count query reports one device");
        n = 0;
        EXPECT_RESULT(vkEnumeratePhysicalDevices(inst3, &n, &dummy),
                      VK_INCOMPLETE,
                      "zero-capacity physical device query is incomplete");
        EXPECT(n == 0, "incomplete physical device query writes count 0");
        uint32_t gcount = 0;
        VkPhysicalDeviceGroupProperties gp{};
        EXPECT_RESULT(vkEnumeratePhysicalDeviceGroups(inst3, &gcount, &gp),
                      VK_INCOMPLETE,
                      "zero-capacity physical device group query is "
                      "incomplete");
        EXPECT(gcount == 0, "incomplete group query writes count 0");
        VkPhysicalDevice phys3 = get_single_phys(inst3);
        if (phys3) {
            VkQueueFamilyProperties qf{};
            uint32_t qcount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(phys3, &qcount, &qf);
            EXPECT(qcount == 0, "zero-capacity queue family query writes 0");
            VkQueueFamilyProperties2 qf2{};
            uint32_t qcount2 = 0;
            vkGetPhysicalDeviceQueueFamilyProperties2(phys3, &qcount2, &qf2);
            EXPECT(qcount2 == 0,
                   "zero-capacity queue family properties2 query writes 0");
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(phys3, &p);
            const VkPhysicalDeviceLimits& l = p.limits;
            EXPECT(l.maxImageDimension1D >= 4096 &&
                       l.maxImageDimension2D >= 4096 &&
                       l.maxImageDimension3D >= 256 &&
                       l.maxImageDimensionCube >= 4096 &&
                       l.maxImageArrayLayers >= 256 &&
                       l.maxImageArrayLayers == 256,
                   "image dimension/array-layer minimums advertised");
            EXPECT(l.maxTexelBufferElements >= 65536 &&
                       l.maxUniformBufferRange >= 16384 &&
                       l.maxStorageBufferRange >= (1u << 27) &&
                       l.maxPushConstantsSize >= 128 &&
                       l.maxMemoryAllocationCount >= 4096 &&
                       l.maxSamplerAllocationCount >= 4000 &&
                       l.bufferImageGranularity >= 1 &&
                       l.bufferImageGranularity <= 131072,
                   "buffer/memory/sampler minimum limits advertised");
            EXPECT(l.maxBoundDescriptorSets >= 4 &&
                       l.maxPerStageDescriptorSamplers >= 16 &&
                       l.maxPerStageDescriptorUniformBuffers >= 12 &&
                       l.maxPerStageDescriptorStorageBuffers >= 4 &&
                       l.maxPerStageDescriptorSampledImages >= 16 &&
                       l.maxPerStageDescriptorStorageImages >= 4 &&
                       l.maxPerStageDescriptorInputAttachments >= 4 &&
                       l.maxPerStageResources >= 128,
                   "descriptor minimum limits advertised");
            EXPECT(l.maxDescriptorSetSamplers >=
                           3u * l.maxPerStageDescriptorSamplers &&
                       l.maxDescriptorSetUniformBuffers >=
                           3u * l.maxPerStageDescriptorUniformBuffers &&
                       l.maxDescriptorSetStorageBuffers >=
                           3u * l.maxPerStageDescriptorStorageBuffers &&
                       l.maxDescriptorSetSampledImages >=
                           3u * l.maxPerStageDescriptorSampledImages &&
                       l.maxDescriptorSetStorageImages >=
                           3u * l.maxPerStageDescriptorStorageImages &&
                       l.maxDescriptorSetUniformBuffersDynamic >= 8 &&
                       l.maxDescriptorSetStorageBuffersDynamic >= 4 &&
                       l.maxDescriptorSetInputAttachments >= 4,
                   "descriptor set limits satisfy n*per-stage consistency");
            EXPECT(l.maxVertexInputAttributes >= 16 &&
                       l.maxVertexInputBindings >= 16 &&
                       l.maxVertexInputAttributeOffset >= 2047 &&
                       l.maxVertexInputBindingStride >= 2048 &&
                       l.maxVertexOutputComponents >= 64 &&
                       l.maxFragmentInputComponents >= 64 &&
                       l.maxFragmentOutputAttachments >= 4 &&
                       l.maxFragmentDualSrcAttachments >= 1 &&
                       l.maxFragmentCombinedOutputResources >= 4,
                   "vertex/fragment minimum limits advertised");
            EXPECT(l.maxComputeSharedMemorySize >= 16384 &&
                       l.maxComputeWorkGroupCount[0] >= 65535 &&
                       l.maxComputeWorkGroupCount[1] >= 65535 &&
                       l.maxComputeWorkGroupCount[2] >= 65535 &&
                       l.maxComputeWorkGroupInvocations >= 128 &&
                       l.maxComputeWorkGroupSize[0] >= 128 &&
                       l.maxComputeWorkGroupSize[1] >= 128 &&
                       l.maxComputeWorkGroupSize[2] >= 64,
                   "compute minimum limits advertised");
            EXPECT(l.subPixelPrecisionBits >= 4 && l.subTexelPrecisionBits >= 4 &&
                       l.mipmapPrecisionBits >= 4 &&
                       l.minTexelOffset <= -8 && l.maxTexelOffset >= 7 &&
                       l.minTexelGatherOffset == -32 &&
                       l.maxTexelGatherOffset == 31 &&
                       l.minInterpolationOffset <= -0.5f &&
                       l.maxInterpolationOffset >= 0.5f &&
                       l.subPixelInterpolationOffsetBits >= 4 &&
                       l.maxFramebufferWidth >= 4096 &&
                       l.maxFramebufferHeight >= 4096 &&
                       l.maxFramebufferLayers >= 256 &&
                       l.maxFramebufferLayers == 256 &&
                       l.maxViewports >= 16 &&
                       l.discreteQueuePriorities >= 2,
                   "sampling/interpolation/framebuffer minimum limits "
                   "advertised");
            EXPECT((l.framebufferColorSampleCounts & VK_SAMPLE_COUNT_1_BIT) &&
                       (l.framebufferColorSampleCounts &
                        VK_SAMPLE_COUNT_4_BIT) &&
                       (l.framebufferDepthSampleCounts &
                        VK_SAMPLE_COUNT_1_BIT) &&
                       (l.framebufferDepthSampleCounts &
                        VK_SAMPLE_COUNT_4_BIT) &&
                       (l.framebufferStencilSampleCounts &
                        VK_SAMPLE_COUNT_1_BIT) &&
                       (l.framebufferStencilSampleCounts &
                        VK_SAMPLE_COUNT_4_BIT) &&
                       (l.sampledImageColorSampleCounts &
                        VK_SAMPLE_COUNT_1_BIT) &&
                       (l.sampledImageColorSampleCounts &
                        VK_SAMPLE_COUNT_4_BIT) &&
                       (l.sampledImageIntegerSampleCounts &
                        VK_SAMPLE_COUNT_1_BIT) &&
                       (l.sampledImageDepthSampleCounts &
                        VK_SAMPLE_COUNT_1_BIT) &&
                       (l.sampledImageStencilSampleCounts &
                        VK_SAMPLE_COUNT_1_BIT) &&
                       l.storageImageSampleCounts == VK_SAMPLE_COUNT_1_BIT,
                   "sample-count limit bits satisfy core minimums and "
                   "storage images are 1x only");

            // Query limits mirror the advertised 256-layer image capability.
            VkImageFormatProperties ifp{};
            VkResult r = vkGetPhysicalDeviceImageFormatProperties(
                phys3, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                0, &ifp);
            EXPECT(r == VK_SUCCESS && ifp.maxArrayLayers == 256,
                   "2D colour attachment query advertises 256 layers");
            r = vkGetPhysicalDeviceImageFormatProperties(
                phys3, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp);
            EXPECT(r == VK_SUCCESS && ifp.maxArrayLayers == 60,
                   "cube-compatible query advertises 60 layers");
            r = vkGetPhysicalDeviceImageFormatProperties(
                phys3, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
                VK_IMAGE_TILING_OPTIMAL,
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                    VK_IMAGE_USAGE_SAMPLED_BIT,
                0, &ifp);
            EXPECT(r == VK_SUCCESS && ifp.maxArrayLayers == 1,
                   "3D image query advertises one array layer");

            // The advertised 256-layer limit is accepted by real creation and
            // 256 is rejected at the next layer.
            VkDevice array_dev = VK_NULL_HANDLE;
            VK_CHECK(create_device(phys3, {}, nullptr, &array_dev));
            if (array_dev) {
                VkImageCreateInfo ii{};
                ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                ii.imageType = VK_IMAGE_TYPE_2D;
                ii.format = VK_FORMAT_R8G8B8A8_UNORM;
                ii.extent = {8, 8, 1};
                ii.mipLevels = 1;
                ii.arrayLayers = 256;
                ii.samples = VK_SAMPLE_COUNT_1_BIT;
                ii.tiling = VK_IMAGE_TILING_OPTIMAL;
                ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VkImage img = VK_NULL_HANDLE;
                VK_CHECK(vkCreateImage(array_dev, &ii, nullptr, &img));
                if (img) {
                    VkMemoryRequirements mr{};
                    vkGetImageMemoryRequirements(array_dev, img, &mr);
                    VkMemoryAllocateInfo mai{};
                    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    mai.allocationSize = mr.size;
                    mai.memoryTypeIndex = 0;
                    VkDeviceMemory mem = VK_NULL_HANDLE;
                    VK_CHECK(vkAllocateMemory(array_dev, &mai, nullptr, &mem));
                    if (mem) {
                        VK_CHECK(vkBindImageMemory(array_dev, img, mem, 0));
                        VkImageViewCreateInfo vi{};
                        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                        vi.image = img;
                        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
                        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                               1, 0, 256};
                        VkImageView view = VK_NULL_HANDLE;
                        VK_CHECK(vkCreateImageView(array_dev, &vi, nullptr,
                                                   &view));
                        if (view)
                            vkDestroyImageView(array_dev, view, nullptr);
                        vkFreeMemory(array_dev, mem, nullptr);
                    }
                    vkDestroyImage(array_dev, img, nullptr);
                }
                ii.arrayLayers = 257;
                VkImage bad = VK_NULL_HANDLE;
                EXPECT(vkCreateImage(array_dev, &ii, nullptr, &bad) !=
                               VK_SUCCESS &&
                           bad == VK_NULL_HANDLE,
                       "257-layer image is rejected loudly");
                vkDestroyDevice(array_dev, nullptr);
            }

            VkPhysicalDeviceFeatures f{};
            vkGetPhysicalDeviceFeatures(phys3, &f);
            EXPECT(f.geometryShader == VK_FALSE &&
                       f.tessellationShader == VK_FALSE &&
                       f.multiViewport == VK_TRUE,
                   "no geometry/tessellation advertisement; multiviewport "
                   "independent");
            test_features_properties2_consistency(phys3, true);
        }
        vkDestroyInstance(inst3, nullptr);
    }
}

void test_profile11() {
    uint32_t api = 0;
    VK_CHECK(vkEnumerateInstanceVersion(&api));
    EXPECT(api == VK_API_VERSION_1_1,
           "forced profile enumerates Vulkan 1.1 instance version");
    EXPECT(vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion") !=
               nullptr &&
               vkGetInstanceProcAddr(nullptr, "vkGetInstanceProcAddr") ==
                   nullptr,
           "1.1 global table exposes instance version but not proc addr "
           "itself");
    const auto iexts = enumerate_instance_exts();
    EXPECT(iexts.size() == 5 && duplicate_extension_count(iexts) == 0,
           "1.1 profile instance extensions are the 5 allowed entries, "
           "duplicate-free");

    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(create_instance(VK_API_VERSION_1_1, {}, &inst));
    if (!inst) return;
    EXPECT(vkGetInstanceProcAddr(inst, "vkGetInstanceProcAddr") != nullptr &&
               vkGetInstanceProcAddr(inst, "vkCreateInstance") == nullptr,
           "1.1 instance resolves itself but not global creation");
    const VkPhysicalDevice phys = get_single_phys(inst);
    const auto dexts = enumerate_device_exts(phys);
    EXPECT(duplicate_extension_count(dexts) == 0,
           "1.1 profile device extensions are duplicate-free");
    for (const char* hidden : {
             "VK_KHR_shader_integer_dot_product", "VK_KHR_synchronization2",
             "VK_KHR_copy_commands2",
             "VK_KHR_index_type_uint8", "VK_KHR_maintenance4",
             "VK_KHR_maintenance5",
             "VK_KHR_shader_terminate_invocation",
             "VK_KHR_zero_initialize_workgroup_memory"})
        EXPECT(!has_ext(dexts, hidden), hidden);
    EXPECT(!has_ext(dexts, "VK_KHR_cooperative_matrix"),
           "cooperative matrix is never advertised");
    uint32_t mem_budget_11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_memory_budget", &mem_budget_11_ver) &&
               mem_budget_11_ver == 1,
           "1.1 profile advertises VK_EXT_memory_budget at spec version 1");
    uint32_t mem_priority_11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_memory_priority",
                   &mem_priority_11_ver) &&
               mem_priority_11_ver == 1,
           "1.1 profile advertises VK_EXT_memory_priority at spec version 1");
    uint32_t map_memory2_11_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_map_memory2", &map_memory2_11_ver) &&
               map_memory2_11_ver == 1,
           "1.1 profile advertises VK_KHR_map_memory2 at spec version 1");
    uint32_t depth_range_11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_depth_range_unrestricted",
                   &depth_range_11_ver) &&
               depth_range_11_ver == 1,
           "1.1 profile advertises VK_EXT_depth_range_unrestricted at spec "
           "version 1");
    uint32_t dczo_ext_11_ver = 0;
    uint32_t dczo_khr_11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_depth_clamp_zero_one",
                   &dczo_ext_11_ver) &&
               dczo_ext_11_ver == 1,
           "1.1 profile advertises VK_EXT_depth_clamp_zero_one at spec "
           "version 1");
    EXPECT(has_ext(dexts, "VK_KHR_depth_clamp_zero_one",
                   &dczo_khr_11_ver) &&
               dczo_khr_11_ver == 1,
           "1.1 profile advertises VK_KHR_depth_clamp_zero_one alias at spec "
           "version 1");
    uint32_t yia_11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_ycbcr_image_arrays", &yia_11_ver) &&
               yia_11_ver == 1,
           "1.1 profile advertises VK_EXT_ycbcr_image_arrays at spec "
           "version 1");
    {
        VkPhysicalDeviceDepthClampZeroOneFeaturesEXT dczo11{};
        dczo11.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
        VkPhysicalDeviceYcbcrImageArraysFeaturesEXT yia11{};
        yia11.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &dczo11;
        dczo11.pNext = &yia11;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(dczo11.depthClampZeroOne == VK_TRUE,
               "1.1 profile reports depthClampZeroOne true");
        EXPECT(yia11.ycbcrImageArrays == VK_TRUE,
               "1.1 profile reports ycbcrImageArrays true");
    }
    uint32_t dcc_11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_depth_clamp_control", &dcc_11_ver) &&
               dcc_11_ver == 1,
           "1.1 profile advertises VK_EXT_depth_clamp_control at spec "
           "version 1");
    uint32_t dr_11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_discard_rectangles", &dr_11_ver) &&
               dr_11_ver == 2,
           "1.1 profile advertises VK_EXT_discard_rectangles at spec "
           "version 2");
    uint32_t nscm_11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_non_seamless_cube_map", &nscm_11_ver) &&
               nscm_11_ver == 1,
           "1.1 profile advertises VK_EXT_non_seamless_cube_map at spec "
           "version 1");
    {
        VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT nscm11{};
        nscm11.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &nscm11;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(nscm11.nonSeamlessCubeMap == VK_TRUE,
               "1.1 profile reports nonSeamlessCubeMap true");
    }
    {
        uint32_t legacy_11_ver = 0;
        EXPECT(has_ext(dexts, "VK_EXT_legacy_vertex_attributes",
                       &legacy_11_ver) &&
                   legacy_11_ver == 1,
               "1.1 profile advertises VK_EXT_legacy_vertex_attributes at "
               "spec version 1");
        VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT lf11{};
        lf11.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &lf11;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(lf11.legacyVertexAttributes == VK_TRUE,
               "1.1 profile reports legacyVertexAttributes true");
    }
    {
        VkPhysicalDeviceDepthClampControlFeaturesEXT dcc11{};
        dcc11.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &dcc11;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(dcc11.depthClampControl == VK_TRUE,
               "1.1 profile reports depthClampControl true");
    }
    EXPECT(!has_ext(dexts, "VK_EXT_map_memory_placed"),
           "1.1 profile does not advertise VK_EXT_map_memory_placed");
    EXPECT(!has_ext(dexts, "VK_EXT_pageable_device_local_memory"),
           "1.1 profile does not advertise pageable device-local memory");
    EXPECT(has_ext(dexts, "VK_KHR_map_memory2") &&
               has_ext(dexts, "VK_EXT_index_type_uint8") &&
               has_ext(dexts, "VK_EXT_host_query_reset") &&
               has_ext(dexts, "VK_EXT_inline_uniform_block") &&
               has_ext(dexts, "VK_EXT_descriptor_indexing") &&
               has_ext(dexts, "VK_KHR_driver_properties") &&
               has_ext(dexts, "VK_KHR_shader_atomic_int64") &&
               has_ext(dexts, "VK_KHR_spirv_1_4") &&
               has_ext(dexts, "VK_KHR_shader_subgroup_rotate") &&
               has_ext(dexts,
                       "VK_KHR_shader_subgroup_uniform_control_flow") &&
               has_ext(dexts,
                       "VK_KHR_shader_maximal_reconvergence") &&
               has_ext(dexts, "VK_EXT_texel_buffer_alignment") &&
               has_ext(dexts, "VK_EXT_image_robustness") &&
               has_ext(dexts, "VK_EXT_shader_module_identifier") &&
               has_ext(dexts, "VK_EXT_pipeline_properties") &&
               has_ext(dexts, "VK_KHR_pipeline_executable_properties") &&
               has_ext(dexts, "VK_EXT_subpass_merge_feedback") &&
               has_ext(dexts, "VK_KHR_shader_expect_assume") &&
               has_ext(dexts,
                       "VK_KHR_shader_relaxed_extended_instruction") &&
               has_ext(dexts, "VK_EXT_shader_replicated_composites") &&
               has_ext(dexts, "VK_EXT_shader_stencil_export") &&
               has_ext(dexts, "VK_KHR_shader_float_controls2") &&
               has_ext(dexts, "VK_KHR_maintenance6") &&
               has_ext(dexts, "VK_KHR_maintenance7") &&
               has_ext(dexts, "VK_KHR_workgroup_memory_explicit_layout") &&
               has_ext(dexts, "VK_KHR_line_rasterization") &&
               has_ext(dexts, "VK_EXT_line_rasterization") &&
               has_ext(dexts, "VK_KHR_global_priority") &&
               has_ext(dexts, "VK_EXT_global_priority_query") &&
               has_ext(dexts, "VK_EXT_global_priority") &&
               has_ext(dexts, "VK_EXT_pipeline_robustness") &&
               has_ext(dexts, "VK_EXT_pipeline_creation_feedback") &&
               has_ext(dexts, "VK_EXT_image_sliced_view_of_3d") &&
               has_ext(dexts, "VK_EXT_image_view_min_lod") &&
               has_ext(dexts, "VK_EXT_image_2d_view_of_3d") &&
               has_ext(dexts, "VK_EXT_mutable_descriptor_type") &&
               has_ext(dexts, "VK_EXT_depth_range_unrestricted") &&
               has_ext(dexts, "VK_EXT_depth_clamp_control") &&
               has_ext(dexts, "VK_EXT_depth_clamp_zero_one") &&
               has_ext(dexts, "VK_KHR_depth_clamp_zero_one") &&
               has_ext(dexts, "VK_EXT_ycbcr_image_arrays") &&
               has_ext(dexts, "VK_EXT_discard_rectangles") &&
               has_ext(dexts, "VK_EXT_non_seamless_cube_map") &&
               has_ext(dexts, "VK_EXT_astc_decode_mode") &&
               has_ext(dexts, "VK_EXT_image_compression_control") &&
               has_ext(dexts, "VK_EXT_load_store_op_none"),
           "1.1 profile advertises pre-1.2 EXT extensions and promoted KHR "
           "extensions plus subgroup rotate");
    uint32_t maximal11_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_shader_maximal_reconvergence",
                   &maximal11_ver) &&
               maximal11_ver == 1,
           "1.1 profile advertises VK_KHR_shader_maximal_reconvergence at "
           "spec version 1");
    uint32_t float_controls2_11_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_shader_float_controls2",
                   &float_controls2_11_ver) &&
               float_controls2_11_ver == 1,
           "1.1 profile advertises VK_KHR_shader_float_controls2 at spec "
           "version 1");
    uint32_t image_rob11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_image_robustness", &image_rob11_ver) &&
               image_rob11_ver == 1,
           "1.1 profile advertises VK_EXT_image_robustness at spec "
           "version 1");
    uint32_t pr11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_pipeline_robustness", &pr11_ver) &&
               pr11_ver == 1,
           "1.1 profile advertises VK_EXT_pipeline_robustness at spec "
           "version 1");
    uint32_t image_2d_view_11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_image_2d_view_of_3d",
                   &image_2d_view_11_ver) &&
               image_2d_view_11_ver == 1,
           "1.1 profile advertises VK_EXT_image_2d_view_of_3d at spec "
           "version 1");
    uint32_t mut11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_mutable_descriptor_type", &mut11_ver) &&
               mut11_ver == 1,
           "1.1 profile advertises VK_EXT_mutable_descriptor_type at spec "
           "version 1");
    uint32_t feedback11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_pipeline_creation_feedback",
                   &feedback11_ver) &&
               feedback11_ver == 1,
           "1.1 profile advertises VK_EXT_pipeline_creation_feedback at spec "
           "version 1");
    uint32_t load_store_none11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_load_store_op_none",
                   &load_store_none11_ver) &&
               load_store_none11_ver == 1,
           "1.1 profile advertises VK_EXT_load_store_op_none at spec "
           "version 1");
    {
        VkDevice lsn = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_load_store_op_none"}, nullptr, &lsn));
        if (lsn) vkDestroyDevice(lsn, nullptr);
    }
    uint32_t separate_stencil11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_separate_stencil_usage",
                   &separate_stencil11_ver) &&
               separate_stencil11_ver == 1,
           "1.1 profile advertises VK_EXT_separate_stencil_usage at spec "
           "version 1");
    {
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
        VkDevice dno = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, {}, nullptr, &dno));
        if (dno) {
            VkImage img = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImage(dno, &ii, nullptr, &img),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "1.1 image stencilUsage requires extension");
            if (img) vkDestroyImage(dno, img, nullptr);
            vkDestroyDevice(dno, nullptr);
        }
        VkDevice dext = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_separate_stencil_usage"}, nullptr, &dext));
        if (dext) {
            VkImage img = VK_NULL_HANDLE;
            VK_CHECK(vkCreateImage(dext, &ii, nullptr, &img));
            if (img) vkDestroyImage(dext, img, nullptr);
            vkDestroyDevice(dext, nullptr);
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
            vkGetPhysicalDeviceImageFormatProperties2(phys, &qi, &qp),
            VK_SUCCESS,
            "1.1 profile query accepts advertised stencilUsage struct");
    }
    uint32_t astc_decode11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_astc_decode_mode", &astc_decode11_ver) &&
               astc_decode11_ver == 1,
           "1.1 profile advertises VK_EXT_astc_decode_mode at spec version 1");
    uint32_t image_compression11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_image_compression_control",
                   &image_compression11_ver) &&
               image_compression11_ver == 1,
           "1.1 profile advertises VK_EXT_image_compression_control at spec "
           "version 1");
    {
        VkPhysicalDeviceImageCompressionControlFeaturesEXT icc{};
        icc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
        icc.imageCompressionControl = VK_FALSE;
        VkPhysicalDeviceFeatures2 iccf2{};
        iccf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        iccf2.pNext = &icc;
        vkGetPhysicalDeviceFeatures2(phys, &iccf2);
        EXPECT(icc.imageCompressionControl == VK_TRUE,
               "1.1 profile reports imageCompressionControl feature true");
        VkDevice d_ext_only = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_image_compression_control"}, nullptr, &d_ext_only));
        if (d_ext_only) vkDestroyDevice(d_ext_only, nullptr);
        icc.imageCompressionControl = VK_TRUE;
        VkDevice d_feat = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_image_compression_control"}, &icc, &d_feat));
        if (d_feat) vkDestroyDevice(d_feat, nullptr);
        VkDevice d_noext = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &icc, &d_noext),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 imageCompressionControl without extension "
                      "rejected");
        if (d_noext) vkDestroyDevice(d_noext, nullptr);
        icc.imageCompressionControl = static_cast<VkBool32>(2);
        VkDevice d_bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(
                          phys, {"VK_EXT_image_compression_control"}, &icc,
                          &d_bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 non-boolean imageCompressionControl rejected");
        if (d_bad) vkDestroyDevice(d_bad, nullptr);
    }
    {
        VkPhysicalDeviceASTCDecodeFeaturesEXT ad{};
        ad.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
        ad.decodeModeSharedExponent = VK_TRUE;
        VkPhysicalDeviceFeatures2 adf2{};
        adf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        adf2.pNext = &ad;
        vkGetPhysicalDeviceFeatures2(phys, &adf2);
        EXPECT(ad.decodeModeSharedExponent == VK_FALSE,
               "1.1 profile reports decodeModeSharedExponent false");
        VkDevice dextonly = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_astc_decode_mode"}, nullptr, &dextonly));
        if (dextonly) vkDestroyDevice(dextonly, nullptr);
        ad.decodeModeSharedExponent = VK_TRUE;
        VkDevice dtrue = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(
                          phys, {"VK_EXT_astc_decode_mode"}, &ad, &dtrue),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 decodeModeSharedExponent true rejected");
        if (dtrue) vkDestroyDevice(dtrue, nullptr);
    }
    uint32_t shader_identifier11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_shader_module_identifier",
                   &shader_identifier11_ver) &&
               shader_identifier11_ver == 1,
           "1.1 profile advertises VK_EXT_shader_module_identifier at spec "
           "version 1");
    uint32_t pp11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_pipeline_properties", &pp11_ver) &&
               pp11_ver == 1,
           "1.1 profile advertises VK_EXT_pipeline_properties at spec "
           "version 1");
    uint32_t ssc11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_subgroup_size_control", &ssc11_ver) &&
               ssc11_ver == 2,
           "1.1 profile advertises VK_EXT_subgroup_size_control at spec "
           "version 2");
    {
        VkPhysicalDeviceSubgroupSizeControlFeatures ssc{};
        ssc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        VkPhysicalDeviceFeatures2 sf2{};
        sf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        sf2.pNext = &ssc;
        vkGetPhysicalDeviceFeatures2(phys, &sf2);
        EXPECT(ssc.subgroupSizeControl == VK_TRUE &&
                   ssc.computeFullSubgroups == VK_TRUE,
               "1.1 profile reports subgroup size control features true");
        VkPhysicalDeviceSubgroupSizeControlProperties sscp{};
        sscp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        VkPhysicalDeviceProperties2 sp2{};
        sp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        sp2.pNext = &sscp;
        vkGetPhysicalDeviceProperties2(phys, &sp2);
        EXPECT(sscp.minSubgroupSize == 32 && sscp.maxSubgroupSize == 32 &&
                   sscp.maxComputeWorkgroupSubgroups == 4 &&
                   sscp.requiredSubgroupSizeStages ==
                       VK_SHADER_STAGE_COMPUTE_BIT,
               "1.1 profile subgroup size control properties are wave32 "
               "compute");
        VkDevice dextonly = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_subgroup_size_control"}, nullptr, &dextonly));
        if (dextonly) vkDestroyDevice(dextonly, nullptr);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &ssc;
            const void* pnext =
                nested ? static_cast<const void*>(&wrap)
                       : static_cast<const void*>(&ssc);
            ssc.subgroupSizeControl = VK_TRUE;
            ssc.computeFullSubgroups = VK_TRUE;
            VkDevice dfull = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                phys, {"VK_EXT_subgroup_size_control"}, pnext, &dfull));
            if (dfull) vkDestroyDevice(dfull, nullptr);
            VkDevice dnoext = VK_NULL_HANDLE;
            EXPECT_RESULT(create_device(phys, {}, pnext, &dnoext),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          nested ? "1.1 nested subgroup features require the "
                                   "extension or core 1.3"
                                 : "1.1 direct subgroup features require "
                                   "the extension or core 1.3");
            if (dnoext) vkDestroyDevice(dnoext, nullptr);
        }
        ssc.subgroupSizeControl = static_cast<VkBool32>(2);
        VkDevice dbad = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(phys, {"VK_EXT_subgroup_size_control"}, &ssc,
                          &dbad),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "1.1 non-boolean subgroupSizeControl rejected");
        if (dbad) vkDestroyDevice(dbad, nullptr);
        ssc.subgroupSizeControl = VK_TRUE;
        ssc.computeFullSubgroups = static_cast<VkBool32>(2);
        dbad = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(phys, {"VK_EXT_subgroup_size_control"}, &ssc,
                          &dbad),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "1.1 non-boolean computeFullSubgroups rejected");
        if (dbad) vkDestroyDevice(dbad, nullptr);
    }
    uint32_t pe11_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_pipeline_executable_properties",
                   &pe11_ver) &&
               pe11_ver == 1,
           "1.1 profile advertises VK_KHR_pipeline_executable_properties at "
           "spec version 1");
    {
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pe{};
        pe.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 pef2{};
        pef2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        pef2.pNext = &pe;
        vkGetPhysicalDeviceFeatures2(phys, &pef2);
        EXPECT(pe.pipelineExecutableInfo == VK_TRUE,
               "1.1 profile reports pipelineExecutableInfo feature true");
        VkDevice dextonly = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_pipeline_executable_properties"}, nullptr,
            &dextonly));
        if (dextonly) vkDestroyDevice(dextonly, nullptr);
        pe.pipelineExecutableInfo = VK_TRUE;
        VkDevice dfull = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_pipeline_executable_properties"}, &pe, &dfull));
        if (dfull) vkDestroyDevice(dfull, nullptr);
        VkDevice dnoext = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(phys, {}, &pe, &dnoext),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "1.1 pipelineExecutableInfo feature requires the extension");
        if (dnoext) vkDestroyDevice(dnoext, nullptr);
        pe.pipelineExecutableInfo = static_cast<VkBool32>(2);
        VkDevice dbad = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(
                phys, {"VK_KHR_pipeline_executable_properties"}, &pe,
                &dbad),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "1.1 non-boolean pipelineExecutableInfo rejected");
        if (dbad) vkDestroyDevice(dbad, nullptr);
    }
    {
        VkPhysicalDevicePipelinePropertiesFeaturesEXT pp{};
        pp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 pf2{};
        pf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        pf2.pNext = &pp;
        vkGetPhysicalDeviceFeatures2(phys, &pf2);
        EXPECT(pp.pipelinePropertiesIdentifier == VK_TRUE,
               "1.1 profile reports pipelinePropertiesIdentifier feature "
               "true");
        VkDevice dextonly = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_pipeline_properties"}, nullptr, &dextonly));
        if (dextonly) vkDestroyDevice(dextonly, nullptr);
        pp.pipelinePropertiesIdentifier = VK_TRUE;
        VkDevice dfull = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_pipeline_properties"}, &pp, &dfull));
        if (dfull) vkDestroyDevice(dfull, nullptr);
        VkDevice dnoext = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(phys, {}, &pp, &dnoext),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "1.1 pipelinePropertiesIdentifier feature requires the "
            "extension");
        if (dnoext) vkDestroyDevice(dnoext, nullptr);
        pp.pipelinePropertiesIdentifier = static_cast<VkBool32>(2);
        VkDevice dbad = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(
                phys, {"VK_EXT_pipeline_properties"}, &pp, &dbad),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "1.1 non-boolean pipelinePropertiesIdentifier rejected");
        if (dbad) vkDestroyDevice(dbad, nullptr);
    }
    uint32_t minlod11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_image_view_min_lod", &minlod11_ver) &&
               minlod11_ver == 1,
           "1.1 profile advertises VK_EXT_image_view_min_lod at spec "
           "version 1");
    {
        VkPhysicalDeviceImageViewMinLodFeaturesEXT minlod{};
        minlod.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 mf2{};
        mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mf2.pNext = &minlod;
        vkGetPhysicalDeviceFeatures2(phys, &mf2);
        EXPECT(minlod.minLod == VK_TRUE,
               "1.1 profile reports minLod feature true");
        VkDevice d_ext = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_image_view_min_lod"}, nullptr, &d_ext));
        if (d_ext) vkDestroyDevice(d_ext, nullptr);
        minlod.minLod = VK_TRUE;
        VkDevice d_feat = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_image_view_min_lod"}, &minlod, &d_feat));
        if (d_feat) vkDestroyDevice(d_feat, nullptr);
        VkDevice d_noext = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &minlod, &d_noext),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 minLod feature requires the extension");
        if (d_noext) vkDestroyDevice(d_noext, nullptr);
        minlod.minLod = static_cast<VkBool32>(2);
        VkDevice d_bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(
                          phys, {"VK_EXT_image_view_min_lod"}, &minlod,
                          &d_bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 non-boolean minLod rejected");
        if (d_bad) vkDestroyDevice(d_bad, nullptr);
    }
    uint32_t subpass_feedback11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_subpass_merge_feedback",
                   &subpass_feedback11_ver) &&
               subpass_feedback11_ver == 2,
           "1.1 profile advertises VK_EXT_subpass_merge_feedback at spec "
           "version 2");
    {
        VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT smf{};
        smf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 sf2{};
        sf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        sf2.pNext = &smf;
        vkGetPhysicalDeviceFeatures2(phys, &sf2);
        EXPECT(smf.subpassMergeFeedback == VK_TRUE,
               "1.1 profile reports subpassMergeFeedback feature true");
        VkDevice d_ext = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_subpass_merge_feedback"}, nullptr, &d_ext));
        if (d_ext) vkDestroyDevice(d_ext, nullptr);
        smf.subpassMergeFeedback = VK_TRUE;
        VkDevice d_feat = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_subpass_merge_feedback"}, &smf, &d_feat));
        if (d_feat) vkDestroyDevice(d_feat, nullptr);
        smf.subpassMergeFeedback = static_cast<VkBool32>(2);
        VkDevice d_bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(
                          phys, {"VK_EXT_subpass_merge_feedback"}, &smf,
                          &d_bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 non-boolean subpassMergeFeedback rejected");
        if (d_bad) vkDestroyDevice(d_bad, nullptr);
    }
    uint32_t shader_expect_assume11_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_shader_expect_assume",
                   &shader_expect_assume11_ver) &&
               shader_expect_assume11_ver == 1,
           "1.1 profile advertises VK_KHR_shader_expect_assume at spec "
           "version 1");
    uint32_t relaxed_ext_inst11_ver = 0;
    EXPECT(has_ext(dexts,
                   "VK_KHR_shader_relaxed_extended_instruction",
                   &relaxed_ext_inst11_ver) &&
               relaxed_ext_inst11_ver == 1,
           "1.1 profile advertises VK_KHR_shader_relaxed_extended_instruction "
           "at spec version 1");
    uint32_t replicated11_ver = 0;
    EXPECT(has_ext(dexts, "VK_EXT_shader_replicated_composites",
                   &replicated11_ver) &&
               replicated11_ver == 1,
           "1.1 profile advertises VK_EXT_shader_replicated_composites at "
           "spec version 1");
    uint32_t workgroup_explicit11_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_workgroup_memory_explicit_layout",
                   &workgroup_explicit11_ver) &&
               workgroup_explicit11_ver == 1,
           "1.1 profile advertises VK_KHR_workgroup_memory_explicit_layout "
           "at spec version 1");
    uint32_t line11_ver = 0;
    uint32_t line_ext11_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_line_rasterization", &line11_ver) &&
               line11_ver == 1,
           "1.1 profile advertises VK_KHR_line_rasterization at spec "
           "version 1");
    EXPECT(has_ext(dexts, "VK_EXT_line_rasterization", &line_ext11_ver) &&
               line_ext11_ver == 1,
           "1.1 profile advertises VK_EXT_line_rasterization alias at spec "
           "version 1");
    uint32_t gp11_ver = 0;
    uint32_t gpq11_ver = 0;
    uint32_t gpl11_ver = 0;
    EXPECT(has_ext(dexts, "VK_KHR_global_priority", &gp11_ver) &&
               gp11_ver == 1,
           "1.1 profile advertises VK_KHR_global_priority at spec version 1");
    EXPECT(has_ext(dexts, "VK_EXT_global_priority_query", &gpq11_ver) &&
               gpq11_ver == 1,
           "1.1 profile advertises VK_EXT_global_priority_query at spec "
           "version 1");
    EXPECT(has_ext(dexts, "VK_EXT_global_priority", &gpl11_ver) &&
               gpl11_ver == 2,
           "1.1 profile advertises VK_EXT_global_priority at spec version 2");
    {
        VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR gpq{};
        gpq.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 gf2{};
        gf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        gf2.pNext = &gpq;
        vkGetPhysicalDeviceFeatures2(phys, &gf2);
        EXPECT(gpq.globalPriorityQuery == VK_TRUE,
               "1.1 profile reports globalPriorityQuery true");
        VkQueueFamilyGlobalPriorityPropertiesKHR gprops{};
        gprops.sType =
            VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR;
        VkQueueFamilyProperties2 gqf{};
        gqf.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
        gqf.pNext = &gprops;
        uint32_t gqc = 1;
        vkGetPhysicalDeviceQueueFamilyProperties2(phys, &gqc, &gqf);
        bool unused_zero = true;
        for (uint32_t i = 1; i < VK_MAX_GLOBAL_PRIORITY_SIZE_KHR; ++i)
            if (gprops.priorities[i] != 0) unused_zero = false;
        EXPECT(gqc == 1 && gprops.priorityCount == 1 &&
                   gprops.priorities[0] ==
                       VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR &&
                   unused_zero,
               "1.1 profile queue-family global priority list matches "
               "default profile");
        VkDevice dgp_khr = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_global_priority"}, nullptr, &dgp_khr));
        if (dgp_khr) vkDestroyDevice(dgp_khr, nullptr);
        VkDevice dgp_ext = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys,
            {"VK_EXT_global_priority_query",
             "VK_EXT_global_priority"},
            nullptr, &dgp_ext));
        if (dgp_ext) vkDestroyDevice(dgp_ext, nullptr);
        VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR gpqf{};
        gpqf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
        gpqf.globalPriorityQuery = VK_TRUE;
        VkDevice dgp_feat = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_global_priority"}, &gpqf, &dgp_feat));
        if (dgp_feat) vkDestroyDevice(dgp_feat, nullptr);
        VkDevice dgp_noext = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &gpqf, &dgp_noext),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 globalPriorityQuery feature requires extension");
        if (dgp_noext) vkDestroyDevice(dgp_noext, nullptr);
        gpqf.globalPriorityQuery = static_cast<VkBool32>(2);
        VkDevice dgp_bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(
                          phys, {"VK_KHR_global_priority"}, &gpqf,
                          &dgp_bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 non-boolean globalPriorityQuery rejected");
        if (dgp_bad) vkDestroyDevice(dgp_bad, nullptr);
    }
    {
        VkPhysicalDeviceLineRasterizationFeaturesKHR lf{};
        lf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 lf2{};
        lf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        lf2.pNext = &lf;
        vkGetPhysicalDeviceFeatures2(phys, &lf2);
        EXPECT(lf.rectangularLines == VK_TRUE &&
                   lf.bresenhamLines == VK_FALSE &&
                   lf.smoothLines == VK_FALSE &&
                   lf.stippledRectangularLines == VK_FALSE &&
                   lf.stippledBresenhamLines == VK_FALSE &&
                   lf.stippledSmoothLines == VK_FALSE,
               "1.1 profile line features report only rectangularLines");
        VkPhysicalDeviceLineRasterizationPropertiesKHR lp{};
        lp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 lp2{};
        lp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        lp2.pNext = &lp;
        vkGetPhysicalDeviceProperties2(phys, &lp2);
        EXPECT(lp.lineSubPixelPrecisionBits == 4,
               "1.1 profile lineSubPixelPrecisionBits reports 4");
    }
    {
        VkDevice fd = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_pipeline_creation_feedback"}, nullptr, &fd));
        if (fd) vkDestroyDevice(fd, nullptr);
    }
    {
        VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT smi{};
        smi.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 sf2{};
        sf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        sf2.pNext = &smi;
        vkGetPhysicalDeviceFeatures2(phys, &sf2);
        EXPECT(smi.shaderModuleIdentifier == VK_TRUE,
               "1.1 profile reports shaderModuleIdentifier feature true");
        // On the 1.1 profile the extension dependency requires
        // VK_EXT_pipeline_creation_cache_control (no core Vulkan 1.3).
        VkDevice dmiss = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(phys, {"VK_EXT_shader_module_identifier"}, nullptr,
                          &dmiss),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "1.1 shader-module-identifier requires pipeline_creation_cache_"
            "control");
        if (dmiss) vkDestroyDevice(dmiss, nullptr);
        const std::vector<const char*> both = {
            "VK_EXT_shader_module_identifier",
            "VK_EXT_pipeline_creation_cache_control"};
        VkDevice dextonly = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, both, nullptr, &dextonly));
        if (dextonly) {
            EXPECT(vkGetDeviceProcAddr(dextonly,
                                       "vkGetShaderModuleIdentifierEXT") !=
                           nullptr &&
                       vkGetDeviceProcAddr(
                           dextonly,
                           "vkGetShaderModuleCreateInfoIdentifierEXT") !=
                           nullptr,
                   "1.1 shader-module-identifier commands resolve with both "
                   "extensions enabled");
            vkDestroyDevice(dextonly, nullptr);
        }
        smi.shaderModuleIdentifier = VK_TRUE;
        VkDevice dfull = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, both, &smi, &dfull));
        if (dfull) {
            EXPECT(vkGetDeviceProcAddr(dfull,
                                       "vkGetShaderModuleIdentifierEXT") !=
                       nullptr,
                   "1.1 shader-module-identifier command resolves with "
                   "feature enabled");
            vkDestroyDevice(dfull, nullptr);
        }
        smi.shaderModuleIdentifier = static_cast<VkBool32>(2);
        VkDevice dbad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, both, &smi, &dbad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 non-boolean shaderModuleIdentifier rejected");
        if (dbad) vkDestroyDevice(dbad, nullptr);
    }
    {
        VkPhysicalDeviceShaderExpectAssumeFeaturesKHR ea{};
        ea.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 ef2{};
        ef2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        ef2.pNext = &ea;
        vkGetPhysicalDeviceFeatures2(phys, &ef2);
        EXPECT(ea.shaderExpectAssume == VK_TRUE,
               "1.1 profile reports shaderExpectAssume feature true");
        VkDevice dextonly = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_shader_expect_assume"}, nullptr, &dextonly));
        if (dextonly) vkDestroyDevice(dextonly, nullptr);
        ea.shaderExpectAssume = VK_TRUE;
        VkDevice dfull = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_shader_expect_assume"}, &ea, &dfull));
        if (dfull) vkDestroyDevice(dfull, nullptr);
        VkDevice dnoext = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &ea, &dnoext),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 shaderExpectAssume feature requires the extension");
        if (dnoext) vkDestroyDevice(dnoext, nullptr);
        ea.shaderExpectAssume = static_cast<VkBool32>(2);
        VkDevice dbad = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(phys, {"VK_KHR_shader_expect_assume"}, &ea, &dbad),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "1.1 non-boolean shaderExpectAssume rejected");
        if (dbad) vkDestroyDevice(dbad, nullptr);
    }
    {
        VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR rl{};
        rl.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 rf2{};
        rf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        rf2.pNext = &rl;
        vkGetPhysicalDeviceFeatures2(phys, &rf2);
        EXPECT(rl.shaderRelaxedExtendedInstruction == VK_TRUE,
               "1.1 profile reports shaderRelaxedExtendedInstruction true");
        VkDevice dextonly = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys,
            {"VK_KHR_shader_relaxed_extended_instruction"}, nullptr,
            &dextonly));
        if (dextonly) vkDestroyDevice(dextonly, nullptr);
        rl.shaderRelaxedExtendedInstruction = VK_TRUE;
        VkDevice dfull = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys,
            {"VK_KHR_shader_relaxed_extended_instruction"}, &rl, &dfull));
        if (dfull) vkDestroyDevice(dfull, nullptr);
        VkDevice dnoext = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &rl, &dnoext),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 shaderRelaxedExtendedInstruction feature requires "
                      "extension");
        if (dnoext) vkDestroyDevice(dnoext, nullptr);
        rl.shaderRelaxedExtendedInstruction = static_cast<VkBool32>(2);
        VkDevice dbad = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(
                phys,
                {"VK_KHR_shader_relaxed_extended_instruction"}, &rl,
                &dbad),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "1.1 non-boolean shaderRelaxedExtendedInstruction rejected");
        if (dbad) vkDestroyDevice(dbad, nullptr);
    }
    {
        VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT rc{};
        rc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 rf2{};
        rf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        rf2.pNext = &rc;
        vkGetPhysicalDeviceFeatures2(phys, &rf2);
        EXPECT(rc.shaderReplicatedComposites == VK_TRUE,
               "1.1 profile reports shaderReplicatedComposites true");
        VkDevice dextonly = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_shader_replicated_composites"}, nullptr,
            &dextonly));
        if (dextonly) vkDestroyDevice(dextonly, nullptr);
        rc.shaderReplicatedComposites = VK_TRUE;
        VkDevice dfull = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_shader_replicated_composites"}, &rc, &dfull));
        if (dfull) vkDestroyDevice(dfull, nullptr);
        VkDevice dnoext = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &rc, &dnoext),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 shaderReplicatedComposites feature requires "
                      "extension");
        if (dnoext) vkDestroyDevice(dnoext, nullptr);
        rc.shaderReplicatedComposites = static_cast<VkBool32>(2);
        VkDevice dbad = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(
                phys, {"VK_EXT_shader_replicated_composites"}, &rc, &dbad),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "1.1 non-boolean shaderReplicatedComposites rejected");
        if (dbad) vkDestroyDevice(dbad, nullptr);
    }
    {
        VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mut{};
        mut.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
        mut.mutableDescriptorType = VK_FALSE;
        VkPhysicalDeviceFeatures2 mf2{};
        mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mf2.pNext = &mut;
        vkGetPhysicalDeviceFeatures2(phys, &mf2);
        EXPECT(mut.mutableDescriptorType == VK_TRUE,
               "1.1 profile reports mutableDescriptorType feature true");
    }
    {
        VkPhysicalDeviceImageRobustnessFeaturesEXT ir{};
        ir.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
        ir.robustImageAccess = VK_FALSE;
        VkPhysicalDeviceFeatures2 irf2{};
        irf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        irf2.pNext = &ir;
        vkGetPhysicalDeviceFeatures2(phys, &irf2);
        EXPECT(ir.robustImageAccess == VK_TRUE,
               "1.1 profile reports VK_EXT_image_robustness robustImageAccess "
               "true");
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_image_robustness"}, nullptr, &d));
        if (d) vkDestroyDevice(d, nullptr);
        for (bool nested : {false, true}) {
            ir.robustImageAccess = VK_TRUE;
            VkPhysicalDeviceFeatures2 nf2{};
            nf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            nf2.pNext = &ir;
            VkDevice okd = VK_NULL_HANDLE;
            VK_CHECK(create_device(
                phys, {"VK_EXT_image_robustness"},
                nested ? static_cast<const void*>(&nf2)
                       : static_cast<const void*>(&ir),
                &okd));
            if (okd) vkDestroyDevice(okd, nullptr);
        }
        ir.robustImageAccess = VK_TRUE;
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &ir, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 robustImageAccess feature requires the extension");
        if (bad) vkDestroyDevice(bad, nullptr);
        ir.robustImageAccess = static_cast<VkBool32>(2);
        bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(
                          phys, {"VK_EXT_image_robustness"}, &ir, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 non-boolean robustImageAccess rejected");
        if (bad) vkDestroyDevice(bad, nullptr);
    }
    {
        VkPhysicalDeviceShaderFloatControls2FeaturesKHR fc2{};
        fc2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 fc2f2{};
        fc2f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        fc2f2.pNext = &fc2;
        vkGetPhysicalDeviceFeatures2(phys, &fc2f2);
        EXPECT(fc2.shaderFloatControls2 == VK_TRUE,
               "1.1 profile reports shaderFloatControls2 feature true");
    }
    {
        VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR rot{};
        rot.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &rot;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(rot.shaderSubgroupRotate == VK_TRUE &&
                   rot.shaderSubgroupRotateClustered == VK_TRUE,
               "1.1 profile reports subgroup rotate features true");
        VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR ucf{};
        ucf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 uf2{};
        uf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        uf2.pNext = &ucf;
        vkGetPhysicalDeviceFeatures2(phys, &uf2);
        EXPECT(ucf.shaderSubgroupUniformControlFlow == VK_TRUE,
               "1.1 profile reports shaderSubgroupUniformControlFlow true");
        VkDevice ucfd = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_shader_subgroup_uniform_control_flow"}, &ucf,
            &ucfd));
        if (ucfd) vkDestroyDevice(ucfd, nullptr);
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxreconv{};
        maxreconv.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 mf2{};
        mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mf2.pNext = &maxreconv;
        vkGetPhysicalDeviceFeatures2(phys, &mf2);
        EXPECT(maxreconv.shaderMaximalReconvergence == VK_TRUE,
               "1.1 profile reports shaderMaximalReconvergence true");
        VkDevice maxd = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_shader_maximal_reconvergence"}, &maxreconv,
            &maxd));
        if (maxd) vkDestroyDevice(maxd, nullptr);
        VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT sliced_feat{};
        sliced_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 sf2{};
        sf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        sf2.pNext = &sliced_feat;
        vkGetPhysicalDeviceFeatures2(phys, &sf2);
        EXPECT(sliced_feat.imageSlicedViewOf3D == VK_TRUE,
               "1.1 profile reports imageSlicedViewOf3D true");
        VkDevice sd = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_image_sliced_view_of_3d"}, &sliced_feat, &sd));
        if (sd) vkDestroyDevice(sd, nullptr);
        VkPhysicalDeviceImage2DViewOf3DFeaturesEXT i2v_feat{};
        i2v_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 i2v_f2{};
        i2v_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        i2v_f2.pNext = &i2v_feat;
        vkGetPhysicalDeviceFeatures2(phys, &i2v_f2);
        EXPECT(i2v_feat.image2DViewOf3D == VK_TRUE &&
                   i2v_feat.sampler2DViewOf3D == VK_TRUE,
               "1.1 profile reports image2DViewOf3D/sampler2DViewOf3D true");
        VkDevice i2vd = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, {"VK_EXT_image_2d_view_of_3d"},
                               &i2v_feat, &i2vd));
        if (i2vd) vkDestroyDevice(i2vd, nullptr);
        VkImageFormatProperties ifp11{};
        EXPECT_RESULT(
            vkGetPhysicalDeviceImageFormatProperties(
                phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
                VK_IMAGE_TILING_LINEAR,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &ifp11),
            VK_SUCCESS,
            "1.1 profile 3D 2D-view-compatible query agrees");
    }
    {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {"VK_KHR_spirv_1_4"}, nullptr, &d),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "VK_KHR_spirv_1_4 requires shader_float_controls at 1.1");
        VkDevice ok = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_shader_float_controls", "VK_KHR_spirv_1_4"},
            nullptr, &ok));
        if (ok) vkDestroyDevice(ok, nullptr);
    }
    {
        // VK_KHR_shader_float_controls2 requires Vulkan 1.1 AND
        // VK_KHR_shader_float_controls.  Test both missing dependency and
        // extension-only/full feature devices at the 1.1 profile.
        VkDevice d = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_device(phys, {"VK_KHR_shader_float_controls2"}, nullptr,
                          &d),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "VK_KHR_shader_float_controls2 requires shader_float_controls at "
            "1.1");
        if (d) vkDestroyDevice(d, nullptr);
        VkDevice ok = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, {"VK_KHR_shader_float_controls",
                                       "VK_KHR_shader_float_controls2"},
                               nullptr, &ok));
        if (ok) vkDestroyDevice(ok, nullptr);
        VkPhysicalDeviceShaderFloatControls2FeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
        f.shaderFloatControls2 = VK_TRUE;
        VkDevice full = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_shader_float_controls",
                   "VK_KHR_shader_float_controls2"},
            &f, &full));
        if (full) vkDestroyDevice(full, nullptr);
        VkDevice noext = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &f, &noext),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "shaderFloatControls2 feature requires the extension");
        if (noext) vkDestroyDevice(noext, nullptr);
        f.shaderFloatControls2 = static_cast<VkBool32>(2);
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(
                          phys,
                          {"VK_KHR_shader_float_controls",
                           "VK_KHR_shader_float_controls2"},
                          &f, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "non-boolean shaderFloatControls2 rejected");
        if (bad) vkDestroyDevice(bad, nullptr);
    }

    // Hidden post-1.1 KHR extension cannot be enabled at 1.1.
    {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {"VK_KHR_synchronization2"}, nullptr,
                                    &d),
                      VK_ERROR_EXTENSION_NOT_PRESENT,
                      "1.1 profile rejects hidden synchronization2 extension");
    }
    // Dependency missing at 1.1: imageless framing needs image_format_list.
    {
        VkDevice d = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {"VK_KHR_imageless_framebuffer"},
                                    nullptr, &d),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 imageless framebuffer requires image_format_list");
        VkDevice ok = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_KHR_imageless_framebuffer", "VK_KHR_image_format_list"},
            nullptr, &ok));
        if (ok) {
            vkDestroyDevice(ok, nullptr);
            // extension alias resolves, core 1.2 name stays absent
            VkDevice d2 = VK_NULL_HANDLE;
            VK_CHECK(create_device(phys, {"VK_KHR_image_format_list"}, nullptr,
                                   &d2));
            if (d2) {
                EXPECT(vkGetDeviceProcAddr(d2, "vkBindBufferMemory2") !=
                           nullptr,
                       "1.1 core device command resolves");
                EXPECT(vkGetDeviceProcAddr(d2, "vkBindBufferMemory2KHR") ==
                           nullptr &&
                           vkGetDeviceProcAddr(
                               d2, "vkGetSemaphoreCounterValueKHR") == nullptr,
                       "disabled extension aliases are null at 1.1");
                EXPECT(vkGetDeviceProcAddr(
                           d2, "vkGetSemaphoreCounterValue") == nullptr &&
                           vkGetDeviceProcAddr(d2, "vkCreateRenderPass2") ==
                               nullptr,
                       "core 1.2 names are null on a 1.1 device");
                vkDestroyDevice(d2, nullptr);
            }
        }
    }
    // Enabling all advertised 1.1-profile extensions satisfies dependencies.
    {
        std::vector<const char*> all;
        for (const VkExtensionProperties& e : dexts) all.push_back(e.extensionName);
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, all, nullptr, &d));
        if (d) vkDestroyDevice(d, nullptr);
    }
    // Timeline-semaphore extension alias gating at 1.1.
    {
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, {"VK_KHR_timeline_semaphore"}, nullptr,
                               &d));
        if (d) {
            EXPECT(vkGetDeviceProcAddr(d, "vkGetSemaphoreCounterValueKHR") !=
                       nullptr &&
                       vkGetDeviceProcAddr(d, "vkWaitSemaphoresKHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(d, "vkSignalSemaphoreKHR") !=
                           nullptr,
                   "enabled timeline semaphore KHR aliases resolve");
            EXPECT(vkGetDeviceProcAddr(d, "vkGetSemaphoreCounterValue") ==
                       nullptr,
                   "core 1.2 timeline name remains null on a 1.1 device");
            vkDestroyDevice(d, nullptr);
        }
    }
    // Core 1.1 feature structs accepted without enabling their extensions;
    // Vulkan 1.2-only feature struct requires its extension on 1.1.
    {
        VkPhysicalDeviceMultiviewFeatures mv{};
        mv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
        mv.multiview = VK_TRUE;
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, {}, &mv, &d));
        if (d) vkDestroyDevice(d, nullptr);

        VkPhysicalDeviceTimelineSemaphoreFeatures tl{};
        tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        tl.timelineSemaphore = VK_TRUE;
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &tl, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "timeline feature requires 1.2 or KHR extension at 1.1");
        VkDevice good = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, {"VK_KHR_timeline_semaphore"}, &tl,
                               &good));
        if (good) vkDestroyDevice(good, nullptr);
    }
    // VK_EXT_ycbcr_2plane_444_formats is advertised at 1.1 and gates the
    // four 2-plane 4:4:4 formats on the ycbcr2plane444Formats feature.
    {
        EXPECT(has_ext(dexts, "VK_EXT_ycbcr_2plane_444_formats"),
               "1.1 profile advertises VK_EXT_ycbcr_2plane_444_formats");
        const VkFormat k2plane444[] = {
            VK_FORMAT_G8_B8R8_2PLANE_444_UNORM,
            VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16,
            VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16,
            VK_FORMAT_G16_B16R16_2PLANE_444_UNORM,
        };
        VkPhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT y2f{};
        y2f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_2_PLANE_444_FORMATS_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &y2f;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(y2f.ycbcr2plane444Formats == VK_TRUE,
               "1.1 profile reports ycbcr2plane444Formats true");
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT |
            VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT;
        for (VkFormat fmt : k2plane444) {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(phys, fmt, &fp);
            EXPECT((fp.linearTilingFeatures & need) == need &&
                       (fp.optimalTilingFeatures & need) == need &&
                       fp.bufferFeatures == 0,
                   "1.1 profile reports 2-plane 444 format features");
            VkImageFormatProperties ifp{};
            EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                       phys, fmt, VK_IMAGE_TYPE_2D,
                       VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT, 0,
                       &ifp) == VK_SUCCESS,
                   "1.1 profile accepts 2-plane 444 image format query");
        }
        VkFormatProperties fp3{};
        vkGetPhysicalDeviceFormatProperties(
            phys, VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM, &fp3);
        EXPECT((fp3.optimalTilingFeatures &
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0,
               "1.1 profile keeps 3-plane 444 sample support");

        VkPhysicalDeviceSamplerYcbcrConversionFeatures ycf{};
        ycf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
        ycf.samplerYcbcrConversion = VK_TRUE;
        auto try_image = [](VkDevice dev, VkFormat fmt) {
            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = fmt;
            ci.extent = {8, 8, 1};
            ci.mipLevels = 1;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            VkResult r = vkCreateImage(dev, &ci, nullptr, &img);
            if (img) vkDestroyImage(dev, img, nullptr);
            return r;
        };
        auto try_conv = [](VkDevice dev, VkFormat fmt) {
            VkSamplerYcbcrConversionCreateInfo kci{};
            kci.sType =
                VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
            kci.format = fmt;
            kci.ycbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
            kci.ycbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
            kci.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
            kci.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
            kci.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
            kci.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
            kci.xChromaOffset = VK_CHROMA_LOCATION_COSITED_EVEN;
            kci.yChromaOffset = VK_CHROMA_LOCATION_COSITED_EVEN;
            kci.chromaFilter = VK_FILTER_NEAREST;
            VkSamplerYcbcrConversion conv = VK_NULL_HANDLE;
            VkResult r = vkCreateSamplerYcbcrConversion(dev, &kci, nullptr,
                                                         &conv);
            if (conv) vkDestroySamplerYcbcrConversion(dev, conv, nullptr);
            return r;
        };
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(create_device(phys, {}, &ycf, &d) == VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "1.1 ycbcr device created for 2-plane 444 rejection");
        if (d) {
            for (VkFormat fmt : k2plane444) {
                EXPECT(try_image(d, fmt) == VK_ERROR_FORMAT_NOT_SUPPORTED,
                       "1.1 profile rejects 2-plane 444 image without "
                       "extension/feature");
                EXPECT(try_conv(d, fmt) == VK_ERROR_FORMAT_NOT_SUPPORTED,
                       "1.1 profile rejects 2-plane 444 conversion without "
                       "extension/feature");
            }
            vkDestroyDevice(d, nullptr);
        }
        // Feature true without extension enable is refused.
        y2f.ycbcr2plane444Formats = VK_TRUE;
        ycf.pNext = &y2f;
        d = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &ycf, &d),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.1 ycbcr2plane444Formats requires extension enable");
        EXPECT(d == VK_NULL_HANDLE, "failed feature device not created");
        // Extension enabled without the feature still rejects formats.
        y2f.ycbcr2plane444Formats = VK_FALSE;
        d = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_ycbcr_2plane_444_formats"}, &ycf, &d));
        if (d) {
            EXPECT(try_image(d, VK_FORMAT_G8_B8R8_2PLANE_444_UNORM) ==
                       VK_ERROR_FORMAT_NOT_SUPPORTED,
                   "1.1 extension without feature rejects 2-plane 444");
            vkDestroyDevice(d, nullptr);
        }
        // Extension + feature enables the formats on 1.1.
        y2f.ycbcr2plane444Formats = VK_TRUE;
        d = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            phys, {"VK_EXT_ycbcr_2plane_444_formats"}, &ycf, &d));
        if (d) {
            for (VkFormat fmt : k2plane444) {
                EXPECT(try_image(d, fmt) == VK_SUCCESS,
                       "1.1 extension + feature 2-plane 444 image positive");
                EXPECT(try_conv(d, fmt) == VK_SUCCESS,
                       "1.1 extension + feature 2-plane 444 conversion "
                       "positive");
            }
            vkDestroyDevice(d, nullptr);
        }
    }
    // VK_EXT_4444_formats is advertised at 1.1 with both packed 4-bit
    // formats gated on the extension and per-format feature bits.
    {
        EXPECT(has_ext(dexts, "VK_EXT_4444_formats"),
               "1.1 profile advertises VK_EXT_4444_formats");
        VkPhysicalDevice4444FormatsFeaturesEXT f4444{};
        f4444.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f4444;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(f4444.formatA4R4G4B4 == VK_TRUE &&
                   f4444.formatA4B4G4R4 == VK_TRUE,
               "1.1 profile reports both VK_EXT_4444_formats features true");
        const VkFormat k4444[] = {VK_FORMAT_A4R4G4B4_UNORM_PACK16,
                                  VK_FORMAT_A4B4G4R4_UNORM_PACK16};
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        for (VkFormat fmt : k4444) {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(phys, fmt, &fp);
            EXPECT(fp.linearTilingFeatures == need &&
                       fp.optimalTilingFeatures == need &&
                       fp.bufferFeatures == 0,
                   "1.1 profile reports bounded 4444 format features");
        }
        auto try_4444 = [](VkDevice dev, VkFormat fmt) {
            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = fmt;
            ci.extent = {8, 8, 1};
            ci.mipLevels = 1;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            VkResult r = vkCreateImage(dev, &ci, nullptr, &img);
            if (img) vkDestroyImage(dev, img, nullptr);
            return r;
        };
        VkDevice d = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &f4444, &d),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "4444 feature requires extension enable at 1.1");
        d = VK_NULL_HANDLE;
        EXPECT(create_device(phys, {"VK_EXT_4444_formats"}, &f4444, &d) ==
                       VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "1.1 4444 extension + feature device created");
        if (d) {
            for (VkFormat fmt : k4444)
                EXPECT(try_4444(d, fmt) == VK_SUCCESS,
                       "1.1 extension + feature 4444 image positive");
            vkDestroyDevice(d, nullptr);
        }
        f4444.formatA4R4G4B4 = VK_TRUE;
        f4444.formatA4B4G4R4 = VK_FALSE;
        d = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, {"VK_EXT_4444_formats"}, &f4444, &d));
        if (d) {
            EXPECT(try_4444(d, VK_FORMAT_A4R4G4B4_UNORM_PACK16) == VK_SUCCESS,
                   "1.1 A4R4G4B4 enabled");
            EXPECT(try_4444(d, VK_FORMAT_A4B4G4R4_UNORM_PACK16) ==
                       VK_ERROR_FORMAT_NOT_SUPPORTED,
                   "1.1 A4R4G4B4 bit does not enable A4B4G4R4");
            vkDestroyDevice(d, nullptr);
        }
        f4444.formatA4R4G4B4 = VK_FALSE;
        f4444.formatA4B4G4R4 = VK_FALSE;
        d = VK_NULL_HANDLE;
        VK_CHECK(create_device(phys, {"VK_EXT_4444_formats"}, &f4444, &d));
        if (d) {
            for (VkFormat fmt : k4444)
                EXPECT(try_4444(d, fmt) == VK_ERROR_FORMAT_NOT_SUPPORTED,
                       "1.1 4444 extension without feature rejects format");
            vkDestroyDevice(d, nullptr);
        }
    }
    // VK_EXT_rgba10x6_formats is advertised at 1.1 with the packed 10-bit
    // RGBA format gated on the extension's feature.
    {
        uint32_t ver = 0;
        EXPECT(has_ext(dexts, "VK_EXT_rgba10x6_formats", &ver) && ver == 1,
               "1.1 profile advertises VK_EXT_rgba10x6_formats at spec 1");
        VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT frgba{};
        frgba.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &frgba;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(frgba.formatRgba10x6WithoutYCbCrSampler == VK_TRUE,
               "1.1 profile reports formatRgba10x6WithoutYCbCrSampler true");
        const VkFormat kFmt =
            VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16;
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(phys, kFmt, &fp);
        EXPECT(fp.linearTilingFeatures == need &&
                   fp.optimalTilingFeatures == need &&
                   fp.bufferFeatures == 0,
               "1.1 profile reports bounded rgba10x6 format features");
        auto try_image = [&](VkDevice dev, VkImageUsageFlags usage) {
            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = kFmt;
            ci.extent = {8, 8, 1};
            ci.mipLevels = 1;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_LINEAR;
            ci.usage = usage;
            ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            VkResult r = vkCreateImage(dev, &ci, nullptr, &img);
            if (img) vkDestroyImage(dev, img, nullptr);
            return r;
        };
        const VkImageUsageFlags sampled =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {}, &frgba, &d),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "rgba10x6 feature requires extension enable at 1.1");
        d = VK_NULL_HANDLE;
        EXPECT(create_device(phys, {"VK_EXT_rgba10x6_formats"}, nullptr, &d) ==
                       VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "1.1 rgba10x6 extension-only device created");
        if (d) {
            EXPECT(try_image(d, sampled) == VK_ERROR_FEATURE_NOT_PRESENT,
                   "1.1 extension without feature rejects sampled rgba10x6 "
                   "image");
            vkDestroyDevice(d, nullptr);
        }
        d = VK_NULL_HANDLE;
        EXPECT(create_device(phys, {"VK_EXT_rgba10x6_formats"}, &frgba, &d) ==
                       VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "1.1 rgba10x6 extension + feature device created");
        if (d) {
            EXPECT(try_image(d, sampled) == VK_SUCCESS,
                   "1.1 extension + feature sampled rgba10x6 image positive");
            vkDestroyDevice(d, nullptr);
        }
    }
    {
        // VK_KHR_maintenance5 depends on
        // (VK_VERSION_1_1 AND VK_KHR_dynamic_rendering) OR VK_VERSION_1_3.
        // This forced 1.1 profile advertises neither dynamic rendering
        // extension nor core 1.3, so the extension is hidden and the feature
        // reports false.
        VkPhysicalDeviceMaintenance5FeaturesKHR m5{};
        m5.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 mf2{};
        mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mf2.pNext = &m5;
        vkGetPhysicalDeviceFeatures2(phys, &mf2);
        EXPECT(m5.maintenance5 == VK_FALSE,
               "forced 1.1 profile reports maintenance5 feature false");
        VkPhysicalDeviceMaintenance5PropertiesKHR mp{};
        mp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 mp2{};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        mp2.pNext = &mp;
        vkGetPhysicalDeviceProperties2(phys, &mp2);
        EXPECT(mp.earlyFragmentMultisampleCoverageAfterSampleCounting ==
                   VK_FALSE &&
               mp.earlyFragmentSampleMaskTestBeforeSampleCounting == VK_FALSE &&
               mp.depthStencilSwizzleOneSupport == VK_FALSE &&
               mp.polygonModePointSize == VK_TRUE &&
               mp.nonStrictSinglePixelWideLinesUseParallelogram == VK_FALSE &&
               mp.nonStrictWideLinesUseParallelogram == VK_TRUE,
               "forced 1.1 profile maintenance5 properties match default");
        VkDevice d5 = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(phys, {"VK_KHR_maintenance5"}, nullptr,
                                    &d5),
                      VK_ERROR_EXTENSION_NOT_PRESENT,
                      "forced 1.1 profile rejects hidden VK_KHR_maintenance5");
        if (d5) vkDestroyDevice(d5, nullptr);
    }
    // Hidden extension features are not advertised under the active 1.1
    // profile, so feature queries agree with extension availability.
    {
        VkPhysicalDeviceSynchronization2Features s2{};
        s2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
        VkPhysicalDeviceMaintenance4Features m4{};
        m4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
        VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures sds{};
        sds.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES;
        VkPhysicalDeviceShaderIntegerDotProductFeatures dot{};
        dot.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{};
        coop.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        VkPhysicalDeviceDynamicRenderingFeatures dr{};
        dr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
        VkPhysicalDeviceImageRobustnessFeaturesEXT ir{};
        ir.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
        s2.pNext = &m4;
        m4.pNext = &sds;
        sds.pNext = &dot;
        dot.pNext = &coop;
        coop.pNext = &dr;
        dr.pNext = &ir;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &s2;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(s2.synchronization2 == VK_FALSE &&
                   m4.maintenance4 == VK_FALSE &&
                   sds.separateDepthStencilLayouts == VK_TRUE &&
                   dot.shaderIntegerDotProduct == VK_FALSE &&
                   coop.cooperativeMatrix == VK_FALSE &&
                   coop.cooperativeMatrixRobustBufferAccess == VK_FALSE &&
                   dr.dynamicRendering == VK_FALSE &&
                   ir.robustImageAccess == VK_TRUE,
               "hidden post-1.1 extension features report false, while "
               "visible separate-depth-stencil-layouts and image-robustness "
               "features report true at 1.1");
    }
    // Features2/Properties2 consistency also holds under the 1.1 profile.
    test_features_properties2_consistency(phys, false);

    // Enabling properties2 instance extension exposes KHR alias at 1.1.
    vkDestroyInstance(inst, nullptr);
    {
        VkInstance i = VK_NULL_HANDLE;
        VK_CHECK(create_instance(
            VK_API_VERSION_1_1,
            {"VK_KHR_get_physical_device_properties2"}, &i));
        if (i) {
            EXPECT(vkGetInstanceProcAddr(i, "vkGetPhysicalDeviceFeatures2") !=
                       nullptr &&
                       vkGetInstanceProcAddr(i,
                                             "vkGetPhysicalDeviceFeatures2KHR") !=
                           nullptr,
                   "1.1 properties2 core and enabled KHR alias resolve");
            vkDestroyInstance(i, nullptr);
        }
    }
}

}  // namespace

int run_info_metadata_default() {
    g_failures = 0;
    test_default_api13();
    if (g_failures) {
        std::fprintf(stderr, "test_info_metadata default: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_info_metadata: PASS (default)\n");
    return 0;
}

int run_info_metadata_profile11() {
    g_failures = 0;
    test_profile11();
    if (g_failures) {
        std::fprintf(stderr, "test_info_metadata profile11: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_info_metadata: PASS (profile11)\n");
    return 0;
}

#ifndef AURORA_INFO_METADATA_NO_MAIN
int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "default";
    if (argc > 2 || (mode != "default" && mode != "profile11")) {
        std::fprintf(stderr, "usage: %s [default|profile11]\n", argv[0]);
        return 2;
    }
    return mode == "profile11" ? run_info_metadata_profile11()
                               : run_info_metadata_default();
}
#endif
