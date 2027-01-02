// Batch-14 K5 descriptor/pipeline/format/feature query conformance matrix.
//
// Checks query consistency across host and RTL backends (extensions, core and
// extension feature structs, limits, format properties, image-format query
// vs actual vkCreateImage), descriptor set/pipeline validation and lifetime,
// update-after-bind observed at submission, and a real dispatch on both
// backends.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "spirv13_modules.hpp"

extern "C" int aurora_icd_live_objects(void);
extern "C" VkResult aurora_icd_test_get_memory_priority(
    VkDevice device, VkDeviceMemory memory, float* pPriority);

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

bool has_extension(const std::vector<VkExtensionProperties>& exts,
                   const char* name) {
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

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
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool sim = false;

    bool init() {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        const char* backend = std::getenv("AURORA_VK_BACKEND");
        sim = backend && std::strcmp(backend, "sim") == 0;
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.shaderInt64 = VK_TRUE;
        f2.features.shaderInt16 = VK_TRUE;
        f2.features.shaderImageGatherExtended = VK_TRUE;
        f2.features.robustBufferAccess = VK_TRUE;
        f2.features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
        VkPhysicalDeviceDescriptorIndexingFeatures di{};
        di.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
        di.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
        di.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
        di.descriptorBindingPartiallyBound = VK_TRUE;
        di.descriptorBindingVariableDescriptorCount = VK_TRUE;
        VkPhysicalDeviceMaintenance4Features m4{};
        m4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
        m4.maintenance4 = VK_TRUE;
        VkPhysicalDevicePrivateDataFeatures pd{};
        pd.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES;
        pd.privateData = VK_TRUE;
        VkPhysicalDevicePipelineCreationCacheControlFeatures pccc{};
        pccc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES;
        pccc.pipelineCreationCacheControl = VK_TRUE;
        VkPhysicalDeviceHostQueryResetFeatures hqr{};
        hqr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
        hqr.hostQueryReset = VK_TRUE;
        VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures sds{};
        sds.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES;
        sds.separateDepthStencilLayouts = VK_TRUE;
        VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT rgba10x6{};
        rgba10x6.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT;
        rgba10x6.formatRgba10x6WithoutYCbCrSampler = VK_TRUE;
        VkPhysicalDeviceDepthBiasControlFeaturesEXT dbc{};
        dbc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT;
        dbc.depthBiasControl = VK_TRUE;
        dbc.leastRepresentableValueForceUnormRepresentation = VK_TRUE;
        dbc.floatRepresentation = VK_TRUE;
        dbc.depthBiasExact = VK_TRUE;
        VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT sliced_feat{};
        sliced_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
        sliced_feat.imageSlicedViewOf3D = VK_TRUE;
        VkPhysicalDeviceImage2DViewOf3DFeaturesEXT image_2d_view{};
        image_2d_view.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
        image_2d_view.image2DViewOf3D = VK_TRUE;
        image_2d_view.sampler2DViewOf3D = VK_TRUE;
        VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT smi{};
        smi.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
        smi.shaderModuleIdentifier = VK_TRUE;
        VkPhysicalDevicePipelinePropertiesFeaturesEXT pp_create{};
        pp_create.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
        pp_create.pipelinePropertiesIdentifier = VK_TRUE;
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR
            pipeline_exec_create{};
        pipeline_exec_create.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        pipeline_exec_create.pipelineExecutableInfo = VK_TRUE;
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxreconv{};
        maxreconv.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
        maxreconv.shaderMaximalReconvergence = VK_TRUE;
        VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT smf{};
        smf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT;
        smf.subpassMergeFeedback = VK_TRUE;
        VkPhysicalDeviceShaderExpectAssumeFeaturesKHR expect_assume{};
        expect_assume.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
        expect_assume.shaderExpectAssume = VK_TRUE;
        VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR
            relaxed_ext_inst{};
        relaxed_ext_inst.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
        relaxed_ext_inst.shaderRelaxedExtendedInstruction = VK_TRUE;
        VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT
            replicated_comp{};
        replicated_comp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
        replicated_comp.shaderReplicatedComposites = VK_TRUE;
        VkPhysicalDeviceShaderFloatControls2FeaturesKHR float_controls2{};
        float_controls2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
        float_controls2.shaderFloatControls2 = VK_TRUE;
        VkPhysicalDeviceImageViewMinLodFeaturesEXT minlod_create{};
        minlod_create.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
        minlod_create.minLod = VK_TRUE;
        VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT nonseamless_create{};
        nonseamless_create.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
        nonseamless_create.nonSeamlessCubeMap = VK_TRUE;
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg_explicit{};
        wg_explicit.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
        wg_explicit.workgroupMemoryExplicitLayout = VK_TRUE;
        wg_explicit.workgroupMemoryExplicitLayoutScalarBlockLayout = VK_TRUE;
        VkPhysicalDeviceLineRasterizationFeaturesKHR line_feat_create{};
        line_feat_create.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
        line_feat_create.rectangularLines = VK_TRUE;
        VkPhysicalDeviceSubgroupSizeControlFeatures subgroup_size_control{};
        subgroup_size_control.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        subgroup_size_control.subgroupSizeControl = VK_TRUE;
        subgroup_size_control.computeFullSubgroups = VK_TRUE;
        VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5{};
        maintenance5.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
        maintenance5.maintenance5 = VK_TRUE;
        VkPhysicalDeviceMaintenance6FeaturesKHR maintenance6{};
        maintenance6.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
        maintenance6.maintenance6 = VK_TRUE;
        VkPhysicalDeviceMaintenance7FeaturesKHR maintenance7{};
        maintenance7.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
        maintenance7.maintenance7 = VK_TRUE;
        VkPhysicalDeviceMemoryPriorityFeaturesEXT memory_priority{};
        memory_priority.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
        memory_priority.memoryPriority = VK_TRUE;
        maintenance6.pNext = &maintenance7;
        maintenance7.pNext = &memory_priority;
        VkPhysicalDeviceImageCompressionControlFeaturesEXT
            image_compression_control{};
        image_compression_control.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
        image_compression_control.imageCompressionControl = VK_TRUE;
        memory_priority.pNext = &image_compression_control;
        di.pNext = &m4;
        m4.pNext = &pd;
        pd.pNext = &pccc;
        pccc.pNext = &hqr;
        hqr.pNext = &sds;
        sds.pNext = &rgba10x6;
        rgba10x6.pNext = &dbc;
        dbc.pNext = &sliced_feat;
        sliced_feat.pNext = &image_2d_view;
        image_2d_view.pNext = &expect_assume;
        expect_assume.pNext = &relaxed_ext_inst;
        relaxed_ext_inst.pNext = &replicated_comp;
        replicated_comp.pNext = &float_controls2;
        float_controls2.pNext = &wg_explicit;
        wg_explicit.pNext = &smi;
        smi.pNext = &maxreconv;
        maxreconv.pNext = &smf;
        smf.pNext = &minlod_create;
        minlod_create.pNext = &nonseamless_create;
        nonseamless_create.pNext = &line_feat_create;
        line_feat_create.pNext = &pp_create;
        pp_create.pNext = &subgroup_size_control;
        subgroup_size_control.pNext = &pipeline_exec_create;
        pipeline_exec_create.pNext = &maintenance5;
        maintenance5.pNext = &maintenance6;
        maintenance6.pNext = &maintenance7;
        maintenance7.pNext = &memory_priority;
        f2.pNext = &di;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pNext = &f2;
        const char* exts[] = {"VK_EXT_descriptor_indexing",
                              "VK_KHR_buffer_device_address",
                              "VK_EXT_rgba10x6_formats",
                              "VK_EXT_depth_bias_control",
                              "VK_EXT_depth_range_unrestricted",
                              "VK_EXT_memory_budget",
                              "VK_EXT_memory_priority",
                              "VK_KHR_map_memory2",
                              "VK_EXT_image_sliced_view_of_3d",
                              "VK_EXT_image_2d_view_of_3d",
                              "VK_EXT_load_store_op_none",
                              "VK_EXT_shader_module_identifier",
                              "VK_KHR_shader_maximal_reconvergence",
                              "VK_EXT_subpass_merge_feedback",
                              "VK_KHR_shader_expect_assume",
                              "VK_KHR_shader_relaxed_extended_instruction",
                              "VK_EXT_shader_replicated_composites",
                              "VK_EXT_shader_stencil_export",
                              "VK_KHR_shader_float_controls",
                              "VK_KHR_shader_float_controls2",
                              "VK_EXT_image_view_min_lod",
                              "VK_KHR_workgroup_memory_explicit_layout",
                              "VK_KHR_line_rasterization",
                              "VK_EXT_pipeline_properties",
                              "VK_KHR_pipeline_executable_properties",
                              "VK_EXT_astc_decode_mode",
                              "VK_KHR_maintenance5",
                              "VK_KHR_maintenance6",
                              "VK_KHR_maintenance7",
                              "VK_EXT_image_compression_control",
                              "VK_KHR_push_descriptor",
                              "VK_EXT_discard_rectangles",
                              "VK_EXT_non_seamless_cube_map"};
        dci.enabledExtensionCount = 33;
        dci.ppEnabledExtensionNames = exts;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        vkGetDeviceQueue(device, 0, 0, &queue);
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = 0;
        VK_CHECK(vkCreateCommandPool(device, &pci, nullptr, &pool));
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cb));
        return true;
    }
    void destroy() {
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        pool = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool make_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                 Buffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &out->buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, out->buffer, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory));
    VK_CHECK(vkBindBufferMemory(ctx.device, out->buffer, out->memory, 0));
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &out->mapped));
    out->size = size;
    std::memset(out->mapped, 0, static_cast<size_t>(size));
    return true;
}
void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

void dump_word(std::vector<uint32_t>* out, uint32_t v) {
    if (out) out->push_back(v);
}

bool query_matrix(Ctx& ctx, std::vector<uint32_t>* dump) {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    const char* required[] = {
        "VK_KHR_shader_float16_int8",
        "VK_KHR_16bit_storage",
        "VK_KHR_8bit_storage",
        "VK_KHR_storage_buffer_storage_class",
        "VK_KHR_shader_non_semantic_info",
        "VK_KHR_shader_integer_dot_product",
        "VK_KHR_timeline_semaphore",
        "VK_KHR_synchronization2",
        "VK_KHR_copy_commands2",
        "VK_EXT_descriptor_indexing",
        "VK_EXT_robustness2",
        "VK_EXT_image_robustness",
        "VK_EXT_shader_module_identifier",
        "VK_EXT_pipeline_properties",
        "VK_KHR_pipeline_executable_properties",
        "VK_EXT_subpass_merge_feedback",
        "VK_KHR_line_rasterization",
        "VK_EXT_line_rasterization",
        "VK_KHR_global_priority",
        "VK_EXT_global_priority_query",
        "VK_EXT_global_priority",
        "VK_KHR_buffer_device_address",
        "VK_KHR_shader_subgroup_extended_types",
        "VK_EXT_subgroup_size_control",
        "VK_KHR_shader_subgroup_rotate",
        "VK_KHR_shader_subgroup_uniform_control_flow",
        "VK_KHR_shader_maximal_reconvergence",
        "VK_KHR_shader_expect_assume",
        "VK_KHR_shader_relaxed_extended_instruction",
        "VK_EXT_shader_replicated_composites",
        "VK_EXT_shader_stencil_export",
        "VK_KHR_shader_float_controls2",
        "VK_KHR_workgroup_memory_explicit_layout",
        "VK_KHR_driver_properties",
        "VK_KHR_shader_atomic_int64",
        "VK_KHR_spirv_1_4",
        "VK_EXT_shader_atomic_float",
        "VK_EXT_shader_atomic_float2",
        "VK_EXT_memory_budget",
        "VK_EXT_memory_priority",
        "VK_KHR_map_memory2",
        "VK_EXT_image_sliced_view_of_3d",
        "VK_EXT_image_view_min_lod",
        "VK_EXT_image_2d_view_of_3d",
        "VK_EXT_mutable_descriptor_type",
        "VK_EXT_pipeline_creation_feedback",
        "VK_EXT_astc_decode_mode",
        "VK_KHR_maintenance5",
        "VK_KHR_maintenance6",
        "VK_KHR_maintenance7",
        "VK_EXT_image_compression_control",
        "VK_EXT_depth_range_unrestricted",
        "VK_EXT_discard_rectangles",
        "VK_EXT_non_seamless_cube_map",
    };
    for (const char* name : required) {
        const bool found = has_extension(exts, name);
        EXPECT(found, (std::string("extension advertised: ") + name).c_str());
        dump_word(dump, found ? 1u : 0u);
    }
    const char* absent[] = {
        "VK_EXT_transform_feedback",
        "VK_EXT_pageable_device_local_memory",
        "VK_KHR_shader_subgroup_clustered",
        "VK_KHR_cooperative_matrix",
    };
    for (const char* name : absent) {
        const bool found = has_extension(exts, name);
        EXPECT(!found, (std::string("extension absent: ") + name).c_str());
        dump_word(dump, found ? 1u : 0u);
    }

    VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
    f16i8.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDevice16BitStorageFeatures s16{};
    s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDevice8BitStorageFeatures s8{};
    s8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    VkPhysicalDeviceDescriptorIndexingFeatures di{};
    di.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    VkPhysicalDeviceRobustness2FeaturesEXT r2{};
    r2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
    VkPhysicalDeviceBufferDeviceAddressFeatures bda{};
    bda.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features v13{};
    v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT sliced_feat{};
    sliced_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
    VkPhysicalDeviceImage2DViewOf3DFeaturesEXT image_2d_view_feat{};
    image_2d_view_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
    VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures subsg{};
    subsg.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
    VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR subrot{};
    subrot.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR;
    VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR subucf{};
    subucf.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR;
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxreconv_q{};
    maxreconv_q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
    VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mutf{};
    mutf.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
    VkPhysicalDeviceImageRobustnessFeaturesEXT image_rob{};
    image_rob.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
    VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT smi_feat{};
    smi_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
    VkPhysicalDevicePipelinePropertiesFeaturesEXT pp_feat{};
    pp_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR
        pipeline_exec_feat{};
    pipeline_exec_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
    VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT smf_feat{};
    smf_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT;
    VkPhysicalDeviceShaderExpectAssumeFeaturesKHR expect_assume_feat{};
    expect_assume_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
    VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR
        relaxed_ext_inst_feat{};
    relaxed_ext_inst_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT
        replicated_comp_feat{};
    replicated_comp_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
    VkPhysicalDeviceShaderFloatControls2FeaturesKHR float_controls2_feat{};
    float_controls2_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
    VkPhysicalDeviceImageViewMinLodFeaturesEXT minlod_feat{};
    minlod_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg_feat{};
    wg_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
    VkPhysicalDeviceASTCDecodeFeaturesEXT astc_decode_feat{};
    astc_decode_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
    VkPhysicalDeviceMemoryPriorityFeaturesEXT memory_priority_feat{};
    memory_priority_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
    VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pageable_feat{};
    pageable_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT;
    pageable_feat.pageableDeviceLocalMemory = VK_TRUE;
    VkPhysicalDeviceImageCompressionControlFeaturesEXT image_comp_feat{};
    image_comp_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
    f16i8.pNext = &s16;
    s16.pNext = &s8;
    s8.pNext = &subsg;
    subsg.pNext = &subrot;
    subrot.pNext = &subucf;
    subucf.pNext = &maxreconv_q;
    maxreconv_q.pNext = &di;
    di.pNext = &r2;
    r2.pNext = &bda;
    bda.pNext = &v12;
    v12.pNext = &v13;
    v13.pNext = &sliced_feat;
    sliced_feat.pNext = &image_2d_view_feat;
    image_2d_view_feat.pNext = &mutf;
    mutf.pNext = &image_rob;
    image_rob.pNext = &smi_feat;
    smi_feat.pNext = &smf_feat;
    smf_feat.pNext = &expect_assume_feat;
    expect_assume_feat.pNext = &relaxed_ext_inst_feat;
    relaxed_ext_inst_feat.pNext = &replicated_comp_feat;
    replicated_comp_feat.pNext = &float_controls2_feat;
    float_controls2_feat.pNext = &wg_feat;
    wg_feat.pNext = &minlod_feat;
    minlod_feat.pNext = &pp_feat;
    pp_feat.pNext = &pipeline_exec_feat;
    pipeline_exec_feat.pNext = &astc_decode_feat;
    astc_decode_feat.pNext = &memory_priority_feat;
    memory_priority_feat.pNext = &pageable_feat;
    pageable_feat.pNext = &image_comp_feat;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f16i8;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    const uint32_t feat_checks[] = {
        f2.features.shaderInt64, f2.features.shaderInt16,
        f2.features.shaderImageGatherExtended,
        f2.features.shaderFloat64, f2.features.geometryShader,
        f2.features.robustBufferAccess,
        f2.features.shaderStorageBufferArrayDynamicIndexing,
        f2.features.fragmentStoresAndAtomics,
        f2.features.vertexPipelineStoresAndAtomics,
        f16i8.shaderFloat16, f16i8.shaderInt8,
        s16.storageBuffer16BitAccess,
        s16.uniformAndStorageBuffer16BitAccess,
        s16.storagePushConstant16, s16.storageInputOutput16,
        s8.storageBuffer8BitAccess, s8.storagePushConstant8,
        subsg.shaderSubgroupExtendedTypes,
        subrot.shaderSubgroupRotate, subrot.shaderSubgroupRotateClustered,
        subucf.shaderSubgroupUniformControlFlow,
        maxreconv_q.shaderMaximalReconvergence,
        di.shaderStorageBufferArrayNonUniformIndexing,
        di.shaderStorageImageArrayNonUniformIndexing,
        di.descriptorBindingStorageBufferUpdateAfterBind,
        di.descriptorBindingSampledImageUpdateAfterBind,
        di.descriptorBindingStorageImageUpdateAfterBind,
        di.descriptorBindingPartiallyBound,
        di.descriptorBindingVariableDescriptorCount,
        di.runtimeDescriptorArray,
        di.shaderSampledImageArrayNonUniformIndexing,
        r2.nullDescriptor, r2.robustBufferAccess2, r2.robustImageAccess2,
        bda.bufferDeviceAddress, bda.bufferDeviceAddressCaptureReplay,
        bda.bufferDeviceAddressMultiDevice,
        v12.subgroupBroadcastDynamicId, v12.shaderSubgroupExtendedTypes,
        v13.synchronization2, v13.shaderIntegerDotProduct,
        v13.dynamicRendering,
        sliced_feat.imageSlicedViewOf3D,
        image_2d_view_feat.image2DViewOf3D,
        image_2d_view_feat.sampler2DViewOf3D,
        mutf.mutableDescriptorType,
        image_rob.robustImageAccess,
        smi_feat.shaderModuleIdentifier,
        pp_feat.pipelinePropertiesIdentifier,
        pipeline_exec_feat.pipelineExecutableInfo,
        smf_feat.subpassMergeFeedback,
        expect_assume_feat.shaderExpectAssume,
        relaxed_ext_inst_feat.shaderRelaxedExtendedInstruction,
        replicated_comp_feat.shaderReplicatedComposites,
        float_controls2_feat.shaderFloatControls2,
        wg_feat.workgroupMemoryExplicitLayout,
        wg_feat.workgroupMemoryExplicitLayoutScalarBlockLayout,
        wg_feat.workgroupMemoryExplicitLayout8BitAccess,
        wg_feat.workgroupMemoryExplicitLayout16BitAccess,
        minlod_feat.minLod,
        astc_decode_feat.decodeModeSharedExponent,
        memory_priority_feat.memoryPriority,
        pageable_feat.pageableDeviceLocalMemory,
        image_comp_feat.imageCompressionControl,
    };
    for (uint32_t v : feat_checks) dump_word(dump, v ? 1u : 0u);
    EXPECT(f2.features.shaderInt16 == VK_TRUE,
           "shaderInt16 advertised");
    EXPECT(f2.features.shaderInt64 == VK_TRUE &&
               f2.features.shaderFloat64 == VK_FALSE,
           "core int64/float64 feature consistency");
    EXPECT(f2.features.shaderImageGatherExtended == VK_TRUE,
           "shaderImageGatherExtended advertised");
    EXPECT(f2.features.shaderResourceMinLod == VK_TRUE,
           "shaderResourceMinLod advertised");
    EXPECT(f2.features.imageCubeArray == VK_TRUE,
           "imageCubeArray advertised");
    EXPECT(f2.features.fragmentStoresAndAtomics == VK_TRUE &&
               f2.features.vertexPipelineStoresAndAtomics == VK_TRUE,
           "graphics-stage storage/atomic features advertised");
    EXPECT(s16.storageBuffer16BitAccess == VK_TRUE &&
               s16.uniformAndStorageBuffer16BitAccess == VK_TRUE &&
               s16.storagePushConstant16 == VK_TRUE &&
               s16.storageInputOutput16 == VK_TRUE &&
               s8.storagePushConstant8 == VK_TRUE,
           "16/8-bit storage and stage I/O features advertised");
    EXPECT(subsg.shaderSubgroupExtendedTypes == VK_TRUE,
           "flat subgroup extended types feature true");
    EXPECT(subrot.shaderSubgroupRotate == VK_TRUE &&
               subrot.shaderSubgroupRotateClustered == VK_TRUE,
           "subgroup rotate and clustered rotate features true");
    EXPECT(subucf.shaderSubgroupUniformControlFlow == VK_TRUE,
           "subgroup uniform control flow feature true");
    EXPECT(maxreconv_q.shaderMaximalReconvergence == VK_TRUE,
           "shader maximal reconvergence feature true");
    EXPECT(r2.nullDescriptor == VK_TRUE &&
               r2.robustBufferAccess2 == VK_TRUE &&
               r2.robustImageAccess2 == VK_TRUE,
           "robustness2 feature consistency");
    EXPECT(v12.shaderSubgroupExtendedTypes == VK_TRUE,
           "subgroup extended types feature true");
    EXPECT(sliced_feat.imageSlicedViewOf3D == VK_TRUE,
           "VK_EXT_image_sliced_view_of_3d feature true");
    EXPECT(image_2d_view_feat.image2DViewOf3D == VK_TRUE &&
               image_2d_view_feat.sampler2DViewOf3D == VK_TRUE,
           "VK_EXT_image_2d_view_of_3d features true");
    EXPECT(mutf.mutableDescriptorType == VK_TRUE,
           "VK_EXT_mutable_descriptor_type feature true");
    EXPECT(image_rob.robustImageAccess == VK_TRUE,
           "VK_EXT_image_robustness robustImageAccess feature true");
    EXPECT(smi_feat.shaderModuleIdentifier == VK_TRUE,
           "VK_EXT_shader_module_identifier feature true");
    EXPECT(pp_feat.pipelinePropertiesIdentifier == VK_TRUE,
           "VK_EXT_pipeline_properties feature true");
    EXPECT(pipeline_exec_feat.pipelineExecutableInfo == VK_TRUE,
           "VK_KHR_pipeline_executable_properties feature true");
    EXPECT(smf_feat.subpassMergeFeedback == VK_TRUE,
           "VK_EXT_subpass_merge_feedback feature true");
    EXPECT(expect_assume_feat.shaderExpectAssume == VK_TRUE,
           "VK_KHR_shader_expect_assume feature true");
    EXPECT(relaxed_ext_inst_feat.shaderRelaxedExtendedInstruction == VK_TRUE,
           "VK_KHR_shader_relaxed_extended_instruction feature true");
    EXPECT(replicated_comp_feat.shaderReplicatedComposites == VK_TRUE,
           "VK_EXT_shader_replicated_composites feature true");
    EXPECT(float_controls2_feat.shaderFloatControls2 == VK_TRUE,
           "VK_KHR_shader_float_controls2 feature true");
    EXPECT(wg_feat.workgroupMemoryExplicitLayout == VK_TRUE &&
               wg_feat.workgroupMemoryExplicitLayoutScalarBlockLayout ==
                   VK_TRUE &&
               wg_feat.workgroupMemoryExplicitLayout8BitAccess ==
                   VK_FALSE &&
               wg_feat.workgroupMemoryExplicitLayout16BitAccess == VK_FALSE,
           "VK_KHR_workgroup_memory_explicit_layout feature truth");
    EXPECT(minlod_feat.minLod == VK_TRUE,
           "VK_EXT_image_view_min_lod feature true");
    EXPECT(astc_decode_feat.decodeModeSharedExponent == VK_FALSE,
           "VK_EXT_astc_decode_mode optional shared-exponent feature false");
    EXPECT(memory_priority_feat.memoryPriority == VK_TRUE,
           "VK_EXT_memory_priority feature true");
    EXPECT(pageable_feat.pageableDeviceLocalMemory == VK_FALSE,
           "VK_EXT_pageable_device_local_memory feature false");
    EXPECT(image_comp_feat.imageCompressionControl == VK_TRUE,
           "VK_EXT_image_compression_control mandatory feature true");

    VkPhysicalDeviceSubgroupProperties sg{};
    sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceDescriptorIndexingProperties dip{};
    dip.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sg;
    sg.pNext = &dip;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(sg.subgroupSize == 32 &&
               sg.supportedStages == VK_SHADER_STAGE_COMPUTE_BIT,
           "subgroup query consistency");
    EXPECT((sg.supportedOperations &
            (VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR |
             VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR)) ==
               (VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR |
                VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR),
           "subgroup properties advertise rotate operations");
    dump_word(dump, sg.subgroupSize);
    dump_word(dump, sg.supportedStages);
    dump_word(dump, sg.supportedOperations);
    dump_word(dump, dip.maxUpdateAfterBindDescriptorsInAllPools);
    dump_word(dump, p2.properties.limits.maxComputeWorkGroupCount[0]);
    dump_word(dump, p2.properties.limits.maxComputeWorkGroupCount[1]);
    dump_word(dump, p2.properties.limits.maxComputeWorkGroupCount[2]);
    dump_word(dump, p2.properties.limits.maxComputeWorkGroupSize[0]);
    dump_word(dump, p2.properties.limits.maxDescriptorSetStorageBuffers);
    dump_word(dump, p2.properties.limits.minStorageBufferOffsetAlignment);
    dump_word(dump, p2.properties.limits.minUniformBufferOffsetAlignment);

    // Format property bits for the full supported/rejected format matrix.
    const VkFormat formats[] = {
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT,
        VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT, VK_FORMAT_R32_SFLOAT,
        VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_UINT,
        VK_FORMAT_R16G16B16A16_SINT, VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_R8_UNORM, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT,
    };
    for (VkFormat f : formats) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, f, &fp);
        dump_word(dump, fp.linearTilingFeatures);
        dump_word(dump, fp.optimalTilingFeatures);
        dump_word(dump, fp.bufferFeatures);
    }

    // Query-vs-create consistency matrix (2D linear).
    struct Case {
        VkFormat format;
        VkImageUsageFlags usage;
    };
    const Case cases[] = {
        {VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        {VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        {VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT},
        {VK_FORMAT_R32_UINT,
         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        {VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_SAMPLED_BIT},
        {VK_FORMAT_R32_SINT,
         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        {VK_FORMAT_R32_SFLOAT,
         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        {VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        {VK_FORMAT_R8G8B8A8_UINT,
         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        {VK_FORMAT_R8G8B8A8_SINT, VK_IMAGE_USAGE_STORAGE_BIT},
        {VK_FORMAT_R16G16B16A16_UINT, VK_IMAGE_USAGE_STORAGE_BIT},
        {VK_FORMAT_R8_UNORM,
         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        {VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT},
        {VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT},
        {VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT},
        {VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT},
        {VK_FORMAT_R8_UINT,
         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
             VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        {VK_FORMAT_R8_SINT, VK_IMAGE_USAGE_STORAGE_BIT},
        {VK_FORMAT_R16_UINT, VK_IMAGE_USAGE_STORAGE_BIT},
        {VK_FORMAT_R16_SINT, VK_IMAGE_USAGE_STORAGE_BIT},
        {VK_FORMAT_R16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT},
        {VK_FORMAT_R16G16_UINT, VK_IMAGE_USAGE_STORAGE_BIT},
        {VK_FORMAT_R16G16_SINT, VK_IMAGE_USAGE_STORAGE_BIT},
        {VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT},
        {VK_FORMAT_R8_UINT, VK_IMAGE_USAGE_SAMPLED_BIT},
    };
    for (const Case& c : cases) {
        VkImageFormatProperties ifp{};
        const VkResult qr = vkGetPhysicalDeviceImageFormatProperties(
            ctx.phys, c.format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
            c.usage, 0, &ifp);
        const bool qok = qr == VK_SUCCESS;
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = c.format;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = c.usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult cr = vkCreateImage(ctx.device, &ii, nullptr, &img);
        const bool cok = cr == VK_SUCCESS;
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        if (qok != cok) {
            std::fprintf(stderr,
                         "FAIL: query/create mismatch format %d usage 0x%x "
                         "qok=%d cok=%d\n",
                         static_cast<int>(c.format),
                         static_cast<unsigned>(c.usage), qok ? 1 : 0,
                         cok ? 1 : 0);
            ++g_failures;
        }
        dump_word(dump, qok ? 1u : 0u);
        dump_word(dump, cok ? 1u : 0u);
        if (qok) {
            dump_word(dump, ifp.maxExtent.width);
            dump_word(dump, ifp.maxExtent.height);
            dump_word(dump, ifp.maxMipLevels);
            dump_word(dump, ifp.maxArrayLayers);
            dump_word(dump, ifp.sampleCounts);
        }
    }
    // 3D image query/create consistency for sampled vs storage usage.
    {
        VkImageFormatProperties ifp{};
        VkResult qr = vkGetPhysicalDeviceImageFormatProperties(
            ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
            VK_IMAGE_TILING_LINEAR,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            0, &ifp);
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_3D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 8, 4};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        VkResult cr = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT((qr == VK_SUCCESS) == (cr == VK_SUCCESS),
               "3D sampled query/create consistency");
        dump_word(dump, qr == VK_SUCCESS ? 1u : 0u);
        dump_word(dump, cr == VK_SUCCESS ? 1u : 0u);
        if (qr == VK_SUCCESS) dump_word(dump, ifp.maxExtent.depth);
    }
    return true;
}

bool test_depth_clip_control(Ctx& ctx) {
    // VK_EXT_depth_clip_control metadata, feature query and device-create
    // gating shared by the RefBackend and RTL SimBackend.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false, spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_depth_clip_control") == 0) {
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1,
           "VK_EXT_depth_clip_control advertised at spec version 1");
    VkPhysicalDeviceDepthClipControlFeaturesEXT q{};
    q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &q;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(q.depthClipControl == VK_TRUE,
           "depthClipControl feature advertised true on both backends");
    auto make_dev = [&](const char* ext,
                        VkPhysicalDeviceDepthClipControlFeaturesEXT* feat,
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
            wrap.pNext = feat;
            dci.pNext = &wrap;
        } else if (feat) {
            dci.pNext = feat;
        }
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };
    {
        VkPhysicalDeviceDepthClipControlFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
        feat.depthClipControl = VK_TRUE;
        for (bool nested : {false, true}) {
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(nullptr, &feat, nested, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "depthClipControl feature without extension rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice okay = VK_NULL_HANDLE;
            VK_CHECK(make_dev("VK_EXT_depth_clip_control", &feat, nested,
                              &okay));
            if (okay) vkDestroyDevice(okay, nullptr);
        }
        feat.depthClipControl = static_cast<VkBool32>(2);
        VkDevice badval = VK_NULL_HANDLE;
        EXPECT(make_dev("VK_EXT_depth_clip_control", &feat, true, &badval) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   badval == VK_NULL_HANDLE,
               "non-boolean depthClipControl feature value rejected");
        if (badval) vkDestroyDevice(badval, nullptr);
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(make_dev("VK_EXT_depth_clip_control", nullptr, false,
                        &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_depth_clip_control extension without feature accepted");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }
    std::printf("conformance: VK_EXT_depth_clip_control feature/gating "
                "verified\n");
    return true;
}

bool test_depth_clamp_zero_one(Ctx& ctx) {
    // VK_EXT_depth_clamp_zero_one / VK_KHR_depth_clamp_zero_one metadata,
    // aliased feature query and device-create gating shared by RefBackend and
    // the RTL SimBackend.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t ext_count = 0, khr_count = 0;
    bool ext_v1 = false, khr_v1 = false;
    for (const VkExtensionProperties& e : exts) {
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
    VkPhysicalDeviceDepthClampZeroOneFeaturesEXT q{};
    q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &q;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(q.depthClampZeroOne == VK_TRUE,
           "depthClampZeroOne feature advertised true on both backends");
    auto make_dev = [&](const char* ext,
                        VkPhysicalDeviceDepthClampZeroOneFeaturesEXT* feat,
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
            wrap.pNext = feat;
            dci.pNext = &wrap;
        } else if (feat) {
            dci.pNext = feat;
        }
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };
    {
        VkPhysicalDeviceDepthClampZeroOneFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
        feat.depthClampZeroOne = VK_TRUE;
        for (bool nested : {false, true}) {
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(nullptr, &feat, nested, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "depthClampZeroOne feature without extension rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
            for (const char* ename : {"VK_EXT_depth_clamp_zero_one",
                                      "VK_KHR_depth_clamp_zero_one"}) {
                VkDevice okay = VK_NULL_HANDLE;
                VK_CHECK(make_dev(ename, &feat, nested, &okay));
                if (okay) vkDestroyDevice(okay, nullptr);
            }
        }
        feat.depthClampZeroOne = static_cast<VkBool32>(2);
        VkDevice badval = VK_NULL_HANDLE;
        EXPECT(make_dev("VK_EXT_depth_clamp_zero_one", &feat, true,
                        &badval) == VK_ERROR_FEATURE_NOT_PRESENT &&
                   badval == VK_NULL_HANDLE,
               "non-boolean depthClampZeroOne feature value rejected");
        if (badval) vkDestroyDevice(badval, nullptr);
        for (const char* ename : {"VK_EXT_depth_clamp_zero_one",
                                  "VK_KHR_depth_clamp_zero_one"}) {
            VkDevice nofeat = VK_NULL_HANDLE;
            EXPECT(make_dev(ename, nullptr, false, &nofeat) == VK_SUCCESS &&
                       nofeat != VK_NULL_HANDLE,
                   "depth-clamp-zero-one extension-only device accepted");
            if (nofeat) vkDestroyDevice(nofeat, nullptr);
        }
    }
    {
        uint32_t dcc_count = 0, dcc_khr_count = 0;
        bool dcc_v1 = false;
        for (const VkExtensionProperties& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_depth_clamp_control") == 0) {
                ++dcc_count;
                dcc_v1 = e.specVersion == 1;
            }
            if (std::strcmp(e.extensionName,
                            "VK_KHR_depth_clamp_control") == 0)
                ++dcc_khr_count;
        }
        EXPECT(dcc_count == 1 && dcc_v1 && dcc_khr_count == 0,
               "VK_EXT_depth_clamp_control advertised once at spec version 1 "
               "with no KHR alias");
        VkPhysicalDeviceDepthClampControlFeaturesEXT dq{};
        dq.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 dqf2{};
        dqf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        dqf2.pNext = &dq;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &dqf2);
        EXPECT(dq.depthClampControl == VK_TRUE,
               "depthClampControl feature advertised true on both backends");
        auto make_dcc_dev =
            [&](VkPhysicalDeviceDepthClampControlFeaturesEXT* feat,
                bool nested, bool with_ext, VkDevice* out) -> VkResult {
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
            const char* ext = "VK_EXT_depth_clamp_control";
            dci.enabledExtensionCount = with_ext ? 1u : 0u;
            dci.ppEnabledExtensionNames = with_ext ? &ext : nullptr;
            VkPhysicalDeviceFeatures2 wrap{};
            if (feat && nested) {
                wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                wrap.pNext = feat;
                dci.pNext = &wrap;
            } else if (feat) {
                dci.pNext = feat;
            }
            return vkCreateDevice(ctx.phys, &dci, nullptr, out);
        };
        VkPhysicalDeviceDepthClampControlFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT;
        feat.depthClampControl = VK_TRUE;
        for (bool nested : {false, true}) {
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dcc_dev(&feat, nested, false, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "depthClampControl feature without extension rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice okay = VK_NULL_HANDLE;
            VK_CHECK(make_dcc_dev(&feat, nested, true, &okay));
            if (okay) {
                EXPECT(vkGetDeviceProcAddr(
                           okay, "vkCmdSetDepthClampRangeEXT") != nullptr,
                       "depth clamp range command resolves with extension");
                vkDestroyDevice(okay, nullptr);
            }
        }
        feat.depthClampControl = static_cast<VkBool32>(2);
        VkDevice badval = VK_NULL_HANDLE;
        EXPECT(make_dcc_dev(&feat, true, true, &badval) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   badval == VK_NULL_HANDLE,
               "non-boolean depthClampControl feature value rejected");
        if (badval) vkDestroyDevice(badval, nullptr);
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(make_dcc_dev(nullptr, false, true, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "depth-clamp-control extension-only device accepted");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }
    std::printf("conformance: VK_EXT_depth_clamp_zero_one / "
                "VK_KHR_depth_clamp_zero_one metadata/feature/gating "
                "verified\n");
    std::printf("conformance: VK_EXT_depth_clamp_control "
                "metadata/feature/gating verified\n");
    return true;
}

bool test_depth_range_unrestricted(Ctx& ctx) {
    // VK_EXT_depth_range_unrestricted shared RefBackend/RTL contract: spec-1
    // device extension with no feature struct/new commands, and viewport
    // depth mapping with out-of-[0,1] minDepth/maxDepth on a fixed-point
    // D24_UNORM_S8_UINT depth attachment.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false, spec1 = false;
    uint32_t ext_count = 0;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName,
                        "VK_EXT_depth_range_unrestricted") == 0) {
            ++ext_count;
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1 && ext_count == 1 &&
               VK_EXT_DEPTH_RANGE_UNRESTRICTED_SPEC_VERSION == 1,
           "VK_EXT_depth_range_unrestricted advertised once at spec version "
           "1 (no feature struct)");

    constexpr uint32_t kW = 8, kH = 8;
    const std::vector<uint8_t> vs_blob =
        read_file(std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
    const std::vector<uint8_t> fs_blob =
        read_file(std::string(AURORA_SPV_DIR) + "/depth_tri.frag.spv");
    EXPECT(!vs_blob.empty() && !fs_blob.empty(),
           "depth range depth_tri shaders available");
    if (vs_blob.empty() || fs_blob.empty()) return false;

    struct LocalImage {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        size_t bytes = 0;
    };
    auto make_image = [&](VkFormat fmt, VkImageUsageFlags usage,
                          VkImageAspectFlags aspect, LocalImage* out) -> bool {
        *out = LocalImage{};
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {kW, kH, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) !=
            VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx.device, out->image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        if (vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory) !=
                VK_SUCCESS ||
            vkBindImageMemory(ctx.device, out->image, out->memory, 0) !=
                VK_SUCCESS)
            return false;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = out->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {aspect, 0, 1, 0, 1};
        if (vkCreateImageView(ctx.device, &vi, nullptr, &out->view) !=
            VK_SUCCESS)
            return false;
        out->bytes = static_cast<size_t>(req.size);
        return true;
    };
    auto destroy_image = [&](LocalImage* img) {
        if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
        if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
        if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
        *img = LocalImage{};
    };

    LocalImage color{}, depth{};
    EXPECT(make_image(VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT, &color) &&
               make_image(VK_FORMAT_D24_UNORM_S8_UINT,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                          VK_IMAGE_ASPECT_DEPTH_BIT, &depth),
           "depth range test attachments created");

    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = vs_blob.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(vs_blob.data());
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &vs));
    smi.codeSize = fs_blob.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(fs_blob.data());
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &fs));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));

    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 3u * 6u * sizeof(float);
    bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bci, nullptr, &vb));
    VkMemoryRequirements breq{};
    vkGetBufferMemoryRequirements(ctx.device, vb, &breq);
    VkMemoryAllocateInfo bmai{};
    bmai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    bmai.allocationSize = breq.size;
    bmai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &bmai, nullptr, &vb_mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, vb, vb_mem, 0));

    auto make_pipe = [&](VkViewport vp) -> VkPipeline {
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
        VkRect2D sc{{0, 0}, {kW, kH}};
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
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType =
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;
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
        pri.depthAttachmentFormat = VK_FORMAT_D24_UNORM_S8_UINT;
        pri.stencilAttachmentFormat = VK_FORMAT_D24_UNORM_S8_UINT;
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
        ci.layout = layout;
        VkPipeline p = VK_NULL_HANDLE;
        if (vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci,
                                      nullptr, &p) != VK_SUCCESS) {
            EXPECT(false, "depth range pipeline created");
            return VK_NULL_HANDLE;
        }
        return p;
    };

    auto run_case = [&](VkPipeline pipe, float z, float expect_depth,
                        const char* tag) {
        void* vbm = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vbm));
        const float verts[18] = {
            -0.8f, -0.8f, z, 1.0f, 0.0f, 0.0f,
            0.8f,  -0.8f, z, 1.0f, 0.0f, 0.0f,
            0.0f,  0.8f,  z, 1.0f, 0.0f, 0.0f};
        std::memcpy(vbm, verts, sizeof verts);
        vkUnmapMemory(ctx.device, vb_mem);
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &cbbi));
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
        ri.renderArea = {{0, 0}, {kW, kH}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        vkCmdBeginRendering(ctx.cb, &ri);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
        vkCmdDraw(ctx.cb, 3, 1, 0, 0);
        vkCmdEndRendering(ctx.cb);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        void* cm = nullptr;
        void* dm = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, color.memory, 0, VK_WHOLE_SIZE, 0,
                             &cm));
        VK_CHECK(vkMapMemory(ctx.device, depth.memory, 0, VK_WHOLE_SIZE, 0,
                             &dm));
        const size_t center = (static_cast<size_t>(kH / 2) * kW + kW / 2);
        const uint8_t* cp = static_cast<const uint8_t*>(cm) + center * 4;
        const uint32_t dp =
            static_cast<const uint32_t*>(dm)[center] & 0xFFFFFFu;
        EXPECT(cp[0] == 255 && cp[1] == 0 && cp[2] == 0 && cp[3] == 255,
               (std::string("depth_range_unrestricted colour ") + tag)
                   .c_str());
        const double got = static_cast<double>(dp) / 16777215.0;
        EXPECT(std::fabs(got - expect_depth) < 1e-4,
               (std::string("depth_range_unrestricted depth ") + tag + " got " +
                std::to_string(got) + " want " +
                std::to_string(expect_depth))
                   .c_str());
        const uint32_t corner =
            static_cast<const uint32_t*>(dm)[0] & 0xFFFFFFu;
        EXPECT(corner == 0xFFFFFFu,
               (std::string("depth_range_unrestricted clear ") + tag).c_str());
        vkUnmapMemory(ctx.device, color.memory);
        vkUnmapMemory(ctx.device, depth.memory);
        return true;
    };

    // viewport minDepth < 0, z=0.75 -> 0.5; viewport maxDepth > 1, z=0.25 ->
    // 0.5. Both exercise the untruncated minDepth/maxDepth transform.
    VkPipeline p_a = make_pipe(
        VkViewport{0, 0, float(kW), float(kH), -1.0f, 1.0f});
    VkPipeline p_b = make_pipe(
        VkViewport{0, 0, float(kW), float(kH), 0.0f, 2.0f});
    bool ok = run_case(p_a, 0.75f, 0.5f, "min_out_of_range");
    ok = run_case(p_b, 0.25f, 0.5f, "max_out_of_range") && ok;
    vkDestroyPipeline(ctx.device, p_a, nullptr);
    vkDestroyPipeline(ctx.device, p_b, nullptr);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    destroy_image(&color);
    destroy_image(&depth);
    if (ok)
        std::printf("conformance: VK_EXT_depth_range_unrestricted metadata/"
                    "transform verified\n");
    return ok;
}

bool test_depth_clip_enable(Ctx& ctx) {
    // VK_EXT_depth_clip_enable metadata, feature query, EDS3 dynamic
    // depth-clip feature bits and device-create gating shared by the
    // RefBackend and RTL SimBackend.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false, spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_depth_clip_enable") == 0) {
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1,
           "VK_EXT_depth_clip_enable advertised at spec version 1");
    VkPhysicalDeviceDepthClipEnableFeaturesEXT q{};
    q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT e3{};
    e3.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    q.pNext = &e3;
    f2.pNext = &q;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(q.depthClipEnable == VK_TRUE,
           "depthClipEnable feature advertised true on both backends");
    EXPECT(e3.extendedDynamicState3DepthClipEnable == VK_TRUE &&
               e3.extendedDynamicState3DepthClipNegativeOneToOne == VK_TRUE,
           "EDS3 dynamic depth-clip feature bits advertised true");
    auto make_dev = [&](const char* ext,
                        VkPhysicalDeviceDepthClipEnableFeaturesEXT* feat,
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
            wrap.pNext = feat;
            dci.pNext = &wrap;
        } else if (feat) {
            dci.pNext = feat;
        }
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };
    {
        VkPhysicalDeviceDepthClipEnableFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
        feat.depthClipEnable = VK_TRUE;
        for (bool nested : {false, true}) {
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(nullptr, &feat, nested, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "depthClipEnable feature without extension rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice okay = VK_NULL_HANDLE;
            VK_CHECK(make_dev("VK_EXT_depth_clip_enable", &feat, nested,
                              &okay));
            if (okay) vkDestroyDevice(okay, nullptr);
        }
        feat.depthClipEnable = static_cast<VkBool32>(2);
        VkDevice badval = VK_NULL_HANDLE;
        EXPECT(make_dev("VK_EXT_depth_clip_enable", &feat, true, &badval) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   badval == VK_NULL_HANDLE,
               "non-boolean depthClipEnable feature value rejected");
        if (badval) vkDestroyDevice(badval, nullptr);
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(make_dev("VK_EXT_depth_clip_enable", nullptr, false,
                        &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_depth_clip_enable extension without feature accepted");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }
    std::printf("conformance: VK_EXT_depth_clip_enable feature/gating "
                "verified\n");
    return true;
}

bool test_depth_bias_control(Ctx& ctx) {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false, spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_depth_bias_control") == 0) {
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1,
           "VK_EXT_depth_bias_control advertised at spec version 1");
    VkPhysicalDeviceDepthBiasControlFeaturesEXT q{};
    q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &q;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(q.depthBiasControl == VK_TRUE &&
               q.leastRepresentableValueForceUnormRepresentation == VK_TRUE &&
               q.floatRepresentation == VK_TRUE &&
               q.depthBiasExact == VK_TRUE,
           "VK_EXT_depth_bias_control executed feature bits advertised true");
    EXPECT(vkGetDeviceProcAddr(ctx.device, "vkCmdSetDepthBias2EXT") != nullptr,
           "vkCmdSetDepthBias2EXT proc address resolves");
    auto make_dev = [&](const char* ext,
                        VkPhysicalDeviceDepthBiasControlFeaturesEXT* feat,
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
            wrap.pNext = feat;
            dci.pNext = &wrap;
        } else if (feat) {
            dci.pNext = feat;
        }
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };
    {
        VkPhysicalDeviceDepthBiasControlFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT;
        feat.depthBiasControl = VK_TRUE;
        feat.leastRepresentableValueForceUnormRepresentation = VK_TRUE;
        feat.floatRepresentation = VK_TRUE;
        feat.depthBiasExact = VK_TRUE;
        for (bool nested : {false, true}) {
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(nullptr, &feat, nested, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "depth bias control features without extension rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice okay = VK_NULL_HANDLE;
            VK_CHECK(make_dev("VK_EXT_depth_bias_control", &feat, nested,
                              &okay));
            if (okay) {
                EXPECT(vkGetDeviceProcAddr(okay, "vkCmdSetDepthBias2EXT") !=
                           nullptr,
                       "vkCmdSetDepthBias2EXT resolves on probe device");
                vkDestroyDevice(okay, nullptr);
            }
        }
        feat.floatRepresentation = static_cast<VkBool32>(2);
        VkDevice badval = VK_NULL_HANDLE;
        EXPECT(make_dev("VK_EXT_depth_bias_control", &feat, true, &badval) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   badval == VK_NULL_HANDLE,
               "non-boolean floatRepresentation feature rejected");
        if (badval) vkDestroyDevice(badval, nullptr);
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(make_dev("VK_EXT_depth_bias_control", nullptr, false,
                        &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_depth_bias_control extension without feature accepted");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }
    std::printf("conformance: VK_EXT_depth_bias_control feature/gating "
                "verified\n");
    return true;
}

bool test_4444_formats(Ctx& ctx) {
    // VK_EXT_4444_formats advertisement/feature/format properties and
    // per-device feature gating shared by the RefBackend and RTL backend.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    EXPECT(has_extension(exts, "VK_EXT_4444_formats"),
           "VK_EXT_4444_formats advertised");
    VkPhysicalDevice4444FormatsFeaturesEXT qf{};
    qf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &qf;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(qf.formatA4R4G4B4 == VK_TRUE && qf.formatA4B4G4R4 == VK_TRUE,
           "VK_EXT_4444_formats both feature bits advertised true");
    const VkFormat fmts[2] = {VK_FORMAT_A4R4G4B4_UNORM_PACK16,
                              VK_FORMAT_A4B4G4R4_UNORM_PACK16};
    const VkFormatFeatureFlags need =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_BLIT_SRC_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    for (VkFormat f : fmts) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, f, &fp);
        EXPECT(fp.linearTilingFeatures == need &&
                   fp.optimalTilingFeatures == need &&
                   fp.bufferFeatures == 0,
               "VK_EXT_4444_formats bounded feature bits on both backends");
    }
    auto try_img = [](VkDevice dev, VkFormat f,
                      VkImageUsageFlags usage) -> VkResult {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = f;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        VkResult r = vkCreateImage(dev, &ii, nullptr, &img);
        if (img) vkDestroyImage(dev, img, nullptr);
        return r;
    };
    const VkImageUsageFlags ok_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    // The default conformance device enables neither extension nor feature:
    // formats reject loudly.
    for (VkFormat f : fmts)
        EXPECT(try_img(ctx.device, f, ok_usage) ==
                   VK_ERROR_FORMAT_NOT_SUPPORTED,
               "4444 format rejected without extension/feature on device");
    auto make_dev = [&](const char* ext,
                        VkPhysicalDevice4444FormatsFeaturesEXT* feat,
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
        dci.pNext = feat;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = ext ? 1u : 0u;
        dci.ppEnabledExtensionNames = ext ? &ext : nullptr;
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };
    {
        VkPhysicalDevice4444FormatsFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT;
        feat.formatA4R4G4B4 = VK_TRUE;
        feat.formatA4B4G4R4 = VK_TRUE;
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT(make_dev(nullptr, &feat, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "4444 feature without extension rejected");
        VkDevice d = VK_NULL_HANDLE;
        VK_CHECK(make_dev("VK_EXT_4444_formats", &feat, &d));
        if (d) {
            for (VkFormat f : fmts) {
                EXPECT(try_img(d, f, ok_usage) == VK_SUCCESS,
                       "4444 extension + feature image created");
                EXPECT(try_img(d, f, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ==
                           VK_ERROR_FEATURE_NOT_PRESENT,
                       "4444 attachment usage rejected loudly");
                EXPECT(try_img(d, f, VK_IMAGE_USAGE_STORAGE_BIT) ==
                           VK_ERROR_FEATURE_NOT_PRESENT,
                       "4444 storage usage rejected loudly");
            }
            // View of a compatible 16-bit mandatory format is gated too.
            VkImage img = VK_NULL_HANDLE;
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = VK_FORMAT_B4G4R4A4_UNORM_PACK16;
            ii.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = ok_usage;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VK_CHECK(vkCreateImage(d, &ii, nullptr, &img));
            if (img) {
                VkDeviceMemory mem = VK_NULL_HANDLE;
                VkMemoryRequirements mr{};
                vkGetImageMemoryRequirements(d, img, &mr);
                VkMemoryAllocateInfo ai{};
                ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                ai.allocationSize = mr.size;
                ai.memoryTypeIndex = 0;
                VK_CHECK(vkAllocateMemory(d, &ai, nullptr, &mem));
                VK_CHECK(vkBindImageMemory(d, img, mem, 0));
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = img;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vi.format = VK_FORMAT_A4R4G4B4_UNORM_PACK16;
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkImageView view = VK_NULL_HANDLE;
                EXPECT(vkCreateImageView(d, &vi, nullptr, &view) ==
                           VK_SUCCESS &&
                       view != VK_NULL_HANDLE,
                       "4444 feature view creation accepted");
                if (view) vkDestroyImageView(d, view, nullptr);
                if (mem) vkFreeMemory(d, mem, nullptr);
                vkDestroyImage(d, img, nullptr);
            }
            vkDestroyDevice(d, nullptr);
        }
        // Extension enabled without feature bits rejects both formats.
        VkDevice nofeat = VK_NULL_HANDLE;
        VK_CHECK(make_dev("VK_EXT_4444_formats", nullptr, &nofeat));
        if (nofeat) {
            for (VkFormat f : fmts)
                EXPECT(try_img(nofeat, f, ok_usage) ==
                           VK_ERROR_FORMAT_NOT_SUPPORTED,
                       "4444 extension without feature rejects format");
            vkDestroyDevice(nofeat, nullptr);
        }
    }
    std::printf("conformance: VK_EXT_4444_formats feature/format gating "
                "verified\n");
    return true;
}

bool test_rgba10x6_formats(Ctx& ctx) {
    // VK_EXT_rgba10x6_formats: extension metadata, feature query, bounded
    // format/query/memory/layout/copy contract and disabled-feature gating
    // shared by the RefBackend and RTL SimBackend.
    const VkFormat kFmt = VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16;
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false, spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_rgba10x6_formats") == 0) {
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1,
           "VK_EXT_rgba10x6_formats advertised at spec version 1");

    VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT qf{};
    qf.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &qf;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(qf.formatRgba10x6WithoutYCbCrSampler == VK_TRUE,
           "formatRgba10x6WithoutYCbCrSampler feature advertised true");

    const VkFormatFeatureFlags need =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_BLIT_SRC_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(ctx.phys, kFmt, &fp);
    EXPECT(fp.linearTilingFeatures == need &&
               fp.optimalTilingFeatures == need &&
               fp.bufferFeatures == 0,
           "VK_EXT_rgba10x6_formats bounded transfer/sampled/blit-source "
           "feature bits (no attachment/storage/vertex)");

    // Image format queries must match the bounded 2D single-mip/layer shape.
    auto query = [&](VkFormat fmt, VkImageType type, VkImageTiling tiling,
                     VkImageUsageFlags usage, VkImageCreateFlags flags,
                     VkImageFormatProperties* out) {
        return vkGetPhysicalDeviceImageFormatProperties(
            ctx.phys, fmt, type, tiling, usage, flags, out);
    };
    const VkImageUsageFlags sampled_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags transfer_usage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    for (VkImageTiling tiling :
         {VK_IMAGE_TILING_LINEAR, VK_IMAGE_TILING_OPTIMAL}) {
        VkImageFormatProperties ifp{};
        EXPECT(query(kFmt, VK_IMAGE_TYPE_2D, tiling, sampled_usage, 0,
                     &ifp) == VK_SUCCESS &&
                   ifp.maxExtent.width == 4096 &&
                   ifp.maxExtent.height == 4096 &&
                   ifp.maxExtent.depth == 1 && ifp.maxMipLevels == 1 &&
                   ifp.maxArrayLayers == 256 &&
                   ifp.sampleCounts ==
                       (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
                        VK_SAMPLE_COUNT_8_BIT) &&
                   ifp.maxResourceSize >= (1ull << 31),
               "packed RGBA10X6 sampled 2D image query is bounded 1 mip/256 "
               "layers with 1x/4x/8x MSAA");
        ifp = {};
        EXPECT(query(kFmt, VK_IMAGE_TYPE_2D, tiling, transfer_usage, 0,
                     &ifp) == VK_SUCCESS &&
                   ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
               "packed RGBA10X6 transfer-only 2D query is 1x");
    }
    VkImageFormatProperties ifp{};
    EXPECT(query(kFmt, VK_IMAGE_TYPE_1D, VK_IMAGE_TILING_LINEAR,
                 sampled_usage, 0, &ifp) == VK_ERROR_FORMAT_NOT_SUPPORTED,
           "packed RGBA10X6 1D query rejected");
    EXPECT(query(kFmt, VK_IMAGE_TYPE_3D, VK_IMAGE_TILING_LINEAR,
                 sampled_usage, 0, &ifp) == VK_ERROR_FORMAT_NOT_SUPPORTED,
           "packed RGBA10X6 3D query rejected");
    ifp = {};
    EXPECT(query(kFmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR, sampled_usage,
                 VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
                 &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 60 &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
           "packed RGBA10X6 cube query bounded 1 mip/60 layers 1x");
    EXPECT(query(kFmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_STORAGE_BIT, 0,
                 &ifp) == VK_ERROR_FORMAT_NOT_SUPPORTED,
           "packed RGBA10X6 storage usage query rejected");
    EXPECT(query(kFmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0,
                 &ifp) == VK_ERROR_FORMAT_NOT_SUPPORTED,
           "packed RGBA10X6 colour-attachment usage query rejected");
    EXPECT(query(kFmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, 0,
                 &ifp) == VK_ERROR_FORMAT_NOT_SUPPORTED,
           "packed RGBA10X6 input-attachment usage query rejected");

    auto make_image_raw = [](VkDevice dev, VkImageUsageFlags usage,
                             VkImageTiling tiling, uint32_t w, uint32_t h,
                             uint32_t mips, uint32_t layers,
                             VkSampleCountFlagBits samples,
                             VkImageCreateFlags flags, VkImage* out) {
        *out = VK_NULL_HANDLE;
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = kFmt;
        ii.extent = {w, h, 1};
        ii.mipLevels = mips;
        ii.arrayLayers = layers;
        ii.samples = samples;
        ii.tiling = tiling;
        ii.usage = usage;
        ii.flags = flags;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        return vkCreateImage(dev, &ii, nullptr, out);
    };
    auto bind_image = [](VkDevice dev, VkImage img, VkDeviceMemory* out) {
        *out = VK_NULL_HANDLE;
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(dev, img, &mr);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = 0;
        if (vkAllocateMemory(dev, &ai, nullptr, out) != VK_SUCCESS)
            return false;
        return vkBindImageMemory(dev, img, *out, 0) == VK_SUCCESS;
    };

    // Bounded shape/usage negatives on the feature-enabled ctx.device.
    {
        struct BadImage {
            const char* what;
            VkImageType type;
            VkImageUsageFlags usage;
            VkImageTiling tiling;
            uint32_t mips, layers;
            VkSampleCountFlagBits samples;
            VkImageCreateFlags flags;
        };
        const BadImage bads[] = {
            {"packed RGBA10X6 1D image rejected", VK_IMAGE_TYPE_1D,
             sampled_usage, VK_IMAGE_TILING_LINEAR, 1, 1,
             VK_SAMPLE_COUNT_1_BIT, 0},
            {"packed RGBA10X6 3D image rejected", VK_IMAGE_TYPE_3D,
             sampled_usage, VK_IMAGE_TILING_LINEAR, 1, 1,
             VK_SAMPLE_COUNT_1_BIT, 0},
            {"packed RGBA10X6 mipLevels=2 rejected", VK_IMAGE_TYPE_2D,
             sampled_usage, VK_IMAGE_TILING_LINEAR, 2, 1,
             VK_SAMPLE_COUNT_1_BIT, 0},
            {"packed RGBA10X6 arrayLayers=257 rejected", VK_IMAGE_TYPE_2D,
             sampled_usage, VK_IMAGE_TILING_LINEAR, 1, 257,
             VK_SAMPLE_COUNT_1_BIT, 0},
            {"packed RGBA10X6 cube-compatible 5 layers rejected",
             VK_IMAGE_TYPE_2D, sampled_usage, VK_IMAGE_TILING_LINEAR, 1, 5,
             VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT},
            {"packed RGBA10X6 cube-compatible 4 layers rejected",
             VK_IMAGE_TYPE_2D, sampled_usage, VK_IMAGE_TILING_LINEAR, 1, 4,
             VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT},
            {"packed RGBA10X6 cube-compatible 61 layers rejected",
             VK_IMAGE_TYPE_2D, sampled_usage, VK_IMAGE_TILING_LINEAR, 1, 61,
             VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT},
            {"packed RGBA10X6 storage usage rejected", VK_IMAGE_TYPE_2D,
             VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_TILING_LINEAR, 1, 1,
             VK_SAMPLE_COUNT_1_BIT, 0},
            {"packed RGBA10X6 colour attachment usage rejected",
             VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
             VK_IMAGE_TILING_LINEAR, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0},
            {"packed RGBA10X6 input attachment usage rejected",
             VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
             VK_IMAGE_TILING_LINEAR, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0},
            {"packed RGBA10X6 sampled+storage rejected", VK_IMAGE_TYPE_2D,
             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
             VK_IMAGE_TILING_LINEAR, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0},
            {"packed RGBA10X6 2x MSAA rejected", VK_IMAGE_TYPE_2D,
             sampled_usage, VK_IMAGE_TILING_OPTIMAL, 1, 1,
             VK_SAMPLE_COUNT_2_BIT, 0},
        };
        for (const BadImage& b : bads) {
            VkImage img = VK_NULL_HANDLE;
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = b.type;
            ii.format = kFmt;
            ii.extent = {8, 8, 1};
            ii.mipLevels = b.mips;
            ii.arrayLayers = b.layers;
            ii.samples = b.samples;
            ii.tiling = b.tiling;
            ii.usage = b.usage;
            ii.flags = b.flags;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
            EXPECT(r != VK_SUCCESS && img == VK_NULL_HANDLE, b.what);
            if (img) vkDestroyImage(ctx.device, img, nullptr);
        }
        VkImage arr = VK_NULL_HANDLE;
        EXPECT(make_image_raw(ctx.device, sampled_usage,
                              VK_IMAGE_TILING_LINEAR, 8, 8, 1, 2,
                              VK_SAMPLE_COUNT_1_BIT, 0, &arr) == VK_SUCCESS &&
                   arr != VK_NULL_HANDLE,
               "packed RGBA10X6 2D-array image accepted");
        if (arr) vkDestroyImage(ctx.device, arr, nullptr);
        VkImage cube = VK_NULL_HANDLE;
        EXPECT(make_image_raw(ctx.device, sampled_usage,
                              VK_IMAGE_TILING_LINEAR, 8, 8, 1, 6,
                              VK_SAMPLE_COUNT_1_BIT,
                              VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
                              &cube) == VK_SUCCESS &&
                   cube != VK_NULL_HANDLE,
               "packed RGBA10X6 cube-compatible image accepted");
        if (cube) vkDestroyImage(ctx.device, cube, nullptr);
        VkImage carr = VK_NULL_HANDLE;
        EXPECT(make_image_raw(ctx.device, sampled_usage,
                              VK_IMAGE_TILING_LINEAR, 8, 8, 1, 12,
                              VK_SAMPLE_COUNT_1_BIT,
                              VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
                              &carr) == VK_SUCCESS &&
                   carr != VK_NULL_HANDLE,
               "packed RGBA10X6 cube-array image accepted");
        if (carr) vkDestroyImage(ctx.device, carr, nullptr);
    }

    // 4x/8x MSAA sampled images (linear and optimal) and views.
    for (VkSampleCountFlagBits samples :
         {VK_SAMPLE_COUNT_4_BIT, VK_SAMPLE_COUNT_8_BIT}) {
        for (VkImageTiling tiling :
             {VK_IMAGE_TILING_LINEAR, VK_IMAGE_TILING_OPTIMAL}) {
            VkImage img = VK_NULL_HANDLE;
            const VkResult r = make_image_raw(ctx.device, sampled_usage, tiling,
                                              4, 4, 1, 1, samples, 0, &img);
            EXPECT(r == VK_SUCCESS && img != VK_NULL_HANDLE,
                   "packed RGBA10X6 4x/8x sampled image accepted");
            if (img) vkDestroyImage(ctx.device, img, nullptr);
        }
    }

    // Exact linear memory requirements/layout and transfer copy round-trip.
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory img_mem = VK_NULL_HANDLE;
    const uint32_t kW = 4, kH = 2;
    const VkDeviceSize kBytes = static_cast<VkDeviceSize>(kW) * kH * 8;
    bool copy_ok =
        make_image_raw(ctx.device, sampled_usage, VK_IMAGE_TILING_LINEAR, kW,
                       kH, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0, &img) == VK_SUCCESS;
    if (copy_ok) {
        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(ctx.device, img, &mr);
        EXPECT(mr.size == kBytes && mr.alignment == 16,
               "packed RGBA10X6 memory requirements exact 8 bytes/texel");
        VkSubresourceLayout lay{};
        VkImageSubresource sr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
        vkGetImageSubresourceLayout(ctx.device, img, &sr, &lay);
        EXPECT(lay.offset == 0 && lay.rowPitch == kW * 8 &&
                   lay.size == kBytes && lay.arrayPitch == kBytes &&
                   lay.depthPitch == kBytes,
               "packed RGBA10X6 subresource layout tightly packed (pitch "
               "width*8)");
        copy_ok = bind_image(ctx.device, img, &img_mem);
    }
    Buffer src{}, dst{};
    if (copy_ok) {
        copy_ok = make_buffer(ctx, kBytes,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              &src) &&
                  make_buffer(ctx, kBytes,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              &dst);
    }
    std::vector<uint8_t> want(static_cast<size_t>(kBytes));
    for (size_t i = 0; i < want.size(); ++i)
        want[i] = static_cast<uint8_t>((i * 37u + 5u) & 0xffu);
    if (copy_ok) {
        std::memcpy(src.mapped, want.data(), want.size());
        vkResetCommandBuffer(ctx.cb, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kW, kH, 1};
        vkCmdCopyBufferToImage(ctx.cb, src.buffer, img,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex =
            VK_QUEUE_FAMILY_IGNORED;
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bar.image = img;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                             0, nullptr, 1, &bar);
        vkCmdCopyImageToBuffer(ctx.cb, img,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst.buffer, 1, &r);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        const VkResult sr = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
        copy_ok = sr == VK_SUCCESS &&
                  vkQueueWaitIdle(ctx.queue) == VK_SUCCESS &&
                  std::memcmp(dst.mapped, want.data(), want.size()) == 0;
    }
    EXPECT(copy_ok, "packed RGBA10X6 buffer<->image copy/readback exact 8 "
                    "bytes/texel");

    // Image-to-image copy between packed RGBA10X6 images, and negative copies
    // with mismatched aspects/formats/extents leaving the destination intact.
    if (copy_ok) {
        VkImage img2 = VK_NULL_HANDLE;
        VkDeviceMemory img2_mem = VK_NULL_HANDLE;
        bool i2o = make_image_raw(ctx.device, transfer_usage,
                                  VK_IMAGE_TILING_LINEAR, kW, kH, 1, 1,
                                  VK_SAMPLE_COUNT_1_BIT, 0, &img2) ==
                       VK_SUCCESS &&
                   bind_image(ctx.device, img2, &img2_mem);
        EXPECT(i2o, "packed RGBA10X6 copy destination image created");
        if (i2o) {
            vkResetCommandBuffer(ctx.cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
            VkImageMemoryBarrier to_dst{};
            to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            to_dst.srcQueueFamilyIndex = to_dst.dstQueueFamilyIndex =
                VK_QUEUE_FAMILY_IGNORED;
            to_dst.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_dst.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_dst.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            to_dst.image = img;
            to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                       1};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                                 0, nullptr, 1, &to_dst);
            VkImageCopy ic{};
            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.extent = {kW, kH, 1};
            vkCmdCopyImage(ctx.cb, img,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img2,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
            VkImageMemoryBarrier to_src = to_dst;
            to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            to_src.image = img2;
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                                 0, nullptr, 1, &to_src);
            VkBufferImageCopy outr{};
            outr.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            outr.imageExtent = {kW, kH, 1};
            std::memset(dst.mapped, 0, static_cast<size_t>(kBytes));
            vkCmdCopyImageToBuffer(ctx.cb, img2,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dst.buffer, 1, &outr);
            VK_CHECK(vkEndCommandBuffer(ctx.cb));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &ctx.cb;
            const VkResult sr =
                vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
            const bool ok = sr == VK_SUCCESS &&
                            vkQueueWaitIdle(ctx.queue) == VK_SUCCESS &&
                            std::memcmp(dst.mapped, want.data(),
                                        want.size()) == 0;
            EXPECT(ok, "packed RGBA10X6 image-to-image copy exact");
        }

        // Malformed copies must be rejected and leave the destination intact.
        auto try_bad_copy = [&](const char* what, VkImageAspectFlags aspect,
                                VkExtent3D extent, uint32_t mip,
                                uint32_t layers) {
            VkImage bad_dst = VK_NULL_HANDLE;
            VkDeviceMemory bad_mem = VK_NULL_HANDLE;
            const bool made =
                make_image_raw(ctx.device, transfer_usage,
                               VK_IMAGE_TILING_LINEAR, kW, kH, 1, 1,
                               VK_SAMPLE_COUNT_1_BIT, 0, &bad_dst) ==
                    VK_SUCCESS &&
                bind_image(ctx.device, bad_dst, &bad_mem);
            if (!made) {
                EXPECT(false, what);
                if (bad_dst) vkDestroyImage(ctx.device, bad_dst, nullptr);
                if (bad_mem) vkFreeMemory(ctx.device, bad_mem, nullptr);
                return;
            }
            void* mapped = nullptr;
            VkResult mr = vkMapMemory(ctx.device, bad_mem, 0, VK_WHOLE_SIZE, 0,
                                      &mapped);
            if (mr == VK_SUCCESS) {
                std::memset(mapped, 0, static_cast<size_t>(kBytes));
                vkUnmapMemory(ctx.device, bad_mem);
            }
            vkResetCommandBuffer(ctx.cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            if (vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS) {
                VkBufferImageCopy r{};
                r.imageSubresource = {aspect, mip, 0, layers};
                r.imageExtent = extent;
                vkCmdCopyBufferToImage(ctx.cb, src.buffer, bad_dst,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1, &r);
                vkEndCommandBuffer(ctx.cb);
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                    VK_SUCCESS)
                    vkQueueWaitIdle(ctx.queue);
            }
            bool untouched = false;
            if (vkMapMemory(ctx.device, bad_mem, 0, VK_WHOLE_SIZE, 0,
                            &mapped) == VK_SUCCESS) {
                untouched = true;
                for (size_t i = 0; i < static_cast<size_t>(kBytes); ++i)
                    if (static_cast<uint8_t*>(mapped)[i] != 0) {
                        untouched = false;
                        break;
                    }
                vkUnmapMemory(ctx.device, bad_mem);
            }
            EXPECT(untouched, what);
            vkDestroyImage(ctx.device, bad_dst, nullptr);
            vkFreeMemory(ctx.device, bad_mem, nullptr);
        };
        try_bad_copy("packed RGBA10X6 PLANE_0 copy aspect rejected",
                     VK_IMAGE_ASPECT_PLANE_0_BIT, {kW, kH, 1}, 0, 1);
        try_bad_copy("packed RGBA10X6 mip 1 copy rejected",
                     VK_IMAGE_ASPECT_COLOR_BIT, {kW, kH, 1}, 1, 1);
        try_bad_copy("packed RGBA10X6 layerCount 2 copy rejected",
                     VK_IMAGE_ASPECT_COLOR_BIT, {kW, kH, 1}, 0, 2);
        try_bad_copy("packed RGBA10X6 out-of-bounds extent copy rejected",
                     VK_IMAGE_ASPECT_COLOR_BIT, {kW + 1, kH, 1}, 0, 1);

        // Image copy with mismatched 4-byte format rejected; destination
        // stays unchanged.
        if (i2o) {
            VkImage rgba8 = VK_NULL_HANDLE;
            VkDeviceMemory rgba8_mem = VK_NULL_HANDLE;
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = {kW, kH, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = transfer_usage;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            const bool ok8 =
                vkCreateImage(ctx.device, &ii, nullptr, &rgba8) ==
                    VK_SUCCESS &&
                bind_image(ctx.device, rgba8, &rgba8_mem);
            if (ok8) {
                vkResetCommandBuffer(ctx.cb, 0);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                VkImageCopy ic{};
                ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                ic.extent = {kW, kH, 1};
                vkCmdCopyImage(ctx.cb, img,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rgba8,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                VK_CHECK(vkEndCommandBuffer(ctx.cb));
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) ==
                    VK_SUCCESS)
                    vkQueueWaitIdle(ctx.queue);
                void* mapped = nullptr;
                bool untouched = false;
                if (vkMapMemory(ctx.device, rgba8_mem, 0, VK_WHOLE_SIZE, 0,
                                &mapped) == VK_SUCCESS) {
                    untouched = true;
                    for (size_t i = 0; i < static_cast<size_t>(kW) * kH * 4;
                         ++i)
                        if (static_cast<uint8_t*>(mapped)[i] != 0) {
                            untouched = false;
                            break;
                        }
                    vkUnmapMemory(ctx.device, rgba8_mem);
                }
                EXPECT(untouched,
                       "packed RGBA10X6 8-byte -> RGBA8 4-byte image copy "
                       "rejected");
            } else {
                EXPECT(false, "RGBA8 mismatch-test image created");
            }
            if (rgba8) vkDestroyImage(ctx.device, rgba8, nullptr);
            if (rgba8_mem) vkFreeMemory(ctx.device, rgba8_mem, nullptr);
        }

        // View shape/type/aspect/conversion negatives on ctx.device.
        VkImageView view = VK_NULL_HANDLE;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = kFmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &view) ==
                       VK_SUCCESS &&
                   view != VK_NULL_HANDLE,
               "packed RGBA10X6 2D sampled view accepted with feature");
        if (view) {
            vkDestroyImageView(ctx.device, view, nullptr);
            view = VK_NULL_HANDLE;
        }
        VkImageViewCreateInfo badv = vi;
        badv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        EXPECT(vkCreateImageView(ctx.device, &badv, nullptr, &view) ==
                       VK_SUCCESS &&
                   view != VK_NULL_HANDLE,
               "packed RGBA10X6 2D_ARRAY view accepted on 1-layer image");
        if (view) {
            vkDestroyImageView(ctx.device, view, nullptr);
            view = VK_NULL_HANDLE;
        }
        badv = vi;
        badv.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
        EXPECT(vkCreateImageView(ctx.device, &badv, nullptr, &view) !=
                       VK_SUCCESS &&
                   view == VK_NULL_HANDLE,
               "packed RGBA10X6 cube view on non-cube image rejected");
        badv = vi;
        badv.viewType = VK_IMAGE_VIEW_TYPE_3D;
        EXPECT(vkCreateImageView(ctx.device, &badv, nullptr, &view) !=
                       VK_SUCCESS &&
                   view == VK_NULL_HANDLE,
               "packed RGBA10X6 3D view rejected");
        badv = vi;
        badv.viewType = VK_IMAGE_VIEW_TYPE_1D;
        EXPECT(vkCreateImageView(ctx.device, &badv, nullptr, &view) !=
                       VK_SUCCESS &&
                   view == VK_NULL_HANDLE,
               "packed RGBA10X6 1D view rejected");
        badv = vi;
        badv.subresourceRange.aspectMask = VK_IMAGE_ASPECT_PLANE_0_BIT;
        EXPECT(vkCreateImageView(ctx.device, &badv, nullptr, &view) !=
                       VK_SUCCESS &&
                   view == VK_NULL_HANDLE,
               "packed RGBA10X6 PLANE_0 view aspect rejected");
        badv = vi;
        badv.format = VK_FORMAT_R8G8B8A8_UNORM;
        EXPECT(vkCreateImageView(ctx.device, &badv, nullptr, &view) !=
                       VK_SUCCESS &&
                   view == VK_NULL_HANDLE,
               "packed RGBA10X6 mismatched non-mutable view format rejected");
        VkSamplerYcbcrConversionInfo yinfo{};
        yinfo.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
        yinfo.conversion = VK_NULL_HANDLE;
        badv = vi;
        badv.pNext = &yinfo;
        EXPECT(vkCreateImageView(ctx.device, &badv, nullptr, &view) !=
                       VK_SUCCESS &&
                   view == VK_NULL_HANDLE,
               "packed RGBA10X6 YCbCr conversion view info rejected");

        // Mutable-format 64-bit compatibility: an RGBA16 view of the packed
        // image and a packed view of an RGBA16 image both work with feature.
        VkImageView mut_view = VK_NULL_HANDLE;
        vi.format = VK_FORMAT_R16G16B16A16_UNORM;
        vi.pNext = nullptr;
        // img was not created with MUTABLE_FORMAT, so this must reject.
        EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &mut_view) !=
                       VK_SUCCESS &&
                   mut_view == VK_NULL_HANDLE,
               "packed RGBA10X6 view rejects another 8-byte format when "
               "image is not MUTABLE_FORMAT");
        VkImage mut = VK_NULL_HANDLE;
        VkDeviceMemory mut_mem = VK_NULL_HANDLE;
        const bool mok =
            make_image_raw(ctx.device, sampled_usage, VK_IMAGE_TILING_LINEAR,
                           kW, kH, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                           VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, &mut) ==
                VK_SUCCESS &&
            bind_image(ctx.device, mut, &mut_mem);
        if (mok) {
            VkImageViewCreateInfo mvi{};
            mvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            mvi.image = mut;
            mvi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            mvi.format = VK_FORMAT_R16G16B16A16_UNORM;
            mvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageView mv = VK_NULL_HANDLE;
            EXPECT(vkCreateImageView(ctx.device, &mvi, nullptr, &mv) ==
                           VK_SUCCESS &&
                       mv != VK_NULL_HANDLE,
                   "compatible 64-bit view of packed RGBA10X6 image accepted");
            if (mv) vkDestroyImageView(ctx.device, mv, nullptr);
        } else {
            EXPECT(false, "mutable packed RGBA10X6 image created");
        }
        if (mut) vkDestroyImage(ctx.device, mut, nullptr);
        if (mut_mem) vkFreeMemory(ctx.device, mut_mem, nullptr);
        if (img2) vkDestroyImage(ctx.device, img2, nullptr);
        if (img2_mem) vkFreeMemory(ctx.device, img2_mem, nullptr);
    }
    if (src.buffer) destroy_buffer(ctx, &src);
    if (dst.buffer) destroy_buffer(ctx, &dst);
    if (img) vkDestroyImage(ctx.device, img, nullptr);
    if (img_mem) vkFreeMemory(ctx.device, img_mem, nullptr);

    // Disabled extension/feature gating: sampled image/view use rejects
    // loudly, while transfer-only image creation remains usable (no COLOR
    // aspect view without the feature).
    auto make_dev = [&](const char* ext,
                        VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT* feat,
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
            wrap.pNext = feat;
            dci.pNext = &wrap;
        } else if (feat) {
            dci.pNext = feat;
        }
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };
    {
        VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT;
        feat.formatRgba10x6WithoutYCbCrSampler = VK_TRUE;
        for (bool nested : {false, true}) {
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(nullptr, &feat, nested, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "formatRgba10x6WithoutYCbCrSampler feature without "
                   "extension rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice okay = VK_NULL_HANDLE;
            EXPECT(make_dev("VK_EXT_rgba10x6_formats", &feat, nested,
                            &okay) == VK_SUCCESS &&
                       okay != VK_NULL_HANDLE,
                   "formatRgba10x6WithoutYCbCrSampler extension+feature "
                   "device created");
            if (okay) vkDestroyDevice(okay, nullptr);
        }
        feat.formatRgba10x6WithoutYCbCrSampler = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev("VK_EXT_rgba10x6_formats", &feat, nested,
                            &bad) == VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "non-boolean formatRgba10x6WithoutYCbCrSampler rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        // Extension only (feature false/missing) rejects sampled image/view.
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(make_dev("VK_EXT_rgba10x6_formats", nullptr, false,
                        &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_rgba10x6_formats extension-only device created");
        if (nofeat) {
            VkImage simg = VK_NULL_HANDLE;
            VkImageCreateInfo sii{};
            sii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            sii.imageType = VK_IMAGE_TYPE_2D;
            sii.format = kFmt;
            sii.extent = {8, 8, 1};
            sii.mipLevels = 1;
            sii.arrayLayers = 1;
            sii.samples = VK_SAMPLE_COUNT_1_BIT;
            sii.tiling = VK_IMAGE_TILING_LINEAR;
            sii.usage = sampled_usage;
            sii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            sii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkDevice dev = nofeat;
            const VkResult sr =
                vkCreateImage(dev, &sii, nullptr, &simg);
            EXPECT(sr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       simg == VK_NULL_HANDLE,
                   "sampled packed RGBA10X6 image requires extension feature");
            // Transfer-only image creation is allowed, but its COLOR view is
            // still gated on the feature.
            VkImage timg = VK_NULL_HANDLE;
            VkDeviceMemory tmem = VK_NULL_HANDLE;
            sii.usage = transfer_usage;
            const VkResult tr =
                vkCreateImage(dev, &sii, nullptr, &timg);
            EXPECT(tr == VK_SUCCESS && timg != VK_NULL_HANDLE,
                   "transfer-only packed RGBA10X6 image accepted without "
                   "feature");
            if (tr == VK_SUCCESS && timg) {
                const bool bok = bind_image(dev, timg, &tmem);
                VkImageViewCreateInfo tvi{};
                tvi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                tvi.image = timg;
                tvi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                tvi.format = kFmt;
                tvi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                        1};
                VkImageView tv = VK_NULL_HANDLE;
                const VkResult vr = bok
                                        ? vkCreateImageView(dev, &tvi, nullptr,
                                                            &tv)
                                        : VK_ERROR_INITIALIZATION_FAILED;
                EXPECT(vr == VK_ERROR_FEATURE_NOT_PRESENT &&
                           tv == VK_NULL_HANDLE,
                       "packed RGBA10X6 COLOR view requires extension "
                       "feature");
                if (tv) vkDestroyImageView(dev, tv, nullptr);
            }
            if (timg) vkDestroyImage(dev, timg, nullptr);
            if (tmem) vkFreeMemory(dev, tmem, nullptr);
            vkDestroyDevice(nofeat, nullptr);
        }
    }
    std::printf("conformance: VK_EXT_rgba10x6_formats feature/format/gating "
                "verified\n");
    return true;
}

bool test_map_memory2_contract(Ctx& ctx) {
    // VK_KHR_map_memory2 shared RefBackend/RTL contract: metadata, legacy and
    // *2 map/unmap interoperability, subrange/VK_WHOLE_SIZE pointers, and
    // loud rejection without state corruption.
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n, exts.data());
    bool found = false, spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName, "VK_KHR_map_memory2") == 0) {
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1,
           "VK_KHR_map_memory2 advertised at spec version 1");

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    const VkDeviceSize kSize = 4096;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = kSize;
    ai.memoryTypeIndex = 0;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &mem));
    if (!mem) return false;

    VkMemoryMapInfoKHR mi{};
    mi.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
    mi.memory = mem;
    mi.offset = 0;
    mi.size = VK_WHOLE_SIZE;
    void* base = nullptr;
    VK_CHECK(vkMapMemory2KHR(ctx.device, &mi, &base));
    EXPECT(base != nullptr, "map2 whole-size returns host pointer");
    EXPECT(base &&
               (reinterpret_cast<uintptr_t>(base) -
                static_cast<uintptr_t>(mi.offset)) %
                       props.limits.minMemoryMapAlignment ==
                   0,
           "map2 pointer minus offset meets minMemoryMapAlignment");
    if (!base) {
        vkFreeMemory(ctx.device, mem, nullptr);
        return false;
    }
    std::memset(base, 0x5a, static_cast<size_t>(kSize));

    // Already-mapped is rejected through both APIs and leaves ppData alone.
    void* sentinel = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1234));
    void* out = sentinel;
    EXPECT(vkMapMemory2KHR(ctx.device, &mi, &out) ==
                   VK_ERROR_MEMORY_MAP_FAILED &&
               out == sentinel,
           "map2 rejects already-mapped memory without writing ppData");
    out = sentinel;
    EXPECT(vkMapMemory(ctx.device, mem, 0, VK_WHOLE_SIZE, 0, &out) ==
                   VK_ERROR_MEMORY_MAP_FAILED &&
               out == sentinel,
           "legacy map rejects map2-mapped memory without writing ppData");

    // Legacy unmap clears a map2 mapping.
    vkUnmapMemory(ctx.device, mem);

    // Map2 unmap clears a legacy mapping, then *2 handles a subrange.
    void* legacy = nullptr;
    VK_CHECK(vkMapMemory(ctx.device, mem, 0, VK_WHOLE_SIZE, 0, &legacy));
    VkMemoryUnmapInfoKHR ui{};
    ui.sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR;
    ui.memory = mem;
    VK_CHECK(vkUnmapMemory2KHR(ctx.device, &ui));
    out = sentinel;
    EXPECT(vkUnmapMemory2KHR(ctx.device, &ui) ==
                   VK_ERROR_MEMORY_MAP_FAILED &&
               out == sentinel,
           "unmap2 rejects not-currently-mapped memory");

    void* sub = nullptr;
    mi.offset = 256;
    mi.size = 512;
    VK_CHECK(vkMapMemory2KHR(ctx.device, &mi, &sub));
    EXPECT(sub != nullptr, "map2 subrange returns host pointer");
    if (sub) {
        for (uint32_t i = 0; i < 512; ++i)
            static_cast<uint8_t*>(sub)[i] = static_cast<uint8_t>(i * 3 + 7);
        VK_CHECK(vkUnmapMemory2KHR(ctx.device, &ui));
        mi.offset = 0;
        mi.size = VK_WHOLE_SIZE;
        void* verify = nullptr;
        VK_CHECK(vkMapMemory2KHR(ctx.device, &mi, &verify));
        if (verify) {
            const uint8_t* vb = static_cast<const uint8_t*>(verify);
            bool sub_ok = true;
            for (uint32_t i = 0; i < 512; ++i)
                if (vb[256 + i] != static_cast<uint8_t>(i * 3 + 7))
                    sub_ok = false;
            EXPECT(sub_ok, "map2 subrange write is visible after remap");
            // The rest of the allocation keeps its original pattern.
            bool rest_ok = vb[0] == 0x5a && vb[255] == 0x5a &&
                           vb[768] == 0x5a && vb[4095] == 0x5a;
            EXPECT(rest_ok,
                   "map2 subrange does not disturb bytes outside range");
            VK_CHECK(vkUnmapMemory2KHR(ctx.device, &ui));
        }
    }

    // Unsupported flags/pNext and range violations fail loudly without
    // changing mapping state or ppData.
    {
        mi = VkMemoryMapInfoKHR{};
        mi.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
        mi.memory = mem;
        mi.size = VK_WHOLE_SIZE;
        mi.flags = VK_MEMORY_MAP_PLACED_BIT_EXT;
        out = sentinel;
        EXPECT(vkMapMemory2KHR(ctx.device, &mi, &out) != VK_SUCCESS &&
                   out == sentinel,
               "map2 rejects placed flag without state change");
        mi.flags = 0;
        VkMemoryMapPlacedInfoEXT placed{};
        placed.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT;
        mi.pNext = &placed;
        out = sentinel;
        EXPECT(vkMapMemory2KHR(ctx.device, &mi, &out) != VK_SUCCESS &&
                   out == sentinel,
               "map2 rejects placed pNext without state change");
        mi.pNext = nullptr;
        mi.offset = kSize;
        out = sentinel;
        EXPECT(vkMapMemory2KHR(ctx.device, &mi, &out) != VK_SUCCESS &&
                   out == sentinel,
               "map2 rejects offset equal to allocation size");
        mi.offset = 0;
        mi.size = 0;
        out = sentinel;
        EXPECT(vkMapMemory2KHR(ctx.device, &mi, &out) != VK_SUCCESS &&
                   out == sentinel,
               "map2 rejects zero non-WHOLE size");
        // A failed map must leave the memory unmapped and usable.
        mi.size = VK_WHOLE_SIZE;
        VK_CHECK(vkMapMemory2KHR(ctx.device, &mi, &out));
        EXPECT(out != nullptr, "map2 succeeds after rejected map attempts");
        if (out) {
            EXPECT(static_cast<uint8_t*>(out)[0] == 0x5a &&
                       static_cast<uint8_t*>(out)[4095] == 0x5a,
                   "failed map2 attempts preserve memory contents");
            vkUnmapMemory(ctx.device, mem);
        }
        ui = VkMemoryUnmapInfoKHR{};
        ui.sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR;
        ui.memory = mem;
        ui.flags = VK_MEMORY_UNMAP_RESERVE_BIT_EXT;
        EXPECT(vkUnmapMemory2KHR(ctx.device, &ui) != VK_SUCCESS,
               "unmap2 rejects reserve flag without ext");
        ui.flags = 0;
        VkBaseInStructure dummy{};
        dummy.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ui.pNext = &dummy;
        EXPECT(vkUnmapMemory2KHR(ctx.device, &ui) != VK_SUCCESS,
               "unmap2 rejects non-null pNext");
    }

    vkFreeMemory(ctx.device, mem, nullptr);
    return true;
}

bool test_memory_budget(Ctx& ctx) {
    // VK_EXT_memory_budget on the single 256 MiB UMA heap: truthful live
    // VkDeviceMemory tracking across unbound/bound buffer and image
    // allocations, failures, and multiple live allocations.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false, spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_memory_budget") == 0) {
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1,
           "VK_EXT_memory_budget advertised at spec version 1");

    const uint64_t kHeap = 256ull * 1024 * 1024;
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(ctx.phys, &mp);
    EXPECT(mp.memoryHeapCount == 1 && mp.memoryTypeCount == 2 &&
               mp.memoryHeaps[0].size == kHeap &&
               (mp.memoryHeaps[0].flags &
                VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 &&
               mp.memoryTypes[0].heapIndex == 0 &&
               mp.memoryTypes[1].heapIndex == 0 &&
               mp.memoryTypes[0].propertyFlags ==
                   (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
               mp.memoryTypes[1].propertyFlags ==
                   (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                    VK_MEMORY_PROPERTY_PROTECTED_BIT),
           "existing single heap and memory type properties unchanged");

    auto query = [](VkPhysicalDevice phys) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b{};
        b.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        for (uint32_t i = 0; i < VK_MAX_MEMORY_HEAPS; ++i) {
            b.heapBudget[i] = ~static_cast<VkDeviceSize>(0);
            b.heapUsage[i] = ~static_cast<VkDeviceSize>(0);
        }
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &b;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        return b;
    };
    auto unused_heaps_zero = [](const VkPhysicalDeviceMemoryBudgetPropertiesEXT& b) {
        for (uint32_t i = 1; i < VK_MAX_MEMORY_HEAPS; ++i)
            if (b.heapBudget[i] != 0 || b.heapUsage[i] != 0) return false;
        return true;
    };
    auto alloc = [&](VkDeviceSize size, VkDeviceMemory* out) {
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = size;
        ai.memoryTypeIndex = 0;
        return vkAllocateMemory(ctx.device, &ai, nullptr, out);
    };

    {
        const auto b = query(ctx.phys);
        EXPECT(b.heapBudget[0] == kHeap && b.heapUsage[0] == 0 &&
                   b.heapUsage[0] <= b.heapBudget[0] &&
                   unused_heaps_zero(b),
               "initial memory budget reports full heap and zero usage");
    }

    // Unbound allocation counts immediately and decreases on free.
    {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT(alloc(4096, &mem) == VK_SUCCESS && mem != VK_NULL_HANDLE,
               "unbound memory allocation succeeds");
        const auto b = query(ctx.phys);
        EXPECT(b.heapUsage[0] == 4096 && b.heapUsage[0] <= b.heapBudget[0] &&
                   b.heapBudget[0] <= kHeap && unused_heaps_zero(b),
               "unbound allocation increases heap usage exactly");
        vkFreeMemory(ctx.device, mem, nullptr);
        const auto b2 = query(ctx.phys);
        EXPECT(b2.heapUsage[0] == 0 && b2.heapBudget[0] == kHeap,
               "freeing unbound allocation restores heap usage");
    }

    // Buffer-backed allocation: counted before binding and unchanged on bind.
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 1024;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBuffer(ctx.device, &bci, nullptr, &buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, buf, &req);
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT(alloc(req.size, &mem) == VK_SUCCESS && mem != VK_NULL_HANDLE,
               "buffer memory allocation succeeds");
        auto b = query(ctx.phys);
        EXPECT(b.heapUsage[0] == req.size &&
                   b.heapUsage[0] <= b.heapBudget[0],
               "unbound buffer memory increases heap usage exactly");
        VK_CHECK(vkBindBufferMemory(ctx.device, buf, mem, 0));
        b = query(ctx.phys);
        EXPECT(b.heapUsage[0] == req.size,
               "binding buffer memory does not double count heap usage");
        vkDestroyBuffer(ctx.device, buf, nullptr);
        vkFreeMemory(ctx.device, mem, nullptr);
        b = query(ctx.phys);
        EXPECT(b.heapUsage[0] == 0,
               "freeing buffer memory restores heap usage");
    }

    // Image-backed allocation: counted before binding and released on free.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {16, 16, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &img));
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(ctx.device, img, &req);
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT(alloc(req.size, &mem) == VK_SUCCESS && mem != VK_NULL_HANDLE,
               "image memory allocation succeeds");
        auto b = query(ctx.phys);
        EXPECT(b.heapUsage[0] == req.size &&
                   b.heapUsage[0] <= b.heapBudget[0],
               "unbound image memory increases heap usage exactly");
        VK_CHECK(vkBindImageMemory(ctx.device, img, mem, 0));
        b = query(ctx.phys);
        EXPECT(b.heapUsage[0] == req.size,
               "binding image memory does not double count heap usage");
        vkDestroyImage(ctx.device, img, nullptr);
        vkFreeMemory(ctx.device, mem, nullptr);
        b = query(ctx.phys);
        EXPECT(b.heapUsage[0] == 0,
               "freeing image memory restores heap usage");
    }

    // Multiple live allocations track the exact sum across frees.
    {
        const VkDeviceSize sizes[3] = {4096, 8192, 16384};
        VkDeviceMemory mems[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
        for (int i = 0; i < 3; ++i) {
            EXPECT(alloc(sizes[i], &mems[i]) == VK_SUCCESS &&
                       mems[i] != VK_NULL_HANDLE,
                   "multiple live allocation succeeds");
        }
        auto b = query(ctx.phys);
        EXPECT(b.heapUsage[0] == sizes[0] + sizes[1] + sizes[2] &&
                   b.heapUsage[0] <= b.heapBudget[0],
               "multiple live allocations sum exactly in heap usage");
        vkFreeMemory(ctx.device, mems[1], nullptr);
        mems[1] = VK_NULL_HANDLE;
        b = query(ctx.phys);
        EXPECT(b.heapUsage[0] == sizes[0] + sizes[2],
               "freeing one live allocation decreases usage by exact size");
        for (int i = 0; i < 3; ++i)
            if (mems[i]) vkFreeMemory(ctx.device, mems[i], nullptr);
        b = query(ctx.phys);
        EXPECT(b.heapUsage[0] == 0 && b.heapBudget[0] == kHeap,
               "freeing all live allocations returns usage to zero");
    }

    // Failed allocations leave heap usage unchanged (oversized heap request
    // and an import that fails after the budget reservation).
    {
        const auto before = query(ctx.phys);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = 1ull << 29;  // 512 MiB > 256 MiB heap
        ai.memoryTypeIndex = 0;
        VkDeviceMemory bad = VK_NULL_HANDLE;
        EXPECT(vkAllocateMemory(ctx.device, &ai, nullptr, &bad) ==
                       VK_ERROR_OUT_OF_DEVICE_MEMORY &&
                   bad == VK_NULL_HANDLE,
               "allocation exceeding 256 MiB heap rejected");
        auto after = query(ctx.phys);
        EXPECT(after.heapUsage[0] == before.heapUsage[0],
               "failed oversized allocation leaves heap usage unchanged");

        VkImportMemoryFdInfoKHR imp{};
        imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        imp.fd = -1;
        VkMemoryAllocateInfo iai{};
        iai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        iai.pNext = &imp;
        iai.allocationSize = 4096;
        iai.memoryTypeIndex = 0;
        VkDeviceMemory bad_import = VK_NULL_HANDLE;
        EXPECT(vkAllocateMemory(ctx.device, &iai, nullptr, &bad_import) ==
                       VK_ERROR_INVALID_EXTERNAL_HANDLE &&
                   bad_import == VK_NULL_HANDLE,
               "invalid imported fd allocation rejected");
        after = query(ctx.phys);
        EXPECT(after.heapUsage[0] == before.heapUsage[0],
               "failed import allocation leaves heap usage unchanged");
    }

    // VK_EXT_memory_priority: validated hint stored on the memory object,
    // default 0.5 when absent, invalid priorities rejected without changing
    // heap budget/usage, and allocation accounting unchanged by the hint.
    {
        const auto before = query(ctx.phys);
        auto alloc_priority = [&](float priority, VkDeviceMemory* out) {
            VkMemoryPriorityAllocateInfoEXT pri{};
            pri.sType =
                VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
            pri.priority = priority;
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.pNext = &pri;
            ai.allocationSize = 4096;
            ai.memoryTypeIndex = 0;
            return vkAllocateMemory(ctx.device, &ai, nullptr, out);
        };
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT(alloc_priority(0.25f, &mem) == VK_SUCCESS &&
                   mem != VK_NULL_HANDLE,
               "priority allocation succeeds with feature enabled");
        if (mem) {
            float stored = -1.0f;
            EXPECT(aurora_icd_test_get_memory_priority(ctx.device, mem,
                                                       &stored) ==
                           VK_SUCCESS &&
                       stored == 0.25f,
                   "allocation stores priority hint");
            auto b = query(ctx.phys);
            EXPECT(b.heapUsage[0] == before.heapUsage[0] + 4096 &&
                       b.heapBudget[0] == before.heapBudget[0],
                   "priority hint leaves heap budget/usage accounting "
                   "unchanged");
            vkFreeMemory(ctx.device, mem, nullptr);
            b = query(ctx.phys);
            EXPECT(b.heapUsage[0] == before.heapUsage[0],
                   "freeing priority allocation restores heap usage");
        }
        VkDeviceMemory plain = VK_NULL_HANDLE;
        EXPECT(alloc(4096, &plain) == VK_SUCCESS && plain != VK_NULL_HANDLE,
               "allocation without priority structure succeeds");
        if (plain) {
            float stored = -1.0f;
            EXPECT(aurora_icd_test_get_memory_priority(ctx.device, plain,
                                                       &stored) ==
                           VK_SUCCESS &&
                       stored == 0.5f,
                   "absent priority structure stores default priority 0.5");
            vkFreeMemory(ctx.device, plain, nullptr);
        }
        for (float bad : {-0.5f, 1.5f,
                          std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
            VkDeviceMemory rejected = VK_NULL_HANDLE;
            EXPECT(alloc_priority(bad, &rejected) != VK_SUCCESS &&
                       rejected == VK_NULL_HANDLE,
                   "out-of-range/non-finite priority rejected");
        }
        auto after = query(ctx.phys);
        EXPECT(after.heapUsage[0] == before.heapUsage[0] &&
                   after.heapBudget[0] == before.heapBudget[0],
               "rejected priority allocations leave heap state unchanged");
    }

    std::printf("conformance: VK_EXT_memory_budget heap budget/usage "
                "verified\n");
    std::printf("conformance: VK_EXT_memory_priority allocation contract "
                "verified\n");
    return true;
}

bool test_texel_buffer_alignment(Ctx& ctx) {
    // VK_EXT_texel_buffer_alignment / Vulkan 1.3 promoted properties:
    // advertisement, feature query, truthful 16-byte/single-texel contract,
    // direct/nested device gating and feature on/off offset validation for
    // uniform and storage texel-buffer roles.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false, spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_texel_buffer_alignment") ==
            0) {
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1,
           "VK_EXT_texel_buffer_alignment advertised at spec version 1");

    VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT q{};
    q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &q;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
    EXPECT(q.texelBufferAlignment == VK_TRUE,
           "VK_EXT_texel_buffer_alignment texelBufferAlignment advertised "
           "true");

    {
        VkPhysicalDeviceTexelBufferAlignmentProperties tbp{};
        tbp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES;
        VkPhysicalDeviceVulkan13Properties v13p{};
        v13p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        tbp.pNext = &v13p;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &tbp;
        vkGetPhysicalDeviceProperties2(ctx.phys, &props2);
        EXPECT(tbp.uniformTexelBufferOffsetAlignmentBytes == 16 &&
                   tbp.uniformTexelBufferOffsetSingleTexelAlignment ==
                       VK_TRUE &&
                   tbp.storageTexelBufferOffsetAlignmentBytes == 16 &&
                   tbp.storageTexelBufferOffsetSingleTexelAlignment ==
                       VK_TRUE &&
                   v13p.uniformTexelBufferOffsetAlignmentBytes ==
                       tbp.uniformTexelBufferOffsetAlignmentBytes &&
                   v13p.uniformTexelBufferOffsetSingleTexelAlignment ==
                       tbp.uniformTexelBufferOffsetSingleTexelAlignment &&
                   v13p.storageTexelBufferOffsetAlignmentBytes ==
                       tbp.storageTexelBufferOffsetAlignmentBytes &&
                   v13p.storageTexelBufferOffsetSingleTexelAlignment ==
                       tbp.storageTexelBufferOffsetSingleTexelAlignment,
               "texel-buffer alignment properties report truthful 16-byte "
               "base/single-texel alignment and match Vulkan13 aggregate");
    }

    auto make_dev =
        [&](const char* ext,
            const VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT* feat,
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
            wrap.pNext = const_cast<VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT*>(
                feat);
            dci.pNext = &wrap;
        } else if (feat) {
            dci.pNext = const_cast<VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT*>(
                feat);
        }
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };

    const char* tba_ext = "VK_EXT_texel_buffer_alignment";
    VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT;
    feat.texelBufferAlignment = VK_TRUE;
    for (bool nested : {false, true}) {
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT(make_dev(nullptr, &feat, nested, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "texelBufferAlignment feature without extension rejected");
        if (bad) vkDestroyDevice(bad, nullptr);
        VkDevice okay = VK_NULL_HANDLE;
        EXPECT(make_dev(tba_ext, &feat, nested, &okay) == VK_SUCCESS &&
                   okay != VK_NULL_HANDLE,
               "texelBufferAlignment extension+feature device created");
        if (okay) vkDestroyDevice(okay, nullptr);
    }
    feat.texelBufferAlignment = static_cast<VkBool32>(2);
    for (bool nested : {false, true}) {
        VkDevice badval = VK_NULL_HANDLE;
        EXPECT(make_dev(tba_ext, &feat, nested, &badval) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   badval == VK_NULL_HANDLE,
               "non-boolean texelBufferAlignment feature rejected");
        if (badval) vkDestroyDevice(badval, nullptr);
    }

    VkDevice on_dev = VK_NULL_HANDLE, off_dev = VK_NULL_HANDLE,
             ext_only_dev = VK_NULL_HANDLE;
    VK_CHECK(make_dev(tba_ext, &q, true, &on_dev));
    VK_CHECK(make_dev(nullptr, nullptr, false, &off_dev));
    VK_CHECK(make_dev(tba_ext, nullptr, false, &ext_only_dev));

    auto check_view = [](VkDevice dev, VkBufferUsageFlags usage,
                         VkFormat format, VkDeviceSize offset,
                         VkDeviceSize range, VkResult want,
                         const char* msg) -> bool {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = 64;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        VkResult br = vkCreateBuffer(dev, &bi, nullptr, &buf);
        if (br != VK_SUCCESS || !buf) {
            EXPECT(false, msg);
            return false;
        }
        VkBufferViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
        vi.buffer = buf;
        vi.format = format;
        vi.offset = offset;
        vi.range = range;
        VkBufferView view = VK_NULL_HANDLE;
        const VkResult vr = vkCreateBufferView(dev, &vi, nullptr, &view);
        EXPECT(vr == want, msg);
        if (view) vkDestroyBufferView(dev, view, nullptr);
        vkDestroyBuffer(dev, buf, nullptr);
        return vr == want;
    };

    const VkBufferUsageFlags kUniform = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
    const VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
    const VkBufferUsageFlags kBoth = kUniform | kStorage;
    bool ok = true;
    // Feature disabled: offset must be a multiple of
    // minTexelBufferOffsetAlignment (4), independent of the texel size.
    ok = check_view(off_dev, kUniform, VK_FORMAT_R32_UINT, 4, 32,
                    VK_SUCCESS,
                    "feature-off uniform R32 4-byte aligned offset accepted") &&
         ok;
    ok = check_view(off_dev, kUniform, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off uniform R32 misaligned offset rejected") &&
         ok;
    ok = check_view(off_dev, kUniform, VK_FORMAT_R16_UINT, 4, 32,
                    VK_SUCCESS,
                    "feature-off uniform R16 4-byte aligned offset accepted") &&
         ok;
    ok = check_view(off_dev, kUniform, VK_FORMAT_R16_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off uniform R16 2-byte offset rejected by "
                    "minTexelBufferOffsetAlignment") &&
         ok;
    ok = check_view(off_dev, kUniform, VK_FORMAT_R8_UNORM, 1, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off uniform R8 1-byte offset rejected by "
                    "minTexelBufferOffsetAlignment") &&
         ok;
    ok = check_view(off_dev, kStorage, VK_FORMAT_R16G16B16A16_SFLOAT, 4, 32,
                    VK_SUCCESS,
                    "feature-off storage RGBA16F 4-byte offset accepted") &&
         ok;
    ok = check_view(off_dev, kStorage, VK_FORMAT_R16G16B16A16_SFLOAT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off storage RGBA16F 2-byte offset rejected") &&
         ok;
    ok = check_view(off_dev, kStorage, VK_FORMAT_R32_UINT, 4, 32, VK_SUCCESS,
                    "feature-off storage R32 4-byte offset accepted") &&
         ok;
    ok = check_view(off_dev, kStorage, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off storage R32 misaligned offset rejected") &&
         ok;
    ok = check_view(off_dev, kBoth, VK_FORMAT_R32_UINT, 4, 32, VK_SUCCESS,
                    "feature-off uniform+storage R32 4-byte offset accepted") &&
         ok;
    ok = check_view(off_dev, kBoth, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off uniform+storage R32 misaligned offset "
                    "rejected") &&
         ok;
    // Extension-only device keeps the feature disabled.
    ok = check_view(ext_only_dev, kUniform, VK_FORMAT_R16_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "extension-only device keeps R16 2-byte offset rejected") &&
         ok;

    // Feature enabled: each usage role uses min(alignmentBytes, texel size),
    // so single-texel offsets pass for 1/2/4-byte formats while 8/16-byte
    // texels require their full texel size.
    ok = check_view(on_dev, kUniform, VK_FORMAT_R32_UINT, 4, 32, VK_SUCCESS,
                    "feature-on uniform R32 4-byte offset accepted") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on uniform R32 misaligned offset rejected") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R16_UINT, 2, 32, VK_SUCCESS,
                    "feature-on uniform R16 single-texel offset accepted") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R16_UINT, 1, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on uniform R16 misaligned offset rejected") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R8_UNORM, 1, 32, VK_SUCCESS,
                    "feature-on uniform R8 single-texel offset accepted") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R16G16B16A16_SFLOAT, 8, 32,
                    VK_SUCCESS,
                    "feature-on storage RGBA16F 8-byte texel offset "
                    "accepted") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R16G16B16A16_SFLOAT, 4, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on storage RGBA16F sub-texel offset rejected") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R16G16B16A16_SFLOAT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on storage RGBA16F misaligned offset rejected") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R32_UINT, 4, 32, VK_SUCCESS,
                    "feature-on storage R32 4-byte offset accepted") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on storage R32 misaligned offset rejected") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R32G32B32A32_SFLOAT, 16, 32,
                    VK_SUCCESS,
                    "feature-on storage RGBA32F 16-byte texel offset "
                    "accepted") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R32G32B32A32_SFLOAT, 8, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on storage RGBA32F sub-texel offset rejected") &&
         ok;
    ok = check_view(on_dev, kBoth, VK_FORMAT_R32_UINT, 4, 32, VK_SUCCESS,
                    "feature-on uniform+storage R32 aligned offset accepted") &&
         ok;
    ok = check_view(on_dev, kBoth, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on uniform+storage R32 misaligned offset "
                    "rejected") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R32_UINT, 0, 1,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on range not multiple of texel size rejected") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R16_UNORM, 0, 32,
                    VK_ERROR_FORMAT_NOT_SUPPORTED,
                    "feature-on unsupported uniform texel format rejected") &&
         ok;
    ok = check_view(on_dev, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_FORMAT_R32_UINT, 0, 32, VK_ERROR_FORMAT_NOT_SUPPORTED,
                    "feature-on non-texel buffer usage rejected") &&
         ok;
    if (off_dev) vkDestroyDevice(off_dev, nullptr);
    if (on_dev) vkDestroyDevice(on_dev, nullptr);
    if (ext_only_dev) vkDestroyDevice(ext_only_dev, nullptr);
    if (ok)
        std::printf("conformance: VK_EXT_texel_buffer_alignment feature/"
                    "properties/alignment gating verified\n");
    return ok;
}

bool test_pipeline_robustness_query(Ctx& ctx) {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false;
    bool version1 = false;
    uint32_t matches = 0;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_EXT_pipeline_robustness") == 0) {
            found = true;
            version1 = e.specVersion == 1;
            ++matches;
        }
    }
    EXPECT(found && version1 && matches == 1,
           "VK_EXT_pipeline_robustness advertised once at spec version 1");
    VkPhysicalDevicePipelineRobustnessFeaturesEXT prf{};
    prf.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &prf;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(prf.pipelineRobustness == VK_TRUE,
           "VK_EXT_pipeline_robustness feature advertised true");
    VkPhysicalDevicePipelineRobustnessPropertiesEXT prp{};
    prp.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &prp;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(prp.defaultRobustnessStorageBuffers ==
                   VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
               prp.defaultRobustnessUniformBuffers ==
                   VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
               prp.defaultRobustnessVertexInputs ==
                   VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
               prp.defaultRobustnessImages ==
                   VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_EXT,
           "VK_EXT_pipeline_robustness defaults match implementation");
    std::printf("conformance: VK_EXT_pipeline_robustness feature/properties "
                "verified\n");
    return true;
}

bool test_pipeline_creation_feedback(Ctx& ctx) {
    // VK_EXT_pipeline_creation_feedback is advertised at spec version 1 and
    // promoted to core Vulkan 1.3 (no feature struct).  The shared pipeline
    // creation path on both backends reports host-measured VALID durations
    // without claiming unimplemented cache hits or base acceleration.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false;
    bool version1 = false;
    uint32_t matches = 0;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_EXT_pipeline_creation_feedback") == 0) {
            found = true;
            version1 = e.specVersion == 1;
            ++matches;
        }
    }
    EXPECT(found && version1 && matches == 1,
           "VK_EXT_pipeline_creation_feedback advertised once at spec "
           "version 1");

    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/conformance_update.spv");
    EXPECT(!spv.empty(), "conformance_update.spv present for feedback test");
    if (spv.empty()) return false;
    VkDescriptorSetLayoutBinding b[2]{};
    for (int i = 0; i < 2; ++i) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = b;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));

    const uint64_t kUnset = ~uint64_t{0};
    auto make_cpi = [&](VkComputePipelineCreateInfo* cpi) {
        *cpi = VkComputePipelineCreateInfo{};
        cpi->sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi->stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi->stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi->stage.module = module;
        cpi->stage.pName = "main";
        cpi->layout = layout;
    };
    VkPipelineCreationFeedback fb{};
    VkPipelineCreationFeedback sfb{};
    fb.flags = 0xFFFFFFFFu;
    fb.duration = kUnset;
    sfb.flags = 0xFFFFFFFFu;
    sfb.duration = kUnset;
    VkPipelineCreationFeedbackCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO;
    fbci.pPipelineCreationFeedback = &fb;
    fbci.pipelineStageCreationFeedbackCount = 1;
    fbci.pPipelineStageCreationFeedbacks = &sfb;
    VkComputePipelineCreateInfo cpi{};
    make_cpi(&cpi);
    cpi.pNext = &fbci;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &pipeline));
    EXPECT(fb.flags == VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
               fb.duration != kUnset &&
               sfb.flags == VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
               sfb.duration != kUnset,
           "conformance feedback reports VALID pipeline/stage durations");
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);

    fb.flags = 0xFFFFFFFFu;
    fb.duration = kUnset;
    VkPipelineCreationFeedbackCreateInfo fbci_zero = fbci;
    fbci_zero.pipelineStageCreationFeedbackCount = 0;
    fbci_zero.pPipelineStageCreationFeedbacks = nullptr;
    make_cpi(&cpi);
    cpi.pNext = &fbci_zero;
    pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &pipeline));
    EXPECT(fb.flags == VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
               fb.duration != kUnset,
           "conformance feedback zero stage count reports VALID pipeline "
           "duration");
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);

    vkDestroyShaderModule(ctx.device, module, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    std::printf("conformance: VK_EXT_pipeline_creation_feedback advertised "
                "and measured feedback verified\n");
    return true;
}

bool test_shader_expect_assume(Ctx& ctx) {
    // VK_KHR_shader_expect_assume metadata, feature query and SPIR-V
    // OpExpectKHR/OpAssumeTrueKHR execution on both RefBackend and RTL.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t found = 0;
    bool spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName,
                        "VK_KHR_shader_expect_assume") == 0) {
            ++found;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found == 1 && spec1,
           "VK_KHR_shader_expect_assume advertised once at spec version 1");
    VkPhysicalDeviceShaderExpectAssumeFeaturesKHR feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.shaderExpectAssume == VK_TRUE,
           "shaderExpectAssume feature advertised true on both backends");

    const std::vector<uint8_t> bytes =
        aurora_spirv13_test::shader_expect_assume_module();
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = bytes.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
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
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr, &dsl));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &pipeline));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
    Buffer out{};
    if (!make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out))
        return false;
    VkDescriptorBufferInfo bi{out.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &cbbi));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    uint32_t value = 0;
    std::memcpy(&value, out.mapped, 4);
    EXPECT(value == 7u,
           "OpExpectKHR/OpAssumeTrueKHR dispatch preserves Value (7)");
    std::printf("conformance: VK_KHR_shader_expect_assume query and "
                "expect/assume dispatch result %u\n", value);
    destroy_buffer(ctx, &out);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (dsl) vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    if (module) vkDestroyShaderModule(ctx.device, module, nullptr);
    return true;
}

bool test_shader_relaxed_extended_instruction(Ctx& ctx) {
    // VK_KHR_shader_relaxed_extended_instruction metadata, feature query and
    // SPIR-V OpExtInstWithForwardRefsKHR non-semantic execution on both
    // backends.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t found = 0;
    bool spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(
                e.extensionName,
                "VK_KHR_shader_relaxed_extended_instruction") == 0) {
            ++found;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found == 1 && spec1,
           "VK_KHR_shader_relaxed_extended_instruction advertised once at "
           "spec version 1");
    VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.shaderRelaxedExtendedInstruction == VK_TRUE,
           "shaderRelaxedExtendedInstruction feature advertised true on both "
           "backends");

    const std::vector<uint8_t> bytes =
        aurora_spirv13_test::shader_relaxed_extended_instruction_module();
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = bytes.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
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
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr, &dsl));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &pipeline));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
    Buffer out{};
    if (!make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out))
        return false;
    VkDescriptorBufferInfo bi{out.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &cbbi));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    uint32_t value = 0;
    std::memcpy(&value, out.mapped, 4);
    EXPECT(value == 7u,
           "relaxed OpExtInstWithForwardRefsKHR dispatch preserves baseline "
           "value (7)");
    std::printf("conformance: VK_KHR_shader_relaxed_extended_instruction "
                "query and relaxed non-semantic dispatch result %u\n",
                value);
    destroy_buffer(ctx, &out);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (dsl) vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    if (module) vkDestroyShaderModule(ctx.device, module, nullptr);
    return true;
}

bool test_shader_replicated_composites(Ctx& ctx) {
    // VK_EXT_shader_replicated_composites metadata, feature query, pipeline
    // feature/extension gating and compute+graphics execution on both
    // backends.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t found = 0;
    bool spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName,
                        "VK_EXT_shader_replicated_composites") == 0) {
            ++found;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found == 1 && spec1,
           "VK_EXT_shader_replicated_composites advertised once at spec "
           "version 1");
    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.shaderReplicatedComposites == VK_TRUE,
           "shaderReplicatedComposites feature advertised true on both "
           "backends");

    const std::vector<uint8_t> bytes =
        aurora_spirv13_test::shader_replicated_composites_module();
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = bytes.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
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
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr, &dsl));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &pipeline));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
    Buffer out{};
    if (!make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out))
        return false;
    VkDescriptorBufferInfo bi{out.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &cbbi));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    const uint32_t* words = static_cast<const uint32_t*>(out.mapped);
    EXPECT(words[0] == 291u && words[1] == 168u && words[2] == 15u &&
               words[3] == 60u && words[4] == 28u && words[5] == 20u,
           "replicated composite dispatch writes exact per-form values");
    std::printf("conformance: VK_EXT_shader_replicated_composites compute "
                "forms %u/%u/%u/%u/%u/%u\n",
                words[0], words[1], words[2], words[3], words[4], words[5]);

    // Pipeline feature/extension gating on extension-only and plain devices.
    auto try_pipeline = [&](VkDevice dev,
                            const std::vector<uint8_t>& blob) -> VkResult {
        VkShaderModuleCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        ms.codeSize = blob.size();
        ms.pCode = reinterpret_cast<const uint32_t*>(blob.data());
        VkShaderModule md = VK_NULL_HANDLE;
        VkResult rr = vkCreateShaderModule(dev, &ms, nullptr, &md);
        if (rr != VK_SUCCESS) return rr;
        VkDescriptorSetLayoutCreateInfo ldi{};
        ldi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ldi.bindingCount = 1;
        ldi.pBindings = &binding;
        VkDescriptorSetLayout dl = VK_NULL_HANDLE;
        rr = vkCreateDescriptorSetLayout(dev, &ldi, nullptr, &dl);
        if (rr != VK_SUCCESS) {
            vkDestroyShaderModule(dev, md, nullptr);
            return rr;
        }
        VkDescriptorSetLayout local_layouts[1] = {dl};
        VkPipelineLayoutCreateInfo lpli{};
        lpli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        lpli.setLayoutCount = 1;
        lpli.pSetLayouts = local_layouts;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        rr = vkCreatePipelineLayout(dev, &lpli, nullptr, &pl);
        if (rr != VK_SUCCESS) {
            vkDestroyDescriptorSetLayout(dev, dl, nullptr);
            vkDestroyShaderModule(dev, md, nullptr);
            return rr;
        }
        VkComputePipelineCreateInfo c{};
        c.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        c.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        c.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        c.stage.module = md;
        c.stage.pName = "main";
        c.layout = pl;
        VkPipeline p = VK_NULL_HANDLE;
        rr = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &c, nullptr,
                                      &p);
        if (p) vkDestroyPipeline(dev, p, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyDescriptorSetLayout(dev, dl, nullptr);
        vkDestroyShaderModule(dev, md, nullptr);
        return rr;
    };
    const char* rep_ext[] = {"VK_EXT_shader_replicated_composites"};
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    auto make_probe_device = [&](bool with_ext, VkDevice* dev) {
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = with_ext ? 1u : 0u;
        dci.ppEnabledExtensionNames = with_ext ? rep_ext : nullptr;
        return vkCreateDevice(ctx.phys, &dci, nullptr, dev);
    };
    {
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(make_probe_device(true, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "replicated-composites extension-only device created");
        if (nofeat) {
            EXPECT(try_pipeline(nofeat, bytes) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   "replicated-composites pipeline requires the enabled "
                   "feature");
            const std::vector<uint8_t> ext_only =
                aurora_spirv13_test::shader_replicated_composites_module(
                    false, false, true);
            EXPECT(try_pipeline(nofeat, ext_only) == VK_SUCCESS,
                   "extension-only replicated-composites module accepted "
                   "without the feature");
            vkDestroyDevice(nofeat, nullptr);
        }
        VkDevice plain = VK_NULL_HANDLE;
        EXPECT(make_probe_device(false, &plain) == VK_SUCCESS &&
                   plain != VK_NULL_HANDLE,
               "plain device created for replicated-composites gating");
        if (plain) {
            EXPECT(try_pipeline(plain, bytes) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   "replicated-composites pipeline requires the enabled "
                   "extension");
            vkDestroyDevice(plain, nullptr);
        }
    }

    destroy_buffer(ctx, &out);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (dsl) vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    if (module) vkDestroyShaderModule(ctx.device, module, nullptr);

    // Graphics execution: fragment shader constructs a replicated white vec4.
    const std::vector<uint8_t> vs_blob =
        read_file(std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
    const std::vector<uint8_t> fs_blob =
        aurora_spirv13_test::shader_replicated_composites_fragment_module();
    EXPECT(!vs_blob.empty() && !fs_blob.empty(),
           "replicated-composites graphics shaders available");
    if (vs_blob.empty() || fs_blob.empty()) return false;
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smi_vs{};
    smi_vs.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi_vs.codeSize = vs_blob.size();
    smi_vs.pCode = reinterpret_cast<const uint32_t*>(vs_blob.data());
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi_vs, nullptr, &vs));
    VkShaderModuleCreateInfo smi_fs = smi_vs;
    smi_fs.codeSize = fs_blob.size();
    smi_fs.pCode = reinterpret_cast<const uint32_t*>(fs_blob.data());
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi_fs, nullptr, &fs));
    VkPipelineLayoutCreateInfo gpli{};
    gpli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout glayout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &gpli, nullptr, &glayout));
    constexpr uint32_t kGfx = 8;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory image_mem = VK_NULL_HANDLE;
    VkImageView image_view = VK_NULL_HANDLE;
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {kGfx, kGfx, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &image_mem));
    VK_CHECK(vkBindImageMemory(ctx.device, image, image_mem, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &image_view));
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 3u * 6u * sizeof(float);
    bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bci, nullptr, &vb));
    VkMemoryRequirements breq{};
    vkGetBufferMemoryRequirements(ctx.device, vb, &breq);
    VkMemoryAllocateInfo bmai{};
    bmai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    bmai.allocationSize = breq.size;
    bmai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &bmai, nullptr, &vb_mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, vb, vb_mem, 0));
    {
        void* vbm = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, vb_mem, 0, VK_WHOLE_SIZE, 0, &vbm));
        const float verts[18] = {
            -0.8f, -0.8f, 0.0f, 1.0f, 0.0f, 0.0f,
            0.8f,  -0.8f, 0.0f, 1.0f, 0.0f, 0.0f,
            0.0f,  0.8f,  0.0f, 1.0f, 0.0f, 0.0f};
        std::memcpy(vbm, verts, sizeof verts);
        vkUnmapMemory(ctx.device, vb_mem);
    }
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkVertexInputBindingDescription vbind{
        0, 6u * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 3u * sizeof(float)}};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &vbind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = vattrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, float(kGfx), float(kGfx), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {kGfx, kGfx}};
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
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo pri{};
    pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    pri.colorAttachmentCount = 1;
    pri.pColorAttachmentFormats = &cfmt;
    VkGraphicsPipelineCreateInfo gci{};
    gci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gci.pNext = &pri;
    gci.stageCount = 2;
    gci.pStages = stages;
    gci.pVertexInputState = &vis;
    gci.pInputAssemblyState = &ias;
    gci.pViewportState = &vps;
    gci.pRasterizationState = &rs;
    gci.pMultisampleState = &ms;
    gci.pColorBlendState = &cbs;
    gci.layout = glayout;
    VkPipeline gpipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gci,
                                       nullptr, &gpipeline));
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    VkCommandBufferBeginInfo gcbbi{};
    gcbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &gcbbi));
    VkRenderingAttachmentInfo ca{};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = image_view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color.float32[3] = 1.0f;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {kGfx, kGfx}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    vkCmdBeginRendering(ctx.cb, &ri);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipeline);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb, &off);
    vkCmdDraw(ctx.cb, 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cb);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo gsi{};
    gsi.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    gsi.commandBufferCount = 1;
    gsi.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &gsi, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    {
        void* cm = nullptr;
        VK_CHECK(vkMapMemory(ctx.device, image_mem, 0, VK_WHOLE_SIZE, 0,
                             &cm));
        const size_t center =
            (static_cast<size_t>(kGfx / 2) * kGfx + kGfx / 2);
        const uint8_t* cp = static_cast<const uint8_t*>(cm) + center * 4;
        EXPECT(cp[0] == 255 && cp[1] == 255 && cp[2] == 255 &&
                   cp[3] == 255,
               "replicated composite fragment writes white");
        vkUnmapMemory(ctx.device, image_mem);
    }
    std::printf("conformance: VK_EXT_shader_replicated_composites graphics "
                "execution verified\n");
    vkDestroyPipeline(ctx.device, gpipeline, nullptr);
    vkDestroyBuffer(ctx.device, vb, nullptr);
    vkFreeMemory(ctx.device, vb_mem, nullptr);
    vkDestroyImageView(ctx.device, image_view, nullptr);
    vkDestroyImage(ctx.device, image, nullptr);
    vkFreeMemory(ctx.device, image_mem, nullptr);
    vkDestroyPipelineLayout(ctx.device, glayout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    return true;
}


bool test_shader_stencil_export_contract(Ctx& ctx) {
    // VK_EXT_shader_stencil_export metadata, featureless device gating and
    // SPIR-V validation at pipeline creation.  Execution is covered by the
    // dedicated graphics fragment/depth-stencil test on both backends.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t found = 0;
    uint32_t version = 0;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName,
                        "VK_EXT_shader_stencil_export") == 0) {
            ++found;
            version = e.specVersion;
        }
    EXPECT(found == 1 && version == 1 &&
               VK_EXT_SHADER_STENCIL_EXPORT_SPEC_VERSION == 1 &&
               std::strcmp(VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME,
                           "VK_EXT_shader_stencil_export") == 0,
           "VK_EXT_shader_stencil_export advertised once at spec version 1");

    const std::vector<uint8_t> vs_blob =
        read_file(std::string(AURORA_SPV_DIR) + "/depth_tri.vert.spv");
    const std::vector<uint8_t> fs_blob =
        aurora_spirv13_test::stencil_export_module();
    EXPECT(!vs_blob.empty() && !fs_blob.empty(),
           "stencil export graphics shaders available");
    if (vs_blob.empty() || fs_blob.empty()) return false;

    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    auto make_module = [&](VkDevice dev, const std::vector<uint8_t>& blob,
                           VkShaderModule* out) -> VkResult {
        VkShaderModuleCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        ci.codeSize = blob.size();
        ci.pCode = reinterpret_cast<const uint32_t*>(blob.data());
        return vkCreateShaderModule(dev, &ci, nullptr, out);
    };
    auto try_pipeline = [&](VkDevice dev,
                            const std::vector<uint8_t>& fs_data) -> VkResult {
        VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
        VkResult rr = make_module(dev, vs_blob, &vs);
        if (rr != VK_SUCCESS) return rr;
        rr = make_module(dev, fs_data, &fs);
        if (rr != VK_SUCCESS) {
            vkDestroyShaderModule(dev, vs, nullptr);
            return rr;
        }
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        rr = vkCreatePipelineLayout(dev, &pli, nullptr, &layout);
        if (rr != VK_SUCCESS) {
            vkDestroyShaderModule(dev, vs, nullptr);
            vkDestroyShaderModule(dev, fs, nullptr);
            return rr;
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
        VkViewport vp{0, 0, 8.0f, 8.0f, 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {8, 8}};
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
        VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo pri{};
        pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        pri.colorAttachmentCount = 1;
        pri.pColorAttachmentFormats = &cfmt;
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
        ci.pColorBlendState = &cbs;
        ci.layout = layout;
        VkPipeline p = VK_NULL_HANDLE;
        rr = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr,
                                       &p);
        if (p) vkDestroyPipeline(dev, p, nullptr);
        vkDestroyPipelineLayout(dev, layout, nullptr);
        vkDestroyShaderModule(dev, vs, nullptr);
        vkDestroyShaderModule(dev, fs, nullptr);
        return rr;
    };

    // Extension-enabled device accepts the valid fragment shader.
    EXPECT(try_pipeline(ctx.device, fs_blob) == VK_SUCCESS,
           "stencil-export graphics pipeline accepted with extension");

    // Extension-only and plain probe devices gate the module on the enabled
    // featureless extension (no dependency metadata).
    const char* se_ext[] = {"VK_EXT_shader_stencil_export"};
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    for (bool with_ext : {true, false}) {
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = with_ext ? 1u : 0u;
        dci.ppEnabledExtensionNames = with_ext ? se_ext : nullptr;
        VkDevice dev = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &dev) == VK_SUCCESS &&
                   dev != VK_NULL_HANDLE,
               with_ext ? "stencil-export extension-only device created"
                        : "plain probe device created");
        if (!dev) continue;
        const VkResult r = try_pipeline(dev, fs_blob);
        if (with_ext)
            EXPECT(r == VK_SUCCESS,
                   "extension-only device accepts stencil-export pipeline");
        else
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
                   "stencil-export pipeline rejected without enabled "
                   "extension");
        vkDestroyDevice(dev, nullptr);
    }

    // Malformed/unsupported SPIR-V forms fail pipeline creation loudly.
    auto bad = [&](const aurora_spirv13_test::StencilExportOptions& o,
                   const char* what) {
        const std::vector<uint8_t> blob =
            aurora_spirv13_test::stencil_export_module(o);
        const VkResult r = try_pipeline(ctx.device, blob);
        EXPECT(r != VK_SUCCESS,
               (std::string("stencil-export pipeline rejects ") + what)
                   .c_str());
    };
    {
        aurora_spirv13_test::StencilExportOptions o;
        o.with_capability = false;
        bad(o, "missing StencilExportEXT capability");
    }
    {
        aurora_spirv13_test::StencilExportOptions o;
        o.with_extension = false;
        bad(o, "missing SPIR-V extension");
    }
    {
        aurora_spirv13_test::StencilExportOptions o;
        o.with_mode = false;
        bad(o, "missing StencilRefReplacingEXT mode");
    }
    {
        aurora_spirv13_test::StencilExportOptions o;
        o.execution_model = 0u;
        o.with_mode = false;
        o.with_color = false;
        o.write_ref = false;
        bad(o, "FragStencilRefEXT in vertex stage");
    }
    {
        aurora_spirv13_test::StencilExportOptions o;
        o.storage_class = 1u;
        o.write_ref = false;
        bad(o, "FragStencilRefEXT in Input storage");
    }
    {
        aurora_spirv13_test::StencilExportOptions o;
        o.type_kind = 1;
        o.with_color = false;
        o.write_ref = false;
        bad(o, "float FragStencilRefEXT");
    }
    {
        aurora_spirv13_test::StencilExportOptions o;
        o.duplicate_output = true;
        bad(o, "duplicate FragStencilRefEXT outputs");
    }
    {
        aurora_spirv13_test::StencilExportOptions o;
        o.branch_partial_write = true;
        bad(o, "partial-path FragStencilRefEXT write");
    }
    (void)smi;
    std::printf("conformance: VK_EXT_shader_stencil_export metadata/gating "
                "and negative SPIR-V matrix verified\n");
    return true;
}

bool test_shader_float_controls2(Ctx& ctx) {
    // VK_KHR_shader_float_controls2 metadata, feature query and SPIR-V
    // fast-math controls execution on both RefBackend and RTL.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t found = 0;
    bool spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName,
                        "VK_KHR_shader_float_controls2") == 0) {
            ++found;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found == 1 && spec1,
           "VK_KHR_shader_float_controls2 advertised once at spec version 1");
    VkPhysicalDeviceShaderFloatControls2FeaturesKHR feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.shaderFloatControls2 == VK_TRUE,
           "shaderFloatControls2 feature advertised true on both backends");

    const std::vector<uint8_t> bytes =
        aurora_spirv13_test::shader_float_controls2_module();
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = bytes.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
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
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr, &dsl));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &pipeline));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
    Buffer out{};
    if (!make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out))
        return false;
    VkDescriptorBufferInfo bi{out.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &cbbi));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    uint32_t value = 0;
    std::memcpy(&value, out.mapped, 4);
    EXPECT(value == 3u,
           "float-controls2 fast-math shader computes strict IEEE result 3");
    std::printf("conformance: VK_KHR_shader_float_controls2 query and "
                "fast-math dispatch result %u\n", value);
    destroy_buffer(ctx, &out);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (dsl) vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    if (module) vkDestroyShaderModule(ctx.device, module, nullptr);
    return true;
}

bool test_workgroup_memory_explicit_layout(Ctx& ctx) {
    // VK_KHR_workgroup_memory_explicit_layout metadata, feature query and
    // explicit Workgroup Block execution on both RefBackend and RTL.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t found = 0;
    bool spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName,
                        "VK_KHR_workgroup_memory_explicit_layout") == 0) {
            ++found;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found == 1 && spec1,
           "VK_KHR_workgroup_memory_explicit_layout advertised once at v1");
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.workgroupMemoryExplicitLayout == VK_TRUE &&
               feat.workgroupMemoryExplicitLayoutScalarBlockLayout ==
                   VK_TRUE &&
               feat.workgroupMemoryExplicitLayout8BitAccess == VK_FALSE &&
               feat.workgroupMemoryExplicitLayout16BitAccess == VK_FALSE,
           "workgroup explicit layout features truthful on both backends");

    auto run_shader = [&](const std::vector<uint8_t>& bytes,
                          std::vector<uint32_t>* words) -> bool {
        words->clear();
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = bytes.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
        VkShaderModule module = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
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
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr, &dsl));
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = module;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                          &cpi, nullptr, &pipeline));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 1;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &pool));
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
        Buffer out{};
        if (!make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out)) {
            vkDestroyDescriptorPool(ctx.device, pool, nullptr);
            vkDestroyPipeline(ctx.device, pipeline, nullptr);
            vkDestroyPipelineLayout(ctx.device, layout, nullptr);
            vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
            vkDestroyShaderModule(ctx.device, module, nullptr);
            return false;
        }
        VkDescriptorBufferInfo bi{out.buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &cbbi));
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                layout, 0, 1, &set, 0, nullptr);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        const uint32_t* mapped = static_cast<const uint32_t*>(out.mapped);
        for (uint32_t i = 0; i < 6; ++i) words->push_back(mapped[i]);
        destroy_buffer(ctx, &out);
        vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        vkDestroyShaderModule(ctx.device, module, nullptr);
        return true;
    };

    std::vector<uint32_t> w;
    const std::vector<uint8_t> base =
        aurora_spirv13_test::workgroup_explicit_layout_module();
    EXPECT(run_shader(base, &w), "explicit Workgroup Block dispatch");
    EXPECT(w.size() >= 5 && w[0] == 11 && w[1] == 22 && w[2] == 33 &&
               w[3] == 44 && w[4] == 55,
           "explicit Offset/ArrayStride dispatch result exact");

    const std::vector<uint8_t> scalar =
        aurora_spirv13_test::workgroup_explicit_layout_scalar_module();
    EXPECT(run_shader(scalar, &w), "scalar Workgroup Block dispatch");
    EXPECT(w.size() >= 6 && w[0] == 100 && w[1] == 44 && w[2] == 55 &&
               w[3] == 66 && w[4] == 77 && w[5] == 88,
           "scalar-aligned Workgroup Block dispatch result exact");

    const std::vector<uint8_t> alias =
        aurora_spirv13_test::workgroup_explicit_layout_alias_module();
    EXPECT(run_shader(alias, &w), "aliased Workgroup Block dispatch");
    EXPECT(w.size() >= 2 && w[0] == 10 && w[1] == 30,
           "aliased Workgroup Block shared-storage dispatch result exact");
    std::printf("conformance: VK_KHR_workgroup_memory_explicit_layout query "
                "and explicit-layout dispatch exact\n");
    return true;
}

bool test_subgroup_uniform_control_flow(Ctx& ctx) {
    // VK_KHR_shader_subgroup_uniform_control_flow metadata, feature query,
    // device-create gating and pipeline feature gating shared by RefBackend
    // and the RTL SimBackend.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false, spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(
                e.extensionName,
                "VK_KHR_shader_subgroup_uniform_control_flow") == 0) {
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1,
           "VK_KHR_shader_subgroup_uniform_control_flow advertised at spec "
           "version 1");
    VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR q{};
    q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &q;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
    EXPECT(q.shaderSubgroupUniformControlFlow == VK_TRUE,
           "shaderSubgroupUniformControlFlow feature advertised true on both "
           "backends");

    auto make_dev = [&](const char* ext,
                        VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR*
                            feat,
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
            wrap.pNext = feat;
            dci.pNext = &wrap;
        } else if (feat) {
            dci.pNext = feat;
        }
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };
    const char* ucf_ext[] = {
        "VK_KHR_shader_subgroup_uniform_control_flow"};
    auto make_pipeline = [&](VkDevice dev, VkPipeline* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        const std::vector<uint8_t> bytes =
            aurora_spirv13_test::subgroup_uniform_control_flow_module();
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = bytes.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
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
        VkPipelineLayout pl = VK_NULL_HANDLE;
        r = vkCreatePipelineLayout(dev, &pli, nullptr, &pl);
        if (r != VK_SUCCESS) {
            vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
            vkDestroyShaderModule(dev, mod, nullptr);
            return r;
        }
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = pl;
        r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr,
                                     out);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkDestroyShaderModule(dev, mod, nullptr);
        return r;
    };
    {
        VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR feat{};
        feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR;
        feat.shaderSubgroupUniformControlFlow = VK_TRUE;
        for (bool nested : {false, true}) {
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(nullptr, &feat, nested, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "shaderSubgroupUniformControlFlow feature without "
                   "extension rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice okay = VK_NULL_HANDLE;
            VK_CHECK(make_dev(
                "VK_KHR_shader_subgroup_uniform_control_flow", &feat, nested,
                &okay));
            if (okay) {
                VkPipeline pipe = VK_NULL_HANDLE;
                const VkResult pr = make_pipeline(okay, &pipe);
                EXPECT(pr == VK_SUCCESS && pipe != VK_NULL_HANDLE,
                       "SubgroupUniformControlFlowKHR pipeline accepted with "
                       "feature");
                if (pipe) vkDestroyPipeline(okay, pipe, nullptr);
                vkDestroyDevice(okay, nullptr);
            }
        }
        feat.shaderSubgroupUniformControlFlow = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkDevice badval = VK_NULL_HANDLE;
            EXPECT(make_dev(ucf_ext[0], &feat, nested, &badval) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       badval == VK_NULL_HANDLE,
                   "non-boolean shaderSubgroupUniformControlFlow rejected");
            if (badval) vkDestroyDevice(badval, nullptr);
        }
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(make_dev(ucf_ext[0], nullptr, false, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "uniform-control-flow extension-only device accepted");
        if (nofeat) {
            VkPipeline badpipe = VK_NULL_HANDLE;
            const VkResult br = make_pipeline(nofeat, &badpipe);
            EXPECT(br == VK_ERROR_FEATURE_NOT_PRESENT &&
                       badpipe == VK_NULL_HANDLE,
                   "SubgroupUniformControlFlowKHR pipeline rejected when "
                   "feature is disabled");
            vkDestroyDevice(nofeat, nullptr);
        }
    }
    std::printf("conformance: "
                "VK_KHR_shader_subgroup_uniform_control_flow "
                "feature/gating verified\n");
    return true;
}

bool test_maximal_reconvergence(Ctx& ctx) {
    const std::vector<uint8_t> bytes =
        aurora_spirv13_test::maximal_reconvergence_module();
    EXPECT(!bytes.empty(), "maximal reconvergence SPIR-V module available");
    if (bytes.empty()) return false;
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
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr, &dsl));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = bytes.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &mod));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &pipe));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_ci.maxSets = 1;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &ps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &pool_ci, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dsai, &dset));
    Buffer out{};
    if (!make_buffer(ctx, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out)) {
        ++g_failures;
        return false;
    }
    VkDescriptorBufferInfo dbi{out.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = dset;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &dbi;
    vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
    vkResetCommandBuffer(ctx.cb, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &dset, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 0,
                         nullptr, 0, nullptr);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    uint32_t value = 0;
    std::memcpy(&value, out.mapped, 4);
    EXPECT(value == 5296u,
           "MaximallyReconvergesKHR divergent compute dispatch output");
    if (value == 5296u)
        std::printf("conformance: VK_KHR_shader_maximal_reconvergence "
                    "feature/gating/dispatch verified (5296)\n");
    destroy_buffer(ctx, &out);
    vkDestroyDescriptorPool(ctx.device, dpool, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyShaderModule(ctx.device, mod, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    return value == 5296u;
}

bool test_image_view_min_lod(Ctx& ctx) {
    // VK_EXT_image_view_min_lod shared RefBackend/RTL contract: spec version
    // 1 advertisement and feature query, view creation validation (feature
    // gating, finite/non-negative/range VUIDs, duplicate/unknown pNext,
    // input-attachment VUID 06450), and sampled effective minimum-LOD
    // behavior across sampler/view clamp interactions and baseMipLevel.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t matches = 0;
    bool spec1 = false;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_EXT_image_view_min_lod") == 0) {
            ++matches;
            spec1 = e.specVersion == 1;
        }
    }
    EXPECT(matches == 1 && spec1,
           "VK_EXT_image_view_min_lod advertised once at spec version 1");
    VkPhysicalDeviceImageViewMinLodFeaturesEXT q{};
    q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &q;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
    EXPECT(q.minLod == VK_TRUE,
           "VK_EXT_image_view_min_lod feature queried true");

    auto create_img = [&](VkDevice dev, VkFormat fmt, VkImageUsageFlags usage,
                          uint32_t mips, VkImage* out,
                          VkDeviceMemory* mem) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {8, 8, 1};
        ii.mipLevels = mips;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = usage;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(dev, &ii, nullptr, out) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, *out, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = 0;
        if (vkAllocateMemory(dev, &ai, nullptr, mem) != VK_SUCCESS)
            return false;
        return vkBindImageMemory(dev, *out, *mem, 0) == VK_SUCCESS;
    };
    auto destroy_img = [&](VkDevice dev, VkImage* img,
                           VkDeviceMemory* mem) {
        if (*img) vkDestroyImage(dev, *img, nullptr);
        if (*mem) vkFreeMemory(dev, *mem, nullptr);
        *img = VK_NULL_HANDLE;
        *mem = VK_NULL_HANDLE;
    };
    auto make_view = [&](VkDevice dev, VkImage img, VkFormat fmt,
                         uint32_t base, uint32_t levels,
                         const VkImageViewMinLodCreateInfoEXT* ml,
                         VkImageView* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.pNext = ml;
        vi.image = img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base, levels, 0,
                               1};
        return vkCreateImageView(dev, &vi, nullptr, out);
    };

    const VkImageUsageFlags val_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    VkImage unorm_img = VK_NULL_HANDLE;
    VkDeviceMemory unorm_mem = VK_NULL_HANDLE;
    EXPECT(create_img(ctx.device, VK_FORMAT_R8G8B8A8_UNORM, val_usage, 4,
                      &unorm_img, &unorm_mem),
           "VK_EXT_image_view_min_lod validation image created");

    // View creation validation on ctx.device (extension + feature enabled).
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    struct MinLodCase {
        const char* name;
        float min_lod;
        uint32_t base;
        uint32_t levels;
        bool want_ok;
    };
    const MinLodCase ml_cases[] = {
        {"minLod 0.0 accepted", 0.0f, 0, 4, true},
        {"minLod 2.5 within range accepted", 2.5f, 0, 4, true},
        {"minLod 3.0 at last mip accepted", 3.0f, 0, 4, true},
        {"minLod 3.0001 above last mip rejected", 3.0001f, 0, 4, false},
        {"minLod 4.0 above 4-level view rejected", 4.0f, 0, 4, false},
        {"negative minLod rejected", -0.5f, 0, 4, false},
        {"NaN minLod rejected", nan_v, 0, 4, false},
        {"infinite minLod rejected", inf_v, 0, 4, false},
        {"base1 levels2 minLod 2.0 accepted", 2.0f, 1, 2, true},
        {"base1 levels2 minLod 1.5 accepted", 1.5f, 1, 2, true},
        {"base1 levels2 minLod 2.5 rejected", 2.5f, 1, 2, false},
    };
    for (const MinLodCase& c : ml_cases) {
        VkImageViewMinLodCreateInfoEXT ml{};
        ml.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT;
        ml.minLod = c.min_lod;
        VkImageView v = VK_NULL_HANDLE;
        const VkResult r = make_view(ctx.device, unorm_img,
                                     VK_FORMAT_R8G8B8A8_UNORM, c.base,
                                     c.levels, &ml, &v);
        EXPECT(c.want_ok ? (r == VK_SUCCESS && v != VK_NULL_HANDLE)
                         : (r != VK_SUCCESS && v == VK_NULL_HANDLE),
               c.name);
        if (v) vkDestroyImageView(ctx.device, v, nullptr);
    }
    {
        VkImageViewMinLodCreateInfoEXT ml{};
        ml.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT;
        ml.minLod = 1.0f;
        VkImageViewMinLodCreateInfoEXT ml2 = ml;
        ml.pNext = &ml2;
        VkImageView v = VK_NULL_HANDLE;
        EXPECT(make_view(ctx.device, unorm_img, VK_FORMAT_R8G8B8A8_UNORM, 0,
                         4, &ml, &v) == VK_ERROR_INITIALIZATION_FAILED &&
                   v == VK_NULL_HANDLE,
               "duplicate VkImageViewMinLodCreateInfoEXT rejected");
        if (v) vkDestroyImageView(ctx.device, v, nullptr);
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        VkBaseInStructure unknown{};
        unknown.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        vi.pNext = &unknown;
        vi.image = unorm_img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0, 1};
        v = VK_NULL_HANDLE;
        EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &v) != VK_SUCCESS &&
                   v == VK_NULL_HANDLE,
               "unknown image-view pNext rejected");
        if (v) vkDestroyImageView(ctx.device, v, nullptr);
        ml.minLod = 0.0f;
        ml.pNext = nullptr;
        ml.sType = static_cast<VkStructureType>(0);
        vi.pNext = &ml;
        v = VK_NULL_HANDLE;
        EXPECT(vkCreateImageView(ctx.device, &vi, nullptr, &v) != VK_SUCCESS &&
                   v == VK_NULL_HANDLE,
               "wrong minLod sType rejected");
        if (v) vkDestroyImageView(ctx.device, v, nullptr);
    }

    // Input-attachment descriptor writes require minLod 0.0 (VUID 06450).
    {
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
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr, &dsl));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1};
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 1;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &pool));
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
        VkImageViewMinLodCreateInfoEXT ml_bad{};
        ml_bad.sType =
            VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT;
        ml_bad.minLod = 1.0f;
        VkImageView vbad = VK_NULL_HANDLE;
        VK_CHECK(make_view(ctx.device, unorm_img, VK_FORMAT_R8G8B8A8_UNORM,
                           0, 4, &ml_bad, &vbad));
        VkDescriptorImageInfo ii{};
        ii.imageView = vbad;
        ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        if (vbad) vkDestroyImageView(ctx.device, vbad, nullptr);
        // minLod 0.0 with a single-mip view is accepted.
        VkImageView vok = VK_NULL_HANDLE;
        VK_CHECK(make_view(ctx.device, unorm_img, VK_FORMAT_R8G8B8A8_UNORM,
                           0, 1, nullptr, &vok));
        ii.imageView = vok;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
        if (vok) vkDestroyImageView(ctx.device, vok, nullptr);
        if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    }

    // Extension-only device (feature disabled): minLod 0.0 accepted,
    // non-zero rejected (VUID 06455).
    {
        VkDevice off_dev = VK_NULL_HANDLE;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* ext[] = {"VK_EXT_image_view_min_lod"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = ext;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &off_dev) ==
                       VK_SUCCESS &&
                   off_dev != VK_NULL_HANDLE,
               "extension-only minLod device created");
        if (off_dev) {
            VkImage img = VK_NULL_HANDLE;
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 4;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(off_dev, &ii, nullptr, &img) == VK_SUCCESS) {
                VkImageViewMinLodCreateInfoEXT ml{};
                ml.sType =
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT;
                ml.minLod = 0.0f;
                VkImageView v = VK_NULL_HANDLE;
                EXPECT(make_view(off_dev, img, VK_FORMAT_R8G8B8A8_UNORM, 0,
                                 4, &ml, &v) == VK_SUCCESS,
                       "extension-only minLod 0.0 view accepted");
                if (v) vkDestroyImageView(off_dev, v, nullptr);
                ml.minLod = 1.0f;
                v = VK_NULL_HANDLE;
                EXPECT(make_view(off_dev, img, VK_FORMAT_R8G8B8A8_UNORM, 0,
                                 4, &ml, &v) ==
                               VK_ERROR_FEATURE_NOT_PRESENT &&
                           v == VK_NULL_HANDLE,
                       "feature-disabled non-zero minLod rejected");
                if (v) vkDestroyImageView(off_dev, v, nullptr);
                vkDestroyImage(off_dev, img, nullptr);
            }
            vkDestroyDevice(off_dev, nullptr);
        }
    }

    // Shared sampling behavior on RefBackend and RTL: one small compute
    // dispatch with five usampler2D bindings over a 4-mip RGBA8_UINT ladder
    // (mip0=200,10,10,255; mip1=100,150,200,255; mip2=30,60,90,255;
    // mip3=250,240,230,255), all sampled at explicit LOD 0.
    const uint8_t mip_colors[4][4] = {
        {200, 10, 10, 255},
        {100, 150, 200, 255},
        {30, 60, 90, 255},
        {250, 240, 230, 255}};
    const VkImageUsageFlags sample_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImage uint_img = VK_NULL_HANDLE;
    VkDeviceMemory uint_mem = VK_NULL_HANDLE;
    EXPECT(create_img(ctx.device, VK_FORMAT_R8G8B8A8_UINT, sample_usage, 4,
                      &uint_img, &uint_mem),
           "VK_EXT_image_view_min_lod sampling image created");
    if (uint_img) {
        std::vector<uint8_t> pixels;
        struct Region {
            VkBufferImageCopy copy{};
            uint64_t offset = 0;
        };
        std::vector<Region> regions;
        uint32_t w = 8, h = 8;
        for (uint32_t level = 0; level < 4; ++level) {
            Region r{};
            r.offset = pixels.size();
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x)
                    pixels.insert(pixels.end(), mip_colors[level],
                                  mip_colors[level] + 4);
            r.copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0,
                                       1};
            r.copy.imageExtent = {w, h, 1};
            regions.push_back(r);
            w = std::max(1u, w >> 1);
            h = std::max(1u, h >> 1);
        }
        Buffer staging{};
        if (make_buffer(ctx, pixels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        &staging)) {
            std::memcpy(staging.mapped, pixels.data(), pixels.size());
            VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
            for (Region& r : regions) {
                r.copy.bufferOffset = r.offset;
                vkCmdCopyBufferToImage(ctx.cb, staging.buffer, uint_img,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1, &r.copy);
            }
            VkImageMemoryBarrier bar{};
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            bar.image = uint_img;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0, 1};
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &bar);
            VK_CHECK(vkEndCommandBuffer(ctx.cb));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &ctx.cb;
            VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
            VK_CHECK(vkQueueWaitIdle(ctx.queue));
            destroy_buffer(ctx, &staging);
        }

        const float view_min[5] = {0.0f, 2.0f, 1.0f, 2.0f, 2.0f};
        const bool use_struct[5] = {false, true, true, true, true};
        const float samp_min[5] = {0.0f, 0.0f, 2.0f, 0.0f, 0.0f};
        const float samp_max[5] = {3.0f, 3.0f, 3.0f, 1.0f, 3.0f};
        const uint32_t view_base[5] = {0, 0, 0, 0, 1};
        const uint32_t view_levels[5] = {4, 4, 4, 4, 2};
        const uint32_t expected_mip[5] = {0, 2, 2, 2, 2};
        VkSampler samplers[5]{};
        VkImageView views[5]{};
        bool sample_ok = true;
        for (int i = 0; i < 5; ++i) {
            VkSamplerCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sci.magFilter = VK_FILTER_NEAREST;
            sci.minFilter = VK_FILTER_NEAREST;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = sci.addressModeV = sci.addressModeW =
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.minLod = samp_min[i];
            sci.maxLod = samp_max[i];
            if (vkCreateSampler(ctx.device, &sci, nullptr, &samplers[i]) !=
                VK_SUCCESS) {
                sample_ok = false;
                break;
            }
            VkImageViewMinLodCreateInfoEXT ml{};
            ml.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT;
            ml.minLod = view_min[i];
            const VkResult vr = make_view(
                ctx.device, uint_img, VK_FORMAT_R8G8B8A8_UINT, view_base[i],
                view_levels[i], use_struct[i] ? &ml : nullptr, &views[i]);
            if (vr != VK_SUCCESS) {
                sample_ok = false;
                break;
            }
        }
        Buffer out{};
        sample_ok = sample_ok &&
                    make_buffer(ctx, 80, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                &out);
        VkShaderModule module = VK_NULL_HANDLE;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (sample_ok) {
            const std::vector<uint8_t> bytes =
                aurora_spirv13_test::image_view_min_lod_sample_module();
            VkShaderModuleCreateInfo smi{};
            smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smi.codeSize = bytes.size();
            smi.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
            sample_ok =
                vkCreateShaderModule(ctx.device, &smi, nullptr, &module) ==
                VK_SUCCESS;
        }
        if (sample_ok) {
            VkDescriptorSetLayoutBinding b[6]{};
            for (int i = 0; i < 5; ++i) {
                b[i].binding = static_cast<uint32_t>(i);
                b[i].descriptorType =
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                b[i].descriptorCount = 1;
                b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            b[5].binding = 5;
            b[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[5].descriptorCount = 1;
            b[5].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorSetLayoutCreateInfo dli{};
            dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dli.bindingCount = 6;
            dli.pBindings = b;
            sample_ok = vkCreateDescriptorSetLayout(ctx.device, &dli, nullptr,
                                                    &dsl) == VK_SUCCESS;
            VkPipelineLayoutCreateInfo pli{};
            pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pli.setLayoutCount = 1;
            pli.pSetLayouts = &dsl;
            sample_ok = sample_ok &&
                        vkCreatePipelineLayout(ctx.device, &pli, nullptr,
                                               &layout) == VK_SUCCESS;
            VkComputePipelineCreateInfo cpi{};
            cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpi.stage.sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpi.stage.module = module;
            cpi.stage.pName = "main";
            cpi.layout = layout;
            sample_ok = sample_ok &&
                        vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                 &cpi, nullptr, &pipe) ==
                            VK_SUCCESS;
            VkDescriptorPoolSize ps[2] = {
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5},
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
            VkDescriptorPoolCreateInfo dpi{};
            dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            dpi.maxSets = 1;
            dpi.poolSizeCount = 2;
            dpi.pPoolSizes = ps;
            sample_ok = sample_ok &&
                        vkCreateDescriptorPool(ctx.device, &dpi, nullptr,
                                               &pool) == VK_SUCCESS;
            VkDescriptorSetAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool = pool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &dsl;
            sample_ok = sample_ok &&
                        vkAllocateDescriptorSets(ctx.device, &ai, &set) ==
                            VK_SUCCESS;
            if (sample_ok) {
                VkDescriptorImageInfo ii[5]{};
                VkWriteDescriptorSet writes[6]{};
                for (int i = 0; i < 5; ++i) {
                    ii[i].sampler = samplers[i];
                    ii[i].imageView = views[i];
                    ii[i].imageLayout =
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    writes[i].sType =
                        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[i].dstSet = set;
                    writes[i].dstBinding = static_cast<uint32_t>(i);
                    writes[i].descriptorCount = 1;
                    writes[i].descriptorType =
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    writes[i].pImageInfo = &ii[i];
                }
                VkDescriptorBufferInfo dbi{out.buffer, 0, VK_WHOLE_SIZE};
                writes[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[5].dstSet = set;
                writes[5].dstBinding = 5;
                writes[5].descriptorCount = 1;
                writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[5].pBufferInfo = &dbi;
                vkUpdateDescriptorSets(ctx.device, 6, writes, 0, nullptr);
                VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipe);
                vkCmdBindDescriptorSets(ctx.cb,
                                        VK_PIPELINE_BIND_POINT_COMPUTE,
                                        layout, 0, 1, &set, 0, nullptr);
                vkCmdDispatch(ctx.cb, 1, 1, 1);
                VK_CHECK(vkEndCommandBuffer(ctx.cb));
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
                VK_CHECK(vkQueueWaitIdle(ctx.queue));
                uint32_t words[20]{};
                std::memcpy(words, out.mapped, sizeof words);
                bool exact = true;
                for (int i = 0; i < 5; ++i) {
                    const uint32_t want[4] = {
                        mip_colors[expected_mip[i]][0],
                        mip_colors[expected_mip[i]][1],
                        mip_colors[expected_mip[i]][2],
                        mip_colors[expected_mip[i]][3]};
                    for (int c = 0; c < 4; ++c) {
                        if (words[i * 4 + c] != want[c]) exact = false;
                    }
                }
                EXPECT(exact,
                       "VK_EXT_image_view_min_lod sampling selects expected "
                       "mip levels");
                if (exact)
                    std::printf("conformance: VK_EXT_image_view_min_lod "
                                "sampling mips 0,2,2,2,2 exact\n");
            }
        }
        EXPECT(sample_ok, "VK_EXT_image_view_min_lod sampling setup");
        destroy_buffer(ctx, &out);
        if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
        if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        if (module) vkDestroyShaderModule(ctx.device, module, nullptr);
        if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        for (int i = 0; i < 5; ++i) {
            if (views[i]) vkDestroyImageView(ctx.device, views[i], nullptr);
            if (samplers[i])
                vkDestroySampler(ctx.device, samplers[i], nullptr);
        }
    }
    destroy_img(ctx.device, &uint_img, &uint_mem);
    destroy_img(ctx.device, &unorm_img, &unorm_mem);
    std::printf("conformance: VK_EXT_image_view_min_lod feature/view/sampling "
                "verified\n");
    return true;
}

bool test_astc_decode_mode(Ctx& ctx, std::vector<uint32_t>* dump) {
    // VK_EXT_astc_decode_mode shared RefBackend/RTL contract: spec version 1
    // extension metadata, truthful optional feature false, pNext validation,
    // LDR/HDR view decode-mode combinations and extension/feature gating.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t matches = 0;
    bool spec1 = false;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName, "VK_EXT_astc_decode_mode") == 0) {
            ++matches;
            spec1 = e.specVersion == 1;
        }
    }
    EXPECT(matches == 1 && spec1,
           "VK_EXT_astc_decode_mode advertised once at spec version 1");
    VkPhysicalDeviceASTCDecodeFeaturesEXT feat{};
    feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
    feat.decodeModeSharedExponent = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.decodeModeSharedExponent == VK_FALSE,
           "VK_EXT_astc_decode_mode decodeModeSharedExponent false");
    if (dump) {
        dump->push_back(matches == 1 && spec1 ? 1u : 0u);
        dump->push_back(feat.decodeModeSharedExponent == VK_FALSE ? 1u : 0u);
    }

    auto create_img = [&](VkDevice dev, VkFormat fmt, VkImage* out,
                          VkDeviceMemory* mem) -> bool {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(dev, &ii, nullptr, out) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, *out, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = 0;
        if (vkAllocateMemory(dev, &ai, nullptr, mem) != VK_SUCCESS)
            return false;
        return vkBindImageMemory(dev, *out, *mem, 0) == VK_SUCCESS;
    };
    auto destroy_img = [](VkDevice dev, VkImage* img, VkDeviceMemory* mem) {
        if (*img) vkDestroyImage(dev, *img, nullptr);
        if (*mem) vkFreeMemory(dev, *mem, nullptr);
        *img = VK_NULL_HANDLE;
        *mem = VK_NULL_HANDLE;
    };
    auto make_view = [](VkDevice dev, VkImage image, VkFormat fmt,
                        const void* pnext, VkImageView* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.pNext = pnext;
        vi.image = image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return vkCreateImageView(dev, &vi, nullptr, out);
    };

    VkImage ldr_img = VK_NULL_HANDLE, srgb_img = VK_NULL_HANDLE;
    VkImage hdr_img = VK_NULL_HANDLE, rgba_img = VK_NULL_HANDLE;
    VkDeviceMemory ldr_mem = VK_NULL_HANDLE, srgb_mem = VK_NULL_HANDLE;
    VkDeviceMemory hdr_mem = VK_NULL_HANDLE, rgba_mem = VK_NULL_HANDLE;
    const bool imgs_ok =
        create_img(ctx.device, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &ldr_img,
                   &ldr_mem) &&
        create_img(ctx.device, VK_FORMAT_ASTC_4x4_SRGB_BLOCK, &srgb_img,
                   &srgb_mem) &&
        create_img(ctx.device, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, &hdr_img,
                   &hdr_mem) &&
        create_img(ctx.device, VK_FORMAT_R8G8B8A8_UNORM, &rgba_img,
                   &rgba_mem);
    EXPECT(imgs_ok, "astc decode-mode validation images created");
    if (imgs_ok) {
        VkImageViewASTCDecodeModeEXT dm{};
        dm.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
        struct DmCase {
            VkImage image;
            VkFormat fmt;
            VkFormat decode_mode;
            const char* label;
        } cases[] = {
            {ldr_img, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
             VK_FORMAT_R16G16B16A16_SFLOAT,
             "LDR UNORM view decodeMode RGBA16F accepted"},
            {ldr_img, VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
             VK_FORMAT_R8G8B8A8_UNORM,
             "LDR UNORM view decodeMode R8G8B8A8 accepted"},
            {srgb_img, VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
             VK_FORMAT_R16G16B16A16_SFLOAT,
             "LDR sRGB view decodeMode RGBA16F accepted"},
            {srgb_img, VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
             VK_FORMAT_R8G8B8A8_UNORM,
             "LDR sRGB view decodeMode R8G8B8A8 accepted"},
            {hdr_img, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,
             VK_FORMAT_R16G16B16A16_SFLOAT,
             "HDR SFLOAT view decodeMode RGBA16F accepted"},
        };
        for (const DmCase& c : cases) {
            dm.decodeMode = c.decode_mode;
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r =
                make_view(ctx.device, c.image, c.fmt, &dm, &v);
            EXPECT(r == VK_SUCCESS && v != VK_NULL_HANDLE, c.label);
            if (dump) dump->push_back(r == VK_SUCCESS ? 1u : 0u);
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
        }
        {
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r = make_view(
                ctx.device, ldr_img, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, nullptr,
                &v);
            EXPECT(r == VK_SUCCESS && v != VK_NULL_HANDLE,
                   "LDR view without decode-mode struct keeps default");
            if (dump) dump->push_back(r == VK_SUCCESS ? 1u : 0u);
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
        }
        dm.decodeMode = VK_FORMAT_R8G8B8A8_UNORM;
        {
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r = make_view(
                ctx.device, hdr_img, VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, &dm,
                &v);
            EXPECT(r == VK_ERROR_FORMAT_NOT_SUPPORTED && v == VK_NULL_HANDLE,
                   "HDR SFLOAT view rejects decodeMode R8G8B8A8 (VUID 02232)");
            if (dump) dump->push_back(r == VK_ERROR_FORMAT_NOT_SUPPORTED);
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
        }
        dm.decodeMode = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        {
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r = make_view(
                ctx.device, ldr_img, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &dm,
                &v);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && v == VK_NULL_HANDLE,
                   "E5B9G9R9 decodeMode requires unsupported "
                   "decodeModeSharedExponent (VUID 02231)");
            if (dump) dump->push_back(r == VK_ERROR_FEATURE_NOT_PRESENT);
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
        }
        for (VkFormat bad_dm :
             {VK_FORMAT_UNDEFINED, VK_FORMAT_R8G8B8A8_SRGB,
              static_cast<VkFormat>(0x7fff0010)}) {
            dm.decodeMode = bad_dm;
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r = make_view(
                ctx.device, ldr_img, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &dm,
                &v);
            EXPECT(r == VK_ERROR_FORMAT_NOT_SUPPORTED && v == VK_NULL_HANDLE,
                   "invalid decodeMode enum rejected (VUID 02230)");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
        }
        dm.decodeMode = VK_FORMAT_R16G16B16A16_SFLOAT;
        {
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r = make_view(
                ctx.device, rgba_img, VK_FORMAT_R8G8B8A8_UNORM, &dm, &v);
            EXPECT(r == VK_ERROR_FORMAT_NOT_SUPPORTED && v == VK_NULL_HANDLE,
                   "decode-mode struct on non-ASTC view format rejected "
                   "(VUID 04084)");
            if (dump) dump->push_back(r == VK_ERROR_FORMAT_NOT_SUPPORTED);
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
        }
        {
            VkImageViewASTCDecodeModeEXT dm2 = dm;
            dm.pNext = &dm2;
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r = make_view(
                ctx.device, ldr_img, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &dm,
                &v);
            EXPECT(r == VK_ERROR_INITIALIZATION_FAILED &&
                       v == VK_NULL_HANDLE,
                   "duplicate VkImageViewASTCDecodeModeEXT rejected");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            dm.pNext = nullptr;
        }
        {
            dm.sType = static_cast<VkStructureType>(0);
            VkImageView v = VK_NULL_HANDLE;
            const VkResult r = make_view(
                ctx.device, ldr_img, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &dm,
                &v);
            EXPECT(r != VK_SUCCESS && v == VK_NULL_HANDLE,
                   "wrong decode-mode sType rejected as unknown pNext");
            if (v) vkDestroyImageView(ctx.device, v, nullptr);
            dm.sType =
                VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
        }
    }

    // Extension/feature gating on independent devices (shared code path on
    // both backends): plain device rejects the pNext struct, extension-only
    // device accepts it, and requesting the unsupported shared-exponent
    // feature true is refused directly and through VkPhysicalDeviceFeatures2.
    {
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
        VkDevice plain = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDevice(ctx.phys, &dci, nullptr, &plain));
        if (plain) {
            VkImage img = VK_NULL_HANDLE;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            const bool made = create_img(
                plain, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &img, &mem);
            EXPECT(made, "plain-device ASTC image created for gating test");
            if (made) {
                VkImageViewASTCDecodeModeEXT dm{};
                dm.sType =
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
                dm.decodeMode = VK_FORMAT_R16G16B16A16_SFLOAT;
                VkImageView v = VK_NULL_HANDLE;
                const VkResult r = make_view(
                    plain, img, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &dm, &v);
                EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT &&
                           v == VK_NULL_HANDLE,
                       "decode-mode view struct requires the enabled "
                       "extension");
                if (dump) dump->push_back(r == VK_ERROR_FEATURE_NOT_PRESENT);
                if (v) vkDestroyImageView(plain, v, nullptr);
            }
            destroy_img(plain, &img, &mem);
            vkDestroyDevice(plain, nullptr);
        }
        const char* ext[] = {"VK_EXT_astc_decode_mode"};
        VkDeviceCreateInfo ext_dci = dci;
        ext_dci.enabledExtensionCount = 1;
        ext_dci.ppEnabledExtensionNames = ext;
        VkDevice ext_only = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDevice(ctx.phys, &ext_dci, nullptr, &ext_only));
        if (ext_only) {
            VkImage img = VK_NULL_HANDLE;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            const bool made = create_img(
                ext_only, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &img, &mem);
            EXPECT(made, "extension-only ASTC image created");
            if (made) {
                VkImageViewASTCDecodeModeEXT dm{};
                dm.sType =
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT;
                dm.decodeMode = VK_FORMAT_R8G8B8A8_UNORM;
                VkImageView v = VK_NULL_HANDLE;
                const VkResult r = make_view(
                    ext_only, img, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &dm, &v);
                EXPECT(r == VK_SUCCESS && v != VK_NULL_HANDLE,
                       "extension-only device accepts decode-mode view");
                if (dump) dump->push_back(r == VK_SUCCESS ? 1u : 0u);
                if (v) vkDestroyImageView(ext_only, v, nullptr);
            }
            destroy_img(ext_only, &img, &mem);
            vkDestroyDevice(ext_only, nullptr);
        }
        VkPhysicalDeviceASTCDecodeFeaturesEXT bad_feat{};
        bad_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
        bad_feat.decodeModeSharedExponent = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 nf2{};
            nf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            nf2.pNext = &bad_feat;
            VkDeviceCreateInfo probe = ext_dci;
            probe.pNext = nested ? static_cast<void*>(&nf2)
                                 : static_cast<void*>(&bad_feat);
            VkDevice bad = VK_NULL_HANDLE;
            const VkResult r = vkCreateDevice(ctx.phys, &probe, nullptr,
                                              &bad);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested decodeModeSharedExponent true rejected"
                          : "direct decodeModeSharedExponent true rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo no_ext = dci;
        no_ext.pNext = &bad_feat;
        VkDevice bad = VK_NULL_HANDLE;
        const VkResult r = vkCreateDevice(ctx.phys, &no_ext, nullptr, &bad);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT && bad == VK_NULL_HANDLE,
               "decodeModeSharedExponent true rejected without extension");
        if (bad) vkDestroyDevice(bad, nullptr);
    }
    destroy_img(ctx.device, &ldr_img, &ldr_mem);
    destroy_img(ctx.device, &srgb_img, &srgb_mem);
    destroy_img(ctx.device, &hdr_img, &hdr_mem);
    destroy_img(ctx.device, &rgba_img, &rgba_mem);
    std::printf("conformance: VK_EXT_astc_decode_mode feature/view contract "
                "verified\n");
    return true;
}

bool test_image_sliced_view(Ctx& ctx) {
    // Spec-first VK_EXT_image_sliced_view_of_3d contract shared by both
    // backends: feature query was checked in query_matrix; here exercise 3D
    // sliced view validation and loud invalid-usage negatives.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false, spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName,
                        "VK_EXT_image_sliced_view_of_3d") == 0) {
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1,
           "VK_EXT_image_sliced_view_of_3d advertised at spec version 1");
    VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT q{};
    q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &q;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
    EXPECT(q.imageSlicedViewOf3D == VK_TRUE,
           "VK_EXT_image_sliced_view_of_3d feature reported true");

    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_3D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {8, 8, 4};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage img = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &img));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, img, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &mem));
    VK_CHECK(vkBindImageMemory(ctx.device, img, mem, 0));

    auto make_view = [&](VkImageViewType vt, uint32_t levels, uint32_t offset,
                         uint32_t count, bool dup, VkImageView* out) {
        *out = VK_NULL_HANDLE;
        VkImageViewSlicedCreateInfoEXT si{};
        si.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT;
        si.sliceOffset = offset;
        si.sliceCount = count;
        VkImageViewSlicedCreateInfoEXT si2 = si;
        if (dup) si.pNext = &si2;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.pNext = &si;
        vi.image = img;
        vi.viewType = vt;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1};
        return vkCreateImageView(ctx.device, &vi, nullptr, out);
    };
    VkImageView v_3d = VK_NULL_HANDLE;
    VkResult r = make_view(VK_IMAGE_VIEW_TYPE_3D, 1, 1, 2, false, &v_3d);
    EXPECT(r == VK_SUCCESS, "conformance RTL/Ref sliced 3D view accepted");
    VkImageView bad = VK_NULL_HANDLE;
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_2D, 1, 0, 1, false, &bad) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               bad == VK_NULL_HANDLE,
           "conformance sliced 2D view invalid usage rejected");
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, 0, 1, false, &bad) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               bad == VK_NULL_HANDLE,
           "conformance sliced 2D_ARRAY view invalid usage rejected");
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_3D, 1, 4, 1, false, &bad) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               bad == VK_NULL_HANDLE,
           "conformance sliced view offset out of range rejected");
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_3D, 1, 0, 0, false, &bad) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               bad == VK_NULL_HANDLE,
           "conformance sliced view zero sliceCount rejected");
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_3D, 2, 0, 2, false, &bad) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               bad == VK_NULL_HANDLE,
           "conformance sliced multi-mip view rejected");
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_3D, 1, 0, 2, true, &bad) ==
                   VK_ERROR_INITIALIZATION_FAILED &&
               bad == VK_NULL_HANDLE,
           "conformance duplicate sliced pNext rejected");
    if (v_3d) vkDestroyImageView(ctx.device, v_3d, nullptr);
    vkDestroyImage(ctx.device, img, nullptr);
    vkFreeMemory(ctx.device, mem, nullptr);
    std::printf("conformance: VK_EXT_image_sliced_view_of_3d feature/view "
                "gating verified\n");
    return true;
}

bool test_image_2d_view(Ctx& ctx) {
    // Spec-first VK_EXT_image_2d_view_of_3d contract shared by both backends:
    // extension/feature advertisement, flag/query gating, 2D-only view
    // rules, single-mip/slice-range validation and extension-only rejection.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false, spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_image_2d_view_of_3d") ==
            0) {
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1,
           "VK_EXT_image_2d_view_of_3d advertised at spec version 1");
    VkPhysicalDeviceImage2DViewOf3DFeaturesEXT q{};
    q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &q;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
    EXPECT(q.image2DViewOf3D == VK_TRUE && q.sampler2DViewOf3D == VK_TRUE,
           "VK_EXT_image_2d_view_of_3d features reported true");

    VkImageFormatProperties ifp{};
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
               VK_IMAGE_TILING_LINEAR,
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
               VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &ifp) ==
               VK_SUCCESS,
           "3D 2D-view-compatible format query accepted");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
               VK_IMAGE_TILING_LINEAR,
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
               VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &ifp) ==
               VK_ERROR_FORMAT_NOT_SUPPORTED,
           "2D image with 2D-view-compatible format query rejected");
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
               VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
               VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT, &ifp) ==
               VK_ERROR_FORMAT_NOT_SUPPORTED,
           "2D-view-compatible attachment usage query rejected without "
           "2D_ARRAY_COMPATIBLE");

    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.flags = VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
    ii.imageType = VK_IMAGE_TYPE_3D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {8, 8, 4};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage img = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &img));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, img, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &mem));
    VK_CHECK(vkBindImageMemory(ctx.device, img, mem, 0));

    auto make_view = [&](VkImageViewType vt, uint32_t levels,
                         uint32_t base_layer, uint32_t layers,
                         VkImageView* out) {
        *out = VK_NULL_HANDLE;
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = img;
        vi.viewType = vt;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels,
                               base_layer, layers};
        return vkCreateImageView(ctx.device, &vi, nullptr, out);
    };
    VkImageView good = VK_NULL_HANDLE;
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_2D, 1, 1, 1, &good) == VK_SUCCESS &&
               good != VK_NULL_HANDLE,
           "conformance RTL/Ref 2D view of flagged 3D image accepted");
    VkImageView v3d = VK_NULL_HANDLE;
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_3D, 1, 0, 1, &v3d) == VK_SUCCESS,
           "conformance 3D view of flagged 3D image accepted");
    VkImageView bad = VK_NULL_HANDLE;
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, 0, 1, &bad) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               bad == VK_NULL_HANDLE,
           "conformance 2D_ARRAY view requires maintenance1 flag");
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_2D, 2, 0, 1, &bad) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               bad == VK_NULL_HANDLE,
           "conformance 2D view of 3D image rejects multi-mip");
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_2D, 1, 4, 1, &bad) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               bad == VK_NULL_HANDLE,
           "conformance 2D view rejects base layer beyond depth");
    EXPECT(make_view(VK_IMAGE_VIEW_TYPE_2D, 1, 0, 2, &bad) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               bad == VK_NULL_HANDLE,
           "conformance 2D view rejects layerCount > 1");
    if (good) vkDestroyImageView(ctx.device, good, nullptr);
    if (v3d) vkDestroyImageView(ctx.device, v3d, nullptr);
    vkDestroyImage(ctx.device, img, nullptr);
    vkFreeMemory(ctx.device, mem, nullptr);

    // Extension enabled but image2DViewOf3D feature off rejects the image
    // creation flag loudly.
    {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* ext_only[] = {"VK_EXT_image_2d_view_of_3d"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = ext_only;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) == VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "conformance extension-only device created");
        if (d) {
            VkImage bad_img = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(d, &ii, nullptr, &bad_img) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad_img == VK_NULL_HANDLE,
                   "conformance 2D-view flag rejected when feature off");
            if (bad_img) vkDestroyImage(d, bad_img, nullptr);
            vkDestroyDevice(d, nullptr);
        }
    }
    std::printf("conformance: VK_EXT_image_2d_view_of_3d feature/view "
                "gating verified\n");
    return true;
}

bool test_device_validation(Ctx& ctx) {
    // Unsupported core/extension/feature requests fail loudly.
    {
        VkPhysicalDeviceFeatures f{};
        f.geometryShader = VK_TRUE;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &f;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "unsupported core feature refused");
        if (d) vkDestroyDevice(d, nullptr);
        const char* bad_ext[] = {"VK_EXT_mesh_shader"};
        dci.pEnabledFeatures = nullptr;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = bad_ext;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) ==
                   VK_ERROR_EXTENSION_NOT_PRESENT,
               "unsupported extension refused");
        if (d) vkDestroyDevice(d, nullptr);
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.shaderFloat64 = VK_TRUE;
        dci.pNext = &f2;
        dci.enabledExtensionCount = 0;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "shaderFloat64 feature refused");
        if (d) vkDestroyDevice(d, nullptr);
        // The bounded ASTC LDR feature is advertised and accepted by core
        // device feature creation (BC/ETC2 stay false and unsupported).
        VkPhysicalDeviceFeatures astc_core{};
        astc_core.textureCompressionASTC_LDR = VK_TRUE;
        dci.pNext = nullptr;
        dci.pEnabledFeatures = &astc_core;
        d = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) == VK_SUCCESS &&
                   d != VK_NULL_HANDLE,
               "textureCompressionASTC_LDR feature enabled at device create");
        if (d) vkDestroyDevice(d, nullptr);
        std::printf("conformance negative device validation: unsupported "
                    "core feature refused, unsupported extension refused, "
                    "shaderFloat64 feature refused\n");
    }
    // Descriptor layout negatives: >32 elements, zero descriptor count; and
    // maintenance3 separate-sampler / input-attachment array validity.
    {
        VkDescriptorSetLayoutBinding b{};
        b.binding = 0;
        b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b.descriptorCount = 33;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount = 1;
        li.pBindings = &b;
        VkDescriptorSetLayout sl = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(ctx.device, &li, nullptr, &sl) !=
                   VK_SUCCESS,
               "33-element buffer array rejected");
        if (sl) vkDestroyDescriptorSetLayout(ctx.device, sl, nullptr);
        b.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        b.descriptorCount = 2;
        sl = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(ctx.device, &li, nullptr, &sl) ==
                   VK_SUCCESS,
               "separate-sampler array layout accepted");
        if (sl) vkDestroyDescriptorSetLayout(ctx.device, sl, nullptr);
        b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b.descriptorCount = 0;
        sl = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(ctx.device, &li, nullptr, &sl) ==
                   VK_SUCCESS,
               "zero descriptor count reserved binding accepted");
        if (sl) vkDestroyDescriptorSetLayout(ctx.device, sl, nullptr);
        std::printf("conformance: 33-element buffer array rejected, "
                    "separate-sampler array accepted, zero descriptor count "
                    "reserved accepted\n");
    }
    // VK_EXT_load_store_op_none: spec version 1, no feature struct, no
    // dependencies; NONE load/store accepted on the extension-enabled 1.3
    // device, store NONE accepted as core 1.3 without the extension, and
    // load NONE rejected without the extension.
    {
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      exts.data()));
        uint32_t matches = 0;
        bool spec1 = false;
        for (const VkExtensionProperties& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_load_store_op_none") == 0) {
                ++matches;
                spec1 = e.specVersion == 1;
            }
        EXPECT(matches == 1 && spec1,
               "VK_EXT_load_store_op_none advertised once at spec version 1");
        auto rp_result = [](VkDevice d, VkAttachmentLoadOp load,
                            VkAttachmentStoreOp store) -> VkResult {
            VkAttachmentDescription att{};
            att.format = VK_FORMAT_R8G8B8A8_UNORM;
            att.samples = VK_SAMPLE_COUNT_1_BIT;
            att.loadOp = load;
            att.storeOp = store;
            att.stencilLoadOp = load;
            att.stencilStoreOp = store;
            att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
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
            VkResult r = vkCreateRenderPass(d, &rpi, nullptr, &rp);
            if (rp) vkDestroyRenderPass(d, rp, nullptr);
            return r;
        };
        EXPECT(rp_result(ctx.device, VK_ATTACHMENT_LOAD_OP_NONE_EXT,
                         VK_ATTACHMENT_STORE_OP_NONE_EXT) == VK_SUCCESS,
               "extension-enabled device accepts load/store NONE_EXT");
        VkDeviceCreateInfo dno{};
        dno.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        dno.queueCreateInfoCount = 1;
        dno.pQueueCreateInfos = &qci;
        VkDevice no_ext = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDevice(ctx.phys, &dno, nullptr, &no_ext));
        if (no_ext) {
            EXPECT(rp_result(no_ext, VK_ATTACHMENT_LOAD_OP_NONE_EXT,
                             VK_ATTACHMENT_STORE_OP_STORE) != VK_SUCCESS,
                   "Vulkan 1.3 without extension rejects loadOp NONE_EXT");
            EXPECT(rp_result(no_ext, VK_ATTACHMENT_LOAD_OP_LOAD,
                             VK_ATTACHMENT_STORE_OP_NONE_EXT) == VK_SUCCESS,
                   "Vulkan 1.3 core accepts STORE_OP_NONE without extension");
            vkDestroyDevice(no_ext, nullptr);
        }
        std::printf("conformance: VK_EXT_load_store_op_none metadata and "
                    "load/store gating verified\n");
    }
    // VK_EXT_ycbcr_image_arrays: feature gating and arrayed image/view
    // validation on a temporary device; feature-off devices reject arrays.
    {
        VkPhysicalDeviceYcbcrImageArraysFeaturesEXT yia{};
        yia.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
        yia.ycbcrImageArrays = VK_TRUE;
        auto make_dev = [&](bool ext, bool feat, bool nested,
                            VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            float prio = 1.0f;
            VkDeviceQueueCreateInfo qci{};
            qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qci.queueFamilyIndex = 0;
            qci.queueCount = 1;
            qci.pQueuePriorities = &prio;
            VkPhysicalDeviceVulkan11Features v11{};
            v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
            v11.samplerYcbcrConversion = VK_TRUE;
            VkPhysicalDeviceYcbcrImageArraysFeaturesEXT f = yia;
            f.ycbcrImageArrays = feat ? VK_TRUE : VK_FALSE;
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &f;
            const void* chain =
                nested ? static_cast<void*>(&wrap)
                       : static_cast<void*>(&f);
            if (!nested) v11.pNext = &f;
            const char* exts[] = {"VK_EXT_ycbcr_image_arrays"};
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = ext ? 1u : 0u;
            dci.ppEnabledExtensionNames = ext ? exts : nullptr;
            dci.pNext = nested ? chain : static_cast<void*>(&v11);
            return vkCreateDevice(ctx.phys, &dci, nullptr, out);
        };
        for (bool nested : {false, true}) {
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(false, true, nested, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "ycbcrImageArrays feature requires extension");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(make_dev(true, false, false, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "ycbcr image arrays extension-only device created");
        if (ext_only) {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 2;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage im = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(ext_only, &ii, nullptr, &im) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       im == VK_NULL_HANDLE,
                   "feature-off device rejects multi-layer YCbCr image");
            if (im) vkDestroyImage(ext_only, im, nullptr);
            vkDestroyDevice(ext_only, nullptr);
        }
        VkDevice full = VK_NULL_HANDLE;
        EXPECT(make_dev(true, true, false, &full) == VK_SUCCESS &&
                   full != VK_NULL_HANDLE,
               "ycbcrImageArrays extension+feature device created");
        if (full) {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 1;
            ii.arrayLayers = 2;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage im = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(full, &ii, nullptr, &im) == VK_SUCCESS &&
                       im != VK_NULL_HANDLE,
                   "feature-on device creates multi-layer YCbCr image");
            if (im) {
                VkMemoryRequirements mr{};
                vkGetImageMemoryRequirements(full, im, &mr);
                VkMemoryAllocateInfo mai{};
                mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                mai.allocationSize = mr.size;
                mai.memoryTypeIndex = 0;
                VkDeviceMemory mem = VK_NULL_HANDLE;
                VK_CHECK(vkAllocateMemory(full, &mai, nullptr, &mem));
                VK_CHECK(vkBindImageMemory(full, im, mem, 0));
                VkSamplerYcbcrConversionCreateInfo kci{};
                kci.sType =
                    VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
                kci.format = ii.format;
                kci.ycbcrModel =
                    VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
                kci.ycbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
                kci.xChromaOffset = VK_CHROMA_LOCATION_COSITED_EVEN;
                kci.yChromaOffset = VK_CHROMA_LOCATION_COSITED_EVEN;
                kci.chromaFilter = VK_FILTER_NEAREST;
                VkSamplerYcbcrConversion conv = VK_NULL_HANDLE;
                VK_CHECK(vkCreateSamplerYcbcrConversion(full, &kci, nullptr,
                                                        &conv));
                VkSamplerYcbcrConversionInfo yi{};
                yi.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
                yi.conversion = conv;
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.pNext = &yi;
                vi.image = im;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                vi.format = ii.format;
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                       2};
                VkImageView view = VK_NULL_HANDLE;
                EXPECT(vkCreateImageView(full, &vi, nullptr, &view) ==
                           VK_SUCCESS &&
                       view != VK_NULL_HANDLE,
                       "feature-on device creates 2D_ARRAY YCbCr view");
                if (view) vkDestroyImageView(full, view, nullptr);
                if (conv)
                    vkDestroySamplerYcbcrConversion(full, conv, nullptr);
                vkFreeMemory(full, mem, nullptr);
                vkDestroyImage(full, im, nullptr);
            }
            vkDestroyDevice(full, nullptr);
        }
        std::printf("conformance: VK_EXT_ycbcr_image_arrays metadata, "
                    "feature gating and arrayed image/view validation "
                    "verified\n");
    }
    return true;
}

bool test_update_after_bind_and_lifetime(Ctx& ctx, std::vector<uint32_t>* dump) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/conformance_update.spv");
    EXPECT(!spv.empty(), "conformance_update.spv present");
    if (spv.empty()) return false;
    VkDescriptorSetLayoutBinding b[2]{};
    for (int i = 0; i < 2; ++i) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorBindingFlags flags[2] = {
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
        0};
    VkDescriptorSetLayoutBindingFlagsCreateInfo fi{};
    fi.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    fi.bindingCount = 2;
    fi.pBindingFlags = flags;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    sli.bindingCount = 2;
    sli.pBindings = b;
    sli.pNext = &fi;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &pipeline));
    // Pipeline creation with a mismatched layout type must fail loudly.
    {
        VkDescriptorSetLayoutBinding bad_b[2]{};
        for (int i = 0; i < 2; ++i) {
            bad_b[i].binding = i;
            bad_b[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            bad_b[i].descriptorCount = 1;
            bad_b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo bli{};
        bli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        bli.bindingCount = 2;
        bli.pBindings = bad_b;
        VkDescriptorSetLayout bad_sl = VK_NULL_HANDLE;
        vkCreateDescriptorSetLayout(ctx.device, &bli, nullptr, &bad_sl);
        VkPipelineLayoutCreateInfo bpli = pli;
        bpli.pSetLayouts = &bad_sl;
        VkPipelineLayout bad_pl = VK_NULL_HANDLE;
        vkCreatePipelineLayout(ctx.device, &bpli, nullptr, &bad_pl);
        VkComputePipelineCreateInfo bcpi = cpi;
        bcpi.layout = bad_pl;
        VkPipeline bad_pipe = VK_NULL_HANDLE;
        EXPECT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &bcpi,
                                        nullptr, &bad_pipe) != VK_SUCCESS,
               "pipeline with mismatched descriptor layout rejected");
        if (bad_pipe) vkDestroyPipeline(ctx.device, bad_pipe, nullptr);
        if (bad_pl) vkDestroyPipelineLayout(ctx.device, bad_pl, nullptr);
        if (bad_sl)
            vkDestroyDescriptorSetLayout(ctx.device, bad_sl, nullptr);
        std::printf("conformance: pipeline with mismatched descriptor layout "
                    "rejected\n");
    }

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8};
    VkDescriptorPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pi.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT |
               VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pi.maxSets = 2;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &pi, nullptr, &pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));

    Buffer in0{}, in1{}, out0{};
    if (!make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &in0) ||
        !make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &in1) ||
        !make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out0)) {
        ++g_failures;
        return false;
    }
    *static_cast<uint32_t*>(in0.mapped) = 100;
    *static_cast<uint32_t*>(in1.mapped) = 200;
    auto write_buf = [&](uint32_t binding, VkBuffer buffer) {
        VkDescriptorBufferInfo bi{buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    };
    write_buf(0, in0.buffer);
    write_buf(1, out0.buffer);
    // Record with in0, then update binding 0 to in1 before submission.
    vkResetCommandBuffer(ctx.cb, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 0, nullptr);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    write_buf(0, in1.buffer);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    uint32_t out_val = 0;
    std::memcpy(&out_val, out0.mapped, 4);
    EXPECT(out_val == 201u,
           "update-after-bind observed at submission (201)");
    if (out_val == 201u)
        std::printf("conformance: update-after-bind observed at submission "
                    "(201)\n");
    dump_word(dump, out_val);

    // Reset pool, reallocate set, rebind and dispatch through a recreated
    // pipeline sharing the same layout.
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &pipeline));
    VK_CHECK(vkResetDescriptorPool(ctx.device, pool, 0));
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
    *static_cast<uint32_t*>(in0.mapped) = 7;
    write_buf(0, in0.buffer);
    write_buf(1, out0.buffer);
    vkResetCommandBuffer(ctx.cb, 0);
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    std::memcpy(&out_val, out0.mapped, 4);
    EXPECT(out_val == 8u, "pool reset/reallocate/recreated pipeline dispatch");
    if (out_val == 8u)
        std::printf("conformance: pool reset/reallocate/recreated pipeline "
                    "dispatch\n");
    dump_word(dump, out_val);

    // Free + reallocate descriptor set and reuse the same layout.
    VkDescriptorSet sets_to_free[1] = {set};
    VK_CHECK(vkFreeDescriptorSets(ctx.device, pool, 1, sets_to_free));
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
    *static_cast<uint32_t*>(in0.mapped) = 41;
    write_buf(0, in0.buffer);
    write_buf(1, out0.buffer);
    vkResetCommandBuffer(ctx.cb, 0);
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    std::memcpy(&out_val, out0.mapped, 4);
    EXPECT(out_val == 42u, "freed/reallocated descriptor set dispatch");
    if (out_val == 42u)
        std::printf("conformance: freed/reallocated descriptor set dispatch\n");
    dump_word(dump, out_val);

    destroy_buffer(ctx, &in0);
    destroy_buffer(ctx, &in1);
    destroy_buffer(ctx, &out0);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (module) vkDestroyShaderModule(ctx.device, module, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    return true;
}

bool test_descriptor_write_spillover(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/conformance_update.spv");
    EXPECT(!spv.empty(), "conformance_update.spv present for spill test");
    if (spv.empty()) return false;
    VkDescriptorSetLayoutBinding b[2]{};
    b[0].binding = 0;
    b[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b[0].descriptorCount = 2;
    b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    b[1].binding = 1;
    b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b[1].descriptorCount = 1;
    b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = b;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &pool));
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dsai, &set));
    Buffer in0{}, in1{}, out0{};
    if (!make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &in0) ||
        !make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &in1) ||
        !make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out0)) {
        ++g_failures;
        return false;
    }
    *static_cast<uint32_t*>(in0.mapped) = 500;
    *static_cast<uint32_t*>(in1.mapped) = 600;
    *static_cast<uint32_t*>(out0.mapped) = 0;
    VkDescriptorBufferInfo base_info{in0.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet base_write{};
    base_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    base_write.dstSet = set;
    base_write.dstBinding = 0;
    base_write.dstArrayElement = 0;
    base_write.descriptorCount = 1;
    base_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    base_write.pBufferInfo = &base_info;
    vkUpdateDescriptorSets(ctx.device, 1, &base_write, 0, nullptr);
    // binding 0 has one element left (index 1); descriptor 2 spills to
    // binding 1 element 0.
    VkDescriptorBufferInfo spill_info[2] = {
        {in1.buffer, 0, VK_WHOLE_SIZE}, {out0.buffer, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet spill_write = base_write;
    spill_write.dstArrayElement = 1;
    spill_write.descriptorCount = 2;
    spill_write.pBufferInfo = spill_info;
    vkUpdateDescriptorSets(ctx.device, 1, &spill_write, 0, nullptr);

    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &pipeline));
    vkResetCommandBuffer(ctx.cb, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    uint32_t out_val = 0;
    std::memcpy(&out_val, out0.mapped, 4);
    EXPECT(out_val == 501u, "descriptor write spills into subsequent binding");
    if (out_val == 501u)
        std::printf("conformance: descriptor write spill into subsequent "
                    "binding\n");
    destroy_buffer(ctx, &in0);
    destroy_buffer(ctx, &in1);
    destroy_buffer(ctx, &out0);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (module) vkDestroyShaderModule(ctx.device, module, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    return true;
}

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
    VK_FORMAT_R8_SRGB, VK_FORMAT_R8_USCALED, VK_FORMAT_R8G8B8_UNORM,
    VK_FORMAT_B5G6R5_UNORM_PACK16, VK_FORMAT_A2R10G10B10_UNORM_PACK32,
};

bool test_limits_and_features(Ctx& ctx) {
    VkPhysicalDeviceProperties p{};
    vkGetPhysicalDeviceProperties(ctx.phys, &p);
    EXPECT(p.apiVersion >= VK_API_VERSION_1_3, "API 1.3 reported");
    EXPECT(p.limits.maxImageDimension1D == 4096 &&
               p.limits.maxImageDimension2D == 4096 &&
               p.limits.maxImageDimensionCube == 4096 &&
               p.limits.maxImageDimension3D == 256 &&
               p.limits.maxImageArrayLayers == 256 &&
               p.limits.maxSamplerAnisotropy == 8.0f &&
               p.limits.maxSamplerLodBias == 8.0f &&
               p.limits.maxVertexInputAttributes == 16 &&
               p.limits.maxVertexInputBindings == 16 &&
               p.limits.maxVertexInputBindingStride == 2048 &&
               p.limits.maxPerStageDescriptorSamplers == 16 &&
               p.limits.maxDescriptorSetSamplers == 64 &&
               p.limits.maxColorAttachments == 4 &&
               p.limits.maxDrawIndirectCount == 0xFFFFu &&
               p.limits.maxComputeWorkGroupInvocations == 128 &&
               p.limits.lineWidthRange[0] == 1.0f &&
               p.limits.lineWidthRange[1] == 8.0f &&
               p.limits.lineWidthGranularity == 1.0f / 16.0f &&
               p.limits.pointSizeRange[0] == 1.0f &&
               p.limits.pointSizeRange[1] == 64.0f &&
               p.limits.pointSizeGranularity == 1.0f / 16.0f &&
               p.limits.maxViewports == 16 &&
               p.limits.maxFramebufferLayers == 256 &&
               p.limits.maxFragmentDualSrcAttachments == 1 &&
               p.limits.maxPushConstantsSize == 256,
           "documented physical device limits exact");
    EXPECT(p.limits.framebufferColorSampleCounts ==
                   (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
                    VK_SAMPLE_COUNT_8_BIT) &&
               p.limits.framebufferDepthSampleCounts ==
                   (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT |
                    VK_SAMPLE_COUNT_8_BIT) &&
               p.limits.framebufferStencilSampleCounts ==
                   (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT) &&
               p.limits.sampledImageColorSampleCounts ==
                   (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT) &&
               p.limits.storageImageSampleCounts == VK_SAMPLE_COUNT_1_BIT,
           "sample-count limit matrix exact");
    VkPhysicalDeviceFeatures f{};
    vkGetPhysicalDeviceFeatures(ctx.phys, &f);
    EXPECT(f.geometryShader == VK_FALSE && f.tessellationShader == VK_FALSE,
           "geometry/tessellation features remain false");
    EXPECT(f.robustBufferAccess == VK_TRUE && f.shaderInt64 == VK_TRUE &&
               f.shaderStorageImageExtendedFormats == VK_TRUE &&
               f.shaderImageGatherExtended == VK_TRUE &&
               f.shaderResourceMinLod == VK_TRUE &&
               f.imageCubeArray == VK_TRUE &&
               f.occlusionQueryPrecise == VK_TRUE &&
               f.sampleRateShading == VK_TRUE && f.alphaToOne == VK_TRUE &&
               f.wideLines == VK_TRUE &&
               f.depthClamp == VK_TRUE && f.depthBiasClamp == VK_TRUE &&
               f.fillModeNonSolid == VK_TRUE && f.largePoints == VK_TRUE &&
               f.independentBlend == VK_TRUE && f.dualSrcBlend == VK_TRUE &&
               f.logicOp == VK_TRUE && f.multiViewport == VK_TRUE &&
               f.shaderSampledImageArrayDynamicIndexing == VK_TRUE &&
               f.shaderStorageImageArrayDynamicIndexing == VK_TRUE &&
               f.fragmentStoresAndAtomics == VK_TRUE &&
               f.vertexPipelineStoresAndAtomics == VK_TRUE &&
               f.textureCompressionASTC_LDR == VK_TRUE &&
               f.textureCompressionBC == VK_FALSE &&
               f.textureCompressionETC2 == VK_FALSE,
           "implemented core features advertised (ASTC LDR only)");
    VkPhysicalDeviceTextureCompressionASTCHDRFeatures hf{};
    hf.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &hf;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(hf.textureCompressionASTC_HDR == VK_TRUE,
           "ASTC HDR extension feature advertised");
    {
        VkPhysicalDeviceYcbcrImageArraysFeaturesEXT yia{};
        yia.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 yf2{};
        yf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        yf2.pNext = &yia;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &yf2);
        EXPECT(yia.ycbcrImageArrays == VK_TRUE,
               "ycbcrImageArrays feature advertised");
        VkImageFormatProperties yifp{};
        EXPECT(vkGetPhysicalDeviceImageFormatProperties(
                   ctx.phys, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                   VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                   VK_IMAGE_USAGE_SAMPLED_BIT, 0, &yifp) == VK_SUCCESS &&
                   yifp.maxArrayLayers == 256 && yifp.maxMipLevels == 1,
               "YCbCr image format query advertises 256 array layers");
    }
    {
        VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mf{};
        mf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
        mf.mutableDescriptorType = VK_FALSE;
        VkPhysicalDeviceFeatures2 mf2{};
        mf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mf2.pNext = &mf;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &mf2);
        EXPECT(mf.mutableDescriptorType == VK_TRUE,
               "mutable descriptor type feature advertised");
    }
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
        "VK_KHR_buffer_device_address", "VK_KHR_shader_non_semantic_info",
        "VK_EXT_texture_compression_astc_hdr",
        "VK_KHR_descriptor_update_template",
        "VK_EXT_mutable_descriptor_type",
        "VK_EXT_load_store_op_none",
        "VK_EXT_ycbcr_image_arrays",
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
        VkFormatProperties3 p3{};
        p3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
        p2.pNext = &p3;
        vkGetPhysicalDeviceFormatProperties(ctx.phys,
                                            VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,
                                            &p1);
        vkGetPhysicalDeviceFormatProperties2(ctx.phys,
                                             VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK,
                                             &p2);
        EXPECT(p1.linearTilingFeatures == p2.formatProperties.linearTilingFeatures &&
                   p1.optimalTilingFeatures ==
                       p2.formatProperties.optimalTilingFeatures &&
                   p3.linearTilingFeatures == p1.linearTilingFeatures &&
                   p3.optimalTilingFeatures == p1.optimalTilingFeatures &&
                   p3.bufferFeatures == p1.bufferFeatures,
               "FormatProperties2/3 mirror FormatProperties");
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
        EXPECT(div.maxVertexAttribDivisor == 0xFFFFu,
               "divisor properties2 reports Vulkan 1.2 minimum "
               "maxVertexAttribDivisor=65535");
    }
    {
        VkPhysicalDeviceShaderAtomicInt64Features a64{};
        a64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
        VkPhysicalDeviceVulkan12Features v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkanMemoryModelFeatures mm{};
        mm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
        a64.pNext = &v12;
        v12.pNext = &mm;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &a64;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(a64.shaderBufferInt64Atomics == VK_TRUE &&
                   a64.shaderSharedInt64Atomics == VK_TRUE &&
                   v12.shaderBufferInt64Atomics == VK_TRUE &&
                   v12.shaderSharedInt64Atomics == VK_TRUE,
               "Vulkan 1.2 / VK_KHR_shader_atomic_int64 features advertised");
        EXPECT(mm.vulkanMemoryModel == VK_FALSE &&
                   mm.vulkanMemoryModelDeviceScope == VK_FALSE &&
                   mm.vulkanMemoryModelAvailabilityVisibilityChains == VK_FALSE,
               "Vulkan memory model stays unadvertised");
        VkPhysicalDeviceFloatControlsProperties fc{};
        fc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
        VkPhysicalDeviceVulkan12Properties p12{};
        p12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
        fc.pNext = &p12;
        VkPhysicalDeviceDriverProperties drv{};
        drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        p12.pNext = &drv;
        VkPhysicalDeviceProperties2 pp2{};
        pp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        pp2.pNext = &fc;
        vkGetPhysicalDeviceProperties2(ctx.phys, &pp2);
        EXPECT(fc.shaderSignedZeroInfNanPreserveFloat16 == VK_TRUE &&
                   fc.shaderSignedZeroInfNanPreserveFloat32 == VK_TRUE &&
                   p12.shaderSignedZeroInfNanPreserveFloat16 ==
                       fc.shaderSignedZeroInfNanPreserveFloat16 &&
                   p12.shaderSignedZeroInfNanPreserveFloat32 ==
                       fc.shaderSignedZeroInfNanPreserveFloat32 &&
                   p12.framebufferIntegerColorSampleCounts ==
                       VK_SAMPLE_COUNT_1_BIT &&
                   drv.conformanceVersion.major == 0 &&
                   drv.conformanceVersion.minor == 0 &&
                   drv.conformanceVersion.subminor == 0 &&
                   drv.conformanceVersion.patch == 0,
               "Vulkan 1.2 float-controls/driver properties consistent and "
               "no conformance claim");
    }
    return true;
}

bool test_query_consistency_breadth(Ctx& ctx) {
    // Device extension enumeration truncation must write the requested
    // entries and report VK_INCOMPLETE with *pPropertyCount = written count.
    {
        uint32_t total = 0;
        vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &total,
                                             nullptr);
        EXPECT(total > 1, "multiple device extensions enumerated");
        VkExtensionProperties one{};
        std::memset(&one, 0xAB, sizeof one);
        uint32_t count = 1;
        const VkResult r = vkEnumerateDeviceExtensionProperties(
            ctx.phys, nullptr, &count, &one);
        EXPECT(r == VK_INCOMPLETE && count == 1 &&
                   std::strlen(one.extensionName) > 0 && one.specVersion > 0,
               "device extension enumeration truncation is VK_INCOMPLETE");
        EXPECT(vkEnumerateDeviceExtensionProperties(
                   ctx.phys, "VK_LAYER_not_present", &count, nullptr) ==
                   VK_ERROR_LAYER_NOT_PRESENT,
               "named device layer enumeration rejected");
        uint32_t layerCount = 7;
        VkLayerProperties layer{};
        EXPECT(vkEnumerateDeviceLayerProperties(ctx.phys, &layerCount,
                                                &layer) == VK_SUCCESS &&
                   layerCount == 0,
               "device layer enumeration reports zero layers");
        uint32_t api = 0;
        EXPECT(vkEnumerateInstanceVersion(&api) == VK_SUCCESS &&
                   api == VK_API_VERSION_1_3,
               "instance version query reports 1.3");
    }

    // Every known feature struct must be written deterministically even when
    // its feature is unsupported (false), rather than leaking caller bytes.
    {
        VkPhysicalDeviceMaintenance4Features m4{};
        m4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
        m4.maintenance4 = VK_TRUE;  // query must overwrite this
        VkPhysicalDeviceInlineUniformBlockFeatures iub{};
        iub.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
        iub.inlineUniformBlock = VK_TRUE;
        iub.descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE;
        VkPhysicalDevicePrivateDataFeatures pd{};
        pd.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES;
        VkPhysicalDeviceImageRobustnessFeatures ir{};
        ir.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES;
        VkPhysicalDeviceMultiviewFeatures mv{};
        mv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
        VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT tb{};
        tb.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT;
        VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mut{};
        mut.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
        mut.mutableDescriptorType = VK_FALSE;
        m4.pNext = &iub;
        iub.pNext = &pd;
        pd.pNext = &ir;
        ir.pNext = &mv;
        mv.pNext = &tb;
        tb.pNext = &mut;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &m4;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(m4.maintenance4 == VK_TRUE &&
                   iub.inlineUniformBlock == VK_TRUE &&
                   iub.descriptorBindingInlineUniformBlockUpdateAfterBind ==
                       VK_TRUE &&
                   pd.privateData == VK_TRUE &&
                   ir.robustImageAccess == VK_TRUE &&
                   mv.multiview == VK_TRUE &&
                   mv.multiviewGeometryShader == VK_FALSE &&
                   mv.multiviewTessellationShader == VK_FALSE &&
                   tb.texelBufferAlignment == VK_TRUE &&
                   mut.mutableDescriptorType == VK_TRUE,
               "standalone feature structs are deterministic and truthful");
    }

    // Promoted Vulkan 1.2/1.3 feature bits must match standalone structs and
    // advertised extensions (drawIndirectCount, ASTC HDR).
    {
        VkPhysicalDeviceVulkan13Features v13{};
        v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceVulkan12Features v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceTextureCompressionASTCHDRFeatures astc{};
        astc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES;
        v12.pNext = &v13;
        v13.pNext = &astc;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &v12;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
        EXPECT(v12.timelineSemaphore == VK_TRUE &&
                   v12.drawIndirectCount == VK_TRUE &&
                   v12.bufferDeviceAddress == VK_TRUE &&
                   v13.synchronization2 == VK_TRUE &&
                   v13.dynamicRendering == VK_TRUE &&
                   v13.shaderIntegerDotProduct == VK_TRUE &&
                   v13.robustImageAccess == VK_TRUE &&
                   v13.textureCompressionASTC_HDR == VK_TRUE &&
                   astc.textureCompressionASTC_HDR == VK_TRUE &&
                   v12.separateDepthStencilLayouts == VK_TRUE &&
                   v12.hostQueryReset == VK_TRUE &&
                   v13.maintenance4 == VK_TRUE &&
                   v13.privateData == VK_TRUE &&
                   v13.pipelineCreationCacheControl == VK_TRUE &&
                   v13.inlineUniformBlock == VK_TRUE &&
                   v13.descriptorBindingInlineUniformBlockUpdateAfterBind ==
                       VK_TRUE,
               "promoted 1.2/1.3 feature bits match standalone queries");
    }

    // Promoted property structs must mirror the standalone extension
    // properties they aggregate.
    {
        VkPhysicalDeviceDescriptorIndexingProperties di{};
        di.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
        VkPhysicalDeviceFloatControlsProperties fc{};
        fc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
        VkPhysicalDeviceVulkan12Properties v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
        fc.pNext = &di;
        v12.pNext = &fc;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &v12;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        EXPECT(v12.denormBehaviorIndependence ==
                       fc.denormBehaviorIndependence &&
                   v12.roundingModeIndependence ==
                       fc.roundingModeIndependence &&
                   v12.shaderRoundingModeRTEFloat16 ==
                       fc.shaderRoundingModeRTEFloat16 &&
                   v12.shaderRoundingModeRTEFloat32 ==
                       fc.shaderRoundingModeRTEFloat32 &&
                   v12.shaderDenormPreserveFloat16 ==
                       fc.shaderDenormPreserveFloat16 &&
                   v12.shaderDenormPreserveFloat32 ==
                       fc.shaderDenormPreserveFloat32 &&
                   v12.maxUpdateAfterBindDescriptorsInAllPools ==
                       di.maxUpdateAfterBindDescriptorsInAllPools &&
                   v12.maxPerStageDescriptorUpdateAfterBindStorageBuffers ==
                       di.maxPerStageDescriptorUpdateAfterBindStorageBuffers &&
                   v12.maxDescriptorSetUpdateAfterBindSampledImages ==
                       di.maxDescriptorSetUpdateAfterBindSampledImages &&
                   v12.maxPerStageUpdateAfterBindResources ==
                       di.maxPerStageUpdateAfterBindResources,
               "Vulkan12Properties mirrors float-controls and descriptor-indexing properties");
        VkPhysicalDeviceInlineUniformBlockProperties iubp{};
        iubp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES;
        VkPhysicalDeviceMaintenance4Properties m4p{};
        m4p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES;
        VkPhysicalDeviceTexelBufferAlignmentProperties tbp{};
        tbp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES;
        VkPhysicalDeviceVulkan13Properties v13p{};
        v13p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        tbp.pNext = &m4p;
        m4p.pNext = &iubp;
        v13p.pNext = &tbp;
        p2.pNext = &v13p;
        vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
        EXPECT(v13p.storageTexelBufferOffsetAlignmentBytes == 16 &&
                   v13p.storageTexelBufferOffsetSingleTexelAlignment ==
                       VK_TRUE &&
                   v13p.uniformTexelBufferOffsetAlignmentBytes == 16 &&
                   v13p.uniformTexelBufferOffsetSingleTexelAlignment ==
                       VK_TRUE &&
                   v13p.storageTexelBufferOffsetAlignmentBytes ==
                       tbp.storageTexelBufferOffsetAlignmentBytes &&
                   v13p.storageTexelBufferOffsetSingleTexelAlignment ==
                       tbp.storageTexelBufferOffsetSingleTexelAlignment &&
                   v13p.uniformTexelBufferOffsetAlignmentBytes ==
                       tbp.uniformTexelBufferOffsetAlignmentBytes &&
                   v13p.uniformTexelBufferOffsetSingleTexelAlignment ==
                       tbp.uniformTexelBufferOffsetSingleTexelAlignment &&
                   v13p.maxBufferSize == m4p.maxBufferSize &&
                   v13p.maxInlineUniformBlockSize ==
                       iubp.maxInlineUniformBlockSize &&
                   v13p.maxPerStageDescriptorInlineUniformBlocks ==
                       iubp.maxPerStageDescriptorInlineUniformBlocks &&
                   v13p.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks ==
                       iubp.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks &&
                   v13p.maxDescriptorSetInlineUniformBlocks ==
                       iubp.maxDescriptorSetInlineUniformBlocks &&
                   v13p.maxDescriptorSetUpdateAfterBindInlineUniformBlocks ==
                       iubp.maxDescriptorSetUpdateAfterBindInlineUniformBlocks &&
                   iubp.maxInlineUniformBlockSize >= 256 &&
                   iubp.maxPerStageDescriptorInlineUniformBlocks >= 4 &&
                   iubp.maxDescriptorSetInlineUniformBlocks >= 4 &&
                   v13p.maxInlineUniformTotalSize >= 256,
               "Vulkan13Properties mirrors texel-buffer-alignment, inline "
               "uniform block and maintenance4 properties");
    }

    // Device creation accepts populated promoted feature chains whose only
    // true bits are the advertised/implemented features, matching CTS.
    {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        auto create_with = [&](VkPhysicalDeviceFeatures2* f2,
                               VkDevice* out, bool enable_imageless_ext) {
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.pNext = f2;
            const char* ext_name = "VK_KHR_imageless_framebuffer";
            if (enable_imageless_ext) {
                dci.enabledExtensionCount = 1;
                dci.ppEnabledExtensionNames = &ext_name;
            }
            return vkCreateDevice(ctx.phys, &dci, nullptr, out);
        };
        // Vulkan 1.1 promoted extension structs (all unsupported bits false).
        {
            VkPhysicalDeviceShaderDrawParametersFeatures sdp{};
            sdp.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES;
            VkPhysicalDeviceSamplerYcbcrConversionFeatures ycbcr{};
            ycbcr.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
            VkPhysicalDeviceProtectedMemoryFeatures pm{};
            pm.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES;
            VkPhysicalDeviceVariablePointersFeatures vp{};
            vp.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES;
            VkPhysicalDeviceMultiviewFeatures mv{};
            mv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
            VkPhysicalDevice16BitStorageFeatures b16{};
            b16.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
            VkPhysicalDeviceVulkan11Features v11{};
            v11.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
            b16.pNext = &mv;
            mv.pNext = &vp;
            vp.pNext = &pm;
            pm.pNext = &ycbcr;
            ycbcr.pNext = &sdp;
            sdp.pNext = &v11;
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &b16;
            vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(create_with(&f2, &d, false) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   "promoted Vulkan 1.1 feature chain accepted");
            if (d) vkDestroyDevice(d, nullptr);
        }
        // Vulkan 1.2 promoted extension structs.
        {
            VkPhysicalDeviceBufferDeviceAddressFeatures bda{};
            bda.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
            VkPhysicalDeviceTimelineSemaphoreFeatures ts{};
            ts.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
            VkPhysicalDeviceHostQueryResetFeatures hqr{};
            hqr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
            VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures sds{};
            sds.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES;
            VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures sset{};
            sset.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
            VkPhysicalDeviceUniformBufferStandardLayoutFeatures ubsl{};
            ubsl.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES;
            VkPhysicalDeviceImagelessFramebufferFeatures ifb{};
            ifb.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES;
            VkPhysicalDeviceVulkanMemoryModelFeatures vmm{};
            vmm.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
            VkPhysicalDeviceScalarBlockLayoutFeatures sbl{};
            sbl.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES;
            VkPhysicalDeviceDescriptorIndexingFeatures di{};
            di.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
            VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
            f16i8.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
            VkPhysicalDeviceShaderAtomicInt64Features ai64{};
            ai64.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
            VkPhysicalDevice8BitStorageFeatures b8{};
            b8.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
            VkPhysicalDeviceVulkan12Features v12{};
            v12.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            b8.pNext = &ai64;
            ai64.pNext = &f16i8;
            f16i8.pNext = &di;
            di.pNext = &sbl;
            sbl.pNext = &vmm;
            vmm.pNext = &ifb;
            ifb.pNext = &ubsl;
            ubsl.pNext = &sset;
            sset.pNext = &sds;
            sds.pNext = &hqr;
            hqr.pNext = &ts;
            ts.pNext = &bda;
            bda.pNext = &v12;
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &b8;
            vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(create_with(&f2, &d, true) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   "promoted Vulkan 1.2 feature chain accepted");
            if (d) vkDestroyDevice(d, nullptr);
        }
        // Vulkan 1.3 promoted extension structs.
        {
            VkPhysicalDeviceMaintenance4Features m4{};
            m4.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
            VkPhysicalDeviceShaderIntegerDotProductFeatures dot{};
            dot.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
            VkPhysicalDeviceDynamicRenderingFeatures dr{};
            dr.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
            VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures ziw{};
            ziw.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES;
            VkPhysicalDeviceTextureCompressionASTCHDRFeatures astc{};
            astc.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES;
            VkPhysicalDeviceSynchronization2Features s2{};
            s2.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
            VkPhysicalDeviceSubgroupSizeControlFeatures ssc{};
            ssc.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
            VkPhysicalDeviceShaderTerminateInvocationFeatures term{};
            term.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES;
            VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures demote{};
            demote.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES;
            VkPhysicalDevicePrivateDataFeatures pd{};
            pd.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES;
            VkPhysicalDevicePipelineCreationCacheControlFeatures pccc{};
            pccc.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES;
            VkPhysicalDeviceImageRobustnessFeatures ir{};
            ir.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES;
            VkPhysicalDeviceInlineUniformBlockFeatures iub{};
            iub.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
            VkPhysicalDeviceVulkan13Features v13{};
            v13.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
            term.pNext = &demote;
            demote.pNext = &pd;
            pd.pNext = &pccc;
            pccc.pNext = &s2;
            s2.pNext = &ziw;
            ziw.pNext = &ir;
            ir.pNext = &ssc;
            ssc.pNext = &iub;
            iub.pNext = &astc;
            astc.pNext = &dr;
            dr.pNext = &dot;
            dot.pNext = &m4;
            m4.pNext = &v13;
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &term;
            vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(create_with(&f2, &d, false) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   "promoted Vulkan 1.3 feature chain accepted");
            if (d) vkDestroyDevice(d, nullptr);
        }
    }
    // VK_EXT_image_robustness extension/feature contract shared by RefBackend
    // and RTL: extension advertised once at spec 1, robustImageAccess true,
    // direct/nested feature enable accepted with the extension or core 1.3,
    // extension-only devices accepted, and non-boolean values rejected.
    {
        uint32_t ext_count = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr,
                                                      &ext_count, nullptr));
        std::vector<VkExtensionProperties> exts(ext_count);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr,
                                                      &ext_count,
                                                      exts.data()));
        bool found = false;
        bool spec1 = false;
        uint32_t matches = 0;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_image_robustness") == 0) {
                found = true;
                spec1 = e.specVersion == 1;
                ++matches;
            }
        }
        EXPECT(found && spec1 && matches == 1,
               "VK_EXT_image_robustness advertised once at spec version 1");
        VkPhysicalDeviceImageRobustnessFeaturesEXT qir{};
        qir.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 qf2{};
        qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        qf2.pNext = &qir;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
        EXPECT(qir.robustImageAccess == VK_TRUE,
               "VK_EXT_image_robustness feature queried true");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceImageRobustnessFeaturesEXT irf{};
        irf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
        irf.robustImageAccess = VK_TRUE;
        const char* ir_ext[] = {"VK_EXT_image_robustness"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 nf2{};
            nf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            nf2.pNext = &irf;
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = 1;
            dci.ppEnabledExtensionNames = ir_ext;
            dci.pNext = nested ? static_cast<void*>(&nf2)
                               : static_cast<void*>(&irf);
            VkDevice d = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDevice(ctx.phys, &dci, nullptr, &d));
            EXPECT(d != VK_NULL_HANDLE,
                   nested ? "nested VK_EXT_image_robustness feature accepted"
                          : "direct VK_EXT_image_robustness feature accepted");
            if (d) vkDestroyDevice(d, nullptr);
        }
        irf.robustImageAccess = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 nf2{};
            nf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            nf2.pNext = &irf;
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = 1;
            dci.ppEnabledExtensionNames = ir_ext;
            dci.pNext = nested ? static_cast<void*>(&nf2)
                               : static_cast<void*>(&irf);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean robustImageAccess rejected"
                          : "direct non-boolean robustImageAccess rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = ir_ext;
        VkDevice nofeat = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDevice(ctx.phys, &dci, nullptr, &nofeat));
        EXPECT(nofeat != VK_NULL_HANDLE,
               "VK_EXT_image_robustness extension-only device created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }
    return true;
}

bool test_shader_module_identifier(Ctx& ctx) {
    // VK_EXT_shader_module_identifier contract shared by RefBackend and RTL:
    // extension/feature/properties queries, deterministic module/create-info
    // identifier equality, distinct shaders producing distinct identifiers,
    // invalid inputs rejected loudly, and identifier-only pipeline creation
    // reporting VK_PIPELINE_COMPILE_REQUIRED (no serialized pipeline cache
    // or cache-hit claim).
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false;
    bool spec1 = false;
    uint32_t matches = 0;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_EXT_shader_module_identifier") == 0) {
            found = true;
            spec1 = e.specVersion == 1;
            ++matches;
        }
    }
    EXPECT(found && spec1 && matches == 1,
           "VK_EXT_shader_module_identifier advertised once at spec version 1");

    VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
    EXPECT(feat.shaderModuleIdentifier == VK_TRUE,
           "VK_EXT_shader_module_identifier feature queried true");

    VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT props{};
    props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 qp2{};
    qp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    qp2.pNext = &props;
    vkGetPhysicalDeviceProperties2(ctx.phys, &qp2);
    VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT props_b{};
    props_b.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 qp2_b{};
    qp2_b.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    qp2_b.pNext = &props_b;
    vkGetPhysicalDeviceProperties2(ctx.phys, &qp2_b);
    bool uuid_nonzero = false;
    for (uint32_t i = 0; i < VK_UUID_SIZE; ++i)
        if (props.shaderModuleIdentifierAlgorithmUUID[i] != 0)
            uuid_nonzero = true;
    EXPECT(uuid_nonzero &&
               std::memcmp(props.shaderModuleIdentifierAlgorithmUUID,
                           props_b.shaderModuleIdentifierAlgorithmUUID,
                           VK_UUID_SIZE) == 0,
           "shader module identifier algorithm UUID non-zero and "
           "deterministic");

    auto make_spirv = [](uint32_t local_x) {
        std::vector<uint32_t> w;
        auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
            w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 |
                        op);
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
    const std::vector<uint32_t> spv_a = make_spirv(1);
    const std::vector<uint32_t> spv_b = make_spirv(2);
    VkShaderModuleCreateInfo smi_a{};
    smi_a.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi_a.codeSize = spv_a.size() * sizeof(uint32_t);
    smi_a.pCode = spv_a.data();
    VkShaderModuleCreateInfo smi_b = smi_a;
    smi_b.codeSize = spv_b.size() * sizeof(uint32_t);
    smi_b.pCode = spv_b.data();
    VkShaderModule mod_a = VK_NULL_HANDLE;
    VkShaderModule mod_b = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi_a, nullptr, &mod_a));
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi_b, nullptr, &mod_b));

    VkShaderModuleIdentifierEXT id_a{};
    id_a.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
    VkShaderModuleIdentifierEXT id_a_repeat{};
    id_a_repeat.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
    VkShaderModuleIdentifierEXT cid_a{};
    cid_a.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
    VkShaderModuleIdentifierEXT id_b{};
    id_b.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
    VkShaderModuleIdentifierEXT cid_b{};
    cid_b.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
    vkGetShaderModuleIdentifierEXT(ctx.device, mod_a, &id_a);
    vkGetShaderModuleIdentifierEXT(ctx.device, mod_a, &id_a_repeat);
    vkGetShaderModuleCreateInfoIdentifierEXT(ctx.device, &smi_a, &cid_a);
    vkGetShaderModuleIdentifierEXT(ctx.device, mod_b, &id_b);
    vkGetShaderModuleCreateInfoIdentifierEXT(ctx.device, &smi_b, &cid_b);
    EXPECT(id_a.identifierSize > 0 &&
               id_a.identifierSize <=
                   VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT,
           "shader module identifier size in range");
    EXPECT(id_a.identifierSize == cid_a.identifierSize &&
               std::memcmp(id_a.identifier, cid_a.identifier,
                           id_a.identifierSize) == 0,
           "module and create-info identifier paths agree");
    EXPECT(id_a.identifierSize == id_a_repeat.identifierSize &&
               std::memcmp(id_a.identifier, id_a_repeat.identifier,
                           id_a.identifierSize) == 0,
           "repeated identifier query is deterministic");
    EXPECT(id_b.identifierSize == cid_b.identifierSize &&
               std::memcmp(id_b.identifier, cid_b.identifier,
                           id_b.identifierSize) == 0,
           "second module/create-info identifier paths agree");
    EXPECT(id_a.identifierSize != id_b.identifierSize ||
               std::memcmp(id_a.identifier, id_b.identifier,
                           id_a.identifierSize) != 0,
           "different shaders yield different identifiers");

    // Invalid/null query inputs are rejected without producing an identifier.
    VkShaderModuleIdentifierEXT bad{};
    bad.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
    vkGetShaderModuleIdentifierEXT(ctx.device, VK_NULL_HANDLE, &bad);
    EXPECT(bad.identifierSize == 0,
           "null shader module identifier query rejected");
    vkGetShaderModuleIdentifierEXT(ctx.device, mod_a, nullptr);
    VkShaderModuleCreateInfo bad_smi = smi_a;
    bad_smi.codeSize = 6;
    vkGetShaderModuleCreateInfoIdentifierEXT(ctx.device, &bad_smi, &bad);
    EXPECT(bad.identifierSize == 0,
           "unaligned create-info codeSize identifier query rejected");
    bad_smi = smi_a;
    bad_smi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    vkGetShaderModuleCreateInfoIdentifierEXT(ctx.device, &bad_smi, &bad);
    EXPECT(bad.identifierSize == 0,
           "bad create-info sType identifier query rejected");
    VkShaderModuleIdentifierEXT null_ci{};
    null_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
    vkGetShaderModuleCreateInfoIdentifierEXT(ctx.device, nullptr, &null_ci);
    EXPECT(null_ci.identifierSize == 0,
           "null create-info identifier query rejected");

    // Identifier-only compute pipeline: no SPIR-V exists in this process for
    // the pipeline cache, so FAIL_ON_PIPELINE_COMPILE_REQUIRED honestly
    // returns VK_PIPELINE_COMPILE_REQUIRED; absence of the flag is rejected.
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkPipelineShaderStageModuleIdentifierCreateInfoEXT sid{};
    sid.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT;
    sid.identifierSize = id_a.identifierSize;
    sid.pIdentifier = id_a.identifier;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.flags =
        VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    cpi.stage.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = VK_NULL_HANDLE;
    cpi.stage.pName = "main";
    cpi.stage.pNext = &sid;
    cpi.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    EXPECT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                    nullptr, &pipe) ==
                   VK_PIPELINE_COMPILE_REQUIRED_EXT &&
               pipe == VK_NULL_HANDLE,
           "identifier pipeline returns compile required without object");
    cpi.flags = 0;
    pipe = VK_NULL_HANDLE;
    EXPECT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                    nullptr, &pipe) ==
                   VK_ERROR_INITIALIZATION_FAILED &&
               pipe == VK_NULL_HANDLE,
           "identifier pipeline without compile-required flag rejected");
    // Specialization info is permitted alongside a stage identifier.
    VkSpecializationMapEntry sme{0u, 0u, 4u};
    uint32_t sdata = 1;
    VkSpecializationInfo spec{1u, &sme, sizeof sdata, &sdata};
    cpi.flags =
        VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    cpi.stage.pSpecializationInfo = &spec;
    pipe = VK_NULL_HANDLE;
    EXPECT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                    nullptr, &pipe) ==
                   VK_PIPELINE_COMPILE_REQUIRED &&
               pipe == VK_NULL_HANDLE,
           "identifier pipeline accepts specialization info and still "
           "returns compile required");

    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (mod_a) vkDestroyShaderModule(ctx.device, mod_a, nullptr);
    if (mod_b) vkDestroyShaderModule(ctx.device, mod_b, nullptr);
    std::printf("conformance: VK_EXT_shader_module_identifier query and "
                "compile-required contract verified\n");
    return true;
}

bool test_pipeline_properties(Ctx& ctx) {
    // VK_EXT_pipeline_properties contract shared by RefBackend and RTL:
    // spec 1 advertisement and feature query, deterministic per-pipeline
    // 16-byte identifier, distinct identifiers for distinct pipeline objects
    // (including identical create infos), and loud validation of input/output
    // structure chains with output untouched on failure.  Per the registry
    // VUIDs, pPipelineProperties is a required output pointer (NULL is not a
    // validation-only query mode) and VkPipelinePropertiesIdentifierEXT has
    // pNext == NULL.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false;
    bool spec1 = false;
    uint32_t matches = 0;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName, "VK_EXT_pipeline_properties") == 0) {
            found = true;
            spec1 = e.specVersion == 1;
            ++matches;
        }
    }
    EXPECT(found && spec1 && matches == 1,
           "VK_EXT_pipeline_properties advertised once at spec version 1");

    VkPhysicalDevicePipelinePropertiesFeaturesEXT feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.pipelinePropertiesIdentifier == VK_TRUE,
           "VK_EXT_pipeline_properties feature queried true");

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
    auto make_module = [&](VkDevice dev, const std::vector<uint32_t>& spv) {
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv.size() * sizeof(uint32_t);
        smi.pCode = spv.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        EXPECT(vkCreateShaderModule(dev, &smi, nullptr, &mod) == VK_SUCCESS &&
                   mod != VK_NULL_HANDLE,
               "pipeline-properties shader module created");
        return mod;
    };
    auto make_pipeline = [&](VkDevice dev, VkShaderModule mod,
                             VkPipelineLayout layout) {
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        EXPECT(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr,
                                        &pipe) == VK_SUCCESS &&
                   pipe != VK_NULL_HANDLE,
               "pipeline-properties compute pipeline created");
        return pipe;
    };

    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkShaderModule mod_a =
        make_module(ctx.device, make_spirv(1));
    VkShaderModule mod_b =
        make_module(ctx.device, make_spirv(2));
    VkPipeline pipe_a = make_pipeline(ctx.device, mod_a, layout);
    VkPipeline pipe_a_repeat = make_pipeline(ctx.device, mod_a, layout);
    VkPipeline pipe_b = make_pipeline(ctx.device, mod_b, layout);

    VkPipelineInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_EXT;
    info.pipeline = pipe_a;
    auto make_out = []() {
        VkPipelinePropertiesIdentifierEXT out{};
        out.sType =
            VK_STRUCTURE_TYPE_PIPELINE_PROPERTIES_IDENTIFIER_EXT;
        return out;
    };
    auto unchanged = [](const VkPipelinePropertiesIdentifierEXT& out) {
        for (uint32_t i = 0; i < VK_UUID_SIZE; ++i)
            if (out.pipelineIdentifier[i] != 0xA5u) return false;
        return true;
    };
    auto sentinel_out = [&]() {
        VkPipelinePropertiesIdentifierEXT out = make_out();
        std::memset(out.pipelineIdentifier, 0xA5, sizeof out.pipelineIdentifier);
        return out;
    };
    auto query = [&](VkDevice dev, const VkPipelineInfoEXT* pinfo,
                     VkPipelinePropertiesIdentifierEXT* out) {
        return vkGetPipelinePropertiesEXT(
            dev, pinfo, reinterpret_cast<VkBaseOutStructure*>(out));
    };

    VkPipelinePropertiesIdentifierEXT id_a = sentinel_out();
    EXPECT(query(ctx.device, &info, &id_a) == VK_SUCCESS,
           "valid pipeline property query succeeds");
    bool nonzero = false;
    for (uint32_t i = 0; i < VK_UUID_SIZE; ++i)
        if (id_a.pipelineIdentifier[i] != 0) nonzero = true;
    EXPECT(nonzero, "pipeline identifier is populated");
    VkPipelinePropertiesIdentifierEXT id_a_repeat = sentinel_out();
    EXPECT(query(ctx.device, &info, &id_a_repeat) == VK_SUCCESS &&
               std::memcmp(id_a.pipelineIdentifier,
                           id_a_repeat.pipelineIdentifier, VK_UUID_SIZE) == 0,
           "repeated pipeline identifier query is deterministic");
    info.pipeline = pipe_a_repeat;
    VkPipelinePropertiesIdentifierEXT id_a2 = sentinel_out();
    EXPECT(query(ctx.device, &info, &id_a2) == VK_SUCCESS &&
               std::memcmp(id_a.pipelineIdentifier,
                           id_a2.pipelineIdentifier, VK_UUID_SIZE) != 0,
           "identical create-info pipeline objects have distinct "
           "identifiers");
    info.pipeline = pipe_b;
    VkPipelinePropertiesIdentifierEXT id_b = sentinel_out();
    EXPECT(query(ctx.device, &info, &id_b) == VK_SUCCESS &&
               std::memcmp(id_a.pipelineIdentifier,
                           id_b.pipelineIdentifier, VK_UUID_SIZE) != 0,
           "different shader pipeline has a distinct identifier");
    info.pipeline = pipe_a;

    // Invalid input and output chain forms must fail without writing output.
    {
        VkPipelinePropertiesIdentifierEXT out = sentinel_out();
        VkPipelineInfoEXT bad_info = info;
        bad_info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        EXPECT(query(ctx.device, &bad_info, &out) != VK_SUCCESS &&
                   unchanged(out),
               "bad input sType rejected without output write");
        VkBaseInStructure dummy{};
        dummy.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_EXT;
        bad_info = info;
        bad_info.pNext = &dummy;
        out = sentinel_out();
        EXPECT(query(ctx.device, &bad_info, &out) != VK_SUCCESS &&
                   unchanged(out),
               "non-null pipeline info pNext rejected without output write");
        out = sentinel_out();
        EXPECT(query(ctx.device, nullptr, &out) != VK_SUCCESS &&
                   unchanged(out),
               "null pipeline info rejected without output write");
        out = sentinel_out();
        EXPECT(vkGetPipelinePropertiesEXT(ctx.device, &info, nullptr) !=
                   VK_SUCCESS,
               "null output rejected (not a validation-only query)");
        out = sentinel_out();
        out.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_EXT;
        EXPECT(query(ctx.device, &info, &out) != VK_SUCCESS &&
                   out.pipelineIdentifier[0] == 0xA5u &&
                   out.pipelineIdentifier[VK_UUID_SIZE - 1] == 0xA5u,
               "bad output sType rejected without output write");
        VkPipelinePropertiesIdentifierEXT duplicate = make_out();
        out = sentinel_out();
        out.pNext = &duplicate;
        EXPECT(query(ctx.device, &info, &out) != VK_SUCCESS &&
                   unchanged(out),
               "duplicate identifier in output pNext rejected");
        VkBaseOutStructure unknown{};
        unknown.sType = static_cast<VkStructureType>(0x7fff0101);
        out = sentinel_out();
        out.pNext = &unknown;
        EXPECT(query(ctx.device, &info, &out) != VK_SUCCESS &&
                   unchanged(out),
               "unknown output pNext structure rejected");
        bad_info = info;
        bad_info.pipeline = VK_NULL_HANDLE;
        out = sentinel_out();
        EXPECT(query(ctx.device, &bad_info, &out) != VK_SUCCESS &&
                   unchanged(out),
               "null pipeline handle rejected without output write");
        bad_info.pipeline = reinterpret_cast<VkPipeline>(mod_a);
        out = sentinel_out();
        EXPECT(query(ctx.device, &bad_info, &out) != VK_SUCCESS &&
                   unchanged(out),
               "non-pipeline handle rejected without output write");
    }

    if (pipe_b) vkDestroyPipeline(ctx.device, pipe_b, nullptr);
    if (pipe_a_repeat) vkDestroyPipeline(ctx.device, pipe_a_repeat, nullptr);
    if (pipe_a) vkDestroyPipeline(ctx.device, pipe_a, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (mod_b) vkDestroyShaderModule(ctx.device, mod_b, nullptr);
    if (mod_a) vkDestroyShaderModule(ctx.device, mod_a, nullptr);
    std::printf("conformance: VK_EXT_pipeline_properties contract verified\n");
    return true;
}

bool test_maintenance5(Ctx& ctx, std::vector<uint32_t>* dump) {
    const int failures_before = g_failures;
    // VK_KHR_maintenance5 shared RefBackend/RTL contract: metadata, feature and
    // truthful properties, dynamic rendering granularity, device/image
    // subresource layout queries, buffer usage flags2 subset creation and
    // index-buffer2 command resolution/recording.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t m5_count = 0;
    uint32_t m5_version = 0;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName, "VK_KHR_maintenance5") == 0) {
            ++m5_count;
            m5_version = e.specVersion;
        }
    }
    EXPECT(m5_count == 1 && m5_version == 1,
           "VK_KHR_maintenance5 advertised once at spec version 1");
    dump_word(dump, m5_count);
    dump_word(dump, m5_version);

    VkPhysicalDeviceMaintenance5FeaturesKHR feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.maintenance5 == VK_TRUE,
           "maintenance5 feature queried true");
    dump_word(dump, feat.maintenance5);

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
           "maintenance5 properties report truthful sample/line/point "
           "capabilities");
    dump_word(dump, props.earlyFragmentMultisampleCoverageAfterSampleCounting);
    dump_word(dump, props.earlyFragmentSampleMaskTestBeforeSampleCounting);
    dump_word(dump, props.depthStencilSwizzleOneSupport);
    dump_word(dump, props.polygonModePointSize);
    dump_word(dump,
              props.nonStrictSinglePixelWideLinesUseParallelogram);
    dump_word(dump, props.nonStrictWideLinesUseParallelogram);

    for (const char* cmd : {"vkCmdBindIndexBuffer2KHR",
                            "vkGetRenderingAreaGranularityKHR",
                            "vkGetDeviceImageSubresourceLayoutKHR",
                            "vkGetImageSubresourceLayout2KHR"}) {
        const bool ok = vkGetDeviceProcAddr(ctx.device, cmd) != nullptr;
        EXPECT(ok, (std::string("maintenance5 entry point resolves: ") +
                    cmd).c_str());
        dump_word(dump, ok ? 1u : 0u);
    }

    VkRenderingAreaInfoKHR rai{};
    rai.sType = VK_STRUCTURE_TYPE_RENDERING_AREA_INFO_KHR;
    rai.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
    VkExtent2D gran{99, 99};
    vkGetRenderingAreaGranularityKHR(ctx.device, &rai, &gran);
    EXPECT(gran.width == 1 && gran.height == 1,
           "dynamic rendering area granularity is 1x1");
    dump_word(dump, gran.width);
    dump_word(dump, gran.height);

    // Device/image layout query parity and legacy layout2 parity.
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
        VkResult cr = vkCreateImage(ctx.device, &ii, nullptr, &img);
        EXPECT(cr == VK_SUCCESS && img != VK_NULL_HANDLE,
               "maintenance5 layout image created");
        if (cr == VK_SUCCESS && img) {
            VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 1, 1};
            VkSubresourceLayout legacy{};
            vkGetImageSubresourceLayout(ctx.device, img, &sub, &legacy);
            VkImageSubresource2KHR sub2{};
            sub2.sType = VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2_KHR;
            sub2.imageSubresource = sub;
            VkSubresourceLayout2KHR dev_layout{};
            dev_layout.sType =
                VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_KHR;
            VkDeviceImageSubresourceInfoKHR info{};
            info.sType =
                VK_STRUCTURE_TYPE_DEVICE_IMAGE_SUBRESOURCE_INFO_KHR;
            info.pCreateInfo = &ii;
            info.pSubresource = &sub2;
            vkGetDeviceImageSubresourceLayoutKHR(ctx.device, &info,
                                                 &dev_layout);
            VkSubresourceLayout2KHR img_layout{};
            img_layout.sType =
                VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_KHR;
            vkGetImageSubresourceLayout2KHR(ctx.device, img, &sub2,
                                            &img_layout);
            const bool dev_match =
                dev_layout.subresourceLayout.offset == legacy.offset &&
                dev_layout.subresourceLayout.size == legacy.size &&
                dev_layout.subresourceLayout.rowPitch == legacy.rowPitch &&
                dev_layout.subresourceLayout.arrayPitch ==
                    legacy.arrayPitch &&
                dev_layout.subresourceLayout.depthPitch ==
                    legacy.depthPitch;
            const bool img_match =
                img_layout.subresourceLayout.offset == legacy.offset &&
                img_layout.subresourceLayout.size == legacy.size &&
                img_layout.subresourceLayout.rowPitch == legacy.rowPitch &&
                img_layout.subresourceLayout.arrayPitch ==
                    legacy.arrayPitch &&
                img_layout.subresourceLayout.depthPitch ==
                    legacy.depthPitch;
            EXPECT(dev_match,
                   "device image subresource layout matches legacy layout");
            EXPECT(img_match,
                   "image subresource layout2 KHR matches legacy layout");
            dump_word(dump, dev_match ? 1u : 0u);
            dump_word(dump, img_match ? 1u : 0u);
            dump->push_back(
                static_cast<uint32_t>(legacy.rowPitch));
            dump->push_back(static_cast<uint32_t>(legacy.size));
            vkDestroyImage(ctx.device, img, nullptr);
        }
    }

    // VkBufferUsageFlags2CreateInfoKHR buffer creation and buffer-view subset.
    {
        VkBufferUsageFlags2CreateInfoKHR u2{};
        u2.sType =
            VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
        u2.usage =
            VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT_KHR |
            VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT_KHR |
            VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT_KHR;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.pNext = &u2;
        bi.size = 256;
        bi.usage = 0;  // ignored when usage2 structure is present
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        VkResult br = vkCreateBuffer(ctx.device, &bi, nullptr, &buf);
        EXPECT(br == VK_SUCCESS && buf != VK_NULL_HANDLE,
               "buffer created with VkBufferUsageFlags2CreateInfoKHR");
        if (br == VK_SUCCESS && buf) {
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(ctx.device, buf, &req);
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = 0;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            VkResult mr = vkAllocateMemory(ctx.device, &ai, nullptr, &mem);
            EXPECT(mr == VK_SUCCESS &&
                       vkBindBufferMemory(ctx.device, buf, mem, 0) ==
                           VK_SUCCESS,
                   "usage2 buffer memory bound");
            VkBufferUsageFlags2CreateInfoKHR view_u2{};
            view_u2.sType =
                VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR;
            view_u2.usage = VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT_KHR;
            VkBufferViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
            vi.pNext = &view_u2;
            vi.buffer = buf;
            vi.format = VK_FORMAT_R32_SFLOAT;
            vi.offset = 0;
            vi.range = 64;
            VkBufferView view = VK_NULL_HANDLE;
            VkResult vr =
                vkCreateBufferView(ctx.device, &vi, nullptr, &view);
            EXPECT(vr == VK_SUCCESS && view != VK_NULL_HANDLE,
                   "buffer view created with usage2 subset");
            dump_word(dump, vr == VK_SUCCESS ? 1u : 0u);
            if (view) vkDestroyBufferView(ctx.device, view, nullptr);
            vkDestroyBuffer(ctx.device, buf, nullptr);
            if (mem) vkFreeMemory(ctx.device, mem, nullptr);
        }
    }

    // vkCmdBindIndexBuffer2KHR recording and range validation shared across
    // both backends (the actual draw execution is covered by host/index
    // matrices; here we verify command recording accepts the bounded range).
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = 64;
        bi.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer ib = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &ib));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, ib, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = 0;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &mem));
        VK_CHECK(vkBindBufferMemory(ctx.device, ib, mem, 0));
        VkCommandBuffer cb2 = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = ctx.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(ctx.device, &cai, &cb2));
        VkCommandBufferBeginInfo bbi{};
        bbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cb2, &bbi));
        vkCmdBindIndexBuffer2KHR(cb2, ib, 2, 30, VK_INDEX_TYPE_UINT16);
        vkCmdBindIndexBuffer2KHR(cb2, ib, 0, VK_WHOLE_SIZE,
                                 VK_INDEX_TYPE_UINT16);
        VK_CHECK(vkEndCommandBuffer(cb2));
        dump_word(dump, 1u);
        vkFreeCommandBuffers(ctx.device, ctx.pool, 1, &cb2);
        vkDestroyBuffer(ctx.device, ib, nullptr);
        vkFreeMemory(ctx.device, mem, nullptr);
    }
    std::printf("conformance: VK_KHR_maintenance5 contract verified\n");
    return g_failures == failures_before;
}

bool test_image_compression_control(Ctx& ctx, std::vector<uint32_t>* dump) {
    // VK_EXT_image_compression_control shared RefBackend/RTL contract: spec
    // version 1 metadata, mandatory feature true, truthful format-query
    // support reporting, and layout2 layout/compression property parity with
    // the legacy layout query for the uncompressed UMA backing.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t matches = 0;
    bool spec1 = false;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_EXT_image_compression_control") == 0) {
            ++matches;
            spec1 = e.specVersion == 1;
        }
    }
    EXPECT(matches == 1 && spec1,
           "VK_EXT_image_compression_control advertised once at spec "
           "version 1");
    VkPhysicalDeviceImageCompressionControlFeaturesEXT feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
    feat.imageCompressionControl = VK_FALSE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.imageCompressionControl == VK_TRUE,
           "VK_EXT_image_compression_control feature queried true");
    if (dump) {
        dump->push_back(matches == 1 && spec1 ? 1u : 0u);
        dump->push_back(feat.imageCompressionControl == VK_TRUE ? 1u : 0u);
    }

    VkImageCompressionControlEXT ctl{};
    ctl.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT;
    ctl.flags = VK_IMAGE_COMPRESSION_DISABLED_EXT;
    VkImageCompressionPropertiesEXT props{};
    props.sType = VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT;
    props.imageCompressionFlags =
        VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
    props.imageCompressionFixedRateFlags =
        VK_IMAGE_COMPRESSION_FIXED_RATE_8BPC_BIT_EXT;
    VkPhysicalDeviceImageFormatInfo2 info{};
    info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
    info.pNext = &ctl;
    info.format = VK_FORMAT_R8G8B8A8_UNORM;
    info.type = VK_IMAGE_TYPE_2D;
    info.tiling = VK_IMAGE_TILING_LINEAR;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VkImageFormatProperties2 ifp2{};
    ifp2.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
    ifp2.pNext = &props;
    const VkResult qr = vkGetPhysicalDeviceImageFormatProperties2(
        ctx.phys, &info, &ifp2);
    EXPECT(qr == VK_SUCCESS &&
               props.imageCompressionFlags ==
                   VK_IMAGE_COMPRESSION_DEFAULT_EXT &&
               props.imageCompressionFixedRateFlags ==
                   VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT,
           "format query reports no fixed-rate compression support");
    if (dump) {
        dump->push_back(qr == VK_SUCCESS ? 1u : 0u);
        dump->push_back(static_cast<uint32_t>(props.imageCompressionFlags));
        dump->push_back(
            static_cast<uint32_t>(props.imageCompressionFixedRateFlags));
    }

    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.pNext = &ctl;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {8, 8, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage img = VK_NULL_HANDLE;
    const VkResult cr = vkCreateImage(ctx.device, &ii, nullptr, &img);
    EXPECT(cr == VK_SUCCESS && img != VK_NULL_HANDLE,
           "compression-control image created");
    if (dump) dump->push_back(cr == VK_SUCCESS ? 1u : 0u);
    if (cr == VK_SUCCESS && img) {
        VkImageSubresource sr{};
        sr.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        VkSubresourceLayout legacy{};
        vkGetImageSubresourceLayout(ctx.device, img, &sr, &legacy);
        VkImageSubresource2EXT sr2{};
        sr2.sType = VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2_EXT;
        sr2.imageSubresource = sr;
        props.imageCompressionFlags = VK_IMAGE_COMPRESSION_DEFAULT_EXT;
        props.imageCompressionFixedRateFlags =
            VK_IMAGE_COMPRESSION_FIXED_RATE_4BPC_BIT_EXT;
        VkSubresourceLayout2EXT layout2{};
        layout2.sType = VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2_EXT;
        layout2.pNext = &props;
        vkGetImageSubresourceLayout2EXT(ctx.device, img, &sr2, &layout2);
        const bool layout_match =
            layout2.subresourceLayout.offset == legacy.offset &&
            layout2.subresourceLayout.size == legacy.size &&
            layout2.subresourceLayout.rowPitch == legacy.rowPitch &&
            layout2.subresourceLayout.arrayPitch == legacy.arrayPitch &&
            layout2.subresourceLayout.depthPitch == legacy.depthPitch;
        EXPECT(layout_match,
               "layout2 layout fields match vkGetImageSubresourceLayout");
        EXPECT(props.imageCompressionFlags ==
                       VK_IMAGE_COMPRESSION_DISABLED_EXT &&
                   props.imageCompressionFixedRateFlags ==
                       VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT,
               "layout2 truthfully reports uncompressed DISABLED/NONE");
        if (dump) {
            dump_word(dump, layout_match ? 1u : 0u);
            dump->push_back(static_cast<uint32_t>(
                layout2.subresourceLayout.rowPitch));
            dump->push_back(
                static_cast<uint32_t>(props.imageCompressionFlags));
            dump->push_back(static_cast<uint32_t>(
                props.imageCompressionFixedRateFlags));
        }
        // Explicit NONE is accepted (no fixed-rate use requested).
        VkImageCompressionFixedRateFlagsEXT none_rate =
            VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
        ctl.flags = VK_IMAGE_COMPRESSION_FIXED_RATE_EXPLICIT_EXT;
        ctl.compressionControlPlaneCount = 1;
        ctl.pFixedRateFlags = &none_rate;
        VkImage img2 = VK_NULL_HANDLE;
        const VkResult cr2 = vkCreateImage(ctx.device, &ii, nullptr, &img2);
        EXPECT(cr2 == VK_SUCCESS && img2 != VK_NULL_HANDLE,
               "explicit NONE compression request accepted");
        if (dump) dump->push_back(cr2 == VK_SUCCESS ? 1u : 0u);
        if (img2) vkDestroyImage(ctx.device, img2, nullptr);
        vkDestroyImage(ctx.device, img, nullptr);
    }
    std::printf("conformance: VK_EXT_image_compression_control contract "
                "verified\n");
    return true;
}

bool test_maintenance6(Ctx& ctx, std::vector<uint32_t>* dump) {
    const int failures_before = g_failures;
    // VK_KHR_maintenance6 shared RefBackend/RTL contract: spec 1 metadata,
    // truthful feature/properties, *2 descriptor/constant entry points with
    // execution identical to the legacy commands, optional push-descriptor *2
    // path, and per-resource VkBindMemoryStatusKHR result reporting.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t m6_count = 0;
    uint32_t m6_version = 0;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName, "VK_KHR_maintenance6") == 0) {
            ++m6_count;
            m6_version = e.specVersion;
        }
    }
    EXPECT(m6_count == 1 && m6_version == 1,
           "VK_KHR_maintenance6 advertised once at spec version 1");
    dump_word(dump, m6_count);
    dump_word(dump, m6_version);

    VkPhysicalDeviceMaintenance6FeaturesKHR feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.maintenance6 == VK_TRUE,
           "maintenance6 feature queried true");
    dump_word(dump, feat.maintenance6);
    VkPhysicalDeviceMaintenance6PropertiesKHR props{};
    props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &props;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(props.blockTexelViewCompatibleMultipleLayers == VK_FALSE &&
               props.maxCombinedImageSamplerDescriptorCount == 1 &&
               props.fragmentShadingRateClampCombinerInputs == VK_FALSE,
           "maintenance6 properties truthful (block-texel multi-layer false, "
           "combined-image-sampler count 1, fragment-shading-rate clamp "
           "false)");
    dump_word(dump, props.blockTexelViewCompatibleMultipleLayers);
    dump_word(dump, props.maxCombinedImageSamplerDescriptorCount);
    dump_word(dump, props.fragmentShadingRateClampCombinerInputs);

    // VkBindMemoryStatusKHR per-bind result reporting, including continuing
    // after a failed binding and returning the failed result.
    {
        auto make_unbound_buffer = [&](VkBuffer* out) {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = 64;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vkCreateBuffer(ctx.device, &bci, nullptr, out) != VK_SUCCESS)
                ++g_failures;
        };
        VkBuffer b0 = VK_NULL_HANDLE;
        make_unbound_buffer(&b0);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, b0, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &mem));
        VkResult r0 = VK_ERROR_UNKNOWN;
        VkBindMemoryStatusKHR st0{};
        st0.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        st0.pResult = &r0;
        VkBindBufferMemoryInfo bi0{};
        bi0.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        bi0.pNext = &st0;
        bi0.buffer = b0;
        bi0.memory = mem;
        bi0.memoryOffset = 0;
        EXPECT(vkBindBufferMemory2(ctx.device, 1, &bi0) == VK_SUCCESS &&
                   r0 == VK_SUCCESS,
               "VkBindMemoryStatusKHR reports success for a valid bind");
        dump_word(dump, static_cast<uint32_t>(r0));

        VkBuffer b1 = VK_NULL_HANDLE;
        VkBuffer b2 = VK_NULL_HANDLE;
        make_unbound_buffer(&b1);
        make_unbound_buffer(&b2);
        VkResult r1 = VK_ERROR_UNKNOWN;
        VkResult r2 = VK_ERROR_UNKNOWN;
        VkBindMemoryStatusKHR st1{};
        st1.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        st1.pResult = &r1;
        VkBindMemoryStatusKHR st2{};
        st2.sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS_KHR;
        st2.pResult = &r2;
        VkBindBufferMemoryInfo mis[2]{};
        mis[0].sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        mis[0].pNext = &st1;
        mis[0].buffer = b1;
        mis[0].memory = mem;
        mis[0].memoryOffset = 0;
        mis[1].sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        mis[1].pNext = &st2;
        mis[1].buffer = b2;
        mis[1].memory = mem;
        mis[1].memoryOffset = req.size;
        const VkResult rr = vkBindBufferMemory2(ctx.device, 2, mis);
        EXPECT(rr == VK_ERROR_OUT_OF_DEVICE_MEMORY &&
                   r1 == VK_SUCCESS &&
                   r2 == VK_ERROR_OUT_OF_DEVICE_MEMORY,
               "VkBindMemoryStatusKHR attempts every bind and reports each "
               "result");
        dump_word(dump, static_cast<uint32_t>(rr));
        dump_word(dump, static_cast<uint32_t>(r1));
        dump_word(dump, static_cast<uint32_t>(r2));
        vkDestroyBuffer(ctx.device, b1, nullptr);
        vkDestroyBuffer(ctx.device, b2, nullptr);
        vkDestroyBuffer(ctx.device, b0, nullptr);
        vkFreeMemory(ctx.device, mem, nullptr);
    }

    // Descriptor-set / push-constant / push-descriptor *2 execution parity
    // with the legacy commands, on both RefBackend and the RTL SimBackend.
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/conformance_update.spv");
    EXPECT(!spv.empty(), "conformance_update.spv present for maintenance6");
    if (!spv.empty()) {
        VkDescriptorSetLayoutBinding bindings[2]{};
        for (int i = 0; i < 2; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo sli{};
        sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        sli.bindingCount = 2;
        sli.pBindings = bindings;
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                             &set_layout));
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 4;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &set_layout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 1;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &dps;
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &dpool));
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = dpool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        VkShaderModule module = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = module;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                          &cpi, nullptr, &pipeline));

        Buffer in{}, out{};
        if (make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &in) &&
            make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out)) {
            auto write_set = [&](uint32_t value) {
                *static_cast<uint32_t*>(in.mapped) = value;
                VkDescriptorBufferInfo bi[2] = {
                    {in.buffer, 0, VK_WHOLE_SIZE},
                    {out.buffer, 0, VK_WHOLE_SIZE}};
                VkWriteDescriptorSet w[2]{};
                for (int i = 0; i < 2; ++i) {
                    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    w[i].dstSet = set;
                    w[i].dstBinding = i;
                    w[i].descriptorCount = 1;
                    w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    w[i].pBufferInfo = &bi[i];
                }
                vkUpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);
            };
            auto run_dispatch = [&](bool use_v2) -> uint32_t {
                vkResetCommandBuffer(ctx.cb, 0);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  pipeline);
                const uint32_t pc_value = 0;
                if (use_v2) {
                    VkBindDescriptorSetsInfoKHR bds{};
                    bds.sType =
                        VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR;
                    bds.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                    bds.layout = layout;
                    bds.firstSet = 0;
                    bds.descriptorSetCount = 1;
                    bds.pDescriptorSets = &set;
                    vkCmdBindDescriptorSets2KHR(ctx.cb, &bds);
                    VkPushConstantsInfoKHR pci{};
                    pci.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR;
                    pci.layout = layout;
                    pci.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                    pci.offset = 0;
                    pci.size = 4;
                    pci.pValues = &pc_value;
                    vkCmdPushConstants2KHR(ctx.cb, &pci);
                } else {
                    vkCmdBindDescriptorSets(
                        ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                        &set, 0, nullptr);
                    vkCmdPushConstants(ctx.cb, layout,
                                       VK_SHADER_STAGE_COMPUTE_BIT, 0, 4,
                                       &pc_value);
                }
                vkCmdDispatch(ctx.cb, 1, 1, 1);
                VK_CHECK(vkEndCommandBuffer(ctx.cb));
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
                VK_CHECK(vkQueueWaitIdle(ctx.queue));
                uint32_t result = 0;
                std::memcpy(&result, out.mapped, 4);
                return result;
            };
            write_set(100);
            const uint32_t r_v2 = run_dispatch(true);
            EXPECT(r_v2 == 101u,
                   "vkCmdBindDescriptorSets2KHR/vkCmdPushConstants2KHR "
                   "dispatch result matches legacy semantics");
            write_set(200);
            const uint32_t r_legacy = run_dispatch(false);
            EXPECT(r_legacy == 201u,
                   "legacy bind/push-constant dispatch result");
            dump_word(dump, r_v2);
            dump_word(dump, r_legacy);
            destroy_buffer(ctx, &in);
            destroy_buffer(ctx, &out);
        }

        // Optional VK_KHR_push_descriptor *2 path.
        {
            VkDescriptorSetLayoutCreateInfo psli{};
            psli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            psli.flags =
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
            psli.bindingCount = 2;
            psli.pBindings = bindings;
            VkDescriptorSetLayout push_layout = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &psli, nullptr,
                                                 &push_layout));
            VkPipelineLayoutCreateInfo ppli{};
            ppli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            ppli.setLayoutCount = 1;
            ppli.pSetLayouts = &push_layout;
            VkPipelineLayout push_pl = VK_NULL_HANDLE;
            VK_CHECK(vkCreatePipelineLayout(ctx.device, &ppli, nullptr,
                                            &push_pl));
            cpi.layout = push_pl;
            VkPipeline push_pipe = VK_NULL_HANDLE;
            VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                              &cpi, nullptr, &push_pipe));
            Buffer pin{}, pout{};
            if (make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                            &pin) &&
                make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                            &pout)) {
                *static_cast<uint32_t*>(pin.mapped) = 300;
                VkDescriptorBufferInfo pbi[2] = {
                    {pin.buffer, 0, VK_WHOLE_SIZE},
                    {pout.buffer, 0, VK_WHOLE_SIZE}};
                VkWriteDescriptorSet pw[2]{};
                for (int i = 0; i < 2; ++i) {
                    pw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    pw[i].dstBinding = i;
                    pw[i].descriptorCount = 1;
                    pw[i].descriptorType =
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    pw[i].pBufferInfo = &pbi[i];
                }
                vkResetCommandBuffer(ctx.cb, 0);
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
                vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  push_pipe);
                VkPushDescriptorSetInfoKHR pds{};
                pds.sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR;
                pds.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                pds.layout = push_pl;
                pds.set = 0;
                pds.descriptorWriteCount = 2;
                pds.pDescriptorWrites = pw;
                vkCmdPushDescriptorSet2KHR(ctx.cb, &pds);
                vkCmdDispatch(ctx.cb, 1, 1, 1);
                VK_CHECK(vkEndCommandBuffer(ctx.cb));
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
                VK_CHECK(vkQueueWaitIdle(ctx.queue));
                uint32_t result = 0;
                std::memcpy(&result, pout.mapped, 4);
                EXPECT(result == 301u,
                       "vkCmdPushDescriptorSet2KHR dispatch parity");
                dump_word(dump, result);
                destroy_buffer(ctx, &pin);
                destroy_buffer(ctx, &pout);
            }
            if (push_pipe)
                vkDestroyPipeline(ctx.device, push_pipe, nullptr);
            if (push_pl)
                vkDestroyPipelineLayout(ctx.device, push_pl, nullptr);
            if (push_layout)
                vkDestroyDescriptorSetLayout(ctx.device, push_layout,
                                             nullptr);
        }
        if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
        if (module) vkDestroyShaderModule(ctx.device, module, nullptr);
        if (dpool) vkDestroyDescriptorPool(ctx.device, dpool, nullptr);
        if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        if (set_layout)
            vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    }
    std::printf("conformance: VK_KHR_maintenance6 contract verified\n");
    return g_failures == failures_before;
}

bool test_maintenance7(Ctx& ctx, std::vector<uint32_t>* dump) {
    const int failures_before = g_failures;
    // VK_KHR_maintenance7 shared RefBackend/RTL contract: spec 1 metadata,
    // feature/property truthfulness, non-layered API query semantics,
    // dynamic descriptor total limits and 32-bit query result parity.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t m7_count = 0;
    uint32_t m7_version = 0;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName, "VK_KHR_maintenance7") == 0) {
            ++m7_count;
            m7_version = e.specVersion;
        }
    }
    EXPECT(m7_count == 1 && m7_version == 1,
           "VK_KHR_maintenance7 advertised once at spec version 1");
    dump_word(dump, m7_count);
    dump_word(dump, m7_version);

    VkPhysicalDeviceMaintenance7FeaturesKHR feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.maintenance7 == VK_TRUE,
           "maintenance7 feature queried true");
    dump_word(dump, feat.maintenance7);

    VkPhysicalDeviceMaintenance7PropertiesKHR props{};
    props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR;
    VkPhysicalDeviceLayeredApiPropertiesListKHR layered{};
    layered.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR;
    layered.pLayeredApis = nullptr;
    props.pNext = &layered;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &props;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(props.robustFragmentShadingRateAttachmentAccess == VK_FALSE &&
               props.separateDepthStencilAttachmentAccess == VK_FALSE &&
               props.maxDescriptorSetTotalUniformBuffersDynamic == 16 &&
               props.maxDescriptorSetTotalStorageBuffersDynamic == 64 &&
               props.maxDescriptorSetTotalBuffersDynamic == 80 &&
               props.maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic ==
                   16 &&
               props.maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic ==
                   64 &&
               props.maxDescriptorSetUpdateAfterBindTotalBuffersDynamic == 80 &&
               layered.layeredApiCount == 0,
           "maintenance7 properties truthful and layered count zero for "
           "non-layered implementation");
    dump_word(dump, props.robustFragmentShadingRateAttachmentAccess);
    dump_word(dump, props.separateDepthStencilAttachmentAccess);
    dump_word(dump, props.maxDescriptorSetTotalUniformBuffersDynamic);
    dump_word(dump, props.maxDescriptorSetTotalStorageBuffersDynamic);
    dump_word(dump, props.maxDescriptorSetTotalBuffersDynamic);
    dump_word(dump, props.maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic);
    dump_word(dump, props.maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic);
    dump_word(dump, props.maxDescriptorSetUpdateAfterBindTotalBuffersDynamic);
    dump_word(dump, layered.layeredApiCount);

    // Dynamic descriptor total limit: 16 dynamic uniform accepted, 17 rejected.
    {
        VkDescriptorSetLayoutBinding b[2]{};
        for (int i = 0; i < 2; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo sli{};
        sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        sli.pBindings = b;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        b[0].descriptorCount = 16;
        sli.bindingCount = 1;
        VkDescriptorSetLayout dsl16 = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr, &dsl16) ==
                   VK_SUCCESS,
               "maintenance7 16 dynamic uniform layout created");
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl16;
        const VkResult r16 =
            vkCreatePipelineLayout(ctx.device, &pli, nullptr, &pl);
        EXPECT(r16 == VK_SUCCESS,
               "maintenance7 16 dynamic uniform pipeline layout accepted");
        dump_word(dump, r16 == VK_SUCCESS ? 1u : 0u);
        if (pl) vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        if (dsl16) vkDestroyDescriptorSetLayout(ctx.device, dsl16, nullptr);
        pl = VK_NULL_HANDLE;
        b[0].descriptorCount = 17;
        VkDescriptorSetLayout dsl17 = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr, &dsl17) ==
                   VK_SUCCESS,
               "maintenance7 17 dynamic uniform layout created");
        pli.pSetLayouts = &dsl17;
        const VkResult r17 =
            vkCreatePipelineLayout(ctx.device, &pli, nullptr, &pl);
        EXPECT(r17 != VK_SUCCESS && pl == VK_NULL_HANDLE,
               "maintenance7 17 dynamic uniform pipeline layout rejected");
        dump_word(dump, r17 != VK_SUCCESS ? 1u : 0u);
        if (pl) vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        if (dsl17) vkDestroyDescriptorSetLayout(ctx.device, dsl17, nullptr);
    }

    // 32-bit query result parity with the 64-bit result for a timestamp query.
    {
        VkQueryPoolCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = 1;
        VkQueryPool qp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, &qp));
        vkResetCommandBuffer(ctx.cb, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        vkCmdResetQueryPool(ctx.cb, qp, 0, 1);
        vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        uint64_t v64 = 0;
        uint32_t v32 = 0;
        VkResult rr64 = vkGetQueryPoolResults(
            ctx.device, qp, 0, 1, sizeof v64, &v64, sizeof v64,
            VK_QUERY_RESULT_64_BIT);
        VkResult rr32 = vkGetQueryPoolResults(
            ctx.device, qp, 0, 1, sizeof v32, &v32, sizeof v32, 0);
        EXPECT(rr64 == VK_SUCCESS && rr32 == VK_SUCCESS &&
                   v32 == static_cast<uint32_t>(v64),
               "maintenance7 32-bit timestamp result equals low 32 bits of "
               "64-bit result");
        dump_word(dump, rr64 == VK_SUCCESS ? 1u : 0u);
        dump_word(dump, rr32 == VK_SUCCESS ? 1u : 0u);
        dump_word(dump, v32 == static_cast<uint32_t>(v64) ? 1u : 0u);
        vkDestroyQueryPool(ctx.device, qp, nullptr);
    }
    std::printf("conformance: VK_KHR_maintenance7 contract verified\n");
    return g_failures == failures_before;
}

bool test_subgroup_size_control(Ctx& ctx) {
    const int failures_before = g_failures;
    // VK_EXT_subgroup_size_control / Vulkan 1.3 subgroup size control
    // contract shared by RefBackend and RTL: spec version 2 advertisement,
    // feature/property truthfulness (fixed wave32 compute), Vulkan 1.3
    // aggregate consistency, required subgroup size structure and stage flag
    // pipeline contract, and dispatch identical to the baseline wave32 path.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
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

    VkPhysicalDeviceSubgroupSizeControlFeatures feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.subgroupSizeControl == VK_TRUE &&
               feat.computeFullSubgroups == VK_TRUE,
           "subgroupSizeControl and computeFullSubgroups queried true");

    VkPhysicalDeviceSubgroupSizeControlProperties props{};
    props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    VkPhysicalDeviceVulkan13Properties v13p{};
    v13p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    props.pNext = &v13p;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &props;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(props.minSubgroupSize == 32 && props.maxSubgroupSize == 32 &&
               props.maxComputeWorkgroupSubgroups == 4 &&
               props.requiredSubgroupSizeStages ==
                   VK_SHADER_STAGE_COMPUTE_BIT,
           "subgroup size control properties are wave32 compute (32..32, "
           "4 subgroups)");
    EXPECT(v13p.minSubgroupSize == props.minSubgroupSize &&
               v13p.maxSubgroupSize == props.maxSubgroupSize &&
               v13p.maxComputeWorkgroupSubgroups ==
                   props.maxComputeWorkgroupSubgroups &&
               v13p.requiredSubgroupSizeStages ==
                   props.requiredSubgroupSizeStages,
           "Vulkan13Properties mirrors subgroup size control properties");

    VkPhysicalDeviceVulkan13Features v13f{};
    v13f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceFeatures2 v13q{};
    v13q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    v13q.pNext = &v13f;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &v13q);
    EXPECT(v13f.subgroupSizeControl == feat.subgroupSizeControl &&
               v13f.computeFullSubgroups == feat.computeFullSubgroups,
           "Vulkan13Features mirrors subgroup size control feature bits");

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
    auto make_module = [&](uint32_t local_x) {
        const std::vector<uint32_t> spv = make_spirv(local_x);
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv.size() * sizeof(uint32_t);
        smi.pCode = spv.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        const VkResult r =
            vkCreateShaderModule(ctx.device, &smi, nullptr, &mod);
        EXPECT(r == VK_SUCCESS && mod != VK_NULL_HANDLE,
               "subgroup size control shader module created");
        return mod;
    };
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkShaderModule mod32 = make_module(32);
    VkShaderModule mod48 = make_module(48);

    auto try_pipeline = [&](VkShaderModule mod,
                            VkPipelineShaderStageCreateFlags flags,
                            const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*
                                req,
                            VkPipeline* out) {
        *out = VK_NULL_HANDLE;
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.stage.flags = flags;
        cpi.stage.pNext = const_cast<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(req);
        cpi.layout = layout;
        return vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                        nullptr, out);
    };

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req32{};
    req32.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    req32.requiredSubgroupSize = 32;
    const VkPipelineShaderStageCreateFlags varying =
        VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;
    const VkPipelineShaderStageCreateFlags full =
        VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;

    VkPipeline base = VK_NULL_HANDLE;
    EXPECT(try_pipeline(mod32, 0, nullptr, &base) == VK_SUCCESS &&
               base != VK_NULL_HANDLE,
           "baseline wave32 compute pipeline created");
    VkPipeline required = VK_NULL_HANDLE;
    EXPECT(try_pipeline(mod32, 0, &req32, &required) == VK_SUCCESS &&
               required != VK_NULL_HANDLE,
           "required subgroup size 32 pipeline created");
    VkPipeline varying_pipe = VK_NULL_HANDLE;
    EXPECT(try_pipeline(mod32, varying, nullptr, &varying_pipe) ==
                   VK_SUCCESS &&
               varying_pipe != VK_NULL_HANDLE,
           "allow-varying-subgroup-size pipeline created");
    VkPipeline full_pipe = VK_NULL_HANDLE;
    EXPECT(try_pipeline(mod32, full, nullptr, &full_pipe) == VK_SUCCESS &&
               full_pipe != VK_NULL_HANDLE,
           "require-full-subgroups pipeline created");
    VkPipeline varying_full = VK_NULL_HANDLE;
    EXPECT(try_pipeline(mod32, varying | full, nullptr, &varying_full) ==
                   VK_SUCCESS &&
               varying_full != VK_NULL_HANDLE,
           "varying + full subgroups pipeline created");
    VkPipeline required_full = VK_NULL_HANDLE;
    EXPECT(try_pipeline(mod32, full, &req32, &required_full) == VK_SUCCESS &&
               required_full != VK_NULL_HANDLE,
           "required subgroup size + full subgroups pipeline created");

    VkPipeline bad = VK_NULL_HANDLE;
    EXPECT(try_pipeline(mod32, varying, &req32, &bad) != VK_SUCCESS &&
               bad == VK_NULL_HANDLE,
           "required subgroup size with ALLOW_VARYING rejected");
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo bad_req = req32;
    bad_req.requiredSubgroupSize = 0;
    EXPECT(try_pipeline(mod32, 0, &bad_req, &bad) != VK_SUCCESS &&
               bad == VK_NULL_HANDLE,
           "required subgroup size 0 rejected");
    bad_req.requiredSubgroupSize = 16;
    EXPECT(try_pipeline(mod32, 0, &bad_req, &bad) != VK_SUCCESS &&
               bad == VK_NULL_HANDLE,
           "required subgroup size 16 rejected");
    bad_req.requiredSubgroupSize = 64;
    EXPECT(try_pipeline(mod32, 0, &bad_req, &bad) != VK_SUCCESS &&
               bad == VK_NULL_HANDLE,
           "required subgroup size 64 rejected");
    EXPECT(try_pipeline(mod48, full, nullptr, &bad) != VK_SUCCESS &&
               bad == VK_NULL_HANDLE,
           "require-full-subgroups with non-multiple local_size_x rejected");
    // Required size without the full-subgroup flag remains valid for a
    // non-multiple local_size_x (the shader must still honor wave32).
    {
        VkPipeline partial = VK_NULL_HANDLE;
        EXPECT(try_pipeline(mod48, 0, &req32, &partial) == VK_SUCCESS &&
                   partial != VK_NULL_HANDLE,
               "required subgroup size 32 accepts local_size_x 48");
        if (partial) vkDestroyPipeline(ctx.device, partial, nullptr);
    }

    // Dispatch the required-size pipeline; execution is identical to the
    // baseline wave32 path (no subgroup metadata change in AISA output).
    {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, required);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
    }

    if (required_full) vkDestroyPipeline(ctx.device, required_full, nullptr);
    if (varying_full)
        vkDestroyPipeline(ctx.device, varying_full, nullptr);
    if (full_pipe) vkDestroyPipeline(ctx.device, full_pipe, nullptr);
    if (varying_pipe)
        vkDestroyPipeline(ctx.device, varying_pipe, nullptr);
    if (required) vkDestroyPipeline(ctx.device, required, nullptr);
    if (base) vkDestroyPipeline(ctx.device, base, nullptr);
    if (mod48) vkDestroyShaderModule(ctx.device, mod48, nullptr);
    if (mod32) vkDestroyShaderModule(ctx.device, mod32, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    std::printf("conformance: VK_EXT_subgroup_size_control contract verified\n");
    return g_failures == failures_before;
}

bool test_pipeline_executable_properties(Ctx& ctx) {
    // VK_KHR_pipeline_executable_properties contract shared by RefBackend
    // and RTL: spec 1 advertisement and feature query, truthful one
    // executable per compiled compute stage, capture-flag gating for
    // statistics and internal representations, count-only/partial/array
    // query semantics, NUL-terminated metadata, stable repeated results, and
    // strict input/output validation without writes on failure.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t matches = 0;
    bool spec1 = false;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_KHR_pipeline_executable_properties") == 0) {
            ++matches;
            spec1 = e.specVersion == 1;
        }
    }
    EXPECT(matches == 1 && spec1,
           "VK_KHR_pipeline_executable_properties advertised once at spec "
           "version 1");

    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
    feat.pipelineExecutableInfo = VK_FALSE;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.pipelineExecutableInfo == VK_TRUE,
           "pipelineExecutableInfo feature queried true");

    auto make_spirv = []() {
        std::vector<uint32_t> w;
        auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
            w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
            w.insert(w.end(), args.begin(), args.end());
        };
        w = {0x07230203u, 0x00010000u, 0u, 9u, 0u};
        ins(17, {1});                 // OpCapability Shader
        ins(14, {0, 1});              // OpMemoryModel Logical GLSL450
        ins(15, {5, 4, 0x6e69616du}); // OpEntryPoint GLCompute %main
        ins(16, {4, 17, 1u, 1u, 1u}); // OpExecutionMode LocalSize 1 1 1
        ins(19, {1});                 // OpTypeVoid
        ins(33, {2, 1});              // OpTypeFunction
        ins(54, {1, 4, 0, 2});        // OpFunction %void %main
        ins(248, {5});                // OpLabel
        ins(253, {});                 // OpReturn
        ins(56, {});                  // OpFunctionEnd
        return w;
    };
    std::vector<uint32_t> spv = make_spirv();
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
    auto make_pipeline = [&](VkPipelineCreateFlags flags) {
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.flags = flags;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                        nullptr, &p) == VK_SUCCESS &&
                   p != VK_NULL_HANDLE,
               "pipeline-executable compute pipeline created");
        return p;
    };
    VkPipeline pipe_plain = make_pipeline(0);
    VkPipeline pipe_stats =
        make_pipeline(VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR);
    VkPipeline pipe_ir = make_pipeline(
        VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR);
    VkPipeline pipe_both =
        make_pipeline(VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                      VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR);

    VkPipelineInfoKHR pinfo{};
    pinfo.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
    pinfo.pipeline = pipe_both;

    // Properties: count-only and populated queries.
    uint32_t prop_count = 0;
    EXPECT(vkGetPipelineExecutablePropertiesKHR(ctx.device, &pinfo,
                                                &prop_count, nullptr) ==
               VK_SUCCESS &&
               prop_count == 1,
           "pipeline executable properties count-only query returns 1");
    VkPipelineExecutablePropertiesKHR props[2]{};
    for (auto& p : props)
        p.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    uint32_t prop_cap = prop_count;
    EXPECT(vkGetPipelineExecutablePropertiesKHR(ctx.device, &pinfo,
                                                &prop_cap, props) ==
               VK_SUCCESS &&
               prop_cap == 1,
           "pipeline executable properties query succeeds");
    EXPECT(props[0].stages == VK_SHADER_STAGE_COMPUTE_BIT &&
               props[0].subgroupSize == 32u &&
               props[0].pNext == nullptr,
           "compute executable reports compute stage, wave32 subgroup size, "
           "and null pNext");
    EXPECT(::strnlen(props[0].name, VK_MAX_DESCRIPTION_SIZE) <
               VK_MAX_DESCRIPTION_SIZE &&
               props[0].name[0] != '\0' &&
               std::strstr(props[0].name, "main") != nullptr,
           "executable name is non-empty and NUL terminated with entry point");
    EXPECT(::strnlen(props[0].description, VK_MAX_DESCRIPTION_SIZE) <
               VK_MAX_DESCRIPTION_SIZE &&
               props[0].description[0] != '\0',
           "executable description is NUL terminated and non-empty");
    VkPipelineExecutablePropertiesKHR prop_repeat{};
    prop_repeat.sType =
        VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    uint32_t prop_cap_repeat = 1;
    EXPECT(vkGetPipelineExecutablePropertiesKHR(
               ctx.device, &pinfo, &prop_cap_repeat, &prop_repeat) ==
               VK_SUCCESS &&
               prop_repeat.stages == props[0].stages &&
               prop_repeat.subgroupSize == props[0].subgroupSize &&
               std::strcmp(prop_repeat.name, props[0].name) == 0 &&
               std::strcmp(prop_repeat.description,
                           props[0].description) == 0,
           "repeated executable property query is stable");
    // Partial array of size 0 returns VK_INCOMPLETE and writes nothing.
    {
        VkPipelineExecutablePropertiesKHR partial = {};
        partial.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        std::memset(partial.name, 'X', sizeof partial.name);
        uint32_t zero_cap = 0;
        EXPECT(vkGetPipelineExecutablePropertiesKHR(
                   ctx.device, &pinfo, &zero_cap, &partial) ==
                   VK_INCOMPLETE &&
                   zero_cap == 0 &&
                   partial.name[0] == 'X',
               "properties query with capacity 0 returns VK_INCOMPLETE "
               "without writes");
    }
    // Properties input validation and no-write failures.
    {
        uint32_t cnt = 0xDEADBEEFu;
        EXPECT(vkGetPipelineExecutablePropertiesKHR(
                   ctx.device, nullptr, &cnt, nullptr) != VK_SUCCESS &&
                   cnt == 0xDEADBEEFu,
               "null pipeline info rejected without writing count");
        VkPipelineInfoKHR bad = pinfo;
        bad.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        EXPECT(vkGetPipelineExecutablePropertiesKHR(
                   ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS &&
                   cnt == 0xDEADBEEFu,
               "bad pipeline info sType rejected");
        VkBaseInStructure dummy{};
        dummy.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        bad = pinfo;
        bad.pNext = &dummy;
        EXPECT(vkGetPipelineExecutablePropertiesKHR(
                   ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS &&
                   cnt == 0xDEADBEEFu,
               "non-null pipeline info pNext rejected");
        bad = pinfo;
        bad.pipeline = VK_NULL_HANDLE;
        EXPECT(vkGetPipelineExecutablePropertiesKHR(
                   ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS,
               "null pipeline rejected");
        bad = pinfo;
        bad.pipeline = reinterpret_cast<VkPipeline>(mod);
        EXPECT(vkGetPipelineExecutablePropertiesKHR(
                   ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS,
               "non-pipeline handle rejected");
        EXPECT(vkGetPipelineExecutablePropertiesKHR(
                   ctx.device, &pinfo, nullptr, nullptr) != VK_SUCCESS,
               "null pExecutableCount rejected");
        VkPipelineExecutablePropertiesKHR out = {};
        out.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        uint32_t cap = 1;
        EXPECT(vkGetPipelineExecutablePropertiesKHR(
                   ctx.device, &pinfo, &cap, &out) != VK_SUCCESS &&
                   cap == 1 && out.stages == 0,
               "bad output properties sType rejected without writing");
        out.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        VkBaseOutStructure extra{};
        extra.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        out.pNext = &extra;
        cap = 1;
        EXPECT(vkGetPipelineExecutablePropertiesKHR(
                   ctx.device, &pinfo, &cap, &out) != VK_SUCCESS &&
                   cap == 1,
               "non-null output properties pNext rejected without writing");
    }

    VkPipelineExecutableInfoKHR einfo{};
    einfo.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
    einfo.pipeline = pipe_both;
    einfo.executableIndex = 0;

    // Statistics: capture flag gating, count-only, full, partial, stability.
    {
        uint32_t cnt = 0;
        VkPipelineExecutableInfoKHR plain = einfo;
        plain.pipeline = pipe_plain;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &plain, &cnt, nullptr) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "statistics query requires capture-statistics pipeline flag");
        VkPipelineExecutableInfoKHR ir_only = einfo;
        ir_only.pipeline = pipe_ir;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &ir_only, &cnt, nullptr) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "IR-only capture pipeline rejects statistics query");
        VkPipelineExecutableInfoKHR stats_only = einfo;
        stats_only.pipeline = pipe_stats;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &stats_only, &cnt, nullptr) == VK_SUCCESS &&
                   cnt > 0,
               "statistics count-only query returns truthful entries");
        const uint32_t stat_count = cnt;
        std::vector<VkPipelineExecutableStatisticKHR> stats(stat_count);
        for (auto& s : stats)
            s.sType =
                VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        uint32_t cap = stat_count;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &einfo, &cap, stats.data()) == VK_SUCCESS &&
                   cap == stat_count,
               "populated statistics query succeeds");
        bool names_ok = true;
        bool saw_code_size = false;
        for (const auto& s : stats) {
            if (::strnlen(s.name, VK_MAX_DESCRIPTION_SIZE) >=
                    VK_MAX_DESCRIPTION_SIZE ||
                s.name[0] == '\0' ||
                ::strnlen(s.description, VK_MAX_DESCRIPTION_SIZE) >=
                    VK_MAX_DESCRIPTION_SIZE ||
                s.description[0] == '\0' ||
                s.pNext != nullptr ||
                s.format !=
                    VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) {
                names_ok = false;
            }
            if (std::strcmp(s.name, "AISA code size") == 0 &&
                s.value.u64 > 0)
                saw_code_size = true;
        }
        EXPECT(names_ok && saw_code_size,
           "statistics have NUL-terminated metadata and truthful AISA code "
           "size");
        std::vector<VkPipelineExecutableStatisticKHR> repeat(stat_count);
        for (auto& s : repeat)
            s.sType =
                VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        uint32_t cap_repeat = stat_count;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &einfo, &cap_repeat, repeat.data()) ==
                   VK_SUCCESS &&
                   cap_repeat == stat_count,
           "repeated statistics query succeeds");
        bool stable = true;
        for (uint32_t i = 0; i < stat_count; ++i) {
            if (std::strcmp(stats[i].name, repeat[i].name) != 0 ||
                std::strcmp(stats[i].description,
                            repeat[i].description) != 0 ||
                stats[i].format != repeat[i].format ||
                stats[i].value.u64 != repeat[i].value.u64)
                stable = false;
        }
        EXPECT(stable, "repeated statistics values are stable");
        VkPipelineExecutableStatisticKHR partial{};
        partial.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        uint32_t partial_cap = 1;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &einfo, &partial_cap, &partial) ==
                   VK_INCOMPLETE &&
                   partial_cap == 1 &&
                   std::strcmp(partial.name, stats[0].name) == 0 &&
                   partial.value.u64 == stats[0].value.u64,
               "partial statistics query returns VK_INCOMPLETE and writes "
               "the available prefix");
    }
    // IR: capture flag gating, two-pass pData, partial, undersized buffer.
    {
        uint32_t cnt = 0;
        VkPipelineExecutableInfoKHR plain = einfo;
        plain.pipeline = pipe_plain;
        EXPECT(vkGetPipelineExecutableInternalRepresentationsKHR(
                   ctx.device, &plain, &cnt, nullptr) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "IR query requires capture-IR pipeline flag");
        VkPipelineExecutableInfoKHR stats_only = einfo;
        stats_only.pipeline = pipe_stats;
        EXPECT(vkGetPipelineExecutableInternalRepresentationsKHR(
                   ctx.device, &stats_only, &cnt, nullptr) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "statistics-only capture pipeline rejects IR query");
        VkPipelineExecutableInfoKHR ir_only = einfo;
        ir_only.pipeline = pipe_ir;
        EXPECT(vkGetPipelineExecutableInternalRepresentationsKHR(
                   ctx.device, &ir_only, &cnt, nullptr) == VK_SUCCESS &&
                   cnt == 1,
               "IR count-only query returns the compiled AISA binary");
        const uint32_t rep_count = cnt;
        std::vector<VkPipelineExecutableInternalRepresentationKHR> reps(
            rep_count);
        for (auto& r : reps)
            r.sType =
                VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        uint32_t cap = rep_count;
        EXPECT(vkGetPipelineExecutableInternalRepresentationsKHR(
                   ctx.device, &einfo, &cap, reps.data()) == VK_SUCCESS &&
                   cap == rep_count && reps[0].dataSize > 0 &&
                   reps[0].pData == nullptr && reps[0].isText == VK_FALSE,
               "IR size-only array query reports dataSize without pData");
        EXPECT(::strnlen(reps[0].name, VK_MAX_DESCRIPTION_SIZE) <
                   VK_MAX_DESCRIPTION_SIZE &&
                   ::strnlen(reps[0].description,
                                VK_MAX_DESCRIPTION_SIZE) <
                       VK_MAX_DESCRIPTION_SIZE,
               "IR name and description are NUL terminated");
        const size_t data_size = reps[0].dataSize;
        std::vector<uint8_t> blob(data_size, 0);
        reps[0].pData = blob.data();
        reps[0].dataSize = blob.size();
        uint32_t cap_data = rep_count;
        EXPECT(vkGetPipelineExecutableInternalRepresentationsKHR(
                   ctx.device, &einfo, &cap_data, reps.data()) ==
                   VK_SUCCESS &&
                   cap_data == rep_count && reps[0].dataSize == data_size,
               "IR data query writes the compiled binary");
        bool nonzero = false;
        for (uint8_t b : blob)
            if (b != 0) nonzero = true;
        EXPECT(nonzero, "IR binary data is non-zero");
        std::vector<uint8_t> blob_repeat(data_size, 0);
        VkPipelineExecutableInternalRepresentationKHR rep_repeat{};
        rep_repeat.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        rep_repeat.pData = blob_repeat.data();
        rep_repeat.dataSize = blob_repeat.size();
        uint32_t cap_repeat = 1;
        EXPECT(vkGetPipelineExecutableInternalRepresentationsKHR(
                   ctx.device, &einfo, &cap_repeat, &rep_repeat) ==
                   VK_SUCCESS &&
                   rep_repeat.dataSize == data_size &&
                   blob_repeat == blob,
               "repeated IR data query is stable");
        VkPipelineExecutableInternalRepresentationKHR partial{};
        partial.sType =
            VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        std::memset(partial.name, 'X', sizeof partial.name);
        uint32_t zero_cap = 0;
        EXPECT(vkGetPipelineExecutableInternalRepresentationsKHR(
                   ctx.device, &einfo, &zero_cap, &partial) ==
                   VK_INCOMPLETE &&
                   zero_cap == 0 && partial.name[0] == 'X',
               "IR query with capacity 0 is INCOMPLETE without writes");
        std::vector<uint8_t> too_small(data_size > 1 ? data_size - 1 : 0,
                                       0xA5);
        VkPipelineExecutableInternalRepresentationKHR bad =
            rep_repeat;
        bad.pData = too_small.data();
        bad.dataSize = too_small.size();
        uint32_t bad_cap = 1;
        EXPECT(vkGetPipelineExecutableInternalRepresentationsKHR(
                   ctx.device, &einfo, &bad_cap, &bad) != VK_SUCCESS &&
                   bad.dataSize == too_small.size() &&
                   (too_small.empty() || too_small[0] == 0xA5),
               "undersized IR pData buffer rejected without writes");
    }
    // Shared pExecutableInfo and executableIndex validation for statistics/IR.
    {
        VkPipelineExecutableInfoKHR bad = einfo;
        bad.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        uint32_t cnt = 0xDEADBEEFu;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS &&
                   cnt == 0xDEADBEEFu &&
                   vkGetPipelineExecutableInternalRepresentationsKHR(
                       ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS &&
                   cnt == 0xDEADBEEFu,
               "bad pExecutableInfo sType rejected for stats/IR");
        VkBaseInStructure dummy{};
        dummy.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
        bad = einfo;
        bad.pNext = &dummy;
        cnt = 0xDEADBEEFu;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS &&
                   vkGetPipelineExecutableInternalRepresentationsKHR(
                       ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS &&
                   cnt == 0xDEADBEEFu,
               "non-null pExecutableInfo pNext rejected for stats/IR");
        bad = einfo;
        bad.pipeline = VK_NULL_HANDLE;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS &&
                   vkGetPipelineExecutableInternalRepresentationsKHR(
                       ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS,
               "null executable-info pipeline rejected for stats/IR");
        bad = einfo;
        bad.pipeline = reinterpret_cast<VkPipeline>(layout);
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS &&
                   vkGetPipelineExecutableInternalRepresentationsKHR(
                       ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS,
               "non-pipeline executable-info handle rejected for stats/IR");
        bad = einfo;
        bad.executableIndex = 1;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS &&
                   vkGetPipelineExecutableInternalRepresentationsKHR(
                       ctx.device, &bad, &cnt, nullptr) != VK_SUCCESS,
               "out-of-range executableIndex rejected for stats/IR");
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &einfo, nullptr, nullptr) != VK_SUCCESS &&
                   vkGetPipelineExecutableInternalRepresentationsKHR(
                       ctx.device, &einfo, nullptr, nullptr) != VK_SUCCESS,
               "null count pointers rejected for stats/IR");
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, nullptr, &cnt, nullptr) != VK_SUCCESS &&
                   vkGetPipelineExecutableInternalRepresentationsKHR(
                       ctx.device, nullptr, &cnt, nullptr) != VK_SUCCESS,
               "null executable info rejected for stats/IR");
        VkPipelineExecutableStatisticKHR bad_stat{};
        bad_stat.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        uint32_t stat_cap = 1;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &einfo, &stat_cap, &bad_stat) != VK_SUCCESS &&
                   stat_cap == 1 && bad_stat.format == 0 &&
                   bad_stat.value.u64 == 0,
               "bad statistics output sType rejected without writes");
        VkPipelineExecutableInternalRepresentationKHR bad_rep{};
        bad_rep.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
        uint32_t rep_cap = 1;
        EXPECT(vkGetPipelineExecutableInternalRepresentationsKHR(
                   ctx.device, &einfo, &rep_cap, &bad_rep) != VK_SUCCESS &&
                   rep_cap == 1 && bad_rep.dataSize == 0 &&
                   bad_rep.isText == 0,
               "bad IR output sType rejected without writes");
    }
    // Destroyed pipeline handles reject loudly.
    {
        VkPipeline doomed = make_pipeline(0);
        if (doomed) vkDestroyPipeline(ctx.device, doomed, nullptr);
        VkPipelineInfoKHR dinfo = pinfo;
        dinfo.pipeline = doomed;
        uint32_t cnt = 0xDEADBEEFu;
        EXPECT(vkGetPipelineExecutablePropertiesKHR(
                   ctx.device, &dinfo, &cnt, nullptr) != VK_SUCCESS &&
                   cnt == 0xDEADBEEFu,
               "destroyed pipeline rejected by properties query");
        VkPipelineExecutableInfoKHR deinfo = einfo;
        deinfo.pipeline = doomed;
        EXPECT(vkGetPipelineExecutableStatisticsKHR(
                   ctx.device, &deinfo, &cnt, nullptr) != VK_SUCCESS &&
                   vkGetPipelineExecutableInternalRepresentationsKHR(
                       ctx.device, &deinfo, &cnt, nullptr) != VK_SUCCESS,
               "destroyed pipeline rejected by stats/IR queries");
    }

    if (pipe_both) vkDestroyPipeline(ctx.device, pipe_both, nullptr);
    if (pipe_ir) vkDestroyPipeline(ctx.device, pipe_ir, nullptr);
    if (pipe_stats) vkDestroyPipeline(ctx.device, pipe_stats, nullptr);
    if (pipe_plain) vkDestroyPipeline(ctx.device, pipe_plain, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (mod) vkDestroyShaderModule(ctx.device, mod, nullptr);
    std::printf("conformance: VK_KHR_pipeline_executable_properties contract "
                "verified\n");
    return true;
}

bool test_subpass_merge_feedback(Ctx& ctx, std::vector<uint32_t>* dump) {
    // VK_EXT_subpass_merge_feedback shared RefBackend/RTL contract: spec
    // version 2 advertisement and feature query, truthful unmerged feedback
    // and creation control statuses, preserve-attachment acceptance, and
    // loud negative validation for malformed pNext/output inputs.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t matches = 0;
    bool spec2 = false;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_EXT_subpass_merge_feedback") == 0) {
            ++matches;
            spec2 = e.specVersion == 2;
        }
    }
    EXPECT(matches == 1 && spec2,
           "VK_EXT_subpass_merge_feedback advertised once at spec version 2");
    VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
    EXPECT(feat.subpassMergeFeedback == VK_TRUE,
           "VK_EXT_subpass_merge_feedback feature queried true");

    VkAttachmentDescription2 att{};
    att.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    uint32_t preserve_id = 0;

    auto make = [&](uint32_t nsub, bool rp_ctl, VkBool32 rp_dis,
                    bool sub0_ctl, VkBool32 sub0_dis, bool sub1_ctl,
                    VkBool32 sub1_dis, bool preserve,
                    VkRenderPassCreationFeedbackInfoEXT* rp_out,
                    VkRenderPassSubpassFeedbackInfoEXT* sub_out) -> VkResult {
        VkRenderPassCreationControlEXT rpc{};
        VkRenderPassCreationFeedbackCreateInfoEXT rpfb{};
        VkRenderPassCreationControlEXT sc[2]{};
        VkRenderPassSubpassFeedbackCreateInfoEXT sfb[2]{};
        VkSubpassDescription2 subs[2]{};
        for (uint32_t s = 0; s < nsub; ++s) {
            subs[s].sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
            subs[s].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            if (preserve) {
                subs[s].preserveAttachmentCount = 1;
                subs[s].pPreserveAttachments = &preserve_id;
            }
            const bool have_ctl =
                (s == 0 && sub0_ctl) || (s == 1 && sub1_ctl);
            const bool have_fb = sub_out != nullptr;
            const void* head = nullptr;
            if (have_fb) {
                sfb[s].sType =
                    VK_STRUCTURE_TYPE_RENDER_PASS_SUBPASS_FEEDBACK_CREATE_INFO_EXT;
                sfb[s].pSubpassFeedback = &sub_out[s];
                head = &sfb[s];
            }
            if (have_ctl) {
                sc[s].sType =
                    VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT;
                sc[s].disallowMerging = (s == 0) ? sub0_dis : sub1_dis;
                sc[s].pNext = head;
                head = &sc[s];
            }
            subs[s].pNext = head;
        }
        const void* rp_head = nullptr;
        if (rp_out) {
            rpfb.sType =
                VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_FEEDBACK_CREATE_INFO_EXT;
            rpfb.pRenderPassFeedback = rp_out;
            rp_head = &rpfb;
        }
        if (rp_ctl) {
            rpc.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT;
            rpc.disallowMerging = rp_dis;
            rpc.pNext = rp_head;
            rp_head = &rpc;
        }
        VkRenderPassCreateInfo2 rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
        rpi.pNext = rp_head;
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = nsub;
        rpi.pSubpasses = subs;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkResult r = vkCreateRenderPass2(ctx.device, &rpi, nullptr, &rp);
        if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);
        return r;
    };

    VkRenderPassCreationFeedbackInfoEXT rp_out{};
    VkRenderPassSubpassFeedbackInfoEXT sub_out[2]{};
    EXPECT(make(1, false, VK_FALSE, false, VK_FALSE, false, VK_FALSE,
                false, &rp_out, sub_out) == VK_SUCCESS,
           "single-subpass feedback render pass created");
    EXPECT(rp_out.postMergeSubpassCount == 1 &&
               sub_out[0].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_NOT_MERGED_SINGLE_SUBPASS_EXT &&
               sub_out[0].postMergeIndex == 0,
           "single-subpass feedback reports count 1 and SINGLE_SUBPASS");
    if (dump) {
        dump->push_back(rp_out.postMergeSubpassCount);
        dump->push_back(static_cast<uint32_t>(sub_out[0].subpassMergeStatus));
        dump->push_back(sub_out[0].postMergeIndex);
    }

    rp_out = {};
    sub_out[0] = {};
    sub_out[1] = {};
    EXPECT(make(2, false, VK_FALSE, false, VK_FALSE, false, VK_FALSE, true,
                &rp_out, sub_out) == VK_SUCCESS,
           "two-subpass preserve-attachment feedback render pass created");
    EXPECT(rp_out.postMergeSubpassCount == 2 &&
               sub_out[0].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_NOT_MERGED_UNSPECIFIED_EXT &&
               sub_out[1].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_NOT_MERGED_UNSPECIFIED_EXT &&
               sub_out[0].postMergeIndex == 0 &&
               sub_out[1].postMergeIndex == 1,
           "unmerged two-subpass feedback reports actual count and indices");
    if (dump) {
        dump->push_back(rp_out.postMergeSubpassCount);
        dump->push_back(static_cast<uint32_t>(sub_out[0].subpassMergeStatus));
        dump->push_back(static_cast<uint32_t>(sub_out[1].subpassMergeStatus));
        dump->push_back(sub_out[1].postMergeIndex);
    }

    rp_out = {};
    sub_out[0] = {};
    sub_out[1] = {};
    EXPECT(make(2, true, VK_TRUE, false, VK_FALSE, false, VK_FALSE, false,
                &rp_out, sub_out) == VK_SUCCESS,
           "render-pass disallowMerging feedback render pass created");
    EXPECT(rp_out.postMergeSubpassCount == 2 &&
               sub_out[0].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_DISALLOWED_EXT &&
               sub_out[1].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_DISALLOWED_EXT,
           "render-pass disallowMerging reports DISALLOWED for all subpasses");
    if (dump) {
        dump->push_back(static_cast<uint32_t>(sub_out[0].subpassMergeStatus));
        dump->push_back(static_cast<uint32_t>(sub_out[1].subpassMergeStatus));
    }

    rp_out = {};
    sub_out[0] = {};
    sub_out[1] = {};
    EXPECT(make(2, false, VK_FALSE, false, VK_FALSE, true, VK_TRUE, false,
                &rp_out, sub_out) == VK_SUCCESS,
           "subpass disallowMerging feedback render pass created");
    EXPECT(sub_out[0].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_NOT_MERGED_UNSPECIFIED_EXT &&
               sub_out[1].subpassMergeStatus ==
                   VK_SUBPASS_MERGE_STATUS_DISALLOWED_EXT,
           "subpass disallowMerging marks only that subpass DISALLOWED");
    if (dump) {
        dump->push_back(static_cast<uint32_t>(sub_out[0].subpassMergeStatus));
        dump->push_back(static_cast<uint32_t>(sub_out[1].subpassMergeStatus));
    }

    // Negative validation: null feedback pointers, non-boolean control, and
    // unknown/duplicate pNext structures reject without leaking handles.
    {
        VkSubpassDescription2 sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        VkRenderPassCreateInfo2 rpi{};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        VkRenderPass rp = VK_NULL_HANDLE;
        VkRenderPassCreationFeedbackCreateInfoEXT rpfb{};
        rpfb.sType =
            VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_FEEDBACK_CREATE_INFO_EXT;
        rpfb.pRenderPassFeedback = nullptr;
        rpi.pNext = &rpfb;
        EXPECT(vkCreateRenderPass2(ctx.device, &rpi, nullptr, &rp) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   rp == VK_NULL_HANDLE,
               "null pRenderPassFeedback rejected");
        rpi.pNext = nullptr;
        VkRenderPassSubpassFeedbackCreateInfoEXT sfb{};
        sfb.sType =
            VK_STRUCTURE_TYPE_RENDER_PASS_SUBPASS_FEEDBACK_CREATE_INFO_EXT;
        sfb.pSubpassFeedback = nullptr;
        sub.pNext = &sfb;
        EXPECT(vkCreateRenderPass2(ctx.device, &rpi, nullptr, &rp) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   rp == VK_NULL_HANDLE,
               "null pSubpassFeedback rejected");
        sub.pNext = nullptr;
        VkRenderPassCreationControlEXT ctl{};
        ctl.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT;
        ctl.disallowMerging = static_cast<VkBool32>(2);
        rpi.pNext = &ctl;
        EXPECT(vkCreateRenderPass2(ctx.device, &rpi, nullptr, &rp) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   rp == VK_NULL_HANDLE,
               "non-boolean disallowMerging rejected");
        ctl.disallowMerging = VK_FALSE;
        VkRenderPassCreationControlEXT ctl2 = ctl;
        ctl.pNext = &ctl2;
        EXPECT(vkCreateRenderPass2(ctx.device, &rpi, nullptr, &rp) ==
                       VK_ERROR_INITIALIZATION_FAILED &&
                   rp == VK_NULL_HANDLE,
               "duplicate CreationControl rejected");
        ctl.pNext = nullptr;
        VkBaseInStructure unknown{};
        unknown.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        rpi.pNext = &unknown;
        EXPECT(vkCreateRenderPass2(ctx.device, &rpi, nullptr, &rp) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   rp == VK_NULL_HANDLE,
               "unknown render-pass pNext rejected");
        rpi.pNext = nullptr;
        sub.pNext = &rpfb;
        VkRenderPassCreationFeedbackInfoEXT out_fb{};
        rpfb.pRenderPassFeedback = &out_fb;
        EXPECT(vkCreateRenderPass2(ctx.device, &rpi, nullptr, &rp) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   rp == VK_NULL_HANDLE,
               "render-pass feedback misplaced on subpass rejected");
    }

    std::printf("conformance: VK_EXT_subpass_merge_feedback contract "
                "verified\n");
    return true;
}

bool test_line_rasterization(Ctx& ctx, std::vector<uint32_t>* dump) {
    // VK_KHR_line_rasterization / VK_EXT_line_rasterization shared
    // RefBackend/RTL contract: metadata, truthful rectangularLines feature
    // and lineSubPixelPrecisionBits property, graphics pipeline mode gating
    // and loud negative validation for malformed line state and stippling.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t khr_count = 0, ext_count = 0;
    bool khr_v1 = false, ext_v1 = false;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName, "VK_KHR_line_rasterization") == 0) {
            ++khr_count;
            khr_v1 = e.specVersion == 1;
        }
        if (std::strcmp(e.extensionName, "VK_EXT_line_rasterization") == 0) {
            ++ext_count;
            ext_v1 = e.specVersion == 1;
        }
    }
    EXPECT(khr_count == 1 && khr_v1,
           "VK_KHR_line_rasterization advertised once at spec version 1");
    EXPECT(ext_count == 1 && ext_v1,
           "VK_EXT_line_rasterization alias advertised once at spec version 1");

    VkPhysicalDeviceLineRasterizationFeaturesKHR line_feat{};
    line_feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 lf2{};
    lf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    lf2.pNext = &line_feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &lf2);
    EXPECT(line_feat.rectangularLines == VK_TRUE &&
               line_feat.bresenhamLines == VK_FALSE &&
               line_feat.smoothLines == VK_FALSE &&
               line_feat.stippledRectangularLines == VK_FALSE &&
               line_feat.stippledBresenhamLines == VK_FALSE &&
               line_feat.stippledSmoothLines == VK_FALSE,
           "line features truthfully report rectangularLines only");
    VkPhysicalDeviceLineRasterizationPropertiesKHR line_prop{};
    line_prop.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 lp2{};
    lp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    lp2.pNext = &line_prop;
    vkGetPhysicalDeviceProperties2(ctx.phys, &lp2);
    EXPECT(line_prop.lineSubPixelPrecisionBits == 4,
           "lineSubPixelPrecisionBits is 4 on both backends");
    if (dump) {
        dump->push_back(khr_count == 1 && khr_v1 ? 1u : 0u);
        dump->push_back(ext_count == 1 && ext_v1 ? 1u : 0u);
        dump->push_back(line_feat.rectangularLines == VK_TRUE ? 1u : 0u);
        dump->push_back(line_prop.lineSubPixelPrecisionBits);
    }

    const std::vector<uint8_t> vs_blob =
        read_file(std::string(AURORA_SPV_DIR) + "/triangle.vert.spv");
    const std::vector<uint8_t> fs_blob =
        read_file(std::string(AURORA_SPV_DIR) + "/triangle.frag.spv");
    EXPECT(!vs_blob.empty() && !fs_blob.empty(),
           "triangle line-contract shaders available");
    if (vs_blob.empty() || fs_blob.empty()) return false;
    VkShaderModuleCreateInfo vs_smi{};
    vs_smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vs_smi.codeSize = vs_blob.size();
    vs_smi.pCode = reinterpret_cast<const uint32_t*>(vs_blob.data());
    VkShaderModuleCreateInfo fs_smi = vs_smi;
    fs_smi.codeSize = fs_blob.size();
    fs_smi.pCode = reinterpret_cast<const uint32_t*>(fs_blob.data());
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &vs_smi, nullptr, &vs));
    VK_CHECK(vkCreateShaderModule(ctx.device, &fs_smi, nullptr, &fs));

    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));

    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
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
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkVertexInputBindingDescription vbind{0, 20,
                                          VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattr[2] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 8}};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &vbind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = vattr;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    VkViewport vp{0, 0, 8, 8, 0, 1};
    VkRect2D sc{{0, 0}, {8, 8}};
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
    rs.lineWidth = 2.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkGraphicsPipelineCreateInfo gpi{};
    gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpi.stageCount = 2;
    gpi.pStages = stages;
    gpi.pVertexInputState = &vis;
    gpi.pInputAssemblyState = &ias;
    gpi.pViewportState = &vps;
    gpi.pMultisampleState = &ms;
    gpi.pColorBlendState = &cbs;
    gpi.layout = layout;
    gpi.renderPass = rp;

    auto create_with = [&](const VkPipelineRasterizationLineStateCreateInfoKHR* line,
                           const VkPipelineDynamicStateCreateInfo* dyn) {
        VkPipeline p = VK_NULL_HANDLE;
        VkPipelineRasterizationStateCreateInfo local_rs = rs;
        local_rs.pNext = line;
        VkGraphicsPipelineCreateInfo ci = gpi;
        ci.pRasterizationState = &local_rs;
        ci.pDynamicState = dyn;
        VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &ci, nullptr, &p);
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        return r;
    };
    VkPipelineRasterizationLineStateCreateInfoKHR line{};
    line.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR;
    line.lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR;
    EXPECT(create_with(&line, nullptr) == VK_SUCCESS,
           "DEFAULT line rasterization pipeline accepted");
    line.lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_RECTANGULAR_KHR;
    EXPECT(create_with(&line, nullptr) == VK_SUCCESS,
           "RECTANGULAR line rasterization pipeline accepted");
    // EXT alias enum and structure spellings share the KHR value/type.
    line.lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT;
    EXPECT(create_with(&line, nullptr) == VK_SUCCESS,
           "EXT rectangular alias pipeline accepted");
    line.lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;
    EXPECT(create_with(&line, nullptr) == VK_ERROR_FEATURE_NOT_PRESENT,
           "BRESENHAM line pipeline rejected without bresenhamLines");
    line.lineRasterizationMode =
        VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_KHR;
    EXPECT(create_with(&line, nullptr) == VK_ERROR_FEATURE_NOT_PRESENT,
           "smooth line pipeline rejected without smoothLines");
    line.lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR;
    line.stippledLineEnable = VK_TRUE;
    line.lineStippleFactor = 1;
    line.lineStipplePattern = 0xFFFF;
    EXPECT(create_with(&line, nullptr) == VK_ERROR_FEATURE_NOT_PRESENT,
           "stippled line pipeline rejected loudly");
    line.lineStippleFactor = 0;
    EXPECT(create_with(&line, nullptr) == VK_ERROR_INITIALIZATION_FAILED,
           "stippled factor 0 rejected");
    line.stippledLineEnable = VK_FALSE;
    line.lineStippleFactor = 0;
    line.lineStipplePattern = 0;
    EXPECT(create_with(&line, nullptr) == VK_SUCCESS,
           "ignored stipple factor/pattern accepted when stippling is off");
    line.lineRasterizationMode = static_cast<VkLineRasterizationModeKHR>(99);
    EXPECT(create_with(&line, nullptr) == VK_ERROR_INITIALIZATION_FAILED,
           "invalid lineRasterizationMode rejected");
    line.lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR;
    line.stippledLineEnable = static_cast<VkBool32>(2);
    EXPECT(create_with(&line, nullptr) == VK_ERROR_INITIALIZATION_FAILED,
           "non-boolean stippledLineEnable rejected");
    line.stippledLineEnable = VK_FALSE;
    VkPipelineRasterizationLineStateCreateInfoKHR line2 = line;
    line.pNext = &line2;
    EXPECT(create_with(&line, nullptr) == VK_ERROR_INITIALIZATION_FAILED,
           "duplicate line state rejected");
    line.pNext = nullptr;
    VkBaseInStructure unknown{};
    unknown.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    line.pNext = &unknown;
    EXPECT(create_with(&line, nullptr) == VK_ERROR_FEATURE_NOT_PRESENT,
           "unknown line state pNext rejected");
    line.pNext = nullptr;
    VkDynamicState dyn_state = VK_DYNAMIC_STATE_LINE_STIPPLE_KHR;
    VkPipelineDynamicStateCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dci.dynamicStateCount = 1;
    dci.pDynamicStates = &dyn_state;
    EXPECT(create_with(nullptr, &dci) == VK_ERROR_FEATURE_NOT_PRESENT,
           "VK_DYNAMIC_STATE_LINE_STIPPLE_KHR rejected because stippling is "
           "unsupported");

    vkDestroyRenderPass(ctx.device, rp, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    std::printf("conformance: VK_KHR_line_rasterization contract verified\n");
    return true;
}

bool test_global_priority(Ctx& ctx, std::vector<uint32_t>* dump) {
    // VK_KHR_global_priority / VK_EXT_global_priority_query /
    // VK_EXT_global_priority shared RefBackend/RTL contract: metadata,
    // truthful feature/property reporting, extension-only devices and queue
    // creation priority pNext validation.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t khr_count = 0, query_count = 0, legacy_count = 0;
    bool khr_v1 = false, query_v1 = false, legacy_v2 = false;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName, "VK_KHR_global_priority") == 0) {
            ++khr_count;
            khr_v1 = e.specVersion == 1;
        }
        if (std::strcmp(e.extensionName,
                        "VK_EXT_global_priority_query") == 0) {
            ++query_count;
            query_v1 = e.specVersion == 1;
        }
        if (std::strcmp(e.extensionName, "VK_EXT_global_priority") == 0) {
            ++legacy_count;
            legacy_v2 = e.specVersion == 2;
        }
    }
    EXPECT(khr_count == 1 && khr_v1,
           "VK_KHR_global_priority advertised once at spec version 1");
    EXPECT(query_count == 1 && query_v1,
           "VK_EXT_global_priority_query advertised once at spec version 1");
    EXPECT(legacy_count == 1 && legacy_v2,
           "VK_EXT_global_priority advertised once at spec version 2");

    VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &feat;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(feat.globalPriorityQuery == VK_TRUE,
           "globalPriorityQuery feature queried true");
    VkPhysicalDeviceGlobalPriorityQueryFeaturesEXT feat_ext{};
    feat_ext.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 f2_ext{};
    f2_ext.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2_ext.pNext = &feat_ext;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2_ext);
    EXPECT(feat_ext.globalPriorityQuery == VK_TRUE,
           "globalPriorityQuery EXT alias queried true");

    VkQueueFamilyGlobalPriorityPropertiesKHR props{};
    props.sType =
        VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR;
    VkQueueFamilyProperties2 qf{};
    qf.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
    qf.pNext = &props;
    uint32_t qcount = 1;
    vkGetPhysicalDeviceQueueFamilyProperties2(ctx.phys, &qcount, &qf);
    bool unused_zero = true;
    for (uint32_t i = 1; i < VK_MAX_GLOBAL_PRIORITY_SIZE_KHR; ++i)
        if (props.priorities[i] != 0) unused_zero = false;
    EXPECT(qcount == 1 && props.priorityCount == 1 &&
               props.priorities[0] == VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR &&
               unused_zero && qf.pNext == &props,
           "queue family reports only MEDIUM global priority with zeroed "
           "unused slots");
    VkQueueFamilyGlobalPriorityPropertiesEXT props_ext{};
    props_ext.sType =
        VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_EXT;
    VkQueueFamilyProperties2 qf_ext{};
    qf_ext.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
    qf_ext.pNext = &props_ext;
    uint32_t qcount_ext = 1;
    vkGetPhysicalDeviceQueueFamilyProperties2(ctx.phys, &qcount_ext, &qf_ext);
    EXPECT(props_ext.priorityCount == 1 &&
               props_ext.priorities[0] ==
                   VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_EXT,
           "EXT queue-family priority property alias agrees with KHR");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* khr_ext[] = {"VK_KHR_global_priority"};
    const char* ext_pair[] = {"VK_EXT_global_priority_query",
                              "VK_EXT_global_priority"};
    const char* legacy_ext[] = {"VK_EXT_global_priority"};
    VkDeviceQueueGlobalPriorityCreateInfoKHR qgp{};
    qgp.sType =
        VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR;
    qgp.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
    for (uint32_t which = 0; which < 3; ++which) {
        const char* const* names =
            which == 0 ? khr_ext : (which == 1 ? legacy_ext : ext_pair);
        const uint32_t count = which == 2 ? 2u : 1u;
        VkDeviceQueueCreateInfo qci_p = qci;
        qci_p.pNext = &qgp;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci_p;
        dci.enabledExtensionCount = count;
        dci.ppEnabledExtensionNames = names;
        VkDevice d = VK_NULL_HANDLE;
        const VkResult r = vkCreateDevice(ctx.phys, &dci, nullptr, &d);
        EXPECT(r == VK_SUCCESS && d != VK_NULL_HANDLE,
               "MEDIUM global priority queue accepted on extension device");
        if (d) {
            VkQueue q = VK_NULL_HANDLE;
            vkGetDeviceQueue(d, 0, 0, &q);
            EXPECT(q != VK_NULL_HANDLE,
                   "queue created with global priority is retrievable");
            vkDestroyDevice(d, nullptr);
        }
    }
    VkDeviceCreateInfo missing_dci{};
    missing_dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    VkDeviceQueueCreateInfo qci_missing = qci;
    qci_missing.pNext = &qgp;
    missing_dci.queueCreateInfoCount = 1;
    missing_dci.pQueueCreateInfos = &qci_missing;
    VkDevice missing_dev = VK_NULL_HANDLE;
    EXPECT(vkCreateDevice(ctx.phys, &missing_dci, nullptr, &missing_dev) ==
                   VK_ERROR_FEATURE_NOT_PRESENT &&
               missing_dev == VK_NULL_HANDLE,
           "global priority queue create info requires extension");
    if (missing_dev) vkDestroyDevice(missing_dev, nullptr);

    VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR qfeat{};
    qfeat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
    qfeat.globalPriorityQuery = VK_TRUE;
    VkDeviceQueueGlobalPriorityCreateInfoKHR qgp_low = qgp;
    qgp_low.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;
    VkDeviceQueueCreateInfo qci_low = qci;
    qci_low.pNext = &qgp_low;
    VkDeviceCreateInfo low_dci{};
    low_dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    low_dci.pNext = &qfeat;
    low_dci.queueCreateInfoCount = 1;
    low_dci.pQueueCreateInfos = &qci_low;
    low_dci.enabledExtensionCount = 1;
    low_dci.ppEnabledExtensionNames = khr_ext;
    VkDevice low_dev = VK_NULL_HANDLE;
    EXPECT(vkCreateDevice(ctx.phys, &low_dci, nullptr, &low_dev) ==
                   VK_ERROR_INITIALIZATION_FAILED &&
               low_dev == VK_NULL_HANDLE,
           "unreported LOW global priority rejected with query feature");
    if (low_dev) vkDestroyDevice(low_dev, nullptr);
    VkDeviceQueueGlobalPriorityCreateInfoKHR qgp_bad = qgp;
    qgp_bad.globalPriority = static_cast<VkQueueGlobalPriorityKHR>(77);
    VkDeviceQueueCreateInfo qci_bad = qci;
    qci_bad.pNext = &qgp_bad;
    VkDeviceCreateInfo bad_dci = low_dci;
    bad_dci.pNext = nullptr;
    bad_dci.pQueueCreateInfos = &qci_bad;
    VkDevice bad_dev = VK_NULL_HANDLE;
    EXPECT(vkCreateDevice(ctx.phys, &bad_dci, nullptr, &bad_dev) ==
                   VK_ERROR_INITIALIZATION_FAILED &&
               bad_dev == VK_NULL_HANDLE,
           "invalid global priority enum rejected");

    if (dump) {
        dump->push_back(khr_count == 1 && khr_v1 ? 1u : 0u);
        dump->push_back(query_count == 1 && query_v1 ? 1u : 0u);
        dump->push_back(legacy_count == 1 && legacy_v2 ? 1u : 0u);
        dump->push_back(feat.globalPriorityQuery == VK_TRUE ? 1u : 0u);
        dump->push_back(props.priorityCount);
        dump->push_back(static_cast<uint32_t>(props.priorities[0]));
        dump->push_back(unused_zero ? 1u : 0u);
    }
    std::printf("conformance: VK_KHR_global_priority contract verified\n");
    return true;
}

bool test_format_matrix(Ctx& ctx) {
    const VkFormatFeatureFlags kUniformTexel =
        VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;
    const VkFormatFeatureFlags kStorageTexel =
        VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
    const VkFormatFeatureFlags kTexelAtomic =
        VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
    const VkFormatFeatureFlags kMinmax =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
    const VkFormatFeatureFlags kVertexBuffer =
        VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
    const VkFormatFeatureFlags kBlitSrc = VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    const VkFormatFeatureFlags kBlitDst = VK_FORMAT_FEATURE_BLIT_DST_BIT;
    const VkFormatFeatureFlags kBlend =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
    const VkFormatFeatureFlags kStorageAtomic =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT;
    const VkFormatFeatureFlags kTexelBufs =
        kUniformTexel | kStorageTexel | kVertexBuffer;
    auto expect = [&](VkFormat fmt, VkFormatFeatureFlags want,
                      const char* label,
                      VkFormatFeatureFlags want_buffer = 0) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, fmt, &fp);
        EXPECT(fp.linearTilingFeatures == want, label);
        if (fp.linearTilingFeatures != want)
            std::fprintf(stderr, "  %s: fmt=%d got=0x%x want=0x%x\n", label,
                         static_cast<int>(fmt),
                         static_cast<unsigned>(fp.linearTilingFeatures),
                         static_cast<unsigned>(want));
        EXPECT(fp.optimalTilingFeatures == want &&
                   fp.bufferFeatures == want_buffer,
               (std::string(label) +
                " optimal mirrors linear, buffer features exact").c_str());
    };
    const VkFormatFeatureFlags kColorBlit =
        kColorAttach | kBlend | kBlitSrc | kBlitDst;
    expect(VK_FORMAT_R8G8B8A8_UNORM,
           kColorBlit | kTransfer | kSampled | kStorage | kLinear | kMinmax,
           "RGBA8_UNORM feature matrix", kTexelBufs);
    expect(VK_FORMAT_R8G8B8A8_SRGB,
           kColorBlit | kTransfer | kSampled | kLinear | kMinmax,
           "RGBA8_SRGB feature matrix");
    expect(VK_FORMAT_A2B10G10R10_UNORM_PACK32,
           kColorBlit | kTransfer | kSampled | kLinear,
           "RGB10A2 feature matrix", kVertexBuffer | kUniformTexel);
    expect(VK_FORMAT_R16G16B16A16_UNORM,
           kColorAttach | kTransfer | kSampled | kLinear,
           "RGBA16_UNORM feature matrix", kVertexBuffer);
    expect(VK_FORMAT_R32G32B32A32_SFLOAT,
           kColorBlit | kTransfer | kSampled | kStorage,
           "RGBA32F feature matrix", kTexelBufs);
    expect(VK_FORMAT_R32G32B32_SFLOAT, 0,
           "R32G32B32_SFLOAT vertex-only feature matrix", kVertexBuffer);
    expect(VK_FORMAT_R32G32_SFLOAT,
           kColorAttach | kBlitSrc | kBlitDst | kTransfer | kSampled |
               kStorage,
           "R32G32_SFLOAT feature matrix", kTexelBufs);
    expect(VK_FORMAT_R32G32_SINT,
           kColorAttach | kBlitSrc | kBlitDst | kTransfer | kSampled |
               kStorage,
           "R32G32_SINT feature matrix", kTexelBufs);
    expect(VK_FORMAT_R8G8B8A8_UINT,
           kColorAttach | kBlitSrc | kBlitDst | kTransfer | kSampled |
               kStorage | kMinmax,
           "RGBA8_UINT feature matrix", kTexelBufs);
    expect(VK_FORMAT_R8G8B8A8_SINT,
           kColorAttach | kBlitSrc | kBlitDst | kTransfer | kSampled |
               kStorage | kMinmax,
           "RGBA8_SINT feature matrix", kTexelBufs);
    expect(VK_FORMAT_R32_UINT,
           kColorAttach | kBlitSrc | kBlitDst | kTransfer | kSampled |
               kStorage | kStorageAtomic,
           "R32_UINT feature matrix",
           kTexelBufs | kTexelAtomic);
    expect(VK_FORMAT_R32_SINT,
           kColorAttach | kBlitSrc | kBlitDst | kTransfer | kSampled |
               kStorage | kStorageAtomic,
           "R32_SINT feature matrix",
           kTexelBufs | kTexelAtomic);
    expect(VK_FORMAT_R16G16B16A16_SFLOAT,
           kColorAttach | kBlend | kBlitSrc | kBlitDst | kTransfer |
               kSampled | kLinear | kStorage,
           "RGBA16F storage feature matrix", kTexelBufs);
    expect(VK_FORMAT_R16G16B16A16_UINT,
           kColorAttach | kBlitSrc | kBlitDst | kTransfer | kSampled |
               kStorage,
           "RGBA16_UINT feature matrix",
           kTexelBufs | VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT);
    expect(VK_FORMAT_R16G16B16A16_SINT,
           kColorAttach | kBlitSrc | kBlitDst | kTransfer | kSampled |
               kStorage,
           "RGBA16_SINT feature matrix",
           kTexelBufs | VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT);
    expect(VK_FORMAT_R32_SFLOAT,
           kColorAttach | kBlitSrc | kBlitDst | kTransfer | kSampled |
               kStorage | kStorageAtomic,
           "R32_SFLOAT feature matrix", kTexelBufs | kTexelAtomic);
    for (VkFormat f : {VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT,
                       VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT})
        expect(f, kColorAttach | kBlitSrc | kBlitDst | kTransfer | kSampled |
                      kStorage,
               "narrow integer feature matrix", kVertexBuffer | kUniformTexel);
    for (VkFormat f : {VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16G16_UINT,
                       VK_FORMAT_R16G16_SINT})
        expect(f, kColorAttach | kBlitSrc | kBlitDst | kTransfer | kSampled |
                      kStorage |
                      (f == VK_FORMAT_R16_SFLOAT
                           ? (kLinear | kBlend)
                           : (VkFormatFeatureFlags)0),
               "narrow feature matrix", kVertexBuffer | kUniformTexel);
    expect(VK_FORMAT_R16G16_SFLOAT,
           kColorAttach | kBlend | kBlitSrc | kBlitDst | kTransfer |
               kSampled | kLinear | kStorage,
           "RG16F feature matrix", kVertexBuffer | kUniformTexel);
    for (VkFormat f : kCompressed)
        expect(f, kBlitSrc | kTransfer | kSampled | kLinear | kMinmax,
               "BC compressed feature matrix");
    for (VkFormat f : kAstcLdr)
        expect(f, kBlitSrc | kTransfer | kSampled | kLinear | kMinmax,
               "ASTC LDR feature matrix");
    for (VkFormat f : kAstcHdr)
        expect(f, kTransfer | kSampled | kMinmax, "ASTC HDR feature matrix");
    expect(VK_FORMAT_R8_UNORM, kColorBlit | kTransfer | kSampled | kLinear,
           "R8_UNORM mandatory colour feature matrix",
           kVertexBuffer | kUniformTexel);
    expect(VK_FORMAT_R16_UNORM, kTransfer | kSampled | kLinear,
           "R16_UNORM shadow sampled feature matrix", kVertexBuffer);
    expect(VK_FORMAT_R8G8_UNORM, kColorBlit | kTransfer | kSampled | kLinear,
           "R8G8_UNORM feature matrix", kVertexBuffer | kUniformTexel);
    expect(VK_FORMAT_D16_UNORM,
           kTransfer | kSampled | kLinear | kDepthAttach |
               VK_FORMAT_FEATURE_BLIT_SRC_BIT |
               VK_FORMAT_FEATURE_BLIT_DST_BIT,
           "D16_UNORM shadow+depth feature matrix");
    expect(VK_FORMAT_D32_SFLOAT,
           kTransfer | kSampled | kLinear | kDepthAttach |
               VK_FORMAT_FEATURE_BLIT_SRC_BIT |
               VK_FORMAT_FEATURE_BLIT_DST_BIT,
           "D32_SFLOAT shadow+depth feature matrix");
    for (VkFormat f : {VK_FORMAT_D24_UNORM_S8_UINT,
                       VK_FORMAT_D32_SFLOAT_S8_UINT})
        expect(f, kDepthAttach | kTransfer,
               "D24S8/D32S8 depth + transfer feature matrix");
    expect(VK_FORMAT_X8_D24_UNORM_PACK32, kDepthAttach | kTransfer,
           "X8_D24_UNORM_PACK32 depth + transfer feature matrix");
    expect(VK_FORMAT_S8_UINT, kDepthAttach | kTransfer,
           "S8_UINT stencil + transfer feature matrix");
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
               ifp.maxMipLevels == 13 && ifp.maxArrayLayers == 256 &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT &&
               ifp.maxResourceSize >= (1ull << 31),
           "2D sampled RGBA8 query limits");
    // Shadow-sampled scalar formats accept transfer-only usage in both the
    // query and image creation paths; the advertised maxResourceSize must
    // meet the Vulkan 2 GiB floor.
    for (VkFormat f : {VK_FORMAT_R8_UNORM, VK_FORMAT_R16_UNORM,
                       VK_FORMAT_D32_SFLOAT}) {
        EXPECT(query(f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     0, &ifp) == VK_SUCCESS &&
                   ifp.maxResourceSize >= (1ull << 31),
               "shadow transfer-only query accepted with 2 GiB maxResourceSize");
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = f;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r == VK_SUCCESS,
               "shadow transfer-only image creation accepted");
    }
    EXPECT(query(VK_FORMAT_R8_UNORM, VK_IMAGE_TYPE_3D,
                 VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                 0, &ifp) == VK_SUCCESS &&
               ifp.maxExtent.depth == 256 && ifp.maxArrayLayers == 1,
           "3D R8 transfer-only volume query accepted");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                 0, &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 256 && ifp.maxMipLevels == 13 &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
           "2D linear colour attachment query reports 1x and array layers");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                 0, &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 256 && ifp.maxMipLevels == 13 &&
               ifp.sampleCounts == (VK_SAMPLE_COUNT_1_BIT |
                                    VK_SAMPLE_COUNT_4_BIT |
                                    VK_SAMPLE_COUNT_8_BIT),
           "2D optimal colour attachment query advertises 4x/8x");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_OPTIMAL,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
                 0, &ifp) == VK_SUCCESS &&
               ifp.sampleCounts == (VK_SAMPLE_COUNT_1_BIT |
                                    VK_SAMPLE_COUNT_4_BIT |
                                    VK_SAMPLE_COUNT_8_BIT),
           "2D optimal colour+sampled query advertises 4x/8x");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, 0,
                 &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 1 && ifp.maxMipLevels == 1 &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
           "2D storage+sampled RGBA8 query limits");
    EXPECT(query(VK_FORMAT_D16_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0,
                 &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 256 && ifp.maxMipLevels == 1 &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT,
           "D16 depth-attachment query is 1x single-mip arrayed");
    EXPECT(query(VK_FORMAT_D16_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 256 && ifp.sampleCounts ==
                                              VK_SAMPLE_COUNT_1_BIT,
           "D16 shadow sampled/transfer query preserved");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled,
                 VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 60,
           "cube query maxArrayLayers=60");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
                 VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 60,
           "cube colour-attachment query accepted");
    {
        // A rejected query must leave the whole output structure zeroed, not
        // partially written by validation paths that fail after extent setup.
        VkImageFormatProperties rejected{};
        std::memset(&rejected, 0xcd, sizeof rejected);
        EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                     VK_IMAGE_TILING_LINEAR,
                     VK_IMAGE_USAGE_STORAGE_BIT,
                     VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &rejected) !=
                       VK_SUCCESS &&
                   rejected.maxExtent.width == 0 &&
                   rejected.maxExtent.height == 0 &&
                   rejected.maxExtent.depth == 0 &&
                   rejected.maxMipLevels == 0 &&
                   rejected.maxArrayLayers == 0 &&
                   rejected.sampleCounts == 0 &&
                   rejected.maxResourceSize == 0,
               "rejected cube storage query zeroes output");
    }
    EXPECT(query(VK_FORMAT_R8G8B8A8_UINT, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 13,
           "integer sampled query maxMipLevels=13");
    EXPECT(query(VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 1 &&
               ifp.maxResourceSize >= (1ull << 31),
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
                   ifp.maxExtent.depth == 256 && ifp.maxArrayLayers == 1 &&
                   ifp.maxResourceSize >= (1ull << 31),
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
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) == VK_SUCCESS &&
               ifp.maxExtent.width == 4096 && ifp.maxExtent.height == 1 &&
               ifp.maxExtent.depth == 1 && ifp.maxArrayLayers == 256 &&
               ifp.maxMipLevels == 13 &&
               ifp.sampleCounts == VK_SAMPLE_COUNT_1_BIT &&
               ifp.maxResourceSize >= (1ull << 31),
           "1D sampled RGBA8 query limits");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
                 VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                 0, &ifp) == VK_SUCCESS &&
               ifp.maxExtent.height == 1 && ifp.maxArrayLayers == 1 &&
               ifp.maxMipLevels == 13,
           "1D colour-attachment query is single-layer 1x");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UINT, VK_IMAGE_TYPE_1D,
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 13,
           "1D integer sampled query maxMipLevels=13");
    EXPECT(query(VK_FORMAT_R8_UNORM, VK_IMAGE_TYPE_1D,
                 VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                 0, &ifp) == VK_SUCCESS &&
               ifp.maxArrayLayers == 256,
           "1D shadow transfer-only query accepted");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
                 VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_STORAGE_BIT, 0,
                 &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 256,
           "1D storage usage query accepted with one mip / 256 layers");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
                 VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
                 &ifp) == VK_SUCCESS &&
               ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 256,
           "1D storage+SAMPLED usage query accepted for the mandatory format");
    EXPECT(query(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_IMAGE_TYPE_1D,
                 VK_IMAGE_TILING_LINEAR, sampled, 0, &ifp) != VK_SUCCESS,
           "1D compressed query rejected");
    EXPECT(query(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_TYPE_1D,
                 VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &ifp) == VK_SUCCESS,
           "1D mandatory colour attachment query accepted");
    EXPECT(query(VK_FORMAT_B5G6R5_UNORM_PACK16, VK_IMAGE_TYPE_1D,
                 VK_IMAGE_TILING_LINEAR,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &ifp) != VK_SUCCESS,
           "1D unsupported colour query rejected");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
                 VK_IMAGE_TILING_LINEAR, sampled,
                 VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &ifp) != VK_SUCCESS,
           "1D cube-flag query rejected");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_OPTIMAL, sampled, 0, &ifp) == VK_SUCCESS,
           "optimal tiling query accepted");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, 0, 0, &ifp) != VK_SUCCESS,
           "zero usage query rejected");
    EXPECT(query(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled,
                 VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, &ifp) != VK_SUCCESS,
           "2D_ARRAY_COMPATIBLE query rejected");
    // Numeric colour formats allow transfer-only mip ladders on 1D/3D,
    // while the bounded RGBA32F render-target contract stays single-mip.
    for (VkFormat f : {VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                       VK_FORMAT_R16G16B16A16_UNORM,
                       VK_FORMAT_R32G32B32A32_SFLOAT}) {
        const bool rgba32f = f == VK_FORMAT_R32G32B32A32_SFLOAT;
        EXPECT(query(f, VK_IMAGE_TYPE_1D, VK_IMAGE_TILING_LINEAR,
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 0, &ifp) ==
                       VK_SUCCESS &&
                   ifp.maxMipLevels == (rgba32f ? 1u : 13u),
               "1D numeric transfer-only mip ladder; RGBA32F single mip");
        EXPECT(query(f, VK_IMAGE_TYPE_3D, VK_IMAGE_TILING_LINEAR,
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     0, &ifp) == VK_SUCCESS &&
                   ifp.maxMipLevels == (rgba32f ? 1u : 13u),
               "3D numeric transfer-only mip ladder; RGBA32F single mip");
    }
    // RGBA32F MSAA supports 4x/8x on the optimal-tiling colour-attachment
    // usage subset, including sampled fetches.
    EXPECT(query(VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_OPTIMAL,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
                 0, &ifp) == VK_SUCCESS &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0 &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_8_BIT) != 0,
           "RGBA32F colour+sampled query advertises 4x/8x");
    EXPECT(query(VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_OPTIMAL,
                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &ifp) ==
                   VK_SUCCESS &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0 &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_8_BIT) != 0,
           "RGBA32F colour-only optimal query advertises 4x/8x");
    // ASTC HDR SFLOAT has no block-texel view path and must reject the flag
    // in the query exactly as vkCreateImage does.
    EXPECT(query(VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK, VK_IMAGE_TYPE_2D,
                 VK_IMAGE_TILING_LINEAR, sampled,
                 VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                     VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
                 &ifp) != VK_SUCCESS,
           "ASTC HDR block-texel query rejected");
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
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_1D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 1, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = one;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = sampled;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r == VK_SUCCESS, "1D sampled/transfer image accepted");
    }
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_1D;
        ii.format = VK_FORMAT_R32_UINT;
        ii.extent = {8, 1, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 4;
        ii.samples = one;
        ii.tiling = VK_IMAGE_TILING_LINEAR;
        ii.usage = VK_IMAGE_USAGE_STORAGE_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r == VK_SUCCESS,
               "1D 4-layer R32_UINT storage image accepted");
    }
    fail("1D height 2 rejected", VK_IMAGE_TYPE_1D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 2, 1, 1, 1, one, 0, sampled);
    fail("1D depth 2 rejected", VK_IMAGE_TYPE_1D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 1, 2, 1, 1, one, 0, sampled);
    fail("1D compressed format rejected", VK_IMAGE_TYPE_1D,
         VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, 1, 1, 1, 1, one, 0, sampled);
    fail("1D unsupported colour rejected", VK_IMAGE_TYPE_1D,
         VK_FORMAT_B5G6R5_UNORM_PACK16, 8, 1, 1, 1, 1, one, 0,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    fail("1D depth attachment usage rejected", VK_IMAGE_TYPE_1D,
         VK_FORMAT_D32_SFLOAT, 8, 1, 1, 1, 1, one, 0,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    fail("1D MSAA rejected", VK_IMAGE_TYPE_1D, VK_FORMAT_R8G8B8A8_UNORM,
         8, 1, 1, 1, 1, VK_SAMPLE_COUNT_4_BIT, 0,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    fail("1D cube-compatible flag rejected", VK_IMAGE_TYPE_1D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 1, 1, 1, 1, one,
         VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, sampled);
    fail("1D arrayLayers 257 rejected", VK_IMAGE_TYPE_1D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 1, 1, 1, 257, one, 0, sampled);
    fail("1D width 4097 rejected", VK_IMAGE_TYPE_1D,
         VK_FORMAT_R8G8B8A8_UNORM, 4097, 1, 1, 1, 1, one, 0, sampled);
    fail("1D colour attachment array rejected", VK_IMAGE_TYPE_1D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 1, 1, 1, 2, one, 0,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = one;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = sampled;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r == VK_SUCCESS, "optimal tiling accepted");
    }
    fail("arrayLayers 0 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, 0, one, 0, sampled);
    fail("arrayLayers 257 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, 257, one, 0, sampled);
    fail("cube layer count 5 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 1, 5, one,
         VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, sampled);
    fail("non-square cube rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 4, 1, 1, 6, one,
         VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, sampled);
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 6;
        ii.samples = one;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r == VK_SUCCESS,
               "cube-compatible colour attachment image accepted");
    }
    fail("mipLevels 0 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 0, 1, one, 0, sampled);
    fail("mipLevels over max rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 5, 1, one, 0, sampled);
    fail("2x MSAA rejected", VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
         8, 8, 1, 1, 1, static_cast<VkSampleCountFlagBits>(2), 0,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    {
        // Multisampled colour images now legally carry SAMPLED usage with
        // COLOR_ATTACHMENT for sampler2DMS texelFetch sampling (and must
        // still reject STORAGE / non-colour-only MSAA combinations).
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_4_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r == VK_SUCCESS, "4x sampled colour usage accepted");
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_STORAGE_BIT;
        img = VK_NULL_HANDLE;
        r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r != VK_SUCCESS, "4x storage usage rejected");
    }
    {
        // Colour multisampled images do not require COLOR_ATTACHMENT usage:
        // transfer-only images are valid (resolve/copy setup paths).
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_4_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r == VK_SUCCESS,
               "4x transfer-only colour image accepted");
    }
    fail("RGBA32F 2D array without colour usage rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R32G32B32A32_SFLOAT, 8, 8, 1, 1, 2, one, 0,
         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    fail("RGBA32F cube without colour usage rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R32G32B32A32_SFLOAT, 8, 8, 1, 1, 6, one,
         VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    fail("depth with sampled usage rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_D24_UNORM_S8_UINT, 8, 8, 1, 1, 1, one, 0, sampled);
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_D16_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = one;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT;
        ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage img = VK_NULL_HANDLE;
        const VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &img);
        if (img) vkDestroyImage(ctx.device, img, nullptr);
        EXPECT(r == VK_SUCCESS,
               "D16 depth+sampled usage accepted (dual depth/sampled role)");
    }
    fail("D16 depth attachment mip2 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_D16_UNORM, 8, 8, 1, 2, 1, one, 0,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    fail("D16 depth MSAA 4x rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_D16_UNORM, 8, 8, 1, 1, 1, VK_SAMPLE_COUNT_4_BIT, 0,
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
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
    fail("3D unsupported colour rejected", VK_IMAGE_TYPE_3D,
         VK_FORMAT_B5G6R5_UNORM_PACK16, 8, 8, 2, 1, 1, one, 0, sampled);
    fail("unsupported storage format rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_B8G8R8A8_SRGB, 8, 8, 1, 1, 1, one, 0,
         VK_IMAGE_USAGE_STORAGE_BIT);
    fail("storage RGBA8 mip2 rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 1, 2, 1, one, 0,
         VK_IMAGE_USAGE_STORAGE_BIT);
    fail("unsupported sampled format rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8_SRGB, 8, 8, 1, 1, 1, one, 0, sampled);
    fail("unsupported R8G8-scaled create rejected", VK_IMAGE_TYPE_2D,
         VK_FORMAT_R8G8_USCALED, 8, 8, 1, 1, 1, one, 0, sampled);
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
    create("mag/min mismatch accepted", VK_FILTER_LINEAR, VK_FILTER_NEAREST,
           VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
           VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, 0.0f, 15.0f, 0.0f, false, 1.0f,
           true);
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

    // VK_EXT_non_seamless_cube_map metadata, standalone feature query,
    // direct/nested device gating, extension-only devices and VUID-06788
    // sampler create flag validation (other sampler forms unaffected).
    {
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      exts.data()));
        uint32_t count = 0;
        bool spec1 = false;
        for (const VkExtensionProperties& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_non_seamless_cube_map") == 0) {
                ++count;
                spec1 = e.specVersion == 1;
            }
        EXPECT(count == 1 && spec1 &&
                   VK_EXT_NON_SEAMLESS_CUBE_MAP_SPEC_VERSION == 1 &&
                   std::strcmp(VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME,
                               "VK_EXT_non_seamless_cube_map") == 0,
               "VK_EXT_non_seamless_cube_map advertised once at spec 1");
        VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT q{};
        q.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 qf2{};
        qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        qf2.pNext = &q;
        vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
        EXPECT(q.nonSeamlessCubeMap == VK_TRUE,
               "nonSeamlessCubeMap feature advertised true");

        VkSamplerCreateInfo stmp{};
        stmp.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        stmp.magFilter = stmp.minFilter = VK_FILTER_LINEAR;
        stmp.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        stmp.addressModeU = stmp.addressModeV = stmp.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_REPEAT;
        stmp.maxLod = 1.0f;
        stmp.flags = VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
        VkSampler ok_s = VK_NULL_HANDLE;
        VK_CHECK(vkCreateSampler(ctx.device, &stmp, nullptr, &ok_s));
        EXPECT(ok_s != VK_NULL_HANDLE,
               "non-seamless sampler accepted on feature device");
        if (ok_s) vkDestroySampler(ctx.device, ok_s, nullptr);
        VkSamplerCreateInfo badflags = stmp;
        badflags.flags = static_cast<VkSamplerCreateFlags>(
            VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT | 1u);
        VkSampler bad_s = VK_NULL_HANDLE;
        EXPECT(vkCreateSampler(ctx.device, &badflags, nullptr, &bad_s) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "unsupported sampler flag rejected");
        EXPECT(bad_s == VK_NULL_HANDLE,
               "rejected sampler handle stays null");

        const char* ext = "VK_EXT_non_seamless_cube_map";
        auto make_dev = [&](const void* pnext, bool with_ext,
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
            dci.enabledExtensionCount = with_ext ? 1u : 0u;
            dci.ppEnabledExtensionNames = with_ext ? &ext : nullptr;
            dci.pNext = const_cast<void*>(pnext);
            return vkCreateDevice(ctx.phys, &dci, nullptr, out);
        };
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
            EXPECT(make_dev(pn, false, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   nested ? "nested nonSeamlessCubeMap requires extension"
                          : "direct nonSeamlessCubeMap requires extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice good = VK_NULL_HANDLE;
            VK_CHECK(make_dev(pn, true, &good));
            if (good) {
                VkSampler s = VK_NULL_HANDLE;
                EXPECT(vkCreateSampler(good, &stmp, nullptr, &s) ==
                           VK_SUCCESS,
                       "non-seamless sampler on extension+feature probe "
                       "device");
                if (s) vkDestroySampler(good, s, nullptr);
                vkDestroyDevice(good, nullptr);
            }
            f.nonSeamlessCubeMap = static_cast<VkBool32>(2);
            bad = VK_NULL_HANDLE;
            EXPECT(make_dev(pn, true, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   nested ? "nested non-boolean nonSeamlessCubeMap rejected"
                          : "direct non-boolean nonSeamlessCubeMap rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(make_dev(nullptr, true, &ext_only) == VK_SUCCESS,
               "non-seamless extension-only device accepted");
        if (ext_only) {
            VkSampler s = VK_NULL_HANDLE;
            EXPECT(vkCreateSampler(ext_only, &stmp, nullptr, &s) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   "non-seamless sampler rejected without feature "
                   "(VUID 06788)");
            EXPECT(s == VK_NULL_HANDLE,
                   "rejected non-seamless sampler handle stays null");
            stmp.flags = 0;
            EXPECT(vkCreateSampler(ext_only, &stmp, nullptr, &s) ==
                       VK_SUCCESS,
                   "seamless sampler accepted on extension-only device");
            if (s) vkDestroySampler(ext_only, s, nullptr);
            vkDestroyDevice(ext_only, nullptr);
        }
    }
    // VK_EXT_legacy_vertex_attributes metadata, feature/property query and
    // direct/nested dependency/boolean device gating.
    {
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                      exts.data()));
        uint32_t count = 0;
        bool spec1 = false;
        for (const VkExtensionProperties& e : exts)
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
               "legacyVertexAttributes feature advertised true");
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
        auto make_dev = [&](const char* const* exts,
                            uint32_t ext_count, const void* pnext,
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
            EXPECT(make_dev(nullptr, 0, pn, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   nested ? "nested legacyVertexAttributes requires extension"
                          : "direct legacyVertexAttributes requires "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            bad = VK_NULL_HANDLE;
            EXPECT(make_dev(legacy_ext, 1, pn, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   nested ? "nested legacyVertexAttributes requires dynamic "
                            "vertex input dependency"
                          : "direct legacyVertexAttributes requires dynamic "
                            "vertex input dependency");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice good = VK_NULL_HANDLE;
            VK_CHECK(make_dev(both_ext, 2, pn, &good));
            if (good) vkDestroyDevice(good, nullptr);
            f.legacyVertexAttributes = static_cast<VkBool32>(2);
            bad = VK_NULL_HANDLE;
            EXPECT(make_dev(both_ext, 2, pn, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   nested ? "nested non-boolean legacyVertexAttributes "
                            "rejected"
                          : "direct non-boolean legacyVertexAttributes "
                            "rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(make_dev(both_ext, 2, nullptr, &ext_only) == VK_SUCCESS,
               "legacy extension-only device accepted");
        if (ext_only) vkDestroyDevice(ext_only, nullptr);
    }
    return true;
}

bool test_entry_points_and_opaque_addresses(Ctx& ctx) {
    const char* core_names[] = {
        "vkGetImageSparseMemoryRequirements",
        "vkGetRenderAreaGranularity",
        "vkCmdSetBlendConstants",
        "vkCmdClearAttachments",
        "vkBindBufferMemory2",
        "vkBindImageMemory2",
        "vkCmdSetDeviceMask",
        "vkCmdDispatchBase",
        "vkGetImageMemoryRequirements2",
        "vkGetBufferMemoryRequirements2",
        "vkGetImageSparseMemoryRequirements2",
        "vkTrimCommandPool",
        "vkCreateSamplerYcbcrConversion",
        "vkDestroySamplerYcbcrConversion",
        "vkCreateDescriptorUpdateTemplate",
        "vkDestroyDescriptorUpdateTemplate",
        "vkUpdateDescriptorSetWithTemplate",
        "vkGetDescriptorSetLayoutSupport",
        "vkCmdBeginRenderPass2",
        "vkCmdEndRenderPass2",
        "vkGetBufferOpaqueCaptureAddress",
        "vkGetDeviceMemoryOpaqueCaptureAddress",
        "vkCreatePrivateDataSlot",
        "vkDestroyPrivateDataSlot",
        "vkSetPrivateData",
        "vkGetPrivateData",
        "vkCmdWriteTimestamp2",
        "vkCmdSetRasterizerDiscardEnable",
        "vkGetDeviceBufferMemoryRequirements",
        "vkGetDeviceImageMemoryRequirements",
        "vkGetDeviceImageSparseMemoryRequirements",
    };
    for (const char* name : core_names)
        EXPECT(vkGetDeviceProcAddr(ctx.device, name) != nullptr,
               (std::string("core device entry point resolves: ") + name)
                   .c_str());
    const char* alias_names[] = {
        "vkGetBufferDeviceAddress",
        "vkGetBufferDeviceAddressKHR",
        "vkGetBufferOpaqueCaptureAddress",
        "vkGetBufferOpaqueCaptureAddressKHR",
        "vkGetDeviceMemoryOpaqueCaptureAddress",
        "vkGetDeviceMemoryOpaqueCaptureAddressKHR",
    };
    for (const char* name : alias_names)
        EXPECT(vkGetDeviceProcAddr(ctx.device, name) != nullptr,
               (std::string("BDA entry point resolves: ") + name).c_str());

    // Opaque capture addresses: accept valid unbound/bound handles and return
    // zero (capture replay is not advertised), never crash on bad inputs.
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 64;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bci, nullptr, &buf));
    VkBufferDeviceAddressInfo bda{};
    bda.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bda.buffer = buf;
    EXPECT(vkGetBufferOpaqueCaptureAddress(ctx.device, &bda) == 0,
           "core buffer opaque capture address returns zero");
    EXPECT(vkGetBufferOpaqueCaptureAddressKHR(ctx.device, &bda) == 0,
           "KHR buffer opaque capture address returns zero");
    bda.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    EXPECT(vkGetBufferOpaqueCaptureAddress(ctx.device, &bda) == 0,
           "buffer opaque capture address rejects bad sType with zero");
    bda.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bda.buffer = VK_NULL_HANDLE;
    EXPECT(vkGetBufferOpaqueCaptureAddress(ctx.device, &bda) == 0,
           "buffer opaque capture address rejects null buffer with zero");
    EXPECT(vkGetBufferOpaqueCaptureAddress(ctx.device, nullptr) == 0,
           "buffer opaque capture address rejects null info with zero");

    VkMemoryRequirements buf_req{};
    vkGetBufferMemoryRequirements(ctx.device, buf, &buf_req);
    VkBufferMemoryRequirementsInfo2 bri2{};
    bri2.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
    bri2.buffer = buf;
    VkMemoryRequirements2 breq2{};
    breq2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    vkGetBufferMemoryRequirements2(ctx.device, &bri2, &breq2);
    EXPECT(breq2.memoryRequirements.size == buf_req.size &&
               breq2.memoryRequirements.alignment == buf_req.alignment &&
               breq2.memoryRequirements.memoryTypeBits ==
                   buf_req.memoryTypeBits,
           "BufferMemoryRequirements2 mirrors BufferMemoryRequirements");

    VkDeviceBufferMemoryRequirements dbmr{};
    dbmr.sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS;
    dbmr.pCreateInfo = &bci;
    VkMemoryRequirements2 dbmr_out{};
    dbmr_out.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    vkGetDeviceBufferMemoryRequirements(ctx.device, &dbmr, &dbmr_out);
    EXPECT(dbmr_out.memoryRequirements.size == buf_req.size &&
               dbmr_out.memoryRequirements.alignment ==
                   buf_req.alignment &&
               dbmr_out.memoryRequirements.memoryTypeBits ==
                   buf_req.memoryTypeBits,
           "DeviceBufferMemoryRequirements matches created buffer");

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = buf_req.size;
    mai.memoryTypeIndex = 0;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &mem));
    VkDeviceMemoryOpaqueCaptureAddressInfo dmoca{};
    dmoca.sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO;
    dmoca.memory = mem;
    EXPECT(vkGetDeviceMemoryOpaqueCaptureAddress(ctx.device, &dmoca) == 0,
           "core device memory opaque capture address returns zero");
    EXPECT(vkGetDeviceMemoryOpaqueCaptureAddressKHR(ctx.device, &dmoca) == 0,
           "KHR device memory opaque capture address returns zero");
    dmoca.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    EXPECT(vkGetDeviceMemoryOpaqueCaptureAddress(ctx.device, &dmoca) == 0,
           "device memory opaque capture address rejects bad sType with zero");
    dmoca.sType =
        VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO;
    dmoca.memory = VK_NULL_HANDLE;
    EXPECT(vkGetDeviceMemoryOpaqueCaptureAddress(ctx.device, &dmoca) == 0,
           "device memory opaque capture address rejects null memory with zero");
    EXPECT(vkGetDeviceMemoryOpaqueCaptureAddress(ctx.device, nullptr) == 0,
           "device memory opaque capture address rejects null info with zero");

    VkBindBufferMemoryInfo bind{};
    bind.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
    bind.buffer = buf;
    bind.memory = mem;
    bind.memoryOffset = 0;
    VK_CHECK(vkBindBufferMemory2(ctx.device, 1, &bind));

    // Image memory requirements / sparse count entry points.
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {8, 8, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage img = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImage(ctx.device, &ici, nullptr, &img));
    VkMemoryRequirements img_req{};
    vkGetImageMemoryRequirements(ctx.device, img, &img_req);
    VkImageMemoryRequirementsInfo2 imri2{};
    imri2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2;
    imri2.image = img;
    VkMemoryRequirements2 imr2{};
    imr2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    vkGetImageMemoryRequirements2(ctx.device, &imri2, &imr2);
    EXPECT(imr2.memoryRequirements.size == img_req.size &&
               imr2.memoryRequirements.alignment == img_req.alignment &&
               imr2.memoryRequirements.memoryTypeBits ==
                   img_req.memoryTypeBits,
           "ImageMemoryRequirements2 mirrors ImageMemoryRequirements");

    VkDeviceImageMemoryRequirements dimr{};
    dimr.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS;
    dimr.pCreateInfo = &ici;
    dimr.planeAspect = VK_IMAGE_ASPECT_NONE;
    VkMemoryRequirements2 dimr_out{};
    dimr_out.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    vkGetDeviceImageMemoryRequirements(ctx.device, &dimr, &dimr_out);
    EXPECT(dimr_out.memoryRequirements.size == img_req.size &&
               dimr_out.memoryRequirements.alignment == img_req.alignment &&
               dimr_out.memoryRequirements.memoryTypeBits ==
                   img_req.memoryTypeBits,
           "DeviceImageMemoryRequirements matches created image");

    uint32_t sparse_count = 99;
    VkImageSparseMemoryRequirementsInfo2 smri2{};
    smri2.sType = VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2;
    smri2.image = img;
    vkGetImageSparseMemoryRequirements(ctx.device, img, &sparse_count,
                                       nullptr);
    EXPECT(sparse_count == 0, "sparse image requirements count is zero");
    sparse_count = 99;
    vkGetImageSparseMemoryRequirements2(ctx.device, &smri2, &sparse_count,
                                        nullptr);
    EXPECT(sparse_count == 0,
           "sparse image requirements 2 count is zero");
    sparse_count = 99;
    vkGetDeviceImageSparseMemoryRequirements(ctx.device, &dimr, &sparse_count,
                                             nullptr);
    EXPECT(sparse_count == 0,
           "device sparse image requirements count is zero");
    vkDestroyImage(ctx.device, img, nullptr);

    // Private data slots store per-object values and reject invalid handles.
    VkPrivateDataSlotCreateInfo pdsci{};
    pdsci.sType = VK_STRUCTURE_TYPE_PRIVATE_DATA_SLOT_CREATE_INFO;
    VkPrivateDataSlot slot = VK_NULL_HANDLE;
    EXPECT(vkCreatePrivateDataSlot(ctx.device, &pdsci, nullptr, &slot) ==
               VK_SUCCESS && slot != VK_NULL_HANDLE,
           "private data slot created with privateData enabled");
    if (slot) {
        uint64_t value = 123;
        vkGetPrivateData(ctx.device, VK_OBJECT_TYPE_DEVICE,
                         reinterpret_cast<uint64_t>(ctx.device), slot, &value);
        EXPECT(value == 0, "private data defaults to zero");
        EXPECT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_DEVICE,
                                reinterpret_cast<uint64_t>(ctx.device), slot,
                                0x123456789ull) == VK_SUCCESS,
               "private data set succeeds");
        value = 0;
        vkGetPrivateData(ctx.device, VK_OBJECT_TYPE_DEVICE,
                         reinterpret_cast<uint64_t>(ctx.device), slot, &value);
        EXPECT(value == 0x123456789ull, "private data reads back");
        vkDestroyPrivateDataSlot(ctx.device, slot, nullptr);
    }
    // Unsupported feature slices reject loudly rather than silently succeeding.
    VkSamplerYcbcrConversionCreateInfo yci{};
    yci.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
    VkSamplerYcbcrConversion conv = VK_NULL_HANDLE;
    EXPECT(vkCreateSamplerYcbcrConversion(ctx.device, &yci, nullptr, &conv) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "Ycbcr conversion create rejected loudly");
    EXPECT(conv == VK_NULL_HANDLE, "Ycbcr conversion handle stays null");
    VkDescriptorUpdateTemplateCreateInfo dutci{};
    dutci.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
    VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
    EXPECT(vkCreateDescriptorUpdateTemplate(ctx.device, &dutci, nullptr,
                                            &tmpl) ==
               VK_ERROR_INITIALIZATION_FAILED,
           "empty descriptor update template rejected loudly");
    EXPECT(tmpl == VK_NULL_HANDLE, "descriptor update template stays null");

    // Bounded command-buffer state entry points record without crashing.
    EXPECT(vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS,
           "reset command buffer before bounded state test");
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &cbbi));
    const float blend[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    vkCmdSetBlendConstants(ctx.cb, blend);
    vkCmdSetRasterizerDiscardEnable(ctx.cb, VK_FALSE);
    vkCmdSetDeviceMask(ctx.cb, 1);
    VK_CHECK(vkEndCommandBuffer(ctx.cb));

    vkDestroyBuffer(ctx.device, buf, nullptr);
    vkFreeMemory(ctx.device, mem, nullptr);
    return true;
}

bool test_separate_stencil_usage_contract(Ctx& ctx,
                                           std::vector<uint32_t>* dump) {
    // VK_EXT_separate_stencil_usage / Vulkan 1.2 shared RefBackend/RTL
    // metadata and image-create contract.  The struct is accepted as core 1.2
    // (no feature struct or command), rejects unsupported formats/usages
    // loudly, and the view implicit usage is computed per aspect.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t count = 0;
    uint32_t version = 0;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName,
                        "VK_EXT_separate_stencil_usage") == 0) {
            ++count;
            version = e.specVersion;
        }
    }
    EXPECT(count == 1 && version == 1,
           "VK_EXT_separate_stencil_usage advertised once at spec version 1");
    if (dump) {
        dump->push_back(count);
        dump->push_back(version);
    }
    VkImageStencilUsageCreateInfo su{};
    su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
    su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    VkPhysicalDeviceImageFormatInfo2 qi{};
    qi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
    qi.pNext = &su;
    qi.format = VK_FORMAT_D24_UNORM_S8_UINT;
    qi.type = VK_IMAGE_TYPE_2D;
    qi.tiling = VK_IMAGE_TILING_OPTIMAL;
    qi.usage = usage;
    VkImageFormatProperties2 qp{};
    qp.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
    const VkResult qr =
        vkGetPhysicalDeviceImageFormatProperties2(ctx.phys, &qi, &qp);
    EXPECT(qr == VK_SUCCESS,
           "query with VkImageStencilUsageCreateInfo accepted");
    if (dump) {
        dump->push_back(qr == VK_SUCCESS ? 1u : 0u);
        dump->push_back(qp.imageFormatProperties.maxMipLevels);
        dump->push_back(qp.imageFormatProperties.maxArrayLayers);
    }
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
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage img = VK_NULL_HANDLE;
    const VkResult cr = vkCreateImage(ctx.device, &ii, nullptr, &img);
    EXPECT(cr == VK_SUCCESS && img != VK_NULL_HANDLE,
           "D24S8 image with separate stencil usage created");
    if (img) {
        auto make_view = [&](VkImageAspectFlags aspect,
                             const VkImageViewUsageCreateInfo* vu,
                             bool expect_ok) {
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.pNext = vu;
            vi.image = img;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_D24_UNORM_S8_UINT;
            vi.subresourceRange = {aspect, 0, 1, 0, 1};
            VkImageView v = VK_NULL_HANDLE;
            VkResult r = vkCreateImageView(ctx.device, &vi, nullptr, &v);
            if (expect_ok)
                EXPECT(r == VK_SUCCESS && v != VK_NULL_HANDLE,
                       "separate stencil usage aspect view created");
            else
                EXPECT(r != VK_SUCCESS && v == VK_NULL_HANDLE,
                       "stencil view override outside stencilUsage rejected");
            return v;
        };
        VkImageView dv =
            make_view(VK_IMAGE_ASPECT_DEPTH_BIT, nullptr, true);
        VkImageView sv =
            make_view(VK_IMAGE_ASPECT_STENCIL_BIT, nullptr, true);
        VkImageView bv =
            make_view(VK_IMAGE_ASPECT_DEPTH_BIT |
                          VK_IMAGE_ASPECT_STENCIL_BIT,
                      nullptr, true);
        VkImageViewUsageCreateInfo bad_override{};
        bad_override.sType =
            VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        bad_override.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkImageView badv = make_view(VK_IMAGE_ASPECT_STENCIL_BIT,
                                     &bad_override, false);
        if (dump) {
            dump->push_back(cr == VK_SUCCESS ? 1u : 0u);
            dump->push_back(dv ? 1u : 0u);
            dump->push_back(sv ? 1u : 0u);
            dump->push_back(bv ? 1u : 0u);
            dump->push_back(badv ? 0u : 1u);
        }
        if (dv) vkDestroyImageView(ctx.device, dv, nullptr);
        if (sv) vkDestroyImageView(ctx.device, sv, nullptr);
        if (bv) vkDestroyImageView(ctx.device, bv, nullptr);
        if (badv) vkDestroyImageView(ctx.device, badv, nullptr);
        vkDestroyImage(ctx.device, img, nullptr);
    }
    VkImageStencilUsageCreateInfo su_bad{};
    su_bad.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
    su_bad.stencilUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ii.pNext = &su_bad;
    ii.format = VK_FORMAT_D24_UNORM_S8_UINT;
    ii.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    VkImage bad_img = VK_NULL_HANDLE;
    const VkResult br =
        vkCreateImage(ctx.device, &ii, nullptr, &bad_img);
    EXPECT(br != VK_SUCCESS && bad_img == VK_NULL_HANDLE,
           "unsupported stencilUsage bit rejected loudly");
    if (dump) dump->push_back(br != VK_SUCCESS ? 1u : 0u);
    ii.pNext = &su;
    ii.format = VK_FORMAT_D32_SFLOAT;
    bad_img = VK_NULL_HANDLE;
    const VkResult fr =
        vkCreateImage(ctx.device, &ii, nullptr, &bad_img);
    EXPECT(fr != VK_SUCCESS && bad_img == VK_NULL_HANDLE,
           "depth-only format with stencilUsage rejected loudly");
    if (dump) dump->push_back(fr != VK_SUCCESS ? 1u : 0u);
    std::printf("conformance: VK_EXT_separate_stencil_usage contract "
                "verified\n");
    return true;
}

bool test_discard_rectangles(Ctx& ctx) {
    // VK_EXT_discard_rectangles (spec 2) metadata/properties/pipeline gates
    // shared by the RefBackend and RTL SimBackend.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    uint32_t dr_count = 0;
    bool dr_spec2 = false;
    for (const VkExtensionProperties& e : exts) {
        if (std::strcmp(e.extensionName, "VK_EXT_discard_rectangles") == 0) {
            ++dr_count;
            dr_spec2 = e.specVersion == 2;
        }
    }
    EXPECT(dr_count == 1 && dr_spec2 &&
               VK_EXT_DISCARD_RECTANGLES_SPEC_VERSION == 2 &&
               std::strcmp(VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME,
                           "VK_EXT_discard_rectangles") == 0,
           "VK_EXT_discard_rectangles advertised once at spec version 2");
    VkPhysicalDeviceDiscardRectanglePropertiesEXT dp{};
    dp.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &dp;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(dp.maxDiscardRectangles == 4,
           "maxDiscardRectangles reports the bounded 4-rectangle limit");
    for (const char* cmd : {"vkCmdSetDiscardRectangleEXT",
                            "vkCmdSetDiscardRectangleEnableEXT",
                            "vkCmdSetDiscardRectangleModeEXT"})
        EXPECT(vkGetDeviceProcAddr(ctx.device, cmd) != nullptr,
               (std::string("discard rectangle entry point: ") + cmd).c_str());

    auto make_probe = [&](bool with_ext, VkDevice* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* ext = "VK_EXT_discard_rectangles";
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = with_ext ? 1u : 0u;
        dci.ppEnabledExtensionNames = with_ext ? &ext : nullptr;
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };
    {
        VkDevice ok = VK_NULL_HANDLE;
        VK_CHECK(make_probe(true, &ok));
        if (ok) vkDestroyDevice(ok, nullptr);
        VkDevice noext = VK_NULL_HANDLE;
        VK_CHECK(make_probe(false, &noext));
        if (noext) {
            for (const char* cmd : {"vkCmdSetDiscardRectangleEXT",
                                    "vkCmdSetDiscardRectangleEnableEXT",
                                    "vkCmdSetDiscardRectangleModeEXT"})
                EXPECT(vkGetDeviceProcAddr(noext, cmd) == nullptr,
                       (std::string("discard command hidden without "
                                    "extension: ") +
                        cmd)
                           .c_str());
            vkDestroyDevice(noext, nullptr);
        }
    }
    // Pipeline create pNext gating and spec VUID rejects (extension enabled
    // device).  Both dynamic-rendering and render-pass pipelines share the
    // same validation; a dynamic-rendering pipeline keeps this focused.
    {
        auto blob = read_file(std::string(AURORA_SPV_DIR) +
                              "/depth_tri.vert.spv");
        auto fblob = read_file(std::string(AURORA_SPV_DIR) +
                               "/depth_tri.frag.spv");
        if (blob.empty() || fblob.empty()) {
            EXPECT(false, "discard rectangle shaders present");
            return false;
        }
        VkShaderModuleCreateInfo vsmi{};
        vsmi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        vsmi.codeSize = blob.size();
        vsmi.pCode = reinterpret_cast<const uint32_t*>(blob.data());
        VkShaderModule vs = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(ctx.device, &vsmi, nullptr, &vs));
        VkShaderModuleCreateInfo fsmi = vsmi;
        fsmi.codeSize = fblob.size();
        fsmi.pCode = reinterpret_cast<const uint32_t*>(fblob.data());
        VkShaderModule fs = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(ctx.device, &fsmi, nullptr, &fs));
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
        VkPipelineShaderStageCreateInfo st[2]{};
        st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vs;
        st[0].pName = "main";
        st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = fs;
        st[1].pName = "main";
        VkVertexInputBindingDescription vbind{
            0, 24, VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattrs[2]{};
        vattrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
        vattrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12};
        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vis.vertexBindingDescriptionCount = 1;
        vis.pVertexBindingDescriptions = &vbind;
        vis.vertexAttributeDescriptionCount = 2;
        vis.pVertexAttributeDescriptions = vattrs;
        VkPipelineInputAssemblyStateCreateInfo ias{};
        ias.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, 8, 8, 0, 1};
        VkRect2D sc{{0, 0}, {8, 8}};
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
        cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbs.attachmentCount = 1;
        cbs.pAttachments = &cba;
        VkPipelineRenderingCreateInfo pri{};
        pri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        pri.colorAttachmentCount = 1;
        VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
        pri.pColorAttachmentFormats = &cfmt;
        VkGraphicsPipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.stageCount = 2;
        ci.pStages = st;
        ci.pVertexInputState = &vis;
        ci.pInputAssemblyState = &ias;
        ci.pViewportState = &vps;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pColorBlendState = &cbs;
        ci.layout = layout;
        auto try_pipe = [&](VkDevice dev, const void* pnext,
                            const std::vector<VkDynamicState>& dyn,
                            VkResult want, const char* what) {
            VkGraphicsPipelineCreateInfo cfg = ci;
            cfg.pNext = pnext;
            VkPipelineDynamicStateCreateInfo dsi{};
            dsi.sType =
                VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
            dsi.dynamicStateCount = static_cast<uint32_t>(dyn.size());
            dsi.pDynamicStates = dyn.empty() ? nullptr : dyn.data();
            cfg.pDynamicState = dyn.empty() ? nullptr : &dsi;
            VkPipeline p = VK_NULL_HANDLE;
            VkResult r = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1,
                                                   &cfg, nullptr, &p);
            EXPECT(r == want &&
                       ((r == VK_SUCCESS) == (p != VK_NULL_HANDLE)),
                   what);
            if (p) vkDestroyPipeline(dev, p, nullptr);
        };
        const VkRect2D rects[2] = {{{0, 0}, {4, 4}}, {{4, 0}, {4, 4}}};
        VkPipelineDiscardRectangleStateCreateInfoEXT dr{};
        dr.sType =
            VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT;
        dr.discardRectangleMode = VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
        dr.discardRectangleCount = 1;
        dr.pDiscardRectangles = rects;
        dr.pNext = &pri;
        try_pipe(ctx.device, &dr, {}, VK_SUCCESS,
                 "static discard rectangle pipeline accepted");
        dr.discardRectangleMode = VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT;
        try_pipe(ctx.device, &dr, {}, VK_SUCCESS,
                 "static exclusive discard rectangle pipeline accepted");
        dr.discardRectangleMode = VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
        dr.flags = 1;
        try_pipe(ctx.device, &dr, {}, VK_ERROR_INITIALIZATION_FAILED,
                 "discard rectangle flags != 0 rejected (flags-zerobitmask)");
        dr.flags = 0;
        dr.discardRectangleMode =
            static_cast<VkDiscardRectangleModeEXT>(7);
        try_pipe(ctx.device, &dr, {}, VK_ERROR_INITIALIZATION_FAILED,
                 "invalid discardRectangleMode rejected (parameter VUID)");
        dr.discardRectangleMode = VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
        dr.discardRectangleCount = 5;
        dr.pDiscardRectangles = rects;
        try_pipe(ctx.device, &dr, {}, VK_ERROR_FEATURE_NOT_PRESENT,
                 "discardRectangleCount > maxDiscardRectangles rejected "
                 "(VUID 00582)");
        dr.discardRectangleCount = 1;
        dr.pDiscardRectangles = nullptr;
        try_pipe(ctx.device, &dr, {}, VK_ERROR_INITIALIZATION_FAILED,
                 "static non-zero discardRectangleCount null pRect rejected "
                 "(VUID 04058)");
        dr.discardRectangleCount = 0;
        dr.pDiscardRectangles = nullptr;
        try_pipe(ctx.device, &dr, {}, VK_SUCCESS,
                 "discardRectangleCount 0 accepts null pRect");
        dr.discardRectangleCount = 1;
        dr.pDiscardRectangles = rects;
        try_pipe(ctx.device, &dr,
                 {VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT}, VK_SUCCESS,
                 "dynamic discard rectangles by pNext struct accepted");
        dr.pDiscardRectangles = nullptr;
        try_pipe(ctx.device, &dr,
                 {VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT}, VK_SUCCESS,
                 "dynamic discard rectangles ignore static pRect");
        dr.pDiscardRectangles = rects;
        try_pipe(ctx.device, &dr,
                 {VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT,
                  VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT},
                 VK_ERROR_FEATURE_NOT_PRESENT,
                 "duplicate dynamic discard rectangle state rejected");
        try_pipe(ctx.device, &pri,
                 {VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT,
                  VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT,
                  VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT},
                 VK_SUCCESS,
                 "all-discard-dynamic pipeline omitting pNext struct "
                 "accepted");
        // Extension gating on a probe device without VK_EXT_discard_rectangles.
        VkDevice noext = VK_NULL_HANDLE;
        VK_CHECK(make_probe(false, &noext));
        if (noext) {
            // Create the pipeline's shader modules/layout on the probe device
            // so pipeline creation reaches the extension gate with valid
            // device-owned objects.
            VkShaderModule old_vs = vs, old_fs = fs;
            VkPipelineLayout old_layout = layout;
            VkShaderModule vs2 = VK_NULL_HANDLE, fs2 = VK_NULL_HANDLE;
            VkPipelineLayout layout2 = VK_NULL_HANDLE;
            VkResult r1 = vkCreateShaderModule(noext, &vsmi, nullptr, &vs2);
            VkResult r2 = vkCreateShaderModule(noext, &fsmi, nullptr, &fs2);
            VkResult r3 = vkCreatePipelineLayout(noext, &pli, nullptr,
                                                 &layout2);
            EXPECT(r1 == VK_SUCCESS && r2 == VK_SUCCESS &&
                       r3 == VK_SUCCESS,
                   "probe device shader/layout objects created");
            if (r1 == VK_SUCCESS && r2 == VK_SUCCESS &&
                r3 == VK_SUCCESS) {
                vs = vs2;
                fs = fs2;
                layout = layout2;
                st[0].module = vs2;
                st[1].module = fs2;
                try_pipe(noext, &dr, {}, VK_ERROR_FEATURE_NOT_PRESENT,
                         "discard rectangle pNext requires extension");
                try_pipe(noext, &pri,
                         {VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT},
                         VK_ERROR_FEATURE_NOT_PRESENT,
                         "dynamic discard rectangle state requires extension");
                try_pipe(noext, &pri,
                         {VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT},
                         VK_ERROR_FEATURE_NOT_PRESENT,
                         "dynamic discard rectangle enable requires "
                         "extension");
                try_pipe(noext, &pri,
                         {VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT},
                         VK_ERROR_FEATURE_NOT_PRESENT,
                         "dynamic discard rectangle mode requires extension");
            }
            vs = old_vs;
            fs = old_fs;
            layout = old_layout;
            st[0].module = old_vs;
            st[1].module = old_fs;
            if (layout2)
                vkDestroyPipelineLayout(noext, layout2, nullptr);
            if (vs2) vkDestroyShaderModule(noext, vs2, nullptr);
            if (fs2) vkDestroyShaderModule(noext, fs2, nullptr);
            vkDestroyDevice(noext, nullptr);
        }
        vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyShaderModule(ctx.device, vs, nullptr);
        vkDestroyShaderModule(ctx.device, fs, nullptr);
    }
    std::printf("conformance: VK_EXT_discard_rectangles metadata/properties/"
                "pipeline gates verified\n");
    return true;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_conformance: setup failed\n");
        return 1;
    }
    std::vector<uint32_t> dump;
    if (!test_memory_budget(ctx)) ++g_failures;
    if (!test_map_memory2_contract(ctx)) ++g_failures;
    if (!query_matrix(ctx, &dump)) ++g_failures;
    if (!test_shader_module_identifier(ctx)) ++g_failures;
    if (!test_pipeline_properties(ctx)) ++g_failures;
    if (!test_subgroup_size_control(ctx)) ++g_failures;
    if (!test_pipeline_executable_properties(ctx)) ++g_failures;
    if (!test_maintenance5(ctx, &dump)) ++g_failures;
    if (!test_maintenance6(ctx, &dump)) ++g_failures;
    if (!test_maintenance7(ctx, &dump)) ++g_failures;
    if (!test_image_compression_control(ctx, &dump)) ++g_failures;
    if (!test_subpass_merge_feedback(ctx, &dump)) ++g_failures;
    if (!test_astc_decode_mode(ctx, &dump)) ++g_failures;
    if (!test_line_rasterization(ctx, &dump)) ++g_failures;
    if (!test_global_priority(ctx, &dump)) ++g_failures;
    if (!test_separate_stencil_usage_contract(ctx, &dump)) ++g_failures;
    bool ok = test_limits_and_features(ctx) && test_format_matrix(ctx) &&
              test_image_query_matrix(ctx) && test_create_negative_matrix(ctx) &&
              test_sampler_limits(ctx) && test_query_consistency_breadth(ctx) &&
              test_depth_clip_control(ctx) &&
              test_depth_range_unrestricted(ctx) &&
              test_depth_clamp_zero_one(ctx) &&
              test_depth_clip_enable(ctx) &&
              test_shader_expect_assume(ctx) &&
              test_shader_relaxed_extended_instruction(ctx) &&
              test_shader_replicated_composites(ctx) &&
              test_shader_stencil_export_contract(ctx) &&
              test_shader_float_controls2(ctx) &&
              test_workgroup_memory_explicit_layout(ctx) &&
              test_subgroup_uniform_control_flow(ctx) &&
              test_maximal_reconvergence(ctx) &&
              test_depth_bias_control(ctx) &&
              test_4444_formats(ctx) && test_rgba10x6_formats(ctx) &&
              test_texel_buffer_alignment(ctx) &&
              test_pipeline_robustness_query(ctx) &&
              test_pipeline_creation_feedback(ctx) &&
              test_image_sliced_view(ctx) &&
              test_image_view_min_lod(ctx) &&
              test_image_2d_view(ctx) &&
              test_discard_rectangles(ctx);
    if (!ok) ++g_failures;
    test_device_validation(ctx);
    if (!test_update_after_bind_and_lifetime(ctx, &dump)) {
        std::fprintf(stderr, "test_conformance: lifecycle test failed\n");
        ++g_failures;
    }
    if (!test_entry_points_and_opaque_addresses(ctx)) ++g_failures;
    if (!test_descriptor_write_spillover(ctx)) ++g_failures;
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD leaves no live objects");
    if (const char* path = std::getenv("AURORA_CONFORMANCE_DUMP")) {
        std::ofstream f(path, std::ios::binary);
        if (f)
            f.write(reinterpret_cast<const char*>(dump.data()),
                    static_cast<std::streamsize>(dump.size() * 4));
    }
    if (g_failures) {
        std::fprintf(stderr, "test_conformance: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_conformance: PASS%s\n",
                ctx.sim ? " (RTL backend)" : "");
    return 0;
}
