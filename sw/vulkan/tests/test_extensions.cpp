// LLM-oriented Vulkan extension and synchronisation tests (direct ICD link).
//
// Covers the advertised device-extension list, the feature/property queries
// that back it, vkCreateDevice with those extensions enabled, timeline
// semaphores, vkQueueSubmit2/vkCmdPipelineBarrier2, the absence of the
// legacy/out-of-scope VK_KHR_cooperative_matrix extension, and the honest
// "not advertised" status of descriptor indexing and buffer device address.
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "spirv13_modules.hpp"

extern "C" int aurora_icd_live_objects(void);
int run_info_metadata_default();
int run_info_metadata_profile11();

namespace {

int g_failures = 0;

#define EXPECT(cond, msg)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,        \
                         __LINE__);                                         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define VK_CHECK(expr)                                                      \
    do {                                                                    \
        VkResult _r = (expr);                                               \
        if (_r != VK_SUCCESS) {                                             \
            std::fprintf(stderr, "FAIL: %s -> %d (%s:%d)\n", #expr,         \
                         static_cast<int>(_r), __FILE__, __LINE__);         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

bool has_extension(const std::vector<VkExtensionProperties>& exts,
                   const char* name) {
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

std::vector<uint32_t> read_spv(const char* name) {
    const std::string path = std::string(AURORA_SPV_DIR) + "/" + name;
    std::ifstream f(path, std::ios::binary);
    std::vector<uint32_t> words;
    uint32_t w = 0;
    while (f.read(reinterpret_cast<char*>(&w), sizeof w))
        words.push_back(w);
    return words;
}

// Minimal feature-free compute SPIR-V module for pipeline-creation feedback
// gating tests (no descriptor bindings, no optional capabilities).
std::vector<uint32_t> minimal_compute_spirv() {
    std::vector<uint32_t> w;
    auto ins = [&](uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    };
    w = {0x07230203u, 0x00010000u, 0u, 9u, 0u};
    ins(17, {1});                        // OpCapability Shader
    ins(14, {0, 1});                     // OpMemoryModel Logical GLSL450
    ins(15, {5, 4, 0x6e69616du});        // OpEntryPoint GLCompute %main
    ins(16, {4, 17, 1, 1, 1});           // OpExecutionMode LocalSize 1 1 1
    ins(19, {1});                        // OpTypeVoid
    ins(33, {2, 1});                     // OpTypeFunction
    ins(54, {1, 4, 0, 2});               // OpFunction %void %main
    ins(248, {5});                       // OpLabel
    ins(253, {});                        // OpReturn
    ins(56, {});                         // OpFunctionEnd
    return w;
}

VkResult create_feedback_compute_pipeline(
    VkDevice dev, const std::vector<uint32_t>& spv, bool with_feedback,
    VkPipelineCreationFeedback* fb, VkPipelineCreationFeedback* sfb,
    VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    if (spv.empty()) return VK_ERROR_INITIALIZATION_FAILED;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size() * sizeof(uint32_t);
    smi.pCode = spv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(dev, &smi, nullptr, &mod);
    if (r != VK_SUCCESS) return r;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    r = vkCreatePipelineLayout(dev, &pli, nullptr, &pl);
    if (r != VK_SUCCESS) {
        vkDestroyShaderModule(dev, mod, nullptr);
        return r;
    }
    VkPipelineCreationFeedbackCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO;
    fbci.pPipelineCreationFeedback = fb;
    fbci.pipelineStageCreationFeedbackCount = sfb ? 1u : 0u;
    fbci.pPipelineStageCreationFeedbacks = sfb;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    if (with_feedback) cpi.pNext = &fbci;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = pl;
    r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, out);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyShaderModule(dev, mod, nullptr);
    return r;
}

// Creates a compute pipeline whose descriptor set layout mirrors the
// supplied binding types.
VkResult create_typed_compute_pipeline(VkDevice dev,
                                       const std::vector<uint32_t>& spv,
                                       const std::vector<VkDescriptorType>& types,
                                       VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    if (spv.empty() || types.empty()) return VK_ERROR_INITIALIZATION_FAILED;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size() * sizeof(uint32_t);
    smi.pCode = spv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(dev, &smi, nullptr, &mod);
    if (r != VK_SUCCESS) return r;
    std::vector<VkDescriptorSetLayoutBinding> bindings(types.size());
    for (uint32_t i = 0; i < types.size(); ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = types[i];
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli{};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = static_cast<uint32_t>(bindings.size());
    dli.pBindings = bindings.data();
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
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = pl;
    r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, out);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyShaderModule(dev, mod, nullptr);
    return r;
}

// Creates a two-storage-buffer compute pipeline from a shader module.
VkResult create_atomic_compute_pipeline(VkDevice dev,
                                        const std::vector<uint32_t>& spv,
                                        VkPipeline* out) {
    return create_typed_compute_pipeline(
        dev, spv,
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        out);
}

// Creates a compute pipeline for the bounded gather shaders: one combined
// image sampler + one storage buffer, with a 16-byte push-constant range for
// the dynamic-offset shader.
VkResult create_gather_compute_pipeline(VkDevice dev,
                                        const std::vector<uint32_t>& spv,
                                        bool with_push, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    if (spv.empty()) return VK_ERROR_INITIALIZATION_FAILED;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size() * sizeof(uint32_t);
    smi.pCode = spv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(dev, &smi, nullptr, &mod);
    if (r != VK_SUCCESS) return r;
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dli{};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = 2;
    dli.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    r = vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl);
    if (r != VK_SUCCESS) {
        vkDestroyShaderModule(dev, mod, nullptr);
        return r;
    }
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 16u;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    if (with_push) {
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
    }
    VkPipelineLayout pl = VK_NULL_HANDLE;
    r = vkCreatePipelineLayout(dev, &pli, nullptr, &pl);
    if (r != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkDestroyShaderModule(dev, mod, nullptr);
        return r;
    }
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = pl;
    r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, out);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyShaderModule(dev, mod, nullptr);
    return r;
}

const char* kEnabledExtensions[] = {
    "VK_KHR_shader_float16_int8",
    "VK_KHR_16bit_storage",
    "VK_KHR_8bit_storage",
    "VK_KHR_storage_buffer_storage_class",
    "VK_KHR_shader_float_controls",
    "VK_KHR_shader_float_controls2",
    "VK_KHR_shader_non_semantic_info",
    "VK_KHR_shader_integer_dot_product",
    "VK_KHR_timeline_semaphore",
    "VK_KHR_synchronization2",
    "VK_KHR_copy_commands2",
    "VK_KHR_shader_subgroup_extended_types",
    "VK_KHR_shader_subgroup_rotate",
    "VK_KHR_shader_subgroup_uniform_control_flow",
    "VK_KHR_shader_maximal_reconvergence",
    "VK_KHR_shader_expect_assume",
    "VK_KHR_shader_relaxed_extended_instruction",
    "VK_EXT_shader_replicated_composites",
    "VK_EXT_shader_stencil_export",
    "VK_KHR_workgroup_memory_explicit_layout",
    "VK_KHR_line_rasterization",
    "VK_EXT_line_rasterization",
    "VK_KHR_global_priority",
    "VK_EXT_global_priority_query",
    "VK_EXT_global_priority",
    "VK_KHR_descriptor_update_template",
    "VK_EXT_descriptor_indexing",
    "VK_EXT_depth_bias_control",
    "VK_EXT_memory_budget",
    "VK_EXT_memory_priority",
    "VK_KHR_map_memory2",
    "VK_EXT_depth_clip_control",
    "VK_EXT_depth_clip_enable",
    "VK_EXT_depth_range_unrestricted",
    "VK_EXT_depth_clamp_control",
    "VK_EXT_depth_clamp_zero_one",
    "VK_EXT_discard_rectangles",
    "VK_EXT_non_seamless_cube_map",
    "VK_KHR_depth_clamp_zero_one",
    "VK_EXT_ycbcr_image_arrays",
    "VK_EXT_robustness2",
    "VK_EXT_image_robustness",
    "VK_EXT_shader_module_identifier",
    "VK_EXT_pipeline_properties",
    "VK_KHR_pipeline_executable_properties",
    "VK_EXT_subpass_merge_feedback",
    "VK_EXT_pipeline_robustness",
    "VK_EXT_pipeline_creation_feedback",
    "VK_EXT_mutable_descriptor_type",
    "VK_KHR_buffer_device_address",
    "VK_EXT_scalar_block_layout",
    "VK_KHR_uniform_buffer_standard_layout",
    "VK_EXT_shader_demote_to_helper_invocation",
    "VK_KHR_shader_terminate_invocation",
    "VK_KHR_zero_initialize_workgroup_memory",
    "VK_KHR_driver_properties",
    "VK_KHR_shader_atomic_int64",
    "VK_KHR_spirv_1_4",
    "VK_EXT_pipeline_protected_access",
    "VK_EXT_primitive_topology_list_restart",
    "VK_EXT_shader_atomic_float",
    "VK_EXT_shader_atomic_float2",
    "VK_EXT_texel_buffer_alignment",
    "VK_EXT_image_sliced_view_of_3d",
    "VK_EXT_image_view_min_lod",
    "VK_EXT_image_2d_view_of_3d",
    "VK_EXT_load_store_op_none",
    "VK_EXT_astc_decode_mode",
    "VK_EXT_image_compression_control",
};

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "profile11") == 0)
        return run_info_metadata_profile11();
    if (argc > 1 && std::strcmp(argv[1], "profile10") == 0) {
        int failures = 0;
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_0;
        const char* props2[] = {"VK_KHR_get_physical_device_properties2"};
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        ici.enabledExtensionCount = 1;
        ici.ppEnabledExtensionNames = props2;
        VkInstance inst = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || !inst) {
            std::fprintf(stderr,
                         "FAIL: 1.0 profile instance creation failed\n");
            return 1;
        }
        uint32_t pn = 1;
        VkPhysicalDevice phys = VK_NULL_HANDLE;
        vkEnumeratePhysicalDevices(inst, &pn, &phys);
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        if (n)
            vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                exts.data());
        bool present = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_KHR_shader_maximal_reconvergence") == 0)
                present = true;
        if (present) {
            std::fprintf(stderr,
                         "FAIL: maximal reconvergence extension visible at "
                         "Vulkan 1.0 profile\n");
            ++failures;
        }
        if (has_extension(exts, "VK_EXT_subgroup_size_control")) {
            std::fprintf(stderr,
                         "FAIL: subgroup size control extension visible at "
                         "Vulkan 1.0 profile\n");
            ++failures;
        }
        if (has_extension(exts, "VK_KHR_shader_float_controls2")) {
            std::fprintf(stderr,
                         "FAIL: shader float controls 2 extension visible at "
                         "Vulkan 1.0 profile\n");
            ++failures;
        }
        VkPhysicalDeviceShaderFloatControls2FeaturesKHR fc2_10{};
        fc2_10.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
        fc2_10.shaderFloatControls2 = VK_TRUE;
        VkDeviceCreateInfo fc2_dci10{};
        fc2_dci10.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        fc2_dci10.pNext = &fc2_10;
        const char* fc2_ext10[] = {"VK_KHR_shader_float_controls",
                                   "VK_KHR_shader_float_controls2"};
        float fc2prio = 1.0f;
        VkDeviceQueueCreateInfo fc2_qci10{};
        fc2_qci10.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        fc2_qci10.queueFamilyIndex = 0;
        fc2_qci10.queueCount = 1;
        fc2_qci10.pQueuePriorities = &fc2prio;
        fc2_dci10.queueCreateInfoCount = 1;
        fc2_dci10.pQueueCreateInfos = &fc2_qci10;
        fc2_dci10.enabledExtensionCount = 2;
        fc2_dci10.ppEnabledExtensionNames = fc2_ext10;
        VkDevice fc2_d10 = VK_NULL_HANDLE;
        VkResult fc2_r10 =
            vkCreateDevice(phys, &fc2_dci10, nullptr, &fc2_d10);
        if (fc2_r10 == VK_SUCCESS || fc2_d10) {
            std::fprintf(stderr,
                         "FAIL: shader float controls 2 accepted at Vulkan "
                         "1.0 profile\n");
            ++failures;
            if (fc2_d10) vkDestroyDevice(fc2_d10, nullptr);
        }
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
        VkPhysicalDeviceSubgroupSizeControlFeatures sscf{};
        sscf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f.pNext = &sscf;
        f2.pNext = &f;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        if (f.shaderMaximalReconvergence != VK_FALSE) {
            std::fprintf(stderr,
                         "FAIL: shaderMaximalReconvergence true at Vulkan "
                         "1.0 profile\n");
            ++failures;
        }
        if (sscf.subgroupSizeControl != VK_FALSE ||
            sscf.computeFullSubgroups != VK_FALSE) {
            std::fprintf(stderr,
                         "FAIL: subgroup size control features true at "
                         "Vulkan 1.0 profile\n");
            ++failures;
        }
        if (has_extension(exts, "VK_KHR_maintenance6")) {
            std::fprintf(stderr,
                         "FAIL: maintenance6 extension visible at Vulkan 1.0 "
                         "profile\n");
            ++failures;
        }
        if (has_extension(exts, "VK_KHR_maintenance7")) {
            std::fprintf(stderr,
                         "FAIL: maintenance7 extension visible at Vulkan 1.0 "
                         "profile\n");
            ++failures;
        }
        if (has_extension(exts, "VK_KHR_maintenance5")) {
            std::fprintf(stderr,
                         "FAIL: maintenance5 extension visible at Vulkan 1.0 "
                         "profile\n");
            ++failures;
        }
        if (!has_extension(exts, "VK_EXT_memory_priority")) {
            std::fprintf(stderr,
                         "FAIL: memory priority extension missing at Vulkan "
                         "1.0 with properties2\n");
            ++failures;
        }
        if (!has_extension(exts, "VK_KHR_map_memory2")) {
            std::fprintf(stderr,
                         "FAIL: map_memory2 extension missing at Vulkan 1.0 "
                         "(no dependencies)\n");
            ++failures;
        }
        if (!has_extension(exts, "VK_EXT_depth_range_unrestricted")) {
            std::fprintf(stderr,
                         "FAIL: depth-range-unrestricted extension missing "
                         "at Vulkan 1.0 (no dependencies)\n");
            ++failures;
        }
        {
            const char* dr_ext[] = {"VK_EXT_depth_range_unrestricted"};
            float drprio = 1.0f;
            VkDeviceQueueCreateInfo drqci{};
            drqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            drqci.queueFamilyIndex = 0;
            drqci.queueCount = 1;
            drqci.pQueuePriorities = &drprio;
            VkDeviceCreateInfo drdci{};
            drdci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            drdci.queueCreateInfoCount = 1;
            drdci.pQueueCreateInfos = &drqci;
            drdci.enabledExtensionCount = 1;
            drdci.ppEnabledExtensionNames = dr_ext;
            VkDevice drd = VK_NULL_HANDLE;
            VkResult dr = vkCreateDevice(phys, &drdci, nullptr, &drd);
            if (dr != VK_SUCCESS || !drd) {
                std::fprintf(stderr,
                             "FAIL: 1.0 depth-range-unrestricted "
                             "extension-only device creation failed (%d)\n",
                             static_cast<int>(dr));
                ++failures;
            } else {
                vkDestroyDevice(drd, nullptr);
            }
        }
        if (!has_extension(exts,
                           "VK_KHR_shader_relaxed_extended_instruction")) {
            std::fprintf(stderr,
                         "FAIL: relaxed extended-instruction extension "
                         "missing at Vulkan 1.0 with properties2\n");
            ++failures;
        }
        {
            const char* relaxed_ext[] = {
                "VK_KHR_shader_relaxed_extended_instruction"};
            float rprio = 1.0f;
            VkDeviceQueueCreateInfo rqci{};
            rqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            rqci.queueFamilyIndex = 0;
            rqci.queueCount = 1;
            rqci.pQueuePriorities = &rprio;
            VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR rf{};
            rf.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
            rf.shaderRelaxedExtendedInstruction = VK_TRUE;
            VkDeviceCreateInfo rdci{};
            rdci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            rdci.queueCreateInfoCount = 1;
            rdci.pQueueCreateInfos = &rqci;
            rdci.enabledExtensionCount = 1;
            rdci.ppEnabledExtensionNames = relaxed_ext;
            rdci.pNext = &rf;
            VkDevice rd = VK_NULL_HANDLE;
            if (vkCreateDevice(phys, &rdci, nullptr, &rd) != VK_SUCCESS ||
                !rd) {
                std::fprintf(stderr,
                             "FAIL: 1.0 properties2 relaxed "
                             "extension+feature device creation failed\n");
                ++failures;
            } else {
                vkDestroyDevice(rd, nullptr);
            }
        }
        if (!has_extension(exts, "VK_EXT_shader_replicated_composites")) {
            std::fprintf(stderr,
                         "FAIL: shader-replicated-composites extension "
                         "missing at Vulkan 1.0 with properties2\n");
            ++failures;
        }
        if (!has_extension(exts, "VK_EXT_shader_stencil_export")) {
            std::fprintf(stderr,
                         "FAIL: shader-stencil-export extension missing at "
                         "Vulkan 1.0 with properties2\n");
            ++failures;
        }
        {
            const char* se_ext[] = {"VK_EXT_shader_stencil_export"};
            float seprio = 1.0f;
            VkDeviceQueueCreateInfo seqci{};
            seqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            seqci.queueFamilyIndex = 0;
            seqci.queueCount = 1;
            seqci.pQueuePriorities = &seprio;
            VkDeviceCreateInfo sedci{};
            sedci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            sedci.queueCreateInfoCount = 1;
            sedci.pQueueCreateInfos = &seqci;
            sedci.enabledExtensionCount = 1;
            sedci.ppEnabledExtensionNames = se_ext;
            VkDevice sedev = VK_NULL_HANDLE;
            if (vkCreateDevice(phys, &sedci, nullptr, &sedev) !=
                    VK_SUCCESS || !sedev) {
                std::fprintf(stderr,
                             "FAIL: 1.0 extension-only stencil-export device "
                             "creation failed\n");
                ++failures;
            } else {
                vkDestroyDevice(sedev, nullptr);
            }
        }
        {
            const char* rep_ext[] = {
                "VK_EXT_shader_replicated_composites"};
            float rprio = 1.0f;
            VkDeviceQueueCreateInfo rqci{};
            rqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            rqci.queueFamilyIndex = 0;
            rqci.queueCount = 1;
            rqci.pQueuePriorities = &rprio;
            VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT rf{};
            rf.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
            rf.shaderReplicatedComposites = VK_TRUE;
            VkDeviceCreateInfo rdci{};
            rdci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            rdci.queueCreateInfoCount = 1;
            rdci.pQueueCreateInfos = &rqci;
            rdci.enabledExtensionCount = 1;
            rdci.ppEnabledExtensionNames = rep_ext;
            rdci.pNext = &rf;
            VkDevice rd = VK_NULL_HANDLE;
            if (vkCreateDevice(phys, &rdci, nullptr, &rd) != VK_SUCCESS ||
                !rd) {
                std::fprintf(stderr,
                             "FAIL: 1.0 properties2 replicated-composites "
                             "extension+feature device creation failed\n");
                ++failures;
            } else {
                vkDestroyDevice(rd, nullptr);
            }
            VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT qf{};
            qf.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
            VkPhysicalDeviceFeatures2 qf2{};
            qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            qf2.pNext = &qf;
            vkGetPhysicalDeviceFeatures2(phys, &qf2);
            if (qf.shaderReplicatedComposites != VK_TRUE) {
                std::fprintf(stderr,
                             "FAIL: shaderReplicatedComposites feature not "
                             "true at Vulkan 1.0 with properties2\n");
                ++failures;
            }
        }
        {
            const char* mm2_ext[] = {"VK_KHR_map_memory2"};
            float mm2prio = 1.0f;
            VkDeviceQueueCreateInfo mm2qci{};
            mm2qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            mm2qci.queueFamilyIndex = 0;
            mm2qci.queueCount = 1;
            mm2qci.pQueuePriorities = &mm2prio;
            VkDeviceCreateInfo mm2dci{};
            mm2dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            mm2dci.queueCreateInfoCount = 1;
            mm2dci.pQueueCreateInfos = &mm2qci;
            mm2dci.enabledExtensionCount = 1;
            mm2dci.ppEnabledExtensionNames = mm2_ext;
            VkDevice mm2d = VK_NULL_HANDLE;
            VkResult mr = vkCreateDevice(phys, &mm2dci, nullptr, &mm2d);
            if (mr != VK_SUCCESS || !mm2d) {
                std::fprintf(stderr,
                             "FAIL: 1.0 map_memory2 extension-only device "
                             "creation failed (%d)\n",
                             static_cast<int>(mr));
                ++failures;
            } else {
                if (vkGetDeviceProcAddr(mm2d, "vkMapMemory2KHR") == nullptr ||
                    vkGetDeviceProcAddr(mm2d, "vkUnmapMemory2KHR") == nullptr) {
                    std::fprintf(stderr,
                                 "FAIL: 1.0 map_memory2 commands not "
                                 "resolved\n");
                    ++failures;
                }
                vkDestroyDevice(mm2d, nullptr);
            }
        }
        bool sep_visible = false;
        bool sep_v1 = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_EXT_separate_stencil_usage") == 0) {
                sep_visible = true;
                sep_v1 = e.specVersion == 1;
            }
        if (!sep_visible || !sep_v1) {
            std::fprintf(stderr,
                         "FAIL: separate stencil usage extension missing or "
                         "wrong spec version at Vulkan 1.0 profile\n");
            ++failures;
        } else {
            float sep_prio = 1.0f;
            VkDeviceQueueCreateInfo sep_qci{};
            sep_qci.sType =
                VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            sep_qci.queueFamilyIndex = 0;
            sep_qci.queueCount = 1;
            sep_qci.pQueuePriorities = &sep_prio;
            VkDeviceCreateInfo sep_dci{};
            sep_dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            sep_dci.queueCreateInfoCount = 1;
            sep_dci.pQueueCreateInfos = &sep_qci;
            VkDevice sep_dev = VK_NULL_HANDLE;
            if (vkCreateDevice(phys, &sep_dci, nullptr, &sep_dev) !=
                VK_SUCCESS) {
                std::fprintf(stderr,
                             "FAIL: 1.0 device without separate stencil "
                             "extension rejected\n");
                ++failures;
            } else {
                VkImageStencilUsageCreateInfo su{};
                su.sType =
                    VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
                su.stencilUsage =
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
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
                ii.usage =
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
                ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VkImage img = VK_NULL_HANDLE;
                if (vkCreateImage(sep_dev, &ii, nullptr, &img) !=
                        VK_ERROR_FEATURE_NOT_PRESENT ||
                    img != VK_NULL_HANDLE) {
                    std::fprintf(stderr,
                                 "FAIL: 1.0 image stencilUsage accepted "
                                 "without extension\n");
                    ++failures;
                }
                if (img) vkDestroyImage(sep_dev, img, nullptr);
                vkDestroyDevice(sep_dev, nullptr);
            }
            const char* sep_ext[] = {"VK_EXT_separate_stencil_usage"};
            sep_dci.enabledExtensionCount = 1;
            sep_dci.ppEnabledExtensionNames = sep_ext;
            sep_dev = VK_NULL_HANDLE;
            if (vkCreateDevice(phys, &sep_dci, nullptr, &sep_dev) !=
                VK_SUCCESS) {
                std::fprintf(stderr,
                             "FAIL: 1.0 separate stencil extension device "
                             "creation failed\n");
                ++failures;
            } else {
                VkImageStencilUsageCreateInfo su{};
                su.sType =
                    VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
                su.stencilUsage =
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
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
                ii.usage =
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
                ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VkImage img = VK_NULL_HANDLE;
                if (vkCreateImage(sep_dev, &ii, nullptr, &img) !=
                    VK_SUCCESS) {
                    std::fprintf(stderr,
                                 "FAIL: 1.0 extension-enabled image "
                                 "stencilUsage rejected\n");
                    ++failures;
                }
                if (img) vkDestroyImage(sep_dev, img, nullptr);
                vkDestroyDevice(sep_dev, nullptr);
            }
        }
        VkPhysicalDeviceMaintenance6FeaturesKHR m6f{};
        m6f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 m6f2{};
        m6f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        m6f2.pNext = &m6f;
        vkGetPhysicalDeviceFeatures2(phys, &m6f2);
        if (m6f.maintenance6 != VK_FALSE) {
            std::fprintf(stderr,
                         "FAIL: maintenance6 feature true at Vulkan 1.0 "
                         "profile\n");
            ++failures;
        }
        VkPhysicalDeviceMaintenance6PropertiesKHR m6p{};
        m6p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 m6p2{};
        m6p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        m6p2.pNext = &m6p;
        vkGetPhysicalDeviceProperties2(phys, &m6p2);
        if (m6p.blockTexelViewCompatibleMultipleLayers != VK_FALSE ||
            m6p.maxCombinedImageSamplerDescriptorCount != 1 ||
            m6p.fragmentShadingRateClampCombinerInputs != VK_FALSE) {
            std::fprintf(stderr,
                         "FAIL: maintenance6 properties inconsistent at "
                         "Vulkan 1.0 profile\n");
            ++failures;
        }
        const char* m6_ext[] = {"VK_KHR_maintenance6"};
        float m6prio10 = 1.0f;
        VkDeviceQueueCreateInfo m6qci10{};
        m6qci10.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        m6qci10.queueFamilyIndex = 0;
        m6qci10.queueCount = 1;
        m6qci10.pQueuePriorities = &m6prio10;
        VkDeviceCreateInfo m6dci{};
        m6dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        m6dci.queueCreateInfoCount = 1;
        m6dci.pQueueCreateInfos = &m6qci10;
        m6dci.enabledExtensionCount = 1;
        m6dci.ppEnabledExtensionNames = m6_ext;
        VkDevice m6d10 = VK_NULL_HANDLE;
        if (vkCreateDevice(phys, &m6dci, nullptr, &m6d10) !=
            VK_ERROR_EXTENSION_NOT_PRESENT) {
            std::fprintf(stderr,
                         "FAIL: maintenance6 extension accepted at Vulkan 1.0 "
                         "profile\n");
            ++failures;
        }
        if (m6d10) vkDestroyDevice(m6d10, nullptr);
        VkPhysicalDeviceMaintenance7FeaturesKHR m7f{};
        m7f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 m7f2{};
        m7f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        m7f2.pNext = &m7f;
        vkGetPhysicalDeviceFeatures2(phys, &m7f2);
        if (m7f.maintenance7 != VK_FALSE) {
            std::fprintf(stderr,
                         "FAIL: maintenance7 feature true at Vulkan 1.0 "
                         "profile\n");
            ++failures;
        }
        VkPhysicalDeviceMaintenance7PropertiesKHR m7p{};
        m7p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 m7p2{};
        m7p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        m7p2.pNext = &m7p;
        vkGetPhysicalDeviceProperties2(phys, &m7p2);
        if (m7p.sType !=
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR ||
            m7p.robustFragmentShadingRateAttachmentAccess != VK_FALSE ||
            m7p.separateDepthStencilAttachmentAccess != VK_FALSE ||
            m7p.maxDescriptorSetTotalUniformBuffersDynamic != 16 ||
            m7p.maxDescriptorSetTotalStorageBuffersDynamic != 64 ||
            m7p.maxDescriptorSetTotalBuffersDynamic != 80 ||
            m7p.maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic !=
                16 ||
            m7p.maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic !=
                64 ||
            m7p.maxDescriptorSetUpdateAfterBindTotalBuffersDynamic != 80) {
            std::fprintf(stderr,
                         "FAIL: maintenance7 properties inconsistent at "
                         "Vulkan 1.0 profile\n");
            ++failures;
        }
        const char* m7_ext[] = {"VK_KHR_maintenance7"};
        VkDeviceCreateInfo m7dci{};
        m7dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        m7dci.queueCreateInfoCount = 1;
        m7dci.pQueueCreateInfos = &m6qci10;
        m7dci.enabledExtensionCount = 1;
        m7dci.ppEnabledExtensionNames = m7_ext;
        VkDevice m7d10 = VK_NULL_HANDLE;
        if (vkCreateDevice(phys, &m7dci, nullptr, &m7d10) !=
            VK_ERROR_EXTENSION_NOT_PRESENT) {
            std::fprintf(stderr,
                         "FAIL: maintenance7 extension accepted at Vulkan 1.0 "
                         "profile\n");
            ++failures;
        }
        if (m7d10) vkDestroyDevice(m7d10, nullptr);
        VkPhysicalDeviceMaintenance5FeaturesKHR m5f{};
        m5f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 m5f2{};
        m5f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        m5f2.pNext = &m5f;
        vkGetPhysicalDeviceFeatures2(phys, &m5f2);
        if (m5f.maintenance5 != VK_FALSE) {
            std::fprintf(stderr,
                         "FAIL: maintenance5 feature true at Vulkan 1.0 "
                         "profile\n");
            ++failures;
        }
        VkPhysicalDeviceMaintenance5PropertiesKHR m5p{};
        m5p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 m5p2{};
        m5p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        m5p2.pNext = &m5p;
        vkGetPhysicalDeviceProperties2(phys, &m5p2);
        if (m5p.polygonModePointSize != VK_TRUE ||
            m5p.nonStrictWideLinesUseParallelogram != VK_TRUE ||
            m5p.earlyFragmentMultisampleCoverageAfterSampleCounting !=
                VK_FALSE ||
            m5p.depthStencilSwizzleOneSupport != VK_FALSE) {
            std::fprintf(stderr,
                         "FAIL: maintenance5 properties inconsistent at "
                         "Vulkan 1.0 profile\n");
            ++failures;
        }
        const char* m5_ext[] = {"VK_KHR_maintenance5"};
        VkDeviceCreateInfo m5dci{};
        m5dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        m5dci.queueCreateInfoCount = 1;
        m5dci.pQueueCreateInfos = &m6qci10;
        m5dci.enabledExtensionCount = 1;
        m5dci.ppEnabledExtensionNames = m5_ext;
        VkDevice m5d10 = VK_NULL_HANDLE;
        if (vkCreateDevice(phys, &m5dci, nullptr, &m5d10) !=
            VK_ERROR_EXTENSION_NOT_PRESENT) {
            std::fprintf(stderr,
                         "FAIL: maintenance5 extension accepted at Vulkan "
                         "1.0 profile\n");
            ++failures;
        }
        if (m5d10) vkDestroyDevice(m5d10, nullptr);
        VkDevice d10 = VK_NULL_HANDLE;
        float prio10 = 1.0f;
        VkDeviceQueueCreateInfo qci10{};
        qci10.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci10.queueFamilyIndex = 0;
        qci10.queueCount = 1;
        qci10.pQueuePriorities = &prio10;
        const char* ssc_ext[] = {"VK_EXT_subgroup_size_control"};
        VkDeviceCreateInfo dci10{};
        dci10.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci10.queueCreateInfoCount = 1;
        dci10.pQueueCreateInfos = &qci10;
        dci10.enabledExtensionCount = 1;
        dci10.ppEnabledExtensionNames = ssc_ext;
        if (vkCreateDevice(phys, &dci10, nullptr, &d10) !=
            VK_ERROR_EXTENSION_NOT_PRESENT) {
            std::fprintf(stderr,
                         "FAIL: subgroup size control extension accepted at "
                         "Vulkan 1.0 profile\n");
            ++failures;
        }
        if (d10) vkDestroyDevice(d10, nullptr);
        vkDestroyInstance(inst, nullptr);
        return failures ? 1 : 0;
    }
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    if (run_info_metadata_default() != 0) ++g_failures;
    {
        // Exercise the 1.1 enumeration profile in a fresh process so the
        // lazily initialized physical-device metadata starts clean.
        const pid_t pid = fork();
        if (pid == 0) {
            setenv("AURORA_VK_FORCE_API_VERSION", "1.1", 1);
            execl(argv[0], argv[0], "profile11", static_cast<char*>(nullptr));
            _exit(127);
        }
        int status = 0;
        if (pid < 0 || waitpid(pid, &status, 0) != pid ||
            !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::fprintf(stderr,
                         "FAIL: info metadata 1.1 profile child failed\n");
            ++g_failures;
        }
    }
    {
        // Vulkan 1.1 dependency metadata hides the extension below 1.1.
        const pid_t pid = fork();
        if (pid == 0) {
            setenv("AURORA_VK_FORCE_API_VERSION", "1.0", 1);
            execl(argv[0], argv[0], "profile10", static_cast<char*>(nullptr));
            _exit(127);
        }
        int status = 0;
        if (pid < 0 || waitpid(pid, &status, 0) != pid ||
            !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::fprintf(stderr,
                         "FAIL: maximal reconvergence 1.0 profile child "
                         "failed\n");
            ++g_failures;
        }
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
    if (!inst) return 1;

    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &count, nullptr));
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &count, &phys));
    if (!phys) return 1;

    // ---- device extension enumeration ------------------------------------
    {
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      exts.data()));
        for (const char* name : kEnabledExtensions)
            EXPECT(has_extension(exts, name), name);
        EXPECT(!has_extension(exts, "VK_KHR_cooperative_matrix"),
               "cooperative matrix is not advertised");
        EXPECT(has_extension(exts, "VK_KHR_shader_non_semantic_info"),
               "shader non-semantic info is advertised");
        EXPECT(has_extension(exts, "VK_KHR_copy_commands2"),
               "copy_commands2 is advertised");
        EXPECT(has_extension(exts, "VK_EXT_descriptor_indexing"),
               "descriptor indexing is advertised");
        EXPECT(has_extension(exts, "VK_EXT_robustness2"),
               "robustness2 nullDescriptor is advertised");
        EXPECT(has_extension(exts, "VK_KHR_buffer_device_address"),
               "buffer device address is advertised");
        EXPECT(has_extension(exts, "VK_KHR_shader_subgroup_extended_types"),
               "bounded 8/16-bit subgroup extended types are advertised");
        bool rotate_v2 = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_KHR_shader_subgroup_rotate") == 0)
                rotate_v2 = e.specVersion == 2;
        EXPECT(rotate_v2,
               "VK_KHR_shader_subgroup_rotate advertised at spec version 2");
        bool uniform_cf_v1 = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_KHR_shader_subgroup_uniform_control_flow") ==
                0)
                uniform_cf_v1 = e.specVersion == 1;
        EXPECT(uniform_cf_v1,
               "VK_KHR_shader_subgroup_uniform_control_flow advertised at "
               "spec version 1");
        bool maximal_v1 = false;
        uint32_t maximal_count = 0;
        bool subgroup_size_control_v2 = false;
        uint32_t subgroup_size_control_count = 0;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_KHR_shader_maximal_reconvergence") == 0) {
                maximal_v1 = e.specVersion == 1;
                ++maximal_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_subgroup_size_control") == 0) {
                subgroup_size_control_v2 = e.specVersion == 2;
                ++subgroup_size_control_count;
            }
        }
        EXPECT(maximal_v1 && maximal_count == 1,
               "VK_KHR_shader_maximal_reconvergence advertised once at spec "
               "version 1");
        EXPECT(subgroup_size_control_v2 &&
                   subgroup_size_control_count == 1,
               "VK_EXT_subgroup_size_control advertised once at spec "
               "version 2");
        EXPECT(has_extension(exts, "VK_EXT_primitive_topology_list_restart"),
               "list-topology primitive restart is advertised");
        EXPECT(has_extension(exts, "VK_EXT_shader_atomic_float") &&
                   has_extension(exts, "VK_EXT_shader_atomic_float2"),
               "bounded scalar float32 atomic extensions are advertised");
        bool dbc_v1 = false;
        bool dcc_v1 = false;
        bool dce_v1 = false;
        bool rgba10x6_v1 = false;
        bool memory_budget_v1 = false;
        bool tba_v1 = false;
        bool pipeline_robustness_v1 = false;
        uint32_t pipeline_robustness_count = 0;
        bool image_robustness_v1 = false;
        uint32_t image_robustness_count = 0;
        bool shader_identifier_v1 = false;
        uint32_t shader_identifier_count = 0;
        bool pipeline_properties_v1 = false;
        uint32_t pipeline_properties_count = 0;
        bool pipeline_executable_v1 = false;
        uint32_t pipeline_executable_count = 0;
        bool subpass_feedback_v2 = false;
        uint32_t subpass_feedback_count = 0;
        bool shader_expect_assume_v1 = false;
        uint32_t shader_expect_assume_count = 0;
        bool relaxed_ext_inst_v1 = false;
        uint32_t relaxed_ext_inst_count = 0;
        bool replicated_composites_v1 = false;
        uint32_t replicated_composites_count = 0;
        bool shader_stencil_export_v1 = false;
        uint32_t shader_stencil_export_count = 0;
        bool float_controls2_v1 = false;
        uint32_t float_controls2_count = 0;
        bool workgroup_explicit_layout_v1 = false;
        uint32_t workgroup_explicit_layout_count = 0;
        bool sliced_v1 = false;
        bool minlod_v1 = false;
        uint32_t minlod_count = 0;
        bool image_2d_view_v1 = false;
        bool mutable_descriptor_v1 = false;
        bool pipeline_feedback_v1 = false;
        uint32_t pipeline_feedback_count = 0;
        bool load_store_none_v1 = false;
        uint32_t load_store_none_count = 0;
        bool astc_decode_mode_v1 = false;
        uint32_t astc_decode_mode_count = 0;
        bool image_compression_control_v1 = false;
        uint32_t image_compression_control_count = 0;
        bool map_memory2_v1 = false;
        uint32_t map_memory2_count = 0;
        bool depth_range_v1 = false;
        uint32_t depth_range_count = 0;
        bool dczo_ext_v1 = false;
        uint32_t dczo_ext_count = 0;
        bool dczo_khr_v1 = false;
        uint32_t dczo_khr_count = 0;
        bool dccl_v1 = false;
        uint32_t dccl_count = 0;
        uint32_t dccl_khr_count = 0;
        bool yia_ext_v1 = false;
        uint32_t yia_ext_count = 0;
        bool dr_v2 = false;
        uint32_t dr_count = 0;
        bool nscm_v1 = false;
        uint32_t nscm_count = 0;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_depth_bias_control") == 0)
                dbc_v1 = e.specVersion == 1;
            if (std::strcmp(e.extensionName,
                            "VK_EXT_depth_clip_control") == 0)
                dcc_v1 = e.specVersion == 1;
            if (std::strcmp(e.extensionName,
                            "VK_EXT_depth_clip_enable") == 0)
                dce_v1 = e.specVersion == 1;
            if (std::strcmp(e.extensionName,
                            "VK_EXT_rgba10x6_formats") == 0)
                rgba10x6_v1 = e.specVersion == 1;
            if (std::strcmp(e.extensionName,
                            "VK_EXT_memory_budget") == 0)
                memory_budget_v1 = e.specVersion == 1;
            if (std::strcmp(e.extensionName,
                            "VK_EXT_texel_buffer_alignment") == 0)
                tba_v1 = e.specVersion == 1;
            if (std::strcmp(e.extensionName,
                            "VK_EXT_pipeline_robustness") == 0) {
                pipeline_robustness_v1 = e.specVersion == 1;
                ++pipeline_robustness_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_image_robustness") == 0) {
                image_robustness_v1 = e.specVersion == 1;
                ++image_robustness_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_shader_module_identifier") == 0) {
                shader_identifier_v1 = e.specVersion == 1;
                ++shader_identifier_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_pipeline_properties") == 0) {
                pipeline_properties_v1 = e.specVersion == 1;
                ++pipeline_properties_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_KHR_pipeline_executable_properties") == 0) {
                pipeline_executable_v1 = e.specVersion == 1;
                ++pipeline_executable_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_subpass_merge_feedback") == 0) {
                subpass_feedback_v2 = e.specVersion == 2;
                ++subpass_feedback_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_image_sliced_view_of_3d") == 0)
                sliced_v1 = e.specVersion == 1;
            if (std::strcmp(e.extensionName,
                            "VK_EXT_image_view_min_lod") == 0) {
                minlod_v1 = e.specVersion == 1;
                ++minlod_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_image_2d_view_of_3d") == 0)
                image_2d_view_v1 = e.specVersion == 1;
            if (std::strcmp(e.extensionName,
                            "VK_EXT_mutable_descriptor_type") == 0)
                mutable_descriptor_v1 = e.specVersion == 1;
            if (std::strcmp(e.extensionName,
                            "VK_EXT_pipeline_creation_feedback") == 0) {
                pipeline_feedback_v1 = e.specVersion == 1;
                ++pipeline_feedback_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_load_store_op_none") == 0) {
                load_store_none_v1 = e.specVersion == 1;
                ++load_store_none_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_KHR_shader_expect_assume") == 0) {
                shader_expect_assume_v1 = e.specVersion == 1;
                ++shader_expect_assume_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_KHR_shader_relaxed_extended_instruction") ==
                0) {
                relaxed_ext_inst_v1 = e.specVersion == 1;
                ++relaxed_ext_inst_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_shader_replicated_composites") == 0) {
                replicated_composites_v1 = e.specVersion == 1;
                ++replicated_composites_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_shader_stencil_export") == 0) {
                shader_stencil_export_v1 = e.specVersion == 1;
                ++shader_stencil_export_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_KHR_shader_float_controls2") == 0) {
                float_controls2_v1 = e.specVersion == 1;
                ++float_controls2_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_KHR_workgroup_memory_explicit_layout") ==
                0) {
                workgroup_explicit_layout_v1 = e.specVersion == 1;
                ++workgroup_explicit_layout_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_astc_decode_mode") == 0) {
                astc_decode_mode_v1 = e.specVersion == 1;
                ++astc_decode_mode_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_image_compression_control") == 0) {
                image_compression_control_v1 = e.specVersion == 1;
                ++image_compression_control_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_KHR_map_memory2") == 0) {
                map_memory2_v1 = e.specVersion == 1;
                ++map_memory2_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_depth_range_unrestricted") == 0) {
                depth_range_v1 = e.specVersion == 1;
                ++depth_range_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_depth_clamp_zero_one") == 0) {
                dczo_ext_v1 = e.specVersion == 1;
                ++dczo_ext_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_KHR_depth_clamp_zero_one") == 0) {
                dczo_khr_v1 = e.specVersion == 1;
                ++dczo_khr_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_depth_clamp_control") == 0) {
                dccl_v1 = e.specVersion == 1;
                ++dccl_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_KHR_depth_clamp_control") == 0) {
                ++dccl_khr_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_ycbcr_image_arrays") == 0) {
                yia_ext_v1 = e.specVersion == 1;
                ++yia_ext_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_discard_rectangles") == 0) {
                dr_v2 = e.specVersion == 2;
                ++dr_count;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_non_seamless_cube_map") == 0) {
                nscm_v1 = e.specVersion == 1;
                ++nscm_count;
            }
        }
        EXPECT(dbc_v1,
               "VK_EXT_depth_bias_control advertised at spec version 1");
        EXPECT(dcc_v1,
               "VK_EXT_depth_clip_control advertised at spec version 1");
        EXPECT(dce_v1,
               "VK_EXT_depth_clip_enable advertised at spec version 1");
        EXPECT(rgba10x6_v1,
               "VK_EXT_rgba10x6_formats advertised at spec version 1");
        EXPECT(memory_budget_v1,
               "VK_EXT_memory_budget advertised at spec version 1");
        EXPECT(tba_v1,
               "VK_EXT_texel_buffer_alignment advertised at spec version 1");
        EXPECT(pipeline_robustness_v1 &&
                   pipeline_robustness_count == 1,
               "VK_EXT_pipeline_robustness advertised once at spec version 1");
        EXPECT(image_robustness_v1 && image_robustness_count == 1,
               "VK_EXT_image_robustness advertised once at spec version 1");
        EXPECT(shader_identifier_v1 && shader_identifier_count == 1,
               "VK_EXT_shader_module_identifier advertised once at spec "
               "version 1");
        EXPECT(pipeline_properties_v1 && pipeline_properties_count == 1,
               "VK_EXT_pipeline_properties advertised once at spec version 1");
        EXPECT(pipeline_executable_v1 &&
                   pipeline_executable_count == 1,
               "VK_KHR_pipeline_executable_properties advertised once at "
               "spec version 1");
        EXPECT(subpass_feedback_v2 && subpass_feedback_count == 1,
               "VK_EXT_subpass_merge_feedback advertised once at spec "
               "version 2");
        EXPECT(sliced_v1,
               "VK_EXT_image_sliced_view_of_3d advertised at spec version 1");
        EXPECT(minlod_v1 && minlod_count == 1,
               "VK_EXT_image_view_min_lod advertised once at spec version 1");
        EXPECT(image_2d_view_v1,
               "VK_EXT_image_2d_view_of_3d advertised at spec version 1");
        EXPECT(mutable_descriptor_v1,
               "VK_EXT_mutable_descriptor_type advertised at spec version 1");
        EXPECT(pipeline_feedback_v1 && pipeline_feedback_count == 1,
               "VK_EXT_pipeline_creation_feedback advertised once at spec "
               "version 1");
        EXPECT(load_store_none_v1 && load_store_none_count == 1,
               "VK_EXT_load_store_op_none advertised once at spec version 1");
        EXPECT(shader_expect_assume_v1 && shader_expect_assume_count == 1,
               "VK_KHR_shader_expect_assume advertised once at spec version 1");
        EXPECT(relaxed_ext_inst_v1 && relaxed_ext_inst_count == 1,
               "VK_KHR_shader_relaxed_extended_instruction advertised once at "
               "spec version 1");
        EXPECT(replicated_composites_v1 && replicated_composites_count == 1,
               "VK_EXT_shader_replicated_composites advertised once at spec "
               "version 1");
        EXPECT(shader_stencil_export_v1 &&
                   shader_stencil_export_count == 1 &&
                   VK_EXT_SHADER_STENCIL_EXPORT_SPEC_VERSION == 1 &&
                   std::strcmp(VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME,
                               "VK_EXT_shader_stencil_export") == 0,
               "VK_EXT_shader_stencil_export advertised once at spec version "
               "1 with no feature struct");
        EXPECT(float_controls2_v1 && float_controls2_count == 1,
               "VK_KHR_shader_float_controls2 advertised once at spec "
               "version 1");
        EXPECT(workgroup_explicit_layout_v1 &&
                   workgroup_explicit_layout_count == 1,
               "VK_KHR_workgroup_memory_explicit_layout advertised once at "
               "spec version 1");
        EXPECT(astc_decode_mode_v1 && astc_decode_mode_count == 1,
               "VK_EXT_astc_decode_mode advertised once at spec version 1");
        EXPECT(image_compression_control_v1 &&
                   image_compression_control_count == 1,
               "VK_EXT_image_compression_control advertised once at spec "
               "version 1");
        EXPECT(map_memory2_v1 && map_memory2_count == 1,
               "VK_KHR_map_memory2 advertised once at spec version 1");
        bool separate_stencil_v1 = false;
        uint32_t separate_stencil_count = 0;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_separate_stencil_usage") == 0) {
                separate_stencil_v1 = e.specVersion == 1;
                ++separate_stencil_count;
            }
        }
        EXPECT(separate_stencil_v1 && separate_stencil_count == 1,
               "VK_EXT_separate_stencil_usage advertised once at spec "
               "version 1");
        EXPECT(depth_range_v1 && depth_range_count == 1 &&
                   VK_EXT_DEPTH_RANGE_UNRESTRICTED_SPEC_VERSION == 1 &&
                   std::strcmp(VK_EXT_DEPTH_RANGE_UNRESTRICTED_EXTENSION_NAME,
                               "VK_EXT_depth_range_unrestricted") == 0,
               "VK_EXT_depth_range_unrestricted advertised once at spec "
               "version 1 with no feature struct");
        EXPECT(dczo_ext_v1 && dczo_ext_count == 1 &&
                   dczo_khr_v1 && dczo_khr_count == 1 &&
                   VK_EXT_DEPTH_CLAMP_ZERO_ONE_SPEC_VERSION == 1 &&
                   std::strcmp(VK_EXT_DEPTH_CLAMP_ZERO_ONE_EXTENSION_NAME,
                               "VK_EXT_depth_clamp_zero_one") == 0,
               "VK_EXT_depth_clamp_zero_one and VK_KHR_depth_clamp_zero_one "
               "alias advertised once each at spec version 1");
        EXPECT(dccl_v1 && dccl_count == 1 && dccl_khr_count == 0 &&
                   VK_EXT_DEPTH_CLAMP_CONTROL_SPEC_VERSION == 1 &&
                   std::strcmp(VK_EXT_DEPTH_CLAMP_CONTROL_EXTENSION_NAME,
                               "VK_EXT_depth_clamp_control") == 0,
               "VK_EXT_depth_clamp_control advertised once at spec version 1 "
               "with no VK_KHR alias");
        EXPECT(yia_ext_v1 && yia_ext_count == 1 &&
                   VK_EXT_YCBCR_IMAGE_ARRAYS_SPEC_VERSION == 1 &&
                   std::strcmp(VK_EXT_YCBCR_IMAGE_ARRAYS_EXTENSION_NAME,
                               "VK_EXT_ycbcr_image_arrays") == 0,
               "VK_EXT_ycbcr_image_arrays advertised once at spec version 1");
        EXPECT(dr_v2 && dr_count == 1 &&
                   VK_EXT_DISCARD_RECTANGLES_SPEC_VERSION == 2 &&
                   std::strcmp(VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME,
                               "VK_EXT_discard_rectangles") == 0,
               "VK_EXT_discard_rectangles advertised once at spec version 2");
        EXPECT(nscm_v1 && nscm_count == 1 &&
                   VK_EXT_NON_SEAMLESS_CUBE_MAP_SPEC_VERSION == 1 &&
                   std::strcmp(VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME,
                               "VK_EXT_non_seamless_cube_map") == 0,
               "VK_EXT_non_seamless_cube_map advertised once at spec version "
               "1");
        EXPECT(n == exts.size(),
               "device extension count matches enumerated entries");
        EXPECT(!has_extension(exts, "VK_EXT_transform_feedback"),
               "unsupported transform-feedback extension stays unadvertised");
        std::printf("  device extensions: %u advertised\n", n);
    }

    // ---- feature queries --------------------------------------------------
    {
        VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
        f16i8.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        VkPhysicalDevice16BitStorageFeatures s16{};
        s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        VkPhysicalDevice8BitStorageFeatures s8{};
        s8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
        VkPhysicalDeviceShaderIntegerDotProductFeatures dot{};
        dot.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        VkPhysicalDeviceTimelineSemaphoreFeatures timeline{};
        timeline.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        VkPhysicalDeviceSynchronization2Features sync2{};
        sync2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{};
        coop.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        VkPhysicalDeviceDescriptorIndexingFeatures di{};
        di.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
        VkPhysicalDeviceRobustness2FeaturesEXT rob2{};
        rob2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        VkPhysicalDeviceBufferDeviceAddressFeatures bda{};
        bda.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT plr{};
        plr.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT;
        VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT tba{};
        tba.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT;
        VkPhysicalDevicePipelineRobustnessFeaturesEXT prf{};
        prf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
        VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT sliced_feat{};
        sliced_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
        VkPhysicalDeviceImage2DViewOf3DFeaturesEXT image2dview_feat{};
        image2dview_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxreconv_q{};
        maxreconv_q.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
        VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mdt{};
        mdt.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
        VkPhysicalDeviceImageRobustnessFeaturesEXT ir{};
        ir.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
        VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT smi{};
        smi.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
        VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT smf_feat{};
        smf_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT;
        VkPhysicalDeviceShaderExpectAssumeFeaturesKHR expect_assume{};
        expect_assume.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
        VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR
            relaxed_feat{};
        relaxed_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
        VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT
            replicated_feat{};
        replicated_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
        VkPhysicalDeviceShaderFloatControls2FeaturesKHR float_controls2_feat{};
        float_controls2_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
        VkPhysicalDeviceImageViewMinLodFeaturesEXT minlod_feat{};
        minlod_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
        VkPhysicalDevicePipelinePropertiesFeaturesEXT pp_feat{};
        pp_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
        VkPhysicalDeviceSubgroupSizeControlFeatures ssc_feat{};
        ssc_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR
            pie_feat{};
        pie_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg_explicit{};
        wg_explicit.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
        VkPhysicalDeviceDepthClampZeroOneFeaturesEXT dczo_feat{};
        dczo_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
        VkPhysicalDeviceDepthClampControlFeaturesEXT dcc_feat{};
        dcc_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT;
        VkPhysicalDeviceYcbcrImageArraysFeaturesEXT yia_feat{};
        yia_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
        f16i8.pNext = &s16;
        s16.pNext = &s8;
        s8.pNext = &dot;
        dot.pNext = &timeline;
        timeline.pNext = &sync2;
        sync2.pNext = &coop;
        coop.pNext = &di;
        di.pNext = &rob2;
        rob2.pNext = &bda;
        bda.pNext = &plr;
        plr.pNext = &tba;
        tba.pNext = &prf;
        prf.pNext = &sliced_feat;
        sliced_feat.pNext = &image2dview_feat;
        image2dview_feat.pNext = &maxreconv_q;
        maxreconv_q.pNext = &mdt;
        mdt.pNext = &ir;
        ir.pNext = &expect_assume;
        expect_assume.pNext = &relaxed_feat;
        relaxed_feat.pNext = &replicated_feat;
        replicated_feat.pNext = &float_controls2_feat;
        float_controls2_feat.pNext = &wg_explicit;
        wg_explicit.pNext = &smi;
        smi.pNext = &smf_feat;
        smf_feat.pNext = &minlod_feat;
        minlod_feat.pNext = &pp_feat;
        pp_feat.pNext = &ssc_feat;
        ssc_feat.pNext = &pie_feat;
        pie_feat.pNext = &dczo_feat;
        dczo_feat.pNext = &dcc_feat;
        dcc_feat.pNext = &yia_feat;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f16i8;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(f16i8.shaderFloat16 == VK_TRUE, "shaderFloat16 advertised");
        EXPECT(f16i8.shaderInt8 == VK_TRUE, "shaderInt8 advertised");
        EXPECT(s16.storageBuffer16BitAccess == VK_TRUE,
               "storageBuffer16BitAccess advertised");
        EXPECT(s16.uniformAndStorageBuffer16BitAccess == VK_TRUE,
               "uniformAndStorageBuffer16BitAccess advertised");
        EXPECT(s16.storagePushConstant16 == VK_TRUE &&
                   s16.storageInputOutput16 == VK_TRUE,
               "storagePushConstant16 and storageInputOutput16 advertised");
        EXPECT(s8.storageBuffer8BitAccess == VK_TRUE,
               "storageBuffer8BitAccess advertised");
        EXPECT(s8.uniformAndStorageBuffer8BitAccess == VK_TRUE,
               "uniformAndStorageBuffer8BitAccess advertised");
        EXPECT(s8.storagePushConstant8 == VK_TRUE,
               "storagePushConstant8 advertised");
        EXPECT(dot.shaderIntegerDotProduct == VK_TRUE,
               "shaderIntegerDotProduct advertised");
        EXPECT(timeline.timelineSemaphore == VK_TRUE,
               "timelineSemaphore advertised");
        EXPECT(sync2.synchronization2 == VK_TRUE, "synchronization2 advertised");
        EXPECT(f2.features.shaderInt64 == VK_TRUE,
               "shaderInt64 advertised");
        EXPECT(f2.features.shaderImageGatherExtended == VK_TRUE,
               "shaderImageGatherExtended advertised");
        EXPECT(f2.features.shaderResourceMinLod == VK_TRUE,
               "shaderResourceMinLod advertised");
        EXPECT(f2.features.imageCubeArray == VK_TRUE,
               "imageCubeArray advertised");
        EXPECT(coop.cooperativeMatrix == VK_FALSE,
               "cooperativeMatrix is not advertised");
        EXPECT(coop.cooperativeMatrixRobustBufferAccess == VK_FALSE,
               "cooperativeMatrixRobustBufferAccess is not advertised");
        EXPECT(f2.features.shaderStorageBufferArrayDynamicIndexing == VK_TRUE,
               "storage-buffer descriptor array dynamic indexing advertised");
        EXPECT(f2.features.shaderSampledImageArrayDynamicIndexing == VK_TRUE &&
                   f2.features.shaderStorageImageArrayDynamicIndexing == VK_TRUE,
               "image descriptor array dynamic indexing advertised");
        EXPECT(f2.features.robustBufferAccess == VK_TRUE,
               "core robustBufferAccess advertised");
        EXPECT(di.shaderStorageBufferArrayNonUniformIndexing == VK_TRUE &&
                   di.shaderStorageImageArrayNonUniformIndexing == VK_TRUE &&
                   di.descriptorBindingPartiallyBound == VK_TRUE &&
                   di.descriptorBindingVariableDescriptorCount == VK_TRUE &&
                   di.descriptorBindingStorageBufferUpdateAfterBind == VK_TRUE &&
                   di.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE &&
                   di.descriptorBindingStorageImageUpdateAfterBind == VK_TRUE,
               "implemented descriptor-indexing flags advertised");
        EXPECT(di.runtimeDescriptorArray == VK_TRUE,
               "runtime descriptor arrays advertised");
        EXPECT(di.shaderSampledImageArrayNonUniformIndexing == VK_FALSE,
               "sampled-image non-uniform descriptor arrays not claimed");
        EXPECT(rob2.nullDescriptor == VK_TRUE &&
                   rob2.robustBufferAccess2 == VK_TRUE &&
                   rob2.robustImageAccess2 == VK_TRUE,
               "robustness2 nullDescriptor + robustBufferAccess2/"
               "robustImageAccess2 advertised");

        EXPECT(bda.bufferDeviceAddress == VK_TRUE,
               "bufferDeviceAddress advertised");
        EXPECT(bda.bufferDeviceAddressCaptureReplay == VK_FALSE,
               "bufferDeviceAddress capture replay not claimed");
        EXPECT(plr.primitiveTopologyListRestart == VK_TRUE &&
                   plr.primitiveTopologyPatchListRestart == VK_FALSE,
               "list restart feature advertised true with patch-list false");
        EXPECT(tba.texelBufferAlignment == VK_TRUE,
               "VK_EXT_texel_buffer_alignment feature advertised true");
        EXPECT(prf.pipelineRobustness == VK_TRUE,
               "VK_EXT_pipeline_robustness feature advertised true");
        EXPECT(sliced_feat.imageSlicedViewOf3D == VK_TRUE,
               "VK_EXT_image_sliced_view_of_3d feature advertised true");
        EXPECT(image2dview_feat.image2DViewOf3D == VK_TRUE &&
                   image2dview_feat.sampler2DViewOf3D == VK_TRUE,
               "VK_EXT_image_2d_view_of_3d image2DViewOf3D and "
               "sampler2DViewOf3D features advertised true");
        EXPECT(mdt.mutableDescriptorType == VK_TRUE,
               "VK_EXT_mutable_descriptor_type feature advertised true");
        EXPECT(ir.robustImageAccess == VK_TRUE,
               "VK_EXT_image_robustness robustImageAccess advertised true");
        EXPECT(smi.shaderModuleIdentifier == VK_TRUE,
               "VK_EXT_shader_module_identifier feature advertised true");
        EXPECT(maxreconv_q.shaderMaximalReconvergence == VK_TRUE,
               "shaderMaximalReconvergence feature advertised");
        EXPECT(smf_feat.subpassMergeFeedback == VK_TRUE,
               "VK_EXT_subpass_merge_feedback feature advertised true");
        EXPECT(expect_assume.shaderExpectAssume == VK_TRUE,
               "VK_KHR_shader_expect_assume feature advertised true");
        EXPECT(relaxed_feat.shaderRelaxedExtendedInstruction == VK_TRUE,
               "VK_KHR_shader_relaxed_extended_instruction feature advertised "
               "true");
        EXPECT(replicated_feat.shaderReplicatedComposites == VK_TRUE,
               "VK_EXT_shader_replicated_composites feature advertised true");
        EXPECT(float_controls2_feat.shaderFloatControls2 == VK_TRUE,
               "VK_KHR_shader_float_controls2 shaderFloatControls2 feature "
               "advertised true");
        EXPECT(minlod_feat.minLod == VK_TRUE,
               "VK_EXT_image_view_min_lod feature advertised true");
        EXPECT(pp_feat.pipelinePropertiesIdentifier == VK_TRUE,
               "VK_EXT_pipeline_properties pipelinePropertiesIdentifier "
               "advertised true");
        EXPECT(ssc_feat.subgroupSizeControl == VK_TRUE &&
                   ssc_feat.computeFullSubgroups == VK_TRUE,
               "VK_EXT_subgroup_size_control subgroupSizeControl and "
               "computeFullSubgroups advertised true");
        EXPECT(pie_feat.pipelineExecutableInfo == VK_TRUE,
               "VK_KHR_pipeline_executable_properties "
               "pipelineExecutableInfo advertised true");
        EXPECT(wg_explicit.workgroupMemoryExplicitLayout == VK_TRUE &&
                   wg_explicit
                           .workgroupMemoryExplicitLayoutScalarBlockLayout ==
                       VK_TRUE &&
                   wg_explicit.workgroupMemoryExplicitLayout8BitAccess ==
                       VK_FALSE &&
                   wg_explicit.workgroupMemoryExplicitLayout16BitAccess ==
                       VK_FALSE,
               "workgroup explicit layout base/scalar advertised true and "
               "8/16-bit false");
        EXPECT(dczo_feat.depthClampZeroOne == VK_TRUE,
               "depthClampZeroOne feature advertised true (EXT/KHR alias "
               "structure)");
        EXPECT(dcc_feat.depthClampControl == VK_TRUE,
               "depthClampControl feature advertised true");
        EXPECT(yia_feat.ycbcrImageArrays == VK_TRUE,
               "ycbcrImageArrays feature advertised true");
    }
    {
        VkPhysicalDeviceDepthClipControlFeaturesEXT dcc{};
        dcc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
        VkPhysicalDeviceDepthClipEnableFeaturesEXT dce{};
        dce.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
        VkPhysicalDeviceDepthBiasControlFeaturesEXT dbc{};
        dbc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        dcc.pNext = &dce;
        dce.pNext = &dbc;
        f2.pNext = &dcc;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(dcc.depthClipControl == VK_TRUE,
               "VK_EXT_depth_clip_control depthClipControl advertised true");
        EXPECT(dce.depthClipEnable == VK_TRUE,
               "VK_EXT_depth_clip_enable depthClipEnable advertised true");
        EXPECT(dbc.depthBiasControl == VK_TRUE &&
                   dbc.leastRepresentableValueForceUnormRepresentation ==
                       VK_TRUE &&
                   dbc.floatRepresentation == VK_TRUE &&
                   dbc.depthBiasExact == VK_TRUE,
               "VK_EXT_depth_bias_control all executed feature bits true");
    }
    {
        VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT rgba10x6{};
        rgba10x6.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &rgba10x6;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(rgba10x6.formatRgba10x6WithoutYCbCrSampler == VK_TRUE,
               "VK_EXT_rgba10x6_formats formatRgba10x6WithoutYCbCrSampler "
               "advertised true");
    }

    // Vulkan 1.2/1.3 core shader-layout and invocation-control features.
    {
        VkPhysicalDeviceScalarBlockLayoutFeatures sbl{};
        sbl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES;
        VkPhysicalDeviceUniformBufferStandardLayoutFeatures ubsl{};
        ubsl.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES;
        VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures demote{};
        demote.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES;
        VkPhysicalDeviceShaderTerminateInvocationFeatures term{};
        term.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES;
        VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures zinit{};
        zinit.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES;
        sbl.pNext = &ubsl;
        ubsl.pNext = &demote;
        demote.pNext = &term;
        term.pNext = &zinit;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &sbl;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(sbl.scalarBlockLayout == VK_TRUE,
               "scalarBlockLayout advertised");
        EXPECT(ubsl.uniformBufferStandardLayout == VK_TRUE,
               "uniformBufferStandardLayout advertised");
        EXPECT(demote.shaderDemoteToHelperInvocation == VK_TRUE,
               "shaderDemoteToHelperInvocation advertised");
        EXPECT(term.shaderTerminateInvocation == VK_TRUE,
               "shaderTerminateInvocation advertised");
        EXPECT(zinit.shaderZeroInitializeWorkgroupMemory == VK_TRUE,
               "shaderZeroInitializeWorkgroupMemory advertised");
    }

    {
        VkPhysicalDeviceFeatures core{};
        vkGetPhysicalDeviceFeatures(phys, &core);
        EXPECT(core.shaderInt64 == VK_TRUE,
               "core feature query advertises shaderInt64");
        EXPECT(core.shaderFloat64 == VK_FALSE &&
                   core.shaderInt16 == VK_TRUE,
               "Float64 remains unadvertised; shaderInt16 is advertised");
        EXPECT(core.imageCubeArray == VK_TRUE,
               "imageCubeArray advertised");
        EXPECT(core.fragmentStoresAndAtomics == VK_TRUE &&
                   core.vertexPipelineStoresAndAtomics == VK_TRUE,
               "fragmentStoresAndAtomics and vertexPipelineStoresAndAtomics "
               "advertised");
    }

    // ---- cooperative matrix absence --------------------------------------
    {
        EXPECT(vkGetInstanceProcAddr(
                   inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR") ==
                   nullptr,
               "cooperative matrix properties query is hidden");
    }

    // Batch-15 R4: flat subgroup extended-types feature struct is filled.
    {
        VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures sf{};
        sf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &sf;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(sf.shaderSubgroupExtendedTypes == VK_TRUE,
               "flat shaderSubgroupExtendedTypes feature advertised");
    }
    // VK_KHR_shader_subgroup_rotate feature query (wave32 compute).
    {
        VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR rot{};
        rot.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &rot;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(rot.shaderSubgroupRotate == VK_TRUE,
               "shaderSubgroupRotate feature advertised");
        EXPECT(rot.shaderSubgroupRotateClustered == VK_TRUE,
               "shaderSubgroupRotateClustered feature advertised");
    }
    // VK_KHR_shader_subgroup_uniform_control_flow feature query (wave32
    // compute declaration acceptance).
    {
        VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR ucf{};
        ucf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &ucf;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(ucf.shaderSubgroupUniformControlFlow == VK_TRUE,
               "shaderSubgroupUniformControlFlow feature advertised");
    }
    // VK_KHR_shader_maximal_reconvergence feature query (standalone struct
    // through vkGetPhysicalDeviceFeatures2, core 1.3 device/profile).
    {
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxreconv{};
        maxreconv.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &maxreconv;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(maxreconv.shaderMaximalReconvergence == VK_TRUE,
               "shaderMaximalReconvergence feature advertised");
    }
    {
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceShaderAtomicInt64Features a64{};
        a64.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f12.pNext = &a64;
        f2.pNext = &f12;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(f12.shaderSubgroupExtendedTypes == VK_TRUE,
               "Vulkan 1.2 shaderSubgroupExtendedTypes advertised");
        EXPECT(f12.shaderBufferInt64Atomics == VK_TRUE &&
                   f12.shaderSharedInt64Atomics == VK_TRUE &&
                   a64.shaderBufferInt64Atomics == VK_TRUE &&
                   a64.shaderSharedInt64Atomics == VK_TRUE,
               "Vulkan 1.2/KHR 64-bit atomic features advertised");
    }
    // VK_EXT_shader_atomic_float / VK_EXT_shader_atomic_float2 feature query:
    // only the scalar float32 bits are advertised; float16/float64/sparse
    // bits stay false.
    {
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT fa{};
        fa.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
        VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT fa2{};
        fa2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &fa;
        fa.pNext = &fa2;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(fa.shaderBufferFloat32Atomics == VK_TRUE &&
                   fa.shaderBufferFloat32AtomicAdd == VK_TRUE &&
                   fa.shaderSharedFloat32Atomics == VK_TRUE &&
                   fa.shaderSharedFloat32AtomicAdd == VK_TRUE &&
                   fa.shaderImageFloat32Atomics == VK_TRUE &&
                   fa.shaderImageFloat32AtomicAdd == VK_TRUE,
               "float32 buffer/shared/image load/store/exchange/add features advertised");
        EXPECT(fa.shaderBufferFloat64Atomics == VK_FALSE &&
                   fa.shaderBufferFloat64AtomicAdd == VK_FALSE &&
                   fa.shaderSharedFloat64Atomics == VK_FALSE &&
                   fa.shaderSharedFloat64AtomicAdd == VK_FALSE &&
                   fa.sparseImageFloat32Atomics == VK_FALSE &&
                   fa.sparseImageFloat32AtomicAdd == VK_FALSE,
               "float64/sparse float atomic feature bits stay false");
        EXPECT(fa2.shaderBufferFloat32AtomicMinMax == VK_TRUE &&
                   fa2.shaderSharedFloat32AtomicMinMax == VK_TRUE &&
                   fa2.shaderImageFloat32AtomicMinMax == VK_TRUE,
               "float32 buffer/shared/image min/max features advertised");
        EXPECT(fa2.shaderBufferFloat16Atomics == VK_FALSE &&
                   fa2.shaderBufferFloat16AtomicAdd == VK_FALSE &&
                   fa2.shaderBufferFloat16AtomicMinMax == VK_FALSE &&
                   fa2.shaderSharedFloat16Atomics == VK_FALSE &&
                   fa2.shaderSharedFloat16AtomicAdd == VK_FALSE &&
                   fa2.shaderSharedFloat16AtomicMinMax == VK_FALSE &&
                   fa2.shaderBufferFloat64AtomicMinMax == VK_FALSE &&
                   fa2.shaderSharedFloat64AtomicMinMax == VK_FALSE &&
                   fa2.sparseImageFloat32AtomicMinMax == VK_FALSE,
               "float16/float64/sparse float2 feature bits stay false");
    }
    // Aggregate feature structs must be filled without truncating the chain.
    {
        VkPhysicalDeviceVulkan11Features a11{};
        a11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceVulkan12Features a12{};
        a12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan13Features a13{};
        a13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        a11.pNext = &a12;
        a12.pNext = &a13;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &a11;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(a11.storageBuffer16BitAccess == VK_TRUE &&
                   a11.storagePushConstant16 == VK_TRUE,
               "1.1 aggregate fills storageBuffer16BitAccess/push16");
        EXPECT(a12.timelineSemaphore == VK_TRUE &&
                   a12.shaderFloat16 == VK_TRUE &&
                   a12.storageBuffer8BitAccess == VK_TRUE &&
                   a12.storagePushConstant8 == VK_TRUE &&
                   a12.shaderSubgroupExtendedTypes == VK_TRUE,
               "1.2 aggregate fills timeline/fp16/8-bit storage/push8/"
               "subgroupExtendedTypes");
        EXPECT(a12.shaderStorageImageArrayNonUniformIndexing == VK_TRUE &&
                   a12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE &&
                   a12.descriptorBindingStorageImageUpdateAfterBind == VK_TRUE &&
                   a12.runtimeDescriptorArray == VK_TRUE,
               "1.2 aggregate fills image/runtime descriptor-indexing flags");
        EXPECT(a12.scalarBlockLayout == VK_TRUE &&
                   a12.uniformBufferStandardLayout == VK_TRUE,
               "1.2 aggregate fills scalarBlockLayout/uniformBufferStandardLayout");
        EXPECT(a13.synchronization2 == VK_TRUE &&
                   a13.shaderIntegerDotProduct == VK_TRUE &&
                   a13.robustImageAccess == VK_TRUE &&
                   a13.shaderDemoteToHelperInvocation == VK_TRUE &&
                   a13.shaderTerminateInvocation == VK_TRUE &&
                   a13.shaderZeroInitializeWorkgroupMemory == VK_TRUE,
               "1.3 aggregate fills sync2/dot product/robustImageAccess/"
               "shader invocation-control features");
    }

    // Subgroup properties: wave32 compute-only bounded operations.
    {
        const VkSubgroupFeatureFlags all_ops =
            VK_SUBGROUP_FEATURE_BASIC_BIT |
            VK_SUBGROUP_FEATURE_VOTE_BIT |
            VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_BALLOT_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
            VK_SUBGROUP_FEATURE_QUAD_BIT |
            VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR |
            VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR;
        VkPhysicalDeviceSubgroupProperties sg{};
        sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceVulkan11Properties v11{};
        v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
        sg.pNext = &v11;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        EXPECT(sg.subgroupSize == 32, "subgroupSize is wave32");
        EXPECT(sg.supportedStages == VK_SHADER_STAGE_COMPUTE_BIT,
               "subgroup operations are advertised for compute only");
        EXPECT(sg.supportedOperations == all_ops,
               "subgroup properties advertise the implemented wave32 ops");
        EXPECT(sg.quadOperationsInAllStages == VK_FALSE,
               "quad operations are not claimed in all stages");
        EXPECT(v11.subgroupSize == 32 &&
                   v11.subgroupSupportedStages == VK_SHADER_STAGE_COMPUTE_BIT &&
                   v11.subgroupSupportedOperations == all_ops &&
                   v11.subgroupQuadOperationsInAllStages == VK_FALSE,
               "Vulkan 1.1 aggregate subgroup properties match");
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f12;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(f12.subgroupBroadcastDynamicId == VK_TRUE,
               "dynamic subgroup broadcast/shuffle ids are supported");
        EXPECT(f12.shaderSubgroupExtendedTypes == VK_TRUE,
               "bounded 8/16-bit subgroup extended types are advertised");
    }

    {
        VkPhysicalDeviceFloatControlsProperties fc{};
        fc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
        VkPhysicalDeviceShaderIntegerDotProductProperties dp{};
        dp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
        VkPhysicalDeviceTimelineSemaphoreProperties tp{};
        tp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES;
        VkPhysicalDeviceVulkan13Properties v13{};
        v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        VkPhysicalDeviceCooperativeMatrixPropertiesKHR cmprops{};
        cmprops.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        VkPhysicalDeviceRobustness2PropertiesEXT r2props{};
        r2props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT;
        VkPhysicalDeviceTexelBufferAlignmentProperties tba_props{};
        tba_props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES;
        VkPhysicalDevicePipelineRobustnessPropertiesEXT pr_props{};
        pr_props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES_EXT;
        VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT smi_props{};
        smi_props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT;
        fc.pNext = &dp;
        dp.pNext = &tp;
        tp.pNext = &v13;
        v13.pNext = &cmprops;
        cmprops.pNext = &r2props;
        r2props.pNext = &pr_props;
        pr_props.pNext = &tba_props;
        tba_props.pNext = &smi_props;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &fc;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        EXPECT(fc.shaderRoundingModeRTEFloat32 == VK_TRUE &&
                   fc.shaderRoundingModeRTEFloat16 == VK_TRUE &&
                   fc.shaderDenormPreserveFloat32 == VK_TRUE &&
                   fc.shaderDenormPreserveFloat16 == VK_TRUE &&
                   fc.shaderSignedZeroInfNanPreserveFloat32 == VK_TRUE &&
                   fc.shaderSignedZeroInfNanPreserveFloat16 == VK_TRUE,
               "float controls: IEEE-default RTE/denorm-preserve/signed-zero "
               "properties advertised");
        EXPECT(fc.shaderDenormFlushToZeroFloat16 == VK_FALSE &&
                   fc.shaderDenormFlushToZeroFloat32 == VK_FALSE &&
                   fc.shaderRoundingModeRTZFloat16 == VK_FALSE &&
                   fc.shaderRoundingModeRTZFloat32 == VK_FALSE,
               "float controls: flush-to-zero/RTZ not advertised");
        EXPECT(tp.maxTimelineSemaphoreValueDifference > 0,
               "timeline max value difference is nonzero");
        EXPECT(cmprops.cooperativeMatrixSupportedStages == 0,
               "properties2 chain reports no cooperative matrix stages");
        EXPECT(r2props.robustStorageBufferAccessSizeAlignment == 1 &&
                   r2props.robustUniformBufferAccessSizeAlignment == 1,
               "robustness2 properties report byte-granular alignment");
        EXPECT(pr_props.defaultRobustnessStorageBuffers ==
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
                   pr_props.defaultRobustnessUniformBuffers ==
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
                   pr_props.defaultRobustnessVertexInputs ==
                       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT &&
                   pr_props.defaultRobustnessImages ==
                       VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_EXT,
               "pipeline robustness properties report truthful defaults");
        EXPECT(tba_props.uniformTexelBufferOffsetAlignmentBytes == 16 &&
                   tba_props.uniformTexelBufferOffsetSingleTexelAlignment ==
                       VK_TRUE &&
                   tba_props.storageTexelBufferOffsetAlignmentBytes == 16 &&
                   tba_props.storageTexelBufferOffsetSingleTexelAlignment ==
                       VK_TRUE &&
                   v13.storageTexelBufferOffsetAlignmentBytes ==
                       tba_props.storageTexelBufferOffsetAlignmentBytes &&
                   v13.storageTexelBufferOffsetSingleTexelAlignment ==
                       tba_props.storageTexelBufferOffsetSingleTexelAlignment &&
                   v13.uniformTexelBufferOffsetAlignmentBytes ==
                       tba_props.uniformTexelBufferOffsetAlignmentBytes &&
                   v13.uniformTexelBufferOffsetSingleTexelAlignment ==
                       tba_props.uniformTexelBufferOffsetSingleTexelAlignment,
               "true texel-buffer alignment properties match Vulkan13 "
               "aggregate and single-texel contract");
        bool smi_uuid_nonzero = false;
        for (uint32_t i = 0; i < VK_UUID_SIZE; ++i)
            if (smi_props.shaderModuleIdentifierAlgorithmUUID[i] != 0)
                smi_uuid_nonzero = true;
        EXPECT(smi_uuid_nonzero,
               "shader module identifier algorithm UUID is non-zero");
        VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT smi_props2{};
        smi_props2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 smi_p2{};
        smi_p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        smi_p2.pNext = &smi_props2;
        vkGetPhysicalDeviceProperties2(phys, &smi_p2);
        EXPECT(std::memcmp(smi_props.shaderModuleIdentifierAlgorithmUUID,
                           smi_props2.shaderModuleIdentifierAlgorithmUUID,
                           VK_UUID_SIZE) == 0,
               "shader module identifier algorithm UUID is deterministic");
        VkPhysicalDeviceProperties base_props{};
        vkGetPhysicalDeviceProperties(phys, &base_props);
        EXPECT(base_props.limits.maxDescriptorSetStorageBuffersDynamic == 64 &&
                   base_props.limits.maxDescriptorSetUniformBuffersDynamic ==
                       16 &&
                   base_props.limits.minStorageBufferOffsetAlignment == 16 &&
                   base_props.limits.minUniformBufferOffsetAlignment == 16,
               "dynamic descriptor-offset limits and alignments advertised");
        VkPhysicalDeviceDescriptorIndexingProperties dip{};
        dip.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
        VkPhysicalDeviceProperties2 dp2{};
        dp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        dp2.pNext = &dip;
        vkGetPhysicalDeviceProperties2(phys, &dp2);
        EXPECT(dip.maxDescriptorSetUpdateAfterBindStorageBuffersDynamic == 64 &&
                   dip.maxDescriptorSetUpdateAfterBindUniformBuffersDynamic ==
                       16,
               "update-after-bind dynamic buffer limits reported");
    }

    // VK_EXT_memory_budget properties chain: the budget struct is filled via
    // vkGetPhysicalDeviceProperties2 without disturbing following structs.
    {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{};
        mb.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        for (uint32_t i = 0; i < VK_MAX_MEMORY_HEAPS; ++i) {
            mb.heapBudget[i] = 123;
            mb.heapUsage[i] = 456;
        }
        VkPhysicalDeviceSubgroupProperties sg{};
        sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        mb.pNext = &sg;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &mb;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        EXPECT(mp.memoryHeapCount == 1 && mp.memoryHeaps[0].size > 0 &&
                   mb.heapBudget[0] == mp.memoryHeaps[0].size &&
                   mb.heapUsage[0] <= mb.heapBudget[0],
               "memory budget reports full UMA heap budget and bounded usage");
        bool unused_zero = true;
        for (uint32_t i = 1; i < VK_MAX_MEMORY_HEAPS; ++i)
            if (mb.heapBudget[i] != 0 || mb.heapUsage[i] != 0)
                unused_zero = false;
        EXPECT(unused_zero, "memory budget zeroes unsupported heap indices");
        EXPECT(sg.subgroupSize == 32,
               "memory budget properties chain preserves chained structs");
    }

    // VK_EXT_subgroup_size_control / Vulkan 1.3 subgroup size control:
    // fixed wave32 compute properties, feature/property mirroring between the
    // extension structs and Vulkan 1.3 aggregates, direct/nested feature
    // gating (core 1.3 or extension), boolean validation, extension-only
    // devices and required subgroup size / stage flag pipeline contract.
    {
        VkPhysicalDeviceSubgroupSizeControlProperties ssc_props{};
        ssc_props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        VkPhysicalDeviceVulkan13Properties v13p{};
        v13p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        ssc_props.pNext = &v13p;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &ssc_props;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        EXPECT(ssc_props.minSubgroupSize == 32 &&
                   ssc_props.maxSubgroupSize == 32 &&
                   ssc_props.maxComputeWorkgroupSubgroups == 4 &&
                   ssc_props.requiredSubgroupSizeStages ==
                       VK_SHADER_STAGE_COMPUTE_BIT,
               "subgroup size control properties report wave32 compute "
               "(32..32, 4 subgroups, compute stage)");
        EXPECT(v13p.minSubgroupSize == 32 &&
                   v13p.maxSubgroupSize == 32 &&
                   v13p.maxComputeWorkgroupSubgroups == 4 &&
                   v13p.requiredSubgroupSizeStages ==
                       VK_SHADER_STAGE_COMPUTE_BIT,
               "Vulkan13 subgroup size control properties mirror standalone");
        VkPhysicalDeviceVulkan13Features v13f{};
        v13f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceFeatures2 v13f2{};
        v13f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        v13f2.pNext = &v13f;
        vkGetPhysicalDeviceFeatures2(phys, &v13f2);
        EXPECT(v13f.subgroupSizeControl == VK_TRUE &&
                   v13f.computeFullSubgroups == VK_TRUE,
               "Vulkan13 subgroup size control feature bits report true");

        auto make_dev = [&](const char* ext, const void* features,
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
            if (features && nested) {
                wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                wrap.pNext = const_cast<void*>(features);
                dci.pNext = &wrap;
            } else if (features) {
                dci.pNext = const_cast<void*>(features);
            }
            return vkCreateDevice(phys, &dci, nullptr, out);
        };
        auto make_spirv = [](uint32_t local_x) {
            std::vector<uint32_t> w;
            auto ins = [&](uint16_t op,
                           std::initializer_list<uint32_t> args) {
                w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 |
                            op);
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
        auto try_pipeline = [&](VkDevice dev, uint32_t local_x,
                                VkPipelineShaderStageCreateFlags flags,
                                const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*
                                    req,
                                VkPipeline* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            const std::vector<uint32_t> spv = make_spirv(local_x);
            VkShaderModuleCreateInfo smi{};
            smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smi.codeSize = spv.size() * sizeof(uint32_t);
            smi.pCode = spv.data();
            VkShaderModule mod = VK_NULL_HANDLE;
            VkResult r = vkCreateShaderModule(dev, &smi, nullptr, &mod);
            if (r != VK_SUCCESS) return r;
            VkPipelineLayoutCreateInfo pli{};
            pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            VkPipelineLayout pl = VK_NULL_HANDLE;
            r = vkCreatePipelineLayout(dev, &pli, nullptr, &pl);
            if (r != VK_SUCCESS) {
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
            cpi.stage.flags = flags;
            cpi.stage.pNext =
                const_cast<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(
                    req);
            cpi.layout = pl;
            r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr,
                                         out);
            vkDestroyPipelineLayout(dev, pl, nullptr);
            vkDestroyShaderModule(dev, mod, nullptr);
            return r;
        };

        VkPhysicalDeviceSubgroupSizeControlFeatures ssc{};
        ssc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        ssc.subgroupSizeControl = VK_TRUE;
        ssc.computeFullSubgroups = VK_TRUE;
        for (bool nested : {false, true}) {
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(make_dev("VK_EXT_subgroup_size_control", &ssc, nested,
                            &d) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   nested ? "nested extension+subgroup features device created"
                          : "direct extension+subgroup features device created");
            if (d) vkDestroyDevice(d, nullptr);
            d = VK_NULL_HANDLE;
            EXPECT(make_dev(nullptr, &ssc, nested, &d) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   nested ? "nested core 1.3 subgroup features device created"
                          : "direct core 1.3 subgroup features device created");
            if (d) vkDestroyDevice(d, nullptr);
            VkDevice bad = VK_NULL_HANDLE;
            VkPhysicalDeviceSubgroupSizeControlFeatures badf = ssc;
            badf.computeFullSubgroups = static_cast<VkBool32>(2);
            EXPECT(make_dev("VK_EXT_subgroup_size_control", &badf, nested,
                            &bad) == VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean computeFullSubgroups rejected"
                          : "direct non-boolean computeFullSubgroups rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
            badf = ssc;
            badf.subgroupSizeControl = static_cast<VkBool32>(2);
            EXPECT(make_dev("VK_EXT_subgroup_size_control", &badf, nested,
                            &bad) == VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean subgroupSizeControl rejected"
                          : "direct non-boolean subgroupSizeControl rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }

        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(make_dev("VK_EXT_subgroup_size_control", nullptr, false,
                        &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "subgroup size control extension-only device created");
        if (ext_only) {
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req{};
            req.sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
            req.requiredSubgroupSize = 32;
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT(try_pipeline(ext_only, 32, 0, &req, &p) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       p == VK_NULL_HANDLE,
                   "extension-only device rejects required subgroup size "
                   "without subgroupSizeControl feature");
            EXPECT(try_pipeline(
                       ext_only, 32,
                       VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT,
                       nullptr, &p) == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p == VK_NULL_HANDLE,
                   "extension-only device rejects varying flag without "
                   "feature");
            EXPECT(try_pipeline(
                       ext_only, 32,
                       VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                       nullptr, &p) == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p == VK_NULL_HANDLE,
                   "extension-only device rejects full subgroups flag without "
                   "feature");
            vkDestroyDevice(ext_only, nullptr);
        }

        VkDevice full = VK_NULL_HANDLE;
        EXPECT(make_dev("VK_EXT_subgroup_size_control", &ssc, false, &full) ==
                   VK_SUCCESS &&
               full != VK_NULL_HANDLE,
               "subgroup size control feature device created");
        if (full) {
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req{};
            req.sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
            req.requiredSubgroupSize = 32;
            VkPipeline p = VK_NULL_HANDLE;
            EXPECT(try_pipeline(full, 32, 0, &req, &p) == VK_SUCCESS &&
                       p != VK_NULL_HANDLE,
                   "required subgroup size 32 pipeline accepted");
            if (p) vkDestroyPipeline(full, p, nullptr);
            p = VK_NULL_HANDLE;
            EXPECT(try_pipeline(
                       full, 32,
                       VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT |
                           VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                       nullptr, &p) == VK_SUCCESS &&
                       p != VK_NULL_HANDLE,
                   "varying + full subgroup pipeline accepted");
            if (p) vkDestroyPipeline(full, p, nullptr);
            p = VK_NULL_HANDLE;
            EXPECT(try_pipeline(full, 32,
                                VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                                nullptr, &p) == VK_SUCCESS &&
                       p != VK_NULL_HANDLE,
                   "full subgroup pipeline with 32-lane workgroup accepted");
            if (p) vkDestroyPipeline(full, p, nullptr);
            p = VK_NULL_HANDLE;
            EXPECT(try_pipeline(full, 48,
                                VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                                nullptr, &p) != VK_SUCCESS &&
                       p == VK_NULL_HANDLE,
                   "full subgroup pipeline with 48-lane workgroup rejected");
            p = VK_NULL_HANDLE;
            req.requiredSubgroupSize = 16;
            EXPECT(try_pipeline(full, 32, 0, &req, &p) != VK_SUCCESS &&
                       p == VK_NULL_HANDLE,
                   "required subgroup size 16 rejected");
            req.requiredSubgroupSize = 33;
            EXPECT(try_pipeline(full, 32, 0, &req, &p) != VK_SUCCESS &&
                       p == VK_NULL_HANDLE,
                   "required subgroup size 33 rejected");
            req.requiredSubgroupSize = 32;
            p = VK_NULL_HANDLE;
            EXPECT(try_pipeline(
                       full, 32,
                       VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT,
                       &req, &p) != VK_SUCCESS &&
                       p == VK_NULL_HANDLE,
                   "required subgroup size combined with varying flag rejected");
            vkDestroyDevice(full, nullptr);
        }
    }

    // VK_KHR_maintenance6 metadata, feature/property truthfulness.
    {
        uint32_t m6_count = 0;
        uint32_t m6_version = 0;
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      exts.data()));
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_KHR_maintenance6") == 0) {
                ++m6_count;
                m6_version = e.specVersion;
            }
        EXPECT(m6_count == 1 && m6_version == 1,
               "VK_KHR_maintenance6 advertised once at spec version 1");
        VkPhysicalDeviceMaintenance6FeaturesKHR m6{};
        m6.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &m6;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(m6.maintenance6 == VK_TRUE,
               "maintenance6 feature queried true on Vulkan 1.3");
        VkPhysicalDeviceMaintenance6PropertiesKHR props{};
        props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &props;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        EXPECT(props.sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR &&
               props.blockTexelViewCompatibleMultipleLayers == VK_FALSE &&
               props.maxCombinedImageSamplerDescriptorCount == 1 &&
               props.fragmentShadingRateClampCombinerInputs == VK_FALSE,
               "maintenance6 properties truthfully report no multi-layer "
               "block-texel views, one combined-image-sampler descriptor, "
               "and no fragment shading rate combiner");
        // The truthful maxCombinedImageSamplerDescriptorCount matches the
        // per-format YCbCr combined-image-sampler descriptor count.
        VkPhysicalDeviceImageFormatInfo2 ifi{};
        ifi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        ifi.format = VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
        ifi.type = VK_IMAGE_TYPE_2D;
        ifi.tiling = VK_IMAGE_TILING_LINEAR;
        ifi.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        VkSamplerYcbcrConversionImageFormatProperties yifp{};
        yifp.sType =
            VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES;
        VkImageFormatProperties2 ifp{};
        ifp.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        ifp.pNext = &yifp;
        EXPECT(vkGetPhysicalDeviceImageFormatProperties2(phys, &ifi, &ifp) ==
                   VK_SUCCESS &&
                   yifp.combinedImageSamplerDescriptorCount ==
                       props.maxCombinedImageSamplerDescriptorCount,
               "maintenance6 maxCombinedImageSamplerDescriptorCount matches "
               "reported YCbCr descriptor usage");
    }

    // VK_KHR_maintenance7 metadata, feature/property truthfulness and
    // non-layered API query semantics.
    {
        uint32_t m7_count = 0;
        uint32_t m7_version = 0;
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      exts.data()));
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName,
                            "VK_KHR_maintenance7") == 0) {
                ++m7_count;
                m7_version = e.specVersion;
            }
        EXPECT(m7_count == 1 && m7_version == 1 &&
                   VK_KHR_MAINTENANCE_7_SPEC_VERSION == 1 &&
                   std::strcmp(VK_KHR_MAINTENANCE_7_EXTENSION_NAME,
                               "VK_KHR_maintenance7") == 0,
               "VK_KHR_maintenance7 advertised once at spec version 1");
        VkPhysicalDeviceMaintenance7FeaturesKHR m7{};
        m7.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &m7;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(m7.maintenance7 == VK_TRUE,
               "maintenance7 feature queried true on Vulkan 1.3");
        VkPhysicalDeviceMaintenance7PropertiesKHR props{};
        props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR;
        VkPhysicalDeviceLayeredApiPropertiesListKHR layered{};
        layered.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR;
        layered.layeredApiCount = 7;
        layered.pLayeredApis = nullptr;
        props.pNext = &layered;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &props;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        EXPECT(props.sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR &&
               props.robustFragmentShadingRateAttachmentAccess == VK_FALSE &&
               props.separateDepthStencilAttachmentAccess == VK_FALSE &&
               props.maxDescriptorSetTotalUniformBuffersDynamic == 16 &&
               props.maxDescriptorSetTotalStorageBuffersDynamic == 64 &&
               props.maxDescriptorSetTotalBuffersDynamic == 80 &&
               props.maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic ==
                   16 &&
               props.maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic ==
                   64 &&
               props.maxDescriptorSetUpdateAfterBindTotalBuffersDynamic == 80,
               "maintenance7 properties report truthful FSR/depth-stencil "
               "false and exact dynamic descriptor totals");
        EXPECT(layered.sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR &&
               layered.layeredApiCount == 0 &&
               layered.pLayeredApis == nullptr,
               "non-layered implementation reports zero layered APIs with "
               "null pLayeredApis");
        VkPhysicalDeviceLayeredApiPropertiesKHR apis[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            apis[i].sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_KHR;
            apis[i].vendorID = 0xAABBCCDDu + i;
            apis[i].deviceID = 0x11223344u + i;
            apis[i].layeredAPI =
                i == 0 ? VK_PHYSICAL_DEVICE_LAYERED_API_VULKAN_KHR
                       : VK_PHYSICAL_DEVICE_LAYERED_API_D3D12_KHR;
            std::snprintf(apis[i].deviceName, sizeof apis[i].deviceName,
                          "sentinel-%u", i);
        }
        VkPhysicalDeviceLayeredApiPropertiesKHR apis_before[2];
        std::memcpy(apis_before, apis, sizeof apis);
        layered.layeredApiCount = 2;
        layered.pLayeredApis = apis;
        props.pNext = &layered;
        layered.pNext = nullptr;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        EXPECT(layered.layeredApiCount == 0 &&
                   std::memcmp(apis, apis_before, sizeof apis) == 0,
               "non-layered implementation overwrites count to zero without "
               "writing pLayeredApis entries");
        EXPECT(VK_PHYSICAL_DEVICE_LAYERED_API_VULKAN_KHR == 0 &&
                   VK_PHYSICAL_DEVICE_LAYERED_API_D3D12_KHR == 1 &&
                   VK_PHYSICAL_DEVICE_LAYERED_API_METAL_KHR == 2 &&
                   VK_PHYSICAL_DEVICE_LAYERED_API_OPENGL_KHR == 3 &&
                   VK_PHYSICAL_DEVICE_LAYERED_API_OPENGLES_KHR == 4,
               "VkPhysicalDeviceLayeredApiKHR enum values match the registry");
    }

    // ---- create a device with the advertised extensions ------------------
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceFeatures2 base{};
    base.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
    f16i8.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    f16i8.shaderFloat16 = VK_TRUE;
    f16i8.shaderInt8 = VK_TRUE;
    VkPhysicalDevice16BitStorageFeatures s16{};
    s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    s16.storageBuffer16BitAccess = VK_TRUE;
    s16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    s16.storagePushConstant16 = VK_TRUE;
    VkPhysicalDevice8BitStorageFeatures s8{};
    s8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    s8.storageBuffer8BitAccess = VK_TRUE;
    s8.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    s8.storagePushConstant8 = VK_TRUE;
    VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures subsg{};
    subsg.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
    subsg.shaderSubgroupExtendedTypes = VK_TRUE;
    VkPhysicalDeviceShaderIntegerDotProductFeatures dot{};
    dot.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    dot.shaderIntegerDotProduct = VK_TRUE;
    VkPhysicalDeviceTimelineSemaphoreFeatures tl{};
    tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    tl.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceSynchronization2Features sync2{};
    sync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    sync2.synchronization2 = VK_TRUE;
    VkPhysicalDeviceDescriptorIndexingFeatures di{};
    di.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    di.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
    di.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
    di.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
    di.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    di.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
    di.descriptorBindingPartiallyBound = VK_TRUE;
    di.descriptorBindingVariableDescriptorCount = VK_TRUE;
    di.runtimeDescriptorArray = VK_TRUE;
    VkPhysicalDeviceRobustness2FeaturesEXT rob2{};
    rob2.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
    rob2.nullDescriptor = VK_TRUE;
    VkPhysicalDeviceBufferDeviceAddressFeatures bda{};
    bda.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    bda.bufferDeviceAddress = VK_TRUE;
    base.features.robustBufferAccess = VK_TRUE;
    base.features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
    base.features.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
    base.features.shaderStorageImageArrayDynamicIndexing = VK_TRUE;
    base.features.shaderInt64 = VK_TRUE;
    base.features.shaderInt16 = VK_TRUE;
    base.features.shaderImageGatherExtended = VK_TRUE;
    base.features.shaderResourceMinLod = VK_TRUE;
    base.features.imageCubeArray = VK_TRUE;
    base.features.fragmentStoresAndAtomics = VK_TRUE;
    VkPhysicalDeviceScalarBlockLayoutFeatures sbl{};
    sbl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES;
    sbl.scalarBlockLayout = VK_TRUE;
    VkPhysicalDeviceUniformBufferStandardLayoutFeatures ubsl{};
    ubsl.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES;
    ubsl.uniformBufferStandardLayout = VK_TRUE;
    VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures demote{};
    demote.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES;
    demote.shaderDemoteToHelperInvocation = VK_TRUE;
    VkPhysicalDeviceShaderTerminateInvocationFeatures term{};
    term.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES;
    term.shaderTerminateInvocation = VK_TRUE;
    VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures zinit{};
    zinit.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES;
    zinit.shaderZeroInitializeWorkgroupMemory = VK_TRUE;
    VkPhysicalDeviceShaderAtomicInt64Features a64{};
    a64.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;
    a64.shaderBufferInt64Atomics = VK_TRUE;
    a64.shaderSharedInt64Atomics = VK_TRUE;
    VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR rotate{};
    rotate.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR;
    rotate.shaderSubgroupRotate = VK_TRUE;
    rotate.shaderSubgroupRotateClustered = VK_TRUE;
    VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR
        subgroup_ucf{};
    subgroup_ucf.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR;
    subgroup_ucf.shaderSubgroupUniformControlFlow = VK_TRUE;
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxreconv{};
    maxreconv.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
    maxreconv.shaderMaximalReconvergence = VK_TRUE;
    VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT plr{};
    plr.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT;
    plr.primitiveTopologyListRestart = VK_TRUE;
    VkPhysicalDeviceDepthClipControlFeaturesEXT dcc{};
    dcc.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
    dcc.depthClipControl = VK_TRUE;
    VkPhysicalDeviceDepthClipEnableFeaturesEXT dce{};
    dce.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
    dce.depthClipEnable = VK_TRUE;
    VkPhysicalDeviceDepthBiasControlFeaturesEXT dbc{};
    dbc.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT;
    dbc.depthBiasControl = VK_TRUE;
    dbc.leastRepresentableValueForceUnormRepresentation = VK_TRUE;
    dbc.floatRepresentation = VK_TRUE;
    dbc.depthBiasExact = VK_TRUE;
    VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT sliced_dev{};
    sliced_dev.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
    sliced_dev.imageSlicedViewOf3D = VK_TRUE;
    dcc.pNext = &dce;
    dce.pNext = &dbc;
    dbc.pNext = &sliced_dev;
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT fa{};
    fa.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
    fa.shaderBufferFloat32Atomics = VK_TRUE;
    fa.shaderBufferFloat32AtomicAdd = VK_TRUE;
    fa.shaderSharedFloat32Atomics = VK_TRUE;
    fa.shaderSharedFloat32AtomicAdd = VK_TRUE;
    fa.shaderImageFloat32Atomics = VK_TRUE;
    fa.shaderImageFloat32AtomicAdd = VK_TRUE;
    VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT fa2{};
    fa2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
    fa2.shaderBufferFloat32AtomicMinMax = VK_TRUE;
    fa2.shaderSharedFloat32AtomicMinMax = VK_TRUE;
    fa2.shaderImageFloat32AtomicMinMax = VK_TRUE;
    VkPhysicalDevicePipelineRobustnessFeaturesEXT prf_create{};
    prf_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
    prf_create.pipelineRobustness = VK_TRUE;
    VkPhysicalDeviceImageRobustnessFeaturesEXT ir_create{};
    ir_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
    ir_create.robustImageAccess = VK_TRUE;
    VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT smi_create{};
    smi_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
    smi_create.shaderModuleIdentifier = VK_TRUE;
    VkPhysicalDeviceShaderExpectAssumeFeaturesKHR expect_assume_create{};
    expect_assume_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
    expect_assume_create.shaderExpectAssume = VK_TRUE;
    VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR
        relaxed_create{};
    relaxed_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
    relaxed_create.shaderRelaxedExtendedInstruction = VK_TRUE;
    VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT
        replicated_create{};
    replicated_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
    replicated_create.shaderReplicatedComposites = VK_TRUE;
    VkPhysicalDeviceShaderFloatControls2FeaturesKHR float_controls2_create{};
    float_controls2_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
    float_controls2_create.shaderFloatControls2 = VK_TRUE;
    VkPhysicalDeviceImageViewMinLodFeaturesEXT minlod_create{};
    minlod_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
    minlod_create.minLod = VK_TRUE;
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg_create{};
    wg_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
    wg_create.workgroupMemoryExplicitLayout = VK_TRUE;
    wg_create.workgroupMemoryExplicitLayoutScalarBlockLayout = VK_TRUE;
    VkPhysicalDeviceLineRasterizationFeaturesKHR line_create{};
    line_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
    line_create.rectangularLines = VK_TRUE;
    VkPhysicalDevicePipelinePropertiesFeaturesEXT pp_create{};
    pp_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
    pp_create.pipelinePropertiesIdentifier = VK_TRUE;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pie_create{};
    pie_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
    pie_create.pipelineExecutableInfo = VK_TRUE;
    VkPhysicalDeviceMemoryPriorityFeaturesEXT memory_priority_create{};
    memory_priority_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
    memory_priority_create.memoryPriority = VK_TRUE;
    VkPhysicalDeviceDepthClampZeroOneFeaturesEXT dczo_create{};
    dczo_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
    dczo_create.depthClampZeroOne = VK_TRUE;
    VkPhysicalDeviceYcbcrImageArraysFeaturesEXT yia_create{};
    yia_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
    yia_create.ycbcrImageArrays = VK_TRUE;
    VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT nscm_create{};
    nscm_create.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
    nscm_create.nonSeamlessCubeMap = VK_TRUE;
    base.features.vertexPipelineStoresAndAtomics = VK_TRUE;
    base.pNext = &f16i8;
    f16i8.pNext = &s16;
    s16.pNext = &s8;
    s8.pNext = &subsg;
    subsg.pNext = &dot;
    dot.pNext = &tl;
    tl.pNext = &sync2;
    sync2.pNext = &di;
    di.pNext = &rob2;
    rob2.pNext = &bda;
    bda.pNext = &sbl;
    sbl.pNext = &ubsl;
    ubsl.pNext = &demote;
    demote.pNext = &term;
    term.pNext = &zinit;
    zinit.pNext = &a64;
    a64.pNext = &rotate;
    rotate.pNext = &subgroup_ucf;
    subgroup_ucf.pNext = &maxreconv;
    maxreconv.pNext = &fa;
    fa.pNext = &fa2;
    fa2.pNext = &prf_create;
    prf_create.pNext = &plr;
    plr.pNext = &dcc;
    sliced_dev.pNext = &ir_create;
    ir_create.pNext = &expect_assume_create;
    expect_assume_create.pNext = &relaxed_create;
    relaxed_create.pNext = &replicated_create;
    replicated_create.pNext = &float_controls2_create;
    float_controls2_create.pNext = &wg_create;
    wg_create.pNext = &smi_create;
    smi_create.pNext = &minlod_create;
    minlod_create.pNext = &line_create;
    line_create.pNext = &pp_create;
    pp_create.pNext = &pie_create;
    pie_create.pNext = &memory_priority_create;
    memory_priority_create.pNext = &dczo_create;
    dczo_create.pNext = &yia_create;
    yia_create.pNext = &nscm_create;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount =
        sizeof(kEnabledExtensions) / sizeof(kEnabledExtensions[0]);
    dci.ppEnabledExtensionNames = kEnabledExtensions;
    dci.pNext = &base;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    if (!dev) return 1;

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    // VK_KHR_maintenance6 feature/extension gating, direct/nested feature
    // structs, boolean validation, extension-only devices and command
    // resolution (including optional push-descriptor interaction commands).
    {
        const char* m6_ext[] = {"VK_KHR_maintenance6"};
        const char* push_ext[] = {"VK_KHR_push_descriptor"};
        const char* both_ext[] = {"VK_KHR_maintenance6",
                                  "VK_KHR_push_descriptor"};
        auto make_dev = [&](const char* const* exts, uint32_t ext_count,
                            const void* pnext, VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            float prio = 1.0f;
            VkDeviceQueueCreateInfo mqci{};
            mqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            mqci.queueFamilyIndex = 0;
            mqci.queueCount = 1;
            mqci.pQueuePriorities = &prio;
            VkDeviceCreateInfo d{};
            d.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            d.queueCreateInfoCount = 1;
            d.pQueueCreateInfos = &mqci;
            d.enabledExtensionCount = ext_count;
            d.ppEnabledExtensionNames = ext_count ? exts : nullptr;
            d.pNext = const_cast<void*>(pnext);
            return vkCreateDevice(phys, &d, nullptr, out);
        };
        VkPhysicalDeviceMaintenance6FeaturesKHR m6{};
        m6.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
        m6.maintenance6 = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &m6;
            const void* pnext =
                nested ? static_cast<const void*>(&wrap)
                       : static_cast<const void*>(&m6);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(nullptr, 0, pnext, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested maintenance6 feature requires the "
                            "extension"
                          : "direct maintenance6 feature requires the "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice ok = VK_NULL_HANDLE;
            EXPECT(make_dev(m6_ext, 1, pnext, &ok) == VK_SUCCESS &&
                       ok != VK_NULL_HANDLE,
                   nested ? "nested maintenance6 extension+feature device "
                            "created"
                          : "direct maintenance6 extension+feature device "
                            "created");
            if (ok) vkDestroyDevice(ok, nullptr);
        }
        m6.maintenance6 = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &m6;
            const void* pnext =
                nested ? static_cast<const void*>(&wrap)
                       : static_cast<const void*>(&m6);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(m6_ext, 1, pnext, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean maintenance6 rejected"
                          : "direct non-boolean maintenance6 rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        m6.maintenance6 = VK_TRUE;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(make_dev(m6_ext, 1, nullptr, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_KHR_maintenance6 extension-only device created");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(ext_only,
                                       "vkCmdBindDescriptorSets2KHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(ext_only,
                                           "vkCmdPushConstants2KHR") !=
                           nullptr,
                   "maintenance6 core *2 commands resolve with extension "
                   "enabled");
            EXPECT(vkGetDeviceProcAddr(
                       ext_only, "vkCmdPushDescriptorSet2KHR") == nullptr &&
                       vkGetDeviceProcAddr(
                           ext_only,
                           "vkCmdPushDescriptorSetWithTemplate2KHR") ==
                           nullptr,
                   "optional push-descriptor *2 commands do not resolve "
                   "without VK_KHR_push_descriptor");
            EXPECT(vkGetDeviceProcAddr(
                       ext_only, "vkCmdSetDescriptorBufferOffsets2EXT") ==
                           nullptr &&
                       vkGetDeviceProcAddr(
                           ext_only,
                           "vkCmdBindDescriptorBufferEmbeddedSamplers2EXT") ==
                           nullptr,
                   "unadvertised descriptor-buffer *2 commands do not resolve");
            vkDestroyDevice(ext_only, nullptr);
        }
        VkDevice push_only = VK_NULL_HANDLE;
        EXPECT(make_dev(push_ext, 1, nullptr, &push_only) == VK_SUCCESS &&
                   push_only != VK_NULL_HANDLE,
               "push-descriptor-only device created for gating check");
        if (push_only) {
            EXPECT(vkGetDeviceProcAddr(
                       push_only, "vkCmdPushDescriptorSet2KHR") == nullptr &&
                       vkGetDeviceProcAddr(
                           push_only, "vkCmdBindDescriptorSets2KHR") ==
                           nullptr,
                   "maintenance6 commands do not resolve without "
                   "VK_KHR_maintenance6");
            vkDestroyDevice(push_only, nullptr);
        }
        VkDevice both = VK_NULL_HANDLE;
        EXPECT(make_dev(both_ext, 2, nullptr, &both) == VK_SUCCESS &&
                   both != VK_NULL_HANDLE,
               "maintenance6 + push-descriptor extension-only device created");
        if (both) {
            EXPECT(vkGetDeviceProcAddr(both,
                                       "vkCmdBindDescriptorSets2KHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(both,
                                           "vkCmdPushConstants2KHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(
                           both, "vkCmdPushDescriptorSet2KHR") != nullptr &&
                       vkGetDeviceProcAddr(
                           both,
                           "vkCmdPushDescriptorSetWithTemplate2KHR") !=
                           nullptr,
                   "maintenance6 optional push-descriptor *2 commands "
                   "resolve when both extensions are enabled");
            EXPECT(vkGetDeviceProcAddr(
                       both, "vkCmdSetDescriptorBufferOffsets2EXT") ==
                       nullptr,
                   "descriptor-buffer *2 command unavailable without "
                   "VK_EXT_descriptor_buffer");
            vkDestroyDevice(both, nullptr);
        }
    }

    // VK_KHR_maintenance7 direct/nested feature gating, boolean validation
    // and extension-only device creation.
    {
        const char* m7_ext[] = {"VK_KHR_maintenance7"};
        auto make_dev = [&](const char* const* exts, uint32_t ext_count,
                            const void* pnext, VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            float p = 1.0f;
            VkDeviceQueueCreateInfo mqci{};
            mqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            mqci.queueFamilyIndex = 0;
            mqci.queueCount = 1;
            mqci.pQueuePriorities = &p;
            VkDeviceCreateInfo d{};
            d.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            d.queueCreateInfoCount = 1;
            d.pQueueCreateInfos = &mqci;
            d.enabledExtensionCount = ext_count;
            d.ppEnabledExtensionNames = ext_count ? exts : nullptr;
            d.pNext = const_cast<void*>(pnext);
            return vkCreateDevice(phys, &d, nullptr, out);
        };
        VkPhysicalDeviceMaintenance7FeaturesKHR m7{};
        m7.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
        m7.maintenance7 = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &m7;
            const void* pnext =
                nested ? static_cast<const void*>(&wrap)
                       : static_cast<const void*>(&m7);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(nullptr, 0, pnext, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested maintenance7 feature requires the "
                            "extension"
                          : "direct maintenance7 feature requires the "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice ok = VK_NULL_HANDLE;
            EXPECT(make_dev(m7_ext, 1, pnext, &ok) == VK_SUCCESS &&
                       ok != VK_NULL_HANDLE,
                   nested ? "nested maintenance7 extension+feature device "
                            "created"
                          : "direct maintenance7 extension+feature device "
                            "created");
            if (ok) vkDestroyDevice(ok, nullptr);
        }
        m7.maintenance7 = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &m7;
            const void* pnext =
                nested ? static_cast<const void*>(&wrap)
                       : static_cast<const void*>(&m7);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_dev(m7_ext, 1, pnext, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean maintenance7 rejected"
                          : "direct non-boolean maintenance7 rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        m7.maintenance7 = VK_TRUE;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(make_dev(m7_ext, 1, nullptr, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_KHR_maintenance7 extension-only device created");
        if (ext_only) vkDestroyDevice(ext_only, nullptr);
        m7.maintenance7 = VK_FALSE;
        VkDevice feature_false = VK_NULL_HANDLE;
        EXPECT(make_dev(m7_ext, 1, &m7, &feature_false) == VK_SUCCESS &&
                   feature_false != VK_NULL_HANDLE,
               "VK_KHR_maintenance7 extension with maintenance7=FALSE device "
               "created");
        if (feature_false) vkDestroyDevice(feature_false, nullptr);
    }

    // VK_KHR_maintenance5 metadata, feature/property queries, dependency
    // visibility, direct/nested device gating and entry-point resolution.
    {
        uint32_t m5_count = 0;
        uint32_t m5_version = 0;
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      exts.data()));
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName, "VK_KHR_maintenance5") == 0) {
                ++m5_count;
                m5_version = e.specVersion;
            }
        EXPECT(m5_count == 1 && m5_version == 1,
               "VK_KHR_maintenance5 advertised once at spec version 1");
        VkPhysicalDeviceMaintenance5FeaturesKHR m5{};
        m5.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &m5;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(m5.maintenance5 == VK_TRUE,
               "maintenance5 feature queried true on Vulkan 1.3");
        VkPhysicalDeviceMaintenance5PropertiesKHR props{};
        props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &props;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        EXPECT(props.sType ==
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR &&
               props.earlyFragmentMultisampleCoverageAfterSampleCounting ==
                   VK_FALSE &&
               props.earlyFragmentSampleMaskTestBeforeSampleCounting ==
                   VK_FALSE &&
               props.depthStencilSwizzleOneSupport == VK_FALSE &&
               props.polygonModePointSize == VK_TRUE &&
               props.nonStrictSinglePixelWideLinesUseParallelogram ==
                   VK_FALSE &&
               props.nonStrictWideLinesUseParallelogram == VK_TRUE,
               "maintenance5 properties report truthful sample/line/point "
               "capabilities");
        EXPECT(vkGetDeviceProcAddr(dev, "vkCmdBindIndexBuffer2KHR") ==
                       nullptr &&
                   vkGetDeviceProcAddr(
                       dev, "vkGetRenderingAreaGranularityKHR") == nullptr &&
                   vkGetDeviceProcAddr(
                       dev, "vkGetDeviceImageSubresourceLayoutKHR") ==
                       nullptr &&
                   vkGetDeviceProcAddr(
                       dev, "vkGetImageSubresourceLayout2KHR") == nullptr,
               "maintenance5 entry points do not resolve without the "
               "extension");
        const char* m5_ext[] = {"VK_KHR_maintenance5"};
        auto make_m5_dev = [&](const char* const* exts2, uint32_t ext_count,
                               const void* pnext, VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            float p = 1.0f;
            VkDeviceQueueCreateInfo mqci{};
            mqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            mqci.queueFamilyIndex = 0;
            mqci.queueCount = 1;
            mqci.pQueuePriorities = &p;
            VkDeviceCreateInfo d{};
            d.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            d.queueCreateInfoCount = 1;
            d.pQueueCreateInfos = &mqci;
            d.enabledExtensionCount = ext_count;
            d.ppEnabledExtensionNames = ext_count ? exts2 : nullptr;
            d.pNext = const_cast<void*>(pnext);
            return vkCreateDevice(phys, &d, nullptr, out);
        };
        m5.maintenance5 = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &m5;
            const void* pnext =
                nested ? static_cast<const void*>(&wrap)
                       : static_cast<const void*>(&m5);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_m5_dev(nullptr, 0, pnext, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested maintenance5 feature requires the "
                            "extension"
                          : "direct maintenance5 feature requires the "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            VkDevice ok = VK_NULL_HANDLE;
            EXPECT(make_m5_dev(m5_ext, 1, pnext, &ok) == VK_SUCCESS &&
                       ok != VK_NULL_HANDLE,
                   nested ? "nested maintenance5 extension+feature device "
                            "created"
                          : "direct maintenance5 extension+feature device "
                            "created");
            if (ok) vkDestroyDevice(ok, nullptr);
        }
        m5.maintenance5 = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &m5;
            const void* pnext =
                nested ? static_cast<const void*>(&wrap)
                       : static_cast<const void*>(&m5);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(make_m5_dev(m5_ext, 1, pnext, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean maintenance5 rejected"
                          : "direct non-boolean maintenance5 rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        m5.maintenance5 = VK_TRUE;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(make_m5_dev(m5_ext, 1, nullptr, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_KHR_maintenance5 extension-only device created");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(ext_only,
                                       "vkCmdBindIndexBuffer2KHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(
                           ext_only, "vkGetRenderingAreaGranularityKHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(
                           ext_only,
                           "vkGetDeviceImageSubresourceLayoutKHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(
                           ext_only, "vkGetImageSubresourceLayout2KHR") !=
                           nullptr,
                   "maintenance5 macro commands resolve with the extension");
            vkDestroyDevice(ext_only, nullptr);
        }
        m5.maintenance5 = VK_FALSE;
        VkDevice feature_false = VK_NULL_HANDLE;
        EXPECT(make_m5_dev(m5_ext, 1, &m5, &feature_false) == VK_SUCCESS &&
                   feature_false != VK_NULL_HANDLE,
               "VK_KHR_maintenance5 extension with maintenance5=FALSE device "
               "created");
        if (feature_false) vkDestroyDevice(feature_false, nullptr);
    }

    // VK_EXT_depth_clip_control extension/feature gating and dependency
    // metadata: feature true without the extension is refused, a non-boolean
    // feature value is refused, and extension-only/feature-enabled devices
    // are created cleanly.
    {
        VkPhysicalDeviceDepthClipControlFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT;
        f.depthClipControl = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f;
        VkDeviceCreateInfo probe = dci;
        probe.pNext = &f2;
        probe.enabledExtensionCount = 0;
        probe.ppEnabledExtensionNames = nullptr;
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "depthClipControl feature requires the extension");
        if (bad) vkDestroyDevice(bad, nullptr);
        f.depthClipControl = static_cast<VkBool32>(2);
        const char* dcc_ext[] = {"VK_EXT_depth_clip_control"};
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = dcc_ext;
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "non-boolean depthClipControl feature value refused");
        if (bad) vkDestroyDevice(bad, nullptr);
        f.depthClipControl = VK_FALSE;
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                   bad != VK_NULL_HANDLE,
               "VK_EXT_depth_clip_control extension without feature created");
        if (bad) vkDestroyDevice(bad, nullptr);
    }
    // VK_EXT_depth_clip_enable extension/feature gating and dependency
    // metadata mirrors the depth_clip_control contract: feature true without
    // the extension is refused, non-boolean values are refused, and
    // extension-only/feature-enabled devices are created cleanly.
    {
        VkPhysicalDeviceDepthClipEnableFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
        f.depthClipEnable = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f;
        VkDeviceCreateInfo probe = dci;
        probe.pNext = &f2;
        probe.enabledExtensionCount = 0;
        probe.ppEnabledExtensionNames = nullptr;
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "depthClipEnable feature requires the extension");
        if (bad) vkDestroyDevice(bad, nullptr);
        f.depthClipEnable = static_cast<VkBool32>(2);
        const char* dce_ext[] = {"VK_EXT_depth_clip_enable"};
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = dce_ext;
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "non-boolean depthClipEnable feature value refused");
        if (bad) vkDestroyDevice(bad, nullptr);
        f.depthClipEnable = VK_FALSE;
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                   bad != VK_NULL_HANDLE,
               "VK_EXT_depth_clip_enable extension without feature created");
        if (bad) vkDestroyDevice(bad, nullptr);
    }
    // VK_EXT_depth_clamp_zero_one / VK_KHR_depth_clamp_zero_one feature
    // gating: direct/nested feature requests require an enabled extension
    // alias, non-boolean values are refused, and extension-only devices are
    // accepted.
    {
        VkPhysicalDeviceDepthClampZeroOneFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT;
        f.depthClampZeroOne = VK_TRUE;
        const char* ext_names[] = {"VK_EXT_depth_clamp_zero_one",
                                   "VK_KHR_depth_clamp_zero_one"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested depthClampZeroOne feature requires the "
                            "extension"
                          : "direct depthClampZeroOne feature requires the "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            for (const char* ext_name : ext_names) {
                const char* one[] = {ext_name};
                probe.enabledExtensionCount = 1;
                probe.ppEnabledExtensionNames = one;
                VkDevice okay = VK_NULL_HANDLE;
                EXPECT(vkCreateDevice(phys, &probe, nullptr, &okay) ==
                               VK_SUCCESS &&
                           okay != VK_NULL_HANDLE,
                       nested ? "nested extension+depthClampZeroOne device "
                                "created"
                              : "direct extension+depthClampZeroOne device "
                                "created");
                if (okay) vkDestroyDevice(okay, nullptr);
            }
        }
        f.depthClampZeroOne = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            const char* kh_ext[] = {"VK_KHR_depth_clamp_zero_one"};
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = kh_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean depthClampZeroOne refused"
                          : "direct non-boolean depthClampZeroOne refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        for (const char* ext_name : ext_names) {
            const char* one[] = {ext_name};
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = one;
            probe.pNext = nullptr;
            VkDevice ext_only = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) ==
                           VK_SUCCESS &&
                       ext_only != VK_NULL_HANDLE,
                   "depth-clamp-zero-one extension-only device created");
            if (ext_only) vkDestroyDevice(ext_only, nullptr);
        }
    }
    // VK_EXT_depth_clamp_control feature gating (direct/nested), extension-only
    // device acceptance, boolean validation and command entry-point gating.
    {
        VkPhysicalDeviceDepthClampControlFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT;
        f.depthClampControl = VK_TRUE;
        const char* dcc_ext[] = {"VK_EXT_depth_clamp_control"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested depthClampControl feature requires the "
                            "extension"
                          : "direct depthClampControl feature requires the "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = dcc_ext;
            VkDevice okay = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &okay) ==
                           VK_SUCCESS &&
                       okay != VK_NULL_HANDLE,
                   nested ? "nested extension+depthClampControl device "
                            "created"
                          : "direct extension+depthClampControl device "
                            "created");
            if (okay) {
                EXPECT(vkGetDeviceProcAddr(okay,
                                           "vkCmdSetDepthClampRangeEXT") !=
                           nullptr,
                       "depthClampRange command resolves with extension");
                vkDestroyDevice(okay, nullptr);
            }
        }
        f.depthClampControl = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = dcc_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean depthClampControl refused"
                          : "direct non-boolean depthClampControl refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = dcc_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) ==
                       VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "depth-clamp-control extension-only device created");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(ext_only,
                                       "vkCmdSetDepthClampRangeEXT") !=
                       nullptr,
                   "depthClampRange command resolves on extension-only "
                   "device");
            vkDestroyDevice(ext_only, nullptr);
        }
    }

    // VK_EXT_ycbcr_image_arrays feature gating: direct/nested feature
    // requests require the extension, non-boolean values are refused, and
    // extension-only devices are accepted.
    {
        VkPhysicalDeviceYcbcrImageArraysFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT;
        f.ycbcrImageArrays = VK_TRUE;
        const char* yia_ext[] = {"VK_EXT_ycbcr_image_arrays"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested ycbcrImageArrays feature requires the "
                            "extension"
                          : "direct ycbcrImageArrays feature requires the "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = yia_ext;
            VkDevice okay = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &okay) ==
                           VK_SUCCESS &&
                       okay != VK_NULL_HANDLE,
                   nested ? "nested extension+ycbcrImageArrays device created"
                          : "direct extension+ycbcrImageArrays device created");
            if (okay) vkDestroyDevice(okay, nullptr);
        }
        f.ycbcrImageArrays = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = yia_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean ycbcrImageArrays refused"
                          : "direct non-boolean ycbcrImageArrays refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = yia_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) ==
                       VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_EXT_ycbcr_image_arrays extension-only device created");
        if (ext_only) vkDestroyDevice(ext_only, nullptr);
    }

    // VK_EXT_discard_rectangles: featureless spec-2 extension, bounded
    // maxDiscardRectangles property, exact proc-address gating and
    // extension-only device creation.
    {
        VkPhysicalDeviceDiscardRectanglePropertiesEXT dp{};
        dp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &dp;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        EXPECT(dp.maxDiscardRectangles == 4,
               "maxDiscardRectangles reports the bounded limit 4");
        const char* dr_ext[] = {"VK_EXT_discard_rectangles"};
        for (const char* cmd : {"vkCmdSetDiscardRectangleEXT",
                                "vkCmdSetDiscardRectangleEnableEXT",
                                "vkCmdSetDiscardRectangleModeEXT"})
            EXPECT(vkGetDeviceProcAddr(dev, cmd) != nullptr,
                   (std::string("discard rectangle command resolves: ") +
                    cmd)
                       .c_str());
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = dr_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) ==
                       VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "discard-rectangles extension-only device created");
        if (ext_only) {
            for (const char* cmd : {"vkCmdSetDiscardRectangleEXT",
                                    "vkCmdSetDiscardRectangleEnableEXT",
                                    "vkCmdSetDiscardRectangleModeEXT"})
                EXPECT(vkGetDeviceProcAddr(ext_only, cmd) != nullptr,
                       (std::string("discard rectangle command resolves on "
                                    "extension-only device: ") +
                        cmd)
                           .c_str());
            vkDestroyDevice(ext_only, nullptr);
        }
        VkDevice noext = VK_NULL_HANDLE;
        VkDeviceCreateInfo probe_off = dci;
        probe_off.enabledExtensionCount = 0;
        probe_off.ppEnabledExtensionNames = nullptr;
        probe_off.pNext = nullptr;
        // The main device enabled the extension; a device that does not must
        // not expose its commands.
        if (vkCreateDevice(phys, &probe_off, nullptr, &noext) == VK_SUCCESS &&
            noext) {
            for (const char* cmd : {"vkCmdSetDiscardRectangleEXT",
                                    "vkCmdSetDiscardRectangleEnableEXT",
                                    "vkCmdSetDiscardRectangleModeEXT"})
                EXPECT(vkGetDeviceProcAddr(noext, cmd) == nullptr,
                       (std::string("discard rectangle command hidden "
                                    "without extension: ") +
                        cmd)
                           .c_str());
            vkDestroyDevice(noext, nullptr);
        }
    }

    // VK_EXT_non_seamless_cube_map: standalone feature query, direct/nested
    // device-create gating, extension-only devices, exact dependency metadata
    // and VUID-06788 sampler-create flag validation.
    {
        uint32_t nscm_ext_n = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &nscm_ext_n,
                                             nullptr);
        std::vector<VkExtensionProperties> nscm_exts(nscm_ext_n);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &nscm_ext_n,
                                             nscm_exts.data());
        uint32_t nscm_count = 0;
        bool nscm_v1 = false;
        for (const auto& e : nscm_exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_non_seamless_cube_map") == 0) {
                ++nscm_count;
                nscm_v1 = e.specVersion == 1;
            }
        }
        EXPECT(nscm_count == 1 && nscm_v1,
               "VK_EXT_non_seamless_cube_map advertised once at spec 1");
        VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT q{};
        q.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 qf2{};
        qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        qf2.pNext = &q;
        vkGetPhysicalDeviceFeatures2(phys, &qf2);
        EXPECT(q.nonSeamlessCubeMap == VK_TRUE,
               "nonSeamlessCubeMap feature queried true standalone");

        VkSamplerCreateInfo stmp{};
        stmp.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        stmp.magFilter = stmp.minFilter = VK_FILTER_LINEAR;
        stmp.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        stmp.addressModeU = stmp.addressModeV = stmp.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        stmp.maxLod = 1.0f;
        stmp.flags = VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
        VkSampler ok_s = VK_NULL_HANDLE;
        EXPECT(vkCreateSampler(dev, &stmp, nullptr, &ok_s) == VK_SUCCESS &&
                   ok_s != VK_NULL_HANDLE,
               "non-seamless sampler flag accepted with feature enabled");
        if (ok_s) vkDestroySampler(dev, ok_s, nullptr);
        VkSamplerCreateInfo badflags = stmp;
        badflags.flags = static_cast<VkSamplerCreateFlags>(
            VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT |
            VK_SAMPLER_CREATE_SUBSAMPLED_BIT_EXT);
        VkSampler bad_s = VK_NULL_HANDLE;
        EXPECT(vkCreateSampler(dev, &badflags, nullptr, &bad_s) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad_s == VK_NULL_HANDLE,
               "unsupported sampler flag bit rejected alongside non-seamless");

        const char* nscm_ext[] = {"VK_EXT_non_seamless_cube_map"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT f{};
            f.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT;
            f.nonSeamlessCubeMap = VK_TRUE;
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested nonSeamlessCubeMap requires extension"
                          : "direct nonSeamlessCubeMap requires extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = nscm_ext;
            VkDevice okay = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &okay) ==
                           VK_SUCCESS &&
                       okay != VK_NULL_HANDLE,
                   nested ? "nested extension+nonSeamlessCubeMap device "
                            "created"
                          : "direct extension+nonSeamlessCubeMap device "
                            "created");
            if (okay) {
                VkSampler s = VK_NULL_HANDLE;
                EXPECT(vkCreateSampler(okay, &stmp, nullptr, &s) ==
                           VK_SUCCESS &&
                       s != VK_NULL_HANDLE,
                       "non-seamless sampler flag accepted on probe device");
                if (s) vkDestroySampler(okay, s, nullptr);
                vkDestroyDevice(okay, nullptr);
            }
            f.nonSeamlessCubeMap = static_cast<VkBool32>(2);
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean nonSeamlessCubeMap refused"
                          : "direct non-boolean nonSeamlessCubeMap refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = nscm_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "non-seamless extension-only device created");
        if (ext_only) {
            VkSampler s = VK_NULL_HANDLE;
            EXPECT(vkCreateSampler(ext_only, &stmp, nullptr, &s) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       s == VK_NULL_HANDLE,
                   "non-seamless sampler flag rejected without feature "
                   "(VUID 06788)");
            stmp.flags = 0;
            EXPECT(vkCreateSampler(ext_only, &stmp, nullptr, &s) ==
                           VK_SUCCESS &&
                       s != VK_NULL_HANDLE,
                   "extension-only device still creates seamless sampler");
            if (s) vkDestroySampler(ext_only, s, nullptr);
            vkDestroyDevice(ext_only, nullptr);
        }
    }

    // VK_EXT_legacy_vertex_attributes: spec-1 metadata, standalone
    // feature/property query, dependency/boolean gating and extension-only
    // devices.
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, exts.data());
        uint32_t count = 0;
        bool spec1 = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_legacy_vertex_attributes") == 0) {
                ++count;
                spec1 = e.specVersion == 1;
            }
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
        vkGetPhysicalDeviceFeatures2(phys, &qf2);
        EXPECT(q.legacyVertexAttributes == VK_TRUE,
               "legacyVertexAttributes feature queried true standalone");
        VkPhysicalDeviceLegacyVertexAttributesPropertiesEXT qp{};
        qp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 qp2{};
        qp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        qp2.pNext = &qp;
        vkGetPhysicalDeviceProperties2(phys, &qp2);
        EXPECT(qp.nativeUnalignedPerformance == VK_FALSE,
               "nativeUnalignedPerformance truthfully reports false");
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
                            bool with_feature, VkBool32 value, bool nested,
                            VkDevice* out) -> VkResult {
            *out = VK_NULL_HANDLE;
            VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT f{};
            f.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT;
            f.legacyVertexAttributes = value;
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &f;
            VkDeviceCreateInfo dci{};
            dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dci.queueCreateInfoCount = 1;
            dci.pQueueCreateInfos = &qci;
            dci.enabledExtensionCount = ext_count;
            dci.ppEnabledExtensionNames = ext_count ? exts : nullptr;
            if (with_feature)
                dci.pNext = nested ? static_cast<void*>(&wrap)
                                   : static_cast<void*>(&f);
            return vkCreateDevice(phys, &dci, nullptr, out);
        };
        for (bool nested : {false, true}) {
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(make_dev(nullptr, 0, true, VK_TRUE, nested, &d) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       d == VK_NULL_HANDLE,
                   nested ? "nested legacyVertexAttributes requires extension"
                          : "direct legacyVertexAttributes requires "
                            "extension");
            d = VK_NULL_HANDLE;
            EXPECT(make_dev(legacy_ext, 1, true, VK_TRUE, nested, &d) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       d == VK_NULL_HANDLE,
                   nested ? "nested legacyVertexAttributes requires dynamic "
                            "vertex input dependency extension"
                          : "direct legacyVertexAttributes requires dynamic "
                            "vertex input dependency extension");
            d = VK_NULL_HANDLE;
            EXPECT(make_dev(both_ext, 2, true, VK_TRUE, nested, &d) ==
                           VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   nested ? "nested legacyVertexAttributes device created"
                          : "direct legacyVertexAttributes device created");
            if (d) vkDestroyDevice(d, nullptr);
            d = VK_NULL_HANDLE;
            EXPECT(make_dev(both_ext, 2, true, static_cast<VkBool32>(2),
                            nested, &d) == VK_ERROR_FEATURE_NOT_PRESENT &&
                       d == VK_NULL_HANDLE,
                   nested ? "nested non-boolean legacyVertexAttributes refused"
                          : "direct non-boolean legacyVertexAttributes "
                            "refused");
        }
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(make_dev(both_ext, 2, false, VK_FALSE, false, &ext_only) ==
                       VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "legacy extension-only device created with dependency");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(ext_only, "vkCmdSetVertexInputEXT") !=
                       nullptr,
                   "dynamic vertex input command resolves on extension-only "
                   "device");
            vkDestroyDevice(ext_only, nullptr);
        }
        VkDevice missing_dep = VK_NULL_HANDLE;
        EXPECT(make_dev(legacy_ext, 1, false, VK_FALSE, false, &missing_dep) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   missing_dep == VK_NULL_HANDLE,
               "legacy extension without dynamic vertex input dependency "
               "refused");
    }

    // VK_EXT_rgba10x6_formats extension/feature gating: the feature request
    // is accepted directly and nested inside VkPhysicalDeviceFeatures2 only
    // with the extension enabled, non-boolean values are refused, and an
    // extension-only device is created cleanly.
    {
        VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT;
        f.formatRgba10x6WithoutYCbCrSampler = VK_TRUE;
        const char* rgba_ext[] = {"VK_EXT_rgba10x6_formats"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested formatRgba10x6WithoutYCbCrSampler feature "
                            "requires the extension"
                          : "direct formatRgba10x6WithoutYCbCrSampler feature "
                            "requires the extension");
            if (bad) vkDestroyDevice(bad, nullptr);

            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = rgba_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+formatRgba10x6 device created"
                          : "direct extension+formatRgba10x6 device created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.formatRgba10x6WithoutYCbCrSampler = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = rgba_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean formatRgba10x6 feature refused"
                          : "direct non-boolean formatRgba10x6 feature refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = rgba_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_rgba10x6_formats extension-only device created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }
    // VK_EXT_texel_buffer_alignment feature/extension gating: direct and
    // VkPhysicalDeviceFeatures2-nested chains both require the extension,
    // validate the boolean, and allow extension-only devices.
    {
        VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT;
        f.texelBufferAlignment = VK_TRUE;
        const char* tba_ext[] = {"VK_EXT_texel_buffer_alignment"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested texelBufferAlignment feature requires the "
                            "extension"
                          : "direct texelBufferAlignment feature requires "
                            "the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = tba_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+texelBufferAlignment device "
                            "created"
                          : "direct extension+texelBufferAlignment device "
                            "created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.texelBufferAlignment = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = tba_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean texelBufferAlignment refused"
                          : "direct non-boolean texelBufferAlignment refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = tba_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_texel_buffer_alignment extension-only device created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }
    // VK_EXT_pipeline_robustness feature/extension gating: pipelineRobustness
    // requires the extension, non-boolean values are refused, and direct or
    // nested feature chains are both accepted.
    {
        VkPhysicalDevicePipelineRobustnessFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
        f.pipelineRobustness = VK_TRUE;
        const char* pr_ext[] = {"VK_EXT_pipeline_robustness"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested pipelineRobustness feature requires the "
                            "extension"
                          : "direct pipelineRobustness feature requires "
                            "the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = pr_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+pipelineRobustness device "
                            "created"
                          : "direct extension+pipelineRobustness device "
                            "created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.pipelineRobustness = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = pr_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean pipelineRobustness refused"
                          : "direct non-boolean pipelineRobustness refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = pr_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_pipeline_robustness extension-only device created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }
    // VK_EXT_image_sliced_view_of_3d feature/extension gating: direct and
    // VkPhysicalDeviceFeatures2-nested chains require the extension, validate
    // the boolean and allow extension-only devices.
    {
        VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
        f.imageSlicedViewOf3D = VK_TRUE;
        const char* sliced_ext[] = {"VK_EXT_image_sliced_view_of_3d"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested imageSlicedViewOf3D feature requires the "
                            "extension"
                          : "direct imageSlicedViewOf3D feature requires the "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = sliced_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+imageSlicedViewOf3D device created"
                          : "direct extension+imageSlicedViewOf3D device created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.imageSlicedViewOf3D = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = sliced_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean imageSlicedViewOf3D refused"
                          : "direct non-boolean imageSlicedViewOf3D refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = sliced_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_image_sliced_view_of_3d extension-only device created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }
    // VK_EXT_image_sliced_view_of_3d dependency metadata: 1.0 requires both
    // VK_KHR_get_physical_device_properties2 and VK_KHR_maintenance1; a 1.0
    // instance with properties2 only is still missing maintenance1.
    {
        VkDeviceCreateInfo d10 = dci;
        d10.pNext = nullptr;
        VkApplicationInfo a10{};
        a10.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        a10.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo iici{};
        iici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        iici.pApplicationInfo = &a10;
        const char* sliced_only[] = {"VK_EXT_image_sliced_view_of_3d"};
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10));
        if (i10) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10, &pn, &p10));
            d10.enabledExtensionCount = 1;
            d10.ppEnabledExtensionNames = sliced_only;
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(p10, &d10, nullptr, &d) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   d == VK_NULL_HANDLE,
                   "1.0 sliced view extension requires properties2 and "
                   "maintenance1");
            if (d) vkDestroyDevice(d, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        const char* props2[] = {"VK_KHR_get_physical_device_properties2"};
        iici.enabledExtensionCount = 1;
        iici.ppEnabledExtensionNames = props2;
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10p));
        if (i10p) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10p, &pn, &p10));
            d10.enabledExtensionCount = 1;
            d10.ppEnabledExtensionNames = sliced_only;
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(p10, &d10, nullptr, &d) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   d == VK_NULL_HANDLE,
                   "1.0 sliced view extension with properties2 still requires "
                   "maintenance1");
            if (d) vkDestroyDevice(d, nullptr);
            const char* both[] = {"VK_EXT_image_sliced_view_of_3d",
                                  "VK_KHR_maintenance1"};
            VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT f10{};
            f10.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT;
            f10.imageSlicedViewOf3D = VK_TRUE;
            d10.enabledExtensionCount = 2;
            d10.ppEnabledExtensionNames = both;
            d10.pNext = &f10;
            d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(p10, &d10, nullptr, &d) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   "1.0 sliced view extension + properties2 + maintenance1 "
                   "device created");
            if (d) vkDestroyDevice(d, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_image_view_min_lod feature/extension gating: direct and
    // VkPhysicalDeviceFeatures2-nested chains require the extension, validate
    // the boolean, allow extension-only devices, and enforce the
    // properties2-or-Vulkan-1.1 dependency at 1.0.
    {
        VkPhysicalDeviceImageViewMinLodFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT;
        f.minLod = VK_TRUE;
        const char* minlod_ext[] = {"VK_EXT_image_view_min_lod"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested minLod feature requires the extension"
                          : "direct minLod feature requires the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = minlod_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+minLod feature device created"
                          : "direct extension+minLod feature device created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.minLod = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = minlod_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean minLod refused"
                          : "direct non-boolean minLod refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = minlod_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_image_view_min_lod extension-only device created");
        if (nofeat) {
            // Extension-only view creation accepts minLod=0.0 but rejects a
            // nonzero value while the feature is disabled (VUID 06455).
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = VK_FORMAT_R8G8B8A8_UNORM;
            ii.extent = {8, 8, 1};
            ii.mipLevels = 2;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_LINEAR;
            ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImage img = VK_NULL_HANDLE;
            VK_CHECK(vkCreateImage(nofeat, &ii, nullptr, &img));
            if (img) {
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = img;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vi.format = VK_FORMAT_R8G8B8A8_UNORM;
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1};
                VkImageViewMinLodCreateInfoEXT ml{};
                ml.sType =
                    VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT;
                ml.minLod = 0.0f;
                vi.pNext = &ml;
                VkImageView view = VK_NULL_HANDLE;
                EXPECT(vkCreateImageView(nofeat, &vi, nullptr, &view) ==
                           VK_SUCCESS,
                       "extension-only minLod=0.0 view accepted");
                if (view) vkDestroyImageView(nofeat, view, nullptr);
                ml.minLod = 1.0f;
                view = VK_NULL_HANDLE;
                EXPECT(vkCreateImageView(nofeat, &vi, nullptr, &view) ==
                               VK_ERROR_FEATURE_NOT_PRESENT &&
                           view == VK_NULL_HANDLE,
                       "extension-only nonzero minLod rejected (VUID 06455)");
                if (view) vkDestroyImageView(nofeat, view, nullptr);
                vkDestroyImage(nofeat, img, nullptr);
            }
            vkDestroyDevice(nofeat, nullptr);
        }
        VkApplicationInfo a10{};
        a10.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        a10.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo iici{};
        iici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        iici.pApplicationInfo = &a10;
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10));
        if (i10) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10, &pn, &p10));
            VkDeviceCreateInfo d10 = dci;
            d10.pNext = nullptr;
            d10.enabledExtensionCount = 1;
            d10.ppEnabledExtensionNames = minlod_ext;
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(p10, &d10, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "1.0 image-view minLod extension requires properties2 or "
                   "Vulkan 1.1");
            if (bad) vkDestroyDevice(bad, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
    }
    // VK_EXT_image_2d_view_of_3d feature/extension gating: direct and
    // VkPhysicalDeviceFeatures2-nested chains require the extension and
    // validate both boolean feature fields; extension-only devices are
    // accepted with the features off.
    {
        const char* view_ext[] = {"VK_EXT_image_2d_view_of_3d"};
        VkPhysicalDeviceImage2DViewOf3DFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
        f.image2DViewOf3D = VK_TRUE;
        f.sampler2DViewOf3D = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested image2DViewOf3D/sampler2DViewOf3D "
                            "features require the extension"
                          : "direct image2DViewOf3D/sampler2DViewOf3D "
                            "features require the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = view_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+image2DViewOf3D/"
                            "sampler2DViewOf3D device created"
                          : "direct extension+image2DViewOf3D/"
                            "sampler2DViewOf3D device created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        // Each feature bit is independently selectable with the extension.
        f.image2DViewOf3D = VK_TRUE;
        f.sampler2DViewOf3D = VK_FALSE;
        {
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = view_ext;
            probe.pNext = &f;
            VkDevice dev = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &dev) == VK_SUCCESS &&
                       dev != VK_NULL_HANDLE,
                   "image2DViewOf3D alone with extension device created");
            if (dev) vkDestroyDevice(dev, nullptr);
        }
        f.image2DViewOf3D = VK_FALSE;
        f.sampler2DViewOf3D = VK_TRUE;
        {
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = view_ext;
            probe.pNext = &f;
            VkDevice dev = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &dev) == VK_SUCCESS &&
                       dev != VK_NULL_HANDLE,
                   "sampler2DViewOf3D alone with extension device created");
            if (dev) vkDestroyDevice(dev, nullptr);
        }
        // Malformed boolean values in either field are refused.
        f.image2DViewOf3D = static_cast<VkBool32>(2);
        f.sampler2DViewOf3D = VK_FALSE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = view_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean image2DViewOf3D refused"
                          : "direct non-boolean image2DViewOf3D refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.image2DViewOf3D = VK_TRUE;
        f.sampler2DViewOf3D = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = view_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean sampler2DViewOf3D refused"
                          : "direct non-boolean sampler2DViewOf3D refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = view_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_image_2d_view_of_3d extension-only device created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }
    // VK_EXT_image_2d_view_of_3d dependency metadata: like the sliced-view
    // extension, 1.0 requires both VK_KHR_get_physical_device_properties2 and
    // VK_KHR_maintenance1.
    {
        VkDeviceCreateInfo d10 = dci;
        d10.pNext = nullptr;
        VkApplicationInfo a10{};
        a10.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        a10.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo iici{};
        iici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        iici.pApplicationInfo = &a10;
        const char* view_only[] = {"VK_EXT_image_2d_view_of_3d"};
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10));
        if (i10) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10, &pn, &p10));
            d10.enabledExtensionCount = 1;
            d10.ppEnabledExtensionNames = view_only;
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(p10, &d10, nullptr, &d) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   d == VK_NULL_HANDLE,
                   "1.0 image 2D view extension requires properties2 and "
                   "maintenance1");
            if (d) vkDestroyDevice(d, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
        const char* props2[] = {"VK_KHR_get_physical_device_properties2"};
        iici.enabledExtensionCount = 1;
        iici.ppEnabledExtensionNames = props2;
        VkInstance i10p = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10p));
        if (i10p) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10p, &pn, &p10));
            d10.enabledExtensionCount = 1;
            d10.ppEnabledExtensionNames = view_only;
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(p10, &d10, nullptr, &d) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   d == VK_NULL_HANDLE,
                   "1.0 image 2D view extension with properties2 still "
                   "requires maintenance1");
            if (d) vkDestroyDevice(d, nullptr);
            const char* both[] = {"VK_EXT_image_2d_view_of_3d",
                                  "VK_KHR_maintenance1"};
            VkPhysicalDeviceImage2DViewOf3DFeaturesEXT f10{};
            f10.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT;
            f10.image2DViewOf3D = VK_TRUE;
            f10.sampler2DViewOf3D = VK_TRUE;
            d10.enabledExtensionCount = 2;
            d10.ppEnabledExtensionNames = both;
            d10.pNext = &f10;
            d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(p10, &d10, nullptr, &d) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   "1.0 image 2D view extension + properties2 + maintenance1 "
                   "device created");
            if (d) vkDestroyDevice(d, nullptr);
            vkDestroyInstance(i10p, nullptr);
        }
    }
    // VK_EXT_mutable_descriptor_type feature/extension gating: direct and
    // VkPhysicalDeviceFeatures2-nested chains require the extension, validate
    // the boolean, and allow extension-only devices (feature off).
    {
        VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
        f.mutableDescriptorType = VK_TRUE;
        const char* mut_ext[] = {"VK_EXT_mutable_descriptor_type"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested mutableDescriptorType feature requires "
                            "the extension"
                          : "direct mutableDescriptorType feature requires "
                            "the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = mut_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+mutableDescriptorType device "
                            "created"
                          : "direct extension+mutableDescriptorType device "
                            "created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.mutableDescriptorType = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = mut_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean mutableDescriptorType refused"
                          : "direct non-boolean mutableDescriptorType refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = mut_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_mutable_descriptor_type extension-only device created");
        if (nofeat) {
            VkDescriptorSetLayoutBinding mb{};
            mb.binding = 0;
            mb.descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
            mb.descriptorCount = 1;
            mb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorType allowed[2] = {
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
            VkMutableDescriptorTypeListEXT ml{2, allowed};
            VkMutableDescriptorTypeCreateInfoEXT mci{};
            mci.sType =
                VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
            mci.mutableDescriptorTypeListCount = 1;
            mci.pMutableDescriptorTypeLists = &ml;
            VkDescriptorSetLayoutCreateInfo lci{};
            lci.sType =
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            lci.pNext = &mci;
            lci.bindingCount = 1;
            lci.pBindings = &mb;
            VkDescriptorSetLayout bad_layout = VK_NULL_HANDLE;
            EXPECT(vkCreateDescriptorSetLayout(nofeat, &lci, nullptr,
                                               &bad_layout) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad_layout == VK_NULL_HANDLE,
                   "extension-only device still rejects mutable layout when "
                   "feature is off");
            VkDescriptorPoolSize mps{VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1};
            VkDescriptorPoolCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pci.maxSets = 1;
            pci.poolSizeCount = 1;
            pci.pPoolSizes = &mps;
            VkDescriptorPool bad_pool = VK_NULL_HANDLE;
            EXPECT(vkCreateDescriptorPool(nofeat, &pci, nullptr,
                                          &bad_pool) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad_pool == VK_NULL_HANDLE,
                   "extension-only device rejects mutable pool size when "
                   "feature is off");
            vkDestroyDevice(nofeat, nullptr);
        }
    }
    // VK_EXT_depth_bias_control feature/extension gating and dependency
    // metadata: each feature requires the extension, boolean values are
    // validated, and direct/nested pNext chains both work.
    {
        VkPhysicalDeviceDepthBiasControlFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT;
        f.depthBiasControl = VK_TRUE;
        f.leastRepresentableValueForceUnormRepresentation = VK_TRUE;
        f.floatRepresentation = VK_TRUE;
        f.depthBiasExact = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f;
        VkDeviceCreateInfo probe = dci;
        probe.pNext = &f2;
        probe.enabledExtensionCount = 0;
        probe.ppEnabledExtensionNames = nullptr;
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "depth bias control features require the extension");
        if (bad) vkDestroyDevice(bad, nullptr);
        const char* dbc_ext[] = {"VK_EXT_depth_bias_control"};
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = dbc_ext;
        // Boolean validation for every field.
        f.depthBiasControl = static_cast<VkBool32>(2);
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "non-boolean depthBiasControl refused");
        if (bad) vkDestroyDevice(bad, nullptr);
        f.depthBiasControl = VK_TRUE;
        f.leastRepresentableValueForceUnormRepresentation =
            static_cast<VkBool32>(2);
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "non-boolean force-unorm feature refused");
        if (bad) vkDestroyDevice(bad, nullptr);
        f.leastRepresentableValueForceUnormRepresentation = VK_TRUE;
        f.floatRepresentation = static_cast<VkBool32>(2);
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "non-boolean floatRepresentation feature refused");
        if (bad) vkDestroyDevice(bad, nullptr);
        f.floatRepresentation = VK_TRUE;
        f.depthBiasExact = static_cast<VkBool32>(2);
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "non-boolean depthBiasExact feature refused");
        if (bad) vkDestroyDevice(bad, nullptr);
        f.depthBiasExact = VK_TRUE;
        // Nested VkPhysicalDeviceFeatures2 chain.
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                   bad != VK_NULL_HANDLE,
               "depth bias control full feature nested chain created");
        if (bad) {
            EXPECT(vkGetDeviceProcAddr(bad, "vkCmdSetDepthBias2EXT") !=
                       nullptr,
                   "vkCmdSetDepthBias2EXT resolves with extension enabled");
            vkDestroyDevice(bad, nullptr);
        }
        // Direct VkDepthBiasControlFeaturesEXT pNext chain.
        f.pNext = nullptr;
        VkDeviceCreateInfo direct = dci;
        direct.pNext = &f;
        direct.enabledExtensionCount = 1;
        direct.ppEnabledExtensionNames = dbc_ext;
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &direct, nullptr, &bad) == VK_SUCCESS &&
                   bad != VK_NULL_HANDLE,
               "depth bias control full feature direct chain created");
        if (bad) {
            EXPECT(vkGetDeviceProcAddr(bad, "vkCmdSetDepthBias2EXT") !=
                       nullptr,
                   "vkCmdSetDepthBias2EXT resolves on direct chain device");
            vkDestroyDevice(bad, nullptr);
        }
        // Extension only (all features false) still creates a device.
        f.depthBiasControl = VK_FALSE;
        f.leastRepresentableValueForceUnormRepresentation = VK_FALSE;
        f.floatRepresentation = VK_FALSE;
        f.depthBiasExact = VK_FALSE;
        bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                   bad != VK_NULL_HANDLE,
               "VK_EXT_depth_bias_control extension without features created");
        if (bad) vkDestroyDevice(bad, nullptr);
    }

    // VK_KHR_shader_atomic_int64 / core 1.2 64-bit atomic feature gating:
    // the enabled device accepts the real atomic64 shader pipeline, while a
    // device without the feature rejects it before pipeline creation.
    {
        const std::vector<uint32_t> spv = read_spv("atomic64.spv");
        EXPECT(!spv.empty(), "atomic64.spv available for ICD gating test");
        VkPipeline p_ok = VK_NULL_HANDLE;
        const VkResult okr = create_atomic_compute_pipeline(dev, spv, &p_ok);
        EXPECT(okr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "64-bit atomic pipeline accepted when feature enabled");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        VkDevice no_atomic = VK_NULL_HANDLE;
        VkDeviceCreateInfo dneg = dci;
        dneg.pNext = nullptr;
        dneg.enabledExtensionCount = 0;
        dneg.ppEnabledExtensionNames = nullptr;
        EXPECT(vkCreateDevice(phys, &dneg, nullptr, &no_atomic) == VK_SUCCESS,
               "device without 64-bit atomic feature created");
        if (no_atomic) {
            VkPipeline p_bad = VK_NULL_HANDLE;
            const VkResult badr =
                create_atomic_compute_pipeline(no_atomic, spv, &p_bad);
            EXPECT(badr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "64-bit atomic pipeline rejected without enabled feature");
            vkDestroyDevice(no_atomic, nullptr);
        }
    }

    // VK_EXT_shader_atomic_float / float2 feature gating: the enabled
    // device accepts both scalar float32 kernels; devices missing the
    // extension, all features, or individual min/max/add features reject the
    // matching pipeline loudly.
    {
        const std::vector<uint32_t> fb = read_spv("atomic_float_buffer.spv");
        const std::vector<uint32_t> full = read_spv("atomic_float.spv");
        EXPECT(!fb.empty() && !full.empty(),
               "atomic_float SPIR-V modules available for gating tests");
        VkPipeline p_ok = VK_NULL_HANDLE;
        VkResult rr = create_atomic_compute_pipeline(dev, fb, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "float32 buffer atomic pipeline accepted with features");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);
        p_ok = VK_NULL_HANDLE;
        rr = create_typed_compute_pipeline(
            dev, full,
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
            &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "float32 buffer/shared/image atomic pipeline accepted");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        // No atomic-float extensions/features enabled -> loud rejection.
        VkDevice no_fa = VK_NULL_HANDLE;
        VkDeviceCreateInfo dneg = dci;
        dneg.pNext = nullptr;
        dneg.enabledExtensionCount = 0;
        dneg.ppEnabledExtensionNames = nullptr;
        EXPECT(vkCreateDevice(phys, &dneg, nullptr, &no_fa) == VK_SUCCESS,
               "device without float atomic features created");
        if (no_fa) {
            VkPipeline bad = VK_NULL_HANDLE;
            const VkResult br =
                create_atomic_compute_pipeline(no_fa, fb, &bad);
            EXPECT(br == VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "float32 buffer atomic pipeline rejected without features");
            vkDestroyDevice(no_fa, nullptr);
        }

        // Only buffer add/minmax/atomics enabled: the full shader also uses
        // shared and image atomics and must reject on the missing features.
        VkDevice partial = VK_NULL_HANDLE;
        VkDeviceCreateInfo dpart = dci;
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT pfa{};
        pfa.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
        pfa.shaderBufferFloat32Atomics = VK_TRUE;
        pfa.shaderBufferFloat32AtomicAdd = VK_TRUE;
        VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT pfa2{};
        pfa2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
        pfa2.shaderBufferFloat32AtomicMinMax = VK_TRUE;
        pfa.pNext = &pfa2;
        dpart.pNext = &pfa;
        const char* part_ext[] = {"VK_EXT_shader_atomic_float",
                                  "VK_EXT_shader_atomic_float2"};
        dpart.enabledExtensionCount = 2;
        dpart.ppEnabledExtensionNames = part_ext;
        EXPECT(vkCreateDevice(phys, &dpart, nullptr, &partial) == VK_SUCCESS,
               "partially-enabled float atomic device created");
        if (partial) {
            VkPipeline okbuf = VK_NULL_HANDLE;
            const VkResult obr =
                create_atomic_compute_pipeline(partial, fb, &okbuf);
            EXPECT(obr == VK_SUCCESS && okbuf != VK_NULL_HANDLE,
                   "buffer-only float atomic pipeline accepted when enabled");
            if (okbuf) vkDestroyPipeline(partial, okbuf, nullptr);
            VkPipeline bad = VK_NULL_HANDLE;
            const VkResult br = create_typed_compute_pipeline(
                partial, full,
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                &bad);
            EXPECT(br == VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "shared/image float atomic shader rejected without "
                   "shared/image features");
            vkDestroyDevice(partial, nullptr);
        }

        // Feature bits requested without enabling the extension are refused.
        VkDevice bad_ext = VK_NULL_HANDLE;
        VkDeviceCreateInfo dnoext = dci;
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT efa{};
        efa.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
        efa.shaderBufferFloat32Atomics = VK_TRUE;
        dnoext.pNext = &efa;
        dnoext.enabledExtensionCount = 0;
        dnoext.ppEnabledExtensionNames = nullptr;
        EXPECT(vkCreateDevice(phys, &dnoext, nullptr, &bad_ext) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "float32 atomic feature without extension refused");
        if (bad_ext) vkDestroyDevice(bad_ext, nullptr);

        // float2 alone fails the extension dependency on atomic_float.
        const char* only_f2[] = {"VK_EXT_shader_atomic_float2"};
        VkDevice d_f2 = VK_NULL_HANDLE;
        VkDeviceCreateInfo df2 = dci;
        df2.pNext = nullptr;
        df2.enabledExtensionCount = 1;
        df2.ppEnabledExtensionNames = only_f2;
        EXPECT(vkCreateDevice(phys, &df2, nullptr, &d_f2) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "VK_EXT_shader_atomic_float2 alone refused without float");
        if (d_f2) vkDestroyDevice(d_f2, nullptr);

        // Unsupported float64/sparse feature bits fail loudly.
        VkDevice d_f64 = VK_NULL_HANDLE;
        VkDeviceCreateInfo df64 = dci;
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT nfa{};
        nfa.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
        nfa.shaderBufferFloat64AtomicAdd = VK_TRUE;
        df64.pNext = &nfa;
        df64.enabledExtensionCount = 1;
        const char* float_ext[] = {"VK_EXT_shader_atomic_float"};
        df64.ppEnabledExtensionNames = float_ext;
        EXPECT(vkCreateDevice(phys, &df64, nullptr, &d_f64) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "unsupported float64 atomic feature bit refused");
        if (d_f64) vkDestroyDevice(d_f64, nullptr);
    }

    // VK_KHR_shader_subgroup_rotate feature gating: the enabled device
    // accepts the basic and clustered kernels; devices missing the rotate or
    // clustered feature reject the matching pipelines loudly.
    {
        const std::vector<uint32_t> basic =
            read_spv("subgroup_rotate_basic.spv");
        const std::vector<uint32_t> clustered =
            read_spv("subgroup_rotate_cluster_basic.spv");
        const std::vector<uint32_t> comprehensive =
            read_spv("subgroup_rotate.spv");
        EXPECT(!basic.empty() && !clustered.empty() && !comprehensive.empty(),
               "subgroup rotate SPIR-V modules available");
        VkPipeline p_ok = VK_NULL_HANDLE;
        VkResult rr = create_atomic_compute_pipeline(dev, basic, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "basic subgroup rotate pipeline accepted");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);
        p_ok = VK_NULL_HANDLE;
        rr = create_atomic_compute_pipeline(dev, clustered, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "clustered subgroup rotate pipeline accepted");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);
        p_ok = VK_NULL_HANDLE;
        rr = create_atomic_compute_pipeline(dev, comprehensive, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "comprehensive rotate pipeline accepted with all features");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        const char* rotate_ext[] = {"VK_KHR_shader_subgroup_rotate"};
        VkDevice no_rotate = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_no = dci;
        d_no.pNext = nullptr;
        d_no.enabledExtensionCount = 1;
        d_no.ppEnabledExtensionNames = rotate_ext;
        EXPECT(vkCreateDevice(phys, &d_no, nullptr, &no_rotate) == VK_SUCCESS,
               "device with subgroup rotate extension but feature disabled "
               "created");
        if (no_rotate) {
            VkPipeline p_bad = VK_NULL_HANDLE;
            const VkResult badr = create_atomic_compute_pipeline(
                no_rotate, basic, &p_bad);
            EXPECT(badr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "subgroup rotate pipeline rejected without "
                   "shaderSubgroupRotate");
            vkDestroyDevice(no_rotate, nullptr);
        }

        VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR rot_only{};
        rot_only.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR;
        rot_only.shaderSubgroupRotate = VK_TRUE;
        VkPhysicalDeviceFeatures2 rot_f2{};
        rot_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        rot_f2.pNext = &rot_only;
        VkDeviceCreateInfo d_cl = dci;
        d_cl.pNext = &rot_f2;
        d_cl.enabledExtensionCount = 1;
        d_cl.ppEnabledExtensionNames = rotate_ext;
        VkDevice no_clustered = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &d_cl, nullptr, &no_clustered) ==
                   VK_SUCCESS,
               "subgroup rotate without clustered feature created");
        if (no_clustered) {
            VkPipeline p_basic = VK_NULL_HANDLE;
            const VkResult okr = create_atomic_compute_pipeline(
                no_clustered, basic, &p_basic);
            EXPECT(okr == VK_SUCCESS && p_basic != VK_NULL_HANDLE,
                   "basic rotate accepted without clustered feature");
            if (p_basic)
                vkDestroyPipeline(no_clustered, p_basic, nullptr);
            VkPipeline p_bad = VK_NULL_HANDLE;
            const VkResult badr = create_atomic_compute_pipeline(
                no_clustered, clustered, &p_bad);
            EXPECT(badr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "clustered rotate rejected without "
                   "shaderSubgroupRotateClustered");
            vkDestroyDevice(no_clustered, nullptr);
        }

        // Requesting the feature without enabling the extension fails
        // device creation.
        rot_only.shaderSubgroupRotateClustered = VK_TRUE;
        VkDeviceCreateInfo d_bad = dci;
        d_bad.pNext = &rot_f2;
        d_bad.enabledExtensionCount = 0;
        d_bad.ppEnabledExtensionNames = nullptr;
        VkDevice bad_dev = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &d_bad, nullptr, &bad_dev) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "shaderSubgroupRotate feature requires the extension");
        if (bad_dev) vkDestroyDevice(bad_dev, nullptr);
    }

    // VK_KHR_workgroup_memory_explicit_layout feature/extension gating:
    // base+scalar features truthful, 8/16-bit bits false and refused,
    // direct/nested boolean validation, extension-only devices and pipeline
    // feature gating for explicit Workgroup Blocks and scalar alignment.
    {
        const std::vector<uint8_t> base_blob =
            aurora_spirv13_test::workgroup_explicit_layout_module();
        std::vector<uint32_t> base_spv(base_blob.size() / sizeof(uint32_t));
        std::memcpy(base_spv.data(), base_blob.data(), base_blob.size());
        VkPipeline p_ok = VK_NULL_HANDLE;
        VkResult rr = create_typed_compute_pipeline(
            dev, base_spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "explicit Workgroup Block pipeline accepted when features "
               "enabled");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        const std::vector<uint8_t> scalar_blob =
            aurora_spirv13_test::workgroup_explicit_layout_scalar_module();
        std::vector<uint32_t> scalar_spv(scalar_blob.size() / sizeof(uint32_t));
        std::memcpy(scalar_spv.data(), scalar_blob.data(), scalar_blob.size());
        VkPipeline p_scalar = VK_NULL_HANDLE;
        rr = create_typed_compute_pipeline(
            dev, scalar_spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_scalar);
        EXPECT(rr == VK_SUCCESS && p_scalar != VK_NULL_HANDLE,
               "scalar Workgroup Block pipeline accepted when feature enabled");
        if (p_scalar) vkDestroyPipeline(dev, p_scalar, nullptr);

        const std::vector<uint8_t> dec8_blob =
            aurora_spirv13_test::workgroup_explicit_layout_declaration_module(
                true, true, false, true);
        std::vector<uint32_t> dec8_spv(dec8_blob.size() / sizeof(uint32_t));
        std::memcpy(dec8_spv.data(), dec8_blob.data(), dec8_blob.size());
        VkPipeline p_8 = VK_NULL_HANDLE;
        rr = create_typed_compute_pipeline(
            dev, dec8_spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_8);
        EXPECT(rr == VK_ERROR_FEATURE_NOT_PRESENT && p_8 == VK_NULL_HANDLE,
               "8-bit Workgroup capability pipeline rejected (feature false)");

        const char* wg_ext[] = {"VK_KHR_workgroup_memory_explicit_layout"};
        VkDevice no_feature = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_no = dci;
        d_no.pNext = nullptr;
        d_no.enabledExtensionCount = 1;
        d_no.ppEnabledExtensionNames = wg_ext;
        EXPECT(vkCreateDevice(phys, &d_no, nullptr, &no_feature) ==
                   VK_SUCCESS,
               "workgroup explicit layout extension-only device created");
        if (no_feature) {
            VkPipeline p_bad = VK_NULL_HANDLE;
            const VkResult badr = create_typed_compute_pipeline(
                no_feature, base_spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_bad);
            EXPECT(badr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "explicit Workgroup Block pipeline rejected without "
                   "workgroupMemoryExplicitLayout");
            const std::vector<uint8_t> ext_only_blob =
                aurora_spirv13_test::
                    workgroup_explicit_layout_declaration_module(
                        false, false, false, true);
            std::vector<uint32_t> ext_only_spv(
                ext_only_blob.size() / sizeof(uint32_t));
            std::memcpy(ext_only_spv.data(), ext_only_blob.data(),
                        ext_only_blob.size());
            VkPipeline p_ext_only = VK_NULL_HANDLE;
            const VkResult er = create_typed_compute_pipeline(
                no_feature, ext_only_spv,
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_ext_only);
            EXPECT(er == VK_SUCCESS && p_ext_only != VK_NULL_HANDLE,
                   "extension-only workgroup module pipeline does not require "
                   "workgroupMemoryExplicitLayout");
            if (p_ext_only)
                vkDestroyPipeline(no_feature, p_ext_only, nullptr);
            vkDestroyDevice(no_feature, nullptr);
        }

        // Scalar layout feature gating: extension+base without scalar accepts
        // base Blocks but refuses scalar-aligned Blocks with
        // VK_ERROR_FEATURE_NOT_PRESENT.
        {
            VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR bf{};
            bf.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
            bf.workgroupMemoryExplicitLayout = VK_TRUE;
            VkDevice base_dev = VK_NULL_HANDLE;
            VkDeviceCreateInfo d_base = dci;
            d_base.pNext = &bf;
            d_base.enabledExtensionCount = 1;
            d_base.ppEnabledExtensionNames = wg_ext;
            EXPECT(vkCreateDevice(phys, &d_base, nullptr, &base_dev) ==
                       VK_SUCCESS &&
                       base_dev != VK_NULL_HANDLE,
                   "workgroup explicit layout base-only device created");
            if (base_dev) {
                VkPipeline p_b = VK_NULL_HANDLE;
                EXPECT(create_typed_compute_pipeline(
                           base_dev, base_spv,
                           {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_b) ==
                           VK_SUCCESS &&
                           p_b != VK_NULL_HANDLE,
                       "base-compatible Block accepted without scalar feature");
                if (p_b) vkDestroyPipeline(base_dev, p_b, nullptr);
                VkPipeline p_s = VK_NULL_HANDLE;
                EXPECT(create_typed_compute_pipeline(
                           base_dev, scalar_spv,
                           {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_s) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                           p_s == VK_NULL_HANDLE,
                       "scalar Workgroup Block rejected without scalar "
                       "feature at pipeline creation");
                vkDestroyDevice(base_dev, nullptr);
            }
        }

        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
        f.workgroupMemoryExplicitLayout = VK_TRUE;
        f.workgroupMemoryExplicitLayoutScalarBlockLayout = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested workgroup explicit layout features "
                            "require the extension"
                          : "direct workgroup explicit layout features "
                            "require the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = wg_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested workgroup explicit layout device created"
                          : "direct workgroup explicit layout device created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.workgroupMemoryExplicitLayoutScalarBlockLayout =
            static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = wg_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean workgroup explicit layout "
                            "feature refused"
                          : "direct non-boolean workgroup explicit layout "
                            "feature refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.workgroupMemoryExplicitLayoutScalarBlockLayout = VK_FALSE;
        f.workgroupMemoryExplicitLayout8BitAccess = VK_TRUE;
        {
            VkDevice bad = VK_NULL_HANDLE;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = wg_ext;
            probe.pNext = &f;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "workgroup explicit layout 8BitAccess request refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.workgroupMemoryExplicitLayout8BitAccess = VK_FALSE;
        f.workgroupMemoryExplicitLayout16BitAccess = VK_TRUE;
        {
            VkDevice bad = VK_NULL_HANDLE;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = wg_ext;
            probe.pNext = &f;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "workgroup explicit layout 16BitAccess request refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = wg_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_KHR_workgroup_memory_explicit_layout extension-only device "
               "created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);

        // Dependency metadata: properties2 or Vulkan 1.1.  A 1.0 instance
        // with neither cannot enable the extension.
        VkApplicationInfo a10{};
        a10.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        a10.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo iici{};
        iici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        iici.pApplicationInfo = &a10;
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10));
        if (i10) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10, &pn, &p10));
            VkDeviceCreateInfo d10 = dci;
            d10.pNext = nullptr;
            d10.enabledExtensionCount = 1;
            d10.ppEnabledExtensionNames = wg_ext;
            VkDevice bad_wg = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(p10, &d10, nullptr, &bad_wg) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad_wg == VK_NULL_HANDLE,
                   "1.0 workgroup explicit layout extension requires "
                   "properties2 or Vulkan 1.1");
            if (bad_wg) vkDestroyDevice(bad_wg, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
    }

    // VK_KHR_shader_expect_assume feature/extension gating: device creation
    // validates the boolean and requires the extension, direct and nested
    // VkPhysicalDeviceFeatures2 chains behave identically, extension-only
    // devices are valid, and pipelines declaring ExpectAssumeKHR require the
    // enabled shaderExpectAssume feature while extension-only modules do not.
    {
        const std::vector<uint8_t> blob =
            aurora_spirv13_test::shader_expect_assume_module(true, true,
                                                             true);
        std::vector<uint32_t> spv(blob.size() / sizeof(uint32_t));
        std::memcpy(spv.data(), blob.data(), blob.size());
        EXPECT(!spv.empty(),
               "shader expect/assume SPIR-V module available");
        VkPipeline p_ok = VK_NULL_HANDLE;
        VkResult rr = create_typed_compute_pipeline(
            dev, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "ExpectAssumeKHR pipeline accepted when feature enabled");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        const char* ea_ext[] = {"VK_KHR_shader_expect_assume"};
        VkDevice no_feature = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_no = dci;
        d_no.pNext = nullptr;
        d_no.enabledExtensionCount = 1;
        d_no.ppEnabledExtensionNames = ea_ext;
        EXPECT(vkCreateDevice(phys, &d_no, nullptr, &no_feature) ==
                   VK_SUCCESS,
               "shader-expect-assume extension-only device created");
        if (no_feature) {
            VkPipeline p_bad = VK_NULL_HANDLE;
            const VkResult badr = create_typed_compute_pipeline(
                no_feature, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_bad);
            EXPECT(badr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "ExpectAssumeKHR pipeline rejected without "
                   "shaderExpectAssume");
            const std::vector<uint8_t> ext_blob =
                aurora_spirv13_test::shader_expect_assume_module(
                    false, false, true);
            std::vector<uint32_t> ext_spv(ext_blob.size() / sizeof(uint32_t));
            std::memcpy(ext_spv.data(), ext_blob.data(), ext_blob.size());
            VkPipeline p_ext_only = VK_NULL_HANDLE;
            const VkResult er = create_typed_compute_pipeline(
                no_feature, ext_spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_ext_only);
            EXPECT(er == VK_SUCCESS && p_ext_only != VK_NULL_HANDLE,
                   "extension-only SPIR-V module pipeline does not require "
                   "shaderExpectAssume");
            if (p_ext_only)
                vkDestroyPipeline(no_feature, p_ext_only, nullptr);
            vkDestroyDevice(no_feature, nullptr);
        }

        VkPhysicalDeviceShaderExpectAssumeFeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
        f.shaderExpectAssume = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested shaderExpectAssume feature requires the "
                            "extension"
                          : "direct shaderExpectAssume feature requires the "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = ea_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+shaderExpectAssume device created"
                          : "direct extension+shaderExpectAssume device created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.shaderExpectAssume = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = ea_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean shaderExpectAssume refused"
                          : "direct non-boolean shaderExpectAssume refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = ea_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_KHR_shader_expect_assume extension-only device created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);

        // Dependency metadata: VK_KHR_get_physical_device_properties2 or
        // Vulkan 1.1.  A 1.0 instance with neither cannot enable it.
        VkApplicationInfo a10{};
        a10.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        a10.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo iici{};
        iici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        iici.pApplicationInfo = &a10;
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10));
        if (i10) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10, &pn, &p10));
            VkDeviceCreateInfo d10 = dci;
            d10.pNext = nullptr;
            d10.enabledExtensionCount = 1;
            d10.ppEnabledExtensionNames = ea_ext;
            VkDevice bad_ea = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(p10, &d10, nullptr, &bad_ea) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad_ea == VK_NULL_HANDLE,
                   "1.0 expect-assume extension requires properties2 or "
                   "Vulkan 1.1");
            if (bad_ea) vkDestroyDevice(bad_ea, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
    }

    // VK_KHR_shader_relaxed_extended_instruction feature/extension gating:
    // device creation validates the boolean and requires the extension;
    // direct and nested VkPhysicalDeviceFeatures2 chains behave identically;
    // extension-only devices are valid; pipelines using
    // OpExtInstWithForwardRefsKHR require the enabled feature while
    // extension-only modules do not, and a device without the extension
    // rejects a shader that declares it.
    {
        const std::vector<uint8_t> blob =
            aurora_spirv13_test::shader_relaxed_extended_instruction_module();
        std::vector<uint32_t> spv(blob.size() / sizeof(uint32_t));
        std::memcpy(spv.data(), blob.data(), blob.size());
        EXPECT(!spv.empty(), "relaxed extended-instruction SPIR-V available");
        VkPipeline p_ok = VK_NULL_HANDLE;
        VkResult rr = create_typed_compute_pipeline(
            dev, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "relaxed non-semantic pipeline accepted when feature enabled");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        const std::vector<uint8_t> ext_only_blob =
            aurora_spirv13_test::shader_relaxed_extended_instruction_module(
                false, true, true);
        std::vector<uint32_t> ext_only_spv(
            ext_only_blob.size() / sizeof(uint32_t));
        std::memcpy(ext_only_spv.data(), ext_only_blob.data(),
                    ext_only_blob.size());

        const char* relaxed_ext[] = {
            "VK_KHR_shader_relaxed_extended_instruction"};
        VkDevice no_feature = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_no = dci;
        d_no.pNext = nullptr;
        d_no.enabledExtensionCount = 1;
        d_no.ppEnabledExtensionNames = relaxed_ext;
        EXPECT(vkCreateDevice(phys, &d_no, nullptr, &no_feature) ==
                   VK_SUCCESS,
               "relaxed extended-instruction extension-only device created");
        if (no_feature) {
            VkPipeline p_bad = VK_NULL_HANDLE;
            const VkResult badr = create_typed_compute_pipeline(
                no_feature, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_bad);
            EXPECT(badr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "OpExtInstWithForwardRefsKHR pipeline rejected without "
                   "shaderRelaxedExtendedInstruction");
            VkPipeline p_ext_only = VK_NULL_HANDLE;
            const VkResult er = create_typed_compute_pipeline(
                no_feature, ext_only_spv,
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_ext_only);
            EXPECT(er == VK_SUCCESS && p_ext_only != VK_NULL_HANDLE,
                   "extension-only SPIR-V module pipeline does not require "
                   "shaderRelaxedExtendedInstruction");
            if (p_ext_only)
                vkDestroyPipeline(no_feature, p_ext_only, nullptr);
            vkDestroyDevice(no_feature, nullptr);
        }

        VkDevice plain = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_plain = dci;
        d_plain.pNext = nullptr;
        d_plain.enabledExtensionCount = 0;
        d_plain.ppEnabledExtensionNames = nullptr;
        EXPECT(vkCreateDevice(phys, &d_plain, nullptr, &plain) ==
                       VK_SUCCESS &&
                   plain != VK_NULL_HANDLE,
               "plain device created for relaxed gating");
        if (plain) {
            VkPipeline p_noext = VK_NULL_HANDLE;
            const VkResult nr = create_typed_compute_pipeline(
                plain, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_noext);
            EXPECT(nr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_noext == VK_NULL_HANDLE,
                   "shader declaring SPV_KHR_relaxed_extended_instruction "
                   "requires the Vulkan extension enabled");
            vkDestroyDevice(plain, nullptr);
        }

        VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR;
        f.shaderRelaxedExtendedInstruction = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested shaderRelaxedExtendedInstruction feature "
                            "requires the extension"
                          : "direct shaderRelaxedExtendedInstruction feature "
                            "requires the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = relaxed_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+shaderRelaxedExtendedInstruction "
                            "device created"
                          : "direct extension+shaderRelaxedExtendedInstruction "
                            "device created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.shaderRelaxedExtendedInstruction = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = relaxed_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean "
                            "shaderRelaxedExtendedInstruction refused"
                          : "direct non-boolean "
                            "shaderRelaxedExtendedInstruction refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        if (!spv.empty()) {
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = relaxed_ext;
            probe.pNext = nullptr;
            VkDevice ext_dev = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_dev) ==
                           VK_SUCCESS &&
                       ext_dev != VK_NULL_HANDLE,
                   "VK_KHR_shader_relaxed_extended_instruction extension-only "
                   "device created");
            if (ext_dev) vkDestroyDevice(ext_dev, nullptr);
        }
    }

    // VK_EXT_shader_replicated_composites feature/extension gating: device
    // creation validates the boolean and requires the extension; direct and
    // nested VkPhysicalDeviceFeatures2 chains behave identically; extension-
    // only devices are valid; pipelines declaring the capability require the
    // enabled feature while extension-only modules require only the extension,
    // and a device without the extension rejects a shader that declares it.
    {
        auto to_spv = [](const std::vector<uint8_t>& blob) {
            std::vector<uint32_t> spv(blob.size() / sizeof(uint32_t));
            if (!blob.empty())
                std::memcpy(spv.data(), blob.data(), blob.size());
            return spv;
        };
        const std::vector<uint32_t> spv = to_spv(
            aurora_spirv13_test::shader_replicated_composites_module(
                true, true, true));
        EXPECT(!spv.empty(),
               "replicated-composites SPIR-V module available");
        VkPipeline p_ok = VK_NULL_HANDLE;
        VkResult rr = create_typed_compute_pipeline(
            dev, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "replicated-composites pipeline accepted when feature enabled");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        const std::vector<uint32_t> ext_only_spv = to_spv(
            aurora_spirv13_test::shader_replicated_composites_module(
                false, false, true));
        const std::vector<uint32_t> cap_only_spv = to_spv(
            aurora_spirv13_test::shader_replicated_composites_module(
                false, true, true));
        const std::vector<uint32_t> base_spv = to_spv(
            aurora_spirv13_test::shader_replicated_composites_module(
                false, false, false));
        {
            VkPipeline p_ext_only = VK_NULL_HANDLE;
            const VkResult er = create_typed_compute_pipeline(
                dev, ext_only_spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_ext_only);
            EXPECT(er == VK_SUCCESS && p_ext_only != VK_NULL_HANDLE,
                   "extension-only replicated-composites module accepted "
                   "without feature on feature-enabled device");
            if (p_ext_only)
                vkDestroyPipeline(dev, p_ext_only, nullptr);
        }

        const char* rep_ext[] = {
            "VK_EXT_shader_replicated_composites"};
        VkDevice no_feature = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_no = dci;
        d_no.pNext = nullptr;
        d_no.enabledExtensionCount = 1;
        d_no.ppEnabledExtensionNames = rep_ext;
        EXPECT(vkCreateDevice(phys, &d_no, nullptr, &no_feature) ==
                   VK_SUCCESS,
               "replicated-composites extension-only device created");
        if (no_feature) {
            VkPipeline p_bad = VK_NULL_HANDLE;
            const VkResult badr = create_typed_compute_pipeline(
                no_feature, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_bad);
            EXPECT(badr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "ReplicatedCompositesEXT pipeline rejected without "
                   "shaderReplicatedComposites");
            VkPipeline p_cap_only = VK_NULL_HANDLE;
            const VkResult cr = create_typed_compute_pipeline(
                no_feature, cap_only_spv,
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_cap_only);
            EXPECT(cr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_cap_only == VK_NULL_HANDLE,
                   "ReplicatedCompositesEXT capability-only pipeline rejected "
                   "without shaderReplicatedComposites");
            VkPipeline p_ext_only = VK_NULL_HANDLE;
            const VkResult er = create_typed_compute_pipeline(
                no_feature, ext_only_spv,
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_ext_only);
            EXPECT(er == VK_SUCCESS && p_ext_only != VK_NULL_HANDLE,
                   "extension-only SPIR-V module pipeline does not require "
                   "shaderReplicatedComposites");
            if (p_ext_only)
                vkDestroyPipeline(no_feature, p_ext_only, nullptr);
            vkDestroyDevice(no_feature, nullptr);
        }

        VkDevice plain = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_plain = dci;
        d_plain.pNext = nullptr;
        d_plain.enabledExtensionCount = 0;
        d_plain.ppEnabledExtensionNames = nullptr;
        EXPECT(vkCreateDevice(phys, &d_plain, nullptr, &plain) ==
                       VK_SUCCESS &&
                   plain != VK_NULL_HANDLE,
               "plain device created for replicated-composites gating");
        if (plain) {
            VkPipeline p_noext = VK_NULL_HANDLE;
            const VkResult nr = create_typed_compute_pipeline(
                plain, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_noext);
            EXPECT(nr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_noext == VK_NULL_HANDLE,
                   "shader declaring SPV_EXT_replicated_composites requires "
                   "the Vulkan extension enabled");
            VkPipeline p_extdecl = VK_NULL_HANDLE;
            const VkResult er = create_typed_compute_pipeline(
                plain, ext_only_spv,
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_extdecl);
            EXPECT(er == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_extdecl == VK_NULL_HANDLE,
                   "extension-declaration-only module still requires the "
                   "Vulkan extension enabled");
            VkPipeline p_base = VK_NULL_HANDLE;
            const VkResult br = create_typed_compute_pipeline(
                plain, base_spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_base);
            EXPECT(br == VK_SUCCESS && p_base != VK_NULL_HANDLE,
                   "ordinary-composite baseline pipeline accepted without "
                   "the extension");
            if (p_base) vkDestroyPipeline(plain, p_base, nullptr);
            vkDestroyDevice(plain, nullptr);
        }

        VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
        f.shaderReplicatedComposites = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested shaderReplicatedComposites feature "
                            "requires the extension"
                          : "direct shaderReplicatedComposites feature "
                            "requires the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = rep_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+shaderReplicatedComposites "
                            "device created"
                          : "direct extension+shaderReplicatedComposites "
                            "device created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.shaderReplicatedComposites = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = rep_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean shaderReplicatedComposites "
                            "refused"
                          : "direct non-boolean shaderReplicatedComposites "
                            "refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        {
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = rep_ext;
            probe.pNext = nullptr;
            VkDevice ext_dev = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_dev) ==
                           VK_SUCCESS &&
                       ext_dev != VK_NULL_HANDLE,
                   "VK_EXT_shader_replicated_composites extension-only "
                   "device created");
            if (ext_dev) vkDestroyDevice(ext_dev, nullptr);
        }
    }

    // VK_KHR_shader_float_controls2 metadata, dependencies, direct/nested
    // feature gating, extension-only devices, and pipeline feature gating.
    {
        const std::vector<uint8_t> full_blob =
            aurora_spirv13_test::shader_float_controls2_module();
        const std::vector<uint8_t> ext_blob =
            aurora_spirv13_test::shader_float_controls2_module(
                false, true, false, false);
        std::vector<uint32_t> full_spv(full_blob.size() / sizeof(uint32_t));
        std::memcpy(full_spv.data(), full_blob.data(), full_blob.size());
        std::vector<uint32_t> ext_spv(ext_blob.size() / sizeof(uint32_t));
        std::memcpy(ext_spv.data(), ext_blob.data(), ext_blob.size());
        VkPipeline p_ok = VK_NULL_HANDLE;
        VkResult rr = create_typed_compute_pipeline(
            dev, full_spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "float-controls2 pipeline accepted when feature enabled");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        const char* fc2_ext[] = {"VK_KHR_shader_float_controls",
                                 "VK_KHR_shader_float_controls2"};
        VkDevice no_feature = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_no = dci;
        d_no.pNext = nullptr;
        d_no.enabledExtensionCount = 2;
        d_no.ppEnabledExtensionNames = fc2_ext;
        EXPECT(vkCreateDevice(phys, &d_no, nullptr, &no_feature) ==
                   VK_SUCCESS,
               "float-controls2 extension-only device created");
        if (no_feature) {
            VkPipeline p_bad = VK_NULL_HANDLE;
            const VkResult badr = create_typed_compute_pipeline(
                no_feature, full_spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_bad);
            EXPECT(badr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "FloatControls2 module pipeline rejected without "
                   "shaderFloatControls2");
            VkPipeline p_ext = VK_NULL_HANDLE;
            const VkResult er = create_typed_compute_pipeline(
                no_feature, ext_spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_ext);
            EXPECT(er == VK_SUCCESS && p_ext != VK_NULL_HANDLE,
                   "extension-only SPIR-V float-controls2 module accepted "
                   "without shaderFloatControls2");
            if (p_ext) vkDestroyPipeline(no_feature, p_ext, nullptr);
            vkDestroyDevice(no_feature, nullptr);
        }

        VkDevice plain = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_plain = dci;
        d_plain.pNext = nullptr;
        d_plain.enabledExtensionCount = 0;
        d_plain.ppEnabledExtensionNames = nullptr;
        EXPECT(vkCreateDevice(phys, &d_plain, nullptr, &plain) ==
                       VK_SUCCESS &&
                   plain != VK_NULL_HANDLE,
               "plain device created for float-controls2 gating");
        if (plain) {
            VkPipeline p_noext = VK_NULL_HANDLE;
            const VkResult nr = create_typed_compute_pipeline(
                plain, full_spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_noext);
            EXPECT(nr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_noext == VK_NULL_HANDLE,
                   "shader declaring SPV_KHR_float_controls2 requires "
                   "VK_KHR_shader_float_controls2 enabled");
            vkDestroyDevice(plain, nullptr);
        }

        // Dependency: VK_KHR_shader_float_controls2 requires
        // VK_KHR_shader_float_controls (and Vulkan 1.1).
        {
            const char* only_fc2[] = {"VK_KHR_shader_float_controls2"};
            VkDevice bad = VK_NULL_HANDLE;
            VkDeviceCreateInfo probe = dci;
            probe.pNext = nullptr;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = only_fc2;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   "float-controls2 extension requires "
                   "VK_KHR_shader_float_controls");
            if (bad) vkDestroyDevice(bad, nullptr);
        }

        VkPhysicalDeviceShaderFloatControls2FeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
        f.shaderFloatControls2 = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested shaderFloatControls2 feature requires "
                            "the extension"
                          : "direct shaderFloatControls2 feature requires "
                            "the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 2;
            probe.ppEnabledExtensionNames = fc2_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+shaderFloatControls2 device "
                            "created"
                          : "direct extension+shaderFloatControls2 device "
                            "created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.shaderFloatControls2 = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 2;
            probe.ppEnabledExtensionNames = fc2_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean shaderFloatControls2 refused"
                          : "direct non-boolean shaderFloatControls2 refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        // Vulkan 1.0 instance cannot enable the extension (Vulkan 1.1 dep).
        VkApplicationInfo a10{};
        a10.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        a10.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo iici{};
        iici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        iici.pApplicationInfo = &a10;
        const char* props2[] = {"VK_KHR_get_physical_device_properties2"};
        iici.enabledExtensionCount = 1;
        iici.ppEnabledExtensionNames = props2;
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10));
        if (i10) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10, &pn, &p10));
            VkDeviceCreateInfo d10 = dci;
            d10.pNext = nullptr;
            d10.enabledExtensionCount = 2;
            d10.ppEnabledExtensionNames = fc2_ext;
            VkDevice bad_fc2 = VK_NULL_HANDLE;
            const VkResult dr =
                vkCreateDevice(p10, &d10, nullptr, &bad_fc2);
            EXPECT((dr == VK_ERROR_FEATURE_NOT_PRESENT ||
                    dr == VK_ERROR_EXTENSION_NOT_PRESENT) &&
                       bad_fc2 == VK_NULL_HANDLE,
                   "float-controls2 extension requires Vulkan 1.1");
            if (bad_fc2) vkDestroyDevice(bad_fc2, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
    }

    // VK_KHR_shader_subgroup_uniform_control_flow feature gating: device
    // creation validates the boolean and requires the extension; pipelines
    // using SubgroupUniformControlFlowKHR require the enabled feature.
    {
        const std::vector<uint8_t> blob =
            aurora_spirv13_test::subgroup_uniform_control_flow_module();
        std::vector<uint32_t> spv(blob.size() / sizeof(uint32_t));
        std::memcpy(spv.data(), blob.data(), blob.size());
        EXPECT(!spv.empty(),
               "subgroup uniform control flow SPIR-V module available");
        VkPipeline p_ok = VK_NULL_HANDLE;
        VkResult rr = create_typed_compute_pipeline(
            dev, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "SubgroupUniformControlFlowKHR pipeline accepted when "
               "feature enabled");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        const char* ucf_ext[] = {
            "VK_KHR_shader_subgroup_uniform_control_flow"};
        VkDevice no_feature = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_no = dci;
        d_no.pNext = nullptr;
        d_no.enabledExtensionCount = 1;
        d_no.ppEnabledExtensionNames = ucf_ext;
        EXPECT(vkCreateDevice(phys, &d_no, nullptr, &no_feature) ==
                   VK_SUCCESS,
               "uniform-control-flow extension-only device created");
        if (no_feature) {
            VkPipeline p_bad = VK_NULL_HANDLE;
            const VkResult badr = create_typed_compute_pipeline(
                no_feature, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_bad);
            EXPECT(badr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "SubgroupUniformControlFlowKHR pipeline rejected without "
                   "shaderSubgroupUniformControlFlow");
            vkDestroyDevice(no_feature, nullptr);
        }

        VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR;
        f.shaderSubgroupUniformControlFlow = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested shaderSubgroupUniformControlFlow feature "
                            "requires the extension"
                          : "direct shaderSubgroupUniformControlFlow feature "
                            "requires the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = ucf_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+shaderSubgroupUniformControlFlow "
                            "device created"
                          : "direct extension+shaderSubgroupUniformControlFlow "
                            "device created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.shaderSubgroupUniformControlFlow = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = ucf_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean shaderSubgroupUniformControlFlow "
                            "refused"
                          : "direct non-boolean shaderSubgroupUniformControlFlow "
                            "refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = ucf_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_KHR_shader_subgroup_uniform_control_flow extension-only "
               "device created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);

        // Dependency metadata: the extension requires Vulkan 1.1 (not only
        // VK_KHR_get_physical_device_properties2), so a 1.0 instance cannot
        // enable it even with properties2 enabled.
        VkApplicationInfo a10{};
        a10.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        a10.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo iici{};
        iici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        iici.pApplicationInfo = &a10;
        const char* props2[] = {"VK_KHR_get_physical_device_properties2"};
        iici.enabledExtensionCount = 1;
        iici.ppEnabledExtensionNames = props2;
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10));
        if (i10) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10, &pn, &p10));
            VkDeviceCreateInfo d10 = dci;
            d10.pNext = nullptr;
            d10.enabledExtensionCount = 1;
            d10.ppEnabledExtensionNames = ucf_ext;
            VkDevice d = VK_NULL_HANDLE;
            const VkResult dr = vkCreateDevice(p10, &d10, nullptr, &d);
            EXPECT((dr == VK_ERROR_FEATURE_NOT_PRESENT ||
                    dr == VK_ERROR_EXTENSION_NOT_PRESENT) &&
                       d == VK_NULL_HANDLE,
                   "uniform-control-flow extension requires Vulkan 1.1");
            if (d) vkDestroyDevice(d, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
    }

    // VK_KHR_shader_maximal_reconvergence feature gating: device creation
    // validates the boolean and requires the extension; pipelines using
    // MaximallyReconvergesKHR require the enabled feature.
    {
        const std::vector<uint8_t> blob =
            aurora_spirv13_test::maximal_reconvergence_module();
        std::vector<uint32_t> spv(blob.size() / sizeof(uint32_t));
        std::memcpy(spv.data(), blob.data(), blob.size());
        EXPECT(!spv.empty(),
               "maximal reconvergence SPIR-V module available");
        VkPipeline p_ok = VK_NULL_HANDLE;
        VkResult rr = create_typed_compute_pipeline(
            dev, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "MaximallyReconvergesKHR pipeline accepted when feature "
               "enabled");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        const char* max_ext[] = {
            "VK_KHR_shader_maximal_reconvergence"};
        VkDevice no_feature = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_no = dci;
        d_no.pNext = nullptr;
        d_no.enabledExtensionCount = 1;
        d_no.ppEnabledExtensionNames = max_ext;
        EXPECT(vkCreateDevice(phys, &d_no, nullptr, &no_feature) ==
                   VK_SUCCESS,
               "maximal-reconvergence extension-only device created");
        if (no_feature) {
            VkPipeline p_bad = VK_NULL_HANDLE;
            const VkResult badr = create_typed_compute_pipeline(
                no_feature, spv, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                &p_bad);
            EXPECT(badr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "MaximallyReconvergesKHR pipeline rejected without "
                   "shaderMaximalReconvergence");
            vkDestroyDevice(no_feature, nullptr);
        }

        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
        f.shaderMaximalReconvergence = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested shaderMaximalReconvergence feature "
                            "requires the extension"
                          : "direct shaderMaximalReconvergence feature "
                            "requires the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = max_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) == VK_SUCCESS &&
                       bad != VK_NULL_HANDLE,
                   nested ? "nested extension+shaderMaximalReconvergence "
                            "device created"
                          : "direct extension+shaderMaximalReconvergence "
                            "device created");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.shaderMaximalReconvergence = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = max_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean shaderMaximalReconvergence "
                            "refused"
                          : "direct non-boolean shaderMaximalReconvergence "
                            "refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = max_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_KHR_shader_maximal_reconvergence extension-only device "
               "created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);

        // Dependency metadata: requires Vulkan 1.1 (not only properties2).
        VkApplicationInfo a10{};
        a10.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        a10.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo iici{};
        iici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        iici.pApplicationInfo = &a10;
        const char* props2[] = {"VK_KHR_get_physical_device_properties2"};
        iici.enabledExtensionCount = 1;
        iici.ppEnabledExtensionNames = props2;
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10));
        if (i10) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10, &pn, &p10));
            VkDeviceCreateInfo d10 = dci;
            d10.pNext = nullptr;
            d10.enabledExtensionCount = 1;
            d10.ppEnabledExtensionNames = max_ext;
            VkDevice d = VK_NULL_HANDLE;
            const VkResult dr = vkCreateDevice(p10, &d10, nullptr, &d);
            EXPECT((dr == VK_ERROR_FEATURE_NOT_PRESENT ||
                    dr == VK_ERROR_EXTENSION_NOT_PRESENT) &&
                       d == VK_NULL_HANDLE,
                   "maximal-reconvergence extension requires Vulkan 1.1");
            if (d) vkDestroyDevice(d, nullptr);
            vkDestroyInstance(i10, nullptr);
        }
    }

    // Core shaderImageGatherExtended feature gating: the enabled device
    // accepts basic gather/ConstOffset and extended Offset/ConstOffsets; a
    // device without the feature rejects the extended gather module loudly
    // while basic gather/ConstOffset still obeys SPIR-V feature rules.
    {
        const std::vector<uint32_t> basic =
            read_spv("image_gather_basic.spv");
        const std::vector<uint32_t> gather = read_spv("image_gather.spv");
        const std::vector<uint32_t> cube =
            read_spv("image_gather_cube.spv");
        const std::vector<uint32_t> cube_arr =
            read_spv("image_gather_cube_array.spv");
        EXPECT(!basic.empty() && !gather.empty() && !cube.empty() &&
                   !cube_arr.empty(),
               "image gather SPIR-V modules available");
        VkPipeline p_ok = VK_NULL_HANDLE;
        VkResult rr =
            create_gather_compute_pipeline(dev, basic, false, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "basic gather/ConstOffset pipeline accepted with feature");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);
        p_ok = VK_NULL_HANDLE;
        rr = create_gather_compute_pipeline(dev, gather, true, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "extended gather Offset/ConstOffsets pipeline accepted with "
               "feature");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);
        p_ok = VK_NULL_HANDLE;
        rr = create_gather_compute_pipeline(dev, cube, true, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "cube gather pipeline accepted");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);
        p_ok = VK_NULL_HANDLE;
        rr = create_gather_compute_pipeline(dev, cube_arr, true, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "cube-array gather pipeline accepted");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        VkDevice no_feature = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_no = dci;
        d_no.pNext = nullptr;
        d_no.enabledExtensionCount = 0;
        d_no.ppEnabledExtensionNames = nullptr;
        EXPECT(vkCreateDevice(phys, &d_no, nullptr, &no_feature) ==
                   VK_SUCCESS,
               "device with shaderImageGatherExtended disabled created");
        if (no_feature) {
            VkPipeline p_basic = VK_NULL_HANDLE;
            rr = create_gather_compute_pipeline(no_feature, basic, false,
                                                &p_basic);
            EXPECT(rr == VK_SUCCESS && p_basic != VK_NULL_HANDLE,
                   "basic gather/ConstOffset accepted without "
                   "shaderImageGatherExtended");
            if (p_basic) vkDestroyPipeline(no_feature, p_basic, nullptr);
            VkPipeline p_cube = VK_NULL_HANDLE;
            rr = create_gather_compute_pipeline(no_feature, cube, true,
                                                &p_cube);
            EXPECT(rr == VK_SUCCESS && p_cube != VK_NULL_HANDLE,
                   "cube gather accepted without shaderImageGatherExtended");
            if (p_cube) vkDestroyPipeline(no_feature, p_cube, nullptr);
            VkPipeline p_cube_arr = VK_NULL_HANDLE;
            rr = create_gather_compute_pipeline(no_feature, cube_arr, true,
                                                &p_cube_arr);
            EXPECT(rr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_cube_arr == VK_NULL_HANDLE,
                   "cube-array pipeline rejected without imageCubeArray");
            VkPipeline p_bad = VK_NULL_HANDLE;
            rr = create_gather_compute_pipeline(no_feature, gather, true,
                                                &p_bad);
            EXPECT(rr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "extended gather pipeline rejected without "
                   "shaderImageGatherExtended");
            vkDestroyDevice(no_feature, nullptr);
        }

        // Legacy VkDeviceCreateInfo::pEnabledFeatures path accepts the
        // advertised feature bit and enables extended gather.
        VkPhysicalDeviceFeatures legacy{};
        legacy.shaderImageGatherExtended = VK_TRUE;
        legacy.imageCubeArray = VK_TRUE;
        VkDeviceCreateInfo d_legacy = dci;
        d_legacy.pNext = nullptr;
        d_legacy.pEnabledFeatures = &legacy;
        d_legacy.enabledExtensionCount = 0;
        d_legacy.ppEnabledExtensionNames = nullptr;
        VkDevice legacy_dev = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &d_legacy, nullptr, &legacy_dev) ==
                   VK_SUCCESS,
               "legacy pEnabledFeatures shaderImageGatherExtended accepted");
        if (legacy_dev) {
            VkPipeline p_legacy = VK_NULL_HANDLE;
            rr = create_gather_compute_pipeline(legacy_dev, gather, true,
                                                &p_legacy);
            EXPECT(rr == VK_SUCCESS && p_legacy != VK_NULL_HANDLE,
                   "extended gather accepted with legacy feature enable");
            if (p_legacy) vkDestroyPipeline(legacy_dev, p_legacy, nullptr);
            VkPipeline p_legacy_ca = VK_NULL_HANDLE;
            rr = create_gather_compute_pipeline(legacy_dev, cube_arr, true,
                                                &p_legacy_ca);
            EXPECT(rr == VK_SUCCESS && p_legacy_ca != VK_NULL_HANDLE,
                   "cube-array gather accepted with legacy imageCubeArray");
            if (p_legacy_ca)
                vkDestroyPipeline(legacy_dev, p_legacy_ca, nullptr);
            vkDestroyDevice(legacy_dev, nullptr);
        }
    }

    // Core shaderResourceMinLod feature gating: the enabled device accepts a
    // compute shader using the SPIR-V MinLod image operand; a device without
    // the feature rejects it loudly.
    {
        const std::vector<uint32_t> minlod =
            read_spv("image_minlod.spv");
        EXPECT(!minlod.empty(), "image minlod SPIR-V module available");
        VkPipeline p_ok = VK_NULL_HANDLE;
        VkResult rr =
            create_gather_compute_pipeline(dev, minlod, false, &p_ok);
        EXPECT(rr == VK_SUCCESS && p_ok != VK_NULL_HANDLE,
               "MinLod compute pipeline accepted with shaderResourceMinLod");
        if (p_ok) vkDestroyPipeline(dev, p_ok, nullptr);

        VkDevice no_feature = VK_NULL_HANDLE;
        VkDeviceCreateInfo d_no = dci;
        d_no.pNext = nullptr;
        d_no.enabledExtensionCount = 0;
        d_no.ppEnabledExtensionNames = nullptr;
        EXPECT(vkCreateDevice(phys, &d_no, nullptr, &no_feature) ==
                   VK_SUCCESS,
               "device with shaderResourceMinLod disabled created");
        if (no_feature) {
            VkPipeline p_bad = VK_NULL_HANDLE;
            rr = create_gather_compute_pipeline(no_feature, minlod, false,
                                                &p_bad);
            EXPECT(rr == VK_ERROR_FEATURE_NOT_PRESENT &&
                       p_bad == VK_NULL_HANDLE,
                   "MinLod pipeline rejected without shaderResourceMinLod");
            vkDestroyDevice(no_feature, nullptr);
        }

        VkPhysicalDeviceFeatures legacy{};
        legacy.shaderResourceMinLod = VK_TRUE;
        VkDeviceCreateInfo d_legacy = dci;
        d_legacy.pNext = nullptr;
        d_legacy.pEnabledFeatures = &legacy;
        d_legacy.enabledExtensionCount = 0;
        d_legacy.ppEnabledExtensionNames = nullptr;
        VkDevice legacy_dev = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &d_legacy, nullptr, &legacy_dev) ==
                   VK_SUCCESS,
               "legacy pEnabledFeatures shaderResourceMinLod accepted");
        if (legacy_dev) {
            VkPipeline p_legacy = VK_NULL_HANDLE;
            rr = create_gather_compute_pipeline(legacy_dev, minlod, false,
                                                &p_legacy);
            EXPECT(rr == VK_SUCCESS && p_legacy != VK_NULL_HANDLE,
                   "MinLod accepted with legacy feature enable");
            if (p_legacy)
                vkDestroyPipeline(legacy_dev, p_legacy, nullptr);
            vkDestroyDevice(legacy_dev, nullptr);
        }
    }

    // VK_EXT_pipeline_creation_feedback has no feature struct and no
    // dependencies.  On Vulkan 1.3 the pNext structure is core; below 1.3 it
    // requires the enabled extension, which is accepted on a 1.0 instance
    // without dependencies.  Feedback reports VALID plus measured durations.
    {
        const std::vector<uint32_t> spv = minimal_compute_spirv();
        const uint64_t kUnset = ~uint64_t{0};
        auto run = [&](VkDevice d, bool with_feedback,
                       VkResult* result) -> VkPipeline {
            VkPipelineCreationFeedback fb{};
            VkPipelineCreationFeedback sfb{};
            fb.flags = 0xFFFFFFFFu;
            fb.duration = kUnset;
            sfb.flags = 0xFFFFFFFFu;
            sfb.duration = kUnset;
            VkPipeline p = VK_NULL_HANDLE;
            *result = create_feedback_compute_pipeline(
                d, spv, with_feedback, &fb, &sfb, &p);
            if (with_feedback && *result == VK_SUCCESS) {
                EXPECT(fb.flags ==
                               VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                           fb.duration != kUnset &&
                           sfb.flags ==
                               VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT &&
                           sfb.duration != kUnset,
                       "feedback pNext reports VALID measured durations");
            }
            return p;
        };
        VkResult r = VK_SUCCESS;
        VkPipeline p = run(dev, true, &r);
        EXPECT(r == VK_SUCCESS && p != VK_NULL_HANDLE,
               "extension-enabled device accepts feedback pNext");
        if (p) vkDestroyPipeline(dev, p, nullptr);

        VkApplicationInfo a10{};
        a10.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        a10.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo iici{};
        iici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        iici.pApplicationInfo = &a10;
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10));
        if (i10) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10, &pn, &p10));
            VkDeviceCreateInfo noext = dci;
            noext.pNext = nullptr;
            noext.enabledExtensionCount = 0;
            noext.ppEnabledExtensionNames = nullptr;
            VkDevice d10 = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDevice(p10, &noext, nullptr, &d10));
            if (d10) {
                VkResult rr = VK_SUCCESS;
                VkPipeline bad = run(d10, true, &rr);
                EXPECT(rr == VK_ERROR_FEATURE_NOT_PRESENT &&
                           bad == VK_NULL_HANDLE,
                       "below Vulkan 1.3 feedback pNext requires "
                       "VK_EXT_pipeline_creation_feedback");
                if (bad) vkDestroyPipeline(d10, bad, nullptr);
                rr = VK_SUCCESS;
                VkPipeline okp = run(d10, false, &rr);
                EXPECT(rr == VK_SUCCESS && okp != VK_NULL_HANDLE,
                       "1.0 compute pipeline without feedback pNext succeeds");
                if (okp) vkDestroyPipeline(d10, okp, nullptr);
                vkDestroyDevice(d10, nullptr);
            }
            const char* fb_ext[] = {"VK_EXT_pipeline_creation_feedback"};
            VkDeviceCreateInfo withext = dci;
            withext.pNext = nullptr;
            withext.enabledExtensionCount = 1;
            withext.ppEnabledExtensionNames = fb_ext;
            VkDevice d10ext = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(p10, &withext, nullptr, &d10ext) ==
                           VK_SUCCESS &&
                       d10ext != VK_NULL_HANDLE,
                   "1.0 extension-only no-dependency feedback device created");
            if (d10ext) {
                VkResult rr = VK_SUCCESS;
                VkPipeline p1 = run(d10ext, true, &rr);
                EXPECT(rr == VK_SUCCESS && p1 != VK_NULL_HANDLE,
                       "1.0 extension device accepts feedback pNext");
                if (p1) vkDestroyPipeline(d10ext, p1, nullptr);
                vkDestroyDevice(d10ext, nullptr);
            }
            vkDestroyInstance(i10, nullptr);
        }
    }

    // VK_EXT_load_store_op_none has no feature struct and no extension
    // dependencies.  STORE_OP_NONE is core Vulkan 1.3; LOAD_OP_NONE_EXT is
    // gated on the enabled extension below Vulkan 1.4.  An extension-only
    // Vulkan 1.0 device accepts both.
    {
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
        EXPECT(rp_result(dev, VK_ATTACHMENT_LOAD_OP_NONE_EXT,
                         VK_ATTACHMENT_STORE_OP_NONE_EXT) == VK_SUCCESS,
               "extension-enabled 1.3 device accepts load/store NONE_EXT");
        VkDeviceCreateInfo dno = dci;
        dno.pNext = nullptr;
        dno.pEnabledFeatures = nullptr;
        dno.enabledExtensionCount = 0;
        dno.ppEnabledExtensionNames = nullptr;
        VkDevice no_ext = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDevice(phys, &dno, nullptr, &no_ext));
        if (no_ext) {
            EXPECT(rp_result(no_ext, VK_ATTACHMENT_LOAD_OP_NONE_EXT,
                             VK_ATTACHMENT_STORE_OP_STORE) != VK_SUCCESS,
                   "Vulkan 1.3 without extension rejects loadOp NONE_EXT");
            EXPECT(rp_result(no_ext, VK_ATTACHMENT_LOAD_OP_LOAD,
                             VK_ATTACHMENT_STORE_OP_NONE_EXT) == VK_SUCCESS,
                   "Vulkan 1.3 core accepts STORE_OP_NONE without extension");
            vkDestroyDevice(no_ext, nullptr);
        }
        VkApplicationInfo a10{};
        a10.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        a10.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo iici{};
        iici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        iici.pApplicationInfo = &a10;
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&iici, nullptr, &i10));
        if (i10) {
            uint32_t pn = 1;
            VkPhysicalDevice p10 = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(i10, &pn, &p10));
            const char* lsn_ext[] = {"VK_EXT_load_store_op_none"};
            VkDeviceCreateInfo dext = dci;
            dext.pNext = nullptr;
            dext.pEnabledFeatures = nullptr;
            dext.enabledExtensionCount = 1;
            dext.ppEnabledExtensionNames = lsn_ext;
            VkDevice d10ext = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDevice(p10, &dext, nullptr, &d10ext));
            if (d10ext) {
                EXPECT(rp_result(d10ext, VK_ATTACHMENT_LOAD_OP_NONE_EXT,
                                 VK_ATTACHMENT_STORE_OP_NONE_EXT) ==
                           VK_SUCCESS,
                       "1.0 extension-only device accepts load/store NONE_EXT");
                vkDestroyDevice(d10ext, nullptr);
            }
            VkDeviceCreateInfo dno1 = dci;
            dno1.pNext = nullptr;
            dno1.pEnabledFeatures = nullptr;
            dno1.enabledExtensionCount = 0;
            dno1.ppEnabledExtensionNames = nullptr;
            VkDevice d10no = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDevice(p10, &dno1, nullptr, &d10no));
            if (d10no) {
                EXPECT(rp_result(d10no, VK_ATTACHMENT_LOAD_OP_LOAD,
                                 VK_ATTACHMENT_STORE_OP_NONE_EXT) !=
                           VK_SUCCESS,
                       "1.0 without extension rejects storeOp NONE_EXT");
                vkDestroyDevice(d10no, nullptr);
            }
            vkDestroyInstance(i10, nullptr);
        }
    }

    // VK_EXT_separate_stencil_usage: no feature struct and no dependency;
    // core Vulkan 1.2 accepts VkImageStencilUsageCreateInfo without the
    // extension, while 1.0/1.1 require the enabled extension.
    {
        auto make_ii = [](VkImageStencilUsageCreateInfo* su,
                          VkImageUsageFlags usage) {
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.pNext = su;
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
            return ii;
        };
        VkImageStencilUsageCreateInfo su{};
        su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
        su.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        su.stencilUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImageCreateInfo core_ii = make_ii(
            &su, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        VkImage core_img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(dev, &core_ii, nullptr, &core_img) ==
                       VK_SUCCESS &&
                   core_img != VK_NULL_HANDLE,
               "1.3 core accepts separate stencil usage without extension");
        if (core_img) vkDestroyImage(dev, core_img, nullptr);
        for (uint32_t api : {VK_API_VERSION_1_0, VK_API_VERSION_1_1}) {
            VkApplicationInfo a{};
            a.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
            a.apiVersion = api;
            VkInstanceCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
            ici.pApplicationInfo = &a;
            VkInstance inst = VK_NULL_HANDLE;
            VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
            if (!inst) continue;
            uint32_t pn = 1;
            VkPhysicalDevice pd = VK_NULL_HANDLE;
            VK_CHECK(vkEnumeratePhysicalDevices(inst, &pn, &pd));
            uint32_t en = 0;
            vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, nullptr);
            std::vector<VkExtensionProperties> pexts(en);
            if (en)
                vkEnumerateDeviceExtensionProperties(pd, nullptr, &en,
                                                     pexts.data());
            bool psep = false;
            for (const auto& e : pexts)
                if (std::strcmp(e.extensionName,
                                "VK_EXT_separate_stencil_usage") == 0)
                    psep = e.specVersion == 1;
            EXPECT(psep,
                   "pre-1.2 profile advertises separate stencil usage spec 1");
            float p = 1.0f;
            VkDeviceQueueCreateInfo q{};
            q.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            q.queueFamilyIndex = 0;
            q.queueCount = 1;
            q.pQueuePriorities = &p;
            VkDeviceCreateInfo d{};
            d.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            d.queueCreateInfoCount = 1;
            d.pQueueCreateInfos = &q;
            VkDevice dno = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDevice(pd, &d, nullptr, &dno));
            VkImage img = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(dno, &core_ii, nullptr, &img) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       img == VK_NULL_HANDLE,
                   "pre-1.2 image stencilUsage requires extension");
            if (img) vkDestroyImage(dno, img, nullptr);
            vkDestroyDevice(dno, nullptr);
            const char* ext[] = {"VK_EXT_separate_stencil_usage"};
            d.enabledExtensionCount = 1;
            d.ppEnabledExtensionNames = ext;
            VkDevice dext = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDevice(pd, &d, nullptr, &dext));
            img = VK_NULL_HANDLE;
            EXPECT(vkCreateImage(dext, &core_ii, nullptr, &img) ==
                           VK_SUCCESS &&
                       img != VK_NULL_HANDLE,
                   "pre-1.2 extension-enabled image stencilUsage accepted");
            if (img) vkDestroyImage(dext, img, nullptr);
            vkDestroyDevice(dext, nullptr);
            vkDestroyInstance(inst, nullptr);
        }
    }

    // VK_KHR_line_rasterization / VK_EXT_line_rasterization metadata,
    // truthful feature/property reporting, extension aliases, device gating
    // and command resolution/validation.
    {
        uint32_t ext_n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_n,
                                                      nullptr));
        std::vector<VkExtensionProperties> line_exts(ext_n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(
            phys, nullptr, &ext_n, line_exts.data()));
        uint32_t khr_count = 0, ext_count = 0;
        bool khr_v1 = false, ext_v1 = false;
        for (const VkExtensionProperties& e : line_exts) {
            if (std::strcmp(e.extensionName,
                            "VK_KHR_line_rasterization") == 0) {
                ++khr_count;
                khr_v1 = e.specVersion == 1;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_line_rasterization") == 0) {
                ++ext_count;
                ext_v1 = e.specVersion == 1;
            }
        }
        EXPECT(khr_count == 1 && khr_v1,
               "VK_KHR_line_rasterization advertised once at spec version 1");
        EXPECT(ext_count == 1 && ext_v1,
               "VK_EXT_line_rasterization alias advertised once at spec "
               "version 1");

        VkPhysicalDeviceLineRasterizationFeaturesKHR lf{};
        lf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 lf2{};
        lf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        lf2.pNext = &lf;
        vkGetPhysicalDeviceFeatures2(phys, &lf2);
        EXPECT(lf.rectangularLines == VK_TRUE,
               "line rectangularLines feature queried true");
        EXPECT(lf.bresenhamLines == VK_FALSE && lf.smoothLines == VK_FALSE &&
                   lf.stippledRectangularLines == VK_FALSE &&
                   lf.stippledBresenhamLines == VK_FALSE &&
                   lf.stippledSmoothLines == VK_FALSE,
               "unsupported line rasterization features reported false");
        VkPhysicalDeviceLineRasterizationFeaturesEXT lfe{};
        lfe.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 lf2e{};
        lf2e.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        lf2e.pNext = &lfe;
        vkGetPhysicalDeviceFeatures2(phys, &lf2e);
        EXPECT(lfe.rectangularLines == VK_TRUE &&
                   lfe.bresenhamLines == VK_FALSE &&
                   lfe.smoothLines == VK_FALSE &&
                   lfe.stippledRectangularLines == VK_FALSE &&
                   lfe.stippledBresenhamLines == VK_FALSE &&
                   lfe.stippledSmoothLines == VK_FALSE,
               "EXT line feature alias agrees with KHR");

        VkPhysicalDeviceLineRasterizationPropertiesKHR lp{};
        lp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 lp2{};
        lp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        lp2.pNext = &lp;
        vkGetPhysicalDeviceProperties2(phys, &lp2);
        EXPECT(lp.lineSubPixelPrecisionBits == 4,
               "lineSubPixelPrecisionBits reports 4 fractional bits");
        VkPhysicalDeviceLineRasterizationPropertiesEXT lpe{};
        lpe.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 lp2e{};
        lp2e.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        lp2e.pNext = &lpe;
        vkGetPhysicalDeviceProperties2(phys, &lp2e);
        EXPECT(lpe.lineSubPixelPrecisionBits == 4,
               "EXT line property alias reports 4 subpixel bits");

        const char* khrext[] = {"VK_KHR_line_rasterization"};
        const char* extext[] = {"VK_EXT_line_rasterization"};
        VkPhysicalDeviceLineRasterizationFeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
        f.rectangularLines = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested rectangularLines requires the line "
                            "extension"
                          : "direct rectangularLines requires the line "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            for (const char* ename : {"VK_KHR_line_rasterization",
                                      "VK_EXT_line_rasterization"}) {
                const char* one[] = {ename};
                probe.enabledExtensionCount = 1;
                probe.ppEnabledExtensionNames = one;
                VkDevice ok = VK_NULL_HANDLE;
                EXPECT(vkCreateDevice(phys, &probe, nullptr, &ok) ==
                               VK_SUCCESS &&
                           ok != VK_NULL_HANDLE,
                       nested ? "nested extension+rectangularLines device "
                                "created"
                              : "direct extension+rectangularLines device "
                                "created");
                if (ok) vkDestroyDevice(ok, nullptr);
            }
        }
        f.rectangularLines = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = khrext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean rectangularLines rejected"
                          : "direct non-boolean rectangularLines rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        auto reject_unsupported = [&](auto setter, const char* what) {
            VkPhysicalDeviceLineRasterizationFeaturesKHR uf{};
            uf.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR;
            setter(uf);
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = khrext;
            probe.pNext = &uf;
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   what);
            if (bad) vkDestroyDevice(bad, nullptr);
        };
        reject_unsupported([](VkPhysicalDeviceLineRasterizationFeaturesKHR& x) {
            x.bresenhamLines = VK_TRUE;
        }, "bresenhamLines request refused");
        reject_unsupported([](VkPhysicalDeviceLineRasterizationFeaturesKHR& x) {
            x.smoothLines = VK_TRUE;
        }, "smoothLines request refused");
        reject_unsupported([](VkPhysicalDeviceLineRasterizationFeaturesKHR& x) {
            x.stippledRectangularLines = VK_TRUE;
        }, "stippledRectangularLines request refused");
        reject_unsupported([](VkPhysicalDeviceLineRasterizationFeaturesKHR& x) {
            x.stippledBresenhamLines = VK_TRUE;
        }, "stippledBresenhamLines request refused");
        reject_unsupported([](VkPhysicalDeviceLineRasterizationFeaturesKHR& x) {
            x.stippledSmoothLines = VK_TRUE;
        }, "stippledSmoothLines request refused");

        VkDevice ext_only = VK_NULL_HANDLE;
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = khrext;
        probe.pNext = nullptr;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_KHR_line_rasterization extension-only device created");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(ext_only, "vkCmdSetLineStippleKHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(ext_only,
                                           "vkCmdSetLineStippleEXT") !=
                           nullptr,
                   "line stipple KHR/EXT commands resolve on KHR device");
            VkCommandPoolCreateInfo cpci{};
            cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            cpci.queueFamilyIndex = 0;
            VkCommandPool pool = VK_NULL_HANDLE;
            VK_CHECK(vkCreateCommandPool(ext_only, &cpci, nullptr, &pool));
            VkCommandBuffer cbuf = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cai{};
            cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cai.commandPool = pool;
            cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cai.commandBufferCount = 1;
            VK_CHECK(vkAllocateCommandBuffers(ext_only, &cai, &cbuf));
            VkCommandBufferBeginInfo cbi{};
            cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            EXPECT(vkBeginCommandBuffer(cbuf, &cbi) == VK_SUCCESS,
                   "line stipple command buffer begins");
            vkCmdSetLineStippleKHR(cbuf, 1, 0xFFFF);
            vkCmdSetLineStippleKHR(cbuf, 256, 0);
            vkCmdSetLineStippleEXT(cbuf, 1, 0xAAAA);
            vkCmdSetLineStippleKHR(cbuf, 0, 0xFFFF);    // rejected factor
            vkCmdSetLineStippleKHR(cbuf, 257, 0xFFFF);  // rejected factor
            vkCmdSetLineStippleEXT(cbuf, 0, 0);         // rejected factor
            EXPECT(vkEndCommandBuffer(cbuf) == VK_SUCCESS,
                   "line stipple command buffer ends");
            vkCmdSetLineStippleKHR(cbuf, 1, 0xFFFF);  // outside recording
            vkCmdSetLineStippleEXT(VK_NULL_HANDLE, 1, 0xFFFF);
            vkDestroyCommandPool(ext_only, pool, nullptr);
            vkDestroyDevice(ext_only, nullptr);
        }
        VkDevice ext_alias = VK_NULL_HANDLE;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = extext;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_alias) ==
                       VK_SUCCESS &&
                   ext_alias != VK_NULL_HANDLE,
               "VK_EXT_line_rasterization extension-only alias device created");
        if (ext_alias) {
            EXPECT(vkGetDeviceProcAddr(ext_alias, "vkCmdSetLineStippleKHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(ext_alias,
                                           "vkCmdSetLineStippleEXT") !=
                           nullptr,
                   "line stipple KHR/EXT commands resolve on EXT alias device");
            vkDestroyDevice(ext_alias, nullptr);
        }
        VkDeviceCreateInfo plain_dci = dci;
        plain_dci.enabledExtensionCount = 0;
        plain_dci.ppEnabledExtensionNames = nullptr;
        plain_dci.pNext = nullptr;
        VkDevice plain = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &plain_dci, nullptr, &plain) ==
                       VK_SUCCESS &&
                   plain != VK_NULL_HANDLE,
               "plain device creates for line command gating");
        if (plain) {
            EXPECT(vkGetDeviceProcAddr(plain, "vkCmdSetLineStippleKHR") ==
                           nullptr &&
                       vkGetDeviceProcAddr(plain, "vkCmdSetLineStippleEXT") ==
                           nullptr,
                   "line stipple commands do not resolve without the line "
                   "extension");
            vkDestroyDevice(plain, nullptr);
        }
    }

    // VK_KHR_global_priority / VK_EXT_global_priority_query /
    // VK_EXT_global_priority metadata, feature aliases, truthful queue-family
    // priority reporting, direct/nested gating and extension-only devices.
    {
        uint32_t ext_n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_n,
                                                      nullptr));
        std::vector<VkExtensionProperties> gp_exts(ext_n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(
            phys, nullptr, &ext_n, gp_exts.data()));
        uint32_t khr_n = 0, query_n = 0, ext_n_legacy = 0;
        bool khr_v1 = false, query_v1 = false, ext_v2 = false;
        for (const VkExtensionProperties& e : gp_exts) {
            if (std::strcmp(e.extensionName,
                            "VK_KHR_global_priority") == 0) {
                ++khr_n;
                khr_v1 = e.specVersion == 1;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_global_priority_query") == 0) {
                ++query_n;
                query_v1 = e.specVersion == 1;
            }
            if (std::strcmp(e.extensionName,
                            "VK_EXT_global_priority") == 0) {
                ++ext_n_legacy;
                ext_v2 = e.specVersion == 2;
            }
        }
        EXPECT(khr_n == 1 && khr_v1,
               "VK_KHR_global_priority advertised once at spec version 1");
        EXPECT(query_n == 1 && query_v1,
               "VK_EXT_global_priority_query advertised once at spec version 1");
        EXPECT(ext_n_legacy == 1 && ext_v2,
               "VK_EXT_global_priority advertised once at spec version 2");

        VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR gf{};
        gf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 gf2{};
        gf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        gf2.pNext = &gf;
        vkGetPhysicalDeviceFeatures2(phys, &gf2);
        EXPECT(gf.globalPriorityQuery == VK_TRUE,
               "globalPriorityQuery KHR feature queried true");
        VkPhysicalDeviceGlobalPriorityQueryFeaturesEXT gfe{};
        gfe.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 gf2e{};
        gf2e.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        gf2e.pNext = &gfe;
        vkGetPhysicalDeviceFeatures2(phys, &gf2e);
        EXPECT(gfe.globalPriorityQuery == VK_TRUE,
               "globalPriorityQuery EXT alias agrees with KHR");

        VkQueueFamilyGlobalPriorityPropertiesKHR qgp{};
        qgp.sType =
            VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR;
        VkQueueFamilyProperties2 qfp{};
        qfp.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
        qfp.pNext = &qgp;
        uint32_t qcount = 1;
        vkGetPhysicalDeviceQueueFamilyProperties2(phys, &qcount, &qfp);
        EXPECT(qcount == 1 && qfp.queueFamilyProperties.queueCount == 2 &&
                   qgp.sType ==
                       VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR &&
                   qfp.pNext == &qgp,
               "queue family properties2 preserves global priority chain");
        EXPECT(qgp.priorityCount == 1 &&
                   qgp.priorities[0] ==
                       VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR,
               "queue family reports only VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR");
        bool unused_zero = true;
        for (uint32_t i = 1; i < VK_MAX_GLOBAL_PRIORITY_SIZE_KHR; ++i)
            if (qgp.priorities[i] != 0) unused_zero = false;
        EXPECT(unused_zero,
               "unused VkQueueFamilyGlobalPriorityProperties slots zeroed");
        VkQueueFamilyGlobalPriorityPropertiesEXT qgpe{};
        qgpe.sType =
            VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_EXT;
        VkQueueFamilyProperties2 qfpe{};
        qfpe.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
        qfpe.pNext = &qgpe;
        uint32_t qcounte = 1;
        vkGetPhysicalDeviceQueueFamilyProperties2(phys, &qcounte, &qfpe);
        EXPECT(qgpe.priorityCount == 1 &&
                   qgpe.priorities[0] ==
                       VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_EXT,
               "EXT queue-family priority property alias agrees with KHR");

        const char* khr_ext[] = {"VK_KHR_global_priority"};
        const char* ext_global[] = {"VK_EXT_global_priority"};
        const char* ext_query[] = {"VK_EXT_global_priority",
                                   "VK_EXT_global_priority_query"};
        VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR qf{};
        qf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
        qf.globalPriorityQuery = VK_TRUE;
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 nf2{};
            nf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            nf2.pNext = &qf;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&nf2)
                                 : static_cast<void*>(&qf);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested globalPriorityQuery requires a global "
                            "priority extension"
                          : "direct globalPriorityQuery requires a global "
                            "priority extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            const char* only_ext[] = {"VK_EXT_global_priority"};
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = only_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested globalPriorityQuery requires query/KHR "
                            "extension"
                          : "direct globalPriorityQuery requires query/KHR "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            for (const auto& exts_pair :
                 {std::pair<const char* const*, uint32_t>{khr_ext, 1},
                  std::pair<const char* const*, uint32_t>{ext_query, 2}}) {
                probe.enabledExtensionCount = exts_pair.second;
                probe.ppEnabledExtensionNames = exts_pair.first;
                VkDevice ok = VK_NULL_HANDLE;
                EXPECT(vkCreateDevice(phys, &probe, nullptr, &ok) ==
                               VK_SUCCESS &&
                           ok != VK_NULL_HANDLE,
                       nested ? "nested globalPriorityQuery extension-only "
                                "device created"
                              : "direct globalPriorityQuery extension-only "
                                "device created");
                if (ok) vkDestroyDevice(ok, nullptr);
            }
        }
        VkPhysicalDeviceGlobalPriorityQueryFeaturesEXT qfe{};
        qfe.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_EXT;
        qfe.globalPriorityQuery = VK_TRUE;
        {
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 2;
            probe.ppEnabledExtensionNames = ext_query;
            probe.pNext = &qfe;
            VkDevice ok = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &ok) == VK_SUCCESS &&
                       ok != VK_NULL_HANDLE,
                   "EXT globalPriorityQuery alias accepted with EXT query + "
                   "legacy extensions");
            if (ok) vkDestroyDevice(ok, nullptr);
        }
        qf.globalPriorityQuery = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 nf2{};
            nf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            nf2.pNext = &qf;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = khr_ext;
            probe.pNext = nested ? static_cast<void*>(&nf2)
                                 : static_cast<void*>(&qf);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean globalPriorityQuery rejected"
                          : "direct non-boolean globalPriorityQuery rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }

        // Extension-only devices and queue create pNext aliases.
        for (const auto& exts_pair :
             {std::pair<const char* const*, uint32_t>{khr_ext, 1},
              std::pair<const char* const*, uint32_t>{ext_global, 1},
              std::pair<const char* const*, uint32_t>{ext_query, 2}}) {
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = exts_pair.second;
            probe.ppEnabledExtensionNames = exts_pair.first;
            probe.pNext = nullptr;
            VkDevice dev_gp = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &dev_gp) ==
                           VK_SUCCESS &&
                       dev_gp != VK_NULL_HANDLE,
                   "global priority extension-only device created");
            if (dev_gp) {
                VkDeviceQueueGlobalPriorityCreateInfoKHR qg{};
                qg.sType =
                    VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR;
                qg.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
                VkDeviceQueueCreateInfo qp = qci;
                qp.pNext = &qg;
                VkDeviceCreateInfo dq = probe;
                dq.queueCreateInfoCount = 1;
                dq.pQueueCreateInfos = &qp;
                VkDevice dev_q = VK_NULL_HANDLE;
                EXPECT(vkCreateDevice(phys, &dq, nullptr, &dev_q) ==
                               VK_SUCCESS &&
                           dev_q != VK_NULL_HANDLE,
                       "MEDIUM KHR queue priority accepted on extension-only "
                       "device");
                if (dev_q) vkDestroyDevice(dev_q, nullptr);
                qg.sType =
                    VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_EXT;
                qg.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_EXT;
                dev_q = VK_NULL_HANDLE;
                EXPECT(vkCreateDevice(phys, &dq, nullptr, &dev_q) ==
                               VK_SUCCESS &&
                           dev_q != VK_NULL_HANDLE,
                       "MEDIUM EXT alias queue priority accepted on "
                       "extension-only device");
                if (dev_q) vkDestroyDevice(dev_q, nullptr);
                vkDestroyDevice(dev_gp, nullptr);
            }
        }
    }

    // VK_EXT_astc_decode_mode metadata, truthful optional shared-exponent
    // feature reporting (false: E5B9G9R9 internal decode is not implemented on
    // either backend), direct/nested feature gating, boolean validation and
    // extension-only device creation.
    {
        VkPhysicalDeviceASTCDecodeFeaturesEXT af{};
        af.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT;
        af.decodeModeSharedExponent = VK_TRUE;  // query must overwrite
        VkPhysicalDeviceFeatures2 af2{};
        af2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        af2.pNext = &af;
        vkGetPhysicalDeviceFeatures2(phys, &af2);
        EXPECT(af.decodeModeSharedExponent == VK_FALSE,
               "VK_EXT_astc_decode_mode decodeModeSharedExponent reports "
               "false on both backends");
        const char* astc_ext[] = {"VK_EXT_astc_decode_mode"};
        af.decodeModeSharedExponent = VK_TRUE;
        for (bool nested : {false, true}) {
            af.decodeModeSharedExponent = VK_TRUE;
            VkPhysicalDeviceFeatures2 nf2{};
            nf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            nf2.pNext = &af;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&nf2)
                                 : static_cast<void*>(&af);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested unsupported decodeModeSharedExponent "
                            "rejected"
                          : "direct unsupported decodeModeSharedExponent "
                            "rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = astc_ext;
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested decodeModeSharedExponent true rejected "
                            "even with the extension"
                          : "direct decodeModeSharedExponent true rejected "
                            "even with the extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            af.decodeModeSharedExponent = static_cast<VkBool32>(2);
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean decodeModeSharedExponent "
                            "rejected"
                          : "direct non-boolean decodeModeSharedExponent "
                            "rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
            af.decodeModeSharedExponent = VK_FALSE;
            VkDevice ok = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &ok) == VK_SUCCESS &&
                       ok != VK_NULL_HANDLE,
                   nested ? "nested decodeModeSharedExponent false device "
                            "created"
                          : "direct decodeModeSharedExponent false device "
                            "created");
            if (ok) vkDestroyDevice(ok, nullptr);
        }
        af.decodeModeSharedExponent = VK_FALSE;
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = astc_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_EXT_astc_decode_mode extension-only device created");
        if (ext_only) vkDestroyDevice(ext_only, nullptr);
    }

    // VK_EXT_memory_priority metadata, feature query, direct/nested gating,
    // boolean validation, extension-only devices, and the honest absence of
    // VK_EXT_pageable_device_local_memory/vkSetDeviceMemoryPriorityEXT on a
    // single host-backed UMA heap with no OS pageable device-local memory.
    {
        uint32_t count = 0;
        uint32_t version = 0;
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      exts.data()));
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_memory_priority") == 0) {
                ++count;
                version = e.specVersion;
            }
        }
        EXPECT(count == 1 && version == 1,
               "VK_EXT_memory_priority advertised once at spec version 1");
        EXPECT(!has_extension(exts,
                              "VK_EXT_pageable_device_local_memory"),
               "VK_EXT_pageable_device_local_memory not advertised");
        VkPhysicalDeviceMemoryPriorityFeaturesEXT mpq{};
        mpq.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
        mpq.memoryPriority = VK_FALSE;
        VkPhysicalDeviceFeatures2 mpf2{};
        mpf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        mpf2.pNext = &mpq;
        vkGetPhysicalDeviceFeatures2(phys, &mpf2);
        EXPECT(mpq.memoryPriority == VK_TRUE,
               "memoryPriority feature queried true");
        VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pg{};
        pg.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT;
        pg.pageableDeviceLocalMemory = VK_TRUE;
        VkPhysicalDeviceFeatures2 pgf2{};
        pgf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        pgf2.pNext = &pg;
        vkGetPhysicalDeviceFeatures2(phys, &pgf2);
        EXPECT(pg.pageableDeviceLocalMemory == VK_FALSE,
               "pageableDeviceLocalMemory feature queried false");
        const char* mp_ext[] = {"VK_EXT_memory_priority"};
        VkPhysicalDeviceMemoryPriorityFeaturesEXT mp{};
        mp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
        for (bool nested : {false, true}) {
            mp.memoryPriority = VK_TRUE;
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = &mp;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&wrap)
                                 : static_cast<void*>(&mp);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested memoryPriority feature requires the "
                            "extension"
                          : "direct memoryPriority feature requires the "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = mp_ext;
            VkDevice ok = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &ok) == VK_SUCCESS &&
                       ok != VK_NULL_HANDLE,
                   nested ? "nested memoryPriority extension+feature device "
                            "created"
                          : "direct memoryPriority extension+feature device "
                            "created");
            if (ok) vkDestroyDevice(ok, nullptr);
            mp.memoryPriority = static_cast<VkBool32>(2);
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean memoryPriority rejected"
                          : "direct non-boolean memoryPriority rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = mp_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) ==
                       VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_EXT_memory_priority extension-only device created");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(
                       ext_only, "vkSetDeviceMemoryPriorityEXT") == nullptr,
                   "pageable command not resolved on memory-priority device");
            vkDestroyDevice(ext_only, nullptr);
        }
        const char* pg_ext[] = {"VK_EXT_pageable_device_local_memory"};
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = pg_ext;
        VkDevice pagedev = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &pagedev) ==
                       VK_ERROR_EXTENSION_NOT_PRESENT &&
                   pagedev == VK_NULL_HANDLE,
               "VK_EXT_pageable_device_local_memory enable refused");
        if (pagedev) vkDestroyDevice(pagedev, nullptr);
    }

    // VK_EXT_image_compression_control feature query, direct/nested feature
    // gating, boolean validation, extension-only device creation and command
    // resolution (EXT alias only; KHR maintenance5/core aliases stay hidden).
    {
        VkPhysicalDeviceImageCompressionControlFeaturesEXT icc{};
        icc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
        icc.imageCompressionControl = VK_FALSE;  // query must overwrite
        VkPhysicalDeviceFeatures2 iccf2{};
        iccf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        iccf2.pNext = &icc;
        vkGetPhysicalDeviceFeatures2(phys, &iccf2);
        EXPECT(icc.imageCompressionControl == VK_TRUE,
               "VK_EXT_image_compression_control imageCompressionControl "
               "reports true");
        const char* icc_ext[] = {"VK_EXT_image_compression_control"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 wrap{};
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            icc.imageCompressionControl = VK_TRUE;
            wrap.pNext = &icc;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&wrap)
                                 : static_cast<void*>(&icc);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested imageCompressionControl requires the "
                            "extension"
                          : "direct imageCompressionControl requires the "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = icc_ext;
            VkDevice ok = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &ok) == VK_SUCCESS &&
                       ok != VK_NULL_HANDLE,
                   nested ? "nested extension+imageCompressionControl device "
                            "created"
                          : "direct extension+imageCompressionControl device "
                            "created");
            if (ok) {
                EXPECT(vkGetDeviceProcAddr(
                           ok, "vkGetImageSubresourceLayout2EXT") != nullptr,
                       "vkGetImageSubresourceLayout2EXT resolves with the "
                       "extension enabled");
                EXPECT(vkGetDeviceProcAddr(
                           ok, "vkGetImageSubresourceLayout2KHR") == nullptr &&
                           vkGetDeviceProcAddr(
                               ok, "vkGetImageSubresourceLayout2") == nullptr,
                       "KHR maintenance5/core layout2 aliases stay hidden");
                vkDestroyDevice(ok, nullptr);
            }
            icc.imageCompressionControl = static_cast<VkBool32>(2);
            bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean imageCompressionControl "
                            "rejected"
                          : "direct non-boolean imageCompressionControl "
                            "rejected");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        icc.imageCompressionControl = VK_TRUE;
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = icc_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) ==
                       VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_EXT_image_compression_control extension-only device "
               "created");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(
                       ext_only, "vkGetImageSubresourceLayout2EXT") != nullptr,
                   "layout2 EXT command resolves on extension-only device");
            EXPECT(vkGetDeviceProcAddr(
                       ext_only, "vkGetImageSubresourceLayout2KHR") == nullptr,
                   "layout2 KHR alias does not resolve on extension-only "
                   "device");
            vkDestroyDevice(ext_only, nullptr);
        }
        VkDeviceCreateInfo no_ext = dci;
        no_ext.enabledExtensionCount = 0;
        no_ext.ppEnabledExtensionNames = nullptr;
        no_ext.pNext = nullptr;
        VkDevice plain = VK_NULL_HANDLE;
        if (vkCreateDevice(phys, &no_ext, nullptr, &plain) == VK_SUCCESS &&
            plain) {
            EXPECT(vkGetDeviceProcAddr(
                       plain, "vkGetImageSubresourceLayout2EXT") == nullptr,
                   "layout2 EXT command does not resolve without the "
                   "extension");
            vkDestroyDevice(plain, nullptr);
        }
    }

    // VK_KHR_map_memory2 metadata, no feature struct/dependencies, command
    // resolution through vkGetDeviceProcAddr, and extension-only device
    // creation even on a Vulkan 1.0 profile (verified in the profile10 child).
    {
        uint32_t count = 0;
        uint32_t version = 0;
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      exts.data()));
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, "VK_KHR_map_memory2") == 0) {
                ++count;
                version = e.specVersion;
            }
        }
        EXPECT(count == 1 && version == 1,
               "VK_KHR_map_memory2 advertised once at spec version 1");
        EXPECT(!has_extension(exts, "VK_EXT_map_memory_placed"),
               "VK_EXT_map_memory_placed not advertised");
        VkPhysicalDeviceMapMemoryPlacedFeaturesEXT placed_feat{};
        placed_feat.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT;
        placed_feat.memoryMapPlaced = VK_TRUE;
        placed_feat.memoryMapRangePlaced = VK_TRUE;
        placed_feat.memoryUnmapReserve = VK_TRUE;
        VkPhysicalDeviceFeatures2 placed_f2{};
        placed_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        placed_f2.pNext = &placed_feat;
        vkGetPhysicalDeviceFeatures2(phys, &placed_f2);
        EXPECT(placed_feat.memoryMapPlaced == VK_FALSE &&
                   placed_feat.memoryMapRangePlaced == VK_FALSE &&
                   placed_feat.memoryUnmapReserve == VK_FALSE,
               "map_memory_placed features report false (extension not "
               "advertised; VK_KHR_map_memory2 has no feature struct)");
        EXPECT(vkGetInstanceProcAddr(inst, "vkMapMemory2KHR") != nullptr &&
                   vkGetInstanceProcAddr(inst, "vkUnmapMemory2KHR") !=
                       nullptr,
               "map_memory2 commands resolve through vkGetInstanceProcAddr");
        const char* mm2_ext[] = {"VK_KHR_map_memory2"};
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = mm2_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) ==
                       VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_KHR_map_memory2 extension-only device created (no feature "
               "struct required)");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(ext_only, "vkMapMemory2KHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(ext_only,
                                           "vkUnmapMemory2KHR") != nullptr,
                   "VK_KHR_map_memory2 commands resolve when extension "
                   "enabled");
            vkDestroyDevice(ext_only, nullptr);
        }
        VkDevice plain = VK_NULL_HANDLE;
        VkDeviceCreateInfo plain_dci = dci;
        plain_dci.enabledExtensionCount = 0;
        plain_dci.ppEnabledExtensionNames = nullptr;
        plain_dci.pNext = nullptr;
        EXPECT(vkCreateDevice(phys, &plain_dci, nullptr, &plain) ==
                       VK_SUCCESS &&
                   plain != VK_NULL_HANDLE,
               "plain device created for map_memory2 gating");
        if (plain) {
            EXPECT(vkGetDeviceProcAddr(plain, "vkMapMemory2KHR") == nullptr &&
                       vkGetDeviceProcAddr(plain,
                                           "vkUnmapMemory2KHR") == nullptr,
                   "VK_KHR_map_memory2 commands do not resolve without the "
                   "extension");
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.allocationSize = 4096;
            ai.memoryTypeIndex = 0;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            VK_CHECK(vkAllocateMemory(plain, &ai, nullptr, &mem));
            if (mem) {
                VkMemoryMapInfoKHR mi{};
                mi.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
                mi.memory = mem;
                mi.offset = 0;
                mi.size = VK_WHOLE_SIZE;
                void* p = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1));
                EXPECT(vkMapMemory2KHR(plain, &mi, &p) ==
                               VK_ERROR_FEATURE_NOT_PRESENT &&
                           p == reinterpret_cast<void*>(
                                    static_cast<uintptr_t>(0x1)),
                       "direct vkMapMemory2KHR rejected without extension");
                vkFreeMemory(plain, mem, nullptr);
            }
            vkDestroyDevice(plain, nullptr);
        }
    }

    // Unsupported extension is refused loudly.
    {
        const char* bad[] = {"VK_EXT_mesh_shader"};
        VkDeviceCreateInfo d2 = dci;
        d2.enabledExtensionCount = 1;
        d2.ppEnabledExtensionNames = bad;
        VkDevice dev2 = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &d2, nullptr, &dev2) ==
                   VK_ERROR_EXTENSION_NOT_PRESENT,
               "an unimplemented device extension is refused");
    }

    // nullDescriptor/robustBufferAccess2/robustImageAccess2 require
    // VK_EXT_robustness2; each is accepted with the extension enabled.
    {
        const char* core_exts[] = {
            "VK_KHR_shader_float16_int8",
        };
        VkPhysicalDeviceRobustness2FeaturesEXT r2{};
        r2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 nf2{};
        nf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        nf2.pNext = &r2;
        VkDeviceCreateInfo d2 = dci;
        d2.enabledExtensionCount = 1;
        d2.ppEnabledExtensionNames = core_exts;
        d2.pNext = &nf2;
        for (int which = 0; which < 3; ++which) {
            r2.nullDescriptor = which == 0 ? VK_TRUE : VK_FALSE;
            r2.robustBufferAccess2 = which == 1 ? VK_TRUE : VK_FALSE;
            r2.robustImageAccess2 = which == 2 ? VK_TRUE : VK_FALSE;
            VkDevice dev2 = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &d2, nullptr, &dev2) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   which == 0 ? "nullDescriptor without VK_EXT_robustness2 is "
                                "refused"
                              : (which == 1 ? "robustBufferAccess2 without "
                                              "VK_EXT_robustness2 is refused"
                                            : "robustImageAccess2 without "
                                              "VK_EXT_robustness2 is refused"));
        }
        for (int which = 0; which < 2; ++which) {
            r2.nullDescriptor = VK_FALSE;
            r2.robustBufferAccess2 = which == 0 ? VK_TRUE : VK_FALSE;
            r2.robustImageAccess2 = which == 1 ? VK_TRUE : VK_FALSE;
            VkDeviceCreateInfo dok = dci;
            dok.pNext = &nf2;
            VkDevice devok = VK_NULL_HANDLE;
            VK_CHECK(vkCreateDevice(phys, &dok, nullptr, &devok));
            EXPECT(devok != VK_NULL_HANDLE,
                   which == 0 ? "robustBufferAccess2 accepted with "
                                "VK_EXT_robustness2"
                              : "robustImageAccess2 accepted with "
                                "VK_EXT_robustness2");
            if (devok) vkDestroyDevice(devok, nullptr);
        }
    }

    // VK_EXT_image_robustness extension/feature gating on the default
    // Vulkan 1.3 profile: the feature is accepted through both direct pNext
    // and VkPhysicalDeviceFeatures2 nesting with either the extension or core
    // 1.3, extension-only devices are accepted, and non-boolean values are
    // refused loudly.
    {
        VkPhysicalDeviceImageRobustnessFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
        f.robustImageAccess = VK_TRUE;
        const char* image_ext[] = {"VK_EXT_image_robustness"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            for (bool ext_on : {false, true}) {
                VkDeviceCreateInfo probe = dci;
                probe.enabledExtensionCount = ext_on ? 1u : 0u;
                probe.ppEnabledExtensionNames =
                    ext_on ? image_ext : nullptr;
                probe.pNext = nested ? static_cast<void*>(&f2)
                                     : static_cast<void*>(&f);
                VkDevice d = VK_NULL_HANDLE;
                EXPECT(vkCreateDevice(phys, &probe, nullptr, &d) ==
                               VK_SUCCESS &&
                           d != VK_NULL_HANDLE,
                       nested ? (ext_on ? "nested extension+robustImageAccess "
                                          "device created"
                                        : "nested core 1.3 robustImageAccess "
                                          "device created")
                              : (ext_on ? "direct extension+robustImageAccess "
                                          "device created"
                                        : "direct core 1.3 robustImageAccess "
                                          "device created"));
                if (d) vkDestroyDevice(d, nullptr);
            }
        }
        f.robustImageAccess = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = image_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean robustImageAccess refused"
                          : "direct non-boolean robustImageAccess refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = image_ext;
        probe.pNext = nullptr;
        VkDevice nofeat = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &nofeat) == VK_SUCCESS &&
                   nofeat != VK_NULL_HANDLE,
               "VK_EXT_image_robustness extension-only device created");
        if (nofeat) vkDestroyDevice(nofeat, nullptr);
    }

    // VK_EXT_shader_module_identifier feature/extension gating, entry-point
    // resolution and identifier query equality.  The feature always requires
    // the extension (there is no Vulkan core promotion); extension-only
    // devices remain valid, non-boolean values are refused, and direct or
    // nested VkPhysicalDeviceFeatures2 chains behave identically.
    {
        VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT;
        f.shaderModuleIdentifier = VK_TRUE;
        const char* smi_ext[] = {"VK_EXT_shader_module_identifier"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested shaderModuleIdentifier requires its "
                            "extension"
                          : "direct shaderModuleIdentifier requires its "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = smi_ext;
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &d) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   nested ? "nested extension+shaderModuleIdentifier device "
                            "created"
                          : "direct extension+shaderModuleIdentifier device "
                            "created");
            if (d) {
                EXPECT(vkGetDeviceProcAddr(
                           d, "vkGetShaderModuleIdentifierEXT") != nullptr &&
                           vkGetDeviceProcAddr(
                               d,
                               "vkGetShaderModuleCreateInfoIdentifierEXT") !=
                               nullptr,
                       "shader module identifier commands resolve with "
                       "extension and feature enabled");
                vkDestroyDevice(d, nullptr);
            }
        }
        f.shaderModuleIdentifier = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = smi_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean shaderModuleIdentifier refused"
                          : "direct non-boolean shaderModuleIdentifier "
                            "refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.shaderModuleIdentifier = VK_TRUE;

        // Extension-only device: created without the feature, commands
        // resolve, and identifier queries leave zeroed output because the
        // feature is disabled.
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = smi_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_EXT_shader_module_identifier extension-only device created");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(
                       ext_only, "vkGetShaderModuleIdentifierEXT") != nullptr &&
                       vkGetDeviceProcAddr(
                           ext_only,
                           "vkGetShaderModuleCreateInfoIdentifierEXT") !=
                           nullptr,
                   "shader module identifier commands resolve on "
                   "extension-only device");
            const std::vector<uint32_t> spv = minimal_compute_spirv();
            VkShaderModuleCreateInfo smi{};
            smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smi.codeSize = spv.size() * sizeof(uint32_t);
            smi.pCode = spv.data();
            VkShaderModule mod = VK_NULL_HANDLE;
            VK_CHECK(vkCreateShaderModule(ext_only, &smi, nullptr, &mod));
            VkShaderModuleIdentifierEXT id{};
            id.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
            id.identifierSize = 0xFFFFFFFFu;
            vkGetShaderModuleIdentifierEXT(ext_only, mod, &id);
            EXPECT(id.identifierSize == 0,
                   "identifier query without feature leaves zero size");
            VkShaderModuleIdentifierEXT cid{};
            cid.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
            cid.identifierSize = 0xFFFFFFFFu;
            vkGetShaderModuleCreateInfoIdentifierEXT(ext_only, &smi, &cid);
            EXPECT(cid.identifierSize == 0,
                   "create-info identifier query without feature leaves zero "
                   "size");
            if (mod) vkDestroyShaderModule(ext_only, mod, nullptr);
            vkDestroyDevice(ext_only, nullptr);
        }

        // Device with feature enabled: module/create-info identifiers agree,
        // repeated queries are deterministic, and different shaders produce
        // different identifiers.
        VkDeviceCreateInfo feat_probe = dci;
        feat_probe.enabledExtensionCount = 1;
        feat_probe.ppEnabledExtensionNames = smi_ext;
        feat_probe.pNext = &f;
        VkDevice feat_dev = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &feat_probe, nullptr, &feat_dev) ==
                       VK_SUCCESS &&
                   feat_dev != VK_NULL_HANDLE,
               "feature-enabled shader-module-identifier device created");
        if (feat_dev) {
            const std::vector<uint32_t> spv = minimal_compute_spirv();
            std::vector<uint32_t> spv2 = spv;
            if (spv2.size() > 20) spv2[20] = 2;  // LocalSize X 1 -> 2
            VkShaderModuleCreateInfo smi{};
            smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smi.codeSize = spv.size() * sizeof(uint32_t);
            smi.pCode = spv.data();
            VkShaderModuleCreateInfo smi2 = smi;
            smi2.codeSize = spv2.size() * sizeof(uint32_t);
            smi2.pCode = spv2.data();
            VkShaderModule mod = VK_NULL_HANDLE;
            VkShaderModule mod2 = VK_NULL_HANDLE;
            VK_CHECK(vkCreateShaderModule(feat_dev, &smi, nullptr, &mod));
            VK_CHECK(vkCreateShaderModule(feat_dev, &smi2, nullptr, &mod2));
            VkShaderModuleIdentifierEXT mid{};
            mid.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
            VkShaderModuleIdentifierEXT mid_b{};
            mid_b.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
            VkShaderModuleIdentifierEXT cid{};
            cid.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
            VkShaderModuleIdentifierEXT mid2{};
            mid2.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
            vkGetShaderModuleIdentifierEXT(feat_dev, mod, &mid);
            vkGetShaderModuleIdentifierEXT(feat_dev, mod, &mid_b);
            vkGetShaderModuleCreateInfoIdentifierEXT(feat_dev, &smi, &cid);
            vkGetShaderModuleIdentifierEXT(feat_dev, mod2, &mid2);
            EXPECT(mid.identifierSize > 0 &&
                       mid.identifierSize <=
                           VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT,
                   "shader module identifier size is in range");
            EXPECT(mid.identifierSize == cid.identifierSize &&
                       std::memcmp(mid.identifier, cid.identifier,
                                   mid.identifierSize) == 0,
                   "module and create-info identifier paths agree");
            EXPECT(mid.identifierSize == mid_b.identifierSize &&
                       std::memcmp(mid.identifier, mid_b.identifier,
                                   mid.identifierSize) == 0,
                   "repeated shader module identifier queries agree");
            EXPECT(mid.identifierSize != mid2.identifierSize ||
                       std::memcmp(mid.identifier, mid2.identifier,
                                   mid.identifierSize) != 0,
                   "different shaders produce different identifiers");
            // Null/invalid module and create-info queries are rejected
            // without crashing and leave zeroed identifiers.
            VkShaderModuleIdentifierEXT badid{};
            badid.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
            vkGetShaderModuleIdentifierEXT(feat_dev, VK_NULL_HANDLE, &badid);
            EXPECT(badid.identifierSize == 0,
                   "null shader module identifier query rejected");
            badid.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
            VkShaderModuleCreateInfo badsmi = smi;
            badsmi.codeSize = 3;
            vkGetShaderModuleCreateInfoIdentifierEXT(feat_dev, &badsmi,
                                                     &badid);
            EXPECT(badid.identifierSize == 0,
                   "malformed create-info identifier query rejected");
            if (mod) vkDestroyShaderModule(feat_dev, mod, nullptr);
            if (mod2) vkDestroyShaderModule(feat_dev, mod2, nullptr);
            vkDestroyDevice(feat_dev, nullptr);
        }

        // Without the extension enabled, device proc addr must not resolve
        // the extension commands.
        VkDeviceCreateInfo no_ext = dci;
        no_ext.enabledExtensionCount = 0;
        no_ext.ppEnabledExtensionNames = nullptr;
        no_ext.pNext = nullptr;
        VkDevice plain = VK_NULL_HANDLE;
        if (vkCreateDevice(phys, &no_ext, nullptr, &plain) == VK_SUCCESS &&
            plain != VK_NULL_HANDLE) {
            EXPECT(vkGetDeviceProcAddr(
                       plain, "vkGetShaderModuleIdentifierEXT") == nullptr &&
                       vkGetDeviceProcAddr(
                           plain,
                           "vkGetShaderModuleCreateInfoIdentifierEXT") ==
                           nullptr,
                   "shader module identifier commands do not resolve without "
                   "the extension");
            vkDestroyDevice(plain, nullptr);
        }
    }

    // VK_EXT_pipeline_properties feature/extension gating and entry-point
    // resolution.  The feature requires the extension (no core promotion),
    // extension-only devices are accepted, non-boolean feature values are
    // refused, and direct or nested VkPhysicalDeviceFeatures2 chains behave
    // identically.  The command resolves only when the extension is enabled.
    {
        VkPhysicalDevicePipelinePropertiesFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT;
        f.pipelinePropertiesIdentifier = VK_TRUE;
        const char* pp_ext[] = {"VK_EXT_pipeline_properties"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested pipelinePropertiesIdentifier requires its "
                            "extension"
                          : "direct pipelinePropertiesIdentifier requires "
                            "its extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = pp_ext;
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &d) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   nested ? "nested extension+pipelinePropertiesIdentifier "
                            "device created"
                          : "direct extension+pipelinePropertiesIdentifier "
                            "device created");
            if (d) {
                EXPECT(vkGetDeviceProcAddr(d,
                                           "vkGetPipelinePropertiesEXT") !=
                           nullptr,
                       "pipeline properties command resolves with extension "
                       "and feature enabled");
                vkDestroyDevice(d, nullptr);
            }
        }
        f.pipelinePropertiesIdentifier = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = pp_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean pipelinePropertiesIdentifier "
                            "refused"
                          : "direct non-boolean pipelinePropertiesIdentifier "
                            "refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.pipelinePropertiesIdentifier = VK_TRUE;

        // Extension-only device: created without the feature; the command
        // resolves through device proc address because the extension owns it,
        // but queries are refused until the feature is enabled.
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = pp_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_EXT_pipeline_properties extension-only device created");
        if (ext_only) {
            EXPECT(vkGetDeviceProcAddr(ext_only,
                                       "vkGetPipelinePropertiesEXT") !=
                       nullptr,
                   "pipeline properties command resolves on extension-only "
                   "device");
            vkDestroyDevice(ext_only, nullptr);
        }
        // Without the extension enabled, device proc addr must not resolve
        // the extension command.
        VkDeviceCreateInfo no_ext = dci;
        no_ext.enabledExtensionCount = 0;
        no_ext.ppEnabledExtensionNames = nullptr;
        no_ext.pNext = nullptr;
        VkDevice plain = VK_NULL_HANDLE;
        if (vkCreateDevice(phys, &no_ext, nullptr, &plain) == VK_SUCCESS &&
            plain != VK_NULL_HANDLE) {
            EXPECT(vkGetDeviceProcAddr(plain,
                                       "vkGetPipelinePropertiesEXT") ==
                       nullptr,
                   "pipeline properties command does not resolve without the "
                   "extension");
            vkDestroyDevice(plain, nullptr);
        }
    }

    // VK_KHR_pipeline_executable_properties feature/extension gating and
    // entry-point resolution.  The feature is extension-only (no core
    // aggregate promotion), direct and nested VkPhysicalDeviceFeatures2
    // chains behave identically, non-boolean values are refused, and
    // extension-only devices resolve the commands but reject queries until
    // the feature is enabled.
    {
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        f.pipelineExecutableInfo = VK_TRUE;
        const char* pe_ext[] = {"VK_KHR_pipeline_executable_properties"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested pipelineExecutableInfo requires its "
                            "extension"
                          : "direct pipelineExecutableInfo requires its "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = pe_ext;
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &d) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   nested ? "nested extension+pipelineExecutableInfo device "
                            "created"
                          : "direct extension+pipelineExecutableInfo device "
                            "created");
            if (d) {
                EXPECT(vkGetDeviceProcAddr(
                           d, "vkGetPipelineExecutablePropertiesKHR") !=
                               nullptr &&
                           vkGetDeviceProcAddr(
                               d, "vkGetPipelineExecutableStatisticsKHR") !=
                               nullptr &&
                           vkGetDeviceProcAddr(
                               d,
                               "vkGetPipelineExecutableInternalRepresentationsKHR") !=
                               nullptr,
                       "pipeline executable commands resolve with extension "
                       "and feature enabled");
                vkDestroyDevice(d, nullptr);
            }
        }
        f.pipelineExecutableInfo = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = pe_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean pipelineExecutableInfo "
                            "refused"
                          : "direct non-boolean pipelineExecutableInfo "
                            "refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        f.pipelineExecutableInfo = VK_TRUE;
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = pe_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_KHR_pipeline_executable_properties extension-only device "
               "created");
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
            VkPipelineInfoKHR info{};
            info.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
            uint32_t cnt = 0;
            EXPECT(vkGetPipelineExecutablePropertiesKHR(
                       ext_only, &info, &cnt, nullptr) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   "extension-only device query requires "
                   "pipelineExecutableInfo feature");
            vkDestroyDevice(ext_only, nullptr);
        }
        VkDeviceCreateInfo no_ext = dci;
        no_ext.enabledExtensionCount = 0;
        no_ext.ppEnabledExtensionNames = nullptr;
        no_ext.pNext = nullptr;
        VkDevice plain = VK_NULL_HANDLE;
        if (vkCreateDevice(phys, &no_ext, nullptr, &plain) == VK_SUCCESS &&
            plain != VK_NULL_HANDLE) {
            EXPECT(vkGetDeviceProcAddr(
                       plain, "vkGetPipelineExecutablePropertiesKHR") ==
                           nullptr &&
                       vkGetDeviceProcAddr(
                           plain, "vkGetPipelineExecutableStatisticsKHR") ==
                           nullptr &&
                       vkGetDeviceProcAddr(
                           plain,
                           "vkGetPipelineExecutableInternalRepresentationsKHR") ==
                           nullptr,
                   "pipeline executable commands do not resolve without the "
                   "extension");
            VkPipelineInfoKHR info{};
            info.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
            uint32_t cnt = 0;
            EXPECT(vkGetPipelineExecutablePropertiesKHR(
                       plain, &info, &cnt, nullptr) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   "query without extension rejected before input validation");
            vkDestroyDevice(plain, nullptr);
        }
    }

    // VK_EXT_subpass_merge_feedback feature/extension gating.  The feature
    // requires the extension (no core promotion), extension-only devices are
    // valid, non-boolean values are refused, and direct or nested
    // VkPhysicalDeviceFeatures2 chains behave identically.
    {
        VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT f{};
        f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT;
        f.subpassMergeFeedback = VK_TRUE;
        const char* smf_ext[] = {"VK_EXT_subpass_merge_feedback"};
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 0;
            probe.ppEnabledExtensionNames = nullptr;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested subpassMergeFeedback requires its "
                            "extension"
                          : "direct subpassMergeFeedback requires its "
                            "extension");
            if (bad) vkDestroyDevice(bad, nullptr);
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = smf_ext;
            VkDevice d = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &d) == VK_SUCCESS &&
                       d != VK_NULL_HANDLE,
                   nested ? "nested extension+subpassMergeFeedback device "
                            "created"
                          : "direct extension+subpassMergeFeedback device "
                            "created");
            if (d) vkDestroyDevice(d, nullptr);
        }
        f.subpassMergeFeedback = static_cast<VkBool32>(2);
        for (bool nested : {false, true}) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f;
            VkDeviceCreateInfo probe = dci;
            probe.enabledExtensionCount = 1;
            probe.ppEnabledExtensionNames = smf_ext;
            probe.pNext = nested ? static_cast<void*>(&f2)
                                 : static_cast<void*>(&f);
            VkDevice bad = VK_NULL_HANDLE;
            EXPECT(vkCreateDevice(phys, &probe, nullptr, &bad) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       bad == VK_NULL_HANDLE,
                   nested ? "nested non-boolean subpassMergeFeedback refused"
                          : "direct non-boolean subpassMergeFeedback "
                            "refused");
            if (bad) vkDestroyDevice(bad, nullptr);
        }
        VkDeviceCreateInfo probe = dci;
        probe.enabledExtensionCount = 1;
        probe.ppEnabledExtensionNames = smf_ext;
        probe.pNext = nullptr;
        VkDevice ext_only = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &probe, nullptr, &ext_only) == VK_SUCCESS &&
                   ext_only != VK_NULL_HANDLE,
               "VK_EXT_subpass_merge_feedback extension-only device created");
        if (ext_only) {
            // Feedback/control structures require the feature and extension.
            VkSubpassDescription2 sub{};
            sub.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            VkRenderPassCreateInfo2 rpi{};
            rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
            rpi.subpassCount = 1;
            rpi.pSubpasses = &sub;
            VkRenderPassCreationControlEXT ctl{};
            ctl.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT;
            ctl.disallowMerging = VK_FALSE;
            VkRenderPassCreationFeedbackInfoEXT fb{};
            VkRenderPassCreationFeedbackCreateInfoEXT fbci{};
            fbci.sType =
                VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_FEEDBACK_CREATE_INFO_EXT;
            fbci.pRenderPassFeedback = &fb;
            VkRenderPassSubpassFeedbackInfoEXT sfb{};
            VkRenderPassSubpassFeedbackCreateInfoEXT sfbi{};
            sfbi.sType =
                VK_STRUCTURE_TYPE_RENDER_PASS_SUBPASS_FEEDBACK_CREATE_INFO_EXT;
            sfbi.pSubpassFeedback = &sfb;
            for (int which = 0; which < 4; ++which) {
                rpi.pNext = nullptr;
                sub.pNext = nullptr;
                if (which == 0) rpi.pNext = &ctl;
                if (which == 1) rpi.pNext = &fbci;
                if (which == 2) sub.pNext = &ctl;
                if (which == 3) sub.pNext = &sfbi;
                VkRenderPass rp = VK_NULL_HANDLE;
                EXPECT(vkCreateRenderPass2(ext_only, &rpi, nullptr, &rp) ==
                               VK_ERROR_FEATURE_NOT_PRESENT &&
                           rp == VK_NULL_HANDLE,
                       "extension-only device rejects subpass-merge-feedback "
                       "render-pass pNext structures without the feature");
                if (rp) vkDestroyRenderPass(ext_only, rp, nullptr);
            }
            vkDestroyDevice(ext_only, nullptr);
        }
        // Without the extension enabled the structures are also rejected.
        VkDeviceCreateInfo noext_probe = dci;
        noext_probe.enabledExtensionCount = 0;
        noext_probe.ppEnabledExtensionNames = nullptr;
        noext_probe.pNext = nullptr;
        VkDevice noext_dev = VK_NULL_HANDLE;
        if (vkCreateDevice(phys, &noext_probe, nullptr, &noext_dev) ==
                VK_SUCCESS &&
            noext_dev != VK_NULL_HANDLE) {
            VkSubpassDescription2 sub{};
            sub.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            VkRenderPassCreateInfo2 rpi{};
            rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
            rpi.subpassCount = 1;
            rpi.pSubpasses = &sub;
            VkRenderPassCreationControlEXT ctl{};
            ctl.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT;
            ctl.disallowMerging = VK_FALSE;
            rpi.pNext = &ctl;
            VkRenderPass rp = VK_NULL_HANDLE;
            EXPECT(vkCreateRenderPass2(noext_dev, &rpi, nullptr, &rp) ==
                           VK_ERROR_FEATURE_NOT_PRESENT &&
                       rp == VK_NULL_HANDLE,
                   "device without subpass-merge-feedback extension rejects "
                   "render-pass control pNext");
            if (rp) vkDestroyRenderPass(noext_dev, rp, nullptr);
            vkDestroyDevice(noext_dev, nullptr);
        }
    }

    // VK_KHR_cooperative_matrix is legacy/out of product scope and must be
    // rejected both as an extension and as a requested feature.
    {
        const char* coop_ext[] = {"VK_KHR_cooperative_matrix"};
        VkDeviceCreateInfo d2 = dci;
        d2.pNext = nullptr;
        d2.enabledExtensionCount = 1;
        d2.ppEnabledExtensionNames = coop_ext;
        VkDevice dev2 = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &d2, nullptr, &dev2) ==
                   VK_ERROR_EXTENSION_NOT_PRESENT,
               "VK_KHR_cooperative_matrix extension request is refused");
        if (dev2) vkDestroyDevice(dev2, nullptr);

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_req{};
        coop_req.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        coop_req.cooperativeMatrix = VK_TRUE;
        coop_req.cooperativeMatrixRobustBufferAccess = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &coop_req;
        const char* core_only[] = {"VK_KHR_shader_float16_int8"};
        VkDeviceCreateInfo d3 = dci;
        d3.pNext = &f2;
        d3.enabledExtensionCount = 1;
        d3.ppEnabledExtensionNames = core_only;
        dev2 = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(phys, &d3, nullptr, &dev2) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "cooperativeMatrix feature request is refused");
        if (dev2) vkDestroyDevice(dev2, nullptr);
    }

    // The aggregate Vulkan 1.1/1.2/1.3 feature structs are accepted too.
    {
        VkPhysicalDeviceVulkan11Features a11{};
        a11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        a11.storageBuffer16BitAccess = VK_TRUE;
        a11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceVulkan12Features a12{};
        a12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        a12.timelineSemaphore = VK_TRUE;
        a12.shaderFloat16 = VK_TRUE;
        a12.shaderInt8 = VK_TRUE;
        a12.storageBuffer8BitAccess = VK_TRUE;
        a12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
        a12.bufferDeviceAddress = VK_TRUE;
        a12.descriptorIndexing = VK_TRUE;
        a12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
        a12.descriptorBindingPartiallyBound = VK_TRUE;
        a12.descriptorBindingVariableDescriptorCount = VK_TRUE;
        a12.subgroupBroadcastDynamicId = VK_TRUE;
        VkPhysicalDeviceVulkan13Features a13{};
        a13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        a13.synchronization2 = VK_TRUE;
        a13.shaderIntegerDotProduct = VK_TRUE;
        a13.robustImageAccess = VK_TRUE;
        a11.pNext = &a12;
        a12.pNext = &a13;
        VkDeviceCreateInfo d3 = dci;
        d3.pNext = &a11;
        VkDevice dev3 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDevice(phys, &d3, nullptr, &dev3));
        EXPECT(dev3 != VK_NULL_HANDLE,
               "aggregate 1.1/1.2/1.3 feature chain enables the device");
        if (dev3) vkDestroyDevice(dev3, nullptr);
    }

    // ---- buffer device address -------------------------------------------
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = 256;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buf, &req);
        EXPECT(req.alignment >= 16, "BDA buffer alignment is at least 16");
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = 0;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));

        VkBufferDeviceAddressInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        info.buffer = buf;
        // Not bound yet: the query reports zero, not a stale address.
        EXPECT(vkGetBufferDeviceAddress(dev, &info) == 0,
               "unbound BDA buffer has no address");
        VK_CHECK(vkBindBufferMemory(dev, buf, mem, 0));
        const VkDeviceAddress addr = vkGetBufferDeviceAddress(dev, &info);
        EXPECT(addr != 0 && (addr % 16) == 0,
               "BDA query returns a 16-byte-aligned device address");

        VkBuffer plain = VK_NULL_HANDLE;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &plain));
        VkDeviceMemory plain_mem = VK_NULL_HANDLE;
        mai.allocationSize = 256;
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &plain_mem));
        VK_CHECK(vkBindBufferMemory(dev, plain, plain_mem, 0));
        info.buffer = plain;
        EXPECT(vkGetBufferDeviceAddress(dev, &info) == 0,
               "buffer without SHADER_DEVICE_ADDRESS has no BDA address");
        vkDestroyBuffer(dev, plain, nullptr);
        vkFreeMemory(dev, plain_mem, nullptr);
        vkDestroyBuffer(dev, buf, nullptr);
        vkFreeMemory(dev, mem, nullptr);
    }

    // ---- descriptor arrays / variable count -------------------------------
    {
        VkDescriptorSetLayoutBinding b[2] = {};
        b[0].binding = 0;
        b[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[0].descriptorCount = 4;
        b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[1].binding = 1;
        b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[1].descriptorCount = 4;  // maximum; allocation may use fewer
        b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorBindingFlags flags[2] = {
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT};
        VkDescriptorSetLayoutBindingFlagsCreateInfo fi{};
        fi.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        fi.bindingCount = 2;
        fi.pBindingFlags = flags;
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        li.bindingCount = 2;
        li.pBindings = b;
        li.pNext = &fi;
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &li, nullptr, &layout));

        // Image descriptor arrays are accepted; separate-sampler arrays and
        // over-limit arrays are rejected loudly.
        VkDescriptorSetLayoutBinding img = {};
        img.binding = 0;
        img.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        img.descriptorCount = 2;
        img.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo img_li{};
        img_li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        img_li.bindingCount = 1;
        img_li.pBindings = &img;
        VkDescriptorSetLayout img_layout = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(dev, &img_li, nullptr, &img_layout) ==
                   VK_SUCCESS,
               "image descriptor arrays are accepted");
        if (img_layout)
            vkDestroyDescriptorSetLayout(dev, img_layout, nullptr);
        VkDescriptorSetLayoutBinding bad = img;
        bad.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bad.binding = 0;
        VkDescriptorSetLayoutCreateInfo max_li{};
        max_li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        max_li.bindingCount = 1;
        max_li.pBindings = &bad;
        VkDescriptorSetLayout max_layout = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(dev, &max_li, nullptr,
                                           &max_layout) == VK_SUCCESS,
               "storage-image descriptor arrays are accepted");
        if (max_layout)
            vkDestroyDescriptorSetLayout(dev, max_layout, nullptr);
        VkDescriptorSetLayoutBinding samp = img;
        samp.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        VkDescriptorSetLayoutCreateInfo samp_li = img_li;
        samp_li.pBindings = &samp;
        VkDescriptorSetLayout samp_layout = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(dev, &samp_li, nullptr,
                                           &samp_layout) ==
                   VK_SUCCESS,
               "separate-sampler descriptor arrays are accepted");
        if (samp_layout)
            vkDestroyDescriptorSetLayout(dev, samp_layout, nullptr);

        // G5.4.2: fixed-count dynamic buffer layouts (including arrays) are
        // accepted; variable-count plus dynamic is rejected loudly.
        VkDescriptorSetLayoutBinding dynb[2] = {};
        dynb[0].binding = 0;
        dynb[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        dynb[0].descriptorCount = 2;
        dynb[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        dynb[1].binding = 1;
        dynb[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        dynb[1].descriptorCount = 1;
        dynb[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dyn_li{};
        dyn_li.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dyn_li.bindingCount = 2;
        dyn_li.pBindings = dynb;
        VkDescriptorSetLayout dyn_layout = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(dev, &dyn_li, nullptr,
                                           &dyn_layout) == VK_SUCCESS,
               "dynamic storage/uniform buffer layouts accepted");
        if (dyn_layout)
            vkDestroyDescriptorSetLayout(dev, dyn_layout, nullptr);
        VkDescriptorBindingFlags dyn_flag =
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo dyn_fi{};
        dyn_fi.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        VkDescriptorBindingFlags dyn_flags[2] = {dyn_flag, 0};
        dyn_fi.pBindingFlags = dyn_flags;
        VkDescriptorSetLayoutCreateInfo dyn_bad_li = dyn_li;
        dyn_bad_li.bindingCount = 1;
        dyn_bad_li.pBindings = &dynb[0];
        dyn_fi.bindingCount = 1;
        dyn_bad_li.pNext = &dyn_fi;
        VkDescriptorSetLayout dyn_bad = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(dev, &dyn_bad_li, nullptr,
                                           &dyn_bad) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "variable-count dynamic buffer binding rejected loudly");
        if (dyn_bad)
            vkDestroyDescriptorSetLayout(dev, dyn_bad, nullptr);

        VkDescriptorPoolSize ps{};
        ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ps.descriptorCount = 16;
        VkDescriptorPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pi.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        pi.maxSets = 1;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &ps;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(dev, &pi, nullptr, &pool));

        uint32_t variable = 2;  // only two of the four binding-1 elements
        VkDescriptorSetVariableDescriptorCountAllocateInfo vi{};
        vi.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO;
        vi.descriptorSetCount = 1;
        vi.pDescriptorCounts = &variable;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        ai.pNext = &vi;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(dev, &ai, &set));

        // Build 6 buffers: four for the array, two for the variable binding.
        VkBuffer bufs[6] = {};
        VkDeviceMemory mems[6] = {};
        VkDescriptorBufferInfo infos[6] = {};
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = 64;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.memoryTypeIndex = 0;
        mai.allocationSize = 64;
        for (uint32_t i = 0; i < 6; ++i) {
            VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &bufs[i]));
            VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mems[i]));
            VK_CHECK(vkBindBufferMemory(dev, bufs[i], mems[i], 0));
            infos[i] = {bufs[i], 0, VK_WHOLE_SIZE};
        }
        VkWriteDescriptorSet writes[2] = {};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 2;  // remaining elements partially bound
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = infos;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = set;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 2;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = infos + 4;
        vkUpdateDescriptorSets(dev, 2, writes, 0, nullptr);
        std::printf("  descriptor arrays: fixed count 4 + variable count 2 "
                    "accepted\n");

        vkDestroyDescriptorPool(dev, pool, nullptr);
        for (uint32_t i = 0; i < 6; ++i) {
            vkDestroyBuffer(dev, bufs[i], nullptr);
            vkFreeMemory(dev, mems[i], nullptr);
        }
        vkDestroyDescriptorSetLayout(dev, layout, nullptr);
    }

    // ---- timeline semaphores ---------------------------------------------
    VkSemaphoreTypeCreateInfo tci{};
    tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    tci.initialValue = 0;
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &tci;
    VkSemaphore sem = VK_NULL_HANDLE, sem2 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &sem));
    VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &sem2));

    uint64_t value = 99;
    VK_CHECK(vkGetSemaphoreCounterValue(dev, sem, &value));
    EXPECT(value == 0, "timeline starts at its initial value");
    VkSemaphoreSignalInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
    si.semaphore = sem;
    si.value = 5;
    VK_CHECK(vkSignalSemaphore(dev, &si));
    VK_CHECK(vkGetSemaphoreCounterValue(dev, sem, &value));
    EXPECT(value == 5, "host signal sets the timeline value");

    VkSemaphoreWaitInfo wi{};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &sem;
    uint64_t wait_value = 3;
    wi.pValues = &wait_value;
    EXPECT(vkWaitSemaphores(dev, &wi, 0) == VK_SUCCESS,
           "timeline wait at an already-reached value succeeds");
    wait_value = 6;
    EXPECT(vkWaitSemaphores(dev, &wi, 1000000) == VK_TIMEOUT,
           "timeline wait times out for an unreached value");

    // ---- sync2: barrier2 + submit2 with timeline wait/signal ------------
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = 256;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &buf));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev, buf, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
    VK_CHECK(vkBindBufferMemory(dev, buf, mem, 0));

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));

    VkBufferMemoryBarrier2 bmb{};
    bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    bmb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bmb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    bmb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bmb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = buf;
    bmb.offset = 0;
    bmb.size = VK_WHOLE_SIZE;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.bufferMemoryBarrierCount = 1;
    dep.pBufferMemoryBarriers = &bmb;
    vkCmdPipelineBarrier2(cb, &dep);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cb;
    VkSemaphoreSubmitInfo ssi[2] = {};
    ssi[0].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    ssi[0].semaphore = sem;
    ssi[0].value = 5;
    ssi[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    ssi[1].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    ssi[1].semaphore = sem2;
    ssi[1].value = 10;
    ssi[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &ssi[0];
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cbsi;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &ssi[1];
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
    VK_CHECK(vkQueueSubmit2(queue, 1, &submit, fence));
    EXPECT(vkWaitForFences(dev, 1, &fence, VK_TRUE, 1000000000) == VK_SUCCESS,
           "submit2 signals its fence");
    VK_CHECK(vkGetSemaphoreCounterValue(dev, sem2, &value));
    EXPECT(value == 10, "submit2 signals the timeline value from the submit");

    // Core vkQueueSubmit with VkTimelineSemaphoreSubmitInfo.
    uint64_t wait_vals[1] = {5};
    uint64_t signal_vals[1] = {12};
    VkTimelineSemaphoreSubmitInfo tsi{};
    tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    tsi.waitSemaphoreValueCount = 1;
    tsi.pWaitSemaphoreValues = wait_vals;
    tsi.signalSemaphoreValueCount = 1;
    tsi.pSignalSemaphoreValues = signal_vals;
    VkSubmitInfo submit1{};
    submit1.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit1.pNext = &tsi;
    submit1.waitSemaphoreCount = 1;
    submit1.pWaitSemaphores = &sem;
    submit1.commandBufferCount = 1;
    submit1.pCommandBuffers = &cb;
    submit1.signalSemaphoreCount = 1;
    submit1.pSignalSemaphores = &sem2;
    VkFence fence2 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence2));
    VK_CHECK(vkQueueSubmit(queue, 1, &submit1, fence2));
    EXPECT(vkWaitForFences(dev, 1, &fence2, VK_TRUE, 1000000000) == VK_SUCCESS,
           "vkQueueSubmit timeline wait/signal succeeds");
    VK_CHECK(vkGetSemaphoreCounterValue(dev, sem2, &value));
    EXPECT(value == 12, "vkQueueSubmit signals the requested timeline value");

    // Cleanup.
    vkDestroyFence(dev, fence, nullptr);
    vkDestroyFence(dev, fence2, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyBuffer(dev, buf, nullptr);
    vkFreeMemory(dev, mem, nullptr);
    vkDestroySemaphore(dev, sem, nullptr);
    vkDestroySemaphore(dev, sem2, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    EXPECT(aurora_icd_live_objects() == 0, "no leaked ICD objects");

    if (g_failures) {
        std::fprintf(stderr, "test_extensions: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_extensions: PASS\n");
    return 0;
}
