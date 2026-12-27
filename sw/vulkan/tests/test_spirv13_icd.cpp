// ICD-level Vulkan 1.1 SPIR-V 1.3 module validation tests:
// VkShaderModuleCreateInfo header/size/alignment rejection and pipeline entry
// point name selection.
#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "spirv13_modules.hpp"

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

std::array<uint32_t, 5> create_module_header(uint32_t version,
                                             uint32_t bound = 1,
                                             uint32_t schema = 0,
                                             uint32_t magic = 0x07230203u) {
    std::array<uint32_t, 5> mod{};
    mod[0] = magic;
    mod[1] = version;
    mod[2] = 0;
    mod[3] = bound;
    mod[4] = schema;
    return mod;
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;

    bool init() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS)
            return false;
        uint32_t count = 1;
        vkEnumeratePhysicalDevices(instance, &count, &phys);
        if (!phys) return false;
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
        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS)
            return false;
        vkGetDeviceQueue(device, 0, 0, &queue);
        return device != VK_NULL_HANDLE;
    }
    void destroy() {
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

VkResult create_shader_module(VkDevice device, const void* code, size_t size,
                              VkShaderModule* out) {
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = size;
    ci.pCode = static_cast<const uint32_t*>(code);
    return vkCreateShaderModule(device, &ci, nullptr, out);
}

std::vector<uint8_t> minimal_compute(uint32_t version,
                                     std::vector<uint32_t> extra_caps = {}) {
    aurora_spirv13_test::Module m(version);
    m.ins(17, {1});
    for (uint32_t cap : extra_caps) m.ins(17, {cap});
    m.ins(14, {0, 1});
    m.entry_point(5, 5, "main");
    m.ins(16, {5, 17, 1, 1, 1});
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(54, {1, 5, 0, 2});
    m.ins(248, {6});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(7);
    return m.bytes();
}

void test_shader_module_header(Ctx& ctx) {
    // Bad sType / flags / pNext are rejected before header inspection.
    {
        const auto m = minimal_compute(0x00010300u);
        VkShaderModuleCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        ci.codeSize = m.size();
        ci.pCode = reinterpret_cast<const uint32_t*>(m.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo bad = ci;
        bad.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        EXPECT(vkCreateShaderModule(ctx.device, &bad, nullptr, &mod) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "shader module bad sType rejected");
        bad = ci;
        bad.flags = 1;
        EXPECT(vkCreateShaderModule(ctx.device, &bad, nullptr, &mod) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "shader module flags rejected");
        bad = ci;
        bad.pNext = reinterpret_cast<const void*>(&ci);
        EXPECT(vkCreateShaderModule(ctx.device, &bad, nullptr, &mod) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "shader module pNext rejected");
        EXPECT(mod == VK_NULL_HANDLE, "rejected module handle stays null");
    }
    // Non-zero/non-multiple code sizes and null pCode.
    {
        uint32_t word = 0x07230203u;
        VkShaderModule mod = VK_NULL_HANDLE;
        EXPECT(create_shader_module(ctx.device, &word, 0, &mod) ==
                   VK_ERROR_INVALID_SHADER_NV,
               "codeSize 0 rejected");
        EXPECT(create_shader_module(ctx.device, &word, 2, &mod) ==
                   VK_ERROR_INVALID_SHADER_NV,
               "codeSize 2 rejected");
        EXPECT(create_shader_module(ctx.device, &word, 6, &mod) ==
                   VK_ERROR_INVALID_SHADER_NV,
               "codeSize 6 rejected");
        EXPECT(create_shader_module(ctx.device, nullptr, 4, &mod) ==
                   VK_ERROR_INVALID_SHADER_NV,
               "null pCode rejected");
        EXPECT(mod == VK_NULL_HANDLE, "bad-size module handle stays null");
    }
    // Truncated/malformed headers.
    {
        uint32_t header[4] = {0x07230203u, 0x00010300u, 0, 1};
        VkShaderModule mod = VK_NULL_HANDLE;
        EXPECT(create_shader_module(ctx.device, header, sizeof header, &mod) ==
                   VK_ERROR_INVALID_SHADER_NV,
               "4-word truncated header rejected");
        auto good = create_module_header(0x00010300u);
        auto bad = good;
        bad[0] = 0xDEADBEEFu;
        EXPECT(create_shader_module(ctx.device, bad.data(), sizeof bad, &mod) ==
                   VK_ERROR_INVALID_SHADER_NV,
               "bad magic rejected");
        bad = good;
        bad[0] = 0x03022307u;
        EXPECT(create_shader_module(ctx.device, bad.data(), sizeof bad, &mod) ==
                   VK_ERROR_INVALID_SHADER_NV,
               "big-endian magic rejected");
        bad = good;
        bad[1] = 0x00010700u;
        EXPECT(create_shader_module(ctx.device, bad.data(), sizeof bad, &mod) ==
                   VK_ERROR_INVALID_SHADER_NV,
               "SPIR-V 1.7 header rejected");
        bad = good;
        bad[1] = 0x00020000u;
        EXPECT(create_shader_module(ctx.device, bad.data(), sizeof bad, &mod) ==
                   VK_ERROR_INVALID_SHADER_NV,
               "SPIR-V 2.0 header rejected");
        bad = good;
        bad[4] = 1;
        EXPECT(create_shader_module(ctx.device, bad.data(), sizeof bad, &mod) ==
                   VK_ERROR_INVALID_SHADER_NV,
               "non-zero schema rejected");
        bad = good;
        bad[3] = 0;
        EXPECT(create_shader_module(ctx.device, bad.data(), sizeof bad, &mod) ==
                   VK_ERROR_INVALID_SHADER_NV,
               "zero bound rejected");
        EXPECT(mod == VK_NULL_HANDLE, "malformed-header module stays null");
    }
    // Valid SPIR-V 1.3 header accepted (header-only module).
    {
        auto good = create_module_header(0x00010300u);
        VkShaderModule mod = VK_NULL_HANDLE;
        EXPECT(create_shader_module(ctx.device, good.data(), sizeof good, &mod) ==
                   VK_SUCCESS,
               "SPIR-V 1.3 header accepted");
        if (mod) vkDestroyShaderModule(ctx.device, mod, nullptr);
    }
    // All supported SPIR-V versions (1.0..1.6) accepted at module creation.
    for (uint32_t minor = 0; minor <= 6; ++minor) {
        auto h = create_module_header(0x00010000u | (minor << 8));
        VkShaderModule mod = VK_NULL_HANDLE;
        EXPECT(create_shader_module(ctx.device, h.data(), sizeof h, &mod) ==
                   VK_SUCCESS,
               "supported SPIR-V header accepted");
        if (mod) vkDestroyShaderModule(ctx.device, mod, nullptr);
    }
}

void test_pipeline_entry_point_and_capabilities(Ctx& ctx) {
    const auto m = minimal_compute(0x00010300u);
    VkShaderModule module = VK_NULL_HANDLE;
    EXPECT(create_shader_module(ctx.device, m.data(), m.size(), &module) ==
               VK_SUCCESS,
           "compute module created");
    if (!module) return;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    EXPECT(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout) ==
               VK_SUCCESS,
           "pipeline layout created");
    if (!layout) {
        vkDestroyShaderModule(ctx.device, module, nullptr);
        return;
    }
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    EXPECT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                    nullptr, &pipe) == VK_SUCCESS,
           "pipeline with matching entry point name created");
    if (pipe) {
        vkDestroyPipeline(ctx.device, pipe, nullptr);
        pipe = VK_NULL_HANDLE;
    }
    cpi.stage.pName = "not_the_entry";
    EXPECT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                    nullptr, &pipe) ==
               VK_ERROR_INITIALIZATION_FAILED,
           "pipeline with mismatched entry point name rejected");
    EXPECT(pipe == VK_NULL_HANDLE, "rejected pipeline handle stays null");
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, module, nullptr);

    // A Kernel capability is rejected at pipeline compilation, not at module
    // creation (header remains valid).
    {
        const auto bad = minimal_compute(0x00010300u, {6});
        VkShaderModule bad_mod = VK_NULL_HANDLE;
        EXPECT(create_shader_module(ctx.device, bad.data(), bad.size(),
                                    &bad_mod) == VK_SUCCESS,
               "module with unsupported capability created");
        if (!bad_mod) return;
        VkPipelineLayoutCreateInfo lpi{};
        lpi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkPipelineLayout bl = VK_NULL_HANDLE;
        EXPECT(vkCreatePipelineLayout(ctx.device, &lpi, nullptr, &bl) ==
                   VK_SUCCESS,
               "layout for capability-negative created");
        if (bl) {
            VkComputePipelineCreateInfo bc{};
            bc.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            bc.stage.sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            bc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            bc.stage.module = bad_mod;
            bc.stage.pName = "main";
            bc.layout = bl;
            VkPipeline bp = VK_NULL_HANDLE;
            EXPECT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                            &bc, nullptr, &bp) ==
                       VK_ERROR_INITIALIZATION_FAILED,
                   "unsupported Kernel capability rejected at pipeline");
            EXPECT(bp == VK_NULL_HANDLE,
                   "capability-negative pipeline handle null");
            vkDestroyPipelineLayout(ctx.device, bl, nullptr);
        }
        vkDestroyShaderModule(ctx.device, bad_mod, nullptr);
    }
}

struct ProfileCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;

    bool init(uint32_t api_version,
              const std::vector<const char*>& extensions = {}) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = api_version;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS)
            return false;
        uint32_t count = 1;
        if (vkEnumeratePhysicalDevices(instance, &count, &phys) != VK_SUCCESS ||
            !phys)
            return false;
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
        dci.enabledExtensionCount =
            static_cast<uint32_t>(extensions.size());
        dci.ppEnabledExtensionNames =
            extensions.empty() ? nullptr : extensions.data();
        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS)
            return false;
        return device != VK_NULL_HANDLE;
    }
    void destroy() {
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

void test_spirv_version_profiles() {
    auto check_version = [](VkDevice dev, uint32_t version,
                            VkResult want, const char* msg) {
        auto h = create_module_header(version);
        VkShaderModule mod = VK_NULL_HANDLE;
        const VkResult got =
            create_shader_module(dev, h.data(), sizeof h, &mod);
        EXPECT(got == want, msg);
        if (mod) vkDestroyShaderModule(dev, mod, nullptr);
    };
    {
        ProfileCtx p;
        EXPECT(p.init(VK_API_VERSION_1_1), "1.1 profile context");
        if (p.device) {
            check_version(p.device, 0x00010300u, VK_SUCCESS,
                          "1.1 accepts SPIR-V 1.3");
            check_version(p.device, 0x00010400u, VK_ERROR_INVALID_SHADER_NV,
                          "1.1 without VK_KHR_spirv_1_4 rejects SPIR-V 1.4");
            check_version(p.device, 0x00010500u, VK_ERROR_INVALID_SHADER_NV,
                          "1.1 without VK_KHR_spirv_1_4 rejects SPIR-V 1.5");
        }
        p.destroy();
    }
    {
        ProfileCtx p;
        EXPECT(p.init(VK_API_VERSION_1_1,
                      {"VK_KHR_shader_float_controls",
                       "VK_KHR_spirv_1_4"}),
               "1.1 + VK_KHR_spirv_1_4 profile context");
        if (p.device) {
            check_version(p.device, 0x00010400u, VK_SUCCESS,
                          "1.1 + VK_KHR_spirv_1_4 accepts SPIR-V 1.4");
            check_version(p.device, 0x00010500u, VK_ERROR_INVALID_SHADER_NV,
                          "1.1 + VK_KHR_spirv_1_4 rejects SPIR-V 1.5");
        }
        p.destroy();
    }
    {
        ProfileCtx p;
        EXPECT(p.init(VK_API_VERSION_1_2), "1.2 profile context");
        if (p.device) {
            check_version(p.device, 0x00010400u, VK_SUCCESS,
                          "1.2 accepts SPIR-V 1.4");
            check_version(p.device, 0x00010500u, VK_SUCCESS,
                          "1.2 accepts SPIR-V 1.5");
            check_version(p.device, 0x00010600u, VK_ERROR_INVALID_SHADER_NV,
                          "1.2 rejects SPIR-V 1.6");
        }
        p.destroy();
    }
    {
        ProfileCtx p;
        EXPECT(p.init(VK_API_VERSION_1_3), "1.3 profile context");
        if (p.device) {
            check_version(p.device, 0x00010600u, VK_SUCCESS,
                          "1.3 accepts SPIR-V 1.6");
        }
        p.destroy();
    }
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_spirv13_icd: context init failed\n");
        return 1;
    }
    test_shader_module_header(ctx);
    test_pipeline_entry_point_and_capabilities(ctx);
    ctx.destroy();
    test_spirv_version_profiles();
    if (g_failures) {
        std::fprintf(stderr, "test_spirv13_icd: FAIL (%d failures)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_spirv13_icd: PASS\n");
    return 0;
}
