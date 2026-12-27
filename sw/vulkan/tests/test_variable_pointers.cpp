// Bounded VK_KHR_variable_pointers / Vulkan 1.1 variable pointer ICD test.
//
// Runs on the host RefBackend and (through run_variable_pointers_rtl.py) on
// the Verilator RTL SimBackend.  Covers:
//   * VK_KHR_variable_pointers advertisement and truthful
//     VkPhysicalDeviceVariablePointersFeatures / Vulkan11 feature bits;
//     feature-gated pipeline creation (variablePointersStorageBuffer for
//     StorageBuffer pointer values, variablePointers for Workgroup pointer
//     values), promoted Vulkan 1.1 feature chain, and loud rejection of
//     variablePointers without variablePointersStorageBuffer;
//   * StorageBuffer pointer variables (Function + Private), OpLoad/OpStore of
//     pointer values, OpSelect, OpCopyObject, direct pointer function
//     parameters, atomics and guarded LDG/STG including an out-of-range
//     descriptor window;
//   * pointer-valued helper returns (scalar/array), Private pointer variable
//     initializers from module globals, null select, OpPtrAccessChain,
//     OpPtrEqual/OpPtrNotEqual/OpPtrDiff, descriptor-array pointer windows,
//     Function/Private array/struct-of-pointer variables and Private pointer
//     parameters;
//   * Workgroup pointer variables, select/copy/pointer loop phi, pointer
//     helper returns, direct pointer function parameters, LDS/STS/ATOMS,
//     Workgroup barriers and comparisons;
//   * compiler/SPIR-V negative shaders (missing capability, wrong capability,
//     unsupported pointer storage class, Function pointer return, matrix /
//     block-array targets, mixed-buffer select with storage-only capability,
//     OpArrayLength on a variable pointer, unsupported pointer variable
//     storage and Workgroup comparison capability);
//   * an address-free byte dump (AURORA_VP_DUMP) for RefBackend-vs-RTL
//     differential comparison.
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;
std::vector<uint8_t> g_dump;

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

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

uint32_t get_u32(const void* p, size_t off) {
    uint32_t v = 0;
    std::memcpy(&v, static_cast<const uint8_t*>(p) + off, 4);
    return v;
}
void put_u32(void* p, size_t off, uint32_t v) {
    std::memcpy(static_cast<uint8_t*>(p) + off, &v, 4);
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool sim = false;

    void destroy() {
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        pool = VK_NULL_HANDLE;
        command_buffer_reset();
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }
    void command_buffer_reset() { cb = VK_NULL_HANDLE; }

    bool create_instance() {
        const char* backend = std::getenv("AURORA_VK_BACKEND");
        sim = backend && std::strcmp(backend, "sim") == 0;
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: vkCreateInstance\n");
            ++g_failures;
            return false;
        }
        uint32_t count = 1;
        if (vkEnumeratePhysicalDevices(instance, &count, &phys) !=
                VK_SUCCESS ||
            count != 1) {
            std::fprintf(stderr, "FAIL: vkEnumeratePhysicalDevices\n");
            ++g_failures;
            return false;
        }
        return true;
    }

    bool create_device_with(bool enable_vp_sb, bool enable_vp,
                            bool use_v11_struct, bool enable_ext,
                            bool robust, VkDevice* out) {
        VkPhysicalDeviceFeatures core{};
        core.robustBufferAccess = robust ? VK_TRUE : VK_FALSE;
        core.shaderInt64 = VK_TRUE;
        VkPhysicalDeviceVariablePointersFeatures vp{};
        vp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES;
        vp.variablePointersStorageBuffer =
            enable_vp_sb ? VK_TRUE : VK_FALSE;
        vp.variablePointers = enable_vp ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceVulkan11Features v11{};
        v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        v11.variablePointersStorageBuffer =
            enable_vp_sb ? VK_TRUE : VK_FALSE;
        v11.variablePointers = enable_vp ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features = core;
        if (use_v11_struct)
            f2.pNext = &v11;
        else
            f2.pNext = &vp;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* exts[] = {VK_KHR_VARIABLE_POINTERS_EXTENSION_NAME};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = enable_ext ? 1u : 0u;
        dci.ppEnabledExtensionNames = enable_ext ? exts : nullptr;
        dci.pNext = &f2;
        VkResult r = vkCreateDevice(phys, &dci, nullptr, out);
        return r == VK_SUCCESS;
    }

    bool init() {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        if (!create_instance()) return false;
        if (!create_device_with(true, true, false, true, true, &device)) {
            std::fprintf(stderr, "FAIL: main vkCreateDevice\n");
            ++g_failures;
            return false;
        }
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
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool make_buffer(Ctx& ctx, VkDeviceSize size, Buffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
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

struct PipelineState {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
};

void destroy_state(Ctx& ctx, PipelineState* s) {
    if (s->pool) vkDestroyDescriptorPool(ctx.device, s->pool, nullptr);
    if (s->pipeline) vkDestroyPipeline(ctx.device, s->pipeline, nullptr);
    if (s->layout) vkDestroyPipelineLayout(ctx.device, s->layout, nullptr);
    if (s->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, s->set_layout, nullptr);
    *s = PipelineState{};
}

VkResult create_compute_pipeline_raw(
    Ctx& ctx, const std::vector<uint8_t>& spv, uint32_t binding_count,
    VkDescriptorSetLayout* out_sl, VkPipelineLayout* out_pl,
    VkPipeline* out_pipe,
    const std::vector<uint32_t>* binding_counts = nullptr) {
    if (spv.empty()) return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorSetLayoutBinding binds[4]{};
    for (uint32_t i = 0; i < binding_count; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount =
            binding_counts && i < binding_counts->size()
                ? (*binding_counts)[i]
                : 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = binding_count;
    sli.pBindings = binds;
    VkResult r =
        vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr, out_sl);
    if (r != VK_SUCCESS) return r;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = out_sl;
    r = vkCreatePipelineLayout(ctx.device, &pli, nullptr, out_pl);
    if (r != VK_SUCCESS) return r;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    r = vkCreateShaderModule(ctx.device, &smi, nullptr, &module);
    if (r != VK_SUCCESS) return r;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = *out_pl;
    r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi, nullptr,
                                 out_pipe);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    return r;
}

VkResult create_graphics_pipeline_raw(Ctx& ctx, VkRenderPass rp,
                                      const std::vector<uint8_t>& vs,
                                      const std::vector<uint8_t>& fs,
                                      VkPipelineLayout* out_pl,
                                      VkPipeline* out_pipe) {
    if (vs.empty() || fs.empty()) return VK_ERROR_INITIALIZATION_FAILED;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkResult r = vkCreatePipelineLayout(ctx.device, &pli, nullptr, out_pl);
    if (r != VK_SUCCESS) return r;
    auto make_module = [&](const std::vector<uint8_t>& spv,
                           VkShaderModule* out) -> VkResult {
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        return vkCreateShaderModule(ctx.device, &smi, nullptr, out);
    };
    VkShaderModule vmod = VK_NULL_HANDLE, fmod = VK_NULL_HANDLE;
    r = make_module(vs, &vmod);
    if (r == VK_SUCCESS) r = make_module(fs, &fmod);
    if (r == VK_SUCCESS) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vmod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fmod;
        stages[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{};
        vp.width = 1.0f;
        vp.height = 1.0f;
        vp.maxDepth = 1.0f;
        VkRect2D sc{{0, 0}, {1, 1}};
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
        VkPipelineColorBlendAttachmentState att{};
        att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                             VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT |
                             VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments = &att;
        VkGraphicsPipelineCreateInfo gpi{};
        gpi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpi.stageCount = 2;
        gpi.pStages = stages;
        gpi.pVertexInputState = &vi;
        gpi.pInputAssemblyState = &ia;
        gpi.pViewportState = &vps;
        gpi.pRasterizationState = &rs;
        gpi.pMultisampleState = &ms;
        gpi.pColorBlendState = &cb;
        gpi.layout = *out_pl;
        gpi.renderPass = rp;
        gpi.subpass = 0;
        r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gpi,
                                      nullptr, out_pipe);
    }
    if (vmod) vkDestroyShaderModule(ctx.device, vmod, nullptr);
    if (fmod) vkDestroyShaderModule(ctx.device, fmod, nullptr);
    return r;
}

VkRenderPass create_simple_render_pass(Ctx& ctx) {
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (vkCreateRenderPass(ctx.device, &rpci, nullptr, &rp) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return rp;
}

bool setup_pipeline(Ctx& ctx, const std::vector<uint8_t>& spv,
                    uint32_t binding_count, PipelineState* s,
                    const std::vector<uint32_t>* binding_counts = nullptr) {
    VkResult r = create_compute_pipeline_raw(
        ctx, spv, binding_count, &s->set_layout, &s->layout, &s->pipeline,
        binding_counts);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: variable pointer pipeline rejected (%d)\n",
                     static_cast<int>(r));
        ++g_failures;
        return false;
    }
    uint32_t pool_count = 0;
    for (uint32_t i = 0; i < binding_count; ++i)
        pool_count += binding_counts && i < binding_counts->size()
                          ? (*binding_counts)[i]
                          : 1u;
    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = pool_count;
    VkDescriptorPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pi.maxSets = 1;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &pi, nullptr, &s->pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = s->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &s->set_layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &s->set));
    return true;
}

void bind_storage_buffers(Ctx& ctx, VkDescriptorSet set,
                          const std::vector<VkDescriptorBufferInfo>& infos) {
    std::vector<VkWriteDescriptorSet> writes(infos.size());
    for (size_t i = 0; i < infos.size(); ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(ctx.device,
                           static_cast<uint32_t>(writes.size()),
                           writes.data(), 0, nullptr);
}

bool dispatch(Ctx& ctx, PipelineState& s) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout,
                            0, 1, &s.set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: dispatch submit -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return false;
    }
    if (vkQueueWaitIdle(ctx.queue) != VK_SUCCESS) return false;
    return true;
}

bool test_features(Ctx& ctx) {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false;
    uint32_t spec_version = 0;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName,
                        VK_KHR_VARIABLE_POINTERS_EXTENSION_NAME) == 0) {
            found = true;
            spec_version = e.specVersion;
        }
    }
    EXPECT(found, "VK_KHR_variable_pointers advertised");
    EXPECT(spec_version == VK_KHR_VARIABLE_POINTERS_SPEC_VERSION,
           "VK_KHR_variable_pointers advertises spec version 1");

    VkPhysicalDeviceVariablePointersFeatures vp{};
    vp.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES;
    VkPhysicalDeviceVulkan11Features v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &vp;
    vp.pNext = &v11;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(vp.variablePointersStorageBuffer == VK_TRUE &&
               vp.variablePointers == VK_TRUE,
           "standalone variablePointers features advertised");
    EXPECT(v11.variablePointersStorageBuffer == VK_TRUE &&
               v11.variablePointers == VK_TRUE,
           "Vulkan 1.1 aggregate variablePointers features advertised");

    // variablePointers requires variablePointersStorageBuffer.
    VkDevice bad = VK_NULL_HANDLE;
    EXPECT(!ctx.create_device_with(false, true, false, true, true, &bad),
           "variablePointers without storageBuffer feature rejected");
    if (bad) vkDestroyDevice(bad, nullptr);
    bad = VK_NULL_HANDLE;
    EXPECT(!ctx.create_device_with(false, true, true, true, true, &bad),
           "Vulkan 1.1 variablePointers without storageBuffer rejected");
    if (bad) vkDestroyDevice(bad, nullptr);

    // Without either feature enabled, both pointer kernels are gated loudly.
    {
        Ctx off;
        off.instance = ctx.instance;
        off.phys = ctx.phys;
        off.sim = ctx.sim;
        if (off.create_device_with(false, false, false, true, true,
                                   &off.device)) {
            off.instance = VK_NULL_HANDLE;  // shared with ctx
            const std::vector<uint8_t> sb_spv =
                read_file(std::string(AURORA_SPV_DIR) + "/varptr_storage.spv");
            const std::vector<uint8_t> wg_spv =
                read_file(std::string(AURORA_SPV_DIR) +
                          "/varptr_workgroup.spv");
            VkDescriptorSetLayout sl = VK_NULL_HANDLE;
            VkPipelineLayout pl = VK_NULL_HANDLE;
            VkPipeline pipe = VK_NULL_HANDLE;
            VkResult r =
                create_compute_pipeline_raw(off, sb_spv, 2, &sl, &pl, &pipe);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
                   "StorageBuffer pointer shader gated by feature");
            if (pipe) vkDestroyPipeline(off.device, pipe, nullptr);
            if (pl) vkDestroyPipelineLayout(off.device, pl, nullptr);
            if (sl) vkDestroyDescriptorSetLayout(off.device, sl, nullptr);
            sl = VK_NULL_HANDLE;
            pl = VK_NULL_HANDLE;
            pipe = VK_NULL_HANDLE;
            r = create_compute_pipeline_raw(off, wg_spv, 1, &sl, &pl, &pipe);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
                   "Workgroup pointer shader gated by feature");
            if (pipe) vkDestroyPipeline(off.device, pipe, nullptr);
            if (pl) vkDestroyPipelineLayout(off.device, pl, nullptr);
            if (sl) vkDestroyDescriptorSetLayout(off.device, sl, nullptr);
            off.destroy();
        } else {
            EXPECT(false, "create device without variable pointers");
        }
    }

    // StorageBuffer-only feature accepts storage pointer shaders and rejects
    // Workgroup pointer shaders loudly.
    {
        Ctx off;
        off.instance = ctx.instance;
        off.phys = ctx.phys;
        off.sim = ctx.sim;
        if (off.create_device_with(true, false, false, true, true,
                                   &off.device)) {
            off.instance = VK_NULL_HANDLE;
            const std::vector<uint8_t> sb_spv =
                read_file(std::string(AURORA_SPV_DIR) + "/varptr_storage.spv");
            const std::vector<uint8_t> wg_spv =
                read_file(std::string(AURORA_SPV_DIR) +
                          "/varptr_workgroup.spv");
            VkDescriptorSetLayout sl = VK_NULL_HANDLE;
            VkPipelineLayout pl = VK_NULL_HANDLE;
            VkPipeline pipe = VK_NULL_HANDLE;
            VkResult r =
                create_compute_pipeline_raw(off, sb_spv, 2, &sl, &pl, &pipe);
            EXPECT(r == VK_SUCCESS,
                   "StorageBuffer pointer shader accepted with storage-only "
                   "feature");
            if (pipe) vkDestroyPipeline(off.device, pipe, nullptr);
            if (pl) vkDestroyPipelineLayout(off.device, pl, nullptr);
            if (sl) vkDestroyDescriptorSetLayout(off.device, sl, nullptr);
            sl = VK_NULL_HANDLE;
            pl = VK_NULL_HANDLE;
            pipe = VK_NULL_HANDLE;
            r = create_compute_pipeline_raw(off, wg_spv, 1, &sl, &pl, &pipe);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
                   "Workgroup pointer shader requires variablePointers");
            if (pipe) vkDestroyPipeline(off.device, pipe, nullptr);
            if (pl) vkDestroyPipelineLayout(off.device, pl, nullptr);
            if (sl) vkDestroyDescriptorSetLayout(off.device, sl, nullptr);
            off.destroy();
        } else {
            EXPECT(false, "create storage-only feature device");
        }
    }

    // Promoted Vulkan 1.1 feature struct enables both without extension name.
    {
        Ctx off;
        off.instance = ctx.instance;
        off.phys = ctx.phys;
        off.sim = ctx.sim;
        if (off.create_device_with(true, true, true, false, true,
                                   &off.device)) {
            off.instance = VK_NULL_HANDLE;
            const std::vector<uint8_t> wg_spv =
                read_file(std::string(AURORA_SPV_DIR) +
                          "/varptr_workgroup.spv");
            VkDescriptorSetLayout sl = VK_NULL_HANDLE;
            VkPipelineLayout pl = VK_NULL_HANDLE;
            VkPipeline pipe = VK_NULL_HANDLE;
            VkResult r =
                create_compute_pipeline_raw(off, wg_spv, 1, &sl, &pl, &pipe);
            EXPECT(r == VK_SUCCESS,
                   "Vulkan 1.1 aggregate feature enables Workgroup pointers");
            if (pipe) vkDestroyPipeline(off.device, pipe, nullptr);
            if (pl) vkDestroyPipelineLayout(off.device, pl, nullptr);
            if (sl) vkDestroyDescriptorSetLayout(off.device, sl, nullptr);
            off.destroy();
        } else {
            EXPECT(false, "create Vulkan 1.1 feature device");
        }
    }

    // Graphics-stage variable pointers are gated by the same feature bits.
    {
        const std::vector<uint8_t> vs =
            read_file(std::string(AURORA_SPV_DIR) +
                      "/varptr_bad_graphics.spv");
        const std::vector<uint8_t> fs =
            read_file(std::string(AURORA_SPV_DIR) +
                      "/varptr_graphics_frag.spv");
        EXPECT(!vs.empty() && !fs.empty(),
               "graphics variable-pointer shaders present");
        if (!vs.empty() && !fs.empty()) {
            VkRenderPass rp = create_simple_render_pass(ctx);
            EXPECT(rp != VK_NULL_HANDLE, "graphics render pass created");
            if (rp) {
                VkPipelineLayout pl = VK_NULL_HANDLE;
                VkPipeline pipe = VK_NULL_HANDLE;
                VkResult r = create_graphics_pipeline_raw(ctx, rp, vs, fs,
                                                          &pl, &pipe);
                EXPECT(r == VK_SUCCESS,
                       "graphics variable-pointer pipeline accepted when "
                       "feature enabled");
                if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
                if (pl) vkDestroyPipelineLayout(ctx.device, pl, nullptr);
                vkDestroyRenderPass(ctx.device, rp, nullptr);
            }
            Ctx off;
            off.instance = ctx.instance;
            off.phys = ctx.phys;
            off.sim = ctx.sim;
            if (off.create_device_with(false, false, false, true, true,
                                       &off.device)) {
                off.instance = VK_NULL_HANDLE;
                VkRenderPass off_rp = create_simple_render_pass(off);
                if (off_rp) {
                    VkPipelineLayout pl = VK_NULL_HANDLE;
                    VkPipeline pipe = VK_NULL_HANDLE;
                    VkResult r = create_graphics_pipeline_raw(
                        off, off_rp, vs, fs, &pl, &pipe);
                    EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
                           "graphics variable-pointer pipeline gated by "
                           "feature");
                    if (pipe) vkDestroyPipeline(off.device, pipe, nullptr);
                    if (pl) vkDestroyPipelineLayout(off.device, pl, nullptr);
                    vkDestroyRenderPass(off.device, off_rp, nullptr);
                } else {
                    EXPECT(false, "off-device render pass created");
                }
                off.destroy();
            } else {
                EXPECT(false, "create device without variable pointers for "
                              "graphics gating");
            }
        }
    }

    // Malformed/unsupported variable-pointer SPIR-V shaders fail loudly at
    // pipeline creation.
    for (const char* name : {"varptr_bad_missing_cap.spv",
                             "varptr_bad_workgroup_cap.spv",
                             "varptr_bad_storage_class.spv",
                             "varptr_bad_return.spv",
                             "varptr_bad_ptr_convert.spv",
                             "varptr_bad_matrix.spv",
                             "varptr_bad_block_array.spv",
                             "varptr_bad_mixed_storage_cap.spv",
                             "varptr_bad_arraylength_varptr.spv",
                             "varptr_bad_workgroup_compare_cap.spv",
                             "varptr_bad_ptr_var_storage.spv",
                             "varptr_bad_matrix_ptrchain.spv",
                             "varptr_bad_struct_copy.spv"}) {
        const std::vector<uint8_t> spv =
            read_file(std::string(AURORA_SPV_DIR) + "/" + name);
        EXPECT(!spv.empty(), (std::string("present: ") + name).c_str());
        if (spv.empty()) continue;
        VkDescriptorSetLayout sl = VK_NULL_HANDLE;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult r = create_compute_pipeline_raw(ctx, spv, 2, &sl, &pl, &pipe);
        EXPECT(r != VK_SUCCESS,
               (std::string("variable-pointer negative rejected: ") + name)
                   .c_str());
        if (pipe) vkDestroyPipeline(ctx.device, pipe, nullptr);
        if (pl) vkDestroyPipelineLayout(ctx.device, pl, nullptr);
        if (sl) vkDestroyDescriptorSetLayout(ctx.device, sl, nullptr);
    }

    if (g_failures == 0)
        std::printf("VariablePointers API: extension/feature gating ok\n");
    return g_failures == 0;
}

bool test_storage(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/varptr_storage.spv");
    EXPECT(!spv.empty(), "varptr_storage.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer data{}, out{};
    bool ok = setup_pipeline(ctx, spv, 2, &s) &&
              make_buffer(ctx, 64, &data) && make_buffer(ctx, 32, &out);
    if (ok) {
        for (uint32_t i = 0; i < 16; ++i)
            put_u32(data.mapped, 4 * i, 100u + i);
        VkDescriptorBufferInfo info[2] = {
            {data.buffer, 0, VK_WHOLE_SIZE},
            {out.buffer, 0, VK_WHOLE_SIZE},
        };
        bind_storage_buffers(ctx, s.set, {info[0], info[1]});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        uint32_t vals[16];
        for (uint32_t i = 0; i < 16; ++i) vals[i] = 100u + i;
        bool match = true;
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const bool odd = (lane & 1u) != 0;
            const uint32_t idx = odd ? lane : (lane + 8u);
            vals[idx] = vals[idx] * 2u + 7u;
            const uint32_t got = get_u32(out.mapped, 4 * lane);
            if (got != vals[idx]) match = false;
        }
        for (uint32_t i = 0; i < 16; ++i)
            if (get_u32(data.mapped, 4 * i) != vals[i]) match = false;
        EXPECT(match, "VariablePointers storage pointer operations exact");
        if (match) {
            const uint8_t* dp = static_cast<const uint8_t*>(data.mapped);
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), dp, dp + 64);
            g_dump.insert(g_dump.end(), op, op + 32);
            std::printf("VariablePointers storage: pointer variables/select/"
                        "copy/private/function param/atomic exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &data);
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_storage_phi(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/varptr_storage_phi.spv");
    EXPECT(!spv.empty(), "varptr_storage_phi.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer data{}, out{};
    bool ok = setup_pipeline(ctx, spv, 2, &s) &&
              make_buffer(ctx, 64, &data) && make_buffer(ctx, 32, &out);
    if (ok) {
        for (uint32_t i = 0; i < 16; ++i)
            put_u32(data.mapped, 4 * i, 100u + i);
        VkDescriptorBufferInfo info[2] = {
            {data.buffer, 0, VK_WHOLE_SIZE},
            {out.buffer, 0, VK_WHOLE_SIZE},
        };
        bind_storage_buffers(ctx, s.set, {info[0], info[1]});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        bool match = true;
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const uint32_t want = (100u + lane) + (100u + lane + 8u);
            if (get_u32(out.mapped, 4 * lane) != want) match = false;
            if (get_u32(data.mapped, 4 * lane) != 100u + lane) match = false;
        }
        EXPECT(match, "VariablePointers storage pointer phi loop exact");
        if (match) {
            const uint8_t* dp = static_cast<const uint8_t*>(data.mapped);
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), dp, dp + 64);
            g_dump.insert(g_dump.end(), op, op + 32);
            std::printf("VariablePointers storage phi: pointer loop phi "
                        "exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &data);
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_guarded(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/varptr_guarded.spv");
    EXPECT(!spv.empty(), "varptr_guarded.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer data{}, out{};
    bool ok = setup_pipeline(ctx, spv, 2, &s) &&
              make_buffer(ctx, 64, &data) && make_buffer(ctx, 32, &out);
    if (ok) {
        for (uint32_t i = 0; i < 16; ++i)
            put_u32(data.mapped, 4 * i, 100u + i);
        VkDescriptorBufferInfo info[2] = {
            {data.buffer, 0, 16},  // descriptor window only covers 16 bytes
            {out.buffer, 0, VK_WHOLE_SIZE},
        };
        bind_storage_buffers(ctx, s.set, {info[0], info[1]});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        uint32_t vals[16];
        for (uint32_t i = 0; i < 16; ++i) vals[i] = 100u + i;
        bool match = true;
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const bool odd = (lane & 1u) != 0;
            const uint32_t idx = odd ? (lane + 4u) : lane;
            const bool in_range = idx < 4u;  // 16 bytes = 4 uint elements
            const uint32_t v1 = in_range ? vals[idx] : 0u;
            const uint32_t v2 = v1 + lane;
            if (in_range) vals[idx] = v2;
            const uint32_t v3 = in_range ? vals[idx] : 0u;
            if (get_u32(out.mapped, 4 * lane) != v1 + v3) match = false;
        }
        for (uint32_t i = 0; i < 16; ++i)
            if (get_u32(data.mapped, 4 * i) != vals[i]) match = false;
        EXPECT(match, "VariablePointers robust guarded LDG/STG window exact");
        if (match) {
            const uint8_t* dp = static_cast<const uint8_t*>(data.mapped);
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), dp, dp + 64);
            g_dump.insert(g_dump.end(), op, op + 32);
            std::printf("VariablePointers guarded: robust LDG/STG window "
                        "exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &data);
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_workgroup(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/varptr_workgroup.spv");
    EXPECT(!spv.empty(), "varptr_workgroup.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer out{};
    bool ok = setup_pipeline(ctx, spv, 1, &s) &&
              make_buffer(ctx, 32, &out);
    if (ok) {
        VkDescriptorBufferInfo info{out.buffer, 0, VK_WHOLE_SIZE};
        bind_storage_buffers(ctx, s.set, {info});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        bool match = true;
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const bool odd = (lane & 1u) != 0;
            uint32_t v0 = lane + 1u;
            uint32_t v1 = lane + 9u;
            auto helper = [](uint32_t x) { return x + x + 7u; };
            if (odd)
                v0 = helper(v0);
            else
                v1 = helper(v1);
            v0 = helper(v0);
            const uint32_t want = v0 + v1;
            if (get_u32(out.mapped, 4 * lane) != want) match = false;
        }
        EXPECT(match, "VariablePointers workgroup pointer operations exact");
        if (match) {
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), op, op + 32);
            std::printf("VariablePointers workgroup: pointer variables/select/"
                        "copy/phi/barrier/atomics exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_spec_returns(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/varptr_spec_returns.spv");
    EXPECT(!spv.empty(), "varptr_spec_returns.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer data{}, out{};
    bool ok = setup_pipeline(ctx, spv, 2, &s) &&
              make_buffer(ctx, 128, &data) && make_buffer(ctx, 192, &out);
    if (ok) {
        for (uint32_t i = 0; i < 16; ++i) {
            put_u32(data.mapped, 4 * i, 100u + i);
            put_u32(data.mapped, 64 + 4 * i, 200u + i);
        }
        VkDescriptorBufferInfo info[2] = {
            {data.buffer, 0, VK_WHOLE_SIZE},
            {out.buffer, 0, VK_WHOLE_SIZE},
        };
        bind_storage_buffers(ctx, s.set, {info[0], info[1]});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        bool match = true;
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const bool odd = (lane & 1u) != 0;
            const uint32_t want[2] = {odd ? 108u + lane : 100u + lane,
                                      100u + lane};
            for (uint32_t k = 0; k < 2; ++k)
                if (get_u32(out.mapped, 4 * (lane * 2 + k)) != want[k])
                    match = false;
        }
        EXPECT(match, "VariablePointers pointer return/null select exact");
        if (match) {
            const uint8_t* dp = static_cast<const uint8_t*>(data.mapped);
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), dp, dp + 128);
            g_dump.insert(g_dump.end(), op, op + 64);
            std::printf("VariablePointers spec returns: pointer return/null/"
                        "select exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &data);
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_spec_returns_array(Ctx& ctx) {
    const std::vector<uint8_t> spv = read_file(
        std::string(AURORA_SPV_DIR) + "/varptr_spec_returns_array.spv");
    EXPECT(!spv.empty(), "varptr_spec_returns_array.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer data{}, out{};
    bool ok = setup_pipeline(ctx, spv, 2, &s) &&
              make_buffer(ctx, 128, &data) && make_buffer(ctx, 96, &out);
    if (ok) {
        for (uint32_t i = 0; i < 16; ++i) {
            put_u32(data.mapped, 4 * i, 100u + i);
            put_u32(data.mapped, 64 + 4 * i, 200u + i);
        }
        VkDescriptorBufferInfo info[2] = {
            {data.buffer, 0, VK_WHOLE_SIZE},
            {out.buffer, 0, VK_WHOLE_SIZE},
        };
        bind_storage_buffers(ctx, s.set, {info[0], info[1]});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        bool match = true;
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const bool odd = (lane & 1u) != 0;
            const uint32_t want[2] = {odd ? 200u + lane : 100u + lane,
                                      200u + lane};
            for (uint32_t k = 0; k < 2; ++k)
                if (get_u32(out.mapped, 4 * (lane * 2 + k)) != want[k])
                    match = false;
        }
        EXPECT(match,
               "VariablePointers array pointer return/private init exact");
        if (match) {
            const uint8_t* dp = static_cast<const uint8_t*>(data.mapped);
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), dp, dp + 128);
            g_dump.insert(g_dump.end(), op, op + 64);
            std::printf("VariablePointers spec array returns: pointer-to-"
                        "array return/private init exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &data);
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_spec_private_param(Ctx& ctx) {
    const std::vector<uint8_t> spv = read_file(
        std::string(AURORA_SPV_DIR) + "/varptr_spec_private_param.spv");
    EXPECT(!spv.empty(), "varptr_spec_private_param.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer out{};
    bool ok = setup_pipeline(ctx, spv, 1, &s) &&
              make_buffer(ctx, 16, &out);
    if (ok) {
        VkDescriptorBufferInfo info{out.buffer, 0, VK_WHOLE_SIZE};
        bind_storage_buffers(ctx, s.set, {info});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        uint32_t bits = 0;
        std::memcpy(&bits, out.mapped, 4);
        uint32_t want_bits = 0;
        const float want = 2.0f;
        std::memcpy(&want_bits, &want, 4);
        const bool match = bits == want_bits;
        EXPECT(match, "VariablePointers Private pointer parameter exact");
        if (match) {
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), op, op + 4);
            std::printf("VariablePointers spec private param: Private pointer "
                        "parameter/shared global exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_spec_workgroup_returns(Ctx& ctx) {
    const std::vector<uint8_t> spv = read_file(
        std::string(AURORA_SPV_DIR) + "/varptr_spec_workgroup_returns.spv");
    EXPECT(!spv.empty(), "varptr_spec_workgroup_returns.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer out{};
    bool ok = setup_pipeline(ctx, spv, 1, &s) &&
              make_buffer(ctx, 128, &out);
    if (ok) {
        VkDescriptorBufferInfo info{out.buffer, 0, VK_WHOLE_SIZE};
        bind_storage_buffers(ctx, s.set, {info});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        bool match = true;
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const bool odd = (lane & 1u) != 0;
            const uint32_t want[4] = {
                odd ? lane + 9u : lane + 1u,
                lane < 7 ? lane + 2u : 9u,
                lane + 1u,
                lane + 9u};
            for (uint32_t k = 0; k < 4; ++k)
                if (get_u32(out.mapped, 4 * (lane * 4 + k)) != want[k])
                    match = false;
        }
        EXPECT(match, "VariablePointers workgroup pointer return/init exact");
        if (match) {
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), op, op + 128);
            std::printf("VariablePointers spec workgroup returns: workgroup "
                        "pointer return/init/phi/ptrchain exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_spec_desc_array(Ctx& ctx) {
    const std::vector<uint8_t> spv = read_file(
        std::string(AURORA_SPV_DIR) + "/varptr_spec_desc_array.spv");
    EXPECT(!spv.empty(), "varptr_spec_desc_array.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer data0{}, data1{}, out{};
    const std::vector<uint32_t> counts = {2, 1};
    bool ok = setup_pipeline(ctx, spv, 2, &s, &counts) &&
              make_buffer(ctx, 16, &data0) &&
              make_buffer(ctx, 16, &data1) && make_buffer(ctx, 32, &out);
    if (ok) {
        put_u32(data0.mapped, 0, 111u);
        put_u32(data1.mapped, 0, 222u);
        VkDescriptorBufferInfo infos[3] = {
            {data0.buffer, 0, VK_WHOLE_SIZE},
            {data1.buffer, 0, VK_WHOLE_SIZE},
            {out.buffer, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = s.set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 2;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &infos[0];
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = s.set;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &infos[2];
        vkUpdateDescriptorSets(ctx.device, 2, writes, 0, nullptr);
        ok = dispatch(ctx, s);
    }
    if (ok) {
        bool match = true;
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const uint32_t want = (lane & 1u) ? 222u : 111u;
            if (get_u32(out.mapped, 4 * lane) != want) match = false;
        }
        EXPECT(match, "VariablePointers descriptor-array pointer window exact");
        if (match) {
            const uint8_t* d0 = static_cast<const uint8_t*>(data0.mapped);
            const uint8_t* d1 = static_cast<const uint8_t*>(data1.mapped);
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), d0, d0 + 16);
            g_dump.insert(g_dump.end(), d1, d1 + 16);
            g_dump.insert(g_dump.end(), op, op + 32);
            std::printf("VariablePointers spec descriptor array: per-element "
                        "pointer robust window exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &data0);
    destroy_buffer(ctx, &data1);
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_spec_compare(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/varptr_spec_compare.spv");
    EXPECT(!spv.empty(), "varptr_spec_compare.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer data{}, out{};
    bool ok = setup_pipeline(ctx, spv, 2, &s) &&
              make_buffer(ctx, 64, &data) && make_buffer(ctx, 320, &out);
    if (ok) {
        VkDescriptorBufferInfo info[2] = {
            {data.buffer, 0, VK_WHOLE_SIZE},
            {out.buffer, 0, VK_WHOLE_SIZE},
        };
        bind_storage_buffers(ctx, s.set, {info[0], info[1]});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        const uint32_t want[10] = {1u, 0u, 1u, 8u, 0xFFFFFFF8u,
                                   0u, 1u, 1u, 8u, 0xFFFFFFF8u};
        bool match = true;
        for (uint32_t lane = 0; lane < 8; ++lane)
            for (uint32_t k = 0; k < 10; ++k)
                if (get_u32(out.mapped, 4 * (lane * 10 + k)) != want[k])
                    match = false;
        EXPECT(match, "VariablePointers pointer compare/diff exact");
        if (match) {
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), op, op + 320);
            std::printf("VariablePointers spec compare: OpPtrEqual/NotEqual/"
                        "Diff storage+workgroup exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &data);
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_spec_agg_ptr(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/varptr_spec_agg_ptr.spv");
    EXPECT(!spv.empty(), "varptr_spec_agg_ptr.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer data{}, out{};
    bool ok = setup_pipeline(ctx, spv, 2, &s) &&
              make_buffer(ctx, 64, &data) && make_buffer(ctx, 128, &out);
    if (ok) {
        for (uint32_t i = 0; i < 16; ++i)
            put_u32(data.mapped, 4 * i, 100u + i);
        VkDescriptorBufferInfo info[2] = {
            {data.buffer, 0, VK_WHOLE_SIZE},
            {out.buffer, 0, VK_WHOLE_SIZE},
        };
        bind_storage_buffers(ctx, s.set, {info[0], info[1]});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        bool match = true;
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const uint32_t want[4] = {100u + lane, 108u + lane, 100u + lane,
                                      108u + lane};
            for (uint32_t k = 0; k < 4; ++k)
                if (get_u32(out.mapped, 4 * (lane * 4 + k)) != want[k])
                    match = false;
        }
        EXPECT(match, "VariablePointers aggregate pointer variables exact");
        if (match) {
            const uint8_t* dp = static_cast<const uint8_t*>(data.mapped);
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), dp, dp + 64);
            g_dump.insert(g_dump.end(), op, op + 128);
            std::printf("VariablePointers spec aggregate pointers: array/"
                        "struct pointer variables exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &data);
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_spec_struct_copy(Ctx& ctx) {
    const std::vector<uint8_t> spv = read_file(
        std::string(AURORA_SPV_DIR) + "/varptr_spec_struct_copy.spv");
    EXPECT(!spv.empty(), "varptr_spec_struct_copy.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer data{}, out{};
    bool ok = setup_pipeline(ctx, spv, 2, &s) &&
              make_buffer(ctx, 32, &data) && make_buffer(ctx, 48, &out);
    if (ok) {
        const uint32_t vals[8] = {10u, 11u, 12u, 13u, 20u, 21u, 22u, 23u};
        for (uint32_t i = 0; i < 8; ++i)
            put_u32(data.mapped, 4 * i, vals[i]);
        VkDescriptorBufferInfo info[2] = {
            {data.buffer, 0, VK_WHOLE_SIZE},
            {out.buffer, 0, VK_WHOLE_SIZE},
        };
        bind_storage_buffers(ctx, s.set, {info[0], info[1]});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        const uint32_t want[12] = {10u, 11u, 12u, 13u, 10u, 11u, 12u, 13u,
                                   3u,  4u,  3u,  4u};
        bool match = true;
        for (uint32_t i = 0; i < 12; ++i)
            if (get_u32(out.mapped, 4 * i) != want[i]) match = false;
        EXPECT(match, "VariablePointers struct copy/constants exact");
        if (match) {
            const uint8_t* dp = static_cast<const uint8_t*>(data.mapped);
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), dp, dp + 32);
            g_dump.insert(g_dump.end(), op, op + 48);
            std::printf("VariablePointers spec struct copy: struct constant/"
                        "load/store/OpCopyMemory exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &data);
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_spec_desc_array_select(Ctx& ctx) {
    const std::vector<uint8_t> spv = read_file(
        std::string(AURORA_SPV_DIR) +
        "/varptr_spec_desc_array_select.spv");
    EXPECT(!spv.empty(), "varptr_spec_desc_array_select.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer in0[2]{}, in1[2]{}, out{};
    const std::vector<uint32_t> counts = {2, 2, 1};
    bool ok = setup_pipeline(ctx, spv, 3, &s, &counts);
    for (uint32_t i = 0; ok && i < 2; ++i) {
        ok = make_buffer(ctx, 16, &in0[i]) &&
             make_buffer(ctx, 16, &in1[i]);
    }
    if (ok) ok = make_buffer(ctx, 32, &out);
    if (ok) {
        put_u32(in0[0].mapped, 0, 100u);
        put_u32(in0[1].mapped, 0, 101u);
        put_u32(in1[0].mapped, 0, 200u);
        put_u32(in1[1].mapped, 0, 201u);
        VkDescriptorBufferInfo d0[2] = {
            {in0[0].buffer, 0, VK_WHOLE_SIZE},
            {in0[1].buffer, 0, VK_WHOLE_SIZE},
        };
        VkDescriptorBufferInfo d1[2] = {
            {in1[0].buffer, 0, VK_WHOLE_SIZE},
            {in1[1].buffer, 0, VK_WHOLE_SIZE},
        };
        VkDescriptorBufferInfo d2{out.buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[3]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = s.set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 2;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = d0;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = s.set;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 2;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = d1;
        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = s.set;
        writes[2].dstBinding = 2;
        writes[2].descriptorCount = 1;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[2].pBufferInfo = &d2;
        vkUpdateDescriptorSets(ctx.device, 3, writes, 0, nullptr);
        ok = dispatch(ctx, s);
    }
    if (ok) {
        const uint32_t want[8] = {100u, 200u, 101u, 201u,
                                  100u, 200u, 101u, 201u};
        bool match = true;
        for (uint32_t i = 0; i < 8; ++i)
            if (get_u32(out.mapped, 4 * i) != want[i]) match = false;
        EXPECT(match, "VariablePointers descriptor-array pointer select exact");
        if (match) {
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), op, op + 32);
            std::printf("VariablePointers spec descriptor array select: "
                        "selected descriptor-array pointer exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    for (uint32_t i = 0; i < 2; ++i) {
        destroy_buffer(ctx, &in0[i]);
        destroy_buffer(ctx, &in1[i]);
    }
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_spec_wg_null(Ctx& ctx) {
    const std::vector<uint8_t> spv = read_file(
        std::string(AURORA_SPV_DIR) + "/varptr_spec_wg_null.spv");
    EXPECT(!spv.empty(), "varptr_spec_wg_null.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer out{};
    bool ok = setup_pipeline(ctx, spv, 1, &s) && make_buffer(ctx, 40, &out);
    if (ok) {
        VkDescriptorBufferInfo info{out.buffer, 0, VK_WHOLE_SIZE};
        bind_storage_buffers(ctx, s.set, {info});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        const uint32_t want[10] = {0u, 1u, 0u, 1u, 1u,
                                   1u, 1u, 1u, 1u, 1u};
        bool match = true;
        for (uint32_t i = 0; i < 10; ++i)
            if (get_u32(out.mapped, 4 * i) != want[i]) match = false;
        EXPECT(match, "VariablePointers workgroup null compare/select exact");
        if (match) {
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), op, op + 40);
            std::printf("VariablePointers spec workgroup null: null "
                        "comparison/select exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

bool test_spec_loop_compare(Ctx& ctx) {
    const std::vector<uint8_t> spv = read_file(
        std::string(AURORA_SPV_DIR) + "/varptr_spec_loop_compare.spv");
    EXPECT(!spv.empty(), "varptr_spec_loop_compare.spv present");
    if (spv.empty()) return false;
    PipelineState s;
    Buffer data{}, out{};
    bool ok = setup_pipeline(ctx, spv, 2, &s) &&
              make_buffer(ctx, 64, &data) && make_buffer(ctx, 32, &out);
    if (ok) {
        put_u32(data.mapped, 0, 3u);  // loop count n
        for (uint32_t i = 0; i < 8; ++i)
            put_u32(data.mapped, 4 + 4 * i, 10u + i);
        VkDescriptorBufferInfo info[2] = {
            {data.buffer, 0, VK_WHOLE_SIZE},
            {out.buffer, 0, VK_WHOLE_SIZE},
        };
        bind_storage_buffers(ctx, s.set, {info[0], info[1]});
        ok = dispatch(ctx, s);
    }
    if (ok) {
        const uint32_t want[6] = {10u, 11u, 12u, 1u, 0u, 1u};
        bool match = true;
        for (uint32_t i = 0; i < 6; ++i)
            if (get_u32(out.mapped, 4 * i) != want[i]) match = false;
        EXPECT(match, "VariablePointers loop compare/negative ptrchain exact");
        if (match) {
            const uint8_t* dp = static_cast<const uint8_t*>(data.mapped);
            const uint8_t* op = static_cast<const uint8_t*>(out.mapped);
            g_dump.insert(g_dump.end(), dp, dp + 36);
            g_dump.insert(g_dump.end(), op, op + 32);
            std::printf("VariablePointers spec loop compare: ptr phi/"
                        "preheader/negative ptrchain exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_buffer(ctx, &data);
    destroy_buffer(ctx, &out);
    destroy_state(ctx, &s);
    return ok;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        ctx.destroy();
        return 1;
    }

    bool ok = test_features(ctx);
    ok = test_storage(ctx) && ok;
    ok = test_storage_phi(ctx) && ok;
    ok = test_guarded(ctx) && ok;
    ok = test_workgroup(ctx) && ok;
    ok = test_spec_returns(ctx) && ok;
    ok = test_spec_returns_array(ctx) && ok;
    ok = test_spec_private_param(ctx) && ok;
    ok = test_spec_workgroup_returns(ctx) && ok;
    ok = test_spec_desc_array(ctx) && ok;
    ok = test_spec_compare(ctx) && ok;
    ok = test_spec_agg_ptr(ctx) && ok;
    ok = test_spec_struct_copy(ctx) && ok;
    ok = test_spec_desc_array_select(ctx) && ok;
    ok = test_spec_wg_null(ctx) && ok;
    ok = test_spec_loop_compare(ctx) && ok;

    if (ok && g_failures == 0) {
        std::printf("VariablePointers negatives: compiler/class/capability "
                    "gating rejected\n");
    }

    if (const char* dump_path = std::getenv("AURORA_VP_DUMP")) {
        if (dump_path[0]) {
            std::ofstream f(dump_path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(g_dump.data()),
                    static_cast<std::streamsize>(g_dump.size()));
        }
    }
    ctx.destroy();
    if (g_failures != 0 || !ok) {
        std::fprintf(stderr, "test_variable_pointers: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_variable_pointers: PASS%s\n",
                ctx.sim ? " (RTL backend)" : "");
    (void)aurora_icd_live_objects();
    return 0;
}
