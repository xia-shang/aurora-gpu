// G5.xb bounded buffer-device-address (PhysicalStorageBuffer) ICD test.
//
// Runs on the host RefBackend and (through run_bda_rtl.py) on the Verilator
// RTL SimBackend.  Covers:
//   * exact VK_KHR_buffer_device_address feature/extension gating, capture
//     replay/multi-device rejection, and pipeline rejection without the
//     bufferDeviceAddress feature;
//   * two 64-bit buffer device addresses obtained from vkGetBufferDeviceAddress
//     and consumed through PhysicalStorageBuffer/buffer_reference pointers:
//     scalar 32/64-bit and 128-bit vector loads/stores, dynamic access-chain
//     indexing, pointer load/store, OpConvertPtrToU round-trip and a divergent
//     lane-0 block, with exact expected words;
//   * null/low and misaligned device addresses rejected loudly on a fresh
//     device (the compiler range/alignment guard traps; no stale output).
#include <vulkan/vulkan.h>

#include <cmath>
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

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool sim = false;

    bool create_device(bool enable_bda) {
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.shaderInt64 = VK_TRUE;
        f2.features.robustBufferAccess = VK_TRUE;
        VkPhysicalDeviceBufferDeviceAddressFeatures bda{};
        bda.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        bda.bufferDeviceAddress = enable_bda ? VK_TRUE : VK_FALSE;
        f2.pNext = &bda;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* exts[] = {"VK_KHR_buffer_device_address"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
        dci.pNext = &f2;
        VkResult r = vkCreateDevice(phys, &dci, nullptr, &device);
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: vkCreateDevice -> %d\n",
                         static_cast<int>(r));
            ++g_failures;
            device = VK_NULL_HANDLE;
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
        EXPECT(count == 1, "exactly one physical device");
        return create_device(true);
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
    VkDeviceAddress address = 0;
};

bool make_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags extra_usage,
                 bool bda, Buffer* out) {
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extra_usage;
    if (bda) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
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
    if (bda) {
        VkBufferDeviceAddressInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        info.buffer = out->buffer;
        out->address = vkGetBufferDeviceAddress(ctx.device, &info);
    }
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

bool create_breadth_pipeline(Ctx& ctx, VkDescriptorSetLayout set_layout,
                             VkPipelineLayout* layout,
                             VkPipeline* pipeline,
                             const std::vector<uint8_t>& spv) {
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 8;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, layout));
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
    cpi.layout = *layout;
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                          nullptr, pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: BDA breadth pipeline rejected (%d)\n",
                     static_cast<int>(r));
        ++g_failures;
        return false;
    }
    return true;
}

struct BreadthState {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    Buffer root{}, node{}, second{}, arrays{}, out{};
};

void destroy_state(Ctx& ctx, BreadthState* s) {
    destroy_buffer(ctx, &s->root);
    destroy_buffer(ctx, &s->node);
    destroy_buffer(ctx, &s->second);
    destroy_buffer(ctx, &s->arrays);
    destroy_buffer(ctx, &s->out);
    if (s->pool) vkDestroyDescriptorPool(ctx.device, s->pool, nullptr);
    if (s->pipeline) vkDestroyPipeline(ctx.device, s->pipeline, nullptr);
    if (s->layout) vkDestroyPipelineLayout(ctx.device, s->layout, nullptr);
    if (s->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, s->set_layout, nullptr);
    *s = BreadthState{};
}

void put_u32(void* p, size_t off, uint32_t v) {
    std::memcpy(static_cast<uint8_t*>(p) + off, &v, 4);
}
void put_u64(void* p, size_t off, uint64_t v) {
    std::memcpy(static_cast<uint8_t*>(p) + off, &v, 8);
}
void put_f32(void* p, size_t off, float v) {
    std::memcpy(static_cast<uint8_t*>(p) + off, &v, 4);
}
uint64_t get_u64(const void* p, size_t off) {
    uint64_t v = 0;
    std::memcpy(&v, static_cast<const uint8_t*>(p) + off, 8);
    return v;
}

bool setup_breadth(Ctx& ctx, BreadthState* s, const std::vector<uint8_t>& spv,
                   bool init_data) {
    VkDescriptorSetLayoutBinding binds[2]{};
    for (int i = 0; i < 2; ++i) {
        binds[i].binding = static_cast<uint32_t>(i);
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = binds;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &s->set_layout));
    if (!create_breadth_pipeline(ctx, s->set_layout, &s->layout, &s->pipeline,
                                 spv))
        return false;
    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = 2;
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
    if (!make_buffer(ctx, 32, 0, true, &s->root)) return false;
    if (!make_buffer(ctx, 64, 0, true, &s->node)) return false;
    if (!make_buffer(ctx, 64, 0, true, &s->second)) return false;
    if (!make_buffer(ctx, 256, 0, true, &s->arrays)) return false;
    if (!make_buffer(ctx, 512, 0, false, &s->out)) return false;
    if (init_data) {
        EXPECT(s->node.address != 0 && (s->node.address % 16) == 0,
               "node BDA address is non-zero and 16-byte aligned");
        EXPECT(s->arrays.address != 0 && (s->arrays.address % 16) == 0,
               "arrays BDA address is non-zero and 16-byte aligned");
        put_u64(s->root.mapped, 0, s->node.address);
        put_u64(s->root.mapped, 8, s->arrays.address);
        put_u32(s->node.mapped, 0, 10);
        put_u32(s->node.mapped, 4, 20);
        put_u32(s->node.mapped, 8, 30);
        put_u32(s->node.mapped, 12, 40);
        put_u64(s->node.mapped, 16, 0x1122334455667788ull);
        put_u64(s->node.mapped, 24, s->second.address);
        put_u32(s->second.mapped, 0, 1);
        put_u32(s->second.mapped, 4, 2);
        put_u32(s->second.mapped, 8, 3);
        put_u32(s->second.mapped, 12, 4);
        for (uint32_t i = 0; i < 32; ++i) {
            put_u32(s->arrays.mapped, 4 * i, 100u + i);
            put_f32(s->arrays.mapped, 128 + 4 * i,
                    static_cast<float>(i) * 0.5f);
        }
    }
    VkDescriptorBufferInfo bi[2] = {
        {s->root.buffer, 0, VK_WHOLE_SIZE},
        {s->out.buffer, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet w[2]{};
    for (int i = 0; i < 2; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = s->set;
        w[i].dstBinding = static_cast<uint32_t>(i);
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);
    return true;
}

bool dispatch_breadth(Ctx& ctx, BreadthState* s, uint32_t idx, uint32_t add,
                      bool expect_ok) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->layout,
                            0, 1, &s->set, 0, nullptr);
    struct Push {
        uint32_t idx, add;
    } push{idx, add};
    vkCmdPushConstants(ctx.cb, s->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof push, &push);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    const VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (expect_ok) {
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: BDA dispatch submit -> %d\n",
                         static_cast<int>(r));
            ++g_failures;
            return false;
        }
        if (vkQueueWaitIdle(ctx.queue) != VK_SUCCESS) return false;
        return true;
    }
    if (r == VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: invalid BDA address was accepted\n");
        ++g_failures;
        return false;
    }
    return true;
}

bool verify_breadth(BreadthState* s, const char* label) {
    const uint32_t idx = 5, add = 3;
    const auto* out = static_cast<const uint8_t*>(s->out.mapped);
    auto out_u32 = [&](size_t off) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, out + off, 4);
        return v;
    };
    auto out_f32 = [&](size_t off) -> float {
        float v = 0;
        std::memcpy(&v, out + off, 4);
        return v;
    };
    bool ok = true;
    const uint32_t want_q[4] = {11, 22, 33, 44};
    for (uint32_t i = 0; i < 4; ++i)
        if (out_u32(4 * i) != want_q[i]) ok = false;
    const uint64_t w = 0x1122334455667788ull;
    if (get_u64(out, 16) != w + 0x0000000100000005ull + 16ull) ok = false;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t i = (lane + idx) & 31u;
        if (out_u32(24 + 4 * lane) != 103u + 2u * i) ok = false;
        if (out_f32(152 + 4 * lane) != static_cast<float>(i + add)) ok = false;
    }
    const auto* node = static_cast<const uint8_t*>(s->node.mapped);
    for (uint32_t i = 0; i < 4; ++i) {
        uint32_t v = 0;
        std::memcpy(&v, node + 4 * i, 4);
        if (v != 10u * (i + 1) + (5u + i)) ok = false;
    }
    if (get_u64(node, 16) != (w ^ 0x00000000FFFFFFFFull)) ok = false;
    if (get_u64(node, 24) != s->second.address) ok = false;
    const auto* arr = static_cast<const uint8_t*>(s->arrays.mapped);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t i = (lane + idx) & 31u;
        uint32_t v = 0;
        float f = 0;
        std::memcpy(&v, arr + 4 * i, 4);
        std::memcpy(&f, arr + 128 + 4 * i, 4);
        if (v != ((100u + i) ^ (add + i))) ok = false;
        if (f != static_cast<float>(i) * 0.5f + 1.0f) ok = false;
    }
    EXPECT(ok, (std::string("BDA breadth outputs exact (") + label + ")")
                   .c_str());
    if (ok) {
        // Dump address-free words only: out[0..288), arrays[0..256), and
        // node q/wide [0..24) (the next field holds a backend-specific address).
        g_dump.insert(g_dump.end(), out, out + 288);
        g_dump.insert(g_dump.end(), arr, arr + 256);
        g_dump.insert(g_dump.end(), node, node + 24);
    }
    return ok;
}


bool setup_simple_state(Ctx& ctx, BreadthState* s,
                        const std::vector<uint8_t>& spv,
                        VkDeviceSize root_size, VkDeviceSize out_size) {
    VkDescriptorSetLayoutBinding binds[2]{};
    for (int i = 0; i < 2; ++i) {
        binds[i].binding = static_cast<uint32_t>(i);
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                    &s->set_layout) != VK_SUCCESS)
        return false;
    if (!create_breadth_pipeline(ctx, s->set_layout, &s->layout, &s->pipeline,
                                 spv))
        return false;
    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = 2;
    VkDescriptorPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pi.maxSets = 1;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(ctx.device, &pi, nullptr, &s->pool) !=
        VK_SUCCESS)
        return false;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = s->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &s->set_layout;
    if (vkAllocateDescriptorSets(ctx.device, &ai, &s->set) != VK_SUCCESS)
        return false;
    if (!make_buffer(ctx, root_size, 0, true, &s->root)) return false;
    if (!make_buffer(ctx, out_size, 0, false, &s->out)) return false;
    VkDescriptorBufferInfo bi[2] = {
        {s->root.buffer, 0, VK_WHOLE_SIZE},
        {s->out.buffer, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet w[2]{};
    for (int i = 0; i < 2; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = s->set;
        w[i].dstBinding = static_cast<uint32_t>(i);
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);
    return true;
}

bool test_graph_shader(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/bda_graphs.spv");
    EXPECT(!spv.empty(), "bda_graphs.spv present");
    if (spv.empty()) return false;
    BreadthState s;
    if (!setup_simple_state(ctx, &s, spv, 32, 64)) {
        destroy_state(ctx, &s);
        return false;
    }
    if (!make_buffer(ctx, 64, 0, true, &s.node)) {
        destroy_state(ctx, &s);
        return false;
    }
    put_u64(s.root.mapped, 0, s.node.address);
    auto* node = static_cast<uint8_t*>(s.node.mapped);
    for (uint32_t i = 0; i < 4; ++i) {
        uint8_t* n = node + i * 16;
        put_u64(n, 0, s.node.address + ((i + 1u) % 4u) * 16u);
        put_u32(n, 8, 10u * (i + 1u));
        put_u32(n, 12, 0);
    }
    bool ok = dispatch_breadth(ctx, &s, 0, 0, true);
    if (ok) {
        const auto* out = static_cast<const uint8_t*>(s.out.mapped);
        uint32_t sum = 0;
        std::memcpy(&sum, out, 4);
        bool match = sum == 100;
        EXPECT(match, (std::string("BDA graph loop/pointer phi outputs exact (") +
                       (ctx.sim ? "RTL" : "ref") + ")").c_str());
        if (match) {
            g_dump.insert(g_dump.end(), out, out + 4);
            std::printf("BDA graph loop/pointer phi exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_state(ctx, &s);
    return ok;
}

bool test_atomics_shader(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/bda_atomics.spv");
    EXPECT(!spv.empty(), "bda_atomics.spv present");
    if (spv.empty()) return false;
    BreadthState s;
    if (!setup_simple_state(ctx, &s, spv, 32, 64)) {
        destroy_state(ctx, &s);
        return false;
    }
    if (!make_buffer(ctx, 64, 0, true, &s.node)) {
        destroy_state(ctx, &s);
        return false;
    }
    put_u64(s.root.mapped, 0, s.node.address);
    auto* node = static_cast<uint8_t*>(s.node.mapped);
    put_u64(node, 0, s.node.address);
    put_u32(node, 8, 7);
    put_u32(node, 12, 0);
    bool ok = dispatch_breadth(ctx, &s, 0, 0, true);
    if (ok) {
        const auto* out = static_cast<const uint8_t*>(s.out.mapped);
        uint32_t fin = 0, counter = 0;
        std::memcpy(&fin, out, 4);
        std::memcpy(&counter, node + 12, 4);
        bool match = fin == 32 && counter == 32;
        EXPECT(match, (std::string("BDA atomic/barrier outputs exact (") +
                       (ctx.sim ? "RTL" : "ref") + ")").c_str());
        if (match) {
            g_dump.insert(g_dump.end(), out, out + 4);
            std::printf("BDA atomic/barrier exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_state(ctx, &s);
    return ok;
}

bool test_pointer_ops_shader(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/bda_ptr_ops.spv");
    if (spv.empty()) {
        std::printf("BDA pointer ops: skip (bda_ptr_ops.spv unavailable)\n");
        return true;
    }
    BreadthState s;
    if (!setup_simple_state(ctx, &s, spv, 16, 64)) {
        destroy_state(ctx, &s);
        return false;
    }
    if (!make_buffer(ctx, 64, 0, true, &s.node)) {
        destroy_state(ctx, &s);
        return false;
    }
    put_u64(s.root.mapped, 0, s.node.address);
    put_u64(s.root.mapped, 8, s.node.address + 16);
    auto* node = static_cast<uint8_t*>(s.node.mapped);
    put_u32(node, 8, 11);
    put_u32(node, 12, 22);
    put_u32(node + 16, 8, 33);
    put_u32(node + 16, 12, 44);
    bool ok = dispatch_breadth(ctx, &s, 0, 0, true);
    if (ok) {
        const auto* out = static_cast<const uint8_t*>(s.out.mapped);
        const uint32_t want[9] = {11, 1, 0, 1, 1, 1, 1, 33, 44};
        bool match = true;
        for (int i = 0; i < 9; ++i) {
            uint32_t v = 0;
            std::memcpy(&v, out + 4 * i, 4);
            if (v != want[i]) {
                std::fprintf(stderr, "  ptr_ops out[%d]=%u want=%u\n",
                             i, v, want[i]);
                match = false;
            }
        }
        EXPECT(match, (std::string("BDA pointer ops outputs exact (") +
                       (ctx.sim ? "RTL" : "ref") + ")").c_str());
        if (match) {
            g_dump.insert(g_dump.end(), out, out + 36);
            std::printf("BDA pointer ops (compare/diff/PtrAccessChain) exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_state(ctx, &s);
    return ok;
}

bool test_atomic_invalid_address(bool misaligned) {
    Ctx neg;
    if (!neg.init()) {
        neg.destroy();
        return false;
    }
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/bda_atomic.spv");
    BreadthState s;
    bool ok = !spv.empty() && setup_simple_state(neg, &s, spv, 16, 16);
    if (ok) {
        if (!make_buffer(neg, 32, 0, true, &s.node)) ok = false;
    }
    if (ok) {
        put_u64(s.root.mapped, 0,
                misaligned ? s.node.address + 1 : 0);
        ok = dispatch_breadth(neg, &s, 0, 0, false);
    }
    destroy_state(neg, &s);
    neg.destroy();
    if (ok)
        std::printf("BDA atomic negative: %s address rejected\n",
                    misaligned ? "misaligned" : "null");
    return ok;
}

bool test_feature_gating(Ctx& ctx) {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool has_bda_ext = false;
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, "VK_KHR_buffer_device_address") == 0)
            has_bda_ext = true;
    EXPECT(has_bda_ext, "VK_KHR_buffer_device_address advertised");

    VkPhysicalDeviceBufferDeviceAddressFeatures bda{};
    bda.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &bda;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(bda.bufferDeviceAddress == VK_TRUE,
           "bufferDeviceAddress feature advertised");
    EXPECT(bda.bufferDeviceAddressCaptureReplay == VK_FALSE &&
               bda.bufferDeviceAddressMultiDevice == VK_FALSE,
           "capture replay and multi-device are not claimed");
    VkPhysicalDeviceFeatures2 f2b{};
    f2b.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2b.pNext = &v12;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2b);
    EXPECT(v12.bufferDeviceAddress == VK_TRUE,
           "Vulkan 1.2 aggregate advertises bufferDeviceAddress");

    VkPhysicalDeviceVulkan11Properties v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &v11;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(v11.maxMemoryAllocationSize >= (256ull << 20),
           "maxMemoryAllocationSize covers the 256 MiB device heap");

    // Capture-replay and multi-device requests are rejected loudly.
    for (int which = 0; which < 2; ++which) {
        VkPhysicalDeviceBufferDeviceAddressFeatures bad{};
        bad.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
        bad.bufferDeviceAddress = VK_TRUE;
        if (which == 0)
            bad.bufferDeviceAddressCaptureReplay = VK_TRUE;
        else
            bad.bufferDeviceAddressMultiDevice = VK_TRUE;
        VkPhysicalDeviceFeatures2 nf{};
        nf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        nf.pNext = &bad;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* exts[] = {"VK_KHR_buffer_device_address"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
        dci.pNext = &nf;
        VkDevice d = VK_NULL_HANDLE;
        EXPECT(vkCreateDevice(ctx.phys, &dci, nullptr, &d) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               which == 0 ? "capture replay rejected"
                          : "multi-device rejected");
        if (d) vkDestroyDevice(d, nullptr);
    }

    // Without the feature enabled, BDA queries return 0 and BDA pipelines are
    // rejected loudly even though the extension is enumerated.
    {
        Ctx off;
        off.phys = ctx.phys;
        off.instance = ctx.instance;
        off.sim = ctx.sim;
        if (off.create_device(false)) {
            off.instance = VK_NULL_HANDLE;  // shared with ctx
            Buffer b{};
            EXPECT(make_buffer(off, 256, 0, true, &b),
                   "BDA-usage buffer creates without feature");
            if (b.buffer) {
                VkBufferDeviceAddressInfo info{};
                info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                info.buffer = b.buffer;
                EXPECT(vkGetBufferDeviceAddress(off.device, &info) == 0,
                       "BDA query gated by feature");
                destroy_buffer(off, &b);
            }
            std::vector<uint8_t> spv =
                read_file(std::string(AURORA_SPV_DIR) + "/bda_breadth.spv");
            VkDescriptorSetLayoutBinding binds[2]{};
            for (int i = 0; i < 2; ++i) {
                binds[i].binding = static_cast<uint32_t>(i);
                binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                binds[i].descriptorCount = 1;
                binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo sli{};
            sli.sType =
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            sli.bindingCount = 2;
            sli.pBindings = binds;
            VkDescriptorSetLayout sl = VK_NULL_HANDLE;
            EXPECT(vkCreateDescriptorSetLayout(off.device, &sli, nullptr,
                                               &sl) == VK_SUCCESS,
                   "BDA-off descriptor layout");
            VkPushConstantRange pcr{};
            pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pcr.offset = 0;
            pcr.size = 8;
            VkPipelineLayoutCreateInfo pli{};
            pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pli.setLayoutCount = 1;
            pli.pSetLayouts = &sl;
            pli.pushConstantRangeCount = 1;
            pli.pPushConstantRanges = &pcr;
            VkPipelineLayout pl = VK_NULL_HANDLE;
            vkCreatePipelineLayout(off.device, &pli, nullptr, &pl);
            VkShaderModuleCreateInfo smi{};
            smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smi.codeSize = spv.size();
            smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
            VkShaderModule mod = VK_NULL_HANDLE;
            vkCreateShaderModule(off.device, &smi, nullptr, &mod);
            VkComputePipelineCreateInfo cpi{};
            cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpi.stage.sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpi.stage.module = mod;
            cpi.stage.pName = "main";
            cpi.layout = pl;
            VkPipeline p = VK_NULL_HANDLE;
            const VkResult r = vkCreateComputePipelines(
                off.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &p);
            EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
                   "BDA pipeline gated by feature");
            if (p) vkDestroyPipeline(off.device, p, nullptr);
            if (mod) vkDestroyShaderModule(off.device, mod, nullptr);
            if (pl) vkDestroyPipelineLayout(off.device, pl, nullptr);
            if (sl) vkDestroyDescriptorSetLayout(off.device, sl, nullptr);
            off.destroy();
        }
    }
    return true;
}

bool test_opaque_capture_addresses(Ctx& ctx) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = 64;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer b = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &b));
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = b;
    // Mirrors CTS capture-replay setup: query before memory is bound.
    EXPECT(vkGetBufferOpaqueCaptureAddress(ctx.device, &info) == 0,
           "core buffer opaque capture address before bind is zero");
    EXPECT(vkGetBufferOpaqueCaptureAddressKHR(ctx.device, &info) == 0,
           "KHR buffer opaque capture address before bind is zero");
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, b, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &m));
    VK_CHECK(vkBindBufferMemory(ctx.device, b, m, 0));
    EXPECT(vkGetBufferOpaqueCaptureAddress(ctx.device, &info) == 0,
           "core buffer opaque capture address after bind is zero");
    EXPECT(vkGetBufferOpaqueCaptureAddressKHR(ctx.device, &info) == 0,
           "KHR buffer opaque capture address after bind is zero");
    VkDeviceMemoryOpaqueCaptureAddressInfo minfo{};
    minfo.sType =
        VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO;
    minfo.memory = m;
    EXPECT(vkGetDeviceMemoryOpaqueCaptureAddress(ctx.device, &minfo) == 0,
           "core device memory opaque capture address is zero");
    EXPECT(vkGetDeviceMemoryOpaqueCaptureAddressKHR(ctx.device, &minfo) == 0,
           "KHR device memory opaque capture address is zero");
    vkDestroyBuffer(ctx.device, b, nullptr);
    vkFreeMemory(ctx.device, m, nullptr);
    if (g_failures == 0)
        std::printf("BDA opaque capture addresses: core+KHR return zero "
                    "without crash\n");
    return true;
}

bool test_breadth(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/bda_breadth.spv");
    EXPECT(!spv.empty(), "bda_breadth.spv present");
    if (spv.empty()) return false;
    BreadthState s;
    if (!setup_breadth(ctx, &s, spv, true)) {
        destroy_state(ctx, &s);
        return false;
    }
    const bool ok = dispatch_breadth(ctx, &s, 5, 3, true) &&
                    verify_breadth(&s, ctx.sim ? "RTL" : "ref");
    if (ok)
        std::printf("BDA breadth: 32 lanes, scalar/vector/64-bit/pointer "
                    "load/store exact%s\n",
                    ctx.sim ? " (RTL backend)" : "");
    destroy_state(ctx, &s);
    return ok;
}

bool test_graph_breadth(Ctx& ctx) {
    // ---- linked graph (pointer phi) + pointer select/address compare -----
    {
        const std::vector<uint8_t> spv =
            read_file(std::string(AURORA_SPV_DIR) + "/bda_graph.spv");
        EXPECT(!spv.empty(), "bda_graph.spv present");
        if (spv.empty()) return false;
        BreadthState s;
        if (!setup_breadth(ctx, &s, spv, false)) {
            destroy_state(ctx, &s);
            return false;
        }
        for (uint32_t i = 0; i < 4; ++i) {
            put_u32(s.node.mapped, i * 16, 10u * (i + 1u));
            put_u32(s.node.mapped, i * 16 + 4, 0);
            put_u64(s.node.mapped, i * 16 + 8,
                    i < 3 ? s.node.address + (i + 1u) * 16u : 0ull);
        }
        put_u64(s.root.mapped, 0, s.node.address);
        put_u64(s.root.mapped, 8, s.node.address + 48u);
        const bool ok = dispatch_breadth(ctx, &s, 3, 0, true);
        const uint8_t* o = static_cast<const uint8_t*>(s.out.mapped);
        bool exact = true;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            auto w = [&](size_t off) {
                uint32_t v = 0;
                std::memcpy(&v, o + off, 4);
                return v;
            };
            if (w(4 * lane) != 60u || w(128 + 4 * lane) != 40u ||
                w(256 + 4 * lane) != 0u)
                exact = false;
        }
        EXPECT(exact, "BDA pointer-graph traversal/phi exact");
        if (ok && exact)
            g_dump.insert(g_dump.end(), o, o + 384);
        destroy_state(ctx, &s);
        if (!ok || !exact) return false;
    }
    {
        const std::vector<uint8_t> spv =
            read_file(std::string(AURORA_SPV_DIR) + "/bda_select.spv");
        EXPECT(!spv.empty(), "bda_select.spv present");
        if (spv.empty()) return false;
        BreadthState s;
        if (!setup_breadth(ctx, &s, spv, false)) {
            destroy_state(ctx, &s);
            return false;
        }
        put_u32(s.node.mapped, 0, 10);
        put_u32(s.node.mapped, 48, 40);
        put_u64(s.root.mapped, 0, s.node.address);
        put_u64(s.root.mapped, 8, s.node.address + 48u);
        const bool ok = dispatch_breadth(ctx, &s, 0, 0, true);
        const uint8_t* o = static_cast<const uint8_t*>(s.out.mapped);
        bool exact = true;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            auto w = [&](size_t off) {
                uint32_t v = 0;
                std::memcpy(&v, o + off, 4);
                return v;
            };
            const bool even = (lane & 1u) == 0u;
            if (w(4 * lane) != (even ? 11u : 22u) ||
                w(128 + 4 * lane) != (even ? 10u : 40u) ||
                w(256 + 4 * lane) != (even ? 1u : 0u))
                exact = false;
        }
        EXPECT(exact, "BDA pointer select/compare exact");
        if (ok && exact)
            g_dump.insert(g_dump.end(), o, o + 384);
        destroy_state(ctx, &s);
        if (!ok || !exact) return false;
    }
    {
        const std::vector<uint8_t> spv =
            read_file(std::string(AURORA_SPV_DIR) + "/bda_atomics_k3.spv");
        EXPECT(!spv.empty(), "bda_atomics_k3.spv present");
        if (spv.empty()) return false;
        BreadthState s;
        if (!setup_breadth(ctx, &s, spv, false)) {
            destroy_state(ctx, &s);
            return false;
        }
        put_u32(s.arrays.mapped, 0, 7);
        put_u64(s.root.mapped, 0, s.arrays.address);
        const bool ok = dispatch_breadth(ctx, &s, 0, 0, true);
        const uint8_t* o = static_cast<const uint8_t*>(s.out.mapped);
        uint32_t old[4] = {};
        uint32_t fin = 0, after = 0;
        std::memcpy(old, o, 16);
        std::memcpy(&fin, o + 16, 4);
        std::memcpy(&after, o + 20 + 4, 4);
        const bool exact = old[0] == 7u && old[1] == 12u && old[2] == 40u &&
                           old[3] == 41u && fin == 41u && after == 41u;
        EXPECT(exact, "BDA physical atomics + barrier exact");
        if (ok && exact)
            g_dump.insert(g_dump.end(), o, o + 148);
        destroy_state(ctx, &s);
        if (!ok || !exact) return false;
    }
    std::printf("BDA graph/atomics: pointer phi/select/atomics/barrier exact\n");
    return true;
}

bool test_rowmajor_shader(Ctx& ctx) {
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/bda_rowmajor.spv");
    EXPECT(!spv.empty(), "bda_rowmajor.spv present");
    if (spv.empty()) return false;
    BreadthState s;
    if (!setup_simple_state(ctx, &s, spv, 128, 256)) {
        destroy_state(ctx, &s);
        return false;
    }
    if (!make_buffer(ctx, 256, 0, true, &s.node)) {
        destroy_state(ctx, &s);
        return false;
    }
    // Node: tag=7, row-major e at 16 (stride 16), row-major mat2x3 m at 48.
    put_u32(s.node.mapped, 0, 7);
    put_f32(s.node.mapped, 16, 11.0f);
    put_f32(s.node.mapped, 32, 22.0f);
    put_f32(s.node.mapped, 20, 33.0f);
    put_f32(s.node.mapped, 36, 44.0f);
    put_f32(s.node.mapped, 48 + 2 * 16 + 4, 77.0f);
    // Root: pointer at 0, row-major e at 16 (std140 stride 16).
    put_u64(s.root.mapped, 0, s.node.address);
    put_f32(s.root.mapped, 16 + 16, 55.0f);
    put_f32(s.root.mapped, 16 + 4, 66.0f);
    const bool dispatched = dispatch_breadth(ctx, &s, 0, 0, true);
    bool exact = false;
    if (dispatched) {
        const auto* out = static_cast<const uint8_t*>(s.out.mapped);
        auto out_f = [&](size_t off) {
            float v = 0;
            std::memcpy(&v, out + off, 4);
            return v;
        };
        const float want[10] = {11.0f, 22.0f, 33.0f, 44.0f, 77.0f,
                                55.0f, 66.0f, 7.0f,  5.0f,  86.0f};
        exact = true;
        for (size_t i = 0; i < 10; ++i)
            if (out_f(4 * i) != want[i]) exact = false;
        const float e_row0[2] = {1.0f, 3.0f};
        const float e_row1[2] = {2.0f, 4.0f};
        for (size_t i = 0; i < 2; ++i) {
            if (out_f(64 + 4 * i) != e_row0[i]) exact = false;
            if (out_f(64 + 8 + 4 * i) != e_row1[i]) exact = false;
        }
        float stored = 0;
        std::memcpy(&stored,
                    static_cast<const uint8_t*>(s.node.mapped) + 20, 4);
        if (stored != 42.0f) exact = false;
        EXPECT(exact, (std::string("BDA RowMajor matrix layout exact (") +
                       (ctx.sim ? "RTL" : "ref") + ")").c_str());
        if (exact) {
            g_dump.insert(g_dump.end(), out, out + 128);
            g_dump.insert(g_dump.end(),
                          static_cast<const uint8_t*>(s.node.mapped),
                          static_cast<const uint8_t*>(s.node.mapped) + 96);
            std::printf("BDA RowMajor matrix layout exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        }
    }
    destroy_state(ctx, &s);
    return dispatched && exact;
}

bool test_graph_invalid(const char* shader, bool atomic_mode, uint64_t addr) {
    Ctx neg;
    if (!neg.init()) {
        neg.destroy();
        return false;
    }
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/" + shader);
    BreadthState s;
    bool ok = !spv.empty() && setup_breadth(neg, &s, spv, false);
    if (ok) {
        if (atomic_mode) {
            put_u64(s.root.mapped, 0, addr);
            ok = dispatch_breadth(neg, &s, 0, 0, false);
        } else {
            put_u64(s.root.mapped, 0, addr);
            put_u64(s.root.mapped, 8, s.node.address);
            ok = dispatch_breadth(neg, &s, 3, 0, false);
        }
    }
    destroy_state(neg, &s);
    neg.destroy();
    return ok;
}

bool test_invalid_address(bool misaligned) {
    Ctx neg;
    if (!neg.init()) {
        neg.destroy();
        return false;
    }
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/bda_breadth.spv");
    BreadthState s;
    bool ok = !spv.empty() && setup_breadth(neg, &s, spv, false);
    if (ok) {
        // Null pointer (node and arrays addresses zero) or a misaligned node
        // address (node+1) while the arrays access stays valid so the lane-0
        // node load is the first invalid BDA access.  Both must fail through
        // the compiler range/alignment guard rather than silently reading.
        put_u64(s.root.mapped, 0, misaligned ? s.node.address + 1 : 0);
        put_u64(s.root.mapped, 8, misaligned ? s.arrays.address : 0);
        ok = dispatch_breadth(neg, &s, 0, 0, false);
    }
    destroy_state(neg, &s);
    neg.destroy();
    if (ok)
        std::printf("BDA negative: %s address rejected\n",
                    misaligned ? "misaligned" : "null");
    return ok;
}

}  // namespace

int main() {
    Ctx ctx;
    bool ok = ctx.init();
    if (ok) {
        ok = test_feature_gating(ctx);
        if (ok) ok = test_opaque_capture_addresses(ctx);
        if (ok) ok = test_breadth(ctx);
        if (ok) ok = test_graph_breadth(ctx);
        if (ok) ok = test_graph_shader(ctx);
        if (ok) ok = test_atomics_shader(ctx);
        if (ok) ok = test_pointer_ops_shader(ctx);
        if (ok) ok = test_rowmajor_shader(ctx);
        std::printf("BDA API: extension/feature gating ok\n");
        ctx.destroy();
    }
    ok = ok && test_invalid_address(false);
    ok = ok && test_invalid_address(true);
    ok = ok && test_graph_invalid("bda_graph.spv", false, 0);
    ok = ok && test_graph_invalid("bda_graph.spv", false, 0xFFFFFFFFFFFFF000ull);
    ok = ok && test_graph_invalid("bda_atomics_k3.spv", true, 0);
    ok = ok && test_graph_invalid("bda_atomics_k3.spv", true, 0xFFFFFFFFFFFFF000ull);
    ok = ok && test_atomic_invalid_address(false);
    ok = ok && test_atomic_invalid_address(true);
    if (const char* dump = std::getenv("AURORA_BDA_DUMP")) {
        std::ofstream f(dump, std::ios::binary);
        if (f)
            f.write(reinterpret_cast<const char*>(g_dump.data()),
                    static_cast<std::streamsize>(g_dump.size()));
    }
    EXPECT(aurora_icd_live_objects() == 0, "ICD leaves no live objects");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_bda: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_bda: PASS%s\n",
                ctx.sim ? " (RTL backend)" : "");
    return 0;
}
