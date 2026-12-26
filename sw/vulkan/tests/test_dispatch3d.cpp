// Bounded 2-D/3-D compute dispatch and invocation-builtin tests through the
// Aurora ICD (host RefBackend and RTL SimBackend).
//
// Exercises:
//   * gl_WorkGroupID, gl_NumWorkGroups, gl_LocalInvocationID,
//     gl_WorkGroupSize, gl_GlobalInvocationID, gl_LocalInvocationIndex with
//     1-D, 2-D and 3-D blocks/grids including non-cubic shapes (3x2x2 grid,
//     4x2x1 and 2x2x2 blocks), CPU-verified word-for-word;
//   * direct and indirect 2-D/3-D dispatch equivalence;
//   * advertised maxComputeWorkGroupCount/Size/Invocations limits and loud
//     rejection of zero dimensions, over-limit counts, total-count overflow
//     and pipelines whose local size exceeds 128 threads;
//   * 1-D regression on a local_size 8x1x1 kernel.
//
// AURORA_VK_DISPATCH3D_OUT optionally receives the concatenated output
// buffers for the RefBackend-vs-RTL byte comparison driver.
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
            return 1;                                                        \
        }                                                                    \
    } while (0)

constexpr uint32_t kWords = 2048;
constexpr size_t kBufBytes = kWords * sizeof(uint32_t);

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
        EXPECT(count == 1, "exactly one physical device");
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        EXPECT(props.limits.maxComputeWorkGroupCount[0] == 65535 &&
                   props.limits.maxComputeWorkGroupCount[1] == 65535 &&
                   props.limits.maxComputeWorkGroupCount[2] == 65535,
               "maxComputeWorkGroupCount advertises 65535 per axis");
        EXPECT(props.limits.maxComputeWorkGroupSize[0] == 128 &&
                   props.limits.maxComputeWorkGroupSize[1] == 128 &&
                   props.limits.maxComputeWorkGroupSize[2] == 128,
               "maxComputeWorkGroupSize advertises 128 per axis");
        EXPECT(props.limits.maxComputeWorkGroupInvocations == 128,
               "maxComputeWorkGroupInvocations advertises 128");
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
    }
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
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
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer& b) {
    if (b.mapped) vkUnmapMemory(ctx.device, b.memory);
    if (b.buffer) vkDestroyBuffer(ctx.device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(ctx.device, b.memory, nullptr);
    b = Buffer{};
}

bool submit(Ctx& ctx) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    return vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS &&
           vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

VkPipeline create_pipeline(Ctx& ctx, VkPipelineLayout layout,
                           const std::string& spv_name, VkResult* result) {
    std::vector<uint8_t> spv = read_file(std::string(AURORA_SPV_DIR) + "/" +
                                         spv_name);
    if (spv.empty()) {
        if (result) *result = VK_ERROR_INITIALIZATION_FAILED;
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(ctx.device, &smi, nullptr, &module);
    if (r != VK_SUCCESS) {
        if (result) *result = r;
        return VK_NULL_HANDLE;
    }
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi, nullptr,
                                 &pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    if (result) *result = r;
    return r == VK_SUCCESS ? pipeline : VK_NULL_HANDLE;
}

std::vector<uint32_t> cpu_expected(uint32_t gx, uint32_t gy, uint32_t gz,
                                   uint32_t bx, uint32_t by, uint32_t bz) {
    std::vector<uint32_t> out(kWords, 0xDEADBEEFu);
    const uint32_t width = gx * bx;
    const uint32_t height = gy * by;
    for (uint32_t wz = 0; wz < gz; ++wz)
        for (uint32_t wy = 0; wy < gy; ++wy)
            for (uint32_t wx = 0; wx < gx; ++wx)
                for (uint32_t lz = 0; lz < bz; ++lz)
                    for (uint32_t ly = 0; ly < by; ++ly)
                        for (uint32_t lx = 0; lx < bx; ++lx) {
                            const uint32_t li = (lz * by + ly) * bx + lx;
                            const uint32_t gidx = wx * bx + lx;
                            const uint32_t gidy = wy * by + ly;
                            const uint32_t gidz = wz * bz + lz;
                            const uint32_t idx =
                                (gidz * height + gidy) * width + gidx;
                            if (idx >= kWords / 8) continue;
                            const uint32_t base = idx * 8u;
                            out[base + 0] = wx | (wy << 8) | (wz << 16) |
                                            (gx << 24);
                            out[base + 1] = gy | (gz << 8) | (lx << 16) |
                                            (ly << 24);
                            out[base + 2] = lz | (li << 8) | (bx << 16) |
                                            (by << 24);
                            out[base + 3] = bz | (gidx << 8) | (gidy << 16) |
                                            (gidz << 24);
                            out[base + 4] = (wz * gy + wy) * gx + wx;
                            out[base + 5] = idx;
                            out[base + 6] = li;
                            out[base + 7] = bx * 100u + by * 10u + bz;
                        }
    return out;
}

void fill_output(Buffer& out, uint32_t value) {
    std::vector<uint32_t> words(kWords, value);
    std::memcpy(out.mapped, words.data(), kBufBytes);
}

bool record_and_submit(Ctx& ctx, Buffer& out, Buffer& indirect,
                       VkPipelineLayout layout, VkPipeline pipeline,
                       VkDescriptorSet set, uint32_t gx, uint32_t gy,
                       uint32_t gz, bool use_indirect) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    if (use_indirect) {
        VkDispatchIndirectCommand cmd{gx, gy, gz};
        std::memcpy(indirect.mapped, &cmd, sizeof cmd);
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &set, 0, nullptr);
    (void)out;
    if (use_indirect)
        vkCmdDispatchIndirect(ctx.cb, indirect.buffer, 0);
    else
        vkCmdDispatch(ctx.cb, gx, gy, gz);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    return submit(ctx);
}

bool check_words(const Buffer& out, const std::vector<uint32_t>& want,
                 const char* label) {
    const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
    size_t bad = 0;
    for (uint32_t i = 0; i < kWords; ++i) {
        if (got[i] != want[i]) {
            if (bad < 4)
                std::fprintf(stderr,
                             "FAIL %s: word %u got 0x%08x want 0x%08x\n",
                             label, i, got[i], want[i]);
            ++bad;
        }
    }
    if (bad)
        std::fprintf(stderr, "FAIL %s: %zu/%u words differ\n", label, bad,
                     kWords);
    return bad == 0;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_dispatch3d: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("test_dispatch3d: physical device: %s\n", props.deviceName);

    VkDescriptorSetLayoutBinding bind{};
    bind.binding = 0;
    bind.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bind.descriptorCount = 1;
    bind.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 1;
    sli.pBindings = &bind;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));

    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = 1;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = dpool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dai, &set));

    Buffer out{}, indirect{};
    if (!make_buffer(ctx, kBufBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     &out) ||
        !make_buffer(ctx, sizeof(VkDispatchIndirectCommand),
                     VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, &indirect)) {
        std::fprintf(stderr, "test_dispatch3d: buffer setup failed\n");
        return 1;
    }
    VkDescriptorBufferInfo binfo{out.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &binfo;
    vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);

    VkResult r = VK_SUCCESS;
    VkPipeline p1d =
        create_pipeline(ctx, layout, "dispatch3d_1d.spv", &r);
    EXPECT(p1d != VK_NULL_HANDLE, "1-D pipeline created");
    VkPipeline p2d = create_pipeline(ctx, layout, "dispatch3d.spv", &r);
    EXPECT(p2d != VK_NULL_HANDLE, "4x2x1 pipeline created");
    VkPipeline p3d =
        create_pipeline(ctx, layout, "dispatch3d_2x2x2.spv", &r);
    EXPECT(p3d != VK_NULL_HANDLE, "2x2x2 pipeline created");

    std::vector<uint8_t> dump;
    const char* out_env = std::getenv("AURORA_VK_DISPATCH3D_OUT");
    auto run_case = [&](VkPipeline p, const char* label, uint32_t gx,
                        uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by,
                        uint32_t bz, bool use_indirect) -> bool {
        fill_output(out, 0xDEADBEEFu);
        if (!record_and_submit(ctx, out, indirect, layout, p, set, gx, gy, gz,
                               use_indirect)) {
            EXPECT(false, (std::string(label) + ": dispatch submit failed").c_str());
            return false;
        }
        std::vector<uint32_t> want = cpu_expected(gx, gy, gz, bx, by, bz);
        if (!check_words(out, want, label)) return false;
        const uint8_t* bytes = static_cast<const uint8_t*>(out.mapped);
        dump.insert(dump.end(), bytes, bytes + kBufBytes);
        std::printf("test_dispatch3d: %s PASS (%ux%ux%u grid, %ux%ux%u block%s)\n",
                    label, gx, gy, gz, bx, by, bz,
                    use_indirect ? ", indirect" : "");
        return true;
    };

    bool ok = true;
    ok = ok && p1d && run_case(p1d, "1d", 3, 1, 1, 8, 1, 1, false);
    ok = ok && p2d && run_case(p2d, "2d-direct", 5, 3, 1, 4, 2, 1, false);
    ok = ok && p2d && run_case(p2d, "2d-indirect", 5, 3, 1, 4, 2, 1, true);
    ok = ok && p2d && run_case(p2d, "3d-4x2x1-direct", 3, 2, 2, 4, 2, 1,
                               false);
    ok = ok && p2d && run_case(p2d, "3d-4x2x1-indirect", 3, 2, 2, 4, 2, 1,
                               true);
    ok = ok && p3d && run_case(p3d, "3d-2x2x2-direct", 4, 3, 2, 2, 2, 2,
                               false);
    ok = ok && p3d && run_case(p3d, "3d-2x2x2-indirect", 4, 3, 2, 2, 2, 2,
                               true);

    if (out_env && out_env[0]) {
        std::ofstream f(out_env, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(dump.data()),
                static_cast<std::streamsize>(dump.size()));
    }

    // ---- negative paths ---------------------------------------------------
    // Zero/over-limit/overflow direct dispatch must be rejected at record
    // time without touching the output buffer or losing the device.
    const uint32_t sentinel = 0x12345678u;
    fill_output(out, sentinel);
    if (p2d) {
        bool zero_ok = record_and_submit(ctx, out, indirect, layout, p2d, set,
                                         0, 2, 1, false);
        const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
        EXPECT(zero_ok && got[0] == sentinel, "zero direct dimension rejected");
        fill_output(out, sentinel);
        bool over_ok = record_and_submit(ctx, out, indirect, layout, p2d, set,
                                         65536, 1, 1, false);
        got = static_cast<const uint32_t*>(out.mapped);
        EXPECT(over_ok && got[0] == sentinel,
               "direct grid axis above 65535 rejected");
        fill_output(out, sentinel);
        bool overflow_ok = record_and_submit(ctx, out, indirect, layout, p2d,
                                             set, 65535, 65535, 65535, false);
        got = static_cast<const uint32_t*>(out.mapped);
        EXPECT(overflow_ok && got[0] == sentinel,
               "direct total-workgroup overflow rejected");
        ok = ok && zero_ok && over_ok && overflow_ok;
        // Indirect zero dimension is a legal no-op (including 2-D/3-D shape).
        fill_output(out, sentinel);
        bool izero_ok = record_and_submit(ctx, out, indirect, layout, p2d, set,
                                          5, 0, 2, true);
        got = static_cast<const uint32_t*>(out.mapped);
        EXPECT(izero_ok && got[0] == sentinel,
               "indirect zero dimension is a no-op");
        ok = ok && izero_ok;
    }

    // Too many threads per workgroup: the front-end/ICD rejects pipeline
    // creation loudly.
    VkResult bad_r = VK_SUCCESS;
    VkPipeline pbad =
        create_pipeline(ctx, layout, "dispatch3d_bad.spv", &bad_r);
    EXPECT(pbad == VK_NULL_HANDLE && bad_r != VK_SUCCESS,
           "16x16x1 (256-thread) pipeline rejected at creation");
    if (pbad) vkDestroyPipeline(ctx.device, pbad, nullptr);
    ok = ok && pbad == VK_NULL_HANDLE && bad_r != VK_SUCCESS;

    if (!ok) {
        std::fprintf(stderr, "test_dispatch3d: positive/negative FAIL\n");
    }

    // Indirect total-workgroup overflow is rejected at submit time.
    if (p2d) {
        fill_output(out, sentinel);
        if (vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS) {
            VkDispatchIndirectCommand huge{65535, 65535, 65535};
            std::memcpy(indirect.mapped, &huge, sizeof huge);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p2d);
            vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    layout, 0, 1, &set, 0, nullptr);
            vkCmdDispatchIndirect(ctx.cb, indirect.buffer, 0);
            VK_CHECK(vkEndCommandBuffer(ctx.cb));
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &ctx.cb;
            VkResult sr = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
            EXPECT(sr != VK_SUCCESS,
                   "indirect total-workgroup overflow rejected at submit");
            ok = ok && sr != VK_SUCCESS;
        }
    }

    if (p1d) vkDestroyPipeline(ctx.device, p1d, nullptr);
    if (p2d) vkDestroyPipeline(ctx.device, p2d, nullptr);
    if (p3d) vkDestroyPipeline(ctx.device, p3d, nullptr);
    destroy_buffer(ctx, indirect);
    destroy_buffer(ctx, out);
    vkFreeDescriptorSets(ctx.device, dpool, 1, &set);
    vkDestroyDescriptorPool(ctx.device, dpool, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "all ICD objects released");
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_dispatch3d: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dispatch3d: PASS%s\n",
                ctx.sim ? " (RTL backend)" : "");
    return 0;
}
