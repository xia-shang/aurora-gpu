// Core VK_QUERY_TYPE_PIPELINE_STATISTICS query tests for the Aurora Vulkan
// ICD (RefBackend host path plus the shared RTL command semantics).
//
// Spec coverage:
//   * pipelineStatisticsQuery feature bit advertisement and vkCreateDevice
//     enablement (disabled feature rejects pipeline-statistics pools);
//   * VkQueryPoolCreateInfo flag validation: non-zero statistic mask for
//     statistics pools, zero mask rejected, unknown bits rejected, and
//     pipelineStatistics must be zero for timestamp/occlusion pools;
//   * compute shader invocation counting and graphics IA/VS/clipping/FS
//     counters (including a vertex-only pipeline with no fragment stage);
//   * packed multi-counter layout in ascending VkQueryPipelineStatisticFlagBits
//     order, 32/64-bit values, 32/64-bit availability size, stride and
//     dstOffset handling, single-query stride-zero;
//   * availability / VK_NOT_READY / WAIT / PARTIAL and reset_before_copy
//     semantics (unavailable result words are not overwritten);
//   * begin/end validation: timestamp pools rejected, nested/mismatched/end
//     without begin, reset while active, active at end recording.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

extern "C" int aurora_icd_live_objects(void);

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
            return false;                                                   \
        }                                                                   \
    } while (0)

constexpr uint32_t kW = 16;
constexpr uint32_t kH = 16;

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

    bool init(bool enable_stats = true, bool check_live = true) {
        if (check_live)
            EXPECT(aurora_icd_live_objects() == 0,
                   "ICD starts with live objects");
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        EXPECT(count == 1, "exactly one physical device");
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));

        VkPhysicalDeviceFeatures feat{};
        if (enable_stats) feat.pipelineStatisticsQuery = VK_TRUE;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceHostQueryResetFeatures hqr{};
        hqr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
        hqr.hostQueryReset = VK_TRUE;
        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.features = feat;
        features2.pNext = &hqr;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pNext = &features2;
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
};

bool begin_cb(Ctx& ctx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

bool submit_cb(Ctx& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return true;
}

VkQueryPipelineStatisticFlags draw_stat_mask() {
    return VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
           VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
           VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
           VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
           VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
           VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
}

bool make_stats_pool(Ctx& ctx, uint32_t count,
                     VkQueryPipelineStatisticFlags mask, VkQueryPool* pool) {
    *pool = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
    qci.queryCount = count;
    qci.pipelineStatistics = mask;
    VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, pool));
    return true;
}

bool test_feature_and_pool_validation(Ctx& ctx) {
    VkPhysicalDeviceFeatures feat{};
    vkGetPhysicalDeviceFeatures(ctx.phys, &feat);
    EXPECT(feat.pipelineStatisticsQuery == VK_TRUE,
           "pipelineStatisticsQuery advertised");

    // Disabled core feature: creation must fail loudly.
    Ctx disabled;
    if (!disabled.init(false, false)) return false;
    VkQueryPool bad = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
    qci.queryCount = 1;
    qci.pipelineStatistics =
        VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT;
    EXPECT(vkCreateQueryPool(disabled.device, &qci, nullptr, &bad) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "statistics pool requires enabled pipelineStatisticsQuery");
    EXPECT(bad == VK_NULL_HANDLE, "rejected pool leaves no object");
    vkDestroyCommandPool(disabled.device, disabled.pool, nullptr);
    vkDestroyDevice(disabled.device, nullptr);
    vkDestroyInstance(disabled.instance, nullptr);

    // Malformed pipeline-statistics create info.
    qci.queryCount = 1;
    qci.pipelineStatistics = 0;
    EXPECT(vkCreateQueryPool(ctx.device, &qci, nullptr, &bad) ==
               VK_ERROR_INITIALIZATION_FAILED,
           "statistics pool with zero mask rejected");
    qci.pipelineStatistics = static_cast<VkQueryPipelineStatisticFlags>(
        1u << 12);
    EXPECT(vkCreateQueryPool(ctx.device, &qci, nullptr, &bad) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "statistics pool unknown flag bit rejected");
    qci.pipelineStatistics = static_cast<VkQueryPipelineStatisticFlags>(
        0x80000000u);
    EXPECT(vkCreateQueryPool(ctx.device, &qci, nullptr, &bad) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "statistics pool high unknown flag bit rejected");
    qci.pipelineStatistics =
        VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
    qci.flags = static_cast<VkQueryPoolCreateFlags>(1);
    EXPECT(vkCreateQueryPool(ctx.device, &qci, nullptr, &bad) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "statistics pool non-zero create flags rejected");
    qci.flags = 0;
    qci.queryCount = 0;
    EXPECT(vkCreateQueryPool(ctx.device, &qci, nullptr, &bad) ==
               VK_ERROR_INITIALIZATION_FAILED,
           "statistics pool zero queryCount rejected");
    qci.queryCount = 1;
    qci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    EXPECT(vkCreateQueryPool(ctx.device, &qci, nullptr, &bad) ==
               VK_ERROR_INITIALIZATION_FAILED,
           "statistics pool bad sType rejected");
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;

    // Non-zero pipelineStatistics rejected for timestamp and occlusion pools.
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    EXPECT(vkCreateQueryPool(ctx.device, &qci, nullptr, &bad) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "timestamp pool with pipelineStatistics rejected");
    qci.queryType = VK_QUERY_TYPE_OCCLUSION;
    EXPECT(vkCreateQueryPool(ctx.device, &qci, nullptr, &bad) ==
               VK_ERROR_FEATURE_NOT_PRESENT,
           "occlusion pool with pipelineStatistics rejected");

    // Valid single and multi-bit pools.
    VkQueryPool pool = VK_NULL_HANDLE;
    if (!make_stats_pool(ctx, 2, draw_stat_mask(), &pool)) return false;
    vkDestroyQueryPool(ctx.device, pool, nullptr);
    qci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
    qci.queryCount = 1;
    qci.pipelineStatistics =
        VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
    VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, &pool));
    vkDestroyQueryPool(ctx.device, pool, nullptr);
    return true;
}

struct QueryPair {
    uint64_t value;
    uint64_t available;
};

// Reads one query's packed values with 64-bit results + availability into
// `out` (last element is availability, written as a 64-bit value per spec).
bool read_query_values(Ctx& ctx, VkQueryPool pool, uint32_t index,
                       uint32_t words, std::vector<uint64_t>* out) {
    out->assign(words + 1, 0);
    const VkResult r = vkGetQueryPoolResults(
        ctx.device, pool, index, 1, out->size() * sizeof(uint64_t),
        out->data(), out->size() * sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    const bool avail = (*out)[words] != 0;
    EXPECT(r == (avail ? VK_SUCCESS : VK_NOT_READY),
           "get results availability result matches spec");
    return r == VK_SUCCESS || r == VK_NOT_READY;
}

void expect_stats(Ctx& ctx, VkQueryPool pool, uint32_t index,
                  const std::vector<uint64_t>& want, const char* label) {
    std::vector<uint64_t> got;
    if (!read_query_values(ctx, pool, index,
                           static_cast<uint32_t>(want.size()), &got))
        return;
    if (got.back() != 1 || !std::equal(want.begin(), want.end(), got.begin())) {
        std::fprintf(stderr, "FAIL: %s q%u available=%llu got=[", label, index,
                     static_cast<unsigned long long>(got.back()));
        for (size_t i = 0; i < want.size(); ++i)
            std::fprintf(stderr, "%s%llu", i ? "," : "",
                         static_cast<unsigned long long>(got[i]));
        std::fprintf(stderr, "] want=[");
        for (size_t i = 0; i < want.size(); ++i)
            std::fprintf(stderr, "%s%llu", i ? "," : "",
                         static_cast<unsigned long long>(want[i]));
        std::fprintf(stderr, "]\n");
        ++g_failures;
    } else {
        std::printf("pipeline_stats: %s = [", label);
        for (size_t i = 0; i < want.size(); ++i)
            std::printf("%s%llu", i ? "," : "",
                        static_cast<unsigned long long>(want[i]));
        std::printf("]\n");
    }
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool make_host_buffer(Ctx& ctx, VkDeviceSize size, Buffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &out->buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, out->buffer, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory));
    VK_CHECK(vkBindBufferMemory(ctx.device, out->buffer, out->memory, 0));
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &out->mapped));
    out->size = size;
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

VkShaderModule load_shader(Ctx& ctx, const std::string& name) {
    const std::string path = std::string(AURORA_SPV_DIR) + "/" + name;
    std::vector<uint8_t> blob = read_file(path);
    EXPECT(!blob.empty(), ("read shader " + path).c_str());
    if (blob.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(ctx.device, &si, nullptr, &m);
    EXPECT(r == VK_SUCCESS, ("vkCreateShaderModule " + name).c_str());
    return r == VK_SUCCESS ? m : VK_NULL_HANDLE;
}

bool create_compute_pipeline(Ctx& ctx, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkShaderModule module = load_shader(ctx, "stats_nop.spv");
    if (!module) return false;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                           nullptr, out);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    EXPECT(r == VK_SUCCESS, "compute pipeline created");
    return r == VK_SUCCESS;
}

bool test_compute_stats(Ctx& ctx) {
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!create_compute_pipeline(ctx, &pipe)) return false;
    const VkQueryPipelineStatisticFlags mask =
        VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
    VkQueryPool pool = VK_NULL_HANDLE;
    if (!make_stats_pool(ctx, 4, mask, &pool)) return false;
    Buffer scratch;
    if (!make_host_buffer(ctx, 512, &scratch)) return false;

    // Local size 4x2x1 = 8 invocations/workgroup. q0 accumulates two
    // dispatches (6 + 6 workgroups = 96 invocations); q1 is 8.
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 0, 3);
    vkCmdBeginQuery(ctx.cb, pool, 0, 0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdDispatch(ctx.cb, 3, 2, 1);
    vkCmdDispatch(ctx.cb, 1, 3, 2);
    vkCmdEndQuery(ctx.cb, pool, 0);
    vkCmdBeginQuery(ctx.cb, pool, 1, 0);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    vkCmdEndQuery(ctx.cb, pool, 1);
    if (!submit_cb(ctx)) return false;
    expect_stats(ctx, pool, 0, {96}, "compute two-dispatch invocations");
    expect_stats(ctx, pool, 1, {8}, "compute single-dispatch invocations");

    // 32-bit get layout: value (4) + availability (4), stride 8.
    struct Q32 { uint32_t value; uint32_t available; } q32[2]{};
    VkResult r = vkGetQueryPoolResults(
        ctx.device, pool, 0, 2, sizeof q32, q32, sizeof q32[0],
        VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    EXPECT(r == VK_SUCCESS, "32-bit multi-query get succeeds");
    EXPECT(q32[0].value == 96 && q32[0].available == 1 &&
               q32[1].value == 8 && q32[1].available == 1,
           "32-bit multi-query packed results");

    // cmdCopyQueryPoolResults with 32-bit values + availability into a
    // prefilled buffer at a non-zero dstOffset and stride.
    std::memset(scratch.mapped, 0x5A, 512);
    if (!begin_cb(ctx)) return false;
    vkCmdCopyQueryPoolResults(ctx.cb, pool, 0, 2, scratch.buffer, 16, 12,
                              VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (!submit_cb(ctx)) return false;
    const uint8_t* dst = static_cast<const uint8_t*>(scratch.mapped);
    uint32_t c0 = 0, a0 = 0, c1 = 0, a1 = 0;
    std::memcpy(&c0, dst + 16, 4);
    std::memcpy(&a0, dst + 20, 4);
    std::memcpy(&c1, dst + 28, 4);
    std::memcpy(&a1, dst + 32, 4);
    bool guard_ok = true;
    for (int i = 0; i < 16; ++i) guard_ok = guard_ok && dst[i] == 0x5A;
    for (int i = 36; i < 48; ++i) guard_ok = guard_ok && dst[i] == 0x5A;
    EXPECT(c0 == 96 && a0 == 1 && c1 == 8 && a1 == 1,
           "cmdCopyQueryPoolResults 32-bit stride/dstOffset layout");
    EXPECT(guard_ok, "cmdCopyQueryPoolResults preserves dstOffset guards");

    // Single-query stride zero is valid for both get and copy.
    uint64_t one = 0;
    r = vkGetQueryPoolResults(ctx.device, pool, 0, 1, sizeof one, &one, 0,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    EXPECT(r == VK_SUCCESS && one == 96,
           "single-query get accepts stride 0");
    std::memset(scratch.mapped, 0, 64);
    if (!begin_cb(ctx)) return false;
    vkCmdCopyQueryPoolResults(ctx.cb, pool, 1, 1, scratch.buffer, 0, 0,
                              VK_QUERY_RESULT_64_BIT);
    if (!submit_cb(ctx)) return false;
    uint64_t copied = 0;
    std::memcpy(&copied, scratch.mapped, 8);
    EXPECT(copied == 8, "single-query copy accepts stride 0");

    // Availability-only get on an unavailable query: VK_NOT_READY, the
    // availability word is zeroed and the result bytes are left untouched.
    vkResetQueryPool(ctx.device, pool, 1, 1);
    QueryPair qp{0x1234567890abcdefull, 0xffffffffffffffffull};
    r = vkGetQueryPoolResults(
        ctx.device, pool, 1, 1, sizeof qp, &qp, sizeof qp,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    EXPECT(r == VK_NOT_READY, "reset query get returns VK_NOT_READY");
    EXPECT(qp.value == 0x1234567890abcdefull && qp.available == 0,
           "unavailable get preserves result bytes and zeroes availability");
    r = vkGetQueryPoolResults(
        ctx.device, pool, 1, 1, sizeof qp, &qp, sizeof qp,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
            VK_QUERY_RESULT_PARTIAL_BIT);
    EXPECT(r == VK_SUCCESS || r == VK_NOT_READY,
           "PARTIAL unavailable get returns a documented result");
    EXPECT(qp.available == 0 && qp.value == 0,
           "PARTIAL unavailable get reports zero partial counters");
    r = vkGetQueryPoolResults(ctx.device, pool, 1, 1, sizeof qp, &qp,
                              sizeof qp,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    EXPECT(r == VK_NOT_READY,
           "WAIT on an unwritten query returns VK_NOT_READY");

    // reset_before_copy with availability: all 0xff prefilled bytes remain
    // unchanged for the result while the availability word becomes zero.
    std::memset(scratch.mapped, 0xFF, 64);
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 1, 1);
    vkCmdCopyQueryPoolResults(
        ctx.cb, pool, 1, 1, scratch.buffer, 0, sizeof(QueryPair),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (!submit_cb(ctx)) return false;
    uint64_t rawv = 0, rawa = 1;
    std::memcpy(&rawv, scratch.mapped, 8);
    std::memcpy(&rawa, static_cast<uint8_t*>(scratch.mapped) + 8, 8);
    EXPECT(rawv == 0xffffffffffffffffull && rawa == 0,
           "reset_before_copy preserves result bytes and writes avail=0");

    // Resetting a query makes it unavailable again; a new begin/end pair then
    // writes the new bounded counters and the empty pair reports zero.
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 1, 1);
    vkCmdBeginQuery(ctx.cb, pool, 1, 0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdDispatch(ctx.cb, 2, 1, 1);
    vkCmdEndQuery(ctx.cb, pool, 1);
    if (!submit_cb(ctx)) return false;
    expect_stats(ctx, pool, 1, {16}, "reset and re-begin dispatch result");
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 1, 1);
    vkCmdBeginQuery(ctx.cb, pool, 1, 0);
    vkCmdEndQuery(ctx.cb, pool, 1);
    if (!submit_cb(ctx)) return false;
    expect_stats(ctx, pool, 1, {0}, "empty re-begin zeroes counters");

    // Result/stride validation.
    VkResult bad = vkGetQueryPoolResults(
        ctx.device, pool, 0, 2, sizeof q32, q32, 4,
        VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    EXPECT(bad == VK_ERROR_INITIALIZATION_FAILED,
           "multi-query get rejects stride smaller than element");
    bad = vkGetQueryPoolResults(
        ctx.device, pool, 0, 1, 4, q32, sizeof q32[0],
        static_cast<VkQueryResultFlags>(0x80));
    EXPECT(bad == VK_ERROR_FEATURE_NOT_PRESENT,
           "get rejects unknown result flags");

    destroy_buffer(ctx, &scratch);
    vkDestroyQueryPool(ctx.device, pool, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    return true;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

bool create_image(Ctx& ctx, Image* out, VkFormat format,
                  VkImageUsageFlags usage) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {
        format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT
                                       : VK_IMAGE_ASPECT_COLOR_BIT,
        0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    return true;
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

struct Vertex3 {
    float pos[3];
    float color[3];
};

constexpr uint32_t kQuadVerts = 6;
const Vertex3 kQuad[kQuadVerts] = {
    {{-1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, -1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
};

bool create_graphics_pipeline(Ctx& ctx, VkRenderPass rp,
                              bool include_fragment, VkPipeline* out) {
    *out = VK_NULL_HANDLE;
    VkShaderModule vs = load_shader(ctx, "depth_tri.vert.spv");
    VkShaderModule fs = include_fragment
                            ? load_shader(ctx, "depth_tri.frag.spv")
                            : VK_NULL_HANDLE;
    if (!vs || (include_fragment && !fs)) return false;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkVertexInputBindingDescription bind{0, sizeof(Vertex3),
                                         VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex3, pos))};
    attrs[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
                static_cast<uint32_t>(offsetof(Vertex3, color))};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &bind;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, static_cast<float>(kW), static_cast<float>(kH), 0, 1};
    VkRect2D sc{{0, 0}, {kW, kH}};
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
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                         VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkGraphicsPipelineCreateInfo gp{};
    gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp.stageCount = include_fragment ? 2u : 1u;
    gp.pStages = stages;
    gp.pVertexInputState = &vis;
    gp.pInputAssemblyState = &ias;
    gp.pViewportState = &vps;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pColorBlendState = &cbs;
    gp.layout = layout;
    gp.renderPass = rp;
    VkResult r = vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gp,
                                           nullptr, out);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    if (fs) vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    EXPECT(r == VK_SUCCESS, "graphics pipeline created");
    return r == VK_SUCCESS;
}

bool test_graphics_stats(Ctx& ctx) {
    Image color;
    if (!create_image(ctx, &color, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return false;
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    rpi.dependencyCount = 1;
    rpi.pDependencies = &dep;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &color.view;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipeline vertex_only = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(ctx, rp, true, &pipe) ||
        !create_graphics_pipeline(ctx, rp, false, &vertex_only))
        return false;
    Buffer vb;
    if (!make_host_buffer(ctx, sizeof(kQuad), &vb)) return false;
    std::memcpy(vb.mapped, kQuad, sizeof(kQuad));

    const VkQueryPipelineStatisticFlags mask = draw_stat_mask();
    VkQueryPool pool = VK_NULL_HANDLE;
    if (!make_stats_pool(ctx, 4, mask, &pool)) return false;

    auto begin_pass = [&]() {
        VkClearValue clear{};
        clear.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = rp;
        rbi.framebuffer = fb;
        rbi.renderArea = {{0, 0}, {kW, kH}};
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    };
    VkDeviceSize off = 0;
    const uint64_t pixels = kW * kH;
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 0, 4);
    begin_pass();
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdBeginQuery(ctx.cb, pool, 0, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndQuery(ctx.cb, pool, 0);
    vkCmdBeginQuery(ctx.cb, pool, 1, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndQuery(ctx.cb, pool, 1);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, vertex_only);
    vkCmdBeginQuery(ctx.cb, pool, 2, 0);
    vkCmdDraw(ctx.cb, kQuadVerts, 1, 0, 0);
    vkCmdEndQuery(ctx.cb, pool, 2);
    vkCmdEndRenderPass(ctx.cb);
    vkCmdBeginQuery(ctx.cb, pool, 3, 0);
    vkCmdEndQuery(ctx.cb, pool, 3);
    if (!submit_cb(ctx)) return false;

    const uint64_t ia_v = kQuadVerts;
    const uint64_t ia_p = 2;
    const uint64_t fs = pixels;
    expect_stats(ctx, pool, 0,
                 {2 * ia_v, 2 * ia_p, 2 * ia_v, 2 * ia_p, 2 * ia_p,
                  2 * fs},
                 "graphics two draws six counters");
    expect_stats(ctx, pool, 1, {ia_v, ia_p, ia_v, ia_p, ia_p, fs},
                 "graphics single draw six counters");
    expect_stats(ctx, pool, 2, {ia_v, ia_p, ia_v, ia_p, ia_p, 0},
                 "vertex-only pipeline counters");
    expect_stats(ctx, pool, 3, {0, 0, 0, 0, 0, 0},
                 "empty statistics query outside render pass");

    // 64-bit copy of six packed counters + availability (7 u64 words) into a
    // host buffer at dstOffset=16, stride=7*8=56.
    Buffer out;
    if (!make_host_buffer(ctx, 512, &out)) return false;
    std::memset(out.mapped, 0xA5, 512);
    if (!begin_cb(ctx)) return false;
    vkCmdCopyQueryPoolResults(
        ctx.cb, pool, 0, 2, out.buffer, 16, 7 * sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (!submit_cb(ctx)) return false;
    uint64_t got0[7] = {}, got1[7] = {};
    std::memcpy(got0, static_cast<uint8_t*>(out.mapped) + 16, sizeof got0);
    std::memcpy(got1, static_cast<uint8_t*>(out.mapped) + 16 + 56,
                sizeof got1);
    EXPECT(got0[0] == 2 * ia_v && got0[5] == 2 * fs && got0[6] == 1,
           "64-bit multi-counter copy query 0");
    EXPECT(got1[0] == ia_v && got1[5] == fs && got1[6] == 1,
           "64-bit multi-counter copy query 1");
    bool guard_ok = true;
    const uint8_t* raw = static_cast<const uint8_t*>(out.mapped);
    for (int i = 0; i < 16; ++i) guard_ok = guard_ok && raw[i] == 0xA5;
    for (int i = 16 + 56 + 56; i < 16 + 56 + 56 + 16; ++i)
        guard_ok = guard_ok && raw[i] == 0xA5;
    EXPECT(guard_ok, "multi-counter copy preserves dstOffset/stride guards");

    // 32-bit get of all six counters: 6*4 value bytes + 4-byte availability.
    struct {
        uint32_t v[6];
        uint32_t avail;
    } q32{};
    VkResult r = vkGetQueryPoolResults(
        ctx.device, pool, 0, 1, sizeof q32, &q32, sizeof q32,
        VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    EXPECT(r == VK_SUCCESS && q32.v[0] == 2 * ia_v &&
               q32.v[5] == 2 * fs && q32.avail == 1,
           "32-bit six-counter get layout");

    // Stride smaller than the 28-byte 32-bit element is rejected for a
    // multi-query range.
    r = vkGetQueryPoolResults(ctx.device, pool, 0, 2, sizeof q32, &q32, 20,
                              VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    EXPECT(r == VK_ERROR_INITIALIZATION_FAILED,
           "multi-counter hard get rejects undersized stride");

    destroy_buffer(ctx, &out);
    destroy_buffer(ctx, &vb);
    vkDestroyQueryPool(ctx.device, pool, nullptr);
    vkDestroyPipeline(ctx.device, vertex_only, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    destroy_image(ctx, &color);
    return true;
}

bool test_query_command_validation(Ctx& ctx) {
    VkQueryPool stats = VK_NULL_HANDLE;
    if (!make_stats_pool(ctx, 4,
                         VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT,
                         &stats))
        return false;
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 2;
    VkQueryPool ts = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, &ts));

    // Timestamp pools reject begin/end.
    if (!begin_cb(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, ts, 0, 0);
    vkCmdEndQuery(ctx.cb, ts, 0);
    if (!submit_cb(ctx)) return false;
    std::vector<uint64_t> vals;
    read_query_values(ctx, ts, 0, 1, &vals);
    EXPECT(vals[1] == 0, "timestamp pool begin/end rejected");

    // End without begin, nested begin, mismatched end, reset while active and
    // unsupported control flags all fail loudly without corrupting pairing.
    if (!begin_cb(ctx)) return false;
    vkCmdEndQuery(ctx.cb, stats, 0);
    vkCmdBeginQuery(ctx.cb, stats, 1, 0);
    vkCmdBeginQuery(ctx.cb, stats, 2, 0);  // nested -> rejected
    vkCmdEndQuery(ctx.cb, stats, 3);        // mismatched -> rejected
    vkCmdResetQueryPool(ctx.cb, stats, 1, 1);  // active pool -> rejected
    vkCmdEndQuery(ctx.cb, stats, 1);        // matching end succeeds
    vkCmdBeginQuery(ctx.cb, stats, 2,
                    static_cast<VkQueryControlFlags>(0x2));  // rejected
    vkCmdEndQuery(ctx.cb, stats, 2);        // no active -> rejected
    if (!submit_cb(ctx)) return false;
    read_query_values(ctx, stats, 0, 1, &vals);
    EXPECT(vals[1] == 0, "end without begin leaves query unavailable");
    expect_stats(ctx, stats, 1, {0}, "matching end after rejected ops");
    read_query_values(ctx, stats, 2, 1, &vals);
    EXPECT(vals[1] == 0, "unsupported begin flags rejected");
    read_query_values(ctx, stats, 3, 1, &vals);
    EXPECT(vals[1] == 0, "mismatched end rejected");

    // Active statistics query at end of recording is rejected.
    if (!begin_cb(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, stats, 0, 0);
    EXPECT(vkEndCommandBuffer(ctx.cb) != VK_SUCCESS,
           "vkEndCommandBuffer rejects an active statistics query");
    vkResetCommandBuffer(ctx.cb, 0);

    // API range/availability validation.
    EXPECT(vkGetQueryPoolResults(ctx.device, stats, 3, 2, sizeof(uint64_t),
                                 &vals[0], sizeof(uint64_t),
                                 VK_QUERY_RESULT_64_BIT) ==
               VK_ERROR_INITIALIZATION_FAILED,
           "out-of-range statistics get rejected");
    vkResetQueryPool(ctx.device, stats, 4, 1);  // out-of-range: logs only
    vkDestroyQueryPool(ctx.device, ts, nullptr);
    vkDestroyQueryPool(ctx.device, stats, nullptr);
    return true;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_pipeline_statistics: setup failed\n");
        return 1;
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    std::printf("pipeline_statistics device: %s\n", props.deviceName);
    bool ok = true;
    ok = ok && test_feature_and_pool_validation(ctx);
    ok = ok && test_compute_stats(ctx);
    ok = ok && test_graphics_stats(ctx);
    ok = ok && test_query_command_validation(ctx);
    vkDestroyCommandPool(ctx.device, ctx.pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    EXPECT(aurora_icd_live_objects() == 0, "all ICD objects released");
    if (!ok) return 1;
    if (g_failures) {
        std::fprintf(stderr, "test_pipeline_statistics: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_pipeline_statistics: PASS\n");
    return 0;
}
