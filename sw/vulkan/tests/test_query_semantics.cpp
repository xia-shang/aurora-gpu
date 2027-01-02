// Vulkan query pool and query command spec/CTS semantics tests for the
// Aurora Vulkan ICD (RefBackend host path and SimBackend RTL command path).
//
// Spec coverage added beyond the legacy timestamp/occlusion/pipeline-stats
// suites:
//   * VK_EXT_host_query_reset feature/extension gating on a Vulkan 1.1
//     instance, host reset EXT entry point alias, and host reset availability;
//   * occlusionQueryPrecise gating of VK_QUERY_CONTROL_PRECISE_BIT and loud
//     rejection of PRECISE_BIT on pipeline-statistics pools;
//   * VK_QUERY_RESULT_PARTIAL_BIT rejection for timestamp pools and
//     VK_SUCCESS partial-result semantics for unavailable queries;
//   * result pointer/stride/dstOffset alignment, TRANSFER_DST destination
//     usage, and unavailable result bytes left untouched;
//   * timestamp writes at VK_PIPELINE_STAGE_HOST_BIT and rejection of a
//     second timestamp write to an already-available query;
//   * multiview render-pass query ranges: timestamp/occlusion/pipeline-
//     statistics consume N consecutive pool entries, write totals to the
//     first entry and zero to the rest, reject out-of-range ranges and
//     active-range reset/copy overlap, and reject ranges containing an
//     already-available query.
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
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

constexpr uint32_t kW = 4;
constexpr uint32_t kH = 4;

struct DeviceCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init(uint32_t api_version, bool precise, bool stats, bool inherited,
              bool host_reset, bool multiview, bool enable_hqr_ext,
              bool hqr_feature, bool check_live = true,
              bool enable_maintenance7 = false) {
        if (check_live)
            EXPECT(aurora_icd_live_objects() == 0,
                   "ICD starts with live objects");
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = api_version;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        EXPECT(count == 1, "one physical device");
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));

        VkPhysicalDeviceFeatures features{};
        features.occlusionQueryPrecise = precise ? VK_TRUE : VK_FALSE;
        features.pipelineStatisticsQuery = stats ? VK_TRUE : VK_FALSE;
        features.inheritedQueries = inherited ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceMultiviewFeatures mv{};
        mv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES;
        mv.multiview = multiview ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceHostQueryResetFeatures hqr{};
        hqr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
        hqr.hostQueryReset = hqr_feature ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceMaintenance7FeaturesKHR m7{};
        m7.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR;
        m7.maintenance7 = enable_maintenance7 ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features = features;
        f2.pNext = &mv;
        mv.pNext = &hqr;
        hqr.pNext = enable_maintenance7 ? &m7 : nullptr;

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
        const char* exts[2] = {"VK_EXT_host_query_reset",
                               "VK_KHR_maintenance7"};
        uint32_t ext_count = 0;
        if (enable_hqr_ext) exts[ext_count++] = "VK_EXT_host_query_reset";
        if (enable_maintenance7) exts[ext_count++] = "VK_KHR_maintenance7";
        if (ext_count) {
            dci.enabledExtensionCount = ext_count;
            dci.ppEnabledExtensionNames = exts;
        }
        VkResult dr = vkCreateDevice(phys, &dci, nullptr, &device);
        if (dr != VK_SUCCESS) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
            phys = VK_NULL_HANDLE;
            device = VK_NULL_HANDLE;
            return false;
        }
        vkGetDeviceQueue(device, 0, 0, &queue);
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = 0;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHECK(vkCreateCommandPool(device, &pci, nullptr, &pool));
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cb));
        if (check_live)
            (void)host_reset;  // host reset is exercised through the API.
        return true;
    }

    void destroy() {
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        device = VK_NULL_HANDLE;
        pool = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }
};

bool begin_cb(DeviceCtx& ctx) {
    VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
    return true;
}

bool submit_cb(DeviceCtx& ctx) {
    VK_CHECK(vkEndCommandBuffer(ctx.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (r == VK_SUCCESS) VK_CHECK(vkQueueWaitIdle(ctx.queue));
    return r == VK_SUCCESS;
}

bool make_pool(DeviceCtx& ctx, VkQueryType type, uint32_t count,
               VkQueryPipelineStatisticFlags stats, VkQueryPool* pool) {
    *pool = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = type;
    qci.queryCount = count;
    qci.pipelineStatistics = stats;
    VK_CHECK(vkCreateQueryPool(ctx.device, &qci, nullptr, pool));
    return true;
}

VkResult read_result(DeviceCtx& ctx, VkQueryPool pool, uint32_t index,
                     uint64_t* value, uint32_t* available,
                     VkQueryResultFlags extra = 0) {
    struct Pair {
        uint64_t value;
        uint64_t available;
    } r{0, 0xFFFFFFFFFFFFFFFFull};
    const VkResult res = vkGetQueryPoolResults(
        ctx.device, pool, index, 1, sizeof r, &r, sizeof r,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
            extra);
    if (value) *value = r.value;
    if (available) *available = static_cast<uint32_t>(r.available);
    return res;
}

bool expect_value(DeviceCtx& ctx, VkQueryPool pool, uint32_t index,
                  uint64_t want, const char* label) {
    uint64_t value = 0;
    uint32_t available = 0;
    VkResult res = read_result(ctx, pool, index, &value, &available);
    const bool ok = res == VK_SUCCESS && available != 0 && value == want;
    if (!ok) {
        std::fprintf(stderr,
                     "FAIL: %s q%u res=%d avail=%u value=%llu want=%llu\n",
                     label, index, static_cast<int>(res), available,
                     static_cast<unsigned long long>(value),
                     static_cast<unsigned long long>(want));
        ++g_failures;
    }
    return ok;
}

bool expect_unavailable(DeviceCtx& ctx, VkQueryPool pool, uint32_t index,
                        const char* label) {
    uint64_t value = 0;
    uint32_t available = 1;
    VkResult res = read_result(ctx, pool, index, &value, &available);
    const bool ok = res == VK_NOT_READY && available == 0 && value == 0;
    if (!ok) {
        std::fprintf(stderr,
                     "FAIL: %s q%u res=%d avail=%u value=%llu\n", label,
                     index, static_cast<int>(res), available,
                     static_cast<unsigned long long>(value));
        ++g_failures;
    }
    return ok;
}

// ---------------------------------------------------------------------------
// VK_EXT_host_query_reset feature/extension gating and EXT alias
// ---------------------------------------------------------------------------
bool test_host_query_reset_gating() {
    // Vulkan 1.1 instance: hostQueryReset feature requires the enabled EXT.
    DeviceCtx bad;
    const bool rejected =
        !bad.init(VK_API_VERSION_1_1, false, false, false, true, false,
                  false, true, false);
    EXPECT(rejected, "1.1 hostQueryReset without VK_EXT_host_query_reset "
                     "must fail device creation");
    bad.destroy();

    DeviceCtx ctx;
    if (!ctx.init(VK_API_VERSION_1_1, true, true, true, true, true,
                      true, true, false)) return false;
    PFN_vkResetQueryPoolEXT reset_ext =
        reinterpret_cast<PFN_vkResetQueryPoolEXT>(
            vkGetDeviceProcAddr(ctx.device, "vkResetQueryPoolEXT"));
    EXPECT(reset_ext != nullptr,
           "vkGetDeviceProcAddr resolves vkResetQueryPoolEXT");
    if (!reset_ext) return false;

    VkQueryPool pool = VK_NULL_HANDLE;
    if (!make_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 2, 0, &pool)) return false;
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 0, 2);
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 1);
    if (!submit_cb(ctx)) return false;
    uint32_t a0 = 0, a1 = 0;
    uint64_t v0 = 0, v1 = 0;
    read_result(ctx, pool, 0, &v0, &a0);
    read_result(ctx, pool, 1, &v1, &a1);
    EXPECT(a0 && a1 && v0 != 0 && v1 != 0, "timestamps available before reset");
    reset_ext(ctx.device, pool, 0, 1);
    read_result(ctx, pool, 0, &v0, &a0);
    read_result(ctx, pool, 1, &v1, &a1);
    EXPECT(a0 == 0, "vkResetQueryPoolEXT clears availability of q0");
    EXPECT(a1 != 0, "vkResetQueryPoolEXT leaves q1 available");
    vkDestroyQueryPool(ctx.device, pool, nullptr);
    ctx.destroy();
    return true;
}

// ---------------------------------------------------------------------------
// PRECISE_BIT feature/type gating and begin-while-available rejection
// ---------------------------------------------------------------------------
bool test_precise_and_begin_availability() {
    DeviceCtx no_precise;
    if (!no_precise.init(VK_API_VERSION_1_3, false, true, true, true,
                             false, true, true, false)) return false;
    VkQueryPool occ = VK_NULL_HANDLE;
    if (!make_pool(no_precise, VK_QUERY_TYPE_OCCLUSION, 2, 0, &occ))
        return false;
    if (!begin_cb(no_precise)) return false;
    vkCmdBeginQuery(no_precise.cb, occ, 0, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdEndQuery(no_precise.cb, occ, 0);
    if (!submit_cb(no_precise)) return false;
    expect_unavailable(no_precise, occ, 0,
                       "PRECISE without occlusionQueryPrecise rejected");
    vkDestroyQueryPool(no_precise.device, occ, nullptr);
    no_precise.destroy();

    DeviceCtx ctx;
    if (!ctx.init(VK_API_VERSION_1_3, true, true, true, true, false,
                      true, true, false)) return false;
    if (!make_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 2, 0, &occ)) return false;
    VkQueryPool stats = VK_NULL_HANDLE;
    if (!make_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 2,
                   VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
                   &stats))
        return false;

    // Precise occlusion query accepted and available after an empty range.
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, occ, 0, 2);
    vkCmdResetQueryPool(ctx.cb, stats, 0, 2);
    vkCmdBeginQuery(ctx.cb, occ, 0, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdEndQuery(ctx.cb, occ, 0);
    // PRECISE on pipeline statistics is invalid even though the feature is
    // enabled; the rejected begin leaves no active query.
    vkCmdBeginQuery(ctx.cb, stats, 0, VK_QUERY_CONTROL_PRECISE_BIT);
    vkCmdEndQuery(ctx.cb, stats, 0);
    if (!submit_cb(ctx)) return false;
    expect_value(ctx, occ, 0, 0, "precise empty occlusion query");
    expect_unavailable(ctx, stats, 0, "precise pipeline-statistics rejected");

    // Reset and begin in the same command buffer is valid even though the
    // query was available when the command buffer was recorded.
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, occ, 0, 1);
    vkCmdBeginQuery(ctx.cb, occ, 0, 0);
    vkCmdEndQuery(ctx.cb, occ, 0);
    if (!submit_cb(ctx)) return false;
    expect_value(ctx, occ, 0, 0, "reset-then-begin executes in order");

    // Beginning an already-available query without a reset is rejected at
    // execution; the prior result remains available and unchanged.  This
    // poisons the device, so do it last on this context.
    if (!begin_cb(ctx)) return false;
    vkCmdBeginQuery(ctx.cb, occ, 0, 0);
    vkCmdEndQuery(ctx.cb, occ, 0);
    EXPECT(!submit_cb(ctx), "begin on available query rejected at execution");
    expect_value(ctx, occ, 0, 0, "rejected begin preserves prior result");

    vkDestroyQueryPool(ctx.device, stats, nullptr);
    vkDestroyQueryPool(ctx.device, occ, nullptr);
    ctx.destroy();
    return true;
}

// ---------------------------------------------------------------------------
// Timestamp HOST stage, repeated write rejection, timestamp PARTIAL rejection
// ---------------------------------------------------------------------------
struct HostBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool make_buffer(DeviceCtx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                 HostBuffer* b) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &b->buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, b->buffer, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &b->memory));
    VK_CHECK(vkBindBufferMemory(ctx.device, b->buffer, b->memory, 0));
    VK_CHECK(vkMapMemory(ctx.device, b->memory, 0, VK_WHOLE_SIZE, 0,
                         &b->mapped));
    b->size = size;
    return true;
}

void destroy_buffer(DeviceCtx& ctx, HostBuffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = HostBuffer{};
}

bool test_timestamp_semantics() {
    DeviceCtx ctx;
    if (!ctx.init(VK_API_VERSION_1_3, true, true, true, true, false,
                      true, true, false, true)) return false;
    VkQueryPool pool = VK_NULL_HANDLE;
    if (!make_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 4, 0, &pool)) return false;
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 0, 4);
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_HOST_BIT, pool, 0);
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 1);
    if (!submit_cb(ctx)) return false;
    uint64_t v0 = 0, v1 = 0;
    uint32_t a0 = 0, a1 = 0;
    read_result(ctx, pool, 0, &v0, &a0);
    read_result(ctx, pool, 1, &v1, &a1);
    EXPECT(a0 != 0 && v0 != 0, "HOST-stage timestamp written and available");
    EXPECT(a1 != 0 && v1 != 0, "TOP_OF_PIPE timestamp written and available");
    EXPECT(v0 <= v1, "HOST-stage timestamp precedes later submission command");

    // VK_KHR_maintenance7: a 32-bit unsigned query result is the 32 least
    // significant bits of the equivalent 64-bit result (wrap on overflow).
    // Read the same timestamp with and without VK_QUERY_RESULT_64_BIT and
    // verify the low word matches, with and without availability, and via
    // vkCmdCopyQueryPoolResults.
    {
        struct {
            uint32_t value;
            uint32_t available;
        } r32{0xDEADBEEFu, 0xFEEDFACEu};
        const VkResult res32 = vkGetQueryPoolResults(
            ctx.device, pool, 0, 1, sizeof r32, &r32, sizeof r32,
            VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        EXPECT(res32 == VK_SUCCESS && r32.available == 1 &&
                   r32.value == static_cast<uint32_t>(v0),
               "maintenance7 32-bit timestamp result equals low 32 bits of "
               "64-bit result (with availability)");
        struct {
            uint64_t value;
            uint64_t available;
        } r64{0, 0};
        EXPECT(vkGetQueryPoolResults(
                   ctx.device, pool, 0, 1, sizeof r64, &r64, sizeof r64,
                   VK_QUERY_RESULT_64_BIT |
                       VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) == VK_SUCCESS &&
                   r64.value == v0 && r64.available == 1 &&
                   static_cast<uint32_t>(r64.value) == r32.value,
               "maintenance7 32-bit/64-bit timestamp results agree on the low "
               "word");
        HostBuffer copy32;
        if (!make_buffer(ctx, 32, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &copy32))
            return false;
        std::memset(copy32.mapped, 0, 32);
        if (!begin_cb(ctx)) return false;
        vkCmdCopyQueryPoolResults(ctx.cb, pool, 0, 1, copy32.buffer, 0, 8,
                                  0);
        if (!submit_cb(ctx)) return false;
        uint32_t copied32 = 0;
        std::memcpy(&copied32, copy32.mapped, 4);
        EXPECT(copied32 == static_cast<uint32_t>(v0),
               "maintenance7 vkCmdCopyQueryPoolResults 32-bit result equals "
               "low 32 bits of 64-bit result");
        destroy_buffer(ctx, &copy32);
    }

    // Timestamp pools reject PARTIAL_BIT for both get and copy.
    struct Pair {
        uint64_t value;
        uint64_t available;
    } pair{0x1111111111111111ull, 0x2222222222222222ull};
    VkResult r = vkGetQueryPoolResults(
        ctx.device, pool, 0, 1, sizeof pair, &pair, sizeof pair,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_PARTIAL_BIT);
    EXPECT(r != VK_SUCCESS, "timestamp get rejects PARTIAL_BIT");
    EXPECT(pair.value == 0x1111111111111111ull,
           "rejected PARTIAL get leaves pData untouched");

    HostBuffer dst;
    if (!make_buffer(ctx, 32, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &dst))
        return false;
    std::memset(dst.mapped, 0x5A, 32);
    if (!begin_cb(ctx)) return false;
    vkCmdCopyQueryPoolResults(ctx.cb, pool, 0, 1, dst.buffer, 0, 8,
                              VK_QUERY_RESULT_64_BIT |
                                  VK_QUERY_RESULT_PARTIAL_BIT);
    if (!submit_cb(ctx)) return false;
    bool unchanged = true;
    for (int i = 0; i < 32; ++i)
        unchanged = unchanged &&
                    static_cast<uint8_t*>(dst.mapped)[i] == 0x5A;
    EXPECT(unchanged, "timestamp copy rejects PARTIAL_BIT");

    // A second timestamp write to the still-available query is rejected at
    // execution without overwriting the previous timestamp.
    if (!begin_cb(ctx)) return false;
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 0);
    EXPECT(!submit_cb(ctx), "write to available timestamp query rejected");
    uint64_t v0_after = 0;
    uint32_t a0_after = 0;
    read_result(ctx, pool, 0, &v0_after, &a0_after);
    EXPECT(a0_after != 0 && v0_after == v0,
           "rejected timestamp write preserved prior value");

    destroy_buffer(ctx, &dst);
    vkDestroyQueryPool(ctx.device, pool, nullptr);
    ctx.destroy();
    return true;
}

bool test_result_alignment_and_partial() {
    DeviceCtx ctx;
    if (!ctx.init(VK_API_VERSION_1_3, true, true, true, true, false,
                      true, true, false)) return false;
    VkQueryPool pool = VK_NULL_HANDLE;
    if (!make_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 4, 0, &pool)) return false;
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 0, 4);
    vkCmdBeginQuery(ctx.cb, pool, 0, 0);
    vkCmdEndQuery(ctx.cb, pool, 0);
    if (!submit_cb(ctx)) return false;
    expect_value(ctx, pool, 0, 0, "available occlusion query 0");

    // Misaligned 64-bit result pointers and strides fail loudly.
    alignas(8) uint8_t raw[64];
    std::memset(raw, 0x33, sizeof raw);
    VkResult r = vkGetQueryPoolResults(
        ctx.device, pool, 0, 1, 64, raw + 4, 16, VK_QUERY_RESULT_64_BIT);
    EXPECT(r == VK_ERROR_INITIALIZATION_FAILED,
           "misaligned 64-bit pData rejected");
    r = vkGetQueryPoolResults(ctx.device, pool, 0, 2, 64, raw, 12,
                              VK_QUERY_RESULT_64_BIT);
    EXPECT(r == VK_ERROR_INITIALIZATION_FAILED,
           "non-8-byte multiple multi-query stride rejected");
    uint64_t single = 0;
    r = vkGetQueryPoolResults(ctx.device, pool, 0, 1, sizeof single, &single,
                              0, VK_QUERY_RESULT_64_BIT);
    EXPECT(r == VK_SUCCESS, "single-query stride zero accepted");
    r = vkGetQueryPoolResults(
        ctx.device, pool, 0, 2, sizeof raw, raw, 16,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_PARTIAL_BIT |
            VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    EXPECT(r == VK_SUCCESS, "PARTIAL mixed availability returns VK_SUCCESS");
    uint64_t q0 = 0, q1 = 0, a0 = 0, a1 = 0;
    std::memcpy(&q0, raw, 8);
    std::memcpy(&a0, raw + 8, 8);
    std::memcpy(&q1, raw + 16, 8);
    std::memcpy(&a1, raw + 24, 8);
    EXPECT(q0 == 0 && a0 == 1 && q1 == 0 && a1 == 0,
           "PARTIAL reports zero partial result and availability zero");

    // Unavailable result bytes are untouched without PARTIAL.
    struct QPair {
        uint64_t value;
        uint64_t available;
    } qp{0xDEADBEEFCAFEF00Dull, 0x123456789ABCDEF0ull};
    r = vkGetQueryPoolResults(
        ctx.device, pool, 1, 1, sizeof qp, &qp, sizeof qp,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    EXPECT(r == VK_NOT_READY, "unavailable query get returns VK_NOT_READY");
    EXPECT(qp.value == 0xDEADBEEFCAFEF00Dull && qp.available == 0,
           "unavailable get preserves result bytes and writes zero avail");
    qp = {0xDEADBEEFCAFEF00Dull, 0x123456789ABCDEF0ull};
    r = vkGetQueryPoolResults(
        ctx.device, pool, 1, 1, sizeof qp, &qp, sizeof qp,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_PARTIAL_BIT |
            VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    EXPECT(r == VK_SUCCESS && qp.value == 0 && qp.available == 0,
           "all-unavailable PARTIAL returns VK_SUCCESS with zero partial");

    // Copy validation: TRANSFER_DST usage, 64-bit dstOffset alignment, and
    // unavailable availability copy.
    HostBuffer no_dst;
    if (!make_buffer(ctx, 32, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &no_dst))
        return false;
    std::memset(no_dst.mapped, 0x77, 32);
    if (!begin_cb(ctx)) return false;
    vkCmdCopyQueryPoolResults(ctx.cb, pool, 0, 1, no_dst.buffer, 0, 8,
                              VK_QUERY_RESULT_64_BIT);
    if (!submit_cb(ctx)) return false;
    bool nodst_ok = true;
    for (int i = 0; i < 32; ++i)
        nodst_ok = nodst_ok &&
                   static_cast<uint8_t*>(no_dst.mapped)[i] == 0x77;
    EXPECT(nodst_ok, "copy to buffer without TRANSFER_DST rejected");
    destroy_buffer(ctx, &no_dst);

    HostBuffer dst;
    if (!make_buffer(ctx, 64, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &dst))
        return false;
    std::memset(dst.mapped, 0x66, 64);
    if (!begin_cb(ctx)) return false;
    vkCmdCopyQueryPoolResults(ctx.cb, pool, 0, 1, dst.buffer, 4, 8,
                              VK_QUERY_RESULT_64_BIT);
    vkCmdCopyQueryPoolResults(ctx.cb, pool, 0, 1, dst.buffer, 32, 8,
                              VK_QUERY_RESULT_64_BIT);
    if (!submit_cb(ctx)) return false;
    uint64_t copied = 0;
    std::memcpy(&copied, static_cast<uint8_t*>(dst.mapped) + 32, 8);
    const bool guard = static_cast<uint8_t*>(dst.mapped)[4] == 0x66;
    EXPECT(copied == 0 && guard,
           "misaligned copy offset rejected while aligned copy succeeds");

    // Copy unavailable query with availability: value bytes preserved,
    // availability word zeroed.
    std::memset(dst.mapped, 0x99, 64);
    if (!begin_cb(ctx)) return false;
    vkCmdCopyQueryPoolResults(
        ctx.cb, pool, 1, 1, dst.buffer, 0, 16,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (!submit_cb(ctx)) return false;
    uint64_t cval = 0, cavail = 1;
    std::memcpy(&cval, dst.mapped, 8);
    std::memcpy(&cavail, static_cast<uint8_t*>(dst.mapped) + 8, 8);
    EXPECT(cval == 0x9999999999999999ull && cavail == 0,
           "unavailable copy preserves result bytes and zeroes availability");

    destroy_buffer(ctx, &dst);
    vkDestroyQueryPool(ctx.device, pool, nullptr);
    ctx.destroy();
    return true;
}

// ---------------------------------------------------------------------------
// Query range validation (firstQuery < pool queryCount) and host-side
// multithreaded query-pool/memory stress.
// ---------------------------------------------------------------------------
bool test_query_range_and_thread_safety() {
    DeviceCtx ctx;
    if (!ctx.init(VK_API_VERSION_1_3, true, true, true, true, false,
                      true, true, false))
        return false;
    VkQueryPool pool = VK_NULL_HANDLE;
    if (!make_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 2, 0, &pool)) return false;

    alignas(8) uint64_t sentinel = 0x1122334455667788ull;
    VkResult r = vkGetQueryPoolResults(
        ctx.device, pool, 2, 0, sizeof sentinel, &sentinel, sizeof sentinel,
        VK_QUERY_RESULT_64_BIT);
    EXPECT(r == VK_ERROR_INITIALIZATION_FAILED,
           "get rejects firstQuery equal to pool queryCount even for zero "
           "queries");
    EXPECT(sentinel == 0x1122334455667788ull,
           "rejected zero-query get leaves pData untouched");
    r = vkGetQueryPoolResults(ctx.device, pool, 0, 0, sizeof sentinel,
                              &sentinel, sizeof sentinel,
                              VK_QUERY_RESULT_64_BIT);
    EXPECT(r == VK_SUCCESS,
           "zero-query get with valid firstQuery returns VK_SUCCESS");

    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 0, 2);
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 0);
    if (!submit_cb(ctx)) return false;
    uint64_t v0 = 0;
    uint32_t a0 = 0;
    read_result(ctx, pool, 0, &v0, &a0);
    EXPECT(a0 != 0 && v0 != 0, "timestamp seed for range validation");

    // Invalid host/command reset ranges must leave the available query
    // untouched (firstQuery must be strictly less than the pool count).
    vkResetQueryPool(ctx.device, pool, 2, 0);
    read_result(ctx, pool, 0, &v0, &a0);
    EXPECT(a0 != 0 && v0 != 0,
           "host reset with firstQuery == pool queryCount is rejected");
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, pool, 2, 0);
    if (!submit_cb(ctx)) return false;
    read_result(ctx, pool, 0, &v0, &a0);
    EXPECT(a0 != 0 && v0 != 0,
           "command reset with firstQuery == pool queryCount is rejected");

    // Invalid zero-count copy range is rejected without touching the buffer.
    HostBuffer dst;
    if (!make_buffer(ctx, 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &dst))
        return false;
    std::memset(dst.mapped, 0x5A, 16);
    if (!begin_cb(ctx)) return false;
    vkCmdCopyQueryPoolResults(ctx.cb, pool, 2, 0, dst.buffer, 0, 0,
                              VK_QUERY_RESULT_64_BIT);
    if (!submit_cb(ctx)) return false;
    bool unchanged = true;
    for (int i = 0; i < 16; ++i)
        unchanged =
            unchanged && static_cast<uint8_t*>(dst.mapped)[i] == 0x5A;
    EXPECT(unchanged,
           "copy with firstQuery == pool queryCount is rejected and leaves "
           "the destination untouched");
    destroy_buffer(ctx, &dst);

    // Host-side concurrent query-pool creation/reset/result read/destruction
    // and device-memory allocate/map/free stress the shared device-memory
    // registry (Vulkan object creation and host memory APIs are thread-safe
    // when operating on distinct objects).
    constexpr int kThreads = 8;
    constexpr int kIterations = 32;
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&]() {
            for (int i = 0; i < kIterations; ++i) {
                VkQueryPoolCreateInfo qci{};
                qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qci.queryCount = 4;
                VkQueryPool q = VK_NULL_HANDLE;
                if (vkCreateQueryPool(ctx.device, &qci, nullptr, &q) !=
                        VK_SUCCESS ||
                    q == VK_NULL_HANDLE) {
                    ++errors;
                    continue;
                }
                vkResetQueryPool(ctx.device, q, 0, 4);
                struct Pair {
                    uint64_t value;
                    uint64_t available;
                } pair{7, 99};
                const VkResult pr = vkGetQueryPoolResults(
                    ctx.device, q, 0, 1, sizeof pair, &pair, sizeof pair,
                    VK_QUERY_RESULT_64_BIT |
                        VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
                if (pr != VK_NOT_READY || pair.available != 0)
                    ++errors;
                vkDestroyQueryPool(ctx.device, q, nullptr);

                VkMemoryAllocateInfo mai{};
                mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                mai.allocationSize = 64;
                mai.memoryTypeIndex = 0;
                VkDeviceMemory mem = VK_NULL_HANDLE;
                if (vkAllocateMemory(ctx.device, &mai, nullptr, &mem) !=
                        VK_SUCCESS ||
                    mem == VK_NULL_HANDLE) {
                    ++errors;
                    continue;
                }
                void* mapped = nullptr;
                if (vkMapMemory(ctx.device, mem, 0, 64, 0, &mapped) !=
                        VK_SUCCESS ||
                    !mapped) {
                    ++errors;
                } else {
                    std::memset(mapped, 0x3C, 64);
                    vkUnmapMemory(ctx.device, mem);
                }
                vkFreeMemory(ctx.device, mem, nullptr);
            }
        });
    }
    for (std::thread& t : threads) t.join();
    EXPECT(errors.load() == 0,
           "concurrent host query-pool and device-memory operations report no "
           "failures");

    vkDestroyQueryPool(ctx.device, pool, nullptr);
    ctx.destroy();
    return true;
}

// ---------------------------------------------------------------------------
// Multiview render-pass query ranges (also the RTL differential smoke case)
// ---------------------------------------------------------------------------
struct ArrayImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

bool make_array_image(DeviceCtx& ctx, uint32_t layers, ArrayImage* out) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {kW, kH, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = layers;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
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
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    vi.format = VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    return true;
}

void destroy_array_image(DeviceCtx& ctx, ArrayImage* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = ArrayImage{};
}

bool make_multiview_render_pass(DeviceCtx& ctx, uint32_t view_mask,
                                VkRenderPass* rp) {
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkRenderPassMultiviewCreateInfo mv{};
    mv.sType = VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO;
    mv.subpassCount = 1;
    mv.pViewMasks = &view_mask;
    mv.correlationMaskCount = 1;
    mv.pCorrelationMasks = &view_mask;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.pNext = &mv;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, rp));
    return true;
}

bool begin_multiview_pass(DeviceCtx& ctx, VkRenderPass rp,
                          VkFramebuffer fb) {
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
    return true;
}

std::vector<uint8_t> g_dump;

void dump_u32(uint32_t v) {
    for (int i = 0; i < 4; ++i)
        g_dump.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

void dump_u64(uint64_t v) {
    for (int i = 0; i < 8; ++i)
        g_dump.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

void write_dump() {
    const char* dir = std::getenv("AURORA_VK_QUERY_OUT");
    if (!dir || !dir[0]) return;
    const std::string path = std::string(dir) + "/query_results.bin";
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(g_dump.data()),
            static_cast<std::streamsize>(g_dump.size()));
    if (!f) ++g_failures;
}

bool test_multiview_ranges() {
    DeviceCtx ctx;
    if (!ctx.init(VK_API_VERSION_1_3, true, true, true, true, true,
                      true, true, false)) return false;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (!make_multiview_render_pass(ctx, 0x3, &rp)) return false;
    ArrayImage img;
    if (!make_array_image(ctx, 2, &img)) return false;
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &img.view;
    fbi.width = kW;
    fbi.height = kH;
    fbi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));

    VkQueryPool occ = VK_NULL_HANDLE, stats = VK_NULL_HANDLE,
                ts = VK_NULL_HANDLE;
    if (!make_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 8, 0, &occ) ||
        !make_pool(ctx, VK_QUERY_TYPE_PIPELINE_STATISTICS, 8,
                   VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT,
                   &stats) ||
        !make_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 8, 0, &ts))
        return false;
    HostBuffer copy_dst;
    if (!make_buffer(ctx, 64, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &copy_dst))
        return false;

    // Multiview viewMask 0x3: each query consumes entries [index, index+2).
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, occ, 0, 8);
    vkCmdResetQueryPool(ctx.cb, stats, 0, 8);
    vkCmdResetQueryPool(ctx.cb, ts, 0, 8);
    begin_multiview_pass(ctx, rp, fb);
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, 0);
    vkCmdBeginQuery(ctx.cb, occ, 2, 0);
    vkCmdEndQuery(ctx.cb, occ, 2);
    vkCmdBeginQuery(ctx.cb, stats, 4, 0);
    vkCmdEndQuery(ctx.cb, stats, 4);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;

    uint64_t ts0 = 0, ts1 = 99, o0 = 1, o1 = 1, s0 = 1, s1 = 1;
    uint32_t at0 = 0, at1 = 0, ao0 = 0, ao1 = 0, as0 = 0, as1 = 0;
    read_result(ctx, ts, 0, &ts0, &at0);
    read_result(ctx, ts, 1, &ts1, &at1);
    read_result(ctx, occ, 2, &o0, &ao0);
    read_result(ctx, occ, 3, &o1, &ao1);
    read_result(ctx, stats, 4, &s0, &as0);
    read_result(ctx, stats, 5, &s1, &as1);
    EXPECT(at0 && ts0 != 0 && at1 && ts1 == 0,
           "multiview timestamp writes first query and zeroes second");
    EXPECT(ao0 && o0 == 0 && ao1 && o1 == 0,
           "multiview occlusion range available with zero total");
    EXPECT(as0 && s0 == 0 && as1 && s1 == 0,
           "multiview statistics range available with zero total");
    dump_u32(at0 ? 1 : 0);
    dump_u32(at1 ? 1 : 0);
    dump_u32(ts0 != 0 ? 1 : 0);
    dump_u32(ts1 == 0 ? 1 : 0);
    dump_u32(ao0 ? 1 : 0);
    dump_u32(ao1 ? 1 : 0);
    dump_u64(o0);
    dump_u64(o1);
    dump_u32(as0 ? 1 : 0);
    dump_u32(as1 ? 1 : 0);
    dump_u64(s0);
    dump_u64(s1);

    // Range end validation: a multiview query at index 7 needs [7, 9) in an
    // 8-entry pool and is rejected at record time.
    if (!begin_cb(ctx)) return false;
    begin_multiview_pass(ctx, rp, fb);
    vkCmdBeginQuery(ctx.cb, occ, 7, 0);
    vkCmdEndQuery(ctx.cb, occ, 7);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    expect_unavailable(ctx, occ, 7,
                       "multiview out-of-range query begin rejected");

    // Copying an entry inside the active multiview range is rejected.  The
    // reset of the full range is recorded outside the render pass (query
    // resets are not allowed inside render pass instances).
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, occ, 2, 2);
    begin_multiview_pass(ctx, rp, fb);
    vkCmdBeginQuery(ctx.cb, occ, 2, 0);
    vkCmdCopyQueryPoolResults(ctx.cb, occ, 3, 1, copy_dst.buffer, 0, 8,
                              VK_QUERY_RESULT_64_BIT);
    vkCmdEndQuery(ctx.cb, occ, 2);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    expect_value(ctx, occ, 2, 0, "multiview active-range copy rejected");
    expect_value(ctx, occ, 3, 0, "multiview range end writes zero");

    // Reset of the full multiview range allows a second timestamp write.
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, ts, 0, 2);
    begin_multiview_pass(ctx, rp, fb);
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, 0);
    vkCmdEndRenderPass(ctx.cb);
    if (!submit_cb(ctx)) return false;
    uint64_t t0 = 0, t1 = 1;
    uint32_t a_t0 = 0, a_t1 = 0;
    read_result(ctx, ts, 0, &t0, &a_t0);
    read_result(ctx, ts, 1, &t1, &a_t1);
    EXPECT(a_t0 && t0 != 0 && a_t1 && t1 == 0,
           "reset full range allows multiview timestamp write");

    // A multiview timestamp write covering an already-available entry is
    // rejected at execution; resetting only q0 leaves q1 available and the
    // range check rejects the [0,2) write.  Execution errors poison the
    // device, so this is the last submission on this context.
    if (!begin_cb(ctx)) return false;
    vkCmdResetQueryPool(ctx.cb, ts, 0, 1);
    begin_multiview_pass(ctx, rp, fb);
    vkCmdWriteTimestamp(ctx.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts, 0);
    vkCmdEndRenderPass(ctx.cb);
    EXPECT(!submit_cb(ctx),
           "multiview timestamp range with available entry rejected");
    expect_value(ctx, ts, 1, 0, "partially available range leaves q1 intact");

    destroy_buffer(ctx, &copy_dst);
    vkDestroyQueryPool(ctx.device, ts, nullptr);
    vkDestroyQueryPool(ctx.device, stats, nullptr);
    vkDestroyQueryPool(ctx.device, occ, nullptr);
    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    destroy_array_image(ctx, &img);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    ctx.destroy();
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const bool smoke = argc > 1 && std::strcmp(argv[1], "smoke") == 0;
    bool ok = true;
    if (smoke) {
        ok = ok && test_multiview_ranges();
        write_dump();
        if (!ok || g_failures) {
            std::fprintf(stderr, "test_query_semantics: %d failure(s)\n",
                         g_failures);
            return 1;
        }
        EXPECT(aurora_icd_live_objects() == 0,
               "all ICD objects released in smoke");
        if (g_failures) return 1;
        std::printf("test_query_semantics: PASS\n");
        return 0;
    }
    ok = ok && test_host_query_reset_gating();
    ok = ok && test_precise_and_begin_availability();
    ok = ok && test_timestamp_semantics();
    ok = ok && test_result_alignment_and_partial();
    ok = ok && test_query_range_and_thread_safety();
    ok = ok && test_multiview_ranges();
    write_dump();
    EXPECT(aurora_icd_live_objects() == 0, "all ICD objects released");
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_query_semantics: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_query_semantics: PASS\n");
    return 0;
}
