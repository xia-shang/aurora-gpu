// Vulkan 1.1 core synchronization deferred-wait coverage (direct ICD link).
//
// Exercises the wait-before-signal paths required by Vulkan 1.1
// synchronization:
//   * a queued command buffer waiting on a host-set event must park without
//     executing, let vkWaitForFences time out, then execute and signal its
//     fence after vkSetEvent;
//   * timeline wait-before-signal submissions on the same queue must not
//     block vkQueueSubmit and must advance once a host signal or an earlier
//     queued signal satisfies the wait;
//   * binary semaphore wait/signal chains across two queues and host-visible
//     mapped memory visibility across HOST<->TRANSFER pipeline barriers;
//   * queue/device idle drive pending asynchronous work to completion.
//
// The test also supports a `--sim` mode (AURORA_VK_BACKEND=sim) so the same
// scheduling and CP FENCE timeline acknowledgment run on the RTL SimBackend.
#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
        }                                                                   \
    } while (0)

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queues[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandPool pool = VK_NULL_HANDLE;
    bool sim = false;
    bool timeline = true;

    bool init() {
        const char* backend = std::getenv("AURORA_VK_BACKEND");
        sim = backend && std::strcmp(backend, "sim") == 0;
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS)
            return false;
        uint32_t count = 0;
        if (vkEnumeratePhysicalDevices(instance, &count, nullptr) !=
                VK_SUCCESS ||
            count != 1)
            return false;
        if (vkEnumeratePhysicalDevices(instance, &count, &phys) != VK_SUCCESS)
            return false;
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        if (props.apiVersion < VK_API_VERSION_1_1) return false;
        float priorities[2] = {1.0f, 1.0f};
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 2;
        qci.pQueuePriorities = priorities;
        const char* exts[] = {VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME};
        VkPhysicalDeviceTimelineSemaphoreFeatures tl{};
        tl.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        tl.timelineSemaphore = VK_TRUE;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &tl;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
            timeline = false;
            dci.pNext = nullptr;
            if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS)
                return false;
        }
        vkGetDeviceQueue(device, 0, 0, &queues[0]);
        vkGetDeviceQueue(device, 0, 1, &queues[1]);
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = 0;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        return vkCreateCommandPool(device, &pci, nullptr, &pool) ==
               VK_SUCCESS;
    }

    VkCommandBuffer alloc_cb(VkCommandBufferLevel level =
                                 VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = level;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(device, &ai, &cb) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        return cb;
    }

    bool begin(VkCommandBuffer cb,
               const VkCommandBufferInheritanceInfo* inherit = nullptr) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        bi.pInheritanceInfo = inherit;
        return vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS;
    }

    void destroy() {
        if (device && pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint8_t* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool make_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                 Buffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &out->buffer) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, out->buffer, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory) !=
        VK_SUCCESS)
        return false;
    if (vkBindBufferMemory(ctx.device, out->buffer, out->memory, 0) !=
        VK_SUCCESS)
        return false;
    void* p = nullptr;
    if (vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0, &p) !=
        VK_SUCCESS)
        return false;
    out->mapped = static_cast<uint8_t*>(p);
    out->size = size;
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

VkFence make_fence(Ctx& ctx, bool signaled = false) {
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = signaled ? VK_FENCE_CREATE_SIGNALED_BIT : 0;
    VkFence f = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(ctx.device, &fci, nullptr, &f));
    return f;
}

VkEvent make_event(Ctx& ctx, bool device_only = false) {
    VkEventCreateInfo eci{};
    eci.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
    eci.flags = device_only ? VK_EVENT_CREATE_DEVICE_ONLY_BIT : 0;
    VkEvent e = VK_NULL_HANDLE;
    VK_CHECK(vkCreateEvent(ctx.device, &eci, nullptr, &e));
    return e;
}

VkSemaphore make_binary(Ctx& ctx) {
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore s = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(ctx.device, &sci, nullptr, &s));
    return s;
}

VkSemaphore make_timeline(Ctx& ctx, uint64_t initial) {
    VkSemaphoreTypeCreateInfo tci{};
    tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    tci.initialValue = initial;
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &tci;
    VkSemaphore s = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(ctx.device, &sci, nullptr, &s));
    return s;
}

uint64_t timeline_value(Ctx& ctx, VkSemaphore s) {
    uint64_t v = 0xffffffffffffffffull;
    if (vkGetSemaphoreCounterValueKHR(ctx.device, s, &v) != VK_SUCCESS)
        return 0xffffffffffffffffull;
    return v;
}

bool submit_plain(Ctx& ctx, VkQueue q, VkCommandBuffer cb, VkFence fence) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    return vkQueueSubmit(q, 1, &si, fence) == VK_SUCCESS;
}

bool test_event_host_wait(Ctx& ctx) {
    Buffer buf;
    if (!make_buffer(ctx, 256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buf))
        return false;
    std::memset(buf.mapped, 0, 256);
    VkEvent ev = make_event(ctx, false);
    VkFence fence = make_fence(ctx, false);
    VkCommandBuffer cb = ctx.alloc_cb();
    bool ok = cb != VK_NULL_HANDLE && ctx.begin(cb);
    vkCmdWaitEvents(cb, 1, &ev, VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, nullptr, 0,
                    nullptr, 0, nullptr);
    vkCmdFillBuffer(cb, buf.buffer, 0, buf.size, 0x12345678u);
    ok = ok && vkEndCommandBuffer(cb) == VK_SUCCESS;
    EXPECT(ok, "record event wait + fill command buffer");
    if (ok) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VK_CHECK(vkQueueSubmit(ctx.queues[0], 1, &si, fence));
        EXPECT(vkGetFenceStatus(ctx.device, fence) == VK_NOT_READY,
               "deferred event wait leaves fence unsignaled");
        EXPECT(vkResetFences(ctx.device, 1, &fence) != VK_SUCCESS,
               "vkResetFences rejects a fence with a pending submission");
        EXPECT(vkGetFenceStatus(ctx.device, fence) == VK_NOT_READY,
               "rejected reset leaves the pending fence unsignaled");
        uint32_t first = 0;
        std::memcpy(&first, buf.mapped, sizeof first);
        EXPECT(first == 0, "commands after unsignaled event wait did not "
                           "execute");
        VkResult timeout = vkWaitForFences(
            ctx.device, 1, &fence, VK_TRUE, 1000000ull);
        EXPECT(timeout == VK_TIMEOUT,
               "vkWaitForFences times out while event wait is pending");
        VK_CHECK(vkSetEvent(ctx.device, ev));
        EXPECT(vkGetFenceStatus(ctx.device, fence) == VK_SUCCESS,
               "vkGetFenceStatus progresses ready event wait");
        VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE,
                                 1000000000ull));
        uint32_t value = 0;
        std::memcpy(&value, buf.mapped, sizeof value);
        EXPECT(value == 0x12345678u,
               "command after host-set event executed exactly once");
    }
    vkDestroyEvent(ctx.device, ev, nullptr);
    vkDestroyFence(ctx.device, fence, nullptr);
    destroy_buffer(ctx, &buf);
    return g_failures == 0;
}

bool test_timeline_wait_before_signal(Ctx& ctx) {
    if (!ctx.timeline) {
        std::printf("  timeline wait-before-signal skipped (feature off)\n");
        return true;
    }
    VkSemaphore sem = make_timeline(ctx, 5);
    VkFence fence = make_fence(ctx, false);
    VkCommandBuffer cb = ctx.alloc_cb();
    bool ok = cb && ctx.begin(cb) && vkEndCommandBuffer(cb) == VK_SUCCESS;
    EXPECT(ok, "record empty command buffer for timeline wait");
    if (ok) {
        uint64_t wait_value = 10;
        uint64_t signal_value = 20;
        VkTimelineSemaphoreSubmitInfo tsi{};
        tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.waitSemaphoreValueCount = 1;
        tsi.pWaitSemaphoreValues = &wait_value;
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &signal_value;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.pNext = &tsi;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &sem;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &sem;
        // Must return without blocking even though the wait value is not yet
        // reached and the signal is later in the same submission.
        EXPECT(vkQueueSubmit(ctx.queues[0], 1, &si, fence) == VK_SUCCESS,
               "wait-before-signal timeline submit accepted");
        EXPECT(timeline_value(ctx, sem) == 5,
               "timeline barrier does not advance before host wait value");
        EXPECT(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE,
                               1000000ull) == VK_TIMEOUT,
               "pending timeline wait keeps fence unsignaled");
        VkSemaphoreSignalInfo ssi{};
        ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        ssi.semaphore = sem;
        ssi.value = 10;
        VK_CHECK(vkSignalSemaphoreKHR(ctx.device, &ssi));
        uint64_t wait_target = 10;
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &sem;
        wi.pValues = &wait_target;
        VK_CHECK(vkWaitSemaphoresKHR(ctx.device, &wi, 0));
        VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE,
                                 1000000000ull));
        EXPECT(timeline_value(ctx, sem) == 20,
               "queued timeline signal advanced to requested value");
    }
    // Chained submits on one queue: second waits on first's queued signal.
    if (ctx.timeline && g_failures == 0) {
        VkFence fence2 = make_fence(ctx, false);
        VkCommandBuffer cb2 = ctx.alloc_cb();
        if (cb2 && ctx.begin(cb2) &&
            vkEndCommandBuffer(cb2) == VK_SUCCESS) {
            uint64_t w1 = 20, s1 = 30, w2 = 30, s2 = 40;
            VkTimelineSemaphoreSubmitInfo t1{};
            t1.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            t1.waitSemaphoreValueCount = 1;
            t1.pWaitSemaphoreValues = &w1;
            t1.signalSemaphoreValueCount = 1;
            t1.pSignalSemaphoreValues = &s1;
            VkTimelineSemaphoreSubmitInfo t2{};
            t2.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            t2.waitSemaphoreValueCount = 1;
            t2.pWaitSemaphoreValues = &w2;
            t2.signalSemaphoreValueCount = 1;
            t2.pSignalSemaphoreValues = &s2;
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &sem;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &sem;
            si.pNext = &t1;
            VK_CHECK(vkQueueSubmit(ctx.queues[0], 1, &si, VK_NULL_HANDLE));
            si.pNext = &t2;
            VK_CHECK(vkQueueSubmit(ctx.queues[0], 1, &si, fence2));
            VK_CHECK(vkWaitForFences(ctx.device, 1, &fence2, VK_TRUE,
                                     1000000000ull));
            EXPECT(timeline_value(ctx, sem) == 40,
                   "queued chain advanced wait-before-signal values in order");
        }
        vkDestroyFence(ctx.device, fence2, nullptr);
    }
    // Destroying semaphore while no jobs are pending is safe.
    vkDestroyFence(ctx.device, fence, nullptr);
    vkDestroySemaphore(ctx.device, sem, nullptr);
    return g_failures == 0;
}

bool test_binary_two_queue(Ctx& ctx) {
    VkSemaphore sem = make_binary(ctx);
    VkFence f0 = make_fence(ctx, false);
    VkFence f1 = make_fence(ctx, false);
    VkCommandBuffer cb0 = ctx.alloc_cb();
    VkCommandBuffer cb1 = ctx.alloc_cb();
    bool ok = cb0 && cb1 && ctx.begin(cb0) &&
              vkEndCommandBuffer(cb0) == VK_SUCCESS && ctx.begin(cb1) &&
              vkEndCommandBuffer(cb1) == VK_SUCCESS;
    EXPECT(ok, "record binary semaphore command buffers");
    if (ok) {
        VkSubmitInfo sig{};
        sig.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sig.commandBufferCount = 1;
        sig.pCommandBuffers = &cb0;
        sig.signalSemaphoreCount = 1;
        sig.pSignalSemaphores = &sem;
        VK_CHECK(vkQueueSubmit(ctx.queues[0], 1, &sig, f0));
        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        VkSubmitInfo wait{};
        wait.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        wait.waitSemaphoreCount = 1;
        wait.pWaitSemaphores = &sem;
        wait.pWaitDstStageMask = &wait_stage;
        wait.commandBufferCount = 1;
        wait.pCommandBuffers = &cb1;
        VK_CHECK(vkQueueSubmit(ctx.queues[1], 1, &wait, f1));
        VK_CHECK(vkWaitForFences(ctx.device, 1, &f0, VK_TRUE,
                                 1000000000ull));
        VK_CHECK(vkWaitForFences(ctx.device, 1, &f1, VK_TRUE,
                                 1000000000ull));
        EXPECT(vkGetFenceStatus(ctx.device, f1) == VK_SUCCESS,
               "binary semaphore two-queue chain completed");
    }
    vkDestroyFence(ctx.device, f0, nullptr);
    vkDestroyFence(ctx.device, f1, nullptr);
    vkDestroySemaphore(ctx.device, sem, nullptr);
    return g_failures == 0;
}

bool test_host_barrier_copy(Ctx& ctx) {
    Buffer src, dst;
    bool ok = make_buffer(ctx, 256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &src) &&
              make_buffer(ctx, 256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &dst);
    if (!ok) {
        destroy_buffer(ctx, &src);
        destroy_buffer(ctx, &dst);
        return false;
    }
    for (size_t i = 0; i < 256; ++i) src.mapped[i] = (uint8_t)(i * 3 + 1);
    std::memset(dst.mapped, 0, 256);
    VkMappedMemoryRange flush_range{};
    flush_range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    flush_range.memory = src.memory;
    flush_range.offset = 0;
    flush_range.size = VK_WHOLE_SIZE;
    VK_CHECK(vkFlushMappedMemoryRanges(ctx.device, 1, &flush_range));
    VkCommandBuffer cb = ctx.alloc_cb();
    bool recorded = cb && ctx.begin(cb);
    if (recorded) {
        VkMemoryBarrier host_to_transfer{};
        host_to_transfer.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        host_to_transfer.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        host_to_transfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                             &host_to_transfer, 0, nullptr, 0, nullptr);
        VkBufferCopy region{};
        region.size = 256;
        vkCmdCopyBuffer(cb, src.buffer, dst.buffer, 1, &region);
        VkMemoryBarrier transfer_to_host{};
        transfer_to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        transfer_to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        transfer_to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                             &transfer_to_host, 0, nullptr, 0, nullptr);
        recorded = vkEndCommandBuffer(cb) == VK_SUCCESS;
    }
    EXPECT(recorded, "record HOST<->TRANSFER barrier copy");
    if (recorded) {
        VkFence fence = make_fence(ctx, false);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VK_CHECK(vkQueueSubmit(ctx.queues[0], 1, &si, fence));
        VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE,
                                 1000000000ull));
        VK_CHECK(vkInvalidateMappedMemoryRanges(ctx.device, 1,
                                                &flush_range));
        bool match = true;
        for (size_t i = 0; i < 256; ++i)
            if (dst.mapped[i] != (uint8_t)(i * 3 + 1)) match = false;
        EXPECT(match, "buffer data visible across HOST<->TRANSFER barriers");
        vkDestroyFence(ctx.device, fence, nullptr);
    }
    destroy_buffer(ctx, &src);
    destroy_buffer(ctx, &dst);
    return g_failures == 0;
}

bool test_event_secondary_and_idle(Ctx& ctx) {
    VkEvent ev = make_event(ctx, false);
    VkFence fence = make_fence(ctx, false);
    VkCommandBuffer set_cb =
        ctx.alloc_cb(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    VkCommandBuffer wait_cb =
        ctx.alloc_cb(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    VkCommandBuffer primary = ctx.alloc_cb();
    VkCommandBufferInheritanceInfo inherit{};
    inherit.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    bool ok = set_cb && wait_cb && primary && ctx.begin(set_cb, &inherit) &&
              ctx.begin(wait_cb, &inherit);
    if (ok) {
        vkCmdSetEvent(set_cb, ev, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        ok = vkEndCommandBuffer(set_cb) == VK_SUCCESS;
        vkCmdWaitEvents(wait_cb, 1, &ev, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, nullptr, 0,
                        nullptr, 0, nullptr);
        ok = ok && vkEndCommandBuffer(wait_cb) == VK_SUCCESS;
    }
    if (ok) {
        ok = ctx.begin(primary);
        VkCommandBuffer secs[2] = {set_cb, wait_cb};
        vkCmdExecuteCommands(primary, 2, secs);
        ok = ok && vkEndCommandBuffer(primary) == VK_SUCCESS;
    }
    EXPECT(ok, "record secondary event set/wait command buffers");
    if (ok) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &primary;
        VK_CHECK(vkQueueSubmit(ctx.queues[0], 1, &si, fence));
        VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE,
                                 1000000000ull));
        EXPECT(vkGetFenceStatus(ctx.device, fence) == VK_SUCCESS,
               "in-order secondary SetEvent/WaitEvents executed and retired");
    }
    // An unsignaled event wait submitted before device idle must be driven by
    // host event signaling + idle pump.
    VkEvent ev2 = make_event(ctx, false);
    VkFence fence2 = make_fence(ctx, false);
    VkCommandBuffer cb2 = ctx.alloc_cb();
    bool ok2 = cb2 && ctx.begin(cb2);
    if (ok2) {
        vkCmdWaitEvents(cb2, 1, &ev2, VK_PIPELINE_STAGE_HOST_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, nullptr, 0,
                        nullptr, 0, nullptr);
        ok2 = vkEndCommandBuffer(cb2) == VK_SUCCESS;
    }
    EXPECT(ok2, "record host-wait event command buffer for device idle");
    if (ok2) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb2;
        VK_CHECK(vkQueueSubmit(ctx.queues[0], 1, &si, fence2));
        EXPECT(vkGetFenceStatus(ctx.device, fence2) == VK_NOT_READY,
               "idle test wait pending before host set");
        VK_CHECK(vkSetEvent(ctx.device, ev2));
        VK_CHECK(vkDeviceWaitIdle(ctx.device));
        EXPECT(vkGetFenceStatus(ctx.device, fence2) == VK_SUCCESS,
               "vkDeviceWaitIdle completed deferred event wait");
    }
    vkDestroyFence(ctx.device, fence, nullptr);
    vkDestroyFence(ctx.device, fence2, nullptr);
    vkDestroyEvent(ctx.device, ev, nullptr);
    vkDestroyEvent(ctx.device, ev2, nullptr);
    return g_failures == 0;
}

bool test_secondary_transfer(Ctx& ctx) {
    Buffer src, dst;
    bool ok = make_buffer(ctx, 128, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &src) &&
              make_buffer(ctx, 128, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &dst);
    if (!ok) {
        destroy_buffer(ctx, &src);
        destroy_buffer(ctx, &dst);
        return false;
    }
    for (size_t i = 0; i < 128; ++i) src.mapped[i] = (uint8_t)(0x80u + i);
    std::memset(dst.mapped, 0, 128);
    VkCommandBuffer sec =
        ctx.alloc_cb(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    VkCommandBuffer primary = ctx.alloc_cb();
    VkCommandBufferInheritanceInfo inherit{};
    inherit.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    bool recorded = sec && primary && ctx.begin(sec, &inherit);
    if (recorded) {
        VkBufferCopy region{};
        region.size = 128;
        vkCmdCopyBuffer(sec, src.buffer, dst.buffer, 1, &region);
        recorded = vkEndCommandBuffer(sec) == VK_SUCCESS;
    }
    if (recorded) {
        recorded = ctx.begin(primary);
        vkCmdExecuteCommands(primary, 1, &sec);
        recorded = recorded && vkEndCommandBuffer(primary) == VK_SUCCESS;
    }
    EXPECT(recorded, "record non-rendering secondary transfer");
    if (recorded) {
        VkFence fence = make_fence(ctx, false);
        {
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &primary;
            VK_CHECK(vkQueueSubmit(ctx.queues[0], 1, &si, fence));
        }
        VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE,
                                 1000000000ull));
        bool match = true;
        for (size_t i = 0; i < 128; ++i)
            if (dst.mapped[i] != (uint8_t)(0x80u + i)) match = false;
        EXPECT(match, "non-rendering secondary copy data matches");
        vkDestroyFence(ctx.device, fence, nullptr);
    }
    destroy_buffer(ctx, &src);
    destroy_buffer(ctx, &dst);
    return g_failures == 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool sim = argc > 1 && std::strcmp(argv[1], "--sim") == 0;
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with no live objects");
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "FAIL: device init\n");
        return 1;
    }
    if (sim && !ctx.sim) {
        std::fprintf(stderr, "FAIL: --sim requested without "
                             "AURORA_VK_BACKEND=sim\n");
        ++g_failures;
    }
    test_event_host_wait(ctx);
    test_timeline_wait_before_signal(ctx);
    test_binary_two_queue(ctx);
    test_host_barrier_copy(ctx);
    test_secondary_transfer(ctx);
    test_event_secondary_and_idle(ctx);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "no leaked ICD objects after deferred sync tests");
    if (g_failures) {
        std::printf("test_sync_deferred: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_sync_deferred: PASS%s\n",
                sim ? " (RTL backend)" : "");
    return 0;
}
