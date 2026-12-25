// Vulkan timeline semaphore coverage (direct ICD link).
//
// Covers VK_KHR_timeline_semaphore / Vulkan 1.2 core semantics on both the
// host RefBackend and (with `--sim`) the RTL SimBackend:
//   - feature/property advertising and feature-gated creation
//   - host signal / host wait, ANY and ALL wait sets, timeout + a waiter woken
//     by another thread
//   - counter monotonicity (a signal must advance the value)
//   - vkQueueSubmit / vkQueueSubmit2 wait-before-command and signal-after-
//     command ordering, including two submits chained inside one call
//   - no signal when a submission is rejected
//   - binary/timeline mixing, duplicate signals, missing timeline submit info
//     and sync2 binary-value/stage validation rejected loudly
#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
        }                                                                   \
    } while (0)

#define EXPECT_ERROR(expr, msg)                                             \
    do {                                                                    \
        VkResult _r = (expr);                                               \
        if (_r == VK_SUCCESS) {                                             \
            std::fprintf(stderr, "FAIL: %s unexpectedly succeeded (%s:%d)\n",\
                         #expr, __FILE__, __LINE__);                        \
            ++g_failures;                                                   \
        } else {                                                            \
            std::printf("  rejected as expected: %s (%s)\n", #expr, msg);   \
        }                                                                   \
    } while (0)

const char* kExtensions[] = {
    "VK_KHR_timeline_semaphore",
    "VK_KHR_synchronization2",
};

VkDevice make_device(VkPhysicalDevice phys, bool timeline) {
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkPhysicalDeviceTimelineSemaphoreFeatures tl{};
    tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    tl.timelineSemaphore = timeline ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceSynchronization2Features sync2{};
    sync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    sync2.synchronization2 = VK_TRUE;
    tl.pNext = &sync2;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = kExtensions;
    dci.pNext = &tl;
    VkDevice dev = VK_NULL_HANDLE;
    VkResult r = vkCreateDevice(phys, &dci, nullptr, &dev);
    if (r != VK_SUCCESS) return VK_NULL_HANDLE;
    return dev;
}

VkSemaphore make_timeline(VkDevice dev, uint64_t initial) {
    VkSemaphoreTypeCreateInfo tci{};
    tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    tci.initialValue = initial;
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &tci;
    VkSemaphore sem = VK_NULL_HANDLE;
    if (vkCreateSemaphore(dev, &sci, nullptr, &sem) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return sem;
}

VkSemaphore make_binary(VkDevice dev) {
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore sem = VK_NULL_HANDLE;
    if (vkCreateSemaphore(dev, &sci, nullptr, &sem) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return sem;
}

uint64_t counter(VkDevice dev, VkSemaphore sem) {
    uint64_t value = 0;
    VkResult r = vkGetSemaphoreCounterValue(dev, sem, &value);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: vkGetSemaphoreCounterValue -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return 0;
    }
    return value;
}

VkCommandBuffer make_cb(VkDevice dev, VkCommandPool pool, bool end) {
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(dev, &cbai, &cb) != VK_SUCCESS) return cb;
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(cb, &cbbi) != VK_SUCCESS) return cb;
    if (end) {
        if (vkEndCommandBuffer(cb) != VK_SUCCESS) return VK_NULL_HANDLE;
    }
    return cb;
}

bool wait_timed(VkDevice dev, VkSemaphore sem, uint64_t value,
                uint64_t timeout) {
    VkSemaphoreWaitInfo wi{};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &sem;
    wi.pValues = &value;
    return vkWaitSemaphores(dev, &wi, timeout) == VK_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
    const bool sim = argc > 1 && std::strcmp(argv[1], "--sim") == 0;
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");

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

    // ---- feature / property advertising ---------------------------------
    {
        VkPhysicalDeviceTimelineSemaphoreFeatures tl{};
        tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &tl;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        EXPECT(tl.timelineSemaphore == VK_TRUE,
               "timelineSemaphore is advertised");
        VkPhysicalDeviceTimelineSemaphoreProperties tp{};
        tp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &tp;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        EXPECT(tp.maxTimelineSemaphoreValueDifference > 0,
               "maxTimelineSemaphoreValueDifference is non-zero");
        EXPECT(p2.properties.apiVersion >= VK_API_VERSION_1_2,
               "timeline semaphores are core in the reported API version");
        EXPECT((p2.properties.apiVersion >= VK_API_VERSION_1_2 &&
                (tl.timelineSemaphore == VK_TRUE)),
               "version and feature advertising agree");
    }

    VkDevice dev = make_device(phys, true);
    if (!dev) {
        if (sim) {
            std::printf("test_timeline: SKIP (no RTL simulator available)\n");
            vkDestroyInstance(inst, nullptr);
            return 77;
        }
        std::fprintf(stderr, "FAIL: timeline device creation\n");
        vkDestroyInstance(inst, nullptr);
        return 1;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    // A device that did not enable the feature may not create a timeline
    // semaphore, but binary semaphores still work.
    {
        VkDevice no_tl = make_device(phys, false);
        EXPECT(no_tl != VK_NULL_HANDLE,
               "device without timeline feature is created");
        if (no_tl) {
            VkSemaphore type_sem = make_timeline(no_tl, 0);
            EXPECT(type_sem == VK_NULL_HANDLE,
                   "timeline semaphore requires the enabled feature");
            VkSemaphore bin = make_binary(no_tl);
            EXPECT(bin != VK_NULL_HANDLE,
                   "binary semaphore does not need the timeline feature");
            if (bin) vkDestroySemaphore(no_tl, bin, nullptr);
            vkDestroyDevice(no_tl, nullptr);
        }
    }

    // ---- creation validation ---------------------------------------------
    {
        VkSemaphoreTypeCreateInfo tci{};
        tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        tci.semaphoreType = VK_SEMAPHORE_TYPE_BINARY;
        tci.initialValue = 1;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &tci;
        VkSemaphore bad = VK_NULL_HANDLE;
        EXPECT_ERROR(vkCreateSemaphore(dev, &sci, nullptr, &bad),
                     "binary initialValue must be 0");
        tci.semaphoreType = static_cast<VkSemaphoreType>(99);
        tci.initialValue = 0;
        bad = VK_NULL_HANDLE;
        EXPECT_ERROR(vkCreateSemaphore(dev, &sci, nullptr, &bad),
                     "unknown semaphore type");
    }

    VkSemaphore semA = make_timeline(dev, 11);
    VkSemaphore semB = make_timeline(dev, 0);
    VkSemaphore bin = make_binary(dev);
    EXPECT(semA && semB && bin, "timeline and binary semaphores are created");
    if (!semA || !semB || !bin) return 1;

    // ---- host signal / counter monotonicity ------------------------------
    EXPECT(counter(dev, semA) == 11, "timeline starts at initialValue");

    VkSemaphoreSignalInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
    si.semaphore = semA;
    si.value = 20;
    VK_CHECK(vkSignalSemaphore(dev, &si));
    EXPECT(counter(dev, semA) == 20, "host signal advances the counter");
    EXPECT_ERROR(vkSignalSemaphore(dev, &si),
                 "equal signal value is rejected");
    si.value = 19;
    EXPECT_ERROR(vkSignalSemaphore(dev, &si),
                 "decreasing signal value is rejected");
    EXPECT(counter(dev, semA) == 20,
           "a rejected host signal does not move the counter");
    si.value = 21;
    VK_CHECK(vkSignalSemaphore(dev, &si));
    EXPECT(counter(dev, semA) == 21, "a later host signal still advances");

    // Binary semaphores have no counter.
    uint64_t ignored = 0;
    EXPECT_ERROR(vkGetSemaphoreCounterValue(dev, bin, &ignored),
                 "binary semaphores have no counter value");
    si.semaphore = bin;
    si.value = 1;
    EXPECT_ERROR(vkSignalSemaphore(dev, &si),
                 "vkSignalSemaphore rejects a binary semaphore");

    // ---- vkWaitSemaphores ------------------------------------------------
    {
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        VkSemaphore pair[2] = {semA, semB};
        uint64_t values[2] = {21, 0};
        wi.semaphoreCount = 2;
        wi.pSemaphores = pair;
        wi.pValues = values;
        EXPECT(vkWaitSemaphores(dev, &wi, 0) == VK_SUCCESS,
               "wait at the current value succeeds (ALL)");
        values[0] = 22;
        EXPECT(vkWaitSemaphores(dev, &wi, 0) == VK_TIMEOUT,
               "wait above the current value times out immediately");
        values[0] = 21;
        values[1] = 1;
        EXPECT(vkWaitSemaphores(dev, &wi, 0) == VK_TIMEOUT,
               "ALL wait needs every semaphore to reach its value");
        wi.flags = VK_SEMAPHORE_WAIT_ANY_BIT;
        EXPECT(vkWaitSemaphores(dev, &wi, 0) == VK_SUCCESS,
               "ANY wait succeeds when one semaphore is reached");
        wi.flags = 0x2;
        EXPECT_ERROR(vkWaitSemaphores(dev, &wi, 0),
                     "unknown wait flags are rejected");
        wi.flags = 0;
        wi.semaphoreCount = 0;
        EXPECT_ERROR(vkWaitSemaphores(dev, &wi, 0),
                     "an empty wait set is rejected");
        wi.semaphoreCount = 1;
        wi.pSemaphores = &bin;
        values[0] = 0;
        EXPECT_ERROR(vkWaitSemaphores(dev, &wi, 0),
                     "waiting on a binary semaphore is rejected");
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        EXPECT(!wait_timed(dev, semA, 22, 5'000'000),
               "a finite timeout returns VK_TIMEOUT for an unreached value");
        const auto elapsed = std::chrono::steady_clock::now() - t0;
        EXPECT(elapsed < std::chrono::seconds(2),
               "the timeout is bounded, not a 10 s queue wait");
    }
    {
        // A host signal from another thread wakes vkWaitSemaphores.
        int signal_result = -1;
        std::thread signaller([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            VkSemaphoreSignalInfo wake{};
            wake.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            wake.semaphore = semA;
            wake.value = 30;
            signal_result = vkSignalSemaphore(dev, &wake);
        });
        const bool ok = wait_timed(dev, semA, 30, 5'000'000'000ull);
        signaller.join();
        EXPECT(ok, "vkWaitSemaphores is woken by a host signal");
        EXPECT(signal_result == VK_SUCCESS, "the host signal succeeds");
        EXPECT(counter(dev, semA) == 30, "the woken wait observes the value");
    }

    // ---- command buffers for submission tests ----------------------------
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBuffer cb = make_cb(dev, pool, true);
    EXPECT(cb != VK_NULL_HANDLE, "empty command buffer records and ends");
    if (!cb) return 1;

    // ---- vkQueueSubmit signal and ordering -------------------------------
    {
        uint64_t signal_value = 35;
        VkTimelineSemaphoreSubmitInfo tsi{};
        tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &signal_value;
        VkSubmitInfo s{};
        s.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        s.pNext = &tsi;
        s.commandBufferCount = 1;
        s.pCommandBuffers = &cb;
        s.signalSemaphoreCount = 1;
        s.pSignalSemaphores = &semA;
        VK_CHECK(vkQueueSubmit(queue, 1, &s, VK_NULL_HANDLE));
        EXPECT(counter(dev, semA) == 35,
               "queue submit publishes the requested signal value");

        // Non-monotonic signal in a submit is rejected, and neither the command
        // buffer nor the signal runs.
        signal_value = 34;
        EXPECT_ERROR(vkQueueSubmit(queue, 1, &s, VK_NULL_HANDLE),
                     "queue submit rejects a non-advancing signal value");
        EXPECT(counter(dev, semA) == 35,
               "the rejected submit did not move the counter");
        signal_value = 0;
        EXPECT_ERROR(vkQueueSubmit(queue, 1, &s, VK_NULL_HANDLE),
                     "a zero timeline signal value is rejected");

        // A timeline semaphore without VkTimelineSemaphoreSubmitInfo is invalid.
        s.pNext = nullptr;
        signal_value = 36;
        EXPECT_ERROR(vkQueueSubmit(queue, 1, &s, VK_NULL_HANDLE),
                     "timeline signal requires timeline submit info");
        // Value count mismatch is invalid too.
        s.pNext = &tsi;
        tsi.signalSemaphoreValueCount = 2;
        EXPECT_ERROR(vkQueueSubmit(queue, 1, &s, VK_NULL_HANDLE),
                     "timeline value count must match the semaphore count");
        EXPECT(counter(dev, semA) == 35, "invalid submit info signals nothing");
    }
    {
        // Two submits in one call: submit 1 signals semA=40, submit 2 waits on
        // that value and signals semB=7.  This proves signal-before-wait
        // ordering inside a batch.
        uint64_t signal_a = 40;
        VkTimelineSemaphoreSubmitInfo tsi0{};
        tsi0.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi0.signalSemaphoreValueCount = 1;
        tsi0.pSignalSemaphoreValues = &signal_a;
        uint64_t wait_a = 40, signal_b = 7;
        VkTimelineSemaphoreSubmitInfo tsi1{};
        tsi1.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi1.waitSemaphoreValueCount = 1;
        tsi1.pWaitSemaphoreValues = &wait_a;
        tsi1.signalSemaphoreValueCount = 1;
        tsi1.pSignalSemaphoreValues = &signal_b;
        VkSubmitInfo submits[2] = {};
        submits[0].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submits[0].pNext = &tsi0;
        submits[0].commandBufferCount = 1;
        submits[0].pCommandBuffers = &cb;
        submits[0].signalSemaphoreCount = 1;
        submits[0].pSignalSemaphores = &semA;
        submits[1].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submits[1].pNext = &tsi1;
        submits[1].commandBufferCount = 1;
        submits[1].pCommandBuffers = &cb;
        submits[1].waitSemaphoreCount = 1;
        submits[1].pWaitSemaphores = &semA;
        submits[1].signalSemaphoreCount = 1;
        submits[1].pSignalSemaphores = &semB;
        VK_CHECK(vkQueueSubmit(queue, 2, submits, VK_NULL_HANDLE));
        EXPECT(counter(dev, semA) == 40, "the first submit signalled semA");
        EXPECT(counter(dev, semB) == 7,
               "the second submit waited on semA and signalled semB");
    }
    {
        // A submission rejected after validation must not signal.
        VkCommandBuffer unfinished = make_cb(dev, pool, false);
        EXPECT(unfinished != VK_NULL_HANDLE,
               "an unfinished command buffer can be allocated");
        uint64_t signal_value = 41;
        VkTimelineSemaphoreSubmitInfo tsi{};
        tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &signal_value;
        VkSubmitInfo s{};
        s.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        s.pNext = &tsi;
        s.commandBufferCount = 1;
        s.pCommandBuffers = &unfinished;
        s.signalSemaphoreCount = 1;
        s.pSignalSemaphores = &semA;
        EXPECT_ERROR(vkQueueSubmit(queue, 1, &s, VK_NULL_HANDLE),
                     "submitting an unfinished command buffer fails");
        EXPECT(counter(dev, semA) == 40,
               "the failed submission signalled nothing");
        VK_CHECK(vkEndCommandBuffer(unfinished));
    }

    // ---- binary/timeline mixing in one wait/signal set -------------------
    {
        VkSemaphore bin2 = make_binary(dev);
        EXPECT(bin2 != VK_NULL_HANDLE, "a second binary semaphore is created");
        if (bin2) {
            VkSemaphore waits[2] = {bin2, semA};
            VkSemaphore signals[2] = {bin2, semA};
            uint64_t wait_values[2] = {0, 40};
            uint64_t signal_values[2] = {0, 50};
            VkTimelineSemaphoreSubmitInfo tsi{};
            tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            tsi.waitSemaphoreValueCount = 2;
            tsi.pWaitSemaphoreValues = wait_values;
            tsi.signalSemaphoreValueCount = 2;
            tsi.pSignalSemaphoreValues = signal_values;
            VkSubmitInfo s{};
            s.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            s.pNext = &tsi;
            s.commandBufferCount = 1;
            s.pCommandBuffers = &cb;
            s.waitSemaphoreCount = 2;
            s.pWaitSemaphores = waits;
            s.signalSemaphoreCount = 2;
            s.pSignalSemaphores = signals;
            VK_CHECK(vkQueueSubmit(queue, 1, &s, VK_NULL_HANDLE));
            EXPECT(counter(dev, semA) == 50,
                   "binary and timeline semaphores mix in one submit");
            vkDestroySemaphore(dev, bin2, nullptr);
        }
    }

    // ---- non-monotonic signals across submits in one call ----------------
    {
        uint64_t v1 = 55, v2 = 54;
        VkTimelineSemaphoreSubmitInfo t0{};
        t0.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        t0.signalSemaphoreValueCount = 1;
        t0.pSignalSemaphoreValues = &v1;
        VkTimelineSemaphoreSubmitInfo t1{};
        t1.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        t1.signalSemaphoreValueCount = 1;
        t1.pSignalSemaphoreValues = &v2;
        VkSubmitInfo s[2] = {};
        for (int i = 0; i < 2; ++i) {
            s[i].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            s[i].pNext = i == 0 ? static_cast<const void*>(&t0)
                                : static_cast<const void*>(&t1);
            s[i].commandBufferCount = 1;
            s[i].pCommandBuffers = &cb;
            s[i].signalSemaphoreCount = 1;
            s[i].pSignalSemaphores = &semA;
        }
        EXPECT_ERROR(vkQueueSubmit(queue, 2, s, VK_NULL_HANDLE),
                     "out-of-order signals in one call are rejected");
        EXPECT(counter(dev, semA) == 50,
               "the rejected multi-submit call did not signal");
        v2 = 60;
        VK_CHECK(vkQueueSubmit(queue, 2, s, VK_NULL_HANDLE));
        EXPECT(counter(dev, semA) == 60,
               "monotonic signals across submits are applied in order");
    }
    {
        // Duplicate signal of the same semaphore in one submission is invalid.
        uint64_t values[2] = {65, 66};
        VkSemaphore twice[2] = {semA, semA};
        VkTimelineSemaphoreSubmitInfo tsi{};
        tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.signalSemaphoreValueCount = 2;
        tsi.pSignalSemaphoreValues = values;
        VkSubmitInfo s{};
        s.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        s.pNext = &tsi;
        s.commandBufferCount = 1;
        s.pCommandBuffers = &cb;
        s.signalSemaphoreCount = 2;
        s.pSignalSemaphores = twice;
        EXPECT_ERROR(vkQueueSubmit(queue, 1, &s, VK_NULL_HANDLE),
                     "duplicate signal semaphores are rejected");
        EXPECT(counter(dev, semA) == 60, "the rejected submit signalled nothing");
    }

    // ---- vkQueueSubmit2 wait/signal and validation -----------------------
    {
        VkSemaphoreSubmitInfo wait_info{};
        wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        wait_info.semaphore = semB;
        wait_info.value = 7;
        wait_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkSemaphoreSubmitInfo signal_info{};
        signal_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        signal_info.semaphore = semA;
        signal_info.value = 70;
        signal_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkCommandBufferSubmitInfo cbsi{};
        cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbsi.commandBuffer = cb;
        VkSubmitInfo2 s{};
        s.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        s.waitSemaphoreInfoCount = 1;
        s.pWaitSemaphoreInfos = &wait_info;
        s.commandBufferInfoCount = 1;
        s.pCommandBufferInfos = &cbsi;
        s.signalSemaphoreInfoCount = 1;
        s.pSignalSemaphoreInfos = &signal_info;
        VK_CHECK(vkQueueSubmit2(queue, 1, &s, VK_NULL_HANDLE));
        EXPECT(counter(dev, semA) == 70, "submit2 signals its timeline value");

        signal_info.value = 70;
        EXPECT_ERROR(vkQueueSubmit2(queue, 1, &s, VK_NULL_HANDLE),
                     "submit2 rejects a non-advancing timeline signal");
        signal_info.value = 71;
        wait_info.stageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        EXPECT_ERROR(vkQueueSubmit2(queue, 1, &s, VK_NULL_HANDLE),
                     "submit2 rejects HOST stage on a timeline wait");
        wait_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

        VkSemaphoreSubmitInfo binary_info{};
        binary_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        binary_info.semaphore = bin;
        binary_info.value = 1;
        binary_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        s.waitSemaphoreInfoCount = 0;
        s.pWaitSemaphoreInfos = nullptr;
        s.signalSemaphoreInfoCount = 1;
        s.pSignalSemaphoreInfos = &binary_info;
        VK_CHECK(vkQueueSubmit2(queue, 1, &s, VK_NULL_HANDLE));
        EXPECT(counter(dev, semA) == 70,
               "binary submit2 signal does not affect timeline semaphores");

        // VkSemaphoreSubmitInfo::value is ignored for binary semaphores; a
        // reused timeline helper may carry a nonzero value (CTS does this).
        VkSemaphoreSubmitInfo binary_wait{};
        binary_wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        binary_wait.semaphore = bin;
        binary_wait.value = 123;
        binary_wait.stageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        VkSubmitInfo2 w{};
        w.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        w.waitSemaphoreInfoCount = 1;
        w.pWaitSemaphoreInfos = &binary_wait;
        VK_CHECK(vkQueueSubmit2(queue, 1, &w, VK_NULL_HANDLE));
    }

    // ---- events: host vs device-only and non-rendering secondary sync ---
    {
        VkEventCreateInfo eci{};
        eci.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
        VkEvent ev = VK_NULL_HANDLE;
        VK_CHECK(vkCreateEvent(dev, &eci, nullptr, &ev));
        EXPECT(ev != VK_NULL_HANDLE, "regular event created");
        if (ev) {
            EXPECT(vkGetEventStatus(dev, ev) == VK_EVENT_RESET,
                   "event starts reset");
            VK_CHECK(vkSetEvent(dev, ev));
            EXPECT(vkGetEventStatus(dev, ev) == VK_EVENT_SET,
                   "host set event works");
            VK_CHECK(vkResetEvent(dev, ev));
            EXPECT(vkGetEventStatus(dev, ev) == VK_EVENT_RESET,
                   "host reset event works");
        }

        VkEventCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
        dci.flags = VK_EVENT_CREATE_DEVICE_ONLY_BIT;
        VkEvent dev_ev = VK_NULL_HANDLE;
        VK_CHECK(vkCreateEvent(dev, &dci, nullptr, &dev_ev));
        EXPECT(dev_ev != VK_NULL_HANDLE,
               "device-only event create flag accepted");
        if (dev_ev) {
            EXPECT_ERROR(vkGetEventStatus(dev, dev_ev),
                         "device-only event rejects host status query");
            EXPECT_ERROR(vkSetEvent(dev, dev_ev),
                         "device-only event rejects host set");
            EXPECT_ERROR(vkResetEvent(dev, dev_ev),
                         "device-only event rejects host reset");
        }

        // Non-rendering secondary command buffers: renderPass == null and no
        // inheritance rendering info with no RENDER_PASS_CONTINUE usage.
        VkCommandBuffer cbs[5] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                  VK_NULL_HANDLE, VK_NULL_HANDLE};
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cbs[0]));
        cbai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        cbai.commandBufferCount = 4;
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cbs[1]));

        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        VkCommandBufferBeginInfo sbi{};
        sbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        sbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        sbi.pInheritanceInfo = &ih;
        if (cbs[0] && cbs[1] && cbs[2] && cbs[3] && cbs[4] && ev && dev_ev) {
            VK_CHECK(vkBeginCommandBuffer(cbs[1], &sbi));
            vkCmdSetEvent(cbs[1], ev, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
            VK_CHECK(vkEndCommandBuffer(cbs[1]));
            VK_CHECK(vkBeginCommandBuffer(cbs[2], &sbi));
            vkCmdWaitEvents(cbs[2], 1, &ev, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, nullptr,
                            0, nullptr, 0, nullptr);
            VK_CHECK(vkEndCommandBuffer(cbs[2]));
            VK_CHECK(vkBeginCommandBuffer(cbs[3], &sbi));
            vkCmdSetEvent(cbs[3], dev_ev, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
            VK_CHECK(vkEndCommandBuffer(cbs[3]));
            VK_CHECK(vkBeginCommandBuffer(cbs[4], &sbi));
            vkCmdResetEvent(cbs[4], dev_ev, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
            VK_CHECK(vkEndCommandBuffer(cbs[4]));

            VkCommandBufferBeginInfo pbi{};
            pbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK_CHECK(vkBeginCommandBuffer(cbs[0], &pbi));
            vkCmdExecuteCommands(cbs[0], 4, &cbs[1]);
            VK_CHECK(vkEndCommandBuffer(cbs[0]));

            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cbs[0];
            VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            EXPECT(vkGetEventStatus(dev, ev) == VK_EVENT_SET,
                   "secondary event set/wait executed in order");
        }
        if (ev) vkDestroyEvent(dev, ev, nullptr);
        if (dev_ev) vkDestroyEvent(dev, dev_ev, nullptr);
        if (cbs[0]) {
            vkFreeCommandBuffers(dev, pool, 1, &cbs[0]);
            vkFreeCommandBuffers(dev, pool, 4, &cbs[1]);
        }
    }

    // ---- cleanup ---------------------------------------------------------
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroySemaphore(dev, semA, nullptr);
    vkDestroySemaphore(dev, semB, nullptr);
    vkDestroySemaphore(dev, bin, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    EXPECT(aurora_icd_live_objects() == 0, "no leaked ICD objects");

    if (g_failures) {
        std::fprintf(stderr, "test_timeline: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_timeline: PASS%s\n", sim ? " (RTL SimBackend)" : "");
    return 0;
}
