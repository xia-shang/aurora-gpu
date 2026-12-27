// Bounded Vulkan 1.1 external fence/semaphore (OPAQUE_FD) coverage.
//
// Direct-linked ICD host contract and RefBackend/RTL execution test:
//   * capability queries for VK_KHR_external_{fence,semaphore}_capabilities
//     (core 1.1 aliases and KHR aliases), supported OPAQUE_FD and loud-zero
//     unsupported handle types (SYNC_FD, Win32, dma-buf/syncobj);
//   * extension/API-version gating for export create info and *_fd entry
//     points, including Vulkan 1.0 dependencies;
//   * real Linux eventfd/pipe interop: export/import, fork/helper process and
//     thread wakeups, timeout/blocking waits, FD_CLOEXEC, dup independence;
//   * fence signal/export/import/wait/reset, reference transference and
//     temporary import restoration;
//   * binary semaphore queue signal/wait, external wakeup, consumption,
//     reference transference and temporary import restoration;
//   * timeline semaphore opaque-fd value propagation across semaphores and
//     processes plus the documented temporary-import restriction;
//   * negative matrix: malformed args/pNext/flags, unsupported handle types,
//     invalid/closed/duplicate/cross-kind fds, non-exportable objects,
//     destroyed handles, no live objects/fd leaks after teardown;
//   * a real compute kernel submitted under external fence/semaphore
//     synchronization and dumped for the RefBackend-vs-RTL differential.
#include <vulkan/vulkan.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <poll.h>
#include <string>
#include <sys/eventfd.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;
std::vector<uint32_t> g_dump;

void dump_float(float f) {
    uint32_t v = 0;
    std::memcpy(&v, &f, sizeof v);
    g_dump.push_back(v);
}

#define EXPECT(cond, msg)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__,      \
                         __LINE__);                                          \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define EXPECT_ERROR(expr, msg)                                              \
    do {                                                                     \
        VkResult r_ = (expr);                                                \
        if (r_ == VK_SUCCESS) {                                              \
            std::fprintf(stderr, "FAIL: %s unexpectedly succeeded (%s:%d)\n",\
                         #expr, __FILE__, __LINE__);                         \
            ++g_failures;                                                    \
        } else {                                                             \
            std::printf("  rejected as expected: %s (%s)\n", #expr, (msg));  \
        }                                                                    \
    } while (0)

#define EXPECT_RESULT(expr, want, msg)                                       \
    do {                                                                     \
        VkResult r_ = (expr);                                                \
        if (r_ != (want)) {                                                  \
            std::fprintf(stderr, "FAIL: %s -> %d expected %d (%s:%d)\n",     \
                         #expr, static_cast<int>(r_), static_cast<int>(want),\
                         __FILE__, __LINE__);                                \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define VK_CHECK(expr)                                                       \
    do {                                                                     \
        VkResult r_ = (expr);                                                \
        if (r_ != VK_SUCCESS) {                                              \
            std::fprintf(stderr, "VK_CHECK failed %d at %s:%d: %s\n",        \
                         static_cast<int>(r_), __FILE__, __LINE__, #expr);   \
            ++g_failures;                                                    \
            return false;                                                    \
        }                                                                    \
    } while (0)

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

bool has_ext(const std::vector<VkExtensionProperties>& exts,
             const char* name) {
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

bool fd_readable(int fd) {
    struct pollfd p {};
    p.fd = fd;
    p.events = POLLIN;
    int r;
    do {
        r = ::poll(&p, 1, 0);
    } while (r < 0 && errno == EINTR);
    return r > 0 && (p.revents & POLLIN) != 0;
}

bool fd_cloexec(int fd) {
    int fl = fcntl(fd, F_GETFD);
    return fl >= 0 && (fl & FD_CLOEXEC) != 0;
}

int write_eventfd_value(int fd, uint64_t value) {
    ssize_t n;
    do {
        n = ::write(fd, &value, sizeof value);
    } while (n < 0 && errno == EINTR);
    return n == static_cast<ssize_t>(sizeof value) ? 0 : -1;
}

int write_eventfd(int fd) {
    return write_eventfd_value(fd, 1);
}

int count_open_fds() {
    int n = 0;
    DIR* d = opendir("/proc/self/fd");
    if (!d) return -1;
    while (struct dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        ++n;
    }
    closedir(d);
    return n;
}

const char* kDeviceExts[] = {
    "VK_KHR_external_fence",
    "VK_KHR_external_fence_fd",
    "VK_KHR_external_semaphore",
    "VK_KHR_external_semaphore_fd",
};

VkResult create_instance(uint32_t api, const std::vector<const char*>& exts,
                         VkInstance* out) {
    *out = VK_NULL_HANDLE;
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = api;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    ici.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
    return vkCreateInstance(&ici, nullptr, out);
}

VkResult create_device(VkPhysicalDevice phys,
                       const std::vector<const char*>& exts,
                       bool timeline, VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceTimelineSemaphoreFeatures tl{};
    tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    tl.timelineSemaphore = timeline ? VK_TRUE : VK_FALSE;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
    dci.pNext = &tl;
    return vkCreateDevice(phys, &dci, nullptr, out);
}

struct Ctx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkBuffer a = VK_NULL_HANDLE, b = VK_NULL_HANDLE, c = VK_NULL_HANDLE;
    VkDeviceMemory ma = VK_NULL_HANDLE, mb = VK_NULL_HANDLE, mc = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipelineLayout playout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    float* a_ptr = nullptr;
    float* b_ptr = nullptr;
    float* c_ptr = nullptr;
    VkDeviceSize buf_size = 0;

    bool init(bool with_device_exts, uint32_t api = VK_API_VERSION_1_3) {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        VkResult r = create_instance(api, {}, &inst);
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "vkCreateInstance failed %d\n",
                         static_cast<int>(r));
            return false;
        }
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(inst, &count, &phys));
        std::vector<const char*> exts;
        if (with_device_exts)
            exts.assign(std::begin(kDeviceExts), std::end(kDeviceExts));
        r = create_device(phys, exts, true, &dev);
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "vkCreateDevice failed %d\n",
                         static_cast<int>(r));
            return false;
        }
        vkGetDeviceQueue(dev, 0, 0, &queue);
        VkCommandPoolCreateInfo cp{};
        cp.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cp.queueFamilyIndex = 0;
        VK_CHECK(vkCreateCommandPool(dev, &cp, nullptr, &pool));
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &cb));
        return true;
    }

    bool init_compute() {
        const std::vector<uint8_t> spv =
            read_file(std::string(AURORA_SPV_DIR) + "/vecadd.spv");
        EXPECT(!spv.empty(), "read vecadd.spv");
        if (spv.empty()) return false;
        buf_size = 4096;
        auto make_buf = [&](VkBuffer* buf, VkDeviceMemory* mem, float** ptr,
                            bool init) {
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = buf_size;
            bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vkCreateBuffer(dev, &bi, nullptr, buf) != VK_SUCCESS)
                return false;
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(dev, *buf, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = 0;
            if (vkAllocateMemory(dev, &mai, nullptr, mem) != VK_SUCCESS)
                return false;
            if (vkBindBufferMemory(dev, *buf, *mem, 0) != VK_SUCCESS)
                return false;
            void* p = nullptr;
            if (vkMapMemory(dev, *mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS)
                return false;
            *ptr = static_cast<float*>(p);
            for (VkDeviceSize i = 0; i < buf_size / 4; ++i)
                (*ptr)[i] = init ? 0.0f : 0.0f;
            return true;
        };
        if (!make_buf(&a, &ma, &a_ptr, true)) return false;
        if (!make_buf(&b, &mb, &b_ptr, true)) return false;
        if (!make_buf(&c, &mc, &c_ptr, true)) return false;
        for (uint32_t i = 0; i < buf_size / 4; ++i) {
            a_ptr[i] = static_cast<float>(i == 0 ? 2.0f : 1.0f);
            b_ptr[i] = static_cast<float>(i == 0 ? 3.0f : 4.0f);
        }
        VkDescriptorSetLayoutBinding lbs[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            lbs[i].binding = i;
            lbs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            lbs[i].descriptorCount = 1;
            lbs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dli{};
        dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dli.bindingCount = 3;
        dli.pBindings = lbs;
        if (vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl) != VK_SUCCESS)
            return false;
        VkDescriptorPoolSize psz{};
        psz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        psz.descriptorCount = 3;
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 1;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &psz;
        if (vkCreateDescriptorPool(dev, &dpi, nullptr, &dpool) != VK_SUCCESS)
            return false;
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        if (vkAllocateDescriptorSets(dev, &dsai, &set) != VK_SUCCESS)
            return false;
        VkDescriptorBufferInfo dbi[3]{};
        dbi[0] = {a, 0, VK_WHOLE_SIZE};
        dbi[1] = {b, 0, VK_WHOLE_SIZE};
        dbi[2] = {c, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &dbi[i];
        }
        vkUpdateDescriptorSets(dev, 3, writes, 0, nullptr);
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 8;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(dev, &pli, nullptr, &playout) != VK_SUCCESS)
            return false;
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &smi, nullptr, &mod) != VK_SUCCESS)
            return false;
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = playout;
        VkResult pr =
            vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr,
                                     &pipe);
        vkDestroyShaderModule(dev, mod, nullptr);
        return pr == VK_SUCCESS;
    }

    bool record_kernel(float scale = 1.0f, uint32_t n = 1024) {
        if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return false;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0,
                                1, &set, 0, nullptr);
        struct PC {
            uint32_t n;
            float scale;
        } pc{n, scale};
        vkCmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof pc, &pc);
        vkCmdDispatch(cb, 16, 1, 1);
        return vkEndCommandBuffer(cb) == VK_SUCCESS;
    }

    bool submit_cb(VkFence fence = VK_NULL_HANDLE,
                   VkSemaphore wait_sem = VK_NULL_HANDLE,
                   VkSemaphore signal_sem = VK_NULL_HANDLE) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        if (wait_sem) {
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &wait_sem;
            si.pWaitDstStageMask = &stage;
        }
        if (signal_sem) {
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &signal_sem;
        }
        return vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS;
    }

    void destroy() {
        if (pipe) vkDestroyPipeline(dev, pipe, nullptr);
        if (playout) vkDestroyPipelineLayout(dev, playout, nullptr);
        if (dpool) vkDestroyDescriptorPool(dev, dpool, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        if (a) vkDestroyBuffer(dev, a, nullptr);
        if (b) vkDestroyBuffer(dev, b, nullptr);
        if (c) vkDestroyBuffer(dev, c, nullptr);
        if (ma) vkFreeMemory(dev, ma, nullptr);
        if (mb) vkFreeMemory(dev, mb, nullptr);
        if (mc) vkFreeMemory(dev, mc, nullptr);
        if (pool) vkDestroyCommandPool(dev, pool, nullptr);
        if (dev) vkDestroyDevice(dev, nullptr);
        if (inst) vkDestroyInstance(inst, nullptr);
        *this = Ctx{};
    }
};

VkFence make_fence(VkDevice dev, bool signaled, bool exportable) {
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = signaled ? VK_FENCE_CREATE_SIGNALED_BIT : 0;
    VkExportFenceCreateInfo eci{};
    eci.sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO;
    eci.handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
    if (exportable) fci.pNext = &eci;
    VkFence f = VK_NULL_HANDLE;
    if (vkCreateFence(dev, &fci, nullptr, &f) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return f;
}

VkSemaphore make_sem(VkDevice dev, bool exportable,
                     VkSemaphoreType type = VK_SEMAPHORE_TYPE_BINARY,
                     uint64_t initial = 0) {
    VkSemaphoreTypeCreateInfo tci{};
    tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    tci.semaphoreType = type;
    tci.initialValue = initial;
    VkExportSemaphoreCreateInfo eci{};
    eci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    eci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    if (type == VK_SEMAPHORE_TYPE_TIMELINE || initial != 0)
        sci.pNext = &tci;
    else
        sci.pNext = &tci;
    if (exportable) {
        tci.pNext = &eci;
    }
    VkSemaphore s = VK_NULL_HANDLE;
    if (vkCreateSemaphore(dev, &sci, nullptr, &s) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return s;
}

int get_fence_fd(VkDevice dev, VkFence f) {
    VkFenceGetFdInfoKHR gi{};
    gi.sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR;
    gi.fence = f;
    gi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
    int fd = -1;
    if (vkGetFenceFdKHR(dev, &gi, &fd) != VK_SUCCESS) return -1;
    return fd;
}

int get_sem_fd(VkDevice dev, VkSemaphore s) {
    VkSemaphoreGetFdInfoKHR gi{};
    gi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    gi.semaphore = s;
    gi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    int fd = -1;
    if (vkGetSemaphoreFdKHR(dev, &gi, &fd) != VK_SUCCESS) return -1;
    return fd;
}

VkResult import_fence_fd(VkDevice dev, VkFence f, int fd,
                         VkFenceImportFlags flags = 0) {
    VkImportFenceFdInfoKHR ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR;
    ii.fence = f;
    ii.flags = flags;
    ii.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
    ii.fd = fd;
    return vkImportFenceFdKHR(dev, &ii);
}

VkResult import_sem_fd(VkDevice dev, VkSemaphore s, int fd,
                       VkSemaphoreImportFlags flags = 0) {
    VkImportSemaphoreFdInfoKHR ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
    ii.semaphore = s;
    ii.flags = flags;
    ii.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    ii.fd = fd;
    return vkImportSemaphoreFdKHR(dev, &ii);
}

uint64_t sem_counter(VkDevice dev, VkSemaphore s) {
    uint64_t v = 0;
    if (vkGetSemaphoreCounterValue(dev, s, &v) != VK_SUCCESS) return UINT64_MAX;
    return v;
}

bool test_contract_and_gating() {
    // Instance/device extension advertisement.
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(create_instance(
        VK_API_VERSION_1_3,
        {"VK_KHR_external_fence_capabilities",
         "VK_KHR_external_semaphore_capabilities"},
        &inst));
    uint32_t icount = 0;
    VK_CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &icount,
                                                    nullptr));
    std::vector<VkExtensionProperties> iexts(icount);
    VK_CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &icount,
                                                    iexts.data()));
    EXPECT(has_ext(iexts, "VK_KHR_external_fence_capabilities"),
           "instance advertises VK_KHR_external_fence_capabilities");
    EXPECT(has_ext(iexts, "VK_KHR_external_semaphore_capabilities"),
           "instance advertises VK_KHR_external_semaphore_capabilities");

    uint32_t pcount = 1;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pcount, &phys));
    uint32_t dcount = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &dcount,
                                                  nullptr));
    std::vector<VkExtensionProperties> dexts(dcount);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &dcount,
                                                  dexts.data()));
    for (const char* name : kDeviceExts)
        EXPECT(has_ext(dexts, name), name);

    // Capability queries: OPAQUE_FD supported; unsupported handle types zero.
    {
        VkPhysicalDeviceExternalFenceInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FENCE_INFO;
        fi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkExternalFenceProperties fp{};
        fp.sType = VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES;
        vkGetPhysicalDeviceExternalFenceProperties(phys, &fi, &fp);
        EXPECT(fp.compatibleHandleTypes ==
                   VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT,
               "fence capability compatible OPAQUE_FD only");
        EXPECT(fp.exportFromImportedHandleTypes ==
                   VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT,
               "fence capability exportFromImported OPAQUE_FD");
        EXPECT(fp.externalFenceFeatures ==
                   (VK_EXTERNAL_FENCE_FEATURE_EXPORTABLE_BIT |
                    VK_EXTERNAL_FENCE_FEATURE_IMPORTABLE_BIT),
               "fence capability exportable+importable");
        // KHR alias matches core.
        VkExternalFenceProperties fpk{};
        fpk.sType = VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES;
        auto khr_fence = reinterpret_cast<
            PFN_vkGetPhysicalDeviceExternalFencePropertiesKHR>(
            vkGetInstanceProcAddr(
                inst, "vkGetPhysicalDeviceExternalFencePropertiesKHR"));
        EXPECT(khr_fence != nullptr, "fence capability KHR alias resolves");
        if (khr_fence) khr_fence(phys, &fi, &fpk);
        EXPECT(fpk.externalFenceFeatures == fp.externalFenceFeatures &&
                   fpk.compatibleHandleTypes == fp.compatibleHandleTypes,
               "fence capability KHR alias matches core");

        VkPhysicalDeviceExternalFenceInfo sync{};
        sync.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FENCE_INFO;
        sync.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
        VkExternalFenceProperties sp{};
        sp.sType = VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES;
        vkGetPhysicalDeviceExternalFenceProperties(phys, &sync, &sp);
        EXPECT(sp.externalFenceFeatures == 0 &&
                   sp.compatibleHandleTypes == 0,
               "unsupported fence SYNC_FD capability is zero");
        sync.handleType = static_cast<VkExternalFenceHandleTypeFlagBits>(0x80);
        sp = {};
        sp.sType = VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES;
        vkGetPhysicalDeviceExternalFenceProperties(phys, &sync, &sp);
        EXPECT(sp.externalFenceFeatures == 0,
               "invalid fence handle enum capability is zero");

        VkPhysicalDeviceExternalSemaphoreInfo si{};
        si.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
        si.handleType =
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkExternalSemaphoreProperties sprop{};
        sprop.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
        vkGetPhysicalDeviceExternalSemaphoreProperties(phys, &si, &sprop);
        EXPECT(sprop.compatibleHandleTypes ==
                   VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
               "semaphore capability compatible OPAQUE_FD only");
        EXPECT(sprop.externalSemaphoreFeatures ==
                   (VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT |
                    VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT),
               "semaphore capability exportable+importable");
        auto khr_sem = reinterpret_cast<
            PFN_vkGetPhysicalDeviceExternalSemaphorePropertiesKHR>(
            vkGetInstanceProcAddr(
                inst,
                "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR"));
        EXPECT(khr_sem != nullptr, "semaphore capability KHR alias resolves");
        // Timeline semaphore query chains VkSemaphoreTypeCreateInfo.
        VkSemaphoreTypeCreateInfo tci{};
        tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        si.pNext = &tci;
        VkExternalSemaphoreProperties tsprop{};
        tsprop.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
        vkGetPhysicalDeviceExternalSemaphoreProperties(phys, &si, &tsprop);
        EXPECT(tsprop.externalSemaphoreFeatures ==
                   sprop.externalSemaphoreFeatures,
               "timeline capability advertises the same OPAQUE_FD parity");
        // Unsupported SYNC_FD / DRM syncobj / Win32 -> zero.
        for (VkExternalSemaphoreHandleTypeFlagBits ht : {
                 VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
                 VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT,
                 static_cast<VkExternalSemaphoreHandleTypeFlagBits>(0x200),
             }) {
            si.pNext = nullptr;
            si.handleType = ht;
            VkExternalSemaphoreProperties z{};
            z.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
            vkGetPhysicalDeviceExternalSemaphoreProperties(phys, &si, &z);
            EXPECT(z.externalSemaphoreFeatures == 0 &&
                       z.compatibleHandleTypes == 0,
                   "unsupported semaphore handle type capability zero");
        }
        // Malformed capability query info is rejected with zero output.
        fi.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        VkExternalFenceProperties bad{};
        bad.sType = VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES;
        vkGetPhysicalDeviceExternalFenceProperties(phys, &fi, &bad);
        EXPECT(bad.externalFenceFeatures == 0,
               "malformed fence capability info yields zero");
    }

    VkDevice dev = VK_NULL_HANDLE;
    const std::vector<const char*> all_dev_exts(
        std::begin(kDeviceExts), std::end(kDeviceExts));
    VK_CHECK(create_device(phys, all_dev_exts, true, &dev));
    for (const char* fn : {"vkImportFenceFdKHR", "vkGetFenceFdKHR",
                           "vkImportSemaphoreFdKHR",
                           "vkGetSemaphoreFdKHR"})
        EXPECT(vkGetDeviceProcAddr(dev, fn) != nullptr, fn);
    // CTS nests VkSemaphoreTypeCreateInfo inside VkExportSemaphoreCreateInfo
    // in the flattened VkSemaphoreCreateInfo pNext chain.
    {
        VkSemaphoreTypeCreateInfo stci{};
        stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        VkExportSemaphoreCreateInfo esci{};
        esci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
        esci.pNext = &stci;
        esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &esci;
        for (VkSemaphoreType type :
             {VK_SEMAPHORE_TYPE_BINARY, VK_SEMAPHORE_TYPE_TIMELINE}) {
            stci.semaphoreType = type;
            stci.initialValue =
                type == VK_SEMAPHORE_TYPE_TIMELINE ? 4u : 0u;
            VkSemaphore nested = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateSemaphore(dev, &sci, nullptr, &nested),
                          VK_SUCCESS,
                          "nested export semaphore pNext chain accepted");
            if (nested) {
                int nfd = get_sem_fd(dev, nested);
                EXPECT(nfd >= 0, "nested-pNext semaphore exports opaque fd");
                if (nfd >= 0) ::close(nfd);
                if (type == VK_SEMAPHORE_TYPE_TIMELINE)
                    EXPECT(sem_counter(dev, nested) == 4,
                           "nested timeline semaphore initial value");
                vkDestroySemaphore(dev, nested, nullptr);
            }
        }
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);

    // Device without extension: *_fd entry points reject, export create info
    // is still core on a 1.3 instance (but get fd rejects).
    {
        VkInstance i2 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_3, {}, &i2));
        VkPhysicalDevice p2 = VK_NULL_HANDLE;
        uint32_t n = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(i2, &n, &p2));
        VkDevice d2 = VK_NULL_HANDLE;
        VK_CHECK(create_device(p2, {}, true, &d2));
        VkFence f = make_fence(d2, false, true);
        EXPECT(f != VK_NULL_HANDLE,
               "core 1.1 export fence create works without extension");
        int fd = -1;
        VkFenceGetFdInfoKHR gi{};
        gi.sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR;
        gi.fence = f;
        gi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        EXPECT_ERROR(vkGetFenceFdKHR(d2, &gi, &fd),
                     "get fence fd requires VK_KHR_external_fence_fd");
        VkImportFenceFdInfoKHR fi{};
        fi.sType = VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR;
        fi.fence = f;
        fi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        fi.fd = -1;
        EXPECT_ERROR(vkImportFenceFdKHR(d2, &fi),
                     "import fence fd requires VK_KHR_external_fence_fd");
        VkSemaphore s = make_sem(d2, true);
        EXPECT(s != VK_NULL_HANDLE,
               "core 1.1 export semaphore create works without extension");
        VkSemaphoreGetFdInfoKHR sgi{};
        sgi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
        sgi.semaphore = s;
        sgi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        EXPECT_ERROR(vkGetSemaphoreFdKHR(d2, &sgi, &fd),
                     "get semaphore fd requires VK_KHR_external_semaphore_fd");
        VkImportSemaphoreFdInfoKHR si{};
        si.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
        si.semaphore = s;
        si.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        si.fd = -1;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(d2, &si),
                     "import semaphore fd requires "
                     "VK_KHR_external_semaphore_fd");
        vkDestroyFence(d2, f, nullptr);
        vkDestroySemaphore(d2, s, nullptr);
        vkDestroyDevice(d2, nullptr);
        vkDestroyInstance(i2, nullptr);
    }

    // Capability instance extensions require
    // VK_KHR_get_physical_device_properties2 on Vulkan 1.0.
    for (const char* cap :
         {"VK_KHR_external_fence_capabilities",
          "VK_KHR_external_semaphore_capabilities",
          "VK_KHR_external_memory_capabilities"}) {
        VkInstance bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_instance(VK_API_VERSION_1_0, {cap}, &bad),
                      VK_ERROR_EXTENSION_NOT_PRESENT,
                      "1.0 capability extension requires properties2");
        if (bad) vkDestroyInstance(bad, nullptr);
    }

    // Vulkan 1.0 instance: capability query gated by instance extension and
    // export create info / fd ops require the 1.0 extension dependencies.
    {
        VkInstance i10 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_0, {}, &i10));
        VkPhysicalDevice p10 = VK_NULL_HANDLE;
        uint32_t n = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(i10, &n, &p10));
        VkPhysicalDeviceExternalFenceInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FENCE_INFO;
        fi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkExternalFenceProperties fp{};
        fp.sType = VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES;
        vkGetPhysicalDeviceExternalFenceProperties(p10, &fi, &fp);
        EXPECT(fp.externalFenceFeatures == 0,
               "1.0 instance without capability extension reports zero");
        // Enabling the 1.0 external fence extensions without their
        // capability instance dependency is rejected at vkCreateDevice.
        VkDevice d10 = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(
                          p10,
                          {"VK_KHR_external_fence",
                           "VK_KHR_external_fence_fd"},
                          false, &d10),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.0 external fence chain requires capability instance "
                      "extension");
        if (d10) vkDestroyDevice(d10, nullptr);
        // A plain 1.0 device cannot use export fence create info either.
        VkDevice dplain = VK_NULL_HANDLE;
        VK_CHECK(create_device(p10, {}, false, &dplain));
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkExportFenceCreateInfo eci{};
        eci.sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO;
        eci.handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        fci.pNext = &eci;
        VkFence f = VK_NULL_HANDLE;
        EXPECT_ERROR(vkCreateFence(dplain, &fci, nullptr, &f),
                     "1.0 export fence requires capability instance ext");
        vkDestroyDevice(dplain, nullptr);
        vkDestroyInstance(i10, nullptr);
    }
    {
        VkInstance i10 = VK_NULL_HANDLE;
        std::vector<const char*> exts = {
            "VK_KHR_get_physical_device_properties2",
            "VK_KHR_external_fence_capabilities",
            "VK_KHR_external_semaphore_capabilities"};
        VK_CHECK(create_instance(VK_API_VERSION_1_0, exts, &i10));
        VkPhysicalDevice p10 = VK_NULL_HANDLE;
        uint32_t n = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(i10, &n, &p10));
        EXPECT(vkGetInstanceProcAddr(
                   i10, "vkGetPhysicalDeviceExternalFenceProperties") ==
                   nullptr &&
                   vkGetInstanceProcAddr(
                       i10,
                       "vkGetPhysicalDeviceExternalSemaphoreProperties") ==
                       nullptr,
               "core 1.1 external sync capability queries null on 1.0");
        EXPECT(vkGetInstanceProcAddr(
                   i10, "vkGetPhysicalDeviceExternalFencePropertiesKHR") !=
                   nullptr &&
                   vkGetInstanceProcAddr(
                       i10,
                       "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR") !=
                       nullptr,
               "enabled 1.0 external sync capability KHR aliases resolve");
        VkPhysicalDeviceExternalFenceInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FENCE_INFO;
        fi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkExternalFenceProperties fp{};
        fp.sType = VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES;
        vkGetPhysicalDeviceExternalFenceProperties(p10, &fi, &fp);
        EXPECT(fp.externalFenceFeatures ==
                   (VK_EXTERNAL_FENCE_FEATURE_EXPORTABLE_BIT |
                    VK_EXTERNAL_FENCE_FEATURE_IMPORTABLE_BIT),
               "1.0 capability extension enables the query");
        // Missing core extension dependency: enabling only *_fd is rejected
        // loudly at vkCreateDevice on a 1.0 instance.
        VkDevice dmiss = VK_NULL_HANDLE;
        EXPECT_RESULT(create_device(p10, {"VK_KHR_external_fence_fd"}, false,
                                    &dmiss),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "1.0 *_fd requires VK_KHR_external_fence dependency");
        if (dmiss) vkDestroyDevice(dmiss, nullptr);
        // Full 1.0 dependency chain works.
        VkDevice d10 = VK_NULL_HANDLE;
        VK_CHECK(create_device(
            p10, {"VK_KHR_external_fence", "VK_KHR_external_fence_fd"},
            false, &d10));
        VkFence f2 = make_fence(d10, false, true);
        EXPECT(f2 != VK_NULL_HANDLE, "1.0 full dependency export fence");
        if (f2) {
            int fd = get_fence_fd(d10, f2);
            EXPECT(fd >= 0, "1.0 full dependency get fence fd");
            if (fd >= 0) ::close(fd);
            vkDestroyFence(d10, f2, nullptr);
        }
        vkDestroyDevice(d10, nullptr);
        vkDestroyInstance(i10, nullptr);
    }
    // Pre-1.2 applications that enable VK_KHR_timeline_semaphore without
    // chaining VkPhysicalDeviceTimelineSemaphoreFeatures (CTS 1.1 signal-order
    // and cross-instance devices) can create timeline semaphores.  An explicit
    // feature declaration of VK_FALSE is still rejected (tested elsewhere).
    {
        VkInstance i11 = VK_NULL_HANDLE;
        VK_CHECK(create_instance(VK_API_VERSION_1_1, {}, &i11));
        VkPhysicalDevice p11 = VK_NULL_HANDLE;
        uint32_t n = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(i11, &n, &p11));
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* tl_ext = "VK_KHR_timeline_semaphore";
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = &tl_ext;
        VkDevice dtl = VK_NULL_HANDLE;
        VkResult dr = vkCreateDevice(p11, &dci, nullptr, &dtl);
        EXPECT(dr == VK_SUCCESS,
               "1.1 device with timeline extension only created");
        if (dtl) {
            VkSemaphoreTypeCreateInfo stci{};
            stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
            stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            VkSemaphoreCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            sci.pNext = &stci;
            VkSemaphore ts = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateSemaphore(dtl, &sci, nullptr, &ts),
                          VK_SUCCESS,
                          "timeline extension alone permits timeline semaphore "
                          "on 1.1");
            if (ts) vkDestroySemaphore(dtl, ts, nullptr);
            vkDestroyDevice(dtl, nullptr);
        }
        vkDestroyInstance(i11, nullptr);
    }
    std::printf("external sync contract/gating PASS\n");
    return true;
}

bool test_fence_positive() {
    Ctx ctx;
    if (!ctx.init(true)) return false;
    if (!ctx.init_compute()) {
        ctx.destroy();
        return false;
    }
    VkDevice dev = ctx.dev;

    // Export -> queue submit with real compute -> fd readable; reference
    // transference to another fence and reset.
    {
        VkFence f = make_fence(dev, false, true);
        EXPECT(f != VK_NULL_HANDLE, "exportable fence created");
        int fd1 = get_fence_fd(dev, f);
        int fd2 = get_fence_fd(dev, f);
        EXPECT(fd1 >= 0 && fd2 >= 0, "fence export returns real fds");
        EXPECT(fd1 != fd2, "each export returns a new file descriptor");
        EXPECT(fd_cloexec(fd1) && fd_cloexec(fd2),
               "exported fence fds have FD_CLOEXEC");
        EXPECT(!fd_readable(fd1), "fresh fence fd is unsignaled");
        VkFence imported = make_fence(dev, false, false);
        VkResult ir = import_fence_fd(dev, imported, fd2);
        EXPECT(ir == VK_SUCCESS, "import reference fence fd succeeds");
        EXPECT(vkGetFenceStatus(dev, imported) == VK_NOT_READY,
               "imported fence observes unsignaled payload");

        EXPECT(ctx.record_kernel(1.0f), "record kernel under external fence");
        VkSubmitInfo fsub{};
        fsub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        fsub.commandBufferCount = 1;
        fsub.pCommandBuffers = &ctx.cb;
        VkResult sr = vkQueueSubmit(ctx.queue, 1, &fsub, f);
        EXPECT(sr == VK_SUCCESS, "queue submit with exported fence succeeds");
        EXPECT(std::fabs(ctx.c_ptr[0] - 5.0f) < 1e-6f,
               "real kernel produced C[0]=5 under external fence");
        dump_float(ctx.c_ptr[0]);
        EXPECT(vkGetFenceStatus(dev, f) == VK_SUCCESS,
               "submitted fence is signaled");
        EXPECT(fd_readable(fd1),
               "exported fence fd becomes readable on submission signal");
        EXPECT(vkGetFenceStatus(dev, imported) == VK_SUCCESS,
               "reference-imported fence observes signal");
        VK_CHECK(vkWaitForFences(dev, 1, &f, VK_TRUE, 0));
        // Reset through the imported handle resets the shared payload.
        VK_CHECK(vkResetFences(dev, 1, &imported));
        EXPECT(!fd_readable(fd1),
               "reset through reference-imported fence clears shared fd");
        EXPECT(vkGetFenceStatus(dev, f) == VK_NOT_READY,
               "original fence is unsignaled after imported reset");
        // Queue submission signals both.
        EXPECT(ctx.record_kernel(1.0f), "record kernel again");
        EXPECT(ctx.submit_cb(f), "submit with reset exported fence");
        EXPECT(vkGetFenceStatus(dev, imported) == VK_SUCCESS &&
                   fd_readable(fd1),
               "signal through original reaches imported fence/fd");
        // Closing one app-owned fd does not disturb the fence or other fd.
        ::close(fd2);
        VK_CHECK(vkResetFences(dev, 1, &f));
        EXPECT(!fd_readable(fd1), "remaining app fd still tracks reset");
        VkFenceGetFdInfoKHR gi{};
        gi.sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR;
        gi.fence = f;
        gi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        int fd3 = -1;
        VK_CHECK(vkGetFenceFdKHR(dev, &gi, &fd3));
        EXPECT(fd3 >= 0 && fd3 != fd1, "re-export creates a new fd");
        if (fd3 >= 0) ::close(fd3);
        ::close(fd1);
        vkDestroyFence(dev, imported, nullptr);
        vkDestroyFence(dev, f, nullptr);
    }

    // External eventfd wakeup, timeout and import ownership; temporary import
    // restores the permanent payload on reset.
    {
        int ext = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        EXPECT(ext >= 0, "external eventfd created");
        int writer = ::dup(ext);
        EXPECT(writer >= 0, "duplicate external eventfd writer");
        VkFence f = make_fence(dev, false, false);
        EXPECT(import_fence_fd(dev, f, ext) == VK_SUCCESS,
               "import externally-created eventfd fence");
        EXPECT(vkGetFenceStatus(dev, f) == VK_NOT_READY,
               "imported external unsignaled fence not ready");
        auto t0 = std::chrono::steady_clock::now();
        EXPECT_RESULT(vkWaitForFences(dev, 1, &f, VK_TRUE, 20'000'000ull),
                      VK_TIMEOUT, "imported fence finite timeout");
        auto elapsed = std::chrono::steady_clock::now() - t0;
        EXPECT(elapsed < std::chrono::seconds(1),
               "finite imported fence wait is bounded");
        // Thread wakeup.
        std::thread wr([writer] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            write_eventfd(writer);
        });
        VkResult wr_res =
            vkWaitForFences(dev, 1, &f, VK_TRUE, 2'000'000'000ull);
        wr.join();
        EXPECT(wr_res == VK_SUCCESS,
               "external thread signal wakes vkWaitForFences");
        VK_CHECK(vkResetFences(dev, 1, &f));
        EXPECT(vkGetFenceStatus(dev, f) == VK_NOT_READY,
               "reset imported fence drains shared eventfd");
        // Export from imported payload is allowed and returns readable after
        // external signal.
        write_eventfd(writer);
        EXPECT(vkGetFenceStatus(dev, f) == VK_SUCCESS,
               "external fd write signals imported fence");
        int exported = get_fence_fd(dev, f);
        EXPECT(exported >= 0 && fd_readable(exported),
               "export from imported fence reflects signaled state");
        if (exported >= 0) ::close(exported);
        ::close(writer);
        vkDestroyFence(dev, f, nullptr);

        // Temporary import on top of a signaled permanent exportable fence.
        VkFence perm = make_fence(dev, true, true);
        int pfd = get_fence_fd(dev, perm);
        EXPECT(pfd >= 0 && fd_readable(pfd),
               "permanent signaled fence export readable");
        int temp = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        EXPECT(import_fence_fd(dev, perm, temp,
                               VK_FENCE_IMPORT_TEMPORARY_BIT) == VK_SUCCESS,
               "temporary fence import succeeds");
        EXPECT(vkGetFenceStatus(dev, perm) == VK_NOT_READY,
               "temporary unsignaled payload overrides permanent");
        VK_CHECK(vkResetFences(dev, 1, &perm));
        EXPECT(vkGetFenceStatus(dev, perm) == VK_NOT_READY &&
                   !fd_readable(pfd),
               "reset restores permanent payload then unsignals it");
        if (pfd >= 0) ::close(pfd);
        vkDestroyFence(dev, perm, nullptr);

        // A subsequent temporary import replaces only the temporary payload;
        // reset must still restore the original permanent payload.
        VkFence perm2 = make_fence(dev, true, true);
        int pfd2 = get_fence_fd(dev, perm2);
        EXPECT(pfd2 >= 0 && fd_readable(pfd2),
               "permanent signaled fence export readable (double temp)");
        int temp_a = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        int temp_b = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        int temp_b_keep = ::dup(temp_b);
        EXPECT(import_fence_fd(dev, perm2, temp_a,
                               VK_FENCE_IMPORT_TEMPORARY_BIT) == VK_SUCCESS &&
                   import_fence_fd(dev, perm2, temp_b,
                                   VK_FENCE_IMPORT_TEMPORARY_BIT) ==
                       VK_SUCCESS,
               "two consecutive temporary fence imports succeed");
        write_eventfd(temp_b_keep);
        EXPECT(vkGetFenceStatus(dev, perm2) == VK_SUCCESS,
               "second temporary fence payload is active");
        VK_CHECK(vkResetFences(dev, 1, &perm2));
        EXPECT(vkGetFenceStatus(dev, perm2) == VK_NOT_READY &&
                   !fd_readable(pfd2),
               "reset after second temp import restores original permanent");
        if (temp_b_keep >= 0) ::close(temp_b_keep);
        if (pfd2 >= 0) ::close(pfd2);
        vkDestroyFence(dev, perm2, nullptr);
    }

    // Importing an externally signaled eventfd fence preserves readability
    // until reset drains the shared payload.
    {
        int ext_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        EXPECT(ext_fd >= 0 && write_eventfd(ext_fd) == 0,
               "signaled external eventfd created");
        VkFence f = make_fence(dev, false, false);
        EXPECT(import_fence_fd(dev, f, ext_fd) == VK_SUCCESS,
               "import already-signaled external fence fd");
        EXPECT(vkGetFenceStatus(dev, f) == VK_SUCCESS,
               "imported signaled fence reports ready");
        VK_CHECK(vkResetFences(dev, 1, &f));
        EXPECT(vkGetFenceStatus(dev, f) == VK_NOT_READY,
               "reset drains imported signaled fence payload");
        vkDestroyFence(dev, f, nullptr);
    }

    // Fork/process interop both directions.
    {
        VkFence f = make_fence(dev, false, true);
        int fd = get_fence_fd(dev, f);
        EXPECT(fd >= 0, "export fence fd for fork");
        EXPECT(ctx.submit_cb(f), "submit after reset with exported fence");
        pid_t pid = fork();
        EXPECT(pid >= 0, "fork for fence poll");
        if (pid == 0) {
            for (int i = 0; i < 1000; ++i) {
                if (fd_readable(fd)) _exit(0);
                usleep(1000);
            }
            _exit(1);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        EXPECT(WIFEXITED(status) && WEXITSTATUS(status) == 0,
               "child process observes exported signaled fence fd");
        vkDestroyFence(dev, f, nullptr);
        ::close(fd);

        VkFence f2 = make_fence(dev, false, true);
        int fd2 = get_fence_fd(dev, f2);
        pid_t pid2 = fork();
        EXPECT(pid2 >= 0, "fork for fence signal");
        if (pid2 == 0) {
            usleep(30000);
            uint64_t one = 1;
            ssize_t n = ::write(fd2, &one, sizeof one);
            _exit(n == static_cast<ssize_t>(sizeof one) ? 0 : 1);
        }
        VkResult wr =
            vkWaitForFences(dev, 1, &f2, VK_TRUE, 2'000'000'000ull);
        waitpid(pid2, &status, 0);
        EXPECT(wr == VK_SUCCESS && WIFEXITED(status) &&
                   WEXITSTATUS(status) == 0,
               "child process writes exported fence fd and wakes parent");
        vkDestroyFence(dev, f2, nullptr);
        ::close(fd2);
    }

    // waitAll/ANY across external fences.
    {
        VkFence a = make_fence(dev, false, true);
        VkFence b = make_fence(dev, false, true);
        int fa = get_fence_fd(dev, a);
        int fb = get_fence_fd(dev, b);
        write_eventfd(fa);
        VkFence arr[2] = {a, b};
        EXPECT_RESULT(vkWaitForFences(dev, 2, arr, VK_FALSE, 0), VK_SUCCESS,
                      "ANY wait succeeds with one external fence signaled");
        EXPECT_RESULT(vkWaitForFences(dev, 2, arr, VK_TRUE, 0), VK_TIMEOUT,
                      "ALL wait times out with one external fence pending");
        write_eventfd(fb);
        EXPECT_RESULT(vkWaitForFences(dev, 2, arr, VK_TRUE, 1'000'000ull),
                      VK_SUCCESS, "ALL wait succeeds after second signal");
        vkDestroyFence(dev, a, nullptr);
        vkDestroyFence(dev, b, nullptr);
        ::close(fa);
        ::close(fb);
    }

    // Exported fd survives destroying the originating fence; no fd leak.
    // Run one warm-up iteration so stale cross-kind canaries left by earlier
    // app-owned exports (pruned lazily on the next external API call) are
    // already accounted for before the measured loop.
    {
        int before = -1;
        int after = -1;
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) before = count_open_fds();
            for (int i = 0; i < 32; ++i) {
                VkFence f = make_fence(dev, true, true);
                int fd = get_fence_fd(dev, f);
                VkFence g = make_fence(dev, false, false);
                int dupfd = ::dup(fd);
                EXPECT(import_fence_fd(dev, g, dupfd) == VK_SUCCESS,
                       "loop import fence fd");
                vkDestroyFence(dev, f, nullptr);
                EXPECT(fd_readable(fd),
                       "exported fd stays valid after source fence destroy");
                ::close(fd);
                vkDestroyFence(dev, g, nullptr);
            }
            if (pass == 1) after = count_open_fds();
        }
        EXPECT(before >= 0 && after == before,
               "export/import/destroy loop does not leak file descriptors");
    }

    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "fence positive leaves no live ICD objects");
    std::printf("external sync fence positive PASS\n");
    return true;
}

bool test_semaphore_positive() {
    Ctx ctx;
    if (!ctx.init(true)) return false;
    if (!ctx.init_compute()) {
        ctx.destroy();
        return false;
    }
    VkDevice dev = ctx.dev;

    // Binary semaphore queue signal -> exported fd readable; reference import
    // waits/consumes and a second semaphore chains the signal.
    {
        VkSemaphore s1 = make_sem(dev, true);
        VkSemaphore s2 = make_sem(dev, false);
        VkSemaphore s3 = make_sem(dev, true);
        EXPECT(s1 && s2 && s3, "binary semaphores created");
        int fd1 = get_sem_fd(dev, s1);
        int fd3 = get_sem_fd(dev, s3);
        EXPECT(fd1 >= 0 && fd3 >= 0, "semaphore exports return real fds");
        EXPECT(fd_cloexec(fd1) && fd_cloexec(fd3),
               "exported semaphore fds have FD_CLOEXEC");
        EXPECT(!fd_readable(fd1) && !fd_readable(fd3),
               "fresh binary semaphore exports unsignaled");
        EXPECT(import_sem_fd(dev, s2, fd1) == VK_SUCCESS,
               "import reference binary semaphore fd");
        EXPECT(ctx.record_kernel(2.0f),
               "record kernel under external semaphores");
        EXPECT(ctx.submit_cb(VK_NULL_HANDLE, VK_NULL_HANDLE, s1),
               "queue submit signals exported binary semaphore");
        EXPECT(fd_readable(fd1),
               "exported binary semaphore fd readable after submit");
        EXPECT(std::fabs(ctx.c_ptr[0] - 7.0f) < 1e-6f,
               "real kernel produced C[0]=7 under semaphore signal");
        dump_float(ctx.c_ptr[0]);
        // Wait on the imported semaphore and signal s3; empty command buffer.
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkFence wait_fence = make_fence(dev, false, true);
        int wf = get_fence_fd(dev, wait_fence);
        EXPECT(ctx.submit_cb(wait_fence, s2, s3),
               "queue submit waits imported semaphore and signals s3");
        VK_CHECK(vkWaitForFences(dev, 1, &wait_fence, VK_TRUE, 0));
        EXPECT(fd_readable(fd3),
               "s3 exported fd readable after chained queue signal");
        EXPECT(!fd_readable(fd1),
               "binary semaphore wait consumes the shared signal");
        EXPECT(fd_readable(wf), "fence fd readable on wait-fence completion");
        if (wf >= 0) ::close(wf);
        ::close(fd3);
        vkDestroyFence(dev, wait_fence, nullptr);
        vkDestroySemaphore(dev, s3, nullptr);
        vkDestroySemaphore(dev, s2, nullptr);
        vkDestroySemaphore(dev, s1, nullptr);
    }

    // External eventfd wakeup for a queue wait, timeout behavior via fence.
    {
        int ext = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        int writer = ::dup(ext);
        VkSemaphore s = make_sem(dev, false);
        EXPECT(import_sem_fd(dev, s, ext) == VK_SUCCESS,
               "import externally created binary semaphore fd");
        std::thread wr([writer] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            write_eventfd(writer);
        });
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkFence f = make_fence(dev, false, false);
        VkResult sr = ctx.submit_cb(f, s, VK_NULL_HANDLE) ? VK_SUCCESS
                                                          : VK_ERROR_UNKNOWN;
        wr.join();
        EXPECT(sr == VK_SUCCESS,
               "queue submit wakes when external semaphore fd signaled");
        EXPECT(vkGetFenceStatus(dev, f) == VK_SUCCESS,
               "fence completes after imported binary wait");
        ::close(writer);
        vkDestroyFence(dev, f, nullptr);
        vkDestroySemaphore(dev, s, nullptr);
    }

    // Temporary binary import restored after the next semaphore wait.
    {
        VkSemaphore perm = make_sem(dev, true);
        int pfd = get_sem_fd(dev, perm);
        // Signal permanent payload through queue.
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        EXPECT(ctx.submit_cb(VK_NULL_HANDLE, VK_NULL_HANDLE, perm),
               "signal permanent binary semaphore");
        EXPECT(fd_readable(pfd), "permanent payload signaled");
        int temp = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        int temp_keep = ::dup(temp);
        write_eventfd(temp_keep);
        EXPECT(import_sem_fd(dev, perm, temp,
                             VK_SEMAPHORE_IMPORT_TEMPORARY_BIT) == VK_SUCCESS,
               "temporary binary semaphore import succeeds");
        VkFence f1 = make_fence(dev, false, false);
        EXPECT(ctx.submit_cb(f1, perm, VK_NULL_HANDLE),
               "wait consumes temporary binary payload and restores permanent");
        EXPECT(!fd_readable(temp_keep),
               "temporary payload consumed by queue wait");
        EXPECT(fd_readable(pfd),
               "permanent signaled payload restored after temporary wait");
        VkFence f2 = make_fence(dev, false, false);
        EXPECT(ctx.submit_cb(f2, perm, VK_NULL_HANDLE),
               "second wait consumes restored permanent payload");
        EXPECT(!fd_readable(pfd),
               "restored permanent payload consumed by second wait");
        ::close(temp_keep);
        ::close(pfd);
        vkDestroyFence(dev, f1, nullptr);
        vkDestroyFence(dev, f2, nullptr);
        vkDestroySemaphore(dev, perm, nullptr);
    }

    // Two consecutive temporary binary imports keep the last permanent payload
    // and restore it after the next queue wait.
    {
        VkSemaphore perm = make_sem(dev, true);
        int pfd = get_sem_fd(dev, perm);
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        EXPECT(ctx.submit_cb(VK_NULL_HANDLE, VK_NULL_HANDLE, perm) &&
                   fd_readable(pfd),
               "signal permanent binary semaphore before double temp import");
        int temp_a = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        int temp_b = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        int temp_b_keep = ::dup(temp_b);
        EXPECT(import_sem_fd(dev, perm, temp_a,
                             VK_SEMAPHORE_IMPORT_TEMPORARY_BIT) == VK_SUCCESS,
               "first temporary semaphore import");
        EXPECT(import_sem_fd(dev, perm, temp_b,
                             VK_SEMAPHORE_IMPORT_TEMPORARY_BIT) == VK_SUCCESS,
               "second temporary semaphore import replaces first");
        write_eventfd(temp_b_keep);
        VkFence f = make_fence(dev, false, false);
        EXPECT(ctx.submit_cb(f, perm, VK_NULL_HANDLE),
               "wait consumes second temporary binary payload");
        EXPECT(!fd_readable(temp_b_keep) && fd_readable(pfd),
               "original permanent semaphore payload restored after wait");
        ::close(temp_b_keep);
        ::close(pfd);
        vkDestroyFence(dev, f, nullptr);
        vkDestroySemaphore(dev, perm, nullptr);
    }

    // Foreign eventfd with an initial timeline counter value imports into a
    // timeline semaphore and preserves the value as the shared payload.
    {
        int ext = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        int keep = ::dup(ext);
        EXPECT(write_eventfd_value(ext, 5) == 0,
               "foreign eventfd initialized to timeline value 5");
        VkSemaphore tl = make_sem(dev, false, VK_SEMAPHORE_TYPE_TIMELINE, 0);
        EXPECT(import_sem_fd(dev, tl, ext) == VK_SUCCESS,
               "import foreign timeline eventfd");
        EXPECT(sem_counter(dev, tl) == 5,
               "imported foreign timeline observes initial value 5");
        VkSemaphoreSignalInfo ssi{};
        ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        ssi.semaphore = tl;
        ssi.value = 9;
        VK_CHECK(vkSignalSemaphore(dev, &ssi));
        EXPECT(sem_counter(dev, tl) == 9,
               "host signal advances foreign timeline payload");
        ::close(keep);
        vkDestroySemaphore(dev, tl, nullptr);
    }

    // Timeline semaphore OPAQUE_FD value propagation across imported handles.
    {
        VkSemaphore ta = make_sem(dev, true, VK_SEMAPHORE_TYPE_TIMELINE, 3);
        VkSemaphore tb = make_sem(dev, false, VK_SEMAPHORE_TYPE_TIMELINE, 0);
        VkSemaphore tc = make_sem(dev, true, VK_SEMAPHORE_TYPE_TIMELINE, 0);
        EXPECT(ta && tb && tc, "timeline semaphores created");
        EXPECT(sem_counter(dev, ta) == 3, "timeline ta initial 3");
        int tafd = get_sem_fd(dev, ta);
        int tafd2 = ::dup(tafd);
        int tafd3 = ::dup(tafd);
        EXPECT(tafd >= 0 && tafd2 >= 0 && tafd3 >= 0,
               "timeline fd export/dup");
        EXPECT(import_sem_fd(dev, tb, tafd2) == VK_SUCCESS,
               "import timeline opaque fd");
        EXPECT(import_sem_fd(dev, tc, tafd3) == VK_SUCCESS,
               "import same timeline payload into third semaphore");
        EXPECT(sem_counter(dev, tb) == 3 && sem_counter(dev, tc) == 3,
               "imported timeline semaphores observe exported value 3");
        VkSemaphoreSignalInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        si.semaphore = ta;
        si.value = 7;
        VK_CHECK(vkSignalSemaphore(dev, &si));
        EXPECT(sem_counter(dev, ta) == 7 && sem_counter(dev, tb) == 7 &&
                   sem_counter(dev, tc) == 7,
               "host signal through one handle updates all shared timelines");
        // Queue signal timeline via SimBackend CP FENCE path (if enabled).
        uint64_t sig_val = 9;
        VkTimelineSemaphoreSubmitInfo tsi{};
        tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &sig_val;
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub.pNext = &tsi;
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &ctx.cb;
        sub.signalSemaphoreCount = 1;
        sub.pSignalSemaphores = &ta;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &sub, VK_NULL_HANDLE));
        EXPECT(sem_counter(dev, ta) == 9 && sem_counter(dev, tb) == 9 &&
                   sem_counter(dev, tc) == 9,
               "queue timeline signal propagates through shared opaque fd");
        // Host signal on tb updates fd; wait on ta observes it.
        std::thread tsig([dev, tb] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            VkSemaphoreSignalInfo wake{};
            wake.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            wake.semaphore = tb;
            wake.value = 12;
            vkSignalSemaphore(dev, &wake);
        });
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &ta;
        uint64_t waitv = 12;
        wi.pValues = &waitv;
        VkResult wr = vkWaitSemaphores(dev, &wi, 2'000'000'000ull);
        tsig.join();
        EXPECT(wr == VK_SUCCESS && sem_counter(dev, ta) == 12,
               "shared timeline fd wakes vkWaitSemaphores from another handle");
        // Queue wait on imported timeline value uses shared fd state.
        VkTimelineSemaphoreSubmitInfo wtsi{};
        wtsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        wtsi.waitSemaphoreValueCount = 1;
        wtsi.pWaitSemaphoreValues = &waitv;
        VkSubmitInfo wsub{};
        wsub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        wsub.pNext = &wtsi;
        wsub.waitSemaphoreCount = 1;
        wsub.pWaitSemaphores = &tc;
        VkFence wf = make_fence(dev, false, false);
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &wsub, wf));
        EXPECT(vkGetFenceStatus(dev, wf) == VK_SUCCESS,
               "queue timeline wait succeeds at shared value 12");
        VK_CHECK(vkResetFences(dev, 1, &wf));
        waitv = 13;
        // Unreached timeline wait returns VK_TIMEOUT on finite host wait.
        wi.pSemaphores = &ta;
        EXPECT_RESULT(vkWaitSemaphores(dev, &wi, 20'000'000ull), VK_TIMEOUT,
                      "timeline wait timeout for unreached external value");
        vkDestroyFence(dev, wf, nullptr);
        ::close(tafd);
        vkDestroySemaphore(dev, tc, nullptr);
        vkDestroySemaphore(dev, tb, nullptr);
        vkDestroySemaphore(dev, ta, nullptr);
    }

    // Legacy vkCmdWaitEvents on a future event defers queue completion until
    // vkSetEvent (the pattern CTS uses to inspect unsignaled external payloads).
    {
        VkEvent ev = VK_NULL_HANDLE;
        VkEventCreateInfo eci{};
        eci.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
        VK_CHECK(vkCreateEvent(dev, &eci, nullptr, &ev));
        VkSemaphore ds = make_sem(dev, true);
        VkFence df = make_fence(dev, false, true);
        EXPECT(ds && df, "deferred wait event/semaphore/fence created");
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        vkCmdWaitEvents(ctx.cb, 1, &ev, VK_PIPELINE_STAGE_HOST_BIT,
                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, nullptr, 0,
                        nullptr, 0, nullptr);
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &ds;
        EXPECT_RESULT(vkQueueSubmit(ctx.queue, 1, &si, df), VK_SUCCESS,
                      "queue submit with future WaitEvents event accepted");
        EXPECT(vkGetFenceStatus(dev, df) == VK_NOT_READY,
               "deferred fence not signaled before event");
        int dsfd = get_sem_fd(dev, ds);
        EXPECT(dsfd >= 0 && !fd_readable(dsfd),
               "deferred semaphore not signaled before event");
        VK_CHECK(vkSetEvent(dev, ev));
        EXPECT(vkGetFenceStatus(dev, df) == VK_SUCCESS,
               "deferred fence signals when event is set");
        EXPECT(dsfd >= 0 && fd_readable(dsfd),
               "deferred semaphore signals when event is set");
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        if (dsfd >= 0) ::close(dsfd);
        vkDestroyFence(dev, df, nullptr);
        vkDestroySemaphore(dev, ds, nullptr);
        vkDestroyEvent(dev, ev, nullptr);
    }

    // An unreached timeline wait queues the submission until host signal; the
    // queued command buffer and signal chain complete without blocking submit.
    {
        VkSemaphore tw = make_sem(dev, false, VK_SEMAPHORE_TYPE_TIMELINE, 0);
        VkSemaphore ts = make_sem(dev, true, VK_SEMAPHORE_TYPE_TIMELINE, 0);
        VkFence tf = make_fence(dev, false, false);
        EXPECT(tw && ts && tf, "timeline pending test objects created");
        VK_CHECK(vkResetCommandBuffer(ctx.cb, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(ctx.cb, &bi));
        VK_CHECK(vkEndCommandBuffer(ctx.cb));
        uint64_t waitv = 5, sigv = 7;
        VkTimelineSemaphoreSubmitInfo tsi{};
        tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.waitSemaphoreValueCount = 1;
        tsi.pWaitSemaphoreValues = &waitv;
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &sigv;
        VkSubmitInfo sub{};
        sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub.pNext = &tsi;
        sub.waitSemaphoreCount = 1;
        sub.pWaitSemaphores = &tw;
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &ctx.cb;
        sub.signalSemaphoreCount = 1;
        sub.pSignalSemaphores = &ts;
        EXPECT_RESULT(vkQueueSubmit(ctx.queue, 1, &sub, tf), VK_SUCCESS,
                      "queue submit with unreached timeline wait queues "
                      "without blocking");
        EXPECT(vkGetFenceStatus(dev, tf) == VK_NOT_READY &&
                   sem_counter(dev, ts) == 0,
               "queued timeline submission has not completed yet");
        VkSemaphoreSignalInfo ssi{};
        ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        ssi.semaphore = tw;
        ssi.value = waitv;
        VK_CHECK(vkSignalSemaphore(dev, &ssi));
        EXPECT(vkGetFenceStatus(dev, tf) == VK_SUCCESS &&
                   sem_counter(dev, ts) == sigv,
               "host signal completes queued timeline submission and signal");
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
        vkDestroyFence(dev, tf, nullptr);
        vkDestroySemaphore(dev, ts, nullptr);
        vkDestroySemaphore(dev, tw, nullptr);
    }

    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "semaphore positive leaves no live ICD objects");
    std::printf("external sync semaphore positive PASS\n");
    return true;
}

bool test_negative() {
    Ctx ctx;
    if (!ctx.init(true)) return false;
    VkDevice dev = ctx.dev;
    VkExportFenceCreateInfo bogus_fence{};
    bogus_fence.sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO;
    bogus_fence.handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkExportSemaphoreCreateInfo bogus_sem{};
    bogus_sem.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    bogus_sem.handleTypes =
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

    // Create-export handle type and pNext negatives.
    {
        VkExportFenceCreateInfo eci{};
        eci.sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO;
        eci.handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fci.pNext = &eci;
        VkFence f = VK_NULL_HANDLE;
        EXPECT_ERROR(vkCreateFence(dev, &fci, nullptr, &f),
                     "fence export SYNC_FD rejected loudly");
        eci.handleTypes =
            VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT |
            VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
        EXPECT_ERROR(vkCreateFence(dev, &fci, nullptr, &f),
                     "fence export OPAQUE_FD|SYNC_FD rejected loudly");
        fci.pNext = nullptr;
        fci.flags = 0x40;
        EXPECT_ERROR(vkCreateFence(dev, &fci, nullptr, &f),
                     "unsupported fence flags rejected");
        fci.flags = 0;
        fci.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        EXPECT_ERROR(vkCreateFence(dev, &fci, nullptr, &f),
                     "bad fence create sType rejected");
        // Unknown pNext.
        VkExportSemaphoreCreateInfo amend{};
        amend.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fci.pNext = &amend;
        EXPECT_ERROR(vkCreateFence(dev, &fci, nullptr, &f),
                     "wrong pNext structure in fence create rejected");

        VkExportSemaphoreCreateInfo seci{};
        seci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
        seci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &seci;
        VkSemaphore s = VK_NULL_HANDLE;
        EXPECT_ERROR(vkCreateSemaphore(dev, &sci, nullptr, &s),
                     "semaphore export SYNC_FD rejected loudly");
        seci.handleTypes = static_cast<VkExternalSemaphoreHandleTypeFlags>(
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT | 0x200u);
        EXPECT_ERROR(vkCreateSemaphore(dev, &sci, nullptr, &s),
                     "semaphore export dma-buf/syncobj bit rejected loudly");
        sci.pNext = nullptr;
        sci.flags = 0x10;
        EXPECT_ERROR(vkCreateSemaphore(dev, &sci, nullptr, &s),
                     "unsupported semaphore create flags rejected");
        sci.flags = 0;
        sci.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        EXPECT_ERROR(vkCreateSemaphore(dev, &sci, nullptr, &s),
                     "bad semaphore create sType rejected");
        // Duplicate export create info.
        VkExportSemaphoreCreateInfo seci_dup{};
        seci_dup.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
        seci_dup.handleTypes =
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        seci.pNext = &seci_dup;
        seci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &seci;
        EXPECT_ERROR(vkCreateSemaphore(dev, &sci, nullptr, &s),
                     "duplicate export semaphore create info rejected");
    }

    // Non-exportable objects cannot export; unsupported handle types reject.
    {
        VkFence plain = make_fence(dev, false, false);
        VkFenceGetFdInfoKHR gi{};
        gi.sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR;
        gi.fence = plain;
        gi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        int fd = -1;
        EXPECT_ERROR(vkGetFenceFdKHR(dev, &gi, &fd),
                     "non-exportable fence get fd rejected");
        VkFence exp = make_fence(dev, false, true);
        gi.fence = exp;
        gi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
        EXPECT_ERROR(vkGetFenceFdKHR(dev, &gi, &fd),
                     "fence get SYNC_FD rejected");
        gi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        EXPECT_ERROR(vkGetFenceFdKHR(dev, &gi, &fd),
                     "fence get WIN32 rejected");
        gi.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        gi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        EXPECT_ERROR(vkGetFenceFdKHR(dev, &gi, &fd),
                     "fence get bad sType rejected");
        gi.sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR;
        gi.pNext = &bogus_fence;
        EXPECT_ERROR(vkGetFenceFdKHR(dev, &gi, &fd),
                     "fence get non-null pNext rejected");
        gi.pNext = nullptr;
        EXPECT_ERROR(vkGetFenceFdKHR(dev, &gi, nullptr),
                     "fence get null pFd rejected");
        gi.fence = VK_NULL_HANDLE;
        EXPECT_ERROR(vkGetFenceFdKHR(dev, &gi, &fd),
                     "fence get null fence rejected");

        VkSemaphore plain_s = make_sem(dev, false);
        VkSemaphoreGetFdInfoKHR sgi{};
        sgi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
        sgi.semaphore = plain_s;
        sgi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        EXPECT_ERROR(vkGetSemaphoreFdKHR(dev, &sgi, &fd),
                     "non-exportable semaphore get fd rejected");
        VkSemaphore exp_s = make_sem(dev, true);
        sgi.semaphore = exp_s;
        sgi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        EXPECT_ERROR(vkGetSemaphoreFdKHR(dev, &sgi, &fd),
                     "semaphore get SYNC_FD rejected");
        sgi.handleType = static_cast<VkExternalSemaphoreHandleTypeFlagBits>(
            0x200);
        EXPECT_ERROR(vkGetSemaphoreFdKHR(dev, &sgi, &fd),
                     "semaphore get dma-buf/syncobj rejected");
        sgi.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        sgi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        EXPECT_ERROR(vkGetSemaphoreFdKHR(dev, &sgi, &fd),
                     "semaphore get bad sType rejected");
        sgi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
        sgi.pNext = &bogus_sem;
        EXPECT_ERROR(vkGetSemaphoreFdKHR(dev, &sgi, &fd),
                     "semaphore get non-null pNext rejected");
        sgi.pNext = nullptr;
        EXPECT_ERROR(vkGetSemaphoreFdKHR(dev, &sgi, nullptr),
                     "semaphore get null pFd rejected");
        vkDestroyFence(dev, plain, nullptr);
        vkDestroyFence(dev, exp, nullptr);
        vkDestroySemaphore(dev, plain_s, nullptr);
        vkDestroySemaphore(dev, exp_s, nullptr);
    }

    // Import negative matrix: flags, sType/pNext, unsupported types, bad fd,
    // duplicate ownership, cross-kind fd, destroyed handles.
    {
        VkFence f = make_fence(dev, false, false);
        VkImportFenceFdInfoKHR ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR;
        ii.fence = f;
        ii.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        int e = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        ii.fd = e;
        ii.flags = 0x2;
        EXPECT_ERROR(vkImportFenceFdKHR(dev, &ii),
                     "fence import unknown flags rejected");
        ii.flags = 0;
        ii.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        EXPECT_ERROR(vkImportFenceFdKHR(dev, &ii),
                     "fence import bad sType rejected");
        ii.sType = VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR;
        ii.pNext = &bogus_fence;
        EXPECT_ERROR(vkImportFenceFdKHR(dev, &ii),
                     "fence import pNext rejected");
        ii.pNext = nullptr;
        ii.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
        EXPECT_ERROR(vkImportFenceFdKHR(dev, &ii),
                     "fence import SYNC_FD rejected");
        ii.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        ii.fd = -1;
        EXPECT_ERROR(vkImportFenceFdKHR(dev, &ii),
                     "fence import -1 fd rejected");
        ii.fd = 99999;
        EXPECT_ERROR(vkImportFenceFdKHR(dev, &ii),
                     "fence import closed fd rejected");
        ii.fd = e;
        ii.fence = VK_NULL_HANDLE;
        EXPECT_ERROR(vkImportFenceFdKHR(dev, &ii),
                     "fence import null fence rejected");
        ii.fence = f;
        EXPECT_RESULT(vkImportFenceFdKHR(dev, &ii), VK_SUCCESS,
                      "fence import first ownership succeeds");
        // Same fd number is already owned by Vulkan: reject re-import.
        EXPECT_ERROR(vkImportFenceFdKHR(dev, &ii),
                     "duplicate ownership import rejected");
        // Cross-kind: semaphore fd into fence.
        VkSemaphore s = make_sem(dev, true);
        int semfd = get_sem_fd(dev, s);
        ii.fd = semfd;
        EXPECT_ERROR(vkImportFenceFdKHR(dev, &ii),
                     "semaphore fd imported into fence rejected");
        ::close(semfd);
        vkDestroySemaphore(dev, s, nullptr);
        // Temporary re-import on an already-temporary fence is allowed for a
        // fresh fd; the first temp payload was replaced.
        int e2 = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        ii.fd = e2;
        ii.flags = VK_FENCE_IMPORT_TEMPORARY_BIT;
        // f currently has permanent imported payload; replace temp.
        EXPECT_RESULT(vkImportFenceFdKHR(dev, &ii), VK_SUCCESS,
                      "import temporary fence fd succeeds");
        int e3 = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        ii.fd = e3;
        EXPECT_RESULT(vkImportFenceFdKHR(dev, &ii), VK_SUCCESS,
                      "subsequent temporary import replaces temp fd");
        vkDestroyFence(dev, f, nullptr);

        VkSemaphore sem_s = make_sem(dev, false);
        VkImportSemaphoreFdInfoKHR si{};
        si.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
        si.semaphore = sem_s;
        si.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        int se = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        si.fd = se;
        si.flags = 0x8;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "semaphore import unknown flags rejected");
        si.flags = 0;
        si.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "semaphore import bad sType rejected");
        si.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
        si.pNext = &bogus_sem;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "semaphore import pNext rejected");
        si.pNext = nullptr;
        si.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "semaphore import SYNC_FD rejected");
        si.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        si.fd = -1;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "semaphore import -1 fd rejected");
        si.fd = 99999;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "semaphore import closed fd rejected");
        si.semaphore = VK_NULL_HANDLE;
        si.fd = se;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "semaphore import null semaphore rejected");
        si.semaphore = sem_s;
        // Cross-kind: fence fd into semaphore.
        VkFence ff = make_fence(dev, false, true);
        int ffd = get_fence_fd(dev, ff);
        si.fd = ffd;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "fence fd imported into semaphore rejected");
        ::close(ffd);
        vkDestroyFence(dev, ff, nullptr);
        // Duplicate ownership.
        si.fd = se;
        EXPECT_RESULT(vkImportSemaphoreFdKHR(dev, &si), VK_SUCCESS,
                      "semaphore import first ownership succeeds");
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "semaphore duplicate import rejected");
        vkDestroySemaphore(dev, sem_s, nullptr);

        // Timeline restrictions: temporary import rejected, cross-type import
        // rejected, huge value export rejected loudly.
        VkSemaphore tl = make_sem(dev, true, VK_SEMAPHORE_TYPE_TIMELINE, 0);
        int te = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        si.semaphore = tl;
        si.fd = te;
        si.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "temporary semantic import of timeline rejected");
        si.flags = 0;
        VkSemaphore bin = make_sem(dev, true);
        int bfd = get_sem_fd(dev, bin);
        int bfd2 = ::dup(bfd);
        si.semaphore = tl;
        si.fd = bfd2;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "binary semaphore fd imported into timeline rejected");
        ::close(bfd2);
        VkSemaphore t2 = make_sem(dev, false, VK_SEMAPHORE_TYPE_TIMELINE, 0);
        VkSemaphoreSignalInfo ssi{};
        ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        ssi.semaphore = tl;
        ssi.value = UINT64_MAX;
        // Host signal can reach UINT64_MAX in core, then export cannot encode.
        VK_CHECK(vkSignalSemaphore(dev, &ssi));
        VkSemaphoreGetFdInfoKHR tgi{};
        tgi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
        tgi.semaphore = tl;
        tgi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        int tfd = -1;
        EXPECT_ERROR(vkGetSemaphoreFdKHR(dev, &tgi, &tfd),
                     "UINT64_MAX timeline export rejected loudly");
        si.semaphore = t2;
        int tfd2 = ::dup(bfd);
        si.fd = tfd2;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "binary fd into timeline t2 rejected");
        ::close(tfd2);
        ::close(te);
        ::close(bfd);
        vkDestroySemaphore(dev, tl, nullptr);
        vkDestroySemaphore(dev, t2, nullptr);
        vkDestroySemaphore(dev, bin, nullptr);
    }

    // Cross-kind metadata survives destruction of the exporting Vulkan object
    // while the application-owned OPAQUE_FD remains open; rejected imports do
    // not consume fd ownership.
    {
        VkFence f = make_fence(dev, true, true);
        int fd = get_fence_fd(dev, f);
        vkDestroyFence(dev, f, nullptr);
        EXPECT(fd >= 0 && fd_readable(fd),
               "exported fence fd valid after source destroy");
        VkSemaphore s = make_sem(dev, false);
        VkImportSemaphoreFdInfoKHR si{};
        si.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
        si.semaphore = s;
        si.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        si.fd = fd;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "fence fd after source destroy rejected by semaphore");
        EXPECT(fcntl(fd, F_GETFD) >= 0,
               "rejected cross-kind import preserves fd ownership");
        VkFence f2 = make_fence(dev, false, false);
        EXPECT_RESULT(import_fence_fd(dev, f2, fd), VK_SUCCESS,
                      "surviving fence fd imports into new fence");
        fd = -1;
        vkDestroyFence(dev, f2, nullptr);
        vkDestroySemaphore(dev, s, nullptr);

        VkSemaphore tl = make_sem(dev, true, VK_SEMAPHORE_TYPE_TIMELINE, 0);
        int tfd = get_sem_fd(dev, tl);
        vkDestroySemaphore(dev, tl, nullptr);
        VkSemaphore bin = make_sem(dev, false);
        si.semaphore = bin;
        si.fd = tfd;
        EXPECT_ERROR(vkImportSemaphoreFdKHR(dev, &si),
                     "timeline fd after source destroy rejected by binary");
        EXPECT(fcntl(tfd, F_GETFD) >= 0,
               "rejected timeline-to-binary import preserves fd ownership");
        VkSemaphore tl2 = make_sem(dev, false, VK_SEMAPHORE_TYPE_TIMELINE, 0);
        EXPECT_RESULT(import_sem_fd(dev, tl2, tfd), VK_SUCCESS,
                      "surviving timeline fd imports into new timeline");
        tfd = -1;
        vkDestroySemaphore(dev, tl2, nullptr);
        vkDestroySemaphore(dev, bin, nullptr);
    }

    // Destroyed handles and invalid device/API object validation.
    {
        VkFence f = make_fence(dev, true, true);
        int fd = get_fence_fd(dev, f);
        EXPECT(fd >= 0, "exported fence before destroy");
        vkDestroyFence(dev, f, nullptr);
        VkFenceGetFdInfoKHR gi{};
        gi.sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR;
        gi.fence = f;
        gi.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        int badfd = -1;
        EXPECT_ERROR(vkGetFenceFdKHR(dev, &gi, &badfd),
                     "destroyed fence handle rejected");
        EXPECT(fd_readable(fd),
               "exported fd remains valid after fence destroy");
        ::close(fd);

        VkSemaphore s = make_sem(dev, true);
        int sfd = get_sem_fd(dev, s);
        vkDestroySemaphore(dev, s, nullptr);
        VkSemaphoreGetFdInfoKHR sgi{};
        sgi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
        sgi.semaphore = s;
        sgi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        EXPECT_ERROR(vkGetSemaphoreFdKHR(dev, &sgi, &badfd),
                     "destroyed semaphore handle rejected");
        if (sfd >= 0) ::close(sfd);
    }

    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "negative matrix leaves no live ICD objects");
    std::printf("external sync negative matrix PASS\n");
    return true;
}

int run_positive() {
    bool ok = test_fence_positive();
    ok = test_semaphore_positive() && ok;
    if (!ok) return 1;
    std::printf("external sync positive PASS\n");
    if (const char* path = std::getenv("AURORA_EXTERNAL_SYNC_DUMP")) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            std::fprintf(stderr, "FAIL: cannot write dump %s\n", path);
            return 1;
        }
        out.write(reinterpret_cast<const char*>(g_dump.data()),
                  static_cast<std::streamsize>(g_dump.size() * 4));
        if (!out) {
            std::fprintf(stderr, "FAIL: short dump write %s\n", path);
            return 1;
        }
    }
    return 0;
}

int run_negative() {
    bool ok = test_contract_and_gating();
    ok = test_negative() && ok;
    if (!ok) return 1;
    std::printf("external sync negative PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (argc > 2) {
        std::fprintf(stderr, "usage: %s [positive|negative|all]\n", argv[0]);
        return 2;
    }
    int rc = 0;
    if (mode == "positive" || mode == "all") rc |= run_positive();
    if (mode == "negative" || mode == "all") rc |= run_negative();
    if (mode != "positive" && mode != "negative" && mode != "all") {
        std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
        return 2;
    }
    if (g_failures) {
        std::fprintf(stderr, "test_external_sync: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    if (rc == 0) std::printf("test_external_sync: PASS (%s)\n", mode.c_str());
    return rc;
}
