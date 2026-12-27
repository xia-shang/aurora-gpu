// Vulkan 1.3 synchronization2 command breadth tests (direct ICD link).
//
// Positive coverage exercises vkCmdWriteTimestamp2/KHR on the real backend
// timestamp path (host steady clock on RefBackend, CP TIMESTAMP on SimBackend),
// vkCmdPipelineBarrier2/KHR with VkMemoryBarrier2/VkBufferMemoryBarrier2/
// VkImageMemoryBarrier2, vkCmdSetEvent2/WaitEvents2/ResetEvent2 (+KHR aliases)
// and legacy vkCmdSetEvent/WaitEvents/ResetEvent validation and ordering.
//
// Negative coverage checks feature gating, sType/pNext/duplicate/dependency
// flag/stage/access mask validation, buffer/image barrier ranges, timestamp
// query reuse, and truthful execution-time rejection of event waits whose
// signaling source/scope cannot satisfy the recorded dependency.
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <chrono>
#include <vector>

#include <unistd.h>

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

template <typename Fn>
std::string capture_stderr(Fn&& fn) {
    std::fflush(stderr);
    int fds[2];
    if (pipe(fds) != 0) {
        fn();
        return {};
    }
    const int saved = dup(fileno(stderr));
    dup2(fds[1], fileno(stderr));
    close(fds[1]);
    fn();
    std::fflush(stderr);
    dup2(saved, fileno(stderr));
    close(saved);
    std::string out;
    char buf[256];
    ssize_t n = 0;
    while ((n = read(fds[0], buf, sizeof buf)) > 0)
        out.append(buf, static_cast<size_t>(n));
    close(fds[0]);
    return out;
}

#define EXPECT_REJECT(fn, msg)                                              \
    do {                                                                    \
        std::string _err = capture_stderr([&] { fn; });                     \
        EXPECT(!_err.empty(), msg);                                         \
        if (_err.empty()) std::fprintf(stderr, "  no error for: %s\n", msg);\
    } while (0)

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool sim = false;
    std::string device_name;

    bool init(bool sync2 = true, bool enable_ext = true) {
        const char* backend = std::getenv("AURORA_VK_BACKEND");
        sim = backend && std::strcmp(backend, "sim") == 0;
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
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
        device_name = props.deviceName;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceSynchronization2Features s2{};
        s2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
        s2.synchronization2 = sync2 ? VK_TRUE : VK_FALSE;
        const char* ext = VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (enable_ext) {
            dci.enabledExtensionCount = 1;
            dci.ppEnabledExtensionNames = &ext;
        }
        if (sync2) dci.pNext = &s2;
        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS)
            return false;
        vkGetDeviceQueue(device, 0, 0, &queue);
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = 0;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(device, &pci, nullptr, &pool) != VK_SUCCESS)
            return false;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        return vkAllocateCommandBuffers(device, &ai, &cb) == VK_SUCCESS;
    }

    bool begin() {
        if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        return vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS;
    }

    bool submit(VkCommandBuffer target = VK_NULL_HANDLE,
                bool use_submit2 = false) {
        if (!target) target = cb;
        if (vkEndCommandBuffer(target) != VK_SUCCESS) return false;
        if (use_submit2) {
            VkCommandBufferSubmitInfo cbi{};
            cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            cbi.commandBuffer = target;
            VkSubmitInfo2 si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
            si.commandBufferInfoCount = 1;
            si.pCommandBufferInfos = &cbi;
            if (vkQueueSubmit2(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
                return false;
        } else {
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &target;
            if (vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
                return false;
        }
        return vkQueueWaitIdle(queue) == VK_SUCCESS;
    }

    void destroy() {
        if (device && pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
        pool = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
    }
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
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
    if (vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                    &out->mapped) != VK_SUCCESS)
        return false;
    out->size = size;
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    uint8_t* mapped = nullptr;
};

bool make_image(Ctx& ctx, uint32_t w, uint32_t h, VkFormat fmt,
                VkImageUsageFlags usage, Image* out) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = fmt;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(ctx.device, &ii, nullptr, &out->image) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory) !=
        VK_SUCCESS)
        return false;
    if (vkBindImageMemory(ctx.device, out->image, out->memory, 0) !=
        VK_SUCCESS)
        return false;
    void* mapped = nullptr;
    if (vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0, &mapped) !=
        VK_SUCCESS)
        return false;
    out->mapped = static_cast<uint8_t*>(mapped);
    out->size = w * h * 4;
    return true;
}

void destroy_image(Ctx& ctx, Image* im) {
    if (im->mapped) vkUnmapMemory(ctx.device, im->memory);
    if (im->image) vkDestroyImage(ctx.device, im->image, nullptr);
    if (im->memory) vkFreeMemory(ctx.device, im->memory, nullptr);
    *im = Image{};
}

VkQueryPool make_query_pool(Ctx& ctx, VkQueryType type, uint32_t count) {
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = type;
    qci.queryCount = count;
    VkQueryPool pool = VK_NULL_HANDLE;
    if (vkCreateQueryPool(ctx.device, &qci, nullptr, &pool) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return pool;
}

VkEvent make_event(Ctx& ctx, bool device_only) {
    VkEventCreateInfo eci{};
    eci.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
    if (device_only) eci.flags = VK_EVENT_CREATE_DEVICE_ONLY_BIT;
    VkEvent ev = VK_NULL_HANDLE;
    if (vkCreateEvent(ctx.device, &eci, nullptr, &ev) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return ev;
}

struct QueryResult64 {
    uint64_t value = 0;
    uint32_t available = 0;
    uint32_t pad = 0;
};

QueryResult64 read_query64(Ctx& ctx, VkQueryPool pool, uint32_t index) {
    QueryResult64 r{};
    VkResult res = vkGetQueryPoolResults(
        ctx.device, pool, index, 1, sizeof r, &r, sizeof r,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    EXPECT(res == (r.available ? VK_SUCCESS : VK_NOT_READY),
           "query availability result matches spec");
    return r;
}

VkMemoryBarrier2 memory_barrier2(VkPipelineStageFlags2 src_stage,
                                 VkAccessFlags2 src_access,
                                 VkPipelineStageFlags2 dst_stage,
                                 VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = src_stage;
    mb.srcAccessMask = src_access;
    mb.dstStageMask = dst_stage;
    mb.dstAccessMask = dst_access;
    return mb;
}

VkBufferMemoryBarrier2 buffer_barrier2(VkBuffer buffer,
                                       VkPipelineStageFlags2 src_stage,
                                       VkAccessFlags2 src_access,
                                       VkPipelineStageFlags2 dst_stage,
                                       VkAccessFlags2 dst_access,
                                       VkDeviceSize offset = 0,
                                       VkDeviceSize size = VK_WHOLE_SIZE) {
    VkBufferMemoryBarrier2 bb{};
    bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    bb.srcStageMask = src_stage;
    bb.srcAccessMask = src_access;
    bb.dstStageMask = dst_stage;
    bb.dstAccessMask = dst_access;
    bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.buffer = buffer;
    bb.offset = offset;
    bb.size = size;
    return bb;
}

VkImageMemoryBarrier2 image_barrier2(VkImage image, VkImageLayout old_layout,
                                     VkImageLayout new_layout,
                                     VkPipelineStageFlags2 src_stage,
                                     VkAccessFlags2 src_access,
                                     VkPipelineStageFlags2 dst_stage,
                                     VkAccessFlags2 dst_access) {
    VkImageMemoryBarrier2 ib{};
    ib.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    ib.srcStageMask = src_stage;
    ib.srcAccessMask = src_access;
    ib.dstStageMask = dst_stage;
    ib.dstAccessMask = dst_access;
    ib.oldLayout = old_layout;
    ib.newLayout = new_layout;
    ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = image;
    ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return ib;
}

struct ComputeScene {
    static constexpr uint32_t kElements = 64;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    Buffer a, b, c;

    bool create(Ctx& ctx) {
        VkDescriptorSetLayoutBinding binds[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo sli{};
        sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        sli.bindingCount = 3;
        sli.pBindings = binds;
        if (vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                        &set_layout) != VK_SUCCESS)
            return false;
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
        if (vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout) !=
            VK_SUCCESS)
            return false;
        VkDescriptorPoolSize ps{};
        ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ps.descriptorCount = 3;
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = 1;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        if (vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &desc_pool) !=
            VK_SUCCESS)
            return false;
        VkDescriptorSetAllocateInfo dai{};
        dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool = desc_pool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &set_layout;
        if (vkAllocateDescriptorSets(ctx.device, &dai, &set) != VK_SUCCESS)
            return false;
        const VkDeviceSize bytes = kElements * sizeof(float);
        if (!make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &a) ||
            !make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b) ||
            !make_buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &c))
            return false;
        float* fa = static_cast<float*>(a.mapped);
        float* fb = static_cast<float*>(b.mapped);
        float* fc = static_cast<float*>(c.mapped);
        for (uint32_t i = 0; i < kElements; ++i) {
            fa[i] = static_cast<float>(i);
            fb[i] = 1.0f;
            fc[i] = 0.0f;
        }
        VkDescriptorBufferInfo info[3] = {
            {a.buffer, 0, VK_WHOLE_SIZE},
            {b.buffer, 0, VK_WHOLE_SIZE},
            {c.buffer, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet writes[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(ctx.device, 3, writes, 0, nullptr);

        std::ifstream f(std::string(AURORA_SPV_DIR) + "/vecadd.spv",
                        std::ios::binary);
        std::vector<uint8_t> spv((std::istreambuf_iterator<char>(f)),
                                 std::istreambuf_iterator<char>());
        if (spv.empty()) return false;
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        VkShaderModule module = VK_NULL_HANDLE;
        if (vkCreateShaderModule(ctx.device, &smi, nullptr, &module) !=
            VK_SUCCESS)
            return false;
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = module;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        const VkResult r = vkCreateComputePipelines(
            ctx.device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipeline);
        vkDestroyShaderModule(ctx.device, module, nullptr);
        return r == VK_SUCCESS;
    }

    void destroy(Ctx& ctx) {
        if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
        if (desc_pool)
            vkDestroyDescriptorPool(ctx.device, desc_pool, nullptr);
        if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        if (set_layout)
            vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
        destroy_buffer(ctx, &a);
        destroy_buffer(ctx, &b);
        destroy_buffer(ctx, &c);
        *this = ComputeScene{};
    }
};

struct Pc {
    uint32_t n;
    float scale;
};

bool check_computed(const ComputeScene& scene) {
    const float* fc = static_cast<const float*>(scene.c.mapped);
    for (uint32_t i = 0; i < ComputeScene::kElements; ++i) {
        const float want = 2.0f * static_cast<float>(i) + 1.0f;
        if (fc[i] != want) return false;
    }
    return true;
}

struct FakePNext {
    VkStructureType sType;
    const void* pNext;
    uint64_t payload;
};

bool run_positive() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "FAIL: synchronization2 device init\n");
        return false;
    }
    std::printf("synchronization2 backend: %s\n", ctx.device_name.c_str());

    const char* proc_names[] = {
        "vkCmdPipelineBarrier2", "vkCmdPipelineBarrier2KHR",
        "vkCmdSetEvent2", "vkCmdSetEvent2KHR",
        "vkCmdResetEvent2", "vkCmdResetEvent2KHR",
        "vkCmdWaitEvents2", "vkCmdWaitEvents2KHR",
        "vkCmdWriteTimestamp2", "vkCmdWriteTimestamp2KHR",
        "vkQueueSubmit2", "vkQueueSubmit2KHR",
    };
    for (const char* name : proc_names)
        EXPECT(vkGetDeviceProcAddr(ctx.device, name) != nullptr,
               (std::string("entry point resolves: ") + name).c_str());

    ComputeScene scene;
    EXPECT(scene.create(ctx), "vecadd compute scene created");
    VkQueryPool ts_pool = make_query_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 4);
    EXPECT(ts_pool != VK_NULL_HANDLE, "timestamp query pool created");
    VkEvent dev_ev = make_event(ctx, true);
    VkEvent reg_ev = make_event(ctx, false);
    EXPECT(dev_ev != VK_NULL_HANDLE, "device-only event created");
    EXPECT(reg_ev != VK_NULL_HANDLE, "regular event created");

    // ---- timestamp2 + compute dispatch + SetEvent2/WaitEvents2 ordering --
    VkMemoryBarrier2 event_mb = memory_barrier2(
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    VkDependencyInfo event_dep{};
    event_dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    event_dep.memoryBarrierCount = 1;
    event_dep.pMemoryBarriers = &event_mb;

    bool ok = ctx.begin();
    vkCmdResetQueryPool(ctx.cb, ts_pool, 0, 4);
    vkCmdWriteTimestamp2(ctx.cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                         ts_pool, 0);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, scene.pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                            scene.layout, 0, 1, &scene.set, 0, nullptr);
    Pc pc{ComputeScene::kElements, 2.0f};
    vkCmdPushConstants(ctx.cb, scene.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof pc, &pc);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    vkCmdSetEvent2(ctx.cb, dev_ev, &event_dep);
    vkCmdWaitEvents2KHR(ctx.cb, 1, &dev_ev, &event_dep);
    vkCmdWriteTimestamp2KHR(ctx.cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            ts_pool, 1);
    vkCmdWriteTimestamp2(ctx.cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                         ts_pool, 2);
    vkCmdResetEvent2KHR(ctx.cb, dev_ev, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
    ok = ok && ctx.submit();
    EXPECT(ok, "timestamp2/compute/event2 command buffer submitted");
    const bool computed_ok = check_computed(scene);
    EXPECT(computed_ok, "dispatch between sync2 commands computed exact output");

    QueryResult64 t0 = read_query64(ctx, ts_pool, 0);
    QueryResult64 t1 = read_query64(ctx, ts_pool, 1);
    QueryResult64 t2 = read_query64(ctx, ts_pool, 2);
    const bool ts_avail = t0.available == 1 && t1.available == 1 &&
                          t2.available == 1;
    const bool ts_order = ts_avail && t0.value != 0 && t0.value <= t1.value &&
                          t1.value <= t2.value;
    EXPECT(ts_avail, "all timestamp2 queries are available after submit");
    EXPECT(ts_order, "timestamp2 values are non-zero and ordered");

    // A later timestamp after reset is strictly newer than the first one.
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    ok = ctx.begin();
    vkCmdResetQueryPool(ctx.cb, ts_pool, 0, 4);
    vkCmdWriteTimestamp2(ctx.cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, ts_pool,
                         0);
    ok = ok && ctx.submit();
    EXPECT(ok, "second timestamp2 submission succeeded");
    QueryResult64 tnew = read_query64(ctx, ts_pool, 0);
    const bool ts_monotonic = tnew.available == 1 && tnew.value > t0.value;
    EXPECT(ts_monotonic,
           "timestamp2 after reset is strictly newer across submissions");
    EXPECT(read_query64(ctx, ts_pool, 1).available == 0,
           "query reset+write leaves other queries unavailable");

    // ---- legacy SetEvent/WaitEvents and ResetEvent2 ----------------------
    VkMemoryBarrier legacy_mb{};
    legacy_mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    legacy_mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    legacy_mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    ok = ctx.begin();
    vkCmdSetEvent(ctx.cb, reg_ev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdWaitEvents(ctx.cb, 1, &reg_ev,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, 1, &legacy_mb, 0,
                    nullptr, 0, nullptr);
    ok = ok && ctx.submit();
    EXPECT(ok, "legacy SetEvent/WaitEvents command buffer submitted");
    const bool legacy_set_ok =
        vkGetEventStatus(ctx.device, reg_ev) == VK_EVENT_SET;
    EXPECT(legacy_set_ok, "legacy SetEvent/WaitEvents leaves event set");

    ok = ctx.begin();
    vkCmdResetEvent2KHR(ctx.cb, reg_ev, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
    ok = ok && ctx.submit();
    EXPECT(ok, "ResetEvent2KHR command buffer submitted");
    const bool reset_ok =
        vkGetEventStatus(ctx.device, reg_ev) == VK_EVENT_RESET;
    EXPECT(reset_ok, "ResetEvent2KHR leaves event reset");

    // Host-set regular event can be waited by WaitEvents2 with a host-only
    // first synchronization scope, and by legacy WaitEvents with HOST stage.
    bool host_wait_ok = false;
    VK_CHECK(vkSetEvent(ctx.device, reg_ev));
    VkMemoryBarrier2 host_mb = memory_barrier2(
        VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkDependencyInfo host_dep{};
    host_dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    host_dep.memoryBarrierCount = 1;
    host_dep.pMemoryBarriers = &host_mb;
    ok = ctx.begin();
    vkCmdWaitEvents2(ctx.cb, 1, &reg_ev, &host_dep);
    ok = ok && ctx.submit();
    EXPECT(ok, "WaitEvents2 on host-set event with host scope submitted");
    host_wait_ok = ok && vkGetEventStatus(ctx.device, reg_ev) == VK_EVENT_SET;
    ok = ctx.begin();
    vkCmdWaitEvents(ctx.cb, 1, &reg_ev, VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, 0, nullptr, 0, nullptr, 0,
                    nullptr);
    ok = ok && ctx.submit();
    EXPECT(ok, "legacy WaitEvents on host-set event submitted");
    host_wait_ok = host_wait_ok && ok;
    VK_CHECK(vkResetEvent(ctx.device, reg_ev));

    // ---- memory/buffer/image barriers with sync2 masks + data ordering ---
    Buffer src{}, out{};
    Image img{};
    const VkImageUsageFlags img_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                        VK_IMAGE_USAGE_SAMPLED_BIT;
    bool barrier_ok =
        make_buffer(ctx, 64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &src) &&
        make_buffer(ctx, 64, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &out) &&
        make_image(ctx, 4, 4, VK_FORMAT_R8G8B8A8_UNORM, img_usage, &img);
    EXPECT(barrier_ok, "barrier test buffer/image resources created");
    if (barrier_ok) {
        uint8_t* sp = static_cast<uint8_t*>(src.mapped);
        for (uint32_t i = 0; i < 64; ++i)
            sp[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        std::memset(out.mapped, 0xCC, 64);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {4, 4, 1};

        // Host writes -> transfer read/write scopes, then an image layout
        // transition.  BY_REGION is accepted for a command-buffer barrier.
        VkMemoryBarrier2 mb_host = memory_barrier2(
            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferMemoryBarrier2 bb_host = buffer_barrier2(
            src.buffer, VK_PIPELINE_STAGE_2_HOST_BIT,
            VK_ACCESS_2_HOST_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
        VkImageMemoryBarrier2 ib_in = image_barrier2(
            img.image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkDependencyInfo dep1{};
        dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep1.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
        dep1.memoryBarrierCount = 1;
        dep1.pMemoryBarriers = &mb_host;
        dep1.bufferMemoryBarrierCount = 1;
        dep1.pBufferMemoryBarriers = &bb_host;
        dep1.imageMemoryBarrierCount = 1;
        dep1.pImageMemoryBarriers = &ib_in;

        // Transfer write -> sampled read + image layout transition, with a
        // buffer barrier on the readback buffer (WAW ordering).
        VkMemoryBarrier2 mb_x = memory_barrier2(
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        VkBufferMemoryBarrier2 bb_out = buffer_barrier2(
            out.buffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkImageMemoryBarrier2 ib_out = image_barrier2(
            img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        VkDependencyInfo dep2{};
        dep2.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep2.memoryBarrierCount = 1;
        dep2.pMemoryBarriers = &mb_x;
        dep2.bufferMemoryBarrierCount = 1;
        dep2.pBufferMemoryBarriers = &bb_out;
        dep2.imageMemoryBarrierCount = 1;
        dep2.pImageMemoryBarriers = &ib_out;

        ok = ctx.begin();
        vkCmdPipelineBarrier2(ctx.cb, &dep1);
        vkCmdCopyBufferToImage(ctx.cb, src.buffer, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                               &region);
        vkCmdPipelineBarrier2KHR(ctx.cb, &dep2);
        vkCmdCopyImageToBuffer(ctx.cb, img.image, VK_IMAGE_LAYOUT_GENERAL,
                               out.buffer, 1, &region);
        ok = ok && ctx.submit();
        EXPECT(ok, "barrier2 copy roundtrip command buffer submitted");
        const bool copy_exact =
            std::memcmp(src.mapped, out.mapped, 64) == 0;
        EXPECT(copy_exact,
               "memory/buffer/image sync2 barriers preserve ordered copy data");
        barrier_ok = barrier_ok && copy_exact;
    }

    std::vector<uint8_t> dump;
    if (scene.c.mapped) {
        const uint8_t* p = static_cast<const uint8_t*>(scene.c.mapped);
        dump.insert(dump.end(), p, p + 256);
    }
    if (out.mapped) {
        const uint8_t* p = static_cast<const uint8_t*>(out.mapped);
        dump.insert(dump.end(), p, p + 64);
    }
    uint8_t meta[16] = {};
    meta[0] = computed_ok ? 1 : 0;
    meta[1] = ts_order ? 1 : 0;
    meta[2] = ts_monotonic ? 1 : 0;
    meta[3] = legacy_set_ok ? 1 : 0;
    meta[4] = reset_ok ? 1 : 0;
    meta[5] = host_wait_ok ? 1 : 0;
    meta[6] = barrier_ok ? 1 : 0;
    dump.insert(dump.end(), meta, meta + sizeof meta);
    EXPECT(dump.size() == 336, "positive synchronization2 dump is 336 bytes");

    const char* out_path = std::getenv("AURORA_VK_SYNC2_OUT");
    if (out_path && *out_path) {
        std::ofstream f(out_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(dump.data()),
                static_cast<std::streamsize>(dump.size()));
        EXPECT(static_cast<bool>(f), "wrote synchronization2 dump");
    }

    if (img.image) destroy_image(ctx, &img);
    destroy_buffer(ctx, &src);
    destroy_buffer(ctx, &out);
    scene.destroy(ctx);
    if (ts_pool) vkDestroyQueryPool(ctx.device, ts_pool, nullptr);
    if (dev_ev) vkDestroyEvent(ctx.device, dev_ev, nullptr);
    if (reg_ev) vkDestroyEvent(ctx.device, reg_ev, nullptr);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "no leaked ICD objects");
    if (g_failures) return false;
    std::printf("test_synchronization2: PASS%s (dump %zu bytes)\n",
                ctx.sim ? " (RTL backend)" : "", dump.size());
    return true;
}

bool run_negative() {
    // ---- feature gating on a device without synchronization2 enabled ----
    {
        Ctx ctx;
        EXPECT(ctx.init(false, false), "device without synchronization2 created");
        if (ctx.device) {
            VkEvent ev = make_event(ctx, false);
            VkQueryPool qp = make_query_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 2);
            VkMemoryBarrier2 mb = memory_barrier2(
                VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT);
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            bool ok = ctx.begin();
            EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                          "feature-gated vkCmdPipelineBarrier2 rejected");
            EXPECT_REJECT(vkCmdPipelineBarrier2KHR(ctx.cb, &dep),
                          "feature-gated vkCmdPipelineBarrier2KHR rejected");
            EXPECT_REJECT(
                vkCmdWriteTimestamp2(ctx.cb,
                                     VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                                     qp, 0),
                "feature-gated vkCmdWriteTimestamp2 rejected");
            EXPECT_REJECT(
                vkCmdWriteTimestamp2KHR(
                    ctx.cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, qp, 0),
                "feature-gated vkCmdWriteTimestamp2KHR rejected");
            EXPECT_REJECT(vkCmdSetEvent2(ctx.cb, ev, &dep),
                          "feature-gated vkCmdSetEvent2 rejected");
            EXPECT_REJECT(
                vkCmdResetEvent2(ctx.cb, ev,
                                 VK_PIPELINE_STAGE_2_TRANSFER_BIT),
                "feature-gated vkCmdResetEvent2 rejected");
            EXPECT_REJECT(vkCmdWaitEvents2(ctx.cb, 1, &ev, &dep),
                          "feature-gated vkCmdWaitEvents2 rejected");
            ok = ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
            EXPECT(ok, "feature-disabled recording still ends");
            VkCommandBufferSubmitInfo cbi{};
            cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            cbi.commandBuffer = ctx.cb;
            VkSubmitInfo2 si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
            si.commandBufferInfoCount = 1;
            si.pCommandBufferInfos = &cbi;
            EXPECT_ERROR(vkQueueSubmit2(ctx.queue, 1, &si, VK_NULL_HANDLE),
                         "feature-gated vkQueueSubmit2 rejected");
            if (ev) vkDestroyEvent(ctx.device, ev, nullptr);
            if (qp) vkDestroyQueryPool(ctx.device, qp, nullptr);
        }
        ctx.destroy();
    }

    Ctx ctx;
    if (!ctx.init()) return false;
    VkBuffer buf = VK_NULL_HANDLE, unbound = VK_NULL_HANDLE;
    VkDeviceMemory buf_mem = VK_NULL_HANDLE;
    Image img_holder{};
    VkEvent ev = VK_NULL_HANDLE;
    VkQueryPool ts = VK_NULL_HANDLE, occ = VK_NULL_HANDLE;
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = 64;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(ctx.device, buf, &req);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = 0;
        VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &buf_mem));
        VK_CHECK(vkBindBufferMemory(ctx.device, buf, buf_mem, 0));
        VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &unbound));
        EXPECT(make_image(ctx, 4, 4, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                              VK_IMAGE_USAGE_SAMPLED_BIT,
                          &img_holder),
               "negative matrix image created");
        ev = make_event(ctx, true);
        ts = make_query_pool(ctx, VK_QUERY_TYPE_TIMESTAMP, 2);
        occ = make_query_pool(ctx, VK_QUERY_TYPE_OCCLUSION, 1);
    }

    VkMemoryBarrier2 good_mb = memory_barrier2(
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferMemoryBarrier2 good_bb = buffer_barrier2(
        buf, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_READ_BIT);
    const VkImage img = img_holder.image;
    VkImageMemoryBarrier2 good_ib = image_barrier2(
        img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    VkDependencyInfo good_dep{};
    good_dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    good_dep.memoryBarrierCount = 1;
    good_dep.pMemoryBarriers = &good_mb;

    FakePNext node2{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr, 2};
    FakePNext node1{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, &node2, 1};

    // ---- structure/sType/pNext/flags/stage/access/duplicate matrix ----
    bool ok = ctx.begin();
    EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, nullptr),
                  "PipelineBarrier2 null dependency info rejected");
    {
        VkDependencyInfo dep = good_dep;
        dep.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "PipelineBarrier2 bad VkDependencyInfo sType rejected");
        dep = good_dep;
        dep.pNext = &node1;
        EXPECT_REJECT(vkCmdPipelineBarrier2KHR(ctx.cb, &dep),
                      "PipelineBarrier2 duplicate/unhandled pNext chain rejected");
        dep = good_dep;
        dep.dependencyFlags = VK_DEPENDENCY_VIEW_LOCAL_BIT;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "PipelineBarrier2 VIEW_LOCAL dependency flag rejected");
        dep = good_dep;
        dep.dependencyFlags = VK_DEPENDENCY_DEVICE_GROUP_BIT;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "PipelineBarrier2 DEVICE_GROUP dependency flag rejected");
        dep = good_dep;
        dep.dependencyFlags = static_cast<VkDependencyFlags>(0x80);
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "PipelineBarrier2 unknown dependency flag rejected");
        dep = good_dep;
        dep.pMemoryBarriers = nullptr;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "PipelineBarrier2 null memory barrier array rejected");
    }
    {
        VkMemoryBarrier2 mb = good_mb;
        mb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        VkDependencyInfo dep = good_dep;
        dep.pMemoryBarriers = &mb;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "memory barrier2 bad sType rejected");
        mb = good_mb;
        mb.pNext = &node1;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "memory barrier2 pNext chain rejected");
        mb = good_mb;
        mb.srcStageMask = static_cast<VkPipelineStageFlags2>(1ull << 48);
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "memory barrier2 unknown source stage bit rejected");
        mb = good_mb;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "memory barrier2 unsupported geometry stage rejected");
        mb = good_mb;
        mb.dstAccessMask = static_cast<VkAccessFlags2>(1ull << 48);
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "memory barrier2 unknown destination access bit rejected");
        mb = good_mb;
        mb.dstAccessMask =
            VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "memory barrier2 stage/access mismatch rejected");
        mb = good_mb;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "memory barrier2 HOST access on transfer stage rejected");
    }
    {
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 1;
        dep.pBufferMemoryBarriers = &good_bb;
        VkBufferMemoryBarrier2 bb = good_bb;
        bb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        dep.pBufferMemoryBarriers = &bb;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "buffer barrier2 bad sType rejected");
        bb = good_bb;
        bb.pNext = &node1;
        dep.pBufferMemoryBarriers = &bb;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "buffer barrier2 pNext chain rejected");
        bb = good_bb;
        bb.buffer = unbound;
        dep.pBufferMemoryBarriers = &bb;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "buffer barrier2 unbound buffer rejected");
        bb = good_bb;
        bb.offset = 64;
        bb.size = VK_WHOLE_SIZE;
        dep.pBufferMemoryBarriers = &bb;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "buffer barrier2 offset == size rejected");
        bb = good_bb;
        bb.offset = 0;
        bb.size = 0;
        dep.pBufferMemoryBarriers = &bb;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "buffer barrier2 zero size rejected");
        bb = good_bb;
        bb.offset = 32;
        bb.size = 64;
        dep.pBufferMemoryBarriers = &bb;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "buffer barrier2 out-of-range size rejected");
        bb = good_bb;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex = 0;
        dep.pBufferMemoryBarriers = &bb;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "buffer barrier2 queue-family transfer rejected");
        bb = good_bb;
        bb.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        dep.pBufferMemoryBarriers = &bb;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "buffer barrier2 stage/access mismatch rejected");
    }
    {
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &good_ib;
        VkImageMemoryBarrier2 ib = good_ib;
        ib.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        dep.pImageMemoryBarriers = &ib;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "image barrier2 bad sType rejected");
        ib = good_ib;
        ib.pNext = &node1;
        dep.pImageMemoryBarriers = &ib;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "image barrier2 pNext chain rejected");
        ib = good_ib;
        ib.newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        dep.pImageMemoryBarriers = &ib;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "image barrier2 UNDEFINED newLayout rejected");
        ib = good_ib;
        ib.newLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
        dep.pImageMemoryBarriers = &ib;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "image barrier2 PREINITIALIZED newLayout rejected");
        ib = good_ib;
        ib.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dep.pImageMemoryBarriers = &ib;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "image barrier2 unsupported layout rejected");
        ib = good_ib;
        ib.subresourceRange.aspectMask = 0;
        dep.pImageMemoryBarriers = &ib;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "image barrier2 zero aspect rejected");
        ib = good_ib;
        ib.subresourceRange.baseMipLevel = 1;
        dep.pImageMemoryBarriers = &ib;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "image barrier2 bad base mip rejected");
        ib = good_ib;
        ib.subresourceRange.baseArrayLayer = 1;
        dep.pImageMemoryBarriers = &ib;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "image barrier2 bad base layer rejected");
        ib = good_ib;
        ib.srcQueueFamilyIndex = 0;
        ib.dstQueueFamilyIndex = 1;
        dep.pImageMemoryBarriers = &ib;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "image barrier2 queue-family transfer rejected");
        ib = good_ib;
        ib.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        ib.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        dep.pImageMemoryBarriers = &ib;
        {
            std::string err = capture_stderr(
                [&] { vkCmdPipelineBarrier2(ctx.cb, &dep); });
            EXPECT(err.empty(),
                   "image barrier2 host-stage transition from non-UNDEFINED/"
                   "GENERAL accepted");
        }
        ib = good_ib;
        ib.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        ib.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
        dep.pImageMemoryBarriers = &ib;
        EXPECT_REJECT(vkCmdPipelineBarrier2(ctx.cb, &dep),
                      "image barrier2 stage/access mismatch rejected");
    }

    // Legacy pipeline barrier uses the same mask/structure validation.
    {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        EXPECT_REJECT(
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr),
            "PipelineBarrier unsupported stage rejected");
        EXPECT_REJECT(
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr),
            "PipelineBarrier access/stage mismatch rejected");
        mb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        EXPECT_REJECT(
            vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr),
            "PipelineBarrier memory barrier bad sType rejected");
    }

    // ---- event2 validation ----
    EXPECT_REJECT(vkCmdSetEvent2(ctx.cb, ev, nullptr),
                  "SetEvent2 null dependency info rejected");
    {
        VkDependencyInfo dep = good_dep;
        dep.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        EXPECT_REJECT(vkCmdSetEvent2(ctx.cb, ev, &dep),
                      "SetEvent2 bad dependency sType rejected");
        dep = good_dep;
        dep.pNext = &node1;
        EXPECT_REJECT(vkCmdSetEvent2KHR(ctx.cb, ev, &dep),
                      "SetEvent2 pNext chain rejected");
        dep = good_dep;
        dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
        EXPECT_REJECT(vkCmdSetEvent2(ctx.cb, ev, &dep),
                      "SetEvent2 BY_REGION dependency flag rejected");
        dep = good_dep;
        VkMemoryBarrier2 mb = good_mb;
        mb.srcStageMask |= VK_PIPELINE_STAGE_2_HOST_BIT;
        dep.pMemoryBarriers = &mb;
        EXPECT_REJECT(vkCmdSetEvent2(ctx.cb, ev, &dep),
                      "SetEvent2 HOST source stage rejected");
        mb = good_mb;
        mb.dstStageMask |= VK_PIPELINE_STAGE_2_HOST_BIT;
        dep.pMemoryBarriers = &mb;
        EXPECT_REJECT(vkCmdSetEvent2(ctx.cb, ev, &dep),
                      "SetEvent2 HOST destination stage rejected");
    }
    EXPECT_REJECT(vkCmdSetEvent2(ctx.cb, VK_NULL_HANDLE, &good_dep),
                  "SetEvent2 null event rejected");
    EXPECT_REJECT(
        vkCmdResetEvent2(ctx.cb, ev, VK_PIPELINE_STAGE_2_HOST_BIT),
        "ResetEvent2 HOST stage rejected");
    EXPECT_REJECT(
        vkCmdResetEvent2KHR(ctx.cb, ev,
                            static_cast<VkPipelineStageFlags2>(1ull << 48)),
        "ResetEvent2 unknown stage bit rejected");
    EXPECT_REJECT(vkCmdResetEvent2(ctx.cb, VK_NULL_HANDLE,
                                   VK_PIPELINE_STAGE_2_TRANSFER_BIT),
                  "ResetEvent2 null event rejected");

    // ---- WaitEvents legacy validation ----
    EXPECT_REJECT(
        vkCmdWaitEvents(ctx.cb, 0, nullptr, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, nullptr, 0,
                        nullptr, 0, nullptr),
        "WaitEvents zero eventCount rejected");
    EXPECT_REJECT(
        vkCmdWaitEvents(ctx.cb, 1, nullptr, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, nullptr, 0,
                        nullptr, 0, nullptr),
        "WaitEvents null event array rejected");
    {
        VkEvent dup[2] = {ev, ev};
        EXPECT_REJECT(
            vkCmdWaitEvents(ctx.cb, 2, dup, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, nullptr,
                            0, nullptr, 0, nullptr),
            "WaitEvents duplicate event handles rejected");
    }
    EXPECT_REJECT(
        vkCmdWaitEvents(ctx.cb, 1, &ev, VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT,
                        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, nullptr, 0,
                        nullptr, 0, nullptr),
        "WaitEvents unsupported source stage rejected");
    {
        VkMemoryBarrier wrong_mb{};
        wrong_mb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        EXPECT_REJECT(
            vkCmdWaitEvents(ctx.cb, 1, &ev,
                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 1, &wrong_mb, 0,
                            nullptr, 0, nullptr),
            "WaitEvents barrier with wrong sType rejected");
    }
    {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        EXPECT_REJECT(
            vkCmdWaitEvents(ctx.cb, 1, &ev,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 1, &mb, 0, nullptr,
                            0, nullptr),
            "WaitEvents stage/access mismatch rejected");
    }
    {
        VkBufferMemoryBarrier bb{};
        bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.buffer = buf;
        bb.offset = 0;
        bb.size = 0;
        EXPECT_REJECT(
            vkCmdWaitEvents(ctx.cb, 1, &ev, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, nullptr,
                            1, &bb, 0, nullptr),
            "WaitEvents zero-size buffer barrier rejected");
    }
    {
        VkImageMemoryBarrier ib{};
        ib.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ib.newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = img;
        ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        EXPECT_REJECT(
            vkCmdWaitEvents(ctx.cb, 1, &ev, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, nullptr,
                            0, nullptr, 1, &ib),
            "WaitEvents UNDEFINED newLayout rejected");
    }

    // ---- WaitEvents2 validation ----
    EXPECT_REJECT(vkCmdWaitEvents2(ctx.cb, 0, nullptr, nullptr),
                  "WaitEvents2 zero eventCount rejected");
    EXPECT_REJECT(vkCmdWaitEvents2(ctx.cb, 1, nullptr, &good_dep),
                  "WaitEvents2 null event array rejected");
    EXPECT_REJECT(vkCmdWaitEvents2(ctx.cb, 1, &ev, nullptr),
                  "WaitEvents2 null dependency array rejected");
    {
        VkEvent dup[2] = {ev, ev};
        VkDependencyInfo deps[2] = {good_dep, good_dep};
        EXPECT_REJECT(vkCmdWaitEvents2(ctx.cb, 2, dup, deps),
                      "WaitEvents2 duplicate event handles rejected");
        VkDependencyInfo dep = good_dep;
        dep.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        EXPECT_REJECT(vkCmdWaitEvents2(ctx.cb, 1, &ev, &dep),
                      "WaitEvents2 bad dependency sType rejected");
        dep = good_dep;
        dep.pNext = &node1;
        EXPECT_REJECT(vkCmdWaitEvents2KHR(ctx.cb, 1, &ev, &dep),
                      "WaitEvents2 pNext chain rejected");
        dep = good_dep;
        dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
        EXPECT_REJECT(vkCmdWaitEvents2(ctx.cb, 1, &ev, &dep),
                      "WaitEvents2 BY_REGION dependency flag rejected");
        dep = good_dep;
        dep.dependencyFlags = VK_DEPENDENCY_VIEW_LOCAL_BIT;
        EXPECT_REJECT(vkCmdWaitEvents2(ctx.cb, 1, &ev, &dep),
                      "WaitEvents2 VIEW_LOCAL dependency flag rejected");
        VkMemoryBarrier2 mb = good_mb;
        mb.srcStageMask = static_cast<VkPipelineStageFlags2>(1ull << 48);
        dep = good_dep;
        dep.pMemoryBarriers = &mb;
        EXPECT_REJECT(vkCmdWaitEvents2(ctx.cb, 1, &ev, &dep),
                      "WaitEvents2 unknown stage rejected");
        mb = good_mb;
        mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        dep.pMemoryBarriers = &mb;
        EXPECT_REJECT(vkCmdWaitEvents2(ctx.cb, 1, &ev, &dep),
                      "WaitEvents2 stage/access mismatch rejected");
        dep = good_dep;
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &good_ib;
        VkImageMemoryBarrier2 ib = good_ib;
        ib.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        dep.pImageMemoryBarriers = &ib;
        EXPECT_REJECT(vkCmdWaitEvents2(ctx.cb, 1, &ev, &dep),
                      "WaitEvents2 image barrier bad sType rejected");
    }

    // ---- timestamp2 validation ----
    {
        const VkPipelineStageFlags2 bad_stages[] = {
            0,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_2_HOST_BIT,
            VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT,
            static_cast<VkPipelineStageFlags2>(1ull << 48),
        };
        for (VkPipelineStageFlags2 st : bad_stages) {
            EXPECT_REJECT(vkCmdWriteTimestamp2(ctx.cb, st, ts, 0),
                          "WriteTimestamp2 invalid stage rejected");
        }
        EXPECT_REJECT(
            vkCmdWriteTimestamp2KHR(
                ctx.cb, VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT, ts, 0),
            "WriteTimestamp2KHR invalid stage rejected");
        EXPECT_REJECT(
            vkCmdWriteTimestamp2(ctx.cb,
                                 VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                                 VK_NULL_HANDLE, 0),
            "WriteTimestamp2 null query pool rejected");
        EXPECT_REJECT(
            vkCmdWriteTimestamp2(ctx.cb,
                                 VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, occ,
                                 0),
            "WriteTimestamp2 occlusion query pool rejected");
        EXPECT_REJECT(
            vkCmdWriteTimestamp2(ctx.cb,
                                 VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, ts,
                                 2),
            "WriteTimestamp2 out-of-range query rejected");
    }
    ok = ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    EXPECT(ok, "negative recording command buffer ends");
    if (ok) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &ctx.cb;
        EXPECT(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS,
               "rejected recordings did not mutate the command stream");
        EXPECT(vkQueueWaitIdle(ctx.queue) == VK_SUCCESS,
               "negative recording submit completed");
    }

    // ---- vkQueueSubmit2 structure validation ----
    {
        VkCommandBufferSubmitInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbi.commandBuffer = ctx.cb;
        VkSubmitInfo2 si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &cbi;
        VkSubmitInfo2 bad = si;
        bad.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        EXPECT_ERROR(vkQueueSubmit2(ctx.queue, 1, &bad, VK_NULL_HANDLE),
                     "submit2 bad sType rejected");
        bad = si;
        bad.pNext = &node1;
        EXPECT_ERROR(vkQueueSubmit2(ctx.queue, 1, &bad, VK_NULL_HANDLE),
                     "submit2 pNext chain rejected");
        bad = si;
        bad.flags = VK_SUBMIT_PROTECTED_BIT;
        EXPECT_ERROR(vkQueueSubmit2(ctx.queue, 1, &bad, VK_NULL_HANDLE),
                     "submit2 protected flag rejected");
        VkCommandBufferSubmitInfo bad_cbi = cbi;
        bad_cbi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        bad = si;
        bad.pCommandBufferInfos = &bad_cbi;
        EXPECT_ERROR(vkQueueSubmit2(ctx.queue, 1, &bad, VK_NULL_HANDLE),
                     "submit2 bad command buffer info sType rejected");
        bad_cbi = cbi;
        bad_cbi.pNext = &node1;
        EXPECT_ERROR(vkQueueSubmit2(ctx.queue, 1, &bad, VK_NULL_HANDLE),
                     "submit2 command buffer info pNext rejected");
        bad_cbi = cbi;
        bad_cbi.deviceMask = 2;
        EXPECT_ERROR(vkQueueSubmit2(ctx.queue, 1, &bad, VK_NULL_HANDLE),
                     "submit2 command buffer deviceMask rejected");
        VkCommandBufferSubmitInfo dup[2] = {cbi, cbi};
        bad = si;
        bad.commandBufferInfoCount = 2;
        bad.pCommandBufferInfos = dup;
        EXPECT_ERROR(vkQueueSubmit2(ctx.queue, 1, &bad, VK_NULL_HANDLE),
                     "submit2 duplicate command buffer rejected");
        VkSemaphoreSubmitInfo ssi{};
        ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        ssi.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        ssi.deviceIndex = 1;
        bad = si;
        bad.signalSemaphoreInfoCount = 1;
        bad.pSignalSemaphoreInfos = &ssi;
        EXPECT_ERROR(vkQueueSubmit2(ctx.queue, 1, &bad, VK_NULL_HANDLE),
                     "submit2 semaphore info bad deviceIndex rejected");
        ssi.deviceIndex = 0;
        ssi.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        EXPECT_ERROR(vkQueueSubmit2(ctx.queue, 1, &bad, VK_NULL_HANDLE),
                     "submit2 semaphore info bad sType rejected");
        ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        ssi.stageMask = static_cast<VkPipelineStageFlags2>(1ull << 48);
        EXPECT_ERROR(vkQueueSubmit2(ctx.queue, 1, &bad, VK_NULL_HANDLE),
                     "submit2 semaphore info invalid stage rejected");
    }

    if (ev) vkDestroyEvent(ctx.device, ev, nullptr);
    if (ts) vkDestroyQueryPool(ctx.device, ts, nullptr);
    if (occ) vkDestroyQueryPool(ctx.device, occ, nullptr);
    destroy_image(ctx, &img_holder);
    if (unbound) vkDestroyBuffer(ctx.device, unbound, nullptr);
    if (buf) vkDestroyBuffer(ctx.device, buf, nullptr);
    if (buf_mem) vkFreeMemory(ctx.device, buf_mem, nullptr);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "no leaked ICD objects (matrix)");

    // ---- truthful execution-time event/query rejection (fresh device each) ----
    auto fatal_submit = [&](const char* label, auto&& record_fn) {
        Ctx c;
        if (!c.init()) {
            EXPECT(false, "fresh device for fatal execution negative");
            return;
        }
        bool ok = c.begin();
        VkEvent e = make_event(c, true);
        VkEvent re = make_event(c, false);
        VkQueryPool q = make_query_pool(c, VK_QUERY_TYPE_TIMESTAMP, 1);
        record_fn(c, e, re, q);
        ok = ok && vkEndCommandBuffer(c.cb) == VK_SUCCESS;
        EXPECT(ok, label);
        if (ok) {
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &c.cb;
            VkResult r = VK_SUCCESS;
            std::string err = capture_stderr([&] {
                r = vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE);
            });
            EXPECT(r != VK_SUCCESS, label);
            if (r == VK_SUCCESS)
                std::fprintf(stderr, "  unexpectedly accepted: %s\n", label);
            EXPECT(!err.empty(),
                   (std::string(label) + " produced a loud stderr diagnostic")
                       .c_str());
        }
        if (e) vkDestroyEvent(c.device, e, nullptr);
        if (re) vkDestroyEvent(c.device, re, nullptr);
        if (q) vkDestroyQueryPool(c.device, q, nullptr);
        c.destroy();
    };

    fatal_submit("duplicate timestamp2 query write rejected at submission",
                 [&](Ctx& c, VkEvent, VkEvent, VkQueryPool q) {
        vkCmdWriteTimestamp2(c.cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, q, 0);
        vkCmdWriteTimestamp2(c.cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, q,
                             0);
    });

    fatal_submit("WaitEvents srcStageMask mismatch rejected at execution",
                 [&](Ctx& c, VkEvent, VkEvent re, VkQueryPool) {
        vkCmdSetEvent(c.cb, re, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdWaitEvents(c.cb, 1, &re, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, nullptr, 0,
                        nullptr, 0, nullptr);
    });

    fatal_submit("WaitEvents2 on legacy vkCmdSetEvent rejected at execution",
                 [&](Ctx& c, VkEvent, VkEvent re, VkQueryPool) {
        vkCmdSetEvent(c.cb, re, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdWaitEvents2(c.cb, 1, &re, &good_dep);
    });

    fatal_submit("WaitEvents on vkCmdSetEvent2 event rejected at execution",
                 [&](Ctx& c, VkEvent, VkEvent re, VkQueryPool) {
        vkCmdSetEvent2(c.cb, re, &good_dep);
        vkCmdWaitEvents(c.cb, 1, &re, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, nullptr, 0,
                        nullptr, 0, nullptr);
    });

    fatal_submit("WaitEvents2 dependency mismatch rejected at execution",
                 [&](Ctx& c, VkEvent e, VkEvent, VkQueryPool) {
        VkMemoryBarrier2 other_mb = memory_barrier2(
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkDependencyInfo other{};
        other.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        other.memoryBarrierCount = 1;
        other.pMemoryBarriers = &other_mb;
        vkCmdSetEvent2(c.cb, e, &good_dep);
        vkCmdWaitEvents2(c.cb, 1, &e, &other);
    });

    fatal_submit("WaitEvents2 host event with device scope rejected",
                 [&](Ctx& c, VkEvent, VkEvent re, VkQueryPool) {
        vkSetEvent(c.device, re);
        vkCmdWaitEvents2(c.cb, 1, &re, &good_dep);
    });

    fatal_submit("WaitEvents2 with event destroyed before submission rejected",
                 [&](Ctx& c, VkEvent, VkEvent, VkQueryPool) {
        VkEvent temp = make_event(c, false);
        if (temp) {
            vkCmdWaitEvents2(c.cb, 1, &temp, &good_dep);
            vkDestroyEvent(c.device, temp, nullptr);
        }
    });

    fatal_submit("WaitEvents2 after ResetEvent2 dependency mismatch rejected",
                 [&](Ctx& c, VkEvent e, VkEvent, VkQueryPool) {
        VkMemoryBarrier2 other_mb = memory_barrier2(
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkDependencyInfo other{};
        other.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        other.memoryBarrierCount = 1;
        other.pMemoryBarriers = &other_mb;
        vkCmdSetEvent2(c.cb, e, &good_dep);
        vkCmdResetEvent2(c.cb, e, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
        vkCmdSetEvent2(c.cb, e, &other);
        vkCmdWaitEvents2(c.cb, 1, &e, &good_dep);
    });

    EXPECT(aurora_icd_live_objects() == 0,
           "no leaked ICD objects after fatal execution negatives");
    if (g_failures) return false;
    std::printf("test_synchronization2 negative: PASS\n");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "positive";
    bool ok = false;
    if (mode == "negative")
        ok = run_negative();
    else
        ok = run_positive();
    if (!ok || g_failures) {
        std::fprintf(stderr, "test_synchronization2: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    return 0;
}
