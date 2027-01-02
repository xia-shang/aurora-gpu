// Bounded Vulkan 1.1 external memory host/negative/differential test.
//
// Exercises the Linux OPAQUE_FD slice implemented over a real shared memfd
// backing:
//   * extension/API/device-extension gating (Vulkan 1.0 vs 1.1+ paths);
//   * physical-device external buffer/image format capability queries and
//     truthful rejection of unsupported handle types;
//   * export/import memory, fd ownership, FD_CLOEXEC, duplicate/multiple
//     exports, invalid/mismatched fds, dedicated-allocation validation,
//     single-device-group masks and malformed pNext chains;
//   * shared backing visible across two VkDevice objects and through real
//     compute dispatch + buffer/image transfer work;
//   * optional byte dump via AURORA_VK_EXTERNAL_OUT for the
//     RefBackend-vs-RTL differential driver.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif

extern "C" int aurora_icd_live_objects(void);
extern "C" VkResult aurora_icd_test_get_memory_priority(
    VkDevice device, VkDeviceMemory memory, float* pPriority);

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

#define EXPECT_RESULT(expr, want, msg)                                       \
    do {                                                                     \
        VkResult _r = (expr);                                                \
        if (_r != (want)) {                                                  \
            std::fprintf(stderr, "FAIL: %s: %s -> %d (expected %d) "         \
                                 "(%s:%d)\n", msg, #expr,                    \
                         static_cast<int>(_r), static_cast<int>(want),       \
                         __FILE__, __LINE__);                               \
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

#define CHECK_TRUE(expr)                                                     \
    do {                                                                     \
        if (!(expr)) {                                                       \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", #expr, __FILE__,      \
                         __LINE__);                                          \
            ++g_failures;                                                    \
            return false;                                                    \
        }                                                                    \
    } while (0)

bool has_extension(const std::vector<VkExtensionProperties>& exts,
                   const char* name) {
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

struct BudgetSnapshot {
    VkDeviceSize budget = 0;
    VkDeviceSize usage = 0;
};

BudgetSnapshot query_budget(VkPhysicalDevice phys) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b{};
    b.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &b;
    vkGetPhysicalDeviceProperties2(phys, &p2);
    return BudgetSnapshot{b.heapBudget[0], b.heapUsage[0]};
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

bool fd_is_open(int fd) { return fd >= 0 && fcntl(fd, F_GETFD) >= 0; }

struct DeviceCtx {
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    void destroy() {
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
        pool = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
    }
};

bool create_device(VkPhysicalDevice phys,
                   const std::vector<const char*>& extensions,
                   DeviceCtx* out, VkResult* result = nullptr) {
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceMemoryPriorityFeaturesEXT memory_priority{};
    memory_priority.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
    memory_priority.memoryPriority = VK_TRUE;
    bool enable_memory_priority = false;
    for (const char* ext : extensions)
        if (std::strcmp(ext, "VK_EXT_memory_priority") == 0)
            enable_memory_priority = true;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    dci.ppEnabledExtensionNames = extensions.empty() ? nullptr : extensions.data();
    if (enable_memory_priority) dci.pNext = &memory_priority;
    VkResult r = vkCreateDevice(phys, &dci, nullptr, &out->device);
    if (result) *result = r;
    if (r != VK_SUCCESS) return false;
    vkGetDeviceQueue(out->device, 0, 0, &out->queue);
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = 0;
    if (vkCreateCommandPool(out->device, &pci, nullptr, &out->pool) !=
        VK_SUCCESS) {
        out->destroy();
        return false;
    }
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = out->pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(out->device, &ai, &out->cb) != VK_SUCCESS) {
        out->destroy();
        return false;
    }
    return true;
}

bool submit_and_wait(DeviceCtx& d) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &d.cb;
    VkResult r = vkQueueSubmit(d.queue, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) return false;
    return vkQueueWaitIdle(d.queue) == VK_SUCCESS;
}

VkResult create_external_buffer_raw(VkDevice dev, VkDeviceSize size,
                                    VkBufferUsageFlags usage,
                                    VkExternalMemoryHandleTypeFlags types,
                                    const void* extra_pnext,
                                    VkBuffer* out) {
    VkExternalMemoryBufferCreateInfo ext{};
    ext.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext.pNext = extra_pnext;
    ext.handleTypes = types;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.pNext = &ext;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    return vkCreateBuffer(dev, &bi, nullptr, out);
}

VkResult create_external_buffer(VkDevice dev, VkDeviceSize size,
                                VkBufferUsageFlags usage, VkBuffer* out) {
    return create_external_buffer_raw(
        dev, size, usage, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
        nullptr, out);
}

VkResult create_external_image_raw(VkDevice dev, VkFormat format,
                                   uint32_t width, uint32_t height,
                                   VkExternalMemoryHandleTypeFlags types,
                                   const void* extra_pnext, VkImage* out) {
    VkExternalMemoryImageCreateInfo ext{};
    ext.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
    ext.pNext = extra_pnext;
    ext.handleTypes = types;
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.pNext = &ext;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {width, height, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return vkCreateImage(dev, &ii, nullptr, out);
}

VkResult create_external_image(VkDevice dev, VkFormat format, uint32_t width,
                               uint32_t height, VkImage* out) {
    return create_external_image_raw(
        dev, format, width, height,
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, nullptr, out);
}

VkResult allocate_exportable(VkDevice dev, VkDeviceSize size,
                             VkExternalMemoryHandleTypeFlags types,
                             VkBuffer dedicated_buffer, VkImage dedicated_image,
                             VkDeviceMemory* out) {
    VkMemoryDedicatedAllocateInfo ded{};
    ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    ded.buffer = dedicated_buffer;
    ded.image = dedicated_image;
    VkExportMemoryAllocateInfo exp{};
    exp.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
    exp.pNext = (dedicated_buffer || dedicated_image) ? &ded : nullptr;
    exp.handleTypes = types;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = &exp;
    ai.allocationSize = size;
    ai.memoryTypeIndex = 0;
    return vkAllocateMemory(dev, &ai, nullptr, out);
}

VkResult allocate_normal(VkDevice dev, VkDeviceSize size,
                         VkDeviceMemory* out) {
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = size;
    ai.memoryTypeIndex = 0;
    return vkAllocateMemory(dev, &ai, nullptr, out);
}

VkResult import_fd(VkDevice dev, int fd, VkDeviceSize size,
                   VkExternalMemoryHandleTypeFlagBits handle_type,
                   VkBuffer dedicated_buffer, VkImage dedicated_image,
                   VkDeviceMemory* out) {
    VkImportMemoryFdInfoKHR imp{};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
    imp.handleType = handle_type;
    imp.fd = fd;
    VkMemoryDedicatedAllocateInfo ded{};
    ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    ded.pNext = &imp;
    ded.buffer = dedicated_buffer;
    ded.image = dedicated_image;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = (dedicated_buffer || dedicated_image)
                   ? static_cast<const void*>(&ded)
                   : static_cast<const void*>(&imp);
    ai.allocationSize = size;
    ai.memoryTypeIndex = 0;
    return vkAllocateMemory(dev, &ai, nullptr, out);
}

VkResult export_fd(VkDevice dev, VkDeviceMemory memory,
                   VkExternalMemoryHandleTypeFlagBits handle_type, int* fd) {
    VkMemoryGetFdInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
    info.memory = memory;
    info.handleType = handle_type;
    return vkGetMemoryFdKHR(dev, &info, fd);
}

bool fill_pattern(void* ptr, size_t bytes, uint8_t seed) {
    if (!ptr) return false;
    uint8_t* b = static_cast<uint8_t*>(ptr);
    for (size_t i = 0; i < bytes; ++i)
        b[i] = static_cast<uint8_t>(seed + (i * 29u) + (i >> 2));
    return true;
}

bool check_pattern(const void* ptr, size_t bytes, uint8_t seed) {
    if (!ptr) return false;
    const uint8_t* b = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < bytes; ++i) {
        if (b[i] != static_cast<uint8_t>(seed + (i * 29u) + (i >> 2)))
            return false;
    }
    return true;
}

void dump_bytes(std::vector<uint8_t>* dump, const void* data, size_t len) {
    if (!dump) return;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    dump->insert(dump->end(), p, p + len);
}

bool create_vecadd_pipeline(VkDevice dev, const std::string& spv_path,
                            VkPipelineLayout* layout_out,
                            VkDescriptorSetLayout* set_layout_out,
                            VkDescriptorPool* pool_out,
                            VkDescriptorSet* set_out,
                            VkPipeline* pipeline_out) {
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
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &sli, nullptr, set_layout_out));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 8;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = set_layout_out;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(dev, &pli, nullptr, layout_out));

    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = 8;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 2;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpi, nullptr, pool_out));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = *pool_out;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = set_layout_out;
    VK_CHECK(vkAllocateDescriptorSets(dev, &ai, set_out));

    std::vector<uint8_t> spv = read_file(spv_path);
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: cannot read %s\n", spv_path.c_str());
        return false;
    }
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smi, nullptr, &module));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = *layout_out;
    VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi,
                                          nullptr, pipeline_out);
    vkDestroyShaderModule(dev, module, nullptr);
    return r == VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// Vulkan 1.0 vs 1.1 core/extension gating
// ---------------------------------------------------------------------------
bool test_api_gating() {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    // 1.0 instance without external-memory capability extension: fd/core
    // device extensions must fail dependency validation and external create
    // info must be rejected.
    VkInstance inst10 = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateInstance(&ici, nullptr, &inst10), VK_SUCCESS,
                  "1.0 instance created");
    if (!inst10) return false;
    uint32_t count = 1;
    VkPhysicalDevice phys10 = VK_NULL_HANDLE;
    vkEnumeratePhysicalDevices(inst10, &count, &phys10);
    {
        DeviceCtx d{};
        VkResult r = VK_SUCCESS;
        EXPECT(!create_device(
                   phys10, {"VK_KHR_external_memory_fd"}, &d, &r) &&
                   r == VK_ERROR_FEATURE_NOT_PRESENT,
               "1.0 external_memory_fd without dependency rejected");
        EXPECT(!create_device(
                   phys10, {"VK_KHR_external_memory"}, &d, &r) &&
                   r == VK_ERROR_FEATURE_NOT_PRESENT,
               "1.0 external_memory without capability extension rejected");
        EXPECT(create_device(phys10, {}, &d),
               "1.0 base device created for gating check");
        VkBuffer buf = VK_NULL_HANDLE;
        EXPECT_RESULT(
            create_external_buffer(d.device, 256,
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   &buf),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "external buffer create rejected on 1.0 without extension");
        d.destroy();
    }
    vkDestroyInstance(inst10, nullptr);

    // capabilities extension requires get_physical_device_properties2 on 1.0.
    {
        const char* exts[] = {"VK_KHR_external_memory_capabilities"};
        VkInstanceCreateInfo ci = ici;
        ci.enabledExtensionCount = 1;
        ci.ppEnabledExtensionNames = exts;
        VkInstance bad = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateInstance(&ci, nullptr, &bad),
                      VK_ERROR_EXTENSION_NOT_PRESENT,
                      "capabilities extension missing dependency rejected");
        if (bad) vkDestroyInstance(bad, nullptr);
    }

    // 1.0 instance with both capability and properties2 extensions plus the
    // device extensions: real export/import works through the KHR path.
    {
        const char* iexts[] = {"VK_KHR_get_physical_device_properties2",
                               "VK_KHR_external_memory_capabilities"};
        VkInstanceCreateInfo ci = ici;
        ci.enabledExtensionCount = 2;
        ci.ppEnabledExtensionNames = iexts;
        VkInstance inst = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateInstance(&ci, nullptr, &inst), VK_SUCCESS,
                      "1.0 external memory instance created");
        if (inst) {
            count = 1;
            VkPhysicalDevice phys = VK_NULL_HANDLE;
            vkEnumeratePhysicalDevices(inst, &count, &phys);
            EXPECT(vkGetInstanceProcAddr(
                       inst,
                       "vkGetPhysicalDeviceExternalBufferProperties") ==
                       nullptr,
                   "core 1.1 external buffer query null on 1.0 instance");
            auto khr_query = reinterpret_cast<
                PFN_vkGetPhysicalDeviceExternalBufferPropertiesKHR>(
                vkGetInstanceProcAddr(
                    inst,
                    "vkGetPhysicalDeviceExternalBufferPropertiesKHR"));
            EXPECT(khr_query != nullptr,
                   "enabled 1.0 external memory capability KHR alias resolves");
            VkPhysicalDeviceExternalBufferInfo info{};
            info.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
            info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            info.handleType =
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
            VkExternalBufferProperties props{};
            props.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
            if (khr_query) khr_query(phys, &info, &props);
            EXPECT((props.externalMemoryProperties.externalMemoryFeatures &
                    (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                     VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) ==
                       (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                        VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT),
                   "1.0 KHR capabilities query advertises export/import");
            DeviceCtx d{};
            EXPECT(create_device(
                       phys,
                       {"VK_KHR_external_memory",
                        "VK_KHR_external_memory_fd"},
                       &d),
                   "1.0 external memory device created");
            if (d.device) {
                VkDeviceMemory mem = VK_NULL_HANDLE;
                EXPECT_RESULT(
                    allocate_exportable(
                        d.device, 4096,
                        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0, 0,
                        &mem),
                    VK_SUCCESS, "1.0 exportable memory allocated");
                if (mem) {
                    int fd = -1;
                    EXPECT_RESULT(
                        export_fd(
                            d.device, mem,
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &fd),
                        VK_SUCCESS, "1.0 export fd");
                    if (fd >= 0) close(fd);
                    vkFreeMemory(d.device, mem, nullptr);
                }
            }
            d.destroy();
            vkDestroyInstance(inst, nullptr);
        }
    }

    // Vulkan 1.3 core external memory without VK_KHR_external_memory_fd: fd
    // entry points/import info must be rejected loudly.
    {
        VkApplicationInfo app13{};
        app13.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app13.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app13;
        VkInstance inst = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateInstance(&ci, nullptr, &inst), VK_SUCCESS,
                      "1.3 instance created");
        if (inst) {
            count = 1;
            VkPhysicalDevice phys = VK_NULL_HANDLE;
            vkEnumeratePhysicalDevices(inst, &count, &phys);
            DeviceCtx d{};
            EXPECT(create_device(phys, {}, &d), "1.3 base device");
            if (d.device) {
                VkDeviceMemory mem = VK_NULL_HANDLE;
                EXPECT_RESULT(
                    allocate_exportable(
                        d.device, 4096,
                        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0, 0,
                        &mem),
                    VK_SUCCESS, "core exportable memory allocated");
                if (mem) {
                    int fd = -1;
                    EXPECT_RESULT(
                        export_fd(
                            d.device, mem,
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &fd),
                        VK_ERROR_FEATURE_NOT_PRESENT,
                        "vkGetMemoryFdKHR gated by device extension");
                    VkImportMemoryFdInfoKHR imp{};
                    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
                    imp.handleType =
                        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
                    imp.fd = -1;
                    VkMemoryAllocateInfo ai{};
                    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    ai.pNext = &imp;
                    ai.allocationSize = 4096;
                    ai.memoryTypeIndex = 0;
                    VkDeviceMemory imported = VK_NULL_HANDLE;
                    EXPECT_RESULT(
                        vkAllocateMemory(d.device, &ai, nullptr, &imported),
                        VK_ERROR_INVALID_EXTERNAL_HANDLE,
                        "core external memory import validates fd even "
                        "without VK_KHR_external_memory_fd");
                    vkFreeMemory(d.device, mem, nullptr);
                }
            }
            d.destroy();
            vkDestroyInstance(inst, nullptr);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Queries, allocation/import/export validation and shared-memory checks.
// ---------------------------------------------------------------------------
bool test_queries_and_host(VkInstance inst, VkPhysicalDevice phys,
                           DeviceCtx& devA, DeviceCtx& devB,
                           const std::string& spv_path,
                           std::vector<uint8_t>* dump) {
    // Device extension enumeration.
    {
        uint32_t n = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                      exts.data()));
        EXPECT(has_extension(exts, "VK_KHR_external_memory"),
               "VK_KHR_external_memory advertised");
        EXPECT(has_extension(exts, "VK_KHR_external_memory_fd"),
               "VK_KHR_external_memory_fd advertised");
        EXPECT(has_extension(exts, "VK_EXT_memory_priority"),
               "VK_EXT_memory_priority advertised");
        EXPECT(has_extension(exts, "VK_KHR_map_memory2"),
               "VK_KHR_map_memory2 advertised");
        EXPECT(!has_extension(exts, "VK_EXT_external_memory_dma_buf"),
               "DMA_BUF extension not advertised");
    }
    {
        uint32_t n = 0;
        VK_CHECK(vkEnumerateInstanceExtensionProperties(
            nullptr, &n, nullptr));
        std::vector<VkExtensionProperties> exts(n);
        VK_CHECK(vkEnumerateInstanceExtensionProperties(
            nullptr, &n, exts.data()));
        EXPECT(has_extension(exts, "VK_KHR_external_memory_capabilities"),
               "VK_KHR_external_memory_capabilities advertised");
    }

    // Stable nonzero device/driver UUIDs and mirrored Vulkan11 struct.
    {
        VkPhysicalDeviceIDProperties id{};
        id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceVulkan11Properties v11{};
        v11.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
        id.pNext = &v11;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &id;
        vkGetPhysicalDeviceProperties2KHR(phys, &p2);
        bool nonzero = false;
        for (uint32_t i = 0; i < VK_UUID_SIZE; ++i)
            if (id.deviceUUID[i] != 0 || id.driverUUID[i] != 0) nonzero = true;
        EXPECT(nonzero, "device/driver UUIDs are nonzero");
        EXPECT(std::memcmp(id.deviceUUID, v11.deviceUUID, VK_UUID_SIZE) == 0 &&
                   std::memcmp(id.driverUUID, v11.driverUUID, VK_UUID_SIZE) ==
                       0,
               "IDProperties and Vulkan11 UUIDs agree");
        VkPhysicalDeviceIDProperties id2{};
        id2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 p2b{};
        p2b.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2b.pNext = &id2;
        vkGetPhysicalDeviceProperties2(phys, &p2b);
        EXPECT(std::memcmp(id.deviceUUID, id2.deviceUUID, VK_UUID_SIZE) == 0 &&
                   std::memcmp(id.driverUUID, id2.driverUUID, VK_UUID_SIZE) ==
                       0,
               "UUIDs stable across queries/aliases");
        EXPECT(id.deviceLUIDValid == VK_FALSE &&
                   v11.deviceLUIDValid == VK_FALSE,
               "LUID valid is false on both ID property forms");
    }

    // External buffer capability queries.
    {
        VkPhysicalDeviceExternalBufferInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
        info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkExternalBufferProperties props{};
        props.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        vkGetPhysicalDeviceExternalBufferProperties(phys, &info, &props);
        const VkExternalMemoryProperties& p =
            props.externalMemoryProperties;
        EXPECT(props.sType == VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES,
               "external buffer properties preserves sType");
        EXPECT((p.externalMemoryFeatures &
                VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) &&
                   (p.externalMemoryFeatures &
                    VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT),
               "OPAQUE_FD buffer export/import advertised");
        EXPECT((p.externalMemoryFeatures &
                VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) == 0,
               "OPAQUE_FD is not dedicated-only");
        EXPECT(p.compatibleHandleTypes ==
                   VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
               "compatible handle types exact OPAQUE_FD");
        EXPECT(p.exportFromImportedHandleTypes ==
                   VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
               "re-export from imported OPAQUE_FD supported");
        VkExternalBufferProperties khr{};
        khr.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        vkGetPhysicalDeviceExternalBufferPropertiesKHR(phys, &info, &khr);
        EXPECT(std::memcmp(&khr.externalMemoryProperties,
                           &props.externalMemoryProperties,
                           sizeof p) == 0,
               "KHR alias query agrees with core");

        for (VkExternalMemoryHandleTypeFlagBits bad :
             {VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
              VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
              VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT}) {
            info.handleType = bad;
            VkExternalBufferProperties bp{};
            bp.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
            vkGetPhysicalDeviceExternalBufferProperties(phys, &info, &bp);
            EXPECT(bp.externalMemoryProperties.externalMemoryFeatures == 0 &&
                       bp.externalMemoryProperties.compatibleHandleTypes == 0,
                   "unsupported handle type reports zero capabilities");
        }
        info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        info.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
        VkExternalBufferProperties sparse{};
        sparse.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        vkGetPhysicalDeviceExternalBufferProperties(phys, &info, &sparse);
        EXPECT(sparse.externalMemoryProperties.externalMemoryFeatures == 0,
               "sparse external buffer query reports zero");
        info.flags = 0;
        info.usage = 0;
        VkExternalBufferProperties zero_usage{};
        zero_usage.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        vkGetPhysicalDeviceExternalBufferProperties(phys, &info,
                                                    &zero_usage);
        EXPECT(zero_usage.externalMemoryProperties.externalMemoryFeatures ==
                   0,
               "zero-usage external buffer query reports zero");
        // Every valid VkBufferUsageFlagBits value is accepted by the
        // capability query even when the consuming extension is not
        // advertised; unsupported/unknown bits report zero.
        info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
                     VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT;
        VkExternalBufferProperties valid_usage{};
        valid_usage.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        vkGetPhysicalDeviceExternalBufferProperties(phys, &info,
                                                    &valid_usage);
        EXPECT((valid_usage.externalMemoryProperties.externalMemoryFeatures &
                (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                 VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) ==
                   (VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                    VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT),
               "valid extended buffer usage bits accepted by capability query");
        info.usage = static_cast<VkBufferUsageFlags>(0x80000000u);
        VkExternalBufferProperties unknown_usage{};
        unknown_usage.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        vkGetPhysicalDeviceExternalBufferProperties(phys, &info,
                                                    &unknown_usage);
        EXPECT(unknown_usage.externalMemoryProperties.externalMemoryFeatures ==
                   0,
               "unknown buffer usage bit reports zero external capability");
    }

    // External image format capability queries.
    {
        VkPhysicalDeviceExternalImageFormatInfo ext{};
        ext.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO;
        ext.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkPhysicalDeviceImageFormatInfo2 info{};
        info.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        info.pNext = &ext;
        info.format = VK_FORMAT_R8G8B8A8_UNORM;
        info.type = VK_IMAGE_TYPE_2D;
        info.tiling = VK_IMAGE_TILING_LINEAR;
        info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkExternalImageFormatProperties ext_props{};
        ext_props.sType =
            VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
        VkImageFormatProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        props.pNext = &ext_props;
        VK_CHECK(vkGetPhysicalDeviceImageFormatProperties2(phys, &info,
                                                           &props));
        EXPECT((ext_props.externalMemoryProperties.externalMemoryFeatures &
                VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) &&
                   (ext_props.externalMemoryProperties.externalMemoryFeatures &
                    VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT),
               "OPAQUE_FD image export/import advertised");
        EXPECT(ext_props.externalMemoryProperties.compatibleHandleTypes ==
                   VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
               "OPAQUE_FD image compatible set exact");

        ext.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkImageFormatProperties2 bad_props = props;
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(
                          phys, &info, &bad_props),
                      VK_ERROR_FORMAT_NOT_SUPPORTED,
                      "unsupported external image handle type rejected");
        {
            VkImage combined = VK_NULL_HANDLE;
            EXPECT_RESULT(
                create_external_image_raw(
                    devA.device, VK_FORMAT_R8G8B8A8_UNORM, 8, 8,
                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
                        VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                    nullptr, &combined),
                VK_ERROR_FEATURE_NOT_PRESENT,
                "mixed OPAQUE_FD|DMA_BUF external image rejected");
            if (combined) vkDestroyImage(devA.device, combined, nullptr);
        }
        ext.handleType =
            static_cast<VkExternalMemoryHandleTypeFlagBits>(0);
        VkExternalImageFormatProperties zero_ext{};
        zero_ext.sType =
            VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
        VkImageFormatProperties2 zero_props{};
        zero_props.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        zero_props.pNext = &zero_ext;
        VK_CHECK(vkGetPhysicalDeviceImageFormatProperties2(
            phys, &info, &zero_props));
        EXPECT(zero_ext.externalMemoryProperties.externalMemoryFeatures == 0,
               "zero external handle type behaves as absent query");
        VkBaseInStructure unknown{};
        unknown.sType = static_cast<VkStructureType>(0x7fff0001);
        ext.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        ext.pNext = &unknown;
        EXPECT_RESULT(vkGetPhysicalDeviceImageFormatProperties2(
                          phys, &info, &props),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown external image format pNext rejected");
    }

    // External buffer/image creation and memory requirement queries.
    VkBuffer bufA = VK_NULL_HANDLE;
    VK_CHECK(create_external_buffer(
        devA.device, 4096,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        &bufA));
    {
        VkMemoryDedicatedRequirements dr{};
        dr.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
        VkBufferMemoryRequirementsInfo2 bri{};
        bri.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
        bri.buffer = bufA;
        VkMemoryRequirements2 req2{};
        req2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        req2.pNext = &dr;
        vkGetBufferMemoryRequirements2(devA.device, &bri, &req2);
        EXPECT(req2.memoryRequirements.size == 4096 &&
                   req2.memoryRequirements.alignment == 16 &&
                   req2.memoryRequirements.memoryTypeBits == 1,
               "external buffer memory requirements exact");
        EXPECT(dr.prefersDedicatedAllocation == VK_FALSE &&
                   dr.requiresDedicatedAllocation == VK_FALSE,
               "external buffer dedicated requirements false");
    }
    {
        VkBuffer bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_external_buffer_raw(
                          devA.device, 256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                          nullptr, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "DMA_BUF external buffer create rejected");
        EXPECT_RESULT(create_external_buffer_raw(
                          devA.device, 256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
                          nullptr, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "OPAQUE_WIN32 external buffer create rejected");
        EXPECT_RESULT(create_external_buffer_raw(
                          devA.device, 256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
                              VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                          nullptr, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "mixed OPAQUE_FD|DMA_BUF external buffer rejected");
        EXPECT_RESULT(create_external_buffer_raw(
                          devA.device, 256,
                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                              VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                          nullptr, &bad),
                      VK_SUCCESS,
                      "extended usage bits accepted on external buffer create");
        if (bad) vkDestroyBuffer(devA.device, bad, nullptr);
        bad = VK_NULL_HANDLE;
        EXPECT_RESULT(create_external_buffer_raw(
                          devA.device, 256,
                          static_cast<VkBufferUsageFlags>(0x80000000u),
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                          nullptr, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown usage bit rejected on external buffer create");
        VkBaseInStructure unknown{};
        unknown.sType = static_cast<VkStructureType>(0x7fff0002);
        EXPECT_RESULT(create_external_buffer_raw(
                          devA.device, 256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                          &unknown, &bad),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown buffer pNext rejected");
    }

    // External allocation/export/import validation.
    const VkDeviceSize kSize = 4096;
    const BudgetSnapshot base_budget = query_budget(phys);
    EXPECT(base_budget.budget > 0 && base_budget.usage == 0,
           "external memory test starts with zero heap usage");
    VkDeviceMemory non_export = VK_NULL_HANDLE;
    VK_CHECK(allocate_normal(devA.device, kSize, &non_export));
    {
        const BudgetSnapshot b = query_budget(phys);
        EXPECT(b.usage == base_budget.usage + kSize &&
                   b.usage <= b.budget && b.budget <= base_budget.budget,
               "normal external-path allocation counts in heap usage");
        int fd = -1;
        EXPECT_RESULT(
            export_fd(devA.device, non_export,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &fd),
            VK_ERROR_INVALID_EXTERNAL_HANDLE,
            "export of non-exportable memory rejected");
    }
    vkFreeMemory(devA.device, non_export, nullptr);
    EXPECT(query_budget(phys).usage == base_budget.usage,
           "freeing normal allocation restores heap usage");

    VkDeviceMemory exported = VK_NULL_HANDLE;
    EXPECT_RESULT(
        allocate_exportable(devA.device, kSize,
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0,
                            0, &exported),
        VK_SUCCESS, "exportable memory allocated");
    {
        const BudgetSnapshot b = query_budget(phys);
        EXPECT(b.usage == base_budget.usage + kSize &&
                   b.usage <= b.budget,
               "exportable allocation counts in heap usage");
    }
    VK_CHECK(vkBindBufferMemory(devA.device, bufA, exported, 0));
    void* mapA = nullptr;
    VK_CHECK(vkMapMemory(devA.device, exported, 0, VK_WHOLE_SIZE, 0, &mapA));
    EXPECT(fill_pattern(mapA, kSize, 0x31), "map pattern written");

    int fd1 = -1, fd2 = -1;
    EXPECT_RESULT(
        export_fd(devA.device, exported,
                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &fd1),
        VK_SUCCESS, "first vkGetMemoryFdKHR");
    EXPECT_RESULT(
        export_fd(devA.device, exported,
                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &fd2),
        VK_SUCCESS, "second vkGetMemoryFdKHR");
    EXPECT(fd1 >= 0 && fd2 >= 0 && fd1 != fd2,
           "multiple exports produce distinct fds");
    if (fd1 >= 0) {
        const int fdflags = fcntl(fd1, F_GETFD);
        EXPECT(fdflags >= 0 && (fdflags & FD_CLOEXEC) != 0,
               "exported fd has FD_CLOEXEC");
        struct stat st{};
        EXPECT(fstat(fd1, &st) == 0 && st.st_size == (off_t)kSize,
               "exported fd size equals allocationSize");
        int dupfd = dup(fd1);
        EXPECT(dupfd >= 0 && fd_is_open(dupfd),
               "exported fd can be duplicated");
        if (dupfd >= 0) {
            VkDeviceMemory dup_import = VK_NULL_HANDLE;
            EXPECT_RESULT(import_fd(
                              devA.device, dupfd, kSize,
                              VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0,
                              0, &dup_import),
                          VK_SUCCESS, "duplicated fd imported");
            if (dup_import) {
                const BudgetSnapshot b = query_budget(phys);
                EXPECT(b.usage == base_budget.usage + 2 * kSize &&
                           b.usage <= b.budget,
                       "exported and imported allocations both count in heap "
                       "usage");
                void* p = nullptr;
                EXPECT_RESULT(vkMapMemory(devA.device, dup_import, 0,
                                          VK_WHOLE_SIZE, 0, &p),
                              VK_SUCCESS, "duplicated import maps");
                EXPECT(check_pattern(p, kSize, 0x31),
                       "duplicated import observes shared bytes");
                if (p) vkUnmapMemory(devA.device, dup_import);
                vkFreeMemory(devA.device, dup_import, nullptr);
                EXPECT(query_budget(phys).usage ==
                           base_budget.usage + kSize,
                       "freeing imported allocation decreases heap usage");
            }
        }
    }
    if (fd2 >= 0) close(fd2);

    {
        int fd = -1;
        EXPECT_RESULT(
            export_fd(devA.device, exported,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "DMA_BUF export request rejected");
        EXPECT_RESULT(
            export_fd(devA.device, exported,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT, &fd),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "OPAQUE_WIN32 export request rejected");
    }
    {
        VkDeviceMemory bad = VK_NULL_HANDLE;
        EXPECT_RESULT(
            allocate_exportable(
                devA.device, kSize,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, 0, 0, &bad),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "DMA_BUF export allocation rejected");
        EXPECT_RESULT(
            allocate_exportable(
                devA.device, kSize,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT, 0, 0, &bad),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "OPAQUE_WIN32 export allocation rejected");
    }

    // Query properties validation and invalid fds.
    if (fd1 >= 0) {
        VkMemoryFdPropertiesKHR props{};
        props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
        EXPECT_RESULT(
            vkGetMemoryFdPropertiesKHR(
                devA.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, fd1,
                &props),
            VK_ERROR_INVALID_EXTERNAL_HANDLE,
            "vkGetMemoryFdPropertiesKHR rejects OPAQUE_FD handle type");
        EXPECT_RESULT(
            vkGetMemoryFdPropertiesKHR(
                devA.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                fd1, &props),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "vkGetMemoryFdPropertiesKHR rejects unsupported DMA_BUF");
        EXPECT_RESULT(
            vkGetMemoryFdPropertiesKHR(
                devA.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                -1, &props),
            VK_ERROR_FEATURE_NOT_PRESENT,
            "DMA_BUF properties query gated before fd validation");
    }
    {
        VkMemoryFdPropertiesKHR props{};
        props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
        EXPECT_RESULT(
            vkGetMemoryFdPropertiesKHR(
                devA.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                -1, &props),
            VK_ERROR_INVALID_EXTERNAL_HANDLE,
            "negative fd properties rejected");
        int pipefd[2] = {-1, -1};
        if (pipe(pipefd) == 0) {
            EXPECT_RESULT(
                vkGetMemoryFdPropertiesKHR(
                    devA.device,
                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, pipefd[0],
                    &props),
                VK_ERROR_INVALID_EXTERNAL_HANDLE,
                "pipe fd properties rejected");
            close(pipefd[0]);
            close(pipefd[1]);
        }
    }

    // Import mismatch and ownership: failed imports leave the fd open.
    if (fd1 >= 0) {
        int dupfd = dup(fd1);
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT_RESULT(import_fd(devA.device, dupfd, kSize * 2,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                0, 0, &mem),
                      VK_ERROR_INVALID_EXTERNAL_HANDLE,
                      "import allocationSize mismatch rejected");
        EXPECT(fd_is_open(dupfd),
               "failed import leaves fd ownership with the application");
        if (dupfd >= 0) close(dupfd);
        dupfd = dup(fd1);
        EXPECT_RESULT(import_fd(devA.device, dupfd, kSize,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                                0, 0, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "import unsupported handle type rejected");
        EXPECT(fd_is_open(dupfd),
               "unsupported-handle import preserves fd ownership");
        if (dupfd >= 0) close(dupfd);
        EXPECT_RESULT(import_fd(devA.device, -1, kSize,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                0, 0, &mem),
                      VK_ERROR_INVALID_EXTERNAL_HANDLE,
                      "import negative fd rejected");
        int pipefd[2] = {-1, -1};
        if (pipe(pipefd) == 0) {
            EXPECT_RESULT(import_fd(
                              devA.device, pipefd[0], kSize,
                              VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0,
                              0, &mem),
                          VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "import pipe fd rejected");
            close(pipefd[0]);
            close(pipefd[1]);
        }
        int closed_fd = dup(fd1);
        if (closed_fd >= 0) close(closed_fd);
        EXPECT_RESULT(import_fd(devA.device, closed_fd, kSize,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                0, 0, &mem),
                      VK_ERROR_INVALID_EXTERNAL_HANDLE,
                      "import closed fd rejected");
    }

    // Malformed pNext / device masks / dedicated allocation validation.
    {
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = 256;
        ai.memoryTypeIndex = 0;
        VkBaseInStructure bad{};
        bad.sType = static_cast<VkStructureType>(0x7fff0003);
        ai.pNext = &bad;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT_RESULT(vkAllocateMemory(devA.device, &ai, nullptr, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown allocate-memory pNext rejected");

        VkExportMemoryAllocateInfo exp{};
        exp.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
        exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        exp.pNext = &exp;
        ai.pNext = &exp;
        EXPECT_RESULT(vkAllocateMemory(devA.device, &ai, nullptr, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "duplicate export allocate info rejected");

        VkMemoryAllocateFlagsInfo fl{};
        fl.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        fl.flags = VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT;
        fl.deviceMask = 2;
        ai.pNext = &fl;
        EXPECT_RESULT(vkAllocateMemory(devA.device, &ai, nullptr, &mem),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "multi-device mask rejected");
        fl.deviceMask = 1;
        EXPECT_RESULT(vkAllocateMemory(devA.device, &ai, nullptr, &mem),
                      VK_SUCCESS, "single-device mask accepted");
        if (mem) vkFreeMemory(devA.device, mem, nullptr);
        fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        ai.pNext = &fl;
        EXPECT_RESULT(vkAllocateMemory(devA.device, &ai, nullptr, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported allocate flags rejected");

        VkMemoryDedicatedAllocateInfo ded{};
        ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        ded.buffer = bufA;
        ded.image = VK_NULL_HANDLE;
        ai.pNext = &ded;
        ai.allocationSize = 2048;
        EXPECT_RESULT(vkAllocateMemory(devA.device, &ai, nullptr, &mem),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "dedicated allocation size mismatch rejected");
        ai.allocationSize = kSize;
        VkImage dummy_img = VK_NULL_HANDLE;
        VK_CHECK(create_external_image(devA.device, VK_FORMAT_R8G8B8A8_UNORM,
                                       4, 4, &dummy_img));
        ded.image = dummy_img;
        EXPECT_RESULT(vkAllocateMemory(devA.device, &ai, nullptr, &mem),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "dedicated allocation both image+buffer rejected");
        vkDestroyImage(devA.device, dummy_img, nullptr);
    }

    // VK_EXT_memory_priority composes with export, dedicated and import
    // chains; the hint is stored and invalid priorities fail before any
    // budget reservation or fd ownership transfer.
    {
        const VkDeviceSize kPSize = 4096;
        const BudgetSnapshot base = query_budget(phys);
        VkBuffer pbuf = VK_NULL_HANDLE;
        VK_CHECK(create_external_buffer(
            devA.device, kPSize,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            &pbuf));
        VkMemoryPriorityAllocateInfoEXT pri{};
        pri.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
        pri.priority = 0.8f;
        VkExportMemoryAllocateInfo exp{};
        exp.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
        exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkMemoryDedicatedAllocateInfo ded{};
        ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        ded.buffer = pbuf;
        pri.pNext = &exp;
        exp.pNext = &ded;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.pNext = &pri;
        ai.allocationSize = kPSize;
        ai.memoryTypeIndex = 0;
        VkDeviceMemory pmem = VK_NULL_HANDLE;
        EXPECT_RESULT(vkAllocateMemory(devA.device, &ai, nullptr, &pmem),
                      VK_SUCCESS,
                      "dedicated exportable allocation with priority "
                      "accepted");
        if (pmem) {
            float stored = -1.0f;
            EXPECT_RESULT(
                aurora_icd_test_get_memory_priority(devA.device, pmem,
                                                    &stored),
                VK_SUCCESS, "priority readback hook succeeds");
            EXPECT(stored == 0.8f,
                   "combined external/dedicated allocation stores priority");
            EXPECT(query_budget(phys).usage == base.usage + kPSize,
                   "priority external allocation counts in heap usage");
            VK_CHECK(vkBindBufferMemory(devA.device, pbuf, pmem, 0));
            void* mapped = nullptr;
            VK_CHECK(vkMapMemory(devA.device, pmem, 0, VK_WHOLE_SIZE, 0,
                                 &mapped));
            EXPECT(fill_pattern(mapped, kPSize, 0x5a) &&
                       check_pattern(mapped, kPSize, 0x5a),
                   "priority exportable allocation maps payload");
            if (mapped) vkUnmapMemory(devA.device, pmem);
            int pfd = -1;
            EXPECT_RESULT(
                export_fd(devA.device, pmem,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                          &pfd),
                VK_SUCCESS,
                "combined priority export returns opaque fd");
            if (pfd >= 0) {
                VkDeviceMemory impmem = VK_NULL_HANDLE;
                VkMemoryPriorityAllocateInfoEXT ipri{};
                ipri.sType =
                    VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
                ipri.priority = 0.2f;
                VkImportMemoryFdInfoKHR imp{};
                imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
                imp.handleType =
                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
                imp.fd = dup(pfd);
                ipri.pNext = &imp;
                VkMemoryAllocateInfo iai{};
                iai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                iai.pNext = &ipri;
                iai.allocationSize = kPSize;
                iai.memoryTypeIndex = 0;
                EXPECT_RESULT(
                    vkAllocateMemory(devB.device, &iai, nullptr, &impmem),
                    VK_SUCCESS,
                    "import chain with priority accepted on second device");
                if (impmem) {
                    float istored = -1.0f;
                    EXPECT_RESULT(
                        aurora_icd_test_get_memory_priority(
                            devB.device, impmem, &istored),
                        VK_SUCCESS,
                        "imported priority readback hook succeeds");
                    EXPECT(istored == 0.2f,
                           "imported allocation stores its own priority");
                    vkFreeMemory(devB.device, impmem, nullptr);
                } else if (imp.fd >= 0) {
                    close(imp.fd);
                }
                close(pfd);
            }
            vkFreeMemory(devA.device, pmem, nullptr);
        }
        EXPECT(query_budget(phys).usage == base.usage,
               "combined priority external allocation frees to baseline");

        // Invalid priority with an export chain must fail before creating
        // memory, leaking heap usage, or touching fd ownership.
        pri.priority = 1.5f;
        VkDeviceMemory badmem = VK_NULL_HANDLE;
        EXPECT_RESULT(vkAllocateMemory(devA.device, &ai, nullptr, &badmem),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "invalid priority with export chain rejected");
        EXPECT(badmem == VK_NULL_HANDLE &&
                   query_budget(phys).usage == base.usage,
               "invalid combined priority allocation leaks no state");
        vkDestroyBuffer(devA.device, pbuf, nullptr);
    }

    // Standard file created outside Vulkan, imported with OPAQUE_FD.
    {
        char tmpl[] = "/tmp/aurora-ext-test-XXXXXX";
        int ffd = mkstemp(tmpl);
        EXPECT(ffd >= 0, "temporary external file created");
        if (ffd >= 0) {
            unlink(tmpl);
            const size_t sz = 4096;
            std::vector<uint8_t> data(sz);
            for (size_t i = 0; i < sz; ++i)
                data[i] = static_cast<uint8_t>(0x80 + (i * 7u));
            EXPECT(ftruncate(ffd, static_cast<off_t>(sz)) == 0 &&
                       pwrite(ffd, data.data(), sz, 0) ==
                           static_cast<ssize_t>(sz),
                   "external file populated");
            VkDeviceMemory mem = VK_NULL_HANDLE;
            EXPECT_RESULT(import_fd(devA.device, ffd, sz,
                                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                    0, 0, &mem),
                          VK_SUCCESS, "regular file OPAQUE_FD imported");
            if (mem) {
                void* p = nullptr;
                EXPECT_RESULT(vkMapMemory(devA.device, mem, 0, VK_WHOLE_SIZE,
                                          0, &p),
                              VK_SUCCESS, "file import map");
                EXPECT(p && std::memcmp(p, data.data(), sz) == 0,
                       "file import preserves payload");
                if (p) {
                    dump_bytes(dump, p, 64);
                    vkUnmapMemory(devA.device, mem);
                }
                vkFreeMemory(devA.device, mem, nullptr);
            }
        }
    }

    // Import + export in one allocation: re-export of the imported payload
    // is allowed because externalMemoryProperties reports OPAQUE_FD in
    // exportFromImportedHandleTypes.
    {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT_RESULT(
            allocate_exportable(devA.device, kSize,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                0, 0, &mem),
            VK_SUCCESS, "import+export source allocation");
        if (mem) {
            int src_fd = -1;
            EXPECT_RESULT(
                export_fd(devA.device, mem,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                          &src_fd),
                VK_SUCCESS, "import+export source fd");
            VkDeviceMemory ie_mem = VK_NULL_HANDLE;
            if (src_fd >= 0) {
                VkImportMemoryFdInfoKHR imp{};
                imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
                imp.handleType =
                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
                imp.fd = src_fd;
                VkExportMemoryAllocateInfo exp{};
                exp.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
                exp.pNext = &imp;
                exp.handleTypes =
                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
                VkMemoryAllocateInfo ai{};
                ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                ai.pNext = &exp;
                ai.allocationSize = kSize;
                ai.memoryTypeIndex = 0;
                EXPECT_RESULT(
                    vkAllocateMemory(devA.device, &ai, nullptr, &ie_mem),
                    VK_SUCCESS, "import+export allocation succeeds");
                if (ie_mem) {
                    void* p = nullptr;
                    EXPECT_RESULT(vkMapMemory(devA.device, ie_mem, 0,
                                              VK_WHOLE_SIZE, 0, &p),
                                  VK_SUCCESS, "import+export map");
                    if (p) {
                        fill_pattern(p, kSize, 0x44);
                        vkUnmapMemory(devA.device, ie_mem);
                    }
                    void* srcp = nullptr;
                    EXPECT_RESULT(vkMapMemory(devA.device, mem, 0, kSize, 0,
                                              &srcp),
                                  VK_SUCCESS, "import+export source map");
                    if (srcp) {
                        EXPECT(check_pattern(srcp, kSize, 0x44),
                               "imported+exported write reaches source mapping");
                        vkUnmapMemory(devA.device, mem);
                    }
                    int re_fd = -1;
                    EXPECT_RESULT(
                        export_fd(devA.device, ie_mem,
                                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                  &re_fd),
                        VK_SUCCESS, "re-export imported+exportable memory");
                    if (re_fd >= 0) close(re_fd);
                    vkFreeMemory(devA.device, ie_mem, nullptr);
                }
            }
            vkFreeMemory(devA.device, mem, nullptr);
        }
    }

    // Import/export lifecycle: payload survives destruction of exporting
    // memory object while an exported fd remains open.
    {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT_RESULT(
            allocate_exportable(devA.device, 4096,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                0, 0, &mem),
            VK_SUCCESS, "lifecycle export memory");
        if (mem) {
            void* p = nullptr;
            if (vkMapMemory(devA.device, mem, 0, VK_WHOLE_SIZE, 0, &p) ==
                VK_SUCCESS) {
                fill_pattern(p, 4096, 0x5c);
                vkUnmapMemory(devA.device, mem);
            }
            int lfd = -1;
            EXPECT_RESULT(
                export_fd(devA.device, mem,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &lfd),
                VK_SUCCESS, "lifecycle export fd");
            vkFreeMemory(devA.device, mem, nullptr);
            if (lfd >= 0) {
                VkDeviceMemory imported = VK_NULL_HANDLE;
                EXPECT_RESULT(import_fd(
                                  devA.device, lfd, 4096,
                                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                  0, 0, &imported),
                              VK_SUCCESS,
                              "exported fd imported after exporter destroyed");
                if (imported) {
                    void* q = nullptr;
                    EXPECT_RESULT(vkMapMemory(devA.device, imported, 0,
                                              VK_WHOLE_SIZE, 0, &q),
                                  VK_SUCCESS, "lifecycle import map");
                    EXPECT(check_pattern(q, 4096, 0x5c),
                           "payload survives exporter destruction");
                    if (q) {
                        dump_bytes(dump, q, 64);
                        vkUnmapMemory(devA.device, imported);
                    }
                    vkFreeMemory(devA.device, imported, nullptr);
                }
            }
        }
    }

    // Dedicated allocation and bind constraints.
    VkBuffer bufDed = VK_NULL_HANDLE;
    VkBuffer bufDed2 = VK_NULL_HANDLE;
    VkDeviceMemory memDed = VK_NULL_HANDLE;
    VK_CHECK(create_external_buffer(
        devA.device, 512,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        &bufDed));
    VK_CHECK(create_external_buffer(
        devA.device, 512,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        &bufDed2));
    EXPECT_RESULT(
        allocate_exportable(devA.device, 512,
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                            bufDed, 0, &memDed),
        VK_SUCCESS, "dedicated export allocation");
    VK_CHECK(vkBindBufferMemory(devA.device, bufDed, memDed, 0));
    {
        int dfd = -1;
        EXPECT_RESULT(
            export_fd(devA.device, memDed,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &dfd),
            VK_SUCCESS, "dedicated export fd");
        if (dfd >= 0) {
            VkDeviceMemory memB = VK_NULL_HANDLE;
            EXPECT_RESULT(import_fd(
                              devA.device, dfd, 512,
                              VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                              bufDed2, 0, &memB),
                          VK_SUCCESS, "dedicated import with matching buffer");
            if (memB) {
                EXPECT_RESULT(
                    vkBindBufferMemory(devA.device, bufDed2, memB, 0),
                    VK_SUCCESS, "dedicated import binds intended buffer");
                VkBuffer other = VK_NULL_HANDLE;
                if (create_external_buffer(
                        devA.device, 512,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &other) ==
                    VK_SUCCESS) {
                    EXPECT_RESULT(
                        vkBindBufferMemory(devA.device, other, memB, 0),
                        VK_ERROR_INVALID_EXTERNAL_HANDLE,
                        "dedicated memory rejects binding another buffer");
                    vkDestroyBuffer(devA.device, other, nullptr);
                }
                vkFreeMemory(devA.device, memB, nullptr);
            }
        }
    }

    // Bind-memory device group validation.
    {
        VkBuffer gb = VK_NULL_HANDLE;
        VkDeviceMemory gm = VK_NULL_HANDLE;
        VK_CHECK(create_external_buffer(
            devA.device, 256,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &gb));
        VK_CHECK(allocate_normal(devA.device, 256, &gm));
        uint32_t idx_pb[2] = {0, 1};
        VkBindBufferMemoryDeviceGroupInfo dg{};
        dg.sType =
            VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_DEVICE_GROUP_INFO;
        dg.deviceIndexCount = 2;
        dg.pDeviceIndices = idx_pb;
        VkBindBufferMemoryInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        bi.pNext = &dg;
        bi.buffer = gb;
        bi.memory = gm;
        bi.memoryOffset = 0;
        EXPECT_RESULT(vkBindBufferMemory2(devA.device, 1, &bi),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "multi-device bind index list rejected");
        dg.deviceIndexCount = 1;
        idx_pb[0] = 1;
        EXPECT_RESULT(vkBindBufferMemory2(devA.device, 1, &bi),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "non-zero bind device index rejected");
        idx_pb[0] = 0;
        EXPECT_RESULT(vkBindBufferMemory2(devA.device, 1, &bi), VK_SUCCESS,
                      "single-device bind index accepted");
        VkBaseInStructure bad{};
        bad.sType = static_cast<VkStructureType>(0x7fff0004);
        bi.pNext = &bad;
        EXPECT_RESULT(vkBindBufferMemory2(devA.device, 1, &bi),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown bind pNext rejected");
        vkFreeMemory(devA.device, gm, nullptr);
        vkDestroyBuffer(devA.device, gb, nullptr);
    }

    // External handle type compatibility on bind and external image initial
    // layout validation.
    {
        VkBuffer plain_buf = VK_NULL_HANDLE;
        VkDeviceSize plain_size = 256;
        VkBufferCreateInfo pbi{};
        pbi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        pbi.size = plain_size;
        pbi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        pbi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(devA.device, &pbi, nullptr, &plain_buf));
        VkDeviceMemory ext_mem = VK_NULL_HANDLE;
        EXPECT_RESULT(allocate_exportable(
                          devA.device, plain_size,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0, 0,
                          &ext_mem),
                      VK_SUCCESS, "external memory for bind compatibility");
        if (ext_mem) {
            EXPECT_RESULT(
                vkBindBufferMemory(devA.device, plain_buf, ext_mem, 0),
                VK_ERROR_INVALID_EXTERNAL_HANDLE,
                "external memory cannot bind a non-external buffer");
            vkFreeMemory(devA.device, ext_mem, nullptr);
        }
        vkDestroyBuffer(devA.device, plain_buf, nullptr);

        VkExternalMemoryImageCreateInfo eii{};
        eii.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
        eii.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkImageCreateInfo bad_ii{};
        bad_ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        bad_ii.pNext = &eii;
        bad_ii.imageType = VK_IMAGE_TYPE_2D;
        bad_ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        bad_ii.extent = {8, 8, 1};
        bad_ii.mipLevels = 1;
        bad_ii.arrayLayers = 1;
        bad_ii.samples = VK_SAMPLE_COUNT_1_BIT;
        bad_ii.tiling = VK_IMAGE_TILING_LINEAR;
        bad_ii.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        bad_ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        bad_ii.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkImage bad_img = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateImage(devA.device, &bad_ii, nullptr, &bad_img),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "external image requires UNDEFINED initialLayout");
    }

    // Cross-device shared backing via a second VkDevice.
    VkBuffer bufB = VK_NULL_HANDLE;
    VkDeviceMemory memB = VK_NULL_HANDLE;
    void* mapB = nullptr;
    if (fd1 >= 0) {
        EXPECT_RESULT(
            import_fd(devB.device, fd1, kSize,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0, 0,
                      &memB),
            VK_SUCCESS, "second device imports exported fd");
        fd1 = -1;  // ownership transferred on success
        if (memB) {
            EXPECT_RESULT(vkMapMemory(devB.device, memB, 0, VK_WHOLE_SIZE, 0,
                                      &mapB),
                          VK_SUCCESS, "second device maps imported memory");
            EXPECT(check_pattern(mapB, kSize, 0x31),
                   "second device observes shared payload");
            if (mapB) {
                fill_pattern(mapB, kSize, 0x77);
                EXPECT(check_pattern(mapA, kSize, 0x77),
                       "writes through second device visible on first");
                fill_pattern(mapA, kSize, 0x31);
                EXPECT(check_pattern(mapB, kSize, 0x31),
                       "writes through first visible on second");
            }
            VK_CHECK(create_external_buffer(
                devB.device, kSize,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                &bufB));
            VK_CHECK(vkBindBufferMemory(devB.device, bufB, memB, 0));
        }
    }
    if (fd1 >= 0) close(fd1);

    // Compute dispatch on device A reading/writing exported/imported buffers.
    VkBuffer ca = VK_NULL_HANDLE, cb = VK_NULL_HANDLE, cc = VK_NULL_HANDLE;
    VkBuffer cc2 = VK_NULL_HANDLE;
    VkDeviceMemory ma = VK_NULL_HANDLE, mb = VK_NULL_HANDLE, mc = VK_NULL_HANDLE;
    VkDeviceMemory mc2 = VK_NULL_HANDLE;
    void* pma = nullptr;
    void* pmb = nullptr;
    void* pmc = nullptr;
    void* pmc2 = nullptr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const uint32_t kN = 128;
    VK_CHECK(create_external_buffer(
        devA.device, kSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        &ca));
    VK_CHECK(create_external_buffer(
        devA.device, kSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        &cb));
    VK_CHECK(create_external_buffer(
        devA.device, kSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        &cc));
    EXPECT_RESULT(
        allocate_exportable(devA.device, kSize,
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0,
                            0, &ma),
        VK_SUCCESS, "compute input A exportable memory");
    EXPECT_RESULT(
        allocate_exportable(devA.device, kSize,
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0,
                            0, &mb),
        VK_SUCCESS, "compute input B exportable memory");
    EXPECT_RESULT(
        allocate_exportable(devA.device, kSize,
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0,
                            0, &mc),
        VK_SUCCESS, "compute output C exportable memory");
    VK_CHECK(vkBindBufferMemory(devA.device, ca, ma, 0));
    VK_CHECK(vkBindBufferMemory(devA.device, cb, mb, 0));
    VK_CHECK(vkBindBufferMemory(devA.device, cc, mc, 0));
    VK_CHECK(vkMapMemory(devA.device, ma, 0, VK_WHOLE_SIZE, 0, &pma));
    VK_CHECK(vkMapMemory(devA.device, mb, 0, VK_WHOLE_SIZE, 0, &pmb));
    VK_CHECK(vkMapMemory(devA.device, mc, 0, VK_WHOLE_SIZE, 0, &pmc));
    for (uint32_t i = 0; i < kN; ++i) {
        const float fa = static_cast<float>(i);
        const float fb = static_cast<float>(2 * i + 1);
        std::memcpy(static_cast<float*>(pma) + i, &fa, 4);
        std::memcpy(static_cast<float*>(pmb) + i, &fb, 4);
    }
    // Import the output memory into device B so the RTL compute result must
    // land in memory shared with a second device.
    {
        int cfd = -1;
        EXPECT_RESULT(
            export_fd(devA.device, mc,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &cfd),
            VK_SUCCESS, "export compute output memory");
        if (cfd >= 0) {
            EXPECT_RESULT(
                import_fd(devB.device, cfd, kSize,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0, 0,
                          &mc2),
                VK_SUCCESS, "import compute output on second device");
            if (mc2) {
                VK_CHECK(create_external_buffer(
                    devB.device, kSize,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    &cc2));
                VK_CHECK(vkBindBufferMemory(devB.device, cc2, mc2, 0));
                EXPECT_RESULT(vkMapMemory(devB.device, mc2, 0, VK_WHOLE_SIZE,
                                          0, &pmc2),
                              VK_SUCCESS, "map imported compute output");
            }
        }
    }
    CHECK_TRUE(create_vecadd_pipeline(devA.device, spv_path, &layout, &dsl,
                                      &dpool, &dset, &pipeline));
    auto write_buf = [&](uint32_t binding, VkBuffer buffer) {
        VkDescriptorBufferInfo dbi{buffer, 0, kSize};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = dset;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(devA.device, 1, &w, 0, nullptr);
    };
    write_buf(0, ca);
    write_buf(1, cb);
    write_buf(2, cc);
    vkResetCommandBuffer(devA.cb, 0);
    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VK_CHECK(vkBeginCommandBuffer(devA.cb, &cbi));
    vkCmdBindPipeline(devA.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(devA.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &dset, 0, nullptr);
    uint32_t pc[2] = {kN, 0x3f800000u};  // n=128, scale=1.0f
    vkCmdPushConstants(devA.cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof pc, pc);
    vkCmdDispatch(devA.cb, 2, 1, 1);
    VK_CHECK(vkEndCommandBuffer(devA.cb));
    CHECK_TRUE(submit_and_wait(devA));

    bool compute_ok = true;
    std::vector<uint32_t> compute_words(kN);
    for (uint32_t i = 0; i < kN; ++i) {
        float got = 0.0f;
        const float want = static_cast<float>(3u * i + 1u);
        std::memcpy(&got, static_cast<float*>(pmc) + i, 4);
        uint32_t got_bits = 0, want_bits = 0;
        std::memcpy(&got_bits, &got, 4);
        std::memcpy(&want_bits, &want, 4);
        compute_words[i] = got_bits;
        if (got_bits != want_bits) compute_ok = false;
    }
    EXPECT(compute_ok, "exported/imported buffer compute result exact");
    if (pmc2) {
        EXPECT(std::memcmp(pmc, pmc2, kN * 4) == 0,
               "second device sees compute output through imported memory");
    }
    dump_bytes(dump, compute_words.data(), compute_words.size() * 4);

    // Cross-device external image transfer/copy.
    {
        const uint32_t iw = 8, ih = 8;
        const size_t ibytes = iw * ih * 4;
        VkImage imgA = VK_NULL_HANDLE;
        VkImage imgB = VK_NULL_HANDLE;
        VkDeviceMemory imA = VK_NULL_HANDLE;
        VkDeviceMemory imB = VK_NULL_HANDLE;
        VkBuffer src = VK_NULL_HANDLE, dst = VK_NULL_HANDLE;
        VkDeviceMemory src_mem = VK_NULL_HANDLE, dst_mem = VK_NULL_HANDLE;
        void* src_map = nullptr;
        void* dst_map = nullptr;
        void* im_map = nullptr;
        EXPECT_RESULT(create_external_image(
                          devA.device, VK_FORMAT_R8G8B8A8_UNORM, iw, ih,
                          &imgA),
                      VK_SUCCESS, "external image A created");
        VkMemoryRequirements ireq{};
        vkGetImageMemoryRequirements(devA.device, imgA, &ireq);
        EXPECT(ireq.memoryTypeBits == 1 && ireq.size == ibytes,
               "external image requirements exact");
        EXPECT_RESULT(
            allocate_exportable(devA.device, ireq.size,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                0, 0, &imA),
            VK_SUCCESS, "external image A exportable memory");
        VK_CHECK(vkBindImageMemory(devA.device, imgA, imA, 0));
        int ifd = -1;
        EXPECT_RESULT(
            export_fd(devA.device, imA,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &ifd),
            VK_SUCCESS, "export image memory fd");
        EXPECT_RESULT(create_external_image(
                          devB.device, VK_FORMAT_R8G8B8A8_UNORM, iw, ih,
                          &imgB),
                      VK_SUCCESS, "external image B created on second device");
        if (ifd >= 0) {
            EXPECT_RESULT(
                import_fd(devB.device, ifd, ireq.size,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0, 0,
                          &imB),
                VK_SUCCESS, "import image memory on second device");
            if (imB) {
                VK_CHECK(vkBindImageMemory(devB.device, imgB, imB, 0));
                VK_CHECK(vkMapMemory(devB.device, imB, 0, VK_WHOLE_SIZE, 0,
                                     &im_map));
            }
        }
        VK_CHECK(create_external_buffer(
            devA.device, ibytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &src));
        VK_CHECK(create_external_buffer(
            devB.device, ibytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            &dst));
        VK_CHECK(allocate_normal(devA.device, ibytes, &src_mem));
        VK_CHECK(allocate_normal(devB.device, ibytes, &dst_mem));
        VK_CHECK(vkBindBufferMemory(devA.device, src, src_mem, 0));
        VK_CHECK(vkBindBufferMemory(devB.device, dst, dst_mem, 0));
        VK_CHECK(vkMapMemory(devA.device, src_mem, 0, VK_WHOLE_SIZE, 0,
                             &src_map));
        VK_CHECK(vkMapMemory(devB.device, dst_mem, 0, VK_WHOLE_SIZE, 0,
                             &dst_map));
        for (size_t i = 0; i < ibytes; ++i)
            static_cast<uint8_t*>(src_map)[i] =
                static_cast<uint8_t>((i * 13u + 5u) & 0xffu);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {iw, ih, 1};
        vkResetCommandBuffer(devA.cb, 0);
        VK_CHECK(vkBeginCommandBuffer(devA.cb, &cbi));
        vkCmdCopyBufferToImage(devA.cb, src, imgA,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        VK_CHECK(vkEndCommandBuffer(devA.cb));
        CHECK_TRUE(submit_and_wait(devA));
        vkResetCommandBuffer(devB.cb, 0);
        VK_CHECK(vkBeginCommandBuffer(devB.cb, &cbi));
        vkCmdCopyImageToBuffer(devB.cb, imgB, VK_IMAGE_LAYOUT_GENERAL, dst,
                               1, &region);
        VK_CHECK(vkEndCommandBuffer(devB.cb));
        CHECK_TRUE(submit_and_wait(devB));
        bool image_ok = true;
        for (size_t i = 0; i < ibytes; ++i) {
            if (static_cast<uint8_t*>(dst_map)[i] !=
                static_cast<uint8_t>((i * 13u + 5u) & 0xffu)) {
                image_ok = false;
                break;
            }
            if (im_map && static_cast<uint8_t*>(im_map)[i] !=
                              static_cast<uint8_t>((i * 13u + 5u) & 0xffu)) {
                image_ok = false;
                break;
            }
        }
        EXPECT(image_ok,
               "external image buffer->image->buffer copy visible across devices");
        dump_bytes(dump, dst_map, ibytes);
        if (pmc2) dump_bytes(dump, pmc2, 64);
        if (src_map) vkUnmapMemory(devA.device, src_mem);
        if (dst_map) vkUnmapMemory(devB.device, dst_mem);
        vkDestroyBuffer(devA.device, src, nullptr);
        vkDestroyBuffer(devB.device, dst, nullptr);
        vkFreeMemory(devA.device, src_mem, nullptr);
        vkFreeMemory(devB.device, dst_mem, nullptr);
        vkDestroyImage(devA.device, imgA, nullptr);
        vkDestroyImage(devB.device, imgB, nullptr);
        if (im_map) vkUnmapMemory(devB.device, imB);
        vkFreeMemory(devB.device, imB, nullptr);
        vkFreeMemory(devA.device, imA, nullptr);
    }

    // Same-device alias: two buffers bound to two imports of one shared fd
    // must observe each other's stores (also exercises SimBackend alias
    // placement under the RTL differential).
    {
        VkDeviceMemory alias_export = VK_NULL_HANDLE;
        EXPECT_RESULT(
            allocate_exportable(devA.device, 4096,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                0, 0, &alias_export),
            VK_SUCCESS, "alias export memory");
        int afd1 = -1, afd2 = -1;
        EXPECT_RESULT(
            export_fd(devA.device, alias_export,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &afd1),
            VK_SUCCESS, "alias export fd1");
        EXPECT_RESULT(
            export_fd(devA.device, alias_export,
                      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, &afd2),
            VK_SUCCESS, "alias export fd2");
        VkDeviceMemory alias_m1 = VK_NULL_HANDLE, alias_m2 = VK_NULL_HANDLE;
        if (afd1 >= 0 && afd2 >= 0) {
            EXPECT_RESULT(
                import_fd(devA.device, afd1, 4096,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0, 0,
                          &alias_m1),
                VK_SUCCESS, "alias import 1");
            EXPECT_RESULT(
                import_fd(devA.device, afd2, 4096,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, 0, 0,
                          &alias_m2),
                VK_SUCCESS, "alias import 2");
            void* ap1 = nullptr;
            void* ap2 = nullptr;
            if (alias_m1 && alias_m2 &&
                vkMapMemory(devA.device, alias_m1, 0, VK_WHOLE_SIZE, 0, &ap1) ==
                    VK_SUCCESS &&
                vkMapMemory(devA.device, alias_m2, 0, VK_WHOLE_SIZE, 0, &ap2) ==
                    VK_SUCCESS) {
                fill_pattern(ap1, 4096, 0x2a);
                EXPECT(check_pattern(ap2, 4096, 0x2a),
                       "same-device alias imports observe shared bytes");
                if (ap1) vkUnmapMemory(devA.device, alias_m1);
                if (ap2) vkUnmapMemory(devA.device, alias_m2);
            }
        }
        if (afd1 >= 0) close(afd1);
        if (afd2 >= 0) close(afd2);
        if (alias_m1) vkFreeMemory(devA.device, alias_m1, nullptr);
        if (alias_m2) vkFreeMemory(devA.device, alias_m2, nullptr);
        if (alias_export) vkFreeMemory(devA.device, alias_export, nullptr);
    }

    // VK_KHR_map_memory2 interoperability with OPAQUE_FD import/export and
    // the heap budget: map2 writes are visible through a legacy-mapped
    // import, and unmap2 clears legacy and *2 mappings interchangeably.
    {
        const VkDeviceSize kM2Size = 4096;
        const BudgetSnapshot b0 = query_budget(phys);
        VkDeviceMemory ex = VK_NULL_HANDLE;
        EXPECT_RESULT(
            allocate_exportable(devA.device, kM2Size,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                                0, 0, &ex),
            VK_SUCCESS, "map2 external source allocation");
        int m2fd = -1;
        if (ex) {
            EXPECT_RESULT(
                export_fd(devA.device, ex,
                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                          &m2fd),
                VK_SUCCESS, "map2 external source fd");
        }
        VkDeviceMemory im = VK_NULL_HANDLE;
        if (m2fd >= 0) {
            EXPECT_RESULT(import_fd(
                              devA.device, m2fd, kM2Size,
                              VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                              0, 0, &im),
                          VK_SUCCESS, "map2 external import");
            if (im == VK_NULL_HANDLE && fd_is_open(m2fd)) close(m2fd);
        }
        if (ex && im) {
            EXPECT(query_budget(phys).usage == b0.usage + 2 * kM2Size,
                   "map2 external aliases count in heap budget");
            VkMemoryMapInfoKHR mi{};
            mi.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
            mi.memory = ex;
            mi.offset = 64;
            mi.size = 512;
            void* pmap = nullptr;
            EXPECT_RESULT(vkMapMemory2KHR(devA.device, &mi, &pmap),
                          VK_SUCCESS, "map2 on exported memory subrange");
            if (pmap) {
                std::memset(pmap, 0, 512);
                fill_pattern(pmap, 512, 0x63);
                vkUnmapMemory(devA.device, ex);  // legacy unmap of map2 map
            }
            void* impmap = nullptr;
            EXPECT_RESULT(vkMapMemory(devA.device, im, 0, kM2Size, 0, &impmap),
                          VK_SUCCESS, "legacy map of imported alias");
            if (impmap) {
                EXPECT(check_pattern(static_cast<uint8_t*>(impmap) + 64,
                                     512, 0x63),
                       "map2 exported write visible in legacy imported map");
                fill_pattern(static_cast<uint8_t*>(impmap) + 1024, 256, 0x2d);
                VkMemoryUnmapInfoKHR ui{};
                ui.sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR;
                ui.memory = im;
                EXPECT_RESULT(vkUnmapMemory2KHR(devA.device, &ui),
                              VK_SUCCESS, "unmap2 clears legacy imported map");
            }
            VkMemoryMapInfoKHR im_mi{};
            im_mi.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
            im_mi.memory = im;
            im_mi.offset = 1024;
            im_mi.size = 256;
            void* readback = nullptr;
            EXPECT_RESULT(vkMapMemory2KHR(devA.device, &im_mi, &readback),
                          VK_SUCCESS, "map2 readback of legacy write");
            if (readback) {
                EXPECT(check_pattern(readback, 256, 0x2d),
                       "legacy imported write visible through map2");
                vkUnmapMemory(devA.device, im);
            }
        }
        if (im) vkFreeMemory(devA.device, im, nullptr);
        if (ex) vkFreeMemory(devA.device, ex, nullptr);
        EXPECT(query_budget(phys).usage == b0.usage,
               "map2 external aliases free back to baseline");
    }

    // Cleanup compute objects.
    if (pma) vkUnmapMemory(devA.device, ma);
    if (pmb) vkUnmapMemory(devA.device, mb);
    if (pmc) vkUnmapMemory(devA.device, mc);
    if (pmc2) vkUnmapMemory(devB.device, mc2);
    if (pipeline) vkDestroyPipeline(devA.device, pipeline, nullptr);
    if (dpool) vkDestroyDescriptorPool(devA.device, dpool, nullptr);
    if (layout) vkDestroyPipelineLayout(devA.device, layout, nullptr);
    if (dsl) vkDestroyDescriptorSetLayout(devA.device, dsl, nullptr);
    vkDestroyBuffer(devA.device, ca, nullptr);
    vkDestroyBuffer(devA.device, cb, nullptr);
    vkDestroyBuffer(devA.device, cc, nullptr);
    if (cc2) vkDestroyBuffer(devB.device, cc2, nullptr);
    vkFreeMemory(devA.device, ma, nullptr);
    vkFreeMemory(devA.device, mb, nullptr);
    vkFreeMemory(devA.device, mc, nullptr);
    if (mc2) vkFreeMemory(devB.device, mc2, nullptr);

    if (mapB) vkUnmapMemory(devB.device, memB);
    if (bufB) vkDestroyBuffer(devB.device, bufB, nullptr);
    if (memB) vkFreeMemory(devB.device, memB, nullptr);
    if (bufDed2) vkDestroyBuffer(devA.device, bufDed2, nullptr);
    if (memDed) vkFreeMemory(devA.device, memDed, nullptr);
    if (bufDed) vkDestroyBuffer(devA.device, bufDed, nullptr);
    if (mapA) vkUnmapMemory(devA.device, exported);
    if (bufA) vkDestroyBuffer(devA.device, bufA, nullptr);
    if (exported) vkFreeMemory(devA.device, exported, nullptr);
    return true;
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    const bool sim = [] {
        const char* b = std::getenv("AURORA_VK_BACKEND");
        return b && std::strcmp(b, "sim") == 0;
    }();

    test_api_gating();
    EXPECT(aurora_icd_live_objects() == 0,
           "gating checks leave no live ICD objects");

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateInstance(&ici, nullptr, &inst), VK_SUCCESS,
                  "main instance created");
    uint32_t count = 1;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    if (inst) vkEnumeratePhysicalDevices(inst, &count, &phys);
    DeviceCtx devA{}, devB{};
    if (phys) {
        const std::vector<const char*> exts = {
            "VK_KHR_external_memory", "VK_KHR_external_memory_fd",
            "VK_EXT_memory_priority", "VK_KHR_map_memory2"};
        EXPECT(create_device(phys, exts, &devA), "device A created");
        EXPECT(create_device(phys, exts, &devB), "device B created");
    }
    std::vector<uint8_t> dump;
    std::string spv_path;
#ifdef AURORA_SPV_DIR
    spv_path = std::string(AURORA_SPV_DIR) + "/vecadd.spv";
#else
    spv_path = "vecadd.spv";
#endif
    if (phys && devA.device && devB.device) {
        // Process-wide heap usage aggregates live VkDeviceMemory across
        // devices sharing the single physical-device UMA heap.
        EXPECT(query_budget(phys).usage == 0,
               "multi-device budget check starts at zero usage");
        VkDeviceMemory ma = VK_NULL_HANDLE, mb = VK_NULL_HANDLE;
        EXPECT_RESULT(allocate_normal(devA.device, 4096, &ma), VK_SUCCESS,
                      "device A heap-budget allocation succeeds");
        BudgetSnapshot b = query_budget(phys);
        EXPECT(b.usage == 4096 && b.usage <= b.budget,
               "device A allocation counted in heap usage");
        EXPECT_RESULT(allocate_normal(devB.device, 8192, &mb), VK_SUCCESS,
                      "device B heap-budget allocation succeeds");
        b = query_budget(phys);
        EXPECT(b.usage == 4096 + 8192 && b.usage <= b.budget,
               "multi-device live allocations aggregate in heap usage");
        vkFreeMemory(devA.device, ma, nullptr);
        b = query_budget(phys);
        EXPECT(b.usage == 8192, "freeing device A allocation updates usage");
        vkFreeMemory(devB.device, mb, nullptr);
        b = query_budget(phys);
        EXPECT(b.usage == 0, "freeing device B allocation returns usage to 0");
    }
    if (devA.device && devB.device)
        test_queries_and_host(inst, phys, devA, devB, spv_path, &dump);
    if (phys)
        EXPECT(query_budget(phys).usage == 0,
               "external memory test leaves zero live heap usage");
    devB.destroy();
    devA.destroy();
    if (inst) vkDestroyInstance(inst, nullptr);
    EXPECT(aurora_icd_live_objects() == 0,
           "ICD has no live objects after full external-memory test");

    if (const char* out = std::getenv("AURORA_VK_EXTERNAL_OUT")) {
        if (out[0] != '\0') {
            std::ofstream f(out, std::ios::binary);
            if (!f) {
                std::fprintf(stderr, "FAIL: cannot write %s\n", out);
                ++g_failures;
            } else {
                f.write(reinterpret_cast<const char*>(dump.data()),
                        static_cast<std::streamsize>(dump.size()));
            }
        }
    }

    if (g_failures == 0) {
        std::printf("test_external_memory: PASS%s\n",
                    sim ? " (RTL backend)" : "");
        return 0;
    }
    std::fprintf(stderr, "test_external_memory: %d failure(s)\n", g_failures);
    return 1;
}
