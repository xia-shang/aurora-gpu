// Vulkan 1.1 protectedMemory bounded-slice ICD test.
//
// Runs on the host RefBackend and (through run_protected_memory_rtl.py) on the
// Verilator RTL SimBackend.  Covers:
//   * Vulkan 1.1 protectedMemory feature/property/queue-family/memory-type
//     queries and feature gating (2 features struct forms, command pool,
//     buffer, image, memory type, protected queue, VK_EXT_pipeline_protected_
//     access extension/feature advertisement and gating);
//   * protected queue selection via vkGetDeviceQueue/vkGetDeviceQueue2 and
//     queue create flags;
//   * protected allocation lifecycle (memoryTypeBits, host map denial,
//     flush/invalidate denial, AllocateFlagsInfo validation, bind matching);
//   * command pool/command buffer protection and legacy/vkQueueSubmit2
//     protected submission matrix (protected/unprotected flags, secondary
//     command buffer mixing);
//   * protected buffer/image usage and command access matrix (copy/fill/
//     update/query/indirect/descriptor/attachment/copy-readback rules);
//   * pipeline creation/binding in protected and unprotected command buffers,
//     including VK_EXT_pipeline_protected_access flags and per-command-buffer
//     binding restrictions when the feature is enabled (and loud rejection of
//     those flags while it is disabled);
//   * real protected compute (vecadd over protected storage buffers) and
//     protected graphics draw (protected colour attachment + protected
//     image-to-buffer transfer) with byte output dumped for the RefBackend-
//     vs-RTL differential.
//
// Protected device memory is isolated at the ICD/model boundary (host map
// denied, queue/command/descriptor enforcement); this bounded hardware model
// has no physical protected MMU/IOMMU or cryptographic protection.  The dump
// reads protected allocations through the guarded non-Vulkan test hook
// aurora_icd_test_read_protected_memory (AURORA_VK_TEST_PROTECTED_READBACK=1).
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

extern "C" int aurora_icd_live_objects(void);
extern "C" VkResult aurora_icd_test_read_protected_memory(
    VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
    VkDeviceSize size, void* out);

namespace {

int g_failures = 0;
uint32_t g_protected_type = 1;
uint32_t g_unprotected_type = 0;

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

#define EXPECT_RESULT(expr, want, msg)                                       \
    do {                                                                     \
        VkResult _r = (expr);                                                \
        if (_r != (want)) {                                                  \
            std::fprintf(stderr, "FAIL: %s: %s -> %d (expected %d) "         \
                                 "(%s:%d)\n", msg, #expr,                    \
                         static_cast<int>(_r), static_cast<int>(want),       \
                         __FILE__, __LINE__);                                \
            ++g_failures;                                                    \
        }                                                                    \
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

#define EXPECT_REJECT(fn, msg)                                               \
    do {                                                                     \
        std::string _err = capture_stderr([&] { fn; });                      \
        EXPECT(!_err.empty(), msg);                                          \
    } while (0)

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

VkShaderModule load_module(VkDevice device, const std::string& path) {
    auto blob = read_file(path);
    if (blob.empty()) {
        std::fprintf(stderr, "FAIL: read shader %s\n", path.c_str());
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize = blob.size();
    si.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &si, nullptr, &m) != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: vkCreateShaderModule %s\n", path.c_str());
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

VkResult create_device_impl(VkPhysicalDevice phys,
                            const std::vector<VkDeviceQueueCreateFlags>& flags,
                            bool enable_protected_feature,
                            bool standalone_feature, bool enable_sync2,
                            bool pipeline_protected_feature,
                            const char* extra_ext, VkDevice* out) {
    *out = VK_NULL_HANDLE;
    float prio = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> qcis(flags.size());
    for (size_t i = 0; i < flags.size(); ++i) {
        qcis[i].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qcis[i].queueFamilyIndex = 0;
        qcis[i].queueCount = 1;
        qcis[i].pQueuePriorities = &prio;
        qcis[i].flags = flags[i];
    }
    VkPhysicalDeviceVulkan11Features v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    v11.protectedMemory =
        (enable_protected_feature && !standalone_feature) ? VK_TRUE
                                                          : VK_FALSE;
    VkPhysicalDeviceProtectedMemoryFeatures pm{};
    pm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES;
    pm.protectedMemory =
        (enable_protected_feature && standalone_feature) ? VK_TRUE
                                                         : VK_FALSE;
    VkPhysicalDeviceSynchronization2Features s2{};
    s2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    s2.synchronization2 = enable_sync2 ? VK_TRUE : VK_FALSE;
    VkPhysicalDevicePipelineProtectedAccessFeaturesEXT ppa{};
    ppa.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES_EXT;
    ppa.pipelineProtectedAccess =
        pipeline_protected_feature ? VK_TRUE : VK_FALSE;
    v11.pNext = &pm;
    pm.pNext = &ppa;
    ppa.pNext = enable_sync2 ? &s2 : nullptr;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = static_cast<uint32_t>(qcis.size());
    dci.pQueueCreateInfos = qcis.data();
    dci.pNext = &v11;
    const char* exts[2] = {extra_ext, "VK_KHR_synchronization2"};
    if (enable_sync2) {
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = &exts[1];
    }
    if (extra_ext) {
        exts[0] = extra_ext;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = &exts[0];
    }
    return vkCreateDevice(phys, &dci, nullptr, out);
}

bool create_buffer_raw(VkDevice dev, VkDeviceSize size,
                       VkBufferUsageFlags usage, VkBufferCreateFlags flags,
                       VkBuffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bi.flags = flags;
    VkResult r = vkCreateBuffer(dev, &bi, nullptr, out);
    return r == VK_SUCCESS;
}

bool create_image_raw(VkDevice dev, uint32_t w, uint32_t h, VkFormat fmt,
                      VkImageUsageFlags usage, VkImageCreateFlags flags,
                      VkImage* out) {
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
    ii.flags = flags;
    return vkCreateImage(dev, &ii, nullptr, out) == VK_SUCCESS;
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

bool make_buffer(VkDevice dev, VkDeviceSize size, VkBufferUsageFlags usage,
                 VkBufferCreateFlags flags, bool map, Buffer* out) {
    if (!create_buffer_raw(dev, size, usage, flags, &out->buffer)) {
        ++g_failures;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev, out->buffer, &req);
    const VkMemoryPropertyFlags want_prot =
        (flags & VK_BUFFER_CREATE_PROTECTED_BIT)
            ? VK_MEMORY_PROPERTY_PROTECTED_BIT
            : 0;
    EXPECT((req.memoryTypeBits & (1u << (want_prot ? g_protected_type
                                                   : g_unprotected_type))) != 0,
           "buffer memoryTypeBits include the matching protection type");
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = want_prot ? g_protected_type : g_unprotected_type;
    if (vkAllocateMemory(dev, &ai, nullptr, &out->memory) != VK_SUCCESS) {
        ++g_failures;
        return false;
    }
    if (vkBindBufferMemory(dev, out->buffer, out->memory, 0) != VK_SUCCESS) {
        ++g_failures;
        return false;
    }
    out->size = size;
    if (map) {
        void* p = nullptr;
        if (vkMapMemory(dev, out->memory, 0, VK_WHOLE_SIZE, 0, &p) !=
                VK_SUCCESS ||
            !p) {
            ++g_failures;
            return false;
        }
        std::memset(p, 0, static_cast<size_t>(size));
        vkUnmapMemory(dev, out->memory);
    }
    return true;
}

void destroy_buffer(VkDevice dev, Buffer* b) {
    if (b->buffer) vkDestroyBuffer(dev, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(dev, b->memory, nullptr);
    *b = Buffer{};
}

bool begin_cb(VkCommandBuffer cb) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    return vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// Feature/query and feature-gating matrix
// ---------------------------------------------------------------------------
bool test_feature_queries(VkPhysicalDevice phys) {
    VkPhysicalDeviceVulkan11Features v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceProtectedMemoryFeatures pm{};
    pm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES;
    VkPhysicalDevicePipelineProtectedAccessFeaturesEXT ppa{};
    ppa.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES_EXT;
    ppa.pipelineProtectedAccess = VK_FALSE;  // must be overwritten true
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    v11.pNext = &pm;
    pm.pNext = &ppa;
    f2.pNext = &v11;
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    EXPECT(v11.protectedMemory == VK_TRUE,
           "VkPhysicalDeviceVulkan11Features::protectedMemory advertised");
    EXPECT(pm.protectedMemory == VK_TRUE,
           "VkPhysicalDeviceProtectedMemoryFeatures::protectedMemory "
           "advertised");
    EXPECT(ppa.pipelineProtectedAccess == VK_TRUE,
           "VK_EXT_pipeline_protected_access feature reported true");

    VkPhysicalDeviceVulkan11Properties v11p{};
    v11p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    VkPhysicalDeviceProtectedMemoryProperties pmp{};
    pmp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES;
    pmp.protectedNoFault = VK_TRUE;  // must be overwritten false
    v11p.pNext = &pmp;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &v11p;
    vkGetPhysicalDeviceProperties2(phys, &p2);
    EXPECT(v11p.protectedNoFault == VK_FALSE &&
               pmp.protectedNoFault == VK_FALSE,
           "protectedNoFault is false (strict no-fault rules enforced)");

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, nullptr);
    EXPECT(qcount == 1, "one queue family");
    VkQueueFamilyProperties qp{};
    if (qcount) vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, &qp);
    EXPECT((qp.queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
               (qp.queueFlags & VK_QUEUE_COMPUTE_BIT) &&
               (qp.queueFlags & VK_QUEUE_TRANSFER_BIT) &&
               (qp.queueFlags & VK_QUEUE_PROTECTED_BIT),
           "queue family exposes graphics/compute/transfer/protected");
    EXPECT(qp.queueCount == 2,
           "queue family advertises two queues (protected+unprotected lists)");
    VkQueueFamilyProperties2 qp2{};
    qp2.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
    uint32_t qc2 = 1;
    vkGetPhysicalDeviceQueueFamilyProperties2(phys, &qc2, &qp2);
    EXPECT((qp2.queueFamilyProperties.queueFlags &
            VK_QUEUE_PROTECTED_BIT) != 0,
           "QueueFamilyProperties2 reports the protected bit");

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    EXPECT(mp.memoryTypeCount >= 2,
           "physical device exposes an unprotected and protected memory type");
    g_unprotected_type = mp.memoryTypeCount;
    g_protected_type = mp.memoryTypeCount;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags pf = mp.memoryTypes[i].propertyFlags;
        if ((pf & VK_MEMORY_PROPERTY_PROTECTED_BIT) != 0) {
            EXPECT(g_protected_type == mp.memoryTypeCount,
                   "exactly one protected memory type");
            g_protected_type = i;
            EXPECT((pf & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) == 0,
                   "protected memory type is not host visible/coherent/cached");
        } else if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 &&
                   (pf & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) {
            g_unprotected_type = i;
        }
    }
    EXPECT(g_protected_type < mp.memoryTypeCount &&
               g_unprotected_type < mp.memoryTypeCount &&
               g_protected_type != g_unprotected_type,
           "protected and unprotected memory types are distinct");
    EXPECT(mp.memoryHeaps[mp.memoryTypes[g_protected_type].heapIndex].size > 0,
           "protected memory type has a non-zero heap");

    // Extension surface: protected-access extension advertised; no WSI.
    {
        bool saw_ppa = false;
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        if (n) vkEnumerateDeviceExtensionProperties(phys, nullptr, &n,
                                                    exts.data());
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName,
                            "VK_EXT_pipeline_protected_access") == 0)
                saw_ppa = true;
            EXPECT(std::strcmp(e.extensionName, "VK_KHR_swapchain") != 0,
                   "VK_KHR_swapchain not advertised");
            EXPECT(std::strcmp(e.extensionName,
                               "VK_KHR_surface_protected_capabilities") != 0,
                   "VK_KHR_surface_protected_capabilities not advertised");
        }
        EXPECT(saw_ppa, "VK_EXT_pipeline_protected_access advertised");
    }
    std::printf("protected feature/query: OK\n");
    return true;
}

bool test_instance_extensions(VkInstance inst) {
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    if (n) vkEnumerateInstanceExtensionProperties(nullptr, &n, exts.data());
    for (const auto& e : exts) {
        EXPECT(std::strcmp(e.extensionName, "VK_KHR_surface") != 0,
               "VK_KHR_surface not advertised (no WSI)");
        EXPECT(std::strcmp(e.extensionName, "VK_KHR_swapchain") != 0,
               "VK_KHR_swapchain not advertised (no protected swapchain)");
        EXPECT(std::strcmp(e.extensionName,
                           "VK_KHR_surface_protected_capabilities") != 0,
               "VK_KHR_surface_protected_capabilities not advertised");
    }
    (void)inst;
    std::printf("protected WSI absence: OK\n");
    return true;
}

bool test_feature_gating(VkPhysicalDevice phys) {
    VkDevice dev = VK_NULL_HANDLE;
    // Device without protectedMemory feature.
    VK_CHECK(create_device_impl(phys, {0}, false, false, false, false, nullptr,
                                &dev));
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = 256;
    mai.memoryTypeIndex = g_protected_type;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    EXPECT_RESULT(vkAllocateMemory(dev, &mai, nullptr, &mem),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "protected memory type allocation requires feature");
    if (mem) vkFreeMemory(dev, mem, nullptr);

    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = 0;
    pci.flags = VK_COMMAND_POOL_CREATE_PROTECTED_BIT;
    VkCommandPool pool = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateCommandPool(dev, &pci, nullptr, &pool),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "protected command pool requires protectedMemory feature");
    if (pool) vkDestroyCommandPool(dev, pool, nullptr);

    VkBuffer buf = VK_NULL_HANDLE;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = 256;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bi.flags = VK_BUFFER_CREATE_PROTECTED_BIT;
    EXPECT_RESULT(vkCreateBuffer(dev, &bi, nullptr, &buf),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "protected buffer requires protectedMemory feature");
    if (buf) vkDestroyBuffer(dev, buf, nullptr);

    VkImage img = VK_NULL_HANDLE;
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {8, 8, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ii.flags = VK_IMAGE_CREATE_PROTECTED_BIT;
    EXPECT_RESULT(vkCreateImage(dev, &ii, nullptr, &img),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "protected image requires protectedMemory feature");
    if (img) vkDestroyImage(dev, img, nullptr);
    vkDestroyDevice(dev, nullptr);

    // Protected queue flag without feature.
    EXPECT_RESULT(create_device_impl(
                      phys, {VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT}, false,
                      false, false, false, nullptr, &dev),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "protected queue requires protectedMemory feature");
    if (dev) vkDestroyDevice(dev, nullptr);

    // Duplicate queue create infos with identical protection flags are
    // rejected (VUID-VkDeviceCreateInfo-queueFamilyIndex-02802); sharing the
    // family is allowed only for one protected and one unprotected list.
    {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qs[2]{};
        for (int i = 0; i < 2; ++i) {
            qs[i].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qs[i].queueFamilyIndex = 0;
            qs[i].queueCount = 1;
            qs[i].pQueuePriorities = &prio;
            qs[i].flags = 0;
        }
        VkPhysicalDeviceProtectedMemoryFeatures pmg{};
        pmg.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES;
        pmg.protectedMemory = VK_TRUE;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &pmg;
        dci.queueCreateInfoCount = 2;
        dci.pQueueCreateInfos = qs;
        VkDevice duplicate = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(phys, &dci, nullptr, &duplicate),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate unprotected queue create infos rejected");
        if (duplicate) vkDestroyDevice(duplicate, nullptr);
        qs[0].flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
        qs[1].flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
        EXPECT_RESULT(vkCreateDevice(phys, &dci, nullptr, &duplicate),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate protected queue create infos rejected");
        if (duplicate) vkDestroyDevice(duplicate, nullptr);
        qs[1].flags = 0;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &duplicate));
        vkDestroyDevice(duplicate, nullptr);
    }

    // Global priority queue create pNext on a two-list family: explicit
    // MEDIUM on one list and the implicit MEDIUM default on the other agree,
    // while conflicting priorities are refused per VUID 06654.
    {
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qs[2]{};
        for (int i = 0; i < 2; ++i) {
            qs[i].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qs[i].queueFamilyIndex = 0;
            qs[i].queueCount = 1;
            qs[i].pQueuePriorities = &prio;
        }
        qs[1].flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
        VkDeviceQueueGlobalPriorityCreateInfoKHR qg0{};
        qg0.sType =
            VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR;
        qg0.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
        qs[0].pNext = &qg0;
        VkPhysicalDeviceProtectedMemoryFeatures pm{};
        pm.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES;
        pm.protectedMemory = VK_TRUE;
        const char* gp_ext[] = {"VK_KHR_global_priority"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &pm;
        dci.queueCreateInfoCount = 2;
        dci.pQueueCreateInfos = qs;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = gp_ext;
        VkDevice gp_dev = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(phys, &dci, nullptr, &gp_dev),
                      VK_SUCCESS,
                      "MEDIUM global priority accepted for two queue lists");
        if (gp_dev) {
            VkDeviceQueueInfo2 qi{};
            qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
            qi.queueFamilyIndex = 0;
            qi.queueIndex = 0;
            VkQueue uq = VK_NULL_HANDLE, pq = VK_NULL_HANDLE;
            vkGetDeviceQueue2(gp_dev, &qi, &uq);
            qi.flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
            vkGetDeviceQueue2(gp_dev, &qi, &pq);
            EXPECT(uq != VK_NULL_HANDLE && pq != VK_NULL_HANDLE &&
                       uq != pq,
                   "global priority device retrieves both queue lists");
            vkDestroyDevice(gp_dev, nullptr);
        }
        VkDeviceQueueGlobalPriorityCreateInfoKHR qg1 = qg0;
        qg1.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR;
        qs[0].pNext = &qg1;
        qs[1].pNext = nullptr;  // implicit MEDIUM default conflicts
        VkDevice mismatch = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateDevice(phys, &dci, nullptr, &mismatch),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "conflicting global priorities for two queue lists "
                      "rejected");
        if (mismatch) vkDestroyDevice(mismatch, nullptr);
    }

    // Standalone ProtectedMemoryFeatures form is accepted.
    VK_CHECK(create_device_impl(phys, {0}, true, true, false, false, nullptr,
                                &dev));
    vkDestroyDevice(dev, nullptr);

    // Pipeline protected access EXT feature/extension surface.  The
    // feature struct may be chained without repeating the extension name
    // (CTS does this whenever the extension is advertised); flags remain
    // gated on the feature itself.
    VK_CHECK(create_device_impl(phys, {0}, true, false, false, false,
                                nullptr, &dev));
    vkDestroyDevice(dev, nullptr);
    VK_CHECK(create_device_impl(
        phys, {0}, true, false, false, false,
        "VK_EXT_pipeline_protected_access", &dev));
    vkDestroyDevice(dev, nullptr);
    VK_CHECK(create_device_impl(
        phys, {0}, true, false, false, true,
        "VK_EXT_pipeline_protected_access", &dev));
    vkDestroyDevice(dev, nullptr);
    std::printf("protected feature gating: OK\n");
    return true;
}

// ---------------------------------------------------------------------------
// Main protected-device checks, compute and draw
// ---------------------------------------------------------------------------
struct MainCtx {
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue uq = VK_NULL_HANDLE;
    VkQueue pq = VK_NULL_HANDLE;
    VkCommandPool upool = VK_NULL_HANDLE;
    VkCommandPool ppool = VK_NULL_HANDLE;
    VkCommandBuffer ucb = VK_NULL_HANDLE;
    VkCommandBuffer pcb = VK_NULL_HANDLE;
    bool sim = false;
};

bool test_queue_selection(VkPhysicalDevice phys, MainCtx& ctx) {
    VK_CHECK(create_device_impl(
        phys, {0, VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT}, true, false, true,
        false, nullptr, &ctx.dev));
    VkDeviceQueueInfo2 qi{};
    qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
    qi.queueFamilyIndex = 0;
    qi.queueIndex = 0;
    qi.flags = 0;
    vkGetDeviceQueue2(ctx.dev, &qi, &ctx.uq);
    EXPECT(ctx.uq != VK_NULL_HANDLE, "vkGetDeviceQueue2 unprotected queue");
    VkQueue via_old = VK_NULL_HANDLE;
    vkGetDeviceQueue(ctx.dev, 0, 0, &via_old);
    EXPECT(via_old == ctx.uq,
           "vkGetDeviceQueue returns the unprotected queue 0");
    qi.flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
    vkGetDeviceQueue2(ctx.dev, &qi, &ctx.pq);
    EXPECT(ctx.pq != VK_NULL_HANDLE && ctx.pq != ctx.uq,
           "vkGetDeviceQueue2 selects the protected queue");
    VkQueue bad = reinterpret_cast<VkQueue>(0x1);
    VkDeviceQueueInfo2 bad_info = qi;
    bad_info.queueIndex = 1;
    vkGetDeviceQueue2(ctx.dev, &bad_info, &bad);
    EXPECT(bad == VK_NULL_HANDLE,
           "protected queue index 1 does not exist");
    bad = reinterpret_cast<VkQueue>(0x1);
    bad_info = qi;
    bad_info.flags = 8;
    vkGetDeviceQueue2(ctx.dev, &bad_info, &bad);
    EXPECT(bad == VK_NULL_HANDLE,
           "unsupported VkDeviceQueueInfo2 flags rejected");
    // Protected-only device: legacy vkGetDeviceQueue must not yield it.
    VkDevice pdev = VK_NULL_HANDLE;
    VK_CHECK(create_device_impl(
        phys, {VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT}, true, false, false,
        false, nullptr, &pdev));
    VkQueue q_old = reinterpret_cast<VkQueue>(0x1);
    vkGetDeviceQueue(pdev, 0, 0, &q_old);
    EXPECT(q_old == VK_NULL_HANDLE,
           "vkGetDeviceQueue does not return a protected-only queue");
    VkDeviceQueueInfo2 pqi = qi;
    VkQueue q_prot = VK_NULL_HANDLE;
    vkGetDeviceQueue2(pdev, &pqi, &q_prot);
    EXPECT(q_prot != VK_NULL_HANDLE,
           "vkGetDeviceQueue2 retrieves a protected-only queue");
    vkDestroyDevice(pdev, nullptr);
    std::printf("protected queue selection: OK\n");
    return true;
}

bool test_alloc_and_bind(VkPhysicalDevice phys, VkDevice dev) {
    // Protected allocation lifecycle and host map denial.
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = 256;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bi.flags = VK_BUFFER_CREATE_PROTECTED_BIT;
    VkBuffer pb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &pb));
    VkMemoryRequirements preq{};
    vkGetBufferMemoryRequirements(dev, pb, &preq);
    EXPECT(preq.memoryTypeBits == (1u << g_protected_type),
           "protected buffer memoryTypeBits select the protected type");
    for (int i = 0; i < 4; ++i) {
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = preq.size;
        ai.memoryTypeIndex = g_protected_type;
        VkMemoryAllocateFlagsInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        fi.flags = 0;
        if (i & 1) ai.pNext = &fi;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &mem));
        VkDeviceSize commit = 0;
        vkGetDeviceMemoryCommitment(dev, mem, &commit);
        EXPECT(commit == preq.size, "protected memory commitment reported");
        void* p = reinterpret_cast<void*>(0x1);
        EXPECT_RESULT(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &p),
                      VK_ERROR_MEMORY_MAP_FAILED,
                      "protected memory cannot be host-mapped");
        EXPECT(p == nullptr, "failed protected map leaves pointer null");
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = mem;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        EXPECT_RESULT(vkFlushMappedMemoryRanges(dev, 1, &range),
                      VK_ERROR_MEMORY_MAP_FAILED,
                      "protected memory cannot be flushed");
        EXPECT_RESULT(vkInvalidateMappedMemoryRanges(dev, 1, &range),
                      VK_ERROR_MEMORY_MAP_FAILED,
                      "protected memory cannot be invalidated");
        if (i == 0) {
            // Bind checks use this allocation.
            VkBuffer ub = VK_NULL_HANDLE;
            VkBufferCreateInfo ubi{};
            ubi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            ubi.size = 256;
            ubi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            ubi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VK_CHECK(vkCreateBuffer(dev, &ubi, nullptr, &ub));
            VkMemoryRequirements ureq{};
            vkGetBufferMemoryRequirements(dev, ub, &ureq);
            EXPECT(ureq.memoryTypeBits == (1u << g_unprotected_type),
                   "unprotected buffer memoryTypeBits select unprotected");
            EXPECT(vkBindBufferMemory(dev, ub, mem, 0) != VK_SUCCESS,
                   "unprotected buffer cannot bind protected memory");
            VkBindBufferMemoryInfo bind2{};
            bind2.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
            bind2.buffer = ub;
            bind2.memory = mem;
            EXPECT_RESULT(vkBindBufferMemory2(dev, 1, &bind2),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "bind memory2 rejects protection mismatch");
            vkDestroyBuffer(dev, ub, nullptr);
        }
        vkFreeMemory(dev, mem, nullptr);
    }
    // AllocateFlagsInfo capture replay / device mask negatives.
    {
        VkMemoryAllocateFlagsInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = preq.size;
        ai.memoryTypeIndex = g_protected_type;
        ai.pNext = &fi;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT_RESULT(vkAllocateMemory(dev, &ai, nullptr, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "capture-replay allocation flag rejected");
        if (mem) vkFreeMemory(dev, mem, nullptr);
    }
    // Protected memory cannot be exported or imported through external
    // memory (the host must never be able to observe it).
    {
        VkExportMemoryAllocateInfo exp{};
        exp.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
        exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = preq.size;
        ai.memoryTypeIndex = g_protected_type;
        ai.pNext = &exp;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        EXPECT_RESULT(vkAllocateMemory(dev, &ai, nullptr, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "protected memory export rejected");
        if (mem) vkFreeMemory(dev, mem, nullptr);
        VkImportMemoryFdInfoKHR imp{};
        imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        imp.fd = -1;
        ai.pNext = &imp;
        EXPECT_RESULT(vkAllocateMemory(dev, &ai, nullptr, &mem),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "protected memory import rejected");
        if (mem) vkFreeMemory(dev, mem, nullptr);
    }
    // Direct vkGetMemoryFdKHR on protected memory must be rejected even when
    // VK_KHR_external_memory_fd is enabled: protected memory must never be
    // exported to the host.  RefBackend also has no external fd path, so this
    // negative is pure ICD contract validation.
    {
        VkPhysicalDeviceProtectedMemoryFeatures pmf{};
        pmf.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES;
        pmf.protectedMemory = VK_TRUE;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* exts[] = {"VK_KHR_external_memory_fd"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &pmf;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
        VkDevice edev = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &edev));
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = preq.size;
        ai.memoryTypeIndex = g_protected_type;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(edev, &ai, nullptr, &mem));
        VkMemoryGetFdInfoKHR gfi{};
        gfi.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
        gfi.memory = mem;
        gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        int fd = -123;
        EXPECT_RESULT(vkGetMemoryFdKHR(edev, &gfi, &fd),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "vkGetMemoryFdKHR rejects protected memory");
        EXPECT(fd == -123, "rejected protected export leaves fd untouched");
        vkFreeMemory(edev, mem, nullptr);
        vkDestroyDevice(edev, nullptr);
    }
    // Protected allocation with a valid single-device group mask is allowed;
    // zero/invalid masks still fail loudly.
    {
        VkMemoryAllocateFlagsInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT;
        fi.deviceMask = 1;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = preq.size;
        ai.memoryTypeIndex = g_protected_type;
        ai.pNext = &fi;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &mem));
        vkFreeMemory(dev, mem, nullptr);
        fi.deviceMask = 0;
        EXPECT_RESULT(vkAllocateMemory(dev, &ai, nullptr, &mem),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "protected allocation deviceMask 0 rejected");
        if (mem) vkFreeMemory(dev, mem, nullptr);
        fi.deviceMask = 2;
        EXPECT_RESULT(vkAllocateMemory(dev, &ai, nullptr, &mem),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "protected allocation deviceMask 2 rejected");
        if (mem) vkFreeMemory(dev, mem, nullptr);
    }
    // Protected buffer bind to unprotected memory rejected.
    {
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = preq.size;
        ai.memoryTypeIndex = g_unprotected_type;
        VkDeviceMemory umem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &umem));
        EXPECT(vkBindBufferMemory(dev, pb, umem, 0) != VK_SUCCESS,
               "protected buffer cannot bind unprotected memory");
        // Unprotected buffer bound to protected memory (fresh memory).
        VkMemoryAllocateInfo pai{};
        pai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        pai.allocationSize = preq.size;
        pai.memoryTypeIndex = g_protected_type;
        VkDeviceMemory pmem = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateMemory(dev, &pai, nullptr, &pmem));
        VkBuffer ub = VK_NULL_HANDLE;
        VkBufferCreateInfo ubi{};
        ubi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        ubi.size = 256;
        ubi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ubi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(dev, &ubi, nullptr, &ub));
        EXPECT(vkBindBufferMemory(dev, ub, pmem, 0) != VK_SUCCESS,
               "unprotected buffer cannot bind protected memory");
        vkDestroyBuffer(dev, ub, nullptr);
        vkFreeMemory(dev, pmem, nullptr);
        vkFreeMemory(dev, umem, nullptr);
    }
    // Protected buffers accept valid vertex/index/indirect usage bits;
    // protected command-buffer execution rules still reject indirect ops.
    {
        VkBufferCreateInfo ok = bi;
        ok.flags = VK_BUFFER_CREATE_PROTECTED_BIT;
        for (VkBufferUsageFlags u :
             {VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
              VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
              VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT}) {
            ok.usage = u;
            VkBuffer b = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateBuffer(dev, &ok, nullptr, &b),
                          VK_SUCCESS,
                          "protected vertex/index/indirect buffer created");
            if (b) vkDestroyBuffer(dev, b, nullptr);
        }
        ok.usage = static_cast<VkBufferUsageFlags>(0x80000000u);
        VkBuffer b = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateBuffer(dev, &ok, nullptr, &b),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unknown buffer usage bit rejected");
        if (b) vkDestroyBuffer(dev, b, nullptr);
    }
    vkDestroyBuffer(dev, pb, nullptr);

    // Protected image requirements and bind matching.
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent = {8, 8, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ii.flags = VK_IMAGE_CREATE_PROTECTED_BIT;
    VkImage pimg = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImage(dev, &ii, nullptr, &pimg));
    VkMemoryRequirements ireq{};
    vkGetImageMemoryRequirements(dev, pimg, &ireq);
    EXPECT(ireq.memoryTypeBits == (1u << g_protected_type),
           "protected image memoryTypeBits select the protected type");
    VkMemoryAllocateInfo iai{};
    iai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    iai.allocationSize = ireq.size;
    iai.memoryTypeIndex = g_protected_type;
    VkDeviceMemory pimem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &iai, nullptr, &pimem));
    VK_CHECK(vkBindImageMemory(dev, pimg, pimem, 0));
    VkImage uimg = VK_NULL_HANDLE;
    VkImageCreateInfo uii = ii;
    uii.flags = 0;
    VK_CHECK(vkCreateImage(dev, &uii, nullptr, &uimg));
    EXPECT(vkBindImageMemory(dev, uimg, pimem, 0) != VK_SUCCESS,
           "unprotected image cannot bind protected memory");
    VkMemoryAllocateInfo uai{};
    uai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    uai.allocationSize = ireq.size;
    uai.memoryTypeIndex = g_unprotected_type;
    VkDeviceMemory uimem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &uai, nullptr, &uimem));
    EXPECT(vkBindImageMemory(dev, pimg, uimem, 0) != VK_SUCCESS,
           "protected image cannot bind unprotected memory");
    vkFreeMemory(dev, uimem, nullptr);
    vkFreeMemory(dev, pimem, nullptr);
    vkDestroyImage(dev, uimg, nullptr);
    vkDestroyImage(dev, pimg, nullptr);
    std::printf("protected memory allocation/lifecycle: OK\n");
    std::printf("protected buffer/image binding: OK\n");
    return true;
}

bool test_protected_map_memory2(VkPhysicalDevice phys) {
    // VK_KHR_map_memory2 on a protected-capable device: protected memory
    // remains non-host-mappable through both APIs, while ordinary memory
    // remains interoperable between legacy and *2 map/unmap.
    VkDevice dev = VK_NULL_HANDLE;
    EXPECT_RESULT(create_device_impl(phys, {0}, true, false, false, false,
                                     "VK_KHR_map_memory2", &dev),
                  VK_SUCCESS, "map2 protected-capable device created");
    if (!dev) return false;
    const VkDeviceSize kSize = 4096;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = kSize;
    ai.memoryTypeIndex = g_protected_type;
    VkDeviceMemory pprot = VK_NULL_HANDLE;
    EXPECT_RESULT(vkAllocateMemory(dev, &ai, nullptr, &pprot), VK_SUCCESS,
                  "protected allocation for map_memory2 test");
    if (pprot) {
        VkMemoryMapInfoKHR mi{};
        mi.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
        mi.memory = pprot;
        mi.offset = 0;
        mi.size = VK_WHOLE_SIZE;
        void* p = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1));
        EXPECT_RESULT(vkMapMemory2KHR(dev, &mi, &p),
                      VK_ERROR_MEMORY_MAP_FAILED,
                      "protected memory cannot be mapped by map2");
        EXPECT(p == nullptr,
               "failed protected map2 leaves pointer null");
        p = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1));
        EXPECT_RESULT(vkMapMemory(dev, pprot, 0, VK_WHOLE_SIZE, 0, &p),
                      VK_ERROR_MEMORY_MAP_FAILED,
                      "protected memory cannot be mapped by legacy map");
        EXPECT(p == nullptr,
               "failed protected legacy map leaves pointer null");
        VkMemoryUnmapInfoKHR ui{};
        ui.sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR;
        ui.memory = pprot;
        EXPECT_RESULT(vkUnmapMemory2KHR(dev, &ui),
                      VK_ERROR_MEMORY_MAP_FAILED,
                      "protected memory is not currently host mapped");
        vkFreeMemory(dev, pprot, nullptr);
    }
    VkDeviceMemory pnorm = VK_NULL_HANDLE;
    ai.memoryTypeIndex = g_unprotected_type;
    EXPECT_RESULT(vkAllocateMemory(dev, &ai, nullptr, &pnorm), VK_SUCCESS,
                  "normal allocation for map_memory2 interoperability");
    if (pnorm) {
        VkMemoryMapInfoKHR mi{};
        mi.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
        mi.memory = pnorm;
        mi.offset = 0;
        mi.size = VK_WHOLE_SIZE;
        void* p = nullptr;
        EXPECT_RESULT(vkMapMemory2KHR(dev, &mi, &p), VK_SUCCESS,
                      "map2 normal memory on protected-capable device");
        if (p) {
            std::memset(p, 0x4d, static_cast<size_t>(kSize));
            vkUnmapMemory(dev, pnorm);  // legacy unmap clears map2 mapping
        }
        void* leg = nullptr;
        EXPECT_RESULT(vkMapMemory(dev, pnorm, 0, VK_WHOLE_SIZE, 0, &leg),
                      VK_SUCCESS, "legacy map after map2/legacy unmap");
        if (leg) {
            EXPECT(static_cast<uint8_t*>(leg)[0] == 0x4d &&
                       static_cast<uint8_t*>(leg)[kSize - 1] == 0x4d,
                   "map2 bytes visible through legacy mapping");
            VkMemoryUnmapInfoKHR ui{};
            ui.sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR;
            ui.memory = pnorm;
            EXPECT_RESULT(vkUnmapMemory2KHR(dev, &ui), VK_SUCCESS,
                          "unmap2 clears legacy mapping");
        }
        vkFreeMemory(dev, pnorm, nullptr);
    }
    vkDestroyDevice(dev, nullptr);
    return true;
}

bool test_submission_matrix(MainCtx& ctx) {
    // Create pools and command buffers.
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = 0;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(ctx.dev, &pci, nullptr, &ctx.upool));
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
                VK_COMMAND_POOL_CREATE_PROTECTED_BIT;
    VK_CHECK(vkCreateCommandPool(ctx.dev, &pci, nullptr, &ctx.ppool));
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    ai.commandPool = ctx.upool;
    VK_CHECK(vkAllocateCommandBuffers(ctx.dev, &ai, &ctx.ucb));
    ai.commandPool = ctx.ppool;
    VK_CHECK(vkAllocateCommandBuffers(ctx.dev, &ai, &ctx.pcb));

    // Empty command buffers exercise the submission flag matrix.
    // Prepare one executable copy per call by resetting/re-recording.
    auto prep = [&](VkCommandBuffer cb) -> bool {
        if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS) return false;
        return begin_cb(cb) && vkEndCommandBuffer(cb) == VK_SUCCESS;
    };
    VkProtectedSubmitInfo psi{};
    psi.sType = VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO;
    psi.protectedSubmit = VK_TRUE;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    VkCommandBuffer one = VK_NULL_HANDLE;

    // Legacy submit: protected cb on protected queue requires protectedSubmit.
    one = ctx.pcb;
    EXPECT(prep(one), "prep protected cb");
    si.pCommandBuffers = &one;
    si.pNext = nullptr;
    EXPECT_RESULT(vkQueueSubmit(ctx.pq, 1, &si, VK_NULL_HANDLE),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "protected cb without protectedSubmit rejected");
    one = ctx.pcb;
    EXPECT(prep(one), "prep protected cb 2");
    si.pCommandBuffers = &one;
    si.pNext = &psi;
    EXPECT_RESULT(vkQueueSubmit(ctx.pq, 1, &si, VK_NULL_HANDLE), VK_SUCCESS,
                  "protected cb on protected queue with protectedSubmit ok");
    // Duplicate VkProtectedSubmitInfo in one pNext chain rejected.
    {
        one = ctx.pcb;
        EXPECT(prep(one), "prep protected cb duplicate");
        VkProtectedSubmitInfo psi_dup = psi;
        psi.pNext = &psi_dup;
        si.pCommandBuffers = &one;
        si.pNext = &psi;
        EXPECT_RESULT(vkQueueSubmit(ctx.pq, 1, &si, VK_NULL_HANDLE),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "duplicate VkProtectedSubmitInfo rejected");
        psi.pNext = nullptr;
    }
    // protectedSubmit on unprotected queue rejected.
    one = ctx.pcb;
    EXPECT(prep(one), "prep protected cb 3");
    si.pCommandBuffers = &one;
    si.pNext = &psi;
    EXPECT_RESULT(vkQueueSubmit(ctx.uq, 1, &si, VK_NULL_HANDLE),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "protectedSubmit on unprotected queue rejected");
    // unprotected cb with protectedSubmit rejected.
    one = ctx.ucb;
    EXPECT(prep(one), "prep unprotected cb");
    si.pCommandBuffers = &one;
    si.pNext = &psi;
    EXPECT_RESULT(vkQueueSubmit(ctx.pq, 1, &si, VK_NULL_HANDLE),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "unprotected cb with protectedSubmit rejected");
    // unprotected cb as unprotected submission on protected queue allowed.
    one = ctx.ucb;
    EXPECT(prep(one), "prep unprotected cb 2");
    si.pCommandBuffers = &one;
    si.pNext = nullptr;
    EXPECT_RESULT(vkQueueSubmit(ctx.pq, 1, &si, VK_NULL_HANDLE), VK_SUCCESS,
                  "unprotected submission on protected-capable queue allowed");
    // unprotected cb on unprotected queue allowed.
    one = ctx.ucb;
    EXPECT(prep(one), "prep unprotected cb 3");
    si.pCommandBuffers = &one;
    EXPECT_RESULT(vkQueueSubmit(ctx.uq, 1, &si, VK_NULL_HANDLE), VK_SUCCESS,
                  "unprotected submission on unprotected queue allowed");

    // vkQueueSubmit2 flag matrix.
    VkCommandBufferSubmitInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    VkSubmitInfo2 s2{};
    s2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    s2.commandBufferInfoCount = 1;
    s2.pCommandBufferInfos = &cbi;
    // Wait sync2 is enabled; reset cmd buffers properly and end before submit2.
    auto run_submit2 = [&](VkQueue q, VkCommandBuffer cb, VkSubmitFlags flags,
                           VkResult* out) -> bool {
        if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS) return false;
        if (!begin_cb(cb)) return false;
        if (vkEndCommandBuffer(cb) != VK_SUCCESS) return false;
        cbi.commandBuffer = cb;
        s2.flags = flags;
        *out = vkQueueSubmit2(q, 1, &s2, VK_NULL_HANDLE);
        return true;
    };
    VkResult sr = VK_SUCCESS;
    EXPECT(run_submit2(ctx.pq, ctx.pcb, VK_SUBMIT_PROTECTED_BIT, &sr) &&
               sr == VK_SUCCESS,
           "vkQueueSubmit2 protected batch ok");
    EXPECT(run_submit2(ctx.pq, ctx.pcb, 0, &sr) && sr != VK_SUCCESS,
           "vkQueueSubmit2 protected cb without protected flag rejected");
    EXPECT(run_submit2(ctx.pq, ctx.ucb, VK_SUBMIT_PROTECTED_BIT, &sr) &&
               sr != VK_SUCCESS,
           "vkQueueSubmit2 unprotected cb with protected flag rejected");
    EXPECT(run_submit2(ctx.pq, ctx.ucb, 0, &sr) && sr == VK_SUCCESS,
           "vkQueueSubmit2 unprotected batch on protected queue ok");
    EXPECT(run_submit2(ctx.uq, ctx.pcb, VK_SUBMIT_PROTECTED_BIT, &sr) &&
               sr != VK_SUCCESS,
           "vkQueueSubmit2 protected flag on unprotected queue rejected");
    EXPECT(run_submit2(ctx.pq, ctx.pcb, static_cast<VkSubmitFlags>(0x2),
                       &sr) &&
               sr != VK_SUCCESS,
           "vkQueueSubmit2 unsupported flag rejected");

    // Secondary command buffer protection mixing rejected at record time.
    VkCommandBuffer usec = VK_NULL_HANDLE;
    VkCommandBuffer psec = VK_NULL_HANDLE;
    ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    ai.commandPool = ctx.upool;
    VK_CHECK(vkAllocateCommandBuffers(ctx.dev, &ai, &usec));
    ai.commandPool = ctx.ppool;
    VK_CHECK(vkAllocateCommandBuffers(ctx.dev, &ai, &psec));
    auto record_secondary = [&](VkCommandBuffer cb) -> bool {
        VkCommandBufferInheritanceInfo ih{};
        ih.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.pInheritanceInfo = &ih;
        return vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS &&
               vkEndCommandBuffer(cb) == VK_SUCCESS;
    };
    EXPECT(record_secondary(usec) && record_secondary(psec),
           "empty secondary command buffers recorded");
    // Unprotected primary executing protected secondary rejected.
    EXPECT(vkResetCommandBuffer(ctx.ucb, 0) == VK_SUCCESS &&
               begin_cb(ctx.ucb),
           "begin unprotected primary");
    EXPECT_REJECT(vkCmdExecuteCommands(ctx.ucb, 1, &psec),
                  "unprotected primary rejects protected secondary");
    // Protected primary executing unprotected secondary rejected.
    EXPECT(vkResetCommandBuffer(ctx.pcb, 0) == VK_SUCCESS &&
               begin_cb(ctx.pcb),
           "begin protected primary");
    EXPECT_REJECT(vkCmdExecuteCommands(ctx.pcb, 1, &usec),
                  "protected primary rejects unprotected secondary");
    vkEndCommandBuffer(ctx.ucb);
    vkEndCommandBuffer(ctx.pcb);
    vkFreeCommandBuffers(ctx.dev, ctx.upool, 1, &usec);
    vkFreeCommandBuffers(ctx.dev, ctx.ppool, 1, &psec);
    std::printf("protected command pool/queue submission matrix: OK\n");
    return true;
}

// ---------------------------------------------------------------------------
// Protected compute + positive transfer/copy coverage
// ---------------------------------------------------------------------------
bool test_protected_compute(MainCtx& ctx, std::vector<uint8_t>& dump) {
    constexpr uint32_t N = 64;
    Buffer a, b, c;
    EXPECT(make_buffer(ctx.dev, N * 4,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_BUFFER_CREATE_PROTECTED_BIT, false, &a),
           "protected input A");
    EXPECT(make_buffer(ctx.dev, N * 4,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_BUFFER_CREATE_PROTECTED_BIT, false, &b),
           "protected input B");
    EXPECT(make_buffer(ctx.dev, N * 4,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_BUFFER_CREATE_PROTECTED_BIT, false, &c),
           "protected output C");
    Buffer stage;
    EXPECT(make_buffer(ctx.dev, N * 4,
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       0, true, &stage),
           "unprotected staging buffer");
    std::vector<float> ha(N), hb(N), hc(N);
    for (uint32_t i = 0; i < N; ++i) {
        ha[i] = static_cast<float>(i + 1);
        hb[i] = static_cast<float>(i % 5) * 0.5f;
        hc[i] = 2.0f * ha[i] + hb[i];
    }
    void* sp = nullptr;
    VK_CHECK(vkMapMemory(ctx.dev, stage.memory, 0, VK_WHOLE_SIZE, 0, &sp));
    std::memcpy(sp, ha.data(), N * 4);
    vkUnmapMemory(ctx.dev, stage.memory);

    VkDescriptorSetLayoutBinding binds[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli{};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = 3;
    dli.pBindings = binds;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.dev, &dli, nullptr, &dsl));
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.size = 8;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.dev, &pli, nullptr, &layout));
    VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &sz;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(ctx.dev, &dpi, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(ctx.dev, &dsai, &dset));

    struct DescBinding {
        VkBuffer buffer;
        VkDescriptorBufferInfo info;
    } db[3];
    VkWriteDescriptorSet writes[3]{};
    auto write_set = [&](VkBuffer ba, VkBuffer bb, VkBuffer bc) {
        db[0] = {ba, {ba, 0, N * 4}};
        db[1] = {bb, {bb, 0, N * 4}};
        db[2] = {bc, {bc, 0, N * 4}};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i] = VkWriteDescriptorSet{};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = dset;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &db[i].info;
        }
        vkUpdateDescriptorSets(ctx.dev, 3, writes, 0, nullptr);
    };
    write_set(a.buffer, b.buffer, c.buffer);

    VkShaderModule cs = load_module(
        ctx.dev, std::string(AURORA_SPV_DIR) + "/vecadd.spv");
    if (!cs) return false;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = cs;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.dev, VK_NULL_HANDLE, 1, &cpi,
                                     nullptr, &pipe));
    // EXT protected-access pipeline flags rejected loudly.
    cpi.flags = VK_PIPELINE_CREATE_NO_PROTECTED_ACCESS_BIT_EXT;
    VkPipeline bad_pipe = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateComputePipelines(ctx.dev, VK_NULL_HANDLE, 1, &cpi,
                                           nullptr, &bad_pipe),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "NO_PROTECTED_ACCESS_EXT pipeline flag rejected");
    cpi.flags = VK_PIPELINE_CREATE_PROTECTED_ACCESS_ONLY_BIT_EXT;
    EXPECT_RESULT(vkCreateComputePipelines(ctx.dev, VK_NULL_HANDLE, 1, &cpi,
                                           nullptr, &bad_pipe),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "PROTECTED_ACCESS_ONLY_EXT pipeline flag rejected");
    cpi.flags = 0;

    // Protected command: copy unprotected A -> protected A, update protected B,
    // dispatch vecadd into protected C.  Also verifies protected command
    // buffer can bind the shared core 1.1 pipeline.
    VK_CHECK(vkResetCommandBuffer(ctx.pcb, 0));
    EXPECT(begin_cb(ctx.pcb), "begin command buffer");
    {
        VkBufferCopy cp{0, 0, N * 4};
        vkCmdCopyBuffer(ctx.pcb, stage.buffer, a.buffer, 1, &cp);
    }
    vkCmdUpdateBuffer(ctx.pcb, b.buffer, 0, N * 4, hb.data());
    vkCmdBindPipeline(ctx.pcb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(ctx.pcb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &dset, 0, nullptr);
    struct Push {
        uint32_t n;
        float scale;
    } push{N, 2.0f};
    vkCmdPushConstants(ctx.pcb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof push, &push);
    vkCmdDispatch(ctx.pcb, 1, 1, 1);
    VkProtectedSubmitInfo psi{};
    psi.sType = VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO;
    psi.protectedSubmit = VK_TRUE;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext = &psi;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.pcb;
    EXPECT(vkEndCommandBuffer(ctx.pcb) == VK_SUCCESS, "end protected compute");
    EXPECT_RESULT(vkQueueSubmit(ctx.pq, 1, &si, VK_NULL_HANDLE), VK_SUCCESS,
                  "submit protected compute");
    EXPECT(vkQueueWaitIdle(ctx.pq) == VK_SUCCESS, "wait protected compute");
    std::vector<uint8_t> out(N * 4, 0xAA);
    EXPECT_RESULT(aurora_icd_test_read_protected_memory(
                      ctx.dev, c.memory, 0, out.size(), out.data()),
                  VK_SUCCESS, "read protected compute output via test hook");
    const uint8_t* want = reinterpret_cast<const uint8_t*>(hc.data());
    EXPECT(std::memcmp(out.data(), want, out.size()) == 0,
           "protected vecadd 64-lane output matches CPU reference");
    if (std::memcmp(out.data(), want, out.size()) == 0)
        std::printf("protected compute: 64 lanes exact\n");
    dump.insert(dump.end(), out.begin(), out.end());

    // Record-time negatives for protected descriptors/commands.
    // Unprotected command buffer referencing protected storage buffers.
    VK_CHECK(vkResetCommandBuffer(ctx.ucb, 0));
    EXPECT(begin_cb(ctx.ucb), "begin command buffer");
    vkCmdBindPipeline(ctx.ucb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(ctx.ucb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &dset, 0, nullptr);
    vkCmdPushConstants(ctx.ucb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof push, &push);
    EXPECT_REJECT(vkCmdDispatch(ctx.ucb, 1, 1, 1),
                  "unprotected dispatch rejects protected descriptors");
    vkEndCommandBuffer(ctx.ucb);

    // Protected command buffer referencing unprotected storage buffers rejects.
    Buffer ua, ub, uc;
    EXPECT(make_buffer(ctx.dev, N * 4,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       0, true, &ua),
           "unprotected A");
    EXPECT(make_buffer(ctx.dev, N * 4,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       0, true, &ub),
           "unprotected B");
    EXPECT(make_buffer(ctx.dev, N * 4,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       0, true, &uc),
           "unprotected C");
    write_set(ua.buffer, ub.buffer, uc.buffer);
    VK_CHECK(vkResetCommandBuffer(ctx.pcb, 0));
    EXPECT(begin_cb(ctx.pcb), "begin command buffer");
    vkCmdBindPipeline(ctx.pcb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(ctx.pcb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                            0, 1, &dset, 0, nullptr);
    vkCmdPushConstants(ctx.pcb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof push, &push);
    EXPECT_REJECT(vkCmdDispatch(ctx.pcb, 1, 1, 1),
                  "protected dispatch rejects unprotected storage buffers");
    vkEndCommandBuffer(ctx.pcb);

    // Explicit transfer/copy rules.
    {
        VkBufferCopy cp{0, 0, 64};
        VK_CHECK(vkResetCommandBuffer(ctx.ucb, 0));
        EXPECT(begin_cb(ctx.ucb), "begin command buffer");
        EXPECT_REJECT(vkCmdCopyBuffer(ctx.ucb, a.buffer, c.buffer, 1, &cp),
                      "unprotected copy rejects protected source/target");
        EXPECT_REJECT(vkCmdFillBuffer(ctx.ucb, c.buffer, 0, 64, 0x1234),
                      "unprotected fill rejects protected target");
        const uint32_t pattern[4] = {1, 2, 3, 4};
        EXPECT_REJECT(vkCmdUpdateBuffer(ctx.ucb, c.buffer, 0, 16, pattern),
                      "unprotected update rejects protected target");
        vkEndCommandBuffer(ctx.ucb);

        VK_CHECK(vkResetCommandBuffer(ctx.pcb, 0));
        EXPECT(begin_cb(ctx.pcb), "begin command buffer");
        EXPECT_REJECT(vkCmdCopyBuffer(ctx.pcb, a.buffer, ua.buffer, 1, &cp),
                      "protected copy rejects unprotected destination write");
        // Copy protected->protected and unprotected->protected are valid.
        vkCmdCopyBuffer(ctx.pcb, a.buffer, c.buffer, 1, &cp);
        vkCmdCopyBuffer(ctx.pcb, ua.buffer, a.buffer, 1, &cp);
        EXPECT_REJECT(vkCmdFillBuffer(ctx.pcb, ua.buffer, 0, 64, 7),
                      "protected fill rejects unprotected target");
        vkCmdFillBuffer(ctx.pcb, c.buffer, 0, 64, 0x11223344);
        vkCmdUpdateBuffer(ctx.pcb, c.buffer, 0, 16, pattern);
        EXPECT_REJECT(vkCmdUpdateBuffer(ctx.pcb, ua.buffer, 0, 16, pattern),
                      "protected update rejects unprotected target");
        vkEndCommandBuffer(ctx.pcb);
    }

    // Query / indirect restrictions in protected command buffers.
    {
        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 1;
        VkQueryPool qpool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateQueryPool(ctx.dev, &qpci, nullptr, &qpool));
        VK_CHECK(vkResetCommandBuffer(ctx.pcb, 0));
        EXPECT(begin_cb(ctx.pcb), "begin command buffer");
        EXPECT_REJECT(vkCmdResetQueryPool(ctx.pcb, qpool, 0, 1),
                      "protected command buffer rejects reset query");
        EXPECT_REJECT(vkCmdWriteTimestamp(ctx.pcb,
                                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                          qpool, 0),
                      "protected command buffer rejects timestamp query");
        vkEndCommandBuffer(ctx.pcb);
        vkDestroyQueryPool(ctx.dev, qpool, nullptr);
    }
    // Indirect compute in protected command buffer requires a valid descriptor
    // set + unprotected indirect buffer (indirect buffer usage cannot be
    // protected).  Record must reject the indirect operation itself.
    {
        write_set(a.buffer, b.buffer, c.buffer);
        Buffer indirect;
        EXPECT(make_buffer(ctx.dev, 16,
                           VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           0, true, &indirect),
               "unprotected indirect buffer");
        VkDispatchIndirectCommand cmd{1, 1, 1};
        void* ip = nullptr;
        VK_CHECK(vkMapMemory(ctx.dev, indirect.memory, 0, VK_WHOLE_SIZE, 0,
                             &ip));
        std::memcpy(ip, &cmd, sizeof cmd);
        vkUnmapMemory(ctx.dev, indirect.memory);
        VK_CHECK(vkResetCommandBuffer(ctx.pcb, 0));
        EXPECT(begin_cb(ctx.pcb), "begin command buffer");
        vkCmdBindPipeline(ctx.pcb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(ctx.pcb, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                                0, 1, &dset, 0, nullptr);
        EXPECT_REJECT(vkCmdDispatchIndirect(ctx.pcb, indirect.buffer, 0),
                      "protected command buffer rejects indirect dispatch");
        vkEndCommandBuffer(ctx.pcb);
        destroy_buffer(ctx.dev, &indirect);
    }

    // Cleanup.
    vkDestroyPipeline(ctx.dev, pipe, nullptr);
    vkDestroyShaderModule(ctx.dev, cs, nullptr);
    vkDestroyDescriptorPool(ctx.dev, dpool, nullptr);
    vkDestroyPipelineLayout(ctx.dev, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.dev, dsl, nullptr);
    destroy_buffer(ctx.dev, &ua);
    destroy_buffer(ctx.dev, &ub);
    destroy_buffer(ctx.dev, &uc);
    destroy_buffer(ctx.dev, &stage);
    destroy_buffer(ctx.dev, &a);
    destroy_buffer(ctx.dev, &b);
    destroy_buffer(ctx.dev, &c);
    return true;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

bool make_protected_image(VkDevice dev, uint32_t w, uint32_t h,
                          VkFormat fmt, VkImageUsageFlags usage,
                          VkImageCreateFlags flags, Image* out) {
    if (!create_image_raw(dev, w, h, fmt, usage, flags, &out->image)) {
        ++g_failures;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(dev, out->image, &req);
    const uint32_t type = (flags & VK_IMAGE_CREATE_PROTECTED_BIT)
                              ? g_protected_type
                              : g_unprotected_type;
    EXPECT((req.memoryTypeBits & (1u << type)) != 0,
           "image memoryTypeBits select the matching protection type");
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    if (vkAllocateMemory(dev, &ai, nullptr, &out->memory) != VK_SUCCESS ||
        vkBindImageMemory(dev, out->image, out->memory, 0) != VK_SUCCESS) {
        ++g_failures;
        return false;
    }
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(dev, &vi, nullptr, &out->view) != VK_SUCCESS) {
        ++g_failures;
        return false;
    }
    return true;
}

void destroy_image(VkDevice dev, Image* img) {
    if (img->view) vkDestroyImageView(dev, img->view, nullptr);
    if (img->image) vkDestroyImage(dev, img->image, nullptr);
    if (img->memory) vkFreeMemory(dev, img->memory, nullptr);
    *img = Image{};
}

// ---------------------------------------------------------------------------
// Protected graphics draw + attachment protection matrix
// ---------------------------------------------------------------------------
bool test_protected_draw(MainCtx& ctx, std::vector<uint8_t>& dump) {
    constexpr uint32_t W = 16, H = 16;
    Image pimg, uimg;
    EXPECT(make_protected_image(
               ctx.dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
               VK_IMAGE_CREATE_PROTECTED_BIT, &pimg),
           "protected 16x16 colour image");
    EXPECT(make_protected_image(
               ctx.dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
               0, &uimg),
           "unprotected 16x16 colour image");

    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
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
    VK_CHECK(vkCreateRenderPass(ctx.dev, &rpi, nullptr, &rp));
    auto make_fb = [&](Image& img) -> VkFramebuffer {
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &img.view;
        fbi.width = W;
        fbi.height = H;
        fbi.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        if (vkCreateFramebuffer(ctx.dev, &fbi, nullptr, &fb) != VK_SUCCESS) {
            ++g_failures;
            return VK_NULL_HANDLE;
        }
        return fb;
    };
    VkFramebuffer pfb = make_fb(pimg);
    VkFramebuffer ufb = make_fb(uimg);

    // Attachment protection matrix at render-pass begin record time.
    VkClearValue clear{};
    clear.color.float32[0] = 0.0f;
    clear.color.float32[1] = 0.0f;
    clear.color.float32[2] = 0.0f;
    clear.color.float32[3] = 1.0f;
    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = rp;
    rpbi.renderArea = {{0, 0}, {W, H}};
    rpbi.clearValueCount = 1;
    rpbi.pClearValues = &clear;
    // protected command -> unprotected attachment rejected
    {
        rpbi.framebuffer = ufb;
        VK_CHECK(vkResetCommandBuffer(ctx.pcb, 0));
        EXPECT(begin_cb(ctx.pcb), "begin command buffer");
        EXPECT_REJECT(vkCmdBeginRenderPass(ctx.pcb, &rpbi,
                                           VK_SUBPASS_CONTENTS_INLINE),
                      "protected render pass rejects unprotected attachment");
        vkEndCommandBuffer(ctx.pcb);
        // unprotected command -> protected attachment rejected
        rpbi.framebuffer = pfb;
        VK_CHECK(vkResetCommandBuffer(ctx.ucb, 0));
        EXPECT(begin_cb(ctx.ucb), "begin command buffer");
        EXPECT_REJECT(vkCmdBeginRenderPass(ctx.ucb, &rpbi,
                                           VK_SUBPASS_CONTENTS_INLINE),
                      "unprotected render pass rejects protected attachment");
        vkEndCommandBuffer(ctx.ucb);
    }

    // Graphics pipeline (default core 1.1 pipeline, usable in both command
    // buffer kinds).
    VkShaderModule vs = load_module(
        ctx.dev, std::string(AURORA_SPV_DIR) + "/triangle.vert.spv");
    VkShaderModule fs = load_module(
        ctx.dev, std::string(AURORA_SPV_DIR) + "/triangle.frag.spv");
    if (!vs || !fs) return false;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.dev, &pli, nullptr, &layout));
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkVertexInputBindingDescription vbd{0, 20, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vad[2]{};
    vad[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    vad[1] = {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 8};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &vbd;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = vad;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, static_cast<float>(W), static_cast<float>(H), 0, 1};
    VkRect2D sc{{0, 0}, {W, H}};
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
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                         VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vis;
    gpci.pInputAssemblyState = &ias;
    gpci.pViewportState = &vps;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cbs;
    gpci.layout = layout;
    gpci.renderPass = rp;
    gpci.subpass = 0;
    VkPipeline gpipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(ctx.dev, VK_NULL_HANDLE, 1, &gpci,
                                       nullptr, &gpipe));

    struct Vertex {
        float pos[2];
        float color[3];
    };
    const Vertex verts[3] = {
        {{-0.8f, -0.8f}, {1.0f, 0.0f, 0.0f}},
        {{0.8f, -0.8f}, {0.0f, 1.0f, 0.0f}},
        {{0.0f, 0.8f}, {0.0f, 0.0f, 1.0f}},
    };
    Buffer vbuf;
    EXPECT(make_buffer(ctx.dev, sizeof verts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                       0, true, &vbuf),
           "unprotected vertex buffer");
    {
        void* vpdata = nullptr;
        VK_CHECK(vkMapMemory(ctx.dev, vbuf.memory, 0, VK_WHOLE_SIZE, 0,
                             &vpdata));
        std::memcpy(vpdata, verts, sizeof verts);
        vkUnmapMemory(ctx.dev, vbuf.memory);
    }
    Buffer out;
    EXPECT(make_buffer(ctx.dev, W * H * 4,
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       VK_BUFFER_CREATE_PROTECTED_BIT, false, &out),
           "protected draw readback buffer");

    VK_CHECK(vkResetCommandBuffer(ctx.pcb, 0));
    EXPECT(begin_cb(ctx.pcb), "begin command buffer");
    rpbi.framebuffer = pfb;
    vkCmdBeginRenderPass(ctx.pcb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.pcb, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe);
    {
        VkClearAttachment ca{};
        ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ca.colorAttachment = 0;
        ca.clearValue = clear;
        VkClearRect cr{};
        cr.rect = {{0, 0}, {W, H}};
        cr.baseArrayLayer = 0;
        cr.layerCount = 1;
        vkCmdClearAttachments(ctx.pcb, 1, &ca, 1, &cr);
    }
    VkDeviceSize voff = 0;
    vkCmdBindVertexBuffers(ctx.pcb, 0, 1, &vbuf.buffer, &voff);
    vkCmdDraw(ctx.pcb, 3, 1, 0, 0);
    vkCmdEndRenderPass(ctx.pcb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {W, H, 1};
    vkCmdCopyImageToBuffer(ctx.pcb, pimg.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out.buffer,
                           1, &region);
    EXPECT(vkEndCommandBuffer(ctx.pcb) == VK_SUCCESS,
           "end protected draw command buffer");
    VkProtectedSubmitInfo psi{};
    psi.sType = VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO;
    psi.protectedSubmit = VK_TRUE;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext = &psi;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.pcb;
    EXPECT_RESULT(vkQueueSubmit(ctx.pq, 1, &si, VK_NULL_HANDLE), VK_SUCCESS,
                  "submit protected draw");
    EXPECT(vkQueueWaitIdle(ctx.pq) == VK_SUCCESS, "wait protected draw");
    std::vector<uint8_t> out_pixels(W * H * 4, 0xCC);
    EXPECT_RESULT(aurora_icd_test_read_protected_memory(
                      ctx.dev, out.memory, 0, out_pixels.size(),
                      out_pixels.data()),
                  VK_SUCCESS, "read protected draw output via test hook");
    uint32_t nonzero = 0;
    for (size_t i = 0; i + 3 < out_pixels.size(); i += 4)
        if (out_pixels[i] || out_pixels[i + 1] || out_pixels[i + 2])
            ++nonzero;
    EXPECT(nonzero > 0, "protected draw produced non-background pixels");
    const size_t center = ((H / 2) * W + (W / 2)) * 4;
    EXPECT(out_pixels[center + 3] == 0xFF,
           "protected draw centre pixel alpha is opaque");
    dump.insert(dump.end(), out_pixels.begin(), out_pixels.end());
    std::printf("protected draw: 16x16 RGBA8 readback OK\n");

    // Protected command buffer drawing into an unprotected attachment was
    // already rejected at BeginRenderPass above; verify a protected draw
    // command referencing an unprotected readback buffer is also rejected.
    {
        Buffer uout;
        EXPECT(make_buffer(ctx.dev, W * H * 4,
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           0, true, &uout),
               "unprotected readback buffer");
        VK_CHECK(vkResetCommandBuffer(ctx.pcb, 0));
        EXPECT(begin_cb(ctx.pcb), "begin command buffer");
        vkCmdBeginRenderPass(ctx.pcb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(ctx.pcb, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe);
        vkCmdBindVertexBuffers(ctx.pcb, 0, 1, &vbuf.buffer, &voff);
        vkCmdDraw(ctx.pcb, 3, 1, 0, 0);
        vkCmdEndRenderPass(ctx.pcb);
        EXPECT_REJECT(
            vkCmdCopyImageToBuffer(ctx.pcb, pimg.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   uout.buffer, 1, &region),
            "protected image-to-buffer copy rejects unprotected destination");
        vkEndCommandBuffer(ctx.pcb);
        destroy_buffer(ctx.dev, &uout);
    }

    destroy_buffer(ctx.dev, &out);
    destroy_buffer(ctx.dev, &vbuf);
    vkDestroyPipeline(ctx.dev, gpipe, nullptr);
    vkDestroyPipelineLayout(ctx.dev, layout, nullptr);
    vkDestroyShaderModule(ctx.dev, fs, nullptr);
    vkDestroyShaderModule(ctx.dev, vs, nullptr);
    vkDestroyFramebuffer(ctx.dev, pfb, nullptr);
    vkDestroyFramebuffer(ctx.dev, ufb, nullptr);
    vkDestroyRenderPass(ctx.dev, rp, nullptr);
    destroy_image(ctx.dev, &uimg);
    destroy_image(ctx.dev, &pimg);
    return true;
}

// ---------------------------------------------------------------------------
// Execution-time descriptor protection check (update after recording)
// ---------------------------------------------------------------------------
bool test_descriptor_mutation_negative(VkPhysicalDevice phys) {
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue uq = VK_NULL_HANDLE, pq = VK_NULL_HANDLE;
    EXPECT_RESULT(create_device_impl(
                      phys, {0, VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT}, true,
                      false, false, false, nullptr, &dev),
                  VK_SUCCESS, "fresh protected device for mutation negative");
    if (!dev) return false;
    VkDeviceQueueInfo2 qi{};
    qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
    qi.queueIndex = 0;
    qi.queueFamilyIndex = 0;
    qi.flags = 0;
    vkGetDeviceQueue2(dev, &qi, &uq);
    qi.flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
    vkGetDeviceQueue2(dev, &qi, &pq);
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = 0;
    pci.flags = VK_COMMAND_POOL_CREATE_PROTECTED_BIT |
                VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateCommandPool(dev, &pci, nullptr, &pool), VK_SUCCESS,
                  "fresh protected pool");
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    EXPECT_RESULT(vkAllocateCommandBuffers(dev, &ai, &cb), VK_SUCCESS,
                  "fresh protected cb");
    constexpr uint32_t N = 64;
    const VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    Buffer a, b, c, ua;
    make_buffer(dev, N * 4, su, VK_BUFFER_CREATE_PROTECTED_BIT, false, &a);
    make_buffer(dev, N * 4, su, VK_BUFFER_CREATE_PROTECTED_BIT, false, &b);
    make_buffer(dev, N * 4, su, VK_BUFFER_CREATE_PROTECTED_BIT, false, &c);
    make_buffer(dev, N * 4, su, 0, true, &ua);
    VkDescriptorSetLayoutBinding binds[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli{};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = 3;
    dli.pBindings = binds;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl);
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(dev, &pli, nullptr, &layout);
    VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &sz;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    vkCreateDescriptorPool(dev, &dpi, nullptr, &dpool);
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    vkAllocateDescriptorSets(dev, &dsai, &dset);
    auto update_set = [&](VkBuffer a0, VkBuffer b0, VkBuffer c0) {
        VkDescriptorBufferInfo infos[3] = {
            {a0, 0, N * 4}, {b0, 0, N * 4}, {c0, 0, N * 4}};
        VkWriteDescriptorSet w[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = dset;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(dev, 3, w, 0, nullptr);
    };
    update_set(a.buffer, b.buffer, c.buffer);
    VkShaderModule cs = load_module(
        dev, std::string(AURORA_SPV_DIR) + "/vecadd.spv");
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = cs;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vkBeginCommandBuffer(cb, &bi);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                            &dset, 0, nullptr);
    struct Push { uint32_t n; float scale; } push{N, 2.0f};
    vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof push, &push);
    vkCmdDispatch(cb, 1, 1, 1);
    vkEndCommandBuffer(cb);
    // Mutate a bound storage-buffer descriptor to an unprotected buffer after
    // recording and before submission: execution-time validation must reject.
    update_set(ua.buffer, b.buffer, c.buffer);
    VkProtectedSubmitInfo psi{};
    psi.sType = VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO;
    psi.protectedSubmit = VK_TRUE;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext = &psi;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VkResult r = vkQueueSubmit(pq, 1, &si, VK_NULL_HANDLE);
    EXPECT(r != VK_SUCCESS,
           "post-record unprotected descriptor mutation rejected at submit");
    (void)uq;
    // Device may be marked lost; cleanup still releases objects.
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyShaderModule(dev, cs, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipelineLayout(dev, layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    destroy_buffer(dev, &ua);
    destroy_buffer(dev, &a);
    destroy_buffer(dev, &b);
    destroy_buffer(dev, &c);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyDevice(dev, nullptr);
    std::printf("protected descriptor mutation negative: OK\n");
    return true;
}

bool test_pipeline_protected_access(VkPhysicalDevice phys) {
    VkDevice dev = VK_NULL_HANDLE;
    if (create_device_impl(
            phys, {0, VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT}, true, false,
            false, true, "VK_EXT_pipeline_protected_access", &dev) !=
        VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: PPA device create\n");
        ++g_failures;
        return false;
    }
    VkQueue uq = VK_NULL_HANDLE, pq = VK_NULL_HANDLE;
    VkDeviceQueueInfo2 qi{};
    qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
    qi.queueFamilyIndex = 0;
    qi.queueIndex = 0;
    vkGetDeviceQueue2(dev, &qi, &uq);
    qi.flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT;
    vkGetDeviceQueue2(dev, &qi, &pq);
    EXPECT(uq != VK_NULL_HANDLE && pq != VK_NULL_HANDLE,
           "PPA queues resolved");

    VkCommandPool upool = VK_NULL_HANDLE, ppool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = 0;
    EXPECT_RESULT(vkCreateCommandPool(dev, &cpci, nullptr, &upool),
                  VK_SUCCESS, "PPA unprotected pool");
    cpci.flags = VK_COMMAND_POOL_CREATE_PROTECTED_BIT;
    EXPECT_RESULT(vkCreateCommandPool(dev, &cpci, nullptr, &ppool),
                  VK_SUCCESS, "PPA protected pool");
    VkCommandBuffer ucb = VK_NULL_HANDLE, pcb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    cbai.commandPool = upool;
    EXPECT_RESULT(vkAllocateCommandBuffers(dev, &cbai, &ucb), VK_SUCCESS,
                  "PPA unprotected cb");
    cbai.commandPool = ppool;
    EXPECT_RESULT(vkAllocateCommandBuffers(dev, &cbai, &pcb), VK_SUCCESS,
                  "PPA protected cb");

    VkDescriptorSetLayoutBinding binds[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli{};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = 3;
    dli.pBindings = binds;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.size = 8;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &pli, nullptr, &layout));
    VkShaderModule cs = load_module(
        dev, std::string(AURORA_SPV_DIR) + "/vecadd.spv");
    if (!cs) return false;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = cs;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline base = VK_NULL_HANDLE;
    VkPipeline no_prot = VK_NULL_HANDLE;
    VkPipeline only_prot = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi,
                                           nullptr, &base),
                  VK_SUCCESS, "PPA default pipeline created");
    cpi.flags = VK_PIPELINE_CREATE_NO_PROTECTED_ACCESS_BIT_EXT;
    EXPECT_RESULT(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi,
                                           nullptr, &no_prot),
                  VK_SUCCESS, "PPA no-protected pipeline created");
    cpi.flags = VK_PIPELINE_CREATE_PROTECTED_ACCESS_ONLY_BIT_EXT;
    EXPECT_RESULT(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi,
                                           nullptr, &only_prot),
                  VK_SUCCESS, "PPA protected-only pipeline created");
    cpi.flags = VK_PIPELINE_CREATE_NO_PROTECTED_ACCESS_BIT_EXT |
                VK_PIPELINE_CREATE_PROTECTED_ACCESS_ONLY_BIT_EXT;
    VkPipeline both = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi,
                                           nullptr, &both),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "PPA mutually exclusive flags rejected");

    auto begin = [&](VkCommandBuffer cb) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkResetCommandBuffer(cb, 0);
        return vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS;
    };
    EXPECT(begin(ucb), "PPA begin unprotected cb");
    EXPECT(capture_stderr([&] {
               vkCmdBindPipeline(ucb, VK_PIPELINE_BIND_POINT_COMPUTE, base);
           }).empty(),
           "default pipeline binds in unprotected cb");
    EXPECT_REJECT(
        vkCmdBindPipeline(ucb, VK_PIPELINE_BIND_POINT_COMPUTE, only_prot),
        "protected-access-only pipeline rejected in unprotected cb");
    EXPECT(capture_stderr([&] {
               vkCmdBindPipeline(ucb, VK_PIPELINE_BIND_POINT_COMPUTE, no_prot);
           }).empty(),
           "no-protected-access pipeline binds in unprotected cb");
    EXPECT(vkEndCommandBuffer(ucb) == VK_SUCCESS, "PPA end unprotected cb");

    EXPECT(begin(pcb), "PPA begin protected cb");
    EXPECT(capture_stderr([&] {
               vkCmdBindPipeline(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, base);
           }).empty(),
           "default pipeline binds in protected cb");
    EXPECT_REJECT(
        vkCmdBindPipeline(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, no_prot),
        "no-protected-access pipeline rejected in protected cb");
    EXPECT(capture_stderr([&] {
               vkCmdBindPipeline(pcb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 only_prot);
           }).empty(),
           "protected-access-only pipeline binds in protected cb");
    EXPECT(vkEndCommandBuffer(pcb) == VK_SUCCESS, "PPA end protected cb");

    if (base) vkDestroyPipeline(dev, base, nullptr);
    if (no_prot) vkDestroyPipeline(dev, no_prot, nullptr);
    if (only_prot) vkDestroyPipeline(dev, only_prot, nullptr);
    vkDestroyShaderModule(dev, cs, nullptr);
    vkDestroyPipelineLayout(dev, layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyCommandPool(dev, upool, nullptr);
    vkDestroyCommandPool(dev, ppool, nullptr);
    vkDestroyDevice(dev, nullptr);
    std::printf("protected pipeline access: OK\n");
    return true;
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with no live objects");
    const char* backend = std::getenv("AURORA_VK_BACKEND");
    const bool sim = backend && std::strcmp(backend, "sim") == 0;
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: vkCreateInstance\n");
        return 1;
    }
    test_instance_extensions(inst);
    uint32_t count = 1;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    if (vkEnumeratePhysicalDevices(inst, &count, &phys) != VK_SUCCESS ||
        count != 1) {
        std::fprintf(stderr, "FAIL: vkEnumeratePhysicalDevices\n");
        return 1;
    }

    bool ok = true;
    test_feature_queries(phys);
    test_feature_gating(phys);
    ok = test_pipeline_protected_access(phys) && ok;

    MainCtx ctx;
    ctx.sim = sim;
    std::vector<uint8_t> dump;
    if (test_queue_selection(phys, ctx)) {
        test_alloc_and_bind(phys, ctx.dev);
        ok = test_protected_map_memory2(phys) && ok;
        test_submission_matrix(ctx);
        ok = test_protected_compute(ctx, dump) && ok;
        ok = test_protected_draw(ctx, dump) && ok;
    } else {
        ok = false;
    }
    if (ctx.dev) {
        if (ctx.upool) vkDestroyCommandPool(ctx.dev, ctx.upool, nullptr);
        if (ctx.ppool) vkDestroyCommandPool(ctx.dev, ctx.ppool, nullptr);
        vkDestroyDevice(ctx.dev, nullptr);
    }
    test_descriptor_mutation_negative(phys);

    vkDestroyInstance(inst, nullptr);

    if (const char* dump_path = std::getenv("AURORA_PROTECTED_DUMP")) {
        std::ofstream f(dump_path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "FAIL: cannot write dump %s\n", dump_path);
            ++g_failures;
        } else {
            f.write(reinterpret_cast<const char*>(dump.data()),
                    static_cast<std::streamsize>(dump.size()));
        }
    }
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_protected_memory: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_protected_memory: PASS%s\n",
                sim ? " (RTL backend)" : "");
    return 0;
}
