// Aurora Vulkan ICD -- a Vulkan 1.3 compute-only driver for the AISA
// RefBackend.
//
// This file is the loader-facing ICD.  It implements the ICD interface
// (vk_icdGetInstanceProcAddr / vk_icdGetPhysicalDeviceProcAddr /
// vk_icdNegotiateLoaderICDInterfaceVersion) plus the Vulkan object model and
// compute command path:
//
//   Vulkan app -> loader -> libvulkan_aurora.so -> spirv2aisa -> RefBackend
//
// Execution is synchronous: vkQueueSubmit runs the submitted command buffers
// immediately.  This is a reference driver, not a performance implementation.
// Unsupported Vulkan features fail loudly with VK_ERROR_FEATURE_NOT_PRESENT or
// VK_ERROR_INITIALIZATION_FAILED and a log line; nothing is silently ignored.
#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "aurora/backend.hpp"
#include "aurora/compiler.hpp"

// ---------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------
namespace {

void icd_log(const char* level, const char* fmt, ...) {
    std::fprintf(stderr, "aurora-icd: %s: ", level);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
}

#define ICD_ERROR(...) icd_log("error", __VA_ARGS__)
#define ICD_WARN(...) icd_log("warning", __VA_ARGS__)
#define ICD_INFO(...) icd_log("info", __VA_ARGS__)

constexpr uint32_t kMagic = 0x4155524Fu;  // "AURO"
constexpr uint32_t kMaxPushConstantBytes = aurora::abi::PUSH_CONSTANT_MAX_BYTES;
constexpr uint32_t kApiVersion = VK_API_VERSION_1_3;
constexpr uint64_t kHeapSize = 256ull * 1024 * 1024;

enum class ObjType : uint32_t {
    Instance = 1,
    PhysicalDevice,
    Device,
    Queue,
    CommandBuffer,
    DeviceMemory,
    Buffer,
    Image,
    ImageView,
    Sampler,
    BufferView,
    ShaderModule,
    DescriptorSetLayout,
    DescriptorPool,
    DescriptorSet,
    PipelineLayout,
    Pipeline,
    PipelineCache,
    CommandPool,
    Fence,
    Semaphore,
    Event,
};

struct ObjHeader {
    // The loader owns the first word of every dispatchable object: it stores
    // its dispatch-table pointer there (see the vk_icd.h contract).  Our own
    // magic/type live immediately after it.
    VK_LOADER_DATA loader_data;
    uint32_t magic = kMagic;
    ObjType type = ObjType::Instance;
};

std::atomic<int> g_live_objects{0};

template <typename T, typename... Args>
T* new_obj(Args&&... args) {
    T* p = new T(std::forward<Args>(args)...);
    set_loader_magic_value(p);
    p->h.magic = kMagic;
    ++g_live_objects;
    return p;
}

template <typename T>
void free_obj(T* p) {
    if (!p) return;
    if (p->h.magic != kMagic) {
        ICD_ERROR("destroy of an invalid handle (bad magic)");
        return;
    }
    p->h.magic = 0;
    --g_live_objects;
    delete p;
}

bool is_obj(const ObjHeader* h, ObjType t) {
    return h && h->magic == kMagic && h->type == t;
}

}  // namespace

// ---------------------------------------------------------------------------
// Object definitions
// ---------------------------------------------------------------------------

struct VkPhysicalDevice_T {
    ObjHeader h;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceFeatures features{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkQueueFamilyProperties queue_family{};
};

struct VkInstance_T {
    ObjHeader h;
    uint32_t api_version = kApiVersion;
};

struct AuroraBufferDesc {
    uint64_t address = 0;
    uint64_t range = 0;
    bool valid = false;
};

struct VkDescriptorSet_T;

struct VkDevice_T;

struct VkQueue_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
};

struct VkDeviceMemory_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    uint64_t base = 0;
    VkDeviceSize size = 0;
    bool mapped = false;
};

struct VkBuffer_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkDeviceSize size = 0;
    VkBufferUsageFlags usage = 0;
    bool bound = false;
    VkDeviceMemory_T* memory = nullptr;
    VkDeviceSize memory_offset = 0;
    uint64_t device_address = 0;
};

struct VkImage_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
};

struct VkImageView_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
};

struct VkSampler_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
};

struct VkBufferView_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
};

struct VkShaderModule_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    std::vector<uint32_t> code;
};

struct LayoutBinding {
    uint32_t binding = 0;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    uint32_t count = 1;
    VkShaderStageFlags stages = 0;
};

struct VkDescriptorSetLayout_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    std::vector<LayoutBinding> bindings;
};

struct VkPipelineLayout_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    std::vector<VkDescriptorSetLayout_T*> set_layouts;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> slot_offsets;
    uint32_t push_size = 0;
    std::vector<VkPushConstantRange> push_ranges;
};

struct VkDescriptorPool_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    uint32_t max_sets = 0;
    std::vector<VkDescriptorSet_T*> sets;
};

struct VkDescriptorSet_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkDescriptorPool_T* pool = nullptr;
    VkDescriptorSetLayout_T* layout = nullptr;
    std::map<uint32_t, AuroraBufferDesc> buffers;
};

struct VkPipeline_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkPipelineLayout_T* layout = nullptr;
    aurora::Kernel kernel;  // code/smem template; constants filled at dispatch
    std::vector<aurora::BindingSlot> used_bindings;
    uint32_t local_size[3] = {1, 1, 1};
};

struct VkPipelineCache_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
};

struct VkCommandPool_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    uint32_t family = 0;
    VkCommandPoolCreateFlags flags = 0;
    std::vector<struct VkCommandBuffer_T*> buffers;
};

struct Cmd {
    enum class Kind {
        Dispatch,
        CopyBuffer,
        FillBuffer,
        UpdateBuffer,
        Barrier,
    } kind = Kind::Dispatch;

    // Dispatch snapshot (push constants are captured at record time, matching
    // Vulkan; descriptor sets are dereferenced at submit time).
    VkPipeline_T* pipeline = nullptr;
    std::vector<std::pair<uint32_t, VkDescriptorSet_T*>> sets;
    uint8_t push[kMaxPushConstantBytes] = {0};
    uint32_t gx = 1, gy = 1, gz = 1;

    // Copy/fill/update.
    VkBuffer_T* src = nullptr;
    VkBuffer_T* dst = nullptr;
    uint64_t src_offset = 0;
    uint64_t dst_offset = 0;
    uint64_t size = 0;
    uint32_t fill = 0;
    uint64_t update_offset = 0;
    std::vector<uint8_t> update_data;
};

struct VkCommandBuffer_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkCommandPool_T* pool = nullptr;
    bool recording = false;
    bool executable = false;
    VkPipeline_T* pipeline = nullptr;
    std::vector<std::pair<uint32_t, VkDescriptorSet_T*>> bound_sets;
    uint8_t push[kMaxPushConstantBytes] = {0};
    std::vector<Cmd> cmds;
};

struct VkFence_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    bool signaled = false;
};

struct VkSemaphore_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkSemaphoreType type = VK_SEMAPHORE_TYPE_BINARY;
    uint64_t value = 0;
};

struct VkEvent_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    bool signaled = false;
};

struct VkDevice_T {
    ObjHeader h;
    VkInstance_T* instance = nullptr;
    VkPhysicalDevice_T* phys = nullptr;
    aurora::Memory memory;
    std::unique_ptr<aurora::AuroraBackend> backend;
    bool lost = false;
    VkQueue_T queue{};
    VkPhysicalDeviceProperties props{};
};

namespace {

VkPhysicalDevice_T g_physical;
bool g_physical_initialized = false;

VkPhysicalDevice_T* physical_device() {
    if (!g_physical_initialized) {
        set_loader_magic_value(&g_physical);
        g_physical.h.magic = kMagic;
        g_physical.h.type = ObjType::PhysicalDevice;
        VkPhysicalDeviceProperties& p = g_physical.props;
        p.apiVersion = kApiVersion;
        p.driverVersion = 1;
        p.vendorID = 0x4155;  // "AU"
        p.deviceID = 0x0001;
        p.deviceType = VK_PHYSICAL_DEVICE_TYPE_OTHER;
        std::snprintf(p.deviceName, sizeof p.deviceName,
                      "Aurora GPU (AISA RefBackend)");
        p.pipelineCacheUUID[0] = 0xA0;
        p.pipelineCacheUUID[1] = 0x52;

        VkPhysicalDeviceLimits& l = p.limits;
        std::memset(&l, 0, sizeof l);
        l.maxImageDimension1D = 1;
        l.maxImageDimension2D = 1;
        l.maxImageDimension3D = 1;
        l.maxImageDimensionCube = 1;
        l.maxImageArrayLayers = 1;
        l.maxTexelBufferElements = 0;
        l.maxUniformBufferRange = 65536;
        l.maxStorageBufferRange = kHeapSize;
        l.maxPushConstantsSize = kMaxPushConstantBytes;
        l.maxMemoryAllocationCount = 4096;
        l.maxSamplerAllocationCount = 0;
        l.bufferImageGranularity = 1;
        l.sparseAddressSpaceSize = 0;
        l.maxBoundDescriptorSets = 8;
        l.maxPerStageDescriptorSamplers = 0;
        l.maxPerStageDescriptorUniformBuffers = 16;
        l.maxPerStageDescriptorStorageBuffers = 16;
        l.maxPerStageDescriptorSampledImages = 0;
        l.maxPerStageDescriptorStorageImages = 0;
        l.maxPerStageDescriptorInputAttachments = 0;
        l.maxPerStageResources = 32;
        l.maxDescriptorSetSamplers = 0;
        l.maxDescriptorSetUniformBuffers = 64;
        l.maxDescriptorSetUniformBuffersDynamic = 0;
        l.maxDescriptorSetStorageBuffers = 64;
        l.maxDescriptorSetStorageBuffersDynamic = 0;
        l.maxDescriptorSetSampledImages = 0;
        l.maxDescriptorSetStorageImages = 0;
        l.maxDescriptorSetInputAttachments = 0;
        l.maxVertexInputAttributes = 0;
        l.maxVertexInputBindings = 0;
        l.maxVertexInputAttributeOffset = 0;
        l.maxVertexInputBindingStride = 0;
        l.maxVertexOutputComponents = 0;
        l.maxFragmentInputComponents = 0;
        l.maxFragmentOutputAttachments = 0;
        l.maxFragmentCombinedOutputResources = 0;
        l.maxComputeSharedMemorySize = 32 * 1024;
        l.maxComputeWorkGroupCount[0] = 65535;
        l.maxComputeWorkGroupCount[1] = 65535;
        l.maxComputeWorkGroupCount[2] = 65535;
        l.maxComputeWorkGroupInvocations = 128;
        l.maxComputeWorkGroupSize[0] = 128;
        l.maxComputeWorkGroupSize[1] = 128;
        l.maxComputeWorkGroupSize[2] = 128;
        l.subPixelPrecisionBits = 0;
        l.subTexelPrecisionBits = 0;
        l.mipmapPrecisionBits = 0;
        l.maxDrawIndexedIndexValue = 0;
        l.maxDrawIndirectCount = 0;
        l.maxSamplerLodBias = 0;
        l.maxSamplerAnisotropy = 0;
        l.maxViewportDimensions[0] = 1;
        l.maxViewportDimensions[1] = 1;
        l.viewportBoundsRange[0] = 0;
        l.viewportBoundsRange[1] = 0;
        l.viewportSubPixelBits = 0;
        l.minMemoryMapAlignment = 4096;
        l.minTexelBufferOffsetAlignment = 4;
        l.minUniformBufferOffsetAlignment = 16;
        l.minStorageBufferOffsetAlignment = 16;
        l.minTexelOffset = 0;
        l.maxTexelOffset = 0;
        l.minTexelGatherOffset = 0;
        l.maxTexelGatherOffset = 0;
        l.minInterpolationOffset = 0;
        l.maxInterpolationOffset = 0;
        l.subPixelInterpolationOffsetBits = 0;
        l.maxFramebufferWidth = 0;
        l.maxFramebufferHeight = 0;
        l.maxFramebufferLayers = 0;
        l.framebufferColorSampleCounts = 0;
        l.framebufferDepthSampleCounts = 0;
        l.framebufferStencilSampleCounts = 0;
        l.framebufferNoAttachmentsSampleCounts = 0;
        l.maxColorAttachments = 0;
        l.sampledImageColorSampleCounts = 0;
        l.sampledImageIntegerSampleCounts = 0;
        l.sampledImageDepthSampleCounts = 0;
        l.sampledImageStencilSampleCounts = 0;
        l.storageImageSampleCounts = 0;
        l.maxSampleMaskWords = 1;
        l.timestampComputeAndGraphics = VK_FALSE;
        l.timestampPeriod = 0;
        l.maxClipDistances = 0;
        l.maxCullDistances = 0;
        l.maxCombinedClipAndCullDistances = 0;
        l.discreteQueuePriorities = 1;
        l.pointSizeRange[0] = 0;
        l.pointSizeRange[1] = 0;
        l.lineWidthRange[0] = 0;
        l.lineWidthRange[1] = 0;
        l.pointSizeGranularity = 0;
        l.lineWidthGranularity = 0;
        l.strictLines = VK_FALSE;
        l.standardSampleLocations = VK_TRUE;
        l.optimalBufferCopyOffsetAlignment = 1;
        l.optimalBufferCopyRowPitchAlignment = 1;
        l.nonCoherentAtomSize = 64;

        VkPhysicalDeviceFeatures& f = g_physical.features;
        std::memset(&f, 0, sizeof f);

        VkPhysicalDeviceMemoryProperties& mp = g_physical.memory;
        std::memset(&mp, 0, sizeof mp);
        mp.memoryTypeCount = 1;
        mp.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        mp.memoryTypes[0].heapIndex = 0;
        mp.memoryHeapCount = 1;
        mp.memoryHeaps[0].size = kHeapSize;
        mp.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;

        VkQueueFamilyProperties& q = g_physical.queue_family;
        std::memset(&q, 0, sizeof q);
        q.queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        q.queueCount = 1;
        q.timestampValidBits = 0;
        q.minImageTransferGranularity = {1, 1, 1};
        g_physical_initialized = true;
    }
    return &g_physical;
}

bool valid_instance(VkInstance instance) {
    return is_obj(reinterpret_cast<ObjHeader*>(instance), ObjType::Instance);
}

bool valid_device(VkDevice device) {
    return is_obj(reinterpret_cast<ObjHeader*>(device), ObjType::Device);
}

VkResult unsupported(const char* what) {
    ICD_ERROR("%s is not supported by the Aurora compute-only ICD", what);
    return VK_ERROR_FEATURE_NOT_PRESENT;
}

bool device_lost(VkDevice_T* d) {
    if (!d || d->lost) {
        ICD_ERROR("device is lost");
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Function tables
// ---------------------------------------------------------------------------

#define AURORA_FN(name) {#name, reinterpret_cast<PFN_vkVoidFunction>(&name)}

struct FnEntry {
    const char* name;
    PFN_vkVoidFunction fn;
};

bool name_is(const char* a, const char* b) { return std::strcmp(a, b) == 0; }

// Forward declarations for all exported entry points (the tables below need
// their addresses).
extern "C" {
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceVersion(uint32_t*);
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(
    const char*, uint32_t*, VkExtensionProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceLayerProperties(
    uint32_t*, VkLayerProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateInstance(const VkInstanceCreateInfo*,
                                                const VkAllocationCallbacks*,
                                                VkInstance*);
VKAPI_ATTR void VKAPI_CALL vkDestroyInstance(VkInstance,
                                             const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkEnumeratePhysicalDevices(VkInstance, uint32_t*,
                                                          VkPhysicalDevice*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures(
    VkPhysicalDevice, VkPhysicalDeviceFeatures*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties(
    VkPhysicalDevice, VkPhysicalDeviceProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties(
    VkPhysicalDevice, VkFormat, VkFormatProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceImageFormatProperties(
    VkPhysicalDevice, VkFormat, VkImageType, VkImageTiling,
    VkImageUsageFlags, VkImageCreateFlags, VkImageFormatProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties2(
    VkPhysicalDevice, VkPhysicalDeviceProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties2(
    VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties2(
    VkPhysicalDevice, VkFormat, VkFormatProperties2*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceImageFormatProperties2(
    VkPhysicalDevice, const VkPhysicalDeviceImageFormatInfo2*,
    VkImageFormatProperties2*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceSparseImageFormatProperties(
    VkPhysicalDevice, VkFormat, VkImageType, VkSampleCountFlagBits,
    VkImageUsageFlags, VkImageTiling, uint32_t*,
    VkSparseImageFormatProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceExternalBufferProperties(
    VkPhysicalDevice, const VkPhysicalDeviceExternalBufferInfo*,
    VkExternalBufferProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceExternalFenceProperties(
    VkPhysicalDevice, const VkPhysicalDeviceExternalFenceInfo*,
    VkExternalFenceProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceExternalSemaphoreProperties(
    VkPhysicalDevice, const VkPhysicalDeviceExternalSemaphoreInfo*,
    VkExternalSemaphoreProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceLayerProperties(
    VkPhysicalDevice, uint32_t*, VkLayerProperties*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDevice(
    VkPhysicalDevice, const VkDeviceCreateInfo*,
    const VkAllocationCallbacks*, VkDevice*);
VKAPI_ATTR void VKAPI_CALL vkDestroyDevice(VkDevice,
                                           const VkAllocationCallbacks*);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice,
                                                             const char*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue(VkDevice, uint32_t, uint32_t,
                                            VkQueue*);
VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit(VkQueue, uint32_t,
                                             const VkSubmitInfo*, VkFence);
VKAPI_ATTR VkResult VKAPI_CALL vkQueueWaitIdle(VkQueue);
VKAPI_ATTR VkResult VKAPI_CALL vkQueueBindSparse(VkQueue, uint32_t,
                                                 const VkBindSparseInfo*,
                                                 VkFence);
VKAPI_ATTR VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice);
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateMemory(
    VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*,
    VkDeviceMemory*);
VKAPI_ATTR void VKAPI_CALL vkFreeMemory(VkDevice, VkDeviceMemory,
                                        const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkMapMemory(VkDevice, VkDeviceMemory,
                                           VkDeviceSize, VkDeviceSize,
                                           VkMemoryMapFlags, void**);
VKAPI_ATTR void VKAPI_CALL vkUnmapMemory(VkDevice, VkDeviceMemory);
VKAPI_ATTR VkResult VKAPI_CALL vkFlushMappedMemoryRanges(
    VkDevice, uint32_t, const VkMappedMemoryRange*);
VKAPI_ATTR VkResult VKAPI_CALL vkInvalidateMappedMemoryRanges(
    VkDevice, uint32_t, const VkMappedMemoryRange*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceMemoryCommitment(VkDevice,
                                                       VkDeviceMemory,
                                                       VkDeviceSize*);
VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements(
    VkDevice, VkBuffer, VkMemoryRequirements*);
VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory(VkDevice, VkBuffer,
                                                  VkDeviceMemory,
                                                  VkDeviceSize);
VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements(VkDevice, VkImage,
                                                        VkMemoryRequirements*);
VKAPI_ATTR VkResult VKAPI_CALL vkBindImageMemory(VkDevice, VkImage,
                                                 VkDeviceMemory, VkDeviceSize);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateBuffer(VkDevice,
                                              const VkBufferCreateInfo*,
                                              const VkAllocationCallbacks*,
                                              VkBuffer*);
VKAPI_ATTR void VKAPI_CALL vkDestroyBuffer(VkDevice, VkBuffer,
                                           const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateImage(VkDevice,
                                             const VkImageCreateInfo*,
                                             const VkAllocationCallbacks*,
                                             VkImage*);
VKAPI_ATTR void VKAPI_CALL vkDestroyImage(VkDevice, VkImage,
                                          const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateImageView(VkDevice,
                                                 const VkImageViewCreateInfo*,
                                                 const VkAllocationCallbacks*,
                                                 VkImageView*);
VKAPI_ATTR void VKAPI_CALL vkDestroyImageView(VkDevice, VkImageView,
                                              const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSampler(VkDevice,
                                               const VkSamplerCreateInfo*,
                                               const VkAllocationCallbacks*,
                                               VkSampler*);
VKAPI_ATTR void VKAPI_CALL vkDestroySampler(VkDevice, VkSampler,
                                            const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateBufferView(
    VkDevice, const VkBufferViewCreateInfo*, const VkAllocationCallbacks*,
    VkBufferView*);
VKAPI_ATTR void VKAPI_CALL vkDestroyBufferView(VkDevice, VkBufferView,
                                               const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateShaderModule(
    VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*,
    VkShaderModule*);
VKAPI_ATTR void VKAPI_CALL vkDestroyShaderModule(VkDevice, VkShaderModule,
                                                 const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorSetLayout(
    VkDevice, const VkDescriptorSetLayoutCreateInfo*,
    const VkAllocationCallbacks*, VkDescriptorSetLayout*);
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorSetLayout(
    VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorPool(
    VkDevice, const VkDescriptorPoolCreateInfo*,
    const VkAllocationCallbacks*, VkDescriptorPool*);
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorPool(VkDevice, VkDescriptorPool,
                                                   const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkResetDescriptorPool(VkDevice,
                                                     VkDescriptorPool,
                                                     VkDescriptorPoolResetFlags);
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateDescriptorSets(
    VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
VKAPI_ATTR VkResult VKAPI_CALL vkFreeDescriptorSets(VkDevice,
                                                    VkDescriptorPool, uint32_t,
                                                    const VkDescriptorSet*);
VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSets(
    VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t,
    const VkCopyDescriptorSet*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineLayout(
    VkDevice, const VkPipelineLayoutCreateInfo*,
    const VkAllocationCallbacks*, VkPipelineLayout*);
VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineLayout(VkDevice,
                                                   VkPipelineLayout,
                                                   const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateComputePipelines(
    VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*,
    const VkAllocationCallbacks*, VkPipeline*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateGraphicsPipelines(
    VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo*,
    const VkAllocationCallbacks*, VkPipeline*);
VKAPI_ATTR void VKAPI_CALL vkDestroyPipeline(VkDevice, VkPipeline,
                                             const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineCache(
    VkDevice, const VkPipelineCacheCreateInfo*, const VkAllocationCallbacks*,
    VkPipelineCache*);
VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineCache(VkDevice, VkPipelineCache,
                                                  const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPipelineCacheData(VkDevice,
                                                      VkPipelineCache,
                                                      size_t*, void*);
VKAPI_ATTR VkResult VKAPI_CALL vkMergePipelineCaches(
    VkDevice, VkPipelineCache, uint32_t, const VkPipelineCache*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateCommandPool(
    VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*,
    VkCommandPool*);
VKAPI_ATTR void VKAPI_CALL vkDestroyCommandPool(VkDevice, VkCommandPool,
                                                const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandPool(VkDevice, VkCommandPool,
                                                  VkCommandPoolResetFlags);
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateCommandBuffers(
    VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
VKAPI_ATTR void VKAPI_CALL vkFreeCommandBuffers(VkDevice, VkCommandPool,
                                                uint32_t,
                                                const VkCommandBuffer*);
VKAPI_ATTR VkResult VKAPI_CALL vkBeginCommandBuffer(
    VkCommandBuffer, const VkCommandBufferBeginInfo*);
VKAPI_ATTR VkResult VKAPI_CALL vkEndCommandBuffer(VkCommandBuffer);
VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandBuffer(VkCommandBuffer,
                                                    VkCommandBufferResetFlags);
VKAPI_ATTR void VKAPI_CALL vkCmdBindPipeline(VkCommandBuffer,
                                             VkPipelineBindPoint, VkPipeline);
VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorSets(
    VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t,
    const VkDescriptorSet*, uint32_t, const uint32_t*);
VKAPI_ATTR void VKAPI_CALL vkCmdPushConstants(
    VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t, uint32_t,
    const void*);
VKAPI_ATTR void VKAPI_CALL vkCmdDispatch(VkCommandBuffer, uint32_t, uint32_t,
                                         uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdDispatchIndirect(VkCommandBuffer, VkBuffer,
                                                 VkDeviceSize);
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(VkCommandBuffer, VkBuffer, VkBuffer,
                                           uint32_t,
                                           const VkBufferCopy*);
VKAPI_ATTR void VKAPI_CALL vkCmdFillBuffer(VkCommandBuffer, VkBuffer,
                                           VkDeviceSize, VkDeviceSize,
                                           uint32_t);
VKAPI_ATTR void VKAPI_CALL vkCmdUpdateBuffer(VkCommandBuffer, VkBuffer,
                                             VkDeviceSize, VkDeviceSize,
                                             const void*);
VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(
    VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags,
    VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t,
    const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateFence(VkDevice,
                                             const VkFenceCreateInfo*,
                                             const VkAllocationCallbacks*,
                                             VkFence*);
VKAPI_ATTR void VKAPI_CALL vkDestroyFence(VkDevice, VkFence,
                                          const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetFenceStatus(VkDevice, VkFence);
VKAPI_ATTR VkResult VKAPI_CALL vkResetFences(VkDevice, uint32_t,
                                             const VkFence*);
VKAPI_ATTR VkResult VKAPI_CALL vkWaitForFences(VkDevice, uint32_t,
                                               const VkFence*, VkBool32,
                                               uint64_t);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSemaphore(
    VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*,
    VkSemaphore*);
VKAPI_ATTR void VKAPI_CALL vkDestroySemaphore(VkDevice, VkSemaphore,
                                              const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetSemaphoreCounterValue(VkDevice,
                                                          VkSemaphore,
                                                          uint64_t*);
VKAPI_ATTR VkResult VKAPI_CALL vkWaitSemaphores(
    VkDevice, const VkSemaphoreWaitInfo*, uint64_t);
VKAPI_ATTR VkResult VKAPI_CALL vkSignalSemaphore(
    VkDevice, const VkSemaphoreSignalInfo*);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateEvent(VkDevice,
                                             const VkEventCreateInfo*,
                                             const VkAllocationCallbacks*,
                                             VkEvent*);
VKAPI_ATTR void VKAPI_CALL vkDestroyEvent(VkDevice, VkEvent,
                                          const VkAllocationCallbacks*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetEventStatus(VkDevice, VkEvent);
VKAPI_ATTR VkResult VKAPI_CALL vkSetEvent(VkDevice, VkEvent);
VKAPI_ATTR VkResult VKAPI_CALL vkResetEvent(VkDevice, VkEvent);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance,
                                                               const char*);
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceToolProperties(
    VkPhysicalDevice, uint32_t*, VkPhysicalDeviceToolProperties*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceGroupPeerMemoryFeatures(
    VkDevice, uint32_t, uint32_t, uint32_t, VkPeerMemoryFeatureFlags*);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue2(VkDevice,
                                             const VkDeviceQueueInfo2*,
                                             VkQueue*);
}  // extern "C"

const FnEntry kGlobalFns[] = {
    AURORA_FN(vkEnumerateInstanceVersion),
    AURORA_FN(vkEnumerateInstanceExtensionProperties),
    AURORA_FN(vkEnumerateInstanceLayerProperties),
    AURORA_FN(vkCreateInstance),
    AURORA_FN(vkGetInstanceProcAddr),
};

const FnEntry kInstanceFns[] = {
    AURORA_FN(vkDestroyInstance),
    AURORA_FN(vkEnumeratePhysicalDevices),
    AURORA_FN(vkGetPhysicalDeviceFeatures),
    AURORA_FN(vkGetPhysicalDeviceProperties),
    AURORA_FN(vkGetPhysicalDeviceQueueFamilyProperties),
    AURORA_FN(vkGetPhysicalDeviceMemoryProperties),
    AURORA_FN(vkGetPhysicalDeviceFormatProperties),
    AURORA_FN(vkGetPhysicalDeviceImageFormatProperties),
    AURORA_FN(vkGetPhysicalDeviceFeatures2),
    AURORA_FN(vkGetPhysicalDeviceProperties2),
    AURORA_FN(vkGetPhysicalDeviceQueueFamilyProperties2),
    AURORA_FN(vkGetPhysicalDeviceMemoryProperties2),
    AURORA_FN(vkGetPhysicalDeviceFormatProperties2),
    AURORA_FN(vkGetPhysicalDeviceImageFormatProperties2),
    AURORA_FN(vkGetPhysicalDeviceSparseImageFormatProperties),
    AURORA_FN(vkGetPhysicalDeviceExternalBufferProperties),
    AURORA_FN(vkGetPhysicalDeviceExternalFenceProperties),
    AURORA_FN(vkGetPhysicalDeviceExternalSemaphoreProperties),
    AURORA_FN(vkGetPhysicalDeviceToolProperties),
    AURORA_FN(vkEnumerateDeviceExtensionProperties),
    AURORA_FN(vkEnumerateDeviceLayerProperties),
    AURORA_FN(vkCreateDevice),
    AURORA_FN(vkGetDeviceProcAddr),
};

const FnEntry kDeviceFns[] = {
    AURORA_FN(vkDestroyDevice),
    AURORA_FN(vkGetDeviceQueue),
    AURORA_FN(vkGetDeviceQueue2),
    AURORA_FN(vkQueueSubmit),
    AURORA_FN(vkQueueWaitIdle),
    AURORA_FN(vkQueueBindSparse),
    AURORA_FN(vkDeviceWaitIdle),
    AURORA_FN(vkAllocateMemory),
    AURORA_FN(vkFreeMemory),
    AURORA_FN(vkMapMemory),
    AURORA_FN(vkUnmapMemory),
    AURORA_FN(vkFlushMappedMemoryRanges),
    AURORA_FN(vkInvalidateMappedMemoryRanges),
    AURORA_FN(vkGetDeviceMemoryCommitment),
    AURORA_FN(vkGetBufferMemoryRequirements),
    AURORA_FN(vkBindBufferMemory),
    AURORA_FN(vkGetImageMemoryRequirements),
    AURORA_FN(vkBindImageMemory),
    AURORA_FN(vkCreateBuffer),
    AURORA_FN(vkDestroyBuffer),
    AURORA_FN(vkCreateImage),
    AURORA_FN(vkDestroyImage),
    AURORA_FN(vkCreateImageView),
    AURORA_FN(vkDestroyImageView),
    AURORA_FN(vkCreateSampler),
    AURORA_FN(vkDestroySampler),
    AURORA_FN(vkCreateBufferView),
    AURORA_FN(vkDestroyBufferView),
    AURORA_FN(vkCreateShaderModule),
    AURORA_FN(vkDestroyShaderModule),
    AURORA_FN(vkCreateDescriptorSetLayout),
    AURORA_FN(vkDestroyDescriptorSetLayout),
    AURORA_FN(vkCreateDescriptorPool),
    AURORA_FN(vkDestroyDescriptorPool),
    AURORA_FN(vkResetDescriptorPool),
    AURORA_FN(vkAllocateDescriptorSets),
    AURORA_FN(vkFreeDescriptorSets),
    AURORA_FN(vkUpdateDescriptorSets),
    AURORA_FN(vkCreatePipelineLayout),
    AURORA_FN(vkDestroyPipelineLayout),
    AURORA_FN(vkCreateComputePipelines),
    AURORA_FN(vkCreateGraphicsPipelines),
    AURORA_FN(vkDestroyPipeline),
    AURORA_FN(vkCreatePipelineCache),
    AURORA_FN(vkDestroyPipelineCache),
    AURORA_FN(vkGetPipelineCacheData),
    AURORA_FN(vkMergePipelineCaches),
    AURORA_FN(vkCreateCommandPool),
    AURORA_FN(vkDestroyCommandPool),
    AURORA_FN(vkResetCommandPool),
    AURORA_FN(vkAllocateCommandBuffers),
    AURORA_FN(vkFreeCommandBuffers),
    AURORA_FN(vkBeginCommandBuffer),
    AURORA_FN(vkEndCommandBuffer),
    AURORA_FN(vkResetCommandBuffer),
    AURORA_FN(vkCmdBindPipeline),
    AURORA_FN(vkCmdBindDescriptorSets),
    AURORA_FN(vkCmdPushConstants),
    AURORA_FN(vkCmdDispatch),
    AURORA_FN(vkCmdDispatchIndirect),
    AURORA_FN(vkCmdCopyBuffer),
    AURORA_FN(vkCmdFillBuffer),
    AURORA_FN(vkCmdUpdateBuffer),
    AURORA_FN(vkCmdPipelineBarrier),
    AURORA_FN(vkCreateFence),
    AURORA_FN(vkDestroyFence),
    AURORA_FN(vkGetFenceStatus),
    AURORA_FN(vkResetFences),
    AURORA_FN(vkWaitForFences),
    AURORA_FN(vkCreateSemaphore),
    AURORA_FN(vkDestroySemaphore),
    AURORA_FN(vkGetSemaphoreCounterValue),
    AURORA_FN(vkWaitSemaphores),
    AURORA_FN(vkSignalSemaphore),
    AURORA_FN(vkCreateEvent),
    AURORA_FN(vkDestroyEvent),
    AURORA_FN(vkGetEventStatus),
    AURORA_FN(vkSetEvent),
    AURORA_FN(vkResetEvent),
    AURORA_FN(vkGetDeviceGroupPeerMemoryFeatures),
};

PFN_vkVoidFunction find_fn(const FnEntry* table, size_t n, const char* name) {
    for (size_t i = 0; i < n; ++i)
        if (name_is(table[i].name, name)) return table[i].fn;
    return nullptr;
}

PFN_vkVoidFunction lookup_global(const char* name) {
    if (!name) return nullptr;
    return find_fn(kGlobalFns, sizeof(kGlobalFns) / sizeof(kGlobalFns[0]), name);
}

PFN_vkVoidFunction lookup_instance(const char* name) {
    if (!name) return nullptr;
    if (auto f = lookup_global(name)) return f;
    if (auto f = find_fn(kInstanceFns,
                         sizeof(kInstanceFns) / sizeof(kInstanceFns[0]), name))
        return f;
    return find_fn(kDeviceFns, sizeof(kDeviceFns) / sizeof(kDeviceFns[0]),
                   name);
}

PFN_vkVoidFunction lookup_physical(const char* name) {
    if (!name) return nullptr;
    static const char* allowed[] = {
        "vkGetPhysicalDeviceFeatures",
        "vkGetPhysicalDeviceProperties",
        "vkGetPhysicalDeviceQueueFamilyProperties",
        "vkGetPhysicalDeviceMemoryProperties",
        "vkGetPhysicalDeviceFormatProperties",
        "vkGetPhysicalDeviceImageFormatProperties",
        "vkGetPhysicalDeviceFeatures2",
        "vkGetPhysicalDeviceProperties2",
        "vkGetPhysicalDeviceQueueFamilyProperties2",
        "vkGetPhysicalDeviceMemoryProperties2",
        "vkGetPhysicalDeviceFormatProperties2",
        "vkGetPhysicalDeviceImageFormatProperties2",
        "vkGetPhysicalDeviceSparseImageFormatProperties",
        "vkGetPhysicalDeviceExternalBufferProperties",
        "vkGetPhysicalDeviceExternalFenceProperties",
        "vkGetPhysicalDeviceExternalSemaphoreProperties",
        "vkGetPhysicalDeviceToolProperties",
        "vkEnumerateDeviceExtensionProperties",
        "vkEnumerateDeviceLayerProperties",
        "vkCreateDevice",
    };
    for (const char* a : allowed)
        if (name_is(a, name))
            return find_fn(kInstanceFns,
                           sizeof(kInstanceFns) / sizeof(kInstanceFns[0]), name);
    return nullptr;
}

PFN_vkVoidFunction lookup_device(const char* name) {
    if (!name) return nullptr;
    return find_fn(kDeviceFns, sizeof(kDeviceFns) / sizeof(kDeviceFns[0]),
                   name);
}

// ---------------------------------------------------------------------------
// Pipeline layout slot assignment and dispatch constant-bank construction
// ---------------------------------------------------------------------------

VkResult assign_pipeline_layout_slots(VkPipelineLayout_T* layout) {
    struct B {
        uint32_t set;
        uint32_t binding;
    };
    std::vector<B> bindings;
    std::set<std::pair<uint32_t, uint32_t>> seen;
    for (uint32_t s = 0; s < layout->set_layouts.size(); ++s) {
        VkDescriptorSetLayout_T* sl = layout->set_layouts[s];
        if (!sl) {
            ICD_ERROR("pipeline layout has a null descriptor set layout");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (const LayoutBinding& lb : sl->bindings) {
            if (!seen.insert({s, lb.binding}).second) {
                ICD_ERROR("duplicate descriptor binding %u in set %u", lb.binding,
                          s);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            bindings.push_back({s, lb.binding});
        }
    }
    std::sort(bindings.begin(), bindings.end(),
              [](const B& x, const B& y) {
                  if (x.set != y.set) return x.set < y.set;
                  return x.binding < y.binding;
              });
    if (bindings.size() > aurora::abi::DESCRIPTOR_MAX_SLOTS) {
        ICD_ERROR("pipeline layout uses %zu bindings, max is %u",
                  bindings.size(), aurora::abi::DESCRIPTOR_MAX_SLOTS);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    for (size_t i = 0; i < bindings.size(); ++i)
        layout->slot_offsets[{bindings[i].set, bindings[i].binding}] =
            aurora::abi::DESCRIPTOR_TABLE +
            static_cast<uint32_t>(i) * aurora::abi::DESCRIPTOR_SLOT_BYTES;
    return VK_SUCCESS;
}

struct ResolvedDescriptor {
    uint64_t address = 0;
    uint64_t range = 0;
    bool valid = false;
};

bool resolve_descriptor(const Cmd& cmd, uint32_t set, uint32_t binding,
                        ResolvedDescriptor* out) {
    for (const auto& kv : cmd.sets) {
        if (kv.first != set) continue;
        VkDescriptorSet_T* ds = kv.second;
        if (!ds || ds->h.magic != kMagic) return false;
        auto it = ds->buffers.find(binding);
        if (it == ds->buffers.end()) return false;
        out->address = it->second.address;
        out->range = it->second.range;
        out->valid = it->second.valid;
        return true;
    }
    return false;
}

VkResult execute_dispatch(VkDevice_T* device, const Cmd& cmd,
                          std::string* error) {
    if (!cmd.pipeline) {
        *error = "vkCmdDispatch without a bound compute pipeline";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPipeline_T* p = cmd.pipeline;
    aurora::Kernel kernel = p->kernel;
    kernel.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    auto put_u32 = [&](uint32_t off, uint32_t v) {
        std::memcpy(kernel.constants.data() + off, &v, 4);
    };
    put_u32(aurora::abi::HEADER_GRID + 0, cmd.gx);
    put_u32(aurora::abi::HEADER_GRID + 4, cmd.gy);
    put_u32(aurora::abi::HEADER_GRID + 8, cmd.gz);
    put_u32(aurora::abi::HEADER_BLOCK + 0, p->local_size[0]);
    put_u32(aurora::abi::HEADER_BLOCK + 4, p->local_size[1]);
    put_u32(aurora::abi::HEADER_BLOCK + 8, p->local_size[2]);
    put_u32(aurora::abi::HEADER_SMEM, kernel.smem_bytes);
    std::memcpy(kernel.constants.data() + aurora::abi::PUSH_CONSTANT, cmd.push,
                kMaxPushConstantBytes);

    for (const aurora::BindingSlot& b : p->used_bindings) {
        ResolvedDescriptor d;
        if (!resolve_descriptor(cmd, b.set, b.binding, &d) || !d.valid) {
            char buf[160];
            std::snprintf(buf, sizeof buf,
                          "descriptor set %u binding %u is not bound/written "
                          "before vkCmdDispatch",
                          b.set, b.binding);
            *error = buf;
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        std::memcpy(kernel.constants.data() + b.const_bank_offset, &d.address,
                    8);
        std::memcpy(kernel.constants.data() + b.const_bank_offset + 8, &d.range,
                    8);
    }
    kernel.launch.grid[0] = cmd.gx;
    kernel.launch.grid[1] = cmd.gy;
    kernel.launch.grid[2] = cmd.gz;
    kernel.launch.block[0] = p->local_size[0];
    kernel.launch.block[1] = p->local_size[1];
    kernel.launch.block[2] = p->local_size[2];
    kernel.max_instructions = 100'000'000;

    aurora::DispatchResult r = device->backend->dispatch(kernel, device->memory);
    if (!r.ok) {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "AISA %s at pc=0x%x (workgroup %u, warp %u, lane %u): %s",
                      aurora::fault_name(r.fault.code), r.fault.pc,
                      r.fault.workgroup, r.fault.warp, r.fault.lane,
                      r.fault.message.c_str());
        *error = buf;
        return VK_ERROR_DEVICE_LOST;
    }
    return VK_SUCCESS;
}

VkResult execute_command_buffer(VkDevice_T* device, VkCommandBuffer_T* cb,
                                std::string* error) {
    for (const Cmd& c : cb->cmds) {
        switch (c.kind) {
            case Cmd::Kind::Barrier:
                break;  // RefBackend execution is already sequentially consistent
            case Cmd::Kind::Dispatch: {
                VkResult r = execute_dispatch(device, c, error);
                if (r != VK_SUCCESS) return r;
                break;
            }
            case Cmd::Kind::CopyBuffer: {
                if (!c.src || !c.dst || !is_obj(&c.src->h, ObjType::Buffer) ||
                    !is_obj(&c.dst->h, ObjType::Buffer)) {
                    *error = "vkCmdCopyBuffer uses an invalid buffer";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (!c.src->bound || !c.dst->bound) {
                    *error = "vkCmdCopyBuffer buffer is not bound to memory";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                std::vector<uint8_t> tmp(c.size);
                std::string err;
                if (!device->memory.read(c.src->device_address + c.src_offset,
                                         tmp.data(), c.size, &err) ||
                    !device->memory.write(c.dst->device_address + c.dst_offset,
                                          tmp.data(), c.size, &err)) {
                    *error = "vkCmdCopyBuffer: " + err;
                    return VK_ERROR_DEVICE_LOST;
                }
                break;
            }
            case Cmd::Kind::FillBuffer: {
                if (!c.dst || !c.dst->bound) {
                    *error = "vkCmdFillBuffer destination is not bound";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                std::vector<uint8_t> pattern(c.size);
                for (uint64_t i = 0; i + 4 <= c.size; i += 4)
                    std::memcpy(pattern.data() + i, &c.fill, 4);
                std::string err;
                if (!device->memory.write(c.dst->device_address + c.dst_offset,
                                          pattern.data(), c.size, &err)) {
                    *error = "vkCmdFillBuffer: " + err;
                    return VK_ERROR_DEVICE_LOST;
                }
                break;
            }
            case Cmd::Kind::UpdateBuffer: {
                if (!c.dst || !c.dst->bound) {
                    *error = "vkCmdUpdateBuffer destination is not bound";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                std::string err;
                if (!device->memory.write(c.dst->device_address + c.update_offset,
                                          c.update_data.data(),
                                          c.update_data.size(), &err)) {
                    *error = "vkCmdUpdateBuffer: " + err;
                    return VK_ERROR_DEVICE_LOST;
                }
                break;
            }
        }
    }
    return VK_SUCCESS;
}

bool buffer_range_ok(const VkBuffer_T* b, uint64_t offset, uint64_t size) {
    if (!b || !b->bound) return false;
    if (offset > b->size) return false;
    return size <= b->size - offset;
}

}  // namespace

// ---------------------------------------------------------------------------
// ICD interface
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t* pVersion) {
    if (!pVersion) return VK_ERROR_INITIALIZATION_FAILED;
    const uint32_t supported = 5;
    if (*pVersion > supported) *pVersion = supported;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (std::getenv("AURORA_ICD_TRACE"))
        std::fprintf(stderr,
                     "aurora-icd-trace: vk_icdGetInstanceProcAddr(%p, %s)\n",
                     static_cast<void*>(instance), pName ? pName : "(null)");
    if (!instance) return lookup_global(pName);
    if (!valid_instance(instance)) {
        ICD_ERROR("vk_icdGetInstanceProcAddr called with an invalid instance");
        return nullptr;
    }
    return lookup_instance(pName);
}

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetPhysicalDeviceProcAddr(VkInstance instance, const char* pName) {
    if (!valid_instance(instance)) return nullptr;
    return lookup_physical(pName);
}

// ---------------------------------------------------------------------------
// Instance
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateInstanceVersion(uint32_t* pApiVersion) {
    if (!pApiVersion) return VK_ERROR_INITIALIZATION_FAILED;
    *pApiVersion = kApiVersion;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateInstanceExtensionProperties(const char* pLayerName,
                                       uint32_t* pPropertyCount,
                                       VkExtensionProperties* pProperties) {
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    *pPropertyCount = 0;
    (void)pProperties;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateInstanceLayerProperties(uint32_t* pPropertyCount,
                                   VkLayerProperties* pProperties) {
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    *pPropertyCount = 0;
    (void)pProperties;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateInstance(const VkInstanceCreateInfo* pCreateInfo,
                 const VkAllocationCallbacks* pAllocator, VkInstance* pInstance) {
    (void)pAllocator;
    if (!pCreateInfo || !pInstance) return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO) {
        ICD_ERROR("vkCreateInstance: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->enabledLayerCount > 0) {
        ICD_ERROR("vkCreateInstance: instance layers are not supported");
        return VK_ERROR_LAYER_NOT_PRESENT;
    }
    for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
        ICD_ERROR("vkCreateInstance: instance extension '%s' is not supported",
                  pCreateInfo->ppEnabledExtensionNames[i]);
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    uint32_t requested = VK_API_VERSION_1_0;
    if (pCreateInfo->pApplicationInfo &&
        pCreateInfo->pApplicationInfo->apiVersion != 0)
        requested = pCreateInfo->pApplicationInfo->apiVersion;
    if (VK_VERSION_MAJOR(requested) > 1 ||
        (VK_VERSION_MAJOR(requested) == 1 && VK_VERSION_MINOR(requested) > 3)) {
        ICD_ERROR("vkCreateInstance: apiVersion %u.%u is newer than 1.3",
                  VK_VERSION_MAJOR(requested), VK_VERSION_MINOR(requested));
        return VK_ERROR_INCOMPATIBLE_DRIVER;
    }
    VkInstance_T* inst = new_obj<VkInstance_T>();
    inst->h.type = ObjType::Instance;
    inst->api_version = requested;
    physical_device();
    *pInstance = reinterpret_cast<VkInstance>(inst);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_instance(instance)) return;
    free_obj(reinterpret_cast<VkInstance_T*>(instance));
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumeratePhysicalDevices(VkInstance instance, uint32_t* pPhysicalDeviceCount,
                           VkPhysicalDevice* pPhysicalDevices) {
    if (!valid_instance(instance) || !pPhysicalDeviceCount)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!pPhysicalDevices) {
        *pPhysicalDeviceCount = 1;
        return VK_SUCCESS;
    }
    if (*pPhysicalDeviceCount < 1) {
        *pPhysicalDeviceCount = 1;
        return VK_INCOMPLETE;
    }
    pPhysicalDevices[0] =
        reinterpret_cast<VkPhysicalDevice>(physical_device());
    *pPhysicalDeviceCount = 1;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures* pFeatures) {
    if (!pFeatures) return;
    std::memset(pFeatures, 0, sizeof *pFeatures);
    if (is_obj(reinterpret_cast<ObjHeader*>(physicalDevice),
               ObjType::PhysicalDevice))
        *pFeatures = g_physical.features;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties* pProperties) {
    if (!pProperties) return;
    if (is_obj(reinterpret_cast<ObjHeader*>(physicalDevice),
               ObjType::PhysicalDevice))
        *pProperties = g_physical.props;
    else
        std::memset(pProperties, 0, sizeof *pProperties);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice physicalDevice, uint32_t* pQueueFamilyPropertyCount,
    VkQueueFamilyProperties* pQueueFamilyProperties) {
    if (!pQueueFamilyPropertyCount) return;
    if (!pQueueFamilyProperties) {
        *pQueueFamilyPropertyCount = 1;
        return;
    }
    if (*pQueueFamilyPropertyCount < 1) {
        *pQueueFamilyPropertyCount = 1;
        return;
    }
    pQueueFamilyProperties[0] = g_physical.queue_family;
    *pQueueFamilyPropertyCount = 1;
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceMemoryProperties* pMemoryProperties) {
    if (!pMemoryProperties) return;
    *pMemoryProperties = g_physical.memory;
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties(
    VkPhysicalDevice physicalDevice, VkFormat format,
    VkFormatProperties* pFormatProperties) {
    (void)physicalDevice;
    (void)format;
    if (pFormatProperties) std::memset(pFormatProperties, 0, sizeof *pFormatProperties);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPhysicalDeviceImageFormatProperties(
    VkPhysicalDevice physicalDevice, VkFormat format, VkImageType type,
    VkImageTiling tiling, VkImageUsageFlags usage, VkImageCreateFlags flags,
    VkImageFormatProperties* pImageFormatProperties) {
    (void)physicalDevice;
    (void)format;
    (void)type;
    (void)tiling;
    (void)usage;
    (void)flags;
    (void)pImageFormatProperties;
    ICD_INFO("vkGetPhysicalDeviceImageFormatProperties: images are not "
             "supported by the Aurora compute-only ICD");
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2* pFeatures) {
    if (!pFeatures) return;
    pFeatures->features = g_physical.features;
    for (VkBaseOutStructure* s = reinterpret_cast<VkBaseOutStructure*>(
             pFeatures->pNext);
         s; s = s->pNext) {
        switch (s->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES:
                std::memset(s, 0, sizeof(VkPhysicalDeviceVulkan11Features));
                s->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
                break;
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
                std::memset(s, 0, sizeof(VkPhysicalDeviceVulkan12Features));
                s->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
                break;
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES:
                std::memset(s, 0, sizeof(VkPhysicalDeviceVulkan13Features));
                s->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
                break;
            default:
                break;  // unknown chains are left untouched
        }
    }
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2* pProperties) {
    if (!pProperties) return;
    pProperties->properties = g_physical.props;
    for (VkBaseOutStructure* s = reinterpret_cast<VkBaseOutStructure*>(
             pProperties->pNext);
         s; s = s->pNext) {
        switch (s->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceVulkan11Properties*>(s);
                std::memset(p->deviceUUID, 0, VK_UUID_SIZE);
                std::memset(p->driverUUID, 0, VK_UUID_SIZE);
                std::memset(p->deviceLUID, 0, VK_LUID_SIZE);
                p->deviceNodeMask = 0;
                p->deviceLUIDValid = VK_FALSE;
                p->subgroupSize = 32;
                p->subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
                p->subgroupSupportedOperations = 0;
                p->subgroupQuadOperationsInAllStages = VK_FALSE;
                p->pointClippingBehavior =
                    VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
                p->maxMultiviewViewCount = 0;
                p->maxMultiviewInstanceIndex = 0;
                p->protectedNoFault = VK_FALSE;
                p->maxPerSetDescriptors = 96;
                p->maxMemoryAllocationSize = kHeapSize;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceVulkan12Properties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
                p->driverID = VK_DRIVER_ID_MESA_LLVMPIPE;
                std::snprintf(p->driverName, sizeof p->driverName,
                              "aurora AISA RefBackend");
                std::snprintf(p->driverInfo, sizeof p->driverInfo,
                              "Aurora Vulkan compute subset");
                p->conformanceVersion = {1, 3, 0, 0};
                p->maxTimelineSemaphoreValueDifference = 0;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceVulkan13Properties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceSubgroupProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
                p->subgroupSize = 32;
                p->supportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: {
                auto* p = reinterpret_cast<VkPhysicalDeviceIDProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
                break;
            }
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: {
                auto* p =
                    reinterpret_cast<VkPhysicalDeviceDriverProperties*>(s);
                std::memset(p, 0, sizeof *p);
                p->sType =
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
                p->driverID = VK_DRIVER_ID_MESA_LLVMPIPE;
                p->conformanceVersion = {1, 3, 0, 0};
                break;
            }
            default:
                break;
        }
    }
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties2(
    VkPhysicalDevice physicalDevice, uint32_t* pCount,
    VkQueueFamilyProperties2* pProps) {
    if (!pCount) return;
    if (!pProps) {
        *pCount = 1;
        return;
    }
    if (*pCount < 1) {
        *pCount = 1;
        return;
    }
    pProps[0].queueFamilyProperties = g_physical.queue_family;
    *pCount = 1;
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties2* pProps) {
    if (!pProps) return;
    pProps->memoryProperties = g_physical.memory;
    (void)physicalDevice;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties2(
    VkPhysicalDevice physicalDevice, VkFormat format,
    VkFormatProperties2* pProps) {
    if (!pProps) return;
    std::memset(&pProps->formatProperties, 0, sizeof pProps->formatProperties);
    (void)physicalDevice;
    (void)format;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkGetPhysicalDeviceImageFormatProperties2(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceImageFormatInfo2* pImageFormatInfo,
    VkImageFormatProperties2* pImageFormatProperties) {
    (void)physicalDevice;
    (void)pImageFormatInfo;
    (void)pImageFormatProperties;
    ICD_INFO("vkGetPhysicalDeviceImageFormatProperties2: images unsupported");
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceSparseImageFormatProperties(
    VkPhysicalDevice physicalDevice, VkFormat format, VkImageType type,
    VkSampleCountFlagBits samples, VkImageUsageFlags usage,
    VkImageTiling tiling, uint32_t* pPropertyCount,
    VkSparseImageFormatProperties* pProperties) {
    (void)physicalDevice;
    (void)format;
    (void)type;
    (void)samples;
    (void)usage;
    (void)tiling;
    (void)pProperties;
    if (pPropertyCount) *pPropertyCount = 0;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceExternalBufferProperties(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceExternalBufferInfo* pExternalBufferInfo,
    VkExternalBufferProperties* pExternalBufferProperties) {
    (void)physicalDevice;
    (void)pExternalBufferInfo;
    if (pExternalBufferProperties)
        std::memset(&pExternalBufferProperties->externalMemoryProperties, 0,
                    sizeof pExternalBufferProperties->externalMemoryProperties);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceExternalFenceProperties(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceExternalFenceInfo* pExternalFenceInfo,
    VkExternalFenceProperties* pExternalFenceProperties) {
    (void)physicalDevice;
    (void)pExternalFenceInfo;
    if (pExternalFenceProperties)
        std::memset(pExternalFenceProperties, 0, sizeof *pExternalFenceProperties);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceExternalSemaphoreProperties(
    VkPhysicalDevice physicalDevice,
    const VkPhysicalDeviceExternalSemaphoreInfo* pExternalSemaphoreInfo,
    VkExternalSemaphoreProperties* pExternalSemaphoreProperties) {
    (void)physicalDevice;
    (void)pExternalSemaphoreInfo;
    if (pExternalSemaphoreProperties)
        std::memset(pExternalSemaphoreProperties, 0,
                    sizeof *pExternalSemaphoreProperties);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceToolProperties(
    VkPhysicalDevice physicalDevice, uint32_t* pToolCount,
    VkPhysicalDeviceToolProperties* pToolProperties) {
    (void)physicalDevice;
    (void)pToolProperties;
    if (pToolCount) *pToolCount = 0;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateDeviceExtensionProperties(VkPhysicalDevice physicalDevice,
                                     const char* pLayerName,
                                     uint32_t* pPropertyCount,
                                     VkExtensionProperties* pProperties) {
    (void)physicalDevice;
    (void)pProperties;
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    *pPropertyCount = 0;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateDeviceLayerProperties(VkPhysicalDevice physicalDevice,
                                 uint32_t* pPropertyCount,
                                 VkLayerProperties* pProperties) {
    (void)physicalDevice;
    (void)pProperties;
    if (!pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
    *pPropertyCount = 0;
    return VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateDevice(VkPhysicalDevice physicalDevice,
               const VkDeviceCreateInfo* pCreateInfo,
               const VkAllocationCallbacks* pAllocator, VkDevice* pDevice) {
    (void)pAllocator;
    if (!is_obj(reinterpret_cast<ObjHeader*>(physicalDevice),
                ObjType::PhysicalDevice))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!pCreateInfo || !pDevice) return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->enabledExtensionCount > 0) {
        ICD_ERROR("vkCreateDevice: device extension '%s' is not supported",
                  pCreateInfo->ppEnabledExtensionNames[0]);
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (pCreateInfo->enabledLayerCount > 0) {
        ICD_ERROR("vkCreateDevice: device layers are not supported");
        return VK_ERROR_LAYER_NOT_PRESENT;
    }
    if (pCreateInfo->queueCreateInfoCount == 0) {
        ICD_ERROR("vkCreateDevice: at least one compute queue family is "
                  "required");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; ++i) {
        const VkDeviceQueueCreateInfo& q = pCreateInfo->pQueueCreateInfos[i];
        if (q.queueFamilyIndex != 0) {
            ICD_ERROR("vkCreateDevice: queue family %u does not exist",
                      q.queueFamilyIndex);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (q.queueCount > 1) {
            ICD_ERROR("vkCreateDevice: queue family 0 has only one queue");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (q.flags & ~(VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT)) {
            ICD_ERROR("vkCreateDevice: unsupported queue create flags");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (pCreateInfo->pEnabledFeatures) {
        const VkPhysicalDeviceFeatures& f = *pCreateInfo->pEnabledFeatures;
        const unsigned char* p = reinterpret_cast<const unsigned char*>(&f);
        for (size_t i = 0; i < sizeof f; ++i) {
            if (p[i] != 0) {
                ICD_ERROR("vkCreateDevice: no optional VkPhysicalDeviceFeatures "
                          "are supported by the Aurora compute-only ICD");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
    }
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
            const VkPhysicalDeviceFeatures2* f2 =
                reinterpret_cast<const VkPhysicalDeviceFeatures2*>(s);
            const unsigned char* p =
                reinterpret_cast<const unsigned char*>(&f2->features);
            for (size_t i = 0; i < sizeof f2->features; ++i)
                if (p[i] != 0) {
                    ICD_ERROR("vkCreateDevice: requested optional features are "
                              "not supported");
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
        }
    }

    VkDevice_T* dev = new_obj<VkDevice_T>();
    dev->h.type = ObjType::Device;
    dev->instance = nullptr;
    dev->phys = physical_device();
    dev->props = g_physical.props;
    dev->backend = aurora::make_ref_backend();
    set_loader_magic_value(&dev->queue);
    dev->queue.h.magic = kMagic;
    dev->queue.h.type = ObjType::Queue;
    dev->queue.device = dev;
    *pDevice = reinterpret_cast<VkDevice>(dev);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device)) return;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (d->memory.live_allocations() != 0) {
        ICD_WARN("vkDestroyDevice: %zu device memory allocation(s) were not "
                 "freed",
                 d->memory.live_allocations());
    }
    free_obj(d);
}

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    const bool valid = valid_device(device);
    PFN_vkVoidFunction fn = valid ? lookup_device(pName) : nullptr;
    if (std::getenv("AURORA_ICD_TRACE") &&
        pName && std::strcmp(pName, "vkCreateBuffer") == 0)
        std::fprintf(stderr,
                     "aurora-icd-trace: vkGetDeviceProcAddr(%p, %s) valid=%d "
                     "found=%d\n",
                     static_cast<void*>(device), pName, valid ? 1 : 0,
                     fn ? 1 : 0);
    return fn;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue(
    VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex,
    VkQueue* pQueue) {
    if (!valid_device(device) || !pQueue) return;
    if (queueFamilyIndex != 0 || queueIndex != 0) {
        ICD_ERROR("vkGetDeviceQueue: only family 0, queue 0 exists");
        *pQueue = VK_NULL_HANDLE;
        return;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    *pQueue = reinterpret_cast<VkQueue>(&d->queue);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue2(
    VkDevice device, const VkDeviceQueueInfo2* pQueueInfo, VkQueue* pQueue) {
    if (!pQueueInfo) return;
    vkGetDeviceQueue(device, pQueueInfo->queueFamilyIndex,
                     pQueueInfo->queueIndex, pQueue);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkQueueSubmit(VkQueue queue, uint32_t submitCount,
              const VkSubmitInfo* pSubmits, VkFence fence) {
    if (!queue || !is_obj(&queue->h, ObjType::Queue)) {
        ICD_ERROR("vkQueueSubmit: invalid queue");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = queue->device;
    if (!d || device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (submitCount > 0 && !pSubmits) return VK_ERROR_INITIALIZATION_FAILED;

    for (uint32_t i = 0; i < submitCount; ++i) {
        const VkSubmitInfo& s = pSubmits[i];
        for (uint32_t w = 0; w < s.waitSemaphoreCount; ++w) {
            VkSemaphore sem = s.pWaitSemaphores[w];
            if (!is_obj(reinterpret_cast<ObjHeader*>(sem), ObjType::Semaphore)) {
                ICD_ERROR("vkQueueSubmit: invalid wait semaphore");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            (void)sem;  // all prior submissions completed synchronously
        }
        for (uint32_t c = 0; c < s.commandBufferCount; ++c) {
            VkCommandBuffer cb = s.pCommandBuffers[c];
            if (!is_obj(reinterpret_cast<ObjHeader*>(cb), ObjType::CommandBuffer)) {
                ICD_ERROR("vkQueueSubmit: invalid command buffer");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkCommandBuffer_T* cmd = reinterpret_cast<VkCommandBuffer_T*>(cb);
            if (!cmd->executable) {
                ICD_ERROR("vkQueueSubmit: command buffer was not ended");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            std::string error;
            VkResult r = execute_command_buffer(d, cmd, &error);
            if (r != VK_SUCCESS) {
                ICD_ERROR("%s", error.c_str());
                d->lost = true;
                if (fence) {
                    VkFence_T* f = reinterpret_cast<VkFence_T*>(fence);
                    if (is_obj(&f->h, ObjType::Fence)) f->signaled = true;
                }
                return r;
            }
        }
        for (uint32_t sn = 0; sn < s.signalSemaphoreCount; ++sn) {
            VkSemaphore sem = s.pSignalSemaphores[sn];
            VkSemaphore_T* semp = reinterpret_cast<VkSemaphore_T*>(sem);
            if (!is_obj(&semp->h, ObjType::Semaphore)) {
                ICD_ERROR("vkQueueSubmit: invalid signal semaphore");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE)
                ++semp->value;
        }
    }
    if (fence) {
        VkFence_T* f = reinterpret_cast<VkFence_T*>(fence);
        if (!is_obj(&f->h, ObjType::Fence)) {
            ICD_ERROR("vkQueueSubmit: invalid fence");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        f->signaled = true;
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkQueueWaitIdle(VkQueue queue) {
    if (!queue || !is_obj(&queue->h, ObjType::Queue))
        return VK_ERROR_INITIALIZATION_FAILED;
    return queue->device && !queue->device->lost ? VK_SUCCESS
                                                 : VK_ERROR_DEVICE_LOST;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkQueueBindSparse(VkQueue queue, uint32_t bindInfoCount,
                  const VkBindSparseInfo* pBindInfo, VkFence fence) {
    (void)queue;
    (void)bindInfoCount;
    (void)pBindInfo;
    (void)fence;
    return unsupported("vkQueueBindSparse");
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice device) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    return reinterpret_cast<VkDevice_T*>(device)->lost ? VK_ERROR_DEVICE_LOST
                                                       : VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceGroupPeerMemoryFeatures(
    VkDevice device, uint32_t heapIndex, uint32_t localDeviceIndex,
    uint32_t remoteDeviceIndex, VkPeerMemoryFeatureFlags* pPeerMemoryFeatures) {
    (void)device;
    (void)heapIndex;
    (void)localDeviceIndex;
    (void)remoteDeviceIndex;
    if (pPeerMemoryFeatures) *pPeerMemoryFeatures = 0;
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* pAllocateInfo,
                 const VkAllocationCallbacks* pAllocator,
                 VkDeviceMemory* pMemory) {
    (void)pAllocator;
    if (!valid_device(device) || !pAllocateInfo || !pMemory)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (pAllocateInfo->memoryTypeIndex >= g_physical.memory.memoryTypeCount) {
        ICD_ERROR("vkAllocateMemory: memory type %u does not exist",
                  pAllocateInfo->memoryTypeIndex);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pAllocateInfo->allocationSize == 0) {
        ICD_ERROR("vkAllocateMemory: zero-sized allocation");
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if (d->memory.live_bytes() + pAllocateInfo->allocationSize > kHeapSize) {
        ICD_ERROR("vkAllocateMemory: out of device memory (%llu + %llu > %llu)",
                  static_cast<unsigned long long>(d->memory.live_bytes()),
                  static_cast<unsigned long long>(pAllocateInfo->allocationSize),
                  static_cast<unsigned long long>(kHeapSize));
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    std::string err;
    const uint64_t base = d->memory.allocate(
        static_cast<size_t>(pAllocateInfo->allocationSize), 4096, &err);
    if (!base) {
        ICD_ERROR("vkAllocateMemory: %s", err.c_str());
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    VkDeviceMemory_T* m = new_obj<VkDeviceMemory_T>();
    m->h.type = ObjType::DeviceMemory;
    m->device = d;
    m->base = base;
    m->size = pAllocateInfo->allocationSize;
    *pMemory = reinterpret_cast<VkDeviceMemory>(m);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkFreeMemory(VkDevice device, VkDeviceMemory memory,
             const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !memory) return;
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (!is_obj(&m->h, ObjType::DeviceMemory)) return;
    if (m->mapped) {
        ICD_WARN("vkFreeMemory: freeing memory while it is mapped");
        m->mapped = false;
    }
    std::string err;
    if (!m->device->memory.release(m->base, &err))
        ICD_ERROR("vkFreeMemory: %s", err.c_str());
    free_obj(m);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkMapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
            VkDeviceSize size, VkMemoryMapFlags flags, void** ppData) {
    (void)flags;
    if (!valid_device(device) || !memory || !ppData)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (!is_obj(&m->h, ObjType::DeviceMemory))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (offset > m->size) return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    if (size == VK_WHOLE_SIZE) size = m->size - offset;
    if (size > m->size - offset) return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    std::string err;
    void* p = m->device->memory.host_pointer(m->base + offset,
                                             static_cast<size_t>(size), &err);
    if (!p) {
        ICD_ERROR("vkMapMemory: %s", err.c_str());
        return VK_ERROR_MEMORY_MAP_FAILED;
    }
    m->mapped = true;
    *ppData = p;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkUnmapMemory(VkDevice device,
                                                     VkDeviceMemory memory) {
    if (!valid_device(device) || !memory) return;
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (is_obj(&m->h, ObjType::DeviceMemory)) m->mapped = false;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkFlushMappedMemoryRanges(
    VkDevice device, uint32_t memoryRangeCount,
    const VkMappedMemoryRange* pMemoryRanges) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    (void)memoryRangeCount;
    (void)pMemoryRanges;
    return VK_SUCCESS;  // host-coherent memory
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkInvalidateMappedMemoryRanges(
    VkDevice device, uint32_t memoryRangeCount,
    const VkMappedMemoryRange* pMemoryRanges) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    (void)memoryRangeCount;
    (void)pMemoryRanges;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceMemoryCommitment(
    VkDevice device, VkDeviceMemory memory, VkDeviceSize* pCommittedMemoryInBytes) {
    if (!valid_device(device) || !pCommittedMemoryInBytes) return;
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (is_obj(&m->h, ObjType::DeviceMemory))
        *pCommittedMemoryInBytes = m->size;
}

// ---------------------------------------------------------------------------
// Buffers / images
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateBuffer(VkDevice device, const VkBufferCreateInfo* pCreateInfo,
               const VkAllocationCallbacks* pAllocator, VkBuffer* pBuffer) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pBuffer)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->size == 0) {
        ICD_ERROR("vkCreateBuffer: zero-sized buffer");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkBuffer_T* b = new_obj<VkBuffer_T>();
    b->h.type = ObjType::Buffer;
    b->device = reinterpret_cast<VkDevice_T*>(device);
    b->size = pCreateInfo->size;
    b->usage = pCreateInfo->usage;
    *pBuffer = reinterpret_cast<VkBuffer>(b);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyBuffer(VkDevice device, VkBuffer buffer,
                const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !buffer) return;
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    if (!is_obj(&b->h, ObjType::Buffer)) return;
    free_obj(b);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements(
    VkDevice device, VkBuffer buffer, VkMemoryRequirements* pMemoryRequirements) {
    if (!valid_device(device) || !pMemoryRequirements) return;
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    std::memset(pMemoryRequirements, 0, sizeof *pMemoryRequirements);
    if (!is_obj(&b->h, ObjType::Buffer)) return;
    pMemoryRequirements->size = b->size;
    pMemoryRequirements->alignment = 16;
    pMemoryRequirements->memoryTypeBits = 1;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkBindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory,
                   VkDeviceSize memoryOffset) {
    if (!valid_device(device) || !buffer || !memory)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(buffer);
    VkDeviceMemory_T* m = reinterpret_cast<VkDeviceMemory_T*>(memory);
    if (!is_obj(&b->h, ObjType::Buffer) ||
        !is_obj(&m->h, ObjType::DeviceMemory))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (memoryOffset % 16 != 0) {
        ICD_ERROR("vkBindBufferMemory: offset must be 16-byte aligned");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (memoryOffset > m->size || b->size > m->size - memoryOffset) {
        ICD_ERROR("vkBindBufferMemory: buffer does not fit in the memory");
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    b->bound = true;
    b->memory = m;
    b->memory_offset = memoryOffset;
    b->device_address = m->base + memoryOffset;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateImage(VkDevice device, const VkImageCreateInfo* pCreateInfo,
              const VkAllocationCallbacks* pAllocator, VkImage* pImage) {
    (void)device;
    (void)pCreateInfo;
    (void)pAllocator;
    (void)pImage;
    return unsupported("vkCreateImage (images are outside the compute subset)");
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyImage(VkDevice device, VkImage image,
               const VkAllocationCallbacks* pAllocator) {
    (void)device;
    (void)pAllocator;
    if (image) free_obj(reinterpret_cast<VkImage_T*>(image));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements(
    VkDevice device, VkImage image, VkMemoryRequirements* pMemoryRequirements) {
    (void)device;
    (void)image;
    if (pMemoryRequirements) std::memset(pMemoryRequirements, 0, sizeof *pMemoryRequirements);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkBindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory,
                  VkDeviceSize memoryOffset) {
    (void)device;
    (void)image;
    (void)memory;
    (void)memoryOffset;
    return unsupported("vkBindImageMemory");
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateImageView(VkDevice device, const VkImageViewCreateInfo* pCreateInfo,
                  const VkAllocationCallbacks* pAllocator,
                  VkImageView* pView) {
    (void)device;
    (void)pCreateInfo;
    (void)pAllocator;
    (void)pView;
    return unsupported("vkCreateImageView");
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyImageView(VkDevice device, VkImageView imageView,
                   const VkAllocationCallbacks* pAllocator) {
    (void)device;
    (void)pAllocator;
    if (imageView) free_obj(reinterpret_cast<VkImageView_T*>(imageView));
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateSampler(VkDevice device, const VkSamplerCreateInfo* pCreateInfo,
                const VkAllocationCallbacks* pAllocator, VkSampler* pSampler) {
    (void)device;
    (void)pCreateInfo;
    (void)pAllocator;
    (void)pSampler;
    return unsupported("vkCreateSampler");
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroySampler(VkDevice device, VkSampler sampler,
                 const VkAllocationCallbacks* pAllocator) {
    (void)device;
    (void)pAllocator;
    if (sampler) free_obj(reinterpret_cast<VkSampler_T*>(sampler));
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateBufferView(
    VkDevice device, const VkBufferViewCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkBufferView* pView) {
    (void)device;
    (void)pCreateInfo;
    (void)pAllocator;
    (void)pView;
    return unsupported("vkCreateBufferView");
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyBufferView(VkDevice device, VkBufferView bufferView,
                    const VkAllocationCallbacks* pAllocator) {
    (void)device;
    (void)pAllocator;
    if (bufferView) free_obj(reinterpret_cast<VkBufferView_T*>(bufferView));
}

// ---------------------------------------------------------------------------
// Shader modules
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* pCreateInfo,
                     const VkAllocationCallbacks* pAllocator,
                     VkShaderModule* pShaderModule) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pShaderModule)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->codeSize == 0 || pCreateInfo->codeSize % 4 != 0) {
        ICD_ERROR("vkCreateShaderModule: codeSize must be a non-zero multiple "
                  "of 4");
        return VK_ERROR_INVALID_SHADER_NV;
    }
    if (!pCreateInfo->pCode || pCreateInfo->pCode[0] != 0x07230203u) {
        ICD_ERROR("vkCreateShaderModule: code is not a SPIR-V module");
        return VK_ERROR_INVALID_SHADER_NV;
    }
    VkShaderModule_T* m = new_obj<VkShaderModule_T>();
    m->h.type = ObjType::ShaderModule;
    m->device = reinterpret_cast<VkDevice_T*>(device);
    m->code.resize(pCreateInfo->codeSize / 4);
    std::memcpy(m->code.data(), pCreateInfo->pCode, pCreateInfo->codeSize);
    *pShaderModule = reinterpret_cast<VkShaderModule>(m);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyShaderModule(VkDevice device, VkShaderModule shaderModule,
                      const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !shaderModule) return;
    VkShaderModule_T* m = reinterpret_cast<VkShaderModule_T*>(shaderModule);
    if (is_obj(&m->h, ObjType::ShaderModule)) free_obj(m);
}

// ---------------------------------------------------------------------------
// Descriptors
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorSetLayout(
    VkDevice device, const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkDescriptorSetLayout* pSetLayout) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pSetLayout)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorSetLayout_T* l = new_obj<VkDescriptorSetLayout_T>();
    l->h.type = ObjType::DescriptorSetLayout;
    l->device = reinterpret_cast<VkDevice_T*>(device);
    for (uint32_t i = 0; i < pCreateInfo->bindingCount; ++i) {
        const VkDescriptorSetLayoutBinding& b =
            pCreateInfo->pBindings[i];
        if (b.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
            b.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
            ICD_ERROR("vkCreateDescriptorSetLayout: descriptor type %d is not "
                      "supported (only STORAGE_BUFFER and UNIFORM_BUFFER)",
                      static_cast<int>(b.descriptorType));
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (b.descriptorCount != 1) {
            ICD_ERROR("vkCreateDescriptorSetLayout: descriptorCount %u is not "
                      "supported (only 1)",
                      b.descriptorCount);
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        LayoutBinding lb;
        lb.binding = b.binding;
        lb.type = b.descriptorType;
        lb.count = b.descriptorCount;
        lb.stages = b.stageFlags;
        l->bindings.push_back(lb);
    }
    *pSetLayout = reinterpret_cast<VkDescriptorSetLayout>(l);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorSetLayout(
    VkDevice device, VkDescriptorSetLayout descriptorSetLayout,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !descriptorSetLayout) return;
    VkDescriptorSetLayout_T* l =
        reinterpret_cast<VkDescriptorSetLayout_T*>(descriptorSetLayout);
    if (is_obj(&l->h, ObjType::DescriptorSetLayout)) free_obj(l);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorPool(
    VkDevice device, const VkDescriptorPoolCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkDescriptorPool* pDescriptorPool) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pDescriptorPool)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorPool_T* p = new_obj<VkDescriptorPool_T>();
    p->h.type = ObjType::DescriptorPool;
    p->device = reinterpret_cast<VkDevice_T*>(device);
    p->max_sets = pCreateInfo->maxSets;
    *pDescriptorPool = reinterpret_cast<VkDescriptorPool>(p);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorPool(
    VkDevice device, VkDescriptorPool descriptorPool,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !descriptorPool) return;
    VkDescriptorPool_T* p =
        reinterpret_cast<VkDescriptorPool_T*>(descriptorPool);
    if (!is_obj(&p->h, ObjType::DescriptorPool)) return;
    for (VkDescriptorSet_T* s : p->sets) free_obj(s);
    free_obj(p);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetDescriptorPool(
    VkDevice device, VkDescriptorPool descriptorPool,
    VkDescriptorPoolResetFlags flags) {
    (void)flags;
    if (!valid_device(device) || !descriptorPool)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorPool_T* p =
        reinterpret_cast<VkDescriptorPool_T*>(descriptorPool);
    if (!is_obj(&p->h, ObjType::DescriptorPool))
        return VK_ERROR_INITIALIZATION_FAILED;
    for (VkDescriptorSet_T* s : p->sets) free_obj(s);
    p->sets.clear();
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkAllocateDescriptorSets(
    VkDevice device, const VkDescriptorSetAllocateInfo* pAllocateInfo,
    VkDescriptorSet* pDescriptorSets) {
    if (!valid_device(device) || !pAllocateInfo || !pDescriptorSets)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorPool_T* pool =
        reinterpret_cast<VkDescriptorPool_T*>(pAllocateInfo->descriptorPool);
    if (!is_obj(&pool->h, ObjType::DescriptorPool))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pool->sets.size() + pAllocateInfo->descriptorSetCount > pool->max_sets) {
        ICD_ERROR("vkAllocateDescriptorSets: descriptor pool exhausted");
        return VK_ERROR_OUT_OF_POOL_MEMORY;
    }
    for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; ++i) {
        VkDescriptorSetLayout_T* layout =
            reinterpret_cast<VkDescriptorSetLayout_T*>(
                pAllocateInfo->pSetLayouts[i]);
        if (!is_obj(&layout->h, ObjType::DescriptorSetLayout))
            return VK_ERROR_INITIALIZATION_FAILED;
        VkDescriptorSet_T* s = new_obj<VkDescriptorSet_T>();
        s->h.type = ObjType::DescriptorSet;
        s->device = reinterpret_cast<VkDevice_T*>(device);
        s->pool = pool;
        s->layout = layout;
        pool->sets.push_back(s);
        pDescriptorSets[i] = reinterpret_cast<VkDescriptorSet>(s);
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkFreeDescriptorSets(
    VkDevice device, VkDescriptorPool descriptorPool, uint32_t count,
    const VkDescriptorSet* pDescriptorSets) {
    if (!valid_device(device) || !descriptorPool || !pDescriptorSets)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorPool_T* pool =
        reinterpret_cast<VkDescriptorPool_T*>(descriptorPool);
    if (!is_obj(&pool->h, ObjType::DescriptorPool))
        return VK_ERROR_INITIALIZATION_FAILED;
    for (uint32_t i = 0; i < count; ++i) {
        VkDescriptorSet_T* s =
            reinterpret_cast<VkDescriptorSet_T*>(pDescriptorSets[i]);
        if (!is_obj(&s->h, ObjType::DescriptorSet)) continue;
        auto it = std::find(pool->sets.begin(), pool->sets.end(), s);
        if (it != pool->sets.end()) pool->sets.erase(it);
        free_obj(s);
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSets(
    VkDevice device, uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet* pDescriptorWrites, uint32_t descriptorCopyCount,
    const VkCopyDescriptorSet* pDescriptorCopies) {
    if (!valid_device(device)) return;
    if (descriptorCopyCount > 0)
        ICD_WARN("vkUpdateDescriptorSets: descriptor copies are ignored");
    for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
        const VkWriteDescriptorSet& w = pDescriptorWrites[i];
        VkDescriptorSet_T* set =
            reinterpret_cast<VkDescriptorSet_T*>(w.dstSet);
        if (!is_obj(&set->h, ObjType::DescriptorSet)) {
            ICD_ERROR("vkUpdateDescriptorSets: invalid destination set");
            continue;
        }
        if (w.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
            w.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
            ICD_ERROR("vkUpdateDescriptorSets: unsupported descriptor type %d",
                      static_cast<int>(w.descriptorType));
            continue;
        }
        if (w.descriptorCount != 1 || !w.pBufferInfo) {
            ICD_ERROR("vkUpdateDescriptorSets: descriptorCount must be 1 and "
                      "pBufferInfo must be set");
            continue;
        }
        const VkDescriptorBufferInfo& bi = w.pBufferInfo[0];
        VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(bi.buffer);
        if (!is_obj(&b->h, ObjType::Buffer) || !b->bound) {
            ICD_ERROR("vkUpdateDescriptorSets: buffer is not bound to memory");
            set->buffers.erase(w.dstBinding);
            continue;
        }
        if (bi.offset > b->size) {
            ICD_ERROR("vkUpdateDescriptorSets: descriptor offset out of range");
            continue;
        }
        uint64_t range = bi.range;
        if (range == VK_WHOLE_SIZE) range = b->size - bi.offset;
        if (range > b->size - bi.offset) {
            ICD_ERROR("vkUpdateDescriptorSets: descriptor range out of bounds");
            continue;
        }
        AuroraBufferDesc d;
        d.address = b->device_address + bi.offset;
        d.range = range;
        d.valid = true;
        set->buffers[w.dstBinding] = d;
    }
}

// ---------------------------------------------------------------------------
// Pipeline layout / pipelines
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineLayout(
    VkDevice device, const VkPipelineLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkPipelineLayout* pPipelineLayout) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pPipelineLayout)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkPipelineLayout_T* l = new_obj<VkPipelineLayout_T>();
    l->h.type = ObjType::PipelineLayout;
    l->device = reinterpret_cast<VkDevice_T*>(device);
    for (uint32_t i = 0; i < pCreateInfo->setLayoutCount; ++i) {
        VkDescriptorSetLayout_T* sl = reinterpret_cast<VkDescriptorSetLayout_T*>(
            pCreateInfo->pSetLayouts[i]);
        if (!is_obj(&sl->h, ObjType::DescriptorSetLayout)) {
            ICD_ERROR("vkCreatePipelineLayout: invalid descriptor set layout");
            free_obj(l);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        l->set_layouts.push_back(sl);
    }
    for (uint32_t i = 0; i < pCreateInfo->pushConstantRangeCount; ++i) {
        const VkPushConstantRange& r = pCreateInfo->pPushConstantRanges[i];
        if (r.size == 0 || r.offset + r.size > kMaxPushConstantBytes) {
            ICD_ERROR("vkCreatePipelineLayout: push constant range [%u, %u) "
                      "exceeds the %u-byte limit",
                      r.offset, r.offset + r.size, kMaxPushConstantBytes);
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        l->push_ranges.push_back(r);
        l->push_size = std::max(l->push_size, r.offset + r.size);
    }
    if (l->set_layouts.size() > 8) {
        ICD_ERROR("vkCreatePipelineLayout: more than 8 descriptor sets");
        free_obj(l);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkResult r = assign_pipeline_layout_slots(l);
    if (r != VK_SUCCESS) {
        free_obj(l);
        return r;
    }
    *pPipelineLayout = reinterpret_cast<VkPipelineLayout>(l);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineLayout(
    VkDevice device, VkPipelineLayout pipelineLayout,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !pipelineLayout) return;
    VkPipelineLayout_T* l =
        reinterpret_cast<VkPipelineLayout_T*>(pipelineLayout);
    if (is_obj(&l->h, ObjType::PipelineLayout)) free_obj(l);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateComputePipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkComputePipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator, VkPipeline* pPipelines) {
    (void)pipelineCache;
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfos || !pPipelines)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    VkResult overall = VK_SUCCESS;
    for (uint32_t i = 0; i < createInfoCount; ++i) {
        pPipelines[i] = VK_NULL_HANDLE;
        const VkComputePipelineCreateInfo& ci = pCreateInfos[i];
        const VkPipelineShaderStageCreateInfo& stage = ci.stage;
        if (stage.stage != VK_SHADER_STAGE_COMPUTE_BIT) {
            ICD_ERROR("vkCreateComputePipelines: stage is not a compute shader");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        VkShaderModule_T* module =
            reinterpret_cast<VkShaderModule_T*>(stage.module);
        VkPipelineLayout_T* layout =
            reinterpret_cast<VkPipelineLayout_T*>(ci.layout);
        if (!is_obj(&module->h, ObjType::ShaderModule) ||
            !is_obj(&layout->h, ObjType::PipelineLayout)) {
            ICD_ERROR("vkCreateComputePipelines: invalid shader module or "
                      "pipeline layout");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        if (stage.pSpecializationInfo &&
            stage.pSpecializationInfo->mapEntryCount > 0) {
            ICD_ERROR("vkCreateComputePipelines: specialization constants are "
                      "not supported by the AISA subset");
            overall = VK_ERROR_FEATURE_NOT_PRESENT;
            continue;
        }
        if (!stage.pName || stage.pName[0] == '\0') {
            ICD_ERROR("vkCreateComputePipelines: missing entry point name");
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        aurora::CompileOptions opts;
        opts.binding_offsets = layout->slot_offsets;
        aurora::CompileResult cr = aurora::compile_spirv(
            reinterpret_cast<const uint8_t*>(module->code.data()),
            module->code.size() * 4, opts);
        if (!cr.ok) {
            ICD_ERROR("compute pipeline for '%s' rejected: %s",
                      stage.pName, cr.error.c_str());
            overall = VK_ERROR_INITIALIZATION_FAILED;
            continue;
        }
        for (const auto& w : cr.warnings)
            ICD_WARN("pipeline '%s': %s", stage.pName, w.c_str());
        VkPipeline_T* p = new_obj<VkPipeline_T>();
        p->h.type = ObjType::Pipeline;
        p->device = d;
        p->layout = layout;
        p->kernel.name = stage.pName;
        p->kernel.code = cr.code;
        p->kernel.entry_pc = cr.entry_pc[0];
        p->kernel.smem_bytes = cr.smem_bytes;
        p->kernel.num_gprs = cr.num_gprs;
        p->kernel.max_instructions = 100'000'000;
        p->used_bindings = cr.bindings;
        p->local_size[0] = cr.local_size[0];
        p->local_size[1] = cr.local_size[1];
        p->local_size[2] = cr.local_size[2];
        pPipelines[i] = reinterpret_cast<VkPipeline>(p);
    }
    return overall;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateGraphicsPipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo* pCreateInfos,
    const VkAllocationCallbacks* pAllocator, VkPipeline* pPipelines) {
    (void)device;
    (void)pipelineCache;
    (void)createInfoCount;
    (void)pCreateInfos;
    (void)pAllocator;
    (void)pPipelines;
    return unsupported("vkCreateGraphicsPipelines");
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyPipeline(VkDevice device, VkPipeline pipeline,
                  const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !pipeline) return;
    VkPipeline_T* p = reinterpret_cast<VkPipeline_T*>(pipeline);
    if (is_obj(&p->h, ObjType::Pipeline)) free_obj(p);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreatePipelineCache(
    VkDevice device, const VkPipelineCacheCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkPipelineCache* pPipelineCache) {
    (void)pCreateInfo;
    (void)pAllocator;
    if (!valid_device(device) || !pPipelineCache)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkPipelineCache_T* c = new_obj<VkPipelineCache_T>();
    c->h.type = ObjType::PipelineCache;
    c->device = reinterpret_cast<VkDevice_T*>(device);
    *pPipelineCache = reinterpret_cast<VkPipelineCache>(c);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineCache(
    VkDevice device, VkPipelineCache pipelineCache,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !pipelineCache) return;
    VkPipelineCache_T* c = reinterpret_cast<VkPipelineCache_T*>(pipelineCache);
    if (is_obj(&c->h, ObjType::PipelineCache)) free_obj(c);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetPipelineCacheData(
    VkDevice device, VkPipelineCache pipelineCache, size_t* pDataSize,
    void* pData) {
    (void)device;
    (void)pipelineCache;
    (void)pData;
    if (!pDataSize) return VK_ERROR_INITIALIZATION_FAILED;
    *pDataSize = 0;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkMergePipelineCaches(
    VkDevice device, VkPipelineCache dstCache, uint32_t srcCacheCount,
    const VkPipelineCache* pSrcCaches) {
    (void)device;
    (void)dstCache;
    (void)srcCacheCount;
    (void)pSrcCaches;
    return VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// Command pools / buffers
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateCommandPool(
    VkDevice device, const VkCommandPoolCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkCommandPool* pCommandPool) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pCommandPool)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->queueFamilyIndex != 0) {
        ICD_ERROR("vkCreateCommandPool: only queue family 0 exists");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkCommandPool_T* p = new_obj<VkCommandPool_T>();
    p->h.type = ObjType::CommandPool;
    p->device = reinterpret_cast<VkDevice_T*>(device);
    p->family = pCreateInfo->queueFamilyIndex;
    p->flags = pCreateInfo->flags;
    *pCommandPool = reinterpret_cast<VkCommandPool>(p);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyCommandPool(
    VkDevice device, VkCommandPool commandPool,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !commandPool) return;
    VkCommandPool_T* p = reinterpret_cast<VkCommandPool_T*>(commandPool);
    if (!is_obj(&p->h, ObjType::CommandPool)) return;
    for (VkCommandBuffer_T* cb : p->buffers) {
        cb->pool = nullptr;
        free_obj(cb);
    }
    p->buffers.clear();
    free_obj(p);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandPool(
    VkDevice device, VkCommandPool commandPool,
    VkCommandPoolResetFlags flags) {
    (void)flags;
    if (!valid_device(device) || !commandPool)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandPool_T* p = reinterpret_cast<VkCommandPool_T*>(commandPool);
    if (!is_obj(&p->h, ObjType::CommandPool))
        return VK_ERROR_INITIALIZATION_FAILED;
    for (VkCommandBuffer_T* cb : p->buffers) {
        cb->recording = false;
        cb->executable = false;
        cb->pipeline = nullptr;
        cb->bound_sets.clear();
        std::memset(cb->push, 0, sizeof cb->push);
        cb->cmds.clear();
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkAllocateCommandBuffers(
    VkDevice device, const VkCommandBufferAllocateInfo* pAllocateInfo,
    VkCommandBuffer* pCommandBuffers) {
    if (!valid_device(device) || !pAllocateInfo || !pCommandBuffers)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandPool_T* pool =
        reinterpret_cast<VkCommandPool_T*>(pAllocateInfo->commandPool);
    if (!is_obj(&pool->h, ObjType::CommandPool))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pAllocateInfo->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
        ICD_ERROR("vkAllocateCommandBuffers: only primary command buffers are "
                  "supported");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; ++i) {
        VkCommandBuffer_T* cb = new_obj<VkCommandBuffer_T>();
        cb->h.type = ObjType::CommandBuffer;
        cb->device = reinterpret_cast<VkDevice_T*>(device);
        cb->pool = pool;
        pool->buffers.push_back(cb);
        pCommandBuffers[i] = reinterpret_cast<VkCommandBuffer>(cb);
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkFreeCommandBuffers(
    VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount,
    const VkCommandBuffer* pCommandBuffers) {
    if (!valid_device(device) || !commandPool || !pCommandBuffers) return;
    VkCommandPool_T* pool = reinterpret_cast<VkCommandPool_T*>(commandPool);
    if (!is_obj(&pool->h, ObjType::CommandPool)) return;
    for (uint32_t i = 0; i < commandBufferCount; ++i) {
        VkCommandBuffer_T* cb =
            reinterpret_cast<VkCommandBuffer_T*>(pCommandBuffers[i]);
        if (!is_obj(&cb->h, ObjType::CommandBuffer)) continue;
        auto it = std::find(pool->buffers.begin(), pool->buffers.end(), cb);
        if (it != pool->buffers.end()) pool->buffers.erase(it);
        free_obj(cb);
    }
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkBeginCommandBuffer(
    VkCommandBuffer commandBuffer,
    const VkCommandBufferBeginInfo* pBeginInfo) {
    (void)pBeginInfo;
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer_T* cb = commandBuffer;
    cb->recording = true;
    cb->executable = false;
    cb->pipeline = nullptr;
    cb->bound_sets.clear();
    std::memset(cb->push, 0, sizeof cb->push);
    cb->cmds.clear();
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkEndCommandBuffer(VkCommandBuffer commandBuffer) {
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!cb->recording) {
        ICD_ERROR("vkEndCommandBuffer: command buffer is not recording");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    cb->recording = false;
    cb->executable = true;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandBuffer(
    VkCommandBuffer commandBuffer, VkCommandBufferResetFlags flags) {
    (void)flags;
    if (!commandBuffer || !is_obj(&commandBuffer->h, ObjType::CommandBuffer))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer_T* cb = commandBuffer;
    cb->recording = false;
    cb->executable = false;
    cb->pipeline = nullptr;
    cb->bound_sets.clear();
    std::memset(cb->push, 0, sizeof cb->push);
    cb->cmds.clear();
    return VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// Command recording
// ---------------------------------------------------------------------------

namespace {
bool check_recording(VkCommandBuffer cb, const char* what) {
    if (!cb || !is_obj(&cb->h, ObjType::CommandBuffer) || !cb->recording) {
        ICD_ERROR("%s: command buffer is not recording", what);
        return false;
    }
    return true;
}
}  // namespace

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindPipeline(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
    VkPipeline pipeline) {
    if (!check_recording(commandBuffer, "vkCmdBindPipeline")) return;
    if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE) {
        ICD_ERROR("vkCmdBindPipeline: only VK_PIPELINE_BIND_POINT_COMPUTE is "
                  "supported");
        return;
    }
    VkPipeline_T* p = reinterpret_cast<VkPipeline_T*>(pipeline);
    if (!is_obj(&p->h, ObjType::Pipeline)) {
        ICD_ERROR("vkCmdBindPipeline: invalid pipeline");
        return;
    }
    commandBuffer->pipeline = p;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorSets(
    VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
    VkPipelineLayout layout, uint32_t firstSet, uint32_t descriptorSetCount,
    const VkDescriptorSet* pDescriptorSets, uint32_t dynamicOffsetCount,
    const uint32_t* pDynamicOffsets) {
    if (!check_recording(commandBuffer, "vkCmdBindDescriptorSets")) return;
    if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE) {
        ICD_ERROR("vkCmdBindDescriptorSets: only compute bind point supported");
        return;
    }
    if (dynamicOffsetCount > 0) {
        ICD_ERROR("vkCmdBindDescriptorSets: dynamic offsets are not supported");
        return;
    }
    VkPipelineLayout_T* l = reinterpret_cast<VkPipelineLayout_T*>(layout);
    if (!is_obj(&l->h, ObjType::PipelineLayout)) {
        ICD_ERROR("vkCmdBindDescriptorSets: invalid pipeline layout");
        return;
    }
    (void)pDynamicOffsets;
    commandBuffer->bound_sets.clear();
    for (uint32_t i = 0; i < descriptorSetCount; ++i) {
        VkDescriptorSet_T* set =
            reinterpret_cast<VkDescriptorSet_T*>(pDescriptorSets[i]);
        if (!is_obj(&set->h, ObjType::DescriptorSet)) {
            ICD_ERROR("vkCmdBindDescriptorSets: invalid descriptor set %u", i);
            return;
        }
        commandBuffer->bound_sets.push_back({firstSet + i, set});
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPushConstants(
    VkCommandBuffer commandBuffer, VkPipelineLayout layout,
    VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size,
    const void* pValues) {
    (void)layout;
    if (!check_recording(commandBuffer, "vkCmdPushConstants")) return;
    (void)stageFlags;
    if (offset > kMaxPushConstantBytes || size > kMaxPushConstantBytes - offset) {
        ICD_ERROR("vkCmdPushConstants: range [%u, %u) exceeds %u bytes", offset,
                  offset + size, kMaxPushConstantBytes);
        return;
    }
    if (size > 0 && !pValues) {
        ICD_ERROR("vkCmdPushConstants: null data");
        return;
    }
    std::memcpy(commandBuffer->push + offset, pValues, size);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDispatch(
    VkCommandBuffer commandBuffer, uint32_t groupCountX,
    uint32_t groupCountY, uint32_t groupCountZ) {
    if (!check_recording(commandBuffer, "vkCmdDispatch")) return;
    if (!commandBuffer->pipeline) {
        ICD_ERROR("vkCmdDispatch: no compute pipeline is bound");
        return;
    }
    if (groupCountX == 0 || groupCountY == 0 || groupCountZ == 0) {
        ICD_ERROR("vkCmdDispatch: zero workgroup count");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::Dispatch;
    c.pipeline = commandBuffer->pipeline;
    c.sets = commandBuffer->bound_sets;
    std::memcpy(c.push, commandBuffer->push, sizeof c.push);
    c.gx = groupCountX;
    c.gy = groupCountY;
    c.gz = groupCountZ;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdDispatchIndirect(
    VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset) {
    (void)commandBuffer;
    (void)buffer;
    (void)offset;
    unsupported("vkCmdDispatchIndirect");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(
    VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkBuffer dstBuffer,
    uint32_t regionCount, const VkBufferCopy* pRegions) {
    if (!check_recording(commandBuffer, "vkCmdCopyBuffer")) return;
    VkBuffer_T* src = reinterpret_cast<VkBuffer_T*>(srcBuffer);
    VkBuffer_T* dst = reinterpret_cast<VkBuffer_T*>(dstBuffer);
    if (!is_obj(&src->h, ObjType::Buffer) || !is_obj(&dst->h, ObjType::Buffer)) {
        ICD_ERROR("vkCmdCopyBuffer: invalid buffer");
        return;
    }
    for (uint32_t i = 0; i < regionCount; ++i) {
        const VkBufferCopy& r = pRegions[i];
        if (!buffer_range_ok(src, r.srcOffset, r.size) ||
            !buffer_range_ok(dst, r.dstOffset, r.size)) {
            ICD_ERROR("vkCmdCopyBuffer: region %u is out of bounds", i);
            continue;
        }
        Cmd c;
        c.kind = Cmd::Kind::CopyBuffer;
        c.src = src;
        c.dst = dst;
        c.src_offset = r.srcOffset;
        c.dst_offset = r.dstOffset;
        c.size = r.size;
        commandBuffer->cmds.push_back(std::move(c));
    }
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdFillBuffer(
    VkCommandBuffer commandBuffer, VkBuffer dstBuffer, VkDeviceSize dstOffset,
    VkDeviceSize size, uint32_t data) {
    if (!check_recording(commandBuffer, "vkCmdFillBuffer")) return;
    VkBuffer_T* dst = reinterpret_cast<VkBuffer_T*>(dstBuffer);
    if (!is_obj(&dst->h, ObjType::Buffer)) {
        ICD_ERROR("vkCmdFillBuffer: invalid buffer");
        return;
    }
    if (size == VK_WHOLE_SIZE) {
        if (dstOffset > dst->size) {
            ICD_ERROR("vkCmdFillBuffer: offset out of range");
            return;
        }
        size = dst->size - dstOffset;
    }
    if (dstOffset % 4 != 0 || size % 4 != 0) {
        ICD_ERROR("vkCmdFillBuffer: offset and size must be 4-byte aligned");
        return;
    }
    if (!buffer_range_ok(dst, dstOffset, size)) {
        ICD_ERROR("vkCmdFillBuffer: range out of bounds");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::FillBuffer;
    c.dst = dst;
    c.dst_offset = dstOffset;
    c.size = size;
    c.fill = data;
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdUpdateBuffer(
    VkCommandBuffer commandBuffer, VkBuffer dstBuffer, VkDeviceSize dstOffset,
    VkDeviceSize dataSize, const void* pData) {
    if (!check_recording(commandBuffer, "vkCmdUpdateBuffer")) return;
    VkBuffer_T* dst = reinterpret_cast<VkBuffer_T*>(dstBuffer);
    if (!is_obj(&dst->h, ObjType::Buffer)) {
        ICD_ERROR("vkCmdUpdateBuffer: invalid buffer");
        return;
    }
    if (dataSize > 65536) {
        ICD_ERROR("vkCmdUpdateBuffer: dataSize %llu exceeds the 64 KiB limit",
                  static_cast<unsigned long long>(dataSize));
        return;
    }
    if (dataSize % 4 != 0 || dstOffset % 4 != 0) {
        ICD_ERROR("vkCmdUpdateBuffer: offset and size must be 4-byte aligned");
        return;
    }
    if (!buffer_range_ok(dst, dstOffset, dataSize)) {
        ICD_ERROR("vkCmdUpdateBuffer: range out of bounds");
        return;
    }
    if (dataSize > 0 && !pData) {
        ICD_ERROR("vkCmdUpdateBuffer: null data");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::UpdateBuffer;
    c.dst = dst;
    c.update_offset = dstOffset;
    c.update_data.assign(static_cast<const uint8_t*>(pData),
                         static_cast<const uint8_t*>(pData) + dataSize);
    commandBuffer->cmds.push_back(std::move(c));
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(
    VkCommandBuffer commandBuffer, VkPipelineStageFlags srcStageMask,
    VkPipelineStageFlags dstStageMask, VkDependencyFlags dependencyFlags,
    uint32_t memoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers,
    uint32_t bufferMemoryBarrierCount,
    const VkBufferMemoryBarrier* pBufferMemoryBarriers,
    uint32_t imageMemoryBarrierCount,
    const VkImageMemoryBarrier* pImageMemoryBarriers) {
    (void)srcStageMask;
    (void)dstStageMask;
    (void)dependencyFlags;
    (void)memoryBarrierCount;
    (void)pMemoryBarriers;
    (void)bufferMemoryBarrierCount;
    (void)pBufferMemoryBarriers;
    if (!check_recording(commandBuffer, "vkCmdPipelineBarrier")) return;
    if (imageMemoryBarrierCount > 0) {
        unsupported("vkCmdPipelineBarrier with image barriers");
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::Barrier;
    commandBuffer->cmds.push_back(std::move(c));
}

// ---------------------------------------------------------------------------
// Fences / semaphores / events
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateFence(VkDevice device, const VkFenceCreateInfo* pCreateInfo,
              const VkAllocationCallbacks* pAllocator, VkFence* pFence) {
    (void)pAllocator;
    if (!valid_device(device) || !pFence || !pCreateInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkFence_T* f = new_obj<VkFence_T>();
    f->h.type = ObjType::Fence;
    f->device = reinterpret_cast<VkDevice_T*>(device);
    f->signaled = (pCreateInfo->flags & VK_FENCE_CREATE_SIGNALED_BIT) != 0;
    *pFence = reinterpret_cast<VkFence>(f);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyFence(VkDevice device, VkFence fence,
               const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !fence) return;
    VkFence_T* f = reinterpret_cast<VkFence_T*>(fence);
    if (is_obj(&f->h, ObjType::Fence)) free_obj(f);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetFenceStatus(VkDevice device,
                                                            VkFence fence) {
    if (!valid_device(device) || !fence) return VK_ERROR_INITIALIZATION_FAILED;
    VkFence_T* f = reinterpret_cast<VkFence_T*>(fence);
    if (!is_obj(&f->h, ObjType::Fence)) return VK_ERROR_INITIALIZATION_FAILED;
    return f->signaled ? VK_SUCCESS : VK_NOT_READY;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetFences(
    VkDevice device, uint32_t fenceCount, const VkFence* pFences) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    for (uint32_t i = 0; i < fenceCount; ++i) {
        VkFence_T* f = reinterpret_cast<VkFence_T*>(pFences[i]);
        if (!is_obj(&f->h, ObjType::Fence))
            return VK_ERROR_INITIALIZATION_FAILED;
        f->signaled = false;
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkWaitForFences(VkDevice device, uint32_t fenceCount, const VkFence* pFences,
                VkBool32 waitAll, uint64_t timeout) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    // Submission is synchronous, so a fence that is not signaled can never
    // become signaled by this device.  Report VK_TIMEOUT instead of blocking.
    if (fenceCount == 0) return VK_SUCCESS;
    bool all = true;
    bool any = false;
    for (uint32_t i = 0; i < fenceCount; ++i) {
        VkFence_T* f = reinterpret_cast<VkFence_T*>(pFences[i]);
        if (!is_obj(&f->h, ObjType::Fence))
            return VK_ERROR_INITIALIZATION_FAILED;
        if (f->signaled)
            any = true;
        else
            all = false;
    }
    if (waitAll ? all : any) return VK_SUCCESS;
    (void)timeout;
    ICD_WARN("vkWaitForFences: fences cannot become signaled (synchronous "
             "backend); returning VK_TIMEOUT");
    return VK_TIMEOUT;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateSemaphore(
    VkDevice device, const VkSemaphoreCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSemaphore* pSemaphore) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pSemaphore)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkSemaphore_T* s = new_obj<VkSemaphore_T>();
    s->h.type = ObjType::Semaphore;
    s->device = reinterpret_cast<VkDevice_T*>(device);
    s->type = VK_SEMAPHORE_TYPE_BINARY;
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         b; b = b->pNext) {
        if (b->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
            auto* t = reinterpret_cast<const VkSemaphoreTypeCreateInfo*>(b);
            s->type = t->semaphoreType;
            s->value = t->initialValue;
        }
    }
    *pSemaphore = reinterpret_cast<VkSemaphore>(s);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroySemaphore(VkDevice device, VkSemaphore semaphore,
                   const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !semaphore) return;
    VkSemaphore_T* s = reinterpret_cast<VkSemaphore_T*>(semaphore);
    if (is_obj(&s->h, ObjType::Semaphore)) free_obj(s);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetSemaphoreCounterValue(
    VkDevice device, VkSemaphore semaphore, uint64_t* pValue) {
    if (!valid_device(device) || !pValue) return VK_ERROR_INITIALIZATION_FAILED;
    VkSemaphore_T* s = reinterpret_cast<VkSemaphore_T*>(semaphore);
    if (!is_obj(&s->h, ObjType::Semaphore))
        return VK_ERROR_INITIALIZATION_FAILED;
    *pValue = s->value;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkWaitSemaphores(
    VkDevice device, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout) {
    (void)timeout;
    if (!valid_device(device) || !pWaitInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    bool all = true, any = false;
    for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; ++i) {
        VkSemaphore_T* s =
            reinterpret_cast<VkSemaphore_T*>(pWaitInfo->pSemaphores[i]);
        if (!is_obj(&s->h, ObjType::Semaphore))
            return VK_ERROR_INITIALIZATION_FAILED;
        if (s->value >= pWaitInfo->pValues[i])
            any = true;
        else
            all = false;
    }
    const bool ok = (pWaitInfo->flags & VK_SEMAPHORE_WAIT_ANY_BIT) ? any : all;
    return ok ? VK_SUCCESS : VK_TIMEOUT;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkSignalSemaphore(
    VkDevice device, const VkSemaphoreSignalInfo* pSignalInfo) {
    if (!valid_device(device) || !pSignalInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkSemaphore_T* s =
        reinterpret_cast<VkSemaphore_T*>(pSignalInfo->semaphore);
    if (!is_obj(&s->h, ObjType::Semaphore))
        return VK_ERROR_INITIALIZATION_FAILED;
    if (s->type != VK_SEMAPHORE_TYPE_TIMELINE) {
        ICD_ERROR("vkSignalSemaphore: only timeline semaphores can be "
                  "signaled from the host");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    s->value = std::max(s->value, pSignalInfo->value);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateEvent(VkDevice device, const VkEventCreateInfo* pCreateInfo,
              const VkAllocationCallbacks* pAllocator, VkEvent* pEvent) {
    (void)pAllocator;
    if (!valid_device(device) || !pCreateInfo || !pEvent)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkEvent_T* e = new_obj<VkEvent_T>();
    e->h.type = ObjType::Event;
    e->device = reinterpret_cast<VkDevice_T*>(device);
    *pEvent = reinterpret_cast<VkEvent>(e);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyEvent(VkDevice device, VkEvent event,
               const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !event) return;
    VkEvent_T* e = reinterpret_cast<VkEvent_T*>(event);
    if (is_obj(&e->h, ObjType::Event)) free_obj(e);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetEventStatus(VkDevice device,
                                                            VkEvent event) {
    if (!valid_device(device) || !event) return VK_ERROR_INITIALIZATION_FAILED;
    VkEvent_T* e = reinterpret_cast<VkEvent_T*>(event);
    if (!is_obj(&e->h, ObjType::Event)) return VK_ERROR_INITIALIZATION_FAILED;
    return e->signaled ? VK_EVENT_SET : VK_EVENT_RESET;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkSetEvent(VkDevice device,
                                                      VkEvent event) {
    if (!valid_device(device) || !event) return VK_ERROR_INITIALIZATION_FAILED;
    VkEvent_T* e = reinterpret_cast<VkEvent_T*>(event);
    if (is_obj(&e->h, ObjType::Event)) e->signaled = true;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetEvent(VkDevice device,
                                                        VkEvent event) {
    if (!valid_device(device) || !event) return VK_ERROR_INITIALIZATION_FAILED;
    VkEvent_T* e = reinterpret_cast<VkEvent_T*>(event);
    if (is_obj(&e->h, ObjType::Event)) e->signaled = false;
    return VK_SUCCESS;
}

// ---------------------------------------------------------------------------
// Public instance proc addr and the test hook
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (!instance) return lookup_global(pName);
    if (!valid_instance(instance)) return nullptr;
    return lookup_instance(pName);
}

extern "C" VKAPI_ATTR int aurora_icd_live_objects(void) {
    return g_live_objects.load();
}
