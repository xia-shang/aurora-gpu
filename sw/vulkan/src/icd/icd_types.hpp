// Aurora Vulkan ICD shared object model, constants, and logging helpers.
// (split from icd.cpp; all internal ICD modules include icd_internal.hpp)
#pragma once
#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <thread>
#include <set>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "aurora/backend.hpp"
#include "aurora/compiler.hpp"
#include "aurora/compiler_llvm.hpp"
#include "aurora/rasterizer.hpp"
#include "aurora/format_info.hpp"
#include "aurora/trace.hpp"
#include "depth_formats.hpp"
#include "maintenance.hpp"
#include "descriptor_rules.hpp"
#include "query_support.hpp"
#include "format_view_alias.hpp"
#include "storage16.hpp"
#include "ycbcr_format.hpp"
#include "extension_metadata.hpp"
#include "renderpass_core.hpp"

using aurora_renderpass::input_attachment_tex_format;
using aurora_renderpass::is_supported_input_layout;


using namespace aurora::ycbcr_icd;


using namespace aurora::ycbcr_icd;

inline void icd_log(const char* level, const char* fmt, ...) {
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
// Thread-local protected queue-operation flag latched while executing a
// command from a protected command buffer. Backend jobs (compute/vertex/
// fragment/raster/ROP) snapshot it into their protected_operation field so
// both RefBackend and the RTL SimBackend/hardware path enforce the Vulkan 1.1
// protected-memory access rules at the memory-operation boundary too.
inline thread_local bool g_protected_operation = false;
struct ProtectedOperationScope {
    bool previous;
    explicit ProtectedOperationScope(bool value)
        : previous(g_protected_operation) {
        g_protected_operation = value;
    }
    ~ProtectedOperationScope() { g_protected_operation = previous; }
};
constexpr uint32_t kMaxPushConstantBytes = aurora::abi::PUSH_CONSTANT_MAX_BYTES;
// Vulkan 1.3 inline uniform block limits.  Each block is copied into the
// constant-bank inline table; the advertised per-set total (4 KiB) times the
// 8-set pipeline-layout bound fits inside INLINE_UNIFORM_CAPACITY (56 KiB).
constexpr uint32_t kMaxInlineUniformBlockSize = 512;
constexpr uint32_t kMaxPerStageInlineUniformBlocks = 8;
constexpr uint32_t kMaxDescriptorSetInlineUniformBlocks = 8;
constexpr uint32_t kMaxInlineUniformTotalSize =
    kMaxInlineUniformBlockSize * kMaxDescriptorSetInlineUniformBlocks;
// Bounded VK_KHR_push_descriptor limit.  A push-descriptor layout may declare
// at most this many total descriptors across all bindings; pushed descriptors
// are snapshotted into the command buffer at record time and use the same
// constant-bank descriptor table as ordinary descriptor sets.
constexpr uint32_t kMaxPushDescriptors = 32;
// VK_KHR_maintenance7 dynamic uniform/storage-buffer total limits.  The
// implementation supports the same bounded dynamic counts as the core
// maxDescriptorSetUniformBuffersDynamic (16) and
// maxDescriptorSetStorageBuffersDynamic (64) limits; the maintenance7 total
// properties report the exact spec-minimum combined capacity and
// vkCreatePipelineLayout enforces these counts.
constexpr uint32_t kMaxDescriptorSetUniformBuffersDynamic = 16;
constexpr uint32_t kMaxDescriptorSetStorageBuffersDynamic = 64;
constexpr uint32_t kMaxDescriptorSetTotalUniformBuffersDynamic =
    kMaxDescriptorSetUniformBuffersDynamic;
constexpr uint32_t kMaxDescriptorSetTotalStorageBuffersDynamic =
    kMaxDescriptorSetStorageBuffersDynamic;
constexpr uint32_t kMaxDescriptorSetTotalBuffersDynamic =
    kMaxDescriptorSetTotalUniformBuffersDynamic +
    kMaxDescriptorSetTotalStorageBuffersDynamic;
constexpr uint32_t kMaxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic =
    kMaxDescriptorSetUniformBuffersDynamic;
constexpr uint32_t kMaxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic =
    kMaxDescriptorSetStorageBuffersDynamic;
constexpr uint32_t kMaxDescriptorSetUpdateAfterBindTotalBuffersDynamic =
    kMaxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic +
    kMaxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic;
// VK_KHR_maintenance6 maxCombinedImageSamplerDescriptorCount.  Every supported
// YCbCr combined-image-sampler format uses one descriptor in this ICD (mirrored
// by VkSamplerYcbcrConversionImageFormatProperties::
// combinedImageSamplerDescriptorCount == 1), including multi-plane formats.
constexpr uint32_t kMaxCombinedImageSamplerDescriptorCount = 1;
// VK_EXT_texel_buffer_alignment / Vulkan 1.3 promoted properties.  The
// supported texel-buffer formats have 1..16 byte texels.  Reporting a 16-byte
// base alignment with single-texel alignment means the effective offset
// alignment is min(16, texel bytes) for each format; vkCreateBufferView
// enforces exactly that when the feature is enabled.
constexpr VkDeviceSize kUniformTexelBufferOffsetAlignmentBytes = 16;
constexpr VkBool32 kUniformTexelBufferOffsetSingleTexelAlignment = VK_TRUE;
constexpr VkDeviceSize kStorageTexelBufferOffsetAlignmentBytes = 16;
constexpr VkBool32 kStorageTexelBufferOffsetSingleTexelAlignment = VK_TRUE;
constexpr uint32_t kApiVersion = VK_API_VERSION_1_3;
// AURORA_VK_FORCE_API_VERSION optionally caps the advertised Vulkan API
// version for CTS milestone runs (for example AURORA_VK_FORCE_API_VERSION=1.1
// makes dEQP derive usedApiVersion 1.1).  When unset the ICD advertises 1.3
// exactly as before.  Values must be 1.0, 1.1, 1.2 or 1.3 (an optional .patch
// suffix is accepted and ignored); malformed or unsupported values fail
// instance enumeration/creation loudly instead of silently falling back.
inline bool parse_forced_api_version(uint32_t* out) {
    if (!out) return false;
    const char* env = std::getenv("AURORA_VK_FORCE_API_VERSION");
    if (!env || !*env) {
        *out = kApiVersion;
        return true;
    }
    const char* p = env;
    auto read_number = [&](uint32_t* value, uint32_t max) {
        if (*p < '0' || *p > '9') return false;
        uint32_t v = 0;
        while (*p >= '0' && *p <= '9') {
            v = v * 10u + static_cast<uint32_t>(*p - '0');
            if (v > max) return false;
            ++p;
        }
        *value = v;
        return true;
    };
    uint32_t major = 0, minor = 0;
    if (!read_number(&major, 1u) || *p != '.') return false;
    ++p;
    if (!read_number(&minor, 9u)) return false;
    if (*p == '.') {
        ++p;
        uint32_t patch = 0;
        if (!read_number(&patch, 999u)) return false;
    }
    if (*p != '\0' || major != 1u || minor > 3u) return false;
    const uint32_t version = VK_MAKE_API_VERSION(0, major, minor, 0);
    if (version < VK_API_VERSION_1_0 || version > kApiVersion) return false;
    *out = version;
    return true;
}

inline uint32_t effective_api_version() {
    uint32_t version = 0;
    if (!parse_forced_api_version(&version)) {
        const char* env = std::getenv("AURORA_VK_FORCE_API_VERSION");
        ICD_ERROR("AURORA_VK_FORCE_API_VERSION='%s' is invalid (expected 1.0, "
                  "1.1, 1.2 or 1.3)", env ? env : "");
        return 0;
    }
    return version;
}
constexpr uint64_t kHeapSize = 256ull * 1024 * 1024;
// Bounded external-memory slice: only Linux OPAQUE_FD handles are implemented.
// All external allocations use a single memfd MAP_SHARED backing, so imported
// and exported memory is genuinely shared across devices and processes on the
// UMA flat address space.  OPAQUE_WIN32 / DMA_BUF / other handle types are
// deliberately unsupported and advertised as zero-capability.
constexpr VkExternalMemoryHandleTypeFlags kSupportedExternalMemoryHandleTypes =
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
// Stable nonzero identifiers so OPAQUE_FD sharing correlation matches across
// instances/processes of this driver/device (spec requires both UUIDs match).
constexpr uint8_t kAuroraDeviceUUID[VK_UUID_SIZE] = {
    0x41, 0x55, 0x52, 0x4f, 0x52, 0x41, 0x2d, 0x47,
    0x50, 0x55, 0x2d, 0x55, 0x4d, 0x41, 0x01, 0x00};
constexpr uint8_t kAuroraDriverUUID[VK_UUID_SIZE] = {
    0x41, 0x55, 0x52, 0x4f, 0x52, 0x41, 0x2d, 0x56,
    0x4b, 0x2d, 0x31, 0x2d, 0x33, 0x00, 0x01, 0x00};
// VK_EXT_shader_module_identifier algorithm UUID.  Identifies the clean-room
// SHA-256 identifier algorithm over the VkShaderModuleCreateInfo inputs below.
// Non-zero and deterministic across driver instances/processes (derive from
// sha256("aurora-gpu/VK_EXT_shader_module_identifier/SHA-256/v1")[:16] with
// UUID version/variant bits applied).
constexpr uint8_t kAuroraShaderModuleIdentifierAlgorithmUUID[VK_UUID_SIZE] = {
    0xd9, 0xa5, 0x5c, 0x56, 0x35, 0x13, 0x59, 0xf4,
    0xa9, 0x6c, 0x79, 0x06, 0x4d, 0x46, 0xd9, 0x1f};
// Vulkan 1.1 maintenance3 minimums.  A descriptor set layout accepts at most
// this many descriptors (inline uniform blocks count as one descriptor each);
// maxMemoryAllocationSize reports the spec-required 1 GiB allocation-size
// limit even though the flat UMA heap is smaller, so allocations above the
// heap fail with VK_ERROR_OUT_OF_DEVICE_MEMORY rather than invalid usage.
constexpr uint32_t kMaxPerSetDescriptors = 1024;
constexpr uint64_t kMaxMemoryAllocationSize = 1ull << 30;
// Image usage bits with defined image-view/attachment semantics in this ICD.
constexpr VkImageUsageFlags kKnownImageUsageBits =
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
    VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
    VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
// Vulkan's VkPhysicalDeviceMaintenance4Properties::maxBufferSize has a 1 GiB
// minimum.  Buffer creation is metadata-only until memory is bound, so the
// driver can honestly accept buffers up to that size while device-memory
// allocations remain bounded by kHeapSize.
constexpr uint64_t kMaxBufferSize = 1ull << 30;
// Bounded host-side private-data storage.  The implementation guarantees at
// least this many concurrent VkPrivateDataSlot objects per device.
constexpr uint32_t kMaxPrivateDataSlots = 65536;
constexpr size_t kMaxPrivateDataEntries = 1u << 20;

// Core vkCmdDrawIndirect/vkCmdDrawIndexedIndirect and the
// VK_KHR_draw_indirect_count entry points execute one draw at a time through
// the same path as vkCmdDraw.  Vulkan 1.2 specifies a minimum
// VkPhysicalDeviceLimits::maxDrawIndirectCount of 2^16-1 for implementations
// that support drawIndirectCount; the host command expansion and RTL loop
// both handle that bound.  A command above it is rejected at record time.
constexpr uint32_t kMaxDrawIndirectCount = 0xFFFFu;
// G6.10 instancing bounds. The vertex output staging is one contiguous block
// per instance and the backend instance cap is 64; maxVertexAttribDivisor is
// the Vulkan 1.2 promoted VK_EXT_vertex_attribute_divisor minimum (2^16-1)
// and is implemented by the input assembler's floor(instanceIndex / divisor)
// fetch rule.  Both are documented in docs/vulkan-rtl-backend.md.
constexpr uint32_t kMaxInstanceCount = 64;
constexpr uint32_t kMaxVertexAttribDivisor = 0xFFFFu;
constexpr uint32_t kMaxImageArrayLayers = 256;
constexpr uint32_t kMaxVertexInputBindings = 16;
constexpr uint32_t kMaxInstancedVertexRecords = 1u << 20;
// Core Vulkan 1.1 multiview limits.  maxMultiviewViewCount is bounded to the
// render-pass subpass maximum (8) and maxMultiviewInstanceIndex reports the
// Vulkan 1.1 minimum floor (2^27-1); per-draw instance staging still applies
// its own documented kMaxInstanceCount bound.
constexpr uint32_t kMaxMultiviewViewCount = 8;
constexpr uint32_t kMaxMultiviewInstanceIndex = 0x07FFFFFFu;
constexpr uint32_t kMaxViewMask = (1u << kMaxMultiviewViewCount) - 1u;
// VK_EXT_discard_rectangles bounded active rectangle limit.  The extension
// requires at least 4 when supported; the host RefBackend and RTL staging
// pass implement arbitrary per-draw rectangles up to this bound.
constexpr uint32_t kMaxDiscardRectangles = 4;

// AURORA_VK_BACKEND selects how dispatches execute: unset or "ref" uses the
// host AISA interpreter, "sim" uses the Verilator RTL model through
// `aurora_sim`.  Any other value fails device creation loudly.
inline const char* backend_env() { return std::getenv("AURORA_VK_BACKEND"); }

// Every shader goes through the LLVM pipeline (SPIR-V -> LLVM IR -> opt ->
// AISA).  A missing LLVM toolchain is a loud compile failure, never a silent
// fallback.
inline aurora::CompileResult compile_shader(const uint8_t* data, size_t size,
                                     const aurora::CompileOptions& options) {
    aurora::CompileResult r = aurora::compile_spirv(data, size, options);
    if (!r.ok && r.error.find("LLVM `opt` was not found") != std::string::npos)
        ICD_ERROR("shader compiler: %s", r.error.c_str());
    return r;
}

inline bool sim_backend_requested() {
    const char* env = backend_env();
    return env && std::strcmp(env, "sim") == 0;
}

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
    RenderPass,
    Framebuffer,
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
    QueryPool,
    PrivateDataSlot,
    DescriptorUpdateTemplate,
    SamplerYcbcrConversion,
};

struct ObjHeader {
    // The loader owns the first word of every dispatchable object: it stores
    // its dispatch-table pointer there (see the vk_icd.h contract).  Our own
    // magic/type live immediately after it.
    VK_LOADER_DATA loader_data;
    uint32_t magic = kMagic;
    ObjType type = ObjType::Instance;
    // Monotonic identity for private-data association.  Reusing a heap
    // address for a newly created object must never expose stale private data.
    uint64_t object_id = 0;
    // Host allocation-callback bookkeeping.  Objects created with a non-NULL
    // VkAllocationCallbacks allocate their storage through pfnAllocation and
    // release it through the stored copy of pfnFree/pUserData on destroy.
    bool custom_alloc = false;
    VkAllocationCallbacks allocator{};
    void* alloc_base = nullptr;
    size_t alloc_size = 0;
};

inline std::atomic<int> g_live_objects{0};
inline std::atomic<uint64_t> g_next_object_id{1};
// Process-wide live VkDeviceMemory bytes charged to the single 256 MiB UMA
// heap.  VK_EXT_memory_budget reports this as heapUsage[0]; internal
// implementation staging is not exposed as VkDeviceMemory and is excluded.
inline std::atomic<uint64_t> g_device_memory_live_bytes{0};

// Set of live object identities.  Descriptor storage snapshots resource
// object_ids when descriptors are written; at command execution time a
// resource that was destroyed while only referenced by dynamically unused
// descriptors (valid under descriptorBindingPartiallyBound / descriptor
// lifetime rules) is detected via its id and treated as an unset descriptor
// instead of dereferencing freed host memory.
inline std::mutex g_live_object_ids_mutex;
inline std::set<uint64_t> g_live_object_ids;

inline void register_live_object_id(uint64_t id) {
    std::lock_guard<std::mutex> lock(g_live_object_ids_mutex);
    g_live_object_ids.insert(id);
}

inline void unregister_live_object_id(uint64_t id) {
    std::lock_guard<std::mutex> lock(g_live_object_ids_mutex);
    g_live_object_ids.erase(id);
}

inline bool object_id_is_live(uint64_t id) {
    if (id == 0) return false;
    std::lock_guard<std::mutex> lock(g_live_object_ids_mutex);
    return g_live_object_ids.count(id) != 0;
}

template <typename T, typename... Args>
T* new_obj(Args&&... args) {
    T* p = new T(std::forward<Args>(args)...);
    set_loader_magic_value(p);
    p->h.magic = kMagic;
    p->h.object_id = g_next_object_id.fetch_add(1, std::memory_order_relaxed);
    register_live_object_id(p->h.object_id);
    ++g_live_objects;
    return p;
}

// Allocate an object through application-supplied Vulkan allocation
// callbacks.  The callbacks are copied into the object header so a matching
// destroy frees the exact storage even if the caller's callback struct has
// gone out of scope.  Returns nullptr on allocation failure (callers map
// this to VK_ERROR_OUT_OF_HOST_MEMORY).
template <typename T, typename... Args>
T* new_obj_alloc(const VkAllocationCallbacks* allocator, Args&&... args) {
    if (!allocator) return new_obj<T>(std::forward<Args>(args)...);
    if (!allocator->pfnAllocation || !allocator->pfnFree) return nullptr;
    const size_t size = sizeof(T);
    const size_t alignment = alignof(T) < sizeof(void*) ? sizeof(void*)
                                                       : alignof(T);
    void* mem = allocator->pfnAllocation(
        allocator->pUserData, size, alignment,
        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
    if (!mem) return nullptr;
    T* p = new (mem) T(std::forward<Args>(args)...);
    set_loader_magic_value(p);
    p->h.magic = kMagic;
    p->h.object_id = g_next_object_id.fetch_add(1, std::memory_order_relaxed);
    p->h.custom_alloc = true;
    p->h.allocator = *allocator;
    p->h.alloc_base = mem;
    p->h.alloc_size = size;
    ++g_live_objects;
    return p;
}

inline const VkAllocationCallbacks* obj_callbacks(const ObjHeader& h) {
    return h.custom_alloc ? &h.allocator : nullptr;
}

// Release storage for an object whose live-object accounting/handle magic
// were already retired (used for deferred pipeline-layout storage).
template <typename T>
void free_obj_force(T* p) {
    if (!p) return;
    const bool custom = p->h.custom_alloc;
    const VkAllocationCallbacks cb = p->h.allocator;
    void* base = p->h.alloc_base;
    if (custom) {
        p->~T();
        if (cb.pfnFree) cb.pfnFree(cb.pUserData, base);
    } else {
        delete p;
    }
}

template <typename T>
void free_obj(T* p) {
    if (!p) return;
    if (p->h.magic != kMagic) {
        ICD_ERROR("destroy of an invalid handle (bad magic)");
        return;
    }
    const bool custom = p->h.custom_alloc;
    const VkAllocationCallbacks cb = p->h.allocator;
    void* base = p->h.alloc_base;
    p->h.magic = 0;
    unregister_live_object_id(p->h.object_id);
    --g_live_objects;
    if (custom) {
        p->~T();
        if (cb.pfnFree) cb.pfnFree(cb.pUserData, base);
    } else {
        delete p;
    }
}

inline bool is_obj(const ObjHeader* h, ObjType t) {
    return h && h->magic == kMagic && h->type == t;
}

// ---------------------------------------------------------------------------
// Object definitions
// ---------------------------------------------------------------------------

struct VkPhysicalDevice_T {
    ObjHeader h;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceFeatures features{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkQueueFamilyProperties queue_family{};
    // API version of the most recently created VkInstance.  The single
    // physical device is global in this ICD and vkCreateDevice receives only
    // the physical-device handle, so this records the instance API level for
    // spec-required core-vs-extension gating.
    uint32_t instance_api_version = kApiVersion;
    // Instance extensions enabled by the most recently created instance, used
    // for the Vulkan 1.0 extension-dependency gates.
    std::set<std::string> instance_extensions;
    // Vulkan 1.1 core or VK_KHR_external_memory_capabilities available on the
    // creating instance.  Used by physical-device external-memory queries and
    // device-extension dependency validation.
    bool external_memory_capabilities = true;
    // VK_KHR_device_group_creation enabled on the most recently created
    // instance (promoted to core Vulkan 1.1).
    bool device_group_creation_enabled = false;
};

struct VkInstance_T {
    ObjHeader h;
    uint32_t api_version = kApiVersion;
    std::set<std::string> enabled_extensions;
    bool device_group_creation_enabled = false;
    // Per-instance physical-device handle carrying the instance API version
    // and enabled instance extensions.  Multiple instances can be alive at
    // once, each with different API/extensions, so physical-device queries
    // must resolve the handle returned by that instance rather than a single
    // process-global snapshot.
    VkPhysicalDevice_T* physical_device = nullptr;
};

struct AuroraBufferDesc {
    uint64_t address = 0;
    uint64_t range = 0;
    // Original buffer byte size and descriptor offset, kept so a non-zero
    // dynamic offset can be bounds-checked at submit time (offset +
    // dynamicOffset + range <= buffer size).
    uint64_t buffer_size = 0;
    uint64_t base_offset = 0;
    bool valid = false;
    // Snapshot of the bound VkBuffer's protected-memory flag, used by the
    // Vulkan 1.1 protected-memory access rules at dispatch/draw time.
    bool protected_resource = false;
};

struct VkDescriptorSet_T;
struct VkDescriptorSetLayout_T;
struct PushedDescriptorSet;

// A bound descriptor set snapshot for a command.  Dynamic offsets apply only
// to VK_DESCRIPTOR_TYPE_*_BUFFER_DYNAMIC bindings and are keyed by
// (binding << 32) | array_element.  Pushed sets carry an owned snapshot
// instead of a VkDescriptorSet_T pointer.
struct BoundDescriptorSet {
    uint32_t set = 0;
    VkDescriptorSet_T* descriptor_set = nullptr;
    std::shared_ptr<const PushedDescriptorSet> pushed;
    std::map<uint64_t, uint32_t> dynamic_offsets;
};

struct VkDevice_T;
struct VkDescriptorUpdateTemplate_T;

struct VkCommandBuffer_T;
struct PendingQueueJob;

struct VkQueue_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkDeviceQueueCreateFlags flags = 0;
    uint32_t family = 0;
    uint32_t queue_index = 0;
    // VK_KHR_global_priority / VK_EXT_global_priority creation hint.  Only
    // VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR is accepted and reported; the
    // single-UMA-queue implementation records the value without changing
    // scheduling (the spec makes no ordering or QoS guarantee).
    VkQueueGlobalPriorityKHR global_priority =
        VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
    // FIFO of submissions whose waits are not yet satisfied.  Submission is
    // synchronous when every wait is immediately ready; only wait-before-
    // signal submissions (events, timeline/binary semaphores) are parked here
    // and executed in queue order by progress_device_queues_locked().
    std::vector<PendingQueueJob*> pending_jobs;
};

struct VkBuffer_T;
struct VkImage_T;

struct VkDeviceMemory_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    uint64_t base = 0;
    VkDeviceSize size = 0;
    // Host-visible memory can be mapped through either the legacy
    // vkMapMemory/vkUnmapMemory pair or VK_KHR_map_memory2's
    // vkMapMemory2KHR/vkUnmapMemory2KHR pair.  Both APIs share this mapping
    // state, including the exact [offset, offset+size) range selected at map
    // time; unmap always unmaps the whole tracked range.
    bool mapped = false;
    VkDeviceSize mapped_offset = 0;
    VkDeviceSize mapped_size = 0;
    void* mapped_ptr = nullptr;
    // Memory type property flags captured at allocation time.  Host mapping
    // requires VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT; protected memory types
    // intentionally never report it.
    VkMemoryPropertyFlags memory_property_flags = 0;
    // External-memory state. Only OPAQUE_FD is implemented; every external
    // allocation is backed by one Linux memfd mapping (MAP_SHARED).
    bool imported = false;
    bool shared = false;
    VkExternalMemoryHandleTypeFlags export_handle_types = 0;
    VkExternalMemoryHandleTypeFlags import_handle_type = 0;
    // Optional VkMemoryDedicatedAllocateInfo association (at most one of
    // these is non-null). Only the associated resource (or an identical
    // ALIAS_BIT image for dedicated_image) may bind this memory.
    VkBuffer_T* dedicated_buffer = nullptr;
    VkImage_T* dedicated_image = nullptr;
    bool protected_memory = false;
    // VK_EXT_memory_priority hint for this allocation (0.5 when the
    // pNext structure is absent, matching the specification default).  The
    // entire device address space is one host-backed 256 MiB UMA heap, so
    // there is no separate device-local/host-local migration or eviction
    // policy; the validated hint is still retained on the memory object.
    float priority = 0.5f;
};

struct VkBuffer_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkDeviceSize size = 0;
    VkBufferUsageFlags usage = 0;
    VkExternalMemoryHandleTypeFlags external_handle_types = 0;
    bool bound = false;
    bool protected_resource = false;
    VkDeviceMemory_T* memory = nullptr;
    VkDeviceSize memory_offset = 0;
    uint64_t device_address = 0;
};

struct VkImage_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkImageCreateInfo info{};
    // VkImageFormatListCreateInfo::pViewFormats when viewFormatCount > 0.
    // Empty means no explicit list (the image's own format, or compatible
    // formats when VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT is set).
    std::vector<VkFormat> view_formats;
    VkDeviceSize size = 0;
    VkDeviceSize row_pitch = 0;
    VkExternalMemoryHandleTypeFlags external_handle_types = 0;
    bool bound = false;
    bool protected_resource = false;
    VkDeviceMemory_T* memory = nullptr;
    VkDeviceSize memory_offset = 0;
    uint64_t device_address = 0;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    // VK_EXT_image_compression_control image-create metadata.  The UMA
    // backing is one flat uncompressed layout and never enables lossless or
    // fixed-rate compression, so the accepted request flags are retained only
    // for bookkeeping while layout2 always reports DISABLED/NONE truthfully.
    bool compression_control_requested = false;
    VkImageCompressionFlagsEXT compression_control_flags =
        VK_IMAGE_COMPRESSION_DEFAULT_EXT;
    // VK_EXT_separate_stencil_usage / Vulkan 1.2
    // VkImageStencilUsageCreateInfo.  When present, the stencil aspect is
    // limited to stencil_usage and the depth/other aspects keep info.usage.
    bool has_separate_stencil_usage = false;
    VkImageUsageFlags stencil_usage = 0;
};

struct VkImageView_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkImage_T* image = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    // VkImageViewUsageCreateInfo override or the image usage inherited at
    // view creation (VK_KHR_maintenance2 extended usage).
    VkImageUsageFlags usage = 0;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    // Component mapping selected at view creation (applied to sampled
    // results; recorded in the TEX descriptor ADDRESS_U high bits).
    VkComponentMapping components{};
    // Base mip selected by subresourceRange.baseMipLevel. Sampled views are
    // expressed relative to this level: descriptor geometry/base select the
    // view base mip, and array/cube views whose range is not the full image
    // mip ladder additionally carry the full-layer byte stride.
    uint32_t base_mip_level = 0;
    // Mip levels visible through this view (view-relative LODs 0..mip_levels-1
    // map to underlying mips base_mip_level..base_mip_level+mip_levels-1).
    uint32_t mip_levels = 1;
    // VK_EXT_image_view_min_lod VkImageViewMinLodCreateInfoEXT::minLod
    // (absolute mip index; 0.0 when the structure is absent).  Sampled
    // descriptors express the effective clamp relative to base_mip_level.
    float min_lod = 0.0f;
    // G6.6j: array subresource range selected by the view.
    uint32_t base_array_layer = 0;
    uint32_t layer_count = 1;
    // Subresource aspect mask selected at view creation (color/depth/stencil/
    // plane); input-attachment aspect validation and depth/stencil views use
    // this selection.
    VkImageAspectFlags aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    // True for an uncompressed view of a block-texel-view-compatible
    // compressed image (each view texel maps to one compressed block).
    bool block_texel_view = false;
    bool usage_override = false;
    // Vulkan 1.1 sampler Y'CbCr conversion attached to a multi-planar view.
    bool has_ycbcr = false;
    YcbcrConfig ycbcr{};
    // Single-plane view of a multi-planar image (PLANE_N aspect with the
    // compatible single-plane format); plane 0..2 in ycbcr_plane.
    bool ycbcr_plane_view = false;
    uint32_t ycbcr_plane = 0;
    // VK_EXT_image_sliced_view_of_3d: when a VkImageViewSlicedCreateInfoEXT
    // was chained to a 3D view, slice_offset/slice_count hold the resolved Z
    // slice range of the 3D image at base_mip_level.  Only STORAGE_IMAGE
    // descriptors use the range; sampled/other descriptors ignore it and
    // observe the full view volume.
    bool sliced = false;
    uint32_t slice_offset = 0;
    uint32_t slice_count = 0;
    // VK_EXT_astc_decode_mode selected intermediate ASTC decode format from
    // VkImageViewASTCDecodeModeEXT::decodeMode (VK_FORMAT_UNDEFINED when the
    // structure is absent).  RGBA16F keeps the default decode path,
    // R8G8B8A8_UNORM selects the LDR 8-bit precision path (already the bounded
    // decoder's output) and shared-exponent E5B9G9R9 is rejected loudly.
    VkFormat astc_decode_mode = VK_FORMAT_UNDEFINED;
};

enum RenderAttachmentRole : uint8_t {
    kAttColor = 1u << 0,
    kAttInput = 1u << 1,
    kAttResolve = 1u << 2,
    kAttDepth = 1u << 3,
    kAttDsResolve = 1u << 4,
    kAttPreserve = 1u << 5,
};

struct VkRenderPassAttachment {
    VkAttachmentDescription desc{};
    uint32_t roles = 0;
    uint32_t first_use = UINT32_MAX;  // UINT32_MAX = unused by every subpass
    uint32_t last_use = UINT32_MAX;
};

// Per-subpass VkSubpassDescriptionDepthStencilResolve state (render pass 2).
struct SubpassDsResolve {
    bool enabled = false;
    VkAttachmentReference attachment{};  // resolved target (may be UNUSED)
    uint32_t depth_mode = 0;             // ROP encoding 0..4
    uint32_t stencil_mode = 0;           // ROP encoding 0..4
};

struct VkRenderSubpassDesc {
    // Colour attachment references in subpass slot order.  Entries whose
    // attachment is VK_ATTACHMENT_UNUSED are retained so slot indices match
    // pColorAttachments, pipeline blend state and vkCmdClearAttachments.
    std::vector<VkAttachmentReference> colors;
    // Declared colour attachment reference count (equals colors.size()).
    uint32_t declared_color_count = 0;
    bool has_resolves = false;  // pResolveAttachments was non-null
    std::vector<VkAttachmentReference> resolves;
    // Input attachment references in InputAttachmentIndex order; UNUSED slots
    // are retained.
    std::vector<VkAttachmentReference> inputs;
    // Parallel to inputs: aspect mask of each input attachment selected by
    // VkRenderPassInputAttachmentAspectCreateInfo (or the full present aspect
    // mask of the attachment format when no explicit reference was given).
    std::vector<VkImageAspectFlags> input_aspects;
    std::vector<uint32_t> preserves;
    bool has_depth = false;
    VkAttachmentReference depth{};
    // Sample count of the subpass colour/depth attachments (1, 4 or 8).
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    SubpassDsResolve ds_resolve;
    // Core Vulkan 1.1 multiview view mask for this subpass (0 = multiview
    // disabled for the render pass).  Legacy VkRenderPassMultiviewCreateInfo
    // and VkSubpassDescription2::viewMask both populate this field.
    uint32_t view_mask = 0;
};

// An attachment referenced only as an input attachment (never as colour,
// depth/stencil or resolve).  Original attachment indices follow the canonical
// colour/depth/resolve attachments; the framebuffer exposes its view through
// FramebufferViewSet::all_views.
struct VkExtraInputAttachment {
    uint32_t index = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageLayout initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct VkRenderPass_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    // All attachments in declaration order (VkRenderPassCreateInfo order).
    std::vector<VkRenderPassAttachment> attachments;
    // G6.9.2: one entry per render-pass subpass (1..16).
    std::vector<VkRenderSubpassDesc> subpasses;
    // G6.9g.4: validated bounded subpass dependency chain in declaration
    // order, including VK_SUBPASS_EXTERNAL source/destination edges.
    std::vector<VkSubpassDependency> dependencies;
    // Core Vulkan 1.1 multiview: true when every subpass has a non-zero view
    // mask; all_view_mask is the union of the subpass masks.
    bool multiview = false;
    uint32_t all_view_mask = 0;
    bool has_color = false;
    bool has_depth = false;
    bool has_resolve = false;
    bool has_ds_resolve = false;
};

// Render-pass compatibility state captured by framebuffers and pipelines.
// A VkPipeline or VkFramebuffer may outlive the VkRenderPass handle used to
// create it, so these objects snapshot the compatibility-relevant fields
// instead of retaining a pointer that would dangle after vkDestroyRenderPass.
struct RenderPassCompatData {
    std::vector<VkRenderPassAttachment> attachments;
    std::vector<VkRenderSubpassDesc> subpasses;
};

inline RenderPassCompatData snapshot_render_pass_compat(
    const VkRenderPass_T* rp) {
    RenderPassCompatData out;
    if (!rp) return out;
    out.attachments = rp->attachments;
    out.subpasses = rp->subpasses;
    return out;
}

// Per-attachment requirement for framebuffer/imageless-framebuffer
// validation, parallel to VkRenderPass_T::attachments.
struct ExpectedAttachmentInfo {
    const char* role = "";
    uint32_t index = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageUsageFlags required_usage = 0;
    uint32_t min_layers = 1;
};

static bool attachment_used_by_subpass(const VkRenderSubpassDesc& sub,
                                       uint32_t att, uint32_t role) {
    if (role & kAttColor) {
        for (const VkAttachmentReference& r : sub.colors)
            if (r.attachment == att) return true;
    }
    if (role & kAttInput) {
        for (const VkAttachmentReference& r : sub.inputs)
            if (r.attachment == att) return true;
    }
    if (role & kAttResolve) {
        for (const VkAttachmentReference& r : sub.resolves)
            if (r.attachment == att) return true;
    }
    if ((role & kAttDepth) && sub.has_depth &&
        sub.depth.attachment == att)
        return true;
    if ((role & kAttDsResolve) && sub.ds_resolve.enabled &&
        sub.ds_resolve.attachment.attachment == att)
        return true;
    return false;
}

// Stored copy of one VkFramebufferAttachmentImageInfo for an imageless
// framebuffer.  The ICD's bounded image model supports a single view format
// (the image format) per attachment, so the view-format list is retained for
// validation but no mutable-format images are created.
struct AttachmentImageInfo {
    VkImageCreateFlags flags = 0;
    VkImageUsageFlags usage = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t layer_count = 0;
    std::vector<VkFormat> view_formats;
};

// Resolved render-pass attachment views.  Ordinary framebuffers derive this
// set at creation time; an imageless framebuffer resolves it from
// VkRenderPassAttachmentBeginInfo at vkCmdBeginRenderPass(2) and snapshots it
// on every command of that pass instance.
struct FramebufferViewSet {
    // Image views in render-pass attachment index order (all attachments).
    std::vector<VkImageView_T*> attachments;
    // Legacy role-specific aliases (kept for the bounded canonical paths).
    std::vector<VkImageView_T*> color_views;
    VkImageView_T* color_view = nullptr;  // alias of color_views[0]
    VkImageView_T* depth_view = nullptr;
    std::vector<VkImageView_T*> resolve_views;
    VkImageView_T* resolve_view = nullptr;  // alias of resolve_views[0]
    VkImageView_T* ds_resolve_view = nullptr;
    // Every attachment slot indexed by its original render-pass attachment
    // index (colour, depth/stencil, resolve and input-only attachments).
    std::vector<VkImageView_T*> all_views;
};

inline VkImageView_T* framebuffer_attachment_view(
    const FramebufferViewSet& views, uint32_t attachment) {
    if (attachment < views.all_views.size()) return views.all_views[attachment];
    if (attachment < views.color_views.size())
        return views.color_views[attachment];
    return nullptr;
}

struct VkFramebuffer_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkRenderPass_T* render_pass = nullptr;
    RenderPassCompatData render_pass_compat;
    std::vector<VkImageView_T*> attachments;  // render-pass attachment order
    std::vector<VkImageView_T*> color_views;
    VkImageView_T* color_view = nullptr;  // alias of color_views[0]
    VkImageView_T* depth_view = nullptr;
    std::vector<VkImageView_T*> resolve_views;
    VkImageView_T* resolve_view = nullptr;  // alias of resolve_views[0]
    VkImageView_T* ds_resolve_view = nullptr;  // optional depth/stencil resolve
    std::vector<VkImageView_T*> all_views;     // indexed by attachment index
    bool imageless = false;
    std::vector<AttachmentImageInfo> attachment_infos;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t layers = 1;
};

inline FramebufferViewSet framebuffer_view_set(const VkFramebuffer_T* fb) {
    FramebufferViewSet v;
    if (!fb) return v;
    v.attachments = fb->attachments;
    v.color_views = fb->color_views;
    v.color_view = fb->color_view;
    v.depth_view = fb->depth_view;
    v.resolve_views = fb->resolve_views;
    v.resolve_view = fb->resolve_view;
    v.ds_resolve_view = fb->ds_resolve_view;
    v.all_views = fb->all_views;
    return v;
}

struct VkSampler_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkFilter filter = VK_FILTER_NEAREST;  // legacy alias of min_filter
    VkFilter min_filter = VK_FILTER_NEAREST;
    VkFilter mag_filter = VK_FILTER_NEAREST;
    VkSamplerAddressMode address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSamplerAddressMode address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSamplerAddressMode address_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSamplerMipmapMode mipmap_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    VkBorderColor border_color = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    float min_lod = 0.0f;
    float max_lod = 0.0f;
    float mip_lod_bias = 0.0f;
    bool compare_enable = false;
    VkCompareOp compare_op = VK_COMPARE_OP_NEVER;
    uint32_t max_anisotropy = 1;
    VkSamplerReductionMode reduction_mode =
        VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
    // VK_EXT_non_seamless_cube_map sampler create flag.
    bool non_seamless_cube_map = false;
    // Vulkan 1.1 Y'CbCr conversion attached through VkSamplerYcbcrConversionInfo.
    bool has_ycbcr = false;
    YcbcrConfig ycbcr{};
};

// One resolved image-sampler descriptor binding.  The TEX unit only supports
// one sampled RGBA8 view at a time, so the binding stores the view/sampler
// pair (not a copy of the pixels).
struct AuroraImageDesc {
    VkImageView_T* view = nullptr;
    VkSampler_T* sampler = nullptr;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool valid = false;
    // Identity snapshots used to detect resources destroyed after the
    // descriptor write but before command execution (permitted when the
    // descriptor is not dynamically used).
    uint64_t view_id = 0;
    uint64_t image_id = 0;
    uint64_t sampler_id = 0;
};

struct VkBufferView_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkBuffer_T* buffer = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    // Effective view usage (uniform/storage texel subset, or buffer usage).
    VkBufferUsageFlags usage = 0;
    VkDeviceSize offset = 0;
    VkDeviceSize range = 0;
    uint32_t texel_bytes = 0;
    uint32_t texel_count = 0;
};

// One resolved texel-buffer descriptor binding (UNIFORM_TEXEL_BUFFER or
// STORAGE_TEXEL_BUFFER).  The view/source buffer are validated when the
// descriptor is written and again at dispatch/submit.
struct AuroraTexelDesc {
    VkBufferView_T* view = nullptr;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    bool valid = false;
    uint64_t view_id = 0;
    uint64_t buffer_id = 0;
};

// Record identity snapshots for live resource pointers without re-dereferencing
// an already snapshotted immutable sampler pointer.
inline void stamp_image_descriptor(AuroraImageDesc* d) {
    if (!d) return;
    if (d->view) {
        if (d->view_id == 0) d->view_id = d->view->h.object_id;
        if (d->image_id == 0 && d->view->image)
            d->image_id = d->view->image->h.object_id;
    }
    if (d->sampler && d->sampler_id == 0)
        d->sampler_id = d->sampler->h.object_id;
}

inline void stamp_texel_descriptor(AuroraTexelDesc* d) {
    if (!d) return;
    if (d->view) {
        if (d->view_id == 0) d->view_id = d->view->h.object_id;
        if (d->buffer_id == 0 && d->view->buffer)
            d->buffer_id = d->view->buffer->h.object_id;
    }
}

inline bool image_descriptor_resources_alive(const AuroraImageDesc& d) {
    if (d.view) {
        if (d.view_id == 0 || !object_id_is_live(d.view_id)) return false;
        if (d.image_id == 0 || !object_id_is_live(d.image_id)) return false;
    }
    if (d.sampler) {
        if (d.sampler_id == 0 || !object_id_is_live(d.sampler_id)) return false;
    }
    return true;
}

inline bool texel_descriptor_resources_alive(const AuroraTexelDesc& d) {
    if (!d.view) return true;
    if (d.view_id == 0 || !object_id_is_live(d.view_id)) return false;
    if (d.buffer_id == 0 || !object_id_is_live(d.buffer_id)) return false;
    return true;
}

// Command-buffer-owned descriptor storage for a push descriptor set.  The
// data is immutable once attached to a recorded command (copy-on-write on the
// next push) so subsequent pushes, re-records or descriptor-pool resets cannot
// mutate an earlier draw/dispatch snapshot.
struct PushedDescriptorSet {
    VkDescriptorSetLayout_T* layout = nullptr;
    std::map<uint64_t, AuroraBufferDesc> buffers;
    std::map<uint64_t, AuroraImageDesc> images;
    std::map<uint64_t, AuroraTexelDesc> texel_buffers;
    std::map<uint64_t, VkDescriptorType> active_descriptor_types;
};

struct VkShaderModule_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    std::vector<uint32_t> code;
};

struct VkSampler_T;

struct LayoutBinding {
    uint32_t binding = 0;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    uint32_t count = 1;
    VkShaderStageFlags stages = 0;
    VkDescriptorBindingFlags flags = 0;
    bool variable_count = false;
    // VK_EXT_mutable_descriptor_type: for a VK_DESCRIPTOR_TYPE_MUTABLE_EXT
    // binding, the explicit non-empty set of concrete descriptor types the
    // binding may hold (stored in layout-declaration order).  Empty for all
    // non-mutable bindings.
    std::vector<VkDescriptorType> mutable_types;
    // Non-empty when the layout binding declares immutable samplers
    // (descriptorCount valid VkSampler handles copied from pImmutableSamplers).
    // Only VK_DESCRIPTOR_TYPE_SAMPLER and COMBINED_IMAGE_SAMPLER can carry
    // immutable samplers.
    std::vector<VkSampler_T*> immutable_samplers;
    // Parallel identity snapshots for the immutable samplers so descriptor
    // lifetime checks never dereference a destroyed sampler host object.
    std::vector<uint64_t> immutable_sampler_ids;
};

struct VkDescriptorSetLayout_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkDescriptorSetLayoutCreateFlags flags = 0;
    std::vector<LayoutBinding> bindings;
    // Internal keep-alive references from pipeline layouts, descriptor sets
    // and command-buffer push snapshots.  Destroying the application handle
    // removes it from live_descriptor_set_layouts immediately (stale handles
    // reject) while dependent internal objects can still safely use the
    // binding table until they release their reference.
    uint32_t internal_refs = 0;
    bool destroyed = false;
};

struct VkPipelineLayout_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    // Vulkan allows destroying a pipeline layout while pipelines created from
    // it remain live.  Retain the object until every referencing pipeline is
    // destroyed so pipeline->layout never dangles.
    uint32_t pipeline_refs = 0;
    bool destroyed = false;
    std::vector<VkDescriptorSetLayout_T*> set_layouts;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> slot_offsets;
    // VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK bindings are not descriptor
    // slots; their bytes live in the constant-bank inline table at these
    // offsets (capacity in bytes = layout descriptorCount).
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> inline_offsets;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> inline_sizes;
    uint32_t push_size = 0;
    std::vector<VkPushConstantRange> push_ranges;
};

// One VK_DESCRIPTOR_TYPE_MUTABLE_EXT descriptor-pool capacity entry.  The
// effective supported type set (sorted, unique) is the VkMutableDescriptorType-
// ListEXT for this VkDescriptorPoolSize when one is provided in range, or the
// full set of mutable-capable types supported by this ICD when the pool size
// has no corresponding list entry.
struct MutablePoolEntry {
    std::vector<VkDescriptorType> types;
    uint32_t capacity = 0;
    uint32_t used = 0;
};

struct VkDescriptorPool_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    uint32_t max_sets = 0;
    VkDescriptorPoolCreateFlags flags = 0;
    std::vector<VkDescriptorSet_T*> sets;
    // Per-type descriptor capacity and in-use counts.  Duplicate
    // VkDescriptorPoolSize entries are summed.  For
    // VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK the count is bytes.
    std::map<VkDescriptorType, uint32_t> capacity;
    std::map<VkDescriptorType, uint32_t> used;
    // VK_DESCRIPTOR_TYPE_MUTABLE_EXT pool entries.  Partial-overlap validation
    // (VUID-VkDescriptorPoolCreateInfo-pPoolSizes-04787) guarantees that at
    // most one entry is compatible with any non-empty mutable layout list;
    // fully-overlapping identical entries are merged by summing capacity.
    std::vector<MutablePoolEntry> mutable_pool_entries;
    // Vulkan 1.3 inline uniform block pool capacity: total data bytes and
    // maximum number of inline uniform block bindings that can be allocated.
    uint32_t inline_byte_capacity = 0;
    uint32_t inline_binding_capacity = 0;
    uint32_t inline_bytes_used = 0;
    uint32_t inline_bindings_used = 0;
};

struct VkDescriptorSet_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkDescriptorPool_T* pool = nullptr;
    VkDescriptorSetLayout_T* layout = nullptr;
    // Buffer descriptor arrays: key = (binding << 32) | element.  A missing
    // entry is either unwritten or, when the layout declares
    // VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, deliberately unbound.
    std::map<uint64_t, AuroraBufferDesc> buffers;
    // Image/sampler descriptor arrays share the same (binding << 32 | element)
    // key.  A present entry with valid=false is an explicit null descriptor.
    std::map<uint64_t, AuroraImageDesc> images;
    // Texel-buffer descriptor arrays use the same key layout.
    std::map<uint64_t, AuroraTexelDesc> texel_buffers;
    // Inline uniform block descriptor data: binding -> layout descriptorCount
    // bytes (or the per-set variable-count capacity).  Initialized to zero;
    // slices are replaced by vkUpdateDescriptorSets writes/copies.
    std::map<uint32_t, std::vector<uint8_t>> inline_data;
    // Effective element count (or byte capacity for inline blocks) for a
    // variable-count binding (last binding).
    std::map<uint32_t, uint32_t> variable_counts;
    // Pool charge for this set's inline uniform block bindings.
    uint32_t inline_binding_count = 0;
    uint32_t inline_byte_size = 0;
    // Exact per-type descriptor pool charge recorded at allocation so free /
    // reset return the same counts even for variable-count bindings.
    std::map<VkDescriptorType, uint32_t> pool_usage;
    // VK_DESCRIPTOR_TYPE_MUTABLE_EXT pool charges keyed by index into
    // VkDescriptorPool_T::mutable_pool_entries.
    std::map<uint32_t, uint32_t> mutable_pool_usage;
    // Active concrete descriptor type of each mutable descriptor element,
    // keyed by (binding << 32) | element.  A missing entry means the mutable
    // descriptor is uninitialized (active descriptor type MUTABLE_EXT).
    std::map<uint64_t, VkDescriptorType> active_descriptor_types;
};

// One validated VkDescriptorUpdateTemplateEntry.  The layout binding
// definition is snapshotted at creation so a template remains self-contained
// and its entries can be revalidated against the destination set's effective
// (possibly variable-count) capacity at update time.
struct TemplateEntry {
    uint32_t dst_binding = 0;
    uint32_t dst_array_element = 0;
    uint32_t descriptor_count = 0;
    VkDescriptorType descriptor_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    size_t offset = 0;
    size_t stride = 0;
    size_t element_size = 0;
};

// Snapshot of one descriptor set layout's compatibility-relevant state,
// used by descriptor-set and pipeline-layout compatibility checks without
// dereferencing a possibly-destroyed descriptor set layout handle.
struct DescriptorLayoutSnapshot {
    VkDescriptorSetLayoutCreateFlags flags = 0;
    std::vector<LayoutBinding> bindings;
};

struct VkDescriptorUpdateTemplate_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkDescriptorUpdateTemplateType template_type =
        VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
    VkDescriptorSetLayoutCreateFlags layout_flags = 0;
    std::vector<TemplateEntry> entries;
    std::vector<LayoutBinding> layout_bindings;
    // PUSH_DESCRIPTORS_KHR templates retain the pipeline bind point and set
    // number plus a compatibility snapshot of the creating pipeline layout.
    VkPipelineBindPoint pipeline_bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
    uint32_t set = 0;
    std::vector<DescriptorLayoutSnapshot> pipeline_layout_sets;
};

// Compatibility + template raw-data decoding helpers (kept in a separate
// header so icd.cpp stays focused on entry-point plumbing).
#include "descriptor_template_helpers.hpp"

enum class PipelineKind : uint32_t { Compute = 1, Graphics = 2 };

struct GraphicsPipelineState {
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputAttributeDescription> attributes;
    // G6.10 per-instance step rate per binding (0 = per-vertex). Populated
    // from VkPipelineVertexInputDivisorStateCreateInfo{EXT,KHR}; bindings with
    // no description default to 0, and an INSTANCE-rate binding defaults to 1.
    std::map<uint32_t, uint32_t> divisors;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    bool primitive_restart = false;
    VkViewport viewport{};
    VkRect2D scissor{};
    // Core multiViewport state: 1..maxViewports viewports and matching
    // scissors. Slot 0 mirrors viewport/scissor for the single-viewport draw
    // path (viewport selection requires an unsupported shader viewport index
    // output, so primitives use viewport 0).
    std::vector<VkViewport> viewports;
    std::vector<VkRect2D> scissors;
    VkPolygonMode polygon_mode = VK_POLYGON_MODE_FILL;
    bool rasterizer_discard = false;
    VkCullModeFlags cull_mode = VK_CULL_MODE_NONE;
    VkFrontFace front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    // VK_EXT_provoking_vertex (and core default): true selects LAST_VERTEX,
    // false FIRST_VERTEX.  Each primitive's topology chooses its own
    // first/last vertex corner.
    bool provoking_last = false;
    // G6.11 wide lines: lineWidth is quantised to the advertised 1/16 grid.
    float line_width = 1.0f;
    uint32_t line_width_fixed = 65536u;
    // VK_KHR_line_rasterization / VK_EXT_line_rasterization static mode.
    // Only DEFAULT and RECTANGULAR are accepted (both use the bounded
    // host/RTL line coverage contract: width-1 diamond-exit and wide
    // butt-capped rectangles); stippling is rejected at pipeline creation.
    VkLineRasterizationModeKHR line_rasterization_mode =
        VK_LINE_RASTERIZATION_MODE_DEFAULT_KHR;
    // G6.9 per-attachment colour state (attachmentCount 1..4). The scalar
    // fields mirror entry 0 for legacy call sites.
    std::vector<VkColorComponentFlags> color_write_masks{0xF};
    // VK_EXT_color_write_enable static per-attachment enable state.
    // Dynamic VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT overrides this at draw.
    std::vector<bool> color_write_enables{true};
    std::vector<bool> blend_enables{false};
    std::vector<uint32_t> blend_modes{0};
    // Full per-attachment blend state retained for the host ROP generic
    // factor/op path (dual-source, constant factors, independent blending).
    // blend_modes mirrors the RTL-compatible subset that maps directly onto
    // the ROP v2 nine-mode encoding.
    std::vector<VkPipelineColorBlendAttachmentState> blend_attachments;
    std::vector<bool> blend_generic;
    bool logic_op_enable = false;
    VkLogicOp logic_op = VK_LOGIC_OP_CLEAR;
    // Dynamic blend constants (VK_DYNAMIC_STATE_BLEND_CONSTANTS) snapshot.
    float blend_constants[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    VkColorComponentFlags color_write_mask = 0xF;
    bool depth_test_enable = false;
    bool depth_write_enable = false;
    VkCompareOp depth_compare_op = VK_COMPARE_OP_ALWAYS;
    // G6.3b depth state.
    bool depth_bounds_enable = false;
    float depth_bounds_min = 0.0f;
    float depth_bounds_max = 1.0f;
    bool depth_clamp_enable = false;
    // Actual depthClampEnable state before apply_dynamic_state folds the
    // separate depth-clipping disable state into depth_clamp_enable.
    bool depth_clamp_requested = false;
    // VK_EXT_depth_clamp_control effective clamp mode/range (static or dynamic
    // snapshot); only USER_DEFINED changes the clamp range.
    VkDepthClampModeEXT depth_clamp_mode =
        VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT;
    VkDepthClampRangeEXT depth_clamp_range{0.0f, 1.0f};
    // VK_EXT_depth_clip_control static pipeline state
    // (VkPipelineViewportDepthClipControlCreateInfoEXT::negativeOneToOne):
    // clip-space z in [-w, w] and NDC z in [-1, 1] mapped to window [0, 1].
    bool negative_one_to_one = false;
    // VK_EXT_depth_clip_enable static state
    // (VkPipelineRasterizationDepthClipStateCreateInfoEXT::depthClipEnable).
    // When the structure is present it explicitly controls depth clipping
    // independently of depthClampEnable; otherwise clipping is disabled when
    // depthClampEnable is enabled, matching the core behaviour.
    bool depth_clip_state_present = false;
    bool depth_clip_enable = true;
    float depth_bias_constant = 0.0f;
    // depthBiasClamp is in depth-value units (0 disables the clamp); the raw
    // storage-unit clamp is computed from the attachment format in the ROP.
    float depth_bias_clamp = 0.0f;
    // Polygon depth-bias slope factor (m = max(|dz/dx|, |dz/dy|) in
    // framebuffer space). Applied per fragment with the constant term before
    // clamping; bounded to triangle topology (point/line reject non-zero).
    float depth_bias_slope = 0.0f;
    // VK_EXT_depth_bias_control representation and exact scaling.  Absent
    // VkDepthBiasRepresentationInfoEXT keeps the core FORMAT_EXT/false fields.
    VkDepthBiasRepresentationEXT depth_bias_representation =
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    bool depth_bias_exact = false;
    // G6.8 ROP v2 state. blend_mode uses the ROP encoding (0 none, 1
    // src-alpha, 2 additive, 3 min, 4 max, 5 subtract, 6 reverse-subtract,
    // 7 dst-alpha, 8 one-minus-src-alpha).
    bool blend_enable = false;
    uint32_t blend_mode = 0;
    bool stencil_test_enable = false;
    VkStencilOpState stencil{};
    // Fixed sample coverage mask (bit s = sample s enabled); 0xF for 4x.
    uint32_t sample_mask = 0xF;
    // G6.5 sample-rate shading: when enabled at 4x/8x the fragment shader
    // runs once per selected covered sample (fractional minSampleShading in
    // (0, 1], lowest N covered ids; Sample inputs force all samples).
    bool sample_shading = false;
    float min_sample_shading = 1.0f;
    // G6.5h: 4x/8x MSAA alpha-to-coverage / alpha-to-one (1x pipelines are
    // rejected at creation).
    bool alpha_to_coverage = false;
    bool alpha_to_one = false;
    // S6.5 bounded dynamic state: these fields are overridden from the
    // command buffer at draw-record time (see apply_dynamic_state).
    bool dyn_viewport = false;
    bool dyn_scissor = false;
    bool dyn_line_width = false;
    bool dyn_blend_constants = false;
    bool dyn_cull_mode = false;
    bool dyn_front_face = false;
    bool dyn_depth_test = false;
    bool dyn_depth_write = false;
    bool dyn_depth_compare = false;
    // Batch-15 residual dynamic state breadth (same record-time snapshot).
    bool dyn_stencil_test = false;
    bool dyn_stencil_ops = false;
    bool dyn_stencil_compare_mask = false;
    bool dyn_stencil_write_mask = false;
    bool dyn_stencil_reference = false;
    bool dyn_depth_bounds_test = false;
    bool dyn_depth_bounds = false;
    bool dyn_depth_bias_enable = false;
    bool dyn_depth_bias = false;
    bool dyn_topology = false;
    bool dyn_primitive_restart = false;
    bool dyn_vertex_stride = false;
    bool dyn_vertex_input = false;
    bool dyn_viewport_count = false;
    bool dyn_scissor_count = false;
    bool dyn_rasterizer_discard = false;
    bool dyn_depth_clamp = false;
    bool dyn_depth_clamp_range = false;
    bool dyn_polygon_mode = false;
    bool dyn_logic_op = false;
    bool dyn_logic_op_enable = false;
    bool dyn_provoking_vertex_mode = false;
    // EDS3 / color-write-enable dynamic states (bounded subset).
    bool dyn_sample_mask = false;
    bool dyn_alpha_to_coverage = false;
    bool dyn_alpha_to_one = false;
    bool dyn_color_blend_enable = false;
    bool dyn_color_blend_equation = false;
    bool dyn_color_write_mask = false;
    bool dyn_color_write_enable = false;
    bool dyn_depth_clip_enable = false;
    bool dyn_negative_one_to_one = false;
    // VK_EXT_discard_rectangles static pipeline state and v2 dynamic-state
    // declarations.  static_discard_rectangle_count is the count supplied in
    // VkPipelineDiscardRectangleStateCreateInfoEXT (0 when omitted); the
    // effective draw state is snapshotted into discard_rectangles_active /
    // discard_rectangle_mode / discard_rectangles by apply_dynamic_state.
    bool has_discard_rectangle_state = false;
    uint32_t static_discard_rectangle_count = 0;
    std::vector<VkRect2D> static_discard_rectangles;
    VkDiscardRectangleModeEXT static_discard_rectangle_mode =
        VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    bool dyn_discard_rectangles = false;
    bool dyn_discard_rectangle_enable = false;
    bool dyn_discard_rectangle_mode = false;
    bool discard_rectangles_active = false;
    VkDiscardRectangleModeEXT discard_rectangle_mode =
        VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    std::vector<VkRect2D> discard_rectangles;
    bool depth_bias_enable = false;
    VkSampleCountFlagBits rasterization_samples =
        VK_SAMPLE_COUNT_1_BIT;
    // P5: bounded core dynamic state (viewport, scissor, line width).  When a
    // state is dynamic the draw command captures the vkCmdSet* value; the
    // pipeline's static value is only validated/ignored.
    bool dynamic_viewport = false;
    bool dynamic_scissor = false;
    bool dynamic_line_width = false;
};

struct VkPipeline_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkPipelineLayout_T* layout = nullptr;
    aurora::Kernel kernel;  // code/smem template; constants filled at dispatch
    std::vector<aurora::BindingSlot> used_bindings;
    // Merged separate image+sampler TEX descriptor pairings (empty for
    // combined-image-sampler pipelines, preserving their encodings).
    std::vector<aurora::SampledImagePair> sampled_image_pairs;
    uint32_t local_size[3] = {1, 1, 1};
    // VK_EXT_subgroup_size_control metadata captured at pipeline creation.
    // required_subgroup_size is 0 when no required-size structure was
    // supplied; otherwise it is the validated wave32 size (32).  The stage
    // flag bits record the requested varying/full-subgroup contract.
    uint32_t required_subgroup_size = 0;
    bool allow_varying_subgroup_size = false;
    bool require_full_subgroups = false;
    // Compiled with DISPATCH_BASE base-group offsets in the kernel.
    bool dispatch_base = false;
    // VK_EXT_pipeline_protected_access binding restrictions captured at
    // pipeline creation.  Default pipelines remain usable in both protected
    // and unprotected command buffers.
    bool no_protected_access = false;
    bool protected_access_only = false;

    PipelineKind kind = PipelineKind::Compute;
    // Graphics pipelines (both stages are compiled to AISA kernels at
    // vkCreateGraphicsPipelines time; vkCmdDraw runs them through RefBackend
    // with the software rasterizer between them).
    VkRenderPass_T* render_pass = nullptr;
    RenderPassCompatData render_pass_compat;
    uint32_t subpass = 0;
    // Dynamic-rendering pipelines carry no render pass; the attachment formats
    // from VkPipelineRenderingCreateInfo are checked against the active
    // VkRenderingInfo at draw time.
    bool dynamic_rendering = false;
    std::vector<VkFormat> dynamic_color_formats;
    VkFormat dynamic_depth_format = VK_FORMAT_UNDEFINED;
    VkFormat dynamic_stencil_format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits dynamic_samples = VK_SAMPLE_COUNT_1_BIT;
    // VkPipelineRenderingCreateInfo::viewMask for dynamic-rendering pipelines.
    uint32_t dynamic_view_mask = 0;
    GraphicsPipelineState graphics;
    bool uses_dual_source = false;
    aurora::Kernel vertex_kernel;
    aurora::Kernel fragment_kernel;
    aurora::GraphicsInfo vertex_info;
    aurora::GraphicsInfo fragment_info;
    // VK_KHR_pipeline_executable_properties: entry point names and opt-in
    // capture flags retained from pipeline creation.  Compute pipelines keep
    // the entry point in kernel.name; graphics pipelines record both stage
    // entry points so executable properties can report truthful stage/entry
    // identities.
    std::string vertex_entry_point;
    std::string fragment_entry_point;
    bool capture_statistics = false;
    bool capture_internal_representations = false;
    // Vertex-only graphics pipelines (no fragment shader stage) are a bounded
    // Vulkan form: the vertex stage executes and pipeline-statistics counters
    // reflect input assembly/vertex work, but no fragment work or colour
    // writes occur.
    bool has_fragment = true;
};

struct VkPipelineCache_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    // Bounded pipeline cache: expose only a valid Vulkan cache header (32
    // bytes) so apps/CTS can query identity/size; no pipeline blobs are
    // serialized or replayed (pipelines always recompile honestly).
    std::vector<uint8_t> data;
};

struct VkCommandPool_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    uint32_t family = 0;
    VkCommandPoolCreateFlags flags = 0;
    std::vector<struct VkCommandBuffer_T*> buffers;
};

// Bounded image-to-image copy and blit regions captured at record time.
// They mirror the Vulkan 1.3 copy_commands2 structures without carrying
// caller-owned pNext chains.
struct ImageCopyRegion {
    VkImageSubresourceLayers src_subresource{};
    VkOffset3D src_offset{};
    VkImageSubresourceLayers dst_subresource{};
    VkOffset3D dst_offset{};
    VkExtent3D extent{};
};

struct ImageBlitRegion {
    VkImageSubresourceLayers src_subresource{};
    VkOffset3D src_offsets[2]{};
    VkImageSubresourceLayers dst_subresource{};
    VkOffset3D dst_offsets[2]{};
};

struct ImageResolveRegion {
    int32_t src_x = 0;
    int32_t src_y = 0;
    int32_t dst_x = 0;
    int32_t dst_y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t src_layer = 0;
    uint32_t dst_layer = 0;
};

// One resolved vkCmdClearAttachments operation, captured at record time
// against the active render-pass/dynamic-rendering attachment image.
struct AttachmentClearOp {
    VkImage_T* image = nullptr;
    VkImageAspectFlags aspect = 0;  // COLOR_BIT, DEPTH_BIT, STENCIL_BIT
    VkClearColorValue color{};
    VkClearDepthStencilValue depth_stencil{};
    VkRect2D rect{};
};
struct ClearAttachmentRecord {
    VkClearAttachment attachment{};
    std::vector<VkClearRect> rects;
};

// Canonical synchronization2 dependency information captured at record time.
// VkDependencyInfo and its barrier structs have no supported pNext chains in
// this bounded subset, so copying their scalar/handle fields is sufficient for
// vkCmdSetEvent2 / vkCmdWaitEvents2 matching and for truthful deferred
// execution of image layout transitions.
struct MemoryBarrierSnapshot {
    VkPipelineStageFlags2 src_stage = 0;
    VkAccessFlags2 src_access = 0;
    VkPipelineStageFlags2 dst_stage = 0;
    VkAccessFlags2 dst_access = 0;
};
struct BufferBarrierSnapshot {
    VkPipelineStageFlags2 src_stage = 0;
    VkAccessFlags2 src_access = 0;
    VkPipelineStageFlags2 dst_stage = 0;
    VkAccessFlags2 dst_access = 0;
    uint32_t src_qf = 0;
    uint32_t dst_qf = 0;
    uint64_t buffer = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
};
struct ImageBarrierSnapshot {
    VkPipelineStageFlags2 src_stage = 0;
    VkAccessFlags2 src_access = 0;
    VkPipelineStageFlags2 dst_stage = 0;
    VkAccessFlags2 dst_access = 0;
    uint32_t src_qf = 0;
    uint32_t dst_qf = 0;
    VkImageLayout old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout new_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint64_t image = 0;
    VkImageSubresourceRange range{};
};
struct DependencySnapshot {
    VkDependencyFlags flags = 0;
    std::vector<MemoryBarrierSnapshot> memory;
    std::vector<BufferBarrierSnapshot> buffers;
    std::vector<ImageBarrierSnapshot> images;
};

enum class EventSignalSource : uint8_t {
    None,
    Host,
    LegacyCommand,
    Sync2Command,
};

struct Cmd {
    enum class Kind {
        Dispatch,
        CopyBuffer,
        FillBuffer,
        UpdateBuffer,
        Barrier,
        ClearColorImage,
        ClearDepthStencilImage,
        ClearAttachment,
        CopyImageToBuffer,
        CopyBufferToImage,
        CopyImage,
        BlitImage,
        ResolveImage,
        BeginRenderPass,
        EndRenderPass,
        BeginRendering,
        EndRendering,
        ClearAttachments,
        Draw,
        WriteTimestamp,
        ResetQueryPool,
        BeginQuery,
        EndQuery,
        CopyQueryPoolResults,
        BeginConditionalRendering,
        EndConditionalRendering,
        SetEvent,
        ResetEvent,
        WaitEvents,
        ExecuteCommands,
        NextSubpass,
    } kind = Kind::Dispatch;

    // Dispatch snapshot (push constants are captured at record time, matching
    // Vulkan; descriptor sets are dereferenced at submit time).
    VkPipeline_T* pipeline = nullptr;
    // S6.5 dynamic-state snapshot for a graphics draw (taken at record time).
    GraphicsPipelineState graphics;
    bool has_graphics_snapshot = false;
    std::vector<BoundDescriptorSet> sets;
    uint8_t push[kMaxPushConstantBytes] = {0};
    uint32_t gx = 1, gy = 1, gz = 1;
    // Vulkan 1.1 vkCmdDispatchBase base group (zero for vkCmdDispatch and
    // vkCmdDispatchIndirect).
    uint32_t bgx = 0, bgy = 0, bgz = 0;

    // Copy/fill/update.
    VkBuffer_T* src = nullptr;
    VkBuffer_T* dst = nullptr;
    uint64_t src_offset = 0;
    uint64_t dst_offset = 0;
    uint64_t size = 0;
    uint32_t fill = 0;
    uint64_t update_offset = 0;
    std::vector<uint8_t> update_data;

    std::vector<AttachmentClearOp> attachment_clears;

    // Images.
    VkImage_T* image = nullptr;
    // Deferred image layout transitions applied when the command executes,
    // not when it is recorded.  A later command in the same command buffer
    // must not change the layout observed by an earlier dispatch/draw/copy.
    VkImageLayout image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout copy_src_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout copy_dst_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    struct ImageLayoutTransition {
        VkImage_T* image = nullptr;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };
    std::vector<ImageLayoutTransition> image_layout_transitions;
    VkClearColorValue clear_color{};
    // Array layer/mip level selected by a vkCmdClearColorImage/
    // ClearDepthStencilImage range (one Cmd per cleared mip/layer pair).
    uint32_t clear_layer = 0;
    uint32_t clear_mip = 0;
    bool clear_depth = true;
    bool clear_stencil = false;
    VkBuffer_T* image_buffer = nullptr;
    std::vector<VkBufferImageCopy> regions;
    std::vector<ImageCopyRegion> image_copy_regions;
    std::vector<ImageBlitRegion> blit_regions;
    VkImage_T* copy_src_image = nullptr;
    VkImage_T* copy_dst_image = nullptr;
    VkFilter blit_filter = VK_FILTER_NEAREST;
    VkImage_T* resolve_src = nullptr;
    VkImage_T* resolve_dst = nullptr;
    // G6.9g.4 partial colour resolve regions (source/destination pixel rects).
    std::vector<ImageResolveRegion> resolve_regions;

    // Render pass / dynamic rendering / draw.
    VkRenderPass_T* render_pass = nullptr;
    VkFramebuffer_T* framebuffer = nullptr;
    // Resolved render-pass attachment views for this command.  Ordinary
    // framebuffers mirror their immutable view set; imageless framebuffers
    // snapshot the views supplied by VkRenderPassAttachmentBeginInfo so the
    // same framebuffer can be reused with different views.
    FramebufferViewSet fb_views;
    bool has_fb_views = false;
    // Dynamic rendering (VkRenderingInfo): the attachments replace the
    // render-pass/framebuffer pair and are validated against the same backend
    // subset.  has_depth also covers a pipeline-created depth attachment.
    bool dynamic_rendering = false;
    // VkRenderingInfo::flags captured for dynamic-rendering ExecuteCommands
    // execution-time secondary inheritance validation.
    VkRenderingFlags rendering_flags = 0;
    bool render_pass_drew = false;  // any draw executed in the active pass
    // G6.9.2: subpass this draw/transition belongs to within render_pass.
    uint32_t subpass = 0;
    uint32_t next_subpass = 0;
    // Dynamic-rendering viewMask/layerCount captured at record time; for
    // render-pass draws the subpass view mask is resolved from render_pass.
    uint32_t view_mask = 0;
    uint32_t layer_count = 1;
    // Per-view launch state assigned by execute_draw's multiview broadcast
    // loop (0 when multiview is disabled).
    uint32_t view_index = 0;
    std::vector<VkImageView_T*> color_views;  // 1..4 colour attachment views
    std::vector<VkImageLayout> color_layouts;  // requested attachment layouts
    std::vector<VkImageView_T*> color_resolve_views;  // optional 1x resolves
    std::vector<VkImageLayout> color_resolve_layouts;
    VkImageView_T* depth_view = nullptr;
    bool has_depth = false;
    VkImageLayout depth_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkImageView_T* stencil_view = nullptr;
    bool has_stencil = false;
    VkImageLayout stencil_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    std::vector<VkFormat> color_formats;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    std::vector<VkAttachmentLoadOp> color_load_ops;
    VkAttachmentLoadOp depth_load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
    VkAttachmentLoadOp stencil_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    std::vector<VkAttachmentStoreOp> color_store_ops;
    VkAttachmentStoreOp depth_store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    VkAttachmentStoreOp stencil_store_op =
        VK_ATTACHMENT_STORE_OP_DONT_CARE;
    VkClearValue clear_value{};
    VkClearValue depth_clear{};  // clear value for the depth attachment
    VkClearValue stencil_clear{};  // clear value for the stencil attachment
    // vkCmdClearDepthStencilImage aspect mask (DEPTH/STENCIL bits present in
    // the image format); controls which stored aspects are overwritten.
    VkImageAspectFlags clear_aspects = 0;
    // Dynamic-rendering depth/stencil resolve attachments
    // (VkRenderingAttachmentInfo resolveMode/resolveImageView/
    // resolveImageLayout on pDepthAttachment and pStencilAttachment).
    VkImageView_T* depth_resolve_view = nullptr;
    VkImageLayout depth_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t depth_resolve_mode = 0;
    VkImageView_T* stencil_resolve_view = nullptr;
    VkImageLayout stencil_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t stencil_resolve_mode = 0;
    // G6.9: all colour clear values in attachment order (clear_value is [0]).
    std::vector<VkClearValue> clear_values;
    std::map<uint32_t, std::pair<VkBuffer_T*, VkDeviceSize>> vertex_buffers;
    // VK_KHR_maintenance5 vertex-binding sizes captured from
    // vkCmdBindVertexBuffers2::pSizes; entries with no size keep the legacy
    // buffer-size bound check.
    std::map<uint32_t, VkDeviceSize> vertex_buffer_sizes;
    uint32_t vertex_count = 0;
    uint32_t first_vertex = 0;
    // G6.9g.4/P1 captured effective viewport/scissor state and optional
    // render area clip (partial render area) at record time.
    bool has_render_area = false;
    VkRect2D render_area{};
    VkViewport viewport{};
    VkRect2D scissor{};
    // Effective multiViewport arrays (1..16 slots) snapshotted per draw.
    // Slot 0 mirrors viewport/scissor; primitive selection uses the
    // provoking vertex's BuiltIn ViewportIndex when the vertex shader writes
    // it, otherwise slot 0.
    std::vector<VkViewport> viewports;
    std::vector<VkRect2D> scissors;
    float line_width = 1.0f;
    uint32_t line_width_fixed = 65536u;
    // G6.10 instancing: the draw covers instance indices
    // [first_instance, first_instance + instance_count). A zero count is a
    // recorded no-op and is never submitted to the backend.
    uint32_t instance_count = 1;
    uint32_t first_instance = 0;
    // Zero-based draw index for gl_DrawIndex: zero for direct draws, the
    // command index within an indirect or multi-draw call otherwise.
    uint32_t draw_index = 0;

    // G6.1b indexed draw state captured at record time.
    bool indexed = false;
    VkBuffer_T* index_buffer = nullptr;
    bool null_index_buffer = false;
    VkDeviceSize index_offset = 0;
    VkDeviceSize index_size = 0;
    VkIndexType index_type = VK_INDEX_TYPE_UINT16;
    uint32_t index_count = 0;
    uint32_t first_index = 0;
    int32_t vertex_offset = 0;

    // Indirect draw/dispatch.  The argument block is read from the UMA memory
    // image at submit time, matching Vulkan execution-time semantics, and the
    // resulting counts feed the direct draw/dispatch path unchanged.
    bool indirect = false;
    bool indirect_count = false;  // draw count comes from a device buffer
    VkBuffer_T* indirect_buffer = nullptr;
    uint64_t indirect_offset = 0;
    uint32_t indirect_stride = 0;
    uint32_t indirect_draw_count = 0;  // drawCount, or maxDrawCount
    VkBuffer_T* indirect_count_buffer = nullptr;
    uint64_t indirect_count_offset = 0;

    // Query commands.  A pool result is a u64 at base + query * 8.
    VkQueryPool_T* query_pool = nullptr;
    uint32_t query_index = 0;
    uint32_t query_count = 0;
    VkQueryControlFlags query_flags = 0;
    VkPipelineStageFlags2 timestamp_stage = 0;
    // G6.9c: vkCmdCopyQueryPoolResults destination.
    VkBuffer_T* query_dst = nullptr;
    uint64_t query_dst_offset = 0;
    uint64_t query_stride = 0;
    VkQueryResultFlags query_result_flags = 0;
    // G6.9c conditional rendering predicate snapshot.
    VkBuffer_T* cond_buffer = nullptr;
    uint64_t cond_offset = 0;
    bool cond_inverted = false;
    // Event commands recorded in the command buffer.
    VkEvent_T* event = nullptr;
    bool event_sync2 = false;
    VkPipelineStageFlags event_stage_mask = 0;
    DependencySnapshot event_dependency;
    bool wait_sync2 = false;
    std::vector<VkEvent_T*> wait_events;
    std::vector<DependencySnapshot> wait_dependencies;
    VkPipelineStageFlags wait_legacy_src_stage = 0;
    VkPipelineStageFlags wait_legacy_dst_stage = 0;
    // vkCmdClearAttachments operands (broadcast across the active subpass or
    // dynamic-rendering view mask at execution time).
    std::vector<ClearAttachmentRecord> clear_attachments;
    // G6.9g render-pass secondary command buffers executed in order.
    std::vector<VkCommandBuffer_T*> secondary_cmds;
    // Execution of a non-rendering (sync-only) secondary outside any render
    // pass or dynamic rendering (event set/reset/wait and barriers).
    bool non_rendering_execute = false;
};

// Bounded concurrent query support: one active query per query type
// (occlusion or pipeline statistics) is tracked per recording command buffer.
// Timestamp queries are written independently and are not "active" queries.
struct ActiveQueryRecord {
    VkQueryPool_T* pool = nullptr;
    uint32_t index = 0;
    uint32_t query_count = 1;
    VkQueryControlFlags flags = 0;
    int scope = 0;
};

// Per-pipeline-bind-point push descriptor state.  VK_KHR_push_descriptor
// keeps a separate push bank per pipeline bind point; set_layout identifies
// the unique push-descriptor layout in the pipeline layout so a push using a
// different descriptor set layout poisons all previous push descriptors.
struct PushDescriptorBank {
    bool active = false;
    VkPipelineLayout_T* pipeline_layout = nullptr;
    uint32_t set = 0;
    VkDescriptorSetLayout_T* set_layout = nullptr;
    std::shared_ptr<const PushedDescriptorSet> data;
};

struct VkCommandBuffer_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkCommandPool_T* pool = nullptr;
    bool recording = false;
    bool executable = false;
    // Vulkan 1.1 protected command buffer (allocated from a pool created with
    // VK_COMMAND_POOL_CREATE_PROTECTED_BIT).
    bool protected_cmdbuf = false;
    // G6.9g: secondary command buffers inherit the render pass and (optional)
    // framebuffer from VkCommandBufferInheritanceInfo and may only record
    // graphics-state binds plus draws for that render pass's single subpass.
    bool is_secondary = false;
    VkRenderPass_T* inherited_render_pass = nullptr;
    uint32_t inherited_subpass = 0;
    VkFramebuffer_T* inherited_framebuffer = nullptr;
    // G6.9g.3: dynamic-rendering secondary inheritance from
    // VkCommandBufferInheritanceRenderingInfo.  The flags are the inherited
    // VkRenderingInfo flags with the contents bit excluded.
    bool inherited_dynamic_rendering = false;
    // Non-rendering secondary: renderPass == VK_NULL_HANDLE, no
    // VkCommandBufferInheritanceRenderingInfo and no RENDER_PASS_CONTINUE
    // usage.  Bounded to synchronization commands, query commands and compute
    // dispatch (with its recorded pipeline/descriptor/push-constant state)
    // executed outside a render pass.
    bool inherited_non_rendering = false;
    VkRenderingFlags inherited_rendering_flags = 0;
    std::vector<VkFormat> inherited_color_formats;
    VkFormat inherited_depth_format = VK_FORMAT_UNDEFINED;
    VkFormat inherited_stencil_format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits inherited_samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t inherited_view_mask = 0;
    // P1: bounded command-buffer inheritance of occlusion query and
    // conditional rendering state (validated against the active primary
    // context when vkCmdExecuteCommands executes).
    bool inherited_occlusion_query = false;
    VkQueryControlFlags inherited_query_flags = 0;
    VkQueryPipelineStatisticFlags inherited_pipeline_statistics = 0;
    bool inherited_conditional_rendering = false;
    bool secondary_drew = false;
    // Graphics and compute pipeline bindings are independent state in Vulkan.
    VkPipeline_T* graphics_pipeline = nullptr;
    VkPipeline_T* compute_pipeline = nullptr;
    std::vector<BoundDescriptorSet> bound_sets;
    PushDescriptorBank push_graphics;
    PushDescriptorBank push_compute;
    uint8_t push[kMaxPushConstantBytes] = {0};
    std::map<uint32_t, std::pair<VkBuffer_T*, VkDeviceSize>> vertex_buffers;
    std::map<uint32_t, VkDeviceSize> vertex_buffer_sizes;
    VkBuffer_T* index_buffer = nullptr;
    bool null_index_buffer = false;
    VkDeviceSize index_offset = 0;
    VkDeviceSize index_size = 0;
    VkIndexType index_type = VK_INDEX_TYPE_UINT16;
    bool active_render_area_valid = false;
    VkRect2D active_render_area{};
    VkRenderPass_T* active_render_pass = nullptr;
    VkFramebuffer_T* active_framebuffer = nullptr;
    // Resolved attachment views for the active render-pass instance.  For
    // imageless framebuffers these come from VkRenderPassAttachmentBeginInfo
    // and are snapshotted onto every recorded command in the pass.
    FramebufferViewSet active_fb_views;
    bool active_fb_views_valid = false;
    uint32_t active_subpass = 0;
    bool active_render_pass_drew = false;
    // Active render-pass/dynamic-rendering contents mode: secondary command
    // buffers are allowed when active_secondary_contents is true; inline
    // draws are allowed unless active_inline_allowed is false (secondary-only
    // contents).
    bool active_secondary_contents = false;
    bool active_inline_allowed = true;
    bool active_dynamic_rendering = false;
    VkRenderingFlags active_rendering_flags = 0;
    // Dynamic-rendering multiview state (VkRenderingInfo::viewMask/layerCount).
    uint32_t active_view_mask = 0;
    uint32_t active_layer_count = 1;
    // P5: dynamic viewport/scissor/line-width values and whether each was
    // explicitly set since recording began.
    VkViewport active_viewport{};
    VkRect2D active_scissor{};
    bool has_dynamic_viewport = false;
    bool has_dynamic_scissor = false;
    float active_line_width = 1.0f;
    uint32_t active_line_width_fixed = 65536u;
    bool has_dynamic_line_width = false;
    std::vector<VkImageView_T*> active_color_views;
    std::vector<VkFormat> active_color_formats;
    std::vector<VkImageLayout> active_color_layouts;
    std::vector<VkImageView_T*> active_color_resolve_views;
    std::vector<VkImageLayout> active_color_resolve_layouts;
    VkImageView_T* active_depth_view = nullptr;
    bool active_has_depth = false;
    VkImageLayout active_depth_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkImageView_T* active_stencil_view = nullptr;
    bool active_has_stencil = false;
    VkImageLayout active_stencil_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkFormat active_depth_format = VK_FORMAT_UNDEFINED;
    VkClearValue active_clear{};
    VkClearValue active_depth_clear{};
    VkImageView_T* active_depth_resolve_view = nullptr;
    VkImageLayout active_depth_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t active_depth_resolve_mode = 0;
    VkImageView_T* active_stencil_resolve_view = nullptr;
    VkImageLayout active_stencil_resolve_layout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    uint32_t active_stencil_resolve_mode = 0;
    // G6.9b/concurrent queries: one active occlusion query and one active
    // pipeline-statistics query may be recorded simultaneously (Vulkan permits
    // concurrent queries of distinct types; the bounded hardware path has one
    // occlusion counter destination and one PipelineStats destination). Each
    // slot records the render-pass/dynamic-rendering scope the query was
    // begun in (0 outside, 1 render pass subpass, 2 dynamic rendering). A
    // query begun outside (0) may span complete render-pass/dynamic-rendering
    // instances; one begun inside (1/2) must end in that same scope.
    ActiveQueryRecord active_queries[2];
    // G6.9c: conditional rendering must be ended before render-pass or
    // command-buffer boundaries and cannot be nested.
    bool active_conditional = false;
    // S6.5 bounded dynamic state (Vulkan 1.0 viewport/scissor/line-width plus
    // Vulkan 1.3 cull/front-face/depth-test/write/compare).
    bool dyn_has_viewport = false;
    VkViewport dyn_viewport{};
    bool dyn_has_scissor = false;
    VkRect2D dyn_scissor{};
    // Multi-viewport/scissor arrays with per-slot set tracking. The legacy
    // single-slot fields above mirror slot 0.
    std::vector<VkViewport> dyn_viewports;
    std::vector<bool> dyn_viewport_set;
    std::vector<VkRect2D> dyn_scissors;
    std::vector<bool> dyn_scissor_set;
    bool dyn_has_rasterizer_discard = false;
    bool dyn_rasterizer_discard = false;
    bool dyn_has_depth_clamp = false;
    bool dyn_depth_clamp = false;
    bool dyn_has_depth_clamp_range = false;
    VkDepthClampModeEXT dyn_depth_clamp_mode =
        VK_DEPTH_CLAMP_MODE_VIEWPORT_RANGE_EXT;
    VkDepthClampRangeEXT dyn_depth_clamp_range{0.0f, 1.0f};
    bool dyn_has_depth_clip_enable = false;
    bool dyn_depth_clip_enable = false;
    bool dyn_has_depth_clip_negative_one_to_one = false;
    bool dyn_depth_clip_negative_one_to_one = false;
    bool dyn_has_polygon_mode = false;
    VkPolygonMode dyn_polygon_mode = VK_POLYGON_MODE_FILL;
    bool dyn_has_logic_op = false;
    VkLogicOp dyn_logic_op = VK_LOGIC_OP_CLEAR;
    bool dyn_has_logic_op_enable = false;
    bool dyn_logic_op_enable = false;
    bool dyn_has_provoking_vertex_mode = false;
    VkProvokingVertexModeEXT dyn_provoking_vertex_mode =
        VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
    // VK_EXT_extended_dynamic_state3 / VK_EXT_color_write_enable state.
    // Per-attachment arrays carry an explicit set flag so a missing attachment
    // update is rejected loudly at draw time instead of silently reusing
    // stale or static state.
    bool dyn_has_sample_mask = false;
    VkSampleCountFlagBits dyn_sample_mask_samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t dyn_sample_mask = 0;
    bool dyn_has_alpha_to_coverage = false;
    bool dyn_alpha_to_coverage = false;
    bool dyn_has_alpha_to_one = false;
    bool dyn_alpha_to_one = false;
    bool dyn_has_color_blend_enable = false;
    bool dyn_color_blend_enables[4] = {false, false, false, false};
    bool dyn_color_blend_enable_set[4] = {false, false, false, false};
    bool dyn_has_color_blend_equation = false;
    VkColorBlendEquationEXT dyn_color_blend_equations[4] = {};
    bool dyn_color_blend_equation_set[4] = {false, false, false, false};
    bool dyn_has_color_write_mask = false;
    VkColorComponentFlags dyn_color_write_masks[4] = {0, 0, 0, 0};
    bool dyn_color_write_mask_set[4] = {false, false, false, false};
    bool dyn_has_color_write_enable = false;
    bool dyn_color_write_enables[4] = {false, false, false, false};
    bool dyn_color_write_enable_set[4] = {false, false, false, false};
    bool dyn_has_line_width = false;
    uint32_t dyn_line_width_fixed = 65536u;
    // VK_KHR_line_rasterization / VK_EXT_line_rasterization state recorded by
    // vkCmdSetLineStippleKHR/EXT.  Stippled line features are not implemented,
    // so the state is validated and stored but never observable at draw time.
    bool dyn_has_line_stipple = false;
    uint32_t dyn_line_stipple_factor = 1;
    uint16_t dyn_line_stipple_pattern = 0;
    bool dyn_has_blend_constants = false;
    float dyn_blend_constants[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool dyn_has_cull_mode = false;
    VkCullModeFlags dyn_cull_mode = VK_CULL_MODE_NONE;
    bool dyn_has_front_face = false;
    VkFrontFace dyn_front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    bool dyn_has_depth_test = false;
    bool dyn_depth_test = false;
    bool dyn_has_depth_write = false;
    bool dyn_depth_write = false;
    bool dyn_has_depth_compare = false;
    VkCompareOp dyn_depth_compare = VK_COMPARE_OP_ALWAYS;
    bool dyn_has_stencil_test = false;
    bool dyn_stencil_test = false;
    bool dyn_has_stencil_ops = false;
    VkStencilOp dyn_stencil_fail = VK_STENCIL_OP_KEEP;
    VkStencilOp dyn_stencil_pass = VK_STENCIL_OP_KEEP;
    VkStencilOp dyn_stencil_depth_fail = VK_STENCIL_OP_KEEP;
    VkCompareOp dyn_stencil_compare = VK_COMPARE_OP_ALWAYS;
    bool dyn_has_stencil_compare_mask_front = false;
    bool dyn_has_stencil_compare_mask_back = false;
    uint32_t dyn_stencil_compare_mask_front = 0xFF;
    uint32_t dyn_stencil_compare_mask_back = 0xFF;
    bool dyn_has_stencil_write_mask_front = false;
    bool dyn_has_stencil_write_mask_back = false;
    uint32_t dyn_stencil_write_mask_front = 0xFF;
    uint32_t dyn_stencil_write_mask_back = 0xFF;
    bool dyn_has_stencil_reference_front = false;
    bool dyn_has_stencil_reference_back = false;
    uint32_t dyn_stencil_reference_front = 0;
    uint32_t dyn_stencil_reference_back = 0;
    bool dyn_has_depth_bounds_test = false;
    bool dyn_depth_bounds_test = false;
    bool dyn_has_depth_bounds = false;
    float dyn_depth_bounds_min = 0.0f;
    float dyn_depth_bounds_max = 1.0f;
    bool dyn_has_depth_bias_enable = false;
    bool dyn_depth_bias_enable = false;
    bool dyn_has_depth_bias = false;
    float dyn_depth_bias_constant = 0.0f;
    float dyn_depth_bias_clamp = 0.0f;
    float dyn_depth_bias_slope = 0.0f;
    // vkCmdSetDepthBias/vkCmdSetDepthBias2EXT snapshot the representation too.
    VkDepthBiasRepresentationEXT dyn_depth_bias_representation =
        VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    bool dyn_depth_bias_exact = false;
    bool dyn_has_topology = false;
    VkPrimitiveTopology dyn_topology =
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    bool dyn_has_primitive_restart = false;
    bool dyn_primitive_restart = false;
    bool dyn_has_vertex_strides = false;
    std::map<uint32_t, uint32_t> dyn_vertex_strides;
    // VK_EXT_vertex_input_dynamic_state: the latest vkCmdSetVertexInputEXT
    // snapshot.  The per-binding divisor map preserves the same default/rate
    // semantics as static pipeline vertex input state.
    bool dyn_has_vertex_input = false;
    std::vector<VkVertexInputBindingDescription> dyn_vertex_bindings;
    std::vector<VkVertexInputAttributeDescription> dyn_vertex_attributes;
    std::map<uint32_t, uint32_t> dyn_vertex_divisors;
    bool dyn_has_viewport_count = false;
    VkViewport dyn_viewport_count{};
    uint32_t dyn_viewport_count_value = 0;
    bool dyn_has_scissor_count = false;
    VkRect2D dyn_scissor_count{};
    uint32_t dyn_scissor_count_value = 0;
    // VK_EXT_discard_rectangles per-command-buffer dynamic slots.  Each
    // vkCmdSetDiscardRectangleEXT call replaces the indexed rectangle(s) and
    // marks the slots set; reset clears slots and flags.
    std::vector<VkRect2D> dyn_discard_rectangles;
    std::vector<bool> dyn_discard_rectangle_set;
    bool dyn_has_discard_rectangle_enable = false;
    VkBool32 dyn_discard_rectangle_enable = VK_FALSE;
    bool dyn_has_discard_rectangle_mode = false;
    VkDiscardRectangleModeEXT dyn_discard_rectangle_mode =
        VK_DISCARD_RECTANGLE_MODE_INCLUSIVE_EXT;
    // Vulkan 1.1/1.3 bounded command state stored on the recording buffer.
    uint32_t initial_device_mask = 1;
    uint32_t active_device_mask = 1;
    uint32_t active_render_pass_device_mask = 1;
    bool active_rasterizer_discard = false;
    bool has_rasterizer_discard = false;
    std::vector<Cmd> cmds;
};

struct VkFence_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    bool signaled = false;
    // Number of queued submissions whose completion signals this fence.
    uint32_t pending_jobs = 0;
    // External synchronization payload (bounded OPAQUE_FD support).  A fence
    // only allocates an eventfd when it is exported or imported; plain fences
    // keep using the boolean above.
    std::mutex mutex;
    int fd = -1;
    bool exportable_opaque = false;
    bool imported = false;
    bool temporary = false;
    // Permanent payload saved across a temporary import and restored by
    // vkResetFences (reference transference OPAQUE_FD).
    bool saved_valid = false;
    bool saved_signaled = false;
    int saved_fd = -1;
    bool saved_exportable_opaque = false;
    bool saved_imported = false;
    // A queue submission waiting on a future legacy vkCmdWaitEvents event
    // defers this fence's signal until the host/device sets that event.
    bool pending_queue_completion = false;
};

struct VkSemaphore_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkSemaphoreType type = VK_SEMAPHORE_TYPE_BINARY;
    uint64_t value = 0;
    bool binary_signaled = false;
    std::mutex mutex;
    std::condition_variable cv;
    // External synchronization payload (bounded OPAQUE_FD support).  Binary
    // semaphores use eventfd readability as the signaled bit; timeline
    // semaphores encode their 64-bit value in the eventfd counter.
    int fd = -1;
    bool exportable_opaque = false;
    bool imported = false;
    bool temporary = false;
    // Temporary semaphore imports restore the permanent payload after the
    // next queue wait.
    bool saved_valid = false;
    int saved_fd = -1;
    VkSemaphoreType saved_type = VK_SEMAPHORE_TYPE_BINARY;
    uint64_t saved_value = 0;
    bool saved_binary_signaled = false;
    bool saved_exportable_opaque = false;
    bool saved_imported = false;
};

struct VkEvent_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    bool signaled = false;
    bool device_only = false;
    // Truthful event-provenance tracking for vkCmdWaitEvents/WaitEvents2.
    EventSignalSource signal_source = EventSignalSource::None;
    VkPipelineStageFlags legacy_stage_mask = 0;
    DependencySnapshot sync2_dependency;
};

// Core pipeline-statistics counter bit indices (VK_QUERY_PIPELINE_STATISTIC_*).
// Each pool slot stores popcount(pipelineStatistics) packed u64 counters in
// ascending bit order, matching the Vulkan result layout.
constexpr uint32_t kPipelineStatisticCount = 11;
constexpr uint32_t kPipelineStatisticAllMask =
    (1u << kPipelineStatisticCount) - 1u;
constexpr uint32_t kStatInputAssemblyVertices = 0;
constexpr uint32_t kStatInputAssemblyPrimitives = 1;
constexpr uint32_t kStatVertexShaderInvocations = 2;
constexpr uint32_t kStatGeometryShaderInvocations = 3;
constexpr uint32_t kStatGeometryShaderPrimitives = 4;
constexpr uint32_t kStatClippingInvocations = 5;
constexpr uint32_t kStatClippingPrimitives = 6;
constexpr uint32_t kStatFragmentShaderInvocations = 7;
constexpr uint32_t kStatTessControlPatches = 8;
constexpr uint32_t kStatTessEvaluationInvocations = 9;
constexpr uint32_t kStatComputeShaderInvocations = 10;

inline uint32_t pipeline_statistic_words(VkQueryPipelineStatisticFlags flags) {
    uint32_t n = 0;
    for (uint32_t b = 0; b < kPipelineStatisticCount; ++b)
        if (flags & (1u << b)) ++n;
    return n ? n : 1u;
}

// A query pool is a device-memory array of packed u64 result slots. Timestamp
// and occlusion pools use one slot per query; pipeline-statistics pools use
// popcount(pipelineStatistics) packed slots per query. Timestamp pools use the
// RTL CP TIMESTAMP command on the simulator and the host steady clock on the
// reference backend. Occlusion pools accumulate passed fragments (1x) or
// passed samples (4x/8x) into their slot: the RTL ROP does a real 64-bit
// device-memory increment, and SimBackend maps begin/end to CP QUERY_BEGIN/
// QUERY_END commands. Pipeline-statistics counters are accumulated by the ICD
// execution path from the bounded graphics/compute work actually executed.
// Query availability is tracked per index because submission is synchronous:
// a query becomes available when its EndQuery executes and remains so until a
// reset makes it unavailable again.
struct VkQueryPool_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    VkQueryType type = VK_QUERY_TYPE_TIMESTAMP;
    uint32_t count = 0;
    uint32_t words = 1;  // u64 slots per query
    VkQueryPipelineStatisticFlags statistics = 0;
    uint64_t base = 0;  // device address of the result array
    std::vector<uint8_t> available;
};

// Bounded concurrent query slots: index 0 is the active occlusion query and
// index 1 is the active pipeline-statistics query. Queries of different types
// may be active at the same time (Vulkan allows this, and the CTS concurrent
// query cases begin occlusion + pipeline-statistics queries together), and a
// secondary command buffer may begin a query of a type that is not active in
// the primary. Same-type concurrency is rejected loudly at record time: the
// bounded RTL ROP has one 64-bit occlusion counter destination and the
// PipelineStats hardware engine programs one result window per launch.
enum QuerySlotIndex {
    kQuerySlotOcclusion = 0,
    kQuerySlotPipelineStats = 1,
    kQuerySlotCount = 2,
};

inline int query_type_slot(VkQueryType type) {
    if (type == VK_QUERY_TYPE_OCCLUSION) return kQuerySlotOcclusion;
    if (type == VK_QUERY_TYPE_PIPELINE_STATISTICS)
        return kQuerySlotPipelineStats;
    return -1;
}

inline const char* query_type_label(VkQueryType type) {
    return type == VK_QUERY_TYPE_OCCLUSION ? "occlusion"
           : type == VK_QUERY_TYPE_PIPELINE_STATISTICS
               ? "pipeline-statistics"
               : "unsupported";
}

// Execution-time query state shared across the commands of one command buffer
// submission. The result address is captured at BeginQuery so draws/dispatches
// between begin/end update the same query slots. Pipeline-statistics counters
// accumulate in the per-statistic array and are committed in pool bit order at
// EndQuery (or directly by the RTL PipelineStats hardware path).
struct QuerySlotState {
    bool active = false;
    VkQueryPool_T* pool = nullptr;
    uint32_t index = 0;
    uint32_t query_count = 1;  // multiview queries consume one entry per view
    uint64_t result_addr = 0;
    VkQueryControlFlags flags = 0;
    uint64_t stats[kPipelineStatisticCount] = {};
};

struct QueryExecuteState {
    QuerySlotState slots[kQuerySlotCount];
};

inline QuerySlotState* active_query_slot(QueryExecuteState* q,
                                         VkQueryType type) {
    const int slot = query_type_slot(type);
    if (!q || slot < 0) return nullptr;
    QuerySlotState& s = q->slots[slot];
    if (!s.active || !s.pool || s.pool->type != type) return nullptr;
    return &s;
}

inline bool any_query_active(const QueryExecuteState* q) {
    if (!q) return false;
    for (const QuerySlotState& s : q->slots)
        if (s.active) return true;
    return false;
}

// VkPrivateDataSlot stores an opaque uint64_t per (object, slot).  The slot
// carries a device-unique id so destroying and recreating a slot cannot
// observe values associated with the old handle.
struct VkPrivateDataSlot_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    uint64_t slot_id = 0;
};
inline void add_pipeline_statistic(QueryExecuteState* q, uint32_t which,
                                   uint64_t value) {
    if (!q || which >= kPipelineStatisticCount) return;
    for (QuerySlotState& s : q->slots) {
        if (!s.active || !s.pool ||
            s.pool->type != VK_QUERY_TYPE_PIPELINE_STATISTICS)
            continue;
        s.stats[which] += value;
    }
}

// Queue submissions whose final legacy vkCmdWaitEvents operation waits on an
// event that is signaled later (typically by vkSetEvent after vkQueueSubmit
// returns).  Completion (semaphore/fence signals) is deferred until the event
// is set; the command stream itself has no operations after that wait.
struct PendingSemaphoreSignal {
    VkSemaphore_T* semaphore = nullptr;
    uint64_t value = 0;
};

struct PendingQueueSubmission {
    VkQueue_T* queue = nullptr;
    VkEvent_T* event = nullptr;
    VkFence_T* fence = nullptr;
    std::vector<PendingSemaphoreSignal> signals;
};

struct PendingTimelineBatch {
    std::vector<VkSemaphore_T*> wait_semaphores;
    std::vector<uint64_t> wait_values;
    std::vector<VkCommandBuffer_T*> command_buffers;
    std::vector<PendingSemaphoreSignal> signals;
};

struct PendingTimelineSubmission {
    VkQueue_T* queue = nullptr;
    VkFence_T* fence = nullptr;
    std::vector<PendingTimelineBatch> batches;
};

struct VkDevice_T {
    ObjHeader h;
    VkInstance_T* instance = nullptr;
    VkPhysicalDevice_T* phys = nullptr;
    aurora::Memory memory;
    // Live VkDeviceMemory bytes owned by this device, used to release the
    // process-wide heap usage if the device is destroyed with leaked memory.
    std::atomic<uint64_t> device_memory_live_bytes{0};
    std::unique_ptr<aurora::AuroraBackend> backend;
    bool lost = false;
    // Serializes queue progress/execution and protects event/queue/device
    // scheduling state.  Host set/reset event and condition waits notify
    // submit_cv so deferred wait-before-signal submissions make progress.
    std::mutex submit_mutex;
    std::condition_variable submit_cv;
    // At most two queues (one protected-capable list and one unprotected list
    // across the single queue family; g_physical.queue_family.queueCount=2).
    VkQueue_T queues[2]{};
    uint32_t queue_count = 0;
    std::mutex pending_mutex;
    std::condition_variable pending_cv;
    std::vector<PendingQueueSubmission> pending_submissions;
    std::vector<PendingTimelineSubmission> pending_timeline_submissions;
    uint32_t pending_completions = 0;
    VkPhysicalDeviceProperties props{};
    std::set<std::string> enabled_extensions;
    std::set<std::string> instance_extensions;
    // API version negotiated for the instance that created this device.
    uint32_t instance_api_version = kApiVersion;
    // Vulkan 1.1 core external-memory support or enabled
    // VK_KHR_external_memory; VK_KHR_external_memory_fd must be enabled for
    // fd import/export entry points.
    bool external_memory = false;
    bool external_memory_fd = false;
    // Core Vulkan 1.1 protectedMemory feature enabled at device creation.
    bool protected_memory = false;
    // VK_EXT_pipeline_protected_access feature enabled at device creation.
    bool pipeline_protected_access = false;
    // Promoted Vulkan 1.1 device-group availability.
    bool device_group_available = false;
    // VK_KHR_descriptor_update_template is core Vulkan 1.1 (it has no
    // feature bit in the promoted VkPhysicalDeviceVulkan11Features).  It is
    // usable with a 1.1+ instance or when the extension was enabled on a
    // 1.0 instance; otherwise creation/update fail loudly.
    bool descriptor_update_template_available = false;
    // Promoted Vulkan 1.1 format/layout extension availability: core at
    // instance API 1.1+ or via the named extension on a 1.0 instance.
    bool image_format_list_available = false;
    bool relaxed_block_layout_available = false;
    bool maintenance1_available = false;
    bool maintenance2_available = false;
    std::vector<VkDescriptorUpdateTemplate_T*> descriptor_update_templates;
    // Pipeline layouts are needed by descriptor/protected-memory validation
    // at command execution time, but Vulkan lets applications destroy a
    // VkPipelineLayout once pipeline creation is complete.  Retain the
    // storage (with live-object accounting already retired) until device
    // destruction so pipelines never dereference freed layout storage.
    std::vector<VkPipelineLayout_T*> retired_pipeline_layouts;
    // Live descriptor layouts/sets on this device, used by the template
    // entry points to reject stale/destroyed handles before dereferencing.
    // Descriptor object create/destroy entry points are externally
    // synchronized only per object, so concurrent creation on one device
    // must protect these shared registries and the layout reference counts.
    std::set<VkDescriptorSetLayout_T*> live_descriptor_set_layouts;
    std::set<VkDescriptorSet_T*> live_descriptor_sets;
    std::recursive_mutex descriptor_mutex;
    // VK_KHR_timeline_semaphore (Vulkan 1.2 core) is implemented, but a
    // timeline semaphore may only be created when the application enabled the
    // feature.  Binary semaphores are always available.
    bool timeline_semaphore = false;
    // VK_EXT_conditional_rendering: enabled extension + feature. Commands are
    // rejected loudly unless both are present.
    bool conditional_rendering = false;
    bool inherited_conditional_rendering = false;
    // G5.4: enabled robustness features.  robust_buffer_access emits guarded
    // storage-buffer accesses; null_descriptor additionally treats unwritten
    // null descriptors as zero/discard resources.  robust_buffer_access2 adds
    // per-component vector guards; robust_image_access (core 1.3) and
    // robust_image_access2 gate the always-guarded storage-image path.
    bool robust_buffer_access = false;
    bool robust_buffer_access2 = false;
    bool robust_image_access = false;
    bool robust_image_access2 = false;
    bool null_descriptor = false;
    // VK_EXT_pipeline_robustness: feature enabled at device creation.  When
    // true, VkPipelineRobustnessCreateInfoEXT is accepted on graphics and
    // compute pipeline create pNext chains and resolved into per-pipeline
    // compiler robustness options.
    bool pipeline_robustness = false;
    // VK_EXT_mutable_descriptor_type: extension enabled and
    // mutableDescriptorType feature enabled at device creation.
    bool mutable_descriptor_type = false;
    // Vulkan 1.3 inline uniform block feature state (core or
    // VK_EXT_inline_uniform_block feature chain).
    bool inline_uniform_block = false;
    bool descriptor_binding_inline_uniform_block_update_after_bind = false;
    // VK_EXT_descriptor_indexing / Vulkan 1.2 descriptor indexing feature
    // state enabled at device creation.  Descriptor set layout flags and
    // vkGetDescriptorSetLayoutSupport report support based on these exact
    // bits rather than advertising features that the API silently ignores.
    bool descriptor_indexing = false;
    bool descriptor_binding_uniform_buffer_update_after_bind = false;
    bool descriptor_binding_sampled_image_update_after_bind = false;
    bool descriptor_binding_storage_image_update_after_bind = false;
    bool descriptor_binding_storage_buffer_update_after_bind = false;
    bool descriptor_binding_uniform_texel_buffer_update_after_bind = false;
    bool descriptor_binding_storage_texel_buffer_update_after_bind = false;
    bool descriptor_binding_update_unused_while_pending = false;
    bool descriptor_binding_partially_bound = false;
    bool descriptor_binding_variable_descriptor_count = false;
    bool runtime_descriptor_array = false;
    bool shader_storage_buffer_array_non_uniform_indexing = false;
    bool shader_storage_image_array_non_uniform_indexing = false;
    // G5.xb: bufferDeviceAddress feature was requested at device creation.
    // Pipelines using PhysicalStorageBuffer are rejected unless it is enabled;
    // on the RTL SimBackend it also selects the image-address device space.
    bool buffer_device_address = false;
    // VK_KHR_variable_pointers / Vulkan 1.1 variable pointer features.
    // Shaders using StorageBuffer pointer values require
    // variablePointersStorageBuffer; Workgroup pointer values require
    // variablePointers (which implies variablePointersStorageBuffer).
    bool variable_pointers_storage_buffer = false;
    bool variable_pointers = false;
    // Vulkan 1.2/1.3 core features enabled at device creation.
    bool separate_depth_stencil_layouts = false;
    bool synchronization2 = false;
    bool host_query_reset = false;
    bool maintenance4 = false;
    // VK_KHR_maintenance6 feature enabled at device creation.  Gates index
    // buffer VK_NULL_HANDLE binding and VkBindMemoryStatusKHR reporting.
    bool maintenance6 = false;
    // VK_KHR_maintenance7 feature enabled at device creation.  Gates mixed
    // inline/secondary render-pass contents and the maintenance7 dynamic
    // descriptor total limit rules.
    bool maintenance7 = false;
    // VK_KHR_maintenance5 feature enabled at device creation.  Gates the
    // feature-level behaviors (VK_REMAINING_ARRAY_LAYERS, VK_WHOLE_SIZE vertex
    // binding sizes, chained VkShaderModuleCreateInfo, cross-type image
    // copies, buffer-view usage subsets) while extension-only devices keep
    // the maintenance5 entry points available.
    bool maintenance5 = false;
    // VK_EXT_memory_priority feature enabled at device creation.  Gates
    // VkMemoryPriorityAllocateInfoEXT on VkMemoryAllocateInfo pNext chains.
    // VK_EXT_pageable_device_local_memory is intentionally not advertised:
    // this UMA implementation has no OS-pageable device-local memory and no
    // separate host-local heap, so vkSetDeviceMemoryPriorityEXT and the
    // pageableDeviceLocalMemory feature would not be truthful.
    bool memory_priority = false;
    // VK_EXT_image_compression_control feature enabled at device creation.
    // Gates VkImageCompressionControlEXT on image create and the
    // vkGetImageSubresourceLayout2EXT query (extension enable also required).
    bool image_compression_control = false;
    bool private_data = false;
    bool pipeline_creation_cache_control = false;
    // VK_EXT_shader_module_identifier feature enabled at device creation.
    // Gates identifier queries and identifier-only pipeline stages; the
    // command entry points also require the extension to be enabled.
    bool shader_module_identifier = false;
    // VK_EXT_pipeline_properties feature enabled at device creation.  Gates
    // vkGetPipelinePropertiesEXT in addition to the enabled extension.
    bool pipeline_properties_identifier = false;
    // VK_EXT_subgroup_size_control / Vulkan 1.3 subgroup size control
    // features enabled at device creation.  subgroup_size_control gates the
    // varying-size stage flag and required-size structure; compute_full_subgroups
    // gates the require-full-subgroups stage flag.
    bool subgroup_size_control = false;
    bool compute_full_subgroups = false;
    // VK_KHR_pipeline_executable_properties feature pipelineExecutableInfo
    // enabled at device creation.  Gates the executable query commands and
    // the CAPTURE_STATISTICS / CAPTURE_INTERNAL_REPRESENTATIONS create flags
    // in addition to the enabled extension.
    bool pipeline_executable_info = false;
    // VK_EXT_subpass_merge_feedback: extension enabled and the
    // subpassMergeFeedback feature enabled at device creation.  Gate for
    // VkRenderPassCreationControlEXT and the render-pass/subpass feedback
    // structures accepted by vkCreateRenderPass2.
    bool subpass_merge_feedback = false;
    // VkPrivateDataSlot bookkeeping: map keyed by (object id, slot id).
    std::mutex private_data_mutex;
    std::map<std::pair<uint64_t, uint64_t>, uint64_t> private_data_values;
    uint64_t next_private_data_slot_id = 1;
    uint32_t private_data_slot_count = 0;
    uint32_t private_data_reserved_slots = 0;
    bool pipeline_statistics = false;
    // VK_EXT_index_type_uint8 / VK_KHR_index_type_uint8 feature.  UINT8
    // draw indices are accepted only when the extension and this feature were
    // both enabled at device creation.
    bool index_type_uint8 = false;
    // VK_EXT_primitive_topology_list_restart feature.  Enables indexed
    // primitive restart on point/line/triangle list and adjacency-list
    // topologies; strip/fan restart is always part of the core subset.
    // primitiveTopologyPatchListRestart is not advertised or accepted.
    bool primitive_topology_list_restart = false;
    // VK_EXT_extended_dynamic_state / VK_EXT_extended_dynamic_state2 feature
    // state.  The core Vulkan 1.3 EDS1/EDS2 states are always available; the
    // EDS2 logic-op dynamic state requires its extension feature bit.
    bool extended_dynamic_state = false;
    bool extended_dynamic_state2 = false;
    bool extended_dynamic_state2_logic_op = false;
    // VK_EXT_vertex_input_dynamic_state bounded feature bit.  Enables
    // VK_DYNAMIC_STATE_VERTEX_INPUT_EXT and vkCmdSetVertexInputEXT.
    bool vertex_input_dynamic_state = false;
    // VK_EXT_legacy_vertex_attributes feature bit.  Relaxes non-64-bit
    // vertex attribute fetch alignment and (with dynamic vertex input state)
    // numeric type matching.
    bool legacy_vertex_attributes = false;
    // Core/VK_KHR_imageless_framebuffer feature.  Imageless framebuffer
    // creation and vkCmdBeginRenderPass attachment-view resolution require the
    // feature (and its VK_KHR_imageless_framebuffer extension) to be enabled.
    bool imageless_framebuffer = false;
    // VK_EXT_extended_dynamic_state3 bounded feature bits.  Unsupported EDS3
    // features are never advertised and requesting them fails device creation.
    bool eds3_depth_clamp_enable = false;
    bool eds3_polygon_mode = false;
    bool eds3_sample_mask = false;
    bool eds3_alpha_to_coverage_enable = false;
    bool eds3_alpha_to_one_enable = false;
    bool eds3_logic_op_enable = false;
    bool eds3_color_blend_enable = false;
    bool eds3_color_blend_equation = false;
    bool eds3_color_write_mask = false;
    bool eds3_provoking_vertex_mode = false;
    bool eds3_depth_clip_enable = false;
    bool eds3_depth_clip_negative_one_to_one = false;
    // VK_EXT_color_write_enable feature (separate from EDS3).
    bool color_write_enable = false;
    // VK_EXT_provoking_vertex feature (provokingVertexLast).  Pipeline
    // VkPipelineRasterizationProvokingVertexStateCreateInfoEXT mode LAST and
    // dynamic vkCmdSetProvokingVertexModeEXT(LAST) require this feature;
    // FIRST only requires the extension to be enabled.  The core default
    // (no extension struct) remains LAST_VERTEX.
    bool provoking_vertex_last = false;
    // Core inheritedQueries feature (secondary command buffers executed while
    // the primary has an active query).  occlusionQueryPrecise is tracked for
    // VkCommandBufferInheritanceInfo::queryFlags validation.
    bool inherited_queries = false;
    bool occlusion_query_precise = false;
    // Vulkan 1.2/1.3 shader feature enablement.  These gate the layout rules
    // and SPIR-V invocation-control instructions in the compiler.
    bool scalar_block_layout = false;
    bool uniform_buffer_standard_layout = false;
    bool shader_demote_to_helper_invocation = false;
    bool shader_terminate_invocation = false;
    bool shader_zero_initialize_workgroup_memory = false;
    // Core Vulkan 1.1 multiview feature enabled at device creation.
    bool multiview = false;
    // Vulkan 1.1 16-bit storage features (VkPhysicalDevice16BitStorageFeatures
    // / VkPhysicalDeviceVulkan11Features) plus the shader scalar type
    // features gating 16-bit arithmetic and stage I/O.
    bool storage_buffer_16bit_access = false;
    bool uniform_and_storage_buffer_16bit_access = false;
    bool storage_push_constant_16 = false;
    bool storage_input_output_16 = false;
    bool shader_float16 = false;
    bool shader_int16 = false;
    bool shader_int8 = false;
    // VK_KHR_shader_atomic_int64 / Vulkan 1.2 shaderBufferInt64Atomics and
    // shaderSharedInt64Atomics.  Pipelines using 64-bit atomic operations are
    // gated on the matching enabled feature.
    bool shader_buffer_int64_atomics = false;
    bool shader_shared_int64_atomics = false;
    // VK_EXT_shader_atomic_float / VK_EXT_shader_atomic_float2 enabled
    // features.  Only the scalar float32 slice (load/store/exchange, add and
    // min/max per storage class) is implemented; float16/float64/sparse bits
    // stay false and are refused at device creation.
    bool shader_buffer_float32_atomics = false;
    bool shader_buffer_float32_atomic_add = false;
    bool shader_buffer_float32_atomic_minmax = false;
    bool shader_shared_float32_atomics = false;
    bool shader_shared_float32_atomic_add = false;
    bool shader_shared_float32_atomic_minmax = false;
    bool shader_image_float32_atomics = false;
    bool shader_image_float32_atomic_add = false;
    bool shader_image_float32_atomic_minmax = false;
    // VK_KHR_shader_subgroup_rotate features enabled at device creation.
    bool shader_subgroup_rotate = false;
    bool shader_subgroup_rotate_clustered = false;
    // VK_KHR_shader_subgroup_uniform_control_flow feature enabled at device
    // creation (gates pipelines using SubgroupUniformControlFlowKHR).
    bool shader_subgroup_uniform_control_flow = false;
    // VK_KHR_shader_maximal_reconvergence feature enabled at device creation
    // (gates pipelines using MaximallyReconvergesKHR).
    bool shader_maximal_reconvergence = false;
    // VK_KHR_shader_expect_assume feature enabled at device creation (gates
    // pipelines whose shader declares the ExpectAssumeKHR capability).
    bool shader_expect_assume = false;
    // VK_KHR_shader_relaxed_extended_instruction feature enabled at device
    // creation (gates pipelines whose shader uses OpExtInstWithForwardRefsKHR).
    bool shader_relaxed_extended_instruction = false;
    // VK_EXT_shader_replicated_composites feature enabled at device creation
    // (gates pipelines whose shader declares ReplicatedCompositesEXT).
    bool shader_replicated_composites = false;
    // VK_KHR_shader_float_controls2 feature enabled at device creation (gates
    // pipelines whose shader declares the FloatControls2 capability).
    bool shader_float_controls2 = false;
    // VK_KHR_workgroup_memory_explicit_layout enabled features.  Base and
    // scalar Block layout execute on both backends; the 8/16-bit access bits
    // are never advertised or enabled.
    bool workgroup_memory_explicit_layout = false;
    bool workgroup_memory_explicit_layout_scalar_block_layout = false;
    bool workgroup_memory_explicit_layout_8bit_access = false;
    bool workgroup_memory_explicit_layout_16bit_access = false;
    // VK_KHR_line_rasterization / VK_EXT_line_rasterization
    // VkPhysicalDeviceLineRasterizationFeaturesKHR::rectangularLines enabled
    // at device creation.  Other line-rasterization feature bits are never
    // advertised or accepted.
    bool line_rasterization_rectangular = false;
    // VK_KHR_global_priority / VK_EXT_global_priority_query
    // VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR::globalPriorityQuery
    // enabled at device creation.
    bool global_priority_query = false;
    // Core shaderImageGatherExtended feature enabled at device creation.
    bool shader_image_gather_extended = false;
    // Core Vulkan 1.0 shaderClipDistance / shaderCullDistance features
    // enabling vertex-stage user clip/cull distance outputs.
    bool shader_clip_distance = false;
    bool shader_cull_distance = false;
    // Core shaderResourceMinLod feature enabled at device creation.
    bool shader_resource_min_lod = false;
    // Core imageCubeArray feature enabled at device creation: gates
    // CUBE_ARRAY image views and samplerCubeArray use.
    bool image_cube_array = false;
    // Core Vulkan 1.2 vulkanMemoryModel feature.  Not advertised yet; shaders
    // declaring OpMemoryModel Vulkan or SPV_KHR_vulkan_memory_model are
    // rejected loudly until the memory model is claimed.
    bool vulkan_memory_model = false;
    // Core Vulkan 1.2 shaderOutputViewportIndex / shaderOutputLayer features
    // enabled at device creation (or via VK_EXT_shader_viewport_index_layer,
    // which is equivalent to enabling both).  Vertex-stage ViewportIndex and
    // Layer outputs are implemented on host RefBackend and RTL SimBackend.
    bool shader_output_viewport_index = false;
    bool shader_output_layer = false;
    // Core Vulkan 1.1 shaderDrawParameters (promoted
    // VK_KHR_shader_draw_parameters): gl_BaseVertex/gl_BaseInstance/
    // gl_DrawIndex vertex inputs.
    bool shader_draw_parameters = false;
    // Core Vulkan 1.0 optional draw features (advertised true and gated).
    // multiDrawIndirect permits drawCount > 1 in vkCmdDrawIndirect/
    // vkCmdDrawIndexedIndirect; drawIndirectFirstInstance permits non-zero
    // firstInstance members in indirect draw commands; multi_draw is the
    // VK_EXT_multi_draw feature for vkCmdDrawMultiEXT/MultiIndexedEXT.
    bool multi_draw_indirect = false;
    bool draw_indirect_first_instance = false;
    bool multi_draw = false;
    // VK_EXT/KHR_vertex_attribute_divisor features.  The divisor > 1 path and
    // the zero-divisor repeat-all-instances path are implemented by the input
    // assembler and gated on these enabled bits.
    bool vertex_attribute_divisor = false;
    bool vertex_attribute_zero_divisor = false;
    // Enabled core features used by pipeline/rasterizer valid usage.
    bool depth_clamp = false;
    // VK_EXT_depth_clamp_zero_one / VK_KHR_depth_clamp_zero_one
    // VkPhysicalDeviceDepthClampZeroOneFeatures::depthClampZeroOne.
    bool depth_clamp_zero_one = false;
    // VK_EXT_depth_clamp_control
    // VkPhysicalDeviceDepthClampControlFeaturesEXT::depthClampControl.
    bool depth_clamp_control = false;
    // VK_EXT_non_seamless_cube_map
    // VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT::nonSeamlessCubeMap.
    bool non_seamless_cube_map = false;
    // VK_EXT_depth_clip_control enabled feature (depthClipControl).
    bool depth_clip_control = false;
    // VK_EXT_depth_clip_enable enabled feature (depthClipEnable).
    bool depth_clip_enable = false;
    // VK_EXT_texel_buffer_alignment enabled feature (texelBufferAlignment).
    bool texel_buffer_alignment = false;
    // VK_EXT_depth_bias_control enabled features.
    bool depth_bias_control = false;
    bool least_representable_value_force_unorm_representation = false;
    bool float_representation = false;
    bool depth_bias_exact = false;
    bool depth_bias_clamp = false;
    bool fill_mode_non_solid = false;
    bool large_points = false;
    bool independent_blend = false;
    bool dual_src_blend = false;
    bool logic_op = false;
    bool multi_viewport = false;
    // Core Vulkan 1.2 samplerFilterMinmax feature (VK_EXT_sampler_filter_minmax
    // is the promoted extension alias).  Non-weighted sampler reduction modes
    // are rejected unless this feature was enabled at device creation.
    bool sampler_filter_minmax = false;
    // Core Vulkan 1.2 samplerMirrorClampToEdge feature, also enabled by the
    // promoted VK_KHR_sampler_mirror_clamp_to_edge extension.  The address
    // mode is rejected unless one of the two was enabled at device creation.
    bool sampler_mirror_clamp_to_edge = false;
    // Core Vulkan 1.1 samplerYcbcrConversion feature (and
    // VK_KHR_sampler_ycbcr_conversion).  Conversion creation, sampler/view
    // conversion info and multi-planar image creation are gated on it.
    bool sampler_ycbcr_conversion = false;
    // VK_EXT_ycbcr_2plane_444_formats ycbcr2plane444Formats feature enabled
    // at device creation (pre-Vulkan-1.3 formats are gated on it; core 1.3
    // exposes the formats as optional core support).
    bool ycbcr_2plane_444_formats = false;
    // VK_EXT_ycbcr_image_arrays ycbcrImageArrays feature enabled at device
    // creation (gates multi-layer YCbCr images and 2D_ARRAY YCbCr views).
    bool ycbcr_image_arrays = false;
    // VK_EXT_4444_formats per-format feature bits (the extension feature
    // struct was not promoted; each bit gates its packed 4-bit format).
    bool format_a4r4g4b4 = false;
    bool format_a4b4g4r4 = false;
    // VK_EXT_rgba10x6_formats formatRgba10x6WithoutYCbCrSampler feature enabled
    // at device creation (gates non-YCbCr use of the packed 10-bit RGBA format).
    bool format_rgba10x6 = false;
    // VK_EXT_image_sliced_view_of_3d imageSlicedViewOf3D feature enabled at
    // device creation (gates VkImageViewSlicedCreateInfoEXT on views).
    bool image_sliced_view_of_3d = false;
    // VK_EXT_image_view_min_lod minLod feature enabled at device creation
    // (gates non-zero VkImageViewMinLodCreateInfoEXT::minLod on views).
    bool image_view_min_lod = false;
    // VK_EXT_image_2d_view_of_3d features enabled at device creation.
    // image2DViewOf3D gates VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT image
    // creation and STORAGE_IMAGE 2D-view descriptors; sampler2DViewOf3D gates
    // SAMPLED_IMAGE/COMBINED_IMAGE_SAMPLER 2D-view descriptors of those
    // images.  Existing maintenance1 VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT
    // behavior stays unchanged when these flags/features are off.
    bool image_2d_view_of_3d = false;
    bool sampler_2d_view_of_3d = false;
    // Lazy 64-byte zero-load and discard-store scratch allocations backing
    // guarded buffer accesses, plus a 4 KiB zero texture backing null
    // sampled image descriptors.  Released in vkDestroyDevice.
    uint64_t robust_load_addr = 0;
    uint64_t robust_store_addr = 0;
    uint64_t zero_texel_addr = 0;
};

struct VkSamplerYcbcrConversion_T {
    ObjHeader h;
    VkDevice_T* device = nullptr;
    YcbcrConfig config{};
};
